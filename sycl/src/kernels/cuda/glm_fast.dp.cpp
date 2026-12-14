// src/kernels/cuda/glm_fast.cu - see include/maya/kernels/glm_fast.hpp.
//
// The dot products are llama.cpp's vecdotq (ggml/src/ggml-cuda/vecdotq.cuh, MIT, third_party/ggml/LICENSE),
// the same expressions iq_kernels.cu and native_mmvq.cu transcribe; the block structs and codebooks come
// from ggml-common.h.  Every reduction below is parallel, so the summation ORDER differs from the
// serial reference kernels - the values agree to float rounding, which the fast-vs-reference check in
// glm_pack_test pins on the real model.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_math.hpp"
#include "maya/sycl_doorbell.hpp"
#include "maya/sycl_queue.hpp"
#include "maya/sycl_mv_q6.hpp"
#include "maya/sycl_moe.hpp"
#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/glm_batch.hpp"   // mla_decode_v70 (Volta)
#include "maya/kernels/glm_v100.hpp"
#include "maya/kernels/exl3.hpp"
#if defined(MAYA_USE_HIP)
#include "maya/kernels/glm_expert_bench.hpp"
#include "maya/kernels/glm_hip_down.hpp"
#include "maya/kernels/glm_hip_mailbox.hpp"
#include <cstring>
#endif
#include "maya/kernels/glmd_random_route.hpp"   // glm-dsa B15.7
#include "maya/core/glm_req_knobs.hpp"   // glm-dsa request knobs

#if !defined(MAYA_USE_HIP)
#endif
#include "maya/core/glm_ampere_safety.hpp"
#include "maya/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback

#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
#include "ggml-common.h"
#include "dsa_topk.dp.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>   // glm-dsa: std::memcpy for glmd_mv_dots.cuh's host path (included below, inside the namespace)
#include <string>
#include <vector>   // mla_attend_batch's Volta tier: the shared cache as per-row pointer arrays

#if defined(MAYA_USE_HIP)
// The HC grid exchanges FP32 partials between workgroups. An agent-scope
// acquire load preserves visibility after their publication fences; HIP only
// supplies CUDA's __ldcg spelling for half types.
__device__ __forceinline__ float __ldcg(const float* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
#endif

// __grid_constant__ (a kernel's by-value struct argument read in place, never copied) is a compute_70 feature: CUDA
// 12.9's nvcc refuses it in a Pascal pass ("__grid_constant__ annotation is only allowed for architecture compute_70
// or later", 22 kernels here), so below sm_70 it is left out - the arguments are const either way.  HIP keeps
// hip_compat's empty definition (__CUDA_ARCH__ is undefined there).
#if !defined(DPCT_COMPATIBILITY_TEMP) || DPCT_COMPATIBILITY_TEMP >= 700
#define MAYA_GRID_CONSTANT 
#else
#define MAYA_GRID_CONSTANT
#endif
// the device pass for cc 6.0 (Tesla P100 / PH402, GP100: no dp4a, the SIMD-in-word intrinsics emulated)
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 610 &&       \
    !defined(MAYA_USE_HIP)
#define GLMF_SM60 1
#else
#define GLMF_SM60 0
#endif

#if !defined(MAYA_USE_HIP)
#include "glm_dsa_indexer.dp.hpp" // dsa_indexer below
#endif

namespace maya::kernels::glmf {
namespace {

// ---------------------------------------------------------------- small helpers
__dpct_inline__ float warp_sum_shfl(float v) {
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
}
__dpct_inline__ float warp_max_shfl(float v) {
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(
        v, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, o));
    return v;
}
// warp_sum / warp_max's butterfly - partner lane ^ 16, 8, 4, 2, 1, each step v op v[lane ^ o] - with the partner read
// across the VALU's lanes on RDNA3 (v_permlanex16 with the identity selects for ^16: a row's lane i reads lane i of the
// other row; DPP row_xmask for 8, 4, 2, 1) instead of through LDS (__shfl_xor_sync is a ds_bpermute on AMD): the same
// operations on the same values in the same order, so the same bits (glm_attn_bench checks it); elsewhere the shuffles
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__GFX12__) || defined(__gfx906__))
template<int Mask> __device__ __forceinline__ float lane_swizzle(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), Mask));
}
template<int Ctrl> __device__ __forceinline__ float lane_dpp(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, false));
}
constexpr bool kLaneSum = true;
__device__ __forceinline__ float warp_sum_lanes(float v) {
#if defined(__gfx906__)
    v += lane_swizzle<0x401f>(v);   // xor 16
    v += lane_swizzle<0x201f>(v);   // xor 8
    v += lane_swizzle<0x101f>(v);   // xor 4
    v += lane_dpp<0x4e>(v);         // quad_perm:[2,3,0,1] (xor 2)
    v += lane_dpp<0xb1>(v);         // quad_perm:[1,0,3,2] (xor 1)
#else
    const int i = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
    v += lane_dpp<0x168>(v);        // row_xmask:8
    v += lane_dpp<0x164>(v);        // row_xmask:4
    v += lane_dpp<0x162>(v);        // row_xmask:2
    v += lane_dpp<0x161>(v);        // row_xmask:1
#endif
    return v;
}
__device__ __forceinline__ float warp_max_lanes(float v) {
#if defined(__gfx906__)
    v = fmaxf(v, lane_swizzle<0x401f>(v));
    v = fmaxf(v, lane_swizzle<0x201f>(v));
    v = fmaxf(v, lane_swizzle<0x101f>(v));
    v = fmaxf(v, lane_dpp<0x4e>(v));
    v = fmaxf(v, lane_dpp<0xb1>(v));
#else
    const int i = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, lane_dpp<0x168>(v));
    v = fmaxf(v, lane_dpp<0x164>(v));
    v = fmaxf(v, lane_dpp<0x162>(v));
    v = fmaxf(v, lane_dpp<0x161>(v));
#endif
    return v;
}
#else
constexpr bool kLaneSum = false;
__dpct_inline__ float warp_sum_lanes(float v) { return warp_sum_shfl(v); }
__dpct_inline__ float warp_max_lanes(float v) { return warp_max_shfl(v); }
#endif
__dpct_inline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    return warp_sum_lanes(v);
#else
    return warp_sum_shfl(v);
#endif
}
__dpct_inline__ float warp_max(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    return warp_max_lanes(v);
#else
    return warp_max_shfl(v);
#endif
}
template <bool L>
__dpct_inline__ float wsum(float v) {
    return L ? warp_sum_lanes(v) : warp_sum(v);
}
template <bool L>
__dpct_inline__ float wmax(float v) {
    return L ? warp_max_lanes(v) : warp_max(v);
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
__dpct_inline__ float block_max(float v, float *sh) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = item_ct1.get_local_id(2) & 31,
              w = item_ct1.get_local_id(2) >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
    v = warp_max(v);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (lane == 0) sh[w] = v;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float t = -INFINITY;
#pragma unroll
    for (int i = 0; i < nw; ++i) t = sycl::fmax(t, sh[i]);
    return t;
}
// one q8_1 block from 32 values held one per lane (quantize.cu's arithmetic)
__dpct_inline__ void q8_1_store_warp(float v, block_q8_1 *dst, int lane) {
    const float amax = warp_max(sycl::fabs(v));
    const float sum = warp_sum(v);
    // the scale and the sum stay finite in FP16 (upstream #1448: an activation past ~8.3M overflowed the scale to inf,
    // and the dot products to NaN); below that nothing changes
    const float d = sycl::fmin(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f
                         ? 0
                         : (int8_t)sycl::fmax(
                               -127.0f, sycl::fmin(127.0f, sycl::round(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds =
        sycl::half2(d, sycl::fmax(-65504.0f, sycl::fmin(65504.0f, sum)));
}
__dpct_inline__ float dsigmoid(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}
__dpct_inline__ float bf(uint16_t v) {
    return sycl::bit_cast<float>((uint32_t)v << 16);
}

// ---------------------------------------------------------------- llama.cpp vecdotq helpers
__dpct_inline__ int get_int_b2(const void *x, const int &i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__dpct_inline__ int get_int_b4(const void *x, const int &i32) {
    return ((const int *)x)[i32];
}
__dpct_inline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = sycl::popcount(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
__dpct_inline__ sycl::int2 get_int_from_table_16(const int &q4,
                                                 const int8_t *table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low =
            dpct::byte_level_permute(table32[0], table32[1], q4 >> shift);
        const uint32_t high =
            dpct::byte_level_permute(table32[2], table32[3], q4 >> shift);
        tmp[i] = dpct::byte_level_permute(low, high,
                                          low_high_selection_indices >> shift);
    }
    return sycl::int2(dpct::byte_level_permute(tmp[0], tmp[1], 0x6420),
                      dpct::byte_level_permute(tmp[0], tmp[1], 0x7531));
}

// --- K quants (bq8_1 = the q8_1 blocks of this weight block's 256 values)
/* DPCT1110: The total declared local variable size in device function dot_q4_K exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ float dot_q4_K(const void *vbq, const block_q8_1 *bq8_1,
                               const int &kbx, const int &iqs) {
    const block_q4_K* bq4 = (const block_q4_K*) vbq + kbx;
    int v[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = (const int*) (bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];
    const uint16_t* scales = (const uint16_t*) bq4->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = bq8i->ds[0];
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 =
            dpct::dp4a(v1i, u[2 * i + 1], dpct::dp4a(v0i, u[2 * i], 0));
        const int dot2 = dpct::dp4a(0x01010101, u[2 * i + 1],
                                    dpct::dp4a(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const sycl::float2 dm4f =
        (bq4->dm).template convert<float, sycl::rounding_mode::automatic>();
    return dm4f.x() * sumf_d - dm4f.y() * sumf_m;
}

/* DPCT1110: The total declared local variable size in device function dot_q5_K exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ float dot_q5_K(const void *vbq, const block_q8_1 *bq8_1,
                               const int &kbx, const int &iqs) {
    const block_q5_K* bq5 = (const block_q5_K*) vbq + kbx;
    int vl[2], vh[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = (const int*) (bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    const uint16_t* scales = (const uint16_t*) bq5->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = bq8i->ds[0];
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 =
            dpct::dp4a(v0i, u[2 * i], dpct::dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = dpct::dp4a(0x01010101, u[2 * i],
                                    dpct::dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const sycl::float2 dm5f =
        (bq5->dm).template convert<float, sycl::rounding_mode::automatic>();
    return dm5f.x() * sumf_d - dm5f.y() * sumf_m;
}

// sm_60: Q6_K's integer steps as exact rewrites (the float expressions and their order untouched, so every sum is the
// generic form's bit for bit) - worth ~9% of the Q6_K GEMV once its loads stopped being the limit (mv_q6_p100_kernel):
//   q - 32 per byte, q in [0, 63]: (q + 0x60) ^ 0x80 never carries out of its byte - __vsubss4(q, 0x20202020) (which
//     never saturates there) in 2 instructions instead of its SIMD-in-word emulation;
//   dp4a * scale: |dp4a| <= 4 * 32 * 128 and |scale| <= 128 fit 16 bits - one mul.wide.s16 for the 32-bit multiply;
//   the product to float: |p| <= 2^21 < 2^22, so 0x4B400000 + p is the float 1.5 * 2^23 + p exactly and subtracting
//     1.5 * 2^23 is exact - an add and an FADD for the conversion (the same float as (float) p).
#if GLMF_SM60
__device__ __forceinline__ int q6_m32(int q) { return (q + 0x60606060) ^ (int) 0x80808080; }
__device__ __forceinline__ int mul_s16(int a, int b) {
    int r;
    asm("mul.wide.s16 %0, %1, %2;" : "=r"(r) : "h"((short) a), "h"((short) b));
    return r;
}
__device__ __forceinline__ float i2f_s22(int p) { return __int_as_float(p + 0x4B400000) - 12582912.0f; }
#endif

__dpct_inline__ float dot_q6_K(const void *vbq, const block_q8_1 *bq8_1,
                               const int &kbx, const int &iqs) {
    const block_q6_K* w = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = get_int_b2(w->ql, iqs);
    const int vh = get_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    const int8_t* scales = w->scales + scale_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = ((const int*) bq8_1[bq8_offset + 2 * i].qs)[iqs % 8];
        const float d8 = bq8_1[bq8_offset + 2 * i].ds[0];
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if GLMF_SM60
        sumf += d8 * i2f_s22(mul_s16(__dp4a(q6_m32(vil | vih), u, 0), sc));
#else
        const int vi = dpct::vectorized_binary<sycl::char4>(
            vil | vih, 0x20202020, dpct::sub_sat());
        sumf += d8 * (dpct::dp4a(vi, u, 0) * sc);
#endif
    }
    return sycl::vec<sycl::half, 1>(w->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           sumf;
}

__dpct_inline__ float dot_q8_0(const void *vbq, const block_q8_1 *bq8_1,
                               const int &kbx, const int &iqs) {
    const block_q8_0* w = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = get_int_b2(w->qs, iqs + i);
        const int u = ((const int*) bq8_1->qs)[iqs + i];
        sumi = dpct::dp4a(v, u, sumi);
    }
    return sycl::vec<sycl::half, 1>(w->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           bq8_1->ds[0] * float(sumi);
}

// --- the same dots split in two for several activation columns: load() decodes this call's weights once, load_x()
// takes one column's values for the call once, dot() combines them - the arithmetic of dot_q8_0 / dot_q4_K / dot_q6_K,
// bit for bit
template<int T> struct DecW;
template<> struct DecW<8> {
    int v[2];
    float d;
    struct X {
        int u[2];
        float d8;
    };
    __dpct_inline__ void load(const void *vbq, int kbx, int iqs) {
        const block_q8_0* w = (const block_q8_0*) vbq + kbx;
        v[0] = get_int_b2(w->qs, iqs);
        v[1] = get_int_b2(w->qs, iqs + 1);
        d = sycl::vec<sycl::half, 1>(w->d)
                .convert<float, sycl::rounding_mode::automatic>()[0];
    }
    __dpct_inline__ static X load_x(const block_q8_1 *bq8_1,
                                                  int iqs) {
        X x;
        x.u[0] = ((const int*) bq8_1->qs)[iqs];
        x.u[1] = ((const int*) bq8_1->qs)[iqs + 1];
        x.d8 = bq8_1->ds[0];
        return x;
    }
    __dpct_inline__ float dot(const X &x) const {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumi = dpct::dp4a(v[i], x.u[i], sumi);
        return d * x.d8 * float(sumi);
    }
};
template<> struct DecW<12> {
    int v0i[2], v1i[2];
    int sc[2], m[2];
    sycl::float2 dm;
    struct X {
        int u[4];
        int su[2];   // the sum of each half's 8 values (the dmin term's dot: the same for every row)
        float d8[2];
    };
    __dpct_inline__ void load(const void *vbq, int kbx, int iqs) {
        const block_q4_K* bq4 = (const block_q4_K*) vbq + kbx;
        const int off = 2 * ((iqs / 2) / 4), q = (iqs / 2) % 4;
        const int* ql = (const int*) (bq4->qs + 16 * off + 4 * q);
        const int v0 = ql[0], v1 = ql[4];
        const uint16_t* scales = (const uint16_t*) bq4->scales;
        const int j = off / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        uint16_t aux[2];
        aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* scb = (const uint8_t*) aux;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            v0i[i] = (v0 >> (4 * i)) & 0x0f0f0f0f;
            v1i[i] = (v1 >> (4 * i)) & 0x0f0f0f0f;
            sc[i] = scb[i];
            m[i] = scb[2 + i];
        }
        dm =
            (bq4->dm).template convert<float, sycl::rounding_mode::automatic>();
    }
    // a column's values for the call: the same q8_1 ints for every row of the k step (they depend on iqs only)
    __dpct_inline__ static X load_x(const block_q8_1 *bq8_1,
                                                  int iqs) {
        X x;
        const int o = 2 * ((iqs / 2) / 4), qq = (iqs / 2) % 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const block_q8_1* bq8i = bq8_1 + o + i;
            x.d8[i] = bq8i->ds[0];
            const int* q8 = (const int*) bq8i->qs + qq;
            x.u[2 * i] = q8[0];
            x.u[2 * i + 1] = q8[4];
            x.su[i] = dpct::dp4a(0x01010101, x.u[2 * i + 1],
                                 dpct::dp4a(0x01010101, x.u[2 * i], 0));
        }
        return x;
    }
    __dpct_inline__ float dot(const X &x) const {
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u0 = x.u[2 * i], u1 = x.u[2 * i + 1];
            const int dot1 = dpct::dp4a(v1i[i], u1, dpct::dp4a(v0i[i], u0, 0));
            sumf_d += x.d8[i] * (dot1 * sc[i]);
            sumf_m += x.d8[i] * (x.su[i] * m[i]);
        }
        return dm.x() * sumf_d - dm.y() * sumf_m;
    }
};
template<> struct DecW<14> {
    int vi[2], sc[2];
    float d;
    struct X {
        int u[2];
        float d8[2];
    };
    __dpct_inline__ void load(const void *vbq, int kbx, int iqs) {
        const block_q6_K* w = (const block_q6_K*) vbq + kbx;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = get_int_b2(w->ql, iqs);
        const int vh = get_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        const int8_t* scales = w->scales + scale_offset;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if GLMF_SM60
            vi[i] = q6_m32(vil | vih);   // (dot_q6_K's sm_60 rewrites)
#else
            vi[i] = dpct::vectorized_binary<sycl::char4>(vil | vih, 0x20202020,
                                                         dpct::sub_sat());
#endif
        }
        d = sycl::vec<sycl::half, 1>(w->d)
                .convert<float, sycl::rounding_mode::automatic>()[0];
    }
    __dpct_inline__ static X load_x(const block_q8_1 *bq8_1,
                                                  int iqs) {
        X x;
        const int o = 4 * (iqs / 16) + (iqs % 16) / 8, qq = iqs % 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u[i] = ((const int*) bq8_1[o + 2 * i].qs)[qq];
            x.d8[i] = bq8_1[o + 2 * i].ds[0];
        }
        return x;
    }
    __dpct_inline__ float dot(const X &x) const {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#if GLMF_SM60
            sumf += x.d8[i] * i2f_s22(mul_s16(__dp4a(vi[i], x.u[i], 0), sc[i]));
#else
            sumf += x.d8[i] * (dpct::dp4a(vi[i], x.u[i], 0) * sc[i]);
#endif
        return d * sumf;
    }
};

// --- i-quants (iq_kernels.cu's transcriptions)
// --- Q2_K / Q3_K (the NextN block's experts): llama.cpp's vec_dot_q2_K_q8_1 / vec_dot_q3_K_q8_1, VDR 1 - 16 calls per
// 256-block, call iqs reading int (iqs % 8) of the 4 q8_1 blocks 4 * (iqs / 8) .. + 3
__dpct_inline__ float dot_q2_K(const void *vbq, const block_q8_1 *bq8_1,
                               const int &kbx, const int &iqs) {
    const block_q2_K* b = (const block_q2_K*) vbq + kbx;
    const int bq8_offset = 4 * (iqs / 8);
    const uint8_t* scales = b->scales + (iqs - iqs % 8 + (iqs % 8) / 4);
    const int v = get_int_b4(b->qs, iqs);
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const block_q8_1* q8 = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(q8->qs, iqs % 8);
        const float d8 = q8->ds[0];
        const int sc = scales[2 * i];
        const int vi = (v >> (2 * i)) & 0x03030303;
        sumf_d += d8 * (dpct::dp4a(vi, u, 0) * (sc & 0xF));
        int m = sc >> 4;
        m |= m << 8;
        m |= m << 16;
        sumf_m += d8 * dpct::dp4a(m, u, 0);
    }
    const sycl::float2 dm =
        (b->dm).template convert<float, sycl::rounding_mode::automatic>();
    return dm.x() * sumf_d - dm.y() * sumf_m;
}
__dpct_inline__ float dot_q3_K(const void *vbq, const block_q8_1 *bq8_1,
                               const int &kbx, const int &iqs) {
    const block_q3_K* b = (const block_q3_K*) vbq + kbx;
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = sycl::vec<sycl::half, 1>(b->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0];
    const int vl = get_int_b2(b->qs, iqs);
    const int vh = ~get_int_b2(b->hmask, iqs % 8) >> bq8_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const block_q8_1* q8 = bq8_1 + bq8_offset + i;
        const int u = get_int_b4(q8->qs, iqs % 8);
        const float d8 = q8->ds[0];
        const int isc = scale_offset + 2 * i;
        const int sc_low = (b->scales[isc % 8] >> (4 * (isc / 8))) & 0xF;
        const int sc_high = ((b->scales[8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        sumf += d8 * (dpct::dp4a((int)dpct::vectorized_binary<sycl::char4>(
                                     vil, vih, dpct::sub_sat()),
                                 u, 0) *
                      sc);
    }
    return d * sumf;
}
__dpct_inline__ float dot_iq2_xxs(const void *vbq, const block_q8_1 *bq8_1,
                                  const int &kbx, const int &iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const sycl::uint2 grid_pos =
            ((const sycl::uint2 *)iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int grid0 = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = dpct::dp4a(grid0, u0, sumi);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid1 = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = dpct::dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = sycl::vec<sycl::half, 1>(bq2->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}
__dpct_inline__ float dot_iq3_xxs(const void *vbq, const block_q8_1 *bq8_1,
                                  const int &kbx, const int &iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const sycl::int2 q3_packed =
        sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos =
            sycl::int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = dpct::dp4a(grid_l, u0, sumi);
        sumi = dpct::dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = sycl::vec<sycl::half, 1>(bq3->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}
__dpct_inline__ float dot_iq1_s(const void *vbq, const block_q8_1 *bq8_1,
                                const int &kbx, const int &iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = dpct::dp4a(grid0, u0, sumi);
        sumi = dpct::dp4a(grid1, u1, sumi);
    }
    const float d1q = sycl::vec<sycl::half, 1>(bq1->d)
                          .convert<float, sycl::rounding_mode::automatic>()[0] *
                      (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const sycl::float2 ds =
        (bq8_1[iqs].ds)
            .template convert<float, sycl::rounding_mode::automatic>();
    return d1q * (ds.x() * sumi + ds.y() * delta);
}
__dpct_inline__ float dot_iq4_xs(const void *vbq, const block_q8_1 *bq8_1,
                                 const int &kbx, const int &iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const sycl::int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = dpct::dp4a(v.x(), u0, sumi);
        sumi = dpct::dp4a(v.y(), u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = sycl::vec<sycl::half, 1>(bq4->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 4].ds[0];
    return d * sumi;
}

// qk = values per block, ipb = dot calls per block, step = iqs stride, bytes = block bytes
template<int T> struct F;
template<> struct F<12> { static constexpr int qk = 256, ipb = 16, step = 2, bytes = sizeof(block_q4_K);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q4_K(v, y, kbx, iqs); } };
template<> struct F<13> { static constexpr int qk = 256, ipb = 16, step = 2, bytes = sizeof(block_q5_K);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q5_K(v, y, kbx, iqs); } };
template<> struct F<14> { static constexpr int qk = 256, ipb = 32, step = 1, bytes = sizeof(block_q6_K);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q6_K(v, y, kbx, iqs); } };
template<> struct F<8> { static constexpr int qk = 32, ipb = 4, step = 2, bytes = sizeof(block_q8_0);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q8_0(v, y, kbx, iqs); } };
template<> struct F<16> { static constexpr int qk = 256, ipb = 8, step = 2, bytes = sizeof(block_iq2_xxs);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq2_xxs(v, y, kbx, iqs); } };
template<> struct F<18> { static constexpr int qk = 256, ipb = 8, step = 2, bytes = sizeof(block_iq3_xxs);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq3_xxs(v, y, kbx, iqs); } };
template<> struct F<19> { static constexpr int qk = 256, ipb = 8, step = 1, bytes = sizeof(block_iq1_s);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq1_s(v, y, kbx, iqs); } };
template<> struct F<10> { static constexpr int qk = 256, ipb = 16, step = 1, bytes = sizeof(block_q2_K);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q2_K(v, y, kbx, iqs); } };
template<> struct F<11> { static constexpr int qk = 256, ipb = 16, step = 1, bytes = sizeof(block_q3_K);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_q3_K(v, y, kbx, iqs); } };
template<> struct F<23> { static constexpr int qk = 256, ipb = 8, step = 4, bytes = sizeof(block_iq4_xs);
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return dot_iq4_xs(v, y, kbx, iqs); } };

// one row against one q8_1 activation, the whole warp (lane-strided calls)
template <int T>
__dpct_inline__ float row_dot(const uint8_t *row, const block_q8_1 *x, int n_in,
                              int lane) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float s = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
        /* DPCT1084: The function call "F::dot" has multiple migration results in different template instantiations that could not be unified. You may need to adjust the code. */
        s += Fm::dot(row, x + kbx * (Fm::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}
__dpct_inline__ float row_dot_f32(const float *row, const float *x, int n_in,
                                  int lane) {
    float s = 0.0f;
    const sycl::float4 *r4 = (const sycl::float4 *)row;
    const sycl::float4 *x4 = (const sycl::float4 *)x;
    for (int k = lane; k < n_in / 4; k += 32) {
        const sycl::float4 a = r4[k], b = x4[k];
        s += a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
    }
    return warp_sum(s);
}
__dpct_inline__ float row_dot_bf16(const uint16_t *row, const float *x,
                                   int n_in, int lane) {
    float s = 0.0f;
    const sycl::uint4 *r8 = (const sycl::uint4 *)row;
    const sycl::float4 *x4 = (const sycl::float4 *)x;
    for (int k = lane; k < n_in / 8; k += 32) {
        const sycl::uint4 w = r8[k];
        const sycl::float4 a = x4[2 * k], b = x4[2 * k + 1];
        s += sycl::bit_cast<float>(w.x() << 16) * a.x() +
             sycl::bit_cast<float>(w.x() & 0xffff0000u) * a.y() +
             sycl::bit_cast<float>(w.y() << 16) * a.z() +
             sycl::bit_cast<float>(w.y() & 0xffff0000u) * a.w() +
             sycl::bit_cast<float>(w.z() << 16) * b.x() +
             sycl::bit_cast<float>(w.z() & 0xffff0000u) * b.y() +
             sycl::bit_cast<float>(w.w() << 16) * b.z() +
             sycl::bit_cast<float>(w.w() & 0xffff0000u) * b.w();
    }
    return warp_sum(s);
}

template <int T>
__dpct_inline__ size_t rbytes(int n_in) {
    return (size_t)(n_in / F<T>::qk) * F<T>::bytes;
}

// ---- the same i-quant dots with the codebook in SHARED memory (the expert kernels): the grid lookups are
// scattered across the 32 lanes, and from global memory every one of them replays through L1
__dpct_inline__ float dot_iq1_s_t(const void *vbq, const block_q8_1 *bq8_1,
                                  const int &kbx, const int &iqs,
                                  const uint32_t *tab) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = dpct::dp4a(grid0, u0, sumi);
        sumi = dpct::dp4a(grid1, u1, sumi);
    }
    const float d1q = sycl::vec<sycl::half, 1>(bq1->d)
                          .convert<float, sycl::rounding_mode::automatic>()[0] *
                      (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const sycl::float2 ds =
        (bq8_1[iqs].ds)
            .template convert<float, sycl::rounding_mode::automatic>();
    return d1q * (ds.x() * sumi + ds.y() * delta);
}
__dpct_inline__ float dot_iq2_xxs_t(const void *vbq, const block_q8_1 *bq8_1,
                                    const int &kbx, const int &iqs,
                                    const uint32_t *tab) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const sycl::uint2 grid_pos = ((const sycl::uint2 *)tab)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int grid0 = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = dpct::dp4a(grid0, u0, sumi);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid1 = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = dpct::dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = sycl::vec<sycl::half, 1>(bq2->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}
__dpct_inline__ float dot_iq3_xxs_t(const void *vbq, const block_q8_1 *bq8_1,
                                    const int &kbx, const int &iqs,
                                    const uint32_t *tab) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const sycl::int2 q3_packed =
        sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos =
            sycl::int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = dpct::dp4a(grid_l, u0, sumi);
        sumi = dpct::dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = sycl::vec<sycl::half, 1>(bq3->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}
template <int T>
__dpct_inline__ float dot_t(const void *v, const block_q8_1 *y, int kbx,
                            int iqs, const uint32_t *tab);
template <>
__dpct_inline__ float dot_t<19>(const void *v, const block_q8_1 *y, int kbx,
                                int iqs, const uint32_t *tab) {
    return dot_iq1_s_t(v, y, kbx, iqs, tab);
}
template <>
__dpct_inline__ float dot_t<16>(const void *v, const block_q8_1 *y, int kbx,
                                int iqs, const uint32_t *tab) {
    return dot_iq2_xxs_t(v, y, kbx, iqs, tab);
}
template <>
__dpct_inline__ float dot_t<18>(const void *v, const block_q8_1 *y, int kbx,
                                int iqs, const uint32_t *tab) {
    return dot_iq3_xxs_t(v, y, kbx, iqs, tab);
}
template <>
__dpct_inline__ float dot_t<23>(const void *v, const block_q8_1 *y, int kbx,
                                int iqs, const uint32_t *) {
    return dot_iq4_xs(v, y, kbx, iqs);
}
// u32 words of the type's codebook (0 = none needed)
template<int T> struct TabWords { static constexpr int n = 0; };
template<> struct TabWords<19> { static constexpr int n = 2048; };
template<> struct TabWords<16> { static constexpr int n = 512; };
template<> struct TabWords<18> { static constexpr int n = 256; };
template<> struct TabWords<17> { static constexpr int n = 1024; };
template<> struct TabWords<22> { static constexpr int n = 2048; };
template<> struct TabWords<21> { static constexpr int n = 512; };
template<> struct TabWords<29> { static constexpr int n = 2048; };
template <int T>
__dpct_inline__ void
load_tab(uint32_t *s_tab) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint32_t *src = T == 19 || T == 29 ? (const uint32_t *)iq1s_grid_gpu
                          : T == 16          ? (const uint32_t *)iq2xxs_grid
                          : T == 18          ? (const uint32_t *)iq3xxs_grid
                          : T == 17          ? (const uint32_t *)iq2xs_grid
                          : T == 22          ? (const uint32_t *)iq2s_grid
                          : T == 21          ? (const uint32_t *)iq3s_grid
                                             : nullptr;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < TabWords<T>::n;
         i += item_ct1.get_local_range(2)) s_tab[i] = src[i];
}
// ---- the activation half of a dot, loaded ONCE and reused across rows: every i-quant call k reads exactly one
// q8_1 block (index kbx * qk/32 + k % ipb) and all 8 of its ints
struct XV {
    int u[8];
    float d, s;
};
__dpct_inline__ XV load_xv(const block_q8_1 *xb) {
    XV v;
    const int* q = (const int*) xb->qs;
#pragma unroll
    for (int i = 0; i < 8; ++i) v.u[i] = q[i];
    const sycl::float2 ds =
        (xb->ds).template convert<float, sycl::rounding_mode::automatic>();
    v.d = ds.x();
    v.s = ds.y();
    return v;
}
template <int T>
__dpct_inline__ float dw(const uint8_t *row, int kbx, int iqs, const XV &x,
                         const uint32_t *tab);
template <>
__dpct_inline__ float dw<19>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *tab) {
    const block_iq1_s* bq1 = (const block_iq1_s*) row + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        sumi = dpct::dp4a((grid >> 0) & 0x0F0F0F0F, x.u[l0 + 0], sumi);
        sumi = dpct::dp4a((grid >> 4) & 0x0F0F0F0F, x.u[l0 + 1], sumi);
    }
    const float d1q = sycl::vec<sycl::half, 1>(bq1->d)
                          .convert<float, sycl::rounding_mode::automatic>()[0] *
                      (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    return d1q * (x.d * sumi + x.s * delta);
}
#if defined(MAYA_USE_HIP)
// Fast bit-parallel sign expansion for HIP (gfx906/gfx11/gfx12) where __vcmpne4/__vsub4 are software-emulated.
// Every IQ2/IQ3 grid byte is nonzero and <= 62, so two's-complement negation uses a whole-word add without carries.
__device__ __forceinline__ uint4 hip_fast_signs(unsigned b, bool parity) {
    b &= parity ? 127u : 255u;
    if (parity) b |= (__popc(b) & 1u) << 7;
    const unsigned lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    const unsigned hi = ((((b >> 4) & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return make_uint4(lo * 255u, lo, hi * 255u, hi);
}
#endif
template <>
__dpct_inline__ float dw<16>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *tab) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const sycl::uint2 grid_pos = ((const sycl::uint2 *)tab)[aux8[k0 / 2]];
#if defined(MAYA_USE_HIP)
        const uint4 sgn = hip_fast_signs(aux32 >> (7 * k0 / 2), true);
        sumi = __dp4a((int) ((grid_pos.x ^ sgn.x) + sgn.y), x.u[k0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sgn.z) + sgn.w), x.u[k0 + 1], sumi);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        sumi = dpct::dp4a((int)dpct::vectorized_binary<sycl::uchar4>(
                              grid_pos.x() ^ signs0, signs0, std::minus<>()),
                          x.u[k0 + 0], sumi);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        sumi = dpct::dp4a((int)dpct::vectorized_binary<sycl::uchar4>(
                              grid_pos.y() ^ signs1, signs1, std::minus<>()),
                          x.u[k0 + 1], sumi);
#endif
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    return sycl::vec<sycl::half, 1>(bq2->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           x.d * sumi;
}
template <>
__dpct_inline__ float dw<18>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *tab) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
    const sycl::int2 q3_packed =
        sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos =
            sycl::int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
#if defined(MAYA_USE_HIP)
        const uint4 sgn = hip_fast_signs(aux32 >> (7 * l0 / 2), true);
        sumi = __dp4a((int) ((grid_pos.x ^ sgn.x) + sgn.y), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sgn.z) + sgn.w), x.u[l0 + 1], sumi);
#else
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        sumi = dpct::dp4a((int)dpct::vectorized_binary<sycl::uchar4>(
                              grid_pos.x() ^ signs0, signs0, std::minus<>()),
                          x.u[l0 + 0], sumi);
        sumi = dpct::dp4a((int)dpct::vectorized_binary<sycl::uchar4>(
                              grid_pos.y() ^ signs1, signs1, std::minus<>()),
                          x.u[l0 + 1], sumi);
#endif
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return sycl::vec<sycl::half, 1>(bq3->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           x.d * sumi;
}
template <>
__dpct_inline__ float dw<23>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) row + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const sycl::int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = dpct::dp4a(v.x(), x.u[j + 0], sumi);
        sumi = dpct::dp4a(v.y(), x.u[j + 4], sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    return sycl::vec<sycl::half, 1>(bq4->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           x.d * sumi;
}
// ---- the other i-quants of the Maya quants: vecdotq's IQ2_XS, IQ2_S, IQ3_S and IQ1_M (the
// expressions iq_kernels.cu transcribes) in the same activation-preloaded, table-in-shared-memory form
template <>
__dpct_inline__ float dw<17>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *tab) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) row + kbx;
    const sycl::int2 q2_packed =
        sycl::int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::uint2 grid_pos =
            ((const sycl::uint2 *)tab)[q2[l0 / 2] & 0x1FF];
#if defined(MAYA_USE_HIP)
        const uint4 sgn = hip_fast_signs(q2[l0 / 2] >> 9, true);
        const int grid_l = (int) ((grid_pos.x ^ sgn.x) + sgn.y);
        const int grid_h = (int) ((grid_pos.y ^ sgn.z) + sgn.w);
#else
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
#endif
        if (l0 < 4) {
            sumi0 = dpct::dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = dpct::dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = dpct::dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = dpct::dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return sycl::vec<sycl::half, 1>(bq2->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           x.d * sumi;
}
template <>
__dpct_inline__ float dw<22>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *tab) {
    const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::uint2 grid_pos =
            ((const sycl::uint2 *)tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
#if defined(MAYA_USE_HIP)
        const uint4 sgn = hip_fast_signs(signs_packed_8[l0 / 2], false);
        const int grid_l = (int) ((grid_pos.x ^ sgn.x) + sgn.y);
        const int grid_h = (int) ((grid_pos.y ^ sgn.z) + sgn.w);
#else
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x03) << 7) |
                ((signs_packed_8[l0 / 2] & 0x0C) << 21),
            0x00000000, std::not_equal_to<>());
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x30) << 3) |
                ((signs_packed_8[l0 / 2] & 0xC0) << 17),
            0x00000000, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
#endif
        if (l0 < 4) {
            sumi0 = dpct::dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = dpct::dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = dpct::dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = dpct::dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return sycl::vec<sycl::half, 1>(bq2->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           x.d * sumi;
}
template <>
__dpct_inline__ float dw<21>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *tab) {
    const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
    const sycl::int2 qs_packed =
        sycl::int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos =
            sycl::int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                       tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
#if defined(MAYA_USE_HIP)
        const uint4 sgn = hip_fast_signs(signs_packed_8[l0 / 2], false);
        const int grid_l = (int) ((grid_pos.x ^ sgn.x) + sgn.y);
        const int grid_h = (int) ((grid_pos.y ^ sgn.z) + sgn.w);
#else
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x03) << 7) |
                ((signs_packed_8[l0 / 2] & 0x0C) << 21),
            0x00000000, std::not_equal_to<>());
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x30) << 3) |
                ((signs_packed_8[l0 / 2] & 0xC0) << 17),
            0x00000000, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
#endif
        sumi = dpct::dp4a(grid_l, x.u[l0 + 0], sumi);
        sumi = dpct::dp4a(grid_h, x.u[l0 + 1], sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return sycl::vec<sycl::half, 1>(bq3->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           x.d * sumi;
}
template <>
__dpct_inline__ float dw<29>(const uint8_t *row, int kbx, int iqs, const XV &x,
                             const uint32_t *tab) {
    const block_iq1_m* bq1 = (const block_iq1_m*) row + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = tab[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        sumi[l0 / 4] =
            dpct::dp4a((grid >> 0) & 0x0F0F0F0F, x.u[l0 + 0], sumi[l0 / 4]);
        sumi[l0 / 4] =
            dpct::dp4a((grid >> 4) & 0x0F0F0F0F, x.u[l0 + 1], sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = dpct::dp4a(x.u[l0 + 0], 0x01010101, sumy);
        sumy = dpct::dp4a(x.u[l0 + 1], 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = sycl::vec<sycl::half, 1>(scale.f16)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    x.d;
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}
// sm_60: the routed experts' i-quant sign decode through a table in shared memory (moe_gate_up_kernel /
// moe_down_kernel).  dw<T> spreads a sign byte's bits over the four bytes with __vcmpne4 and negates with __vsub4 -
// two SIMD-in-word ops that sm_60 emulates in ~10 instructions each.  The table holds each sign byte's byte masks
// for its low and high four bits (0xff where the value is negated); (g ^ m) + (m & 0x01010101) is __vsub4(g ^ m, m)
// because every IQ2_S / IQ3_XXS / IQ3_S grid byte is nonzero (negating a nonzero byte never carries into the next) -
// the same bytes, so the same sums.  IQ3_XXS: 7 sign bits + their parity (unpack_ksigns), 128 entries; IQ2_S /
// IQ3_S: the sign byte, 256.  On a PH402 die (8 experts, the decode shapes): IQ2_S gate/up 312 -> 273 us, IQ3_XXS
// down 167 -> 156, IQ3_S down 195 -> 185; IQ2_S keeps the two masks (the +1s by an AND: less shared-memory traffic,
// faster for it), IQ3_* the masks with their +1s.
template<int T> constexpr bool sm60_sign_on = GLMF_SM60 && (T == 18 || T == 21 || T == 22);
template<int T> constexpr int sm60_sign_n = T == 18 ? 128 : 256;
template<int T> constexpr int sm60_sign_w = T == 22 ? 2 : 4;   // u32 words an entry
#if GLMF_SM60
template<int T>
__device__ __forceinline__ void sm60_load_signs(uint32_t* t) {
    for (int i = threadIdx.x; i < sm60_sign_n<T>; i += blockDim.x) {
        unsigned b = i;
        if constexpr (T == 18) b |= (__popc(b) & 1) << 7;
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo |= (0u - ((b >> j) & 1u)) & (255u << (8 * j));
            hi |= (0u - ((b >> (j + 4)) & 1u)) & (255u << (8 * j));
        }
        if constexpr (sm60_sign_w<T> == 4) ((uint4*) t)[i] = make_uint4(lo, lo & 0x01010101u, hi, hi & 0x01010101u);
        else ((uint2*) t)[i] = make_uint2(lo, hi);
    }
}
struct Sm60Sign {
    uint32_t lm, lp, hm, hp;   // the low / high four values' masks and +1s
};
template<int T>
__device__ __forceinline__ Sm60Sign sm60_sign(const uint32_t* t, uint32_t idx) {
    Sm60Sign r;
    if constexpr (sm60_sign_w<T> == 4) {
        const uint4 v = ((const uint4*) t)[idx];
        r.lm = v.x, r.lp = v.y, r.hm = v.z, r.hp = v.w;
    } else {
        const uint2 v = ((const uint2*) t)[idx];
        r.lm = v.x, r.lp = v.x & 0x01010101u, r.hm = v.y, r.hp = v.y & 0x01010101u;
    }
    return r;
}
// dw<T> with the table's signs (st: sm60_load_signs<T>'s table)
template<int T> __device__ __forceinline__ float dws(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                     const uint32_t* tab, const uint32_t* st);
template<> __device__ __forceinline__ float dws<18>(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                    const uint32_t* tab, const uint32_t* st) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
        const Sm60Sign sg = sm60_sign<18>(st, (aux32 >> (7 * l0 / 2)) & 127);
        sumi = __dp4a((int) ((grid_pos.x ^ sg.lm) + sg.lp), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sg.hm) + sg.hp), x.u[l0 + 1], sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return __half2float(bq3->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dws<22>(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                    const uint32_t* tab, const uint32_t* st) {
    const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const Sm60Sign sg = sm60_sign<22>(st, signs_packed_8[l0 / 2]);
        const int grid_l = (int) ((grid_pos.x ^ sg.lm) + sg.lp);
        const int grid_h = (int) ((grid_pos.y ^ sg.hm) + sg.hp);
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = __dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = __dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = __dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dws<21>(const uint8_t* row, int kbx, int iqs, const XV& x,
                                                    const uint32_t* tab, const uint32_t* st) {
    const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)], tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const Sm60Sign sg = sm60_sign<21>(st, signs_packed_8[l0 / 2]);
        sumi = __dp4a((int) ((grid_pos.x ^ sg.lm) + sg.lp), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ sg.hm) + sg.hp), x.u[l0 + 1], sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    return __half2float(bq3->d) * x.d * sumi;
}
#endif
// HIP sign decode adapted from Strata src/prefill/moe_fused_iq.cu (MIT).
// Every IQ2/IQ3 grid byte is nonzero and <= 62, so two's-complement negation
// can use a whole-word add without carries across byte boundaries. Multiplying
// a four-bit sign nibble by 0x10204080 puts its bits at each byte's high bit;
// after masking/shifting, these are the +1 corrections and *255 gives the masks.
// The integer scale divisions and floating-point accumulation order stay intact.
#if defined(MAYA_USE_HIP)
__device__ __forceinline__ uint4 direct_signs(unsigned b, bool parity) {
    b &= parity ? 127u : 255u;
    if (parity) b |= (__popc(b) & 1) << 7;
    const unsigned lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    const unsigned hi = ((((b >> 4) & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return make_uint4(lo * 255u, lo, hi * 255u, hi);
}
__device__ __forceinline__ uint2 quant_load8(const void* p) {
    uint2 words;
    __builtin_memcpy(&words, p, sizeof(words)); // GGUF super-blocks are only 2-byte aligned.
    return words;
}
template<int T> constexpr int sign_count = T == 22 ? 256 : 128;
template<int T>
__device__ __forceinline__ void load_signs(uint4* signs) {
    for (int i = threadIdx.x; i < sign_count<T>; i += blockDim.x) {
        unsigned b = i;
        if constexpr (T != 22) b |= (__popc(b) & 1) << 7;
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo |= (0u - ((b >> j) & 1u)) & (255u << (8 * j));
            hi |= (0u - ((b >> (j + 4)) & 1u)) & (255u << (8 * j));
        }
        signs[i] = make_uint4(lo, lo & 0x01010101u, hi, hi & 0x01010101u);
    }
}
template<int T>
__device__ __forceinline__ float dw_rdna(const uint8_t* row, int kbx, int iqs, const XV& x,
                                        const uint32_t* tab, const uint4* signs, bool direct, bool wide);
template<> __device__ __forceinline__ float dw_rdna<16>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4* sign_tab, bool direct, bool wide) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
    const int q2 = wide ? quant_load8(bq2->qs + 2 * iqs).x : get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = wide ? quant_load8(bq2->qs + 2 * iqs).y : get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[aux8[k0 / 2]];
        const uint4 signs = direct ? direct_signs(aux32 >> (7 * k0 / 2), true) : sign_tab[(aux32 >> (7 * k0 / 2)) & 127];
        sumi = __dp4a((int) ((grid_pos.x ^ signs.x) + signs.y), x.u[k0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ signs.z) + signs.w), x.u[k0 + 1], sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw_rdna<18>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4* sign_tab, bool direct, bool wide) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
    const uint2 q3_wide = wide ? quant_load8(bq3->qs + 4 * iqs) : make_uint2(0, 0);
    const int2 q3_packed = wide ? make_int2(q3_wide.x, q3_wide.y) :
        make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
        const uint4 signs = direct ? direct_signs(aux32 >> (7 * l0 / 2), true) : sign_tab[(aux32 >> (7 * l0 / 2)) & 127];
        sumi = __dp4a((int) ((grid_pos.x ^ signs.x) + signs.y), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ signs.z) + signs.w), x.u[l0 + 1], sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return __half2float(bq3->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw_rdna<22>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4* sign_tab, bool direct, bool wide) {
    (void) wide;
    const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const uint4 signs = direct ? direct_signs(signs_packed_8[l0 / 2], false) : sign_tab[signs_packed_8[l0 / 2]];
        const int grid_l = ((grid_pos.x ^ signs.x) + signs.y);
        const int grid_h = ((grid_pos.y ^ signs.z) + signs.w);
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = __dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = __dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = __dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * x.d * sumi;
}
template<> __device__ __forceinline__ float dw_rdna<17>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4*, bool, bool) {
    return dw<17>(row, kbx, iqs, x, tab);
}
template<> __device__ __forceinline__ float dw_rdna<21>(const uint8_t* row, int kbx, int iqs,
    const XV& x, const uint32_t* tab, const uint4*, bool, bool) {
    return dw<21>(row, kbx, iqs, x, tab);
}
template<int T, int NR>
__device__ __forceinline__ void rows_dot_rdna(const uint8_t* const* rows, const block_q8_1* x,
                                             int n_in, int lane, const uint32_t* tab,
                                             const uint4* signs, float* s, bool direct = false, bool wide = false) {
    float acc[NR] = {};
    for (int k = lane; k < n_in / 32; k += 32) {
        const XV xv = load_xv(x + k);
#pragma unroll
        for (int r = 0; r < NR; ++r)
            acc[r] += dw_rdna<T>(rows[r], k / 8, 2 * (k % 8), xv, tab, signs, direct, wide);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) s[r] = warp_sum(acc[r]);
}
#endif

// their F entries (the dense GEMV and row_dot read the codebook from global memory; the call's q8_1 block is
// iqs / step of the super-block's)
#define GLMF_IQ_F(T, BLOCK, STEP, TABLE)                                       \
        template <>                                                            \
        struct F<T> {                                                          \
            static constexpr int qk = 256, ipb = 8, step = STEP,               \
            bytes = sizeof(BLOCK);                                             \
        static float dot(const void *v, const block_q8_1 *y, int kbx, int iqs) {                      \
            return dw<T>((const uint8_t*) v, kbx, iqs, load_xv(y + iqs / STEP), (const uint32_t*) TABLE); } };
GLMF_IQ_F(17, block_iq2_xs, 2, iq2xs_grid)
GLMF_IQ_F(22, block_iq2_s, 2, iq2s_grid)
GLMF_IQ_F(21, block_iq3_s, 2, iq3s_grid)
GLMF_IQ_F(29, block_iq1_m, 1, iq1s_grid_gpu)
#undef GLMF_IQ_F
// NR rows against ONE activation, the whole warp; s[r] gets each row's full sum
// the K-quant calls read 4 q8_1 blocks' int (iqs % 8) each: loaded ONCE per call position for all rows
struct XK {
    int u[4];
    float d8[4];
};
__dpct_inline__ XK load_xk(const block_q8_1 *xb, int iqs) {
    XK v;
    const int off = 4 * (iqs / 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v.u[i] = get_int_b4(xb[off + i].qs, iqs % 8);
        v.d8[i] = xb[off + i].ds[0];
    }
    return v;
}
template <int T>
__dpct_inline__ float dwk(const uint8_t *row, int kbx, int iqs, const XK &x);
template <>
__dpct_inline__ float dwk<10>(const uint8_t *row, int kbx, int iqs,
                              const XK &x) {
    const block_q2_K* b = (const block_q2_K*) row + kbx;
    const uint8_t* scales = b->scales + (iqs - iqs % 8 + (iqs % 8) / 4);
    const int v = get_int_b4(b->qs, iqs);
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sc = scales[2 * i];
        sumf_d +=
            x.d8[i] *
            (dpct::dp4a((v >> (2 * i)) & 0x03030303, x.u[i], 0) * (sc & 0xF));
        int m = sc >> 4;
        m |= m << 8;
        m |= m << 16;
        sumf_m += x.d8[i] * dpct::dp4a(m, x.u[i], 0);
    }
    const sycl::float2 dm =
        (b->dm).template convert<float, sycl::rounding_mode::automatic>();
    return dm.x() * sumf_d - dm.y() * sumf_m;
}
template <>
__dpct_inline__ float dwk<11>(const uint8_t *row, int kbx, int iqs,
                              const XK &x) {
    const block_q3_K* b = (const block_q3_K*) row + kbx;
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const int vl = get_int_b2(b->qs, iqs);
    const int vh = ~get_int_b2(b->hmask, iqs % 8) >> bq8_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int sc_low = (b->scales[isc % 8] >> (4 * (isc / 8))) & 0xF;
        const int sc_high = ((b->scales[8 + isc % 4] >> (2 * (isc / 4))) & 3) << 4;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        sumf += x.d8[i] * (dpct::dp4a((int)dpct::vectorized_binary<sycl::char4>(
                                          vil, vih, dpct::sub_sat()),
                                      x.u[i], 0) *
                           ((sc_low | sc_high) - 32));
    }
    return sycl::vec<sycl::half, 1>(b->d)
               .convert<float, sycl::rounding_mode::automatic>()[0] *
           sumf;
}
// (SG: sm_60's sign table st - sm60_sign_on<T> types only)
template <int T, int NR, bool SG = false>
/* DPCT1110: The total declared local variable size in device function rows_dot exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void rows_dot(const uint8_t *const *rows, const block_q8_1 *x,
                              int n_in, int lane, const uint32_t *tab, float *s,
                              const uint32_t *st = nullptr) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;
    if constexpr (T == 10 || T == 11) {
        for (int k = lane; k < nb * Fm::ipb; k += 32) {
            const int kbx = k / Fm::ipb, iqs = k % Fm::ipb;
            const XK xk = load_xk(x + kbx * (Fm::qk / 32), iqs);
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] += dwk<T>(rows[r], kbx, iqs, xk);
        }
    } else if constexpr (T == 8 || T == 12 || T == 13 || T == 14) {
        // Q4_K / Q5_K / Q6_K experts (K-quant GGUFs other than Maya's): no shared-activation form yet - each row
        // takes the dense GEMV's dot (row_dot), the activation re-read per row
        for (int k = lane; k < nb * Fm::ipb; k += 32) {
            const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] += Fm::dot(rows[r], x + kbx * (Fm::qk / 32), kbx, iqs);
        }
    } else {
        for (int k = lane; k < nb * Fm::ipb; k += 32) {
            const int kbx = k / Fm::ipb, ki = k % Fm::ipb, iqs = Fm::step * ki;
            const XV xv = load_xv(x + kbx * (Fm::qk / 32) + ki);
#if GLMF_SM60
            if constexpr (SG && sm60_sign_on<T>) {
#pragma unroll
                for (int r = 0; r < NR; ++r) acc[r] += dws<T>(rows[r], kbx, iqs, xv, tab, st);
                continue;
            }
#endif
            (void) st;
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r] +=
                dw<T>(rows[r], kbx, iqs, xv, tab);
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) s[r] = warp_sum(acc[r]);
}

template <int T>
__dpct_inline__ float row_dot_t(const uint8_t *row, const block_q8_1 *x,
                                int n_in, int lane, const uint32_t *tab) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float s = 0.0f;
#pragma unroll 4
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
        s += dot_t<T>(row, x + kbx * (Fm::qk / 32), kbx, iqs, tab);
    }
    return warp_sum(s);
}

__dpct_inline__ float any_row_dot(int type, const void *w, int row,
                                  const void *xq, const float *xf, int n_in,
                                  int lane) {
    switch (type) {
        case kTypeF32: return row_dot_f32((const float*) w + (size_t) row * n_in, xf, n_in, lane);
        case kTypeBF16: return row_dot_bf16((const uint16_t*) w + (size_t) row * n_in, xf, n_in, lane);
#define GF_CASE(T) case T: return row_dot<T>((const uint8_t*) w + (size_t) row * rbytes<T>(n_in), (const block_q8_1*) xq, n_in, lane);
        GF_CASE(12) GF_CASE(13) GF_CASE(14) GF_CASE(8) GF_CASE(16) GF_CASE(18) GF_CASE(19) GF_CASE(23) GF_CASE(10) GF_CASE(11)
        GF_CASE(17) GF_CASE(22) GF_CASE(21) GF_CASE(29)
#undef GF_CASE
        default: return 0.0f;
    }
}

// One row against ncol q8_1 activations (xs bytes apart) - a verify window's or a draft block's tokens - the whole warp:
// each weight block is read once for all of them (back to back, from L1), where a column loop around row_dot read the
// row again from L2 / DRAM for every column.  Column c's sum is row_dot's for it alone, bit for bit (the same calls in
// the same order).
template <int T>
__dpct_inline__ void row_dot_cols(const uint8_t *row, const uint8_t *x,
                                  int64_t xs, int ncol, int n_in, int lane,
                                  float *s) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c)
            if (c < ncol) s[c] += Fm::dot(row, (const block_q8_1*) (x + c * xs) + kbx * (Fm::qk / 32), kbx, iqs);
    }
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c)
        if (c < ncol) s[c] = warp_sum(s[c]);
}
__dpct_inline__ void row_dot_bf16_cols(const uint16_t *row, const float *x,
                                       int64_t xs, int ncol, int n_in, int lane,
                                       float *s) {
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c) s[c] = 0.0f;
    const sycl::uint4 *r8 = (const sycl::uint4 *)row;
    for (int k = lane; k < n_in / 8; k += 32) {
        const sycl::uint4 w = r8[k];
        const float w0 = sycl::bit_cast<float>(w.x() << 16),
                    w1 = sycl::bit_cast<float>(w.x() & 0xffff0000u);
        const float w2 = sycl::bit_cast<float>(w.y() << 16),
                    w3 = sycl::bit_cast<float>(w.y() & 0xffff0000u);
        const float w4 = sycl::bit_cast<float>(w.z() << 16),
                    w5 = sycl::bit_cast<float>(w.z() & 0xffff0000u);
        const float w6 = sycl::bit_cast<float>(w.w() << 16),
                    w7 = sycl::bit_cast<float>(w.w() & 0xffff0000u);
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c)
            if (c < ncol) {
                const sycl::float4 *x4 = (const sycl::float4 *)(x + c * xs);
                const sycl::float4 a = x4[2 * k], b = x4[2 * k + 1];
                s[c] += w0 * a.x() + w1 * a.y() + w2 * a.z() + w3 * a.w() +
                        w4 * b.x() + w5 * b.y() + w6 * b.z() + w7 * b.w();
            }
    }
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c)
        if (c < ncol) s[c] = warp_sum(s[c]);
}

// ---------------------------------------------------------------- multi-job GEMV
struct MvBatch {
    MvJob j[kMaxMvJobs];
    int blk_end[kMaxMvJobs];
    int n;
    const int* skip;   // set_skip's flag (nullptr: none)
};

// set_skip: the calling thread's flag for mv / moe_gate_up / moe_down (a pipelined window's enqueue threads)
thread_local const int* g_skip = nullptr;

__dpct_inline__ void skip_gate_kernel(const volatile int *host_from, int t,
                                      int *flag) {
    *flag = maya::gpuport::sys_load_mapped((const int *)host_from) <= t ? 1 : 0;
}
constexpr int MV_ROWS = 8;   // rows (warps) per block

// a GEMV's output: alpha * s + bias, the product rounded and then the sum, in every GEMV kernel alike - left to the
// compiler, the two were fused in some kernels and not in others (CUDA: none of the one-activation ones; ROCm: it
// depended on the instantiation), so a batched output could differ in its last bit from the same one alone.  Without a
// bias (every call of the decode) both ways give the same bits.
__dpct_inline__ float mv_out(float alpha, float s, float bias) {
#if defined(MAYA_USE_HIP)
    float m = alpha * s;
    asm volatile("" : "+v"(m));   // the product materialised: never fused with the sum
    return m + bias;
#else
    return maya::gpuport::fadd_rn(maya::gpuport::fmul_rn(alpha, s), bias);
#endif
}

__dpct_inline__ void mv_kernel(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= J.n_out) return;
    const float s = any_row_dot(J.type, J.w, row, J.xq, J.xf, J.n_in, lane);
    if (lane == 0) J.y[row] = mv_out(J.alpha, s, J.bias ? J.bias[row] : 0.0f);
}

// ... several columns (a verify window's tokens) of a type the tiled kernels below do not take, or every type with
// MAYA_GLM_MV_TILED=0: kernels of their own, so the one-column kernels keep their registers and their speed
__dpct_inline__ void mv_kernel_cols(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= J.n_out) return;
    if (J.type == kTypeBF16) {
        float s[kMaxMvCols];
        row_dot_bf16_cols((const uint16_t*) J.w + (size_t) row * J.n_in, J.xf, J.xf_cstride, J.ncol, J.n_in, lane, s);
        if (lane == 0)
#pragma unroll
            for (int c = 0; c < kMaxMvCols; ++c)
                if (c < J.ncol) J.y[c * J.y_cstride + row] = mv_out(J.alpha, s[c], J.bias ? J.bias[row] : 0.0f);
        return;
    }
    for (int c = 0; c < J.ncol; ++c) {   // (the other types: the row's later columns read its weights from cache)
        const float s = any_row_dot(J.type, J.w, row, (const uint8_t*) J.xq + c * J.xq_cstride,
                                    J.xf + c * J.xf_cstride, J.n_in, lane);
        if (lane == 0) J.y[c * J.y_cstride + row] = mv_out(J.alpha, s, J.bias ? J.bias[row] : 0.0f);
    }
}

// ... the same for jobs of ONE quantized type: compiled for that type alone (the switch over every type costs the
// generic kernel registers and occupancy - a Q6_K 8192 x 4096 GEMV on a V100: 53.4 -> 47.8 us, the same arithmetic)
template <int T>
void mv_kernel_t(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= J.n_out) return;
    const float s = row_dot<T>((const uint8_t*) J.w + (size_t) row * rbytes<T>(J.n_in), (const block_q8_1*) J.xq,
                               J.n_in, lane);
    if (lane == 0) J.y[row] = mv_out(J.alpha, s, J.bias ? J.bias[row] : 0.0f);
}
template <int T>
__dpct_inline__ void mv_kernel_t_cols(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= J.n_out) return;
    float s[kMaxMvCols];
    row_dot_cols<T>((const uint8_t*) J.w + (size_t) row * rbytes<T>(J.n_in), (const uint8_t*) J.xq, J.xq_cstride, J.ncol,
                    J.n_in, lane, s);
    if (lane == 0)
#pragma unroll
        for (int c = 0; c < kMaxMvCols; ++c)
            if (c < J.ncol) J.y[c * J.y_cstride + row] = mv_out(J.alpha, s[c], J.bias ? J.bias[row] : 0.0f);
}

// ---------------------------------------------------------------- the same GEMVs for NT activations at once (mv_nt)
// Several conversations' tokens through one layer: activation t is xs q8_1 blocks (or n_in floats) after activation
// t - 1, output t n_out floats after output t - 1.  Each lane makes row_dot's calls in row_dot's order for every
// activation, and each sum ends in the same warp_sum, so column t is bit for bit the one-activation kernel's; the
// weight row is fetched from memory once for all NT.  Separate kernels: the one-activation ones keep their registers.
template <int T, int NT>
__dpct_inline__ void row_dot_nt(const uint8_t *row, const block_q8_1 *x,
                                size_t xs, int n_in, int lane, float (&s)[NT]) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
#pragma unroll
        /* DPCT1084: The function call "F::dot" has multiple migration results in different template instantiations that could not be unified. You may need to adjust the code. */
        for (int t = 0; t < NT; ++t) acc[t] +=
            Fm::dot(row, x + (size_t)t * xs + kbx * (Fm::qk / 32), kbx, iqs);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
template <int NT>
__dpct_inline__ void row_dot_f32_nt(const float *row, const float *x, int n_in,
                                    int lane, float (&s)[NT]) {
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const sycl::float4 *r4 = (const sycl::float4 *)row;
    for (int k = lane; k < n_in / 4; k += 32) {
        const sycl::float4 a = r4[k];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const sycl::float4 b =
                ((const sycl::float4 *)(x + (size_t)t * n_in))[k];
            acc[t] +=
                a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
template <int NT>
__dpct_inline__ void row_dot_bf16_nt(const uint16_t *row, const float *x,
                                     int n_in, int lane, float (&s)[NT]) {
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const sycl::uint4 *r8 = (const sycl::uint4 *)row;
    for (int k = lane; k < n_in / 8; k += 32) {
        const sycl::uint4 w = r8[k];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const sycl::float4 *x4 =
                (const sycl::float4 *)(x + (size_t)t * n_in);
            const sycl::float4 a = x4[2 * k], b = x4[2 * k + 1];
            acc[t] += sycl::bit_cast<float>(w.x() << 16) * a.x() +
                      sycl::bit_cast<float>(w.x() & 0xffff0000u) * a.y() +
                      sycl::bit_cast<float>(w.y() << 16) * a.z() +
                      sycl::bit_cast<float>(w.y() & 0xffff0000u) * a.w() +
                      sycl::bit_cast<float>(w.z() << 16) * b.x() +
                      sycl::bit_cast<float>(w.z() & 0xffff0000u) * b.y() +
                      sycl::bit_cast<float>(w.w() << 16) * b.z() +
                      sycl::bit_cast<float>(w.w() & 0xffff0000u) * b.w();
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
template <int NT>
__dpct_inline__ void any_row_dot_nt(int type, const void *w, int row,
                                    const void *xq, const float *xf, int n_in,
                                    int lane, float (&s)[NT]) {
    switch (type) {
        case kTypeF32: row_dot_f32_nt<NT>((const float*) w + (size_t) row * n_in, xf, n_in, lane, s); return;
        case kTypeBF16: row_dot_bf16_nt<NT>((const uint16_t*) w + (size_t) row * n_in, xf, n_in, lane, s); return;
#define GF_CASE_NT(T)                                                                                               \
    case T:                                                                                                         \
        row_dot_nt<T, NT>((const uint8_t*) w + (size_t) row * rbytes<T>(n_in), (const block_q8_1*) xq,             \
                          (size_t) (n_in / 32), n_in, lane, s);                                                     \
        return;
        GF_CASE_NT(12) GF_CASE_NT(13) GF_CASE_NT(14) GF_CASE_NT(8) GF_CASE_NT(16) GF_CASE_NT(18) GF_CASE_NT(19)
        GF_CASE_NT(23) GF_CASE_NT(10) GF_CASE_NT(11) GF_CASE_NT(17) GF_CASE_NT(22) GF_CASE_NT(21) GF_CASE_NT(29)
#undef GF_CASE_NT
        default:
#pragma unroll
            for (int t = 0; t < NT; ++t) s[t] = 0.0f;
    }
}
template <int NT>
__dpct_inline__ void mv_kernel_nt(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= J.n_out) return;
    float s[NT];
    any_row_dot_nt<NT>(J.type, J.w, row, J.xq, J.xf, J.n_in, lane, s);
    if (lane == 0) {
        const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, s[t], bias);
    }
}
template <int T, int NT>
__dpct_inline__ void mv_kernel_t_nt(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= J.n_out) return;
    float s[NT];
    row_dot_nt<T, NT>((const uint8_t*) J.w + (size_t) row * rbytes<T>(J.n_in), (const block_q8_1*) J.xq,
                      (size_t) (J.n_in / 32), J.n_in, lane, s);
    if (lane == 0) {
        const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, s[t], bias);
    }
}

// ---- several columns (a verify window's, a draft block's tokens) of a Q8_0 matrix on the tensor cores (sm_80+:
// mma.sync m16n8k32 s8): a block takes 16 rows, its 8 warps split the row's 32-value blocks, each block's 16 x 32 weights
// against 8 columns' q8_1 values in one int8 MMA, scaled by the two blocks' d and summed in float; the warps' partials
// meet in shared memory.  The dp4a GEMV's per-column work grew linearly with the columns (8 columns ~3x one, however
// the loads were arranged); this one reads the weights once at the memory's speed.  The sums are not the single
// column's bit for bit (the order differs) - the same value to float rounding.
constexpr int MMA_W = 8;   // warps a block

/* DPCT1110: The total declared local variable size in device function mvc_mma_q8_0 exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mvc_mma_q8_0(const MAYA_GRID_CONSTANT MvBatch b) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800 &&      \
    !defined(MAYA_USE_HIP)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[MMA_W][16][kMaxMvCols + 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = item_ct1.get_local_id(2) >> 5,
              lane = item_ct1.get_local_id(2) & 31, g = lane >> 2,
              tig = lane & 3;
    const int nb = J.n_in / 32, ncol = J.ncol, ntiles = (ncol + 7) / 8;
    const size_t rb = (size_t) nb * sizeof(block_q8_0);
    const block_q8_0 *wa =
        (const block_q8_0 *)((const uint8_t *)J.w +
                             (size_t)sycl::min(row0 + g, J.n_out - 1) * rb);
    const block_q8_0 *wb =
        (const block_q8_0 *)((const uint8_t *)J.w +
                             (size_t)sycl::min(row0 + g + 8, J.n_out - 1) * rb);
    const uint8_t* xq = (const uint8_t*) J.xq;
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    // MMA_U consecutive blocks a warp at a time, their loads first (one 34-byte block a row a step left too little in
    // flight: 154880 x 4096, 8 columns, RTX 3090 1254 -> 1133 us, RTX 5060 Ti 2038 -> 1725; eight blocks: 1183 / 1714)
    constexpr int MMA_U = 4;
    for (int kb0 = warp * MMA_U; kb0 < nb; kb0 += MMA_W * MMA_U) {
        int qa[MMA_U][4];
        float dd[MMA_U][2];
#pragma unroll
        for (int u = 0; u < MMA_U; ++u) {
            const int kb = sycl::min(kb0 + u, nb - 1);
            qa[u][0] = get_int_b2(wa[kb].qs, tig);
            qa[u][2] = get_int_b2(wa[kb].qs, 4 + tig);
            qa[u][1] = get_int_b2(wb[kb].qs, tig);
            qa[u][3] = get_int_b2(wb[kb].qs, 4 + tig);
            dd[u][0] = sycl::vec<sycl::half, 1>(wa[kb].d)
                           .convert<float, sycl::rounding_mode::automatic>()[0];
            dd[u][1] = sycl::vec<sycl::half, 1>(wb[kb].d)
                           .convert<float, sycl::rounding_mode::automatic>()[0];
        }
#pragma unroll
        for (int u = 0; u < MMA_U; ++u) {
        const int kb = kb0 + u;
        if (kb >= nb) break;
        const int a0 = qa[u][0], a1 = qa[u][1], a2 = qa[u][2], a3 = qa[u][3];
        const float da = dd[u][0], db = dd[u][1];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (t >= ntiles) break;
            const block_q8_1 *xb =
                (const block_q8_1 *)(xq +
                                     (int64_t)sycl::min(8 * t + g, ncol - 1) *
                                         J.xq_cstride) +
                kb;
            const int b0 = ((const int*) xb->qs)[tig], b1 = ((const int*) xb->qs)[4 + tig];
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
            const float dx0 =
                ((const block_q8_1 *)(xq + (int64_t)sycl::min(8 * t + 2 * tig,
                                                              ncol - 1) *
                                               J.xq_cstride) +
                 kb)
                    ->ds[0];
            const float dx1 =
                ((const block_q8_1 *)(xq + (int64_t)sycl::min(
                                               8 * t + 2 * tig + 1, ncol - 1) *
                                               J.xq_cstride) +
                 kb)
                    ->ds[0];
            acc[t][0] += da * dx0 * (float) c0;
            acc[t][1] += da * dx1 * (float) c1;
            acc[t][2] += db * dx0 * (float) c2;
            acc[t][3] += db * dx1 * (float) c3;
        }
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        red[warp][g][8 * t + 2 * tig] = acc[t][0];
        red[warp][g][8 * t + 2 * tig + 1] = acc[t][1];
        red[warp][g + 8][8 * t + 2 * tig] = acc[t][2];
        red[warp][g + 8][8 * t + 2 * tig + 1] = acc[t][3];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int i = item_ct1.get_local_id(2); i < 16 * kMaxMvCols;
         i += item_ct1.get_local_range(2)) {
        const int rr = i / kMaxMvCols, cc = i % kMaxMvCols;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < MMA_W; ++w) v += red[w][rr][cc];
        J.y[cc * J.y_cstride + row0 + rr] = J.alpha * v + (J.bias ? J.bias[row0 + rr] : 0.0f);
    }
#endif
}

// ---- several columns of a Q4_K matrix on the tensor cores, for jobs that allow float-rounding differences
// (MvJob::approx: a drafter's GEMVs).  A block takes 16 rows, its warps split the rows' 256-value super-blocks; each
// 32-value sub-block's 16 x 32 weights (4-bit, widened to int8) against 8 columns' q8_1 values in one mma.sync
// m16n8k32, then its scale and min in float (the min against the block's int8 sum, as the dp4a kernel).  A lane's eight k slots are eight
// consecutive values - one 8-byte load of the packed pair of sub-blocks, the activations in the same order.  The
// dp4a kernel re-reads every column's activations for each pair of rows (8 columns: ~half the memory's speed)
template <int NT>
/* DPCT1110: The total declared local variable size in device function mvc_mma_q4_K exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mvc_mma_q4_K(const MAYA_GRID_CONSTANT MvBatch b) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800 &&      \
    !defined(MAYA_USE_HIP)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    constexpr int kCols = 8 * NT;
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[MMA_W][16][kCols + 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 = (bid - blk0) * 16;
    const int warp = item_ct1.get_local_id(2) >> 5,
              lane = item_ct1.get_local_id(2) & 31, g = lane >> 2,
              tig = lane & 3;
    const int nb = J.n_in / 256, ncol = J.ncol, ntiles = (ncol + 7) / 8;
    const size_t rb = (size_t) nb * sizeof(block_q4_K);
    const block_q4_K *wa =
        (const block_q4_K *)((const uint8_t *)J.w +
                             (size_t)sycl::min(row0 + g, J.n_out - 1) * rb);
    const block_q4_K *wb =
        (const block_q4_K *)((const uint8_t *)J.w +
                             (size_t)sycl::min(row0 + g + 8, J.n_out - 1) * rb);
    const uint8_t* xq = (const uint8_t*) J.xq;
    // this lane's columns: g for the B fragment, 2 tig and 2 tig + 1 for its sums (a padding column re-reads the last)
    const block_q8_1* xg[NT];
    const block_q8_1* xs0[NT];
    const block_q8_1* xs1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        xg[t] =
            (const block_q8_1 *)(xq + (int64_t)sycl::min(8 * t + g, ncol - 1) *
                                          J.xq_cstride);
        xs0[t] = (const block_q8_1 *)(xq + (int64_t)sycl::min(8 * t + 2 * tig,
                                                              ncol - 1) *
                                               J.xq_cstride);
        xs1[t] = (const block_q8_1 *)(xq + (int64_t)sycl::min(
                                               8 * t + 2 * tig + 1, ncol - 1) *
                                               J.xq_cstride);
    }
    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[t][k] = 0.0f;
    for (int kb = warp; kb < nb; kb += MMA_W) {
        sycl::int2 qa[4], qb[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            qa[p] = *(const sycl::int2 *)(wa[kb].qs + 32 * p + 8 * tig);
            /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            qb[p] = *(const sycl::int2 *)(wb[kb].qs + 32 * p + 8 * tig);
        }
        const sycl::float2
            dma =
                (wa[kb].dm)
                    .template convert<float, sycl::rounding_mode::automatic>(),
            dmb =
                (wb[kb].dm)
                    .template convert<float, sycl::rounding_mode::automatic>();
        // the 6-bit scales and mins of the 8 sub-blocks, a byte each (ggml's get_scale_min_k4, four at once)
        const int* sa = (const int*) wa[kb].scales;
        const int* sb = (const int*) wb[kb].scales;
        const int a0s = sa[0], a1s = sa[1], a2s = sa[2], b0s = sb[0], b1s = sb[1], b2s = sb[2];
        const int sc_a[2] = {a0s & 0x3f3f3f3f, (a2s & 0x0f0f0f0f) | ((a0s >> 2) & 0x30303030)};
        const int mn_a[2] = {a1s & 0x3f3f3f3f, ((a2s >> 4) & 0x0f0f0f0f) | ((a1s >> 2) & 0x30303030)};
        const int sc_b[2] = {b0s & 0x3f3f3f3f, (b2s & 0x0f0f0f0f) | ((b0s >> 2) & 0x30303030)};
        const int mn_b[2] = {b1s & 0x3f3f3f3f, ((b2s >> 4) & 0x0f0f0f0f) | ((b1s >> 2) & 0x30303030)};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = j >> 1, sh = 4 * (j & 1), by = 8 * (j & 3);
            const int a0 = (qa[p].x() >> sh) & 0x0f0f0f0f,
                      a2 = (qa[p].y() >> sh) & 0x0f0f0f0f;
            const int a1 = (qb[p].x() >> sh) & 0x0f0f0f0f,
                      a3 = (qb[p].y() >> sh) & 0x0f0f0f0f;
            const float fa = dma.x() * (float)((sc_a[j >> 2] >> by) & 0xff),
                        ma = dma.y() * (float)((mn_a[j >> 2] >> by) & 0xff);
            const float fb = dmb.x() * (float)((sc_b[j >> 2] >> by) & 0xff),
                        mb = dmb.y() * (float)((mn_b[j >> 2] >> by) & 0xff);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if constexpr (NT > 1) { if (t >= ntiles) break; }
                const block_q8_1* xb = xg[t] + kb * 8 + j;
                const int b0 = ((const int*) xb->qs)[2 * tig], b1 = ((const int*) xb->qs)[2 * tig + 1];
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
                // the min term against the block's int8 sum (not the q8_1 block's FP16 sum: it clamps at 65504 and
                // rounds - a drafter's hidden-state cosine fell from 0.995 to 0.954 with it): column 8 t + g's sum
                // over the group's four lanes, then each lane takes its two columns' from their groups
                int sq =
                    dpct::dp4a(b1, 0x01010101, dpct::dp4a(b0, 0x01010101, 0));
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                sq += dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), sq, 1);
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                sq += dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), sq, 2);
                /* DPCT1108: '__shfl_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const float
                    s0 = (float)dpct::experimental::select_from_sub_group(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), sq,
                        8 * tig),
                    s1 = (float)dpct::experimental::select_from_sub_group(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), sq,
                        8 * tig + 4);
                const float d0 = xs0[t][kb * 8 + j].ds[0],
                            d1 = xs1[t][kb * 8 + j].ds[0];
                acc[t][0] += d0 * (fa * (float) c0 - ma * s0);
                acc[t][1] += d1 * (fa * (float) c1 - ma * s1);
                acc[t][2] += d0 * (fb * (float) c2 - mb * s0);
                acc[t][3] += d1 * (fb * (float) c3 - mb * s1);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        red[warp][g][8 * t + 2 * tig] = acc[t][0];
        red[warp][g][8 * t + 2 * tig + 1] = acc[t][1];
        red[warp][g + 8][8 * t + 2 * tig] = acc[t][2];
        red[warp][g + 8][8 * t + 2 * tig + 1] = acc[t][3];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int i = item_ct1.get_local_id(2); i < 16 * kCols;
         i += item_ct1.get_local_range(2)) {
        const int rr = i / kCols, cc = i % kCols;
        if (cc >= ncol || row0 + rr >= J.n_out) continue;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < MMA_W; ++w) v += red[w][rr][cc];
        J.y[cc * J.y_cstride + row0 + rr] = J.alpha * v + (J.bias ? J.bias[row0 + rr] : 0.0f);
    }
#endif
}

// ---- several columns, register-blocked dp4a (any device; bit for bit the single-column kernel's sums): a warp takes
// MVC_R rows at once, each lane decodes its weight call of every row ONCE (DecW<T>) and loads each column's values for
// the call ONCE (DecW<T>::load_x) for all of them - NC columns, a compile-time 2 / 4 / 8 / 16 (the job's ncol rounded
// up: a padding column re-reads the last one and is not stored).  Each lane visits its k steps in row_dot's order with
// the same arithmetic, so a (row, column) sum is the single-column kernel's.
constexpr int MVC_R = 4;   // rows a warp - 2 for Q8_0 / Q4_K from 8 columns (four rows of those ran out of registers:
                           // 8 columns took 2.7x the time of 4; with two, 1.6-1.8x), Q6_K keeps four (two: slower);
                           // Q5_K (DecW<13>: Q4_K's registers plus the fifth bit) takes Q4_K's rows
constexpr int mvc_rows(int type, int nc) { return nc >= 8 && type != 14 ? 2 : MVC_R; }

template <int T, int NC, int R = mvc_rows(T, NC)>
/* DPCT1110: The total declared local variable size in device function mvc_kernel_t exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mvc_kernel_t(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    using Fm = F<T>;
    using D = DecW<T>;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row0 =
        ((bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5)) * R;
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row0 >= J.n_out) return;
    const int ncol = J.ncol;
    const size_t rb = rbytes<T>(J.n_in);
    const uint8_t* w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] =
        (const uint8_t *)J.w + (size_t)sycl::min(row0 + r, J.n_out - 1) * rb;
    const uint8_t* xc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) xc[c] =
        (const uint8_t *)J.xq + (int64_t)sycl::min(c, ncol - 1) * J.xq_cstride;
    float s[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
    const int nk = (J.n_in / Fm::qk) * Fm::ipb;
    for (int k = lane; k < nk; k += 32) {
        const int kbx = k / Fm::ipb, iqs = Fm::step * (k % Fm::ipb);
        D dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) dw[r].load(w[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const typename D::X xv = D::load_x((const block_q8_1*) xc[c] + kbx * (Fm::qk / 32), iqs);
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += dw[r].dot(xv);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_sum(s[r][c]);
            if (lane == 0 && c < ncol && row0 + r < J.n_out)
                J.y[c * J.y_cstride + row0 + r] = mv_out(J.alpha, v, J.bias ? J.bias[row0 + r] : 0.0f);
        }
}

// The kernels above are compiled for 2 / 4 / 8 / 16 columns, so a window of 3 or 5 tokens computes padding columns it
// never stores: at 3 columns a quarter of the dot work.  mvc_exact_cols: this device takes a kernel compiled for
// exactly 3 / 5 columns instead - the same rows a warp as its 4 / 8-column kernel (so mv()'s blocks do not change) and
// the same arithmetic per (row, column), so every sum is bit for bit the padded kernel's.  Tesla V100, one 8192 x 4096
// GEMV, us (padded -> exact): 3 columns Q6_K 74 -> 62, Q4_K 61 -> 48, Q8_0 78 -> 63; 5 columns Q6_K 138 -> 133, Q4_K
// 129 -> 72, Q8_0 140 -> 122.  6 and 7 columns keep the 8-column kernel (exact kernels measured there: Q6_K 6 columns
// 140 -> 190, the rest within noise or mixed).  On by default on compute capability 7.0 only (the one measured);
// MAYA_GLM_MV_EXACT_COLS=1 turns it on on any NVIDIA card, =0 off (A/B).  Not compiled for AMD.
bool mvc_exact_cols() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    static int cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0, minor = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        const char* v = getenv("MAYA_GLM_MV_EXACT_COLS");
        const bool on = v != nullptr ? std::atoi(v) != 0 : (major == 7 && minor == 0);
        cache[dev] = on ? 1 : 2;
    }
    return cache[dev] == 1;
#endif
}

template <int T>
void mvc_launch(const MvBatch &b, int blocks, int nc, dpct::queue_ptr s) {
#if !defined(MAYA_USE_HIP)
    if ((nc == 3 || nc == 5) && mvc_exact_cols()) {
        if (nc == 3) {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<
                class mvc_kernel_t_b20aa1, dpct_kernel_scalar<T>,
                dpct_kernel_scalar<3>, dpct_kernel_scalar<mvc_rows(T, 4)>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mvc_kernel_t<T, 3, mvc_rows(T, 4)>(b);
                    });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<
                class mvc_kernel_t_b3697b, dpct_kernel_scalar<T>,
                dpct_kernel_scalar<5>, dpct_kernel_scalar<mvc_rows(T, 8)>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mvc_kernel_t<T, 5, mvc_rows(T, 8)>(b);
                    });
        }
        return;
    }
#endif
    if (nc <= 2) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->/* DPCT1050: The template argument of the dpct_kernel_name could not be deduced. You need to update this code. */
            parallel_for<
                dpct_kernel_name<class mvc_kernel_t_28d894,
                                 dpct_kernel_scalar<T>, dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mvc_kernel_t<T, 2>(b);
                    });
    } else if (nc <= 4) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->/* DPCT1050: The template argument of the dpct_kernel_name could not be deduced. You need to update this code. */
            parallel_for<
                dpct_kernel_name<class mvc_kernel_t_44ab84,
                                 dpct_kernel_scalar<T>, dpct_kernel_scalar<4>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mvc_kernel_t<T, 4>(b);
                    });
    } else if (nc <= 8) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->/* DPCT1050: The template argument of the dpct_kernel_name could not be deduced. You need to update this code. */
            parallel_for<
                dpct_kernel_name<class mvc_kernel_t_5b79cc,
                                 dpct_kernel_scalar<T>, dpct_kernel_scalar<8>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mvc_kernel_t<T, 8>(b);
                    });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->/* DPCT1050: The template argument of the dpct_kernel_name could not be deduced. You need to update this code. */
            parallel_for<
                dpct_kernel_name<class mvc_kernel_t_30bdd6,
                                 dpct_kernel_scalar<T>, dpct_kernel_scalar<16>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mvc_kernel_t<T, 16>(b);
                    });
    }
}

// whether this device has the int8 mma.sync of the tensor-core GEMVs (NVIDIA sm_80+), asked once per device
bool mma_arch() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    static int cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0;
        major = dpct::get_device(dev).get_major_version();
        static const bool off = getenv("MAYA_GLM_MV_APPROX") != nullptr && std::atoi(getenv("MAYA_GLM_MV_APPROX")) == 0;
        cache[dev] = major >= 8 && !off ? 1 : 2;
    }
    return cache[dev] == 1;
#endif
}

// whether this device runs mvc_mma_q8_0 (NVIDIA sm_80+), asked once per device
bool mma_ok() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    static int cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0;
        major = dpct::get_device(dev).get_major_version();
        cache[dev] = 2;
        if (const char* v = getenv("MAYA_GLM_MV_MMA")) cache[dev] = std::atoi(v) != 0 && major >= 8 ? 1 : 2;
    }
    return cache[dev] == 1;
#endif
}

// cc 6.0 (Tesla P100 / PH402, GP100 - no dp4a, the VMAD emulation): the one-column Q6_K GEMV (the KDA / DSA
// projections, the shared experts' gate/up, the dense FFN, the head - ~2/3 of a decode token's bytes) runs at
// 135-150 GB/s of the 732 in mv_kernel_t, bound by its loads: a lane's call reads its weights in seven 8- and 16-bit
// pieces (the 210-byte blocks are only 2-aligned), the instructions' arithmetic does not matter (an exact rewrite of
// the integer work, 66 -> 52 SASS a row and call, changed nothing).  mv_q6_p100_kernel: a warp takes R rows, reads
// each row's block as 53 aligned words (two coalesced loads a lane) and hands every lane its call's fields with six
// shuffles; the activation is staged in shared memory once per block.  Each lane then makes dot_q6_K's calls in
// row_dot's order with the same ints and floats (DecW<14>), so every row's sum is mv_kernel_t's bit for bit.  On a
// PH402 die, us (mv_kernel_t -> this): the KDA q/k/v 24576 x 4096 561 -> 389, attn_output 4096 x 16384 406 -> 279,
// q_b 16384 x 1536 142 -> 105, the shared expert's gate/up 4096 x 4096 106 -> 79, q_a + kv_a 2048 x 4096 59 -> 48
// (R = 2), the FFN 12288 x 4096 287 -> 204, the head 154880 x 4096 3466 -> 2362.
// p100_mv_mode: 0 off (mv_kernel_t; MAYA_GLM_MV_P100=0), else R by the launch's rows (MAYA_GLM_MV_P100_R=2 / 4
// forces one), asked once per device
#if !defined(MAYA_USE_HIP)
// a Q6_K block's 53 words, two a lane: w0 = word lane, w1 = word 32 + lane (lanes 0-20) of the words starting sh = the
// block's address mod 4 (0 or 2) bytes before it; its first / last half word read as a half, so nothing outside the
// block is read
__dpct_inline__ void q6_words(const uint8_t *s, int lane, uint32_t &w0,
                              uint32_t &w1, int &sh) {
    sh = (int) ((uintptr_t) s & 3);
    const uint32_t* a = (const uint32_t*) (s - sh);
    w0 = (lane == 0 && sh) ? (uint32_t) (*(const uint16_t*) s) << 16 : a[lane];
    w1 = lane > 20 ? 0u : (lane == 20 && !sh) ? (uint32_t) * (const uint16_t*) (s + 208) : a[32 + lane];
}
// DecW<14>::load's fields for iqs = lane from the block's words (q6_words; the whole warp, the same block)
__dpct_inline__ void q6_fields(DecW<14> &D, uint32_t w0, uint32_t w1, int sh,
                               int lane) {
    const int f = 8 * sh;
    /* DPCT1108: '__shfl_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    const uint32_t nx = dpct::experimental::select_from_sub_group(
        0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
        lane == 0 ? w1 : w0, (lane + 1) & 31);
    /* DPCT1017: The dpct::funnelshift_r call is used instead of the __funnelshift_r call. These two calls do not provide exactly the same functionality. Check the potential precision and/or performance issues for the generated code. */
    const int vl = (int)dpct::funnelshift_r(w0, nx, f); // ql int lane
    const int qi = 8 * (lane / 16) + lane % 8;          // qh int qi
    /* DPCT1108: '__shfl_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    /* DPCT1121: Make sure that the "w1" which is used in the SYCL group function/algorithm is initialized. */
    const uint32_t h0 = dpct::experimental::select_from_sub_group(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), w1,
                       qi),
                   h1 = dpct::experimental::select_from_sub_group(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), w1,
                       qi + 1);
    /* DPCT1017: The dpct::funnelshift_r call is used instead of the __funnelshift_r call. These two calls do not provide exactly the same functionality. Check the potential precision and/or performance issues for the generated code. */
    const int vh =
        (int)dpct::funnelshift_r(h0, h1, f) >> (2 * ((lane % 16) / 8));
    const int sb = 8 * (lane / 16) + (lane % 16) / 4 + sh;   // scales[so] and [so + 4] (bytes 192 +)
    /* DPCT1108: '__shfl_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    /* DPCT1121: Make sure that the "w1" which is used in the SYCL group function/algorithm is initialized. */
    const uint32_t s0 = dpct::experimental::select_from_sub_group(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), w1,
                       16 + (sb >> 2)),
                   s1 = dpct::experimental::select_from_sub_group(
                       0xffffffffu,
                       sycl::ext::oneapi::this_work_item::get_sub_group(), w1,
                       17 + (sb >> 2));
    D.sc[0] = (int) (int8_t) (s0 >> (8 * (sb & 3)));
    D.sc[1] = (int) (int8_t) (s1 >> (8 * (sb & 3)));
    /* DPCT1108: '__shfl_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    /* DPCT1121: Make sure that the "w1" which is used in the SYCL group function/algorithm is initialized. */
    const uint32_t dw = dpct::experimental::select_from_sub_group(
        0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), w1,
        20); // d (bytes 208-209)
    D.d = sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(
                                       (unsigned short)(dw >> f)))
              .convert<float, sycl::rounding_mode::automatic>()[0];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if GLMF_SM60
        D.vi[i] = q6_m32(vil | vih);   // (as DecW<14>::load)
#else
        D.vi[i] = dpct::vectorized_binary<sycl::char4>(vil | vih, 0x20202020,
                                                       dpct::sub_sat());
#endif
    }
}
// R rows a warp (MV_ROWS warps a block); dynamic shared memory: the largest job's n_in / 32 q8_1 blocks
template <int R>
/* DPCT1110: The total declared local variable size in device function mv_q6_p100_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mv_q6_p100_kernel(const MAYA_GRID_CONSTANT MvBatch b,
                                       uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    auto mvq6_xs = (int *)dpct_local;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    {
        const int nw = (J.n_in / 32) * (int) (sizeof(block_q8_1) / 4);
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < nw;
             i += item_ct1.get_local_range(2))
            mvq6_xs[i] = ((const int *)J.xq)[i];
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const block_q8_1* xq = (const block_q8_1*) mvq6_xs;
    const int row0 =
        ((bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5)) * R;
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row0 >= J.n_out) return;
    const size_t rb = rbytes<14>(J.n_in);
    const uint8_t* w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] =
        (const uint8_t *)J.w + (size_t)sycl::min(row0 + r, J.n_out - 1) * rb;
    float s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) s[r] = 0.0f;
    const int nk = (J.n_in / 256) * 32;   // (a multiple of 32: every lane makes the same trips, the shuffles' warp whole)
    for (int k = lane; k < nk; k += 32) {
        const int kbx = k / 32, iqs = k % 32;
        uint32_t w0[R], w1[R];
        int sh[R];
#pragma unroll
        for (int r = 0; r < R; ++r) q6_words(w[r] + (size_t) kbx * sizeof(block_q6_K), lane, w0[r], w1[r], sh[r]);
        DecW<14> dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) q6_fields(dw[r], w0[r], w1[r], sh[r], lane);
        const DecW<14>::X xv = DecW<14>::load_x(xq + kbx * 8, iqs);
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] += dw[r].dot(xv);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_sum(s[r]);
        if (lane == 0 && row0 + r < J.n_out) J.y[row0 + r] = mv_out(J.alpha, v, J.bias ? J.bias[row0 + r] : 0.0f);
    }
}
#endif
// moe_gate_up on cc 6.0 stages the layer input in shared memory (MAYA_GLM_GU_STAGE=0: it reads it from global)
bool sm60_gu_stage() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    static int cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return false;
    if (cache[dev] == 0) {
        int major = 0, minor = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        const char* v = getenv("MAYA_GLM_GU_STAGE");
        cache[dev] = major == 6 && minor == 0 && (v == nullptr || std::atoi(v) != 0) ? 1 : 2;
    }
    return cache[dev] == 1;
#endif
}
int p100_mv_mode() {
#if defined(MAYA_USE_HIP)
    return 0;
#else
    static int cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return 0;
    if (cache[dev] == 0) {
        int major = 0, minor = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        const char* v = getenv("MAYA_GLM_MV_P100");
        const char* rv = getenv("MAYA_GLM_MV_P100_R");
        const int r = rv != nullptr ? std::atoi(rv) : 0;
        const bool on = major == 6 && minor == 0 && (v == nullptr || std::atoi(v) != 0);
        cache[dev] = on ? (r == 2 || r == 4 ? r : 1) : -1;   // 1: by the rows
    }
    return cache[dev] > 0 ? cache[dev] : 0;
#endif
}

// ... BF16 weights against float activations (the routers, the indexer's projections): the same staging, in floats
constexpr int MVC_FTILE = 512;   // floats of every column per tile

/* DPCT1110: The total declared local variable size in device function mvc_kernel_bf16 exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mvc_kernel_bf16(const MAYA_GRID_CONSTANT MvBatch b,
                                     uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    auto mvc_smem = (uint8_t *)dpct_local;
    float* sx = (float*) mvc_smem;   // [ncol][MVC_FTILE]
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * MV_ROWS + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    const int ncol = J.ncol;
    const bool live = row < J.n_out;
    const sycl::uint4 *r8 =
        (const sycl::uint4 *)((const uint16_t *)J.w +
                              (size_t)(live ? row : 0) * J.n_in);
    float s[kMaxMvCols];
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c) s[c] = 0.0f;
    int k = lane;   // this lane's next group of 8 values (row_dot_bf16's order)
    for (int t0 = 0; t0 < J.n_in; t0 += MVC_FTILE) {
        const int tn = sycl::min(MVC_FTILE, J.n_in - t0);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int i = item_ct1.get_local_id(2); i < ncol * (tn / 4);
             i += item_ct1.get_local_range(2)) {
            const int c = i / (tn / 4), r = i % (tn / 4);
            ((sycl::float4 *)(sx + c * MVC_FTILE))[r] =
                ((const sycl::float4 *)(J.xf + c * J.xf_cstride + t0))[r];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (!live) continue;
        const int k_end = (t0 + tn) / 8;
        for (; k < k_end; k += 32) {
            const sycl::uint4 wv = r8[k];
            const float w0 = sycl::bit_cast<float>(wv.x() << 16),
                        w1 = sycl::bit_cast<float>(wv.x() & 0xffff0000u);
            const float w2 = sycl::bit_cast<float>(wv.y() << 16),
                        w3 = sycl::bit_cast<float>(wv.y() & 0xffff0000u);
            const float w4 = sycl::bit_cast<float>(wv.z() << 16),
                        w5 = sycl::bit_cast<float>(wv.z() & 0xffff0000u);
            const float w6 = sycl::bit_cast<float>(wv.w() << 16),
                        w7 = sycl::bit_cast<float>(wv.w() & 0xffff0000u);
            const int o = 8 * k - t0;
#pragma unroll
            for (int c = 0; c < kMaxMvCols; ++c)
                if (c < ncol) {
                    const sycl::float4 a =
                        *(const sycl::float4 *)(sx + c * MVC_FTILE + o);
                    const sycl::float4 bb =
                        *(const sycl::float4 *)(sx + c * MVC_FTILE + o + 4);
                    s[c] += w0 * a.x() + w1 * a.y() + w2 * a.z() + w3 * a.w() +
                            w4 * bb.x() + w5 * bb.y() + w6 * bb.z() +
                            w7 * bb.w();
                }
        }
    }
    if (!live) return;
#pragma unroll
    for (int c = 0; c < kMaxMvCols; ++c)
        if (c < ncol) {
            const float v = warp_sum(s[c]);
            if (lane == 0) J.y[c * J.y_cstride + row] = mv_out(J.alpha, v, J.bias ? J.bias[row] : 0.0f);
        }
}
#if !defined(MAYA_USE_HIP)
static int bf16_w1_sms() {
    static std::atomic<int> cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) {
        int sms = 0;
        sms = dpct::get_device(dev).get_max_compute_units();
        return sms > 0 ? sms : 1;
    }
    int v = cache[dev].load(std::memory_order_acquire);
    if (v == 0) {
        v = dpct::get_device(dev).get_max_compute_units();
        v = v > 0 ? v : 1;
        cache[dev].store(v, std::memory_order_release);
    }
    return v;
}

static bool bf16_w1_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_MV_BF16_W1");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// 1-row-per-block, 2-cols-per-warp 4x-unrolled BF16 GEMV for small-row projections (router / KDA / DSA gates)
/* DPCT1110: The total declared local variable size in device function mvc_kernel_bf16_w1 exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mvc_kernel_bf16_w1(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = bid - blk0;
    const int warp = item_ct1.get_local_id(2) >> 5;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int c0 = 2 * warp;
    if (row >= J.n_out || c0 >= J.ncol) return;
    const bool has1 = (c0 + 1) < J.ncol;
    const sycl::uint4 *__restrict__ r8 =
        (const sycl::uint4 *)((const uint16_t *)J.w + (size_t)row * J.n_in);
    const float* __restrict__ x0 = J.xf + (int64_t) c0 * J.xf_cstride;
    const float* __restrict__ x1 = has1 ? (J.xf + (int64_t) (c0 + 1) * J.xf_cstride) : x0;
    float s0 = 0.0f, s1 = 0.0f;
    const int nk = J.n_in / 8;
    int k = lane;
    for (; k + 96 < nk; k += 128) {
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 wva[4] = {*(r8 + k), *(r8 + k + 32), *(r8 + k + 64),
                                    *(r8 + k + 96)};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const sycl::uint4 wv = wva[u];
            const float w0 = sycl::bit_cast<float>(wv.x() << 16),
                        w1 = sycl::bit_cast<float>(wv.x() & 0xffff0000u);
            const float w2 = sycl::bit_cast<float>(wv.y() << 16),
                        w3 = sycl::bit_cast<float>(wv.y() & 0xffff0000u);
            const float w4 = sycl::bit_cast<float>(wv.z() << 16),
                        w5 = sycl::bit_cast<float>(wv.z() & 0xffff0000u);
            const float w6 = sycl::bit_cast<float>(wv.w() << 16),
                        w7 = sycl::bit_cast<float>(wv.w() & 0xffff0000u);
            const int o = 8 * (k + u * 32);
            /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            const sycl::float4 a0 = *((const sycl::float4 *)(x0 + o));
            /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            const sycl::float4 b0 = *((const sycl::float4 *)(x0 + o + 4));
            s0 += w0 * a0.x() + w1 * a0.y() + w2 * a0.z() + w3 * a0.w() +
                  w4 * b0.x() + w5 * b0.y() + w6 * b0.z() + w7 * b0.w();
            if (has1) {
                /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
                const sycl::float4 a1 = *((const sycl::float4 *)(x1 + o));
                /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
                const sycl::float4 b1 = *((const sycl::float4 *)(x1 + o + 4));
                s1 += w0 * a1.x() + w1 * a1.y() + w2 * a1.z() + w3 * a1.w() +
                      w4 * b1.x() + w5 * b1.y() + w6 * b1.z() + w7 * b1.w();
            }
        }
    }
    for (; k < nk; k += 32) {
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 wv = *(r8 + k);
        const float w0 = sycl::bit_cast<float>(wv.x() << 16),
                    w1 = sycl::bit_cast<float>(wv.x() & 0xffff0000u);
        const float w2 = sycl::bit_cast<float>(wv.y() << 16),
                    w3 = sycl::bit_cast<float>(wv.y() & 0xffff0000u);
        const float w4 = sycl::bit_cast<float>(wv.z() << 16),
                    w5 = sycl::bit_cast<float>(wv.z() & 0xffff0000u);
        const float w6 = sycl::bit_cast<float>(wv.w() << 16),
                    w7 = sycl::bit_cast<float>(wv.w() & 0xffff0000u);
        const int o = 8 * k;
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::float4 a0 = *((const sycl::float4 *)(x0 + o));
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::float4 b0 = *((const sycl::float4 *)(x0 + o + 4));
        s0 += w0 * a0.x() + w1 * a0.y() + w2 * a0.z() + w3 * a0.w() +
              w4 * b0.x() + w5 * b0.y() + w6 * b0.z() + w7 * b0.w();
        if (has1) {
            /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            const sycl::float4 a1 = *((const sycl::float4 *)(x1 + o));
            /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            const sycl::float4 b1 = *((const sycl::float4 *)(x1 + o + 4));
            s1 += w0 * a1.x() + w1 * a1.y() + w2 * a1.z() + w3 * a1.w() +
                  w4 * b1.x() + w5 * b1.y() + w6 * b1.z() + w7 * b1.w();
        }
    }
    const float v0 = warp_sum(s0);
    if (lane == 0) J.y[c0 * J.y_cstride + row] = mv_out(J.alpha, v0, J.bias ? J.bias[row] : 0.0f);
    if (has1) {
        const float v1 = warp_sum(s1);
        if (lane == 0) J.y[(c0 + 1) * J.y_cstride + row] = mv_out(J.alpha, v1, J.bias ? J.bias[row] : 0.0f);
    }
}

// 1-warp/row 4x-unrolled BF16 GEMV for single-column small-row projections on high-SM GPUs.
/* DPCT1110: The total declared local variable size in device function mv_kernel_bf16_w1 exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mv_kernel_bf16_w1(const MAYA_GRID_CONSTANT MvBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (b.skip != nullptr && *b.skip) return;
    const int bid = item_ct1.get_group(2);
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = bid - blk0;
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= J.n_out) return;
    const sycl::uint4 *__restrict__ r8 =
        (const sycl::uint4 *)((const uint16_t *)J.w + (size_t)row * J.n_in);
    const float* __restrict__ x0 = J.xf;
    float s0 = 0.0f;
    const int nk = J.n_in / 8;
    int k = lane;
    for (; k + 96 < nk; k += 128) {
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 wva[4] = {*(r8 + k), *(r8 + k + 32), *(r8 + k + 64),
                                    *(r8 + k + 96)};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const sycl::uint4 wv = wva[u];
            const float w0 = sycl::bit_cast<float>(wv.x() << 16),
                        w1 = sycl::bit_cast<float>(wv.x() & 0xffff0000u);
            const float w2 = sycl::bit_cast<float>(wv.y() << 16),
                        w3 = sycl::bit_cast<float>(wv.y() & 0xffff0000u);
            const float w4 = sycl::bit_cast<float>(wv.z() << 16),
                        w5 = sycl::bit_cast<float>(wv.z() & 0xffff0000u);
            const float w6 = sycl::bit_cast<float>(wv.w() << 16),
                        w7 = sycl::bit_cast<float>(wv.w() & 0xffff0000u);
            const int o = 8 * (k + u * 32);
            /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            const sycl::float4 a0 = *((const sycl::float4 *)(x0 + o));
            /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
            const sycl::float4 b0 = *((const sycl::float4 *)(x0 + o + 4));
            s0 += w0 * a0.x() + w1 * a0.y() + w2 * a0.z() + w3 * a0.w() +
                  w4 * b0.x() + w5 * b0.y() + w6 * b0.z() + w7 * b0.w();
        }
    }
    for (; k < nk; k += 32) {
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 wv = *(r8 + k);
        const float w0 = sycl::bit_cast<float>(wv.x() << 16),
                    w1 = sycl::bit_cast<float>(wv.x() & 0xffff0000u);
        const float w2 = sycl::bit_cast<float>(wv.y() << 16),
                    w3 = sycl::bit_cast<float>(wv.y() & 0xffff0000u);
        const float w4 = sycl::bit_cast<float>(wv.z() << 16),
                    w5 = sycl::bit_cast<float>(wv.z() & 0xffff0000u);
        const float w6 = sycl::bit_cast<float>(wv.w() << 16),
                    w7 = sycl::bit_cast<float>(wv.w() & 0xffff0000u);
        const int o = 8 * k;
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::float4 a0 = *((const sycl::float4 *)(x0 + o));
        /* DPCT1098: The '*' expression is used instead of the __ldg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::float4 b0 = *((const sycl::float4 *)(x0 + o + 4));
        s0 += w0 * a0.x() + w1 * a0.y() + w2 * a0.z() + w3 * a0.w() +
              w4 * b0.x() + w5 * b0.y() + w6 * b0.z() + w7 * b0.w();
    }
    const float v0 = warp_sum(s0);
    if (lane == 0) J.y[row] = mv_out(J.alpha, v0, J.bias ? J.bias[row] : 0.0f);
}
#endif
#include "glmd_mv_ext.dp.hpp"
#include <time.h>

#include <cmath>
   // glm-dsa B10.6/B10.7: more mv types and the sm_70 GEMV variants (ext_mv)

#if defined(MAYA_USE_HIP)
// ---------------------------------------------------------------- the dense GEMV on RDNA3 (gfx11)
// Q6_K is ~64% of a decode token's bytes (Maya-S: the KDA/DSA projections, the shared experts, the dense FFN and the
// head), and on a Radeon 8065S row_dot<14> ran them at 165-220 GB/s of the 273 the LPDDR5X gives: its loop is not
// unrolled, so each wave keeps ONE 210-byte block (9 loads) in flight and then waits ~1-2 us for it - the APU's
// memory latency, not its bandwidth, set the pace.  These kernels issue the loads of U blocks before the arithmetic of
// the first, give a wave R output rows that share one activation load, and do Q6_K's "-32" with a second dot instead
// of __vsubss4's ten-instruction SWAR emulation (q - 32 never saturates: sum (q - 32) u = sum q u + sum (-32) u, both
// exact in v_dot4_i32_iu8).  Every row's value is still dot_q6_K's arithmetic in row_dot's order - lane L takes iqs L
// of every super-block, the blocks in order, then warp_sum - so the outputs are bit for bit mv_kernel_t's.
struct Q6W {   // one lane's share of one Q6_K super-block (dot_q6_K's loads)
    int vl, vh, sc0, sc1;
    float d;
};
struct Q6X {   // ... and of the q8_1 activation blocks it meets
    int u0, u1;
    float d0, d1;
};
__device__ __forceinline__ Q6W q6_wload(const block_q6_K* w, int lane) {
    Q6W r;
    r.vl = get_int_b2(w->ql, lane);
    r.vh = get_int_b2(w->qh, 8 * (lane / 16) + lane % 8) >> (2 * ((lane % 16) / 8));
    const int8_t* sc = w->scales + 8 * (lane / 16) + (lane % 16) / 4;
    r.sc0 = sc[0];
    r.sc1 = sc[4];
    r.d = __half2float(w->d);
    return r;
}
__device__ __forceinline__ Q6X q6_xload(const block_q8_1* x, int lane) {   // x: the super-block's 8 q8_1 blocks
    const block_q8_1* b = x + 4 * (lane / 16) + (lane % 16) / 8;
    Q6X r;
    r.u0 = ((const int*) b[0].qs)[lane % 8];
    r.d0 = __low2float(b[0].ds);
    r.u1 = ((const int*) b[2].qs)[lane % 8];
    r.d1 = __low2float(b[2].ds);
    return r;
}
// sum (q_i - 32) u_i for four 6-bit q: __dp4a(__vsubss4(q, 0x20202020), u, 0) without the SWAR subtract
__device__ __forceinline__ int q6_idot(int q, int u) {
#if __has_builtin(__builtin_amdgcn_sudot4) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(true, (int) 0xe0e0e0e0u, true, u, __builtin_amdgcn_sudot4(false, q, true, u, 0, false),
                                   false);
#else
    return __dp4a(__vsubss4(q, 0x20202020), u, 0);
#endif
}
// dot_q6_K's float arithmetic, term for term (the same products, sums and order)
__device__ __forceinline__ float q6_val(const Q6W& w, const Q6X& x) {
    float sumf = 0.0f;
    sumf += x.d0 * (q6_idot((w.vl & 0x0f0f0f0f) | ((w.vh << 4) & 0x30303030), x.u0) * w.sc0);
    sumf += x.d1 * (q6_idot(((w.vl >> 4) & 0x0f0f0f0f) | (w.vh & 0x30303030), x.u1) * w.sc1);
    return w.d * sumf;
}
// R weight rows (rb bytes apart) x NT activations (xs q8_1 blocks apart), nb super-blocks, U of them per step
template<int R, int NT, int U>
__device__ __forceinline__ void q6_rows_rdna(const uint8_t* w0, size_t rb, const block_q8_1* x, size_t xs, int nb,
                                             int lane, float (&s)[R][NT]) {
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    int b = 0;
    for (; b + U <= nb; b += U) {
        Q6W w[U][R];
        Q6X xv[U][NT];
#pragma unroll
        for (int k = 0; k < U; ++k) {
#pragma unroll
            for (int r = 0; r < R; ++r) w[k][r] = q6_wload((const block_q6_K*) (w0 + (size_t) r * rb) + b + k, lane);
#pragma unroll
            for (int t = 0; t < NT; ++t) xv[k][t] = q6_xload(x + (size_t) t * xs + (size_t) (b + k) * 8, lane);
        }
#pragma unroll
        for (int k = 0; k < U; ++k)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[r][t] += q6_val(w[k][r], xv[k][t]);
    }
    for (; b < nb; ++b) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const Q6W w = q6_wload((const block_q6_K*) (w0 + (size_t) r * rb) + b, lane);
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[r][t] += q6_val(w, q6_xload(x + (size_t) t * xs + (size_t) b * 8, lane));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) s[r][t] = warp_sum(acc[r][t]);
}
// rows_dot_bf16 / row_dot_bf16 with U loads in flight per lane (the same expression per 8 values, the same order)
template<int NT, int U>
__device__ __forceinline__ void bf16_rows_rdna(const uint16_t* row, const float* x, int n_in, int lane, float (&s)[NT]) {
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const uint4* r8 = (const uint4*) row;
#pragma unroll U
    for (int k = lane; k < n_in / 8; k += 32) {
        const uint4 w = r8[k];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* x4 = (const float4*) (x + (size_t) t * n_in);
            const float4 a = x4[2 * k], b = x4[2 * k + 1];
            acc[t] += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
                      __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
                      __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
                      __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = warp_sum(acc[t]);
}
// One launch for a batch's Q6_K AND BF16 jobs (the router, the KDA gates, the indexer projections ride along with the
// big Q6_K GEMVs instead of a second, 36-block launch behind them).  A Q6_K job's block holds WPB waves of R rows, a
// BF16 job's WPB waves of one row; the dispatcher puts the BF16 jobs first so their long-K rows start early.
template<int R, int NT, int U, int WPB, bool XL>
__global__ void __launch_bounds__(WPB * 32) mv_rdna_kernel(const MAYA_GRID_CONSTANT MvBatch b) {
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (J.type == 14) {
        const block_q8_1* xq = (const block_q8_1*) J.xq;
        if constexpr (XL) {   // the block's activation rows staged in LDS once (dynamic: NT * n_in / 32 q8_1 blocks)
            extern __shared__ int mv_rdna_xs[];
            const int nw = NT * (J.n_in / 32) * (int) (sizeof(block_q8_1) / 4);
            for (int i = threadIdx.x; i < nw; i += WPB * 32) mv_rdna_xs[i] = ((const int*) J.xq)[i];
            __syncthreads();
            xq = (const block_q8_1*) mv_rdna_xs;
        }
        const int row = ((bid - blk0) * WPB + wave) * R;
        if (row >= J.n_out) return;
        const size_t rb = (size_t) (J.n_in / 256) * sizeof(block_q6_K);
        float s[R][NT];
        if (row + R <= J.n_out) {
            q6_rows_rdna<R, NT, U>((const uint8_t*) J.w + (size_t) row * rb, rb, xq, (size_t) (J.n_in / 32),
                                   J.n_in / 256, lane, s);
        } else {   // the job's last rows: one at a time
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row + r >= J.n_out) break;
                float s1[1][NT];
                q6_rows_rdna<1, NT, U>((const uint8_t*) J.w + (size_t) (row + r) * rb, rb, xq, (size_t) (J.n_in / 32),
                                       J.n_in / 256, lane, s1);
#pragma unroll
                for (int t = 0; t < NT; ++t) s[r][t] = s1[0][t];
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row + r >= J.n_out) break;
                const float bias = J.bias ? J.bias[row + r] : 0.0f;
#pragma unroll
                for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row + r] = mv_out(J.alpha, s[r][t], bias);
            }
        }
    } else {   // kTypeBF16
        const int row = (bid - blk0) * WPB + wave;
        if (row >= J.n_out) return;
        float s[NT];
        bf16_rows_rdna<NT, 4>((const uint16_t*) J.w + (size_t) row * J.n_in, J.xf, J.n_in, lane, s);
        if (lane == 0) {
            const float bias = J.bias ? J.bias[row] : 0.0f;
#pragma unroll
            for (int t = 0; t < NT; ++t) J.y[(size_t) t * J.n_out + row] = mv_out(J.alpha, s[t], bias);
        }
    }
}
#endif

__dpct_inline__ void quantize_kernel(const float *__restrict__ x,
                                     block_q8_1 *__restrict__ y, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;   // n % 32 == 0: whole warps only
    q8_1_store_warp(x[i], y + i / 32, item_ct1.get_local_id(2) & 31);
}

// ---------------------------------------------------------------- mHC
constexpr int HC_CHUNK = 512;
constexpr int HC_THREADS = 256;
constexpr int HC_MIX = 24;      // (2 + hc) * hc for hc = 4

/* DPCT1110: The total declared local variable size in device function hc_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void hc_kernel(const MAYA_GRID_CONSTANT HcArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int hc_dim = hc * n_embd;
    const int b = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5;
    auto &sR =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC_CHUNK]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &spart =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC_MIX]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_last = *sycl::ext::oneapi::group_local_memory_for_overwrite<bool>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());

    // ---- phase 1: this block's chunk of R_new, its sum of squares and the 24 partial dots
    float ss = 0.0f;
    for (int i = tid; i < HC_CHUNK; i += HC_THREADS) {
        const int idx = b * HC_CHUNK + i;
        float r;
        if (a.block_out != nullptr) {
            const int d = idx / n_embd, e = idx - d * n_embd;
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[idx] = r;
        } else {
            r = a.R_old[idx];
        }
        sR[i] = r;
        ss += r * r;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int m = warp; m < HC_MIX; m += HC_THREADS / 32) {
        const uint16_t* wr = a.w_fn + (size_t) m * hc_dim + (size_t) b * HC_CHUNK;
        float acc = 0.0f;
#pragma unroll
        for (int i = lane; i < HC_CHUNK; i += 32) acc += sR[i] * bf(wr[i]);
        acc = warp_sum(acc);
        if (lane == 0) spart[m] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid < HC_MIX) a.part[(size_t) b * 25 + tid] = spart[tid];
    if (tid == 0) a.part[(size_t) b * 25 + 24] = ss;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (tid == 0)
        s_last =
            (dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                 (unsigned long long *)a.counter, 1ull) +
             1ull) %
                (unsigned long long)item_ct1.get_group_range(2) ==
            0ull;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (!s_last) return;

    // ---- phase 2 (the last block): the gates, the Sinkhorn, mixed, the norm, q8_1
    auto &smix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC_MIX + 1]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pre =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_mixed =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4096]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid < 25) {
        float acc = 0.0f;
        /* DPCT1098: The '*' expression is used instead of the __ldcg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
#pragma unroll
        for (int bb = 0; bb < (int)item_ct1.get_group_range(2); ++bb) acc +=
            a.part[(size_t)bb * 25 + tid];
        smix[tid] = acc;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float inv = sycl::rsqrt(smix[24] / (float)hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            const float post_v = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
            a.pre[lane] = pre_v;
            s_pre[lane] = pre_v;
            a.post[lane] = post_v;
        }
        // comb[d][s] on lane d*4 + s (lanes 0..15); lanes 16..31 shadow harmlessly
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        // softmax over dst (d) per column s: lanes sharing s differ in bits 2..3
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
        // dst-normalise: sum over s (bits 0..1); src-normalise: sum over d (bits 2..3)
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
        if (lane < 16) a.comb[d * hc + s] = c;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float* Rn = a.block_out != nullptr ? a.R_new : a.R_old;
    float ss2 = 0.0f;
    for (int e = tid; e < n_embd; e += HC_THREADS) {
        float acc = 0.0f;
#pragma unroll
        /* DPCT1098: The '*' expression is used instead of the __ldcg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * Rn[s * n_embd + e];
        s_mixed[e] = acc;
        ss2 += acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    const float inv2 = sycl::rsqrt(ss2 / (float)n_embd + a.norm_eps);
    for (int e = tid; e < n_embd; e += HC_THREADS) {   // warp w holds 32 consecutive e at every step
        const float xv = s_mixed[e] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    }
}

// ---- hc, take two: the grid splits by EMBEDDING range (all 4 streams of 128 values per block), so after the partial
// dots every block can finish its own range - two grid barriers (the blocks are co-resident: 32 blocks, checked
// at launch) instead of one block doing the whole tail.  Same arithmetic as hc_kernel.
constexpr int HC2_EB = 128;
__dpct_inline__ void grid_barrier(unsigned long long *ctr, unsigned int nb) {
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) {
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::device);
        const unsigned long long v =
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                ctr, 1ull);
        const unsigned long long target = nb == 32 ? (v & ~31ull) + 32 : (v / nb + 1) * nb;
        while (maya::gpuport::dev_load((const unsigned long long *)ctr) < target) {
        }
#if defined(MAYA_USE_HIP)
        __threadfence();
#endif
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
}

/* DPCT1110: The total declared local variable size in device function hc2_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
void hc2_kernel(const MAYA_GRID_CONSTANT HcArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int hc_dim = hc * n_embd;
    const unsigned int nb = item_ct1.get_group_range(2);
    const int b = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5;
    const int e0 = b * HC2_EB;
    unsigned long long* ctr = (unsigned long long*) a.counter;
    auto &sR =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][HC2_EB]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &spart =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC_MIX]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &smix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC_MIX + 1]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pre =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_mixed =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC2_EB]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    // ---- phase 1: this block's 4 x 128 values of R_new, their sum of squares and the 24 partial dots
    float ss = 0.0f;
    for (int i = tid; i < 4 * HC2_EB; i += HC_THREADS) {
        const int d = i / HC2_EB, j = i - d * HC2_EB, e = e0 + j;
        float r;
        if (a.block_out != nullptr) {
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[d * n_embd + e] = r;
        } else {
            r = a.R_old[d * n_embd + e];
        }
        sR[d][j] = r;
        ss += r * r;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int m = warp; m < HC_MIX; m += HC_THREADS / 32) {
        const uint16_t* wr = a.w_fn + (size_t) m * hc_dim + e0;
        float acc = 0.0f;
        for (int i = lane; i < 4 * HC2_EB; i += 32) {
            const int d = i / HC2_EB, j = i - d * HC2_EB;
            acc += sR[d][j] * bf(wr[(size_t) d * n_embd + j]);
        }
        acc = warp_sum(acc);
        if (lane == 0) spart[m] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid < HC_MIX) a.part[(size_t) b * 25 + tid] = spart[tid];
    if (tid == 0) a.part[(size_t) b * 25 + 24] = ss;
    grid_barrier(ctr, nb);

    // ---- phase 2 (every block, redundantly): the gates and the Sinkhorn from the partial sums
    if (tid < 25) {
        float acc = 0.0f;
        /* DPCT1098: The '*' expression is used instead of the __ldcg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
#pragma unroll
        for (int bb = 0; bb < (int)nb; ++bb) acc +=
            a.part[(size_t)bb * 25 + tid];
        smix[tid] = acc;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float inv = sycl::rsqrt(smix[24] / (float)hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            if (b == 0) {
                a.pre[lane] = pre_v;
                a.post[lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
            }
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
        if (b == 0 && lane < 16) a.comb[d * hc + s] = c;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    // ---- phase 3: mixed for this block's 128 values, the norm's sum of squares across the grid, x and q8_1
    float ss2 = 0.0f;
    if (tid < HC2_EB) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * sR[s][tid];
        s_mixed[tid] = acc;
        ss2 = acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    float* part2 = a.part + (size_t) nb * 25;
    if (tid == 0) part2[b] = ss2;
    grid_barrier(ctr, nb);
    float tot = 0.0f;
    /* DPCT1098: The '*' expression is used instead of the __ldcg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
#pragma unroll
    for (int bb = 0; bb < (int)nb; ++bb) tot += part2[bb];
    const float inv2 = sycl::rsqrt(tot / (float)n_embd + a.norm_eps);
    if (tid < HC2_EB) {   // warps 0..3: 32 consecutive values each
        const int e = e0 + tid;
        const float xv = s_mixed[tid] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc2_kernel_wrapper(const HcArgs a) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc2_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc2_kernel(a);
        });
}

// ---- hc, take three: hc2's arithmetic with the latency taken out - every block issues its 24 weight rows' loads
// (8 bf16 per lane per stream segment, uint4) BEFORE it computes its R values, the partial sums are reduced by whole
// warps (lane = block) instead of one thread walking 32 of them, and the second barrier's total likewise.
// 32 blocks of 128 embedding values; n_embd == 4096 only.
// (block b of nb; the kernel's body, one row's or - hc3_rows_kernel - each row's own blocks: grid y is the row)
/* DPCT1110: The total declared local variable size in device function hc3_block exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void hc3_block(const HcArgs &a, const unsigned int nb,
                               const int b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int hc = 4;
    const int n_embd = a.n_embd;
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int e0 = b * HC2_EB;
    unsigned long long* ctr = (unsigned long long*) a.counter;
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &sR =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][HC2_EB]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &smix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC_MIX + 1]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &s_pre =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &s_mixed =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC2_EB]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    // the weights first: warp w owns mix rows w, w + 8, w + 16; per row and stream segment d a lane loads the 4 bf16
    // values j = 4 * lane .. 4 * lane + 3 of [e0, e0 + 128)
    sycl::uint2 wv[3][4];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        const uint16_t* wr = a.w_fn + (size_t) m * (hc * n_embd) + e0 + 4 * lane;
#pragma unroll
        for (int d = 0; d < 4; ++d)
            wv[r][d] = *(const sycl::uint2 *)(wr + (size_t)d * n_embd);
    }
    // R_new for this block's 4 x 128 values (thread t: stream t / 64... two values per thread)
    float ss = 0.0f;
    for (int i = tid; i < 4 * HC2_EB; i += HC_THREADS) {
        const int d = i / HC2_EB, j = i - d * HC2_EB, e = e0 + j;
        float r;
        if (a.block_out != nullptr) {
            r = a.block_out[e] * a.post_in[d];
#pragma unroll
            for (int s = 0; s < hc; ++s) r += a.comb_in[d * hc + s] * a.R_old[s * n_embd + e];
            a.R_new[d * n_embd + e] = r;
        } else {
            r = a.R_old[d * n_embd + e];
        }
        sR[d][j] = r;
        ss += r * r;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float* part = a.part;   // [m][block]: 25 rows of nb partials (the 25th: the sum of squares)
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m = warp + 8 * r;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const sycl::uint2 w = wv[r][d];
            const float* x = &sR[d][4 * lane];
            acc += sycl::bit_cast<float>(w.x() << 16) * x[0] +
                   sycl::bit_cast<float>(w.x() & 0xffff0000u) * x[1] +
                   sycl::bit_cast<float>(w.y() << 16) * x[2] +
                   sycl::bit_cast<float>(w.y() & 0xffff0000u) * x[3];
        }
        acc = warp_sum(acc);
        if (lane == 0) part[(size_t) m * nb + b] = acc;
    }
    ss = block_sum(ss, sred);
    if (tid == 0) part[(size_t) HC_MIX * nb + b] = ss;
    grid_barrier(ctr, nb);
    // the 25 totals: warp w reduces rows w, w + 8, w + 16 (and warp 0 row 24), one partial per lane
    for (int m = warp; m < HC_MIX + 1; m += 8) {
        /* DPCT1098: The '*' expression is used instead of the __ldcg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const float v = lane < (int)nb ? part[(size_t)m * nb + lane] : 0.0f;
        const float t = warp_sum(v);
        if (lane == 0) smix[m] = t;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (warp == 0 && lane < hc) {
        const float inv =
            sycl::rsqrt(smix[24] / (float)(hc * n_embd) + a.norm_eps);
        const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
        s_pre[lane] = pre_v;
        if (b == 0) a.pre[lane] = pre_v;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float ss2 = 0.0f;
    if (tid < HC2_EB) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * sR[s][tid];
        s_mixed[tid] = acc;
        ss2 = acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    float* part2 = a.part + (size_t) (HC_MIX + 1) * nb;
    if (tid == 0) part2[b] = ss2;
    grid_barrier(ctr, nb);
    /* DPCT1098: The '*' expression is used instead of the __ldcg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
    const float tot = warp_sum(lane < (int)nb ? part2[lane] : 0.0f);
    const float inv2 = sycl::rsqrt(tot / (float)n_embd + a.norm_eps);
    if (tid < HC2_EB) {
        const int e = e0 + tid;
        const float xv = s_mixed[tid] * inv2 * a.norm_w[e];
        a.x[e] = xv;
        q8_1_store_warp(xv, (block_q8_1*) a.xq + e / 32, lane);
    } else if (b == 0 && warp == 4) {
        const float inv =
            sycl::rsqrt(smix[24] / (float)(hc * n_embd) + a.norm_eps);
        if (lane < hc)
            a.post[lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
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
        if (lane < 16) a.comb[d * hc + s] = c;
    }
}
void hc3_kernel(const MAYA_GRID_CONSTANT HcArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    hc3_block(a, item_ct1.get_group_range(2),
              item_ct1.get_group(2)); // 32 blocks
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void hc3_kernel_wrapper(const HcArgs a) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class hc3_kernel_>>(
        nr, exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            hc3_kernel(a);
        });
}

// MAYA_GLM_ROWS_BATCH: the rows of a batched decode step in one launch - row y's blocks are hc3_kernel's for its
// args (its own partials and barrier counter): the same block function, so each row's arithmetic is meant to be the
// one-row kernel's (glm_rows_kernels_test compares them bitwise)
struct HcBatch {
    HcArgs a[kMaxMvNt];
};
__dpct_inline__ void hc3_rows_kernel(const MAYA_GRID_CONSTANT HcBatch rb) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    hc3_block(rb.a[item_ct1.get_group(1)], item_ct1.get_group_range(2),
              item_ct1.get_group(2));
}

__dpct_inline__ void hc_post_kernel(const float *__restrict__ block_out,
                                    const float *__restrict__ R_old,
                                    const float *__restrict__ post,
                                    const float *__restrict__ comb, int n_embd,
                                    float *__restrict__ R_new) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    if (idx >= 4 * n_embd) return;
    const int d = idx / n_embd, e = idx - d * n_embd;
    float acc = block_out[e] * post[d];
#pragma unroll
    for (int s = 0; s < 4; ++s) acc += comb[d * 4 + s] * R_old[s * n_embd + e];
    R_new[idx] = acc;
}

__dpct_inline__ void head_prep_kernel(const float *__restrict__ R,
                                      const float *__restrict__ norm_w,
                                      float eps, int n_embd,
                                      float *__restrict__ x,
                                      block_q8_1 *__restrict__ xq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sm =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4096]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2), lane = tid & 31;
    float ss = 0.0f;
    for (int e = tid; e < n_embd; e += item_ct1.get_local_range(2)) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) acc += R[e + (size_t)n_embd * s];
        acc = acc / 4.0f;
        sm[e] = acc;
        ss += acc * acc;
    }
    ss = block_sum(ss, sred);
    const float inv = sycl::rsqrt(ss / (float)n_embd + eps);
    for (int e = tid; e < n_embd; e += item_ct1.get_local_range(2)) {
        const float v = sm[e] * inv * norm_w[e];
        x[e] = v;
        q8_1_store_warp(v, xq + e / 32, lane);
    }
}

__dpct_inline__ void embed_streams_kernel(const float *__restrict__ emb,
                                          float *__restrict__ R, int n_embd) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    if (idx >= 4 * n_embd) return;
    R[idx] = emb[idx % n_embd];
}

// ---------------------------------------------------------------- KDA
// one block of kda_prep (head h, role) - the one-layer kernel's and the layers' (kda_layers) alike
__dpct_inline__ void kda_prep_block(const KdaPrepArgs &a, int h, int role) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int hd = a.head_dim;
    const int d_inner = a.n_head * hd;
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (role < 3) {
        const int c = h * hd + tid;
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        const float xp = a.proj[role][c];
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
        acc += w[hist] * xp;
        float y = acc / (1.0f + sycl::native::exp(-acc));
#pragma unroll
        for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
        st[hist - 1] = xp;
        if (role < 2) {
            const float ss = block_sum(y * y, sred);
            y = y * sycl::rsqrt(ss + 1e-6f);
        }
        a.out[role][c] = y;
        return;
    }
    // roles 3..6: g1 = lb * sigmoid(-(f_b . fa + dt_bias) * ssm_a[h]) for a quarter of the head's rows each;
    // roles 7..10: g2 = g_b . ga, likewise (a quarter = 32 rows: 8 per warp)
    const bool is_g1 = role < 7;
    const int quarter = (role - 3) & 3;
    const float* in = is_g1 ? a.fa : a.ga;
    const uint16_t* W = is_g1 ? a.f_b : a.g_b;
    sv[tid] = in[tid];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int rbase = quarter * (hd / 4) + warp * (hd / 16);
    for (int r = rbase; r < rbase + hd / 16; ++r) {
        const int c = h * hd + r;
        const uint16_t* wr = W + (size_t) c * hd;
        float acc = 0.0f;
#pragma unroll
        for (int j = lane; j < hd; j += 32) acc += bf(wr[j]) * sv[j];
        acc = warp_sum(acc);
        if (lane == 0) {
            if (is_g1) {
                const float v = acc + a.dt_bias[c];
                a.g1[c] = a.lower_bound * dsigmoid(-v * a.ssm_a[h]);
            } else {
                a.g2[c] = acc;
            }
        }
    }
}

__dpct_inline__ void kda_prep_kernel(const MAYA_GRID_CONSTANT KdaPrepArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    kda_prep_block(a, item_ct1.get_group(2), item_ct1.get_group(1));
}
struct KdaPrepBatch {
    KdaPrepArgs a[kKdaLayers];
};
__dpct_inline__ void
kda_prep_layers_kernel(const MAYA_GRID_CONSTANT KdaPrepBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    kda_prep_block(b.a[item_ct1.get_group(0)], item_ct1.get_group(2),
                   item_ct1.get_group(1));
}

// one block (head h) of kda_rec; out == nullptr: the state only (a commit's replay)
/* DPCT1110: The total declared local variable size in device function kda_rec_block exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
kda_rec_block(const float *__restrict__ q, const float *__restrict__ k,
              const float *__restrict__ v, const float *__restrict__ g1,
              const float *__restrict__ beta_raw, float *__restrict__ state,
              const float *__restrict__ g2, const float *__restrict__ norm_w,
              float eps, block_q8_1 *__restrict__ out, int h) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int HD = 128;
    const int t = item_ct1.get_local_id(2), j = t & (HD - 1), half = t >> 7,
              lane = t & 31;
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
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
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &sacc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][HD]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (t < HD) {
        sq[t] = q[h * HD + t];
        sk[t] = k[h * HD + t];
        sdec[t] = sycl::native::exp(g1[h * HD + t]);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
    float A = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s = Sh[i * HD + j] * sdec[i];
        reg[ii] = s;
        A += s * sk[i];
    }
    sacc[half][j] = A;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (half == 0) {
        const float b = 1.0f / (1.0f + sycl::native::exp(-beta_raw[h]));
        sdel[j] = b * (v[h * HD + j] - (sacc[0][j] + sacc[1][j]));
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float dl = sdel[j];
    float O = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) {
        const int i = half * 64 + ii;
        const float s2 = reg[ii] + sk[i] * dl;
        Sh[i * HD + j] = s2;
        O += s2 * sq[i];
    }
    if (out == nullptr) return;   // (uniform: the whole block)
    sacc[half][j] = O;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float o = 0.0f;
    if (half == 0) {
        o = (sacc[0][j] + sacc[1][j]) * sycl::rsqrt((float)HD);
        const float wsum = warp_sum(o * o);
        if (lane == 0) sred[t >> 5] = wsum;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (half == 0) {
        const float ss = ((sred[0] + sred[1]) + sred[2]) + sred[3];
        const float inv = sycl::rsqrt(ss / (float)HD + eps);
        const float gv = o * inv * norm_w[j] * dsigmoid(g2[h * HD + j]);
        q8_1_store_warp(gv, out + h * (HD / 32) + (j >> 5), lane);
    }
}

__dpct_inline__ void
kda_rec_kernel(const float *__restrict__ q, const float *__restrict__ k,
               const float *__restrict__ v, const float *__restrict__ g1,
               const float *__restrict__ beta_raw, float *__restrict__ state,
               const float *__restrict__ g2, const float *__restrict__ norm_w,
               float eps, int n_head, block_q8_1 *__restrict__ out) {
    kda_rec_block(
        q, k, v, g1, beta_raw, state, g2, norm_w, eps, out,
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(2));
}
struct KdaRecBatch {
    KdaRecArgs a[kKdaLayers];
    float eps;
};
__dpct_inline__ void
kda_rec_layers_kernel(const MAYA_GRID_CONSTANT KdaRecBatch b) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const KdaRecArgs &r = b.a[item_ct1.get_group(1)];
    kda_rec_block(r.q, r.k, r.v, r.g1, r.beta_raw, r.state, r.g2, r.norm_w,
                  b.eps, (block_q8_1 *)r.out, item_ct1.get_group(2));
}

// Multi-token fused KDA prep: processes n_tok consecutive tokens (1..8) in one launch,
// reading conv_state and f_b/g_b weights ONCE instead of n_tok times (bit-identical math).
/* DPCT1110: The total declared local variable size in device function kda_prep_win_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void kda_prep_win_kernel(const MAYA_GRID_CONSTANT KdaPrepArgs a,
                                         int n_tok) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int h = item_ct1.get_group(2), role = item_ct1.get_group(1);
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int hd = a.head_dim;
    const int d_inner = a.n_head * hd;
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &sv =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8][128]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (role < 3) {
        const int c = h * hd + tid;
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        float st_r[4];
        float w_r[5];
#pragma unroll
        for (int tap = 0; tap < hist; ++tap) {
            st_r[tap] = st[tap]; w_r[tap] = w[tap];
        }
        w_r[hist] = w[hist];
        for (int tok = 0; tok < n_tok; ++tok) {
            const float xp = a.proj[role][(size_t) tok * d_inner + c];
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < hist; ++tap) acc += w_r[tap] * st_r[tap];
            acc += w_r[hist] * xp;
            float y = acc / (1.0f + sycl::native::exp(-acc));
#pragma unroll
            for (int j = 0; j + 1 < hist; ++j) st_r[j] = st_r[j + 1];
            st_r[hist - 1] = xp;
            if (role < 2) {
                const float ss = block_sum(y * y, sred);
                y = y * sycl::rsqrt(ss + 1e-6f);
            }
            a.out[role][(size_t) tok * d_inner + c] = y;
        }
#pragma unroll
        for (int j = 0; j < hist; ++j) st[j] = st_r[j];
        return;
    }
    const bool is_g1 = role < 7;
    const int quarter = (role - 3) & 3;
    const float* in = is_g1 ? a.fa : a.ga;
    const uint16_t* W = is_g1 ? a.f_b : a.g_b;
#pragma unroll
    for (int tok = 0; tok < n_tok; ++tok)
        sv[tok][tid] = in[(size_t)tok * hd + tid];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int rbase = quarter * (hd / 4) + warp * (hd / 16);
    for (int r = rbase; r < rbase + hd / 16; ++r) {
        const int c = h * hd + r;
        const uint16_t* wr = W + (size_t) c * hd;
        float acc[8];
#pragma unroll
        for (int tok = 0; tok < 8; ++tok) acc[tok] = 0.0f;
        for (int j = lane; j < hd; j += 32) {
            const float wv = bf(wr[j]);
#pragma unroll
            for (int tok = 0; tok < n_tok; ++tok) acc[tok] += wv * sv[tok][j];
        }
        for (int tok = 0; tok < n_tok; ++tok) {
            const float sum = warp_sum(acc[tok]);
            if (lane == 0) {
                if (is_g1) {
                    const float v = sum + a.dt_bias[c];
                    a.g1[(size_t) tok * d_inner + c] = a.lower_bound * dsigmoid(-v * a.ssm_a[h]);
                } else {
                    a.g2[(size_t) tok * d_inner + c] = sum;
                }
            }
        }
    }
}

// Multi-token register-resident KDA recurrence: loads state Sh ONCE into reg[64], steps all n_tok
// tokens purely in registers, and stores Sh ONCE at the end (bit-identical math, up to 4-8x less S traffic).
/* DPCT1110: The total declared local variable size in device function kda_rec_win_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
kda_rec_win_kernel(const float *__restrict__ q, const float *__restrict__ k,
                   const float *__restrict__ v, const float *__restrict__ g1,
                   const float *__restrict__ beta_raw,
                   float *__restrict__ state, const float *__restrict__ g2,
                   const float *__restrict__ norm_w, float eps, int n_head,
                   uint8_t *__restrict__ out_bytes, size_t out_stride_bytes,
                   int n_tok) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int HD = 128;
    const int h = item_ct1.get_group(2);
    const int t = item_ct1.get_local_id(2), j = t & (HD - 1), half = t >> 7,
              lane = t & 31;
    const size_t d_inner = (size_t) n_head * HD;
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
    const float nw = half == 0 ? norm_w[j] : 0.0f;

    for (int tok = 0; tok < n_tok; ++tok) {
        const size_t off = (size_t) tok * d_inner + (size_t) h * HD;
        if (t < HD) {
            sq[t] = q[off + t];
            sk[t] = k[off + t];
            sdec[t] = sycl::native::exp(g1[off + t]);
        }
        const float b =
            1.0f /
            (1.0f + sycl::native::exp(-beta_raw[(size_t)tok * n_head + h]));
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
        if (half == 0) sdel[j] = b * (v[off + j] - (sacc[0][j] + sacc[1][j]));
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
        if (half == 0) {
            const float gv = o * inv * nw * dsigmoid(g2[off + j]);
            auto* out_q8 = (block_q8_1*) (out_bytes + (size_t) tok * out_stride_bytes);
            q8_1_store_warp(gv, out_q8 + h * (HD / 32) + (j >> 5), lane);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        if (tok + 1 < n_tok) item_ct1.barrier();
    }
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sh[(half * 64 + ii) * HD + j] = reg[ii];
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
// the INT8 latent records (lat8_rec_bytes): value c of the record at rec
__dpct_inline__ float lat8_f(const uint8_t *rec, int kv_lora, int c) {
    return (float)((const int8_t *)rec)[c] *
           sycl::vec<sycl::half, 1>(
               ((const sycl::half *)(rec + kv_lora))[c >> 5])
               .convert<float, sycl::rounding_mode::automatic>()[0];
}
// latent value c of cell: FP16 rows or INT8 records
__dpct_inline__ float lat_any(const uint16_t *lat, bool q8, int kv_lora,
                              int cell, int c) {
    return q8 ? lat8_f((const uint8_t*) lat + (size_t) lat8_rec_bytes(kv_lora) * cell, kv_lora, c)
              : lat_f(lat[(size_t) kv_lora * cell + c]);
}
// one latent row into its INT8 record: lane l of the warp holding values [32 w, 32 w + 32) stores value c
__dpct_inline__ void lat8_store_warp(float y, uint8_t *rec, int kv_lora, int c,
                                     int lane) {
    float amax = sycl::fabs(y);
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(
        amax, dpct::experimental::permute_sub_group_by_xor(
                  0xffffffffu,
                  sycl::ext::oneapi::this_work_item::get_sub_group(), amax, o));
    const sycl::half d16 =
        sycl::vec<float, 1>(amax / 127.0f)
            .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    const float d = sycl::vec<sycl::half, 1>(d16)
                        .convert<float, sycl::rounding_mode::automatic>()[0];
    const int q =
        d > 0.0f
            ? sycl::max(
                  -127,
                  sycl::min(127,
                            sycl::vec<float, 1>{(y / d)}
                                .convert<int, sycl::rounding_mode::rte>()[0]))
            : 0;
    ((int8_t*) rec)[c] = (int8_t) q;
    if (lane == 0)((sycl::half *)(rec + kv_lora))[c >> 5] = d16;
}
// value c of a latent row y into row `row` of a cache (FP16 rows, or INT8 records written by whole warps)
__dpct_inline__ void lat_put(uint16_t *lat, int64_t row, float y, bool q8,
                             int kv_lora, int c) {
    if (q8)
        lat8_store_warp(y, (uint8_t*) lat + (size_t) lat8_rec_bytes(kv_lora) * row, kv_lora, c, c & 31);
    else
        lat[(size_t) kv_lora * row + c] = lat_h(y);
}
// ---------------------------------------------------------------- DSA
/* DPCT1110: The total declared local variable size in device function dsa_prep_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void dsa_prep_kernel(const MAYA_GRID_CONSTANT DsaPrepArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2), lane = tid & 31;
    if (item_ct1.get_group(2) == 0) {
        if (a.qr_raw == nullptr) return;   // the caches only (the one-GPU MTP decode's NextN cache fill)
        // q_a norm -> qr (f32) and qr_q (q8_1); q_lora <= 2048 (stride 512 keeps warps on 32-runs)
        float vals[4];
        float ss = 0.0f;
        int n = 0;
#pragma unroll
        for (int e = tid; e < a.q_lora; e += 512, ++n) {
            vals[n] = a.qr_raw[e];
            ss += vals[n] * vals[n];
        }
        ss = block_sum(ss, sred);
        const float inv = sycl::rsqrt(ss / (float)a.q_lora + a.eps);
        n = 0;
        for (int e = tid; e < a.q_lora; e += 512, ++n) {
            const float y = vals[n] * inv * a.q_a_norm[e];
            a.qr[e] = y;
            q8_1_store_warp(y, (block_q8_1*) a.qr_q + e / 32, lane);
        }
        return;
    }
    if (item_ct1.get_group(2) == 1) {
        float v = tid < a.kv_lora ? a.kv_raw[tid] : 0.0f;
        const float ss = block_sum(v * v, sred);
        const float inv = sycl::rsqrt(ss / (float)a.kv_lora + a.eps);
        if (tid < a.kv_lora) {   // (kv_lora % 32 == 0: whole warps)
            const float y = v * inv * a.kv_norm[tid];
            if (a.lat != nullptr) lat_put(a.lat, a.p, y, a.lat_q8, a.kv_lora, tid);
            if (a.lat_host != nullptr) {   // KV streaming: the host copy, and the block's VRAM slot when it is resident
                lat_put(a.lat_host, a.p, y, a.lat_q8, a.kv_lora, tid);
                const int sl = a.lat_table[a.p / a.lat_page];
                if (sl >= 0) lat_put(a.lat_slots, (int64_t) sl * a.lat_page + a.p % a.lat_page, y, a.lat_q8, a.kv_lora, tid);
            }
        }
        return;
    }
    // block 2: the indexer key (layer norm) and the compressor gate into their caches; the pool
    const int K = a.idx_key;
    const float v = tid < K ? a.ik_raw[tid] : 0.0f;
    const float s1 = block_sum(v, sred);
    const float s2 = block_sum(v * v, sred);
    const float mu = s1 / (float) K;
    const float inv = sycl::rsqrt(s2 / (float)K - mu * mu + a.eps);
    if (tid < K) {
        a.ik_cache[(size_t) K * (a.p % a.ring) + tid] = (v - mu) * inv * a.k_norm_w[tid] + a.k_norm_b[tid];
        a.ig_cache[(size_t) K * (a.p % a.ring) + tid] = a.ig_raw[tid];
    }
    if ((a.p + 1) % a.kpool != 0) return;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel,
                       sycl::memory_scope::work_group);
    const int pi = (a.p + 1) / a.kpool - 1;
    if (tid < K) {
        float lg[16];
        float mx = -INFINITY;
#pragma unroll
        for (int m = 0; m < a.kpool; ++m) {
            lg[m] = a.ig_cache[(size_t) tid + (size_t) K * ((pi * a.kpool + m) % a.ring)] + a.ape[tid + K * m];
            mx = sycl::fmax(mx, lg[m]);
        }
        float den = 0.0f;
#pragma unroll
        for (int m = 0; m < a.kpool; ++m) {
            lg[m] = sycl::native::exp(lg[m] - mx);
            den += lg[m];
        }
        float acc = 0.0f;
#pragma unroll
        for (int m = 0; m < a.kpool; ++m)
            acc += (lg[m] / den) * a.ik_cache[(size_t) tid + (size_t) K * ((pi * a.kpool + m) % a.ring)];
        a.pooled[(size_t) tid + (size_t) K * pi] = acc;
    }
}

/* DPCT1110: The total declared local variable size in device function dsa_prep_win_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void dsa_prep_win_kernel(const MAYA_GRID_CONSTANT DsaPrepArgs a,
                                         int T, size_t qrq_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sred = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2), lane = tid & 31,
              b = (int)item_ct1.get_group(2);
    if (b < T) {
        if (a.qr_raw == nullptr) return;
        const float* qr_raw = a.qr_raw + (size_t) b * a.q_lora;
        float* qr = a.qr + (size_t) b * a.q_lora;
        void* qr_q = (uint8_t*) a.qr_q + (size_t) b * qrq_stride;
        float vals[4];
        float ss = 0.0f;
        int n = 0;
#pragma unroll
        for (int e = tid; e < a.q_lora; e += 512, ++n) {
            vals[n] = qr_raw[e];
            ss += vals[n] * vals[n];
        }
        ss = block_sum(ss, sred);
        const float inv = sycl::rsqrt(ss / (float)a.q_lora + a.eps);
        n = 0;
        for (int e = tid; e < a.q_lora; e += 512, ++n) {
            const float y = vals[n] * inv * a.q_a_norm[e];
            qr[e] = y;
            q8_1_store_warp(y, (block_q8_1*) qr_q + e / 32, lane);
        }
        return;
    }
    if (b < 2 * T) {
        const int t = b - T;
        const int p = a.p + t;
        const float* kv_raw = a.kv_raw + (size_t) t * a.kv_lora;
        float v = tid < a.kv_lora ? kv_raw[tid] : 0.0f;
        const float ss = block_sum(v * v, sred);
        const float inv = sycl::rsqrt(ss / (float)a.kv_lora + a.eps);
        if (tid < a.kv_lora) {
            const float y = v * inv * a.kv_norm[tid];
            if (a.lat != nullptr) lat_put(a.lat, p, y, a.lat_q8, a.kv_lora, tid);
            if (a.lat_host != nullptr) {
                lat_put(a.lat_host, p, y, a.lat_q8, a.kv_lora, tid);
                const int sl = a.lat_table[p / a.lat_page];
                if (sl >= 0) lat_put(a.lat_slots, (int64_t) sl * a.lat_page + p % a.lat_page, y, a.lat_q8, a.kv_lora, tid);
            }
        }
        return;
    }
    auto &slg =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16][128]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int K = a.idx_key;
    for (int t = 0; t < T; ++t) {
        const int p = a.p + t;
        const float* ik_raw = a.ik_raw + (size_t) t * K;
        const float* ig_raw = a.ig_raw + (size_t) t * K;
        const float v = tid < K ? ik_raw[tid] : 0.0f;
        const float s1 = block_sum(v, sred);
        const float s2 = block_sum(v * v, sred);
        const float mu = s1 / (float) K;
        const float inv = sycl::rsqrt(s2 / (float)K - mu * mu + a.eps);
        if (tid < K) {
            a.ik_cache[(size_t) K * (p % a.ring) + tid] = (v - mu) * inv * a.k_norm_w[tid] + a.k_norm_b[tid];
            a.ig_cache[(size_t) K * (p % a.ring) + tid] = ig_raw[tid];
        }
        if ((p + 1) % a.kpool == 0) {
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            const int pi = (p + 1) / a.kpool - 1;
            if (tid < K) {
                float mx = -INFINITY;
                for (int m = 0; m < a.kpool; ++m) {
                    const float lv = a.ig_cache[(size_t) tid + (size_t) K * ((pi * a.kpool + m) % a.ring)] + a.ape[tid + K * m];
                    slg[m][tid] = lv;
                    mx = sycl::fmax(mx, lv);
                }
                float den = 0.0f;
                for (int m = 0; m < a.kpool; ++m) {
                    const float ev = sycl::native::exp(slg[m][tid] - mx);
                    slg[m][tid] = ev;
                    den += ev;
                }
                float acc = 0.0f;
#pragma unroll
                for (int m = 0; m < a.kpool; ++m)
                    acc += (slg[m][tid] / den) * a.ik_cache[(size_t) tid + (size_t) K * ((pi * a.kpool + m) % a.ring)];
                a.pooled[(size_t) tid + (size_t) K * pi] = acc;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

__dpct_inline__ void
dsa_score_block(const float *__restrict__ iq, const float *__restrict__ pooled,
                const float *__restrict__ iw, int key_dim, int idx_heads,
                int n_pools, float *__restrict__ score, uint8_t *dpct_local);
__dpct_inline__ void
dsa_score_kernel(const float *__restrict__ iq, const float *__restrict__ pooled,
                 const float *__restrict__ iw, int key_dim, int idx_heads,
                 int n_pools, float *__restrict__ score, uint8_t *dpct_local) {
    dsa_score_block(iq, pooled, iw, key_dim, idx_heads, n_pools, score,
                    dpct_local);
}
// dsa_score of several rows (different sequences) in one launch: blockIdx.y the row, its blocks dsa_score_kernel's (a
// row's blocks past its own (n_pools + 7) / 8 return at once)
__dpct_inline__ void dsa_score_rows_kernel(DsaScoreRows a, int key_dim,
                                           int idx_heads, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int r = item_ct1.get_group(1);
    if ((int)item_ct1.get_group(2) * (int)(item_ct1.get_local_range(2) >> 5) >=
        a.n_pools[r]) return;
    dsa_score_block(a.iq[r], a.pooled[r], a.iw[r], key_dim, idx_heads,
                    a.n_pools[r], a.score[r], dpct_local);
}
__dpct_inline__ void
dsa_score_block(const float *__restrict__ iq, const float *__restrict__ pooled,
                const float *__restrict__ iw, int key_dim, int idx_heads,
                int n_pools, float *__restrict__ score, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_iq =
        (float *)dpct_local; // idx_heads * key_dim, then idx_heads weights
    float* s_iw = s_iq + idx_heads * key_dim;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < idx_heads * key_dim;
         i += item_ct1.get_local_range(2)) s_iq[i] = iq[i];
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < idx_heads;
         i += item_ct1.get_local_range(2)) s_iw[i] = iw[i];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31;
    const int p = item_ct1.get_group(2) * (item_ct1.get_local_range(2) >> 5) +
                  (item_ct1.get_local_id(2) >> 5);
    if (p >= n_pools) return;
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
    if (lane == 0) score[p] = acc;
}

// The indexer's scores, take two (MAYA_GLM_DSA_SCORE2, glm_attn_bench), idx_heads 32 x key_dim 128 only: each pool's
// arithmetic is dsa_score_block's - every head's dot from the lane's four products in key order, the butterfly,
// fmaxf(dot, 0) * w summed over the heads in order - so the same bits.  What changes is around it: dsa_score_kernel
// fills 16 KB of query into LDS for every 8 pools; here a grid of a few blocks a CU fills it once a block (or each lane
// keeps its 128 query values in registers: QR) and its warps loop over the pools, P at a time (independent chains),
// the butterfly across the VALU's lanes (L: warp_sum_lanes) or through the shuffles.
constexpr int kDsaH = 32, kDsaK = 128;
template <bool QR, bool L, int P>
/* DPCT1110: The total declared local variable size in device function dsa_score2_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void dsa_score2_kernel(const float *__restrict__ iq,
                                       const float *__restrict__ pooled,
                                       const float *__restrict__ iw,
                                       int n_pools, float *__restrict__ score) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_iq = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[QR ? 1 : kDsaH * kDsaK]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_iw =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kDsaH]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lane = item_ct1.get_local_id(2) & 31;
    float q[QR ? kDsaH * 4 : 1];
    if constexpr (QR) {
#pragma unroll
        for (int h = 0; h < kDsaH; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) q[h * 4 + i] = iq[h * kDsaK + lane + 32 * i];
    } else {
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < kDsaH * kDsaK;
             i += item_ct1.get_local_range(2)) s_iq[i] = iq[i];
    }
    if (item_ct1.get_local_id(2) < kDsaH) s_iw[item_ct1.get_local_id(2)] =
        iw[item_ct1.get_local_id(2)];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int nw =
        item_ct1.get_group_range(2) * (item_ct1.get_local_range(2) >> 5);
    for (int p0 = (item_ct1.get_group(2) * (item_ct1.get_local_range(2) >> 5) +
                   (item_ct1.get_local_id(2) >> 5)) *
                  P;
         p0 < n_pools; p0 += nw * P) {
        float pk[P][4], acc[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            acc[j] = 0.0f;
            const float *pj =
                pooled +
                (size_t)kDsaK *
                    sycl::min(
                        p0 + j,
                        n_pools -
                            1); // (past the end: the last pool, unwritten)
#pragma unroll
            for (int i = 0; i < 4; ++i) pk[j][i] = pj[lane + 32 * i];
        }
#pragma unroll
        for (int h = 0; h < kDsaH; ++h) {
            float dot[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                dot[j] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) dot[j] += (QR ? q[h * 4 + i] : s_iq[h * kDsaK + lane + 32 * i]) * pk[j][i];
            }
#pragma unroll
            for (int j = 0; j < P; ++j) dot[j] = wsum<L>(dot[j]);
#pragma unroll
            for (int j = 0; j < P; ++j) acc[j] +=
                sycl::fmax(dot[j], 0.0f) * s_iw[h];
        }
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < P; ++j)
                if (p0 + j < n_pools) score[p0 + j] = acc[j];
        }
    }
}

__dpct_inline__ void dsa_select_block(const float *__restrict__ score,
                                      int n_vis, int kpool, int top_pools,
                                      int n_sel, int pos,
                                      int *__restrict__ cells);
__dpct_inline__ void dsa_select_kernel(const float *__restrict__ score,
                                       int n_vis, int kpool, int top_pools,
                                       int n_sel, int pos,
                                       int *__restrict__ cells) {
    dsa_select_block(score, n_vis, kpool, top_pools, n_sel, pos, cells);
}
// dsa_select of several rows (different sequences) in one launch: a block a row, each dsa_select_kernel's own code
__dpct_inline__ void dsa_select_rows_kernel(DsaSelectRows a, int kpool) {
    const int r =
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(2);
    dsa_select_block(a.score[r], a.n_vis[r], kpool, a.top_pools[r], a.n_sel[r], a.pos[r], a.cells[r]);
}
__dpct_inline__ void dsa_select_block(const float *__restrict__ score,
                                      int n_vis, int kpool, int top_pools,
                                      int n_sel, int pos,
                                      int *__restrict__ cells) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n_sel;
         i += item_ct1.get_local_range(2)) cells[i] = -1;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    // the top pools in rank order (score descending, ties by the lower index), O(n_vis) - src/kernels/cuda/dsa_topk.cuh
    /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
    if (n_vis > 0) maya::kernels::dsa::select_top_pools(
        score, n_vis, sycl::min(top_pools, n_vis), kpool, cells);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) {
        for (int m = 0; m < kpool - 1; ++m) {
            const int cell = n_vis * kpool + m;
            if (cell <= pos) cells[top_pools * kpool + m] = cell;
        }
    }
}

// dsa_select's O(n_vis) passes over kSelBlocks resident blocks in ONE launch (MAYA_GLM_DSA_SELECT_MB): a phase each
// - the four radix passes, the winners' counts and the winner gather - separated by generation barriers (every block
// adds one a barrier and waits for the phase's count; the small pass state each block computes REDUNDANTLY from the
// same words, so no block leads another).  The histogram is shared memory a block, its bins added once into this
// pass's slice of the workspace; the cut scan is a parallel suffix scan of the one-block rule's serial walk; the
// winners' slots are the number of better keys before them, scanned by pool index exactly as the one block scanned
// its threads - the cells are the one-block kernel's bit for bit.  Block 0 alone sorts and writes the cells row.  A
// barrier that never completes (the blocks not all resident - a busy neighbour) gives up after ~1 ms and the block
// runs the whole one-block select itself: every block converges on the same cells, just slower
constexpr int kSelBlocks = 32, kSelThreads = 1024, kSelWin = 1024;   // the phases' blocks (all resident: the host
constexpr int kSelMbMin = 4096;                                     // probes first), their width; the winners
// ws: the four passes' histogram slices (never zeroed between phases, a pass owns its slice) | the blocks' gt / eq
// counts | the winners (u64) | the barrier's generation counter (reset at the kernel's ends)
constexpr int kWsHist = 0, kWsGt = 1024, kWsEq = 1056, kWsWin = 1088, kWsCtr = 3136;
__dpct_inline__ void sel_slice(int n_vis, int &lo, int &hi) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int chunk =
        (n_vis + item_ct1.get_group_range(2) - 1) / item_ct1.get_group_range(2);
    lo = sycl::min(n_vis, (int)((int)item_ct1.get_group(2) * chunk));
    hi = sycl::min(n_vis, lo + chunk);
}
// the phase barrier: one arrival a block, released at `want` arrivals; false: gave up (~1 ms - the grid is not all
// resident, the phases would never finish), the caller runs the whole one-block select itself
__dpct_inline__ bool sel_barrier(unsigned *__restrict__ ws, unsigned want) {
    /* DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is used to allocate group-local memory at the none kernel functor scope of a work-group data parallel kernel. You may need to adjust the code. */
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_gave = *sycl::ext::oneapi::group_local_memory_for_overwrite<bool>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) {
        s_gave = false;
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::device);
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &ws[kWsCtr], 1u);
        unsigned int wait_spins = 0;
        int spins = 0;   // (a short plain spin - the phases are microseconds - then the sleeping backoff)
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700
        while (maya::gpuport::dev_load(&((const unsigned *)ws)[kWsCtr]) < want) {
            if (++wait_spins > maya::gpuport::wait_reads()) {
                s_gave = true;
                break;
            }
        }
#else
        while (((volatile unsigned*) ws)[kWsCtr] < want) {
            /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
            if (clock64() - t0 > (1ll << 33)) {
                s_gave = true;
                break;
            }
            if (++spins < 4096) continue;
            /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
            __nanosleep(64);
        }
#endif
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        if (!s_gave) sycl::atomic_fence(sycl::memory_order::acq_rel,
                                        sycl::memory_scope::device);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    return !s_gave;
}
/* DPCT1110: The total declared local variable size in device function dsa_sel_mb_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void dsa_sel_mb_kernel(const float *__restrict__ score,
                                       int n_vis, int top, int tail_pools,
                                       int kpool, int n_sel, int pos,
                                       unsigned *__restrict__ ws,
                                       int *__restrict__ cells) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int NT = 1024;
    auto &s_hist =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned[256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_tot =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned[256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pfx =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_msk =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_nd = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_gt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_eq = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_scan = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        int[2 * kSelBlocks]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_gw = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_ew = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_win = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kSelWin]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2), nb = item_ct1.get_group_range(2);
    // a gave-up block leaves the phases: it zeroes the slices and resets the counter (the passes add into the
    // slices, so the next call must find them zero - block 0's own end does this on the way out) and runs the whole
    // one-block select itself - every gave-up block converges on the same cells
    const auto gave_up = [&]() {
        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        if (tid == 0) ws[kWsCtr] = 0u;
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < 4 * 256;
             i += item_ct1.get_local_range(2)) ws[kWsHist + i] = 0u;
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        dsa_select_block(score, n_vis, kpool, tail_pools, n_sel, pos, cells);
    };
    // the radix state in shared memory for all to read (the slices hold zeros: the last call left them so)
    if (tid == 0) {
        s_pfx = 0u;
        s_msk = 0u;
        s_nd = top;
    }
    int lo, hi;
    sel_slice(n_vis, lo, hi);
    // 1. the cut-off key, a byte at a time: this block's bins of the keys that still match, added into this pass's
    //    slice; every block scans the same totals itself - the suffix sums find the one-block walk's cut at once
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        const unsigned prefix = s_pfx, mask = s_msk;
        if (tid < 256) s_hist[tid] = 0u;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int i = lo + tid; i < hi; i += NT) {
            const unsigned k = maya::kernels::dsa::score_key(score[i]);
            if ((k & mask) == prefix) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(
                &s_hist[(k >> shift) & 255u], 1u);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (tid < 256)
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                &ws[kWsHist + p * 256 + tid], s_hist[tid]);
        if (!sel_barrier(ws, (unsigned) ((p + 1) * nb))) {
            gave_up();
            return;
        }
        if (tid < 256) s_tot[tid] = ws[kWsHist + p * 256 + tid];
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int off = 1; off < 256; off <<= 1) {
            const unsigned v = tid < 256 && tid + off < 256 ? s_tot[tid + off] : 0u;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (tid < 256) s_tot[tid] += v;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        }
        const unsigned need_u = (unsigned) s_nd;
        if (tid < 256 && s_tot[tid] >= need_u && (tid == 255 || s_tot[tid + 1] < need_u)) {
            s_pfx = prefix | ((unsigned) tid << shift);
            s_msk = mask | (255u << shift);
            s_nd = tid == 255 ? (int) need_u : (int) (need_u - s_tot[tid + 1]);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const unsigned cut = s_pfx;
    const int need_eq = s_nd;
    // 2. the winners' counts, a block's slice each (a warp's into one shared word, the words summed once)
    if (tid < 32) {
        s_gw[tid] = 0;
        s_ew[tid] = 0;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    {
        int gt = 0, eq = 0;
        for (int i = lo + tid; i < hi; i += NT) {
            const unsigned k = maya::kernels::dsa::score_key(score[i]);
            gt += k > cut;
            eq += k == cut;
        }
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &s_gw[tid >> 5], gt);
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &s_ew[tid >> 5], eq);
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (tid == 0) {
            int g = 0, e = 0;
#pragma unroll
            for (int w = 0; w < 32; ++w) g += s_gw[w], e += s_ew[w];
            ws[kWsGt + item_ct1.get_group(2)] = (unsigned)g;
            ws[kWsEq + item_ct1.get_group(2)] = (unsigned)e;
        }
    }
    if (!sel_barrier(ws, (unsigned) (5 * nb))) {
        gave_up();
        return;
    }
    // 3. the blocks' exclusive offsets, both counts inclusive-scanned in shared memory (the halves do not mix)
    if (tid < kSelBlocks) s_scan[tid] = (int) ws[kWsGt + tid];
    else if (tid < 2 * kSelBlocks) s_scan[tid] = (int) ws[kWsEq + (tid - kSelBlocks)];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int off = 1; off < kSelBlocks; off <<= 1) {
        int v = 0;
        if (tid < 2 * kSelBlocks && tid >= off && (tid < kSelBlocks || tid - kSelBlocks >= off))
            v = s_scan[tid - off];
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (tid < 2 * kSelBlocks) s_scan[tid] += v;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const int n_gt = s_scan[kSelBlocks - 1];
    // the bases back where the gather reads them (every block writes the same values: benign)
    if (tid < kSelBlocks) ws[kWsGt + tid] = (unsigned) (s_scan[tid] - (int) ws[kWsGt + tid]);
    if (tid >= kSelBlocks && tid < 2 * kSelBlocks)
        ws[kWsEq + (tid - kSelBlocks)] = (unsigned) (s_scan[tid] - (int) ws[kWsEq + (tid - kSelBlocks)]);
    // 4. the winners, in pool order: each thread's run's counts scanned as the one block scanned its threads', then
    //    offset by the block's - the slot each winner lands in is the number of better keys before it either way
    {
        const int sub = (hi - lo + NT - 1) / NT;
        const int tlo = sycl::min(hi, lo + tid * sub),
                  thi = sycl::min(hi, tlo + sub);
        int gt = 0, eq = 0;
        for (int i = tlo; i < thi; ++i) {
            const unsigned k = maya::kernels::dsa::score_key(score[i]);
            gt += k > cut;
            eq += k == cut;
        }
        s_gt[tid] = gt;
        s_eq[tid] = eq;
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int off = 1; off < NT; off <<= 1) {   // inclusive scans of both counts
            int a = 0, b = 0;
            if (tid >= off) {
                a = s_gt[tid - off];
                b = s_eq[tid - off];
            }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            s_gt[tid] += a;
            s_eq[tid] += b;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        }
        unsigned long long* win = (unsigned long long*) (ws + kWsWin);
        int og = (int)ws[kWsGt + item_ct1.get_group(2)] + s_gt[tid] - gt;
        int oe = (int)ws[kWsEq + item_ct1.get_group(2)] + s_eq[tid] - eq;
        for (int i = tlo; i < thi; ++i) {
            const unsigned k = maya::kernels::dsa::score_key(score[i]);
            const unsigned long long w = ((unsigned long long) k << 32) | (unsigned long long) (~(unsigned) i);
            if (k > cut) {
                win[og++] = w;
            } else if (k == cut) {
                if (oe < need_eq) win[n_gt + oe] = w;
                ++oe;
            }
        }
    }
    if (!sel_barrier(ws, (unsigned) (6 * nb))) {
        gave_up();
        return;
    }
    // 5. block 0 alone: the winners sorted and the cells row written, one block exactly as the one-block kernel's
    //    step 3 and tail (the tail at the caller's top_pools, as dsa_select_block's own), then the counter reset
    if (item_ct1.get_group(2) != 0) return;
    {
        const unsigned long long* win = (const unsigned long long*) (ws + kWsWin);
        int n2 = 1;
        while (n2 < top) n2 <<= 1;
#pragma unroll
        for (int i = tid; i < n2; i += NT) s_win[i] = i < top ? win[i] : 0ull;
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
#pragma unroll
        for (int size = 2; size <= n2; size <<= 1)
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = tid; i < n2; i += NT) {
                    const int j = i ^ stride;
                    if (j > i) {
                        const unsigned long long a = s_win[i], b = s_win[j];
                        if ((i & size) == 0 ? a < b : a > b) {
                            s_win[i] = b;
                            s_win[j] = a;
                        }
                    }
                }
                /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
                /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
                item_ct1.barrier();
            }
#pragma unroll
        for (int i = tid; i < n_sel; i += NT) cells[i] = -1;
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
#pragma unroll
        for (int i = tid; i < 4 * 256;
             i += NT) // (the next call finds the slices zero, as this one did)
            ws[kWsHist + i] = 0u;
        for (int r = tid; r < top; r += NT) {
            const int p = (int) ~(unsigned) (s_win[r] & 0xffffffffull);
#pragma unroll
            for (int m = 0; m < kpool; ++m)
                cells[r * kpool + m] = p * kpool + m;
        }
        if (tid == 0) {
            for (int m = 0; m < kpool - 1; ++m) {
                const int cell = n_vis * kpool + m;
                if (cell <= pos) cells[tail_pools * kpool + m] = cell;
            }
            ws[kWsCtr] = 0u;   // the next call's barriers start from zero
        }
    }
}

// One block per head: q_abs = wk_b_h . q_h (kv_lora rows of qk_nope), scores over the selected latents,
// softmax, ctx, out = wv_b_h . ctx (v_head rows of kv_lora), q8_1 of out.
/* DPCT1110: The total declared local variable size in device function mla_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
mla_kernel(const float *__restrict__ q, const uint16_t *__restrict__ wk_b,
           const uint16_t *__restrict__ wv_b, const uint16_t *__restrict__ lat,
           const int *__restrict__ cells, int n_sel, int qk_nope, int kv_lora,
           int v_head, block_q8_1 *__restrict__ out, bool q8,
           uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto smem = (float *)dpct_local;
    float* s_q = smem;                    // qk_nope
    float* s_qa = s_q + qk_nope;          // kv_lora
    float* s_ctx = s_qa + kv_lora;        // kv_lora
    float* s_out = s_ctx + kv_lora;       // v_head
    float* s_p = s_out + v_head;          // n_sel
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int h = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
#pragma unroll
    for (int i = tid; i < qk_nope; i += item_ct1.get_local_range(2))
        s_q[i] = q[(size_t)qk_nope * h + i];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const uint16_t* wk = wk_b + (size_t) qk_nope * kv_lora * h;
    for (int c = warp; c < kv_lora; c += nw) {
        const uint16_t* wr = wk + (size_t) qk_nope * c;
        float acc = 0.0f;
#pragma unroll
        for (int e = lane; e < qk_nope; e += 32) acc += bf(wr[e]) * s_q[e];
        acc = warp_sum(acc);
        if (lane == 0) s_qa[c] = acc;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const float scale = sycl::rsqrt((float)qk_nope);
    for (int s = warp; s < n_sel; s += nw) {
        const int cell = cells[s];
        float dot = -INFINITY;
        if (cell >= 0) {
            float acc = 0.0f;
#pragma unroll
            for (int e = lane; e < kv_lora; e += 32) acc +=
                s_qa[e] * lat_any(lat, q8, kv_lora, cell, e);
            dot = warp_sum(acc) * scale;
        }
        if (lane == 0) s_p[s] = dot;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float mx = -INFINITY;
#pragma unroll
    for (int s = tid; s < n_sel; s += item_ct1.get_local_range(2))
        mx = sycl::fmax(mx, s_p[s]);
    mx = block_max(mx, sred);
    float den = 0.0f;
    for (int s = tid; s < n_sel; s += item_ct1.get_local_range(2)) {
        const float e =
            s_p[s] == -INFINITY ? 0.0f : sycl::native::exp(s_p[s] - mx);
        s_p[s] = e;
        den += e;
    }
    den = block_sum(den, sred);
    const float invd = 1.0f / den;
    for (int c = tid; c < kv_lora; c += item_ct1.get_local_range(2)) {
        float acc = 0.0f;
        for (int s = 0; s < n_sel; ++s) {
            const int cell = cells[s];
            if (cell >= 0) acc += (s_p[s] * invd) * lat_any(lat, q8, kv_lora, cell, c);
        }
        s_ctx[c] = acc;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const uint16_t* wv = wv_b + (size_t) kv_lora * v_head * h;
    for (int vv = warp; vv < v_head; vv += nw) {
        const uint16_t* wr = wv + (size_t) kv_lora * vv;
        float acc = 0.0f;
#pragma unroll
        for (int c = lane; c < kv_lora; c += 32) acc += bf(wr[c]) * s_ctx[c];
        acc = warp_sum(acc);
        if (lane == 0) s_out[vv] = acc;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
#pragma unroll
    for (int vv = tid; vv < v_head;
         vv += item_ct1.get_local_range(2)) // warp-aligned runs of 32
        q8_1_store_warp(s_out[vv], out + ((size_t) v_head * h + vv) / 32, lane);
}

// ---- MLA, take two: the absorbed projections as head-wise GEMVs over the whole GPU (warp per row, 32 rows per
// block - 4 per warp) and the attention proper in between
// out[h * R + r] = W[h][r][:] . in[h * K : h * K + K] (W BF16, rows of K); q8 != nullptr also writes the q8_1
__dpct_inline__ void headwise_gemv_kernel(const uint16_t *__restrict__ W,
                                          const float *__restrict__ in, int R,
                                          int K, float *__restrict__ out,
                                          block_q8_1 *__restrict__ q8) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    const int row0 = item_ct1.get_group(2) *
                     32; // R % 32 == 0: a block never straddles heads
    const int h = row0 / R;
    const float* x = in + (size_t) h * K;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + warp * 4 + j;
        const float s = row_dot_bf16(W + (size_t) row * K, x, K, lane);
        if (lane == 0) s_o[warp * 4 + j] = s;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (warp == 0) {
        const float v = s_o[lane];
        if (out) out[row0 + lane] = v;
        if (q8) q8_1_store_warp(v, q8 + row0 / 32, lane);
    }
}

// ... the same for ncol columns at once (a verify window's tokens): column c reads in + c * in_s and writes out + c *
// out_s / q8 + c * q8_s blocks; each row's BF16 weights are loaded once for every column, and each (row, column) sum is
// row_dot_bf16's arithmetic, bit for bit
// a weight row's 16 bytes, streamed past L2 on NVIDIA; a plain load on AMD (HIP has no uint4 __ldcs)
__dpct_inline__ sycl::uint4 hw_ldcs_u4(const sycl::uint4 *p) {
#if defined(MAYA_USE_HIP)
    return *p;
#else
    /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
    return *p;
#endif
}

template <int NC, bool K128>
/* DPCT1110: The total declared local variable size in device function headwise_gemv_cols_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
headwise_gemv_cols_kernel(const uint16_t *__restrict__ W,
                          const float *__restrict__ in, int64_t in_s, int R,
                          int K, float *__restrict__ out, int64_t out_s,
                          block_q8_1 *__restrict__ q8, int64_t q8_s) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[NC][32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int row0 = item_ct1.get_group(2) *
                     32; // R % 32 == 0: a block never straddles heads
    const int h = row0 / R;
    if constexpr (K128) {
        (void) K;
        auto &sx = *sycl::ext::oneapi::group_local_memory_for_overwrite<
            float[NC][128]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
        const float* xh = in + (size_t) h * 128;
        for (int i = tid; i < NC * 32; i += 256) {
            const int c = i >> 5, e4 = i & 31;
            *(sycl::float4 *)&sx[c][e4 * 4] =
                *(const sycl::float4 *)(xh + (size_t)c * in_s + e4 * 4);
        }
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const int hlane = lane & 15, sub = lane >> 4;
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + warp * 4 + r * 2 + sub;
            const sycl::uint4 *r8 =
                (const sycl::uint4 *)(W + (size_t)row * 128);
            const sycl::uint4 w = hw_ldcs_u4(&r8[hlane]);
            float s[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const sycl::float4 a = *(const sycl::float4 *)&sx[c][hlane * 8];
                const sycl::float4 b =
                    *(const sycl::float4 *)&sx[c][hlane * 8 + 4];
                // + 0.0f normalizes -0.0f to +0.0f, matching warp_sum(s) adding +0.0f from inactive lanes 16..31
                s[c] = (sycl::bit_cast<float>(w.x() << 16) * a.x() +
                        sycl::bit_cast<float>(w.x() & 0xffff0000u) * a.y() +
                        sycl::bit_cast<float>(w.y() << 16) * a.z() +
                        sycl::bit_cast<float>(w.y() & 0xffff0000u) * a.w() +
                        sycl::bit_cast<float>(w.z() << 16) * b.x() +
                        sycl::bit_cast<float>(w.z() & 0xffff0000u) * b.y() +
                        sycl::bit_cast<float>(w.w() << 16) * b.z() +
                        sycl::bit_cast<float>(w.w() & 0xffff0000u) * b.w()) +
                       0.0f;
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = s[c];
#pragma unroll
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                for (int o = 8; o > 0; o >>= 1) v +=
                    dpct::experimental::permute_sub_group_by_xor(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), v,
                        o);
                if (hlane == 0) s_o[c][warp * 4 + r * 2 + sub] = v;
            }
        }
    } else {
        const float* xh = in + (size_t) h * K;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row0 + warp * 4 + j;
            const sycl::uint4 *r8 = (const sycl::uint4 *)(W + (size_t)row * K);
            float s[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] = 0.0f;
            for (int k = lane; k < K / 8; k += 32) {
                const sycl::uint4 w = hw_ldcs_u4(&r8[k]);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const sycl::float4 *x4 =
                        (const sycl::float4 *)(xh + (size_t)c * in_s);
                    const sycl::float4 a = x4[2 * k], b = x4[2 * k + 1];
                    s[c] += sycl::bit_cast<float>(w.x() << 16) * a.x() +
                            sycl::bit_cast<float>(w.x() & 0xffff0000u) * a.y() +
                            sycl::bit_cast<float>(w.y() << 16) * a.z() +
                            sycl::bit_cast<float>(w.y() & 0xffff0000u) * a.w() +
                            sycl::bit_cast<float>(w.z() << 16) * b.x() +
                            sycl::bit_cast<float>(w.z() & 0xffff0000u) * b.y() +
                            sycl::bit_cast<float>(w.w() << 16) * b.z() +
                            sycl::bit_cast<float>(w.w() & 0xffff0000u) * b.w();
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = warp_sum(s[c]);
                if (lane == 0) s_o[c][warp * 4 + j] = v;
            }
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (warp == 0)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = s_o[c][lane];
            if (out) out[(size_t) c * out_s + row0 + lane] = v;
            if (q8) q8_1_store_warp(v, q8 + (size_t) c * q8_s + row0 / 32, lane);
        }
}

__dpct_inline__ void mla_attn_kernel(const float *__restrict__ q_abs,
                                     const uint16_t *__restrict__ lat,
                                     const int *__restrict__ cells, int n_sel,
                                     int qk_nope, int kv_lora,
                                     float *__restrict__ ctx, bool q8,
                                     uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto smem = (float *)dpct_local;
    float* s_qa = smem;               // kv_lora
    float* s_p = s_qa + kv_lora;      // n_sel
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int h = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
#pragma unroll
    for (int i = tid; i < kv_lora; i += item_ct1.get_local_range(2))
        s_qa[i] = q_abs[(size_t)kv_lora * h + i];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float scale = sycl::rsqrt((float)qk_nope);
    for (int s = warp; s < n_sel; s += nw) {
        const int cell = cells[s];
        float dot = -INFINITY;
        if (cell >= 0) {
            float acc = 0.0f;
#pragma unroll
            for (int e = lane; e < kv_lora; e += 32) acc +=
                s_qa[e] * lat_any(lat, q8, kv_lora, cell, e);
            dot = warp_sum(acc) * scale;
        }
        if (lane == 0) s_p[s] = dot;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float mx = -INFINITY;
#pragma unroll
    for (int s = tid; s < n_sel; s += item_ct1.get_local_range(2))
        mx = sycl::fmax(mx, s_p[s]);
    mx = block_max(mx, sred);
    float den = 0.0f;
    for (int s = tid; s < n_sel; s += item_ct1.get_local_range(2)) {
        const float e =
            s_p[s] == -INFINITY ? 0.0f : sycl::native::exp(s_p[s] - mx);
        s_p[s] = e;
        den += e;
    }
    den = block_sum(den, sred);
    const float invd = 1.0f / den;
    for (int c = tid; c < kv_lora; c += item_ct1.get_local_range(2)) {
        float acc = 0.0f;
        for (int s = 0; s < n_sel; ++s) {
            const int cell = cells[s];
            if (cell >= 0) acc += (s_p[s] * invd) * lat_any(lat, q8, kv_lora, cell, c);
        }
        ctx[(size_t) kv_lora * h + c] = acc;
    }
}

// ---- MLA attention, split over the selected cells (flash-decoding): every head reads the SAME latents, so a block
// loads a chunk of MLA_CHUNK latent rows into shared memory once and scores it against ALL heads; per head it keeps
// its chunk's max, sum of exponentials and exp-weighted context, and the combine kernel merges the chunks.  At 2k
// selected cells this reads the latents once per layer instead of once per head (64x less).
// The grid is (chunks, head groups of MLA_HPB): ~20 chunks at 600 cells would leave most SMs idle with every head in
// one block (208 us a call on a V100); a group re-reads its chunk's latents, which is cheap next to the arithmetic.
// The latents stay FP16 in shared memory, as in the cache (34 KB at kv_lora 512; F32 rows were over Turing's 64 KB).
constexpr int MLA_CHUNK = 32;
constexpr int MLA_HPB = 16;
/* DPCT1110: The total declared local variable size in device function mla_split_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_split_kernel(const float *__restrict__ q_abs,
                                      const uint16_t *__restrict__ lat,
                                      const int *__restrict__ cells, int n_sel,
                                      int n_head, int qk_nope, int kv_lora,
                                      float *__restrict__ part, bool q8,
                                      uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto smem = (float *)dpct_local;
    uint16_t* sL = (uint16_t*) smem;                   // MLA_CHUNK x kv_lora, FP16
    float* sS = smem + MLA_CHUNK * kv_lora / 2;        // MLA_HPB x MLA_CHUNK scores -> weights
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[MLA_CHUNK]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int b = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
    const int h0 = item_ct1.get_group(1) * MLA_HPB,
              nh = sycl::min(MLA_HPB, n_head - h0);
    const int s0 = b * MLA_CHUNK;
    const int ns = sycl::min(MLA_CHUNK, n_sel - s0);
    if (tid < MLA_CHUNK) s_cell[tid] = tid < ns ? cells[s0 + tid] : -1;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    for (int i = tid; i < MLA_CHUNK * kv_lora;
         i += item_ct1.get_local_range(2)) {
        const int s = i / kv_lora, c = i - s * kv_lora;
        const int cell = s_cell[s];
        sL[i] = cell < 0 ? (uint16_t) 0 : q8 ? lat_h(lat_any(lat, true, kv_lora, cell, c)) : lat[(size_t) kv_lora * cell + c];
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float scale = sycl::rsqrt((float)qk_nope);
    // scores: a warp per head, the head's q in registers (kv_lora / 32 per lane), one warp reduction per cell
    for (int hh = warp; hh < nh; hh += nw) {
        float q[16];
        const float* qh = q_abs + (size_t) kv_lora * (h0 + hh);
#pragma unroll
        for (int j = 0; j < 16; ++j) q[j] = (lane + 32 * j) < kv_lora ? qh[lane + 32 * j] : 0.0f;
        for (int s = 0; s < MLA_CHUNK; ++s) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (lane + 32 * j < kv_lora) acc += q[j] * lat_f(sL[s * kv_lora + lane + 32 * j]);
            acc = warp_sum(acc);
            if (lane == 0) sS[hh * MLA_CHUNK + s] = s_cell[s] >= 0 ? acc * scale : -INFINITY;
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    // per head: the chunk's max and sum; the scores become exp-weights
    float* pm = part + ((size_t) b * n_head + h0) * (kv_lora + 2);
    for (int hh = warp; hh < nh; hh += nw) {
        const float v = lane < MLA_CHUNK ? sS[hh * MLA_CHUNK + lane] : -INFINITY;
        const float m = warp_max(v);
        const float e = (v == -INFINITY) ? 0.0f : sycl::native::exp(v - m);
        const float l = warp_sum(e);
        if (lane < MLA_CHUNK) sS[hh * MLA_CHUNK + lane] = e;
        if (lane == 0) {
            pm[(size_t) hh * (kv_lora + 2) + kv_lora] = m;
            pm[(size_t) hh * (kv_lora + 2) + kv_lora + 1] = l;
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    // exp-weighted context per head over this chunk
    for (int i = tid; i < nh * kv_lora; i += item_ct1.get_local_range(2)) {
        const int hh = i / kv_lora, c = i - hh * kv_lora;
        float acc = 0.0f;
#pragma unroll 8
        for (int s = 0; s < MLA_CHUNK; ++s) acc += sS[hh * MLA_CHUNK + s] * lat_f(sL[s * kv_lora + c]);
        pm[(size_t) hh * (kv_lora + 2) + c] = acc;
    }
}

__dpct_inline__ void mla_combine_kernel(const float *__restrict__ part,
                                        int n_chunks, int n_head, int kv_lora,
                                        float *__restrict__ ctx) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int h = item_ct1.get_group(2);
    float M = -INFINITY;
#pragma unroll
    for (int b = 0; b < n_chunks; ++b) M =
        sycl::fmax(M, part[((size_t)b * n_head + h) * (kv_lora + 2) + kv_lora]);
    float L = 0.0f;
    for (int b = 0; b < n_chunks; ++b) {
        const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
        if (pb[kv_lora] != -INFINITY) L +=
            sycl::native::exp(pb[kv_lora] - M) * pb[kv_lora + 1];
    }
    const float invL = L > 0.0f ? 1.0f / L : 0.0f;
    for (int c = item_ct1.get_local_id(2); c < kv_lora;
         c += item_ct1.get_local_range(2)) {
        float acc = 0.0f;
        for (int b = 0; b < n_chunks; ++b) {
            const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
            if (pb[kv_lora] != -INFINITY) acc +=
                sycl::native::exp(pb[kv_lora] - M) * pb[c];
        }
        ctx[(size_t) kv_lora * h + c] = acc * invL;
    }
}

// The split attention, take two (MAYA_GLM_MLA_ATTN2, glm_attn_bench): every head's arithmetic is mla_split_kernel's
// and mla_combine_kernel's - the same 32-cell chunks, each (head, cell) score from the lane's 16 products and the
// butterfly, the chunk's max / exp / sum, each column's context over the chunk's cells in order, then the chunks merged
// in order - so the same bits.  What changes is around it: HPB heads a block (each head is independent; 16 stages
// every chunk four times over 64 heads, 64 once), the butterflies across the VALU's lanes (L), the chunk's latent rows
// staged 16 bytes a lane (V, FP16 latents) instead of a division and a 2-byte load an element; and the merge
// (mla_combine2_kernel) takes each chunk's exp factor once a block instead of once a column, 128 columns a block.
template <int HPB, bool L, bool V>
/* DPCT1110: The total declared local variable size in device function mla_split2_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void mla_split2_kernel(const float *__restrict__ q_abs,
                                       const uint16_t *__restrict__ lat,
                                       const int *__restrict__ cells, int n_sel,
                                       int n_head, int qk_nope, int kv_lora,
                                       float *__restrict__ part, bool q8,
                                       uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto smem = (float *)dpct_local;
    uint16_t* sL = (uint16_t*) smem;                   // MLA_CHUNK x kv_lora, FP16
    float* sS = smem + MLA_CHUNK * kv_lora / 2;        // HPB x MLA_CHUNK scores -> weights
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[MLA_CHUNK]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int b = item_ct1.get_group(2), tid = item_ct1.get_local_id(2),
              lane = tid & 31, warp = tid >> 5,
              nw = item_ct1.get_local_range(2) >> 5;
    const int h0 = item_ct1.get_group(1) * HPB,
              nh = sycl::min(HPB, n_head - h0);
    const int s0 = b * MLA_CHUNK;
    const int ns = sycl::min(MLA_CHUNK, n_sel - s0);
    if (tid < MLA_CHUNK) s_cell[tid] = tid < ns ? cells[s0 + tid] : -1;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (V && !q8 && kv_lora % 8 == 0 && ((size_t) lat & 15) == 0) {
        const int per = kv_lora / 8;                   // a row's 16-byte pieces (the same halves as the element loop)
        for (int i = tid; i < MLA_CHUNK * per;
             i += item_ct1.get_local_range(2)) {
            const int r = i / per, c8 = i - r * per;
            const int cell = s_cell[r];
            ((sycl::uint4 *)sL)[i] =
                cell < 0
                    ? sycl::uint4(0u, 0u, 0u, 0u)
                    : ((const sycl::uint4 *)(lat + (size_t)kv_lora * cell))[c8];
        }
    } else {
        for (int i = tid; i < MLA_CHUNK * kv_lora;
             i += item_ct1.get_local_range(2)) {
            const int r = i / kv_lora, c = i - r * kv_lora;
            const int cell = s_cell[r];
            sL[i] = cell < 0 ? (uint16_t) 0 : q8 ? lat_h(lat_any(lat, true, kv_lora, cell, c)) : lat[(size_t) kv_lora * cell + c];
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float scale = sycl::rsqrt((float)qk_nope);
    for (int hh = warp; hh < nh; hh += nw) {
        float q[16];
        const float* qh = q_abs + (size_t) kv_lora * (h0 + hh);
#pragma unroll
        for (int j = 0; j < 16; ++j) q[j] = (lane + 32 * j) < kv_lora ? qh[lane + 32 * j] : 0.0f;
        for (int r = 0; r < MLA_CHUNK; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (lane + 32 * j < kv_lora) acc += q[j] * lat_f(sL[r * kv_lora + lane + 32 * j]);
            acc = wsum<L>(acc);
            if (lane == 0) sS[hh * MLA_CHUNK + r] = s_cell[r] >= 0 ? acc * scale : -INFINITY;
        }
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float* pm = part + ((size_t) b * n_head + h0) * (kv_lora + 2);
    for (int hh = warp; hh < nh; hh += nw) {
        const float v = lane < MLA_CHUNK ? sS[hh * MLA_CHUNK + lane] : -INFINITY;
        const float m = wmax<L>(v);
        const float e = (v == -INFINITY) ? 0.0f : sycl::native::exp(v - m);
        const float l = wsum<L>(e);
        if (lane < MLA_CHUNK) sS[hh * MLA_CHUNK + lane] = e;
        if (lane == 0) {
            pm[(size_t) hh * (kv_lora + 2) + kv_lora] = m;
            pm[(size_t) hh * (kv_lora + 2) + kv_lora + 1] = l;
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int i = tid; i < nh * kv_lora; i += item_ct1.get_local_range(2)) {
        const int hh = i / kv_lora, c = i - hh * kv_lora;
        float acc = 0.0f;
#pragma unroll 8
        for (int r = 0; r < MLA_CHUNK; ++r) acc += sS[hh * MLA_CHUNK + r] * lat_f(sL[r * kv_lora + c]);
        pm[(size_t) hh * (kv_lora + 2) + c] = acc;
    }
}

// mla_combine_kernel's merge, each chunk's factor expf(m_b - M) taken once a block (thread 0 runs the original's M and
// L loops in their order), a block a head and 128 columns; n_chunks <= kMlaCombine2Max (else the original)
constexpr int kMlaCombine2Max = 256;
__dpct_inline__ void mla_combine2_kernel(const float *__restrict__ part,
                                         int n_chunks, int n_head, int kv_lora,
                                         float *__restrict__ ctx) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_f = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[kMlaCombine2Max]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_ok = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned char[kMlaCombine2Max]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_ml = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int h = item_ct1.get_group(2);
    if (item_ct1.get_local_id(2) == 0) {
        float M = -INFINITY;
#pragma unroll
        for (int b = 0; b < n_chunks; ++b) M = sycl::fmax(
            M, part[((size_t)b * n_head + h) * (kv_lora + 2) + kv_lora]);
        float Lsum = 0.0f;
        for (int b = 0; b < n_chunks; ++b) {
            const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
            if (pb[kv_lora] != -INFINITY) Lsum +=
                sycl::native::exp(pb[kv_lora] - M) * pb[kv_lora + 1];
        }
        s_ml[0] = M;
        s_ml[1] = Lsum;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float M = s_ml[0], Lsum = s_ml[1];
    for (int b = item_ct1.get_local_id(2); b < n_chunks;
         b += item_ct1.get_local_range(2)) {
        const float mb = part[((size_t) b * n_head + h) * (kv_lora + 2) + kv_lora];
        s_ok[b] = mb != -INFINITY;
        s_f[b] = mb != -INFINITY ? sycl::native::exp(mb - M) : 0.0f;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float invL = Lsum > 0.0f ? 1.0f / Lsum : 0.0f;
    const int c = item_ct1.get_group(1) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (c >= kv_lora) return;
    float acc = 0.0f;
    for (int b = 0; b < n_chunks; ++b) {
        const float* pb = part + ((size_t) b * n_head + h) * (kv_lora + 2);
        if (s_ok[b]) acc += s_f[b] * pb[c];
    }
    ctx[(size_t) kv_lora * h + c] = acc * invL;
}

// mla_split_kernel's chunk on tensor cores (NVIDIA sm_80+, kv_lora 512): the scores are a 16-head x 32-cell product
// over 512 latent values and the context a 16 x 512 product over the 32 cells, so FP16 mma.sync (F32 sums) takes both
// instead of one shared-memory read per multiply-add.  q (with the score scale folded in) and the exp-weights enter as
// FP16 high + low parts, two mma each, so the products keep F32's precision; the latents are FP16 already.
// The 4 warps split the scores' 512 values (their partial scores summed in a fixed order) and the context's columns.
constexpr int MLA_KV = 512;
constexpr int MLA_ROW = MLA_KV + 8;   // halves per shared latent row: 16 bytes of pad put ldmatrix's 8 rows on distinct banks
constexpr int MLA_PROW = MLA_CHUNK + 8;
constexpr size_t MLA_MMA_SMEM = (size_t) MLA_CHUNK * MLA_ROW * 2 + (size_t) 4 * 16 * MLA_CHUNK * 4 + (size_t) 2 * 16 * MLA_PROW * 2;
__dpct_inline__ void mla_h2(float a, float b, uint32_t &hi, uint32_t &lo) {
    const sycl::half2 h =
        sycl::float2(a, b).convert<sycl::half, sycl::rounding_mode::rte>();
    const sycl::float2 r =
        h.template convert<float, sycl::rounding_mode::automatic>();
    const sycl::half2 l = sycl::float2(a - r.x(), b - r.y())
                              .convert<sycl::half, sycl::rounding_mode::rte>();
    hi = *(const uint32_t*) &h;
    lo = *(const uint32_t*) &l;
}
// a token's cells per block: at most MLA_NC blocks per head group, whole MLA_CHUNKs - a function of its cell count
// alone, so a token's sums are the same whichever tokens share its launch
constexpr int MLA_NC = 16;
__dpct_inline__ int mla_cblk(int n_sel) {
    return sycl::max(MLA_CHUNK,
                     ((n_sel + MLA_NC - 1) / MLA_NC + MLA_CHUNK - 1) /
                         MLA_CHUNK * MLA_CHUNK);
}
// the tokens of one launch (blockIdx.z): each one's selected cell count; mla_attend_rows: each one's own latents and
// cells too (tokens of different sequences: lat[tk] set), else the launch's lat and cells + tk * c_stride
struct MlaToks {
    int n_sel[kMlaTokMax];
    const uint16_t* lat[kMlaTokMax];
    const int* cells[kMlaTokMax];
};
// a block: 16 heads of one token over its cells [blockIdx.x * cblk, + cblk), MLA_CHUNK at a time with a running max
// and sum per head (the context rows rescaled when the max grows), so a block's partial covers cblk cells
/* DPCT1110: The total declared local variable size in device function mla_split_mma_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
mla_split_mma_kernel(const float *__restrict__ q_abs, int64_t q_stride,
                     const uint16_t *__restrict__ lat,
                     const int *__restrict__ cells, int64_t c_stride,
                     MlaToks nt, int n_head, int qk_nope,
                     float *__restrict__ part, bool q8, uint8_t *dpct_local) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800 &&      \
    !defined(MAYA_USE_HIP)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto smem4 = (sycl::uint4 *)dpct_local;
    uint16_t* sL = (uint16_t*) smem4;                       // MLA_CHUNK x MLA_ROW
    float* sS = (float*) (sL + MLA_CHUNK * MLA_ROW);        // per warp: 16 heads x MLA_CHUNK partial scores
    uint16_t* sP = (uint16_t*) (sS + 4 * 16 * MLA_CHUNK);   // exp-weights' high / low parts: 2 x 16 x MLA_PROW
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[MLA_CHUNK]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_l = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_a = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tk = item_ct1.get_group(0), n_sel = nt.n_sel[tk],
              cblk = mla_cblk(n_sel);
    const int c_begin = item_ct1.get_group(2) * cblk;
    if (c_begin >= n_sel) return;
    const int c_end = sycl::min(n_sel, c_begin + cblk);
    q_abs += tk * q_stride;
    if (nt.lat[tk] != nullptr) {
        lat = nt.lat[tk];
        cells = nt.cells[tk];
    } else {
        cells += tk * c_stride;
    }
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5,
              g = lane >> 2, t = lane & 3;
    const int h0 = item_ct1.get_group(1) * 16, nh = sycl::min(16, n_head - h0);
    float *pm =
        part + (((size_t)tk * MLA_NC + item_ct1.get_group(2)) * n_head + h0) *
                   (MLA_KV + 2);
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    const float scale = sycl::rsqrt((float)qk_nope);
    const uint32_t sL_a = (uint32_t) __cvta_generic_to_shared(sL);
    const int m = lane >> 3, r = lane & 7;
    float ctx[8][2][4] = {};   // this warp's 128 context columns of the 16 heads
    for (int sc = c_begin; sc < c_end; sc += MLA_CHUNK) {
        if (tid < MLA_CHUNK) s_cell[tid] = sc + tid < c_end ? cells[sc + tid] : -1;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (!q8) {
            sycl::uint4 v[MLA_CHUNK * MLA_KV / 8 / 128];
#pragma unroll
            for (int j = 0; j < MLA_CHUNK * MLA_KV / 8 / 128; ++j) {
                const int i = tid + 128 * j, s = i / (MLA_KV / 8), c8 = i % (MLA_KV / 8);
                const int cell = s_cell[s];
                v[j] = cell < 0 ? sycl::uint4(0, 0, 0, 0)
                                : ((const sycl::uint4 *)(lat + (size_t)MLA_KV *
                                                                   cell))[c8];
            }
#pragma unroll
            for (int j = 0; j < MLA_CHUNK * MLA_KV / 8 / 128; ++j) {
                const int i = tid + 128 * j, s = i / (MLA_KV / 8), c8 = i % (MLA_KV / 8);
                *(sycl::uint4 *)(sL + s * MLA_ROW + 8 * c8) = v[j];
            }
        } else if ((reinterpret_cast<unsigned long long>(lat) & 15ull) == 0ull) {
            // INT8 records (512 int8, then 16 FP16 steps: lat8_rec_bytes): 16 values a load, a thread's eight loads
            // and their steps issued before any is used - as the FP16 rows above.  The loop below read a value and its
            // step at a time, 128 dependent rounds a thread and chunk: ~44 us a chunk on an RTX 3090, 241 us a call
            // at five chunks a block where the FP16 path takes 50 (2026-11-14).  The same values: (float) int8 x
            // the step, rounded to FP16.
            constexpr int NL = MLA_CHUNK * MLA_KV / 16 / 128;   // 16-byte loads a thread: 8
            sycl::uint4 v[NL];
            float st[NL];
#pragma unroll
            for (int j = 0; j < NL; ++j) {
                const int i = tid + 128 * j, s = i / (MLA_KV / 16), c16 = i % (MLA_KV / 16);
                const int cell = s_cell[s];
                const uint8_t* rec = (const uint8_t*) lat + (size_t) lat8_rec_bytes(MLA_KV) * (cell < 0 ? 0 : cell);
                v[j] = cell < 0 ? sycl::uint4(0, 0, 0, 0)
                                : *(const sycl::uint4 *)(rec + 16 * c16);
                st[j] =
                    cell < 0
                        ? 0.0f
                        : sycl::vec<sycl::half, 1>(
                              ((const sycl::half *)(rec + MLA_KV))[c16 >> 1])
                              .convert<float,
                                       sycl::rounding_mode::automatic>()[0];
            }
#pragma unroll
            for (int j = 0; j < NL; ++j) {
                const int i = tid + 128 * j, s = i / (MLA_KV / 16), c16 = i % (MLA_KV / 16);
                const int8_t* b = (const int8_t*) &v[j];
                sycl::uint4 o[2];
                uint16_t* oh = (uint16_t*) o;
#pragma unroll
                for (int x = 0; x < 16; ++x) oh[x] = lat_h((float) b[x] * st[j]);
                sycl::uint4 *d = (sycl::uint4 *)(sL + s * MLA_ROW + 16 * c16);
                d[0] = o[0];
                d[1] = o[1];
            }
        } else {
            for (int i = tid; i < MLA_CHUNK * MLA_KV; i += 128) {
                const int s = i / MLA_KV, c = i - s * MLA_KV, cell = s_cell[s];
                sL[s * MLA_ROW + c] = cell < 0 ? (uint16_t) 0 : lat_h(lat_any(lat, true, MLA_KV, cell, c));
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        {   // scores over this warp's 128 latent values
            float acc[4][4] = {};
            const float* q0 = q_abs + (size_t) MLA_KV * (h0 + g) + 128 * warp + 2 * t;
            const float* q1 = q0 + (size_t) MLA_KV * 8;
            const bool r0 = g < nh, r1 = g + 8 < nh;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = 128 * warp + 16 * ks;
                const sycl::float2 x[4] = {
                    r0 ? *(const sycl::float2 *)(q0 + 16 * ks)
                       : sycl::float2(0.f, 0.f),
                    r1 ? *(const sycl::float2 *)(q1 + 16 * ks)
                       : sycl::float2(0.f, 0.f),
                    r0 ? *(const sycl::float2 *)(q0 + 16 * ks + 8)
                       : sycl::float2(0.f, 0.f),
                    r1 ? *(const sycl::float2 *)(q1 + 16 * ks + 8)
                       : sycl::float2(0.f, 0.f)};
                uint32_t ah[4], al[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    mla_h2(x[i].x() * scale, x[i].y() * scale, ah[i], al[i]);
#pragma unroll
                for (int np = 0; np < 2; ++np) {   // two cell tiles of 8 per ldmatrix.x4
                    uint32_t b[4];
                    const uint32_t addr =
                        sL_a + 2u * (uint32_t) ((16 * np + (m >> 1) * 8 + r) * MLA_ROW + k0 + (m & 1) * 8);
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                                 "{%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]),
                                   "=r"(b[3])
                                 : "r"(addr));
#else
                    dpct::experimental::matrix::ldmatrix((uintptr_t)addr, &b[0],
                                                         &b[1], &b[2], &b[3]);
#endif
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float* c = acc[2 * np + h];
#pragma unroll
                        for (int lo = 0; lo < 2; ++lo) {
                            const uint32_t* a = lo ? al : ah;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16."
                                "f32 {%0,%1,%2,%3}, "
                                "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                                  "r"(b[2 * h]), "r"(b[2 * h + 1]));
#else
                            {
                                volatile void *d_mat_frag_ct1[4] = {
                                    &c[0], &c[1], &c[2], &c[3]};
                                sycl::vec<uint32_t, 4> a_mat_frag_ct1(
                                    a[0], a[1], a[2], a[3]);
                                sycl::vec<uint32_t, 2> b_mat_frag_ct1(
                                    b[2 * h], b[2 * h + 1]);
                                sycl::vec<float, 4> c_mat_frag_ct1(c[0], c[1],
                                                                   c[2], c[3]);
                                dpct::experimental::matrix::mma<
                                    16, 8, 16, sycl::half, float>(
                                    reinterpret_cast<volatile void **>(
                                        d_mat_frag_ct1),
                                    &a_mat_frag_ct1, &b_mat_frag_ct1,
                                    &c_mat_frag_ct1);
                            }
#endif
                        }
                    }
                }
            }
            float* sw = sS + warp * 16 * MLA_CHUNK;
#pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                *(sycl::float2 *)(sw + g * MLA_CHUNK + 8 * n8 + 2 * t) =
                    sycl::float2(acc[n8][0], acc[n8][1]);
                *(sycl::float2 *)(sw + (g + 8) * MLA_CHUNK + 8 * n8 + 2 * t) =
                    sycl::float2(acc[n8][2], acc[n8][3]);
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        // per head: the running max and sum, the rescale of the context so far, the exp-weights' FP16 parts
        for (int hh = warp; hh < 16; hh += 4) {
            const float sc4 = sS[hh * MLA_CHUNK + lane] + sS[(16 + hh) * MLA_CHUNK + lane] +
                              sS[(32 + hh) * MLA_CHUNK + lane] + sS[(48 + hh) * MLA_CHUNK + lane];
            const float v = s_cell[lane] >= 0 && hh < nh ? sc4 : -INFINITY;
            const float m_old = s_m[hh], m_new = sycl::fmax(m_old, warp_max(v));
            const float alpha =
                m_old == -INFINITY ? 0.0f : sycl::native::exp(m_old - m_new);
            const float e =
                (v == -INFINITY) ? 0.0f : sycl::native::exp(v - m_new);
            const float l = warp_sum(e);
            const sycl::half eh =
                sycl::vec<float, 1>(e)
                    .convert<sycl::half, sycl::rounding_mode::rte>()[0];
            sP[hh * MLA_PROW + lane] =
                sycl::bit_cast<unsigned short, sycl::half>(eh);
            sP[(16 + hh) * MLA_PROW + lane] =
                sycl::bit_cast<unsigned short, sycl::half>(
                    sycl::vec<float, 1>(
                        e - sycl::vec<sycl::half, 1>(eh)
                                .convert<float,
                                         sycl::rounding_mode::automatic>()[0])
                        .convert<sycl::half, sycl::rounding_mode::rte>()[0]);
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            if (lane == 0) {
                s_m[hh] = m_new;
                s_l[hh] = s_l[hh] * alpha + l;
                s_a[hh] = alpha;
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        {   // the exp-weighted context over this warp's 128 columns
            uint32_t ah[2][4], al[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint16_t* P = sP + 16 * q * MLA_PROW;
                    uint32_t* a = q ? al[ks] : ah[ks];
                    a[0] = *(const uint32_t*) (P + g * MLA_PROW + 16 * ks + 2 * t);
                    a[1] = *(const uint32_t*) (P + (g + 8) * MLA_PROW + 16 * ks + 2 * t);
                    a[2] = *(const uint32_t*) (P + g * MLA_PROW + 16 * ks + 8 + 2 * t);
                    a[3] = *(const uint32_t*) (P + (g + 8) * MLA_PROW + 16 * ks + 8 + 2 * t);
                }
            }
            const float a0 = s_a[g], a1 = s_a[g + 8];
#pragma unroll
            for (int np = 0; np < 8; ++np) {   // two column tiles of 8 per ldmatrix.x4.trans
                const int c0 = 128 * warp + 16 * np;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    ctx[np][h][0] *= a0;
                    ctx[np][h][1] *= a0;
                    ctx[np][h][2] *= a1;
                    ctx[np][h][3] *= a1;
                }
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[4];
                    const uint32_t addr =
                        sL_a + 2u * (uint32_t) ((16 * ks + (m & 1) * 8 + r) * MLA_ROW + c0 + (m >> 1) * 8);
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared."
                                 "b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]),
                                   "=r"(b[3])
                                 : "r"(addr));
#else
                    dpct::experimental::matrix::ldmatrix(
                        (uintptr_t)addr, &b[0], &b[1], &b[2], &b[3], true);
#endif
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const uint32_t* a = q ? al[ks] : ah[ks];
                            float* c = ctx[np][h];
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16."
                                "f32 {%0,%1,%2,%3}, "
                                "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                                  "r"(b[2 * h]), "r"(b[2 * h + 1]));
#else
                            {
                                volatile void *d_mat_frag_ct1[4] = {
                                    &c[0], &c[1], &c[2], &c[3]};
                                sycl::vec<uint32_t, 4> a_mat_frag_ct1(
                                    a[0], a[1], a[2], a[3]);
                                sycl::vec<uint32_t, 2> b_mat_frag_ct1(
                                    b[2 * h], b[2 * h + 1]);
                                sycl::vec<float, 4> c_mat_frag_ct1(c[0], c[1],
                                                                   c[2], c[3]);
                                dpct::experimental::matrix::mma<
                                    16, 8, 16, sycl::half, float>(
                                    reinterpret_cast<volatile void **>(
                                        d_mat_frag_ct1),
                                    &a_mat_frag_ct1, &b_mat_frag_ct1,
                                    &c_mat_frag_ct1);
                            }
#endif
                        }
                    }
                }
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
#pragma unroll
    for (int np = 0; np < 8; ++np) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = 128 * warp + 16 * np + 8 * h + 2 * t;
            if (g < nh) * (sycl::float2 *)(pm + (size_t)g * (MLA_KV + 2) + c) =
                sycl::float2(ctx[np][h][0], ctx[np][h][1]);
            if (g + 8 < nh)
                *(sycl::float2 *)(pm + (size_t)(g + 8) * (MLA_KV + 2) + c) =
                    sycl::float2(ctx[np][h][2], ctx[np][h][3]);
        }
    }
    if (tid < nh) {
        pm[(size_t) tid * (MLA_KV + 2) + MLA_KV] = s_m[tid];
        pm[(size_t) tid * (MLA_KV + 2) + MLA_KV + 1] = s_l[tid];
    }
#endif
}

// the merge of mla_split_mma_kernel's partials (MLA_NC slots a token): a block per (head, 128 columns, token), the
// chunks' weights computed once into shared memory, then one coalesced pass over the chunks' partial rows
__dpct_inline__ void mla_combine_wide_kernel(const float *__restrict__ part,
                                             MlaToks nt, int n_head,
                                             int kv_lora,
                                             float *__restrict__ ctx,
                                             int64_t ctx_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[MLA_NC]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_red =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int h = item_ct1.get_group(2), tk = item_ct1.get_group(0),
              tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int n_chunks = (nt.n_sel[tk] + mla_cblk(nt.n_sel[tk]) - 1) / mla_cblk(nt.n_sel[tk]);
    const size_t st = (size_t) n_head * (kv_lora + 2);
    const float* ph = part + (size_t) tk * MLA_NC * st + (size_t) h * (kv_lora + 2);
    float M = -INFINITY;
#pragma unroll
    for (int b = tid; b < n_chunks; b += 128)
        M = sycl::fmax(M, ph[b * st + kv_lora]);
    M = warp_max(M);
    if (lane == 0) s_red[warp] = M;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    M = sycl::fmax(sycl::fmax(s_red[0], s_red[1]),
                   sycl::fmax(s_red[2], s_red[3]));
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float L = 0.0f;
    for (int b = tid; b < n_chunks; b += 128) {
        const float mb = ph[b * st + kv_lora];
        const float w = mb == -INFINITY ? 0.0f : sycl::native::exp(mb - M);
        s_w[b] = w;
        L += w * ph[b * st + kv_lora + 1];
    }
    L = warp_sum(L);
    if (lane == 0) s_red[warp] = L;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    L = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    const float invL = L > 0.0f ? 1.0f / L : 0.0f;
    const int c = item_ct1.get_group(1) * 128 + tid;
    if (c >= kv_lora) return;
    float acc = 0.0f;
#pragma unroll 8
    for (int b = 0; b < n_chunks; ++b) acc += s_w[b] * ph[b * st + c];
    ctx[tk * ctx_stride + (size_t) kv_lora * h + c] = acc * invL;
}

__dpct_inline__ void swiglu_q8_kernel(const float *__restrict__ gate,
                                      const float *__restrict__ up, float limit,
                                      int n, block_q8_1 *__restrict__ hq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;   // n % 32 == 0
    const float g = sycl::fmin(gate[i], limit);
    const float u = sycl::fmin(sycl::fmax(up[i], -limit), limit);
    q8_1_store_warp((g / (1.0f + sycl::native::exp(-g))) * u, hq + i / 32,
                    item_ct1.get_local_id(2) & 31);
}

// ---------------------------------------------------------------- routed experts
constexpr int ROUTE_THREADS = 320;

// the k largest of sel[0..E) in descending order, ties by the lower index - exactly the stable-descending rank rule
// (rank(e) = #{f: sel f > sel e} + #{f < e: sel f == sel e}) - as k rounds of a block argmax; sel is consumed
// (the picked entries become -inf).  All threads of the block call it.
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

// topk_argmax's picks (the largest first, ties to the lower id, a non-finite pick -1; the picks left at -inf in sel)
// for E <= 512, by warp 0 alone: its 16 values a lane in registers and k rounds of a warp arg-max, no block barrier -
// topk_argmax's k rounds of two barriers each were half of a 20 us route on an RTX 5060 Ti.  The block waits for it
inline void topk_warp(float *sel, int E, int k, int *out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (item_ct1.get_local_id(2) < 32) {
        const int lane = item_ct1.get_local_id(2);
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + 32 * j;
            v[j] = e < E ? sel[e] : -INFINITY;
        }
        for (int r = 0; r < k; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int e = lane + 32 * j;
                if (e < E && (v[j] > bv || (v[j] == bv && e < bi))) {
                    bv = v[j];
                    bi = e;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const float ov = dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), bv, o);
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const int oi = dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const bool ok = bi >= 0 && bi < E && sycl::isfinite(bv);
            if (ok) {
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if (lane + 32 * j == bi) v[j] = -INFINITY;
            }
            if (lane == 0) out[r] = ok ? bi : -1;
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + 32 * j;
            if (e < E) sel[e] = v[j];
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
}

// topk_warp's picks by rank instead of k rounds (MAYA_GLM_ROUTE_RANK, on by default; =0: topk_warp): thread e counts
// the scores that beat its own - larger, or equal at a lower id - and the experts of rank < k write their id at their
// rank, those of rank k .. k + n2 - 1 theirs in out2 (the near misses).  The same order as topk_warp's k rounds (the
// largest first, ties to the lower id), every thread at once - topk_warp's one warp of serial rounds was 6.5 us of a
// V100 route, this 2.3.  A warp's 32 ids [wb, wb + 32) are one span: a score at an id below it beats e when it is >=
// e's, above it when it is >, and only the span's own 32 need the id compare.  For E % 32 == 0, E <= blockDim.x and
// finite scores (a route with a non-finite one is refused - its picks unused; the slots no rank fills stay -1).  sel
// is left as it was (topk_warp leaves its picks at -inf: nothing reads them)
inline void topk_rank(const float *sel, int E, int k, int *out, int n2 = 0,
                      int *out2 = nullptr) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int e = item_ct1.get_local_id(2), wb = e & ~31;
    if (e < k) out[e] = -1;
    if (e < n2) out2[e] = -1;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (e < E) {
        const float v = sel[e];
        int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        const sycl::float4 *s4 = (const sycl::float4 *)sel;
#pragma unroll 4
        for (int q = 0; q < wb / 4; ++q) {
            const sycl::float4 o = s4[q];
            r0 += o.x() >= v;
            r1 += o.y() >= v;
            r2 += o.z() >= v;
            r3 += o.w() >= v;
        }
#pragma unroll
        for (int j = wb; j < wb + 32; ++j) {
            const float o = sel[j];
            r0 += (o > v) | ((o == v) & (j < e));
        }
#pragma unroll 4
        for (int q = (wb + 32) / 4; q < E / 4; ++q) {
            const sycl::float4 o = s4[q];
            r0 += o.x() > v;
            r1 += o.y() > v;
            r2 += o.z() > v;
            r3 += o.w() > v;
        }
        const int r = r0 + r1 + r2 + r3;
        if (r < k) out[r] = e;
        else if (r - k < n2) out2[r - k] = e;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
}

struct RouteArgs {
    const float* logits;
    const float* bias;
    int n_expert, k;
    float w_scale;
    int norm_w;
    int layer;
    const float* x;
    int n_embd;
    MoeDev d;
    const float* sh_gate;
    const float* sh_up;
    float sh_limit;
    int n_ff_sh;
    block_q8_1* sh_hq;
    const float* pred_logits;   // the next layer's router on this layer's input (nullptr: no prediction)
    const float* pred_bias;
    int max_pf;                 // prefetch at most this many predicted non-resident experts of the next layer
    const float* ahead_logits;  // n_ahead x n_expert: the next layers' routers on this layer's input (LOOKAHEAD)
    const float* ahead_bias[kAhead];
    int n_ahead;
    int skip_from;              // experts not in VRAM at route rank >= skip_from are left out (no fetch, no wait):
                                // the draft block, MAYA_GLM_TRUNK_KEEP (0: all of them; >= k: none)
    unsigned long long cpu_plan;   // the CPU LANE: of f RAM-tier experts, (plan >> 4 f) & 15 go to the host (0: off)
    int promote_min;            // MAYA_GLM_PROMOTE_MIN: keep a fetched expert only when its aged route count
                                // clears this; 0 keeps the old rule (a spare, if one is free)
    int pf_rank;                // MAYA_GLM_PREFETCH_RANK: prefetch only the prediction's first pf_rank ranks
    int near_n;                 // MAYA_GLM_ROUTE_LOG: the route's next near_n ranks after the top k (0: none)
    int win;                    // a verify window's token: the CPU lane's answer slot (0: the lone one)
    unsigned int* scr_used;     // a verify window's layer: the scratch slots its tokens took (bit 31: one was taken
                                // twice), so the batched experts read each token's own (null: entry i's slot)
    const int* skip;            // set_skip's flag: non-zero = a token past a wrong draft (see moe_route_kernel)
    int win_n;                  // a batched verify window's tokens (0: not one) - the host spreads their CPU lanes
    int disk_skip_from;         // MAYA_GLM_DISK_SKIP_FROM: experts in neither VRAM nor the RAM tier at route rank
                                // >= this are left out (no disk read); >= k: none
    float disk_skip_w;          // MAYA_GLM_DISK_SKIP_W: ... and, at any rank, those whose share of the route's
                                // weights is below this (0: none)
    float miss_skip_w;          // MAYA_GLM_MISS_SKIP_W (prototype): experts not in VRAM whose share of the route's
                                // weights is below this are left out like skip_from's, at any rank (0: none)
    int win_rows;               // win / win_n are a batched rows step's row and rows (MAYA_GLM_GROUP_EXPERTS)
    float affinity;             // MAYA_GLM_ROUTE_AFFINITY: added to a VRAM-resident expert's selection score (its
                                // weight stays its own probability) - LOSSY, it changes which experts run (0: off)
    int rank_sel;               // the selections by topk_rank (MAYA_GLM_ROUTE_RANK; the host checks E fits it)
    unsigned long long* prof;   // MAYA_GLM_ROUTE_PROF (measurement): block 0's cycles from its start to each phase's
                                // end, summed over routes (host-mapped; [15] counts the routes); null: off
    int fast;                   // MAYA_GLM_ROUTE_FAST (on by default; =0: the old order, A/B): the error flag from
                                // its device copy, the request's x out at the start, the plan's reads in parallel
                                // into shared memory, the request head a thread a field - the same plan and request
    float res_w;                // MAYA_GLM_RESIDENT_SKIP_W (CHANGES THE ANSWERS - Turbo): a routed expert, in VRAM or not,
                                // whose share of the route's weights is below this is left out (0: none) ...
    int res_k;                  // ... MAYA_GLM_RESIDENT_TOPK: only the res_k heaviest of the route's experts run
                                // (0: all); the top-1 always runs, the kept weights are renormalised when the model's are
    int norm_mode;              // glm-dsa B5.1: kRouteNormClamp (Maya, llama.cpp) or kRouteNormHf (glm-dsa, + 1e-20)
    unsigned long long rand_seed = 0;   // glm-dsa B15.7: MAYA_GLM_RANDOM_ROUTING's seed (0: the router's own ids)
    int scr_slots = 8;                  // 8 default, 16 with MAYA_GLM_WIN_SCRATCH_16=1
    int* prov = nullptr;                // a provisional route (prov_t >= 1): the window's serial and log (see ProvLog)
    int prov_t = 0;
};

// kExt: the glm-dsa additions to the route - the HF weight normalisation (norm_mode, B5.1) and the bench mode's random
// ids (rand_seed, B15.7) - are compiled into their own instance only.  moe_route launches kExt = false for Maya's
// route (the clamp normalisation, no bench seed: GLM-5.3-Flash), which is v1.1.56's kernel line for line: in the one
// shared kernel the extra branch and its local arrays moved the whole kernel's register allocation and schedule
// (nvcc 12.4, sm_70: 72 registers / 64 B of stack -> 64 / 176 B).  Same arithmetic either way.
template <bool kExt>
/* DPCT1110: The total declared local variable size in device function moe_route_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void moe_route_kernel(const MAYA_GRID_CONSTANT RouteArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid = item_ct1.get_local_id(2), lane = tid & 31;
    /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
    const long long rp_t0 = maya::gpuport::dev_clock64();
/* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
#define ROUTE_MARK(i) do {                                                     \
    if (a.prof != nullptr && tid == 0)                                         \
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(    \
            a.prof + (i), (unsigned long long)(maya::gpuport::dev_clock64() - rp_t0));            \
} while (0)
    // a token past a wrong draft (set_skip): every expert not in VRAM is left out - no fetch, no CPU work, no counts
    const bool skipped = a.skip != nullptr && *a.skip;
    const int skip_from = skipped ? 0 : a.skip_from;
    if (item_ct1.get_group(2) > 0) {
        if (skipped) return;
        // the shared expert's swiglu + q8_1 (warp-aligned 32-runs)
        const int i = (item_ct1.get_group(2) - 1) * ROUTE_THREADS + tid;
        if (i >= a.n_ff_sh) return;
        const float g = sycl::fmin(a.sh_gate[i], a.sh_limit);
        const float u =
            sycl::fmin(sycl::fmax(a.sh_up[i], -a.sh_limit), a.sh_limit);
        q8_1_store_warp((g / (1.0f + sycl::native::exp(-g))) * u,
                        a.sh_hq + i / 32, lane);
        return;
    }
    const int E = a.n_expert;
    auto &s_p =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sel =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(
            sycl::ext::oneapi::this_work_item::get_work_group<
                3>()); // (topk_rank reads it as float4)
    auto &s_ids = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_mask =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_seq =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &bad = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid == 0)
        bad = a.fast && a.d.route_err_d != nullptr ? (*a.d.route_err_d != 0 ? 1 : 0)
                                                   : (a.d.route_error != nullptr && *a.d.route_error != 0 ? 1 : 0);
    // ROUTE_FAST: the FFN input out to the request's slot now (this route's slot: seq is this kernel's to advance),
    // its PCIe writes beside the selection instead of after the plan - whether or not the CPU lane takes an expert.
    // When direct GPU-to-GPU peer mailbox is active (peer_req != nullptr), overlap the compact 4.6 KB q8_1 pr->xq
    // write using coalesced 128-bit uint4 stores instead of the 16 KB FP32 rq->x write.
    if (a.fast) {
        if (a.d.peer_req == nullptr) {
            MoeRequest* rq0 = ring_entry(a.d.ring, *a.d.seq + 1, a.d.ring_n, a.d.ring_stride);
#pragma unroll
            for (int e = tid; e < a.n_embd; e += ROUTE_THREADS)
                rq0->x[e] = a.x[e];
        }
#if defined(MAYA_USE_HIP)
        else if (a.d.peer_xq != nullptr) {
            auto* pr0 = (maya::kernels::glm_hip_mb::PeerReq*) a.d.peer_req;
            const int nbytes = (a.n_embd / 32) * 36;
            if ((nbytes & 15) == 0 && ((((uintptr_t) a.d.peer_xq) | ((uintptr_t) pr0->xq)) & 15u) == 0) {
                const int n4 = nbytes >> 4;
                const uint4* xsrc4 = (const uint4*) a.d.peer_xq;
                uint4* xdst4 = (uint4*) pr0->xq;
                for (int w = tid; w < n4; w += ROUTE_THREADS) xdst4[w] = xsrc4[w];
            } else {
                const int nwords = nbytes >> 2;
                const unsigned int* xsrc = (const unsigned int*) a.d.peer_xq;
                unsigned int* xdst = (unsigned int*) pr0->xq;
                for (int w = tid; w < nwords; w += ROUTE_THREADS) xdst[w] = xsrc[w];
            }
        }
#endif
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    // the CPU lane's frequency counts age: every 4096 routes all of them halve (the whole block, before any use)
    if (a.cpu_plan != 0ull && a.d.dcnt != nullptr && ((*a.d.seq + 1) & 4095u) == 0u)
#pragma unroll
        for (int i = tid; i < a.d.n_keys; i += ROUTE_THREADS) a.d.dcnt[i] >>= 1;
    for (int e = tid; e < E; e += ROUTE_THREADS) {
        const float p = 1.0f / (1.0f + sycl::native::exp(-a.logits[e]));
        s_p[e] = p;
        s_sel[e] = a.bias ? p + a.bias[e] : p;
        if (a.affinity > 0.0f && a.d.tab != nullptr && a.d.tab[(size_t) a.layer * E + e] != 0ull) s_sel[e] += a.affinity;
        if (!sycl::isfinite((float)(a.logits[e])) || !sycl::isfinite(s_sel[e]))
            dpct::atomic_fetch_max<sycl::access::address_space::generic_space>(
                &bad, 1);
    }
    auto &s_bv =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_bi = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    ROUTE_MARK(0);   // the sigmoid scores
    // the NEAR MISSES (MAYA_GLM_ROUTE_LOG only, cache studies): ranks k+1 .. k+near_n by the same selection score -
    // topk_rank has them with the top k; else the top k are -inf in s_sel after the selection, so it simply goes on
    // (s_sel is rewritten for the prediction below)
    auto &s_near =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[16]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (a.rank_sel) topk_rank(s_sel, E, a.k, s_ids, a.near_n, s_near);
    else if (E <= 512) topk_warp(s_sel, E, a.k, s_ids);
    /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
    else topk_argmax(s_sel, E, a.k, s_ids, s_bv, s_bi);
    if (kExt && a.rand_seed != 0ull && tid == 0) glmd::random_route_apply(a.rand_seed, (uint32_t) a.layer, *a.d.seq, E, a.k, s_ids, s_p);   // glm-dsa B15.7
    ROUTE_MARK(1);   // the top k
    if (tid == 0)
#pragma unroll
        for (int i = 0; i < a.k; ++i)
            if (s_ids[i] < 0 || s_ids[i] >= E) dpct::atomic_fetch_max<
                sycl::access::address_space::generic_space>(&bad, 1);
    if (a.near_n > 0 && !a.rank_sel) {
        if (E <= 512) topk_warp(s_sel, E, a.near_n, s_near);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        else topk_argmax(s_sel, E, a.near_n, s_near, s_bv, s_bi);
    }
    // the next layer's predicted top-k (same selection rule, its own bias)
    auto &s_pred = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid < 8) s_pred[tid] = -1;
    if (a.pred_logits != nullptr) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int e = tid; e < E; e += ROUTE_THREADS) {
            const float p =
                1.0f / (1.0f + sycl::native::exp(-a.pred_logits[e]));
            s_sel[e] = a.pred_bias ? p + a.pred_bias[e] : p;   // s_sel is free again: the selection is done
            if (!sycl::isfinite((float)(a.pred_logits[e])) ||
                !sycl::isfinite(s_sel[e]))
                dpct::atomic_fetch_max<
                    sycl::access::address_space::generic_space>(&bad, 2);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (a.rank_sel) topk_rank(s_sel, E, a.k, s_pred);
        else if (E <= 512) topk_warp(s_sel, E, a.k, s_pred);
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        else topk_argmax(s_sel, E, a.k, s_pred, s_bv, s_bi);
        if (tid == 0)
#pragma unroll
            for (int i = 0; i < a.k; ++i)
                if (s_pred[i] < 0 || s_pred[i] >= E) dpct::atomic_fetch_max<
                    sycl::access::address_space::generic_space>(&bad, 2);
    }
    // LOOKAHEAD: one warp per later layer, its top-k in registers (E <= 512; the same selection rule and ties)
    auto &s_ah =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<short[kAhead][8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if ((tid >> 5) < a.n_ahead) {
        const int w = tid >> 5;
        const float* lg = a.ahead_logits + (size_t) w * E;
        const float* bs = a.ahead_bias[w];
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = lane + 32 * j;
            float x = -INFINITY;
            if (e < E) {
                const float p = 1.0f / (1.0f + sycl::native::exp(-lg[e]));
                x = bs ? p + bs[e] : p;
                if (!sycl::isfinite((float)(lg[e])) || !sycl::isfinite(x))
                    dpct::atomic_fetch_max<
                        sycl::access::address_space::generic_space>(&bad, 3);
            }
            v[j] = x;
        }
        for (int r = 0; r < a.k; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (lane + 32 * j < E && (v[j] > bv || (v[j] == bv && lane + 32 * j < bi))) {
                    bv = v[j];
                    bi = lane + 32 * j;
                }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const float ov = dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), bv, o);
                /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const int oi = dpct::experimental::permute_sub_group_by_xor(
                    0xffffffffu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (lane + 32 * j == bi) v[j] = -INFINITY;
            if (lane == 0) {
                const bool valid = bi >= 0 && bi < E && sycl::isfinite(bv);
                s_ah[w][r] = (short) (valid ? bi : -1);
                if (!valid) dpct::atomic_fetch_max<
                    sycl::access::address_space::generic_space>(&bad, 3);
            }
        }
    }
    // the routed experts' VRAM and RAM-tier table entries, loaded at once (thread 0's plan below read them one after
    // another, each a dependent global load)
    auto &s_tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rtab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid < a.k && tid < 8) {
        const int e = s_ids[tid];
        const size_t key = (size_t) a.layer * E + (size_t) (e >= 0 && e < E ? e : 0);
        s_tab[tid] = a.d.tab[key];
        s_rtab[tid] = a.d.tab[(size_t) a.d.n_keys + key];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    ROUTE_MARK(2);   // near misses, prediction, lookahead, the table entries
    if (bad != 0) {
        if (tid == 0) {
            // No probability/table lookup or DMA for an invalid route. Still publish and retire its sequence.
            if (a.d.route_error != nullptr && *a.d.route_error == 0) *a.d.route_error = 4 * a.layer + bad;
            if (a.d.route_err_d != nullptr && *a.d.route_err_d == 0) *a.d.route_err_d = 4 * a.layer + bad;
            *a.d.wait_seq = 0u;
            if (a.d.cpu_seq != nullptr) *a.d.cpu_seq = 0u;
            *a.d.cpu_flag = 0;
            *a.d.pf_n = 0;
#pragma unroll
            for (int i = 0; i < a.k; ++i) {
                a.d.plan_ptr[i] = a.d.fetch_src[i] = 0ull;
                a.d.plan_w[i] = 0.0f;
                a.d.plan_id[i] = -1;
            }
            const unsigned int seq = *a.d.seq + 1;
            *a.d.seq = seq;
            MoeRequest* rq = ring_entry(a.d.ring, seq, a.d.ring_n, a.d.ring_stride);
            rq->layer = a.layer;
            rq->error = bad;
            rq->win = a.win;
            rq->win_n = a.win_n;
            rq->win_rows = a.win_rows;
            /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
            sycl::atomic_fence(sycl::memory_order::acq_rel,
                               sycl::memory_scope::system);
            rq->seq = seq;
            /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
            sycl::atomic_fence(sycl::memory_order::acq_rel,
                               sycl::memory_scope::system);
#if defined(MAYA_USE_HIP)
            if (a.d.peer_req != nullptr) {
                auto* pr = (maya::kernels::glm_hip_mb::PeerReq*) a.d.peer_req;
                if (a.d.cpu_seq != nullptr) *a.d.cpu_seq = seq | maya::kernels::glm_hip_mb::kSeqNoAddBit;
                pr->ne = 0;
                __threadfence_system();
                pr->seq = seq;
                __threadfence_system();
            }
#endif
        }
        return;
    }
    auto &s_fetch =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_promo =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cpu =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_skip =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pne = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_peer_ok = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pptr = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pw = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_npf = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pfid = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pfptr = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    // the route counts the CPU lane's plan reads, one thread an expert (a route's experts are distinct keys): thread
    // 0's loop below took them one dependent read-modify-write after another
    auto &s_cnt =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_plan = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_fsrc = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const bool lane_plan = a.cpu_plan != 0ull && skip_from > 0;
    // a provisional route (ProvLog): its log entry; its counts are not added here (prov_commit adds a kept token's) -
    // the plan reads the count the increment would give
    ProvLog* const plog = a.prov != nullptr
        ? (ProvLog*) ((char*) a.prov + kProvHead) + ((size_t) a.prov_t * (size_t) a.prov[1] + (size_t) a.layer) : nullptr;
    if (tid < a.k && tid < 8) {
        const bool counted = lane_plan && a.d.dcnt != nullptr;
        const size_t ck = (size_t) a.layer * E + s_ids[tid];
        s_cnt[tid] = !counted ? 0u : plog != nullptr ? a.d.dcnt[ck] + 1u : ++a.d.dcnt[ck];
        if (plog != nullptr) plog->cnt[tid] = counted ? (int) ck : -1;
    } else if (plog != nullptr && tid < 8) {
        plog->cnt[tid] = -1;
    }
    // ROUTE_FAST: what thread 0's plan reads from global memory, loaded at once - the route experts' counts (after the
    // increments above: a route's keys are distinct) and helper flags, this layer's spares, and the next layer's
    // spares and the predicted experts' entries.  The plan keeps its own copies of the spares it takes and writes
    // the global ones as before; nothing else it reads changes under it (its table writes are other keys)
    auto &s_rc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_ho =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint8_t[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_pho =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint8_t[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kSpares]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sp1 = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kSpares]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_ptab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_prtab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (a.fast) {
        const size_t lk = (size_t) a.layer * E;
        if (tid < a.k && tid < 8) {
            const size_t key = lk + s_ids[tid];
            s_rc[tid] = a.d.dcnt == nullptr ? 0u : lane_plan ? s_cnt[tid] : a.d.dcnt[key];
            s_ho[tid] = a.d.helper_owned ? a.d.helper_owned[key] : (uint8_t) 0;
        } else if (tid >= 32 && tid < 32 + kSpares) {
            s_sp[tid - 32] = a.d.tab[2 * (size_t) a.d.n_keys + (size_t) a.layer * kSpares + (tid - 32)];
        } else if (tid >= 64 && tid < 64 + kSpares && a.pred_logits != nullptr) {
            s_sp1[tid - 64] = a.d.tab[2 * (size_t) a.d.n_keys + (size_t) (a.layer + 1) * kSpares + (tid - 64)];
        } else if (tid >= 96 && tid < 96 + a.k && tid < 104 && a.pred_logits != nullptr) {
            const int i = tid - 96, e = s_pred[i];
            if (e >= 0) {
                const size_t key = (size_t) (a.layer + 1) * E + e;
                s_ptab[i] = a.d.tab[key];
                s_prtab[i] = a.d.tab[(size_t) a.d.n_keys + key];
                s_pho[i] = a.d.helper_owned ? a.d.helper_owned[key] : (uint8_t) 0;
            }
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    ROUTE_MARK(3);   // the route counts
    // ROUTE_FAST: the weights' sum and the CPU lane's picks in warp 0 - each lane adds the k weights in route order
    // (thread 0's sum, the same bits); the picks, thread 0's coldest-first (ties: the later in route order) taken
    // to_cpu times, are the experts whose rank in that order is below to_cpu: a lane an expert, its rank by shuffles
    float inv_w = 1.0f;
    unsigned int host_w = 0;
    if (a.fast && tid < 32) {
        const float pv = tid < a.k ? s_p[s_ids[tid]] : 0.0f;
        double sum = 0.0;
        /* DPCT1108: '__shfl_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
#pragma unroll
        for (int i = 0; i < a.k; ++i) sum +=
            (double)dpct::experimental::select_from_sub_group(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                pv, i);
        inv_w =
            (float)(!a.norm_w ? 1.0
                    : kExt && a.norm_mode == kRouteNormHf
                        ? 1.0 / (sum + 1e-20)
                        : 1.0 / sycl::fmax(sum,
                                           6.103515625e-5)) /* glm-dsa B5.1 */;
        if (lane_plan) {
            const float msw = skipped ? 0.0f : a.miss_skip_w;
            const bool light = msw > 0.0f && (float) ((double) pv * inv_w) < msw;
            const bool ram = tid < a.k && tid < skip_from && !light && s_tab[tid] == 0ull && s_rtab[tid] != 0ull &&
                             s_ho[tid] == 0;
            const unsigned int rm = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        ram
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>());
            const int to_cpu =
                (int)((a.cpu_plan >> (4 * sycl::popcount(rm))) & 15ull);
            const unsigned int c = ram ? s_cnt[tid] : 0u;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                /* DPCT1108: '__shfl_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                const unsigned int cj =
                    dpct::experimental::select_from_sub_group(
                        0xffffffffu,
                        sycl::ext::oneapi::this_work_item::get_sub_group(), c,
                        j);
                if (((rm >> j) & 1u) && (cj < c || (cj == c && j > tid))) ++rank;
            }
            host_w = sycl::reduce_over_group(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                (0xffffffffu &
                 (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                             .get_local_linear_id())) &&
                        ram && rank < to_cpu
                    ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group()
                                  .get_local_linear_id())
                    : 0,
                sycl::ext::oneapi::plus<>());
        }
    }
    if (tid == 0) {
        /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        const long long pt0 =
            maya::gpuport::dev_clock64(); // (ROUTE_PROF: the plan's own phases, prof[9..13])
        long long pt[4] = {pt0, pt0, pt0, pt0};
        float inv = inv_w;
        if (!a.fast) {
            double sum = 0.0;
#pragma unroll
            for (int i = 0; i < a.k; ++i) sum += (double)s_p[s_ids[i]];
            inv = (float)(!a.norm_w ? 1.0
                          : kExt && a.norm_mode == kRouteNormHf
                              ? 1.0 / (sum + 1e-20)
                              : 1.0 / sycl::fmax(
                                          sum,
                                          6.103515625e-5)) /* glm-dsa B5.1 */;
        }
        unsigned int mask = 0, fetch = 0, promo = 0, cpu = 0, skip = 0;
        int pne = 0;
        bool peer_all_helper = (a.d.peer_req != nullptr && a.d.helper_ptr != nullptr && a.d.peer_xq != nullptr);
        // RESIDENT_SKIP_W / _TOPK: the experts the token goes without, wherever they live (not for a token past a wrong
        // draft: that one already leaves out everything it can).  Rank = the weight order, ties by route order.
        unsigned int drop = 0;
        if (!skipped && a.k > 1 && (a.res_w > 0.0f || a.res_k > 0)) {
            double all = 0.0;
#pragma unroll
            for (int i = 0; i < a.k; ++i) all += (double)s_p[s_ids[i]];
            double kept = 0.0;
            for (int i = 0; i < a.k; ++i) {
                const float v = s_p[s_ids[i]];
                int rank = 0;
                for (int j = 0; j < a.k; ++j) {
                    const float u = s_p[s_ids[j]];
                    rank += (j != i) && (u > v || (u == v && j < i));
                }
                const bool out = rank != 0 && ((a.res_k > 0 && rank >= a.res_k) || (a.res_w > 0.0f && (double) v < (double) a.res_w * all));
                if (out) drop |= 1u << i;
                else kept += (double) v;
            }
            if (a.norm_w && drop != 0u) inv =
                (float)(kExt && a.norm_mode == kRouteNormHf
                            ? 1.0 / (kept + 1e-20)
                            : 1.0 / sycl::fmax(kept, 6.103515625e-5));
        }
        unsigned long long* rtab = a.d.tab + a.d.n_keys;
        unsigned long long* spares = a.d.tab + 2 * (size_t) a.d.n_keys + (size_t) a.layer * kSpares;
        int next_spare = 0;
        int n_pr = 0;   // (a provisional route: its promotions logged)
        // MAYA_GLM_MISS_SKIP_W: a light expert (its share of the route's weights below the bar) that is not in VRAM
        // is left out instead of fetched or computed on the CPU - the weight it carries is what the token loses
        const float msw = skipped ? 0.0f : a.miss_skip_w;
        const auto light_miss = [&](int i) { return msw > 0.0f && (float) ((double) s_p[s_ids[i]] * inv) < msw; };
        // the CPU LANE: of this route's f RAM-tier experts, cpu_take(f) (the plan's split table) are computed by the
        // host from their RAM-tier blobs while the device pulls the others over PCIe - the COLDEST by the route counts
        // (ties: the later in route order), so the hot ones are still promoted into VRAM
        unsigned int host_set = host_w;
        /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        pt[0] = maya::gpuport::dev_clock64(); // the weights' sum
        if (!a.fast && lane_plan) {
            int f_ram = 0, ri[8];
            unsigned int rcnt[8];
            for (int i = 0; i < a.k; ++i) {
                const size_t key = (size_t) a.layer * E + s_ids[i];
                const unsigned int c = s_cnt[i];
                if (i < skip_from && !light_miss(i) && s_tab[i] == 0ull && s_rtab[i] != 0ull &&
                    !(a.fast ? s_ho[i] != 0 : a.d.helper_owned && a.d.helper_owned[key])) {
                    ri[f_ram] = i;
                    rcnt[f_ram++] = c;
                }
            }
            const int to_cpu = (int) ((a.cpu_plan >> (4 * f_ram)) & 15ull);
            for (int t = 0; t < to_cpu && t < f_ram; ++t) {
                int best = -1;
#pragma unroll
                for (int j = 0; j < f_ram; ++j)
                    if (((host_set >> ri[j]) & 1u) == 0u && (best < 0 || rcnt[j] <= rcnt[best])) best = j;
                host_set |= 1u << ri[best];
            }
        }
        /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        pt[1] = maya::gpuport::dev_clock64(); // the CPU lane's picks
        for (int i = 0; i < a.k; ++i) {
            const bool dropped = (drop >> i) & 1u;
            const float w = dropped ? 0.0f : (float) ((double) s_p[s_ids[i]] * inv * a.w_scale);
            s_w[i] = w;
            const size_t key = (size_t) a.layer * E + s_ids[i];
            unsigned long long ptr = s_tab[i];
            unsigned long long src = 0ull;
            s_pp[i] = 0ull;
            s_cs[i] = 0ull;
            if (dropped) {
                ptr = 0ull;   // RESIDENT_SKIP_W / _TOPK: left out (a null plan entry, no fetch, no CPU work, weight 0)
            } else if (ptr == 0ull && (i >= skip_from || light_miss(i))) {
                // left out: the expert kernels skip a null plan entry (a draft only has to be a good guess)
            } else if (ptr == 0ull && (a.fast ? s_ho[i] != 0 : a.d.helper_owned && a.d.helper_owned[key])) {
                // A helper resident is claimed BEFORE PCIe quotas, promotion or disk skipping.
                // cpu_src stays zero: the host resolves this key in the helper's own cache.
                cpu |= 1u << i;
                if (peer_all_helper) {
                    const unsigned long long hp = a.d.helper_ptr[key];
                    if (hp != 0ull && pne < 8) {
                        s_pptr[pne] = hp;
                        s_pw[pne] = w;
                        ++pne;
                    } else {
                        peer_all_helper = false;
                    }
                }
            } else if (ptr == 0ull) {
                peer_all_helper = false;
                src = s_rtab[i];
                if (src != 0ull && ((host_set >> i) & 1u)) {
                    // to the host: a null plan entry (the expert kernels skip it), no spare, no fetch
                    cpu |= 1u << i;
                    s_cs[i] = src;
                    src = 0ull;
                } else if (src == 0ull && (i >= a.disk_skip_from || (float) ((double) s_p[s_ids[i]] * inv) < a.disk_skip_w)) {
                    // on disk only and ranked low: left out like a draft's miss (the expert kernels skip a null
                    // plan entry) - this token goes without it instead of waiting on a disk read
                    skip |= 1u << i;
                } else {
                    // not in VRAM: land it in a spare slot of this layer (it becomes resident: the table says so
                    // from here on) or, with none left, in this entry's scratch slot.  promote_min > 1: keep it
                    // only when its aged route count clears the bar - one-offs take scratch and do not churn the tier
                    const unsigned int rc = a.fast ? s_rc[i] : a.d.dcnt != nullptr ? a.d.dcnt[key] : 0u;
                    unsigned long long* const sp = a.fast ? s_sp : spares;
                    while (next_spare < kSpares && sp[next_spare] == 0ull) ++next_spare;
                    if (next_spare < kSpares && (a.promote_min <= 1 || rc >= (unsigned int) a.promote_min)) {
                        ptr = sp[next_spare];
                        sp[next_spare] = 0ull;
                        if (a.fast) spares[next_spare] = 0ull;
                        a.d.tab[key] = ptr;
                        promo |= 1u << i;
                        s_pp[i] = ptr;
                        if (plog != nullptr) {   // (logged: prov_commit gives the spare back if the token is cancelled)
                            plog->pr_key[n_pr] = (int) key;
                            plog->pr_sp[n_pr] = next_spare;
                            plog->pr_ptr[n_pr] = ptr;
                            ++n_pr;
                        }
                    } else if (a.scr_used != nullptr) {
                        // a verify window: a scratch slot no earlier token of the layer took
                        const unsigned int u = *a.scr_used;
                        int j = 0;
                        const int n_scr = a.scr_slots > 8 ? 16 : 8;
                        while (j < n_scr && ((u >> j) & 1u)) ++j;
                        if (j < n_scr) {
                            *a.scr_used = u | (1u << j);
                            ptr = a.d.scratch[j];
                        } else {
                            a.scr_used[1] |= 0x80000000u;   // sticky for the window (word 0 resets each layer)
                            // a staggered group (bits 8-15 for 8 slots, bits 16-31 for 16 slots: its own slots) reuses
                            // one of ITS slots so it never overwrites the other staggered group's active slots
                            const unsigned int own = (u >> n_scr) & ((1u << n_scr) - 1u);
                            int f = i;
                            if (own != 0u) {
                                const int n = i % sycl::popcount(own);
                                f = 0;
#pragma unroll
                                for (int c = 0; f < n_scr; ++f)
                                    if (((own >> f) & 1u) && c++ == n) break;
                            }
                            ptr = a.d.scratch[f];
                        }
                    } else {
                        ptr = a.d.scratch[i];
                    }
                    if (src != 0ull) fetch |= 1u << i;
                    else mask |= 1u << i;   // only on disk: the host provides the source
                }
            }
            s_plan[i] = ptr;   // (out to the device's plan below, a thread an entry)
            s_fsrc[i] = src;
        }
        s_mask = mask;
        s_fetch = fetch;
        s_promo = promo;
        s_cpu = cpu;
        s_skip = skip;
        /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        pt[2] = maya::gpuport::dev_clock64(); // the entries' plan
        // PREFETCH: the predicted experts of the next layer that are not in VRAM but are in the RAM tier claim
        // that layer's spares now (one spare stays for its real misses); the side stream copies them while this
        // layer and the next one's attention compute, and the next route sees them as resident.  Only the
        // prediction's first pf_rank ranks (MAYA_GLM_PREFETCH_RANK): its top guesses are right almost always (Maya-M
        // on a 3090 + 3060, the next layer used rank 0 / 1 / 2 / 3 96 / 88 / 75 / 62 % of the time, ranks 4..7 52 .. 24 %)
        // - the first NON-resident guess is often a low rank, and a wrong copy costs the link what a right one saves
        int npf = 0;
        if (a.pred_logits != nullptr && a.max_pf > 0 && !skipped) {
            const int L1 = a.layer + 1;
            unsigned long long* sp1 = a.d.tab + 2 * (size_t) a.d.n_keys + (size_t) L1 * kSpares;
            for (int i = 0; i < a.k && i < a.pf_rank && npf < a.max_pf; ++i) {
                const int e = s_pred[i];
                if (e < 0) continue;
                const size_t key = (size_t) L1 * E + e;
                if (a.fast ? s_ptab[i] != 0ull || s_pho[i] != 0
                           : a.d.tab[key] != 0ull || (a.d.helper_owned && a.d.helper_owned[key])) continue;
                const unsigned long long src = a.fast ? s_prtab[i] : rtab[key];
                if (src == 0ull) continue;
                unsigned long long* const q1 = a.fast ? s_sp1 : sp1;
                int navail = 0, first = -1;
#pragma unroll
                for (int j = 0; j < kSpares; ++j)
                    if (q1[j] != 0ull) {
                        ++navail;
                        if (first < 0) first = j;
                    }
                if (navail < 2) break;
                const unsigned long long dst = q1[first];
                q1[first] = 0ull;
                if (a.fast) sp1[first] = 0ull;
                a.d.tab[key] = dst;
                a.d.pf_src[npf] = src;
                a.d.pf_dst[npf] = dst;
                s_pfid[npf] = e;
                s_pfptr[npf] = dst;
                if (plog != nullptr) {
                    plog->pf_key[npf] = (int) key;
                    plog->pf_sp[npf] = first;
                    plog->pf_ptr[npf] = dst;
                }
                ++npf;
            }
        }
        if (plog != nullptr) {
            plog->n_pr = n_pr;
            plog->n_pf = npf;
            plog->stamp = a.prov[0];
        }
        *a.d.pf_n = npf;
        s_npf = npf;
        s_pne = peer_all_helper ? pne : 0;
        s_peer_ok = peer_all_helper ? 1 : 0;
        const unsigned int seq = *a.d.seq + 1;
        *a.d.seq = seq;
        s_seq = seq;
        *a.d.wait_seq = mask ? seq : 0u;
#if defined(MAYA_USE_HIP)
        if (a.d.cpu_seq != nullptr) {
            if (a.d.peer_req != nullptr && !cpu) *a.d.cpu_seq = seq | maya::kernels::glm_hip_mb::kSeqNoAddBit;
            else *a.d.cpu_seq = cpu ? seq : 0u;
        }
#else
        if (a.d.cpu_seq != nullptr) *a.d.cpu_seq = cpu ? seq : 0u;
#endif
        *a.d.cpu_flag = 0;
        /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        pt[3] = maya::gpuport::dev_clock64(); // the prefetch and the sequence
        if (a.prof != nullptr) {
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                a.prof + 9, (unsigned long long)(pt[0] - pt0));
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                a.prof + 10, (unsigned long long)(pt[1] - pt[0]));
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                a.prof + 11, (unsigned long long)(pt[2] - pt[1]));
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                a.prof + 12, (unsigned long long)(pt[3] - pt[2]));
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    ROUTE_MARK(4);   // thread 0's plan
    if (tid < 8) {
        const bool on = tid < a.k;
        if (on) {
            a.d.plan_ptr[tid] = s_plan[tid];
            a.d.plan_w[tid] = s_w[tid];
            a.d.plan_id[tid] = s_ids[tid];
        }
        a.d.fetch_src[tid] = on ? s_fsrc[tid] : 0ull;
    }
    MoeRequest* rq = ring_entry(a.d.ring, s_seq, a.d.ring_n, a.d.ring_stride);
#if defined(MAYA_USE_HIP)
    if (a.d.peer_req != nullptr) {
        auto* pr = (maya::kernels::glm_hip_mb::PeerReq*) a.d.peer_req;
        const int pne_v = s_peer_ok ? s_pne : 0;
        if (pne_v > 0) {
            if (!a.fast) {
                const int nwords = (a.n_embd / 32) * 9;   // sizeof(block_q8_1) == 36 == 9 uint32s
                const unsigned int* xsrc = (const unsigned int*) a.d.peer_xq;
                unsigned int* xdst = (unsigned int*) pr->xq;
                for (int w = tid; w < nwords; w += ROUTE_THREADS) xdst[w] = xsrc[w];
            }
            if (tid < 8) {
                pr->ptr[tid] = tid < pne_v ? s_pptr[tid] : 0ull;
                pr->w[tid] = tid < pne_v ? s_pw[tid] : 0.0f;
            }
        }
        if (tid == 0) pr->ne = pne_v;
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            pr->seq = s_seq;
            __threadfence_system();
        }
        if (s_peer_ok) {
            if (tid == 0) s_cpu = 0u;   // handled GPU-to-GPU; fast_service only tracks LFU & processed++
            __syncthreads();
        } else if (s_cpu != 0u) {
            for (int e = tid; e < a.n_embd; e += ROUTE_THREADS) rq->x[e] = a.x[e];
        }
    } else
#endif
    if (s_cpu != 0u && !a.fast)
#pragma unroll
        for (int e = tid; e < a.n_embd; e += ROUTE_THREADS) rq->x[e] = a.x[e];
    // the request's fields before x: put together in shared memory by thread 0, then out over PCIe in 8-byte words by
    // as many threads at once (thread 0's ~70 scalar stores to host memory one after another were most of the
    // kernel's time); the first word holds seq (written last, below) and layer - layer goes alone
    constexpr int kHeadWords = (int) (offsetof(MoeRequest, x) / 8);
    static_assert(offsetof(MoeRequest, x) % 8 == 0 && offsetof(MoeRequest, layer) == 4, "MoeRequest's head");
    auto &s_rq = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kHeadWords]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    ROUTE_MARK(5);   // the plan out, the request's x
    if (a.fast) {
        // the same fields as thread 0's loop below, a thread a field (or a route entry's fields)
        MoeRequest* q = (MoeRequest*) s_rq;
        if (tid == 0) {
            q->layer = a.layer;
            q->error = 0;
            q->miss_mask = s_mask;
            q->fetch_mask = s_fetch;
            q->promo_mask = s_promo;
            q->cpu_mask = s_cpu;
            q->win = a.win;
            q->win_n = a.win_n;
            q->win_rows = a.win_rows;
            q->pad_ = a.prov != nullptr ? (int) ((((unsigned int) a.prov[0] & kProvSerMask) << 4) | (unsigned int) a.prov_t) : 0;   // (ProvLog)
            q->skip_mask = s_skip;
            q->pf_n = s_npf;
            rq->layer = a.layer;
        } else if (tid >= 32 && tid < 40) {
            const int i = tid - 32;
            const bool on = i < a.k;
            q->ids[i] = on ? s_ids[i] : 0;
            q->w[i] = on ? s_w[i] : 0.0f;
            q->promo_ptr[i] = on ? s_pp[i] : 0ull;
            q->pred[i] = on ? s_pred[i] : 0;
            q->cpu_src[i] = on ? s_cs[i] : 0ull;
            q->pf_ids[i] = i < s_npf ? s_pfid[i] : 0;
            q->pf_ptr[i] = i < s_npf ? s_pfptr[i] : 0ull;
        } else if (tid >= 64 && tid < 64 + kAhead * 8) {
            const int d2 = (tid - 64) / 8, i = (tid - 64) % 8;
            q->ahead[d2][i] = d2 < a.n_ahead && i < a.k ? s_ah[d2][i] : (short) -1;
        } else if (tid >= 128 && tid < 144) {
            const int i = tid - 128;
            q->near_ids[i] = i < a.near_n ? (short) s_near[i] : (short) -1;
        }
    } else if (tid == 0) {
        MoeRequest* q = (MoeRequest*) s_rq;
        q->layer = a.layer;
        q->error = 0;
        q->miss_mask = s_mask;
        q->fetch_mask = s_fetch;
        q->promo_mask = s_promo;
        q->cpu_mask = s_cpu;
        q->win = a.win;
        q->win_n = a.win_n;
        q->win_rows = a.win_rows;
        q->pad_ = a.prov != nullptr ? (int) ((((unsigned int) a.prov[0] & kProvSerMask) << 4) | (unsigned int) a.prov_t) : 0;   // (ProvLog)
        q->skip_mask = s_skip;
        for (int i = 0; i < 8; ++i) {
            const bool on = i < a.k;   // (the entries past k as the host never reads them: zero)
            q->ids[i] = on ? s_ids[i] : 0;
            q->w[i] = on ? s_w[i] : 0.0f;
            q->promo_ptr[i] = on ? s_pp[i] : 0ull;
            q->pred[i] = on ? s_pred[i] : 0;
            q->cpu_src[i] = on ? s_cs[i] : 0ull;
            q->pf_ids[i] = i < s_npf ? s_pfid[i] : 0;
            q->pf_ptr[i] = i < s_npf ? s_pfptr[i] : 0ull;
        }
        q->pf_n = s_npf;
#pragma unroll
        for (int d2 = 0; d2 < kAhead; ++d2)
#pragma unroll
            for (int i = 0; i < 8; ++i) q->ahead[d2][i] =
                d2 < a.n_ahead && i < a.k ? s_ah[d2][i] : (short)-1;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            q->near_ids[i] = i < a.near_n ? (short)s_near[i] : (short)-1;
        rq->layer = a.layer;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    ROUTE_MARK(6);   // the request's head put together
#pragma unroll
    for (int w8 = 1 + tid; w8 < kHeadWords;
         w8 += ROUTE_THREADS)((unsigned long long *)rq)[w8] = s_rq[w8];
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    ROUTE_MARK(7);   // the head out to host memory and fenced
    if (tid == 0) {
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
        rq->seq = s_seq;
#if defined(__HIPCC__)
        // The CPU polls this signal without a stream query. As in upstream #697,
        // publish the signal itself after publishing the request payload.
        __threadfence_system();
#endif
    }
    ROUTE_MARK(8);   // the sequence published
    if (a.prof != nullptr && tid == 0)
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            a.prof + 15, 1ull);
#undef ROUTE_MARK
}

// a bounded wait for the host's answer gave up (MoeDev::wait_diag, read by the host's stall report): one thread
inline void wait_gave_up(unsigned int* diag, unsigned int kind, unsigned int need, unsigned int saw) {
    if (diag == nullptr) return;
    volatile unsigned int* v = diag;
    maya::gpuport::sys_store_mapped((unsigned int *)&v[1], kind);
    maya::gpuport::sys_store_mapped((unsigned int *)&v[2], need);
    maya::gpuport::sys_store_mapped((unsigned int *)&v[3], saw);
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    maya::gpuport::sys_store_mapped((unsigned int *)&v[0], maya::gpuport::sys_load_mapped((const unsigned int *)&v[0]) + 1u);
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
}

__dpct_inline__ void moe_wait_kernel(MoeDev d, int n_embd) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_need =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    if (tid == 0) s_need = *d.wait_seq;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (s_need == 0) return;
    const MoeResponse* r = (const MoeResponse*) d.resp;
    if (tid == 0) {
        // spin on the host's answer (bounded: a dead host must not hang the GPU forever - ~60 s)
        unsigned int wait_spins = 0;
        while (maya::gpuport::sys_load(&r->seq) != s_need) {
            if (++wait_spins > maya::gpuport::wait_reads()) {
                wait_gave_up(d.wait_diag, 1u, s_need, maya::gpuport::sys_load(&r->seq)); break;
            }
        }
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    // the disk-only experts: the host read each into host-mapped memory and answers with that SOURCE; the
    // fetch kernel copies it into the slot the route already planned
    const unsigned int pm = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->ptr_mask);
    if (tid < 8 && (pm >> tid) & 1u) d.fetch_src[tid] = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->ptr[tid]);
    const int nu = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->n_upd);
#pragma unroll
    for (int u = tid; u < nu && u < 64; u += item_ct1.get_local_range(2))
        d.tab[maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->upd_key[u])] = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->upd_val[u]);
    if (maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->cpu)) {
#pragma unroll
        for (int e = tid; e < n_embd; e += item_ct1.get_local_range(2))
            d.cpu_part[e] = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->cpu_part[e]);
        if (tid == 0) *d.cpu_flag = 1;
    }
}

// the CPU LANE's answer for the last route (when it sent experts to the host): spin, then out += its weighted sum
__dpct_inline__ void moe_cpu_wait_kernel(MoeDev d, int n_embd, float *out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_need =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    if (tid == 0) s_need = *d.cpu_seq;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (s_need == 0) return;
    const CpuAnswer* r = (const CpuAnswer*) d.cpu_ans;
    if (tid == 0) {
        unsigned int wait_spins = 0; // bounded like moe_wait (~60 s)
        while (maya::gpuport::sys_load(&r->seq) != s_need) {
            if (++wait_spins > maya::gpuport::wait_reads()) {
                wait_gave_up(d.wait_diag, 2u, s_need, maya::gpuport::sys_load(&r->seq)); break;
            }
        }
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
#pragma unroll
    for (int e = tid; e < n_embd; e += item_ct1.get_local_range(2)) out[e] +=
        maya::gpuport::sys_load_mapped(&((const CpuAnswer *)r)->part[e]);
}

// the deferred form (MAYA_GLM_DEFER_CPU): the answer of a layer whose FFN write already went out without it, added to
// the streams it would have reached - R[j] += post[j] * part (the layer's FFN-side post weights)
__dpct_inline__ void moe_cpu_wait_streams_kernel(MoeDev d, int n_embd,
                                                 const float *post, float *R,
                                                 int hc) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_need =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_post =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    if (tid == 0) s_need = *d.cpu_seq;
    if (tid < hc) s_post[tid] = post[tid];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (s_need == 0) return;
    const CpuAnswer* r = (const CpuAnswer*) d.cpu_ans;
    if (tid == 0) {
        unsigned int wait_spins = 0;
        while (maya::gpuport::sys_load(&r->seq) != s_need) {
            if (++wait_spins > maya::gpuport::wait_reads()) {
                wait_gave_up(d.wait_diag, 3u, s_need, maya::gpuport::sys_load(&r->seq)); break;
            }
        }
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int e = tid; e < n_embd; e += item_ct1.get_local_range(2)) {
        const float v = maya::gpuport::sys_load_mapped(&((const CpuAnswer *)r)->part[e]);
#pragma unroll
        for (int j = 0; j < hc; ++j) R[(size_t)j * n_embd + e] += s_post[j] * v;
    }
}

__dpct_inline__ void moe_prefetch_kernel(MoeDev d, size_t n16) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int n = *d.pf_n;
    for (int i = 0; i < n; ++i) {
        const sycl::uint4 *s = (const sycl::uint4 *)d.pf_src[i];
        sycl::uint4 *t = (sycl::uint4 *)d.pf_dst[i];
#pragma unroll
        for (size_t j =
                 item_ct1.get_group(2) * (size_t)item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
             j < n16; j += (size_t)item_ct1.get_group_range(2) *
                           item_ct1.get_local_range(2))
            t[j] = s[j];
    }
}

// MAYA_GLM_STREAM_FETCH: the response's streamed entries (posted before their disk reads finished).  0 when the
// route had no disk misses, or the answer is not this route's (a wait that gave up).
inline unsigned int moe_stream_mask(const MoeDev &d) {
    if (d.wait_seq == nullptr || d.resp == nullptr) return 0u;
    const unsigned int need = maya::gpuport::dev_load((const unsigned int *)d.wait_seq);
    if (need == 0u) return 0u;
    const volatile MoeResponse* r = (const volatile MoeResponse*) d.resp;
    return maya::gpuport::sys_load_mapped(&r->seq) == need ? maya::gpuport::sys_load_mapped(&r->stream_mask) : 0u;
}

// entry i of a streamed response: each chunk copied from its RAM landing slot once the host's read of it set its
// ready bit (part * n + chunk, fast_read_part's layout), so the PCIe pull runs behind the SSD read instead of after
// it (zephel01/Abyss d626d96).  Block b takes the chunks b modulo their count; with more blocks than chunks each chunk
// is split between them.  A bit that never comes gives up after ~60 s like moe_wait.  (Every value deciding this
// block's path is the same for all its threads: the __syncthreads below are reached by all or none.)
/* DPCT1110: The total declared local variable size in device function moe_stream_copy exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
inline void moe_stream_copy(const MoeDev &d, int i, const uint8_t *s,
                            uint8_t *t) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const volatile MoeResponse *r = (const volatile MoeResponse *)d.resp;
    const int rch = maya::gpuport::sys_load_mapped(&r->s_chunks);
    const unsigned long long gu = maya::gpuport::sys_load_mapped(&r->s_gu), dn = maya::gpuport::sys_load_mapped(&r->s_dn);
    const int nb = 3 * rch, G = (int)item_ct1.get_group_range(2),
              b = (int)item_ct1.get_group(2);
    const bool split = G >= nb;
    const int nsub = split ? G / nb : 1, sub = split ? b / nb : 0;
    if (nb <= 0 || sub >= nsub) return;
    for (int bit = split ? b % nb : b; bit < nb; bit += split ? nb : G) {
        const int part = bit / rch, c = bit % rch;
        const unsigned long long len = part == 2 ? dn : gu;
        const unsigned long long piece = ((len + (unsigned long long) rch - 1) / rch + 4095ull) & ~4095ull;
        const unsigned long long c0 = sycl::min(len,
                                                (unsigned long long)c * piece),
                                 c1 = sycl::min(len, c0 + piece);
        if (c1 <= c0) continue;
        const unsigned long long n = c1 - c0, per = ((n + nsub - 1) / nsub + 15ull) & ~15ull;
        const unsigned long long a0 = sycl::min(n,
                                                (unsigned long long)sub * per),
                                 a1 = sycl::min(n, a0 + per);
        if (a1 <= a0) continue;
        if (item_ct1.get_local_id(2) == 0) {
            unsigned int wait_spins = 0;
            while (((maya::gpuport::sys_load(&r->ready[i]) >> bit) & 1u) == 0u) {
                if (++wait_spins > maya::gpuport::wait_reads()) break;
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700
                /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
                __nanosleep(128); // (fewer polls over PCIe beside the copies)
#endif
            }
            /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
            sycl::atomic_fence(sycl::memory_order::acq_rel,
                               sycl::memory_scope::system);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        const unsigned long long off = (part == 0 ? 0ull : part == 1 ? gu : 2ull * gu) + c0 + a0;
        const uint8_t* sp = s + off;
        uint8_t* tp = t + off;
        const size_t nbytes = (size_t) (a1 - a0);
        if ((((unsigned long long) sp | (unsigned long long) tp) & 15ull) == 0ull) {
            const size_t m16 = nbytes / 16;
#pragma unroll
            for (size_t j = item_ct1.get_local_id(2); j < m16;
                 j += item_ct1.get_local_range(2))((sycl::uint4 *)tp)[j] =
                ((const sycl::uint4 *)sp)[j];
#pragma unroll
            for (size_t j = m16 * 16 + item_ct1.get_local_id(2); j < nbytes;
                 j += item_ct1.get_local_range(2)) tp[j] = sp[j];
        } else {
#pragma unroll
            for (size_t j = item_ct1.get_local_id(2); j < nbytes;
                 j += item_ct1.get_local_range(2)) tp[j] = sp[j];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

__dpct_inline__ void stream_copy_uint4(const sycl::uint4 *s, sycl::uint4 *t,
                                       size_t start, size_t stride,
                                       size_t n16) {
#if !defined(MAYA_USE_HIP)
    size_t j = start;
    const size_t stride4 = stride * 4;
    for (; j + stride * 3 < n16; j += stride4) {
        /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 v0 = *(s + j);
        /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 v1 = *(s + j + stride);
        /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 v2 = *(s + j + stride * 2);
        /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const sycl::uint4 v3 = *(s + j + stride * 3);
        /* DPCT1098: The '=' expression is used instead of the __stcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        *(t + j) = v0;
        /* DPCT1098: The '=' expression is used instead of the __stcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        *(t + j + stride) = v1;
        /* DPCT1098: The '=' expression is used instead of the __stcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        *(t + j + stride * 2) = v2;
        /* DPCT1098: The '=' expression is used instead of the __stcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        *(t + j + stride * 3) = v3;
    }
    /* DPCT1098: The '=' expression is used instead of the __stcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
    /* DPCT1098: The '*' expression is used instead of the __ldcs call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
#pragma unroll
    for (; j < n16; j += stride) * (t + j) = *(s + j);
#else
    for (size_t j = start; j < n16; j += stride) t[j] = s[j];
#endif
}

// one block per SM (or MAYA_GLM_FETCH_SMS), 16-byte L2-streaming loads with active-miss compaction
__dpct_inline__ void moe_fetch_kernel(MoeDev d, int k, size_t n16) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_src =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_dst = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_idx = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_nf = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sm =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) {
        s_sm = moe_stream_mask(d);
        int nf = 0;
        const int lim = k < 8 ? k : 8;
        for (int i = 0; i < lim; ++i) {
            const unsigned long long src = d.fetch_src[i];
            if (src != 0ull) {
                s_src[nf] = src;
                s_dst[nf] = d.plan_ptr[i];
                s_idx[nf] = i;
                ++nf;
            }
        }
        s_nf = nf;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int nf = s_nf;
    if (nf == 0) return;
    const unsigned int sm = s_sm;
    const size_t stride =
        (size_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2);
    const size_t start =
        item_ct1.get_group(2) * (size_t)item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    for (int idx = 0; idx < nf; ++idx) {
        const int i = s_idx[idx];
        if ((sm >> i) & 1u) {
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            moe_stream_copy(d, i, (const uint8_t *)s_src[idx],
                            (uint8_t *)s_dst[idx]);
            continue;
        }
        stream_copy_uint4((const sycl::uint4 *)s_src[idx],
                          (sycl::uint4 *)s_dst[idx], start, stride, n16);
    }
}

__dpct_inline__ void moe_fetch_win_kernel(const unsigned long long *fetch_src,
                                          const unsigned long long *plan_ptr,
                                          int n_ent, size_t n16) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_src = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    unsigned long long[128]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_dst = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[128]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_nf = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) {
        int nf = 0;
        const int lim = n_ent < 128 ? n_ent : 128;
        for (int i = 0; i < lim; ++i) {
            const unsigned long long src = fetch_src[i];
            if (src != 0ull) {
                s_src[nf] = src;
                s_dst[nf] = plan_ptr[i];
                ++nf;
            }
        }
        s_nf = nf;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const int nf = s_nf;
    if (nf == 0) return;
    const size_t stride =
        (size_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2);
    const size_t start =
        item_ct1.get_group(2) * (size_t)item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    for (int idx = 0; idx < nf; ++idx) {
        const sycl::uint4 *s = (const sycl::uint4 *)s_src[idx];
        sycl::uint4 *t = (sycl::uint4 *)s_dst[idx];
#pragma unroll
        for (size_t j = start; j < n16; j += stride) t[j] = s[j];
    }
}

// moe_wait + moe_fetch in one launch (MAYA_GLM_SKIP_EMPTY, the batched rows): block 0 waits for the host's answer to
// the route's disk misses (when it had any) and applies it as moe_wait does, then hands the misses' sources to the
// other blocks through fetch_src and a reset wait_seq (device memory: they spin on L2, not on the host over PCIe); every
// block then copies its share of each entry with a source, as moe_fetch does.  A route with neither (most of them)
// costs one near-empty launch instead of two launches and the gap between them.
__dpct_inline__ void moe_wait_fetch_kernel(MoeDev d, int n_embd, int k,
                                           size_t n16) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_need =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_src = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    if (tid == 0) {
        s_need = maya::gpuport::dev_load((const unsigned int *)d.wait_seq);
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(
            sycl::memory_order::acq_rel,
            sycl::memory_scope::device); // (0 read after block 0's reset: its
                                         // fetch_src writes are seen below)
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (s_need != 0u) {
        if (item_ct1.get_group(2) == 0) {
            const MoeResponse* r = (const MoeResponse*) d.resp;
            if (tid == 0) {
                unsigned int wait_spins = 0; // bounded like moe_wait (~60 s)
                while (maya::gpuport::sys_load(&((const MoeResponse *)r)->seq) != s_need) {
                    if (++wait_spins > maya::gpuport::wait_reads()) {
                        wait_gave_up(d.wait_diag, 5u, s_need, maya::gpuport::sys_load(&((const MoeResponse *)r)->seq));
                        break;
                    }
                }
                /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
                sycl::atomic_fence(sycl::memory_order::acq_rel,
                                   sycl::memory_scope::system);
            }
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            const unsigned int pm = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->ptr_mask);
            if (tid < 8 && (pm >> tid) & 1u) d.fetch_src[tid] = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->ptr[tid]);
            const int nu = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->n_upd);
#pragma unroll
            for (int u = tid; u < nu && u < 64;
                 u += item_ct1.get_local_range(2))
                d.tab[maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->upd_key[u])] = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->upd_val[u]);
            if (maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->cpu)) {
#pragma unroll
                for (int e = tid; e < n_embd; e += item_ct1.get_local_range(2))
                    d.cpu_part[e] = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->cpu_part[e]);
                if (tid == 0) *d.cpu_flag = 1;
            }
            /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
            sycl::atomic_fence(sycl::memory_order::acq_rel,
                               sycl::memory_scope::device);
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
            if (tid == 0) maya::gpuport::dev_store((unsigned int *)d.wait_seq, 0u);   // (the next route sets it again)
        } else if (tid == 0) {
            // the grid is one block an SM, all resident at once: block 0 runs while the others spin
            unsigned int wait_spins = 0;
            while (maya::gpuport::dev_load((const unsigned int *)d.wait_seq) == s_need) {
                if (++wait_spins > maya::gpuport::wait_reads()) {
                    wait_gave_up(d.wait_diag, 5u, s_need, 0u); break;
                }
            }
            /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
            sycl::atomic_fence(sycl::memory_order::acq_rel,
                               sycl::memory_scope::device);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    if (tid < 8) s_src[tid] = tid < k ? maya::gpuport::dev_load(&((const unsigned long long *)d.fetch_src)[tid]) : 0ull;
    auto &s_sm =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
            sycl::ext::oneapi::this_work_item::get_work_group<
                3>()); // MAYA_GLM_STREAM_FETCH's streamed entries (block 0
                       // reset wait_seq: s_need)
    if (tid == 0)
        s_sm = s_need != 0u && d.resp != nullptr && maya::gpuport::sys_load_mapped(&((const MoeResponse *)d.resp)->seq) == s_need
                   ? maya::gpuport::sys_load_mapped(&((const MoeResponse *)d.resp)->stream_mask) : 0u;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    for (int i = 0; i < k; ++i) {
        const unsigned long long src = s_src[i];
        if (src == 0ull) continue;
        if ((s_sm >> i) & 1u) {
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            moe_stream_copy(d, i, (const uint8_t *)src,
                            (uint8_t *)d.plan_ptr[i]);
            continue;
        }
        const sycl::uint4 *s = (const sycl::uint4 *)src;
        sycl::uint4 *t = (sycl::uint4 *)d.plan_ptr[i];
#pragma unroll
        for (size_t j =
                 item_ct1.get_group(2) * (size_t)item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
             j < n16; j += (size_t)item_ct1.get_group_range(2) *
                           item_ct1.get_local_range(2))
            t[j] = s[j];
    }
}

// a batched step's CPU-lane answers, one block a row (moe_cpu_wait_kernel's, n launches in one)
__dpct_inline__ void moe_cpu_wait_rows_kernel(CpuWaitRows w, int n_embd) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_need =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int r = item_ct1.get_group(2), tid = item_ct1.get_local_id(2);
    if (tid == 0) s_need = *w.seq[r];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (s_need == 0) return;
    const CpuAnswer* a = (const CpuAnswer*) w.ans[r];
    if (tid == 0) {
        unsigned int wait_spins = 0; // bounded like moe_wait (~60 s)
        while (maya::gpuport::sys_load(&a->seq) != s_need) {
            if (++wait_spins > maya::gpuport::wait_reads()) break;
        }
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float* out = w.out[r];
#pragma unroll
    for (int e = tid; e < n_embd; e += item_ct1.get_local_range(2)) out[e] +=
        maya::gpuport::sys_load_mapped(&((const CpuAnswer *)a)->part[e]);
}

constexpr int GU_ROWS = 32;   // h values (gate rows = up rows) per block: one q8_1 block of h
constexpr int GU_WARPS = 16;  // ... 2 gate + 2 up rows per warp (8 per warp measured 90 vs 65 us a layer: occupancy)

// grid (n_ff / GU_ROWS, k [+ 1]): the extra row of blocks (blockIdx.y == k) computes the SHARED expert's down rows
// into sh_out while the routed experts' blocks run - in moe_down it was a serial tail (~25 us of 72)
#if defined(MAYA_USE_HIP)
template<int TG, int NW = GU_WARPS, bool LUT = false, bool GLOBAL = false, bool SPLIT = false,
         bool DIRECT = false, bool WIDE = false, int MINWAVES = 0, bool MULTI = false>
__attribute__((amdgpu_waves_per_eu(MINWAVES > 0 ? MINWAVES : 1)))
__global__ void __launch_bounds__(NW * 32)
#else
template <int TG>
/* DPCT1110: The total declared local variable size in device function moe_gate_up_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
#endif
moe_gate_up_kernel(MoeDev d, int k, int n_embd, int n_ff, float limit,
                                                                    const block_q8_1* __restrict__ xq,
                                                                    block_q8_1* __restrict__ hq,
                                                                    const uint8_t* __restrict__ sh_down, int sh_type,
                                                                    const block_q8_1* __restrict__ sh_hq, int n_ff_sh,
                                                                    float* __restrict__ sh_out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (d.skip != nullptr && *d.skip) return;
#if !defined(MAYA_USE_HIP)
    constexpr int NW = GU_WARPS;
    const int ei = item_ct1.get_group(1), chunk = item_ct1.get_group(2),
              n_chunks = (int)item_ct1.get_group_range(2);
#else
    int ei = blockIdx.y, chunk = blockIdx.x, n_chunks = (int) gridDim.x;
    if constexpr (MULTI) {
        // moe_experts_multi: x = (expert, token) with the token fastest, y = the chunk - every token's blocks for a chunk
        // run together; token t's plan, input, h and shared expert at d's mt_ strides
        const int t = (int) blockIdx.x % d.mt_T;
        ei = (int) blockIdx.x / d.mt_T;
        chunk = blockIdx.y;
        n_chunks = (int) gridDim.y;
        d.plan_ptr += 8 * t;
        xq += (size_t) t * d.mt_xq_s;
        hq += (size_t) t * d.mt_hq_s;
        if (sh_hq != nullptr) sh_hq += (size_t) t * d.mt_sh_hq_s;
        if (sh_out != nullptr) sh_out += (size_t) t * d.mt_out_s;
    }
#endif
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
#if defined(MAYA_USE_HIP)
    if constexpr (!SPLIT)
#endif
    if (ei == k) {
        const int per = (n_embd + n_chunks - 1) / n_chunks;
        const int r1 = sycl::min(n_embd, (chunk + 1) * per);
        for (int r = chunk * per + warp; r < r1; r += NW) {
            const float v = any_row_dot(sh_type, sh_down, r, sh_hq, nullptr, n_ff_sh, lane);
            if (lane == 0) sh_out[r] = v;
        }
        return;
    }
    const unsigned long long ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    auto &sg =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GU_ROWS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &su =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GU_ROWS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[TabWords<TG>::n > 0 ? TabWords<TG>::n : 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const block_q8_1* xg = xq;
#if GLMF_SM60
    __shared__ __align__(16) uint32_t s_sg[sm60_sign_on<TG> ? sm60_sign_n<TG> * sm60_sign_w<TG> : 1];
    if constexpr (sm60_sign_on<TG>) sm60_load_signs<TG>(s_sg);
    // the layer input staged in shared memory when the launch gives it the room (moe_gate_up on cc 6.0: every block
    // reads the same 4.6 KB, the calls' activation loads then hit shared memory - IQ2_S 274 -> 256 us on a PH402 die)
    {
        extern __shared__ int s_gx[];
        uint32_t dyn;
        asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
        const int nxw = (n_embd / 32) * (int) (sizeof(block_q8_1) / 4);
        if (dyn >= (uint32_t) nxw * 4u) {
            for (int i = threadIdx.x; i < nxw; i += blockDim.x) s_gx[i] = ((const int*) xq)[i];
            xg = (const block_q8_1*) s_gx;
        }
    }
#endif
#if defined(MAYA_USE_HIP)
    __shared__ uint4 s_sign[LUT && !DIRECT ? sign_count<TG> : 1];
    if constexpr (LUT && !DIRECT) load_signs<TG>(s_sign);
    if constexpr (!GLOBAL)
#endif
    load_tab<TG>(s_tab);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const size_t rb = rbytes<TG>(n_embd);
    const uint8_t* blob = (const uint8_t*) ptr;
    // each warp: 2 gate + 2 up rows in ONE pass (one activation load per call for all four)
    constexpr int RPW = GU_ROWS / NW;
    const uint8_t* rows[2 * RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = chunk * GU_ROWS + warp * RPW + j;
        rows[j] = blob + (size_t) r * rb;
        rows[RPW + j] = blob + (size_t) n_ff * rb + (size_t) r * rb;
    }
    float s[2 * RPW];
    const uint32_t* tab = s_tab;
#if defined(MAYA_USE_HIP)
    if constexpr (GLOBAL) tab = TG == 16 ? (const uint32_t*) iq2xxs_grid :
                                TG == 18 ? (const uint32_t*) iq3xxs_grid : (const uint32_t*) iq2s_grid;
    if constexpr (LUT) {
        rows_dot_rdna<TG, 2 * RPW>(rows, xq, n_embd, lane, tab, s_sign, s, DIRECT, WIDE);
    } else
#endif
#if GLMF_SM60
    if constexpr (sm60_sign_on<TG>) rows_dot<TG, 2 * RPW, true>(rows, xg, n_embd, lane, tab, s, s_sg); else
#endif
    rows_dot<TG, 2 * RPW>(rows, xg, n_embd, lane, tab, s);
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < RPW; ++j) {
            sg[warp * RPW + j] = s[j];
            su[warp * RPW + j] = s[RPW + j];
        }
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (warp == 0) {
        const float g = sycl::fmin(sg[lane], limit);
        const float u = sycl::fmin(sycl::fmax(su[lane], -limit), limit);
        q8_1_store_warp((g / (1.0f + sycl::native::exp(-g))) * u,
                        hq + (size_t)ei * (n_ff / 32) + chunk, lane);
    }
}

constexpr int DOWN_ROWS = 4;

#if defined(MAYA_USE_HIP)
template <int TD, int NR = DOWN_ROWS, bool LUT = false, bool GLOBAL = false,
          bool DIRECT = false, bool WIDE = false, bool MULTI = false>
#else
template <int TD>
#endif
__dpct_inline__ void
moe_down_kernel(MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                const block_q8_1 *__restrict__ hq,
                const float *__restrict__ sh_out, float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (d.skip != nullptr && *d.skip) return;
#if !defined(MAYA_USE_HIP)
    constexpr int NR = DOWN_ROWS;
    const int rb0 = item_ct1.get_group(2);
#else
    int rb0 = blockIdx.x;
    if constexpr (MULTI) {
        // moe_experts_multi: x = (row block, token) with the token fastest; token t's plan, h, shared expert output,
        // output and CPU part at d's mt_ strides
        const int t = (int) blockIdx.x % d.mt_T;
        rb0 = (int) blockIdx.x / d.mt_T;
        d.plan_ptr += 8 * t;
        d.plan_w += 8 * t;
        hq += (size_t) t * d.mt_hq_s;
        if (sh_out != nullptr) sh_out += (size_t) t * d.mt_out_s;
        out += (size_t) t * d.mt_out_s;
        d.cpu_flag += t;
        d.cpu_part += (size_t) t * d.mt_cpu_s;
    }
#endif
    // NR output rows per block; warp w computes those rows for expert w (one activation load per call
    // for all of them), the combine runs in plan order like the reference's axpy chain
    auto &s_ptr = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_part =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8][NR]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[TabWords<TD>::n > 0 ? TabWords<TD>::n : 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
#if GLMF_SM60
    __shared__ __align__(16) uint32_t s_sg[sm60_sign_on<TD> ? sm60_sign_n<TD> * sm60_sign_w<TD> : 1];
    if constexpr (sm60_sign_on<TD>) sm60_load_signs<TD>(s_sg);
#endif
#if defined(MAYA_USE_HIP)
    __shared__ uint4 s_sign[LUT && !DIRECT ? sign_count<TD> : 1];
    if constexpr (LUT && !DIRECT) load_signs<TD>(s_sign);
    if constexpr (!GLOBAL)
#endif
    load_tab<TD>(s_tab);
    if (item_ct1.get_local_id(2) < 8) {
        s_ptr[item_ct1.get_local_id(2)] =
            (int)item_ct1.get_local_id(2) < k
                ? d.plan_ptr[item_ct1.get_local_id(2)]
                : 0ull;
        s_w[item_ct1.get_local_id(2)] = (int)item_ct1.get_local_id(2) < k
                                            ? d.plan_w[item_ct1.get_local_id(2)]
                                            : 0.0f;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    const int r0 = rb0 * NR;
    const size_t drb = rbytes<TD>(n_ff);
    {
        float s[NR];
        if (warp < k && s_ptr[warp] != 0ull) {
            const uint8_t* rows[NR];
#pragma unroll
            for (int j = 0; j < NR; ++j) rows[j] = (const uint8_t*) s_ptr[warp] + down_off + (size_t) (r0 + j) * drb;
            const uint32_t* tab = s_tab;
#if defined(MAYA_USE_HIP)
            if constexpr (GLOBAL) tab = TD == 16 ? (const uint32_t*) iq2xxs_grid :
                                        TD == 18 ? (const uint32_t*) iq3xxs_grid : (const uint32_t*) iq2s_grid;
            if constexpr (LUT) {
                rows_dot_rdna<TD, NR>(rows, hq + (size_t) warp * (n_ff / 32), n_ff, lane, tab, s_sign, s, DIRECT, WIDE);
            } else
#endif
#if GLMF_SM60
            if constexpr (sm60_sign_on<TD>) rows_dot<TD, NR, true>(rows, hq + (size_t) warp * (n_ff / 32), n_ff, lane, tab, s, s_sg); else
#endif
            rows_dot<TD, NR>(rows, hq + (size_t)warp * (n_ff / 32), n_ff, lane,
                             tab, s);
        } else {
#pragma unroll
            for (int j = 0; j < NR; ++j) s[j] = 0.0f;
        }
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < NR; ++j) s_part[warp][j] = s[j];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) < NR) {
        const int j = item_ct1.get_local_id(2), r = r0 + j;
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < k; ++i) m += s_w[i] * s_part[i][j];
        if (*d.cpu_flag) m += d.cpu_part[r];
        out[r] = m + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

#if defined(MAYA_USE_HIP)
// ---------------------------------------------------------------- a verify window's SHARED experts, unpacked once
// moe_experts_multi with MoeDev::mt_dedup: an expert that several tokens of the window routed has each 32-value
// sub-block of its rows unpacked ONCE and dotted with every such token's activation (the unpack - grid and sign
// lookups, the scale - is most of an i-quant dot on RDNA3; v_dot4 is one instruction).  Each token's sums are its own
// kernel's, bit for bit: the unpacked bytes are the same integers, a token's integer dot, its float product and its
// accumulation over the sub-blocks (lane by lane, then the wave's reduction) keep moe_gate_up_kernel's /
// moe_down_kernel's order, and the combine runs in the token's plan order.  IQ2_XXS / IQ3_XXS / IQ2_S only (dw<T> and
// dw_rdna<T> give the same integers for them on HIP: hip_fast_signs == direct_signs).
constexpr int WD_MU = 4;   // the tokens one unpack serves (a window of up to WD_MU tokens)
struct DecH {
    int g[8];
    int l0, l1;
    float d;
};
template<int T>
__device__ __forceinline__ void dec_hip(const uint8_t* row, int kbx, int iqs, const uint32_t* tab, DecH& o) {
    if constexpr (T == 16) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2*) tab)[aux8[k0 / 2]];
            const uint4 signs = direct_signs(aux32 >> (7 * k0 / 2), true);
            o.g[k0] = (int) ((grid_pos.x ^ signs.x) + signs.y);
            o.g[k0 + 1] = (int) ((grid_pos.y ^ signs.z) + signs.w);
        }
        o.l0 = aux32 >> 27 | 1;
        o.l1 = 0;
        o.d = __half2float(bq2->d);
    } else if constexpr (T == 18) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
            const uint4 signs = direct_signs(aux32 >> (7 * l0 / 2), true);
            o.g[l0] = (int) ((grid_pos.x ^ signs.x) + signs.y);
            o.g[l0 + 1] = (int) ((grid_pos.y ^ signs.z) + signs.w);
        }
        o.l0 = aux32 >> 28;
        o.l1 = 0;
        o.d = __half2float(bq3->d);
    } else {   // 22: IQ2_S
        const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = ((const uint2*) tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
            const uint4 signs = direct_signs(signs_packed_8[l0 / 2], false);
            o.g[l0] = (int) ((grid_pos.x ^ signs.x) + signs.y);
            o.g[l0 + 1] = (int) ((grid_pos.y ^ signs.z) + signs.w);
        }
        o.l0 = bq2->scales[iqs / 2] & 0x0F;
        o.l1 = bq2->scales[iqs / 2] >> 4;
        o.d = __half2float(bq2->d);
    }
}
template<int T>
__device__ __forceinline__ float dot_hip(const DecH& o, const XV& x) {
    if constexpr (T == 22) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) sumi0 = __dp4a(o.g[i], x.u[i], sumi0);
#pragma unroll
        for (int i = 4; i < 8; ++i) sumi1 = __dp4a(o.g[i], x.u[i], sumi1);
        const int sumi = (sumi0 * o.l0 + sumi1 * o.l1 + (sumi0 + sumi1) / 2) / 4;
        return o.d * x.d * sumi;
    } else {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sumi = __dp4a(o.g[i], x.u[i], sumi);
        if constexpr (T == 18) sumi = (o.l0 * sumi + sumi / 2) / 2;
        else sumi = sumi * o.l0 / 8;
        return o.d * x.d * sumi;
    }
}
// NR weight rows x nu activations (xs[u], u < nu <= WD_MU): rows_dot's / rows_dot_rdna's loop with every sub-block
// unpacked once; s[r][u] = token u's rows_dot sum for row r
template<int T, int NR, int NU>
__device__ __forceinline__ void rows_dot_users_n(const uint8_t* const* rows, const block_q8_1* const* xs, int n_in,
                                                 int lane, const uint32_t* tab, float (&s)[NR][WD_MU]) {
    float acc[NR][NU];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int u = 0; u < NU; ++u) acc[r][u] = 0.0f;
    for (int k = lane; k < n_in / 32; k += 32) {
        DecH dr[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) dec_hip<T>(rows[r], k / 8, 2 * (k % 8), tab, dr[r]);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const XV xv = load_xv(xs[u] + k);
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][u] += dot_hip<T>(dr[r], xv);
        }
    }
#pragma unroll
    for (int u = 0; u < NU; ++u)
#pragma unroll
        for (int r = 0; r < NR; ++r) s[r][u] = warp_sum(acc[r][u]);
}
// (a copy of the loop per user count: an expert one token routed - most of them - runs rows_dot's own shape)
template<int T, int NR>
__device__ __forceinline__ void rows_dot_users(const uint8_t* const* rows, const block_q8_1* const* xs, int nu, int n_in,
                                               int lane, const uint32_t* tab, float (&s)[NR][WD_MU]) {
    if (nu == 1) rows_dot_users_n<T, NR, 1>(rows, xs, n_in, lane, tab, s);
    else if (nu == 2) rows_dot_users_n<T, NR, 2>(rows, xs, n_in, lane, tab, s);
    else if (nu == 3) rows_dot_users_n<T, NR, 3>(rows, xs, n_in, lane, tab, s);
    else rows_dot_users_n<T, NR, 4>(rows, xs, n_in, lane, tab, s);
}
template<int T> constexpr bool win_dedup_type = T == 16 || T == 18 || T == 22;
template<int T> __device__ __forceinline__ const uint32_t* global_tab() {
    return T == 16 ? (const uint32_t*) iq2xxs_grid : T == 18 ? (const uint32_t*) iq3xxs_grid : (const uint32_t*) iq2s_grid;
}

// gate/up: moe_experts_multi's grid (x = (expert slot, token) with the token fastest, y = the chunk of GU_ROWS rows).
// The block of the FIRST token that routed an expert computes the chunk for every token of the window that routed
// it (each into its own h, at its own slot); the later tokens' blocks for that expert return.  A token's plan must
// not name an expert twice (a route's top-k never does).
template<int TG>
__global__ void __launch_bounds__(GU_WARPS * 32)
moe_gate_up_win_kernel(MoeDev d, int k, int n_embd, int n_ff, float limit, const block_q8_1* __restrict__ xq,
                       block_q8_1* __restrict__ hq, const uint8_t* __restrict__ sh_down, int sh_type,
                       const block_q8_1* __restrict__ sh_hq, int n_ff_sh, float* __restrict__ sh_out) {
    if (d.skip != nullptr && *d.skip) return;
    constexpr int NW = GU_WARPS;
    const int T = d.mt_T;
    const int t = (int) blockIdx.x % T, ei = (int) blockIdx.x / T, chunk = blockIdx.y, n_chunks = (int) gridDim.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (ei == k) {   // the shared expert's down rows, per token (moe_gate_up_kernel's)
        if (sh_hq != nullptr) sh_hq += (size_t) t * d.mt_sh_hq_s;
        if (sh_out != nullptr) sh_out += (size_t) t * d.mt_out_s;
        const int per = (n_embd + n_chunks - 1) / n_chunks;
        const int r1 = min(n_embd, (chunk + 1) * per);
        for (int r = chunk * per + warp; r < r1; r += NW) {
            const float v = any_row_dot(sh_type, sh_down, r, sh_hq, nullptr, n_ff_sh, lane);
            if (lane == 0) sh_out[r] = v;
        }
        return;
    }
    const unsigned long long ptr = d.plan_ptr[8 * t + ei];
    if (ptr == 0ull) return;
    __shared__ int s_nu, s_ut[WD_MU], s_ui[WD_MU];
    __shared__ float sg[WD_MU][GU_ROWS], su[WD_MU][GU_ROWS];
    __shared__ uint32_t s_tab[TabWords<TG>::n > 0 ? TabWords<TG>::n : 1];
    if (threadIdx.x == 0) {
        const int kr = min(k, (int) gridDim.x / T);   // the plans' width (k is one more without a shared expert)
        int nu = 1;
        bool first = true;
        s_ut[0] = t;
        s_ui[0] = ei;
        for (int t2 = 0; t2 < T; ++t2) {
            if (t2 == t) continue;
            for (int i2 = 0; i2 < kr; ++i2) {
                if (d.plan_ptr[8 * t2 + i2] != ptr) continue;
                if (t2 < t) first = false;
                else if (nu < WD_MU) {
                    s_ut[nu] = t2;
                    s_ui[nu] = i2;
                    ++nu;
                }
                break;
            }
        }
        s_nu = first ? nu : 0;
    }
    load_tab<TG>(s_tab);
    __syncthreads();
    const int nu = s_nu;
    if (nu == 0) return;
    const size_t rb = rbytes<TG>(n_embd);
    const uint8_t* blob = (const uint8_t*) ptr;
    constexpr int RPW = GU_ROWS / NW;
    const uint8_t* rows[2 * RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = chunk * GU_ROWS + warp * RPW + j;
        rows[j] = blob + (size_t) r * rb;
        rows[RPW + j] = blob + (size_t) n_ff * rb + (size_t) r * rb;
    }
    const block_q8_1* xs[WD_MU];
#pragma unroll
    for (int u = 0; u < WD_MU; ++u) xs[u] = xq + (size_t) s_ut[u < nu ? u : 0] * d.mt_xq_s;
    float s[2 * RPW][WD_MU];
    rows_dot_users<TG, 2 * RPW>(rows, xs, nu, n_embd, lane, s_tab, s);
    if (lane == 0) {
#pragma unroll
        for (int u = 0; u < WD_MU; ++u) {
            if (u >= nu) break;
#pragma unroll
            for (int j = 0; j < RPW; ++j) {
                sg[u][warp * RPW + j] = s[j][u];
                su[u][warp * RPW + j] = s[RPW + j][u];
            }
        }
    }
    __syncthreads();
    if (warp < nu) {   // wave u: token s_ut[u]'s h block for this chunk (moe_gate_up_kernel's wave 0)
        const float g = fminf(sg[warp][lane], limit);
        const float u = fminf(fmaxf(su[warp][lane], -limit), limit);
        q8_1_store_warp((g / (1.0f + expf(-g))) * u,
                        hq + (size_t) s_ut[warp] * d.mt_hq_s + (size_t) s_ui[warp] * (n_ff / 32) + chunk, lane);
    }
}

// down: one block per NR output rows for the WHOLE window, a wave per (token, plan slot) - blockDim = T * k waves.
// The wave of the first token that routed an expert computes its rows for every token that routed it; then each
// token's combine in its plan order (moe_down_kernel's).
template<int TD, int NR, bool GLOBAL>
__global__ void __launch_bounds__(1024)
moe_down_win_kernel(MoeDev d, int k, int n_embd, int n_ff, size_t down_off, const block_q8_1* __restrict__ hq,
                    const float* __restrict__ sh_out, float* __restrict__ out) {
    if (d.skip != nullptr && *d.skip) return;
    const int T = d.mt_T, nw = T * k;
    __shared__ unsigned long long s_ptr[32];
    __shared__ float s_w[32];
    __shared__ float s_part[32][NR];
    __shared__ int s_nu[32], s_us[32][WD_MU];
    __shared__ uint32_t s_tab[TabWords<TD>::n > 0 ? TabWords<TD>::n : 1];
    if constexpr (!GLOBAL) load_tab<TD>(s_tab);
    if ((int) threadIdx.x < nw) {
        const int t = (int) threadIdx.x / k, i = (int) threadIdx.x % k;
        s_ptr[threadIdx.x] = d.plan_ptr[8 * t + i];
        s_w[threadIdx.x] = d.plan_w[8 * t + i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wt = warp / k;
    const unsigned long long ptr = s_ptr[warp];
    if (lane == 0) {
        int nu = 0;
        if (ptr != 0ull) {
            bool first = true;
            nu = 1;
            s_us[warp][0] = warp;
            for (int w2 = 0; w2 < nw; ++w2) {
                const int t2 = w2 / k;
                if (t2 == wt || s_ptr[w2] != ptr) continue;
                if (t2 < wt) first = false;
                else if (nu < WD_MU && (nu == 1 || s_us[warp][nu - 1] / k != t2)) s_us[warp][nu++] = w2;
            }
            if (!first) nu = 0;
        } else {
#pragma unroll
            for (int j = 0; j < NR; ++j) s_part[warp][j] = 0.0f;
        }
        s_nu[warp] = nu;
    }
    __syncthreads();
    const int nu = s_nu[warp];
    const int r0 = (int) blockIdx.x * NR;
    if (nu > 0) {
        const size_t drb = rbytes<TD>(n_ff);
        const uint8_t* rows[NR];
#pragma unroll
        for (int j = 0; j < NR; ++j) rows[j] = (const uint8_t*) ptr + down_off + (size_t) (r0 + j) * drb;
        const block_q8_1* xs[WD_MU];
#pragma unroll
        for (int u = 0; u < WD_MU; ++u) {
            const int w2 = s_us[warp][u < nu ? u : 0];
            xs[u] = hq + (size_t) (w2 / k) * d.mt_hq_s + (size_t) (w2 % k) * (n_ff / 32);
        }
        const uint32_t* tab = s_tab;
        if constexpr (GLOBAL) tab = global_tab<TD>();
        float s[NR][WD_MU];
        rows_dot_users<TD, NR>(rows, xs, nu, n_ff, lane, tab, s);
        if (lane == 0) {
#pragma unroll
            for (int u = 0; u < WD_MU; ++u) {
                if (u >= nu) break;
#pragma unroll
                for (int j = 0; j < NR; ++j) s_part[s_us[warp][u]][j] = s[j][u];
            }
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < NR * T) {
        const int t = (int) threadIdx.x / NR, j = (int) threadIdx.x % NR, r = r0 + j;
        float m = 0.0f;
        for (int i = 0; i < k; ++i) m += s_w[t * k + i] * s_part[t * k + i][j];
        if (d.cpu_flag[t]) m += d.cpu_part[(size_t) t * d.mt_cpu_s + r];
        out[(size_t) t * d.mt_out_s + r] = m + (sh_out != nullptr ? sh_out[(size_t) t * d.mt_out_s + r] : 0.0f);
    }
}
#endif

// ---------------------------------------------------------------- the prompt path's lightly routed experts
// An expert with a few rows (tokens) of a prompt chunk: its weights read ONCE, each 32-value sub-block decoded once
// and dotted with up to LR_MT tokens at a time (MMQ computes tiles of 64-128 tokens - mostly empty at ~10 rows an
// expert, as at a 300-token prompt).  The sub-block decode is the decode path's dw<T>, split from its dot.
constexpr int LR_MT = 4;
#ifndef GLMF_LR_MT2
#define GLMF_LR_MT2 8
#endif
constexpr int LR_MT2 = GLMF_LR_MT2;   // tokens a pass of the light kernels (rows_multi2)
template <int T>
/* DPCT1110: The total declared local variable size in device function dwm exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void dwm(const uint8_t *row, int kbx, int iqs, const XV *x,
                         int nt, const uint32_t *tab, float *acc) {
    int g[8];
    if constexpr (T == 19) {
        const block_iq1_s* bq1 = (const block_iq1_s*) row + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq1->qh[iqs];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            g[l0] = (grid >> 0) & 0x0F0F0F0F;
            g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        const float d1q =
            sycl::vec<sycl::half, 1>(bq1->d)
                .convert<float, sycl::rounding_mode::automatic>()[0] *
            (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) {
            if (t >= nt) break;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sumi = dpct::dp4a(g[i], x[t].u[i], sumi);
            acc[t] += d1q * (x[t].d * sumi + x[t].s * delta);
        }
    } else if constexpr (T == 18) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
        const sycl::int2 q3_packed =
            sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const sycl::int2 grid_pos =
                sycl::int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x08040201, 0, std::not_equal_to<>());
            const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x80402010, 0, std::not_equal_to<>());
            g[l0] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.x() ^ signs0, signs0, std::minus<>());
            g[l0 + 1] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.y() ^ signs1, signs1, std::minus<>());
        }
        const int ls = aux32 >> 28;
        const float d =
            sycl::vec<sycl::half, 1>(bq3->d)
                .convert<float, sycl::rounding_mode::automatic>()[0];
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) {
            if (t >= nt) break;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sumi = dpct::dp4a(g[i], x[t].u[i], sumi);
            sumi = (ls * sumi + sumi / 2) / 2;
            acc[t] += d * x[t].d * sumi;
        }
    } else {   // 16: IQ2_XXS
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const sycl::uint2 grid_pos =
                ((const sycl::uint2 *)tab)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x08040201, 0, std::not_equal_to<>());
            const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x80402010, 0, std::not_equal_to<>());
            g[k0] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.x() ^ signs0, signs0, std::minus<>());
            g[k0 + 1] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.y() ^ signs1, signs1, std::minus<>());
        }
        const int ls = aux32 >> 27 | 1;
        const float d =
            sycl::vec<sycl::half, 1>(bq2->d)
                .convert<float, sycl::rounding_mode::automatic>()[0];
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) {
            if (t >= nt) break;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sumi = dpct::dp4a(g[i], x[t].u[i], sumi);
            sumi = sumi * ls / 8;
            acc[t] += d * x[t].d * sumi;
        }
    }
}

// one 32-value sub-block decoded (dwm's first half), then dotted with any number of activations
struct Dec {
    int g[8];
    float a, b;   // IQ1_S: d1q, delta; IQ3_XXS / IQ2_XXS: d, -
    int ls;
};
template <int T>
/* DPCT1110: The total declared local variable size in device function dec_sub exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void dec_sub(const uint8_t *row, int kbx, int iqs,
                             const uint32_t *tab, Dec &o) {
    if constexpr (T == 19) {
        const block_iq1_s* bq1 = (const block_iq1_s*) row + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq1->qh[iqs];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = tab[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            o.g[l0] = (grid >> 0) & 0x0F0F0F0F;
            o.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        o.a = sycl::vec<sycl::half, 1>(bq1->d)
                  .convert<float, sycl::rounding_mode::automatic>()[0] *
              (((qh >> 11) & 0x0E) + 1);
        o.b = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    } else if constexpr (T == 18) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
        const sycl::int2 q3_packed =
            sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const sycl::int2 grid_pos =
                sycl::int2(tab[q3[l0 + 0]], tab[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x08040201, 0, std::not_equal_to<>());
            const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x80402010, 0, std::not_equal_to<>());
            o.g[l0] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.x() ^ signs0, signs0, std::minus<>());
            o.g[l0 + 1] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.y() ^ signs1, signs1, std::minus<>());
        }
        o.ls = aux32 >> 28;
        o.a = sycl::vec<sycl::half, 1>(bq3->d)
                  .convert<float, sycl::rounding_mode::automatic>()[0];
    } else {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) row + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t* aux8 = (const uint8_t*) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const sycl::uint2 grid_pos =
                ((const sycl::uint2 *)tab)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x08040201, 0, std::not_equal_to<>());
            const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
                signs & 0x80402010, 0, std::not_equal_to<>());
            o.g[k0] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.x() ^ signs0, signs0, std::minus<>());
            o.g[k0 + 1] = (int)dpct::vectorized_binary<sycl::uchar4>(
                grid_pos.y() ^ signs1, signs1, std::minus<>());
        }
        o.ls = aux32 >> 27 | 1;
        o.a = sycl::vec<sycl::half, 1>(bq2->d)
                  .convert<float, sycl::rounding_mode::automatic>()[0];
    }
}
template <int T> __dpct_inline__ float dec_dot(const Dec &o, const XV &x) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sumi = dpct::dp4a(o.g[i], x.u[i], sumi);
    if constexpr (T == 19) return o.a * (x.d * sumi + x.s * o.b);
    else if constexpr (T == 18) return o.a * x.d * ((o.ls * sumi + sumi / 2) / 2);
    else return o.a * x.d * (sumi * o.ls / 8);
}

// NR weight rows x MT tokens a pass: each k step decodes the NR rows' sub-blocks once, then every token's activation
// is loaded once and dotted with all NR (dwm decoded per row and per token group)
template <int T, int NR, int MT, typename XF>
/* DPCT1110: The total declared local variable size in device function rows_multi2 exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void rows_multi2(const uint8_t *const *rows, int n_in, int ntok,
                                 int lane, const uint32_t *tab, XF x_of,
                                 float (&out)[NR][MT], int t0) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    const int nt = sycl::min(MT, ntok - t0);
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) out[r][t] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, ki = k % Fm::ipb, iqs = Fm::step * ki;
        Dec dr[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) dec_sub<T>(rows[r], kbx, iqs, tab, dr[r]);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= nt) break;
            const XV xv = load_xv(x_of(t0 + t) + kbx * (Fm::qk / 32) + ki);
#pragma unroll
            for (int r = 0; r < NR; ++r) out[r][t] += dec_dot<T>(dr[r], xv);
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) out[r][t] = warp_sum(out[r][t]);
}

// NR weight rows (pointers) x the rows' tokens, LR_MT tokens a pass; x(t) = the q8_1 activation of token t
template <int T, int NR, typename XF>
/* DPCT1110: The total declared local variable size in device function rows_multi exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void rows_multi(const uint8_t *const *rows, int n_in, int ntok,
                                int lane, const uint32_t *tab, XF x_of,
                                float (&out)[NR][LR_MT], int t0) {
    using Fm = F<T>;
    const int nb = n_in / Fm::qk;
    const int nt = sycl::min(LR_MT, ntok - t0);
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) out[r][t] = 0.0f;
    for (int k = lane; k < nb * Fm::ipb; k += 32) {
        const int kbx = k / Fm::ipb, ki = k % Fm::ipb, iqs = Fm::step * ki;
        XV xv[LR_MT];
#pragma unroll
        for (int t = 0; t < LR_MT; ++t)
            if (t < nt) xv[t] = load_xv(x_of(t0 + t) + kbx * (Fm::qk / 32) + ki);
#pragma unroll
        for (int r = 0; r < NR; ++r) dwm<T>(rows[r], kbx, iqs, xv, nt, tab, out[r]);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < LR_MT; ++t) out[r][t] = warp_sum(out[r][t]);
}

// light[i] = {slot, r0, nr}: grid (n_ff / 32, n); 16 warps x (1 gate + 1 up row)... as the decode kernel: 2 + 2
template <int TG>
/* DPCT1110: The total declared local variable size in device function rows_gate_up_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void rows_gate_up_kernel(
    const uint8_t *__restrict__ base, size_t stride,
    const int *__restrict__ light, const int *__restrict__ row_tok,
    const block_q8_1 *__restrict__ xq, int n_embd, int n_ff,
    float *__restrict__ out, int ld) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(1), chunk = item_ct1.get_group(2),
              lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    auto &s_tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[TabWords<TG>::n > 0 ? TabWords<TG>::n : 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    load_tab<TG>(s_tab);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int slot = light[3 * i], R0 = light[3 * i + 1], NR = light[3 * i + 2];
    const uint8_t* blob = base + (size_t) slot * stride;
    const size_t rb = rbytes<TG>(n_embd);
    constexpr int RPW = GU_ROWS / GU_WARPS;
    const uint8_t* rows[2 * RPW];
    int col[2 * RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = chunk * GU_ROWS + warp * RPW + j;
        rows[j] = blob + (size_t) r * rb;
        rows[RPW + j] = blob + (size_t) (n_ff + r) * rb;
        col[j] = r;
        col[RPW + j] = n_ff + r;
    }
    const int nblk = n_embd / 32;
    const auto x_of = [&](int t) { return xq + (size_t) row_tok[R0 + t] * nblk; };
    for (int t0 = 0; t0 < NR; t0 += LR_MT2) {
        float s[2 * RPW][LR_MT2];
        rows_multi2<TG, 2 * RPW, LR_MT2>(rows, n_embd, NR, lane, s_tab, x_of, s, t0);
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < 2 * RPW; ++j)
#pragma unroll
                for (int t = 0; t < LR_MT2; ++t)
                    if (t0 + t < NR) out[(size_t) (R0 + t0 + t) * ld + col[j]] = s[j][t];
    }
}

// h = swiglu(gate, up) of the light rows [rlo, rhi) (GU at out rows, ld floats apart) -> q8_1 rows (n_ff / 32 each)
__dpct_inline__ void rows_swiglu_q8_kernel(const float *__restrict__ gu, int ld,
                                           int rlo, int rhi, int n_ff,
                                           float limit,
                                           block_q8_1 *__restrict__ hq) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t w =
        ((int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
         item_ct1.get_local_id(2)) >>
        5;
    const int lane = item_ct1.get_local_id(2) & 31, per = n_ff / 32;
    const int64_t r = rlo + w / per, b = w % per;
    if (r >= rhi) return;
    const float* row = gu + (size_t) r * ld;
    const float gv = sycl::fmin(row[b * 32 + lane], limit);
    const float uv =
        sycl::fmin(sycl::fmax(row[n_ff + b * 32 + lane], -limit), limit);
    q8_1_store_warp((gv / (1.0f + sycl::native::exp(-gv))) * uv,
                    hq + (size_t)(r - rlo) * per + b, lane);
}

// the down rows: grid (n_embd / 32, n); 16 warps x 2 rows; out row r (ld floats) cols [0, n_embd)
template <int TD>
/* DPCT1110: The total declared local variable size in device function rows_down_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void rows_down_kernel(
    const uint8_t *__restrict__ base, size_t stride, size_t down_off,
    const int *__restrict__ light, const block_q8_1 *__restrict__ hq, int rlo,
    int n_ff, int n_embd, float *__restrict__ out, int ld) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(1), chunk = item_ct1.get_group(2),
              lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    auto &s_tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[TabWords<TD>::n > 0 ? TabWords<TD>::n : 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    load_tab<TD>(s_tab);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int slot = light[3 * i], R0 = light[3 * i + 1], NR = light[3 * i + 2];
    const uint8_t* blob = base + (size_t) slot * stride + down_off;
    const size_t rb = rbytes<TD>(n_ff);
    constexpr int RPW = 2;
    const uint8_t* rows[RPW];
    int col[RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        col[j] = chunk * (GU_WARPS * RPW) + warp * RPW + j;
        rows[j] = blob + (size_t) col[j] * rb;
    }
    const int per = n_ff / 32;
    const auto x_of = [&](int t) { return hq + (size_t) (R0 + t - rlo) * per; };
    for (int t0 = 0; t0 < NR; t0 += LR_MT2) {
        float s[RPW][LR_MT2];
        rows_multi2<TD, RPW, LR_MT2>(rows, n_ff, NR, lane, s_tab, x_of, s, t0);
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < RPW; ++j)
#pragma unroll
                for (int t = 0; t < LR_MT2; ++t)
                    if (t0 + t < NR) out[(size_t) (R0 + t0 + t) * ld + col[j]] = s[j][t];
    }
}

// x rows (ld floats apart) -> q8_1 rows (n / 32 blocks each): a warp a block
__dpct_inline__ void rows_q8_kernel(const float *__restrict__ x, int ld,
                                    int rows, int n,
                                    block_q8_1 *__restrict__ q) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t w =
        ((int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
         item_ct1.get_local_id(2)) >>
        5;
    const int lane = item_ct1.get_local_id(2) & 31, per = n / 32;
    if (w >= (int64_t) rows * per) return;
    const int64_t r = w / per, b = w % per;
    q8_1_store_warp(x[(size_t) r * ld + b * 32 + lane], q + (size_t) r * per + b, lane);
}

// ---------------------------------------------------------------- the NextN block's glue
// A chained draft's embedding row: row *tok of token_embd kept on the device, the token the previous draft step's argmax
// left there.  Dequantized as ggml's to_float does it, so the floats are the host's bit for bit: Q6_K d * scale * q (the
// two products in that order, dequantize_row_q6_K), Q8_0 q * d.  One thread a value.
__dpct_inline__ void embed_tok_kernel(const void *__restrict__ table, int type,
                                      int n_rows, const int *__restrict__ tok,
                                      int n_embd, float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int e = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (e >= n_embd) return;
    const int t = *tok;
    if (t < 0 || t >= n_rows) {   // (never: a draft is a row of the head)
        out[e] = 0.0f;
        return;
    }
    if (type == 8) {
        const block_q8_0* b = (const block_q8_0*) table + (size_t) t * (n_embd / QK8_0) + e / QK8_0;
        out[e] = (float)b->qs[e % QK8_0] *
                 sycl::vec<sycl::half, 1>(b->d)
                     .convert<float, sycl::rounding_mode::automatic>()[0];
        return;
    }
    // Q6_K: 256 values a block in two halves of 128, each four runs of 32 (ggml-quants.c's loop order)
    const block_q6_K* b = (const block_q6_K*) table + (size_t) t * (n_embd / QK_K) + e / QK_K;
    const int j = e % QK_K, h = j / 128, r = j % 128, quarter = r / 32, l = r % 32, is = l / 16;
    const uint8_t* ql = b->ql + 64 * h;
    const uint8_t* qh = b->qh + 32 * h;
    const int8_t* sc = b->scales + 8 * h;
    const int lo = quarter & 1 ? ql[l + 32] : ql[l];
    const int q = (quarter < 2 ? (lo & 0xF) : (lo >> 4)) | (((qh[l] >> (2 * quarter)) & 3) << 4);
    out[e] = sycl::vec<sycl::half, 1>(b->d)
                 .convert<float, sycl::rounding_mode::automatic>()[0] *
             (float)sc[is + 2 * quarter] * (float)(int8_t)(q - 32);
}

// cat = [rms(emb) * enorm, rms(h) * hnorm] as q8_1 (eh_proj's input); NV 4: n_embd <= 4096 (glm5-next), NV 8: up to
// kMaxEmbd (glm-dsa); one block of 1024, the same sums for n <= 4096 either way
template <int NV>
__dpct_inline__ void
mtp_in_kernel(const float *__restrict__ emb, const float *__restrict__ h,
              const float *__restrict__ enorm, const float *__restrict__ hnorm,
              float eps, int n, block_q8_1 *__restrict__ catq) {
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = sycl::ext::oneapi::this_work_item::get_nd_item<3>()
                        .get_local_id(2),
              lane = tid & 31;
    float a[NV], b[NV];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        a[i] = e < n ? emb[e] : 0.0f;
        b[i] = e < n ? h[e] : 0.0f;
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sred);
    sb = block_sum(sb, sred);
    const float ia = sycl::rsqrt(sa / (float)n + eps),
                ib = sycl::rsqrt(sb / (float)n + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        if (e >= n) break;
        q8_1_store_warp(a[i] * ia * enorm[e], catq + e / 32, lane);
        q8_1_store_warp(b[i] * ib * hnorm[e], catq + (n + e) / 32, lane);
    }
}
// h += add (when given), then x = rms(h) * w and its q8_1; n_embd <= 1024 NV, one block of 1024
template <int NV>
__dpct_inline__ void
rms_q8_kernel(float *__restrict__ h, const float *__restrict__ add,
              const float *__restrict__ w, float eps, int n,
              float *__restrict__ x, block_q8_1 *__restrict__ xq) {
    auto &sred =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = sycl::ext::oneapi::this_work_item::get_nd_item<3>()
                        .get_local_id(2),
              lane = tid & 31;
    float v[NV];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        float t = e < n ? h[e] : 0.0f;
        if (add != nullptr && e < n) {
            t += add[e];
            h[e] = t;
        }
        v[i] = t;
        ss += t * t;
    }
    ss = block_sum(ss, sred);
    const float inv = sycl::rsqrt(ss / (float)n + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int e = tid + 1024 * i;
        if (e >= n) break;
        const float xv = v[i] * inv * w[e];
        x[e] = xv;
        q8_1_store_warp(xv, xq + e / 32, lane);
    }
}

// argmax_kernel's calls that found no finite value (argmax_nonfinite reads it; one word a device)
inline dpct::global_memory<unsigned int, 0>& g_argmax_nonfinite = *new dpct::global_memory<unsigned int, 0>(0);

// one block: float4 loads, four in flight per thread (the vocabulary is ~0.6 MB; scalar loads ran at ~10 GB/s)
/* DPCT1110: The total declared local variable size in device function argmax_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void argmax_kernel(const float *__restrict__ x, int n,
                                   int *__restrict__ out,
                                   const int *__restrict__ map, int map_from,
                                   unsigned int &g_argmax_nonfinite) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float best = -INFINITY;
    int bi = 0x7fffffff;
    const auto take = [&](float v, int i) {
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = i;
        }
    };
    const int B = (int)item_ct1.get_local_range(2);
    int tail = 0;
    if ((((uintptr_t) x) & 15u) == 0) {
        const sycl::float4 *x4 = (const sycl::float4 *)x;
        const int n4 = n >> 2;
        int i = item_ct1.get_local_id(2);
        for (; i + 3 * B < n4; i += 4 * B) {
            sycl::float4 a[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) a[u] = x4[i + u * B];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int b = 4 * (i + u * B);
                take(a[u].x(), b);
                take(a[u].y(), b + 1);
                take(a[u].z(), b + 2);
                take(a[u].w(), b + 3);
            }
        }
        for (; i < n4; i += B) {
            const sycl::float4 a = x4[i];
            take(a.x(), 4 * i);
            take(a.y(), 4 * i + 1);
            take(a.z(), 4 * i + 2);
            take(a.w(), 4 * i + 3);
        }
        tail = 4 * n4;
    }
#pragma unroll
    for (int i = tail + item_ct1.get_local_id(2); i < n; i += B) take(x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        const float ov = dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            best, o);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        const int oi = dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), bi,
            o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    const int lane = item_ct1.get_local_id(2) & 31,
              w = item_ct1.get_local_id(2) >> 5;
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int i = 1; i < (int)(item_ct1.get_local_range(2) >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        if (bi >= n) {   // nothing finite (#860): a valid id instead of 0x7fffffff, and map[] is not read past its end
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                &g_argmax_nonfinite, 1u);
            *out = 0;
        } else {
            *out = map != nullptr && bi >= map_from ? map[bi - map_from] : bi;
        }
    }
}

int mv_type_ok(int t) {
    switch (t) {
        case kTypeF32: case kTypeBF16: case 12: case 13: case 14: case 8: case 16: case 18: case 19: case 23: case 10: case 11:
        case 17: case 22: case 21: case 29: return 1;
        case exl3::kTypeEXL3: return 1;   // forwarded to the EXL3 kernels (mv below)
        default: return ext_mv_type_ok(t);   // glm-dsa B10.7
    }
}

// a failed launch is STICKY: the forward that issued it reports an error (launch_errors) instead of computing on
std::atomic<int> g_launch_errors{0};
void launch_check(const char* what) {
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        std::fprintf(stderr, "glm_fast %s: %s\n", what,
                     maya::gpuport::error_name(e));
        /* DPCT1001: The statement could not be removed. */
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
// a shape a kernel cannot take (B2.2): refused before the launch and counted like a failed launch, so the forward
// that asked for it fails instead of computing on stale buffers
void shape_refused(const char* what, int n) {
    std::fprintf(stderr, "glm_fast %s: shape %d unsupported (refused)\n", what, n);
    g_launch_errors.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

// Maya's list (v1.1.55): what the Flash setup and the DFlash2 drafter accept.  mv() itself serves the glm-dsa extra
// types too (mv_type_ok's default), which only glm-dsa binds (mv_supported_ext).
bool mv_supported(int type) { return mv_type_ok(type) != 0 && ext_mv_type_ok(type) == 0; }
bool mv_supported_ext(int type) { return mv_type_ok(type) != 0; }   // glm-dsa B10.7: + Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/F16
bool mv_dsa(const MvJob *jobs, int n, dpct::queue_ptr s, int cfg) {
    return ext_mv_dsa(jobs, n, s, cfg);
} // glm-dsa L1-4

bool moe_supported(int type) {   // moe_gate_up's and moe_down's instantiations
    return type == 8 || type == 10 || type == 11 || type == 12 || type == 13 || type == 14 || type == 16 || type == 17 ||
           type == 18 || type == 19 || type == 21 || type == 22 || type == 23 || type == 29;
}

int launch_errors() { return g_launch_errors.load(std::memory_order_relaxed) + exl3::launch_errors(); }

size_t row_bytes(int type, int64_t n_in) {
    switch (type) {
        case kTypeF32: return (size_t) n_in * 4;
        case kTypeBF16: return (size_t) n_in * 2;
        case 12: return (size_t) (n_in / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n_in / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n_in / 256) * sizeof(block_q6_K);
        case 8: return (size_t) (n_in / 32) * sizeof(block_q8_0);
        case 16: return (size_t) (n_in / 256) * sizeof(block_iq2_xxs);
        case 18: return (size_t) (n_in / 256) * sizeof(block_iq3_xxs);
        case 19: return (size_t) (n_in / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n_in / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n_in / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n_in / 256) * sizeof(block_q3_K);
        case 17: return (size_t) (n_in / 256) * sizeof(block_iq2_xs);
        case 22: return (size_t) (n_in / 256) * sizeof(block_iq2_s);
        case 21: return (size_t) (n_in / 256) * sizeof(block_iq3_s);
        case 29: return (size_t) (n_in / 256) * sizeof(block_iq1_m);
        default: return ext_row_bytes(type, n_in);   // glm-dsa B10.7
    }
}

#if defined(MAYA_USE_HIP)
namespace {
// The RDNA3 GEMV's shape: R rows per wave, U super-blocks in flight, WPB waves per block, the Q6_K activations in LDS
// or not.  The bench sets it (hip_expert_bench::mv_config); r == 0 is the original kernels, r < 0 the default: one row
// per wave, two super-blocks in flight, 8 waves - the one shape never slower than the originals at any decode shape
// on a Radeon 8065S (glm_mv_bench --sweep: -4..-17% per batch, the head even).  More rows per wave (the activation
// shared) or U = 4 ran slower: the extra VGPRs cost occupancy, and the latency is hidden by waves, not by registers.
// LDS (lds < 0: auto) only where it measured a win: one row (mv) with K <= 4096 - the small batches (the DSA
// projections 52.5 -> 46.1 us, the router + shared expert 82.2 -> 77.7); K = 12288 / 16384 ran slower with it (the
// 24-48 KB of LDS per block cost occupancy).
std::atomic<int> g_mv_r{-1}, g_mv_u{2}, g_mv_wpb{8}, g_mv_lds{-1};
// the most activations the RDNA kernels take at once (mv_rdna_launch<1..8>); more go to the other kernels
constexpr int kMaxRdnaNt = 8;
// The device the launch runs on: by default the RDNA 3.5 APUs (gfx115x - measured on a Radeon 8065S), whose LPDDR5X
// latency the in-flight loads hide; MAYA_GLM_MV_RDNA=1 on any gfx11 (an RX 7900's GDDR6: not measured yet),
// MAYA_GLM_MV_RDNA=0 keeps mv_kernel_t and the generic kernel (A/B)
// Which dense GEMV kernels a device's decode runs, once per device: the engine's own record that MAYA_GLM_MV_RDNA reached
// the dispatch - or did not
void note_mv(int device, bool on) {
    static std::atomic<unsigned> seen{0};
    if (device < 0 || device >= 32) return;
    const unsigned bit = 1u << device;
    if (seen.fetch_or(bit) & bit) return;
    std::fprintf(stderr, "glm mv: CUDA%d dense GEMVs on the %s\n", device, on ? "RDNA3 kernel" : "original kernels");
}
bool mv_rdna_device() {
    static const int mode = [] {   // -1: default (gfx115x + gfx120x), 0: off, 1: every gfx11/gfx12
        const char* v = std::getenv("MAYA_GLM_MV_RDNA");
        return v == nullptr ? -1 : v[0] == '0' ? 0 : 1;
    }();
    if (mode == 0 || g_mv_r.load(std::memory_order_relaxed) == 0) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool on = false;
    if (cached_device != device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
        on = std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
             std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
        cached_device = device;
        note_mv(device, on);
    }
    return on;
}
template<int NT, int R, int U>
void mv_rdna_launch_w(const MvBatch& b, int blocks, int wpb, int lds, cudaStream_t s) {
    if (lds > 0) {
        if (wpb == 4) mv_rdna_kernel<R, NT, U, 4, true><<<blocks, 128, lds, s>>>(b);
        else mv_rdna_kernel<R, NT, U, 8, true><<<blocks, 256, lds, s>>>(b);
    } else {
        if (wpb == 4) mv_rdna_kernel<R, NT, U, 4, false><<<blocks, 128, 0, s>>>(b);
        else mv_rdna_kernel<R, NT, U, 8, false><<<blocks, 256, 0, s>>>(b);
    }
}
template<int NT>
void mv_rdna_launch(const MvBatch& b, int blocks, int r, int u, int wpb, int lds, cudaStream_t s) {
    if constexpr (NT == 1) {
        switch (r * 10 + u) {
            case 11: mv_rdna_launch_w<NT, 1, 1>(b, blocks, wpb, lds, s); break;
            case 12: mv_rdna_launch_w<NT, 1, 2>(b, blocks, wpb, lds, s); break;
            case 14: mv_rdna_launch_w<NT, 1, 4>(b, blocks, wpb, lds, s); break;
            case 21: mv_rdna_launch_w<NT, 2, 1>(b, blocks, wpb, lds, s); break;
            case 22: mv_rdna_launch_w<NT, 2, 2>(b, blocks, wpb, lds, s); break;
            case 24: mv_rdna_launch_w<NT, 2, 4>(b, blocks, wpb, lds, s); break;
            case 41: mv_rdna_launch_w<NT, 4, 1>(b, blocks, wpb, lds, s); break;
            case 42: mv_rdna_launch_w<NT, 4, 2>(b, blocks, wpb, lds, s); break;
            default: mv_rdna_launch_w<NT, 4, 4>(b, blocks, wpb, lds, s); break;
        }
    } else {
        switch (r * 10 + u) {
            case 11: mv_rdna_launch_w<NT, 1, 1>(b, blocks, wpb, lds, s); break;
            case 12: mv_rdna_launch_w<NT, 1, 2>(b, blocks, wpb, lds, s); break;
            case 21: mv_rdna_launch_w<NT, 2, 1>(b, blocks, wpb, lds, s); break;
            default: mv_rdna_launch_w<NT, 1, 4>(b, blocks, wpb, lds, s); break;
        }
    }
}
// The batch's Q6_K and BF16 jobs in one launch (BF16 first); marks them done.  False: not this device, or more than
// kMaxRdnaNt activations (its kernels take 8 at most - the rest go to the other kernels).
bool mv_rdna(const MvJob* jobs, int n, int nt, bool* done, cudaStream_t s) {
    if (nt > kMaxRdnaNt || !mv_rdna_device()) return false;
    int r = g_mv_r.load(std::memory_order_relaxed), u = g_mv_u.load(std::memory_order_relaxed);
    const int wpb = g_mv_wpb.load(std::memory_order_relaxed) == 4 ? 4 : 8;
    if (r < 0) { r = 1; u = 2; }
    if (nt > 1 && r > 2) r = 2;
    MvBatch b{};
    int acc = 0, m = 0, max_in = 0;
    for (const int T : {kTypeBF16, 14})
        for (int i = 0; i < n; ++i)
            if (jobs[i].type == T) {
                b.j[m] = jobs[i];
                acc += (jobs[i].n_out + (T == 14 ? wpb * r : wpb) - 1) / (T == 14 ? wpb * r : wpb);
                b.blk_end[m++] = acc;
                done[i] = true;
                if (T == 14) max_in = std::max(max_in, jobs[i].n_in);
            }
    if (m == 0) return true;
    b.n = m;
    const int lds_mode = g_mv_lds.load(std::memory_order_relaxed);
    const bool use_lds = lds_mode > 0 || (lds_mode < 0 && nt == 1 && max_in <= 4096);
    int lds = use_lds ? nt * (max_in / 32) * (int) sizeof(block_q8_1) : 0;
    if (lds > 48 * 1024) lds = 0;
    switch (nt) {
        case 1: mv_rdna_launch<1>(b, acc, r, u, wpb, lds, s); break;
        case 2: mv_rdna_launch<2>(b, acc, r, u, wpb, lds, s); break;
        case 3: mv_rdna_launch<3>(b, acc, r, u, wpb, lds, s); break;
        case 4: mv_rdna_launch<4>(b, acc, r, u, wpb, lds, s); break;
        case 5: mv_rdna_launch<5>(b, acc, r, u, wpb, lds, s); break;
        case 6: mv_rdna_launch<6>(b, acc, r, u, wpb, lds, s); break;
        case 7: mv_rdna_launch<7>(b, acc, r, u, wpb, lds, s); break;
        default: mv_rdna_launch<8>(b, acc, r, u, wpb, lds, s); break;
    }
    return true;
}
}  // namespace
namespace hip_expert_bench {
void mv_config(int r, int u, int wpb, int lds) {
    g_mv_r.store(r);
    g_mv_u.store(u);
    g_mv_wpb.store(wpb);
    g_mv_lds.store(lds);
}
}  // namespace hip_expert_bench
#endif

// A batch's EXL3 jobs (w: an exl3::Mat) through exl3::mv, marked done, in launches of up to exl3::kMaxMvJobs - nt > 0:
// nt activations one after another (mv_nt's layout), else each job's ncol at its strides; a job's activations (a
// verify window's tokens) stay one EXL3 job of up to exl3::kMaxMvCols, its weights decoded once for several of them
static bool exl3_jobs(const MvJob *jobs, int n, int nt, bool *done,
                      dpct::queue_ptr s) {
    exl3::MvJob xj[exl3::kMaxMvJobs];
    int nx = 0;
    for (int i = 0; i < n; ++i) {
        const MvJob& j = jobs[i];
        if (j.type != exl3::kTypeEXL3) continue;
        const int ncol = nt > 0 ? nt : j.ncol;
        const int64_t xq_cs = nt > 0 ? (int64_t) (j.n_in / 32) * (int64_t) sizeof(block_q8_1) : j.xq_cstride;
        const int64_t xf_cs = nt > 0 ? j.n_in : j.xf_cstride;
        const int64_t y_cs = nt > 0 ? j.n_out : j.y_cstride;
        for (int c = 0; c < ncol; c += exl3::kMaxMvCols) {
            exl3::MvJob& x = xj[nx++];
            x.m = (const exl3::Mat*) j.w;
            x.xf = j.xf != nullptr ? j.xf + c * xf_cs : nullptr;
            x.xq = j.xq != nullptr ? (const void*) ((const uint8_t*) j.xq + c * xq_cs) : nullptr;
            x.y = j.y + c * y_cs;
            x.bias = j.bias;
            x.alpha = j.alpha;
            x.ncol = std::min(exl3::kMaxMvCols, ncol - c);
            x.xf_cs = (size_t) xf_cs;
            x.xq_cs = (size_t) xq_cs;
            x.y_cs = (size_t) y_cs;
            if (nx == exl3::kMaxMvJobs) {
                if (!exl3::mv(xj, nx, s)) return false;
                nx = 0;
            }
        }
        done[i] = true;
    }
    return nx == 0 || exl3::mv(xj, nx, s);
}

// A job without the activations its weight type reads - F32 / BF16 the floats (xf), the quantized types the q8_1
// (xq), EXL3 either - is refused: its kernel would read from address 0 (issue #173: a BF16 DFlash2 drafter's GEMVs
// carried no xf, and its first draft faulted the device for good)
static bool mv_inputs_ok(const MvJob* jobs, int n, const char* who) {
    for (int i = 0; i < n; ++i) {
        const MvJob& j = jobs[i];
        const bool fl = j.type == kTypeF32 || j.type == kTypeBF16;
        if (j.type == exl3::kTypeEXL3 ? j.xf != nullptr || j.xq != nullptr : fl ? j.xf != nullptr : j.xq != nullptr)
            continue;
        std::fprintf(stderr, "glm_fast %s: job %d of %d (type %d, %d x %d, w %p, xq %p, xf %p) without its %s "
                             "activations\n",
                     who, i, n, j.type, j.n_in, j.n_out, j.w, (const void*) j.xq, (const void*) j.xf,
                     fl ? "float" : "q8_1");
        return false;
    }
    return true;
}

bool mv(const MvJob *jobs, int n, dpct::queue_ptr s) {
    if (n <= 0 || n > kMaxMvJobs) return false;
    for (int i = 0; i < n; ++i)
        if (jobs[i].ncol < 1 || jobs[i].ncol > kMaxMvCols) {
            std::fprintf(stderr, "glm_fast mv: %d columns (1..%d)\n", jobs[i].ncol, kMaxMvCols);
            return false;
        }
    for (int i = 0; i < n; ++i)
        if (!mv_type_ok(jobs[i].type)) {
            std::fprintf(stderr, "glm_fast mv: type %d unsupported\n", jobs[i].type);
            return false;
        }
    if (!mv_inputs_ok(jobs, n, "mv")) return false;
    if (!ext_mv_shape_ok(jobs, n, 1)) return false;   // glm-dsa B10.7: the new types take one column only
    // the jobs of the common dense types go to a kernel compiled for their type (one launch per type present), the
    // rest to the generic one; the jobs are independent, so their order does not matter
    static const bool typed = getenv("MAYA_GLM_MV_GENERIC") == nullptr;
    constexpr int kTyped[] = {14, 8, 12, 13};
    bool done[kMaxMvJobs] = {};
    ext_mv(jobs, n, done, s);   // glm-dsa B10.6/B10.7: the jobs glmd_mv_ext.cuh serves
    maya::gpuport::mv_q6(jobs, n, done, g_skip, s);   // the port's kernel for the one-column Q6_K jobs takes them
    // EXL3 weights (w: an exl3::Mat): their own kernels, F32 input when the job has it, else the q8_1 - a job of
    // several columns (a verify window's tokens) as one EXL3 job a column
    if (!exl3_jobs(jobs, n, 0, done, s)) return false;
    {
        bool all = true;
        for (int i = 0; i < n; ++i) all = all && done[i];
        if (all) return true;
    }
#if defined(MAYA_USE_HIP)
    // (one-column batches only: a verify window's several-column jobs go to the tiled kernels below)
    bool one_col = true;
    for (int i = 0; i < n; ++i) one_col = one_col && jobs[i].ncol == 1;
    if (typed && one_col) {
        mv_rdna(jobs, n, 1, done, s);
    } else if (typed && mv_rdna_device()) {
        // a verify window's several-column jobs whose columns sit one after another (mv_nt's layout): the RDNA3 kernel
        // takes them as NT activations, each column bit for bit its one-column result - the token path's on the APUs
        // (the MTP decode's window on the Strix / Gorgon Halo).  The rest go to the tiled kernels below.
        MvJob sub[kMaxMvJobs];
        int idx[kMaxMvJobs], m = 0, nc = 0;
        for (int i = 0; i < n; ++i) {
            const MvJob& J = jobs[i];
            const bool packed = J.ncol >= 2 && J.ncol <= kMaxRdnaNt && (J.type == kTypeBF16 || J.type == 14) &&
                                (J.xq == nullptr || J.xq_cstride == (int64_t) (J.n_in / 32) * (int64_t) sizeof(block_q8_1)) &&
                                (J.xf == nullptr || J.xf_cstride == J.n_in) && J.y_cstride == J.n_out;
            if (!done[i] && packed && (nc == 0 || J.ncol == nc)) {
                nc = J.ncol;
                sub[m] = J;
                sub[m].ncol = 1;
                idx[m++] = i;
            }
        }
        if (m > 0) {
            bool sub_done[kMaxMvJobs] = {};
            mv_rdna(sub, m, nc, sub_done, s);
            for (int k = 0; k < m; ++k)
                if (sub_done[k]) done[idx[k]] = true;
        }
    }
#endif
    // several columns: the tiled kernels (MAYA_GLM_MV_TILED=0: the column loops)
    static const bool tiled = [] {
        const char* v = getenv("MAYA_GLM_MV_TILED");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // five or more columns of Q4_K / Q8_0 that may differ in float rounding (a drafter's): the tensor cores.  Below five
    // the dp4a kernel is as fast or faster (Q4_K, 216 MB from DRAM, us at 2 / 4 / 8 columns - RTX 3090, 4096 in: dp4a
    // 321 / 527 / 674, mma 295 / 352 / 366; 12288 in: 335 / 524 / 1045 against 471 / 498 / 516; RTX 5060 Ti: 546 / 552 /
    // 926 against 609 / 634 / 574).  Q8_0 at 8 columns: 3090 2312 against 1133, but 5060 Ti 1625 against 1725 (dp4a at
    // the memory's speed there) - a caller that may run on either times both (GlmDflash's head)
    if (tiled && mma_arch()) {
        for (const int T : {12, 8}) {
            MvBatch b{};
            b.skip = g_skip;
            int acc = 0, m = 0, max_nc = 0;
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].approx && jobs[i].type == T && jobs[i].ncol >= 5 &&
                    jobs[i].n_in % (T == 12 ? 256 : 32) == 0) {
                    b.j[m] = jobs[i];
                    max_nc = max_nc > jobs[i].ncol ? max_nc : jobs[i].ncol;
                    acc += (jobs[i].n_out + 15) / 16;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m == 0) continue;
            b.n = m;
            if (T == 12) {
                if (max_nc <= 8) {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->parallel_for<dpct_kernel_name<class mvc_mma_q4_K_431c33,
                                                     dpct_kernel_scalar<1>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                              sycl::range(1, 1, MMA_W * 32),
                                          sycl::range(1, 1, MMA_W * 32)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                mvc_mma_q4_K<1>(b);
                            });
                } else {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->parallel_for<dpct_kernel_name<class mvc_mma_q4_K_733f81,
                                                     dpct_kernel_scalar<2>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                              sycl::range(1, 1, MMA_W * 32),
                                          sycl::range(1, 1, MMA_W * 32)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                mvc_mma_q4_K<2>(b);
                            });
                }
            } else {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mvc_mma_q8_0_76d500>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, MMA_W * 32),
                                      sycl::range(1, 1, MMA_W * 32)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mvc_mma_q8_0(b);
                        });
            }
        }
    }
    if (tiled) {
        // Q8_0 on the tensor cores only when asked (MAYA_GLM_MV_MMA=1; it is not bit for bit the single column's)
        const bool mma = mma_ok();
        // Q5_K (13) too: DecW<13> (glmd_mv_ext.cuh, included above) is dot_q5_K split in two, bit for bit, so each
        // (row, column) sum stays the column kernel's - GLM-5.3's attn_output / q_a / shared gate+up / dense gate+up
        for (const int T : {8, 12, 13, 14, (int) kTypeBF16}) {
            MvBatch b{};
            b.skip = g_skip;
            int acc = 0, m = 0, nc = 1;
            const bool use_mma = T == 8 && mma;
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T && jobs[i].ncol > 1) nc = std::max(nc, jobs[i].ncol);
            const int nc_t = nc <= 2 ? 2 : nc <= 4 ? 4 : nc <= 8 ? 8 : 16;   // mvc_launch's instantiation
#if !defined(MAYA_USE_HIP)
            bool use_bf16_w1 = false;
            if (T == kTypeBF16 && bf16_w1_on()) {
                int total_rows = 0;
                bool all_mul8 = true;
                for (int i = 0; i < n; ++i)
                    if (!done[i] && jobs[i].type == T && jobs[i].ncol > 1) {
                        total_rows += jobs[i].n_out;
                        if ((jobs[i].n_in & 7) != 0) all_mul8 = false;
                    }
                use_bf16_w1 = all_mul8 && total_rows > 0 && total_rows < bf16_w1_sms() * MV_ROWS;
            }
#else
            constexpr bool use_bf16_w1 = false;
#endif
            const int per = use_bf16_w1 ? 1 : (T == kTypeBF16 ? MV_ROWS : use_mma ? 16 : MV_ROWS * mvc_rows(T, nc_t));   // rows a block
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T && jobs[i].ncol > 1) {
                    b.j[m] = jobs[i];
                    acc += (jobs[i].n_out + per - 1) / per;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m == 0) continue;
            b.n = m;
            if (use_mma)
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mvc_mma_q8_0_e409dc>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, MMA_W * 32),
                                      sycl::range(1, 1, MMA_W * 32)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mvc_mma_q8_0(b);
                        });
            } else if (T == 8)
                mvc_launch<8>(b, acc, nc, s);
            else if (T == 12)
                mvc_launch<12>(b, acc, nc, s);
            else if (T == 13)
                mvc_launch<13>(b, acc, nc, s);
            else if (T == 14) {
                if (!maya::kernels::glm_v100::mvc_q6_k(b.j, b.n, nc, g_skip, s))
                    mvc_launch<14>(b, acc, nc, s);
            }
#if !defined(MAYA_USE_HIP)
            else if (use_bf16_w1) {
                const int nw = (nc + 1) / 2;
                /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
                {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->parallel_for<
                        dpct_kernel_name<class mvc_kernel_bf16_w1_9e23c2>>(
                        sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                              sycl::range(1, 1, nw * 32),
                                          sycl::range(1, 1, nw * 32)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                mvc_kernel_bf16_w1(b);
                            });
                }
            }
#endif
            else {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->submit([&](sycl::handler &cgh) {
                    /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range((size_t)nc * MVC_FTILE * sizeof(float)),
                        cgh);

                    cgh.parallel_for<
                        dpct_kernel_name<class mvc_kernel_bf16_9f7382>>(
                        sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                              sycl::range(1, 1, 256),
                                          sycl::range(1, 1, 256)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                mvc_kernel_bf16(
                                    b, dpct_local_acc_ct1
                                           .get_multi_ptr<
                                               sycl::access::decorated::no>()
                                           .get());
                            });
                });
            }
        }
    }
    // several columns the tiled kernels left (another type, or MAYA_GLM_MV_TILED=0): the column kernels
    for (const int T : kTyped) {
        if (!typed) break;
        MvBatch b{};
        b.skip = g_skip;
        int acc = 0, m = 0;
        for (int i = 0; i < n; ++i)
            if (!done[i] && jobs[i].ncol > 1 && jobs[i].type == T) {
                b.j[m] = jobs[i];
                acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
                b.blk_end[m++] = acc;
                done[i] = true;
            }
        if (m == 0) continue;
        b.n = m;
        switch (T) {
        case 14: {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mv_kernel_t_cols_1b7d66,
                                             dpct_kernel_scalar<14>>>(
                sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mv_kernel_t_cols<14>(b);
                    });
        } break;
        case 8: {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mv_kernel_t_cols_c20514,
                                             dpct_kernel_scalar<8>>>(
                sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mv_kernel_t_cols<8>(b);
                    });
        } break;
        case 12: {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mv_kernel_t_cols_4cb08a,
                                             dpct_kernel_scalar<12>>>(
                sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mv_kernel_t_cols<12>(b);
                    });
        } break;
        case 13: {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mv_kernel_t_cols_dde479,
                                             dpct_kernel_scalar<13>>>(
                sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mv_kernel_t_cols<13>(b);
                    });
        } break;
        }
    }
    {
        MvBatch b{};
        b.skip = g_skip;
        int acc = 0, m = 0;
        for (int i = 0; i < n; ++i)
            if (!done[i] && jobs[i].ncol > 1) {
                b.j[m] = jobs[i];
                acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
                b.blk_end[m++] = acc;
                done[i] = true;
            }
        if (m > 0) {
            b.n = m;
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_cols_a352b2>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_cols(b);
                        });
            }
        }
    }
    // one column
    if (typed) {
        for (const int T : kTyped) {
            MvBatch b{};
            b.skip = g_skip;
            int acc = 0, m = 0;
            // cc 6.0: Q6_K through mv_q6_p100_kernel - R = 2 rows a warp below 4096 rows in the launch, else 4 (a
            // launch of fewer than 1024 rows, and an activation over 48 KB, keep mv_kernel_t)
            int pr = 0;
            size_t xs_bytes = 0;
#if !defined(MAYA_USE_HIP)
            if (T == 14) {
                if (const int mode = p100_mv_mode(); mode > 0) {
                    int rows = 0, max_in = 0;
                    for (int i = 0; i < n; ++i)
                        if (!done[i] && jobs[i].type == T) {
                            rows += jobs[i].n_out;
                            max_in = std::max(max_in, jobs[i].n_in);
                        }
                    /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
                    xs_bytes = (size_t)(max_in / 32) * sizeof(block_q8_1);
                    if (rows >= 1024 && xs_bytes <= 48 * 1024) pr = mode > 1 ? mode : rows < 4096 ? 2 : 4;
                }
            }
#endif
            const int per = MV_ROWS * (pr > 0 ? pr : 1);
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T) {
                    b.j[m] = jobs[i];
                    acc += (jobs[i].n_out + per - 1) / per;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m == 0) continue;
            b.n = m;
            if (T == 14 && maya::kernels::glm_v100::mv_q6_k(b.j, b.n, g_skip, s)) continue;
#if !defined(MAYA_USE_HIP)
            if (pr > 0) {
                if (pr == 2) {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->submit([&](sycl::handler &cgh) {
                        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                            sycl::range(xs_bytes), cgh);

                        cgh.parallel_for<
                            dpct_kernel_name<class mv_q6_p100_kernel_c26dc2,
                                             dpct_kernel_scalar<2>>>(
                            sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                                  sycl::range(1, 1, 256),
                                              sycl::range(1, 1, 256)),
                            exp_props,
                            [=](sycl::nd_item<3> item_ct1)
                                [[sycl::reqd_sub_group_size(32)]] {
                                    mv_q6_p100_kernel<2>(
                                        b,
                                        dpct_local_acc_ct1
                                            .get_multi_ptr<
                                                sycl::access::decorated::no>()
                                            .get());
                                });
                    });
                } else {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->submit([&](sycl::handler &cgh) {
                        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                            sycl::range(xs_bytes), cgh);

                        cgh.parallel_for<
                            dpct_kernel_name<class mv_q6_p100_kernel_81775f,
                                             dpct_kernel_scalar<4>>>(
                            sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                                  sycl::range(1, 1, 256),
                                              sycl::range(1, 1, 256)),
                            exp_props,
                            [=](sycl::nd_item<3> item_ct1)
                                [[sycl::reqd_sub_group_size(32)]] {
                                    mv_q6_p100_kernel<4>(
                                        b,
                                        dpct_local_acc_ct1
                                            .get_multi_ptr<
                                                sycl::access::decorated::no>()
                                            .get());
                                });
                    });
                }
                continue;
            }
#endif
            switch (T) {
            case 14: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_cc0368,
                                                 dpct_kernel_scalar<14>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t<14>(b);
                        });
            } break;
            case 8: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_446258,
                                                 dpct_kernel_scalar<8>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t<8>(b);
                        });
            } break;
            case 12: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_3314af,
                                                 dpct_kernel_scalar<12>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t<12>(b);
                        });
            } break;
            case 13: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_f77069,
                                                 dpct_kernel_scalar<13>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t<13>(b);
                        });
            } break;
            }
        }
    }
#if !defined(MAYA_USE_HIP)
    if (bf16_w1_on()) {
        int total_rows = 0;
        bool all_mul8 = true;
        for (int i = 0; i < n; ++i)
            if (!done[i] && jobs[i].type == kTypeBF16 && jobs[i].ncol == 1) {
                total_rows += jobs[i].n_out;
                if ((jobs[i].n_in & 7) != 0) all_mul8 = false;
            }
        if (all_mul8 && total_rows > 0 && total_rows < bf16_w1_sms() * MV_ROWS) {
            MvBatch b{};
            b.skip = g_skip;
            int acc = 0, m = 0;
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == kTypeBF16 && jobs[i].ncol == 1) {
                    b.j[m] = jobs[i];
                    acc += jobs[i].n_out;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m > 0) {
                b.n = m;
                {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->parallel_for<
                        dpct_kernel_name<class mv_kernel_bf16_w1_aac9e9>>(
                        sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                              sycl::range(1, 1, 32),
                                          sycl::range(1, 1, 32)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                mv_kernel_bf16_w1(b);
                            });
                }
            }
        }
    }
#endif
    MvBatch b{};
    b.skip = g_skip;
    int acc = 0, m = 0;
    for (int i = 0; i < n; ++i) {
        if (done[i]) continue;
        b.j[m] = jobs[i];
        acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
        b.blk_end[m++] = acc;
    }
    if (m > 0) {
        b.n = m;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mv_kernel_e1c83f>>(
                sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mv_kernel(b);
                    });
        }
    }
    launch_check("mv");
    return true;
}

namespace {
template <int NT>
void mv_nt_launch(const MvJob *jobs, int n, bool typed, bool *done,
                  dpct::queue_ptr s) {
    maya::gpuport::mv_q6_nt(jobs, n, NT, done, s);   // the port's kernel for the multi-row Q6_K jobs takes them
    constexpr int kTyped[] = {14, 8, 12, 13};
    if (typed) {
        for (const int T : kTyped) {
            MvBatch b{};
            int acc = 0, m = 0;
            for (int i = 0; i < n; ++i)
                if (!done[i] && jobs[i].type == T) {
                    b.j[m] = jobs[i];
                    acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
                    b.blk_end[m++] = acc;
                    done[i] = true;
                }
            if (m == 0) continue;
            b.n = m;
            switch (T) {
            case 14: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_nt_64c23d,
                                                 dpct_kernel_scalar<14>,
                                                 dpct_kernel_scalar<NT>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t_nt<14, NT>(b);
                        });
            } break;
            case 8: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_nt_6fa2a7,
                                                 dpct_kernel_scalar<8>,
                                                 dpct_kernel_scalar<NT>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t_nt<8, NT>(b);
                        });
            } break;
            case 12: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_nt_53ae25,
                                                 dpct_kernel_scalar<12>,
                                                 dpct_kernel_scalar<NT>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t_nt<12, NT>(b);
                        });
            } break;
            case 13: {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                s->parallel_for<dpct_kernel_name<class mv_kernel_t_nt_d55c07,
                                                 dpct_kernel_scalar<13>,
                                                 dpct_kernel_scalar<NT>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mv_kernel_t_nt<13, NT>(b);
                        });
            } break;
            }
        }
    }
    MvBatch b{};
    int acc = 0, m = 0;
    for (int i = 0; i < n; ++i) {
        if (done[i]) continue;
        b.j[m] = jobs[i];
        acc += (jobs[i].n_out + MV_ROWS - 1) / MV_ROWS;
        b.blk_end[m++] = acc;
    }
    if (m > 0) {
        b.n = m;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mv_kernel_nt_4ffab3,
                                             dpct_kernel_scalar<NT>>>(
                sycl::nd_range<3>(sycl::range(1, 1, acc) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mv_kernel_nt<NT>(b);
                    });
        }
    }
}
}  // namespace

bool mv_nt(const MvJob *jobs, int n, int nt, dpct::queue_ptr s) {
    if (nt <= 1) return mv(jobs, n, s);
    if (n <= 0 || n > kMaxMvJobs || nt > kMaxMvNt) return false;
    for (int i = 0; i < n; ++i)
        if (!mv_type_ok(jobs[i].type) || jobs[i].ncol != 1) {
            std::fprintf(stderr, "glm_fast mv_nt: type %d / %d columns unsupported\n", jobs[i].type, jobs[i].ncol);
            return false;
        }
    if (!mv_inputs_ok(jobs, n, "mv_nt")) return false;
    if (!ext_mv_shape_ok(jobs, n, nt)) return false;   // glm-dsa B10.7: the new types take one activation only
    static const bool typed = getenv("MAYA_GLM_MV_GENERIC") == nullptr;
    bool done[kMaxMvJobs] = {};
    if (!exl3_jobs(jobs, n, nt, done, s)) return false;   // (EXL3: one EXL3 job an activation)
    if (nt > 8) {
        // more activations than the kernels take (a verify window's rows, MAYA_GLM_MULTI_MTP): the rest in groups of
        // 8 - each activation's output is mv()'s for it alone either way (the EXL3 jobs above took all nt at once)
        for (int base = 0; base < nt; base += 8) {
            const int w = std::min(8, nt - base);
            MvJob part[kMaxMvJobs];
            bool pd[kMaxMvJobs] = {};
            int m = 0;
            for (int i = 0; i < n; ++i) {
                part[i] = jobs[i];
                pd[i] = done[i];
                if (done[i]) continue;
                ++m;
                if (part[i].xq != nullptr)
                    part[i].xq = (const uint8_t*) jobs[i].xq + (size_t) base * (jobs[i].n_in / 32) * sizeof(block_q8_1);
                if (part[i].xf != nullptr) part[i].xf = jobs[i].xf + (size_t) base * jobs[i].n_in;
                part[i].y = jobs[i].y + (size_t) base * jobs[i].n_out;
            }
            if (m == 0) break;
            if (w == 1) {
                MvJob one[kMaxMvJobs];
                int k = 0;
                for (int i = 0; i < n; ++i)
                    if (!pd[i]) one[k++] = part[i];
                if (!mv(one, k, s)) return false;
                continue;
            }
#if defined(MAYA_USE_HIP)
            if (typed) mv_rdna(part, n, w, pd, s);
#endif
            switch (w) {
                case 2: mv_nt_launch<2>(part, n, typed, pd, s); break;
                case 3: mv_nt_launch<3>(part, n, typed, pd, s); break;
                case 4: mv_nt_launch<4>(part, n, typed, pd, s); break;
                case 5: mv_nt_launch<5>(part, n, typed, pd, s); break;
                case 6: mv_nt_launch<6>(part, n, typed, pd, s); break;
                case 7: mv_nt_launch<7>(part, n, typed, pd, s); break;
                default: mv_nt_launch<8>(part, n, typed, pd, s); break;
            }
        }
        launch_check("mv_nt");
        return true;
    }
#if defined(MAYA_USE_HIP)
    if (typed) mv_rdna(jobs, n, nt, done, s);   // (RDNA3: its Q6_K and BF16 kernels take NT activations already)
#endif
    switch (nt) {
        case 2: mv_nt_launch<2>(jobs, n, typed, done, s); break;
        case 3: mv_nt_launch<3>(jobs, n, typed, done, s); break;
        case 4: mv_nt_launch<4>(jobs, n, typed, done, s); break;
        case 5: mv_nt_launch<5>(jobs, n, typed, done, s); break;
        case 6: mv_nt_launch<6>(jobs, n, typed, done, s); break;
        case 7: mv_nt_launch<7>(jobs, n, typed, done, s); break;
        default: mv_nt_launch<8>(jobs, n, typed, done, s); break;
    }
    launch_check("mv_nt");
    return true;
}

void quantize_q8_1(const float *x, void *xq, int n, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class quantize_kernel_a2511e>>(
            sycl::nd_range<3>(sycl::range(1, 1, (n + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                quantize_kernel(x, (block_q8_1 *)xq, n);
            });
    }
    launch_check("quantize");
}

// hc's kernel: the grid-barrier kernel needs every block resident at once; checked once per process (and per device
// count of SMs), the single-tail kernel otherwise.  MAYA_GLM_HC1=1 forces the old one (A/B).  cap_rows: how many
// hc3_rows_kernel blocks the CURRENT device can hold resident at once - its own occupancy, not hc3_kernel's (a different
// parameter block, so its registers can differ), since hc_rows' rows must all be resident for their grid barriers;
// kept per device (a split's GPUs can differ)
constexpr int kHcDevs = 64;
static std::atomic<int> g_hc_modes[kHcDevs];   // per device: 0 = unprobed, 1..3 = hc mode
static std::atomic<int> g_hc_caps[kHcDevs];    // per device: its cap + 1 (0: not asked yet)

static int hc_cur_dev() {
    int dev = 0;
    dev = dpct::get_current_device_id();
    return dev;
}

static int hc_mode(const HcArgs &a, int *cap_rows = nullptr) try {
    const int dev = hc_cur_dev();
    int mode = (dev >= 0 && dev < kHcDevs) ? g_hc_modes[dev].load(std::memory_order_relaxed) : 1;
    if (mode == 0) {
        int sms = 0, coop = 0, per = 0, per3 = 0;
        sms = dpct::get_device(dev).get_max_compute_units();
        coop = 1;   // the port's: the attribute has no SYCL counterpart; use_root_sync is passed on as a cooperative launch
        /* DPCT1111: Please verify the input arguments of "dpct::experimental::calculate_max_active_wg_per_xecore" base on the target function "hc2_kernel". */
        dpct::experimental::calculate_max_active_wg_per_xecore(
            &per, HC_THREADS, sizeof(float) * (5 * HC2_EB + 2 * HC_MIX + 37));
        /* DPCT1111: Please verify the input arguments of "dpct::experimental::calculate_max_active_wg_per_xecore" base on the target function "hc3_kernel". */
        dpct::experimental::calculate_max_active_wg_per_xecore(
            &per3, HC_THREADS, sizeof(float) * (5 * HC2_EB + HC_MIX + 37));
        mode = (coop != 0 && getenv("MAYA_GLM_HC1") == nullptr && per * sms >= a.n_embd / HC2_EB) ? 2 : 1;
        if (mode == 2 && getenv("MAYA_GLM_HC2") == nullptr && a.n_embd == 4096 && per3 * sms >= a.n_embd / HC2_EB)
            mode = 3;
        g_hc_modes[dev].store(mode, std::memory_order_relaxed);
    }
    if (cap_rows != nullptr) {
        int c1 = dev >= 0 && dev < kHcDevs ? g_hc_caps[dev].load(std::memory_order_relaxed) : 1;   // (past 64: one a row)
        if (c1 == 0) {
            int sms = 0, per3r = 0;
            sms = dpct::get_device(dev).get_max_compute_units();
            /* DPCT1111: Please verify the input arguments of "dpct::experimental::calculate_max_active_wg_per_xecore" base on the target function "hc3_rows_kernel". */
            if (dpct::experimental::calculate_max_active_wg_per_xecore(
                    &per3r, HC_THREADS, sizeof(float) * (5 * HC2_EB + HC_MIX + 37)) !=
                0) {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                per3r = 0; // (unknown: one launch a row)
            }
            c1 = per3r * sms + 1;
            g_hc_caps[dev].store(c1, std::memory_order_relaxed);
        }
        *cap_rows = c1 - 1;
    }
    return mode;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool hc_stream_capturing(dpct::queue_ptr s) try {
    sycl::ext::oneapi::experimental::queue_state st =
        sycl::ext::oneapi::experimental::queue_state::executing;
    return DPCT_CHECK_ERROR((st = s->ext_oneapi_get_state())) == 0 &&
           st != sycl::ext::oneapi::experimental::queue_state::executing;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool hc_coop_graph_allowed() {
    static const bool allow = [] {
#if defined(MAYA_USE_HIP)
        return maya::core::glm_hc_coop_graph_allowed(true, std::getenv("MAYA_GLM_HC_COOP_GRAPH"));
#else
        return maya::core::glm_hc_coop_graph_allowed(false, std::getenv("MAYA_GLM_HC_COOP_GRAPH"));
#endif
    }();
    return allow;
}

// freeze-1447: a grid-wide spin barrier is only sound when the whole grid is coresident - a normal launch
// guarantees nothing about block scheduling order or SM availability (the residency check above runs once at
// boot and cannot see kernels co-resident at launch time; measured: 29 of 32 hc3 blocks resident, 11 SMs,
// the barrier spun forever). cudaLaunchCooperativeKernel brings up the grid only when every block is
// coresident, so the spin barrier can never wait on a block that was never scheduled; if the grid cannot be
// coresident the launch is refused and we fall back to hc_kernel below, the barrier-free reference path.
static bool coop_barrier_launch(void const *fn, dpct::dim3 grid, void **args,
                                dpct::queue_ptr s, char const *who,
                                bool is_rows = false) try {
    // HIP graph capture (and CUDA when MAYA_GLM_HC_COOP_GRAPH=0) routes through hc_kernel instead of
    // capturing a cooperative grid-barrier launch.
    if (!hc_coop_graph_allowed() && hc_stream_capturing(s)) return false;
    dpct::err0 const err = DPCT_CHECK_ERROR(dpct::kernel_launcher::launch(
        fn, grid, dpct::dim3(HC_THREADS), args, 0, s));
    if (err == 0) return true;
    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
    const int dev = hc_cur_dev();
    if (dev >= 0 && dev < kHcDevs) {
        if (is_rows) g_hc_caps[dev].store(1, std::memory_order_relaxed);
        else g_hc_modes[dev].store(1, std::memory_order_relaxed);
    }
    static std::atomic<int> said{0};
    if (!said.exchange(1))
        std::fprintf(
            stderr,
            "glm hc: %s cooperative launch refused (%s) - the spin barrier "
            "cannot run on a"
            " partly resident grid; taking the barrier-free path (said once)\n",
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            who, maya::gpuport::error_name(err));
    return false;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void hc_rows(const HcArgs *a, int n, dpct::queue_ptr s) {
    if (n <= 0) return;
    int cap = 0;
    const int mode = hc_mode(a[0], &cap);
    const bool one = false;
    static std::atomic<bool> said[2] = {false, false};   // (each way said once: which one a run takes)
    if (n > 1 && !said[one ? 1 : 0].exchange(true))
        std::fprintf(stderr, "glm rows: hc of %d rows %s (hc mode %d, %d blocks resident at most, %d needed) - said once\n",
                     n, one ? "in one launch" : "one launch a row", mode, cap, n * (a[0].n_embd / HC2_EB));
    for (int i = 0; i < n; ++i) hc(a[i], s);
}

void hc(const HcArgs &a, dpct::queue_ptr s) {
    const int mode = hc_mode(a);
    if (mode == 3 && a.n_embd == 4096) {
        HcArgs aa = a;
        void* args[] = { &aa };
        if (coop_barrier_launch(
                (void const *)dpct::wrapper_register(hc3_kernel_wrapper).get(),
                dpct::dim3(a.n_embd / HC2_EB), args, s, "hc3")) return;
    }
    if (mode == 2 && a.n_embd % HC2_EB == 0) {   // freeze-1447: hc2's barriers need the same guarantee
        HcArgs aa = a;
        void* args[] = { &aa };
        if (coop_barrier_launch(
                (void const *)dpct::wrapper_register(hc2_kernel_wrapper).get(),
                dpct::dim3(a.n_embd / HC2_EB), args, s, "hc2")) return;
    }
    if (a.n_embd > 4096) {   // hc_kernel's s_mixed[4096] (mHC only: glm-dsa has no hyper-connections)
        shape_refused("hc", a.n_embd);
        return;
    }
    const int blocks = 4 * a.n_embd / HC_CHUNK;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class hc_kernel_261641>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, HC_THREADS),
                              sycl::range(1, 1, HC_THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                hc_kernel(a);
            });
    }
    launch_check("hc");
}

void hc_post(const float *block_out, const float *R_old, const float *post,
             const float *comb, int n_embd, float *R_new, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class hc_post_kernel_331422>>(
            sycl::nd_range<3>(sycl::range(1, 1, (4 * n_embd + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                hc_post_kernel(block_out, R_old, post, comb, n_embd, R_new);
            });
    }
    launch_check("hc_post");
}

void head_prep(const float *R, const float *norm_w, float eps, int n_embd,
               float *x, void *xq, dpct::queue_ptr s) {
    if (n_embd <= 0 || n_embd > 4096 || n_embd % 32 != 0) {   // sm[4096]: the mHC head only (glm5-next)
        shape_refused("head_prep", n_embd);
        return;
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class head_prep_kernel_f76a7b>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                head_prep_kernel(R, norm_w, eps, n_embd, x, (block_q8_1 *)xq);
            });
    }
    launch_check("head_prep");
}

void embed_streams(const float *emb, float *R, int n_embd, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class embed_streams_kernel_5dfbdd>>(
            sycl::nd_range<3>(sycl::range(1, 1, (4 * n_embd + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                embed_streams_kernel(emb, R, n_embd);
            });
    }
    launch_check("embed_streams");
}

void kda_prep(const KdaPrepArgs &a, dpct::queue_ptr s) {
    if (maya::kernels::glm_v100::kda_prep(a, s)) {
        launch_check("kda_prep v100");
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_prep_kernel_2fd7cb>>(
            sycl::nd_range<3>(sycl::range(1, 11, a.n_head) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_prep_kernel(a);
            });
    } // 3 conv roles + 2 x 4 gate quarters
    launch_check("kda_prep");
}

void kda_rec(const float *q, const float *k, const float *v, const float *g1,
             const float *beta_raw, float *state, const float *g2,
             const float *norm_w, float eps, int n_head, int head_dim,
             void *out_q8_1, dpct::queue_ptr s) {
    if (head_dim != 128) {
        std::fprintf(stderr, "glm_fast kda_rec: head_dim %d (the kernel is built for 128)\n", head_dim);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_rec_kernel_67abb3>>(
            sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_rec_kernel(q, k, v, g1, beta_raw, state, g2, norm_w, eps,
                               n_head, (block_q8_1 *)out_q8_1);
            });
    }
    launch_check("kda_rec");
}

void kda_win(const KdaPrepArgs &a, const float *beta_raw, float *state,
             const float *norm_w, float eps, float *tmp, void *out_q8_1,
             size_t out_stride_bytes, int n_tok, dpct::queue_ptr s) {
    if (n_tok < 1 || n_tok > 8 || a.head_dim != 128 || a.d_conv > 5) {
        std::fprintf(stderr, "glm_fast kda_win: unsupported n_tok=%d head_dim=%d d_conv=%d\n", n_tok, a.head_dim, a.d_conv);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (tmp == nullptr) {
        std::fprintf(stderr, "glm_fast kda_win: null scratch buffer\n");
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const size_t di = (size_t) a.n_head * a.head_dim;
    KdaPrepArgs pa = a;
    pa.out[0] = tmp;
    pa.out[1] = tmp + 8 * di;
    pa.out[2] = tmp + 16 * di;
    pa.g1 = tmp + 24 * di;
    pa.g2 = tmp + 32 * di;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_prep_win_kernel_8dfdc9>>(
            sycl::nd_range<3>(sycl::range(1, 11, a.n_head) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_prep_win_kernel(pa, n_tok);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            const float *pa_out_ct0 = pa.out[0];
            const float *pa_out_ct1 = pa.out[1];
            const float *pa_out_ct2 = pa.out[2];

            cgh.parallel_for<dpct_kernel_name<class kda_rec_win_kernel_2b231b>>(
                sycl::nd_range<3>(sycl::range(1, 1, a.n_head) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        kda_rec_win_kernel(
                            pa_out_ct0, pa_out_ct1, pa_out_ct2, pa.g1, beta_raw,
                            state, pa.g2, norm_w, eps, a.n_head,
                            (uint8_t *)out_q8_1, out_stride_bytes, n_tok);
                    });
        });
    }
    launch_check("kda_win");
}

void kda_layers(const KdaPrepArgs *prep, const KdaRecArgs *rec, int n,
                float eps, dpct::queue_ptr s) {
    if (n <= 0) return;
    if (n > kKdaLayers || prep[0].head_dim != 128) {
        std::fprintf(stderr, "glm_fast kda_layers: %d layers, head_dim %d (at most %d, 128)\n", n, prep[0].head_dim,
                     kKdaLayers);
        return;
    }
    KdaPrepBatch pb;
    KdaRecBatch rb;
    for (int i = 0; i < n; ++i) {
        pb.a[i] = prep[i];
        rb.a[i] = rec[i];
    }
    rb.eps = eps;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_prep_layers_kernel_1a4702>>(
            sycl::nd_range<3>(sycl::range(n, 11, prep[0].n_head) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_prep_layers_kernel(pb);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_rec_layers_kernel_1f12b0>>(
            sycl::nd_range<3>(sycl::range(1, n, prep[0].n_head) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                kda_rec_layers_kernel(rb);
            });
    }
    launch_check("kda_layers");
}

/* DPCT1110: The total declared local variable size in device function kda_gather_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void
kda_gather_kernel(const MAYA_GRID_CONSTANT KdaGatherArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2);
    float* d = a.dst[i];
    if (d == nullptr) return;
    const size_t T = (size_t) a.tmax, t = (size_t) a.t[i], DI = (size_t) a.di, HD = (size_t) a.hd;
    // (the layout of glm_window.cu's kda_in)
    float* to[6] = {d + t * DI, d + (T + t) * DI, d + (2 * T + t) * DI, d + 3 * T * DI + t * HD,
                    d + 3 * T * DI + (T + t) * HD, d + 3 * T * DI + 2 * T * HD + t * (size_t) a.nh};
    const int w[6] = {a.di, a.di, a.di, a.hd, a.hd, a.nh};
#pragma unroll
    for (int p = 0; p < 6; ++p) {
        const float* from = a.src[p] + (size_t) i * (size_t) w[p];
#pragma unroll
        for (int e = item_ct1.get_local_id(2); e < w[p];
             e += item_ct1.get_local_range(2)) to[p][e] = from[e];
    }
}

void kda_gather(const KdaGatherArgs &a, dpct::queue_ptr s) {
    if (a.n_rows <= 0) return;
    if (a.n_rows > kMaxMvNt) {
        std::fprintf(stderr, "glm_fast kda_gather: %d rows (at most %d)\n", a.n_rows, kMaxMvNt);
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class kda_gather_kernel_c832d2>>(
            sycl::nd_range<3>(sycl::range(1, 1, a.n_rows) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                kda_gather_kernel(a);
            });
    }
    launch_check("kda_gather");
}

void dsa_prep(const DsaPrepArgs &a, dpct::queue_ptr s) {
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class dsa_prep_kernel_d53bdb>>(
            sycl::nd_range<3>(sycl::range(1, 1, 3) * sycl::range(1, 1, 512),
                              sycl::range(1, 1, 512)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                dsa_prep_kernel(a);
            });
    }
    launch_check("dsa_prep");
}

void dsa_prep_win(const DsaPrepArgs &a0, int T, size_t qrq_stride,
                  dpct::queue_ptr s) {
    if (T <= 1 || a0.idx_key > 128 || a0.kpool > 16 || a0.lat_host != nullptr) {
        for (int t = 0; t < T; ++t) {
            DsaPrepArgs d = a0;
            if (d.qr_raw) d.qr_raw += (size_t) t * d.q_lora;
            if (d.qr) d.qr += (size_t) t * d.q_lora;
            if (d.qr_q) d.qr_q = (uint8_t*) d.qr_q + (size_t) t * qrq_stride;
            if (d.kv_raw) d.kv_raw += (size_t) t * d.kv_lora;
            if (d.ik_raw) d.ik_raw += (size_t) t * d.idx_key;
            if (d.ig_raw) d.ig_raw += (size_t) t * d.idx_key;
            d.p += t;
            dsa_prep(d, s);
        }
        return;
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class dsa_prep_win_kernel_80a3fb>>(
            sycl::nd_range<3>(sycl::range(1, 1, 2 * T + 1) *
                                  sycl::range(1, 1, 512),
                              sycl::range(1, 1, 512)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                dsa_prep_win_kernel(a0, T, qrq_stride);
            });
    }
    launch_check("dsa_prep_win");
}

namespace {
// The take-two kernels' shapes, by label (glm_attn_bench prints the same labels):
//   dsa_score2  [r|s][l|x][1|2]b<2|4|8|16> the query in registers or LDS, the butterfly across the lanes or through the
//                                          shuffles, pools a warp at a time, blocks a multiprocessor (rl2b4, sx1b8, ...)
//   mla_split2  h<16|32|64>[l|x][v|e][c|o] heads a block, lanes or shuffles, 16-byte or element staging, the one-pass
//                                          merge or the original one (h64lvc, h16xeo, ...)
// The engine takes them from MAYA_GLM_DSA_SCORE2 / MAYA_GLM_MLA_ATTN2 (unset or 0: the original kernels, which stay
// the default; a value that is no label stops the process - a typo must never run the originals under a variant's
// name); the bench sets them through hip_expert_bench.  The labels are exactly the ones glm_attn_bench --sweep checks.
struct DsaScore2 {
    bool on = false, qr = false, lanes = false;
    int p = 1, bpc = 4;
};
struct MlaAttn2 {
    bool on = false, lanes = false, vec = false, comb = false;
    int hpb = 16;
};
bool parse_dsa2(const char* v, DsaScore2& t) {
    t = DsaScore2{};
    if (v == nullptr || v[0] == 0 || (v[0] == '0' && v[1] == 0) || std::string(v) == "original") return true;
    const std::string l(v);
    if (l.size() < 5 || (l[0] != 'r' && l[0] != 's') || (l[1] != 'l' && l[1] != 'x') || (l[2] != '1' && l[2] != '2') ||
        l[3] != 'b')
        return false;
    int n = 0;
    for (size_t i = 4; i < l.size(); ++i) {
        if (l[i] < '0' || l[i] > '9' || n > 1000) return false;
        n = n * 10 + (l[i] - '0');
    }
    if (n != 2 && n != 4 && n != 8 && n != 16) return false;
    t.on = true;
    t.qr = l[0] == 'r';
    t.lanes = l[1] == 'l';
    t.p = l[2] - '0';
    t.bpc = n;
    return true;
}
bool parse_mla2(const char* v, MlaAttn2& t) {
    t = MlaAttn2{};
    if (v == nullptr || v[0] == 0 || (v[0] == '0' && v[1] == 0) || std::string(v) == "original") return true;
    const std::string l(v);
    if (l.size() != 6 || l[0] != 'h') return false;
    const std::string h = l.substr(1, 2);
    if (h != "16" && h != "32" && h != "64") return false;
    if ((l[3] != 'l' && l[3] != 'x') || (l[4] != 'v' && l[4] != 'e') || (l[5] != 'c' && l[5] != 'o')) return false;
    t.on = true;
    t.hpb = std::atoi(h.c_str());
    t.lanes = l[3] == 'l';
    t.vec = l[4] == 'v';
    t.comb = l[5] == 'c';
    return true;
}
std::string dsa2_label(const DsaScore2& t) {
    return t.on ? std::string(1, t.qr ? 'r' : 's') + (t.lanes ? 'l' : 'x') + std::to_string(t.p) + "b" + std::to_string(t.bpc)
                : "original";
}
std::string mla2_label(const MlaAttn2& t) {
    return t.on ? "h" + std::to_string(t.hpb) + (t.lanes ? "l" : "x") + (t.vec ? "v" : "e") + (t.comb ? "c" : "o") : "original";
}
template<class T, bool (*Parse)(const char*, T&)>
T env_shape(const char* name) {
    T t;
    const char* v = std::getenv(name);
    if (!Parse(v, t)) {
        std::fprintf(stderr, "glm_fast: %s=%s is not a take-two label - stopping (unset or 0: the original kernels)\n", name, v);
        std::exit(2);
    }
    return t;
}
// the bench's override (written before the flag, read after it; the bench is one thread)
std::atomic<int> g_dsa2_set{0}, g_mla2_set{0};
DsaScore2 g_dsa2_bench;
MlaAttn2 g_mla2_bench;
DsaScore2 dsa2_shape() {
    static const DsaScore2 env = env_shape<DsaScore2, parse_dsa2>("MAYA_GLM_DSA_SCORE2");   // (not MAYA_GLM_DSA_SCORE: the prompt's numeric switch, glm_batch.cu)
    return g_dsa2_set.load(std::memory_order_acquire) ? g_dsa2_bench : env;
}
MlaAttn2 mla2_shape() {
    static const MlaAttn2 env = env_shape<MlaAttn2, parse_mla2>("MAYA_GLM_MLA_ATTN2");
    return g_mla2_set.load(std::memory_order_acquire) ? g_mla2_bench : env;
}
// the engine's own record of the kernels each device's attention runs, once per device (the dispatch proof)
void note_kernel(std::atomic<unsigned>& seen, int device, const char* what, const std::string& label) {
    if (device < 0 || device >= 32) return;
    const unsigned bit = 1u << device;
    if (seen.fetch_or(bit) & bit) return;
    if (label == "original") std::fprintf(stderr, "glm %s: CUDA%d on the original kernels\n", what, device);
    else std::fprintf(stderr, "glm %s: CUDA%d on the take-two kernels %s\n", what, device, label.c_str());
}
std::atomic<unsigned> g_dsa2_seen{0}, g_mla2_seen{0};
int multiprocessors(int dev) try {
    static int n[16] = {};
    if (dev < 0 || dev >= 16) return 48;
    if (n[dev] == 0) {
        int v = 0;
        if (DPCT_CHECK_ERROR(
                v = dpct::get_device(dev).get_max_compute_units()) != 0 ||
            v < 1) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            v = 48;
        }
        n[dev] = v;
    }
    return n[dev];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
template <bool QR, bool L>
void dsa_score2_launch(int p, int blocks, const float *iq, const float *pooled,
                       const float *iw, int n_pools, float *score,
                       dpct::queue_ptr s) {
    if (p == 2) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<
            class dsa_score2_kernel_470e56, dpct_kernel_scalar<QR>,
            dpct_kernel_scalar<L>, dpct_kernel_scalar<2>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                dsa_score2_kernel<QR, L, 2>(iq, pooled, iw, n_pools, score);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<
            class dsa_score2_kernel_bc5c39, dpct_kernel_scalar<QR>,
            dpct_kernel_scalar<L>, dpct_kernel_scalar<1>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                dsa_score2_kernel<QR, L, 1>(iq, pooled, iw, n_pools, score);
            });
    }
}
}  // namespace

void dsa_score(const float *iq, const float *pooled, const float *iw,
               int key_dim, int idx_heads, int n_pools, float *score,
               dpct::queue_ptr s, bool token) {
    if (n_pools <= 0) return;
    // the take-two kernel for the callers that ask (the token path, a window's tokens) and under the bench's override
    const bool path = token || g_dsa2_set.load(std::memory_order_acquire);
    DsaScore2 t = path ? dsa2_shape() : DsaScore2{};
#if defined(MAYA_USE_HIP)
    static const bool dsa2_env_set = std::getenv("MAYA_GLM_DSA_SCORE2") != nullptr ||
                                     (std::getenv("MAYA_GLM_DSA_SCORE_TC") != nullptr &&
                                      std::atoi(std::getenv("MAYA_GLM_DSA_SCORE_TC")) != 0);
    if (path && !g_dsa2_set.load(std::memory_order_acquire) && !dsa2_env_set && n_pools >= 512) {
        // RDNA3 bit-exact take-two default (sl1b2: 3.9x-4.7x faster at 28K-130K ctx, 0-ULP exact)
        t.on = true;
        t.qr = false;
        t.lanes = true;
        t.p = 1;
        t.bpc = 2;
    }
#endif
    const bool two = t.on && idx_heads == kDsaH && key_dim == kDsaK;
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (path) note_kernel(g_dsa2_seen, dev, "dsa scores", two ? dsa2_label(t) : std::string("original"));
    if (two) {
        const int blocks = std::max(1, std::min(t.bpc * multiprocessors(dev), (n_pools + 8 * t.p - 1) / (8 * t.p)));
        if (t.qr) {
            if (t.lanes) dsa_score2_launch<true, true>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
            else dsa_score2_launch<true, false>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
        } else {
            if (t.lanes) dsa_score2_launch<false, true>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
            else dsa_score2_launch<false, false>(t.p, blocks, iq, pooled, iw, n_pools, score, s);
        }
        launch_check("dsa_score2");
        return;
    }
    // MAYA_GLM_DSA_SCORE_TC=1 (A/B): this token's scores on the prompt path's FP16 tensor-core scorer (glm_batch's
    // dsa_score_tc, taken with T = 1: 64 pools a block against the whole 32 x 128 query - the pooled keys read once,
    // where dsa_score_kernel below re-stages 16 KB of query into every 8 pools' block, most of its time at a long
    // context).  The pool count the token paths pass IS the batched scorer's causal bound (kpool 1, p0 n_pools - 1);
    // its own probe falls back to its FP32 kernels on any miss, and MAYA_GLM_DSA_SCORE picks its kernel as on the
    // prompt path.  The FP16 operands round: near-tied pools may flip in the select
    static const bool score_tc = [] {
        const char* v = getenv("MAYA_GLM_DSA_SCORE_TC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (score_tc && idx_heads == 32 && key_dim == 128) {
        static int said[16] = {};
        if (dev >= 0 && dev < 16 && !said[dev]) {
            said[dev] = 1;
            std::fprintf(stderr, "glm_fast: CUDA%d the decode's indexer scores through the batched tensor-core "
                                 "scorer (MAYA_GLM_DSA_SCORE_TC)\n", dev);
        }
        maya::kernels::glmb::dsa_score(iq, pooled, iw, key_dim, idx_heads, n_pools - 1, 1, 1, n_pools, score,
                                       n_pools, s);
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

            cgh.parallel_for<dpct_kernel_name<class dsa_score_kernel_1985a8>>(
                sycl::nd_range<3>(sycl::range(1, 1, (n_pools + 7) / 8) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        dsa_score_kernel(
                            iq, pooled, iw, key_dim, idx_heads, n_pools, score,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
        });
    }
    launch_check("dsa_score");
}

void dsa_score_rows(const DsaScoreRows &a, int n, int key_dim, int idx_heads,
                    dpct::queue_ptr s) {
    int most = 0;
    for (int r = 0; r < n; ++r) most = std::max(most, a.n_pools[r]);
    if (n < 1 || most < 1) return;
    /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
    const size_t smem =
        ((size_t)idx_heads * key_dim + idx_heads) * sizeof(float);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem), cgh);

            cgh.parallel_for<
                dpct_kernel_name<class dsa_score_rows_kernel_346bc2>>(
                sycl::nd_range<3>(
                    sycl::range(1, (unsigned)n, (unsigned)((most + 7) / 8)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        dsa_score_rows_kernel(
                            a, key_dim, idx_heads,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
        });
    }
    launch_check("dsa_score_rows");
}

// the multi-block select's workspace (the passes' histogram slices, the blocks' counts, the winners and the barrier
// counter), per device - one tiny allocation at its first use, zeroed once (the phases zero their own slices; the
// kernel's two ends reset the counter)
static unsigned *sel_ws(int dev) try {
    static unsigned* ws[16] = {};
    if (ws[dev] == nullptr) {
        const size_t bytes = (size_t) (kWsCtr + 1) * sizeof(unsigned);
        if (DPCT_CHECK_ERROR(ws[dev] = (unsigned int *)sycl::malloc_device(
                                 bytes, dpct::get_in_order_queue())) == 0) {
            dpct::get_in_order_queue().memset(ws[dev], 0, bytes).wait();
        } else {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            ws[dev] = nullptr;
        }
    }
    return ws[dev];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void dsa_select(const float *score, int n_vis, int kpool, int top_pools,
                int n_sel, int pos, int *cells, dpct::queue_ptr s) {
    // MAYA_GLM_DSA_SELECT_MB=1 (A/B): the O(n_vis) passes over kSelBlocks resident blocks in one launch, where the
    // one block's single-SM, latency-bound array reads dominate (13.8% of a single-session decode at 62k pools) -
    // the cells stay the one block's bit for bit.  A small n_vis, a top above the winners' array, no workspace or a
    // grid that cannot all be resident: the one block, as before (the rows path stays one block a row: its rows run
    // side by side already)
    static const bool mb = [] {
        const char* v = getenv("MAYA_GLM_DSA_SELECT_MB");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const int top = std::min(top_pools, n_vis);
    if (mb && n_vis >= kSelMbMin && top <= kSelWin) {
        int dev = 0;
        dev = dpct::get_current_device_id();
        static int resident[16] = {};   // 0 not probed, 1 all kSelBlocks co-resident, -1 not
        if (dev >= 0 && dev < 16) {
            if (resident[dev] == 0) {
                int act = 0;
                /* DPCT1111: Please verify the input arguments of "dpct::experimental::calculate_max_active_wg_per_xecore" base on the target function "dsa_sel_mb_kernel". */
                dpct::experimental::calculate_max_active_wg_per_xecore(
                    &act, kSelThreads,
                    0);
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                resident[dev] =
                    act > 0 &&
                            (long long)act * multiprocessors(dev) >= kSelBlocks
                        ? 1
                        : -1;
            }
            unsigned* ws = sel_ws(dev);
            if (resident[dev] > 0 && ws != nullptr) {
                /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
                {
                    auto exp_props =
                        sycl::ext::oneapi::experimental::properties{
                            sycl::ext::oneapi::experimental::use_root_sync};

                    s->parallel_for<
                        dpct_kernel_name<class dsa_sel_mb_kernel_54bac7>>(
                        sycl::nd_range<3>(sycl::range(1, 1, kSelBlocks) *
                                              sycl::range(1, 1, kSelThreads),
                                          sycl::range(1, 1, kSelThreads)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            dsa_sel_mb_kernel(score, n_vis, top, top_pools,
                                              kpool, n_sel, pos, ws, cells);
                        });
                }
                launch_check("dsa_select_mb");
                return;
            }
        }
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class dsa_select_kernel_63486c>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                dsa_select_kernel(score, n_vis, kpool, top_pools, n_sel, pos,
                                  cells);
            });
    }
    launch_check("dsa_select");
}

// every pool's cells in pool order, then the tail (dsa_select's when it takes all n_vis pools - the same cells, in
// position order instead of the scores')
__dpct_inline__ void dsa_select_all_kernel(int n_vis, int kpool, int n_sel,
                                           int pos, int *__restrict__ cells) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int full = n_vis * kpool;
#pragma unroll
    for (int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         i < n_sel;
         i += item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        cells[i] = i < full || (i - full < kpool - 1 && i <= pos) ? i : -1;
}

__dpct_inline__ void dsa_select_all_win_kernel(int p0, int kpool, int tail,
                                               int64_t cells_stride,
                                               int *__restrict__ cells) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int r = item_ct1.get_group(1);
    const int p = p0 + r;
    const int full = ((p + 1) / kpool) * kpool;
    const int n_sel = full + tail;
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n_sel) cells[(size_t) r * cells_stride + i] = i < full || (i - full < kpool - 1 && i <= p) ? i : -1;
}

bool dsa_select_all_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_DSA_ALL");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

void dsa_select_rows(const DsaSelectRows &a, int n, int kpool,
                     dpct::queue_ptr s) {
    if (n < 1) return;
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class dsa_select_rows_kernel_2242b1>>(
            sycl::nd_range<3>(sycl::range(1, 1, n) * sycl::range(1, 1, 1024),
                              sycl::range(1, 1, 1024)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                dsa_select_rows_kernel(a, kpool);
            });
    }
    launch_check("dsa_select_rows");
}

#if !defined(MAYA_USE_HIP)
bool dsa_indexer(const float *iq, const float *pooled, const float *iw,
                 int key_dim, int idx_heads, int n_pools, int kpool,
                 int top_pools, int n_sel, int pos, float *score, int *cells,
                 dpct::queue_ptr s) try {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_GLM_DSA_INDEXER");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    if (!on || key_dim != dsa_idx::kKey || idx_heads != dsa_idx::kHeads) return false;
    // sm_80+ per device: an older card of a mixed rig would reach mma16816's trap (sticky) past tc_from pools
    static int cap[64];   // 0 unknown, 1 takes it, 2 keeps the pair
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return false;
    if (cap[dev] == 0) {
        int major = 0;
        major = dpct::get_device(dev).get_major_version();
        cap[dev] = major >= 8 ? 1 : 2;
        static std::atomic<bool> told{false};
        if (cap[dev] == 1 && !told.exchange(true))
            std::fprintf(stderr, "glm fast: DSA indexer in one call (MAYA_GLM_DSA_INDEXER)\n");
    }
    if (cap[dev] != 1) return false;
    struct Slot {
        int dev = -1;
        dpct::queue_ptr s = &dpct::get_in_order_queue();
        bool bad = false;
        dsa_idx::Plan plan;
    };
    static Slot tab[16];
    static std::atomic_flag lock = ATOMIC_FLAG_INIT;
    while (lock.test_and_set(std::memory_order_acquire)) {
    }
    Slot* x = nullptr;
    for (Slot& t : tab)
        if (t.dev == dev && t.s == s) { x = &t; break; }
    if (x == nullptr)
        for (Slot& t : tab)
            if (t.dev < 0) {
                x = &t;
                x->dev = dev;
                x->s = s;
                break;
            }
    bool ok = x != nullptr && !x->bad;
    if (ok && x->plan.max_pools < n_pools) {   // first use or a longer context: room for twice the pools, 262144 at least
        if (x->plan.ctl != nullptr) {
            s->wait();
            dsa_idx::release(x->plan);
        }
        ok = dsa_idx::init(x->plan, std::max(2 * n_pools, 262144)) == 0;
        if (!ok) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            dsa_idx::release(x->plan);
            x->bad = true;
        }
    }
    lock.clear(std::memory_order_release);
    if (!ok) return false;
    if (dsa_idx::indexer(x->plan, iq, pooled, iw, key_dim, idx_heads, n_pools,
                         kpool, top_pools, n_sel, pos, score, cells, s) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
; // not sticky: dsa_score + dsa_select take this call
        return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
#else
bool dsa_indexer(const float*, const float*, const float*, int, int, int, int, int, int, int, float*, int*, cudaStream_t) {
    return false;
}
#endif

void dsa_select_all(int n_vis, int kpool, int n_sel, int pos, int *cells,
                    dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class dsa_select_all_kernel_7e1e1a>>(
            sycl::nd_range<3>(sycl::range(1, 1, (n_sel + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                dsa_select_all_kernel(n_vis, kpool, n_sel, pos, cells);
            });
    }
    launch_check("dsa_select_all");
}

void dsa_select_all_win(int p0, int t_count, int kpool, int tail,
                        int64_t cells_stride, int *cells, dpct::queue_ptr s) {
    if (t_count <= 0) return;
    const int max_n_sel = ((p0 + t_count) / kpool) * kpool + tail;
    if (max_n_sel <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class dsa_select_all_win_kernel_1aae21>>(
            sycl::nd_range<3>(sycl::range(1, t_count, (max_n_sel + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                dsa_select_all_win_kernel(p0, kpool, tail, cells_stride, cells);
            });
    }
    launch_check("dsa_select_all_win");
}

// the split attention of one token: q_abs (n_head x kv_lora) over its selected cells -> ctx; false when the split
// kernels are not available on this device (mla() then runs its one-kernel form)
static bool mla_split_attend(const float *q_abs, const uint16_t *lat,
                             const int *cells, int n_sel, int n_head,
                             int qk_nope, int kv_lora, float *ctx,
                             dpct::queue_ptr s, bool lat_q8,
                             bool token = false);

#if defined(MAYA_USE_HIP)
namespace {
__global__ void lanes_kind_kernel(int* out) { *out = kLaneSum ? 1 : 0; }
__global__ void warp_reduce_check_kernel(const float* __restrict__ in, float* sum_shfl, float* sum_lanes, float* max_shfl,
                                         float* max_lanes, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? in[i] : 0.0f;
    const float a = warp_sum_shfl(v), b = warp_sum_lanes(v), c = warp_max_shfl(v), d = warp_max_lanes(v);
    if (i < n) {
        sum_shfl[i] = a;
        sum_lanes[i] = b;
        max_shfl[i] = c;
        max_lanes[i] = d;
    }
}
}  // namespace
namespace hip_expert_bench {
bool dsa_score_config(const char* label) {
    if (label == nullptr) {
        g_dsa2_set.store(0, std::memory_order_release);
        return true;
    }
    DsaScore2 t;
    if (!parse_dsa2(label, t)) return false;
    g_dsa2_bench = t;
    g_dsa2_set.store(1, std::memory_order_release);
    return true;
}
bool mla_attn_config(const char* label) {
    if (label == nullptr) {
        g_mla2_set.store(0, std::memory_order_release);
        return true;
    }
    MlaAttn2 t;
    if (!parse_mla2(label, t)) return false;
    g_mla2_bench = t;
    g_mla2_set.store(1, std::memory_order_release);
    return true;
}
int lanes_kind(cudaStream_t s) {
    int* d = nullptr;
    int h = -1;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return -1;
    lanes_kind_kernel<<<1, 1, 0, s>>>(d);
    if (cudaMemcpyAsync(&h, d, sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) h = -1;
    cudaFree(d);
    return h;
}
void warp_reduce_check(const float* in, float* sum_shfl, float* sum_lanes, float* max_shfl, float* max_lanes, int n_warps,
                       cudaStream_t s) {
    const int n = n_warps * 32;
    warp_reduce_check_kernel<<<(n + 255) / 256, 256, 0, s>>>(in, sum_shfl, sum_lanes, max_shfl, max_lanes, n);
    launch_check("warp_reduce_check");
}
}  // namespace hip_expert_bench
#endif

template <int NC>
static void launch_headwise_gemv_cols_nc(int blocks, const uint16_t *W,
                                         const float *in, int64_t in_s, int R,
                                         int K, float *out, int64_t out_s,
                                         block_q8_1 *q8, int64_t q8_s,
                                         dpct::queue_ptr s) {
    if (K == 128)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class headwise_gemv_cols_kernel_a9f390,
                             dpct_kernel_scalar<NC>, dpct_kernel_scalar<true>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                headwise_gemv_cols_kernel<NC, true>(W, in, in_s, R, K, out,
                                                    out_s, q8, q8_s);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class headwise_gemv_cols_kernel_feba2f,
                                         dpct_kernel_scalar<NC>,
                                         dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                headwise_gemv_cols_kernel<NC, false>(W, in, in_s, R, K, out,
                                                     out_s, q8, q8_s);
            });
    }
}

static void launch_headwise_gemv_cols(int blocks, const uint16_t *W,
                                      const float *in, int64_t in_s, int R,
                                      int K, int ncol, float *out,
                                      int64_t out_s, block_q8_1 *q8,
                                      int64_t q8_s, dpct::queue_ptr s) {
    for (int base = 0; base < ncol; base += kMaxMvCols) {
        const int nc = std::min(kMaxMvCols, ncol - base);
        const float* in_c = in + (size_t) base * in_s;
        float* out_c = out != nullptr ? out + (size_t) base * out_s : nullptr;
        block_q8_1* q8_c = q8 != nullptr ? q8 + (size_t) base * q8_s : nullptr;
        switch (nc) {
            case 1: launch_headwise_gemv_cols_nc<1>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 2: launch_headwise_gemv_cols_nc<2>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 3: launch_headwise_gemv_cols_nc<3>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 4: launch_headwise_gemv_cols_nc<4>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 5: launch_headwise_gemv_cols_nc<5>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 6: launch_headwise_gemv_cols_nc<6>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 7: launch_headwise_gemv_cols_nc<7>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 8: launch_headwise_gemv_cols_nc<8>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 9: launch_headwise_gemv_cols_nc<9>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 10: launch_headwise_gemv_cols_nc<10>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 11: launch_headwise_gemv_cols_nc<11>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 12: launch_headwise_gemv_cols_nc<12>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 13: launch_headwise_gemv_cols_nc<13>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 14: launch_headwise_gemv_cols_nc<14>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            case 15: launch_headwise_gemv_cols_nc<15>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
            default: launch_headwise_gemv_cols_nc<16>(blocks, W, in_c, in_s, R, K, out_c, out_s, q8_c, q8_s, s); break;
        }
    }
}

void mla_q_abs(const float *q, int64_t q_stride, const uint16_t *wk_b,
               int n_head, int qk_nope, int kv_lora, int ncol, float *q_abs,
               int64_t qa_stride, dpct::queue_ptr s) {
    launch_headwise_gemv_cols(n_head * kv_lora / 32, wk_b, q, q_stride, kv_lora, qk_nope, ncol, q_abs, qa_stride,
                              nullptr, 0, s);
    launch_check("mla_q_abs");
}

bool mla_attend(const float *q_abs, const uint16_t *lat, const int *cells,
                int n_sel, int n_head, int qk_nope, int kv_lora, float *ctx,
                dpct::queue_ptr s, bool lat_q8) {
    if (kv_lora % 32 != 0 || getenv("MAYA_GLM_MLA1") != nullptr) return false;
    return mla_split_attend(q_abs, lat, cells, n_sel, n_head, qk_nope, kv_lora, ctx, s, lat_q8);
}

void mla_out(const float *ctx, int64_t ctx_stride, const uint16_t *wv_b,
             int n_head, int kv_lora, int v_head, int ncol, void *out_q8_1,
             int64_t out_stride_bytes, dpct::queue_ptr s) {
    launch_headwise_gemv_cols(n_head * v_head / 32, wv_b, ctx, ctx_stride, v_head, kv_lora, ncol, nullptr, 0,
                              (block_q8_1*) out_q8_1, out_stride_bytes / (int64_t) sizeof(block_q8_1), s);
    launch_check("mla_out");
}

// the split attention's partials buffer of this device, at least `chunks` (chunk, n_head) slots; nullptr: not allocated
static float *mla_part(int dev, int n_head, int kv_lora, int chunks,
                       int *cap) try {
    static float* part[16] = {};
    static int part_chunks[16] = {};
    if (part_chunks[dev] < chunks) {
        if (part[dev]) sycl::free((void *) part[dev], dpct::get_in_order_queue());
        const int want = std::max(chunks, 80);
        if (DPCT_CHECK_ERROR(part[dev] = sycl::malloc_device<float>(
                                 (size_t)want * n_head * (kv_lora + 2),
                                 dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            part[dev] = nullptr;
            part_chunks[dev] = 0;
        } else {
            part_chunks[dev] = want;
        }
    }
    *cap = part_chunks[dev];
    return part[dev];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// whether this device takes the tensor-core attention (NVIDIA sm_80+); MAYA_GLM_MLA_MMA=0: the F32 chunks (A/B)
static bool mla_mma_on(int dev) try {
    static int on_[16] = {};
    if (on_[dev] == 0) {
        int major = 0;
        major = dpct::get_device(dev).get_major_version();
        const char* v = getenv("MAYA_GLM_MLA_MMA");
        bool on = major >= 8 && (v == nullptr || std::atoi(v) != 0) && getenv("MAYA_GLM_MLA_ATTN1") == nullptr;
#if defined(MAYA_USE_HIP)
        on = false;
#endif
        /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
        if (on && 0 != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            on = false;
        }
        on_[dev] = on ? 1 : 2;
    }
    return on_[dev] == 1;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool mla_attend_batch(const float *q_abs, int64_t q_stride, const uint16_t *lat,
                      const int *cells, int64_t c_stride, const int *n_sel,
                      int T, int n_head, int qk_nope, int kv_lora, float *ctx,
                      int64_t ctx_stride, dpct::queue_ptr s, bool lat_q8) {
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev >= 16 || kv_lora != MLA_KV || T < 1 || getenv("MAYA_GLM_MLA1") != nullptr)
        return false;
    int cap = 0;
    float* part = mla_part(dev, n_head, kv_lora, MLA_NC, &cap);
    if (part == nullptr) return false;
    if (!mla_mma_on(dev)) {
        // Volta: the v70 rows kernel over the shared cache (as mla_split_attend's second tier) - the window's tokens
        // are rows of one conversation, so lat is the same and each token its own cells.  A single token stays
        // mla_decode_v70's SM-count-tuned splits (mla()'s per-token path below this); MAYA_GLM_MLA_ATTN1: that too.
        // false: the caller's per-token fallback (the window's contract)
        if (T < 2 || getenv("MAYA_GLM_MLA_ATTN1") != nullptr || !maya::kernels::glmb::mla_rows_v70_ok(kv_lora))
            return false;
        std::vector<const uint16_t*> lats((size_t) T, lat);
        std::vector<const int*> cls((size_t) T);
        for (int t = 0; t < T; ++t) cls[(size_t) t] = cells + (int64_t) t * c_stride;
        // the buffer's cap slots are this many tokens' 16 slots each (never resized: mla_part's own minimum is 80)
        return maya::kernels::glmb::mla_attend_rows_v70(q_abs, q_stride, lats.data(), cls.data(), n_sel, T, n_head,
                                                        qk_nope, kv_lora, ctx, ctx_stride, part, cap / MLA_NC, s,
                                                        lat_q8);
    }
    // tokens a launch: their partials in the buffer at once
    const int G = std::max(1, std::min({T, cap / MLA_NC, kMlaTokMax}));
    for (int t0 = 0; t0 < T; t0 += G) {
        const int nt = std::min(G, T - t0);
        MlaToks tk{};
        for (int i = 0; i < nt; ++i) tk.n_sel[i] = n_sel[t0 + i];
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(MLA_MMA_SMEM), cgh);

                auto q_abs_t0_q_stride_ct0 = q_abs + t0 * q_stride;
                auto cells_t0_c_stride_ct3 = cells + t0 * c_stride;

                cgh.parallel_for<
                    dpct_kernel_name<class mla_split_mma_kernel_cc345b>>(
                    sycl::nd_range<3>(
                        sycl::range(nt, (n_head + 15) / 16, MLA_NC) *
                            sycl::range(1, 1, 128),
                        sycl::range(1, 1, 128)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_split_mma_kernel(
                            q_abs_t0_q_stride_ct0, q_stride, lat,
                            cells_t0_c_stride_ct3, c_stride, tk, n_head,
                            qk_nope, part, lat_q8,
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
                auto ctx_t0_ctx_stride_ct4 = ctx + t0 * ctx_stride;

                cgh.parallel_for<
                    dpct_kernel_name<class mla_combine_wide_kernel_3c4511>>(
                    sycl::nd_range<3>(
                        sycl::range(nt, (kv_lora + 127) / 128, n_head) *
                            sycl::range(1, 1, 128),
                        sycl::range(1, 1, 128)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mla_combine_wide_kernel(part, tk, n_head, kv_lora,
                                                    ctx_t0_ctx_stride_ct4,
                                                    ctx_stride);
                        });
            });
        }
    }
    launch_check("mla_attend_batch");
    return true;
}

size_t mla_rows_part_floats(int n_head, int kv_lora) { return (size_t) MLA_NC * n_head * (kv_lora + 2); }

bool mla_rows_ok(int kv_lora) {
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev >= 16 || kv_lora != MLA_KV || getenv("MAYA_GLM_MLA1") != nullptr || getenv("MAYA_GLM_MLA_ATTN1") != nullptr)
        return false;
    // the tensor-core attention: sm_80's mma kernel, or Volta's v70 rows kernel (the second tier below)
    return mla_mma_on(dev) || maya::kernels::glmb::mla_rows_v70_ok(kv_lora);
}

bool mla_attend_rows(const float *q_abs, int64_t q_stride,
                     const uint16_t *const *lat, const int *const *cells,
                     const int *n_sel, int T, int n_head, int qk_nope,
                     int kv_lora, float *ctx, int64_t ctx_stride, float *part,
                     int part_tokens, dpct::queue_ptr s, bool lat_q8) {
    if (T < 1 || part == nullptr || part_tokens < 1 || !mla_rows_ok(kv_lora)) return false;
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (!mla_mma_on(dev))   // Volta: the v70 rows kernel (as mla_split_attend's second tier)
        return maya::kernels::glmb::mla_attend_rows_v70(q_abs, q_stride, lat, cells, n_sel, T, n_head, qk_nope,
                                                        kv_lora, ctx, ctx_stride, part, part_tokens, s, lat_q8);
    const int G = std::min(part_tokens, kMlaTokMax);
    for (int t0 = 0; t0 < T; t0 += G) {
        const int nt = std::min(G, T - t0);
        MlaToks tk{};
        for (int i = 0; i < nt; ++i) {
            tk.n_sel[i] = n_sel[t0 + i];
            tk.lat[i] = lat[t0 + i];
            tk.cells[i] = cells[t0 + i];
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(MLA_MMA_SMEM), cgh);

                auto q_abs_t0_q_stride_ct0 = q_abs + t0 * q_stride;
                auto lat_t0_ct2 = lat[t0];
                auto cells_t0_ct3 = cells[t0];

                cgh.parallel_for<
                    dpct_kernel_name<class mla_split_mma_kernel_95c351>>(
                    sycl::nd_range<3>(
                        sycl::range(nt, (n_head + 15) / 16, MLA_NC) *
                            sycl::range(1, 1, 128),
                        sycl::range(1, 1, 128)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_split_mma_kernel(
                            q_abs_t0_q_stride_ct0, q_stride, lat_t0_ct2,
                            cells_t0_ct3, 0, tk, n_head, qk_nope, part, lat_q8,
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
                auto ctx_t0_ctx_stride_ct4 = ctx + t0 * ctx_stride;

                cgh.parallel_for<
                    dpct_kernel_name<class mla_combine_wide_kernel_f185c7>>(
                    sycl::nd_range<3>(
                        sycl::range(nt, (kv_lora + 127) / 128, n_head) *
                            sycl::range(1, 1, 128),
                        sycl::range(1, 1, 128)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            mla_combine_wide_kernel(part, tk, n_head, kv_lora,
                                                    ctx_t0_ctx_stride_ct4,
                                                    ctx_stride);
                        });
            });
        }
    }
    launch_check("mla_attend_rows");
    return true;
}

static bool mla_split_attend(const float *q_abs, const uint16_t *lat,
                             const int *cells, int n_sel, int n_head,
                             int qk_nope, int kv_lora, float *ctx,
                             dpct::queue_ptr s, bool lat_q8, bool token) try {
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev >= 16) return false;
    if (mla_attend_batch(q_abs, 0, lat, cells, 0, &n_sel, 1, n_head, qk_nope, kv_lora, ctx, 0, s, lat_q8)) return true;
    // Volta: the prompt's one-pass tensor-core kernel in cell splits (MAYA_GLM_MLA_V70=0: the F32 chunks below)
    if (kv_lora == 512 && getenv("MAYA_GLM_MLA_ATTN1") == nullptr) {
        int vcap = 0;
        float* vpart = mla_part(dev, n_head, kv_lora, 64, &vcap);
        if (vpart != nullptr && maya::kernels::glmb::mla_decode_v70(q_abs, lat, cells, n_sel, n_head, kv_lora,
                                                                      1.0f / std::sqrt((float) qk_nope), ctx, vpart, vcap, s, lat_q8))
            return true;
    }
    const int n_chunks = (n_sel + MLA_CHUNK - 1) / MLA_CHUNK;
    /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
    const size_t smem = (size_t)MLA_CHUNK * kv_lora * sizeof(uint16_t) +
                        (size_t)MLA_HPB * MLA_CHUNK * sizeof(float);
    static int attr_smem[16] = {};
    static bool split_ok[16] = {true, true, true, true, true, true, true, true,
                                true, true, true, true, true, true, true, true};
    if (split_ok[dev] && attr_smem[dev] < (int) smem) {
        /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
        if (0 == 0) {
            attr_smem[dev] = (int) smem;
        } else {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            split_ok[dev] = false;
            std::fprintf(stderr, "glm_fast mla: the split kernel cannot get %zu bytes of shared memory - the one-pass "
                                 "attention instead\n", smem);
        }
    }
    int cap = 0;
    float* part = split_ok[dev] && kv_lora <= 512 && n_head <= 128 && getenv("MAYA_GLM_MLA_ATTN1") == nullptr
                      ? mla_part(dev, n_head, kv_lora, n_chunks, &cap)
                      : nullptr;
    // the take-two kernels on the decode's token path only (and under the bench's override), as dsa_score
    const bool path = token || g_mla2_set.load(std::memory_order_acquire);
    MlaAttn2 t2 = path ? mla2_shape() : MlaAttn2{};
#if defined(MAYA_USE_HIP)
    static const bool mla2_env_set = std::getenv("MAYA_GLM_MLA_ATTN2") != nullptr;
    if (path && !g_mla2_set.load(std::memory_order_acquire) && !mla2_env_set && n_sel >= 1024) {
        // RDNA3 bit-exact take-two default (h32lvc: 1.58x faster at n_sel>=1024, 0-ULP exact)
        t2.on = true;
        t2.hpb = 32;
        t2.lanes = true;
        t2.vec = true;
        t2.comb = true;
    }
#endif
    if (path && part != nullptr && cap >= n_chunks) note_kernel(g_mla2_seen, dev, "mla split attention", mla2_label(t2));
    if (part != nullptr && cap >= n_chunks && t2.on) {
        /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
        const size_t smem2 = (size_t)MLA_CHUNK * kv_lora * sizeof(uint16_t) +
                             (size_t)t2.hpb * MLA_CHUNK * sizeof(float);
        const dpct::dim3 grid(n_chunks, (n_head + t2.hpb - 1) / t2.hpb);
#define MLA2(H, L, V)                                                          \
    do {                                                                          \
        auto exp_props = sycl::ext::oneapi::experimental::properties{          \
            sycl::ext::oneapi::experimental::use_root_sync};                   \
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});   \
        s->submit([&](sycl::handler &cgh) {                                    \
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(               \
                sycl::range(smem2), cgh);                                      \
            auto q_abs_ct0 = q_abs;                                            \
            auto lat_ct1 = lat;                                                \
            auto cells_ct2 = cells;                                            \
            auto n_sel_ct3 = n_sel;                                            \
            auto n_head_ct4 = n_head;                                          \
            auto qk_nope_ct5 = qk_nope;                                        \
            auto kv_lora_ct6 = kv_lora;                                        \
            auto part_ct7 = part;                                              \
            auto lat_q8_ct8 = lat_q8;                                          \
            cgh.parallel_for<dpct_kernel_name<                                 \
                class mla_split2_kernel_5e181b, dpct_kernel_scalar<H>,         \
                dpct_kernel_scalar<L>, dpct_kernel_scalar<V>>>(                \
                sycl::nd_range<3>(grid * sycl::range(1, 1, 256),               \
                                  sycl::range(1, 1, 256)),                     \
                exp_props,                                                     \
                [=](sycl::nd_item<3> item_ct1)                                 \
                    [[sycl::reqd_sub_group_size(32)]] {                        \
                        mla_split2_kernel<H, L, V>(                            \
                            q_abs_ct0, lat_ct1, cells_ct2, n_sel_ct3,          \
                            n_head_ct4, qk_nope_ct5, kv_lora_ct6, part_ct7,    \
                            lat_q8_ct8,                                        \
                            dpct_local_acc_ct1                                 \
                                .get_multi_ptr<sycl::access::decorated::no>()  \
                                .get());                                       \
                    });                                                        \
        });                                                                    \
    } while (0)
#define MLA2_HPB(H) do { if (t2.lanes) { if (t2.vec) MLA2(H, true, true); else MLA2(H, true, false); } \
                         else { if (t2.vec) MLA2(H, false, true); else MLA2(H, false, false); } } while (0)
        if (t2.hpb == 64) MLA2_HPB(64);
        else if (t2.hpb == 32) MLA2_HPB(32);
        else MLA2_HPB(16);
#undef MLA2_HPB
#undef MLA2
        if (t2.comb && n_chunks <= kMlaCombine2Max)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mla_combine2_kernel_1ec1db>>(
                sycl::nd_range<3>(
                    sycl::range(1, (kv_lora + 127) / 128, n_head) *
                        sycl::range(1, 1, 128),
                    sycl::range(1, 1, 128)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    mla_combine2_kernel(part, n_chunks, n_head, kv_lora, ctx);
                });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mla_combine_kernel_94d7a5>>(
                sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    mla_combine_kernel(part, n_chunks, n_head, kv_lora, ctx);
                });
        }
    } else if (part != nullptr && cap >= n_chunks) {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class mla_split_kernel_a17200>>(
                    sycl::nd_range<3>(
                        sycl::range(1, (n_head + MLA_HPB - 1) / MLA_HPB,
                                    n_chunks) *
                            sycl::range(1, 1, 256),
                        sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_split_kernel(
                            q_abs, lat, cells, n_sel, n_head, qk_nope, kv_lora,
                            part, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class mla_combine_kernel_b2e5dd>>(
                sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    mla_combine_kernel(part, n_chunks, n_head, kv_lora, ctx);
                });
        }
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(((size_t)kv_lora + n_sel) * sizeof(float)), cgh);

            cgh.parallel_for<dpct_kernel_name<class mla_attn_kernel_52c7b2>>(
                sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mla_attn_kernel(
                            q_abs, lat, cells, n_sel, qk_nope, kv_lora, ctx,
                            lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
        });
    }
    launch_check("mla_attend");
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void mla(const float *q, const uint16_t *wk_b, const uint16_t *wv_b,
         const uint16_t *lat, const int *cells, int n_sel, int n_head,
         int qk_nope, int kv_lora, int v_head, void *out_q8_1,
         dpct::queue_ptr s, bool lat_q8, const MlaMarks *marks, bool token) {
    const auto mark = [marks](const char* nm) {
        if (marks) marks->fn(marks->ctx, nm);
    };
    // scratch for q_abs and ctx (n_head * kv_lora each), per device
    static float* scratch[16] = {};
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (getenv("MAYA_GLM_MLA1") != nullptr || dev >= 16 || kv_lora % 32 || v_head % 32) {
        /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
        const size_t smem =
            ((size_t)qk_nope + 2 * kv_lora + v_head + n_sel) * sizeof(float);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<dpct_kernel_name<class mla_kernel_a0d6c7>>(
                    sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_kernel(
                            q, wk_b, wv_b, lat, cells, n_sel, qk_nope, kv_lora,
                            v_head, (block_q8_1 *)out_q8_1, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
        launch_check("mla");
        mark("mla");
        return;
    }
    if (scratch[dev] == nullptr &&
        DPCT_CHECK_ERROR(scratch[dev] = sycl::malloc_device<float>(
                             (size_t)2 * n_head * kv_lora,
                             dpct::get_in_order_queue())) != 0) {
        scratch[dev] = nullptr;
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
        const size_t smem =
            ((size_t)qk_nope + 2 * kv_lora + v_head + n_sel) * sizeof(float);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            s->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<dpct_kernel_name<class mla_kernel_3b76ec>>(
                    sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        mla_kernel(
                            q, wk_b, wv_b, lat, cells, n_sel, qk_nope, kv_lora,
                            v_head, (block_q8_1 *)out_q8_1, lat_q8,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
        launch_check("mla");
        mark("mla");
        return;
    }
    float* q_abs = scratch[dev];
    float* ctx = q_abs + (size_t) n_head * kv_lora;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class headwise_gemv_kernel_bedca8>>(
            sycl::nd_range<3>(sycl::range(1, 1, n_head * kv_lora / 32) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                headwise_gemv_kernel(wk_b, q, kv_lora, qk_nope, q_abs, nullptr);
            });
    }
    mark("mla_q_abs");
    // the split attention: chunks of MLA_CHUNK cells, partials per (chunk, head), then the merge (mla_split_attend)
    mla_split_attend(q_abs, lat, cells, n_sel, n_head, qk_nope, kv_lora, ctx, s, lat_q8, token);
    mark("mla_attend");
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class headwise_gemv_kernel_b53978>>(
            sycl::nd_range<3>(sycl::range(1, 1, n_head * v_head / 32) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                headwise_gemv_kernel(wv_b, ctx, v_head, kv_lora, nullptr,
                                     (block_q8_1 *)out_q8_1);
            });
    }
    launch_check("mla2");
    mark("mla_out");
}

void swiglu_q8(const float *gate, const float *up, float limit, int n, void *hq,
               dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class swiglu_q8_kernel_c11ca7>>(
            sycl::nd_range<3>(sycl::range(1, 1, (n + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                swiglu_q8_kernel(gate, up, limit, n, (block_q8_1 *)hq);
            });
    }
    launch_check("swiglu_q8");
}

void moe_route(const float *logits, const float *bias, int n_expert, int k,
               float w_scale, bool norm_w, int layer, const float *x,
               int n_embd, const MoeDev &d, const float *sh_gate,
               const float *sh_up, float sh_limit, int n_ff_sh, void *sh_hq,
               dpct::queue_ptr s, const float *pred_logits,
               const float *pred_bias, int max_prefetch,
               const float *ahead_logits, const float *const *ahead_bias,
               int n_ahead, int skip_from, unsigned long long cpu_plan,
               int promote_min, int pf_rank, int near_n, int win,
               unsigned int *scr_used, int win_n, int disk_skip_from,
               float disk_skip_w, float miss_skip_w, int win_rows,
               bool resident_ok, int norm_mode, int scr_slots, int *prov,
               int prov_t) try {
    if (const char* why = moe_limits_error(n_embd, k, n_expert)) {   // glm-dsa: fail closed, never past x[kMaxEmbd]
        std::fprintf(stderr, "glm_fast moe_route: n_embd %d, k %d, n_expert %d refused: %s\n", n_embd, k, n_expert, why);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (d.ring_stride != 0u && ring_stride_for(n_embd) > d.ring_stride) {   // a sized ring: never past its entry
        std::fprintf(stderr, "glm_fast moe_route: n_embd %d refused: wider than the routing ring's entries (%u B)\n",
                     n_embd, d.ring_stride);
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    RouteArgs a{logits, bias, n_expert, k, w_scale, norm_w ? 1 : 0, layer, x, n_embd, d,
                sh_gate, sh_up, sh_limit, n_ff_sh, (block_q8_1*) sh_hq, pred_logits, pred_bias, max_prefetch,
                ahead_logits, {}, 0, skip_from, d.cpu_seq != nullptr ? cpu_plan : 0ull, promote_min,
                pf_rank > 0 ? pf_rank : k, std::max(0, std::min(near_n, std::min(16, n_expert - k))), win, scr_used,
                g_skip, win_n, disk_skip_from, disk_skip_w, miss_skip_w, win_rows};
    static const float affinity = [] {
        const char* v = getenv("MAYA_GLM_ROUTE_AFFINITY");
        return v ? std::max(0.0f, (float) std::atof(v)) : 0.0f;
    }();
    a.affinity = affinity;
    a.norm_mode = norm_mode;   // glm-dsa B5.1
    a.rand_seed = glmd::random_routing_seed();   // glm-dsa B15.7 (0 unless MAYA_GLM_RANDOM_ROUTING=1)
    a.scr_slots = scr_slots > 8 ? 16 : 8;
    if (prov != nullptr && prov_t >= 1 && prov_t < 16) {   // a provisional route (ProvLog)
        a.prov = prov;
        a.prov_t = prov_t;
    }
    // MAYA_GLM_RESIDENT_SKIP_W / MAYA_GLM_RESIDENT_TOPK (changes the answers; Turbo): read once; 0 = off
    static const float res_w = [] {
        const char* v = getenv("MAYA_GLM_RESIDENT_SKIP_W");
        return v ? std::max(0.0f, std::min(0.9f, (float) std::atof(v))) : 0.0f;
    }();
    static const int res_k = [] {
        const char* v = getenv("MAYA_GLM_RESIDENT_TOPK");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    a.res_w = resident_ok ? res_w : 0.0f;
    a.res_k = resident_ok ? res_k : 0;
    // MAYA_GLM_ROUTE_RANK=0: the selections by topk_warp's serial rounds again (A/B); topk_rank needs whole warps of
    // experts that one block's threads cover and at most 8 picks
    static const bool rank_on = [] {
        const char* v = getenv("MAYA_GLM_ROUTE_RANK");
        return v == nullptr || std::atoi(v) != 0;
    }();
    a.rank_sel = rank_on && n_expert % 32 == 0 && n_expert <= ROUTE_THREADS && k <= 8 ? 1 : 0;
    // MAYA_GLM_ROUTE_FAST=0: the route kernel's old order of reads and writes (A/B; the same plan and request)
    static const int route_fast = [] {
        const char* v = getenv("MAYA_GLM_ROUTE_FAST");
        return v == nullptr || std::atoi(v) != 0 ? 1 : 0;
    }();
    a.fast = route_fast && k <= 8 ? 1 : 0;
    // MAYA_GLM_ROUTE_PROF=1 (measurement): the route kernel's phases in cycles, averaged and printed at exit
    static unsigned long long* prof_h = [] {
        unsigned long long* p = nullptr;
        if (getenv("MAYA_GLM_ROUTE_PROF") == nullptr) return p;
        /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        if (DPCT_CHECK_ERROR(p = sycl::malloc_host<unsigned long long>(
                                 16, dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            return (unsigned long long *)nullptr;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) p[i] = 0ull;
        std::atexit([] {
            const char* names[] = {"sigmoid", "top k", "near/pred/table", "counts", "plan (thread 0)", "plan out + x",
                                   "request head", "head to host", "seq published"};
            const unsigned long long n = prof_h[15] > 0 ? prof_h[15] : 1;
            std::fprintf(stderr, "glm route prof: %llu routes, cycles from the kernel's start (block 0):", prof_h[15]);
#pragma unroll
            for (int i = 0; i < 9; ++i) std::fprintf(
                stderr, " | %s %.0f", names[i], (double)prof_h[i] / (double)n);
            const char* sub[] = {"sum", "lane picks", "entries", "prefetch + seq"};
            std::fprintf(stderr, "\nglm route prof: thread 0's plan, cycles a phase:");
#pragma unroll
            for (int i = 0; i < 4; ++i)
                std::fprintf(stderr, " | %s %.0f", sub[i],
                             (double)prof_h[9 + i] / (double)n);
            std::fprintf(stderr, "\n");
        });
        return p;
    }();
    if (prof_h != nullptr) {
        unsigned long long* d = nullptr;
        if (DPCT_CHECK_ERROR(*(void **)&d =
                                 (unsigned long long *)(void *)prof_h) == 0)
            a.prof = d;
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        else 0;
    }
    if (ahead_logits != nullptr && ahead_bias != nullptr && n_expert <= 512) {
        a.n_ahead = std::min(n_ahead, kAhead);
        for (int i = 0; i < a.n_ahead; ++i) a.ahead_bias[i] = ahead_bias[i];
    }
    const int blocks = 1 + (n_ff_sh + ROUTE_THREADS - 1) / ROUTE_THREADS;
    // the glm-dsa instance only for what needs it (the HF normalisation, a bench seed); Maya's route: v1.1.56's kernel
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    if (a.norm_mode != kRouteNormClamp || a.rand_seed != 0ull) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp64});

        s->parallel_for<dpct_kernel_name<class moe_route_kernel_18bc64,
                                         dpct_kernel_scalar<true>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, ROUTE_THREADS),
                              sycl::range(1, 1, ROUTE_THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                moe_route_kernel<true>(a);
            });
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp64});

        s->parallel_for<dpct_kernel_name<class moe_route_kernel_2b548b,
                                         dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, ROUTE_THREADS),
                              sycl::range(1, 1, ROUTE_THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                moe_route_kernel<false>(a);
            });
    }
    launch_check("moe_route");
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void moe_wait(const MoeDev &d, int n_embd, dpct::queue_ptr s) {
    if (n_embd <= 0 || n_embd > kMaxEmbd) {
        shape_refused("moe_wait", n_embd);
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_wait_kernel_2ec72b>>(
            sycl::nd_range<3>(sycl::range(1, 1, 256), sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_wait_kernel(d, n_embd);
            });
    }
    launch_check("moe_wait");
}

void moe_cpu_wait_streams(const MoeDev &d, int n_embd, const float *post,
                          float *R, int hc, dpct::queue_ptr s) {
    if (d.cpu_seq == nullptr) return;
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class moe_cpu_wait_streams_kernel_4afe5c>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_cpu_wait_streams_kernel(d, n_embd, post, R, hc);
            });
    }
    launch_check("moe_cpu_wait_streams");
}

void moe_cpu_wait(const MoeDev &d, int n_embd, float *out, dpct::queue_ptr s) {
    if (d.cpu_seq == nullptr) return;
    if (n_embd <= 0 || n_embd > kMaxEmbd) {
        shape_refused("moe_cpu_wait", n_embd);
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_cpu_wait_kernel_544078>>(
            sycl::nd_range<3>(sycl::range(1, 1, 256), sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_cpu_wait_kernel(d, n_embd, out);
            });
    }
    launch_check("moe_cpu_wait");
}

void moe_prefetch(const MoeDev &d, size_t blob_bytes, dpct::queue_ptr s) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        dev = dpct::get_current_device_id();
        sms = dpct::get_device(dev).get_max_compute_units();
        if (sms <= 0) sms = 80;
    }
    // half the SMs: it runs beside the main stream's kernels.  MAYA_GLM_PREFETCH_BLOCKS=<n>: n blocks instead - a
    // PCIe pull needs few SMs to keep the link busy, and every SM it holds is one the main stream's kernels wait for
    static const int blocks_start = [] {   // glm-dsa request knobs: the start value
        const char* v = getenv("MAYA_GLM_PREFETCH_BLOCKS");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    const int blocks_env = maya::core::glmknob::get(maya::core::glmknob::PrefetchBlocks,
                                                      blocks_start);   // glm-dsa request knobs: GEN prefetch_blocks=
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto blob_bytes_ct1 = (blob_bytes + 15) / 16;

            cgh.parallel_for<
                dpct_kernel_name<class moe_prefetch_kernel_c15fe9>>(
                sycl::nd_range<3>(sycl::range(1, 1,
                                              blocks_env > 0
                                                  ? blocks_env
                                                  : std::max(1, sms / 2)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    moe_prefetch_kernel(d, blob_bytes_ct1);
                });
        });
    }
    launch_check("moe_prefetch");
}

__dpct_inline__ void moe_pf_need_kernel(const int *pf_n,
                                        const unsigned int *seq,
                                        unsigned int *need) {
    *need = *pf_n > 0 ? *seq : 0u;
}

__dpct_inline__ void moe_pf_wait_kernel(const unsigned int *need,
                                        const unsigned int *flag) {
    const unsigned int n = maya::gpuport::dev_load((const unsigned int *)need);
    if (n == 0u) return;
#pragma unroll
    for (long long i = 0; i < (1ll << 27); ++i) {
        if ((int) (maya::gpuport::dev_load((const unsigned int *)flag) - n) >= 0) return;
#if !defined(MAYA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP) &&              \
    DPCT_COMPATIBILITY_TEMP >= 700 // (Pascal: no __nanosleep, a plain spin)
        /* DPCT1008: __nanosleep function is not defined in SYCL. This is a hardware-specific feature. Consult with your hardware vendor to find a replacement. */
        __nanosleep(200);
#endif
    }
}

void moe_pf_need(const MoeDev &d, unsigned int *need, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_pf_need_kernel_ce3a7b>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_pf_need_kernel(d.pf_n, d.seq, need);
            });
    }
    launch_check("moe_pf_need");
}

void moe_pf_wait(const unsigned int *need, const unsigned int *flag,
                 dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_pf_wait_kernel_960acf>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_pf_wait_kernel(need, flag);
            });
    }
    launch_check("moe_pf_wait");
}

void moe_fetch(const MoeDev &d, int k, size_t blob_bytes, dpct::queue_ptr s) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        dev = dpct::get_current_device_id();
        sms = dpct::get_device(dev).get_max_compute_units();
        if (sms <= 0) sms = 80;
    }
    static const int fetch_sms = [] {
        const char* v = getenv("MAYA_GLM_FETCH_SMS");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    const int blocks = (fetch_sms > 0 && fetch_sms < sms) ? fetch_sms : sms;
    {
        s->submit([&](sycl::handler &cgh) {
            auto blob_bytes_ct2 = (blob_bytes + 15) / 16;

            cgh.parallel_for<dpct_kernel_name<class moe_fetch_kernel_996ae7>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                [=](sycl::nd_item<3> item_ct1) {
                    moe_fetch_kernel(d, k, blob_bytes_ct2);
                });
        });
    }
    launch_check("moe_fetch");
}

void moe_fetch_win(const unsigned long long *fetch_src,
                   const unsigned long long *plan_ptr, int n_ent,
                   size_t blob_bytes, dpct::queue_ptr s, int max_blocks) {
    if (blob_bytes == 0 || n_ent <= 0) return;
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        dev = dpct::get_current_device_id();
        sms = dpct::get_device(dev).get_max_compute_units();
        if (sms <= 0) sms = 80;
    }
    const int blocks = (max_blocks > 0 && max_blocks < sms) ? max_blocks : sms;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto blob_bytes_ct3 = (blob_bytes + 15) / 16;

            cgh.parallel_for<
                dpct_kernel_name<class moe_fetch_win_kernel_8fa6c7>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    moe_fetch_win_kernel(fetch_src, plan_ptr, n_ent,
                                         blob_bytes_ct3);
                });
        });
    }
    launch_check("moe_fetch_win");
}

void moe_wait_fetch(const MoeDev &d, int n_embd, int k, size_t blob_bytes,
                    dpct::queue_ptr s) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        dev = dpct::get_current_device_id();
        sms = dpct::get_device(dev).get_max_compute_units();
        if (sms <= 0) sms = 80;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto blob_bytes_ct3 = (blob_bytes + 15) / 16;

            cgh.parallel_for<
                dpct_kernel_name<class moe_wait_fetch_kernel_b867ce>>(
                sycl::nd_range<3>(sycl::range(1, 1, sms) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    moe_wait_fetch_kernel(d, n_embd, k, blob_bytes_ct3);
                });
        });
    }
    launch_check("moe_wait_fetch");
}

void moe_cpu_wait_rows(const CpuWaitRows &w, int n, int n_embd,
                       dpct::queue_ptr s) {
    if (n < 1 || n > kMaxMvNt) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class moe_cpu_wait_rows_kernel_e19d96>>(
            sycl::nd_range<3>(sycl::range(1, 1, n) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_cpu_wait_rows_kernel(w, n_embd);
            });
    }
    launch_check("moe_cpu_wait_rows");
}

#if defined(MAYA_USE_HIP)
namespace {
// Limit automatic dispatch to the measured decode geometry and RDNA3/3.5
// targets (plus opt-in gfx906 when allow_gfx906 is set via MAYA_GLM_GU22_TUNED=1,
// and gfx906's IQ3_XXS down rows: the two-row kernel with the grid in LDS measured
// 7.7 percent faster there in the expert bench, bit-identical).
// RDNA4 and all other shapes retain the original expert kernels.
bool rdna3_expert_device(bool allow_gfx1151 = true, bool allow_gfx906 = false) {
    static const bool legacy = [] {
        const char* v = std::getenv("MAYA_HIP_EXPERTS_LEGACY");
        return v && v[0] == '1';
    }();
    if (legacy) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool gfx1100 = false;
    static thread_local bool gfx1151 = false;
    static thread_local bool gfx120x = false;
    static thread_local bool gfx906 = false;
    if (cached_device != device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
        gfx1100 = std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0;
        gfx1151 = std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;
        gfx120x = std::strncmp(prop.gcnArchName, "gfx120", 6) == 0;
        gfx906 = std::strncmp(prop.gcnArchName, "gfx906", 6) == 0;
        cached_device = device;
    }
    return gfx1100 || gfx120x || (allow_gfx1151 && gfx1151) || (allow_gfx906 && gfx906);
}
// IQ2_S gate/up (Maya-M's) on IQ2_XXS's tuned path above - opt-in (MAYA_GLM_GU22_TUNED=1) until it is measured end
// to end: the expert bench's sweep (--exact, gu22/down18) found it bit-identical to the original kernel on gfx1100 and
// gfx1151 and 1.34-1.43x (gfx1100, device memory) / 1.12x (gfx1151, pinned host memory) faster at 4-8 experts a call
bool gu22_tuned() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_GU22_TUNED");
        return v && v[0] == '1';
    }();
    return on;
}
// Which kernel IQ2_S gate/up ran, once per device and call path (0 the token path, 1 the window's multi-token launch):
// the engine's own record that MAYA_GLM_GU22_TUNED reached the dispatch - or did not
void note_gu22(bool tuned, int path) {
    static std::atomic<unsigned> seen{0};
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return;
    const unsigned bit = 1u << (dev * 2 + path);
    if (seen.fetch_or(bit) & bit) return;
    std::fprintf(stderr, "glm experts: CUDA%d IQ2_S gate/up on the %s kernel (%s)\n", dev, tuned ? "tuned RDNA" : "original",
                 path ? "multi-token launch" : "token path");
}
// Splitting shared down removes its dynamic type switch from routed gate/up's
// register budget. The routed grid keeps exactly the original dot/reduction order.
__global__ void __launch_bounds__(256) rdna_shared_down_kernel(const uint8_t* weights, int type,
                                                         const block_q8_1* h, int n_in,
                                                         int n_out, float* out) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + wave;
    if (row < n_out) {
        const float v = any_row_dot(type, weights, row, h, nullptr, n_in, lane);
        if (lane == 0) out[row] = v;
    }
}
__global__ void __launch_bounds__(256) rdna_shared_down_multi_kernel(const int* skip, const uint8_t* weights, int type,
                                                                     const block_q8_1* h, unsigned int h_stride,
                                                                     int n_in, int n_out, float* out,
                                                                     unsigned int out_stride) {
    if (skip != nullptr && *skip) return;
    const int t = (int) blockIdx.y;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (int) blockIdx.x * 8 + wave;
    if (row < n_out) {
        const float v = any_row_dot(type, weights, row, h + (size_t) t * h_stride, nullptr, n_in, lane);
        if (lane == 0) out[(size_t) t * out_stride + row] = v;
    }
}
template<int T, int NW, bool GLOBAL = false, bool LUT = true, bool SPLIT = false,
         bool DIRECT = false, bool WIDE = false, int MINWAVES = 0>
void launch_expert_gu(const MoeDev& d, int k, int n_embd, int n_ff, float limit, const void* xq, void* hq,
               const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh, float* sh_out, cudaStream_t s) {
    const bool shared = sh_down && sh_out;
    const dim3 grid(n_ff / GU_ROWS, k + (shared && !SPLIT ? 1 : 0));
    moe_gate_up_kernel<T, NW, LUT, GLOBAL, SPLIT, DIRECT, WIDE, MINWAVES><<<grid, NW * 32, 0, s>>>(d, shared ? k : k + 1, n_embd, n_ff,
        limit, (const block_q8_1*) xq, (block_q8_1*) hq, (const uint8_t*) sh_down, sh_type,
        (const block_q8_1*) sh_hq, n_ff_sh, sh_out);
    if constexpr (SPLIT) {
        if (shared) rdna_shared_down_kernel<<<(n_embd + 7) / 8, 256, 0, s>>>(
            (const uint8_t*) sh_down, sh_type, (const block_q8_1*) sh_hq, n_ff_sh, n_embd, sh_out);
    }
}
template<int T, int NR, bool GLOBAL = false, bool LUT = true, bool DIRECT = false, bool WIDE = false>
void launch_expert_down(const MoeDev& d, int k, int n_embd, int n_ff, size_t off, const void* hq,
               const float* sh, float* out, cudaStream_t s) {
    moe_down_kernel<T, NR, LUT, GLOBAL, DIRECT, WIDE><<<n_embd / NR, 256, 0, s>>>(d, k, n_embd, n_ff, off,
        (const block_q8_1*) hq, sh, out);
}
} // namespace
#endif

void moe_gate_up(int gu_type, const MoeDev &d_in, int k, int n_embd, int n_ff,
                 float limit, const void *xq, void *hq, const void *sh_down,
                 int sh_type, const void *sh_hq, int n_ff_sh, float *sh_out,
                 dpct::queue_ptr s) {
    MoeDev d = d_in;
    d.skip = g_skip;
    if (maya::gpuport::moe_gate_up(gu_type, d, k, n_embd, n_ff, limit, xq, hq, sh_down, sh_type, sh_hq,
                                   n_ff_sh, sh_out, s)) {   // the port's kernels for the experts of the card itself
        launch_check("moe_gate_up");
        return;
    }
#if defined(MAYA_USE_HIP)
    const bool tuned = (gu_type == 16 || (gu_type == 22 && gu22_tuned())) && (n_embd % 256 == 0) && (n_ff % 32 == 0) && rdna3_expert_device(true, gu_type == 22 && gu22_tuned());
    if (gu_type == 22) note_gu22(tuned, 0);
    if (tuned) {
        // Packed sign expansion, original 16-wave/four-row geometry, grid in LDS.
        if (gu_type == 16)
            launch_expert_gu<16, 16, false, true, false, true>(d, k, n_embd, n_ff, limit,
                xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
        else
            launch_expert_gu<22, 16, false, true, false, true>(d, k, n_embd, n_ff, limit,
                xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
        launch_check("moe_gate_up RDNA3");
        return;
    }
#endif
    const bool sh = sh_down != nullptr && sh_out != nullptr;
    if (sh && !ext_shared_down_ok(sh_type)) return;   // glm-dsa B10.7: a type the fused shared down cannot dot
    const dpct::dim3 grid((unsigned)(n_ff / GU_ROWS),
                          (unsigned)(k + (sh ? 1 : 0)));
    const auto* X = (const block_q8_1*) xq;
    auto* H = (block_q8_1*) hq;
    const auto* SD = (const uint8_t*) sh_down;
    const auto* SH = (const block_q8_1*) sh_hq;
    const int kk = sh ? k : k + 1;   // no shared expert: no block has blockIdx.y == kk
    // cc 6.0: the room to stage the layer input in shared memory (moe_gate_up_kernel takes it when given)
    /* DPCT1083: The size of local memory in the migrated code may be different from the original code. Check that the allocated memory size in the migrated code is correct. */
    const size_t gx = sm60_gu_stage() && n_embd <= 4 * 4096
                          ? (size_t)(n_embd / 32) * sizeof(block_q8_1)
                          : 0;
    switch (gu_type) {
/* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
#define GLMF_GU(T)                                                             \
    case T: {                                                                  \
        auto exp_props = sycl::ext::oneapi::experimental::properties{          \
            sycl::ext::oneapi::experimental::use_root_sync};                   \
        s->submit([&](sycl::handler &cgh) {                                    \
            MoeDev d_ct0 = d;                                                  \
            auto kk_ct1 = kk;                                                  \
            auto n_embd_ct2 = n_embd;                                          \
            auto n_ff_ct3 = n_ff;                                              \
            auto limit_ct4 = limit;                                            \
            auto X_ct5 = X;                                                    \
            auto H_ct6 = H;                                                    \
            auto SD_ct7 = SD;                                                  \
            auto sh_type_ct8 = sh_type;                                        \
            auto SH_ct9 = SH;                                                  \
            auto n_ff_sh_ct10 = n_ff_sh;                                       \
            auto sh_out_ct11 = sh_out;                                         \
            cgh.parallel_for<dpct_kernel_name<class moe_gate_up_kernel_ee3dfe, \
                                              dpct_kernel_scalar<T>>>(         \
                sycl::nd_range<3>(grid * sycl::range(1, 1, GU_WARPS * 32),     \
                                  sycl::range(1, 1, GU_WARPS * 32)),           \
                exp_props,                                                     \
                [=](sycl::nd_item<3> item_ct1)                                 \
                    [[sycl::reqd_sub_group_size(32)]] {                        \
                        moe_gate_up_kernel<T>(                                 \
                            d_ct0, kk_ct1, n_embd_ct2, n_ff_ct3, limit_ct4,    \
                            X_ct5, H_ct6, SD_ct7, sh_type_ct8, SH_ct9,         \
                            n_ff_sh_ct10, sh_out_ct11);     \
                    });                                                        \
        });                                                                    \
    } break;
        GLMF_GU(16) GLMF_GU(18) GLMF_GU(19) GLMF_GU(23) GLMF_GU(10) GLMF_GU(11) GLMF_GU(17) GLMF_GU(22) GLMF_GU(21) GLMF_GU(29)
        GLMF_GU(12) GLMF_GU(13) GLMF_GU(14) GLMF_GU(8)
#undef GLMF_GU
        default:
            std::fprintf(stderr, "glm_fast moe_gate_up: type %d unsupported\n", gu_type);
            g_launch_errors.fetch_add(1, std::memory_order_relaxed);
            return;
    }
    launch_check("moe_gate_up");
}

#if defined(MAYA_USE_HIP)
namespace hip_expert_bench {

void gate_up(Variant v, int type, const MoeDev& d, int k, int n_embd, int n_ff, float limit,
             const void* xq, void* hq, const void* sh_down, int sh_type, const void* sh_hq,
             int n_ff_sh, float* sh_out, cudaStream_t s) {
    if (v == Variant::production) return moe_gate_up(type, d, k, n_embd, n_ff, limit, xq, hq,
                                                   sh_down, sh_type, sh_hq, n_ff_sh, sh_out, s);
#define BENCH_GU(T) case T: \
    if (v == Variant::baseline) launch_expert_gu<T,16,false,false>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::direct_lds) launch_expert_gu<T,16,false,true,false,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::direct_signs) launch_expert_gu<T,16,true,true,false,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::vector_load) launch_expert_gu<T,16,true,true,false,false,true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::occupancy8) launch_expert_gu<T,16,true,true,true,false,false,8>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::split_shared) launch_expert_gu<T, 16, true, true, true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::global_plain) launch_expert_gu<T, 16, true, false>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::global_waves8) launch_expert_gu<T, 8, true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::waves8) launch_expert_gu<T, 8>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else if (v == Variant::global_grid) launch_expert_gu<T, 16, true>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); \
    else launch_expert_gu<T, 16>(d,k,n_embd,n_ff,limit,xq,hq,sh_down,sh_type,sh_hq,n_ff_sh,sh_out,s); break;
    switch (type) { BENCH_GU(16) BENCH_GU(17) BENCH_GU(18) BENCH_GU(21) BENCH_GU(22)
        default: std::fprintf(stderr, "expert bench: unsupported type %d\n", type); std::abort(); }
#undef BENCH_GU
    launch_check("expert bench gate/up");
}

void down(Variant v, int type, const MoeDev& d, int k, int n_embd, int n_ff, size_t off,
          const void* hq, const float* sh, float* out, cudaStream_t s) {
    if (v == Variant::production) return moe_down(type,d,k,n_embd,n_ff,off,hq,sh,out,s);
#define BENCH_DN(T) case T: \
    if (v == Variant::baseline) launch_expert_down<T,4,false,false>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_lds) launch_expert_down<T,2,false,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_rows4) launch_expert_down<T,4,true,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_lds_rows4) launch_expert_down<T,4,false,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::direct_signs) launch_expert_down<T,2,true,true,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::vector_load) launch_expert_down<T,2,true,true,false,true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_plain) launch_expert_down<T, 4, true, false>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_rows2) launch_expert_down<T, 2, true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_rows8) launch_expert_down<T, 8, true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::rows2) launch_expert_down<T, 2>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::rows8) launch_expert_down<T, 8>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else if (v == Variant::global_grid) launch_expert_down<T, 4, true>(d,k,n_embd,n_ff,off,hq,sh,out,s); \
    else launch_expert_down<T, 4>(d,k,n_embd,n_ff,off,hq,sh,out,s); break;
    switch (type) { BENCH_DN(16) BENCH_DN(17) BENCH_DN(18) BENCH_DN(21) BENCH_DN(22)
        default: std::fprintf(stderr, "expert bench: unsupported type %d\n", type); std::abort(); }
#undef BENCH_DN
    launch_check("expert bench down");
}
} // namespace hip_expert_bench
#endif

bool rows_experts(int gu_type, int d_type, const uint8_t *base, size_t stride,
                  size_t down_off, const int *light, int n, const int *row_tok,
                  const float *x, int n_tok, int n_embd, int n_ff, float limit,
                  int rlo, int rhi, void *xq_scratch, void *hq_scratch,
                  float *out, int ld, dpct::queue_ptr s) {
    const auto ok = [](int t) { return t == 16 || t == 18 || t == 19; };
    if (!ok(gu_type) || !ok(d_type) || n_embd % 256 || n_ff % (GU_ROWS) || n_embd % (GU_WARPS * 2)) return false;
    if (n <= 0 || rhi <= rlo) return true;
    auto* xq = (block_q8_1*) xq_scratch;
    auto* hq = (block_q8_1*) hq_scratch;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class rows_q8_kernel_c58af5>>(
            sycl::nd_range<3>(
                sycl::range(
                    1, 1,
                    (unsigned)(((int64_t)n_tok * (n_embd / 32) * 32 + 255) /
                               256)) *
                    sycl::range(1, 1, 256),
                sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                rows_q8_kernel(x, n_embd, n_tok, n_embd, xq);
            });
    }
    const dpct::dim3 ggu((unsigned)(n_ff / GU_ROWS), (unsigned)n),
        gdn((unsigned)(n_embd / (GU_WARPS * 2)), (unsigned)n);
    switch (gu_type) {
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    case 16: {
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            

            cgh.parallel_for<dpct_kernel_name<class rows_gate_up_kernel_fa47a1,
                                              dpct_kernel_scalar<16>>>(
                sycl::nd_range<3>(ggu * sycl::range(1, 1, GU_WARPS * 32),
                                  sycl::range(1, 1, GU_WARPS * 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        rows_gate_up_kernel<16>(
                            base, stride, light, row_tok, xq, n_embd, n_ff, out,
                            ld);
                    });
        });
    } break;
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    case 18: {
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            

            cgh.parallel_for<dpct_kernel_name<class rows_gate_up_kernel_df9125,
                                              dpct_kernel_scalar<18>>>(
                sycl::nd_range<3>(ggu * sycl::range(1, 1, GU_WARPS * 32),
                                  sycl::range(1, 1, GU_WARPS * 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        rows_gate_up_kernel<18>(
                            base, stride, light, row_tok, xq, n_embd, n_ff, out,
                            ld);
                    });
        });
    } break;
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    default: {
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            

            cgh.parallel_for<dpct_kernel_name<class rows_gate_up_kernel_2d79f8,
                                              dpct_kernel_scalar<19>>>(
                sycl::nd_range<3>(ggu * sycl::range(1, 1, GU_WARPS * 32),
                                  sycl::range(1, 1, GU_WARPS * 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        rows_gate_up_kernel<19>(
                            base, stride, light, row_tok, xq, n_embd, n_ff, out,
                            ld);
                    });
        });
    } break;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class rows_swiglu_q8_kernel_1efca0>>(
            sycl::nd_range<3>(
                sycl::range(
                    1, 1,
                    (unsigned)(((int64_t)(rhi - rlo) * (n_ff / 32) * 32 + 255) /
                               256)) *
                    sycl::range(1, 1, 256),
                sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                rows_swiglu_q8_kernel(out, ld, rlo, rhi, n_ff, limit, hq);
            });
    }
    switch (d_type) {
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    case 16: {
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            

            cgh.parallel_for<dpct_kernel_name<class rows_down_kernel_df518e,
                                              dpct_kernel_scalar<16>>>(
                sycl::nd_range<3>(gdn * sycl::range(1, 1, GU_WARPS * 32),
                                  sycl::range(1, 1, GU_WARPS * 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        rows_down_kernel<16>(
                            base, stride, down_off, light, hq, rlo, n_ff,
                            n_embd, out, ld);
                    });
        });
    } break;
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    case 19: {
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            

            cgh.parallel_for<dpct_kernel_name<class rows_down_kernel_63b1bf,
                                              dpct_kernel_scalar<19>>>(
                sycl::nd_range<3>(gdn * sycl::range(1, 1, GU_WARPS * 32),
                                  sycl::range(1, 1, GU_WARPS * 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        rows_down_kernel<19>(
                            base, stride, down_off, light, hq, rlo, n_ff,
                            n_embd, out, ld);
                    });
        });
    } break;
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    default: {
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            

            cgh.parallel_for<dpct_kernel_name<class rows_down_kernel_766ca0,
                                              dpct_kernel_scalar<18>>>(
                sycl::nd_range<3>(gdn * sycl::range(1, 1, GU_WARPS * 32),
                                  sycl::range(1, 1, GU_WARPS * 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        rows_down_kernel<18>(
                            base, stride, down_off, light, hq, rlo, n_ff,
                            n_embd, out, ld);
                    });
        });
    } break;
    }
    launch_check("rows_experts");
    return true;
}

void moe_down(int d_type, const MoeDev &d_in, int k, int n_embd, int n_ff,
              size_t down_off, const void *hq, const float *sh_out, float *out,
              dpct::queue_ptr s) {
    MoeDev d = d_in;
    d.skip = g_skip;
    if (maya::gpuport::moe_down(d_type, d, k, n_embd, n_ff, down_off, hq, sh_out, out, s)) {   // as above
        launch_check("moe_down");
        return;
    }
#if defined(MAYA_USE_HIP)
    // IQ3_XXS down regresses on gfx1151; let it use the original dispatch below.
    if ((d_type == 22 || d_type == 18) && n_embd == 4096 && n_ff == 2048 && rdna3_expert_device(d_type == 22, d_type == 18)) {
        // Two rows lower the register budget; IQ2_S prefers global grid reads,
        // while the smaller IQ3_XXS grid is faster in LDS on gfx1100.
        if (d_type == 22) launch_expert_down<22, 2, true, true, true>(d, k, n_embd, n_ff, down_off, hq, sh_out, out, s);
        else launch_expert_down<18, 2, false, true, true>(d, k, n_embd, n_ff, down_off, hq, sh_out, out, s);
        launch_check("moe_down RDNA3");
        return;
    }
#endif
    const int blocks = n_embd / DOWN_ROWS;   // n_embd % DOWN_ROWS == 0 (4096)
    const auto* H = (const block_q8_1*) hq;
    switch (d_type) {
#define GLMF_DN(T)                                                             \
    case T: {                                                                  \
        auto exp_props = sycl::ext::oneapi::experimental::properties{          \
            sycl::ext::oneapi::experimental::use_root_sync};                   \
        s->submit([&](sycl::handler &cgh) {                                    \
            MoeDev d_ct0 = d;                                                  \
            auto k_ct1 = k;                                                    \
            auto n_embd_ct2 = n_embd;                                          \
            auto n_ff_ct3 = n_ff;                                              \
            auto down_off_ct4 = down_off;                                      \
            auto H_ct5 = H;                                                    \
            auto sh_out_ct6 = sh_out;                                          \
            auto out_ct7 = out;                                                \
            cgh.parallel_for<dpct_kernel_name<class moe_down_kernel_ffe6bb,    \
                                              dpct_kernel_scalar<T>>>(         \
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *                  \
                                      sycl::range(1, 1, 256),                  \
                                  sycl::range(1, 1, 256)),                     \
                exp_props,                                                     \
                [=](sycl::nd_item<3> item_ct1)                                 \
                    [[sycl::reqd_sub_group_size(32)]] {                        \
                        moe_down_kernel<T>(                                    \
                            d_ct0, k_ct1, n_embd_ct2, n_ff_ct3, down_off_ct4,  \
                            H_ct5, sh_out_ct6, out_ct7);     \
                    });                                                        \
        });                                                                    \
    } break;
        GLMF_DN(16) GLMF_DN(18) GLMF_DN(19) GLMF_DN(23) GLMF_DN(10) GLMF_DN(11) GLMF_DN(17) GLMF_DN(22) GLMF_DN(21) GLMF_DN(29)
        GLMF_DN(12) GLMF_DN(13) GLMF_DN(14) GLMF_DN(8)
#undef GLMF_DN
        default:
            std::fprintf(stderr, "glm_fast moe_down: type %d unsupported\n", d_type);
            g_launch_errors.fetch_add(1, std::memory_order_relaxed);
            return;
    }
    launch_check("moe_down");
}

// keep_busy: one wave that only counts (n steps, a few hundred us) - no memory traffic, no result anyone reads
__dpct_inline__ void keep_busy_kernel(unsigned n, unsigned *sink) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    unsigned v = item_ct1.get_local_id(2) + 1u;
#pragma unroll
    for (unsigned i = 0; i < n; ++i) v = v * 1664525u + 1013904223u;
    if (item_ct1.get_local_id(2) == 0) *sink = v;
}
void keep_busy(unsigned n, unsigned *sink, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class keep_busy_kernel_1d1bea>>(
            sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                keep_busy_kernel(n, sink);
            });
    }
    launch_check("keep_busy");
}

bool win_dedup_shape(int gu_type, int d_type, int T, int k) {
#if defined(MAYA_USE_HIP)
    const auto ok = [](int t) { return t == 16 || t == 18 || t == 22; };
    return ok(gu_type) && ok(d_type) && T >= 2 && T <= WD_MU && k >= 1 && k <= 8 && T * k <= 32;
#else
    (void) gu_type, (void) d_type, (void) T, (void) k;
    return false;
#endif
}

bool moe_experts_multi(int gu_type, int d_type, const MoeDev &d_in, int k,
                       int n_embd, int n_ff, float limit, size_t down_off,
                       const void *xq, void *hq, const void *sh_down,
                       int sh_type, const void *sh_hq, int n_ff_sh,
                       float *sh_out, float *out, dpct::queue_ptr s) {
#if defined(MAYA_USE_HIP)
    MoeDev d = d_in;
    d.skip = g_skip;
    const int T = d.mt_T;
    if (T < 1 || k > 8 || n_ff % GU_ROWS != 0 || n_embd % DOWN_ROWS != 0) return false;
    const bool sh = sh_down != nullptr && sh_out != nullptr;
    const int kk = sh ? k : k + 1;   // (as moe_gate_up: no shared expert, no block has ei == kk)
    const auto* X = (const block_q8_1*) xq;
    auto* H = (block_q8_1*) hq;
    const auto* SD = (const uint8_t*) sh_down;
    const auto* SH = (const block_q8_1*) sh_hq;
    // Fast path: coalesced-u4 LDS dedup gate_up + dedup down (zero-spill, 0-ULP exact, works for XTX & Halo!)
    if ((!sh || ext_shared_down_ok(sh_type)) &&
        maya::kernels::glm_hip_down::supported(d_type, n_embd, n_ff) &&
        maya::kernels::glm_hip_down::moe_gate_up_dedup(gu_type, d, k, n_embd, n_ff, limit, X, H, s)) {
        if (sh) {
            rdna_shared_down_multi_kernel<<<dim3((unsigned) ((n_embd + 7) / 8), (unsigned) T), 256, 0, s>>>(
                d.skip, SD, sh_type, SH, d.mt_sh_hq_s, n_ff_sh, n_embd, sh_out, d.mt_out_s);
        }
        maya::kernels::glm_hip_down::moe_down_multi(d_type, d, k, n_embd, n_ff, down_off, (const block_q8_1*) hq, sh_out, out, s);
        launch_check("moe_experts_multi HIP dedup");
        return true;
    }
    // gate/up: moe_gate_up's kernel for the type, the (expert, token) blocks of a chunk side by side
    const dim3 ggu((unsigned) ((k + (sh ? 1 : 0)) * T), (unsigned) (n_ff / GU_ROWS));
    if (d.mt_dedup != 0 && win_dedup_shape(gu_type, d_type, T, k)) {
        // shared experts unpacked once (moe_gate_up_win_kernel / moe_down_win_kernel): the same bits per token
        switch (gu_type) {
#define GLMF_GUW(TT)             case TT: moe_gate_up_win_kernel<TT><<<ggu, GU_WARPS * 32, 0, s>>>(                 d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, n_ff_sh, sh_out); break;
            GLMF_GUW(16) GLMF_GUW(18) GLMF_GUW(22)
#undef GLMF_GUW
            default: return false;
        }
        const auto* HW = (const block_q8_1*) hq;
        const unsigned wthreads = (unsigned) (T * k * 32);
        if ((d_type == 22 || d_type == 18) && n_embd == 4096 && n_ff == 2048 && rdna3_expert_device(d_type == 22)) {
            // (the token path's shapes there: two rows a block, IQ2_S's grid read from global memory)
            if (d_type == 22)
                moe_down_win_kernel<22, 2, true><<<(unsigned) (n_embd / 2), wthreads, 0, s>>>(
                    d, k, n_embd, n_ff, down_off, HW, sh_out, out);
            else
                moe_down_win_kernel<18, 2, false><<<(unsigned) (n_embd / 2), wthreads, 0, s>>>(
                    d, k, n_embd, n_ff, down_off, HW, sh_out, out);
        } else {
            const unsigned blocks = (unsigned) (n_embd / DOWN_ROWS);
            switch (d_type) {
#define GLMF_DNW(TT)                 case TT: moe_down_win_kernel<TT, DOWN_ROWS, false><<<blocks, wthreads, 0, s>>>(                     d, k, n_embd, n_ff, down_off, HW, sh_out, out); break;
                GLMF_DNW(16) GLMF_DNW(18) GLMF_DNW(22)
#undef GLMF_DNW
                default: return false;
            }
        }
        launch_check("moe_experts_multi dedup");
        return true;
    }
    const bool tuned = (gu_type == 16 || (gu_type == 22 && gu22_tuned())) && (n_embd % 256 == 0) && (n_ff % 32 == 0) && rdna3_expert_device(true, gu_type == 22 && gu22_tuned());
    if (gu_type == 22) note_gu22(tuned, 1);
    if (tuned) {
        if (gu_type == 16)
            moe_gate_up_kernel<16, 16, true, false, false, true, false, 0, true><<<ggu, 16 * 32, 0, s>>>(
                d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, n_ff_sh, sh_out);
        else
            moe_gate_up_kernel<22, 16, true, false, false, true, false, 0, true><<<ggu, 16 * 32, 0, s>>>(
                d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, n_ff_sh, sh_out);
    } else {
        switch (gu_type) {
#define GLMF_GUM(TT) \
            case TT: moe_gate_up_kernel<TT, GU_WARPS, false, false, false, false, false, 0, true><<<ggu, GU_WARPS * 32, 0, s>>>( \
                d, kk, n_embd, n_ff, limit, X, H, SD, sh_type, SH, n_ff_sh, sh_out); break;
            GLMF_GUM(16) GLMF_GUM(18) GLMF_GUM(19) GLMF_GUM(23) GLMF_GUM(10) GLMF_GUM(11) GLMF_GUM(17) GLMF_GUM(22)
            GLMF_GUM(21) GLMF_GUM(29) GLMF_GUM(12) GLMF_GUM(13) GLMF_GUM(14)
#undef GLMF_GUM
            default: return false;
        }
    }
    // down: zero-idle-warp / dedup HIP kernel when supported (0-ULP exact), else fallback moe_down_kernel
    const auto* HC = (const block_q8_1*) hq;
    if (maya::kernels::glm_hip_down::moe_down_multi(d_type, d, k, n_embd, n_ff, down_off, HC, sh_out, out, s)) {
        launch_check("moe_experts_multi");
        return true;
    }
    if ((d_type == 22 || d_type == 18) && n_embd == 4096 && n_ff == 2048 && rdna3_expert_device(d_type == 22, d_type == 18)) {
        if (d_type == 22)
            moe_down_kernel<22, 2, true, true, true, false, true><<<(unsigned) (n_embd / 2 * T), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, HC, sh_out, out);
        else
            moe_down_kernel<18, 2, true, false, true, false, true><<<(unsigned) (n_embd / 2 * T), 256, 0, s>>>(
                d, k, n_embd, n_ff, down_off, HC, sh_out, out);
    } else {
        const unsigned blocks = (unsigned) (n_embd / DOWN_ROWS * T);
        switch (d_type) {
#define GLMF_DNM(TT) \
            case TT: moe_down_kernel<TT, DOWN_ROWS, false, false, false, false, true><<<blocks, 256, 0, s>>>( \
                d, k, n_embd, n_ff, down_off, HC, sh_out, out); break;
            GLMF_DNM(16) GLMF_DNM(18) GLMF_DNM(19) GLMF_DNM(23) GLMF_DNM(10) GLMF_DNM(11) GLMF_DNM(17) GLMF_DNM(22)
            GLMF_DNM(21) GLMF_DNM(29) GLMF_DNM(12) GLMF_DNM(13) GLMF_DNM(14)
#undef GLMF_DNM
            // (the gate/up launch already went: an unknown down type cannot happen with a known gate/up type -
            // moe_gate_up_kernel's and moe_down_kernel's lists are the same)
            default: return false;
        }
    }
    launch_check("moe_experts_multi");
    return true;
#else
    (void) gu_type, (void) d_type, (void) d_in, (void) k, (void) n_embd, (void) n_ff, (void) limit, (void) down_off;
    (void) xq, (void) hq, (void) sh_down, (void) sh_type, (void) sh_hq, (void) n_ff_sh, (void) sh_out, (void) out;
    (void) s;
    return false;
#endif
}

// ---------------------------------------------------------------- a verify window's experts, each once
namespace {
constexpr int kWinEnt = kMaxWinTokens * 8;

// the entries grouped by expert slot (in order of first appearance), each group's members in entry order (t * 8 + i)
// (the tables in shared memory: as locals they were a 2.6 KB stack a thread, which the driver reserves for every thread
// the device can hold - ~420 MB on a V100 - and a launch failed "out of memory" once the expert pool had the rest)
__dpct_inline__ void moe_win_group_kernel(const MAYA_GRID_CONSTANT MoeWin w) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &gp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    unsigned long long[kWinEnt]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &pp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kWinEnt]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &cnt =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &gof =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &fill =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt + 1]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    // the plan read by every thread at once (one thread's loads, one after another, took most of the kernel's time)
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < w.T * 8;
         e += item_ct1.get_local_range(2)) pp[e] = (e & 7) < w.k ? w.plan_ptr[e]
                                                                 : 0ull;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) != 0) return;
    int ng = 0;
#pragma unroll
    for (int t = 0; t < w.T; ++t)
        for (int i = 0; i < 8; ++i) {
            const int e = t * 8 + i;
            gof[e] = -1;
            const unsigned long long p = pp[e];
            if (p == 0ull) continue;
            int g = 0;
            while (g < ng && gp[g] != p) ++g;
            if (g == ng) {
                gp[ng] = p;
                cnt[ng++] = 0;
            }
            ++cnt[g];
            gof[e] = g;
        }
    fill[0] = 0;
#pragma unroll
    for (int g = 0; g < ng; ++g) {
        w.grp_ptr[g] = gp[g];
        w.grp_start[g] = fill[g];
        fill[g + 1] = fill[g] + cnt[g];
    }
    w.grp_start[ng] = fill[ng];
#pragma unroll
    for (int e = 0; e < w.T * 8; ++e)
        if (gof[e] >= 0) w.grp_ent[fill[gof[e]]++] = e;
    *w.n_groups = ng;
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void moe_win_group_kernel_wrapper(const MoeWin w) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class moe_win_group_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            moe_win_group_kernel(w);
        });
}

// moe_win_group_kernel's grouping with a thread an entry (MAYA_GLM_ROWS_SMALL): the same groups in the same order (by
// each plan's first entry), the same members in entry order - every array it writes, value for value
__dpct_inline__ void
moe_win_group_par_kernel(const MAYA_GRID_CONSTANT MoeWin w) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    unsigned long long[kWinEnt]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &first =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int e = item_ct1.get_local_id(2), ne = w.T * 8;
    unsigned long long p = 0ull;
    if (e < ne && (e & 7) < w.k) p = w.plan_ptr[e];
    sp[e] = p;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    int f = -1;   // the entry's group: its plan's first entry
    if (p != 0ull) {
        f = e;
#pragma unroll
        for (int j = 0; j < e; ++j)
            if (sp[j] == p) {
                f = j;
                break;
            }
    }
    first[e] = f;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (f >= 0) {
        int start = 0, pos = 0;   // the entries of the groups before this one; this one's members before it
#pragma unroll
        for (int j = 0; j < ne; ++j) start += first[j] >= 0 && first[j] < f;
#pragma unroll
        for (int j = 0; j < e; ++j) pos += first[j] == f;
        w.grp_ent[start + pos] = e;
        if (f == e) {
            int g = 0;
#pragma unroll
            for (int j = 0; j < e; ++j) g += first[j] == j;
            w.grp_ptr[g] = p;
            w.grp_start[g] = start;
        }
    }
    if (e == 0) {
        int ng = 0, tot = 0;
#pragma unroll
        for (int j = 0; j < ne; ++j) {
            ng += first[j] == j;
            tot += first[j] >= 0;
        }
        w.grp_start[ng] = tot;
        *w.n_groups = ng;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
void moe_win_group_par_kernel_wrapper(const MoeWin w) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.parallel_for<dpct_kernel_name<class moe_win_group_par_kernel_>>(
        nr, exp_props, [=](sycl::nd_item<3> item_ct1) {
            moe_win_group_par_kernel(w);
        });
}

// grid (n_ff / GU_ROWS, groups): a group's expert's gate / up rows of this chunk against each member's FFN input, the
// clamped swiglu into the member's h (moe_gate_up_kernel's rows, arithmetic and layout per member)
template <int TG>
__dpct_inline__ void
moe_win_gu_kernel(const MAYA_GRID_CONSTANT MoeWin w) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int g = item_ct1.get_group(1), chunk = item_ct1.get_group(2);
    if (g >= *w.n_groups) return;
    constexpr int NW = GU_WARPS;
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    auto &sg =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GU_ROWS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &su =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GU_ROWS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[TabWords<TG>::n > 0 ? TabWords<TG>::n : 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    load_tab<TG>(s_tab);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const size_t rb = rbytes<TG>(w.n_embd);
    const uint8_t* blob = (const uint8_t*) w.grp_ptr[g];
    constexpr int RPW = GU_ROWS / NW;
    const uint8_t* rows[2 * RPW];
#pragma unroll
    for (int j = 0; j < RPW; ++j) {
        const int r = chunk * GU_ROWS + warp * RPW + j;
        rows[j] = blob + (size_t) r * rb;
        rows[RPW + j] = blob + (size_t) w.n_ff * rb + (size_t) r * rb;
    }
    for (int m = w.grp_start[g]; m < w.grp_start[g + 1]; ++m) {
        const int e = w.grp_ent[m], t = e >> 3;
        const block_q8_1* xq = (const block_q8_1*) ((const uint8_t*) w.xq + (size_t) t * w.xq_stride);
        float s[2 * RPW];
        rows_dot<TG, 2 * RPW>(rows, xq, w.n_embd, lane, s_tab, s);
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < RPW; ++j) {
                sg[warp * RPW + j] = s[j];
                su[warp * RPW + j] = s[RPW + j];
            }
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (warp == 0) {
            const float gv = sycl::fmin(sg[lane], w.limit);
            const float u = sycl::fmin(sycl::fmax(su[lane], -w.limit), w.limit);
            q8_1_store_warp(
                (gv / (1.0f + sycl::native::exp(-gv))) * u,
                (block_q8_1 *)w.hq + (size_t)e * (w.n_ff / 32) + chunk, lane);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

// grid (n_embd / DOWN_ROWS, groups): a group's expert's down rows of this chunk against each member's h (a warp a
// member, moe_down_kernel's rows and arithmetic) into the member's partial rows
template <int TD>
__dpct_inline__ void
moe_win_down_kernel(const MAYA_GRID_CONSTANT MoeWin w) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int g = item_ct1.get_group(1);
    if (g >= *w.n_groups) return;
    constexpr int NR = DOWN_ROWS;
    auto &s_tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint32_t[TabWords<TD>::n > 0 ? TabWords<TD>::n : 1]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    load_tab<TD>(s_tab);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    const int r0 = item_ct1.get_group(2) * NR;
    const size_t drb = rbytes<TD>(w.n_ff);
    const uint8_t* blob = (const uint8_t*) w.grp_ptr[g];
    const uint8_t* rows[NR];
#pragma unroll
    for (int j = 0; j < NR; ++j) rows[j] = blob + w.down_off + (size_t) (r0 + j) * drb;
    for (int m = w.grp_start[g] + warp; m < w.grp_start[g + 1];
         m += (int)(item_ct1.get_local_range(2) >> 5)) {
        const int e = w.grp_ent[m];
        float s[NR];
        rows_dot<TD, NR>(rows,
                         (const block_q8_1 *)w.hq + (size_t)e * (w.n_ff / 32),
                         w.n_ff, lane, s_tab, s);
        if (lane == 0)
#pragma unroll
            for (int j = 0; j < NR; ++j) w.part[(size_t) e * w.n_embd + r0 + j] = s[j];
    }
}

// each token's output rows: its entries' partials in plan order, the host's disk answer, the shared expert (moe_down's
// combine)
__dpct_inline__ void moe_win_combine_kernel(const MAYA_GRID_CONSTANT MoeWin w) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const int r = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (r >= w.n_embd) return;
    float m = 0.0f;
    for (int i = 0; i < w.k; ++i) {
        const int e = t * 8 + i;
        const float p = w.plan_ptr[e] != 0ull ? w.part[(size_t) e * w.n_embd + r] : 0.0f;
        m += w.plan_w[e] * p;
    }
    if (w.cpu_flag[t]) m += w.cpu_part[(size_t) t * w.n_embd + r];
    w.out[(size_t) t * w.out_stride + r] = m + (w.sh_out != nullptr ? w.sh_out[(size_t) t * w.n_embd + r] : 0.0f);
}

}  // namespace

bool moe_win_experts(int gu_type, int d_type, const MoeWin &w,
                     dpct::queue_ptr s, bool par_group) {
    if (w.T < 1 || w.T > kMaxWinTokens || w.k > 8 || w.n_ff % GU_ROWS != 0 || w.n_embd % DOWN_ROWS != 0) return false;
    if (maya::gpuport::moe_win_experts(gu_type, d_type, w, s, par_group)) {
        launch_check("moe_win_experts");
        return true;
    }
    if (par_group) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class moe_win_group_par_kernel_d3e0d9>>(
            sycl::nd_range<3>(sycl::range(1, 1, kWinEnt),
                              sycl::range(1, 1, kWinEnt)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_win_group_par_kernel(w);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_win_group_kernel_5e1a14>>(
            sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_win_group_kernel(w);
            });
    }
    const int G = w.T * w.k;   // groups at most (the blocks past the real count return at once)
    const dpct::dim3 ggu((unsigned)(w.n_ff / GU_ROWS), (unsigned)G),
        gdn((unsigned)(w.n_embd / DOWN_ROWS), (unsigned)G);
    switch (gu_type) {
/* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
#define GLMF_WGU(T)                                                            \
    case T: {                                                                  \
        auto exp_props = sycl::ext::oneapi::experimental::properties{          \
            sycl::ext::oneapi::experimental::use_root_sync};                   \
        s->submit([&](sycl::handler &cgh) {                                    \
            const MoeWin w_ct0 = w;                                            \
            cgh.parallel_for<dpct_kernel_name<class moe_win_gu_kernel_2f1f8a,  \
                                              dpct_kernel_scalar<T>>>(         \
                sycl::nd_range<3>(ggu * sycl::range(1, 1, GU_WARPS * 32),      \
                                  sycl::range(1, 1, GU_WARPS * 32)),           \
                exp_props,                                                     \
                [=](sycl::nd_item<3> item_ct1)                                 \
                    [[sycl::reqd_sub_group_size(32)]] {                        \
                        moe_win_gu_kernel<T>(                                  \
                            w_ct0);                            \
                    });                                                        \
        });                                                                    \
    } break;
        GLMF_WGU(16) GLMF_WGU(18) GLMF_WGU(19) GLMF_WGU(23) GLMF_WGU(10) GLMF_WGU(11) GLMF_WGU(17) GLMF_WGU(22)
        GLMF_WGU(21) GLMF_WGU(29) GLMF_WGU(12) GLMF_WGU(13) GLMF_WGU(14) GLMF_WGU(8)
#undef GLMF_WGU
        default: return false;
    }
    switch (d_type) {
#define GLMF_WDN(T)                                                            \
    case T: {                                                                  \
        auto exp_props = sycl::ext::oneapi::experimental::properties{          \
            sycl::ext::oneapi::experimental::use_root_sync};                   \
        s->submit([&](sycl::handler &cgh) {                                    \
            const MoeWin w_ct0 = w;                                            \
            cgh.parallel_for<dpct_kernel_name<                                 \
                class moe_win_down_kernel_73812b, dpct_kernel_scalar<T>>>(     \
                sycl::nd_range<3>(gdn * sycl::range(1, 1, 256),                \
                                  sycl::range(1, 1, 256)),                     \
                exp_props,                                                     \
                [=](sycl::nd_item<3> item_ct1)                                 \
                    [[sycl::reqd_sub_group_size(32)]] {                        \
                        moe_win_down_kernel<T>(                                \
                            w_ct0);                            \
                    });                                                        \
        });                                                                    \
    } break;
        GLMF_WDN(16) GLMF_WDN(18) GLMF_WDN(19) GLMF_WDN(23) GLMF_WDN(10) GLMF_WDN(11) GLMF_WDN(17) GLMF_WDN(22)
        GLMF_WDN(21) GLMF_WDN(29) GLMF_WDN(12) GLMF_WDN(13) GLMF_WDN(14) GLMF_WDN(8)
#undef GLMF_WDN
        default: return false;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_win_combine_kernel_16ba54>>(
            sycl::nd_range<3>(sycl::range(1, (unsigned)w.T,
                                          (unsigned)((w.n_embd + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_win_combine_kernel(w);
            });
    }
    launch_check("moe_win_experts");
    return true;
}

// (a launch hook a capturing engine (ds4's graphs) installs; undefined - a null - without it: a plain launch.  The
//  kernel's argument travels by value; the hook takes its address and its size.  Installed through the setter below
//  rather than a weak symbol, so that both sides build on MSVC too (a weak symbol is GNU-only): the GLM engines that
//  never install it keep the null and launch as before)
namespace {
void (*glmf_launch_hook)(const void *kernel, dpct::dim3 grid, dpct::dim3 block,
                         size_t smem, dpct::queue_ptr s, const void *arg,
                         int bytes) = nullptr;
}  // namespace
// (ds4's kernels point the hook above at their journaling launch at start - a function a weak variable is not: this
//  setter's own body only stores the pointer, so the call at moe_win_group still goes through the stored bytes)
extern "C" void
glmf_install_launch_hook(void (*h)(const void *, dpct::dim3, dpct::dim3, size_t,
                                   dpct::queue_ptr, const void *, int)) {
    glmf_launch_hook = h;
}

void moe_win_group(const MoeWin &w, dpct::queue_ptr s, bool par) {
    if (glmf_launch_hook != nullptr) {
        const void* kp = nullptr;
        if (par) {
            auto k =
                dpct::wrapper_register(&moe_win_group_par_kernel_wrapper).get();
            std::memcpy(&kp, &k, sizeof kp);
        } else {
            auto k =
                dpct::wrapper_register(&moe_win_group_kernel_wrapper).get();
            std::memcpy(&kp, &k, sizeof kp);
        }
        glmf_launch_hook(kp, 1, par ? kWinEnt : 32, 0, s, &w, (int) sizeof(MoeWin));
    } else if (par) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class moe_win_group_par_kernel_851c90>>(
            sycl::nd_range<3>(sycl::range(1, 1, kWinEnt),
                              sycl::range(1, 1, kWinEnt)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_win_group_par_kernel(w);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class moe_win_group_kernel_de6d00>>(
            sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_win_group_kernel(w);
            });
    }
    launch_check("moe_win_group");
}

__dpct_inline__ void
moe_win_group_split_kernel(const MAYA_GRID_CONSTANT MoeWinSplit w) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &pp = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    unsigned long long[kWinEnt]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &fs = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kWinEnt]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &gp_r = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kWinEnt]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &gp_f = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kWinEnt]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &fptr = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        unsigned long long[kWinEnt]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &cnt_r =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &gof_r =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &fill_r =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt + 1]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &cnt_f =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &gof_f =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &fill_f =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt + 1]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int ne = w.T * 8;
    for (int e = item_ct1.get_local_id(2); e < ne;
         e += item_ct1.get_local_range(2)) {
        const bool on = (e & 7) < w.k;
        pp[e] = on ? w.plan_ptr[e] : 0ull;
        fs[e] = on ? w.fetch_src[e] : 0ull;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (item_ct1.get_local_id(2) != 0) return;
    int nf = 0;
    for (int e = 0; e < ne; ++e) {
        if (fs[e] != 0ull && pp[e] != 0ull) {
            const unsigned long long p = pp[e];
            int j = 0;
            while (j < nf && fptr[j] != p) ++j;
            if (j == nf) fptr[nf++] = p;
        }
    }
    int ng_r = 0, ng_f = 0;
    for (int e = 0; e < ne; ++e) {
        gof_r[e] = -1;
        gof_f[e] = -1;
        const unsigned long long p = pp[e];
        if (p == 0ull) continue;
        bool is_fet = false;
#pragma unroll
        for (int j = 0; j < nf; ++j)
            if (fptr[j] == p) { is_fet = true; break; }
        if (is_fet) {
            int g = 0;
            while (g < ng_f && gp_f[g] != p) ++g;
            if (g == ng_f) { gp_f[ng_f] = p; cnt_f[ng_f++] = 0; }
            ++cnt_f[g];
            gof_f[e] = g;
        } else {
            int g = 0;
            while (g < ng_r && gp_r[g] != p) ++g;
            if (g == ng_r) { gp_r[ng_r] = p; cnt_r[ng_r++] = 0; }
            ++cnt_r[g];
            gof_r[e] = g;
        }
    }
    fill_r[0] = 0;
#pragma unroll
    for (int g = 0; g < ng_r; ++g) {
        w.grp_ptr_res[g] = gp_r[g];
        w.grp_start_res[g] = fill_r[g];
        fill_r[g + 1] = fill_r[g] + cnt_r[g];
    }
    w.grp_start_res[ng_r] = fill_r[ng_r];
#pragma unroll
    for (int e = 0; e < ne; ++e)
        if (gof_r[e] >= 0) w.grp_ent_res[fill_r[gof_r[e]]++] = e;
    *w.n_groups_res = ng_r;

    fill_f[0] = 0;
#pragma unroll
    for (int g = 0; g < ng_f; ++g) {
        w.grp_ptr_fet[g] = gp_f[g];
        w.grp_start_fet[g] = fill_f[g];
        fill_f[g + 1] = fill_f[g] + cnt_f[g];
    }
    w.grp_start_fet[ng_f] = fill_f[ng_f];
#pragma unroll
    for (int e = 0; e < ne; ++e)
        if (gof_f[e] >= 0) w.grp_ent_fet[fill_f[gof_f[e]]++] = e;
    *w.n_groups_fet = ng_f;
}

void moe_win_group_split(const MoeWinSplit &w, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<
            dpct_kernel_name<class moe_win_group_split_kernel_4161aa>>(
            sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                moe_win_group_split_kernel(w);
            });
    }
    launch_check("moe_win_group_split");
}

namespace {
__dpct_inline__ void tab_update_kernel(unsigned long long *tab, const int *keys,
                                       const unsigned long long *vals, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) tab[keys[i]] = vals[i];
}
}  // namespace

void tab_update(unsigned long long *tab, const int *keys,
                const unsigned long long *vals, int n, dpct::queue_ptr s) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class tab_update_kernel_924154>>(
            sycl::nd_range<3>(sycl::range(1, 1, (n + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                tab_update_kernel(tab, keys, vals, n);
            });
    }
    launch_check("tab_update");
}

void mtp_in(const float *emb, const float *h, const float *enorm,
            const float *hnorm, float eps, int n, void *cat_q8_1,
            dpct::queue_ptr s) {
    if (n <= 0 || n > kMaxEmbd || n % 32 != 0) {
        shape_refused("mtp_in", n);
        return;
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    if (n <= 4096) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class mtp_in_kernel_f2c65c,
                                         dpct_kernel_scalar<4>>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mtp_in_kernel<4>(emb, h, enorm, hnorm, eps, n,
                                 (block_q8_1 *)cat_q8_1);
            });
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class mtp_in_kernel_8889be,
                                         dpct_kernel_scalar<8>>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                mtp_in_kernel<8>(emb, h, enorm, hnorm, eps, n,
                                 (block_q8_1 *)cat_q8_1);
            });
    }
    launch_check("mtp_in");
}

void rms_q8(float *h, const float *add, const float *w, float eps, int n,
            float *x, void *xq, dpct::queue_ptr s) {
    if (n <= 0 || n > kMaxEmbd || n % 32 != 0) {
        shape_refused("rms_q8", n);
        return;
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    if (n <= 4096) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class rms_q8_kernel_116a58,
                                         dpct_kernel_scalar<4>>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                rms_q8_kernel<4>(h, add, w, eps, n, x, (block_q8_1 *)xq);
            });
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class rms_q8_kernel_b1555f,
                                         dpct_kernel_scalar<8>>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                rms_q8_kernel<8>(h, add, w, eps, n, x, (block_q8_1 *)xq);
            });
    }
    launch_check("rms_q8");
}

void set_skip(const int* flag) {
    g_skip = flag;
    exl3::set_skip(flag);   // (the EXL3 weights' kernels: the same flag)
}

void skip_gate(const volatile int *host_from, int t, int *flag,
               dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class skip_gate_kernel_7775dc>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                skip_gate_kernel(host_from, t, flag);
            });
    }
    launch_check("skip_gate");
}

__dpct_inline__ void prov_tag_kernel(int *prov, int serial) {
    prov[0] = serial;
}

// one thread a (token, layer) entry: the cancelled tokens' spares back (a claim's key was not resident before it - the
// route only claims for a key whose entry is 0 - and no two claims share a key or a spare, so the entries are
// independent), the kept tokens' deferred counts added (atomically: two entries may count one key)
__dpct_inline__ void prov_commit_kernel(const int *prov, int serial, int T,
                                        int keep, int l0, int l1,
                                        unsigned long long *tab, int n_keys,
                                        unsigned int *dcnt) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int nl = l1 - l0;
    const int r = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (nl <= 0 || r >= (T - 1) * nl) return;
    const int t = 1 + r / nl, il = l0 + r % nl;
    const ProvLog* e = (const ProvLog*) ((const char*) prov + kProvHead) + ((size_t) t * (size_t) prov[1] + (size_t) il);
    if (e->stamp != serial) return;
    if (t >= keep) {
        unsigned long long* sp = tab + 2 * (size_t) n_keys;
#pragma unroll
        for (int i = 0; i < e->n_pf && i < 8; ++i) {
            tab[e->pf_key[i]] = 0ull;
            sp[(size_t) (il + 1) * kSpares + e->pf_sp[i]] = e->pf_ptr[i];
        }
#pragma unroll
        for (int i = 0; i < e->n_pr && i < 8; ++i) {
            tab[e->pr_key[i]] = 0ull;
            sp[(size_t) il * kSpares + e->pr_sp[i]] = e->pr_ptr[i];
        }
    } else if (dcnt != nullptr) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (e->cnt[i] >= 0) dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(dcnt + e->cnt[i],
                                                            1u);
    }
}

void prov_tag(int *prov, int serial, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class prov_tag_kernel_8e0a24>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                prov_tag_kernel(prov, serial);
            });
    }
    launch_check("prov_tag");
}

void prov_commit(int *prov, int serial, int T, int keep, int l0, int l1,
                 unsigned long long *tab, int n_keys, unsigned int *dcnt,
                 dpct::queue_ptr s) {
    const int n = (T - 1) * (l1 - l0);
    if (prov == nullptr || n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class prov_commit_kernel_46c203>>(
            sycl::nd_range<3>(sycl::range(1, 1, (n + 127) / 128) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                prov_commit_kernel(prov, serial, T, keep, l0, l1, tab, n_keys,
                                   dcnt);
            });
    }
    launch_check("prov_commit");
}

void embed_tok(const void *table, int type, int n_rows, const int *tok,
               int n_embd, float *out, dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class embed_tok_kernel_699207>>(
            sycl::nd_range<3>(sycl::range(1, 1, (n_embd + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                embed_tok_kernel(table, type, n_rows, tok, n_embd, out);
            });
    }
    launch_check("embed_tok");
}

void argmax(const float *x, int n, int *out, dpct::queue_ptr s, const int *map,
            int map_from) {
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        g_argmax_nonfinite.init(*s);

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto g_argmax_nonfinite_ptr_ct1 = g_argmax_nonfinite.get_ptr();

            cgh.parallel_for<dpct_kernel_name<class argmax_kernel_741e0a>>(
                sycl::nd_range<3>(sycl::range(1, 1, 1024),
                                  sycl::range(1, 1, 1024)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        argmax_kernel(x, n, out, map, map_from,
                                      *g_argmax_nonfinite_ptr_ct1);
                    });
        });
    }
    launch_check("argmax");
}

unsigned argmax_nonfinite() try {
    unsigned n = 0;
    if (DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                             .memcpy(&n, g_argmax_nonfinite.get_ptr(), sizeof n)
                             .wait()) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        return 0;
    }
    return n;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// argmax_kernel's pick with its value: out[0] the index (0x7fffffff: none finite), out[1] the value's bits
/* DPCT1110: The total declared local variable size in device function argmax_pair_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void argmax_pair_kernel(const float *__restrict__ x, int n,
                                        int *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &si = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float best = -INFINITY;
    int bi = 0x7fffffff;
    const auto take = [&](float v, int i) {
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = i;
        }
    };
    // (argmax_kernel's loads: float4, four in flight a thread)
    const int B = (int)item_ct1.get_local_range(2);
    int tail = 0;
    if ((((uintptr_t) x) & 15u) == 0) {
        const sycl::float4 *x4 = (const sycl::float4 *)x;
        const int n4 = n >> 2;
        int i = item_ct1.get_local_id(2);
        for (; i + 3 * B < n4; i += 4 * B) {
            sycl::float4 a[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) a[u] = x4[i + u * B];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int b = 4 * (i + u * B);
                take(a[u].x(), b);
                take(a[u].y(), b + 1);
                take(a[u].z(), b + 2);
                take(a[u].w(), b + 3);
            }
        }
        for (; i < n4; i += B) {
            const sycl::float4 a = x4[i];
            take(a.x(), 4 * i);
            take(a.y(), 4 * i + 1);
            take(a.z(), 4 * i + 2);
            take(a.w(), 4 * i + 3);
        }
        tail = 4 * n4;
    }
#pragma unroll
    for (int i = tail + item_ct1.get_local_id(2); i < n; i += B) take(x[i], i);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        const float ov = dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            best, o);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        const int oi = dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), bi,
            o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    const int lane = item_ct1.get_local_id(2) & 31,
              w = item_ct1.get_local_id(2) >> 5;
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int i = 1; i < (int)(item_ct1.get_local_range(2) >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        out[0] = bi;
        out[1] = sycl::bit_cast<int>(best);
    }
}

// the pick over two halves' argmax_pair results (b's indices from c0 on): b only when strictly greater - the whole
// row's argmax, ties to the lower index
__dpct_inline__ void argmax_join_kernel(const int *__restrict__ a,
                                        const int *__restrict__ b, int c0,
                                        int *__restrict__ out) {
    const bool bv = b[0] != 0x7fffffff, av = a[0] != 0x7fffffff;
    *out =
        bv && (!av || sycl::bit_cast<float>(b[1]) > sycl::bit_cast<float>(a[1]))
            ? c0 + b[0]
            : a[0];
}

void argmax_pair(const float *x, int n, int *out, dpct::queue_ptr s) {
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class argmax_pair_kernel_4524a3>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1024), sycl::range(1, 1, 1024)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                argmax_pair_kernel(x, n, out);
            });
    }
    launch_check("argmax_pair");
}

void argmax_join(const int *a, const int *b, int c0, int *out,
                 dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class argmax_join_kernel_2afda4>>(
            sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                argmax_join_kernel(a, b, c0, out);
            });
    }
    launch_check("argmax_join");
}

}  // namespace maya::kernels::glmf
