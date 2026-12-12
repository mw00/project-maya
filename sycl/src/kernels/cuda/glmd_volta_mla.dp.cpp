// src/kernels/cuda/glmd_volta_mla.cu - glm-dsa B10.2 fused sparse-gather MLA decode for sm_70 and the B10.7 native
// headwise GEMV (W_kb / W_vb in BF16 or Q8_0).  See include/maya/kernels/glmd_volta.hpp for the algorithm;
// glmd::vtwin::mla_fused (src/core/glm_dsa_cpu_volta_twin.cpp) is the same algorithm on the host.
//
// WMMA on Volta: m16n16k16 with FP16 inputs and FP32 accumulators.  The accumulator fragment's element-to-row map
// is not documented, so the kernel reads it once (load_matrix_sync of a matrix whose entries are their row index)
// and rescales O rows through it; the k-quarter partial sums of S are combined element-wise through shared memory,
// which is valid because every warp's fragment uses the same lane/element map.
//
// HIP builds compile the headwise GEMV (portable) and leave the fused attention out (nvcuda::wmma: GLMD_WMMA,
// glmd_arch.cuh, is 0 there, and the fused attention's kernels are not built): there fused_mla_enabled() is false,
// mla_fused() refuses and mla_auto() runs mla2.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/core/glm_env.hpp"
#include "maya/kernels/glmd_volta.hpp"

#include "glmd_arch.dp.hpp" // MAYA_GRID_CONSTANT, GLMD_WMMA (Pascal pass)

#if GLMD_WMMA
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace glmd {
namespace {

#if GLMD_WMMA

#endif

std::atomic<int> g_errors{0};

void refuse(const char* what) {
    g_errors.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "glmd_volta %s: shape refused\n", what);
}
bool launch_check(const char* what) {
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    if (e == 0) return true;
    g_errors.fetch_add(1, std::memory_order_relaxed);
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    std::fprintf(stderr, "glmd_volta %s: %s\n", what,
                 maya::gpuport::error_name(e));
    return false;
}

__dpct_inline__ float warp_sum(float v) {
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
}
__dpct_inline__ float warp_max(float v) {
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(
        v, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, o));
    return v;
}
__dpct_inline__ void q8_1_store_warp(float v, Q81 *dst, int lane) {
    const float amax = warp_max(sycl::fabs(v));
    const float sum = warp_sum(v);
    const float d = sycl::fmin(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f
                         ? 0
                         : (int8_t)sycl::fmax(
                               -127.0f, sycl::fmin(127.0f, sycl::round(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) {
        dst->d = sycl::bit_cast<unsigned short, sycl::half>(
            sycl::vec<float, 1>(d)
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0]);
        dst->s = sycl::bit_cast<unsigned short, sycl::half>(
            sycl::vec<float, 1>(
                sycl::fmax(-65504.0f, sycl::fmin(65504.0f, sum)))
                .convert<sycl::half, sycl::rounding_mode::automatic>()[0]);
    }
}
__dpct_inline__ sycl::half half_sat(float v) {
    return sycl::vec<float, 1>(sycl::fmax(-65504.0f, sycl::fmin(65504.0f, v)))
        .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

// ---------------------------------------------------------------- headwise GEMV (BF16 / Q8_0)
// one row against x (K floats, 16-B aligned): lane-strided groups, then the butterfly (the twin's lane_tree)
template <int WT>
/* DPCT1110: The total declared local variable size in device function head_row_dot exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ float head_row_dot(const void *W, size_t row,
                                   const float *__restrict__ x, int K,
                                   int lane) {
    float s = 0.0f;
    if constexpr (WT == kWTypeBF16) {
        const sycl::uint4 *r8 =
            (const sycl::uint4 *)((const uint16_t *)W + row * (size_t)K);
        const sycl::float4 *x4 = (const sycl::float4 *)x;
        for (int k = lane; k < K / 8; k += 32) {
            const sycl::uint4 w = r8[k];
            const sycl::float4 a = x4[2 * k], b = x4[2 * k + 1];
            float acc = sycl::bit_cast<float>(w.x() << 16) * a.x();
            acc += sycl::bit_cast<float>(w.x() & 0xffff0000u) * a.y();
            acc += sycl::bit_cast<float>(w.y() << 16) * a.z();
            acc += sycl::bit_cast<float>(w.y() & 0xffff0000u) * a.w();
            acc += sycl::bit_cast<float>(w.z() << 16) * b.x();
            acc += sycl::bit_cast<float>(w.z() & 0xffff0000u) * b.y();
            acc += sycl::bit_cast<float>(w.w() << 16) * b.z();
            acc += sycl::bit_cast<float>(w.w() & 0xffff0000u) * b.w();
            s += acc;
        }
    } else {
        const uint8_t* r = (const uint8_t*) W + row * (size_t) (K / 32) * 34;
        const sycl::float4 *x4 = (const sycl::float4 *)x;
        for (int k = lane; k < K / 4; k += 32) {
            const uint8_t* blk = r + (size_t) (k >> 3) * 34;
            const float d =
                sycl::vec<sycl::half, 1>(*(const sycl::half *)blk)
                    .convert<float, sycl::rounding_mode::automatic>()[0];
            const uint16_t* q16 = (const uint16_t*) (blk + 2 + 4 * (k & 7));   // 2-byte aligned (34-byte blocks)
            const uint32_t qq = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);
            const sycl::float4 a = x4[k];
            float acc = (float)(int8_t)(qq & 0xff) * a.x();
            acc += (float)(int8_t)((qq >> 8) & 0xff) * a.y();
            acc += (float)(int8_t)((qq >> 16) & 0xff) * a.z();
            acc += (float)(int8_t)(qq >> 24) * a.w();
            s += d * acc;
        }
    }
    return warp_sum(s);
}

// out[h * R + r] (f32), out_h[h * out_h_stride + r] (FP16, saturated), q8 (q8_1 blocks of the f32 values); 32 rows
// per block (4 per warp), R % 32 == 0 so a block never straddles heads.  Blocks past the n_head * R / 32 main
// blocks fill the rest of the FP16 Q tile (tail): rows h < n_head get their rotated q_pe at [R, R + n_rot), rows
// n_head <= h < kFusedHeads are zero.
struct HwArgs {
    const void* W;
    const float* in;
    int R, K, in_stride, n_head;
    float* out;
    sycl::half *out_h;
    int out_h_stride;
    Q81* q8;
    // tail (out_h only)
    const float* q;
    int q_stride, q_pe_off, n_rot;
};
template <int WT>
__dpct_inline__ void headwise_kernel(const MAYA_GRID_CONSTANT HwArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lane = item_ct1.get_local_id(2) & 31,
              warp = item_ct1.get_local_id(2) >> 5;
    const int n_main = a.n_head * a.R / 32;
    if ((int)item_ct1.get_group(2) >=
        n_main) { // the Q tile's tail: one block per head row of the tile
        const int h = item_ct1.get_group(2) - n_main;
        sycl::half *row = a.out_h + (size_t)h * a.out_h_stride;
        if (h < a.n_head) {
#pragma unroll
            for (int j = item_ct1.get_local_id(2); j < a.n_rot;
                 j += item_ct1.get_local_range(2))
                row[a.R + j] = half_sat(a.q[(size_t) a.q_stride * h + a.q_pe_off + j]);
        } else {
#pragma unroll
            for (int j = item_ct1.get_local_id(2); j < a.R + a.n_rot;
                 j += item_ct1.get_local_range(2)) row[j] =
                sycl::vec<float, 1>(0.0f)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
        }
        return;
    }
    const int row0 = item_ct1.get_group(2) * 32;
    const int h = row0 / a.R;
    const float* x = a.in + (size_t) h * a.in_stride;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + warp * 4 + j;
        const float s = head_row_dot<WT>(a.W, (size_t) row, x, a.K, lane);
        if (lane == 0) s_o[warp * 4 + j] = s;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (warp == 0) {
        const float v = s_o[lane];
        const int row = row0 + lane;
        if (a.out) a.out[row] = v;
        if (a.out_h) a.out_h[(size_t) h * a.out_h_stride + (row - h * a.R)] = half_sat(v);
        if (a.q8) q8_1_store_warp(v, a.q8 + row0 / 32, lane);
    }
}

bool launch_headwise(const HwArgs &a, int w_type, int extra_blocks,
                     dpct::queue_ptr s) {
    const int blocks = a.n_head * a.R / 32 + extra_blocks;
    if (w_type == kWTypeQ8_0)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class headwise_kernel_5e1df6,
                                         dpct_kernel_scalar<kWTypeQ8_0>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                headwise_kernel<kWTypeQ8_0>(a);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->parallel_for<dpct_kernel_name<class headwise_kernel_a844b3,
                                         dpct_kernel_scalar<kWTypeBF16>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                headwise_kernel<kWTypeBF16>(a);
            });
    }
    return launch_check("headwise");
}

#if !defined(MAYA_USE_HIP)   // (the fused attention is nvcuda::wmma, CUDA builds only: HIP runs mla2)
// ---------------------------------------------------------------- the fused attention
#if GLMD_WMMA
/* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
using FragAcc = dpct::experimental::matrix::joint_matrix<
    dpct::experimental::matrix::accumulator, 16, 16, 16, float>;
/* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
using FragA = dpct::experimental::matrix::joint_matrix<
    dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
    dpct::experimental::matrix::row_major>;
/* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
using FragBc = dpct::experimental::matrix::joint_matrix<
    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
    dpct::experimental::matrix::col_major>;
/* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
using FragBr = dpct::experimental::matrix::joint_matrix<
    dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
    dpct::experimental::matrix::row_major>;
static_assert(FragAcc::num_elements == 8, "the row map packs 8 accumulator elements of 4 bits");
#endif

template <int R>
/* DPCT1110: The total declared local variable size in device function fused_attn_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void fused_attn_kernel(
    const sycl::half *__restrict__ Qg, const void *__restrict__ lat, int lat_q8,
    const uint16_t *__restrict__ k_pe, const int *__restrict__ cells, int n_sel,
    int cps, float scale, float *__restrict__ part_o,
    float *__restrict__ part_ml, uint8_t *dpct_local) {
#if !GLMD_WMMA
    /* unreachable on SYCL: the launcher refuses this device */   // Pascal (no tensor cores): MAYA_GLMD_FUSED_MLA=1 there stops loudly instead of computing nothing
#else
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int L = kFusedLora, K = L + R, LDK = K + 8, KS = K / 16,
                  HP = kFusedHeads, SUB = kFusedSub;
    constexpr int VPC = K / 8;   // uint4 per staged cell
    auto smem_raw = (unsigned char *)dpct_local;
    sycl::half *sQ = (sycl::half *)smem_raw;  // HP x LDK
    sycl::half *sL = sQ + HP * LDK;           // SUB x LDK
    float* sS = (float*) (sL + SUB * LDK);    // HP x SUB scores (the k-quarter slots, then S, then P as FP16)
    sycl::half *sP = (sycl::half *)sS;
    auto &s_alpha =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HP]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cell =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[SUB]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int mt = warp & 3, grp = warp >> 2;
    const int c0 = item_ct1.get_group(2) * cps, c1 = sycl::min(n_sel, c0 + cps);

    // the accumulator row map: element i of this lane's fragment lies in row (rowmap >> 4i) & 15
#pragma unroll
    for (int i = tid; i < 256; i += item_ct1.get_local_range(2))
        sS[i] = (float)(i >> 4);
    for (int i = tid; i < HP * VPC;
         i += item_ct1.get_local_range(2)) { // the Q tile
        const int h = i / VPC, j = i - h * VPC;
        *(sycl::uint4 *)(sQ + h * LDK + 8 * j) = ((const sycl::uint4 *)Qg)[i];
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    unsigned rowmap = 0;
    {
        FragAcc f;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
            sycl::ext::oneapi::this_work_item::get_sub_group(), f.get(),
            sycl::address_space_cast<sycl::access::address_space::generic_space,
                                     sycl::access::decorated::no, const float>(
                sS),
            16, sycl::ext::oneapi::experimental::matrix::layout::row_major);
#pragma unroll
        for (int i = 0; i < 8; ++i) rowmap |= ((unsigned) f.x[i] & 15u) << (4 * i);
    }
    FragAcc o[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), o[nt].get(),
            0.0f);
    float m = -INFINITY, l = 0.0f;   // the softmax state of head tid >> 3 (8 identical copies)
    const int sh = tid >> 3, sj = tid & 7;

    for (int st = c0; st < c1; st += SUB) {
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier(); // the previous sub-tile's readers of sL / sP /
                            // s_alpha (and the row map read) are done
        if (tid < SUB) s_cell[tid] = st + tid < c1 ? cells[st + tid] : -1;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        for (int i = tid; i < SUB * VPC; i += item_ct1.get_local_range(2)) {
            const int s = i / VPC, j = i - s * VPC;
            const int cell = s_cell[s];
            sycl::uint4 v = sycl::uint4(0u, 0u, 0u, 0u);
            if (cell >= 0) {
                if (j < L / 8) {
                    if (!lat_q8) {
                        v = ((const sycl::uint4 *)
                                 lat)[(size_t)cell * (L / 8) + j];
                    } else {
                        const uint8_t* rec = (const uint8_t*) lat + (size_t) cell * (L + L / 16);
                        const sycl::uint2 c8 =
                            *(const sycl::uint2 *)(rec + 8 * j);
                        const float d =
                            sycl::vec<sycl::half, 1>(
                                ((const sycl::half *)(rec + L))[(8 * j) >> 5])
                                .convert<float,
                                         sycl::rounding_mode::automatic>()[0];
                        sycl::half hv[8];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            hv[e] =
                                sycl::vec<float, 1>(
                                    (float)(int8_t)((c8.x() >> (8 * e)) &
                                                    0xff) *
                                    d)
                                    .convert<
                                        sycl::half,
                                        sycl::rounding_mode::automatic>()[0];
                            hv[4 + e] =
                                sycl::vec<float, 1>(
                                    (float)(int8_t)((c8.y() >> (8 * e)) &
                                                    0xff) *
                                    d)
                                    .convert<
                                        sycl::half,
                                        sycl::rounding_mode::automatic>()[0];
                        }
                        v = *(const sycl::uint4 *)hv;
                    }
                } else {
                    v = ((const sycl::uint4 *)
                             k_pe)[(size_t)cell * (R / 8) + (j - L / 8)];
                }
            }
            *(sycl::uint4 *)(sL + s * LDK + 8 * j) = v;
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        // S partial of (head tile mt, k-quarter grp)
        FragAcc sacc;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), sacc.get(),
            0.0f);
        for (int k = grp * KS / 4; k < (grp + 1) * KS / 4; ++k) {
            FragA fa;
            FragBc fb;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), fa.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(
                    sQ + mt * 16 * LDK + k * 16),
                LDK);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), fb.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(sL + k * 16),
                LDK);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                sycl::ext::oneapi::this_work_item::get_sub_group(), sacc.get(),
                fa.get(), fb.get(), sacc.get());
        }
        // S = p0 + (p1 + (p2 + p3)), element-wise through the slot of head tile mt
        float* slot = sS + mt * 256 + lane * 8;
        if (grp == 3) {
#pragma unroll
            for (int i = 0; i < 8; ++i) slot[i] = sacc.x[i];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (grp == 2) {
#pragma unroll
            for (int i = 0; i < 8; ++i) slot[i] = sacc.x[i] + slot[i];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (grp == 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) slot[i] = sacc.x[i] + slot[i];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        if (grp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sacc.x[i] = sacc.x[i] + slot[i];
            sycl::group_barrier(
                sycl::ext::oneapi::this_work_item::get_sub_group());
            sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                sycl::ext::oneapi::this_work_item::get_sub_group(), sacc.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, float>(sS + mt * 256),
                16, sycl::ext::oneapi::experimental::matrix::layout::row_major);
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        // online softmax: thread (sh, sj) takes cells 2 sj, 2 sj + 1 of head sh
        {
            const bool v0 = s_cell[2 * sj] >= 0, v1 = s_cell[2 * sj + 1] >= 0;
            const float x0 = v0 ? sS[sh * SUB + 2 * sj] * scale : -INFINITY;
            const float x1 = v1 ? sS[sh * SUB + 2 * sj + 1] * scale : -INFINITY;
            float tmax = sycl::fmax(x0, x1);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            tmax = sycl::fmax(
                tmax, dpct::experimental::permute_sub_group_by_xor(
                          0xffffffffu,
                          sycl::ext::oneapi::this_work_item::get_sub_group(),
                          tmax, 1));
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            tmax = sycl::fmax(
                tmax, dpct::experimental::permute_sub_group_by_xor(
                          0xffffffffu,
                          sycl::ext::oneapi::this_work_item::get_sub_group(),
                          tmax, 2));
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            tmax = sycl::fmax(
                tmax, dpct::experimental::permute_sub_group_by_xor(
                          0xffffffffu,
                          sycl::ext::oneapi::this_work_item::get_sub_group(),
                          tmax, 4));
            const float mn = sycl::fmax(m, tmax);
            float al, p0, p1;
            if (mn == -INFINITY) {
                al = 1.0f;
                p0 = p1 = 0.0f;
            } else {
                al = m == -INFINITY ? 0.0f : sycl::native::exp(m - mn);
                p0 = v0 ? sycl::vec<sycl::half, 1>(
                              sycl::vec<float, 1>(sycl::native::exp(x0 - mn))
                                  .convert<sycl::half,
                                           sycl::rounding_mode::automatic>()[0])
                              .convert<float,
                                       sycl::rounding_mode::automatic>()[0]
                        : 0.0f;
                p1 = v1 ? sycl::vec<sycl::half, 1>(
                              sycl::vec<float, 1>(sycl::native::exp(x1 - mn))
                                  .convert<sycl::half,
                                           sycl::rounding_mode::automatic>()[0])
                              .convert<float,
                                       sycl::rounding_mode::automatic>()[0]
                        : 0.0f;
            }
            float ts = p0 + p1;
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            ts += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                ts, 1);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            ts += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                ts, 2);
            /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            ts += dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                ts, 4);
            l = l * al + ts;
            m = mn;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier(); // every S read before P overwrites it
            sP[sh * SUB + 2 * sj] =
                sycl::vec<float, 1>(p0)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
            sP[sh * SUB + 2 * sj + 1] =
                sycl::vec<float, 1>(p1)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
            if (sj == 0) s_alpha[sh] = al;
            /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
            /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
            item_ct1.barrier();
        }
        // O = alpha . O + P . L_ckv over this warp's 8 column tiles
        {
            FragA fa;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), fa.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(
                    sP + mt * 16 * SUB),
                SUB);
            float al[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) al[i] = s_alpha[mt * 16 + ((rowmap >> (4 * i)) & 15u)];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o[nt].x[i] *= al[i];
                FragBr fb;
                sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    fb.get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, const sycl::half>(
                        sL + grp * 128 + nt * 16),
                    LDK);
                sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    o[nt].get(), fa.get(), fb.get(), o[nt].get());
            }
        }
    }
    float *po =
        part_o + ((size_t)item_ct1.get_group(2) * HP + mt * 16) * L + grp * 128;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
            sycl::ext::oneapi::this_work_item::get_sub_group(), o[nt].get(),
            sycl::address_space_cast<sycl::access::address_space::generic_space,
                                     sycl::access::decorated::no, float>(
                po + nt * 16),
            L, sycl::ext::oneapi::experimental::matrix::layout::row_major);
    if (sj == 0) {
        part_ml[((size_t)item_ct1.get_group(2) * HP + sh) * 2] = m;
        part_ml[((size_t)item_ct1.get_group(2) * HP + sh) * 2 + 1] = l;
    }
#endif
}

// ctx[h] = sum_b exp(m_b - M) O_b / sum_b exp(m_b - M) l_b (mla2_combine_kernel's arithmetic)
__dpct_inline__ void fused_combine_kernel(const float *__restrict__ part_o,
                                          const float *__restrict__ part_ml,
                                          int ns, float *__restrict__ ctx) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int L = kFusedLora, HP = kFusedHeads;
    const int h = item_ct1.get_group(2);
    float M = -INFINITY;
#pragma unroll
    for (int b = 0; b < ns; ++b)
        M = sycl::fmax(M, part_ml[((size_t)b * HP + h) * 2]);
    float Ls = 0.0f;
    for (int b = 0; b < ns; ++b) {
        const float mb = part_ml[((size_t) b * HP + h) * 2];
        if (mb != -INFINITY) Ls +=
            sycl::native::exp(mb - M) * part_ml[((size_t)b * HP + h) * 2 + 1];
    }
    const float inv = Ls > 0.0f ? 1.0f / Ls : 0.0f;
    for (int c = item_ct1.get_local_id(2); c < L;
         c += item_ct1.get_local_range(2)) {
        float acc = 0.0f;
        for (int b = 0; b < ns; ++b) {
            const float mb = part_ml[((size_t) b * HP + h) * 2];
            if (mb != -INFINITY) acc += sycl::native::exp(mb - M) *
                                        part_o[((size_t)b * HP + h) * L + c];
        }
        ctx[(size_t) h * L + c] = acc * inv;
    }
}
#endif  // !MAYA_USE_HIP (the fused attention)

// an on/off switch, default off ("auto" counts as on here: these dispatchers have no auto rule of their own)
bool env_on(const char* name) { return maya::glmenv::env_switch(name, maya::glmenv::kOff, true) != maya::glmenv::kOff; }

#if !defined(MAYA_USE_HIP)
// the attention kernel's dynamic shared memory above 48 KB, set once per device and instantiation
template <int R> bool fused_smem_attr() try {
    static std::atomic<unsigned> done{0};
    int dev = 0;
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 ||
        dev >= 32) return false;
    if (done.load(std::memory_order_acquire) & (1u << dev)) return true;
    /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
    if (0 != 0)
        return false;
    done.fetch_or(1u << dev, std::memory_order_acq_rel);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
#endif

}  // namespace

int volta_idx_launch_errors();   // glmd_volta_idx.cu
int volta_launch_errors() { return g_errors.load(std::memory_order_relaxed) + volta_idx_launch_errors(); }

bool fused_mla_enabled() {
#if defined(MAYA_USE_HIP)
    return false;   // the fused attention is a WMMA kernel of CUDA builds; mla_auto runs mla2 here
#else
    static const bool on = env_on("MAYA_GLMD_FUSED_MLA");
    return on;
#endif
}

int fused_split_default() {
    static const int n = [] {
        const long long x = maya::glmenv::env_int("MAYA_GLMD_FUSED_SPLIT", 0);
        return x > 0 ? (int) std::min<long long>(x, 1 << 20) : kFusedSplitDefault;
    }();
    return n;
}

bool headwise(const void* W, int w_type, const float* in, int n_head, int R, int K, int in_stride, float* out,
              void* q8, void* stream) {
    if (!W || !in || n_head <= 0 || R <= 0 || R % 32 || K <= 0 || in_stride % 4 || (!out && !q8) ||
        head_row_bytes(w_type, K) == 0 || (w_type == kWTypeBF16 && K % 8)) {
        refuse("headwise");
        return false;
    }
    HwArgs a{};
    a.W = W;
    a.in = in;
    a.R = R;
    a.K = K;
    a.in_stride = in_stride;
    a.n_head = n_head;
    a.out = out;
    a.q8 = (Q81*) q8;
    return launch_headwise(a, w_type, 0, maya::gpuport::q_of(stream));
}

bool mla_fused(const FusedMla& a, void* stream) {
#if defined(MAYA_USE_HIP)
    (void) a;
    (void) stream;
    refuse("mla_fused (a CUDA WMMA kernel: HIP builds run mla2)");
    return false;
#else
    dpct::queue_ptr s = maya::gpuport::q_of(stream);
    const int req = a.n_split > 0 ? a.n_split : fused_split_default();
    if (!mla_fused_supported(a.n_head, a.qk_nope, a.qk_rope, a.kv_lora, a.v_head, a.w_type) || a.n_sel < 0 ||
        !a.q || a.q_stride % 4 || a.q_stride < a.qk_nope + a.qk_rope || !a.wk_b || !a.wv_b || !a.lat ||
        (a.qk_rope > 0 && !a.k_pe) || (a.n_sel > 0 && !a.cells) || !a.work ||
        a.work_bytes < mla_fused_work_bytes(a.n_head, a.kv_lora, a.qk_rope, a.n_sel, req) ||
        (!a.out && !a.out_q8_1)) {
        refuse("mla_fused");
        return false;
    }
    const int R = a.qk_rope, K = kFusedLora + R, ns = mla_fused_splits(a.n_sel, req);
    auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    char* w = (char*) a.work;
    sycl::half *Qh = (sycl::half *)w;
    w += al((size_t) kFusedHeads * K * 2);
    float* part_o = (float*) w;
    w += al((size_t) std::max(1, ns) * kFusedHeads * kFusedLora * 4);
    float* part_ml = (float*) w;
    w += al((size_t) std::max(1, ns) * kFusedHeads * 2 * 4);
    float* ctx = (float*) w;
    if (ns > 0) {
        HwArgs h{};
        h.W = a.wk_b;
        h.in = a.q;
        h.R = kFusedLora;
        h.K = a.qk_nope;
        h.in_stride = a.q_stride;
        h.n_head = a.n_head;
        h.out_h = Qh;
        h.out_h_stride = K;
        h.q = a.q;
        h.q_stride = a.q_stride;
        h.q_pe_off = a.qk_nope;
        h.n_rot = R;
        if (!launch_headwise(h, a.w_type, kFusedHeads, s)) return false;
        const int cps = mla_fused_split_cells(a.n_sel, req);
        if (R == 64) {
            if (!fused_smem_attr<64>()) {
                refuse("mla_fused smem attribute");
                return false;
            }
            /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};
                dpct::has_capability_or_fail(s->get_device(),
                                             {sycl::aspect::fp16});

                s->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(mla_fused_smem_bytes(64)), cgh);

                    cgh.parallel_for<
                        dpct_kernel_name<class fused_attn_kernel_c54442,
                                         dpct_kernel_scalar<64>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, ns) *
                                              sycl::range(1, 1, kFusedThreads),
                                          sycl::range(1, 1, kFusedThreads)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                fused_attn_kernel<64>(
                                    Qh, a.lat, a.lat_q8, a.k_pe, a.cells,
                                    a.n_sel, cps, a.scale, part_o, part_ml,
                                    dpct_local_acc_ct1
                                        .get_multi_ptr<
                                            sycl::access::decorated::no>()
                                        .get());
                            });
                });
            }
        } else {
            if (!fused_smem_attr<0>()) {
                refuse("mla_fused smem attribute");
                return false;
            }
            /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};
                dpct::has_capability_or_fail(s->get_device(),
                                             {sycl::aspect::fp16});

                s->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(mla_fused_smem_bytes(0)), cgh);

                    cgh.parallel_for<dpct_kernel_name<
                        class fused_attn_kernel_a8012e, dpct_kernel_scalar<0>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, ns) *
                                              sycl::range(1, 1, kFusedThreads),
                                          sycl::range(1, 1, kFusedThreads)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                fused_attn_kernel<0>(
                                    Qh, a.lat, a.lat_q8, a.k_pe, a.cells,
                                    a.n_sel, cps, a.scale, part_o, part_ml,
                                    dpct_local_acc_ct1
                                        .get_multi_ptr<
                                            sycl::access::decorated::no>()
                                        .get());
                            });
                });
            }
        }
        if (!launch_check("mla_fused attention")) return false;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class fused_combine_kernel_d1339f>>(
            sycl::nd_range<3>(sycl::range(1, 1, a.n_head) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                fused_combine_kernel(part_o, part_ml, ns, ctx);
            });
    }
    if (!launch_check("mla_fused combine")) return false;
    HwArgs v{};
    v.W = a.wv_b;
    v.in = ctx;
    v.R = a.v_head;
    v.K = kFusedLora;
    v.in_stride = kFusedLora;
    v.n_head = a.n_head;
    v.out = a.out;
    v.q8 = (Q81*) a.out_q8_1;
    return launch_headwise(v, a.w_type, 0, s);
#endif
}

size_t mla_auto_work_bytes(int n_head, int kv_lora, int qk_rope, int max_sel) {
    const size_t a = mla2_work_bytes(n_head, kv_lora, max_sel);
    if (!fused_mla_enabled()) return a;
    return std::max(a, mla_fused_work_bytes(n_head, kv_lora, qk_rope, max_sel, fused_split_default()));
}

bool mla_auto(const Mla2& a, void* stream) {
    if (fused_mla_enabled() &&
        mla_fused_supported(a.n_head, a.qk_nope, a.qk_rope, a.kv_lora, a.v_head, a.w_type) &&
        a.work_bytes >= mla_fused_work_bytes(a.n_head, a.kv_lora, a.qk_rope, a.n_sel, fused_split_default())) {
        FusedMla f;
        f.q = a.q;
        f.q_stride = a.q_stride;
        f.wk_b = a.wk_b;
        f.wv_b = a.wv_b;
        f.w_type = a.w_type;
        f.lat = a.lat;
        f.lat_q8 = a.lat_q8;
        f.k_pe = a.k_pe;
        f.cells = a.cells;
        f.n_sel = a.n_sel;
        f.n_head = a.n_head;
        f.qk_nope = a.qk_nope;
        f.qk_rope = a.qk_rope;
        f.kv_lora = a.kv_lora;
        f.v_head = a.v_head;
        f.scale = a.scale;
        f.work = a.work;
        f.work_bytes = a.work_bytes;
        f.out = a.out;
        f.out_q8_1 = a.out_q8_1;
        return mla_fused(f, stream);
    }
    return mla2(a, stream);
}

}  // namespace glmd
