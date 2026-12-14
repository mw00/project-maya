// src/kernels/cuda/glmd_volta_idx.cu - glm-dsa B10.3 lightning-indexer scorers (WMMA and CUDA-core, F32 or FP16 keys:
// B10.8) and B10.4 multi-block radix top-k.  See include/maya/kernels/glmd_volta.hpp; the twins are in
// src/core/glm_dsa_cpu_volta_twin.cpp.
//
// HIP builds compile the CUDA-core scorer and the radix top-k and leave the WMMA scorer out (nvcuda::wmma: GLMD_WMMA,
// glmd_arch.cuh, is 0 there, and the scorer's kernel and launcher are not built): there idx_wmma_enabled() and
// idx_score_wmma_supported() are false and idx_score_wmma() refuses.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/core/glm_env.hpp"
#include "maya/kernels/glmd_volta.hpp"

#include "glmd_arch.dp.hpp" // MAYA_GRID_CONSTANT, GLMD_WMMA (Pascal pass)

#if GLMD_WMMA
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>

#if defined(MAYA_USE_HIP)
// The radix top-k's last block reads the other blocks' counts after their publication fences: an agent-scope acquire
// load is CUDA's __ldcg there (HIP spells __ldcg only for its vector and half types; glm_fast.cu does the same for
// float).
__device__ __forceinline__ unsigned __ldcg(const unsigned* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
#endif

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
// an on/off switch, default off ("auto" counts as on here: these dispatchers have no auto rule of their own)
bool env_on(const char* name) { return maya::glmenv::env_switch(name, maya::glmenv::kOff, true) != maya::glmenv::kOff; }

__dpct_inline__ float warp_sum(float v) {
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
}
__dpct_inline__ sycl::half half_sat(float v) {
    return sycl::vec<float, 1>(sycl::fmax(-65504.0f, sycl::fmin(65504.0f, v)))
        .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

// ---------------------------------------------------------------- B10.3 WMMA scorer (CUDA: nvcuda::wmma)
#if !defined(MAYA_USE_HIP)
// 8 warps x 16 cells per block, TB tokens per block (blockIdx.y), NTH = idx_heads / 16 column tiles per token.
// Shared: the queries of the block's tokens as FP16 [TB * H][D + 8] (matrix_b, col-major), the head weights, and per
// warp a 16 x (D + 8) FP16 key tile that becomes the warp's 16 x H f32 output scratch after the k-loop.
constexpr int kIdxWarps = 8;
size_t idx_wmma_smem(int TB, int H, int D) {
    return (size_t) TB * H * (D + 8) * 2 + (size_t) kIdxWarps * 16 * (D + 8) * 2 + (size_t) TB * H * 4;
}

template <int TB, int NTH, bool F16K>
/* DPCT1110: The total declared local variable size in device function idx_wmma_kernel exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void idx_wmma_kernel(const MAYA_GRID_CONSTANT IdxScoreWmma a,
                                     int ld, uint8_t *dpct_local) {
#if !GLMD_WMMA
    /* unreachable on SYCL: the launcher refuses this device */   // Pascal (no tensor cores): stops loudly - nothing keeps the auto scorer choice off below sm_70 yet
#else
    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    using FragAcc = dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::accumulator, 16, 16, 16, float>;
    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
    using FragA = dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
        dpct::experimental::matrix::row_major>;
    /* DPCT1135: Please check if joint_matrix implementations support the combination of data type and matrix shape type in the target hardware. */
    using FragB = dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
        dpct::experimental::matrix::col_major>;
    constexpr int H = NTH * 16;
    const int D = a.idx_dim, LDD = D + 8;
    auto smem_raw = (unsigned char *)dpct_local;
    sycl::half *sB = (sycl::half *)smem_raw;    // [TB * H][LDD]
    sycl::half *sK = sB + (size_t)TB * H * LDD; // [warps][16][LDD]
    float* sW = (float*) (sK + (size_t) kIdxWarps * 16 * LDD);
    auto &s_pos = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[TB]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int t0 = item_ct1.get_group(1) * TB, ntok = sycl::min(TB, a.T - t0);
    for (int i = tid; i < TB * H * D; i += item_ct1.get_local_range(2)) {
        const int r = i / D, e = i - r * D;   // r = tok * H + h
        const int tok = r / H;
        sB[(size_t)r * LDD + e] =
            tok < ntok
                ? half_sat(a.iq[(size_t)t0 * H * D + i])
                : sycl::vec<float, 1>(0.0f)
                      .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    }
#pragma unroll
    for (int i = tid; i < TB * H; i += item_ct1.get_local_range(2))
        sW[i] = i / H < ntok ? a.w[(size_t)t0 * H + i] : 0.0f;
    if (tid < TB) s_pos[tid] = tid < ntok ? (a.pos ? a.pos[t0 + tid] : a.n_kv - 1) : -1;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int s0 = (item_ct1.get_group(2) * kIdxWarps + warp) * 16;
    if (s0 >= a.n_kv) return;
    int maxp = -1;
#pragma unroll
    for (int t = 0; t < TB; ++t) maxp = sycl::max(maxp, s_pos[t]);
    if (s0 > maxp) {   // no token sees this tile
        if (lane < 16 && s0 + lane < a.n_kv)
#pragma unroll
            for (int t = 0; t < ntok; ++t)
                a.score[(size_t)(t0 + t) * ld + s0 + lane] = -INFINITY;
        return;
    }
    sycl::half *kt = sK + (size_t)warp * 16 * LDD;
    if constexpr (F16K) {
        const int vpr = D / 8;
        for (int i = lane; i < 16 * vpr; i += 32) {
            const int r = i / vpr, c = i - r * vpr;
            sycl::uint4 v = sycl::uint4(0u, 0u, 0u, 0u);
            if (s0 + r < a.n_kv) v =
                ((const sycl::uint4 *)a.keys)[(size_t)(s0 + r) * vpr + c];
            *(sycl::uint4 *)(kt + r * LDD + 8 * c) = v;
        }
    } else {
        const int vpr = D / 4;
        for (int i = lane; i < 16 * vpr; i += 32) {
            const int r = i / vpr, c = i - r * vpr;
            sycl::float4 v = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (s0 + r < a.n_kv) v =
                ((const sycl::float4 *)a.keys)[(size_t)(s0 + r) * vpr + c];
            sycl::half2 *d = (sycl::half2 *)(kt + r * LDD + 4 * c);
            d[0] = sycl::half2(half_sat(v.x()), half_sat(v.y()));
            d[1] = sycl::half2(half_sat(v.z()), half_sat(v.w()));
        }
    }
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    FragAcc acc[TB * NTH];
#pragma unroll
    for (int j = 0; j < TB * NTH; ++j)
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), acc[j].get(),
            0.0f);
    for (int k = 0; k < D / 16; ++k) {
        FragA fa;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
            sycl::ext::oneapi::this_work_item::get_sub_group(), fa.get(),
            sycl::address_space_cast<sycl::access::address_space::generic_space,
                                     sycl::access::decorated::no,
                                     const sycl::half>(kt + k * 16),
            LDD);
#pragma unroll
        for (int j = 0; j < TB * NTH; ++j) {
            if (j / NTH >= ntok) continue;
            FragB fb;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), fb.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, const sycl::half>(
                    sB + (size_t)j * 16 * LDD + k * 16),
                LDD);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_mad(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                acc[j].get(), fa.get(), fb.get(), acc[j].get());
        }
    }
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    float* scr = (float*) kt;   // 16 x H f32: 64 * H <= 32 * LDD by idx_wmma_shape_rule (2 * H <= D + 8)
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        if (t >= ntok) break;
#pragma unroll
        for (int n = 0; n < NTH; ++n)
            sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                sycl::ext::oneapi::this_work_item::get_sub_group(),
                acc[t * NTH + n].get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, float>(scr + n * 16),
                H, sycl::ext::oneapi::experimental::matrix::layout::row_major);
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
        if (lane < 16 && s0 + lane < a.n_kv) {
            const int s = s0 + lane;
            float v = -INFINITY;
            if (s <= s_pos[t]) {
                v = 0.0f;
#pragma unroll
                for (int h = 0; h < H; ++h) v +=
                    sycl::fmax(scr[lane * H + h], 0.0f) * sW[t * H + h];
            }
            a.score[(size_t) (t0 + t) * ld + s] = v;
        }
        sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_sub_group());
    }
#endif
}

template <int TB, int NTH>
bool launch_idx_wmma(const IdxScoreWmma &a, int ld, dpct::queue_ptr s) try {
    const size_t smem = idx_wmma_smem(TB, NTH * 16, a.idx_dim);
    if (smem > 48 * 1024) {
        static std::atomic<unsigned> done[2]{};
        int dev = 0;
        if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 ||
            dev >= 32) return false;
        const int f = a.key_f16 ? 1 : 0;
        if (!(done[f].load() & (1u << dev))) {
            /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
            const dpct::err0 e =
                a.key_f16 ? 0
                          /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
                          : 0;
            /* DPCT1001: The statement could not be removed. */
            /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
            if (e != 0) return false;
            done[f].fetch_or(1u << dev);
        }
    }
    const dpct::dim3 grid((a.n_kv + kIdxWarps * 16 - 1) / (kIdxWarps * 16),
                          (a.T + TB - 1) / TB);
    if (a.key_f16)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(smem), cgh);

            cgh.parallel_for<dpct_kernel_name<
                class idx_wmma_kernel_acd27d, dpct_kernel_scalar<TB>,
                dpct_kernel_scalar<NTH>, dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, kIdxWarps * 32),
                                  sycl::range(1, 1, kIdxWarps * 32)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    idx_wmma_kernel<TB, NTH, true>(
                        a, ld,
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
                sycl::range(smem), cgh);

            cgh.parallel_for<dpct_kernel_name<
                class idx_wmma_kernel_f84f96, dpct_kernel_scalar<TB>,
                dpct_kernel_scalar<NTH>, dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, kIdxWarps * 32),
                                  sycl::range(1, 1, kIdxWarps * 32)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    idx_wmma_kernel<TB, NTH, false>(
                        a, ld,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    }
    return launch_check("idx_score_wmma");
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
#endif  // !MAYA_USE_HIP (the WMMA scorer)

// ---------------------------------------------------------------- the CUDA-core scorer (glmf::dsa_score's form)
// a warp per cell, the queries of token blockIdx.y in shared memory; F32 or FP16 keys
template <bool F16K>
__dpct_inline__ void idx_simple_kernel(const MAYA_GRID_CONSTANT IdxScoreWmma a,
                                       int ld, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_q = (float *)dpct_local; // H * D, then H weights
    const int H = a.idx_heads, D = a.idx_dim, t = item_ct1.get_group(1);
    float* s_w = s_q + H * D;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < H * D;
         i += item_ct1.get_local_range(2)) s_q[i] = a.iq[(size_t)t * H * D + i];
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < H;
         i += item_ct1.get_local_range(2)) s_w[i] = a.w[(size_t)t * H + i];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31;
    const int s = item_ct1.get_group(2) * (item_ct1.get_local_range(2) >> 5) +
                  (item_ct1.get_local_id(2) >> 5);
    if (s >= a.n_kv) return;
    const int pt = a.pos ? a.pos[t] : a.n_kv - 1;
    float acc = -INFINITY;
    if (s <= pt) {
        acc = 0.0f;
        for (int h = 0; h < H; ++h) {
            float dot = 0.0f;
            for (int e = lane; e < D; e += 32) {
                const float k =
                    F16K ? sycl::vec<sycl::half, 1>(
                               ((const sycl::half *)a.keys)[(size_t)D * s + e])
                               .convert<float,
                                        sycl::rounding_mode::automatic>()[0]
                         : ((const float *)a.keys)[(size_t)D * s + e];
                dot += s_q[h * D + e] * k;
            }
            dot = warp_sum(dot);
            acc += sycl::fmax(dot, 0.0f) * s_w[h];
        }
    }
    if (lane == 0) a.score[(size_t) t * ld + s] = acc;
}

// ---------------------------------------------------------------- B10.4 multi-block radix top-k
constexpr int G = kTopkMbBlocks, NT = kTopkMbThreads;
// per-row scratch (u32): hist[256] | state[8] {prefix, mask, need, ctr_pass, ctr_count, ctr_write, -, -} |
// gt[G] | eq[G] | off[G] | eqb[G]
constexpr int kRowWords = 256 + 8 + 4 * G;

__dpct_inline__ unsigned score_key(float f) {
    const unsigned u = sycl::bit_cast<unsigned int>(f == 0.0f ? 0.0f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__dpct_inline__ int row_n(int n_kv, const int *pos, int t) {
    return pos ? sycl::min(n_kv, pos[t] + 1) : n_kv;
}

__dpct_inline__ void topk_mb_pass(const float *__restrict__ score, int ld,
                                  int n_kv, const int *__restrict__ pos,
                                  int top, int shift,
                                  unsigned *__restrict__ work) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned[256]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_last = *sycl::ext::oneapi::group_local_memory_for_overwrite<bool>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(1), b = item_ct1.get_group(2),
              tid = item_ct1.get_local_id(2);
    const int n = row_n(n_kv, pos, t);
    if (n <= top) return;
    unsigned* W = work + (size_t) t * kRowWords;
    unsigned* st = W + 256;
    const unsigned prefix = st[0], mask = st[1];
    if (tid < 256) sh[tid] = 0u;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int chunk = (n + G - 1) / G, lo = sycl::min(n, b * chunk),
              hi = sycl::min(n, lo + chunk);
    const float* sc = score + (size_t) t * ld;
    for (int i = lo + tid; i < hi; i += NT) {
        const unsigned k = score_key(sc[i]);
        if ((k & mask) == prefix)
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                &sh[(k >> shift) & 255u], 1u);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (tid < 256 && sh[tid])
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &W[tid], sh[tid]);
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (tid == 0) s_last =
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &st[3], 1u) == (unsigned)(G - 1);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (!s_last) return;
    if (tid < 256) sh[tid] =
        dpct::atomic_exchange<sycl::access::address_space::generic_space>(
            &W[tid], 0u); // read and re-zero the global histogram
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (tid == 0) {
        int need = shift == 24 ? top : (int) st[2];
        unsigned p = prefix, m = mask;
        for (int d = 255; d >= 0; --d) {
            const int c = (int) sh[d];
            if (c >= need) {
                p |= (unsigned) d << shift;
                m |= 255u << shift;
                break;
            }
            need -= c;
        }
        st[0] = p;
        st[1] = m;
        st[2] = (unsigned) need;
        st[3] = 0u;
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::device);
    }
}

__dpct_inline__ void topk_mb_count(const float *__restrict__ score, int ld,
                                   int n_kv, const int *__restrict__ pos,
                                   int top, unsigned *__restrict__ work) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_gt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT / 32]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_eq =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT / 32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_last = *sycl::ext::oneapi::group_local_memory_for_overwrite<bool>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(1), b = item_ct1.get_group(2),
              tid = item_ct1.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const int n = row_n(n_kv, pos, t);
    if (n <= top) return;
    unsigned* W = work + (size_t) t * kRowWords;
    unsigned* st = W + 256;
    const unsigned cut = st[0];
    const int chunk = (n + G - 1) / G, lo = sycl::min(n, b * chunk),
              hi = sycl::min(n, lo + chunk);
    const float* sc = score + (size_t) t * ld;
    int gt = 0, eq = 0;
    for (int i = lo + tid; i < hi; i += NT) {
        const unsigned k = score_key(sc[i]);
        gt += k > cut;
        eq += k == cut;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        gt += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), gt,
            o);
        /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        eq += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), eq,
            o);
    }
    if (lane == 0) {
        s_gt[warp] = gt;
        s_eq[warp] = eq;
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (tid == 0) {
        int g = 0, e = 0;
#pragma unroll
        for (int w = 0; w < NT / 32; ++w) {
            g += s_gt[w];
            e += s_eq[w];
        }
        W[264 + b] = (unsigned) g;
        W[264 + G + b] = (unsigned) e;
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::device);
        s_last =
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                &st[4], 1u) == (unsigned)(G - 1);
    }
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (!s_last || tid != 0) return;
    // the last block: the tie shares (lower blocks first) and the output offsets
    const int need = (int) st[2];
    int run_eq = 0, run_off = 0;
    for (int bb = 0; bb < G; ++bb) {
        /* DPCT1098: The '*' expression is used instead of the __ldcg call. These two expressions do not provide the exact same functionality. Check the generated code for potential precision and/or performance issues. */
        const int g = (int)W[264 + bb], e = (int)W[264 + G + bb];
        W[264 + 3 * G + bb] = (unsigned) run_eq;
        W[264 + 2 * G + bb] = (unsigned) run_off;
        run_off += g + sycl::max(0, sycl::min(e, need - run_eq));
        run_eq += e;
    }
    st[4] = 0u;
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
}

// inclusive Hillis-Steele scan over s[NT]
__dpct_inline__ void scan_incl(int *s, int tid) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    for (int off = 1; off < NT; off <<= 1) {
        const int a = tid >= off ? s[tid - off] : 0;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
        s[tid] += a;
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
}

/* DPCT1110: The total declared local variable size in device function topk_mb_write exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
__dpct_inline__ void topk_mb_write(const float *__restrict__ score, int ld,
                                   int n_kv, const int *__restrict__ pos,
                                   int top, int *__restrict__ sel,
                                   unsigned *__restrict__ work) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_eq = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[NT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_last = *sycl::ext::oneapi::group_local_memory_for_overwrite<bool>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_group(1), b = item_ct1.get_group(2),
              tid = item_ct1.get_local_id(2);
    const int n = row_n(n_kv, pos, t);
    int* out = sel + (size_t) t * top;
    if (n <= top) {   // identity: this block's share of [0, top)
        const int ch = (top + G - 1) / G;
#pragma unroll
        for (int i = b * ch + tid; i < sycl::min(top, (b + 1) * ch); i += NT)
            out[i] = i < n ? i : -1;
        return;
    }
    unsigned* W = work + (size_t) t * kRowWords;
    unsigned* st = W + 256;
    const unsigned cut = st[0];
    const int need = (int) st[2];
    const int chunk = (n + G - 1) / G, lo = sycl::min(n, b * chunk),
              hi = sycl::min(n, lo + chunk);
    const int tch = (hi - lo + NT - 1) / NT;
    const int tlo = sycl::min(hi, lo + tid * tch),
              thi = sycl::min(hi, tlo + tch);
    const float* sc = score + (size_t) t * ld;
    int gt = 0, eq = 0;
    for (int i = tlo; i < thi; ++i) {
        const unsigned k = score_key(sc[i]);
        gt += k > cut;
        eq += k == cut;
    }
    s_eq[tid] = eq;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    scan_incl(s_eq, tid);
    const int eqb = (int) W[264 + 3 * G + b];
    const int eq_before = eqb + s_eq[tid] - eq;
    const int take = sycl::max(0, sycl::min(eq, need - eq_before));
    s_w[tid] = gt + take;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    scan_incl(s_w, tid);
    int o = (int) W[264 + 2 * G + b] + s_w[tid] - (gt + take);
    int seen = eq_before;
    for (int i = tlo; i < thi; ++i) {
        const unsigned k = score_key(sc[i]);
        if (k > cut) {
            out[o++] = i;
        } else if (k == cut) {
            if (seen < need) out[o++] = i;
            ++seen;
        }
    }
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (tid == 0) s_last =
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &st[5], 1u) == (unsigned)(G - 1);
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    if (s_last && tid == 0) {   // leave the row's scratch zeroed for the next call
        st[0] = st[1] = st[2] = st[5] = 0u;
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::device);
    }
}

}  // namespace

int volta_idx_launch_errors() { return g_errors.load(std::memory_order_relaxed); }

bool idx_wmma_enabled() {
#if defined(MAYA_USE_HIP)
    return false;   // the WMMA scorer is a CUDA kernel: HIP builds score with the CUDA-core one
#else
    static const bool on = env_on("MAYA_GLMD_IDX_WMMA");
    return on;
#endif
}

bool idx_score_wmma_supported(int idx_heads, int idx_dim) {
#if defined(MAYA_USE_HIP)
    (void) idx_heads;
    (void) idx_dim;
    return false;   // (no WMMA scorer in a HIP build)
#else
    return idx_wmma_shape_rule(idx_heads, idx_dim);
#endif
}

namespace {
bool idx_args_ok(const IdxScoreWmma& a) {
    return a.iq && a.w && a.keys && a.score && a.n_kv >= 0 && a.T >= 0 && a.idx_heads > 0 && a.idx_dim > 0 &&
           (a.ld == 0 || a.ld >= a.n_kv) && a.idx_dim % (a.key_f16 ? 8 : 4) == 0;
}
}  // namespace

bool idx_score_wmma(const IdxScoreWmma& a, void* stream) {
    if (!idx_args_ok(a) || !idx_score_wmma_supported(a.idx_heads, a.idx_dim)) {
        refuse("idx_score_wmma");
        return false;
    }
    if (a.n_kv == 0 || a.T == 0) return true;
#if defined(MAYA_USE_HIP)
    (void) stream;
    return false;   // (unreachable: idx_score_wmma_supported refused above)
#else
    const int ld = a.ld > 0 ? a.ld : a.n_kv;
    dpct::queue_ptr s = maya::gpuport::q_of(stream);
    const bool two = a.idx_heads == 32;
    bool ok;
    if (a.T == 1)
        ok = two ? launch_idx_wmma<1, 2>(a, ld, s) : launch_idx_wmma<1, 1>(a, ld, s);
    else
        ok = two ? launch_idx_wmma<kIdxTokPerBlock, 2>(a, ld, s) : launch_idx_wmma<kIdxTokPerBlock, 1>(a, ld, s);
    if (!ok) refuse("idx_score_wmma launch");
    return ok;
#endif
}

bool idx_score_simple(const IdxScoreWmma& a, void* stream) {
    if (!idx_args_ok(a) || (size_t) a.idx_heads * (a.idx_dim + 1) * 4 > 48 * 1024) {
        refuse("idx_score_simple");
        return false;
    }
    if (a.n_kv == 0 || a.T == 0) return true;
    const int ld = a.ld > 0 ? a.ld : a.n_kv;
    const dpct::dim3 grid((a.n_kv + 7) / 8, a.T);
    const size_t smem = (size_t) a.idx_heads * (a.idx_dim + 1) * 4;
    if (a.key_f16)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<dpct_kernel_name<
                    class idx_simple_kernel_8e159c, dpct_kernel_scalar<true>>>(
                    sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        idx_simple_kernel<true>(
                            a, ld,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<dpct_kernel_name<
                    class idx_simple_kernel_ae6b7a, dpct_kernel_scalar<false>>>(
                    sycl::nd_range<3>(grid * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        idx_simple_kernel<false>(
                            a, ld,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
    return launch_check("idx_score_simple");
}

bool idx_score(const IdxScoreWmma& a, void* stream) {
    if (idx_wmma_enabled() && (a.T > 1 || a.n_kv > kIdxWmmaMinDecode) &&
        idx_score_wmma_supported(a.idx_heads, a.idx_dim))
        return idx_score_wmma(a, stream);
    return idx_score_simple(a, stream);
}

bool topk_mb_init(void *work, int T, void *stream) try {
    if (!work || T < 0) return false;
    return DPCT_CHECK_ERROR(maya::gpuport::q_of(stream)->memset(
               work, 0, topk_mb_work_bytes(T))) == 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool topk_mb(const float* score, int ld, int n_kv, int T, const int* pos, int top_k, int* sel, void* work,
             void* stream) {
    if (T <= 0) return true;
    if (top_k <= 0 || n_kv < 0 || ld < n_kv || !sel || !work || (n_kv > top_k && !score)) {
        refuse("topk_mb");
        return false;
    }
    dpct::queue_ptr s = maya::gpuport::q_of(stream);
    unsigned* w = (unsigned*) work;
    const dpct::dim3 grid(G, T);
    if (n_kv > top_k) {
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
        for (int shift = 24; shift >= 0; shift -= 8) {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class topk_mb_pass_8f7f75>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, NT),
                                  sycl::range(1, 1, NT)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    topk_mb_pass(score, ld, n_kv, pos, top_k, shift, w);
                });
        }
        /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->parallel_for<dpct_kernel_name<class topk_mb_count_b46b28>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, NT),
                                  sycl::range(1, 1, NT)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        topk_mb_count(score, ld, n_kv, pos, top_k, w);
                    });
        }
    }
    /* DPCT1049: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit, query info::device::max_work_group_size. Adjust the work-group size if needed. */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class topk_mb_write_b40b5e>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, NT),
                              sycl::range(1, 1, NT)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                topk_mb_write(score, ld, n_kv, pos, top_k, sel, w);
            });
    }
    return launch_check("topk_mb");
}

}  // namespace glmd
