// src/kernels/cuda/glmd_mixer.cu - the glm-dsa decode mixer's own kernels (B4.6, B14.3, B14.4); see
// include/maya/kernels/glmd_mixer.hpp.  Also the decode dispatch policy's GPU side (glm-dsa wave 5,
// include/maya/kernels/glmd_decode_policy.hpp): decode_score / decode_topk / decode_mla.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/kernels/glmd_mixer.hpp"
#include "maya/kernels/glmd_decode_policy.hpp"

#include "glmd_arch.dp.hpp" // MAYA_GRID_CONSTANT (Pascal pass)

#include <atomic>
#include <type_traits>
#include <cmath>
#include <cstdio>

namespace glmd {
namespace {

std::atomic<int> g_errors{0};

void refuse(const char* what) {
    g_errors.fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "glmd_mixer %s: shape refused\n", what);
}

bool launch_check(const char* what) {
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    if (e == 0) return true;
    g_errors.fetch_add(1, std::memory_order_relaxed);
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    std::fprintf(stderr, "glmd_mixer %s: %s\n", what,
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

constexpr int kScoreThreads = 256;               // 8 warps, a warp per cell
constexpr int kScoreWarps = kScoreThreads / 32;
constexpr int kScoreMaxBlocks = 320;             // 4 x 80 SMs: fixed, so the grid never depends on the position

__dpct_inline__ float key_at(const float *k, size_t i, std::false_type) {
    return k[i];
}
__dpct_inline__ float key_at(const float *k, size_t i, std::true_type) {
    return sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(
                                        ((const unsigned short *)k)[i]))
        .convert<float, sycl::rounding_mode::automatic>()[0];
}

// Maya's dsa_score_kernel arithmetic per cell, a grid-stride loop over the cells, n read on the device; KF16: the
// keys are FP16 rows (B10.8), each element widened to f32 as it is read (the products and sums stay f32)
template <bool KF16>
void idx_score_kernel(const MAYA_GRID_CONSTANT IdxScore a,
                                                       uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_iq =
        (float *)dpct_local; // idx_heads * idx_dim, then idx_heads weights
    const int n = a.p_dev ? sycl::min(a.n_cap, *a.p_dev + 1)
                          : sycl::min(a.n_cap, a.p + 1);
    if (item_ct1.get_group(2) == 0 && item_ct1.get_local_id(2) == 0 &&
        a.n_sel_out) *a.n_sel_out = sycl::min(n, a.sel_cap);
    if (n <= a.skip_le) return;   // the selection is the identity: nobody reads the scores
    const int key_dim = a.idx_dim, heads = a.idx_heads;
    float* s_iw = s_iq + heads * key_dim;
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < heads * key_dim;
         i += item_ct1.get_local_range(2)) s_iq[i] = a.iq[i];
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < heads;
         i += item_ct1.get_local_range(2)) s_iw[i] = a.w[i];
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    const int lane = item_ct1.get_local_id(2) & 31;
    for (int c = item_ct1.get_group(2) * kScoreWarps +
                 (item_ct1.get_local_id(2) >> 5);
         c < n; c += item_ct1.get_group_range(2) * kScoreWarps) {
        const size_t row = (size_t) key_dim * c;
        float acc = 0.0f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int e = lane; e < key_dim; e += 32)
                dot += s_iq[h * key_dim + e] * key_at(a.ik_cache, row + e, std::integral_constant<bool, KF16>());
            dot = warp_sum(dot);
            acc += sycl::fmax(dot, 0.0f) * s_iw[h];
        }
        if (lane == 0) a.score[c] = acc;
    }
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <bool KF16> void idx_score_kernel_wrapper(const IdxScore a) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    queue.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
            sycl::range(localMemSize), cgh);

        cgh.parallel_for<dpct_kernel_name<class idx_score_kernel_, std::integral_constant<bool, KF16>>>(
            nr, exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                idx_score_kernel<KF16>(
                    a, dpct_local_acc_ct1
                           .get_multi_ptr<sycl::access::decorated::no>()
                           .get());
            });
    });
}

__dpct_inline__ void f32_to_bf16_kernel(const float *__restrict__ x,
                                        uint16_t *__restrict__ y, size_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const size_t i =
        (size_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= n) return;
    const uint32_t u = sycl::bit_cast<unsigned int>(x[i]);
    if ((u & 0x7fffffffu) > 0x7f800000u) {   // NaN: keep it a quiet NaN
        y[i] = (uint16_t) ((u >> 16) | 0x40u);
        return;
    }
    y[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// the device cell count of a WMMA-scored token (decode_score with n_sel_out set)
__dpct_inline__ void sel_count_kernel(const int *p_dev, int p, int n_cap,
                                      int sel_cap, int *out) {
    const int n = sycl::min(n_cap, (p_dev ? *p_dev : p) + 1);
    *out = sycl::min(n, sel_cap);
}

__dpct_inline__ void iota_kernel(int *cells, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i < n) cells[i] = i;
}

}  // namespace

int mixer_launch_errors() { return g_errors.load(std::memory_order_relaxed); }

bool idx_score(const IdxScore &a, void *stream) try {
    if (a.idx_heads <= 0 || a.idx_dim <= 0 || a.idx_dim > 512 || a.idx_heads * a.idx_dim > 12288 || a.n_cap <= 0 ||
        !a.iq || !a.ik_cache || !a.w || !a.score || a.sel_cap <= 0) {
        refuse("idx_score");
        return false;
    }
    const size_t smem = ((size_t) a.idx_heads * a.idx_dim + a.idx_heads) * sizeof(float);
    const int blocks = (int) std::min<long long>(kScoreMaxBlocks, ((long long) a.n_cap + kScoreWarps - 1) / kScoreWarps);
    if (a.key_f16 && a.idx_dim % 8) {   // 16-byte FP16 rows (the state layout's rule)
        refuse("idx_score (FP16 keys)");
        return false;
    }
    const auto kern =
        a.key_f16
            ? dpct::wrapper_register(idx_score_kernel_wrapper<true>).get()
            : dpct::wrapper_register(idx_score_kernel_wrapper<false>).get();
    if (smem > 48 * 1024 &&
        /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not support corresponding setting. */
        0 != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        refuse("idx_score (shared memory)");
        return false;
    }
    dpct::kernel_launcher::launch(kern, blocks, kScoreThreads, smem,
                                  maya::gpuport::q_of(stream), a);
    return launch_check("idx_score");
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool f32_to_bf16(const float* x, uint16_t* y, size_t n, void* stream) {
    if (n == 0) return true;
    if (!x || !y) {
        refuse("f32_to_bf16");
        return false;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class f32_to_bf16_kernel_9075c7>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (unsigned)((n + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    f32_to_bf16_kernel(x, y, n);
                });
    }
    return launch_check("f32_to_bf16");
}

bool iota(int* cells, int n, void* stream) {
    if (n <= 0) return true;
    if (!cells) {
        refuse("iota");
        return false;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class iota_kernel_24effd>>(
                sycl::nd_range<3>(sycl::range(1, 1, (n + 255) / 256) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    iota_kernel(cells, n);
                });
    }
    return launch_check("iota");
}

// ---------------------------------------------------------------- the decode dispatch policy (GPU side)
// (HIP builds have no WMMA scorer and no fused MLA - both are nvcuda::wmma kernels: the mixer's policy,
// decode_policy_built, keeps them off there, and a policy that asks for them anyway gets the portable kernel,
// idx_score / mla2)
bool decode_score(const DecodePolicy& pol, const IdxScore& a, int64_t p, void* stream) {
#if defined(MAYA_USE_HIP)
    (void) pol;
    (void) p;
    return idx_score(a, stream);
#else
    if (!use_idx_wmma(pol, p + 1, a.skip_le, a.idx_heads, a.idx_dim)) return idx_score(a, stream);
    if (!idx_score_wmma(wmma_args(a), stream)) return false;
    if (a.n_sel_out == nullptr) return true;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class sel_count_kernel_b59ecf>>(
                sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    sel_count_kernel(a.p_dev, a.p, a.n_cap, a.sel_cap,
                                     a.n_sel_out);
                });
    }
    return launch_check("decode_score count");
#endif
}

bool decode_topk(const DecodePolicy& pol, const float* score, int ld, int n_kv, const int* pos, int64_t p, int top_k,
                 int* sel, void* work, void* stream) {
    if (use_topk_mb(pol, p + 1, top_k)) {
        if (work == nullptr) {
            refuse("decode_topk (no topk_mb work)");
            return false;
        }
        return topk_mb(score, ld, n_kv, 1, pos, top_k, sel, work, stream);
    }
    if (use_topk_hist(pol, p + 1, top_k)) return topk_hist(score, ld, n_kv, 1, pos, top_k, sel, stream);   // B14.15
    return topk(score, ld, n_kv, 1, pos, top_k, sel, stream);
}

bool decode_mla(const DecodePolicy& pol, const Mla2& a, void* stream) {
#if defined(MAYA_USE_HIP)
    (void) pol;
#else
    if (use_fused_mla(pol, a.n_head, a.qk_nope, a.qk_rope, a.kv_lora, a.v_head, a.w_type))
        return mla_fused(fused_args(a, pol.fused_split), stream);
#endif
    if (pol.mla_dec) return mla2(a, stream);
    Mla2 b = a;   // MAYA_GLMD_MLA_DEC=0: mla2's own attention kernels (L1-4)
    b.legacy_attn = 1;
    return mla2(b, stream);
}

}  // namespace glmd
