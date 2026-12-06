// Project Maya - qwen4moe
//
// q4g_qsa.cu - the CUDA / HIP / emulation entry points and launchers of the QSA indexer kernels (gpu/q4k_qsa.h,
// docs/qwen4moe/GPU_DESIGN.md 4.8.3, 4.8.5, 4.8.6). The SYCL twin is sycl/q4s_qsa.cpp.
//
//   q4g_qsa_pool(s, a, pools_cap)          q4k_qsa_pool<64> on (ceil(pools_cap/4)) when pools_cap > 0, then
//                                          q4k_qsa_tail<64> on (1)
//   q4g_qsa_select(s, a, max_pools, ta)    per sub-batch of ta <= 32 tokens: q4k_qsa_score<256> on
//                                          (kpool_pad(max_pools)/64, n), then q4k_qsa_topk<512> on (n)
//   q4g_qsa_check()                        at context creation (rule R4)

#include "q4k_qsa.h"

constexpr int q4g_qsa_pool_nt  = 64;
constexpr int q4g_qsa_score_nt = 256;
constexpr int q4g_qsa_topk_nt  = 512;

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_pool_entry(const q4a_qsa_pool a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_pool<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_tail_entry(const q4a_qsa_pool a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_tail<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_score_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score<NT>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_score_cu_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score_cu<NT>(q4_item(), lds, a);
}
#endif

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_topk_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_topk<NT>(q4_item(), lds, a);
}

void q4g_qsa_pool(q4g_stream_t s, const q4a_qsa_pool & a, int pools_cap) {
    const uint64_t lds = q4k_qsa_pool_check(a, pools_cap);
    if (pools_cap > 0) {
        {
            auto * k = &q4k_qsa_pool_entry<q4g_qsa_pool_nt>;
            Q4_LAUNCH(k, dim3((unsigned) ((pools_cap + 3) / 4), 1u, 1u),
                      dim3((unsigned) q4g_qsa_pool_nt), (size_t) lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
    {
        auto * k = &q4k_qsa_tail_entry<q4g_qsa_pool_nt>;
        Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4g_qsa_pool_nt),
                  (size_t) (lds / 2), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_qsa_select(q4g_stream_t s, const q4a_qsa_sel & a0, int max_pools, int ta) {
    const uint64_t lds = q4k_qsa_sel_check(a0, max_pools, ta);
    const unsigned gx  = (unsigned) (q4a_kpool_pad(max_pools) / 64);
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        {
#if defined(Q4_GPU_CUDA)
            const unsigned gx_cu = (unsigned) (q4a_kpool_pad(max_pools) / 16);
            auto *         k     = &q4k_qsa_score_cu_entry<q4g_qsa_score_nt>;
            Q4_LAUNCH(k, dim3(gx_cu, (unsigned) n, 1u), dim3((unsigned) q4g_qsa_score_nt),
                      (size_t) lds, s, a);
#else
            auto * k = &q4k_qsa_score_entry<q4g_qsa_score_nt>;
            Q4_LAUNCH(k, dim3(gx, (unsigned) n, 1u), dim3((unsigned) q4g_qsa_score_nt),
                      (size_t) lds, s, a);
#endif
            Q4G_CHECK(Q4G(GetLastError)());
        }
        {
            auto * k = &q4k_qsa_topk_entry<q4g_qsa_topk_nt>;
            Q4_LAUNCH(k, dim3((unsigned) n, 1u, 1u), dim3((unsigned) q4g_qsa_topk_nt),
                      (size_t) q4k_topk_lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

void q4g_qsa_check() {
    q4g_check_kernel(&q4k_qsa_pool_entry<q4g_qsa_pool_nt>, q4g_qsa_pool_nt, "q4k_qsa_pool<64>");
    q4g_check_kernel(&q4k_qsa_tail_entry<q4g_qsa_pool_nt>, q4g_qsa_pool_nt, "q4k_qsa_tail<64>");
    q4g_check_kernel(&q4k_qsa_score_entry<q4g_qsa_score_nt>, q4g_qsa_score_nt, "q4k_qsa_score<256>");
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_qsa_score_cu_entry<q4g_qsa_score_nt>, q4g_qsa_score_nt, "q4k_qsa_score_cu<256>");
#endif
    q4g_check_kernel(&q4k_qsa_topk_entry<q4g_qsa_topk_nt>, q4g_qsa_topk_nt, "q4k_qsa_topk<512>");
}
