// Project Maya - qwen4moe
//
// q4s_qsa.cpp - the SYCL launchers of the QSA indexer kernels (gpu/q4k_qsa.h, docs/qwen4moe/GPU_DESIGN.md 4.8.3,
// 4.8.5, 4.8.6): the same bodies as gpu/q4g_qsa.cu, under icpx -fsycl. Kernels are submitted to q (asynchronous); a
// bad shape throws q4::error before anything is submitted; q4s_qsa_check(q) checks every instance (rule R4).

#include "../gpu/q4k_qsa.h"

namespace {

constexpr int q4s_qsa_pool_nt  = 64;
constexpr int q4s_qsa_score_nt = 256;
constexpr int q4s_qsa_topk_nt  = 512;

}  // namespace

template <int NT> class q4s_k_qsa_pool;
template <int NT> class q4s_k_qsa_tail;
template <int NT> class q4s_k_qsa_score;
template <int NT> class q4s_k_qsa_topk;

void q4s_qsa_pool(sycl::queue & q, const q4a_qsa_pool & a, int pools_cap) {
    const uint64_t lds = q4k_qsa_pool_check(a, pools_cap);
    if (pools_cap > 0) {
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc l(q4s_lds_size((size_t) lds), h);
            h.parallel_for<q4s_k_qsa_pool<q4s_qsa_pool_nt>>(
                q4s_range((size_t) ((pools_cap + 3) / 4), 1, 1, q4s_qsa_pool_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_pool_nt) {
                    q4k_qsa_pool<q4s_qsa_pool_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                });
        });
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size((size_t) (lds / 2)), h);
        h.parallel_for<q4s_k_qsa_tail<q4s_qsa_pool_nt>>(q4s_range(1, 1, 1, q4s_qsa_pool_nt),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_pool_nt) {
                                                            q4k_qsa_tail<q4s_qsa_pool_nt>(q4_item(ndi),
                                                                                          q4s_lds_ptr(l), a);
                                                        });
    });
}

void q4s_qsa_select(sycl::queue & q, const q4a_qsa_sel & a0, int max_pools, int ta) {
    const uint64_t lds = q4k_qsa_sel_check(a0, max_pools, ta);
    const size_t   gx  = (size_t) (q4a_kpool_pad(max_pools) / 64);
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc l(q4s_lds_size((size_t) lds), h);
            h.parallel_for<q4s_k_qsa_score<q4s_qsa_score_nt>>(
                q4s_range(gx, (size_t) n, 1, q4s_qsa_score_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_score_nt) {
                    q4k_qsa_score<q4s_qsa_score_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                });
        });
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc l(q4s_lds_size((size_t) q4k_topk_lds), h);
            h.parallel_for<q4s_k_qsa_topk<q4s_qsa_topk_nt>>(
                q4s_range((size_t) n, 1, 1, q4s_qsa_topk_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_qsa_topk_nt) {
                    q4k_qsa_topk<q4s_qsa_topk_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                });
        });
    }
}

void q4s_qsa_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_qsa_pool<q4s_qsa_pool_nt>>(q, q4s_qsa_pool_nt, "q4k_qsa_pool<64>");
    q4s_check_kernel<q4s_k_qsa_tail<q4s_qsa_pool_nt>>(q, q4s_qsa_pool_nt, "q4k_qsa_tail<64>");
    q4s_check_kernel<q4s_k_qsa_score<q4s_qsa_score_nt>>(q, q4s_qsa_score_nt, "q4k_qsa_score<256>");
    q4s_check_kernel<q4s_k_qsa_topk<q4s_qsa_topk_nt>>(q, q4s_qsa_topk_nt, "q4k_qsa_topk<512>");
}
