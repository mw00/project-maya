// Project Maya - Maya-Core
//
// q4s_attn.cpp - the SYCL launchers of the attention kernels (gpu/q4k_attn.h, docs/maya-core/GPU_DESIGN.md 4.8.2,
// 4.8.7): the same bodies as gpu/q4g_attn.cu, under icpx -fsycl. Kernels are submitted to q (asynchronous); a bad
// shape throws q4::error before anything is submitted. Every kernel carries Q4S_KERNEL(NT), and q4s_attn_check(q)
// checks every instance on the device at context creation (rule R4).

#include "../gpu/q4k_attn.h"

namespace {

constexpr int q4s_attn_nt = 256;

}  // namespace

template <int NT> class q4s_k_attn_prep;
template <int NT> class q4s_k_attn;
template <int NT> class q4s_k_attn_merge;

void q4s_attn_prep(sycl::queue & q, const q4a_attn_prep & a) {
    const uint64_t lds  = q4k_attn_prep_check(a);
    const int      rows = a.nh + 2 * a.kv.nkv + a.ih;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size((size_t) lds), h);
        h.parallel_for<q4s_k_attn_prep<q4s_attn_nt>>(
            q4s_range((size_t) ((rows + 15) / 16), (size_t) a.seq.T_cap, 1, q4s_attn_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_attn_nt) {
                q4k_attn_prep<q4s_attn_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
            });
    });
}

void q4s_attn(sycl::queue & q, const q4a_attn & a0, int ta) {
    const uint64_t lds = q4k_attn_args_check(a0, ta);
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_attn  a = a0;
        const int n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0        = t0;
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc l(q4s_lds_size((size_t) lds), h);
            h.parallel_for<q4s_k_attn<q4s_attn_nt>>(
                q4s_range((size_t) a.ns_max, (size_t) a.kv.nkv, (size_t) n, q4s_attn_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_attn_nt) {
                    q4k_attn<q4s_attn_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                });
        });
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc l(q4s_lds_size((size_t) (q4a_attn_slots * 4)), h);
            h.parallel_for<q4s_k_attn_merge<q4s_attn_nt>>(
                q4s_range((size_t) a.nh, (size_t) n, 1, q4s_attn_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_attn_nt) {
                    q4k_attn_merge<q4s_attn_nt>(q4_item(ndi), q4s_lds_ptr(l), a);
                });
        });
    }
}

void q4s_attn_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_attn_prep<q4s_attn_nt>>(q, q4s_attn_nt, "q4k_attn_prep<256>");
    q4s_check_kernel<q4s_k_attn<q4s_attn_nt>>(q, q4s_attn_nt, "q4k_attn<256>");
    q4s_check_kernel<q4s_k_attn_merge<q4s_attn_nt>>(q, q4s_attn_nt, "q4k_attn_merge<256>");
}
