// Project Maya - Maya-Core
//
// q4s_norm.cpp - the SYCL launchers of RMSNorm (with its RoPE) and of the rotation alone (gpu/q4k_norm.h,
// docs/maya-core/GPU_DESIGN.md 4.4, 4.5): the same bodies as gpu/q4g_norm.cu, under icpx -fsycl.
//
//   void q4s_norm(sycl::queue & q, const q4a_norm & a);   q4_dev_ops::norm: one 16-group per row
//   void q4s_rope(sycl::queue & q, const q4a_rope & a);   q4_dev_ops::rope: an item per pair
//   void q4s_norm_check(sycl::queue & q);                 at context creation (rule R4)
//
// The kernels are submitted to q (asynchronous); a bad argument throws q4::error before anything is submitted. Every
// kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional aspect).

#include "../gpu/q4k_norm.h"

// the kernels' names: q4s_norm_check looks them up
template <int NT> class q4s_k_norm;
template <int NT> class q4s_k_rope;

void q4s_norm(sycl::queue & q, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    constexpr int NT = q4k_norm_nt;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4a_norm_lds_bytes(a)), h);
        h.parallel_for<q4s_k_norm<NT>>(q4s_range(q4a_norm_groups(a), 1, 1, NT),
                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                           q4k_norm<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                       });
    });
}

void q4s_rope(sycl::queue & q, const q4a_rope & a) {
    q4a_check_rope(a);
    if (a.rows == 0) {
        return;
    }
    constexpr int NT = q4k_norm_nt;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_rope<NT>>(q4s_range(q4a_rope_groups_x(a), q4a_rope_groups_y(a), 1, NT),
                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                           q4k_rope<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                       });
    });
}

void q4s_norm_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_norm<q4k_norm_nt>>(q, q4k_norm_nt, "q4k_norm<256>");
    q4s_check_kernel<q4s_k_rope<q4k_norm_nt>>(q, q4k_norm_nt, "q4k_rope<256>");
}
