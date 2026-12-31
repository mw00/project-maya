// Project Maya - Maya-Core
//
// q4s_elem.cpp - the SYCL launcher of the elementwise kernels (gpu/q4k_elem.h, docs/maya-core/GPU_DESIGN.md 4.7
// q4k_swiglu and the other q4_elem_* ops): the same bodies as gpu/q4g_elem.cu, under icpx -fsycl.
//
//   void q4s_elem(sycl::queue & q, const q4a_elem & a);   q4_dev_ops::elem: the instance of a.op
//   void q4s_steer(sycl::queue & q, const q4a_steer & a); q4_dev_ops::steer: the refusal-direction projection
//   void q4s_elem_check(sycl::queue & q);                 at context creation (rule R4)
//
// The kernel is submitted to q (asynchronous); a bad argument throws q4::error before anything is submitted. Every
// kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional aspect).

#include "../gpu/q4k_elem.h"

#define Q4S_ELEM_OPS(X) X(copy) X(scale) X(add) X(mul) X(silu) X(sigmoid) X(swiglu) X(mul_sigmoid)

// the kernels' names: q4s_elem_check looks them up
template <int NT, int OP> class q4s_k_elem;
template <int NT> class q4s_k_steer;

namespace {

template <int NT, int OP> void q4s_elem_t(sycl::queue & q, const q4a_elem & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_elem<NT, OP>>(q4s_range(q4a_elem_groups_x(a), q4a_elem_groups_y(a), 1, NT),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                               q4k_elem<NT, OP>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                           });
    });
}

}  // namespace

void q4s_steer(sycl::queue & q, const q4a_steer & a) {
    q4a_check_steer(a);
    if (a.rows == 0 || a.n == 0 || a.scale == 0.0f) {
        return;
    }
    constexpr int NT = q4k_steer_nt;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_steer<NT>>(q4s_range(q4a_steer_groups(a), 1, 1, NT),
                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                            q4k_steer<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                        });
    });
}

void q4s_elem(sycl::queue & q, const q4a_elem & a) {
    q4a_check_elem(a);
    if (a.rows == 0 || a.n == 0) {
        return;
    }
    switch (a.op) {
#define Q4_CASE(O)                                         \
    case q4_elem_##O:                                      \
        q4s_elem_t<q4k_elem_nt, q4_elem_##O>(q, a);        \
        break;
        Q4S_ELEM_OPS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_elem: unknown op " + std::to_string(a.op));
    }
}

void q4s_elem_check(sycl::queue & q) {
#define Q4_CASE(O) q4s_check_kernel<q4s_k_elem<q4k_elem_nt, q4_elem_##O>>(q, q4k_elem_nt, "q4k_elem<256, " #O ">");
    Q4S_ELEM_OPS(Q4_CASE)
#undef Q4_CASE
    q4s_check_kernel<q4s_k_steer<q4k_steer_nt>>(q, q4k_steer_nt, "q4k_steer<64>");
}
