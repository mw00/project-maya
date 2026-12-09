// Project Maya - qwen4moe
//
// q4g_elem.cu - the CUDA / HIP / emulation entry points and launcher of the elementwise kernels (gpu/q4k_elem.h,
// docs/qwen4moe/GPU_DESIGN.md 4.7 q4k_swiglu and the other q4_elem_* ops). The SYCL twin is sycl/q4s_elem.cpp.
//
//   void q4g_elem(q4g_stream_t s, const q4a_elem & a);   q4_dev_ops::elem: the instance of a.op
//   void q4g_steer(q4g_stream_t s, const q4a_steer & a); q4_dev_ops::steer: the refusal-direction projection
//   void q4g_elem_check();                               at context creation (rule R4): every instance runs NT threads
//
// The launcher queues the kernel on the stream and checks the launch (Q4G_CHECK on the last error); a bad argument
// throws q4::error before anything is queued. Nothing is launched for zero rows or zero values (or a scale of 0).

#include "q4k_elem.h"

#define Q4G_ELEM_OPS(X) X(copy) X(scale) X(add) X(mul) X(silu) X(sigmoid) X(swiglu) X(mul_sigmoid)

template <int NT, int OP> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_elem_entry(const q4a_elem a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_elem<NT, OP>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_steer_entry(const q4a_steer a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_steer<NT>(q4_item(), lds, a);
}

void q4g_steer(q4g_stream_t s, const q4a_steer & a) {
    q4a_check_steer(a);
    if (a.rows == 0 || a.n == 0 || a.scale == 0.0f) {
        return;
    }
    void (*k)(const q4a_steer) = &q4k_steer_entry<q4k_steer_nt>;
    Q4_LAUNCH(k, dim3(q4a_steer_groups(a), 1u, 1u), dim3((unsigned) q4k_steer_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_elem(q4g_stream_t s, const q4a_elem & a) {
    q4a_check_elem(a);
    if (a.rows == 0 || a.n == 0) {
        return;
    }
    void (*k)(const q4a_elem) = nullptr;
    switch (a.op) {
#define Q4_CASE(O)                                          \
    case q4_elem_##O:                                       \
        k = &q4k_elem_entry<q4k_elem_nt, q4_elem_##O>;     \
        break;
        Q4G_ELEM_OPS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_elem: unknown op " + std::to_string(a.op));
    }
    Q4_LAUNCH(k, dim3(q4a_elem_groups_x(a), q4a_elem_groups_y(a), 1u), dim3((unsigned) q4k_elem_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_elem_check() {
#define Q4_CASE(O) q4g_check_kernel(&q4k_elem_entry<q4k_elem_nt, q4_elem_##O>, q4k_elem_nt, "q4k_elem<256, " #O ">");
    Q4G_ELEM_OPS(Q4_CASE)
#undef Q4_CASE
    q4g_check_kernel(&q4k_steer_entry<q4k_steer_nt>, q4k_steer_nt, "q4k_steer<64>");
}
