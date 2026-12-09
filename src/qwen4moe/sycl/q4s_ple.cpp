// Project Maya - qwen4moe
//
// q4s_ple.cpp - the SYCL launchers of the PLE kernels (gpu/q4k_ple.h, docs/qwen4moe/GPU_DESIGN.md 4.10): the same
// bodies as gpu/q4g_ple.cu, under icpx -fsycl.
//
//   void q4s_ple_gate(sycl::queue & q, const q4a_ple & a);       the gate, the gated value and the grouped norm of one
//                                                               PLE layer, one 16-group per (t, s) row
//   void q4s_ple_conv(sycl::queue & q, const q4a_ple & a);       the dilated causal convolution, the residual add and
//                                                               the history update, one thread per channel
//
// The kernels are submitted to q (asynchronous); a bad shape throws q4::error before anything is submitted. Every
// kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional aspect), and q4s_ple_check(q)
// checks every instance on the device at context creation (rule R4).

#include "../gpu/q4k_ple.h"

#include <string>

namespace {

// the work-group sizes of the launches (rule R4: the launchers submit exactly NT items); as in gpu/q4g_ple.cu
constexpr int q4s_ple_nt      = 256;
constexpr int q4s_ple_conv_nt = 256;

}  // namespace

// the kernels' names: q4s_ple_check looks them up
template <int NT> class q4s_k_ple_gate;
template <int NT> class q4s_k_ple_conv;

namespace {

template <int NT> void q4s_ple_gate_t(sycl::queue & q, const q4a_ple & a) {
    const int32_t rows = a.seq.T_cap * a.hc;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_ple_gate<NT>>(
            q4s_range((size_t) ((rows + NT / 16 - 1) / (NT / 16)), 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_ple_gate<NT>(q4_item(ndi), q4s_lds_ptr(lds), a); });
    });
}

template <int NT> void q4s_ple_conv_t(sycl::queue & q, const q4a_ple & a) {
    const int32_t d = a.hc * a.n_embd;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_ple_conv<NT>>(q4s_range((size_t) ((d + NT - 1) / NT), 1, 1, NT),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                               q4k_ple_conv<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                           });
    });
}

}  // namespace

void q4s_ple_gate(sycl::queue & q, const q4a_ple & a) {
    q4a_check_ple(a);
    q4s_ple_gate_t<q4s_ple_nt>(q, a);
}

void q4s_ple_conv(sycl::queue & q, const q4a_ple & a) {
    q4a_check_ple_conv(a);
    q4s_ple_conv_t<q4s_ple_conv_nt>(q, a);
}

void q4s_ple_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_ple_gate<q4s_ple_nt>>(q, q4s_ple_nt, "q4k_ple_gate<256>");
    q4s_check_kernel<q4s_k_ple_conv<q4s_ple_conv_nt>>(q, q4s_ple_conv_nt, "q4k_ple_conv<256>");
}
