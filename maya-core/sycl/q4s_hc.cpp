// Project Maya - Maya-Core
//
// q4s_hc.cpp - the SYCL launchers of the hyper-connection kernels (gpu/q4k_hc.h, docs/maya-core/GPU_DESIGN.md 4.6):
// the same bodies as gpu/q4g_hc.cu, under icpx -fsycl.
//
//   void q4s_hc_up_mix(sycl::queue & q, const q4a_hc_mix & a);      the stream mixer; grid (ceil(n_embd/16), T)
//   void q4s_hc_combine(sycl::queue & q, const q4a_hc_combine & a); the residual scatter; grid T*hc*n_embd/256
//
// The kernels are submitted to q (asynchronous); a bad shape or a type without a decoder throws q4::error before
// anything is submitted. Every kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional
// aspect), and q4s_hc_check(q) checks every instance on the device at context creation (rule R4).

#include "../gpu/q4k_hc.h"

#include <string>

namespace {

// the work-group size of every hyper-connection launch (rule R4: the launchers launch exactly NT items)
constexpr int q4s_hc_mix_nt     = 256;
constexpr int q4s_hc_combine_nt = 256;

}  // namespace

// the kernels' names: q4s_hc_check looks them up
template <int NT, uint32_t TYPE> class q4s_k_hc_up_mix;
template <int NT> class q4s_k_hc_mix_gate;
template <int NT> class q4s_k_hc_combine;

namespace {

template <int NT, uint32_t TYPE> void q4s_hc_up_mix_t(sycl::queue & q, const q4a_hc_mix & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_hc_up_mix<NT, TYPE>>(
            q4s_range((size_t) ((a.n_embd + 15) / 16), (size_t) a.T, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_hc_up_mix<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a); });
    });
}

template <int NT> void q4s_hc_combine_t(sycl::queue & q, const q4a_hc_combine & a) {
    const size_t n = (size_t) a.T * (size_t) a.hc * (size_t) a.n_embd;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_hc_combine<NT>>(q4s_range((n + NT - 1) / NT, 1, 1, NT),
                                             [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                 q4k_hc_combine<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                             });
    });
}

}  // namespace

void q4s_hc_up_mix(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    switch (a.w_up.type) {
#define Q4_CASE(T)                                                  \
    case q4::T_##T:                                                 \
        q4s_hc_up_mix_t<q4s_hc_mix_nt, q4::T_##T>(q, a);             \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_hc_up_mix: no decoder for type " + std::to_string(a.w_up.type));
    }
}

void q4s_hc_mix_gate(sycl::queue & q, const q4a_hc_mix_gate & a) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    const size_t tot = (size_t) a.T * (size_t) a.n_embd;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_hc_mix_gate<q4s_hc_mix_nt>>(
            q4s_range((tot + q4s_hc_mix_nt - 1) / q4s_hc_mix_nt, 1, 1, q4s_hc_mix_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_hc_mix_nt) {
                q4k_hc_mix_gate<q4s_hc_mix_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

void q4s_hc_combine(sycl::queue & q, const q4a_hc_combine & a) {
    q4a_check_hc_combine(a);
    q4s_hc_combine_t<q4s_hc_combine_nt>(q, a);
}

void q4s_hc_check(sycl::queue & q) {
#define Q4_CASE(T)                                                                                       \
    q4s_check_kernel<q4s_k_hc_up_mix<q4s_hc_mix_nt, q4::T_##T>>(q, q4s_hc_mix_nt, "q4k_hc_up_mix<256, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    q4s_check_kernel<q4s_k_hc_combine<q4s_hc_combine_nt>>(q, q4s_hc_combine_nt, "q4k_hc_combine<256>");
    q4s_check_kernel<q4s_k_hc_mix_gate<q4s_hc_mix_nt>>(q, q4s_hc_mix_nt, "q4k_hc_mix_gate<256>");
}
