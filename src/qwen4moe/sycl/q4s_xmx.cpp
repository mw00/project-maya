// Project Maya - qwen4moe
//
// q4s_xmx.cpp - Intel Xe2 (bmg_g21) AOT XMX GEMM launchers (sycl/q4s_xmx.h). Compiled with -DQ4_SYCL_XMX=1 and
// -fsycl-targets=intel_gpu_bmg_g21 when Q4_SYCL_TARGETS includes intel_gpu_bmg_g21; stubs otherwise.

#include "q4s_xmx.h"

#include <string>

#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16

template <int NT, uint32_t TYPE> class q4s_k_xmx_gemm;
template <int NT, uint32_t TYPE> class q4s_k_xmx_pf;

namespace {

constexpr size_t q4s_xmx_lds = (size_t) 64 * Q4_SYCL_XMX_WS * sizeof(uint16_t) +
                               (size_t) Q4_SYCL_XMX_RK * Q4_SYCL_XMX_XS * sizeof(uint16_t) +
                               (size_t) 2 * 64 * sizeof(float) + (size_t) 16 * 128 * sizeof(float) + 128;

template <int NT, uint32_t TYPE> void q4s_xmx_gemm_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc  lds(q4s_lds_size(q4s_xmx_lds), h);
        const size_t gx = (size_t) ((a.w.n_out + 63) / 64);
        const size_t gy = (size_t) ((a.T + 63) / 64);
        h.parallel_for<q4s_k_xmx_gemm<NT, TYPE>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4s_xmx_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT, uint32_t TYPE> void q4s_xmx_pf_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc  lds(q4s_lds_size(q4s_xmx_lds), h);
        const size_t gx = (size_t) ((a.w.n_out + 63) / 64);
        h.parallel_for<q4s_k_xmx_pf<NT, TYPE>>(q4s_range(gx, (size_t) a.n_tiles, 1, NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                   q4s_pf_xmx_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                               });
    });
}

}  // namespace

bool q4s_xmx_ready(sycl::queue & q) {
#    if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace ex = sycl::ext::oneapi::experimental;
    try {
        const sycl::device d = q.get_device();
        if (d.get_info<ex::info::device::architecture>() != ex::architecture::intel_gpu_bmg_g21) {
            return false;
        }
        return sycl::is_compatible<q4s_k_xmx_gemm<Q4_GEMM_NT, q4::T_F32>>(d);
    } catch (const sycl::exception &) {
        return false;
    }
#    else
    (void) q;
    return false;
#    endif
}

void q4s_xmx_gemm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_mma");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#    define Q4_CASE(T)                                         case q4::T_##T:                                            q4s_xmx_gemm_tc<Q4_GEMM_NT, q4::T_##T>(q, a);             break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        default: throw q4::error("q4s_xmx_gemm: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_xmx_pf_gemm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_pf_gemm(a, "gemm_pf");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#    define Q4_CASE(T)                                       case q4::T_##T:                                          q4s_xmx_pf_tc<Q4_GEMM_NT, q4::T_##T>(q, a);             break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        default: throw q4::error("q4s_xmx_pf_gemm: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_xmx_check(sycl::queue & q) {
    if (!q4s_xmx_ready(q)) {
        return;
    }
#    define Q4_CHECK(T)                                                                                                 q4s_check_kernel<q4s_k_xmx_gemm<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4s_xmx_gemm<256, " #T ">");            q4s_check_kernel<q4s_k_xmx_pf<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4s_xmx_pf<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#    undef Q4_CHECK
}

#elif defined(Q4_SYCL_HAS_XMX)

bool q4s_xmx_ready(sycl::queue &) { return false; }
void q4s_xmx_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_gemm: not built for this sub-group size"); }
void q4s_xmx_pf_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_pf_gemm: not built for this sub-group size"); }
void q4s_xmx_check(sycl::queue &) {}

#endif
