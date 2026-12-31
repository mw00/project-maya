// Project Maya - Maya-Core
//
// q4s_gemv.cpp - the SYCL launchers of the GEMV kernels (gpu/q4k_gemv.h, docs/maya-core/GPU_DESIGN.md 4.2): the same
// bodies as gpu/q4g_gemv.cu, under icpx -fsycl.
//
//   void q4s_gemv(sycl::queue & q, const q4a_mm & a);      canonical: every type of Q4_WTYPES, T = 1 to 8
//   void q4s_gemv_q8(sycl::queue & q, const q4a_mm & a);   fast (repeatable off): the types of Q4_WQ8TYPES
//   void q4s_quant_q8(sycl::queue & q, const q4a_mm & a);  the q8 rows of x
//   bool q4s_gemv_supported(uint32_t type);
//   bool q4s_gemv_q8_supported(uint32_t type);
//   void q4s_gemv_check(sycl::queue & q);                  at context creation (rule R4)
//
// The kernels are submitted to q (asynchronous); a bad launch (q4a_check_mm) throws q4::error before anything is
// submitted. Every kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional aspect).

#include "../gpu/q4k_gemv.h"

#include <string>

// the kernels' names: q4s_gemv_check looks them up
template <int NT, uint32_t TYPE, int TC> class q4s_k_gemv;
template <int NT, uint32_t TYPE, int TC> class q4s_k_gemv_q8;
template <int NT> class q4s_k_quant_q8;

namespace {

constexpr int q4s_gemv_rows = Q4_GEMV_NT / 16;  // rows per work-group

template <int NT, uint32_t TYPE, int TC> void q4s_gemv_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_gemv<NT, TYPE, TC>>(
            q4s_range((size_t) ((a.w.n_out + q4s_gemv_rows - 1) / q4s_gemv_rows), 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_gemv<NT, TYPE, TC>(q4_item(ndi), q4s_lds_ptr(lds), a); });
    });
}

template <int NT, uint32_t TYPE, int TC> void q4s_gemv_q8_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_gemv_q8<NT, TYPE, TC>>(
            q4s_range((size_t) ((a.w.n_out + q4s_gemv_rows - 1) / q4s_gemv_rows), 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_gemv_q8<NT, TYPE, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <uint32_t TYPE> void q4s_gemv_t(sycl::queue & q, const q4a_mm & a) {
    switch (q4_gemv_tc(a.T)) {
        case 1: q4s_gemv_tc<Q4_GEMV_NT, TYPE, 1>(q, a); break;
        case 2: q4s_gemv_tc<Q4_GEMV_NT, TYPE, 2>(q, a); break;
        case 4: q4s_gemv_tc<Q4_GEMV_NT, TYPE, 4>(q, a); break;
        default: q4s_gemv_tc<Q4_GEMV_NT, TYPE, 8>(q, a); break;
    }
}

template <uint32_t TYPE> void q4s_gemv_q8_t(sycl::queue & q, const q4a_mm & a) {
    switch (q4_gemv_tc(a.T)) {
        case 1: q4s_gemv_q8_tc<Q4_GEMV_NT, TYPE, 1>(q, a); break;
        case 2: q4s_gemv_q8_tc<Q4_GEMV_NT, TYPE, 2>(q, a); break;
        case 4: q4s_gemv_q8_tc<Q4_GEMV_NT, TYPE, 4>(q, a); break;
        default: q4s_gemv_q8_tc<Q4_GEMV_NT, TYPE, 8>(q, a); break;
    }
}

}  // namespace

bool q4s_gemv_supported(uint32_t type) {
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes);
}

bool q4s_gemv_q8_supported(uint32_t type) {
    return q4q_has(type);
}

void q4s_gemv(sycl::queue & q, const q4a_mm & a) {
    q4a_check_mm(a, "gemv");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                     \
    case q4::T_##T:                    \
        q4s_gemv_t<q4::T_##T>(q, a);   \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_gemv: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_gemv_q8(sycl::queue & q, const q4a_mm & a) {
    q4a_check_mm(a, "gemv_q8");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                       \
    case q4::T_##T:                      \
        q4s_gemv_q8_t<q4::T_##T>(q, a);  \
        break;
        Q4_WQ8TYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_gemv_q8: no integer decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_quant_q8(sycl::queue & q, const q4a_mm & a) {
    q4a_check_mm(a, "quant_q8");
    const size_t nb = (size_t) (a.w.n_in / 32);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_quant_q8<Q4_GEMV_NT>>(
            q4s_range((nb + q4s_gemv_rows - 1) / q4s_gemv_rows, (size_t) a.T, 1, Q4_GEMV_NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                q4k_quant_q8<Q4_GEMV_NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

void q4s_gemv_check(sycl::queue & q) {
#define Q4_CHECK_TC(T, TC)                                                                            \
    q4s_check_kernel<q4s_k_gemv<Q4_GEMV_NT, q4::T_##T, TC>>(q, Q4_GEMV_NT, "q4k_gemv<256, " #T ", " #TC ">");
#define Q4_CASE(T) Q4_CHECK_TC(T, 1) Q4_CHECK_TC(T, 2) Q4_CHECK_TC(T, 4) Q4_CHECK_TC(T, 8)
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
#define Q4_CHECK_TC(T, TC)                                                                            \
    q4s_check_kernel<q4s_k_gemv_q8<Q4_GEMV_NT, q4::T_##T, TC>>(q, Q4_GEMV_NT,                         \
                                                               "q4k_gemv_q8<256, " #T ", " #TC ">");
#define Q4_CASE(T) Q4_CHECK_TC(T, 1) Q4_CHECK_TC(T, 2) Q4_CHECK_TC(T, 4) Q4_CHECK_TC(T, 8)
    Q4_WQ8TYPES(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
    q4s_check_kernel<q4s_k_quant_q8<Q4_GEMV_NT>>(q, Q4_GEMV_NT, "q4k_quant_q8<256>");
}
