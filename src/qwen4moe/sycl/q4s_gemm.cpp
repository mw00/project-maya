// Project Maya - qwen4moe
//
// q4s_gemm.cpp - the SYCL launchers of the GEMM kernels (gpu/q4k_gemm.h, docs/qwen4moe/GPU_DESIGN.md 4.3): the same
// bodies as gpu/q4g_gemm.cu, under icpx -fsycl.
//
//   void q4s_gemm(sycl::queue & q, const q4a_mm & a);      canonical: every type of Q4_WTYPES, T >= 1
//   void q4s_gemm_f16(sycl::queue & q, const q4a_mm & a);  the F16 fast path (repeatable off)
//   void q4s_gemm_mma(sycl::queue & q, const q4a_mm & a);  the XMX body of sycl/q4s_xmx.h where the build carries it
//                                                          (Q4_SYCL_XMX: an all-AOT Xe2 build, 4.3), else q4k_gemm_f16
//   bool q4s_gemm_supported(uint32_t type);
//   bool q4s_gemm_mma_supported();
//   void q4s_gemm_check(sycl::queue & q);                  at context creation (rule R4)
//
// The kernels are submitted to q (asynchronous); a bad launch (q4a_check_gemm) throws q4::error before anything is
// submitted. Every kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional aspect).

#include "../gpu/q4k_gemm.h"

#include "q4s_xmx.h"

#include <string>

// the kernels' names: q4s_gemm_check looks them up
template <int NT, uint32_t TYPE> class q4s_k_gemm;
template <int NT, uint32_t TYPE> class q4s_k_gemm_f16;
template <int NT, uint32_t TYPE> class q4s_k_gemm_mma;

namespace {

constexpr int q4s_gemm_rows = 16;  // the canonical tile
constexpr int q4s_gemm_big  = 64;  // the F16 and matrix-unit tile

size_t q4s_gemm_lds(int n_in) {
    return (size_t) 16 * (size_t) q4k_gemm_xcol(q4_seg_len(n_in)) * sizeof(float);
}

constexpr size_t q4s_gemm_f16_lds =
    (size_t) 2 * 64 * (Q4_GEMM_F16_R + 2) * sizeof(uint16_t) + (size_t) (2 * 64 + Q4_GEMM_NT) * sizeof(float);

#if defined(Q4_SYCL_XMX)
// the XMX body's group-local memory: two staged tiles, the two scale arrays, the sub-groups' results (plus alignment)
constexpr size_t q4s_gemm_mma_lds = (size_t) 2 * 64 * Q4_SYCL_XMX_WS * sizeof(uint16_t) +
                                    (size_t) Q4_SYCL_XMX_RK * Q4_SYCL_XMX_XS * sizeof(uint16_t) +
                                    (size_t) 2 * 64 * sizeof(float) + (size_t) 16 * Q4_SYCL_XMX_TILES * 128 * sizeof(float) +
                                    128;
#else
constexpr size_t q4s_gemm_mma_lds = q4s_gemm_f16_lds;
#endif

template <int NT, uint32_t TYPE> void q4s_gemm_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_gemm_lds(a.w.n_in)), h);
        const size_t gx = (size_t) ((a.w.n_out + q4s_gemm_rows - 1) / q4s_gemm_rows);
        // a grouped launch (4.7): one work-group per 16-column block of every tile (<= 64 columns: four blocks)
        const size_t gy = a.tiles != nullptr ? (size_t) (4 * a.n_tiles)
                                             : (size_t) ((a.T + q4s_gemm_rows - 1) / q4s_gemm_rows);
        h.parallel_for<q4s_k_gemm<NT, TYPE>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gemm<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT, uint32_t TYPE> void q4s_gemm_f16_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_gemm_f16_lds), h);
        const size_t gx = (size_t) ((a.w.n_out + q4s_gemm_big - 1) / q4s_gemm_big);
        const size_t gy = (size_t) ((a.T + q4s_gemm_big - 1) / q4s_gemm_big);
        h.parallel_for<q4s_k_gemm_f16<NT, TYPE>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gemm_f16<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT, uint32_t TYPE> void q4s_gemm_mma_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_gemm_mma_lds), h);
        const size_t gx = (size_t) ((a.w.n_out + q4s_gemm_big - 1) / q4s_gemm_big);
        const size_t gy = (size_t) ((a.T + q4s_gemm_big - 1) / q4s_gemm_big);
        h.parallel_for<q4s_k_gemm_mma<NT, TYPE>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
#if defined(Q4_SYCL_XMX)
            q4s_xmx_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
#else
            q4k_gemm_f16<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
#endif
        });
    });
}

}  // namespace

bool q4s_gemm_supported(uint32_t type) {
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes);
}

bool q4s_gemm_mma_supported() {
#if defined(Q4_SYCL_XMX)
    return true;
#else
    return false;  // this build's q4s_gemm_mma is the F16 path (4.3: XMX is an all-AOT Xe2 build)
#endif
}

void q4s_gemm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                   \
    case q4::T_##T:                  \
        q4s_gemm_tc<Q4_GEMM_NT, q4::T_##T>(q, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_gemm: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_gemm_f16(sycl::queue & q, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_f16");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                       \
    case q4::T_##T:                      \
        q4s_gemm_f16_tc<Q4_GEMM_NT, q4::T_##T>(q, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_gemm_f16: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_gemm_mma(sycl::queue & q, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_mma");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                       \
    case q4::T_##T:                      \
        q4s_gemm_mma_tc<Q4_GEMM_NT, q4::T_##T>(q, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_gemm_mma: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_gemm_check(sycl::queue & q) {
#define Q4_CHECK(T) q4s_check_kernel<q4s_k_gemm<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4k_gemm<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
#define Q4_CHECK(T) \
    q4s_check_kernel<q4s_k_gemm_f16<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4k_gemm_f16<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
#define Q4_CHECK(T) \
    q4s_check_kernel<q4s_k_gemm_mma<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4k_gemm_mma<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
}
