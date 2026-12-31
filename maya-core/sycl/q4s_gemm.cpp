// Project Maya - Maya-Core
//
// q4s_gemm.cpp - the SYCL launchers of the GEMM kernels (gpu/q4k_gemm.h, docs/maya-core/GPU_DESIGN.md 4.3): the same
// bodies as gpu/q4g_gemm.cu, under icpx -fsycl.

#include "../gpu/q4k_gemm.h"
#include "../gpu/q4k_gemv.h"

#include "q4s_xmx.h"

#include <string>

template <int NT, uint32_t TYPE> class q4s_k_gemm;
template <int NT, uint32_t TYPE> class q4s_k_gemm_f16;

namespace {

constexpr int q4s_gemm_rows = 16;  // the canonical tile
constexpr int q4s_gemm_big  = 64;  // the F16 and matrix-unit tile

size_t q4s_gemm_lds(int n_in) {
    return (size_t) 16 * (size_t) q4k_gemm_xcol(q4_seg_len(n_in)) * sizeof(float);
}

constexpr size_t q4s_gemm_f16_lds =
    (size_t) 2 * 64 * (Q4_GEMM_F16_R + 2) * sizeof(uint16_t) + (size_t) (2 * 64 + Q4_GEMM_NT) * sizeof(float);

template <int NT, uint32_t TYPE> void q4s_gemm_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc  lds(q4s_lds_size(q4s_gemm_lds(a.w.n_in)), h);
        const size_t gx = (size_t) ((a.w.n_out + q4s_gemm_rows - 1) / q4s_gemm_rows);
        const size_t gy = a.tiles != nullptr ? (size_t) (4 * a.n_tiles)
                                             : (size_t) ((a.T + q4s_gemm_rows - 1) / q4s_gemm_rows);
        h.parallel_for<q4s_k_gemm<NT, TYPE>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gemm<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT, uint32_t TYPE> void q4s_gemm_f16_tc(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc  lds(q4s_lds_size(q4s_gemm_f16_lds), h);
        const size_t gx = (size_t) ((a.w.n_out + q4s_gemm_big - 1) / q4s_gemm_big);
        const size_t gy = (size_t) ((a.T + q4s_gemm_big - 1) / q4s_gemm_big);
        h.parallel_for<q4s_k_gemm_f16<NT, TYPE>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_gemm_f16<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

}  // namespace

bool q4s_gemm_supported(uint32_t type) {
    if (type == q4::T_I8G128) {
        return true;
    }
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes);
}

bool q4s_gemm_mma_supported() {
#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)
    return true;
#else
    return false;
#endif
}

void q4s_gemm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm");
    if (a.w.n_out == 0) {
        return;
    }
    if (a.tiles == nullptr && !q4s_slm_fits(q, q4s_gemm_lds(a.w.n_in))) {
        // Dynamic SLM cap (#1927): fall back to zero-SLM chunked canonical GEMV when GEMM tile exceeds SLM cap.
        for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
            q4a_mm c = a;
            c.T      = (a.T - t0 < 8) ? (a.T - t0) : 8;
            if (a.cols != nullptr) {
                c.cols = a.cols + t0;
            } else {
                c.x = a.x + (int64_t) t0 * a.ldx;
                c.y = a.y + (int64_t) t0 * a.ldy;
                if (a.y2 != nullptr) {
                    c.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                }
                if (a.col_scale != nullptr) {
                    c.col_scale = a.col_scale + t0;
                }
            }
            q4s_gemv(q, c);
        }
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                                   case q4::T_##T:                                      q4s_gemm_tc<Q4_GEMM_NT, q4::T_##T>(q, a);         break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4s_gemm: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_gemm_f16(sycl::queue & q, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_f16");
    if (a.w.n_out == 0) {
        return;
    }
    if (!q4s_slm_fits(q, q4s_gemm_f16_lds)) {
        q4s_gemm(q, a);
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                                       case q4::T_##T:                                          q4s_gemm_f16_tc<Q4_GEMM_NT, q4::T_##T>(q, a);         break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4s_gemm_f16: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_gemm_mma(sycl::queue & q, const q4a_mm & a) {
    if (q4s_xmx_ready(q)) {
        q4s_xmx_gemm(q, a);
        return;
    }
    q4s_gemm_f16(q, a);
}

void q4s_gemm_check(sycl::queue & q) {
#define Q4_CHECK(T) q4s_check_kernel<q4s_k_gemm<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4k_gemm<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
#define Q4_CHECK(T)     q4s_check_kernel<q4s_k_gemm_f16<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4k_gemm_f16<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
    q4s_xmx_check(q);
}
