// Project Maya - Maya-Core
//
// q4s_pfil.cpp - the SYCL launcher of the batched prompt path's grouped expert GEMM (gpu/q4k_pfil.h;
// docs/maya-core/GPU_DESIGN.md 4.3, 4.7). One work-group per 64-row tile of one expert and one tile of the
// dispatch's column list; the same body and launch geometry as gpu/q4g_pfil.cu.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_moe_ffn's per-expert matmuls. The code here is
// written for this engine.

#include "../gpu/q4k_pfil.h"
#include "q4s_xmx.h"

#include <string>

void q4s_gemm(sycl::queue & q, const q4a_mm & a);

template <int NT, uint32_t TYPE> class q4s_k_pf_gemm;

namespace {

constexpr int q4s_pf_nt = Q4_GEMM_NT;

template <int NT, uint32_t TYPE> void q4s_pf_gemm_t(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_pf_lds()), h);
        const size_t gx = (size_t) ((a.w.n_out + 63) / 64);
        h.parallel_for<q4s_k_pf_gemm<NT, TYPE>>(q4s_range(gx, (size_t) a.n_tiles, 1, NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                   q4k_pf_gemm<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                               });
    });
}

}  // namespace

void q4a_check_pf_gemm(const q4a_mm & a, const char * what) {
    int         qk = 0, bytes = 0;
    std::string why;
    if (!q4d_block_of(a.w.type, qk, bytes)) {
        why = "no decoder for this type";
    } else if (a.w.n_in <= 0 || a.w.n_out < 0 || a.w.n_in % qk != 0) {
        why = "n_in must be a positive multiple of the block size";
    } else if (a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.T < 1 || a.T > 65535) {
        why = "T must be 1 to 65535";
    } else if (a.tiles == nullptr || a.cols == nullptr) {
        why = "a grouped launch needs tiles and cols";
    } else if (a.n_tiles <= 0 || a.n_tiles > 65535) {
        why = "n_tiles must be 1 to 65535 (the launch's y dimension)";
    } else if (a.max_experts <= 0) {
        why = "a grouped launch needs max_experts > 0";
    } else if (a.x == nullptr || a.y == nullptr || (a.w.data == nullptr && a.w.experts == nullptr)) {
        why = "missing x, y or weight";
    } else if (a.ldx < a.w.n_in) {
        why = "ldx is smaller than a row of x";
    } else if (a.epi < q4_epi_none || a.epi > q4_epi_scale_silu_lo) {
        why = "unknown epilogue";
    } else if (a.epi == q4_epi_col && a.col_scale == nullptr) {
        why = "q4_epi_col needs col_scale";
    } else if (a.epi == q4_epi_scale_silu_lo) {
        why = "the grouped prompt body takes no scale_silu_lo epilogue";
    } else if (a.ldy < a.w.n_out) {
        why = "ldy is smaller than a row of y";
    }
    if (!why.empty()) {
        throw q4::error(std::string(what) + ": " + why + " (type " + std::to_string(a.w.type) + ", n_in " +
                        std::to_string(a.w.n_in) + ", n_out " + std::to_string(a.w.n_out) + ", T " +
                        std::to_string(a.T) + ", n_tiles " + std::to_string(a.n_tiles) + ")");
    }
}

void q4s_pf_gemm(sycl::queue & q, const q4a_mm & a) {
    if (q4s_xmx_ready(q)) {
        q4s_xmx_pf_gemm(q, a);
        return;
    }
    q4a_check_pf_gemm(a, "gemm_pf");
    if (a.w.n_out == 0) {
        return;
    }
    if (!q4s_slm_fits(q, q4k_pf_lds())) {
        q4s_gemm(q, a);
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                       \
    case q4::T_##T:                      \
        q4s_pf_gemm_t<q4s_pf_nt, q4::T_##T>(q, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("gemm_pf: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_pf_check(sycl::queue & q) {
#define Q4_CASE(T) \
    q4s_check_kernel<q4s_k_pf_gemm<q4s_pf_nt, q4::T_##T>>(q, q4s_pf_nt, "q4k_pf_gemm<256, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
}
