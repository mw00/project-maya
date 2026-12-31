// Project Maya - Maya-Core
//
// gpu/q4g_pfil.cu - the CUDA / HIP / emulation entry point and launcher of the batched prompt path's grouped expert
// GEMM (gpu/q4k_pfil.h; docs/maya-core/GPU_DESIGN.md 4.3, 4.7).
//
//   void q4g_pf_gemm(q4g_stream_t s, const q4a_mm & a);  grid (ceil(n_out / 64), n_tiles): one work-group per
//                                                        64-row tile of one expert and one tile of the dispatch's
//                                                        column list
//   void q4a_check_pf_gemm(const q4a_mm & a, const char * what);   its checks, before anything is queued
//   void q4g_pf_check();                                at context creation (rule R4): every instance the launcher
//                                                      uses runs NT threads on this device
//
// The launcher queues the kernel and checks the launch (Q4G_CHECK on the last error); a bad shape throws q4::error
// before anything is queued.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_moe_ffn's per-expert matmuls. The code here is
// written for this engine.

#include "q4k_pfil.h"

#include "q4k_pfil_amd.h"

#include <string>

#if defined(Q4_GPU_HIP)
// G4's device query (gpu/q4g_gemm.cu): whether the current device runs a matrix-unit body
bool q4g_gemm_mma_supported();
#endif

namespace {

constexpr int q4g_pf_nt = Q4_GEMM_NT;

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pf_gemm_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_gemm<NT, TYPE>(q4_item(), lds, a);
}

#if defined(Q4_GPU_HIP)
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pf_gemm_mma_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_gemm_mma<NT, TYPE>(q4_item(), lds, a);
}
#endif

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

void q4g_pf_gemm(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_pf_gemm(a, "gemm_pf");
#if defined(Q4_GPU_HIP)
    if (q4g_pf_gemm_mma_supported()) {  // the wave32 matrix-unit body where the device runs one (4.3)
        q4g_pf_gemm_mma(s, a);
        return;
    }
#endif
    void (*k)(const q4a_mm) = nullptr;
#define Q4PF_CASE(T) \
    case q4::T_##T: k = &q4k_pf_gemm_entry<q4g_pf_nt, q4::T_##T>; break;
    switch (a.w.type) {
        Q4_WTYPES(Q4PF_CASE)
        default: throw q4::error("gemm_pf: no decoder for type " + std::to_string(a.w.type));
    }
#undef Q4PF_CASE
    const dim3 grid((unsigned) ((a.w.n_out + 63) / 64), (unsigned) a.n_tiles, 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) q4g_pf_nt), q4k_pf_lds(), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_pf_check() {
    q4g_check_kernel(&q4k_pf_gemm_entry<q4g_pf_nt, q4::T_IQ1_S>, q4g_pf_nt, "q4k_pf_gemm<256, IQ1_S>");
    q4g_check_kernel(&q4k_pf_gemm_entry<q4g_pf_nt, q4::T_Q4_K>, q4g_pf_nt, "q4k_pf_gemm<256, Q4_K>");
#if defined(Q4_GPU_HIP)
    if (q4g_pf_gemm_mma_supported()) {
        q4g_check_kernel(&q4k_pf_gemm_mma_entry<q4g_pf_nt, q4::T_IQ1_S>, q4g_pf_nt, "q4k_pf_gemm_mma<256, IQ1_S>");
        q4g_check_kernel(&q4k_pf_gemm_mma_entry<q4g_pf_nt, q4::T_Q8_0>, q4g_pf_nt, "q4k_pf_gemm_mma<256, Q8_0>");
    }
#endif
}

#if defined(Q4_GPU_HIP)
bool q4g_pf_gemm_mma_supported() {
    // MAYA_Q4_GPU_PF=f16 (or 0): the F16 body even where the device runs the matrix units (the A/B of the two, and
    // what a test compares this body against)
    static const bool env_off = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_PF");
        return e != nullptr && (std::strcmp(e, "f16") == 0 || std::strcmp(e, "canon") == 0 || std::strcmp(e, "0") == 0);
    }();
    if (env_off) {
        return false;
    }
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    static int8_t cache[64] = {};
    if (dev >= 0 && dev < 64 && cache[dev] != 0) {
        return cache[dev] == 2;
    }
    const bool ok = q4g_gemm_mma_supported();
    if (dev >= 0 && dev < 64) {
        cache[dev] = ok ? 2 : 1;
    }
    return ok;
}

void q4g_pf_gemm_mma(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_pf_gemm(a, "gemm_pf");
    void (*k)(const q4a_mm) = nullptr;
#define Q4PFM_CASE(T) \
    case q4::T_##T: k = &q4k_pf_gemm_mma_entry<q4g_pf_nt, q4::T_##T>; break;
    switch (a.w.type) {
        Q4_WTYPES(Q4PFM_CASE)
        default: throw q4::error("gemm_pf: no decoder for type " + std::to_string(a.w.type));
    }
#undef Q4PFM_CASE
    const dim3 grid((unsigned) ((a.w.n_out + Q4_PFA_M - 1) / Q4_PFA_M), (unsigned) a.n_tiles, 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) q4g_pf_nt), q4k_pf_mma_lds(), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}
#else
bool q4g_pf_gemm_mma_supported() { return false; }
void q4g_pf_gemm_mma(q4g_stream_t, const q4a_mm &) {
    throw q4::error("gemm_pf_mma: the matrix-unit body is a HIP build's");
}
#endif
