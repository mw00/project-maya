// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// q4t_metal.h - the Metal twins of the kernel tests: tests/qwen4moe/gpu/test_<name>.cpp, built by
// tests/qwen4moe/metal/test_<name>_metal.cpp with the host side of the emulation (-DQ4_GPU_EMU: the body headers'
// launch helpers, the CPU twins of the tests) and Q4_TEST_METAL, include this header where they include the CUDA
// launchers (gpu/q4g_<name>.cu). It defines the q4g_* launchers the tests call over the Metal backend's own
// (src/qwen4moe/metal/q4m_launch.h), so a test's kernels run on the Mac's GPU against the same twins and bars; its
// device memory and copies are the backend's (q4_test_util.h's Metal branch). The kernel checks of context creation
// (q4g_*_check) are the Metal pipelines' own (q4m_ops_base::launch checks each one's work-group size): they pass here.
// A test's own kernels (q4t::launch) do not run on Metal and report so.
#pragma once

#if !defined(Q4_TEST_METAL) || !defined(Q4_GPU_EMU)
#    error "q4t_metal.h: the Metal twins of the kernel tests build with -DQ4_TEST_METAL -DQ4_GPU_EMU"
#endif

#include "gpu/q4a_selftest.h"
#include "gpu/q4k_decode.h"  // q4a_decode_all
#include "metal/q4m_ctx.h"
#include "metal/q4m_launch.h"
#include "q4_dev_forward.h"
#include "q4_test_util.h"

// the suites print the backend they run on
#undef Q4_GPU_BACKEND
#define Q4_GPU_BACKEND "metal"

#define Q4T_M q4t::metal_ops(), q4t::metal_launch

// gpu/q4g_decode.cu
inline void q4g_decode_rows(q4g_stream_t, const q4a_decode & a) { q4m_decode_rows(Q4T_M, a); }
inline void q4g_decode_rows(q4g_stream_t, const q4a_mm & a) { q4m_decode_rows(Q4T_M, q4a_decode_all(a)); }
inline bool q4g_decode_supported(uint32_t type) { return q4m_type_supported(type); }
inline void q4g_decode_check() {}
// gpu/q4g_gemv.cu, gpu/q4g_gemm.cu: the canonical bodies (the q8 and F16 / matrix-unit paths are not built on Metal)
inline void q4g_gemv(q4g_stream_t, const q4a_mm & a) { q4m_gemv(Q4T_M, a); }
inline void q4g_quant_q8(q4g_stream_t, const q4a_mm & a) { q4m_quant_q8(Q4T_M, a); }
inline bool q4g_gemv_supported(uint32_t type) { return q4m_type_supported(type); }
inline bool q4g_gemv_q8_supported(uint32_t) { return false; }
inline void q4g_gemv_q8(q4g_stream_t, const q4a_mm &) { throw q4::error("gemv_q8: not built on Metal"); }
inline void q4g_gemv_check() {}
inline void q4g_gemm(q4g_stream_t, const q4a_mm & a) { q4m_gemm(Q4T_M, a); }
inline bool q4g_gemm_supported(uint32_t type) { return q4m_type_supported(type); }
inline bool q4g_gemm_mma_supported() { return false; }
inline void q4g_gemm_f16(q4g_stream_t, const q4a_mm &) { throw q4::error("gemm_f16: not built on Metal"); }
inline void q4g_gemm_mma(q4g_stream_t, const q4a_mm &) { throw q4::error("gemm_mma: not built on Metal"); }
inline void q4g_gemm_check() {}
// gpu/q4g_norm.cu, gpu/q4g_elem.cu
inline void q4g_norm(q4g_stream_t, const q4a_norm & a) { q4m_norm(Q4T_M, a); }
inline void q4g_rope(q4g_stream_t, const q4a_rope & a) { q4m_rope(Q4T_M, a); }
inline void q4g_norm_check() {}
inline void q4g_elem(q4g_stream_t, const q4a_elem & a) { q4m_elem(Q4T_M, a); }
inline void q4g_steer(q4g_stream_t, const q4a_steer & a) { q4m_steer(Q4T_M, a); }
inline void q4g_elem_check() {}
// gpu/q4g_hc.cu
inline void q4g_hc_up_mix(q4g_stream_t, const q4a_hc_mix & a) { q4m_hc_up_mix(Q4T_M, a); }
inline void q4g_hc_combine(q4g_stream_t, const q4a_hc_combine & a, bool) { q4m_hc_combine(Q4T_M, a); }
inline void q4g_hc_check() {}
// gpu/q4g_moe.cu
inline void q4g_router(q4g_stream_t, const q4a_router & a) { q4m_router(Q4T_M, a); }
inline void q4g_moe_up(q4g_stream_t, const q4a_moe & a) { q4m_moe_up(Q4T_M, a); }
inline void q4g_moe_down(q4g_stream_t, const q4a_moe & a) { q4m_moe_down(Q4T_M, a); }
inline void q4g_moe_count(q4g_stream_t, const q4a_moe & a) { q4m_moe_count(Q4T_M, a); }
inline void q4g_moe_scan(q4g_stream_t, const q4a_moe & a) { q4m_moe_scan(Q4T_M, a); }
inline void q4g_moe_fill(q4g_stream_t, const q4a_moe & a) { q4m_moe_fill(Q4T_M, a); }
inline void q4g_moe_up_slots(q4g_stream_t, const q4a_moe & a) { q4m_moe_up_slots(Q4T_M, a); }
inline void q4g_moe_down_slots(q4g_stream_t, const q4a_moe & a) { q4m_moe_down_slots(Q4T_M, a); }
inline void q4g_moe_combine(q4g_stream_t, const q4a_moe & a) { q4m_moe_combine(Q4T_M, a); }
inline void q4g_moe_check() {}
// gpu/q4g_attn.cu, gpu/q4g_qsa.cu
inline void q4g_attn_prep(q4g_stream_t, const q4a_attn_prep & a) { q4m_attn_prep(Q4T_M, a); }
inline void q4g_attn(q4g_stream_t, const q4a_attn & a, int ta) { q4m_attn(Q4T_M, a, ta); }
inline void q4g_attn_check() {}
inline void q4g_qsa_pool(q4g_stream_t, const q4a_qsa_pool & a, int pools_cap) { q4m_qsa_pool(Q4T_M, a, pools_cap); }
inline void q4g_qsa_select(q4g_stream_t, const q4a_qsa_sel & a, int max_pools, int ta) {
    q4m_qsa_select(Q4T_M, a, max_pools, ta);
}
inline void q4g_qsa_check() {}
// gpu/q4g_gdn.cu (no header declares these)
inline void q4g_gdn_conv(q4g_stream_t, const q4a_gdn & a) { q4m_gdn_conv(Q4T_M, a); }
inline void q4g_gdn_prep(q4g_stream_t, const q4a_gdn & a) { q4m_gdn_prep(Q4T_M, a); }
inline void q4g_gdn_scan(q4g_stream_t, const q4a_gdn & a) { q4m_gdn_scan(Q4T_M, a); }
inline void q4g_gdn_wy(q4g_stream_t, const q4a_gdn & a) { q4m_gdn_wy(Q4T_M, a); }
inline void q4g_gdn_out(q4g_stream_t, const q4a_gdn & a) { q4m_gdn_out(Q4T_M, a); }
inline void q4g_gdn_check() {}
// gpu/q4g_ple.cu
inline void q4g_ple_gate(q4g_stream_t, const q4a_ple & a) { q4m_ple_gate(Q4T_M, a); }
inline void q4g_ple_conv(q4g_stream_t, const q4a_ple & a) { q4m_ple_conv(Q4T_M, a); }
inline void q4g_ple_check() {}
// gpu/q4g_head.cu
inline void q4g_embed(q4g_stream_t, const q4a_head & a) { q4m_embed(Q4T_M, a); }
inline void q4g_mtp_in(q4g_stream_t, const q4a_head & a) { q4m_mtp_in(Q4T_M, a); }
inline void q4g_draft_pick(q4g_stream_t, const q4a_head & a) { q4m_draft_pick(Q4T_M, a); }
inline void q4g_head_check() {}
// gpu/q4g_selftest.cu (G0): the error code of the CUDA launcher, Success or a refusal
inline q4g_error_t q4g_selftest(int nt, int n_groups, const float * x, float * tf, int * ti, float * gf, int * gi,
                                int * info, q4g_stream_t) {
    q4a_selftest a;
    a.nt       = nt;
    a.n_groups = n_groups;
    a.x        = x;
    a.tf       = tf;
    a.ti       = ti;
    a.gf       = gf;
    a.gi       = gi;
    a.info     = info;
    try {
        q4m_selftest(q4t::metal_ops(), q4t::metal_launch, a);
        q4t::metal_ops().sync(q4t::metal_launch);
    } catch (const q4::error &) {
        return Q4G(ErrorInvalidValue);
    }
    return Q4G(Success);
}
inline q4g_error_t q4g_selftest(q4g_stream_t s, const q4a_selftest & a) {
    return q4g_selftest(a.nt, a.n_groups, a.x, a.tf, a.ti, a.gf, a.gi, a.info, s);
}
inline void q4g_selftest_check() {}

#undef Q4T_M
