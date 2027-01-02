// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// gpu/q4g_backend.cu - the CUDA/HIP q4_dev_ops (docs/maya-core/GPU_DESIGN.md 3.1, 3.10; row G12 of section 8): the
// device context of gpu/q4g_ctx.h plus a launcher per kernel family, and make_gpu_dev_ops / make_gpu_backend. The
// families of the landed packages go to their launchers (G2 decode, G3 GEMV, G5 norms and elementwise, G6 HC,
// G7 MoE, G8 attention and QSA, G9 GDN, G10 PLE; the prefill dispatch (4.7) groups a chunk's slots by expert); a family whose
// package has not landed throws "not built" here, and the schedule (q4_dev_forward.cpp) runs G12's own fallback
// kernels for it instead (fb, below; their bodies in gpu/q4k_fb.h, shared with sycl/q4s_backend.cpp): small,
// correct, not fast. The same source builds as CUDA, as HIP and under the CPU emulation
// (tests/maya-core/gpu/test_backend.cpp includes it); its SYCL twin is sycl/q4s_backend.cpp.
//
// mm: a prompt (T > 8, contiguous columns) of a type G4's GEMM takes goes to q4g_gemm (bit for bit the GEMV's column),
// or, for a weight class the fast mask lets through and from the size on where it wins, to q4g_gemm_f16 / q4g_gemm_mma
// (4.3). Shorter cuts (T <= 8) go column by column: with set_fast(true) the fast GEMV family (gpu/q4k_gemvf.h) where
// the type has one, else G3's dp4a path for Q4_WQ8TYPES (both quantise the activations once for the cut first).
// Gathered columns (cols) keep the canonical path; the grouped ones (tiles) take q4g_pf_gemm when the prompt switch and
// MAYA_Q4_GPU_GEMM let it, and the canonical grouped GEMM otherwise.

#include "../q4_fitq_scratch.h"
#include "../q4_dev_forward.h"
#include "../q4_dev_hcfast.h"
#include "../q4_dev_mm_multi.h"
#include "../q4_exact.h"
#include "q4a_attn.h"
#include "q4a_selftest.h"
#include "q4g_ctx.h"
#if !defined(Q4_GPU_EMU)
#include "q4g_exl3_fast.h"
#include "q4g_ik2_exl3.h"
#include "q4g_prefill_h7.h"
#include "q4g_rdna_h41i.h"
#include "q4g_v1243_ds4_hy4.h"
#include "q4g_v1243_nc_ik2.h"
#endif
#include "q4g_p4.h"
#include "q4g_topp.h"
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
#    include "q4g_tp_allreduce.h"
#endif
#include "q4k_decode.h"
#include "q4k_attn.h"
#include "q4k_attn_fast.h"
#include "q4k_attn_pf.h"
#include "q4k_elem.h"
#include "q4k_fb.h"
#include "q4k_gdn.h"
#include "q4k_gdn_fast.h"
#include "q4k_gemv.h"
#include "q4k_gemvf.h"
#include "q4k_gemvp.h"
#include "q4k_dec_mm.h"
#include "q4k_i8g128_imma.h"
#include "q4k_gemvx.h"
#include "q4k_gemm_tc.h"
#include "q4k_pf_tc.h"
#include "q4k_hc.h"
#include "q4k_head.h"
#include "q4k_hcfast.h"
#include "q4k_moe.h"
#include "q4k_moe_pf_epi.h"
#include "q4k_moefast.h"
#include "q4k_norm.h"
#include "q4k_pfil.h"
#include "q4k_ple.h"
#include "q4k_qsa.h"
#include "q4k_selftest.h"
#include "q4k_sm75_tc_check.h"
#include "q4k_w12.h"
#include "q4k_w34.h"
#include "q4k_hy4.h"
#include "q4k_w567.h"
#include "q4k_w8.h"
#include "q4k_glm53.h"
#if defined(__CUDACC__) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
#    include "q4g_sm120a.cuh"
#endif
#include "q4k_ds4.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

// A09: Shared generation + write-version + queue + producer keyed deferred Q8 scratch hit predicate
// (guards against reallocation, address reuse, ANY intervening write to X or q8 scratch, cross-queue misuse,
// and unproved producer/consumer pairs).
enum q4g_q8_producer_tag : uint8_t {
    Q4G_Q8_PROD_NONE     = 0u,
    Q4G_Q8_PROD_MM_I8    = 1u,
    Q4G_Q8_PROD_HC_NORM  = 2u,
    Q4G_Q8_PROD_TEST_EMU = 3u,
};

inline bool q4g_deferred_q8_hit(const float * cached_x, const uint8_t * cached_xq, int32_t cached_T,
                                int32_t cached_n_in, int32_t cached_ldx, int cached_dev, int cached_queue,
                                uint64_t cached_gen, uint64_t cached_x_ver, uint64_t cached_q8_ver,
                                uint8_t cached_producer, const float * x, const uint8_t * xq, int32_t T,
                                int32_t n_in, int32_t ldx, int dev, int queue, uint64_t live_gen,
                                uint64_t live_x_ver, uint64_t live_q8_ver,
                                uint8_t allowed_producers_mask) noexcept {
    return cached_x != nullptr && cached_x == x && cached_xq == xq && cached_T == T && cached_n_in == n_in &&
           cached_ldx == ldx && cached_dev == dev && cached_queue == queue && cached_gen != 0u &&
           cached_gen == live_gen && cached_x_ver != 0u && cached_x_ver == live_x_ver && cached_q8_ver != 0u &&
           cached_q8_ver == live_q8_ver && cached_producer != Q4G_Q8_PROD_NONE &&
           ((allowed_producers_mask & (uint8_t) (1u << cached_producer)) != 0u);
}

// J13: Shared SM 70 Volta narrow-tile and fused-SwiGLU type policy (defined in gpu/q4g_pf_tc.cu).
bool q4g_pf_tc_volta_type_ok(uint32_t wtype);
bool q4g_pf_tc_fused_swiglu_policy(int cc, bool ampere_ready, uint32_t wtype_g, uint32_t wtype_u);

// Shared descriptor validators (defined in q4g_w567.cu / q4g_w34.cu)
int32_t q4g_ds4_validate_moe_proj(const q4a_ds4 & a);
void    q4g_hy4_validate_moe_gu_clamp(const q4a_hy4 & a);
void    q4g_hy4_validate_head_mm(const q4a_hy4 & a);

// G4's activation-column scales (gpu/q4g_gemm.cu): one pass over the activation tile a launch
void q4g_csx(q4g_stream_t s, const q4a_mm & a);

// G9's launchers (gpu/q4g_gdn.cu; no header declares them)
void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a);
bool q4g_embed_raw_supported(uint32_t type);
bool q4g_embed_raw(q4g_stream_t s, const uint8_t * raw, uint32_t type, uint64_t row_bytes, int32_t T, int32_t n_embd,
                   int32_t hc, float * res);
// the tensor-core HC, QSA and GDN prompt paths below are tuned and checked on NVIDIA cards only
#if defined(Q4_GPU_CUDA)
constexpr bool q4g_nv_only = true;
#else
constexpr bool q4g_nv_only = false;
#endif
bool q4g_gdn_wy_tc_supported(const q4a_gdn & a, bool kernels2 = false, const q4_gpu_caps * caps = nullptr,
                             int rt_dev = -1);
void q4g_gdn_wy_tc(q4g_stream_t s, const q4a_gdn & a, float * wy_buf, uint64_t wy_floats,
                   const q4_gpu_caps * caps, int rt_dev = -1);
void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_check();
bool q4g_gdn_wy_tc_hmma1688_hw_ok();
bool q4g_gdn_wy_tc_selfcheck_launch(q4g_stream_t s, const q4a_gdn & a, float * wy_buf, uint64_t wy_floats,
                                    bool use_s16);
bool q4g_qsa_tc_hmma1688_hw_ok();
bool q4g_qsa_score_ref_selfcheck_launch(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools);
bool q4g_qsa_score_tc_selfcheck_launch(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools);

// G4's launchers (gpu/q4g_gemm.cu; no header declares them)
void q4g_gemm(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_f16(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_mma(q4g_stream_t s, const q4a_mm & a);
bool q4g_gemm_supported(uint32_t type);
bool q4g_gemm_mma_supported();
// the batched prompt path's grouped expert GEMM (gpu/q4g_pfil.cu)
void q4g_pf_gemm(q4g_stream_t s, const q4a_mm & a);
void q4g_pf_check();
// FITQ 1.0 launchers (gpu/q4g_fitq.cu): canonical (--repeatable) + fast A8 dp4a / FP16 TC
// (q4g_fitq_validate_mm / q4g_fitq_validate_expert_w / q4g_fitq_validate_gdn_out_mm are declared in gpu/q4g_ctx.h)
void q4g_fitq_mm(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps,
                 bool fast);
void q4g_fitq_mm_fast_swiglu_bf16(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                                  const q4_gpu_caps * caps, int32_t tile_max, bool contig_act,
                                  bool * out_contig_y, bool swiglu_f32);
bool q4g_fitq_v70_tile128_ok(const q4a_moe & a, const q4_gpu_caps * caps);
bool q4g_fitq_imma_tile128_ok(const q4a_moe & a, const q4_gpu_caps * caps);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_fitq_mm_bp4_hip(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                         const q4_gpu_caps * caps, int32_t full_n_out, float max_lo_n2, void * ctrl_dev,
                         bool do_argmax, bool hi4_only = false);
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
void q4g_fitq_mm_bp4_cuda(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                          const q4_gpu_caps * caps, int32_t full_n_out, float max_lo_n2, void * ctrl_dev,
                          bool do_argmax, bool hi4_only = false);
bool q4g_fitq_cu_mm_pair_fast(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, float * scratch,
                              uint64_t scratch_floats, const q4_gpu_caps * caps);
bool q4g_fitq_cu_mm_pair_bf16_fast(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const q4a_mm & b0,
                                   const q4a_mm & b1, float * scratch, uint64_t scratch_floats,
                                   const q4_gpu_caps * caps);
bool q4g_fitq_gdn_out_mm_fast(q4g_stream_t s, const q4a_gdn & g, const q4a_mm & a, float * scratch,
                              uint64_t scratch_floats, const q4_gpu_caps * caps);
bool q4g_fitq_mm_pair_imma_fast(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, float * scratch,
                                uint64_t scratch_floats, const q4_gpu_caps * caps);
#endif
void q4g_fitq_moe_up(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                     const q4_gpu_caps * caps, bool fast, bool skip_up_group, bool skip_up_rot);
void q4g_fitq_moe_down(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                       const q4_gpu_caps * caps, bool fast);
bool q4g_fitq_moe_pf_up(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                        const q4_gpu_caps * caps, bool fast, bool bf16_out = false, bool * out_contig_act = nullptr,
                        bool * out_f32_swiglu = nullptr);
bool q4g_fitq_moe_pf_down_can_bf16(const q4a_moe & a, const q4_gpu_caps * caps);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
bool q4g_fitq_amd_mm_pair_fast(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const q4_gpu_caps * caps);
bool q4g_fitq_moe_down_hc(q4g_stream_t s, const q4a_moe & a, const float * hc_inj, float * scratch,
                          uint64_t scratch_floats, const q4_gpu_caps * caps, bool fast);
void q4g_window_commit_hip(q4g_stream_t s, const q4a_win_commit & a);
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
bool q4g_fitq_router_top8_imma_group(q4g_stream_t s, const q4a_router & a, float * scratch, uint64_t scratch_floats,
                                     const q4_gpu_caps * caps, bool * out_did_rot = nullptr);
bool q4g_fitq_moe_down_hc_norm(q4g_stream_t s, const q4a_moe & a, const q4a_hc_combine & hc_c, const q4a_norm & hc_n,
                               float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps, bool fast);
#endif
bool q4g_fitq_cu_dec_supported();
bool q4g_fitq_tc_f16_supported();
bool q4g_fitq_tc_f16_str72_supported();
void q4g_fitq_prepare_imma(q4_gpu_caps * caps);
void q4g_fitq_check();
q4g_error_t q4g_selftest(q4g_stream_t stream, const q4a_selftest & a);

void q4g_sm75_tc_prepare_mode(q4_gpu_caps * caps, q4k_sm75_chk::mode_t mode, bool inject_fault = false,
                              bool inject_alloc_fail = false,
                              q4k_sm75_chk::sm75_selftest_coverage * out_cov = nullptr) {
    if (caps == nullptr) {
        return;
    }
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        caps->sm75_tc_state = 0;
        return;
    }
    if (mode == q4k_sm75_chk::mode_t::off) {
        caps->sm75_tc_state = caps->has_hmma1688 ? 3 : 0;
        q4k_sm75_chk::state_cache().state[dev].store(caps->sm75_tc_state, std::memory_order_release);
        return;
    }
    const bool hw_ok = caps->has_hmma1688 && q4g_gdn_wy_tc_hmma1688_hw_ok() && q4g_qsa_tc_hmma1688_hw_ok();
    if (!hw_ok) {
        if (mode == q4k_sm75_chk::mode_t::on || mode == q4k_sm75_chk::mode_t::force_unchecked) {
            const char * mname = (mode == q4k_sm75_chk::mode_t::on) ? "on" : "force_unchecked";
            std::fprintf(stderr,
                         "[sm75_tc] MAYA_Q4_SM75_TC=%s requested on device %d, but device capability (cc %d.%d) or "
                         "compiled HMMA1688 binary probe is not met; using general path\n",
                         mname, dev, caps->cc_major, caps->cc_minor);
            caps->sm75_tc_state = 1;
        } else {
            caps->sm75_tc_state = 0;
        }
        return;
    }
    if (mode == q4k_sm75_chk::mode_t::force_unchecked) {
        std::fprintf(stderr,
                     "[sm75_tc] device %d: MAYA_Q4_SM75_TC=force_unchecked (test-only): skipping HMMA1688 self-check\n",
                     dev);
        caps->sm75_tc_state = 4;
        q4k_sm75_chk::state_cache().state[dev].store(4, std::memory_order_release);
        return;
    }
    auto &                      cache = q4k_sm75_chk::state_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    const bool                  record_cache = !inject_fault && !inject_alloc_fail && out_cov == nullptr;
    if (record_cache) {
        const int8_t cur = cache.state[dev].load(std::memory_order_acquire);
        if (cur == 1 || cur == 2) {
            caps->sm75_tc_state = cur;
            return;
        }
    }
    auto lg_tc = [](const q4a_gdn & a, float * wy_buf, uint64_t wy_floats, bool use_s16) -> bool {
        return q4g_gdn_wy_tc_selfcheck_launch(nullptr, a, wy_buf, wy_floats, use_s16);
    };
    auto lg_ref = [](const q4a_gdn & a) -> bool {
        q4g_gdn_scan(nullptr, a);
        return Q4G(GetLastError)() == Q4G(Success);
    };
    auto lq_tc = [](const q4a_qsa_sel & a, int max_pools) -> bool {
        return q4g_qsa_score_tc_selfcheck_launch(nullptr, a, max_pools);
    };
    auto lq_ref = [](const q4a_qsa_sel & a, int max_pools) -> bool {
        return q4g_qsa_score_ref_selfcheck_launch(nullptr, a, max_pools);
    };
    std::string                    why;
    const q4k_sm75_chk::chk_status st = q4k_sm75_chk::run_sm75_tc_selftest(
        lg_tc, lg_ref, lq_tc, lq_ref, why, inject_fault, out_cov, inject_alloc_fail);
    if (st == q4k_sm75_chk::chk_status::alloc_failed) {
        (void) Q4G(GetLastError)();
        std::fprintf(stderr,
                     "[sm75_tc] device %d: HMMA1688 self-check skipped due to temporary allocation failure (%s); "
                     "using general path for this load\n",
                     dev, why.c_str());
        caps->sm75_tc_state = 1;
        return;
    }
    if (st != q4k_sm75_chk::chk_status::passed) {
        (void) Q4G(GetLastError)();
        std::fprintf(stderr, "[sm75_tc] device %d: HMMA1688 self-check failed (%s); using general path\n",
                     dev, why.c_str());
        if (record_cache) {
            cache.state[dev].store(1, std::memory_order_release);
        }
        caps->sm75_tc_state = 1;
        return;
    }
    if (record_cache) {
        cache.state[dev].store(2, std::memory_order_release);
    }
    caps->sm75_tc_state = 2;
}

void q4g_sm75_tc_prepare(q4_gpu_caps * caps) {
    q4g_sm75_tc_prepare_mode(caps, q4k_sm75_chk::env_mode());
}

// Start-up self-checks of a FITQ load: run each only when its kernels can actually be selected.
//   fitq_int8  INT8 matrix products of the fast FITQ path (off in exact mode, when fast scratch is not reserved, or MAYA_Q4_GPU_FITQ_FAST=0)
//   dense8     INT8 matrix products of 8-bit dense layers (off in exact mode or when MAYA_Q4_GPU_DENSE8=off)
//   k2_tc      HMMA1688 chunked DeltaNet & QSA score (off in exact mode, when fast scratch is not reserved, MAYA_Q4_GPU_GEMMTC=0, or MAYA_Q4_GPU_KERNELS2=off)
struct q4g_fitq_selfchecks {
    bool fitq_int8 = false;
    bool dense8    = false;
    bool k2_tc     = false;
};

q4g_fitq_selfchecks q4g_fitq_selfchecks_for(bool repeatable, bool fast_reserved, bool fitq_fast, bool gemmtc,
                                            q4_gpu_scale_mode dense8, q4_gpu_scale_mode kernels2) {
    q4g_fitq_selfchecks r;
    if (repeatable) {
        return r;
    }
    r.fitq_int8 = fast_reserved && fitq_fast;
    r.dense8    = dense8 != q4_gpu_scale_mode::off;
    r.k2_tc     = fast_reserved && gemmtc && kernels2 != q4_gpu_scale_mode::off;
    return r;
}

#if defined(Q4_GPU_EMU)
void q4g_sm75_tc_test_reset() {
    auto & cache = q4k_sm75_chk::state_cache();
    for (int i = 0; i < 64; ++i) {
        cache.state[i].store(0, std::memory_order_release);
    }
}
void q4g_sm75_tc_test_prepare(q4_gpu_caps * caps, const char * mode_str, bool inject_fault = false,
                              bool inject_alloc_fail = false,
                              q4k_sm75_chk::sm75_selftest_coverage * out_cov = nullptr) {
    q4g_sm75_tc_prepare_mode(caps, q4k_sm75_chk::parse_mode(mode_str), inject_fault, inject_alloc_fail, out_cov);
}
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
__global__ void Q4_LAUNCH_BOUNDS(32) q4k_pf_tc_sm80_probe_entry() {}

bool q4g_pf_tc_sm80_enabled() {
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_pf_tc_sm80_probe_entry, 80, 0u, q4g_peer_context_generation());
}
#endif

// ================================================================================================================
// the fallback kernels (q4a_fb, q4_dev_forward.h; the bodies in gpu/q4k_fb.h, shared with sycl/q4s_backend.cpp):
// grids sized for seq.T_cap, the live T, n0 and slot read from the device record, so a captured graph replays them

namespace {

template <int OP> __global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_elem_entry(const q4a_fb a) {
    q4fb_elementwise<OP>(q4_item(), a);
}

template <bool BF16> __global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_moe_comb_vec4_entry(const q4a_fb a) {
    q4fb_moe_comb_vec4<BF16>(q4_item(), a);
}

// Sparse MoE FFN input gather when 0 < k_il < k0: populates every selected physical slot t * k0 + j (j < k_il).
__global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_moe_x_sparse_entry(const q4a_fb a) {
    const q4_item   it = q4_item();
    const int       i  = it.bx() * it.nt() + it.tid();
    const int       r  = it.by();
    const q4_step & s  = *a.seq.step;
    if (i < a.n && r < s.T * a.k_il) {
        const int32_t t    = r / a.k_il;
        const int32_t j    = r - t * a.k_il;
        const int64_t slot = (int64_t) t * a.k0 + j;
        a.y[slot * a.n + i] = a.a[(int64_t) t * a.n + i];
    }
}

unsigned q4fb_cdiv(int64_t n, int64_t d) {
    return (unsigned) ((n + d - 1) / d);
}

const char * q4fb_name(int32_t op) {
    switch (op) {
        case q4fb_embed: return "embed";
        case q4fb_tap: return "tap";
        case q4fb_mtp_cat: return "mtp_cat";
        case q4fb_cell_pos: return "cell_pos";
        case q4fb_moe_x: return "moe_x";
        case q4fb_moe_comb: return "moe_comb";
        case q4fb_moe_comb_bf16: return "moe_comb_bf16";
        default: return "unknown";
    }
}

void q4fb_launch(q4g_stream_t s, const q4a_fb & a) {
    if (a.seq.step == nullptr || a.seq.T_cap <= 0) {
        throw q4::error(std::string("GPU backend: the fallback kernel ") + q4fb_name(a.op) + " has no step record");
    }
    const int64_t Tc = a.seq.T_cap;
    const dim3    nt((unsigned) q4fb_nt);
    void (*k)(const q4a_fb) = nullptr;
    if (a.op == q4fb_moe_x && a.k0 > 1 && a.k_il > 0 && a.k_il < a.k0) {
        k = &q4fb_moe_x_sparse_entry;
        Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n, q4fb_nt), (unsigned) (Tc * a.k_il), 1u), nt, 0, s, a);
    } else if ((a.op == q4fb_moe_comb || a.op == q4fb_moe_comb_bf16) && (a.n & 3) == 0 &&
        (((uintptr_t) a.b & 15u) == 0u) && (((uintptr_t) a.y & 15u) == 0u) &&
        ((a.op == q4fb_moe_comb_bf16) ? (((uintptr_t) a.a & 7u) == 0u) : (((uintptr_t) a.a & 15u) == 0u))) {
        k = (a.op == q4fb_moe_comb_bf16) ? &q4fb_moe_comb_vec4_entry<true> : &q4fb_moe_comb_vec4_entry<false>;
        Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n >> 2, q4fb_nt), (unsigned) Tc, 1u), nt, 0, s, a);
    } else {
        switch (a.op) {
#define Q4FB_ELEM(OP, X, Y)                                                           \
    case OP:                                                                          \
        k = &q4fb_elem_entry<OP>;                                                     \
        Q4_LAUNCH(k, dim3(q4fb_cdiv((X), q4fb_nt), (unsigned) (Y), 1u), nt, 0, s, a); \
        break;
            Q4FB_ELEM(q4fb_embed, a.n, Tc * a.hc)
            Q4FB_ELEM(q4fb_tap, a.n, Tc)
            Q4FB_ELEM(q4fb_mtp_cat, (int64_t) 2 * a.n, Tc * a.hc)
            Q4FB_ELEM(q4fb_cell_pos, 3, Tc)
            Q4FB_ELEM(q4fb_moe_x, a.n, Tc * std::max(a.k_il, 1))
            Q4FB_ELEM(q4fb_moe_comb, a.n, Tc)
            Q4FB_ELEM(q4fb_moe_comb_bf16, a.n, Tc)
#undef Q4FB_ELEM
            default:
                throw q4::error("GPU backend: unknown fallback op " + std::to_string(a.op));
        }
    }
    const q4g_error_t e = Q4G(GetLastError)();
    if (e != Q4G(Success)) {  // design 3.9: the call and the kernel family
        throw q4::error(std::string("GPU backend: the launch of the fallback kernel ") + q4fb_name(a.op) +
                        " (G12 fallbacks) failed: " + Q4G(GetErrorString)(e));
    }
}

void q4fb_check() {
#define Q4FB_CK(OP) q4g_check_kernel(&q4fb_elem_entry<OP>, q4fb_nt, "q4fb_elem<" #OP ">");
    Q4FB_CK(q4fb_embed)
    Q4FB_CK(q4fb_tap)
    Q4FB_CK(q4fb_mtp_cat)
    Q4FB_CK(q4fb_cell_pos)
    Q4FB_CK(q4fb_moe_x)
    Q4FB_CK(q4fb_moe_comb)
    Q4FB_CK(q4fb_moe_comb_bf16)
#undef Q4FB_CK
    q4g_check_kernel(&q4fb_moe_comb_vec4_entry<false>, q4fb_nt, "q4fb_moe_comb_vec4<f32>");
    q4g_check_kernel(&q4fb_moe_comb_vec4_entry<true>, q4fb_nt, "q4fb_moe_comb_vec4<bf16>");
    q4g_check_kernel(&q4fb_moe_x_sparse_entry, q4fb_nt, "q4fb_moe_x_sparse");
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
static __device__ __forceinline__ float q4g_e4m3fn_to_f32(uint8_t u) {
    const uint32_t s = (uint32_t) (u >> 7);
    const uint32_t e = (uint32_t) ((u >> 3) & 0xfu);
    const uint32_t m = (uint32_t) (u & 0x7u);
    if (e == 0xfu && m == 0x7u) return 0.0f;
    const float v = (e == 0u) ? ldexpf((float) m, -9) : ldexpf(1.0f + (float) m * 0.125f, (int) e - 7);
    return s ? -v : v;
}

__global__ void q4g_mxfp8_to_f32_kernel(const uint8_t * __restrict__ fp8, const uint8_t * __restrict__ sf,
                                        float * __restrict__ dst, int32_t n_rows, int32_t n_cols) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t tot = (int64_t) n_rows * (int64_t) n_cols;
    if (idx >= tot) return;
    const int32_t r  = (int32_t) (idx / (int64_t) n_cols);
    const int32_t c  = (int32_t) (idx - (int64_t) r * (int64_t) n_cols);
    const int32_t nb = n_cols >> 5;
    const uint8_t sb = sf[(size_t) r * (size_t) nb + (size_t) (c >> 5)];
    const float   sc = (sb == 0xffu || sb == 0u) ? 0.0f : __uint_as_float((uint32_t) sb << 23);
    dst[idx]         = q4g_e4m3fn_to_f32(fp8[idx]) * sc;
}
#endif

// ================================================================================================================
// the per-family profile (Q4_PROF=1): one timing event pair around each launch group, folded per family when the
// queue is drained (q4g_ops::sync below). A debug tool only: it is off unless the variable is set, it records
// nothing for a step of at most 8 inputs (a decode step may be a captured graph, which takes no events), and the
// fold prints one line per family with the chunk's total. Not part of any result: a profile run's numbers do not
// enter the tables as they are (the events cost a few microseconds each).


enum : int {
    PF_GEMM, PF_GEMM_GROUP, PF_GEMV, PF_QUANT, PF_MOE_DISP, PF_MOE_UP, PF_MOE_DOWN, PF_ROUTER,
    PF_ATTN_PREP, PF_QSA_POOL, PF_QSA_SEL, PF_ATTN, PF_GDN, PF_NORM, PF_ELEM, PF_HC_MIX, PF_HC_COMB, PF_PLE, PF_FB,
    PF_COPY, PF_N
};

const char * const pf_names[PF_N] = {"gemm",     "gemm_group", "gemv",    "quant",     "moe_dispatch",
                                     "moe_up",   "moe_down", "router",  "attn_prep", "qsa_pool", "qsa_select",
                                     "attn",     "gdn",      "norm",    "elem",      "hc_mix",   "hc_comb",
                                     "ple",      "fallback", "copy"};

struct pf_state {
    bool         on      = false;
    int          cap     = 0;
    int          used    = 0;  // spans recorded since the last fold
    q4g_event_t * ev     = nullptr;  // 2 events per span
    int32_t *    slot    = nullptr;
    float        ms[PF_N]    = {};
    int64_t      calls[PF_N] = {};
};

pf_state & pf() {
    static pf_state s = [] {
        pf_state     p;
        const char * e = std::getenv("Q4_PROF");
        p.on           = e != nullptr && std::atoi(e) != 0;
        if (p.on) {
            p.cap  = 4096;
            p.ev   = new q4g_event_t[2 * (size_t) p.cap]();
            p.slot = new int32_t[(size_t) p.cap]();
            for (int i = 0; i < 2 * p.cap; ++i) {
                if (Q4G(EventCreate)(&p.ev[i]) != Q4G(Success)) {
                    p.on = false;  // no timing events on this runtime: stay off
                    break;
                }
            }
        }
        return p;
    }();
    return s;
}

// one launch group's span; records nothing when the profile is off, the ring is full, or the step is short (a decode
// step may be a captured graph, and a graph takes no events)
class pf_span {
  public:
    pf_span(q4g_ops_base & o, const q4_launch & l, int fam, bool live) {
        pf_state & p = pf();
        if (!p.on || !live || l.dev != 0 || p.used >= p.cap) {
            return;
        }
        i_      = p.used++;
        s_      = (q4g_stream_t) o.stream(l);
        p.slot[i_] = (int32_t) fam;
        (void) Q4G(EventRecord)(p.ev[2 * (size_t) i_], s_);
    }
    ~pf_span() {
        if (i_ >= 0) {
            (void) Q4G(EventRecord)(pf().ev[2 * (size_t) i_ + 1], s_);
        }
    }
    pf_span(const pf_span &)            = delete;
    pf_span & operator=(const pf_span &) = delete;

  private:
    int          i_ = -1;
    q4g_stream_t s_ = nullptr;
};

// the queue is drained: fold the chunk's spans and print one line per family, largest first
void pf_fold() {
    pf_state & p = pf();
    if (!p.on || p.used == 0) {
        return;
    }
    float tot = 0.0f;
    for (int i = 0; i < p.used; ++i) {
        float ms = 0.0f;
        if (Q4G(EventElapsedTime)(&ms, p.ev[2 * (size_t) i], p.ev[2 * (size_t) i + 1]) != Q4G(Success)) {
            continue;
        }
        p.ms[p.slot[i]] += ms;
        ++p.calls[p.slot[i]];
        tot += ms;
    }
    int order[PF_N];
    for (int i = 0; i < PF_N; ++i) {
        order[i] = i;
    }
    std::sort(order, order + PF_N, [&](int a, int b) { return p.ms[a] > p.ms[b]; });
    std::printf("prof: %" PRId64 " us of device time in %d groups:\n", (int64_t) (tot * 1000.0f), p.used);
    for (int k = 0; k < PF_N; ++k) {
        const int i = order[k];
        if (p.calls[i] == 0) {
            continue;
        }
        const int64_t us   = (int64_t) (p.ms[i] * 1000.0f + 0.5f);           // microseconds, the group total
        const int64_t pc   = (int64_t) (1000.0f * p.ms[i] / (tot > 0.0f ? tot : 1.0f) + 0.5f);  // tenths of a %
        const int64_t each = p.calls[i] > 0 ? us / p.calls[i] : 0;
        std::printf("  %-13s %8" PRId64 " us %3" PRId64 ".%" PRId64 "%% %6" PRId64 " groups %7" PRId64
                    " us/group\n",
                    pf_names[i], us, pc / 10, pc % 10, (int64_t) p.calls[i], each);
    }
    std::fflush(stdout);
    for (int i = 0; i < PF_N; ++i) {
        p.ms[i]    = 0.0f;
        p.calls[i] = 0;
    }
    p.used = 0;
}


std::atomic<uint64_t> & q4g_kernels2_global_counter() {
    static std::atomic<uint64_t> n{0};
    return n;
}

// Counts every launch handed an 8-bit group-128 (T_I8G128) weight, decode and prompt alike.
std::atomic<uint64_t> & q4g_dense8_global_counter() {
    static std::atomic<uint64_t> n{0};
    return n;
}

void q4g_dense8_note(const q4_wdesc & w) {
    if (w.type == q4::T_I8G128) {
        q4g_dense8_global_counter().fetch_add(1, std::memory_order_relaxed);
    }
}

// ================================================================================================================
// the ops object

class q4g_ops final : public q4g_ops_base {
  public:
    explicit q4g_ops(const std::vector<int> & devices, bool repeatable = false)
        : q4g_ops_base(devices), repeatable_(repeatable) {
        std::vector<std::pair<int, size_t>> checked_arches;
        for (int d = 0; d < n_devices(); ++d) {
            (void) stream(q4_launch{d, q4_queue_compute});  // the current device for the checks (rule R4)
            const q4g_device_info di_chk = q4g_query_device(runtime_id(d));
            const std::pair<int, size_t> arch_key{di_chk.cc, di_chk.caps.smem_per_block};
            bool already_checked = false;
            for (const auto &k : checked_arches) {
                if (k == arch_key) { already_checked = true; break; }
            }
            if (!already_checked) {
                checked_arches.push_back(arch_key);
                q4g_gemv_check();
                q4g_gemv_fast_check();
                q4g_gemv_multi_check();
                q4g_gemv_exact_check();
                q4g_moevf_check();
                q4g_moef_check();
                q4g_norm_check();
                q4g_elem_check();
                q4g_gdn_fast_check();
                q4g_hc_check();
                q4g_hcfast_check();
                q4g_head_check();
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
                q4g_topp_check();
#endif
                q4g_ple_check();
                q4g_moe_check();
                q4g_pf_check();
                q4g_attn_check();
                q4g_attn_fast_check();
                q4g_qsa_check();
                q4g_decode_check();
                q4fb_check();
                q4g_w12_check();
#if !defined(Q4_GPU_EMU)
                maya::tp::q4g_tp_allreduce_check();
#endif
            }
            // W3: Always run per-device FuncSetAttribute setup checks on every selected device
            // (identical cards must each receive opt-in SMEM / carveout attributes before capture).
            q4g_dec_mm_check();
            q4g_gdn_check();
            q4g_gemm_tc_check();
            q4g_pf_tc_check();
            q4g_attn_pf_check();
            q4g_fitq_check();
            q4g_w34_check();
            q4g_w567_check();
            const q4g_device_info di = di_chk;
            dev_caps              dc{};
            dc.gpu                   = di.caps;
            dc.gpu.fitq_cu_dec       = q4g_fitq_cu_dec_supported();
            dc.gpu.fitq_tc_f16       = q4g_fitq_tc_f16_supported();
            dc.gpu.fitq_tc_f16_str72 = q4g_fitq_tc_f16_str72_supported();
            dc.gemm_tc               = q4g_gemm_tc_supported();
            dc.gemm_mma = q4g_gemm_mma_supported();
            dc.pf_tc    = q4g_pf_tc_supported();
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            dc.sm120a = (di.cc >= 120) && q4g_sm120a::binary_ready(di.cc / 10, di.cc % 10);
#endif
#if defined(Q4_GPU_HIP)
            // Capability-driven RDNA WMMA classification (zero GPU-name/arch-ID hardcoding):
            // covers RDNA3/3.5/4 wave32 GPUs (gfx11xx/gfx12xx), distinguishing unified/integrated APUs
            // from high-WGP discrete GPUs (>= 32 scheduling units, e.g. 64-96+ CUs).
            dc.is_rdna_wmma_w32      = di.caps.is_rdna_wmma && di.caps.warp == 32;
            dc.is_rdna_apu_w32       = dc.is_rdna_wmma_w32 && di.caps.integrated;
            dc.is_rdna_discrete_hi_w = dc.is_rdna_wmma_w32 && !di.caps.integrated && di.caps.sched_units() >= 32;
#endif
            caps_.push_back(dc);
        }
        const size_t nd = (size_t) n_devices();
        tc_.resize(nd);
        moe_pf_.resize(nd);
        q8_.assign(nd, nullptr);
        q8_n_.assign(nd, 0);
        graph_scratch_gen_.assign(nd, 0u);
        fast_dev_.assign(nd, 0);
        q8_gen_.assign(nd, 0);
        fitq_.assign(nd, nullptr);
        fitq_n_.assign(nd, 0);
        fitq_gen_.assign(nd, 0);
        fitq_sk_dirty_.assign(nd, 0u);
        fitq_sk_quarantined_.assign(nd, 0u);
        mla_splitk_.assign(nd, nullptr);
        mla_splitk_n_.assign(nd, 0);
        retired_q8_.resize(nd);
        retired_fitq_.resize(nd);
        retired_aux_.resize(nd);
        n_devs_ver_       = nd;
        dev_x_write_ver_  = std::make_unique<std::atomic<uint64_t>[]>(nd);
        dev_q8_write_ver_ = std::make_unique<std::atomic<uint64_t>[]>(nd);
        for (size_t d = 0; d < nd; ++d) {
            dev_x_write_ver_[d].store(1u, std::memory_order_relaxed);
            dev_q8_write_ver_[d].store(1u, std::memory_order_relaxed);
        }
        tls() = tls_hints{};
    }
    ~q4g_ops() override {
        (void) retry_retained_releases();
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
        // R36 / A06 / R53: Zero-allocation teardown drain across all live AND in-place pinned destroyed slots!
        for (size_t i = 0; i < tp_comms_.size(); ++i) {
            if (tp_comms_[i].live) {
                try {
                    tp_comm_destroy(encode_comm_id(i, tp_comms_[i].gen));
                } catch (...) {
                }
            }
        }
        {
            std::unique_lock<q4g_rw_mutex> tlk(tp_comms_mu_);
            for (auto & slot : tp_comms_) {
                if (slot.destroyed_pinned && slot.comm) {
                    const bool drained = slot.comm->teardown_drain_noalloc();
                    if (!drained || slot.comm->is_quarantined() || slot.comm->drain_unsafe_any()) {
                        mark_comm_endpoints_unsafe(slot);
                    }
                    slot.comm.reset();
                    slot.q4_devs.clear();
                    slot.rt_devs.clear();
                    slot.comp_streams.clear();
                    slot.destroyed_pinned       = false;
                    slot.pinned_ext_graph_count = 0u;
                }
            }
            ext_graph_bindings_.clear();
        }
        {
            std::lock_guard<std::mutex> clk(cap_tp_mu_);
            active_capture_tp_states_.clear();
        }
#endif
        auto release_one_noexcept = [&](int dev, auto *& ptr) noexcept {
            if (ptr == nullptr) return;
            auto * p = ptr;
            ptr      = nullptr;
            (void) release_checked(dev, p, q4_mem::device, nullptr);
        };
        for (size_t d = 0; d < q8_.size(); ++d) {
            if (d < q8_n_.size()) q8_n_[d] = 0u;
            release_one_noexcept((int) d, q8_[d]);
        }
        for (size_t d = 0; d < retired_q8_.size(); ++d) {
            for (float *& p : retired_q8_[d]) {
                release_one_noexcept((int) d, p);
            }
            retired_q8_[d].clear();
        }
        for (size_t d = 0; d < fitq_.size(); ++d) {
            if (d < fitq_n_.size()) fitq_n_[d] = 0u;
            release_one_noexcept((int) d, fitq_[d]);
        }
        for (size_t d = 0; d < retired_fitq_.size(); ++d) {
            for (float *& p : retired_fitq_[d]) {
                release_one_noexcept((int) d, p);
            }
            retired_fitq_[d].clear();
        }
        for (size_t d = 0; d < mla_splitk_.size(); ++d) {
            if (d < mla_splitk_n_.size()) mla_splitk_n_[d] = 0u;
            release_one_noexcept((int) d, mla_splitk_[d]);
        }
        for (size_t d = 0; d < retired_aux_.size(); ++d) {
            for (void *& p : retired_aux_[d]) {
                release_one_noexcept((int) d, p);
            }
            retired_aux_[d].clear();
        }
        // A09: Clear every pointer immediately inside its own try/catch so a mid-way failure never
        // skips releasing remaining buffers or leaves a freed pointer installed.
        for (size_t d = 0; d < tc_.size(); ++d) {
            release_one_noexcept((int) d, tc_[d].w16);
            release_one_noexcept((int) d, tc_[d].w16_lo);
            release_one_noexcept((int) d, tc_[d].x16);
            release_one_noexcept((int) d, tc_[d].x16_lo);
            release_one_noexcept((int) d, tc_[d].inv_wr);
            release_one_noexcept((int) d, tc_[d].inv_cs);
            release_one_noexcept((int) d, tc_[d].hc_gate);
            tc_[d] = q4g_tc_bufs{};
        }
        for (size_t d = 0; d < moe_pf_.size(); ++d) {
            release_one_noexcept((int) d, moe_pf_[d].i32);
            release_one_noexcept((int) d, moe_pf_[d].x);
            release_one_noexcept((int) d, moe_pf_[d].out);
            release_one_noexcept((int) d, moe_pf_[d].w1_x16);
            release_one_noexcept((int) d, moe_pf_[d].w1_cs);
            release_one_noexcept((int) d, moe_pf_[d].gdp_wy);
            release_one_noexcept((int) d, moe_pf_[d].sm120a_relu2_buf);
            moe_pf_[d] = moe_pf_bufs{};
        }
    }

#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
    // R36: Pre-allocated intrusive quarantine node for unretired TP handoff events (zero alloc on teardown).
    struct TpQuarantinedEventNode {
        int                      rt_dev = -1;
        q4g_event_t              ev     = nullptr;
        TpQuarantinedEventNode * next   = nullptr;
    };

    struct TpCommSlot {
        std::unique_ptr<q4g_rw_mutex>                op_mu;
        std::unique_ptr<maya::tp::TpA2aCommunicator> comm;
        std::vector<int>                             q4_devs;
        std::vector<int>                             rt_devs;
        std::vector<q4g_event_t>                     pre_ev;
        std::vector<q4g_event_t>                     post_ev;
        std::vector<TpQuarantinedEventNode *>        pre_ev_qnode;
        std::vector<TpQuarantinedEventNode *>        post_ev_qnode;
        std::vector<void *>                          comp_streams;
        uint32_t                                     gen                    = 0u;
        uint32_t                                     next_gen               = 1u;  // B05: monotonic (never wraps!)
        size_t                                       pinned_ext_graph_count = 0u;  // R36/R53: live ext graphs pinning slot
        bool                                         destroyed_pinned       = false;  // R36: in-place pinned until 0 refs
        bool                                         retired                = false;
        bool                                         live                   = false;
    };

    // R53 / A06 / B11 / N05 / R33: Per-communicator participant reference inside an external captured graph.
    struct ExtGraphCommRef {
        uint64_t comm_owner_id = 0u;
        size_t   slot_idx      = 0u;
        uint32_t comm_gen      = 0u;
        int      rank          = -1;
        bool     revoked       = false;
    };

    // R53 / A06 / R54: Multi-communicator external captured graph record keyed by global exec_uid.
    struct ExtGraphRecord {
        int                          dev             = -1;
        int                          cap_queue       = -1;
        uint64_t                     cap_uid         = 0u;
        bool                         has_tp_nodes    = false;
        bool                         unregistered_tp = false;
        std::vector<ExtGraphCommRef> comms;
    };

    // A06: Tracks TP emissions occurring inside an active context capture_uid before graph_end().
    struct ActiveCaptureTpState {
        int                   dev          = -1;
        int                   queue        = -1;
        bool                  has_tp_nodes = false;
        std::vector<uint64_t> touched_comm_ids;
    };

    void record_active_capture_tp_emission(int dev, int queue, uint64_t cap_uid, uint64_t comm_owner_id) {
        if (cap_uid == 0u) return;
        std::lock_guard<std::mutex> clk(cap_tp_mu_);
        auto & st       = active_capture_tp_states_[cap_uid];
        st.dev          = dev;
        st.queue        = queue;
        st.has_tp_nodes = true;
        if (comm_owner_id != 0u &&
            std::find(st.touched_comm_ids.begin(), st.touched_comm_ids.end(), comm_owner_id) ==
                st.touched_comm_ids.end()) {
            st.touched_comm_ids.push_back(comm_owner_id);
        }
    }

    static constexpr uint32_t kTpCommSlotMask = 0xFFu;
    static constexpr uint32_t kTpCommGenShift = 8u;
    static constexpr uint32_t kTpCommGenMax   = 0x7FFFFFu;

    static int32_t encode_comm_id(size_t idx, uint32_t gen) noexcept {
        return static_cast<int32_t>(((gen & kTpCommGenMax) << kTpCommGenShift) | (static_cast<uint32_t>(idx) & kTpCommSlotMask));
    }

    TpCommSlot * decode_comm_slot_locked(int32_t comm_id) noexcept {
        if (comm_id < 0) return nullptr;
        const uint32_t u   = static_cast<uint32_t>(comm_id);
        const size_t   idx = static_cast<size_t>(u & kTpCommSlotMask);
        const uint32_t gen = u >> kTpCommGenShift;
        if (gen == 0u || idx >= tp_comms_.size()) return nullptr;
        TpCommSlot & s = tp_comms_[idx];
        if (!s.live || s.gen != gen) return nullptr;
        return &s;
    }

    const TpCommSlot * decode_comm_slot_locked(int32_t comm_id) const noexcept {
        if (comm_id < 0) return nullptr;
        const uint32_t u   = static_cast<uint32_t>(comm_id);
        const size_t   idx = static_cast<size_t>(u & kTpCommSlotMask);
        const uint32_t gen = u >> kTpCommGenShift;
        if (gen == 0u || idx >= tp_comms_.size()) return nullptr;
        const TpCommSlot & s = tp_comms_[idx];
        if (!s.live || s.gen != gen) return nullptr;
        return &s;
    }

    // A03 / A05: Centralised unsafe-endpoint latch attaching ALL TP peer endpoint watches AND retaining
    // permanent proof_missing hold because TpA2aCommunicator private/external writers lie outside q4g_ctx!
    void mark_comm_endpoints_unsafe(const TpCommSlot & slot) noexcept {
        const size_t n_peers = std::min(slot.rt_devs.size(), slot.comp_streams.size());
        const int * rt_ptr   = (n_peers > 0u) ? slot.rt_devs.data() : nullptr;
        const void *const * st_ptr = (n_peers > 0u) ? slot.comp_streams.data() : nullptr;
        for (size_t r = 0; r < slot.q4_devs.size(); ++r) {
            mark_device_drain_unsafe_peer_writers(slot.q4_devs[r], rt_ptr, st_ptr, n_peers,
                                                  /*unknown_remote_writers=*/true);
        }
    }

    void handle_comm_wrapper_fault(TpCommSlot & slot, const maya::tp::DeferredCreditToken * tok,
                                   bool verify_streams, bool verify_comm_stream0_only = false) noexcept {
        bool comm_drained = true;
        if (slot.comm) {
            try {
                if (tok != nullptr && tok->valid) {
                    slot.comm->abort_deferred_credit(*tok, &comm_drained);
                } else {
                    slot.comm->abort_and_quarantine(&comm_drained);
                }
            } catch (...) {
                comm_drained = false;
            }
        }
        bool streams_ok = comm_drained && (!slot.comm || !slot.comm->drain_unsafe_any());
        if (verify_streams) {
            const size_t n = slot.rt_devs.size();
            if (verify_comm_stream0_only && n > 0u && slot.comm) {
                q4g_stream_t ts0 = static_cast<q4g_stream_t>(slot.comm->stream_handle(0));
                if (Q4G(SetDevice)(slot.rt_devs[0]) != Q4G(Success) ||
                    (ts0 != nullptr && Q4G(StreamSynchronize)(ts0) != Q4G(Success))) {
                    streams_ok = false;
                }
            }
            for (size_t r = 0; r < n; ++r) {
                if (Q4G(SetDevice)(slot.rt_devs[r]) != Q4G(Success)) {
                    streams_ok = false;
                    continue;
                }
                if (!verify_comm_stream0_only && slot.comm) {
                    q4g_stream_t ts = static_cast<q4g_stream_t>(slot.comm->stream_handle(static_cast<int>(r)));
                    if (ts != nullptr && Q4G(StreamSynchronize)(ts) != Q4G(Success)) {
                        streams_ok = false;
                    }
                }
                if (r < slot.comp_streams.size() && slot.comp_streams[r] != nullptr) {
                    if (Q4G(StreamSynchronize)(static_cast<q4g_stream_t>(slot.comp_streams[r])) != Q4G(Success)) {
                        streams_ok = false;
                    }
                }
            }
            (void) Q4G(GetLastError)();
        }
        if (!streams_ok) {
            mark_comm_endpoints_unsafe(slot);
        }
    }

    struct TpSlotEventVecGuard {
        const std::vector<int> &              rt_devs;
        std::vector<q4g_event_t>              pre_ev;
        std::vector<q4g_event_t>              post_ev;
        std::vector<TpQuarantinedEventNode *> pre_ev_qnode;
        std::vector<TpQuarantinedEventNode *> post_ev_qnode;
        bool                                  armed = true;
        ~TpSlotEventVecGuard() noexcept {
            if (!armed) return;
            for (size_t r = 0; r < rt_devs.size(); ++r) {
                (void) Q4G(SetDevice)(rt_devs[r]);
                if (r < pre_ev.size() && pre_ev[r] != nullptr) {
                    (void) Q4G(EventDestroy)(pre_ev[r]);
                    tp_ev_destroyed_counter().fetch_add(1u, std::memory_order_relaxed);
                    pre_ev[r] = nullptr;
                }
                if (r < post_ev.size() && post_ev[r] != nullptr) {
                    (void) Q4G(EventDestroy)(post_ev[r]);
                    tp_ev_destroyed_counter().fetch_add(1u, std::memory_order_relaxed);
                    post_ev[r] = nullptr;
                }
                if (r < pre_ev_qnode.size()) {
                    delete pre_ev_qnode[r];
                    pre_ev_qnode[r] = nullptr;
                }
                if (r < post_ev_qnode.size()) {
                    delete post_ev_qnode[r];
                    post_ev_qnode[r] = nullptr;
                }
            }
            (void) Q4G(GetLastError)();
        }
    };

    bool tp_comm_create(const int32_t * devs, size_t n_devs, size_t max_floats, uint8_t mode, bool high_prio,
                        int32_t * comm_id_out, uint8_t * effective_mode_out, bool * full_p2p_out) override {
        if (!devs || n_devs == 0u || max_floats == 0u) {
            throw q4::error("q4g_ops::tp_comm_create: invalid arguments");
        }
        std::vector<int> q4_devs(n_devs);
        std::vector<int> rt_devs(n_devs);
        for (size_t r = 0; r < n_devs; ++r) {
            q4_devs[r] = devs[r];
            rt_devs[r] = runtime_id(devs[r]);
        }
        TpCommSlot slot{};
        slot.op_mu   = std::make_unique<q4g_rw_mutex>();
        slot.q4_devs = std::move(q4_devs);
        slot.rt_devs = rt_devs;
        // B01: Pass this owner's immutable peer_disabled() policy into TpA2aCommunicator.
        slot.comm = std::make_unique<maya::tp::TpA2aCommunicator>(
            rt_devs, max_floats, static_cast<maya::tp::AllReduceMode>(mode), high_prio, peer_disabled());
        slot.comp_streams.assign(n_devs, nullptr);
        // N09 / R36: Keep BOTH event sets AND pre-allocated quarantine nodes owned by RAII guard until publish!
        TpSlotEventVecGuard ev_guard{ slot.rt_devs, std::vector<q4g_event_t>(n_devs, nullptr),
                                      std::vector<q4g_event_t>(n_devs, nullptr),
                                      std::vector<TpQuarantinedEventNode *>(n_devs, nullptr),
                                      std::vector<TpQuarantinedEventNode *>(n_devs, nullptr), true };
        for (size_t r = 0; r < n_devs; ++r) {
            ev_guard.pre_ev_qnode[r]  = new TpQuarantinedEventNode{};
            ev_guard.post_ev_qnode[r] = new TpQuarantinedEventNode{};
            slot.comp_streams[r] = stream(q4_launch{slot.q4_devs[r], q4_queue_compute});
            Q4G_CHECK(Q4G(SetDevice)(slot.rt_devs[r]));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&ev_guard.pre_ev[r], Q4G(EventDisableTiming)));
            tp_ev_created_counter().fetch_add(1u, std::memory_order_relaxed);
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&ev_guard.post_ev[r], Q4G(EventDisableTiming)));
            tp_ev_created_counter().fetch_add(1u, std::memory_order_relaxed);
        }
        const uint8_t eff_mode = static_cast<uint8_t>(slot.comm->effective_mode());
        const bool    fp2p     = slot.comm->full_p2p_mesh();

        int32_t id = -1;
        {
            std::unique_lock<q4g_rw_mutex> tlk(tp_comms_mu_);
            // N09: Fault-injection hook testing slot-table growth throw AFTER all native events are created.
            if (tp_test_fail_slot_insert_flag().exchange(false, std::memory_order_acq_rel)) {
                throw std::bad_alloc();
            }
            // B05 / R36: Pick first unretired, non-live, non-pinned slot; NEVER wrap exhausted 23-bit generations!
            size_t slot_idx = tp_comms_.size();
            for (size_t i = 0; i < tp_comms_.size(); ++i) {
                if (!tp_comms_[i].live && !tp_comms_[i].destroyed_pinned && !tp_comms_[i].retired) {
                    if (tp_comms_[i].next_gen == 0u || tp_comms_[i].next_gen > kTpCommGenMax) {
                        tp_comms_[i].retired = true;
                        continue;
                    }
                    slot_idx = i;
                    break;
                }
            }
            if (slot_idx > kTpCommSlotMask) {
                throw q4::error("q4g_ops::tp_comm_create: communicator slot table exhausted");
            }
            if (slot_idx == tp_comms_.size()) {
                tp_comms_.reserve(tp_comms_.size() + 1u);
            }
            const uint32_t gen = (slot_idx < tp_comms_.size()) ? tp_comms_[slot_idx].next_gen : 1u;
            if (gen == 0u || gen > kTpCommGenMax) {
                throw q4::error("q4g_ops::tp_comm_create: communicator slot generation exhausted");
            }
            // All throwing allocations succeeded -> transfer guarded events & qnodes into slot & publish noexcept!
            slot.pre_ev        = std::move(ev_guard.pre_ev);
            slot.post_ev       = std::move(ev_guard.post_ev);
            slot.pre_ev_qnode  = std::move(ev_guard.pre_ev_qnode);
            slot.post_ev_qnode = std::move(ev_guard.post_ev_qnode);
            ev_guard.armed     = false;
            slot.gen           = gen;
            slot.next_gen      = gen + 1u;
            slot.retired       = false;
            slot.live          = true;
            if (slot_idx < tp_comms_.size()) {
                tp_comms_[slot_idx] = std::move(slot);
            } else {
                tp_comms_.push_back(std::move(slot));
            }
            id = encode_comm_id(slot_idx, gen);
        }
        if (effective_mode_out) *effective_mode_out = eff_mode;
        if (full_p2p_out) *full_p2p_out = fp2p;
        if (comm_id_out) *comm_id_out = id;
        return true;
    }

    void tp_comm_destroy(int32_t comm_id) override {
        std::unique_lock<q4g_rw_mutex> tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) return;
        auto & slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        // R36: Use dedicated zero-allocation teardown drain instead of allocating sync_all().
        bool drain_ok = true;
        if (slot.comm) {
            if (!slot.comm->teardown_drain_noalloc()) {
                drain_ok = false;
            }
            if (slot.comm->is_quarantined() || slot.comm->drain_unsafe_any()) {
                drain_ok = false;
            }
        }
        for (size_t r = 0; r < slot.rt_devs.size(); ++r) {
            if (Q4G(SetDevice)(slot.rt_devs[r]) != Q4G(Success)) {
                drain_ok = false;
                continue;
            }
            if (r < slot.comp_streams.size() && slot.comp_streams[r] != nullptr) {
                if (Q4G(StreamSynchronize)(static_cast<q4g_stream_t>(slot.comp_streams[r])) != Q4G(Success)) {
                    drain_ok = false;
                }
            }
        }
        (void) Q4G(GetLastError)();
        // A05: If drain cannot be proven safe on teardown, latch unsafe endpoints BEFORE resetting comm
        // so caller allocations on those devices transfer to quarantine on release/teardown!
        if (!drain_ok) {
            mark_comm_endpoints_unsafe(slot);
        }
        for (size_t r = 0; r < slot.rt_devs.size(); ++r) {
            (void) Q4G(SetDevice)(slot.rt_devs[r]);
            if (r < slot.pre_ev.size() && slot.pre_ev[r]) {
                TpQuarantinedEventNode * qn = (r < slot.pre_ev_qnode.size()) ? slot.pre_ev_qnode[r] : nullptr;
                if (r < slot.pre_ev_qnode.size()) slot.pre_ev_qnode[r] = nullptr;
                if (drain_ok) {
                    (void) Q4G(EventDestroy)(slot.pre_ev[r]);
                    tp_ev_destroyed_counter().fetch_add(1u, std::memory_order_relaxed);
                    delete qn;
                } else {
                    quarantine_tp_event_node(qn, slot.rt_devs[r], slot.pre_ev[r]);
                }
                slot.pre_ev[r] = nullptr;
            } else if (r < slot.pre_ev_qnode.size() && slot.pre_ev_qnode[r]) {
                delete slot.pre_ev_qnode[r];
                slot.pre_ev_qnode[r] = nullptr;
            }
            if (r < slot.post_ev.size() && slot.post_ev[r]) {
                TpQuarantinedEventNode * qn = (r < slot.post_ev_qnode.size()) ? slot.post_ev_qnode[r] : nullptr;
                if (r < slot.post_ev_qnode.size()) slot.post_ev_qnode[r] = nullptr;
                if (drain_ok) {
                    (void) Q4G(EventDestroy)(slot.post_ev[r]);
                    tp_ev_destroyed_counter().fetch_add(1u, std::memory_order_relaxed);
                    delete qn;
                } else {
                    quarantine_tp_event_node(qn, slot.rt_devs[r], slot.post_ev[r]);
                }
                slot.post_ev[r] = nullptr;
            } else if (r < slot.post_ev_qnode.size() && slot.post_ev_qnode[r]) {
                delete slot.post_ev_qnode[r];
                slot.post_ev_qnode[r] = nullptr;
            }
        }
        // A06 / R36 / R53: If external captured graphs still reference this communicator, revoke every
        // reference AND keep communicator storage pinned IN-PLACE in this slot (ZERO heap allocations,
        // ZERO moves/copies, ZERO throwing paths!) until every external graph is freed via graph_free()!
        const uint64_t owner_id = slot.comm ? slot.comm->instance_id() : 0u;
        size_t         ext_refs = 0u;
        if (owner_id != 0u) {
            for (auto & kv : ext_graph_bindings_) {
                for (auto & cref : kv.second.comms) {
                    if (cref.comm_owner_id == owner_id) {
                        cref.revoked = true;
                        ++ext_refs;
                    }
                }
            }
        }
        slot.pre_ev.clear();
        slot.post_ev.clear();
        slot.pre_ev_qnode.clear();
        slot.post_ev_qnode.clear();
        slot.live = false;
        if (ext_refs > 0u && slot.comm) {
            slot.destroyed_pinned       = true;
            slot.pinned_ext_graph_count = ext_refs;
        } else {
            slot.comm.reset();
            slot.q4_devs.clear();
            slot.rt_devs.clear();
            slot.comp_streams.clear();
            slot.destroyed_pinned       = false;
            slot.pinned_ext_graph_count = 0u;
            // B05: Permanently retire slot once next_gen exceeds the 23-bit handle generation ceiling!
            slot.retired = (slot.next_gen == 0u || slot.next_gen > kTpCommGenMax);
        }
    }

    void tp_comm_all_reduce(int32_t comm_id, const float *const * rank_in, float *const * rank_out, size_t n_floats,
                            const float *const * rank_residual, bool sync_after) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            throw q4::error("q4g_ops::tp_comm_all_reduce: invalid or stale comm_id");
        }
        auto &       slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        const size_t n    = slot.q4_devs.size();
        if (n_floats == 0u) return;

        // R39: Validate EVERY rank's input and output pointer on the host BEFORE changing sequence or launching ANY rank!
        if (rank_in == nullptr || rank_out == nullptr) {
            throw std::invalid_argument("q4g_ops::tp_comm_all_reduce: null rank_in or rank_out array");
        }
        for (size_t r = 0; r < n; ++r) {
            if (rank_in[r] == nullptr || rank_out[r] == nullptr) {
                throw std::invalid_argument("q4g_ops::tp_comm_all_reduce: null per-rank input or output pointer");
            }
        }
        for (size_t r = 0; r < n; ++r) note_x_write(slot.q4_devs[r]);

        // Low-latency P2P push-barrier fast path (staged reduce + separate 2PC commit) directly on cached
        // compute streams (zero pre/post events, zero communicator stream handoff for T=1 decode n_floats <= 16384).
        bool ran_fast_1k = false;
        try {
            ran_fast_1k = slot.comm->try_all_reduce_fast_1k(slot.comp_streams.data(), rank_in, rank_out, n_floats,
                                                            rank_residual);
            if (ran_fast_1k && sync_after) {
                for (size_t r = 0; r < n; ++r) {
                    sync(q4_launch{slot.q4_devs[r], q4_queue_compute});
                }
                slot.comm->sync_all();
            }
        } catch (...) {
            handle_comm_wrapper_fault(slot, nullptr, true);
            throw;
        }
        if (ran_fast_1k) {
            return;
        }

        std::vector<const float *> in_v(rank_in, rank_in + n);
        std::vector<float *>       out_v(rank_out, rank_out + n);
        std::vector<const float *> res_v;
        if (rank_residual) res_v.assign(rank_residual, rank_residual + n);

        if (!slot.comm->prefers_comm_streams(n_floats, rank_residual != nullptr)) {
            std::vector<void *> cs_v(n);
            for (size_t r = 0; r < n; ++r) {
                cs_v[r] = stream(q4_launch{slot.q4_devs[r], q4_queue_compute});
            }
            // A05: Keep credit provisional until any requested sync_after completes cleanly!
            maya::tp::DeferredCreditToken tok{};
            bool                          comm_sync_failed = false;
            try {
                tok = slot.comm->all_reduce_on_streams_deferred_credit(cs_v, in_v, out_v, n_floats, res_v);
                if (sync_after) {
                    for (size_t r = 0; r < n; ++r) {
                        sync(q4_launch{slot.q4_devs[r], q4_queue_compute});
                    }
                    try {
                        slot.comm->sync_all();
                    } catch (...) {
                        comm_sync_failed = true;
                        throw;
                    }
                }
                slot.comm->commit_deferred_credit(tok);
            } catch (...) {
                handle_comm_wrapper_fault(slot, comm_sync_failed ? nullptr : &tok, true);
                throw;
            }
            return;
        }

        // A05: Two-phase deferred credit on communicator-stream path: credit ONLY after ALL post_ev handoffs
        // AND any requested sync_after succeed; on ANY failure, abort + verify every stream drain + latch unsafe!
        maya::tp::DeferredCreditToken tok{};
        bool                          comm_sync_failed = false;
        try {
            for (size_t r = 0; r < n; ++r) {
                q4g_stream_t cs = static_cast<q4g_stream_t>(stream(q4_launch{slot.q4_devs[r], q4_queue_compute}));
                q4g_stream_t ts = static_cast<q4g_stream_t>(slot.comm->stream_handle(static_cast<int>(r)));
                Q4G_CHECK(Q4G(EventRecord)(slot.pre_ev[r], cs));
                Q4G_CHECK(Q4G(StreamWaitEvent)(ts, slot.pre_ev[r], 0));
            }

            tok = slot.comm->all_reduce_deferred_credit(in_v, out_v, n_floats, res_v);

            for (size_t r = 0; r < n; ++r) {
                q4g_stream_t cs = static_cast<q4g_stream_t>(stream(q4_launch{slot.q4_devs[r], q4_queue_compute}));
                q4g_stream_t ts = static_cast<q4g_stream_t>(slot.comm->stream_handle(static_cast<int>(r)));
                Q4G_CHECK(Q4G(EventRecord)(slot.post_ev[r], ts));
                if (r == 0u && tp_test_fail_post_ev_flag().exchange(false, std::memory_order_acq_rel)) {
                    throw q4::error("q4g_ops::tp_comm_all_reduce: injected post-event handoff failure");
                }
                Q4G_CHECK(Q4G(StreamWaitEvent)(cs, slot.post_ev[r], 0));
            }
            if (sync_after) {
                try {
                    slot.comm->sync_all();
                } catch (...) {
                    comm_sync_failed = true;
                    throw;
                }
            }
            slot.comm->commit_deferred_credit(tok);
        } catch (...) {
            handle_comm_wrapper_fault(slot, comm_sync_failed ? nullptr : &tok, true);
            throw;
        }
    }

    bool tp_comm_all_reduce_fp32(int32_t comm_id, const float *const * rank_in, float *const * rank_out,
                                 size_t n_floats, const float *const * rank_residual, bool sync_after) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            throw q4::error("q4g_ops::tp_comm_all_reduce_fp32: invalid or stale comm_id");
        }
        auto &       slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        const size_t n    = slot.q4_devs.size();
        if (n_floats == 0u) return true;

        // R39: Validate EVERY rank's input and output pointer on the host BEFORE changing sequence or launching ANY rank!
        if (rank_in == nullptr || rank_out == nullptr) {
            throw std::invalid_argument("q4g_ops::tp_comm_all_reduce_fp32: null rank_in or rank_out array");
        }
        for (size_t r = 0; r < n; ++r) {
            if (rank_in[r] == nullptr || rank_out[r] == nullptr) {
                throw std::invalid_argument("q4g_ops::tp_comm_all_reduce_fp32: null per-rank input or output pointer");
            }
        }
        for (size_t r = 0; r < n; ++r) note_x_write(slot.q4_devs[r]);

        bool ran_fast_1k = false;
        try {
            ran_fast_1k = slot.comm->try_all_reduce_fast_1k_fp32(slot.comp_streams.data(), rank_in, rank_out,
                                                                 n_floats, rank_residual);
            if (ran_fast_1k && sync_after) {
                for (size_t r = 0; r < n; ++r) {
                    sync(q4_launch{slot.q4_devs[r], q4_queue_compute});
                }
                slot.comm->sync_all();
            }
        } catch (...) {
            handle_comm_wrapper_fault(slot, nullptr, true);
            throw;
        }
        return ran_fast_1k;
    }

    int32_t tp_comm_capture(int32_t comm_id, const float *const * rank_in, float *const * rank_out, size_t n_floats,
                            const float *const * rank_residual) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) return -1;
        auto &       slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        if (n_floats == 0u) return -1;
        const size_t n = slot.q4_devs.size();
        // R49: Validate outer pointer tables AND every per-rank pointer BEFORE constructing std::vector ranges.
        if (rank_in == nullptr || rank_out == nullptr) {
            throw std::invalid_argument("q4g_ops::tp_comm_capture: null rank_in or rank_out array");
        }
        for (size_t r = 0; r < n; ++r) {
            if (rank_in[r] == nullptr || rank_out[r] == nullptr) {
                throw std::invalid_argument("q4g_ops::tp_comm_capture: null per-rank input or output pointer");
            }
        }
        std::vector<const float *> in_v(rank_in, rank_in + n);
        std::vector<float *>       out_v(rank_out, rank_out + n);
        std::vector<const float *> res_v;
        if (rank_residual) res_v.assign(rank_residual, rank_residual + n);
        return slot.comm->capture_all_reduce(in_v, out_v, n_floats, res_v);
    }

    void tp_comm_replay(int32_t comm_id, int32_t graph_id) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            throw q4::error("q4g_ops::tp_comm_replay: invalid or stale comm_id");
        }
        auto &       slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        const size_t n    = slot.q4_devs.size();
        for (size_t r = 0; r < n; ++r) note_x_write(slot.q4_devs[r]);
        q4g_stream_t ts0  = static_cast<q4g_stream_t>(slot.comm->stream_handle(0));
        maya::tp::DeferredCreditToken tok{};
        try {
            for (size_t r = 0; r < n; ++r) {
                q4g_stream_t cs = static_cast<q4g_stream_t>(stream(q4_launch{slot.q4_devs[r], q4_queue_compute}));
                Q4G_CHECK(Q4G(EventRecord)(slot.pre_ev[r], cs));
            }
            Q4G_CHECK(Q4G(SetDevice)(slot.rt_devs[0]));
            for (size_t r = 0; r < n; ++r) {
                Q4G_CHECK(Q4G(StreamWaitEvent)(ts0, slot.pre_ev[r], 0));
            }
            tok = slot.comm->replay_captured_deferred_credit(graph_id);
            Q4G_CHECK(Q4G(SetDevice)(slot.rt_devs[0]));
            Q4G_CHECK(Q4G(EventRecord)(slot.post_ev[0], ts0));
            if (tp_test_fail_post_ev_flag().exchange(false, std::memory_order_acq_rel)) {
                throw q4::error("q4g_ops::tp_comm_replay: injected post-event handoff failure");
            }
            for (size_t r = 0; r < n; ++r) {
                q4g_stream_t cs = static_cast<q4g_stream_t>(stream(q4_launch{slot.q4_devs[r], q4_queue_compute}));
                Q4G_CHECK(Q4G(StreamWaitEvent)(cs, slot.post_ev[0], 0));
            }
            slot.comm->commit_deferred_credit(tok);
        } catch (...) {
            handle_comm_wrapper_fault(slot, &tok, true, true);
            throw;
        }
    }

    void tp_comm_free_graph(int32_t comm_id, int32_t graph_id) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) return;
        auto & slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        slot.comm->free_captured(graph_id);
    }

    void tp_comm_sync(int32_t comm_id) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            throw q4::error("q4g_ops::tp_comm_sync: invalid or stale comm_id");
        }
        auto & slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        try {
            slot.comm->sync_all();
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
        } catch (...) {
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
            throw;
        }
    }

    bool tp_comm_supports_rank_sync(int32_t comm_id, size_t n_floats) const override {
        q4g_shared_lock tlk(tp_comms_mu_);
        const TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) return false;
        const auto & slot = *sp;
        q4g_shared_lock slk;
        if (slot.op_mu) slk = q4g_shared_lock(*slot.op_mu);
        return slot.comm->supports_rank_device_sync(n_floats);
    }

    bool tp_comm_all_reduce_rank(int32_t comm_id, const q4_launch & l, int32_t rank, const float * in_ptr,
                                 float * out_ptr, size_t n_floats, const float * residual_ptr) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) return false;
        auto & slot = *sp;
        // B05: Shared lock allows concurrent rank submitters while excluding whole-group sync/flush/reset/destroy.
        q4g_shared_lock slk;
        if (slot.op_mu) slk = q4g_shared_lock(*slot.op_mu);
        if (slot.comm->drain_unsafe_any()) {
            mark_comm_endpoints_unsafe(slot);
        }
        if (slot.comm->is_quarantined() || slot.comm->drain_unsafe_any()) {
            throw q4::error("q4g_ops::tp_comm_all_reduce_rank: communicator is faulted or quarantined");
        }
        if (!slot.comm->supports_rank_device_sync(n_floats)) {
            return false;
        }
        // A05 / A06: Tie capture emissions to (dev, queue, capture_uid) AND latch unsafe endpoints immediately!
        note_x_write(l.dev);
        const uint64_t cap_uid = active_capture_uid(l.dev, l.queue);
        if (cap_uid != 0u) {
            record_active_capture_tp_emission(l.dev, l.queue, cap_uid, slot.comm->instance_id());
        }
        try {
            slot.comm->all_reduce_rank_on_stream(rank, stream(l), in_ptr, out_ptr, n_floats, residual_ptr, 0u, cap_uid,
                                                 (cap_uid != 0u) ? l.queue : -1);
        } catch (...) {
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
            throw;
        }
        if (slot.comm->drain_unsafe_any()) {
            mark_comm_endpoints_unsafe(slot);
        }
        return true;
    }

    bool tp_comm_all_reduce_rank_hc(int32_t comm_id, const q4_launch & l, int32_t rank, const float * in_ptr,
                                    float * out_ptr, size_t n_floats, float * hc_streams, const float * hc_post,
                                    const float * hc_norm_w, uint32_t hc_E, int32_t hc_count, float hc_eps) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) return false;
        auto & slot = *sp;
        q4g_shared_lock slk;
        if (slot.op_mu) slk = q4g_shared_lock(*slot.op_mu);
        if (slot.comm->drain_unsafe_any()) {
            mark_comm_endpoints_unsafe(slot);
        }
        if (slot.comm->is_quarantined() || slot.comm->drain_unsafe_any()) {
            throw q4::error("q4g_ops::tp_comm_all_reduce_rank_hc: communicator is faulted or quarantined");
        }
        if (!slot.comm->supports_rank_device_sync(n_floats) || hc_E == 0u || hc_E > 4096u || (hc_E & 7u) != 0u ||
            (n_floats % hc_E) != 0u || (n_floats / hc_E) > 16u || hc_streams == nullptr || hc_post == nullptr ||
            hc_count <= 0 || hc_count > 8) {
            return false;
        }
        // A05 / A06: Tie capture emissions to (dev, queue, capture_uid) AND latch unsafe endpoints immediately!
        note_x_write(l.dev);
        const uint64_t cap_uid = active_capture_uid(l.dev, l.queue);
        if (cap_uid != 0u) {
            record_active_capture_tp_emission(l.dev, l.queue, cap_uid, slot.comm->instance_id());
        }
        try {
            slot.comm->all_reduce_rank_hc_on_stream(rank, stream(l), in_ptr, out_ptr, n_floats, hc_streams, hc_post,
                                                    hc_norm_w, hc_E, hc_count, hc_eps, 0u, cap_uid,
                                                    (cap_uid != 0u) ? l.queue : -1);
        } catch (...) {
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
            throw;
        }
        if (slot.comm->drain_unsafe_any()) {
            mark_comm_endpoints_unsafe(slot);
        }
        return true;
    }

    bool tp_comm_graph_barrier_info(int32_t comm_id, size_t *max_floats_out) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            if (max_floats_out) *max_floats_out = 0u;
            return false;
        }
        auto & slot = *sp;
        q4g_shared_lock slk;
        if (slot.op_mu) slk = q4g_shared_lock(*slot.op_mu);
        auto & comm = *slot.comm;
        const bool ok = comm.supports_graph_barrier();
        if (max_floats_out) *max_floats_out = ok ? comm.graph_barrier_max_floats() : 0u;
        return ok;
    }

    void tp_comm_graph_barrier_begin_step(int32_t comm_id, uint32_t seq_stride) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            throw q4::error("q4g_ops::tp_comm_graph_barrier_begin_step: invalid or stale comm_id");
        }
        auto & slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        const size_t n = slot.q4_devs.size();
        std::vector<void *> cs_v(n);
        for (size_t r = 0; r < n; ++r) {
            cs_v[r] = stream(q4_launch{slot.q4_devs[r], q4_queue_compute});
        }
        try {
            slot.comm->graph_barrier_begin_step(cs_v, seq_stride);
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
        } catch (...) {
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
            throw;
        }
    }

    void tp_comm_graph_barrier_rank(int32_t comm_id, int32_t rank, const float *in_ptr, float *out_ptr,
                                    size_t n_floats, uint32_t seq_off, const float *residual_ptr) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            throw q4::error("q4g_ops::tp_comm_graph_barrier_rank: invalid or stale comm_id");
        }
        auto & slot = *sp;
        q4g_shared_lock slk;
        if (slot.op_mu) slk = q4g_shared_lock(*slot.op_mu);
        if (rank < 0 || static_cast<size_t>(rank) >= slot.q4_devs.size()) {
            throw q4::error("q4g_ops::tp_comm_graph_barrier_rank: invalid rank");
        }
        const int qdev = slot.q4_devs[(size_t) rank];
        void *cs       = stream(q4_launch{qdev, q4_queue_compute});
        note_x_write(qdev);
        if (slot.comm->drain_unsafe_any()) {
            mark_comm_endpoints_unsafe(slot);
        }
        const uint64_t cap_uid = active_capture_uid(qdev, q4_queue_compute);
        if (cap_uid != 0u) {
            record_active_capture_tp_emission(qdev, q4_queue_compute, cap_uid, slot.comm->instance_id());
        }
        try {
            slot.comm->graph_barrier_all_reduce_rank(rank, cs, in_ptr, out_ptr, n_floats, seq_off, residual_ptr, 0u,
                                                     cap_uid, (cap_uid != 0u) ? q4_queue_compute : -1);
        } catch (...) {
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
            throw;
        }
        if (slot.comm->drain_unsafe_any()) {
            mark_comm_endpoints_unsafe(slot);
        }
    }

    bool tp_comm_check_barrier_fault(int32_t comm_id, uint32_t *seq_out, uint32_t *rank_out,
                                     uint32_t *peer_out, uint32_t *block_out) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) return false;
        auto & slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        maya::tp::BarrierFaultInfo bf{};
        bool faulted = false;
        try {
            faulted = slot.comm->check_barrier_fault(&bf);
        } catch (...) {
            handle_comm_wrapper_fault(slot, nullptr, true);
            throw;
        }
        if (!faulted) {
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
            return false;
        }
        // A05: On detected fault, ALWAYS trigger drain + stream verification and latch ALL endpoint owners
        // unsafe if drain fails or remains unresolved BEFORE returning true to caller!
        handle_comm_wrapper_fault(slot, nullptr, true);
        if (seq_out) *seq_out = bf.seq;
        if (rank_out) *rank_out = bf.rank;
        if (peer_out) *peer_out = bf.peer;
        if (block_out) *block_out = bf.block;
        return true;
    }

    bool tp_comm_get_meta(int32_t comm_id, q4_tp_comm_meta * out) const override {
        if (out) *out = q4_tp_comm_meta{};
        q4g_shared_lock tlk(tp_comms_mu_);
        const TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr || !sp->comm) return false;
        q4g_shared_lock slk;
        if (sp->op_mu) slk = q4g_shared_lock(*sp->op_mu);
        if (out) {
            out->instance_id      = sp->comm->instance_id();
            out->direct_graph_gen = sp->comm->direct_graph_generation();
            out->rs_graph_gen     = sp->comm->rs_graph_generation();
            out->peer_disabled    = sp->comm->peer_disabled();
            out->valid            = true;
        }
        return true;
    }

    bool tp_comm_get_last_call(int32_t comm_id, q4_tp_comm_last_call * out) const override {
        if (out) *out = q4_tp_comm_last_call{};
        q4g_shared_lock tlk(tp_comms_mu_);
        const TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr || !sp->comm) return false;
        q4g_shared_lock slk;
        if (sp->op_mu) slk = q4g_shared_lock(*sp->op_mu);
        const maya::tp::LastCallInfo lc = sp->comm->last_call();
        if (lc.algo == maya::tp::ExecutedAlgo::None) return false;
        if (out) {
            out->algo            = static_cast<uint8_t>(lc.algo);
            out->wire_fmt        = static_cast<uint8_t>(lc.wire_fmt);
            out->wire_bytes      = lc.wire_bytes;
            out->host_wire_bytes = lc.host_wire_bytes;
            out->peer_wire_bytes = lc.peer_wire_bytes;
            out->n_floats        = lc.n_floats;
            out->generation      = lc.generation;
            out->n_ranks         = lc.n_ranks;
            out->used_host_path  = lc.used_host_path;
            out->has_residual    = lc.has_residual;
            out->valid           = true;
        }
        return true;
    }

    void tp_comm_flush_rank_accounting(int32_t comm_id, bool from_graph_replay,
                                       uint32_t replayed_collectives, uint64_t replayed_wire_bytes) override {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        if (sp == nullptr) {
            throw q4::error("q4g_ops::tp_comm_flush_rank_accounting: invalid or stale comm_id");
        }
        auto & slot = *sp;
        std::unique_lock<q4g_rw_mutex> slk;
        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
        try {
            slot.comm->flush_rank_accounting(from_graph_replay, replayed_collectives, replayed_wire_bytes);
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
        } catch (...) {
            if (slot.comm->drain_unsafe_any()) {
                mark_comm_endpoints_unsafe(slot);
            }
            throw;
        }
    }

    // Test-only accessor exposing the underlying communicator for deterministic EMU fault/TSan tests.
    maya::tp::TpA2aCommunicator * test_tp_comm_ptr(int32_t comm_id) {
        q4g_shared_lock tlk(tp_comms_mu_);
        TpCommSlot * sp = decode_comm_slot_locked(comm_id);
        return sp ? sp->comm.get() : nullptr;
    }
    void test_set_tp_slot_next_gen(size_t slot_idx, uint32_t next_gen) {
        std::unique_lock<q4g_rw_mutex> tlk(tp_comms_mu_);
        if (slot_idx < tp_comms_.size()) {
            tp_comms_[slot_idx].next_gen = next_gen;
            if (!tp_comms_[slot_idx].live) {
                tp_comms_[slot_idx].retired = (next_gen == 0u || next_gen > kTpCommGenMax);
            }
        }
    }
    size_t test_pinned_destroyed_comm_count() const {
        q4g_shared_lock tlk(tp_comms_mu_);
        size_t cnt = 0u;
        for (const auto & slot : tp_comms_) {
            if (slot.destroyed_pinned && slot.comm != nullptr) ++cnt;
        }
        return cnt;
    }
#endif

    uint64_t x_write_ver(int dev) const noexcept {
        return (dev >= 0 && (size_t) dev < n_devs_ver_)
                   ? dev_x_write_ver_[(size_t) dev].load(std::memory_order_acquire)
                   : 0u;
    }
    uint64_t q8_write_ver(int dev) const noexcept {
        return (dev >= 0 && (size_t) dev < n_devs_ver_)
                   ? dev_q8_write_ver_[(size_t) dev].load(std::memory_order_acquire)
                   : 0u;
    }
    void note_x_write(int dev) const noexcept {
        if (dev >= 0 && (size_t) dev < n_devs_ver_) {
            dev_x_write_ver_[(size_t) dev].fetch_add(1u, std::memory_order_acq_rel);
        }
        if (tls().hc_i8.dev == dev) {
            tls().hc_i8 = {};
        }
    }
    // A09: Shared Q8-scratch write-version bump AND dense Q8 cache invalidation helper!
    void note_q8_write(int dev) const noexcept {
        if (dev >= 0 && (size_t) dev < n_devs_ver_) {
            dev_q8_write_ver_[(size_t) dev].fetch_add(1u, std::memory_order_acq_rel);
        }
        if (tls().hc_i8.dev == dev) {
            tls().hc_i8 = {};
        }
    }
    static bool ptr_ranges_overlap(const void * a, size_t na, const void * b, size_t nb) noexcept {
        if (a == nullptr || b == nullptr || na == 0u || nb == 0u) return false;
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
        const uintptr_t a1 = (a0 <= UINTPTR_MAX - na) ? (a0 + na) : UINTPTR_MAX;
        const uintptr_t b1 = (b0 <= UINTPTR_MAX - nb) ? (b0 + nb) : UINTPTR_MAX;
        return a0 < b1 && b0 < a1;
    }

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    void set_bp4_head(int dev, const uint8_t * dptr, int32_t n_out, float max_lo_n2, void * ctrl) override {
        if (dev < 0) {
            return;
        }
        if ((size_t) dev >= bp4_.size()) {
            bp4_.resize((size_t) dev + 1);
        }
        bp4_[(size_t) dev] = bp4_head_info{dptr, n_out, max_lo_n2, ctrl};
    }
#endif
    uint64_t kernels2_launches() const override { return kernels2_launches_.load(std::memory_order_relaxed); }
    void sync(const q4_launch & l) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
        flush_deferred_moe_comb(l);
        ensure_blk_f32(l);
        ensure_hc_xn_materialized(l);
        ensure_res_f32(l);
#endif
        note_x_write(l.dev);
        try {
            q4g_ops_base::sync(l);
        } catch (...) {
            bool has_fitq = false;
            {
                q4g_shared_lock lk(scratch_mu_);
                has_fitq = (l.dev >= 0 && (size_t) l.dev < fitq_.size() && fitq_[(size_t) l.dev] != nullptr);
            }
            if (has_fitq) {
                mark_fitq_sk_dirty(l.dev);
            }
            throw;
        }
        pf_fold();
    }
    int event_record(const q4_launch & l) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (tls().moe_x.valid && tls().moe_x.dev == l.dev) {
            const q4g_stream_t s_l  = st(l);
            const q4g_stream_t s_mx = st(tls().moe_x.l);
            if (s_l == s_mx || !stream_capturing(s_l)) {
                flush_deferred_moe_x(l);
            }
        }
#endif
        return q4g_ops_base::event_record(l);
    }
    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    if defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        flush_sm120a_relu2_cache(l);
#    endif
        if (n > 0) {
            moe_x_before_rw(l, src, n, nullptr, 0, dst, n, true);
        }
        flush_deferred_moe_comb(l);
        ensure_blk_f32(l);
        ensure_hc_xn_materialized(l);
        if (res16_overlaps(l.dev, src, n) || res16_overlaps(l.dev, dst, n)) {
            ensure_res_f32(l);
        }
#endif
        note_x_write(l.dev);
        q4g_ops_base::copy(l, dst, src, n);
    }
    void fill(const q4_launch & l, void * dst, int byte, size_t n) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    if defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        flush_sm120a_relu2_cache(l);
#    endif
        if (n > 0) {
            moe_x_before_rw(l, nullptr, 0, nullptr, 0, dst, n, true);
        }
        flush_deferred_moe_comb(l);
        ensure_blk_f32(l);
        ensure_hc_xn_materialized(l);
        if (res16_overlaps(l.dev, dst, n)) {
            ensure_res_f32(l);
        }
#endif
        note_x_write(l.dev);
        q4g_ops_base::fill(l, dst, byte, n);
    }
    void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (n > 0 && dst_dev >= 0 && dst_dev < n_devices() && src_dev >= 0 && src_dev < n_devices()) {
            const q4_launch ls_mx{src_dev, q4_queue_compute};
            const q4_launch ld_mx{dst_dev, q4_queue_compute};
            if (!stream_capturing(st(ls_mx)) && !stream_capturing(st(ld_mx))) {
                if (src_dev == dst_dev) {
                    moe_x_before_rw(ls_mx, src, n, nullptr, 0, dst, n, true);
                } else {
                    moe_x_before_rw(ls_mx, src, n, nullptr, 0, nullptr, 0, false);
                    auto & mx = tls().moe_x;
                    if (mx.valid && mx.dev == dst_dev) {
                        const size_t sb         = moe_x_src_bytes(mx.fb);
                        const size_t db         = moe_x_dst_bytes(mx.fb);
                        const bool   writes_src = ptr_overlaps(dst, n, mx.fb.a, sb);
                        const bool   writes_dst = ptr_overlaps(dst, n, mx.fb.y, db);
                        if (writes_src || (writes_dst && !ptr_covers(dst, n, mx.fb.y, db))) {
                            flush_deferred_moe_x_wait_on(ls_mx);
                        } else if (writes_dst) {
                            mx.valid = false;
                            mx.reset_ready();
                        }
                    }
                }
            }
        }
        const q4_launch ls{src_dev, q4_queue_compute};
        const q4_launch ld{dst_dev, q4_queue_compute};
#    if defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        flush_sm120a_relu2_cache(ls);
        flush_sm120a_relu2_cache(ld);
#    endif
        flush_deferred_moe_comb(ls);
        ensure_blk_f32(ls);
        ensure_hc_xn_materialized(ls);
        ensure_res_f32(ls);
        flush_deferred_moe_comb(ld);
        ensure_blk_f32(ld);
        ensure_hc_xn_materialized(ld);
        ensure_res_f32(ld);
#endif
        note_x_write(dst_dev);
        q4g_ops_base::copy_peer(dst_dev, dst, src_dev, src, n);
    }
    void graph_begin(const q4_launch & l) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
        flush_deferred_moe_comb(l);
        ensure_blk_f32(l);
        ensure_hc_xn_materialized(l);
        ensure_res_f32(l);
#endif
        note_x_write(l.dev);
        note_q8_write(l.dev);
        q4g_ops_base::graph_begin(l);
    }
    int graph_end(const q4_launch & l) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        flush_sm120a_relu2_cache(l);
#endif
        note_x_write(l.dev);
        note_q8_write(l.dev);
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
        const uint64_t       pre_cap_uid = active_capture_uid(l.dev, l.queue);
        ActiveCaptureTpState cap_tp{};
#endif
        try {
            const int g = q4g_ops_base::graph_end(l);
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
            // R56: Guard newly published context graph handle with RAII across ALL binding/publication
            // allocations so ANY exception frees the handle and rolls back every binding cleanly!
            struct LocalGraphEndGuard {
                q4g_ops_base * base  = nullptr;
                int            g     = -1;
                bool           armed = true;
                ~LocalGraphEndGuard() noexcept {
                    if (armed && base != nullptr && g >= 0) {
                        try {
                            base->q4g_ops_base::graph_free(g);
                        } catch (...) {
                        }
                    }
                }
            } g_guard{ this, g, true };

            const uint64_t exec_uid  = graph_instance_id(g);
            const uint64_t cap_uid   = graph_capture_uid(g);
            const int      cap_queue = graph_capture_queue(g);
            {
                std::lock_guard<std::mutex> clk(cap_tp_mu_);
                const uint64_t key = (cap_uid != 0u) ? cap_uid : pre_cap_uid;
                if (key != 0u) {
                    auto cit = active_capture_tp_states_.find(key);
                    if (cit != active_capture_tp_states_.end()) {
                        cap_tp = std::move(cit->second);
                        active_capture_tp_states_.erase(cit);
                    }
                }
            }
            if (exec_uid != 0u) {
                const int rt_dev = runtime_id(l.dev);
                void *    cap_s  = stream(l);
                std::unique_lock<q4g_rw_mutex> tlk(tp_comms_mu_);
                size_t max_match = 0u;
                for (size_t i = 0; i < tp_comms_.size(); ++i) {
                    const auto & slot = tp_comms_[i];
                    if (!slot.live || !slot.comm) continue;
                    for (size_t r = 0; r < slot.q4_devs.size(); ++r) {
                        if (slot.q4_devs[r] == l.dev) {
                            ++max_match;
                            break;
                        }
                    }
                }
                if (cap_tp.has_tp_nodes || max_match > 0u) {
                    // R53 / R56 / R58: Pre-allocate ext_graph_bindings_[exec_uid], arm BindRollbackGuard
                    // BEFORE rec.comms.reserve(max_match) and BEFORE bind_captured_plan_exec on ANY comm.
                    auto [bit, inserted] = ext_graph_bindings_.emplace(exec_uid, ExtGraphRecord{});
                    (void) inserted;

                    struct BindRollbackGuard {
                        std::unordered_map<uint64_t, ExtGraphRecord> & map;
                        uint64_t                                       exec_uid;
                        std::vector<TpCommSlot> &                      comms;
                        int                                            rt_dev;
                        bool                                           armed = true;
                        ~BindRollbackGuard() noexcept {
                            if (!armed) return;
                            auto it = map.find(exec_uid);
                            if (it != map.end()) {
                                for (const auto & cref : it->second.comms) {
                                    if (cref.slot_idx < comms.size() && comms[cref.slot_idx].live &&
                                        comms[cref.slot_idx].gen == cref.comm_gen && comms[cref.slot_idx].comm &&
                                        comms[cref.slot_idx].comm->instance_id() == cref.comm_owner_id) {
                                        try {
                                            std::unique_lock<q4g_rw_mutex> slk;
                                            if (comms[cref.slot_idx].op_mu) {
                                                slk = std::unique_lock<q4g_rw_mutex>(*comms[cref.slot_idx].op_mu);
                                            }
                                            comms[cref.slot_idx].comm->notify_captured_plan_destroyed(rt_dev, exec_uid);
                                        } catch (...) {
                                        }
                                    }
                                }
                                map.erase(it);
                            }
                        }
                    } rb_guard{ ext_graph_bindings_, exec_uid, tp_comms_, rt_dev, true };

                    ExtGraphRecord & rec = bit->second;
                    rec.dev              = l.dev;
                    rec.cap_queue        = (cap_queue >= 0) ? cap_queue : l.queue;
                    rec.cap_uid          = cap_uid;
                    rec.has_tp_nodes     = cap_tp.has_tp_nodes;
                    rec.unregistered_tp  = false;
                    rec.comms.clear();
                    rec.comms.reserve(max_match);

                    for (size_t i = 0; i < tp_comms_.size(); ++i) {
                        auto & slot = tp_comms_[i];
                        if (!slot.live || !slot.comm) continue;
                        for (size_t r = 0; r < slot.q4_devs.size(); ++r) {
                            if (slot.q4_devs[r] == l.dev) {
                                std::unique_lock<q4g_rw_mutex> slk;
                                if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
                                const auto bst = slot.comm->bind_captured_plan_exec(
                                    static_cast<int>(r), rt_dev, exec_uid, nullptr, cap_s, cap_uid,
                                    (cap_queue >= 0) ? cap_queue : l.queue);
                                if (bst != maya::tp::CaptureExecBindStatus::NotParticipating) {
                                    ExtGraphCommRef cref{};
                                    cref.comm_owner_id = slot.comm->instance_id();
                                    cref.slot_idx      = i;
                                    cref.comm_gen      = slot.gen;
                                    cref.rank          = static_cast<int>(r);
                                    cref.revoked       = (bst == maya::tp::CaptureExecBindStatus::Revoked);
                                    rec.comms.push_back(cref);
                                    rec.has_tp_nodes = true;
                                }
                                break;
                            }
                        }
                    }
                    // A06: If TP nodes were emitted into this capture_uid, EVERY touched communicator MUST
                    // have bound cleanly; otherwise mark unregistered_tp so graph_launch refuses it!
                    if (rec.has_tp_nodes) {
                        bool all_touched_bound = !rec.comms.empty();
                        for (uint64_t tid : cap_tp.touched_comm_ids) {
                            bool found = false;
                            for (const auto & cref : rec.comms) {
                                if (cref.comm_owner_id == tid) {
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                all_touched_bound = false;
                                break;
                            }
                        }
                        if (!all_touched_bound) {
                            rec.unregistered_tp = true;
                            for (auto & cref : rec.comms) cref.revoked = true;
                        }
                    } else if (rec.comms.empty()) {
                        ext_graph_bindings_.erase(bit);
                    }
                    rb_guard.armed = false;
                }
            }
            g_guard.armed = false;
#endif
            reclaim_retired_scratch_if_no_graphs();
            return g;
        } catch (...) {
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
            try {
                if (!cap_tp.has_tp_nodes && pre_cap_uid != 0u) {
                    std::lock_guard<std::mutex> clk(cap_tp_mu_);
                    auto cit = active_capture_tp_states_.find(pre_cap_uid);
                    if (cit != active_capture_tp_states_.end()) {
                        cap_tp = std::move(cit->second);
                        active_capture_tp_states_.erase(cit);
                    }
                }
                q4g_shared_lock tlk(tp_comms_mu_);
                for (auto & slot : tp_comms_) {
                    if (!slot.live || !slot.comm) continue;
                    bool should_abort = false;
                    if (cap_tp.has_tp_nodes) {
                        const uint64_t oid = slot.comm->instance_id();
                        should_abort = (std::find(cap_tp.touched_comm_ids.begin(), cap_tp.touched_comm_ids.end(), oid) !=
                                        cap_tp.touched_comm_ids.end());
                    } else if (l.queue == q4_queue_compute) {
                        for (size_t r = 0; r < slot.q4_devs.size(); ++r) {
                            if (slot.q4_devs[r] == l.dev) {
                                should_abort = true;
                                break;
                            }
                        }
                    }
                    if (should_abort) {
                        std::unique_lock<q4g_rw_mutex> slk;
                        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
                        slot.comm->abort_incomplete_capture_plan();
                    }
                }
            } catch (...) {}
#endif
            // A09: Reclaim retired scratch if the aborted capture was the last active capture/graph.
            reclaim_retired_scratch_if_no_graphs();
            throw;
        }
    }
    void graph_launch(const q4_launch & l, int graph) override {
        note_x_write(l.dev);
        note_q8_write(l.dev);
        bool has_fitq = false;
        bool need_rec = false;
        {
            q4g_shared_lock lk(scratch_mu_);
            if (l.dev >= 0 && (size_t) l.dev < fitq_sk_quarantined_.size() &&
                fitq_sk_quarantined_[(size_t) l.dev] != 0u) {
                throw q4::error("GPU backend: FITQ scratch context quarantined; refusing graph replay");
            }
            has_fitq = (l.dev >= 0 && (size_t) l.dev < fitq_.size() && fitq_[(size_t) l.dev] != nullptr);
            need_rec = has_fitq && (size_t) l.dev < fitq_sk_dirty_.size() && fitq_sk_dirty_[(size_t) l.dev] != 0u;
        }
        if (need_rec) {
            recover_fitq_splitk(l.dev);
        }
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
        // A06 / N05 / B11 / R33 / R53 / R54 / R55 / A05: Invoke pre-launch validation & admission across
        // ALL participating communicators BEFORE q4g_ops_base::graph_launch() submits ANY native GPU work!
        const uint64_t exec_uid = graph_instance_id(graph);
        const int      gdev     = graph_device(graph);
        if (exec_uid != 0u) {
            q4g_shared_lock tlk(tp_comms_mu_);
            const auto bit = ext_graph_bindings_.find(exec_uid);
            if (bit != ext_graph_bindings_.end()) {
                const ExtGraphRecord & rec = bit->second;
                if (rec.has_tp_nodes || !rec.comms.empty() || rec.unregistered_tp) {
                    // R54: Reject nested TP child-graph insertion into an outer active capture BEFORE admission/launch!
                    if (queue_is_capturing(l.dev, l.queue)) {
                        throw q4::error(
                            "q4g_ops::graph_launch: nested capture of a TP-bound child graph is not permitted");
                    }
                    // A06: Refuse unregistered or incomplete TP graph executables before native launch!
                    if (rec.unregistered_tp || rec.comms.empty()) {
                        throw q4::error(
                            "q4g_ops::graph_launch: unregistered or incomplete TP graph executable rejected");
                    }
                    // N05: Require compute queue for TP-bound graphs so replay cannot race the compute-queue
                    // sequence setter or bypass communicator waits!
                    if (l.queue != q4_queue_compute) {
                        throw q4::error(
                            "q4g_ops::graph_launch: TP-bound graph executable must launch on compute queue");
                    }
                    if (rec.dev != l.dev || (gdev >= 0 && gdev != l.dev)) {
                        throw q4::error(
                            "q4g_ops::graph_launch: captured TP graph executable is device-mismatched");
                    }
                    // R53: Validate EVERY participating communicator and lock in canonical slot_idx order!
                    std::vector<ExtGraphCommRef> ordered_refs = rec.comms;
                    std::sort(ordered_refs.begin(), ordered_refs.end(),
                              [](const ExtGraphCommRef & a, const ExtGraphCommRef & b) {
                                  return a.slot_idx < b.slot_idx;
                              });
                    for (const auto & cref : ordered_refs) {
                        if (cref.revoked) {
                            throw q4::error(
                                "q4g_ops::graph_launch: captured TP graph executable has a revoked communicator binding");
                        }
                        if (cref.slot_idx >= tp_comms_.size()) {
                            throw q4::error("q4g_ops::graph_launch: communicator slot invalid for captured TP graph");
                        }
                        const TpCommSlot & slot = tp_comms_[cref.slot_idx];
                        if (!slot.live || slot.destroyed_pinned || slot.gen != cref.comm_gen || !slot.comm ||
                            slot.comm->instance_id() != cref.comm_owner_id) {
                            throw q4::error(
                                "q4g_ops::graph_launch: participating communicator destroyed or stale for captured TP graph");
                        }
                    }
                    // B05 / R53: Shared lock allows concurrent rank graph_launch calls across GPUs
                    // while excluding whole-group sync/flush/reset/destroy/graph_free (which take unique_lock).
                    // Per-communicator admission and commit remain serialized internally by impl_->submit_mu.
                    std::vector<q4g_shared_lock> slot_locks;
                    slot_locks.reserve(ordered_refs.size());
                    for (size_t k = 0; k < ordered_refs.size(); ++k) {
                        if (k > 0u && ordered_refs[k].slot_idx == ordered_refs[k - 1u].slot_idx) continue;
                        TpCommSlot & slot = tp_comms_[ordered_refs[k].slot_idx];
                        if (slot.op_mu) {
                            slot_locks.emplace_back(*slot.op_mu);
                        }
                    }
                    const int rt_dev   = runtime_id(l.dev);
                    void *    launch_s = stream(l);
                    std::vector<uint64_t> cookies;
                    cookies.reserve(ordered_refs.size());
                    try {
                        for (const auto & cref : ordered_refs) {
                            TpCommSlot & slot = tp_comms_[cref.slot_idx];
                            const uint64_t ck = slot.comm->admit_captured_plan_launch_for_rank(
                                cref.rank, rt_dev, exec_uid, launch_s, /*has_launch_stream=*/true);
                            cookies.push_back(ck);
                        }
                    } catch (...) {
                        // Roll back earlier pre-launch admissions (ZERO native launch occurred yet!).
                        for (size_t j = 0; j < cookies.size(); ++j) {
                            TpCommSlot & slot = tp_comms_[ordered_refs[j].slot_idx];
                            try {
                                slot.comm->cancel_admitted_plan_launch_before_exec(cookies[j]);
                            } catch (...) {
                            }
                        }
                        // A05: Also check the failing communicator at cookies.size() and any remaining owners.
                        for (const auto & cref : ordered_refs) {
                            TpCommSlot & slot = tp_comms_[cref.slot_idx];
                            if (slot.comm && slot.comm->drain_unsafe_any()) {
                                mark_comm_endpoints_unsafe(slot);
                            }
                        }
                        throw;
                    }
                    try {
                        q4g_ops_base::graph_launch(l, graph);
                    } catch (...) {
                        if (has_fitq) {
                            mark_fitq_sk_dirty(l.dev);
                        }
                        for (size_t j = 0; j < ordered_refs.size(); ++j) {
                            TpCommSlot & slot = tp_comms_[ordered_refs[j].slot_idx];
                            try {
                                slot.comm->abort_admitted_plan_launch(cookies[j]);
                            } catch (...) {
                            }
                            if (slot.comm->drain_unsafe_any()) {
                                mark_comm_endpoints_unsafe(slot);
                            }
                        }
                        throw;
                    }
                    try {
                        for (size_t j = 0; j < ordered_refs.size(); ++j) {
                            TpCommSlot & slot = tp_comms_[ordered_refs[j].slot_idx];
                            (void) slot.comm->commit_admitted_plan_launch(cookies[j]);
                        }
                    } catch (...) {
                        // A05: Post-launch commit failure MUST abort & verify/latch unsafe across ALL owners!
                        for (size_t j = 0; j < ordered_refs.size(); ++j) {
                            TpCommSlot & slot = tp_comms_[ordered_refs[j].slot_idx];
                            handle_comm_wrapper_fault(slot, nullptr, true);
                        }
                        throw;
                    }
                    return;
                }
            }
        }
#endif
        try {
            q4g_ops_base::graph_launch(l, graph);
        } catch (...) {
            if (has_fitq) {
                mark_fitq_sk_dirty(l.dev);
            }
            throw;
        }
    }
    void graph_free(int graph) override {
        const uint64_t exec_uid = graph_instance_id(graph);
        const int      gdev     = graph_device(graph);
        const int      rt_dev   = (gdev >= 0) ? runtime_id(gdev) : -1;
        q4g_ops_base::graph_free(graph);
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
        if (exec_uid != 0u) {
            std::unique_lock<q4g_rw_mutex> tlk(tp_comms_mu_);
            const auto bit = ext_graph_bindings_.find(exec_uid);
            if (bit != ext_graph_bindings_.end()) {
                // R53 / R36: Visit EVERY participating communicator owner with ZERO heap allocations!
                for (const auto & cref : bit->second.comms) {
                    if (cref.slot_idx >= tp_comms_.size()) continue;
                    auto & slot = tp_comms_[cref.slot_idx];
                    if (slot.live && slot.gen == cref.comm_gen && slot.comm &&
                        slot.comm->instance_id() == cref.comm_owner_id) {
                        std::unique_lock<q4g_rw_mutex> slk;
                        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
                        slot.comm->notify_captured_plan_destroyed(rt_dev, exec_uid);
                    } else if (slot.destroyed_pinned && slot.comm &&
                               slot.comm->instance_id() == cref.comm_owner_id) {
                        std::unique_lock<q4g_rw_mutex> slk;
                        if (slot.op_mu) slk = std::unique_lock<q4g_rw_mutex>(*slot.op_mu);
                        slot.comm->notify_captured_plan_destroyed(rt_dev, exec_uid);
                        if (slot.pinned_ext_graph_count > 0u) --slot.pinned_ext_graph_count;
                        if (slot.pinned_ext_graph_count == 0u) {
                            const bool drained = slot.comm->teardown_drain_noalloc();
                            if (!drained || slot.comm->is_quarantined() || slot.comm->drain_unsafe_any()) {
                                mark_comm_endpoints_unsafe(slot);
                            }
                            slot.comm.reset();
                            slot.q4_devs.clear();
                            slot.rt_devs.clear();
                            slot.comp_streams.clear();
                            slot.destroyed_pinned = false;
                            slot.retired = (slot.next_gen == 0u || slot.next_gen > kTpCommGenMax);
                        }
                    }
                }
                ext_graph_bindings_.erase(bit);
            }
        }
#else
        (void) exec_uid;
        (void) rt_dev;
#endif
        reclaim_retired_scratch_if_no_graphs();
    }
    q4_dev_info info(int dev) const override {
        q4_dev_info di = q4g_ops_base::info(dev);
        if (dev >= 0 && (size_t) dev < caps_.size()) {
            const q4_gpu_caps gc = gpu_caps(dev);
            di.caps.fitq_cu_dec       = gc.fitq_cu_dec;
            di.caps.fitq_tc_f16       = gc.fitq_tc_f16;
            di.caps.fitq_tc_f16_str72 = gc.fitq_tc_f16_str72;
            di.caps.fitq_imma_state   = gc.fitq_imma_state;
            di.caps.i8g128_imma_state = gc.i8g128_imma_state;
            di.caps.sm75_tc_state     = gc.sm75_tc_state;
        }
        return di;
    }
    uint64_t q8_scratch_generation(int dev) const override {
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= q8_gen_.size()) {
            throw q4::error("q4g_ops::q8_scratch_generation: invalid device ordinal " + std::to_string(dev));
        }
        return q8_gen_[(size_t) dev];
    }
    uint64_t fitq_scratch_generation(int dev) const override {
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= fitq_gen_.size()) {
            throw q4::error("q4g_ops::fitq_scratch_generation: invalid device ordinal " + std::to_string(dev));
        }
        return fitq_gen_[(size_t) dev];
    }
    size_t retired_scratch_count(int dev) const override {
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= retired_q8_.size()) {
            throw q4::error("q4g_ops::retired_scratch_count: invalid device ordinal " + std::to_string(dev));
        }
        const size_t aux_n = ((size_t) dev < retired_aux_.size()) ? retired_aux_[(size_t) dev].size() : 0u;
        return retired_q8_[(size_t) dev].size() + retired_fitq_[(size_t) dev].size() + aux_n;
    }
    void reserve_fast(int dev, uint64_t floats) override {
        if (dev < 0 || (size_t) dev >= q8_.size()) {
            throw q4::error("q4g_ops::reserve_fast: invalid device ordinal " + std::to_string(dev));
        }
        // A09: Guard against byte-count multiplication overflow before allocating.
        if (floats > (uint64_t) (SIZE_MAX / sizeof(float))) {
            throw q4::error("q4g_ops::reserve_fast: byte-count overflow for " + std::to_string(floats) + " floats");
        }
        // B5 / W3: Repeatable mode never uses fast scratch; skip reservation and keep fast_dev_ untouched.
        if (repeatable_) {
            return;
        }
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (q8_n_[(size_t) dev] < floats) {
            // A09: Allocate replacement storage BEFORE releasing old storage so OOM preserves old pointer & generation.
            float * new_ptr = static_cast<float *>(alloc(dev, (size_t) floats * sizeof(float), q4_mem::device));
            float * old_ptr = q8_[(size_t) dev];
            // A09: Pin scratch across BOTH live graphs AND pre-publication active captures!
            const bool retain_for_graphs = (old_ptr != nullptr && live_graphs_or_captures() > 0);
            if (old_ptr != nullptr) {
                try {
                    // Always pre-reserve retired vector capacity so failed free can preserve ownership without alloc!
                    retired_q8_[(size_t) dev].reserve(retired_q8_[(size_t) dev].size() + 1u);
                    if (!retain_for_graphs) {
                        for (int q = 0; q < q4_n_queues; ++q) {
                            q4g_ops_base::sync(q4_launch{dev, q});
                        }
                    }
                } catch (...) {
                    release(dev, new_ptr, q4_mem::device);
                    throw;
                }
            }
            // A09: Publish replacement storage transactionally BEFORE releasing/retiring old_ptr; if release()
            // fails, preserve ownership of old_ptr in retired_q8_ for future retry!
            q8_[(size_t) dev]   = new_ptr;
            q8_n_[(size_t) dev] = floats;
            ++q8_gen_[(size_t) dev];
            bump_graph_scratch_gen_locked(dev);
            note_q8_write(dev);
            if (old_ptr != nullptr) {
                if (retain_for_graphs) {
                    retired_q8_[(size_t) dev].push_back(old_ptr);
                } else {
                    try {
                        release(dev, old_ptr, q4_mem::device);
                    } catch (...) {
                        retired_q8_[(size_t) dev].push_back(old_ptr);
                        throw;
                    }
                }
            }
        }
        fast_dev_[(size_t) dev] = 1;
    }

    void reserve_tc(int dev, const q4_tc_budget & b) override {
        if (dev < 0) {
            return;
        }
        if (b.bytes() == 0) {
            std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
            if ((size_t) dev < tc_.size()) {
                // A09: Clear every freed pointer immediately BEFORE calling release() and pin/retain across
                // live graphs/captures or failed frees so no mid-way throw leaves a freed pointer installed!
                if ((size_t) dev < retired_aux_.size()) {
                    retired_aux_[(size_t) dev].reserve(retired_aux_[(size_t) dev].size() + 7u);
                }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if (tls().moe_x.ready_dev == dev) {
                    tls().moe_x.reset_ready();
                }
#endif
                q4g_tc_bufs & t = tc_[(size_t) dev];
                const bool had_any = (t.w16 != nullptr || t.w16_lo != nullptr || t.x16 != nullptr ||
                                      t.x16_lo != nullptr || t.inv_wr != nullptr || t.inv_cs != nullptr ||
                                      t.hc_gate != nullptr);
                if (had_any) {
                    bump_graph_scratch_gen_locked(dev);
                }
                // A09 + F6.1.3: Detach ALL old pointers and zero capacities BEFORE fallible release calls,
                // pinning across live graphs/captures or retaining on failed frees so no freed pointer stays live!
                const q4g_tc_bufs old_t = t;
                t                       = q4g_tc_bufs{};
                void * ptrs[7] = {old_t.w16, old_t.w16_lo, old_t.x16, old_t.x16_lo,
                                  old_t.inv_wr, old_t.inv_cs, old_t.hc_gate};
                const bool retain = (live_graphs_or_captures() > 0);
                std::string first_err;
                bool        any_err = false;
                for (void * p : ptrs) {
                    if (p == nullptr) continue;
                    if (retain) {
                        if ((size_t) dev < retired_aux_.size()) {
                            retired_aux_[(size_t) dev].push_back(p);
                        }
                        continue;
                    }
                    std::string err;
                    const q4_release_outcome rr = release_checked(dev, p, q4_mem::device, &err);
                    if (!rr.freed || rr.had_error) {
                        if ((size_t) dev < retired_aux_.size()) {
                            retired_aux_[(size_t) dev].push_back(p);
                        }
                        any_err = true;
                        if (first_err.empty()) first_err = !err.empty() ? err : "GPU backend: reserve_tc release failed";
                    }
                }
                if (any_err) {
                    throw q4::error(first_err);
                }
            }
            return;
        }
        if (!gemmtc_) {
            return;
        }
        if (!dev_gemm_tc(dev) && !dev_pf_tc(dev)) {
            return;
        }
        const uint64_t x16 = std::max(b.x16, b.x16_lo);
        (void) tc_buf(dev, b.w16, x16, b.wr, b.cs, b.hcg, false, false);
        if (b.x16_lo > 0) {
            (void) tc_buf(dev, 0, b.x16_lo, 0, 0, 0, true, false);
        }
    }

    uint64_t graph_scratch_generation(int dev) const override {
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= graph_scratch_gen_.size()) {
            return 0u;
        }
        return graph_scratch_gen_[(size_t) dev];
    }

    void reserve_fitq(int dev, uint64_t floats) override {
        // A09: Validate signed device ordinal BEFORE any vector indexing/resizing (prevents negative wrap-to-OOM).
        if (dev < 0 || (size_t) dev >= fitq_.size()) {
            throw q4::error("q4g_ops::reserve_fitq: invalid device ordinal " + std::to_string(dev));
        }
        if (floats > (uint64_t) (SIZE_MAX / sizeof(float))) {
            throw q4::error("q4g_ops::reserve_fitq: byte-count overflow for " + std::to_string(floats) + " floats");
        }
        bool need_recover_only = false;
        bool fast_dev          = false;
        {
            std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
            // Never bypass or clear quarantine on growth.
            if (fitq_sk_quarantined_[(size_t) dev] != 0u) {
                throw q4::error("GPU backend: FITQ split-K context quarantined; refusing reserve_fitq");
            }
            if (fitq_n_[(size_t) dev] < floats) {
                // A09 + P1.5: Allocate & initialize replacement storage BEFORE freeing old storage (preserve old on OOM).
                const q4_gpu_caps gc_snap = gpu_caps(dev);
                float * const new_ptr = static_cast<float *>(alloc(dev, (size_t) floats * sizeof(float), q4_mem::device));
                float * const old_ptr = fitq_[(size_t) dev];
                const bool    retain_for_graphs = (old_ptr != nullptr && live_graphs_or_captures() > 0);
                const uint64_t sk_f             = std::min<uint64_t>(q4_fitq_splitk_floats(&gc_snap), floats);
                bool           draining_old     = false;
                bool           clear_submitted  = false;
                bool           new_clear_done   = (sk_f == 0u);
                try {
                    if (sk_f > 0u) {
                        const q4g_stream_t cs = st(q4_launch{dev, q4_queue_compute, {}});
                        Q4G_CHECK(Q4G(SetDevice)(runtime_id(dev)));
                        if (old_ptr != nullptr) {
                            draining_old = true;
                        }
                        clear_submitted = true;
                        Q4G_CHECK(Q4G(MemsetAsync)(new_ptr, 0, (size_t) sk_f * sizeof(float), cs));
                        const char * inject_sync_fail = std::getenv("MAYA_TEST_FITQ_RESERVE_SYNC_FAIL");
                        if (inject_sync_fail != nullptr && std::atoi(inject_sync_fail) != 0) {
                            throw q4::error("GPU backend: injected reserve_fitq first-sync failure");
                        }
                        Q4G_CHECK(Q4G(StreamSynchronize)(cs));
                        new_clear_done = true;
                    }
                    if (old_ptr != nullptr) {
                        retired_fitq_[(size_t) dev].reserve(retired_fitq_[(size_t) dev].size() + 1u);
                        if (!retain_for_graphs) {
                            draining_old = true;
                            for (int q = 0; q < q4_n_queues; ++q) {
                                q4g_ops_base::sync(q4_launch{dev, q});
                            }
                        }
                    }
                } catch (...) {
                    if (!clear_submitted || new_clear_done) {
                        try {
                            release(dev, new_ptr, q4_mem::device);
                        } catch (...) {
                        }
                    }
                    if (draining_old || (clear_submitted && !new_clear_done) || fitq_sk_dirty_[(size_t) dev] != 0u) {
                        fitq_sk_dirty_[(size_t) dev]       = 1u;
                        fitq_sk_quarantined_[(size_t) dev] = 1u;
                        ++fitq_gen_[(size_t) dev];
                        bump_graph_scratch_gen_locked(dev);
                    }
                    throw;
                }
                fitq_[(size_t) dev]          = new_ptr;
                fitq_n_[(size_t) dev]        = floats;
                fitq_sk_dirty_[(size_t) dev] = 0u;
                ++fitq_gen_[(size_t) dev];
                bump_graph_scratch_gen_locked(dev);
                if (old_ptr != nullptr) {
                    if (retain_for_graphs) {
                        retired_fitq_[(size_t) dev].push_back(old_ptr);
                    } else {
                        try {
                            release(dev, old_ptr, q4_mem::device);
                        } catch (...) {
                            retired_fitq_[(size_t) dev].push_back(old_ptr);
                            throw;
                        }
                    }
                }
            } else if (fitq_sk_dirty_[(size_t) dev] != 0u) {
                need_recover_only = true;
            }
            fast_dev = (size_t) dev < fast_dev_.size() && fast_dev_[(size_t) dev] != 0;
        }
        if (need_recover_only) {
            recover_fitq_splitk(dev);
        }
        if ((size_t) dev < caps_.size()) {
            Q4G_CHECK(Q4G(SetDevice)(runtime_id(dev)));
            q4_gpu_caps               gc = gpu_caps(dev);
            const q4g_fitq_selfchecks sc =
                q4g_fitq_selfchecks_for(repeatable_, fast_dev, fitq_fast_, gemmtc_, q4_gpu_dense8_env(),
                                        q4_gpu_kernels2_env());
            gc.fitq_imma_state   = 0;
            gc.i8g128_imma_state = 0;
            gc.sm75_tc_state     = 0;
            if (sc.fitq_int8) {
                q4g_fitq_prepare_imma(&gc);
            }
            if (sc.dense8) {
                q4g_i8g128_imma_prepare(&gc);
            }
            if (sc.k2_tc) {
                q4g_sm75_tc_prepare(&gc);
            }
            std::lock_guard<std::mutex> clk(caps_mu_);
            caps_[(size_t) dev].gpu = gc;
        }
    }

    void fb(const q4_launch & l, const q4a_fb & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    if defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        flush_sm120a_relu2_cache(l);
#    endif
        flush_deferred_moe_comb(l);
        if (res16_overlaps(l.dev, a.a, sizeof(float)) || res16_overlaps(l.dev, a.b, sizeof(float)) ||
            res16_overlaps(l.dev, a.y, sizeof(float))) {
            ensure_res_f32(l);
        }
        const bool can_defer_sm120 =
#    if defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            a.seq.T_cap > 0 && a.k_il > 0 && sm120a_native_allowed(l, a.seq.T_cap * a.k_il, true);
#    else
            false;
#    endif
        const bool can_defer_pftc =
            l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ && gemm_env() == 0 &&
            a.seq.T_cap > 0 && a.k_il > 0 && a.seq.T_cap * a.k_il >= pftc_min_t(l.dev) && dev_pf_tc(l.dev);
        if (a.op == q4fb_moe_x && a.seq.step != nullptr && a.a != nullptr && a.y != nullptr && a.n > 0 &&
            a.k0 > 1 && a.k_il > 0 && a.k_il <= a.k0 &&
            (can_defer_pftc || can_defer_sm120) && !stream_capturing(st(l))) {
            auto & mx = tls().moe_x;
            if (mx.valid) {
                if (mx.dev != l.dev) {
                    const q4_launch ml  = mx.l;
                    const q4a_fb    mfb = mx.fb;
                    mx.valid            = false;
                    mx.reset_ready();
                    q4fb_launch(st(ml), mfb);
                    (void) st(l);
                } else {
                    flush_deferred_moe_x(l);
                }
            }
            mx.valid = true;
            mx.dev   = l.dev;
            mx.l     = l;
            mx.fb    = a;
            mx.reset_ready();
            return;
        }
        moe_x_before_fb(l, a);
#endif
        pf_span pf(*this, l, PF_FB, a.seq.T_cap > 8);
        note_x_write(l.dev);
        q4fb_launch(st(l), a);
    }

    void mm(const q4_launch & l, const q4a_mm & a) override {
        q4g_dense8_note(a.w);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        flush_sm120a_relu2_cache(l);
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (tls().hc_bf16.x != nullptr && tls().hc_bf16.x == a.x && tls().hc_bf16.dev == l.dev &&
            tls().hc_bf16.T == a.T && tls().hc_bf16.cols == a.w.n_in && a.ldx == a.w.n_in &&
            a.cols == nullptr && a.tiles == nullptr && a.T >= 32 && a.w.n_out > 0 &&
            l.mode.kernels2 && (l.mode.fast || l.mode.prompt_fast) && gemmtc_ && gemm_env() == 0 &&
            dev_gemm_tc(l.dev) && l.mode.fast_cls == q4fast_hc && q4g_tc_hip_bf16_direct_ok(a.w)) {
            const int64_t       ldk = q4k_tc_ldk(a.w.n_in);
            const uint64_t      w16_need =
                (a.T > 512 && a.w.type != q4::T_BF16 && a.w.type != q4::T_I8G128)
                    ? ((uint64_t) a.w.n_out * (uint64_t) ldk)
                    : 0ull;
            const q4g_tc_bufs & tb  = tc_buf(l.dev, w16_need, (uint64_t) a.T * (uint64_t) ldk, 0, 0, 0, false);
            if (tls().hc_bf16.ldk == (int32_t) ldk && tls().hc_bf16.x16 == tb.x16) {
                pf_span pf(*this, l, PF_GEMM, true);
                const q4_gpu_caps gc_tc = gpu_caps(l.dev);
                q4g_gemm_tc(st(l), a, tb, true, false, &gc_tc, true);
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
#if defined(Q4_GPU_CUDA)
        flush_deferred_moe_comb(l);
#endif
        ensure_hc_xn_materialized(l);
#endif
        note_x_write(l.dev);
        const q4g_stream_t s = st(l);
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (a.tiles == nullptr) {
            moe_x_before_mm(l, a);
        }
#endif
        if (a.w.type == q4::T_FITQ) {
            // G1.1: Run full descriptor contract validation BEFORE ANY specialized dispatch (incl. BP4).
            validate_fitq_mm_operand(a, "q4g_backend::mm");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (a.tiles != nullptr) {
                moe_x_before_mm(l, a);
            }
#endif
            pf_span        pf(*this, l, a.tiles != nullptr ? PF_GEMM_GROUP : (a.T > 8 ? PF_GEMM : PF_GEMV), a.T > 8);
            const bool     use_fast =
                fitq_fast_ && (l.mode.fast || (a.T > 8 && l.mode.prompt_fast) ||
                               ((l.mode.fast_cls & q4fast_gdn) != 0 && l.mode.any_fast));
            const q4_gpu_caps   gc    = gpu_caps(l.dev);
            const uint64_t      min_f = q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out,
                                                              a.tiles != nullptr, use_fast, &gc);
            auto                fq_pin = pin_fitq_buf(l.dev, min_f);
            const uint64_t      cap_f  = fq_pin.cap;
            float *             buf    = fq_pin.ptr;
            fitq_sk_guard       fguard(*this, l.dev);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (a.tiles == nullptr && a.w.experts == nullptr && a.epi != q4_epi_hc_combine &&
                l.dev >= 0 && (size_t) l.dev < bp4_.size() && bp4_[(size_t) l.dev].dptr != nullptr &&
                a.w.data == bp4_[(size_t) l.dev].dptr) {
                const bp4_head_info & bh = bp4_[(size_t) l.dev];
                q4g_fitq_mm_bp4_hip(s, a, buf, cap_f, &gc, bh.n_out, bh.max_lo_n2, bh.ctrl, l.mode.head_argmax,
                                    l.mode.head_hi4 && dev_is_gfx1100(l.dev));
                fguard.commit();
                return;
            }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (a.tiles == nullptr && a.w.experts == nullptr && a.epi != q4_epi_hc_combine &&
                l.dev >= 0 && (size_t) l.dev < bp4_.size() && bp4_[(size_t) l.dev].dptr != nullptr &&
                a.w.data == bp4_[(size_t) l.dev].dptr) {
                const bp4_head_info & bh = bp4_[(size_t) l.dev];
                if (q4g_p4_compiled() && q4g_p4_cur_dev()) {
                    if (q4g_p4_fitq_mm_bp4(s, a, buf, cap_f, bh.n_out, bh.max_lo_n2, bh.ctrl, l.mode.head_argmax)) {
                        fguard.commit();
                        return;
                    }
                } else {
                    q4g_fitq_mm_bp4_cuda(s, a, buf, cap_f, &gc, bh.n_out, bh.max_lo_n2, bh.ctrl, l.mode.head_argmax,
                                         l.mode.head_hi4);
                    fguard.commit();
                    return;
                }
            }
#endif
            q4g_fitq_mm(s, a, buf, cap_f, &gc, use_fast);
            fguard.commit();
            return;
        }
        // a prompt (T > 8) of a type G4's GEMM takes: the canonical GEMM (bit for bit the GEMV's column), or, for a
        // class the fast mask lets through and from the size on where it wins, the matrix-unit body (4.3). The F16
        // body is the A/B (MAYA_Q4_GPU_GEMM=f16) and never chosen by itself: measured on a V100 at T = 65 .. 114 it
        // is the slowest of the three (108.2 tok/s of prompt against the canonical GEMM's 114.8 and the
        // matrix-unit body's 113.3), and below T = 256 the canonical body wins (and it is the exact one). The
        // batched prompt switch (4.7) gates them as well: MAYA_Q4_GPU_PREFILL=0 leaves every prompt GEMM canonical
        const int  gemm_k = gemm_env();
        // Dense 8-bit group-128 prompt path on cc >= 8.0: INT8 Tensor Core IMMA (W8A8, integer-exact per group of 128,
        // bit-identical to q4k_dec_i8g128), chunked into pre-reserved q8_buf scratch (zero out-of-plan allocation).
        // Excludes precision-critical classes (router, head, unclassified) that require FP22 in q4g_gemm_tc.
        const q4_gpu_caps gc_mm = gpu_caps(l.dev);
        if (gemm_k != 4 && gemm_k != 1 && gemm_k != 2 && a.w.type == q4::T_I8G128 && a.T > 8 &&
            !l.mode.verify_window && a.cols == nullptr && a.tiles == nullptr &&
            l.mode.fast_cls != q4fast_router && l.mode.fast_cls != q4fast_head && l.mode.fast_cls != 0 &&
            (l.mode.prompt_fast || l.mode.any_fast) &&
            q4g_i8g128_imma_mm_supported(s, a, &gc_mm)) {
            const uint64_t rb    = q4_i8g128_row_bytes(a.w.n_in);
            const uint64_t rfl   = rb / sizeof(float);
            int32_t        max_t = 0;
            auto           q8_pin = pin_q8_buf_for_chunks(l.dev, rfl, a.T, max_t);
            if (max_t > 0) {
                pf_span             pf(*this, l, PF_GEMM, true);
                const q4_gpu_caps   gc = gc_mm;
                uint8_t *           xq = reinterpret_cast<uint8_t *>(q8_pin.ptr);
                for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
                    q4a_mm k = a;
                    k.T      = a.T - t0 < max_t ? a.T - t0 : max_t;
                    k.x      = a.x + (int64_t) t0 * a.ldx;
                    k.y      = a.y + (int64_t) t0 * a.ldy;
                    if (a.y2 != nullptr) {
                        k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                    }
                    if (a.col_scale != nullptr) {
                        k.col_scale = a.col_scale + t0;
                    }
                    note_q8_write(l.dev);
                    q4g_quant_i8g128(s, k.x, k.ldx, k.T, k.w.n_in, xq);
#if (defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)) || (defined(Q4_GPU_EMU) && (Q4_EMU_WARP == 32))
                    // A09: Record cached Q8 ONLY when full byte ranges are non-overlapping and tied to
                    // live (queue, gen, x_ver, q8_ver, producer).
                    const size_t x_bytes  = (size_t) a.T * (size_t) a.ldx * sizeof(float);
                    const size_t y_bytes  = (size_t) a.T * (size_t) std::max<int32_t>(a.ldy, a.w.n_out) * sizeof(float);
                    const size_t y2_bytes = (a.y2 != nullptr)
                                                ? ((size_t) a.T * (size_t) std::max<int32_t>(a.ldy2, a.w.n_out) * sizeof(float))
                                                : 0u;
                    if (t0 == 0 && k.T == a.T && a.ldx == a.w.n_in &&
                        !ptr_ranges_overlap(a.x, x_bytes, a.y, y_bytes) &&
                        !ptr_ranges_overlap(a.x, x_bytes, a.y2, y2_bytes)) {
                        tls().hc_i8 = {a.x, xq, a.T, a.w.n_in, a.ldx, l.dev, l.queue, q8_pin.gen,
                                       x_write_ver(l.dev), q8_write_ver(l.dev), Q4G_Q8_PROD_MM_I8};
                    }
#endif
                    q4g_i8g128_imma_mm(s, k, xq, &gc, l.mode.prompt_fast);
                    if (l.mode.kernels2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                }
                return;
            }
        }
        if (gemm_k != 4 && a.T > 8 && !l.mode.verify_window && a.w.n_out == 1 &&
            (a.w.type == q4::T_BF16 || a.w.type == q4::T_F32) &&
            (a.w.n_in & 3) == 0 && a.epi == q4_epi_none && a.cols == nullptr && a.tiles == nullptr &&
            (l.mode.prompt_fast || l.mode.any_fast)) {
            pf_span pf(*this, l, PF_GEMM, true);
            if (a.w.type == q4::T_F32) {
                q4g_f32_row1_pf(s, a);
            } else {
                q4g_bf16_row1_pf(s, a);
            }
            return;
        }
        if (gemm_k != 4 && a.T > 8 && !l.mode.verify_window && a.cols == nullptr && a.tiles == nullptr &&
            (q4g_gemm_supported(a.w.type) || a.w.type == q4::T_I8G128)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    if defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            if (sm120a_native_allowed(l, a.T, false, true) && a.w.type == q4::T_MXFP4 && (a.w.n_in % 64) == 0 &&
                a.w.data != nullptr &&
                (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_col ||
                 a.epi == q4_epi_scale_silu_lo)) {
                q4a_check_gemm(a, "gemm_sm120a");
                pf_span pf(*this, l, PF_GEMM, true);
                const uint64_t fp8_b = ((uint64_t) a.T * (uint64_t) a.w.n_in + 255ull) & ~255ull;
                const uint64_t sf_b  = (uint64_t) a.T * (uint64_t) (a.w.n_in >> 5);
                const uint64_t x16_n = (fp8_b + sf_b + 1ull) / 2ull;
                const q4g_tc_bufs & tb = tc_buf(l.dev, 0, x16_n, 0, 0, 0, false);
                uint8_t * x_fp8 = reinterpret_cast<uint8_t *>(tb.x16);
                uint8_t * x_sf  = x_fp8 + fp8_b;
                q4g_sm120a::launch_quant_f32_to_mxfp8(a.x, a.ldx, a.T, a.w.n_in, x_fp8, x_sf, s);
                Q4G_CHECK(Q4G(GetLastError)());
                q4g_sm120a::launch_dense_mxfp4_w4a8(a, x_fp8, x_sf, s);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            if (sm120a_native_allowed(l, a.T, false, true) && a.w.type == q4::T_NVFP4 && (a.w.n_in % 64) == 0 &&
                a.w.data != nullptr &&
                (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_col ||
                 a.epi == q4_epi_scale_silu_lo)) {
                q4a_check_gemm(a, "gemm_sm120a");
                pf_span pf(*this, l, PF_GEMM, true);
                const uint64_t      need_b  = q4g_sm120a::nvfp4_act_bytes(a.T, a.w.n_in, true);
                const q4g_tc_bufs & tb      = tc_buf(l.dev, 0, (need_b + 1ull) / 2ull, 0, 0, 0, false);
                uint8_t * const     scratch = reinterpret_cast<uint8_t *>(tb.x16);
                q4g_sm120a::launch_quant_f32_to_nvfp4(a.x, a.ldx, a.T, a.w.n_in, scratch, true, s);
                Q4G_CHECK(Q4G(GetLastError)());
                q4g_sm120a::launch_dense_nvfp4_mxf4nvf4(a, scratch, a.T, true, s);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
#    endif
#endif
#if defined(Q4_GPU_HIP)
            // AMD: the prompt body serves every class, not only a mask class. For 9 <= T < 32, fall through to the
            // batched 8-column decode GEMV path instead of slow canonical GEMM; from T >= 32 use WMMA.
            const bool tc_ok = (l.mode.fast || l.mode.prompt_fast) && gemmtc_ && gemm_k == 0 && a.T >= 32 &&
                               dev_gemm_tc(l.dev);
            const bool small_batched = (l.mode.fast || l.mode.prompt_fast) && gemmtc_ && gemm_k == 0 && a.T < 32 &&
                                       dev_gemm_tc(l.dev);
            const bool ok    = (l.mode.fast || l.mode.prompt_fast) && dev_gemm_mma(l.dev);
#else
            const bool tc_ok         = l.mode.any_fast && l.mode.prompt_fast && gemmtc_ &&
                                       gemm_k == 0 && a.T >= tc_min_t(l.dev) && dev_gemm_tc(l.dev);
            const bool small_batched = q4g_nv_only && !tc_ok && decmm_ && a.w.type == q4::T_Q8_0 &&
                                       a.T <= 32 && gpu_caps(l.dev).cc >= 70 &&
                                       ((l.mode.fast && l.mode.fast_cls != q4fast_head) ||
                                        (!l.mode.prompt_fast && !l.mode.fast && l.mode.fast_cls == q4fast_gdn &&
                                         l.mode.any_fast));
            const bool ok            = l.mode.fast && l.mode.prompt_fast && dev_gemm_mma(l.dev);  // a mask class, while the prompt path runs
#endif
            if (!small_batched && (a.w.type != q4::T_I8G128 || tc_ok)) {
            pf_span pf(*this, l, PF_GEMM, true);
            if (tc_ok) {
                const int64_t       ldk = q4k_tc_ldk(a.w.n_in);
                if (q4g_nv_only && l.mode.fast_cls == q4fast_hc && q4g_hc_down_tc_supported(a)) {
                    const q4g_tc_bufs & tb = tc_buf(l.dev, (uint64_t) a.w.n_out * ldk, 0, a.w.n_out, 0, 0, false);
                    q4g_hc_down_tc(s, a, tb);
                    return;
                }
#if defined(Q4_GPU_HIP)
                const bool use_fp22 = (l.mode.fast_cls == q4fast_router || l.mode.fast_cls == q4fast_head || l.mode.fast_cls == 0);
#    if !defined(Q4_GPU_EMU)
                if (dev_is_gfx1151(l.dev) && l.mode.kernels2 && !use_fp22 && a.w.type == q4::T_I8G128 &&
                    q4g_tc_hip_bf16_direct_ok(a.w)) {
                    const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, 0, 0, false);
                    uint8_t *           xq = reinterpret_cast<uint8_t *>(tb.x16);
                    note_q8_write(l.dev);
                    q4g_quant_i8g128(s, a.x, a.ldx, a.T, a.w.n_in, xq);
                    const q4_gpu_caps gc_hip_i8 = gpu_caps(l.dev);
                    q4g_gemm_tc_hip_i8g128(s, a, xq, &gc_hip_i8);
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    return;
                }
#    endif
                const bool hip_bf16 = (l.mode.kernels2 || a.w.type == q4::T_BF16) && !use_fp22 &&
                                      q4g_tc_hip_bf16_direct_ok(a.w);
                const uint64_t w16_need =
                    (hip_bf16 && a.T > 512 && a.w.type != q4::T_BF16 && a.w.type != q4::T_I8G128)
                        ? ((uint64_t) a.w.n_out * (uint64_t) ldk)
                        : 0ull;
                const q4g_tc_bufs & tb = hip_bf16
                    ? tc_buf(l.dev, w16_need, (uint64_t) a.T * (uint64_t) ldk, 0, 0, 0, false)
                    : tc_buf(l.dev, (uint64_t) a.w.n_out * (uint64_t) ldk, (uint64_t) a.T * (uint64_t) ldk,
                             (uint64_t) a.w.n_out, (uint64_t) a.T, 0);
#else
                const bool use_fp22 = is_fp22_cls(l);
                const bool cuda_bf16_direct = (gpu_caps(l.dev).cc == 70 && !use_fp22 &&
                                               (l.mode.kernels2 || a.w.type == q4::T_BF16) &&
                                               q4g_tc_bf16_direct_ok(a.w) && q4g_tc_v70_bf16_capable());
                const q4g_tc_bufs & tb = cuda_bf16_direct
                    ? tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, (uint64_t) a.T, 0, false)
                    : tc_buf(l.dev, (uint64_t) a.w.n_out * (uint64_t) ldk,
                             (uint64_t) a.T * (uint64_t) ldk, (uint64_t) a.w.n_out,
                             (uint64_t) a.T, 0);
#endif
                const q4_gpu_caps gc_tc = gpu_caps(l.dev);
                q4g_gemm_tc(s, a, tb, false, use_fp22, &gc_tc, l.mode.kernels2);
                if (l.mode.kernels2) {
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                }
            } else
            if (!ok || (gemm_k == 0 && a.T < gemm_mma_min_)) {
                q4g_gemm(s, a);
            } else if (gemm_k == 2) {
                q4g_gemm_f16(s, a);
            } else {
#if defined(Q4_GPU_HIP)
                // the AMD prompt body: its activation-column scales once for the launch, in the same scratch the
                // fast GEMV's quantised inputs use (q8_buf: per context, reserved for T_cap columns of the widest
                // input)
                if (!csx_on()) {
                    q4g_gemm_mma(s, a);
                } else {
                    auto   q8_pin = pin_q8_buf(l.dev, (uint64_t) a.T);
                    q4a_mm c      = a;
                    q4a_mm q      = a;
                    q.y           = q8_pin.ptr;
                    q.ldy         = 1;
                    q4g_csx(s, q);
                    c.csx = q.y;
                    q4g_gemm_mma(s, c);
                }
#else
                q4g_gemm_mma(s, a);
#endif
            }
            return;
            }
        }
        // a grouped launch (tiles): the prefill MoE's expert blocks (4.7). The F16 grouped body (gpu/q4k_pfil.h,
        // decodes each weight row once per 64-column tile) is opt-in: it is the one fast body whose F16 staging of
        // the columns and the weights moves a prompt's logits measurably (a 25-prefix A/B against the canonical
        // grouped body: KL max 1.5e-2, one flip at a 0.078 margin, for ~5% of a 512-token chunk), so the default
        // keeps the canonical grouped GEMM (bit for bit the per-slot path) and MAYA_Q4_GPU_GEMM=f16|mma selects it.
        if (a.tiles != nullptr && a.cols != nullptr && q4g_gemm_supported(a.w.type)) {
            if (a.max_experts <= 0) {
                throw q4::error("GPU backend: grouped mm requires positive max_experts");
            }
            pf_span pf(*this, l, PF_GEMM_GROUP, true);
            const int g = gemm_env();
            q4a_mm a_grp = a;
#if !defined(Q4_GPU_EMU)
            {
                const auto & mb = tls().moe_bucket;
                if (a_grp.max_slots <= 0 && mb.valid && mb.dev == l.dev && mb.st == s && mb.bucket == a.cols &&
                    mb.tiles == a.tiles && mb.act_slots == a.T && mb.phys_slots > a.T) {
                    a_grp.max_slots = mb.phys_slots;
                }
            }
#endif
            // from four full tiles' worth of columns on (a chunk of 256 inputs at eight slots): below that the
            // dispatch's tiles are narrower than a quarter of its 64 columns and the canonical grouped GEMM, which
            // shares a decode between 4 columns only, is the better and the exact one
#if defined(Q4_GPU_HIP)
            // AMD: pre-converted X_f16 + wave32 WMMA grouped MoE; always dispatch q4g_pf_tc when
            // prompt_fast + gemmtc_ + dev_pf_tc are active (using moe_bucket phys_slots, max_slots,
            // or T_slots) instead of falling back to scalar q4g_pf_gemm.
            if (l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ && g == 0 && a_grp.T >= 1 && dev_pf_tc(l.dev)) {
#if !defined(Q4_GPU_EMU)
                const auto & mb = tls().moe_bucket;
                const bool   mb_hit = mb.valid && mb.dev == l.dev && mb.st == s && mb.bucket == a_grp.cols &&
                                      mb.tiles == a_grp.tiles && mb.act_slots == a_grp.T && mb.phys_slots >= a_grp.T;
                const int32_t phys = mb_hit ? mb.phys_slots : (a_grp.max_slots >= a_grp.T ? a_grp.max_slots : a_grp.T);
                if (phys >= a_grp.T) {
                    const int64_t       ldk = q4k_tc_ldk(a_grp.w.n_in);
                    const q4g_tc_bufs & tb =
                        tc_buf(l.dev, 0, (uint64_t) phys * (uint64_t) ldk, 0, (uint64_t) phys, 0, false);
                    q4g_pf_tc(s, a_grp, tb, false, 1, false, phys, 0.0f, false, nullptr, 0, a_grp.max_experts);
                    return;
                }
#endif
            }
            // AMD: the grouped body is the default of a prompt (its matrix-unit body is the design's, run to run
            // bit-identical: tests/maya-core/gpu_real/q4_real_pfil_amd.cpp); MAYA_Q4_GPU_GEMM=canon keeps the
            // canonical grouped GEMM for the A/B
            const bool pf_ok = l.mode.prompt_fast && !l.mode.verify_window && g != 1 && a_grp.T >= 2048;
#else
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            if (sm120a_native_allowed(l, a.T, true) && a.w.type == q4::T_MXFP4 && (a.w.n_in % 64) == 0 &&
                a.n_tiles > 0 &&
                (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_col)) {
                q4a_check_pf_gemm(a, "gemm_pf_sm120a");
                auto &         mx        = tls().moe_x;
                const size_t   out_b     = mm_out_bytes(l.dev, a);
                const size_t   out2_b    = mm_out2_bytes(l.dev, a);
                const bool     use_mx    = (mx.valid && mx.dev == l.dev && st(mx.l) == s && a.x == mx.fb.y &&
                                            a.ldx == mx.fb.n && a.w.n_in > 0 && a.w.n_in <= mx.fb.n &&
                                            mx.fb.k0 > 1 && mx.fb.k_il > 0 && mx.fb.k_il <= mx.fb.k0 &&
                                            mx.fb.seq.T_cap > 0 && a.T <= mx.fb.seq.T_cap * mx.fb.k_il &&
                                            !ptr_overlaps(a.y, out_b, mx.fb.a, moe_x_src_bytes(mx.fb)) &&
                                            !ptr_overlaps(a.y, out_b, mx.fb.y, moe_x_dst_bytes(mx.fb)) &&
                                            !ptr_overlaps(a.y2, out2_b, mx.fb.a, moe_x_src_bytes(mx.fb)) &&
                                            !ptr_overlaps(a.y2, out2_b, mx.fb.y, moe_x_dst_bytes(mx.fb)));
                if (!use_mx) {
                    moe_x_before_mm(l, a);
                }
                const int32_t  x_div     = use_mx ? mx.fb.k0 : 1;
                const int32_t  x_rows    = use_mx ? mx.fb.seq.T_cap : a.T;
                const bool     compact_x = (!use_mx) && (a.cols != nullptr);
                const float *  x_src     = use_mx ? mx.fb.a : a.x;
                const uint64_t fp8_b     = ((uint64_t) x_rows * (uint64_t) a.w.n_in + 255ull) & ~255ull;
                const uint64_t sf_b      = (uint64_t) x_rows * (uint64_t) (a.w.n_in >> 5);
                const uint64_t need_b    = fp8_b + sf_b;
                const uint64_t x16_n     = (need_b + 1ull) / 2ull;
                const q4g_tc_bufs & tb   = tc_buf(l.dev, 0, x16_n, 0, 0, 0, false, !use_mx);
                uint8_t * x_fp8          = reinterpret_cast<uint8_t *>(tb.x16);
                uint8_t * x_sf           = x_fp8 + fp8_b;
                const bool x_hit         = use_mx && mx.matches(moe_x_fmt::mxfp8, x_src, a.ldx, x_rows, a.w.n_in,
                                                                l.dev, s, tb.x16, nullptr, need_b);
                if (!x_hit) {
                    if (use_mx) {
                        mx.reset_ready();
                    }
                    q4g_sm120a::launch_quant_f32_to_mxfp8_indexed(x_src, a.ldx, x_rows, a.w.n_in,
                                                                  compact_x ? a.cols : nullptr, x_fp8, x_sf, s,
                                                                  compact_x ? a.tiles : nullptr,
                                                                  compact_x ? a.n_tiles : 0);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                q4g_sm120a::launch_grouped_mxfp4_w4a8_ext(a, x_div, compact_x, x_fp8, x_sf, s, x_rows);
                Q4G_CHECK(Q4G(GetLastError)());
                if (use_mx) {
                    mx.set_ready(moe_x_fmt::mxfp8, x_src, a.ldx, x_rows, a.w.n_in, l.dev, s, tb.x16, nullptr, need_b);
                }
                return;
            }
            if (sm120a_native_allowed(l, a.T, true) && a.w.type == q4::T_NVFP4 && (a.w.n_in % 64) == 0 &&
                a.n_tiles > 0 &&
                (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_col)) {
                q4a_check_pf_gemm(a, "gemm_pf_sm120a");
                auto &         mx        = tls().moe_x;
                const size_t   out_b     = mm_out_bytes(l.dev, a);
                const size_t   out2_b    = mm_out2_bytes(l.dev, a);
                const bool     use_mx    = (mx.valid && mx.dev == l.dev && st(mx.l) == s && a.x == mx.fb.y &&
                                            a.ldx == mx.fb.n && a.w.n_in > 0 && a.w.n_in <= mx.fb.n &&
                                            mx.fb.k0 > 1 && mx.fb.k_il > 0 && mx.fb.k_il <= mx.fb.k0 &&
                                            mx.fb.seq.T_cap > 0 && a.T <= mx.fb.seq.T_cap * mx.fb.k_il &&
                                            !ptr_overlaps(a.y, out_b, mx.fb.a, moe_x_src_bytes(mx.fb)) &&
                                            !ptr_overlaps(a.y, out_b, mx.fb.y, moe_x_dst_bytes(mx.fb)) &&
                                            !ptr_overlaps(a.y2, out2_b, mx.fb.a, moe_x_src_bytes(mx.fb)) &&
                                            !ptr_overlaps(a.y2, out2_b, mx.fb.y, moe_x_dst_bytes(mx.fb)));
                if (!use_mx) {
                    moe_x_before_mm(l, a);
                }
                const int32_t  x_div     = use_mx ? mx.fb.k0 : 1;
                const int32_t  x_rows    = use_mx ? mx.fb.seq.T_cap : a.T;
                const bool     compact_x = (!use_mx) && (a.cols != nullptr);
                const float *  x_src     = use_mx ? mx.fb.a : a.x;
                const uint64_t need_b    = q4g_sm120a::nvfp4_act_bytes(x_rows, a.w.n_in, true);
                const q4g_tc_bufs & tb   = tc_buf(l.dev, 0, (need_b + 1ull) / 2ull, 0, 0, 0, false, !use_mx);
                uint8_t * const scratch  = reinterpret_cast<uint8_t *>(tb.x16);
                const bool x_hit         = use_mx && mx.matches(moe_x_fmt::nvfp4, x_src, a.ldx, x_rows, a.w.n_in,
                                                                l.dev, s, tb.x16, nullptr, need_b);
                if (!x_hit) {
                    if (use_mx) {
                        mx.reset_ready();
                    }
                    q4g_sm120a::launch_quant_f32_to_nvfp4(x_src, a.ldx, x_rows, a.w.n_in, scratch, true, s,
                                                          compact_x ? a.cols : nullptr,
                                                          compact_x ? a.tiles : nullptr,
                                                          compact_x ? a.n_tiles : 0);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                q4g_sm120a::launch_grouped_nvfp4_mxf4nvf4(a, x_div, scratch, x_rows, true, s, compact_x);
                Q4G_CHECK(Q4G(GetLastError)());
                if (use_mx) {
                    mx.set_ready(moe_x_fmt::nvfp4, x_src, a.ldx, x_rows, a.w.n_in, l.dev, s, tb.x16, nullptr, need_b);
                }
                return;
            }
#endif
            if (l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ && g == 0 && a.T >= pftc_min_t(l.dev) &&
                dev_pf_tc(l.dev)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                const int64_t ldk = q4k_tc_ldk(a.w.n_in);
                auto & mx = tls().moe_x;
                const size_t out_b  = mm_out_bytes(l.dev, a);
                const size_t out2_b = mm_out2_bytes(l.dev, a);
                const bool use_mx = (mx.valid && mx.dev == l.dev && st(mx.l) == s && a.x == mx.fb.y &&
                                     a.ldx == mx.fb.n && a.w.n_in > 0 && a.w.n_in <= mx.fb.n &&
                                     mx.fb.k0 > 1 && mx.fb.k_il > 0 && mx.fb.k_il <= mx.fb.k0 &&
                                     mx.fb.seq.T_cap > 0 && a.T <= mx.fb.seq.T_cap * mx.fb.k_il &&
                                     !ptr_overlaps(a.y, out_b, mx.fb.a, moe_x_src_bytes(mx.fb)) &&
                                     !ptr_overlaps(a.y, out_b, mx.fb.y, moe_x_dst_bytes(mx.fb)) &&
                                     !ptr_overlaps(a.y2, out2_b, mx.fb.a, moe_x_src_bytes(mx.fb)) &&
                                     !ptr_overlaps(a.y2, out2_b, mx.fb.y, moe_x_dst_bytes(mx.fb)));
                if (use_mx) {
                    const int32_t       x_div  = mx.fb.k0;
                    const int32_t       x_rows = mx.fb.seq.T_cap;
                    q4a_mm              ax     = a_grp;
                    ax.x                       = mx.fb.a;
                    const uint64_t      need_b = (uint64_t) x_rows * (uint64_t) ldk * sizeof(uint16_t);
                    const q4g_tc_bufs & tb =
                        tc_buf(l.dev, 0, (uint64_t) x_rows * (uint64_t) ldk, 0, (uint64_t) x_rows, 0, false, false);
                    const bool x_hit = mx.matches(moe_x_fmt::pf_f16, mx.fb.a, a.ldx, x_rows, a.w.n_in,
                                                  l.dev, s, tb.x16, tb.inv_cs, need_b);
                    if (!x_hit) {
                        mx.reset_ready();
                    }
                    q4g_pf_tc(s, ax, tb, x_hit, x_div, false, x_rows, 0.0f, false, nullptr, 0, a_grp.max_experts);
                    mx.set_ready(moe_x_fmt::pf_f16, mx.fb.a, a.ldx, x_rows, a.w.n_in,
                                 l.dev, s, tb.x16, tb.inv_cs, need_b);
                    return;
                }
                const auto & mb = tls().moe_bucket;
                const bool   mb_hit = mb.valid && mb.dev == l.dev && mb.st == s && mb.bucket == a_grp.cols &&
                                      mb.tiles == a_grp.tiles && mb.act_slots == a_grp.T && mb.phys_slots >= a_grp.T;
                if (mb_hit) {
                    moe_x_before_mm(l, a_grp);
                    const int32_t       phys = mb.phys_slots;
                    const q4g_tc_bufs & tb =
                        tc_buf(l.dev, 0, (uint64_t) phys * (uint64_t) ldk, 0, (uint64_t) phys, 0, false);
                    q4g_pf_tc(s, a_grp, tb, false, 1, false, phys, 0.0f, false, nullptr, 0, a_grp.max_experts);
                    return;
                }
#endif
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            moe_x_before_mm(l, a);
#endif
            const bool pf_ok = l.mode.prompt_fast && !l.mode.verify_window && (g == 2 || g == 3) && a.T >= 2048;
#endif
            if (pf_ok) {
#if defined(Q4_GPU_HIP)
                // the column scales once for the launch, as for the dense bodies above
                if (!csx_on()) {
                    q4g_pf_gemm(s, a_grp);
                } else {
                    auto   q8_pin = pin_q8_buf(l.dev, (uint64_t) a_grp.T);
                    q4a_mm c      = a_grp;
                    q4a_mm q      = a_grp;
                    q.y           = q8_pin.ptr;
                    q.ldy         = 1;
                    q4g_csx(s, q);
                    c.csx = q.y;
                    q4g_pf_gemm(s, c);
                }
#else
                q4g_pf_gemm(s, a_grp);
#endif
            } else {
                q4g_gemm(s, a_grp);
            }
            return;
        }
        // T <= 8 column by column: the fast GEMV family (gpu/q4g_gemvf.cu) for a class the mask lets through and a
        // type it has; else G3's dp4a path for a mask class of Q4_WQ8TYPES; else the canonical GEMV (bit for bit)
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        moe_x_before_mm(l, a);
#endif
        const int P = fast_prec(l);
        bool      canonical = false;
#if defined(Q4_GPU_HIP)
        if (decmm_ && (l.mode.any_fast || (a.T > 8 && l.mode.prompt_fast)) &&
            ((a.w.type == q4::T_Q8_0 && (l.mode.fast_cls != q4fast_head || (dev_is_rdna3(l.dev) && l.mode.kernels2))) ||
             (a.w.type == q4::T_Q4_0 && dev_is_gfx1100(l.dev) && l.mode.kernels2))) {
            q4a_mm t8 = a;
            t8.T      = a.T < 8 ? a.T : 8;
            if (q4g_dec_mm_supported(t8)) {
                pf_span pf(*this, l, PF_GEMV, a.T > 8);
                for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                    q4a_mm k = a;
                    k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                    k.x      = a.x + (int64_t) t0 * a.ldx;
                    k.y      = a.y + (int64_t) t0 * a.ldy;
                    if (a.y2 != nullptr) {
                        k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                    }
                    if (a.col_scale != nullptr) {
                        k.col_scale = a.col_scale + t0;
                    }
                    q4g_dec_mm(s, k, gpu_caps(l.dev).scale_n_cu());
                }
                return;
            }
        }
        canonical = a.w.type == q4::T_Q8_0;  // the direct FP32 decoder is faster than staged integer codes on AMD
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (decmm_ && l.mode.fast && gpu_caps(l.dev).cc != 70 && a.w.type == q4::T_Q8_0 && a.T > 8 && a.T <= 32 &&
            l.mode.fast_cls != q4fast_head && a.cols == nullptr && a.tiles == nullptr) {
            q4a_mm t8 = a;
            t8.T      = 8;
            if (q4g_dec_mm_supported(t8)) {
                pf_span pf(*this, l, PF_GEMV, true);
                const int n_cu_s = gpu_caps(l.dev).scale_n_cu();
                for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                    q4a_mm k = a;
                    k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                    k.x      = a.x + (int64_t) t0 * a.ldx;
                    k.y      = a.y + (int64_t) t0 * a.ldy;
                    if (a.y2 != nullptr) {
                        k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                    }
                    if (a.col_scale != nullptr) {
                        k.col_scale = a.col_scale + t0;
                    }
                    q4g_dec_mm(s, k, n_cu_s);
                }
                return;
            }
        }
#endif
        // Dense 8-bit group-128 decode GEMV (MAYA_Q4_GPU_DENSE8, handles any T in strips of 8).
        if (a.w.type == q4::T_I8G128 && a.cols == nullptr && a.tiles == nullptr) {
            q4a_mm t8 = a;
            t8.T      = a.T < 8 ? a.T : 8;
            if (!q4g_dec_i8g128_supported(t8)) {
                pf_span pf(*this, l, PF_GEMM, a.T > 8);
                q4g_gemm(s, a);
                return;
            }
            pf_span   pf(*this, l, PF_GEMV, a.T > 8);
            const int n_cu = gpu_caps(l.dev).n_cu;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (a.T >= 16 && q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_p4_i8g128_f32x_mm(s, a)) {
                return;
            }
            static const bool p4_dec_dp4a = []() {
                const char * e = std::getenv("MAYA_Q4_P4_DEC_DP4A");
                return e == nullptr || std::atoi(e) != 0;
            }();
            if (decmm_ && p4_dec_dp4a && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) &&
                l.mode.any_fast && a.T <= 8 &&
                l.mode.fast_cls != q4fast_router && l.mode.fast_cls != q4fast_head &&
                q4g_p4_compiled() && q4g_p4_cur_dev()) {
                const size_t   smem = gpu_caps(l.dev).smem_per_block;
                const uint64_t rb   = q4_i8g128_row_bytes(a.w.n_in);
                const uint64_t rfl  = rb / sizeof(float);
                if (q4g_dec_i8g128_fused_supported(a, smem)) {
                    q4g_dec_i8g128_fused(s, a, n_cu);
                    return;
                } else if (has_q8_scratch(l.dev, rfl * (uint64_t) a.T)) {
                    auto      q8_pin = pin_q8_buf(l.dev, rfl * (uint64_t) a.T);
                    uint8_t * xq     = reinterpret_cast<uint8_t *>(q8_pin.ptr);
                    q4g_quant_i8g128(s, a.x, a.ldx, a.T, a.w.n_in, xq);
                    q4g_dec_i8g128(s, a, xq, n_cu);
                    return;
                }
            }
#endif
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
            for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                q4a_mm k = a;
                k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                k.x      = a.x + (int64_t) t0 * a.ldx;
                k.y      = a.y + (int64_t) t0 * a.ldy;
                if (a.y2 != nullptr) {
                    k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                }
                if (a.col_scale != nullptr) {
                    k.col_scale = a.col_scale + t0;
                }
                q4g_dec_i8g128_f32x(s, k, n_cu);
            }
#else
            const size_t   smem = gpu_caps(l.dev).smem_per_block;
            const uint64_t rb   = q4_i8g128_row_bytes(a.w.n_in);
            const uint64_t rfl  = rb / sizeof(float);
            for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                q4a_mm k = a;
                k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                k.x      = a.x + (int64_t) t0 * a.ldx;
                k.y      = a.y + (int64_t) t0 * a.ldy;
                if (a.y2 != nullptr) {
                    k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                }
                if (a.col_scale != nullptr) {
                    k.col_scale = a.col_scale + t0;
                }
                if (q4g_dec_i8g128_fused_supported(k, smem)) {
                    q4g_dec_i8g128_fused(s, k, n_cu);
                } else {
                    auto      q8_pin = pin_q8_buf(l.dev, rfl * (uint64_t) k.T);
                    uint8_t * xq     = reinterpret_cast<uint8_t *>(q8_pin.ptr);
                    q4g_quant_i8g128(s, k.x, k.ldx, k.T, k.w.n_in, xq);
                    q4g_dec_i8g128(s, k, xq, n_cu);
                }
            }
#endif
            return;
        }
        // Rebuilt 16-bit BF16 decode GEMV: exact FP32 with software-pipelined 16-byte global loads and 0-LDS G32=1.
        // Used for T <= 8 and q4fast_head (all GGUF models) plus verify windows up to T <= 16 and kernels2.
        if (!canonical && decmm_ &&
            (l.mode.kernels2 || a.T <= 8 || (l.mode.verify_window && a.T <= 16) || l.mode.fast_cls == q4fast_head) &&
            (l.mode.fast || l.mode.fast_cls == q4fast_gdn || (a.T > 8 && l.mode.prompt_fast)) &&
            a.w.type == q4::T_BF16) {
            q4a_mm t8 = a;
            t8.T      = a.T < 8 ? a.T : 8;
            if (q4g_dec_bf16_v2_supported(t8)) {
                pf_span pf(*this, l, PF_GEMV, a.T > 8);
                const int n_cu = gpu_caps(l.dev).n_cu;
                for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                    q4a_mm k = a;
                    k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                    k.x      = a.x + (int64_t) t0 * a.ldx;
                    k.y      = a.y + (int64_t) t0 * a.ldy;
                    if (a.y2 != nullptr) {
                        k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                    }
                    if (a.col_scale != nullptr) {
                        k.col_scale = a.col_scale + t0;
                    }
                    q4g_dec_bf16_v2(s, k, n_cu);
                    if (l.mode.kernels2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                }
                return;
            }
        }
        bool gdn_wide_q8_fast = false;
        bool sm70_q8_p1 = false;
#if defined(Q4_GPU_HIP)
        if (!canonical && decmm_ && (l.mode.fast || (a.T > 8 && l.mode.prompt_fast)) && a.w.type != q4::T_Q4_0 &&
            (l.mode.fast_cls != q4fast_head || a.w.type == q4::T_Q4_K)) {
            q4a_mm t8 = a;
            t8.T      = a.T < 8 ? a.T : 8;
            if (q4g_dec_mm_supported(t8)) {
                pf_span pf(*this, l, PF_GEMV, a.T > 8);
                for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                    q4a_mm k = a;
                    k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                    k.x      = a.x + (int64_t) t0 * a.ldx;
                    k.y      = a.y + (int64_t) t0 * a.ldy;
                    if (a.y2 != nullptr) {
                        k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                    }
                    if (a.col_scale != nullptr) {
                        k.col_scale = a.col_scale + t0;
                    }
                    q4g_dec_mm(s, k, gpu_caps(l.dev).scale_n_cu());
                }
                return;
            }
        }
#else
        sm70_q8_p1 = volta_q8_p1_eligible(l, a.w.type, a.T, a.w.n_in, a.w.n_out, a.cols, a.tiles, canonical, nullptr,
                                          /*allow_wide_t=*/true);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (!canonical && decmm_ && l.mode.fast && !l.mode.verify_window && !sm70_q8_p1 && a.w.type == q4::T_Q8_0 && a.T > 8 && a.T <= 16 && gpu_caps(l.dev).cc >= 70 &&
            a.w.n_out >= 1024 && (a.w.n_in % 32) == 0 && a.cols == nullptr && a.tiles == nullptr &&
            l.mode.fast_cls != q4fast_head &&
            has_q8_scratch(l.dev, (uint64_t) q4_q8_row_floats(a.w.n_in) * (uint64_t) a.T)) {
            pf_span       pf(*this, l, PF_GEMV, a.T > 8);
            const int64_t ldq    = q4_q8_row_floats(a.w.n_in);
            auto          q8_pin = pin_q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            float *       q8     = q8_pin.ptr;
            q4a_mm        q   = a;
            q.y               = q8;
            q.ldy             = (int32_t) ldq;
            q4g_quant_q8(s, q);
            q4a_mm k = a;
            k.x      = q8;
            k.ldx    = (int32_t) ldq;
            q4g_dec_q8_0_q8x_t16(s, k);
            return;
        }
#endif
        // Route wide GDN Q8_0 projections (qkv_gate 10240x2048, ssm_out 2048x4096) through
        // P=1 zero-LDS dp4a q4k_gemvf_direct (chunked in strips of 8): ~2.3x faster than FP32-FMA dec_q8_0
        // while keeping decode-path KLD ~0.0011 (100% top-1), PPL delta <= 0.06%, and T=1..16 batch invariance.
        gdn_wide_q8_fast = !canonical && !l.mode.fast && l.mode.fast_cls == q4fast_gdn &&
                           l.mode.any_fast && a.w.type == q4::T_Q8_0 && a.T >= 1 &&
                           a.cols == nullptr && a.tiles == nullptr && a.w.n_out >= 2048 &&
                           (a.w.n_in % 256) == 0 && a.x != nullptr && a.y != nullptr;
        const bool gdn_wide_q8 = !canonical && !gdn_wide_q8_fast && !l.mode.fast && l.mode.fast_cls == q4fast_gdn &&
                                 l.mode.any_fast && a.w.type == q4::T_Q8_0 && a.T >= 1 &&
                                 a.cols == nullptr && a.tiles == nullptr && a.w.n_out > 0 && a.w.n_in > 0 &&
                                 (a.w.n_in % 32) == 0 && (a.w.n_in / 32) >= 32 && a.x != nullptr && a.y != nullptr;
        if (!canonical && decmm_ && !gdn_wide_q8_fast && !sm70_q8_p1) {
            q4a_mm t8 = a;
            t8.T      = a.T < 8 ? a.T : 8;
            if ((l.mode.fast && (l.mode.fast_cls != q4fast_head || a.w.type == q4::T_Q4_K) &&
                 q4g_dec_mm_supported(t8)) ||
                gdn_wide_q8) {
                const int n_cu_s = gpu_caps(l.dev).scale_n_cu();
                for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                    q4a_mm k = a;
                    k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                    k.x      = a.x + (int64_t) t0 * a.ldx;
                    k.y      = a.y + (int64_t) t0 * a.ldy;
                    if (a.y2 != nullptr) {
                        k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                    }
                    if (a.col_scale != nullptr) {
                        k.col_scale = a.col_scale + t0;
                    }
                    q4g_dec_mm(s, k, n_cu_s);
                }
                return;
            }
        }
#endif
        const int  P_eff = (gdn_wide_q8_fast || sm70_q8_p1) ? 1 : P;
        const bool gfast_scratch_ok =
            !q4f_quantised(a.w.type) ||
            ((a.w.n_in % 32) == 0 && has_q8_scratch(l.dev, (uint64_t) q4_xq_row_floats(a.w.n_in, P_eff) * (uint64_t) a.T));
        const bool gfast = !canonical && (l.mode.fast || gdn_wide_q8_fast) && a.cols == nullptr && a.w.n_in % 32 == 0 &&
                           q4g_gemv_fast_supported(a.w.type) && gfast_scratch_ok;
        const bool fast = !canonical && !gfast && l.mode.fast && a.cols == nullptr && a.w.n_in % 32 == 0 &&
                          q4g_gemv_q8_supported(a.w.type) &&
                          has_q8_scratch(l.dev, (uint64_t) q4_q8_row_floats(a.w.n_in) * (uint64_t) a.T);
        const bool xfast = !canonical && gdnx_ && l.mode.any_fast && !gfast && !fast && l.mode.fast_cls == q4fast_gdn &&
                           a.cols == nullptr && a.w.n_in % 32 == 0 && q4g_gemv_exact_supported(a.w.type);
        pf_span    pf(*this, l, PF_GEMV, a.T > 8);
        q4a_mm     c     = a;
        ScratchPin q8_pin;
        if (gfast && q4f_quantised(a.w.type)) {  // the activation codes once for every column (q4k_quantf)
            const int64_t ldq = q4_xq_row_floats(a.w.n_in, P_eff);
            q8_pin            = pin_q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            float *       qx  = q8_pin.ptr;
            q4a_mm        q   = a;
            q.y               = qx;
            q.ldy             = (int32_t) ldq;
            q4g_quant_fast(s, q, P_eff);
            c.x   = qx;
            c.ldx = (int32_t) ldq;
        } else if (fast) {
            const int64_t ldq = q4_q8_row_floats(a.w.n_in);
            q8_pin            = pin_q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            float *       q8  = q8_pin.ptr;
            q4a_mm        q   = a;
            q.y               = q8;
            q.ldy             = (int32_t) ldq;
            q4g_quant_q8(s, q);
            c.x   = q8;
            c.ldx = (int32_t) ldq;
        }
        for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
            q4a_mm k = c;
            k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
            if (a.cols != nullptr) {
                k.cols = a.cols + t0;
            } else {
                k.x = c.x + (int64_t) t0 * c.ldx;
                k.y = a.y + (int64_t) t0 * a.ldy;
                if (a.y2 != nullptr) {
                    k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                }
                if (a.col_scale != nullptr) {
                    k.col_scale = a.col_scale + t0;
                }
            }
            if (gfast) {
                q4g_gemv_fast(s, k, P_eff, 0, 0, gpu_caps(l.dev).scale_n_cu());
            } else if (xfast) {
                q4g_gemv_exact(s, k, 0, 0, k.T <= 8 && smem_tiled_decode(l.dev), gpu_caps(l.dev).scale_n_cu());
            } else if (fast) {
                q4g_gemv_q8(s, k);
            } else {
                q4g_gemv(s, k);
            }
        }
    }
    void mm_multi(const q4_launch & l, const q4a_mm * a, int n) override {
        if (a == nullptr || n <= 0) {
            return;
        }
        // Full-batch preflight validation before any dispatch or side effects (independent of tc_m_ok / T / GPU caps).
        for (int i = 0; i < n; ++i) {
            if (a[i].T <= 0 || a[i].w.n_out == 0) {
                continue;
            }
            if (a[i].w.n_out < 0) {
                throw q4::error("gemm_multi: n_out must be non-negative (type " + std::to_string(a[i].w.type) +
                                ", n_in " + std::to_string(a[i].w.n_in) + ", n_out " + std::to_string(a[i].w.n_out) +
                                ", T " + std::to_string(a[i].T) + ")");
            }
            if (a[i].w.type != q4::T_FITQ && a[i].epi >= q4_epi_none && a[i].epi <= q4_epi_scale_silu_lo) {
                q4a_check_gemm(a[i], a[i].tiles != nullptr ? "gemm" : "gemm_multi");
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            auto & mx = tls().moe_x;
            if (mx.valid && mx.dev == l.dev) {
                const size_t sb         = moe_x_src_bytes(mx.fb);
                const size_t db         = moe_x_dst_bytes(mx.fb);
                bool         need_flush = false;
                bool         full_cover = false;
                for (int i = 0; i < n; ++i) {
                    if (a[i].T <= 0 || a[i].w.n_out <= 0) {
                        continue;
                    }
                    if (a[i].cols != nullptr) {
                        const auto & mb = tls().moe_bucket;
                        if (!(mb.valid && mb.dev == l.dev && mb.bucket == a[i].cols && mb.tiles == a[i].tiles)) {
                            need_flush = true;
                            break;
                        }
                    }
                    const size_t in_b  = mm_in_bytes(l.dev, a[i]);
                    const size_t cs_b  = (a[i].epi == q4_epi_col && a[i].col_scale != nullptr)
                                             ? (size_t) a[i].T * sizeof(float)
                                             : 0u;
                    const size_t out_b = mm_out_bytes(l.dev, a[i]);
                    const size_t o2_b  = mm_out2_bytes(l.dev, a[i]);
                    const bool   rd    = ptr_overlaps(a[i].x, in_b, mx.fb.y, db) ||
                                         ptr_overlaps(a[i].col_scale, cs_b, mx.fb.y, db);
                    const bool   ws    = ptr_overlaps(a[i].y, out_b, mx.fb.a, sb) ||
                                         ptr_overlaps(a[i].y2, o2_b, mx.fb.a, sb);
                    const bool   wd    = ptr_overlaps(a[i].y, out_b, mx.fb.y, db) ||
                                         ptr_overlaps(a[i].y2, o2_b, mx.fb.y, db);
                    const bool   fc    = mm_out_is_full_contiguous(a[i]) && ptr_covers(a[i].y, out_b, mx.fb.y, db);
                    if (rd || ws || (wd && !fc)) {
                        need_flush = true;
                        break;
                    }
                    if (fc) {
                        full_cover = true;
                    }
                }
                if (need_flush) {
                    flush_deferred_moe_x(l);
                } else if (full_cover) {
                    mx.valid = false;
                    mx.reset_ready();
                }
            }
        }
#endif
        const q4g_stream_t s_cur = st(l);
        for (int i = 0; i < n; ++i) {
            q4g_dense8_note(a[i].w);
            if (a[i].w.type == q4::T_FITQ && !(a[i].T <= 0 || a[i].w.n_out == 0)) {
                // G1.1: Validate every FITQ operand (including tracked HC backing) BEFORE any HIP/CUDA pair fast dispatch.
                validate_fitq_mm_operand(a[i], "q4g_backend::mm_multi");
            }
        }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (multi_ && a != nullptr && n == 4 && a[0].T <= 8 &&
            a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ &&
            (a[2].w.type == q4::T_BF16 || a[2].w.type == q4::T_I8G128) &&
            (a[3].w.type == q4::T_BF16 || a[3].w.type == q4::T_I8G128)) {
            mm_multi(l, a, 2);
            mm_multi(l, a + 2, 2);
            return;
        }
        if (multi_ && a != nullptr && n == 2 && a[0].T <= 8 && a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ &&
            fitq_fast_ && (l.mode.fast || ((l.mode.fast_cls & q4fast_gdn) != 0 && l.mode.any_fast))) {
            const q4_gpu_caps & gc = gpu_caps(l.dev);
            if (gc.sched_units() >= 32 && q4g_fitq_amd_mm_pair_fast(s_cur, a[0], a[1], &gc)) {
                return;
            }
        }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (multi_ && a != nullptr && n == 4 && a[0].T > 8 &&
            a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ &&
            a[2].w.type == q4::T_I8G128 && a[3].w.type == q4::T_I8G128) {
            mm_multi(l, a, 2);
            mm_multi(l, a + 2, 2);
            return;
        }
        if (multi_ && a != nullptr && n == 2 && a[0].T > 16 &&
            a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ && fitq_fast_ && l.mode.prompt_fast) {
            flush_deferred_moe_comb(l);
            note_x_write(l.dev);
            ensure_hc_xn_materialized(l);
            const q4_gpu_caps   gc     = gpu_caps(l.dev);
            const uint64_t      min_f  = q4_fitq_mm_min_floats(a[0].T, a[0].w.n_in, a[0].w.n_out, a[0].w.fitq_rot_out,
                                                               false, true, &gc);
            auto                fq_pin = pin_fitq_buf(l.dev, min_f);
            pf_span             pf(*this, l, PF_GEMM, true);
            fitq_sk_guard       fguard(*this, l.dev);
            const bool          ok    = q4g_fitq_mm_pair_imma_fast(s_cur, a[0], a[1], fq_pin.ptr, fq_pin.cap, &gc);
            fguard.commit();
            if (ok) {
                return;
            }
        }
        if (multi_ && a != nullptr && n == 4 && a[0].T <= 8 &&
            a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ &&
            (a[2].w.type == q4::T_BF16 || a[2].w.type == q4::T_I8G128) &&
            (a[3].w.type == q4::T_BF16 || a[3].w.type == q4::T_I8G128) &&
            fitq_fast_ && (l.mode.fast || ((l.mode.fast_cls & q4fast_gdn) != 0 && l.mode.any_fast))) {
            bool has_fq = false;
            {
                auto fq_pin = pin_fitq_try_buf(l.dev);
                if (fq_pin.ptr != nullptr) {
                    has_fq = true;
                    const q4_gpu_caps gc = gpu_caps(l.dev);
                    fitq_sk_guard fguard(*this, l.dev);
                    const bool ok = q4g_fitq_cu_mm_pair_bf16_fast(s_cur, a[0], a[1], a[2], a[3], fq_pin.ptr, fq_pin.cap, &gc);
                    fguard.commit();
                    if (ok) {
                        return;
                    }
                }
            }
            if (has_fq) {
                mm_multi(l, a, 2);
                mm_multi(l, a + 2, 2);
                return;
            }
        }
        if (multi_ && a != nullptr && n == 2 && a[0].T <= 8 && a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ &&
            fitq_fast_ && (l.mode.fast || ((l.mode.fast_cls & q4fast_gdn) != 0 && l.mode.any_fast))) {
            auto fq_pin = pin_fitq_try_buf(l.dev);
            if (fq_pin.ptr != nullptr) {
                const q4_gpu_caps gc = gpu_caps(l.dev);
                fitq_sk_guard fguard(*this, l.dev);
                const bool ok = q4g_fitq_cu_mm_pair_fast(s_cur, a[0], a[1], fq_pin.ptr, fq_pin.cap, &gc);
                fguard.commit();
                if (ok) {
                    return;
                }
            }
        }
#endif
        // Dense 8-bit group-128 prompt multi-GEMM on cc >= 8.0: quantise x once per chunk into pre-reserved q8_buf.
        // Excludes precision-critical classes (router, head, unclassified) that require FP22 in q4g_gemm_tc.
        if (a != nullptr && n >= 2 && a[0].T > 8 && a[0].w.type == q4::T_I8G128 &&
            gemm_env() != 4 && gemm_env() != 1 && gemm_env() != 2 &&
            l.mode.fast_cls != q4fast_router && l.mode.fast_cls != q4fast_head && l.mode.fast_cls != 0 &&
            (l.mode.prompt_fast || l.mode.any_fast)) {
            const q4_gpu_caps & gc = gpu_caps(l.dev);
            bool                ok = true;
            for (int i = 0; i < n; ++i) {
                if (a[i].T != a[0].T || a[i].x != a[0].x || a[i].ldx != a[0].ldx ||
                    a[i].w.n_in != a[0].w.n_in || !q4g_i8g128_imma_mm_supported(s_cur, a[i], &gc)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                const uint64_t rb    = q4_i8g128_row_bytes(a[0].w.n_in);
                const uint64_t rfl   = rb / sizeof(float);
                int32_t        max_t = 0;
                // A09: Read-only pin here so hit_hc_i8 observes the true pre-call q8_write_ver;
                // any cache miss immediately calls note_q8_write(l.dev) before quantising!
                auto           q8_pin = pin_q8_buf_for_chunks_for_read(l.dev, rfl, a[0].T, max_t);
                if (max_t > 0) {
                    pf_span   pf(*this, l, PF_GEMM, true);
                    uint8_t * xq = reinterpret_cast<uint8_t *>(q8_pin.ptr);
                    for (int32_t t0 = 0; t0 < a[0].T; t0 += max_t) {
                        const int32_t ts = a[0].T - t0 < max_t ? a[0].T - t0 : max_t;
#if (defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)) || (defined(Q4_GPU_EMU) && (Q4_EMU_WARP == 32))
                        constexpr uint8_t kAllowedProd =
                            (uint8_t) ((1u << Q4G_Q8_PROD_MM_I8) | (1u << Q4G_Q8_PROD_HC_NORM));
                        // A09: Require BOTH packed layout (ldx == K) AND exact ldx match in the cache key!
                        const bool hit_hc_i8 =
                            (t0 == 0 && ts == a[0].T && a[0].ldx == a[0].w.n_in &&
                             q4g_deferred_q8_hit(tls().hc_i8.x, tls().hc_i8.xq, tls().hc_i8.T, tls().hc_i8.n_in,
                                                 tls().hc_i8.ldx, tls().hc_i8.dev, tls().hc_i8.queue,
                                                 tls().hc_i8.q8_gen, tls().hc_i8.x_ver, tls().hc_i8.q8_ver,
                                                 tls().hc_i8.producer, a[0].x, xq, a[0].T, a[0].w.n_in, a[0].ldx,
                                                 l.dev, l.queue, q8_pin.gen, x_write_ver(l.dev), q8_write_ver(l.dev),
                                                 kAllowedProd));
                        tls().hc_i8 = {};
                        if (hit_hc_i8) {
                            hc_i8_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
                        } else {
                            hc_i8_cache_misses_.fetch_add(1u, std::memory_order_relaxed);
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                            if (tls().hc_xn.xn == a[0].x && tls().hc_xn.dev == l.dev) {
                                ensure_hc_xn_materialized(l);
                            }
#    endif
                            note_q8_write(l.dev);
                            q4g_quant_i8g128(s_cur, a[0].x + (int64_t) t0 * a[0].ldx, a[0].ldx, ts, a[0].w.n_in, xq);
                        }
                        note_x_write(l.dev);
#else
                        {
                            note_q8_write(l.dev);
                            note_x_write(l.dev);
                            q4g_quant_i8g128(s_cur, a[0].x + (int64_t) t0 * a[0].ldx, a[0].ldx, ts, a[0].w.n_in, xq);
                        }
#endif
                        if (n == 2) {
                            q4a_mm k0 = a[0], k1 = a[1];
                            k0.T = ts; k0.x = a[0].x + (int64_t) t0 * a[0].ldx; k0.y = a[0].y + (int64_t) t0 * a[0].ldy;
                            k1.T = ts; k1.x = a[1].x + (int64_t) t0 * a[1].ldx; k1.y = a[1].y + (int64_t) t0 * a[1].ldy;
                            if (a[0].y2 != nullptr) { k0.y2 = a[0].y2 + (int64_t) t0 * a[0].ldy2; }
                            if (a[1].y2 != nullptr) { k1.y2 = a[1].y2 + (int64_t) t0 * a[1].ldy2; }
                            if (a[0].col_scale != nullptr) { k0.col_scale = a[0].col_scale + t0; }
                            if (a[1].col_scale != nullptr) { k1.col_scale = a[1].col_scale + t0; }
                            if (q4g_i8g128_imma_mm_pair(s_cur, k0, k1, xq, &gc, l.mode.prompt_fast)) {
                                if (l.mode.kernels2) {
                                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                                }
                                continue;
                            }
                        }
                        for (int i = 0; i < n; ++i) {
                            q4a_mm k = a[i];
                            k.T      = ts;
                            k.x      = a[i].x + (int64_t) t0 * a[i].ldx;
                            k.y      = a[i].y + (int64_t) t0 * a[i].ldy;
                            if (a[i].y2 != nullptr) {
                                k.y2 = a[i].y2 + (int64_t) t0 * a[i].ldy2;
                            }
                            if (a[i].col_scale != nullptr) {
                                k.col_scale = a[i].col_scale + t0;
                            }
                            q4g_i8g128_imma_mm(s_cur, k, xq, &gc, l.mode.prompt_fast);
                            if (l.mode.kernels2) {
                                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                    return;
                }
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        ensure_hc_xn_materialized(l);
#endif
        note_x_write(l.dev);
#if defined(Q4_GPU_HIP)
        const bool tc_m_ok = a != nullptr && n >= 2 && a[0].T >= 32 && !l.mode.verify_window && gemmtc_ &&
                             gemm_env() == 0 && l.mode.prompt_fast && (l.mode.fast || l.mode.prompt_fast) &&
                             dev_gemm_tc(l.dev);
#else
        const bool tc_m_ok = a != nullptr && n >= 2 && a[0].T >= tc_min_t(l.dev) && !l.mode.verify_window && gemmtc_ &&
                             gemm_env() == 0 && l.mode.prompt_fast && l.mode.any_fast && dev_gemm_tc(l.dev);
#endif
        if (tc_m_ok) {
            bool    ok      = true;
            int64_t max_out = 0;
            for (int i = 0; i < n; ++i) {
                if (a[i].cols != nullptr || a[i].tiles != nullptr || a[i].T != a[0].T || a[i].x != a[0].x ||
                    a[i].ldx != a[0].ldx || a[i].w.n_in != a[0].w.n_in ||
                    (!q4g_gemm_supported(a[i].w.type) && a[i].w.type != q4::T_I8G128)) {
                    ok = false;
                    break;
                }
                if (a[i].w.n_out > max_out) {
                    max_out = a[i].w.n_out;
                }
            }
            if (ok && max_out > 0) {
                const q4g_stream_t s = s_cur;
                pf_span            pf(*this, l, PF_GEMM, true);
                const int64_t       ldk = q4k_tc_ldk(a[0].w.n_in);
                const q4_gpu_caps gc_tc = gpu_caps(l.dev);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if (l.mode.kernels2 && n == 2 && l.mode.fast_cls == q4fast_hc &&
                    q4g_hc_down_v70_bf16_supported(a[0], a[1])) {
                    const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (uint64_t) a[0].T * (uint64_t) ldk, 0,
                                                    (uint64_t) a[0].T, 0, false);
                    q4g_hc_down_v70_bf16(s, a[0], a[1], tb, &gc_tc);
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    return;
                }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (l.mode.kernels2 && n == 2 && l.mode.fast_cls == q4fast_hc &&
                    q4g_hc_down_hip_bf16_supported(a[0], a[1], &gc_tc)) {
                    const q4g_tc_bufs & tb      = tc_buf(l.dev, 0, (uint64_t) a[0].T * (uint64_t) ldk, 0, 0, 0, false);
                    const bool          x_ready = tls().hc_bf16.x == a[0].x && tls().hc_bf16.T == a[0].T &&
                                         tls().hc_bf16.ldk == (int32_t) ldk && tls().hc_bf16.dev == l.dev &&
                                         tls().hc_bf16.x16 == tb.x16;
                    if (!dev_is_rdna3(l.dev)) {
                        tls().hc_bf16.x = nullptr;
                    } else if (!x_ready) {
                        ensure_hc_xn_materialized(l);
                    }
                    q4g_hc_down_hip_bf16(s, a[0], a[1], tb, x_ready);
                    if (dev_is_rdna3(l.dev) && !x_ready && ldk >= a[0].w.n_in) {
                        tls().hc_bf16 = {const_cast<float *>(a[0].x), tb.x16, a[0].T, (int32_t) ldk, a[0].w.n_in,
                                         l.dev, false};
                    }
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                ensure_hc_xn_materialized(l);
#endif
#if defined(Q4_GPU_HIP)
                const bool use_fp22 = (l.mode.fast_cls == q4fast_router || l.mode.fast_cls == q4fast_head || l.mode.fast_cls == 0);
#    if !defined(Q4_GPU_EMU)
                if (dev_is_gfx1151(l.dev) && l.mode.kernels2 && !use_fp22) {
                    bool any_i8  = false;
                    bool any_non = false;
                    for (int i = 0; i < n; ++i) {
                        if (a[i].w.n_out <= 0) {
                            continue;
                        }
                        if (a[i].w.type == q4::T_I8G128 && q4g_tc_hip_bf16_direct_ok(a[i].w)) {
                            any_i8 = true;
                        } else {
                            any_non = true;
                        }
                    }
                    if (any_i8) {
                        const q4g_tc_bufs & tb =
                            tc_buf(l.dev, 0, (uint64_t) a[0].T * (uint64_t) ldk, 0, 0, 0, false);
                        uint8_t * xq = reinterpret_cast<uint8_t *>(tb.x16);
                        note_q8_write(l.dev);
                        q4g_quant_i8g128(s, a[0].x, a[0].ldx, a[0].T, a[0].w.n_in, xq);
                        for (int i = 0; i < n; ++i) {
                            if (a[i].w.n_out > 0 && a[i].w.type == q4::T_I8G128 && q4g_tc_hip_bf16_direct_ok(a[i].w)) {
                                q4g_gemm_tc_hip_i8g128(s, a[i], xq, &gc_tc);
                                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                        if (!any_non) {
                            return;
                        }
                        // Run remaining non-I8G128 projections on BF16/FP22 path
                        bool all_hip_bf16_rem = true;
                        for (int i = 0; i < n && all_hip_bf16_rem; ++i) {
                            if (a[i].w.n_out > 0 && a[i].w.type != q4::T_I8G128 && !q4g_tc_hip_bf16_direct_ok(a[i].w)) {
                                all_hip_bf16_rem = false;
                            }
                        }
                        const q4g_tc_bufs & tb_rem = all_hip_bf16_rem
                            ? tc_buf(l.dev, 0, (uint64_t) a[0].T * (uint64_t) ldk, 0, 0, 0, false)
                            : tc_buf(l.dev, (uint64_t) max_out * (uint64_t) ldk, (uint64_t) a[0].T * (uint64_t) ldk,
                                     (uint64_t) max_out, (uint64_t) a[0].T, 0);
                        int x_fmt = 0;  // 0=none, 1=f16, 2=hip_bf16
                        for (int i = 0; i < n; ++i) {
                            if (a[i].w.n_out <= 0 || (a[i].w.type == q4::T_I8G128 && q4g_tc_hip_bf16_direct_ok(a[i].w))) {
                                continue;
                            }
                            const bool is_hip_bf16 =
                                (all_hip_bf16_rem || a[i].w.type == q4::T_BF16) && q4g_tc_hip_bf16_direct_ok(a[i].w) &&
                                q4g_gemm_tc_supported();
                            const int want_fmt = is_hip_bf16 ? 2 : 1;
                            q4g_gemm_tc(s, a[i], tb_rem, x_fmt == want_fmt, false, &gc_tc, all_hip_bf16_rem);
                            if (all_hip_bf16_rem) {
                                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                            }
                            x_fmt = want_fmt;
                        }
                        return;
                    }
                }
#    endif
                bool       all_hip_bf16 = l.mode.kernels2 && !use_fp22;
                bool       need_w16_bf16 = false;
                for (int i = 0; i < n && all_hip_bf16; ++i) {
                    if (a[i].w.n_out > 0 && !q4g_tc_hip_bf16_direct_ok(a[i].w)) {
                        all_hip_bf16 = false;
                    } else if (a[i].w.n_out > 0 && a[i].T > 512 && a[i].w.type != q4::T_BF16 &&
                               a[i].w.type != q4::T_I8G128) {
                        need_w16_bf16 = true;
                    }
                }
                const q4g_tc_bufs & tb = all_hip_bf16
                    ? tc_buf(l.dev, need_w16_bf16 ? ((uint64_t) max_out * (uint64_t) ldk) : 0ull,
                             (uint64_t) a[0].T * (uint64_t) ldk, 0, 0, 0, false)
                    : tc_buf(l.dev, (uint64_t) max_out * (uint64_t) ldk, (uint64_t) a[0].T * (uint64_t) ldk,
                             (uint64_t) max_out, (uint64_t) a[0].T, 0);
                const bool pass_k2 = use_fp22 ? l.mode.kernels2 : all_hip_bf16;
                int        x_fmt   = 0;  // 0=none, 1=f16, 2=fp22, 3=hip_bf16
                for (int i = 0; i < n; ++i) {
                    if (a[i].w.n_out <= 0) {
                        continue;
                    }
                    if (a[i].w.n_out == 1 && (a[i].w.type == q4::T_F32 || a[i].w.type == q4::T_BF16) &&
                        (a[i].w.n_in & 3) == 0 && a[i].epi == q4_epi_none) {
                        if (a[i].w.type == q4::T_F32) {
                            q4g_f32_row1_pf(s, a[i]);
                        } else {
                            q4g_bf16_row1_pf(s, a[i]);
                        }
                        continue;
                    }
                    const bool is_hip_bf16 =
                        !use_fp22 && (pass_k2 || a[i].w.type == q4::T_BF16) && q4g_tc_hip_bf16_direct_ok(a[i].w) &&
                        q4g_gemm_tc_supported();
                    const int want_fmt = is_hip_bf16 ? 3 : (use_fp22 ? 2 : 1);
                    q4g_gemm_tc(s, a[i], tb, x_fmt == want_fmt, use_fp22, &gc_tc, pass_k2);
                    if (pass_k2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                    x_fmt = want_fmt;
                }
#else
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
                if (sm120a_native_allowed(l, a[0].T, false, true) && (a[0].w.n_in % 64) == 0) {
                    bool all_nvfp4 = true;
                    for (int i = 0; i < n; ++i) {
                        if (a[i].w.n_out == 0) {
                            continue;
                        }
                        if (a[i].w.type != q4::T_NVFP4 || a[i].w.data == nullptr ||
                            (a[i].epi != q4_epi_none && a[i].epi != q4_epi_scale && a[i].epi != q4_epi_col &&
                             a[i].epi != q4_epi_scale_silu_lo)) {
                            all_nvfp4 = false;
                            break;
                        }
                    }
                    if (all_nvfp4) {
                        const uint64_t      need_b  = q4g_sm120a::nvfp4_act_bytes(a[0].T, a[0].w.n_in, true);
                        const q4g_tc_bufs & tb      = tc_buf(l.dev, 0, (need_b + 1ull) / 2ull, 0, 0, 0, false);
                        uint8_t * const     scratch = reinterpret_cast<uint8_t *>(tb.x16);
                        q4g_sm120a::launch_quant_f32_to_nvfp4(a[0].x, a[0].ldx, a[0].T, a[0].w.n_in, scratch, true, s);
                        Q4G_CHECK(Q4G(GetLastError)());
                        for (int i = 0; i < n; ++i) {
                            if (a[i].w.n_out > 0) {
                                q4g_sm120a::launch_dense_nvfp4_mxf4nvf4(a[i], scratch, a[0].T, true, s);
                                Q4G_CHECK(Q4G(GetLastError)());
                            }
                        }
                        return;
                    }
                }
#endif
                const q4g_tc_bufs & tb = tc_buf(l.dev, (uint64_t) max_out * (uint64_t) ldk,
                                                (uint64_t) a[0].T * (uint64_t) ldk, (uint64_t) max_out,
                                                (uint64_t) a[0].T, 0);
                int                 x_fmt = 0;  // 0=none, 1=f16, 2=fp22
                for (int i = 0; i < n; ++i) {
                    if (a[i].w.n_out == 0) {
                        continue;
                    }
                    const bool use_fp22 = is_fp22_cls(l);
                    const int  want_fmt = use_fp22 ? 2 : 1;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
                    const bool is_nvfp4 = (a[i].w.type == q4::T_NVFP4 && (a[i].w.n_in % 64) == 0 &&
                                           sm120a_native_allowed(l, a[i].T, false, true));
#else
                    const bool is_nvfp4 = false;
#endif
                    q4g_gemm_tc(s, a[i], tb, (!is_nvfp4) && (x_fmt == want_fmt), use_fp22, &gc_tc, l.mode.kernels2);
                    if (l.mode.kernels2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                    x_fmt = is_nvfp4 ? 0 : want_fmt;
                }
#endif
                return;
            }
        }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        ensure_hc_xn_materialized(l);
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            static const bool p4_dec_dp4a = []() {
                const char * e = std::getenv("MAYA_Q4_P4_DEC_DP4A");
                return e == nullptr || std::atoi(e) != 0;
            }();
            if (decmm_ && p4_dec_dp4a && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) &&
                l.mode.any_fast &&
                l.mode.fast_cls != q4fast_router && l.mode.fast_cls != q4fast_head &&
                q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_dec_i8g128_multi_supported(a, n)) {
                const auto & caps = gpu_caps(l.dev);
                if (q4g_dec_i8g128_fused_supported(a[0], caps.smem_per_block)) {
                    q4g_dec_i8g128_multi_fused(s_cur, a, n, caps.n_cu);
                } else {
                    const uint64_t rb     = q4_i8g128_row_bytes(a[0].w.n_in);
                    const uint64_t rfl    = rb / sizeof(float);
                    auto           q8_pin = pin_q8_buf(l.dev, rfl * (uint64_t) a[0].T);
                    uint8_t *      xq     = reinterpret_cast<uint8_t *>(q8_pin.ptr);
                    q4g_quant_i8g128(s_cur, a[0].x, a[0].ldx, a[0].T, a[0].w.n_in, xq);
                    q4g_dec_i8g128_multi(s_cur, a, n, xq, caps.n_cu);
                }
                return;
            }
        }
#endif
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if (l.mode.kernels2 && decmm_ && multi_ && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) &&
            l.mode.fast_cls != q4fast_head && q4g_dec_mixed_v2_multi_supported(a, n)) {
            bool any_i8 = false;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            bool all_i8 = true;
#endif
            for (int i = 0; i < n; ++i) {
                if (a[i].w.type == q4::T_I8G128) {
                    any_i8 = true;
                }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                else {
                    all_i8 = false;
                }
#endif
            }
            if (any_i8) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (all_i8 && gpu_caps(l.dev).sched_units() >= 32) {
                    q4g_dec_i8g128_f32x_multi(s_cur, a, n, gpu_caps(l.dev).n_cu);
                } else
#endif
                {
                    float *    sk_part   = nullptr;
                    uint32_t * sk_done   = nullptr;
                    int32_t    sk_cap_rt = 0;
                    ScratchPin fq_pin;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                    fq_pin = pin_fitq_try_buf(l.dev);
                    if (fq_pin.ptr != nullptr && fq_pin.cap > 0) {
                        const q4_gpu_caps gc_sk = gpu_caps(l.dev);
                        const auto skv = q4_fitq_carve_splitk(fq_pin.ptr, fq_pin.cap, &gc_sk);
                        if (skv.done_cnt != nullptr && fq_pin.cap > skv.reserved_floats) {
                            const uint64_t avail = fq_pin.cap - skv.reserved_floats;
                            const int32_t  cap_p = (int32_t) (avail / (8ull * 16ull * 4ull));
                            sk_part              = fq_pin.ptr + skv.reserved_floats;
                            sk_done              = skv.done_cnt;
                            sk_cap_rt            = std::min<int32_t>(skv.cap_slabs, cap_p);
                        }
                    }
#endif
                    if (sk_done != nullptr) {
                        fitq_sk_guard fguard(*this, l.dev);
                        q4g_dec_mixed_v2_multi(s_cur, a, n, gpu_caps(l.dev).n_cu, sk_part, sk_done, sk_cap_rt);
                        fguard.commit();
                    } else {
                        q4g_dec_mixed_v2_multi(s_cur, a, n, gpu_caps(l.dev).n_cu, sk_part, sk_done, sk_cap_rt);
                    }
                }
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
#else
        if (q4g_dec_i8g128_multi_supported(a, n)) {
            const auto & caps = gpu_caps(l.dev);
            if (q4g_dec_i8g128_fused_supported(a[0], caps.smem_per_block)) {
                q4g_dec_i8g128_multi_fused(s_cur, a, n, caps.n_cu);
            } else {
                const uint64_t rb     = q4_i8g128_row_bytes(a[0].w.n_in);
                const uint64_t rfl    = rb / sizeof(float);
                auto           q8_pin = pin_q8_buf(l.dev, rfl * (uint64_t) a[0].T);
                uint8_t *      xq     = reinterpret_cast<uint8_t *>(q8_pin.ptr);
                q4g_quant_i8g128(s_cur, a[0].x, a[0].ldx, a[0].T, a[0].w.n_in, xq);
                q4g_dec_i8g128_multi(s_cur, a, n, xq, caps.n_cu);
            }
            return;
        }
#endif
        auto make_multi_strip = [](const q4a_mm * src, int cnt, int32_t t0, int32_t tc, q4a_mm (&dst)[4]) {
            for (int i = 0; i < cnt; ++i) {
                dst[i]   = src[i];
                dst[i].T = tc;
                dst[i].x = src[i].x + (int64_t) t0 * src[i].ldx;
                dst[i].y = src[i].y + (int64_t) t0 * src[i].ldy;
                if (src[i].y2 != nullptr) {
                    dst[i].y2 = src[i].y2 + (int64_t) t0 * src[i].ldy2;
                }
                if (src[i].col_scale != nullptr) {
                    dst[i].col_scale = src[i].col_scale + t0;
                }
            }
        };
        auto multi_same_t_probe = [](const q4a_mm * src, int cnt, q4a_mm (&probe)[4]) -> bool {
            if (src == nullptr || cnt < 2 || cnt > 4 || src[0].T < 1) {
                return false;
            }
            const int32_t t0_lim = src[0].T < 8 ? src[0].T : 8;
            for (int i = 0; i < cnt; ++i) {
                if (src[i].T != src[0].T) {
                    return false;
                }
                probe[i]   = src[i];
                probe[i].T = t0_lim;
            }
            return true;
        };
#if defined(Q4_GPU_HIP)
        const bool allow_multi_t32 =
            (a != nullptr && n >= 2 && n <= 4 && a[0].T >= 1 &&
             (a[0].T <= 8 || (a[0].T <= 32 && (l.mode.verify_window || (a[0].T < 32 && gemm_env() == 0)))));
#else
        const bool allow_multi_t32 =
            (a != nullptr && n >= 2 && n <= 4 && a[0].T >= 1 &&
             (a[0].T <= 8 || (l.mode.verify_window && a[0].T <= 32)));
#endif
        q4a_mm     t8_probe[4] = {};
        const bool has_t8_probe = allow_multi_t32 && multi_same_t_probe(a, n, t8_probe);
        if (decmm_ && multi_ && has_t8_probe && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) &&
            l.mode.fast_cls != q4fast_head && q4g_dec_bf16_v2_multi_supported(t8_probe, n)) {
            const int n_cu = gpu_caps(l.dev).n_cu;
            for (int32_t t0 = 0; t0 < a[0].T; t0 += 8) {
                q4a_mm        k[4] = {};
                const int32_t tc   = a[0].T - t0 < 8 ? a[0].T - t0 : 8;
                make_multi_strip(a, n, t0, tc, k);
                q4g_dec_bf16_v2_multi(s_cur, k, n, n_cu);
                if (l.mode.kernels2) {
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                }
            }
            return;
        }
        const bool skip_v70_q8_dec_multi =
            (a != nullptr && n >= 2 &&
             volta_q8_p1_eligible(l, a[0].w.type, a[0].T, a[0].w.n_in, a[0].w.n_out,
                                  a[0].cols, a[0].tiles, /*canonical=*/false,
                                  /*need_floats_out=*/nullptr, /*allow_wide_t=*/true));
        (void) skip_v70_q8_dec_multi;
#if defined(Q4_GPU_HIP)
        if (decmm_ && multi_ && has_t8_probe &&
            (l.mode.fast || (a[0].w.type == q4::T_Q8_0 && l.mode.any_fast)) &&
            l.mode.fast_cls != q4fast_head && q4g_dec_mm_multi_supported(t8_probe, n)) {
            const int n_cu_s = gpu_caps(l.dev).scale_n_cu();
            for (int32_t t0 = 0; t0 < a[0].T; t0 += 8) {
                q4a_mm        k[4] = {};
                const int32_t tc   = a[0].T - t0 < 8 ? a[0].T - t0 : 8;
                make_multi_strip(a, n, t0, tc, k);
                q4g_dec_mm_multi(s_cur, k, n, n_cu_s);
            }
            return;
        }
#if !defined(Q4_GPU_EMU)
        if (multi_ && allow_multi_t32 && n >= 3 && n <= 4 &&
            (l.mode.fast || l.mode.any_fast) && l.mode.fast_cls != q4fast_head) {
            bool mixed = false;
            for (int i = 1; i < n; ++i) {
                if (a[i].w.type != a[0].w.type) {
                    mixed = true;
                    break;
                }
            }
            if (mixed) {
                bool done[4] = {false, false, false, false};
                for (int i = 0; i < n; ++i) {
                    if (done[i]) continue;
                    q4a_mm grp[4];
                    int    gn = 0;
                    for (int j = i; j < n; ++j) {
                        if (!done[j] && a[j].w.type == a[i].w.type) {
                            grp[gn++] = a[j];
                            done[j]   = true;
                        }
                    }
                    if (gn >= 2) {
                        mm_multi(l, grp, gn);
                    } else {
                        mm(l, grp[0]);
                    }
                }
                return;
            }
        }
#endif
#else
        const bool skip_gdn_wide_q8_multi =
            (!l.mode.fast && l.mode.fast_cls == q4fast_gdn && l.mode.any_fast && a != nullptr && n >= 2 &&
             a[0].T >= 1 && a[0].w.type == q4::T_Q8_0 && a[0].w.n_out >= 2048 && (a[0].w.n_in % 256) == 0);
        if (decmm_ && multi_ && has_t8_probe && !skip_v70_q8_dec_multi && !skip_gdn_wide_q8_multi &&
            (l.mode.fast || (l.mode.fast_cls == q4fast_gdn && l.mode.any_fast)) &&
            l.mode.fast_cls != q4fast_head && q4g_dec_mm_multi_supported(t8_probe, n)) {
            const int n_cu_s = gpu_caps(l.dev).scale_n_cu();
            for (int32_t t0 = 0; t0 < a[0].T; t0 += 8) {
                q4a_mm        k[4] = {};
                const int32_t tc   = a[0].T - t0 < 8 ? a[0].T - t0 : 8;
                make_multi_strip(a, n, t0, tc, k);
                q4g_dec_mm_multi(s_cur, k, n, n_cu_s);
            }
            return;
        }
#endif
        if (multi_ && l.mode.fast && a != nullptr && n >= 2 && a[0].T >= 1 && a[0].T <= 8 &&
            a[0].cols == nullptr && a[0].tiles == nullptr && (a[0].w.n_in % 32) == 0 &&
            a[0].w.type == q4::T_Q8_0 && q4g_gemv_fast_supported(q4::T_Q8_0) &&
            (gpu_caps(l.dev).cc == 70 || !q4g_mm_multi_supported(a, n))) {
            bool shared_q8 = true;
            for (int i = 1; i < n; ++i) {
                if (a[i].T != a[0].T || a[i].x != a[0].x || a[i].ldx != a[0].ldx ||
                    a[i].w.n_in != a[0].w.n_in || a[i].w.type != q4::T_Q8_0 ||
                    a[i].cols != nullptr || a[i].tiles != nullptr) {
                    shared_q8 = false;
                    break;
                }
            }
            const bool v70p1 = volta_q8_p1_eligible(l, a[0].w.type, a[0].T, a[0].w.n_in, a[0].w.n_out,
                                                    a[0].cols, a[0].tiles, /*canonical=*/false);
            const int     P_eff_cand = v70p1 ? 1 : fast_prec(l);
            const int64_t ldq_cand   = q4_xq_row_floats(a[0].w.n_in, P_eff_cand);
            const bool    scratch_ok = has_q8_scratch(l.dev, (uint64_t) ldq_cand * (uint64_t) a[0].T);
            if (shared_q8 && scratch_ok) {
                const q4g_stream_t s      = st(l);
                const int          P_eff  = P_eff_cand;
                const int64_t      ldq    = ldq_cand;
                auto               q8_pin = pin_q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a[0].T);
                float *            qx     = q8_pin.ptr;
                q4a_mm             q     = a[0];
                q.y                      = qx;
                q.ldy                    = (int32_t) ldq;
                q4g_quant_fast(s, q, P_eff);
                if (a[0].T == 1 && n >= 2 && n <= 4 && a[0].w.data != nullptr) {
                    bool fused_ok = true;
                    q4a_mm ks[4];
                    for (int i = 0; i < n; ++i) {
                        if (a[i].w.data == nullptr || a[i].w.n_out < 128 || a[i].w.n_in < 512 ||
                            a[i].epi != q4_epi_none ||
                            a[i].col_scale != nullptr || a[i].y2 != nullptr) {
                            fused_ok = false;
                            break;
                        }
                        ks[i]     = a[i];
                        ks[i].x   = qx;
                        ks[i].ldx = (int32_t) ldq;
                    }
                    if (fused_ok) {
                        q4g_gemv_fast_q8_multi(s, ks, n, P_eff);
                        return;
                    }
                }
                for (int i = 0; i < n; ++i) {
                    q4a_mm c = a[i];
                    c.x      = qx;
                    c.ldx    = (int32_t) ldq;
                    q4g_gemv_fast(s, c, P_eff, 0, 0, gpu_caps(l.dev).scale_n_cu());
                }
                return;
            }
        }
        const int32_t strip_t_max = has_t8_probe ? t8_probe[0].T : 0;
        const bool    multi_scratch_ok =
            has_t8_probe &&
            (!q4f_quantised(a[0].w.type) ||
             has_q8_scratch(l.dev, (uint64_t) q4_xq_row_floats(a[0].w.n_in, fast_prec(l)) * (uint64_t) strip_t_max));
        if (!multi_ || !l.mode.fast || !has_t8_probe || !q4g_mm_multi_supported(t8_probe, n) ||
            !multi_scratch_ok) {
            for (int i = 0; i < n && a != nullptr; ++i) {
                mm(l, a[i]);
            }
            return;
        }
        const q4g_stream_t s      = st(l);
        const int          P      = fast_prec(l);
        const int          n_cu_s = gpu_caps(l.dev).scale_n_cu();
        const bool         quant  = q4f_quantised(a[0].w.type);
        const int64_t      ldq    = quant ? q4_xq_row_floats(a[0].w.n_in, P) : 0;
        ScratchPin         q8_pin;
        if (quant) {
            q8_pin = pin_q8_buf(l.dev, (uint64_t) ldq * (uint64_t) strip_t_max);
        }
        for (int32_t t0 = 0; t0 < a[0].T; t0 += 8) {
            q4a_mm        c[4] = {};
            const int32_t tc   = a[0].T - t0 < 8 ? a[0].T - t0 : 8;
            make_multi_strip(a, n, t0, tc, c);
            if (quant) {
                float * qx = q8_pin.ptr;
                q4a_mm  q  = c[0];
                q.y        = qx;
                q.ldy      = (int32_t) ldq;
                q4g_quant_fast(s, q, P);
                for (int i = 0; i < n; ++i) {
                    c[i].x   = qx;
                    c[i].ldx = (int32_t) ldq;
                }
            }
            q4g_gemv_multi(s, c, n, P, n_cu_s);
        }
    }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override {
        note_q8_write(l.dev);
        q4g_quant_q8(st(l), a);
    }
    void norm(const q4_launch & l, const q4a_norm & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const size_t x_b    = mat_span_bytes(a.rows, a.n, a.ldx);
            const size_t z_b    = (a.z != nullptr) ? mat_span_bytes(a.rows, a.n, a.ldz) : 0u;
            const size_t w_b    = (a.w != nullptr && a.n > 0)
                                      ? (size_t) std::max<int64_t>(a.w_groups, 1) * (size_t) a.n * sizeof(float)
                                      : 0u;
            const size_t y_b    = mat_span_bytes(a.rows, a.n, a.ldy);
            const bool   y_full = (a.rows > 0 && a.n > 0 && a.y != nullptr && (a.rows == 1 || a.ldy == a.n));
            if (a.rope != nullptr && a.rows > 0 && a.n_rot > 0 && tls().moe_x.valid && tls().moe_x.dev == l.dev) {
                const int64_t r_per  = std::max<int64_t>(a.rope_rows_per, 1);
                const int64_t r_rows = (a.rows + r_per - 1) / r_per;
                const size_t  r_b    = mat_span_bytes(r_rows, a.n_rot, a.rope_ld);
                if (ptr_overlaps(a.rope, r_b, tls().moe_x.fb.y, moe_x_dst_bytes(tls().moe_x.fb))) {
                    flush_deferred_moe_x(l);
                }
            }
            moe_x_before_rw(l, a.x, x_b, a.z, z_b, a.y, y_b, y_full, nullptr, 0, false, a.w, w_b);
        }
        flush_deferred_moe_comb(l);
        if (res16_overlaps(l.dev, a.x, sizeof(float)) || res16_overlaps(l.dev, a.y, sizeof(float))) {
            ensure_res_f32(l);
        }
        if (tls().hc_xn.xn != nullptr && tls().hc_xn.dev == l.dev) {
            if (tls().hc_xn.xn == a.x) {
                ensure_hc_xn_materialized(l);
            } else if (tls().hc_xn.xn == a.y) {
                tls().hc_xn = {};
            }
        }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        ensure_hc_xn_materialized(l);
#endif
        note_x_write(l.dev);
        pf_span    pf(*this, l, PF_NORM, a.rows > 8);
        const bool allow_many = gpu_caps(l.dev).scale_enabled || l.mode.verify_window || l.mode.kernels2;
        if (hcfast_ && (l.mode.any_fast || l.mode.prompt_fast || l.mode.verify_window) &&
            q4g_norm_fast_supported(a, allow_many)) {
            if (l.mode.kernels2) {
                q4g_norm_fast_v2(st(l), a);
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
            }
            q4g_norm_fast(st(l), a);
            return;
        }
        q4g_norm(st(l), a);
    }
    void rope(const q4_launch & l, const q4a_rope & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const int64_t r_per  = std::max<int64_t>(a.rope_rows_per, 1);
            const int64_t r_rows = (a.rows > 0) ? ((a.rows + r_per - 1) / r_per) : 0;
            const size_t  r_b    = (a.rope != nullptr && a.n_rot > 0) ? mat_span_bytes(r_rows, a.n_rot, a.rope_ld) : 0u;
            const size_t  x_b    = mat_span_bytes(a.rows, a.n, a.ldx);
            const size_t  y_b    = mat_span_bytes(a.rows, a.n, a.ldy);
            const bool    y_full = (a.rows > 0 && a.n > 0 && a.y != nullptr && (a.rows == 1 || a.ldy == a.n));
            moe_x_before_rw(l, a.x, x_b, a.rope, r_b, a.y, y_b, y_full);
        }
#endif
        note_x_write(l.dev);
        q4g_rope(st(l), a);
    }
    void elem(const q4_launch & l, const q4a_elem & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const bool   has_b  = (a.op == q4_elem_add || a.op == q4_elem_mul ||
                                   a.op == q4_elem_swiglu || a.op == q4_elem_mul_sigmoid) && a.b != nullptr;
            const size_t a_b    = mat_span_bytes(a.rows, a.n, a.lda);
            const size_t b_b    = has_b ? mat_span_bytes(a.rows, a.n, a.ldb) : 0u;
            const size_t y_b    = mat_span_bytes(a.rows, a.n, a.ldy);
            const bool   y_full = (a.rows > 0 && a.n > 0 && a.y != nullptr && (a.rows == 1 || a.ldy == a.n));
            moe_x_before_rw(l, a.a, a_b, has_b ? a.b : nullptr, b_b, a.y, y_b, y_full);
        }
        flush_deferred_moe_comb(l);
        if (tls().hc_xn.xn != nullptr && tls().hc_xn.dev == l.dev) {
            ensure_hc_xn_materialized(l);
        }
#endif
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_ELEM, a.rows > 8);
        q4g_elem(st(l), a);
    }
    void steer(const q4_launch & l, const q4a_steer & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (a.scale != 0.0f) {
            const size_t y_b = mat_span_bytes(a.rows, a.n, a.ldy);
            const size_t d_b = (a.dir != nullptr && a.n > 0) ? (size_t) a.n * sizeof(float) : 0u;
            moe_x_before_rw(l, a.y, y_b, a.dir, d_b, a.y, y_b, false);
        }
#endif
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_ELEM, a.rows > 8);
        q4g_steer(st(l), a);
    }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override {
        note_x_write(l.dev);
        q4g_dense8_note(a.mix.w_up);
        const q4g_stream_t s = st(l);
        pf_span            pf(*this, l, PF_HC_MIX, a.mix.T > 8);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (dev_is_rdna3(l.dev) && l.mode.kernels2 && a.mix.T >= 32 && l.mode.prompt_fast && gemmtc_ &&
            gemm_env() == 0 && dev_gemm_tc(l.dev) && q4g_hc_mix4_supported(a.mix) &&
            q4g_tc_hip_bf16_direct_ok(a.mix.w_up) && ((uintptr_t) a.mix.lo & 15u) == 0u && (a.mix.ldl & 3) == 0) {
            const bool xn_bf16 = dev_is_rdna3(l.dev) && tls().hc_bf16.x == a.mix.xn && tls().hc_bf16.T == a.mix.T &&
                                 tls().hc_bf16.cols == a.mix.ldx && tls().hc_bf16.ldk >= a.mix.ldx &&
                                 tls().hc_bf16.dev == l.dev && tls().hc_bf16.x16 != nullptr;
            const uint16_t * xn16  = xn_bf16 ? tls().hc_bf16.x16 : nullptr;
            const int32_t    ldx16 = xn_bf16 ? tls().hc_bf16.ldk : 0;
            if (!xn_bf16) {
                ensure_hc_xn_materialized(l);
            } else {
                tls().hc_bf16 = {};
            }
            const int64_t D_hm   = (int64_t) a.mix.hc * a.mix.n_embd;
            const int64_t ldk_hm = q4k_tc_ldk(a.mix.w_up.n_in);
            uint16_t *    w16_p  = nullptr;
            uint64_t      w16_c  = 0;
            if (a.mix.T > 512 && a.mix.w_up.type != q4::T_BF16 && a.mix.w_up.type != q4::T_I8G128) {
                const q4g_tc_bufs & tb = tc_buf(l.dev, (uint64_t) D_hm * (uint64_t) ldk_hm, 0, 0, 0, 0, false);
                w16_p                  = tb.w16;
                w16_c                  = tb.cap_w16;
            }
            q4g_hc_up_mix_hip_bf16_direct(s, a.mix, xn16, ldx16, w16_p, w16_c);
            kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
            q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            return;
        }
        ensure_hc_xn_materialized(l);
#endif
        if (a.mix.w_up.type == q4::T_FITQ) {
            if (a.mix.T <= 0 || a.mix.n_embd <= 0 || a.mix.hc <= 0) {
                return;
            }
            const int32_t       D        = a.mix.hc * a.mix.n_embd;
            const bool          use_fast = fitq_fast_ && (l.mode.fast || l.mode.prompt_fast || l.mode.any_fast);
            const q4_gpu_caps   gc       = gpu_caps(l.dev);
            const uint64_t      mm_min   = q4_fitq_mm_min_floats(1, a.mix.w_up.n_in, D, a.mix.w_up.fitq_rot_out, false,
                                                                 use_fast, &gc);
            auto                fq_pin   = pin_fitq_buf(l.dev, mm_min + (uint64_t) D);
            const uint64_t      cap_f    = fq_pin.cap;
            float *             buf      = fq_pin.ptr;
            const uint64_t      avail_g  = cap_f > mm_min ? (cap_f - mm_min) : 0ull;
            // Reserve at least half of workspace (above split-K prefix) for fitq_mm so large prompt chunks stay fast.
            const uint64_t      sk_f     = q4_fitq_splitk_floats(&gc);
            const uint64_t      half_w   = cap_f > sk_f ? ((cap_f - sk_f) / 2ull) : 0ull;
            const uint64_t      gate_cap = std::min(avail_g, std::max<uint64_t>((uint64_t) D, half_w));
            int32_t             t_strip  = (int32_t) std::max<uint64_t>(1ull, std::min<uint64_t>((uint64_t) a.mix.T,
                                                                                                  gate_cap / (uint64_t) D));
            if (a.mix.T <= 8 && (uint64_t) a.mix.T * (uint64_t) D <= avail_g) {
                t_strip = a.mix.T;
            }
            const uint64_t gate_floats = (uint64_t) t_strip * (uint64_t) D;
            const uint64_t mm_cap      = cap_f - gate_floats;
            float *        gate_buf    = buf + mm_cap;
            for (int32_t t0 = 0; t0 < a.mix.T; t0 += t_strip) {
                const int32_t ts = std::min<int32_t>(t_strip, a.mix.T - t0);
                q4a_mm        gm{};
                gm.w     = a.mix.w_up;
                gm.x     = a.mix.lo + (int64_t) t0 * a.mix.ldl;
                gm.ldx   = a.mix.ldl;
                gm.y     = gate_buf;
                gm.ldy   = D;
                gm.T     = ts;
                gm.epi   = q4_epi_scale;
                gm.alpha = a.mix.w_up.scale;
                {
                    fitq_sk_guard fguard(*this, l.dev);
                    q4g_fitq_mm(s, gm, buf, mm_cap, &gc, use_fast);
                    fguard.commit();
                }

                q4a_hc_mix_gate mg{};
                mg.gate   = gate_buf;
                mg.xn     = a.mix.xn + (int64_t) t0 * a.mix.ldx;
                mg.mixed  = a.mix.mixed + (int64_t) t0 * a.mix.ldm;
                mg.ldg    = D;
                mg.ldx    = a.mix.ldx;
                mg.ldm    = a.mix.ldm;
                mg.T      = ts;
                mg.hc     = a.mix.hc;
                mg.n_embd = a.mix.n_embd;
                q4g_hc_mix_gate(s, mg);
            }
            return;
        }
        // Fused 4-stream T_I8G128 prompt HC up-mix on cc >= 8.0 (INT8 IMMA, bit-identical to q4k_hc_up_mix_i8g128).
        const q4_gpu_caps gc_hc = gpu_caps(l.dev);
        if (a.mix.w_up.type == q4::T_I8G128 && a.mix.T > 8 && gemm_env() == 0 &&
            (l.mode.prompt_fast || l.mode.any_fast) &&
            q4g_i8g128_imma_hc_mix4_supported(s, a.mix, &gc_hc)) {
            const uint64_t rb    = q4_i8g128_row_bytes(a.mix.w_up.n_in);
            const uint64_t rfl   = rb / sizeof(float);
            int32_t        max_t = 0;
            auto           q8_pin = pin_q8_buf_for_chunks(l.dev, rfl, a.mix.T, max_t);
            if (max_t > 0) {
                const q4_gpu_caps   gc = gc_hc;
                uint8_t *           xq = reinterpret_cast<uint8_t *>(q8_pin.ptr);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                const bool use_recomp =
                    (tls().hc_xn.xn == a.mix.xn && tls().hc_xn.dev == l.dev && tls().hc_xn.T == a.mix.T &&
                     tls().hc_xn.hc == a.mix.hc && tls().hc_xn.n_embd == a.mix.n_embd);
                const float * rc_res  = use_recomp ? tls().hc_xn.res : nullptr;
                const float * rc_nw   = use_recomp ? tls().hc_xn.nw : nullptr;
                const int32_t rc_ldr     = use_recomp ? tls().hc_xn.ldr : 0;
                const int32_t rc_wg      = use_recomp ? tls().hc_xn.w_groups : 1;
                const int32_t rc_res_fmt =
                    (use_recomp && tls().res16.res == rc_res && tls().res16.dev == l.dev) ? tls().res16.fmt : 0;
                if (!use_recomp && tls().hc_xn.xn == a.mix.xn && tls().hc_xn.dev == l.dev) {
                    ensure_hc_xn_materialized(l);
                }
                tls().hc_xn = {};
#else
                const bool    use_recomp = false;
                const float * rc_res     = nullptr;
                const float * rc_nw      = nullptr;
                const int32_t rc_ldr     = 0;
                const int32_t rc_wg      = 1;
                const int32_t rc_res_fmt = 0;
#endif
                for (int32_t t0 = 0; t0 < a.mix.T; t0 += max_t) {
                    q4a_hc_mix k = a.mix;
                    k.T          = a.mix.T - t0 < max_t ? a.mix.T - t0 : max_t;
                    k.lo         = a.mix.lo + (int64_t) t0 * a.mix.ldl;
                    k.xn         = a.mix.xn + (int64_t) t0 * a.mix.ldx;
                    k.mixed      = a.mix.mixed + (int64_t) t0 * a.mix.ldm;
                    note_q8_write(l.dev);
                    q4g_quant_i8g128(s, k.lo, k.ldl, k.T, k.w_up.n_in, xq);
                    q4g_i8g128_imma_hc_mix4(s, k, xq, &gc,
                                            use_recomp ? (rc_res + (int64_t) t0 * rc_ldr) : nullptr, rc_nw,
                                            use_recomp ? (a.mix.xn + (int64_t) t0 * 4) : nullptr, rc_ldr, rc_wg,
                                            l.mode.prompt_fast, rc_res_fmt);
                    if (l.mode.kernels2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                }
                return;
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        ensure_hc_xn_materialized(l);
#endif
#if defined(Q4_GPU_HIP)
        const bool hc_tc_ok = a.mix.T >= 32 && l.mode.prompt_fast && gemmtc_ && gemm_env() == 0 &&
                              (q4g_gemm_supported(a.mix.w_up.type) || a.mix.w_up.type == q4::T_I8G128) &&
                              dev_gemm_tc(l.dev);
#else
        const bool hc_tc_ok = a.mix.T >= tc_min_t(l.dev) && l.mode.any_fast && l.mode.prompt_fast && gemmtc_ && gemm_env() == 0 &&
                              (q4g_gemm_supported(a.mix.w_up.type) || a.mix.w_up.type == q4::T_I8G128) &&
                              dev_gemm_tc(l.dev);
#endif
        if (hc_tc_ok) {
            const int64_t       D   = (int64_t) a.mix.hc * a.mix.n_embd;
            const int64_t       ldk = q4k_tc_ldk(a.mix.w_up.n_in);
            const bool          mix4 = q4g_hc_mix4_supported(a.mix);
            const int32_t       ts   = mix4 || a.mix.T < 512 ? a.mix.T : 512;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (l.mode.kernels2 && mix4 && q4g_tc_hip_bf16_direct_ok(a.mix.w_up)) {
                const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (uint64_t) ts * (uint64_t) ldk, 0, 0, 0, false);
                q4g_hc_up_mix_tc(s, a.mix, tb, ts, true, &gc_hc, true);
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
            }
#endif
            const q4g_tc_bufs & tb  = tc_buf(l.dev, (uint64_t) D * (uint64_t) ldk, (uint64_t) ts * (uint64_t) ldk,
                                             (uint64_t) D, (uint64_t) ts, mix4 ? 0 : (uint64_t) ts * (uint64_t) D, false);
            q4g_hc_up_mix_tc(s, a.mix, tb, ts, mix4, &gc_hc, l.mode.kernels2);
            if (l.mode.kernels2) {
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        if (a.mix.w_up.type == q4::T_I8G128) {
            q4a_hc_mix   t8   = a.mix;
            t8.T              = a.mix.T < 8 ? a.mix.T : 8;
            const auto & caps = gpu_caps(l.dev);
            if (q4g_hc_up_mix_i8g128_supported(t8, caps.smem_per_block)) {
                for (int32_t t0 = 0; t0 < a.mix.T; t0 += 8) {
                    q4a_hc_mix k = a.mix;
                    k.T          = a.mix.T - t0 < 8 ? a.mix.T - t0 : 8;
                    k.lo         = a.mix.lo + (int64_t) t0 * a.mix.ldl;
                    k.xn         = a.mix.xn + (int64_t) t0 * a.mix.ldx;
                    k.mixed      = a.mix.mixed + (int64_t) t0 * a.mix.ldm;
                    q4g_hc_up_mix_i8g128(s, k, caps.n_cu);
                }
                return;
            }
        }
        if (l.mode.kernels2 && hcfast_ && l.mode.any_fast && a.mix.w_up.type == q4::T_BF16) {
            q4a_hc_mix t8 = a.mix;
            t8.T          = a.mix.T < 8 ? a.mix.T : 8;
            const auto & caps = gpu_caps(l.dev);
            if (q4g_hc_up_mix_bf16_v2_supported(t8, caps.smem_per_block)) {
                for (int32_t t0 = 0; t0 < a.mix.T; t0 += 8) {
                    q4a_hc_mix k = a.mix;
                    k.T          = a.mix.T - t0 < 8 ? a.mix.T - t0 : 8;
                    k.lo         = a.mix.lo + (int64_t) t0 * a.mix.ldl;
                    k.xn         = a.mix.xn + (int64_t) t0 * a.mix.ldx;
                    k.mixed      = a.mix.mixed + (int64_t) t0 * a.mix.ldm;
                    q4g_hc_up_mix_bf16_v2(s, k, caps.n_cu);
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                }
                return;
            }
        }
#if defined(Q4_GPU_HIP)
        if (hcfast_ && l.mode.any_fast) {
            q4a_hc_mix t8 = a.mix;
            t8.T          = a.mix.T < 8 ? a.mix.T : 8;
            if (q4g_hc_up_mix_q4k_supported(t8)) {
                for (int32_t t0 = 0; t0 < a.mix.T; t0 += 8) {
                    q4a_hc_mix k = a.mix;
                    k.T          = a.mix.T - t0 < 8 ? a.mix.T - t0 : 8;
                    k.lo         = a.mix.lo + (int64_t) t0 * a.mix.ldl;
                    k.xn         = a.mix.xn + (int64_t) t0 * a.mix.ldx;
                    k.mixed      = a.mix.mixed + (int64_t) t0 * a.mix.ldm;
                    q4g_hc_up_mix_q4k(s, k);
                }
                return;
            }
        }
#else
        if (hcfast_ && l.mode.any_fast && q4g_hc_up_mix_q4k_supported(a.mix)) {
            q4g_hc_up_mix_q4k(s, a.mix);
            return;
        }
#endif
#if defined(Q4_GPU_CUDA)
        if (fast_hc_rank256(l.dev) && hcfast_ && l.mode.any_fast &&
            q4g_hc_rank256_supported(a.mix)) {
            q4g_hc_mix_rank256(s, a.mix);
            return;
        }
#endif
        q4g_hc_up_mix(s, a.mix);
    }
    void hc_combine(const q4_launch & l, const q4a_hc & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        ensure_blk_f32(l);
        ensure_hc_xn_materialized(l);
        ensure_res_f32(l);
#endif
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_HC_COMB, a.combine.T > 8);
        q4g_hc_combine(st(l), a.combine, q4g_nv_only && l.mode.prompt_fast);
    }
    void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().hc_xn = {};
#endif
        if (hcfast_ && (l.mode.any_fast || l.mode.prompt_fast) &&
            q4g_hc_combine_norm_supported(c, n, l.mode.kernels2)) {
#if !defined(Q4_GPU_HIP)
            if (l.mode.kernels2) {
                uint16_t * xq_p    = nullptr;
                int32_t    xq_rb   = 0;
                bool       skip_xn = false;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                note_x_write(l.dev);
                const q4_gpu_caps gc = gpu_caps(l.dev);
                ScratchPin        q8_pin;
                if (gc.cc >= 80 && (gc.i8g128_imma_state == 2 || gc.i8g128_imma_state == 4) &&
                    c.hc == 4 && c.T > 8 && c.n_embd > 0 && (c.n_embd & 127) == 0 && c.n_embd <= 2048 &&
                    n.ldy == c.n_embd) {
                    const uint64_t rb    = q4_i8g128_row_bytes(c.hc * c.n_embd);
                    const uint64_t needf = (rb / sizeof(float)) * (uint64_t) c.T;
                    q8_pin               = pin_q8_try_buf(l.dev, needf);
                    if (q8_pin.ptr != nullptr) {
                        uint8_t * xq = reinterpret_cast<uint8_t *>(q8_pin.ptr);
                        xq_p         = reinterpret_cast<uint16_t *>(xq);
                        xq_rb        = (int32_t) rb;
                        note_q8_write(l.dev);
                        tls().hc_i8  = {n.y, xq, c.T, c.hc * c.n_embd, c.hc * c.n_embd, l.dev, l.queue, q8_pin.gen,
                                        x_write_ver(l.dev), q8_write_ver(l.dev), Q4G_Q8_PROD_HC_NORM};
                        if ((n.w_groups == 1 || n.w_groups == 4) && c.ldr == 4 * c.n_embd &&
                            ((uintptr_t) c.res & 15u) == 0u && ((uintptr_t) n.y & 15u) == 0u &&
                            (n.w == nullptr || ((uintptr_t) n.w & 15u) == 0u)) {
                            skip_xn     = true;
                            tls().hc_xn = {n.y, c.res, n.w, c.ldr, n.w_groups, c.T, c.hc, c.n_embd, n.eps, l.dev};
                        }
                    }
                }
                int32_t res_in_fmt  = 0;
                int32_t res_out_fmt = 0;
                if (tls().res16.res != nullptr && tls().res16.dev == l.dev) {
                    if (tls().res16.res == c.res && tls().res16.T == c.T && tls().res16.ldr == c.ldr &&
                        tls().res16.E == c.n_embd && tls().res16.hc == c.hc) {
                        res_in_fmt = tls().res16.fmt;
                    } else {
                        ensure_res_f32(l);
                    }
                }
                if (l.mode.prompt_fast && res16_mode_ > 0 && skip_xn && c.hc == 4 && c.T > 8 && c.n_embd <= 2048 &&
                    c.ldr == 4 * c.n_embd && ((uintptr_t) c.res & 15u) == 0u) {
                    res_out_fmt = res16_mode_;
                } else if (res_in_fmt > 0) {
                    ensure_res_f32(l);
                    res_in_fmt = 0;
                }
                if (tls().moe_comb.valid) {
                    const auto mc = tls().moe_comb;
                    if (mc.dev == l.dev && mc.fb.y == c.blk && mc.fb.op == q4fb_moe_comb_bf16 &&
                        mc.fb.n == c.n_embd && c.hc == 4 && c.T > 8 && c.n_embd <= 2048) {
                        tls().moe_comb.valid = false;
                        q4g_moe_comb_hc_norm_v2(st(l), mc.fb, c, n, xq_p, xq_rb, skip_xn, res_in_fmt, res_out_fmt);
                        if (res_out_fmt > 0) {
                            tls().res16 = {c.res, c.T, c.ldr, c.n_embd, c.hc, l.dev, res_out_fmt};
                        } else {
                            tls().res16 = {};
                        }
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    flush_deferred_moe_comb(l);
                }
                const bool blk_bf16 = (tls().blk_bf16.ptr != nullptr && tls().blk_bf16.dev == l.dev &&
                                       tls().blk_bf16.ptr == c.blk && tls().blk_bf16.T == c.T &&
                                       tls().blk_bf16.E == c.n_embd && c.hc == 4 && c.T > 8 &&
                                       xq_p != nullptr && xq_rb > 0);
                if (blk_bf16) {
                    tls().blk_bf16 = {};
                } else {
                    ensure_blk_f32(l);
                }
                q4g_hc_combine_norm_v2(st(l), c, n, xq_p, xq_rb, skip_xn, res_in_fmt, res_out_fmt, blk_bf16);
                if (res_out_fmt > 0) {
                    tls().res16 = {c.res, c.T, c.ldr, c.n_embd, c.hc, l.dev, res_out_fmt};
                } else {
                    tls().res16 = {};
                }
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
#else
                note_x_write(l.dev);
                q4g_hc_combine_norm_v2(st(l), c, n, xq_p, xq_rb, skip_xn);
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
#endif
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            flush_deferred_moe_comb(l);
            ensure_blk_f32(l);
            ensure_res_f32(l);
#endif
            note_x_write(l.dev);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (l.mode.kernels2 && c.hc == 4 && c.T >= 32 && gemmtc_ && gemm_env() == 0 && dev_gemm_tc(l.dev)) {
                const int32_t       ldk = q4k_tc_ldk(c.hc * c.n_embd);
                const q4g_tc_bufs & tb  = tc_buf(l.dev, 0, (uint64_t) c.T * (uint64_t) ldk, 0, 0, 0, false);
                if (dev_is_rdna3(l.dev) && ldk >= c.hc * c.n_embd && n.ldy == c.n_embd) {
                    q4g_hc_combine_norm_bf16_only(st(l), c, n, tb.x16, ldk);
                    tls().hc_bf16 = {n.y, tb.x16, c.T, ldk, c.hc * c.n_embd, l.dev, true};
                } else {
                    q4g_hc_combine_norm(st(l), c, n, tb.x16, ldk, true);
                    tls().hc_bf16 = {n.y, tb.x16, c.T, ldk, c.hc * c.n_embd, l.dev, false};
                }
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
            }
#endif
            q4g_hc_combine_norm(st(l), c, n, nullptr, 0, l.mode.kernels2);
            if (l.mode.kernels2 && c.T > 8) {
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        q4a_hc h{};
        h.combine = c;
        hc_combine(l, h);
        norm(l, n);
    }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    bool hc_dec_fused_ok(const q4_launch & l) override {
        return hcfast_ && decmm_ && fitq_fast_ && l.mode.kernels2 && gpu_caps(l.dev).sched_units() >= 32;
    }
    bool hc_norm_down_inj(const q4_launch & l, const q4a_norm & n, const q4a_mm & down, const q4a_mm & inj,
                          float * rstd_out) override {
        if (!hcfast_ || !decmm_ || !l.mode.kernels2 || !l.mode.fast || gpu_caps(l.dev).sched_units() < 32) {
            return false;
        }
        const bool has_inj = (inj.w.data != nullptr && inj.w.n_out > 0);
        if (down.w.type != q4::T_I8G128 || down.w.data == nullptr || down.w.n_in != 8192 || down.w.n_out <= 0 ||
            down.T < 1 || down.T > 8 || down.epi != q4_epi_scale_silu_lo || down.n_lo != down.w.n_out ||
            n.x == nullptr || n.n != 2048 || n.rows != down.T * 4 || n.ldx != 2048 ||
            n.rope != nullptr || n.z != nullptr || n.post != 1.0f || rstd_out == nullptr) {
            return false;
        }
        if (has_inj && (inj.w.type != q4::T_I8G128 || inj.w.n_in != 8192 || inj.T != down.T ||
                        inj.epi != q4_epi_scale || inj.alpha != down.alpha || inj.y == nullptr)) {
            return false;
        }
        const int    tc    = down.T <= 1 ? 1 : (down.T <= 2 ? 2 : (down.T <= 4 ? 4 : 8));
        const size_t chunk = (tc == 8) ? 1024u : 2048u;
        const size_t lds   = (16u + (size_t) tc * chunk) * sizeof(float);
        if (gpu_caps(l.dev).smem_per_block > 0 && lds > gpu_caps(l.dev).smem_per_block) {
            return false;
        }
        q4g_dense8_note(down.w);
        if (has_inj) {
            q4g_dense8_note(inj.w);
        }
        note_x_write(l.dev);
        q4g_hc_norm_down_inj_i8g128(st(l), n, down, inj, rstd_out);
        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    bool hc_up_mix_recomp(const q4_launch & l, const q4a_hc_mix & m, const float * res, const float * nw,
                          int32_t w_groups, const float * rstd) override {
        if (!hcfast_ || !decmm_ || !l.mode.kernels2 || gpu_caps(l.dev).sched_units() < 32 || res == nullptr ||
            rstd == nullptr || m.n_embd != 2048 || m.hc != 4 ||
            !q4g_hc_up_mix_i8g128_supported(m, gpu_caps(l.dev).smem_per_block)) {
            return false;
        }
        q4g_dense8_note(m.w_up);
        note_x_write(l.dev);
        q4g_hc_up_mix_i8g128_recomp(st(l), m, res, nw, w_groups, rstd, gpu_caps(l.dev).n_cu);
        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    bool fitq_moe_down_hc(const q4_launch & l, const q4a_moe & a, const float * hc_inj) override {
        if (a.down.type != q4::T_FITQ || hc_inj == nullptr) {
            return false;
        }
        const bool use_fast = fitq_fast_ && l.mode.fast;
        if (!use_fast) {
            return false;
        }
        const q4_gpu_caps & gc = gpu_caps(l.dev);
        if (gc.sched_units() < 32) {
            return false;
        }
        pf_span        pf(*this, l, PF_MOE_DOWN, a.T > 8);
        const uint64_t min_f  = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
        auto           fq_pin = pin_fitq_buf(l.dev, min_f);
        note_x_write(l.dev);
        fitq_sk_guard  fguard(*this, l.dev);
        const bool     ok = q4g_fitq_moe_down_hc(st(l), a, hc_inj, fq_pin.ptr, fq_pin.cap, &gc, use_fast);
        fguard.commit();
        return ok;
    }
    bool window_commit(const q4_launch & l, const q4a_win_commit & a) override {
        if (!dev_is_gfx1100(l.dev)) {
            return false;
        }
        note_x_write(l.dev);
        q4g_window_commit_hip(st(l), a);
        return true;
    }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    bool fitq_moe_down_hc_norm(const q4_launch & l, const q4a_moe & a, const q4a_hc_combine & c,
                               const q4a_norm & n) override {
        if (a.down.type != q4::T_FITQ || !hcfast_ || !fitq_fast_ || !l.mode.fast) {
            return false;
        }
        const q4_gpu_caps gc     = gpu_caps(l.dev);
        pf_span           pf(*this, l, PF_MOE_DOWN, a.T > 8);
        const uint64_t    min_f  = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, true, &gc);
        auto              fq_pin = pin_fitq_buf(l.dev, min_f);
        note_x_write(l.dev);
        fitq_sk_guard     fguard(*this, l.dev);
        const bool        ok = q4g_fitq_moe_down_hc_norm(st(l), a, c, n, fq_pin.ptr, fq_pin.cap, &gc, true);
        fguard.commit();
        return ok;
    }
#endif
    bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, float * y) override {
        q4g_dense8_note(gate.w);
        q4g_dense8_note(up.w);
        if (decmm_ && l.mode.fast && q4g_shexp_gu_swiglu_supported(gate, up, y)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            const size_t yb = (gate.T > 0 && gate.w.n_out > 0) ? (size_t) gate.T * (size_t) gate.w.n_out * sizeof(float) : 0u;
            moe_x_before_rw(l, gate.x, mm_in_bytes(l.dev, gate), up.x, mm_in_bytes(l.dev, up), y, yb, y != nullptr && yb > 0u);
#endif
            // A09: Invalidate cached X / hc_i8 whenever shexp_gu_swiglu writes output!
            note_x_write(l.dev);
            q4g_shexp_gu_swiglu(st(l), gate, up, y, gpu_caps(l.dev).scale_n_cu());
            return true;
        }
        return false;
    }
    bool shexp_pf_fused(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, const q4a_mm & down) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && Q4K_I8G128_IMMA_HOST_ENABLED
        q4g_dense8_note(gate.w);
        q4g_dense8_note(up.w);
        q4g_dense8_note(down.w);
        if (!l.mode.prompt_fast || !l.mode.fast || gate.T < 32 || gate.w.type != q4::T_I8G128 ||
            up.w.type != q4::T_I8G128 || down.w.type != q4::T_I8G128 || gate.w.n_out != up.w.n_out ||
            gate.w.n_out != down.w.n_in || (gate.w.n_out & 127) != 0 || gate.x != up.x || gate.ldx != up.ldx ||
            down.x == nullptr || (((uintptr_t) down.x) & 15u) != 0u) {
            return false;
        }
        const q4_gpu_caps & gc = gpu_caps(l.dev);
        q4g_stream_t        s  = st(l);
        if (!q4g_i8g128_imma_mm_supported(s, gate, &gc) || !q4g_i8g128_imma_mm_supported(s, up, &gc) ||
            !q4g_i8g128_imma_mm_supported(s, down, &gc)) {
            return false;
        }
        const uint64_t rb_in  = q4_i8g128_row_bytes(gate.w.n_in);
        const uint64_t rb_sh  = q4_i8g128_row_bytes(gate.w.n_out);
        if (rb_sh > (uint64_t) gate.w.n_out * sizeof(float)) {
            return false;
        }
        moe_x_before_rw(l, gate.x, mm_in_bytes(l.dev, gate),
                        down.col_scale, (down.epi == q4_epi_col && down.col_scale != nullptr && down.T > 0) ? (size_t) down.T * sizeof(float) : 0u,
                        down.y, mm_out_bytes(l.dev, down), mm_out_is_full_contiguous(down),
                        down.x, (size_t) gate.T * (size_t) rb_sh, false);
        const uint64_t rfl    = (rb_in + sizeof(float) - 1) / sizeof(float);
        const uint64_t cap_fl = (16ULL << 20) / sizeof(float);
        const int32_t  max_t  = (int32_t) std::max<uint64_t>(1, cap_fl / std::max<uint64_t>(1, rfl));
        if (!has_q8_scratch(l.dev, rfl * (uint64_t) std::min(gate.T, max_t))) {
            return false;
        }
        auto           q8_pin = pin_q8_buf_for_read(l.dev, rfl * (uint64_t) std::min(gate.T, max_t));
        uint8_t *      xq     = reinterpret_cast<uint8_t *>(q8_pin.ptr);
        uint8_t *      yq_sh  = reinterpret_cast<uint8_t *>(const_cast<float *>(down.x));
        pf_span        pf(*this, l, PF_GEMM, true);
        for (int32_t t0 = 0; t0 < gate.T; t0 += max_t) {
            const int32_t ts = std::min(gate.T - t0, max_t);
            q4a_mm        kg = gate, ku = up, kd = down;
            kg.T = ku.T = kd.T = ts;
            kg.x = ku.x        = gate.x + (int64_t) t0 * gate.ldx;
            kd.y               = down.y + (int64_t) t0 * down.ldy;
            if (down.col_scale != nullptr) {
                kd.col_scale = down.col_scale + t0;
            }
            constexpr uint8_t kAllowedProd =
                (uint8_t) ((1u << Q4G_Q8_PROD_MM_I8) | (1u << Q4G_Q8_PROD_HC_NORM));
            const bool hit_hc_i8 =
                (t0 == 0 && ts == gate.T && gate.ldx == gate.w.n_in &&
                 q4g_deferred_q8_hit(tls().hc_i8.x, tls().hc_i8.xq, tls().hc_i8.T, tls().hc_i8.n_in, tls().hc_i8.ldx,
                                     tls().hc_i8.dev, tls().hc_i8.queue, tls().hc_i8.q8_gen, tls().hc_i8.x_ver,
                                     tls().hc_i8.q8_ver, tls().hc_i8.producer, gate.x, xq, gate.T, gate.w.n_in,
                                     gate.ldx, l.dev, l.queue, q8_pin.gen, x_write_ver(l.dev), q8_write_ver(l.dev),
                                     kAllowedProd));
            tls().hc_i8 = {};
            if (!hit_hc_i8) {
                if (tls().hc_xn.xn == gate.x && tls().hc_xn.dev == l.dev) {
                    ensure_hc_xn_materialized(l);
                }
                note_q8_write(l.dev);
                q4g_quant_i8g128(s, kg.x, kg.ldx, ts, kg.w.n_in, xq);
            }
            note_x_write(l.dev);
            if (!q4g_i8g128_imma_gu_swiglu_q(s, kg, ku, xq, yq_sh, &gc, true)) {
                return false;
            }
            q4g_i8g128_imma_mm(s, kd, yq_sh, &gc, true);
        }
        return true;
#else
        (void) l;
        (void) gate;
        (void) up;
        (void) down;
        return false;
#endif
    }
    bool shexp_down_swiglu(const q4_launch & l, const q4a_mm & down, const float * shgu, int32_t ld_shgu) override {
        note_x_write(l.dev);
        q4g_dense8_note(down.w);
        const auto & caps = gpu_caps(l.dev);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const auto check_moe_x = [&] {
            const size_t sh_b = mat_span_bytes(down.T, 2 * (int64_t) down.w.n_in, ld_shgu);
            const size_t cs_b = (down.epi == q4_epi_col && down.col_scale != nullptr && down.T > 0)
                                    ? (size_t) down.T * sizeof(float)
                                    : 0u;
            moe_x_before_rw(l, shgu, sh_b, down.col_scale, cs_b,
                            down.y, mm_out_bytes(l.dev, down), mm_out_is_full_contiguous(down),
                            down.y2, mm_out2_bytes(l.dev, down), false);
        };
#endif
        if (down.w.type == q4::T_I8G128 &&
            q4g_dec_i8g128_swiglu_supported(down, shgu, ld_shgu, caps.smem_per_block)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            check_moe_x();
#endif
            q4g_dec_i8g128_swiglu(st(l), down, shgu, ld_shgu, caps.n_cu);
            return true;
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (down.w.type == q4::T_I8G128 &&
            q4g_dec_i8g128_swiglu_f32_supported(down, shgu, ld_shgu, caps.smem_per_block)) {
            check_moe_x();
            q4g_dec_i8g128_swiglu_f32(st(l), down, shgu, ld_shgu, caps.n_cu);
            return true;
        }
#endif
        if (l.mode.kernels2 && decmm_ && l.mode.fast &&
            q4g_dec_bf16_v2_swiglu_supported(down, shgu, ld_shgu, caps.smem_per_block)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            check_moe_x();
#endif
            q4g_dec_bf16_v2_swiglu(st(l), down, shgu, ld_shgu, caps.n_cu);
            kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
            q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    bool gdn_step_t1(const q4_launch & l, const q4a_gdn & g) override {
        if (gdnfast_ && l.mode.any_fast && q4g_gdn_fast_supported(g)) {
            note_x_write(l.dev);
            const int sched = gpu_caps(l.dev).sched_units();
            if (l.mode.kernels2 && sched <= 2 * g.Hv) {
                q4g_gdn_step_t1_v2(st(l), g, sched);
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            q4g_gdn_step_t1(st(l), g);
            return true;
        }
        return false;
    }
    bool gdn_conv_prep(const q4_launch & l, const q4a_gdn & g) override {
        if (l.mode.prompt_fast && gdnfast_ && q4g_gdn_conv_prep_pf_supported(g)) {
            note_x_write(l.dev);
            pf_span pf(*this, l, PF_GDN, true);
            q4g_gdn_conv_prep_pf(st(l), g);
            return true;
        }
        return false;
    }
    bool gdn_pf_compact_ok(const q4_launch & l, const q4a_gdn & g) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const q4_gpu_caps & gc = gpu_caps(l.dev);
        if (!l.mode.prompt_fast || !gdnfast_ || !gemmtc_ || !fitq_fast_ || g.seq.T_cap <= 16 || g.st.win != nullptr ||
            (!gc.has_sm80_mma && !gc.has_hmma1688) || (gc.fitq_imma_state != 2 && gc.fitq_imma_state != 4)) {
            return false;
        }
        if (!q4g_gdn_conv_prep_pf_supported(g) ||
            !q4g_gdn_wy_tc_supported(g, l.mode.kernels2, &gc, runtime_id(l.dev))) {
            return false;
        }
        const uint64_t ch_b = q4k_gdn_wy_tc_chunk_bytes(g.Hk, g.Hv, g.S);
        return ch_b <= (64ULL << 20);
#else
        (void) l;
        (void) g;
        return false;
#endif
    }
    bool gdn_out_rot_mm(const q4_launch & l, const q4a_gdn & g, const q4a_mm & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (!l.mode.prompt_fast || !gdnfast_ || !fitq_fast_ || a.w.type != q4::T_FITQ || a.T <= 16 ||
            g.st.win != nullptr) {
            return false;
        }
        // G1.1: Validate common FITQ weight, descriptor alignment, and destination pitch BEFORE scratch/launch.
        q4g_fitq_validate_gdn_out_mm(a, "q4g_backend::gdn_out_rot_mm");
        const q4_gpu_caps   gc    = gpu_caps(l.dev);
        const uint64_t      min_f = q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out, false, true, &gc);
        const uint64_t hc_q8_need =
            (q4_i8g128_row_bytes(static_cast<int64_t>(4ull * static_cast<uint64_t>(a.w.n_out))) / sizeof(float)) *
            static_cast<uint64_t>(a.T);
        const bool has_hc_q8 = has_q8_scratch(l.dev, hc_q8_need);
        auto       fq_pin    = pin_fitq_buf(l.dev, min_f);
        pf_span    pf(*this, l, PF_GEMM, true);
        q4a_mm     ab        = a;
        const bool want_bf16 = hcfast_ && l.mode.kernels2 && res16_mode_ > 0 && a.epi == q4_epi_none &&
                               gc.cc >= 80 && (gc.i8g128_imma_state == 2 || gc.i8g128_imma_state == 4) &&
                               has_hc_q8 &&
                               a.w.n_out <= 2048 && (a.w.n_out & 127) == 0 && a.y != nullptr &&
                               (((uintptr_t) a.y & 15u) == 0u) && a.ldy == a.w.n_out;
        if (want_bf16) {
            ab.epi = q4_epi_bf16;
        }
        note_x_write(l.dev);
        fitq_sk_guard fguard(*this, l.dev);
        const bool ok = q4g_fitq_gdn_out_mm_fast(st(l), g, ab, fq_pin.ptr, fq_pin.cap, &gc);
        fguard.commit();
        if (ok && want_bf16) {
            tls().blk_bf16 = {a.y, a.T, a.w.n_out, l.dev};
        }
        return ok;
#else
        (void) l;
        (void) g;
        (void) a;
        return false;
#endif
    }
    bool moe_pf_up_bf16(const q4_launch & l, const q4a_moe & e) override {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if (q4_moe_bf16_mode() < 1 || !q4a_moe_merged(e) || e.gate_up.type != q4::T_FITQ ||
            e.down.type != q4::T_FITQ) {
            return false;
        }
        const bool use_fast = fitq_fast_ && (l.mode.fast || l.mode.prompt_fast);
        if (!use_fast) {
            return false;
        }
        if (e.T <= 0 || e.k0 <= 0 || e.k_il <= 0 || e.k0 != e.k_il || e.n_tiles <= 0 || e.n_expert <= 0) {
            return false;
        }
        if (static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il) > INT32_MAX) {
            throw q4::error("GPU backend: moe_pf_up_bf16 T * k_il exceeds INT32_MAX");
        }
        q4g_fitq_validate_expert_w(e.gate_up, "q4g_backend::moe_pf_up_bf16");
        q4g_fitq_validate_expert_w(e.down, "q4g_backend::moe_pf_up_bf16");
        const q4_gpu_caps & gc = gpu_caps(l.dev);
#    if defined(Q4_GPU_CUDA)
        const uint64_t min_f = q4_fitq_mm_min_floats(e.T, e.gate_up.n_in, e.gate_up.n_out, e.gate_up.fitq_rot_out,
                                                     true, true, &gc);
#    else
        if (e.gate_up.fitq_shared_in == 0 || e.T <= 8) {
            return false;
        }
        const uint64_t min_f =
            q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
#    endif
        auto     fq_pin = pin_fitq_buf(l.dev, min_f);
        pf_span  pf(*this, l, PF_GEMM_GROUP, true);
        bool     contig_act = false;
        bool     f32_swiglu = false;
        note_x_write(l.dev);
        fitq_sk_guard fguard(*this, l.dev);
        const bool ok = q4g_fitq_moe_pf_up(st(l), e, fq_pin.ptr, fq_pin.cap, &gc, true, true, &contig_act, &f32_swiglu);
        fguard.commit();
#    if defined(Q4_GPU_CUDA)
        tls().moe_act_contig     = ok && contig_act;
        tls().moe_act_f32_swiglu = ok && f32_swiglu;
#    else
        (void) contig_act;
        (void) f32_swiglu;
#    endif
        return ok;
#else
        (void) l;
        (void) e;
        return false;
#endif
    }
    bool moe_pf_down_bf16(const q4_launch & l, const q4a_moe & e, bool gu_bf16, const q4a_fb & comb) override {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if (!gu_bf16 || e.down.type != q4::T_FITQ) {
            return false;
        }
        if (e.T <= 0 || e.k_il <= 0 || e.n_expert <= 0 ||
            static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il) > INT32_MAX) {
            throw q4::error("GPU backend: moe_pf_down_bf16 invalid T, k_il, n_expert, or T * k_il overflow");
        }
        q4g_fitq_validate_expert_w(e.down, "q4g_backend::moe_pf_down_bf16");
        const int64_t       t_slots   = static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il);
        const q4_gpu_caps & gc        = gpu_caps(l.dev);
        const bool          down_bf16 = (q4_moe_bf16_mode() >= 2) && q4g_fitq_moe_pf_down_can_bf16(e, &gc);
        const bool          use_t128  = q4g_fitq_v70_tile128_ok(e, &gc) || q4g_fitq_imma_tile128_ok(e, &gc);
        q4a_mm              a{};
        a.w       = e.down;
        a.x       = e.act;
        a.ldx     = e.lda;
        a.y       = e.lane;
        a.ldy     = e.ldlane;
        a.T       = static_cast<int32_t>(t_slots);
        a.epi     = down_bf16 ? q4_epi_bf16 : q4_epi_none;
        a.cols        = e.bucket;
        a.tiles       = e.tiles;
        a.n_tiles     = use_t128
                            ? static_cast<int32_t>(std::min<int64_t>(e.n_tiles, static_cast<int64_t>(e.n_expert) + t_slots / 128))
                            : e.n_tiles;
        a.max_experts = e.n_expert;
        q4g_fitq_validate_mm(a, "q4g_backend::moe_pf_down_bf16");
        const uint64_t min_f =
            q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out, true, true, &gc);
        bool contig_down = false;
        {
            auto       fq_pin = pin_fitq_buf(l.dev, min_f);
            pf_span    pf(*this, l, PF_GEMM_GROUP, true);
#    if defined(Q4_GPU_CUDA)
            const bool contig_act    = tls().moe_act_contig;
            const bool f32_swiglu    = tls().moe_act_f32_swiglu;
            tls().moe_act_contig     = false;
            tls().moe_act_f32_swiglu = false;
#    else
            const bool contig_act    = false;
            const bool f32_swiglu    = false;
#    endif
            note_x_write(l.dev);
            fitq_sk_guard fguard(*this, l.dev);
            q4g_fitq_mm_fast_swiglu_bf16(st(l), a, fq_pin.ptr, fq_pin.cap, &gc, use_t128 ? 128 : 64, contig_act,
                                         (down_bf16 && e.inv_bucket != nullptr) ? &contig_down : nullptr, f32_swiglu);
            fguard.commit();
        }
        q4a_fb c = comb;
        c.op     = down_bf16 ? q4fb_moe_comb_bf16 : q4fb_moe_comb;
        c.idx    = contig_down ? e.inv_bucket : nullptr;
#    if defined(Q4_GPU_CUDA)
        flush_deferred_moe_comb(l);
        if (down_bf16 && l.mode.kernels2 && e.T > 8 && (c.n & 3) == 0 && c.n <= 2048 && c.k_il > 0 &&
            c.wts != nullptr && (((uintptr_t) c.a & 7u) == 0u) && (((uintptr_t) c.b & 15u) == 0u)) {
            tls().moe_comb = {true, l.dev, l, c};
            return true;
        }
#    endif
        {
            pf_span pf(*this, l, PF_FB, true);
            q4fb_launch(st(l), c);
        }
        return true;
#else
        (void) l;
        (void) e;
        (void) gu_bf16;
        (void) comb;
        return false;
#endif
    }
    bool moe_pf_up(const q4_launch & l, const q4a_moe & e) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (q4a_moe_merged(e) && e.gate_up.type == q4::T_FITQ) {
            const bool use_fast = fitq_fast_ && (l.mode.fast || l.mode.prompt_fast);
            if (!use_fast) {
                return false;
            }
            if (e.T <= 0 || e.k0 <= 0 || e.k_il <= 0 || e.k0 != e.k_il || e.n_tiles <= 0 || e.n_expert <= 0) {
                return false;
            }
            if (static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il) > INT32_MAX) {
                throw q4::error("GPU backend: moe_pf_up T * k_il exceeds INT32_MAX");
            }
            q4g_fitq_validate_expert_w(e.gate_up, "q4g_backend::moe_pf_up");
            const q4_gpu_caps   gc     = gpu_caps(l.dev);
            const uint64_t      min_f  = q4_fitq_mm_min_floats(e.T, e.gate_up.n_in, e.gate_up.n_out,
                                                               e.gate_up.fitq_rot_out, true, true, &gc);
            auto                fq_pin = pin_fitq_buf(l.dev, min_f);
            pf_span             pf(*this, l, PF_GEMM_GROUP, true);
            note_x_write(l.dev);
            fitq_sk_guard       fguard(*this, l.dev);
            const bool          ok = q4g_fitq_moe_pf_up(st(l), e, fq_pin.ptr, fq_pin.cap, &gc, true);
            fguard.commit();
            return ok;
        }
#endif
#if defined(Q4_GPU_HIP)
        if (q4a_moe_merged(e) && e.gate_up.type == q4::T_FITQ) {
            const bool use_fast = fitq_fast_ && (l.mode.fast || l.mode.prompt_fast);
            if (!use_fast || e.gate_up.fitq_shared_in == 0 || e.k0 != e.k_il || e.k0 <= 0 || e.T <= 8 ||
                e.n_tiles <= 0 || e.n_expert <= 0) {
                return false;
            }
            if (static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il) > INT32_MAX) {
                throw q4::error("GPU backend: moe_pf_up T * k_il exceeds INT32_MAX");
            }
            q4g_fitq_validate_expert_w(e.gate_up, "q4g_backend::moe_pf_up");
            // F6.1.5: Verify merged width == 2 * n_ff in widened arithmetic and use declared activation pitch e.lda.
            if (e.n_ff <= 0 || static_cast<int64_t>(e.gate_up.n_out) != 2ll * static_cast<int64_t>(e.n_ff) ||
                e.lda < e.gate_up.n_out) {
                throw q4::error("GPU backend: moe_pf_up invalid n_ff, gate_up.n_out != 2 * n_ff, or lda < gate_up.n_out");
            }
            const q4g_stream_t  s     = st(l);
            const q4_gpu_caps   gc    = gpu_caps(l.dev);
            const uint64_t      min_f =
                q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
            auto                fq_pin = pin_fitq_buf(l.dev, min_f);
            pf_span             pf(*this, l, PF_GEMM_GROUP, true);
            note_x_write(l.dev);
            fitq_sk_guard fguard(*this, l.dev);
            const bool ok = q4g_fitq_moe_pf_up(s, e, fq_pin.ptr, fq_pin.cap, &gc, true);
            fguard.commit();
            if (!ok) {
                return false;
            }
            q4a_elem sw{};
            sw.op   = q4_elem_swiglu;
            sw.a    = e.act;
            sw.lda  = e.lda;
            sw.b    = e.act + e.n_ff;
            sw.ldb  = e.lda;
            sw.y    = e.act;
            sw.ldy  = e.lda;
            sw.rows = e.T * e.k0;
            sw.n    = e.n_ff;
            q4g_elem(s, sw);
            return true;
        }
        if (!l.mode.prompt_fast || !gemmtc_ || gemm_env() != 0 || !dev_pf_tc(l.dev) || q4a_moe_merged(e) ||
            e.k0 != e.k_il || e.k0 <= 0 || !q4g_gemm_supported(e.gate.type) || !q4g_gemm_supported(e.up.type)) {
            return false;
        }
        const q4g_stream_t s   = st(l);
        const int64_t      ldk = q4k_tc_ldk(e.gate.n_in);
        const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (uint64_t) e.T * (uint64_t) ldk, 0, (uint64_t) e.T, 0, false);
        pf_span            pf(*this, l, PF_GEMM_GROUP, true);
        q4a_mm             a{};
        a.w       = e.gate;
        a.x       = e.cur;
        a.ldx     = e.ldx;
        a.y       = e.act;
        a.ldy     = e.lda;
        a.T       = e.T * e.k_il;
        a.cols        = e.bucket;
        a.tiles       = e.tiles;
        a.n_tiles     = e.n_tiles;
        a.max_experts = e.n_expert;
#if !defined(Q4_GPU_EMU)
        if (e.gate.type == e.up.type && e.gate.n_out == e.up.n_out && e.gate.n_in == e.up.n_in) {
            q4g_pf_tc_gu(s, a, e.up, tb, false, e.k0, 0, e.n_expert);
            return true;
        }
#endif
        q4g_pf_tc(s, a, tb, false, e.k0, false, 0, 0.0f, false, nullptr, 0, e.n_expert);
        a.w = e.up;
        q4g_pf_tc(s, a, tb, true, e.k0, true, 0, 0.0f, false, nullptr, 0, e.n_expert);
        return true;
#else
        (void) l;
        (void) e;
        return false;
#endif
    }
    void router(const q4_launch & l, const q4a_router & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_ROUTER, a.T > 8);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().moe_grp_sel  = nullptr;
        tls().moe_grp_t    = 0;
        tls().moe_rot_fitq = nullptr;
        tls().moe_rot_x    = nullptr;
        tls().moe_rot_t    = 0;
        bool did_rot       = false;
        if (l.mode.kernels2 && attnfast_ && fitq_fast_ && l.mode.any_fast) {
            auto fq_pin = pin_fitq_try_buf(l.dev);
            const q4_gpu_caps gc_rtr = gpu_caps(l.dev);
            if (fq_pin.ptr != nullptr && fq_pin.cap > 0) {
                fitq_sk_guard fguard(*this, l.dev);
                const bool ok = q4g_fitq_router_top8_imma_group(st(l), a, fq_pin.ptr, fq_pin.cap, &gc_rtr, &did_rot);
                fguard.commit();
                if (ok) {
                    tls().moe_grp_sel = a.sel;
                    tls().moe_grp_t   = a.T;
                    if (did_rot) {
                        tls().moe_rot_fitq = a.rot_fitq;
                        tls().moe_rot_x    = a.rot_x;
                        tls().moe_rot_t    = a.T;
                    }
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
        }
#endif
        if (l.mode.kernels2 && attnfast_ && l.mode.any_fast && q4g_router_v2_supported(a)) {
            q4g_router_v2(st(l), a);
            kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
            q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (attnfast_ && l.mode.any_fast && q4g_router_fast_supported(a)) {
            q4g_router_fast(st(l), a);
            return;
        }
        if (q4g_router_512_supported(a)) {
            q4g_router_512(st(l), a);
            return;
        }
        q4g_router(st(l), a);
    }
    // the prefill dispatch (4.7): the router's counts, the experts' prefix sums and tiles, the slot lists
    void moe_count(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
        if (tls().moe_bucket.valid &&
            (tls().moe_bucket.bucket == a.bucket || tls().moe_bucket.tiles == a.tiles)) {
            tls().moe_bucket.valid = false;
        }
#endif
        q4g_moe_count(st(l), a);
    }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
        if (tls().moe_bucket.valid &&
            (tls().moe_bucket.bucket == a.bucket || tls().moe_bucket.tiles == a.tiles)) {
            tls().moe_bucket.valid = false;
        }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const q4_gpu_caps gc_scan = gpu_caps(l.dev);
        if (fitq_fast_ && (l.mode.fast || l.mode.prompt_fast) && q4_moe_bf16_mode() >= 1 &&
            (q4g_fitq_v70_tile128_ok(a, &gc_scan) || q4g_fitq_imma_tile128_ok(a, &gc_scan))) {
            q4a_moe a128    = a;
            a128.zero_counts = 2;
            q4g_moe_scan(st(l), a128);
            return;
        }
#endif
        q4g_moe_scan(st(l), a);
    }
    void moe_fill(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
        q4g_moe_fill(st(l), a);
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
        if (a.T > 0 && a.k0 > 0 && a.k_il > 0 && a.k_il <= a.k0 && a.bucket != nullptr && a.tiles != nullptr) {
            tls().moe_bucket = {true, l.dev, st(l), a.bucket, a.tiles, a.T * a.k_il, a.T * a.k0};
        } else {
            tls().moe_bucket.valid = false;
        }
#endif
    }
    // the routed experts: at T <= 8 the fast family where the mask's class lets it through and the shapes fit (one
    // launch per pass, the k_il slots looped inside the work-group), else G7's canonical kernels (bit for bit)
    void moe_up(const q4_launch & l, const q4a_moe & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
#endif
        note_x_write(l.dev);
        pf_span            pf(*this, l, PF_MOE_UP, a.T > 8);
        const q4g_stream_t s  = st(l);
        const bool         mr = q4a_moe_merged(a);
        const uint32_t     ty = q4a_moe_gu_type(a);
        if (ty == q4::T_FITQ) {
            const bool          use_fast = fitq_fast_ && l.mode.fast;
            const q4_gpu_caps   gc       = gpu_caps(l.dev);
            const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_embd, 2 * a.n_ff, use_fast, &gc);
            auto                fq_pin   = pin_fitq_buf(l.dev, min_f);
            const uint64_t      cap_f    = fq_pin.cap;
            float *             buf      = fq_pin.ptr;
            fitq_sk_guard       fguard(*this, l.dev);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            const bool skip_grp = (tls().moe_grp_sel == a.sel && tls().moe_grp_t == a.T);
            const bool skip_rot = (mr && a.gate_up.fitq != nullptr && tls().moe_rot_fitq == a.gate_up.fitq &&
                                   tls().moe_rot_x == a.cur && tls().moe_rot_t == a.T);
            tls().moe_grp_sel   = nullptr;
            tls().moe_grp_t     = 0;
            tls().moe_rot_fitq  = nullptr;
            tls().moe_rot_x     = nullptr;
            tls().moe_rot_t     = 0;
            q4g_fitq_moe_up(s, a, buf, cap_f, &gc, use_fast, skip_grp, skip_rot);
#else
            q4g_fitq_moe_up(s, a, buf, cap_f, &gc, use_fast, false, false);
#endif
            fguard.commit();
            return;
        }
        if (!mr && a.gate.type != a.up.type) {
            q4g_moe_up_mixed(s, a);
            return;
        }
        const q4_wdesc     w  = mr ? a.gate_up : a.gate;
        bool               use_fast   = false;
        bool               use_gu_cu  = false;
        if (moe_wide_) {
            if (moe_fast_base(l, a)) {
                // Keep exact FP32 SMEM-tiled IQ4_XS up when supported on sm_80+; otherwise allow zero-LDS dp4a
                // gu_swiglu_cu for all wide/extra types (decoupled from a.down and q4f_budget).
#if defined(Q4_GPU_CUDA)
                if (smem_tiled_decode(l.dev) && decmm_ && q4g_moef_iq4xs_up_supported(a)) {
                    q4g_moef_iq4xs_up(s, a);
                    return;
                }
#endif
                use_gu_cu = !mr && decmm_ && a.up.type == a.gate.type && a.up.row_bytes == a.gate.row_bytes &&
                            q4g_moef_gu_cu_supported(ty, w.row_bytes, extra_moef_iq(l.dev), true);
                const bool use_lds = q4g_moevf_supported(w.type, w.row_bytes) &&
                                     (mr || (a.up.type == a.gate.type && q4g_moevf_supported(a.up.type, a.up.row_bytes)));
                use_fast = use_gu_cu || use_lds;
            }
        } else {
            use_fast = moe_fast(l, a);
        }
        if (use_fast && q4f_quantised(ty) &&
            !has_q8_scratch(l.dev, (uint64_t) q4_xq_row_floats(w.n_in, fast_prec(l)) * (uint64_t) a.T)) {
            use_fast  = false;
            use_gu_cu = false;
        }
        if (!use_fast) {
            if (decmm_ && l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 && q4g_moef_q4k_up_supported(a)) {
                q4g_moef_q4k_up(s, a);
                return;
            }
#if defined(Q4_GPU_CUDA)
            if (smem_tiled_decode(l.dev) && decmm_ && l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 &&
                q4g_moef_iq4xs_up_supported(a)) {
                q4g_moef_iq4xs_up(s, a);
                return;
            }
#endif
            q4g_moe_up(s, a);
            return;
        }
        const int      P   = fast_prec(l);
        q4a_moevf      g   = moe_args(a, w);
        g.x                = a.cur;
        g.ldx              = a.ldx;
        ScratchPin     q8_pin;
        if (q4f_quantised(ty)) {  // the tokens' rows as codes once (both passes read them)
            const int64_t ldq = q4_xq_row_floats(w.n_in, P);
            q8_pin            = pin_q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            float *       qx  = q8_pin.ptr;
            q4a_mm        mm{};
            mm.w   = w;
            mm.x   = a.cur;
            mm.ldx = a.ldx;
            mm.y   = qx;
            mm.ldy = (int32_t) ldq;
            mm.T   = a.T;
            q4g_quant_fast(s, mm, P);
            g.x   = qx;
            g.ldx = (int32_t) ldq;
        }
        g.y   = a.act;  // the gate rows at act[slot][0 .. n_ff), the up rows at act[slot][n_ff .. 2 * n_ff)
        g.ldy = a.lda;
        if (use_gu_cu || (!mr && decmm_ && a.up.type == a.gate.type && a.up.row_bytes == a.gate.row_bytes &&
                          q4g_moef_gu_supported(ty, w.row_bytes, extra_moef_iq(l.dev)))) {
            q4g_moef_gu_swiglu(s, g, a.up, P);
            return;
        }
        q4g_moevf_rows(s, g, P);
        if (!mr) {
            g.mm.w = a.up;
            g.y    = a.act + a.n_ff;
            q4g_moevf_rows(s, g, P);
        }
        q4a_elem e{};  // act[slot][r] = silu(gate) * up, in place over the gate rows
        e.op   = q4_elem_swiglu;
        e.a    = a.act;
        e.lda  = a.lda;
        e.b    = a.act + a.n_ff;
        e.ldb  = a.lda;
        e.y    = a.act;
        e.ldy  = a.lda;
        e.rows = a.T * a.k0;
        e.n    = a.n_ff;
        q4g_elem(s, e);
    }

    void moe_down(const q4_launch & l, const q4a_moe & a) override {
        note_x_write(l.dev);
        pf_span            pf(*this, l, PF_MOE_DOWN, a.T > 8);
        const q4g_stream_t s = st(l);
        if (a.down.type == q4::T_FITQ) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            flush_deferred_moe_x(l);
#endif
            const bool          use_fast = fitq_fast_ && l.mode.fast;
            const q4_gpu_caps   gc       = gpu_caps(l.dev);
            const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
            auto                fq_pin   = pin_fitq_buf(l.dev, min_f);
            fitq_sk_guard       fguard(*this, l.dev);
            q4g_fitq_moe_down(s, a, fq_pin.ptr, fq_pin.cap, &gc, use_fast);
            fguard.commit();
            return;
        }
        if (a.act == nullptr && a.lane != nullptr && a.out != nullptr && a.sel != nullptr && a.wts != nullptr &&
            a.T > 0 && a.k0 > 0 && a.k_il > 0 && a.n_embd > 0 && a.ldlane >= a.n_embd) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            flush_deferred_moe_x(l);
#endif
            q4a_moe_pf_epi cp{};
            cp.x        = a.lane;
            cp.wts      = a.wts;
            cp.sh       = a.sh;
            cp.sel      = a.sel;
            cp.experts  = a.down.experts;
            cp.out      = a.out;
            cp.T        = a.T;
            cp.k0       = a.k0;
            cp.k_il     = a.k_il;
            cp.n_out    = a.n_embd;
            cp.ldx      = a.ldlane;
            cp.ldo      = a.ldo;
            cp.lwt      = a.lwt;
            cp.lsel     = a.lsel;
            cp.ldsh     = a.ldh;
            cp.n_expert = a.n_expert;
            q4g_moe_pf_combine(s, cp);
            return;
        }
        const bool lane_only = (a.out == nullptr && a.lane != nullptr && a.ldlane >= a.down.n_out);
        if (l.mode.prompt_fast && !l.mode.verify_window && l.mode.fast && a.T > 8 && a.k0 > 0 && a.k_il == a.k0 &&
            a.n_expert > 0 && a.sel != nullptr && a.act != nullptr && (a.out != nullptr || lane_only) &&
            (a.wts != nullptr || lane_only) && moe_pf_w_ok(a.down)) {
            moe_pf_run_down(l, a.down, a.act, a.lda, a.sel, a.lsel, a.wts, a.lwt, nullptr, a.sh, a.ldh, a.lane,
                            a.ldlane, a.out, a.ldo, a.T, a.k0, a.k_il, a.n_expert, true, lane_only);
            return;
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
#endif
        bool               use_fast    = false;
        bool               use_down_cu = false;
        if (moe_wide_) {
            if (moe_fast_base(l, a)) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
                use_down_cu = decmm_ && q4g_moef_down_cu_supported(a.down.type, a.down.row_bytes, true);
#endif
                use_fast = use_down_cu || q4g_moevf_supported(a.down.type, a.down.row_bytes);
            }
        } else {
            use_fast = moe_fast(l, a);
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
            use_down_cu = use_fast && decmm_ && q4g_moef_down_cu_supported(a.down.type, a.down.row_bytes, false);
#endif
        }
        if (use_fast && q4f_quantised(a.down.type) &&
            !has_q8_scratch(l.dev, (uint64_t) q4_xq_row_floats(a.down.n_in, fast_prec(l)) * (uint64_t) (a.T * a.k0))) {
            use_fast    = false;
            use_down_cu = false;
        }
        if (!use_fast) {
            if (decmm_ && l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 && q4g_moef_q4k_down_supported(a)) {
                q4g_moef_q4k_down(s, a);
                return;
            }
            q4g_moe_down(s, a);
            return;
        }
        const int     P   = fast_prec(l);
        const int64_t ldq = q4_xq_row_floats(a.down.n_in, P);
        ScratchPin    q8_pin;
        float *       qa  = nullptr;
        if (q4f_quantised(a.down.type)) {  // the slots' act rows as codes; a float type reads them as they are
            q8_pin = pin_q8_buf(l.dev, (uint64_t) ldq * (uint64_t) (a.T * a.k0));
            qa     = q8_pin.ptr;
            q4a_mm mm{};
            mm.w   = a.down;
            mm.x   = a.act;
            mm.ldx = a.lda;
            mm.y   = qa;
            mm.ldy = (int32_t) ldq;
            mm.T   = a.T * a.k0;
            q4g_quant_fast(s, mm, P);
        }
        q4a_moevf g = moe_args(a, a.down);
        const float * const src_base = qa != nullptr ? qa : a.act;
        g.ldq       = (int32_t) (qa != nullptr ? ldq : a.lda);
        g.lwt       = a.lwt;
        g.ldy       = a.ldo;
        g.ldsh      = a.ldh;
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        const bool can_fast_t16 =
            !use_down_cu && a.down.type == q4::T_Q4_0 && (a.down.n_in & 31) == 0 &&
            a.T >= 1 && a.T <= 16 && a.k_il > 0 && a.k_il <= a.k0 && a.lsel == a.k0;
#else
        const bool can_fast_t16 = false;
#endif
        if (can_fast_t16) {
            g.mm.T = a.T;
            g.sel  = a.sel;
            g.src  = src_base;
            g.wts  = a.wts;
            g.y    = a.out;
            g.sh   = a.sh;
            g.lane = a.lane;
            q4g_moevf_down(s, g, P);
            return;
        }
        for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
            const int32_t tc = (a.T - t0 < 8) ? (a.T - t0) : 8;
            g.mm.T           = tc;
            g.sel            = a.sel + (size_t) t0 * (size_t) a.lsel;
            g.src            = src_base + (size_t) t0 * (size_t) a.k0 * (size_t) g.ldq;
            g.wts            = a.wts + (size_t) t0 * (size_t) a.lwt;
            g.y              = a.out + (size_t) t0 * (size_t) a.ldo;
            g.sh             = a.sh != nullptr ? (a.sh + (size_t) t0 * (size_t) a.ldh) : nullptr;
            g.lane           = a.lane != nullptr ? (a.lane + (size_t) t0 * (size_t) a.k0 * (size_t) a.ldlane) : nullptr;
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
            if (use_down_cu) {
                q4g_moef_down_cu(s, g, P);
                continue;
            }
#endif
            q4g_moevf_down(s, g, P);
        }
    }

    void attn_prep(const q4_launch & l, const q4a_attn_prep & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_ATTN_PREP, a.seq.T_cap > 8);
        if (q4k_packed(a.kv)) {
            q4g_attn_prep(st(l), a);
            return;
        }
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
        if (attnfast_ && l.mode.any_fast && gpu_caps(l.dev).warp == 32 &&
            q4g_attn_prep_fast_supported(a)) {
            q4g_attn_prep_fast(st(l), a);
            return;
        }
#endif
        q4g_attn_prep(st(l), a);
    }
    void qsa_pool(const q4_launch & l, const q4a_qsa & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_QSA_POOL, a.pool.seq.T_cap > 8);
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
        if (attnfast_ && l.mode.any_fast && gpu_caps(l.dev).warp == 32 &&
            q4g_qsa_pool_fast_supported(a.pool)) {
            q4g_qsa_pool_fast(st(l), a.pool, a.pools_cap);
            return;
        }
#endif
        q4g_qsa_pool(st(l), a.pool, a.pools_cap);
    }
    void qsa_score(const q4_launch & l, const q4a_qsa & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_QSA_SEL, a.sel.seq.T_cap > 8);
        const bool qsa_tc_base =
            l.mode.prompt_fast && gemmtc_ && a.sel.seq.T_cap > 8 && q4g_qsa_tc_supported(a.sel, false);
        const bool qsa_tc_k2 = !qsa_tc_base && l.mode.prompt_fast && gemmtc_ && l.mode.kernels2 &&
                               a.sel.seq.T_cap > 8 && q4g_qsa_tc_supported(a.sel, true);
        if (qsa_tc_base || qsa_tc_k2) {
            if (qsa_tc_k2) {
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            }
            const uint64_t need_f = (uint64_t) a.sel.seq.T_cap * (uint64_t) a.sel.ld_score;
            const uint64_t req_w  = std::min<uint64_t>(need_f * 2u, 32ULL << 20);
            const q4g_tc_bufs & tb = tc_buf(l.dev, req_w, 0, 0, 0, 0, false);
            const int           ta_buf = (int) ((tb.cap_w16 / 2u) / (uint64_t) a.sel.ld_score);
            if (ta_buf >= q4a_attn_ta) {
                q4g_qsa_select_pf(st(l), a.sel, a.max_pools, reinterpret_cast<float *>(tb.w16), ta_buf);
                return;
            }
            q4g_qsa_select_pf(st(l), a.sel, a.max_pools, nullptr, 0);
            return;
        }
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
        if (attnfast_ && l.mode.any_fast && q4g_qsa_score_fast_supported(a.sel)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_p4_qsa_score_dec(st(l), a.sel, a.max_pools)) {
                return;
            }
#endif
            q4g_qsa_score_fast(st(l), a.sel, a.max_pools, gpu_caps(l.dev).n_cu);
            return;
        }
#endif
        q4g_qsa_select(st(l), a.sel, a.max_pools);
    }
    void attn(const q4_launch & l, const q4a_attn & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_ATTN, a.seq.T_cap > 8);
        if (q4k_packed(a.kv)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (l.mode.prompt_fast && gemmtc_ && l.mode.kernels2 && a.seq.T_cap >= 64 &&
                a.kp == 4 && q4g_attn_pf_supported(a, true)) {
                const uint64_t words = 2ull * a.kv.nkv * Q4_ATTNPF_HD;
                const uint64_t want = std::min<uint64_t>(words * a.kv.n_ctx + 64, 16ull << 20);
                const auto & tb = tc_buf(l.dev, want, 0, 0, 0, 0, false);
                if (tb.w16 && tb.cap_w16 >= want &&
                    q4g_attn_pf_packed(st(l), a, tb.w16, (int) ((want - 64) / words))) return;
            }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (l.mode.prompt_fast && gemmtc_ && a.seq.T_cap >= 64 &&
                a.kp == 4 && q4g_attn_pf_supported(a, l.mode.kernels2)) {
                const uint64_t words = 2ull * a.kv.nkv * Q4_ATTNPF_HD;
                const uint64_t want = std::min<uint64_t>(words * a.kv.n_ctx + 64, 16ull << 20);
                const auto & tb = tc_buf(l.dev, want, 0, 0, 0, 0, false);
                if (tb.w16 && tb.cap_w16 >= want &&
                    q4g_attn_pf_packed(st(l), a, tb.w16, (int) ((want - 64) / words))) return;
            }
#endif
            q4g_attn(st(l), a);
            return;
        }
        if (attnfast_ && l.mode.any_fast && q4g_attn_fast_supported(a)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_p4_attn_dec(st(l), a)) {
                return;
            }
#endif
            q4g_attn_fast(st(l), a);
            return;
        }
        if (l.mode.prompt_fast && gemmtc_ && q4g_attn_pf_supported(a, l.mode.kernels2)) {
            uint16_t * kv_f16   = nullptr;
            int32_t    kv_cells = 0;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if ((a.kv.kv_type == q4a_kv_q8_0 || a.kv.kv_type == q4a_kv_f16) && a.seq.T_cap >= 64 && a.kv.nkv > 0 &&
                a.kv.hd == Q4_ATTNPF_HD) {
                const uint64_t per_cell = 2ull * (uint64_t) a.kv.nkv * (uint64_t) Q4_ATTNPF_HD;
                const uint64_t max_w    = 16ull << 20;  // <= 32 MiB shared with gdn_wy_tc scratch
                const uint64_t want_w   = std::min<uint64_t>((uint64_t) a.kv.n_ctx * per_cell, max_w);
                const q4g_tc_bufs & tb  = tc_buf(l.dev, want_w, 0, 0, 0, 0, false);
                if (tb.w16 != nullptr && tb.cap_w16 >= per_cell) {
                    kv_f16   = tb.w16;
                    kv_cells = (int32_t) std::min<uint64_t>(tb.cap_w16 / per_cell, (uint64_t) a.kv.n_ctx);
                }
            }
#endif
            if (l.mode.kernels2 && a.kv.kv_type != q4a_kv_f32) {
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if (a.kv.kv_type == q4a_kv_q8_0 && a.seq.T_cap >= 64 && a.kv.nkv > 0 && a.kv.hd == Q4_ATTNPF_HD) {
                    const uint64_t per_cell = 2ull * (uint64_t) a.kv.nkv * (uint64_t) Q4_ATTNPF_HD;
                    const uint64_t max_w    = 16ull << 20;  // <= 32 MiB shared with gdn_wy_tc scratch
                    const uint64_t want_w   = std::min<uint64_t>((uint64_t) a.kv.n_ctx * per_cell, max_w);
                    const q4g_tc_bufs & tb  = tc_buf(l.dev, want_w, 0, 0, 0, 0, false);
                    if (tb.w16 != nullptr && tb.cap_w16 >= per_cell) {
                        kv_f16   = tb.w16;
                        kv_cells = (int32_t) std::min<uint64_t>(tb.cap_w16 / per_cell, (uint64_t) a.kv.n_ctx);
                    }
                }
#endif
            }
            q4g_attn_pf(st(l), a, l.mode.kernels2, kv_f16, kv_cells, gpu_caps(l.dev).n_cu);
            return;
        }
        q4g_attn(st(l), a);
    }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        ensure_hc_xn_materialized(l);
        ensure_res_f32(l);
#endif
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_PLE, a.seq.T_cap > 8);
        q4g_ple_gate(st(l), a);
    }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        ensure_hc_xn_materialized(l);
        ensure_res_f32(l);
#endif
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_PLE, a.seq.T_cap > 8);
        q4g_ple_conv(st(l), a);
    }
    void norm_rope_ext(const q4_launch & l, const maya_norm_rope_desc & a) override {
        note_x_write(l.dev);
        q4g_norm_rope_ext(st(l), a);
    }
    void epilogue_ext(const q4_launch & l, const maya_epilogue_desc & a) override {
        note_x_write(l.dev);
        q4g_epilogue_ext(st(l), a);
    }
    void kda_ext(const q4_launch & l, const maya_kda_desc & a) override {
        note_x_write(l.dev);
        q4g_kda_ext(st(l), a);
    }
    void mla_ext(const q4_launch & l, const maya_mla_desc & a) override {
        note_x_write(l.dev);
        q4g_mla_ext(st(l), a);
    }
    void msa_ext(const q4_launch & l, const maya_msa_desc & a) override {
        note_x_write(l.dev);
        q4g_msa_ext(st(l), a);
    }
    void swa_ext(const q4_launch & l, const maya_swa_desc & a) override {
        note_x_write(l.dev);
        q4g_swa_ext(st(l), a);
    }
    void hc_stream_ext(const q4_launch & l, const maya_hc_stream_desc & a) override {
        note_x_write(l.dev);
        q4g_hc_stream_ext(st(l), a);
    }
    void kv_step_ext(const q4_launch & l, const maya_kv_step_desc & a) override {
        note_x_write(l.dev);
        q4g_kv_step_ext(st(l), a);
    }
    void ik2_ext(const q4_launch & l, const q4a_ik2 & a) override {
        note_x_write(l.dev);
        if ((a.op == q4_ik2_sigmoid_router || a.op == q4_ik2_cape_pool || a.op == q4_ik2_case_skip ||
             a.op == q4_ik2_profimoe) &&
            a.sel_out != nullptr && a.n_expert > 0) {
            tls().ik2_sel_ptr = a.sel_out;
            tls().ik2_sel_ne  = a.n_expert;
        }
#if !defined(Q4_GPU_EMU)
        if (a.op == q4_ik2_cape_pool) {
            maya::v1243::ik2_cape_pool_route(runtime_id(l.dev), stream(l), a.x, a.y_in,
                                             reinterpret_cast<uint32_t *>(a.aux_out), a.sel_out, a.wts_out,
                                             a.route_scale, a.T, a.n_expert, a.k_used, a.extent);
            return;
        }
        if (a.op == q4_ik2_case_skip) {
            maya::v1243::ik2_case_skip_route(runtime_id(l.dev), stream(l), a.x, a.y_in, a.w,
                                             a.sel_out, a.wts_out, reinterpret_cast<uint32_t *>(a.aux_out),
                                             a.route_scale, a.n_expert, a.k_used, a.mode);
            return;
        }
        if (a.op == q4_ik2_profimoe) {
            maya::v1243::ik2_profimoe_route(runtime_id(l.dev), stream(l), a.x, a.y_in, a.w,
                                            a.sel_out, a.wts_out, reinterpret_cast<uint32_t *>(a.aux_out),
                                            a.route_scale, a.n_expert, a.k_used, a.mode);
            return;
        }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
        if (a.op == q4_ik2_exl3_gemm) {
            maya::exl3::gpu_gemm(runtime_id(l.dev), stream(l), a.raw_u8, a.x, a.out,
                                 (uint32_t) a.T, (uint32_t) a.E, (uint32_t) a.D, a.bits_x2, a.mode != 0);
            return;
        }
        if (a.op == q4_ik2_exl3_dequant) {
            maya::exl3::gpu_dequant(runtime_id(l.dev), stream(l), a.raw_u8, a.out,
                                    (uint32_t) a.E, (uint32_t) a.D, a.bits_x2);
            return;
        }
        if (a.op == q4_ik2_exl3_trellis_gemm) {
            maya::exl3_ik2::gpu_trellis_gemm(runtime_id(l.dev), stream(l), a.raw_u8, a.x, a.out,
                                             (uint32_t) a.T, (uint32_t) a.E, (uint32_t) a.D,
                                             a.bits_x2, a.codebook, a.route_scale);
            return;
        }
        if (a.op == q4_ik2_exl3_trellis_dequant) {
            maya::exl3_ik2::gpu_trellis_dequant(runtime_id(l.dev), stream(l), a.raw_u8, a.out,
                                                (uint32_t) a.E, (uint32_t) a.D,
                                                a.bits_x2, a.codebook, a.route_scale);
            return;
        }
        if (a.op == q4_ik2_exl3_had_rot) {
            maya::exl3_ik2::gpu_had_rot(runtime_id(l.dev), stream(l), a.x, a.w, a.out,
                                        (uint32_t) a.T, (uint32_t) a.D, (uint32_t) a.extent,
                                        a.mode != 0, a.route_scale);
            return;
        }
        if (a.op == q4_ik2_exl3_situ_act) {
            maya::exl3_ik2::gpu_situ_act(runtime_id(l.dev), stream(l), a.x, a.y_in, a.out,
                                         (uint32_t) a.T, (uint32_t) a.n_ff, a.gate_cap, a.up_cap);
            return;
        }
        if (a.op == q4_ik2_exl3_weighted_add) {
            maya::exl3_ik2::gpu_weighted_add(runtime_id(l.dev), stream(l), a.x, a.out,
                                             (uint32_t) a.T, (uint32_t) a.E, a.route_scale);
            return;
        }
#endif
        if (l.mode.prompt_fast && !l.mode.verify_window && a.fast_moe != 0 && a.T > 8 && a.k_used > 0) {
            const int32_t ne = (a.n_expert > 0) ? a.n_expert : ((a.sel != nullptr && a.sel == tls().ik2_sel_ptr) ? tls().ik2_sel_ne : 0);
            if (ne > 0 && a.op == q4_ik2_moe_up && a.x != nullptr && a.sel != nullptr && a.out != nullptr &&
                a.n_ff > 0 && a.E > 0) {
                const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
                if (merged ? (moe_pf_w_ok(a.w_gu) && a.w_gu.n_in == a.E && a.w_gu.n_out == 2 * a.n_ff)
                           : (moe_pf_w_ok(a.w_g) && moe_pf_w_ok(a.w_u) && a.w_g.n_in == a.E && a.w_u.n_in == a.E &&
                              a.w_g.n_out == a.n_ff && a.w_u.n_out == a.n_ff)) {
                    moe_pf_run_ik2_up(l, a, ne, merged);
                    return;
                }
            }
            if (ne > 0 && a.op == q4_ik2_moe_down && a.taps == 0 && a.add_mode == 0 && a.x != nullptr &&
                a.sel != nullptr && a.wts != nullptr && a.out != nullptr && a.n_ff > 0 && a.E > 0 &&
                moe_pf_w_ok(a.w_d) && a.w_d.n_in == a.n_ff && a.w_d.n_out == a.E) {
                moe_pf_run_down(l, a.w_d, a.x, a.n_ff, a.sel, a.k_used, a.wts, a.k_used, a.scale_d, nullptr, 0,
                                nullptr, 0, a.out, a.E, a.T, a.k_used, a.k_used, ne, false);
                return;
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
#endif
        q4g_ik2_ext(st(l), a, l.mode.fast != 0);
    }
    void nc_ext(const q4_launch & l, const q4a_nc & a) override {
        note_x_write(l.dev);
#if !defined(Q4_GPU_EMU)
        if (a.op == q4_nc_seal4_pack) {
            maya::v1243::nc_seal4_pack(runtime_id(l.dev), stream(l), a.x, reinterpret_cast<uint8_t *>(a.out),
                                       a.T, a.D);
            return;
        }
        if (a.op == q4_nc_seal4_unpack) {
            maya::v1243::nc_seal4_unpack(runtime_id(l.dev), stream(l), reinterpret_cast<const uint8_t *>(a.x),
                                         a.out, a.T, a.D);
            return;
        }
        if (a.op == q4_nc_seal4_dot) {
            maya::v1243::nc_seal4_dot(runtime_id(l.dev), stream(l), a.x, reinterpret_cast<const uint8_t *>(a.x2),
                                      a.scores, a.attn_scale, a.kv_cap, a.D);
            return;
        }
        if (a.op == q4_nc_q8_float_gemv) {
            maya::v1243::nc_q8_float_gemv(runtime_id(l.dev), stream(l), reinterpret_cast<const uint8_t *>(a.w),
                                          a.x, a.out, a.T, a.E, a.D);
            return;
        }
        if (a.op == q4_nc_dhead_put_q8) {
            maya::v1243::nc_dhead_put_q8(runtime_id(l.dev), stream(l), reinterpret_cast<const uint8_t *>(a.w),
                                         a.sel_idx, reinterpret_cast<uint16_t *>(a.out), a.E, a.D);
            return;
        }
#endif
        if (l.mode.prompt_fast && !l.mode.verify_window && a.mode != 2 && (a.mode == 1 || l.mode.fast) && a.T > 8 &&
            a.top_k > 0 && a.n_expert > 0) {
            if (a.op == q4_nc_moe_w1_sqrelu && a.x != nullptr && a.sel_idx != nullptr && a.out != nullptr &&
                moe_pf_w_ok(a.w_d)) {
                moe_pf_run_nc_w1(l, a);
                return;
            }
            if (a.op == q4_nc_moe_w2_accum && a.x != nullptr && a.sel_idx != nullptr && a.scores != nullptr &&
                a.out != nullptr && moe_pf_w_ok(a.w_d)) {
                moe_pf_run_down(l, a.w_d, a.x, a.w_d.n_in, a.sel_idx, a.top_k, a.scores, a.top_k, nullptr, nullptr, 0,
                                nullptr, 0, a.out, a.w_d.n_out, a.T, a.top_k, a.top_k, a.n_expert, true);
                return;
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
#endif
        q4a_nc ar = a;
        if ((ar.op == q4_nc_moe_w1_sqrelu || ar.op == q4_nc_moe_w2_accum) && ar.mode == 0 && l.mode.fast) {
            ar.mode = 1;
        }
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if (ar.op == q4_nc_gdp_step && !repeatable_ && !l.mode.verify_window && nc_gdp_wy_ &&
            ar.T >= 32 && ar.H > 0 && ar.D == 128 && ar.VD == 64 && ar.HH == 3 &&
            ar.x != nullptr && ar.x2 != nullptr && ar.x3 != nullptr && ar.x4 != nullptr &&
            ar.x5 != nullptr && ar.x6 != nullptr && ar.x7 != nullptr && ar.state != nullptr && ar.out != nullptr) {
            const uint64_t need_wy = q4k_nc_gdp_wy_scratch_floats(ar.T, ar.H);
            float * const  wy_buf  = nc_gdp_wy_buf(l.dev, need_wy);
            q4g_nc_gdp_wy(st(l), ar, wy_buf, need_wy);
            return;
        }
        if (ar.op == q4_nc_dsa_attn && !repeatable_ && !l.mode.verify_window && nc_dsa_pf_ &&
            ar.mode == 0 && ar.d_pos == nullptr && ar.T >= 16 && ar.H > 0 && ar.KVH > 0 &&
            (ar.D == 128 || ar.D == 256) &&
            ar.x != nullptr && ar.state != nullptr && ar.state2 != nullptr && ar.out != nullptr &&
            (ar.sel_idx == nullptr || ar.top_k <= 0 || ar.pos0 + 16 <= ar.top_k)) {
            q4g_nc_dsa_attn_pf(st(l), ar);
            return;
        }
        if (ar.op == q4_nc_moe_w2_accum && ar.mode == 1 && ar.T >= 1 && ar.T <= 8 && ar.top_k >= 2 &&
            (ar.w_d.n_in & 31) == 0 && ar.w_d.n_in >= 512 && ar.w_d.n_in <= 8192 && ar.w_d.n_out > 0) {
            const uint64_t per_tok =
                (uint64_t) ar.top_k * (q4k_nc_w2_par_qrow_floats(ar.w_d.n_in) + (uint64_t) ar.w_d.n_out);
            if (per_tok > 0u && has_q8_scratch(l.dev, per_tok)) {
                auto q8_pin = pin_q8_buf(l.dev, per_tok);
                q4g_nc_ext(st(l), ar, q8_pin.ptr, q8_pin.cap);
                return;
            }
        }
#endif
        q4g_nc_ext(st(l), ar);
    }
    void glm53_ext(const q4_launch & l, const q4a_glm53 & a) override {
        note_x_write(l.dev);
        if (l.mode.prompt_fast && !l.mode.verify_window && a.mode == 1 && a.T > 8 && a.top_k > 0 && a.n_expert > 0 &&
            a.x != nullptr && a.sel_idx != nullptr && a.out != nullptr) {
            if (a.op == q4_glm53_moe_gu_clamp) {
                const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
                if (fused ? (moe_pf_w_ok(a.w_g) && (a.w_g.n_out & 1) == 0)
                          : (moe_pf_w_ok(a.w_g) && moe_pf_w_ok(a.w_u) && a.w_g.n_in == a.w_u.n_in &&
                             a.w_g.n_out == a.w_u.n_out)) {
                    moe_pf_run_gu_clamp(l, a.w_g, a.w_u, fused, a.x, a.sel_idx, a.out, a.T, a.top_k, a.n_expert,
                                        a.clamp_limit);
                    return;
                }
            }
            if (a.op == q4_glm53_moe_proj && moe_pf_w_ok(a.w_g)) {
                moe_pf_run_proj(l, a.w_g, a.x, a.sel_idx, a.out, a.T, a.top_k, a.n_expert);
                return;
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
#endif
        q4g_glm53_ext(st(l), a);
    }
    void ds4_ext(const q4_launch & l, const q4a_ds4 & a) override {
        note_x_write(l.dev);
#if !defined(Q4_GPU_EMU)
        if (a.op == q4_ds4_mxfp4_down_r2) {
            maya::v1243::ds4_mx_down_rows2(runtime_id(l.dev), stream(l),
                                           reinterpret_cast<const uint8_t * const *>(a.w),
                                           a.x, a.x2, a.out, a.T, a.top_k, a.E, a.D);
            return;
        }
        if (a.op == q4_ds4_sdot4_indexer) {
            maya::v1243::ds4_index_sdot4(runtime_id(l.dev), stream(l),
                                         reinterpret_cast<const int8_t *>(a.raw_u8), a.x, a.w,
                                         reinterpret_cast<const int8_t *>(a.w2), a.x2, a.scores,
                                         a.IH, a.ID, a.n_keys);
            return;
        }
        if (a.op == q4_ds4_exl3_gemm) {
            maya::exl3::gpu_gemm(runtime_id(l.dev), stream(l), a.raw_u8, a.x, a.out,
                                 (uint32_t) a.T, (uint32_t) a.E, (uint32_t) a.D, (uint32_t) a.kv_fmt,
                                 a.mode != 0);
            return;
        }
        if (a.op == q4_ds4_exl3_dequant) {
            maya::exl3::gpu_dequant(runtime_id(l.dev), stream(l), a.raw_u8, a.out,
                                    (uint32_t) a.E, (uint32_t) a.D, (uint32_t) a.kv_fmt);
            return;
        }
        if (a.op == q4_ds4_exl3_trellis_had128) {
            maya::exl3::gpu_trellis_had128(runtime_id(l.dev), stream(l), a.x, (uint32_t) a.exl3_ldx,
                                           a.exl3_scales, a.out, (uint32_t) a.exl3_ldy,
                                           (uint32_t) a.T, (uint32_t) a.E, (uint32_t) a.mode, a.route_scale);
            return;
        }
        if (a.op == q4_ds4_exl3_trellis_mm) {
            maya::exl3::gpu_trellis_mm(runtime_id(l.dev), stream(l), a.raw_u8, a.x, a.out,
                                       (uint32_t) a.T, (uint32_t) a.D, (uint32_t) a.E,
                                       (uint32_t) a.kv_fmt, (uint32_t) a.mode);
            return;
        }
        if (a.op == q4_ds4_exl3_trellis_moe_t1) {
            if (!a.exl3_moe_batch) throw q4::error("ds4_ext: exl3_trellis_moe_t1 missing batch descriptor");
            maya::exl3::gpu_trellis_moe_t1(runtime_id(l.dev), stream(l),
                                           *static_cast<const maya::exl3::Exl3MoeT1Batch *>(a.exl3_moe_batch));
            return;
        }
#endif
        if (l.mode.prompt_fast && !l.mode.verify_window && a.mode == 1 && a.T > 8 && a.top_k > 0 && a.n_expert > 0 &&
            a.x != nullptr && a.sel_in != nullptr && a.out != nullptr) {
            if (a.op == q4_ds4_moe_gu_clamp) {
                const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
                if (fused ? (moe_pf_w_ok(a.w_g) && (a.w_g.n_out & 1) == 0)
                          : (moe_pf_w_ok(a.w_g) && moe_pf_w_ok(a.w_u) && a.w_g.n_in == a.w_u.n_in &&
                             a.w_g.n_out == a.w_u.n_out)) {
                    moe_pf_run_gu_clamp(l, a.w_g, a.w_u, fused, a.x, a.sel_in, a.out, a.T, a.top_k, a.n_expert,
                                        a.swiglu_lim);
                    return;
                }
            }
            if (a.op == q4_ds4_moe_proj && moe_pf_w_ok(a.w_g)) {
                (void) q4g_ds4_validate_moe_proj(a);
                check_ds4_moe_proj_backing(l, a);
                moe_pf_run_proj(l, a.w_g, a.x, a.sel_in, a.out, a.T, a.top_k, a.n_expert);
                return;
            }
            if (a.op == q4_ds4_moe_down && a.scores != nullptr && moe_pf_w_ok(a.w_g)) {
                moe_pf_run_down(l, a.w_g, a.x, a.w_g.n_in, a.sel_in, a.top_k, a.scores, a.top_k, nullptr, a.x2,
                                a.w_g.n_out, nullptr, 0, a.out, a.w_g.n_out, a.T, a.top_k, a.top_k, a.n_expert, true);
                return;
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
#endif
        q4a_ds4 an = a;
        if (a.op == q4_ds4_moe_proj) {
            an.E = q4g_ds4_validate_moe_proj(a);
            check_ds4_moe_proj_backing(l, an);
        }
        const q4g_stream_t s = st(l);
        const bool is_ds4_woa_q6k = (an.op == q4_ds4_moe_proj && an.mode == 2 && an.w_g.type == q4::T_Q6_K);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (is_ds4_woa_q6k && l.mode.fast != 0) {
            const q4_gpu_caps & gc = gpu_caps(l.dev);
            const bool          arch_ok = gc.is_rdna_wmma && gc.warp == 32;
            uint64_t            need_q8_f = 0ull, need_q8_b = 0ull;
            uint64_t            q8_avail_b = 0ull;
            const bool          q8_unit_ok =
                maya::rdna_h41i::ds4_woa_q6k_q8_scratch_bytes(an.T, an.top_k, an.w_g.n_in, need_q8_f, need_q8_b) &&
                an.out2 != nullptr && an.n_vec > 0 && static_cast<uint64_t>(an.n_vec) >= need_q8_f &&
                (!tracked_backing_bytes(an.out2, q8_avail_b) || q8_avail_b >= need_q8_b);
            const size_t        q8_cap = q8_unit_ok ? static_cast<size_t>(an.n_vec) : 0u;
            if (maya::rdna_h41i::try_ds4_woa_q6k_rdna(reinterpret_cast<void *>(s), arch_ok, true, an.w_g, an.x,
                                                      an.out2, q8_cap, an.out, an.top_k, an.w_g.n_out, an.T, an.E)) {
                return;
            }
        }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (an.op == q4_ds4_moe_down && an.mode == 1 && an.T >= 1 && an.T <= 16 && an.top_k >= 2 &&
            (an.w_g.n_in & 31) == 0 && an.w_g.n_in <= 8192 && an.w_g.n_out > 0) {
            const uint64_t per_tok =
                (uint64_t) an.top_k * (q4k_ds4_down_par_qrow_floats(an.w_g.n_in) + (uint64_t) an.w_g.n_out);
            const uint64_t want_all = per_tok * (uint64_t) an.T;
            const uint64_t req_f    = (want_all > 0u && has_q8_scratch(l.dev, want_all)) ? want_all : per_tok;
            if (per_tok > 0u && has_q8_scratch(l.dev, req_f)) {
                auto q8_pin = pin_q8_buf(l.dev, req_f);
                q4g_ds4_ext(s, an, q8_pin.ptr, q8_pin.cap);
                return;
            }
        }
#endif
        q4g_ds4_ext(s, an);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (is_ds4_woa_q6k) {
            maya::rdna_h41i::ds4_woa_record_fallback();
        }
#else
        (void) is_ds4_woa_q6k;
#endif
    }
    void hy4_ext(const q4_launch & l, const q4a_hy4 & a) override {
        note_x_write(l.dev);
#if !defined(Q4_GPU_EMU)
        if (a.op == q4_hy4_row_top_2stage) {
            maya::v1243::hy4_row_top_2stage(runtime_id(l.dev), stream(l), a.x, a.T, a.E,
                                            (uint32_t) (a.ldx_h > 0 ? a.ldx_h : a.E), a.pos0, a.sel_idx, a.out);
            return;
        }
        if (a.op == q4_hy4_light_lpr16) {
            maya::v1243::hy4_light_lpr16_q8(runtime_id(l.dev), stream(l),
                                            reinterpret_cast<const uint8_t * const *>(a.w),
                                            a.x, a.out, a.x2, a.n_expert, a.E, a.KL);
            return;
        }
        if (a.op == q4_hy4_mla_prompt_f16) {
            maya::h7::mla_prompt_f16(runtime_id(l.dev), stream(l),
                                     reinterpret_cast<const uint16_t *>(a.x),
                                     reinterpret_cast<const uint16_t *>(a.x2),
                                     reinterpret_cast<const uint16_t *>(a.x3),
                                     a.out, a.attn_scale, (uint32_t) a.T, (uint32_t) a.H,
                                     (uint32_t) a.KM, (uint32_t) a.KL,
                                     (uint32_t) (a.ldx_h > 0 ? a.ldx_h : a.KM),
                                     (uint32_t) (a.ldy_h > 0 ? a.ldy_h : a.KL));
            return;
        }
        if (a.op == q4_hy4_mxfp4_prefill) {
#    if defined(Q4_GPU_CUDA)
            if (a.T > 0 && a.E > 0 && a.KL > 0) {
                moe_x_before_rw(l, a.x, (size_t) a.T * (size_t) a.KL * sizeof(float), nullptr, 0,
                                a.out, (size_t) a.T * (size_t) a.E * sizeof(float), true);
            }
#    endif
            bool try_sm120a = false;
#    if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            try_sm120a = (a.mode != 0) && sm120a_native_allowed(l, a.T, false);
#    endif
            maya::h7::mxfp4_prefill_gemm(runtime_id(l.dev), stream(l), a.raw_u8, a.x, a.out,
                                         (uint32_t) a.T, (uint32_t) a.E, (uint32_t) a.KL, try_sm120a);
            return;
        }
#endif
        if (a.op == q4_hy4_moe_route && (size_t) l.dev < moe_pf_.size()) {
            moe_pf_[(size_t) l.dev].bucket_valid = false;
        }
        if (a.op == q4_hy4_moe_gu_clamp) {
            q4g_hy4_validate_moe_gu_clamp(a);
            check_hy4_moe_gu_clamp_backing(l, a);
        } else if (a.op == q4_hy4_head_mm) {
            q4g_hy4_validate_head_mm(a);
            check_hy4_head_mm_backing(a);
        }
        if (l.mode.prompt_fast && !l.mode.verify_window && a.mode == 1 && a.op == q4_hy4_moe_gu_clamp && a.T > 8 && a.top_k > 0 &&
            a.n_expert > 0 && a.x != nullptr && a.sel_idx != nullptr && a.out != nullptr && moe_pf_w_ok(a.w_g) &&
            moe_pf_w_ok(a.w_u) && a.w_g.n_in == a.w_u.n_in && a.w_g.n_out == a.w_u.n_out) {
            moe_pf_run_gu_clamp(l, a.w_g, a.w_u, false, a.x, a.sel_idx, a.out, a.T, a.top_k, a.n_expert,
                                a.clamp_limit);
            return;
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        if (a.op == q4_hy4_nvfp4_mm && (a.mode & 1) != 0 && (a.E & 63) == 0 &&
            a.w_g.type == q4::T_NVFP4 && sm120a_native_allowed(l, a.T, false)) {
            static const bool sm120_hy4_nvfp4_on = [] {
                const char * e = std::getenv("MAYA_Q4_SM120_HY4_NVFP4");
                return !(e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0));
            }();
            if (sm120_hy4_nvfp4_on) {
                const int n_proj = a.slot > 0 ? a.slot : 1;
                if (a.T <= 0 || a.E <= 0 || n_proj < 1 || n_proj > 3 || !a.x ||
                    !a.w_g.data || a.w_g.n_out <= 0 || !a.out) {
                    throw q4::error("hy4_ext: nvfp4_mm invalid args");
                }
                if (n_proj >= 2 && (!a.w_u.data || a.w_u.n_out <= 0 || !a.out2)) {
                    throw q4::error("hy4_ext: nvfp4_mm invalid proj1 args");
                }
                if (n_proj >= 3 && (!a.x2 || a.H <= 0 || !a.state)) {
                    throw q4::error("hy4_ext: nvfp4_mm invalid proj2 args");
                }
                flush_deferred_moe_x(l);
                tls().moe_x.reset_ready();
                const uint64_t      need_b  = q4g_sm120a::nvfp4_act_bytes(a.T, a.E, true);
                const q4g_tc_bufs & tb      = tc_buf(l.dev, 0, (need_b + 1ull) / 2ull, 0, 0, 0, false);
                uint8_t * const     scratch = reinterpret_cast<uint8_t *>(tb.x16);
                q4g_sm120a::launch_quant_hy4_q8_to_nvfp4(a, scratch, true, st(l));
                Q4G_CHECK(Q4G(GetLastError)());
                q4g_sm120a::launch_hy4_dense_nvfp4_mxf4nvf4_gemm(a, scratch, true, st(l));
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_x(l);
#endif
        // B09: Never authorize Split-K writes into caller memory via alloc_remaining_bytes()!
        // Require a dedicated base-0 caller scratch allocation of sufficient size that does NOT share an
        // allocation block with any other tensor in `a`, AND route Split-K execution strictly through this
        // backend's own dedicated per-device workspace (mla_splitk_[dev]) so even an offset-0 suballocation
        // before an unrelated live tensor in a caller arena can NEVER be overwritten!
        q4a_hy4         a_run     = a;
        size_t          scratch_b = 0u;
        q4g_shared_lock sk_pin_lock;
        const int       sk_ns     = (a.op == q4_hy4_mla_attn) ? q4k_hy4_mla_splitk_ns_ctas(a.H, a.T) : 0;
        if (a.op == q4_hy4_mla_attn && a.scratch != nullptr && l.mode.fast != 0 && l.queue == q4_queue_compute &&
            a.KL == 512 && a.ROT >= 0 && a.ROT <= 64 && a.T > 0 &&
            (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3) &&
            ((((uintptr_t) a.scratch) & 15u) == 0u) && ((((uintptr_t) a.out) & 15u) == 0u)) {
            const size_t base_bytes = alloc_exact_base_bytes(l.dev, a.scratch);
            const bool   disjoint   = !alloc_same_block(l.dev, a.scratch, a.x) &&
                                      !alloc_same_block(l.dev, a.scratch, a.state) &&
                                      !alloc_same_block(l.dev, a.scratch, a.w) &&
                                      !alloc_same_block(l.dev, a.scratch, a.out) &&
                                      !alloc_same_block(l.dev, a.scratch, a.sel_idx) &&
                                      !alloc_same_block(l.dev, a.scratch, a.sel_nk);
            if (disjoint && (size_t) l.dev < mla_splitk_.size()) {
                // Pre-size mla_splitk_[dev] up to the validated caller scratch capacity outside graph capture
                // (including during prefill T > 16) so the very first captured decode/verify graph has full scratch.
                const uint64_t cap_floats = base_bytes / sizeof(float);
                if (cap_floats > 0u && !queue_is_capturing(l.dev, l.queue)) {
                    bool need_prewarm = false;
                    {
                        q4g_shared_lock slk(scratch_mu_);
                        need_prewarm = (mla_splitk_[(size_t) l.dev] == nullptr ||
                                        mla_splitk_n_[(size_t) l.dev] < cap_floats);
                    }
                    if (need_prewarm) {
                        try {
                            std::unique_lock<q4g_rw_mutex> ulk(scratch_mu_);
                            replace_dev_buf_locked(l.dev, mla_splitk_[(size_t) l.dev], mla_splitk_n_[(size_t) l.dev],
                                                   cap_floats);
                        } catch (...) {
                        }
                    }
                }
                if (a.T <= 16 && sk_ns > 0) {
                    const uint64_t eff_splits  = q4k_hy4_mla_splitk_eff_splits(a.H, a.T);
                    const uint64_t need_floats = (uint64_t) a.T * (uint64_t) a.H * eff_splits * 516ull;
                    const uint64_t need_bytes  = need_floats * sizeof(float);
                    if (base_bytes >= need_bytes) {
                        q4g_shared_lock slk(scratch_mu_);
                        float * const   sk_ptr = mla_splitk_[(size_t) l.dev];
                        const uint64_t  sk_cap = mla_splitk_n_[(size_t) l.dev];
                        if (sk_ptr != nullptr && sk_cap >= need_floats) {
                            a_run.scratch = sk_ptr;
                            scratch_b     = (size_t) (sk_cap * sizeof(float));
                            sk_pin_lock   = std::move(slk);
                        }
                    }
                }
            }
        }
        const q4_gpu_caps gc_hy4 = gpu_caps(l.dev);
        q4g_hy4_ext(st(l), a_run, l.mode.fast != 0, l.mode.prompt_fast != 0 && !l.mode.verify_window, scratch_b,
                    &gc_hy4);
    }
    bool dflash2_conv(const q4_launch & l, const q4a_dflash2_conv & a) override {
        note_x_write(l.dev);
        q4g_dflash2_conv(st(l), a);
        return true;
    }
    bool dflash2_selector(const q4_launch & l, const q4a_dflash2_selector & a) override {
        note_x_write(l.dev);
        q4g_dflash2_selector(st(l), a);
        return true;
    }
    bool dflash2_attn(const q4_launch & l, const q4a_dflash2_attn & a) override {
        note_x_write(l.dev);
        q4g_dflash2_attn(st(l), a);
        return true;
    }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_conv(st(l), a);
    }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_prep(st(l), a);
    }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        const q4_gpu_caps caps_wy = gpu_caps(l.dev);
        if (l.mode.prompt_fast && gemmtc_ && a.seq.T_cap > 8 && a.st.win == nullptr &&
            q4g_gdn_wy_tc_supported(a, l.mode.kernels2, &caps_wy, runtime_id(l.dev))) {
            const uint64_t ch_b    = q4k_gdn_wy_tc_chunk_bytes(a.Hk, a.Hv, a.S);
            const uint64_t nch     = ((uint64_t) a.seq.T_cap + Q4A_GDN_WY_C - 1u) / Q4A_GDN_WY_C;
            const uint64_t need_b  = nch * ch_b;
            const uint64_t need_w  = (need_b + 1u) / 2u;
            const uint64_t req_w   = std::min<uint64_t>(need_w, 32ULL << 20);
            const q4g_tc_bufs & tb = tc_buf(l.dev, req_w, 0, 0, 0, 0, false);
            const uint64_t cap_w   = tb.cap_w16 * sizeof(uint16_t);
            const uint64_t cap_x   = tb.x16 != nullptr ? (tb.cap_x16 * sizeof(uint16_t)) : 0u;
            const bool     use_x16 = (cap_x > cap_w && cap_w < need_b);
            if (use_x16) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if (tls().hc_i8.xq == reinterpret_cast<uint8_t *>(tb.x16)) {
                    tls().hc_i8 = {};
                }
                if (tls().moe_x.ready_dev == l.dev) {
                    tls().moe_x.reset_ready();
                }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (tls().hc_bf16.x16 == tb.x16) {
                    tls().hc_bf16 = {};
                }
#endif
            }
            float * const  wy_p  = reinterpret_cast<float *>(use_x16 ? tb.x16 : tb.w16);
            const uint64_t cap_b = use_x16 ? cap_x : cap_w;
            if (cap_b >= ch_b) {
                const q4_gpu_caps gc_gdn = gpu_caps(l.dev);
                if (l.mode.kernels2 && !gc_gdn.has_sm80_mma) {
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                }
                q4g_gdn_wy_tc(st(l), a, wy_p, cap_b / sizeof(float), &gc_gdn, runtime_id(l.dev));
                return;
            }
        }
        q4g_gdn_scan(st(l), a);
    }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override { note_x_write(l.dev); q4g_gdn_wy(st(l), a); }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override {
        note_x_write(l.dev);
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        if (l.mode.prompt_fast && gdnfast_ && q4g_gdn_out_pf_supported(a)) {
            q4g_gdn_out_pf(st(l), a);
            return;
        }
        q4g_gdn_out(st(l), a);
    }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override { note_x_write(l.dev); q4g_decode_rows(st(l), a); }
    void selftest(const q4_launch & l, const q4a_selftest & a) override { note_x_write(l.dev); Q4G_CHECK(q4g_selftest(st(l), a)); }

    // the families whose packages have not landed (the schedule runs the fallbacks above instead)
#define Q4G_NOT_BUILT(name, arg, pkg) \
    void name(const q4_launch &, const arg &) override { not_built(#name, pkg); }
    Q4G_NOT_BUILT(qsa_topk, q4a_qsa, "G8 (qsa_score runs the top-k)")
    Q4G_NOT_BUILT(attn_merge, q4a_attn, "G8 (attn runs the merge)")
    void embed(const q4_launch & l, const q4a_head & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().res16    = {};
        tls().hc_xn    = {};
        tls().blk_bf16 = {};
#endif
        note_x_write(l.dev);
        q4g_embed(st(l), a);
    }
    bool embed_raw_supported(uint32_t type) const override { return q4g_embed_raw_supported(type); }
    bool embed_raw(const q4_launch & l, const uint8_t * raw, uint32_t type, uint64_t row_bytes, int32_t T,
                   int32_t n_embd, int32_t hc, float * res) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().res16    = {};
        tls().hc_xn    = {};
        tls().blk_bf16 = {};
#endif
        note_x_write(l.dev);
        return q4g_embed_raw(st(l), raw, type, row_bytes, T, n_embd, hc, res);
    }
    void mtp_in(const q4_launch & l, const q4a_head & a) override { note_x_write(l.dev); q4g_mtp_in(st(l), a); }
    void draft_pick(const q4_launch & l, const q4a_head & a) override { note_x_write(l.dev); q4g_draft_pick(st(l), a); }
    bool top_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                  void * out_dev) override {
        note_x_write(l.dev);
        q4g_row_top(st(l), logits, n_rows, n_vocab, k, scratch, out_dev);
        return true;
    }
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    bool topp_sample(const q4_launch & l, const q4a_topp & a) override {
        note_x_write(l.dev);
        return q4g_topp_sample(stream(l), a);
    }
#endif
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP) || defined(Q4_GPU_EMU)
    bool argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                     int32_t * out_dev) override {
        note_x_write(l.dev);
#if defined(Q4_GPU_CUDA)
        if (q4g_p4_compiled() && q4g_p4_cur_dev()) {
            return q4g_p4_argmax_rows(st(l), logits, n_rows, n_vocab, scratch, out_dev);
        }
#endif
        q4g_argmax_rows(st(l), logits, n_rows, n_vocab, scratch, out_dev, gpu_caps(l.dev).n_cu);
        return true;
    }
#endif
#undef Q4G_NOT_BUILT

  private:
    [[noreturn]] static void not_built(const char * fam, const char * pkg) {
        throw q4::error(std::string("GPU backend: the ") + fam + " kernels (" + pkg + ") are not built yet");
    }
    q4g_stream_t st(const q4_launch & l) const { return (q4g_stream_t) stream(l); }
    // A09: Return gpu_caps by value under caps_mu_ so concurrent reserve_fitq capability updates cannot race.
    q4_gpu_caps gpu_caps(int dev) const {
        if (dev < 0 || (size_t) dev >= caps_.size()) {
            return q4_gpu_caps{};
        }
        std::lock_guard<std::mutex> lk(caps_mu_);
        return caps_[(size_t) dev].gpu;
    }
    bool dev_gemm_tc(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].gemm_tc; }
    bool dev_gemm_mma(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].gemm_mma; }
    bool dev_pf_tc(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].pf_tc; }
#if defined(Q4_GPU_HIP)
    // Pure hardware-capability predicates (zero GPU-name hardcoding).
    bool dev_is_gfx1151(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].is_rdna_apu_w32; }
    bool dev_is_gfx1100(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].is_rdna_discrete_hi_w; }
    bool dev_is_rdna3(int dev) const {
        return (size_t) dev < caps_.size() && caps_[(size_t) dev].is_rdna_wmma_w32;
    }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    void ensure_hc_xn_materialized(const q4_launch & l) {
        auto & h = tls().hc_bf16;
        if (h.x != nullptr && h.dev == l.dev && h.bf16_only) {
            q4g_bf16_to_f32_rows(st(l), h.x16, h.ldk, h.x, h.T, h.cols);
        }
        h = {};
    }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    bool res16_overlaps(int dev, const void * ptr, size_t n) const {
        const auto & r = tls().res16;
        if (r.res == nullptr || r.dev != dev || ptr == nullptr || n == 0) {
            return false;
        }
        const uintptr_t lo  = (uintptr_t) r.res;
        const uintptr_t hi  = lo + (uintptr_t) ((size_t) r.T * (size_t) r.ldr * sizeof(float));
        const uintptr_t p0  = (uintptr_t) ptr;
        const uintptr_t p1  = p0 + n;
        return p0 < hi && p1 > lo;
    }
    void ensure_res_f32(const q4_launch & l) {
        auto & r = tls().res16;
        if (r.res != nullptr && r.dev == l.dev) {
            q4g_res16_to_f32(st(l), r.res, r.ldr, r.T, r.E, r.hc, r.fmt);
            r = {};
        }
    }
    void ensure_blk_f32(const q4_launch & l) {
        auto & b = tls().blk_bf16;
        if (b.ptr != nullptr && b.dev == l.dev) {
            q4g_res16_to_f32(st(l), b.ptr, b.E, b.T, b.E, 1, 1);
            b = {};
        }
    }
    void ensure_hc_xn_materialized(const q4_launch & l) {
        auto & h = tls().hc_xn;
        if (h.xn != nullptr && h.dev == l.dev) {
            ensure_res_f32(l);
            q4a_norm na{};
            na.x        = h.res;
            na.ldx      = h.n_embd;
            na.y        = h.xn;
            na.ldy      = h.n_embd;
            na.rows     = h.T * h.hc;
            na.n        = h.n_embd;
            na.w        = h.nw;
            na.w_groups = h.w_groups;
            na.eps      = h.eps;
            if (hcfast_ && q4g_norm_fast_supported(na, true)) {
                q4g_norm_fast_v2(st(l), na);
            } else {
                q4g_norm(st(l), na);
            }
        }
        h = {};
    }
    void flush_deferred_moe_comb(const q4_launch & l) {
        auto & mc = tls().moe_comb;
        if (mc.valid && mc.dev == l.dev) {
            const q4a_fb    c  = mc.fb;
            const q4_launch ml = mc.l;
            mc.valid           = false;
            pf_span pf(*this, ml, PF_FB, c.seq.T_cap > 8);
            q4fb_launch(st(ml), c);
        }
    }
#endif
#if !defined(Q4_GPU_HIP)
    // Short-prompt TC thresholds on CUDA: calibrated from hardware caps (L2 cache, arch, SM count) so
    // 36-SM sm_120 (32 MiB L2) unlocks TC GEMM while low-L2 Volta/Turing/Ampere <=80-SM cards keep legacy cutoffs.
    int32_t tc_min_t(int dev) const {
        if (tc_min_t_env_ > 0) {
            return tc_min_t_env_;
        }
        return gpu_caps(dev).cuda_tc_min_t();
    }
    int32_t pftc_min_t(int dev) const {
        if (pftc_min_t_env_ > 0) {
            return pftc_min_t_env_;
        }
        return gpu_caps(dev).cuda_pftc_min_t();
    }
    // Grouped MoE prefill GEMM (moe_pf_grouped_mm) slot threshold: short prompts (T * top_k >= 64 slots) already
    // beat the scalar grouped fallback on Tensor Core GPUs. MAYA_Q4_GPU_PFTC_MIN_T overrides both thresholds.
    int32_t moe_pftc_min_t(int dev) const {
        if (pftc_min_t_env_ > 0) {
            return pftc_min_t_env_;
        }
        return gpu_caps(dev).cuda_moe_pftc_min_t();
    }
#endif
    // Capability-based NVIDIA kernel selection (#1567): gated by compute capability and per-SM shared memory
    // rather than a single architecture number, so sm_80 (A100, 170HX), sm_86, sm_89, sm_90, sm_100, sm_120 all
    // receive the paths their hardware supports.
    bool smem_tiled_decode(int dev) const {
#if defined(Q4_GPU_CUDA)
        const q4_gpu_caps & c = gpu_caps(dev);
        return c.cc >= 80 && c.smem_per_sm >= (96u * 1024u);
#else
        (void) gpu_caps(dev);
        return false;
#endif
    }
    bool fast_hc_rank256(int dev) const {
#if defined(Q4_GPU_CUDA)
        return gpu_caps(dev).cc >= 70;
#else
        (void) dev;
        return false;
#endif
    }
    bool extra_moef_iq(int dev) const {
#if defined(Q4_GPU_CUDA)
        return gpu_caps(dev).cc >= 70;
#elif defined(Q4_GPU_HIP)
        (void) dev;
        return true;
#else
        (void) dev;
        return false;
#endif
    }
    // The routed experts' fast passes require the class, act buffer and a tile that fits.
    bool moe_fast_base(const q4_launch &l, const q4a_moe & a) const {
        return l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 &&
               (a.T <= 8 || (a.T <= 16 && (l.mode.verify_window || a.down.type == q4::T_Q4_0))) &&
               a.act != nullptr && a.k_il > 0;
    }
    bool moe_fast(const q4_launch &l, const q4a_moe & a) const {
        if (!moe_fast_base(l, a)) {
            return false;
        }
        const bool     mr = q4a_moe_merged(a);
        const q4_wdesc w  = mr ? a.gate_up : a.gate;
        if (!q4g_moevf_supported(w.type, w.row_bytes) || !q4g_moevf_supported(a.down.type, a.down.row_bytes)) {
            return false;
        }
        return mr || (a.up.type == a.gate.type && q4g_moevf_supported(a.up.type, a.up.row_bytes));
    }
    static q4a_moevf moe_args(const q4a_moe & a, const q4_wdesc & w) {
        q4a_moevf g{};
        g.mm.w   = w;
        g.mm.T   = a.T;
        g.sel    = a.sel;
        g.lsel   = a.lsel;
        g.k0     = a.k0;
        g.k_il   = a.k_il;
        g.lane   = a.lane;
        g.ldlane = a.ldlane;
        return g;
    }
    // from which T the matrix-unit GEMM body is used (below it the canonical GEMM is faster; measured on a V100);
    // MAYA_Q4_GPU_GEMM=canon|f16|mma forces one body for every prompt-sized mm, gemv turns the GEMM off (the A/B)
    // measured on a V100, T = 65 .. 114 (mean of the three goldens): the canonical GEMM 114.8 tok/s of prompt, the
    // matrix-unit body 113.3, the F16 body 108.2, no GEMM at all (8-column GEMV cuts) 119.5 (not exact)
    int gemm_mma_min_ = 256;
    static int gemm_env() {
        static const int k = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_GEMM");
            if (e == nullptr) {
                return 0;
            }
            if (std::strcmp(e, "canon") == 0) {
                return 1;
            }
            if (std::strcmp(e, "gemv") == 0) {
                return 4;  // no GEMM at all: every prompt cuts into GEMV launches of 8 columns (the A/B)
            }
            return std::strcmp(e, "f16") == 0 ? 2 : std::strcmp(e, "mma") == 0 ? 3 : 0;
        }();
        return k;
    }
    // MAYA_Q4_GPU_CSX=0 makes the AMD prompt bodies compute the activation columns' scales themselves (the A/B of the
    // once-a-launch pass above)
#if defined(Q4_GPU_HIP)
    static bool csx_on() {
        static const bool k = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_CSX");
            return e == nullptr || std::strcmp(e, "0") != 0;
        }();
        return k;
    }
#endif
    bool has_q8_scratch(int dev, uint64_t floats) const {
        q4g_shared_lock lk(scratch_mu_);
        return dev >= 0 && (size_t) dev < q8_n_.size() && q8_n_[(size_t) dev] >= floats;
    }
    struct ScratchPin {
        q4g_shared_lock lock;
        float *                             ptr = nullptr;
        uint64_t                            cap = 0;
        uint64_t                            gen = 0;
    };
    // P2.2: Centralized Volta Q8 precision and scratch eligibility check shared across single-matrix mm(),
    // skip_v70_q8_dec_multi, and mm_multi() v70p1 on both CUDA and HIP.
    bool volta_q8_p1_eligible(const q4_launch & l, uint32_t wtype, int32_t T, int32_t n_in, int32_t n_out,
                              const int32_t * cols, const int32_t * tiles, bool canonical,
                              uint64_t * need_floats_out = nullptr, bool allow_wide_t = false) const {
        const uint64_t need = (T > 0 && n_in > 0 && (n_in % 32) == 0)
                                  ? ((uint64_t) q4_xq_row_floats(n_in, 1) * (uint64_t) T)
                                  : UINT64_MAX;
        if (need_floats_out != nullptr) *need_floats_out = need;
        const bool t_ok = allow_wide_t ? (T >= 1 && (T <= 32 || l.mode.verify_window)) : (T >= 1 && T <= 8);
        return !canonical && l.mode.fast && gpu_caps(l.dev).cc == 70 && wtype == q4::T_Q8_0 &&
               t_ok && cols == nullptr && tiles == nullptr && (n_in % 32) == 0 &&
               (n_in >= 512 || n_out >= 1024) && l.mode.fast_cls != q4fast_head &&
               has_q8_scratch(l.dev, need);
    }
    // A09: Read-only Q8 scratch pins (used strictly by cache-checking consumers mm_multi / shexp_pf_fused).
    ScratchPin pin_q8_buf_for_read(int dev, uint64_t floats) const {
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= q8_n_.size() || q8_n_[(size_t) dev] < floats || q8_[(size_t) dev] == nullptr) {
            throw q4::error("GPU backend: the fast GEMV's input scratch was not reserved for " +
                            std::to_string(floats) + " floats");
        }
        return ScratchPin{std::move(lk), q8_[(size_t) dev], q8_n_[(size_t) dev], q8_gen_[(size_t) dev]};
    }
    ScratchPin pin_q8_buf_for_chunks_for_read(int dev, uint64_t rfl, int32_t T, int32_t & out_max_t) const {
        q4g_shared_lock lk(scratch_mu_);
        const uint64_t q8cap = (dev >= 0 && (size_t) dev < q8_n_.size()) ? q8_n_[(size_t) dev] : 0ull;
        const int32_t  mt    = rfl > 0u ? (int32_t) std::min<uint64_t>((uint64_t) T, q8cap / rfl) : 0;
        out_max_t            = mt;
        if (mt <= 0 || dev < 0 || (size_t) dev >= q8_.size() || q8_[(size_t) dev] == nullptr) {
            out_max_t = 0;
            return ScratchPin{};
        }
        return ScratchPin{std::move(lk), q8_[(size_t) dev], q8cap, q8_gen_[(size_t) dev]};
    }
    // A09: Default write-intent Q8 scratch pins: EVERY writer automatically bumps q8_write_ver and invalidates
    // tls().hc_i8 through one shared write operation!
    ScratchPin pin_q8_buf(int dev, uint64_t floats) const {
        ScratchPin pin = pin_q8_buf_for_read(dev, floats);
        note_q8_write(dev);
        return pin;
    }
    ScratchPin pin_q8_try_buf(int dev, uint64_t floats) const {
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= q8_n_.size() || q8_n_[(size_t) dev] < floats || q8_[(size_t) dev] == nullptr) {
            return ScratchPin{};
        }
        note_q8_write(dev);
        return ScratchPin{std::move(lk), q8_[(size_t) dev], q8_n_[(size_t) dev], q8_gen_[(size_t) dev]};
    }
    ScratchPin pin_q8_buf_for_chunks(int dev, uint64_t rfl, int32_t T, int32_t & out_max_t) const {
        ScratchPin pin = pin_q8_buf_for_chunks_for_read(dev, rfl, T, out_max_t);
        if (pin.ptr != nullptr) {
            note_q8_write(dev);
        }
        return pin;
    }
    // the precision of the fast GEMV's activation codes (q4k_quantf: 1 = int8, 2 = 16-bit); MAYA_Q4_GPU_FASTPREC
    // overrides the per-class choice
    int fast_prec(const q4_launch &l) const {
        const int p = fast_prec_env();
        if (p == 1 || p == 2) {
            return p;
        }
#if defined(Q4_GPU_HIP)
        if (l.mode.fast_cls == q4fast_attn) {
            return 2;
        }
#endif
        return l.mode.fast_cls != 0 && l.mode.fast_cls & prec2_ ? 2 : 1;
    }
    static int fast_prec_env() {
        static const int p = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_FASTPREC");
            return e != nullptr ? std::atoi(e) : 0;
        }();
        return p;
    }
    // the classes whose fast GEMV runs at prec 2: the default set of q4_dev_forward.h, MAYA_Q4_GPU_FASTP2=<mask>
    // overrides it (the per-class A/B)
    static uint32_t fast_prec2_env() {
        static const uint32_t m = []() -> uint32_t {
            const char * e = std::getenv("MAYA_Q4_GPU_FASTP2");
            if (e != nullptr) {
                return (uint32_t) std::strtoul(e, nullptr, 0);
            }
#if defined(Q4_GPU_CUDA)
            // On CUDA, routed experts and the output head use 8-bit Q8_1 activations (P=1) for ~2x lower dp4a/LDS
            // pressure while keeping decode-path PPL delta <= +0.04% and KLD < 0.001; all other classes stay P=2.
            return q4_fast_prec2_default & ~(uint32_t) (q4fast_experts | q4fast_head);
#else
            return q4_fast_prec2_default;
#endif
        }();
        return m;
    }

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    enum class moe_x_fmt : uint8_t {
        none   = 0,
        pf_f16 = 1,
        mxfp8  = 2,
        nvfp4  = 3,
    };
    struct deferred_moe_x {
        bool         valid       = false;
        bool         x_ready     = false;
        int          dev         = -1;
        q4_launch    l{};
        q4a_fb       fb{};
        moe_x_fmt    ready_fmt   = moe_x_fmt::none;
        const float* ready_src   = nullptr;
        int32_t      ready_ldx   = 0;
        int32_t      ready_rows  = 0;
        int32_t      ready_n_in  = 0;
        int          ready_dev   = -1;
        q4g_stream_t ready_st    = nullptr;
        const void * ready_buf   = nullptr;
        const void * ready_aux   = nullptr;
        uint64_t     ready_bytes = 0;

        void reset_ready() {
            x_ready     = false;
            ready_fmt   = moe_x_fmt::none;
            ready_src   = nullptr;
            ready_ldx   = 0;
            ready_rows  = 0;
            ready_n_in  = 0;
            ready_dev   = -1;
            ready_st    = nullptr;
            ready_buf   = nullptr;
            ready_aux   = nullptr;
            ready_bytes = 0;
        }
        bool matches(moe_x_fmt fmt, const float * src, int32_t ldx, int32_t rows, int32_t n_in,
                     int d, q4g_stream_t st_cur, const void * buf, const void * aux, uint64_t nbytes) const {
            return x_ready && ready_fmt == fmt && ready_src == src && ready_ldx == ldx &&
                   ready_rows == rows && ready_n_in == n_in && ready_dev == d &&
                   ready_st == st_cur && ready_buf == buf && buf != nullptr &&
                   ready_aux == aux && ready_bytes >= nbytes;
        }
        void set_ready(moe_x_fmt fmt, const float * src, int32_t ldx, int32_t rows, int32_t n_in,
                       int d, q4g_stream_t st_cur, const void * buf, const void * aux, uint64_t nbytes) {
            x_ready     = true;
            ready_fmt   = fmt;
            ready_src   = src;
            ready_ldx   = ldx;
            ready_rows  = rows;
            ready_n_in  = n_in;
            ready_dev   = d;
            ready_st    = st_cur;
            ready_buf   = buf;
            ready_aux   = aux;
            ready_bytes = nbytes;
        }
    };
#endif
    struct tls_hints {
        const int32_t * ik2_sel_ptr = nullptr;
        int32_t         ik2_sel_ne  = 0;
        // A09: Version + queue + ldx + producer keyed Q8 cache (enabled on CUDA and CPU-EMU for full testability).
        struct hc_i8_cache {
            const float * x        = nullptr;
            uint8_t *     xq       = nullptr;
            int32_t       T        = 0;
            int32_t       n_in     = 0;
            int32_t       ldx      = 0;
            int           dev      = -1;
            int           queue    = -1;
            uint64_t      q8_gen   = 0;
            uint64_t      x_ver    = 0;
            uint64_t      q8_ver   = 0;
            uint8_t       producer = Q4G_Q8_PROD_NONE;
        } hc_i8{};
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
        const int32_t *            moe_grp_sel  = nullptr;
        int32_t                    moe_grp_t    = 0;
        const q4_fitq_slice_desc * moe_rot_fitq = nullptr;
        const float *              moe_rot_x    = nullptr;
        int32_t                    moe_rot_t    = 0;
        struct moe_bucket_hint {
            bool            valid      = false;
            int             dev        = -1;
            q4g_stream_t    st         = nullptr;
            const int32_t * bucket     = nullptr;
            const int32_t * tiles      = nullptr;
            int32_t         act_slots  = 0;
            int32_t         phys_slots = 0;
        } moe_bucket{};
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        deferred_moe_x moe_x{};
        struct hc_xn_cache {
            float *       xn       = nullptr;
            const float * res      = nullptr;
            const float * nw       = nullptr;
            int32_t       ldr      = 0;
            int32_t       w_groups = 1;
            int32_t       T        = 0;
            int32_t       hc       = 0;
            int32_t       n_embd   = 0;
            float         eps      = 0.0f;
            int           dev      = -1;
        } hc_xn{};
        struct deferred_moe_comb {
            bool      valid = false;
            int       dev   = -1;
            q4_launch l{};
            q4a_fb    fb{};
        } moe_comb{};
        struct res16_state {
            float * res = nullptr;
            int32_t T   = 0;
            int32_t ldr = 0;
            int32_t E   = 0;
            int32_t hc  = 0;
            int     dev = -1;
            int32_t fmt = 0;  // 1 = BF16, 2 = FP16
        } res16{};
        struct blk_bf16_state {
            float * ptr = nullptr;
            int32_t T   = 0;
            int32_t E   = 0;
            int     dev = -1;
        } blk_bf16{};
        bool moe_act_contig     = false;
        bool moe_act_f32_swiglu = false;
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        struct hc_bf16_cache {
            float *    x         = nullptr;
            uint16_t * x16       = nullptr;
            int32_t    T         = 0;
            int32_t    ldk       = 0;
            int32_t    cols      = 0;
            int        dev       = -1;
            bool       bf16_only = false;
        } hc_bf16{};
#endif
    };
    static tls_hints & tls() {
        thread_local tls_hints h;
        return h;
    }

    static bool is_fp22_cls(const q4_launch & l) {
        return (!l.mode.kernels2 && l.mode.fast_cls == q4fast_gdn) ||
               l.mode.fast_cls == q4fast_router || l.mode.fast_cls == q4fast_head ||
               l.mode.fast_cls == 0;
    }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static bool stream_capturing(q4g_stream_t s) {
        Q4G(StreamCaptureStatus) cs = Q4G(StreamCaptureStatusNone);
        if (Q4G(StreamIsCapturing)(s, &cs) != Q4G(Success)) {
            (void) Q4G(GetLastError)();
            return false;
        }
        return cs != Q4G(StreamCaptureStatusNone);
    }
    static bool ptr_overlaps(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
        if (a == nullptr || b == nullptr || a_bytes == 0u || b_bytes == 0u) {
            return false;
        }
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
        const uintptr_t a1 = (a0 <= UINTPTR_MAX - a_bytes) ? (a0 + a_bytes) : UINTPTR_MAX;
        const uintptr_t b1 = (b0 <= UINTPTR_MAX - b_bytes) ? (b0 + b_bytes) : UINTPTR_MAX;
        return a0 < b1 && b0 < a1;
    }
    static bool ptr_covers(const void * outer, size_t outer_bytes, const void * inner, size_t inner_bytes) {
        if (outer == nullptr || inner == nullptr || outer_bytes == 0u || inner_bytes == 0u) {
            return false;
        }
        const uintptr_t o0 = reinterpret_cast<uintptr_t>(outer);
        const uintptr_t i0 = reinterpret_cast<uintptr_t>(inner);
        if (o0 > UINTPTR_MAX - outer_bytes || i0 > UINTPTR_MAX - inner_bytes) {
            return false;
        }
        return o0 <= i0 && (o0 + outer_bytes) >= (i0 + inner_bytes);
    }
    static size_t mat_span_bytes(int64_t rows, int64_t cols, int64_t ld, size_t elem_bytes = sizeof(float)) {
        if (rows <= 0 || cols <= 0 || elem_bytes == 0u) {
            return 0u;
        }
        const int64_t  eff_ld = std::max(ld, cols);
        const uint64_t elems  = (uint64_t) (rows - 1) * (uint64_t) eff_ld + (uint64_t) cols;
        return (size_t) elems * elem_bytes;
    }
    static size_t moe_x_src_bytes(const q4a_fb & fb) {
        return (fb.seq.T_cap > 0 && fb.n > 0)
                   ? (size_t) fb.seq.T_cap * (size_t) fb.n * sizeof(float)
                   : sizeof(float);
    }
    static size_t moe_x_dst_bytes(const q4a_fb & fb) {
        const int64_t k = std::max(fb.k0, std::max(fb.k_il, 1));
        return (fb.seq.T_cap > 0 && fb.n > 0)
                   ? (size_t) fb.seq.T_cap * (size_t) k * (size_t) fb.n * sizeof(float)
                   : sizeof(float);
    }
    int64_t mm_phys_rows(int dev, const q4a_mm & a) const {
        int64_t rows = std::max<int64_t>(a.T, 1);
        if (a.max_slots > rows) {
            rows = a.max_slots;
        }
        if (a.cols != nullptr) {
            const auto & mb = tls().moe_bucket;
            if (mb.valid && mb.dev == dev && mb.bucket == a.cols && mb.tiles == a.tiles && mb.phys_slots > rows) {
                rows = mb.phys_slots;
            }
            const auto & mx = tls().moe_x;
            if (mx.valid && mx.dev == dev && mx.fb.seq.T_cap > 0 && mx.fb.k0 > 0) {
                const int64_t mx_phys =
                    (int64_t) mx.fb.seq.T_cap * (int64_t) std::max(mx.fb.k0, std::max(mx.fb.k_il, 1));
                if (mx_phys > rows) {
                    rows = mx_phys;
                }
            }
        }
        return rows;
    }
    size_t mm_in_bytes(int dev, const q4a_mm & a) const {
        const int64_t rows = mm_phys_rows(dev, a);
        const int64_t cols = std::max<int64_t>(a.w.n_in, 1);
        const int64_t ld   = std::max<int64_t>(a.ldx, cols);
        return mat_span_bytes(rows, cols, ld);
    }
    size_t mm_out_bytes(int dev, const q4a_mm & a) const {
        const int64_t rows = mm_phys_rows(dev, a);
        const int64_t cols = std::max<int64_t>(a.w.n_out, 1);
        const int64_t ld   = std::max<int64_t>(a.ldy, cols);
        return mat_span_bytes(rows, cols, ld);
    }
    size_t mm_out2_bytes(int dev, const q4a_mm & a) const {
        if (a.y2 == nullptr) {
            return 0u;
        }
        const int64_t rows = mm_phys_rows(dev, a);
        const int64_t cols = std::max<int64_t>(a.w.n_out - a.n_lo, 1);
        const int64_t ld   = std::max<int64_t>(a.ldy2, cols);
        return mat_span_bytes(rows, cols, ld);
    }
    static bool mm_out_is_full_contiguous(const q4a_mm & a) {
        return a.cols == nullptr && a.tiles == nullptr && a.w.experts == nullptr &&
               a.T > 0 && a.w.n_out > 0 && a.y != nullptr &&
               a.epi != q4_epi_bf16 && a.epi != q4_epi_hc_combine &&
               !(a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr) &&
               (a.T == 1 || a.ldy == a.w.n_out);
    }
    void flush_deferred_moe_x_wait_on(const q4_launch & wait_l) {
        auto & mx = tls().moe_x;
        if (!mx.valid) {
            return;
        }
        const q4_launch    ml   = mx.l;
        const q4a_fb       fb   = mx.fb;
        const q4g_stream_t s_mx = st(ml);
        const q4g_stream_t s_w  = st(wait_l);
        mx.valid                = false;
        mx.reset_ready();
        (void) st(ml);
        q4fb_launch(s_mx, fb);
        if (s_w != s_mx) {
            const int ev = q4g_ops_base::event_record(ml);
            try {
                q4g_ops_base::event_wait(wait_l, ev);
            } catch (...) {
                q4g_ops_base::event_free(ev);
                throw;
            }
            q4g_ops_base::event_free(ev);
        }
        (void) st(wait_l);
    }
    void flush_deferred_moe_x(const q4_launch & l) {
        auto & mx = tls().moe_x;
        if (!mx.valid || mx.dev != l.dev) {
            return;
        }
        flush_deferred_moe_x_wait_on(l);
    }
    void moe_x_before_rw(const q4_launch & l,
                         const void * rd0, size_t rd0_b,
                         const void * rd1, size_t rd1_b,
                         const void * wr0, size_t wr0_b, bool wr0_full = false,
                         const void * wr1 = nullptr, size_t wr1_b = 0, bool wr1_full = false,
                         const void * rd2 = nullptr, size_t rd2_b = 0) {
        auto & mx = tls().moe_x;
        if (!mx.valid || mx.dev != l.dev) {
            return;
        }
        const size_t sb         = moe_x_src_bytes(mx.fb);
        const size_t db         = moe_x_dst_bytes(mx.fb);
        const bool   reads_dst  = ptr_overlaps(rd0, rd0_b, mx.fb.y, db) ||
                                  ptr_overlaps(rd1, rd1_b, mx.fb.y, db) ||
                                  ptr_overlaps(rd2, rd2_b, mx.fb.y, db);
        const bool   writes_src = ptr_overlaps(wr0, wr0_b, mx.fb.a, sb) ||
                                  ptr_overlaps(wr1, wr1_b, mx.fb.a, sb);
        if (reads_dst || writes_src) {
            flush_deferred_moe_x(l);
            return;
        }
        const bool writes_dst = ptr_overlaps(wr0, wr0_b, mx.fb.y, db) ||
                                ptr_overlaps(wr1, wr1_b, mx.fb.y, db);
        if (writes_dst) {
            const bool full_cover = (wr0_full && ptr_covers(wr0, wr0_b, mx.fb.y, db)) ||
                                    (wr1_full && ptr_covers(wr1, wr1_b, mx.fb.y, db));
            if (full_cover) {
                mx.valid = false;
                mx.reset_ready();
            } else {
                flush_deferred_moe_x(l);
            }
        }
    }
    void moe_x_before_mm(const q4_launch & l, const q4a_mm & a) {
        if (a.cols != nullptr && tls().moe_x.valid && tls().moe_x.dev == l.dev) {
            const auto & mb = tls().moe_bucket;
            if (!(mb.valid && mb.dev == l.dev && mb.bucket == a.cols && mb.tiles == a.tiles)) {
                flush_deferred_moe_x(l);
                return;
            }
        }
        const size_t cs_b = (a.epi == q4_epi_col && a.col_scale != nullptr && a.T > 0)
                                ? (size_t) a.T * sizeof(float)
                                : 0u;
        moe_x_before_rw(l,
                        a.x, mm_in_bytes(l.dev, a),
                        a.col_scale, cs_b,
                        a.y, mm_out_bytes(l.dev, a), mm_out_is_full_contiguous(a),
                        a.y2, mm_out2_bytes(l.dev, a), false);
    }
    void moe_x_before_fb(const q4_launch & l, const q4a_fb & a) {
        auto & mx = tls().moe_x;
        if (!mx.valid || mx.dev != l.dev) {
            return;
        }
        const int64_t tc    = std::max<int64_t>(a.seq.T_cap, 1);
        const int64_t n     = std::max<int64_t>(a.n, 1);
        const int64_t hc    = std::max<int64_t>(a.hc, 1);
        const int64_t k     = std::max<int64_t>(a.k0, std::max<int64_t>(a.k_il, 1));
        const void *  rd0   = nullptr;
        const void *  rd1   = nullptr;
        const void *  rd2   = nullptr;
        size_t        rd0_b = 0;
        size_t        rd1_b = 0;
        size_t        rd2_b = 0;
        const void *  wr0   = nullptr;
        size_t        wr0_b = 0;
        switch (a.op) {
            case q4fb_embed:
                rd0 = a.a; rd0_b = (size_t) tc * (size_t) n * sizeof(float);
                wr0 = a.y; wr0_b = (size_t) tc * (size_t) hc * (size_t) n * sizeof(float);
                break;
            case q4fb_tap:
                rd0 = a.a; rd0_b = (size_t) tc * (size_t) hc * (size_t) n * sizeof(float);
                wr0 = a.y; wr0_b = (size_t) tc * (size_t) n * sizeof(float);
                break;
            case q4fb_mtp_cat:
                rd0 = a.a; rd0_b = (size_t) tc * (size_t) n * sizeof(float);
                rd1 = a.b; rd1_b = (size_t) tc * (size_t) hc * (size_t) n * sizeof(float);
                wr0 = a.y; wr0_b = (size_t) tc * (size_t) hc * 2u * (size_t) n * sizeof(float);
                break;
            case q4fb_cell_pos:
                rd0 = a.seq.rec; rd0_b = (size_t) tc * 4u * sizeof(int32_t);
                wr0 = a.yi;      wr0_b = (size_t) std::max<int64_t>(a.n_ctx, 1) * 3u * sizeof(int32_t);
                break;
            case q4fb_moe_x:
                rd0 = a.a; rd0_b = moe_x_src_bytes(a);
                wr0 = a.y; wr0_b = moe_x_dst_bytes(a);
                break;
            case q4fb_moe_comb:
                rd0 = a.a;   rd0_b = (size_t) tc * (size_t) k * (size_t) n * sizeof(float);
                rd1 = a.b;   rd1_b = (size_t) tc * (size_t) n * sizeof(float);
                rd2 = a.wts; rd2_b = (a.wts != nullptr) ? (size_t) tc * (size_t) std::max<int64_t>(a.lwt, k) * sizeof(float) : 0u;
                wr0 = a.y;   wr0_b = (size_t) tc * (size_t) n * sizeof(float);
                break;
            case q4fb_moe_comb_bf16:
                rd0 = a.a;   rd0_b = (size_t) tc * (size_t) k * (size_t) n * sizeof(uint16_t);
                rd1 = a.b;   rd1_b = (size_t) tc * (size_t) n * sizeof(float);
                rd2 = a.wts; rd2_b = (a.wts != nullptr) ? (size_t) tc * (size_t) std::max<int64_t>(a.lwt, k) * sizeof(float) : 0u;
                wr0 = a.y;   wr0_b = (size_t) tc * (size_t) n * sizeof(float);
                break;
            default:
                flush_deferred_moe_x(l);
                return;
        }
        moe_x_before_rw(l, rd0, rd0_b, rd1, rd1_b, wr0, wr0_b, false, nullptr, 0, false, rd2, rd2_b);
    }
#endif

    struct dev_caps {
        q4_gpu_caps gpu{};
        bool        gemm_tc  = false;
        bool        gemm_mma = false;
        bool        pf_tc    = false;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
        bool        sm120a   = false;
#endif
#if defined(Q4_GPU_HIP)
        bool        is_rdna_wmma_w32      = false;
        bool        is_rdna_apu_w32       = false;
        bool        is_rdna_discrete_hi_w = false;
#endif
    };
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
    bool dev_sm120a(int dev) const {
        if (q4g_sm120a::disabled_env()) {
            return false;
        }
        return dev >= 0 && (size_t) dev < caps_.size() && caps_[(size_t) dev].sm120a;
    }
    int32_t sm120a_min_t(bool grouped) const {
        if (grouped) {
            return (pftc_min_t_env_ > 0) ? pftc_min_t_env_ : 16;
        }
        return (tc_min_t_env_ > 0) ? tc_min_t_env_ : 16;
    }
    bool sm120a_native_allowed(const q4_launch & l, int32_t t_eff, bool grouped, bool need_any_fast = false) const {
        if (!l.mode.prompt_fast || l.mode.verify_window || !gemmtc_ || gemm_env() != 0 || is_fp22_cls(l)) {
            return false;
        }
        if (need_any_fast && !l.mode.any_fast) {
            return false;
        }
        return t_eff >= sm120a_min_t(grouped) && dev_sm120a(l.dev);
    }
#endif
    std::vector<dev_caps> caps_;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    struct bp4_head_info {
        const uint8_t * dptr      = nullptr;
        int32_t         n_out     = 0;
        float           max_lo_n2 = 0.0f;
        void *          ctrl      = nullptr;
    };
    std::vector<bp4_head_info> bp4_;
#endif
    std::atomic<uint64_t> kernels2_launches_{0};  // counter of MAYA_Q4_GPU_KERNELS2 launches (0 for GGUF in auto)
    bool                  multi_    = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_MULTI");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  gdnx_     = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_GDNX");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  hcfast_   = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_HCFAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  decmm_    = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_DECMM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  attnfast_ = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_ATTNFAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  gdnfast_  = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_GDNFAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  gemmtc_   = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_GEMMTC");
        return e == nullptr || std::atoi(e) != 0;
    }();
#if !defined(Q4_GPU_HIP)
    int32_t               tc_min_t_env_ = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_TC_MIN_T");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    int32_t               pftc_min_t_env_ = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_PFTC_MIN_T");
        return e != nullptr ? std::atoi(e) : 0;
    }();
#endif
    // Default-on switch for decoupled wide-row routed-expert fast MoE (IQ4_XS/IQ4_NL/Q5_K/Q6_K/Q8_0 zero-LDS dp4a;
    // MAYA_Q4_GPU_MOE_WIDE=0 turns it off; --repeatable always stays on the canonical path).
    bool                  moe_wide_ = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_MOE_WIDE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    // Fast A8 dp4a / FP16 TC path for FITQ 1.0 (on by default when not --repeatable; 0 forces canonical FP32).
    bool                  fitq_fast_ = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_FITQ_FAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    // Chunk-parallel WY GDP prefill (on by default when not --repeatable; MAYA_NC_GDP_WY=0 forces pf64 fallback).
    bool                  nc_gdp_wy_ = [] {
        const char * e = std::getenv("MAYA_NC_GDP_WY");
        return e == nullptr || std::atoi(e) != 0;
    }();
    // Q-tiled dense causal prefill DSA attention (on by default when not --repeatable; MAYA_NC_DSA_PF=0 disables).
    bool                  nc_dsa_pf_ = [] {
        const char * e = std::getenv("MAYA_NC_DSA_PF");
        return e == nullptr || std::atoi(e) != 0;
    }();
#endif
    int32_t               res16_mode_ = [] {
        const char * e = std::getenv("MAYA_Q4_RES16");
        if (e == nullptr || *e == '\0' || std::strcmp(e, "fp16") == 0 || std::strcmp(e, "2") == 0) {
            return 2;
        }
        if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "1") == 0) {
            return 1;
        }
        return 0;
    }();
    uint32_t              prec2_    = fast_prec2_env();  // the classes whose fast GEMV runs at prec 2 (bit-for-bit closer)
    struct moe_pf_bufs {
        int32_t * i32     = nullptr;
        uint64_t  cap_i32 = 0;
        float *   x       = nullptr;
        uint64_t  cap_x   = 0;
        float *   out     = nullptr;
        uint64_t  cap_out = 0;
        // Single-chunk bucket cache shared between moe_pf_run_gu_clamp and the immediately following moe_pf_run_down.
        const int32_t * last_sel      = nullptr;
        int32_t         last_T        = 0;
        int32_t         last_k0       = 0;
        int32_t         last_n_expert = 0;
        int32_t         last_ntile    = 0;
        bool            bucket_valid  = false;
        // Dedicated NemoChonk w1 X_f16 + inv_cs cache: survives the w2 grouped GEMM that clobbers tc_buf x16, so
        // multi-bank staged banks of one layer (q4a_nc::slot == 1) skip re-converting the unchanged latent input.
        uint16_t *      w1_x16        = nullptr;
        uint64_t        cap_w1_x16    = 0;
        float *         w1_cs         = nullptr;
        uint64_t        cap_w1_cs     = 0;
        const float *   w1_x_src      = nullptr;
        int32_t         w1_x_rows     = 0;
        int32_t         w1_x_n_in     = 0;
        int32_t         w1_x_ldx      = 0;
        int32_t         w1_x_fmt      = 0;  // 0 = pf_tc f16, 1 = sm120a mxfp8, 2 = sm120a nvfp4
        bool            w1_x_valid    = false;
        // Chunk-parallel WY GDP prefill workspace (q4g_nc_gdp_wy).
        float *         gdp_wy        = nullptr;
        uint64_t        cap_gdp_wy    = 0;
        // Blackwell sm_120a fused MXFP4 MoE-up + clamped ReLU^2 + MXFP8 cache (#2009).
        uint8_t *       sm120a_relu2_buf    = nullptr;
        uint64_t        cap_sm120a_relu2_b  = 0;
        uint64_t        sm120a_relu2_fp8_b  = 0;
        float *         sm120a_relu2_act    = nullptr;
        int32_t         sm120a_relu2_rows   = 0;
        int32_t         sm120a_relu2_cols   = 0;
        q4g_stream_t    sm120a_relu2_st     = nullptr;
        bool            sm120a_relu2_valid  = false;
    };
    std::vector<moe_pf_bufs> moe_pf_;

    static bool moe_pf_w_ok(const q4_wdesc & w) {
        if (w.type == q4::T_FITQ || !q4g_gemm_supported(w.type) || w.n_in <= 0 || w.n_out <= 0 ||
            (w.data == nullptr && w.experts == nullptr)) {
            return false;
        }
        int qk = 0, bytes = 0;
        if (!q4d_block_of(w.type, qk, bytes) || (w.n_in % qk) != 0) {
            return false;
        }
        return w.row_bytes == (uint64_t) (w.n_in / qk) * (uint64_t) bytes;
    }

    void bump_graph_scratch_gen_locked(int dev) {
        if (dev < 0) return;
        if ((size_t) dev >= graph_scratch_gen_.size()) {
            graph_scratch_gen_.resize((size_t) dev + 1, 0u);
        }
        graph_scratch_gen_[(size_t) dev] += 1u;
    }

    void validate_fitq_mm_operand(const q4a_mm & a, const char * who) const {
        q4g_fitq_validate_mm(a, who);
        if (a.epi == q4_epi_hc_combine && a.T > 0 && a.w.n_out > 0 && a.ldy > 0) {
            uint64_t avail = 0ull;
            const uint64_t need_y   = static_cast<uint64_t>(a.T) * static_cast<uint64_t>(a.ldy) * sizeof(float);
            const uint64_t need_inj = static_cast<uint64_t>(a.T) * 4ull * sizeof(float);
            if (a.y != nullptr && tracked_backing_bytes(a.y, avail) && avail < need_y) {
                throw q4::error(std::string(who) + ": FITQ q4_epi_hc_combine residual backing shorter than T * ldy");
            }
            if (a.col_scale != nullptr && tracked_backing_bytes(a.col_scale, avail) && avail < need_inj) {
                throw q4::error(std::string(who) + ": FITQ q4_epi_hc_combine col_scale backing shorter than 4 * T");
            }
        }
    }

    template <typename T>
    void clear_or_retire_dev_buf(int dev, T *& field, uint64_t & cap_field) {
        T * p     = field;
        field     = nullptr;
        cap_field = 0;
        if (p == nullptr) return;
        bump_graph_scratch_gen_locked(dev);
        const bool retain = (live_graphs_or_captures() > 0);
        if (retain) {
            if ((size_t) dev < retired_aux_.size()) {
                retired_aux_[(size_t) dev].push_back(static_cast<void *>(p));
            }
            return;
        }
        try {
            release(dev, p, q4_mem::device);
        } catch (...) {
            if ((size_t) dev < retired_aux_.size()) {
                retired_aux_[(size_t) dev].push_back(static_cast<void *>(p));
            }
            throw;
        }
    }

    template <typename T>
    void replace_dev_buf_locked(int dev, T *& field, uint64_t & cap_field, uint64_t new_cap) {
        if (new_cap == 0u || cap_field >= new_cap) return;
        if (new_cap > (uint64_t) (SIZE_MAX / sizeof(T))) {
            throw q4::error("q4g_ops: scratch byte-count overflow");
        }
        T * new_ptr = static_cast<T *>(alloc(dev, (size_t) new_cap * sizeof(T), q4_mem::device));
        T * old_ptr = field;
        const bool retain = (old_ptr != nullptr && live_graphs_or_captures() > 0);
        if (old_ptr != nullptr) {
            try {
                if ((size_t) dev < retired_aux_.size()) {
                    retired_aux_[(size_t) dev].reserve(retired_aux_[(size_t) dev].size() + 1u);
                }
                if (!retain) {
                    for (int q = 0; q < q4_n_queues; ++q) {
                        q4g_ops_base::sync(q4_launch{dev, q});
                    }
                }
            } catch (...) {
                release(dev, new_ptr, q4_mem::device);
                throw;
            }
        }
        field     = new_ptr;
        cap_field = new_cap;
        bump_graph_scratch_gen_locked(dev);
        if (old_ptr != nullptr) {
            if (retain) {
                retired_aux_[(size_t) dev].push_back(static_cast<void *>(old_ptr));
            } else {
                try {
                    release(dev, old_ptr, q4_mem::device);
                } catch (...) {
                    retired_aux_[(size_t) dev].push_back(static_cast<void *>(old_ptr));
                    throw;
                }
            }
        }
    }

    int32_t * moe_pf_i32(int dev, uint64_t need) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) {
            throw q4::error("q4g_ops::moe_pf_i32: invalid device ordinal");
        }
        moe_pf_bufs & b = moe_pf_[(size_t) dev];
        replace_dev_buf_locked(dev, b.i32, b.cap_i32, need);
        return b.i32;
    }
    float * moe_pf_x_buf(int dev, uint64_t need) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) {
            throw q4::error("q4g_ops::moe_pf_x_buf: invalid device ordinal");
        }
        moe_pf_bufs & b = moe_pf_[(size_t) dev];
        replace_dev_buf_locked(dev, b.x, b.cap_x, need);
        return b.x;
    }
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    // Returns the dedicated NemoChonk w1 quantized-X scratch; `reuse` is true only when the caller vouches that x is
    // unchanged (want_reuse) and the cache still holds the same (x, shape, fmt) conversion without reallocation.
    q4g_tc_bufs nc_w1_x_bufs(int dev, const float * x, int32_t ldx, int32_t x_rows, int32_t n_in, uint64_t need_x16,
                             uint64_t need_cs, int32_t fmt, bool want_reuse, bool & reuse) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) {
            throw q4::error("q4g_ops::nc_w1_x_bufs: invalid device ordinal");
        }
        moe_pf_bufs & b = moe_pf_[(size_t) dev];
        if (b.cap_w1_x16 < need_x16 || (need_cs > 0u && b.cap_w1_cs < need_cs)) {
            b.w1_x_valid = false;
        }
        replace_dev_buf_locked(dev, b.w1_x16, b.cap_w1_x16, need_x16);
        if (need_cs > 0u) {
            replace_dev_buf_locked(dev, b.w1_cs, b.cap_w1_cs, need_cs);
        }
        reuse = want_reuse && b.w1_x_valid && b.w1_x_fmt == fmt && b.w1_x_src == x && b.w1_x_rows == x_rows &&
                b.w1_x_n_in == n_in && b.w1_x_ldx == ldx;
        b.w1_x_src   = x;
        b.w1_x_rows  = x_rows;
        b.w1_x_n_in  = n_in;
        b.w1_x_ldx   = ldx;
        b.w1_x_fmt   = fmt;
        b.w1_x_valid = true;
        q4g_tc_bufs tb{};
        tb.x16     = b.w1_x16;
        tb.cap_x16 = b.cap_w1_x16;
        tb.inv_cs  = b.w1_cs;
        tb.cap_cs  = b.cap_w1_cs;
        return tb;
    }
    void nc_w1_x_invalidate(int dev) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev >= 0 && (size_t) dev < moe_pf_.size()) {
            moe_pf_[(size_t) dev].w1_x_valid = false;
        }
    }
    float * nc_gdp_wy_buf(int dev, uint64_t need) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) {
            throw q4::error("q4g_ops::nc_gdp_wy_buf: invalid device ordinal");
        }
        moe_pf_bufs & b = moe_pf_[(size_t) dev];
        replace_dev_buf_locked(dev, b.gdp_wy, b.cap_gdp_wy, need);
        return b.gdp_wy;
    }
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
    void materialize_sm120a_relu2_mxfp8(q4g_stream_t s, const uint8_t * fp8, const uint8_t * sf,
                                        float * dst, int32_t n_rows, int32_t n_cols) {
        if (fp8 == nullptr || sf == nullptr || dst == nullptr || n_rows <= 0 || n_cols <= 0) return;
        const int64_t tot = (int64_t) n_rows * (int64_t) n_cols;
        const unsigned gx = (unsigned) ((tot + 255) / 256);
        Q4_LAUNCH((&q4g_mxfp8_to_f32_kernel), dim3(gx, 1u, 1u), dim3(256u), 0u, s, fp8, sf, dst, n_rows, n_cols);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    void flush_sm120a_relu2_cache(const q4_launch & l) {
        if (l.dev < 0 || (size_t) l.dev >= moe_pf_.size()) return;
        uint8_t * fp8 = nullptr;
        uint8_t * sf  = nullptr;
        float *   dst = nullptr;
        int32_t   nr = 0, nc = 0;
        q4g_stream_t st_rec = nullptr;
        {
            std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
            moe_pf_bufs & b = moe_pf_[(size_t) l.dev];
            if (!b.sm120a_relu2_valid) return;
            fp8    = b.sm120a_relu2_buf;
            sf     = (fp8 != nullptr) ? (fp8 + b.sm120a_relu2_fp8_b) : nullptr;
            dst    = b.sm120a_relu2_act;
            nr     = b.sm120a_relu2_rows;
            nc     = b.sm120a_relu2_cols;
            st_rec = b.sm120a_relu2_st;
            b.sm120a_relu2_valid = false;
        }
        materialize_sm120a_relu2_mxfp8(st_rec != nullptr ? st_rec : st(l), fp8, sf, dst, nr, nc);
    }
    bool take_sm120a_relu2_mxfp8(int dev, q4g_stream_t s, const float * act, int32_t n_rows, int32_t n_cols,
                                 uint8_t *& fp8_out, uint8_t *& sf_out) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) return false;
        moe_pf_bufs & b = moe_pf_[(size_t) dev];
        if (!b.sm120a_relu2_valid || b.sm120a_relu2_buf == nullptr || b.sm120a_relu2_st != s ||
            b.sm120a_relu2_act != act || b.sm120a_relu2_rows != n_rows || b.sm120a_relu2_cols != n_cols) {
            return false;
        }
        fp8_out              = b.sm120a_relu2_buf;
        sf_out               = b.sm120a_relu2_buf + b.sm120a_relu2_fp8_b;
        b.sm120a_relu2_valid = false;
        return true;
    }
    void alloc_sm120a_relu2_buf(int dev, uint64_t fp8_b, uint64_t sf_b, uint8_t *& fp8_out, uint8_t *& sf_out) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) {
            throw q4::error("q4g_ops::alloc_sm120a_relu2_buf: invalid device ordinal");
        }
        moe_pf_bufs & b = moe_pf_[(size_t) dev];
        replace_dev_buf_locked(dev, b.sm120a_relu2_buf, b.cap_sm120a_relu2_b, fp8_b + sf_b);
        fp8_out = b.sm120a_relu2_buf;
        sf_out  = b.sm120a_relu2_buf + fp8_b;
    }
    void set_sm120a_relu2_cache(int dev, q4g_stream_t s, float * act, int32_t n_rows, int32_t n_cols, uint64_t fp8_b) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) return;
        moe_pf_bufs & b      = moe_pf_[(size_t) dev];
        b.sm120a_relu2_fp8_b = fp8_b;
        b.sm120a_relu2_act   = act;
        b.sm120a_relu2_rows  = n_rows;
        b.sm120a_relu2_cols  = n_cols;
        b.sm120a_relu2_st    = s;
        b.sm120a_relu2_valid = true;
    }
#endif
#endif
    float * moe_pf_out_buf(int dev, uint64_t need) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= moe_pf_.size()) {
            throw q4::error("q4g_ops::moe_pf_out_buf: invalid device ordinal");
        }
        moe_pf_bufs & b = moe_pf_[(size_t) dev];
        replace_dev_buf_locked(dev, b.out, b.cap_out, need);
        return b.out;
    }

    static int32_t moe_pf_chunk_t(int32_t T, int32_t k0, int32_t n_expert) {
        const int32_t by_slots = (k0 > 0) ? (32768 / k0) : 1;
        const int32_t max_tiles = 65535 - n_expert - 1;
        const int32_t by_tiles = (max_tiles > 0 && k0 > 0) ? (int32_t) (((int64_t) max_tiles * 64) / k0) : 1;
        int32_t c = by_slots < by_tiles ? by_slots : by_tiles;
        if (c < 1) c = 1;
        return T < c ? T : c;
    }

    void check_tracked_min(const void * ptr, uint64_t need_bytes, const char * who) const {
        uint64_t avail = 0ull;
        if (ptr != nullptr && need_bytes > 0ull && tracked_backing_bytes(ptr, avail) && avail < need_bytes) {
            throw q4::error(std::string(who) + ": backing allocation shorter than required extent");
        }
    }

    void check_ds4_moe_proj_backing(const q4_launch & l, const q4a_ds4 & a) const {
        const uint64_t min_es   = static_cast<uint64_t>(a.w_g.n_out) * a.w_g.row_bytes;
        const uint64_t w_span_b = (a.n_expert > 1)
                                      ? (static_cast<uint64_t>(a.n_expert - 1) * a.w_g.expert_stride + min_es)
                                      : min_es;
        const uint64_t t_tk     = static_cast<uint64_t>(a.T) * static_cast<uint64_t>(a.top_k);
        const uint64_t x_rows   = (a.mode == 2) ? t_tk : static_cast<uint64_t>(a.T);
        const uint64_t x_b      = x_rows * static_cast<uint64_t>(a.w_g.n_in) * sizeof(float);
        const uint64_t out_b    = t_tk * static_cast<uint64_t>(a.w_g.n_out) * sizeof(float);
        const uint64_t sel_b    = t_tk * sizeof(int32_t);
        check_tracked_min(a.x, x_b, "ds4_ext: moe_proj x");
        check_tracked_min(a.out, out_b, "ds4_ext: moe_proj out");
        if (a.mode != 2) {
            check_tracked_min(a.sel_in, sel_b, "ds4_ext: moe_proj sel_in");
        }
        if (a.mode == 2 || a.w_g.experts == nullptr) {
            check_tracked_min(a.w_g.data, w_span_b, "ds4_ext: moe_proj weight");
        } else {
            check_expert_table_backing(l, a.w_g.experts, a.n_expert, min_es, a.out, out_b, "ds4_ext: moe_proj");
        }
        if (a.mode == 2 && a.out2 != nullptr) {
            if (a.n_vec < 0) {
                throw q4::error("ds4_ext: moe_proj q8 scratch n_vec must be non-negative");
            }
            if (a.n_vec > 0) {
                const uint64_t n_vec_f = static_cast<uint64_t>(a.n_vec);
                if (n_vec_f > UINT64_MAX / sizeof(float)) {
                    throw q4::error("ds4_ext: moe_proj q8 scratch byte extent overflow");
                }
                check_tracked_min(a.out2, n_vec_f * sizeof(float), "ds4_ext: moe_proj q8 scratch");
            }
        }
    }

    void check_hy4_moe_gu_clamp_backing(const q4_launch & l, const q4a_hy4 & a) const {
        const uint64_t min_es_g = static_cast<uint64_t>(a.w_g.n_out) * a.w_g.row_bytes;
        const uint64_t min_es_u = static_cast<uint64_t>(a.w_u.n_out) * a.w_u.row_bytes;
        const uint64_t wg_span  = (a.n_expert > 1)
                                      ? (static_cast<uint64_t>(a.n_expert - 1) * a.w_g.expert_stride + min_es_g)
                                      : min_es_g;
        const uint64_t wu_span  = (a.n_expert > 1)
                                      ? (static_cast<uint64_t>(a.n_expert - 1) * a.w_u.expert_stride + min_es_u)
                                      : min_es_u;
        const uint64_t tk       = static_cast<uint64_t>(a.T) * static_cast<uint64_t>(a.top_k);
        const uint64_t x_b      = static_cast<uint64_t>(a.T) * static_cast<uint64_t>(a.w_g.n_in) * sizeof(float);
        const uint64_t sel_b    = tk * sizeof(int32_t);
        const uint64_t out_b    = tk * static_cast<uint64_t>(a.w_g.n_out) * sizeof(float);
        check_tracked_min(a.x, x_b, "hy4_ext: moe_gu_clamp x");
        check_tracked_min(a.sel_idx, sel_b, "hy4_ext: moe_gu_clamp sel_idx");
        check_tracked_min(a.out, out_b, "hy4_ext: moe_gu_clamp out");
        if (a.w_g.experts == nullptr) {
            check_tracked_min(a.w_g.data, wg_span, "hy4_ext: moe_gu_clamp w_g");
        } else {
            check_expert_table_backing(l, a.w_g.experts, a.n_expert, min_es_g, a.out, out_b, "hy4_ext: moe_gu_clamp w_g");
        }
        if (a.w_u.experts == nullptr) {
            check_tracked_min(a.w_u.data, wu_span, "hy4_ext: moe_gu_clamp w_u");
        } else {
            check_expert_table_backing(l, a.w_u.experts, a.n_expert, min_es_u, a.out, out_b, "hy4_ext: moe_gu_clamp w_u");
        }
        if (a.mode == 1 && a.w_g.type == q4::T_Q4_0 && a.x2 != nullptr) {
            const uint64_t x2_b = static_cast<uint64_t>(a.T) * static_cast<uint64_t>(a.w_g.n_in) +
                                  static_cast<uint64_t>(a.T) * static_cast<uint64_t>(a.w_g.n_in >> 5) * 2ull * sizeof(float);
            check_tracked_min(a.x2, x2_b, "hy4_ext: moe_gu_clamp prequantized x2");
        }
    }

    void check_hy4_head_mm_backing(const q4a_hy4 & a) const {
        const uint64_t min_es = static_cast<uint64_t>(a.w_g.n_out) * a.w_g.row_bytes;
        const uint64_t w_span = (a.H > 1) ? (static_cast<uint64_t>(a.H - 1) * a.w_g.expert_stride + min_es) : min_es;
        const uint64_t th     = static_cast<uint64_t>(a.T) * static_cast<uint64_t>(a.H);
        const uint64_t x_b    = th * static_cast<uint64_t>(a.ldx_h) * sizeof(float);
        const uint64_t y_b    = th * static_cast<uint64_t>(a.ldy_h) * sizeof(float);
        check_tracked_min(a.x, x_b, "hy4_ext: head_mm x");
        check_tracked_min(a.out, y_b, "hy4_ext: head_mm out");
        check_tracked_min(a.w_g.data, w_span, "hy4_ext: head_mm weight");
    }

    bool moe_pf_grouped_mm(const q4_launch & l, const q4_wdesc & w, const float * x, int32_t ldx, int32_t x_div,
                           int32_t x_rows, float * y, int32_t ldy, int32_t T_slots, const int32_t * bucket,
                           const int32_t * tiles, int32_t ntile, bool apply_w_scale, bool reuse_x,
                           bool fuse_swiglu, float clamp_limit, bool fuse_sqrelu,
                           int32_t max_experts, int32_t nc_w1_x = 0, const int32_t * x_sel = nullptr) {
        if (max_experts <= 0) {
            throw q4::error("GPU backend: moe_pf_grouped_mm requires positive max_experts");
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const int64_t x_r = std::max<int64_t>(x_rows, (x_div > 1) ? 1 : T_slots);
            const int64_t y_r = std::max<int64_t>(T_slots, (x_div == 1) ? x_rows : T_slots);
            moe_x_before_rw(l, x, mat_span_bytes(x_r, w.n_in, ldx), nullptr, 0,
                            y, mat_span_bytes(y_r, w.n_out, ldy), false);
        }
#else
        (void) x_sel;
#endif
        const q4g_stream_t s = st(l);
        const int64_t phys_slots_i64 =
            (x_div > 1) ? ((int64_t) x_rows * (int64_t) x_div) : (int64_t) std::max<int32_t>(x_rows, T_slots);
        q4a_mm am{};
        am.w       = w;
        am.x       = x;
        am.ldx     = ldx;
        am.y       = y;
        am.ldy     = ldy;
        am.T       = T_slots;
        am.cols        = bucket;
        am.tiles       = tiles;
        am.n_tiles     = ntile;
        am.max_experts = max_experts;
        am.max_slots   = (phys_slots_i64 > T_slots && phys_slots_i64 <= INT32_MAX) ? (int32_t) phys_slots_i64 : 0;
        if (apply_w_scale && w.type != q4::T_F8_E4M3 && w.scale != 1.0f) {
            am.epi   = q4_epi_scale;
            am.alpha = w.scale;
        }
        if (x_div > 1) {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
            const int g = gemm_env();
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            if (sm120a_native_allowed(l, am.T, true) && am.w.type == q4::T_MXFP4 && (am.w.n_in % 64) == 0 &&
                am.n_tiles > 0 && x_rows > 0) {
                q4a_check_pf_gemm(am, "moe_pf_sm120a");
                const uint64_t fp8_b = ((uint64_t) x_rows * (uint64_t) am.w.n_in + 255ull) & ~255ull;
                const uint64_t sf_b  = (uint64_t) x_rows * (uint64_t) (am.w.n_in >> 5);
                const uint64_t x16_n = (fp8_b + sf_b + 1ull) / 2ull;
                bool           rx    = reuse_x;
                q4g_tc_bufs    tb    = (nc_w1_x != 0)
                                           ? nc_w1_x_bufs(l.dev, x, ldx, x_rows, am.w.n_in, x16_n, 0u, 1, nc_w1_x == 2, rx)
                                           : tc_buf(l.dev, 0, x16_n, 0, 0, 0, false);
                uint8_t *      x_fp8 = reinterpret_cast<uint8_t *>(tb.x16);
                uint8_t *      x_sf  = x_fp8 + fp8_b;
                if (!rx) {
                    q4g_sm120a::launch_quant_f32_to_mxfp8(x, ldx, x_rows, am.w.n_in, x_fp8, x_sf, s);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                if (fuse_sqrelu && (am.w.n_out & 31) == 0 && am.y != nullptr && am.w.experts == nullptr &&
                    nc_w1_x != 0) {
                    const uint64_t out_fp8_b = (((uint64_t) am.T * (uint64_t) am.w.n_out) + 255ull) & ~255ull;
                    const uint64_t out_sf_b  = (uint64_t) am.T * (uint64_t) (am.w.n_out >> 5);
                    uint8_t *      out_fp8   = nullptr;
                    uint8_t *      out_sf    = nullptr;
                    alloc_sm120a_relu2_buf(l.dev, out_fp8_b, out_sf_b, out_fp8, out_sf);
                    if (q4g_sm120a_mxfp4_moe_up_relu2_mxfp8(s, &am, x_div, x_rows, x_fp8, x_sf,
                                                            out_fp8, out_sf, clamp_limit)) {
                        set_sm120a_relu2_cache(l.dev, s, am.y, am.T, am.w.n_out, out_fp8_b);
                        return true;
                    }
                }
                q4g_sm120a::launch_grouped_mxfp4_w4a8(am, x_div, x_rows, x_fp8, x_sf, s);
                Q4G_CHECK(Q4G(GetLastError)());
                return false;
            }
            if (sm120a_native_allowed(l, am.T, true) && am.w.type == q4::T_NVFP4 && (am.w.n_in % 64) == 0 &&
                am.n_tiles > 0) {
                q4a_check_pf_gemm(am, "moe_pf_sm120a");
                const uint64_t need_b  = q4g_sm120a::nvfp4_act_bytes(x_rows, am.w.n_in, true);
                const uint64_t x16_n   = (need_b + 1ull) / 2ull;
                bool           rx      = reuse_x;
                q4g_tc_bufs    tb      = (nc_w1_x != 0)
                                             ? nc_w1_x_bufs(l.dev, x, ldx, x_rows, am.w.n_in, x16_n, 0u, 2, nc_w1_x == 2, rx)
                                             : tc_buf(l.dev, 0, x16_n, 0, 0, 0, false);
                uint8_t * const scratch = reinterpret_cast<uint8_t *>(tb.x16);
                if (!rx) {
                    q4g_sm120a::launch_quant_f32_to_nvfp4(x, ldx, x_rows, am.w.n_in, scratch, true, s);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                q4g_sm120a::launch_grouped_nvfp4_mxf4nvf4(am, x_div, scratch, x_rows, true, s);
                Q4G_CHECK(Q4G(GetLastError)());
                return false;
            }
#endif
#if defined(Q4_GPU_HIP)
            const int32_t min_t = 1;
#else
            const int32_t min_t = moe_pftc_min_t(l.dev);
#endif
            if (l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ && g == 0 && am.T >= min_t &&
                dev_pf_tc(l.dev)) {
                const int64_t  ldk   = q4k_tc_ldk(am.w.n_in);
                const uint64_t x16_n = (uint64_t) x_rows * (uint64_t) ldk;
                const uint64_t cs_n  = (uint64_t) x_rows;
                bool           rx    = reuse_x;
                q4g_tc_bufs    tb    = (nc_w1_x != 0)
                                           ? nc_w1_x_bufs(l.dev, x, ldx, x_rows, am.w.n_in, x16_n, cs_n, 0, nc_w1_x == 2, rx)
                                           : tc_buf(l.dev, 0, x16_n, 0, cs_n, 0, false);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                q4g_pf_tc(s, am, tb, rx, x_div, fuse_swiglu, x_rows, clamp_limit, fuse_sqrelu, nullptr, 0,
                          max_experts, x_sel);
                return (fuse_swiglu || fuse_sqrelu);
#else
                // CUDA Ampere (sm_80+) and Volta/Turing (sm_70/75) pf_tc epilogues implement fuse_swiglu == 1 (clamped
                // SwiGLU) and == 2 (soft-clamped squared ReLU) for every Q4_WTYPES decoder.
                const bool fsw = fuse_swiglu && q4g_pf_tc_fused_swiglu_policy(gpu_caps(l.dev).cc,
                                                                              q4g_pf_tc_sm80_enabled(), w.type, w.type);
                const bool fsq = fuse_sqrelu && !fsw;
                q4g_pf_tc(s, am, tb, rx, x_div, fsw, x_rows, (fsw || fsq) ? clamp_limit : 0.0f, fsq, nullptr, 0,
                          max_experts, x_sel);
                return (fsw || fsq);
#endif
            }
#endif
            (void) nc_w1_x;
            float * x_slot = moe_pf_x_buf(
                l.dev, (uint64_t) std::max<int64_t>(T_slots, phys_slots_i64) * (uint64_t) am.w.n_in);
            if (!reuse_x) {
                q4a_moe_pf_epi gx{};
                gx.x    = x;
                gx.out  = x_slot;
                gx.T    = x_rows;
                gx.k0   = x_div;
                gx.n_in = am.w.n_in;
                gx.ldx  = ldx;
                q4g_moe_pf_gather_x(s, gx);
            }
            am.x   = x_slot;
            am.ldx = am.w.n_in;
        } else {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
            const int g = gemm_env();
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            const bool want_sm120 = sm120a_native_allowed(l, am.T, true) &&
                                    (am.w.type == q4::T_MXFP4 || am.w.type == q4::T_NVFP4) &&
                                    (am.w.n_in % 64) == 0 && am.n_tiles > 0 &&
                                    (am.epi == q4_epi_none || am.epi == q4_epi_scale || am.epi == q4_epi_col);
#else
            const bool want_sm120 = false;
#endif
#if defined(Q4_GPU_HIP)
            const int32_t min_t = 1;
#else
            const int32_t min_t = moe_pftc_min_t(l.dev);
#endif
            if (!want_sm120 && l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ && g == 0 &&
                am.T >= min_t && dev_pf_tc(l.dev)) {
                const int32_t       phys_rows = (x_rows > am.T) ? x_rows : am.T;
                const int64_t       ldk       = q4k_tc_ldk(am.w.n_in);
                const q4g_tc_bufs & tb =
                    tc_buf(l.dev, 0, (uint64_t) phys_rows * (uint64_t) ldk, 0, (uint64_t) phys_rows, 0, false);
                q4g_pf_tc(s, am, tb, reuse_x, 1, false, phys_rows, 0.0f, false, nullptr, 0, max_experts, x_sel);
                return false;
            }
#endif
        }
        (void) fuse_swiglu; (void) clamp_limit; (void) fuse_sqrelu; (void) max_experts;
        mm(l, am);
        return false;
    }

    void moe_pf_run_gu_clamp(const q4_launch & l, const q4_wdesc & w_g, const q4_wdesc & w_u, bool fused,
                             const float * x, const int32_t * sel, float * out, int32_t T, int32_t top_k,
                             int32_t n_expert, float limit) {
        const q4g_stream_t s     = st(l);
        const int32_t      n_in  = w_g.n_in;
        const int32_t      n_out = fused ? (w_g.n_out >> 1) : w_g.n_out;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const bool out_full = w_g.experts == nullptr && (fused || w_u.experts == nullptr) &&
                                  T > 0 && top_k > 0 && n_out > 0;
            moe_x_before_rw(l,
                            x, (T > 0 && n_in > 0) ? (size_t) T * (size_t) n_in * sizeof(float) : 0u,
                            sel, (T > 0 && top_k > 0) ? (size_t) T * (size_t) top_k * sizeof(int32_t) : 0u,
                            out, (T > 0 && top_k > 0 && n_out > 0) ? (size_t) T * (size_t) top_k * (size_t) n_out * sizeof(float) : 0u,
                            out_full);
        }
#endif
        const int32_t      step  = moe_pf_chunk_t(T, top_k, n_expert);
        for (int32_t t0 = 0; t0 < T; t0 += step) {
            const int32_t   tc      = (T - t0 < step) ? (T - t0) : step;
            const int32_t   t_slots = tc * top_k;
            const int32_t   ntile   = q4a_moe_tile_cap(tc, top_k, n_expert);
            const uint64_t  need_i  = (uint64_t) n_expert + 3ull * (uint64_t) ntile + (uint64_t) t_slots;
            int32_t * const counts  = moe_pf_i32(l.dev, need_i);
            int32_t * const tiles   = counts + n_expert;
            int32_t * const bucket  = tiles + 3 * (int64_t) ntile;
            const int32_t * sel_c   = sel + (int64_t) t0 * top_k;
            const float *   x_c     = x + (int64_t) t0 * n_in;
            float *         out_c   = out + (int64_t) t0 * top_k * n_out;
            q4g_moe_pf_bucket(s, sel_c, top_k, tc, top_k, top_k, n_expert, counts, tiles, bucket, ntile);
            if ((size_t) l.dev < moe_pf_.size()) {
                moe_pf_bufs & mb = moe_pf_[(size_t) l.dev];
                mb.last_sel      = sel_c;
                mb.last_T        = tc;
                mb.last_k0       = top_k;
                mb.last_n_expert = n_expert;
                mb.last_ntile    = ntile;
                mb.bucket_valid  = (step >= T);
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            if (sm120a_native_allowed(l, t_slots, true) && w_g.type == q4::T_MXFP4 &&
                (fused || w_u.type == q4::T_MXFP4) && (n_in % 64) == 0 && ntile > 0) {
                tls().moe_x.reset_ready();
                q4a_mm ag{};
                ag.w       = w_g;
                ag.x       = x_c;
                ag.ldx     = n_in;
                ag.y       = out_c;
                ag.ldy     = n_out;
                ag.T       = t_slots;
                ag.cols        = bucket;
                ag.tiles       = tiles;
                ag.n_tiles     = ntile;
                ag.max_experts = n_expert;
                if (w_g.scale != 1.0f) {
                    ag.epi   = q4_epi_scale;
                    ag.alpha = w_g.scale;
                }
                q4a_mm ag_chk = ag;
                if (fused) {
                    ag_chk.w.n_out = n_out;
                }
                q4a_check_pf_gemm(ag_chk, "moe_pf_swiglu_sm120a");
                q4a_mm au{};
                if (!fused) {
                    au       = ag;
                    au.w     = w_u;
                    au.epi   = (w_u.scale != 1.0f) ? q4_epi_scale : q4_epi_none;
                    au.alpha = (w_u.scale != 1.0f) ? w_u.scale : 1.0f;
                    q4a_check_pf_gemm(au, "moe_pf_swiglu_sm120a");
                }
                const uint64_t      fp8_b = ((uint64_t) tc * (uint64_t) n_in + 255ull) & ~255ull;
                const uint64_t      sf_b  = (uint64_t) tc * (uint64_t) (n_in >> 5);
                const uint64_t      x16_n = (fp8_b + sf_b + 1ull) / 2ull;
                const q4g_tc_bufs & tb    = tc_buf(l.dev, 0, x16_n, 0, 0, 0, false);
                uint8_t * const     x_fp8 = reinterpret_cast<uint8_t *>(tb.x16);
                uint8_t * const     x_sf  = x_fp8 + fp8_b;
                q4g_sm120a::launch_quant_f32_to_mxfp8(x_c, n_in, tc, n_in, x_fp8, x_sf, s);
                Q4G_CHECK(Q4G(GetLastError)());
                q4g_sm120a::launch_grouped_mxfp4_w4a8_swiglu(ag, au, top_k, x_fp8, x_sf, limit, fused, s);
                Q4G_CHECK(Q4G(GetLastError)());
                continue;
            }
#endif
            if (fused) {
                float * const tmp_gu = moe_pf_out_buf(l.dev, (uint64_t) t_slots * 2ull * (uint64_t) n_out);
                moe_pf_grouped_mm(l, w_g, x_c, n_in, top_k, tc, tmp_gu, 2 * n_out, t_slots, bucket, tiles, ntile, true, false,
                                  false, 0.0f, false, n_expert);
                q4a_moe_pf_epi ep{};
                ep.x     = tmp_gu;
                ep.x2    = tmp_gu + n_out;
                ep.out   = out_c;
                ep.T     = t_slots;
                ep.n_out = n_out;
                ep.ldx   = 2 * n_out;
                ep.ldx2  = 2 * n_out;
                ep.ldo   = n_out;
                ep.limit = limit;
                q4g_moe_pf_swiglu_clamp(s, ep);
            } else {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                const bool use_q4_0_imma =
                    q4g_pf_tc_sm80_enabled() && l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ &&
                    gemm_env() == 0 && dev_pf_tc(l.dev) && t_slots >= pftc_min_t(l.dev) &&
                    w_g.type == q4::T_Q4_0 && w_u.type == q4::T_Q4_0 && (n_in & 31) == 0;
                if (use_q4_0_imma) {
                    const uint64_t xq_b = (((uint64_t) tc * (uint64_t) n_in) + 15ull) & ~15ull;
                    const uint64_t xd_b = (uint64_t) tc * (uint64_t) (n_in >> 5) * sizeof(float);
                    const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (xq_b + xd_b + 1ull) / 2ull, 0, 0, 0, false);
                    q4g_pf_tc_q4_0_imma_gu(s, w_g, w_u, x_c, n_in, tc, top_k, out_c, n_out, t_slots, bucket, tiles,
                                           ntile, limit, tb, n_expert);
                    continue;
                }
                // J13: Enforce the same SM 70 6-type rollout filter for fused SwiGLU as narrow-tile selection,
                // paired with N4's q4g_pf_tc_sm80_enabled() probe and N1's !verify_window + unlocked T_MXFP4 on SM 80+.
                const bool use_fused_pf_tc =
                    q4g_pf_tc_fused_swiglu_policy(gpu_caps(l.dev).cc, q4g_pf_tc_sm80_enabled(), w_g.type, w_u.type) &&
                    l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ && gemm_env() == 0 && dev_pf_tc(l.dev) &&
                    t_slots >= pftc_min_t(l.dev);
                if (use_fused_pf_tc) {
                    const int64_t       ldk = q4k_tc_ldk(n_in);
                    const q4g_tc_bufs & tb  = tc_buf(l.dev, 0, (uint64_t) tc * (uint64_t) ldk, 0, (uint64_t) tc, 0, false);
                    q4a_mm am{};
                    am.w           = w_g;
                    am.x           = x_c;
                    am.ldx         = n_in;
                    am.y           = out_c;
                    am.ldy         = n_out;
                    am.T           = t_slots;
                    am.cols        = bucket;
                    am.tiles       = tiles;
                    am.n_tiles     = ntile;
                    am.max_experts = n_expert;
                    if (w_g.type != q4::T_F8_E4M3 && w_g.scale != 1.0f) {
                        am.epi   = q4_epi_scale;
                        am.alpha = w_g.scale;
                    }
                    q4g_pf_tc(s, am, tb, false, top_k, false, tc, 0.0f, false, nullptr, 0, n_expert, sel_c);
                    am.w     = w_u;
                    am.epi   = (w_u.type != q4::T_F8_E4M3 && w_u.scale != 1.0f) ? q4_epi_scale : q4_epi_none;
                    am.alpha = (am.epi == q4_epi_scale) ? w_u.scale : 1.0f;
                    q4g_pf_tc(s, am, tb, true, top_k, true, tc, limit, false, nullptr, 0, n_expert);
                    continue;
                }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ && gemm_env() == 0 && dev_pf_tc(l.dev) && top_k > 1) {
                    moe_pf_grouped_mm(l, w_g, x_c, n_in, top_k, tc, out_c, n_out, t_slots, bucket, tiles, ntile, true, false,
                                      false, 0.0f, false, n_expert);
                    if (moe_pf_grouped_mm(l, w_u, x_c, n_in, top_k, tc, out_c, n_out, t_slots, bucket, tiles, ntile, true,
                                          w_g.type == w_u.type, true, limit, false, n_expert)) {
                        continue;
                    }
                }
#endif
                float * const tmp_gu = moe_pf_out_buf(l.dev, (uint64_t) t_slots * 2ull * (uint64_t) n_out);
                float * const tmp_g = tmp_gu;
                float * const tmp_u = tmp_gu + (int64_t) t_slots * n_out;
                moe_pf_grouped_mm(l, w_g, x_c, n_in, top_k, tc, tmp_g, n_out, t_slots, bucket, tiles, ntile, true, false,
                                  false, 0.0f, false, n_expert, 0, sel_c);
                moe_pf_grouped_mm(l, w_u, x_c, n_in, top_k, tc, tmp_u, n_out, t_slots, bucket, tiles, ntile, true,
                                  w_g.type == w_u.type, false, 0.0f, false, n_expert);
                q4a_moe_pf_epi ep{};
                ep.x     = tmp_g;
                ep.x2    = tmp_u;
                ep.out   = out_c;
                ep.T     = t_slots;
                ep.n_out = n_out;
                ep.ldx   = n_out;
                ep.ldx2  = n_out;
                ep.ldo   = n_out;
                ep.limit = limit;
                q4g_moe_pf_swiglu_clamp(s, ep);
            }
        }
    }

    void moe_pf_run_proj(const q4_launch & l, const q4_wdesc & w, const float * x, const int32_t * sel, float * out,
                         int32_t T, int32_t top_k, int32_t n_expert) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const bool out_full = w.experts == nullptr && T > 0 && top_k > 0 && w.n_out > 0;
            moe_x_before_rw(l,
                            x, (T > 0 && w.n_in > 0) ? (size_t) T * (size_t) w.n_in * sizeof(float) : 0u,
                            sel, (T > 0 && top_k > 0) ? (size_t) T * (size_t) top_k * sizeof(int32_t) : 0u,
                            out, (T > 0 && top_k > 0 && w.n_out > 0) ? (size_t) T * (size_t) top_k * (size_t) w.n_out * sizeof(float) : 0u,
                            out_full);
        }
#endif
        const q4g_stream_t s    = st(l);
        const int32_t      step = moe_pf_chunk_t(T, top_k, n_expert);
        for (int32_t t0 = 0; t0 < T; t0 += step) {
            const int32_t   tc      = (T - t0 < step) ? (T - t0) : step;
            const int32_t   t_slots = tc * top_k;
            const int32_t   ntile   = q4a_moe_tile_cap(tc, top_k, n_expert);
            const uint64_t  need_i  = (uint64_t) n_expert + 3ull * (uint64_t) ntile + (uint64_t) t_slots;
            int32_t * const counts  = moe_pf_i32(l.dev, need_i);
            int32_t * const tiles   = counts + n_expert;
            int32_t * const bucket  = tiles + 3 * (int64_t) ntile;
            q4g_moe_pf_bucket(s, sel + (int64_t) t0 * top_k, top_k, tc, top_k, top_k, n_expert, counts, tiles, bucket,
                              ntile);
            moe_pf_grouped_mm(l, w, x + (int64_t) t0 * w.n_in, w.n_in, top_k, tc,
                              out + (int64_t) t0 * top_k * w.n_out, w.n_out, t_slots, bucket, tiles, ntile, true, false,
                              false, 0.0f, false, n_expert);
        }
    }

    void moe_pf_run_nc_w1(const q4_launch & l, const q4a_nc & a) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const bool out_full = a.w_d.experts == nullptr && a.T > 0 && a.top_k > 0 && a.w_d.n_out > 0;
            moe_x_before_rw(l,
                            a.x, (a.T > 0 && a.w_d.n_in > 0) ? (size_t) a.T * (size_t) a.w_d.n_in * sizeof(float) : 0u,
                            a.sel_idx, (a.T > 0 && a.top_k > 0) ? (size_t) a.T * (size_t) a.top_k * sizeof(int32_t) : 0u,
                            a.out, (a.T > 0 && a.top_k > 0 && a.w_d.n_out > 0) ? (size_t) a.T * (size_t) a.top_k * (size_t) a.w_d.n_out * sizeof(float) : 0u,
                            out_full);
        }
#endif
        const q4g_stream_t s    = st(l);
        const int32_t      step = moe_pf_chunk_t(a.T, a.top_k, a.n_expert);
        // Multi-bank staged MoE contract: slot == 1 means a.x is unchanged since the previous bank of this layer, so
        // the dedicated w1 X_f16 cache may be reused (single chunk only; nc_w1_x_bufs re-checks pointer and shape).
        int32_t nc_w1_x = 0;
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        nc_w1_x = (step >= a.T) ? ((a.slot == 1) ? 2 : 1) : 0;
        if (nc_w1_x != 2) {
            nc_w1_x_invalidate(l.dev);
        }
#endif
        for (int32_t t0 = 0; t0 < a.T; t0 += step) {
            const int32_t   tc      = (a.T - t0 < step) ? (a.T - t0) : step;
            const int32_t   t_slots = tc * a.top_k;
            const int32_t   ntile   = q4a_moe_tile_cap(tc, a.top_k, a.n_expert);
            const uint64_t  need_i  = (uint64_t) a.n_expert + 3ull * (uint64_t) ntile + (uint64_t) t_slots;
            int32_t * const counts  = moe_pf_i32(l.dev, need_i);
            int32_t * const tiles   = counts + a.n_expert;
            int32_t * const bucket  = tiles + 3 * (int64_t) ntile;
            float * const   out_c   = a.out + (int64_t) t0 * a.top_k * a.w_d.n_out;
            const int32_t * sel_c   = a.sel_idx + (int64_t) t0 * a.top_k;
            q4g_moe_pf_bucket(s, sel_c, a.top_k, tc, a.top_k, a.top_k, a.n_expert, counts, tiles, bucket, ntile);
            if ((size_t) l.dev < moe_pf_.size()) {
                // Let the following q4_nc_moe_w2_accum (same sel_idx, single chunk) reuse this bucket scan.
                moe_pf_bufs & mb = moe_pf_[(size_t) l.dev];
                mb.last_sel      = sel_c;
                mb.last_T        = tc;
                mb.last_k0       = a.top_k;
                mb.last_n_expert = a.n_expert;
                mb.last_ntile    = ntile;
                mb.bucket_valid  = (step >= a.T);
            }
            if (!moe_pf_grouped_mm(l, a.w_d, a.x + (int64_t) t0 * a.w_d.n_in, a.w_d.n_in, a.top_k, tc, out_c,
                                   a.w_d.n_out, t_slots, bucket, tiles, ntile, true, false, false, a.clamp_scale,
                                   true, a.n_expert, nc_w1_x)) {
                q4a_moe_pf_epi ep{};
                ep.out   = out_c;
                ep.T     = t_slots;
                ep.n_out = a.w_d.n_out;
                ep.ldo   = a.w_d.n_out;
                ep.limit = a.clamp_scale;
                q4g_moe_pf_sqrelu_clamp(s, ep);
            }
        }
    }

    void moe_pf_run_ik2_up(const q4_launch & l, const q4a_ik2 & a, int32_t n_expert, bool merged) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const bool out_full = (merged ? (a.w_gu.experts == nullptr) : (a.w_g.experts == nullptr && a.w_u.experts == nullptr)) &&
                                  a.T > 0 && a.k_used > 0 && a.n_ff > 0;
            moe_x_before_rw(l,
                            a.x, (a.T > 0 && a.E > 0) ? (size_t) a.T * (size_t) a.E * sizeof(float) : 0u,
                            a.sel, (a.T > 0 && a.k_used > 0) ? (size_t) a.T * (size_t) a.k_used * sizeof(int32_t) : 0u,
                            a.out, (a.T > 0 && a.k_used > 0 && a.n_ff > 0) ? (size_t) a.T * (size_t) a.k_used * (size_t) a.n_ff * sizeof(float) : 0u,
                            out_full);
        }
#endif
        const q4g_stream_t s    = st(l);
        const int32_t      step = moe_pf_chunk_t(a.T, a.k_used, n_expert);
        for (int32_t t0 = 0; t0 < a.T; t0 += step) {
            const int32_t   tc      = (a.T - t0 < step) ? (a.T - t0) : step;
            const int32_t   t_slots = tc * a.k_used;
            const int32_t   ntile   = q4a_moe_tile_cap(tc, a.k_used, n_expert);
            const uint64_t  need_i  = (uint64_t) n_expert + 3ull * (uint64_t) ntile + (uint64_t) t_slots;
            int32_t * const counts  = moe_pf_i32(l.dev, need_i);
            int32_t * const tiles   = counts + n_expert;
            int32_t * const bucket  = tiles + 3 * (int64_t) ntile;
            const int32_t * sel_c   = a.sel + (int64_t) t0 * a.k_used;
            const float *   x_c     = a.x + (int64_t) t0 * a.E;
            float *         out_c   = a.out + (int64_t) t0 * a.k_used * a.n_ff;
            q4g_moe_pf_bucket(s, sel_c, a.k_used, tc, a.k_used, a.k_used, n_expert, counts, tiles, bucket, ntile);
            float * const tmp_gu = moe_pf_out_buf(l.dev, (uint64_t) t_slots * 2ull * (uint64_t) a.n_ff);
            if (merged) {
                moe_pf_grouped_mm(l, a.w_gu, x_c, a.E, a.k_used, tc, tmp_gu, 2 * a.n_ff, t_slots, bucket, tiles, ntile,
                                  false, false, false, 0.0f, false, n_expert);
                q4a_moe_pf_epi ep{};
                ep.x        = tmp_gu;
                ep.x2       = tmp_gu + a.n_ff;
                ep.sel      = sel_c;
                ep.scale_g  = a.scale_g;
                ep.scale_u  = a.scale_u;
                ep.out      = out_c;
                ep.T        = t_slots;
                ep.n_out    = a.n_ff;
                ep.ldx      = 2 * a.n_ff;
                ep.ldx2     = 2 * a.n_ff;
                ep.ldo      = a.n_ff;
                ep.n_expert = n_expert;
                ep.limit    = a.gate_cap;
                ep.cap2     = a.up_cap;
                q4g_moe_pf_ik2_situ(s, ep);
            } else {
                float * const tmp_g = tmp_gu;
                float * const tmp_u = tmp_gu + (int64_t) t_slots * a.n_ff;
                moe_pf_grouped_mm(l, a.w_g, x_c, a.E, a.k_used, tc, tmp_g, a.n_ff, t_slots, bucket, tiles, ntile,
                                  false, false, false, 0.0f, false, n_expert);
                moe_pf_grouped_mm(l, a.w_u, x_c, a.E, a.k_used, tc, tmp_u, a.n_ff, t_slots, bucket, tiles, ntile,
                                  false, a.w_g.type == a.w_u.type, false, 0.0f, false, n_expert);
                q4a_moe_pf_epi ep{};
                ep.x        = tmp_g;
                ep.x2       = tmp_u;
                ep.sel      = sel_c;
                ep.scale_g  = a.scale_g;
                ep.scale_u  = a.scale_u;
                ep.out      = out_c;
                ep.T        = t_slots;
                ep.n_out    = a.n_ff;
                ep.ldx      = a.n_ff;
                ep.ldx2     = a.n_ff;
                ep.ldo      = a.n_ff;
                ep.n_expert = n_expert;
                ep.limit    = a.gate_cap;
                ep.cap2     = a.up_cap;
                q4g_moe_pf_ik2_situ(s, ep);
            }
        }
    }

    void moe_pf_run_down(const q4_launch & l, const q4_wdesc & w_d, const float * act, int32_t lda,
                         const int32_t * sel, int32_t lsel, const float * wts, int32_t lwt, const float * scale_d,
                         const float * sh, int32_t ldsh, float * lane_ext, int32_t ldlane_ext, float * out,
                         int32_t ldo, int32_t T, int32_t k0, int32_t k_il, int32_t n_expert, bool apply_w_scale,
                         bool skip_combine = false) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        {
            const bool   use_ext_lane = (lane_ext != nullptr && ldlane_ext >= w_d.n_out);
            const size_t act_b        = mat_span_bytes((int64_t) T * (int64_t) k0, w_d.n_in, lda);
            const size_t sh_b         = (!skip_combine && sh != nullptr) ? mat_span_bytes(T, w_d.n_out, ldsh) : 0u;
            const size_t wts_b        = (!skip_combine && wts != nullptr) ? mat_span_bytes(T, k_il, lwt) : 0u;
            const size_t out_b        = !skip_combine ? mat_span_bytes(T, w_d.n_out, ldo) : 0u;
            const size_t lane_b       = use_ext_lane ? mat_span_bytes((int64_t) T * (int64_t) k0, w_d.n_out, ldlane_ext) : 0u;
            const bool   out_f        = !skip_combine && (T > 0 && w_d.n_out > 0 && out != nullptr && (T == 1 || ldo == w_d.n_out));
            const bool   lane_f       = use_ext_lane && w_d.experts == nullptr && k_il == k0 && T > 0 && k0 > 0 &&
                                        w_d.n_out > 0 && ldlane_ext == w_d.n_out;
            if (sel != nullptr && tls().moe_x.valid && tls().moe_x.dev == l.dev &&
                ptr_overlaps(sel, mat_span_bytes(T, k_il, lsel, sizeof(int32_t)),
                             tls().moe_x.fb.y, moe_x_dst_bytes(tls().moe_x.fb))) {
                flush_deferred_moe_x(l);
            }
            moe_x_before_rw(l, act, act_b, sh, sh_b, !skip_combine ? out : nullptr, out_b, out_f,
                            use_ext_lane ? lane_ext : nullptr, lane_b, lane_f, wts, wts_b);
        }
#endif
        const q4g_stream_t s    = st(l);
        const int32_t      step = moe_pf_chunk_t(T, k0, n_expert);
        for (int32_t t0 = 0; t0 < T; t0 += step) {
            const int32_t   tc      = (T - t0 < step) ? (T - t0) : step;
            const int32_t   t_slots = tc * k0;
            const int32_t   ntile   = q4a_moe_tile_cap(tc, k_il, n_expert);
            const uint64_t  need_i  = (uint64_t) n_expert + 3ull * (uint64_t) ntile + (uint64_t) (tc * k_il);
            int32_t * const counts  = moe_pf_i32(l.dev, need_i);
            int32_t * const tiles   = counts + n_expert;
            int32_t * const bucket  = tiles + 3 * (int64_t) ntile;
            const int32_t * sel_c   = sel + (int64_t) t0 * lsel;
            bool reused_bucket      = false;
            if ((size_t) l.dev < moe_pf_.size()) {
                moe_pf_bufs & mb = moe_pf_[(size_t) l.dev];
                if (mb.bucket_valid && step >= T && lsel == k0 && k0 == k_il && mb.last_sel == sel_c &&
                    mb.last_T == tc && mb.last_k0 == k0 && mb.last_n_expert == n_expert && mb.last_ntile == ntile) {
                    reused_bucket = true;
                }
                mb.bucket_valid = false;
            }
            if (!reused_bucket) {
                q4g_moe_pf_bucket(s, sel_c, lsel, tc, k0, k_il, n_expert, counts, tiles, bucket, ntile);
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
            {
                uint8_t *     cached_fp8 = nullptr;
                uint8_t *     cached_sf  = nullptr;
                const float * act_c      = act + (int64_t) t0 * k0 * lda;
                if (take_sm120a_relu2_mxfp8(l.dev, s, act_c, t_slots, w_d.n_in, cached_fp8, cached_sf)) {
                    if (sm120a_native_allowed(l, tc * k_il, true) && w_d.type == q4::T_MXFP4 &&
                        (w_d.n_in % 64) == 0 && ntile > 0 && lda == w_d.n_in && k0 == k_il && lsel == k0) {
                        const bool    use_ext = (lane_ext != nullptr && ldlane_ext >= w_d.n_out);
                        float * const lane    = use_ext ? (lane_ext + (int64_t) t0 * k0 * ldlane_ext)
                                                        : moe_pf_out_buf(l.dev, (uint64_t) t_slots * (uint64_t) w_d.n_out);
                        const int32_t ldlane  = use_ext ? ldlane_ext : w_d.n_out;
                        if (w_d.experts != nullptr && !skip_combine) {
                            Q4G_CHECK(Q4G(MemsetAsync)(lane, 0, (size_t) t_slots * (size_t) ldlane * sizeof(float), s));
                        }
                        q4a_mm am_dn{};
                        am_dn.w           = w_d;
                        am_dn.x           = act_c;
                        am_dn.ldx         = lda;
                        am_dn.y           = lane;
                        am_dn.ldy         = ldlane;
                        am_dn.T           = tc * k_il;
                        am_dn.cols        = bucket;
                        am_dn.tiles       = tiles;
                        am_dn.n_tiles     = ntile;
                        am_dn.max_experts = n_expert;
                        if (apply_w_scale && w_d.type != q4::T_F8_E4M3 && w_d.scale != 1.0f) {
                            am_dn.epi   = q4_epi_scale;
                            am_dn.alpha = w_d.scale;
                        }
                        q4g_sm120a::launch_grouped_mxfp4_w4a8_ext(am_dn, 1, false, cached_fp8, cached_sf, s, t_slots);
                        Q4G_CHECK(Q4G(GetLastError)());
                        if (!skip_combine) {
                            q4a_moe_pf_epi cp{};
                            cp.x        = lane;
                            cp.wts      = wts + (int64_t) t0 * lwt;
                            cp.sh       = (sh != nullptr) ? (sh + (int64_t) t0 * ldsh) : nullptr;
                            cp.scale_d  = scale_d;
                            cp.sel      = sel_c;
                            cp.out      = out + (int64_t) t0 * ldo;
                            cp.T        = tc;
                            cp.k0       = k0;
                            cp.k_il     = k_il;
                            cp.n_out    = w_d.n_out;
                            cp.ldx      = ldlane;
                            cp.ldo      = ldo;
                            cp.lwt      = lwt;
                            cp.lsel     = lsel;
                            cp.ldsh     = ldsh;
                            cp.n_expert = n_expert;
                            q4g_moe_pf_combine(s, cp);
                        }
                        continue;
                    }
                    materialize_sm120a_relu2_mxfp8(s, cached_fp8, cached_sf, const_cast<float *>(act_c),
                                                   t_slots, w_d.n_in);
                } else {
                    flush_sm120a_relu2_cache(l);
                }
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            const bool use_q4_0_imma_down =
                !skip_combine && q4g_pf_tc_sm80_enabled() && l.mode.prompt_fast && !l.mode.verify_window && gemmtc_ &&
                gemm_env() == 0 && dev_pf_tc(l.dev) && (tc * k_il) >= pftc_min_t(l.dev) &&
                w_d.type == q4::T_Q4_0 && (w_d.n_in & 31) == 0 && k0 == k_il && lsel == k0;
            if (use_q4_0_imma_down) {
                const bool    use_ext = (lane_ext != nullptr && ldlane_ext >= w_d.n_out);
                float * const lane    = use_ext ? (lane_ext + (int64_t) t0 * k0 * ldlane_ext)
                                                : moe_pf_out_buf(l.dev, (uint64_t) t_slots * (uint64_t) w_d.n_out);
                const int32_t ldlane  = use_ext ? ldlane_ext : w_d.n_out;
                uint16_t * const lane_bf16 = reinterpret_cast<uint16_t *>(lane);
                const uint64_t xq_b = (((uint64_t) t_slots * (uint64_t) w_d.n_in) + 15ull) & ~15ull;
                const uint64_t xd_b = (uint64_t) t_slots * (uint64_t) (w_d.n_in >> 5) * sizeof(float);
                const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (xq_b + xd_b + 1ull) / 2ull, 0, 0, 0, false);
                q4g_pf_tc_q4_0_imma_down(s, w_d, act + (int64_t) t0 * k0 * lda, lda, t_slots, bucket, tiles, ntile,
                                         nullptr, k0, lane, ldlane, apply_w_scale, tb, lane_bf16, n_expert);
                q4a_moe_pf_epi cp{};
                cp.x        = lane;
                cp.x_bf16   = lane_bf16;
                cp.wts      = wts + (int64_t) t0 * lwt;
                cp.sh       = (sh != nullptr) ? (sh + (int64_t) t0 * ldsh) : nullptr;
                cp.scale_d  = scale_d;
                cp.sel      = sel_c;
                cp.experts  = w_d.experts;
                cp.out      = out + (int64_t) t0 * ldo;
                cp.T        = tc;
                cp.k0       = k0;
                cp.k_il     = k_il;
                cp.n_out    = w_d.n_out;
                cp.ldx      = ldlane;
                cp.ldo      = ldo;
                cp.lwt      = lwt;
                cp.lsel     = lsel;
                cp.ldsh     = ldsh;
                cp.n_expert = n_expert;
                q4g_moe_pf_combine(s, cp);
                continue;
            }
#endif
            const bool    use_ext = (lane_ext != nullptr && ldlane_ext >= w_d.n_out);
            float * const lane    = use_ext ? (lane_ext + (int64_t) t0 * k0 * ldlane_ext)
                                            : moe_pf_out_buf(l.dev, (uint64_t) t_slots * (uint64_t) w_d.n_out);
            const int32_t ldlane  = use_ext ? ldlane_ext : w_d.n_out;
            // Masked slots (sel < 0 or experts[ex] == nullptr) are skipped directly in
            // q4k_moe_pf_combine_body, avoiding a 256 MiB HBM2 MemsetAsync on every prefill bank.
            moe_pf_grouped_mm(l, w_d, act + (int64_t) t0 * k0 * lda, lda, 1, t_slots, lane, ldlane, tc * k_il, bucket,
                              tiles, ntile, apply_w_scale, false, false, 0.0f, false, n_expert, 0,
                              (lsel == k0 && k0 == k_il) ? sel_c : nullptr);
            if (!skip_combine) {
                q4a_moe_pf_epi cp{};
                cp.x        = lane;
                cp.wts      = wts + (int64_t) t0 * lwt;
                cp.sh       = (sh != nullptr) ? (sh + (int64_t) t0 * ldsh) : nullptr;
                cp.scale_d  = scale_d;
                cp.sel      = sel_c;
                cp.experts  = w_d.experts;
                cp.out      = out + (int64_t) t0 * ldo;
                cp.T        = tc;
                cp.k0       = k0;
                cp.k_il     = k_il;
                cp.n_out    = w_d.n_out;
                cp.ldx      = ldlane;
                cp.ldo      = ldo;
                cp.lwt      = lwt;
                cp.lsel     = lsel;
                cp.ldsh     = ldsh;
                cp.n_expert = n_expert;
                q4g_moe_pf_combine(s, cp);
            }
        }
    }

    const q4g_tc_bufs & tc_buf(int dev, uint64_t need_w16, uint64_t need_x16, uint64_t need_wr, uint64_t need_cs,
                               uint64_t need_hcg, bool need_lo = true, bool invalidate_moe_x_ready = true) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= tc_.size()) {
            throw q4::error("q4g_ops::tc_buf: invalid device ordinal");
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (invalidate_moe_x_ready && (need_x16 > 0u || need_cs > 0u) && tls().moe_x.ready_dev == dev) {
            tls().moe_x.reset_ready();
        }
#else
        (void) invalidate_moe_x_ready;
#endif
        q4g_tc_bufs &  b       = tc_[(size_t) dev];
        const uint64_t w16_min = (need_w16 > 0u) ? std::max<uint64_t>(need_w16, 8ULL << 20) : 0u;
        const uint64_t w16_cap = w16_min > (32ULL << 20) ? (32ULL << 20) : w16_min;
        if (b.cap_w16 < w16_cap) {
            // A09: Allocate both new buffers BEFORE retiring/releasing old buffers, pinning across live graphs/captures!
            uint64_t cap_hi = b.cap_w16;
            uint64_t cap_lo = b.cap_w16;
            replace_dev_buf_locked(dev, b.w16, cap_hi, w16_cap);
            try {
                replace_dev_buf_locked(dev, b.w16_lo, cap_lo, w16_cap);
            } catch (...) {
                // Keep cap_w16 equal to the smaller valid capacity so a retry grows the failed partner safely.
                b.cap_w16 = std::min(cap_hi, cap_lo);
                throw;
            }
            b.cap_w16 = w16_cap;
        }
        const uint64_t x16_cap = (need_x16 > 0u) ? std::max<uint64_t>(need_x16, 4ULL << 20) : 0u;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (b.cap_x16 < x16_cap && tls().moe_x.ready_dev == dev) {
            tls().moe_x.reset_ready();
        }
#endif
        replace_dev_buf_locked(dev, b.x16, b.cap_x16, x16_cap);
        if (need_lo) {
            replace_dev_buf_locked(dev, b.x16_lo, b.cap_x16_lo, x16_cap);
        }
        const uint64_t wr_min = (need_wr > 0u) ? std::max<uint64_t>(need_wr, 16384ULL) : 0u;
        const uint64_t wr_cap = wr_min > 32768ULL ? 32768ULL : wr_min;
        replace_dev_buf_locked(dev, b.inv_wr, b.cap_wr, wr_cap);
        const uint64_t cs_cap = (need_cs > 0u) ? std::max<uint64_t>(need_cs, 8192ULL) : 0u;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (b.cap_cs < cs_cap && tls().moe_x.ready_dev == dev) {
            tls().moe_x.reset_ready();
        }
#endif
        replace_dev_buf_locked(dev, b.inv_cs, b.cap_cs, cs_cap);
        replace_dev_buf_locked(dev, b.hc_gate, b.cap_hcg, need_hcg);
        return b;
    }
    struct fitq_sk_guard {
        q4g_ops & self;
        int       dev;
        bool      committed = false;
        fitq_sk_guard(q4g_ops & s, int d) noexcept : self(s), dev(d) {}
        void commit() noexcept { committed = true; }
        ~fitq_sk_guard() noexcept {
            if (!committed) {
                self.mark_fitq_sk_dirty(dev);
            }
        }
    };
    void mark_fitq_sk_dirty(int dev) noexcept {
        if (dev >= 0 && (size_t) dev < fitq_sk_dirty_.size()) {
            fitq_sk_dirty_[(size_t) dev] = 1u;
        }
    }
    void recover_fitq_splitk(int dev) {
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= fitq_.size() || fitq_[(size_t) dev] == nullptr) {
            return;
        }
        if (fitq_sk_quarantined_[(size_t) dev] != 0u) {
            throw q4::error("GPU backend: FITQ split-K context quarantined after unrecoverable device fault");
        }
        if (fitq_sk_dirty_[(size_t) dev] == 0u) {
            return;
        }
        const q4_gpu_caps  gc_r = gpu_caps(dev);
        const uint64_t     sk_f = std::min<uint64_t>(q4_fitq_splitk_floats(&gc_r), fitq_n_[(size_t) dev]);
        const q4g_stream_t cs   = st(q4_launch{dev, q4_queue_compute, {}});
        if (Q4G(SetDevice)(runtime_id(dev)) != Q4G(Success) ||
            Q4G(DeviceSynchronize)() != Q4G(Success) ||
            (sk_f > 0u &&
             (Q4G(MemsetAsync)(fitq_[(size_t) dev], 0, (size_t) sk_f * sizeof(float), cs) != Q4G(Success) ||
              Q4G(StreamSynchronize)(cs) != Q4G(Success)))) {
            (void) Q4G(GetLastError)();
            fitq_sk_dirty_[(size_t) dev]       = 1u;
            fitq_sk_quarantined_[(size_t) dev] = 1u;
            ++fitq_gen_[(size_t) dev];
            bump_graph_scratch_gen_locked(dev);
            throw q4::error("GPU backend: FITQ split-K recovery failed; context quarantined");
        }
        fitq_sk_dirty_[(size_t) dev] = 0u;
        ++fitq_gen_[(size_t) dev];
        bump_graph_scratch_gen_locked(dev);
    }
    ScratchPin pin_fitq_try_buf(int dev) {
        {
            q4g_shared_lock lk(scratch_mu_);
            if (dev < 0 || (size_t) dev >= fitq_.size() || fitq_[(size_t) dev] == nullptr) {
                return ScratchPin{};
            }
            if ((size_t) dev < fitq_sk_quarantined_.size() && fitq_sk_quarantined_[(size_t) dev] != 0u) {
                throw q4::error("GPU backend: FITQ scratch buffer quarantined after device fault");
            }
            if ((size_t) dev < fitq_sk_dirty_.size() && fitq_sk_dirty_[(size_t) dev] == 0u) {
                return ScratchPin{std::move(lk), fitq_[(size_t) dev], fitq_n_[(size_t) dev], fitq_gen_[(size_t) dev]};
            }
        }
        recover_fitq_splitk(dev);
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= fitq_.size() || fitq_[(size_t) dev] == nullptr) {
            return ScratchPin{};
        }
        return ScratchPin{std::move(lk), fitq_[(size_t) dev], fitq_n_[(size_t) dev], fitq_gen_[(size_t) dev]};
    }
    ScratchPin pin_fitq_buf(int dev, uint64_t min_floats) {  // reserve_fitq took it at creation
        {
            q4g_shared_lock lk(scratch_mu_);
            if (dev >= 0 && (size_t) dev < fitq_sk_quarantined_.size() && fitq_sk_quarantined_[(size_t) dev] != 0u) {
                throw q4::error("GPU backend: FITQ scratch buffer quarantined after device fault");
            }
            if (dev < 0 || (size_t) dev >= fitq_.size() || fitq_n_[(size_t) dev] < min_floats ||
                fitq_[(size_t) dev] == nullptr) {
                throw q4::error("GPU backend: FITQ scratch buffer was not reserved for " + std::to_string(min_floats) +
                                " floats (reserved " +
                                std::to_string(dev >= 0 && (size_t) dev < fitq_n_.size() ? fitq_n_[(size_t) dev] : 0ull) +
                                ")");
            }
            if ((size_t) dev < fitq_sk_dirty_.size() && fitq_sk_dirty_[(size_t) dev] == 0u) {
                return ScratchPin{std::move(lk), fitq_[(size_t) dev], fitq_n_[(size_t) dev], fitq_gen_[(size_t) dev]};
            }
        }
        recover_fitq_splitk(dev);
        q4g_shared_lock lk(scratch_mu_);
        if (dev < 0 || (size_t) dev >= fitq_.size() || fitq_n_[(size_t) dev] < min_floats ||
            fitq_[(size_t) dev] == nullptr) {
            throw q4::error("GPU backend: FITQ scratch buffer was not reserved for " + std::to_string(min_floats) +
                            " floats (reserved " +
                            std::to_string(dev >= 0 && (size_t) dev < fitq_n_.size() ? fitq_n_[(size_t) dev] : 0ull) +
                            ")");
        }
        return ScratchPin{std::move(lk), fitq_[(size_t) dev], fitq_n_[(size_t) dev], fitq_gen_[(size_t) dev]};
    }
    void reclaim_retired_scratch_if_no_graphs() {
        if (live_graphs_or_captures() != 0) {
            return;
        }
        std::unique_lock<q4g_rw_mutex> lk(scratch_mu_);
        if (live_graphs_or_captures() != 0) {
            return;
        }
        for (size_t d = 0; d < retired_q8_.size(); ++d) {
            const bool any_ret = !retired_q8_[d].empty() ||
                                 (d < retired_fitq_.size() && !retired_fitq_[d].empty()) ||
                                 (d < retired_aux_.size() && !retired_aux_[d].empty());
            if (!any_ret) {
                continue;
            }
            bool sync_ok = true;
            try {
                for (int q = 0; q < q4_n_queues; ++q) {
                    q4g_ops_base::sync(q4_launch{(int) d, q});
                }
            } catch (...) {
                sync_ok = false;
            }
            if (!sync_ok) {
                continue;  // retain retired scratch if all-queue drain cannot be proven
            }
            // A09: Keep ownership of failed buffer releases for retry (only pop AFTER release succeeds!).
            while (!retired_q8_[d].empty()) {
                float * p = retired_q8_[d].back();
                try {
                    release((int) d, p, q4_mem::device);
                    retired_q8_[d].pop_back();
                } catch (...) {
                    break;
                }
            }
            if (d < retired_fitq_.size()) {
                while (!retired_fitq_[d].empty()) {
                    float * p = retired_fitq_[d].back();
                    try {
                        release((int) d, p, q4_mem::device);
                        retired_fitq_[d].pop_back();
                    } catch (...) {
                        break;
                    }
                }
            }
            if (d < retired_aux_.size()) {
                while (!retired_aux_[d].empty()) {
                    void * p = retired_aux_[d].back();
                    try {
                        release((int) d, p, q4_mem::device);
                        retired_aux_[d].pop_back();
                    } catch (...) {
                        break;
                    }
                }
            }
        }
    }
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
  public:
    static std::atomic<uint64_t> & tp_ev_created_counter() noexcept {
        static std::atomic<uint64_t> c{0u};
        return c;
    }
    static std::atomic<uint64_t> & tp_ev_destroyed_counter() noexcept {
        static std::atomic<uint64_t> c{0u};
        return c;
    }
    static std::atomic<bool> & tp_test_fail_slot_insert_flag() noexcept {
        static std::atomic<bool> f{false};
        return f;
    }
    static std::atomic<bool> & tp_test_fail_post_ev_flag() noexcept {
        static std::atomic<bool> f{false};
        return f;
    }
    static std::mutex & tp_quar_ev_mu() noexcept {
        static std::mutex m;
        return m;
    }
    static TpQuarantinedEventNode *& tp_quar_ev_head() noexcept {
        static TpQuarantinedEventNode * h = nullptr;
        return h;
    }
    static std::atomic<uint64_t> & tp_quar_ev_count() noexcept {
        static std::atomic<uint64_t> c{0u};
        return c;
    }
    static size_t reclaim_quarantined_tp_events() noexcept {
        TpQuarantinedEventNode * list = nullptr;
        {
            std::lock_guard<std::mutex> lk(tp_quar_ev_mu());
            list              = tp_quar_ev_head();
            tp_quar_ev_head() = nullptr;
        }
        TpQuarantinedEventNode * keep      = nullptr;
        size_t                   reclaimed = 0u;
        while (list != nullptr) {
            TpQuarantinedEventNode * n = list;
            list                       = list->next;
            n->next                    = nullptr;
            bool ok                    = false;
            if (n->ev == nullptr) {
                ok = true;
            } else if ((n->rt_dev < 0 || Q4G(SetDevice)(n->rt_dev) == Q4G(Success)) &&
                       Q4G(EventQuery)(n->ev) == Q4G(Success) &&
                       Q4G(EventDestroy)(n->ev) == Q4G(Success)) {
                n->ev = nullptr;
                tp_ev_destroyed_counter().fetch_add(1u, std::memory_order_relaxed);
                ok = true;
            }
            (void) Q4G(GetLastError)();
            if (!ok) {
                n->next = keep;
                keep    = n;
                continue;
            }
            delete n;
            ++reclaimed;
        }
        if (keep != nullptr) {
            std::lock_guard<std::mutex> lk(tp_quar_ev_mu());
            TpQuarantinedEventNode * tail = keep;
            while (tail->next != nullptr) tail = tail->next;
            tail->next        = tp_quar_ev_head();
            tp_quar_ev_head() = keep;
        }
        if (reclaimed > 0u) {
            tp_quar_ev_count().fetch_sub((uint64_t) reclaimed, std::memory_order_release);
        }
        return reclaimed;
    }
#endif
#if defined(Q4_GPU_EMU)
  public:
    // A09: EMU test helpers exercising generation + write-version + ldx + queue + producer keyed deferred Q8 reuse.
    bool test_deferred_q8_produce(const q4_launch & l, float * d_xn, int32_t T, int32_t n_in) {
        const uint64_t needf = (uint64_t) q4_q8_row_floats(n_in) * (uint64_t) T;
        auto           pin1  = pin_q8_buf(l.dev, needf);
        uint8_t *      xq    = reinterpret_cast<uint8_t *>(pin1.ptr);
        note_q8_write(l.dev);
        tls().hc_i8 = {d_xn, xq, T, n_in, n_in, l.dev, l.queue, pin1.gen,
                       x_write_ver(l.dev), q8_write_ver(l.dev), Q4G_Q8_PROD_HC_NORM};
        return true;
    }
    bool test_deferred_q8_consume(const q4_launch & l, float * d_xn, const float * d_src, const float * d_nw,
                                  int32_t T, int32_t n_in, bool force_same_addr_alias, bool & hit_out,
                                  bool & materialized_out) {
        hit_out          = false;
        materialized_out = false;
        const uint64_t needf   = (uint64_t) q4_q8_row_floats(n_in) * (uint64_t) T;
        auto           pin2    = pin_q8_buf_for_read(l.dev, needf);
        uint8_t *      cons_xq = reinterpret_cast<uint8_t *>(pin2.ptr);
        const uint8_t * cmp_xq = force_same_addr_alias ? cons_xq : tls().hc_i8.xq;
        constexpr uint8_t kAllowedProd =
            (uint8_t) ((1u << Q4G_Q8_PROD_MM_I8) | (1u << Q4G_Q8_PROD_HC_NORM));
        const bool hit = q4g_deferred_q8_hit(
            tls().hc_i8.x, cmp_xq, tls().hc_i8.T, tls().hc_i8.n_in, tls().hc_i8.ldx, tls().hc_i8.dev,
            tls().hc_i8.queue, tls().hc_i8.q8_gen, tls().hc_i8.x_ver, tls().hc_i8.q8_ver, tls().hc_i8.producer, d_xn,
            cons_xq, T, n_in, n_in, l.dev, l.queue, pin2.gen, x_write_ver(l.dev), q8_write_ver(l.dev), kAllowedProd);
        tls().hc_i8 = {};
        hit_out     = hit;
        if (!hit) {
            q4a_norm na{};
            na.x    = d_src;
            na.w    = d_nw;
            na.y    = d_xn;
            na.n    = n_in;
            na.rows = T;
            na.ldx  = n_in;
            na.ldy  = n_in;
            na.eps  = 1e-5f;
            q4g_norm(st(l), na);
            materialized_out = true;
        }
        return true;
    }
    void test_enable_i8_imma_emu(int dev, bool enable) {
        std::lock_guard<std::mutex> lk(caps_mu_);
        if (dev >= 0 && (size_t) dev < caps_.size()) {
            caps_[(size_t) dev].gpu.has_sm80_mma      = enable;
            caps_[(size_t) dev].gpu.i8g128_imma_state = enable ? 2 : 0;
        }
    }
    uint64_t test_hc_i8_cache_hits() const noexcept {
        return hc_i8_cache_hits_.load(std::memory_order_relaxed);
    }
    uint64_t test_hc_i8_cache_misses() const noexcept {
        return hc_i8_cache_misses_.load(std::memory_order_relaxed);
    }
    void test_reset_hc_i8_cache_stats() noexcept {
        hc_i8_cache_hits_.store(0u, std::memory_order_relaxed);
        hc_i8_cache_misses_.store(0u, std::memory_order_relaxed);
    }
    bool test_deferred_q8_cycle(const q4_launch & l, float * d_xn, const float * d_src, const float * d_nw, int32_t T,
                                int32_t n_in, bool grow_before_consume, bool force_same_addr_alias, bool & hit_out,
                                bool & materialized_out) {
        test_deferred_q8_produce(l, d_xn, T, n_in);
        if (grow_before_consume) {
            uint64_t cur_cap = 0u;
            {
                q4g_shared_lock lk(scratch_mu_);
                cur_cap = q8_n_[(size_t) l.dev];
            }
            const uint64_t needf = (uint64_t) q4_q8_row_floats(n_in) * (uint64_t) T;
            reserve_fast(l.dev, std::max<uint64_t>(needf, cur_cap) + 4096u);
        }
        return test_deferred_q8_consume(l, d_xn, d_src, d_nw, T, n_in, force_same_addr_alias, hit_out,
                                        materialized_out);
    }
    void test_grow_tc_and_moe_pf(int dev, uint64_t hcg_floats, uint64_t moe_floats) {
        (void) tc_buf(dev, 0, 0, 0, 0, hcg_floats, false);
        (void) moe_pf_i32(dev, moe_floats);
        (void) moe_pf_x_buf(dev, moe_floats);
        (void) moe_pf_out_buf(dev, moe_floats);
    }
    void test_alloc_tc_pair(int dev, uint64_t wr_floats, uint64_t cs_floats, uint64_t hcg_floats) {
        (void) tc_buf(dev, 0, 0, wr_floats, cs_floats, hcg_floats, false);
    }
#endif
  private:
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
    // R36: Zero-allocation intrusive transfer onto global quarantine list.
    static void quarantine_tp_event_node(TpQuarantinedEventNode * node, int rt_dev, q4g_event_t ev) noexcept {
        if (ev == nullptr) {
            delete node;
            return;
        }
        if (node == nullptr) {
            return;
        }
        node->rt_dev = rt_dev;
        node->ev     = ev;
        std::lock_guard<std::mutex> lk(tp_quar_ev_mu());
        node->next        = tp_quar_ev_head();
        tp_quar_ev_head() = node;
        tp_quar_ev_count().fetch_add(1u, std::memory_order_release);
    }
#endif
    mutable std::mutex          caps_mu_;
    mutable q4g_rw_mutex        scratch_mu_;
    std::vector<q4g_tc_bufs>    tc_;
    std::vector<float *>        q8_;
    std::vector<uint64_t>       q8_n_;
    std::vector<uint64_t>       graph_scratch_gen_;
    std::vector<uint8_t>        fast_dev_;      // 1: fast scratch reserved for this device (pre-sized to n_devices())
    std::vector<uint64_t>       q8_gen_;        // monotonic q8_ reallocation generation per device (J06 / W5 / A09)
    std::vector<uint64_t>       fitq_gen_;      // monotonic fitq_ reallocation generation per device (A09 / P1.5)
    std::vector<std::vector<float *>> retired_q8_;    // A09: old Q8 buffers retained while graphs/captures are live
    std::vector<std::vector<float *>> retired_fitq_;  // A09: old FitQ buffers retained while graphs/captures are live
    std::vector<std::vector<void *>>  retired_aux_;   // A09: old tc_/moe_pf_ buffers retained while graphs/captures are live
    size_t                                     n_devs_ver_ = 0u;
    std::unique_ptr<std::atomic<uint64_t>[]>   dev_x_write_ver_;
    std::unique_ptr<std::atomic<uint64_t>[]>   dev_q8_write_ver_;
    bool                        repeatable_ = false;
    std::vector<float *>        fitq_;
    std::vector<uint64_t>       fitq_n_;
    std::vector<uint8_t>        fitq_sk_dirty_;
    std::vector<uint8_t>        fitq_sk_quarantined_;
    std::vector<float *>        mla_splitk_;
    std::vector<uint64_t>       mla_splitk_n_;
    std::atomic<uint64_t>       hc_i8_cache_hits_{0u};
    std::atomic<uint64_t>       hc_i8_cache_misses_{0u};
#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
    mutable q4g_rw_mutex                                tp_comms_mu_;
    std::vector<TpCommSlot>                             tp_comms_;
    std::unordered_map<uint64_t, ExtGraphRecord>        ext_graph_bindings_;
    std::mutex                                          cap_tp_mu_;
    std::unordered_map<uint64_t, ActiveCaptureTpState>  active_capture_tp_states_;
#endif
};

}  // namespace

#if !defined(Q4_GPU_EMU) || defined(Q4G_BACKEND_ENABLE_TP_COMM_EMU)
void q4g_backend_test_set_fail_slot_insert(bool fail) {
    q4g_ops::tp_test_fail_slot_insert_flag().store(fail, std::memory_order_release);
}
void q4g_backend_test_set_fail_tp_post_ev(bool fail) {
    q4g_ops::tp_test_fail_post_ev_flag().store(fail, std::memory_order_release);
}
uint64_t q4g_backend_test_tp_event_created_count() {
    return q4g_ops::tp_ev_created_counter().load(std::memory_order_acquire);
}
uint64_t q4g_backend_test_tp_event_destroyed_count() {
    return q4g_ops::tp_ev_destroyed_counter().load(std::memory_order_acquire);
}
maya::tp::TpA2aCommunicator * q4g_backend_test_get_tp_comm(q4_dev_ops * ops, int32_t comm_id) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    return g ? g->test_tp_comm_ptr(comm_id) : nullptr;
}
void q4g_backend_test_set_tp_slot_next_gen(q4_dev_ops * ops, size_t slot_idx, uint32_t next_gen) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    if (g) g->test_set_tp_slot_next_gen(slot_idx, next_gen);
}
size_t q4g_backend_test_pinned_destroyed_comm_count(q4_dev_ops * ops) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    return g ? g->test_pinned_destroyed_comm_count() : 0u;
}
size_t q4g_backend_reclaim_quarantined_tp_events() {
    return q4g_ops::reclaim_quarantined_tp_events();
}
uint64_t q4g_backend_quarantined_tp_event_count() {
    return q4g_ops::tp_quar_ev_count().load(std::memory_order_acquire);
}
#endif
#if defined(Q4_GPU_EMU)
bool q4g_backend_test_deferred_q8_produce(q4_dev_ops * ops, const q4_launch & l, float * d_xn, int32_t T,
                                          int32_t n_in) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    return g ? g->test_deferred_q8_produce(l, d_xn, T, n_in) : false;
}
bool q4g_backend_test_deferred_q8_consume(q4_dev_ops * ops, const q4_launch & l, float * d_xn, const float * d_src,
                                          const float * d_nw, int32_t T, int32_t n_in, bool force_same_addr_alias,
                                          bool & hit_out, bool & materialized_out) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    if (!g) return false;
    return g->test_deferred_q8_consume(l, d_xn, d_src, d_nw, T, n_in, force_same_addr_alias, hit_out,
                                       materialized_out);
}
bool q4g_backend_test_deferred_q8_cycle(q4_dev_ops * ops, const q4_launch & l, float * d_xn, const float * d_src,
                                        const float * d_nw, int32_t T, int32_t n_in, bool grow_before_consume,
                                        bool force_same_addr_alias, bool & hit_out, bool & materialized_out) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    if (!g) return false;
    return g->test_deferred_q8_cycle(l, d_xn, d_src, d_nw, T, n_in, grow_before_consume, force_same_addr_alias,
                                     hit_out, materialized_out);
}
void q4g_backend_test_grow_tc_and_moe_pf(q4_dev_ops * ops, int dev, uint64_t hcg_floats, uint64_t moe_floats) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    if (g) g->test_grow_tc_and_moe_pf(dev, hcg_floats, moe_floats);
}
void q4g_backend_test_alloc_tc_pair(q4_dev_ops * ops, int dev, uint64_t wr_floats, uint64_t cs_floats,
                                    uint64_t hcg_floats) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    if (g) g->test_alloc_tc_pair(dev, wr_floats, cs_floats, hcg_floats);
}
void q4g_backend_test_enable_i8_imma_emu(q4_dev_ops * ops, int dev, bool enable) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    if (g) g->test_enable_i8_imma_emu(dev, enable);
}
uint64_t q4g_backend_test_hc_i8_cache_hits(q4_dev_ops * ops) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    return g ? g->test_hc_i8_cache_hits() : 0u;
}
uint64_t q4g_backend_test_hc_i8_cache_misses(q4_dev_ops * ops) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    return g ? g->test_hc_i8_cache_misses() : 0u;
}
void q4g_backend_test_reset_hc_i8_cache_stats(q4_dev_ops * ops) {
    auto * g = dynamic_cast<q4g_ops *>(ops);
    if (g) g->test_reset_hc_i8_cache_stats();
}
#endif

uint64_t q4g_kernels2_launch_count() {
    return q4g_kernels2_global_counter().load(std::memory_order_relaxed);
}

uint64_t q4g_dense8_launch_count() {
    return q4g_dense8_global_counter().load(std::memory_order_relaxed);
}

#if !defined(Q4_GPU_EMU)
extern "C" void q4g_sm120a_get_dispatch_stats(uint64_t out[13]) {
    if (out == nullptr) {
        return;
    }
    for (int i = 0; i < 13; ++i) {
        out[i] = 0;
    }
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
    const auto s = q4g_sm120a::get_dispatch_stats();
    out[0]  = s.mxfp4_dense_64x16;
    out[1]  = s.mxfp4_dense_128x64;
    out[2]  = s.mxfp4_group_64x16;
    out[3]  = s.mxfp4_group_128x64;
    out[4]  = s.mxfp4_swiglu_unfused;
    out[5]  = s.mxfp4_swiglu_merged;
    out[6]  = s.nvfp4_dense_64x16;
    out[7]  = s.nvfp4_dense_128x64;
    out[8]  = s.nvfp4_group_64x16;
    out[9]  = s.nvfp4_group_128x64;
    out[10] = s.hy4_nvfp4_dense;
    out[11] = s.quant_mxfp8;
    out[12] = s.quant_nvfp4;
#endif
}

extern "C" void q4g_sm120a_reset_dispatch_stats() {
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
    q4g_sm120a::reset_dispatch_stats();
#endif
}

extern "C" bool q4g_sm120a_runtime_ready(int dev_major, int dev_minor) {
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
    return dev_major >= 12 && q4g_sm120a::binary_ready(dev_major, dev_minor);
#else
    (void) dev_major;
    (void) dev_minor;
    return false;
#endif
}

extern "C" bool q4g_sm120a_quant_mxfp8_probe(const float * d_x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                                             uint8_t * d_fp8, uint8_t * d_sf) {
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
    if (q4g_sm120a::disabled_env() || d_x == nullptr || d_fp8 == nullptr || d_sf == nullptr ||
        n_rows <= 0 || n_in <= 0 || (n_in & 31) != 0) {
        return false;
    }
    int dev = 0;
    q4g_device_prop_t pr{};
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || Q4G(GetDeviceProperties)(&pr, dev) != Q4G(Success) ||
        pr.major < 12 || !q4g_sm120a::binary_ready(pr.major, pr.minor)) {
        return false;
    }
    q4g_sm120a::launch_quant_f32_to_mxfp8(d_x, x_stride, n_rows, n_in, d_fp8, d_sf, nullptr);
    Q4G_CHECK(Q4G(GetLastError)());
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    return true;
#else
    (void) d_x;
    (void) x_stride;
    (void) n_rows;
    (void) n_in;
    (void) d_fp8;
    (void) d_sf;
    return false;
#endif
}
#endif

#include "src/backend/provider.h"

namespace {
std::vector<q4_dev_info> probe_devices_local() {
    return q4g_probe_devices();
}

q4g_ops *create_local(const std::vector<int> &devices, bool repeatable) {
    return new q4g_ops(devices, repeatable);
}
} // namespace

extern "C" const maya_backend_ops_v1 *maya_gpu_ops_v1(void) {
    static const auto table = maya::backend::describe<q4g_ops, probe_devices_local, create_local>();
    return &table;
}

namespace q4 {
// Internal device tests require direct access to their native stream.
std::unique_ptr<q4_dev_ops> make_gpu_native_test_ops(const gpu_backend_options &opt) {
    return std::unique_ptr<q4_dev_ops>(create_local(opt.devices, opt.repeatable));
}

} // namespace q4
