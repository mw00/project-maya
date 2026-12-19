// Project Maya - qwen4moe
//
// gpu/q4g_backend.cu - the CUDA/HIP q4_dev_ops (docs/qwen4moe/GPU_DESIGN.md 3.1, 3.10; row G12 of section 8): the
// device context of gpu/q4g_ctx.h plus a launcher per kernel family, and make_gpu_dev_ops / make_gpu_backend. The
// families of the landed packages go to their launchers (G2 decode, G3 GEMV, G5 norms and elementwise, G6 HC,
// G7 MoE, G8 attention and QSA, G9 GDN, G10 PLE; the prefill dispatch (4.7) groups a chunk's slots by expert); a family whose
// package has not landed throws "not built" here, and the schedule (q4_dev_forward.cpp) runs G12's own fallback
// kernels for it instead (q4_dev_fb, below; their bodies in gpu/q4k_fb.h, shared with sycl/q4s_backend.cpp): small,
// correct, not fast. The same source builds as CUDA, as HIP and under the CPU emulation
// (tests/qwen4moe/gpu/test_backend.cpp includes it); its SYCL twin is sycl/q4s_backend.cpp.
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
#include "q4g_p4.h"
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
#include "q4k_moefast.h"
#include "q4k_norm.h"
#include "q4k_pfil.h"
#include "q4k_ple.h"
#include "q4k_qsa.h"
#include "q4k_selftest.h"
#include "q4k_sm75_tc_check.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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
bool q4g_gdn_wy_tc_supported(const q4a_gdn & a, bool kernels2 = false);
void q4g_gdn_wy_tc(q4g_stream_t s, const q4a_gdn & a, float * wy_buf, uint64_t wy_floats,
                   const q4_gpu_caps * caps);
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
    if ((a.op == q4fb_moe_comb || a.op == q4fb_moe_comb_bf16) && (a.n & 3) == 0 &&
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
}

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

class q4g_ops final : public q4g_ops_base, public q4_dev_fb, public q4_dev_mm_multi_ops, public q4_dev_hcfast_ops {
  public:
    explicit q4g_ops(const std::vector<int> & devices, bool repeatable = false)
        : q4g_ops_base(devices), repeatable_(repeatable) {
        for (int d = 0; d < n_devices(); ++d) {
            (void) stream(q4_launch{d, q4_queue_compute});  // the current device for the checks (rule R4)
            q4g_gemv_check();
            q4g_gemv_fast_check();
            q4g_gemv_multi_check();
            q4g_gemv_exact_check();
            q4g_dec_mm_check();
            q4g_moevf_check();
            q4g_moef_check();
            q4g_norm_check();
            q4g_elem_check();
            q4g_gdn_check();
            q4g_gdn_fast_check();
            q4g_gemm_tc_check();
            q4g_pf_tc_check();
            q4g_attn_pf_check();
            q4g_hc_check();
            q4g_hcfast_check();
            q4g_head_check();
            q4g_ple_check();
            q4g_moe_check();
            q4g_pf_check();
            q4g_attn_check();
            q4g_attn_fast_check();
            q4g_qsa_check();
            q4g_decode_check();
            q4fb_check();
            q4g_fitq_check();
            const q4g_device_info di = q4g_query_device(runtime_id(d));
            dev_caps              dc{};
            dc.gpu                   = di.caps;
            dc.gpu.fitq_cu_dec       = q4g_fitq_cu_dec_supported();
            dc.gpu.fitq_tc_f16       = q4g_fitq_tc_f16_supported();
            dc.gpu.fitq_tc_f16_str72 = q4g_fitq_tc_f16_str72_supported();
            dc.gemm_tc               = q4g_gemm_tc_supported();
            dc.gemm_mma = q4g_gemm_mma_supported();
            dc.pf_tc    = q4g_pf_tc_supported();
#if defined(Q4_GPU_HIP)
            dc.is_gfx1151 = di.arch.compare(0, 7, "gfx1151") == 0;
            dc.is_gfx1100 = di.arch.compare(0, 7, "gfx1100") == 0;
#endif
            caps_.push_back(dc);
        }
        tc_.resize((size_t) n_devices());
        q8_.assign((size_t) n_devices(), nullptr);
        q8_n_.assign((size_t) n_devices(), 0);
        fitq_.assign((size_t) n_devices(), nullptr);
        fitq_n_.assign((size_t) n_devices(), 0);
        tls() = tls_hints{};
    }
    ~q4g_ops() override {
        for (size_t d = 0; d < q8_.size(); ++d) {
            try {
                release((int) d, q8_[d], q4_mem::device);
            } catch (...) {
            }
        }
        for (size_t d = 0; d < fitq_.size(); ++d) {
            try {
                release((int) d, fitq_[d], q4_mem::device);
            } catch (...) {
            }
        }
        for (size_t d = 0; d < tc_.size(); ++d) {
            try {
                release((int) d, tc_[d].w16, q4_mem::device);
                release((int) d, tc_[d].w16_lo, q4_mem::device);
                release((int) d, tc_[d].x16, q4_mem::device);
                release((int) d, tc_[d].x16_lo, q4_mem::device);
                release((int) d, tc_[d].inv_wr, q4_mem::device);
                release((int) d, tc_[d].inv_cs, q4_mem::device);
                release((int) d, tc_[d].hc_gate, q4_mem::device);
            } catch (...) {
            }
        }
    }

    void set_fast(bool on) override {
        tls().fast = on;
        if (on) {
            any_fast_.store(true, std::memory_order_relaxed);
        }
    }
    void set_prompt_fast(bool on) override { tls().prompt_fast = on; }
    void set_verify_window(bool on) override { tls().verify_window = on; }
    void set_fast_class(uint32_t cls) override { tls().fast_cls = cls; }
    void set_kernels2(bool on) override { tls().kernels2 = on; }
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
    void set_head_argmax(bool on) override { tls().head_argmax = on; }
#endif
    uint64_t kernels2_launches() const override { return kernels2_launches_.load(std::memory_order_relaxed); }
    void sync(const q4_launch & l) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        ensure_blk_f32(l);
        ensure_hc_xn_materialized(l);
        ensure_res_f32(l);
        tls().hc_i8.x = nullptr;
#endif
        q4g_ops_base::sync(l);
        pf_fold();
    }
    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        ensure_blk_f32(l);
        ensure_hc_xn_materialized(l);
        if (res16_overlaps(l.dev, src, n) || res16_overlaps(l.dev, dst, n)) {
            ensure_res_f32(l);
        }
        tls().hc_i8.x = nullptr;
#endif
        q4g_ops_base::copy(l, dst, src, n);
    }
    q4_dev_info info(int dev) const override {
        q4_dev_info di = q4g_ops_base::info(dev);
        if (dev >= 0 && (size_t) dev < caps_.size()) {
            di.caps.fitq_cu_dec       = caps_[(size_t) dev].gpu.fitq_cu_dec;
            di.caps.fitq_tc_f16       = caps_[(size_t) dev].gpu.fitq_tc_f16;
            di.caps.fitq_tc_f16_str72 = caps_[(size_t) dev].gpu.fitq_tc_f16_str72;
            di.caps.fitq_imma_state   = caps_[(size_t) dev].gpu.fitq_imma_state;
            di.caps.i8g128_imma_state = caps_[(size_t) dev].gpu.i8g128_imma_state;
            di.caps.sm75_tc_state     = caps_[(size_t) dev].gpu.sm75_tc_state;
        }
        return di;
    }
    void reserve_fast(int dev, uint64_t floats) override {
        if (dev >= 0) {
            if ((size_t) dev >= fast_dev_.size()) {
                fast_dev_.resize((size_t) dev + 1, 0);
            }
            fast_dev_[(size_t) dev] = 1;
        }
        if ((size_t) dev >= q8_.size()) {
            q8_.resize((size_t) dev + 1, nullptr);
            q8_n_.resize((size_t) dev + 1, 0);
        }
        if (q8_n_[(size_t) dev] < floats) {
            release(dev, q8_[(size_t) dev], q4_mem::device);
            q8_[(size_t) dev]   = nullptr;
            q8_n_[(size_t) dev] = 0;
            q8_[(size_t) dev]   = static_cast<float *>(alloc(dev, (size_t) floats * sizeof(float), q4_mem::device));
            q8_n_[(size_t) dev] = floats;
        }
    }

    void reserve_tc(int dev, const q4_tc_budget & b) override {
        if (dev < 0) {
            return;
        }
        if (b.bytes() == 0) {
            if ((size_t) dev < tc_.size()) {
                q4g_tc_bufs & t = tc_[(size_t) dev];
                release(dev, t.w16, q4_mem::device);
                release(dev, t.w16_lo, q4_mem::device);
                release(dev, t.x16, q4_mem::device);
                release(dev, t.x16_lo, q4_mem::device);
                release(dev, t.inv_wr, q4_mem::device);
                release(dev, t.inv_cs, q4_mem::device);
                release(dev, t.hc_gate, q4_mem::device);
                t = q4g_tc_bufs{};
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
        (void) tc_buf(dev, b.w16, x16, b.wr, b.cs, b.hcg, false);
        if (b.x16_lo > 0) {
            (void) tc_buf(dev, 0, b.x16_lo, 0, 0, 0, true);
        }
    }

    void reserve_fitq(int dev, uint64_t floats) override {
        if ((size_t) dev >= fitq_.size()) {
            fitq_.resize((size_t) dev + 1, nullptr);
            fitq_n_.resize((size_t) dev + 1, 0);
        }
        if (fitq_n_[(size_t) dev] < floats) {
            release(dev, fitq_[(size_t) dev], q4_mem::device);
            fitq_[(size_t) dev]   = nullptr;
            fitq_n_[(size_t) dev] = 0;
            fitq_[(size_t) dev]   = static_cast<float *>(alloc(dev, (size_t) floats * sizeof(float), q4_mem::device));
            fitq_n_[(size_t) dev] = floats;
            // Zero the fixed-address split-K prefix once at creation so self-zeroing atomic accumulators start clean.
            const uint64_t sk_f = std::min<uint64_t>(q4_fitq_splitk_floats(&gpu_caps(dev)), floats);
            if (sk_f > 0) {
                Q4G_CHECK(Q4G(SetDevice)(runtime_id(dev)));
                Q4G_CHECK(Q4G(Memset)(fitq_[(size_t) dev], 0, (size_t) sk_f * sizeof(float)));
            }
        }
        if (dev >= 0 && (size_t) dev < caps_.size()) {
            Q4G_CHECK(Q4G(SetDevice)(runtime_id(dev)));
            q4_gpu_caps &             gc       = caps_[(size_t) dev].gpu;
            const bool                fast_dev = (size_t) dev < fast_dev_.size() && fast_dev_[(size_t) dev] != 0;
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
        }
    }

    void fb(const q4_launch & l, const q4a_fb & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        if (res16_overlaps(l.dev, a.a, sizeof(float)) || res16_overlaps(l.dev, a.b, sizeof(float)) ||
            res16_overlaps(l.dev, a.y, sizeof(float))) {
            ensure_res_f32(l);
        }
        if (a.op == q4fb_moe_x && tls().prompt_fast && gemmtc_ && gemm_env() == 0 && a.k0 > 1 && a.k0 == a.k_il &&
            a.seq.T_cap * a.k_il >= pftc_min_t(l.dev) && dev_pf_tc(l.dev)) {
            tls().moe_x.valid   = true;
            tls().moe_x.x_ready = false;
            tls().moe_x.dev     = l.dev;
            tls().moe_x.l       = l;
            tls().moe_x.fb      = a;
            return;
        }
        tls().moe_x.valid = false;
#endif
        pf_span pf(*this, l, PF_FB, a.seq.T_cap > 8);
        q4fb_launch(st(l), a);
    }

    void mm(const q4_launch & l, const q4a_mm & a) override {
        q4g_dense8_note(a.w);
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
#if defined(Q4_GPU_CUDA)
        flush_deferred_moe_comb(l);
        tls().hc_i8.x = nullptr;
#endif
        ensure_hc_xn_materialized(l);
#endif
        const q4g_stream_t s = st(l);
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        if (a.w.type == q4::T_FITQ) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (tls().moe_x.valid && tls().moe_x.dev == l.dev && a.x == tls().moe_x.fb.y) {
                if (!tls().moe_x.x_ready) {
                    q4fb_launch(st(tls().moe_x.l), tls().moe_x.fb);
                }
                tls().moe_x.valid = false;
            }
#endif
            pf_span        pf(*this, l, a.tiles != nullptr ? PF_GEMM_GROUP : (a.T > 8 ? PF_GEMM : PF_GEMV), a.T > 8);
            const bool     use_fast =
                fitq_fast_ && (tls().fast || (a.T > 8 && tls().prompt_fast) ||
                               ((tls().fast_cls & q4fast_gdn) != 0 && any_fast_.load(std::memory_order_relaxed)));
            const q4_gpu_caps & gc    = gpu_caps(l.dev);
            const uint64_t      min_f = q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out,
                                                              a.tiles != nullptr, use_fast, &gc);
            uint64_t            cap_f = 0;
            float *             buf   = fitq_buf(l.dev, min_f, cap_f);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (l.dev >= 0 && (size_t) l.dev < bp4_.size() && bp4_[(size_t) l.dev].dptr != nullptr &&
                a.w.data == bp4_[(size_t) l.dev].dptr) {
                const bp4_head_info & bh = bp4_[(size_t) l.dev];
                q4g_fitq_mm_bp4_hip(s, a, buf, cap_f, &gc, bh.n_out, bh.max_lo_n2, bh.ctrl, tls().head_argmax,
                                    tls().head_hi4 && dev_is_gfx1100(l.dev));
                return;
            }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (l.dev >= 0 && (size_t) l.dev < bp4_.size() && bp4_[(size_t) l.dev].dptr != nullptr &&
                a.w.data == bp4_[(size_t) l.dev].dptr) {
                const bp4_head_info & bh = bp4_[(size_t) l.dev];
                if (q4g_p4_compiled() && q4g_p4_cur_dev()) {
                    if (q4g_p4_fitq_mm_bp4(s, a, buf, cap_f, bh.n_out, bh.max_lo_n2, bh.ctrl, tls().head_argmax)) {
                        return;
                    }
                } else {
                    q4g_fitq_mm_bp4_cuda(s, a, buf, cap_f, &gc, bh.n_out, bh.max_lo_n2, bh.ctrl, tls().head_argmax,
                                         tls().head_hi4);
                    return;
                }
            }
#endif
            q4g_fitq_mm(s, a, buf, cap_f, &gc, use_fast);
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
        if (gemm_k != 4 && gemm_k != 1 && gemm_k != 2 && a.w.type == q4::T_I8G128 && a.T > 8 &&
            a.cols == nullptr && a.tiles == nullptr &&
            tls().fast_cls != q4fast_router && tls().fast_cls != q4fast_head && tls().fast_cls != 0 &&
            (tls().prompt_fast || any_fast_.load(std::memory_order_relaxed)) &&
            q4g_i8g128_imma_mm_supported(s, a, &gpu_caps(l.dev))) {
            const uint64_t rb    = q4_i8g128_row_bytes(a.w.n_in);
            const uint64_t rfl   = rb / sizeof(float);
            const uint64_t q8cap = (size_t) l.dev < q8_n_.size() ? q8_n_[(size_t) l.dev] : 0ull;
            const int32_t  max_t = rfl > 0u ? (int32_t) std::min<uint64_t>((uint64_t) a.T, q8cap / rfl) : 0;
            if (max_t > 0) {
                pf_span             pf(*this, l, PF_GEMM, true);
                const q4_gpu_caps & gc = gpu_caps(l.dev);
                uint8_t *           xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) max_t));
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
                    q4g_quant_i8g128(s, k.x, k.ldx, k.T, k.w.n_in, xq);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                    if (t0 == 0 && k.T == a.T && a.ldx == a.w.n_in) {
                        tls().hc_i8 = {a.x, xq, a.T, a.w.n_in, l.dev};
                    }
#endif
                    q4g_i8g128_imma_mm(s, k, xq, &gc, tls().prompt_fast);
                    if (tls().kernels2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                }
                return;
            }
        }
        if (gemm_k != 4 && a.T > 8 && a.w.n_out == 1 && a.w.type == q4::T_BF16 && (a.w.n_in & 3) == 0 &&
            a.epi == q4_epi_none && a.cols == nullptr && a.tiles == nullptr &&
            (tls().prompt_fast || any_fast_.load(std::memory_order_relaxed))) {
            pf_span pf(*this, l, PF_GEMM, true);
            q4g_bf16_row1_pf(s, a);
            return;
        }
        if (gemm_k != 4 && a.T > 8 && a.cols == nullptr && a.tiles == nullptr &&
            (q4g_gemm_supported(a.w.type) || a.w.type == q4::T_I8G128)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            tls().moe_x.valid = false;
#endif
#if defined(Q4_GPU_HIP)
            // AMD: the prompt body serves every class, not only a mask class. For 9 <= T < 32, fall through to the
            // batched 8-column decode GEMV path instead of slow canonical GEMM; from T >= 32 use WMMA.
            const bool tc_ok = (tls().fast || tls().prompt_fast) && gemmtc_ && gemm_k == 0 && a.T >= 32 &&
                               dev_gemm_tc(l.dev);
            const bool small_batched = (tls().fast || tls().prompt_fast) && gemmtc_ && gemm_k == 0 && a.T < 32 &&
                                       dev_gemm_tc(l.dev);
            const bool ok    = (tls().fast || tls().prompt_fast) && dev_gemm_mma(l.dev);
#else
            const bool tc_ok         = any_fast_.load(std::memory_order_relaxed) && tls().prompt_fast && gemmtc_ &&
                                       gemm_k == 0 && a.T >= tc_min_t(l.dev) && dev_gemm_tc(l.dev);
            const bool small_batched = q4g_nv_only && !tc_ok && decmm_ && tls().fast && a.w.type == q4::T_Q8_0 &&
                                       a.T <= 32 && tls().fast_cls != q4fast_head && gpu_caps(l.dev).cc >= 70;
            const bool ok            = tls().fast && tls().prompt_fast && dev_gemm_mma(l.dev);  // a mask class, while the prompt path runs
#endif
            if (!small_batched && (a.w.type != q4::T_I8G128 || tc_ok)) {
            pf_span pf(*this, l, PF_GEMM, true);
            if (tc_ok) {
                const int64_t       ldk = q4k_tc_ldk(a.w.n_in);
                if (q4g_nv_only && tls().fast_cls == q4fast_hc && q4g_hc_down_tc_supported(a)) {
                    const q4g_tc_bufs & tb = tc_buf(l.dev, (uint64_t) a.w.n_out * ldk, 0, a.w.n_out, 0, 0, false);
                    q4g_hc_down_tc(s, a, tb);
                    return;
                }
#if defined(Q4_GPU_HIP)
                const bool use_fp22 = (tls().fast_cls == q4fast_router || tls().fast_cls == q4fast_head || tls().fast_cls == 0);
#    if !defined(Q4_GPU_EMU)
                if (dev_is_gfx1151(l.dev) && tls().kernels2 && !use_fp22 && a.w.type == q4::T_I8G128 &&
                    q4g_tc_hip_bf16_direct_ok(a.w)) {
                    const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, 0, 0, false);
                    uint8_t *           xq = reinterpret_cast<uint8_t *>(tb.x16);
                    q4g_quant_i8g128(s, a.x, a.ldx, a.T, a.w.n_in, xq);
                    q4g_gemm_tc_hip_i8g128(s, a, xq, &gpu_caps(l.dev));
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    return;
                }
#    endif
                const bool hip_bf16 = tls().kernels2 && !use_fp22 && q4g_tc_hip_bf16_direct_ok(a.w);
                const q4g_tc_bufs & tb = hip_bf16
                    ? tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, 0, 0, false)
                    : tc_buf(l.dev, (uint64_t) a.w.n_out * (uint64_t) ldk, (uint64_t) a.T * (uint64_t) ldk,
                             (uint64_t) a.w.n_out, (uint64_t) a.T, 0);
#else
                const q4g_tc_bufs & tb  = tc_buf(l.dev, (uint64_t) a.w.n_out * (uint64_t) ldk,
                                                 (uint64_t) a.T * (uint64_t) ldk, (uint64_t) a.w.n_out,
                                                 (uint64_t) a.T, 0);
                const bool use_fp22 = ((!tls().kernels2 && tls().fast_cls == q4fast_gdn) ||
                                       tls().fast_cls == q4fast_router || tls().fast_cls == q4fast_head || tls().fast_cls == 0);
#endif
                q4g_gemm_tc(s, a, tb, false, use_fp22, &gpu_caps(l.dev), tls().kernels2);
                if (tls().kernels2) {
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
                    q4a_mm c = a;
                    q4a_mm q = a;
                    q.y      = q8_buf(l.dev, (uint64_t) a.T);
                    q.ldy    = 1;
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
            pf_span pf(*this, l, PF_GEMM_GROUP, true);
            const int g = gemm_env();
            // from four full tiles' worth of columns on (a chunk of 256 inputs at eight slots): below that the
            // dispatch's tiles are narrower than a quarter of its 64 columns and the canonical grouped GEMM, which
            // shares a decode between 4 columns only, is the better and the exact one
#if defined(Q4_GPU_HIP)
            // AMD: pre-converted X_f16 + wave32 WMMA grouped MoE when supported; falls back to the AMD grouped body.
            if (tls().prompt_fast && gemmtc_ && g == 0 && a.T >= 1 && dev_pf_tc(l.dev)) {
                const int64_t       ldk = q4k_tc_ldk(a.w.n_in);
                const q4g_tc_bufs & tb =
                    tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, (uint64_t) a.T, 0, false);
                q4g_pf_tc(s, a, tb);
                return;
            }
            // AMD: the grouped body is the default of a prompt (its matrix-unit body is the design's, run to run
            // bit-identical: tests/qwen4moe/gpu_real/q4_real_pfil_amd.cpp); MAYA_Q4_GPU_GEMM=canon keeps the
            // canonical grouped GEMM for the A/B
            const bool pf_ok = tls().prompt_fast && g != 1 && a.T >= 2048;
#else
            if (tls().prompt_fast && gemmtc_ && g == 0 && a.T >= pftc_min_t(l.dev) && dev_pf_tc(l.dev)) {
                const int64_t ldk = q4k_tc_ldk(a.w.n_in);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                auto & mx = tls().moe_x;
                if (mx.valid && mx.dev == l.dev && a.x == mx.fb.y && a.ldx == mx.fb.n && a.w.n_in == mx.fb.n) {
                    const int32_t       x_div  = mx.fb.k0;
                    const int32_t       x_rows = (a.T + x_div - 1) / x_div;
                    q4a_mm              ax     = a;
                    ax.x                       = mx.fb.a;
                    const q4g_tc_bufs & tb =
                        tc_buf(l.dev, 0, (uint64_t) x_rows * (uint64_t) ldk, 0, (uint64_t) x_rows, 0, false);
                    q4g_pf_tc(s, ax, tb, mx.x_ready, x_div, false, x_rows);
                    mx.x_ready = true;
                    return;
                }
                mx.valid = false;
#endif
                const q4g_tc_bufs & tb =
                    tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, (uint64_t) a.T, 0, false);
                q4g_pf_tc(s, a, tb);
                return;
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (tls().moe_x.valid && tls().moe_x.dev == l.dev && a.x == tls().moe_x.fb.y) {
                if (!tls().moe_x.x_ready) {
                    q4fb_launch(st(tls().moe_x.l), tls().moe_x.fb);
                }
                tls().moe_x.valid = false;
            }
#endif
            const bool pf_ok = tls().prompt_fast && (g == 2 || g == 3) && a.T >= 2048;
#endif
            if (pf_ok) {
#if defined(Q4_GPU_HIP)
                // the column scales once for the launch, as for the dense bodies above
                if (!csx_on()) {
                    q4g_pf_gemm(s, a);
                } else {
                    q4a_mm c = a;
                    q4a_mm q = a;
                    q.y      = q8_buf(l.dev, (uint64_t) a.T);
                    q.ldy    = 1;
                    q4g_csx(s, q);
                    c.csx = q.y;
                    q4g_pf_gemm(s, c);
                }
#else
                q4g_pf_gemm(s, a);
#endif
            } else {
                q4g_gemm(s, a);
            }
            return;
        }
        // T <= 8 column by column: the fast GEMV family (gpu/q4g_gemvf.cu) for a class the mask lets through and a
        // type it has; else G3's dp4a path for a mask class of Q4_WQ8TYPES; else the canonical GEMV (bit for bit)
        const int P = fast_prec();
        bool      canonical = false;
#if defined(Q4_GPU_HIP)
        if (decmm_ && (any_fast_.load(std::memory_order_relaxed) || (a.T > 8 && tls().prompt_fast)) &&
            ((a.w.type == q4::T_Q8_0 && (tls().fast_cls != q4fast_head || (dev_is_rdna3(l.dev) && tls().kernels2))) ||
             (a.w.type == q4::T_Q4_0 && dev_is_gfx1100(l.dev) && tls().kernels2))) {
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
                    q4g_dec_mm(s, k);
                }
                return;
            }
        }
        canonical = a.w.type == q4::T_Q8_0;  // the direct FP32 decoder is faster than staged integer codes on AMD
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (decmm_ && tls().fast && a.w.type == q4::T_Q8_0 && a.T > 8 && a.T <= 32 && tls().fast_cls != q4fast_head &&
            a.cols == nullptr && a.tiles == nullptr) {
            q4a_mm t8 = a;
            t8.T      = 8;
            if (q4g_dec_mm_supported(t8)) {
                pf_span pf(*this, l, PF_GEMV, true);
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
                    q4g_dec_mm(s, k);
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
            if (decmm_ && p4_dec_dp4a && (tls().fast || tls().fast_cls == q4fast_gdn) &&
                any_fast_.load(std::memory_order_relaxed) && a.T <= 8 &&
                tls().fast_cls != q4fast_router && tls().fast_cls != q4fast_head &&
                q4g_p4_compiled() && q4g_p4_cur_dev()) {
                const size_t   smem = gpu_caps(l.dev).smem_per_block;
                const uint64_t rb   = q4_i8g128_row_bytes(a.w.n_in);
                const uint64_t rfl  = rb / sizeof(float);
                if (q4g_dec_i8g128_fused_supported(a, smem)) {
                    q4g_dec_i8g128_fused(s, a, n_cu);
                } else {
                    uint8_t * xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) a.T));
                    q4g_quant_i8g128(s, a.x, a.ldx, a.T, a.w.n_in, xq);
                    q4g_dec_i8g128(s, a, xq, n_cu);
                }
                return;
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
                    uint8_t * xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) k.T));
                    q4g_quant_i8g128(s, k.x, k.ldx, k.T, k.w.n_in, xq);
                    q4g_dec_i8g128(s, k, xq, n_cu);
                }
            }
#endif
            return;
        }
        // Rebuilt 16-bit BF16 decode GEMV (MAYA_Q4_GPU_KERNELS2: on for FITQ in auto, off for GGUF in auto).
        if (!canonical && tls().kernels2 && decmm_ &&
            (tls().fast || tls().fast_cls == q4fast_gdn || (a.T > 8 && tls().prompt_fast)) &&
            tls().fast_cls != q4fast_head && a.w.type == q4::T_BF16) {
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
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                }
                return;
            }
        }
        bool gdn_wide_q8_fast = false;
#if defined(Q4_GPU_HIP)
        if (!canonical && decmm_ && (tls().fast || (a.T > 8 && tls().prompt_fast)) && a.w.type != q4::T_Q4_0 &&
            (tls().fast_cls != q4fast_head || (a.w.type == q4::T_Q4_K && a.T > 1))) {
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
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (!canonical && decmm_ && tls().fast && a.w.type == q4::T_Q8_0 && a.T >= 2 && a.T <= 16 && gpu_caps(l.dev).cc >= 70 &&
            a.w.n_out >= 1024 && (a.w.n_in % 32) == 0 && a.cols == nullptr && a.tiles == nullptr &&
            tls().fast_cls != q4fast_head) {
            pf_span       pf(*this, l, PF_GEMV, a.T > 8);
            const int64_t ldq = q4_q8_row_floats(a.w.n_in);
            float *       q8  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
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
        // Route wide GDN Q8_0 projections (qkv_gate 10240x2048, ssm_out 2048x4096) at T <= 4 through
        // P=1 zero-LDS dp4a q4k_gemvf_direct — ~2.3x faster than FP32-FMA dec_q8_0 while keeping
        // decode-path KLD ~0.0011 (100% top-1) and PPL delta <= 0.06%.
        gdn_wide_q8_fast = !canonical && !tls().fast && tls().fast_cls == q4fast_gdn &&
                           any_fast_.load(std::memory_order_relaxed) && a.w.type == q4::T_Q8_0 && a.T >= 1 &&
                           a.T <= 4 && a.cols == nullptr && a.tiles == nullptr && a.w.n_out >= 2048 &&
                           (a.w.n_in % 256) == 0 && a.x != nullptr && a.y != nullptr;
        const bool gdn_wide_q8 = !canonical && !gdn_wide_q8_fast && !tls().fast && tls().fast_cls == q4fast_gdn &&
                                 any_fast_.load(std::memory_order_relaxed) && a.w.type == q4::T_Q8_0 && a.T >= 1 &&
                                 a.T <= 8 && a.cols == nullptr && a.tiles == nullptr && a.w.n_out > 0 && a.w.n_in > 0 &&
                                 (a.w.n_in % 32) == 0 && (a.w.n_in / 32) >= 32 && a.x != nullptr && a.y != nullptr;
        if (!canonical && decmm_ && !gdn_wide_q8_fast &&
            ((tls().fast && (tls().fast_cls != q4fast_head || (a.w.type == q4::T_Q4_K && a.T > 1)) &&
              q4g_dec_mm_supported(a)) ||
             gdn_wide_q8)) {
            q4g_dec_mm(s, a, gpu_caps(l.dev).scale_n_cu());
            return;
        }
#endif
        const int  P_eff = gdn_wide_q8_fast ? 1 : P;
        const bool gfast = !canonical && (tls().fast || gdn_wide_q8_fast) && a.cols == nullptr && a.w.n_in % 32 == 0 &&
                           q4g_gemv_fast_supported(a.w.type);
        const bool fast = !canonical && !gfast && tls().fast && a.cols == nullptr && a.w.n_in % 32 == 0 &&
                          q4g_gemv_q8_supported(a.w.type);
        const bool xfast = !canonical && gdnx_ && any_fast_.load(std::memory_order_relaxed) && !gfast && !fast && tls().fast_cls == q4fast_gdn &&
                           a.cols == nullptr && a.w.n_in % 32 == 0 && q4g_gemv_exact_supported(a.w.type);
        pf_span    pf(*this, l, PF_GEMV, a.T > 8);
        q4a_mm     c     = a;
        if (gfast && q4f_quantised(a.w.type)) {  // the activation codes once for every column (q4k_quantf)
            const int64_t ldq = q4_xq_row_floats(a.w.n_in, P_eff);
            float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            q4a_mm        q   = a;
            q.y               = qx;
            q.ldy             = (int32_t) ldq;
            q4g_quant_fast(s, q, P_eff);
            c.x   = qx;
            c.ldx = (int32_t) ldq;
        } else if (fast) {
            const int64_t ldq = q4_q8_row_floats(a.w.n_in);
            float *       q8  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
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
                q4g_gemv_exact(s, k, 0, 0, a.T <= 8 && smem_tiled_decode(l.dev), gpu_caps(l.dev).scale_n_cu());
            } else if (fast) {
                q4g_gemv_q8(s, k);
            } else {
                q4g_gemv(s, k);
            }
        }
    }
    void mm_multi(const q4_launch & l, const q4a_mm * a, int n) override {
        const q4g_stream_t s_cur = st(l);
        for (int i = 0; a != nullptr && i < n; ++i) {
            q4g_dense8_note(a[i].w);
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
            fitq_fast_ && (tls().fast || ((tls().fast_cls & q4fast_gdn) != 0 && any_fast_.load(std::memory_order_relaxed)))) {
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
            a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ && fitq_fast_ && tls().prompt_fast) {
            flush_deferred_moe_comb(l);
            tls().hc_i8.x = nullptr;
            ensure_hc_xn_materialized(l);
            const q4_gpu_caps & gc    = gpu_caps(l.dev);
            const uint64_t      min_f = q4_fitq_mm_min_floats(a[0].T, a[0].w.n_in, a[0].w.n_out, a[0].w.fitq_rot_out,
                                                              false, true, &gc);
            uint64_t            cap_f = 0;
            float *             buf   = fitq_buf(l.dev, min_f, cap_f);
            pf_span             pf(*this, l, PF_GEMM, true);
            if (q4g_fitq_mm_pair_imma_fast(s_cur, a[0], a[1], buf, cap_f, &gc)) {
                return;
            }
        }
        if (multi_ && a != nullptr && n == 4 && a[0].T <= 8 &&
            a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ &&
            (a[2].w.type == q4::T_BF16 || a[2].w.type == q4::T_I8G128) &&
            (a[3].w.type == q4::T_BF16 || a[3].w.type == q4::T_I8G128) &&
            fitq_fast_ && (size_t) l.dev < fitq_.size() && fitq_[(size_t) l.dev] != nullptr &&
            (tls().fast || ((tls().fast_cls & q4fast_gdn) != 0 && any_fast_.load(std::memory_order_relaxed)))) {
            const q4_gpu_caps & gc = gpu_caps(l.dev);
            if (q4g_fitq_cu_mm_pair_bf16_fast(s_cur, a[0], a[1], a[2], a[3], fitq_[(size_t) l.dev],
                                              fitq_n_[(size_t) l.dev], &gc)) {
                return;
            }
            mm_multi(l, a, 2);
            mm_multi(l, a + 2, 2);
            return;
        }
        if (multi_ && a != nullptr && n == 2 && a[0].T <= 8 && a[0].w.type == q4::T_FITQ && a[1].w.type == q4::T_FITQ &&
            fitq_fast_ && (size_t) l.dev < fitq_.size() && fitq_[(size_t) l.dev] != nullptr &&
            (tls().fast || ((tls().fast_cls & q4fast_gdn) != 0 && any_fast_.load(std::memory_order_relaxed)))) {
            const q4_gpu_caps & gc = gpu_caps(l.dev);
            if (q4g_fitq_cu_mm_pair_fast(s_cur, a[0], a[1], fitq_[(size_t) l.dev], fitq_n_[(size_t) l.dev], &gc)) {
                return;
            }
        }
#endif
        // Dense 8-bit group-128 prompt multi-GEMM on cc >= 8.0: quantise x once per chunk into pre-reserved q8_buf.
        // Excludes precision-critical classes (router, head, unclassified) that require FP22 in q4g_gemm_tc.
        if (a != nullptr && n >= 2 && a[0].T > 8 && a[0].w.type == q4::T_I8G128 &&
            gemm_env() != 4 && gemm_env() != 1 && gemm_env() != 2 &&
            tls().fast_cls != q4fast_router && tls().fast_cls != q4fast_head && tls().fast_cls != 0 &&
            (tls().prompt_fast || any_fast_.load(std::memory_order_relaxed))) {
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
                const uint64_t q8cap = (size_t) l.dev < q8_n_.size() ? q8_n_[(size_t) l.dev] : 0ull;
                const int32_t  max_t = rfl > 0u ? (int32_t) std::min<uint64_t>((uint64_t) a[0].T, q8cap / rfl) : 0;
                if (max_t > 0) {
                    pf_span   pf(*this, l, PF_GEMM, true);
                    uint8_t * xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) max_t));
                    for (int32_t t0 = 0; t0 < a[0].T; t0 += max_t) {
                        const int32_t ts = a[0].T - t0 < max_t ? a[0].T - t0 : max_t;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                        const bool hit_hc_i8 =
                            (t0 == 0 && ts == a[0].T && tls().hc_i8.x == a[0].x && tls().hc_i8.xq == xq &&
                             tls().hc_i8.T == a[0].T && tls().hc_i8.n_in == a[0].w.n_in && tls().hc_i8.dev == l.dev);
                        tls().hc_i8.x = nullptr;
                        if (!hit_hc_i8) {
                            if (tls().hc_xn.xn == a[0].x && tls().hc_xn.dev == l.dev) {
                                ensure_hc_xn_materialized(l);
                            }
                            q4g_quant_i8g128(s_cur, a[0].x + (int64_t) t0 * a[0].ldx, a[0].ldx, ts, a[0].w.n_in, xq);
                        }
#else
                        {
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
                            if (q4g_i8g128_imma_mm_pair(s_cur, k0, k1, xq, &gc, tls().prompt_fast)) {
                                if (tls().kernels2) {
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
                            q4g_i8g128_imma_mm(s_cur, k, xq, &gc, tls().prompt_fast);
                            if (tls().kernels2) {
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
        tls().hc_i8.x = nullptr;
        ensure_hc_xn_materialized(l);
#endif
#if defined(Q4_GPU_HIP)
        const bool tc_m_ok = a != nullptr && n >= 2 && a[0].T >= 32 && gemmtc_ && gemm_env() == 0 && tls().prompt_fast &&
                             (tls().fast || tls().prompt_fast) && dev_gemm_tc(l.dev);
#else
        const bool tc_m_ok = a != nullptr && n >= 2 && a[0].T >= tc_min_t(l.dev) && gemmtc_ && gemm_env() == 0 && tls().prompt_fast &&
                             any_fast_.load(std::memory_order_relaxed) && dev_gemm_tc(l.dev);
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
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if (tls().kernels2 && n == 2 && tls().fast_cls == q4fast_hc &&
                    q4g_hc_down_v70_bf16_supported(a[0], a[1])) {
                    const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (uint64_t) a[0].T * (uint64_t) ldk, 0,
                                                    (uint64_t) a[0].T, 0, false);
                    q4g_hc_down_v70_bf16(s, a[0], a[1], tb, &gpu_caps(l.dev));
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    return;
                }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                if (tls().kernels2 && n == 2 && tls().fast_cls == q4fast_hc &&
                    q4g_hc_down_hip_bf16_supported(a[0], a[1], &gpu_caps(l.dev))) {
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
                const bool use_fp22 = (tls().fast_cls == q4fast_router || tls().fast_cls == q4fast_head || tls().fast_cls == 0);
#    if !defined(Q4_GPU_EMU)
                if (dev_is_gfx1151(l.dev) && tls().kernels2 && !use_fp22) {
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
                        q4g_quant_i8g128(s, a[0].x, a[0].ldx, a[0].T, a[0].w.n_in, xq);
                        for (int i = 0; i < n; ++i) {
                            if (a[i].w.n_out > 0 && a[i].w.type == q4::T_I8G128 && q4g_tc_hip_bf16_direct_ok(a[i].w)) {
                                q4g_gemm_tc_hip_i8g128(s, a[i], xq, &gpu_caps(l.dev));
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
                        bool did_x = false;
                        for (int i = 0; i < n; ++i) {
                            if (a[i].w.n_out <= 0 || (a[i].w.type == q4::T_I8G128 && q4g_tc_hip_bf16_direct_ok(a[i].w))) {
                                continue;
                            }
                            q4g_gemm_tc(s, a[i], tb_rem, did_x, false, &gpu_caps(l.dev), all_hip_bf16_rem);
                            if (all_hip_bf16_rem) {
                                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                            }
                            did_x = true;
                        }
                        return;
                    }
                }
#    endif
                bool       all_hip_bf16 = tls().kernels2 && !use_fp22;
                for (int i = 0; i < n && all_hip_bf16; ++i) {
                    if (a[i].w.n_out > 0 && !q4g_tc_hip_bf16_direct_ok(a[i].w)) {
                        all_hip_bf16 = false;
                    }
                }
                const q4g_tc_bufs & tb = all_hip_bf16
                    ? tc_buf(l.dev, 0, (uint64_t) a[0].T * (uint64_t) ldk, 0, 0, 0, false)
                    : tc_buf(l.dev, (uint64_t) max_out * (uint64_t) ldk, (uint64_t) a[0].T * (uint64_t) ldk,
                             (uint64_t) max_out, (uint64_t) a[0].T, 0);
                const bool pass_k2 = use_fp22 ? tls().kernels2 : all_hip_bf16;
                bool did_x = false;
                for (int i = 0; i < n; ++i) {
                    if (a[i].w.n_out <= 0) {
                        continue;
                    }
                    q4g_gemm_tc(s, a[i], tb, did_x, use_fp22, &gpu_caps(l.dev), pass_k2);
                    if (pass_k2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                    did_x = true;
                }
#else
                const q4g_tc_bufs & tb = tc_buf(l.dev, (uint64_t) max_out * (uint64_t) ldk,
                                                (uint64_t) a[0].T * (uint64_t) ldk, (uint64_t) max_out,
                                                (uint64_t) a[0].T, 0);
                bool                did_x = false;
                for (int i = 0; i < n; ++i) {
                    if (a[i].w.n_out <= 0) {
                        continue;
                    }
                    const bool use_fp22 = ((!tls().kernels2 && tls().fast_cls == q4fast_gdn) ||
                                           tls().fast_cls == q4fast_router || tls().fast_cls == q4fast_head || tls().fast_cls == 0);
                    q4g_gemm_tc(s, a[i], tb, did_x, use_fp22, &gpu_caps(l.dev), tls().kernels2);
                    if (tls().kernels2) {
                        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                    }
                    did_x = true;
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
            if (decmm_ && p4_dec_dp4a && (tls().fast || tls().fast_cls == q4fast_gdn) &&
                any_fast_.load(std::memory_order_relaxed) &&
                tls().fast_cls != q4fast_router && tls().fast_cls != q4fast_head &&
                q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_dec_i8g128_multi_supported(a, n)) {
                const auto & caps = gpu_caps(l.dev);
                if (q4g_dec_i8g128_fused_supported(a[0], caps.smem_per_block)) {
                    q4g_dec_i8g128_multi_fused(s_cur, a, n, caps.n_cu);
                } else {
                    const uint64_t rb  = q4_i8g128_row_bytes(a[0].w.n_in);
                    const uint64_t rfl = rb / sizeof(float);
                    uint8_t *      xq  = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) a[0].T));
                    q4g_quant_i8g128(s_cur, a[0].x, a[0].ldx, a[0].T, a[0].w.n_in, xq);
                    q4g_dec_i8g128_multi(s_cur, a, n, xq, caps.n_cu);
                }
                return;
            }
        }
#endif
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if (tls().kernels2 && decmm_ && multi_ && (tls().fast || tls().fast_cls == q4fast_gdn) &&
            tls().fast_cls != q4fast_head && q4g_dec_mixed_v2_multi_supported(a, n)) {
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
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                    if ((size_t) l.dev < fitq_.size() && fitq_[(size_t) l.dev] != nullptr &&
                        fitq_n_[(size_t) l.dev] > 0) {
                        const auto skv = q4_fitq_carve_splitk(fitq_[(size_t) l.dev], fitq_n_[(size_t) l.dev],
                                                              &gpu_caps(l.dev));
                        if (skv.done_cnt != nullptr && fitq_n_[(size_t) l.dev] > skv.reserved_floats) {
                            const uint64_t avail = fitq_n_[(size_t) l.dev] - skv.reserved_floats;
                            const int32_t  cap_p = (int32_t) (avail / (8ull * 16ull * 4ull));
                            sk_part              = fitq_[(size_t) l.dev] + skv.reserved_floats;
                            sk_done              = skv.done_cnt;
                            sk_cap_rt            = std::min<int32_t>(skv.cap_slabs, cap_p);
                        }
                    }
#endif
                    q4g_dec_mixed_v2_multi(s_cur, a, n, gpu_caps(l.dev).n_cu, sk_part, sk_done, sk_cap_rt);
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
                const uint64_t rb  = q4_i8g128_row_bytes(a[0].w.n_in);
                const uint64_t rfl = rb / sizeof(float);
                uint8_t *      xq  = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) a[0].T));
                q4g_quant_i8g128(s_cur, a[0].x, a[0].ldx, a[0].T, a[0].w.n_in, xq);
                q4g_dec_i8g128_multi(s_cur, a, n, xq, caps.n_cu);
            }
            return;
        }
#endif
        if (tls().kernels2 && decmm_ && multi_ && (tls().fast || tls().fast_cls == q4fast_gdn) &&
            tls().fast_cls != q4fast_head && q4g_dec_bf16_v2_multi_supported(a, n)) {
            q4g_dec_bf16_v2_multi(s_cur, a, n, gpu_caps(l.dev).n_cu);
            kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
            q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            return;
        }
#if defined(Q4_GPU_HIP)
        if (decmm_ && multi_ &&
            (tls().fast || (a != nullptr && a[0].w.type == q4::T_Q8_0 && any_fast_.load(std::memory_order_relaxed))) &&
            tls().fast_cls != q4fast_head && q4g_dec_mm_multi_supported(a, n)) {
            q4g_dec_mm_multi(s_cur, a, n, gpu_caps(l.dev).scale_n_cu());
            return;
        }
#else
        if (decmm_ && multi_ &&
            (tls().fast || (tls().fast_cls == q4fast_gdn && any_fast_.load(std::memory_order_relaxed))) &&
            tls().fast_cls != q4fast_head && q4g_dec_mm_multi_supported(a, n)) {
            q4g_dec_mm_multi(s_cur, a, n, gpu_caps(l.dev).scale_n_cu());
            return;
        }
#endif
        if (!multi_ || !tls().fast || a == nullptr || n < 2 || n > 3 || !q4g_mm_multi_supported(a, n)) {
            for (int i = 0; i < n && a != nullptr; ++i) {
                mm(l, a[i]);
            }
            return;
        }
        const q4g_stream_t s = st(l);
        const int          P = fast_prec();
        q4a_mm             c[3] = {};
        for (int i = 0; i < n; ++i) {
            c[i] = a[i];
        }
        if (q4f_quantised(a[0].w.type)) {
            const int64_t ldq = q4_xq_row_floats(a[0].w.n_in, P);
            float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a[0].T);
            q4a_mm        q   = a[0];
            q.y               = qx;
            q.ldy             = (int32_t) ldq;
            q4g_quant_fast(s, q, P);
            for (int i = 0; i < n; ++i) {
                c[i].x   = qx;
                c[i].ldx = (int32_t) ldq;
            }
        }
        q4g_gemv_multi(s, c, n, P, gpu_caps(l.dev).scale_n_cu());
    }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override { q4g_quant_q8(st(l), a); }
    void norm(const q4_launch & l, const q4a_norm & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        if (res16_overlaps(l.dev, a.x, sizeof(float)) || res16_overlaps(l.dev, a.y, sizeof(float))) {
            ensure_res_f32(l);
        }
        if (tls().hc_i8.x == a.y && tls().hc_i8.dev == l.dev) {
            tls().hc_i8.x = nullptr;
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
        pf_span    pf(*this, l, PF_NORM, a.rows > 8);
        const bool allow_many = gpu_caps(l.dev).scale_enabled || tls().verify_window || tls().kernels2;
        if (hcfast_ && (any_fast_.load(std::memory_order_relaxed) || tls().prompt_fast || tls().verify_window) &&
            q4g_norm_fast_supported(a, allow_many)) {
            if (tls().kernels2) {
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
    void rope(const q4_launch & l, const q4a_rope & a) override { q4g_rope(st(l), a); }
    void elem(const q4_launch & l, const q4a_elem & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        if (tls().hc_i8.x == a.y && tls().hc_i8.dev == l.dev) {
            tls().hc_i8.x = nullptr;
        }
        if (tls().hc_xn.xn != nullptr && tls().hc_xn.dev == l.dev) {
            ensure_hc_xn_materialized(l);
        }
#endif
        pf_span pf(*this, l, PF_ELEM, a.rows > 8);
        q4g_elem(st(l), a);
    }
    void steer(const q4_launch & l, const q4a_steer & a) override {
        pf_span pf(*this, l, PF_ELEM, a.rows > 8);
        q4g_steer(st(l), a);
    }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override {
        q4g_dense8_note(a.mix.w_up);
        const q4g_stream_t s = st(l);
        pf_span            pf(*this, l, PF_HC_MIX, a.mix.T > 8);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (dev_is_rdna3(l.dev) && tls().kernels2 && a.mix.T >= 32 && tls().prompt_fast && gemmtc_ &&
            gemm_env() == 0 && dev_gemm_tc(l.dev) && q4g_hc_mix4_supported(a.mix) &&
            q4g_tc_hip_bf16_direct_ok(a.mix.w_up) && ((uintptr_t) a.mix.lo & 15u) == 0u && (a.mix.ldl & 7) == 0) {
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
            q4g_hc_up_mix_hip_bf16_direct(s, a.mix, xn16, ldx16);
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
            const bool          use_fast = fitq_fast_ && (tls().fast || tls().prompt_fast || any_fast_.load(std::memory_order_relaxed));
            const q4_gpu_caps & gc       = gpu_caps(l.dev);
            const uint64_t      mm_min   = q4_fitq_mm_min_floats(1, a.mix.w_up.n_in, D, a.mix.w_up.fitq_rot_out, false,
                                                                 use_fast, &gc);
            uint64_t            cap_f    = 0;
            float *             buf      = fitq_buf(l.dev, mm_min + (uint64_t) D, cap_f);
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
                q4g_fitq_mm(s, gm, buf, mm_cap, &gc, use_fast);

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
        if (a.mix.w_up.type == q4::T_I8G128 && a.mix.T > 8 && gemm_env() == 0 &&
            (tls().prompt_fast || any_fast_.load(std::memory_order_relaxed)) &&
            q4g_i8g128_imma_hc_mix4_supported(s, a.mix, &gpu_caps(l.dev))) {
            const uint64_t rb    = q4_i8g128_row_bytes(a.mix.w_up.n_in);
            const uint64_t rfl   = rb / sizeof(float);
            const uint64_t q8cap = (size_t) l.dev < q8_n_.size() ? q8_n_[(size_t) l.dev] : 0ull;
            const int32_t  max_t = rfl > 0u ? (int32_t) std::min<uint64_t>((uint64_t) a.mix.T, q8cap / rfl) : 0;
            if (max_t > 0) {
                const q4_gpu_caps & gc = gpu_caps(l.dev);
                uint8_t *           xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) max_t));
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
                    q4g_quant_i8g128(s, k.lo, k.ldl, k.T, k.w_up.n_in, xq);
                    q4g_i8g128_imma_hc_mix4(s, k, xq, &gc,
                                            use_recomp ? (rc_res + (int64_t) t0 * rc_ldr) : nullptr, rc_nw,
                                            use_recomp ? (a.mix.xn + (int64_t) t0 * 4) : nullptr, rc_ldr, rc_wg,
                                            tls().prompt_fast, rc_res_fmt);
                    if (tls().kernels2) {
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
        const bool hc_tc_ok = a.mix.T >= 32 && tls().prompt_fast && gemmtc_ && gemm_env() == 0 &&
                              (q4g_gemm_supported(a.mix.w_up.type) || a.mix.w_up.type == q4::T_I8G128) &&
                              dev_gemm_tc(l.dev);
#else
        const bool hc_tc_ok = a.mix.T >= tc_min_t(l.dev) && any_fast_.load(std::memory_order_relaxed) && tls().prompt_fast && gemmtc_ && gemm_env() == 0 &&
                              (q4g_gemm_supported(a.mix.w_up.type) || a.mix.w_up.type == q4::T_I8G128) &&
                              dev_gemm_tc(l.dev);
#endif
        if (hc_tc_ok) {
            const int64_t       D   = (int64_t) a.mix.hc * a.mix.n_embd;
            const int64_t       ldk = q4k_tc_ldk(a.mix.w_up.n_in);
            const bool          mix4 = q4g_hc_mix4_supported(a.mix);
            const int32_t       ts   = mix4 || a.mix.T < 512 ? a.mix.T : 512;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (tls().kernels2 && mix4 && q4g_tc_hip_bf16_direct_ok(a.mix.w_up)) {
                const q4g_tc_bufs & tb = tc_buf(l.dev, 0, (uint64_t) ts * (uint64_t) ldk, 0, 0, 0, false);
                q4g_hc_up_mix_tc(s, a.mix, tb, ts, true, &gpu_caps(l.dev), true);
                kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                return;
            }
#endif
            const q4g_tc_bufs & tb  = tc_buf(l.dev, (uint64_t) D * (uint64_t) ldk, (uint64_t) ts * (uint64_t) ldk,
                                             (uint64_t) D, (uint64_t) ts, mix4 ? 0 : (uint64_t) ts * (uint64_t) D, false);
            q4g_hc_up_mix_tc(s, a.mix, tb, ts, mix4, &gpu_caps(l.dev), tls().kernels2);
            if (tls().kernels2) {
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
        if (tls().kernels2 && hcfast_ && any_fast_.load(std::memory_order_relaxed) && a.mix.w_up.type == q4::T_BF16) {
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
        if (hcfast_ && any_fast_.load(std::memory_order_relaxed)) {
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
        if (hcfast_ && any_fast_.load(std::memory_order_relaxed) && q4g_hc_up_mix_q4k_supported(a.mix)) {
            q4g_hc_up_mix_q4k(s, a.mix);
            return;
        }
#endif
#if defined(Q4_GPU_CUDA)
        if (fast_hc_rank256(l.dev) && hcfast_ && any_fast_.load(std::memory_order_relaxed) &&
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
        tls().hc_i8.x = nullptr;
#endif
        pf_span pf(*this, l, PF_HC_COMB, a.combine.T > 8);
        q4g_hc_combine(st(l), a.combine, q4g_nv_only && tls().prompt_fast);
    }
    void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().hc_xn = {};
#endif
        if (hcfast_ && (any_fast_.load(std::memory_order_relaxed) || tls().prompt_fast) &&
            q4g_hc_combine_norm_supported(c, n, tls().kernels2)) {
#if !defined(Q4_GPU_HIP)
            if (tls().kernels2) {
                uint16_t * xq_p    = nullptr;
                int32_t    xq_rb   = 0;
                bool       skip_xn = false;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                tls().hc_i8.x = nullptr;
                const q4_gpu_caps & gc = gpu_caps(l.dev);
                if (gc.cc >= 80 && (gc.i8g128_imma_state == 2 || gc.i8g128_imma_state == 4) &&
                    c.hc == 4 && c.T > 8 && c.n_embd > 0 && (c.n_embd & 127) == 0 && c.n_embd <= 2048 &&
                    n.ldy == c.n_embd && (size_t) l.dev < q8_n_.size()) {
                    const uint64_t rb    = q4_i8g128_row_bytes(c.hc * c.n_embd);
                    const uint64_t needf = (rb / sizeof(float)) * (uint64_t) c.T;
                    if (q8_n_[(size_t) l.dev] >= needf) {
                        uint8_t * xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, needf));
                        xq_p         = reinterpret_cast<uint16_t *>(xq);
                        xq_rb        = (int32_t) rb;
                        tls().hc_i8  = {n.y, xq, c.T, c.hc * c.n_embd, l.dev};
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
                if (tls().prompt_fast && res16_mode_ > 0 && skip_xn && c.hc == 4 && c.T > 8 && c.n_embd <= 2048 &&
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
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (tls().kernels2 && c.hc == 4 && c.T >= 32 && gemmtc_ && gemm_env() == 0 && dev_gemm_tc(l.dev)) {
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
            q4g_hc_combine_norm(st(l), c, n, nullptr, 0, tls().kernels2);
            if (tls().kernels2 && c.T > 8) {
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
        return hcfast_ && decmm_ && fitq_fast_ && tls().kernels2 && gpu_caps(l.dev).sched_units() >= 32;
    }
    bool hc_norm_down_inj(const q4_launch & l, const q4a_norm & n, const q4a_mm & down, const q4a_mm & inj,
                          float * rstd_out) override {
        if (!hcfast_ || !decmm_ || !tls().kernels2 || !tls().fast || gpu_caps(l.dev).sched_units() < 32) {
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
        q4g_hc_norm_down_inj_i8g128(st(l), n, down, inj, rstd_out);
        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    bool hc_up_mix_recomp(const q4_launch & l, const q4a_hc_mix & m, const float * res, const float * nw,
                          int32_t w_groups, const float * rstd) override {
        if (!hcfast_ || !decmm_ || !tls().kernels2 || gpu_caps(l.dev).sched_units() < 32 || res == nullptr ||
            rstd == nullptr || m.n_embd != 2048 || m.hc != 4 ||
            !q4g_hc_up_mix_i8g128_supported(m, gpu_caps(l.dev).smem_per_block)) {
            return false;
        }
        q4g_dense8_note(m.w_up);
        q4g_hc_up_mix_i8g128_recomp(st(l), m, res, nw, w_groups, rstd, gpu_caps(l.dev).n_cu);
        kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
        q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    bool fitq_moe_down_hc(const q4_launch & l, const q4a_moe & a, const float * hc_inj) override {
        if (a.down.type != q4::T_FITQ || hc_inj == nullptr) {
            return false;
        }
        const bool use_fast = fitq_fast_ && tls().fast;
        if (!use_fast) {
            return false;
        }
        const q4_gpu_caps & gc = gpu_caps(l.dev);
        if (gc.sched_units() < 32) {
            return false;
        }
        pf_span        pf(*this, l, PF_MOE_DOWN, a.T > 8);
        const uint64_t min_f = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
        uint64_t       cap_f = 0;
        float *        buf   = fitq_buf(l.dev, min_f, cap_f);
        return q4g_fitq_moe_down_hc(st(l), a, hc_inj, buf, cap_f, &gc, use_fast);
    }
    bool window_commit(const q4_launch & l, const q4a_win_commit & a) override {
        if (!dev_is_gfx1100(l.dev)) {
            return false;
        }
        q4g_window_commit_hip(st(l), a);
        return true;
    }
    void set_head_hi4(bool on) override { tls().head_hi4 = on; }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    bool fitq_moe_down_hc_norm(const q4_launch & l, const q4a_moe & a, const q4a_hc_combine & c,
                               const q4a_norm & n) override {
        if (a.down.type != q4::T_FITQ || !hcfast_ || !fitq_fast_ || !tls().fast) {
            return false;
        }
        const q4_gpu_caps & gc = gpu_caps(l.dev);
        pf_span        pf(*this, l, PF_MOE_DOWN, a.T > 8);
        const uint64_t min_f = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, true, &gc);
        uint64_t       cap_f = 0;
        float *        buf   = fitq_buf(l.dev, min_f, cap_f);
        return q4g_fitq_moe_down_hc_norm(st(l), a, c, n, buf, cap_f, &gc, true);
    }
    void set_head_hi4(bool on) override { tls().head_hi4 = on; }
#endif
    bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, float * y) override {
        q4g_dense8_note(gate.w);
        q4g_dense8_note(up.w);
        if (decmm_ && tls().fast && q4g_shexp_gu_swiglu_supported(gate, up, y)) {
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
        if (!tls().prompt_fast || !tls().fast || gate.T < 32 || gate.w.type != q4::T_I8G128 ||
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
        const uint64_t rfl    = (rb_in + sizeof(float) - 1) / sizeof(float);
        const uint64_t cap_fl = (16ULL << 20) / sizeof(float);
        const int32_t  max_t  = (int32_t) std::max<uint64_t>(1, cap_fl / std::max<uint64_t>(1, rfl));
        uint8_t *      xq     = reinterpret_cast<uint8_t *>(q8_buf(l.dev, rfl * (uint64_t) std::min(gate.T, max_t)));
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
            const bool hit_hc_i8 =
                (t0 == 0 && ts == gate.T && gate.ldx == gate.w.n_in && tls().hc_i8.x == gate.x &&
                 tls().hc_i8.xq == xq && tls().hc_i8.T == gate.T && tls().hc_i8.n_in == gate.w.n_in &&
                 tls().hc_i8.dev == l.dev);
            tls().hc_i8.x = nullptr;
            if (!hit_hc_i8) {
                q4g_quant_i8g128(s, kg.x, kg.ldx, ts, kg.w.n_in, xq);
            }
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
        q4g_dense8_note(down.w);
        const auto & caps = gpu_caps(l.dev);
        if (down.w.type == q4::T_I8G128 &&
            q4g_dec_i8g128_swiglu_supported(down, shgu, ld_shgu, caps.smem_per_block)) {
            q4g_dec_i8g128_swiglu(st(l), down, shgu, ld_shgu, caps.n_cu);
            return true;
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (down.w.type == q4::T_I8G128 &&
            q4g_dec_i8g128_swiglu_f32_supported(down, shgu, ld_shgu, caps.smem_per_block)) {
            q4g_dec_i8g128_swiglu_f32(st(l), down, shgu, ld_shgu, caps.n_cu);
            return true;
        }
#endif
        if (tls().kernels2 && decmm_ && tls().fast &&
            q4g_dec_bf16_v2_swiglu_supported(down, shgu, ld_shgu, caps.smem_per_block)) {
            q4g_dec_bf16_v2_swiglu(st(l), down, shgu, ld_shgu, caps.n_cu);
            kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
            q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    bool gdn_step_t1(const q4_launch & l, const q4a_gdn & g) override {
        if (gdnfast_ && any_fast_.load(std::memory_order_relaxed) && q4g_gdn_fast_supported(g)) {
            const int sched = gpu_caps(l.dev).sched_units();
            if (tls().kernels2 && sched <= 2 * g.Hv) {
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
        if (tls().prompt_fast && gdnfast_ && q4g_gdn_conv_prep_pf_supported(g)) {
            pf_span pf(*this, l, PF_GDN, true);
            q4g_gdn_conv_prep_pf(st(l), g);
            return true;
        }
        return false;
    }
    bool gdn_pf_compact_ok(const q4_launch & l, const q4a_gdn & g) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const q4_gpu_caps & gc = gpu_caps(l.dev);
        if (!tls().prompt_fast || !gdnfast_ || !gemmtc_ || !fitq_fast_ || g.seq.T_cap <= 16 || g.st.win != nullptr ||
            (!gc.has_sm80_mma && !gc.has_hmma1688) || (gc.fitq_imma_state != 2 && gc.fitq_imma_state != 4)) {
            return false;
        }
        if (!q4g_gdn_conv_prep_pf_supported(g) || !q4g_gdn_wy_tc_supported(g, tls().kernels2)) {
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
        if (!tls().prompt_fast || !gdnfast_ || !fitq_fast_ || a.w.type != q4::T_FITQ || a.T <= 16 ||
            g.st.win != nullptr) {
            return false;
        }
        const q4_gpu_caps & gc    = gpu_caps(l.dev);
        const uint64_t      min_f = q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out, false, true, &gc);
        uint64_t            cap_f = 0;
        float *             buf   = fitq_buf(l.dev, min_f, cap_f);
        pf_span             pf(*this, l, PF_GEMM, true);
        q4a_mm              ab         = a;
        const uint64_t hc_q8_need =
            (q4_i8g128_row_bytes(4 * a.w.n_out) / sizeof(float)) * (uint64_t) a.T;
        const bool want_bf16 = hcfast_ && tls().kernels2 && res16_mode_ > 0 && a.epi == q4_epi_none &&
                               gc.cc >= 80 && (gc.i8g128_imma_state == 2 || gc.i8g128_imma_state == 4) &&
                               (size_t) l.dev < q8_n_.size() && q8_n_[(size_t) l.dev] >= hc_q8_need &&
                               a.w.n_out <= 2048 && (a.w.n_out & 127) == 0 && a.y != nullptr &&
                               (((uintptr_t) a.y & 15u) == 0u) && a.ldy == a.w.n_out;
        if (want_bf16) {
            ab.epi = q4_epi_bf16;
        }
        const bool ok = q4g_fitq_gdn_out_mm_fast(st(l), g, ab, buf, cap_f, &gc);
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
        const bool use_fast = fitq_fast_ && (tls().fast || tls().prompt_fast);
        if (!use_fast) {
            return false;
        }
        const q4_gpu_caps & gc = gpu_caps(l.dev);
#    if defined(Q4_GPU_CUDA)
        const uint64_t min_f = q4_fitq_mm_min_floats(e.T, e.gate_up.n_in, e.gate_up.n_out, e.gate_up.fitq_rot_out,
                                                     true, true, &gc);
#    else
        if (e.gate_up.fitq_shared_in == 0 || e.k0 != e.k_il || e.k0 <= 0 || e.T <= 8 || e.n_tiles <= 0) {
            return false;
        }
        const uint64_t min_f =
            q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
#    endif
        uint64_t cap_f = 0;
        float *  buf   = fitq_buf(l.dev, min_f, cap_f);
        pf_span  pf(*this, l, PF_GEMM_GROUP, true);
        bool     contig_act = false;
        bool     f32_swiglu = false;
        const bool ok = q4g_fitq_moe_pf_up(st(l), e, buf, cap_f, &gc, true, true, &contig_act, &f32_swiglu);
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
        const q4_gpu_caps & gc        = gpu_caps(l.dev);
        const bool          down_bf16 = (q4_moe_bf16_mode() >= 2) && q4g_fitq_moe_pf_down_can_bf16(e, &gc);
        const bool          use_t128  = q4g_fitq_v70_tile128_ok(e, &gc) || q4g_fitq_imma_tile128_ok(e, &gc);
        q4a_mm              a{};
        a.w       = e.down;
        a.x       = e.act;
        a.ldx     = e.lda;
        a.y       = e.lane;
        a.ldy     = e.ldlane;
        a.T       = e.T * e.k_il;
        a.epi     = down_bf16 ? q4_epi_bf16 : q4_epi_none;
        a.cols    = e.bucket;
        a.tiles   = e.tiles;
        a.n_tiles = use_t128 ? std::min<int32_t>(e.n_tiles, e.n_expert + (e.T * e.k_il) / 128) : e.n_tiles;
        const uint64_t min_f =
            q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out, true, true, &gc);
        uint64_t cap_f = 0;
        float *  buf   = fitq_buf(l.dev, min_f, cap_f);
        bool contig_down = false;
        {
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
            q4g_fitq_mm_fast_swiglu_bf16(st(l), a, buf, cap_f, &gc, use_t128 ? 128 : 64, contig_act,
                                         (down_bf16 && e.inv_bucket != nullptr) ? &contig_down : nullptr, f32_swiglu);
        }
        q4a_fb c = comb;
        c.op     = down_bf16 ? q4fb_moe_comb_bf16 : q4fb_moe_comb;
        c.idx    = contig_down ? e.inv_bucket : nullptr;
#    if defined(Q4_GPU_CUDA)
        flush_deferred_moe_comb(l);
        if (down_bf16 && tls().kernels2 && e.T > 8 && (c.n & 3) == 0 && c.n <= 2048 && c.k_il > 0 &&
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
            const bool use_fast = fitq_fast_ && (tls().fast || tls().prompt_fast);
            if (!use_fast) {
                return false;
            }
            const q4_gpu_caps & gc    = gpu_caps(l.dev);
            const uint64_t      min_f = q4_fitq_mm_min_floats(e.T, e.gate_up.n_in, e.gate_up.n_out,
                                                              e.gate_up.fitq_rot_out, true, true, &gc);
            uint64_t            cap_f = 0;
            float *             buf   = fitq_buf(l.dev, min_f, cap_f);
            pf_span             pf(*this, l, PF_GEMM_GROUP, true);
            return q4g_fitq_moe_pf_up(st(l), e, buf, cap_f, &gc, true);
        }
#endif
#if defined(Q4_GPU_HIP)
        if (q4a_moe_merged(e) && e.gate_up.type == q4::T_FITQ) {
            const bool use_fast = fitq_fast_ && (tls().fast || tls().prompt_fast);
            if (!use_fast || e.gate_up.fitq_shared_in == 0 || e.k0 != e.k_il || e.k0 <= 0 || e.T <= 8 ||
                e.n_tiles <= 0) {
                return false;
            }
            const q4g_stream_t  s     = st(l);
            const q4_gpu_caps & gc    = gpu_caps(l.dev);
            const uint64_t      min_f =
                q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
            uint64_t            cap_f = 0;
            float *             buf   = fitq_buf(l.dev, min_f, cap_f);
            pf_span             pf(*this, l, PF_GEMM_GROUP, true);
            if (!q4g_fitq_moe_pf_up(s, e, buf, cap_f, &gc, true)) {
                return false;
            }
            q4a_elem sw{};
            sw.op   = q4_elem_swiglu;
            sw.a    = e.act;
            sw.lda  = 2 * e.n_ff;
            sw.b    = e.act + e.n_ff;
            sw.ldb  = 2 * e.n_ff;
            sw.y    = e.act;
            sw.ldy  = 2 * e.n_ff;
            sw.rows = e.T * e.k0;
            sw.n    = e.n_ff;
            q4g_elem(s, sw);
            return true;
        }
        if (!tls().prompt_fast || !gemmtc_ || gemm_env() != 0 || !dev_pf_tc(l.dev) || q4a_moe_merged(e) ||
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
        a.cols    = e.bucket;
        a.tiles   = e.tiles;
        a.n_tiles = e.n_tiles;
        q4g_pf_tc(s, a, tb, false, e.k0, false);
        a.w = e.up;
        q4g_pf_tc(s, a, tb, true, e.k0, true);
        return true;
#else
        (void) l;
        (void) e;
        return false;
#endif
    }
    void router(const q4_launch & l, const q4a_router & a) override {
        pf_span pf(*this, l, PF_ROUTER, a.T > 8);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().moe_grp_sel  = nullptr;
        tls().moe_grp_t    = 0;
        tls().moe_rot_fitq = nullptr;
        tls().moe_rot_x    = nullptr;
        tls().moe_rot_t    = 0;
        bool did_rot       = false;
        if (tls().kernels2 && attnfast_ && fitq_fast_ && any_fast_.load(std::memory_order_relaxed) &&
            (size_t) l.dev < fitq_.size() && fitq_[(size_t) l.dev] != nullptr && fitq_n_[(size_t) l.dev] > 0 &&
            q4g_fitq_router_top8_imma_group(st(l), a, fitq_[(size_t) l.dev], fitq_n_[(size_t) l.dev],
                                            &gpu_caps(l.dev), &did_rot)) {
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
#endif
        if (tls().kernels2 && attnfast_ && any_fast_.load(std::memory_order_relaxed) && q4g_router_v2_supported(a)) {
            q4g_router_v2(st(l), a);
            kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
            q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (attnfast_ && any_fast_.load(std::memory_order_relaxed) && q4g_router_fast_supported(a)) {
            q4g_router_fast(st(l), a);
            return;
        }
        q4g_router(st(l), a);
    }
    // the prefill dispatch (4.7): the router's counts, the experts' prefix sums and tiles, the slot lists
    void moe_count(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
        q4g_moe_count(st(l), a);
    }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (fitq_fast_ && (tls().fast || tls().prompt_fast) && q4_moe_bf16_mode() >= 1 &&
            (q4g_fitq_v70_tile128_ok(a, &gpu_caps(l.dev)) || q4g_fitq_imma_tile128_ok(a, &gpu_caps(l.dev)))) {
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
    }
    // the routed experts: at T <= 8 the fast family where the mask's class lets it through and the shapes fit (one
    // launch per pass, the k_il slots looped inside the work-group), else G7's canonical kernels (bit for bit)
    void moe_up(const q4_launch & l, const q4a_moe & a) override {
        pf_span            pf(*this, l, PF_MOE_UP, a.T > 8);
        const q4g_stream_t s  = st(l);
        const bool         mr = q4a_moe_merged(a);
        const uint32_t     ty = q4a_moe_gu_type(a);
        if (ty == q4::T_FITQ) {
            const bool          use_fast = fitq_fast_ && tls().fast;
            const q4_gpu_caps & gc       = gpu_caps(l.dev);
            const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_embd, 2 * a.n_ff, use_fast, &gc);
            uint64_t            cap_f    = 0;
            float *             buf      = fitq_buf(l.dev, min_f, cap_f);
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
            return;
        }
        const q4_wdesc     w  = mr ? a.gate_up : a.gate;
        bool               use_fast   = false;
        bool               use_gu_cu  = false;
        if (moe_wide_) {
            if (moe_fast_base(a)) {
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
            use_fast = moe_fast(a);
        }
        if (!use_fast) {
            if (decmm_ && tls().fast && (tls().fast_cls & q4fast_experts) != 0 && q4g_moef_q4k_up_supported(a)) {
                q4g_moef_q4k_up(s, a);
                return;
            }
#if defined(Q4_GPU_CUDA)
            if (smem_tiled_decode(l.dev) && decmm_ && tls().fast && (tls().fast_cls & q4fast_experts) != 0 &&
                q4g_moef_iq4xs_up_supported(a)) {
                q4g_moef_iq4xs_up(s, a);
                return;
            }
#endif
            q4g_moe_up(s, a);
            return;
        }
        const int      P   = fast_prec();
        q4a_moevf      g   = moe_args(a, w);
        g.x                = a.cur;
        g.ldx              = a.ldx;
        if (q4f_quantised(ty)) {  // the tokens' rows as codes once (both passes read them)
            const int64_t ldq = q4_xq_row_floats(w.n_in, P);
            float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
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
        pf_span            pf(*this, l, PF_MOE_DOWN, a.T > 8);
        const q4g_stream_t s = st(l);
        if (a.down.type == q4::T_FITQ) {
            const bool          use_fast = fitq_fast_ && tls().fast;
            const q4_gpu_caps & gc       = gpu_caps(l.dev);
            const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
            uint64_t            cap_f    = 0;
            float *             buf      = fitq_buf(l.dev, min_f, cap_f);
            q4g_fitq_moe_down(s, a, buf, cap_f, &gc, use_fast);
            return;
        }
        bool               use_fast    = false;
        bool               use_down_cu = false;
        if (moe_wide_) {
            if (moe_fast_base(a)) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
                use_down_cu = decmm_ && q4g_moef_down_cu_supported(a.down.type, a.down.row_bytes, true);
#endif
                use_fast = use_down_cu || q4g_moevf_supported(a.down.type, a.down.row_bytes);
            }
        } else {
            use_fast = moe_fast(a);
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
            use_down_cu = use_fast && decmm_ && q4g_moef_down_cu_supported(a.down.type, a.down.row_bytes, false);
#endif
        }
        if (!use_fast) {
            if (decmm_ && tls().fast && (tls().fast_cls & q4fast_experts) != 0 && q4g_moef_q4k_down_supported(a)) {
                q4g_moef_q4k_down(s, a);
                return;
            }
            q4g_moe_down(s, a);
            return;
        }
        const int     P   = fast_prec();
        const int64_t ldq = q4_xq_row_floats(a.down.n_in, P);
        float *       qa  = nullptr;
        if (q4f_quantised(a.down.type)) {  // the slots' act rows as codes; a float type reads them as they are
            qa     = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) (a.T * a.k0));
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
        g.src       = qa != nullptr ? qa : a.act;
        g.ldq       = (int32_t) (qa != nullptr ? ldq : a.lda);
        g.wts       = a.wts;
        g.lwt       = a.lwt;
        g.y         = a.out;
        g.ldy       = a.ldo;
        g.sh        = a.sh;
        g.ldsh      = a.ldh;
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
        if (use_down_cu) {
            q4g_moef_down_cu(s, g, P);
            return;
        }
#endif
        q4g_moevf_down(s, g, P);
    }

    void attn_prep(const q4_launch & l, const q4a_attn_prep & a) override {
        pf_span pf(*this, l, PF_ATTN_PREP, a.seq.T_cap > 8);
        if (q4k_packed(a.kv)) {
            q4g_attn_prep(st(l), a);
            return;
        }
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
        if (attnfast_ && any_fast_.load(std::memory_order_relaxed) && gpu_caps(l.dev).warp == 32 &&
            q4g_attn_prep_fast_supported(a)) {
            q4g_attn_prep_fast(st(l), a);
            return;
        }
#endif
        q4g_attn_prep(st(l), a);
    }
    void qsa_pool(const q4_launch & l, const q4a_qsa & a) override {
        pf_span pf(*this, l, PF_QSA_POOL, a.pool.seq.T_cap > 8);
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
        if (attnfast_ && any_fast_.load(std::memory_order_relaxed) && gpu_caps(l.dev).warp == 32 &&
            q4g_qsa_pool_fast_supported(a.pool)) {
            q4g_qsa_pool_fast(st(l), a.pool, a.pools_cap);
            return;
        }
#endif
        q4g_qsa_pool(st(l), a.pool, a.pools_cap);
    }
    void qsa_score(const q4_launch & l, const q4a_qsa & a) override {
        pf_span pf(*this, l, PF_QSA_SEL, a.sel.seq.T_cap > 8);
        const bool qsa_tc_base =
            tls().prompt_fast && gemmtc_ && a.sel.seq.T_cap > 8 && q4g_qsa_tc_supported(a.sel, false);
        const bool qsa_tc_k2 = !qsa_tc_base && tls().prompt_fast && gemmtc_ && tls().kernels2 &&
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
        if (attnfast_ && any_fast_.load(std::memory_order_relaxed) && q4g_qsa_score_fast_supported(a.sel)) {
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
        pf_span pf(*this, l, PF_ATTN, a.seq.T_cap > 8);
        if (q4k_packed(a.kv)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (tls().prompt_fast && gemmtc_ && tls().kernels2 && a.seq.T_cap >= 64 && !a.kv.clock_base &&
                a.kp == 4 && (a.kv.k_bits || !a.kv.tail) && q4g_attn_pf_supported(a, true)) {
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
        if (attnfast_ && any_fast_.load(std::memory_order_relaxed) && q4g_attn_fast_supported(a)) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_p4_attn_dec(st(l), a)) {
                return;
            }
#endif
            q4g_attn_fast(st(l), a);
            return;
        }
        if (tls().prompt_fast && gemmtc_ && q4g_attn_pf_supported(a, tls().kernels2)) {
            uint16_t * kv_f16   = nullptr;
            int32_t    kv_cells = 0;
            if (tls().kernels2 && a.kv.kv_type != q4a_kv_f32) {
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
            q4g_attn_pf(st(l), a, tls().kernels2, kv_f16, kv_cells, gpu_caps(l.dev).n_cu);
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
        pf_span pf(*this, l, PF_PLE, a.seq.T_cap > 8);
        q4g_ple_gate(st(l), a);
    }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        flush_deferred_moe_comb(l);
        ensure_hc_xn_materialized(l);
        ensure_res_f32(l);
#endif
        pf_span pf(*this, l, PF_PLE, a.seq.T_cap > 8);
        q4g_ple_conv(st(l), a);
    }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_conv(st(l), a);
    }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_prep(st(l), a);
    }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        if (tls().prompt_fast && gemmtc_ && a.seq.T_cap > 8 && a.st.win == nullptr &&
            q4g_gdn_wy_tc_supported(a, tls().kernels2)) {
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
                if (tls().kernels2 && !gpu_caps(l.dev).has_sm80_mma) {
                    kernels2_launches_.fetch_add(1, std::memory_order_relaxed);
                    q4g_kernels2_global_counter().fetch_add(1, std::memory_order_relaxed);
                }
                q4g_gdn_wy_tc(st(l), a, wy_p, cap_b / sizeof(float), &gpu_caps(l.dev));
                return;
            }
        }
        q4g_gdn_scan(st(l), a);
    }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_wy(st(l), a); }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        if (tls().prompt_fast && gdnfast_ && q4g_gdn_out_pf_supported(a)) {
            q4g_gdn_out_pf(st(l), a);
            return;
        }
        q4g_gdn_out(st(l), a);
    }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override { q4g_decode_rows(st(l), a); }
    void selftest(const q4_launch & l, const q4a_selftest & a) override { Q4G_CHECK(q4g_selftest(st(l), a)); }

    // the families whose packages have not landed (the schedule runs the fallbacks above instead)
#define Q4G_NOT_BUILT(name, arg, pkg) \
    void name(const q4_launch &, const arg &) override { not_built(#name, pkg); }
    Q4G_NOT_BUILT(qsa_topk, q4a_qsa, "G8 (qsa_score runs the top-k)")
    Q4G_NOT_BUILT(attn_merge, q4a_attn, "G8 (attn runs the merge)")
    void embed(const q4_launch & l, const q4a_head & a) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().res16    = {};
        tls().hc_xn    = {};
        tls().hc_i8.x  = nullptr;
        tls().blk_bf16 = {};
#endif
        q4g_embed(st(l), a);
    }
    bool embed_raw_supported(uint32_t type) const override { return q4g_embed_raw_supported(type); }
    bool embed_raw(const q4_launch & l, const uint8_t * raw, uint32_t type, uint64_t row_bytes, int32_t T,
                   int32_t n_embd, int32_t hc, float * res) override {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        tls().res16    = {};
        tls().hc_xn    = {};
        tls().hc_i8.x  = nullptr;
        tls().blk_bf16 = {};
#endif
        return q4g_embed_raw(st(l), raw, type, row_bytes, T, n_embd, hc, res);
    }
    void mtp_in(const q4_launch & l, const q4a_head & a) override { q4g_mtp_in(st(l), a); }
    void draft_pick(const q4_launch & l, const q4a_head & a) override { q4g_draft_pick(st(l), a); }
    bool top_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                  void * out_dev) override {
        q4g_row_top(st(l), logits, n_rows, n_vocab, k, scratch, out_dev);
        return true;
    }
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    bool argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                     int32_t * out_dev) override {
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
    const q4_gpu_caps & gpu_caps(int dev) const {
        static const q4_gpu_caps empty{};
        return (size_t) dev < caps_.size() ? caps_[(size_t) dev].gpu : empty;
    }
    bool dev_gemm_tc(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].gemm_tc; }
    bool dev_gemm_mma(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].gemm_mma; }
    bool dev_pf_tc(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].pf_tc; }
#if defined(Q4_GPU_HIP)
    bool dev_is_gfx1151(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].is_gfx1151; }
    bool dev_is_gfx1100(int dev) const { return (size_t) dev < caps_.size() && caps_[(size_t) dev].is_gfx1100; }
    bool dev_is_rdna3(int dev) const {
        return (size_t) dev < caps_.size() && (caps_[(size_t) dev].is_gfx1151 || caps_[(size_t) dev].is_gfx1100);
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
    // Short-prompt TC thresholds on CUDA: keep v1.2.6 cutoffs (128 dense, 2048 MoE slots = 256 tokens at k_il=8)
    // when scaling is off so <=80-SM cards stay bit-identical to v1.2.6; lower when scaling is active (or overridden).
    int32_t tc_min_t(int dev) const {
        if (tc_min_t_env_ > 0) {
            return tc_min_t_env_;
        }
        return gpu_caps(dev).scale_enabled ? 32 : 128;
    }
    int32_t pftc_min_t(int dev) const {
        if (pftc_min_t_env_ > 0) {
            return pftc_min_t_env_;
        }
        return (gpu_caps(dev).scale_enabled || gpu_caps(dev).n_cu >= 80) ? 512 : 2048;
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
#else
        (void) dev;
        return false;
#endif
    }
    // The routed experts' fast passes require the class, act buffer and a tile that fits.
    bool moe_fast_base(const q4a_moe & a) const {
        return tls().fast && (tls().fast_cls & q4fast_experts) != 0 && a.T <= 8 && a.act != nullptr && a.k_il > 0;
    }
    bool moe_fast(const q4a_moe & a) const {
        if (!moe_fast_base(a)) {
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
    float *      q8_buf(int dev, uint64_t floats) {  // reserve_fast took it at creation
        if ((size_t) dev >= q8_.size() || q8_n_[(size_t) dev] < floats) {
            throw q4::error("GPU backend: the fast GEMV's input scratch was not reserved for " +
                            std::to_string(floats) + " floats");
        }
        return q8_[(size_t) dev];
    }
    // the precision of the fast GEMV's activation codes (q4k_quantf: 1 = int8, 2 = 16-bit); MAYA_Q4_GPU_FASTPREC
    // overrides the per-class choice
    int fast_prec() const {
        const int p = fast_prec_env();
        if (p == 1 || p == 2) {
            return p;
        }
#if defined(Q4_GPU_HIP)
        if (tls().fast_cls == q4fast_attn) {
            return 2;
        }
#endif
        return tls().fast_cls != 0 && tls().fast_cls & prec2_ ? 2 : 1;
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
    struct deferred_moe_x {
        bool      valid   = false;
        bool      x_ready = false;
        int       dev     = -1;
        q4_launch l{};
        q4a_fb    fb{};
    };
#endif
    struct tls_hints {
        bool     fast          = false;  // this class's decode GEMV (q4fast_*)
        bool     prompt_fast   = false;  // the prompt-sized GEMMs' fast bodies (set_prompt_fast)
        bool     verify_window = false;  // verify-window fast norm over all rows (set_verify_window)
        bool     kernels2      = false;  // rebuilt shared kernels (MAYA_Q4_GPU_KERNELS2)
        uint32_t fast_cls    = 0;      // the class of the next mm calls (q4fast_*; 0: unknown)
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
        bool head_argmax = false;
        bool            head_hi4    = false;
        const int32_t *            moe_grp_sel  = nullptr;
        int32_t                    moe_grp_t    = 0;
        const q4_fitq_slice_desc * moe_rot_fitq = nullptr;
        const float *              moe_rot_x    = nullptr;
        int32_t                    moe_rot_t    = 0;
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        deferred_moe_x moe_x{};
        struct hc_i8_cache {
            const float * x    = nullptr;
            uint8_t *     xq   = nullptr;
            int32_t       T    = 0;
            int32_t       n_in = 0;
            int           dev  = -1;
        } hc_i8{};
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

    struct dev_caps {
        q4_gpu_caps gpu{};
        bool        gemm_tc  = false;
        bool        gemm_mma = false;
        bool        pf_tc    = false;
#if defined(Q4_GPU_HIP)
        bool        is_gfx1151 = false;
        bool        is_gfx1100 = false;
#endif
    };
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
    std::atomic<bool>     any_fast_{false};  // set_fast(true) was called (never under --repeatable)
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
    const q4g_tc_bufs & tc_buf(int dev, uint64_t need_w16, uint64_t need_x16, uint64_t need_wr, uint64_t need_cs,
                               uint64_t need_hcg, bool need_lo = true) {
        if ((size_t) dev >= tc_.size()) {
            tc_.resize((size_t) dev + 1);
        }
        q4g_tc_bufs &  b       = tc_[(size_t) dev];
        const uint64_t w16_cap = need_w16 > (32ULL << 20) ? (32ULL << 20) : need_w16;
        if (b.cap_w16 < w16_cap) {
            release(dev, b.w16, q4_mem::device);
            release(dev, b.w16_lo, q4_mem::device);
            b.w16     = nullptr;
            b.w16_lo  = nullptr;
            b.cap_w16 = 0;
            b.w16     = static_cast<uint16_t *>(alloc(dev, (size_t) w16_cap * sizeof(uint16_t), q4_mem::device));
            b.w16_lo  = static_cast<uint16_t *>(alloc(dev, (size_t) w16_cap * sizeof(uint16_t), q4_mem::device));
            b.cap_w16 = w16_cap;
        }
        if (b.cap_x16 < need_x16) {
            release(dev, b.x16, q4_mem::device);
            b.x16     = nullptr;
            b.cap_x16 = 0;
            b.x16     = static_cast<uint16_t *>(alloc(dev, (size_t) need_x16 * sizeof(uint16_t), q4_mem::device));
            b.cap_x16 = need_x16;
        }
        if (need_lo && b.cap_x16_lo < need_x16) {
            release(dev, b.x16_lo, q4_mem::device);
            b.x16_lo     = nullptr;
            b.cap_x16_lo = 0;
            b.x16_lo     = static_cast<uint16_t *>(alloc(dev, (size_t) need_x16 * sizeof(uint16_t), q4_mem::device));
            b.cap_x16_lo = need_x16;
        }
        const uint64_t wr_cap = need_wr > 32768ULL ? 32768ULL : need_wr;
        if (b.cap_wr < wr_cap) {
            release(dev, b.inv_wr, q4_mem::device);
            b.inv_wr = nullptr;
            b.cap_wr = 0;
            b.inv_wr = static_cast<float *>(alloc(dev, (size_t) wr_cap * sizeof(float), q4_mem::device));
            b.cap_wr = wr_cap;
        }
        if (b.cap_cs < need_cs) {
            release(dev, b.inv_cs, q4_mem::device);
            b.inv_cs = nullptr;
            b.cap_cs = 0;
            b.inv_cs = static_cast<float *>(alloc(dev, (size_t) need_cs * sizeof(float), q4_mem::device));
            b.cap_cs = need_cs;
        }
        if (b.cap_hcg < need_hcg) {
            release(dev, b.hc_gate, q4_mem::device);
            b.hc_gate = nullptr;
            b.cap_hcg = 0;
            b.hc_gate = static_cast<float *>(alloc(dev, (size_t) need_hcg * sizeof(float), q4_mem::device));
            b.cap_hcg = need_hcg;
        }
        return b;
    }
    float * fitq_buf(int dev, uint64_t min_floats, uint64_t & out_cap) {  // reserve_fitq took it at creation
        if ((size_t) dev >= fitq_.size() || fitq_n_[(size_t) dev] < min_floats) {
            throw q4::error("GPU backend: FITQ scratch buffer was not reserved for " + std::to_string(min_floats) +
                            " floats (reserved " +
                            std::to_string((size_t) dev < fitq_n_.size() ? fitq_n_[(size_t) dev] : 0ull) + ")");
        }
        out_cap = fitq_n_[(size_t) dev];
        return fitq_[(size_t) dev];
    }
    std::vector<q4g_tc_bufs> tc_;
    std::vector<float *>  q8_;
    std::vector<uint64_t> q8_n_;
    std::vector<uint8_t>  fast_dev_;   // 1: fast scratch reserved for this device
    bool                  repeatable_ = false;
    std::vector<float *>  fitq_;
    std::vector<uint64_t> fitq_n_;
};

}  // namespace

uint64_t q4g_kernels2_launch_count() {
    return q4g_kernels2_global_counter().load(std::memory_order_relaxed);
}

uint64_t q4g_dense8_launch_count() {
    return q4g_dense8_global_counter().load(std::memory_order_relaxed);
}

namespace q4 {

std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt) {
    return std::unique_ptr<q4_dev_ops>(new q4g_ops(opt.devices, opt.repeatable));
}

std::vector<q4_dev_info> probe_gpu_devices() {
    return q4g_probe_devices();
}

std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt) {
    return make_dev_backend(m, opt, make_gpu_dev_ops(opt));
}

}  // namespace q4
