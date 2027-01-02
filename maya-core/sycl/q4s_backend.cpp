// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// sycl/q4s_backend.cpp - the SYCL q4_dev_ops (docs/maya-core/GPU_DESIGN.md 3.1, 3.10, 5.6; row G12 of section 8), the
// twin of gpu/q4g_backend.cu: the device context of sycl/q4s_ctx.h plus a launcher per kernel family, and
// make_gpu_dev_ops / make_gpu_backend for a build that links q4_sycl (Q4_WITH_SYCL; maya-core --backend sycl).
// The same families as the CUDA/HIP backend go to the SYCL launchers of the landed packages (G2 decode, G3 GEMV,
// G4 GEMM, G5 norms and elementwise, G6 HC, G7 MoE, G8 attention and QSA, G9 GDN, G10 PLE), the same families throw
// "not built", and G12's fallback kernels run from the same bodies (gpu/q4k_fb.h), so the schedule
// (q4_dev_forward.cpp) runs unchanged on an Intel GPU.
//
// mm: a prompt (T > 8, contiguous columns) of a type G4's GEMM takes goes to q4s_gemm (bit for bit the GEMV's
// column); shorter cuts (T <= 8) go column by column: with set_fast(true) the fast GEMV family (gpu/q4k_gemvf.h)
// where the type has one, else G3's dp4a path for Q4_WQ8TYPES (both quantise the activations once for the cut
// first). Gathered columns (cols) and the grouped ones (tiles) keep the canonical path. A SYCL exception of a launch
// is rethrown as q4::error naming the kernel family (3.9).

#include "../gpu/q4a_selftest.h"
#include "../gpu/q4k_attn.h"
#include "../gpu/q4k_decode.h"
#include "../gpu/q4k_elem.h"
#include "../gpu/q4k_fb.h"
#include "../gpu/q4k_gdn.h"
#include "../gpu/q4k_gemm.h"
#include "../gpu/q4k_gemv.h"
#include "../gpu/q4k_gemvf.h"
#include "../gpu/q4k_hc.h"
#include "../gpu/q4k_head.h"
#include "../gpu/q4k_moe.h"
#include "../gpu/q4k_norm.h"
#include "../gpu/q4k_pfil.h"
#include "../gpu/q4k_ple.h"
#include "../gpu/q4k_qsa.h"
#include "../q4_fitq_scratch.h"
#include "../q4_dev_forward.h"
#include "../q4_dev_hcfast.h"
#include "../q4_dev_mm_multi.h"
#include "q4s_dec_mm.h"
#include "q4s_decode_fast.h"
#include "q4s_ctx.h"
#include "q4s_fitq_xmx.h"
#include "q4s_k2_dec.h"
#include "q4s_k2_xmx.h"
#include "q4s_probe.h"
#include "q4s_xmx.h"
#if !defined(Q4_CASE_SCOPE)
#    include "q4s_ext.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// G9's and G0's SYCL launchers (sycl/q4s_gdn.cpp, sycl/q4s_selftest.cpp; no header declares them)
void        q4s_gdn_conv(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_prep(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_scan(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_scan_fast(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_wy(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_out(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_check(sycl::queue & q);
void        q4s_qsa_select_pf(sycl::queue & q, const q4a_qsa_sel & a0, int max_pools, float * score_buf, int ta_buf);
void        q4s_argmax_rows(sycl::queue & q, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                            int32_t * out_dev);
// FITQ 1.0 launchers (sycl/q4s_fitq.cpp): canonical (--repeatable) + fast A8 dp4a / INT8 XMX
// (q4s_fitq_validate_expert_w is declared in shared host header sycl/q4s_ctx.h)
void        q4s_fitq_mm(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                        const q4_gpu_caps * caps, bool fast);
void        q4s_fitq_mm_bp4(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                            const q4_gpu_caps * caps, int32_t full_n_out, float max_lo_n2, void * ctrl_dev,
                            bool do_argmax);
void        q4s_fitq_mm_fast_swiglu_bf16(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                                         const q4_gpu_caps * caps);
void        q4s_fitq_moe_up(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                            const q4_gpu_caps * caps, bool fast);
namespace {

std::atomic<uint64_t> g_q4s_paired_q8_launches{0};
std::atomic<uint64_t> g_q4s_paired_mxfp4_launches{0};
std::atomic<uint64_t> g_q4s_paired_nvfp4_launches{0};
std::atomic<uint64_t> g_q4s_paired_iq2s_launches{0};
std::atomic<uint64_t> g_q4s_moe_down_grouped_attempts{0};
std::atomic<uint64_t> g_q4s_moe_down_grouped_ok{0};
std::atomic<uint64_t> g_q4s_moe_down_direct_slots{0};
std::atomic<uint64_t> g_q4s_moe_down_combines{0};
std::atomic<uint64_t> g_q4s_tc_scratch_gen_total{0};
std::atomic<uint64_t> g_q4s_tc_graph_pins_active{0};

}  // namespace

void q4s_note_paired_mm_launch(uint32_t wtype) {
    switch (wtype) {
        case q4::T_Q8_0:  g_q4s_paired_q8_launches.fetch_add(1u, std::memory_order_relaxed); break;
        case q4::T_MXFP4: g_q4s_paired_mxfp4_launches.fetch_add(1u, std::memory_order_relaxed); break;
        case q4::T_NVFP4: g_q4s_paired_nvfp4_launches.fetch_add(1u, std::memory_order_relaxed); break;
        case q4::T_IQ2_S: g_q4s_paired_iq2s_launches.fetch_add(1u, std::memory_order_relaxed); break;
        default: break;
    }
}

q4s_debug_counters q4s_get_debug_counters() {
    q4s_debug_counters out{};
    out.paired_q8_launches        = g_q4s_paired_q8_launches.load(std::memory_order_relaxed);
    out.paired_mxfp4_launches     = g_q4s_paired_mxfp4_launches.load(std::memory_order_relaxed);
    out.paired_nvfp4_launches     = g_q4s_paired_nvfp4_launches.load(std::memory_order_relaxed);
    out.paired_iq2s_launches      = g_q4s_paired_iq2s_launches.load(std::memory_order_relaxed);
    out.moe_down_grouped_attempts = g_q4s_moe_down_grouped_attempts.load(std::memory_order_relaxed);
    out.moe_down_grouped_ok       = g_q4s_moe_down_grouped_ok.load(std::memory_order_relaxed);
    out.moe_down_direct_slots     = g_q4s_moe_down_direct_slots.load(std::memory_order_relaxed);
    out.moe_down_combines         = g_q4s_moe_down_combines.load(std::memory_order_relaxed);
    out.tc_scratch_gen_total      = g_q4s_tc_scratch_gen_total.load(std::memory_order_relaxed);
    out.tc_graph_pins_active      = g_q4s_tc_graph_pins_active.load(std::memory_order_relaxed);
    return out;
}

void q4s_fitq_moe_down(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                              const q4_gpu_caps * caps, bool fast);
bool        q4s_fitq_moe_down_split(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                                    const q4_gpu_caps * caps, bool fast, int phase);
bool        q4s_fitq_moe_pf_up(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                               const q4_gpu_caps * caps, bool fast, bool bf16_out = false);
bool        q4s_fitq_moe_pf_down_can_bf16(sycl::queue & q, const q4a_moe & a, const q4_gpu_caps * caps);
void        q4s_fitq_check(sycl::queue & q);
sycl::event q4s_selftest(sycl::queue & q, const q4a_selftest & a);

namespace {

// ================================================================================================================
// the fallback kernels (q4a_fb, q4_dev_forward.h; the bodies in gpu/q4k_fb.h): the grid is sized for seq.T_cap, as
// in gpu/q4g_backend.cu, so a captured step replays it on a device that offers graphs

template <int OP> class q4s_k_fb_elem;
class q4s_k_fb_moe_x4;
class q4s_k_fb_moe_comb4;
class q4s_k_fb_moe_comb_bf16_4;
class q4s_k_moe_up_swiglu_masked;

struct alignas(16) q4s_f4 {
    float v[4];
};

size_t q4s_fb_cdiv(int64_t n, int64_t d) {
    return (size_t) ((n + d - 1) / d);
}

const char * q4s_fb_name(int32_t op) {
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

template <int OP> void q4s_fb_elem(sycl::queue & q, const q4a_fb & a, int64_t X, int64_t Y) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_fb_elem<OP>>(q4s_range(q4s_fb_cdiv(X, q4fb_nt), (size_t) Y, 1, q4fb_nt),
                                          [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4fb_nt) {
                                              q4fb_elementwise<OP>(q4_item(ndi), a);
                                          });
    });
}

void q4s_fb_launch(sycl::queue & q, const q4a_fb & a) {
    if (a.seq.step == nullptr || a.seq.T_cap <= 0) {
        throw q4::error(std::string("SYCL backend: the fallback kernel ") + q4s_fb_name(a.op) +
                        " has no step record");
    }
    const int64_t Tc = a.seq.T_cap;
    if (a.op == q4fb_moe_x && (a.n & 3) == 0 && (((uintptr_t) a.a & 15u) == 0u) && (((uintptr_t) a.y & 15u) == 0u)) {
        const int64_t n4 = a.n >> 2;
        const size_t  gy = (size_t) (Tc * (a.k_il > 1 ? a.k_il : 1));
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_fb_moe_x4>(q4s_range(q4s_fb_cdiv(n4, q4fb_nt), gy, 1, q4fb_nt),
                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4fb_nt) {
                                                const q4_item   it(ndi);
                                                const int       i4 = it.bx() * it.nt() + it.tid();
                                                const int       r  = it.by();
                                                const q4_step & s  = *a.seq.step;
                                                const int       n4 = a.n >> 2;
                                                if (i4 < n4 && r < s.T * a.k_il) {
                                                    const q4s_f4 * src =
                                                        reinterpret_cast<const q4s_f4 *>(a.a + (int64_t) (r / a.k0) * a.n);
                                                    q4s_f4 * dst =
                                                        reinterpret_cast<q4s_f4 *>(a.y + (int64_t) r * a.n);
                                                    dst[i4] = src[i4];
                                                }
                                            });
        });
        return;
    }
    if (a.op == q4fb_moe_comb && (a.n & 3) == 0 && (((uintptr_t) a.a & 15u) == 0u) &&
        (((uintptr_t) a.b & 15u) == 0u) && (((uintptr_t) a.y & 15u) == 0u)) {
        const int64_t n4 = a.n >> 2;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_fb_moe_comb4>(
                q4s_range(q4s_fb_cdiv(n4, q4fb_nt), (size_t) Tc, 1, q4fb_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4fb_nt) {
                    const q4_item   it(ndi);
                    const int       i4 = it.bx() * it.nt() + it.tid();
                    const int       r  = it.by();
                    const q4_step & s  = *a.seq.step;
                    const int       n4 = a.n >> 2;
                    if (i4 < n4 && r < s.T) {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        for (int32_t j = 0; j < a.k_il; ++j) {
                            const float    w = a.wts[(int64_t) r * a.lwt + j];
                            const q4s_f4 * p =
                                reinterpret_cast<const q4s_f4 *>(a.a + (int64_t) (r * a.k0 + j) * a.n);
                            const q4s_f4 u  = p[i4];
                            const float  v0 = u.v[0] * w;
                            const float  v1 = u.v[1] * w;
                            const float  v2 = u.v[2] * w;
                            const float  v3 = u.v[3] * w;
                            a0              = j == 0 ? v0 : a0 + v0;
                            a1              = j == 0 ? v1 : a1 + v1;
                            a2              = j == 0 ? v2 : a2 + v2;
                            a3              = j == 0 ? v3 : a3 + v3;
                        }
                        const q4s_f4 * bp = reinterpret_cast<const q4s_f4 *>(a.b + (int64_t) r * a.n);
                        const q4s_f4   bv = bp[i4];
                        q4s_f4         ov;
                        ov.v[0]                                                  = a0 + bv.v[0];
                        ov.v[1]                                                  = a1 + bv.v[1];
                        ov.v[2]                                                  = a2 + bv.v[2];
                        ov.v[3]                                                  = a3 + bv.v[3];
                        reinterpret_cast<q4s_f4 *>(a.y + (int64_t) r * a.n)[i4] = ov;
                    }
                });
        });
        return;
    }
    if (a.op == q4fb_moe_comb_bf16 && (a.n & 3) == 0 && (((uintptr_t) a.a & 7u) == 0u) &&
        (((uintptr_t) a.b & 15u) == 0u) && (((uintptr_t) a.y & 15u) == 0u)) {
        const int64_t n4 = a.n >> 2;
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_fb_moe_comb_bf16_4>(
                q4s_range(q4s_fb_cdiv(n4, q4fb_nt), (size_t) Tc, 1, q4fb_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4fb_nt) {
                    const q4_item   it(ndi);
                    const int       i4 = it.bx() * it.nt() + it.tid();
                    const int       r  = it.by();
                    const q4_step & s  = *a.seq.step;
                    const int       n4 = a.n >> 2;
                    if (i4 < n4 && r < s.T) {
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        for (int32_t j = 0; j < a.k_il; ++j) {
                            const float         w = a.wts[(int64_t) r * a.lwt + j];
                            const sycl::uint2 * p = reinterpret_cast<const sycl::uint2 *>(
                                reinterpret_cast<const uint16_t *>(a.a) + (int64_t) (r * a.k0 + j) * a.n);
                            const sycl::uint2 u  = p[i4];
                            const float       v0 = q4_bf16_to_f32((uint16_t) (u.x() & 0xFFFFu)) * w;
                            const float       v1 = q4_bf16_to_f32((uint16_t) (u.x() >> 16)) * w;
                            const float       v2 = q4_bf16_to_f32((uint16_t) (u.y() & 0xFFFFu)) * w;
                            const float       v3 = q4_bf16_to_f32((uint16_t) (u.y() >> 16)) * w;
                            a0                   = j == 0 ? v0 : a0 + v0;
                            a1                   = j == 0 ? v1 : a1 + v1;
                            a2                   = j == 0 ? v2 : a2 + v2;
                            a3                   = j == 0 ? v3 : a3 + v3;
                        }
                        const q4s_f4 * bp = reinterpret_cast<const q4s_f4 *>(a.b + (int64_t) r * a.n);
                        const q4s_f4   bv = bp[i4];
                        q4s_f4         ov;
                        ov.v[0]                                                  = a0 + bv.v[0];
                        ov.v[1]                                                  = a1 + bv.v[1];
                        ov.v[2]                                                  = a2 + bv.v[2];
                        ov.v[3]                                                  = a3 + bv.v[3];
                        reinterpret_cast<q4s_f4 *>(a.y + (int64_t) r * a.n)[i4] = ov;
                    }
                });
        });
        return;
    }
    switch (a.op) {
#define Q4FB_ELEM(OP, X, Y)          \
    case OP:                         \
        q4s_fb_elem<OP>(q, a, X, Y);  \
        break;
        Q4FB_ELEM(q4fb_embed, a.n, Tc * a.hc)
        Q4FB_ELEM(q4fb_tap, a.n, Tc)
        Q4FB_ELEM(q4fb_mtp_cat, (int64_t) 2 * a.n, Tc * a.hc)
        Q4FB_ELEM(q4fb_cell_pos, 3, Tc)
        Q4FB_ELEM(q4fb_moe_x, a.n, Tc * (a.k_il > 1 ? a.k_il : 1))
        Q4FB_ELEM(q4fb_moe_comb, a.n, Tc)
        Q4FB_ELEM(q4fb_moe_comb_bf16, a.n, Tc)
#undef Q4FB_ELEM
        default:
            throw q4::error("SYCL backend: unknown fallback op " + std::to_string(a.op));
    }
}

void q4s_fb_check(sycl::queue & q) {
#define Q4FB_CK(OP) q4s_check_kernel<q4s_k_fb_elem<OP>>(q, q4fb_nt, "q4fb_elem<" #OP ">");
    Q4FB_CK(q4fb_embed)
    Q4FB_CK(q4fb_tap)
    Q4FB_CK(q4fb_mtp_cat)
    Q4FB_CK(q4fb_cell_pos)
    Q4FB_CK(q4fb_moe_x)
    Q4FB_CK(q4fb_moe_comb)
    Q4FB_CK(q4fb_moe_comb_bf16)
#undef Q4FB_CK
    q4s_check_kernel<q4s_k_fb_moe_x4>(q, q4fb_nt, "q4s_fb_moe_x4");
    q4s_check_kernel<q4s_k_fb_moe_comb4>(q, q4fb_nt, "q4s_fb_moe_comb4");
    q4s_check_kernel<q4s_k_fb_moe_comb_bf16_4>(q, q4fb_nt, "q4s_fb_moe_comb_bf16_4");
}

// a launch: a SYCL (or other non-q4) exception becomes q4::error naming the family (3.9)
template <class F> void q4s_run(const char * fam, F && f) {
    try {
        f();
    } catch (const q4::error &) {
        throw;
    } catch (const std::exception & e) {
        throw q4::error(std::string("SYCL backend: ") + fam + ": " + e.what());
    }
}

// the per-family profile (Q4_PROF=1): SYCL profiling tag pair around each launch group, folded at sync()
enum : int {
    PF_GEMM, PF_GEMM_GROUP, PF_GEMV, PF_QUANT, PF_MOE_DISP, PF_MOE_UP, PF_MOE_DOWN, PF_ROUTER,
    PF_ATTN_PREP, PF_QSA_POOL, PF_QSA_SEL, PF_ATTN, PF_GDN, PF_NORM, PF_ELEM, PF_HC_MIX, PF_HC_COMB, PF_PLE, PF_FB,
    PF_HEAD, PF_N
};

const char * const pf_names[PF_N] = {"gemm",     "gemm_group", "gemv",    "quant",     "moe_dispatch",
                                     "moe_up",   "moe_down", "router",  "attn_prep", "qsa_pool", "qsa_select",
                                     "attn",     "gdn",      "norm",    "elem",      "hc_mix",   "hc_comb",
                                     "ple",      "fallback", "head"};

struct pf_state {
    bool                     on   = false;
    int                      cap  = 4096;
    int                      used = 0;
    std::vector<sycl::event> ev;
    std::vector<int32_t>     slot;
    uint64_t                 ns[PF_N]    = {};
    int64_t                  calls[PF_N] = {};
};

pf_state & pf() {
    static pf_state st = [] {
        pf_state     p;
        const char * e = std::getenv("Q4_PROF");
        p.on           = e != nullptr && std::atoi(e) != 0;
        if (p.on) {
            p.ev.resize((size_t) (2 * p.cap));
            p.slot.resize((size_t) p.cap, 0);
        }
        return p;
    }();
    return st;
}

class pf_span {
  public:
    pf_span(sycl::queue & q, int fam) : q_(&q) {
#if defined(SYCL_EXT_ONEAPI_PROFILING_TAG)
        pf_state & p = pf();
        if (!p.on || p.used >= p.cap) {
            return;
        }
        i_         = p.used++;
        p.slot[(size_t) i_] = (int32_t) fam;
        p.ev[(size_t) (2 * i_)] = sycl::ext::oneapi::experimental::submit_profiling_tag(*q_);
#else
        (void) fam;
#endif
    }
    ~pf_span() {
#if defined(SYCL_EXT_ONEAPI_PROFILING_TAG)
        if (i_ >= 0) {
            pf().ev[(size_t) (2 * i_ + 1)] = sycl::ext::oneapi::experimental::submit_profiling_tag(*q_);
        }
#endif
    }
    pf_span(const pf_span &)             = delete;
    pf_span & operator=(const pf_span &) = delete;

  private:
    sycl::queue * q_ = nullptr;
    int           i_ = -1;
};

void pf_fold() {
#if defined(SYCL_EXT_ONEAPI_PROFILING_TAG)
    pf_state & p = pf();
    if (!p.on || p.used == 0) {
        return;
    }
    uint64_t tot = 0;
    for (int i = 0; i < p.used; ++i) {
        try {
            const uint64_t t0 = p.ev[(size_t) (2 * i)].get_profiling_info<sycl::info::event_profiling::command_end>();
            const uint64_t t1 = p.ev[(size_t) (2 * i + 1)].get_profiling_info<sycl::info::event_profiling::command_end>();
            if (t1 >= t0) {
                const uint64_t dt = t1 - t0;
                p.ns[p.slot[(size_t) i]] += dt;
                ++p.calls[p.slot[(size_t) i]];
                tot += dt;
            }
        } catch (const sycl::exception &) {
        }
    }
    int order[PF_N];
    for (int i = 0; i < PF_N; ++i) {
        order[i] = i;
    }
    std::sort(order, order + PF_N, [&](int a, int b) { return p.ns[a] > p.ns[b]; });
    std::fprintf(stderr, "prof: %" PRId64 " us of device time in %d groups:\n", (int64_t) (tot / 1000u), p.used);
    for (int k = 0; k < PF_N; ++k) {
        const int i = order[k];
        if (p.calls[i] == 0) {
            continue;
        }
        const int64_t us   = (int64_t) ((p.ns[i] + 500u) / 1000u);
        const int64_t pc   = (int64_t) ((p.ns[i] * 1000u) / (tot > 0u ? tot : 1u));
        const int64_t each = p.calls[i] > 0 ? us / p.calls[i] : 0;
        std::fprintf(stderr, "  %-13s %8" PRId64 " us %3" PRId64 ".%" PRId64 "%% %6" PRId64 " groups %7" PRId64 " us/group\n",
                     pf_names[i], us, pc / 10, pc % 10, p.calls[i], each);
    }
    std::fflush(stderr);
    for (int i = 0; i < PF_N; ++i) {
        p.ns[i]    = 0;
        p.calls[i] = 0;
    }
    p.used = 0;
#endif
}

// ================================================================================================================
// the ops object

class q4s_ops final : public q4s_ops_base {
  public:
    explicit q4s_ops(const std::vector<int> & devices) : q4s_ops_base(devices) {
        const size_t nd = (size_t) n_devices();
        checked_mask_   = std::make_unique<std::atomic<uint32_t>[]>(nd);
        for (size_t d = 0; d < nd; ++d) {
            checked_mask_[d].store(0u, std::memory_order_relaxed);
            caps_.push_back(info((int) d).caps);
        }
        fitq_dev_.resize(nd);
        scratch_dev_.resize(nd);
        fitq_checked_.assign(nd, 0u);
        k2_checked_.assign(nd, 0u);
#if !defined(Q4_CASE_SCOPE)
        ext_struct_checked_.assign(nd, 0u);
        ext_ik2_checked_.assign(nd, 0u);
        ext_nc_checked_.assign(nd, 0u);
        ext_glm53_checked_.assign(nd, 0u);
        ext_ds4_checked_.assign(nd, 0u);
        ext_hy4_checked_.assign(nd, 0u);
#endif
    }
    ~q4s_ops() override {
        // Destroy captured graphs before releasing any pinned scratch buffers they may reference.
        clear_all_graphs();
        graph_tc_pins_.clear();
        capture_tc_pins_.clear();
        tc_active_.clear();
        (void) retry_retained_releases();
        auto retire_or_defer = [&](int d, void * ptr) noexcept {
            if (ptr == nullptr) {
                return;
            }
            const q4_release_outcome rr = try_release_usm(d, ptr, q4_mem::device, nullptr);
            if (!rr.freed) {
                (void) adopt_deferred_release(d, ptr, q4_mem::device, nullptr, nullptr);
            }
        };
        for (auto & blk : tc_blocks_) {
            if (blk && blk->ptr != nullptr) {
                void * p = blk->ptr;
                blk->ptr = nullptr;
                retire_or_defer(blk->dev, p);
            }
        }
        tc_blocks_.clear();
        for (size_t d = 0; d < scratch_dev_.size(); ++d) {
            void * old_q8          = scratch_dev_[d].q8_buf;
            scratch_dev_[d].q8_buf = nullptr;
            scratch_dev_[d].q8_n   = 0u;
            retire_or_defer((int) d, old_q8);
        }
        for (size_t d = 0; d < fitq_dev_.size(); ++d) {
            float * old_fitq          = fitq_dev_[d].buf;
            fitq_dev_[d].buf          = nullptr;
            fitq_dev_[d].cap_floats   = 0u;
            if (old_fitq == nullptr) {
                continue;
            }
            if (fitq_dev_[d].quarantined != 0u) {
                bool drained = true;
                try {
                    q4s_ops_base::sync(q4_launch{(int) d, q4_queue_compute});
                    q4s_ops_base::sync(q4_launch{(int) d, q4_queue_copy});
                } catch (...) {
                    drained = false;
                }
                if (!drained) {
                    // F5.1.2: Mark every still-owned buffer deferred so a later base-context drain retires it.
                    (void) adopt_deferred_release((int) d, old_fitq, q4_mem::device, nullptr, nullptr);
                    continue;
                }
            }
            retire_or_defer((int) d, old_fitq);
        }
        for (const auto & item : unretired_fitq_) {
            bool drained = true;
            try {
                q4s_ops_base::sync(q4_launch{item.first, q4_queue_compute});
                q4s_ops_base::sync(q4_launch{item.first, q4_queue_copy});
            } catch (...) {
                drained = false;
            }
            if (drained) {
                retire_or_defer(item.first, item.second);
            } else {
                (void) adopt_deferred_release(item.first, item.second, q4_mem::device, nullptr, nullptr);
            }
        }
        unretired_fitq_.clear();
        const char * k2s = std::getenv("MAYA_Q4_GPU_KERNELS2_STATS");
        if (k2s != nullptr && std::atoi(k2s) != 0) {
            std::fprintf(stderr,
                         "maya-core: SYCL kernels2=%s launches=%" PRIu64 " fitq_checks=%u k2_checks=%u\n",
                         k2_ever_on_ ? "on" : "off", k2_launches_, fitq_checks_done_, k2_checks_done_);
            std::fflush(stderr);
        }
    }

    void graph_begin(const q4_launch & l) override {
        // P1.4: Do NOT clear outer capture pins here; pins are keyed per capture_id in capture_tc_pins_
        // and acquired immediately on first scratch use during capture.
        q4s_ops_base::graph_begin(l);
    }

    int graph_end(const q4_launch & l) override {
        uint64_t ended_cap_id = 0;
        int      g            = -1;
        try {
            g = graph_end_with_capture(l, ended_cap_id);
        } catch (...) {
            if (ended_cap_id != 0u) {
                std::vector<std::unique_ptr<TcScratchBlock>> to_free;
                {
                    std::lock_guard<std::mutex> lk(tc_mtx_);
                    auto                        it = capture_tc_pins_.find(ended_cap_id);
                    if (it != capture_tc_pins_.end()) {
                        auto pins = std::move(it->second);
                        capture_tc_pins_.erase(it);
                        for (TcScratchBlock * blk : pins) {
                            if (blk->graph_refs > 0) {
                                --blk->graph_refs;
                                g_q4s_tc_graph_pins_active.fetch_sub(1u, std::memory_order_relaxed);
                            }
                        }
                        collect_retired_tc_blocks_locked(to_free);
                    }
                }
                try {
                    release_tc_blocks(to_free);
                } catch (...) {
                }
            }
            throw;
        }
        if (ended_cap_id != 0u) {
            std::lock_guard<std::mutex> lk(tc_mtx_);
            auto                        it = capture_tc_pins_.find(ended_cap_id);
            if (it != capture_tc_pins_.end()) {
                // Transfer already-incremented pins from active capture to finalized graph handle.
                graph_tc_pins_[g] = std::move(it->second);
                capture_tc_pins_.erase(it);
            }
        }
        return g;
    }

    void on_graph_retire_pins(int graph) override {
        std::vector<std::unique_ptr<TcScratchBlock>> to_free;
        {
            std::lock_guard<std::mutex> lk(tc_mtx_);
            auto                        it = graph_tc_pins_.find(graph);
            if (it != graph_tc_pins_.end()) {
                auto pins = std::move(it->second);
                graph_tc_pins_.erase(it);
                for (TcScratchBlock * blk : pins) {
                    if (blk->graph_refs > 0) {
                        --blk->graph_refs;
                        g_q4s_tc_graph_pins_active.fetch_sub(1u, std::memory_order_relaxed);
                    }
                }
                collect_retired_tc_blocks_locked(to_free);
            }
        }
        release_tc_blocks(to_free);
    }

    void     set_bp4_head(int dev, const uint8_t * dptr, int32_t n_out, float max_lo_n2, void * ctrl) override {
        if (dev < 0) {
            return;
        }
        const size_t idx = (size_t) dev;
        if (idx >= bp4_head_dptr_.size()) {
            bp4_head_dptr_.resize(idx + 1, nullptr);
            bp4_head_n_out_.resize(idx + 1, 0);
            bp4_head_max_lo_n2_.resize(idx + 1, 0.0f);
            bp4_ctrl_.resize(idx + 1, nullptr);
        }
        bp4_head_dptr_[idx]      = dptr;
        bp4_head_n_out_[idx]     = n_out;
        bp4_head_max_lo_n2_[idx] = max_lo_n2;
        bp4_ctrl_[idx]           = ctrl;
    }
    uint64_t kernels2_launches() const override { return k2_launches_; }
    void sync(const q4_launch & l) override {
        q4s_ops_base::sync(l);
        pf_fold();
    }

    uint64_t fitq_scratch_generation(int dev) const override {
        if (dev < 0 || (size_t) dev >= fitq_dev_.size()) {
            return 0u;
        }
        return fitq_dev_[(size_t) dev].gen;
    }

    uint64_t graph_scratch_generation(int dev) const override {
        if (dev < 0 || (size_t) dev >= scratch_dev_.size()) {
            return 0u;
        }
        return scratch_dev_[(size_t) dev].graph_gen;
    }

    void graph_launch(const q4_launch & l, int graph) override {
        if (l.dev >= 0 && (size_t) l.dev < fitq_dev_.size() && fitq_dev_[(size_t) l.dev].quarantined != 0u) {
            throw q4::error("SYCL backend: graph_launch rejected because FITQ scratch is quarantined on device " +
                            std::to_string(l.dev));
        }
        q4s_ops_base::graph_launch(l, graph);
    }

    void reserve_fast(int dev, uint64_t floats) override {
        if (dev < 0 || dev >= n_devices()) {
            throw q4::error("SYCL backend: reserve_fast invalid device " + std::to_string(dev));
        }
        if (floats > (uint64_t) std::numeric_limits<size_t>::max() / sizeof(float)) {
            throw q4::error("SYCL backend: reserve_fast size overflow");
        }
        if ((size_t) dev >= scratch_dev_.size()) {
            scratch_dev_.resize((size_t) dev + 1);
        }
        ScratchDevState & sd = scratch_dev_[(size_t) dev];
        if (sd.q8_n < floats) {
            float * new_buf = static_cast<float *>(alloc(dev, (size_t) floats * sizeof(float), q4_mem::device));
            float * old_buf = sd.q8_buf;
            sd.q8_buf       = new_buf;
            sd.q8_n         = floats;
            sd.graph_gen   += 1u;
            if (old_buf != nullptr) {
                std::string              rel_err;
                const q4_release_outcome rr = try_release_usm(dev, old_buf, q4_mem::device, &rel_err);
                if (!rr.freed) {
                    (void) adopt_deferred_release(dev, old_buf, q4_mem::device, nullptr, nullptr);
                }
                if (!rr.freed || rr.had_error) {
                    throw q4::error(!rel_err.empty() ? ("SYCL backend: reserve_fast old buffer release failed: " + rel_err)
                                                     : "SYCL backend: reserve_fast old buffer release failed");
                }
            }
        }
    }

    void reserve_fitq(int dev, uint64_t floats) override {
        if (dev < 0 || dev >= n_devices()) {
            throw q4::error("SYCL backend: reserve_fitq invalid device " + std::to_string(dev));
        }
        if (floats > (uint64_t) std::numeric_limits<size_t>::max() / sizeof(float)) {
            throw q4::error("SYCL backend: reserve_fitq size overflow");
        }
        ensure_fitq_checked(dev);
        // F5.1.4: Single per-device struct vectors keep strong exception safety on resize.
        if ((size_t) dev >= fitq_dev_.size()) {
            fitq_dev_.resize((size_t) dev + 1);
        }
        if ((size_t) dev >= scratch_dev_.size()) {
            scratch_dev_.resize((size_t) dev + 1);
        }
        FitqDevState & fd = fitq_dev_[(size_t) dev];
        if (fd.quarantined != 0u) {
            throw q4::error("SYCL backend: FITQ scratch quarantined after prior failed recovery on device " +
                            std::to_string(dev));
        }
        if (fd.cap_floats < floats) {
            // F5.1.2: Pre-allocate retention slots BEFORE submitting work so error paths cannot lose deferred ownership on OOM.
            unretired_fitq_.reserve(unretired_fitq_.size() + 2u);
            float * new_buf = static_cast<float *>(alloc(dev, (size_t) floats * sizeof(float), q4_mem::device));
            try {
                const uint64_t sk_f = std::min<uint64_t>(q4_fitq_splitk_floats(&gpu_caps(dev)), floats);
                if (sk_f > 0) {
                    queue(q4_launch{dev, q4_queue_compute}).memset(new_buf, 0, (size_t) sk_f * sizeof(float));
                }
                // Drain compute and copy queues with wait_and_throw + async error check BEFORE publishing replacement.
                q4s_ops_base::sync(q4_launch{dev, q4_queue_compute});
                q4s_ops_base::sync(q4_launch{dev, q4_queue_copy});
            } catch (...) {
                fd.quarantined                     = 1u;
                fd.gen                            += 1u;
                scratch_dev_[(size_t) dev].graph_gen += 1u;
                bool drained = true;
                try {
                    q4s_ops_base::sync(q4_launch{dev, q4_queue_compute});
                    q4s_ops_base::sync(q4_launch{dev, q4_queue_copy});
                } catch (...) {
                    drained = false;
                }
                if (drained) {
                    // F5.1.2: try_release_usm is strictly noexcept and allocates no diagnostic string when err_out
                    // is null, so rr.freed is always observed accurately and a freed pointer is never retained.
                    const q4_release_outcome rr = try_release_usm(dev, new_buf, q4_mem::device, nullptr);
                    if (!rr.freed) {
                        unretired_fitq_.emplace_back(dev, new_buf);
                        (void) adopt_deferred_release(dev, new_buf, q4_mem::device, nullptr, nullptr);
                    }
                } else {
                    unretired_fitq_.emplace_back(dev, new_buf);
                    (void) adopt_deferred_release(dev, new_buf, q4_mem::device, nullptr, nullptr);
                }
                throw;
            }
            float * old_buf                      = fd.buf;
            fd.buf                               = new_buf;
            fd.cap_floats                        = floats;
            fd.gen                              += 1u;
            scratch_dev_[(size_t) dev].graph_gen += 1u;
            if (old_buf != nullptr) {
                std::string              rel_err;
                const q4_release_outcome rr = try_release_usm(dev, old_buf, q4_mem::device, &rel_err);
                if (!rr.freed) {
                    unretired_fitq_.emplace_back(dev, old_buf);
                    (void) adopt_deferred_release(dev, old_buf, q4_mem::device, nullptr, nullptr);
                }
                if (!rr.freed || rr.had_error) {
                    fd.quarantined                       = 1u;
                    fd.gen                              += 1u;
                    scratch_dev_[(size_t) dev].graph_gen += 1u;
                    throw q4::error(!rel_err.empty() ? ("SYCL backend: reserve_fitq old buffer release failed: " + rel_err)
                                                     : "SYCL backend: reserve_fitq old buffer release failed");
                }
            }
        }
    }

    void prepare(const q4_launch &l) {
        if (l.mode.kernels2 && !k2_ever_on_) {
            ensure_k2_checked();
            k2_ever_on_ = true;
        }
    }
    void fb(const q4_launch & l, const q4a_fb & a) override {
        prepare(l);
        ensure_fb_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_FB); q4s_run("fallback", [&] { q4s_fb_launch(q, a); });
    }

    void mm(const q4_launch & l, const q4a_mm & a) override {
        prepare(l);
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        if (a.tiles != nullptr && (a.n_tiles <= 0 || a.cols == nullptr || a.max_experts <= 0)) {
            throw q4::error("SYCL backend: grouped mm requires positive n_tiles, max_experts, and non-null cols");
        }
        sycl::queue & q = queue(l);
        if (a.w.type == q4::T_FITQ) {
            ensure_fitq_checked(l.dev);
            pf_span sp(q, a.tiles != nullptr ? PF_GEMM_GROUP : (a.T > 8 ? PF_GEMM : PF_GEMV));
            q4s_run("fitq_mm", [&] {
                const bool          use_fast =
                    fitq_fast_ && (l.mode.fast || (a.T > 8 && l.mode.prompt_fast) || ((l.mode.fast_cls & q4fast_gdn) != 0 && l.mode.any_fast));
                const q4_gpu_caps & gc       = gpu_caps(l.dev);
                const bool          use_bp4  = a.tiles == nullptr && a.w.experts == nullptr &&
                                      a.epi != q4_epi_hc_combine && l.dev >= 0 &&
                                      (size_t) l.dev < bp4_head_dptr_.size() &&
                                      bp4_head_dptr_[(size_t) l.dev] != nullptr &&
                                      a.w.data == bp4_head_dptr_[(size_t) l.dev];
                const uint64_t      min_f    = q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out,
                                                                     a.tiles != nullptr, use_fast || use_bp4, &gc);
                uint64_t            cap_f    = 0;
                float *             buf      = fitq_buf(l.dev, min_f, cap_f);
                if (use_bp4) {
                    q4s_fitq_mm_bp4(q, a, buf, cap_f, &gc, bp4_head_n_out_[(size_t) l.dev],
                                    bp4_head_max_lo_n2_[(size_t) l.dev], bp4_ctrl_[(size_t) l.dev],
                                    use_fast && l.mode.head_argmax);
                    return;
                }
                q4s_fitq_mm(q, a, buf, cap_f, &gc, use_fast);
            });
            return;
        }
        // a prompt (T > 8) of a type G4's GEMM takes: the canonical GEMM (bit for bit the GEMV's column). The F16
        // and matrix-unit bodies are the A/B (MAYA_Q4_GPU_GEMM=f16|mma) and are chosen only when forced
        const int gemm_k = gemm_env();
        if (gemm_k != 4 && a.T > 8 && !l.mode.verify_window && a.cols == nullptr && a.tiles == nullptr &&
            q4s_gemm_supported(a.w.type)) {
            ensure_gemm_checked(l.dev);
            pf_span    sp(q, PF_GEMM);
            const bool xmx = q4s_xmx_ready(q);
            q4s_run("mm", [&] {
                if (a.w.type == q4::T_I8G128) {
                    if (l.mode.prompt_fast && gemm_k != 1 && gemm_k != 2 && xmx && (gemm_k == 3 || a.T >= gemm_mma_min_)) {
                        const size_t l2   = gpu_caps(l.dev).l2_bytes;
                        const size_t need = q4s_xmx_gemm_tc_bytes(a, false, l2);
                        void *       buf  = tc_scratch(l.dev, need);
                        const size_t cap  = buf != nullptr ? tc_bytes_of(l.dev) : 0u;
                        if (buf != nullptr && cap >= need) {
                            q4s_xmx_gemm_tc(q, a, buf, cap, false, false, l2);
                            return;
                        }
                    }
                    ensure_k2_checked(l.dev);
                    q4s_k2_dec_i8g128(q, a, &gpu_caps(l.dev));
                    return;
                }
                if (!l.mode.prompt_fast || gemm_k == 1) {
                    q4s_gemm(q, a);
                } else if (gemm_k == 2) {
                    q4s_gemm_f16(q, a);
                } else if (xmx && (gemm_k == 3 || a.T >= gemm_mma_min_)) {
                    const bool bf16_1pass = l.mode.kernels2 && a.w.type == q4::T_BF16 &&
                                            l.mode.fast_cls != q4fast_router && l.mode.fast_cls != q4fast_head && l.mode.fast_cls != 0;
                    if (bf16_1pass) {
                        ++k2_launches_;
                    }
                    const bool   fp22 = (l.mode.fast_cls == q4fast_router || l.mode.fast_cls == q4fast_head ||
                                       l.mode.fast_cls == 0 || a.w.type == q4::T_F32 ||
                                       (!bf16_1pass && a.w.type == q4::T_BF16));
                    const size_t l2   = gpu_caps(l.dev).l2_bytes;
                    const size_t need = q4s_xmx_gemm_tc_bytes(a, fp22, l2);
                    void *       buf  = tc_scratch(l.dev, need);
                    q4s_xmx_gemm_tc(q, a, buf, buf != nullptr ? tc_bytes_of(l.dev) : 0u, fp22, false, l2);
                } else {
                    q4s_gemm(q, a);
                }
            });
            return;
        }
        // a grouped launch (tiles): the prefill MoE's expert blocks (4.7); on Xe2 (XMX) use q4s_xmx_pf_tc by default
        // when l.mode.prompt_fast is on (repeatable keeps canonical q4s_gemm). Never cache converted X across
        // independent mm() calls because callers may mutate X in place between launches.
        if (a.tiles != nullptr && a.cols != nullptr && q4s_gemm_supported(a.w.type)) {
            ensure_gemm_checked(l.dev);
            pf_span    sp(q, PF_GEMM_GROUP);
            const bool xmx = q4s_xmx_ready(q);
            q4s_run("mm", [&] {
                if (l.mode.prompt_fast && !l.mode.verify_window && gemm_k != 1 && xmx && a.T >= q4s_xmx_moe_min_t(q)) {
                    const size_t l2   = gpu_caps(l.dev).l2_bytes;
                    const bool   rec  = is_recording(l);
                    const size_t need = q4s_xmx_pf_tc_bytes(a, pf_n_exp_hint_, l2, &q);
                    void *       buf  = tc_scratch(l.dev, need);
                    if (buf == nullptr) {
                        buf = tc_scratch(l.dev, q4s_xmx_pf_tc_min_bytes(a, pf_n_exp_hint_));
                    }
                    q4s_xmx_pf_tc(q, a, buf, buf != nullptr ? tc_bytes_of(l.dev) : 0u, false, pf_n_exp_hint_, l2,
                                  1, false, nullptr, rec);
                } else if (l.mode.prompt_fast && !l.mode.verify_window && gemm_k != 1 && (gemm_k == 2 || gemm_k == 3) &&
                           a.T >= 2048) {
                    ensure_pf_checked(l.dev);
                    q4s_pf_gemm(q, a);
                } else {
                    q4s_gemm(q, a);
                }
            });
            return;
        }
        pf_span sp_v(q, PF_GEMV);
        if (q4s_k2_dec_i8g128_supported(a)) {
            ensure_k2_checked(l.dev);
            if (l.mode.kernels2) {
                ++k2_launches_;
            }
            q4s_run("k2_dec_i8g128", [&] { q4s_k2_dec_i8g128(q, a, &gpu_caps(l.dev)); });
            return;
        }
        if (l.mode.kernels2 && l.mode.any_fast && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) && l.mode.fast_cls != q4fast_head &&
            q4s_k2_dec_bf16_supported(a)) {
            ++k2_launches_;
            q4s_run("k2_dec_bf16", [&] { q4s_k2_dec_bf16(q, a, &gpu_caps(l.dev)); });
            return;
        }
        const bool dec_head_ok =
            l.mode.fast_cls != q4fast_head || a.w.type == q4::T_Q4_K || a.w.type == q4::T_Q5_K ||
            a.w.type == q4::T_Q6_K || a.w.type == q4::T_Q8_0 || a.w.type == q4::T_BF16 ||
            a.w.type == q4::T_MXFP4 || a.w.type == q4::T_NVFP4 || a.w.type == q4::T_Q4_0 ||
            a.w.type == q4::T_IQ2_XXS || a.w.type == q4::T_IQ2_S || a.w.type == q4::T_IQ3_XXS;
        const int32_t dec_t_slice =
            (l.mode.verify_window && a.T > 8 && a.T <= 16 && a.cols == nullptr && a.tiles == nullptr) ? 8 : a.T;
        const size_t dec_lds_need =
            a.w.type == q4::T_F32     ? (size_t) (16 * q4_gemv_tc(dec_t_slice)) * sizeof(float) :
            a.w.type == q4::T_IQ2_XXS ? (256u * sizeof(uint64_t) + 128u * sizeof(uint32_t)) :
            a.w.type == q4::T_IQ2_S   ? (1024u * sizeof(uint64_t)) :
            a.w.type == q4::T_IQ3_XXS ? (256u * sizeof(uint32_t) + 128u * sizeof(uint32_t)) : 0u;
        const bool dec_slm_ok = (dec_lds_need == 0u) || q4s_slm_fits(q, dec_lds_need);
        q4a_mm     dec_probe  = a;
        dec_probe.T           = dec_t_slice;
        if (l.mode.any_fast && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) && dec_head_ok && dec_slm_ok &&
            q4s_dec_mm_supported(dec_probe)) {
            ensure_dec_mm_checked(l.dev);
            q4s_run("dec_mm", [&] {
                const int n_cu = gpu_caps(l.dev).scale_n_cu();
                if (a.T <= 8) {
                    q4s_dec_mm(q, a, n_cu);
                } else {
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
                        q4s_dec_mm(q, k, n_cu);
                    }
                }
            });
            return;
        }
        // T <= 8 column by column: the fast GEMV family (gpu/q4k_gemvf.h) for a class the mask lets through and a
        // type it has; else G3's dp4a path for a mask class of Q4_WQ8TYPES; else the canonical GEMV (bit for bit)
        const int  P        = fast_prec(l);
        const bool gfast_ok = l.mode.fast && a.cols == nullptr && a.w.n_in % 32 == 0 && q4s_gemv_fast_supported(a.w.type);
        const bool gfast    = gfast_ok && q4s_slm_fits(q, (size_t) q4f_plan_of(a, q4_gemv_tc(std::min<int>(a.T, 8)), 1, 1).lds);
        const bool fast     = !gfast && l.mode.fast && a.cols == nullptr && a.w.n_in % 32 == 0 && q4s_gemv_q8_supported(a.w.type);
        if (gfast) {
            ensure_gemv_fast_checked(l.dev);
        } else {
            ensure_gemv_checked(l.dev);
        }
        q4a_mm     c     = a;
        q4s_run("mm", [&] {
            if (gfast && q4f_quantised(a.w.type)) {  // the activation codes once for every column (q4k_quantf)
                const int64_t ldq = q4_xq_row_floats(a.w.n_in, P);
                float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
                q4a_mm        qa  = a;
                qa.y              = qx;
                qa.ldy            = (int32_t) ldq;
                q4s_quant_fast(q, qa, P);
                c.x   = qx;
                c.ldx = (int32_t) ldq;
            } else if (fast) {
                const int64_t ldq = q4_q8_row_floats(a.w.n_in);
                float *       q8  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
                q4a_mm        qa  = a;
                qa.y              = q8;
                qa.ldy            = (int32_t) ldq;
                q4s_quant_q8(q, qa);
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
                    q4s_gemv_fast(q, k, P);
                } else if (fast) {
                    q4s_gemv_q8(q, k);
                } else {
                    q4s_gemv(q, k);
                }
            }
        });
    }
    void mm_multi(const q4_launch & l, const q4a_mm * a, int n) override {
        prepare(l);
        const int gemm_k = gemm_env();
        if (a != nullptr && n >= 2 && l.mode.prompt_fast && !l.mode.verify_window && gemm_k != 1 && gemm_k != 2 &&
            gemm_k != 4 && a[0].T >= gemm_mma_min_) {
            sycl::queue & q = queue(l);
            if (q4s_xmx_ready(q)) {
                bool   ok       = true;
                size_t max_need = 0;
                auto   want_fp22 = [&](const q4a_mm & m) {
                    if (m.w.type == q4::T_I8G128) {
                        return false;
                    }
                    const bool bf16_1p = l.mode.kernels2 && m.w.type == q4::T_BF16 &&
                                         l.mode.fast_cls != q4fast_router && l.mode.fast_cls != q4fast_head && l.mode.fast_cls != 0;
                    return l.mode.fast_cls == q4fast_router || l.mode.fast_cls == q4fast_head || l.mode.fast_cls == 0 ||
                           m.w.type == q4::T_F32 || (!bf16_1p && m.w.type == q4::T_BF16);
                };
                const bool   fp22_0 = want_fp22(a[0]);
                const size_t l2     = gpu_caps(l.dev).l2_bytes;
                for (int i = 0; i < n; ++i) {
                    if (a[i].cols != nullptr || a[i].tiles != nullptr || a[i].T != a[0].T || a[i].x != a[0].x ||
                        a[i].ldx != a[0].ldx || a[i].w.n_in != a[0].w.n_in || !q4s_gemm_supported(a[i].w.type) ||
                        want_fp22(a[i]) != fp22_0) {
                        ok = false;
                        break;
                    }
                    const size_t nd = q4s_xmx_gemm_tc_bytes(a[i], fp22_0, l2);
                    if (nd > max_need) {
                        max_need = nd;
                    }
                }
                if (ok && max_need > 0) {
                    ensure_gemm_checked(l.dev);
                    pf_span sp(q, PF_GEMM);
                    q4s_run("mm_multi", [&] {
                        void *       buf = tc_scratch(l.dev, max_need);
                        const size_t cap = buf != nullptr ? tc_bytes_of(l.dev) : 0u;
                        if (buf != nullptr && cap >= max_need) {
                            bool did_x = false;
                            for (int i = 0; i < n; ++i) {
                                if (a[i].w.n_out <= 0) {
                                    continue;
                                }
                                q4s_xmx_gemm_tc(q, a[i], buf, cap, fp22_0, did_x, l2);
                                if (!fp22_0 && l.mode.kernels2 && a[i].w.type == q4::T_BF16) {
                                    ++k2_launches_;
                                }
                                did_x = true;
                            }
                            return;
                        }
                        for (int i = 0; i < n; ++i) {
                            if (a[i].w.type == q4::T_I8G128) {
                                ensure_k2_checked(l.dev);
                                q4s_k2_dec_i8g128(q, a[i], &gpu_caps(l.dev));
                            } else {
                                q4s_xmx_gemm(q, a[i]);
                            }
                        }
                    });
                    return;
                }
            }
        }
        if (q4s_k2_dec_i8g128_multi_supported(a, n)) {
            ensure_k2_checked(l.dev);
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            if (l.mode.kernels2) {
                ++k2_launches_;
            }
            q4s_run("k2_dec_i8g128_multi", [&] { q4s_k2_dec_i8g128_multi(q, a, n, &gpu_caps(l.dev)); });
            return;
        }
        if (l.mode.kernels2 && l.mode.any_fast && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) && l.mode.fast_cls != q4fast_head &&
            q4s_k2_dec_bf16_multi_supported(a, n)) {
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            ++k2_launches_;
            q4s_run("k2_dec_bf16_multi", [&] { q4s_k2_dec_bf16_multi(q, a, n, &gpu_caps(l.dev)); });
            return;
        }
        if (l.mode.any_fast && (l.mode.fast || l.mode.fast_cls == q4fast_gdn) && l.mode.fast_cls != q4fast_head &&
            q4s_dec_mm_multi_supported(a, n)) {
            sycl::queue & q = queue(l);
            const size_t m_lds_need =
                a[0].w.type == q4::T_F32     ? (size_t) (16 * q4_gemv_tc(a[0].T)) * sizeof(float) :
                a[0].w.type == q4::T_IQ2_XXS ? (256u * sizeof(uint64_t) + 128u * sizeof(uint32_t)) :
                a[0].w.type == q4::T_IQ2_S   ? (1024u * sizeof(uint64_t)) :
                a[0].w.type == q4::T_IQ3_XXS ? (256u * sizeof(uint32_t) + 128u * sizeof(uint32_t)) : 0u;
            const bool slm_ok = (m_lds_need == 0u) || q4s_slm_fits(q, m_lds_need);
            if (slm_ok) {
                ensure_dec_mm_checked(l.dev);
                pf_span sp_v(q, PF_GEMV);
                q4s_run("dec_mm_multi", [&] { q4s_dec_mm_multi(q, a, n, gpu_caps(l.dev).scale_n_cu()); });
                return;
            }
        }
        for (int i = 0; i < n && a != nullptr; ++i) {
            mm(l, a[i]);
        }
    }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override {
        ensure_gemv_checked(l.dev);
        q4s_run("quant_q8", [&] { q4s_quant_q8(queue(l), a); });
    }
    void norm(const q4_launch & l, const q4a_norm & a) override {
        prepare(l);
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_NORM);
        q4s_run("norm", [&] {
            if ((l.mode.any_fast || (l.mode.kernels2 && l.mode.prompt_fast)) && q4s_norm_fast_supported(a)) {
                ensure_decode_fast_checked(l.dev);
                if (!l.mode.any_fast && l.mode.kernels2) {
                    ++k2_launches_;
                }
                q4s_norm_fast(q, a);
            } else {
                ensure_norm_checked(l.dev);
                q4s_norm(q, a);
            }
        });
    }
    void rope(const q4_launch & l, const q4a_rope & a) override {
        ensure_norm_checked(l.dev);
        q4s_run("rope", [&] { q4s_rope(queue(l), a); });
    }
    void elem(const q4_launch & l, const q4a_elem & a) override {
        ensure_elem_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_ELEM); q4s_run("elem", [&] { q4s_elem(q, a); });
    }
    void steer(const q4_launch & l, const q4a_steer & a) override {
        ensure_elem_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_ELEM); q4s_run("steer", [&] { q4s_steer(q, a); });
    }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override {
        prepare(l);
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_HC_MIX);
        q4s_run("hc_up_mix", [&] {
            if (a.mix.w_up.type == q4::T_FITQ) {
                if (a.mix.T <= 0 || a.mix.n_embd <= 0 || a.mix.hc <= 0) {
                    return;
                }
                const int32_t       D        = a.mix.hc * a.mix.n_embd;
                const bool          use_fast = fitq_fast_ && (l.mode.fast || l.mode.prompt_fast || l.mode.any_fast);
                const q4_gpu_caps & gc       = gpu_caps(l.dev);
                const uint64_t      mm_min   = q4_fitq_mm_min_floats(1, a.mix.w_up.n_in, D, a.mix.w_up.fitq_rot_out,
                                                                     false, use_fast, &gc);
                uint64_t            cap_f    = 0;
                float *             buf      = fitq_buf(l.dev, mm_min + (uint64_t) D, cap_f);
                const uint64_t      avail_g  = cap_f > mm_min ? (cap_f - mm_min) : 0ull;
                const uint64_t      sk_f     = q4_fitq_splitk_floats(&gc);
                const uint64_t      half_w   = cap_f > sk_f ? ((cap_f - sk_f) / 2ull) : 0ull;
                const uint64_t      gate_cap = std::min(avail_g, std::max<uint64_t>((uint64_t) D, half_w));
                int32_t             t_strip  = (int32_t) std::max<uint64_t>(
                    1ull, std::min<uint64_t>((uint64_t) a.mix.T, gate_cap / (uint64_t) D));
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
                    q4s_fitq_mm(q, gm, buf, mm_cap, &gc, use_fast);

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
                    ensure_hc_checked(l.dev);
                    q4s_hc_mix_gate(q, mg);
                }
                return;
            }
            // a prompt (4.6): the gate rows as the 1-pass F16 XMX GEMM (as CUDA / HIP's tc mixer), then the gated
            // stream mean; the canonical kernel below stays for the short cuts and when the scratch cannot be had
            if (l.mode.prompt_fast && !l.mode.verify_window && a.mix.T >= 9 && gemm_env() != 1 && q4s_xmx_ready(q)) {
                const size_t l2   = gpu_caps(l.dev).l2_bytes;
                const size_t need = q4s_xmx_hc_mix_tc_bytes(a.mix, l2);
                void *       buf  = tc_scratch(l.dev, need);
                if (buf != nullptr && tc_bytes_of(l.dev) >= need) {
                    ensure_gemm_checked(l.dev);
                    q4s_xmx_hc_mix_tc(q, a.mix, buf, need, l2);
                    return;
                }
            }
            if (q4s_k2_hc_up_mix_i8g128_supported(a.mix)) {
                ensure_k2_checked(l.dev);
                if (l.mode.kernels2) {
                    ++k2_launches_;
                }
                q4s_k2_hc_up_mix_i8g128(q, a.mix);
                return;
            }
            if (l.mode.kernels2 && l.mode.any_fast && q4s_k2_hc_up_mix_bf16_supported(a.mix)) {
                ++k2_launches_;
                q4s_k2_hc_up_mix_bf16(q, a.mix);
                return;
            }
            if (l.mode.any_fast && q4s_hc_up_mix_q4k_supported(a.mix)) {
                ensure_decode_fast_checked(l.dev);
                q4s_hc_up_mix_q4k(q, a.mix);
                return;
            }
            ensure_hc_checked(l.dev);
            q4s_hc_up_mix(q, a.mix);
        });
    }
    void hc_combine(const q4_launch & l, const q4a_hc & a) override {
        ensure_hc_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_HC_COMB); q4s_run("hc_combine", [&] { q4s_hc_combine(q, a.combine); });
    }
    void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) override {
        if ((l.mode.any_fast || (l.mode.kernels2 && l.mode.prompt_fast)) && q4s_hc_combine_norm_supported(c, n)) {
            ensure_decode_fast_checked(l.dev);
            sycl::queue & q = queue(l);
            pf_span       sp(q, PF_HC_COMB);
            if (l.mode.kernels2) {
                ++k2_launches_;
            }
            q4s_run("hc_combine_norm", [&] { q4s_hc_combine_norm(q, c, n, l.mode.kernels2); });
            return;
        }
        q4a_hc h{};
        h.combine = c;
        hc_combine(l, h);
        norm(l, n);
    }
    bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, float * y) override {
        if (l.mode.kernels2 && l.mode.fast && q4s_k2_shexp_gu_swiglu_bf16_supported(gate, up, y)) {
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            ++k2_launches_;
            q4s_run("k2_shexp_gu_swiglu_bf16", [&] { q4s_k2_shexp_gu_swiglu_bf16(q, gate, up, y, &gpu_caps(l.dev)); });
            return true;
        }
        if (l.mode.fast && q4s_shexp_gu_swiglu_supported(gate, up, y)) {
            ensure_dec_mm_checked(l.dev);
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            q4s_run("shexp_gu_swiglu", [&] { q4s_shexp_gu_swiglu(q, gate, up, y, gpu_caps(l.dev).scale_n_cu()); });
            return true;
        }
        return false;
    }
    bool shexp_down_swiglu(const q4_launch & l, const q4a_mm & down, const float * shgu, int32_t ld_shgu) override {
        if ((down.w.type == q4::T_I8G128 || (l.mode.kernels2 && l.mode.fast && down.w.type == q4::T_BF16)) &&
            q4s_k2_shexp_down_swiglu_supported(down, shgu, ld_shgu)) {
            ensure_k2_checked(l.dev);
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            if (l.mode.kernels2) {
                ++k2_launches_;
            }
            q4s_run("k2_shexp_down_swiglu",
                    [&] { q4s_k2_shexp_down_swiglu(q, down, shgu, ld_shgu, &gpu_caps(l.dev)); });
            return true;
        }
        return false;
    }
    bool gdn_step_t1(const q4_launch & l, const q4a_gdn & g) override {
        if (l.mode.any_fast && q4s_gdn_fast_supported(g)) {
            ensure_decode_fast_checked(l.dev);
            sycl::queue & q = queue(l);
            pf_span       sp(q, PF_GDN);
            if (l.mode.kernels2) {
                ++k2_launches_;
                q4s_run("gdn_step_t1_v2", [&] { q4s_gdn_step_t1_v2(q, g, gpu_caps(l.dev).n_cu); });
            } else {
                q4s_run("gdn_step_t1", [&] { q4s_gdn_step_t1(q, g); });
            }
            return true;
        }
        return false;
    }
    bool gdn_conv_prep(const q4_launch & l, const q4a_gdn & g) override {
        if (l.mode.kernels2 && l.mode.prompt_fast && q4s_gdn_conv_prep_pf_supported(g)) {
            ensure_decode_fast_checked(l.dev);
            sycl::queue & q = queue(l);
            pf_span       sp(q, PF_GDN);
            ++k2_launches_;
            q4s_run("gdn_conv_prep_pf", [&] { q4s_gdn_conv_prep_pf(q, g); });
            return true;
        }
        return false;
    }
    void router(const q4_launch & l, const q4a_router & a) override {
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_ROUTER);
        q4s_run("router", [&] {
#if !defined(Q4_CASE_SCOPE)
            if (q4s_router_512_supported(a)) {
                ensure_ext_struct_checked(l.dev);
                q4s_router_512(q, a);
                return;
            }
#endif
            if (l.mode.kernels2 && l.mode.any_fast && q4s_k2_router_supported(a)) {
                ++k2_launches_;
                q4s_k2_router(q, a);
            } else if (l.mode.any_fast && q4s_router_fast_supported(a)) {
                ensure_decode_fast_checked(l.dev);
                q4s_router_fast(q, a);
            } else {
                ensure_moe_checked(l.dev);
                q4s_router(q, a);
            }
        });
    }
    // the prefill dispatch (4.7): the router's counts, the experts' prefix sums and tiles, the slot lists
    void moe_count(const q4_launch & l, const q4a_moe & a) override {
        ensure_moe_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_MOE_DISP); q4s_run("moe_count", [&] { q4s_moe_count(q, a); });
    }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override {
        ensure_moe_checked(l.dev);
        pf_n_exp_hint_ = a.n_expert;
        sycl::queue & q = queue(l); pf_span sp(q, PF_MOE_DISP); q4s_run("moe_scan", [&] { q4s_moe_scan(q, a); });
    }
    void moe_fill(const q4_launch & l, const q4a_moe & a) override {
        ensure_moe_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_MOE_DISP); q4s_run("moe_fill", [&] { q4s_moe_fill(q, a); });
    }
    bool moe_pf_up_bf16(const q4_launch & l, const q4a_moe & e) override {
        if (q4_moe_bf16_mode() < 1 || !q4a_moe_merged(e) || e.gate_up.type != q4::T_FITQ ||
            e.down.type != q4::T_FITQ) {
            return false;
        }
        ensure_fitq_checked(l.dev);
        const bool use_fast = fitq_fast_ && (l.mode.fast || l.mode.prompt_fast);
        if (!use_fast || e.gate_up.fitq_shared_in == 0 || e.k0 != e.k_il || e.k0 <= 0 || e.T <= 8 ||
            e.n_tiles <= 0 || e.n_expert <= 0) {
            return false;
        }
        if (static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il) > INT32_MAX) {
            throw q4::error("SYCL backend: moe_pf_up_bf16 T * k_il exceeds INT32_MAX");
        }
        q4s_fitq_validate_expert_w(e.gate_up, "q4s_backend::moe_pf_up_bf16");
        q4s_fitq_validate_expert_w(e.down, "q4s_backend::moe_pf_up_bf16");
        const q4_gpu_caps & gc    = gpu_caps(l.dev);
        const uint64_t      min_f =
            q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
        if ((size_t) l.dev >= fitq_dev_.size() || fitq_dev_[(size_t) l.dev].cap_floats < min_f) {
            return false;
        }
        uint64_t      cap_f = 0;
        float *       buf   = fitq_buf(l.dev, min_f, cap_f);
        sycl::queue & q     = queue(l);
        bool ok             = false;
        {
            pf_span sp(q, PF_GEMM_GROUP);
            q4s_run("fitq_moe_pf_up_bf16", [&] { ok = q4s_fitq_moe_pf_up(q, e, buf, cap_f, &gc, true, true); });
        }
        return ok;
    }
    bool moe_pf_down_bf16(const q4_launch & l, const q4a_moe & e, bool gu_bf16, const q4a_fb & comb) override {
        if (!gu_bf16 || e.down.type != q4::T_FITQ) {
            return false;
        }
        if (e.T <= 0 || e.k_il <= 0 || e.n_expert <= 0 ||
            static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il) > INT32_MAX) {
            throw q4::error("SYCL backend: moe_pf_down_bf16 invalid T, k_il, n_expert, or T * k_il overflow");
        }
        q4s_fitq_validate_expert_w(e.down, "q4s_backend::moe_pf_down_bf16");
        ensure_fitq_checked(l.dev);
        sycl::queue &       q         = queue(l);
        const q4_gpu_caps & gc        = gpu_caps(l.dev);
        const bool          down_bf16 = (q4_moe_bf16_mode() >= 2) && q4s_fitq_moe_pf_down_can_bf16(q, e, &gc);
        q4a_mm              a{};
        a.w       = e.down;
        a.x       = e.act;
        a.ldx     = e.lda;
        a.y       = e.lane;
        a.ldy     = e.ldlane;
        a.T       = static_cast<int32_t>(static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il));
        a.epi     = down_bf16 ? q4_epi_bf16 : q4_epi_none;
        a.cols        = e.bucket;
        a.tiles       = e.tiles;
        a.n_tiles     = e.n_tiles;
        a.max_experts = e.n_expert;
        const uint64_t min_f = q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out, true, true, &gc);
        uint64_t       cap_f = 0;
        float *        buf   = fitq_buf(l.dev, min_f, cap_f);
        {
            pf_span sp(q, PF_GEMM_GROUP);
            q4s_run("fitq_moe_pf_down_bf16", [&] { q4s_fitq_mm_fast_swiglu_bf16(q, a, buf, cap_f, &gc); });
        }
        q4a_fb c = comb;
        c.op     = down_bf16 ? q4fb_moe_comb_bf16 : q4fb_moe_comb;
        {
            ensure_fb_checked(l.dev);
            pf_span sp(q, PF_FB);
            q4s_run("fb", [&] { q4s_fb_launch(q, c); });
        }
        return true;
    }
    bool moe_pf_up(const q4_launch & l, const q4a_moe & e) override {
        if (q4a_moe_merged(e) && e.gate_up.type == q4::T_FITQ) {
            ensure_fitq_checked(l.dev);
            const bool use_fast = fitq_fast_ && (l.mode.fast || l.mode.prompt_fast);
            if (!use_fast || e.gate_up.fitq_shared_in == 0 || e.k0 != e.k_il || e.k0 <= 0 || e.T <= 8 ||
                e.n_tiles <= 0 || e.n_expert <= 0) {
                return false;
            }
            if (static_cast<int64_t>(e.T) * static_cast<int64_t>(e.k_il) > INT32_MAX) {
                throw q4::error("SYCL backend: moe_pf_up T * k_il exceeds INT32_MAX");
            }
            q4s_fitq_validate_expert_w(e.gate_up, "q4s_backend::moe_pf_up");
            if (e.n_ff <= 0 || static_cast<int64_t>(e.gate_up.n_out) != 2ll * static_cast<int64_t>(e.n_ff) ||
                e.lda < e.gate_up.n_out) {
                throw q4::error("SYCL backend: moe_pf_up invalid n_ff, gate_up.n_out != 2 * n_ff, or lda < gate_up.n_out");
            }
            const q4_gpu_caps & gc = gpu_caps(l.dev);
            const uint64_t      min_f =
                q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
            if ((size_t) l.dev >= fitq_dev_.size() || fitq_dev_[(size_t) l.dev].cap_floats < min_f) {
                return false;
            }
            uint64_t      cap_f = 0;
            float *       buf   = fitq_buf(l.dev, min_f, cap_f);
            sycl::queue & q     = queue(l);
            bool ok             = false;
            {
                pf_span sp(q, PF_GEMM_GROUP);
                q4s_run("fitq_moe_pf_up", [&] { ok = q4s_fitq_moe_pf_up(q, e, buf, cap_f, &gc, true); });
            }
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
            {
                ensure_elem_checked(l.dev);
                pf_span sp_e(q, PF_ELEM);
                q4s_run("fitq_moe_pf_swiglu", [&] { q4s_elem(q, sw); });
            }
            return true;
        }
        return false;
    }
    // the routed experts: at T <= 8 the fast family where the mask's class lets it through and the shapes fit (one
    // launch per pass, the k_il slots looped inside the work-group), else G7's canonical kernels (bit for bit)
    void moe_up(const q4_launch & l, const q4a_moe & a) override {
        sycl::queue & q = queue(l);
        pf_span sp(q, PF_MOE_UP);
        q4s_run("moe_up", [&] {
            if (q4a_moe_gu_type(a) == q4::T_FITQ) {
                ensure_fitq_checked(l.dev);
                const bool          use_fast = fitq_fast_ && l.mode.fast;
                const q4_gpu_caps & gc       = gpu_caps(l.dev);
                const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_embd, 2 * a.n_ff, use_fast, &gc);
                uint64_t            cap_f    = 0;
                float *             buf      = fitq_buf(l.dev, min_f, cap_f);
                q4s_fitq_moe_up(q, a, buf, cap_f, &gc, use_fast);
                return;
            }
            if (l.mode.prompt_fast && !l.mode.verify_window && gemm_env() != 1 && q4s_xmx_ready(q) &&
                a.T >= q4s_xmx_moe_min_t(q) && a.k_il > 0 && a.k0 == a.k_il && a.lsel == a.k_il && a.n_expert > 0 &&
                a.act != nullptr && a.cur != nullptr && a.sel != nullptr && a.n_ff > 0 && a.lda >= 2 * a.n_ff) {
                const bool     mr  = q4a_moe_merged(a);
                const size_t   l2  = gpu_caps(l.dev).l2_bytes;
                const bool     rec = is_recording(l);
                const size_t   nd0 = q4s_xmx_moe_grouped_bytes(mr ? a.gate_up : a.gate, a.n_expert, a.T, a.k_il, l2, &q);
                const size_t   nd1 = mr ? 0u : q4s_xmx_moe_grouped_bytes(a.up, a.n_expert, a.T, a.k_il, l2, &q);
                const size_t   nd  = std::max(nd0, nd1);
                if (nd > 0u && (mr || (a.gate.n_in == a.up.n_in && a.gate.n_out == a.up.n_out && a.gate.n_out == a.n_ff))) {
                    void *         buf   = tc_scratch(l.dev, nd);
                    const size_t   cap   = buf != nullptr ? tc_bytes_of(l.dev) : 0u;
                    const uint64_t gen   = tc_gen_of(l.dev);
                    const size_t   slots = (size_t) a.T * (size_t) a.k_il;
                    bool           ok    = false;
                    if (mr) {
                        const bool disjoint = !q4s_matrix_2d_overlap(a.cur, (size_t) a.T, (size_t) a.gate_up.n_in,
                                                                     (size_t) a.ldx, sizeof(float), a.act, slots,
                                                                     (size_t) a.gate_up.n_out, (size_t) a.lda,
                                                                     sizeof(float));
                        if (disjoint && a.gate_up.n_out == 2 * a.n_ff &&
                            q4s_xmx_moe_grouped_can_run(q, a.gate_up, a.n_expert, a.T, a.k_il, a.sel, a.cur, a.ldx,
                                                        false, a.act, a.lda, buf, cap)) {
                            ensure_gemm_checked(l.dev);
                            q4s_xmx_moe_prep prep{};
                            ok = q4s_xmx_moe_grouped_proj(q, a.gate_up, a.n_expert, a.T, a.k_il, a.sel, a.cur, a.ldx,
                                                          false, a.act, a.lda, buf, cap, l2, false, false, &prep, gen,
                                                          rec);
                        }
                    } else {
                        const bool disjoint =
                            !q4s_matrix_2d_overlap(a.cur, (size_t) a.T, (size_t) a.gate.n_in, (size_t) a.ldx,
                                                   sizeof(float), a.act, slots, (size_t) a.gate.n_out, (size_t) a.lda,
                                                   sizeof(float)) &&
                            !q4s_matrix_2d_overlap(a.cur, (size_t) a.T, (size_t) a.up.n_in, (size_t) a.ldx,
                                                   sizeof(float), a.act + a.n_ff, slots, (size_t) a.up.n_out,
                                                   (size_t) a.lda, sizeof(float)) &&
                            !q4s_matrix_2d_overlap(a.act, slots, (size_t) a.gate.n_out, (size_t) a.lda, sizeof(float),
                                                   a.act + a.n_ff, slots, (size_t) a.up.n_out, (size_t) a.lda,
                                                   sizeof(float));
                        if (disjoint &&
                            q4s_xmx_moe_grouped_can_run(q, a.gate, a.n_expert, a.T, a.k_il, a.sel, a.cur, a.ldx, false,
                                                        a.act, a.lda, buf, cap) &&
                            q4s_xmx_moe_grouped_can_run(q, a.up, a.n_expert, a.T, a.k_il, a.sel, a.cur, a.ldx, false,
                                                        a.act + a.n_ff, a.lda, buf, cap)) {
                            ensure_gemm_checked(l.dev);
                            q4s_xmx_moe_prep prep{};
                            ok = q4s_xmx_moe_grouped_proj(q, a.gate, a.n_expert, a.T, a.k_il, a.sel, a.cur, a.ldx,
                                                          false, a.act, a.lda, buf, cap, l2, false, false, &prep, gen,
                                                          rec) &&
                                 q4s_xmx_moe_grouped_proj(q, a.up, a.n_expert, a.T, a.k_il, a.sel, a.cur, a.ldx, false,
                                                          a.act + a.n_ff, a.lda, buf, cap, l2, true, true, &prep, gen,
                                                          rec);
                        }
                    }
                    if (ok) {
                        // Masked-aware SwiGLU: only touch slots whose expert is live in this dispatch, preserving
                        // prior banks' outputs and never reading uninitialized memory for masked slots.
                        const q4_wdesc w0 = mr ? a.gate_up : a.gate;
                        const q4_wdesc w1 = mr ? a.gate_up : a.up;
                        const size_t   gx = (size_t) ((a.n_ff + 255) / 256);
                        q.submit([&](sycl::handler & h) {
                            h.parallel_for<q4s_k_moe_up_swiglu_masked>(
                                q4s_range(gx, (size_t) a.k_il, (size_t) a.T, 256u),
                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(256) {
                                    const q4_item it(ndi);
                                    const int     r = it.bx() * 256 + it.tid();
                                    const int     j = it.by();
                                    const int     t = it.bz();
                                    if (r >= a.n_ff || j >= a.k_il || t >= a.T) return;
                                    const int e = a.sel[(int64_t) t * a.lsel + j];
                                    if (!q4m_expert_live(w0, e, a.n_expert) || (!mr && !q4m_expert_live(w1, e, a.n_expert))) {
                                        return;
                                    }
                                    float * row = a.act + ((int64_t) t * a.k0 + j) * (int64_t) a.lda;
                                    row[r]      = q4x_silu(row[r]) * row[a.n_ff + r];
                                });
                        });
                        return;
                    }
                }
            }
            if (l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 && q4s_moef_iq_up_supported(a)) {
                ensure_decode_fast_checked(l.dev);
                q4s_moef_iq_up(q, a);
                return;
            }
            if (!moe_fast(l, a)) {
                if (l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 && q4s_moef_q4k_up_supported(a)) {
                    ensure_decode_fast_checked(l.dev);
                    q4s_moef_q4k_up(q, a);
                    return;
                }
                ensure_moe_checked(l.dev);
                q4s_moe_up(q, a);
                return;
            }
            const int      P  = fast_prec(l);
            const bool     mr = q4a_moe_merged(a);
            const uint32_t ty = q4a_moe_gu_type(a);
            const q4_wdesc w  = mr ? a.gate_up : a.gate;
            q4a_moevf      g  = moe_args(a, w);
            g.x               = a.cur;
            g.ldx             = a.ldx;
            if (q4f_quantised(ty)) {  // the tokens' rows as codes once (both passes read them)
                ensure_gemv_fast_checked(l.dev);
                const int64_t ldq = q4_xq_row_floats(w.n_in, P);
                float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
                q4a_mm        mm{};
                mm.w   = w;
                mm.x   = a.cur;
                mm.ldx = a.ldx;
                mm.y   = qx;
                mm.ldy = (int32_t) ldq;
                mm.T   = a.T;
                q4s_quant_fast(q, mm, P);
                g.x   = qx;
                g.ldx = (int32_t) ldq;
            }
            g.y   = a.act;  // the gate rows at act[slot][0 .. n_ff), the up rows at act[slot][n_ff .. 2 * n_ff)
            g.ldy = a.lda;
            if (!mr && q4s_moef_gu_supported(ty, w.row_bytes)) {
                ensure_decode_fast_checked(l.dev);
                q4s_moef_gu_swiglu(q, g, a.up, P);
                return;
            }
            ensure_moevf_checked(l.dev);
            q4s_moevf_rows(q, g, P);
            if (!mr) {
                g.mm.w = a.up;
                g.y    = a.act + a.n_ff;
                q4s_moevf_rows(q, g, P);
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
            ensure_elem_checked(l.dev);
            q4s_elem(q, e);
        });
    }

    bool fitq_moe_down_split(const q4_launch & l, const q4a_moe & a, int phase) override {
#if defined(__linux__)
        if (a.down.type != q4::T_FITQ) {
            return false;
        }
        ensure_fitq_checked(l.dev);
        const bool use_fast = fitq_fast_ && l.mode.fast;
        if (!use_fast || a.T <= 0 || a.T > 8) {
            return false;
        }
        const q4_gpu_caps & gc    = gpu_caps(l.dev);
        const uint64_t      min_f = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
        if ((size_t) l.dev >= fitq_dev_.size() || fitq_dev_[(size_t) l.dev].cap_floats < min_f) {
            return false;
        }
        uint64_t      cap_f = 0;
        float *       buf   = fitq_buf(l.dev, min_f, cap_f);
        sycl::queue & q     = queue(l);
        bool          ok    = false;
        pf_span       sp(q, PF_MOE_DOWN);
        q4s_run("moe_down_split", [&] { ok = q4s_fitq_moe_down_split(q, a, buf, cap_f, &gc, use_fast, phase); });
        return ok;
#else
        (void) l;
        (void) a;
        (void) phase;
        return false;
#endif
    }
    void moe_down(const q4_launch & l, const q4a_moe & a) override {
        sycl::queue & q = queue(l);
        pf_span sp(q, PF_MOE_DOWN);
        q4s_run("moe_down", [&] {
            if (a.act == nullptr && a.lane != nullptr && a.out != nullptr) {
                ensure_moe_checked(l.dev);
                g_q4s_moe_down_combines.fetch_add(1u, std::memory_order_relaxed);
                q4s_moe_combine(q, a);
                return;
            }
            if (a.down.type == q4::T_FITQ) {
                ensure_fitq_checked(l.dev);
                const bool          use_fast = fitq_fast_ && l.mode.fast;
                const q4_gpu_caps & gc       = gpu_caps(l.dev);
                const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
                uint64_t            cap_f    = 0;
                float *             buf      = fitq_buf(l.dev, min_f, cap_f);
                q4s_fitq_moe_down(q, a, buf, cap_f, &gc, use_fast);
                return;
            }
            if (l.mode.prompt_fast && !l.mode.verify_window && gemm_env() != 1 && q4s_xmx_ready(q) &&
                a.T >= q4s_xmx_moe_min_t(q) && a.k_il > 0 && a.k0 == a.k_il && a.lsel == a.k_il && a.n_expert > 0 &&
                a.act != nullptr && a.lane != nullptr && a.sel != nullptr && (a.out == nullptr || a.wts != nullptr)) {
                g_q4s_moe_down_grouped_attempts.fetch_add(1u, std::memory_order_relaxed);
                const size_t l2  = gpu_caps(l.dev).l2_bytes;
                const bool   rec = is_recording(l);
                const size_t nd  = q4s_xmx_moe_grouped_bytes(a.down, a.n_expert, a.T, a.k_il, l2, &q);
                if (nd > 0u) {
                    void *         buf   = tc_scratch(l.dev, nd);
                    const size_t   cap   = buf != nullptr ? tc_bytes_of(l.dev) : 0u;
                    const uint64_t gen   = tc_gen_of(l.dev);
                    const size_t   slots = (size_t) a.T * (size_t) a.k_il;
                    const bool     disjoint = !q4s_matrix_2d_overlap(a.act, slots, (size_t) a.down.n_in,
                                                                     (size_t) a.lda, sizeof(float), a.lane, slots,
                                                                     (size_t) a.down.n_out, (size_t) a.ldlane,
                                                                     sizeof(float));
                    q4s_xmx_moe_prep prep{};
                    if (disjoint) {
                        ensure_gemm_checked(l.dev);
                    }
                    if (disjoint &&
                        q4s_xmx_moe_grouped_proj(q, a.down, a.n_expert, a.T, a.k_il, a.sel, a.act, a.lda, true,
                                                 a.lane, a.ldlane, buf, cap, l2, false, false, &prep, gen, rec)) {
                        g_q4s_moe_down_grouped_ok.fetch_add(1u, std::memory_order_relaxed);
                        if (a.out != nullptr) {
                            ensure_moe_checked(l.dev);
                            g_q4s_moe_down_combines.fetch_add(1u, std::memory_order_relaxed);
                            q4s_moe_combine(q, a);
                        }
                        return;
                    }
                }
            }
            if (a.out == nullptr && a.lane != nullptr) {
                // Slot-only deferred down fallback (P0.1): index directly by (t, j), skipping masked entries
                // without clearing earlier banks or requiring grouped dispatch buffers.
                ensure_moe_checked(l.dev);
                g_q4s_moe_down_direct_slots.fetch_add(1u, std::memory_order_relaxed);
                q4s_moe_down_slots_direct(q, a);
                return;
            }
            if (l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 && q4s_moef_iq_down_supported(a)) {
                ensure_decode_fast_checked(l.dev);
                q4s_moef_iq_down(q, a);
                return;
            }
            if (!moe_fast(l, a)) {
                if (l.mode.fast && (l.mode.fast_cls & q4fast_experts) != 0 && q4s_moef_q4k_down_supported(a)) {
                    ensure_decode_fast_checked(l.dev);
                    q4s_moef_q4k_down(q, a);
                    return;
                }
                ensure_moe_checked(l.dev);
                q4s_moe_down(q, a);
                return;
            }
            const int     P   = fast_prec(l);
            const int64_t ldq = q4_xq_row_floats(a.down.n_in, P);
            float *       qa  = nullptr;
            if (q4f_quantised(a.down.type)) {  // the slots' act rows as codes; a float type reads them as they are
                ensure_gemv_fast_checked(l.dev);
                qa     = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) (a.T * a.k0));
                q4a_mm mm{};
                mm.w   = a.down;
                mm.x   = a.act;
                mm.ldx = a.lda;
                mm.y   = qa;
                mm.ldy = (int32_t) ldq;
                mm.T   = a.T * a.k0;
                q4s_quant_fast(q, mm, P);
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
            ensure_moevf_checked(l.dev);
            q4s_moevf_down(q, g, P);
        });
    }

    void attn_prep(const q4_launch & l, const q4a_attn_prep & a) override {
        ensure_attn_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_ATTN_PREP); q4s_run("attn_prep", [&] { q4s_attn_prep(q, a); });
    }
    void qsa_pool(const q4_launch & l, const q4a_qsa & a) override {
        ensure_qsa_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_QSA_POOL); q4s_run("qsa_pool", [&] { q4s_qsa_pool(q, a.pool, a.pools_cap); });
    }
    void qsa_score(const q4_launch & l, const q4a_qsa & a) override {
        ensure_qsa_checked(l.dev);
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_QSA_SEL);
        q4s_run("qsa_score", [&] {
            if (l.mode.kernels2 && a.sel.seq.T_cap > q4a_attn_ta && a.sel.ld_score > 0) {
                const size_t  row_b   = (size_t) a.sel.ld_score * sizeof(float);
                const size_t  cur_tc  = tc_bytes_of(l.dev);
                const size_t  budget  = std::max<size_t>(cur_tc, 4u << 20);
                const int32_t max_ta  = (int32_t) std::min<size_t>((size_t) a.sel.seq.T_cap, budget / row_b);
                const int32_t want_ta = max_ta & ~7;
                if (want_ta >= q4a_attn_ta) {
                    const size_t need = (size_t) want_ta * row_b;
                    void *       buf  = tc_scratch(l.dev, need);
                    if (buf != nullptr && tc_bytes_of(l.dev) >= need) {
                        ++k2_launches_;
                        q4s_qsa_select_pf(q, a.sel, a.max_pools, static_cast<float *>(buf), want_ta);
                        return;
                    }
                }
            }
            q4s_qsa_select(q, a.sel, a.max_pools);
        });
    }
    void attn(const q4_launch & l, const q4a_attn & a) override {
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_ATTN);
        q4s_run("attn", [&] {
            if (l.mode.any_fast && q4s_attn_fast_supported(a)) {
                ensure_decode_fast_checked(l.dev);
                q4s_attn_fast(q, a);
            } else if (l.mode.kernels2 && l.mode.prompt_fast && !l.mode.verify_window && gemm_env() != 1 &&
                       q4s_k2_attn_pf_supported(q, a, &gpu_caps(l.dev))) {
                ++k2_launches_;
                q4s_k2_attn_pf(q, a);
            } else if (l.mode.prompt_fast && !l.mode.verify_window && gemm_env() != 1 &&
                       q4s_xmx_attn_pf_supported(q, a)) {
                ensure_gemm_checked(l.dev);
                q4s_xmx_attn_pf(q, a);
            } else {
                ensure_attn_checked(l.dev);
                q4s_attn(q, a);
            }
        });
    }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override {
        ensure_ple_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_PLE); q4s_run("ple_gate", [&] { q4s_ple_gate(q, a); });
    }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override {
        ensure_ple_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_PLE); q4s_run("ple_conv", [&] { q4s_ple_conv(q, a); });
    }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override {
        ensure_gdn_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_GDN); q4s_run("gdn_conv", [&] { q4s_gdn_conv(q, a); });
    }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override {
        ensure_gdn_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_GDN); q4s_run("gdn_prep", [&] { q4s_gdn_prep(q, a); });
    }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override {
        ensure_gdn_checked(l.dev);
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_GDN);
        q4s_run("gdn_scan", [&] {
            if (l.mode.kernels2 && l.mode.prompt_fast && !l.mode.verify_window && gemm_env() != 1 &&
                a.seq.T_cap >= 16 && a.st.win == nullptr && q4s_k2_gdn_wy_supported(q, a, &gpu_caps(l.dev))) {
                const q4_gpu_caps & gc   = gpu_caps(l.dev);
                const size_t        need = q4s_k2_gdn_wy_bytes(a, &gc);
                void *              buf  = tc_scratch(l.dev, need);
                const size_t        cap  = buf != nullptr ? tc_bytes_of(l.dev) : 0u;
                if (buf != nullptr && cap >= need) {
                    ++k2_launches_;
                    q4s_k2_gdn_wy(q, a, buf, cap, &gc);
                    return;
                }
            }
            if (l.mode.prompt_fast && !l.mode.verify_window && a.seq.T_cap > 1 && a.st.win == nullptr && a.S <= 128) {
                q4s_gdn_scan_fast(q, a);
                return;
            }
            q4s_gdn_scan(q, a);
        });
    }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override {
        ensure_gdn_checked(l.dev);
        sycl::queue & q = queue(l); pf_span sp(q, PF_GDN); q4s_run("gdn_wy", [&] { q4s_gdn_wy(q, a); });
    }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override {
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_GDN);
        q4s_run("gdn_out", [&] {
            if (l.mode.kernels2 && l.mode.prompt_fast && !l.mode.verify_window && q4s_gdn_out_pf_supported(a)) {
                ensure_decode_fast_checked(l.dev);
                ++k2_launches_;
                q4s_gdn_out_pf(q, a);
                return;
            }
            ensure_gdn_checked(l.dev);
            q4s_gdn_out(q, a);
        });
    }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override {
        ensure_decode_checked(l.dev);
        q4s_run("decode_rows", [&] { q4s_decode_rows(queue(l), a); });
    }
    void embed(const q4_launch & l, const q4a_head & a) override {
        ensure_head_checked(l.dev);
        q4s_run("embed", [&] { q4s_embed(queue(l), a); });
    }
    void mtp_in(const q4_launch & l, const q4a_head & a) override {
        ensure_head_checked(l.dev);
        q4s_run("mtp_in", [&] { q4s_mtp_in(queue(l), a); });
    }
    void draft_pick(const q4_launch & l, const q4a_head & a) override {
        ensure_head_checked(l.dev);
        q4s_run("draft_pick", [&] { q4s_draft_pick(queue(l), a); });
    }
    bool top_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                  void * out_dev) override {
        ensure_head_checked(l.dev);
        q4s_run("top_rows", [&] { q4s_row_top(queue(l), logits, n_rows, n_vocab, k, scratch, out_dev); });
        return true;
    }
    bool argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                     int32_t * out_dev) override {
        ensure_head_checked(l.dev);
        q4s_run("argmax_rows", [&] { q4s_argmax_rows(queue(l), logits, n_rows, n_vocab, scratch, out_dev); });
        return true;
    }
    void selftest(const q4_launch & l, const q4a_selftest & a) override {
        q4s_run("selftest", [&] { (void) q4s_selftest(queue(l), a); });
    }
#if !defined(Q4_CASE_SCOPE)
    void norm_rope_ext(const q4_launch & l, const maya_norm_rope_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("norm_rope_ext", [&] { q4s_norm_rope_ext(queue(l), a); });
    }
    void epilogue_ext(const q4_launch & l, const maya_epilogue_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("epilogue_ext", [&] { q4s_epilogue_ext(queue(l), a); });
    }
    void kda_ext(const q4_launch & l, const maya_kda_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("kda_ext", [&] { q4s_kda_ext(queue(l), a); });
    }
    void mla_ext(const q4_launch & l, const maya_mla_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("mla_ext", [&] { q4s_mla_ext(queue(l), a); });
    }
    void msa_ext(const q4_launch & l, const maya_msa_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("msa_ext", [&] { q4s_msa_ext(queue(l), a); });
    }
    void swa_ext(const q4_launch & l, const maya_swa_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("swa_ext", [&] { q4s_swa_ext(queue(l), a); });
    }
    void hc_stream_ext(const q4_launch & l, const maya_hc_stream_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("hc_stream_ext", [&] { q4s_hc_stream_ext(queue(l), a); });
    }
    void kv_step_ext(const q4_launch & l, const maya_kv_step_desc & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("kv_step_ext", [&] { q4s_kv_step_ext(queue(l), a); });
    }
    void ik2_ext(const q4_launch & l, const q4a_ik2 & a) override {
        ensure_ext_ik2_checked(l.dev);
        const q4s_ext_ctx ec = make_ext_ctx(l);
        q4s_run("ik2_ext", [&] { q4s_ik2_ext(queue(l), a, &ec); });
    }
    void nc_ext(const q4_launch & l, const q4a_nc & a) override {
        ensure_ext_nc_checked(l.dev);
        const q4s_ext_ctx ec = make_ext_ctx(l);
        q4s_run("nc_ext", [&] { q4s_nc_ext(queue(l), a, &ec); });
    }
    void glm53_ext(const q4_launch & l, const q4a_glm53 & a) override {
        ensure_ext_glm53_checked(l.dev);
        const q4s_ext_ctx ec = make_ext_ctx(l);
        q4s_run("glm53_ext", [&] { q4s_glm53_ext(queue(l), a, &ec); });
    }
    void ds4_ext(const q4_launch & l, const q4a_ds4 & a) override {
        ensure_ext_ds4_checked(l.dev);
        const q4s_ext_ctx ec = make_ext_ctx(l);
        q4s_run("ds4_ext", [&] { q4s_ds4_ext(queue(l), a, &ec); });
    }
    void hy4_ext(const q4_launch & l, const q4a_hy4 & a) override {
        ensure_ext_hy4_checked(l.dev);
        const q4s_ext_ctx ec = make_ext_ctx(l);
        q4s_run("hy4_ext", [&] { q4s_hy4_ext(queue(l), a, &ec); });
    }
    bool dflash2_conv(const q4_launch & l, const q4a_dflash2_conv & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("dflash2_conv", [&] { q4s_dflash2_conv(queue(l), a); });
        return true;
    }
    bool dflash2_selector(const q4_launch & l, const q4a_dflash2_selector & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("dflash2_selector", [&] { q4s_dflash2_selector(queue(l), a); });
        return true;
    }
    bool dflash2_attn(const q4_launch & l, const q4a_dflash2_attn & a) override {
        ensure_ext_struct_checked(l.dev);
        q4s_run("dflash2_attn", [&] { q4s_dflash2_attn(queue(l), a); });
        return true;
    }
#endif

    // the families whose packages have not landed (the schedule runs the fallbacks above instead)
#define Q4S_NOT_BUILT(name, arg, pkg) \
    void name(const q4_launch &, const arg &) override { not_built(#name, pkg); }
    Q4S_NOT_BUILT(qsa_topk, q4a_qsa, "G8 (qsa_score runs the top-k)")
    Q4S_NOT_BUILT(attn_merge, q4a_attn, "G8 (attn runs the merge)")
#undef Q4S_NOT_BUILT

  private:
    [[noreturn]] static void not_built(const char * fam, const char * pkg) {
        throw q4::error(std::string("SYCL backend: the ") + fam + " kernels (" + pkg + ") are not built yet");
    }
    // the routed experts' fast passes: the mask's class, T <= 8, the act buffer and the types the staging budget takes
    bool moe_fast(const q4_launch & l, const q4a_moe & a) {
        if (!l.mode.fast || (l.mode.fast_cls & q4fast_experts) == 0 || a.T > 8 || a.act == nullptr || a.k_il <= 0) {
            return false;
        }
        const bool     mr = q4a_moe_merged(a);
        const q4_wdesc w  = mr ? a.gate_up : a.gate;
        if (w.n_in <= 0 || (w.n_in % 32) != 0 || a.down.n_in <= 0 || (a.down.n_in % 32) != 0) {
            return false;
        }
        if (!q4s_moevf_supported(w.type, w.row_bytes) || !q4s_moevf_supported(a.down.type, a.down.row_bytes)) {
            return false;
        }
        if (!(mr || (a.up.type == a.gate.type && q4s_moevf_supported(a.up.type, a.up.row_bytes)))) {
            return false;
        }
        sycl::queue & q = queue(l);
        if (!q4s_slm_fits(q, (size_t) q4f_moe_lds(w.row_bytes)) ||
            !q4s_slm_fits(q, (size_t) q4f_moe_lds(a.down.row_bytes))) {
            return false;
        }
        return mr || q4s_slm_fits(q, (size_t) q4f_moe_lds(a.up.row_bytes));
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
    // MAYA_Q4_GPU_GEMM=canon|f16|mma forces one prompt body for every prompt-sized mm, gemv turns the GEMM off (the A/B)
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
    float * q8_buf(int dev, uint64_t floats) {  // reserve_fast took it at creation
        if (dev < 0 || (size_t) dev >= scratch_dev_.size() || scratch_dev_[(size_t) dev].q8_n < floats) {
            throw q4::error("SYCL backend: the fast GEMV's input scratch was not reserved for " +
                            std::to_string(floats) + " floats");
        }
        return scratch_dev_[(size_t) dev].q8_buf;
    }
    // the precision of the fast GEMV's activation codes (q4k_quantf: 1 = int8, 2 = 16-bit); MAYA_Q4_GPU_FASTPREC
    // overrides the per-class choice
    int fast_prec(const q4_launch &l) const {
        const int p = fast_prec_env();
        return p == 1 || p == 2 ? p : (l.mode.fast_cls != 0 && l.mode.fast_cls & prec2_ ? 2 : 1);
    }
    static int fast_prec_env() {
        static const int p = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_FASTPREC");
            return e != nullptr ? std::atoi(e) : 0;
        }();
        return p;
    }
    // the classes whose fast GEMV runs at prec 2: the default set of q4_dev_forward.h, MAYA_Q4_GPU_FASTP2=<mask>
    static uint32_t fast_prec2_env() {
        static const uint32_t m = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_FASTP2");
            return e != nullptr ? (uint32_t) std::strtoul(e, nullptr, 0) : q4_fast_prec2_default;
        }();
        return m;
    }

    // Lazy per-device kernel-family validation (rule R4): avoids eagerly compiling/caching all ~2,300
    // SYCL device kernels at context creation (which stalls cold-cache probes and unused architectures).
    static constexpr uint32_t kChkGemv       = 1u << 0;
    static constexpr uint32_t kChkGemvFast   = 1u << 1;
    static constexpr uint32_t kChkMoevf      = 1u << 2;
    static constexpr uint32_t kChkGemm       = 1u << 3;
    static constexpr uint32_t kChkNorm       = 1u << 4;
    static constexpr uint32_t kChkElem       = 1u << 5;
    static constexpr uint32_t kChkGdn        = 1u << 6;
    static constexpr uint32_t kChkHc         = 1u << 7;
    static constexpr uint32_t kChkPle        = 1u << 8;
    static constexpr uint32_t kChkMoe        = 1u << 9;
    static constexpr uint32_t kChkPf         = 1u << 10;
    static constexpr uint32_t kChkAttn       = 1u << 11;
    static constexpr uint32_t kChkQsa        = 1u << 12;
    static constexpr uint32_t kChkHead       = 1u << 13;
    static constexpr uint32_t kChkDecode     = 1u << 14;
    static constexpr uint32_t kChkFb         = 1u << 15;
    static constexpr uint32_t kChkDecodeFast = 1u << 16;
    static constexpr uint32_t kChkDecMm      = 1u << 17;

    std::mutex                                 check_mtx_;
    std::unique_ptr<std::atomic<uint32_t>[]>   checked_mask_;

    template <class Fn>
    void ensure_family_checked(int dev, uint32_t bit, const char * label, Fn && fn) {
        if (dev < 0 || dev >= n_devices()) return;
        if ((checked_mask_[(size_t) dev].load(std::memory_order_acquire) & bit) != 0u) return;
        std::lock_guard<std::mutex> lk(check_mtx_);
        if ((checked_mask_[(size_t) dev].load(std::memory_order_relaxed) & bit) != 0u) return;
        sycl::queue & q = queue(q4_launch{dev, q4_queue_compute});
        q4s_run(label, [&] { fn(q); });
        checked_mask_[(size_t) dev].fetch_or(bit, std::memory_order_release);
    }

    void ensure_gemv_checked(int dev)        { ensure_family_checked(dev, kChkGemv,       "gemv kernel checks",        q4s_gemv_check); }
    void ensure_gemv_fast_checked(int dev)   { ensure_family_checked(dev, kChkGemvFast,   "gemv_fast kernel checks",   q4s_gemv_fast_check); }
    void ensure_moevf_checked(int dev)       { ensure_family_checked(dev, kChkMoevf,      "moevf kernel checks",       q4s_moevf_check); }
    void ensure_gemm_checked(int dev)        { ensure_family_checked(dev, kChkGemm,       "gemm kernel checks",        q4s_gemm_check); }
    void ensure_norm_checked(int dev)        { ensure_family_checked(dev, kChkNorm,       "norm kernel checks",        q4s_norm_check); }
    void ensure_elem_checked(int dev)        { ensure_family_checked(dev, kChkElem,       "elem kernel checks",        q4s_elem_check); }
    void ensure_gdn_checked(int dev)         { ensure_family_checked(dev, kChkGdn,        "gdn kernel checks",         q4s_gdn_check); }
    void ensure_hc_checked(int dev)          { ensure_family_checked(dev, kChkHc,         "hc kernel checks",          q4s_hc_check); }
    void ensure_ple_checked(int dev)         { ensure_family_checked(dev, kChkPle,        "ple kernel checks",         q4s_ple_check); }
    void ensure_moe_checked(int dev)         { ensure_family_checked(dev, kChkMoe,        "moe kernel checks",         q4s_moe_check); }
    void ensure_pf_checked(int dev)          { ensure_family_checked(dev, kChkPf,         "pf kernel checks",          q4s_pf_check); }
    void ensure_attn_checked(int dev)        { ensure_family_checked(dev, kChkAttn,       "attn kernel checks",        q4s_attn_check); }
    void ensure_qsa_checked(int dev)         { ensure_family_checked(dev, kChkQsa,        "qsa kernel checks",         q4s_qsa_check); }
    void ensure_head_checked(int dev)        { ensure_family_checked(dev, kChkHead,       "head kernel checks",        q4s_head_check); }
    void ensure_decode_checked(int dev)      { ensure_family_checked(dev, kChkDecode,     "decode kernel checks",      q4s_decode_check); }
    void ensure_fb_checked(int dev)          { ensure_family_checked(dev, kChkFb,         "fb kernel checks",          q4s_fb_check); }
    void ensure_decode_fast_checked(int dev) { ensure_family_checked(dev, kChkDecodeFast, "decode_fast kernel checks", q4s_decode_fast_check); }
    void ensure_dec_mm_checked(int dev)      { ensure_family_checked(dev, kChkDecMm,      "dec_mm kernel checks",      q4s_dec_mm_check); }

    // below this prompt size the canonical GEMM wins; MAYA_Q4_GPU_GEMM=f16|mma overrides it
    int                   gemm_mma_min_ = 9;
    bool                  k2_ever_on_   = false;  // true if kernels2 was enabled on any step
    uint64_t              k2_launches_      = 0;      // count of kernels2 launches (for GGUF isolation verification)
    uint32_t              fitq_checks_done_ = 0;      // number of devices that ran lazy FITQ kernel checks
    uint32_t              k2_checks_done_   = 0;      // number of devices that ran lazy kernels2 kernel checks
    std::vector<uint8_t>  fitq_checked_;
    std::vector<uint8_t>  k2_checked_;
#if !defined(Q4_CASE_SCOPE)
    std::vector<uint8_t>  ext_struct_checked_;
    std::vector<uint8_t>  ext_ik2_checked_;
    std::vector<uint8_t>  ext_nc_checked_;
    std::vector<uint8_t>  ext_glm53_checked_;
    std::vector<uint8_t>  ext_ds4_checked_;
    std::vector<uint8_t>  ext_hy4_checked_;

    void ensure_ext_struct_checked(int dev) {
        if (dev < 0 || (size_t) dev >= ext_struct_checked_.size() || ext_struct_checked_[(size_t) dev]) return;
        q4s_run("ext_struct kernel checks", [&] { q4s_ext_struct_check(queue(q4_launch{dev, q4_queue_compute})); });
        ext_struct_checked_[(size_t) dev] = 1u;
    }
    void ensure_ext_ik2_checked(int dev) {
        if (dev < 0 || (size_t) dev >= ext_ik2_checked_.size() || ext_ik2_checked_[(size_t) dev]) return;
        q4s_run("ik2_ext kernel checks", [&] { q4s_ik2_ext_check(queue(q4_launch{dev, q4_queue_compute})); });
        ext_ik2_checked_[(size_t) dev] = 1u;
    }
    void ensure_ext_nc_checked(int dev) {
        if (dev < 0 || (size_t) dev >= ext_nc_checked_.size() || ext_nc_checked_[(size_t) dev]) return;
        q4s_run("nc_ext kernel checks", [&] { q4s_nc_ext_check(queue(q4_launch{dev, q4_queue_compute})); });
        ext_nc_checked_[(size_t) dev] = 1u;
    }
    void ensure_ext_glm53_checked(int dev) {
        if (dev < 0 || (size_t) dev >= ext_glm53_checked_.size() || ext_glm53_checked_[(size_t) dev]) return;
        q4s_run("glm53_ext kernel checks", [&] { q4s_glm53_ext_check(queue(q4_launch{dev, q4_queue_compute})); });
        ext_glm53_checked_[(size_t) dev] = 1u;
    }
    void ensure_ext_ds4_checked(int dev) {
        if (dev < 0 || (size_t) dev >= ext_ds4_checked_.size() || ext_ds4_checked_[(size_t) dev]) return;
        q4s_run("ds4_ext kernel checks", [&] { q4s_ds4_ext_check(queue(q4_launch{dev, q4_queue_compute})); });
        ext_ds4_checked_[(size_t) dev] = 1u;
    }
    void ensure_ext_hy4_checked(int dev) {
        if (dev < 0 || (size_t) dev >= ext_hy4_checked_.size() || ext_hy4_checked_[(size_t) dev]) return;
        q4s_run("hy4_ext kernel checks", [&] { q4s_hy4_ext_check(queue(q4_launch{dev, q4_queue_compute})); });
        ext_hy4_checked_[(size_t) dev] = 1u;
    }
#endif

    void ensure_fitq_checked(int dev) {
        if (dev < 0 || (size_t) dev >= fitq_checked_.size() || fitq_checked_[(size_t) dev]) {
            return;
        }
        sycl::queue & q = queue(q4_launch{dev, q4_queue_compute});
        q4s_run("fitq kernel checks", [&] { q4s_fitq_check(q); });
        if (q4_fitq_tc_min_t_env() == 0 && q4s_fitq_xmx_ready(q, &caps_[(size_t) dev])) {
            // INT8 XMX 8x16x32 computes 16 tokens per B-tile; cross over above half a tile (8)
            // unless MAYA_Q4_FITQ_TC_MIN_T overrides it.
            caps_[(size_t) dev].fitq_tc_min_t = 8;
        }
        fitq_checked_[(size_t) dev] = 1u;
        ++fitq_checks_done_;
    }

    void ensure_k2_checked(int dev = -1) {
        const int d0 = dev >= 0 ? dev : 0;
        const int d1 = dev >= 0 ? std::min(dev + 1, n_devices()) : n_devices();
        for (int d = d0; d < d1; ++d) {
            if (!k2_checked_[(size_t) d]) {
                sycl::queue & q = queue(q4_launch{d, q4_queue_compute});
                q4s_run("kernels2 kernel checks", [&] {
                    q4s_k2_dec_check(q);
                    q4s_k2_xmx_check(q, &caps_[(size_t) d]);
                });
                k2_checked_[(size_t) d] = 1u;
                ++k2_checks_done_;
            }
        }
    }
    uint32_t              prec2_       = fast_prec2_env();  // the classes whose fast GEMV runs at prec 2
    // Fast A8 dp4a / INT8 XMX path for FITQ 1.0 (on by default when not --repeatable; 0 forces canonical FP32).
    bool                  fitq_fast_   = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_FITQ_FAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    static void * ext_get_scratch(void * opaque, int dev, size_t bytes) {
        return static_cast<q4s_ops *>(opaque)->tc_scratch(dev, bytes);
    }
    static size_t ext_scratch_bytes(void * opaque, int dev) {
        return static_cast<q4s_ops *>(opaque)->tc_bytes_of(dev);
    }
    static uint64_t ext_scratch_gen(void * opaque, int dev) {
        return static_cast<q4s_ops *>(opaque)->tc_gen_of(dev);
    }
#if !defined(Q4_CASE_SCOPE)
    q4s_ext_ctx make_ext_ctx(const q4_launch & l) {
        q4s_ext_ctx ec{};
        ec.get_scratch   = &q4s_ops::ext_get_scratch;
        ec.scratch_bytes = &q4s_ops::ext_scratch_bytes;
        ec.scratch_gen   = &q4s_ops::ext_scratch_gen;
        ec.opaque        = this;
        ec.dev           = l.dev;
        ec.l2_bytes      = gpu_caps(l.dev).l2_bytes;
        ec.prompt_fast   = l.mode.prompt_fast != 0 && !l.mode.verify_window && gemm_env() != 1;
        ec.fast          = l.mode.fast != 0;
        ec.repeatable    = l.mode.fast == 0 && l.mode.prompt_fast == 0;
        ec.recording     = is_recording(l);
        return ec;
    }
#endif
    struct TcScratchBlock {
        int    dev        = -1;
        void * ptr        = nullptr;
        size_t bytes      = 0;
        int    graph_refs = 0;
        bool   retired    = false;
    };

    void collect_retired_tc_blocks_locked(std::vector<std::unique_ptr<TcScratchBlock>> & out) {
        size_t w = 0;
        for (size_t i = 0; i < tc_blocks_.size(); ++i) {
            auto & blk = tc_blocks_[i];
            if (blk && blk->retired && blk->graph_refs <= 0) {
                out.push_back(std::move(blk));
            } else {
                if (w != i) {
                    tc_blocks_[w] = std::move(blk);
                }
                ++w;
            }
        }
        tc_blocks_.resize(w);
    }

    void release_tc_blocks(std::vector<std::unique_ptr<TcScratchBlock>> & blocks) {
        // N1.2: Attempt release of EVERY detached block even if an earlier release throws.
        std::exception_ptr first_err;
        for (auto & blk : blocks) {
            if (blk && blk->ptr != nullptr) {
                try {
                    release(blk->dev, blk->ptr, q4_mem::device);
                    blk->ptr = nullptr;
                } catch (...) {
                    if (!first_err) {
                        first_err = std::current_exception();
                    }
                }
            }
        }
        if (first_err) {
            std::rethrow_exception(first_err);
        }
    }

    struct ScopedDevAlloc {
        q4s_ops * self = nullptr;
        int       dev  = -1;
        void *    ptr  = nullptr;

        ScopedDevAlloc(q4s_ops * s, int d, void * p) : self(s), dev(d), ptr(p) {}
        ScopedDevAlloc(const ScopedDevAlloc &)             = delete;
        ScopedDevAlloc & operator=(const ScopedDevAlloc &) = delete;
        ~ScopedDevAlloc() noexcept {
            if (ptr != nullptr && self != nullptr) {
                try {
                    self->release(dev, ptr, q4_mem::device);
                } catch (...) {
                }
            }
        }
        void * disarm() noexcept {
            void * p = ptr;
            ptr      = nullptr;
            return p;
        }
    };

    uint64_t tc_gen_of(int dev) const {
        std::lock_guard<std::mutex> lk(tc_mtx_);
        return (dev >= 0 && (size_t) dev < tc_gen_.size()) ? tc_gen_[(size_t) dev] : 0u;
    }
    size_t tc_bytes_of(int dev) const {
        std::lock_guard<std::mutex> lk(tc_mtx_);
        return (dev >= 0 && (size_t) dev < tc_active_.size() && tc_active_[(size_t) dev] != nullptr)
                   ? tc_active_[(size_t) dev]->bytes
                   : 0u;
    }
    void * tc_scratch(int dev, size_t bytes) {
        if (dev < 0 || bytes == 0u) {
            return nullptr;
        }
        std::vector<std::unique_ptr<TcScratchBlock>> to_free;
        bool need_alloc = false;
        void * cur_ptr  = nullptr;
        {
            std::lock_guard<std::mutex> lk(tc_mtx_);
            const uint64_t              cap_id = active_capture_id();
            if ((size_t) dev >= tc_active_.size()) {
                tc_active_.resize((size_t) dev + 1, nullptr);
                tc_gen_.resize((size_t) dev + 1, 0);
            }
            if ((size_t) dev >= scratch_dev_.size()) {
                scratch_dev_.resize((size_t) dev + 1);
            }
            TcScratchBlock * cur = tc_active_[(size_t) dev];
            if (cur != nullptr && cur->bytes >= bytes) {
                if (cap_id != 0u) {
                    // P1.4: Pin immediately on first use during capture so no concurrent eager grow
                    // can collect this block before graph_end transfers ownership.
                    auto & vec = capture_tc_pins_[cap_id];
                    if (std::find(vec.begin(), vec.end(), cur) == vec.end()) {
                        ++cur->graph_refs;
                        g_q4s_tc_graph_pins_active.fetch_add(1u, std::memory_order_relaxed);
                        vec.push_back(cur);
                    }
                }
                return cur->ptr;
            }
            // Never release/reallocate scratch while recording a graph (already-recorded nodes hold old pointers).
            if (cap_id != 0u) {
                return nullptr;
            }
            if (cur != nullptr) {
                // Detach and advance generation before releasing so state stays consistent even if release() throws.
                tc_active_[(size_t) dev] = nullptr;
                ++tc_gen_[(size_t) dev];
                cur->retired = true;
                collect_retired_tc_blocks_locked(to_free);
            }
            need_alloc = true;
        }
        // Release retired unpinned blocks outside tc_mtx_.
        try {
            release_tc_blocks(to_free);
        } catch (...) {
            // Keep state clean; do not leak exception into callers expecting nullptr on scratch failure.
            return nullptr;
        }
        if (need_alloc) {
            try {
                // N1.2: Give raw device pointer an RAII releasing guard immediately on allocation (destroyed
                // outside tc_mtx_ if make_unique or vector::push_back throws).
                ScopedDevAlloc guard(this, dev, alloc(dev, bytes, q4_mem::device));
                auto           blk = std::make_unique<TcScratchBlock>();
                blk->dev           = dev;
                blk->bytes         = bytes;
                {
                    std::lock_guard<std::mutex> lk(tc_mtx_);
                    TcScratchBlock *            raw = blk.get();
                    tc_blocks_.push_back(std::move(blk));
                    raw->ptr                 = guard.disarm();
                    tc_active_[(size_t) dev] = raw;
                    ++tc_gen_[(size_t) dev];
                    g_q4s_tc_scratch_gen_total.fetch_add(1u, std::memory_order_relaxed);
                    cur_ptr = raw->ptr;
                }
            } catch (...) {
                return nullptr;
            }
        }
        return cur_ptr;
    }

    const q4_gpu_caps & gpu_caps(int dev) const {
        static const q4_gpu_caps empty{};
        return (size_t) dev < caps_.size() ? caps_[(size_t) dev] : empty;
    }

    float * fitq_buf(int dev, uint64_t min_floats, uint64_t & out_cap) {  // reserve_fitq took it at creation
        if (dev >= 0 && (size_t) dev < fitq_dev_.size() && fitq_dev_[(size_t) dev].quarantined != 0u) {
            throw q4::error("SYCL backend: FITQ scratch quarantined after prior failed recovery on device " +
                            std::to_string(dev));
        }
        if (dev < 0 || (size_t) dev >= fitq_dev_.size() || fitq_dev_[(size_t) dev].cap_floats < min_floats) {
            throw q4::error("SYCL backend: FITQ scratch buffer was not reserved for " + std::to_string(min_floats) +
                            " floats (reserved " +
                            std::to_string((dev >= 0 && (size_t) dev < fitq_dev_.size()) ? fitq_dev_[(size_t) dev].cap_floats : 0ull) + ")");
        }
        out_cap = fitq_dev_[(size_t) dev].cap_floats;
        return fitq_dev_[(size_t) dev].buf;
    }

    struct FitqDevState {
        float *  buf         = nullptr;
        uint64_t cap_floats  = 0u;
        uint64_t gen         = 0u;
        uint8_t  quarantined = 0u;
    };
    struct ScratchDevState {
        float *  q8_buf    = nullptr;
        uint64_t q8_n      = 0u;
        uint64_t graph_gen = 0u;
    };

    std::vector<q4_gpu_caps>                                    caps_;
    std::vector<ScratchDevState>                                scratch_dev_;
    std::vector<FitqDevState>                                   fitq_dev_;
    std::vector<std::pair<int, float *>>                        unretired_fitq_;
    mutable std::mutex                                          tc_mtx_;
    std::vector<TcScratchBlock *>                               tc_active_;
    std::vector<std::unique_ptr<TcScratchBlock>>                tc_blocks_;
    std::vector<uint64_t>                                       tc_gen_;
    std::unordered_map<uint64_t, std::vector<TcScratchBlock *>> capture_tc_pins_;
    std::unordered_map<int, std::vector<TcScratchBlock *>>      graph_tc_pins_;
    std::vector<const uint8_t *>                                bp4_head_dptr_;
    std::vector<int32_t>                                        bp4_head_n_out_;
    std::vector<float>                                          bp4_head_max_lo_n2_;
    std::vector<void *>                                         bp4_ctrl_;
    int32_t                                                     pf_n_exp_hint_ = 0;
};

}  // namespace

#include "src/backend/provider.h"

namespace {
std::vector<q4_dev_info> probe_devices_local() {
    std::vector<q4_dev_info> out;
    if (!q4s_loader_supported()) {
        std::fprintf(stderr, "SYCL unavailable: the Level Zero loader lacks zeInitDrivers\n");
        return out;
    }
    try {
        std::vector<sycl::device> devs;
        const std::vector<sycl::platform> plats = sycl::platform::get_platforms();
        for (const sycl::platform & pl : plats) {
            if (pl.get_backend() != sycl::backend::ext_oneapi_level_zero) {
                continue;
            }
            std::vector<sycl::device> g = pl.get_devices(sycl::info::device_type::gpu);
            devs.insert(devs.end(), g.begin(), g.end());
        }
        if (devs.empty()) {
            for (const sycl::platform & pl : plats) {
                std::vector<sycl::device> g = pl.get_devices(sycl::info::device_type::gpu);
                if (!g.empty()) {
                    devs = std::move(g);
                    break;
                }
            }
        }
        int idx = 0;
        for (const auto & d : devs) {
            q4_dev_info di;
            di.index      = idx++;
            di.backend    = "sycl";
            di.name       = d.get_info<sycl::info::device::name>();
            di.mem_total  = d.get_info<sycl::info::device::global_mem_size>();
            di.integrated = d.get_info<sycl::info::device::host_unified_memory>();
            out.push_back(std::move(di));
        }
    } catch (...) {
    }
    return out;
}

q4s_ops *create_local(const std::vector<int> &devices, bool ) {
    return new q4s_ops(devices);
}
} // namespace

extern "C" const maya_backend_ops_v1 *maya_sycl_ops_v1(void) {
    static const auto table = maya::backend::describe<q4s_ops, probe_devices_local, create_local>();
    return &table;
}

namespace q4 {
// Internal device tests require direct access to their native stream.
std::unique_ptr<q4_dev_ops> make_sycl_native_test_ops(const gpu_backend_options &opt) {
    return std::unique_ptr<q4_dev_ops>(create_local(opt.devices, opt.repeatable));
}

} // namespace q4
