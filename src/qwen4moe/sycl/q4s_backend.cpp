// Project Maya - qwen4moe
//
// sycl/q4s_backend.cpp - the SYCL q4_dev_ops (docs/qwen4moe/GPU_DESIGN.md 3.1, 3.10, 5.6; row G12 of section 8), the
// twin of gpu/q4g_backend.cu: the device context of sycl/q4s_ctx.h plus a launcher per kernel family, and
// make_gpu_dev_ops / make_gpu_backend for a build that links q4_sycl (Q4_WITH_SYCL; maya-qwen4moe --backend sycl).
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
#include "q4s_xmx.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
void        q4s_fitq_mm(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                        const q4_gpu_caps * caps, bool fast);
void        q4s_fitq_mm_bp4(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                            const q4_gpu_caps * caps, int32_t full_n_out, float max_lo_n2, void * ctrl_dev,
                            bool do_argmax);
void        q4s_fitq_mm_fast_swiglu_bf16(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                                         const q4_gpu_caps * caps);
void        q4s_fitq_moe_up(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                            const q4_gpu_caps * caps, bool fast);
void        q4s_fitq_moe_down(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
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

class q4s_ops final : public q4s_ops_base, public q4_dev_fb, public q4_dev_mm_multi_ops, public q4_dev_hcfast_ops {
  public:
    explicit q4s_ops(const std::vector<int> & devices) : q4s_ops_base(devices) {
        for (int d = 0; d < n_devices(); ++d) {
            sycl::queue & q = queue(q4_launch{d, q4_queue_compute});
            q4s_run("kernel checks", [&] {
                q4s_gemv_check(q);
                q4s_gemv_fast_check(q);
                q4s_moevf_check(q);
                q4s_gemm_check(q);
                q4s_norm_check(q);
                q4s_elem_check(q);
                q4s_gdn_check(q);
                q4s_hc_check(q);
                q4s_ple_check(q);
                q4s_moe_check(q);
                q4s_pf_check(q);
                q4s_attn_check(q);
                q4s_qsa_check(q);
                q4s_head_check(q);
                q4s_decode_check(q);
                q4s_fb_check(q);
                q4s_decode_fast_check(q);
                q4s_dec_mm_check(q);
            });
            caps_.push_back(info(d).caps);
        }
        fitq_checked_.assign((size_t) n_devices(), 0u);
        k2_checked_.assign((size_t) n_devices(), 0u);
    }
    ~q4s_ops() override {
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
                release((int) d, tc_[d], q4_mem::device);
            } catch (...) {
            }
        }
        const char * k2s = std::getenv("MAYA_Q4_GPU_KERNELS2_STATS");
        if (k2s != nullptr && std::atoi(k2s) != 0) {
            std::fprintf(stderr,
                         "maya-qwen4moe: SYCL kernels2=%s launches=%" PRIu64 " fitq_checks=%u k2_checks=%u\n",
                         k2_ever_on_ ? "on" : "off", k2_launches_, fitq_checks_done_, k2_checks_done_);
            std::fflush(stderr);
        }
    }

    void set_fast(bool on) override {
        fast_ = on;
        any_fast_ |= on;
    }
    void     set_prompt_fast(bool on) override { prompt_fast_ = on; }
    void     set_fast_class(uint32_t cls) override { fast_cls_ = cls; }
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
    void     set_head_argmax(bool on) override { head_argmax_ = on; }
    void set_kernels2(bool on) override {
        kernels2_ = on;
        k2_ever_on_ |= on;
        if (on) {
            ensure_k2_checked();
        }
    }
    uint64_t kernels2_launches() const override { return k2_launches_; }
    void sync(const q4_launch & l) override {
        q4s_ops_base::sync(l);
        pf_fold();
    }

    void reserve_fast(int dev, uint64_t floats) override {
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

    void reserve_fitq(int dev, uint64_t floats) override {
        ensure_fitq_checked(dev);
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
            const uint64_t sk_f = std::min<uint64_t>(q4_fitq_splitk_floats(&gpu_caps(dev)), floats);
            if (sk_f > 0) {
                queue(q4_launch{dev, q4_queue_compute}).memset(fitq_[(size_t) dev], 0, (size_t) sk_f * sizeof(float)).wait();
            }
        }
    }

    void fb(const q4_launch & l, const q4a_fb & a) override {
        pf_x_valid_ = false;
        sycl::queue & q = queue(l); pf_span sp(q, PF_FB); q4s_run("fallback", [&] { q4s_fb_launch(q, a); });
    }

    void mm(const q4_launch & l, const q4a_mm & a) override {
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        sycl::queue & q = queue(l);
        if (a.w.type == q4::T_FITQ) {
            ensure_fitq_checked(l.dev);
            pf_x_valid_ = false;
            pf_span sp(q, a.tiles != nullptr ? PF_GEMM_GROUP : (a.T > 8 ? PF_GEMM : PF_GEMV));
            q4s_run("fitq_mm", [&] {
                const bool          use_fast =
                    fitq_fast_ && (fast_ || (a.T > 8 && prompt_fast_) || ((fast_cls_ & q4fast_gdn) != 0 && any_fast_));
                const q4_gpu_caps & gc       = gpu_caps(l.dev);
                const bool          use_bp4  = a.tiles == nullptr && l.dev >= 0 &&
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
                                    use_fast && head_argmax_);
                    return;
                }
                q4s_fitq_mm(q, a, buf, cap_f, &gc, use_fast);
            });
            return;
        }
        // a prompt (T > 8) of a type G4's GEMM takes: the canonical GEMM (bit for bit the GEMV's column). The F16
        // and matrix-unit bodies are the A/B (MAYA_Q4_GPU_GEMM=f16|mma) and are chosen only when forced
        const int gemm_k = gemm_env();
        if (gemm_k != 4 && a.T > 8 && a.cols == nullptr && a.tiles == nullptr && q4s_gemm_supported(a.w.type)) {
            pf_x_valid_ = false;
            pf_span    sp(q, PF_GEMM);
            const bool xmx = q4s_xmx_ready(q);
            q4s_run("mm", [&] {
                if (a.w.type == q4::T_I8G128) {
                    if (prompt_fast_ && gemm_k != 1 && gemm_k != 2 && xmx && (gemm_k == 3 || a.T >= gemm_mma_min_)) {
                        const size_t l2   = gpu_caps(l.dev).l2_bytes;
                        const size_t need = q4s_xmx_gemm_tc_bytes(a, false, l2);
                        void *       buf  = tc_scratch(l.dev, need);
                        if (buf != nullptr && tc_n_[(size_t) l.dev] >= need) {
                            q4s_xmx_gemm_tc(q, a, buf, tc_n_[(size_t) l.dev], false, false, l2);
                            return;
                        }
                    }
                    ensure_k2_checked(l.dev);
                    q4s_k2_dec_i8g128(q, a, &gpu_caps(l.dev));
                    return;
                }
                if (!prompt_fast_ || gemm_k == 1) {
                    q4s_gemm(q, a);
                } else if (gemm_k == 2) {
                    q4s_gemm_f16(q, a);
                } else if (xmx && (gemm_k == 3 || a.T >= gemm_mma_min_)) {
                    const bool bf16_1pass = kernels2_ && a.w.type == q4::T_BF16 &&
                                            fast_cls_ != q4fast_router && fast_cls_ != q4fast_head && fast_cls_ != 0;
                    if (bf16_1pass) {
                        ++k2_launches_;
                    }
                    const bool   fp22 = (fast_cls_ == q4fast_router || fast_cls_ == q4fast_head ||
                                       fast_cls_ == 0 || a.w.type == q4::T_F32 ||
                                       (!bf16_1pass && a.w.type == q4::T_BF16));
                    const size_t l2   = gpu_caps(l.dev).l2_bytes;
                    const size_t need = q4s_xmx_gemm_tc_bytes(a, fp22, l2);
                    void *       buf  = tc_scratch(l.dev, need);
                    q4s_xmx_gemm_tc(q, a, buf, buf != nullptr ? tc_n_[(size_t) l.dev] : 0u, fp22, false, l2);
                } else {
                    q4s_gemm(q, a);
                }
            });
            return;
        }
        // a grouped launch (tiles): the prefill MoE's expert blocks (4.7); on Xe2 (XMX) use q4s_xmx_pf_tc by default
        // when prompt_fast_ is on (repeatable keeps canonical q4s_gemm)
        if (a.tiles != nullptr && a.cols != nullptr && q4s_gemm_supported(a.w.type)) {
            pf_span    sp(q, PF_GEMM_GROUP);
            const bool xmx = q4s_xmx_ready(q);
            q4s_run("mm", [&] {
                if (prompt_fast_ && gemm_k != 1 && xmx && a.T >= 512) {
                    const size_t l2     = gpu_caps(l.dev).l2_bytes;
                    const size_t need   = q4s_xmx_pf_tc_bytes(a, pf_n_exp_hint_, l2);
                    const bool   same_x = pf_x_valid_ && pf_x_dev_ == l.dev && pf_x_ptr_ == a.x &&
                                        pf_x_cols_ == a.cols && pf_x_T_ == a.T && pf_x_nin_ == a.w.n_in &&
                                        pf_x_ldx_ == a.ldx && (size_t) l.dev < tc_.size() &&
                                        tc_[(size_t) l.dev] != nullptr && tc_n_[(size_t) l.dev] >= need;
                    void * buf = same_x ? tc_[(size_t) l.dev] : tc_scratch(l.dev, need);
                    if (buf == nullptr) {
                        buf = tc_scratch(l.dev, q4s_xmx_pf_tc_min_bytes(a, pf_n_exp_hint_));
                    }
                    const bool reuse_x = same_x && buf == tc_[(size_t) l.dev];
                    q4s_xmx_pf_tc(q, a, buf, buf != nullptr ? tc_n_[(size_t) l.dev] : 0u, reuse_x, pf_n_exp_hint_, l2);
                    if (buf != nullptr && tc_n_[(size_t) l.dev] >= q4s_xmx_pf_tc_min_bytes(a, pf_n_exp_hint_)) {
                        pf_x_valid_ = true;
                        pf_x_dev_   = l.dev;
                        pf_x_ptr_   = a.x;
                        pf_x_cols_  = a.cols;
                        pf_x_T_     = a.T;
                        pf_x_nin_   = a.w.n_in;
                        pf_x_ldx_   = a.ldx;
                    } else {
                        pf_x_valid_ = false;
                    }
                } else if (prompt_fast_ && gemm_k != 1 && (gemm_k == 2 || gemm_k == 3) && a.T >= 2048) {
                    pf_x_valid_ = false;
                    q4s_pf_gemm(q, a);
                } else {
                    pf_x_valid_ = false;
                    q4s_gemm(q, a);
                }
            });
            return;
        }
        pf_x_valid_ = false;
        pf_span sp_v(q, PF_GEMV);
        if (q4s_k2_dec_i8g128_supported(a)) {
            ensure_k2_checked(l.dev);
            if (kernels2_) {
                ++k2_launches_;
            }
            q4s_run("k2_dec_i8g128", [&] { q4s_k2_dec_i8g128(q, a, &gpu_caps(l.dev)); });
            return;
        }
        if (kernels2_ && any_fast_ && (fast_ || fast_cls_ == q4fast_gdn) && fast_cls_ != q4fast_head &&
            q4s_k2_dec_bf16_supported(a)) {
            ++k2_launches_;
            q4s_run("k2_dec_bf16", [&] { q4s_k2_dec_bf16(q, a, &gpu_caps(l.dev)); });
            return;
        }
        if (any_fast_ && (fast_ || fast_cls_ == q4fast_gdn) &&
            (fast_cls_ != q4fast_head || a.w.type == q4::T_Q4_K || a.w.type == q4::T_Q5_K) && q4s_dec_mm_supported(a)) {
            q4s_run("dec_mm", [&] { q4s_dec_mm(q, a, gpu_caps(l.dev).scale_n_cu()); });
            return;
        }
        // T <= 8 column by column: the fast GEMV family (gpu/q4k_gemvf.h) for a class the mask lets through and a
        // type it has; else G3's dp4a path for a mask class of Q4_WQ8TYPES; else the canonical GEMV (bit for bit)
        const int  P     = fast_prec();
        const bool gfast = fast_ && a.cols == nullptr && a.w.n_in % 32 == 0 && q4s_gemv_fast_supported(a.w.type);
        const bool fast  = !gfast && fast_ && a.cols == nullptr && a.w.n_in % 32 == 0 && q4s_gemv_q8_supported(a.w.type);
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
        pf_x_valid_ = false;
        const int gemm_k = gemm_env();
        if (a != nullptr && n >= 2 && prompt_fast_ && gemm_k != 1 && gemm_k != 2 && gemm_k != 4 &&
            a[0].T >= gemm_mma_min_) {
            sycl::queue & q = queue(l);
            if (q4s_xmx_ready(q)) {
                bool   ok       = true;
                size_t max_need = 0;
                auto   want_fp22 = [&](const q4a_mm & m) {
                    if (m.w.type == q4::T_I8G128) {
                        return false;
                    }
                    const bool bf16_1p = kernels2_ && m.w.type == q4::T_BF16 &&
                                         fast_cls_ != q4fast_router && fast_cls_ != q4fast_head && fast_cls_ != 0;
                    return fast_cls_ == q4fast_router || fast_cls_ == q4fast_head || fast_cls_ == 0 ||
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
                    pf_span sp(q, PF_GEMM);
                    q4s_run("mm_multi", [&] {
                        void * buf = tc_scratch(l.dev, max_need);
                        if (buf != nullptr && tc_n_[(size_t) l.dev] >= max_need) {
                            bool did_x = false;
                            for (int i = 0; i < n; ++i) {
                                if (a[i].w.n_out <= 0) {
                                    continue;
                                }
                                q4s_xmx_gemm_tc(q, a[i], buf, tc_n_[(size_t) l.dev], fp22_0, did_x, l2);
                                if (!fp22_0 && kernels2_ && a[i].w.type == q4::T_BF16) {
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
            if (kernels2_) {
                ++k2_launches_;
            }
            q4s_run("k2_dec_i8g128_multi", [&] { q4s_k2_dec_i8g128_multi(q, a, n, &gpu_caps(l.dev)); });
            return;
        }
        if (kernels2_ && any_fast_ && (fast_ || fast_cls_ == q4fast_gdn) && fast_cls_ != q4fast_head &&
            q4s_k2_dec_bf16_multi_supported(a, n)) {
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            ++k2_launches_;
            q4s_run("k2_dec_bf16_multi", [&] { q4s_k2_dec_bf16_multi(q, a, n, &gpu_caps(l.dev)); });
            return;
        }
        if (any_fast_ && (fast_ || fast_cls_ == q4fast_gdn) && fast_cls_ != q4fast_head &&
            q4s_dec_mm_multi_supported(a, n)) {
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            q4s_run("dec_mm_multi", [&] { q4s_dec_mm_multi(q, a, n, gpu_caps(l.dev).scale_n_cu()); });
            return;
        }
        for (int i = 0; i < n && a != nullptr; ++i) {
            mm(l, a[i]);
        }
    }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override {
        q4s_run("quant_q8", [&] { q4s_quant_q8(queue(l), a); });
    }
    void norm(const q4_launch & l, const q4a_norm & a) override {
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_NORM);
        q4s_run("norm", [&] {
            if ((any_fast_ || (kernels2_ && prompt_fast_)) && q4s_norm_fast_supported(a)) {
                if (!any_fast_ && kernels2_) {
                    ++k2_launches_;
                }
                q4s_norm_fast(q, a);
            } else {
                q4s_norm(q, a);
            }
        });
    }
    void rope(const q4_launch & l, const q4a_rope & a) override {
        q4s_run("rope", [&] { q4s_rope(queue(l), a); });
    }
    void elem(const q4_launch & l, const q4a_elem & a) override {
        pf_x_valid_ = false;
        sycl::queue & q = queue(l); pf_span sp(q, PF_ELEM); q4s_run("elem", [&] { q4s_elem(q, a); });
    }
    void steer(const q4_launch & l, const q4a_steer & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_ELEM); q4s_run("steer", [&] { q4s_steer(q, a); });
    }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override {
        pf_x_valid_ = false;
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_HC_MIX);
        q4s_run("hc_up_mix", [&] {
            if (a.mix.w_up.type == q4::T_FITQ) {
                if (a.mix.T <= 0 || a.mix.n_embd <= 0 || a.mix.hc <= 0) {
                    return;
                }
                const int32_t       D        = a.mix.hc * a.mix.n_embd;
                const bool          use_fast = fitq_fast_ && (fast_ || prompt_fast_ || any_fast_);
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
                    q4s_hc_mix_gate(q, mg);
                }
                return;
            }
            // a prompt (4.6): the gate rows as the 1-pass F16 XMX GEMM (as CUDA / HIP's tc mixer), then the gated
            // stream mean; the canonical kernel below stays for the short cuts and when the scratch cannot be had
            if (prompt_fast_ && a.mix.T >= 9 && gemm_env() != 1 && q4s_xmx_ready(q)) {
                const size_t l2   = gpu_caps(l.dev).l2_bytes;
                const size_t need = q4s_xmx_hc_mix_tc_bytes(a.mix, l2);
                void *       buf  = tc_scratch(l.dev, need);
                if (buf != nullptr && tc_n_[(size_t) l.dev] >= need) {
                    q4s_xmx_hc_mix_tc(q, a.mix, buf, need, l2);
                    return;
                }
            }
            if (q4s_k2_hc_up_mix_i8g128_supported(a.mix)) {
                if (kernels2_) {
                    ++k2_launches_;
                }
                q4s_k2_hc_up_mix_i8g128(q, a.mix);
                return;
            }
            if (kernels2_ && any_fast_ && q4s_k2_hc_up_mix_bf16_supported(a.mix)) {
                ++k2_launches_;
                q4s_k2_hc_up_mix_bf16(q, a.mix);
                return;
            }
            if (any_fast_ && q4s_hc_up_mix_q4k_supported(a.mix)) {
                q4s_hc_up_mix_q4k(q, a.mix);
                return;
            }
            q4s_hc_up_mix(q, a.mix);
        });
    }
    void hc_combine(const q4_launch & l, const q4a_hc & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_HC_COMB); q4s_run("hc_combine", [&] { q4s_hc_combine(q, a.combine); });
    }
    void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) override {
        if ((any_fast_ || (kernels2_ && prompt_fast_)) && q4s_hc_combine_norm_supported(c, n)) {
            sycl::queue & q = queue(l);
            pf_span       sp(q, PF_HC_COMB);
            if (kernels2_) {
                ++k2_launches_;
            }
            q4s_run("hc_combine_norm", [&] { q4s_hc_combine_norm(q, c, n, kernels2_); });
            return;
        }
        q4a_hc h{};
        h.combine = c;
        hc_combine(l, h);
        norm(l, n);
    }
    bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, float * y) override {
        if (kernels2_ && fast_ && q4s_k2_shexp_gu_swiglu_bf16_supported(gate, up, y)) {
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            ++k2_launches_;
            q4s_run("k2_shexp_gu_swiglu_bf16", [&] { q4s_k2_shexp_gu_swiglu_bf16(q, gate, up, y, &gpu_caps(l.dev)); });
            return true;
        }
        if (fast_ && q4s_shexp_gu_swiglu_supported(gate, up, y)) {
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            q4s_run("shexp_gu_swiglu", [&] { q4s_shexp_gu_swiglu(q, gate, up, y, gpu_caps(l.dev).scale_n_cu()); });
            return true;
        }
        return false;
    }
    bool shexp_down_swiglu(const q4_launch & l, const q4a_mm & down, const float * shgu, int32_t ld_shgu) override {
        if ((down.w.type == q4::T_I8G128 || (kernels2_ && fast_ && down.w.type == q4::T_BF16)) &&
            q4s_k2_shexp_down_swiglu_supported(down, shgu, ld_shgu)) {
            ensure_k2_checked(l.dev);
            sycl::queue & q = queue(l);
            pf_span       sp_v(q, PF_GEMV);
            if (kernels2_) {
                ++k2_launches_;
            }
            q4s_run("k2_shexp_down_swiglu",
                    [&] { q4s_k2_shexp_down_swiglu(q, down, shgu, ld_shgu, &gpu_caps(l.dev)); });
            return true;
        }
        return false;
    }
    bool gdn_step_t1(const q4_launch & l, const q4a_gdn & g) override {
        if (any_fast_ && q4s_gdn_fast_supported(g)) {
            sycl::queue & q = queue(l);
            pf_span       sp(q, PF_GDN);
            if (kernels2_) {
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
        if (kernels2_ && prompt_fast_ && q4s_gdn_conv_prep_pf_supported(g)) {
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
            if (kernels2_ && any_fast_ && q4s_k2_router_supported(a)) {
                ++k2_launches_;
                q4s_k2_router(q, a);
            } else if (any_fast_ && q4s_router_fast_supported(a)) {
                q4s_router_fast(q, a);
            } else {
                q4s_router(q, a);
            }
        });
    }
    // the prefill dispatch (4.7): the router's counts, the experts' prefix sums and tiles, the slot lists
    void moe_count(const q4_launch & l, const q4a_moe & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_MOE_DISP); q4s_run("moe_count", [&] { q4s_moe_count(q, a); });
    }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override {
        pf_n_exp_hint_ = a.n_expert;
        sycl::queue & q = queue(l); pf_span sp(q, PF_MOE_DISP); q4s_run("moe_scan", [&] { q4s_moe_scan(q, a); });
    }
    void moe_fill(const q4_launch & l, const q4a_moe & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_MOE_DISP); q4s_run("moe_fill", [&] { q4s_moe_fill(q, a); });
    }
    bool moe_pf_up_bf16(const q4_launch & l, const q4a_moe & e) override {
        if (q4_moe_bf16_mode() < 1 || !q4a_moe_merged(e) || e.gate_up.type != q4::T_FITQ ||
            e.down.type != q4::T_FITQ) {
            return false;
        }
        ensure_fitq_checked(l.dev);
        const bool use_fast = fitq_fast_ && (fast_ || prompt_fast_);
        if (!use_fast || e.gate_up.fitq_shared_in == 0 || e.k0 != e.k_il || e.k0 <= 0 || e.T <= 8 || e.n_tiles <= 0) {
            return false;
        }
        const q4_gpu_caps & gc    = gpu_caps(l.dev);
        const uint64_t      min_f =
            q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
        if ((size_t) l.dev >= fitq_n_.size() || fitq_n_[(size_t) l.dev] < min_f) {
            return false;
        }
        uint64_t      cap_f = 0;
        float *       buf   = fitq_buf(l.dev, min_f, cap_f);
        sycl::queue & q     = queue(l);
        pf_x_valid_         = false;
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
        a.T       = e.T * e.k_il;
        a.epi     = down_bf16 ? q4_epi_bf16 : q4_epi_none;
        a.cols    = e.bucket;
        a.tiles   = e.tiles;
        a.n_tiles = e.n_tiles;
        const uint64_t min_f = q4_fitq_mm_min_floats(a.T, a.w.n_in, a.w.n_out, a.w.fitq_rot_out, true, true, &gc);
        uint64_t       cap_f = 0;
        float *        buf   = fitq_buf(l.dev, min_f, cap_f);
        pf_x_valid_          = false;
        {
            pf_span sp(q, PF_GEMM_GROUP);
            q4s_run("fitq_moe_pf_down_bf16", [&] { q4s_fitq_mm_fast_swiglu_bf16(q, a, buf, cap_f, &gc); });
        }
        q4a_fb c = comb;
        c.op     = down_bf16 ? q4fb_moe_comb_bf16 : q4fb_moe_comb;
        {
            pf_span sp(q, PF_FB);
            q4s_run("fb", [&] { q4s_fb_launch(q, c); });
        }
        return true;
    }
    bool moe_pf_up(const q4_launch & l, const q4a_moe & e) override {
        if (q4a_moe_merged(e) && e.gate_up.type == q4::T_FITQ) {
            ensure_fitq_checked(l.dev);
            const bool use_fast = fitq_fast_ && (fast_ || prompt_fast_);
            if (!use_fast || e.gate_up.fitq_shared_in == 0 || e.k0 != e.k_il || e.k0 <= 0 || e.T <= 8 ||
                e.n_tiles <= 0) {
                return false;
            }
            const q4_gpu_caps & gc = gpu_caps(l.dev);
            const uint64_t      min_f =
                q4_fitq_splitk_floats(&gc) + (uint64_t) e.T * q4_fitq_fast_act_per_row(e.gate_up.n_in) + 64ull;
            if ((size_t) l.dev >= fitq_n_.size() || fitq_n_[(size_t) l.dev] < min_f) {
                return false;
            }
            uint64_t      cap_f = 0;
            float *       buf   = fitq_buf(l.dev, min_f, cap_f);
            sycl::queue & q     = queue(l);
            pf_x_valid_         = false;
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
                const bool          use_fast = fitq_fast_ && fast_;
                const q4_gpu_caps & gc       = gpu_caps(l.dev);
                const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_embd, 2 * a.n_ff, use_fast, &gc);
                uint64_t            cap_f    = 0;
                float *             buf      = fitq_buf(l.dev, min_f, cap_f);
                q4s_fitq_moe_up(q, a, buf, cap_f, &gc, use_fast);
                return;
            }
            if (fast_ && (fast_cls_ & q4fast_experts) != 0 && q4s_moef_iq_up_supported(a)) {
                q4s_moef_iq_up(q, a);
                return;
            }
            if (!moe_fast(a)) {
                if (fast_ && (fast_cls_ & q4fast_experts) != 0 && q4s_moef_q4k_up_supported(a)) {
                    q4s_moef_q4k_up(q, a);
                    return;
                }
                q4s_moe_up(q, a);
                return;
            }
            const int      P  = fast_prec();
            const bool     mr = q4a_moe_merged(a);
            const uint32_t ty = q4a_moe_gu_type(a);
            const q4_wdesc w  = mr ? a.gate_up : a.gate;
            q4a_moevf      g  = moe_args(a, w);
            g.x               = a.cur;
            g.ldx             = a.ldx;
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
                q4s_quant_fast(q, mm, P);
                g.x   = qx;
                g.ldx = (int32_t) ldq;
            }
            g.y   = a.act;  // the gate rows at act[slot][0 .. n_ff), the up rows at act[slot][n_ff .. 2 * n_ff)
            g.ldy = a.lda;
            if (!mr && q4s_moef_gu_supported(ty, w.row_bytes)) {
                q4s_moef_gu_swiglu(q, g, a.up, P);
                return;
            }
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
            q4s_elem(q, e);
        });
    }

    bool fitq_moe_down_split(const q4_launch & l, const q4a_moe & a, int phase) override {
#if defined(__linux__)
        if (a.down.type != q4::T_FITQ) {
            return false;
        }
        ensure_fitq_checked(l.dev);
        const bool use_fast = fitq_fast_ && fast_;
        if (!use_fast || a.T <= 0 || a.T > 8) {
            return false;
        }
        const q4_gpu_caps & gc    = gpu_caps(l.dev);
        const uint64_t      min_f = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
        if ((size_t) l.dev >= fitq_n_.size() || fitq_n_[(size_t) l.dev] < min_f) {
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
            if (a.down.type == q4::T_FITQ) {
                ensure_fitq_checked(l.dev);
                const bool          use_fast = fitq_fast_ && fast_;
                const q4_gpu_caps & gc       = gpu_caps(l.dev);
                const uint64_t      min_f    = q4_fitq_moe_min_floats(a.T, a.k_il, a.n_ff, a.n_embd, use_fast, &gc);
                uint64_t            cap_f    = 0;
                float *             buf      = fitq_buf(l.dev, min_f, cap_f);
                q4s_fitq_moe_down(q, a, buf, cap_f, &gc, use_fast);
                return;
            }
            if (fast_ && (fast_cls_ & q4fast_experts) != 0 && q4s_moef_iq_down_supported(a)) {
                q4s_moef_iq_down(q, a);
                return;
            }
            if (!moe_fast(a)) {
                if (fast_ && (fast_cls_ & q4fast_experts) != 0 && q4s_moef_q4k_down_supported(a)) {
                    q4s_moef_q4k_down(q, a);
                    return;
                }
                q4s_moe_down(q, a);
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
            q4s_moevf_down(q, g, P);
        });
    }

    void attn_prep(const q4_launch & l, const q4a_attn_prep & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_ATTN_PREP); q4s_run("attn_prep", [&] { q4s_attn_prep(q, a); });
    }
    void qsa_pool(const q4_launch & l, const q4a_qsa & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_QSA_POOL); q4s_run("qsa_pool", [&] { q4s_qsa_pool(q, a.pool, a.pools_cap); });
    }
    void qsa_score(const q4_launch & l, const q4a_qsa & a) override {
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_QSA_SEL);
        q4s_run("qsa_score", [&] {
            if (kernels2_ && a.sel.seq.T_cap > q4a_attn_ta && a.sel.ld_score > 0) {
                const size_t  row_b   = (size_t) a.sel.ld_score * sizeof(float);
                const size_t  cur_tc  = (size_t) l.dev < tc_n_.size() ? tc_n_[(size_t) l.dev] : 0u;
                const size_t  budget  = std::max<size_t>(cur_tc, 4u << 20);
                const int32_t max_ta  = (int32_t) std::min<size_t>((size_t) a.sel.seq.T_cap, budget / row_b);
                const int32_t want_ta = max_ta & ~7;
                if (want_ta >= q4a_attn_ta) {
                    pf_x_valid_      = false;
                    const size_t need = (size_t) want_ta * row_b;
                    void *       buf  = tc_scratch(l.dev, need);
                    if (buf != nullptr && tc_n_[(size_t) l.dev] >= need) {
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
            if (any_fast_ && q4s_attn_fast_supported(a)) {
                q4s_attn_fast(q, a);
            } else if (kernels2_ && prompt_fast_ && gemm_env() != 1 &&
                       q4s_k2_attn_pf_supported(q, a, &gpu_caps(l.dev))) {
                ++k2_launches_;
                q4s_k2_attn_pf(q, a);
            } else if (prompt_fast_ && gemm_env() != 1 && q4s_xmx_attn_pf_supported(q, a)) {
                q4s_xmx_attn_pf(q, a);
            } else {
                q4s_attn(q, a);
            }
        });
    }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_PLE); q4s_run("ple_gate", [&] { q4s_ple_gate(q, a); });
    }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_PLE); q4s_run("ple_conv", [&] { q4s_ple_conv(q, a); });
    }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_GDN); q4s_run("gdn_conv", [&] { q4s_gdn_conv(q, a); });
    }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_GDN); q4s_run("gdn_prep", [&] { q4s_gdn_prep(q, a); });
    }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override {
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_GDN);
        q4s_run("gdn_scan", [&] {
            if (kernels2_ && prompt_fast_ && gemm_env() != 1 && a.seq.T_cap >= 16 && a.st.win == nullptr &&
                q4s_k2_gdn_wy_supported(q, a, &gpu_caps(l.dev))) {
                pf_x_valid_          = false;
                const q4_gpu_caps & gc   = gpu_caps(l.dev);
                const size_t        need = q4s_k2_gdn_wy_bytes(a, &gc);
                void *              buf  = tc_scratch(l.dev, need);
                if (buf != nullptr && tc_n_[(size_t) l.dev] >= need) {
                    ++k2_launches_;
                    q4s_k2_gdn_wy(q, a, buf, tc_n_[(size_t) l.dev], &gc);
                    return;
                }
            }
            if (prompt_fast_ && a.seq.T_cap > 1 && a.st.win == nullptr && a.S <= 128) {
                q4s_gdn_scan_fast(q, a);
                return;
            }
            q4s_gdn_scan(q, a);
        });
    }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override {
        sycl::queue & q = queue(l); pf_span sp(q, PF_GDN); q4s_run("gdn_wy", [&] { q4s_gdn_wy(q, a); });
    }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override {
        sycl::queue & q = queue(l);
        pf_span       sp(q, PF_GDN);
        q4s_run("gdn_out", [&] {
            if (kernels2_ && prompt_fast_ && q4s_gdn_out_pf_supported(a)) {
                ++k2_launches_;
                q4s_gdn_out_pf(q, a);
                return;
            }
            q4s_gdn_out(q, a);
        });
    }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override {
        q4s_run("decode_rows", [&] { q4s_decode_rows(queue(l), a); });
    }
    void embed(const q4_launch & l, const q4a_head & a) override {
        q4s_run("embed", [&] { q4s_embed(queue(l), a); });
    }
    void mtp_in(const q4_launch & l, const q4a_head & a) override {
        q4s_run("mtp_in", [&] { q4s_mtp_in(queue(l), a); });
    }
    void draft_pick(const q4_launch & l, const q4a_head & a) override {
        q4s_run("draft_pick", [&] { q4s_draft_pick(queue(l), a); });
    }
    bool argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                     int32_t * out_dev) override {
        q4s_run("argmax_rows", [&] { q4s_argmax_rows(queue(l), logits, n_rows, n_vocab, scratch, out_dev); });
        return true;
    }
    void selftest(const q4_launch & l, const q4a_selftest & a) override {
        q4s_run("selftest", [&] { (void) q4s_selftest(queue(l), a); });
    }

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
    bool moe_fast(const q4a_moe & a) const {
        if (!fast_ || (fast_cls_ & q4fast_experts) == 0 || a.T > 8 || a.act == nullptr || a.k_il <= 0) {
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
        return mr || (a.up.type == a.gate.type && q4s_moevf_supported(a.up.type, a.up.row_bytes));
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
        if ((size_t) dev >= q8_.size() || q8_n_[(size_t) dev] < floats) {
            throw q4::error("SYCL backend: the fast GEMV's input scratch was not reserved for " +
                            std::to_string(floats) + " floats");
        }
        return q8_[(size_t) dev];
    }
    // the precision of the fast GEMV's activation codes (q4k_quantf: 1 = int8, 2 = 16-bit); MAYA_Q4_GPU_FASTPREC
    // overrides the per-class choice
    int fast_prec() const {
        const int p = fast_prec_env();
        return p == 1 || p == 2 ? p : (fast_cls_ != 0 && fast_cls_ & prec2_ ? 2 : 1);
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

    // below this prompt size the canonical GEMM wins; MAYA_Q4_GPU_GEMM=f16|mma overrides it
    int                   gemm_mma_min_ = 9;
    bool                  fast_         = false;  // this class's decode GEMV (q4fast_*)
    bool                  any_fast_     = false;  // any class enabled (false under --repeatable)
    bool                  prompt_fast_  = false;  // the prompt-sized GEMMs' fast bodies (set_prompt_fast)
    bool                  kernels2_     = false;  // MAYA_Q4_GPU_KERNELS2 (auto: FITQ only; off for GGUF)
    bool                  k2_ever_on_   = false;  // true if kernels2 was enabled on any step
    uint64_t              k2_launches_      = 0;      // count of kernels2 launches (for GGUF isolation verification)
    uint32_t              fitq_checks_done_ = 0;      // number of devices that ran lazy FITQ kernel checks
    uint32_t              k2_checks_done_   = 0;      // number of devices that ran lazy kernels2 kernel checks
    std::vector<uint8_t>  fitq_checked_;
    std::vector<uint8_t>  k2_checked_;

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
    uint32_t              fast_cls_     = 0;      // the class of the next mm calls (q4fast_*; 0: unknown)
    uint32_t              prec2_       = fast_prec2_env();  // the classes whose fast GEMV runs at prec 2
    // Fast A8 dp4a / INT8 XMX path for FITQ 1.0 (on by default when not --repeatable; 0 forces canonical FP32).
    bool                  fitq_fast_   = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_FITQ_FAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    void * tc_scratch(int dev, size_t bytes) {
        if ((size_t) dev >= tc_.size()) {
            tc_.resize((size_t) dev + 1, nullptr);
            tc_n_.resize((size_t) dev + 1, 0);
        }
        if (tc_n_[(size_t) dev] < bytes) {
            if (tc_[(size_t) dev] != nullptr) {
                release(dev, tc_[(size_t) dev], q4_mem::device);
                tc_[(size_t) dev]   = nullptr;
                tc_n_[(size_t) dev] = 0;
            }
            try {
                tc_[(size_t) dev]   = alloc(dev, bytes, q4_mem::device);
                tc_n_[(size_t) dev] = bytes;
            } catch (...) {
                tc_[(size_t) dev]   = nullptr;
                tc_n_[(size_t) dev] = 0;
            }
        }
        return tc_[(size_t) dev];
    }

    const q4_gpu_caps & gpu_caps(int dev) const {
        static const q4_gpu_caps empty{};
        return (size_t) dev < caps_.size() ? caps_[(size_t) dev] : empty;
    }

    float * fitq_buf(int dev, uint64_t min_floats, uint64_t & out_cap) {  // reserve_fitq took it at creation
        if ((size_t) dev >= fitq_.size() || fitq_n_[(size_t) dev] < min_floats) {
            throw q4::error("SYCL backend: FITQ scratch buffer was not reserved for " + std::to_string(min_floats) +
                            " floats (reserved " +
                            std::to_string((size_t) dev < fitq_n_.size() ? fitq_n_[(size_t) dev] : 0ull) + ")");
        }
        out_cap = fitq_n_[(size_t) dev];
        return fitq_[(size_t) dev];
    }

    std::vector<q4_gpu_caps> caps_;
    std::vector<float *>     q8_;
    std::vector<uint64_t> q8_n_;
    std::vector<float *>  fitq_;
    std::vector<uint64_t> fitq_n_;
    std::vector<void *>           tc_;
    std::vector<size_t>           tc_n_;
    std::vector<const uint8_t *>  bp4_head_dptr_;
    std::vector<int32_t>          bp4_head_n_out_;
    std::vector<float>            bp4_head_max_lo_n2_;
    std::vector<void *>           bp4_ctrl_;
    bool                          head_argmax_   = false;
    bool                          pf_x_valid_    = false;
    int                   pf_x_dev_   = -1;
    const float *         pf_x_ptr_   = nullptr;
    const int32_t *       pf_x_cols_  = nullptr;
    int32_t               pf_x_T_     = 0;
    int32_t               pf_x_nin_      = 0;
    int32_t               pf_x_ldx_      = 0;
    int32_t               pf_n_exp_hint_ = 0;
};

}  // namespace

namespace q4 {

std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt) {
    return std::unique_ptr<q4_dev_ops>(new q4s_ops(opt.devices));
}

std::vector<q4_dev_info> probe_gpu_devices() {
    std::vector<q4_dev_info> out;
    try {
        auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
        int  idx  = 0;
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

std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt) {
    return make_dev_backend(m, opt, make_gpu_dev_ops(opt));
}

}  // namespace q4
