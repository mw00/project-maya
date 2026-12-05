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
#include "../gpu/q4k_moe.h"
#include "../gpu/q4k_norm.h"
#include "../gpu/q4k_ple.h"
#include "../gpu/q4k_qsa.h"
#include "../q4_dev_forward.h"
#include "q4s_ctx.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// G9's and G0's SYCL launchers (sycl/q4s_gdn.cpp, sycl/q4s_selftest.cpp; no header declares them)
void        q4s_gdn_conv(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_prep(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_scan(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_wy(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_out(sycl::queue & q, const q4a_gdn & a);
void        q4s_gdn_check(sycl::queue & q);
sycl::event q4s_selftest(sycl::queue & q, const q4a_selftest & a);

namespace {

// ================================================================================================================
// the fallback kernels (q4a_fb, q4_dev_forward.h; the bodies in gpu/q4k_fb.h): the grid is sized for seq.T_cap, as
// in gpu/q4g_backend.cu, so a captured step replays it on a device that offers graphs

template <int OP> class q4s_k_fb_elem;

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
#undef Q4FB_CK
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

// ================================================================================================================
// the ops object

class q4s_ops final : public q4s_ops_base, public q4_dev_fb {
  public:
    explicit q4s_ops(const std::vector<int> & devices) : q4s_ops_base(devices) {
        for (int d = 0; d < n_devices(); ++d) {
            sycl::queue & q = queue(q4_launch{d, q4_queue_compute});
            q4s_run("kernel checks", [&] {
                q4s_gemv_check(q);
                q4s_gemv_fast_check(q);
                q4s_norm_check(q);
                q4s_elem_check(q);
                q4s_gdn_check(q);
                q4s_hc_check(q);
                q4s_ple_check(q);
                q4s_moe_check(q);
                q4s_attn_check(q);
                q4s_qsa_check(q);
                q4s_decode_check(q);
                q4s_fb_check(q);
            });
        }
    }
    ~q4s_ops() override {
        for (size_t d = 0; d < q8_.size(); ++d) {
            try {
                release((int) d, q8_[d], q4_mem::device);
            } catch (...) {
            }
        }
    }

    void set_fast(bool on) override { fast_ = on; }
    void set_prompt_fast(bool on) override { prompt_fast_ = on; }
    void set_fast_class(uint32_t cls) override { fast_cls_ = cls; }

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

    void fb(const q4_launch & l, const q4a_fb & a) override {
        q4s_run("fallback", [&] { q4s_fb_launch(queue(l), a); });
    }

    void mm(const q4_launch & l, const q4a_mm & a) override {
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        sycl::queue & q = queue(l);
        // a prompt (T > 8) of a type G4's GEMM takes: the canonical GEMM (bit for bit the GEMV's column). The F16
        // and matrix-unit bodies are the A/B (MAYA_Q4_GPU_GEMM=f16|mma) and are chosen only when forced
        const int gemm_k = gemm_env();
        if (gemm_k != 4 && a.T > 8 && a.cols == nullptr && a.tiles == nullptr && q4s_gemm_supported(a.w.type)) {
            q4s_run("mm", [&] {
                if (gemm_k == 2) {
                    q4s_gemm_f16(q, a);
                } else if (gemm_k == 3) {
                    q4s_gemm_mma(q, a);
                } else {
                    q4s_gemm(q, a);
                }
            });
            return;
        }
        // a grouped launch (tiles): the prefill MoE's expert blocks (4.7), the canonical grouped GEMM (bit for bit
        // the per-slot path)
        if (a.tiles != nullptr && a.cols != nullptr && q4s_gemm_supported(a.w.type)) {
            q4s_run("mm", [&] { q4s_gemm(q, a); });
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
    void quant_q8(const q4_launch & l, const q4a_mm & a) override {
        q4s_run("quant_q8", [&] { q4s_quant_q8(queue(l), a); });
    }
    void norm(const q4_launch & l, const q4a_norm & a) override {
        q4s_run("norm", [&] { q4s_norm(queue(l), a); });
    }
    void rope(const q4_launch & l, const q4a_rope & a) override {
        q4s_run("rope", [&] { q4s_rope(queue(l), a); });
    }
    void elem(const q4_launch & l, const q4a_elem & a) override {
        q4s_run("elem", [&] { q4s_elem(queue(l), a); });
    }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override {
        q4s_run("hc_up_mix", [&] { q4s_hc_up_mix(queue(l), a.mix); });
    }
    void hc_combine(const q4_launch & l, const q4a_hc & a) override {
        q4s_run("hc_combine", [&] { q4s_hc_combine(queue(l), a.combine); });
    }
    void router(const q4_launch & l, const q4a_router & a) override {
        q4s_run("router", [&] { q4s_router(queue(l), a); });
    }
    // the prefill dispatch (4.7): the router's counts, the experts' prefix sums and tiles, the slot lists
    void moe_count(const q4_launch & l, const q4a_moe & a) override {
        q4s_run("moe_count", [&] { q4s_moe_count(queue(l), a); });
    }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override {
        q4s_run("moe_scan", [&] { q4s_moe_scan(queue(l), a); });
    }
    void moe_fill(const q4_launch & l, const q4a_moe & a) override {
        q4s_run("moe_fill", [&] { q4s_moe_fill(queue(l), a); });
    }
    // the routed experts: at T <= 8 the fast family where the mask's class lets it through and the shapes fit (one
    // launch per pass, the k_il slots looped inside the work-group), else G7's canonical kernels (bit for bit)
    void moe_up(const q4_launch & l, const q4a_moe & a) override {
        sycl::queue & q = queue(l);
        q4s_run("moe_up", [&] {
            if (!moe_fast(a)) {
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

    void moe_down(const q4_launch & l, const q4a_moe & a) override {
        sycl::queue & q = queue(l);
        q4s_run("moe_down", [&] {
            if (!moe_fast(a)) {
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
        q4s_run("attn_prep", [&] { q4s_attn_prep(queue(l), a); });
    }
    void qsa_pool(const q4_launch & l, const q4a_qsa & a) override {
        q4s_run("qsa_pool", [&] { q4s_qsa_pool(queue(l), a.pool, a.pools_cap); });
    }
    void qsa_score(const q4_launch & l, const q4a_qsa & a) override {
        q4s_run("qsa_score", [&] { q4s_qsa_select(queue(l), a.sel, a.max_pools); });
    }
    void attn(const q4_launch & l, const q4a_attn & a) override {
        q4s_run("attn", [&] { q4s_attn(queue(l), a); });
    }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override {
        q4s_run("ple_gate", [&] { q4s_ple_gate(queue(l), a); });
    }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override {
        q4s_run("ple_conv", [&] { q4s_ple_conv(queue(l), a); });
    }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override {
        q4s_run("gdn_conv", [&] { q4s_gdn_conv(queue(l), a); });
    }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override {
        q4s_run("gdn_prep", [&] { q4s_gdn_prep(queue(l), a); });
    }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override {
        q4s_run("gdn_scan", [&] { q4s_gdn_scan(queue(l), a); });
    }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override {
        q4s_run("gdn_wy", [&] { q4s_gdn_wy(queue(l), a); });
    }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override {
        q4s_run("gdn_out", [&] { q4s_gdn_out(queue(l), a); });
    }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override {
        q4s_run("decode_rows", [&] { q4s_decode_rows(queue(l), a); });
    }
    void selftest(const q4_launch & l, const q4a_selftest & a) override {
        q4s_run("selftest", [&] { (void) q4s_selftest(queue(l), a); });
    }

    // the families whose packages have not landed (the schedule runs the fallbacks above instead)
#define Q4S_NOT_BUILT(name, arg, pkg) \
    void name(const q4_launch &, const arg &) override { not_built(#name, pkg); }
    Q4S_NOT_BUILT(qsa_topk, q4a_qsa, "G8 (qsa_score runs the top-k)")
    Q4S_NOT_BUILT(attn_merge, q4a_attn, "G8 (attn runs the merge)")
    Q4S_NOT_BUILT(embed, q4a_head, "G11")
    Q4S_NOT_BUILT(mtp_in, q4a_head, "G11")
    Q4S_NOT_BUILT(draft_pick, q4a_head, "G11")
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

    bool                  fast_        = false;  // this class's decode GEMV (q4fast_*)
    bool                  prompt_fast_ = false;  // the prompt-sized GEMMs' fast bodies (set_prompt_fast)
    uint32_t              fast_cls_    = 0;      // the class of the next mm calls (q4fast_*; 0: unknown)
    uint32_t              prec2_       = fast_prec2_env();  // the classes whose fast GEMV runs at prec 2
    std::vector<float *>  q8_;
    std::vector<uint64_t> q8_n_;
};

}  // namespace

namespace q4 {

std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt) {
    return std::unique_ptr<q4_dev_ops>(new q4s_ops(opt.devices));
}

std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt) {
    return make_dev_backend(m, opt, make_gpu_dev_ops(opt));
}

}  // namespace q4
