// Project Maya - qwen4moe
//
// q4_dev_forward.cpp - the schedule of one GPU step (docs/qwen4moe/GPU_DESIGN.md 4.13), written once against
// q4_dev_ops (and, for the families whose packages have not landed, G12's fallback kernels of q4_dev_forward.h).
// The order is the reference's trunk (q4_ref.cpp trunk_ubatch): embedding rows and hc copies; per layer the PLE
// layer, the attention mixer, the GDN or attention block, the combine, the FFN mixer, the MoE block, the combine;
// then the head on the step's out rows.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the qwen4exp graph (qwen4exp.cpp:478-587). The code
// here is written for this engine.

#include "q4_dev_forward.h"
#include "q4_dev_lane.h"
#include "q4_dev_tp.h"
#include "q4_exact.h"
#include "q4_exl3.h"
#include "q4_quant.h"
#include "q4_route.h"
#include "q4_threads.h"

#include "q4_ablate_capture.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_moe_exl3.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4a_ple.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_mm_multi.h"
#include "q4_dev_tiers.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4a_ple.h"
#include "q4_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using q4::error;

// the scratch buffers, in q4_fwd::buf order
enum : int {
    B_RES, B_CUR, B_BLK, B_INJ, B_INJ2, B_XN, B_LO, B_GATE,                    // trunk, HC
    B_QF, B_Q, B_K, B_V, B_ATT, B_KRAW, B_QI, B_SCORE, B_PART,                  // attention, QSA (B_GATE: the gate)
    B_QKVZ, B_BA, B_X, B_BETA, B_G, B_O, B_Y,                                   // GDN
    B_RL, B_XS, B_GU, B_ACT, B_DOWN, B_SHGU, B_SHACT, B_SH, B_SG,               // MoE (B_XS, B_GU unused)
    B_PKEY, B_PVAL, B_PKEYN, B_PQ, B_PGATE, B_PGATED, B_PNORM,                  // PLE
    B_HIN, B_CAT, B_HD,                                                         // MTP: h rows, [e; h], draft h
    B_N
};

uint32_t kpool_pad(uint32_t n_pool) {  // the reference's padded pool count (llama.cpp's one-sequence layout)
    const uint32_t p = ((n_pool + 1 + 63) / 64) * 64;
    return std::max<uint32_t>(64u, p);
}

// The batched prompt path of the MoE (see moe()): q4_fwd::prefill (-1: on with the fast paths, and off with
// --repeatable, which leaves f.fast 0 and so keeps the canonical per-slot path).
bool prefill_on(const q4_fwd & f) { return f.prefill < 0 ? f.fast != 0 : f.prefill != 0; }

struct dims {
    int64_t E, hc, D, nq_max, nkv_max, hd, ih, idim, cd, vd, Hv, ne, k0, nff_max, nsh, lo_max, kp, npad;
    int64_t max_pools, n_top_max, n_ctx;  // QSA: pools of a full context, pools picked per input at most
};

dims dims_of(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx) {
    dims d{};
    d.E    = hp.n_embd;
    d.hc   = hp.hc_mult;
    d.D    = hp.hc_dim();
    d.hd   = hp.head_dim;
    d.ih   = hp.indexer_n_head;
    d.idim = hp.indexer_head_size;
    d.cd   = hp.gdn_conv_dim();
    d.vd   = hp.gdn_value_dim();
    d.Hv   = hp.ssm_dt_rank;
    d.ne   = hp.n_expert;
    d.k0   = hp.n_expert_used.empty() ? 0 : hp.n_expert_used[0];
    d.nsh  = hp.n_ff_shexp;
    d.kp   = hp.kpool;
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        d.nq_max  = std::max<int64_t>(d.nq_max, hp.n_embd_q(il));
        d.nkv_max = std::max<int64_t>(d.nkv_max, hp.n_embd_kv(il));
        d.nff_max = std::max<int64_t>(d.nff_max, hp.n_ff_exp[il]);
    }
    d.lo_max = std::max<int64_t>(hp.hc_low_rank, 1) + d.hc;  // the down rows (and the inject rows of a merged one)
    d.npad   = d.kp > 0 ? kpool_pad((uint32_t) (n_ctx / d.kp)) : 0;
    d.n_ctx  = n_ctx;
    if (d.kp > 0) {
        d.max_pools = n_ctx / d.kp;
        d.n_top_max = q4a_qsa_n_top((int32_t) d.max_pools, (int32_t) hp.indexer_top_k, (int32_t) d.kp);
    }
    (void) T_cap;
    return d;
}

// a 2-D view of expert e of a 3-D expert descriptor (TP host mirror, or expert table via tiers, or contiguous stride)
q4_wdesc expert_view(const q4_fwd & f, int il, int which, const q4_wdesc & w, int64_t e) {
    q4_wdesc v = w;
    if (w.experts != nullptr) {
        if (f.tp_exps != nullptr && il >= 0 && (size_t) il < f.tp_exps->down.size()) {
            const auto & vec = which == 0   ? f.tp_exps->gate[(size_t) il]
                               : which == 1 ? f.tp_exps->up[(size_t) il]
                               : which == 2 ? f.tp_exps->gate_up[(size_t) il]
                                            : f.tp_exps->down[(size_t) il];
            v.data           = vec[(size_t) e];
            v.experts        = nullptr;
        } else {
            if (f.tiers == nullptr) {
                throw error("GPU backend: an expert table without its tiers");
            }
            v.data    = f.tiers->expert(w.experts, e);
            v.experts = nullptr;
        }
    } else {
        v.data = w.data + (uint64_t) e * w.expert_stride;
    }
    if (w.suh != nullptr) {  // EXL3: expert e's sign-scale vectors
        v.suh = w.suh + (uint64_t) e * (uint64_t) w.n_in;
        v.svh = w.svh + (uint64_t) e * (uint64_t) w.n_out;
    }
    v.expert_stride = 0;
    return v;
}
struct runner {
    q4_fwd &            f;
    const q4_step &     st;
    const q4::hparams & hp;
    dims                d;
    int64_t             T;
    bool                pending_combine = false;
    bool                pre_normed      = false;
    int                 inj_cur         = 0;

    float * B(int i) const { return f.buf[(size_t) i]; }
    float * inj_buf(int which) const { return B(which == 0 ? B_INJ : B_INJ2); }
    bool    is_batched() const { return !f.b_slot.empty(); }
    const q4w_views & views() const { return f.dev_ov != nullptr ? *f.dev_ov : f.plan->dev; }

    // ---- the refusal direction (q4_fwd::ablate) and the fitting read-out (q4_ablate_capture.h)
    bool               capturing = false;  // this ablating step reads the plain model out (MAYA_ABLATE_CAPTURE)
    bool               cap_res   = false;  // ... the streams' means (MAYA_ABLATE_CAPTURE_MODE=res), not the writes
    std::vector<float> cap_row   = {};

    // one record: the device row `row` (d.E floats) of this step's last input. The destination is pageable, so the
    // copy is synchronous on every backend (q4_dev_ops::copy) and the records follow the layers in running order.
    void capture_row(const float * row) {
        cap_row.resize((size_t) d.E);
        f.ops->copy(f.L, cap_row.data(), row, (size_t) d.E * sizeof(float));
        q4::ablate_capture_record(T, cap_row.data(), d.E);
    }

    // after the attention / GDN block and after the MoE block, while B_BLK holds the write the combine reads next:
    // the record of the write (capture), or its projection (ablate, a layer whose scale is not 0), or nothing at all
    void ablate_write(uint32_t il) {
        if (!f.ablate) {
            return;
        }
        if (capturing) {
            if (!cap_res) {
                capture_row(B(B_BLK) + (T - 1) * d.E);
            }
            return;
        }
        if (f.abl_dir == nullptr || il >= f.abl_scale.size() || f.abl_scale[il] == 0.0f) {
            return;
        }
        q4a_steer a{};
        a.y     = B(B_BLK);
        a.ldy   = (int32_t) d.E;
        a.rows  = (int32_t) T;
        a.n     = (int32_t) d.E;
        a.dir   = f.abl_dir + (int64_t) il * d.E;
        a.scale = f.abl_scale[il];
        f.ops->steer(f.L, a);
    }

    // capture, res mode: the mean of the hc streams of B_RES (q4fb_tap) into B_CUR, which the mixer that follows
    // writes before anything reads it, and its last row out
    void ablate_res() {
        if (!capturing || !cap_res) {
            return;
        }
        q4a_fb tp = fb0(q4fb_tap);
        tp.n      = (int32_t) d.E;
        tp.a      = B(B_RES);
        tp.y      = B(B_CUR);
        tp.alpha  = 1.0f / (float) d.hc;
        f.fb->fb(f.L, tp);
        capture_row(B(B_CUR) + (T - 1) * d.E);
    }

    void mm(const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y, int64_t ldy, int32_t epi = 0,
            float alpha = 1.0f, int32_t n_lo = 0, float * y2 = nullptr, int64_t ldy2 = 0,
            const int32_t * cols = nullptr, uint32_t cls = 0, const uint8_t * w_hi = nullptr) {
        mm_on(f.L, w, x, ldx, Tn, y, ldy, epi, alpha, n_lo, y2, ldy2, cols, cls, w_hi);
    }

    static bool exl3_fast_mat_ok(const q4_wdesc & w) {
        return w.data != nullptr && w.suh != nullptr && w.svh != nullptr && w.experts == nullptr &&
               w.expert_stride == 0 && q4::is_exl3_type(w.type) && q4::exl3_bits(w.type) <= 8 && w.cb == 2 &&
               w.n_in > 0 && (w.n_in & 127) == 0 && w.n_out > 0 && (w.n_out & 127) == 0;
    }

    static bool exl3_fast_batch_ok(const q4_wdesc * ws, const int32_t * ldys, int n_mat, int64_t ldx) {
        if ((ldx & 3) != 0 || n_mat <= 0) {
            return false;
        }
        for (int i = 0; i < n_mat; ++i) {
            if (!exl3_fast_mat_ok(ws[i]) || (ldys[i] & 3) != 0 || ws[i].type != ws[0].type ||
                ws[i].n_in != ws[0].n_in) {
                return false;
            }
        }
        return true;
    }

    // the same on another device's queue (a helper device's experts)
    void mm_on(const q4_launch & l, const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y,
               int64_t ldy, int32_t epi = 0, float alpha = 1.0f, int32_t n_lo = 0, float * y2 = nullptr,
               int64_t ldy2 = 0, const int32_t * cols = nullptr, uint32_t cls = 0, const uint8_t * w_hi = nullptr) {
        f.fb->set_fast_class(cls);
        f.fb->set_fast((f.fast & cls) != 0);
        if (w.data == nullptr) {
            throw error("GPU backend: a weight the step needs is not on the device");
        }
        if (f.exl3_fast && epi == 0 && cols == nullptr && w_hi == nullptr && y2 == nullptr &&
            exl3_fast_mat_ok(w) && (ldx & 3) == 0 && (ldy & 3) == 0) {
            const int32_t ldy32 = (int32_t) ldy;
            f.ops->exl3_mm_multi(l, x, (int32_t) ldx, (int32_t) Tn, &w, &y, &ldy32, 1);
            return;
        }
        q4a_mm a{};
        a.w     = w;
        a.x     = x;
        a.ldx   = (int32_t) ldx;
        a.y     = y;
        a.ldy   = (int32_t) ldy;
        a.T     = (int32_t) Tn;
        a.alpha = alpha;
        a.epi   = epi;
        a.n_lo  = n_lo;
        a.y2    = y2;
        a.ldy2  = (int32_t) ldy2;
        a.cols  = cols;
        a.w_hi  = w_hi;
        f.ops->mm(l, a);
    }

    // a plain projection of weight class cls (q4fast_*)
    void mmc(uint32_t cls, const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y, int64_t ldy) {
        mm(w, x, ldx, Tn, y, ldy, 0, 1.0f, 0, nullptr, 0, nullptr, cls);
    }

    q4a_mm mka(const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y, int64_t ldy) const {
        if (w.data == nullptr) {
            throw error("GPU backend: a weight the step needs is not on the device");
        }
        q4a_mm a{};
        a.w   = w;
        a.x   = x;
        a.ldx = (int32_t) ldx;
        a.y   = y;
        a.ldy = (int32_t) ldy;
        a.T   = (int32_t) Tn;
        return a;
    }

    void mm_multi(uint32_t cls, const q4a_mm * a, int n) {
        f.fb->set_fast_class(cls);
        f.fb->set_fast((f.fast & cls) != 0);
        q4_dev_mm_multi(*f.ops, f.L, a, n);
    }

    void norm(const float * x, int64_t ldx, float * y, int64_t ldy, int64_t rows, int64_t n, const q4w_vec & w,
              int32_t groups, const float * rope = nullptr, int32_t rope_rows_per = 1) {
        q4a_norm a{};
        a.x        = x;
        a.ldx      = (int32_t) ldx;
        a.y        = y;
        a.ldy      = (int32_t) ldy;
        a.rows     = (int32_t) rows;
        a.n        = (int32_t) n;
        a.eps      = hp.f_norm_rms_eps;
        a.w        = w.data;
        a.w_groups = groups;
        if (rope != nullptr) {
            a.rope          = rope;
            a.rope_ld       = (int32_t) hp.n_rot;
            a.rope_rows_per = rope_rows_per;
            a.n_rot         = (int32_t) hp.n_rot;
        }
        // A verify window must use the same reduction as a single decoded token.
        // Keep the token's HC streams together when their combined row count would
        // otherwise cross the fast norm's eight-row dispatch threshold.
        if ((st.flags & q4_step_win_rows) != 0 && rows > 8 && d.hc <= 8 &&
            rows % d.hc == 0 && (groups == 1 || groups == d.hc) && rope == nullptr) {
            a.rows = (int32_t) d.hc;
            for (int64_t r = 0; r < rows; r += d.hc) {
                a.x = x + r * ldx;
                a.y = y + r * ldy;
                f.ops->norm(f.L, a);
            }
            return;
        }
        f.ops->norm(f.L, a);
    }

    void elem(int32_t op, const float * a, int64_t lda, const float * b, int64_t ldb, float * y, int64_t ldy,
              int64_t rows, int64_t n) {
        elem_on(f.L, op, a, lda, b, ldb, y, ldy, rows, n);
    }

    void elem_on(const q4_launch & l, int32_t op, const float * a, int64_t lda, const float * b, int64_t ldb, float * y,
                 int64_t ldy, int64_t rows, int64_t n) {
        q4a_elem e{};
        e.op   = op;
        e.a    = a;
        e.lda  = (int32_t) lda;
        e.b    = b;
        e.ldb  = (int32_t) ldb;
        e.y    = y;
        e.ldy  = (int32_t) ldy;
        e.rows = (int32_t) rows;
        e.n    = (int32_t) n;
        f.ops->elem(l, e);
    }

    q4a_fb fb0(int32_t op) const {
        q4a_fb a{};
        a.op  = op;
        a.seq = seq();
        a.hc  = (int32_t) d.hc;
        return a;
    }

    // the step's live sizes, read from the device record; the grids are sized for this step's T (a captured step is
    // replayed only with the same T)
    q4a_seq seq() const {
        q4a_seq q{};
        q.step  = reinterpret_cast<const q4_step *>(f.rec);
        q.rec   = f.rec;
        q.T_cap = (int32_t) T;
        return q;
    }

    void cell_pos() {  // the step's cells' positions into the slot's row of the table (the dense mask reads them)
        q4a_fb c = fb0(q4fb_cell_pos);
        c.yi     = f.cell_pos;
        c.n_ctx  = f.n_ctx;
        f.fb->fb(f.L, c);
    }

    q4a_state state_at(uint64_t off, bool save_win = false) const {
        q4a_state s{};
        s.base       = f.state;
        s.slot_bytes = f.sl->slot_bytes;
        s.off        = off;
        if (save_win && f.win != nullptr && (st.flags & q4_step_window) != 0 && T > 1) {
            s.win = f.win;
        }
        return s;
    }

    // the whole-cell raw keys of one QSA layer (state_io): the same addressing as the state block's pool, with the
    // row index the cell (q4a_common.h q4a_pool_raw_key). Null when the backend keeps none.
    q4a_state kraw_at(int il) const {
        q4a_state s{};
        if (f.kraw == nullptr || f.kraw_off.empty() || f.kraw_off[(size_t) il] == q4_none) {
            return s;
        }
        s.base       = f.kraw;
        s.slot_bytes = f.kraw_slot;
        s.off        = f.kraw_off[(size_t) il];
        return s;
    }

    q4a_kv kv_of(int il) const {
        q4a_kv k{};
        k.pages      = f.pages;
        k.page_bytes = f.kl->page_bytes;
        k.page_cells = f.kl->page_cells;
        k.page_tab   = f.page_tab;
        k.max_pages  = f.max_pages;
        k.k_off      = f.kl->k_off[(size_t) il];
        k.v_off      = f.kl->v_off[(size_t) il];
        k.kp_off     = f.kl->kp_off.empty() ? 0 : f.kl->kp_off[(size_t) il];
        k.kv_type    = f.kl->kv_type;
        k.nkv        = (int32_t) hp.n_head_kv[(size_t) il];
        k.hd         = (int32_t) hp.head_dim;
        k.cell_pos   = f.cell_pos;
        k.n_ctx      = f.n_ctx;
        k.pages_ram  = f.pages_ram;
        k.vram_pages = f.vram_pages;
        return k;
    }

    int32_t groups_of(const q4w_vec & w) const { return w.n >= d.hc * d.E ? (int32_t) d.hc : 1; }

    // the stream mixer (q4_ref.cpp hc_mix): grouped norm, low-rank down (+ inject), up, sigmoid-gated stream mean
    void hc_mix(float * res, int64_t Tn, const q4w_vec & nw, const q4_wdesc & down, const q4_wdesc & up,
                const q4_wdesc & inj, const q4_wdesc & di, int32_t di_lo, float * mixed, bool want_inj,
                bool normed = false) {
        if (!normed && f.hc_fused && q4_hc_site_fusable(down, up, inj, di, di_lo, d.hc, d.E)) {
            const bool fold = pending_combine && Tn == T;
            if (pending_combine && !fold) {
                flush_combine();
            }
            pending_combine = false;
            const int prev_inj = inj_cur;
            if (want_inj) {
                inj_cur ^= 1;
            }
            const int32_t n_lo = di.data != nullptr ? di_lo : down.n_out;
            q4a_hc_fused  a{};
            a.res        = res;
            a.y_prev     = fold ? B(B_BLK) : nullptr;
            a.inj_prev   = fold ? inj_buf(prev_inj) : nullptr;
            a.norm_w     = nw.data;
            a.w_groups   = groups_of(nw);
            a.down       = reinterpret_cast<const uint16_t *>(di.data != nullptr ? di.data : down.data);
            a.inj_w      = (di.data == nullptr && want_inj && inj.data != nullptr)
                               ? reinterpret_cast<const uint16_t *>(inj.data)
                               : nullptr;
            a.up_t       = reinterpret_cast<const uint16_t *>(up.data);
            a.dots       = B(B_GATE);
            a.inject     = want_inj ? inj_buf(inj_cur) : nullptr;
            a.mixed      = mixed;
            a.eps        = hp.f_norm_rms_eps;
            a.T          = (int32_t) Tn;
            a.n_embd     = (int32_t) d.E;
            a.n_rank     = n_lo;
            a.has_inj    = (want_inj && (di.data != nullptr || inj.data != nullptr)) ? 1 : 0;
            a.fold_apply = fold ? 1 : 0;
            a.down_rows  = di.data != nullptr ? di.n_out : down.n_out;
            a.is_i8      = ((di.data != nullptr ? di.hc_i8 : down.hc_i8) && up.hc_i8 &&
                            (a.inj_w == nullptr || inj.hc_i8))
                               ? 1
                               : 0;
            f.ops->hc_fused(f.L, a);
            return;
        }
        flush_combine();
        float * const inject = want_inj ? inj_buf(inj_cur) : nullptr;
        const float   inv_hc = 1.0f / (float) d.hc;
        const int64_t n_lo   = di.data != nullptr ? (int64_t) di_lo : (int64_t) down.n_out;
        if (n_lo > std::max<int64_t>(d.lo_max, 64)) {  // before any launch writes B_LO
            throw error("GPU backend: an HC down projection of " + std::to_string(n_lo) + " rows exceeds its buffer");
        }
        if (!normed) {
            norm(res, d.E, B(B_XN), d.E, Tn * d.hc, d.E, nw, groups_of(nw));
        }
        // down and inject of one input in one launch when they have one type and width (the backend's split rows)
        const bool split = di.data == nullptr && inj.data != nullptr && inject != nullptr && f.ops->mm_split_built() &&
                           (f.fast & q4fast_hc) == 0 && inj.type == down.type && inj.n_in == down.n_in &&
                           inj.row_bytes == down.row_bytes && inj.experts == nullptr && down.experts == nullptr &&
                           inj.expert_stride == 0 && down.expert_stride == 0 && down.suh == nullptr &&
                           inj.n_out == d.hc;
        if (di.data != nullptr) {
            mm(di, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo, inject, d.hc, nullptr,
               q4fast_hc);
        } else if (split) {
            q4_wdesc both = down;
            both.n_out    = down.n_out + inj.n_out;
            mm(both, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo, inject, d.hc,
               nullptr, 0, inj.data);
        } else {
            mm(down, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo, nullptr, 0, nullptr,
               q4fast_hc);
        }
        q4a_hc h{};  // G6: the gate rows of w_up against lo, then the sigmoid-gated stream mean, in one kernel
        h.mix.w_up   = up;
        h.mix.xn     = B(B_XN);
        h.mix.ldx    = (int32_t) d.D;
        h.mix.lo     = B(B_LO);
        h.mix.ldl    = (int32_t) n_lo;
        h.mix.mixed  = mixed;
        h.mix.ldm    = (int32_t) d.E;
        h.mix.T      = (int32_t) Tn;
        h.mix.hc     = (int32_t) d.hc;
        h.mix.n_embd = (int32_t) d.E;
        f.ops->hc_up_mix(f.L, h);
        if (di.data == nullptr && inj.data != nullptr && inject != nullptr && !split) {
            mm(inj, B(B_XN), d.D, Tn, inject, d.hc, q4_epi_scale, inv_hc, 0, nullptr, 0, nullptr, q4fast_hc);
        }
    }

    void hc_combine() {  // G6
        q4a_hc h{};
        h.combine.res    = B(B_RES);
        h.combine.ldr    = (int32_t) d.D;
        h.combine.blk    = B(B_BLK);
        h.combine.ldb    = (int32_t) d.E;
        h.combine.inject = inj_buf(inj_cur);
        h.combine.T      = (int32_t) T;
        h.combine.hc     = (int32_t) d.hc;
        h.combine.n_embd = (int32_t) d.E;
        f.ops->hc_combine(f.L, h);
    }

    void hc_combine_norm(const q4w_vec & nw) {
        q4a_hc_combine c{};
        c.res    = B(B_RES);
        c.ldr    = (int32_t) d.D;
        c.blk    = B(B_BLK);
        c.ldb    = (int32_t) d.E;
        c.inject = inj_buf(inj_cur);
        c.T      = (int32_t) T;
        c.hc     = (int32_t) d.hc;
        c.n_embd = (int32_t) d.E;
        q4a_norm n{};
        n.x        = B(B_RES);
        n.ldx      = (int32_t) d.E;
        n.y        = B(B_XN);
        n.ldy      = (int32_t) d.E;
        n.rows     = (int32_t) (T * d.hc);
        n.n        = (int32_t) d.E;
        n.w        = nw.data;
        n.w_groups = groups_of(nw);
        n.eps      = hp.f_norm_rms_eps;
        q4_dev_hc_combine_norm(*f.ops, f.L, c, n);
    }

    void defer_combine() {
        if (f.hc_fused) {
            pending_combine = true;
        } else {
            hc_combine();
        }
    }

    void flush_combine() {
        if (pending_combine) {
            pending_combine = false;
            hc_combine();
        }
    }

    // ---- PLE (q4_ref.cpp ple_layer)
    void ple(const q4w_layer & L) {
        const float * emb = reinterpret_cast<const float *>(f.rec + st.off_ple);
        q4a_mm pk[2] = {mka(L.ple_key, emb, d.E, T, B(B_PKEY), d.D), mka(L.ple_value, emb, d.E, T, B(B_PVAL), d.E)};
        mm_multi(q4fast_ple, pk, 2);
        norm(B(B_PKEY), d.E, B(B_PKEYN), d.E, T * d.hc, d.E, L.ple_norm_key, groups_of(L.ple_norm_key));
        norm(B(B_RES), d.E, B(B_PQ), d.E, T * d.hc, d.E, L.ple_norm_query, groups_of(L.ple_norm_query));
        q4a_ple p{};  // G10: the gate, the gated value and its grouped norm; the conv, the residual add, the history
        p.seq        = seq();
        p.st         = state_at(f.sl->ple_hist, true);
        p.keyn       = B(B_PKEYN);
        p.query      = B(B_PQ);
        p.value      = B(B_PVAL);
        p.norm_w     = L.ple_norm_conv.data;
        p.conv_w     = L.ple_conv1d.data;
        p.gate       = B(B_PGATE);
        p.gated      = B(B_PGATED);
        p.normalized = B(B_PNORM);
        p.conv       = B(B_PKEY);  // (the key rows are done once keyn is made)
        p.res        = B(B_RES);
        p.n_embd     = (int32_t) d.E;
        p.hc         = (int32_t) d.hc;
        p.kern       = (int32_t) hp.ple_conv_kernel;
        p.ngram      = (int32_t) hp.ple_ngram_size;
        p.hist       = (int32_t) hp.ple_hist();
        p.eps        = hp.f_norm_rms_eps;
        if (f.v_ready && !is_batched() && T >= 2 && T <= 8 && f.v_ple_hist != nullptr) {
            p.hist_snaps = f.v_ple_hist;
        }
        f.ops->ple_gate(f.L, p);
        if (!is_batched()) {
            f.ops->ple_conv(f.L, p);
        } else {
            for (int64_t t = 0; t < T; ++t) {
                q4a_ple pt    = p;
                pt.seq.step   = f.b_step(t);
                pt.seq.T_cap  = 1;
                pt.normalized = B(B_PNORM) + t * d.D;
                pt.gated      = B(B_PGATED) + t * d.D;
                pt.res        = B(B_RES) + t * d.D;
                pt.conv       = B(B_PKEY);
                f.ops->ple_conv(f.L, pt);
            }
        }
    }

    // ---- gated DeltaNet (G9's kernels; q4_ref.cpp gdn_layer)
    void gdn(int il, const q4w_layer & L) {
        const int64_t ldq = d.cd + d.vd, ldb = 2 * d.Hv;
        if (L.qkvz.data != nullptr) {
            mmc(q4fast_gdn, L.qkvz, B(B_CUR), d.E, T, B(B_QKVZ), ldq);
        } else {
            const q4_wdesc ws[2]   = {L.qkv, L.z};
            float *        ys[2]   = {B(B_QKVZ), B(B_QKVZ) + d.cd};
            const int32_t  ldys[2] = {(int32_t) ldq, (int32_t) ldq};
            if (f.exl3_fast && exl3_fast_batch_ok(ws, ldys, 2, d.E)) {
                f.ops->exl3_mm_multi(f.L, B(B_CUR), (int32_t) d.E, (int32_t) T, ws, ys, ldys, 2);
            } else {
                mmc(q4fast_gdn, L.qkv, B(B_CUR), d.E, T, B(B_QKVZ), ldq);
                mmc(q4fast_gdn, L.z, B(B_CUR), d.E, T, B(B_QKVZ) + d.cd, ldq);
            }
        }
        const bool batched  = is_batched();
        const bool ba_ok    = L.ba.data == nullptr && L.beta.data != nullptr && L.alpha.data != nullptr &&
                              (L.beta.type == q4::T_F16 || L.beta.type == q4::T_F32) && L.alpha.type == L.beta.type &&
                              L.beta.n_in == d.E && L.beta.n_out == d.Hv && L.alpha.n_in == d.E &&
                              L.alpha.n_out == d.Hv;
        const bool use_fast = f.gdn_fast && (st.flags & q4_step_window) == 0 && (batched || (T >= 1 && T <= 8)) &&
                              ba_ok && hp.ssm_d_state == 128 && hp.ssm_d_conv >= 1 && hp.ssm_d_conv <= 8 &&
                              (d.E & 7) == 0;
        if (!use_fast) {
            if (L.ba.data != nullptr) {
                mmc(q4fast_gdn, L.ba, B(B_CUR), d.E, T, B(B_BA), ldb);
            } else if (T >= 128 && f.exl3_fast && (L.beta.type == q4::T_F16 || L.beta.type == q4::T_F32) &&
                       L.alpha.type == L.beta.type) {
                q4a_mm ba[2] = {mka(L.beta, B(B_CUR), d.E, T, B(B_BA), ldb),
                                mka(L.alpha, B(B_CUR), d.E, T, B(B_BA) + d.Hv, ldb)};
                mm_multi(q4fast_hc, ba, 2);
            } else {
                mmc(q4fast_gdn, L.beta, B(B_CUR), d.E, T, B(B_BA), ldb);
                mmc(q4fast_gdn, L.alpha, B(B_CUR), d.E, T, B(B_BA) + d.Hv, ldb);
            }
        }
        q4a_gdn g{};
        g.seq = seq();
        g.st  = state_at(f.sl->conv[(size_t) il], true);
        g.ssm_off   = f.sl->ssm[(size_t) il];
        g.Hk        = (int32_t) hp.ssm_n_group;
        g.Hv        = (int32_t) hp.ssm_dt_rank;
        g.S         = (int32_t) hp.ssm_d_state;
        g.dc        = (int32_t) hp.ssm_d_conv;
        g.eps       = hp.f_norm_rms_eps;
        g.qkv       = B(B_QKVZ);
        g.ld_qkv    = (int32_t) ldq;
        g.z         = B(B_QKVZ) + d.cd;
        g.ld_z      = (int32_t) ldq;
        g.b         = B(B_BA);
        g.ld_b      = (int32_t) ldb;
        g.al        = B(B_BA) + d.Hv;
        g.ld_al     = (int32_t) ldb;
        g.conv_w    = L.conv1d.data;
        g.dt        = L.dt.data;
        g.a         = L.a.data;
        g.norm_w    = L.ssm_norm.data;
        g.x         = B(B_X);
        g.x_raw     = nullptr;
        g.beta      = B(B_BETA);
        g.g         = B(B_G);
        g.o         = B(B_O);
        g.y         = B(B_Y);
        g.ld_y      = (int32_t) d.vd;
        g.wy        = nullptr;
        g.wy_floats = 0;
        if (!batched) {
            if (use_fast) {
                if (f.v_ready && T >= 2 && T <= 8 && (size_t) il < f.v_gdn_x.size() && f.v_gdn_x[(size_t) il] != nullptr) {
                    g.x          = f.v_gdn_x[(size_t) il];
                    g.beta       = f.v_gdn_beta[(size_t) il];
                    g.g          = f.v_gdn_g[(size_t) il];
                    g.conv_snaps = f.v_gdn_conv[(size_t) il];
                }
                q4a_gdn_fast gf{};
                gf.g         = g;
                gf.x_in      = B(B_CUR);
                gf.ld_x      = (int32_t) d.E;
                gf.n_embd    = (int32_t) d.E;
                gf.beta_w    = L.beta.data;
                gf.alpha_w   = L.alpha.data;
                gf.ba_is_f32 = L.beta.type == q4::T_F32 ? 1 : 0;
                f.ops->gdn_fast(f.L, gf);
            } else if (!q4_dev_gdn_step_t1(*f.ops, f.L, g)) {
                if (T > 8 && f.gdn_fast && (st.flags & q4_step_window) == 0 &&
                    g.S == 128 && g.dc == 4 && g.Hv <= 128 && g.x_raw == nullptr && g.st.win == nullptr) {
                    g.fuse_out = 1u;
                    f.ops->gdn_scan(f.L, g);
                } else {
                    f.ops->gdn_conv(f.L, g);
                    f.ops->gdn_prep(f.L, g);
                    if (T <= 8 && f.gdn_fast && (st.flags & q4_step_window) == 0 && hp.ssm_d_state == 128 &&
                        std::getenv("MAYA_Q4_NO_GDN_SCAN_FAST") == nullptr) {
                        f.ops->gdn_scan_fast(f.L, g);
                    } else {
                        f.ops->gdn_scan(f.L, g);
                    }
                    f.ops->gdn_out(f.L, g);
                }
            }
        } else {
            for (int64_t t = 0; t < T; ++t) {
                q4a_gdn gt    = g;
                gt.seq.step   = f.b_step(t);
                gt.seq.T_cap  = 1;
                gt.qkv        = B(B_QKVZ) + t * ldq;
                gt.z          = B(B_QKVZ) + d.cd + t * ldq;
                gt.b          = B(B_BA) + t * ldb;
                gt.al         = B(B_BA) + d.Hv + t * ldb;
                gt.y          = B(B_Y) + t * d.vd;
                if (use_fast) {
                    q4a_gdn_fast gf{};
                    gf.g         = gt;
                    gf.x_in      = B(B_CUR) + t * d.E;
                    gf.ld_x      = (int32_t) d.E;
                    gf.n_embd    = (int32_t) d.E;
                    gf.beta_w    = L.beta.data;
                    gf.alpha_w   = L.alpha.data;
                    gf.ba_is_f32 = L.beta.type == q4::T_F32 ? 1 : 0;
                    f.ops->gdn_fast(f.L, gf);
                } else {
                    f.ops->gdn_conv(f.L, gt);
                    f.ops->gdn_prep(f.L, gt);
                    f.ops->gdn_scan(f.L, gt);
                    f.ops->gdn_out(f.L, gt);
                }
            }
        }
        mmc(q4fast_gdn, L.ssm_out, B(B_Y), d.vd, T, B(B_BLK), d.E);
    }

    // ---- attention, dense or QSA (q4_ref.cpp attn_layer), on the device (G8): the projections; the prep (q and k
    // normed and rotated, the gate, K and V into the pages, the indexer queries); for QSA the pools the step completes
    // and the unfinished block, then the scores and the top-k; the attention over the kept cells times the gate
    void attn(int il, const q4w_layer & L) {
        const int64_t nh = hp.n_head[(size_t) il], nkvh = hp.n_head_kv[(size_t) il], hd = d.hd;
        const int64_t nq = nh * hd, nkv = nkvh * hd;
        const q4a_kv kv        = kv_of(il);
        const bool   batched   = is_batched();
        const bool   fast_attn =
            T <= 8 && f.attn_fast && hd == 256 && nh % nkvh == 0 && (nh / nkvh) <= 8 && (!L.qsa || f.dev_nsel != nullptr);
        const int32_t max_top = d.kp > 0 ? (int32_t) (hp.indexer_top_k / d.kp) : 0;
        const bool    need_iq =
            L.qsa && (!fast_attn || batched || (st.flags & q4_step_repeatable) != 0 || st.n_pools > max_top);
        bool fused_qkv = false;
        bool fused_qsa = !L.qsa;
        if (f.exl3_fast) {
            if (need_iq) {
                const q4_wdesc ws[5]   = {L.wq, L.wk, L.wv, L.idx_q, L.idx_k};
                float *        ys[5]   = {B(B_QF), B(B_K), B(B_V), B(B_QI), B(B_KRAW)};
                const int32_t  ldys[5] = {(int32_t) (2 * nq), (int32_t) nkv, (int32_t) nkv,
                                          (int32_t) (d.ih * d.idim), (int32_t) d.idim};
                if (exl3_fast_batch_ok(ws, ldys, 5, d.E)) {
                    f.ops->exl3_mm_multi(f.L, B(B_CUR), (int32_t) d.E, (int32_t) T, ws, ys, ldys, 5);
                    fused_qkv = true;
                    fused_qsa = true;
                }
            }
            if (!fused_qkv) {
                const q4_wdesc ws[3]   = {L.wq, L.wk, L.wv};
                float *        ys[3]   = {B(B_QF), B(B_K), B(B_V)};
                const int32_t  ldys[3] = {(int32_t) (2 * nq), (int32_t) nkv, (int32_t) nkv};
                if (exl3_fast_batch_ok(ws, ldys, 3, d.E)) {
                    f.ops->exl3_mm_multi(f.L, B(B_CUR), (int32_t) d.E, (int32_t) T, ws, ys, ldys, 3);
                    fused_qkv = true;
                }
            }
            if (!fused_qsa) {
                if (need_iq) {
                    const q4_wdesc ws[2]   = {L.idx_k, L.idx_q};
                    float *        ys[2]   = {B(B_KRAW), B(B_QI)};
                    const int32_t  ldys[2] = {(int32_t) d.idim, (int32_t) (d.ih * d.idim)};
                    if (exl3_fast_batch_ok(ws, ldys, 2, d.E)) {
                        f.ops->exl3_mm_multi(f.L, B(B_CUR), (int32_t) d.E, (int32_t) T, ws, ys, ldys, 2);
                        fused_qsa = true;
                    }
                } else {
                    const q4_wdesc ws[1]   = {L.idx_k};
                    float *        ys[1]   = {B(B_KRAW)};
                    const int32_t  ldys[1] = {(int32_t) d.idim};
                    if (exl3_fast_batch_ok(ws, ldys, 1, d.E)) {
                        f.ops->exl3_mm_multi(f.L, B(B_CUR), (int32_t) d.E, (int32_t) T, ws, ys, ldys, 1);
                        fused_qsa = true;
                    }
                }
            }
        }
        const bool pf_attn_ok = false;
        if (pf_attn_ok) {
            if (!fused_qkv) {
                mm(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq);
                mm(L.wk, B(B_CUR), d.E, T, B(B_K), nkv);
                mm(L.wv, B(B_CUR), d.E, T, B(B_V), nkv);
                if (L.qsa) {
                    mm(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
                    mm(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim);
                }
            }
            float * const gate_buf = B(B_GATE);
            q4a_attn_prep ap{};
            ap.seq.step  = reinterpret_cast<const q4_step *>(f.rec);
            ap.seq.rec   = f.rec;
            ap.seq.T_cap = (int32_t) T;
            ap.kv        = kv;
            ap.qg        = B(B_QF);
            ap.ldqg      = (int32_t) (2 * nq);
            ap.k         = B(B_K);
            ap.ldk       = (int32_t) nkv;
            ap.v         = B(B_V);
            ap.ldv       = (int32_t) nkv;
            ap.q_norm    = L.q_norm.data;
            ap.k_norm    = L.k_norm.data;
            ap.q         = B(B_Q);
            ap.gate      = gate_buf;
            ap.nh        = (int32_t) nh;
            ap.n_rot     = (int32_t) hp.n_rot;
            ap.eps       = hp.f_norm_rms_eps;
            if (L.qsa) {
                ap.iq      = B(B_QI);
                ap.ldiq    = (int32_t) (d.ih * d.idim);
                ap.iq_norm = L.idx_q_norm.data;
                ap.iq_out  = B(B_QI);
                ap.ih      = (int32_t) d.ih;
                ap.idim    = (int32_t) d.idim;
            }
            f.ops->attn_prep_v2(f.L, ap);
            if (L.qsa) {
                q4a_qsa_pool qp{};
                qp.seq                  = ap.seq;
                qp.kv                   = kv;
                qp.st                   = state_at(f.sl->pool[(size_t) il]);
                qp.ka                   = kraw_at(il);
                qp.kraw                 = B(B_KRAW);
                qp.ldk                  = (int32_t) d.idim;
                qp.k_norm               = L.idx_k_norm.data;
                qp.kp                   = (int32_t) d.kp;
                qp.idim                 = (int32_t) d.idim;
                qp.n_rot                = (int32_t) hp.n_rot;
                qp.eps                  = hp.f_norm_rms_eps;
                const int32_t pools_cap = (int32_t) ((T + d.kp - 1) / d.kp);
                f.ops->qsa_pool_v2(f.L, qp, pools_cap);
            }
            q4a_attn aa{};
            aa.seq         = ap.seq;
            aa.kv          = kv;
            aa.kv.cell_pos = nullptr;
            aa.q           = B(B_Q);
            aa.gate  = gate_buf;
            aa.nh    = (int32_t) nh;
            aa.scale = 1.0f / std::sqrt((float) hd);
            aa.out   = B(B_ATT);
            f.ops->attn_prefill(f.L, aa);
            mm(L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
            return;
        }
        if (fast_attn) {
            if (!fused_qkv) {
                mm(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq);
                mm(L.wk, B(B_CUR), d.E, T, B(B_K), nkv);
                mm(L.wv, B(B_CUR), d.E, T, B(B_V), nkv);
            }
            if (!fused_qsa) {
                if (need_iq) {
                    q4a_mm iq[2] = {mka(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim),
                                    mka(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim)};
                    mm_multi(q4fast_qsa, iq, 2);
                } else {
                    mm(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
                }
            }
            // B_GATE holds T * max(D, nq_max) >= T * nq floats: use it for the gate.
            float * const gate_buf = B(B_GATE);
            if (!batched) {
                q4a_attn_prep ap{};
                ap.seq.step  = reinterpret_cast<const q4_step *>(f.rec);
                ap.seq.rec   = f.rec;
                ap.seq.T_cap = (int32_t) T;
                ap.kv        = kv;
                ap.qg        = B(B_QF);
                ap.ldqg      = (int32_t) (2 * nq);
                ap.k         = B(B_K);
                ap.ldk       = (int32_t) nkv;
                ap.v         = B(B_V);
                ap.ldv       = (int32_t) nkv;
                ap.q_norm    = L.q_norm.data;
                ap.k_norm    = L.k_norm.data;
                ap.q         = B(B_Q);
                ap.gate      = gate_buf;
                ap.nh        = (int32_t) nh;
                ap.n_rot     = (int32_t) hp.n_rot;
                ap.eps       = hp.f_norm_rms_eps;
                if (need_iq) {
                    ap.iq      = B(B_QI);
                    ap.ldiq    = (int32_t) (d.ih * d.idim);
                    ap.iq_norm = L.idx_q_norm.data;
                    ap.iq_out  = B(B_QI);
                    ap.ih      = (int32_t) d.ih;
                    ap.idim    = (int32_t) d.idim;
                }
                f.ops->attn_prep_v2(f.L, ap);

                q4a_attn aa{};
                aa.seq.step  = reinterpret_cast<const q4_step *>(f.rec);
                aa.seq.rec   = f.rec;
                aa.seq.T_cap = (int32_t) T;
                aa.kv        = kv;
                aa.q         = B(B_Q);
                aa.gate      = gate_buf;
                aa.nh        = (int32_t) nh;
                aa.scale     = 1.0f / std::sqrt((float) hd);
                aa.ns_max    = T <= 8 ? 16 : 4;
                aa.out       = B(B_ATT);
                if (L.qsa) {
                    q4a_qsa_pool qp{};
                    qp.seq    = ap.seq;
                    qp.kv     = kv;
                    qp.st     = state_at(f.sl->pool[(size_t) il]);
                    qp.ka     = kraw_at(il);
                    qp.kraw   = B(B_KRAW);
                    qp.ldk    = (int32_t) d.idim;
                    qp.k_norm = L.idx_k_norm.data;
                    qp.kp     = (int32_t) d.kp;
                    qp.idim   = (int32_t) d.idim;
                    qp.n_rot  = (int32_t) hp.n_rot;
                    qp.eps    = hp.f_norm_rms_eps;
                    const int32_t pools_cap = (int32_t) ((T + d.kp - 1) / d.kp);
                    f.ops->qsa_pool_v2(f.L, qp, pools_cap);

                    const int32_t max_top = (int32_t) (hp.indexer_top_k / d.kp);
                    if (st.n_pools > max_top) {
                        const int32_t ctx_pools = (int32_t) (f.n_ctx / d.kp);
                        int32_t       mp        = 1024;
                        while (mp < st.n_pools && mp < ctx_pools) {
                            mp <<= 1;
                        }
                        if (mp > ctx_pools) {
                            mp = ctx_pools;
                        }
                        int32_t * dpick = f.dev_i32 + (int64_t) f.T_cap * d.k0;
                        q4a_qsa_sel qs{};
                        qs.seq      = ap.seq;
                        qs.kv       = kv;
                        qs.iq       = B(B_QI);
                        qs.ih       = (int32_t) d.ih;
                        qs.idim     = (int32_t) d.idim;
                        qs.kp       = (int32_t) d.kp;
                        qs.top_k    = (int32_t) hp.indexer_top_k;
                        qs.wgt      = 1.0f / std::sqrt((float) d.idim);
                        qs.score    = B(B_SCORE);
                        qs.ld_score = (int32_t) d.npad;
                        qs.pools    = dpick;
                        qs.ld_pools = max_top;
                        qs.n_sel    = f.dev_nsel;
                        f.ops->qsa_select_v2(f.L, qs, mp, (int32_t) std::min<int64_t>(T, q4a_attn_ta));
                        aa.kp       = (int32_t) d.kp;
                        aa.pools    = dpick;
                        aa.ld_pools = max_top;
                        aa.n_sel    = f.dev_nsel;
                    }
                }
                f.ops->attn_fast(f.L, aa);
            } else {
                for (int64_t t = 0; t < T; ++t) {
                    q4a_attn_prep ap{};
                    ap.seq.step  = f.b_step(t);
                    ap.seq.rec   = f.rec;
                    ap.seq.T_cap = 1;
                    ap.kv        = kv;
                    ap.qg        = B(B_QF) + t * (2 * nq);
                    ap.ldqg      = (int32_t) (2 * nq);
                    ap.k         = B(B_K) + t * nkv;
                    ap.ldk       = (int32_t) nkv;
                    ap.v         = B(B_V) + t * nkv;
                    ap.ldv       = (int32_t) nkv;
                    ap.q_norm    = L.q_norm.data;
                    ap.k_norm    = L.k_norm.data;
                    ap.q         = B(B_Q);
                    ap.gate      = gate_buf;
                    ap.nh        = (int32_t) nh;
                    ap.n_rot     = (int32_t) hp.n_rot;
                    ap.eps       = hp.f_norm_rms_eps;
                    if (L.qsa) {
                        ap.iq      = B(B_QI) + t * (d.ih * d.idim);
                        ap.ldiq    = (int32_t) (d.ih * d.idim);
                        ap.iq_norm = L.idx_q_norm.data;
                        ap.iq_out  = B(B_QI) + t * (d.ih * d.idim);
                        ap.ih      = (int32_t) d.ih;
                        ap.idim    = (int32_t) d.idim;
                    }
                    f.ops->attn_prep_v2(f.L, ap);

                    q4a_attn aa{};
                    aa.seq    = ap.seq;
                    aa.kv     = kv;
                    aa.q      = B(B_Q);
                    aa.gate   = gate_buf;
                    aa.nh     = (int32_t) nh;
                    aa.scale  = 1.0f / std::sqrt((float) hd);
                    aa.ns_max = 16;
                    aa.out    = B(B_ATT) + t * nq;
                    if (L.qsa) {
                        q4a_qsa_pool qp{};
                        qp.seq    = ap.seq;
                        qp.kv     = kv;
                        qp.st     = state_at(f.sl->pool[(size_t) il]);
                        qp.ka     = kraw_at(il);
                        qp.kraw   = B(B_KRAW) + t * d.idim;
                        qp.ldk    = (int32_t) d.idim;
                        qp.k_norm = L.idx_k_norm.data;
                        qp.kp     = (int32_t) d.kp;
                        qp.idim   = (int32_t) d.idim;
                        qp.n_rot  = (int32_t) hp.n_rot;
                        qp.eps    = hp.f_norm_rms_eps;
                        f.ops->qsa_pool_v2(f.L, qp, 1);

                        const int32_t np_t    = f.b_n_pools[(size_t) t];
                        const int32_t max_top = (int32_t) (hp.indexer_top_k / d.kp);
                        if (np_t > max_top) {
                            const int32_t ctx_pools = (int32_t) (f.n_ctx / d.kp);
                            int32_t       mp        = 1024;
                            while (mp < np_t && mp < ctx_pools) {
                                mp <<= 1;
                            }
                            if (mp > ctx_pools) {
                                mp = ctx_pools;
                            }
                            int32_t * dpick = f.dev_i32 + (int64_t) f.T_cap * d.k0;
                            q4a_qsa_sel qs{};
                            qs.seq      = ap.seq;
                            qs.kv       = kv;
                            qs.iq       = B(B_QI) + t * (d.ih * d.idim);
                            qs.ih       = (int32_t) d.ih;
                            qs.idim     = (int32_t) d.idim;
                            qs.kp       = (int32_t) d.kp;
                            qs.top_k    = (int32_t) hp.indexer_top_k;
                            qs.wgt      = 1.0f / std::sqrt((float) d.idim);
                            qs.score    = B(B_SCORE);
                            qs.ld_score = (int32_t) d.npad;
                            qs.pools    = dpick;
                            qs.ld_pools = max_top;
                            qs.n_sel    = f.dev_nsel;
                            f.ops->qsa_select_v2(f.L, qs, mp, 1);
                            aa.kp       = (int32_t) d.kp;
                            aa.pools    = dpick;
                            aa.ld_pools = max_top;
                            aa.n_sel    = f.dev_nsel;
                        }
                    }
                    f.ops->attn_fast(f.L, aa);
                }
            }
            mm(L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
            return;
        }
        if (!fused_qsa) {
            q4a_mm iq[2] = {mka(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim),
                            mka(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim)};
            mm_multi(q4fast_qsa, iq, 2);
        }
        if (!fused_qkv) {
            q4a_mm qkv[3] = {mka(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq), mka(L.wk, B(B_CUR), d.E, T, B(B_K), nkv),
                             mka(L.wv, B(B_CUR), d.E, T, B(B_V), nkv)};
            mm_multi(q4fast_attn, qkv, 3);
        }
        int32_t * const pools = f.dev_i32 + (int64_t) f.T_cap * d.k0;
        int32_t * const n_sel = pools + (int64_t) f.T_cap * d.n_top_max;
        if (!batched) {
            const q4a_seq q = seq();
            q4a_attn_prep p{};
            p.seq    = q;
            p.kv     = kv;
            p.qg     = B(B_QF);
            p.ldqg   = (int32_t) (2 * nq);
            p.k      = B(B_K);
            p.ldk    = (int32_t) nkv;
            p.v      = B(B_V);
            p.ldv    = (int32_t) nkv;
            p.q_norm = L.q_norm.data;
            p.k_norm = L.k_norm.data;
            p.q      = B(B_Q);
            p.gate   = B(B_GATE);
            p.nh     = (int32_t) nh;
            p.n_rot  = (int32_t) hp.n_rot;
            p.eps    = hp.f_norm_rms_eps;
            if (L.qsa) {
                p.iq      = B(B_QI);
                p.ldiq    = (int32_t) (d.ih * d.idim);
                p.iq_norm = L.idx_q_norm.data;
                p.iq_out  = B(B_QI);
                p.ih      = (int32_t) d.ih;
                p.idim    = (int32_t) d.idim;
            }
            f.ops->attn_prep(f.L, p);
            if (L.qsa) {
                q4a_qsa s{};
                s.pool.seq     = q;
                s.pool.kv      = kv;
                s.pool.st      = state_at(f.sl->pool[(size_t) il]);
                s.pool.ka      = kraw_at(il);
                s.pool.kraw    = B(B_KRAW);
                s.pool.ldk     = (int32_t) d.idim;
                s.pool.k_norm  = L.idx_k_norm.data;
                s.pool.kp      = (int32_t) d.kp;
                s.pool.idim    = (int32_t) d.idim;
                s.pool.n_rot   = (int32_t) hp.n_rot;
                s.pool.eps     = hp.f_norm_rms_eps;
                s.pools_cap    = f.lay->pools_cap;
                s.sel.seq      = q;
                s.sel.kv       = kv;
                s.sel.iq       = B(B_QI);
                s.sel.ih       = (int32_t) d.ih;
                s.sel.idim     = (int32_t) d.idim;
                s.sel.kp       = (int32_t) d.kp;
                s.sel.top_k    = (int32_t) hp.indexer_top_k;
                s.sel.wgt      = 1.0f / std::sqrt((float) d.idim);
                s.sel.score    = B(B_SCORE);
                s.sel.ld_score = (int32_t) d.npad;
                s.sel.pools    = pools;
                s.sel.ld_pools = (int32_t) d.n_top_max;
                s.sel.n_sel    = n_sel;
                s.max_pools    = (int32_t) d.max_pools;
                f.ops->qsa_pool(f.L, s);
                f.ops->qsa_score(f.L, s);
            }
            q4a_attn a{};
            a.seq            = q;
            a.kv             = kv;
            a.q              = B(B_Q);
            a.gate           = B(B_GATE);
            a.nh             = (int32_t) nh;
            a.scale          = 1.0f / std::sqrt((float) hd);
            int64_t kept_max = d.n_ctx;
            if (L.qsa) {
                a.kp       = (int32_t) d.kp;
                a.pools    = pools;
                a.ld_pools = (int32_t) d.n_top_max;
                a.n_sel    = n_sel;
                kept_max   = std::min<int64_t>(kept_max, d.n_top_max * d.kp + d.kp - 1);
            }
            a.ns_max  = q4a_attn_ns((int32_t) kept_max);
            a.part    = B(B_PART);
            a.out     = B(B_ATT);
            a.pregate = nullptr;
            f.ops->attn(f.L, a);
        } else {
            for (int64_t t = 0; t < T; ++t) {
                q4a_seq qt{};
                qt.step  = f.b_step(t);
                qt.rec   = f.rec;
                qt.T_cap = 1;
                q4a_attn_prep p{};
                p.seq    = qt;
                p.kv     = kv;
                p.qg     = B(B_QF) + t * (2 * nq);
                p.ldqg   = (int32_t) (2 * nq);
                p.k      = B(B_K) + t * nkv;
                p.ldk    = (int32_t) nkv;
                p.v      = B(B_V) + t * nkv;
                p.ldv    = (int32_t) nkv;
                p.q_norm = L.q_norm.data;
                p.k_norm = L.k_norm.data;
                p.q      = B(B_Q);
                p.gate   = B(B_GATE);
                p.nh     = (int32_t) nh;
                p.n_rot  = (int32_t) hp.n_rot;
                p.eps    = hp.f_norm_rms_eps;
                if (L.qsa) {
                    p.iq      = B(B_QI) + t * (d.ih * d.idim);
                    p.ldiq    = (int32_t) (d.ih * d.idim);
                    p.iq_norm = L.idx_q_norm.data;
                    p.iq_out  = B(B_QI) + t * (d.ih * d.idim);
                    p.ih      = (int32_t) d.ih;
                    p.idim    = (int32_t) d.idim;
                }
                f.ops->attn_prep(f.L, p);
                if (L.qsa) {
                    q4a_qsa s{};
                    s.pool.seq     = qt;
                    s.pool.kv      = kv;
                    s.pool.st      = state_at(f.sl->pool[(size_t) il]);
                    s.pool.ka      = kraw_at(il);
                    s.pool.kraw    = B(B_KRAW) + t * d.idim;
                    s.pool.ldk     = (int32_t) d.idim;
                    s.pool.k_norm  = L.idx_k_norm.data;
                    s.pool.kp      = (int32_t) d.kp;
                    s.pool.idim    = (int32_t) d.idim;
                    s.pool.n_rot   = (int32_t) hp.n_rot;
                    s.pool.eps     = hp.f_norm_rms_eps;
                    s.pools_cap    = 1;
                    s.sel.seq      = qt;
                    s.sel.kv       = kv;
                    s.sel.iq       = B(B_QI) + t * (d.ih * d.idim);
                    s.sel.ih       = (int32_t) d.ih;
                    s.sel.idim     = (int32_t) d.idim;
                    s.sel.kp       = (int32_t) d.kp;
                    s.sel.top_k    = (int32_t) hp.indexer_top_k;
                    s.sel.wgt      = 1.0f / std::sqrt((float) d.idim);
                    s.sel.score    = B(B_SCORE);
                    s.sel.ld_score = (int32_t) d.npad;
                    s.sel.pools    = pools;
                    s.sel.ld_pools = (int32_t) d.n_top_max;
                    s.sel.n_sel    = n_sel;
                    s.max_pools    = (int32_t) d.max_pools;
                    f.ops->qsa_pool(f.L, s);
                    f.ops->qsa_score(f.L, s);
                }
                q4a_attn a{};
                a.seq            = qt;
                a.kv             = kv;
                a.q              = B(B_Q);
                a.gate           = B(B_GATE);
                a.nh             = (int32_t) nh;
                a.scale          = 1.0f / std::sqrt((float) hd);
                int64_t kept_max = d.n_ctx;
                if (L.qsa) {
                    a.kp       = (int32_t) d.kp;
                    a.pools    = pools;
                    a.ld_pools = (int32_t) d.n_top_max;
                    a.n_sel    = n_sel;
                    kept_max   = std::min<int64_t>(kept_max, d.n_top_max * d.kp + d.kp - 1);
                }
                a.ns_max  = q4a_attn_ns((int32_t) kept_max);
                a.part    = B(B_PART);
                a.out     = B(B_ATT) + t * nq;
                a.pregate = nullptr;
                f.ops->attn(f.L, a);
            }
        }
        mmc(q4fast_attn, L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
    }

    // ---- MoE (q4_ref.cpp ffn_layer): the router's logits are read back, the routing runs on the host
    // the routed experts of a step of at most 64 slots, routed on the device (gpu/q4k_route.h): the router writes the
    // experts, the weights, the slot lists and each device's table of its experts; a helper gets the slot lists, its
    // table and the input rows in one copy and returns its expert rows in another; the grouped EXL3 products read
    // their counts from the router. The same bits as moe_host (test_route).
    void moe_dev(int il, const q4w_layer & L, int64_t ne, int64_t k0, int64_t nff) {
        const int32_t S = (int32_t) (T * k0), Z = (int32_t) std::min<int64_t>(ne, T * k0);
        const auto    rx = [](const q4_wdesc & w) {
            q4a_route_x x;
            x.data   = w.data;
            x.table  = w.experts;
            x.stride = w.expert_stride;
            x.suh    = w.suh;
            x.svh    = w.svh;
            x.n_in   = w.n_in;
            x.n_out  = w.n_out;
            return x;
        };
        const bool helped = f.dev_loc != nullptr && (size_t) il < f.helper_layer.size() && f.helper_layer[(size_t) il];
        q4a_route  ra{};
        ra.logits = B(B_RL);
        ra.ld     = (int32_t) ne;
        ra.T      = (int32_t) T;
        ra.ne     = (int32_t) ne;
        ra.k0     = (int32_t) k0;
        ra.sel    = f.dev_sel;
        ra.wts    = f.dev_f32;
        ra.cols   = f.dev_i32;
        ra.counts = f.dev_counts != nullptr ? f.dev_counts + (size_t) il * (size_t) ne : nullptr;
        ra.loc    = helped ? f.dev_loc + (size_t) il * (size_t) ne : nullptr;
        ra.Z      = Z;
        ra.n_tabs = helped ? 1 + (int32_t) f.helpers.size() : 1;
        q4a_route_t & t0 = ra.tabs[0];
        t0.dev  = 0;
        t0.gate = rx(L.gate_exps);
        t0.up   = rx(L.up_exps);
        t0.down = rx(L.down_exps);
        t0.cols = f.dev_i32;
        t0.y_gu = B(B_GU);
        t0.y_dn = B(B_DOWN);
        t0.nff  = (int32_t) nff;
        t0.gm   = f.dev_gm;
        t0.gn   = f.dev_gn;
        for (size_t hi = 0; helped && hi < f.helpers.size(); ++hi) {
            const q4_fwd::helper & H  = f.helpers[hi];
            q4a_route_t &          th = ra.tabs[hi + 1];
            const uint8_t * const * a = H.rt_addr + (size_t) il * 3 * (size_t) ne;
            const auto hx = [&](const q4a_route_x & w0, int k, const std::vector<const uint16_t *> & suh,
                                const std::vector<const uint16_t *> & svh) {
                q4a_route_x x = w0;
                x.data        = nullptr;
                x.table       = a + (size_t) k * (size_t) ne;
                x.stride      = 0;
                x.suh         = suh[(size_t) il];
                x.svh         = svh[(size_t) il];
                return x;
            };
            th.dev  = (int32_t) hi + 1;
            th.gate = hx(t0.gate, 0, H.gate_suh, H.gate_svh);
            th.up   = hx(t0.up, 1, H.up_suh, H.up_svh);
            th.down = hx(t0.down, 2, H.down_suh, H.down_svh);
            th.cols = reinterpret_cast<const int32_t *>(H.stage + q4_route_stage_cols);
            th.y_gu = H.s_gu;
            th.y_dn = H.s_down;
            th.nff  = (int32_t) nff;
            th.gm   = reinterpret_cast<q4a_mm_gm *>(H.stage0 + q4_route_stage_gm);
            th.gn   = reinterpret_cast<int32_t *>(H.stage0 + q4_route_stage_gn);
        }
        f.ops->route(f.L, ra);
        q4a_fb g = fb0(q4fb_moe_x);
        g.n      = (int32_t) d.E;
        g.k0     = (int32_t) k0;
        g.k_il   = (int32_t) k0;
        g.a      = B(B_CUR);
        g.y      = B(B_XS);
        f.fb->fb(f.L, g);
        q4a_mm gu{};
        gu.w   = L.gate_exps;
        gu.ldx = (int32_t) d.E;
        gu.ldy = (int32_t) (2 * nff);
        q4a_mm dn{};
        dn.w   = L.down_exps;
        dn.ldx = (int32_t) nff;
        dn.ldy = (int32_t) d.E;
        // the helpers' experts first (their work runs beside device 0's)
        for (size_t hi = 0; helped && hi < f.helpers.size(); ++hi) {
            q4_fwd::helper & H = f.helpers[hi];
            f.ops->copy(f.L, H.stage0 + q4_route_stage_cols, f.dev_i32, (size_t) S * sizeof(int32_t));
            f.ops->copy(f.L, H.stage0 + q4_route_stage_cur, B(B_CUR), (size_t) (T * d.E) * sizeof(float));
            // over from device 0's copy queue (without peer access the runtime stages it through host memory, which
            // the compute queue need not wait for)
            const q4_launch lcp{ f.L.dev, q4_queue_copy };
            const int       ev = f.ops->event_record(f.L);
            f.ops->event_wait(lcp, ev);
            f.ops->event_free(ev);
            f.ops->copy_peer_on(lcp, H.L.dev, H.stage, H.stage0,
                                (size_t) (q4_route_stage_cur + (uint64_t) (T * d.E) * sizeof(float)));
            q4a_fb hg   = fb0(q4fb_moe_x);
            hg.seq.step = nullptr;
            hg.T        = (int32_t) T;
            hg.n        = (int32_t) d.E;
            hg.k0       = (int32_t) k0;
            hg.k_il     = (int32_t) k0;
            hg.a        = reinterpret_cast<const float *>(H.stage + q4_route_stage_cur);
            hg.y        = H.s_xs;
            f.fb->fb(H.L, hg);
            q4a_mm_gm *     hgm = reinterpret_cast<q4a_mm_gm *>(H.stage + q4_route_stage_gm);
            const int32_t * hgn = reinterpret_cast<const int32_t *>(H.stage + q4_route_stage_gn);
            q4a_mm          hgu = gu;
            hgu.x               = H.s_xs;
            f.ops->mm_group(H.L, hgu, hgm, 2 * Z, (int32_t) T, hgn);
            elem_on(H.L, q4_elem_swiglu, H.s_gu, 2 * nff, H.s_gu + nff, 2 * nff, H.s_act, nff, S, nff);
            q4a_mm hdn = dn;
            hdn.x      = H.s_act;
            f.ops->mm_group(H.L, hdn, hgm + 2 * Z, Z, (int32_t) T, hgn + 1);
        }
        gu.x = B(B_XS);
        f.ops->mm_group(f.L, gu, f.dev_gm, 2 * Z, (int32_t) T, f.dev_gn);
        elem(q4_elem_swiglu, B(B_GU), 2 * nff, B(B_GU) + nff, 2 * nff, B(B_ACT), nff, S, nff);
        dn.x = B(B_ACT);
        f.ops->mm_group(f.L, dn, f.dev_gm + 2 * Z, Z, (int32_t) T, f.dev_gn + 1);
        // the helpers' rows back (copy_peer makes device 0's queue wait from here: after its own experts) and in
        for (size_t hi = 0; helped && hi < f.helpers.size(); ++hi) {
            const q4_fwd::helper & H = f.helpers[hi];
            f.ops->copy_peer(f.L.dev, f.down_in, H.L.dev, H.s_down, (size_t) S * (size_t) d.E * sizeof(float));
            q4a_route_merge m;
            m.sel = f.dev_sel;
            m.loc = ra.loc;
            m.src = f.down_in;
            m.dst = B(B_DOWN);
            m.n     = (int32_t) d.E;
            m.S     = S;
            m.which = (int32_t) hi + 1;
            f.ops->route_merge(f.L, m);
        }
    }

    // the routed experts after a host routing: the router's logits to the host, q4_route_host, the tiers, the slot
    // lists and the weights back to the device, then the experts (grouped EXL3 or one product each, helpers first)
    void moe_host(int il, const q4w_layer & L, int64_t ne, int64_t k0, int64_t nff) {
        std::vector<float> probs((size_t) (T * ne));
        f.ops->copy(f.L, probs.data(), B(B_RL), probs.size() * sizeof(float));
        std::vector<int32_t> sel;
        std::vector<float>   wts;
        q4_route_host(probs, T, ne, k0, hp, sel, wts);
        // experts a helper device holds (q4_fwd::helper) run there: the tiers prepare device 0's only
        const bool helped = !f.helper_of.empty() && (size_t) il < f.helper_of.size();
        bool       any_h  = false;
        if (helped) {
            for (int32_t e : sel) {
                any_h = any_h || f.helper_of[(size_t) il][(size_t) e] >= 0;
            }
        }
        if (f.tiers != nullptr) {  // routing counts; the drive tier's experts into the ring
            if (any_h) {
                std::vector<int32_t> s0;
                for (int32_t e : sel) {
                    if (f.helper_of[(size_t) il][(size_t) e] < 0) {
                        s0.push_back(e);
                    }
                }
                f.tiers->prepare(f.L, il, s0.data(), (int64_t) s0.size());
            } else {
                f.tiers->prepare(f.L, il, sel.data(), (int64_t) sel.size());
            }
        }
        // slots t*k0 + j grouped by expert
        std::vector<int32_t> cols((size_t) (T * k0)), first((size_t) ne + 1, 0);
        for (int64_t s = 0; s < T * k0; ++s) {
            ++first[(size_t) sel[(size_t) s] + 1];
        }
        for (int64_t e = 0; e < ne; ++e) {
            first[(size_t) e + 1] += first[(size_t) e];
        }
        {
            std::vector<int32_t> at(first.begin(), first.end() - 1);
            for (int64_t s = 0; s < T * k0; ++s) {
                cols[(size_t) at[(size_t) sel[(size_t) s]]++] = (int32_t) s;
            }
        }
        f.ops->copy(f.L, f.dev_i32, cols.data(), cols.size() * sizeof(int32_t));
        f.ops->copy(f.L, f.dev_f32, wts.data(), wts.size() * sizeof(float));
        q4a_fb g = fb0(q4fb_moe_x);
        g.n      = (int32_t) d.E;
        g.k0     = (int32_t) k0;
        g.k_il   = (int32_t) k0;
        g.a      = B(B_CUR);
        g.y      = B(B_XS);
        f.fb->fb(f.L, g);
        const bool merged = L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr;
        // Hybrid CPU expert lane + PCIe split: partition selected non-VRAM, non-helper experts between GPU PCIe
        // (fraction pcie_share) and the host CPU thread pool (remaining 1 - pcie_share), running concurrently with GPU!
        auto on_helper = [&](int64_t e) { return any_h && f.helper_of[(size_t) il][(size_t) e] >= 0; };
        std::vector<uint8_t> on_cpu((size_t) ne, 0);
        std::vector<int64_t> cpu_exps;
        std::vector<float>   h_cur;
        if (f.cpu_pool != nullptr && f.pcie_share < 0.9999f && (size_t) il < f.plan->host.layers.size()) {
            const auto & et = f.plan->host.layers[(size_t) il].expert_tier;
            std::vector<int64_t> ram_exps;
            for (int64_t e = 0; e < ne; ++e) {
                if (first[(size_t) e + 1] > first[(size_t) e] && !on_helper(e) &&
                    (size_t) e < et.size() && et[(size_t) e] != q4w_tier::vram) {
                    ram_exps.push_back(e);
                }
            }
            if (!ram_exps.empty()) {
                const float frac   = std::max(0.0f, std::min(1.0f, f.pcie_share));
                int64_t     n_pcie = (int64_t) std::llround((double) ram_exps.size() * (double) frac);
                n_pcie             = std::max<int64_t>(0, std::min<int64_t>((int64_t) ram_exps.size(), n_pcie));
                for (size_t k = (size_t) n_pcie; k < ram_exps.size(); ++k) {
                    on_cpu[(size_t) ram_exps[k]] = 1;
                    cpu_exps.push_back(ram_exps[k]);
                }
            }
        }
        if (!cpu_exps.empty()) {
            h_cur.resize((size_t) (T * d.E));
            f.ops->copy(f.L, h_cur.data(), B(B_CUR), h_cur.size() * sizeof(float));
        }
        if (any_h) {
            for (size_t hi = 0; hi < f.helpers.size(); ++hi) {
                q4_fwd::helper & H = f.helpers[hi];
                bool            mine = false;
                for (int64_t e = 0; e < ne && !mine; ++e) {
                    mine = first[(size_t) e + 1] > first[(size_t) e] &&
                           f.helper_of[(size_t) il][(size_t) e] == (int8_t) hi;
                }
                if (!mine) {
                    continue;
                }
                f.ops->copy(H.L, H.s_cols, cols.data(), cols.size() * sizeof(int32_t));
                f.ops->copy_peer(H.L.dev, H.s_cur, f.L.dev, B(B_CUR), (size_t) (T * d.E) * sizeof(float));
                q4a_fb hg   = fb0(q4fb_moe_x);
                hg.seq.step = nullptr;
                hg.T        = (int32_t) T;
                hg.n        = (int32_t) d.E;
                hg.k0       = (int32_t) k0;
                hg.k_il     = (int32_t) k0;
                hg.a        = H.s_cur;
                hg.y        = H.s_xs;
                f.fb->fb(H.L, hg);
                // expert e's weights on this helper (the device-0 descriptor with this device's bytes)
                auto view = [&](const q4_wdesc & w, const std::vector<std::vector<const uint8_t *>> & p,
                                const std::vector<const uint16_t *> & suh, const std::vector<const uint16_t *> & svh,
                                int64_t e) {
                    q4_wdesc v      = w;
                    v.data          = p[(size_t) il][(size_t) e];
                    v.experts       = nullptr;
                    v.expert_stride = 0;
                    if (w.suh != nullptr) {
                        v.suh = suh[(size_t) il] + (uint64_t) e * (uint64_t) w.n_in;
                        v.svh = svh[(size_t) il] + (uint64_t) e * (uint64_t) w.n_out;
                    }
                    return v;
                };
                for (int64_t e = 0; e < ne; ++e) {
                    const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                    if (n == 0 || f.helper_of[(size_t) il][(size_t) e] != (int8_t) hi) {
                        continue;
                    }
                    const int32_t * c = H.s_cols + b;
                    if (merged) {
                        mm_on(H.L, view(L.gate_up_exps, H.gate_up, H.gu_suh, H.gu_svh, e), H.s_xs, d.E, n, H.s_gu,
                              2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                    } else {
                        mm_on(H.L, view(L.gate_exps, H.gate, H.gate_suh, H.gate_svh, e), H.s_xs, d.E, n, H.s_gu,
                              2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                        mm_on(H.L, view(L.up_exps, H.up, H.up_suh, H.up_svh, e), H.s_xs, d.E, n, H.s_gu + nff, 2 * nff,
                              0, 1.0f, 0, nullptr, 0, c);
                    }
                }
                elem_on(H.L, q4_elem_swiglu, H.s_gu, 2 * nff, H.s_gu + nff, 2 * nff, H.s_act, nff, T * k0, nff);
                for (int64_t e = 0; e < ne; ++e) {
                    const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                    if (n > 0 && f.helper_of[(size_t) il][(size_t) e] == (int8_t) hi) {
                        mm_on(H.L, view(L.down_exps, H.down, H.down_suh, H.down_svh, e), H.s_act, nff, n, H.s_down,
                              d.E, 0, 1.0f, 0, nullptr, 0, H.s_cols + b);
                    }
                }
            }
        }
        // Tensor Parallel (Expert Parallel when not n_ff-sharded): zero B_DOWN before computing only e % tp_n == tp_rank.
        const bool tp_ff = (size_t) il < f.tp_moe_ff.size() && f.tp_moe_ff[(size_t) il] != 0;
        const bool tp_ep = f.tp_n > 1 && ((uint32_t) il < hp.n_layer || f.tp_mtp) && !tp_ff;
        if (tp_ep) {
            f.ops->fill(f.L, B(B_DOWN), 0, (size_t) (T * k0 * d.E) * sizeof(float));
        }
        auto tp_skip = [&](int64_t e) { return tp_ep && (int) (e % f.tp_n) != f.tp_rank; };
        // EXL3 experts of a step of at most 8 inputs: every expert's gate and up in one grouped product, its down in
        // another (q4_dev_ops::mm_group: each matrix's bits are its own mm's)
        const bool grouped = f.group && f.dev_gm != nullptr && f.ops->mm_group_built() && !merged && T <= 8 &&
                             q4::is_exl3_type(L.gate_exps.type) && L.up_exps.type == L.gate_exps.type &&
                             L.up_exps.cb == L.gate_exps.cb && q4::is_exl3_type(L.down_exps.type);
        if (grouped) {
            std::vector<q4a_mm_gm> gm;
            gm.reserve((size_t) (3 * ne));
            int32_t max_t = 1;
            for (int64_t e = 0; e < ne; ++e) {
                const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                if (n == 0 || on_helper(e) || on_cpu[(size_t) e] || tp_skip(e)) {
                    continue;
                }
                const q4_wdesc g = expert_view(f, il, 0, L.gate_exps, e), u = expert_view(f, il, 1, L.up_exps, e);
                gm.push_back({g.data, g.suh, g.svh, f.dev_i32 + b, B(B_GU), (int32_t) n, 0});
                gm.push_back({u.data, u.suh, u.svh, f.dev_i32 + b, B(B_GU) + nff, (int32_t) n, 0});
                max_t = std::max(max_t, (int32_t) n);
            }
            const size_t n_gu = gm.size();
            for (int64_t e = 0; e < ne; ++e) {
                const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                if (n > 0 && !on_helper(e) && !on_cpu[(size_t) e] && !tp_skip(e)) {
                    const q4_wdesc w = expert_view(f, il, 3, L.down_exps, e);
                    gm.push_back({w.data, w.suh, w.svh, f.dev_i32 + b, B(B_DOWN), (int32_t) n, 0});
                }
            }
            if (!gm.empty()) {
                f.ops->copy(f.L, f.dev_gm, gm.data(), gm.size() * sizeof(q4a_mm_gm));
                q4a_mm gu{};
                gu.w   = L.gate_exps;
                gu.x   = B(B_XS);
                gu.ldx = (int32_t) d.E;
                gu.ldy = (int32_t) (2 * nff);
                f.ops->mm_group(f.L, gu, f.dev_gm, (int32_t) n_gu, max_t);
                elem(q4_elem_swiglu, B(B_GU), 2 * nff, B(B_GU) + nff, 2 * nff, B(B_ACT), nff, T * k0, nff);
                q4a_mm dn{};
                dn.w   = L.down_exps;
                dn.x   = B(B_ACT);
                dn.ldx = (int32_t) nff;
                dn.ldy = (int32_t) d.E;
                f.ops->mm_group(f.L, dn, f.dev_gm + n_gu, (int32_t) (gm.size() - n_gu), max_t);
            }
        }
        for (int64_t e = 0; e < ne && !grouped; ++e) {
            const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
            if (n == 0 || on_helper(e) || on_cpu[(size_t) e] || tp_skip(e)) {
                continue;
            }
            const int32_t * c = f.dev_i32 + b;
            if (merged) {
                mm(expert_view(f, il, 2, L.gate_up_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0,
                   c);
            } else {
                mm(expert_view(f, il, 0, L.gate_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                mm(expert_view(f, il, 1, L.up_exps, e), B(B_XS), d.E, n, B(B_GU) + nff, 2 * nff, 0, 1.0f, 0, nullptr, 0,
                   c);
            }
        }
        if (!grouped) {
            elem(q4_elem_swiglu, B(B_GU), 2 * nff, B(B_GU) + nff, 2 * nff, B(B_ACT), nff, T * k0, nff);
        }
        for (int64_t e = 0; e < ne && !grouped; ++e) {
            const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
            if (n > 0 && !on_helper(e) && !on_cpu[(size_t) e] && !tp_skip(e)) {
                mm(expert_view(f, il, 3, L.down_exps, e), B(B_ACT), nff, n, B(B_DOWN), d.E, 0, 1.0f, 0, nullptr, 0,
                   f.dev_i32 + b);
            }
        }
        // Compute CPU-assigned experts concurrently while GPU executes VRAM + PCIe + helper work above, then upload
        // their tiny [E]-float output rows into B(B_DOWN).
        if (!cpu_exps.empty()) {
            int64_t cpu_slots = 0;
            for (int64_t e : cpu_exps) {
                cpu_slots += first[(size_t) e + 1] - first[(size_t) e];
            }
            std::vector<float>   cx((size_t) (cpu_slots * d.E));
            std::vector<float>   cd((size_t) (cpu_slots * d.E));
            std::vector<int32_t> csl((size_t) cpu_slots);
            int64_t              off = 0;
            struct cspan {
                int64_t e, off, n;
            };
            std::vector<cspan> spans;
            spans.reserve(cpu_exps.size());
            for (int64_t e : cpu_exps) {
                const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                spans.push_back({e, off, n});
                for (int64_t r = 0; r < n; ++r) {
                    const int32_t sl = cols[(size_t) (b + r)];
                    const int64_t t  = sl / k0;
                    csl[(size_t) (off + r)] = sl;
                    std::copy(h_cur.data() + t * d.E, h_cur.data() + (t + 1) * d.E, cx.data() + (off + r) * d.E);
                }
                off += n;
            }
            const q4::layer_tensors & mL = f.m->w().layers[(size_t) il];
            if (!merged && q4::is_exl3_type(L.gate_exps.type) && q4::is_exl3_type(L.up_exps.type) &&
                q4::is_exl3_type(L.down_exps.type) && mL.ffn_gate_exps != nullptr && mL.ffn_up_exps != nullptr &&
                mL.ffn_down_exps != nullptr) {
                std::vector<float> cg((size_t) (cpu_slots * nff));
                std::vector<float> cu((size_t) (cpu_slots * nff));
                std::vector<q4::exl3_job> j_gu, j_dn;
                j_gu.reserve(spans.size() * 2);
                j_dn.reserve(spans.size());
                for (const cspan & sp : spans) {
                    j_gu.push_back({mL.ffn_gate_exps, sp.e, cx.data() + sp.off * d.E, d.E, sp.n,
                                    cg.data() + sp.off * nff, nff});
                    j_gu.push_back({mL.ffn_up_exps, sp.e, cx.data() + sp.off * d.E, d.E, sp.n,
                                    cu.data() + sp.off * nff, nff});
                    j_dn.push_back({mL.ffn_down_exps, sp.e, cg.data() + sp.off * nff, nff, sp.n,
                                    cd.data() + sp.off * d.E, d.E});
                }
                auto par = [&](int64_t n_work, const std::function<void(int64_t, int64_t)> & fn) {
                    if (f.cpu_pool != nullptr && f.cpu_pool->size() > 1) {
                        f.cpu_pool->parallel_for(n_work, fn, 1);
                    } else {
                        fn(0, n_work);
                    }
                };
                q4::exl3_matmul_batch(j_gu, par);
                for (size_t i = 0; i < cg.size(); ++i) {
                    cg[i] = q4x_silu(cg[i]) * cu[i];
                }
                q4::exl3_matmul_batch(j_dn, par);
            } else {
                const q4w_layer & HL = f.plan->host.layers[(size_t) il];
                q4_lane_layer     ll{};
                ll.gate_up = HL.gate_up_exps;
                ll.gate    = HL.gate_exps;
                ll.up      = HL.up_exps;
                ll.down    = HL.down_exps;
                ll.n_ff    = (int32_t) nff;
                for (const cspan & sp : spans) {
                    q4_lane_expert_rows(ll, (int32_t) sp.e, cx.data() + sp.off * d.E, d.E, (int32_t) sp.n,
                                        cd.data() + sp.off * d.E, d.E, f.cpu_pool, (int32_t) ne);
                }
            }
            for (int64_t i = 0; i < cpu_slots; ++i) {
                f.ops->copy(f.L, B(B_DOWN) + (int64_t) csl[(size_t) i] * d.E, cd.data() + i * d.E,
                            (size_t) d.E * sizeof(float));
            }
            f.cpu_routed += (uint64_t) cpu_slots;
        }
        if (any_h) {  // the helpers' rows of the expert outputs into device 0's (device 0 waits for them here)
            for (size_t hi = 0; hi < f.helpers.size(); ++hi) {
                bool mine = false;
                for (int64_t e = 0; e < ne && !mine; ++e) {
                    mine = first[(size_t) e + 1] > first[(size_t) e] &&
                           f.helper_of[(size_t) il][(size_t) e] == (int8_t) hi;
                }
                if (!mine) {
                    continue;
                }
                const q4_fwd::helper & H = f.helpers[hi];
                f.ops->copy_peer(f.L.dev, f.down_in, H.L.dev, H.s_down, (size_t) (T * k0 * d.E) * sizeof(float));
                for (int64_t e = 0; e < ne; ++e) {
                    const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                    if (n == 0 || f.helper_of[(size_t) il][(size_t) e] != (int8_t) hi) {
                        continue;
                    }
                    for (int64_t r = 0; r < n; ++r) {  // slot cols[b + r]'s row
                        const int64_t sl = cols[(size_t) (b + r)];
                        f.ops->copy(f.L, B(B_DOWN) + sl * d.E, f.down_in + sl * d.E, (size_t) d.E * sizeof(float));
                    }
                }
            }
        }
    }

    void moe(int il, const q4w_layer & L) {
        const int64_t ne = d.ne, k0 = d.k0, nff = hp.n_ff_exp[(size_t) il];
        const int64_t k_il   = std::min<int64_t>(k0, hp.n_expert_used[(size_t) il]);
        const bool    merged = L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr;
        const bool    sh     = L.down_sh.data != nullptr;
        const bool    helped = f.dev_loc != nullptr && (size_t) il < f.helper_layer.size() && f.helper_layer[(size_t) il];
        const bool    tp_moe      = f.tp_n > 1 && ((uint32_t) il < hp.n_layer || f.tp_mtp);
        const bool    cpu_lane_on = !tp_moe && f.cpu_pool != nullptr && f.pcie_share < 0.9999f && f.tiers != nullptr &&
                                    (f.tiers->n_ram() + f.tiers->n_file() > 0);
        const int64_t spt    = k_il + (sh ? 1 : 0);
        const bool    fast_ok =
            !cpu_lane_on && f.moe_fast && (f.droute || tp_moe) && !helped && !merged && T >= 1 && T <= 8 && ne >= k0 &&
            ne <= 256 && k0 >= 1 &&
            k0 <= 8 && k_il >= 1 && k_il <= k0 && T * spt <= q4a_moe_exl3_max_slots && (d.E & 127) == 0 &&
            (nff & 127) == 0 && L.gate_inp.data != nullptr && L.gate_inp.type == q4::T_F16 &&
            L.gate_inp.n_in == d.E && L.gate_inp.n_out == ne && q4::is_exl3_type(L.gate_exps.type) &&
            q4::exl3_bits(L.gate_exps.type) <= 4 && L.gate_exps.cb == 2 && L.up_exps.type == L.gate_exps.type &&
            L.up_exps.cb == 2 && q4::is_exl3_type(L.down_exps.type) && q4::exl3_bits(L.down_exps.type) <= 4 &&
            L.down_exps.cb == 2 &&
            (!sh || (L.shexp_gate_inp.data != nullptr && L.shexp_gate_inp.type == q4::T_F16 &&
                     L.shexp_gate_inp.n_in == d.E && L.shexp_gate_inp.n_out == 1 && L.gate_sh.data != nullptr &&
                     L.up_sh.data != nullptr && L.down_sh.data != nullptr && L.gate_sh.type == L.gate_exps.type &&
                     L.gate_sh.cb == 2 && L.up_sh.type == L.up_exps.type && L.up_sh.cb == 2 &&
                     L.down_sh.type == L.down_exps.type && L.down_sh.cb == 2 && L.up_sh.n_out == nff));
        if (fast_ok) {
            const auto rx = [](const q4_wdesc & w) {
                q4a_route_x x;
                x.data   = w.data;
                x.table  = w.experts;
                x.stride = w.expert_stride;
                x.suh    = w.suh;
                x.svh    = w.svh;
                x.n_in   = w.n_in;
                x.n_out  = w.n_out;
                return x;
            };
            q4a_moe_exl3 a{};
            a.x          = B(B_CUR);
            a.ldx        = (int32_t) d.E;
            a.gate_inp   = reinterpret_cast<const uint16_t *>(L.gate_inp.data);
            a.shexp_gate = sh ? reinterpret_cast<const uint16_t *>(L.shexp_gate_inp.data) : nullptr;
            a.gate       = rx(L.gate_exps);
            a.up         = rx(L.up_exps);
            a.down       = rx(L.down_exps);
            a.K_gu       = q4::exl3_bits(L.gate_exps.type);
            a.K_d        = q4::exl3_bits(L.down_exps.type);
            a.has_sh     = sh ? 1 : 0;
            if (sh) {
                a.sh_gate  = L.gate_sh.data;
                a.sh_g_suh = L.gate_sh.suh;
                a.sh_g_svh = L.gate_sh.svh;
                a.sh_up    = L.up_sh.data;
                a.sh_u_suh = L.up_sh.suh;
                a.sh_u_svh = L.up_sh.svh;
                a.sh_down  = L.down_sh.data;
                a.sh_d_suh = L.down_sh.suh;
                a.sh_d_svh = L.down_sh.svh;
            }
            a.out    = B(B_BLK);
            a.ldo    = (int32_t) d.E;
            a.counts = (f.tp_rank == 0 && f.dev_counts != nullptr) ? f.dev_counts + (size_t) il * (size_t) ne : nullptr;
            a.T      = (int32_t) T;
            a.ne     = (int32_t) ne;
            a.k0     = (int32_t) k0;
            a.k_il   = (int32_t) k_il;
            a.n_embd = (int32_t) d.E;
            a.n_ff   = (int32_t) nff;
            a.logits = B(B_RL);
            a.sg     = sh ? B(B_SG) : nullptr;
            if (!tp_moe && f.cpu_rpc != nullptr && f.dev_cpu_mask != nullptr && a.K_gu == 4 && a.K_d == 4 &&
                d.E <= 4096) {
                a.cpu_mask = f.dev_cpu_mask + (size_t) il * (size_t) ne;
                a.cpu_rpc  = f.cpu_rpc;
                a.layer    = il;
            }
            if (!tp_moe && f.dev_ram_mask != nullptr) {
                a.ram_mask = f.dev_ram_mask + (size_t) il * (size_t) ne;
            }
            f.ops->moe_exl3_fast(f.L, a);
            return;
        }
        const bool tp_ff      = (size_t) il < f.tp_moe_ff.size() && f.tp_moe_ff[(size_t) il] != 0;
        const bool has_drive  = f.tiers != nullptr && f.tiers->n_file() > 0;
        const bool pf_moe_ok  =
            !cpu_lane_on && f.moe_fast && f.ops->moe_exl3_prefill_built() && !has_drive && !helped && !merged &&
            (!tp_moe || tp_ff) && hp.n_expert_groups <= 1 && T > 8 && ne >= k0 && ne <= 256 && k0 >= 1 && k0 <= 8 &&
            k_il >= 1 && k_il <= k0 && (d.E & 127) == 0 && (nff & 127) == 0 && q4::is_exl3_type(L.gate_exps.type) &&
            q4::exl3_bits(L.gate_exps.type) <= 8 && L.gate_exps.cb == 2 && L.up_exps.type == L.gate_exps.type &&
            L.up_exps.cb == 2 && q4::is_exl3_type(L.down_exps.type) && q4::exl3_bits(L.down_exps.type) <= 8 &&
            L.down_exps.cb == 2;
        if (pf_moe_ok) {
            static const float k_pf_cpu_frac = []() -> float {
                const char * e = std::getenv("MAYA_Q4_PF_CPU_FRAC");
                if (e != nullptr && e[0] != '\0') {
                    return std::max(0.0f, std::min(1.0f, (float) std::atof(e)));
                }
                return q4::exl3_simd_best() == 2 ? 0.65f : 0.0f;
            }();
            const q4::layer_tensors * mLp =
                (f.m != nullptr && (size_t) il < f.m->w().layers.size()) ? &f.m->w().layers[(size_t) il] : nullptr;
            bool use_pf_cpu =
                !tp_moe && T >= 32 && k_pf_cpu_frac > 0.0f && f.tiers != nullptr && f.tiers->n_ram() > 0 &&
                f.cpu_pool != nullptr && f.pf_cpu != nullptr && T <= f.pf_cpu->t_cap && k_il <= f.pf_cpu->k0_cap &&
                d.E <= f.pf_cpu->e_cap && mLp != nullptr && mLp->ffn_gate_exps != nullptr &&
                mLp->ffn_up_exps != nullptr && mLp->ffn_down_exps != nullptr;
            int n_cpu_mask = 0;
            if (use_pf_cpu) {
                std::vector<int> ram_exps;
                ram_exps.reserve((size_t) ne);
                for (int e = 0; e < (int) ne; ++e) {
                    f.pf_cpu->cpu_mask[e] = 0;
                    if (f.tiers->tier_of(il, e) == q4w_tier::ram) {
                        ram_exps.push_back(e);
                    }
                }
                const int n_ram  = (int) ram_exps.size();
                const int n_pick = std::max(0, std::min(n_ram, (int) std::llround((double) n_ram * (double) k_pf_cpu_frac)));
                for (int k = 0; k < n_ram; ++k) {
                    if (((k + 1) * n_pick) / n_ram > (k * n_pick) / n_ram) {
                        f.pf_cpu->cpu_mask[ram_exps[(size_t) k]] = 1;
                        ++n_cpu_mask;
                    }
                }
                if (n_cpu_mask == 0) {
                    use_pf_cpu = false;
                }
            }

            const q4_launch lcp{f.L.dev, q4_queue_copy};
            if (use_pf_cpu) {
                const int ev_cur = f.ops->event_record(f.L);
                f.ops->event_wait(lcp, ev_cur);
                f.ops->copy(lcp, f.pf_cpu->h_x, B(B_CUR), (size_t) (T * d.E) * sizeof(float));
                f.ops->event_free(ev_cur);
            }
            mm(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);

            auto run_shared = [&]() {
                if (!sh) {
                    return;
                }
                const int64_t nsh = L.up_sh.n_out;
                if (L.shexp_gate_inp.data == nullptr || L.gate_sh.data == nullptr) {
                    throw error("GPU backend: a shared expert without its gate or gate projection is not built");
                }
                const q4_wdesc ws[2]   = {L.gate_sh, L.up_sh};
                float *        ys[2]   = {B(B_SHGU), B(B_SHGU) + nsh};
                const int32_t  ldys[2] = {(int32_t) (2 * nsh), (int32_t) (2 * nsh)};
                if (f.exl3_fast && exl3_fast_batch_ok(ws, ldys, 2, d.E)) {
                    f.ops->exl3_mm_multi(f.L, B(B_CUR), (int32_t) d.E, (int32_t) T, ws, ys, ldys, 2);
                } else {
                    mm(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
                    mm(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
                }
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
                mm(L.down_sh, B(B_SHACT), nsh, T, B(B_SH), d.E);
                mm(L.shexp_gate_inp, B(B_CUR), d.E, T, B(B_SG), 1);
                elem(q4_elem_sigmoid, B(B_SG), 1, nullptr, 0, B(B_SG), 1, T, 1);
            };
            const auto rx = [](const q4_wdesc & w) {
                q4a_route_x x;
                x.data   = w.data;
                x.table  = w.experts;
                x.stride = w.expert_stride;
                x.suh    = w.suh;
                x.svh    = w.svh;
                x.n_in   = w.n_in;
                x.n_out  = w.n_out;
                return x;
            };
            q4a_moe_exl3_prefill pa{};
            pa.x       = B(B_CUR);
            pa.ldx     = (int32_t) d.E;
            pa.logits  = B(B_RL);
            pa.gate    = rx(L.gate_exps);
            pa.up      = rx(L.up_exps);
            pa.down    = rx(L.down_exps);
            pa.K_gu    = q4::exl3_bits(L.gate_exps.type);
            pa.K_d     = q4::exl3_bits(L.down_exps.type);
            pa.sh_out  = sh ? B(B_SH) : nullptr;
            pa.sh_gate = sh ? B(B_SG) : nullptr;
            pa.out     = B(B_BLK);
            pa.ldo     = (int32_t) d.E;
            pa.counts  = (f.tp_rank == 0 && f.dev_counts != nullptr) ? f.dev_counts + (size_t) il * (size_t) ne : nullptr;
            pa.T       = (int32_t) T;
            pa.ne      = (int32_t) ne;
            pa.k0      = (int32_t) k0;
            pa.k_il    = (int32_t) k_il;
            pa.n_embd  = (int32_t) d.E;
            pa.n_ff    = (int32_t) nff;
            pa.act_h   = B(B_ACT);
            pa.d_out   = B(B_DOWN);

            if (!use_pf_cpu) {
                run_shared();
                int32_t         ram_ids[256];
                const uint8_t * ram_g[256];
                const uint8_t * ram_u[256];
                const uint8_t * ram_d[256];
                int32_t         n_ram_il = 0;
                if (!tp_moe && T >= 128 && f.tiers != nullptr && f.tiers->n_ram() > 0 &&
                    L.gate_exps.experts != nullptr && L.up_exps.experts != nullptr && L.down_exps.experts != nullptr &&
                    std::getenv("MAYA_Q4_NO_MOE_DMA") == nullptr) {
                    for (int e = 0; e < (int) ne; ++e) {
                        if (f.tiers->tier_of(il, e) == q4w_tier::ram) {
                            ram_ids[n_ram_il] = e;
                            ram_g[n_ram_il]   = f.tiers->expert(L.gate_exps.experts, e);
                            ram_u[n_ram_il]   = f.tiers->expert(L.up_exps.experts, e);
                            ram_d[n_ram_il]   = f.tiers->expert(L.down_exps.experts, e);
                            ++n_ram_il;
                        }
                    }
                }
                if (n_ram_il > 0) {
                    pa.ram_ids  = ram_ids;
                    pa.ram_gate = ram_g;
                    pa.ram_up   = ram_u;
                    pa.ram_down = ram_d;
                    pa.n_ram    = n_ram_il;
                    if (f.arena_end != nullptr) {
                        const uint64_t down_bytes =
                            ((uint64_t) (f.T_cap * d.k0 * d.E) * sizeof(float) + 255u) & ~(uint64_t) 255u;
                        uint8_t * dma_beg = reinterpret_cast<uint8_t *>(B(B_DOWN)) + down_bytes;
                        if (f.arena_end > dma_beg) {
                            pa.dma_buf       = dma_beg;
                            pa.dma_buf_bytes = (uint64_t) (f.arena_end - dma_beg);
                        }
                    }
                }
                pa.phase = 0;
                f.ops->moe_exl3_prefill(f.L, pa);
                return;
            }

            // Hybrid CPU+GPU MoE prefill:
            // Phase 1 routes & partitions (emitting 0 GPU tiles for cpu_mask experts and mirroring routing metadata).
            pa.cpu_mask      = f.pf_cpu->cpu_mask;
            pa.h_exp_cnt     = f.pf_cpu->h_cnt;
            pa.h_exp_off     = f.pf_cpu->h_off;
            pa.h_sorted_slot = f.pf_cpu->h_slot;
            pa.h_sorted_wt   = f.pf_cpu->h_wt;
            pa.phase         = 1;
            f.ops->moe_exl3_prefill(f.L, pa);
            const int ev_rt = f.ops->event_record(f.L);

            // Immediately enqueue ALL GPU compute (shared expert + VRAM/PCIe Stage A+B) before host waits on copy queue.
            run_shared();
            pa.phase = 2;
            f.ops->moe_exl3_prefill(f.L, pa);

            // Wait only for h_x DMA + Phase 1 routing metadata; GPU compute runs concurrently throughout.
            f.ops->event_wait(lcp, ev_rt);
            f.ops->sync(lcp);
            f.ops->event_free(ev_rt);

            struct cspan {
                int32_t e, h_off, c_off, n;
            };
            std::vector<cspan> spans;
            spans.reserve((size_t) n_cpu_mask);
            int32_t cpu_slots = 0;
            for (int e = 0; e < (int) ne; ++e) {
                if (f.pf_cpu->cpu_mask[e] != 0) {
                    const int32_t cnt = f.pf_cpu->h_cnt[e];
                    if (cnt > 0) {
                        spans.push_back({e, f.pf_cpu->h_off[e], cpu_slots, cnt});
                        cpu_slots += cnt;
                    }
                }
            }

            const int buf = il & 1;
            if (cpu_slots > 0) {
                auto par = [&](int64_t n_work, const std::function<void(int64_t, int64_t)> & fn) {
                    if (f.cpu_pool != nullptr && f.cpu_pool->size() > 1) {
                        f.cpu_pool->parallel_for(n_work, fn, 1);
                    } else {
                        fn(0, n_work);
                    }
                };
                const bool fast_k4 = pa.K_gu == 4 && pa.K_d == 4 && L.gate_exps.cb == 2 && L.up_exps.cb == 2 &&
                                     L.down_exps.cb == 2 && L.gate_exps.experts != nullptr &&
                                     L.up_exps.experts != nullptr && L.down_exps.experts != nullptr &&
                                     mLp->ffn_gate_exps->x3 != nullptr && mLp->ffn_up_exps->x3 != nullptr &&
                                     mLp->ffn_down_exps->x3 != nullptr && (nff % 256) == 0 && (d.E % 512) == 0 &&
                                     q4::exl3_simd_best() == 2;
                if (fast_k4) {
                    // Ensure the previous scatter using ping-pong slot `buf` has completed before overwriting it.
                    if (f.pf_cpu->ev_sc[buf] >= 0) {
                        q4_dev_wait(*f.ops, f.pf_cpu->ev_sc[buf]);
                        f.ops->event_free(f.pf_cpu->ev_sc[buf]);
                        f.pf_cpu->ev_sc[buf] = -1;
                    }
                    uint16_t * const dst_h = f.pf_cpu->h_out_f16[buf];
                    int32_t * const  dst_s = f.pf_cpu->h_out_slot[buf];
                    // Split spans into <=8-token chunks, then fan gate/up (4 strips/item) and down (4 strips/item)
                    // across all physical cores so even 10-25 RAM experts saturate all 44 cores in ~1.1 ms!
                    struct k4_item {
                        int32_t         e, h_off, c_off, n;
                        const uint8_t * g_tr;
                        const uint8_t * u_tr;
                        const uint8_t * d_tr;
                    };
                    std::vector<k4_item> work;
                    work.reserve(spans.size() * 2);
                    for (const cspan & sp : spans) {
                        const uint8_t * g_tr = f.tiers->expert(L.gate_exps.experts, sp.e);
                        const uint8_t * u_tr = f.tiers->expert(L.up_exps.experts, sp.e);
                        const uint8_t * d_tr = f.tiers->expert(L.down_exps.experts, sp.e);
                        for (int32_t j = 0; j < sp.n; j += 8) {
                            work.push_back(
                                {sp.e, sp.h_off + j, sp.c_off + j, std::min<int32_t>(8, sp.n - j), g_tr, u_tr, d_tr});
                        }
                    }
                    thread_local std::vector<float>   xh_g, xh_u, cg, cu, xh_d, c_wt;
                    thread_local std::vector<int32_t> c_tok;
                    const size_t                      need_e = (size_t) cpu_slots * (size_t) d.E;
                    const size_t                      need_f = (size_t) cpu_slots * (size_t) nff;
                    if (xh_g.size() < need_e) xh_g.resize(need_e);
                    if (xh_u.size() < need_e) xh_u.resize(need_e);
                    if (cg.size() < need_f) cg.resize(need_f);
                    if (cu.size() < need_f) cu.resize(need_f);
                    if (xh_d.size() < need_f) xh_d.resize(need_f);
                    if (c_wt.size() < (size_t) cpu_slots) c_wt.resize((size_t) cpu_slots);
                    if (c_tok.size() < (size_t) cpu_slots) c_tok.resize((size_t) cpu_slots);

                    const k4_item * const  work_p = work.data();
                    const int64_t          nw     = (int64_t) work.size();
                    const float * const    hx_p   = f.pf_cpu->h_x;
                    const int32_t * const  hsl_p  = f.pf_cpu->h_slot;
                    const float * const    hwt_p  = f.pf_cpu->h_wt;
                    float * const          xhg_p  = xh_g.data();
                    float * const          xhu_p  = xh_u.data();
                    float * const          cg_p   = cg.data();
                    float * const          cu_p   = cu.data();
                    float * const          xhd_p  = xh_d.data();
                    float * const          cwt_p  = c_wt.data();
                    int32_t * const        ctok_p = c_tok.data();
                    const uint16_t * const g_suh0 = mLp->ffn_gate_exps->x3->suh;
                    const uint16_t * const g_svh0 = mLp->ffn_gate_exps->x3->svh;
                    const uint16_t * const u_suh0 = mLp->ffn_up_exps->x3->suh;
                    const uint16_t * const u_svh0 = mLp->ffn_up_exps->x3->svh;
                    const uint16_t * const d_suh0 = mLp->ffn_down_exps->x3->suh;
                    const uint16_t * const d_svh0 = mLp->ffn_down_exps->x3->svh;

                    // Stage 0: gather + Had128 input transform for gate and up
                    par(nw, [&](int64_t a0, int64_t b0) {
                        for (int64_t wi = a0; wi < b0; ++wi) {
                            const k4_item & it = work_p[(size_t) wi];
                            for (int32_t r = 0; r < it.n; ++r) {
                                const int32_t pos        = it.h_off + r;
                                const int32_t sl         = hsl_p[pos];
                                dst_s[it.c_off + r]      = sl;
                                ctok_p[it.c_off + r]     = sl / (int32_t) k_il;
                                cwt_p[it.c_off + r]      = hwt_p[pos];
                            }
                            const size_t e = (size_t) it.e;
                            q4::exl3_in_gather_k4(hx_p, ctok_p + it.c_off, g_suh0 + e * (size_t) d.E, d.E, it.n,
                                                  xhg_p + (size_t) it.c_off * (size_t) d.E);
                            q4::exl3_in_gather_k4(hx_p, ctok_p + it.c_off, u_suh0 + e * (size_t) d.E, d.E, it.n,
                                                  xhu_p + (size_t) it.c_off * (size_t) d.E);
                        }
                    });
                    // Stage 1: gate + up split into 4 half-matrix column strips per work item (all 44 cores busy)
                    const int64_t nt_ff_h = (nff / 16) / 2;
                    par(nw * 4, [&](int64_t a0, int64_t b0) {
                        for (int64_t ti = a0; ti < b0; ++ti) {
                            const k4_item & it    = work_p[(size_t) (ti >> 2)];
                            const int       k     = (int) (ti & 3);
                            const bool      is_up = (k >= 2);
                            const int64_t   nb0   = (int64_t) (k & 1) * nt_ff_h;
                            const size_t    e     = (size_t) it.e;
                            if (!is_up) {
                                q4::exl3_k4_mul1_strip_out(it.g_tr, g_svh0 + e * (size_t) nff, d.E, nff,
                                                           xhg_p + (size_t) it.c_off * (size_t) d.E, it.n, nb0,
                                                           nb0 + nt_ff_h, cg_p + (size_t) it.c_off * (size_t) nff);
                            } else {
                                q4::exl3_k4_mul1_strip_out(it.u_tr, u_svh0 + e * (size_t) nff, d.E, nff,
                                                           xhu_p + (size_t) it.c_off * (size_t) d.E, it.n, nb0,
                                                           nb0 + nt_ff_h, cu_p + (size_t) it.c_off * (size_t) nff);
                            }
                        }
                    });
                    // Stage 2: SwiGLU + Had128 input transform for down
                    par(nw, [&](int64_t a0, int64_t b0) {
                        for (int64_t wi = a0; wi < b0; ++wi) {
                            const k4_item & it = work_p[(size_t) wi];
                            const size_t    e  = (size_t) it.e;
                            q4::exl3_swiglu_in_k4(cg_p + (size_t) it.c_off * (size_t) nff,
                                                  cu_p + (size_t) it.c_off * (size_t) nff, d_suh0 + e * (size_t) nff,
                                                  nff, it.n, xhd_p + (size_t) it.c_off * (size_t) nff);
                        }
                    });
                    // Stage 3: down split into 4 quarter-matrix column strips per work item -> direct FP16 pack
                    const int64_t nt_e_q = (d.E / 16) / 4;
                    par(nw * 4, [&](int64_t a0, int64_t b0) {
                        for (int64_t ti = a0; ti < b0; ++ti) {
                            const k4_item & it  = work_p[(size_t) (ti >> 2)];
                            const int64_t   nb0 = (int64_t) (ti & 3) * nt_e_q;
                            const size_t    e   = (size_t) it.e;
                            q4::exl3_k4_mul1_down_strip_f16(it.d_tr, d_svh0 + e * (size_t) d.E, nff, d.E,
                                                            xhd_p + (size_t) it.c_off * (size_t) nff, it.n, nb0,
                                                            nb0 + nt_e_q, cwt_p + it.c_off,
                                                            dst_h + (size_t) it.c_off * (size_t) d.E);
                        }
                    });
                    pa.cpu_out_f16  = dst_h;
                    pa.cpu_out_slot = dst_s;
                    pa.cpu_n_slots  = cpu_slots;
                    f.cpu_routed += (uint64_t) cpu_slots;
                } else {
                    thread_local std::vector<float>   cx, cg, cu, cd;
                    thread_local std::vector<int32_t> c_tok, c_pos;
                    const size_t need_e = (size_t) cpu_slots * (size_t) d.E;
                    const size_t need_f = (size_t) cpu_slots * (size_t) nff;
                    if (cx.size() < need_e) cx.resize(need_e);
                    if (cd.size() < need_e) cd.resize(need_e);
                    if (cg.size() < need_f) cg.resize(need_f);
                    if (cu.size() < need_f) cu.resize(need_f);
                    if (c_tok.size() < (size_t) cpu_slots) c_tok.resize((size_t) cpu_slots);
                    if (c_pos.size() < (size_t) cpu_slots) c_pos.resize((size_t) cpu_slots);

                    std::vector<q4::exl3_job> j_gu, j_dn;
                    j_gu.reserve(spans.size() * 2);
                    j_dn.reserve(spans.size());
                    for (const cspan & sp : spans) {
                        for (int32_t r = 0; r < sp.n; ++r) {
                            const int32_t pos              = sp.h_off + r;
                            const int32_t sl               = f.pf_cpu->h_slot[pos];
                            c_tok[(size_t) (sp.c_off + r)] = sl / (int32_t) k_il;
                            c_pos[(size_t) (sp.c_off + r)] = pos;
                        }
                        j_gu.push_back({mLp->ffn_gate_exps, sp.e, cx.data() + (size_t) sp.c_off * (size_t) d.E, d.E, sp.n,
                                        cg.data() + (size_t) sp.c_off * (size_t) nff, nff});
                        j_gu.push_back({mLp->ffn_up_exps, sp.e, cx.data() + (size_t) sp.c_off * (size_t) d.E, d.E, sp.n,
                                        cu.data() + (size_t) sp.c_off * (size_t) nff, nff});
                        j_dn.push_back({mLp->ffn_down_exps, sp.e, cg.data() + (size_t) sp.c_off * (size_t) nff, nff, sp.n,
                                        cd.data() + (size_t) sp.c_off * (size_t) d.E, d.E});
                    }
                    float * const         cx_p    = cx.data();
                    float * const         cg_p    = cg.data();
                    const float * const   cu_p    = cu.data();
                    float * const         cd_p    = cd.data();
                    const int32_t * const c_tok_p = c_tok.data();
                    const int32_t * const c_pos_p = c_pos.data();
                    par(cpu_slots, [&](int64_t a0, int64_t b0) {
                        for (int64_t i = a0; i < b0; ++i) {
                            const float * src = f.pf_cpu->h_x + (size_t) c_tok_p[(size_t) i] * (size_t) d.E;
                            std::memcpy(cx_p + (size_t) i * (size_t) d.E, src, (size_t) d.E * sizeof(float));
                        }
                    });
                    q4::exl3_matmul_batch(j_gu, par);
                    par(cpu_slots, [&](int64_t a0, int64_t b0) {
                        for (int64_t i = a0; i < b0; ++i) {
                            float *       g = cg_p + (size_t) i * (size_t) nff;
                            const float * u = cu_p + (size_t) i * (size_t) nff;
                            for (int64_t c = 0; c < nff; ++c) {
                                g[c] = q4x_silu(g[c]) * u[c];
                            }
                        }
                    });
                    q4::exl3_matmul_batch(j_dn, par);

                    // Ensure the previous scatter using ping-pong slot `buf` has completed before overwriting it.
                    if (f.pf_cpu->ev_sc[buf] >= 0) {
                        q4_dev_wait(*f.ops, f.pf_cpu->ev_sc[buf]);
                        f.ops->event_free(f.pf_cpu->ev_sc[buf]);
                        f.pf_cpu->ev_sc[buf] = -1;
                    }
                    uint16_t * dst_h = f.pf_cpu->h_out_f16[buf];
                    int32_t *  dst_s = f.pf_cpu->h_out_slot[buf];
                    par(cpu_slots, [&](int64_t a0, int64_t b0) {
                        for (int64_t i = a0; i < b0; ++i) {
                            const int32_t pos = c_pos_p[(size_t) i];
                            dst_s[i]          = f.pf_cpu->h_slot[pos];
                            const float   wt  = f.pf_cpu->h_wt[pos];
                            const float * sr  = cd_p + (size_t) i * (size_t) d.E;
                            uint16_t *    dr  = dst_h + (size_t) i * (size_t) d.E;
                            for (int64_t c = 0; c < d.E; ++c) {
                                dr[c] = q4::fp32_to_fp16(sr[c] * wt);
                            }
                        }
                    });
                    pa.cpu_out_f16  = dst_h;
                    pa.cpu_out_slot = dst_s;
                    pa.cpu_n_slots  = cpu_slots;
                    f.cpu_routed += (uint64_t) cpu_slots;
                }
            }
            pa.phase = 3;
            f.ops->moe_exl3_prefill(f.L, pa);
            if (cpu_slots > 0) {
                f.pf_cpu->ev_sc[buf] = f.ops->event_record(f.L);
            }
            return;
        }
        const bool is_exl3_moe = q4::is_exl3_type(L.gate_exps.type) || q4::is_exl3_type(L.down_exps.type) ||
                                 q4::is_exl3_type(L.gate_up_exps.type);
        if (is_exl3_moe || tp_moe || cpu_lane_on || helped || !f.helpers.empty()) {
            mm(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
            // a decode or verify step of EXL3 experts: routed on the device, no host round trip (moe_dev); else on the host
            if (!tp_moe && !cpu_lane_on && f.droute && T * k0 <= 64 && ne <= 256 && !merged &&
                q4::is_exl3_type(L.gate_exps.type) && L.up_exps.type == L.gate_exps.type &&
                L.up_exps.cb == L.gate_exps.cb && q4::is_exl3_type(L.down_exps.type)) {
                moe_dev(il, L, ne, k0, nff);
            } else {
                moe_host(il, L, ne, k0, nff);
            }
            if (sh) {
                const int64_t nsh = L.up_sh.n_out;
                if (L.shexp_gate_inp.data == nullptr || L.gate_sh.data == nullptr) {
                    throw error("GPU backend: a shared expert without its gate or gate projection is not built");
                }
                const q4_wdesc ws[2]   = {L.gate_sh, L.up_sh};
                float *        ys[2]   = {B(B_SHGU), B(B_SHGU) + nsh};
                const int32_t  ldys[2] = {(int32_t) (2 * nsh), (int32_t) (2 * nsh)};
                if (f.exl3_fast && exl3_fast_batch_ok(ws, ldys, 2, d.E)) {
                    f.ops->exl3_mm_multi(f.L, B(B_CUR), (int32_t) d.E, (int32_t) T, ws, ys, ldys, 2);
                } else {
                    mm(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
                    mm(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
                }
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
                mm(L.down_sh, B(B_SHACT), nsh, T, B(B_SH), d.E);
                mm(L.shexp_gate_inp, B(B_CUR), d.E, T, B(B_SG), 1);
                elem(q4_elem_sigmoid, B(B_SG), 1, nullptr, 0, B(B_SG), 1, T, 1);
            }
            q4a_fb c = fb0(q4fb_moe_combine);
            c.n      = (int32_t) d.E;
            c.k0     = (int32_t) k0;
            c.k_il   = (int32_t) k_il;
            c.a      = B(B_DOWN);
            c.wts    = f.dev_f32;
            c.lwt    = (int32_t) k0;
            c.b      = sh ? B(B_SH) : nullptr;
            c.c      = sh ? B(B_SG) : nullptr;
            c.y      = B(B_BLK);
            f.fb->fb(f.L, c);
            return;
        }
        float * const sgl = B(B_SG);             // [T] the shared gate's logit
        float * const sg  = B(B_SG) + f.T_cap;   // [T] its sigmoid
        if (sh) {
            if (L.shexp_gate_inp.data == nullptr || L.gate_sh.data == nullptr) {
                throw error("GPU backend: a shared expert without its gate or gate projection is not built");
            }
            q4a_mm rg[2] = {mka(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne),
                            mka(L.shexp_gate_inp, B(B_CUR), d.E, T, sgl, 1)};
            mm_multi(q4fast_router, rg, 2);
        } else {  // no shared expert: G7 adds a zero row
            mmc(q4fast_router, L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
            f.ops->fill(f.L, sgl, 0, (size_t) T * sizeof(float));
            f.ops->fill(f.L, B(B_SH), 0, (size_t) (T * d.E) * sizeof(float));
        }
        q4a_router r{};
        r.logits       = B(B_RL);
        r.ld           = (int32_t) ne;
        r.sg_logit     = sgl;
        r.T            = (int32_t) T;
        r.ne           = (int32_t) ne;
        r.k0           = (int32_t) k0;
        r.n_groups     = hp.n_expert_groups > 1 ? (int32_t) hp.n_expert_groups : 0;
        r.n_group_used = hp.n_expert_groups > 1 ? (int32_t) hp.n_group_used : 0;
        r.sel          = f.dev_i32;
        r.wts          = f.dev_f32;
        r.sg           = sg;
        r.k_il         = (int32_t) k_il;
        f.ops->router(f.L, r);
        q4a_moe e{};
        if (L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr) {  // q4a_moe_merged
            e.gate_up = L.gate_up_exps;
        } else {
            e.gate = L.gate_exps;
            e.up   = L.up_exps;
        }
        e.down     = L.down_exps;
        e.cur      = B(B_CUR);
        e.ldx      = (int32_t) d.E;
        e.T        = (int32_t) T;
        e.sel      = f.dev_i32;
        e.lsel     = (int32_t) k0;
        e.k0       = (int32_t) k0;
        e.k_il     = (int32_t) k_il;
        e.wts      = f.dev_f32;
        e.lwt      = (int32_t) k0;
        const bool fexp = (f.fast & q4fast_experts) != 0 && T <= 8;
        e.act      = fexp ? B(B_GU) : B(B_ACT);
        e.lda      = (int32_t) (fexp ? 2 * nff : nff);
        e.lane     = B(B_DOWN);
        e.ldlane   = (int32_t) d.E;
        e.sh       = B(B_SH);
        e.ldh      = (int32_t) d.E;
        e.out      = B(B_BLK);
        e.ldo      = (int32_t) d.E;
        e.n_ff     = (int32_t) nff;
        e.n_embd   = (int32_t) d.E;
        if (f.host_sel) {
            std::vector<int32_t> sel((size_t) (T * k_il));
            for (int64_t t = 0; t < T; ++t) {
                f.ops->copy(f.L, sel.data() + t * k_il, f.dev_i32 + t * k0, (size_t) k_il * sizeof(int32_t));
            }
            f.tiers->prepare(f.L, il, sel.data(), (int64_t) sel.size());
        }
        e.n_expert = (int32_t) ne;
        const bool pf = T > 8 && prefill_on(f) && (f.tiers == nullptr || !f.tiers->has_drive()) &&
                        e.down.experts == nullptr && e.down.data != nullptr;
        const int32_t ntile = pf ? q4a_moe_tile_cap((int32_t) T, (int32_t) k_il, (int32_t) ne) : 0;
        int32_t * const counts = f.dev_i32 + (int64_t) f.T_cap * (k0 + d.n_top_max + 1);
        int32_t * const tiles  = counts + ne;
        int32_t * const bucket = tiles + 3 * (int64_t) q4a_moe_tile_cap(f.T_cap, (int32_t) k0, (int32_t) ne);
        if (pf) {
            e.counts      = counts;
            e.tiles       = tiles;
            e.bucket      = bucket;
            e.n_tiles     = ntile;
            e.zero_counts = 1;
            e.act         = B(B_GU);
            e.lda         = (int32_t) (2 * nff);
            f.ops->moe_count(f.L, e);
            f.ops->moe_scan(f.L, e);
            f.ops->moe_fill(f.L, e);
            q4a_fb g = fb0(q4fb_moe_x);
            g.a      = B(B_CUR);
            g.y      = B(B_DOWN);
            g.n      = (int32_t) d.E;
            g.k0     = (int32_t) k0;
            g.k_il   = (int32_t) k_il;
            f.fb->fb(f.L, g);
            q4a_mm a{};
            a.w       = q4a_moe_merged(e) ? e.gate_up : e.gate;
            a.x       = B(B_DOWN);
            a.ldx     = (int32_t) d.E;
            a.y       = B(B_GU);
            a.ldy     = (int32_t) (2 * nff);
            a.T       = (int32_t) (T * k_il);
            a.cols    = bucket;
            a.tiles   = tiles;
            a.n_tiles = ntile;
            f.ops->mm(f.L, a);
            if (!q4a_moe_merged(e)) {
                a.w = e.up;
                a.y = B(B_GU) + nff;
                f.ops->mm(f.L, a);
            }
            elem(q4_elem_swiglu, B(B_GU), 2 * nff, B(B_GU) + nff, 2 * nff, B(B_GU), 2 * nff, T * k0, nff);
        } else {
            f.fb->set_fast_class(q4fast_experts);
            f.fb->set_fast((f.fast & q4fast_experts) != 0);
            f.ops->moe_up(f.L, e);
        }
        if (sh) {
            const int64_t nsh    = L.up_sh.n_out;
            q4a_mm        gu[2]  = {mka(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh),
                                    mka(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh)};
            f.fb->set_fast_class(q4fast_shexp);
            f.fb->set_fast((f.fast & q4fast_shexp) != 0);
            if (!q4_dev_shexp_gu_swiglu(*f.ops, f.L, gu[0], gu[1], B(B_SHACT))) {
                q4_dev_mm_multi(*f.ops, f.L, gu, 2);
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
            }
            q4a_mm a{};
            a.w         = L.down_sh;
            a.x         = B(B_SHACT);
            a.ldx       = (int32_t) nsh;
            a.y         = B(B_SH);
            a.ldy       = (int32_t) d.E;
            a.T         = (int32_t) T;
            a.epi       = q4_epi_col;
            a.col_scale = sg;
            f.fb->set_fast((f.fast & q4fast_shexp) != 0);
            f.ops->mm(f.L, a);
        }
        f.fb->set_fast_class(q4fast_experts);
        f.fb->set_fast((f.fast & q4fast_experts) != 0);
        if (pf) {
            q4a_mm a{};
            a.w       = e.down;
            a.x       = B(B_GU);
            a.ldx     = (int32_t) (2 * nff);
            a.y       = B(B_DOWN);
            a.ldy     = (int32_t) d.E;
            a.T       = (int32_t) (T * k_il);
            a.cols    = bucket;
            a.tiles   = tiles;
            a.n_tiles = ntile;
            f.ops->mm(f.L, a);
            q4a_fb c = fb0(q4fb_moe_comb);
            c.a      = B(B_DOWN);
            c.b      = B(B_SH);
            c.y      = B(B_BLK);
            c.n      = (int32_t) d.E;
            c.k0     = (int32_t) k0;
            c.k_il   = (int32_t) k_il;
            c.wts    = f.dev_f32;
            c.lwt    = (int32_t) k0;
            f.fb->fb(f.L, c);
        } else {
            f.ops->moe_down(f.L, e);
        }
    }

    void apply_steer(const float * dir_base, const std::vector<float> & scales, bool add, uint32_t il, float * rows,
                     int64_t hc_mult) {
        if (dir_base == nullptr || il >= scales.size() || scales[il] == 0.0f) {
            return;
        }
        q4a_fb s = fb0(add ? q4fb_steer_add : q4fb_steer_proj);
        s.n      = (int32_t) d.E;
        s.hc     = (int32_t) hc_mult;
        s.a      = dir_base + (uint64_t) il * (uint64_t) d.E;
        s.y      = rows;
        s.alpha  = scales[il];
        s.eps    = (st.flags & q4_step_repeatable) ? 1.0f : 0.0f;
        f.fb->fb(f.L, s);
    }

    void run_embed() {
        if ((st.flags & (q4_step_embd | q4_step_tok_rows)) == 0) {
            throw error("GPU backend: the input rows must come in the step record (the device table is not built)");
        }
        // the prompt-sized GEMMs' fast bodies (4.3): the batched prompt switch, like the MoE's (4.7), and never in a
        // repeatable run (--repeatable keeps the canonical path)
        f.fb->set_prompt_fast(prefill_on(f) && f.fast != 0);
        pre_normed = false;
        capturing  = f.ablate && q4::ablate_capture_on();
        cap_res    = capturing && q4::ablate_capture_res();
        if (f.first) {  // (a later part of a layer split gets B_RES from the part before)
            if (f.head_fast) {
                q4a_head ha{};
                ha.seq    = seq();
                ha.hc     = (int32_t) d.hc;
                ha.n_embd = (int32_t) d.E;
                ha.res    = B(B_RES);
                f.ops->embed(f.L, ha);
            } else {
                q4a_fb e = fb0(q4fb_embed);
                e.n      = (int32_t) d.E;
                e.a      = reinterpret_cast<const float *>(f.rec + st.off_embd);
                e.y      = B(B_RES);
                f.fb->fb(f.L, e);
            }
        }
        if (f.cell_pos != nullptr && !is_batched()) {
            cell_pos();
        }
    }

    void run_layer_attn(uint32_t il) {
        const q4w_layer & L = views().layers[il];
        for (size_t k = 0; k < f.tap_layers.size(); ++k) {
            if (f.tap_layers[k] == (int32_t) il) {
                flush_combine();
                pre_normed = false;
                q4a_fb tp = fb0(q4fb_tap);
                tp.n      = (int32_t) d.E;
                tp.a      = B(B_RES);
                tp.y      = f.tap_rows[k];
                tp.alpha  = 1.0f / (float) d.hc;
                f.fb->fb(f.L, tp);
            }
        }
        if (L.ple) {
            flush_combine();
            pre_normed = false;
            ple(L);
        }
        if (cap_res) {
            flush_combine();
            pre_normed = false;
            ablate_res();  // (capture, res mode: the residual the attention mixer reads)
        }
        hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di, L.hc_attn_n_lo,
               B(B_CUR), true, pre_normed);
        pre_normed = false;
        if (L.recr) {
            gdn((int) il, L);
        } else {
            attn((int) il, L);
        }
    }

    void run_layer_moe(uint32_t il) {
        const q4w_layer & L = views().layers[il];
        ablate_write(il);  // the attention / GDN write, before it joins the streams
        if (f.hc_fused && !cap_res &&
            q4_hc_site_fusable(L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo, d.hc, d.E)) {
            defer_combine();
            hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo,
                   B(B_CUR), true, false);
        } else {
            hc_combine_norm(L.hc_ffn_norm);
            ablate_res();  // (capture, res mode: the residual the FFN mixer reads)
            hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo,
                   B(B_CUR), true, true);
        }
        moe((int) il, L);
    }

    void run_layer_post(uint32_t il) {
        const q4w_views & V      = views();
        const uint32_t    il_end = f.il1 < 0 ? hp.n_layer : (uint32_t) f.il1;
        ablate_write(il);  // the MoE write
        if (f.steer_cvec_on && f.steer_cvec_dir != nullptr && il < f.steer_cvec_scale.size() &&
            f.steer_cvec_scale[il] != 0.0f) {
            hc_combine();
            apply_steer(f.steer_cvec_dir, f.steer_cvec_scale, f.steer_cvec_add, il, B(B_RES), d.hc);
            pre_normed = false;
        } else if (f.hc_fused && !cap_res) {
            defer_combine();
            pre_normed = false;
        } else {
            bool fuse_next = (il + 1 < il_end) && !V.layers[il + 1].ple && !cap_res;
            if (fuse_next) {
                for (size_t k = 0; k < f.tap_layers.size(); ++k) {
                    if (f.tap_layers[k] == (int32_t) (il + 1)) {
                        fuse_next = false;
                    }
                }
            }
            if (fuse_next) {
                hc_combine_norm(V.layers[il + 1].hc_attn_norm);
                pre_normed = true;
            } else {
                hc_combine();
                pre_normed = false;
            }
        }
    }

    void run_tail_last_h() {
        if (f.v_ready && !is_batched() && T >= 2 && T <= 8 && f.v_res != nullptr) {
            f.ops->copy(f.L, f.v_res, B(B_RES), (size_t) ((T - 1) * d.D) * sizeof(float));
        }
        // last_h: the residual of the last input (the MTP block's h); with MTP the block's h rows first: the
        // slot's last_h before this step, then the residuals of inputs 0 .. T-2 (q4_ref.cpp forward, draft-mtp)
        if (is_batched()) {
            if (f.sl->last_h != q4_none) {
                for (int64_t t = 0; t < T; ++t) {
                    uint8_t * lh = f.state + (uint64_t) f.b_slot[(size_t) t] * f.sl->slot_bytes + f.sl->last_h;
                    if (f.mtp) {
                        f.ops->copy(f.L, B(B_HIN) + t * d.D, lh, (size_t) d.D * sizeof(float));
                    }
                    f.ops->copy(f.L, lh, B(B_RES) + t * d.D, (size_t) d.D * sizeof(float));
                }
            } else if (f.mtp) {
                throw error("GPU backend: the MTP block needs the slot's last_h");
            }
        } else if (f.sl->last_h != q4_none && f.head_fast) {
            q4a_fb lh = fb0(q4fb_last_h);
            lh.n      = (int32_t) d.D;
            lh.a      = B(B_RES);
            lh.y      = f.mtp ? B(B_HIN) : nullptr;
            lh.st     = state_at(f.sl->last_h);
            f.fb->fb(f.L, lh);
            if (f.win != nullptr && (st.flags & q4_step_window) != 0 && T > 1) {
                for (int64_t t = 0; t + 1 < T; ++t) {
                    f.ops->copy(f.L, f.win + (uint64_t) t * f.sl->slot_bytes + f.sl->last_h, B(B_RES) + t * d.D,
                                (size_t) d.D * sizeof(float));
                }
            }
        } else {
            uint8_t * last_h = f.sl->last_h != q4_none ? f.state + (uint64_t) st.slot * f.sl->slot_bytes + f.sl->last_h
                                                       : nullptr;
            if (f.mtp) {
                if (last_h == nullptr) {
                    throw error("GPU backend: the MTP block needs the slot's last_h");
                }
                f.ops->copy(f.L, B(B_HIN), last_h, (size_t) d.D * sizeof(float));
                if (T > 1) {
                    f.ops->copy(f.L, B(B_HIN) + d.D, B(B_RES), (size_t) ((T - 1) * d.D) * sizeof(float));
                }
            }
            if (last_h != nullptr) {
                f.ops->copy(f.L, last_h, B(B_RES) + (T - 1) * d.D, (size_t) d.D * sizeof(float));
                if (f.win != nullptr && (st.flags & q4_step_window) != 0 && T > 1) {
                    for (int64_t t = 0; t + 1 < T; ++t) {
                        f.ops->copy(f.L, f.win + (uint64_t) t * f.sl->slot_bytes + f.sl->last_h, B(B_RES) + t * d.D,
                                    (size_t) d.D * sizeof(float));
                    }
                }
            }
        }
    }

    void run_tail_logits() {
        if (st.n_out <= 0) {
            return;
        }
        const q4w_views & V       = views();
        const int64_t     r0      = T - st.n_out;
        const int64_t     ldy_out = f.tp_vn > 0 ? (int64_t) f.tp_vn : (int64_t) hp.n_vocab;
        hc_mix(B(B_RES) + r0 * d.D, st.n_out, V.head_norm, V.head_down, V.head_up, q4_wdesc{}, q4_wdesc{}, 0,
               B(B_CUR), false);
        mmc(q4fast_head, V.output, B(B_CUR), d.E, st.n_out, f.logits, ldy_out);
    }

    void run_tail() {
        flush_combine();
        if (!f.last && !f.tp_head && !f.tp_mtp) {
            return;
        }
        if (f.last || f.tp_mtp) {
            run_tail_last_h();
        }
        if (f.last || f.tp_head) {
            run_tail_logits();
        }
        if (f.mtp) {
            mtp_block(B(B_HIN), nullptr);
        }
    }

    void run() {
        // Keep hybrid prefill CPU workers warm between consecutive MoE layers (~3 ms apart) to avoid 44-thread
        // futex wakeup latency on every layer; restore default spin window immediately when prefill returns.
        struct spin_guard {
            q4::thread_pool * pool = nullptr;
            int64_t           prev = 50;
            ~spin_guard() {
                if (pool != nullptr) {
                    pool->set_spin_us(prev);
                }
            }
        } sg;
        if (f.tp_n <= 1 && T >= 32 && f.pf_cpu != nullptr && f.cpu_pool != nullptr && f.tiers != nullptr &&
            f.tiers->n_ram() > 0 && std::getenv("MAYA_Q4_POOL_SPIN_US") == nullptr) {
            sg.pool = f.cpu_pool;
            sg.prev = f.cpu_pool->set_spin_us(5000);
        }
        run_embed();
        const uint32_t il_end = f.il1 < 0 ? hp.n_layer : (uint32_t) f.il1;
        for (uint32_t il = (uint32_t) f.il0; il < il_end; ++il) {
            run_layer_attn(il);
            run_layer_moe(il);
            run_layer_post(il);
        }
        run_tail();
    }

    // ---- the MTP block (q4_ref.cpp mtp_ubatch): input t's token row (the record's; the block of the model file
    // drafts with the trunk's embedding) with the hc-wide h_in[t]; the attention layer n_layer with its own experts.
    // Split into attn / moe / post phases so Tensor Parallel inserts AllReduces between phases cleanly.
    void mtp_block_attn(const float * h_in) {
        const q4w_views & V  = views();
        const uint32_t    il = hp.n_layer;
        if (V.layers.size() <= il) {
            throw error("GPU backend: the MTP block is not on the device");
        }
        const q4w_layer & L = V.layers[il];
        if (L.recr || L.ple) {
            throw error("GPU backend: an MTP block with a recurrent or PLE layer is not built");
        }
        const float * e = reinterpret_cast<const float *>(f.rec + st.off_embd);
        if (f.head_fast && groups_of(L.hnorm) == d.hc) {
            q4a_head ha{};
            ha.seq    = seq();
            ha.hc     = (int32_t) d.hc;
            ha.n_embd = (int32_t) d.E;
            ha.h      = h_in;
            ha.e      = e;
            ha.hnorm  = L.hnorm.data;
            ha.enorm  = L.enorm.data;
            ha.eps    = hp.f_norm_rms_eps;
            ha.cat    = B(B_CAT);
            f.ops->mtp_in(f.L, ha);
        } else {
            norm(h_in, d.E, B(B_XN), d.E, T * d.hc, d.E, L.hnorm, groups_of(L.hnorm));  // hnorm over each stream
            norm(e, d.E, B(B_CUR), d.E, T, d.E, L.enorm, 1);                           // enorm over the embedding
            q4a_fb c = fb0(q4fb_mtp_cat);
            c.n      = (int32_t) d.E;
            c.a      = B(B_CUR);
            c.b      = B(B_XN);
            c.y      = B(B_CAT);
            f.fb->fb(f.L, c);
        }
        if (L.eh_proj.data != nullptr || L.eh_proj.experts != nullptr) {
            mmc(q4fast_mtp, L.eh_proj, B(B_CAT), 2 * d.E, T * d.hc, B(B_RES), d.E);  // eh_proj per stream
        } else {
            // eh_proj in two halves whose outputs add (an EXL3 model's: q4_model.h), over the two halves of each row
            // of [e; h]; B_XN (hnorm, already in B_CAT) takes the second product
            mmc(q4fast_mtp, L.eh_proj_e, B(B_CAT), 2 * d.E, T * d.hc, B(B_RES), d.E);
            mmc(q4fast_mtp, L.eh_proj_h, B(B_CAT) + d.E, 2 * d.E, T * d.hc, B(B_XN), d.E);
            elem(q4_elem_add, B(B_RES), d.E, B(B_XN), d.E, B(B_RES), d.E, T * d.hc, d.E);
        }
        hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
               L.hc_attn_n_lo, B(B_CUR), true);
        attn((int) il, L);
    }

    void mtp_block_moe() {
        const uint32_t    il = hp.n_layer;
        const q4w_layer & L  = views().layers[il];
        defer_combine();
        hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo,
               B(B_CUR), true);
        moe((int) il, L);
    }

    void mtp_block_post(float * h_out, int32_t draft_vocab = 0) {
        const q4w_views & V  = views();
        const uint32_t    il = hp.n_layer;
        const q4w_layer & L  = V.layers[il];
        hc_combine();
        if (h_out != nullptr) {
            float * row = B(B_RES) + (T - 1) * d.D;
            f.ops->copy(f.L, h_out, row, (size_t) d.D * sizeof(float));
            if (f.last || f.tp_head) {
                const int64_t ldy_out = f.tp_vn > 0 ? (int64_t) f.tp_vn : (int64_t) hp.n_vocab;
                hc_mix(row, 1, L.head_norm, L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, 0, B(B_CUR), false);
                if (draft_vocab > 0 && draft_vocab < V.output.n_out && (draft_vocab & 127) == 0 && f.exl3_fast &&
                    exl3_fast_mat_ok(V.output)) {
                    q4_wdesc w_sub  = V.output;
                    w_sub.row_n_out = V.output.n_out;
                    w_sub.n_out     = draft_vocab;
                    mmc(q4fast_head, w_sub, B(B_CUR), d.E, 1, f.logits, ldy_out);
                } else {
                    mmc(q4fast_head, V.output, B(B_CUR), d.E, 1, f.logits, ldy_out);
                }
            }
        }
    }

    void mtp_block(const float * h_in, float * h_out, int32_t draft_vocab = 0) {
        mtp_block_attn(h_in);
        mtp_block_moe();
        mtp_block_post(h_out, draft_vocab);
    }
};

void tp_allreduce_blk(const std::vector<q4_fwd *> & ranks, std::vector<runner> & rs, int64_t T, int64_t E) {
    const size_t N     = ranks.size();
    q4_dev_ops * ops   = ranks[0]->ops;
    const size_t bytes = (size_t) (T * E) * sizeof(float);
    if (N == 2) {
        const q4_launch c0 = ranks[0]->L, c1 = ranks[1]->L;
        const q4_launch cp0{c0.dev, q4_queue_copy}, cp1{c1.dev, q4_queue_copy};
        const int       ev0 = ops->event_record(c0);
        const int       ev1 = ops->event_record(c1);
        ops->event_wait(cp0, ev0);
        ops->event_wait(cp0, ev1);
        ops->event_wait(cp1, ev1);
        ops->event_wait(cp1, ev0);
        ops->copy_peer_on(cp0, c1.dev, ranks[1]->tp_peer, rs[0].B(B_BLK), bytes);
        ops->copy_peer_on(cp1, c0.dev, ranks[0]->tp_peer, rs[1].B(B_BLK), bytes);
        const int evc0 = ops->event_record(cp0);
        const int evc1 = ops->event_record(cp1);
        ops->event_wait(c0, evc0);
        ops->event_wait(c1, evc1);
        ops->event_free(ev0);
        ops->event_free(ev1);
        ops->event_free(evc0);
        ops->event_free(evc1);
        rs[0].elem(q4_elem_add, rs[0].B(B_BLK), E, ranks[0]->tp_peer, E, rs[0].B(B_BLK), E, T, E);
        rs[1].elem(q4_elem_add, rs[1].B(B_BLK), E, ranks[1]->tp_peer, E, rs[1].B(B_BLK), E, T, E);
    } else {
        for (size_t r = 1; r < N; ++r) {
            ops->copy_peer(ranks[0]->L.dev, ranks[0]->tp_peer, ranks[r]->L.dev, rs[r].B(B_BLK), bytes);
            rs[0].elem(q4_elem_add, rs[0].B(B_BLK), E, ranks[0]->tp_peer, E, rs[0].B(B_BLK), E, T, E);
        }
        for (size_t r = 1; r < N; ++r) {
            ops->copy_peer(ranks[r]->L.dev, rs[r].B(B_BLK), ranks[0]->L.dev, rs[0].B(B_BLK), bytes);
        }
    }
}

}  // namespace

std::vector<uint64_t> q4_dev_forward_bufs(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx, bool mtp) {
    const dims    d = dims_of(hp, T_cap, n_ctx);
    const int64_t T = T_cap, S = T * std::max<int64_t>(d.k0, 1);
    std::vector<uint64_t> n((size_t) B_N, 1);
    auto set = [&](int i, int64_t v) { n[(size_t) i] = (uint64_t) std::max<int64_t>(v, 1); };
    set(B_RES, T * d.D);
    set(B_CUR, T * d.E);
    set(B_BLK, T * d.E);
    set(B_INJ, T * d.hc);
    set(B_INJ2, T * d.hc);
    set(B_XN, T * d.D);
    set(B_LO, T * std::max<int64_t>(d.lo_max, 64));
    set(B_QF, T * 2 * d.nq_max);
    set(B_Q, T * d.nq_max);
    set(B_K, T * d.nkv_max);
    set(B_V, T * d.nkv_max);
    set(B_ATT, T * d.nq_max);
    set(B_KRAW, T * d.idim);
    set(B_QI, T * d.ih * d.idim);
    set(B_GATE, T * std::max<int64_t>(d.D, d.nq_max));
    const int64_t Ta = std::min<int64_t>(T, q4a_attn_ta);  // the attention's sub-batch
    set(B_SCORE, Ta * d.npad);
    set(B_PART, Ta * (d.nq_max / std::max<int64_t>(d.hd, 1)) * q4a_attn_slots * (d.hd + 2));
    set(B_QKVZ, T * std::max<int64_t>(d.cd + d.vd, d.nq_max));
    set(B_BA, T * 2 * d.Hv);
    set(B_X, T * d.cd);
    set(B_BETA, T * d.Hv);
    set(B_G, T * d.Hv);
    set(B_O, T * d.vd);
    set(B_Y, T * d.vd);
    set(B_RL, T * d.ne);
    set(B_XS, S * d.E);
    set(B_ACT, S * d.nff_max);
    set(B_GU, S * 2 * d.nff_max);  // the routed experts' gate | up rows, side by side (q4fast_experts)
    set(B_DOWN, S * d.E);
    set(B_SHGU, T * 2 * d.nsh);
    set(B_SHACT, T * d.nsh);
    set(B_SH, T * d.E);
    set(B_SG, 2 * T);  // the shared gate's logits, then its sigmoid at T_cap
    const bool ple = hp.has_ple();
    set(B_PKEY, ple ? T * d.D : 1);
    set(B_PVAL, ple ? T * d.E : 1);
    set(B_PKEYN, ple ? T * d.D : 1);
    set(B_PQ, ple ? T * d.D : 1);
    set(B_PGATE, ple ? T * d.hc : 1);
    set(B_PGATED, ple ? T * d.D : 1);
    set(B_PNORM, ple ? T * d.D : 1);
    set(B_HIN, mtp ? T * d.D : 1);
    set(B_CAT, mtp ? T * 2 * d.D : 1);
    set(B_HD, mtp ? 2 * d.D : 1);
    return n;
}

std::vector<uint64_t> q4_dev_forward_bufs(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp) {
    return q4_dev_forward_bufs(m.hp(), T_cap, n_ctx, mtp);
}

namespace {

uint64_t forward_arena_layout(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx, bool mtp,
                              std::vector<uint64_t> * offs, bool compact_moe) {
    std::vector<uint64_t> sz = q4_dev_forward_bufs(hp, T_cap, n_ctx, mtp);
    if (compact_moe && T_cap > 8) {
        // Fast EXL3 MoE prefill reads B_CUR directly and fuses gate+up -> SwiGLU -> act_i8 without B_XS or B_GU.
        const dims    d   = dims_of(hp, T_cap, n_ctx);
        const int64_t Sd  = 8 * d.k0;
        sz[(size_t) B_XS] = (uint64_t) (Sd * d.E);
        sz[(size_t) B_GU] = (uint64_t) (Sd * 2 * d.nff_max);
    }
    if (offs != nullptr) {
        offs->assign((size_t) B_N, 0);
    }
    const auto al64 = [](uint64_t n) { return (n + 63u) & ~(uint64_t) 63u; };
    auto place = [&](uint64_t & cur, int idx) {
        if (offs != nullptr) {
            (*offs)[(size_t) idx] = cur;
        }
        cur += al64(sz[(size_t) idx]);
    };

    // 1. Persistent buffers live across sub-blocks and layers.
    uint64_t base = 0;
    for (int idx : {B_RES, B_CUR, B_BLK, B_INJ, B_INJ2, B_HD}) {
        place(base, idx);
    }

    // 2. Disjoint sub-block groups overlay the same arena starting at `base`:
    //    - B_GATE starts at `base` for both HC and Attention (no overlap with B_XN/B_LO, B_HIN/B_CAT, or B_QF..B_PART).
    uint64_t g_hc = base;
    for (int idx : {B_GATE, B_XN, B_LO}) {
        place(g_hc, idx);
    }
    //    - MTP tail buffers (B_HIN lives across head hc_mix using B_GATE; B_CAT only during eh_proj before MTP layers).
    uint64_t g_mtp = base + al64(sz[(size_t) B_GATE]);
    for (int idx : {B_HIN, B_CAT}) {
        place(g_mtp, idx);
    }
    //    - Attention uses B_GATE (never B_QKVZ).
    uint64_t g_attn = base + al64(sz[(size_t) B_GATE]);
    for (int idx : {B_QF, B_Q, B_K, B_V, B_ATT, B_KRAW, B_QI, B_SCORE, B_PART}) {
        place(g_attn, idx);
    }
    //    - GDN uses B_QKVZ (never B_GATE).
    uint64_t g_gdn = base;
    for (int idx : {B_QKVZ, B_BA, B_X, B_BETA, B_G, B_O, B_Y}) {
        place(g_gdn, idx);
    }
    //    - MoE (place B_DOWN last so its unused FP16 second half + arena tail form a contiguous idle DMA stage)
    uint64_t g_moe = base;
    for (int idx : {B_RL, B_XS, B_GU, B_ACT, B_SHGU, B_SHACT, B_SH, B_SG, B_DOWN}) {
        place(g_moe, idx);
    }
    //    - PLE
    uint64_t g_ple = base;
    for (int idx : {B_PKEY, B_PVAL, B_PKEYN, B_PQ, B_PGATE, B_PGATED, B_PNORM}) {
        place(g_ple, idx);
    }

    return std::max({g_hc, g_mtp, g_attn, g_gdn, g_moe, g_ple});
}

}  // namespace

uint64_t q4_dev_forward_arena_floats(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx, bool mtp,
                                     bool compact_moe) {
    return forward_arena_layout(hp, T_cap, n_ctx, mtp, nullptr, compact_moe);
}

void q4_dev_forward_bind(const q4::hparams & hp, int32_t T_cap, int64_t n_ctx, bool mtp, float * arena,
                         std::vector<float *> & out_buf, bool compact_moe) {
    std::vector<uint64_t> offs;
    (void) forward_arena_layout(hp, T_cap, n_ctx, mtp, &offs, compact_moe);
    out_buf.resize((size_t) B_N, nullptr);
    for (int i = 0; i < B_N; ++i) {
        out_buf[(size_t) i] = arena + offs[(size_t) i];
    }
}

int64_t q4_dev_forward_ints(const q4::model & m, int32_t T_cap, int64_t n_ctx) {
    const dims d = dims_of(m.hp(), T_cap, n_ctx);
    // the selection, the picked pools and their counts; then the prefill MoE's dispatch (4.7): the experts' counts,
    // their tiles and the slot lists of the chunk
    return (int64_t) T_cap * (std::max<int64_t>(d.k0, 1) + d.n_top_max + 1) + std::max<int64_t>(d.ne, 1) +
           3 * (int64_t) q4a_moe_tile_cap(T_cap, (int32_t) std::max<int64_t>(d.k0, 1), (int32_t) d.ne) +
           (int64_t) T_cap * std::max<int64_t>(d.k0, 1);
}

float * q4_dev_mtp_h(q4_fwd & f, int which) {
    if (!f.mtp || (int) f.buf.size() != B_N) {
        return nullptr;
    }
    return f.buf[(size_t) B_HD] + (int64_t) (which & 1) * f.m->hp().hc_dim();
}

float * q4_dev_res(q4_fwd & f) {
    if ((int) f.buf.size() != B_N) {
        throw q4::error("GPU backend: the forward's scratch is not allocated");
    }
    return f.buf[(size_t) B_RES];
}

void q4_dev_mtp_step(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out, int32_t draft_vocab) {
    if (f.fb == nullptr || !f.mtp || (int) f.buf.size() != B_N) {
        throw q4::error("GPU backend: the MTP block is not set up");
    }
    if (st.T != 1 || h_in == nullptr || h_out == nullptr) {
        throw q4::error("GPU backend: an MTP draft step takes one input and its h rows");
    }
    const q4::hparams & hp = f.hp_ov ? *f.hp_ov : f.m->hp();
    runner              r{f, st, hp, dims_of(hp, f.T_cap, f.n_ctx), st.T};
    if (f.cell_pos != nullptr) {
        r.cell_pos();
    }
    r.mtp_block(h_in, h_out, draft_vocab);
}

void q4_dev_forward_step(q4_fwd & f, const q4_step & st) {
    if (f.fb == nullptr) {
        throw q4::error("GPU backend: the device library has no fallback kernels");
    }
    const q4::hparams & hp = f.hp_ov ? *f.hp_ov : f.m->hp();
    runner              r{f, st, hp, dims_of(hp, f.T_cap, f.n_ctx), st.T};
    if ((int) f.buf.size() != B_N) {
        throw q4::error("GPU backend: the forward's scratch is not allocated");
    }
    r.run();
}

void q4_dev_forward_step_tp(const std::vector<q4_fwd *> & ranks, const q4_step & st) {
    const size_t N = ranks.size();
    if (N < 2) {
        if (N == 1) {
            q4_dev_forward_step(*ranks[0], st);
        }
        return;
    }
    std::vector<runner> rs;
    rs.reserve(N);
    for (size_t r = 0; r < N; ++r) {
        q4_fwd & f = *ranks[r];
        if (f.fb == nullptr || (int) f.buf.size() != B_N || f.tp_peer == nullptr) {
            throw q4::error("GPU backend: Tensor Parallel rank is not initialised");
        }
        const q4::hparams & hp = f.hp_ov ? *f.hp_ov : f.m->hp();
        rs.push_back(runner{f, st, hp, dims_of(hp, f.T_cap, f.n_ctx), st.T});
    }

    const int64_t  T  = st.T;
    const int64_t  E  = rs[0].d.E;
    const uint32_t nl = rs[0].hp.n_layer;

    for (size_t r = 0; r < N; ++r) {
        rs[r].run_embed();
    }
    for (uint32_t il = 0; il < nl; ++il) {
        const q4w_layer & L0 = rs[0].views().layers[il];
        const bool ar_attn =
            L0.recr ? ranks[0]->tp_gdn : (il < ranks[0]->tp_attn.size() && ranks[0]->tp_attn[il] != 0);
        for (size_t r = 0; r < N; ++r) {
            rs[r].run_layer_attn(il);
        }
        if (ar_attn) {
            tp_allreduce_blk(ranks, rs, T, E);
        }
        for (size_t r = 0; r < N; ++r) {
            rs[r].run_layer_moe(il);
        }
        tp_allreduce_blk(ranks, rs, T, E);
        for (size_t r = 0; r < N; ++r) {
            rs[r].run_layer_post(il);
        }
    }
    for (size_t r = 0; r < N; ++r) {
        rs[r].flush_combine();
    }
    for (size_t r = 0; r < N; ++r) {
        if (ranks[r]->last || ranks[r]->tp_mtp) {
            rs[r].run_tail_last_h();
        }
        if (ranks[r]->last || ranks[r]->tp_head) {
            rs[r].run_tail_logits();
        }
    }
    if (ranks[0]->mtp) {
        if (ranks[0]->tp_mtp) {
            const uint32_t il_mtp = nl;
            const bool     ar_mtp = il_mtp < ranks[0]->tp_attn.size() && ranks[0]->tp_attn[il_mtp] != 0;
            for (size_t r = 0; r < N; ++r) {
                rs[r].mtp_block_attn(rs[r].B(B_HIN));
            }
            if (ar_mtp) {
                tp_allreduce_blk(ranks, rs, T, E);
            }
            for (size_t r = 0; r < N; ++r) {
                rs[r].mtp_block_moe();
            }
            tp_allreduce_blk(ranks, rs, T, E);
            for (size_t r = 0; r < N; ++r) {
                rs[r].mtp_block_post(nullptr);
            }
        } else {
            rs[0].mtp_block(rs[0].B(B_HIN), nullptr);
        }
    }
}

uint32_t q4_dev_forward_step_tp_rank(q4_fwd & f, const q4_step & st) {
    if (f.fb == nullptr || (int) f.buf.size() != B_N || f.tp_n != 2 || f.tp_ar_data == nullptr ||
        f.tp_ar_flags == nullptr || f.tp_ar_stride == 0) {
        throw q4::error("GPU backend: TP=2 graph rank is not initialised");
    }
    const q4::hparams & hp = f.hp_ov ? *f.hp_ov : f.m->hp();
    runner              r{f, st, hp, dims_of(hp, f.T_cap, f.n_ctx), st.T};
    uint32_t            ar_site = 0;
    auto                emit_ar = [&]() {
        q4a_tp_ar2 a{};
        a.local    = r.B(B_BLK);
        a.data     = f.tp_ar_data;
        a.flags    = f.tp_ar_flags;
        a.step     = reinterpret_cast<const q4_step *>(f.rec);
        a.site     = ar_site++;
        a.rank     = f.tp_rank;
        a.n_floats = (int32_t) (st.T * r.d.E);
        a.stride   = f.tp_ar_stride;
        f.ops->tp_ar2(f.L, a);
    };
    r.run_embed();
    const uint32_t nl = hp.n_layer;
    for (uint32_t il = 0; il < nl; ++il) {
        const q4w_layer & L0 = r.views().layers[il];
        const bool ar_attn = L0.recr ? f.tp_gdn : (il < f.tp_attn.size() && f.tp_attn[il] != 0);
        r.run_layer_attn(il);
        if (ar_attn) {
            emit_ar();
        }
        r.run_layer_moe(il);
        emit_ar();
        r.run_layer_post(il);
    }
    r.flush_combine();
    if (f.last || f.tp_mtp) {
        r.run_tail_last_h();
    }
    if (f.last || f.tp_head) {
        r.run_tail_logits();
    }
    if (f.mtp) {
        if (f.tp_mtp) {
            const uint32_t il_mtp = nl;
            const bool     ar_mtp = il_mtp < f.tp_attn.size() && f.tp_attn[il_mtp] != 0;
            r.mtp_block_attn(r.B(B_HIN));
            if (ar_mtp) {
                emit_ar();
            }
            r.mtp_block_moe();
            emit_ar();
            r.mtp_block_post(nullptr);
        } else if (f.last) {
            r.mtp_block(r.B(B_HIN), nullptr);
        }
    }
    return ar_site;
}

uint32_t q4_dev_mtp_step_tp_rank(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out) {
    if (f.fb == nullptr || !f.mtp || !f.tp_mtp || (int) f.buf.size() != B_N || f.tp_n != 2 ||
        f.tp_ar_data == nullptr || f.tp_ar_flags == nullptr || f.tp_ar_stride == 0) {
        throw q4::error("GPU backend: TP=2 graph MTP rank is not initialised");
    }
    if (st.T != 1 || h_in == nullptr || h_out == nullptr) {
        throw q4::error("GPU backend: an MTP draft step takes one input and its h rows");
    }
    const q4::hparams & hp = f.hp_ov ? *f.hp_ov : f.m->hp();
    runner              r{f, st, hp, dims_of(hp, f.T_cap, f.n_ctx), st.T};
    uint32_t            ar_site = 0;
    auto                emit_ar = [&]() {
        q4a_tp_ar2 a{};
        a.local    = r.B(B_BLK);
        a.data     = f.tp_ar_data;
        a.flags    = f.tp_ar_flags;
        a.step     = reinterpret_cast<const q4_step *>(f.rec);
        a.site     = ar_site++;
        a.rank     = f.tp_rank;
        a.n_floats = (int32_t) (st.T * r.d.E);
        a.stride   = f.tp_ar_stride;
        f.ops->tp_ar2(f.L, a);
    };
    const uint32_t il_mtp = hp.n_layer;
    const bool     ar_mtp = il_mtp < f.tp_attn.size() && f.tp_attn[il_mtp] != 0;
    r.mtp_block_attn(h_in);
    if (ar_mtp) {
        emit_ar();
    }
    r.mtp_block_moe();
    emit_ar();
    r.mtp_block_post(h_out);
    return ar_site;
}

void q4_dev_mtp_step_tp(const std::vector<q4_fwd *> & ranks, const q4_step & st,
                        const std::vector<const float *> & h_in, const std::vector<float *> & h_out) {
    const size_t N = ranks.size();
    if (N < 2) {
        if (N == 1) {
            q4_dev_mtp_step(*ranks[0], st, h_in[0], h_out[0]);
        }
        return;
    }
    if (st.T != 1 || h_in.size() != N || h_out.size() != N) {
        throw q4::error("GPU backend: TP MTP draft step requires T=1 and per-rank h_in/h_out");
    }
    std::vector<runner> rs;
    rs.reserve(N);
    for (size_t r = 0; r < N; ++r) {
        q4_fwd & f = *ranks[r];
        if (f.fb == nullptr || !f.mtp || !f.tp_mtp || (int) f.buf.size() != B_N || f.tp_peer == nullptr) {
            throw q4::error("GPU backend: Tensor Parallel MTP rank is not initialised");
        }
        const q4::hparams & hp = f.hp_ov ? *f.hp_ov : f.m->hp();
        rs.push_back(runner{f, st, hp, dims_of(hp, f.T_cap, f.n_ctx), st.T});
    }
    const int64_t  T      = st.T;
    const int64_t  E      = rs[0].d.E;
    const uint32_t il_mtp = rs[0].hp.n_layer;
    const bool     ar_mtp = il_mtp < ranks[0]->tp_attn.size() && ranks[0]->tp_attn[il_mtp] != 0;
    for (size_t r = 0; r < N; ++r) {
        rs[r].mtp_block_attn(h_in[r]);
    }
    if (ar_mtp) {
        tp_allreduce_blk(ranks, rs, T, E);
    }
    for (size_t r = 0; r < N; ++r) {
        rs[r].mtp_block_moe();
    }
    tp_allreduce_blk(ranks, rs, T, E);
    for (size_t r = 0; r < N; ++r) {
        rs[r].mtp_block_post(h_out[r]);
    }
}
