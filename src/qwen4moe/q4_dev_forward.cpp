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
#include "q4_route.h"

#include "gpu/q4a_gdn.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_norm.h"
#include "q4_dev_tiers.h"
#include "q4_model.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

namespace {

using q4::error;

// the scratch buffers, in q4_fwd::buf order
enum : int {
    B_RES, B_CUR, B_BLK, B_INJ, B_XN, B_LO, B_GATE,                            // trunk, HC
    B_QF, B_Q, B_K, B_V, B_ATT, B_KRAW, B_QI, B_SCORE,                          // attention, QSA
    B_QKVZ, B_BA, B_X, B_BETA, B_G, B_O, B_Y,                                   // GDN
    B_RL, B_XS, B_GU, B_ACT, B_DOWN, B_SHGU, B_SHACT, B_SH, B_SG,               // MoE
    B_PKEY, B_PVAL, B_PKEYN, B_PQ, B_PGATE, B_PGATED, B_PNORM,                  // PLE
    B_HIN, B_CAT, B_HD,                                                         // MTP: h rows, [e; h], draft h
    B_N
};

uint32_t kpool_pad(uint32_t n_pool) {  // the reference's padded pool count (llama.cpp's one-sequence layout)
    const uint32_t p = ((n_pool + 1 + 63) / 64) * 64;
    return std::max<uint32_t>(64u, p);
}

struct dims {
    int64_t E, hc, D, nq_max, nkv_max, hd, ih, idim, cd, vd, Hv, ne, k0, nff_max, nsh, lo_max, kp, npad;
};

dims dims_of(const q4::model & m, int32_t T_cap, int64_t n_ctx) {
    const q4::hparams & hp = m.hp();
    dims                d{};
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
    (void) T_cap;
    return d;
}

// a 2-D view of expert e of a 3-D expert descriptor (an expert table: its address from the tiers, q4_dev_tiers.h)
q4_wdesc expert_view(const q4_fwd & f, const q4_wdesc & w, int64_t e) {
    q4_wdesc v = w;
    if (w.experts != nullptr) {
        if (f.tiers == nullptr) {
            throw error("GPU backend: an expert table without its tiers");
        }
        v.data    = f.tiers->expert(w.experts, e);
        v.experts = nullptr;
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

    float * B(int i) const { return f.buf[(size_t) i]; }

    void mm(const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y, int64_t ldy, int32_t epi = 0,
            float alpha = 1.0f, int32_t n_lo = 0, float * y2 = nullptr, int64_t ldy2 = 0,
            const int32_t * cols = nullptr, const uint8_t * w_hi = nullptr) {
        mm_on(f.L, w, x, ldx, Tn, y, ldy, epi, alpha, n_lo, y2, ldy2, cols, w_hi);
    }

    // the same on another device's queue (a helper device's experts)
    void mm_on(const q4_launch & l, const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y,
               int64_t ldy, int32_t epi = 0, float alpha = 1.0f, int32_t n_lo = 0, float * y2 = nullptr,
               int64_t ldy2 = 0, const int32_t * cols = nullptr, const uint8_t * w_hi = nullptr) {
        if (w.data == nullptr) {
            throw error("GPU backend: a weight the step needs is not on the device");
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
        a.op   = op;
        a.T    = (int32_t) T;
        a.n0   = st.n0;
        a.slot = st.slot;
        a.hc   = (int32_t) d.hc;
        return a;
    }

    q4a_state state_at(uint64_t off) const {
        q4a_state s{};
        s.base       = f.state;
        s.slot_bytes = f.sl->slot_bytes;
        s.off        = off;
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
        k.n_ctx      = f.n_ctx;
        return k;
    }

    int32_t groups_of(const q4w_vec & w) const { return w.n >= d.hc * d.E ? (int32_t) d.hc : 1; }

    // the stream mixer (q4_ref.cpp hc_mix): grouped norm, low-rank down (+ inject), up, sigmoid-gated stream mean
    void hc_mix(const float * res, int64_t Tn, const q4w_vec & nw, const q4_wdesc & down, const q4_wdesc & up,
                const q4_wdesc & inj, const q4_wdesc & di, int32_t di_lo, float * mixed, float * inject) {
        const float inv_hc = 1.0f / (float) d.hc;
        norm(res, d.E, B(B_XN), d.E, Tn * d.hc, d.E, nw, groups_of(nw));
        int64_t n_lo = 0;
        // down and inject of one input in one launch when they have one type and width (the backend's split rows):
        // each row's dot and epilogue are the two launches' (silu(v / hc) for down, v / hc into inject)
        const bool split = di.data == nullptr && inj.data != nullptr && inject != nullptr && f.ops->mm_split_built() &&
                           inj.type == down.type && inj.n_in == down.n_in && inj.row_bytes == down.row_bytes &&
                           inj.experts == nullptr && down.experts == nullptr && inj.expert_stride == 0 &&
                           down.expert_stride == 0 && down.suh == nullptr && inj.n_out == d.hc;
        if (di.data != nullptr) {
            n_lo = di_lo;
            mm(di, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo, inject, d.hc);
        } else if (split) {
            n_lo           = down.n_out;
            q4_wdesc both  = down;
            both.n_out     = down.n_out + inj.n_out;
            mm(both, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo, inject, d.hc,
               nullptr, inj.data);
        } else {
            n_lo = down.n_out;
            mm(down, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo);
        }
        if (n_lo > std::max<int64_t>(d.lo_max, 64)) {
            throw error("GPU backend: an HC down projection of " + std::to_string(n_lo) + " rows exceeds its buffer");
        }
        mm(up, B(B_LO), n_lo, Tn, B(B_GATE), d.D);
        q4a_fb a = fb0(q4fb_hc_mix);
        a.T      = (int32_t) Tn;
        a.n      = (int32_t) d.E;
        a.a      = B(B_XN);
        a.b      = B(B_GATE);
        a.y      = mixed;
        a.alpha  = inv_hc;
        f.fb->fb(f.L, a);
        if (di.data == nullptr && inj.data != nullptr && inject != nullptr && !split) {
            mm(inj, B(B_XN), d.D, Tn, inject, d.hc, q4_epi_scale, inv_hc);
        }
    }

    void hc_combine() {
        q4a_fb a = fb0(q4fb_hc_combine);
        a.n      = (int32_t) d.E;
        a.a      = B(B_BLK);
        a.b      = B(B_INJ);
        a.y      = B(B_RES);
        f.fb->fb(f.L, a);
    }

    // ---- PLE (q4_ref.cpp ple_layer)
    void ple(const q4w_layer & L) {
        const float * emb = reinterpret_cast<const float *>(f.rec + st.off_ple);
        mm(L.ple_key, emb, d.E, T, B(B_PKEY), d.D);
        mm(L.ple_value, emb, d.E, T, B(B_PVAL), d.E);
        norm(B(B_PKEY), d.E, B(B_PKEYN), d.E, T * d.hc, d.E, L.ple_norm_key, groups_of(L.ple_norm_key));
        norm(B(B_RES), d.E, B(B_PQ), d.E, T * d.hc, d.E, L.ple_norm_query, groups_of(L.ple_norm_query));
        q4a_fb g = fb0(q4fb_ple_gate);
        g.n      = (int32_t) d.E;
        g.a      = B(B_PKEYN);
        g.b      = B(B_PQ);
        g.y      = B(B_PGATE);
        g.alpha  = 1.0f / std::sqrt((float) d.E);
        f.fb->fb(f.L, g);
        q4a_fb gd = fb0(q4fb_ple_gated);
        gd.n      = (int32_t) d.E;
        gd.a      = B(B_PVAL);
        gd.b      = B(B_PGATE);
        gd.y      = B(B_PGATED);
        f.fb->fb(f.L, gd);
        norm(B(B_PGATED), d.E, B(B_PNORM), d.E, T * d.hc, d.E, L.ple_norm_conv, groups_of(L.ple_norm_conv));
        q4a_fb c = fb0(q4fb_ple_conv);
        c.n      = (int32_t) d.D;
        c.a      = B(B_PNORM);
        c.c      = B(B_PGATED);
        c.y      = B(B_RES);
        c.w      = L.ple_conv1d.data;
        c.kern   = (int32_t) hp.ple_conv_kernel;
        c.dil    = (int32_t) hp.ple_ngram_size;
        c.hist   = (int32_t) hp.ple_hist();
        c.st     = state_at(f.sl->ple_hist);
        f.fb->fb(f.L, c);
    }

    // ---- gated DeltaNet (G9's kernels; q4_ref.cpp gdn_layer)
    void gdn(int il, const q4w_layer & L) {
        const int64_t ldq = d.cd + d.vd, ldb = 2 * d.Hv;
        if (L.qkvz.data != nullptr) {
            mm(L.qkvz, B(B_CUR), d.E, T, B(B_QKVZ), ldq);
        } else {
            mm(L.qkv, B(B_CUR), d.E, T, B(B_QKVZ), ldq);
            mm(L.z, B(B_CUR), d.E, T, B(B_QKVZ) + d.cd, ldq);
        }
        if (L.ba.data != nullptr) {
            mm(L.ba, B(B_CUR), d.E, T, B(B_BA), ldb);
        } else {
            mm(L.beta, B(B_CUR), d.E, T, B(B_BA), ldb);
            mm(L.alpha, B(B_CUR), d.E, T, B(B_BA) + d.Hv, ldb);
        }
        q4a_gdn g{};
        g.seq.step  = reinterpret_cast<const q4_step *>(f.rec);
        g.seq.rec   = f.rec;
        g.seq.T_cap = f.T_cap;
        g.st        = state_at(f.sl->conv[(size_t) il]);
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
        f.ops->gdn_conv(f.L, g);
        f.ops->gdn_prep(f.L, g);
        f.ops->gdn_scan(f.L, g);
        f.ops->gdn_out(f.L, g);
        mm(L.ssm_out, B(B_Y), d.vd, T, B(B_BLK), d.E);
    }

    // ---- attention, dense or QSA (q4_ref.cpp attn_layer)
    void attn(int il, const q4w_layer & L) {
        const int64_t nh = hp.n_head[(size_t) il], nkvh = hp.n_head_kv[(size_t) il], hd = d.hd;
        const int64_t nq = nh * hd, nkv = nkvh * hd;
        const float * rope = reinterpret_cast<const float *>(f.rec + st.off_rope);
        const q4a_kv  kv   = kv_of(il);
        const int32_t * picked = nullptr;
        int32_t         n_top  = 0;
        if (L.qsa) {
            mm(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
            const q4a_state pst = state_at(f.sl->pool[(size_t) il]);
            if (st.n_pools > st.pool0) {
                q4a_fb p  = fb0(q4fb_qsa_pool);
                p.n       = (int32_t) d.idim;
                p.a       = B(B_KRAW);
                p.w       = L.idx_k_norm.data;
                p.eps     = hp.f_norm_rms_eps;
                p.rope    = reinterpret_cast<const float *>(f.rec + st.off_rope_pool);
                p.n_rot   = (int32_t) hp.n_rot;
                p.kp      = (int32_t) d.kp;
                p.n_pools = st.n_pools;
                p.pool0   = st.pool0;
                p.kv      = kv;
                p.st      = pst;
                f.fb->fb(f.L, p);
            }
            q4a_fb k  = fb0(q4fb_qsa_keep);
            k.n       = (int32_t) d.idim;
            k.a       = B(B_KRAW);
            k.kp      = (int32_t) d.kp;
            k.n_pools = st.n_pools;
            k.kv      = kv;
            k.st      = pst;
            k.ka      = kraw_at(il);
            f.fb->fb(f.L, k);
            mm(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim);
            norm(B(B_QI), d.idim, B(B_QI), d.idim, T * d.ih, d.idim, L.idx_q_norm, 1, rope, (int32_t) d.ih);
            const int64_t n_pool = kpool_pad((uint32_t) st.n_pools);
            n_top                = (int32_t) std::min<int64_t>(n_pool, hp.indexer_top_k / d.kp);
            if (n_top >= st.n_pools) {
                n_top = 0;  // every visible pool is picked: the kept cells are every cell up to the query's
            } else {
                q4a_fb s  = fb0(q4fb_qsa_score);
                s.n       = (int32_t) d.ih;
                s.a       = B(B_QI);
                s.y       = B(B_SCORE);
                s.ldy     = (int32_t) n_pool;
                s.kp      = (int32_t) d.kp;
                s.n_pools = st.n_pools;
                s.alpha   = 1.0f / std::sqrt((float) d.idim);
                s.kv      = kv;
                s.kv.hd   = (int32_t) d.idim;
                f.fb->fb(f.L, s);
                f.h_f.resize((size_t) (T * n_pool));
                f.ops->copy(f.L, f.h_f.data(), B(B_SCORE), (size_t) (T * n_pool) * sizeof(float));
                f.h_i.assign((size_t) (T * n_top), -1);
                std::vector<int32_t> ord((size_t) n_pool);
                for (int64_t t = 0; t < T; ++t) {
                    const float * row = f.h_f.data() + t * n_pool;
                    std::iota(ord.begin(), ord.end(), 0);  // ggml_top_k: a partial sort of the indices
                    std::partial_sort(ord.begin(), ord.begin() + n_top, ord.end(),
                                      [row](int32_t a, int32_t b) { return row[a] > row[b]; });
                    std::vector<int32_t> pk;
                    for (int32_t j = 0; j < n_top; ++j) {
                        const int32_t pl = ord[(size_t) j];
                        if (pl >= 0 && pl < st.n_pools && row[pl] > -INFINITY) {
                            pk.push_back(pl);
                        }
                    }
                    std::sort(pk.begin(), pk.end());
                    std::copy(pk.begin(), pk.end(), f.h_i.begin() + t * n_top);
                }
                int32_t * dpick = f.dev_i32 + (int64_t) f.T_cap * d.k0;
                f.ops->copy(f.L, dpick, f.h_i.data(), f.h_i.size() * sizeof(int32_t));
                picked = dpick;
            }
        }
        mm(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq);
        norm(B(B_QF), 2 * hd, B(B_Q), hd, T * nh, hd, L.q_norm, 1, rope, (int32_t) nh);
        mm(L.wk, B(B_CUR), d.E, T, B(B_K), nkv);
        mm(L.wv, B(B_CUR), d.E, T, B(B_V), nkv);
        norm(B(B_K), hd, B(B_K), hd, T * nkvh, hd, L.k_norm, 1, rope, (int32_t) nkvh);
        q4a_fb w = fb0(q4fb_kv_write);
        w.n      = (int32_t) nkv;
        w.a      = B(B_K);
        w.b      = B(B_V);
        w.kv     = kv;
        f.fb->fb(f.L, w);
        q4a_fb a  = fb0(q4fb_attn);
        a.a       = B(B_Q);
        a.lda     = (int32_t) hd;
        a.b       = B(B_QF) + hd;
        a.ldb     = (int32_t) (2 * hd);
        a.y       = B(B_ATT);
        a.ldy     = (int32_t) hd;
        a.idx     = picked;
        a.n_top   = n_top;
        a.kp      = (int32_t) d.kp;
        a.n_pools = st.n_pools;
        a.nh      = (int32_t) nh;
        a.nkv     = (int32_t) nkvh;
        a.alpha   = 1.0f / std::sqrt((float) hd);
        a.kv      = kv;
        f.fb->fb(f.L, a);
        mm(L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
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
        q4a_fb g = fb0(q4fb_moe_gather);
        g.n      = (int32_t) d.E;
        g.k0     = (int32_t) k0;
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
            q4a_fb hg = fb0(q4fb_moe_gather);
            hg.n      = (int32_t) d.E;
            hg.k0     = (int32_t) k0;
            hg.a      = reinterpret_cast<const float *>(H.stage + q4_route_stage_cur);
            hg.y      = H.s_xs;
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
        q4a_fb g = fb0(q4fb_moe_gather);
        g.n      = (int32_t) d.E;
        g.k0     = (int32_t) k0;
        g.a      = B(B_CUR);
        g.y      = B(B_XS);
        f.fb->fb(f.L, g);
        const bool merged = L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr;
        // a helper's experts (queued first, so the helpers compute while device 0 runs its own): the layer's input
        // rows and the slot lists over, gather, gate / up, swiglu, down there
        auto on_helper = [&](int64_t e) { return any_h && f.helper_of[(size_t) il][(size_t) e] >= 0; };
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
                q4a_fb hg = fb0(q4fb_moe_gather);
                hg.n      = (int32_t) d.E;
                hg.k0     = (int32_t) k0;
                hg.a      = H.s_cur;
                hg.y      = H.s_xs;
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
                if (n == 0 || on_helper(e)) {
                    continue;
                }
                const q4_wdesc g = expert_view(f, L.gate_exps, e), u = expert_view(f, L.up_exps, e);
                gm.push_back({g.data, g.suh, g.svh, f.dev_i32 + b, B(B_GU), (int32_t) n, 0});
                gm.push_back({u.data, u.suh, u.svh, f.dev_i32 + b, B(B_GU) + nff, (int32_t) n, 0});
                max_t = std::max(max_t, (int32_t) n);
            }
            const size_t n_gu = gm.size();
            for (int64_t e = 0; e < ne; ++e) {
                const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                if (n > 0 && !on_helper(e)) {
                    const q4_wdesc w = expert_view(f, L.down_exps, e);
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
            if (n == 0 || on_helper(e)) {
                continue;
            }
            const int32_t * c = f.dev_i32 + b;
            if (merged) {
                mm(expert_view(f, L.gate_up_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
            } else {
                mm(expert_view(f, L.gate_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                mm(expert_view(f, L.up_exps, e), B(B_XS), d.E, n, B(B_GU) + nff, 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
            }
        }
        if (!grouped) {
            elem(q4_elem_swiglu, B(B_GU), 2 * nff, B(B_GU) + nff, 2 * nff, B(B_ACT), nff, T * k0, nff);
        }
        for (int64_t e = 0; e < ne && !grouped; ++e) {
            const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
            if (n > 0 && !on_helper(e)) {
                mm(expert_view(f, L.down_exps, e), B(B_ACT), nff, n, B(B_DOWN), d.E, 0, 1.0f, 0, nullptr, 0,
                   f.dev_i32 + b);
            }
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
        const int64_t k_il = std::min<int64_t>(k0, hp.n_expert_used[(size_t) il]);
        mm(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
        // a decode or verify step of EXL3 experts: routed on the device, no host round trip (moe_dev); else on the host
        const bool merged = L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr;
        if (f.droute && T * k0 <= 64 && ne <= 256 && !merged && q4::is_exl3_type(L.gate_exps.type) &&
            L.up_exps.type == L.gate_exps.type && L.up_exps.cb == L.gate_exps.cb &&
            q4::is_exl3_type(L.down_exps.type)) {
            moe_dev(il, L, ne, k0, nff);
        } else {
            moe_host(il, L, ne, k0, nff);
        }
        const bool sh = L.down_sh.data != nullptr;
        if (sh) {
            const int64_t nsh = L.up_sh.n_out;
            if (L.shexp_gate_inp.data == nullptr || L.gate_sh.data == nullptr) {
                throw error("GPU backend: a shared expert without its gate or gate projection is not built");
            }
            mm(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
            mm(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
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
        c.w      = f.dev_f32;
        c.b      = sh ? B(B_SH) : nullptr;
        c.c      = sh ? B(B_SG) : nullptr;
        c.y      = B(B_BLK);
        f.fb->fb(f.L, c);
    }

    void run() {
        const q4w_views & V = f.plan->dev;
        if (st.flags & q4_step_embd) {
            throw error("GPU backend: embedding rows are not built yet");
        }
        if (!(st.flags & q4_step_tok_rows)) {
            throw error("GPU backend: the token rows must come in the step record (the device table is not built)");
        }
        if (f.first) {  // (a later part of a layer split gets B_RES from the part before)
            q4a_fb e = fb0(q4fb_embed);
            e.n      = (int32_t) d.E;
            e.a      = reinterpret_cast<const float *>(f.rec + st.off_embd);
            e.y      = B(B_RES);
            f.fb->fb(f.L, e);
        }
        const uint32_t il_end = f.il1 < 0 ? hp.n_layer : (uint32_t) f.il1;
        for (uint32_t il = (uint32_t) f.il0; il < il_end; ++il) {
            const q4w_layer & L = V.layers[il];
            for (size_t k = 0; k < f.tap_layers.size(); ++k) {
                if (f.tap_layers[k] == (int32_t) il) {
                    q4a_fb tp = fb0(q4fb_tap);
                    tp.n      = (int32_t) d.E;
                    tp.a      = B(B_RES);
                    tp.y      = f.tap_rows[k];
                    tp.alpha  = 1.0f / (float) d.hc;
                    f.fb->fb(f.L, tp);
                }
            }
            if (L.ple) {
                ple(L);
            }
            hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
                   L.hc_attn_n_lo, B(B_CUR), B(B_INJ));
            if (L.recr) {
                gdn((int) il, L);
            } else {
                attn((int) il, L);
            }
            hc_combine();
            hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di,
                   L.hc_ffn_n_lo, B(B_CUR), B(B_INJ));
            moe((int) il, L);
            hc_combine();
        }
        if (!f.last) {
            return;
        }
        // last_h: the residual of the last input (the MTP block's h); with MTP the block's h rows first: the
        // slot's last_h before this step, then the residuals of inputs 0 .. T-2 (q4_ref.cpp forward, draft-mtp)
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
        }
        if (st.n_out > 0) {  // the out rows are the last n_out inputs (q4_dev_backend.cpp asks for no others)
            const int64_t r0 = T - st.n_out;
            hc_mix(B(B_RES) + r0 * d.D, st.n_out, V.head_norm, V.head_down, V.head_up, q4_wdesc{}, q4_wdesc{}, 0,
                   B(B_CUR), nullptr);
            mm(V.output, B(B_CUR), d.E, st.n_out, f.logits, hp.n_vocab);
        }
        if (f.mtp) {
            mtp_block(B(B_HIN), nullptr);
        }
    }

    // ---- the MTP block (q4_ref.cpp mtp_ubatch): input t's token row (the record's; the block of the model file
    // drafts with the trunk's embedding) with the hc-wide h_in[t]; the attention layer n_layer with its own experts.
    // h_out: the residual of the single input (a draft step) is copied there and the MTP head's logits row written.
    void mtp_block(const float * h_in, float * h_out) {
        const uint32_t il = hp.n_layer;
        if (f.plan->dev.layers.size() <= il) {
            throw error("GPU backend: the MTP block is not on the device");
        }
        const q4w_layer & L = f.plan->dev.layers[il];
        if (L.recr || L.ple) {
            throw error("GPU backend: an MTP block with a recurrent or PLE layer is not built");
        }
        const float * e = reinterpret_cast<const float *>(f.rec + st.off_embd);
        norm(h_in, d.E, B(B_XN), d.E, T * d.hc, d.E, L.hnorm, groups_of(L.hnorm));  // hnorm over each stream
        norm(e, d.E, B(B_CUR), d.E, T, d.E, L.enorm, 1);                           // enorm over the embedding
        q4a_fb c = fb0(q4fb_mtp_cat);
        c.n      = (int32_t) d.E;
        c.a      = B(B_CUR);
        c.b      = B(B_XN);
        c.y      = B(B_CAT);
        f.fb->fb(f.L, c);
        if (L.eh_proj.data != nullptr || L.eh_proj.experts != nullptr) {
            mm(L.eh_proj, B(B_CAT), 2 * d.E, T * d.hc, B(B_RES), d.E);  // eh_proj per stream: the block's residual
        } else {
            // eh_proj in two halves whose outputs add (an EXL3 model's: q4_model.h), over the two halves of each row
            // of [e; h]; B_XN (hnorm, already in B_CAT) takes the second product
            mm(L.eh_proj_e, B(B_CAT), 2 * d.E, T * d.hc, B(B_RES), d.E);
            mm(L.eh_proj_h, B(B_CAT) + d.E, 2 * d.E, T * d.hc, B(B_XN), d.E);
            elem(q4_elem_add, B(B_RES), d.E, B(B_XN), d.E, B(B_RES), d.E, T * d.hc, d.E);
        }
        hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
               L.hc_attn_n_lo, B(B_CUR), B(B_INJ));
        attn((int) il, L);
        hc_combine();
        hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo,
               B(B_CUR), B(B_INJ));
        moe((int) il, L);
        hc_combine();
        if (h_out != nullptr) {
            const float * row = B(B_RES) + (T - 1) * d.D;
            f.ops->copy(f.L, h_out, row, (size_t) d.D * sizeof(float));
            hc_mix(row, 1, L.head_norm, L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, 0, B(B_CUR), nullptr);
            mm(f.plan->dev.output, B(B_CUR), d.E, 1, f.logits, hp.n_vocab);
        }
    }
};

}  // namespace

std::vector<uint64_t> q4_dev_forward_bufs(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp) {
    const dims    d = dims_of(m, T_cap, n_ctx);
    const int64_t T = T_cap, S = T * std::max<int64_t>(d.k0, 1);
    std::vector<uint64_t> n((size_t) B_N, 1);
    auto set = [&](int i, int64_t v) { n[(size_t) i] = (uint64_t) std::max<int64_t>(v, 1); };
    set(B_RES, T * d.D);
    set(B_CUR, T * d.E);
    set(B_BLK, T * d.E);
    set(B_INJ, T * d.hc);
    set(B_XN, T * d.D);
    set(B_LO, T * std::max<int64_t>(d.lo_max, 64));
    set(B_GATE, T * d.D);
    set(B_QF, T * 2 * d.nq_max);
    set(B_Q, T * d.nq_max);
    set(B_K, T * d.nkv_max);
    set(B_V, T * d.nkv_max);
    set(B_ATT, T * d.nq_max);
    set(B_KRAW, T * d.idim);
    set(B_QI, T * d.ih * d.idim);
    set(B_SCORE, T * d.npad);
    set(B_QKVZ, T * (d.cd + d.vd));
    set(B_BA, T * 2 * d.Hv);
    set(B_X, T * d.cd);
    set(B_BETA, T * d.Hv);
    set(B_G, T * d.Hv);
    set(B_O, T * d.vd);
    set(B_Y, T * d.vd);
    set(B_RL, T * d.ne);
    set(B_XS, S * d.E);
    set(B_GU, S * 2 * d.nff_max);
    set(B_ACT, S * d.nff_max);
    set(B_DOWN, S * d.E);
    set(B_SHGU, T * 2 * d.nsh);
    set(B_SHACT, T * d.nsh);
    set(B_SH, T * d.E);
    set(B_SG, T);
    const bool ple = m.hp().has_ple();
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

void q4_dev_mtp_step(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out) {
    if (f.fb == nullptr || !f.mtp || (int) f.buf.size() != B_N) {
        throw q4::error("GPU backend: the MTP block is not set up");
    }
    if (st.T != 1 || h_in == nullptr || h_out == nullptr) {
        throw q4::error("GPU backend: an MTP draft step takes one input and its h rows");
    }
    runner r{f, st, f.m->hp(), dims_of(*f.m, f.T_cap, f.n_ctx), st.T};
    r.mtp_block(h_in, h_out);
}

void q4_dev_forward_step(q4_fwd & f, const q4_step & st) {
    if (f.fb == nullptr) {
        throw q4::error("GPU backend: the device library has no fallback kernels");
    }
    runner r{f, st, f.m->hp(), dims_of(*f.m, f.T_cap, f.n_ctx), st.T};
    if ((int) f.buf.size() != B_N) {
        throw q4::error("GPU backend: the forward's scratch is not allocated");
    }
    r.run();
}
