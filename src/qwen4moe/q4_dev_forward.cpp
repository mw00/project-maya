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

#include "q4_ablate_capture.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_lane.h"
#include "q4_dev_mm_multi.h"
#include "q4_dev_tiers.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4a_ple.h"
#include "q4_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

using q4::error;

// the scratch buffers, in q4_fwd::buf order
enum : int {
    B_RES, B_CUR, B_BLK, B_INJ, B_XN, B_LO, B_GATE,                            // trunk, HC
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
    d.n_ctx  = n_ctx;
    if (d.kp > 0) {
        d.max_pools = n_ctx / d.kp;
        d.n_top_max = q4a_qsa_n_top((int32_t) d.max_pools, (int32_t) hp.indexer_top_k, (int32_t) d.kp);
    }
    (void) T_cap;
    return d;
}

// a grouped FITQ product's tile width: 8 columns (the GEMV form, each expert decoded once per 8 columns) when its
// experts average fewer than 16 columns, else 64 (the matrix units' form)
int64_t fitq_tile_cols(int64_t n_cols, int64_t n_experts) { return n_cols < 16 * std::max<int64_t>(n_experts, 1) ? 8 : 64; }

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
    v.fq_slice      = (int32_t) e;  // a FITQ tensor's slice (its record's parameters: gpu/q4k_fitq.h)
    if (w.suh != nullptr) {  // EXL3: expert e's sign-scale vectors
        v.suh = w.suh + (uint64_t) e * (uint64_t) w.n_in;
        v.svh = w.svh + (uint64_t) e * (uint64_t) w.n_out;
    }
    v.expert_stride = 0;
    return v;
}
struct runner {
    q4_fwd &              f;
    const q4_step &       st;
    const q4::hparams &   hp;
    dims                  d;
    int64_t               T;
    float * const *       cur_buf = nullptr;
    const q4_batch_item * batch   = nullptr;
    int32_t               n_batch = 0;

    // Double-buffered async prefill DMA staging pipeline for RAM-tier experts in moe_fast_gpu (T > 16).
    struct prefill_stage_pipe {
        q4_fwd * f           = nullptr;
        bool     active      = false;
        size_t   slot_cap    = 0;
        int32_t  ne          = 0;
        int      ev_ready[2] = { -1, -1 };
        int      ev_done[2]  = { -1, -1 };
        int      cur_slot    = 0;
        int      next_enq    = 0;
        struct item {
            int32_t         e;
            const uint8_t * h_gu;
            const uint8_t * h_dn;
            size_t          gu_raw, dn_raw;
            size_t          off_gu, off_dn;
        };
        struct batch_desc {
            int               il = 0;
            std::vector<item> items;
            uint8_t *         h_mask = nullptr;
            const uint8_t **  h_gu   = nullptr;
            const uint8_t **  h_dn   = nullptr;
        };
        std::vector<batch_desc> batches;
        std::vector<int>        lay_b0;
        std::vector<int>        lay_bn;
        std::vector<uint8_t>    lay_ok;

        ~prefill_stage_pipe() { cleanup(); }

        void cleanup() {
            if (f == nullptr || f->ops == nullptr) return;
            for (int s = 0; s < 2; ++s) {
                if (ev_ready[s] >= 0) {
                    try { f->ops->event_free(ev_ready[s]); } catch (...) {}
                    ev_ready[s] = -1;
                }
                if (ev_done[s] >= 0) {
                    try { f->ops->event_free(ev_done[s]); } catch (...) {}
                    ev_done[s] = -1;
                }
            }
            active = false;
        }

        void enqueue(int bi, int slot) {
            const q4_launch Lc{ f->L.dev, q4_queue_copy };
            if (f->stage_free_ev >= 0) {
                f->ops->event_wait(Lc, f->stage_free_ev);
                f->ops->event_free(f->stage_free_ev);
                f->stage_free_ev = -1;
            }
            if (ev_done[slot] >= 0) {
                f->ops->event_wait(Lc, ev_done[slot]);
                f->ops->event_free(ev_done[slot]);
                ev_done[slot] = -1;
            }
            const batch_desc & bd     = batches[(size_t) bi];
            uint8_t *          base_d = f->stage_buf + (size_t) slot * slot_cap;
            std::memset(bd.h_mask, 0, (size_t) ne);
            std::memset(bd.h_gu, 0, (size_t) ne * sizeof(const uint8_t *));
            std::memset(bd.h_dn, 0, (size_t) ne * sizeof(const uint8_t *));
            for (const item & it : bd.items) {
                bd.h_mask[it.e] = 1u;
                bd.h_gu[it.e]   = base_d + it.off_gu;
                bd.h_dn[it.e]   = base_d + it.off_dn;
                f->ops->copy(Lc, base_d + it.off_gu, it.h_gu, it.gu_raw);
                f->ops->copy(Lc, base_d + it.off_dn, it.h_dn, it.dn_raw);
            }
            f->ops->copy(Lc, f->stage_d_gu2[slot], bd.h_gu, (size_t) ne * sizeof(const uint8_t *));
            f->ops->copy(Lc, f->stage_d_dn2[slot], bd.h_dn, (size_t) ne * sizeof(const uint8_t *));
            f->ops->copy(Lc, f->stage_mask_d[slot], bd.h_mask, (size_t) ne);
            ev_ready[slot] = f->ops->event_record(Lc);
        }

        void init(q4_fwd & fwd, const q4::hparams & hp, int64_t T) {
            f      = &fwd;
            active = false;
            static const bool env_off = []() {
                const char * e = std::getenv("MAYA_Q4_PREFILL_STAGE");
                return e != nullptr && std::string(e) == "0";
            }();
            if (env_off || T <= 16 || !fwd.fast || !fwd.ep.empty() || fwd.cpu_lane_prefill || fwd.tiers == nullptr ||
                fwd.tiers->n_ram() == 0 || fwd.stage_buf == nullptr || fwd.stage_bytes < (8u << 20) ||
                fwd.stage_d_gu2[0] == nullptr || fwd.stage_d_gu2[1] == nullptr || fwd.stage_d_dn2[0] == nullptr ||
                fwd.stage_d_dn2[1] == nullptr || fwd.stage_mask_d[0] == nullptr || fwd.stage_mask_d[1] == nullptr ||
                fwd.vram_mask_d == nullptr || fwd.stage_meta_h == nullptr) {
                return;
            }
            ne            = (int32_t) hp.n_expert;
            slot_cap      = (fwd.stage_bytes / 2u) & ~size_t(255u);
            const int nl  = (int) hp.n_layer;
            const size_t vm_b = ((size_t) nl * (size_t) ne + 63u) & ~size_t(63u);
            if (vm_b >= fwd.stage_meta_bytes) {
                return;
            }
            uint8_t * vm_h = fwd.stage_meta_h;
            std::memset(vm_h, 0, vm_b);
            lay_b0.assign((size_t) nl, 0);
            lay_bn.assign((size_t) nl, 0);
            lay_ok.assign((size_t) nl, 0);
            batches.clear();
            auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
            size_t meta_off = vm_b;
            const size_t ptr_b  = ((size_t) ne * sizeof(const uint8_t *) + 63u) & ~size_t(63u);
            const size_t mask_b = ((size_t) ne + 63u) & ~size_t(63u);
            const size_t per_b  = 2u * ptr_b + mask_b;

            const q4w_views & V = fwd.plan->dev;
            for (int il = 0; il < nl; ++il) {
                const q4w_layer & L = V.layers[(size_t) il];
                if (L.gate_up_exps.fq == nullptr || !L.gate_up_exps.fq->repacked || L.gate_up_exps.experts == nullptr ||
                    L.down_exps.fq == nullptr || !L.down_exps.fq->repacked || L.down_exps.experts == nullptr ||
                    L.gate_up_exps.fq->n_signs > 1 || (size_t) il >= fwd.moe_mask.size() ||
                    fwd.moe_mask[(size_t) il] == nullptr) {
                    continue;
                }
                bool   ok_l    = true;
                int    b0      = (int) batches.size();
                size_t cur_use = 0;
                batch_desc cur{};
                cur.il = il;
                auto flush_cur = [&]() -> bool {
                    if (cur.items.empty()) return true;
                    if (meta_off + per_b > fwd.stage_meta_bytes) return false;
                    cur.h_gu   = reinterpret_cast<const uint8_t **>(fwd.stage_meta_h + meta_off);
                    cur.h_dn   = reinterpret_cast<const uint8_t **>(fwd.stage_meta_h + meta_off + ptr_b);
                    cur.h_mask = fwd.stage_meta_h + meta_off + 2u * ptr_b;
                    meta_off += per_b;
                    batches.push_back(std::move(cur));
                    cur     = batch_desc{};
                    cur.il  = il;
                    cur_use = 0;
                    return true;
                };
                for (int32_t e = 0; e < ne; ++e) {
                    const q4w_tier tr = fwd.tiers->expert_tier(il, e);
                    if (tr == q4w_tier::vram) {
                        vm_h[(size_t) il * (size_t) ne + (size_t) e] = 1u;
                    } else if (tr == q4w_tier::ram) {
                        if (e >= L.gate_up_exps.fq->n_slices || e >= L.down_exps.fq->n_slices) {
                            ok_l = false;
                            break;
                        }
                        const size_t gu_raw = (size_t) L.gate_up_exps.fq->slices[e].span_bytes;
                        const size_t dn_raw = (size_t) L.down_exps.fq->slices[e].span_bytes;
                        const size_t gu_al  = align256(gu_raw);
                        const size_t dn_al  = align256(dn_raw);
                        if (gu_al + dn_al > slot_cap) {
                            ok_l = false;
                            break;
                        }
                        if (cur_use + gu_al + dn_al > slot_cap) {
                            if (!flush_cur()) {
                                ok_l = false;
                                break;
                            }
                        }
                        item it{};
                        it.e      = e;
                        it.h_gu   = fwd.tiers->expert(L.gate_up_exps.experts, e);
                        it.h_dn   = fwd.tiers->expert(L.down_exps.experts, e);
                        it.gu_raw = gu_raw;
                        it.dn_raw = dn_raw;
                        it.off_gu = cur_use;
                        it.off_dn = cur_use + gu_al;
                        cur_use += gu_al + dn_al;
                        cur.items.push_back(it);
                    } else {
                        ok_l = false;
                        break;
                    }
                }
                if (ok_l && !flush_cur()) {
                    ok_l = false;
                }
                if (!ok_l) {
                    batches.resize((size_t) b0);
                    continue;
                }
                lay_b0[(size_t) il] = b0;
                lay_bn[(size_t) il] = (int) batches.size() - b0;
                lay_ok[(size_t) il] = 1u;
            }
            if (batches.empty()) {
                return;
            }
            fwd.ops->copy(fwd.L, fwd.vram_mask_d, vm_h, (size_t) nl * (size_t) ne);
            cur_slot = 0;
            next_enq = 0;
            const int n_prime = std::min<int>(2, (int) batches.size());
            for (int s = 0; s < n_prime; ++s) {
                enqueue(next_enq++, s);
            }
            active = true;
        }

        void finish() {
            if (active && f != nullptr && f->ops != nullptr) {
                if (f->stage_free_ev >= 0) {
                    f->ops->event_free(f->stage_free_ev);
                }
                f->stage_free_ev = f->ops->event_record(f->L);
            }
            cleanup();
        }
    } stage_pipe{};

    float * B(int i) const { return (cur_buf != nullptr ? cur_buf : f.buf.data())[(size_t) i]; }

    struct on_sym {
        runner &        r;
        q4_launch       keep_l;
        float * const * keep_b;
        on_sym(runner & rr, int dev) : r(rr), keep_l(rr.f.L), keep_b(rr.cur_buf) {
            r.f.L     = q4_launch{dev, q4_queue_compute};
            r.cur_buf = dev == 1 ? rr.f.sym_buf.data() : rr.f.buf.data();
        }
        ~on_sym() {
            r.f.L     = keep_l;
            r.cur_buf = keep_b;
        }
    };

    // ---- the refusal direction (q4_fwd::ablate) and the fitting read-out (q4_ablate_capture.h)
    bool               capturing = false;  // this ablating step reads the plain model out (MAYA_ABLATE_CAPTURE)
    bool               cap_res   = false;  // ... the streams' means (MAYA_ABLATE_CAPTURE_MODE=res), not the writes
    std::vector<float> cap_row{};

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
            const int32_t * cols = nullptr, uint32_t cls = 0) {
        mm_on(f.L, w, x, ldx, Tn, y, ldy, epi, alpha, n_lo, y2, ldy2, cols, cls);
    }

    // several products of one input in one launch where the library fuses them (q4_dev_ops::mm_multi; the same
    // results as one by one): each {w, y, ldy, epi, alpha, n_lo}; a split or absent matrix runs on its own
    struct mm_job {
        const q4_wdesc * w;
        float *          y;
        int64_t          ldy;
        int32_t          epi   = 0;
        float            alpha = 1.0f;
        int32_t          n_lo  = 0;
    };
    void mm_fused(const float * x, int64_t ldx, int64_t Tn, std::initializer_list<mm_job> jobs, uint32_t cls = 0) {
        q4a_mm  a[4];
        int     n = 0;
        for (const mm_job & j : jobs) {
            if (j.w->data == nullptr && j.w->experts == nullptr) {
                continue;  // (an absent matrix)
            }
            if (j.w->tp != nullptr || n == 4) {
                mm(*j.w, x, ldx, Tn, j.y, j.ldy, j.epi, j.alpha, j.n_lo, nullptr, 0, nullptr, cls);
                continue;
            }
            q4a_mm & m = a[n++];
            m          = q4a_mm{};
            m.w        = *j.w;
            m.x        = x;
            m.ldx      = (int32_t) ldx;
            m.y        = j.y;
            m.ldy      = (int32_t) j.ldy;
            m.T        = (int32_t) Tn;
            m.alpha    = j.alpha;
            m.epi      = j.epi;
            m.n_lo     = j.n_lo;
        }
        if (n > 0) {
            f.fb->set_fast_class(cls);
            f.fb->set_fast((f.fast & cls) != 0);
            f.ops->mm_multi(f.L, a, n);
        }
    }

    void mm_on(const q4_launch & l, const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y,
               int64_t ldy, int32_t epi = 0, float alpha = 1.0f, int32_t n_lo = 0, float * y2 = nullptr,
               int64_t ldy2 = 0, const int32_t * cols = nullptr, uint32_t cls = 0) {
        if (w.tp != nullptr && l.dev == f.L.dev) {  // tensor parallel: each part's rows on its device
            mm_split(w, x, ldx, Tn, y, ldy, epi, alpha, y2, cols);
            return;
        }
        f.fb->set_fast_class(cls);
        f.fb->set_fast((f.fast & cls) != 0);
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
        f.ops->mm(l, a);
    }

    // the grouped product of a layer's routed experts (a FITQ expert tensor: gpu/q4k_fitq.h): one launch over the
    // tiles (expert, first column position, columns), column position c reading x row cols[c] into y row cols[c]
    // tensor parallel (q4w_options::tp): the input over to every further part's device, each part's rows there while
    // part 0 runs here, then the rows back into y's columns (the same kernels on the same rows: one device's bits)
    void mm_split(const q4_wdesc & w, const float * x, int64_t ldx, int64_t Tn, float * y, int64_t ldy, int32_t epi,
                  float alpha, float * y2, const int32_t * cols) {
        if (cols != nullptr || y2 != nullptr || (epi != q4_epi_none && epi != q4_epi_scale)) {
            throw error("GPU backend: a split matrix with a column gather or a row-dependent epilogue is not built");
        }
        const q4_tp_split & S  = *w.tp;
        const size_t        nx = (size_t) ((Tn - 1) * ldx + w.n_in) * sizeof(float);
        if (f.tp_mb && S.n_parts == 2 && S.parts[0].dev == 0 && S.parts[1].dev == 1 &&
            (uint64_t) nx <= f.tp_mb_slot &&
            (uint64_t) Tn * (uint64_t) S.parts[1].rows * sizeof(float) <= f.tp_mb_slot) {
            const q4_tp_part & P = S.parts[1];
            const q4_fwd_tp &  X = f.tp.at((size_t) P.dev);
            q4a_tp_xfer tx0{};
            tx0.src[0] = x;
            tx0.dst[0] = X.x;
            tx0.len[0] = (uint64_t) nx;
            f.fb->tp_mb_send(0, tx0);
            f.fb->tp_mb_recv(0, tx0);
            mm_on(q4_launch{P.dev, q4_queue_compute}, P.w, X.x, ldx, Tn, X.y, P.rows, epi, alpha);
            q4a_tp_xfer tx1{};
            tx1.src[0]     = X.y;
            tx1.dst[0]     = y + P.row0;
            tx1.len[0]     = (uint64_t) Tn * (uint64_t) P.rows * sizeof(float);
            tx1.mode       = q4_tp_recv_rows;
            tx1.n_runs     = 1u;
            tx1.run_bytes  = (uint64_t) P.rows * sizeof(float);
            tx1.run_stride = 0u;
            tx1.out_pitch  = (uint64_t) ldy * sizeof(float);
            f.fb->tp_mb_send(1, tx1);
            mm_on(f.L, S.parts[0].w, x, ldx, Tn, y, ldy, epi, alpha);
            f.fb->tp_mb_recv(1, tx1);
            return;
        }
        for (int32_t q = 1; q < S.n_parts; ++q) {
            const q4_tp_part & P = S.parts[q];
            const q4_fwd_tp &  X = f.tp.at((size_t) P.dev);
            f.ops->copy_peer(P.dev, X.x, f.L.dev, x, nx);
            mm_on(q4_launch{P.dev, q4_queue_compute}, P.w, X.x, ldx, Tn, X.y, P.rows, epi, alpha);
        }
        mm_on(f.L, S.parts[0].w, x, ldx, Tn, y, ldy, epi, alpha);
        for (int32_t q = 1; q < S.n_parts; ++q) {
            const q4_tp_part & P = S.parts[q];
            const q4_fwd_tp &  X = f.tp.at((size_t) P.dev);
            f.ops->copy_peer(f.L.dev, X.back, P.dev, X.y, (size_t) Tn * (size_t) P.rows * sizeof(float));
            q4a_fb c = fb0(q4fb_cols_put);
            c.T      = (int32_t) Tn;
            c.n      = P.rows;
            c.a      = X.back;
            c.y      = y;
            c.ldy    = (int32_t) ldy;
            c.k0     = P.row0;
            f.fb->fb(f.L, c);
        }
    }

    void mm_grouped(const q4_wdesc & w, const float * x, int64_t ldx, int64_t n_cols, float * y, int64_t ldy,
                    const int32_t * cols, const int32_t * tiles, int32_t n_tiles, const int32_t * col_expert,
                    int32_t tile_max, const q4_launch * on = nullptr, const float * pre_xq = nullptr,
                    int32_t pre_xq_T = 0, int32_t tok_div = 0, bool swiglu_in = false) {
        q4a_mm a{};
        a.w          = w;
        a.x          = x;
        a.ldx        = (int32_t) ldx;
        a.y          = y;
        a.ldy        = (int32_t) ldy;
        a.T          = (int32_t) n_cols;
        a.cols       = cols;
        a.tiles      = tiles;
        a.n_tiles    = n_tiles;
        a.col_expert = col_expert;
        a.tile_max   = tile_max;
        a.ks_tiles   = step_tiles;
        a.pre_xq     = pre_xq;
        a.pre_xq_T   = pre_xq_T;
        a.tok_div    = tok_div;
        a.swiglu_in  = swiglu_in;
        f.ops->mm(on != nullptr ? *on : f.L, a);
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
              int64_t rows, int64_t n, const q4_launch * on = nullptr) {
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
        f.ops->elem(on != nullptr ? *on : f.L, e);
    }

    q4a_fb fb0(int32_t op) const {
        q4a_fb a{};
        a.op  = op;
        a.seq = seq();
        a.T   = (int32_t) T;
        a.hc  = (int32_t) d.hc;
        // the step's first cell and slot only for the ops that read them: every other op's arguments then stay the
        // same step after step, which a decode graph's replay needs (ops seg_begin)
        switch (op) {
            case q4fb_kv_write:
            case q4fb_kv_stage:
            case q4fb_attn:
            case q4fb_qsa_pool:
            case q4fb_qsa_keep:
            case q4fb_qsa_score:
            case q4fb_qsa_topk:
            case q4fb_ple_conv:
                a.n0   = st.n0;
                a.slot = st.slot;
                if (f.fast && T <= 8) {
                    a.step = a.seq.step;
                }
                break;
            default:
                break;
        }
        return a;
    }

    q4a_fb fb_item(int32_t op, int32_t b) const {
        q4a_fb a      = fb0(op);
        a.T           = 1;
        a.seq.T_cap   = 1;
        a.seq.step    = f.batch_steps + batch[b].slot;
        a.n0          = batch[b].n0;
        a.slot        = batch[b].slot;
        a.n_pools     = batch[b].n_pools;
        a.pool0       = batch[b].pool0;
        a.step        = nullptr;
        return a;
    }

    // the step's live sizes, read from the device record; the grids are sized for this step's T (a captured step is
    // replayed only with the same T)
    q4a_seq seq() const {
        q4a_seq q{};
        const uint8_t * r = f.rec;
        if (f.L.dev != 0) {
            for (const q4_fwd_htp & H : f.htp) {
                if (H.dev == f.L.dev) {
                    r = H.rec;
                    break;
                }
            }
        }
        q.step  = reinterpret_cast<const q4_step *>(r);
        q.rec   = r;
        q.T_cap = (int32_t) T;
        return q;
    }

    void cell_pos() {  // the step's cells' positions into the slot's row of the table (the dense mask reads them)
        q4a_fb c = fb0(q4fb_cell_pos);
        c.yi     = f.cell_pos;
        c.n_ctx  = f.n_ctx;
        f.fb->fb(f.L, c);
        for (size_t k = 1; k < f.htp.size(); ++k) {
            if (f.htp[k].cell_pos != nullptr) {
                on_device od(*this, f.htp[k].dev);
                q4a_fb ck = fb0(q4fb_cell_pos);
                ck.yi     = f.htp[k].cell_pos;
                ck.n_ctx  = f.n_ctx;
                f.fb->fb(f.L, ck);
            }
        }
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

    // KV streaming: the bytes of layer il's region of a page (its K, V and pooled keys, from k_off to the next part)
    uint64_t kv_region(int il) const { return kv_region(*f.kl, il); }
    static uint64_t kv_region(const q4_kv_layout & kl, int il) {
        const uint64_t       last = kl.kp_off.empty() || kl.kp_off[(size_t) il] == q4_none ? kl.v_off[(size_t) il]
                                                                                          : kl.kp_off[(size_t) il];
        uint64_t end = kl.page_bytes;
        for (const std::vector<uint64_t> * v : {&kl.k_off, &kl.v_off, &kl.kp_off}) {
            for (uint64_t o : *v) {
                if (o != q4_none && o > last && o < end) {
                    end = o;
                }
            }
        }
        return end - kl.k_off[(size_t) il];
    }

    // KV streaming in a prompt step: pages lo .. hi-1 of the step's slot, layer il's region, into the VRAM stage;
    // returns the view of the stage (page k at k * region bytes)
    q4a_kv kv_staged(int il, const q4a_kv & kv, int32_t lo, int32_t hi, int32_t slot_override = -1) {
        return kv_staged(kv_region(il), kv, lo, hi, f.kv_stage, f.stage_tab, slot_override);
    }
    // the region rb (bytes from k_off) of pages [lo, hi) of the step's sequence into stage (on f.L's device); the view
    // of the stage with the page table stage_tab
    q4a_kv kv_staged(uint64_t rb, const q4a_kv & kv, int32_t lo, int32_t hi, uint8_t * stage,
                     const int32_t * stage_tab, int32_t slot_override = -1) {
        if (hi > lo) {
            q4a_fb g  = fb0(q4fb_kv_stage);
            g.T       = hi - lo;
            g.n       = (int32_t) (rb / 4);
            g.pool0   = lo;
            g.n_pools = hi;
            g.kv      = kv;
            g.y       = reinterpret_cast<float *>(stage);
            if (slot_override >= 0) {
                g.slot = slot_override;
                g.step = nullptr;
            }
            f.fb->fb(f.L, g);
        }
        q4a_kv s      = kv;
        s.pages       = stage;
        s.pages_host  = nullptr;
        s.n_dev_pages = 0;
        s.page_bytes  = rb;
        s.page_tab    = stage_tab;
        s.v_off       = kv.v_off - kv.k_off;
        s.kp_off      = kv.kp_off >= kv.k_off ? kv.kp_off - kv.k_off : 0;
        s.k_off       = 0;
        return s;
    }

    q4a_kv kv_of(int il) const {
        q4a_kv k{};
        k.pages       = f.pages;
        k.pages_host  = f.pages_host;
        k.n_dev_pages = f.n_dev_pages;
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
        return k;
    }

    int32_t groups_of(const q4w_vec & w) const { return w.n >= d.hc * d.E ? (int32_t) d.hc : 1; }

    // the stream mixer (q4_ref.cpp hc_mix): grouped norm, low-rank down (+ inject), up, sigmoid-gated stream mean
    bool can_hc_bf16_fast(int64_t Tn, const q4_wdesc & down, const q4_wdesc & up, const q4_wdesc & inj,
                          const q4_wdesc & di, bool inj_here) const {
        const bool hc_fast = f.fast && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
        return hc_fast && Tn > 8 && di.data == nullptr && d.hc == 4 && (d.E & 7) == 0 && down.data != nullptr &&
               down.tp == nullptr && (down.type == q4::T_BF16 || down.type == q4::T_I8G128) && down.n_out > 0 &&
               down.n_out <= 256 && (down.n_out & 7) == 0 && up.data != nullptr && up.tp == nullptr &&
               (up.type == q4::T_BF16 || up.type == q4::T_I8G128) &&
               (!inj_here || (inj.tp == nullptr && (inj.type == q4::T_BF16 || inj.type == q4::T_I8G128) && inj.n_out <= 4));
    }

    bool can_hc_i8_dec(int64_t Tn, const q4_wdesc & down, const q4_wdesc & up, const q4_wdesc & inj,
                       const q4_wdesc & di, bool inj_here) const {
        const bool hc_fast = f.fast && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
        return hc_fast && Tn > 0 && Tn <= 8 && di.data == nullptr && d.hc == 4 && d.E == 2048 &&
               down.data != nullptr && down.tp == nullptr && down.type == q4::T_I8G128 && down.n_out == 256 &&
               up.data != nullptr && up.tp == nullptr && up.type == q4::T_I8G128 &&
               (!inj_here || (inj.tp == nullptr && (inj.type == q4::T_BF16 || inj.type == q4::T_I8G128) && inj.n_out == 4));
    }

    bool can_hc_dec_fuse(int64_t Tn, const q4_wdesc & down, const q4_wdesc & inj, const q4_wdesc & di,
                         bool inj_here) const {
        const bool hc_fast = f.fast && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
        return hc_fast && Tn > 0 && Tn <= 8 && di.data == nullptr && d.hc == 4 && d.E == 2048 &&
               down.data != nullptr &&
               (!inj_here || (inj.tp == nullptr && (inj.type == q4::T_BF16 || inj.type == q4::T_I8G128) && inj.n_out == 4));
    }

    struct on_queue {
        q4_fwd &                  f;
        decltype(q4_launch::queue) saved;
        on_queue(q4_fwd & ff, decltype(q4_launch::queue) q) : f(ff), saved(ff.L.queue) { f.L.queue = q; }
        ~on_queue() { f.L.queue = saved; }
    };

    void aux_fork(const q4_launch & Laux) {
        const int ev = f.ops->event_record(f.L);
        f.ops->event_wait(Laux, ev);
        f.ops->event_free(ev);
    }

    void aux_join(const q4_launch & Laux) {
        const int ev = f.ops->event_record(Laux);
        f.ops->event_wait(f.L, ev);
        f.ops->event_free(ev);
    }

    void down_sh_swiglu(const q4w_layer & L, int64_t nsh) {
        if (T <= 8 && f.fast && f.fb != nullptr && nsh == 512 && L.down_sh.type == q4::T_I8G128 &&
            L.down_sh.tp == nullptr) {
            q4a_mm da{};
            da.w   = L.down_sh;
            da.x   = B(B_SHGU);
            da.ldx = (int32_t) (2 * nsh);
            da.y   = B(B_SH);
            da.ldy = (int32_t) d.E;
            da.T   = (int32_t) T;
            f.fb->down_sh_swiglu_i8(f.L, da);
            return;
        }
        elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
        mm(L.down_sh, B(B_SHACT), nsh, T, B(B_SH), d.E);
    }

    void hc_mix(const float * res, int64_t Tn, const q4w_vec & nw, const q4_wdesc & down, const q4_wdesc & up,
                const q4_wdesc & inj, const q4_wdesc & di, int32_t di_lo, float * mixed, float * inject,
                bool skip_norm = false, bool skip_inj = false) {
        const float inv_hc   = 1.0f / (float) d.hc;
        const bool  inj_here = inj.data != nullptr && inject != nullptr;
        const bool  hc_fast  = f.fast && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
        // Decode dp4a fast path (T <= 8): T_I8G128 B_XN + dp4a hc_down + smem-quantized dp4a hc_up_mix.
        if (can_hc_i8_dec(Tn, down, up, inj, di, inj_here)) {
            const int64_t n_lo = down.n_out;
            if (n_lo > std::max<int64_t>(d.lo_max, 64)) {
                throw error("GPU backend: an HC down projection of " + std::to_string(n_lo) + " rows exceeds its buffer");
            }
            if (!skip_norm) {
                q4a_norm na{};
                na.x        = res;
                na.ldx      = (int32_t) d.E;
                na.y        = B(B_XN);
                na.ldy      = (int32_t) d.E;
                na.rows     = (int32_t) (Tn * d.hc);
                na.n        = (int32_t) d.E;
                na.eps      = hp.f_norm_rms_eps;
                na.w        = nw.data;
                na.w_groups = groups_of(nw);
                const bool fuse_i = inj_here && !skip_inj && inj.type == q4::T_BF16 && inj.n_out == 4;
                f.fb->hc_combine_norm_bf16(f.L, nullptr, nullptr, const_cast<float *>(res), na, (int32_t) d.hc,
                                           fuse_i ? &inj : nullptr, fuse_i ? inject : nullptr, inv_hc, 1);
                if (fuse_i) {
                    skip_inj = true;
                }
            }
            q4a_mm da{};
            da.w     = down;
            da.x     = B(B_XN);
            da.ldx   = (int32_t) d.D;
            da.y     = B(B_LO);
            da.ldy   = (int32_t) n_lo;
            da.T     = (int32_t) Tn;
            da.epi   = q4_epi_scale_silu_lo;
            da.alpha = inv_hc;
            da.n_lo  = (int32_t) n_lo;
            if (inj_here && !skip_inj && inj.type == q4::T_I8G128) {
                q4a_mm ia{};
                ia.w     = inj;
                ia.x     = B(B_XN);
                ia.ldx   = (int32_t) d.D;
                ia.y     = inject;
                ia.ldy   = (int32_t) d.hc;
                ia.T     = (int32_t) Tn;
                ia.epi   = q4_epi_scale;
                ia.alpha = inv_hc;
                q4a_mm jobs[2] = { da, ia };
                f.fb->mm_x_i8g128_multi(f.L, jobs, 2);
                skip_inj = true;
            } else {
                f.fb->mm_x_i8g128(f.L, da);
            }
            if (inj_here && !skip_inj) {
                mm(inj, B(B_XN), d.D, Tn, inject, d.hc, q4_epi_scale, inv_hc);
            }
            q4a_hc_up_mix um{};
            um.up      = up;
            um.lo      = B(B_LO);
            um.xn      = B(B_XN);
            um.y       = mixed;
            um.T       = (int32_t) Tn;
            um.E       = (int32_t) d.E;
            um.hc      = (int32_t) d.hc;
            um.n_lo    = (int32_t) n_lo;
            um.alpha   = inv_hc;
            um.xn_bf16 = 2u;
            f.fb->hc_up_mix(f.L, um);
            return;
        }
        // Prompt fast path (T > 8): write BF16/I8G128 B_XN, then fuse hc_up + hc_mix to eliminate B_GATE [T][hc * E].
        if (can_hc_bf16_fast(Tn, down, up, inj, di, inj_here)) {
            const int64_t n_lo = down.n_out;
            if (n_lo > std::max<int64_t>(d.lo_max, 64)) {
                throw error("GPU backend: an HC down projection of " + std::to_string(n_lo) + " rows exceeds its buffer");
            }
            const bool use_xn_i8 = (down.type == q4::T_I8G128 && up.type == q4::T_I8G128 && d.E == 2048 && d.hc == 4);
            if (!skip_norm) {
                q4a_norm na{};
                na.x        = res;
                na.ldx      = (int32_t) d.E;
                na.y        = B(B_XN);
                na.ldy      = (int32_t) d.E;
                na.rows     = (int32_t) (Tn * d.hc);
                na.n        = (int32_t) d.E;
                na.eps      = hp.f_norm_rms_eps;
                na.w        = nw.data;
                na.w_groups = groups_of(nw);
                if (use_xn_i8) {
                    const bool fuse_i = inj_here && !skip_inj && inj.n_out == 4;
                    f.fb->hc_combine_norm_bf16(f.L, nullptr, nullptr, const_cast<float *>(res), na, (int32_t) d.hc,
                                               fuse_i ? &inj : nullptr, fuse_i ? inject : nullptr, inv_hc, 1);
                    if (fuse_i) {
                        skip_inj = true;
                    }
                } else {
                    f.fb->norm_bf16(f.L, na);
                }
            }

            q4a_mm da{};
            da.w     = down;
            da.x     = B(B_XN);
            da.ldx   = (int32_t) d.D;
            da.y     = B(B_LO);
            da.ldy   = (int32_t) n_lo;
            da.T     = (int32_t) Tn;
            da.epi   = q4_epi_scale_silu_lo;
            da.alpha = inv_hc;
            da.n_lo  = (int32_t) n_lo;
            if (use_xn_i8) {
                f.fb->mm_x_i8g128(f.L, da);
            } else {
                f.fb->mm_x_bf16(f.L, da);
            }

            if (inj_here && !skip_inj) {
                q4a_mm ia{};
                ia.w     = inj;
                ia.x     = B(B_XN);
                ia.ldx   = (int32_t) d.D;
                ia.y     = inject;
                ia.ldy   = (int32_t) d.hc;
                ia.T     = (int32_t) Tn;
                ia.epi   = q4_epi_scale;
                ia.alpha = inv_hc;
                f.fb->mm_x_bf16(f.L, ia);
            }

            q4a_hc_up_mix um{};
            um.up      = up;
            um.lo      = B(B_LO);
            um.xn      = B(B_XN);
            um.y       = mixed;
            um.T       = (int32_t) Tn;
            um.E       = (int32_t) d.E;
            um.hc      = (int32_t) d.hc;
            um.n_lo    = (int32_t) n_lo;
            um.alpha   = inv_hc;
            um.xn_bf16 = use_xn_i8 ? 2u : 1u;
            f.fb->hc_up_mix(f.L, um);
            return;
        }
        if (!skip_norm) {
            norm(res, d.E, B(B_XN), d.E, Tn * d.hc, d.E, nw, groups_of(nw));
        }
        const int64_t n_lo = di.data != nullptr ? (int64_t) di_lo : (int64_t) down.n_out;
        if (n_lo > std::max<int64_t>(d.lo_max, 64)) {
            throw error("GPU backend: an HC down projection of " + std::to_string(n_lo) + " rows exceeds its buffer");
        }
        if (di.data != nullptr) {
            mm(di, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo, inject, d.hc, nullptr,
               q4fast_hc);
        } else if (inj_here && Tn <= 8 && (down.type == q4::T_BF16 || down.type == q4::T_F32) &&
                   (inj.type == q4::T_BF16 || inj.type == q4::T_F32)) {
            mm_fused(B(B_XN), d.D, Tn,
                     {mm_job{&down, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo},
                      mm_job{(inj_here && !skip_inj) ? &inj : &k_none_, inject, d.hc, q4_epi_scale, inv_hc, 0}},
                     q4fast_hc);
        } else {
            mm(down, B(B_XN), d.D, Tn, B(B_LO), n_lo, q4_epi_scale_silu_lo, inv_hc, (int32_t) n_lo, nullptr, 0, nullptr,
               q4fast_hc);
            if (inj_here && !skip_inj) {
                mm(inj, B(B_XN), d.D, Tn, inject, d.hc, q4_epi_scale, inv_hc, 0, nullptr, 0, nullptr, q4fast_hc);
            }
        }
        if (hc_fast && up.data != nullptr && up.tp == nullptr &&
            ((Tn <= 8 && (up.type == q4::T_BF16 || up.type == q4::T_F32 || up.type == q4::T_I8G128)) ||
             (Tn > 8 && (up.type == q4::T_BF16 || up.type == q4::T_I8G128) && n_lo <= 256 && (n_lo & 7) == 0))) {
            q4a_hc_up_mix um{};
            um.up      = up;
            um.lo      = B(B_LO);
            um.xn      = B(B_XN);
            um.y       = mixed;
            um.T       = (int32_t) Tn;
            um.E       = (int32_t) d.E;
            um.hc      = (int32_t) d.hc;
            um.n_lo    = (int32_t) n_lo;
            um.alpha   = inv_hc;
            um.xn_bf16 = 0u;
            f.fb->hc_up_mix(f.L, um);
            return;
        }
        if (up.tp == nullptr) {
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
            return;
        }
        mm(up, B(B_LO), n_lo, Tn, B(B_GATE), d.D, 0, 1.0f, 0, nullptr, 0, nullptr, q4fast_hc);
        q4a_fb a = fb0(q4fb_hc_mix);
        a.T      = (int32_t) Tn;
        a.n      = (int32_t) d.E;
        a.a      = B(B_XN);
        a.b      = B(B_GATE);
        a.y      = mixed;
        a.alpha  = inv_hc;
        f.fb->fb(f.L, a);
    }
    static inline const q4_wdesc k_none_{};  // (mm_fused: a product that is not there)

    void hc_combine() {  // G6
        q4a_hc h{};
        h.combine.res    = B(B_RES);
        h.combine.ldr    = (int32_t) d.D;
        h.combine.blk    = B(B_BLK);
        h.combine.ldb    = (int32_t) d.E;
        h.combine.inject = B(B_INJ);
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
        c.inject = B(B_INJ);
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

    // ---- PLE (q4_ref.cpp ple_layer)
    void ple(const q4w_layer & L) {
        if (batch == nullptr && (f.L.dev == 0 || f.htp.empty())) {
            const float * emb = reinterpret_cast<const float *>(f.rec + st.off_ple);
            if ((st.flags & 128u) != 0u && f.fb != nullptr) {
                const q4_launch Lc{ f.L.dev, q4_queue_copy };
                const int       ev = f.ops->event_record(Lc);
                f.ops->event_wait(f.L, ev);
                f.ops->event_free(ev);
                f.fb->bf16_to_f32(f.L, B(B_PQ), reinterpret_cast<const uint16_t *>(f.rec + st.off_ple),
                                  (uint64_t) T * (uint64_t) d.E);
                emb = B(B_PQ);
            }
            if (L.ple_key.tp == nullptr && L.ple_value.tp == nullptr) {
                q4a_mm pk[2] = {mka(L.ple_key, emb, d.E, T, B(B_PKEY), d.D),
                                mka(L.ple_value, emb, d.E, T, B(B_PVAL), d.E)};
                mm_multi(q4fast_ple, pk, 2);
            } else {
                mmc(q4fast_ple, L.ple_key, emb, d.E, T, B(B_PKEY), d.D);
                mmc(q4fast_ple, L.ple_value, emb, d.E, T, B(B_PVAL), d.E);
            }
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
            p.snap_tail  = (f.prefill_snap_rp != nullptr && T >= 32) ? f.prefill_snap_rp : nullptr;
            f.ops->ple_gate(f.L, p);
            if (!f.spec_snap_on) {
                f.ops->ple_conv(f.L, p);
                return;
            }
            // spec_snap_on: run q4fb_ple_conv (bit-identical conv arithmetic + per-token history snapshots)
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
            if (T > 1 && T <= f.spec_snap_max) {
                if (!f.htp.empty()) {
                    if (f.spec_snap_ple0 != nullptr) {
                        c.snap_base   = f.spec_snap_ple0;
                        c.snap_stride = f.spec_snap_ple0_stride;
                    }
                } else if (f.spec_snap_main != nullptr && f.sl->ple_hist != q4_none) {
                    c.snap_base   = f.spec_snap_main + (f.spec_snap_bf16 ? (f.sl->ple_hist >> 1) : f.sl->ple_hist);
                    c.snap_stride = f.spec_snap_bf16 ? (f.sl->slot_bytes >> 1) : f.sl->slot_bytes;
                    c.snap_bf16   = f.spec_snap_bf16 ? 1u : 0u;
                }
            }
            f.fb->fb(f.L, c);
            return;
        }
        const uint8_t * rec = f.L.dev == 1 ? f.htp[1].rec : f.rec;
        const float *   emb = reinterpret_cast<const float *>(rec + st.off_ple);
        if (T <= 8) {
            mm_fused(emb, d.E, T, {mm_job{&L.ple_key, B(B_PKEY), d.D}, mm_job{&L.ple_value, B(B_PVAL), d.E}},
                     q4fast_ple);
        } else {
            mmc(q4fast_ple, L.ple_key, emb, d.E, T, B(B_PKEY), d.D);
            mmc(q4fast_ple, L.ple_value, emb, d.E, T, B(B_PVAL), d.E);
        }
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
        if (batch != nullptr) {
            for (int32_t b = 0; b < n_batch; ++b) {
                q4a_fb c = fb_item(q4fb_ple_conv, b);
                c.n      = (int32_t) d.D;
                c.a      = B(B_PNORM) + (int64_t) b * d.D;
                c.c      = B(B_PGATED) + (int64_t) b * d.D;
                c.y      = B(B_RES) + (int64_t) b * d.D;
                c.w      = L.ple_conv1d.data;
                c.kern   = (int32_t) hp.ple_conv_kernel;
                c.dil    = (int32_t) hp.ple_ngram_size;
                c.hist   = (int32_t) hp.ple_hist();
                c.st     = f.L.dev == 1 ? q4a_state{f.htp[1].state, f.htp_sl->slot_bytes, f.htp_sl->ple_hist}
                                        : state_at(f.sl->ple_hist);
                f.fb->fb(f.L, c);
            }
            return;
        }
        q4a_fb c = fb0(q4fb_ple_conv);
        c.n      = (int32_t) d.D;
        c.a      = B(B_PNORM);
        c.c      = B(B_PGATED);
        c.y      = B(B_RES);
        c.w      = L.ple_conv1d.data;
        c.kern   = (int32_t) hp.ple_conv_kernel;
        c.dil    = (int32_t) hp.ple_ngram_size;
        c.hist   = (int32_t) hp.ple_hist();
        c.st     = f.L.dev == 1 ? q4a_state{f.htp[1].state, f.htp_sl->slot_bytes, f.htp_sl->ple_hist}
                                : state_at(f.sl->ple_hist);
        if (f.spec_snap_on && T > 1 && T <= f.spec_snap_max) {
            if (f.L.dev == 1) {
                if (f.spec_snap_htp.size() > 1 && f.spec_snap_htp[1] != nullptr && f.htp_sl->ple_hist != q4_none) {
                    c.snap_base   = f.spec_snap_htp[1] + f.htp_sl->ple_hist;
                    c.snap_stride = f.htp_sl->slot_bytes;
                }
            } else if (!f.htp.empty()) {
                if (f.spec_snap_ple0 != nullptr) {
                    c.snap_base   = f.spec_snap_ple0;
                    c.snap_stride = f.spec_snap_ple0_stride;
                }
            } else if (f.spec_snap_main != nullptr && f.sl->ple_hist != q4_none) {
                c.snap_base   = f.spec_snap_main + (f.spec_snap_bf16 ? (f.sl->ple_hist >> 1) : f.sl->ple_hist);
                c.snap_stride = f.spec_snap_bf16 ? (f.sl->slot_bytes >> 1) : f.sl->slot_bytes;
                c.snap_bf16   = f.spec_snap_bf16 ? 1u : 0u;
            }
        }
        f.fb->fb(f.L, c);
    }

    // ---- gated DeltaNet (G9's kernels; q4_ref.cpp gdn_layer)
    // the MoE routing's tables out to the first device from pinned memory (q4_fwd::pin): an async copy, which a
    // decode graph's segment records (ops seg_begin); pageable and synchronous without the pinned area or room in it
    uint64_t pin_at = 0;
    // a MoE layer's grouped FITQ products: the tile width and the tiles of the whole step (every device's): each
    // device's share then tiles and sums its columns as one device does (expert parallel's same bits)
    int64_t step_tw    = 0;
    int32_t step_tiles = 0;
    void put_dev(void * dst, const void * src, size_t bytes) {
        const uint64_t at = (pin_at + 15) / 16 * 16;
        if (f.pin == nullptr || f.pin_probs + at + bytes > f.pin_bytes) {
            f.ops->copy(f.L, dst, src, bytes);
            return;
        }
        uint8_t * p = f.pin + f.pin_probs + at;
        std::memcpy(p, src, bytes);
        pin_at = at + bytes;
        f.ops->copy(f.L, dst, p, bytes);
    }

    // the helpers below launch on another device's compute queue while one of these lives (tensor parallel by heads)
    struct on_device {
        runner &  r;
        q4_launch keep;
        on_device(runner & rr, int dev) : r(rr), keep(rr.f.L) { r.f.L = q4_launch{dev, q4_queue_compute}; }
        ~on_device() { r.f.L = keep; }
    };

    // tensor parallel by heads: device k's input, its copy of B_CUR (device 0: B_CUR itself)
    const float * heads_input(q4_fwd_htp & X, int k) {
        if (k == 0) {
            return B(B_CUR);
        }
        f.ops->copy_peer(X.dev, X.in, f.L.dev, B(B_CUR), (size_t) (T * d.E) * sizeof(float));
        return X.in;
    }

    // tensor parallel by heads: device k's rows [T][n] of its heads' output (src on device X.dev) into columns of y on
    // the first device: runs of `run` columns, run j from src column j * run to y column y0[j]
    void heads_gather(q4_fwd_htp & X, int k, const float * src, int64_t n, float * y, int64_t ldy,
                      const std::vector<int64_t> & y0, int64_t run) {
        if (k > 0) {
            f.ops->copy_peer(f.L.dev, X.back, X.dev, src, (size_t) (T * n) * sizeof(float));
            src = X.back;
        }
        for (size_t j = 0; j < y0.size(); ++j) {
            q4a_fb c = fb0(q4fb_cols_put);
            c.T      = (int32_t) T;
            c.n      = (int32_t) run;
            c.a      = src + (int64_t) j * run;
            c.lda    = (int32_t) n;
            c.y      = y;
            c.ldy    = (int32_t) ldy;
            c.k0     = (int32_t) y0[j];
            f.fb->fb(f.L, c);
        }
    }

    // ---- tensor parallel by heads, a gated DeltaNet layer: each device its key heads K_d and the value heads that
    // read them (q4w_gdn_split), a gated DeltaNet of its own over its local state; the outputs gathered into B_Y
    void gdn_heads(int il) {
        const int     n   = (int) f.htp.size();
        const int64_t S   = hp.ssm_d_state, Hk = hp.ssm_n_group, Hv = hp.ssm_dt_rank, Hkl = Hk / n, Hvl = Hv / n;
        const int64_t cdl = (2 * Hkl + Hvl) * S, vdl = Hvl * S, ldq = cdl + vdl, ldb = 2 * Hvl;
        const bool    use_mb = f.tp_mb && n == 2 && f.htp[0].dev == 0 && f.htp[1].dev == 1 &&
                            (uint64_t) (T * d.E) * sizeof(float) <= f.tp_mb_slot &&
                            (uint64_t) (T * vdl) * sizeof(float) <= f.tp_mb_slot;
        q4a_tp_xfer mb_back{};
        for (int k = n - 1; k >= 0; --k) {  // the further devices first: they work while the first does its heads
            q4_fwd_htp &      X  = f.htp[(size_t) k];
            const q4w_layer & V  = (*X.views)[(size_t) il];
            const float *     in = nullptr;
            if (use_mb && k == 1) {
                q4a_tp_xfer tx0{};
                tx0.src[0] = B(B_CUR);
                tx0.dst[0] = X.in;
                tx0.len[0] = (uint64_t) (T * d.E) * sizeof(float);
                tx0.bf16_0 = (tx0.len[0] & 31u) == 0u ? 1u : 0u;
                f.fb->tp_mb_send(0, tx0);
                f.fb->tp_mb_recv(0, tx0);
                in = X.in;
            } else {
                in = heads_input(X, k);
            }
            {
                on_device od(*this, X.dev);
                if (V.qkvz.data != nullptr) {
                    mm(V.qkvz, in, d.E, T, X.qkvz, ldq);
                } else {
                    mm(V.qkv, in, d.E, T, X.qkvz, ldq);
                    mm(V.z, in, d.E, T, X.qkvz + cdl, ldq);
                }
                if (V.ba.data != nullptr) {
                    mm(V.ba, in, d.E, T, X.ba, ldb);
                } else {
                    mm(V.beta, in, d.E, T, X.ba, ldb);
                    mm(V.alpha, in, d.E, T, X.ba + Hvl, ldb);
                }
                q4a_gdn ga{};
                ga.seq.step     = reinterpret_cast<const q4_step *>(X.rec);
                ga.seq.rec      = X.rec;
                ga.seq.T_cap    = (int32_t) T;
                ga.st.base       = X.state;
                ga.st.slot_bytes = f.htp_sl->slot_bytes;
                ga.st.off        = f.htp_sl->conv[(size_t) il];
                ga.ssm_off       = f.htp_sl->ssm[(size_t) il];
                ga.Hk            = (int32_t) Hkl;
                ga.Hv            = (int32_t) Hvl;
                ga.S             = (int32_t) S;
                ga.dc            = (int32_t) hp.ssm_d_conv;
                ga.eps           = hp.f_norm_rms_eps;
                ga.qkv           = X.qkvz;
                ga.ld_qkv        = (int32_t) ldq;
                ga.z             = X.qkvz + cdl;
                ga.ld_z          = (int32_t) ldq;
                ga.b             = X.ba;
                ga.ld_b          = (int32_t) ldb;
                ga.al            = X.ba + Hvl;
                ga.ld_al         = (int32_t) ldb;
                ga.conv_w        = V.conv1d.data;
                ga.dt            = V.dt.data;
                ga.a             = V.a.data;
                ga.norm_w        = V.ssm_norm.data;
                ga.x             = X.gx;
                ga.x_raw         = nullptr;
                ga.beta          = X.beta;
                ga.g             = X.g;
                ga.o             = X.o;
                ga.y             = X.y;
                ga.ld_y          = (int32_t) vdl;
                ga.wy            = nullptr;
                ga.wy_floats     = 0;
                if (batch != nullptr) {
                    for (int32_t b = 0; b < n_batch; ++b) {
                        q4a_gdn gb     = ga;
                        gb.seq.step    = X.batch_steps + batch[b].slot;
                        gb.seq.T_cap   = 1;
                        gb.qkv         = X.qkvz + (int64_t) b * ldq;
                        gb.z           = X.qkvz + (int64_t) b * ldq + cdl;
                        gb.b           = X.ba + (int64_t) b * ldb;
                        gb.al          = X.ba + (int64_t) b * ldb + Hvl;
                        gb.x           = X.gx + (int64_t) b * cdl;
                        gb.beta        = X.beta + (int64_t) b * Hvl;
                        gb.g           = X.g + (int64_t) b * Hvl;
                        gb.o           = X.o + (int64_t) b * vdl;
                        gb.y           = X.y + (int64_t) b * vdl;
                        gb.snap_base   = nullptr;
                        gb.snap_stride = 0u;
                        f.ops->gdn_conv(f.L, gb);
                        f.ops->gdn_prep(f.L, gb);
                        f.ops->gdn_scan(f.L, gb);
                        f.ops->gdn_out(f.L, gb);
                    }
                } else {
                    if (f.spec_snap_on && T > 1 && T <= f.spec_snap_max && (size_t) k < f.spec_snap_htp.size() &&
                        f.spec_snap_htp[(size_t) k] != nullptr) {
                        ga.snap_base   = f.spec_snap_htp[(size_t) k];
                        ga.snap_stride = f.htp_sl->slot_bytes;
                    }
                    const bool dec_gdn_fast = f.fast && T <= 8 && ga.S == 128 && ga.dc == 4 && ga.Hv > 0 &&
                                              ga.Hv <= 128 && ga.x_raw == nullptr && f.fb != nullptr &&
                                              f.fb->hc_fast_supported(f.L.dev);
                    if (dec_gdn_fast) {
                        f.fb->gdn_conv_prep_dec(f.L, ga);
                        f.fb->gdn_scan_out_dec(f.L, ga);
                    } else {
                        f.ops->gdn_conv(f.L, ga);
                        f.ops->gdn_prep(f.L, ga);
                        if (f.fast && T >= 32 && ga.S <= 128) {
                            q4a_gdn gw     = ga;
                            gw.seq.T_cap   = (int32_t) T;
                            const bool fo  = ga.S == 128 && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
                            gw.fuse_out    = fo ? 1u : 0u;
                            f.ops->gdn_wy(f.L, gw);
                            if (!fo) {
                                f.ops->gdn_out(f.L, ga);
                            }
                        } else {
                            f.ops->gdn_scan(f.L, ga);
                            f.ops->gdn_out(f.L, ga);
                        }
                    }
                }
            }
            if (use_mb && k == 1) {
                mb_back.src[0]     = X.y;
                mb_back.dst[0]     = B(B_Y) + Hkl * S;
                mb_back.len[0]     = (uint64_t) (T * vdl) * sizeof(float);
                mb_back.mode       = q4_tp_recv_rows;
                mb_back.n_runs     = (uint32_t) (Hv / Hk);
                mb_back.run_bytes  = (uint64_t) (Hkl * S) * sizeof(float);
                mb_back.run_stride = (uint64_t) (Hk * S) * sizeof(float);
                mb_back.out_pitch  = (uint64_t) d.vd * sizeof(float);
                mb_back.bf16_0     = ((mb_back.run_bytes | mb_back.run_stride | mb_back.out_pitch) & 31u) == 0u ? 1u : 0u;
                f.fb->tp_mb_send(1, mb_back);
            }
        }
        for (int k = 0; k < n; ++k) {  // (after every device's work is queued: the first device's own runs meanwhile)
            if (use_mb && k == 1) {
                f.fb->tp_mb_recv(1, mb_back);
                continue;
            }
            std::vector<int64_t> y0;   // value heads [m Hk + k Hkl, ..) for each m < Hv / Hk
            for (int64_t m = 0; m < Hv / Hk; ++m) {
                y0.push_back((m * Hk + k * Hkl) * S);
            }
            heads_gather(f.htp[(size_t) k], k, f.htp[(size_t) k].y, vdl, B(B_Y), d.vd, y0, Hkl * S);
        }
    }

    // ---- tensor parallel by heads, an attention layer: each device its query heads and the kv heads they read, its
    // K/V in its local pages; the QSA indexer ran on the first device (picked: its pools, host copy in f.h_i)
    void attn_heads(int il, const int32_t * picked, int32_t n_top, const int32_t * n_top_per_b = nullptr,
                    int32_t batch_top_stride = 0) {
        const int     n    = (int) f.htp.size();
        const int64_t hd   = d.hd, nh = hp.n_head[(size_t) il] / n, nkvh = hp.n_head_kv[(size_t) il] / n;
        const int64_t nq   = nh * hd, nkv = nkvh * hd, nq_all = nq * n;
        const q4_kv_layout & kl = *f.htp_kl;
        const uint64_t b_in = (uint64_t) (T * d.E) * sizeof(float);
        const int64_t  pk_elems =
            (batch != nullptr && n_top_per_b != nullptr) ? ((int64_t) n_batch * batch_top_stride) : (T * n_top);
        const uint64_t b_pk = picked != nullptr && pk_elems > 0 ? (uint64_t) pk_elems * sizeof(int32_t) : 0u;
        const bool     use_mb = f.tp_mb && n == 2 && f.htp[0].dev == 0 && f.htp[1].dev == 1 &&
                            q4_tp_mb_align16(b_in) + b_pk <= f.tp_mb_slot &&
                            (uint64_t) (T * nq) * sizeof(float) <= f.tp_mb_slot;
        q4a_tp_xfer mb_back{};
        for (int k = n - 1; k >= 0; --k) {
            q4_fwd_htp &      X  = f.htp[(size_t) k];
            const q4w_layer & V  = (*X.views)[(size_t) il];
            const float *     in = nullptr;
            const int32_t *   pk = picked;
            if (use_mb && k == 1) {
                q4a_tp_xfer tx0{};
                tx0.src[0] = B(B_CUR);
                tx0.dst[0] = X.in;
                tx0.len[0] = b_in;
                tx0.bf16_0 = (b_in & 31u) == 0u ? 1u : 0u;
                if (picked != nullptr && b_pk > 0) {
                    tx0.src[1] = picked;
                    tx0.dst[1] = X.picked;
                    tx0.len[1] = b_pk;
                    pk         = X.picked;
                }
                f.fb->tp_mb_send(0, tx0);
                f.fb->tp_mb_recv(0, tx0);
                in = X.in;
            } else {
                in = heads_input(X, k);
                if (k > 0 && picked != nullptr && b_pk > 0) {
                    f.ops->copy_peer(X.dev, X.picked, f.L.dev, picked, (size_t) b_pk);
                    pk = X.picked;
                }
            }
            const float * rope = reinterpret_cast<const float *>(X.rec + st.off_rope);
            q4a_kv        kv{};
            kv.pages       = X.pages;
            kv.pages_host  = X.pages_host;
            kv.n_dev_pages = X.n_dev_pages;
            kv.page_bytes = kl.page_bytes;
            kv.page_cells = kl.page_cells;
            kv.page_tab   = X.page_tab;
            kv.max_pages  = f.max_pages;
            kv.k_off      = kl.k_off[(size_t) il];
            kv.v_off      = kl.v_off[(size_t) il];
            kv.kp_off     = 0;
            kv.kv_type    = kl.kv_type;
            kv.nkv        = (int32_t) nkvh;
            kv.hd         = (int32_t) hd;
            kv.n_ctx      = f.n_ctx;
            {
                on_device od(*this, X.dev);
                mm(V.wq, in, d.E, T, X.qf, 2 * nq);
                norm(X.qf, 2 * hd, X.q, hd, T * nh, hd, V.q_norm, 1, rope, (int32_t) nh);
                mm(V.wk, in, d.E, T, X.k, nkv);
                mm(V.wv, in, d.E, T, X.v, nkv);
                norm(X.k, hd, X.k, hd, T * nkvh, hd, V.k_norm, 1, rope, (int32_t) nkvh);
                if (batch != nullptr) {
                    const uint64_t rb = kv_region(kl, il);
                    for (int32_t b = 0; b < n_batch; ++b) {
                        const q4_batch_item & bi = batch[b];
                        q4a_fb                w  = fb_item(q4fb_kv_write, b);
                        w.n                      = (int32_t) nkv;
                        w.a                      = X.k + (int64_t) b * nkv;
                        w.b                      = X.v + (int64_t) b * nkv;
                        w.kv                     = kv;
                        f.fb->fb(f.L, w);
                        const int32_t npg = (int32_t) ((bi.n0 + 1 + kl.page_cells - 1) / kl.page_cells);
                        q4a_kv        kvs = kv;
                        if (X.kv_stage != nullptr && bi.has_host && (uint64_t) npg * rb <= X.kv_stage_bytes) {
                            kvs = kv_staged(rb, kv, 0, npg, X.kv_stage, X.stage_tab, bi.slot);
                        }
                        const int32_t nt = n_top_per_b != nullptr ? n_top_per_b[b] : 0;
                        q4a_fb        a  = fb_item(q4fb_attn, b);
                        a.a              = X.q + (int64_t) b * nq;
                        a.lda            = (int32_t) hd;
                        a.b              = X.qf + (int64_t) b * 2 * nq + hd;
                        a.ldb            = (int32_t) (2 * hd);
                        a.y              = X.att + (int64_t) b * nq;
                        a.ldy            = (int32_t) hd;
                        a.idx            = (nt > 0 && pk != nullptr) ? (pk + (int64_t) b * batch_top_stride) : nullptr;
                        a.n_top          = nt;
                        a.kp             = (int32_t) d.kp;
                        a.n_pools        = bi.n_pools;
                        a.nh             = (int32_t) nh;
                        a.nkv            = (int32_t) nkvh;
                        a.alpha          = 1.0f / std::sqrt((float) hd);
                        a.kv             = kvs;
                        f.fb->fb(f.L, a);
                    }
                } else {
                    q4a_fb w = fb0(q4fb_kv_write);
                    w.n      = (int32_t) nkv;
                    w.a      = X.k;
                    w.b      = X.v;
                    w.kv     = kv;
                    f.fb->fb(f.L, w);
                    // KV streaming: the layer's region of the sequence's pages staged here (as attn() does on its device)
                    const int32_t  npg = (int32_t) ((st.n0 + T + kl.page_cells - 1) / kl.page_cells);
                    const uint64_t rb  = kv_region(kl, il);
                    q4a_kv         kvs = kv;
                    if (X.kv_stage != nullptr && f.kv_slot_has_host && (uint64_t) npg * rb <= X.kv_stage_bytes) {
                        kvs = kv_staged(rb, kv, 0, npg, X.kv_stage, X.stage_tab);
                    }
                    q4a_fb a  = fb0(q4fb_attn);
                    a.a       = X.q;
                    a.lda     = (int32_t) hd;
                    a.b       = X.qf + hd;
                    a.ldb     = (int32_t) (2 * hd);
                    a.y       = X.att;
                    a.ldy     = (int32_t) hd;
                    a.idx     = pk;
                    a.n_top   = n_top;
                    a.kp      = (int32_t) d.kp;
                    a.n_pools = st.n_pools;
                    a.nh      = (int32_t) nh;
                    a.nkv     = (int32_t) nkvh;
                    a.alpha   = 1.0f / std::sqrt((float) hd);
                    a.kv      = kvs;
                    f.fb->fb(f.L, a);
                }
            }
            if (use_mb && k == 1) {
                mb_back.src[0]     = X.att;
                mb_back.dst[0]     = B(B_ATT) + nq;
                mb_back.len[0]     = (uint64_t) (T * nq) * sizeof(float);
                mb_back.mode       = q4_tp_recv_rows;
                mb_back.n_runs     = 1u;
                mb_back.run_bytes  = (uint64_t) nq * sizeof(float);
                mb_back.run_stride = 0u;
                mb_back.out_pitch  = (uint64_t) nq_all * sizeof(float);
                mb_back.bf16_0     = ((mb_back.run_bytes | mb_back.out_pitch) & 31u) == 0u ? 1u : 0u;
                f.fb->tp_mb_send(1, mb_back);
            }
        }
        for (int k = 0; k < n; ++k) {
            if (use_mb && k == 1) {
                f.fb->tp_mb_recv(1, mb_back);
                continue;
            }
            heads_gather(f.htp[(size_t) k], k, f.htp[(size_t) k].att, nq, B(B_ATT), nq_all, {k * nq}, nq);
        }
    }

    void gdn(int il, const q4w_layer & L) {
        if (!f.htp.empty() && il < (int) hp.n_layer) {  // tensor parallel by heads
            gdn_heads(il);
            mm(L.ssm_out, B(B_Y), d.vd, T, B(B_BLK), d.E);
            return;
        }
        const int64_t ldq = d.cd + d.vd, ldb = 2 * d.Hv;
        const auto fitq_imma_ok = [](const q4_wdesc & w, int64_t need_k) -> bool {
            if (w.data == nullptr || w.tp != nullptr || !q4::is_fitq_type(w.type) || w.fq == nullptr ||
                !w.fq->repacked || w.n_out <= 0 || (w.n_out % 128) != 0 || w.fq_slice < 0 ||
                w.fq_slice >= w.fq->n_slices) {
                return false;
            }
            const q4_fitq_slice & sl = w.fq->slices[w.fq_slice];
            return sl.K == w.n_in && sl.K == need_k && sl.K > 0 && (sl.K % 64) == 0 && sl.K <= 8192 &&
                   sl.rot_out >= 1 && sl.rot_out <= 128 && (128 % sl.rot_out) == 0;
        };
        const bool bf16_gdn = f.fast && batch == nullptr && (st.flags & q4_step_window) == 0 && T >= 64 &&
                              !(f.spec_snap_on && T <= f.spec_snap_max && f.spec_snap_main != nullptr) &&
                              L.qkvz.data == nullptr && hp.ssm_d_state == 128 && hp.ssm_d_conv == 4 && d.Hv > 0 && d.Hv <= 128 &&
                              d.vd == 4096 && (d.cd & 3) == 0 && (d.vd & 3) == 0 && f.fb != nullptr &&
                              f.fb->hc_fast_supported(f.L.dev) && fitq_imma_ok(L.qkv, d.E) && fitq_imma_ok(L.z, d.E) &&
                              fitq_imma_ok(L.ssm_out, d.vd) &&
                              L.ssm_out.fq->slices[L.ssm_out.fq_slice].rot_in == 4096;
        float * const z_bf16 =
            reinterpret_cast<float *>(reinterpret_cast<uint16_t *>(B(B_QKVZ)) + (int64_t) T * d.cd);
        const bool no_win_early = (st.flags & q4_step_window) == 0;
        const bool gdn_dec_par  = f.fast && no_win_early && batch == nullptr && f.ep.empty() && f.htp.empty() &&
                                  T <= 8 && hp.ssm_d_state == 128 && hp.ssm_d_conv == 4 && d.Hv > 0 && d.Hv <= 128 &&
                                  L.qkvz.data == nullptr && L.ba.data == nullptr && !bf16_gdn &&
                                  f.L.queue == q4_queue_compute && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev) &&
                                  (L.beta.type == q4::T_BF16 || L.beta.type == q4::T_F32) &&
                                  (L.alpha.type == q4::T_BF16 || L.alpha.type == q4::T_F32) &&
                                  L.beta.tp == nullptr && L.alpha.tp == nullptr;
        const q4_launch Laux_gdn{ f.L.dev, q4_queue_copy };
        if (gdn_dec_par) {
            // Overlap FITQ qkv on f.L (launched first so 3-CTA rot_a8 starts immediately) with BF16 beta+alpha on Laux,
            // then overlap gdn_conv_prep_dec on Laux behind FITQ z.
            aux_fork(Laux_gdn);
            mmc(q4fast_gdn, L.qkv, B(B_CUR), d.E, T, B(B_QKVZ), ldq);
            {
                on_queue oq(f, q4_queue_copy);
                mm_fused(B(B_CUR), d.E, T,
                         {mm_job{&L.beta, B(B_BA), ldb}, mm_job{&L.alpha, B(B_BA) + d.Hv, ldb}}, q4fast_gdn);
            }
            aux_fork(Laux_gdn);
        } else {
            if (L.qkvz.data != nullptr) {
                mmc(q4fast_gdn, L.qkvz, B(B_CUR), d.E, T, B(B_QKVZ), ldq);
            } else if (bf16_gdn) {
                mm(L.qkv, B(B_CUR), d.E, T, B(B_QKVZ), d.cd, 16, 1.0f, 0, nullptr, 0, nullptr, q4fast_gdn);
                mm(L.z, B(B_CUR), d.E, T, z_bf16, d.vd, 16, 1.0f, 0, nullptr, 0, nullptr, q4fast_gdn);
            } else {
                mmc(q4fast_gdn, L.qkv, B(B_CUR), d.E, T, B(B_QKVZ), ldq);
                mmc(q4fast_gdn, L.z, B(B_CUR), d.E, T, B(B_QKVZ) + d.cd, ldq);
            }
            if (L.ba.data != nullptr) {
                mmc(q4fast_gdn, L.ba, B(B_CUR), d.E, T, B(B_BA), ldb);
            } else if (T <= 8) {
                mm_fused(B(B_CUR), d.E, T,
                         {mm_job{&L.beta, B(B_BA), ldb}, mm_job{&L.alpha, B(B_BA) + d.Hv, ldb}}, q4fast_gdn);
            } else if (f.fast && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev) &&
                       L.beta.data != nullptr && L.alpha.data != nullptr && L.beta.tp == nullptr && L.alpha.tp == nullptr &&
                       L.beta.type == L.alpha.type &&
                       (L.beta.type == q4::T_BF16 || L.beta.type == q4::T_F32) &&
                       L.beta.n_out <= 32 && L.alpha.n_out <= 32) {
                q4a_mm a0{}, a1{};
                a0.w = L.beta;  a0.x = B(B_CUR); a0.ldx = (int32_t) d.E; a0.y = B(B_BA);        a0.ldy = (int32_t) ldb; a0.T = (int32_t) T;
                a1.w = L.alpha; a1.x = B(B_CUR); a1.ldx = (int32_t) d.E; a1.y = B(B_BA) + d.Hv; a1.ldy = (int32_t) ldb; a1.T = (int32_t) T;
                f.fb->mm_pair_bf16(f.L, a0, a1);
            } else {
                mmc(q4fast_gdn, L.beta, B(B_CUR), d.E, T, B(B_BA), ldb);
                mmc(q4fast_gdn, L.alpha, B(B_CUR), d.E, T, B(B_BA) + d.Hv, ldb);
            }
        }
        q4a_gdn g{};
        g.seq       = seq();
        g.st        = state_at(f.sl->conv[(size_t) il], true);
        g.ssm_off   = f.sl->ssm[(size_t) il];
        g.Hk        = (int32_t) hp.ssm_n_group;
        g.Hv        = (int32_t) hp.ssm_dt_rank;
        g.S         = (int32_t) hp.ssm_d_state;
        g.dc        = (int32_t) hp.ssm_d_conv;
        g.eps       = hp.f_norm_rms_eps;
        g.qkv       = B(B_QKVZ);
        g.ld_qkv    = (int32_t) (bf16_gdn ? d.cd : ldq);
        g.z         = bf16_gdn ? z_bf16 : (B(B_QKVZ) + d.cd);
        g.ld_z      = (int32_t) (bf16_gdn ? d.vd : ldq);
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
        if (batch != nullptr) {
            for (int32_t b = 0; b < n_batch; ++b) {
                q4a_gdn gb     = g;
                gb.seq.step    = f.batch_steps + batch[b].slot;
                gb.seq.T_cap   = 1;
                gb.qkv         = B(B_QKVZ) + (int64_t) b * ldq;
                gb.z           = B(B_QKVZ) + (int64_t) b * ldq + d.cd;
                gb.b           = B(B_BA) + (int64_t) b * ldb;
                gb.al          = B(B_BA) + (int64_t) b * ldb + d.Hv;
                gb.x           = B(B_X) + (int64_t) b * d.cd;
                gb.beta        = B(B_BETA) + (int64_t) b * d.Hv;
                gb.g           = B(B_G) + (int64_t) b * d.Hv;
                gb.o           = B(B_O) + (int64_t) b * d.vd;
                gb.y           = B(B_Y) + (int64_t) b * d.vd;
                gb.snap_base   = nullptr;
                gb.snap_stride = 0u;
                f.ops->gdn_conv(f.L, gb);
                f.ops->gdn_prep(f.L, gb);
                f.ops->gdn_scan(f.L, gb);
                f.ops->gdn_out(f.L, gb);
            }
        } else {
            if (f.spec_snap_on && T > 1 && T <= f.spec_snap_max && f.spec_snap_main != nullptr) {
                g.snap_base   = f.spec_snap_main;
                g.snap_stride = f.spec_snap_bf16 ? (f.sl->slot_bytes >> 1) : f.sl->slot_bytes;
                g.snap_bf16   = f.spec_snap_bf16 ? 1u : 0u;
            } else if (f.prefill_snap_rp != nullptr && T >= 32) {
                g.snap_base   = f.prefill_snap_rp;
                g.snap_stride = 0u;
                g.snap_bf16   = 0u;
            }
            const bool no_win       = (st.flags & q4_step_window) == 0;
            const bool dec_gdn_fast = f.fast && no_win && T <= 8 && g.S == 128 && g.dc == 4 && g.Hv > 0 && g.Hv <= 128 &&
                                      g.x_raw == nullptr && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
            if (gdn_dec_par) {
                f.fb->gdn_conv_prep_dec(Laux_gdn, g);
                mmc(q4fast_gdn, L.z, B(B_CUR), d.E, T, B(B_QKVZ) + d.cd, ldq);
                aux_join(Laux_gdn);
                f.fb->gdn_scan_out_dec(f.L, g);
            } else if (dec_gdn_fast) {
                f.fb->gdn_conv_prep_dec(f.L, g);
                f.fb->gdn_scan_out_dec(f.L, g);
            } else if (!(T == 1 && !f.spec_snap_on && q4_dev_gdn_step_t1(*f.ops, f.L, g))) {
                if (f.fast && no_win && T >= 16 && g.S == 128 && g.dc == 4 && g.Hv > 0 && g.Hv <= 128 &&
                    (g.snap_base == nullptr || g.snap_stride == 0u) && g.x_raw == nullptr && f.fb != nullptr &&
                    f.fb->hc_fast_supported(f.L.dev)) {
                    q4a_gdn gcp   = g;
                    gcp.seq.T_cap = (int32_t) T;
                    gcp.fuse_out  = bf16_gdn ? 2u : 0u;
                    f.fb->gdn_conv_prep_fast(f.L, gcp);
                } else {
                    f.ops->gdn_conv(f.L, g);
                    f.ops->gdn_prep(f.L, g);
                }
                if (f.fast && no_win && T >= 32 && g.S <= 128) {
                    q4a_gdn gw    = g;
                    gw.seq.T_cap  = (int32_t) T;
                    const bool fo = g.S == 128 && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
                    gw.fuse_out   = (fo ? 1u : 0u) | (bf16_gdn ? 2u : 0u);
                    f.ops->gdn_wy(f.L, gw);
                    if (!fo) {
                        f.ops->gdn_out(f.L, g);
                    }
                } else {
                    f.ops->gdn_scan(f.L, g);
                    f.ops->gdn_out(f.L, g);
                }
            }
        }
        if (bf16_gdn) {
            mm(L.ssm_out, B(B_Y), d.vd, T, B(B_BLK), d.E, 32, 1.0f, 0, nullptr, 0, nullptr, q4fast_gdn);
        } else {
            mmc(q4fast_gdn, L.ssm_out, B(B_Y), d.vd, T, B(B_BLK), d.E);
        }
    }

    // ---- attention, dense or QSA (q4_ref.cpp attn_layer), on the device (G8): the projections; the prep (q and k
    // normed and rotated, the gate, K and V into the pages, the indexer queries); for QSA the pools the step completes
    // and the unfinished block, then the scores and the top-k; the attention over the kept cells times the gate
    void attn(int il, const q4w_layer & L) {
        const int64_t nh = hp.n_head[(size_t) il], nkvh = hp.n_head_kv[(size_t) il], hd = d.hd;
        const int64_t nq = nh * hd, nkv = nkvh * hd;
        if (batch == nullptr && f.kv_stage == nullptr && !f.m->file().is_fitq() && !f.m->file().is_exl3()) {
            if (f.htp.empty() || il >= (int) hp.n_layer) {
                attn_gguf(il, L);
                return;
            }
            if (f.htp[0].part != nullptr) {
                attn_heads_gguf(il, L);
                return;
            }
        }
        const float * rope = reinterpret_cast<const float *>(f.rec + st.off_rope);
        const q4a_kv  kv   = kv_of(il);

        // Multi-request batched decode: share all projections (idx_k/idx_q/wq/wk/wv/wo) across all B sequences,
        // executing only the per-slot stateful KV/QSA/attention ops per sequence b.
        if (batch != nullptr) {
            const bool    use_htp  = !f.htp.empty() && il < (int) hp.n_layer;
            const int32_t max_top  = (L.qsa && d.kp > 0) ? (int32_t) (hp.indexer_top_k / d.kp) : 0;
            int32_t *     dpick_b0 = f.dev_i32 + (int64_t) f.T_cap * d.k0;
            std::vector<int32_t> n_top_b((size_t) n_batch, 0);
            bool                 any_top = false;
            if (L.qsa) {
                mm(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
                mm(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim);
                norm(B(B_QI), d.idim, B(B_QI), d.idim, T * d.ih, d.idim, L.idx_q_norm, 1, rope, (int32_t) d.ih);
            }
            if (!use_htp) {
                mm(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq);
                norm(B(B_QF), 2 * hd, B(B_Q), hd, T * nh, hd, L.q_norm, 1, rope, (int32_t) nh);
                mm(L.wk, B(B_CUR), d.E, T, B(B_K), nkv);
                mm(L.wv, B(B_CUR), d.E, T, B(B_V), nkv);
                norm(B(B_K), hd, B(B_K), hd, T * nkvh, hd, L.k_norm, 1, rope, (int32_t) nkvh);
            }
            const q4a_state pst = L.qsa ? state_at(f.sl->pool[(size_t) il]) : q4a_state{};
            for (int32_t b = 0; b < n_batch; ++b) {
                const q4_batch_item & bi     = batch[b];
                const int32_t         npg    = (int32_t) ((bi.n0 + 1 + f.kl->page_cells - 1) / f.kl->page_cells);
                const bool            stage  =
                    f.kv_stage != nullptr && bi.has_host && (uint64_t) npg * kv_region(il) <= f.kv_stage_bytes;
                bool                  staged = false;
                q4a_kv                kvs    = kv;
                const int32_t *       picked = nullptr;
                int32_t               n_top  = 0;
                if (L.qsa) {
                    if (bi.n_pools > bi.pool0) {
                        q4a_fb p  = fb_item(q4fb_qsa_pool, b);
                        p.n       = (int32_t) d.idim;
                        p.a       = B(B_KRAW) + (int64_t) b * d.idim;
                        p.w       = L.idx_k_norm.data;
                        p.eps     = hp.f_norm_rms_eps;
                        p.rope    = f.batch_pool_rope + (int64_t) b * hp.n_rot;
                        p.n_rot   = (int32_t) hp.n_rot;
                        p.kp      = (int32_t) d.kp;
                        p.kv      = kv;
                        p.st      = pst;
                        f.fb->fb(f.L, p);
                    }
                    q4a_fb k  = fb_item(q4fb_qsa_keep, b);
                    k.n       = (int32_t) d.idim;
                    k.a       = B(B_KRAW) + (int64_t) b * d.idim;
                    k.kp      = (int32_t) d.kp;
                    k.kv      = kv;
                    k.st      = pst;
                    k.ka      = kraw_at(il);
                    f.fb->fb(f.L, k);
                    const int64_t n_pool = kpool_pad((uint32_t) bi.n_pools);
                    n_top                = (int32_t) std::min<int64_t>(n_pool, hp.indexer_top_k / d.kp);
                    if (n_top >= bi.n_pools) {
                        n_top = 0;
                    } else {
                        q4a_fb s  = fb_item(q4fb_qsa_score, b);
                        s.n       = (int32_t) d.ih;
                        s.a       = B(B_QI) + (int64_t) b * d.ih * d.idim;
                        s.y       = B(B_SCORE);
                        s.ldy     = (int32_t) n_pool;
                        s.kp      = (int32_t) d.kp;
                        s.alpha   = 1.0f / std::sqrt((float) d.idim);
                        if (stage) {
                            kvs    = kv_staged(il, kv, 0, npg, bi.slot);
                            staged = true;
                        }
                        s.kv    = kvs;
                        s.kv.hd = (int32_t) d.idim;
                        f.fb->fb(f.L, s);
                        int32_t * dpick = use_htp ? (dpick_b0 + (int64_t) b * max_top) : dpick_b0;
                        if (f.fast) {
                            q4a_fb tk  = fb_item(q4fb_qsa_topk, b);
                            tk.a       = B(B_SCORE);
                            tk.lda     = (int32_t) n_pool;
                            tk.out_i32 = dpick;
                            tk.n_top   = n_top;
                            tk.kp      = (int32_t) d.kp;
                            f.fb->fb(f.L, tk);
                        } else {
                            f.h_f.resize((size_t) n_pool);
                            f.ops->copy(f.L, f.h_f.data(), B(B_SCORE), (size_t) n_pool * sizeof(float));
                            f.h_i.assign((size_t) n_top, -1);
                            std::vector<int32_t> ord((size_t) n_pool);
                            std::iota(ord.begin(), ord.end(), 0);
                            const float * row = f.h_f.data();
                            std::partial_sort(ord.begin(), ord.begin() + n_top, ord.end(),
                                              [row](int32_t a, int32_t c) { return row[a] > row[c]; });
                            std::vector<int32_t> pk;
                            for (int32_t j = 0; j < n_top; ++j) {
                                const int32_t pl = ord[(size_t) j];
                                if (pl >= 0 && pl < bi.n_pools && row[pl] > -INFINITY) {
                                    pk.push_back(pl);
                                }
                            }
                            std::sort(pk.begin(), pk.end());
                            std::copy(pk.begin(), pk.end(), f.h_i.begin());
                            f.ops->copy(f.L, dpick, f.h_i.data(), f.h_i.size() * sizeof(int32_t));
                        }
                        picked           = dpick;
                        n_top_b[(size_t) b] = n_top;
                        any_top          = true;
                    }
                }
                if (!use_htp) {
                    q4a_fb w = fb_item(q4fb_kv_write, b);
                    w.n      = (int32_t) nkv;
                    w.a      = B(B_K) + (int64_t) b * nkv;
                    w.b      = B(B_V) + (int64_t) b * nkv;
                    w.kv     = kv;
                    f.fb->fb(f.L, w);
                    if (stage) {
                        kvs = kv_staged(il, kv, staged ? (int32_t) (bi.n0 / f.kl->page_cells) : 0, npg, bi.slot);
                    }
                    q4a_fb a  = fb_item(q4fb_attn, b);
                    a.a       = B(B_Q) + (int64_t) b * nq;
                    a.lda     = (int32_t) hd;
                    a.b       = B(B_QF) + (int64_t) b * 2 * nq + hd;
                    a.ldb     = (int32_t) (2 * hd);
                    a.y       = B(B_ATT) + (int64_t) b * nq;
                    a.ldy     = (int32_t) hd;
                    a.idx     = picked;
                    a.n_top   = n_top;
                    a.kp      = (int32_t) d.kp;
                    a.nh      = (int32_t) nh;
                    a.nkv     = (int32_t) nkvh;
                    a.alpha   = 1.0f / std::sqrt((float) hd);
                    a.kv      = kvs;
                    f.fb->fb(f.L, a);
                }
            }
            if (use_htp) {
                attn_heads(il, any_top ? dpick_b0 : nullptr, 0, n_top_b.data(), max_top);
            }
            mm(L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
            return;
        }

        const int32_t * picked = nullptr;
        int32_t         n_top  = 0;
        // KV streaming in a prompt step: the layer's region of every page staged in VRAM once (score, attention)
        // (a decode step too while the layer's region of the sequence's pages is small: its query heads would read each
        // K/V row across PCIe again and again; past 64 MiB they read in place, the QSA layers only their picked pools)
        const int32_t npg    = (int32_t) ((st.n0 + T + f.kl->page_cells - 1) / f.kl->page_cells);
        const bool    stage  = f.kv_stage != nullptr && f.kv_slot_has_host &&
                            (uint64_t) npg * kv_region(il) <= f.kv_stage_bytes;
        bool          staged = false;
        q4a_kv        kvs    = kv;
        const bool use_htp_attn = !f.htp.empty() && il < (int) hp.n_layer;
        const bool fuse_attn_kv = L.qsa && !use_htp_attn && T <= 8;
        const bool attn_par     = fuse_attn_kv && f.fast && !stage && f.htp.empty() && f.ep.empty() &&
                                  f.L.queue == q4_queue_compute && f.fb != nullptr &&
                                  f.fb->hc_fast_supported(f.L.dev) && q4::is_fitq_type(L.wq.type) &&
                                  !q4::is_fitq_type(L.idx_k.type) && !q4::is_fitq_type(L.idx_q.type) &&
                                  !q4::is_fitq_type(L.wk.type) && !q4::is_fitq_type(L.wv.type);
        if (attn_par) {
            // Overlap i8g128 {idx_k,idx_q,wk,wv} + QSA pool/keep/score/topk + K norm + KV write on Laux
            // concurrently with FITQ wq + Q norm on f.L (disjoint buffers & scratch).
            const q4_launch Laux{ f.L.dev, q4_queue_copy };
            aux_fork(Laux);
            {
                on_queue oq(f, q4_queue_copy);
                mm_fused(B(B_CUR), d.E, T,
                         {mm_job{&L.idx_k, B(B_KRAW), d.idim}, mm_job{&L.idx_q, B(B_QI), d.ih * d.idim},
                          mm_job{&L.wk, B(B_K), nkv}, mm_job{&L.wv, B(B_V), nkv}});
                const q4a_state pst = state_at(f.sl->pool[(size_t) il]);
                if (st.n_pools > st.pool0 || (f.fast && T <= 8 && d.kp >= 1)) {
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
                norm(B(B_QI), d.idim, B(B_QI), d.idim, T * d.ih, d.idim, L.idx_q_norm, 1, rope, (int32_t) d.ih);
                const int64_t n_pool = kpool_pad((uint32_t) st.n_pools);
                n_top                = (int32_t) std::min<int64_t>(n_pool, hp.indexer_top_k / d.kp);
                if (n_top >= st.n_pools) {
                    n_top = 0;
                } else {
                    q4a_fb s  = fb0(q4fb_qsa_score);
                    s.n       = (int32_t) d.ih;
                    s.a       = B(B_QI);
                    s.y       = B(B_SCORE);
                    s.ldy     = (int32_t) n_pool;
                    s.kp      = (int32_t) d.kp;
                    s.n_pools = st.n_pools;
                    s.alpha   = 1.0f / std::sqrt((float) d.idim);
                    s.kv      = kvs;
                    s.kv.hd   = (int32_t) d.idim;
                    f.fb->fb(f.L, s);
                    int32_t * dpick = f.dev_i32 + (int64_t) f.T_cap * d.k0;
                    q4a_fb    tk    = fb0(q4fb_qsa_topk);
                    tk.a            = B(B_SCORE);
                    tk.lda          = (int32_t) n_pool;
                    tk.out_i32      = dpick;
                    tk.n_top        = n_top;
                    tk.kp           = (int32_t) d.kp;
                    tk.n_pools      = st.n_pools;
                    f.fb->fb(f.L, tk);
                    picked = dpick;
                }
                norm(B(B_K), hd, B(B_K), hd, T * nkvh, hd, L.k_norm, 1, rope, (int32_t) nkvh);
                q4a_fb w = fb0(q4fb_kv_write);
                w.n      = (int32_t) nkv;
                w.a      = B(B_K);
                w.b      = B(B_V);
                w.kv     = kv;
                f.fb->fb(f.L, w);
            }
            mm(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq);
            norm(B(B_QF), 2 * hd, B(B_Q), hd, T * nh, hd, L.q_norm, 1, rope, (int32_t) nh);
            aux_join(Laux);
        } else {
        if (fuse_attn_kv) {
            mm_fused(B(B_CUR), d.E, T,
                     {mm_job{&L.idx_k, B(B_KRAW), d.idim}, mm_job{&L.idx_q, B(B_QI), d.ih * d.idim},
                      mm_job{&L.wk, B(B_K), nkv}, mm_job{&L.wv, B(B_V), nkv}});
        }
        if (L.qsa) {
            if (!fuse_attn_kv) {
                mm(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
            }
            const q4a_state pst = state_at(f.sl->pool[(size_t) il]);
            if (st.n_pools > st.pool0 || (f.fast && T <= 8 && d.kp >= 1)) {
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
            if (f.prefill_snap_rp != nullptr && T >= 32) {
                k.snap_base   = f.prefill_snap_rp;
                k.snap_stride = 0u;
            }
            f.fb->fb(f.L, k);
            if (!fuse_attn_kv) {
                mm(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim);
            }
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
                if (stage) {
                    kvs    = kv_staged(il, kv, 0, npg);
                    staged = true;
                }
                s.kv      = kvs;
                s.kv.hd   = (int32_t) d.idim;
                f.fb->fb(f.L, s);
                int32_t * dpick = f.dev_i32 + (int64_t) f.T_cap * d.k0;
                if (f.fast) {
                    q4a_fb tk  = fb0(q4fb_qsa_topk);
                    tk.a       = B(B_SCORE);
                    tk.lda     = (int32_t) n_pool;
                    tk.out_i32 = dpick;
                    tk.n_top   = n_top;
                    tk.kp      = (int32_t) d.kp;
                    tk.n_pools = st.n_pools;
                    f.fb->fb(f.L, tk);
                } else {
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
                    f.ops->copy(f.L, dpick, f.h_i.data(), f.h_i.size() * sizeof(int32_t));
                }
                picked = dpick;
            }
        }
        if (!f.htp.empty() && il < (int) hp.n_layer) {  // tensor parallel by heads
            attn_heads(il, picked, n_top);
            mm(L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
            return;
        }
        mm(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq);
        norm(B(B_QF), 2 * hd, B(B_Q), hd, T * nh, hd, L.q_norm, 1, rope, (int32_t) nh);
        if (!fuse_attn_kv) {
            if (T <= 8) {
                mm_fused(B(B_CUR), d.E, T, {mm_job{&L.wk, B(B_K), nkv}, mm_job{&L.wv, B(B_V), nkv}});
            } else {
                mm(L.wk, B(B_CUR), d.E, T, B(B_K), nkv);
                mm(L.wv, B(B_CUR), d.E, T, B(B_V), nkv);
            }
        }
        norm(B(B_K), hd, B(B_K), hd, T * nkvh, hd, L.k_norm, 1, rope, (int32_t) nkvh);
        q4a_fb w = fb0(q4fb_kv_write);
        w.n      = (int32_t) nkv;
        w.a      = B(B_K);
        w.b      = B(B_V);
        w.kv     = kv;
        f.fb->fb(f.L, w);
        }
        if (stage) {  // the step's own cells into the stage (all of it when the score did not stage it)
            kvs = kv_staged(il, kv, staged ? (int32_t) (st.n0 / f.kl->page_cells) : 0, npg);
        }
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
        a.kv      = kvs;
        f.fb->fb(f.L, a);
        mm(L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
    }

    // expert parallel: the products of the experts device X holds for the columns routed to them (in `cols` order,
    // expert by expert: positions first[e] .. first[e + 1] - 1), on X's queue; marks them in `elsewhere`. Returns
    // the columns it took (their slots are in X.idx0, their results will be in X.y, compact)
    int64_t ep_launch(q4_fwd_ep & X, int il, const std::vector<int32_t> & first, const std::vector<int32_t> & cols,
                      std::vector<char> & elsewhere, int64_t nff) {
        const q4w_layer &    HL = f.plan->host.layers[(size_t) il];
        const q4w_layer &    EL = X.views->layers[(size_t) il];
        std::vector<int32_t> idx;
        std::vector<int64_t> ex, q0;  // the experts, their first compact position
        for (int64_t e = 0; e < d.ne; ++e) {
            if (first[(size_t) e + 1] == first[(size_t) e] || (size_t) e >= HL.expert_dev.size() ||
                HL.expert_dev[(size_t) e] != X.dev || HL.expert_tier[(size_t) e] != q4w_tier::vram) {
                continue;
            }
            elsewhere[(size_t) e] = 1;
            ex.push_back(e);
            q0.push_back((int64_t) idx.size());
            idx.insert(idx.end(), cols.begin() + first[(size_t) e], cols.begin() + first[(size_t) e + 1]);
        }
        const int64_t n1 = (int64_t) idx.size();
        if (n1 == 0) {
            return 0;
        }
        q0.push_back(n1);
        // this device: the columns' input rows (token row of slot s: s / k0), gathered compactly, then over to X
        put_dev(X.idx0, idx.data(), idx.size() * sizeof(int32_t));
        q4a_fb g = fb0(q4fb_rows_gather);
        g.T      = (int32_t) n1;
        g.n      = (int32_t) d.E;
        g.k0     = (int32_t) d.k0;
        g.idx    = X.idx0;
        g.a      = B(B_CUR);
        g.y      = X.x0;
        f.fb->fb(f.L, g);
        f.ops->copy_peer(X.dev, X.x, f.L.dev, X.x0, (size_t) n1 * (size_t) d.E * sizeof(float));
        const q4_launch LX{X.dev, q4_queue_compute};
        const bool      merged  = EL.gate_up_exps.experts != nullptr;
        const bool      grouped = merged && EL.gate_up_exps.fq != nullptr && EL.down_exps.fq != nullptr &&
                             EL.down_exps.experts != nullptr;
        auto view = [&](const q4_wdesc & w, int64_t e) {
            const auto it = X.slots.find(w.experts);
            if (it == X.slots.end() || (size_t) e >= it->second->size() || (*it->second)[(size_t) e] == nullptr) {
                throw error("GPU backend: expert " + std::to_string(e) + " of layer " + std::to_string(il) +
                            " is not on device " + std::to_string(X.dev));
            }
            q4_wdesc v      = w;
            v.data          = (*it->second)[(size_t) e];
            v.experts       = nullptr;
            v.fq_slice      = (int32_t) e;
            v.expert_stride = 0;
            if (w.suh != nullptr) {  // EXL3: expert e's sign-scale vectors (this device's copies)
                v.suh = w.suh + (uint64_t) e * (uint64_t) w.n_in;
                v.svh = w.svh + (uint64_t) e * (uint64_t) w.n_out;
            }
            return v;
        };
        int32_t * g_tiles = nullptr, * g_cexp = nullptr;
        int32_t   n_tiles = 0;
        const int64_t tw = step_tw > 0 ? step_tw : fitq_tile_cols(n1, (int64_t) ex.size());
        if (grouped) {
            std::vector<int32_t> tiles, cexp((size_t) n1);
            for (size_t i = 0; i < ex.size(); ++i) {
                for (int64_t b = q0[i]; b < q0[i + 1]; b += tw) {
                    tiles.push_back((int32_t) ex[i]);
                    tiles.push_back((int32_t) b);
                    tiles.push_back((int32_t) std::min<int64_t>(tw, q0[i + 1] - b));
                }
                for (int64_t q = q0[i]; q < q0[i + 1]; ++q) {
                    cexp[(size_t) q] = (int32_t) ex[i];
                }
            }
            n_tiles = (int32_t) (tiles.size() / 3);
            g_tiles = X.grp;
            g_cexp  = X.grp + 3 * (f.T_cap * d.k0 + d.ne);
            f.ops->copy(LX, g_tiles, tiles.data(), tiles.size() * sizeof(int32_t));
            f.ops->copy(LX, g_cexp, cexp.data(), cexp.size() * sizeof(int32_t));
            mm_grouped(EL.gate_up_exps, X.x, d.E, n1, X.gu, 2 * nff, X.ident, g_tiles, n_tiles, g_cexp, (int32_t) tw,
                       &LX);
        } else {
            for (size_t i = 0; i < ex.size(); ++i) {
                const int64_t n = q0[i + 1] - q0[i];
                if (merged) {
                    mm_on(LX, view(EL.gate_up_exps, ex[i]), X.x + q0[i] * d.E, d.E, n, X.gu + q0[i] * 2 * nff,
                          2 * nff);
                } else {
                    mm_on(LX, view(EL.gate_exps, ex[i]), X.x + q0[i] * d.E, d.E, n, X.gu + q0[i] * 2 * nff, 2 * nff);
                    mm_on(LX, view(EL.up_exps, ex[i]), X.x + q0[i] * d.E, d.E, n, X.gu + q0[i] * 2 * nff + nff,
                          2 * nff);
                }
            }
        }
        elem(q4_elem_swiglu, X.gu, 2 * nff, X.gu + nff, 2 * nff, X.act, nff, n1, nff, &LX);
        if (grouped) {
            mm_grouped(EL.down_exps, X.act, nff, n1, X.y, d.E, X.ident, g_tiles, n_tiles, g_cexp, (int32_t) tw, &LX);
        } else {
            for (size_t i = 0; i < ex.size(); ++i) {
                mm_on(LX, view(EL.down_exps, ex[i]), X.act + q0[i] * nff, nff, q0[i + 1] - q0[i], X.y + q0[i] * d.E,
                      d.E);
            }
        }
        return n1;
    }

    // ---- fast on-device MoE: zero host round-trips, unique-token gate_up, local partial sums across EP devices
    void moe_fast_gpu(int il, const q4w_layer & L) {
        const int64_t ne   = d.ne;
        const int64_t k0   = d.k0;
        if (f.gpu_vram_picks != nullptr && f.moe_counts == nullptr) {
            *f.gpu_vram_picks += (uint64_t) T * (uint64_t) k0;
        }
        const int64_t nff  = hp.n_ff_exp[(size_t) il];
        const int64_t k_il = std::min<int64_t>(k0, hp.n_expert_used[(size_t) il]);
        const bool    sh   = L.down_sh.data != nullptr;
        const int64_t nsh  = sh ? L.up_sh.n_out : 0;

        // 1. Router logits and shared gate logit (fuse BF16/F32 GEMVs when T <= 8; overlap remote GPUs before sh)
        const bool sh_tp_early =
            sh && (L.gate_sh.tp != nullptr || L.up_sh.tp != nullptr || L.down_sh.tp != nullptr);
        const bool fuse_rtr_sh = T <= 8 && sh && !sh_tp_early && f.ep.empty();
        const bool moe_par     = fuse_rtr_sh && f.fast && !stage_pipe.active && f.L.queue == q4_queue_compute &&
                                 f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev) &&
                                 L.gate_inp.type == q4::T_I8G128 && L.gate_sh.type == q4::T_I8G128 &&
                                 L.up_sh.type == q4::T_I8G128 &&
                                 (L.shexp_gate_inp.type == q4::T_BF16 || L.shexp_gate_inp.type == q4::T_F32) &&
                                 L.shexp_gate_inp.tp == nullptr && L.down_sh.type == q4::T_I8G128 &&
                                 L.down_sh.tp == nullptr && nsh == 512;
        const q4_launch Laux_moe{ f.L.dev, q4_queue_copy };
        const bool sh_tp_pre = sh && (L.gate_sh.tp != nullptr || L.up_sh.tp != nullptr || L.down_sh.tp != nullptr);
        const bool fuse_pf_rtr_sh =
            T > 8 && sh && !sh_tp_pre && f.ep.empty() && !fuse_rtr_sh && L.gate_inp.tp == nullptr &&
            L.gate_inp.type == q4::T_I8G128 && L.gate_sh.type == q4::T_I8G128 && L.up_sh.type == q4::T_I8G128;
        if (moe_par) {
            // Overlap BF16 shexp_gate_inp (1 CTA, 0 scratch) on Laux behind i8g128 {gate_inp, gate_sh, up_sh}.
            aux_fork(Laux_moe);
            {
                on_queue oq(f, q4_queue_copy);
                mm(L.shexp_gate_inp, B(B_CUR), d.E, T, B(B_SG), 1);
            }
            mm_fused(B(B_CUR), d.E, T,
                     {mm_job{&L.gate_inp, B(B_RL), ne}, mm_job{&L.gate_sh, B(B_SHGU), 2 * nsh},
                      mm_job{&L.up_sh, B(B_SHGU) + nsh, 2 * nsh}});
            aux_join(Laux_moe);
            aux_fork(Laux_moe);
        } else if (fuse_rtr_sh) {
            mm_fused(B(B_CUR), d.E, T,
                     {mm_job{&L.gate_inp, B(B_RL), ne}, mm_job{&L.gate_sh, B(B_SHGU), 2 * nsh},
                      mm_job{&L.up_sh, B(B_SHGU) + nsh, 2 * nsh}, mm_job{&L.shexp_gate_inp, B(B_SG), 1}});
        } else if (fuse_pf_rtr_sh) {
            q4a_mm jobs[3] = {
                mka(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne),
                mka(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh),
                mka(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh),
            };
            mm_multi(0u, jobs, 3);
            mm(L.shexp_gate_inp, B(B_CUR), d.E, T, B(B_SG), 1);
        } else if (T <= 8 && sh) {
            mm_fused(B(B_CUR), d.E, T,
                     {mm_job{&L.gate_inp, B(B_RL), ne}, mm_job{&L.shexp_gate_inp, B(B_SG), 1}});
        } else {
            mm(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
            if (sh) {
                mm(L.shexp_gate_inp, B(B_CUR), d.E, T, B(B_SG), 1);
            }
        }

        const int32_t  tw        = T <= 8 ? 8 : (T <= 16 ? 16 : (T >= 256 ? 128 : 64));
        const int32_t  n_slots   = (int32_t) (T * k0);
        const int32_t  max_tiles = std::min<int32_t>(n_slots, (n_slots + tw - 1) / tw + (int32_t) ne);
        const int32_t  n_devs    = 1 + (int32_t) f.ep.size();
        const int32_t  est_tiles = std::max<int32_t>(1, (std::min<int32_t>(n_slots, (int32_t) ne) + n_devs - 1) / n_devs);
        const int64_t  cexp_off  = 3 * (f.T_cap * d.k0 + d.ne);
        const bool     sh_tp     = sh && (L.gate_sh.tp != nullptr || L.up_sh.tp != nullptr || L.down_sh.tp != nullptr);
        const uint64_t b_cur     = (uint64_t) T * (uint64_t) d.E * sizeof(float);
        const uint64_t b_slots   = (uint64_t) n_slots * sizeof(int32_t);
        const bool     sh_ep_w   = sh && T <= 8 && !sh_tp && f.tp_mb && f.ep.size() == 1 && f.ep[0].dev == 1 &&
                               f.L.dev == 0 && L.down_sh_lo.data != nullptr && f.ep[0].sh != nullptr &&
                               f.ep[0].views != nullptr && (size_t) il < f.ep[0].views->layers.size() &&
                               f.ep[0].views->layers[(size_t) il].down_sh.data != nullptr &&
                               f.ep[0].views->layers[(size_t) il].gate_sh.data != nullptr &&
                               f.ep[0].views->layers[(size_t) il].up_sh.data != nullptr && (nsh / 2) <= k0 * nff;
        const uint64_t b_wts_ep  = (uint64_t) (n_slots + T) * sizeof(float);
        const bool     sh_split  = sh_ep_w &&
                               q4_tp_mb_align16(b_cur) + q4_tp_mb_align16(b_slots) + b_wts_ep <= f.tp_mb_slot;
        const uint64_t b_wts     = sh_split ? b_wts_ep : b_slots;
        const bool     use_mb    = f.tp_mb && f.ep.size() == 1 && f.ep[0].dev == 1 && f.L.dev == 0 &&
                               q4_tp_mb_align16(b_cur) + q4_tp_mb_align16(b_slots) + b_wts <= f.tp_mb_slot;
        const int64_t  nsh_half  = nsh / 2;

        // 2. On-device router: softmax, group mask, top-k0, TwoSum weight norm, sigmoid(sg_logit)
        // When sh_split is active (T <= 8), write sg right after wts in f.dev_f32 so tx0 carries it at zero extra cost.
        const bool fuse_rtr_plan =
            f.ep.empty() && !stage_pipe.active && !sh_tp && T <= 8 && ne == 256 && hp.n_expert_groups <= 1 &&
            k0 == 8 && f.fast != 0u && (moe_par || !sh);
        q4a_router ra{};
        ra.logits       = B(B_RL);
        ra.ld           = (int32_t) ne;
        ra.sg_logit     = sh ? B(B_SG) : nullptr;
        ra.T            = (int32_t) T;
        ra.ne           = (int32_t) ne;
        ra.k0           = (int32_t) k0;
        ra.n_groups     = fuse_rtr_plan ? -1 : (int32_t) std::max<int64_t>(1, hp.n_expert_groups);
        ra.n_group_used = (int32_t) hp.n_group_used;
        ra.sel          = f.dev_i32;
        ra.wts          = f.dev_f32;
        ra.sg           = sh ? (sh_split ? (f.dev_f32 + n_slots) : B(B_SG)) : nullptr;
        ra.counts       = (f.moe_counts != nullptr && (size_t) il * f.moe_counts_ne + (size_t) ne <= f.moe_counts_n)
                              ? (f.moe_counts + (size_t) il * f.moe_counts_ne)
                              : nullptr;
        ra.k_il         = (int32_t) k_il;
        f.fb->moe_router(f.L, ra);

        // If shared expert weights are TP-split across GPUs (MAYA_Q4_TP_SPLIT=both), run shared expert BEFORE
        // starting the EP mailbox exchange so GPU 0 and GPU 1 mailbox channels never interleave out of order.
        if (sh_tp) {
            mm(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
            mm(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
            elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
            mm(L.down_sh, B(B_SHACT), nsh, T, B(B_SH), d.E);
        }

        // 3. Launch remote EP devices FIRST so they execute in full overlap with device 0
        q4a_tp_xfer mb_back{};
        for (q4_fwd_ep & X : f.ep) {
            const q4w_layer & EL = X.views->layers[(size_t) il];
            const q4_launch   LX{X.dev, q4_queue_compute};
            if (use_mb) {
                q4a_tp_xfer tx0{};
                tx0.src[0] = B(B_CUR);
                tx0.dst[0] = X.x;
                tx0.len[0] = b_cur;
                tx0.bf16_0 = (b_cur & 31u) == 0u ? 1u : 0u;
                tx0.src[1] = f.dev_i32;
                tx0.dst[1] = X.sel;
                tx0.len[1] = b_slots;
                tx0.src[2] = f.dev_f32;
                tx0.dst[2] = X.wts;
                tx0.len[2] = b_wts;
                f.fb->tp_mb_send(0, tx0);
                f.fb->tp_mb_recv(0, tx0);
            } else {
                f.ops->copy_peer(X.dev, X.x, f.L.dev, B(B_CUR), (size_t) b_cur);
                f.ops->copy_peer(X.dev, X.sel, f.L.dev, f.dev_i32, (size_t) b_slots);
                f.ops->copy_peer(X.dev, X.wts, f.L.dev, f.dev_f32, (size_t) b_slots);
            }

            if (sh_split) {
                on_device od(*this, X.dev);
                mm_fused(X.x, d.E, T,
                         {mm_job{&EL.gate_sh, X.gu, 2 * nsh_half}, mm_job{&EL.up_sh, X.gu + nsh_half, 2 * nsh_half}});
                elem(q4_elem_swiglu, X.gu, 2 * nsh_half, X.gu + nsh_half, 2 * nsh_half, X.act, nsh_half, T, nsh_half);
                mm(EL.down_sh, X.act, nsh_half, T, X.sh, d.E);
            }

            int32_t * g_tiles = X.grp;
            int32_t * g_cexp  = X.grp + cexp_off;
            q4a_moe_plan pl{};
            pl.sel      = X.sel;
            pl.dev_mask = X.dev_mask[(size_t) il];
            pl.tok_in   = X.tok_in;
            pl.cexp     = g_cexp;
            pl.slot_pos = X.slot_pos;
            pl.tiles    = g_tiles;
            pl.meta     = X.meta;
            pl.T        = (int32_t) T;
            pl.k0       = (int32_t) k0;
            pl.k_il     = (int32_t) k_il;
            pl.ne       = (int32_t) ne;
            pl.tw       = tw;
            f.fb->moe_plan(LX, pl);

            q4a_fitq_moe_dyn gu{};
            gu.mm.w          = EL.gate_up_exps;
            gu.mm.x          = X.x;
            gu.mm.ldx        = (int32_t) d.E;
            gu.mm.y          = X.gu;
            gu.mm.ldy        = (int32_t) (2 * nff);
            gu.mm.T          = n_slots;
            gu.mm.tiles      = g_tiles;
            gu.mm.n_tiles    = max_tiles;
            gu.mm.col_expert = g_cexp;
            gu.mm.tile_max   = tw;
            gu.tok_in        = X.tok_in;
            gu.d_meta        = X.meta;
            gu.x_rows        = (int32_t) T;
            gu.max_tiles     = max_tiles;
            gu.est_tiles     = est_tiles;
            f.fb->fitq_moe_dyn(LX, gu);

            f.fb->swiglu_dyn(LX, X.gu, X.act, X.meta, (int32_t) nff, n_slots);

            q4a_fitq_moe_dyn dn{};
            dn.mm.w          = EL.down_exps;
            dn.mm.x          = X.act;
            dn.mm.ldx        = (int32_t) nff;
            dn.mm.y          = X.y;
            dn.mm.ldy        = (int32_t) d.E;
            dn.mm.T          = n_slots;
            dn.mm.tiles      = g_tiles;
            dn.mm.n_tiles    = max_tiles;
            dn.mm.col_expert = g_cexp;
            dn.mm.tile_max   = tw;
            dn.tok_in        = nullptr;
            dn.d_meta        = X.meta;
            dn.x_rows        = n_slots;
            dn.max_tiles     = max_tiles;
            dn.est_tiles     = est_tiles;
            f.fb->fitq_moe_dyn(LX, dn);

            q4a_moe_accum ac{};
            ac.down     = X.y;
            ac.slot_pos = X.slot_pos;
            ac.wts      = X.wts;
            ac.sh       = sh_split ? X.sh : nullptr;
            ac.sg       = sh_split ? (X.wts + n_slots) : nullptr;
            ac.y        = X.y_loc;
            ac.T        = (int32_t) T;
            ac.E        = (int32_t) d.E;
            ac.k0       = (int32_t) k0;
            ac.k_il     = (int32_t) k_il;
            f.fb->moe_accum_local(LX, ac);

            if (use_mb) {
                mb_back.src[0] = X.y_loc;
                mb_back.dst[0] = B(B_BLK);
                mb_back.len[0] = b_cur;
                mb_back.mode   = q4_tp_recv_add_f32;
                mb_back.bf16_0 = (b_cur & 31u) == 0u ? 1u : 0u;
                f.fb->tp_mb_send(1, mb_back);
            }
        }

        // 4. Device 0: shared expert (half on T<=8 when sh_split, full on prompt T>8 hidden behind GPU 1 recv) + routed
        if (sh && !sh_tp && !moe_par) {
            if (fuse_rtr_sh) {
                down_sh_swiglu(L, nsh);
            } else if (sh_split) {
                q4_wdesc g0 = L.gate_sh;
                q4_wdesc u0 = L.up_sh;
                g0.n_out    = (int32_t) nsh_half;
                u0.n_out    = (int32_t) nsh_half;
                mm_fused(B(B_CUR), d.E, T,
                         {mm_job{&g0, B(B_SHGU), 2 * nsh_half}, mm_job{&u0, B(B_SHGU) + nsh_half, 2 * nsh_half}});
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh_half, B(B_SHGU) + nsh_half, 2 * nsh_half, B(B_SHACT), nsh_half,
                     T, nsh_half);
                mm(L.down_sh_lo, B(B_SHACT), nsh_half, T, B(B_SH), d.E);
            } else {
                if (!fuse_pf_rtr_sh) {
                    mm(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
                    mm(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
                }
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
                mm(L.down_sh, B(B_SHACT), nsh, T, B(B_SH), d.E);
            }
        }

        const bool fuse_swiglu =
            nff == 512 && L.down_exps.fq != nullptr && L.down_exps.fq->n_slices > 0 &&
            L.down_exps.fq->slices[0].K == 512 && L.down_exps.fq->slices[0].rot_in == 512 &&
            L.down_exps.fq->in_perm == nullptr && f.fb->fitq_rot_a8_supported(f.L.dev);
        const bool moe_bf16  = (T >= 32 && fuse_swiglu && f.ep.empty() && f.fast != 0u);
        const bool use_stage = stage_pipe.active && (size_t) il < stage_pipe.lay_ok.size() &&
                               stage_pipe.lay_ok[(size_t) il] != 0u;

        int32_t * g_tiles0 = f.dev_grp;
        int32_t * g_cexp0  = f.dev_grp + cexp_off;
        auto run_moe_pass = [&](const uint8_t * mask, const uint8_t * const * gu_exps, const uint8_t * const * dn_exps,
                                bool first_pass) {
            q4a_moe_plan pl0{};
            pl0.sel      = f.dev_i32;
            pl0.dev_mask = mask;
            pl0.tok_in   = f.moe_tok_in;
            pl0.cexp     = g_cexp0;
            pl0.slot_pos = f.moe_slot_pos;
            pl0.tiles    = g_tiles0;
            pl0.meta     = f.moe_meta;
            pl0.T        = (int32_t) T;
            pl0.k0       = (int32_t) k0;
            pl0.k_il     = (int32_t) k_il;
            pl0.ne       = (int32_t) ne;
            pl0.tw       = tw;
            f.fb->moe_plan(f.L, pl0);
            if (moe_par && first_pass) {
                on_queue oq(f, q4_queue_copy);
                down_sh_swiglu(L, nsh);
            }

            q4a_fitq_moe_dyn gu0{};
            gu0.mm.w          = L.gate_up_exps;
            if (gu_exps != nullptr) gu0.mm.w.experts = gu_exps;
            gu0.mm.x          = B(B_CUR);
            gu0.mm.ldx        = (int32_t) d.E;
            gu0.mm.y          = B(B_GU);
            gu0.mm.ldy        = (int32_t) (2 * nff);
            gu0.mm.T          = n_slots;
            gu0.mm.tiles      = g_tiles0;
            gu0.mm.n_tiles    = max_tiles;
            gu0.mm.col_expert = g_cexp0;
            gu0.mm.tile_max   = tw;
            gu0.tok_in        = f.moe_tok_in;
            gu0.d_meta        = f.moe_meta;
            gu0.x_rows        = (int32_t) T;
            gu0.max_tiles     = max_tiles;
            gu0.est_tiles     = est_tiles;
            gu0.bf16_out      = moe_bf16;
            f.fb->fitq_moe_dyn(f.L, gu0);

            if (!fuse_swiglu) {
                f.fb->swiglu_dyn(f.L, B(B_GU), B(B_ACT), f.moe_meta, (int32_t) nff, n_slots);
            }

            q4a_fitq_moe_dyn dn0{};
            dn0.mm.w          = L.down_exps;
            if (dn_exps != nullptr) dn0.mm.w.experts = dn_exps;
            dn0.mm.x          = fuse_swiglu ? B(B_GU) : B(B_ACT);
            dn0.mm.ldx        = (int32_t) (fuse_swiglu ? (2 * nff) : nff);
            dn0.mm.swiglu_in  = fuse_swiglu;
            dn0.mm.y          = B(B_DOWN);
            dn0.mm.ldy        = (int32_t) d.E;
            dn0.mm.T          = n_slots;
            dn0.mm.tiles      = g_tiles0;
            dn0.mm.n_tiles    = max_tiles;
            dn0.mm.col_expert = g_cexp0;
            dn0.mm.tile_max   = tw;
            dn0.tok_in        = nullptr;
            dn0.d_meta        = f.moe_meta;
            dn0.x_rows        = n_slots;
            dn0.max_tiles     = max_tiles;
            dn0.est_tiles     = est_tiles;
            dn0.bf16_in       = moe_bf16;
            dn0.bf16_out      = moe_bf16;
            f.fb->fitq_moe_dyn(f.L, dn0);

            if (moe_par && first_pass) {
                aux_join(Laux_moe);
            }
            q4a_moe_accum ac0{};
            ac0.down      = B(B_DOWN);
            ac0.slot_pos  = f.moe_slot_pos;
            ac0.wts       = f.dev_f32;
            ac0.sh        = (first_pass && sh) ? B(B_SH) : nullptr;
            ac0.sg        = (first_pass && sh) ? (sh_split ? (f.dev_f32 + n_slots) : B(B_SG)) : nullptr;
            ac0.y         = B(B_BLK);
            ac0.T         = (int32_t) T;
            ac0.E         = (int32_t) d.E;
            ac0.k0        = (int32_t) k0;
            ac0.k_il      = (int32_t) k_il;
            ac0.add_to_y  = first_pass ? 0u : 1u;
            ac0.down_bf16 = moe_bf16 ? 1u : 0u;
            f.fb->moe_accum_local(f.L, ac0);
        };

        if (use_stage) {
            run_moe_pass(f.vram_mask_d + (size_t) il * (size_t) ne, nullptr, nullptr, true);
            const int bn = stage_pipe.lay_bn[(size_t) il];
            for (int b = 0; b < bn; ++b) {
                const int sl = stage_pipe.cur_slot;
                if (stage_pipe.ev_ready[sl] >= 0) {
                    f.ops->event_wait(f.L, stage_pipe.ev_ready[sl]);
                    f.ops->event_free(stage_pipe.ev_ready[sl]);
                    stage_pipe.ev_ready[sl] = -1;
                }
                run_moe_pass(f.stage_mask_d[sl], f.stage_d_gu2[sl], f.stage_d_dn2[sl], false);
                stage_pipe.ev_done[sl] = f.ops->event_record(f.L);
                stage_pipe.cur_slot ^= 1;
                if (stage_pipe.next_enq < (int) stage_pipe.batches.size()) {
                    stage_pipe.enqueue(stage_pipe.next_enq++, sl);
                }
            }
        } else {
            run_moe_pass(f.moe_mask[(size_t) il], nullptr, nullptr, true);
        }

        // 5. Gather remote [T][E] partial sums and accumulate into B(B_BLK)
        if (use_mb) {
            f.fb->tp_mb_recv(1, mb_back);
        } else {
            for (q4_fwd_ep & X : f.ep) {
                f.ops->copy_peer(f.L.dev, X.y0, X.dev, X.y_loc, (size_t) T * (size_t) d.E * sizeof(float));
                f.fb->vec_add(f.L, B(B_BLK), X.y0, (uint64_t) T * (uint64_t) d.E);
            }
        }
    }

    // ---- MoE (q4_ref.cpp ffn_layer): the router's logits are read back, the routing runs on the host
    // When pre_ev_rl >= 0 (or -2 for zero-copy host signal), a per-layer static CUDA graph already ran router +
    // shared-up + B_RL/B_CUR D2H (+ sh_* / pre_xq).
    void moe(int il, const q4w_layer & L, int pre_ev_rl = -1, bool pre_xq_ready = false) {
        const bool    from_pre_graph = (pre_ev_rl >= 0 || pre_ev_rl == -2);
        const int64_t ne = d.ne, k0 = d.k0, nff = hp.n_ff_exp[(size_t) il];
        const int64_t k_il = std::min<int64_t>(k0, hp.n_expert_used[(size_t) il]);
        const bool    sh  = L.down_sh.data != nullptr;
        const int64_t nsh = sh ? L.up_sh.n_out : 0;
        if (sh && (L.shexp_gate_inp.data == nullptr || L.gate_sh.data == nullptr)) {
            throw error("GPU backend: a shared expert without its gate or gate projection is not built");
        }
        const bool lane_fast     = f.fast && !(st.flags & q4_step_repeatable);
        const bool fitq_repacked = (L.gate_up_exps.fq != nullptr && L.gate_up_exps.fq->repacked) &&
                                   (L.down_exps.fq != nullptr && L.down_exps.fq->repacked);
        const bool cpu_t_ok =
            (T >= f.cpu_lane_min_t && T <= f.cpu_lane_max_t) ||
            (f.cpu_lane_prefill && fitq_repacked && lane_fast && f.lane_h_y != nullptr && T <= f.T_cap);
        const bool cpu_take_layer =
            f.cpu_lane && f.tiers != nullptr && (f.tiers->n_ram() + f.tiers->n_file() > 0) &&
            cpu_t_ok && il < (int) hp.n_layer && f.lane_d_out != nullptr && f.lane_d_idx != nullptr;
        if (!from_pre_graph && !cpu_take_layer && !f.m->file().is_fitq() && !f.m->file().is_exl3()) {
            if (f.ep.empty()) {
                moe_gguf(il, L);
            } else {
                moe_gguf_ep(il, L);
            }
            return;
        }
        if (!from_pre_graph && !cpu_take_layer && f.fast && f.moe_gpu && (size_t) il < f.moe_mask.size() &&
            f.moe_mask[(size_t) il] != nullptr &&
            L.gate_up_exps.fq != nullptr && L.gate_up_exps.fq->repacked && L.gate_up_exps.experts != nullptr &&
            L.down_exps.fq != nullptr && L.down_exps.fq->repacked && L.down_exps.experts != nullptr &&
            L.gate_up_exps.fq->n_signs <= 1 && f.dev_grp != nullptr && ne <= 512 && k0 <= 32 &&
            hp.n_expert_groups <= 64 && (nff % 4 == 0) && (d.E % 4 == 0)) {
            bool ep_ok = true;
            for (const q4_fwd_ep & X : f.ep) {
                const q4w_layer & EL = X.views->layers[(size_t) il];
                if ((size_t) il >= X.dev_mask.size() || X.dev_mask[(size_t) il] == nullptr ||
                    EL.gate_up_exps.fq == nullptr || !EL.gate_up_exps.fq->repacked ||
                    EL.gate_up_exps.experts == nullptr || EL.down_exps.fq == nullptr ||
                    !EL.down_exps.fq->repacked || EL.down_exps.experts == nullptr ||
                    EL.gate_up_exps.fq->n_signs > 1) {
                    ep_ok = false;
                    break;
                }
            }
            if (ep_ok) {
                moe_fast_gpu(il, L);
                return;
            }
        }
        const size_t n_rl    = (size_t) (T * ne);
        const bool   try_cpu = f.cpu_lane && f.tiers != nullptr &&
                             (f.tiers->n_ram() + f.tiers->n_file() > 0) &&
                             cpu_t_ok && f.lane_d_out != nullptr && f.lane_d_idx != nullptr &&
                             q4_lane_layer_supported(*f.m, il, lane_fast || f.cpu_lane_force);
        const bool   sh_pin  = f.pin != nullptr && n_rl * sizeof(float) <= f.pin_probs;
        const q4_launch Lc{f.L.dev, q4_queue_copy};
        int          ev_cur  = -1;
        int          ev_rl   = pre_ev_rl;
        struct moe_host_scratch {
            std::vector<float>       probs, selp, wts, wts_gpu, h_cur_tmp;
            std::vector<int32_t>     sel, o, cols, first, at, cpu_idx, tiles, cexp;
            std::vector<char>        elsewhere;
            std::vector<int64_t>     ep_n;
            std::vector<q4_lane_job> cpu_jobs;
        };
        static thread_local moe_host_scratch ms;
        if (!from_pre_graph) {
            // During prefill (T > 8), start B_CUR D2H on the copy queue BEFORE router + shared expert so it overlaps
            // completely with router + B_RL D2H + shared expert compute on f.L.
            if (T > 8 && sh_pin && try_cpu && f.lane_h_cur != nullptr) {
                const int ev_src = f.ops->event_record(f.L);
                f.ops->event_wait(Lc, ev_src);
                f.ops->event_free(ev_src);
                f.ops->copy(Lc, f.lane_h_cur, B(B_CUR), (size_t) (T * d.E) * sizeof(float));
                ev_cur = f.ops->event_record(Lc);
            }
            // a small step: the router and the shared expert's three products of the layer's input in one launch (they
            // fuse); a prompt's step: the router alone, the shared expert's products after it while the host routes
            const bool fuse_sh     = T <= 8;
            const bool fuse_sg_sig = fuse_sh && sh && f.fast && L.shexp_gate_inp.type == q4::T_I8G128;
            if (fuse_sh) {
                mm_fused(B(B_CUR), d.E, T,
                         {mm_job{&L.gate_inp, B(B_RL), ne}, mm_job{sh ? &L.gate_sh : &k_none_, B(B_SHGU), 2 * nsh},
                          mm_job{sh ? &L.up_sh : &k_none_, B(B_SHGU) + nsh, 2 * nsh},
                          mm_job{sh ? &L.shexp_gate_inp : &k_none_, B(B_SG), 1,
                                 fuse_sg_sig ? q4_epi_sigmoid : q4_epi_none}});
            } else {
                mm(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
            }
            // the router's rows come back while the device runs the shared expert (it reads the layer's input only): the
            // host waits for the rows alone and routes while the device works. When the hybrid CPU compute lane is
            // enabled for T <= 8, B_CUR is copied back in the same round-trip (zero extra synchronization).
            if (sh_pin) {
                f.ops->copy(f.L, f.pin, B(B_RL), n_rl * sizeof(float));
                if (try_cpu && f.lane_h_cur != nullptr && ev_cur < 0) {
                    f.ops->copy(f.L, f.lane_h_cur, B(B_CUR), (size_t) (T * d.E) * sizeof(float));
                }
                ev_rl = f.ops->event_record(f.L);
            }
            if (sh) {
                if (!fuse_sh) {
                    mm(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
                    mm(L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
                    mm(L.shexp_gate_inp, B(B_CUR), d.E, T, B(B_SG), 1);
                }
                down_sh_swiglu(L, nsh);
                if (!fuse_sg_sig) {
                    elem(q4_elem_sigmoid, B(B_SG), 1, nullptr, 0, B(B_SG), 1, T, 1);
                }
            }
        }
        const float * h_cur_ptr = nullptr;
        const bool    fast_topk = lane_fast && hp.n_expert_groups <= 1 && k0 <= 32;
        const float * rl_in     = nullptr;
        if (sh_pin) {
            if (pre_ev_rl == -2) {
                uint32_t spins = 0;
                while (__atomic_load_n(f.pre_flag_h, __ATOMIC_ACQUIRE) == 0u) {
                    if (++spins < 200000u) {
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#endif
                    } else {
                        std::this_thread::yield();
                    }
                }
            } else {
                q4_dev_wait(*f.ops, ev_rl);
                f.ops->event_free(ev_rl);
            }
            if (fast_topk) {
                rl_in = reinterpret_cast<const float *>(f.pin);
            } else {
                ms.probs.resize(n_rl);
                std::memcpy(ms.probs.data(), f.pin, n_rl * sizeof(float));
            }
            if (try_cpu) {
                if (f.lane_h_cur != nullptr) {
                    h_cur_ptr = f.lane_h_cur;
                } else {
                    ms.h_cur_tmp.resize((size_t) (T * d.E));
                    f.ops->copy(f.L, ms.h_cur_tmp.data(), B(B_CUR), ms.h_cur_tmp.size() * sizeof(float));
                    h_cur_ptr = ms.h_cur_tmp.data();
                }
            }
        } else {
            ms.probs.resize(n_rl);
            f.ops->copy(f.L, ms.probs.data(), B(B_RL), n_rl * sizeof(float));
            rl_in = ms.probs.data();
            if (try_cpu) {
                ms.h_cur_tmp.resize((size_t) (T * d.E));
                f.ops->copy(f.L, ms.h_cur_tmp.data(), B(B_CUR), ms.h_cur_tmp.size() * sizeof(float));
                h_cur_ptr = ms.h_cur_tmp.data();
            }
        }
        pin_at = 0;  // (every copy out of the pinned area queued before has run: the router's rows are back)
        auto & sel = ms.sel;
        auto & wts = ms.wts;
        sel.resize((size_t) (T * k0));
        wts.resize((size_t) (T * k0));
        if (fast_topk) {
            // Monotonicity of exp: top-k of softmax(x) == top-k of raw logits x, and the 1/Z softmax normalizer
            // cancels when normalizing top-k weights (only k0 exp() calls instead of ne, and O(ne) selection).
            float   top_v[32];
            int32_t top_i[32];
            for (int64_t t = 0; t < T; ++t) {
                const float * x = rl_in + t * ne;
                for (int64_t j = 0; j < k0; ++j) {
                    top_v[j] = -INFINITY;
                    top_i[j] = 0;
                }
                for (int64_t i = 0; i < ne; ++i) {
                    const float v = x[i];
                    if (v > top_v[k0 - 1]) {
                        int64_t pos = k0 - 1;
                        while (pos > 0 && v > top_v[pos - 1]) {
                            top_v[pos] = top_v[pos - 1];
                            top_i[pos] = top_i[pos - 1];
                            --pos;
                        }
                        top_v[pos] = v;
                        top_i[pos] = (int32_t) i;
                    }
                }
                const float mx = top_v[0];
                double      sum = 0.0;
                for (int64_t j = 0; j < k0; ++j) {
                    const float e              = std::exp(top_v[j] - mx);
                    sel[(size_t) (t * k0 + j)] = top_i[j];
                    wts[(size_t) (t * k0 + j)] = e;
                    sum += (double) e;
                }
                const float inv = 1.0f / std::max((float) sum, 6.103515625e-5f);
                for (int64_t j = 0; j < k0; ++j) {
                    wts[(size_t) (t * k0 + j)] *= inv;
                }
            }
        } else {
            auto & probs = ms.probs;
            for (int64_t t = 0; t < T; ++t) {  // softmax (the reference's softmax_inplace at scale 1)
                float * x  = probs.data() + t * ne;
                float   mx = -INFINITY;
                for (int64_t i = 0; i < ne; ++i) {
                    x[i] *= 1.0f;
                    mx = std::max(mx, x[i]);
                }
                double sum = 0.0;
                for (int64_t i = 0; i < ne; ++i) {
                    const float e = std::exp(x[i] - mx);
                    x[i]          = e;
                    sum += (double) e;
                }
                const float inv = (float) (1.0 / sum);
                for (int64_t i = 0; i < ne; ++i) {
                    x[i] *= inv;
                }
            }
            ms.selp = probs;
            auto & selp = ms.selp;
            if (hp.n_expert_groups > 1) {
                const int64_t ng = hp.n_expert_groups, per = ne / ng, nused = hp.n_group_used;
                std::vector<int32_t> ord((size_t) std::max(per, ng));
                std::vector<float>   gsc((size_t) ng);
                for (int64_t t = 0; t < T; ++t) {
                    const float * pr = selp.data() + t * ne;
                    for (int64_t gi = 0; gi < ng; ++gi) {
                        const float * gp = pr + gi * per;
                        std::iota(ord.begin(), ord.begin() + per, 0);
                        std::sort(ord.begin(), ord.begin() + per, [gp](int32_t a, int32_t b) { return gp[a] > gp[b]; });
                        double sum = 0.0;
                        sum += (double) gp[ord[0]];
                        sum += (double) gp[ord[1]];
                        gsc[(size_t) gi] = (float) sum;
                    }
                    std::iota(ord.begin(), ord.begin() + ng, 0);
                    std::sort(ord.begin(), ord.begin() + ng, [&](int32_t a, int32_t b) { return gsc[a] > gsc[b]; });
                    std::vector<uint8_t> keep_g((size_t) ng, 0);
                    for (int64_t j = 0; j < nused; ++j) {
                        keep_g[(size_t) ord[(size_t) j]] = 1;
                    }
                    float * row = selp.data() + t * ne;
                    for (int64_t gi = 0; gi < ng; ++gi) {
                        if (!keep_g[(size_t) gi]) {
                            std::fill(row + gi * per, row + (gi + 1) * per, -INFINITY);
                        }
                    }
                }
            }
            auto & o = ms.o;
            o.resize((size_t) ne);
            for (int64_t t = 0; t < T; ++t) {
                const float * pr = selp.data() + t * ne;
                std::iota(o.begin(), o.end(), 0);
                std::sort(o.begin(), o.end(), [pr](int32_t a, int32_t b) { return pr[a] > pr[b]; });
                double sum = 0.0;
                for (int64_t j = 0; j < k0; ++j) {
                    sel[(size_t) (t * k0 + j)] = o[(size_t) j];
                    wts[(size_t) (t * k0 + j)] = probs[(size_t) (t * ne + o[(size_t) j])];
                    sum += (double) wts[(size_t) (t * k0 + j)];
                }
                const float wclamp = std::max((float) sum, 6.103515625e-5f);
                for (int64_t j = 0; j < k0; ++j) {
                    wts[(size_t) (t * k0 + j)] = wts[(size_t) (t * k0 + j)] / wclamp;
                }
            }
        }
        if (f.tiers != nullptr) {  // routing counts; the drive tier's experts into the ring
            f.tiers->prepare(f.L, il, sel.data(), (int64_t) sel.size());
        }
        // slots t*k0 + j grouped by expert (compact active-expert fast path for decode T <= 8 avoids O(ne) passes)
        const int64_t n_slots   = T * k0;
        const bool    compact_e = (T <= 8 && f.ep.empty() && n_slots <= 64 && ne <= 1024 && f.tiers != nullptr);
        auto &        cols      = ms.cols;
        auto &        first     = ms.first;
        cols.resize((size_t) n_slots);
        int32_t act_e[64];
        int32_t act_b[64];
        int32_t act_n[64];
        int8_t  act_ew[64];
        int32_t n_act = 0;
        if (compact_e) {
            static thread_local int32_t cnt_e[1024] = {};
            for (int64_t s = 0; s < n_slots; ++s) {
                const int32_t e = sel[(size_t) s];
                if (cnt_e[e]++ == 0) {
                    act_e[n_act++] = e;
                }
            }
            std::sort(act_e, act_e + n_act);
            int32_t act_at[64];
            int32_t off = 0;
            for (int32_t i = 0; i < n_act; ++i) {
                const int32_t e = act_e[i];
                act_b[i]        = off;
                act_n[i]        = cnt_e[e];
                act_at[i]       = off;
                act_ew[i]       = 0;
                off += act_n[i];
                cnt_e[e] = i;
            }
            for (int64_t s = 0; s < n_slots; ++s) {
                cols[(size_t) act_at[cnt_e[sel[(size_t) s]]]++] = (int32_t) s;
            }
            for (int32_t i = 0; i < n_act; ++i) {
                cnt_e[act_e[i]] = 0;
            }
        } else {
            first.assign((size_t) ne + 1, 0);
            for (int64_t s = 0; s < n_slots; ++s) {
                ++first[(size_t) sel[(size_t) s] + 1];
            }
            for (int64_t e = 0; e < ne; ++e) {
                first[(size_t) e + 1] += first[(size_t) e];
            }
            auto & at = ms.at;
            at.assign(first.begin(), first.end() - 1);
            for (int64_t s = 0; s < n_slots; ++s) {
                cols[(size_t) at[(size_t) sel[(size_t) s]]++] = (int32_t) s;
            }
        }
        const bool can_pack_h2d = T <= 8 && f.ep.empty() && f.moe_pack_d != nullptr && f.moe_pack_h != nullptr &&
                                  f.moe_pack_bytes >= 4096u;
        if (!can_pack_h2d) {
            put_dev(f.dev_i32, cols.data(), cols.size() * sizeof(int32_t));
        }
        // the routed columns' rows, gathered once the step's host copies are queued (a decode graph's segment then
        // runs from here to the next layer's routing without a cut: ops seg_begin)
        bool       gathered = false;
        const auto gather   = [&]() {
            if (gathered) {
                return;
            }
            gathered = true;
            q4a_fb g = fb0(q4fb_moe_gather);
            g.n      = (int32_t) d.E;
            g.k0     = (int32_t) k0;
            g.a      = B(B_CUR);
            g.y      = B(B_XS);
            f.fb->fb(f.L, g);
        };
        const bool merged = L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr;
        if (compact_e) {
            step_tw    = fitq_tile_cols(n_slots, n_act);
            step_tiles = 0;
            for (int32_t i = 0; i < n_act; ++i) {
                step_tiles += (int32_t) ((act_n[i] + step_tw - 1) / step_tw);
            }
        } else {  // the step's tile width and tiles (step_tw), from every device's columns and experts
            int64_t x_tot = 0;
            for (int64_t e = 0; e < ne; ++e) {
                x_tot += first[(size_t) e + 1] > first[(size_t) e] ? 1 : 0;
            }
            step_tw    = fitq_tile_cols(n_slots, x_tot);
            step_tiles = 0;
            for (int64_t e = 0; e < ne; ++e) {
                step_tiles += (int32_t) ((first[(size_t) e + 1] - first[(size_t) e] + step_tw - 1) / step_tw);
            }
        }
        // expert parallel: the experts a further device holds run there first (it works while this device computes
        // the others); their results come back after this device's products
        auto & elsewhere = ms.elsewhere;
        auto & ep_n      = ms.ep_n;
        if (!compact_e) {
            elsewhere.assign((size_t) ne, 0);
            ep_n.assign(f.ep.size(), 0);
            for (size_t k = 0; k < f.ep.size(); ++k) {
                ep_n[k] = ep_launch(f.ep[k], il, first, cols, elsewhere, nff);
            }
        } else {
            ep_n.clear();
        }
        // hybrid CPU compute lane + prefill VRAM DMA-staging for hot RAM experts:
        // During prefill (T > 8), high-token RAM experts are DMA-copied once into f.stage_buf on q4_queue_copy at peak
        // PCIe DMA bandwidth (~6.8 GB/s, overlapped with GPU VRAM experts), then run at 448 GB/s HBM Tensor Core speed,
        // while lower-token RAM experts run concurrently on the 40-core AVX-512 CPU pool.
        auto & cpu_jobs = ms.cpu_jobs;
        auto & cpu_idx  = ms.cpu_idx;
        cpu_jobs.clear();
        cpu_idx.clear();
        struct staged_exp {
            int64_t         e;
            int64_t         n;
            const uint8_t * h_gu;
            const uint8_t * h_dn;
            size_t          gu_raw, dn_raw;
            size_t          off_gu, off_dn;
        };
        std::vector<staged_exp> staged;
        const bool can_stage =
            T > 8 && fitq_repacked && lane_fast && merged && f.stage_buf != nullptr && f.stage_bytes > 0 &&
            f.stage_d_gu != nullptr && f.stage_d_dn != nullptr && f.stage_h_gu != nullptr && f.stage_h_dn != nullptr &&
            L.gate_up_exps.fq != nullptr && L.down_exps.fq != nullptr && L.gate_up_exps.experts != nullptr &&
            L.down_exps.experts != nullptr && f.dev_grp != nullptr && f.tiers != nullptr;
        if (try_cpu && h_cur_ptr != nullptr) {
            if (can_stage) {
                struct ram_cand {
                    int64_t e, b, n;
                    size_t  gu_raw, dn_raw, gu_al, dn_al;
                    double  c_est;
                    bool    stage;
                };
                std::vector<ram_cand> cands;
                cands.reserve((size_t) ne);
                int64_t vram_n_exp = 0;
                double  cpu_tot    = 0.0;
                auto    align256   = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
                for (int64_t e = 0; e < ne; ++e) {
                    const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                    if (n == 0 || elsewhere[(size_t) e]) {
                        continue;
                    }
                    const q4w_tier tr = f.tiers->expert_tier(il, e);
                    if (tr == q4w_tier::vram) {
                        ++vram_n_exp;
                        continue;
                    }
                    if (tr != q4w_tier::ram && tr != q4w_tier::file) {
                        continue;
                    }
                    size_t gu_raw = 0, dn_raw = 0;
                    if (tr == q4w_tier::ram && e < L.gate_up_exps.fq->n_slices && e < L.down_exps.fq->n_slices) {
                        gu_raw = (size_t) L.gate_up_exps.fq->slices[e].span_bytes;
                        dn_raw = (size_t) L.down_exps.fq->slices[e].span_bytes;
                    }
                    const double c_est = 0.025 + 0.0048 * (double) n;
                    cands.push_back({e, b, n, gu_raw, dn_raw, align256(gu_raw), align256(dn_raw), c_est, false});
                    cpu_tot += c_est;
                }
                std::sort(cands.begin(), cands.end(), [](const ram_cand & a, const ram_cand & b) {
                    return a.n > b.n || (a.n == b.n && a.e < b.e);
                });
                const double vram_ms      = 0.004 * (double) vram_n_exp;
                double       dma_ms       = 0.0;
                int64_t      staged_slots = 0;
                size_t       used_b       = 0;
                for (ram_cand & c : cands) {
                    if (c.gu_raw == 0 || c.dn_raw == 0 || c.n < 20) {
                        continue;
                    }
                    if (used_b + c.gu_al + c.dn_al > f.stage_bytes) {
                        continue;
                    }
                    const double next_dma = dma_ms + (double) (c.gu_raw + c.dn_raw) / 6.5e6;
                    const double next_gpu = std::max(vram_ms, next_dma) + 0.12 + 0.0003 * (double) (staged_slots + c.n);
                    if (next_gpu < cpu_tot) {
                        c.stage = true;
                        dma_ms  = next_dma;
                        staged_slots += c.n;
                        used_b += c.gu_al + c.dn_al;
                        cpu_tot -= c.c_est;
                    }
                }
                size_t off_gu = 0;
                for (const ram_cand & c : cands) {
                    if (c.stage) {
                        staged.push_back({c.e, c.n, f.tiers->expert(L.gate_up_exps.experts, c.e),
                                          f.tiers->expert(L.down_exps.experts, c.e), c.gu_raw, c.dn_raw, off_gu, 0});
                        off_gu += c.gu_al;
                        elsewhere[(size_t) c.e] = 3;
                    }
                }
                size_t off_dn = off_gu;
                for (staged_exp & se : staged) {
                    se.off_dn = off_dn;
                    off_dn += align256(se.dn_raw);
                }
                for (const ram_cand & c : cands) {
                    if (c.stage) {
                        continue;
                    }
                    q4_lane_job jb{};
                    jb.expert  = (int32_t) c.e;
                    jb.slots   = cols.data() + c.b;
                    jb.n_slots = (int32_t) c.n;
                    jb.out_pos = (int32_t) cpu_idx.size();
                    jb.gate_up = f.tiers->expert(L.gate_up_exps.experts, c.e);
                    jb.down    = f.tiers->expert(L.down_exps.experts, c.e);
                    cpu_jobs.push_back(jb);
                    cpu_idx.insert(cpu_idx.end(), cols.begin() + c.b, cols.begin() + c.b + c.n);
                    elsewhere[(size_t) c.e] = 2;
                }
            } else if (compact_e) {
                for (int32_t i = 0; i < n_act; ++i) {
                    const int64_t e = act_e[i], b = act_b[i], n = act_n[i];
                    const q4w_tier tr = f.tiers->expert_tier(il, e);
                    if (tr != q4w_tier::ram && tr != q4w_tier::file) {
                        continue;
                    }
                    q4_lane_job jb{};
                    jb.expert  = (int32_t) e;
                    jb.slots   = cols.data() + b;
                    jb.n_slots = (int32_t) n;
                    jb.out_pos = (int32_t) cpu_idx.size();
                    if (merged) {
                        jb.gate_up = f.tiers->expert(L.gate_up_exps.experts, e);
                    } else {
                        jb.gate = f.tiers->expert(L.gate_exps.experts, e);
                        jb.up   = f.tiers->expert(L.up_exps.experts, e);
                    }
                    jb.down = f.tiers->expert(L.down_exps.experts, e);
                    cpu_jobs.push_back(jb);
                    cpu_idx.insert(cpu_idx.end(), cols.begin() + b, cols.begin() + b + n);
                    act_ew[i] = 2;
                }
            } else {
                for (int64_t e = 0; e < ne; ++e) {
                    const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                    if (n == 0 || elsewhere[(size_t) e]) {
                        continue;
                    }
                    const q4w_tier tr = f.tiers->expert_tier(il, e);
                    if (tr != q4w_tier::ram && tr != q4w_tier::file) {
                        continue;
                    }
                    q4_lane_job jb{};
                    jb.expert  = (int32_t) e;
                    jb.slots   = cols.data() + b;
                    jb.n_slots = (int32_t) n;
                    jb.out_pos = (int32_t) cpu_idx.size();
                    if (merged) {
                        jb.gate_up = f.tiers->expert(L.gate_up_exps.experts, e);
                    } else {
                        jb.gate = f.tiers->expert(L.gate_exps.experts, e);
                        jb.up   = f.tiers->expert(L.up_exps.experts, e);
                    }
                    jb.down = f.tiers->expert(L.down_exps.experts, e);
                    cpu_jobs.push_back(jb);
                    cpu_idx.insert(cpu_idx.end(), cols.begin() + b, cols.begin() + b + n);
                    elsewhere[(size_t) e] = 2;
                }
            }
        }
        // Kick off async DMA H2D of staged hot RAM experts on q4_queue_copy right away so transfers overlap with
        // put_dev + gather + VRAM expert GEMMs on f.L.
        int ev_stage_gu = -1, ev_stage_dn = -1;
        if (!staged.empty()) {
            if (f.stage_free_ev >= 0) {
                f.ops->event_wait(Lc, f.stage_free_ev);
                f.ops->event_free(f.stage_free_ev);
                f.stage_free_ev = -1;
            }
            for (const staged_exp & se : staged) {
                f.stage_h_gu[(size_t) se.e] = f.stage_buf + se.off_gu;
                f.stage_h_dn[(size_t) se.e] = f.stage_buf + se.off_dn;
                f.ops->copy(Lc, f.stage_buf + se.off_gu, se.h_gu, se.gu_raw);
            }
            f.ops->copy(Lc, f.stage_d_gu, f.stage_h_gu, (size_t) ne * sizeof(const uint8_t *));
            ev_stage_gu = f.ops->event_record(Lc);
            for (const staged_exp & se : staged) {
                f.ops->copy(Lc, f.stage_buf + se.off_dn, se.h_dn, se.dn_raw);
            }
            f.ops->copy(Lc, f.stage_d_dn, f.stage_h_dn, (size_t) ne * sizeof(const uint8_t *));
            ev_stage_dn = f.ops->event_record(Lc);
        }
        const bool use_cpu_accum =
            !cpu_jobs.empty() && fitq_repacked && lane_fast && f.lane_h_y != nullptr && (T <= f.T_cap);
        struct lane_async_guard {
            q4_lane_async * runner = nullptr;
            void            arm(q4_lane_async * r) { runner = r; }
            void            disarm() { runner = nullptr; }
            ~lane_async_guard() {
                if (runner != nullptr) {
                    runner->wait_nothrow();
                }
            }
        } lane_guard;
        const bool run_cpu_async =
            !cpu_jobs.empty() && f.lane_async != nullptr && ev_cur < 0 &&
            (use_cpu_accum || f.lane_h_out != nullptr);
        if (run_cpu_async) {
            q4_lane_task lt{};
            lt.m         = f.m;
            lt.il        = il;
            lt.L_host    = &f.plan->host.layers[(size_t) il];
            lt.jobs      = cpu_jobs.data();
            lt.n_jobs    = cpu_jobs.size();
            lt.x_cur     = h_cur_ptr;
            lt.T         = (int32_t) T;
            lt.k0        = (int32_t) k0;
            lt.out       = use_cpu_accum ? nullptr : f.lane_h_out;
            lt.pool      = (T > 8 && f.prefill_pool != nullptr) ? f.prefill_pool : f.lane_pool;
            lt.fast      = lane_fast;
            lt.fitq_imma = use_cpu_accum ? true : fitq_repacked;
            lt.slot_wts  = use_cpu_accum ? wts.data() : nullptr;
            lt.y_accum   = use_cpu_accum ? f.lane_h_y : nullptr;
            f.lane_async->start(lt);
            lane_guard.arm(f.lane_async);
        }
        const float * wts_src = wts.data();
        if (use_cpu_accum) {
            ms.wts_gpu = wts;
            for (int32_t s : cpu_idx) {
                ms.wts_gpu[(size_t) s] = 0.0f;
            }
            wts_src = ms.wts_gpu.data();
        }
        bool any_dev0 = !staged.empty();
        if (compact_e) {
            for (int32_t i = 0; i < n_act && !any_dev0; ++i) {
                if (!act_ew[i]) {
                    any_dev0 = true;
                }
            }
        } else {
            for (int64_t e = 0; e < ne && !any_dev0; ++e) {
                if (first[(size_t) e + 1] > first[(size_t) e] && !elsewhere[(size_t) e]) {
                    any_dev0 = true;
                }
            }
        }
        // FITQ experts at a prompt's size: one grouped launch a projection (tiles of <= 64 columns a expert)
        const bool grouped = any_dev0 && merged && L.gate_up_exps.fq != nullptr && L.down_exps.fq != nullptr &&
                             L.gate_up_exps.experts != nullptr && L.down_exps.experts != nullptr &&
                             f.dev_grp != nullptr;
        int32_t * d_cols  = f.dev_i32;
        float *   d_wts   = f.dev_f32;
        int32_t * g_tiles = nullptr, * g_cexp = nullptr;
        int32_t   n_tiles = 0, n_tiles_st = 0;
        int64_t   tw      = 64;
        const bool pre_xq_ok = pre_xq_ready && grouped && fitq_repacked && lane_fast && T <= 8 &&
                               L.gate_up_exps.fq->n_signs <= 1 && f.moe_xq_cur != nullptr && n_tiles_st == 0;
        const bool fuse_swiglu = grouped && fitq_repacked && lane_fast && nff == 512 &&
                                 L.down_exps.fq->n_slices > 0 && L.down_exps.fq->slices[0].K == 512 &&
                                 L.down_exps.fq->slices[0].rot_in == 512 && L.down_exps.fq->in_perm == nullptr &&
                                 f.fb->fitq_rot_a8_supported(f.L.dev);
        if (grouped) {
            tw = step_tw;  // (the step's: every device tiles its experts' columns alike)
            auto & tiles = ms.tiles;
            auto & cexp  = ms.cexp;
            tiles.clear();
            cexp.resize((size_t) n_slots);
            if (compact_e) {
                for (int32_t i = 0; i < n_act; ++i) {
                    const int32_t e = act_e[i], b0 = act_b[i], b1 = b0 + act_n[i];
                    if (act_ew[i] == 0) {
                        for (int32_t b = b0; b < b1; b += (int32_t) tw) {
                            tiles.push_back(e);
                            tiles.push_back(b);
                            tiles.push_back(std::min<int32_t>((int32_t) tw, b1 - b));
                        }
                    }
                    for (int32_t s = b0; s < b1; ++s) {
                        cexp[(size_t) s] = e;
                    }
                }
            } else {
                for (int64_t e = 0; e < ne; ++e) {
                    for (int64_t b = first[(size_t) e]; b < first[(size_t) e + 1] && elsewhere[(size_t) e] == 0; b += tw) {
                        tiles.push_back((int32_t) e);
                        tiles.push_back((int32_t) b);
                        tiles.push_back((int32_t) std::min<int64_t>(tw, first[(size_t) e + 1] - b));
                    }
                    for (int64_t s = first[(size_t) e]; s < first[(size_t) e + 1]; ++s) {
                        cexp[(size_t) s] = (int32_t) e;
                    }
                }
            }
            n_tiles = (int32_t) (tiles.size() / 3);
            if (!staged.empty()) {
                for (const staged_exp & se : staged) {
                    const int64_t e = se.e;
                    for (int64_t b = first[(size_t) e]; b < first[(size_t) e + 1]; b += tw) {
                        tiles.push_back((int32_t) e);
                        tiles.push_back((int32_t) b);
                        tiles.push_back((int32_t) std::min<int64_t>(tw, first[(size_t) e + 1] - b));
                    }
                }
                n_tiles_st = (int32_t) (tiles.size() / 3) - n_tiles;
            }
            const size_t b_cols  = cols.size() * sizeof(int32_t);
            const size_t b_wts   = wts.size() * sizeof(float);
            const size_t b_tiles = tiles.size() * sizeof(int32_t);
            const size_t b_cexp  = cexp.size() * sizeof(int32_t);
            auto         al64    = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
            const size_t off_wts   = al64(b_cols);
            const size_t off_tiles = off_wts + al64(b_wts);
            const size_t off_cexp  = off_tiles + al64(b_tiles);
            const size_t tot_pack  = off_cexp + b_cexp;
            if (can_pack_h2d && tot_pack <= f.moe_pack_bytes) {
                std::memcpy(f.moe_pack_h, cols.data(), b_cols);
                std::memcpy(f.moe_pack_h + off_wts, wts_src, b_wts);
                if (b_tiles > 0) std::memcpy(f.moe_pack_h + off_tiles, tiles.data(), b_tiles);
                std::memcpy(f.moe_pack_h + off_cexp, cexp.data(), b_cexp);
                f.ops->copy(f.L, f.moe_pack_d, f.moe_pack_h, tot_pack);
                d_cols  = reinterpret_cast<int32_t *>(f.moe_pack_d);
                d_wts   = reinterpret_cast<float *>(f.moe_pack_d + off_wts);
                g_tiles = reinterpret_cast<int32_t *>(f.moe_pack_d + off_tiles);
                g_cexp  = reinterpret_cast<int32_t *>(f.moe_pack_d + off_cexp);
            } else {
                if (can_pack_h2d) {
                    put_dev(f.dev_i32, cols.data(), b_cols);
                }
                put_dev(f.dev_f32, wts_src, b_wts);
                g_tiles = f.dev_grp;
                g_cexp  = f.dev_grp + 3 * (T * k0 + ne);
                put_dev(g_tiles, tiles.data(), b_tiles);
                put_dev(g_cexp, cexp.data(), b_cexp);
            }
            if (!pre_xq_ok) {
                gather();
            }
            if (n_tiles > 0) {  // VRAM-resident experts run while staged hot RAM experts finish DMA
                if (pre_xq_ok) {
                    mm_grouped(L.gate_up_exps, B(B_CUR), d.E, T * k0, B(B_GU), 2 * nff, d_cols, g_tiles, n_tiles,
                               g_cexp, (int32_t) tw, nullptr, f.moe_xq_cur, (int32_t) T, (int32_t) k0, false);
                } else {
                    mm_grouped(L.gate_up_exps, B(B_XS), d.E, T * k0, B(B_GU), 2 * nff, d_cols, g_tiles, n_tiles,
                               g_cexp, (int32_t) tw);
                }
            }
            if (n_tiles_st > 0) {
                f.ops->event_wait(f.L, ev_stage_gu);
                f.ops->event_free(ev_stage_gu);
                ev_stage_gu       = -1;
                q4_wdesc w_st_gu  = L.gate_up_exps;
                w_st_gu.experts   = f.stage_d_gu;
                mm_grouped(w_st_gu, B(B_XS), d.E, T * k0, B(B_GU), 2 * nff, d_cols, g_tiles + 3 * n_tiles,
                           n_tiles_st, g_cexp, (int32_t) tw);
            }
        } else {
            if (can_pack_h2d) {
                put_dev(f.dev_i32, cols.data(), cols.size() * sizeof(int32_t));
            }
            put_dev(f.dev_f32, wts_src, wts.size() * sizeof(float));
        }
        if (any_dev0) {
            if (!pre_xq_ok) {
                gather();
            }
            if (any_dev0 && !grouped) {
                if (compact_e) {
                    for (int32_t i = 0; i < n_act; ++i) {
                        if (act_ew[i]) continue;
                        const int64_t   e = act_e[i], b = act_b[i], n = act_n[i];
                        const int32_t * c = d_cols + b;
                        if (merged) {
                            mm(expert_view(f, L.gate_up_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                        } else {
                            mm(expert_view(f, L.gate_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                            mm(expert_view(f, L.up_exps, e), B(B_XS), d.E, n, B(B_GU) + nff, 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                        }
                    }
                } else {
                    for (int64_t e = 0; e < ne; ++e) {
                        const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                        if (n == 0 || elsewhere[(size_t) e]) {
                            continue;
                        }
                        const int32_t * c = d_cols + b;
                        if (merged) {
                            mm(expert_view(f, L.gate_up_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                        } else {
                            mm(expert_view(f, L.gate_exps, e), B(B_XS), d.E, n, B(B_GU), 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                            mm(expert_view(f, L.up_exps, e), B(B_XS), d.E, n, B(B_GU) + nff, 2 * nff, 0, 1.0f, 0, nullptr, 0, c);
                        }
                    }
                }
            }
            if (!fuse_swiglu) {
                elem(q4_elem_swiglu, B(B_GU), 2 * nff, B(B_GU) + nff, 2 * nff, B(B_ACT), nff, T * k0, nff);
            }
            const float * dn_in  = fuse_swiglu ? B(B_GU) : B(B_ACT);
            const int64_t dn_ldx = fuse_swiglu ? (2 * nff) : nff;
            if (grouped && n_tiles > 0) {
                mm_grouped(L.down_exps, dn_in, dn_ldx, T * k0, B(B_DOWN), d.E, d_cols, g_tiles, n_tiles, g_cexp,
                           (int32_t) tw, nullptr, nullptr, 0, 0, fuse_swiglu);
            }
            if (grouped && n_tiles_st > 0) {
                f.ops->event_wait(f.L, ev_stage_dn);
                f.ops->event_free(ev_stage_dn);
                ev_stage_dn      = -1;
                q4_wdesc w_st_dn = L.down_exps;
                w_st_dn.experts  = f.stage_d_dn;
                mm_grouped(w_st_dn, dn_in, dn_ldx, T * k0, B(B_DOWN), d.E, d_cols, g_tiles + 3 * n_tiles, n_tiles_st,
                           g_cexp, (int32_t) tw, nullptr, nullptr, 0, 0, fuse_swiglu);
                f.stage_free_ev = f.ops->event_record(f.L);
            }
            if (!grouped) {
                if (compact_e) {
                    for (int32_t i = 0; i < n_act; ++i) {
                        if (!act_ew[i]) {
                            mm(expert_view(f, L.down_exps, act_e[i]), B(B_ACT), nff, act_n[i], B(B_DOWN), d.E, 0, 1.0f, 0,
                               nullptr, 0, d_cols + act_b[i]);
                        }
                    }
                } else {
                    for (int64_t e = 0; e < ne; ++e) {
                        const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                        if (n > 0 && !elsewhere[(size_t) e]) {
                            mm(expert_view(f, L.down_exps, e), B(B_ACT), nff, n, B(B_DOWN), d.E, 0, 1.0f, 0, nullptr, 0,
                               d_cols + b);
                        }
                    }
                }
            }
        }
        if (ev_stage_gu >= 0) {
            f.ops->event_free(ev_stage_gu);
        }
        if (ev_stage_dn >= 0) {
            f.ops->event_free(ev_stage_dn);
        }
        // Concurrently executed on host while GPU runs its VRAM + staged experts above; scatter or fused-add into B_BLK
        if (ev_cur >= 0) {
            if (!cpu_jobs.empty()) {
                q4_dev_wait(*f.ops, ev_cur);
            }
            f.ops->event_free(ev_cur);
            ev_cur = -1;
        }
        if (!cpu_jobs.empty()) {
            if (run_cpu_async) {
                lane_guard.disarm();
                f.lane_async->wait();
            }
            q4::thread_pool * run_pool = (T > 8 && f.prefill_pool != nullptr) ? f.prefill_pool : f.lane_pool;
            if (use_cpu_accum) {
                if (!run_cpu_async) {
                    q4_lane_run_jobs(*f.m, il, f.plan->host.layers[(size_t) il], cpu_jobs.data(), cpu_jobs.size(),
                                     h_cur_ptr, (int32_t) T, (int32_t) k0, nullptr, run_pool, lane_fast, true,
                                     wts.data(), f.lane_h_y);
                }
                if (f.cpu_lane_picks != nullptr) {
                    *f.cpu_lane_picks += (uint64_t) cpu_idx.size();
                }
                f.ops->copy(f.L, B(B_XS), f.lane_h_y, (size_t) (T * d.E) * sizeof(float));
            } else {
                std::vector<float> h_out_tmp;
                float *            h_out_ptr = f.lane_h_out;
                if (h_out_ptr == nullptr) {
                    h_out_tmp.resize(cpu_idx.size() * (size_t) d.E);
                    h_out_ptr = h_out_tmp.data();
                }
                if (!run_cpu_async) {
                    q4_lane_run_jobs(*f.m, il, f.plan->host.layers[(size_t) il], cpu_jobs.data(), cpu_jobs.size(),
                                     h_cur_ptr, (int32_t) T, (int32_t) k0, h_out_ptr, run_pool, lane_fast,
                                     fitq_repacked);
                }
                if (f.cpu_lane_picks != nullptr) {
                    *f.cpu_lane_picks += (uint64_t) cpu_idx.size();
                }
                if (f.lane_h_idx != nullptr) {
                    std::memcpy(f.lane_h_idx, cpu_idx.data(), cpu_idx.size() * sizeof(int32_t));
                    f.ops->copy(f.L, f.lane_d_idx, f.lane_h_idx, cpu_idx.size() * sizeof(int32_t));
                } else {
                    f.ops->copy(f.L, f.lane_d_idx, cpu_idx.data(), cpu_idx.size() * sizeof(int32_t));
                }
                f.ops->copy(f.L, f.lane_d_out, h_out_ptr, cpu_idx.size() * (size_t) d.E * sizeof(float));
                q4a_fb sc = fb0(q4fb_rows_scatter);
                sc.T      = (int32_t) cpu_idx.size();
                sc.n      = (int32_t) d.E;
                sc.idx    = f.lane_d_idx;
                sc.a      = f.lane_d_out;
                sc.y      = B(B_DOWN);
                f.fb->fb(f.L, sc);
            }
        }
        for (size_t k = 0; k < f.ep.size(); ++k) {  // the further devices' results into their slot rows
            if (ep_n[k] == 0) {
                continue;
            }
            q4_fwd_ep & X = f.ep[k];
            f.ops->copy_peer(f.L.dev, X.y0, X.dev, X.y, (size_t) ep_n[k] * (size_t) d.E * sizeof(float));
            q4a_fb sc = fb0(q4fb_rows_scatter);
            sc.T      = (int32_t) ep_n[k];
            sc.n      = (int32_t) d.E;
            sc.idx    = X.idx0;
            sc.a      = X.y0;
            sc.y      = B(B_DOWN);
            f.fb->fb(f.L, sc);
        }
        q4a_fb c = fb0(q4fb_moe_combine);
        c.n      = (int32_t) d.E;
        c.k0     = (int32_t) k0;
        c.k_il   = (int32_t) k_il;
        c.a      = B(B_DOWN);
        c.w      = d_wts;
        c.b      = sh ? B(B_SH) : nullptr;
        c.c      = sh ? B(B_SG) : nullptr;
        if (use_cpu_accum) {
            c.kern = 1;
            c.d    = B(B_XS);
        }
        c.y = B(B_BLK);
        f.fb->fb(f.L, c);
    }

    // ---- upstream G8 device attention (GGUF / SYCL / AMD / Ampere single-GPU without KV streaming)
    void attn_gguf(int il, const q4w_layer & L) {
        const int64_t nh = hp.n_head[(size_t) il], nkvh = hp.n_head_kv[(size_t) il], hd = d.hd;
        const int64_t nq = nh * hd, nkv = nkvh * hd;
        const q4a_kv  kv = kv_of(il);
        const q4a_seq q  = seq();
        if (L.qsa) {
            q4a_mm iq[2] = {mka(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim),
                            mka(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim)};
            mm_multi(q4fast_qsa, iq, 2);
        }
        if (L.wq.tp == nullptr && L.wk.tp == nullptr && L.wv.tp == nullptr) {
            q4a_mm qkv[3] = {mka(L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq), mka(L.wk, B(B_CUR), d.E, T, B(B_K), nkv),
                             mka(L.wv, B(B_CUR), d.E, T, B(B_V), nkv)};
            mm_multi(q4fast_attn, qkv, 3);
        } else {
            mmc(q4fast_attn, L.wq, B(B_CUR), d.E, T, B(B_QF), 2 * nq);
            mmc(q4fast_attn, L.wk, B(B_CUR), d.E, T, B(B_K), nkv);
            mmc(q4fast_attn, L.wv, B(B_CUR), d.E, T, B(B_V), nkv);
        }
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
        if (L.qsa) {  // in place: each row is read whole before it is written
            p.iq      = B(B_QI);
            p.ldiq    = (int32_t) (d.ih * d.idim);
            p.iq_norm = L.idx_q_norm.data;
            p.iq_out  = B(B_QI);
            p.ih      = (int32_t) d.ih;
            p.idim    = (int32_t) d.idim;
        }
        f.ops->attn_prep(f.L, p);
        int32_t * const pools = f.dev_i32 + (int64_t) f.T_cap * d.k0;
        int32_t * const n_sel = pools + (int64_t) f.T_cap * d.n_top_max;
        if (L.qsa) {
            q4a_qsa s{};
            s.pool.seq    = q;
            s.pool.kv     = kv;
            s.pool.st     = state_at(f.sl->pool[(size_t) il]);
            s.pool.ka     = kraw_at(il);
            s.pool.kraw   = B(B_KRAW);
            s.pool.ldk    = (int32_t) d.idim;
            s.pool.k_norm = L.idx_k_norm.data;
            s.pool.kp     = (int32_t) d.kp;
            s.pool.idim   = (int32_t) d.idim;
            s.pool.n_rot  = (int32_t) hp.n_rot;
            s.pool.eps    = hp.f_norm_rms_eps;
            s.pools_cap   = f.lay->pools_cap;
            s.sel.seq     = q;
            s.sel.kv      = kv;
            s.sel.iq      = B(B_QI);
            s.sel.ih      = (int32_t) d.ih;
            s.sel.idim    = (int32_t) d.idim;
            s.sel.kp      = (int32_t) d.kp;
            s.sel.top_k   = (int32_t) hp.indexer_top_k;
            s.sel.wgt     = 1.0f / std::sqrt((float) d.idim);
            s.sel.score   = B(B_SCORE);
            s.sel.ld_score = (int32_t) d.npad;
            s.sel.pools   = pools;
            s.sel.ld_pools = (int32_t) d.n_top_max;
            s.sel.n_sel   = n_sel;
            s.max_pools   = (int32_t) d.max_pools;
            f.ops->qsa_pool(f.L, s);
            f.ops->qsa_score(f.L, s);
        }
        q4a_attn a{};
        a.seq   = q;
        a.kv    = kv;
        a.q     = B(B_Q);
        a.gate  = B(B_GATE);
        a.nh    = (int32_t) nh;
        a.scale = 1.0f / std::sqrt((float) hd);
        int64_t kept_max = d.n_ctx;  // the most cells an input keeps: a dense layer's context, a QSA layer's picks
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
        mmc(q4fast_attn, L.wo, B(B_ATT), nq, T, B(B_BLK), d.E);
    }

    // ---- upstream G8 device attention with head-split tensor parallel (bit-exact with attn_gguf)
    void attn_heads_gguf(int il, const q4w_layer & L) {
        const int     n      = (int) f.htp.size();
        const int64_t hd     = d.hd, nh = hp.n_head[(size_t) il] / n, nkvh = hp.n_head_kv[(size_t) il] / n;
        const int64_t nq     = nh * hd, nkv = nkvh * hd, nq_all = nq * n;
        const q4_kv_layout & kl = *f.htp_kl;
        const q4a_seq q0     = seq();
        int32_t * const pools = f.dev_i32 + (int64_t) f.T_cap * d.k0;
        int32_t * const n_sel = pools + (int64_t) f.T_cap * d.n_top_max;
        if (L.qsa) {
            const float * rope = reinterpret_cast<const float *>(f.rec + st.off_rope);
            if (L.idx_k.tp == nullptr && L.idx_q.tp == nullptr) {
                q4a_mm iq[2] = {mka(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim),
                                mka(L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim)};
                mm_multi(q4fast_qsa, iq, 2);
            } else {
                mmc(q4fast_qsa, L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
                mmc(q4fast_qsa, L.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim);
            }
            norm(B(B_QI), d.idim, B(B_QI), d.idim, T * d.ih, d.idim, L.idx_q_norm, 1, rope, (int32_t) d.ih);
            const q4a_kv kv0 = kv_of(il);
            q4a_qsa      s{};
            s.pool.seq     = q0;
            s.pool.kv      = kv0;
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
            s.sel.seq      = q0;
            s.sel.kv       = kv0;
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
        int64_t kept_max = d.n_ctx;
        if (L.qsa) {
            kept_max = std::min<int64_t>(kept_max, d.n_top_max * d.kp + d.kp - 1);
        }
        const int32_t ns_max = q4a_attn_ns((int32_t) kept_max);
        for (int k = n - 1; k >= 0; --k) {
            q4_fwd_htp &      X    = f.htp[(size_t) k];
            const q4w_layer & V    = (*X.views)[(size_t) il];
            const float *     in   = heads_input(X, k);
            const int32_t *   pk   = pools;
            const int32_t *   nsel = n_sel;
            if (k > 0 && L.qsa) {
                f.ops->copy_peer(X.dev, X.picked, f.L.dev, pools, (size_t) (T * d.n_top_max) * sizeof(int32_t));
                f.ops->copy_peer(X.dev, X.n_sel, f.L.dev, n_sel, (size_t) T * sizeof(int32_t));
                pk   = X.picked;
                nsel = X.n_sel;
            }
            q4a_kv kv{};
            kv.pages       = X.pages;
            kv.pages_host  = X.pages_host;
            kv.n_dev_pages = X.n_dev_pages;
            kv.page_bytes  = kl.page_bytes;
            kv.page_cells  = kl.page_cells;
            kv.page_tab    = X.page_tab;
            kv.max_pages   = f.max_pages;
            kv.k_off       = kl.k_off[(size_t) il];
            kv.v_off       = kl.v_off[(size_t) il];
            kv.kp_off      = 0;
            kv.kv_type     = kl.kv_type;
            kv.nkv         = (int32_t) nkvh;
            kv.hd          = (int32_t) hd;
            kv.cell_pos    = X.cell_pos;
            kv.n_ctx       = f.n_ctx;
            {
                on_device od(*this, X.dev);
                const q4a_seq qk = seq();
                q4a_mm qkv[3] = {mka(V.wq, in, d.E, T, X.qf, 2 * nq), mka(V.wk, in, d.E, T, X.k, nkv),
                                 mka(V.wv, in, d.E, T, X.v, nkv)};
                mm_multi(q4fast_attn, qkv, 3);
                q4a_attn_prep p{};
                p.seq    = qk;
                p.kv     = kv;
                p.qg     = X.qf;
                p.ldqg   = (int32_t) (2 * nq);
                p.k      = X.k;
                p.ldk    = (int32_t) nkv;
                p.v      = X.v;
                p.ldv    = (int32_t) nkv;
                p.q_norm = V.q_norm.data;
                p.k_norm = V.k_norm.data;
                p.q      = X.q;
                p.gate   = X.gate;
                p.nh     = (int32_t) nh;
                p.n_rot  = (int32_t) hp.n_rot;
                p.eps    = hp.f_norm_rms_eps;
                f.ops->attn_prep(f.L, p);
                q4a_attn a{};
                a.seq   = qk;
                a.kv    = kv;
                a.q     = X.q;
                a.gate  = X.gate;
                a.nh    = (int32_t) nh;
                a.scale = 1.0f / std::sqrt((float) hd);
                if (L.qsa) {
                    a.kp       = (int32_t) d.kp;
                    a.pools    = pk;
                    a.ld_pools = (int32_t) d.n_top_max;
                    a.n_sel    = nsel;
                }
                a.ns_max  = ns_max;
                a.part    = X.part;
                a.out     = X.att;
                a.pregate = nullptr;
                f.ops->attn(f.L, a);
            }
        }
        for (int k = 0; k < n; ++k) {
            heads_gather(f.htp[(size_t) k], k, f.htp[(size_t) k].att, nq, B(B_ATT), nq_all, {k * nq}, nq);
        }
        mmc(q4fast_attn, L.wo, B(B_ATT), nq_all, T, B(B_BLK), d.E);
    }

    // ---- upstream G7 device MoE (GGUF / SYCL / AMD / Ampere single-GPU without hybrid CPU lane)
    void moe_gguf(int il, const q4w_layer & L) {
        const int64_t ne = d.ne, k0 = d.k0, nff = hp.n_ff_exp[(size_t) il];
        const int64_t k_il = std::min<int64_t>(k0, hp.n_expert_used[(size_t) il]);
        float * const sgl  = B(B_SG);             // [T] the shared gate's logit
        float * const sg   = B(B_SG) + f.T_cap;   // [T] its sigmoid
        const bool sh = L.down_sh.data != nullptr;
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
            e.counts     = counts;
            e.tiles      = tiles;
            e.bucket     = bucket;
            e.n_tiles    = ntile;
            e.zero_counts = 1;
            e.act        = B(B_GU);
            e.lda        = (int32_t) (2 * nff);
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
            const int64_t nsh = L.up_sh.n_out;
            q4a_mm gu[2] = {mka(L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh),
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

    // ---- upstream G7 device router + canonical EP MoE (bit-exact with moe_gguf across 2+ GPUs)
    void moe_gguf_ep(int il, const q4w_layer & L) {
        const int64_t ne = d.ne, k0 = d.k0, nff = hp.n_ff_exp[(size_t) il];
        const int64_t k_il = std::min<int64_t>(k0, hp.n_expert_used[(size_t) il]);
        float * const sgl  = B(B_SG);
        float * const sg   = B(B_SG) + f.T_cap;
        const bool    sh   = L.down_sh.data != nullptr;
        if (sh) {
            if (L.shexp_gate_inp.data == nullptr || L.gate_sh.data == nullptr) {
                throw error("GPU backend: a shared expert without its gate or gate projection is not built");
            }
            if (L.gate_inp.tp == nullptr && L.shexp_gate_inp.tp == nullptr) {
                q4a_mm rg[2] = {mka(L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne),
                                mka(L.shexp_gate_inp, B(B_CUR), d.E, T, sgl, 1)};
                mm_multi(q4fast_router, rg, 2);
            } else {
                mmc(q4fast_router, L.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
                mmc(q4fast_router, L.shexp_gate_inp, B(B_CUR), d.E, T, sgl, 1);
            }
        } else {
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
        const int64_t        n_slots = T * k0;
        std::vector<int32_t> sel((size_t) n_slots);
        f.ops->copy(f.L, sel.data(), f.dev_i32, sel.size() * sizeof(int32_t));
        pin_at = 0;
        if (sh) {
            const int64_t nsh = L.up_sh.n_out;
            mmc(q4fast_shexp, L.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
            mmc(q4fast_shexp, L.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
            elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
            if (L.down_sh.tp == nullptr) {
                q4a_mm a{};
                a.w         = L.down_sh;
                a.x         = B(B_SHACT);
                a.ldx       = (int32_t) nsh;
                a.y         = B(B_SH);
                a.ldy       = (int32_t) d.E;
                a.T         = (int32_t) T;
                a.epi       = q4_epi_col;
                a.col_scale = sg;
                f.fb->set_fast_class(q4fast_shexp);
                f.fb->set_fast((f.fast & q4fast_shexp) != 0);
                f.ops->mm(f.L, a);
            } else {
                mmc(q4fast_shexp, L.down_sh, B(B_SHACT), nsh, T, B(B_SH), d.E);
                q4a_fb gd = fb0(q4fb_ple_gated);
                gd.hc     = 1;
                gd.n      = (int32_t) d.E;
                gd.a      = B(B_SH);
                gd.b      = sg;
                gd.y      = B(B_SH);
                f.fb->fb(f.L, gd);
            }
        }
        if (f.tiers != nullptr) {
            f.tiers->prepare(f.L, il, sel.data(), (int64_t) sel.size());
        }
        std::vector<int32_t> first((size_t) ne + 1, 0), cols((size_t) n_slots);
        for (int64_t s = 0; s < n_slots; ++s) {
            ++first[(size_t) sel[(size_t) s] + 1];
        }
        for (int64_t e = 0; e < ne; ++e) {
            first[(size_t) e + 1] += first[(size_t) e];
        }
        std::vector<int32_t> at(first.begin(), first.end() - 1);
        for (int64_t s = 0; s < n_slots; ++s) {
            cols[(size_t) at[(size_t) sel[(size_t) s]]++] = (int32_t) s;
        }
        put_dev(f.dev_i32, cols.data(), cols.size() * sizeof(int32_t));
        std::vector<char>    elsewhere((size_t) ne, 0);
        std::vector<int64_t> ep_n(f.ep.size(), 0);
        for (size_t k = 0; k < f.ep.size(); ++k) {
            ep_n[k] = ep_launch(f.ep[k], il, first, cols, elsewhere, nff);
        }
        bool any_dev0 = false;
        for (int64_t e = 0; e < ne && !any_dev0; ++e) {
            if (first[(size_t) e + 1] > first[(size_t) e] && !elsewhere[(size_t) e]) {
                any_dev0 = true;
            }
        }
        const bool merged = L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr;
        if (any_dev0) {
            q4a_fb g = fb0(q4fb_moe_gather);
            g.n      = (int32_t) d.E;
            g.k0     = (int32_t) k0;
            g.a      = B(B_CUR);
            g.y      = B(B_XS);
            f.fb->fb(f.L, g);
            for (int64_t e = 0; e < ne; ++e) {
                const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                if (n == 0 || elsewhere[(size_t) e]) {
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
            elem(q4_elem_swiglu, B(B_GU), 2 * nff, B(B_GU) + nff, 2 * nff, B(B_ACT), nff, n_slots, nff);
            for (int64_t e = 0; e < ne; ++e) {
                const int64_t b = first[(size_t) e], n = first[(size_t) e + 1] - b;
                if (n > 0 && !elsewhere[(size_t) e]) {
                    mm(expert_view(f, L.down_exps, e), B(B_ACT), nff, n, B(B_DOWN), d.E, 0, 1.0f, 0, nullptr, 0,
                       f.dev_i32 + b);
                }
            }
        }
        for (size_t k = 0; k < f.ep.size(); ++k) {
            if (ep_n[k] == 0) {
                continue;
            }
            q4_fwd_ep & X = f.ep[k];
            f.ops->copy_peer(f.L.dev, X.y0, X.dev, X.y, (size_t) ep_n[k] * (size_t) d.E * sizeof(float));
            q4a_fb sc = fb0(q4fb_rows_scatter);
            sc.T      = (int32_t) ep_n[k];
            sc.n      = (int32_t) d.E;
            sc.idx    = X.idx0;
            sc.a      = X.y0;
            sc.y      = B(B_DOWN);
            f.fb->fb(f.L, sc);
        }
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
    }

    // steering k (q4_fwd::steer) of layer il on rows y[n_rows][n]: nothing when this call runs without it or the
    // layer has no direction (q4_steer.h steer_rows)
    void steer(int k, int il, float * y, int64_t n_rows, int64_t n) {
        const q4_fwd::steer_ref & s = f.steer[k];
        if (!s.on || s.dir == nullptr || s.scale == nullptr || (size_t) il >= s.scale->size() ||
            (*s.scale)[(size_t) il] == 0.0f) {
            return;
        }
        q4a_fb a = fb0(q4fb_steer);
        a.T      = (int32_t) n_rows;
        a.n      = (int32_t) n;
        a.y      = y;
        a.w      = s.dir + (int64_t) il * n;
        a.alpha  = (*s.scale)[(size_t) il];
        a.kern   = s.add ? 1 : 0;
        f.fb->fb(f.L, a);
    }

    // ---- Symmetric full-duplex 2-GPU TP2 trunk + head: both GPUs keep bit-identical B_RES via 2 full-duplex
    // BF16 mailbox exchanges per layer (all-gather att/y, commutative all-reduce MoE), eliminating B_CUR & router
    // broadcasts and overlapping GPU 0/1 compute in lockstep.
    bool can_run_sym_tp2() const {
        if (!f.fast || !f.sym_ok || !f.tp_mb || !f.moe_gpu || f.htp.size() != 2 || f.ep.size() != 1 ||
            f.sym_views == nullptr || (int) f.sym_buf.size() != B_N || f.sym_views->layers.size() < hp.n_layer ||
            f.ablate || f.steer[0].on || f.steer[1].on || !f.tap_layers.empty() || f.htp[0].dev != 0 || f.htp[1].dev != 1 ||
            f.ep[0].dev != 1 || f.dev_grp == nullptr || d.ne > 512 || d.k0 > 32 || hp.n_expert_groups > 64 ||
            (d.E % 4 != 0)) {
            return false;
        }
        const uint64_t b_cur = (uint64_t) (T * d.E) * sizeof(float);
        const uint64_t b_mix = (uint64_t) (T * std::max<int64_t>(d.vd / 2, d.nq_max / 2)) * sizeof(float);
        const uint64_t b_pk  = d.kp > 0 ? (uint64_t) (T * (hp.indexer_top_k / d.kp)) * sizeof(int32_t) : 0u;
        if (b_cur > f.tp_mb_slot || b_mix > f.tp_mb_slot || b_pk > f.tp_mb_slot) {
            return false;
        }
        const q4w_views & V0 = f.plan->dev;
        const q4_fwd_ep & E1 = f.ep[0];
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (il >= f.moe_mask.size() || f.moe_mask[il] == nullptr || il >= E1.dev_mask.size() ||
                E1.dev_mask[il] == nullptr) {
                return false;
            }
            const q4w_layer & L0 = V0.layers[il];
            const q4w_layer & EL = E1.views->layers[il];
            if (L0.gate_up_exps.fq == nullptr || !L0.gate_up_exps.fq->repacked || L0.gate_up_exps.experts == nullptr ||
                L0.down_exps.fq == nullptr || !L0.down_exps.fq->repacked || L0.down_exps.experts == nullptr ||
                L0.gate_up_exps.fq->n_signs > 1 || EL.gate_up_exps.fq == nullptr || !EL.gate_up_exps.fq->repacked ||
                EL.gate_up_exps.experts == nullptr || EL.down_exps.fq == nullptr || !EL.down_exps.fq->repacked ||
                EL.down_exps.experts == nullptr || EL.gate_up_exps.fq->n_signs > 1 || (hp.n_ff_exp[il] % 4 != 0)) {
                return false;
            }
            if (L0.down_sh.data != nullptr &&
                (L0.gate_sh.tp != nullptr || L0.up_sh.tp != nullptr || L0.down_sh.tp != nullptr)) {
                return false;
            }
        }
        return true;
    }

    void cols_put_local(const float * src, int64_t n, float * y, int64_t ldy, int64_t run, int64_t n_runs,
                        int64_t k0_base, int64_t stride_y, bool round_bf16) {
        for (int64_t j = 0; j < n_runs; ++j) {
            q4a_fb c = fb0(q4fb_cols_put);
            c.T      = (int32_t) T;
            c.n      = (int32_t) run;
            c.a      = src + j * run;
            c.lda    = (int32_t) n;
            c.y      = y;
            c.ldy    = (int32_t) ldy;
            c.k0     = (int32_t) (k0_base + j * stride_y);
            c.kern   = round_bf16 ? 1 : 0;
            f.fb->fb(f.L, c);
        }
    }

    void gdn_sym(int il, const q4w_layer & L0, const q4w_layer & L1) {
        const int64_t S = hp.ssm_d_state, Hk = hp.ssm_n_group, Hv = hp.ssm_dt_rank, Hkl = Hk / 2, Hvl = Hv / 2;
        const int64_t cdl = (2 * Hkl + Hvl) * S, vdl = Hvl * S, ldq = cdl + vdl, ldb = 2 * Hvl;
        for (int k = 1; k >= 0; --k) {
            q4_fwd_htp &      X  = f.htp[(size_t) k];
            const q4w_layer & V  = (*X.views)[(size_t) il];
            const float *     in = k == 1 ? f.sym_buf[B_CUR] : f.buf[B_CUR];
            on_sym            os(*this, X.dev);
            if (V.qkvz.data != nullptr) {
                mm(V.qkvz, in, d.E, T, X.qkvz, ldq);
            } else {
                mm(V.qkv, in, d.E, T, X.qkvz, ldq);
                mm(V.z, in, d.E, T, X.qkvz + cdl, ldq);
            }
            if (V.ba.data != nullptr) {
                mm(V.ba, in, d.E, T, X.ba, ldb);
            } else if (T <= 8) {
                mm_fused(in, d.E, T, {mm_job{&V.beta, X.ba, ldb}, mm_job{&V.alpha, X.ba + Hvl, ldb}}, q4fast_gdn);
            } else {
                mm(V.beta, in, d.E, T, X.ba, ldb);
                mm(V.alpha, in, d.E, T, X.ba + Hvl, ldb);
            }
            q4a_gdn ga{};
            ga.seq.step      = reinterpret_cast<const q4_step *>(X.rec);
            ga.seq.rec       = X.rec;
            ga.seq.T_cap     = (int32_t) T;
            ga.st.base       = X.state;
            ga.st.slot_bytes = f.htp_sl->slot_bytes;
            ga.st.off        = f.htp_sl->conv[(size_t) il];
            ga.ssm_off       = f.htp_sl->ssm[(size_t) il];
            ga.Hk            = (int32_t) Hkl;
            ga.Hv            = (int32_t) Hvl;
            ga.S             = (int32_t) S;
            ga.dc            = (int32_t) hp.ssm_d_conv;
            ga.eps           = hp.f_norm_rms_eps;
            ga.qkv           = X.qkvz;
            ga.ld_qkv        = (int32_t) ldq;
            ga.z             = X.qkvz + cdl;
            ga.ld_z          = (int32_t) ldq;
            ga.b             = X.ba;
            ga.ld_b          = (int32_t) ldb;
            ga.al            = X.ba + Hvl;
            ga.ld_al         = (int32_t) ldb;
            ga.conv_w        = V.conv1d.data;
            ga.dt            = V.dt.data;
            ga.a             = V.a.data;
            ga.norm_w        = V.ssm_norm.data;
            ga.x             = X.gx;
            ga.x_raw         = nullptr;
            ga.beta          = X.beta;
            ga.g             = X.g;
            ga.o             = X.o;
            ga.y             = X.y;
            ga.ld_y          = (int32_t) vdl;
            ga.wy            = nullptr;
            ga.wy_floats     = 0;
            if (f.spec_snap_on && T > 1 && T <= f.spec_snap_max && (size_t) k < f.spec_snap_htp.size() &&
                f.spec_snap_htp[(size_t) k] != nullptr) {
                ga.snap_base   = f.spec_snap_htp[(size_t) k];
                ga.snap_stride = f.htp_sl->slot_bytes;
            }
            const bool dec_gdn_fast = f.fast && T <= 8 && ga.S == 128 && ga.dc == 4 && ga.Hv > 0 && ga.Hv <= 128 &&
                                      ga.x_raw == nullptr && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
            if (dec_gdn_fast) {
                f.fb->gdn_conv_prep_dec(f.L, ga);
                f.fb->gdn_scan_out_dec(f.L, ga);
            } else {
                const bool fast_cp = f.fast && T >= 16 && ga.S == 128 && ga.dc == 4 && ga.Hv > 0 && ga.Hv <= 128 &&
                                     ga.snap_base == nullptr && ga.x_raw == nullptr && f.fb != nullptr &&
                                     f.fb->hc_fast_supported(f.L.dev);
                if (fast_cp) {
                    f.fb->gdn_conv_prep_fast(f.L, ga);
                } else {
                    f.ops->gdn_conv(f.L, ga);
                    f.ops->gdn_prep(f.L, ga);
                }
                if (T >= 32 && ga.S <= 128) {
                    q4a_gdn    gw = ga;
                    const bool fo = ga.S == 128 && f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev);
                    gw.fuse_out   = fo ? 1u : 0u;
                    f.ops->gdn_wy(f.L, gw);
                    if (!fo) {
                        f.ops->gdn_out(f.L, ga);
                    }
                } else {
                    f.ops->gdn_scan(f.L, ga);
                    f.ops->gdn_out(f.L, ga);
                }
            }
        }
        const uint64_t rb   = (uint64_t) (Hkl * S) * sizeof(float);
        const uint64_t rs   = (uint64_t) (Hk * S) * sizeof(float);
        const uint64_t op   = (uint64_t) d.vd * sizeof(float);
        const uint32_t bf16 = ((rb | rs | op) & 31u) == 0u ? 1u : 0u;
        const uint64_t b_y  = (uint64_t) (T * vdl) * sizeof(float);
        if (bf16 != 0u) {
            q4a_tp_xchg_req xq{};
            xq.src[0]       = f.htp[0].y;
            xq.src[1]       = f.htp[1].y;
            xq.dst[0]       = f.buf[B_Y] + Hkl * S;
            xq.dst[1]       = f.sym_buf[B_Y];
            xq.local_dst[0] = f.buf[B_Y];
            xq.local_dst[1] = f.sym_buf[B_Y] + Hkl * S;
            xq.len          = b_y;
            xq.mode         = q4_tp_recv_rows;
            xq.n_runs       = (uint32_t) (Hv / Hk);
            xq.run_bytes    = rb;
            xq.run_stride   = rs;
            xq.out_pitch    = op;
            f.fb->tp_mb_xchg(xq);
        } else {
            q4a_tp_xfer tx01{}, tx10{};
            tx01.src[0]     = f.htp[0].y;
            tx01.dst[0]     = f.sym_buf[B_Y];
            tx01.len[0]     = b_y;
            tx01.mode       = q4_tp_recv_rows;
            tx01.n_runs     = (uint32_t) (Hv / Hk);
            tx01.run_bytes  = rb;
            tx01.run_stride = rs;
            tx01.out_pitch  = op;
            tx01.bf16_0     = 0u;

            tx10            = tx01;
            tx10.src[0]     = f.htp[1].y;
            tx10.dst[0]     = f.buf[B_Y] + Hkl * S;

            f.fb->tp_mb_send(1, tx10);
            f.fb->tp_mb_send(0, tx01);
            {
                on_sym s1(*this, 1);
                cols_put_local(f.htp[1].y, vdl, f.sym_buf[B_Y], d.vd, Hkl * S, Hv / Hk, Hkl * S, Hk * S, false);
            }
            cols_put_local(f.htp[0].y, vdl, f.buf[B_Y], d.vd, Hkl * S, Hv / Hk, 0, Hk * S, false);
            f.fb->tp_mb_recv(0, tx01);
            f.fb->tp_mb_recv(1, tx10);
        }

        {
            on_sym s1(*this, 1);
            mm(L1.ssm_out, B(B_Y), d.vd, T, B(B_BLK), d.E);
        }
        mm(L0.ssm_out, B(B_Y), d.vd, T, B(B_BLK), d.E);
    }

    void attn_sym(int il, const q4w_layer & L0, const q4w_layer & L1) {
        const int64_t hd = d.hd, nh = hp.n_head[(size_t) il] / 2, nkvh = hp.n_head_kv[(size_t) il] / 2;
        const int64_t nq = nh * hd, nkv = nkvh * hd, nq_all = nq * 2;
        const q4_kv_layout & kl = *f.htp_kl;
        const int32_t *      picked = nullptr;
        int32_t              n_top  = 0;

        // 1. QSA indexer runs on GPU 0 (maintains kpool/kraw); GPU 1 overlaps wq/wk/wv/kv_write with it.
        if (L0.qsa) {
            const float * rope0 = reinterpret_cast<const float *>(f.rec + st.off_rope);
            const q4a_kv  kv0   = kv_of(il);
            const int32_t npg0  = (int32_t) ((st.n0 + T + f.kl->page_cells - 1) / f.kl->page_cells);
            const bool    stg0  = f.kv_stage != nullptr && f.kv_slot_has_host &&
                               (uint64_t) npg0 * kv_region(il) <= f.kv_stage_bytes;
            if (T <= 8) {
                mm_fused(B(B_CUR), d.E, T,
                         {mm_job{&L0.idx_k, B(B_KRAW), d.idim}, mm_job{&L0.idx_q, B(B_QI), d.ih * d.idim}});
            } else {
                mm(L0.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
            }
            const q4a_state pst = state_at(f.sl->pool[(size_t) il]);
            if (st.n_pools > st.pool0 || (T <= 8 && d.kp >= 1)) {
                q4a_fb p  = fb0(q4fb_qsa_pool);
                p.n       = (int32_t) d.idim;
                p.a       = B(B_KRAW);
                p.w       = L0.idx_k_norm.data;
                p.eps     = hp.f_norm_rms_eps;
                p.rope    = reinterpret_cast<const float *>(f.rec + st.off_rope_pool);
                p.n_rot   = (int32_t) hp.n_rot;
                p.kp      = (int32_t) d.kp;
                p.n_pools = st.n_pools;
                p.pool0   = st.pool0;
                p.kv      = kv0;
                p.st      = pst;
                f.fb->fb(f.L, p);
            }
            q4a_fb k  = fb0(q4fb_qsa_keep);
            k.n       = (int32_t) d.idim;
            k.a       = B(B_KRAW);
            k.kp      = (int32_t) d.kp;
            k.n_pools = st.n_pools;
            k.kv      = kv0;
            k.st      = pst;
            k.ka      = kraw_at(il);
            f.fb->fb(f.L, k);
            if (T > 8) {
                mm(L0.idx_q, B(B_CUR), d.E, T, B(B_QI), d.ih * d.idim);
            }
            norm(B(B_QI), d.idim, B(B_QI), d.idim, T * d.ih, d.idim, L0.idx_q_norm, 1, rope0, (int32_t) d.ih);
            const int64_t n_pool = kpool_pad((uint32_t) st.n_pools);
            n_top                = (int32_t) std::min<int64_t>(n_pool, hp.indexer_top_k / d.kp);
            if (n_top >= st.n_pools) {
                n_top = 0;
            } else {
                q4a_fb s  = fb0(q4fb_qsa_score);
                s.n       = (int32_t) d.ih;
                s.a       = B(B_QI);
                s.y       = B(B_SCORE);
                s.ldy     = (int32_t) n_pool;
                s.kp      = (int32_t) d.kp;
                s.n_pools = st.n_pools;
                s.alpha   = 1.0f / std::sqrt((float) d.idim);
                s.kv      = stg0 ? kv_staged(il, kv0, 0, npg0) : kv0;
                s.kv.hd   = (int32_t) d.idim;
                f.fb->fb(f.L, s);
                int32_t * dpick = f.dev_i32 + (int64_t) f.T_cap * d.k0;
                q4a_fb    tk    = fb0(q4fb_qsa_topk);
                tk.a            = B(B_SCORE);
                tk.lda          = (int32_t) n_pool;
                tk.out_i32      = dpick;
                tk.n_top        = n_top;
                tk.kp           = (int32_t) d.kp;
                tk.n_pools      = st.n_pools;
                f.fb->fb(f.L, tk);
                picked          = dpick;
            }
        }

        q4a_tp_xfer tx_pk{};
        if (picked != nullptr) {
            tx_pk.src[0] = picked;
            tx_pk.dst[0] = f.htp[1].picked;
            tx_pk.len[0] = (uint64_t) (T * n_top) * sizeof(int32_t);
            f.fb->tp_mb_send(0, tx_pk);
        }

        for (int k = 1; k >= 0; --k) {
            q4_fwd_htp &      X    = f.htp[(size_t) k];
            const q4w_layer & V    = (*X.views)[(size_t) il];
            const float *     in   = k == 1 ? f.sym_buf[B_CUR] : f.buf[B_CUR];
            const float *     rope = reinterpret_cast<const float *>(X.rec + st.off_rope);
            q4a_kv            kv{};
            kv.pages       = X.pages;
            kv.pages_host  = X.pages_host;
            kv.n_dev_pages = X.n_dev_pages;
            kv.page_bytes  = kl.page_bytes;
            kv.page_cells  = kl.page_cells;
            kv.page_tab    = X.page_tab;
            kv.max_pages   = f.max_pages;
            kv.k_off       = kl.k_off[(size_t) il];
            kv.v_off       = kl.v_off[(size_t) il];
            kv.kp_off      = 0;
            kv.kv_type     = kl.kv_type;
            kv.nkv         = (int32_t) nkvh;
            kv.hd          = (int32_t) hd;
            kv.n_ctx       = f.n_ctx;
            on_sym os(*this, X.dev);
            mm(V.wq, in, d.E, T, X.qf, 2 * nq);
            norm(X.qf, 2 * hd, X.q, hd, T * nh, hd, V.q_norm, 1, rope, (int32_t) nh);
            if (T <= 8) {
                mm_fused(in, d.E, T, {mm_job{&V.wk, X.k, nkv}, mm_job{&V.wv, X.v, nkv}});
            } else {
                mm(V.wk, in, d.E, T, X.k, nkv);
                mm(V.wv, in, d.E, T, X.v, nkv);
            }
            norm(X.k, hd, X.k, hd, T * nkvh, hd, V.k_norm, 1, rope, (int32_t) nkvh);
            q4a_fb w = fb0(q4fb_kv_write);
            w.n      = (int32_t) nkv;
            w.a      = X.k;
            w.b      = X.v;
            w.kv     = kv;
            f.fb->fb(f.L, w);
            const int32_t  npg = (int32_t) ((st.n0 + T + kl.page_cells - 1) / kl.page_cells);
            const uint64_t rb  = kv_region(kl, il);
            q4a_kv         kvs = kv;
            if (X.kv_stage != nullptr && f.kv_slot_has_host && (uint64_t) npg * rb <= X.kv_stage_bytes) {
                kvs = kv_staged(rb, kv, 0, npg, X.kv_stage, X.stage_tab);
            }
            if (k == 1 && picked != nullptr) {
                f.fb->tp_mb_recv(0, tx_pk);
            }
            q4a_fb a  = fb0(q4fb_attn);
            a.a       = X.q;
            a.lda     = (int32_t) hd;
            a.b       = X.qf + hd;
            a.ldb     = (int32_t) (2 * hd);
            a.y       = X.att;
            a.ldy     = (int32_t) hd;
            a.idx     = picked != nullptr ? (k == 1 ? X.picked : picked) : nullptr;
            a.n_top   = n_top;
            a.kp      = (int32_t) d.kp;
            a.n_pools = st.n_pools;
            a.nh      = (int32_t) nh;
            a.nkv     = (int32_t) nkvh;
            a.alpha   = 1.0f / std::sqrt((float) hd);
            a.kv      = kvs;
            f.fb->fb(f.L, a);
        }

        const uint64_t rb    = (uint64_t) nq * sizeof(float);
        const uint64_t op    = (uint64_t) nq_all * sizeof(float);
        const uint32_t bf16  = ((rb | op) & 31u) == 0u ? 1u : 0u;
        const uint64_t b_att = (uint64_t) (T * nq) * sizeof(float);
        if (bf16 != 0u) {
            q4a_tp_xchg_req xq{};
            xq.src[0]       = f.htp[0].att;
            xq.src[1]       = f.htp[1].att;
            xq.dst[0]       = f.buf[B_ATT] + nq;
            xq.dst[1]       = f.sym_buf[B_ATT];
            xq.local_dst[0] = f.buf[B_ATT];
            xq.local_dst[1] = f.sym_buf[B_ATT] + nq;
            xq.len          = b_att;
            xq.mode         = q4_tp_recv_rows;
            xq.n_runs       = 1u;
            xq.run_bytes    = rb;
            xq.run_stride   = 0u;
            xq.out_pitch    = op;
            f.fb->tp_mb_xchg(xq);
        } else {
            q4a_tp_xfer tx01{}, tx10{};
            tx01.src[0]     = f.htp[0].att;
            tx01.dst[0]     = f.sym_buf[B_ATT];
            tx01.len[0]     = b_att;
            tx01.mode       = q4_tp_recv_rows;
            tx01.n_runs     = 1u;
            tx01.run_bytes  = rb;
            tx01.run_stride = 0u;
            tx01.out_pitch  = op;
            tx01.bf16_0     = 0u;

            tx10            = tx01;
            tx10.src[0]     = f.htp[1].att;
            tx10.dst[0]     = f.buf[B_ATT] + nq;

            f.fb->tp_mb_send(1, tx10);
            f.fb->tp_mb_send(0, tx01);
            {
                on_sym s1(*this, 1);
                cols_put_local(f.htp[1].att, nq, f.sym_buf[B_ATT], nq_all, nq, 1, nq, 0, false);
            }
            cols_put_local(f.htp[0].att, nq, f.buf[B_ATT], nq_all, nq, 1, 0, 0, false);
            f.fb->tp_mb_recv(0, tx01);
            f.fb->tp_mb_recv(1, tx10);
        }

        {
            on_sym s1(*this, 1);
            mm(L1.wo, B(B_ATT), nq_all, T, B(B_BLK), d.E);
        }
        mm(L0.wo, B(B_ATT), nq_all, T, B(B_BLK), d.E);
    }

    void moe_sym(int il, const q4w_layer & L0, const q4w_layer & L1) {
        const int64_t ne        = d.ne;
        const int64_t k0        = d.k0;
        if (f.gpu_vram_picks != nullptr && f.moe_counts == nullptr) {
            *f.gpu_vram_picks += (uint64_t) T * (uint64_t) k0;
        }
        const int64_t nff       = hp.n_ff_exp[(size_t) il];
        const int64_t k_il      = std::min<int64_t>(k0, hp.n_expert_used[(size_t) il]);
        const bool    sh        = L0.down_sh.data != nullptr;
        const int64_t nsh       = sh ? L0.up_sh.n_out : 0;
        const int64_t nsh_half  = nsh / 2;
        q4_fwd_ep &   X         = f.ep[0];
        const q4w_layer & EL    = X.views->layers[(size_t) il];
        const bool    sh_split  = sh && L0.down_sh_lo.data != nullptr && EL.down_sh.data != nullptr &&
                                 EL.gate_sh.data != nullptr && EL.up_sh.data != nullptr && nsh_half <= k0 * nff;
        const int32_t tw        = T <= 8 ? 8 : (T <= 16 ? 16 : (T >= 64 ? 128 : 64));
        const int32_t n_slots   = (int32_t) (T * k0);
        const int32_t max_tiles = std::min<int32_t>(n_slots, (n_slots + tw - 1) / tw + (int32_t) ne);
        const int32_t  est_tiles = std::max<int32_t>(1, (std::min<int32_t>(n_slots, (int32_t) ne) + 1) / 2);
        const int64_t  cexp_off  = 3 * (f.T_cap * d.k0 + d.ne);
        const uint64_t b_cur     = (uint64_t) (T * d.E) * sizeof(float);
        const bool     use_xchg  = (b_cur & 31u) == 0u;
        const bool     fuse_swiglu =
            nff == 512 && L0.down_exps.fq != nullptr && L0.down_exps.fq->n_slices > 0 &&
            L0.down_exps.fq->slices[0].K == 512 && L0.down_exps.fq->slices[0].rot_in == 512 &&
            L0.down_exps.fq->in_perm == nullptr && EL.down_exps.fq != nullptr && EL.down_exps.fq->n_slices > 0 &&
            EL.down_exps.fq->slices[0].K == 512 && EL.down_exps.fq->slices[0].rot_in == 512 &&
            EL.down_exps.fq->in_perm == nullptr && f.fb->fitq_rot_a8_supported(0) && f.fb->fitq_rot_a8_supported(1);
        const bool moe_bf16 = (T >= 32 && fuse_swiglu && f.fast != 0u);
        const bool fuse_rtr_plan =
            T <= 8 && ne == 256 && hp.n_expert_groups <= 1 && k0 == 8 && f.fast != 0u &&
            f.fb->hc_fast_supported(0) && f.fb->hc_fast_supported(1);

        // 1. GPU 1: local router + shared expert half 1 (50/50 on both decode and prompt) + routed experts -> y_loc/B_BLK
        {
            on_sym          s1(*this, 1);
            const q4_launch L1q{1, q4_queue_compute};
            if (sh_split) {
                mm_fused(B(B_CUR), d.E, T,
                         {mm_job{&L1.gate_inp, B(B_RL), ne}, mm_job{&EL.gate_sh, B(B_SHGU), 2 * nsh_half},
                          mm_job{&EL.up_sh, B(B_SHGU) + nsh_half, 2 * nsh_half},
                          mm_job{&L1.shexp_gate_inp, B(B_SG), 1}});
            } else {
                mm(L1.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
            }
            q4a_router ra{};
            ra.logits       = B(B_RL);
            ra.ld           = (int32_t) ne;
            ra.sg_logit     = sh_split ? B(B_SG) : nullptr;
            ra.T            = (int32_t) T;
            ra.ne           = (int32_t) ne;
            ra.k0           = (int32_t) k0;
            ra.n_groups     = fuse_rtr_plan ? -1 : (int32_t) std::max<int64_t>(1, hp.n_expert_groups);
            ra.n_group_used = (int32_t) hp.n_group_used;
            ra.sel          = X.sel;
            ra.wts          = X.wts;
            ra.sg           = sh_split ? B(B_SG) : nullptr;
            ra.counts       = nullptr;
            ra.k_il         = (int32_t) k_il;
            f.fb->moe_router(L1q, ra);

            int32_t * g_tiles = X.grp;
            int32_t * g_cexp  = X.grp + cexp_off;
            q4a_moe_plan pl{};
            pl.sel      = X.sel;
            pl.dev_mask = X.dev_mask[(size_t) il];
            pl.tok_in   = X.tok_in;
            pl.cexp     = g_cexp;
            pl.slot_pos = X.slot_pos;
            pl.tiles    = g_tiles;
            pl.meta     = X.meta;
            pl.T        = (int32_t) T;
            pl.k0       = (int32_t) k0;
            pl.k_il     = (int32_t) k_il;
            pl.ne       = (int32_t) ne;
            pl.tw       = tw;
            f.fb->moe_plan(L1q, pl);

            if (sh_split) {
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh_half, B(B_SHGU) + nsh_half, 2 * nsh_half, B(B_SHACT), nsh_half,
                     T, nsh_half);
                mm(EL.down_sh, B(B_SHACT), nsh_half, T, B(B_SH), d.E);
            }

            q4a_fitq_moe_dyn gu{};
            gu.mm.w          = EL.gate_up_exps;
            gu.mm.x          = B(B_CUR);
            gu.mm.ldx        = (int32_t) d.E;
            gu.mm.y          = X.gu;
            gu.mm.ldy        = (int32_t) (2 * nff);
            gu.mm.T          = n_slots;
            gu.mm.tiles      = g_tiles;
            gu.mm.n_tiles    = max_tiles;
            gu.mm.col_expert = g_cexp;
            gu.mm.tile_max   = tw;
            gu.tok_in        = X.tok_in;
            gu.d_meta        = X.meta;
            gu.x_rows        = (int32_t) T;
            gu.max_tiles     = max_tiles;
            gu.est_tiles     = est_tiles;
            gu.bf16_out      = moe_bf16;
            f.fb->fitq_moe_dyn(L1q, gu);

            if (!fuse_swiglu) {
                f.fb->swiglu_dyn(L1q, X.gu, X.act, X.meta, (int32_t) nff, n_slots);
            }

            q4a_fitq_moe_dyn dn{};
            dn.mm.w          = EL.down_exps;
            dn.mm.x          = fuse_swiglu ? X.gu : X.act;
            dn.mm.ldx        = (int32_t) (fuse_swiglu ? (2 * nff) : nff);
            dn.mm.swiglu_in  = fuse_swiglu;
            dn.mm.y          = X.y;
            dn.mm.ldy        = (int32_t) d.E;
            dn.mm.T          = n_slots;
            dn.mm.tiles      = g_tiles;
            dn.mm.n_tiles    = max_tiles;
            dn.mm.col_expert = g_cexp;
            dn.mm.tile_max   = tw;
            dn.tok_in        = nullptr;
            dn.d_meta        = X.meta;
            dn.x_rows        = n_slots;
            dn.max_tiles     = max_tiles;
            dn.est_tiles     = est_tiles;
            dn.bf16_in       = moe_bf16;
            dn.bf16_out      = moe_bf16;
            f.fb->fitq_moe_dyn(L1q, dn);

            q4a_moe_accum ac{};
            ac.down      = X.y;
            ac.slot_pos  = X.slot_pos;
            ac.wts       = X.wts;
            ac.sh        = sh_split ? B(B_SH) : nullptr;
            ac.sg        = sh_split ? B(B_SG) : nullptr;
            ac.y         = use_xchg ? X.y_loc : B(B_BLK);
            ac.T         = (int32_t) T;
            ac.E         = (int32_t) d.E;
            ac.k0        = (int32_t) k0;
            ac.k_il      = (int32_t) k_il;
            ac.down_bf16 = moe_bf16 ? 1u : 0u;
            f.fb->moe_accum_local(L1q, ac);
        }

        // 2. GPU 0: local router + shared expert half 0 + routed experts -> B0(B_BLK)
        if (sh && sh_split) {
            q4_wdesc g0 = L0.gate_sh;
            q4_wdesc u0 = L0.up_sh;
            g0.n_out    = (int32_t) nsh_half;
            u0.n_out    = (int32_t) nsh_half;
            mm_fused(B(B_CUR), d.E, T,
                     {mm_job{&L0.gate_inp, B(B_RL), ne}, mm_job{&g0, B(B_SHGU), 2 * nsh_half},
                      mm_job{&u0, B(B_SHGU) + nsh_half, 2 * nsh_half},
                      mm_job{&L0.shexp_gate_inp, B(B_SG), 1}});
        } else if (T <= 8 && sh) {
            mm_fused(B(B_CUR), d.E, T, {mm_job{&L0.gate_inp, B(B_RL), ne}, mm_job{&L0.shexp_gate_inp, B(B_SG), 1}});
        } else {
            mm(L0.gate_inp, B(B_CUR), d.E, T, B(B_RL), ne);
            if (sh) {
                mm(L0.shexp_gate_inp, B(B_CUR), d.E, T, B(B_SG), 1);
            }
        }
        q4a_router ra0{};
        ra0.logits       = B(B_RL);
        ra0.ld           = (int32_t) ne;
        ra0.sg_logit     = sh ? B(B_SG) : nullptr;
        ra0.T            = (int32_t) T;
        ra0.ne           = (int32_t) ne;
        ra0.k0           = (int32_t) k0;
        ra0.n_groups     = fuse_rtr_plan ? -1 : (int32_t) std::max<int64_t>(1, hp.n_expert_groups);
        ra0.n_group_used = (int32_t) hp.n_group_used;
        ra0.sel          = f.dev_i32;
        ra0.wts          = f.dev_f32;
        ra0.sg           = sh ? B(B_SG) : nullptr;
        ra0.counts       = (f.moe_counts != nullptr && (size_t) il * f.moe_counts_ne + (size_t) ne <= f.moe_counts_n)
                               ? (f.moe_counts + (size_t) il * f.moe_counts_ne)
                               : nullptr;
        ra0.k_il         = (int32_t) k_il;
        f.fb->moe_router(f.L, ra0);

        int32_t * g_tiles0 = f.dev_grp;
        int32_t * g_cexp0  = f.dev_grp + cexp_off;
        q4a_moe_plan pl0{};
        pl0.sel      = f.dev_i32;
        pl0.dev_mask = f.moe_mask[(size_t) il];
        pl0.tok_in   = f.moe_tok_in;
        pl0.cexp     = g_cexp0;
        pl0.slot_pos = f.moe_slot_pos;
        pl0.tiles    = g_tiles0;
        pl0.meta     = f.moe_meta;
        pl0.T        = (int32_t) T;
        pl0.k0       = (int32_t) k0;
        pl0.k_il     = (int32_t) k_il;
        pl0.ne       = (int32_t) ne;
        pl0.tw       = tw;
        f.fb->moe_plan(f.L, pl0);

        if (sh) {
            if (sh_split) {
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh_half, B(B_SHGU) + nsh_half, 2 * nsh_half, B(B_SHACT), nsh_half,
                     T, nsh_half);
                mm(L0.down_sh_lo, B(B_SHACT), nsh_half, T, B(B_SH), d.E);
            } else {
                mm(L0.gate_sh, B(B_CUR), d.E, T, B(B_SHGU), 2 * nsh);
                mm(L0.up_sh, B(B_CUR), d.E, T, B(B_SHGU) + nsh, 2 * nsh);
                elem(q4_elem_swiglu, B(B_SHGU), 2 * nsh, B(B_SHGU) + nsh, 2 * nsh, B(B_SHACT), nsh, T, nsh);
                mm(L0.down_sh, B(B_SHACT), nsh, T, B(B_SH), d.E);
            }
        }

        q4a_fitq_moe_dyn gu0{};
        gu0.mm.w          = L0.gate_up_exps;
        gu0.mm.x          = B(B_CUR);
        gu0.mm.ldx        = (int32_t) d.E;
        gu0.mm.y          = B(B_GU);
        gu0.mm.ldy        = (int32_t) (2 * nff);
        gu0.mm.T          = n_slots;
        gu0.mm.tiles      = g_tiles0;
        gu0.mm.n_tiles    = max_tiles;
        gu0.mm.col_expert = g_cexp0;
        gu0.mm.tile_max   = tw;
        gu0.tok_in        = f.moe_tok_in;
        gu0.d_meta        = f.moe_meta;
        gu0.x_rows        = (int32_t) T;
        gu0.max_tiles     = max_tiles;
        gu0.est_tiles     = est_tiles;
        gu0.bf16_out      = moe_bf16;
        f.fb->fitq_moe_dyn(f.L, gu0);

        if (!fuse_swiglu) {
            f.fb->swiglu_dyn(f.L, B(B_GU), B(B_ACT), f.moe_meta, (int32_t) nff, n_slots);
        }

        q4a_fitq_moe_dyn dn0{};
        dn0.mm.w          = L0.down_exps;
        dn0.mm.x          = fuse_swiglu ? B(B_GU) : B(B_ACT);
        dn0.mm.ldx        = (int32_t) (fuse_swiglu ? (2 * nff) : nff);
        dn0.mm.swiglu_in  = fuse_swiglu;
        dn0.mm.y          = B(B_DOWN);
        dn0.mm.ldy        = (int32_t) d.E;
        dn0.mm.T          = n_slots;
        dn0.mm.tiles      = g_tiles0;
        dn0.mm.n_tiles    = max_tiles;
        dn0.mm.col_expert = g_cexp0;
        dn0.mm.tile_max   = tw;
        dn0.tok_in        = nullptr;
        dn0.d_meta        = f.moe_meta;
        dn0.x_rows        = n_slots;
        dn0.max_tiles     = max_tiles;
        dn0.est_tiles     = est_tiles;
        dn0.bf16_in       = moe_bf16;
        dn0.bf16_out      = moe_bf16;
        f.fb->fitq_moe_dyn(f.L, dn0);

        q4a_moe_accum ac0{};
        ac0.down      = B(B_DOWN);
        ac0.slot_pos  = f.moe_slot_pos;
        ac0.wts       = f.dev_f32;
        ac0.sh        = sh ? B(B_SH) : nullptr;
        ac0.sg        = sh ? B(B_SG) : nullptr;
        ac0.y         = use_xchg ? X.y0 : B(B_BLK);
        ac0.T         = (int32_t) T;
        ac0.E         = (int32_t) d.E;
        ac0.k0        = (int32_t) k0;
        ac0.k_il      = (int32_t) k_il;
        ac0.down_bf16 = moe_bf16 ? 1u : 0u;
        f.fb->moe_accum_local(f.L, ac0);

        // 3. Full-duplex commutative all-reduce: both GPUs get exact bf16(y0) + bf16(y1) -> bit-identical B_RES!
        if (use_xchg) {
            q4a_tp_xchg_req xq{};
            xq.src[0] = X.y0;
            xq.src[1] = X.y_loc;
            xq.dst[0] = f.buf[B_BLK];
            xq.dst[1] = f.sym_buf[B_BLK];
            xq.len    = b_cur;
            xq.mode   = q4_tp_recv_add_f32;
            f.fb->tp_mb_xchg(xq);
        } else {
            q4a_tp_xfer tx01{}, tx10{};
            tx01.src[0] = f.buf[B_BLK];
            tx01.dst[0] = f.sym_buf[B_BLK];
            tx01.len[0] = b_cur;
            tx01.mode   = q4_tp_recv_add_f32;
            tx01.bf16_0 = 0u;

            tx10.src[0] = f.sym_buf[B_BLK];
            tx10.dst[0] = f.buf[B_BLK];
            tx10.len[0] = b_cur;
            tx10.mode   = q4_tp_recv_add_f32;
            tx10.bf16_0 = 0u;

            f.fb->tp_mb_send(1, tx10);
            f.fb->tp_mb_send(0, tx01);
            f.fb->tp_mb_recv(0, tx01);
            f.fb->tp_mb_recv(1, tx10);
        }
    }

    void run_sym_tp2() {
        const q4w_views & V0 = f.plan->dev;
        const q4w_views & V1 = *f.sym_views;
        {
            on_sym s1(*this, 1);
            q4a_fb e = fb0(q4fb_embed);
            e.n      = (int32_t) d.E;
            e.a      = reinterpret_cast<const float *>(f.htp[1].rec + st.off_embd);
            e.y      = B(B_RES);
            f.fb->fb(f.L, e);
        }
        {
            q4a_fb e = fb0(q4fb_embed);
            e.n      = (int32_t) d.E;
            e.a      = reinterpret_cast<const float *>(f.rec + st.off_embd);
            e.y      = B(B_RES);
            f.fb->fb(f.L, e);
        }
        auto combine_into_hc = [&](const q4w_vec & nw, const q4_wdesc & dn, const q4_wdesc & up, const q4_wdesc & inj,
                                   const q4_wdesc & di, bool & norm_done, bool & inj_done) {
            const bool inj_here = inj.data != nullptr;
            const bool pp_fuse  = can_hc_bf16_fast(T, dn, up, inj, di, inj_here);
            const bool dec_fuse = !pp_fuse && can_hc_dec_fuse(T, dn, inj, di, inj_here);
            if (pp_fuse || dec_fuse) {
                q4a_norm na{};
                na.x        = B(B_RES);
                na.ldx      = (int32_t) d.E;
                na.y        = B(B_XN);
                na.ldy      = (int32_t) d.E;
                na.rows     = (int32_t) (T * d.hc);
                na.n        = (int32_t) d.E;
                na.eps      = hp.f_norm_rms_eps;
                na.w        = nw.data;
                na.w_groups = groups_of(nw);
                const int32_t out_mode =
                    dec_fuse
                        ? (can_hc_i8_dec(T, dn, up, inj, di, inj_here) ? 1 : 2)
                        : ((dn.type == q4::T_I8G128 && up.type == q4::T_I8G128 && d.E == 2048 && d.hc == 4) ? 1 : 0);
                const bool fuse_i = (!dec_fuse || out_mode != 1 || inj.type != q4::T_I8G128) && inj_here &&
                                    inj.n_out == 4;
                f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc,
                                           fuse_i ? &inj : nullptr, fuse_i ? B(B_INJ) : nullptr,
                                           1.0f / (float) d.hc, out_mode);
                norm_done = true;
                inj_done  = fuse_i;
            } else {
                hc_combine();
                norm_done = false;
                inj_done  = false;
            }
        };
        bool attn_norm_done = false;
        bool attn_inj_done  = false;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const q4w_layer & L0 = V0.layers[il];
            const q4w_layer & L1 = V1.layers[il];
            if (L0.ple) {
                {
                    on_sym s1(*this, 1);
                    ple(L1);
                }
                ple(L0);
            }
            {
                on_sym s1(*this, 1);
                hc_mix(B(B_RES), T, L1.hc_attn_norm, L1.hc_attn_down, L1.hc_attn_up, L1.hc_attn_inj, L1.hc_attn_di,
                       L1.hc_attn_n_lo, B(B_CUR), B(B_INJ), attn_norm_done, attn_inj_done);
            }
            hc_mix(B(B_RES), T, L0.hc_attn_norm, L0.hc_attn_down, L0.hc_attn_up, L0.hc_attn_inj, L0.hc_attn_di,
                   L0.hc_attn_n_lo, B(B_CUR), B(B_INJ), attn_norm_done, attn_inj_done);
            attn_norm_done = false;
            attn_inj_done  = false;
            if (L0.recr) {
                gdn_sym((int) il, L0, L1);
            } else {
                attn_sym((int) il, L0, L1);
            }
            {
                on_sym s1(*this, 1);
                bool   fn = false, fi = false;
                combine_into_hc(L1.hc_ffn_norm, L1.hc_ffn_down, L1.hc_ffn_up, L1.hc_ffn_inj, L1.hc_ffn_di, fn, fi);
                hc_mix(B(B_RES), T, L1.hc_ffn_norm, L1.hc_ffn_down, L1.hc_ffn_up, L1.hc_ffn_inj, L1.hc_ffn_di,
                       L1.hc_ffn_n_lo, B(B_CUR), B(B_INJ), fn, fi);
            }
            {
                bool fn = false, fi = false;
                combine_into_hc(L0.hc_ffn_norm, L0.hc_ffn_down, L0.hc_ffn_up, L0.hc_ffn_inj, L0.hc_ffn_di, fn, fi);
                hc_mix(B(B_RES), T, L0.hc_ffn_norm, L0.hc_ffn_down, L0.hc_ffn_up, L0.hc_ffn_inj, L0.hc_ffn_di,
                       L0.hc_ffn_n_lo, B(B_CUR), B(B_INJ), fn, fi);
            }
            moe_sym((int) il, L0, L1);
            if (il + 1 < hp.n_layer && !V0.layers[il + 1].ple) {
                const q4w_layer & N0 = V0.layers[il + 1];
                const q4w_layer & N1 = V1.layers[il + 1];
                {
                    on_sym s1(*this, 1);
                    bool   an1 = false, ai1 = false;
                    combine_into_hc(N1.hc_attn_norm, N1.hc_attn_down, N1.hc_attn_up, N1.hc_attn_inj, N1.hc_attn_di,
                                    an1, ai1);
                }
                combine_into_hc(N0.hc_attn_norm, N0.hc_attn_down, N0.hc_attn_up, N0.hc_attn_inj, N0.hc_attn_di,
                                attn_norm_done, attn_inj_done);
            } else {
                {
                    on_sym s1(*this, 1);
                    hc_combine();
                }
                hc_combine();
            }
        }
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
            if (f.spec_snap_on && f.spec_snap_last_h != nullptr && T > 1 && T <= f.spec_snap_max) {
                f.ops->copy(f.L, f.spec_snap_last_h, B(B_RES), (size_t) ((T - 1) * d.D) * sizeof(float));
            }
            f.ops->copy(f.L, last_h, B(B_RES) + (T - 1) * d.D, (size_t) d.D * sizeof(float));
        }
        if (st.n_out > 0) {
            const int64_t r0 = T - st.n_out;
            if (V0.output.tp != nullptr && V0.output.tp->n_parts == 2 && V0.output.tp->parts[0].dev == 0 &&
                V0.output.tp->parts[1].dev == 1 && V1.head_down.data != nullptr && V1.head_up.data != nullptr) {
                const q4_tp_split & S  = *V0.output.tp;
                const q4_tp_part &  P1 = S.parts[1];
                const q4_fwd_tp &   X1 = f.tp.at(1);
                const q4_launch     L1{1, q4_queue_compute};
                {
                    on_sym s1(*this, 1);
                    hc_mix(B(B_RES) + r0 * d.D, st.n_out, V1.head_norm, V1.head_down, V1.head_up, q4_wdesc{},
                           q4_wdesc{}, 0, B(B_CUR), nullptr);
                    mm_on(L1, P1.w, B(B_CUR), d.E, st.n_out, X1.y, P1.rows);
                }
                if (f.argmax_only && f.argmax_tp2 && f.argmax_out[0] != nullptr && f.argmax_out[1] != nullptr &&
                    f.fb->argmax_supported(0) && f.fb->argmax_supported(1)) {
                    f.fb->argmax_rows(L1, X1.y, st.n_out, P1.rows, P1.rows, P1.row0, f.argmax_out[1]);
                    q4a_tp_xfer tx1{};
                    tx1.src[0] = f.argmax_out[1];
                    tx1.dst[0] = f.argmax_out[0] + st.n_out;
                    tx1.len[0] = (uint64_t) st.n_out * sizeof(q4a_argmax);
                    f.fb->tp_mb_send(1, tx1);
                    hc_mix(B(B_RES) + r0 * d.D, st.n_out, V0.head_norm, V0.head_down, V0.head_up, q4_wdesc{},
                           q4_wdesc{}, 0, B(B_CUR), nullptr);
                    mm_on(f.L, S.parts[0].w, B(B_CUR), d.E, st.n_out, f.logits, S.parts[0].rows);
                    f.fb->argmax_rows(f.L, f.logits, st.n_out, S.parts[0].rows, S.parts[0].rows, 0, f.argmax_out[0]);
                    f.fb->tp_mb_recv(1, tx1);
                } else {
                    const uint64_t b_out = (uint64_t) st.n_out * (uint64_t) P1.rows * sizeof(float);
                    if (b_out <= f.tp_mb_slot) {
                        q4a_tp_xfer tx1{};
                        tx1.src[0]     = X1.y;
                        tx1.dst[0]     = f.logits + P1.row0;
                        tx1.len[0]     = b_out;
                        tx1.mode       = q4_tp_recv_rows;
                        tx1.n_runs     = 1u;
                        tx1.run_bytes  = (uint64_t) P1.rows * sizeof(float);
                        tx1.run_stride = 0u;
                        tx1.out_pitch  = (uint64_t) hp.n_vocab * sizeof(float);
                        f.fb->tp_mb_send(1, tx1);
                        hc_mix(B(B_RES) + r0 * d.D, st.n_out, V0.head_norm, V0.head_down, V0.head_up, q4_wdesc{},
                               q4_wdesc{}, 0, B(B_CUR), nullptr);
                        mm_on(f.L, S.parts[0].w, B(B_CUR), d.E, st.n_out, f.logits, hp.n_vocab);
                        f.fb->tp_mb_recv(1, tx1);
                    } else {
                        hc_mix(B(B_RES) + r0 * d.D, st.n_out, V0.head_norm, V0.head_down, V0.head_up, q4_wdesc{},
                               q4_wdesc{}, 0, B(B_CUR), nullptr);
                        mm_on(f.L, S.parts[0].w, B(B_CUR), d.E, st.n_out, f.logits, hp.n_vocab);
                        f.ops->copy_peer(0, X1.back, 1, X1.y, (size_t) b_out);
                        q4a_fb c = fb0(q4fb_cols_put);
                        c.T      = (int32_t) st.n_out;
                        c.n      = P1.rows;
                        c.a      = X1.back;
                        c.y      = f.logits;
                        c.ldy    = (int32_t) hp.n_vocab;
                        c.k0     = P1.row0;
                        f.fb->fb(f.L, c);
                    }
                    if (f.argmax_only && f.argmax_out[0] != nullptr && f.fb->argmax_supported(f.L.dev)) {
                        f.fb->argmax_rows(f.L, f.logits, st.n_out, (int32_t) hp.n_vocab, (int32_t) hp.n_vocab, 0,
                                          f.argmax_out[0]);
                    }
                }
            } else {
                hc_mix(B(B_RES) + r0 * d.D, st.n_out, V0.head_norm, V0.head_down, V0.head_up, q4_wdesc{}, q4_wdesc{}, 0,
                       B(B_CUR), nullptr);
                mm(V0.output, B(B_CUR), d.E, st.n_out, f.logits, hp.n_vocab);
                if (f.argmax_only && f.argmax_out[0] != nullptr && f.fb->argmax_supported(0)) {
                    f.fb->argmax_rows(f.L, f.logits, st.n_out, (int32_t) hp.n_vocab, (int32_t) hp.n_vocab, 0,
                                      f.argmax_out[0]);
                }
            }
        }
        if (f.mtp) {
            mtp_block(B(B_HIN), nullptr);
        }
    }

    void run() {
        const q4w_views & V = f.plan->dev;
        // the prompt-sized GEMMs' fast bodies (4.3): the batched prompt switch, like the MoE's (4.7), and never in a
        // repeatable run (--repeatable keeps the canonical path)
        f.fb->set_prompt_fast(prefill_on(f) && f.fast != 0);
        // the input rows come in the record: host-decoded token rows, or embedding rows (a picture's, with their
        // positions); the trunk reads both alike
        if (!(st.flags & (q4_step_tok_rows | q4_step_embd))) {
            throw error("GPU backend: the token rows must come in the step record (the device table is not built)");
        }
        if (batch == nullptr && can_run_sym_tp2()) {
            run_sym_tp2();
            return;
        }
        // Per-layer static CUDA graphs for hybrid CPU+GPU decode (T <= 8): collapses ~1,000+ eager static launches per
        // step (embed, PLE, HC, GDN/Attn, router+shared-up, head, lm_head, MTP Layer 40) into 41 graph launches while
        // keeping dynamic routed MoE and concurrent CPU execution outside capture.
        if (batch == nullptr && f.layer_graphs != nullptr && f.layer_graphs->pre != nullptr &&
            f.layer_graphs->tail != nullptr && T <= 8 && f.fast && f.cpu_lane && !f.ablate && !f.steer[0].on && !f.steer[1].on &&
            f.tap_layers.empty()) {
            q4_layer_graphs & lg       = *f.layer_graphs;
            auto &            pre_vec  = *lg.pre;
            const bool        cap_pre  = lg.capture_pre;
            const bool        cap_tail = lg.capture_tail;
            if (cap_pre) {
                pre_vec.assign(hp.n_layer, -1);
            }
            const size_t n_rl    = (size_t) (T * d.ne);
            const bool   use_sig = f.pre_flag_h != nullptr && f.pre_flag_d != nullptr &&
                                   f.fb->host_signal_supported(f.L.dev) && f.pin != nullptr &&
                                   n_rl * sizeof(float) <= f.pin_probs;
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                const q4w_layer & L   = V.layers[il];
                const bool        sh  = L.down_sh.data != nullptr;
                const int64_t     nsh = sh ? L.up_sh.n_out : 0;
                const bool want_pre_xq = f.moe_xq_cur != nullptr && f.fb->fitq_rot_a8_supported(f.L.dev) &&
                                         L.gate_up_exps.fq != nullptr && L.gate_up_exps.fq->repacked &&
                                         L.gate_up_exps.fq->n_signs <= 1 && L.gate_up_exps.fq->n_slices > 0 &&
                                         L.gate_up_exps.fq->slices[0].K == d.E;
                if (cap_pre) {
                    f.ops->graph_begin(f.L);
                    if (il == 0) {
                        q4a_fb e = fb0(q4fb_embed);
                        e.n      = (int32_t) d.E;
                        e.a      = reinterpret_cast<const float *>(f.rec + st.off_embd);
                        e.y      = B(B_RES);
                        f.fb->fb(f.L, e);
                        if (f.cell_pos != nullptr) {
                            cell_pos();
                        }
                        if (L.ple) {
                            ple(L);
                        }
                        hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
                               L.hc_attn_n_lo, B(B_CUR), B(B_INJ));
                    } else if (!L.ple && can_hc_dec_fuse(T, L.hc_attn_down, L.hc_attn_inj, L.hc_attn_di,
                                                         L.hc_attn_inj.data != nullptr)) {
                        q4a_norm na{};
                        na.x        = B(B_RES);
                        na.ldx      = (int32_t) d.E;
                        na.y        = B(B_XN);
                        na.ldy      = (int32_t) d.E;
                        na.rows     = (int32_t) (T * d.hc);
                        na.n        = (int32_t) d.E;
                        na.eps      = hp.f_norm_rms_eps;
                        na.w        = L.hc_attn_norm.data;
                        na.w_groups = groups_of(L.hc_attn_norm);
                        const int32_t out_mode = can_hc_i8_dec(T, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj,
                                                               L.hc_attn_di, L.hc_attn_inj.data != nullptr)
                                                     ? 1
                                                     : 2;
                        const bool    fuse_i   = (out_mode != 1 || L.hc_attn_inj.type != q4::T_I8G128) &&
                                                 L.hc_attn_inj.data != nullptr && L.hc_attn_inj.n_out == 4;
                        f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc,
                                                   fuse_i ? &L.hc_attn_inj : nullptr, fuse_i ? B(B_INJ) : nullptr,
                                                   1.0f / (float) d.hc, out_mode);
                        hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
                               L.hc_attn_n_lo, B(B_CUR), B(B_INJ), true, fuse_i);
                    } else {
                        hc_combine();
                        if (L.ple) {
                            ple(L);
                        }
                        hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
                               L.hc_attn_n_lo, B(B_CUR), B(B_INJ));
                    }
                    if (L.recr) {
                        gdn((int) il, L);
                    } else {
                        attn((int) il, L);
                    }
                    if (can_hc_dec_fuse(T, L.hc_ffn_down, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_inj.data != nullptr)) {
                        q4a_norm na{};
                        na.x        = B(B_RES);
                        na.ldx      = (int32_t) d.E;
                        na.y        = B(B_XN);
                        na.ldy      = (int32_t) d.E;
                        na.rows     = (int32_t) (T * d.hc);
                        na.n        = (int32_t) d.E;
                        na.eps      = hp.f_norm_rms_eps;
                        na.w        = L.hc_ffn_norm.data;
                        na.w_groups = groups_of(L.hc_ffn_norm);
                        const int32_t out_mode = can_hc_i8_dec(T, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj,
                                                               L.hc_ffn_di, L.hc_ffn_inj.data != nullptr)
                                                     ? 1
                                                     : 2;
                        const bool    fuse_i   = (out_mode != 1 || L.hc_ffn_inj.type != q4::T_I8G128) &&
                                                 L.hc_ffn_inj.data != nullptr && L.hc_ffn_inj.n_out == 4;
                        f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc,
                                                   fuse_i ? &L.hc_ffn_inj : nullptr, fuse_i ? B(B_INJ) : nullptr,
                                                   1.0f / (float) d.hc, out_mode);
                        hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di,
                               L.hc_ffn_n_lo, B(B_CUR), B(B_INJ), true, fuse_i);
                    } else {
                        hc_combine();
                        hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di,
                               L.hc_ffn_n_lo, B(B_CUR), B(B_INJ));
                    }
                    const bool fuse_sg_sig = sh && f.fast && L.shexp_gate_inp.type == q4::T_I8G128;
                    mm_fused(B(B_CUR), d.E, T,
                             {mm_job{&L.gate_inp, B(B_RL), d.ne}, mm_job{sh ? &L.gate_sh : &k_none_, B(B_SHGU), 2 * nsh},
                              mm_job{sh ? &L.up_sh : &k_none_, B(B_SHGU) + nsh, 2 * nsh},
                              mm_job{sh ? &L.shexp_gate_inp : &k_none_, B(B_SG), 1,
                                     fuse_sg_sig ? q4_epi_sigmoid : q4_epi_none}});
                    f.ops->copy(f.L, f.pin, B(B_RL), n_rl * sizeof(float));
                    f.ops->copy(f.L, f.lane_h_cur, B(B_CUR), (size_t) (T * d.E) * sizeof(float));
                    if (use_sig) {
                        // Signal host immediately once B_RL and B_CUR have landed in host RAM, so host top-k routing,
                        // CPU lane start, and moe_pack upload overlap completely with shared-expert + rot_a8 inside g_pre.
                        f.fb->host_signal(f.L, f.pre_flag_d, 1u);
                        if (sh) {
                            down_sh_swiglu(L, nsh);
                            if (!fuse_sg_sig) {
                                elem(q4_elem_sigmoid, B(B_SG), 1, nullptr, 0, B(B_SG), 1, T, 1);
                            }
                        }
                    }
                    if (want_pre_xq) {
                        f.fb->fitq_rot_a8(f.L, L.gate_up_exps, B(B_CUR), (int32_t) d.E, (int32_t) T, f.moe_xq_cur);
                    }
                    pre_vec[il] = f.ops->graph_end(f.L);
                }
                if (use_sig) {
                    __atomic_store_n(f.pre_flag_h, 0u, __ATOMIC_RELEASE);
                    f.ops->graph_launch(f.L, pre_vec[il]);
                    moe((int) il, L, -2, want_pre_xq);
                } else {
                    const bool fuse_sg_sig = sh && f.fast && L.shexp_gate_inp.type == q4::T_I8G128;
                    f.ops->graph_launch(f.L, pre_vec[il]);
                    const int ev_rl = f.ops->event_record(f.L);
                    if (sh) {
                        down_sh_swiglu(L, nsh);
                        if (!fuse_sg_sig) {
                            elem(q4_elem_sigmoid, B(B_SG), 1, nullptr, 0, B(B_SG), 1, T, 1);
                        }
                    }
                    moe((int) il, L, ev_rl, want_pre_xq);
                }
            }
            if (cap_tail) {
                f.ops->graph_begin(f.L);
                hc_combine();
                uint8_t * last_h = f.sl->last_h != q4_none
                                       ? f.state + (uint64_t) st.slot * f.sl->slot_bytes + f.sl->last_h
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
                    if (f.spec_snap_on && f.spec_snap_last_h != nullptr && T > 1 && T <= f.spec_snap_max) {
                        f.ops->copy(f.L, f.spec_snap_last_h, B(B_RES), (size_t) ((T - 1) * d.D) * sizeof(float));
                    }
                    f.ops->copy(f.L, last_h, B(B_RES) + (T - 1) * d.D, (size_t) d.D * sizeof(float));
                    if (f.win != nullptr && (st.flags & q4_step_window) != 0 && T > 1) {
                        for (int64_t t = 0; t + 1 < T; ++t) {
                            f.ops->copy(f.L, f.win + (uint64_t) t * f.sl->slot_bytes + f.sl->last_h,
                                        B(B_RES) + t * d.D, (size_t) d.D * sizeof(float));
                        }
                    }
                }
                if (st.n_out > 0) {
                    const int64_t r0 = T - st.n_out;
                    hc_mix(B(B_RES) + r0 * d.D, st.n_out, V.head_norm, V.head_down, V.head_up, q4_wdesc{}, q4_wdesc{},
                           0, B(B_CUR), nullptr);
                    mmc(q4fast_head, V.output, B(B_CUR), d.E, st.n_out, f.logits, hp.n_vocab);
                    if (f.argmax_only && f.argmax_out[0] != nullptr && f.fb->argmax_supported(f.L.dev)) {
                        f.fb->argmax_rows(f.L, f.logits, st.n_out, (int32_t) hp.n_vocab, (int32_t) hp.n_vocab, 0,
                                          f.argmax_out[0]);
                    }
                }
                if (f.mtp) {
                    mtp_block(B(B_HIN), nullptr);
                }
                *lg.tail = f.ops->graph_end(f.L);
            }
            f.ops->graph_launch(f.L, *lg.tail);
            return;
        }
        const uint32_t il0 = (uint32_t) std::max<int32_t>(0, f.stage_il0);
        const uint32_t il1 =
            (f.stage_il1 >= 0 && (uint32_t) f.stage_il1 <= hp.n_layer) ? (uint32_t) f.stage_il1 : hp.n_layer;
        if (batch == nullptr && !(st.flags & q4_step_repeatable)) {
            stage_pipe.init(f, hp, T);
        }
        if (f.stage_first) {
            q4a_fb e = fb0(q4fb_embed);
            e.n      = (int32_t) d.E;
            e.a      = reinterpret_cast<const float *>(f.rec + st.off_embd);
            e.y      = B(B_RES);
            f.fb->fb(f.L, e);
        }
        if (batch == nullptr && f.cell_pos != nullptr) {
            cell_pos();
        }
        capturing                 = f.ablate && q4::ablate_capture_on();
        cap_res                   = capturing && q4::ablate_capture_res();
        const bool can_fuse_comb  = (batch == nullptr && !f.ablate && !f.steer[0].on && !f.steer[1].on && f.tap_layers.empty());
        uint32_t   res_bf16_start = il0;
        for (uint32_t il = il0 + 1; il < il1; ++il) {
            if (V.layers[il].ple) {
                res_bf16_start = il;
            }
        }
        bool res_bf16 = can_fuse_comb && f.fast && T >= 64 && f.fb != nullptr &&
                        f.fb->hc_fast_supported(f.L.dev) && d.E == 2048 && d.hc == 4 &&
                        res_bf16_start + 1 < il1;
        for (uint32_t il = res_bf16_start; res_bf16 && il < il1; ++il) {
            const q4w_layer & L  = V.layers[il];
            const bool        fi = L.hc_ffn_inj.data != nullptr;
            if (!can_hc_bf16_fast(T, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, fi) ||
                L.hc_ffn_down.type != q4::T_I8G128 || L.hc_ffn_up.type != q4::T_I8G128) {
                res_bf16 = false;
                break;
            }
            if (il > res_bf16_start) {
                const bool ai = L.hc_attn_inj.data != nullptr;
                if (!can_hc_bf16_fast(T, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di, ai) ||
                    L.hc_attn_down.type != q4::T_I8G128 || L.hc_attn_up.type != q4::T_I8G128) {
                    res_bf16 = false;
                    break;
                }
            }
        }
        bool       attn_norm_done = false;
        bool       attn_inj_done  = false;
        for (uint32_t il = il0; il < il1; ++il) {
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
            ablate_res();  // (capture, res mode: the residual the attention mixer reads)
            hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
                   L.hc_attn_n_lo, B(B_CUR), B(B_INJ), attn_norm_done, attn_inj_done);
            attn_norm_done = false;
            attn_inj_done  = false;
            if (L.recr) {
                gdn((int) il, L);
            } else {
                attn((int) il, L);
            }
            ablate_write(il);                      // the refusal direction out of the attention/GDN write
            steer(1, (int) il, B(B_BLK), T, d.E);  // legacy steer hook (no-op when routed via f.ablate)
            const bool ffn_inj_here = L.hc_ffn_inj.data != nullptr;
            const bool ffn_pp_fuse =
                can_fuse_comb &&
                can_hc_bf16_fast(T, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, ffn_inj_here);
            const bool ffn_dec_fuse =
                can_fuse_comb && !ffn_pp_fuse &&
                can_hc_dec_fuse(T, L.hc_ffn_down, L.hc_ffn_inj, L.hc_ffn_di, ffn_inj_here);
            if (ffn_pp_fuse || ffn_dec_fuse) {
                q4a_norm na{};
                na.x        = B(B_RES);
                na.ldx      = (int32_t) d.E;
                na.y        = B(B_XN);
                na.ldy      = (int32_t) d.E;
                na.rows     = (int32_t) (T * d.hc);
                na.n        = (int32_t) d.E;
                na.eps      = hp.f_norm_rms_eps;
                na.w        = L.hc_ffn_norm.data;
                na.w_groups = groups_of(L.hc_ffn_norm);
                const int32_t out_mode =
                    ffn_dec_fuse
                        ? (can_hc_i8_dec(T, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, ffn_inj_here) ? 1 : 2)
                        : ((L.hc_ffn_down.type == q4::T_I8G128 && L.hc_ffn_up.type == q4::T_I8G128 &&
                            d.E == 2048 && d.hc == 4)
                               ? 1
                               : 0);
                const bool fuse_i = (!ffn_dec_fuse || out_mode != 1 || L.hc_ffn_inj.type != q4::T_I8G128) &&
                                    ffn_inj_here && L.hc_ffn_inj.n_out == 4;
                const int32_t rm  = (res_bf16 && il >= res_bf16_start) ? ((il == res_bf16_start) ? 8 : 16) : 0;
                f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc,
                                           fuse_i ? &L.hc_ffn_inj : nullptr, fuse_i ? B(B_INJ) : nullptr,
                                           1.0f / (float) d.hc, out_mode | rm);
                hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di,
                       L.hc_ffn_n_lo, B(B_CUR), B(B_INJ), true, fuse_i);
            } else {
                const bool fuse_ffn = !can_hc_bf16_fast(T, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, ffn_inj_here) &&
                                      !can_hc_i8_dec(T, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, ffn_inj_here);
                if (fuse_ffn) {
                    hc_combine_norm(L.hc_ffn_norm);
                } else {
                    hc_combine();
                }
                ablate_res();  // (capture, res mode: the residual the FFN mixer reads)
                hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di,
                       L.hc_ffn_n_lo, B(B_CUR), B(B_INJ), fuse_ffn);
            }
            moe((int) il, L);
            ablate_write(il);                      // the MoE write
            steer(1, (int) il, B(B_BLK), T, d.E);  // ... and legacy steer hook
            if (can_fuse_comb && il + 1 < il1 && !V.layers[il + 1].ple) {
                const q4w_layer & N       = V.layers[il + 1];
                const bool        nxt_inj = N.hc_attn_inj.data != nullptr;
                const bool        nxt_pp =
                    can_hc_bf16_fast(T, N.hc_attn_down, N.hc_attn_up, N.hc_attn_inj, N.hc_attn_di, nxt_inj);
                const bool nxt_dec =
                    !nxt_pp && can_hc_dec_fuse(T, N.hc_attn_down, N.hc_attn_inj, N.hc_attn_di, nxt_inj);
                if (nxt_pp || nxt_dec) {
                    q4a_norm na{};
                    na.x        = B(B_RES);
                    na.ldx      = (int32_t) d.E;
                    na.y        = B(B_XN);
                    na.ldy      = (int32_t) d.E;
                    na.rows     = (int32_t) (T * d.hc);
                    na.n        = (int32_t) d.E;
                    na.eps      = hp.f_norm_rms_eps;
                    na.w        = N.hc_attn_norm.data;
                    na.w_groups = groups_of(N.hc_attn_norm);
                    const int32_t out_mode =
                        nxt_dec
                            ? (can_hc_i8_dec(T, N.hc_attn_down, N.hc_attn_up, N.hc_attn_inj, N.hc_attn_di, nxt_inj) ? 1
                                                                                                                    : 2)
                            : ((N.hc_attn_down.type == q4::T_I8G128 && N.hc_attn_up.type == q4::T_I8G128 &&
                                d.E == 2048 && d.hc == 4)
                                   ? 1
                                   : 0);
                    const bool fuse_i = (!nxt_dec || out_mode != 1 || N.hc_attn_inj.type != q4::T_I8G128) &&
                                        nxt_inj && N.hc_attn_inj.n_out == 4;
                    const int32_t rm  = (res_bf16 && il >= res_bf16_start) ? 16 : 0;
                    f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc,
                                               fuse_i ? &N.hc_attn_inj : nullptr, fuse_i ? B(B_INJ) : nullptr,
                                               1.0f / (float) d.hc, out_mode | rm);
                    attn_norm_done = true;
                    attn_inj_done  = fuse_i;
                } else if (!can_hc_i8_dec(T, N.hc_attn_down, N.hc_attn_up, N.hc_attn_inj, N.hc_attn_di, nxt_inj)) {
                    hc_combine_norm(N.hc_attn_norm);
                    attn_norm_done = true;
                } else {
                    hc_combine();
                }
            } else if (res_bf16 && il + 1 == il1) {
                q4a_norm na{};
                na.x        = B(B_RES);
                na.ldx      = (int32_t) d.E;
                na.y        = B(B_XN);
                na.ldy      = (int32_t) d.E;
                na.rows     = (int32_t) (T * d.hc);
                na.n        = (int32_t) d.E;
                na.eps      = hp.f_norm_rms_eps;
                na.w        = nullptr;
                na.w_groups = 1;
                f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc, nullptr, nullptr,
                                           0.0f, 1 | 24);
            } else {
                hc_combine();
            }
            steer(0, (int) il, B(B_RES), T * d.hc, d.E);  // the control vector on every residual stream
        }
        stage_pipe.finish();
        if (!f.stage_last) {
            return;
        }
        // last_h: the residual of the last input (the MTP block's h); with MTP the block's h rows first: the
        // slot's last_h before this step, then the residuals of inputs 0 .. T-2 (q4_ref.cpp forward, draft-mtp)
        if (batch != nullptr) {
            if (f.sl->last_h != q4_none) {
                for (int32_t b = 0; b < n_batch; ++b) {
                    uint8_t * lh = f.state + (uint64_t) batch[b].slot * f.sl->slot_bytes + f.sl->last_h;
                    if (f.mtp) {
                        f.ops->copy(f.L, B(B_HIN) + (int64_t) b * d.D, lh, (size_t) d.D * sizeof(float));
                    }
                    f.ops->copy(f.L, lh, B(B_RES) + (int64_t) b * d.D, (size_t) d.D * sizeof(float));
                }
            } else if (f.mtp) {
                throw error("GPU backend: the MTP block needs the slot's last_h");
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
                if (f.spec_snap_on && f.spec_snap_last_h != nullptr && T > 1 && T <= f.spec_snap_max) {
                    f.ops->copy(f.L, f.spec_snap_last_h, B(B_RES), (size_t) ((T - 1) * d.D) * sizeof(float));
                }
                if (f.prefill_snap_rp != nullptr && T >= 2) {
                    f.ops->copy(f.L, f.prefill_snap_rp + f.sl->last_h, B(B_RES) + (T - 2) * d.D,
                                (size_t) d.D * sizeof(float));
                }
                f.ops->copy(f.L, last_h, B(B_RES) + (T - 1) * d.D, (size_t) d.D * sizeof(float));
                if (f.win != nullptr && (st.flags & q4_step_window) != 0 && T > 1) {
                    for (int64_t t = 0; t + 1 < T; ++t) {
                        f.ops->copy(f.L, f.win + (uint64_t) t * f.sl->slot_bytes + f.sl->last_h,
                                    B(B_RES) + t * d.D, (size_t) d.D * sizeof(float));
                    }
                }
            }
        }
        if (st.n_out > 0) {  // the out rows are the last n_out inputs (q4_dev_backend.cpp asks for no others)
            const int64_t r0 = T - st.n_out;
            hc_mix(B(B_RES) + r0 * d.D, st.n_out, V.head_norm, V.head_down, V.head_up, q4_wdesc{}, q4_wdesc{}, 0,
                   B(B_CUR), nullptr);
            mmc(q4fast_head, V.output, B(B_CUR), d.E, st.n_out, f.logits, hp.n_vocab);
            if (f.argmax_only && f.argmax_out[0] != nullptr && f.fb->argmax_supported(f.L.dev)) {
                f.fb->argmax_rows(f.L, f.logits, st.n_out, (int32_t) hp.n_vocab, (int32_t) hp.n_vocab, 0,
                                  f.argmax_out[0]);
            }
        }
        if (f.mtp) {
            mtp_block(B(B_HIN), nullptr);
        }
    }

    // KV/QSA-only attention update for MTP block when h_out == nullptr (prefill & trunk verify):
    // updates K/V cache and QSA pools/kraw identically while skipping dead Q/attention/wo/FFN work.
    void attn_kv_only(int il, const q4w_layer & L) {
        const int64_t hd   = d.hd;
        const int64_t nkvh = hp.n_head_kv[(size_t) il];
        const int64_t nkv  = nkvh * hd;
        const float * rope = reinterpret_cast<const float *>(f.rec + st.off_rope);
        const q4a_kv  kv   = kv_of(il);
        if (L.qsa && T <= 8) {
            mm_fused(B(B_CUR), d.E, T,
                     {mm_job{&L.idx_k, B(B_KRAW), d.idim}, mm_job{&L.wk, B(B_K), nkv}, mm_job{&L.wv, B(B_V), nkv}});
        } else {
            if (L.qsa) {
                mm(L.idx_k, B(B_CUR), d.E, T, B(B_KRAW), d.idim);
            }
            if (T <= 8) {
                mm_fused(B(B_CUR), d.E, T, {mm_job{&L.wk, B(B_K), nkv}, mm_job{&L.wv, B(B_V), nkv}});
            } else {
                mm(L.wk, B(B_CUR), d.E, T, B(B_K), nkv);
                mm(L.wv, B(B_CUR), d.E, T, B(B_V), nkv);
            }
        }
        if (L.qsa) {
            const q4a_state pst = state_at(f.sl->pool[(size_t) il]);
            if (st.n_pools > st.pool0 || (f.fast && T <= 8 && d.kp >= 1)) {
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
            if (f.prefill_snap_rp != nullptr && T >= 32) {
                k.snap_base   = f.prefill_snap_rp;
                k.snap_stride = 0u;
            }
            f.fb->fb(f.L, k);
        }
        norm(B(B_K), hd, B(B_K), hd, T * nkvh, hd, L.k_norm, 1, rope, (int32_t) nkvh);
        q4a_fb w = fb0(q4fb_kv_write);
        w.n      = (int32_t) nkv;
        w.a      = B(B_K);
        w.b      = B(B_V);
        w.kv     = kv;
        f.fb->fb(f.L, w);
    }

    // ---- the MTP block (q4_ref.cpp mtp_ubatch): input t's token row (the record's; the block of the model file
    // drafts with the trunk's embedding) with the hc-wide h_in[t]; the attention layer n_layer with its own experts.
    // h_out: the residual of the single input (a draft step) is copied there and the MTP head's logits row written.
    void mtp_block(const float * h_in, float * h_out, bool top_only = false, int32_t draft_vocab = 0) {
        const uint32_t il = hp.n_layer;
        if (f.plan->dev.layers.size() <= il) {
            throw error("GPU backend: the MTP block is not on the device");
        }
        const q4w_layer & L = f.plan->dev.layers[il];
        if (L.recr || L.ple) {
            throw error("GPU backend: an MTP block with a recurrent or PLE layer is not built");
        }
        const float * e = (h_out == nullptr && f.mtp_embd != nullptr)
                              ? f.mtp_embd
                              : reinterpret_cast<const float *>(f.rec + st.off_embd);
        norm(h_in, d.E, B(B_XN), d.E, T * d.hc, d.E, L.hnorm, groups_of(L.hnorm));  // hnorm over each stream
        norm(e, d.E, B(B_CUR), d.E, T, d.E, L.enorm, 1);                           // enorm over the embedding
        if (L.eh_proj.data != nullptr || L.eh_proj.experts != nullptr) {
            q4a_fb c = fb0(q4fb_mtp_cat);
            c.n      = (int32_t) d.E;
            c.a      = B(B_CUR);
            c.b      = B(B_XN);
            c.y      = B(B_CAT);
            f.fb->fb(f.L, c);
            mmc(q4fast_mtp, L.eh_proj, B(B_CAT), 2 * d.E, T * d.hc, B(B_RES), d.E);  // eh_proj per stream: the block's residual
        } else if (f.fb != nullptr && f.fb->hc_fast_supported(f.L.dev) && (d.E & 3) == 0) {
            // eh_proj_e depends only on token embedding e (T rows, not T*hc rows!), eh_proj_h reads contiguous B_XN
            mmc(q4fast_mtp, L.eh_proj_e, B(B_CUR), d.E, T, B(B_BLK), d.E);
            mmc(q4fast_mtp, L.eh_proj_h, B(B_XN), d.E, T * d.hc, B(B_RES), d.E);
            f.fb->mtp_add_e(f.L, B(B_RES), B(B_BLK), (int32_t) T, (int32_t) d.hc, (int32_t) d.E);
        } else {
            q4a_fb c = fb0(q4fb_mtp_cat);
            c.n      = (int32_t) d.E;
            c.a      = B(B_CUR);
            c.b      = B(B_XN);
            c.y      = B(B_CAT);
            f.fb->fb(f.L, c);
            // eh_proj in two halves whose outputs add (a FITQ or EXL3 model's: q4_model.h), over the two halves of each row
            // of [e; h]; B_XN (hnorm, already in B_CAT) takes the second product
            mmc(q4fast_mtp, L.eh_proj_e, B(B_CAT), 2 * d.E, T * d.hc, B(B_RES), d.E);
            mmc(q4fast_mtp, L.eh_proj_h, B(B_CAT) + d.E, 2 * d.E, T * d.hc, B(B_XN), d.E);
            elem(q4_elem_add, B(B_RES), d.E, B(B_XN), d.E, B(B_RES), d.E, T * d.hc, d.E);
        }
        if (batch == nullptr && h_out == nullptr && f.moe_counts == nullptr) {
            hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, q4_wdesc{}, q4_wdesc{}, 0, B(B_CUR),
                   nullptr);
            attn_kv_only((int) il, L);
            return;
        }
        hc_mix(B(B_RES), T, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di,
               L.hc_attn_n_lo, B(B_CUR), B(B_INJ));
        attn((int) il, L);
        if (can_hc_i8_dec(T, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_inj.data != nullptr)) {
            q4a_norm na{};
            na.x        = B(B_RES);
            na.ldx      = (int32_t) d.E;
            na.y        = B(B_XN);
            na.ldy      = (int32_t) d.E;
            na.rows     = (int32_t) (T * d.hc);
            na.n        = (int32_t) d.E;
            na.eps      = hp.f_norm_rms_eps;
            na.w        = L.hc_ffn_norm.data;
            na.w_groups = groups_of(L.hc_ffn_norm);
            const bool fuse_i = L.hc_ffn_inj.type == q4::T_BF16 && L.hc_ffn_inj.data != nullptr && L.hc_ffn_inj.n_out == 4;
            f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc,
                                       fuse_i ? &L.hc_ffn_inj : nullptr, fuse_i ? B(B_INJ) : nullptr,
                                       1.0f / (float) d.hc, 1);
            hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo,
                   B(B_CUR), B(B_INJ), true, fuse_i);
        } else {
            hc_combine();
            hc_mix(B(B_RES), T, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo,
                   B(B_CUR), B(B_INJ));
        }
        moe((int) il, L);
        if (h_out != nullptr && T == 1 &&
            can_hc_i8_dec(1, L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, false)) {
            q4a_norm na{};
            na.x        = B(B_RES);
            na.ldx      = (int32_t) d.E;
            na.y        = B(B_XN);
            na.ldy      = (int32_t) d.E;
            na.rows     = (int32_t) d.hc;
            na.n        = (int32_t) d.E;
            na.eps      = hp.f_norm_rms_eps;
            na.w        = L.head_norm.data;
            na.w_groups = groups_of(L.head_norm);
            f.fb->hc_combine_norm_bf16(f.L, B(B_BLK), B(B_INJ), B(B_RES), na, (int32_t) d.hc, nullptr, nullptr, 0.0f, 1);
            f.ops->copy(f.L, h_out, B(B_RES), (size_t) d.D * sizeof(float));
            hc_mix(B(B_RES), 1, L.head_norm, L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, 0, B(B_CUR), nullptr, true,
                   false);
        } else {
            hc_combine();
            if (h_out != nullptr) {
                const float * row = B(B_RES) + (T - 1) * d.D;
                f.ops->copy(f.L, h_out, row, (size_t) d.D * sizeof(float));
                hc_mix(row, 1, L.head_norm, L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, 0, B(B_CUR), nullptr);
            }
        }
        if (h_out != nullptr) {
            const q4_wdesc & W = f.plan->dev.mtp_output.data != nullptr ? f.plan->dev.mtp_output : f.plan->dev.output;
            if (top_only && f.draft_top[0] != nullptr && f.fb->topk10_supported(f.L.dev)) {
                const bool tp2_short = W.tp != nullptr && W.tp->n_parts == 2 && W.tp->parts[0].dev == 0 &&
                                       W.tp->parts[0].row0 == 0 && draft_vocab > 0 &&
                                       draft_vocab <= W.tp->parts[0].rows && (draft_vocab % 128) == 0 &&
                                       W.tp->parts[0].w.fq != nullptr && W.tp->parts[0].w.fq->repacked &&
                                       W.tp->parts[0].w.fq->rows_map == nullptr;
                if (tp2_short) {
                    q4_wdesc Wsub = W.tp->parts[0].w;
                    Wsub.n_out    = draft_vocab;
                    mmc(q4fast_head, Wsub, B(B_CUR), d.E, 1, f.logits, draft_vocab);
                    f.fb->topk10_row(f.L, f.logits, draft_vocab, 0, f.draft_top[0]);
                } else if (W.tp != nullptr && W.tp->n_parts == 2 && W.tp->parts[0].dev == 0 && W.tp->parts[1].dev == 1 &&
                    f.tp_mb && f.draft_top[1] != nullptr && f.fb->topk10_supported(1) &&
                    (uint64_t) d.E * sizeof(float) <= f.tp_mb_slot) {
                    const q4_tp_part & P0 = W.tp->parts[0];
                    const q4_tp_part & P1 = W.tp->parts[1];
                    const q4_fwd_tp &  X1 = f.tp.at(1);
                    const q4_launch    L1{ 1, q4_queue_compute };
                    q4a_tp_xfer        tx0{};
                    tx0.src[0] = B(B_CUR);
                    tx0.dst[0] = X1.x;
                    tx0.len[0] = (uint64_t) d.E * sizeof(float);
                    f.fb->tp_mb_send(0, tx0);
                    f.fb->tp_mb_recv(0, tx0);
                    mm_on(L1, P1.w, X1.x, d.E, 1, X1.y, P1.rows, 0, 1.0f, 0, nullptr, 0, nullptr, q4fast_head);
                    f.fb->topk10_row(L1, X1.y, P1.rows, P1.row0, f.draft_top[1]);
                    q4a_tp_xfer tx1{};
                    tx1.src[0] = f.draft_top[1];
                    tx1.dst[0] = f.draft_top[0] + Q4A_DRAFT_K;
                    tx1.len[0] = (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top);
                    f.fb->tp_mb_send(1, tx1);
                    mm_on(f.L, P0.w, B(B_CUR), d.E, 1, f.logits, P0.rows, 0, 1.0f, 0, nullptr, 0, nullptr, q4fast_head);
                    f.fb->topk10_row(f.L, f.logits, P0.rows, 0, f.draft_top[0]);
                    f.fb->tp_mb_recv(1, tx1);
                } else if (draft_vocab > 0 && draft_vocab < (int32_t) hp.n_vocab && (draft_vocab % 128) == 0 &&
                           W.tp == nullptr && W.fq != nullptr && W.fq->repacked && W.fq->rows_map == nullptr) {
                    q4_wdesc Wsub = W;
                    Wsub.n_out    = draft_vocab;
                    mmc(q4fast_head, Wsub, B(B_CUR), d.E, 1, f.logits, draft_vocab);
                    f.fb->topk10_row(f.L, f.logits, draft_vocab, 0, f.draft_top[0]);
                } else {
                    mmc(q4fast_head, W, B(B_CUR), d.E, 1, f.logits, hp.n_vocab);
                    f.fb->topk10_row(f.L, f.logits, (int32_t) hp.n_vocab, 0, f.draft_top[0]);
                }
            } else {
                mmc(q4fast_head, W, B(B_CUR), d.E, 1, f.logits, hp.n_vocab);
            }
        }
    }
};

}  // namespace

q4_fwd_arena_layout q4_dev_forward_arena(const q4::model & m, int32_t T_cap, int64_t n_ctx, bool mtp,
                                         bool compact_moe) {
    const std::vector<uint64_t> sz = q4_dev_forward_bufs(m, T_cap, n_ctx, mtp);
    const dims                  d  = dims_of(m, T_cap, n_ctx);
    auto                        al = [](uint64_t x) -> uint64_t { return (x + 63u) & ~uint64_t(63u); };

    q4_fwd_arena_layout out;
    out.offsets.assign((size_t) B_N, 0u);
    uint64_t base = 0u;
    auto     ded  = [&](int idx) {
        out.offsets[(size_t) idx] = base;
        base += al(sz[(size_t) idx]);
    };
    ded(B_RES);
    ded(B_CUR);
    ded(B_BLK);
    ded(B_INJ);
    ded(B_HD);

    uint64_t arena_end = base;
    auto     finish_g  = [&](uint64_t cur) {
        if (cur > arena_end) arena_end = cur;
    };

    // Group 1: PLE (in-place PKEYN=PKEY, PGATED=PQ, PNORM=PKEY)
    {
        uint64_t cur              = base;
        out.offsets[B_PKEY]       = cur;
        out.offsets[B_PKEYN]      = cur;
        out.offsets[B_PNORM]      = cur;
        cur += al(sz[B_PKEY]);
        out.offsets[B_PQ]         = cur;
        out.offsets[B_PGATED]     = cur;
        cur += al(sz[B_PQ]);
        out.offsets[B_PVAL]       = cur;
        cur += al(sz[B_PVAL]);
        out.offsets[B_PGATE]      = cur;
        cur += al(sz[B_PGATE]);
        finish_g(cur);
    }

    // Group 2: HC + MTP (V.head_norm hc_mix uses <= 16 rows of B_GATE while B_HIN is live; B_CAT is dead before layer 40 hc_mix)
    {
        uint64_t cur         = base;
        out.offsets[B_XN]    = cur;
        cur += al(sz[B_XN]);
        out.offsets[B_LO]    = cur;
        cur += al(sz[B_LO]);
        out.offsets[B_GATE]  = cur;
        const uint64_t g_end = cur + al(sz[B_GATE]);
        finish_g(g_end);
        const uint64_t head_gate = al((uint64_t) std::min<int64_t>(T_cap, 16) * (uint64_t) d.D);
        uint64_t       mcur      = cur + (mtp ? head_gate : 0u);
        out.offsets[B_HIN]       = mcur;
        mcur += al(sz[B_HIN]);
        out.offsets[B_CAT]       = mcur;
        mcur += al(sz[B_CAT]);
        finish_g(mcur);
    }

    // Group 3: GDN
    {
        uint64_t cur = base;
        for (int idx : { B_QKVZ, B_BA, B_X, B_BETA, B_G, B_O, B_Y }) {
            out.offsets[(size_t) idx] = cur;
            cur += al(sz[(size_t) idx]);
        }
        finish_g(cur);
    }

    // Group 4: ATTN
    {
        uint64_t cur = base;
        for (int idx : { B_QF, B_Q, B_K, B_V, B_ATT, B_KRAW, B_QI, B_SCORE }) {
            out.offsets[(size_t) idx] = cur;
            cur += al(sz[(size_t) idx]);
        }
        finish_g(cur);
    }

    // Group 5: MoE (in compact_moe, fused swiglu reads B_GU into internal x_buf before down writes B_DOWN)
    {
        uint64_t cur = base;
        for (int idx : { B_RL, B_SHGU, B_SHACT, B_SH, B_SG }) {
            out.offsets[(size_t) idx] = cur;
            cur += al(sz[(size_t) idx]);
        }
        if (compact_moe) {
            out.offsets[B_DOWN] = cur;
            out.offsets[B_GU]   = cur;
            cur += al(std::max(sz[B_DOWN], sz[B_GU]));
            const int64_t t_small = std::min<int64_t>(T_cap, 16);
            const int64_t s_small = t_small * std::max<int64_t>(d.k0, 1);
            out.offsets[B_ACT]    = cur;
            cur += al((uint64_t) std::max<int64_t>(s_small * d.nff_max, 1));
            out.offsets[B_XS]     = cur;
            cur += al((uint64_t) std::max<int64_t>(s_small * d.E, 1));
        } else {
            for (int idx : { B_XS, B_GU, B_ACT, B_DOWN }) {
                out.offsets[(size_t) idx] = cur;
                cur += al(sz[(size_t) idx]);
            }
        }
        finish_g(cur);
    }

    out.total_floats = arena_end;
    return out;
}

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
    set(B_QF, T * 2 * d.nq_max);
    set(B_Q, T * d.nq_max);
    set(B_K, T * d.nkv_max);
    set(B_V, T * d.nkv_max);
    set(B_ATT, T * d.nq_max);
    set(B_KRAW, T * d.idim);
    set(B_QI, T * d.ih * d.idim);
    set(B_GATE, T * std::max<int64_t>(d.D, d.nq_max));
    const int64_t Ta = std::min<int64_t>(T, q4a_attn_ta);  // the attention's sub-batch
    set(B_SCORE, std::max<int64_t>(T, Ta) * d.npad);
    const bool trellis = m.file().is_fitq() || m.file().is_exl3();
    set(B_PART, trellis ? 1 : (Ta * (d.nq_max / std::max<int64_t>(d.hd, 1)) * q4a_attn_slots * (d.hd + 2)));
    set(B_QKVZ, T * (d.cd + d.vd));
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

std::vector<uint64_t> q4_dev_forward_sym_bufs(const q4::model & m, int32_t T_cap) {
    const dims    d   = dims_of(m, T_cap, 0);
    const int64_t T   = T_cap;
    const bool    ple = m.hp().has_ple();
    std::vector<uint64_t> n((size_t) B_N, 0);
    auto set = [&](int i, int64_t v) { n[(size_t) i] = (uint64_t) std::max<int64_t>(v, 1); };
    set(B_RES, T * d.D);
    set(B_CUR, T * d.E);
    set(B_BLK, T * d.E);
    set(B_INJ, T * d.hc);
    set(B_XN, T * d.D);
    set(B_LO, T * std::max<int64_t>(d.lo_max, 64));
    set(B_GATE, T * d.D);
    set(B_ATT, T * d.nq_max);
    set(B_Y, T * d.vd);
    set(B_RL, T * d.ne);
    set(B_SHGU, T * 2 * d.nsh);
    set(B_SHACT, T * d.nsh);
    set(B_SH, T * d.E);
    set(B_SG, 2 * T);
    if (ple) {
        set(B_PKEY, T * d.D);
        set(B_PVAL, T * d.E);
        set(B_PKEYN, T * d.D);
        set(B_PQ, T * d.D);
        set(B_PGATE, T * d.hc);
        set(B_PGATED, T * d.D);
        set(B_PNORM, T * d.D);
    }
    return n;
}

int64_t q4_dev_forward_ints(const q4::model & m, int32_t T_cap, int64_t n_ctx) {
    const dims d = dims_of(m, T_cap, n_ctx);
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

float * q4_dev_forward_res(q4_fwd & f) {
    if ((int) f.buf.size() != B_N) {
        return nullptr;
    }
    return f.buf[(size_t) B_RES];
}

void q4_dev_mtp_step(q4_fwd & f, const q4_step & st, const float * h_in, float * h_out, bool top_only,
                     int32_t draft_vocab) {
    if (f.fb == nullptr || !f.mtp || (int) f.buf.size() != B_N) {
        throw q4::error("GPU backend: the MTP block is not set up");
    }
    if (st.T != 1 || h_in == nullptr || h_out == nullptr) {
        throw q4::error("GPU backend: an MTP draft step takes one input and its h rows");
    }
    runner r{f, st, f.m->hp(), dims_of(*f.m, f.T_cap, f.n_ctx), st.T};
    if (f.cell_pos != nullptr) {
        r.cell_pos();
    }
    r.mtp_block(h_in, h_out, top_only, draft_vocab);
}

void q4_dev_ops::mm_multi(const q4_launch & l, const q4a_mm * a, int n) {
    for (int i = 0; i < n; ++i) {
        mm(l, a[i]);
    }
}

bool q4_dev_can_sym_tp2(const q4_fwd & f, int64_t T) {
    if (f.m == nullptr || f.plan == nullptr || T <= 0) {
        return false;
    }
    q4_step dummy{};
    dummy.T = (int32_t) T;
    runner r{const_cast<q4_fwd &>(f), dummy, f.m->hp(), dims_of(*f.m, f.T_cap, f.n_ctx), T};
    return r.can_run_sym_tp2();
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

void q4_dev_forward_batch_step(q4_fwd & f, const q4_step & st, const q4_batch_item * items, int32_t n_items) {
    if (f.fb == nullptr) {
        throw q4::error("GPU backend: the device library has no fallback kernels");
    }
    if (items == nullptr || n_items <= 0 || st.T != n_items) {
        throw q4::error("GPU backend: invalid batch step arguments");
    }
    if (f.batch_steps == nullptr) {
        throw q4::error("GPU backend: batch step headers are not allocated");
    }
    runner r{f, st, f.m->hp(), dims_of(*f.m, f.T_cap, f.n_ctx), n_items};
    r.batch   = items;
    r.n_batch = n_items;
    if ((int) f.buf.size() != B_N) {
        throw q4::error("GPU backend: the forward's scratch is not allocated");
    }
    r.run();
}
