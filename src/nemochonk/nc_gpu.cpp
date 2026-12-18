// Project Maya - nemochonk
//
// The GPU backend of NemoChonk (docs/nemochonk/SPEC.md) on one device: every weight but the routed experts in VRAM,
// the matrix products maya-qwen4moe's (q4_dev_ops::mm over the GGUF blocks), the rest NemoChonk's own kernels
// (gpu/nc_kernels.h). The routed experts live in a cache of VRAM slots, each one expert's up and down rows, filled
// from the mapped file through a pinned staging ring and evicted least recently used; the experts of the layer being
// run are never evicted, so the cache holds at least one layer's 512.
//
// The router's top-k runs on the host (the logits come back once per MoE layer): it decides what the cache uploads.
// So does the indexer's top-k past 2048 keys. Both are the CPU reference's selection, bit for bit in what they pick
// up to float ties. Activations, the K/V cache and the recurrent state are FP32.

#include "nc_backend.h"
#include "nc_model.h"

#include "gpu/nc_kernels.h"

#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_quant.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4g_ctx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>

namespace nc {
namespace {

using q4::error;
using vecf = std::vector<float>;
namespace kg = nc::gpu;

std::string strf(const char * f, ...) {
    char    buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

vecf load_vec(const gguf_tensor * t) {
    vecf v((size_t) t->nelements());
    const int64_t n0 = t->ne[0];
    const uint64_t rb = q4::row_bytes(t->type, n0);
    for (int64_t r = 0; r < t->nrows(); ++r) {
        q4::dequantize_row(t->type, t->data + r * rb, v.data() + r * n0, n0);
    }
    return v;
}

// NC_PROF=1: the device is waited for at each phase's end and the phases' times are summed, printed at exit
enum { ph_embed, ph_hc, ph_gdp, ph_attn, ph_dense, ph_route, ph_upload, ph_experts, ph_shared, ph_head, ph_eup,
       ph_gmm, ph_gconv, ph_gscan, ph_n };
const char * const k_ph_name[ph_n] = {"embed", "hc", "gdp", "attn", "dense", "route", "upload", "experts", "shared",
                                      "head", "exp-up", "gdp-mm", "gdp-conv", "gdp-scan"};

constexpr int64_t k_lend_margin = 4096;     // a lent slot is free again when its sequence is this much shorter
constexpr int64_t k_chunk_def = 4096;      // inputs per step at most (NC_CHUNK)
constexpr int64_t k_isc_floats = 16 << 20;  // the indexer's score rows (64 MiB): the attention's input blocks fit it
constexpr int64_t k_score_floats = 32 << 20;  // the attention score buffer (128 MiB)
constexpr int64_t k_head_rows = 32;        // logits rows per output product
constexpr int     k_upd_cap = 4096;
constexpr int64_t k_pv_part = 4 << 20;     // the attention PV's key-split sums (16 MiB)        // expert table entries one step may change

// the attention cache: int8 rows, an FP32 scale each
struct dev_attn {
    int8_t * k = nullptr, * v = nullptr, * ik = nullptr;  // [n_ctx][D], [n_ctx][D], [n_ctx][ID]
    float *  ks = nullptr, * vs = nullptr, * iks = nullptr;  // [n_ctx]
};
struct dev_recr {
    float * conv = nullptr, * s = nullptr;  // [K-1][C], [h][d][d]
};
struct dev_seq {
    int64_t               n = 0;
    int                   kvset = -1;  // its K/V buffers: kv_sets_[kvset]
    std::vector<dev_attn> attn;
    std::vector<dev_recr> recr;
    float *               mtp_h = nullptr;  // the MTP block's h for the next pair: the final-normed row of input n - 1
};
struct dev_rp {
    int64_t               pos = 0;
    std::vector<dev_recr> recr;
    float *               mtp_h = nullptr;
};

class gpu_backend final : public q4::backend {
    struct dbufs;  // (below: the device buffers)

  public:
    gpu_backend(const model & m, const gpu_options & o) : m_(m), hp_(m.hp()), o_(o) {
        prof_ = std::getenv("NC_PROF") && std::atoi(std::getenv("NC_PROF")) > 0;
        prof_gpu_ = prof_ && std::atoi(std::getenv("NC_PROF")) == 2;
        q4::gpu_backend_options go;
        go.devices = {o.device};
        ops_ = q4::make_gpu_dev_ops(go);
        base_ = dynamic_cast<q4g_ops_base *>(ops_.get());
        if (!base_) {
            throw error("nemochonk gpu backend: the device ops are not the CUDA/HIP ones");
        }
        st_ = base_->stream(L_);
        // the fast GEMV (int8 activation codes) for the decode products; NC_FAST=0 keeps the canonical one
        fast_ = !std::getenv("NC_FAST") || std::atoi(std::getenv("NC_FAST")) != 0;
        if (auto * fb = dynamic_cast<q4_dev_fb *>(ops_.get())) {
            fb->reserve_fast(0, 8ull * 16384);
            fb->set_fast(fast_);
            fb->set_prompt_fast(fast_);
        } else {
            fast_ = false;
        }
        const q4_dev_info di = ops_->info(0);
        info_.name = di.backend;
        info_.n_vocab = hp_.n_vocab;
        info_.n_embd = hp_.n_embd;
        info_.n_ctx = o.n_ctx;
        info_.n_seq_max = o.n_seq_max;
        info_.n_threads = 1;
        info_.kv_type = "q8";
        info_.mtp = m.has_mtp() && !std::getenv("NC_NO_MTP");
        info_.fast_greedy_argmax = true;  // append(): argmax_out without logits_out is the device argmax
        const auto t0 = std::chrono::steady_clock::now();
        upload_weights();
        vb_weights_ = vram_used_;
        alloc_buffers();
        vb_act_ = vram_used_ - vb_weights_;
        register_experts();
        // what one sequence takes, then the expert slots in what is left
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                fixed_ += 4 * (hp_.conv_state_floats() + hp_.ssm_state_floats());
            } else {
                per_input_ += 2ull * hp_.head_dim + hp_.idx_dim + 3 * 4;
            }
        }
        if (mtp_on_) {
            fixed_ += 4ull * hp_.n_embd;
        }
        alloc_window();
        alloc_stage();
        alloc_kv_sets();
        stream_n_ = std::getenv("NC_STREAM_SLOTS") ? std::max<int64_t>(hp_.n_expert, std::atoll(std::getenv("NC_STREAM_SLOTS")))
                                                   : hp_.n_expert;
        alloc_arena();
        const uint64_t seq_bytes = fixed_ * (uint64_t) o.n_seq_max;  // (the K/V sets: made above)
        const uint64_t kv_bytes = per_input_ * (uint64_t) o.n_ctx * (uint64_t) o.n_seq_max;
        const uint64_t rp_bytes = fixed_ * (uint64_t) o.n_rp_max;
        const q4_dev_info d2 = ops_->info(0);
        const uint64_t reserve = o.vram_reserve;
        const uint64_t want = seq_bytes + rp_bytes + reserve;
        if (d2.mem_free < want + 64ull * slot_bytes_) {
            throw error(strf("nemochonk gpu backend: %.2f GiB free after the weights, %.2f GiB needed for the "
                             "sequences, the reserve and one layer's experts",
                             d2.mem_free / 1073741824.0, (want + 64ull * slot_bytes_) / 1073741824.0));
        }
        uint64_t n_slots = (d2.mem_free - want) / slot_bytes_;
        n_slots = std::min<uint64_t>(n_slots, info_.experts_total);
        if (o.max_slots > 0) {
            n_slots = std::min<uint64_t>(n_slots, (uint64_t) std::max<int64_t>(o.max_slots, hp_.n_expert));
        }
        alloc_slots((int64_t) n_slots);
        vb_kv_ = kv_bytes + seq_bytes + rp_bytes;
        vb_pool_ = n_slots * slot_bytes_;
        if (direct_) {
            init_table();
            plan_lending();
            pf_init();
        }
        info_.experts_vram = (uint64_t) slots_total();
        info_.experts_ram = 0;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        info_.description = strf("%s %s, dense weights %.2f GiB in VRAM, %lld of %llu experts cached (%.2f GiB), "
                                 "%s uploads, %s products, FP32 activations, %.1f s to load; %lld more in the K/V's unused tail "
                                 "(%.2f GiB, lent until a conversation needs it) and %lld in the prompt arena (%.2f GiB, "
                                 "while no prompt runs)",
                                 di.backend.c_str(), di.name.c_str(), dense_dev_ / 1073741824.0, (long long) n_slots_,
                                 (unsigned long long) info_.experts_total, n_slots * slot_bytes_ / 1073741824.0,
                                 direct_ ? "direct" : "staged", fast_ ? "fast" : "canonical", secs,
                                 (long long) (lent_ptr_.size() - n_arena_), (lent_ptr_.size() - n_arena_) * slot_bytes_ / 1073741824.0,
                                 (long long) n_arena_, arena_bytes_ / 1073741824.0);
    }

    ~gpu_backend() override {
        prof_flush();
        if (prof_) {
            double tot = 0;
            for (int i = 0; i < ph_n; ++i) {
                tot += prof_t_[i];
            }
            std::fprintf(stderr, "nemochonk gpu profile (%.2f s, %llu uploads):", tot, (unsigned long long) uploads_);
            for (int i = 0; i < ph_n; ++i) {
                std::fprintf(stderr, " %s %.3f", k_ph_name[i], prof_t_[i]);
            }
            std::fprintf(stderr, "\n");
        }
        try {
            ops_->sync(L_);
            for (const void * p : registered_) {
                kg::host_unregister(p);
            }
            for (auto & kv : seqs_) {
                free_seq(kv.second);
            }
            for (auto & kv : rps_) {
                free_recr(kv.second.recr);
                if (kv.second.mtp_h) {
                    ops_->release(0, kv.second.mtp_h, q4_mem::device);
                }
            }
            for (auto & a : allocs_) {
                ops_->release(0, a.first, a.second);
            }
        } catch (...) {
        }
    }

    const q4::backend_info & info() const override { return info_; }
    // the web app's map of the GPU (serve/gpu_map.py): what each part holds on the card, as maya-hy4's VRAM line
    std::string vram_line() const {
        const q4_dev_info d = ops_->info(0);
        return strf("VRAM dev=%d pci=%s total=%llu free=%llu weights=%llu kv=%llu kv_ram=0 act=%llu drafter=0 window=0 "
                    "pool=%llu helper=0 tail=0 borrow=0 vision=0 vision_own=0 prompt=0 tp=0 tp_n=1 slots=%lld ctx=%lld "
                    "kv_lent=%llu kv_lent_slots=%lld layers=0-%u",
                    o_.device, kg::pci_id(o_.device).c_str(), (unsigned long long) d.mem_total,
                    (unsigned long long) d.mem_free, (unsigned long long) vb_weights_, (unsigned long long) vb_kv_,
                    (unsigned long long) vb_act_, (unsigned long long) vb_pool_, (long long) n_slots_,
                    (long long) o_.n_ctx, (unsigned long long) (lent_ptr_.size() * slot_bytes_),
                    (long long) lent_ptr_.size(), hp_.n_layer - 1);
    }
    q4::backend_memory memory() const override {
        q4::backend_memory r;
        r.weights = m_.expert_bytes() + m_.dense_bytes();
        r.state_per_seq = fixed_;
        r.kv_per_input = per_input_;
        for (const auto & kv : seqs_) {
            r.sequences += fixed_ + per_input_ * kv.second.n;
        }
        r.restore_points = fixed_ * rps_.size();
        r.vram_used = vram_used_;
        r.ram_used = staging_bytes_;
        return r;
    }
    q4::backend_counters counters() const override { return counters_; }

    int32_t seq_new() override {
        if ((int32_t) seqs_.size() >= info_.n_seq_max) {
            throw error(strf("no room for another sequence (%d exist)", info_.n_seq_max));
        }
        int32_t id = 0;
        while (seqs_.count(id)) {
            ++id;
        }
        dev_seq & s = seqs_[id];
        s.attn.assign(hp_.n_all(), {});
        s.recr.assign(hp_.n_all(), {});
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                s.recr[il] = new_recr();
            }
        }
        // a free K/V set (made at the start: lent to experts while its tail is unused)
        for (size_t q = 0; q < kv_owner_.size(); ++q) {
            if (kv_owner_[q] < 0) {
                kv_owner_[q] = id;
                s.kvset = (int) q;
                s.attn = kv_sets_[q];
                break;
            }
        }
        if (s.kvset < 0) {
            seqs_.erase(id);
            throw error("no K/V set free for another sequence");
        }
        if (mtp_on_) {
            s.mtp_h = (float *) ops_->alloc(0, 4ull * hp_.n_embd, q4_mem::device);
        }
        clear(s);
        return id;
    }
    void seq_free(int32_t sid) override {
        dev_seq & s = at(sid);
        ops_->sync(L_);
        drop_graphs(s);
        free_seq(s);
        seqs_.erase(sid);
    }
    void seq_clear(int32_t sid) override { clear(at(sid)); }
    void seq_copy(int32_t src, int32_t dst) override {
        if (src == dst) {
            return;
        }
        const dev_seq & a = at(src);
        dev_seq & b = at(dst);
        reclaim(b.kvset, a.n);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                copy_recr(a.recr[il], b.recr[il]);
            } else {
                ops_->copy(L_, b.attn[il].k, a.attn[il].k, (uint64_t) a.n * hp_.head_dim);
                ops_->copy(L_, b.attn[il].v, a.attn[il].v, (uint64_t) a.n * hp_.head_dim);
                ops_->copy(L_, b.attn[il].ik, a.attn[il].ik, (uint64_t) a.n * hp_.idx_dim);
                ops_->copy(L_, b.attn[il].ks, a.attn[il].ks, 4ull * a.n);
                ops_->copy(L_, b.attn[il].vs, a.attn[il].vs, 4ull * a.n);
                ops_->copy(L_, b.attn[il].iks, a.attn[il].iks, 4ull * a.n);
            }
        }
        if (a.mtp_h && b.mtp_h) {
            ops_->copy(L_, b.mtp_h, a.mtp_h, 4ull * hp_.n_embd);
        }
        b.n = a.n;
    }
    int64_t seq_len(int32_t sid) const override { return at(sid).n; }

    q4::append_result append(int32_t sid, const q4::seq_input & in, const q4::append_options & opt) override {
        dev_seq & s = at(sid);
        if (in.n <= 0 || !in.tokens) {
            throw error("append: the nemochonk backend takes tokens only");
        }
        if (s.n + in.n > info_.n_ctx) {
            throw error(strf("append: %lld inputs do not fit the context of %lld", (long long) (s.n + in.n),
                             (long long) info_.n_ctx));
        }
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= hp_.n_vocab) {
                throw error(strf("append: token id %d is outside the vocabulary", in.tokens[i]));
            }
        }
        q4::append_result res;
        const int64_t chunk = opt.chunk > 0 ? std::min<int64_t>(opt.chunk, k_chunk) : k_chunk;
        win_seq_ = -1;
        if (opt.verify_window) {
            if (in.n > info_.verify_window || in.n < 2 || !opt.snap_at.empty()) {
                throw error(strf("append: a verify window takes 2 .. %d inputs", info_.verify_window));
            }
            verify_ = true;
            win_seq_ = sid;
            win_n0_ = s.n;
            win_T_ = in.n;
        }
        struct verify_off {
            bool & v;
            ~verify_off() { v = false; }
        } vo{verify_};
        const int64_t n0 = s.n;
        vecf rows;
        am_only_ = opt.argmax_out && !opt.logits_out && !std::getenv("NC_NO_DEVARGMAX");
        am_rows_.clear();
        struct am_off {
            bool & v;
            ~am_off() { v = false; }
        } amo{am_only_};
        int64_t done = 0;
        size_t  snap = 0;
        while (done < in.n) {
            int64_t step = std::min(chunk, in.n - done);
            if (snap < opt.snap_at.size()) {
                step = std::min(step, opt.snap_at[snap] - (n0 + done));
            }
            const bool want_all  = opt.logits == q4::logits_mode::all;
            const bool want_last = opt.logits == q4::logits_mode::last && done + step == in.n;
            forward(s, in.tokens + done, step, want_all ? 2 : want_last ? 1 : 0, rows);
            done += step;
            counters_.inputs += step;
            while (snap < opt.snap_at.size() && opt.snap_at[snap] == n0 + done) {
                res.snaps.push_back(rp_take(sid));
                ++snap;
            }
            if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                break;
            }
        }
        res.n_done = done;
        if (done == in.n && am_only_) {
            *opt.argmax_out = am_rows_;
        }
        if (done == in.n && !am_only_ && opt.argmax_out && !opt.logits_out) {
            const int64_t nv = hp_.n_vocab, nr = (int64_t) rows.size() / nv;
            opt.argmax_out->resize((size_t) nr);
            for (int64_t r = 0; r < nr; ++r) {
                const float * p = rows.data() + r * nv;
                (*opt.argmax_out)[(size_t) r] = (int32_t) (std::max_element(p, p + nv) - p);
            }
        }
        if (done == in.n && opt.logits_out) {
            *opt.logits_out = std::move(rows);
            if (opt.argmax_out) {
                const int64_t nv = hp_.n_vocab, nr = (int64_t) opt.logits_out->size() / nv;
                opt.argmax_out->resize((size_t) nr);
                for (int64_t r = 0; r < nr; ++r) {
                    const float * p = opt.logits_out->data() + r * nv;
                    (*opt.argmax_out)[(size_t) r] = (int32_t) (std::max_element(p, p + nv) - p);
                }
            }
        }
        if (opt.top_out) {
            opt.top_out->clear();
        }
        return res;
    }

    q4::restore_point rp_take(int32_t sid) override {
        const dev_seq & s = at(sid);
        int32_t id = 0;
        while (rps_.count(id)) {
            ++id;
        }
        dev_rp & p = rps_[id];
        p.pos = s.n;
        p.recr.assign(hp_.n_all(), {});
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                p.recr[il] = new_recr();
                copy_recr(s.recr[il], p.recr[il]);
            }
        }
        if (s.mtp_h) {
            p.mtp_h = (float *) ops_->alloc(0, 4ull * hp_.n_embd, q4_mem::device);
            ops_->copy(L_, p.mtp_h, s.mtp_h, 4ull * hp_.n_embd);
        }
        q4::restore_point r;
        r.id = id;
        r.pos = s.n;
        r.bytes = fixed_;
        return r;
    }
    void rp_free(int32_t rp) override {
        const auto it = rps_.find(rp);
        if (it != rps_.end()) {
            ops_->sync(L_);
            free_recr(it->second.recr);
            if (it->second.mtp_h) {
                ops_->release(0, it->second.mtp_h, q4_mem::device);
            }
            rps_.erase(it);
        }
    }
    void seq_restore(int32_t sid, int32_t rp) override {
        dev_seq & s = at(sid);
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error(strf("restore: no restore point %d", rp));
        }
        if (s.n < it->second.pos) {
            throw error("restore: the sequence is shorter than the restore point");
        }
        s.n = it->second.pos;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                copy_recr(it->second.recr[il], s.recr[il]);
            }
        }
        if (it->second.mtp_h && s.mtp_h) {
            ops_->copy(L_, s.mtp_h, it->second.mtp_h, 4ull * hp_.n_embd);
        }
    }

    void window_keep(int32_t sid, int64_t len) override {
        dev_seq & s = at(sid);
        if (sid != win_seq_ || s.n != win_n0_ + win_T_ || len <= win_n0_ || len > s.n) {
            throw error(strf("window_keep: %lld is not inside the last verify window", (long long) len));
        }
        const int64_t keep = len - win_n0_;
        if (keep < win_T_) {
            const int64_t h = hp_.ssm_heads, dd = hp_.ssm_state, v = hp_.ssm_v();
            for (uint32_t il = 0; il < hp_.n_layer; ++il) {
                if (hp_.is_recr(il)) {
                    kg::gdp_hist_restore(st_, win_s_[il] + (size_t) (keep - 1) * h * dd * v, s.recr[il].s, (int) h,
                                         (int) dd, (int) v);
                    kg::conv_rebuild(st_, win_conv_[il], win_x_[il], (int) keep, (int) hp_.ssm_channels(),
                                     (int) hp_.ssm_conv, s.recr[il].conv);
                }
            }
            if (s.mtp_h) {
                ops_->copy(L_, s.mtp_h, win_h_ + (keep - 1) * hp_.n_embd, 4ull * hp_.n_embd);
            }
            s.n = len;
        }
        win_seq_ = -1;
        if (mtpt_) {
            const auto tw = std::chrono::steady_clock::now();
            ops_->sync(L_);
            mtpt_wk_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        }
    }

  private:
    // ---- weights

    struct dsmall {
        float *attn_norm = nullptr, *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr;
        float *conv1d = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_norm = nullptr;
        float *iqn = nullptr, *iqb = nullptr, *ikn = nullptr, *ikb = nullptr;
        float *ffn_norm = nullptr, *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr;
        float *hc_moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr;
        vecf   probs_b;  // the router bias, on the host (the top-k of a prompt step is the host's)
        float * probs_b_dev = nullptr;  // and on the device (a decode step's)
    };
    struct dlayer {
        q4_wdesc wq, wk, wv, wo, wg, beta, alpha;
        q4_wdesc idx_q_b, idx_k, idx_proj;
        q4_wdesc ffn_up, ffn_down;
        q4_wdesc gate_inp, latent_down, latent_up, up_sh, down_sh;
        const gguf_tensor * up_exps = nullptr, * down_exps = nullptr;
    };

    void * dalloc(uint64_t bytes, q4_mem kind = q4_mem::device) {
        void * p = ops_->alloc(0, bytes, kind);
        allocs_.push_back({p, kind});
        if (kind == q4_mem::device) {
            vram_used_ += bytes;
        }
        return p;
    }
    float * dfloats(uint64_t n) { return (float *) dalloc(4 * n); }

    float * up_vec(const gguf_tensor * t) {
        if (!t) {
            return nullptr;
        }
        const vecf v = load_vec(t);
        float * d = dfloats(v.size());
        ops_->copy(L_, d, v.data(), 4 * v.size());
        dense_dev_ += 4 * v.size();
        return d;
    }
    float * up_floats(const vecf & v) {
        float * d = dfloats(v.size());
        ops_->copy(L_, d, v.data(), 4 * v.size());
        return d;
    }
    q4_wdesc up_w(const gguf_tensor * t) {
        q4_wdesc w;
        if (!t) {
            return w;
        }
        w.type = t->type;
        w.n_in = (int32_t) t->ne[0];
        w.n_out = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        const uint64_t bytes = w.row_bytes * (uint64_t) t->ne[1];
        uint8_t * d = (uint8_t *) dalloc(bytes);
        // through the staging buffer in pieces: a copy from the mapped file would be a pageable one
        for (uint64_t off = 0; off < bytes; off += staging_bytes_) {
            const uint64_t n = std::min(staging_bytes_, bytes - off);
            ops_->sync(L_);
            std::memcpy(staging_, t->data + off, n);
            ops_->copy(L_, d + off, staging_, n);
        }
        w.data = d;
        dense_dev_ += bytes;
        return w;
    }

    void upload_weights() {
        staging_bytes_ = 64ull << 20;
        staging_ = (uint8_t *) dalloc(staging_bytes_, q4_mem::host_pinned);
        const auto & L = m_.layers();
        sm_.resize(L.size());
        dl_.resize(L.size());
        for (size_t il = 0; il < L.size(); ++il) {
            const layer & l = L[il];
            dsmall & s = sm_[il];
            dlayer & d = dl_[il];
            s.attn_norm = up_vec(l.attn_norm);
            s.hc_attn_read = up_vec(l.hc_attn_read);
            s.hc_attn_write = up_vec(l.hc_attn_write);
            s.hc_attn_mix = up_vec(l.hc_attn_mix);
            d.wq = up_w(l.wq);
            d.wk = up_w(l.wk);
            d.wv = up_w(l.wv);
            d.wo = up_w(l.wo);
            if (hp_.is_recr((uint32_t) il)) {
                s.conv1d = up_vec(l.ssm_conv1d);
                s.ssm_a = up_vec(l.ssm_a);
                s.dt_b = up_vec(l.ssm_dt_b);
                s.ssm_norm = up_vec(l.ssm_norm);
                d.wg = up_w(l.wg);
                d.beta = up_w(l.ssm_beta);
                d.alpha = up_w(l.ssm_alpha);
            } else {
                s.iqn = up_vec(l.idx_q_norm);
                s.iqb = up_vec(l.idx_q_norm_b);
                s.ikn = up_vec(l.idx_k_norm);
                s.ikb = up_vec(l.idx_k_norm_b);
                d.idx_q_b = up_w(l.idx_q_b);
                d.idx_k = up_w(l.idx_k);
                d.idx_proj = up_w(l.idx_proj);
            }
            if (l.ffn_norm) {
                s.ffn_norm = up_vec(l.ffn_norm);
                s.hc_ffn_read = up_vec(l.hc_ffn_read);
                s.hc_ffn_write = up_vec(l.hc_ffn_write);
                s.hc_ffn_mix = up_vec(l.hc_ffn_mix);
            }
            d.ffn_up = up_w(l.ffn_up);
            d.ffn_down = up_w(l.ffn_down);
            if (l.up_exps) {
                s.hc_moe_read = up_vec(l.hc_moe_read);
                s.pre_exp_norm = up_vec(l.ffn_pre_exp_norm);
                s.routed_norm = up_vec(l.routed_norm);
                s.probs_b = load_vec(l.exp_probs_b);
                s.probs_b_dev = up_floats(s.probs_b);
                d.gate_inp = up_w(l.gate_inp);
                d.latent_down = up_w(l.latent_down);
                d.latent_up = up_w(l.latent_up);
                d.up_sh = up_w(l.up_shexp);
                d.down_sh = up_w(l.down_shexp);
                d.up_exps = l.up_exps;
                d.down_exps = l.down_exps;
                info_.experts_total += hp_.n_expert;
                const uint64_t ub = q4::row_bytes(l.up_exps->type, l.up_exps->ne[0]) * (uint64_t) l.up_exps->ne[1];
                const uint64_t db =
                    q4::row_bytes(l.down_exps->type, l.down_exps->ne[0]) * (uint64_t) l.down_exps->ne[1];
                up_off_ = 0;
                slot_bytes_ = std::max<uint64_t>(slot_bytes_, ((ub + 255) & ~255ull) + db);
                max_up_bytes_ = std::max<uint64_t>(max_up_bytes_, (ub + 255) & ~255ull);
            }
        }
        if (m_.has_mtp()) {
            mtp_on_ = !std::getenv("NC_NO_MTP");
            mtp_ne_ = up_vec(m_.mtp_norm_e());
            mtp_nh_ = up_vec(m_.mtp_norm_h());
            mtp_eh_ = up_w(m_.mtp_eh_proj());
            mtp_on_norm_ = up_vec(m_.mtp_out_norm());
        }
        out_norm_ = up_vec(m_.output_norm());
        head_read_ = up_vec(m_.hc_head_read());
        out_ = up_w(m_.output());
        ones_ = up_floats(vecf(4096, 1.0f));
        ops_->sync(L_);
    }

    // the expert tensors' pages registered with the device: uploads are then one DMA each, no staging copy
    void register_experts() {
        if (std::getenv("NC_REGISTER") && std::atoi(std::getenv("NC_REGISTER")) == 0) {
            return;
        }
        const uint64_t pg = 4096;
        bool ok = true;
        for (const dlayer & d : dl_) {
            for (const gguf_tensor * t : {d.up_exps, d.down_exps}) {
                if (!t || !ok) {
                    continue;
                }
                const uint64_t a = (uint64_t) (uintptr_t) t->data & ~(pg - 1);
                const uint64_t bytes = q4::row_bytes(t->type, t->ne[0]) * (uint64_t) t->ne[1] * (uint64_t) t->ne[2];
                const uint64_t e = ((uint64_t) (uintptr_t) t->data + bytes + pg - 1) & ~(pg - 1);
                if (kg::host_register((const void *) (uintptr_t) a, e - a)) {
                    registered_.push_back((const void *) (uintptr_t) a);
                    hdev_[t] = kg::host_device_ptr((const void *) (uintptr_t) a) + ((uintptr_t) t->data - a);
                } else {
                    ok = false;
                }
            }
        }
        if (!ok) {
            for (const void * p : registered_) {
                kg::host_unregister(p);
            }
            registered_.clear();
            std::fprintf(stderr, "nemochonk gpu backend: the expert pages could not be registered; uploads are staged\n");
        } else {
            direct_ = true;
        }
    }

    // the expert table (direct uploads): every expert's up and down rows at their device address - a VRAM slot, or
    // the registered file pages the device reads over the bus. All start in RAM; manage() moves them.
    void init_table() {
        const int64_t NE = hp_.n_expert;
        htab_.assign((size_t) hp_.n_all() * 2 * NE, nullptr);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            const dlayer & d = dl_[il];
            if (!d.up_exps) {
                continue;
            }
            for (int64_t e = 0; e < NE; ++e) {
                htab_[(size_t) il * 2 * NE + e] = host_rows(il, (int32_t) e, true);
                htab_[(size_t) il * 2 * NE + NE + e] = host_rows(il, (int32_t) e, false);
            }
        }
        if (std::getenv("NC_FAKEHIT")) {
            // timing only (wrong output): every expert's rows in some VRAM slot, nothing moves
            fakehit_ = true;
            for (size_t k = 0; k < htab_.size() / 2; ++k) {
                const uint32_t il = (uint32_t) (k / NE);
                uint8_t * p = slots_ + (uint64_t) (k % (uint64_t) n_slots_) * slot_bytes_;
                htab_[(size_t) il * 2 * NE + k % NE] = p;
                htab_[(size_t) il * 2 * NE + NE + k % NE] = p + max_up_bytes_;
            }
        }
        ops_->copy(L_, b_.etab, htab_.data(), 8 * htab_.size());
        score_.assign((size_t) hp_.n_all() * NE, 0.0f);
        used_step_.assign((size_t) hp_.n_all() * NE, 0);
        adapt_ = std::getenv("NC_ADAPT") ? std::atoi(std::getenv("NC_ADAPT")) : 16;
        adapt_pp_ = std::getenv("NC_ADAPT_PP") ? std::atoi(std::getenv("NC_ADAPT_PP")) : 512;
    }
    uint64_t up_bytes(uint32_t il) const {
        const gguf_tensor * t = dl_[il].up_exps;
        return q4::row_bytes(t->type, t->ne[0]) * (uint64_t) t->ne[1];
    }
    uint64_t down_bytes(uint32_t il) const {
        const gguf_tensor * t = dl_[il].down_exps;
        return q4::row_bytes(t->type, t->ne[0]) * (uint64_t) t->ne[1];
    }
    const uint8_t * host_rows(uint32_t il, int32_t e, bool up) const {
        const gguf_tensor * t = up ? dl_[il].up_exps : dl_[il].down_exps;
        return hdev_.at(t) + (uint64_t) e * (up ? up_bytes(il) : down_bytes(il));
    }

    // a use of expert e of layer il by one input in this step: the score, and the counters (resident or not)
    void note_use(uint32_t il, int32_t e, int n) {
        const size_t key = (size_t) il * hp_.n_expert + e;
        score_[key] += (float) n;
        used_step_[key] = step_;
        counters_.expert_lookups += (uint64_t) n;
        if (slot_of_[key] >= 0) {
            counters_.expert_hits += (uint64_t) n;
        }
    }

    // After a step (direct uploads): the decode steps' routing comes back from the device; the step's most used
    // experts that are not resident move into VRAM - into a free slot, or in place of the resident expert with the
    // lowest score when theirs is higher - at most `budget` a step. The DMA copies and the table update queue on the
    // compute stream before the next step's products.
    void manage(int64_t T_dev) {
        if (fakehit_) {
            return;
        }
        const int64_t NE = hp_.n_expert, NU = hp_.n_expert_used;
        ops_->sync(L_);
        if (T_dev > 0) {
            for (uint32_t il = 0; il < hp_.n_all(); ++il) {
                if (hp_.is_moe(il)) {
                    const int32_t * sl = h_.selring + (size_t) il * 8 * NU;
                    for (int64_t i = 0; i < (int64_t) sel_n_[il] * NU; ++i) {
                        note_use(il, sl[i], 1);
                    }
                }
            }
        }
        std::fill(sel_n_.begin(), sel_n_.end(), 0);
        for (float & v : score_) {
            v *= 0.995f;
        }
        revive();
        // decode steps move experts in the background: the copies on the copy stream, the table switched to them at a
        // later step once they are done (the decode never waits for the bus); prompt steps on the compute stream
        const bool bg = cs_ != nullptr && T_dev > 0 && !std::getenv("NC_NO_BG");
        int n_upd = 0, moved = 0;
        auto set_entry = [&](size_t key, const uint8_t * up, const uint8_t * dn) {
            const uint32_t il = (uint32_t) (key / NE);
            const int64_t e = (int64_t) (key % NE);
            const size_t i0 = (size_t) il * 2 * NE + e;
            htab_[i0] = up;
            htab_[i0 + NE] = dn;
            h_.upd_idx[n_upd] = (int32_t) i0;
            h_.upd_val[n_upd++] = up;
            h_.upd_idx[n_upd] = (int32_t) (i0 + NE);
            h_.upd_val[n_upd++] = dn;
        };
        if (!bg) {
            pend_resolve();
        } else if (!pend_.empty()) {
            if (!kg::event_done(pend_ev_)) {
                return;  // the last moves are still on the bus: none new this step
            }
            for (const auto & [sl, key] : pend_) {
                slot_of_[(size_t) key] = sl;
                pend_key_[(size_t) key] = 0;
                uint8_t * dst = slot_ptr(sl);
                set_entry((size_t) key, dst, dst + max_up_bytes_);
            }
            pend_.clear();
        }
        const int budget = T_dev > 0 ? adapt_ : adapt_pp_;
        std::vector<int64_t> cand;
        for (size_t k = 0; k < used_step_.size(); ++k) {
            if (used_step_[k] == step_ && slot_of_[k] < 0 && !pend_key_[k]) {
                cand.push_back((int64_t) k);
            }
        }
        std::sort(cand.begin(), cand.end(), [&](int64_t a, int64_t b) { return score_[a] > score_[b]; });
        std::vector<std::pair<int32_t, int64_t>> copies;
        for (int64_t key : cand) {
            if ((moved >= budget && free_slots_.empty()) || n_upd + 4 > k_upd_cap) {
                break;
            }
            int32_t sl = -1;
            if (!free_slots_.empty()) {
                sl = free_slots_.back();
                free_slots_.pop_back();
            } else {
                float best = INFINITY;
                for (int64_t i = 0; i < slots_total(); ++i) {
                    const int64_t k2 = slot_key_[(size_t) i];
                    if (k2 >= 0 && slot_of_[(size_t) k2] == (int32_t) i && used_step_[(size_t) k2] != step_ &&
                        score_[(size_t) k2] < best) {
                        best = score_[(size_t) k2];
                        sl = (int32_t) i;
                    }
                }
                if (sl < 0 || score_[(size_t) key] <= best + 0.5f) {
                    break;  // the rest score lower still
                }
                const int64_t old = slot_key_[(size_t) sl];
                slot_of_[(size_t) old] = -1;
                set_entry((size_t) old, host_rows((uint32_t) (old / NE), (int32_t) (old % NE), true),
                          host_rows((uint32_t) (old / NE), (int32_t) (old % NE), false));
            }
            const uint32_t il = (uint32_t) (key / NE);
            const int32_t e = (int32_t) (key % NE);
            const dlayer & d = dl_[il];
            uint8_t * dst = slot_ptr(sl);
            slot_key_[(size_t) sl] = key;
            if (bg) {
                copies.push_back({sl, key});
                pend_.push_back({sl, key});
                pend_key_[(size_t) key] = 1;
            } else {
                kg::copy_h2d(st_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                kg::copy_h2d(st_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il),
                             down_bytes(il));
                slot_of_[(size_t) key] = sl;
                set_entry((size_t) key, dst, dst + max_up_bytes_);
            }
            ++moved;
            ++uploads_;
        }
        if (bg && !copies.empty()) {
            // the evicted experts' entries go back to the host's rows first (on the compute stream); the copy stream
            // overwrites their slots only after that
            if (n_upd > 0) {
                ops_->copy(L_, b_.upd_idx, h_.upd_idx, 4ull * n_upd);
                ops_->copy(L_, b_.upd_val, h_.upd_val, 8ull * n_upd);
                kg::table_set(st_, b_.etab, b_.upd_idx, b_.upd_val, n_upd);
                n_upd = 0;
            }
            kg::event_record(st_, tbl_ev_);
            kg::stream_wait(cs_, tbl_ev_);
            for (const auto & [sl, key] : copies) {
                const uint32_t il = (uint32_t) (key / NE);
                const int32_t e = (int32_t) (key % NE);
                const dlayer & d = dl_[il];
                uint8_t * dst = slot_ptr(sl);
                kg::copy_h2d(cs_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                kg::copy_h2d(cs_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il),
                             down_bytes(il));
            }
            kg::event_record(cs_, pend_ev_);
        }
        if (n_upd > 0) {
            ops_->copy(L_, b_.upd_idx, h_.upd_idx, 4ull * n_upd);
            ops_->copy(L_, b_.upd_val, h_.upd_val, 8ull * n_upd);
            kg::table_set(st_, b_.etab, b_.upd_idx, b_.upd_val, n_upd);
        }
    }

    // ---- buffers

    // The buffers whose size follows a step's inputs: a set for decode steps (permanent, the graphs' addresses) and
    // one for prompt steps (in the prompt arena: expert slots while no prompt runs). `al` allocates; nullptr: dalloc.
    template <class A> void alloc_act(dbufs & b, int64_t T, A al) {
        const int64_t E = hp_.n_embd, C = hp_.ssm_channels();
        const int64_t h = hp_.ssm_heads, v = hp_.ssm_v(), r = hp_.ssm_r;
        const int64_t H = hp_.n_head, D = hp_.head_dim;
        const int64_t NU = hp_.n_expert_used, LD = hp_.n_latent;
        int64_t F = 0, FX = 0;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            F = std::max<int64_t>(F, hp_.n_ff[il]);
            FX = std::max<int64_t>(FX, hp_.n_ff_exp[il]);
        }
        auto fl = [&](int64_t n) { return (float *) al(4ull * (uint64_t) n); };
        b.S = fl(T * hp_.hc * E);
        b.cur = fl(T * E);
        b.shortcut = fl(T * E);
        b.y = fl(T * E);
        b.tmp = fl(T * E);
        b.emb = fl(T * E);
        b.qkv = fl(T * C);
        b.mixed = fl(T * C);
        b.beta = fl(T * h * r);
        b.alpha = fl(T * h);
        b.gate = fl(T * h * v);
        b.gout = fl(T * h * v);
        b.q = fl(T * H * D);
        b.aout = fl(T * H * D);
        b.iq = fl(T * hp_.idx_n_head * hp_.idx_dim);
        b.kt = fl(T * D);
        b.vt = fl(T * D);
        b.ikt = fl(T * hp_.idx_dim);
        b.iw = fl(T * hp_.idx_n_head);
        b.xn = fl(T * E);
        b.ffu = fl(T * std::max(F, FX));
        b.rlog = fl(T * hp_.n_expert);
        b.lat = fl(T * LD);
        b.routed = fl(T * LD);
        b.gath = fl(T * NU * LD);
        b.eu_rows = (int32_t) std::min<int64_t>(T * NU, std::max<int64_t>(4096, T));
        b.eu = fl(std::max<int64_t>(b.eu_rows, 8 * NU) * FX);
        b.eo = fl(T * NU * LD);
        b.rows = (int32_t *) al(4ull * T * NU);
        b.pos = (int32_t *) al(4ull * T * NU);
        b.wts = fl(T * NU);
        if (m_.has_mtp()) {
            b.hm = fl((T + 1) * E);  // the MTP block's h rows (one more: the pair before the step's first input)
            b.mres = fl(T * E);      // its residual
        }
        b.psel = (int32_t *) al(4ull * T * NU);
        b.pwts = fl(T * NU);
        // the attention's scores: a decode step needs one row a head over the context; a prompt step's blocks
        b.sc_n = std::max<int64_t>(T > 64 ? k_score_floats : 0, H * o_.n_ctx);
        b.isc_n = std::max<int64_t>(T > 64 ? k_isc_floats : 0, o_.n_ctx);
        b.sc = fl(b.sc_n);
        b.isc = fl(b.isc_n);
        b.keep = (uint8_t *) al((uint64_t) b.isc_n);
    }
    uint64_t act_bytes(int64_t T) {
        uint64_t n = 0;
        dbufs tmp = b_;
        alloc_act(tmp, T, [&](uint64_t bytes) -> void * {
            n += (bytes + 255) & ~(uint64_t) 255;
            return nullptr;
        });
        return n;
    }

    void alloc_buffers() {
        k_chunk = std::getenv("NC_CHUNK") ? std::max(1, std::atoi(std::getenv("NC_CHUNK"))) : k_chunk_def;
        const int64_t T = k_chunk, E = hp_.n_embd;
        const int64_t NU = hp_.n_expert_used;
        int64_t FX = 0;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            FX = std::max<int64_t>(FX, hp_.n_ff_exp[il]);
        }
        // the buffers every step shares
        b_.pvpart = dfloats(k_pv_part);
        {
            std::vector<int32_t> id((size_t) (T * NU));
            std::iota(id.begin(), id.end(), 0);
            b_.ident = (int32_t *) dalloc(4 * T * NU);
            ops_->copy(L_, b_.ident, id.data(), 4 * id.size());
        }
        b_.etab = (const uint8_t **) dalloc(8ull * 2 * hp_.n_all() * hp_.n_expert);
        b_.ptab = (const uint8_t **) dalloc(8ull * 2 * hp_.n_all() * hp_.n_expert);
        h_.etab = (const uint8_t **) dalloc(8ull * 2 * hp_.n_all() * hp_.n_expert, q4_mem::host_pinned);
        h_.tiles = (int32_t *) dalloc(4ull * 3 * (T * NU + hp_.n_expert) * hp_.n_all(), q4_mem::host_pinned);
        b_.tiles = (int32_t *) dalloc(4ull * 3 * (T * NU + hp_.n_expert) * hp_.n_all());
        grouped_ = !std::getenv("NC_GROUPED") || std::atoi(std::getenv("NC_GROUPED")) != 0;
        b_.dsel = (int32_t *) dalloc(4 * 8 * NU);
        b_.dpos = (int32_t *) dalloc(64);
        b_.x8 = dalloc(kg::x8_scratch_bytes());
        x8n_ = dalloc(kg::x8n_scratch_bytes());
        h_.pos = (int32_t *) dalloc(64, q4_mem::host_pinned);
        graphs_ = !std::getenv("NC_GRAPHS") || std::atoi(std::getenv("NC_GRAPHS")) != 0;
        prec_ = std::getenv("NC_PREC") ? std::atoi(std::getenv("NC_PREC")) : 1;
        fast_down_ = !std::getenv("NC_FASTDOWN") || std::atoi(std::getenv("NC_FASTDOWN")) != 0;
        b_.codes = dfloats(8 * NU * kg::moe_codes_floats((int) FX, 2));
        b_.dwts = dfloats(8 * NU);
        h_.selring = (int32_t *) dalloc(4ull * hp_.n_all() * 8 * NU, q4_mem::host_pinned);
        sel_n_.assign(hp_.n_all(), 0);
        h_.upd_idx = (int32_t *) dalloc(4ull * k_upd_cap, q4_mem::host_pinned);
        h_.upd_val = (const uint8_t **) dalloc(8ull * k_upd_cap, q4_mem::host_pinned);
        b_.upd_idx = (int32_t *) dalloc(4ull * k_upd_cap);
        b_.upd_val = (const uint8_t **) dalloc(8ull * k_upd_cap);
        b_.logits = dfloats(k_head_rows * hp_.n_vocab);
        h_.emb = (float *) dalloc(4 * T * E, q4_mem::host_pinned);
        h_.rlog = (float *) dalloc(4 * T * hp_.n_expert, q4_mem::host_pinned);
        h_.psel = (int32_t *) dalloc(4 * T * NU, q4_mem::host_pinned);
        h_.pwts = (float *) dalloc(4 * T * NU, q4_mem::host_pinned);
        host_route_ = std::getenv("NC_HOSTROUTE") && std::atoi(std::getenv("NC_HOSTROUTE")) != 0;
        h_.idx = (int32_t *) dalloc(4 * 2 * T * NU + 4 * T * NU, q4_mem::host_pinned);
        h_.logits = (float *) dalloc(4ull * k_head_rows * hp_.n_vocab, q4_mem::host_pinned);
        // the decode steps' own (and, without an arena, every step's)
        small_T_ = std::max<int64_t>(1, dev_route_max_);
        b_small_ = b_;
        alloc_act(b_small_, small_T_, [&](uint64_t n) { return dalloc(n); });
        b_ = b_small_;
        ops_->sync(L_);
    }
    // The decode steps' stage for missed experts (NC_STAGE slots; the host ranges of each layer's up rows)
    void alloc_stage() {
        const int n = std::getenv("NC_STAGE") ? std::atoi(std::getenv("NC_STAGE")) : 40;
        if (!direct_ || n <= 0) {
            return;
        }
        hrange_.assign(hp_.n_all(), {nullptr, nullptr});
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            const gguf_tensor * t = dl_[il].up_exps;
            if (t && hdev_.count(t)) {
                const uint8_t * a = hdev_.at(t);
                hrange_[il] = {a, a + (uint64_t) hp_.n_expert * up_bytes(il)};
            }
        }
        stage_n_ = std::min<int>(n, (int) (small_T_ * hp_.n_expert_used));
        stage_ = (uint8_t *) dalloc((uint64_t) stage_n_ * slot_bytes_);
        stage_tab_ = (const uint8_t **) dalloc(8ull * 2 * hp_.n_expert);
    }

    // A verify window (append(..., verify_window), window_keep): per recurrent layer the states after each input
    // but the last, the conv window before and the inputs; the MTP block's h rows. NC_VERIFY_WINDOW=n (0: none)
    void alloc_window() {
        const int W = std::getenv("NC_VERIFY_WINDOW") ? std::atoi(std::getenv("NC_VERIFY_WINDOW")) : 4;
        info_.verify_window = W >= 2 ? std::min<int>(W, (int) small_T_) : 0;
        if (info_.verify_window == 0) {
            return;
        }
        const int64_t Wn = info_.verify_window, h = hp_.ssm_heads, dd = hp_.ssm_state, v = hp_.ssm_v();
        win_s_.assign(hp_.n_layer, nullptr);
        win_conv_.assign(hp_.n_layer, nullptr);
        win_x_.assign(hp_.n_layer, nullptr);
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            if (hp_.is_recr(il)) {
                win_s_[il] = dfloats((Wn - 1) * h * dd * v);
                win_conv_[il] = dfloats((int64_t) hp_.conv_state_floats());
                win_x_[il] = dfloats(Wn * hp_.ssm_channels());
            }
        }
        win_h_ = dfloats(Wn * hp_.n_embd);
    }

    // The prompt arena: the stream ring, then the prompt steps' buffers - while no prompt step runs, expert slots
    void alloc_arena() {
        const uint64_t ring = (uint64_t) stream_n_ * slot_bytes_;
        const uint64_t act = act_bytes(k_chunk);
        arena_bytes_ = ((ring + act + slot_bytes_ - 1) / slot_bytes_) * slot_bytes_;
        arena_ = (uint8_t *) dalloc(arena_bytes_);
        stream_ = arena_;
        uint64_t off = ring;
        b_big_ = b_;
        alloc_act(b_big_, k_chunk, [&](uint64_t n) -> void * {
            void * p = arena_ + off;
            off += (n + 255) & ~(uint64_t) 255;
            return p;
        });
        arena_busy_ = true;  // (until the first decode step: plan_lending hands its slots out)
    }

    // ---- the expert cache

    void alloc_slots(int64_t n) {
        // the last n_expert slots are the prompt steps' stream area (direct uploads): a step's experts that are not
        // resident are copied there for the step, and nothing resident is evicted for them
        slots_ = (uint8_t *) dalloc((uint64_t) n * slot_bytes_);
        n_slots_ = n;
        slot_key_.assign((size_t) n, -1);
        slot_tick_.assign((size_t) n, 0);
        slot_of_.assign((size_t) hp_.n_all() * hp_.n_expert, -1);
        for (int64_t i = n - 1; i >= 0; --i) {
            free_slots_.push_back((int32_t) i);
        }
        ring_n_ = (int) std::max<uint64_t>(1, staging_bytes_ / slot_bytes_);
    }

    // the slot of (il, e), uploading it when it is not resident; `tick` marks the slots of the running layer
    int32_t expert_slot(uint32_t il, int32_t e, uint64_t tick, int & ring_used) {
        const size_t key = (size_t) il * hp_.n_expert + e;
        ++counters_.expert_lookups;
        int32_t s = slot_of_[key];
        if (s >= 0) {
            ++counters_.expert_hits;
            slot_tick_[(size_t) s] = tick;
            return s;
        }
        if (!free_slots_.empty()) {
            s = free_slots_.back();
            free_slots_.pop_back();
        } else {
            // least recently used, never one of this layer's
            uint64_t best = UINT64_MAX;
            for (int64_t i = 0; i < n_slots_; ++i) {
                if (slot_tick_[(size_t) i] < best) {
                    best = slot_tick_[(size_t) i];
                    s = (int32_t) i;
                }
            }
            if (best >= tick) {
                throw error("nemochonk gpu backend: the expert cache cannot hold one layer's experts");
            }
            slot_of_[(size_t) slot_key_[(size_t) s]] = -1;
        }
        slot_key_[(size_t) s] = (int64_t) key;
        slot_tick_[(size_t) s] = tick;
        slot_of_[key] = s;
        const dlayer & d = dl_[il];
        const uint64_t ub = q4::row_bytes(d.up_exps->type, d.up_exps->ne[0]) * (uint64_t) d.up_exps->ne[1];
        const uint64_t db = q4::row_bytes(d.down_exps->type, d.down_exps->ne[0]) * (uint64_t) d.down_exps->ne[1];
        ++uploads_;
        if (direct_) {
            uint8_t * dst = slots_ + (uint64_t) s * slot_bytes_;
            kg::copy_h2d(st_, dst, d.up_exps->data + (uint64_t) e * ub, ub);
            kg::copy_h2d(st_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * db, db);
            return s;
        }
        // through the staging ring: wait for the copies queued from it before refilling it
        if (ring_used == ring_n_) {
            ops_->sync(L_);
            ring_used = 0;
        }
        uint8_t * stg = staging_ + (uint64_t) ring_used * slot_bytes_;
        std::memcpy(stg, d.up_exps->data + (uint64_t) e * ub, ub);
        std::memcpy(stg + max_up_bytes_, d.down_exps->data + (uint64_t) e * db, db);
        ops_->copy(L_, slots_ + (uint64_t) s * slot_bytes_, stg, max_up_bytes_ + db);
        ++ring_used;
        return s;
    }

    // ---- sequences

    dev_recr new_recr() {
        dev_recr r;
        r.conv = (float *) ops_->alloc(0, 4 * hp_.conv_state_floats(), q4_mem::device);
        r.s = (float *) ops_->alloc(0, 4 * hp_.ssm_state_floats(), q4_mem::device);
        return r;
    }
    void copy_recr(const dev_recr & a, dev_recr & b) {
        ops_->copy(L_, b.conv, a.conv, 4 * hp_.conv_state_floats());
        ops_->copy(L_, b.s, a.s, 4 * hp_.ssm_state_floats());
    }
    void free_recr(std::vector<dev_recr> & v) {
        for (auto & r : v) {
            if (r.conv) {
                ops_->release(0, r.conv, q4_mem::device);
                ops_->release(0, r.s, q4_mem::device);
            }
        }
        v.clear();
    }
    void free_seq(dev_seq & s) {
        free_recr(s.recr);
        if (s.mtp_h) {
            ops_->release(0, s.mtp_h, q4_mem::device);
            s.mtp_h = nullptr;
        }
        if (s.kvset >= 0) {
            kv_owner_[(size_t) s.kvset] = -1;  // (its buffers stay: the set goes back to the pool)
            s.kvset = -1;
        }
        s.attn.clear();
    }

    // ---- the K/V sets and the experts lent their unused tails
    //
    // Each sequence's K, V and indexer keys are made at the start (n_seq_max sets of n_ctx positions). Until a
    // sequence's length reaches it, the end of each of those arrays holds expert slots like the pool's: slot j of an
    // array (from its end) stays valid while its set's sequence is at most lent_limit_ long. reclaim() empties the
    // ones a step is about to write (their experts read from the host again), revive() hands them back when the
    // sequence is shorter again by a margin.
    void alloc_kv_sets() {
        kv_sets_.assign((size_t) o_.n_seq_max, {});
        kv_owner_.assign((size_t) o_.n_seq_max, -1);
        for (auto & set : kv_sets_) {
            set.assign(hp_.n_all(), {});
            for (uint32_t il = 0; il < hp_.n_all(); ++il) {
                if (hp_.is_recr(il)) {
                    continue;
                }
                dev_attn & a = set[il];
                a.k = (int8_t *) dalloc((uint64_t) o_.n_ctx * hp_.head_dim);
                a.v = (int8_t *) dalloc((uint64_t) o_.n_ctx * hp_.head_dim);
                a.ik = (int8_t *) dalloc((uint64_t) o_.n_ctx * hp_.idx_dim);
                a.ks = dfloats(o_.n_ctx);
                a.vs = dfloats(o_.n_ctx);
                a.iks = dfloats(o_.n_ctx);
            }
        }
    }
    void plan_lending() {
        lent_ptr_.clear();
        lent_limit_.clear();
        lent_set_.clear();
        if (!direct_ || fakehit_) {
            return;
        }
        if (std::getenv("NC_NO_LEND")) {
            goto arena;
        }
        for (size_t q = 0; q < kv_sets_.size(); ++q) {
            for (uint32_t il = 0; il < hp_.n_all(); ++il) {
                if (hp_.is_recr(il)) {
                    continue;
                }
                const dev_attn & a = kv_sets_[q][il];
                const std::pair<uint8_t *, int64_t> arrays[3] = {{(uint8_t *) a.k, (int64_t) hp_.head_dim},
                                                                 {(uint8_t *) a.v, (int64_t) hp_.head_dim},
                                                                 {(uint8_t *) a.ik, (int64_t) hp_.idx_dim}};
                for (const auto & ar : arrays) {
                    const uint64_t len = (uint64_t) o_.n_ctx * ar.second;
                    for (uint64_t j = 1; j * slot_bytes_ + 256 <= len; ++j) {
                        const uint64_t off = (len - j * slot_bytes_) & ~(uint64_t) 255;
                        const int64_t limit = (int64_t) (off / (uint64_t) ar.second);
                        if (limit < k_lend_margin) {
                            break;
                        }
                        lent_ptr_.push_back(ar.first + off);
                        lent_limit_.push_back(limit);
                        lent_set_.push_back((int) q);
                    }
                }
            }
        }
    arena:
        // the prompt arena's slots (set -1): free while no prompt step runs
        n_arena_ = (int64_t) (arena_bytes_ / slot_bytes_);
        for (int64_t j = 0; j < n_arena_; ++j) {
            lent_ptr_.push_back(arena_ + (uint64_t) j * slot_bytes_);
            lent_limit_.push_back(INT64_MAX);
            lent_set_.push_back(-1);
        }
        arena_busy_ = false;
        // the slots past the pool: free (dead = false) while their sets are empty
        const size_t n_lent = lent_ptr_.size();
        lent_dead_.assign(n_lent, 0);
        slot_key_.resize((size_t) n_slots_ + n_lent, -1);
        slot_tick_.resize((size_t) n_slots_ + n_lent, 0);
        // the lent slots with the most room are taken last (free_slots_ is a stack): the pool's first
        std::vector<size_t> ord(n_lent);
        std::iota(ord.begin(), ord.end(), 0);
        // (the arena's first: taken last of all - a prompt empties them)
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return lent_limit_[a] > lent_limit_[b]; });
        std::vector<int32_t> pool(free_slots_);
        free_slots_.clear();
        for (size_t i : ord) {
            free_slots_.push_back((int32_t) (n_slots_ + (int64_t) i));
        }
        free_slots_.insert(free_slots_.end(), pool.begin(), pool.end());
    }
    uint8_t * slot_ptr(int32_t sl) const {
        return sl < n_slots_ ? slots_ + (uint64_t) sl * slot_bytes_ : lent_ptr_[(size_t) (sl - n_slots_)];
    }
    int64_t slots_total() const { return n_slots_ + (int64_t) lent_ptr_.size(); }
    int64_t set_len(int q) const {
        const int32_t id = kv_owner_[(size_t) q];
        return id < 0 ? 0 : seqs_.at(id).n;
    }
    // Before a step writes positions below `need` in set q: its lent slots below that are emptied (their experts'
    // table entries back to the host's rows) and left dead.
    void reclaim(int q, int64_t need) {
        if (lent_ptr_.empty() || q < 0) {
            return;
        }
        empty_lent([&](size_t i) { return lent_set_[i] == q && lent_limit_[i] < need; });
    }
    // a prompt step: the arena becomes the ring and the step's buffers
    void arena_claim() {
        if (arena_busy_ || n_arena_ == 0) {
            arena_busy_ = true;
            return;
        }
        empty_lent([&](size_t i) { return lent_set_[i] < 0; });
        arena_busy_ = true;
    }
    template <class P> void empty_lent(P pick) {
        bool hit = false;
        for (size_t i = 0; i < lent_ptr_.size() && !hit; ++i) {
            hit = !lent_dead_[i] && pick(i);
        }
        if (!hit) {
            return;
        }
        pend_resolve();  // (a background copy may still be writing a lent slot)
        const int64_t NE = hp_.n_expert;
        int n_upd = 0;
        bool any = false;
        for (size_t i = 0; i < lent_ptr_.size(); ++i) {
            if (lent_dead_[i] || !pick(i)) {
                continue;
            }
            any = true;
            lent_dead_[i] = 1;
            const int32_t sl = (int32_t) (n_slots_ + (int64_t) i);
            const int64_t key = slot_key_[(size_t) sl];
            if (key >= 0) {
                slot_of_[(size_t) key] = -1;
                slot_key_[(size_t) sl] = -1;
                const uint32_t il = (uint32_t) (key / NE);
                const int32_t e = (int32_t) (key % NE);
                const size_t i0 = (size_t) il * 2 * NE + e;
                htab_[i0] = host_rows(il, e, true);
                htab_[i0 + NE] = host_rows(il, e, false);
                h_.upd_idx[n_upd] = (int32_t) i0;
                h_.upd_val[n_upd++] = htab_[i0];
                h_.upd_idx[n_upd] = (int32_t) (i0 + NE);
                h_.upd_val[n_upd++] = htab_[i0 + NE];
                ++lent_reclaims_;
                if (n_upd + 2 > k_upd_cap) {
                    flush_upd(n_upd);
                    n_upd = 0;
                }
            }
        }
        if (any) {
            free_slots_.erase(std::remove_if(free_slots_.begin(), free_slots_.end(),
                                             [&](int32_t sl) { return sl >= n_slots_ && lent_dead_[(size_t) (sl - n_slots_)]; }),
                              free_slots_.end());
        }
        flush_upd(n_upd);
    }
    void flush_upd(int n_upd) {
        if (n_upd > 0) {
            ops_->copy(L_, b_.upd_idx, h_.upd_idx, 4ull * n_upd);
            ops_->copy(L_, b_.upd_val, h_.upd_val, 8ull * n_upd);
            kg::table_set(st_, b_.etab, b_.upd_idx, b_.upd_val, n_upd);
            ops_->sync(L_);  // (the pinned update rows are refilled by the next caller)
        }
    }
    // ---- the MTP head (Strata's run_mtp_batch and step_mtp_greedy, MIT, github.com/RubenTorney/Strata e3ecf5e0)
    //
    // MTP position i pairs the trunk's final-normed row of input i with the embedding of input i + 1; the block
    // attends over positions 0..i of its own cache (layer n_layer of the K/V sets). After each append the block runs
    // over the step's pairs (the first one with the h kept from the step before), so its cache follows the
    // sequence's; drafting runs it on from the last position, each draft's output row the next one's h.

    // the block over T pairs at positions i0..: emb rows and h rows in, the output rows (out_norm) over h
    void mtp_block(dev_seq & s, int64_t i0, int64_t T, const float * emb, float * h) {
        const int64_t E = hp_.n_embd;
        const uint32_t il = hp_.n_layer;
        const dsmall & sm = sm_[il];
        const float eps = hp_.rms_eps;
        kg::hc_read(st_, emb, (int) T, 1, (int) E, ones_, mtp_ne_, eps, b_.cur);
        kg::hc_read(st_, h, (int) T, 1, (int) E, ones_, mtp_nh_, eps, b_.xn);
        kg::concat_rows(st_, b_.cur, b_.xn, (int) T, (int) E, b_.S);
        mm(mtp_eh_, b_.S, 2 * E, T, b_.mres, E);
        kg::hc_read(st_, b_.mres, (int) T, 1, (int) E, ones_, sm.pre_exp_norm, eps, b_.shortcut);
        kg::hc_read(st_, b_.mres, (int) T, 1, (int) E, ones_, sm.attn_norm, eps, b_.cur);
        mqa(il, s.attn[il], i0, T);
        kg::add(st_, b_.mres, b_.y, T * E);
        kg::hc_read(st_, b_.mres, (int) T, 1, (int) E, ones_, sm.ffn_norm, eps, b_.cur);
        moe(il, T);
        kg::add(st_, b_.mres, b_.y, T * E);
        kg::hc_read(st_, b_.mres, (int) T, 1, (int) E, ones_, mtp_on_norm_, eps, h);
    }
    // after a step of T inputs from n0: the pairs (input n0 + j, row n0 + j - 1), j = 0 .. T - 1 (none before 0)
    void mtp_catchup(dev_seq & s, int64_t n0, int64_t T) {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, head_read_, out_norm_, hp_.rms_eps, b_.hm + E);
        ops_->copy(L_, b_.hm, s.mtp_h, 4ull * E);
        ops_->copy(L_, s.mtp_h, b_.hm + T * E, 4ull * E);
        if (verify_) {
            ops_->copy(L_, win_h_, b_.hm + E, 4ull * T * E);
        }
        const int64_t j0 = n0 == 0 ? 1 : 0;
        if (T > j0) {
            const auto t0 = mtpt_ ? (ops_->sync(L_), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
            mtp_block(s, n0 - 1 + j0, T - j0, b_.emb + j0 * E, b_.hm + j0 * E);
            if (mtpt_ && T <= 8) {
                ops_->sync(L_);
                mtpt_cu_[T] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                ++mtpt_cn_[T];
            }
        }
    }
    // one draft step: the pair (tok, h) at position s.n - 1 + k; the row of logits into h_.logits
    void mtp_draft_step(dev_seq & s, int32_t tok, int k, bool row) {
        const int64_t E = hp_.n_embd, nv = hp_.n_vocab;
        const gguf_tensor * emb = m_.tok_embd();
        const auto tw = std::chrono::steady_clock::now();
        ops_->sync(L_);
        if (mtpt_) {
            mtpt_wait_[k == 0] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        }
        b_ = b_small_;
        if (k == 0) {
            ops_->copy(L_, b_.hm, s.mtp_h, 4ull * E);
        }
        q4::dequantize_row(emb->type, emb->data + (uint64_t) tok * q4::row_bytes(emb->type, E), h_.emb, E);
        ops_->copy(L_, b_.emb, h_.emb, 4ull * E);
        const auto t0 = mtpt_ ? (ops_->sync(L_), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
        mtp_block(s, s.n - 1 + k, 1, b_.emb, b_.hm);
        if (mtpt_) {
            ops_->sync(L_);
            const auto t1 = std::chrono::steady_clock::now();
            mtpt_blk_ += std::chrono::duration<double>(t1 - t0).count();
            mm(out_, b_.hm, E, 1, b_.logits, nv);
            ops_->sync(L_);
            mtpt_head_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            ++mtpt_dn_;
        } else {
            mm(out_, b_.hm, E, 1, b_.logits, nv);
        }
        if (row) {
            ops_->copy(L_, h_.logits, b_.logits, 4ull * nv);
        } else {
            kg::top1(st_, b_.logits, (int) nv, b_.dwts);
            ops_->copy(L_, h_.logits, b_.dwts, 12);
        }
        ops_->sync(L_);
    }
    static float top_p(const float * l, int64_t n, int32_t & arg) {
        const float * m = std::max_element(l, l + n);
        arg = (int32_t) (m - l);
        double z = 0;
        for (int64_t i = 0; i < n; ++i) {
            z += std::exp((double) (l[i] - *m));
        }
        return (float) (1.0 / z);
    }
    int32_t mtp_room(const dev_seq & s, int32_t n_max) const {
        // the verify step (the pending token and the drafts) stays a decode step: its buffers, no prompt arena
        return (int32_t) std::max<int64_t>(0, std::min<int64_t>({(int64_t) n_max, small_T_ - 1, info_.n_ctx - s.n - 1}));
    }

  public:
    int32_t draft(int32_t sid, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(sid, last, n_max, p_min, out, p);
    }
    int32_t draft_p(int32_t sid, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        out.clear();
        p_out.clear();
        dev_seq & s = at(sid);
        if (!mtp_on_ || s.n == 0) {
            return 0;
        }
        n_max = mtp_room(s, n_max);
        int32_t tok = last;
        for (int32_t k = 0; k < n_max; ++k) {
            mtp_draft_step(s, tok, k, false);
            const int32_t a = (int32_t) h_.logits[0];
            const float p = 1.0f / h_.logits[2];
            if (p < p_min) {
                break;
            }
            out.push_back(a);
            p_out.push_back(p);
            tok = a;
        }
        return (int32_t) out.size();
    }
    bool draft_row(int32_t sid, int32_t last, bool first, std::vector<float> & row, float & p_top) override {
        dev_seq & s = at(sid);
        if (!mtp_on_ || s.n == 0) {
            return false;
        }
        draft_k_ = first ? 0 : draft_k_ + 1;
        if (draft_k_ >= mtp_room(s, SPEC_ROWS)) {
            return false;
        }
        mtp_draft_step(s, last, draft_k_, true);
        row.assign(h_.logits, h_.logits + hp_.n_vocab);
        int32_t a = 0;
        p_top = top_p(h_.logits, hp_.n_vocab, a);
        return true;
    }

  private:
    // the background moves: wait for their copies and switch the table to them
    void pend_resolve() {
        if (pend_.empty()) {
            return;
        }
        kg::stream_sync(cs_);
        const int64_t NE = hp_.n_expert;
        int n_upd = 0;
        for (const auto & [sl, key] : pend_) {
            slot_of_[(size_t) key] = sl;
            pend_key_[(size_t) key] = 0;
            uint8_t * dst = slot_ptr(sl);
            const size_t i0 = (size_t) (key / NE) * 2 * NE + (size_t) (key % NE);
            htab_[i0] = dst;
            htab_[i0 + NE] = dst + max_up_bytes_;
            h_.upd_idx[n_upd] = (int32_t) i0;
            h_.upd_val[n_upd++] = dst;
            h_.upd_idx[n_upd] = (int32_t) (i0 + NE);
            h_.upd_val[n_upd++] = dst + max_up_bytes_;
            if (n_upd + 2 > k_upd_cap) {
                flush_upd(n_upd);
                n_upd = 0;
            }
        }
        pend_.clear();
        flush_upd(n_upd);
    }

    // ---- the prompt's expert copies ahead of their layers
    //
    // A long step (pf_min_ inputs or more) reads nearly every expert of every layer, so the ones not in VRAM are
    // copied into the stream ring on a copy stream in layer order, ahead of the products: the copies of the next
    // layers run while this one computes. A ring slot is taken again only after the layer that read it has recorded
    // its done event (the copy stream waits for it).
    void pf_init() {
        cs_ = kg::stream_new();
        pf_ready_.assign(hp_.n_all(), nullptr);
        pf_done_.assign(hp_.n_all(), nullptr);
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            pf_ready_[il] = kg::event_new_sync();
            pf_done_[il] = kg::event_new_sync();
        }
        pf_done_step_.assign(hp_.n_all(), 0);
        pf_waited_step_.assign(hp_.n_all(), 0);
        pf_addr_.assign((size_t) hp_.n_all() * hp_.n_expert, nullptr);
        ring_owner_.assign((size_t) stream_n_, -1);
        pf_min_ = std::getenv("NC_PF_MIN") ? std::atoll(std::getenv("NC_PF_MIN")) : 512;
        pend_ev_ = kg::event_new_sync();
        tbl_ev_ = kg::event_new_sync();
        pend_key_.assign((size_t) hp_.n_all() * hp_.n_expert, 0);
    }
    void pf_start(int64_t T) {
        pf_on_ = direct_ && !fakehit_ && cs_ && pf_min_ > 0 && T >= pf_min_;
        if (!pf_on_) {
            return;
        }
        std::fill(pf_addr_.begin(), pf_addr_.end(), nullptr);
        std::fill(ring_owner_.begin(), ring_owner_.end(), -1);  // (the last step is done: forward synced)
        pf_queue_.clear();
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (!hp_.is_moe(il) || !dl_[il].up_exps) {
                continue;
            }
            for (int64_t e = 0; e < hp_.n_expert; ++e) {
                if (slot_of_[(size_t) il * hp_.n_expert + e] < 0) {
                    pf_queue_.push_back({il, (int32_t) e});
                }
            }
            pf_queue_.push_back({il, -1});  // the layer's end: its ready event
        }
        pf_qi_ = 0;
        ring_head_ = 0;
        // the copy stream starts after what the compute stream has queued (the last step's cache moves)
        kg::event_record(st_, pf_done_[0]);
        kg::stream_wait(cs_, pf_done_[0]);
        pf_pump(-1);
    }
    // queue the copies the ring has room for, in order; `need` >= 0: every copy of that layer must be queued
    void pf_pump(int need) {
        const int64_t NE = hp_.n_expert;
        while (pf_qi_ < pf_queue_.size()) {
            const auto [il, e] = pf_queue_[pf_qi_];
            if (e < 0) {
                kg::event_record(cs_, pf_ready_[il]);
                ++pf_qi_;
                continue;
            }
            const int64_t sl = ring_head_;
            const int owner = ring_owner_[(size_t) sl];
            if (owner >= 0) {
                if (pf_done_step_[owner] != step_) {
                    if (need >= 0 && (int) il <= need) {
                        throw error(strf("the stream ring (%lld slots) is too small for layer %u's copies",
                                         (long long) stream_n_, il));
                    }
                    return;  // the slot's layer has not run yet: later
                }
                if (pf_waited_step_[owner] != step_) {
                    kg::stream_wait(cs_, pf_done_[owner]);
                    pf_waited_step_[owner] = step_;
                }
            }
            uint8_t * dst = stream_ + (uint64_t) sl * slot_bytes_;
            const dlayer & d = dl_[il];
            kg::copy_h2d(cs_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
            kg::copy_h2d(cs_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il), down_bytes(il));
            pf_addr_[(size_t) il * NE + e] = dst;
            ring_owner_[(size_t) sl] = (int) il;
            ring_head_ = (ring_head_ + 1) % stream_n_;
            ++pf_copies_;
            ++pf_qi_;
        }
    }

    // the dead lent slots whose set's sequence is shorter than their limit by the margin: free again
    void revive() {
        for (size_t i = 0; i < lent_ptr_.size(); ++i) {
            if (lent_dead_[i] && (lent_set_[i] < 0 ? !arena_busy_
                                                   : lent_limit_[i] >= set_len(lent_set_[i]) + k_lend_margin)) {
                lent_dead_[i] = 0;
                free_slots_.insert(free_slots_.begin(), (int32_t) (n_slots_ + (int64_t) i));
            }
        }
    }
    void clear(dev_seq & s) {
        s.n = 0;
        for (uint32_t il = 0; il < hp_.n_all(); ++il) {
            if (hp_.is_recr(il)) {
                ops_->fill(L_, s.recr[il].conv, 0, 4 * hp_.conv_state_floats());
                ops_->fill(L_, s.recr[il].s, 0, 4 * hp_.ssm_state_floats());
            }
        }
    }
    dev_seq & at(int32_t s) {
        const auto it = seqs_.find(s);
        if (it == seqs_.end()) {
            throw error(strf("no sequence %d", s));
        }
        return it->second;
    }
    const dev_seq & at(int32_t s) const {
        const auto it = seqs_.find(s);
        if (it == seqs_.end()) {
            throw error(strf("no sequence %d", s));
        }
        return it->second;
    }

    // ---- the forward pass

    void mm(const q4_wdesc & w, const float * x, int64_t ldx, int64_t T, float * y, int64_t ldy) {
        if (T == 1 && gemv1_ && w.data) {
            // inside an x8 scope (x8_shared) the products of its x quantize it once, the first of them
            const bool ready = x8_x_ == x && x8_n_ == w.n_in;
            if (kg::gemv1(st_, w.type, w.data, w.row_bytes, w.n_in, w.n_out, x, y, b_.x8, ready)) {
                if (x8_scope_ == x) {
                    x8_x_ = x;
                    x8_n_ = w.n_in;
                }
                return;
            }
        }
        if (T >= 2 && T <= 8 && w.data &&
            kg::gemvn(st_, w.type, w.data, w.row_bytes, w.n_in, w.n_out, x, (int) ldx, (int) T, y, (int) ldy, x8n_)) {
            return;
        }
        q4a_mm a;
        a.w = w;
        a.x = x;
        a.ldx = (int32_t) ldx;
        a.y = y;
        a.ldy = (int32_t) ldy;
        a.T = (int32_t) T;
        ops_->mm(L_, a);
    }
    q4_wdesc rows_w(const uint8_t * p, const gguf_tensor * t) const {
        q4_wdesc w;
        w.type = t->type;
        w.n_in = (int32_t) t->ne[0];
        w.n_out = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        w.data = p;
        return w;
    }
    q4_wdesc slot_w(int32_t s, const gguf_tensor * t, uint64_t off) const {
        q4_wdesc w;
        w.type = t->type;
        w.n_in = (int32_t) t->ne[0];
        w.n_out = (int32_t) t->ne[1];
        w.row_bytes = q4::row_bytes(t->type, t->ne[0]);
        w.data = slots_ + (uint64_t) s * slot_bytes_ + off;
        return w;
    }

    // the products of one x in a row: x8_shared(x) before them, x8_shared(nullptr) after (nothing may write x between)
    void x8_shared(const float * x) {
        x8_scope_ = x;
        x8_x_ = nullptr;
        x8_n_ = 0;
    }

    void gdp(uint32_t il, dev_recr & st, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, h = hp_.ssm_heads, dd = hp_.ssm_state, v = hp_.ssm_v(), r = hp_.ssm_r;
        const int64_t C = hp_.ssm_channels(), K = hp_.ssm_conv;
        const int64_t nq = h * dd, nk = h * dd * r;
        x8_shared(b_.cur);
        mm(d.wq, b_.cur, E, T, b_.qkv, C);
        mm(d.wk, b_.cur, E, T, b_.qkv + nq, C);
        mm(d.wv, b_.cur, E, T, b_.qkv + nq + nk, C);
        mm(d.beta, b_.cur, E, T, b_.beta, h * r);
        mm(d.alpha, b_.cur, E, T, b_.alpha, h);
        mm(d.wg, b_.cur, E, T, b_.gate, h * v);
        x8_shared(nullptr);
        mark(ph_gmm);
        float * hist = nullptr;
        if (verify_) {
            // a verify window: the conv window before, the step's inputs and the states after each input
            ops_->copy(L_, win_conv_[il], st.conv, 4 * hp_.conv_state_floats());
            ops_->copy(L_, win_x_[il], b_.qkv, 4ull * T * C);
            hist = win_s_[il];
        }
        kg::conv_silu(st_, b_.qkv, (int) T, (int) C, (int) K, st.conv, sm.conv1d, b_.mixed);
        mark(ph_gconv);
        kg::gdp_scan(st_, b_.mixed, (int) T, (int) C, (int) h, (int) dd, (int) v, (int) r, b_.beta, b_.alpha, sm.dt_b,
                     sm.ssm_a, hp_.ssm_decay_min, st.s, b_.gout, hist);
        mark(ph_gscan);
        kg::gate_norm(st_, b_.gout, b_.gate, (int) T, (int) h, (int) v, sm.ssm_norm, hp_.rms_eps);
        mm(d.wo, b_.gout, h * v, T, b_.y, E);
    }

    // one attention layer over T inputs at positions n0 .. n0 + T - 1. In a graph capture (dpos_ set) the position is
    // read on the device and the key count is bounded by cap_ (the grids' and the score rows' size)
    void mqa(uint32_t il, dev_attn & c, int64_t n0, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, H = hp_.n_head, D = hp_.head_dim, ID = hp_.idx_dim, IH = hp_.idx_n_head;
        const int32_t * dp = dpos_;
        x8_shared(b_.cur);
        mm(d.wq, b_.cur, E, T, b_.q, H * D);
        // K, V and the indexer key in FP32, then into the int8 cache
        mm(d.wk, b_.cur, E, T, b_.kt, D);
        mm(d.wv, b_.cur, E, T, b_.vt, D);
        mm(d.idx_k, b_.cur, E, T, b_.ikt, ID);
        x8_shared(nullptr);
        kg::layer_norm(st_, b_.ikt, (int) ID, b_.ikt, (int) T, (int) ID, sm.ikn, sm.ikb, hp_.ln_eps);
        kg::quant_rows(st_, b_.kt, (int) T, (int) D, c.k, c.ks, (int) n0, dp);
        kg::quant_rows(st_, b_.vt, (int) T, (int) D, c.v, c.vs, (int) n0, dp);
        kg::quant_rows(st_, b_.ikt, (int) T, (int) ID, c.ik, c.iks, (int) n0, dp);
        const int64_t n_kv = dp ? cap_ : n0 + T, top = hp_.idx_top_k;
        const int ncap = dp ? (int) cap_ : 0;
        const bool sparse = n_kv > top;  // the mask keeps every key of a row with at most top_k of them
        if (sparse) {
            kg::layer_norm(st_, b_.cur, (int) E, b_.xn, (int) T, (int) E, sm.iqn, sm.iqb, hp_.ln_eps);
            mm(d.idx_q_b, b_.xn, E, T, b_.iq, IH * ID);
            mm(d.idx_proj, b_.cur, E, T, b_.iw, IH);
        }
        // the inputs in blocks whose scores (attention and indexer) fit the buffers
        const int64_t per_t = H * n_kv;
        const int64_t tb = std::max<int64_t>(1, std::min<int64_t>({T, b_.sc_n / per_t, b_.isc_n / n_kv}));
        const float scale = 1.0f / std::sqrt((float) D);
        for (int64_t t0 = 0; t0 < T; t0 += tb) {
            const int64_t nt = std::min(tb, T - t0);
            if (sparse) {
                kg::idx_score(st_, b_.iq + t0 * IH * ID, b_.iw + t0 * IH, (int) nt, (int) IH, (int) ID, c.ik, c.iks,
                              (int) (n0 + t0), 1.0f / std::sqrt((float) (ID * IH)), b_.isc, (int) n_kv, dp, ncap);
                kg::topk_mask(st_, b_.isc, (int) nt, (int) n_kv, (int) (n0 + t0), (int) top, b_.keep, (int) n_kv, dp);
            }
            if (dp == nullptr && nt >= 16 &&
                kg::attn_flash(st_, b_.q + t0 * H * D, (int) nt, (int) H, (int) D, c.k, c.ks, c.v, c.vs,
                               (int) (n0 + t0), scale, sparse ? b_.keep : nullptr, (int) n_kv, b_.aout + t0 * H * D)) {
                continue;
            }
            kg::attn_qk(st_, b_.q + t0 * H * D, (int) nt, (int) H, (int) D, c.k, c.ks, (int) (n0 + t0), b_.sc, (int) n_kv,
                        dp, ncap);
            kg::attn_softmax(st_, b_.sc, (int) nt, (int) H, (int) n_kv, (int) (n0 + t0), scale,
                             sparse ? b_.keep : nullptr, (int) n_kv, dp);
            kg::attn_pv(st_, b_.sc, (int) nt, (int) H, (int) n_kv, (int) (n0 + t0), c.v, c.vs, (int) D,
                        b_.aout + t0 * H * D, b_.pvpart, k_pv_part, dp, ncap);
        }
        mm(d.wo, b_.aout, H * D, T, b_.y, E);
    }

    void dense_ffn(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const int64_t E = hp_.n_embd, F = hp_.n_ff[il];
        mm(d.ffn_up, b_.cur, E, T, b_.ffu, F);
        kg::relu2(st_, b_.ffu, T * F, hp_.relu_clamp);
        mm(d.ffn_down, b_.ffu, F, T, b_.y, E);
    }

    void moe(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t E = hp_.n_embd, NE = hp_.n_expert, NU = hp_.n_expert_used, LD = hp_.n_latent;
        const int64_t F = hp_.n_ff_exp[il];
        x8_shared(b_.shortcut);
        mm(d.gate_inp, b_.shortcut, E, T, b_.rlog, NE);
        mm(d.latent_down, b_.shortcut, E, T, b_.lat, LD);
        x8_shared(nullptr);
        if (direct_ && T <= dev_route_max_ && kg::moe_type_ok(d.up_exps->type) && kg::moe_type_ok(d.down_exps->type)) {
            // decode: the routing, the experts and their weighted sum on the device, the experts' rows from the table
            // (VRAM or the bus); the choice goes back to the host after the step (manage)
            kg::route_topk(st_, b_.rlog, (int) T, (int) NE, (int) NU, sm.probs_b_dev, hp_.bias_on_logits,
                           hp_.expert_norm, hp_.expert_scale, b_.dsel, b_.dwts);
            mark(ph_route);
            const uint8_t * const * tab = b_.etab + (size_t) il * 2 * NE;
            if (stage_n_ > 0) {
                // the step's missed experts into VRAM first (wide reads of the bus), the kernels then read them there
                const auto & hr = hrange_[il];
                kg::stage_misses(st_, tab, stage_tab_, b_.dsel, (int) (T * NU), (int) NE, hr.first, hr.second, stage_,
                                 slot_bytes_, max_up_bytes_, up_bytes(il), down_bytes(il), stage_n_);
                tab = stage_tab_;
            }
            kg::moe_up(st_, d.up_exps->type, tab, q4::row_bytes(d.up_exps->type, LD), (int) LD, (int) F, b_.lat,
                       (int) LD, b_.dsel, (int) T, (int) NU, hp_.relu_clamp, b_.eu);
            mark(ph_eup);
            const uint64_t drb = q4::row_bytes(d.down_exps->type, F);
            if (fast_down_ && kg::moe_down_fast_ok(d.down_exps->type, drb)) {
                kg::moe_down_fast(st_, d.down_exps->type, tab + NE, drb, (int) F, (int) LD, b_.eu, b_.dsel, b_.dwts,
                                  (int) T, (int) NU, b_.routed, b_.codes, prec_);
            } else {
                kg::moe_down(st_, d.down_exps->type, tab + NE, drb, (int) F, (int) LD, b_.eu, b_.dsel, b_.dwts,
                             (int) T, (int) NU, b_.routed);
            }
            ops_->copy(L_, h_.selring + (size_t) il * 8 * NU, b_.dsel, 4ull * T * NU);
            sel_n_[il] = (int32_t) T;
            dev_steps_ = T;
            mark(ph_experts);
        } else {
            moe_host(il, T);
        }
        kg::hc_read(st_, b_.routed, (int) T, 1, (int) LD, ones_, sm.routed_norm, hp_.rms_eps, b_.routed);
        // the shared expert on the FFN read, plus the routed part's latent_up
        mm(d.up_sh, b_.cur, E, T, b_.ffu, F);
        kg::relu2(st_, b_.ffu, T * F, hp_.relu_clamp);
        mm(d.down_sh, b_.ffu, F, T, b_.y, E);
        mm(d.latent_up, b_.routed, LD, T, b_.tmp, E);
        kg::add(st_, b_.y, b_.tmp, T * E);
        mark(ph_shared);
    }

    // a prompt step's routed experts: the routing on the host, the experts grouped by expert
    void moe_host(uint32_t il, int64_t T) {
        const dlayer & d = dl_[il];
        const dsmall & sm = sm_[il];
        const int64_t NE = hp_.n_expert, NU = hp_.n_expert_used, LD = hp_.n_latent;
        const int64_t F = hp_.n_ff_exp[il];
        std::vector<std::vector<std::pair<int32_t, float>>> by_e((size_t) NE);
        if (!host_route_) {
            // each input's NU experts and weights on the device (as at decode); only they come back
            kg::route_topk(st_, b_.rlog, (int) T, (int) NE, (int) NU, sm.probs_b_dev, hp_.bias_on_logits,
                           hp_.expert_norm, hp_.expert_scale, b_.psel, b_.pwts);
            ops_->copy(L_, h_.psel, b_.psel, 4ull * T * NU);
            ops_->copy(L_, h_.pwts, b_.pwts, 4ull * T * NU);
            ops_->sync(L_);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t k = 0; k < NU; ++k) {
                    by_e[(size_t) h_.psel[t * NU + k]].push_back({(int32_t) t, h_.pwts[t * NU + k]});
                }
            }
        } else {
        ops_->copy(L_, h_.rlog, b_.rlog, 4ull * T * NE);
        ops_->sync(L_);
        // the routing on the host: each input's NU experts and weights
        vecf p((size_t) NE), sel((size_t) NE);
        std::vector<int32_t> ord((size_t) NE);
        for (int64_t t = 0; t < T; ++t) {
            const float * lg = h_.rlog + t * NE;
            for (int64_t e = 0; e < NE; ++e) {
                p[e] = sigmoid(lg[e]);
                sel[e] = (hp_.bias_on_logits ? lg[e] : p[e]) + sm.probs_b[e];
            }
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + NU, ord.end(),
                              [&](int32_t a, int32_t b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
            float wsum = 0.0f;
            for (int64_t i = 0; i < NU; ++i) {
                wsum += p[ord[i]];
            }
            wsum = std::max(wsum, 6.103515625e-5f);
            for (int64_t i = 0; i < NU; ++i) {
                const int32_t e = ord[i];
                float w = p[e];
                if (hp_.expert_norm) {
                    w /= wsum;
                }
                by_e[(size_t) e].push_back({(int32_t) t, w * hp_.expert_scale});
            }
        }
        }
        // the gathered rows in expert order; each input's NU rows (pos) in expert order too, as the reference sums
        int32_t * rows = h_.idx;
        int32_t * pos = h_.idx + T * NU;
        float * wts = (float *) (h_.idx + 2 * T * NU);
        std::vector<int32_t> fill((size_t) T, 0);
        std::vector<std::pair<int32_t, int32_t>> runs;  // (expert, first gathered row)
        int32_t n = 0;
        for (int64_t e = 0; e < NE; ++e) {
            if (by_e[(size_t) e].empty()) {
                continue;
            }
            runs.push_back({(int32_t) e, n});
            for (const auto & u : by_e[(size_t) e]) {
                rows[n] = u.first;
                const int32_t k = fill[(size_t) u.first]++;
                pos[u.first * NU + k] = n;
                wts[u.first * NU + k] = u.second;
                ++n;
            }
        }
        ops_->copy(L_, b_.rows, rows, 4ull * T * NU);
        ops_->copy(L_, b_.pos, pos, 4ull * T * NU);
        ops_->copy(L_, b_.wts, wts, 4ull * T * NU);
        kg::gather_rows(st_, b_.lat, b_.rows, n, (int) LD, b_.gath);
        mark(ph_route);
        // the cache: this layer's experts get this tick; the uploads queue on the compute stream before the products
        const uint64_t tick = ++tick_;
        int ring_used = 0;
        const size_t tab0 = (size_t) il * 2 * NE;
        std::vector<const uint8_t *> upp(runs.size()), dnp(runs.size());
        int64_t n_stream = 0;
        for (size_t i = 0; i < runs.size(); ++i) {
            const int32_t e = runs[i].first;
            if (direct_) {
                // resident: its slot; else a DMA copy into the stream area for this step. manage() moves experts
                // into the cache after the step
                note_use(il, e, (int) by_e[(size_t) e].size());
                if (slot_of_[(size_t) il * NE + e] >= 0) {
                    upp[i] = htab_[tab0 + e];
                    dnp[i] = htab_[tab0 + NE + e];
                } else if (pf_on_) {
                    // copied ahead on the copy stream (pf_pump): waited for below
                    uint8_t * dst = pf_addr_[(size_t) il * NE + e];
                    if (!dst) {
                        throw error(strf("layer %u expert %d: not copied ahead", il, e));
                    }
                    upp[i] = dst;
                    dnp[i] = dst + max_up_bytes_;
                } else {
                    uint8_t * dst = stream_ + (uint64_t) (n_stream++) * slot_bytes_;
                    kg::copy_h2d(st_, dst, d.up_exps->data + (uint64_t) e * up_bytes(il), up_bytes(il));
                    kg::copy_h2d(st_, dst + max_up_bytes_, d.down_exps->data + (uint64_t) e * down_bytes(il),
                                 down_bytes(il));
                    upp[i] = dst;
                    dnp[i] = dst + max_up_bytes_;
                }
                h_.etab[tab0 + e] = upp[i];
                h_.etab[tab0 + NE + e] = dnp[i];
            } else {
                const int32_t sl = expert_slot(il, e, tick, ring_used);
                upp[i] = slots_ + (uint64_t) sl * slot_bytes_;
                dnp[i] = upp[i] + max_up_bytes_;
                h_.etab[tab0 + e] = upp[i];
                h_.etab[tab0 + NE + e] = dnp[i];
            }
        }
        // the step's table (the grouped launch reads it): its own, so the managed one stays as it is
        ops_->copy(L_, b_.ptab + tab0, h_.etab + tab0, 8ull * 2 * NE);
        if (pf_on_) {
            pf_pump(il);  // (every copy of this layer queued, its ready event recorded)
            kg::stream_wait(st_, pf_ready_[il]);
        }
        mark(ph_upload);
        // the experts in groups whose gathered rows fit the intermediate buffer (eu_rows_ rows): every expert's
        // weights are read once a step whatever the step's length
        const size_t tl0 = (size_t) il * 3 * (k_chunk * NU + NE);
        int32_t * tl = h_.tiles + tl0;
        int32_t n_tiles_all = 0;
        auto run_end = [&](size_t i) { return i + 1 < runs.size() ? runs[i + 1].second : n; };
        for (size_t ia = 0; ia < runs.size();) {
            const int32_t g0 = runs[ia].second;
            size_t ib = ia + 1;
            while (ib < runs.size() && run_end(ib) - g0 <= b_.eu_rows) {
                ++ib;
            }
            const int32_t gn = run_end(ib - 1) - g0;
            if (grouped_) {
                // one launch a pass: tiles of at most 64 gathered rows of one expert, the expert's rows from the table
                int32_t * gt = tl + 3 * n_tiles_all;
                int32_t n_tiles = 0;
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t e = runs[i].first, r0 = runs[i].second - g0;
                    const int32_t rn = run_end(i) - runs[i].second;
                    for (int32_t c = 0; c < rn; c += 64) {
                        gt[3 * n_tiles] = e;
                        gt[3 * n_tiles + 1] = r0 + c;
                        gt[3 * n_tiles + 2] = std::min(64, rn - c);
                        ++n_tiles;
                    }
                }
                int32_t * dt = b_.tiles + tl0 + 3 * n_tiles_all;
                n_tiles_all += n_tiles;
                ops_->copy(L_, dt, gt, 4ull * 3 * n_tiles);
                q4a_mm a;
                a.w = slot_w(0, d.up_exps, 0);
                a.w.data = nullptr;
                a.w.experts = b_.ptab + tab0;
                a.x = b_.gath + (int64_t) g0 * LD;
                a.ldx = (int32_t) LD;
                a.y = b_.eu;
                a.ldy = (int32_t) F;
                a.T = gn;
                a.cols = b_.ident;
                a.tiles = dt;
                a.n_tiles = n_tiles;
                ops_->mm(L_, a);
                kg::relu2(st_, b_.eu, (int64_t) gn * F, hp_.relu_clamp);
                a.w = slot_w(0, d.down_exps, 0);
                a.w.data = nullptr;
                a.w.experts = b_.ptab + tab0 + NE;
                a.x = b_.eu;
                a.ldx = (int32_t) F;
                a.y = b_.eo + (int64_t) g0 * LD;
                a.ldy = (int32_t) LD;
                ops_->mm(L_, a);
            } else {
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t r0 = runs[i].second;
                    mm(rows_w(upp[i], d.up_exps), b_.gath + (int64_t) r0 * LD, LD, run_end(i) - r0,
                       b_.eu + (int64_t) (r0 - g0) * F, F);
                }
                kg::relu2(st_, b_.eu, (int64_t) gn * F, hp_.relu_clamp);
                for (size_t i = ia; i < ib; ++i) {
                    const int32_t r0 = runs[i].second;
                    mm(rows_w(dnp[i], d.down_exps), b_.eu + (int64_t) (r0 - g0) * F, F, run_end(i) - r0,
                       b_.eo + (int64_t) r0 * LD, LD);
                }
            }
            ia = ib;
        }
        kg::combine_rows(st_, b_.eo, b_.pos, b_.wts, (int) T, (int) NU, (int) LD, b_.routed);
        if (pf_on_) {
            // the layer's copied experts are read: their ring slots may take the next layers' copies
            kg::event_record(st_, pf_done_[il]);
            pf_done_step_[il] = step_;
            pf_pump(-1);
        }
        mark(ph_experts);
        (void) sm;
        // the staging ring is reused by the next layer: its copies must be done before the host refills it
        if (ring_used > 0) {
            ops_->sync(L_);
        }
    }

    void forward(dev_seq & s, const int32_t * tok, int64_t T, int logits, vecf & lg) {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        const int64_t n0 = s.n;
        const gguf_tensor * emb = m_.tok_embd();
        const uint64_t erb = q4::row_bytes(emb->type, E);
        ops_->sync(L_);  // the pinned embedding rows may still be read by the last call's copy
        reclaim(s.kvset, s.n + T);
        // the step's buffers: a decode step's own, a prompt step's in the arena (its experts out first)
        if (direct_ && T <= small_T_) {
            if (arena_busy_ && n_arena_ > 0) {
                arena_busy_ = false;  // (manage() hands its slots out again)
            }
            b_ = b_small_;
        } else {
            arena_claim();
            b_ = b_big_;
        }
        ++step_;
        pf_start(T);
        dev_steps_ = 0;
        for (int64_t t = 0; t < T; ++t) {
            q4::dequantize_row(emb->type, emb->data + (uint64_t) tok[t] * erb, h_.emb + t * E, E);
        }
        if (T == 1 && logits && use_graph()) {
            decode_graph(s, lg);
            return;
        }
        struct mtp_after {  // the MTP block over the step's pairs, after the trunk and its head, before manage()
            gpu_backend * b;
            dev_seq &     s;
            int64_t       n0, T;
            bool          done = false;
            void          run() {
                if (!done && b->mtp_on_) {
                    b->mtp_catchup(s, n0, T);
                }
                done = true;
            }
        } ma{this, s, n0, T};
        ops_->copy(L_, b_.emb, h_.emb, 4ull * T * E);
        trunk(s, T);
        s.n += T;
        if (!logits) {
            ma.run();
            if (direct_) {
                manage(dev_steps_);
            }
            return;
        }
        const int64_t t0 = logits == 1 ? T - 1 : 0, nr = T - t0;
        struct head_mark {
            gpu_backend * b;
            ~head_mark() { b->mark(ph_head); }
        } hm{this};
        kg::hc_read(st_, b_.S + t0 * H * E, (int) nr, (int) H, (int) E, head_read_, out_norm_, hp_.rms_eps, b_.cur);
        const int64_t nv = hp_.n_vocab;
        for (int64_t r0 = 0; r0 < nr; r0 += k_head_rows) {
            const int64_t rn = std::min(k_head_rows, nr - r0);
            mm(out_, b_.cur + r0 * E, E, rn, b_.logits, nv);
            if (am_only_) {
                head_argmax(rn);
                continue;
            }
            ops_->copy(L_, h_.logits, b_.logits, 4ull * rn * nv);
            ops_->sync(L_);
            lg.insert(lg.end(), h_.logits, h_.logits + rn * nv);
        }
        ma.run();
        if (direct_) {
            manage(dev_steps_);
        }
    }

    // A decode step (one input, its logits) as a replayed graph: the whole trunk and the head, captured once per
    // sequence and key-count bucket (a power of two: the attention grids' size), the position read on the device.
    // Nothing in it waits for the host: the routing is the device's, the cache moves between steps (manage).
    bool use_graph() const { return graphs_ && direct_ && dev_route_max_ >= 1 && !prof_; }
    void decode_graph(dev_seq & s, vecf & lg) {
        const int64_t E = hp_.n_embd, H = hp_.hc, nv = hp_.n_vocab;
        *h_.pos = (int32_t) s.n;
        ops_->copy(L_, b_.emb, h_.emb, 4ull * E);
        ops_->copy(L_, b_.dpos, h_.pos, 4);
        int64_t cap = 256;
        while (cap < s.n + 1) {
            cap *= 2;
        }
        cap = std::min<int64_t>(cap, info_.n_ctx);
        const auto key = std::make_pair((const void *) &s, cap);
        auto it = graphs_of_.find(key);
        if (it == graphs_of_.end()) {
            dpos_ = b_.dpos;
            cap_ = cap;
            ops_->graph_begin(L_);
            try {
                trunk(s, 1);
                kg::hc_read(st_, b_.S, 1, (int) H, (int) E, head_read_, out_norm_, hp_.rms_eps, b_.cur);
                mm(out_, b_.cur, E, 1, b_.logits, nv);
            } catch (...) {
                dpos_ = nullptr;
                (void) ops_->graph_end(L_);
                throw;
            }
            dpos_ = nullptr;
            it = graphs_of_.emplace(key, ops_->graph_end(L_)).first;
        }
        ops_->graph_launch(L_, it->second);
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            sel_n_[il] = hp_.is_moe(il) ? 1 : 0;  // (the replay copies each MoE layer's routing back, as captured)
        }
        if (am_only_) {
            head_argmax(1);
        } else {
            ops_->copy(L_, h_.logits, b_.logits, 4ull * nv);
            ops_->sync(L_);
            lg.insert(lg.end(), h_.logits, h_.logits + nv);
        }
        s.n += 1;
        if (mtp_on_) {
            mtp_catchup(s, s.n - 1, 1);
        }
        manage(1);
    }
    // the greedy argmax of the rn rows in b_.logits (the lowest index of the largest, as std::max_element) into
    // am_rows_: 12 bytes a row back instead of the row
    void head_argmax(int64_t rn) {
        const int64_t nv = hp_.n_vocab;
        for (int64_t r = 0; r < rn; ++r) {
            kg::top1(st_, b_.logits + r * nv, (int) nv, b_.dwts + 3 * r);
        }
        ops_->copy(L_, h_.logits, b_.dwts, 12ull * rn);
        ops_->sync(L_);
        for (int64_t r = 0; r < rn; ++r) {
            const float m = h_.logits[3 * r + 1];
            am_rows_.push_back(std::isfinite(m) ? (int32_t) h_.logits[3 * r] : -1);
        }
    }
    void drop_graphs(const dev_seq & s) {
        for (auto it = graphs_of_.begin(); it != graphs_of_.end();) {
            if (it->first.first == (const void *) &s) {
                ops_->graph_free(it->second);
                it = graphs_of_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // the layers over T inputs whose embedding rows are in b_.emb
    void trunk(dev_seq & s, int64_t T) {
        const int64_t E = hp_.n_embd, H = hp_.hc;
        kg::hc_fill(st_, b_.S, (int) T, (int) H, (int) E, b_.emb);
        mark(ph_embed);
        for (uint32_t il = 0; il < hp_.n_layer; ++il) {
            const dsmall & sm = sm_[il];
            kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_read, sm.attn_norm, hp_.rms_eps, b_.cur);
            if (hp_.is_moe(il)) {
                kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_moe_read, sm.pre_exp_norm, hp_.rms_eps,
                            b_.shortcut);
            }
            mark(ph_hc);
            if (hp_.is_recr(il)) {
                gdp(il, s.recr[il], T);
                mark(ph_gdp);
            } else {
                mqa(il, s.attn[il], s.n, T);
                mark(ph_attn);
            }
            kg::hc_write(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_attn_mix, sm.hc_attn_write, b_.y);
            if (hp_.has_ffn(il)) {
                kg::hc_read(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_ffn_read, sm.ffn_norm, hp_.rms_eps, b_.cur);
                mark(ph_hc);
                if (hp_.is_moe(il)) {
                    moe(il, T);
                } else {
                    dense_ffn(il, T);
                    mark(ph_dense);
                }
                kg::hc_write(st_, b_.S, (int) T, (int) H, (int) E, sm.hc_ffn_mix, sm.hc_ffn_write, b_.y);
                mark(ph_hc);
            }
        }
        (void) s;
    }

    // the phase profile: mark(p) waits for the device and books the time since the last mark to p
    void mark(int p) {
        if (!prof_) {
            return;
        }
        if (prof_gpu_) {
            // NC_PROF=2: a timestamp on the stream, no wait; prof_flush() books them
            if (ev_used_ == ev_.size()) {
                ev_.push_back(kg::event_new());
            }
            kg::event_record(st_, ev_[ev_used_]);
            ev_ph_.resize(ev_.size());
            ev_ph_[ev_used_++] = p;
            if (ev_used_ >= 4096) {
                prof_flush();
            }
            return;
        }
        ops_->sync(L_);
        const auto now = std::chrono::steady_clock::now();
        prof_t_[p] += std::chrono::duration<double>(now - prof_last_).count();
        prof_last_ = now;
    }
    void prof_flush() {
        if (!prof_gpu_ || ev_used_ == 0) {
            return;
        }
        ops_->sync(L_);
        for (size_t i = 1; i < ev_used_; ++i) {
            prof_t_[ev_ph_[i]] += 1e-3 * kg::event_ms(ev_[i - 1], ev_[i]);
        }
        // the last stays the first of the next round
        std::swap(ev_[0], ev_[ev_used_ - 1]);
        ev_used_ = 1;
    }
    bool prof_ = false, prof_gpu_ = false;
    std::vector<void *> ev_;
    std::vector<int> ev_ph_;
    size_t ev_used_ = 0;
    double prof_t_[ph_n] = {};
    std::chrono::steady_clock::time_point prof_last_ = std::chrono::steady_clock::now();

    struct dbufs {
        float *S, *cur, *shortcut, *y, *tmp, *emb, *qkv, *mixed, *beta, *alpha, *gate, *gout;
        float *kt = nullptr, *vt = nullptr, *ikt = nullptr, *pvpart = nullptr, *codes = nullptr;
        float *q, *aout, *iq, *iw, *xn, *ffu, *rlog, *lat, *routed, *gath, *eu, *eo, *wts, *sc, *isc, *logits;
        int32_t *rows, *pos, *ident, *tiles, *dsel, *upd_idx, *dpos;
        int32_t * psel = nullptr;  // a prompt step's routing (device top-k)
        float * hm = nullptr, * mres = nullptr;  // the MTP block's
        float * pwts = nullptr;
        void * x8 = nullptr;
        float * dwts;
        const uint8_t ** upd_val;
        const uint8_t ** ptab;  // a prompt step's table (the same layout)
        const uint8_t ** etab;  // [layer][up 512 | down 512]: the device address of each cached expert's rows
        uint8_t * keep;
        int64_t sc_n = 0, isc_n = 0;  // the score buffers' floats
        int32_t eu_rows = 0;          // the routed experts' intermediate rows a launch
    };
    struct hbufs {
        float *emb, *rlog, *isc, *logits;
        int32_t * idx, * tiles, * selring, * upd_idx, * pos, * psel;
        float * pwts;
        const uint8_t ** etab, ** upd_val;
        uint8_t * keep;
    };

    const model &                m_;
    const hparams &              hp_;
    gpu_options                  o_;
    std::unique_ptr<q4_dev_ops>  ops_;
    q4g_ops_base *               base_ = nullptr;
    q4_launch                    L_{0, q4_queue_compute};
    void *                       st_ = nullptr;
    q4::backend_info             info_;
    q4::backend_counters         counters_;
    std::vector<dsmall>          sm_;
    std::vector<dlayer>          dl_;
    float *                      out_norm_ = nullptr, * head_read_ = nullptr, * ones_ = nullptr;
    q4_wdesc                     out_;
    dbufs                        b_{};
    hbufs                        h_{};
    std::vector<std::pair<void *, q4_mem>> allocs_;
    uint8_t *                    staging_ = nullptr;
    uint64_t                     staging_bytes_ = 0;
    uint64_t                     dense_dev_ = 0, vram_used_ = 0;
    uint64_t                     vb_weights_ = 0, vb_act_ = 0, vb_kv_ = 0, vb_pool_ = 0;  // vram_line()'s parts
    // the expert cache
    uint8_t *                    slots_ = nullptr, * stream_ = nullptr;
    uint64_t                     slot_bytes_ = 0, max_up_bytes_ = 0, up_off_ = 0;
    int64_t                      n_slots_ = 0;
    int                          ring_n_ = 1;
    std::vector<int64_t>         slot_key_;
    std::vector<uint64_t>        slot_tick_;
    std::vector<int32_t>         slot_of_, free_slots_;
    uint64_t                     tick_ = 0, uploads_ = 0;
    bool                         direct_ = false, fast_ = false, grouped_ = true;
    std::map<const gguf_tensor *, const uint8_t *> hdev_;  // an expert tensor's rows at their device address
    std::vector<const uint8_t *> htab_;                     // the host's copy of the expert table
    std::vector<float>           score_;                    // [layer][expert]: uses, decaying
    std::vector<uint64_t>        used_step_;                // [layer][expert]: the last step that used it
    uint64_t                     step_ = 0;
    int                          adapt_ = 16, adapt_pp_ = 512;
    int64_t                      dev_steps_ = 0;
    int64_t                      k_chunk = k_chunk_def;
    const int32_t *              dpos_ = nullptr;
    const float *                x8_scope_ = nullptr, * x8_x_ = nullptr;  // x8_shared()
    int64_t                      x8_n_ = 0;
    std::vector<std::vector<dev_attn>> kv_sets_;  // the sequences' K/V buffers (alloc_kv_sets)
    std::vector<int32_t>         kv_owner_;       // the sequence holding each set (-1: none)
    std::vector<uint8_t *>       lent_ptr_;       // the lent slots (index n_slots_ + i): where, the longest sequence
    std::vector<int64_t>         lent_limit_;     // of their set they stay valid with, their set, dead (in K/V use)
    std::vector<int>             lent_set_;
    std::vector<char>            lent_dead_;
    uint64_t                     lent_reclaims_ = 0;
    int64_t                      stream_n_ = 0;
    dbufs                     b_small_{}, b_big_{};  // the step buffers: decode, prompt (in the arena)
    int64_t                      small_T_ = 8;
    bool                         mtp_on_ = false;
    bool                         verify_ = false;
    // NC_STAGE=n (default 40, 0: off): VRAM slots a decode step's missed experts are copied into before use
    int                          stage_n_ = 0;
    uint8_t *                    stage_ = nullptr;
    const uint8_t **             stage_tab_ = nullptr;
    std::vector<std::pair<const uint8_t *, const uint8_t *>> hrange_;  // a layer's up rows on the host (device address)
    bool                         am_only_ = false;  // append(): the argmax rows only (fast_greedy_argmax)
    std::vector<int32_t>         am_rows_;
    // NC_MTPT=1: the MTP block's times (synced), printed at exit
    bool                         mtpt_ = std::getenv("NC_MTPT") != nullptr;
    double                       mtpt_cu_[9] = {}, mtpt_blk_ = 0, mtpt_head_ = 0, mtpt_wait_[2] = {}, mtpt_wk_ = 0;
    int64_t                      mtpt_cn_[9] = {}, mtpt_dn_ = 0;
    struct mtpt_print {
        const gpu_backend * b;
        ~mtpt_print() {
            if (!b->mtpt_) return;
            std::fprintf(stderr, "MTP block: draft steps %lld, block %.2f ms, head %.2f ms each\n", (long long) b->mtpt_dn_,
                         1e3 * b->mtpt_blk_ / std::max<int64_t>(1, b->mtpt_dn_), 1e3 * b->mtpt_head_ / std::max<int64_t>(1, b->mtpt_dn_));
            std::fprintf(stderr, "  the wait at a round's first draft %.2f s, after window_keep %.2f s\n", b->mtpt_wait_[1], b->mtpt_wk_);
            for (int t = 1; t <= 8; ++t)
                if (b->mtpt_cn_[t]) std::fprintf(stderr, "  catch-up T=%d: %lld, %.2f ms each\n", t, (long long) b->mtpt_cn_[t], 1e3 * b->mtpt_cu_[t] / b->mtpt_cn_[t]);
        }
    } mtpt_pr_{this};  // the append in progress keeps a verify window's states
    int32_t                      win_seq_ = -1;
    int64_t                      win_n0_ = 0, win_T_ = 0;
    std::vector<float *>         win_s_, win_conv_, win_x_;
    float *                      win_h_ = nullptr;
    void *                       x8n_ = nullptr;  // gemvn's int8 inputs
    float *                      mtp_ne_ = nullptr, * mtp_nh_ = nullptr, * mtp_on_norm_ = nullptr;
    q4_wdesc                     mtp_eh_{};
    int32_t                      draft_k_ = 0;
    static constexpr int32_t     SPEC_ROWS = 16;
    std::vector<int32_t>         sel_n_;  // the decode routing's rows a layer holds in h_.selring this step
    bool                         host_route_ = false;  // NC_HOSTROUTE=1: a prompt step's top-k on the host
    uint8_t *                    arena_ = nullptr;
    uint64_t                     arena_bytes_ = 0;
    int64_t                      n_arena_ = 0;
    bool                         arena_busy_ = true;   // a prompt step holds the arena (its slots dead)
    // background moves at decode (pend_*): the copies on the copy stream, the table switched when they are done
    std::vector<std::pair<int32_t, int64_t>> pend_;    // (slot, key)
    std::vector<char>            pend_key_;
    void *                       pend_ev_ = nullptr, * tbl_ev_ = nullptr;   // the stream ring's slots (NC_STREAM_SLOTS, at least n_expert)
    void *                       cs_ = nullptr;   // the copy stream (pf_*)
    std::vector<void *>          pf_ready_, pf_done_;
    std::vector<uint64_t>        pf_done_step_, pf_waited_step_;
    std::vector<uint8_t *>       pf_addr_;
    std::vector<int>             ring_owner_;
    std::vector<std::pair<uint32_t, int32_t>> pf_queue_;
    size_t                       pf_qi_ = 0;
    int64_t                      ring_head_ = 0, pf_min_ = 512;
    uint64_t                     pf_copies_ = 0;
    bool                         pf_on_ = false;  // a graph capture: the position on the device
    bool                         graphs_ = true;
    std::map<std::pair<const void *, int64_t>, int> graphs_of_;  // (sequence, key bucket) -> captured decode step
    int64_t                      cap_ = 0;         // and the key count its grids are sized for
    bool                         fakehit_ = false, fast_down_ = true;
    bool                         gemv1_ = !std::getenv("NC_GEMV1") || std::atoi(std::getenv("NC_GEMV1")) != 0;
    int                          prec_ = 1;
    int64_t                      dev_route_max_ = std::getenv("NC_DEVROUTE") ? std::atoi(std::getenv("NC_DEVROUTE")) : 8;           // inputs of this step routed on the device (0: the host)
    std::vector<const void *>    registered_;
    std::map<int32_t, dev_seq>   seqs_;
    std::map<int32_t, dev_rp>    rps_;
    uint64_t                     fixed_ = 0, per_input_ = 0;
};

}  // namespace

std::string gpu_vram_line(const q4::backend & be) {
    const auto * g = dynamic_cast<const gpu_backend *>(&be);
    return g ? g->vram_line() : std::string();
}

std::unique_ptr<q4::backend> make_gpu_backend(const model & m, const gpu_options & o) {
    return std::unique_ptr<q4::backend>(new gpu_backend(m, o));
}

}  // namespace nc
