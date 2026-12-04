// Project Maya - qwen4moe
//
// q4_dev_backend.cpp - the q4::backend contract (q4_backend.h) over any q4_dev_ops (docs/qwen4moe/GPU_DESIGN.md 3.9;
// row G12 of section 8): sequences as state slots and KV pages, appends cut into steps (q4_step_builder, then the
// schedule of q4_dev_forward.cpp), logits rows read back, restore points, taps. make_dev_backend runs it over the
// q4_dev_ops it is given: the CUDA/HIP one (gpu/q4g_backend.cu: make_gpu_backend), or the CPU emulation's in the tests.
//
// Step 1 of G12 (one device; the routed experts that do not fit VRAM in RAM or read from the drive, and the KV pages
// in RAM from 64K up: q4_dev_tiers.h): F32, F16 and Q8_0 KV; token inputs (embedding rows are refused: the
// backend says embd_input = false); restore points are host copies of the state block; the MTP block of the model
// file alongside the trunk and draft()/draft_p() as one draft step per token (design 6.4; the draft sampler on the
// host, over the logits row read back); no state_io.

#include "q4_dev_forward.h"
#include "q4_dev_tiers.h"
#include "q4_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <string>

namespace {

using q4::error;

std::string fmt_mib(uint64_t b) {
    return std::to_string((b + (1u << 19)) >> 20) + " MiB";
}

class dev_backend final : public q4::backend {
  public:
    dev_backend(const q4::model & m, const q4::gpu_backend_options & opt, std::unique_ptr<q4_dev_ops> ops) :
        m_(m), opt_(opt), ops_(std::move(ops)) {
        const q4::hparams & hp = m.hp();
        if (!ops_ || ops_->n_devices() < 1) {
            throw error("GPU backend: no device");
        }
        fb_ = dynamic_cast<q4_dev_fb *>(ops_.get());
        if (fb_ == nullptr) {
            throw error("GPU backend: the device library has no fallback kernels");
        }
        if (opt.kv_type == "f32") {
            kv_type_ = q4::T_F32;
        } else if (opt.kv_type == "f16") {
            kv_type_ = q4::T_F16;
        } else if (opt.kv_type == "q8") {
            kv_type_ = q4::T_Q8_0;
        } else {
            throw error("GPU backend: unknown KV type " + opt.kv_type + " (f16, q8 or f32)");
        }
        if (opt.n_ctx < 1 || opt.n_seq_max < 1 || opt.n_ubatch < 1) {
            throw error("GPU backend: n_ctx, n_seq_max and n_ubatch must be at least 1");
        }
        if (hp.n_expert == 0) {
            throw error("GPU backend: a model without routed experts is not supported");
        }
        const q4_dev_info di = ops_->info(0);
        fb_->set_fast(!opt.repeatable && std::getenv("MAYA_Q4_GPU_FAST") != nullptr);
        L_   = q4_launch{0, q4_queue_compute};
        Tc_  = (int32_t) std::min<uint32_t>(opt.n_ubatch, 4096);
        n_s_ = opt.n_seq_max;

        // the MTP block (6.4): the block of the model file only (a separate MTP file drafts with its own embedding
        // and output, which the plan does not hold yet)
        mtp_ = opt.mtp;
        if (mtp_ && !m.has_mtp()) {
            throw error("GPU backend: MTP was requested, but " + m.mtp_note());
        }
        if (mtp_ && (m.w().mtp_tok_embd != m.w().tok_embd || m.w().mtp_output != m.w().output)) {
            throw error("GPU backend: an MTP block from a separate file is not built yet (its own embedding and output)");
        }

        // state slots, KV pages, the record, the scratch: planned first, the weights get the memory they leave
        sl_       = q4_plan_state(hp, 0, (int32_t) hp.n_layer, true, mtp_, kv_type_);
        kl_       = q4_plan_kv(hp, 0, (int32_t) hp.n_layer, mtp_, kv_type_);
        max_pg_   = (int32_t) ((opt.n_ctx + kl_.page_cells - 1) / kl_.page_cells);
        pages_.reset(new q4_kv_pages(n_s_ * max_pg_, kl_.page_cells, n_s_, max_pg_));
        q4_step_options so;
        so.tok_rows = true;
        so.n_slots  = n_s_;
        builder_.reset(new q4_step_builder(m, Tc_, false, so, nullptr));
        const q4_step_layout & lay = builder_->layout();
        const int64_t  k0      = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const int64_t  np      = hp.kpool > 0 ? opt.n_ctx / hp.kpool + 1 : 0;
        out_cap_               = std::min<int32_t>(64, Tc_);
        const uint64_t b_state = sl_.slot_bytes * (uint64_t) n_s_;
        const uint64_t b_pages = kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_ptab  = sizeof(int32_t) * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_i32   = sizeof(int32_t) * (uint64_t) (Tc_ * (k0 + np));
        const uint64_t b_f32   = sizeof(float) * (uint64_t) (Tc_ * k0);
        const uint64_t b_logit = sizeof(float) * (uint64_t) out_cap_ * hp.n_vocab;
        const std::vector<uint64_t> b_bufs = q4_dev_forward_bufs(m, Tc_, opt.n_ctx, mtp_);
        rec_h_.assign(lay.bytes + 16, 0);
        const uint64_t kv_bytes = b_pages;

        // weights on device 0 (the token embedding stays on the host: its rows come in the record); the routed
        // experts that do not fit VRAM in RAM or on the drive (q4_dev_tiers.h), the KV pages in RAM from 64K up
        q4w_options wo;
        wo.mtp     = mtp_;
        wo.embd    = 0;
        wo.backend = di.backend;
        const q4_mem_knobs knobs = q4_mem_knobs_env();
        const q4_mem_split ms =
            q4_mem_plan(m, wo, di, opt.vram_reserve, opt.ram_experts, dev_need(m, lay.bytes, kv_bytes), knobs, plan_);
        q4w_upload(*ops_, plan_);
        tiers_.reset(new q4_expert_tiers(*ops_, plan_, Tc_, ms.hot, opt.lane_threads));
        tiers_->profile_out = knobs.profile_out;

        f_.ops       = ops_.get();
        f_.fb        = fb_;
        f_.m         = &m;
        f_.plan      = &plan_;
        f_.lay       = &lay;
        f_.sl        = &sl_;
        f_.kl        = &kl_;
        f_.L         = L_;
        f_.T_cap     = Tc_;
        f_.n_ctx     = (int32_t) opt.n_ctx;
        f_.max_pages = max_pg_;
        f_.n_slots   = n_s_;
        f_.mtp       = mtp_;
        f_.tiers     = tiers_.get();
        f_.rec       = static_cast<uint8_t *>(take(lay.bytes));
        f_.state     = static_cast<uint8_t *>(take(b_state));
        ops_->fill(L_, f_.state, 0, (size_t) b_state);
        if (kl_.page_bytes > 0) {
            f_.pages = static_cast<uint8_t *>(ms.kv_ram ? tiers_->map_alloc(kv_bytes) : take(kv_bytes));
        }
        f_.page_tab = static_cast<int32_t *>(take(b_ptab));
        upload_pages(true);
        f_.dev_i32 = static_cast<int32_t *>(take(b_i32));
        f_.dev_f32 = static_cast<float *>(take(b_f32));
        f_.logits  = static_cast<float *>(take(b_logit));
        for (uint64_t n : b_bufs) {
            f_.buf.push_back(static_cast<float *>(take(n * sizeof(float))));
        }
        ops_->sync(L_);

        seqs_.resize((size_t) n_s_);
        info_.name          = di.backend;
        info_.description   = di.name + " (" + di.arch + "), " + opt.kv_type + " KV, weights " +
                            fmt_mib(plan_.dev_bytes.empty() ? 0 : plan_.dev_bytes[0]) + " in VRAM, step 1 kernels";
        uint64_t n_tier[3] = {0, 0, 0};  // trunk experts per tier
        for (uint32_t il = 0; il < hp.n_layer && il < plan_.host.layers.size(); ++il) {
            for (q4w_tier t : plan_.host.layers[il].expert_tier) {
                ++n_tier[(int) t];
            }
        }
        if (tiers_->n_ram() + tiers_->n_file() > 0) {
            info_.description += ", routed experts " + std::to_string(tiers_->n_vram()) + " in VRAM, " +
                                 std::to_string(tiers_->n_ram()) + " in RAM (" + fmt_mib(tiers_->ram_bytes()) + ")";
            if (tiers_->n_file() > 0) {
                info_.description += ", " + std::to_string(tiers_->n_file()) +
                                     " read from the drive when picked (slower; ring " +
                                     fmt_mib(tiers_->ring_bytes()) + ")";
            }
        }
        info_.n_vocab      = hp.n_vocab;
        info_.n_embd        = hp.n_embd;
        info_.n_ctx         = opt.n_ctx;
        info_.n_seq_max     = n_s_;
        info_.n_threads     = 1;
        info_.kv_type       = opt.kv_type;
        info_.experts_total = (uint64_t) hp.n_layer * hp.n_expert;
        info_.experts_vram  = n_tier[0];
        info_.experts_ram   = n_tier[1];
        info_.embd_input    = false;
        info_.mtp           = mtp_;
        if (mtp_) {
            info_.description += ", MTP block";
        }
        for (const std::string & n : ms.notes) {  // the memory plan's notes (the KV pages in RAM among them)
            info_.description += "; " + n;
        }
    }

    ~dev_backend() override {
        try {
            ops_->sync(L_);
        } catch (...) {
        }
        for (void * p : allocs_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        for (void * p : taps_dev_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        try {
            tiers_.reset();  // the RAM tier, the ring, the KV pages in RAM (and the profile when asked)
        } catch (...) {
        }
        try {
            q4w_release(*ops_, plan_);
        } catch (...) {
        }
    }

    const q4::backend_info & info() const override { return info_; }

    q4::backend_memory memory() const override {
        q4::backend_memory b;
        for (uint64_t x : plan_.dev_bytes) {
            b.weights += x;
        }
        b.weights += plan_.host_bytes + plan_.ram_bytes + plan_.file_bytes;
        b.state_per_seq = sl_.slot_bytes;
        b.kv_per_input  = kl_.page_cells > 0 ? kl_.page_bytes / (uint64_t) kl_.page_cells : 0;
        for (int32_t s = 0; s < n_s_; ++s) {
            if (seqs_[(size_t) s].used) {
                b.sequences += sl_.slot_bytes + (uint64_t) pages_->n_pages(s) * kl_.page_bytes;
            }
        }
        b.restore_points = (uint64_t) rps_.size() * sl_.slot_bytes;
        b.vram_used      = alloc_bytes_;
        for (uint64_t x : plan_.dev_bytes) {
            b.vram_used += x;
        }
        b.ram_used = b.restore_points + tiers_->ram_bytes() + tiers_->ring_bytes() + tiers_->map_bytes();
        return b;
    }

    q4::backend_counters counters() const override {
        q4::backend_counters c = counters_;
        c.expert_hits          = tiers_->hits();  // the drive tier's ring
        c.expert_lookups       = tiers_->lookups();
        return c;
    }

    int32_t seq_new() override {
        for (int32_t s = 0; s < n_s_; ++s) {
            if (!seqs_[(size_t) s].used) {
                seqs_[(size_t) s].used = true;
                clear(s);
                return s;
            }
        }
        throw error("GPU backend: " + std::to_string(n_s_) + " sequences exist already");
    }

    void seq_free(int32_t seq) override {
        check_seq(seq);
        clear(seq);
        seqs_[(size_t) seq].used = false;
    }

    void seq_clear(int32_t seq) override {
        check_seq(seq);
        clear(seq);
    }

    void seq_copy(int32_t src, int32_t dst) override {
        check_seq(src);
        check_seq(dst);
        if (src == dst) {
            return;
        }
        for (const auto & pr : pages_->copy(src, dst)) {
            ops_->copy(L_, f_.pages + (uint64_t) pr.second * kl_.page_bytes,
                       f_.pages + (uint64_t) pr.first * kl_.page_bytes, (size_t) kl_.page_bytes);
        }
        ops_->copy(L_, slot_ptr(dst), slot_ptr(src), (size_t) sl_.slot_bytes);
        seqs_[(size_t) dst].cells = seqs_[(size_t) src].cells;
        upload_pages(false);
    }

    int64_t seq_len(int32_t seq) const override {
        check_seq(seq);
        return seqs_[(size_t) seq].cells.size();
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        check_seq(seq);
        q4::append_result res;
        seq_t &           S    = seqs_[(size_t) seq];
        const int64_t     len0 = S.cells.size();
        if (in.n < 0 || (in.n > 0 && in.tokens == nullptr && in.embd == nullptr)) {
            throw error("append: malformed input");
        }
        if (in.embd != nullptr) {
            throw error("append: this backend does not take embedding rows yet");
        }
        if (in.pos != nullptr) {
            throw error("append: token inputs take no positions");
        }
        if (len0 + in.n > info_.n_ctx) {
            throw error("append: the sequence would hold " + std::to_string(len0 + in.n) + " inputs, above n_ctx " +
                        std::to_string(info_.n_ctx));
        }
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= info_.n_vocab) {
                throw error("append: token " + std::to_string(in.tokens[i]) + " is outside the vocabulary");
            }
        }
        int64_t prev = len0;
        for (int64_t s : opt.snap_at) {
            if (s <= prev || s > len0 + in.n) {
                throw error("append: snap_at must ascend inside the call's inputs");
            }
            prev = s;
        }
        if (in.n == 0) {
            if (opt.logits_out) {
                opt.logits_out->clear();
            }
            return res;
        }
        if (!pages_->reserve(seq, len0 + in.n)) {
            throw error("append: no room in the KV pages");
        }
        upload_pages(false);
        if (!taps_.empty()) {
            taps_[seq].assign(tap_ids_.size(), std::vector<float>());
        }
        const int64_t      V    = info_.n_vocab;
        const bool         all  = opt.logits == q4::logits_mode::all;
        int64_t            cap  = std::min<int64_t>(Tc_, opt.chunk > 0 ? opt.chunk : Tc_);
        std::vector<float> rows;
        if (all) {
            cap = std::min<int64_t>(cap, out_cap_);
            rows.resize((size_t) (in.n * V));
        }
        size_t snap_i = 0;
        try {
            int64_t done = 0;
            while (done < in.n) {
                int64_t T = std::min<int64_t>(cap, in.n - done);
                if (snap_i < opt.snap_at.size()) {
                    T = std::min<int64_t>(T, opt.snap_at[snap_i] - (len0 + done));
                }
                const bool last_step = done + T == in.n;
                int32_t    n_out     = 0;
                if (all) {
                    n_out = (int32_t) T;
                } else if (opt.logits == q4::logits_mode::last && last_step) {
                    n_out = 1;
                }
                q4_step_input si;
                si.T      = T;
                si.tokens = in.tokens + done;
                si.n_out  = n_out;
                si.slot   = seq;
                si.flags  = opt_.repeatable ? q4_step_repeatable : 0;
                uint8_t *     rec = align16(rec_h_.data());
                const q4_step st  = builder_->build(S.cells, si, rec);
                ops_->copy(L_, f_.rec, rec, builder_->layout().bytes);
                q4_dev_forward_step(f_, st);
                if (n_out > 0) {
                    float * dst = all ? rows.data() + done * V : (rows.resize((size_t) V), rows.data());
                    ops_->copy(L_, dst, f_.logits, (size_t) (n_out * V) * sizeof(float));
                }
                for (size_t k = 0; k < tap_ids_.size(); ++k) {
                    std::vector<float> & tr  = taps_[seq][k];
                    const size_t         old = tr.size();
                    tr.resize(old + (size_t) (T * info_.n_embd));
                    ops_->copy(L_, tr.data() + old, f_.tap_rows[k], (size_t) (T * info_.n_embd) * sizeof(float));
                }
                done += T;
                counters_.inputs += (uint64_t) T;
                res.n_done = done;
                if (snap_i < opt.snap_at.size() && len0 + done == opt.snap_at[snap_i]) {
                    res.snaps.push_back(rp_take(seq));
                    ++snap_i;
                }
                if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    break;
                }
            }
            ops_->sync(L_);
        } catch (...) {
            for (const q4::restore_point & r : res.snaps) {
                rp_free(r.id);
            }
            throw;
        }
        pages_->truncate(seq, S.cells.size());
        upload_pages(false);
        if (res.n_done == in.n && opt.logits_out != nullptr) {
            if (opt.logits == q4::logits_mode::none) {
                opt.logits_out->clear();
            } else {
                *opt.logits_out = std::move(rows);
            }
        }
        return res;
    }

    q4::restore_point rp_take(int32_t seq) override {
        check_seq(seq);
        const int64_t len = seqs_[(size_t) seq].cells.size();
        if (len <= 0) {
            throw error("rp_take: the sequence is empty");
        }
        rp_t r;
        r.pos = len;
        r.state.resize((size_t) sl_.slot_bytes);
        ops_->copy(L_, r.state.data(), slot_ptr(seq), (size_t) sl_.slot_bytes);
        const int32_t id = next_rp_++;
        rps_[id]         = std::move(r);
        q4::restore_point p;
        p.id    = id;
        p.pos   = len;
        p.bytes = sl_.slot_bytes;
        return p;
    }

    void rp_free(int32_t rp) override { rps_.erase(rp); }

    void seq_restore(int32_t seq, int32_t rp) override {
        check_seq(seq);
        auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("seq_restore: unknown restore point " + std::to_string(rp));
        }
        seq_t & S = seqs_[(size_t) seq];
        if (S.cells.size() < it->second.pos) {
            throw error("seq_restore: the sequence holds fewer inputs than the restore point");
        }
        ops_->copy(L_, slot_ptr(seq), it->second.state.data(), (size_t) sl_.slot_bytes);
        S.cells.truncate(it->second.pos);
        pages_->truncate(seq, it->second.pos);
        upload_pages(false);
    }

    uint64_t rp_bytes_at(int64_t) const override { return sl_.slot_bytes; }

    bool tap_layers(const std::vector<int32_t> & layers) override {
        const int32_t nl = (int32_t) m_.hp().n_layer;
        for (int32_t il : layers) {
            if (il < 0 || il >= nl) {
                throw error("tap_layers: layer " + std::to_string(il) + " is not a trunk layer (0.." +
                            std::to_string(nl - 1) + ")");
            }
        }
        ops_->sync(L_);
        for (void * p : taps_dev_) {
            ops_->release(0, p, q4_mem::device);
        }
        taps_dev_.clear();
        f_.tap_rows.clear();
        tap_ids_ = layers;
        for (size_t k = 0; k < layers.size(); ++k) {
            void * p = ops_->alloc(0, sizeof(float) * (size_t) Tc_ * info_.n_embd, q4_mem::device);
            taps_dev_.push_back(p);
            f_.tap_rows.push_back(static_cast<float *>(p));
        }
        f_.tap_layers = layers;
        taps_.clear();
        if (!layers.empty()) {
            taps_.resize((size_t) n_s_);
        }
        return true;
    }

    bool tap_read(int32_t seq, std::vector<float> & out) override {
        check_seq(seq);
        out.clear();
        if (tap_ids_.empty()) {
            return false;
        }
        for (const std::vector<float> & r : taps_[(size_t) seq]) {
            out.insert(out.end(), r.begin(), r.end());
        }
        return true;
    }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(seq, last, n_max, p_min, out, p);
    }

    // q4_ref.cpp mtp_draft: step i drafts at position len + i from h (the slot's last_h, then the block's residual
    // of the step before); the draft sampler takes the top 10 logits (ties to the lower id) and a softmax over them;
    // a top probability below p_min stops. The cells, pages and the MTP layer's unfinished pool are put back after.
    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        out.clear();
        p_out.clear();
        check_seq(seq);
        if (!mtp_ || n_max <= 0) {
            return 0;
        }
        if (last < 0 || (uint32_t) last >= info_.n_vocab) {
            throw error("draft: token " + std::to_string(last) + " is outside the vocabulary");
        }
        seq_t &       S   = seqs_[(size_t) seq];
        const int64_t len = S.cells.size();
        const int64_t V   = info_.n_vocab;
        n_max             = (int32_t) std::min<int64_t>(n_max, info_.n_ctx - len);
        if (n_max <= 0 || !pages_->reserve(seq, len + n_max)) {
            return 0;
        }
        upload_pages(false);
        const uint64_t pool_off = sl_.pool.size() > m_.hp().n_layer ? sl_.pool[m_.hp().n_layer] : q4_none;
        std::vector<uint8_t> pool_save;
        if (pool_off != q4_none) {
            pool_save.resize((size_t) ((uint64_t) m_.hp().kpool *
                                       q4_kv_row_bytes(kv_type_, (int32_t) m_.hp().indexer_head_size)));
            ops_->copy(L_, pool_save.data(), slot_ptr(seq) + pool_off, pool_save.size());
        }
        const auto put_back = [&]() {
            if (pool_off != q4_none) {
                ops_->copy(L_, slot_ptr(seq) + pool_off, pool_save.data(), pool_save.size());
            }
            S.cells.truncate(len);
            pages_->truncate(seq, len);
            upload_pages(false);
            ops_->sync(L_);
        };
        try {
            float *              h[2] = {q4_dev_mtp_h(f_, 0), q4_dev_mtp_h(f_, 1)};
            const uint64_t       D    = m_.hp().hc_dim();
            std::vector<float>   lg((size_t) V);
            std::vector<int32_t> ord((size_t) V);
            ops_->copy(L_, h[0], slot_ptr(seq) + sl_.last_h, (size_t) D * sizeof(float));
            int32_t tok = last;
            for (int32_t i = 0; i < n_max; ++i) {
                q4_step_input si;
                si.T          = 1;
                si.tokens     = &tok;
                si.n_out      = 1;
                si.slot       = seq;
                si.flags      = opt_.repeatable ? q4_step_repeatable : 0;
                uint8_t *     rec = align16(rec_h_.data());
                const q4_step st  = builder_->build(S.cells, si, rec);
                ops_->copy(L_, f_.rec, rec, builder_->layout().bytes);
                q4_dev_mtp_step(f_, st, h[i & 1], h[(i + 1) & 1]);
                ops_->copy(L_, lg.data(), f_.logits, (size_t) V * sizeof(float));
                const int64_t k = std::min<int64_t>(10, V);
                std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int32_t a, int32_t b) {
                    return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b);
                });
                const float mx  = lg[(size_t) ord[0]];
                float       sum = 0.0f;
                for (int64_t j = 0; j < k; ++j) {
                    sum += std::exp(lg[(size_t) ord[(size_t) j]] - mx);
                }
                const float p_top = 1.0f / sum;
                if (p_top < p_min) {
                    break;
                }
                out.push_back(ord[0]);
                p_out.push_back(p_top);
                tok = ord[0];
            }
        } catch (...) {
            try {
                put_back();
            } catch (...) {
            }
            out.clear();
            p_out.clear();
            throw;
        }
        put_back();
        return (int32_t) out.size();
    }

  private:
    struct seq_t {
        bool     used = false;
        q4_cells cells;
    };
    struct rp_t {
        int64_t              pos = 0;
        std::vector<uint8_t> state;
    };

    // what the constructor takes on the device besides the weights and the KV pages (q4_dev_tiers.h)
    q4_mem_need dev_need(const q4::model & m, uint64_t rec_bytes, uint64_t kv_bytes) const {
        const q4::hparams & hp = m.hp();
        const uint64_t      T  = (uint64_t) Tc_;
        const uint64_t      k0 = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const uint64_t      np = hp.kpool > 0 ? (uint64_t) opt_.n_ctx / hp.kpool + 1 : 0;
        q4_mem_need         n;
        n.n_ctx = opt_.n_ctx;
        n.kv    = kv_bytes;
        n.t_cap = Tc_;
        n.fixed = rec_bytes + sl_.slot_bytes * (uint64_t) n_s_ + 4 * (uint64_t) n_s_ * (uint64_t) max_pg_ +
                  4 * T * (k0 + np) + 4 * T * k0 + 4 * std::min<uint64_t>(64, T) * hp.n_vocab;
        for (uint64_t x : q4_dev_forward_bufs(m, Tc_, opt_.n_ctx, mtp_)) {
            n.fixed += 4 * x + 256;
        }
        n.fixed += (64ull << 20);  // the taps, the alignment of every allocation, the runtime's own
        return n;
    }

    void * take(uint64_t bytes) {
        void * p = ops_->alloc(0, (size_t) std::max<uint64_t>(bytes, 16), q4_mem::device);
        allocs_.push_back(p);
        alloc_bytes_ += bytes;
        return p;
    }
    static uint8_t * align16(uint8_t * p) { return (uint8_t *) (((uintptr_t) p + 15) & ~(uintptr_t) 15); }
    uint8_t *        slot_ptr(int32_t s) const { return f_.state + (uint64_t) s * sl_.slot_bytes; }

    void check_seq(int32_t seq) const {
        if (seq < 0 || seq >= n_s_ || !seqs_[(size_t) seq].used) {
            throw error("GPU backend: unknown sequence " + std::to_string(seq));
        }
    }

    void clear(int32_t s) {
        seqs_[(size_t) s].cells.clear();
        pages_->truncate(s, 0);
        upload_pages(false);
        ops_->fill(L_, slot_ptr(s), 0, (size_t) sl_.slot_bytes);
        if (!taps_.empty()) {
            taps_[(size_t) s].clear();
        }
    }

    void upload_pages(bool force) {
        if (!force && pages_->version() == pages_ver_) {
            return;
        }
        const std::vector<int32_t> & t = pages_->table();
        ops_->copy(L_, const_cast<int32_t *>(f_.page_tab), t.data(), t.size() * sizeof(int32_t));
        pages_ver_ = pages_->version();
    }

    const q4::model &                m_;
    q4::gpu_backend_options          opt_;
    std::unique_ptr<q4_dev_ops>      ops_;
    q4_dev_fb *                      fb_ = nullptr;
    q4_launch                        L_;
    int32_t                          Tc_ = 1, n_s_ = 1, max_pg_ = 1, out_cap_ = 1;
    uint32_t                         kv_type_ = q4::T_F16;
    bool                             mtp_     = false;
    q4w_plan                         plan_;
    std::unique_ptr<q4_expert_tiers> tiers_;
    q4_state_layout                  sl_;
    q4_kv_layout                     kl_;
    std::unique_ptr<q4_kv_pages>     pages_;
    uint64_t                         pages_ver_ = ~(uint64_t) 0;
    std::unique_ptr<q4_step_builder> builder_;
    std::vector<uint8_t>             rec_h_;
    q4_fwd                           f_;
    std::vector<void *>              allocs_;
    uint64_t                         alloc_bytes_ = 0;
    std::vector<seq_t>               seqs_;
    std::map<int32_t, rp_t>          rps_;
    int32_t                          next_rp_ = 0;
    std::vector<int32_t>             tap_ids_;
    std::vector<void *>              taps_dev_;
    std::vector<std::vector<std::vector<float>>> taps_;  // [seq][tapped layer]: rows of the last append
    q4::backend_info                 info_;
    q4::backend_counters             counters_;
};

}  // namespace

namespace q4 {

std::unique_ptr<backend> make_dev_backend(const model & m, const gpu_backend_options & opt,
                                          std::unique_ptr<q4_dev_ops> ops) {
    return std::unique_ptr<backend>(new dev_backend(m, opt, std::move(ops)));
}

}  // namespace q4
