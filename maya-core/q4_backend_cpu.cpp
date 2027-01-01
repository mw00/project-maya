// Spec: docs/maya-core/spec/mongrelkv.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// The FP32 CPU reference engine (q4_ref) behind the backend interface (q4_backend.h). This file adapts calls; the
// arithmetic is q4_ref's. A restore point is q4_ref's seq_save_fixed bytes: the uncuttable part of the state (the
// DeltaNet states and convolution windows, the PLE window, the last hidden state), fixed in size. seq_restore cuts the
// sequence back (seq_cut_load: cells, K/V, indexer keys, the MTP block's too) and puts that part in. The state as
// bytes (docs/maya-core/STATE.md) is q4_ref's seq_save for a sequence and those same bytes for a restore point.

#include "q4_backend.h"
#include "q4_model.h"
#include "q4_ref.h"
#include "cpu/q4_cpu.h"  // [cpu lane]

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace q4 {
namespace {

std::string strf(const char * f, ...) {
    char    buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

ref_options ref_opts(const cpu_backend_options & o) {
    ref_options r;
    r.n_threads = o.n_threads;
    r.n_ubatch  = o.n_ubatch;
    r.mtp       = o.mtp;
    r.cpu_lane  = true;  // [cpu lane] products and experts through the CPU kernel lane (MAYA_Q4_CPU_LANE=off: not)
    return r;
}

class cpu_backend final : public backend {
  public:
    cpu_backend(const model & m, const cpu_backend_options & opt) : opt_(opt), ref_(m, ref_opts(opt)) {
        if (opt.n_ctx <= 0) {
            throw error("cpu backend: the context must hold at least one position");
        }
        if (opt.n_seq_max <= 0) {
            throw error("cpu backend: n_seq_max must be at least 1");
        }
        const hparams & hp = m.hp();
        info_.name          = "cpu";
        info_.n_vocab       = hp.n_vocab;
        info_.n_embd        = hp.n_embd;
        info_.n_ctx         = opt.n_ctx;
        info_.n_seq_max     = opt.n_seq_max;
        info_.n_threads     = ref_.n_threads();
        info_.kv_type       = "f32";
        info_.experts_total = (uint64_t) hp.n_expert * hp.n_layer;
        info_.experts_vram  = 0;
        info_.experts_ram   = info_.experts_total;
        info_.embd_input    = true;
        info_.mtp           = ref_.mtp_enabled();
        info_.verify_window = opt.verify_window >= 2 ? opt.verify_window : 0;
        info_.description   = strf("CPU, the FP32 reference (q4_ref), %d threads, micro-batches of %u%s",
                                   info_.n_threads, opt.n_ubatch, info_.mtp ? ", MTP block on" : "");
        if (const cpu::lane * ln = cpu::lane_for_reference(true)) {  // [cpu lane] the lane ref_ runs through
            info_.description = strf("CPU, the reference (q4_ref) with the %s, %d threads, micro-batches of %u%s",
                                     cpu::describe(*ln, &m).c_str(), info_.n_threads, opt.n_ubatch,
                                     info_.mtp ? ", MTP block on" : "");
        }

        // sizes, for the start lines and the budgets (the reference keeps everything in FP32). One input adds its
        // cell and, per attention layer, K and V, the raw indexer key and 1 / kpool of a pooled key; with the MTP
        // block on, that block's cell and caches too.
        uint64_t state = 0, n_recr = 0;
        auto attn = [&](uint32_t il) {
            per_input_ += 4 * 2ull * hp.n_embd_kv(il);
            if (hp.is_qsa(il)) {
                per_input_ += 4ull * hp.indexer_head_size;
                per_pool_ += 4ull * hp.indexer_head_size;
            }
        };
        per_input_ = 16;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                state += hp.gdn_conv_state_floats() + hp.gdn_ssm_state_floats();
                ++n_recr;
            } else {
                attn(il);
            }
        }
        if (info_.mtp) {
            per_input_ += 16;
            attn(hp.n_layer);
        }
        tap_n_layer_ = (int32_t) hp.n_layer;
        tap_hc_      = (int64_t) hp.hc_mult;
        kpool_ = std::max<uint32_t>(1, hp.kpool);
        state += hp.ple_state_floats() + hp.hc_dim();  // the PLE history and the last hidden state
        mem_.weights       = m.file().data_bytes();
        mem_.state_per_seq = 4 * state;
        mem_.kv_per_input  = per_input_ + (per_pool_ + kpool_ - 1) / kpool_;
        rp_bytes_          = 136 + 16 * n_recr + 4 * state;  // q4_ref's "Q4RF" record: its header and counts
    }

    const backend_info & info() const override { return info_; }
    const hparams *      model_hparams() const override { return &ref_.hp(); }

    backend_memory memory() const override {
        backend_memory r = mem_;
        r.sequences      = 0;
        for (int32_t s : live_) {
            const uint64_t n = (uint64_t) ref_.seq_n_tokens(s);
            r.sequences += mem_.state_per_seq + n * per_input_ + (n / kpool_) * per_pool_;
        }
        r.restore_points = 0;
        for (const auto & kv : rps_) {
            r.restore_points += kv.second.bytes.size();
        }
        r.ram_used = r.weights + r.sequences + r.restore_points;
        return r;
    }

    backend_counters counters() const override { return counters_; }

    int32_t seq_new() override {
        if ((int32_t) live_.size() >= opt_.n_seq_max) {
            throw error(strf("cpu backend: all %d sequences are in use", opt_.n_seq_max));
        }
        const int32_t s = ref_.seq_new();
        live_.push_back(s);
        return s;
    }

    void seq_free(int32_t seq) override {
        need(seq);
        ref_.seq_free(seq);
        live_.erase(std::find(live_.begin(), live_.end(), seq));
        taps_.erase(seq);
        chains_.erase(seq);
        windows_.erase(seq);
    }

    void seq_clear(int32_t seq) override {
        need(seq);
        ref_.seq_clear(seq);
        taps_.erase(seq);
        windows_.erase(seq);
    }

    bool grouped_verify() const override {
        return opt_.n_seq_max > 1 && opt_.per_slot_verify && info_.verify_window >= 2;
    }

    void window_keep(int32_t seq, int64_t len) override {
        need(seq);
        auto it = windows_.find(seq);
        if (it == windows_.end()) {
            if (len == ref_.seq_n_tokens(seq)) return;
            throw error("cpu backend: window_keep called without an active verify window");
        }
        const win_state & ws = it->second;
        if (len < ws.pos0 || len > ws.pos0 + ws.T) {
            throw error("cpu backend: window_keep length out of range");
        }
        const int64_t keep = len - ws.pos0;
        if (keep < ws.T) {
            if (keep > 0) {
                const auto & snap = ws.snaps[static_cast<size_t>(keep - 1)];
                ref_.seq_cut_load(seq, snap.data(), snap.size());
            } else if (len == 0) {
                ref_.seq_clear(seq);
            }
        }
        windows_.erase(it);
        chains_.erase(seq);
    }

    void seq_copy(int32_t src, int32_t dst) override {
        need(src);
        need(dst);
        ref_.seq_copy(src, dst);
    }

    int64_t seq_len(int32_t seq) const override {
        need(seq);
        return ref_.seq_n_tokens(seq);
    }

    bool steering(steer_kind kind) const override {
        (void) kind;
        return true;  // both tables: the reference applies them in its forward (q4_steer.h)
    }
    void set_steer(const steer_table & t) override { ref_.set_steer(t); }
    void clear_steer(steer_kind kind) override { ref_.clear_steer(kind); }

    append_result append(int32_t seq, const seq_input & in, const append_options & opt) override {
        need(seq);
        // every check before the first step: a refused call changes nothing
        if (in.n < 0) {
            throw error("append: a negative input count");
        }
        if (in.n > 0 && (in.tokens == nullptr) == (in.embd == nullptr)) {
            throw error("append: give either tokens or embedding rows");
        }
        if (in.embd && !in.pos) {
            throw error("append: embedding rows need their positions");
        }
        const int64_t len0 = ref_.seq_n_tokens(seq);
        if (len0 + in.n > opt_.n_ctx) {
            throw error(strf("append: the sequence would hold %lld inputs; the context holds %lld",
                             (long long) (len0 + in.n), (long long) opt_.n_ctx));
        }
        if (in.tokens) {
            for (int64_t i = 0; i < in.n; ++i) {
                if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= info_.n_vocab) {
                    throw error(strf("append: token %d is outside the vocabulary (0..%u)", in.tokens[i],
                                     info_.n_vocab - 1));
                }
            }
        }
        int64_t prev = len0;
        for (int64_t p : opt.snap_at) {
            if (p <= prev || p > len0 + in.n) {
                throw error(strf("append: restore point at %lld is not between %lld and %lld, ascending",
                                 (long long) p, (long long) len0 + 1, (long long) (len0 + in.n)));
            }
            prev = p;
        }

        const bool rec_win = opt.verify_window && info_.verify_window >= 2;
        if (rec_win && in.n > info_.verify_window) {
            throw error("append: verify_window length exceeds backend verify_window");
        }
        windows_.erase(seq);
        win_state ws;
        if (rec_win) {
            ws.pos0 = len0;
            ws.T    = in.n;
            ws.snaps.reserve(static_cast<size_t>(in.n));
        }
        append_result r;
        const int64_t step = rec_win ? 1 : (opt.chunk > 0 ? opt.chunk : 512);
        size_t        si   = 0;
        int64_t       done = 0;
        rows_.clear();
        if (!tap_.empty()) {  // the taps hold the rows of the last append only
            taps_[seq].assign(tap_.size(), std::vector<float>());
        }
        // a call that fails part way keeps none of the points it took (nobody would hold their ids)
        struct snap_guard {
            cpu_backend &   be;
            append_result & r;
            bool            armed = true;
            ~snap_guard() {
                if (armed) {
                    for (const restore_point & p : r.snaps) {
                        be.rps_.erase(p.id);
                    }
                }
            }
        } guard{*this, r};
        while (done < in.n) {
            int64_t end = std::min(in.n, done + step);
            if (si < opt.snap_at.size()) {
                end = std::min(end, opt.snap_at[si] - len0);
            }
            const bool last = end == in.n;
            ref_span   sp;
            sp.seq = seq;
            sp.n   = end - done;
            if (in.tokens) {
                sp.tokens = in.tokens + done;
                sp.pos    = in.pos ? in.pos + done : nullptr;  // (a prompt a picture moved: the tokens' own positions)
            } else {
                sp.embd = in.embd + done * (int64_t) info_.n_embd;
                sp.pos  = in.pos + 4 * done;
            }
            sp.logits = opt.logits == logits_mode::all                  ? ref_logits::all
                        : (opt.logits == logits_mode::last && last)     ? ref_logits::last
                                                                        : ref_logits::none;
            ref_output out;
            ref_.forward({sp}, sp.logits == ref_logits::none ? nullptr : &out, opt.cvec, opt.ablate);
            counters_.inputs += (uint64_t) sp.n;
            if (sp.logits != ref_logits::none && !out.logits.empty()) {
                if (rows_.empty()) {
                    rows_.swap(out.logits[0]);
                } else {  // (resize + copy: GCC 13's -O2 reads a range insert here as an overflow, wrongly)
                    const std::vector<float> & add = out.logits[0];
                    const size_t               old = rows_.size();
                    rows_.resize(old + add.size());
                    std::copy(add.begin(), add.end(), rows_.begin() + (std::ptrdiff_t) old);
                }
            }
            done = end;
            if (rec_win) {
                ws.snaps.push_back(ref_.seq_save_fixed(seq));
            }
            while (si < opt.snap_at.size() && opt.snap_at[si] == len0 + done) {
                r.snaps.push_back(rp_take(seq));
                ++si;
            }
            if (opt.progress && !opt.progress(done, in.n)) {
                break;
            }
        }
        r.n_done = done;
        if (rec_win && done == in.n) {
            windows_[seq] = std::move(ws);
        }
        if (done == in.n && opt.logits_out && opt.logits != logits_mode::none) {
            opt.logits_out->swap(rows_);
        }
        guard.armed = false;
        return r;
    }

    restore_point rp_take(int32_t seq) override {
        need(seq);
        const int64_t len = ref_.seq_n_tokens(seq);
        if (len <= 0) {
            throw error("a restore point needs a sequence that holds inputs");
        }
        const int32_t id = next_rp_++;
        rp_data &     d  = rps_[id];
        d.pos            = len;
        try {
            d.bytes = ref_.seq_save_fixed(seq);
        } catch (...) {
            rps_.erase(id);
            throw;
        }
        return restore_point{id, len, (uint64_t) d.bytes.size()};
    }

    void rp_free(int32_t rp) override { rps_.erase(rp); }

    void seq_restore(int32_t seq, int32_t rp) override {
        need(seq);
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error(strf("no restore point %d", rp));
        }
        const int64_t len = ref_.seq_n_tokens(seq);
        if (len < it->second.pos) {
            throw error(strf("restore point %d is at %lld, the sequence holds %lld inputs", rp,
                             (long long) it->second.pos, (long long) len));
        }
        ref_.seq_cut_load(seq, it->second.bytes.data(), it->second.bytes.size());
    }

    uint64_t rp_bytes_at(int64_t) const override { return rp_bytes_; }

    // --- state as bytes ---------------------------------------------------------------------------------------
    bool state_io() const override { return true; }

    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        need(seq);
        const std::vector<uint8_t> b = ref_.seq_save(seq);
        out.insert(out.end(), b.begin(), b.end());
    }

    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        need(seq);
        // into a spare sequence first: the length is known only once the bytes are read, and seq must stay as it
        // was when they are refused
        const int32_t tmp = ref_.seq_new();
        try {
            ref_.seq_load(tmp, data, n);
            const int64_t len = ref_.seq_n_tokens(tmp);
            if (len > opt_.n_ctx) {
                throw error(strf("sequence state: it holds %lld inputs; the context holds %lld", (long long) len,
                                 (long long) opt_.n_ctx));
            }
            // the next token takes the position after the last: keep room for a whole context of them
            if ((int64_t) ref_.seq_pos_max(tmp) > (int64_t) INT32_MAX - opt_.n_ctx - 1) {
                throw error("sequence state: a position past the range");
            }
            ref_.seq_copy(tmp, seq);
        } catch (...) {
            ref_.seq_free(tmp);
            throw;
        }
        ref_.seq_free(tmp);
    }

    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error(strf("no restore point %d", rp));
        }
        out.insert(out.end(), it->second.bytes.begin(), it->second.bytes.end());
    }

    restore_point rp_read(const uint8_t * data, size_t n) override {
        const int64_t pos = ref_.fixed_n_tokens(data, n);  // (walks the bytes whole: every size is checked now)
        if (pos <= 0 || pos > opt_.n_ctx) {
            throw error(strf("restore point: at %lld inputs; the context holds %lld", (long long) pos,
                             (long long) opt_.n_ctx));
        }
        const int32_t id = next_rp_++;
        rp_data &     d  = rps_[id];
        d.pos            = pos;
        d.bytes.assign(data, data + n);
        return restore_point{id, pos, (uint64_t) n};
    }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        out.clear();
        need(seq);
        if (!info_.mtp || n_max <= 0) {
            return 0;
        }
        ref_draft d = ref_.mtp_draft(seq, last, n_max, p_min);
        out         = std::move(d.tokens);
        return (int32_t) out.size();
    }

    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        out.clear();
        p_out.clear();
        need(seq);
        if (!info_.mtp || n_max <= 0) {
            return 0;
        }
        ref_draft d = ref_.mtp_draft(seq, last, n_max, p_min);
        out         = std::move(d.tokens);
        p_out       = std::move(d.p_top);
        return (int32_t) out.size();
    }

    bool draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row, float & p_top) override {
        row.clear();
        p_top = 0.0f;
        need(seq);
        if (!info_.mtp) {
            return false;
        }
        // A sampled draft chain: the head's hidden state and the MTP position carry from one draft to the next, so
        // each row follows the token the drafter drew (llama.cpp's draft-mtp samples a draft and feeds it back).
        draft_chain & c = chains_[seq];
        if (first || c.h.empty()) {
            ref_.mtp_rollback(seq, ref_.seq_pos_max(seq) + 1);  // a chain an earlier round left
            c.h   = ref_.last_hidden(seq);
            c.pos = ref_.seq_pos_max(seq) + 1;
        }
        if (c.h.empty() || last < 0 || (int64_t) last >= (int64_t) info_.n_vocab) {
            chains_.erase(seq);
            return false;
        }
        row.resize((size_t) info_.n_vocab);
        std::vector<float> h_next(c.h.size());
        ref_.mtp_step(seq, last, c.pos, c.h.data(), row.data(), h_next.data());
        ++c.pos;
        c.h.swap(h_next);
        // the confidence draft() measures p_min against: the top token's probability in a softmax over the top 10
        const size_t k = std::min<size_t>(10, row.size());
        std::vector<int32_t> ord(row.size());
        for (size_t i = 0; i < ord.size(); ++i) {
            ord[i] = (int32_t) i;
        }
        std::partial_sort(ord.begin(), ord.begin() + (ptrdiff_t) k, ord.end(), [&](int32_t a, int32_t b) {
            return row[(size_t) a] > row[(size_t) b] || (row[(size_t) a] == row[(size_t) b] && a < b);
        });
        const float mx  = row[(size_t) ord[0]];
        double      sum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            sum += std::exp((double) (row[(size_t) ord[i]] - mx));
        }
        p_top = (float) (1.0 / sum);
        return true;
    }

    // the t_layer_inp tap: the mean of the HC streams of the residual entering each tapped layer, summed stream by
    // stream from the first and then scaled by 1 / hc, as llama.cpp's hc_stream_mean
    bool tap_layers(const std::vector<int32_t> & layers) override {
        for (int32_t il : layers) {
            if (il < 0 || il >= tap_n_layer_) {
                throw error(strf("tap_layers: layer %d is not a trunk layer (0..%d)", il, tap_n_layer_ - 1));
            }
        }
        tap_ = layers;
        taps_.clear();
        if (tap_.empty()) {
            ref_.set_layer_tap(nullptr);
            return true;
        }
        ref_.set_layer_tap([this](int32_t seq, int32_t il, const float * res, int64_t T) {
            auto it = taps_.find(seq);
            if (it == taps_.end()) {
                return;
            }
            const int64_t n_embd = (int64_t) info_.n_embd, hc = tap_hc_;
            const float   scale  = 1.0f / (float) hc;
            for (size_t k = 0; k < tap_.size(); ++k) {
                if (tap_[k] != il) {
                    continue;
                }
                std::vector<float> & dst = it->second[k];
                const size_t         old = dst.size();
                dst.resize(old + (size_t) (T * n_embd));
                for (int64_t t = 0; t < T; ++t) {
                    const float * r = res + t * hc * n_embd;
                    float *       o = dst.data() + old + (size_t) (t * n_embd);
                    for (int64_t i = 0; i < n_embd; ++i) {
                        float acc = r[i];
                        for (int64_t st = 1; st < hc; ++st) {
                            acc = acc + r[st * n_embd + i];
                        }
                        o[i] = acc * scale;
                    }
                }
            }
        });
        return true;
    }

    bool tap_read(int32_t seq, std::vector<float> & out) override {
        out.clear();
        need(seq);
        if (tap_.empty()) {
            return false;
        }
        auto it = taps_.find(seq);
        if (it != taps_.end()) {
            for (const std::vector<float> & v : it->second) {
                out.insert(out.end(), v.begin(), v.end());
            }
        }
        return true;
    }

  private:
    struct rp_data {
        int64_t              pos = 0;
        std::vector<uint8_t> bytes;
    };

    // A sampled draft chain (draft_row): the head's hidden state and the MTP position it carries. Empty: none open.
    struct draft_chain {
        std::vector<float> h;
        int32_t            pos = 0;
    };

    struct win_state {
        int64_t                           pos0 = 0;
        int64_t                           T    = 0;
        std::vector<std::vector<uint8_t>> snaps;
    };

    void need(int32_t seq) const {
        if (std::find(live_.begin(), live_.end(), seq) == live_.end()) {
            throw error(strf("cpu backend: no sequence %d", seq));
        }
    }

    cpu_backend_options        opt_;
    ref_engine                 ref_;
    backend_info               info_;
    backend_memory             mem_;
    backend_counters           counters_;
    std::vector<int32_t>       live_;
    std::map<int32_t, rp_data> rps_;
    int32_t                    next_rp_ = 0;
    std::vector<float>         rows_;
    uint64_t                   per_input_ = 0;  // bytes an input adds, without the pooled keys
    uint64_t                   per_pool_  = 0;  // bytes a completed k-pool block adds
    uint32_t                   kpool_     = 1;
    uint64_t                   rp_bytes_  = 0;  // what a restore point holds
    std::vector<int32_t>       tap_;                // the tapped layers, in the order given
    std::map<int32_t, std::vector<std::vector<float>>> taps_;  // per sequence, per tapped layer: its last append
    std::map<int32_t, draft_chain>                     chains_;  // per sequence: the sampled draft chain open, if any
    std::map<int32_t, win_state>                       windows_; // per sequence: active verify window snapshots (#2238/#2240)
    int32_t                    tap_n_layer_ = 0;
    int64_t                    tap_hc_      = 1;
};

}  // namespace

std::unique_ptr<backend> make_cpu_backend(const model & m, const cpu_backend_options & opt) {
    return std::unique_ptr<backend>(new cpu_backend(m, opt));
}

}  // namespace q4
