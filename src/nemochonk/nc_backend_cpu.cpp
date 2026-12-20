// Project Maya - nemochonk
//
// The CPU reference engine (nc_ref) behind the backend interface (nc_backend.h). Restore points are the uncuttable
// GDP state; the cuttable K/V and indexer caches are cut back on restore.
#include "nc_backend.h"
#include "nc_exl3.h"
#include "nc_model.h"
#include "nc_ref.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace nc {
namespace {

std::string strf(const char * f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

class cpu_backend final : public backend {
  public:
    cpu_backend(const model & m, const cpu_backend_options & opt) : opt_(opt), ref_(m, ref_opts(opt)) {
        if (opt.n_ctx <= 0) { throw error("cpu backend: the context must hold at least one position"); }
        if (opt.n_seq_max <= 0) { throw error("cpu backend: n_seq_max must be at least 1"); }
        const hparams & hp = m.hp;
        info_.name = opt.exl3 ? "hip" : "cpu";
        info_.n_vocab = hp.n_vocab;
        info_.n_embd = hp.n_embd;
        info_.n_ctx = opt.n_ctx;
        info_.n_seq_max = opt.n_seq_max;
        info_.n_threads = ref_.n_threads();
        info_.kv_type = opt.kv == "auto" ? "auto" : opt.kv == "f16" ? "f16" : opt.kv == "q8" ? "q8" : "f32";
        uint64_t moe_layers = 0;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (hp.n_ff_exp[il]) { ++moe_layers; }
        }
        info_.experts_total = moe_layers * hp.n_expert;
        info_.experts_vram = 0;
        info_.experts_ram = info_.experts_total;
        info_.embd_input = true;
        info_.mtp = ref_.mtp_enabled();
        info_.description = strf("CPU, reference forward (nc_ref), %d threads, micro-batches of %u%s",
                                 info_.n_threads, opt.n_ubatch, info_.mtp ? "+MTP" : "");
        if (opt.exl3) { info_.description = opt.exl3->description(); }
        mem_.weights = m.data_bytes();
        mem_.state_per_seq = ref_.state_per_seq_bytes();
        mem_.kv_per_input = ref_.kv_per_input_bytes();
        uint64_t n_gdp = 0;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (hp.head_count_kv[il] == 0) { ++n_gdp; }
        }
        rp_bytes_ = 100 + 16ull * n_gdp + mem_.state_per_seq;
    }

    const backend_info & info() const override { return info_; }

    backend_memory memory() const override {
        backend_memory r = mem_;
        r.sequences = 0;
        for (int32_t s : live_) {
            const uint64_t n = (uint64_t) ref_.seq_n_tokens(s);
            r.sequences += mem_.state_per_seq + n * mem_.kv_per_input;
        }
        r.restore_points = 0;
        for (const auto & kv : rps_) { r.restore_points += kv.second.bytes.size(); }
        r.ram_used = r.weights + r.sequences + r.restore_points;
        if (opt_.exl3) { r.vram_used = opt_.exl3->bytes(); }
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
    }
    void seq_clear(int32_t seq) override { need(seq); ref_.seq_clear(seq); }
    void seq_copy(int32_t src, int32_t dst) override { need(src); need(dst); ref_.seq_copy(src, dst); }
    int64_t seq_len(int32_t seq) const override { need(seq); return ref_.seq_n_tokens(seq); }

    append_result append(int32_t seq, const seq_input & in, const append_options & opt) override {
        need(seq);
        if (in.n < 0) { throw error("append: a negative input count"); }
        if (in.tokens && in.embd) { throw error("append: both tokens and embeddings given"); }
        if (in.n > 0 && !in.tokens && !in.embd) { throw error("append: no tokens or embeddings"); }
        const int64_t len0 = ref_.seq_n_tokens(seq);
        if (in.n > opt_.n_ctx - len0) {
            throw error(strf("append: the sequence would hold %lld inputs; the context holds %lld",
                             (long long) len0 + (long long) in.n, (long long) opt_.n_ctx));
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
            if (p <= prev || p - len0 > in.n) {
                throw error(strf("append: restore point at %lld is not between %lld and %lld, ascending",
                                 (long long) p, (long long) len0 + 1, (long long) (len0 + in.n)));
            }
            prev = p;
        }
        append_result r;
        const int64_t step = opt.chunk > 0 ? opt.chunk : std::max<int64_t>(1, (int64_t) opt_.n_ubatch);
        size_t si = 0;
        int64_t done = 0;
        rows_.clear();
        struct snap_guard {
            cpu_backend & be;
            append_result & r;
            bool armed = true;
            ~snap_guard() {
                if (armed) {
                    for (const restore_point & p : r.snaps) { be.rps_.erase(p.id); }
                }
            }
        } guard{*this, r};
        while (done < in.n) {
            int64_t end = std::min(in.n, done + step);
            if (si < opt.snap_at.size()) { end = std::min(end, opt.snap_at[si] - len0); }
            const bool last = end == in.n;
            ref_span sp;
            sp.seq = seq;
            sp.n = end - done;
            sp.tokens = in.tokens ? (in.tokens + done) : nullptr;
            sp.embd   = in.embd ? (in.embd + done * (int64_t) info_.n_embd) : nullptr;
            sp.logits = opt.logits == logits_mode::all ? ref_logits::all
                        : (opt.logits == logits_mode::last && last ? ref_logits::last : ref_logits::none);
            sp.ablate = opt.ablate;
            ref_output out;
            ref_.forward({sp}, sp.logits == ref_logits::none ? nullptr : &out);
            counters_.inputs += (uint64_t) sp.n;
            if (sp.logits != ref_logits::none && !out.logits.empty()) {
                if (rows_.empty()) { rows_.swap(out.logits[0]); }
                else {
                    const std::vector<float> & add = out.logits[0];
                    const size_t old = rows_.size();
                    rows_.resize(old + add.size());
                    std::copy(add.begin(), add.end(), rows_.begin() + (std::ptrdiff_t) old);
                }
            }
            done = end;
            while (si < opt.snap_at.size() && opt.snap_at[si] == len0 + done) {
                r.snaps.push_back(rp_take(seq));
                ++si;
            }
            if (opt.progress && !opt.progress(done, in.n)) { break; }
        }
        r.n_done = done;
        if (done == in.n && opt.logits_out && opt.logits != logits_mode::none) {
            opt.logits_out->swap(rows_);
        }
        guard.armed = false;
        return r;
    }

    restore_point rp_take(int32_t seq) override {
        need(seq);
        const int64_t len = ref_.seq_n_tokens(seq);
        if (len <= 0) { throw error("a restore point needs a sequence that holds inputs"); }
        const int32_t id = next_rp_++;
        rp_data & d = rps_[id];
        d.pos = len;
        try { d.bytes = ref_.seq_save_fixed(seq); }
        catch (...) { rps_.erase(id); throw; }
        return restore_point{id, len, (uint64_t) d.bytes.size()};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override {
        need(seq);
        const auto it = rps_.find(rp);
        if (it == rps_.end()) { throw error(strf("no restore point %d", rp)); }
        if (ref_.seq_n_tokens(seq) < it->second.pos) {
            throw error(strf("restore point %d is at %lld, the sequence holds %lld inputs", rp,
                             (long long) it->second.pos, (long long) ref_.seq_n_tokens(seq)));
        }
        ref_.seq_cut_load(seq, it->second.bytes.data(), it->second.bytes.size());
    }
    uint64_t rp_bytes_at(int64_t) const override { return rp_bytes_; }

    bool state_io() const override { return true; }
    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        need(seq);
        const std::vector<uint8_t> b = ref_.seq_save(seq);
        out.insert(out.end(), b.begin(), b.end());
    }
    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        need(seq);
        const int32_t tmp = ref_.seq_new();
        try {
            ref_.seq_load(tmp, data, n);
            if (ref_.seq_n_tokens(tmp) > opt_.n_ctx) {
                throw error(strf("sequence state: it holds %lld inputs; the context holds %lld",
                                 (long long) ref_.seq_n_tokens(tmp), (long long) opt_.n_ctx));
            }
            ref_.seq_copy(tmp, seq);
        } catch (...) { ref_.seq_free(tmp); throw; }
        ref_.seq_free(tmp);
    }
    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) { throw error(strf("no restore point %d", rp)); }
        out.insert(out.end(), it->second.bytes.begin(), it->second.bytes.end());
    }
    restore_point rp_read(const uint8_t * data, size_t n) override {
        const int64_t pos = ref_.fixed_n_tokens(data, n);
        if (pos <= 0 || pos > opt_.n_ctx) {
            throw error(strf("restore point: at %lld inputs; the context holds %lld", (long long) pos,
                             (long long) opt_.n_ctx));
        }
        const int32_t id = next_rp_++;
        rp_data & d = rps_[id];
        d.pos = pos;
        d.bytes.assign(data, data + n);
        return restore_point{id, pos, (uint64_t) n};
    }

    bool steering(steer_kind kind) const override {
        return kind == steer_kind::ablation;
    }
    void set_steer(const steer_table & table) override {
        if (table.kind != steer_kind::ablation) {
            throw error("cpu backend: only refusal-direction ablation steering is supported");
        }
        ref_.set_ablate(table);
    }
    void clear_steer(steer_kind kind) override {
        if (kind == steer_kind::ablation) {
            ref_.clear_ablate();
        }
    }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(seq, last, n_max, p_min, out, p);
    }
    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        need(seq);
        return ref_.mtp_draft(seq, last, n_max, p_min, out, p_out);
    }
    bool draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row, float & p_top) override {
        need(seq);
        return ref_.mtp_draft_row(seq, last, first, row, p_top);
    }

  private:
    struct rp_data {
        int64_t pos = 0;
        std::vector<uint8_t> bytes;
    };
    void need(int32_t seq) const {
        if (std::find(live_.begin(), live_.end(), seq) == live_.end()) {
            throw error(strf("cpu backend: no sequence %d", seq));
        }
    }
    static ref_options ref_opts(const cpu_backend_options & o) {
        ref_options r;
        r.n_threads = o.n_threads;
        r.n_ubatch = o.n_ubatch;
        r.mtp = o.mtp;
        r.exl3 = o.exl3;
        if (o.kv == "auto") { r.kv_auto = true; r.kv_type = T_F16; }
        else if (o.kv == "f16") { r.kv_type = T_F16; }
        else if (o.kv == "q8") { r.kv_type = T_Q8_0; }
        else if (o.kv == "f32") { r.kv_type = T_F32; }
        else { throw error("--kv needs auto, f16, q8 or f32"); }
        return r;
    }

    cpu_backend_options opt_;
    ref_engine ref_;
    backend_info info_;
    backend_memory mem_;
    backend_counters counters_;
    std::vector<int32_t> live_;
    std::map<int32_t, rp_data> rps_;
    int32_t next_rp_ = 0;
    std::vector<float> rows_;
    uint64_t rp_bytes_ = 0;
};

}  // namespace

std::unique_ptr<backend> make_cpu_backend(const model & m, const cpu_backend_options & opt) {
    return std::unique_ptr<backend>(new cpu_backend(m, opt));
}

}  // namespace nc
