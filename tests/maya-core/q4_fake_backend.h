// Project Maya - qwen4moe
//
// Test doubles for the engine process (tests/maya-core/test_serve.cpp):
//   fake_backend  a backend (maya-core/q4_backend.h) whose "model" is a hash chain over a sequence's inputs. The
//                 chain value is the uncuttable state (like the Gated DeltaNet's): the only way back to a shorter
//                 length is a restore point, and a restore point applied to a sequence whose first inputs changed
//                 is caught (a stale point throws). The logits of a sequence are a function of its inputs alone, so
//                 a prompt read in any steps, or partly reused, gives the same answer as one read from 0.
//   pipe_in       an std::streambuf the test writes lines into and the engine's reader thread blocks on
//   pipe_out      an std::streambuf that hands complete lines to the test only when the engine flushes, each with
//                 the number of its flush (to check "ERR and DONE in one flush")
// Header-only; no file, process or platform call.

#pragma once

#include "q4_backend.h"
#include "src/exec/state_tx_guards.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <streambuf>
#include <string>
#include <vector>

namespace q4test {

// --- the fake model ----------------------------------------------------------------------------------------------

inline uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

constexpr uint64_t FAKE_H0 = 0x51ed270b9a3f1c4dull;  // the state of an empty sequence

inline uint64_t fake_mix(uint64_t h, int32_t tok) {
    return splitmix(h ^ (0x2545f4914f6cdd1dull * (uint64_t) (uint32_t) (tok + 1)));
}

inline uint64_t fake_state(const int32_t * toks, size_t n) {
    uint64_t h = FAKE_H0;
    for (size_t i = 0; i < n; ++i) {
        h = fake_mix(h, toks[i]);
    }
    return h;
}

// the logits after a sequence whose state is h: distinct values in [-8, 8), 2^-20 apart at most
inline void fake_logits(uint64_t h, uint32_t n_vocab, float * out) {
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const uint64_t r = splitmix(h + 0x632be59bd9b4e019ull * (i + 1));
        out[i]           = (float) ((double) (r >> 40) / (double) (1ull << 24) * 16.0 - 8.0);
    }
}

// The greedy answer the engine must write: n tokens after `prompt`, with `bias` added (-inf bans), lowest id on ties.
inline std::vector<int32_t> fake_greedy(std::vector<int32_t> seq, uint32_t n_vocab, size_t n,
                                        const std::map<int32_t, float> & bias = {}) {
    std::vector<int32_t> out;
    std::vector<float>   l(n_vocab);
    for (size_t k = 0; k < n; ++k) {
        fake_logits(fake_state(seq.data(), seq.size()), n_vocab, l.data());
        for (const auto & b : bias) {
            l[(size_t) b.first] += b.second;
        }
        int32_t best = 0;
        for (uint32_t i = 1; i < n_vocab; ++i) {
            if (l[i] > l[(size_t) best]) {
                best = (int32_t) i;
            }
        }
        out.push_back(best);
        seq.push_back(best);
    }
    return out;
}

// (outside the class: a default argument of the class's own constructor needs its initializers complete)
struct fake_options {
    uint32_t n_vocab   = 96;
    int64_t  n_ctx     = 4096;
    int32_t  n_seq_max = 2;
    int64_t  step_max  = 0;  // the largest step it takes (0: the caller's chunk)
    bool     rp_sizes  = true;  // rp_take says what a point holds (false: 0, and the engine counts state_per_seq)
    bool     mtp       = false; // repeat the pending token
    int32_t  verify_window = 0;
    bool     per_slot_verify = false;
};

class fake_backend final : public q4::backend {
  public:
    using options = fake_options;

    // Hooks, called on the engine's worker thread.
    // Before every step: the sequence, its length, the step's size. May block (to hold the engine mid-request while
    // the test sends a control line) or throw (a failing device).
    std::function<void(int32_t seq, int64_t len, int64_t n)> on_step;
    int64_t nan_at = -1;  // the logits of the position that makes a sequence this long are NaN

    // What happened, for the checks.
    int64_t              computed = 0;  // inputs run through the "model": prompt tokens read + decode steps
    std::vector<int64_t> steps;         // the size of every step, in order
    int64_t              restores = 0, clears = 0, taken = 0;
    int64_t              batch_calls = 0, batch_items = 0;  // step_batch: the calls, and their entries together
    uint64_t             peak_rp_bytes = 0;  // the most bytes restore points held at once
    size_t               peak_rps      = 0;  // the most restore points held at once
    bool                 io            = true;  // state_io()

    explicit fake_backend(const options & o = options()) : o_(o) {
        info_.name          = "fake";
        info_.description   = "a hash chain";
        info_.n_vocab       = o.n_vocab;
        info_.n_embd        = 8;
        info_.n_ctx         = o.n_ctx;
        info_.n_seq_max     = o.n_seq_max;
        info_.mtp           = o.mtp;
        info_.verify_window = o.verify_window;
        info_.n_threads     = 3;
        info_.kv_type       = "f32";
        info_.experts_total = 40 * 8;
        info_.experts_vram  = 0;
        info_.experts_ram   = 40 * 8;
    }

    const q4::backend_info & info() const override { return info_; }

    q4::backend_memory memory() const override {
        q4::backend_memory m;
        m.state_per_seq  = 8;
        m.kv_per_input   = 4;
        m.restore_points = restore_bytes_held();
        return m;
    }

    q4::backend_counters counters() const override { return ctr_; }

    size_t restore_points_held() const { return rps_.size(); }
    // A point costs as the CPU reference's does, a whole sequence state at its length: 16 + 4 bytes an input
    static uint64_t rp_cost(int64_t pos) { return 16 + 4 * (uint64_t) pos; }
    uint64_t        restore_bytes_held() const {
        uint64_t b = 0;
        for (const auto & r : rps_) {
            b += rp_cost(r.second.pos);
        }
        return b;
    }
    // the lengths of the points held, ascending
    std::vector<int64_t> restore_positions() const {
        std::vector<int64_t> p;
        for (const auto & r : rps_) {
            p.push_back(r.second.pos);
        }
        std::sort(p.begin(), p.end());
        return p;
    }

    int32_t seq_new() override {
        if ((int32_t) seqs_.size() >= o_.n_seq_max) {
            throw q4::error("fake: every sequence is in use");
        }
        int32_t id = 0;
        while (seqs_.count(id)) {
            ++id;
        }
        seqs_[id] = seq_state();
        return id;
    }

    void seq_free(int32_t seq) override {
        get(seq);
        seqs_.erase(seq);
        windows_.erase(seq);
    }

    void seq_clear(int32_t seq) override {
        get(seq) = seq_state();
        windows_.erase(seq);
        ++clears;
    }

    void seq_copy(int32_t src, int32_t dst) override {
        const seq_state s = get(src);
        get(dst)          = s;
    }

    int64_t seq_len(int32_t seq) const override { return (int64_t) get(seq).toks.size(); }

    // the inputs a sequence holds (the test's view of the cuttable part)
    const std::vector<int32_t> & tokens(int32_t seq) const { return get(seq).toks; }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        if (!o_.mtp) {
            return q4::backend::draft(seq, last, n_max, p_min, out);
        }
        out.assign((size_t) n_max, last);
        return n_max;
    }

    void window_keep(int32_t seq, int64_t len) override {
        seq_state & s = get(seq);
        if (!windows_.count(seq) || len < windows_.at(seq) || len > (int64_t) s.toks.size()) {
            throw q4::error("fake: wrong verify window");
        }
        s.toks.resize((size_t) len);
        s.h = fake_state(s.toks.data(), s.toks.size());
        windows_.erase(seq);
        ++window_keeps;
    }

    int64_t window_keeps = 0;
    int64_t grouped_windows = 0;

    bool grouped_verify() const override { return o_.per_slot_verify; }
    void append_batch(const std::vector<q4::append_entry> & entries) override {
        q4::backend::append_batch(entries);
        if (windows_.size() > 1) ++grouped_windows;
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        if (windows_.count(seq) || (!grouped_verify() && !windows_.empty())) {
            throw q4::error("fake: append before window_keep");
        }
        seq_state & s = get(seq);
        if (in.n < 0 || (in.n > 0 && in.tokens == nullptr) || in.embd != nullptr || in.pos != nullptr) {
            throw q4::error("fake: tokens only");
        }
        const int64_t len0 = (int64_t) s.toks.size();
        if (len0 + in.n > o_.n_ctx) {
            throw q4::error("fake: the context is full");
        }
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= o_.n_vocab) {
                throw q4::error("fake: a token outside the vocabulary");
            }
        }
        int64_t prev = len0;
        for (int64_t p : opt.snap_at) {
            if (p <= prev || p > len0 + in.n) {
                throw q4::error("fake: restore points out of order");
            }
            prev = p;
        }
        q4::append_result r;
        int64_t           step = opt.chunk > 0 ? opt.chunk : 512;
        if (o_.step_max > 0) {
            step = std::min(step, o_.step_max);
        }
        size_t             si = 0;
        int64_t            done = 0;
        std::vector<float> rows;
        while (done < in.n) {
            int64_t end = std::min(in.n, done + step);
            if (si < opt.snap_at.size()) {
                end = std::min(end, opt.snap_at[si] - len0);
            }
            if (on_step) {
                on_step(seq, (int64_t) s.toks.size(), end - done);
            }
            steps.push_back(end - done);
            for (int64_t i = done; i < end; ++i) {
                s.toks.push_back(in.tokens[i]);
                s.h = fake_mix(s.h, in.tokens[i]);
                ++computed;
                ++ctr_.inputs;
                ctr_.expert_lookups += 2;
                ctr_.expert_hits += 1;
                const bool want = opt.logits == q4::logits_mode::all ||
                                  (opt.logits == q4::logits_mode::last && i == in.n - 1);
                if (want) {
                    const size_t at = rows.size();
                    rows.resize(at + o_.n_vocab);
                    fake_logits(s.h, o_.n_vocab, rows.data() + at);
                    if ((int64_t) s.toks.size() == nan_at) {
                        rows[at + 1] = std::numeric_limits<float>::quiet_NaN();
                    }
                }
            }
            done = end;
            while (si < opt.snap_at.size() && opt.snap_at[si] == len0 + done) {
                r.snaps.push_back(rp_take(seq));
                ++si;
            }
            if (opt.progress && !opt.progress(done, in.n)) {
                break;
            }
        }
        r.n_done = done;
        if (opt.verify_window) {
            windows_[seq] = len0;
        }
        if (done == in.n && opt.logits_out && opt.logits != q4::logits_mode::none) {
            opt.logits_out->swap(rows);
        }
        return r;
    }

    // A batched step: the engine's several conversations append a token each in one call. Counted, then the default
    // (one append after another: the same bits as one at a time).
    void step_batch(const std::vector<q4::step_input> & in) override {
        ++batch_calls;
        batch_items += (int64_t) in.size();
        q4::backend::step_batch(in);
    }

    q4::restore_point rp_take(int32_t seq) override {
        const seq_state & s = get(seq);
        if (s.toks.empty()) {
            throw q4::error("fake: a restore point of an empty sequence");
        }
        const int32_t id = next_rp_++;
        rps_[id]         = rp{(int64_t) s.toks.size(), s.h};
        ++taken;
        note_peak();
        return q4::restore_point{id, (int64_t) s.toks.size(), o_.rp_sizes ? rp_cost((int64_t) s.toks.size()) : 0};
    }

    uint64_t rp_bytes_at(int64_t pos) const override { return o_.rp_sizes ? rp_cost(pos) : 0; }

    // --- state as bytes: "FKS" + count + tokens + h; a point "FKP" + pos + h ------------------------------------
    bool state_io() const override { return io; }

    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        const seq_state & s = get(seq);
        put(out, 0x534b46u);
        put(out, (uint64_t) s.toks.size());
        for (int32_t t : s.toks) {
            put(out, (uint32_t) t);
        }
        put(out, s.h);
    }

    void seq_read(int32_t seq, const uint8_t * d, size_t n) override {
        seq_state & dst = get(seq);
        size_t      at  = 0;
        if (n < 12 || take<uint32_t>(d, n, at) != 0x534b46u) {
            throw q4::error("fake: not a sequence's state");
        }
        const uint64_t k = take<uint64_t>(d, n, at);
        if (k > (uint64_t) o_.n_ctx || n != 4 + 8 + 4 * k + 8) {
            throw q4::error("fake: a sequence's state of a wrong length");
        }
        seq_state s;
        for (uint64_t i = 0; i < k; ++i) {
            s.toks.push_back((int32_t) take<uint32_t>(d, n, at));
            if (s.toks.back() < 0 || (uint32_t) s.toks.back() >= o_.n_vocab) {
                throw q4::error("fake: a token outside the vocabulary");
            }
        }
        s.h = take<uint64_t>(d, n, at);
        if (fake_state(s.toks.data(), s.toks.size()) != s.h) {
            throw q4::error("fake: a damaged sequence state");
        }
        dst = s;
    }

    void rp_write(int32_t id, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(id);
        if (it == rps_.end()) {
            throw q4::error("fake: no such restore point");
        }
        put(out, 0x504b46u);
        put(out, (uint64_t) it->second.pos);
        put(out, it->second.h);
    }

    q4::restore_point rp_read(const uint8_t * d, size_t n) override {
        size_t at = 0;
        if (n != 20 || take<uint32_t>(d, n, at) != 0x504b46u) {
            throw q4::error("fake: not a restore point");
        }
        const int64_t  pos = (int64_t) take<uint64_t>(d, n, at);
        const uint64_t h   = take<uint64_t>(d, n, at);
        if (pos <= 0 || pos > o_.n_ctx) {
            throw q4::error("fake: a restore point out of range");
        }
        const int32_t id = next_rp_++;
        rps_[id]         = rp{pos, h};
        note_peak();
        return q4::restore_point{id, pos, o_.rp_sizes ? rp_cost(pos) : 0};
    }

    void rp_free(int32_t id) override { rps_.erase(id); }

    void seq_restore(int32_t seq, int32_t id) override {
        seq_state & s  = get(seq);
        const auto  it = rps_.find(id);
        if (it == rps_.end()) {
            throw q4::error("fake: no such restore point");
        }
        const int64_t p = it->second.pos;
        if ((int64_t) s.toks.size() < p) {
            throw q4::error("fake: the sequence is shorter than the restore point");
        }
        if (fake_state(s.toks.data(), (size_t) p) != it->second.h) {
            throw q4::error("fake: a stale restore point (the sequence's first inputs changed)");
        }
        s.toks.resize((size_t) p);
        s.h = it->second.h;
        ++restores;
    }

  private:
    std::map<int32_t, int64_t> windows_;

    void note_peak() {
        peak_rp_bytes = std::max(peak_rp_bytes, restore_bytes_held());
        peak_rps      = std::max(peak_rps, rps_.size());
    }
    template <class T> static void put(std::vector<uint8_t> & o, T v) {
        for (size_t i = 0; i < sizeof(T); ++i) {
            o.push_back((uint8_t) ((uint64_t) v >> (8 * i)));
        }
    }
    template <class T> static T take(const uint8_t * d, size_t n, size_t & at) {
        if (n - at < sizeof(T) || at > n) {
            throw q4::error("fake: cut short");
        }
        uint64_t v = 0;
        for (size_t i = 0; i < sizeof(T); ++i) {
            v |= (uint64_t) d[at + i] << (8 * i);
        }
        at += sizeof(T);
        return (T) v;
    }

    struct seq_state {
        std::vector<int32_t> toks;
        uint64_t             h = FAKE_H0;
    };
    struct rp {
        int64_t  pos;
        uint64_t h;
    };

    seq_state & get(int32_t seq) {
        const auto it = seqs_.find(seq);
        if (it == seqs_.end()) {
            throw q4::error("fake: no such sequence");
        }
        return it->second;
    }
    const seq_state & get(int32_t seq) const {
        const auto it = seqs_.find(seq);
        if (it == seqs_.end()) {
            throw q4::error("fake: no such sequence");
        }
        return it->second;
    }

    options                      o_;
    q4::backend_info             info_;
    q4::backend_counters         ctr_;
    std::map<int32_t, seq_state> seqs_;
    std::map<int32_t, rp>        rps_;
    int32_t                      next_rp_ = 0;
};

// --- in-memory pipes -----------------------------------------------------------------------------------------------

using test_clock = std::chrono::steady_clock;

// What the test writes, read by the engine's reader thread through an std::istream.
class pipe_in final : public maya::exec::InterruptibleStreamBuf {
  public:
    void write(const std::string & s) {
        std::lock_guard<std::mutex> lk(m_);
        pending_ += s;
        cv_.notify_all();
    }

    void close() {
        std::lock_guard<std::mutex> lk(m_);
        closed_ = true;
        cv_.notify_all();
    }

    void interrupt_read() noexcept override { close(); }

    // Waits until the reader has taken every line written so far and blocks for more: the control lines among them
    // have been applied. False after the timeout.
    bool wait_drained(double timeout_s = 10.0) {
        std::unique_lock<std::mutex> lk(m_);
        return cv_.wait_for(lk, std::chrono::duration<double>(timeout_s),
                            [&] { return (pending_.empty() && waiting_) || closed_; });
    }

    // Waits until the reader has taken every character written so far (it may still be working on the last line:
    // a reader that ends at that line, as at QUIT, never blocks for more).
    bool wait_taken(double timeout_s = 10.0) {
        std::unique_lock<std::mutex> lk(m_);
        return cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return pending_.empty(); });
    }

  protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(m_);
        while (pending_.empty() && !closed_) {
            waiting_ = true;
            cv_.notify_all();
            cv_.wait(lk);
        }
        waiting_ = false;
        if (pending_.empty()) {
            return traits_type::eof();
        }
        cur_.swap(pending_);
        pending_.clear();
        cv_.notify_all();
        setg(&cur_[0], &cur_[0], &cur_[0] + cur_.size());
        return traits_type::to_int_type(cur_[0]);
    }

  private:
    std::mutex              m_;
    std::condition_variable cv_;
    std::string             pending_, cur_;
    bool                    closed_  = false;
    bool                    waiting_ = false;
};

// What the engine writes: a line reaches the test when the engine flushes, tagged with that flush's number.
class pipe_out : public std::streambuf {
  public:
    struct line {
        std::string         text;
        uint64_t            flush = 0;
        test_clock::time_point t;
    };

    // The next complete line; false after the timeout.
    bool next(line & out, double timeout_s = 10.0) {
        std::unique_lock<std::mutex> lk(m_);
        if (!cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return !q_.empty(); })) {
            return false;
        }
        out = q_.front();
        q_.pop_front();
        return true;
    }

    // Every line flushed so far (also those next() took), and the text written but not flushed yet.
    std::vector<line> all() {
        std::lock_guard<std::mutex> lk(m_);
        return all_;
    }
    std::string unflushed() {
        std::lock_guard<std::mutex> lk(m_);
        return partial_;
    }
    size_t queued() {
        std::lock_guard<std::mutex> lk(m_);
        return q_.size();
    }

  protected:
    int_type overflow(int_type c) override {
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            std::lock_guard<std::mutex> lk(m_);
            partial_ += traits_type::to_char_type(c);
        }
        return traits_type::not_eof(c);
    }

    std::streamsize xsputn(const char * s, std::streamsize n) override {
        std::lock_guard<std::mutex> lk(m_);
        partial_.append(s, (size_t) n);
        return n;
    }

    int sync() override {
        std::lock_guard<std::mutex> lk(m_);
        ++flushes_;
        size_t b = 0;
        for (size_t e = partial_.find('\n'); e != std::string::npos; e = partial_.find('\n', b)) {
            line l{partial_.substr(b, e - b), flushes_, test_clock::now()};
            q_.push_back(l);
            all_.push_back(l);
            b = e + 1;
        }
        partial_.erase(0, b);
        cv_.notify_all();
        return 0;
    }

  private:
    std::mutex              m_;
    std::condition_variable cv_;
    std::string             partial_;
    std::deque<line>        q_;
    std::vector<line>       all_;
    uint64_t                flushes_ = 0;
};

}  // namespace q4test
