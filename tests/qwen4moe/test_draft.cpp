// Project Maya - qwen4moe
//
// Tests of decoding with drafts (src/qwen4moe/q4_draft.*, the decode loop of q4_serve.cpp):
//   1. the CPU reference's batched rows: a window of inputs appended at once gives, row for row, the same bits as
//      the same inputs appended one at a time (also after a restore point); greedy equality of drafting rests on it
//   2. a fake backend with drafts (right, wrong, mixed): drafting on and off write the same tokens, LP and finish,
//      at every window, with end ids, max_new, stop ids, the thinking budget, starts=, restore points taken while
//      writing, a follow-up that reuses the state; no restore point is leaked; DP / DONE fields add up
//   3. prompt lookup on a fake whose rows depend on the last input alone (a text that repeats): equal tokens, drafts
//      kept
//   4. sampling: a seed repeats its answer with drafts; sampled drafting is rejection sampling over the target's p
//      and the head's q (sampler_test(): the rule's maths, greedy's tokens unchanged, and a chi-square over many
//      seeds that drafting keeps the plain draw's distribution)
//   5. the tiny models with an MTP block, through the CPU backend: MTP and lookup drafting against plain decoding,
//      acceptance counts printed; a head that proposes the plain run's text (spoiled every few drafts): drafts kept,
//      the same tokens and LP lines; sampled drafting through the same head's q

#include "q4_backend.h"
#include "q4_draft.h"
#include "q4_cal.h"
#include "q4_draft_cal.h"
#include "q4_fake_backend.h"
#include "q4_model.h"
#include "q4_ref.h"
#include "q4_serve.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <functional>
#include <istream>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

using ids_t = std::vector<int32_t>;
using q4test::pipe_out;

std::string str(const ids_t & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        s += (i ? "," : "") + std::to_string(v[i]);
    }
    return s;
}

std::vector<std::string> words(const std::string & line) {
    std::vector<std::string> w;
    std::istringstream       is(line);
    std::string              x;
    while (is >> x) {
        w.push_back(x);
    }
    return w;
}

std::string gen_line(int64_t max_new, const ids_t & ids, const std::string & keys = "") {
    return "GEN " + std::to_string(max_new) + (keys.empty() ? "" : " " + keys) + " " + str(ids);
}

// --- 1. batched rows of the CPU reference ----------------------------------------------------------------------

void test_batched_rows() {
    for (const char * name : {"q4tiny-full", "q4tiny-sparse", "q4tiny-wide", "q4tiny-split"}) {
        const std::string path = std::string("bench/qwen4moe/") + name + ".gguf";
        std::error_code   ec;
        if (!std::filesystem::exists(path, ec)) {
            std::printf("batched rows: %s absent: skipped\n", path.c_str());
            continue;
        }
        std::unique_ptr<q4::model> m = q4::model::load(path);
        const uint32_t             V = m->hp().n_vocab;
        q4::cpu_backend_options    co;
        co.n_threads = 3;
        co.n_ctx     = 512;
        co.mtp       = m->has_mtp();
        std::unique_ptr<q4::backend> be = q4::make_cpu_backend(*m, co);
        ids_t                        p, t;
        for (int i = 0; i < 37; ++i) {
            p.push_back((int32_t) (32 + (13 * i) % 500));
        }
        for (int i = 0; i < 16; ++i) {
            t.push_back((int32_t) (40 + (29 * i) % 480));
        }
        q4::append_options al;
        al.logits = q4::logits_mode::last;
        q4::append_options aa;
        aa.logits = q4::logits_mode::all;
        auto app = [&](int32_t s, const int32_t * x, size_t n, const q4::append_options & o) {
            std::vector<float> r;
            q4::append_options oo = o;
            oo.logits_out         = &r;
            q4::seq_input in;
            in.n      = (int64_t) n;
            in.tokens = x;
            be->append(s, in, oo);
            return r;
        };
        // one at a time
        const int32_t      a = be->seq_new();
        std::vector<float> one;
        app(a, p.data(), p.size(), al);
        for (size_t i = 0; i < t.size(); ++i) {
            const std::vector<float> r = app(a, &t[i], 1, al);
            one.insert(one.end(), r.begin(), r.end());
        }
        be->seq_free(a);
        // all at once; in windows of 3, 5 and 8 (as rounds of a drafted decode); after a restore point
        for (size_t w : {16u, 3u, 5u, 8u}) {
            const int32_t b = be->seq_new();
            app(b, p.data(), p.size(), al);
            std::vector<float> got;
            for (size_t i = 0; i < t.size(); i += w) {
                const size_t             n = std::min(w, t.size() - i);
                const std::vector<float> r = app(b, &t[i], n, aa);
                got.insert(got.end(), r.begin(), r.end());
            }
            CHECKF(got.size() == one.size() && std::memcmp(got.data(), one.data(), one.size() * 4) == 0,
                   "%s: window %zu: the rows are not the single steps' bits", name, w);
            be->seq_free(b);
        }
        {
            const int32_t b = be->seq_new();
            app(b, p.data(), p.size(), al);
            const q4::restore_point rp = be->rp_take(b);
            ids_t                   junk(t.size(), 77);
            app(b, junk.data(), junk.size(), aa);  // a rejected window
            be->seq_restore(b, rp.id);
            const std::vector<float> r = app(b, t.data(), t.size(), aa);
            CHECKF(r.size() == one.size() && std::memcmp(r.data(), one.data(), one.size() * 4) == 0,
                   "%s: after a restore point the rows are not the single steps' bits", name);
            // and the MTP head drafts the same after the restore as on a fresh sequence
            if (co.mtp) {
                std::vector<int32_t> d1, d2;
                std::vector<float>   p1, p2;
                be->draft_p(b, 50, 4, 0.0f, d1, p1);
                const int32_t c = be->seq_new();
                app(c, p.data(), p.size(), al);
                app(c, t.data(), t.size(), aa);
                be->draft_p(c, 50, 4, 0.0f, d2, p2);
                CHECKF(d1 == d2 && p1 == p2, "%s: MTP drafts after a restore %s vs fresh %s", name, str(d1).c_str(),
                       str(d2).c_str());
                CHECK(d1.size() == 4 && p1.size() == 4);
                be->seq_free(c);
            }
            be->rp_free(rp.id);
            be->seq_free(b);
        }
        std::printf("batched rows: %s: %zu rows bit-equal at windows 1/3/5/8/16 and after a restore%s\n", name,
                    t.size(), co.mtp ? "; MTP drafts equal" : "");
    }
}

// --- 2. a fake backend with drafts -------------------------------------------------------------------------------

constexpr uint32_t V     = 96;
constexpr int32_t  END_A = 1;
constexpr int32_t  END_B = 2;
constexpr int32_t  THINK = 3;

// fake_backend with an MTP head: draft() proposes the model's own greedy continuation (the end ids banned), the
// draft at every `wrong_every`-th proposal made wrong (0: never, 1: always). rows: "chain" (fake_backend's, a hash
// of every input) or "ngram" (a hash of the last input alone: greedy text falls into a short cycle).
class draft_fake final : public q4::backend {
  public:
    q4test::fake_backend inner;
    int                  wrong_every = 0;
    bool                 ngram       = false;
    bool                 nan_wrong   = false;  // the row read after a spoiled draft is NaN (its row is never used)
    uint64_t             salt        = 0;      // other rows (another expert placement): mixed into every row's state
    uint64_t             batch_salt  = 0;      // rows that depend on the batch: mixed into the rows of a drafted append
    uint64_t             drafted = 0, draft_calls = 0;
    std::set<std::pair<size_t, int32_t>> spoiled;  // (position, token) of every spoiled draft
    q4::backend_info     info_;
    uint64_t             win_calls = 0;
    uint64_t             rp_calls  = 0;
    int32_t              win_seq   = -1;
    int64_t              win_len0  = 0;
    int64_t              win_len1  = 0;
    int32_t              win_rp    = -1;
    ids_t                win_toks;

    explicit draft_fake(const q4test::fake_options & o = q4test::fake_options(), int32_t vw = 0) : inner(o) {
        info_               = inner.info();
        info_.mtp           = true;
        info_.verify_window = vw;
    }

    void row(const int32_t * toks, size_t n, float * out, uint64_t extra = 0) const {
        if (!ngram) {
            q4test::fake_logits(q4test::fake_state(toks, n) ^ salt ^ extra, V, out);
            return;
        }
        const size_t k = std::min<size_t>(1, n);
        q4test::fake_logits(q4test::fake_state(toks + n - k, k), V, out);
    }

    const q4::backend_info & info() const override { return info_; }
    q4::backend_memory       memory() const override { return inner.memory(); }
    q4::backend_counters     counters() const override { return inner.counters(); }
    int32_t                  seq_new() override { return inner.seq_new(); }
    void                     seq_free(int32_t s) override { inner.seq_free(s); }
    void                     seq_clear(int32_t s) override { inner.seq_clear(s); }
    void                     seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
    int64_t                  seq_len(int32_t s) const override { return inner.seq_len(s); }
    q4::restore_point        rp_take(int32_t s) override { ++rp_calls; return inner.rp_take(s); }
    void                     rp_free(int32_t r) override { inner.rp_free(r); }
    void                     seq_restore(int32_t s, int32_t r) override { inner.seq_restore(s, r); }
    void                     window_keep(int32_t s, int64_t len) override {
        ++win_calls;
        if (win_seq != s || len <= win_len0 || len > win_len1) {
            throw q4::error("draft_fake: invalid window_keep");
        }
        const int64_t keep = len - win_len0;
        const int32_t rp   = win_rp;
        win_seq            = -1;
        win_rp             = -1;
        if (len < win_len1) {
            inner.seq_restore(s, rp);
            q4::seq_input si;
            si.n      = keep;
            si.tokens = win_toks.data();
            q4::append_options ao;
            ao.logits = q4::logits_mode::none;
            inner.append(s, si, ao);
        }
        if (rp >= 0) {
            inner.rp_free(rp);
        }
    }
    uint64_t                 rp_bytes_at(int64_t pos) const override { return inner.rp_bytes_at(pos); }
    bool                     state_io() const override { return inner.state_io(); }
    void seq_write(int32_t s, std::vector<uint8_t> & o) const override { inner.seq_write(s, o); }
    void seq_read(int32_t s, const uint8_t * d, size_t n) override { inner.seq_read(s, d, n); }
    void rp_write(int32_t r, std::vector<uint8_t> & o) const override { inner.rp_write(r, o); }
    q4::restore_point rp_read(const uint8_t * d, size_t n) override { return inner.rp_read(d, n); }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        if (win_rp >= 0) {
            inner.rp_free(win_rp);
            win_rp = -1;
        }
        win_seq                = -1;
        const size_t      len0 = inner.tokens(seq).size();
        int32_t           rp   = -1;
        if (opt.verify_window) {
            if (info_.verify_window < 2 || in.n < 2 || in.n > info_.verify_window) {
                throw q4::error("draft_fake: invalid verify_window append");
            }
            rp = inner.rp_take(seq).id;
            win_toks.assign(in.tokens, in.tokens + in.n);
        }
        // This wrapper implements window_keep with its own restore point. The inner backend
        // has no window support enabled and never receives the wrapper's window_keep call.
        auto inner_opt = opt;
        inner_opt.verify_window = false;
        q4::append_result r = inner.append(seq, in, inner_opt);
        if (opt.verify_window) {
            if (r.n_done == in.n) {
                win_seq  = seq;
                win_len0 = (int64_t) len0;
                win_len1 = (int64_t) len0 + in.n;
                win_rp   = rp;
            } else if (rp >= 0) {
                inner.rp_free(rp);
            }
        }
        if ((ngram || salt != 0 || batch_salt != 0 || nan_wrong) && opt.logits_out &&
            opt.logits != q4::logits_mode::none && r.n_done == in.n) {
            const uint64_t extra = opt.logits == q4::logits_mode::all && in.n > 1 ? batch_salt : 0;
            const ids_t & t = inner.tokens(seq);
            std::vector<float> & o = *opt.logits_out;
            const size_t first = opt.logits == q4::logits_mode::all ? len0 + 1 : t.size();
            for (size_t e = first, k = 0; e <= t.size(); ++e, ++k) {
                if (ngram || salt != 0 || batch_salt != 0) {
                    row(t.data(), e, o.data() + k * V, extra);
                }
                if (nan_wrong && spoiled.count({e - 1, t[e - 1]}) != 0) {
                    o[k * V + 1] = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }
        return r;
    }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(seq, last, n_max, p_min, out, p);
    }

    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p) override {
        (void) p_min;
        out.clear();
        p.clear();
        ++draft_calls;
        ids_t              h = inner.tokens(seq);
        std::vector<float> l(V);
        h.push_back(last);
        for (int32_t i = 0; i < n_max; ++i) {
            row(h.data(), h.size(), l.data());
            l[END_A] = l[END_B] = -1e30f;
            int32_t best = 0;
            for (uint32_t v = 1; v < V; ++v) {
                if (l[v] > l[(size_t) best]) {
                    best = (int32_t) v;
                }
            }
            ++drafted;
            if (wrong_every > 0 && drafted % (uint64_t) wrong_every == 0) {
                best = 4 + (best + 7) % (int32_t) (V - 4);
                spoiled.insert({h.size(), best});
            }
            out.push_back(best);
            p.push_back(0.9f);
            h.push_back(best);
        }
        return (int32_t) out.size();
    }
};

struct reply {
    ids_t                    T;
    std::vector<std::string> lp, stat, err, dp, done;
    bool                     ok = false;
    std::string finish() const { return done.size() == 10 ? done[4] : "?"; }
    int64_t     kept() const { return done.size() == 10 ? std::stoll(done[5]) : -1; }
    int64_t     offered() const { return done.size() == 10 ? std::stoll(done[6]) : -1; }
    int64_t     reused() const { return done.size() == 10 ? std::stoll(done[7]) : -1; }
};

reply read_reply(pipe_out & out, double timeout = 30.0) {
    reply          r;
    pipe_out::line l;
    while (out.next(l, timeout)) {
        const std::vector<std::string> w = words(l.text);
        if (w.empty()) {
            continue;
        }
        if (w[0] == "T") {
            r.T.push_back((int32_t) std::stol(w[1]));
        } else if (w[0] == "LP") {
            r.lp.push_back(l.text);
        } else if (w[0] == "STAT") {
            r.stat.push_back(l.text);
        } else if (w[0] == "ERR") {
            r.err.push_back(l.text);
        } else if (w[0] == "DP") {
            r.dp.push_back(l.text);
        } else if (w[0] == "DONE") {
            r.done = std::vector<std::string>(w.begin() + 1, w.end());
            r.ok   = true;
            break;
        }
    }
    return r;
}

// a serve session on a backend, on its own thread
struct session {
    q4test::pipe_in                    pin;
    pipe_out                           pout, plog;
    std::istream                       in{&pin};
    std::ostream                       out{&pout}, log{&plog};
    std::unique_ptr<q4::serve_session> s;
    std::thread                        th;
    std::atomic<int>                   rc{-1};
    std::string                        info;

    session(q4::backend & be, const q4::serve_options & so) {
        s.reset(new q4::serve_session(be, so, in, out, log));
        th = std::thread([this] { rc = s->run(); });
        pipe_out::line l;
        while (pout.next(l, 30.0)) {
            if (l.text.rfind("INFO experts=", 0) == 0) {
                info = l.text;
            }
            if (l.text.rfind("READY", 0) == 0) {
                break;
            }
        }
    }
    ~session() {
        pin.write("QUIT\n");
        th.join();
    }
    reply ask(const std::string & line, double timeout = 30.0) {
        pin.write(line + "\n");
        return read_reply(pout, timeout);
    }
};

q4::serve_options fake_opts(bool mtp, bool lookup) {
    q4::serve_options so;
    so.arch        = "qwen4exp";
    so.end_ids     = {END_B, END_A};
    so.mtp         = mtp;
    so.draft.mtp   = mtp;
    so.draft.lookup = lookup;
    so.spec        = q4::draft_choice_name(mtp, lookup);
    so.stat_every  = 5;
    return so;
}

// the DP line's fields
std::map<std::string, std::string> dp_fields(const std::string & l) {
    std::map<std::string, std::string> f;
    for (const std::string & w : words(l)) {
        const size_t e = w.find('=');
        if (e != std::string::npos) {
            f[w.substr(0, e)] = w.substr(e + 1);
        }
    }
    return f;
}

void test_fake_mtp() {
    const ids_t p = {10, 20, 30, 40, 50, 60, 11, 21, 31};
    // the model's greedy text under the requests' bans: the soft close's boundary is one of these tokens
    const ids_t  g      = q4test::fake_greedy(p, V, 20, {{END_A, -100.0f}, {END_B, -100.0f}});
    const size_t soft_k = 3;  // (the 4th token written: inside every window of 2 or more)
    struct req {
        std::string keys;
        int64_t     max_new;
    };
    const std::vector<req> reqs = {
        {"logit_bias=1:-100,2:-100", 40},                                 // length
        {"", 60},                                                         // an end id (may come)
        {"logit_bias=1:-100,2:-100 stop_ids=17,33,61", 60},               // stop ids
        {"logit_bias=1:-100,2:-100 think_end=3 think_budget=7", 30},      // the forced close inside a window
        {"logit_bias=1:-100,2:-100 logprobs=3", 25},                      // LP lines
        {"logit_bias=1:-100,2:-100 penalty_repeat=1.3 penalty_last_n=8", 30},  // penalties read the history
        {"logit_bias=1:-100,2:-100 starts=44,45;44,46,47", 20},           // starts=: masked rows
        // the soft close inside a drafted window: the boundary token is a kept draft, the forced </think> is not
        {"logit_bias=1:-100,2:-100 logprobs=3 think_end=3 think_soft=" + std::to_string(soft_k + 1) +
             " think_stop=" + std::to_string(g[soft_k]), 25},
        {"logit_bias=1:-100,2:-100", 1},                                  // max_new 1: no drafts at all
    };
    const size_t soft_req = 7;  // (the soft close's request in `reqs`)
    // plain: drafting off at the start
    std::vector<reply> want;
    {
        draft_fake                 be;
        q4::serve_options          so = fake_opts(false, false);
        session                    s(be, so);
        for (const req & q : reqs) {
            want.push_back(s.ask(gen_line(q.max_new, p, q.keys)));
            CHECK(want.back().ok && want.back().err.empty() && want.back().dp.empty());
        }
        CHECK(be.draft_calls == 0);
    }
    uint64_t total_kept = 0, total_offered = 0;
    for (int vw : {0, 8}) {
      for (int wrong : {0, 1, 3}) {
        for (int win : {2, 3, 4, 8, 16}) {
            draft_fake be(q4test::fake_options(), vw);
            be.wrong_every = wrong;
            q4::serve_options so = fake_opts(true, false);
            session           s(be, so);
            CHECK(s.info.find(" spec=mtp mtp=1 lookup=0") != std::string::npos);
            for (size_t i = 0; i < reqs.size(); ++i) {
                const reply r = s.ask(gen_line(reqs[i].max_new, p, reqs[i].keys + " spec=" + std::to_string(win)));
                const std::string tag = "wrong_every " + std::to_string(wrong) + " spec " + std::to_string(win) +
                                        " req " + std::to_string(i);
                CHECKF(r.ok && r.err.empty() && r.T == want[i].T, "%s: %s vs %s", tag.c_str(), str(r.T).c_str(),
                       str(want[i].T).c_str());
                CHECKF(r.finish() == want[i].finish(), "%s: finish %s vs %s", tag.c_str(), r.finish().c_str(),
                       want[i].finish().c_str());
                CHECKF(r.lp == want[i].lp, "%s: LP lines differ", tag.c_str());
                CHECK(r.stat.size() == want[i].stat.size());
                CHECKF(r.dp.size() == 1, "%s: %zu DP lines", tag.c_str(), r.dp.size());
                if (r.dp.size() == 1) {
                    auto f = dp_fields(r.dp[0]);
                    CHECK(std::stoll(f["kept"]) == r.kept() && std::stoll(f["offered"]) == r.offered());
                    CHECK(std::stoll(f["ds_kept"]) == r.kept() && f["lk_offered"] == "0");
                    CHECK(r.kept() <= r.offered());
                    if (wrong == 1) {
                        CHECK(r.kept() == 0);
                    }
                    if (i == soft_req) {  // (the close rode a verified round: the boundary was drafted, </think> follows it)
                        CHECKF(r.T.size() > soft_k + 1 && r.T[soft_k] == g[soft_k] && r.T[soft_k + 1] == THINK,
                               "%s: no soft close at %zu: %s", tag.c_str(), soft_k, str(r.T).c_str());
                        if (wrong == 0) {
                            CHECKF(r.kept() > 0, "%s: not one draft kept", tag.c_str());
                        }
                    }
                    // (the head bans the end ids: without logit_bias it is wrong where the model would end)
                    if (wrong == 0 && !reqs[i].keys.empty() && reqs[i].keys.find("think_budget") == std::string::npos &&
                        reqs[i].keys.find("think_soft") == std::string::npos &&
                        reqs[i].keys.find("stop_ids") == std::string::npos &&
                        reqs[i].keys.find("starts") == std::string::npos &&
                        reqs[i].keys.find("penalty") == std::string::npos) {
                        // the drafts are the model's greedy text: all kept but where the request ended
                        CHECKF(r.offered() - r.kept() <= 1, "%s: kept %lld of %lld", tag.c_str(),
                               (long long) r.kept(), (long long) r.offered());
                    }
                    total_kept += (uint64_t) r.kept();
                    total_offered += (uint64_t) r.offered();
                }
                // between requests the sequence holds no restore point of the decode loop
                CHECKF(be.inner.restore_points_held() <= 8, "%s: %zu points held", tag.c_str(),
                       be.inner.restore_points_held());
            }
            // a request can turn the head off: plain again, no DP line
            const reply off = s.ask(gen_line(reqs[0].max_new, p, reqs[0].keys + " spec_mtp=0"));
            CHECK(off.T == want[0].T && off.dp.empty() && off.kept() == 0 && off.offered() == 0);
            const reply one = s.ask(gen_line(reqs[0].max_new, p, reqs[0].keys + " spec=1"));
            CHECK(one.T == want[0].T && one.dp.empty());
            // bad values are refused
            for (const char * bad : {"spec=0", "spec=17", "spec_min_p=2", "spec_n_min=16", "suffix_draft=65",
                                     "lookup_trust=2", "spec_mtp=x", "spec_cum=-1"}) {
                const reply b = s.ask(gen_line(5, p, bad));
                CHECKF(b.err.size() == 1 && b.T.empty(), "%s: not refused", bad);
            }
            if (vw > 0 && win <= vw) {
                CHECK(be.win_calls > 0);
            }
        }
      }
    }
    std::printf("fake mtp: drafts kept %llu of %llu offered over every window and error rate\n",
                (unsigned long long) total_kept, (unsigned long long) total_offered);
}

// restore points taken while writing (snapshot_written) and a follow-up that goes on from the written text: the
// fake catches a stale point, so a point at the wrong length fails the follow-up
void test_fake_points() {
    const ids_t p = {12, 22, 32, 42, 52, 62, 72};
    for (int64_t every : {0, 3, 5, 7}) {
        reply           want_a, want_b;
        std::vector<int64_t> want_pts;
        for (int pass = 0; pass < 2; ++pass) {
            draft_fake be;
            be.wrong_every = 3;
            q4::serve_options so = fake_opts(pass == 1, false);
            so.snapshot_written  = every;
            so.snapshots_max     = 64;
            session     s(be, so);
            const reply a = s.ask(gen_line(31, p, "logit_bias=1:-100,2:-100 spec=8"));
            ids_t       f = p;
            f.insert(f.end(), a.T.begin(), a.T.end());
            f.push_back(9);
            const reply b = s.ask(gen_line(12, f, "logit_bias=1:-100,2:-100 spec=5"));
            // a prompt that leaves the written text in the middle: back to a point taken while writing
            ids_t g(f.begin(), f.begin() + (ptrdiff_t) (p.size() + 17));
            g.push_back(8);
            const reply c = s.ask(gen_line(6, g, "logit_bias=1:-100,2:-100"));
            const std::string tag = "every " + std::to_string(every) + (pass ? " drafted" : " plain");
            CHECKF(a.ok && b.ok && c.ok && a.err.empty() && b.err.empty() && c.err.empty(), "%s: %s %s %s",
                   tag.c_str(), a.err.empty() ? "" : a.err[0].c_str(), b.err.empty() ? "" : b.err[0].c_str(),
                   c.err.empty() ? "" : c.err[0].c_str());
            CHECKF(b.reused() == (int64_t) f.size() - 2, "%s: reused %lld", tag.c_str(), (long long) b.reused());
            if (pass == 0) {
                want_a = a;
                want_b = b;
            } else {
                CHECK(a.T == want_a.T && b.T == want_b.T);
            }
            if (every > 0) {
                const int64_t r = c.reused();
                CHECKF(r >= (int64_t) p.size() + 17 - every && r <= (int64_t) p.size() + 17, "%s: reused %lld",
                       tag.c_str(), (long long) r);
                CHECKF((r - (int64_t) p.size()) % every == 0 || r == (int64_t) p.size() + 17,
                       "%s: reused %lld", tag.c_str(), (long long) r);
            }
        }
    }
    std::printf("fake points: written-token restore points land at their lengths with drafting on\n");
}

// a non-finite row: at a draft's row that is rejected (no error: plain decoding never reads it) and at a row used
void test_fake_nan() {
    const ids_t p = {10, 20, 30, 40, 50, 60};
    draft_fake  ref;
    const ids_t g = q4test::fake_greedy(p, V, 12, {{END_A, -100.0f}, {END_B, -100.0f}});
    {
        draft_fake be;
        be.inner.nan_at = (int64_t) p.size() + 5;  // the row after the 5th written token (used: an error)
        session     s(be, fake_opts(true, false));
        const reply r = s.ask(gen_line(12, p, "logit_bias=1:-100,2:-100 spec=8"));
        CHECKF(r.err.size() == 1 && r.T == ids_t(g.begin(), g.begin() + 5), "used NaN row: %s",
               str(r.T).c_str());
        const reply r2 = s.ask(gen_line(4, {7, 8, 9}, "logit_bias=1:-100,2:-100 spec=8"));
        CHECK(r2.ok && r2.err.empty() && r2.T.size() == 4);
    }
    {
        // every draft spoiled, the row read after each spoiled draft NaN: rejected rows are never read
        draft_fake be;
        be.wrong_every = 1;
        be.nan_wrong   = true;
        session     s(be, fake_opts(true, false));
        const reply r = s.ask(gen_line(12, p, "logit_bias=1:-100,2:-100 spec=8"));
        CHECKF(r.ok && r.err.empty() && r.T == g, "rejected NaN row: %s vs %s", str(r.T).c_str(), str(g).c_str());
        CHECKF(r.offered() > 0 && r.kept() == 0 && !be.spoiled.empty(), "rejected NaN row: kept %lld offered %lld",
               (long long) r.kept(), (long long) r.offered());
    }
    std::printf("fake nan: an error at the row a token is read from, none at a rejected draft's row\n");
}

// --- 3. prompt lookup ------------------------------------------------------------------------------------------

void test_fake_lookup() {
    const ids_t p = {14, 24, 34, 44, 54, 64, 74, 84, 15, 25};
    reply       want;
    {
        draft_fake be;
        be.ngram = true;
        session s(be, fake_opts(false, false));
        want = s.ask(gen_line(80, p, "logit_bias=1:-100,2:-100"));
        CHECK(want.ok && want.T.size() == 80);
    }
    // the greedy text of a last-two-inputs model is a cycle: lookup must keep drafts
    for (const char * keys : {"suffix_draft=1", "suffix_draft=1 lookup_trust=1", "suffix_draft=3 spec=16",
                              "suffix_draft=2 spec=3"}) {
        draft_fake be;
        be.ngram = true;
        session     s(be, fake_opts(false, true));
        const reply r = s.ask(gen_line(80, p, std::string("logit_bias=1:-100,2:-100 ") + keys));
        CHECKF(r.T == want.T, "lookup %s: tokens differ", keys);
        CHECK(r.dp.size() == 1);
        if (r.dp.size() == 1) {
            auto f = dp_fields(r.dp[0]);
            CHECKF(std::stoll(f["lk_kept"]) > 20 && f["ds_offered"] == "0", "lookup %s: %s", keys, r.dp[0].c_str());
            std::printf("fake lookup %-32s %s\n", keys, r.dp[0].c_str());
        }
        CHECK(be.draft_calls == 0);
    }
    // both sources, with the head wrong every second draft
    {
        draft_fake be;
        be.ngram       = true;
        be.wrong_every = 2;
        session     s(be, fake_opts(true, true));
        CHECK(s.info.find(" spec=mtp+lookup mtp=1 lookup=1") != std::string::npos);
        const reply r = s.ask(gen_line(80, p, "logit_bias=1:-100,2:-100 suffix_draft=1"));
        CHECK(r.T == want.T && r.dp.size() == 1);
        if (r.dp.size() == 1) {
            std::printf("fake mtp+lookup: %s\n", r.dp[0].c_str());
        }
    }
}

// --- 4. sampling ---------------------------------------------------------------------------------------------------

void test_fake_sampled() {
    const ids_t p = {16, 26, 36, 46, 56};
    for (const char * keys : {"temperature=0.8 seed=7", "temperature=1.3 top_k=20 seed=99",
                              "temperature=0.6 top_p=0.9 min_p=0.02 seed=3"}) {
        reply want;
        {
            draft_fake be;
            session    s(be, fake_opts(false, false));
            want = s.ask(gen_line(40, p, std::string("logit_bias=1:-100,2:-100 ") + keys));
        }
        for (int wrong : {0, 2}) {
            draft_fake be;
            be.wrong_every = wrong;
            session     s(be, fake_opts(true, false));
            const reply r = s.ask(gen_line(40, p, std::string("logit_bias=1:-100,2:-100 spec=6 ") + keys));
            CHECKF(r.T == want.T, "sampled %s, wrong_every %d: %s vs %s", keys, wrong, str(r.T).c_str(),
                   str(want.T).c_str());
        }
    }
    std::ostringstream os;
    const int          bad = q4::sampler_test(os, 1, 40000);
    CHECKF(bad == 0, "sampler_test: %s", os.str().c_str());
    const std::string s = os.str();
    const size_t      k = s.rfind("sampler-test:");
    std::printf("%s", k == std::string::npos ? "sampler-test: no summary\n" : s.substr(k).c_str());
}

// --- 5. the tiny models with an MTP block ----------------------------------------------------------------------

// forwards to a real backend; its draft head proposes a known text's continuation (the plain run's tokens), the
// draft at every `wrong_every`-th proposal spoiled (0: never): drafts are kept, and the kept rows, the bonus row and
// rounds without a rollback come from the real backend's batched compute
class oracle_backend final : public q4::backend {
  public:
    q4::backend & b;
    ids_t         text;  // the prompt and the plain run's tokens
    int           wrong_every = 0;
    uint64_t      drafted     = 0;

    oracle_backend(q4::backend & be, const ids_t & t) : b(be), text(t) {}

    const q4::backend_info & info() const override { return b.info(); }
    q4::backend_memory       memory() const override { return b.memory(); }
    q4::backend_counters     counters() const override { return b.counters(); }
    int32_t                  seq_new() override { return b.seq_new(); }
    void                     seq_free(int32_t s) override { b.seq_free(s); }
    void                     seq_clear(int32_t s) override { b.seq_clear(s); }
    void                     seq_copy(int32_t x, int32_t y) override { b.seq_copy(x, y); }
    int64_t                  seq_len(int32_t s) const override { return b.seq_len(s); }
    q4::append_result append(int32_t s, const q4::seq_input & in, const q4::append_options & o) override {
        return b.append(s, in, o);
    }
    q4::restore_point rp_take(int32_t s) override { return b.rp_take(s); }
    void              rp_free(int32_t r) override { b.rp_free(r); }
    void              seq_restore(int32_t s, int32_t r) override { b.seq_restore(s, r); }
    uint64_t          rp_bytes_at(int64_t pos) const override { return b.rp_bytes_at(pos); }
    bool              state_io() const override { return b.state_io(); }
    void seq_write(int32_t s, std::vector<uint8_t> & o) const override { b.seq_write(s, o); }
    void seq_read(int32_t s, const uint8_t * d, size_t n) override { b.seq_read(s, d, n); }
    void rp_write(int32_t r, std::vector<uint8_t> & o) const override { b.rp_write(r, o); }
    q4::restore_point rp_read(const uint8_t * d, size_t n) override { return b.rp_read(d, n); }
    bool tap_layers(const std::vector<int32_t> & l) override { return b.tap_layers(l); }
    bool tap_read(int32_t s, std::vector<float> & o) override { return b.tap_read(s, o); }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(seq, last, n_max, p_min, out, p);
    }
    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p) override {
        (void) p_min;
        out.clear();
        p.clear();
        const size_t at = (size_t) b.seq_len(seq);  // `last` goes here
        if (at >= text.size() || text[at] != last) {
            return 0;
        }
        for (size_t i = at + 1; i < text.size() && out.size() < (size_t) n_max; ++i) {
            int32_t t = text[i];
            ++drafted;
            if (wrong_every > 0 && drafted % (uint64_t) wrong_every == 0) {
                t = t == 33 ? 34 : 33;
            }
            out.push_back(t);
            p.push_back(0.9f);
        }
        return (int32_t) out.size();
    }
};

void test_tiny_mtp() {
    for (const char * name : {"q4tiny-full", "q4tiny-sparse", "q4tiny-wide"}) {
        const std::string path = std::string("bench/qwen4moe/") + name + ".gguf";
        std::error_code   ec;
        if (!std::filesystem::exists(path, ec)) {
            std::printf("tiny mtp: %s absent: skipped\n", path.c_str());
            continue;
        }
        std::unique_ptr<q4::model> m = q4::model::load(path);
        if (!m->has_mtp()) {
            continue;
        }
        q4::cpu_backend_options co;
        co.n_threads = 3;
        co.n_ctx     = 1024;
        co.mtp       = true;
        std::unique_ptr<q4::backend> be = q4::make_cpu_backend(*m, co);
        CHECK(be->info().mtp);
        q4::serve_options so;
        so.arch         = "qwen4exp";
        so.end_ids      = {556, 558, 575, 576, 577};
        so.n_ctx        = 1024;
        so.mtp          = true;
        so.draft.mtp    = true;
        so.draft.lookup = true;
        so.spec         = "mtp+lookup";
        so.snapshot_written = 6;
        ids_t p;
        for (int i = 0; i < 29; ++i) {
            p.push_back((int32_t) (32 + (7 * i) % 500));
        }
        const std::string bans = "logit_bias=556:-100,558:-100,575:-100,576:-100,577:-100";
        reply             want;
        {
            session s(*be, so);
            want = s.ask(gen_line(40, p, bans + " spec=1"));
            CHECK(want.ok && want.err.empty() && want.T.size() == 40);
            for (const char * keys : {"spec_min_p=0 spec=4", "spec_min_p=0 spec=8 suffix_draft=0",
                                      "spec_min_p=0.3 spec=16", "spec_mtp=0 suffix_draft=1 spec=8",
                                      "spec_n_min=3 spec_min_p=0.9 spec=8 suffix_draft=0", "spec_cum=0.2 spec=8"}) {
                const reply r = s.ask(gen_line(40, p, bans + " " + keys));
                CHECKF(r.ok && r.err.empty() && r.T == want.T, "%s %s: %s vs %s", name, keys, str(r.T).c_str(),
                       str(want.T).c_str());
                CHECK(r.dp.size() == 1);
                std::printf("tiny %s %-48s %s\n", name, keys, r.dp.empty() ? "(no DP)" : r.dp[0].c_str());
                if (std::string(keys).find("spec_n_min=3") != std::string::npos && r.dp.size() == 1) {
                    // spec_n_min drafts are offered whatever the adaptive length after a rejection
                    CHECKF(r.dp[0].find(",3:") != std::string::npos, "%s %s: %s", name, keys, r.dp[0].c_str());
                }
            }
            // a follow-up that continues the written text: the state reused, the same tokens as plain from 0
            ids_t f = p;
            f.insert(f.end(), want.T.begin(), want.T.begin() + 20);
            const reply c = s.ask(gen_line(20, f, bans + " spec_min_p=0 spec=8"));
            // (the sequence holds more than this prompt: it goes on from the point taken at 18 written tokens)
            CHECKF(c.ok && c.err.empty() && c.T == ids_t(want.T.begin() + 20, want.T.end()), "%s: follow-up %s", name,
                   str(c.T).c_str());
            CHECKF(c.reused() == (int64_t) p.size() + 18, "%s: follow-up reused %lld", name, (long long) c.reused());
            // a stop id inside a window and the thinking budget's close
            const reply d0 = s.ask(gen_line(40, p, bans + " spec=1 stop_ids=" + std::to_string(want.T[13])));
            const reply d1 =
                s.ask(gen_line(40, p, bans + " spec_min_p=0 spec=8 stop_ids=" + std::to_string(want.T[13])));
            CHECK(d0.T == d1.T && d0.finish() == d1.finish() && d1.finish() == "stop");
            const reply e0 = s.ask(gen_line(30, p, bans + " spec=1 think_end=500 think_budget=9 logprobs=2"));
            const reply e1 =
                s.ask(gen_line(30, p, bans + " spec_min_p=0 spec=8 think_end=500 think_budget=9 logprobs=2"));
            CHECK(e0.T == e1.T && e0.lp == e1.lp && e1.T.size() > 9 && e1.T[9] == 500);
            // a start mask with logprobs and drafting: the mask forces the three tokens, so drafting on and off write
            // the same text, and the LP line of every one of them (a draft kept, a residual, the plain draw) is read
            // from the masked row: the lines are equal, and each names only the one allowed token
            {
                const std::string chain = " starts=" + std::to_string(want.T[0]) + "," + std::to_string(want.T[1]) +
                                          "," + std::to_string(want.T[2]);
                const reply m0 =
                    s.ask(gen_line(3, p, bans + " spec=1 temperature=0.9 seed=7 logprobs=3" + chain));
                const reply m1 = s.ask(
                    gen_line(3, p, bans + " spec_min_p=0 spec=8 temperature=0.9 seed=7 logprobs=3" + chain));
                CHECKF(m0.ok && m1.ok && m0.T.size() == 3 && m1.T.size() == 3 && m0.T == m1.T &&
                           std::equal(m1.T.begin(), m1.T.end(), want.T.begin()),
                       "%s: masked tokens with drafts: %s vs %s", name, str(m1.T).c_str(), str(want.T).c_str());
                size_t at = 0;
                while (at < m0.lp.size() && at < m1.lp.size() && m0.lp[at] == m1.lp[at]) {
                    ++at;
                }
                CHECKF(m0.lp.size() == 3 && at == m0.lp.size() && at == m1.lp.size(),
                       "%s: masked LP lines differ with drafts at line %zu: %s vs %s", name, at,
                       at < m1.lp.size() ? m1.lp[at].c_str() : "(none)",
                       at < m0.lp.size() ? m0.lp[at].c_str() : "(none)");
            }
            // sampled drafting is rejection sampling over the head's distribution q and the target's p (the same
            // sampler settings on both): the drafts are drawn, so they are sometimes rejected, a seed repeats its
            // answer exactly, and the tokens are a draw of the plain request's distribution (sampler_test checks
            // that distribution over many seeds; here it is the real head's q end to end)
            const reply g0 = s.ask(gen_line(30, p, bans + " spec=1 temperature=0.9 seed=5"));
            const reply g1 = s.ask(gen_line(30, p, bans + " spec_min_p=0 spec=8 temperature=0.9 seed=5"));
            const reply g2 = s.ask(gen_line(30, p, bans + " spec_min_p=0 spec=8 temperature=0.9 seed=5"));
            CHECK(g0.ok && g1.ok && g2.ok && g0.T.size() == 30 && g1.T.size() == 30);
            CHECK(g1.T == g2.T);  // the same seed, the same answer (the drafts' stream comes from it)
            CHECK(g1.dp.size() == 1);
            if (g1.dp.size() == 1) {
                auto   f = dp_fields(g1.dp[0]);
                const long long kept = std::stoll(f["ds_kept"]), off = std::stoll(f["ds_offered"]);
                CHECKF(kept > 0 && off > 0 && kept <= off, "%s sampled spec=8: kept %lld offered %lld", name, kept,
                       off);
                std::printf("tiny %s sampled temperature=0.9 spec=8 %s\n", name, g1.dp[0].c_str());
            }
            // ... and with a q in use the plain request's tokens are not this run's: a regression that dropped the q
            // (or never filled it) writes the plain draw, which the chi-square below cannot tell apart
            {
                int ran = 0, differ = 0;
                for (int sd = 5; sd <= 9; ++sd) {
                    const reply a0 =
                        s.ask(gen_line(16, p, bans + " spec=1 temperature=0.9 seed=" + std::to_string(sd)));
                    const reply a1 = s.ask(
                        gen_line(16, p, bans + " spec_min_p=0 spec=8 temperature=0.9 seed=" + std::to_string(sd)));
                    if (a0.ok && a1.ok && a0.T.size() == 16 && a1.T.size() == 16) {
                        ++ran;
                        differ += a0.T != a1.T;
                    }
                }
                CHECKF(ran == 5 && differ > 0,
                       "%s: sampled spec=8 writes another 16 tokens than spec=1 on %d of %d seeds", name, differ, ran);
            }
            // the distribution: over many seeds the second written token's counts are the same with drafting on and
            // off (chi-square of homogeneity; the plain run is the reference). That is the first token a draft round
            // verifies (the first is the prompt's own row), and each arm runs in a session of its own so that no
            // answer comes from the other's conversation cache.
            {
                constexpr int          N = 200;
                std::map<int32_t, int> a, b;
                bool                   ok_all = true;

                {
                    session s0(*be, so);
                    for (int k = 0; k < N && ok_all; ++k) {
                        const reply r = s0.ask(gen_line(3, p,
                                                        bans + " spec=1 temperature=2 top_k=8 seed=" +
                                                            std::to_string(1000 + k)));
                        ok_all        = r.ok && r.T.size() >= 2;
                        if (ok_all) {
                            ++a[r.T[1]];
                        }
                    }
                }
                {
                    session s1(*be, so);
                    for (int k = 0; k < N && ok_all; ++k) {
                        const reply r = s1.ask(gen_line(3, p,
                                                        bans + " spec_min_p=0 spec=8 temperature=2 top_k=8 seed=" +
                                                            std::to_string(1000 + k)));
                        ok_all        = r.ok && r.T.size() >= 2;
                        if (ok_all) {
                            ++b[r.T[1]];
                        }
                    }
                }
                double       df = 0.0;
                const double c2 = q4::chi2_homogeneity(a, b, df);
                CHECKF(ok_all && q4::chi2_z(c2, df) < 4.5 && a.size() > 1,
                       "%s: the second token's distribution, drafts on vs off: chi2 %.1f, %.0f df, z %.2f", name, c2,
                       df, q4::chi2_z(c2, df));
                std::printf("tiny %s sampled distribution: %d seeds, chi2 %.1f (%.0f df), z %.2f; %zu + %zu tokens\n",
                            name, N, c2, df, q4::chi2_z(c2, df), a.size(), b.size());
            }
        }
        // drafts that are kept: the head proposes the plain run's text, spoiled every few drafts
        ids_t text = p;
        text.insert(text.end(), want.T.begin(), want.T.end());
        for (int wrong : {0, 3}) {
            oracle_backend ob(*be, text);
            ob.wrong_every = wrong;
            session     s(ob, so);
            const reply w = s.ask(gen_line(40, p, bans + " spec=1 logprobs=2"));
            CHECK(w.T == want.T);
            for (const char * keys : {"spec=4 suffix_draft=0", "spec_min_p=0 spec=8 suffix_draft=0"}) {
                const reply r = s.ask(gen_line(40, p, bans + " logprobs=2 " + keys));
                CHECKF(r.ok && r.err.empty() && r.T == w.T && r.lp == w.lp, "%s oracle %d %s: %s vs %s", name, wrong,
                       keys, str(r.T).c_str(), str(w.T).c_str());
                if (wrong == 0) {
                    CHECKF(r.kept() > 0 && r.kept() == r.offered(), "%s oracle %s: kept %lld offered %lld", name,
                           keys, (long long) r.kept(), (long long) r.offered());
                } else {
                    CHECKF(r.kept() > 0 && r.kept() < r.offered(), "%s oracle %s: kept %lld offered %lld", name,
                           keys, (long long) r.kept(), (long long) r.offered());
                }
                std::printf("tiny %s oracle wrong_every=%d %-36s kept=%lld offered=%lld\n", name, wrong, keys,
                            (long long) r.kept(), (long long) r.offered());
            }
        }
    }
}

// --- 6. the start's choice and the cal-file ------------------------------------------------------------------------

void test_choice() {
    const std::string dir = (std::filesystem::temp_directory_path() / "q4_test_draft_cal").string();
    std::filesystem::create_directories(dir);
    const std::string cal = dir + "/cal.txt";
    std::filesystem::remove(cal);
    {
        std::ofstream f(cal);
        f << "# kept as it is\nother kind of line\ndrafting model=a:1 backend=cpu engine=v1 host="
          << q4::cal_host_key() << " choice=lookup spec_min_p=0.300 tok_s=5.00 off_tok_s=4.00\n";
    }
    q4::drafting_choice c;
    CHECK(q4::cal_read(cal, "a:1", "cpu", "v1", c, nullptr) && !c.mtp && c.lookup && c.min_p > 0.29f &&
          c.min_p < 0.31f);
    CHECK(!q4::cal_read(cal, "a:1", "cpu", "v2", c, nullptr));
    q4::drafting_choice w;
    w.mtp    = true;
    w.window = 8;
    CHECK(q4::cal_write(cal, "a:1", "cpu", "v1", w, 9.0, 4.0, nullptr));
    CHECK(q4::cal_write(cal, "b:2", "cpu", "v1", q4::drafting_choice(), 3.0, 3.0, nullptr));
    CHECK(q4::cal_read(cal, "a:1", "cpu", "v1", c, nullptr) && c.mtp && !c.lookup && c.window == 8);
    CHECK(q4::cal_read(cal, "b:2", "cpu", "v1", c, nullptr) && !c.mtp && !c.lookup && c.window == 4);
    {
        std::ifstream f(cal);
        std::string   all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(all.find("# kept as it is\nother kind of line\n") == 0);
        size_t n = 0;
        for (size_t p = all.find("model=a:1"); p != std::string::npos; p = all.find("model=a:1", p + 1)) {
            ++n;
        }
        CHECK(n == 1);
    }
    std::ostringstream   log;
    q4::drafting_request rq;
    rq.backend_name = "cpu";
    rq.engine       = "v1";
    rq.model_key    = "a:1";
    rq.has_mtp      = true;
    for (const char * m : {"off", "on", "mtp", "lookup", "mtp+lookup"}) {
        rq.mode = m;
        const q4::drafting_choice d = q4::choose_drafting(rq, {}, log);
        CHECKF(std::string(d.name()) == (std::string(m) == "on" ? "mtp+lookup" : m), "%s -> %s", m, d.name());
    }
    rq.has_mtp = false;
    rq.mode    = "mtp";
    CHECK(std::string(q4::choose_drafting(rq, {}, log).name()) == "off");
    rq.mode = "on";
    CHECK(std::string(q4::choose_drafting(rq, {}, log).name()) == "lookup");
    rq.has_mtp = true;
    rq.mode    = "auto";
    CHECK(std::string(q4::choose_drafting(rq, {}, log).name()) == "off");  // no record, no requests: cpu's default
    // a GPU backend with nothing measured and nothing to measure with: its own default, the MTP block on (plan 6, D8:
    // the block inside every main file).  The line names that backend, not the CPU's rule - one CUDA run logged "the
    // cpu backend's default" and stayed off
    rq.backend_name = "cuda";
    {
        std::ostringstream gpu_log;
        const q4::drafting_choice g = q4::choose_drafting(rq, {}, gpu_log);
        CHECKF(std::string(g.name()) == "mtp", "%s", g.why.c_str());
        CHECKF(g.why.find("the cuda backend's default: the MTP block on") != std::string::npos, "%s", g.why.c_str());
        CHECK(gpu_log.str().empty());
        rq.has_mtp = false;
        const q4::drafting_choice n = q4::choose_drafting(rq, {}, gpu_log);
        CHECKF(std::string(n.name()) == "off", "%s", n.why.c_str());
        CHECKF(n.why.find("no usable MTP block") != std::string::npos, "%s", n.why.c_str());
        rq.has_mtp = true;
    }
    rq.backend_name = "cpu";
    rq.cal_file     = cal;
    CHECK(std::string(q4::choose_drafting(rq, {}, log).name()) == "mtp");  // the record
    // a measurement on a fake whose rows depend on the last input (lookup pays there), written to the cal-file
    rq.model_key = "c:3";
    rq.requests  = {{14, 24, 34, 44, 54, 64}, {15, 25, 35}};
    rq.max_new   = 40;
    const q4::backend_factory make = [](bool) {
        std::unique_ptr<draft_fake> f(new draft_fake());
        f->ngram = true;
        return std::unique_ptr<q4::backend>(std::move(f));
    };
    const q4::drafting_choice d = q4::choose_drafting(rq, make, log);
    CHECKF(log.str().find("measured this PC once in") != std::string::npos, "%s", log.str().c_str());
    q4::drafting_choice back;
    CHECK(q4::cal_read(cal, "c:3", "cpu", "v1", back, nullptr) && back.mtp == d.mtp && back.lookup == d.lookup);
    std::printf("choice: %s\n", d.why.c_str());
    // measure_drafting: the same greedy tokens for every choice
    draft_fake be;
    be.ngram = true;
    std::vector<std::vector<int32_t>> t0, t1;
    q4::draft_params                  off, on;
    off.window = 1;
    on.mtp = on.lookup = true;
    q4::draft_stats st;
    q4::measure_drafting(be, rq.requests, off, 30, 60.0, &t0, nullptr);
    q4::measure_drafting(be, rq.requests, on, 30, 60.0, &t1, &st);
    CHECK(t0 == t1 && t0.size() == 2 && t0[0].size() == 30 && st.kept_all() > 0);
    // a backend made with the MTP block computes other rows than the one without it (fewer experts in VRAM can mean
    // other rounding), while drafting on it keeps its own greedy tokens: the measurement holds each choice against
    // plain decoding on its own backend, so the answers' difference between the backends does not turn drafting off
    rq.model_key = "d:4";
    std::ostringstream          log4;
    const q4::backend_factory   make4 = [](bool mtp) {
        std::unique_ptr<draft_fake> f(new draft_fake());
        f->salt = mtp ? 0x9e3779b97f4a7c15ull : 0;
        return std::unique_ptr<q4::backend>(std::move(f));
    };
    const q4::drafting_choice d4 = q4::choose_drafting(rq, make4, log4);
    CHECKF(log4.str().find("changed a greedy answer") == std::string::npos &&
               log4.str().find("measured this PC once in") != std::string::npos,
           "%s", log4.str().c_str());
    std::printf("choice with backend-dependent rows: %s\n", d4.why.c_str());
    // a backend whose drafted rows differ from its plain ones (the rows depend on the batch) is still caught, now
    // against plain decoding on that same backend
    rq.model_key = "e:5";
    std::ostringstream        log5;
    const q4::backend_factory make5 = [](bool mtp) {
        std::unique_ptr<draft_fake> f(new draft_fake());
        f->batch_salt = mtp ? 0x9e3779b97f4a7c15ull : 0;
        return std::unique_ptr<q4::backend>(std::move(f));
    };
    const q4::drafting_choice d5 = q4::choose_drafting(rq, make5, log5);
    CHECKF(log5.str().find("changed a greedy answer") != std::string::npos && !d5.mtp && !d5.lookup, "%s",
           log5.str().c_str());
    std::filesystem::remove_all(dir);
}

// (4) the t_layer_inp tap. In q4_ref: the residual the tap sees is the one the dumps name (hc_init for layer 0,
// l_last of the layer before), and a tap leaves the logits bit-equal. In the CPU backend: tap_read gives the stream
// means of the last append, in the order of the layers given, the same in one call or in chunks, and the logits
// stay bit-equal with the tap on.
void test_tap() {
    for (const char * name : {"q4tiny-full", "q4tiny-sparse", "q4tiny-wide", "q4tiny-split"}) {
        const std::string path = std::string("bench/qwen4moe/") + name + ".gguf";
        std::error_code   ec;
        if (!std::filesystem::exists(path, ec)) {
            std::printf("tap: %s absent: skipped\n", path.c_str());
            continue;
        }
        std::unique_ptr<q4::model> m = q4::model::load(path);
        const int64_t              E = m->hp().n_embd, hc = m->hp().hc_mult, L = m->hp().n_layer;
        ids_t                      p;
        for (int i = 0; i < 23; ++i) {
            p.push_back((int32_t) (32 + (17 * i) % 500));
        }
        {  // reference level: the tap's residual is the dumped one
            q4::ref_options ro;
            ro.n_threads = 3;
            q4::ref_engine                  re(*m, ro);
            std::map<int, std::vector<float>> dumped, tapped;
            re.set_dump([&](const q4::ref_tensor & t) {
                const std::string n = t.name;
                int               il = -2;
                if (n == "hc_init") {
                    il = 0;
                } else if (n.rfind("l_last-", 0) == 0) {
                    il = std::stoi(n.substr(7)) + 1;
                }
                if (il >= 0 && il < L) {
                    const int64_t k = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
                    dumped[il].assign(t.data, t.data + k);
                }
            });
            re.set_layer_tap([&](int32_t seq, int32_t il, const float * res, int64_t T) {
                CHECK(seq == 0 && T == (int64_t) p.size());
                tapped[il].assign(res, res + T * hc * E);
            });
            const int32_t s = re.seq_new();
            CHECK(s == 0);
            q4::ref_span sp;
            sp.seq    = s;
            sp.n      = (int64_t) p.size();
            sp.tokens = p.data();
            re.forward({sp});
            CHECK((int64_t) tapped.size() == L && dumped.size() == tapped.size());
            for (const auto & kv : tapped) {
                const std::vector<float> & d = dumped[kv.first];
                CHECK(d.size() == kv.second.size() &&
                      std::memcmp(d.data(), kv.second.data(), d.size() * sizeof(float)) == 0);
            }
        }
        // backend level
        q4::cpu_backend_options co;
        co.n_threads = 3;
        co.n_ctx     = 256;
        std::unique_ptr<q4::backend> be = q4::make_cpu_backend(*m, co);
        auto app = [&](int32_t s, const ids_t & x, int64_t chunk) {
            std::vector<float> r;
            q4::append_options o;
            o.logits     = q4::logits_mode::all;
            o.logits_out = &r;
            o.chunk      = chunk;
            q4::seq_input in;
            in.n      = (int64_t) x.size();
            in.tokens = x.data();
            be->append(s, in, o);
            return r;
        };
        const int32_t      a     = be->seq_new();
        const std::vector<float> plain = app(a, p, 0);
        std::vector<float> out;
        CHECK(!be->tap_read(a, out) && out.empty());
        const std::vector<int32_t> layers = {(int32_t) (L - 1), 0};
        CHECK(be->tap_layers(layers));
        const int32_t      b    = be->seq_new();
        const std::vector<float> withtap = app(b, p, 0);
        CHECK(withtap.size() == plain.size() &&
              std::memcmp(withtap.data(), plain.data(), plain.size() * sizeof(float)) == 0);
        std::vector<float> one;
        CHECK(be->tap_read(b, one) && (int64_t) one.size() == 2 * (int64_t) p.size() * E);
        // layer 0: the mean of hc copies of the embedding row; recompute from the layer-0 rows of q4_ref
        {
            q4::ref_options ro;
            ro.n_threads = 3;
            ro.cpu_lane  = true;  // as the backend
            q4::ref_engine re(*m, ro);
            std::vector<float> want;
            re.set_layer_tap([&](int32_t, int32_t il, const float * res, int64_t T) {
                if (il != (int32_t) (L - 1) && il != 0) {
                    return;
                }
                std::vector<float> rows((size_t) (T * E));
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t i = 0; i < E; ++i) {
                        float acc = res[t * hc * E + i];
                        for (int64_t st = 1; st < hc; ++st) {
                            acc = acc + res[t * hc * E + st * E + i];
                        }
                        rows[(size_t) (t * E + i)] = acc * (1.0f / (float) hc);
                    }
                }
                if (il == 0 && L > 1) {
                    want.insert(want.end(), rows.begin(), rows.end());  // layer 0 after layer L-1 below
                } else {
                    want.insert(want.begin(), rows.begin(), rows.end());
                }
            });
            const int32_t s = re.seq_new();
            q4::ref_span  sp;
            sp.seq    = s;
            sp.n      = (int64_t) p.size();
            sp.tokens = p.data();
            sp.logits = q4::ref_logits::none;
            re.forward({sp});
            CHECK(want.size() == one.size() && std::memcmp(want.data(), one.data(), one.size() * sizeof(float)) == 0);
        }
        // in chunks of 5: the same rows; then a one-token append keeps only its own rows
        const int32_t c = be->seq_new();
        app(c, p, 5);
        std::vector<float> chunked;
        CHECK(be->tap_read(c, chunked) && chunked == one);
        const ids_t        nxt = {77};
        app(c, nxt, 0);
        std::vector<float> last;
        CHECK(be->tap_read(c, last) && (int64_t) last.size() == 2 * E);
        be->seq_clear(c);
        CHECK(be->tap_read(c, last) && last.empty());
        bool threw = false;
        try {
            be->tap_layers({(int32_t) L});
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw);
        CHECK(be->tap_layers({}));
        CHECK(!be->tap_read(b, out) && out.empty());
        std::printf("tap: %s: %lld layers, %zu rows of %lld kept\n", name, (long long) L, one.size() / (size_t) E,
                    (long long) E);
    }
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    test_batched_rows();
    test_fake_mtp();
    test_fake_points();
    test_fake_nan();
    test_fake_lookup();
    test_fake_sampled();
    test_tiny_mtp();
    test_choice();
    test_tap();
    std::printf("test_draft: %d checks, %d failed, %.2f s\n", g_checks, g_fail,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_fail == 0 ? 0 : 1;
}
