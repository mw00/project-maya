// Project Maya - qwen4moe
//
// Tests for the engine process's protocol loop (src/qwen4moe/q4_serve), driven through in-memory streams (no
// subprocess) against the fake backend of q4_fake_backend.h, whose answers the test computes itself: every day-one
// item of docs/qwen4moe/PROTOCOL.md section 11 (start lines, greedy answers, PP / T / STAT / DONE, the end ids,
// max_new, sampling, keys, the conversation cache's reuse counts, STOP / PAUSE / WRAP / QUIT and the end of input at
// the next step, strays, the thinking budget, refusals of malformed lines in one flush, commands, non-finite logits,
// backend failures), plus LP lines and stop_ids. The control lines are synchronised, not timed: the fake backend
// holds the engine at a chosen step until the reader has applied the line.
// The last part runs the same protocol over the CPU reference backend (q4_backend_cpu) on bench/qwen4moe/
// q4tiny-full.gguf when it is there (tools/qwen4/make_tiny_gguf.py), checking its restore points and steps against
// the reference engine run directly.
// Usage: test_serve (from the repository root, as ctest runs it).

#include "q4_backend.h"
#include "q4_fake_backend.h"
#include "q4_model.h"
#include "q4_ref.h"
#include "q4_sampler.h"
#include "q4_serve.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <set>
#include <string>
#include <thread>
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
using q4test::fake_backend;
using q4test::pipe_out;

constexpr uint32_t V      = 96;  // the fake vocabulary
constexpr int32_t  END_A  = 1;   // the end set of the tests
constexpr int32_t  END_B  = 2;
constexpr int32_t  THINK  = 3;   // </think>
const char * const NO_END = "logit_bias=1:-100,2:-100";  // as the contract test bans the end ids

std::map<int32_t, float> no_end() {
    return {{END_A, -100.0f}, {END_B, -100.0f}};
}

std::string str(const ids_t & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        s += (i ? "," : "") + std::to_string(v[i]);
    }
    return s;
}

ids_t cat(ids_t a, const ids_t & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

ids_t head(const ids_t & v, size_t n) {
    return ids_t(v.begin(), v.begin() + (ptrdiff_t) std::min(n, v.size()));
}

// n ordinary ids (4 .. V-1) from a seed
ids_t prompt_of(uint64_t seed, size_t n) {
    ids_t p;
    for (size_t i = 0; i < n; ++i) {
        p.push_back((int32_t) (4 + q4test::splitmix(seed * 1000003ull + i) % (V - 4)));
    }
    return p;
}

std::vector<std::string> words(const std::string & line) {
    std::vector<std::string> w;
    size_t                   p = 0;
    while (p < line.size()) {
        while (p < line.size() && line[p] == ' ') {
            ++p;
        }
        size_t e = p;
        while (e < line.size() && line[e] != ' ') {
            ++e;
        }
        if (e > p) {
            w.push_back(line.substr(p, e - p));
        }
        p = e;
    }
    return w;
}

std::string gen_line(int64_t max_new, const ids_t & ids, const std::string & keys = "") {
    return "GEN " + std::to_string(max_new) + (keys.empty() ? "" : " " + keys) + " " + str(ids);
}

// a gate the fake backend's step hook waits at
struct gate {
    std::mutex              m;
    std::condition_variable cv;
    bool                    open    = true;
    bool                    forever = false;
    int                     held    = 0;

    void close() {
        std::lock_guard<std::mutex> lk(m);
        if (!forever) {
            open = false;
        }
    }
    void release() {
        std::lock_guard<std::mutex> lk(m);
        open = true;
        cv.notify_all();
    }
    void release_forever() {
        std::lock_guard<std::mutex> lk(m);
        forever = open = true;
        cv.notify_all();
    }
    void pass() {
        std::unique_lock<std::mutex> lk(m);
        ++held;
        cv.notify_all();
        cv.wait(lk, [&] { return open; });
        --held;
    }
    bool wait_held(double s = 10.0) {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::duration<double>(s), [&] { return held > 0; });
    }
};

// One request's reply lines.
struct reply {
    ids_t                    T;
    std::vector<std::string> pp, stat, lp, err, note, other, order;
    std::vector<std::string> done;  // the DONE's ten fields
    std::vector<pipe_out::line> lines;
    bool                     ok = false;

    int64_t     generated() const { return done.size() == 10 ? std::stoll(done[0]) : -1; }
    int64_t     prompt() const { return done.size() == 10 ? std::stoll(done[1]) : -1; }
    std::string finish() const { return done.size() == 10 ? done[4] : std::string("?"); }
    int64_t     reused() const { return done.size() == 10 ? std::stoll(done[7]) : -1; }
    int64_t     hits() const { return done.size() == 10 ? std::stoll(done[8]) : -1; }
    int64_t     lookups() const { return done.size() == 10 ? std::stoll(done[9]) : -1; }
};

// The engine: a serve_session over a fake backend, on its own thread, with in-memory stdin / stdout / log.
struct engine {
    gate                g;  // (outlives the worker: declared before it)
    fake_backend        be;
    q4test::pipe_in     pin;
    pipe_out            pout, plog;
    std::istream        in{&pin};
    std::ostream        out{&pout};
    std::ostream        log{&plog};
    q4::serve_options   opt;
    std::unique_ptr<q4::serve_session> s;
    std::thread         th;
    std::atomic<int>    rc{-1};
    std::atomic<bool>   finished{false};
    std::atomic<int>    step_ms{0};  // hold_after's hook sleeps this long at every step after the held one
    std::vector<std::string> start;  // stdout up to READY
    std::string         ready;

    explicit engine(const fake_backend::options & bo = fake_backend::options(),
                    const std::function<void(q4::serve_options &)> & tweak = {}) :
        be(bo) {
        opt.arch    = "qwen4exp";
        opt.end_ids = {END_B, END_A};
        if (tweak) {
            tweak(opt);
        }
        s.reset(new q4::serve_session(be, opt, in, out, log));
        th = std::thread([this] {
            rc       = s->run();
            finished = true;
        });
        pipe_out::line l;
        while (pout.next(l, 10.0)) {
            start.push_back(l.text);
            if (l.text.rfind("READY", 0) == 0) {
                ready = l.text;
                break;
            }
        }
        pin.wait_drained();  // the reader is up
    }

    ~engine() {
        g.release_forever();
        pin.close();
        if (th.joinable()) {
            th.join();
        }
    }

    void send(const std::string & text) { pin.write(text + "\n"); }

    reply collect(double timeout = 10.0) {
        reply          r;
        pipe_out::line l;
        while (pout.next(l, timeout)) {
            r.lines.push_back(l);
            const std::vector<std::string> w = words(l.text);
            const std::string              h = w.empty() ? std::string() : w[0];
            r.order.push_back(h);
            if (h == "T" && w.size() == 2) {
                r.T.push_back((int32_t) std::stol(w[1]));
            } else if (h == "PP") {
                r.pp.push_back(l.text);
            } else if (h == "STAT") {
                r.stat.push_back(l.text);
            } else if (h == "LP") {
                r.lp.push_back(l.text);
            } else if (h == "ERR") {
                r.err.push_back(l.text);
            } else if (h == "NOTE") {
                r.note.push_back(l.text);
            } else if (h == "DONE") {
                r.done = std::vector<std::string>(w.begin() + 1, w.end());
                r.ok   = true;
                return r;
            } else {
                r.other.push_back(l.text);
            }
        }
        return r;
    }

    reply ask(const std::string & line, double timeout = 10.0) {
        send(line);
        return collect(timeout);
    }

    // lines that came without being asked for, within s seconds
    std::vector<std::string> quiet(double s = 0.3) {
        std::vector<std::string> got;
        pipe_out::line           l;
        while (pout.next(l, s)) {
            got.push_back(l.text);
        }
        return got;
    }

    size_t serve_lines() {
        size_t n = 0;
        for (const auto & l : plog.all()) {
            n += l.text.rfind("qwen4moe serve: prompt ", 0) == 0;
        }
        return n;
    }

    bool wait_end(double s = 10.0) {
        const auto t_end = q4test::test_clock::now() + std::chrono::duration_cast<q4test::test_clock::duration>(
                                                            std::chrono::duration<double>(s));
        while (!finished && q4test::test_clock::now() < t_end) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return finished;
    }
};

// PROTOCOL.md 4.1-4.8 for an answered request (the contract test's check, plus the order of STAT and LP lines)
void check_answer(const reply & r, size_t n_ids, int64_t max_new, const std::set<int32_t> & ends = {END_A, END_B},
                  const char * what = "") {
    CHECKF(r.ok, "%s: no DONE", what);
    if (!r.ok) {
        return;
    }
    CHECKF(r.done.size() == 10, "%s: DONE has %zu fields", what, r.done.size());
    if (r.done.size() != 10) {
        return;
    }
    CHECKF(r.generated() == (int64_t) r.T.size(), "%s: generated %lld, %zu T lines", what, (long long) r.generated(),
           r.T.size());
    CHECKF(r.prompt() == (int64_t) n_ids, "%s: prompt_tokens %lld of %zu", what, (long long) r.prompt(), n_ids);
    CHECK(std::stod(r.done[2]) >= 0.0 && std::stod(r.done[3]) >= 0.0);
    CHECK(r.done[5] == "0" && r.done[6] == "0");
    CHECKF(r.reused() >= 0 && r.reused() < (int64_t) n_ids, "%s: reused %lld", what, (long long) r.reused());
    CHECK(r.hits() <= r.lookups());
    CHECKF(r.err.empty() && r.other.empty(), "%s: ERR or odd lines", what);
    const std::string f = r.finish();
    CHECKF(f == "stop" || f == "length" || f == "cancel", "%s: finish %s", what, f.c_str());
    if (f == "length") {
        CHECKF(r.generated() == max_new, "%s: length after %lld of %lld", what, (long long) r.generated(),
               (long long) max_new);
    }
    std::vector<size_t> end_at;
    for (size_t i = 0; i < r.T.size(); ++i) {
        CHECK(r.T[i] >= 0 && (uint32_t) r.T[i] < V);
        if (ends.count(r.T[i])) {
            end_at.push_back(i);
        }
    }
    if (f == "stop") {
        CHECKF(end_at.size() == 1 && end_at[0] + 1 == r.T.size(), "%s: stop without the end id last", what);
    } else {
        CHECKF(end_at.empty(), "%s: an end id was written and the request went on", what);
    }
    // PP: five values, all before the first T, the last one at read == total with DONE's reused
    const auto first_t = std::find(r.order.begin(), r.order.end(), "T");
    size_t     last_pp = 0;
    for (size_t i = 0; i < r.order.size(); ++i) {
        if (r.order[i] == "PP") {
            last_pp = i;
        }
    }
    if (!r.T.empty()) {
        CHECKF(!r.pp.empty(), "%s: no PP line", what);
        CHECKF(last_pp < (size_t) (first_t - r.order.begin()), "%s: a PP line after the first T", what);
    }
    int64_t prev_read = -1;
    for (const std::string & l : r.pp) {
        const auto w = words(l);
        CHECKF(w.size() == 6, "%s: %s", what, l.c_str());
        if (w.size() == 6) {
            CHECK(std::stoll(w[2]) == (int64_t) n_ids);
            CHECK(std::stoll(w[1]) > prev_read);
            prev_read = std::stoll(w[1]);
            CHECK(std::stod(w[3]) >= 0.0 && std::stod(w[4]) >= 0.0);
            CHECK(std::stoll(w[5]) == r.reused());
        }
    }
    if (!r.T.empty() && !r.pp.empty()) {
        const auto w = words(r.pp.back());
        CHECKF(w.size() == 6 && std::stoll(w[1]) == (int64_t) n_ids, "%s: the last PP is not at read == total", what);
    }
    // STAT right after every 8th T (after its LP), nowhere else; LP right after its T
    size_t n_t = 0;
    for (size_t i = 0; i < r.order.size(); ++i) {
        if (r.order[i] == "T") {
            ++n_t;
            size_t j = i + 1;
            if (!r.lp.empty()) {
                CHECKF(j < r.order.size() && r.order[j] == "LP", "%s: T %zu without its LP", what, n_t);
                ++j;
            }
            if (n_t % 8 == 0) {
                CHECKF(j < r.order.size() && r.order[j] == "STAT", "%s: no STAT after T %zu", what, n_t);
            }
        } else if (r.order[i] == "STAT") {
            CHECKF(n_t > 0 && n_t % 8 == 0 && (r.order[i - 1] == "T" || r.order[i - 1] == "LP"),
                   "%s: a STAT line not right after the 8th T", what);
        }
    }
    CHECKF(r.stat.size() == r.T.size() / 8, "%s: %zu STAT lines for %zu tokens", what, r.stat.size(), r.T.size());
    for (const std::string & l : r.stat) {
        const auto w = words(l);
        CHECKF(w.size() == 3 && w[1].rfind("tok_s=", 0) == 0 && w[2].rfind("ms_tok=", 0) == 0, "%s", l.c_str());
    }
}

// PROTOCOL.md 4.9: ERR then DONE 0 <n> 0.0 0.0 cancel 0 0 0 0 0, in one flush, nothing else
void check_refused(const reply & r, int64_t n_ids, const char * what) {
    CHECKF(r.ok, "%s: no DONE", what);
    CHECKF(r.err.size() == 1 && r.T.empty() && r.pp.empty() && r.stat.empty() && r.other.empty(),
           "%s: ERR %zu, T %zu, PP %zu", what, r.err.size(), r.T.size(), r.pp.size());
    CHECKF(r.order.size() == 2 && r.order[0] == "ERR" && r.order[1] == "DONE", "%s: lines %zu", what, r.order.size());
    if (r.lines.size() == 2) {
        CHECKF(r.lines[0].flush == r.lines[1].flush, "%s: ERR and DONE in two flushes", what);
    }
    const std::string want = "0 " + std::to_string(n_ids) + " 0.0 0.0 cancel 0 0 0 0 0";
    std::string       got;
    for (size_t i = 0; i < r.done.size(); ++i) {
        got += (i ? " " : "") + r.done[i];
    }
    CHECKF(got == want, "%s: DONE %s, want %s (ERR: %s)", what, got.c_str(), want.c_str(),
           r.err.empty() ? "-" : r.err[0].c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// the start (D1-D3)

void test_start() {
    engine e;
    CHECKF(e.ready == "READY 4096 stop pause", "%s", e.ready.c_str());
    std::map<std::string, std::string> info;
    for (const std::string & l : e.start) {
        if (l == e.ready) {
            continue;
        }
        CHECKF(l.rfind("INFO ", 0) == 0, "a start line that is not INFO: %s", l.c_str());
        const auto w = words(l);
        for (size_t i = 1; i < w.size(); ++i) {
            const size_t eq = w[i].find('=');
            CHECKF(eq != std::string::npos && eq > 0, "not key=value: %s", w[i].c_str());
            if (eq != std::string::npos) {
                info[w[i].substr(0, eq)] = w[i].substr(eq + 1);
            }
        }
    }
    for (const char * k : {"engine", "engine_kind", "arch", "context", "kv", "experts", "expert_slots", "ram_slots",
                           "vision", "spec", "mtp", "cpu_threads", "logit_bias", "logprobs", "eos"}) {
        CHECKF(info.count(k), "INFO lacks %s", k);
    }
    for (const char * k : {"model", "model_label", "max_context", "images", "maya_version", "trained_context", "dspark",
                           "speculation", "version"}) {
        CHECKF(!info.count(k), "INFO sends the server's own %s", k);
    }
    CHECK(info["engine_kind"] == "qwen4moe");
    CHECK(info["engine"] == q4::engine_version());
    CHECK(info["engine"].find_first_not_of("0123456789-") != std::string::npos);
    CHECK(info["arch"] == "qwen4exp");
    CHECK(info["context"] == "4096");
    CHECK(info["kv"] == "f16");
    CHECK(info["experts"] == "320" && info["expert_slots"] == "0" && info["ram_slots"] == "320");
    CHECK(info["vision"] == "none" && info["spec"] == "off" && info["mtp"] == "0");
    CHECK(info["cpu_threads"] == "3" && info["logit_bias"] == "1" && info["logprobs"] == "20");
    CHECKF(info["eos"] == "1,2", "eos=%s", info["eos"].c_str());
    bool up = false;
    for (const auto & l : e.plog.all()) {
        up = up || l.text == "maya-qwen4moe: session is up (serve, context 4096)";
    }
    CHECK(up);

    // the options the start lines follow
    fake_backend::options bo;
    bo.n_ctx = 8192;
    engine e2(bo, [](q4::serve_options & o) {
        o.n_ctx        = 2048;
        o.kv           = "q8";
        o.logprobs_max = 0;
        o.end_ids      = {7, 5, 7};
        o.info_extra   = {"zz_extra=1", "not a key"};
    });
    CHECKF(e2.ready == "READY 2048 stop pause", "%s", e2.ready.c_str());
    std::string all;
    for (const std::string & l : e2.start) {
        all += l + "\n";
    }
    CHECK(all.find(" kv=q8") != std::string::npos);
    CHECK(all.find("logprobs=") == std::string::npos);
    CHECK(all.find(" eos=5,7") != std::string::npos);
    CHECK(all.find(" zz_extra=1") != std::string::npos && all.find("not a key") == std::string::npos);
    // the logprobs key is refused without INFO logprobs
    const ids_t p = prompt_of(1, 6);
    check_refused(e2.ask(gen_line(2, p, "logprobs=1")), 6, "logprobs without INFO logprobs");

    // options a backend cannot serve
    bool threw = false;
    try {
        fake_backend    b;
        q4test::pipe_in pi;
        pipe_out        po;
        std::istream    i(&pi);
        std::ostream    o(&po);
        q4::serve_options so;
        so.end_ids = {(int32_t) V};
        q4::serve_session bad(b, so, i, o, o);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        fake_backend    b;
        q4test::pipe_in pi;
        pipe_out        po;
        std::istream    i(&pi);
        std::ostream    o(&po);
        q4::serve_options so;
        so.n_ctx = 1 << 20;
        q4::serve_session bad(b, so, i, o, o);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw);
}

// ---------------------------------------------------------------------------------------------------------------
// answers (D4-D7)

void test_greedy() {
    engine      e;
    const ids_t p   = prompt_of(2, 12);
    const ids_t ref = q4test::fake_greedy(p, V, 20, no_end());

    // greedy by default (no sampler key), 20 tokens: STAT after the 8th and the 16th
    reply r = e.ask(gen_line(20, p, NO_END));
    check_answer(r, p.size(), 20, {END_A, END_B}, "greedy 20");
    CHECK(r.T == ref);
    CHECK(r.finish() == "length");
    CHECK(r.reused() == 0);
    CHECK(r.stat.size() == 2);
    CHECKF(r.pp.size() == 2, "PP lines %zu", r.pp.size());  // to len - 1 (the restore point), then the last token
    CHECK(e.serve_lines() == 1);                              // the log line came before the DONE
    // the DONE's expert counters: the backend's, for this request's inputs (12 prompt + 19 decode steps)
    CHECKF(r.hits() == 31 && r.lookups() == 62, "hits %lld lookups %lld", (long long) r.hits(),
           (long long) r.lookups());

    // max_new 1: one T, the same first token
    reply one = e.ask(gen_line(1, p, NO_END));
    check_answer(one, p.size(), 1, {END_A, END_B}, "max_new 1");
    CHECK(one.T == head(ref, 1) && one.finish() == "length");

    // exactly 8 tokens: the STAT comes after the 8th T, before the DONE
    reply eight = e.ask(gen_line(8, p, NO_END));
    check_answer(eight, p.size(), 8, {END_A, END_B}, "max_new 8");
    CHECK(eight.T == head(ref, 8));
    CHECK(eight.order.size() >= 3 && eight.order[eight.order.size() - 2] == "STAT");

    // temperature=0 with sampler keys is greedy; unknown keys are ignored
    reply t0 = e.ask(gen_line(16, p, std::string(NO_END) + " temperature=0 top_k=40 top_p=0.9 min_p=0.1 seed=3"));
    check_answer(t0, p.size(), 16, {END_A, END_B}, "temperature=0");
    CHECK(t0.T == head(ref, 16));
    reply unk = e.ask(gen_line(16, p, std::string(NO_END) + " zz_later=1 zz_list=1,2;3:4 spec=1 pcie_frac=0.5 "
                                                            "read_chunks=2 marks=8,16 tail=24 shared=4 cvec=1 rid=7 "
                                                            "think_soft=5 think_stop=1,2"));
    check_answer(unk, p.size(), 16, {END_A, END_B}, "unknown keys");
    CHECK(unk.T == head(ref, 16));
    CHECK(e.serve_lines() == 5);

    // lines that end in \r\n (a server on Windows)
    reply crlf = e.ask(gen_line(4, p, NO_END) + "\r");
    check_answer(crlf, p.size(), 4, {END_A, END_B}, "CRLF");
    CHECK(crlf.T == head(ref, 4));
}

void test_end_ids() {
    engine e;
    // the first prompt whose greedy answer (end ids allowed) reaches an end id within 24 tokens
    ids_t   p;
    ids_t   ref;
    size_t  at   = 0;
    for (uint64_t seed = 100; seed < 5000 && p.empty(); ++seed) {
        const ids_t c = prompt_of(seed, 10);
        const ids_t g = q4test::fake_greedy(c, V, 24);
        for (size_t i = 2; i < g.size(); ++i) {
            if (g[i] == END_A || g[i] == END_B) {
                bool earlier = false;
                for (size_t j = 0; j < i; ++j) {
                    earlier = earlier || g[j] == END_A || g[j] == END_B;
                }
                if (!earlier) {
                    p   = c;
                    ref = g;
                    at  = i;
                }
                break;
            }
        }
    }
    CHECK(!p.empty());
    if (p.empty()) {
        return;
    }
    reply r = e.ask(gen_line(24, p));
    check_answer(r, p.size(), 24, {END_A, END_B}, "an end id");
    CHECK(r.finish() == "stop");
    CHECK(r.T == head(ref, at + 1));

    // max_new reached at the end id: still stop (the end id is the last T)
    reply r2 = e.ask(gen_line((int64_t) at + 1, p));
    CHECK(r2.finish() == "stop" && r2.T == head(ref, at + 1));

    // the end id forced by a bias: one T, stop
    reply f = e.ask(gen_line(8, p, "logit_bias=2:100"));
    check_answer(f, p.size(), 8, {END_A, END_B}, "a forced end id");
    CHECK(f.T == ids_t{END_B} && f.finish() == "stop");

    // stop_ids adds end ids for one request only
    const ids_t q  = prompt_of(7, 9);
    const ids_t g  = q4test::fake_greedy(q, V, 12, no_end());
    reply       s1 = e.ask(gen_line(12, q, std::string(NO_END) + " stop_ids=" + std::to_string(g[3])));
    check_answer(s1, q.size(), 12, {END_A, END_B, g[3]}, "stop_ids");
    const size_t first = (size_t) (std::find(g.begin(), g.end(), g[3]) - g.begin());
    CHECK(s1.finish() == "stop" && s1.T == head(g, first + 1));
    reply s2 = e.ask(gen_line(12, q, NO_END));
    CHECK(s2.finish() == "length" && s2.T == g);
    check_refused(e.ask(gen_line(4, q, "stop_ids=1,x")), (int64_t) q.size(), "stop_ids not ids");
}

void test_sampling() {
    engine      e;
    const ids_t p    = prompt_of(3, 11);
    const ids_t ref  = q4test::fake_greedy(p, V, 16, no_end());
    const std::string keys = std::string(NO_END) + " temperature=0.8 top_k=40 top_p=0.95 min_p=0.05 seed=7";

    reply a = e.ask(gen_line(16, p, keys));
    check_answer(a, p.size(), 16, {END_A, END_B}, "seeded");
    reply o = e.ask(gen_line(4, prompt_of(4, 9), NO_END));
    check_answer(o, 9, 4, {END_A, END_B}, "between");
    reply b = e.ask(gen_line(16, p, keys));
    check_answer(b, p.size(), 16, {END_A, END_B}, "seeded again");
    CHECK(a.T == b.T);

    // the tokens the sampler draws over these logits, fed as the engine must feed it (prompt, then each token)
    q4::sampler         smp((int32_t) V);
    q4::sampling_params sp;
    sp.temperature = 0.8f;
    sp.top_k       = 40;
    sp.top_p       = 0.95f;
    sp.min_p       = 0.05f;
    sp.logit_bias  = {{END_A, -100.0f}, {END_B, -100.0f}};
    smp.reset(sp, 7);
    smp.accept(p.data(), p.size());
    ids_t              seq = p, want;
    std::vector<float> l(V);
    for (int i = 0; i < 16; ++i) {
        q4test::fake_logits(q4test::fake_state(seq.data(), seq.size()), V, l.data());
        const int32_t t = smp.sample(l.data());
        smp.accept(t);
        want.push_back(t);
        seq.push_back(t);
    }
    CHECKF(a.T == want, "seeded: %s, the sampler: %s", str(a.T).c_str(), str(want).c_str());
    CHECK(a.T != ref);  // (sampled, not greedy)

    // the penalties: neutral ones change nothing; a large presence penalty over the window repeats nothing
    reply n = e.ask(gen_line(16, p, std::string(NO_END) + " penalty_repeat=1 penalty_freq=0 penalty_present=0 "
                                                          "penalty_last_n=64"));
    CHECK(n.T == head(ref, 16));
    reply pr = e.ask(gen_line(16, p, std::string(NO_END) + " penalty_present=100 penalty_last_n=4096"));
    check_answer(pr, p.size(), 16, {END_A, END_B}, "presence");
    std::set<int32_t> seen(p.begin(), p.end());
    bool              again = false;
    for (int32_t t : pr.T) {
        again = again || !seen.insert(t).second;
    }
    CHECK(!again);
    reply rp = e.ask(gen_line(16, p, std::string(NO_END) + " penalty_repeat=1.3 penalty_freq=0.5 penalty_last_n=-1"));
    check_answer(rp, p.size(), 16, {END_A, END_B}, "repeat penalty");

    // logit_bias: +100 forces a token every time, -100 bans the greedy first one
    reply x = e.ask(gen_line(8, p, "logit_bias=1:-100,2:-100,50:100"));
    CHECK(x.T == ids_t(8, 50));
    reply y = e.ask(gen_line(8, p, std::string("logit_bias=1:-100,2:-100,") + std::to_string(ref[0]) + ":-100"));
    std::map<int32_t, float> b2 = no_end();
    b2[ref[0]]                  = -100.0f;
    CHECK(y.T == q4test::fake_greedy(p, V, 8, b2));
    CHECK(y.T[0] != ref[0]);
}

void test_logprobs() {
    engine      e;
    const ids_t p = prompt_of(5, 10);
    reply       r = e.ask(gen_line(9, p, std::string(NO_END) + " logprobs=3"));
    check_answer(r, p.size(), 9, {END_A, END_B}, "logprobs");
    CHECK(r.lp.size() == r.T.size());
    q4::sampler         smp((int32_t) V);
    q4::sampling_params sp;
    sp.logit_bias = {{END_A, -100.0f}, {END_B, -100.0f}};
    sp.logprobs   = 3;
    smp.reset(sp, 1);
    smp.accept(p.data(), p.size());
    ids_t              seq = p;
    std::vector<float> l(V);
    for (size_t i = 0; i < r.lp.size() && i < r.T.size(); ++i) {
        q4test::fake_logits(q4test::fake_state(seq.data(), seq.size()), V, l.data());
        q4::logprob_out lp;
        const int32_t   t = smp.sample(l.data(), &lp);
        smp.accept(t);
        seq.push_back(t);
        const auto w = words(r.lp[i]);
        CHECKF(w.size() == 6 && std::stol(w[1]) == r.T[i] && t == r.T[i], "%s", r.lp[i].c_str());
        if (w.size() != 6) {
            continue;
        }
        CHECK(std::fabs(std::stod(w[2]) - lp.logprob) < 2e-6);
        for (size_t k = 0; k < 3 && k < lp.top.size(); ++k) {
            const size_t c = w[3 + k].find(':');
            CHECK(c != std::string::npos && std::stol(w[3 + k].substr(0, c)) == lp.top[k].first &&
                  std::fabs(std::stod(w[3 + k].substr(c + 1)) - lp.top[k].second) < 2e-6);
        }
    }
    // a banned token in the list reads -9999 (never -inf): bias every token but two down
    std::string bans = "logit_bias=";
    for (uint32_t i = 0; i < V; ++i) {
        if (i != 10 && i != 11) {
            bans += (i ? "," : "") + std::to_string(i) + ":-inf";
        }
    }
    reply z = e.ask(gen_line(2, p, bans.substr(0, bans.size()) + " logprobs=4"));
    check_answer(z, p.size(), 2, {END_A, END_B}, "banned");
    for (const std::string & l2 : z.lp) {
        CHECKF(l2.find("inf") == std::string::npos && l2.find("nan") == std::string::npos, "%s", l2.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the conversation cache (D8)

void test_cache() {
    engine      e;
    const ids_t p   = prompt_of(6, 14);
    const ids_t ref = q4test::fake_greedy(p, V, 32, no_end());

    reply a = e.ask(gen_line(16, p, NO_END));
    check_answer(a, p.size(), 16, {END_A, END_B}, "first");
    CHECK(a.T == head(ref, 16) && a.reused() == 0);

    // the same prompt again: from the restore point at len - 1, one token read
    int64_t c0 = e.be.computed;
    reply   b  = e.ask(gen_line(16, p, NO_END));
    check_answer(b, p.size(), 16, {END_A, END_B}, "again");
    CHECK(b.T == head(ref, 16));
    CHECKF(b.reused() == (int64_t) p.size() - 1, "reused %lld", (long long) b.reused());
    CHECK(e.be.computed - c0 == 1 + 15);
    CHECK(b.pp.size() == 1);

    // the prompt + all it wrote: from the live state, len(follow) - 1
    const ids_t f = cat(p, b.T);
    c0            = e.be.computed;
    reply c       = e.ask(gen_line(8, f, NO_END));
    check_answer(c, f.size(), 8, {END_A, END_B}, "prompt + written");
    CHECKF(c.reused() == (int64_t) f.size() - 1, "reused %lld of %zu", (long long) c.reused(), f.size());
    CHECK(c.T == ids_t(ref.begin() + 16, ref.begin() + 24));
    CHECK(e.be.computed - c0 == 1 + 7);

    // that prompt again (a regenerated answer): from the restore point taken where the live state ended
    c0       = e.be.computed;
    reply c2 = e.ask(gen_line(8, f, NO_END));
    check_answer(c2, f.size(), 8, {END_A, END_B}, "regenerated");
    CHECKF(c2.reused() == (int64_t) f.size() - 1, "reused %lld of %zu", (long long) c2.reused(), f.size());
    CHECK(c2.T == c.T);
    CHECK(e.be.computed - c0 == 1 + 7);

    // the prompt + a rewritten tail: at least len(prompt) - 1
    ids_t tail = head(ref, 4);
    tail.push_back(ref[4] == 60 ? 61 : 60);
    const ids_t rw = cat(p, tail);
    reply       d  = e.ask(gen_line(8, rw, NO_END));
    check_answer(d, rw.size(), 8, {END_A, END_B}, "rewritten tail");
    CHECKF(d.reused() >= (int64_t) p.size() - 1 && d.reused() <= (int64_t) rw.size() - 1, "reused %lld",
           (long long) d.reused());
    CHECK(d.T == q4test::fake_greedy(rw, V, 8, no_end()));

    // a prompt that shares nothing: nothing reused; then the rewritten one again: the same tokens
    const ids_t other = prompt_of(77, 9);
    reply       g     = e.ask(gen_line(8, other, NO_END));
    check_answer(g, other.size(), 8, {END_A, END_B}, "unrelated");
    CHECK(g.reused() == 0);
    reply h = e.ask(gen_line(8, rw, NO_END));
    check_answer(h, rw.size(), 8, {END_A, END_B}, "rewritten again");
    CHECK(h.T == d.T && h.reused() == 0);
    reply k = e.ask(gen_line(16, p, NO_END));
    CHECK(k.T == head(ref, 16));
    CHECK(e.be.restore_points_held() <= 8);

    // a prompt that is a prefix of the live state
    reply m = e.ask(gen_line(4, head(p, 10), NO_END));
    check_answer(m, 10, 4, {END_A, END_B}, "a shorter prompt");
    CHECK(m.T == q4test::fake_greedy(head(p, 10), V, 4, no_end()));
}

void test_long_prompt() {
    fake_backend::options bo;
    bo.n_ctx = 4096;
    engine e(bo, [](q4::serve_options & o) {
        o.prefill_chunk  = 100;
        o.snapshot_every = 64;
        o.snapshots_max  = 4;
    });
    const ids_t p = prompt_of(8, 350);
    reply       a = e.ask(gen_line(6, p, NO_END));
    check_answer(a, p.size(), 6, {END_A, END_B}, "long");
    CHECK(a.T == q4test::fake_greedy(p, V, 6, no_end()));
    // steps end at the chunk size and at the restore points kept (the last 3 multiples of 64, then len - 1)
    std::vector<int64_t> reads;
    for (const std::string & l : a.pp) {
        reads.push_back(std::stoll(words(l)[1]));
    }
    const std::vector<int64_t> want = {100, 192, 256, 320, 349, 350};
    CHECKF(reads == want, "PP reads %zu", reads.size());
    CHECK(e.be.restore_points_held() == 4);

    // a prompt sharing 300 tokens: from the restore point at 256
    const ids_t q = cat(head(p, 300), prompt_of(9, 40));
    reply       b = e.ask(gen_line(6, q, NO_END));
    check_answer(b, q.size(), 6, {END_A, END_B}, "shared 300");
    CHECKF(b.reused() == 256, "reused %lld", (long long) b.reused());
    CHECK(b.T == q4test::fake_greedy(q, V, 6, no_end()));
    CHECK(e.be.restore_points_held() <= 4);

    // a whole-prompt line of 250000 ids (about 1.4 MB): no line limit
    fake_backend::options big;
    big.n_ctx = 300000;
    engine      e2(big, [](q4::serve_options & o) { o.prefill_chunk = 65536; });
    const ids_t huge = prompt_of(10, 250000);
    reply       z    = e2.ask(gen_line(3, huge, NO_END), 60.0);
    check_answer(z, huge.size(), 3, {END_A, END_B}, "250000 ids");
    CHECK(z.T == q4test::fake_greedy(huge, V, 3, no_end()));

    // no restore points at all: the same prompt is read again, the prompt + written still goes on
    engine e3(fake_backend::options(), [](q4::serve_options & o) { o.snapshots_max = 0; });
    const ids_t s = prompt_of(11, 12);
    reply       r1 = e3.ask(gen_line(4, s, NO_END));
    reply       r2 = e3.ask(gen_line(4, s, NO_END));
    CHECK(r2.reused() == 0 && r2.T == r1.T && e3.be.taken == 0);
    reply r3 = e3.ask(gen_line(4, cat(s, r2.T), NO_END));
    CHECK(r3.reused() == (int64_t) s.size() + 3);
}

// at most snapshots_max restore points: the least recently used is given up
void test_cache_limits() {
    for (int max : {2, 8}) {
        engine e(fake_backend::options(), [max](q4::serve_options & o) {
            o.snapshots_max  = max;
            o.snapshot_every = 0;
        });
        const ids_t p1 = prompt_of(30, 10);
        reply       r1 = e.ask(gen_line(4, p1, NO_END));
        const ids_t p2 = cat(cat(p1, r1.T), prompt_of(31, 6));
        reply       r2 = e.ask(gen_line(4, p2, NO_END));
        CHECK(r2.reused() == 13);
        const ids_t p3 = cat(cat(p2, r2.T), prompt_of(32, 6));
        reply       r3 = e.ask(gen_line(4, p3, NO_END));
        CHECK(r3.reused() == 23);
        CHECKF(e.be.restore_points_held() == (size_t) std::min(max, 3), "%d kept: %zu held", max,
               e.be.restore_points_held());
        // the first prompt again: its point (at 9) was the least recently used one
        reply r4 = e.ask(gen_line(4, p1, NO_END));
        CHECKF(r4.reused() == (max == 2 ? 0 : 9), "%d kept: reused %lld", max, (long long) r4.reused());
        CHECK(r4.T == r1.T);
        CHECK(e.be.restore_points_held() <= (size_t) max);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// control lines (D9, D10)

// Holds the engine at the decode step that follows its k-th token (1-based) of a prompt of n tokens.
// (Every later step then sleeps e.step_ms.)
void hold_after(engine & e, size_t n, size_t k) {
    e.g.close();
    e.be.on_step = [&e, n, k](int32_t, int64_t len, int64_t) {
        if (len == (int64_t) (n + k - 1)) {
            e.g.pass();
        }
        const int ms = e.step_ms.load();
        if (ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
    };
}

void test_stop() {
    for (const char * word : {"STOP", "PAUSE", "PAUSE keep"}) {
        engine      e;
        const ids_t p   = prompt_of(12, 10);
        const ids_t ref = q4test::fake_greedy(p, V, 40, no_end());
        hold_after(e, p.size(), 3);
        e.send(gen_line(1000, p, NO_END));
        CHECK(e.g.wait_held());
        e.send(word);
        CHECK(e.pin.wait_drained());
        e.g.release();
        reply r = e.collect();
        check_answer(r, p.size(), 1000, {END_A, END_B}, word);
        CHECKF(r.finish() == "cancel" && r.T == head(ref, 4), "%s: %s after %zu", word, r.finish().c_str(),
               r.T.size());
        e.be.on_step = nullptr;
        // the state keeps the prompt and what was written: the follow-up reads one token, and the two answers are one
        const ids_t f = cat(p, r.T);
        reply       c = e.ask(gen_line(8, f, NO_END));
        check_answer(c, f.size(), 8, {END_A, END_B}, word);
        CHECKF(c.reused() == (int64_t) f.size() - 1, "%s: reused %lld", word, (long long) c.reused());
        CHECK(cat(r.T, c.T) == head(ref, 12));
        // and a stray control line after the DONE changes nothing for the next request
        e.send(word);
        CHECK(e.pin.wait_drained());
        reply n = e.ask(gen_line(12, p, NO_END));
        CHECK(n.finish() == "length" && n.T == head(ref, 12));
    }

    // STOP between two prompt steps: no token; the next request goes on from what was read
    {
        engine e(fake_backend::options(), [](q4::serve_options & o) {
            o.prefill_chunk  = 100;
            o.snapshot_every = 0;
        });
        const ids_t p = prompt_of(13, 350);
        e.g.close();
        e.be.on_step = [&e](int32_t, int64_t len, int64_t) {
            if (len == 100) {
                e.g.pass();
            }
        };
        e.send(gen_line(8, p, NO_END));
        CHECK(e.g.wait_held());
        e.send("STOP");
        CHECK(e.pin.wait_drained());
        e.g.release();
        reply r = e.collect();
        CHECK(r.ok && r.finish() == "cancel" && r.T.empty() && r.generated() == 0);
        CHECKF(r.pp.size() == 2, "PP lines %zu", r.pp.size());
        CHECK(e.be.seq_len(0) == 200);
        e.be.on_step = nullptr;
        reply s = e.ask(gen_line(8, p, NO_END));
        check_answer(s, p.size(), 8, {END_A, END_B}, "after a stop in the prompt");
        CHECK(s.reused() == 200 && s.T == q4test::fake_greedy(p, V, 8, no_end()));
    }

    // GEN and STOP in one write: the STOP is that request's (nothing written)
    {
        engine      e;
        const ids_t p = prompt_of(14, 600);
        e.g.close();
        e.be.on_step = [&e](int32_t, int64_t len, int64_t) {
            if (len == 0) {
                e.g.pass();
            }
        };
        e.pin.write(gen_line(64, p, NO_END) + "\nSTOP\n");
        CHECK(e.pin.wait_drained());
        e.g.release();
        reply r = e.collect();
        CHECK(r.ok && r.finish() == "cancel" && r.T.empty());
        e.be.on_step = nullptr;
        reply n = e.ask(gen_line(8, p, NO_END));
        CHECK(n.finish() == "length" && n.T == q4test::fake_greedy(p, V, 8, no_end()));
    }

    // a GEN queued behind the request in flight, with a STOP in the same write: the STOP is the queued request's (the
    // GEN read last), which then reads nothing; the request in flight runs to its length
    {
        engine      e;
        const ids_t p = prompt_of(27, 10);
        const ids_t q = prompt_of(28, 12);
        hold_after(e, p.size(), 2);
        e.send(gen_line(6, p, NO_END));
        CHECK(e.g.wait_held());
        e.pin.write(gen_line(6, q, NO_END) + "\nSTOP\n");
        CHECK(e.pin.wait_drained());
        e.g.release();
        reply a = e.collect();
        check_answer(a, p.size(), 6, {END_A, END_B}, "in flight");
        CHECK(a.finish() == "length" && a.T == q4test::fake_greedy(p, V, 6, no_end()));
        reply b = e.collect();
        CHECK(b.ok && b.done.size() == 10 && b.finish() == "cancel" && b.T.empty() && b.pp.empty() && b.err.empty());
        CHECK(b.prompt() == 12 && b.reused() == 0 && b.hits() == 0 && b.lookups() == 0);
        e.be.on_step = nullptr;
        reply n = e.ask(gen_line(6, q, NO_END));
        CHECK(n.finish() == "length" && n.T == q4test::fake_greedy(q, V, 6, no_end()));
        CHECK(e.serve_lines() == 3);
    }

    // strays while idle: no reply at all, and the next request runs as without them
    {
        engine      e;
        const ids_t p = prompt_of(15, 10);
        for (const char * l : {"STOP", "PAUSE", "PAUSE keep", "WRAP", "", "   ", "STOP 3", "PAUSE 3 keep"}) {
            e.send(l);
        }
        CHECK(e.pin.wait_drained());
        CHECK(e.quiet(0.3).empty());
        CHECK(e.pout.unflushed().empty());
        reply r = e.ask(gen_line(16, p, NO_END));
        CHECK(r.finish() == "length" && r.T == q4test::fake_greedy(p, V, 16, no_end()));
    }
}

void test_think() {
    // think_budget=N: think_end is token N + 1, forced past a ban, and the answer goes on
    {
        engine      e;
        const ids_t p   = prompt_of(16, 10);
        auto        ban = no_end();
        ban[THINK]      = -100.0f;
        const ids_t pre = q4test::fake_greedy(p, V, 3, ban);
        reply       r   = e.ask(gen_line(12, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=3 think_end=3"));
        check_answer(r, p.size(), 12, {END_A, END_B}, "budget");
        CHECK(r.finish() == "length" && r.T.size() == 12);
        CHECK(head(r.T, 3) == pre && r.T[3] == THINK);
        CHECK(ids_t(r.T.begin() + 4, r.T.end()) == q4test::fake_greedy(cat(p, head(r.T, 4)), V, 8, ban));
        // a budget of 0: think_end first
        reply z = e.ask(gen_line(4, p, "logit_bias=1:-100,2:-100 think_budget=0 think_end=3"));
        CHECK(!z.T.empty() && z.T[0] == THINK);
        // without think_end the budget forces nothing
        reply w = e.ask(gen_line(6, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=2"));
        CHECK(w.T == q4test::fake_greedy(p, V, 6, ban));
    }

    // the forced think_end is fed to the sampler like a sampled token: a presence penalty keeps it from coming again
    {
        engine      e;
        const ids_t p = prompt_of(33, 10);
        reply       r = e.ask(gen_line(8, p, "logit_bias=1:-100,2:-100,3:20 penalty_present=100 penalty_last_n=-1 "
                                             "think_budget=0 think_end=3"));
        check_answer(r, p.size(), 8, {END_A, END_B}, "forced, then penalised");
        CHECK(r.T.size() == 8 && r.T[0] == THINK && std::count(r.T.begin(), r.T.end(), THINK) == 1);
    }

    // the model closes the reasoning itself before the budget: nothing more is forced
    {
        engine e;
        ids_t  p, g;
        size_t at = 0;
        for (uint64_t seed = 300; seed < 20000 && p.empty(); ++seed) {
            const ids_t c = prompt_of(seed, 8);
            const ids_t x = q4test::fake_greedy(c, V, 12, no_end());
            const auto  it = std::find(x.begin(), x.end(), THINK);
            if (it != x.end() && it - x.begin() < 3 && std::count(x.begin(), x.end(), THINK) == 1) {
                p  = c;
                g  = x;
                at = (size_t) (it - x.begin());
            }
        }
        CHECK(!p.empty());
        if (!p.empty()) {
            reply r = e.ask(gen_line(12, p, std::string(NO_END) + " think_budget=4 think_end=3"));
            CHECKF(r.T == g, "the model's own </think> at %zu", at);
        }
    }

    // WRAP: think_end as the next token, then the answer runs on; without think_end, or after it, nothing changes
    {
        engine      e;
        const ids_t p   = prompt_of(17, 10);
        auto        ban = no_end();
        ban[THINK]      = -100.0f;
        const ids_t ref = q4test::fake_greedy(p, V, 20, ban);
        hold_after(e, p.size(), 2);
        e.send(gen_line(10, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=100000 think_end=3"));
        CHECK(e.g.wait_held());
        e.send("WRAP");
        CHECK(e.pin.wait_drained());
        e.g.release();
        reply r = e.collect();
        check_answer(r, p.size(), 10, {END_A, END_B}, "WRAP");
        CHECK(r.finish() == "length" && r.T.size() == 10);
        CHECK(head(r.T, 2) == head(ref, 2) && r.T.size() > 2 && r.T[2] == THINK);
        CHECK(ids_t(r.T.begin() + 3, r.T.end()) == q4test::fake_greedy(cat(p, head(r.T, 3)), V, 7, ban));
        CHECK(std::count(r.T.begin(), r.T.end(), THINK) == 1);

        hold_after(e, p.size(), 2);
        e.send(gen_line(10, p, "logit_bias=1:-100,2:-100,3:-100"));
        CHECK(e.g.wait_held());
        e.send("WRAP");
        CHECK(e.pin.wait_drained());
        e.g.release();
        reply n = e.collect();
        CHECK(n.T == head(ref, 10));
        e.be.on_step = nullptr;
    }
}

// The reader ends at QUIT and at the end of input, so the test cannot see the line applied as it sees a STOP (the
// reader never blocks for more): it gives the reader 200 ms once it has taken the line, then lets the engine go on
// (slowly: 2 ms a step), and asks for an early cancel rather than for the exact next step.
void after_ending(engine & e) {
    CHECK(e.pin.wait_taken());
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    e.step_ms = 2;
    e.g.release();
}

void test_quit_and_eof() {
    // QUIT during a request: its DONE ... cancel, nothing after it, run() returns 0
    {
        engine      e;
        const ids_t p = prompt_of(18, 10);
        hold_after(e, p.size(), 2);
        e.send(gen_line(1000, p, NO_END));
        CHECK(e.g.wait_held());
        e.send("QUIT");
        after_ending(e);
        reply r = e.collect();
        check_answer(r, p.size(), 1000, {END_A, END_B}, "QUIT");
        CHECKF(r.finish() == "cancel" && r.T.size() >= 3 && r.T.size() < 100, "QUIT: %s after %zu tokens",
               r.finish().c_str(), r.T.size());
        CHECK(e.wait_end());
        CHECK(e.rc == 0);
        CHECK(e.quiet(0.1).empty());
    }
    // the end of input during a request: the same
    {
        engine      e;
        const ids_t p = prompt_of(19, 10);
        hold_after(e, p.size(), 1);
        e.send(gen_line(1000, p, NO_END));
        CHECK(e.g.wait_held());
        e.pin.close();
        after_ending(e);
        reply r = e.collect();
        CHECKF(r.ok && r.finish() == "cancel" && r.T.size() >= 2 && r.T.size() < 100, "EOF: %s after %zu tokens",
               r.finish().c_str(), r.T.size());
        CHECK(e.wait_end());
        CHECK(e.rc == 0);
        CHECK(e.quiet(0.1).empty());
    }
    // QUIT and the GEN after it in one write: the GEN is never read
    {
        engine      e;
        const ids_t p = prompt_of(26, 10);
        e.pin.write("QUIT\n" + gen_line(4, p, NO_END) + "\n");
        CHECK(e.wait_end());
        CHECK(e.rc == 0);
        CHECK(e.quiet(0.1).empty());
    }
    // QUIT while idle: no reply, exit code 0
    {
        engine e;
        e.send("QUIT");
        CHECK(e.wait_end());
        CHECK(e.rc == 0);
        CHECK(e.quiet(0.1).empty());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// refusals and failures (D11)

void test_refusals() {
    fake_backend::options bo;
    bo.n_ctx = 128;
    engine      e(bo);
    const ids_t p   = prompt_of(20, 10);
    const ids_t ref = q4test::fake_greedy(p, V, 8, no_end());
    reply       a   = e.ask(gen_line(8, p, NO_END));
    CHECK(a.T == ref);
    const int64_t clears = e.be.clears;

    const std::string v = std::to_string(V);
    struct bad {
        std::string line;
        int64_t     n;
        const char * what;
    };
    const std::vector<bad> cases = {
        {"GEN 4", 0, "no ids"},
        {"GEN", 0, "nothing"},
        {"GEN 4 -1,5", 2, "id -1"},
        {"GEN 4 " + v + ",5", 2, "id = the vocabulary"},
        {"GEN 4 5,x,5", 0, "an id that is no number"},
        {"GEN 4 5,,5", 0, "an empty id"},
        {"GEN 4 5,99999999999,5", 0, "an id past int32"},
        {"GEN x 5,5", 2, "max_new no number"},
        {"GEN 0 5,5", 2, "max_new 0"},
        {"GEN -3 5,5", 2, "max_new < 0"},
        {"GEN 4 temperature=abc 5,5", 2, "temperature=abc"},
        {"GEN 4 temperature=nan 5,5", 2, "temperature=nan"},
        {"GEN 4 top_p=inf 5,5", 2, "top_p=inf"},
        {"GEN 4 top_k=1.5 5,5", 2, "top_k=1.5"},
        {"GEN 4 seed=-1 5,5", 2, "seed=-1"},
        {"GEN 4 penalty_last_n=-2 5,5", 2, "penalty_last_n=-2"},
        {"GEN 4 penalty_repeat=0 5,5", 2, "penalty_repeat=0 (the sampler's check)"},
        {"GEN 4 logit_bias=5 5,5", 2, "logit_bias without a bias"},
        {"GEN 4 logit_bias=" + v + ":1 5,5", 2, "logit_bias outside the vocabulary"},
        {"GEN 4 logit_bias=5:nan 5,5", 2, "logit_bias nan"},
        {"GEN 4 think_end=" + v + " 5,5", 2, "think_end outside the vocabulary"},
        {"GEN 4 think_budget=x think_end=3 5,5", 2, "think_budget=x"},
        {"GEN 4 logprobs=21 5,5", 2, "logprobs=21"},
        {"GEN 4 foo 5,5", 2, "a field that is not key=value"},
        {"GEN 4 =1 5,5", 2, "an empty key"},
        {"GENI 4 /tmp/pictures.sve 5,5", 2, "GENI on a text-only engine"},
        {"GENI 4 5,5", 0, "GENI without a file"},
        {"GEN 121 5,5,5", 3, "len + max_new + 8 > context"},
        {gen_line(1, prompt_of(21, 129)), 129, "a prompt longer than the context"},
    };
    for (const bad & c : cases) {
        check_refused(e.ask(c.line), c.n, c.what);
    }
    CHECK(e.be.clears == clears);  // nothing was read or dropped
    // at the limit: accepted
    reply lim = e.ask(gen_line(117, {5, 5, 5}, NO_END));
    CHECK(lim.ok && lim.err.empty() && lim.finish() == "length" && lim.T.size() == 117);
    // and the conversation is as before the refusals... (the limit request replaced it): the first prompt again
    reply b = e.ask(gen_line(8, p, NO_END));
    CHECK(b.T == ref);

    // commands: one ERR line each, alone, never VLENT / VRECLAIMED
    for (const char * c : {"VLEND", "VRECLAIM", "ZZTOP 1"}) {
        e.send(c);
        pipe_out::line l;
        CHECK(e.pout.next(l, 10.0) && l.text.rfind("ERR ", 0) == 0 && l.text.find("VLENT") == std::string::npos &&
              l.text.find("VRECLAIMED") == std::string::npos);
        CHECK(e.quiet(0.2).empty());
    }
    reply c = e.ask(gen_line(8, p, NO_END));
    CHECK(c.T == ref);
}

void test_failures() {
    // non-finite logits after the prompt: ERR (non-finite) + DONE cancel in one flush, the state dropped
    {
        engine      e;
        const ids_t p = prompt_of(22, 10);
        e.be.nan_at   = (int64_t) p.size();
        reply r       = e.ask(gen_line(8, p, NO_END));
        CHECK(r.ok && r.finish() == "cancel" && r.T.empty() && r.err.size() == 1);
        CHECK(!r.err.empty() && r.err[0].find("non-finite") != std::string::npos);
        CHECK(r.lines.size() >= 2 && r.lines[r.lines.size() - 1].flush == r.lines[r.lines.size() - 2].flush);
        e.be.nan_at = -1;
        reply n     = e.ask(gen_line(8, p, NO_END));
        CHECK(n.reused() == 0 && n.T == q4test::fake_greedy(p, V, 8, no_end()));
    }
    // ... and mid-answer: the T lines so far, then ERR + DONE
    {
        engine      e;
        const ids_t p = prompt_of(23, 10);
        e.be.nan_at   = (int64_t) p.size() + 3;
        reply r       = e.ask(gen_line(8, p, NO_END));
        CHECK(r.ok && r.finish() == "cancel" && r.T.size() == 3 && r.generated() == 3 && r.err.size() == 1);
        CHECK(!r.err.empty() && r.err[0].find("non-finite") != std::string::npos);
        CHECK(e.be.seq_len(0) == 0);
    }
    // a backend that fails mid-answer: ERR with its message, DONE with the tokens written, the state dropped
    {
        engine      e;
        const ids_t p = prompt_of(24, 10);
        e.be.on_step  = [n = p.size()](int32_t, int64_t len, int64_t) {
            if (len == (int64_t) n + 1) {
                throw q4::error("a device fault");
            }
        };
        reply r = e.ask(gen_line(8, p, NO_END));
        CHECK(r.ok && r.finish() == "cancel" && r.T.size() == 2 && r.err.size() == 1);
        CHECK(!r.err.empty() && r.err[0] == "ERR a device fault");
        e.be.on_step = nullptr;
        reply n      = e.ask(gen_line(8, p, NO_END));
        CHECK(n.reused() == 0 && n.T == q4test::fake_greedy(p, V, 8, no_end()));
    }
    // every token banned: an error once the first token cannot be picked
    {
        engine      e;
        const ids_t p    = prompt_of(25, 6);
        std::string bans = "logit_bias=";
        for (uint32_t i = 0; i < V; ++i) {
            bans += (i ? "," : "") + std::to_string(i) + ":-inf";
        }
        reply r = e.ask(gen_line(4, p, bans));
        CHECK(r.ok && r.finish() == "cancel" && r.T.empty() && r.err.size() == 1);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the CPU reference backend (q4_backend_cpu) on a tiny model

void test_cpu_backend() {
    const std::string path = "bench/qwen4moe/q4tiny-full.gguf";
    std::error_code   ec;
    if (!std::filesystem::exists(path, ec)) {
        std::printf("cpu backend: %s is absent (tools/qwen4/make_tiny_gguf.py writes it): skipped\n", path.c_str());
        return;
    }
    std::unique_ptr<q4::model> m = q4::model::load(path);
    const uint32_t             vocab = m->hp().n_vocab;
    // the prompt: ordinary ids of the tiny vocabulary; the end ids banned as the contract test does
    ids_t p;
    for (int i = 0; i < 31; ++i) {
        p.push_back((int32_t) (32 + (7 * i) % 500));
    }
    const std::string bans = "logit_bias=556:-100,558:-100";

    // the reference: greedy over ref_engine's logits, token by token
    q4::ref_options ro;
    ro.n_threads = 2;
    q4::ref_engine      ref(*m, ro);
    const int32_t       s0 = ref.seq_new();
    q4::sampler         smp((int32_t) vocab);
    q4::sampling_params sp;
    sp.logit_bias = {{556, -100.0f}, {558, -100.0f}};
    smp.reset(sp, 1);
    std::vector<float> l = ref.forward_tokens(s0, p);
    ids_t              want;
    for (int i = 0; i < 20; ++i) {
        const int32_t t = smp.sample(l.data());
        want.push_back(t);
        l = ref.forward_tokens(s0, {t});
    }

    for (int64_t chunk : {512, 5}) {
        q4::cpu_backend_options co;
        co.n_threads = 2;
        co.n_ctx     = 1024;
        std::unique_ptr<q4::backend> be = q4::make_cpu_backend(*m, co);
        CHECK(be->info().n_vocab == vocab && be->info().experts_total == 64 && be->info().experts_ram == 64);

        q4test::pipe_in   pin;
        pipe_out          pout, plog;
        std::istream      in(&pin);
        std::ostream      out(&pout), log(&plog);
        q4::serve_options so;
        so.end_ids       = {556, 558};
        so.n_ctx         = 1024;
        so.prefill_chunk = chunk;
        q4::serve_session s(*be, so, in, out, log);
        int               rc = -1;
        std::thread       th([&] { rc = s.run(); });
        pipe_out::line    ln;
        while (pout.next(ln, 30.0) && ln.text.rfind("READY", 0) != 0) {
        }
        auto ask = [&](const std::string & line) {
            pin.write(line + "\n");
            reply r;
            while (pout.next(ln, 60.0)) {
                const auto w = words(ln.text);
                if (w.empty()) {
                    continue;
                }
                if (w[0] == "T") {
                    r.T.push_back((int32_t) std::stol(w[1]));
                } else if (w[0] == "PP") {
                    r.pp.push_back(ln.text);
                } else if (w[0] == "ERR") {
                    r.err.push_back(ln.text);
                } else if (w[0] == "DONE") {
                    r.done = std::vector<std::string>(w.begin() + 1, w.end());
                    r.ok   = true;
                    break;
                }
            }
            return r;
        };
        const std::string tag = "cpu chunk " + std::to_string(chunk);
        reply             a   = ask(gen_line(12, p, bans));
        CHECKF(a.ok && a.T == head(want, 12) && a.reused() == 0, "%s: %s vs %s", tag.c_str(), str(a.T).c_str(),
               str(head(want, 12)).c_str());
        CHECK(a.pp.size() == (chunk == 5 ? 7u : 2u));
        reply b = ask(gen_line(12, p, bans));
        CHECKF(b.T == head(want, 12) && b.reused() == (int64_t) p.size() - 1, "%s: again, reused %lld", tag.c_str(),
               (long long) b.reused());
        const ids_t f = cat(p, b.T);
        reply       c = ask(gen_line(8, f, bans));
        CHECKF(c.T == ids_t(want.begin() + 12, want.begin() + 20) && c.reused() == (int64_t) f.size() - 1,
               "%s: prompt + written, reused %lld", tag.c_str(), (long long) c.reused());
        ids_t rw = cat(p, head(want, 4));
        rw.push_back(want[4] == 40 ? 41 : 40);
        reply d = ask(gen_line(6, rw, bans));
        CHECKF(d.ok && d.reused() >= (int64_t) p.size() - 1 && d.reused() <= (int64_t) rw.size() - 1,
               "%s: rewritten tail, reused %lld", tag.c_str(), (long long) d.reused());
        ids_t other;
        for (int i = 0; i < 9; ++i) {
            other.push_back((int32_t) (40 + 11 * i));
        }
        reply o = ask(gen_line(4, other, bans));
        CHECK(o.ok && o.reused() == 0);
        reply d2 = ask(gen_line(6, rw, bans));
        CHECKF(d2.T == d.T && d2.reused() == 0, "%s: the rewritten prompt read from 0 wrote other tokens",
               tag.c_str());
        reply a2 = ask(gen_line(12, p, bans));
        CHECK(a2.T == head(want, 12));
        pin.write("QUIT\n");
        th.join();
        CHECK(rc == 0);
    }

    // the adapter's own contract: a restore point on a shorter sequence, a bad id, no room, a stop between steps
    q4::cpu_backend_options co;
    co.n_threads = 2;
    co.n_ctx     = 64;
    std::unique_ptr<q4::backend> be = q4::make_cpu_backend(*m, co);
    const int32_t                q  = be->seq_new();
    q4::seq_input                in;
    in.n      = 10;
    in.tokens = p.data();
    q4::append_options ao;
    std::vector<float> rows;
    ao.logits_out = &rows;
    ao.snap_at    = {4, 9};
    ao.chunk      = 3;
    const q4::append_result ar = be->append(q, in, ao);
    CHECK(ar.n_done == 10 && ar.snaps.size() == 2 && ar.snaps[0].pos == 4 && ar.snaps[1].pos == 9);
    CHECK(rows.size() == vocab);
    be->seq_restore(q, ar.snaps[0].id);
    CHECK(be->seq_len(q) == 4);
    bool threw = false;
    try {
        be->seq_restore(q, ar.snaps[1].id);  // at 9, the sequence holds 4
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw && be->seq_len(q) == 4);
    // from the point at 4, the rest of the prompt gives the logits of the whole prompt read at once
    q4::seq_input rest;
    rest.n      = 6;
    rest.tokens = p.data() + 4;
    std::vector<float> rows2;
    ao.logits_out = &rows2;
    ao.snap_at.clear();
    be->append(q, rest, ao);
    CHECK(rows2 == rows);
    const ids_t bad = {5, (int32_t) vocab};
    in.n            = 2;
    in.tokens       = bad.data();
    threw           = false;
    try {
        be->append(q, in, q4::append_options());
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw && be->seq_len(q) == 10);
    threw = false;
    const ids_t many(60, 5);
    in.n      = 60;
    in.tokens = many.data();
    try {
        be->append(q, in, q4::append_options());
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw && be->seq_len(q) == 10);
    q4::append_options st;
    st.chunk    = 2;
    st.progress = [](int64_t done, int64_t) { return done < 4; };
    in.n        = 8;
    in.tokens   = p.data() + 10;
    const q4::append_result sr = be->append(q, in, st);
    CHECK(sr.n_done == 4 && be->seq_len(q) == 14);
    CHECK(be->memory().restore_points > 0 && be->memory().weights > 0);
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    struct part {
        const char * name;
        void (*fn)();
    };
    const part parts[] = {
        {"start", test_start},          {"greedy", test_greedy},       {"end ids", test_end_ids},
        {"sampling", test_sampling},    {"logprobs", test_logprobs},   {"cache", test_cache},
        {"cache limits", test_cache_limits}, {"long prompt", test_long_prompt}, {"stop", test_stop},
        {"think", test_think},
        {"quit and eof", test_quit_and_eof}, {"refusals", test_refusals}, {"failures", test_failures},
        {"cpu backend", test_cpu_backend},
    };
    for (const part & pt : parts) {
        const int  f0 = g_fail, c0 = g_checks;
        const auto t  = std::chrono::steady_clock::now();
        try {
            pt.fn();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "FAIL %s: exception: %s\n", pt.name, e.what());
            ++g_fail;
        }
        std::printf("%-14s %4d checks, %d failed, %.2f s\n", pt.name, g_checks - c0, g_fail - f0,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    }
    std::printf("test_serve: %d checks, %d failed, %.2f s\n", g_checks, g_fail,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_fail ? 1 : 0;
}
