// Project Maya - qwen4moe
//
// Tests for the engine process's protocol loop (maya-core/q4_serve), driven through in-memory streams (no
// subprocess) against the fake backend of q4_fake_backend.h, whose answers the test computes itself: every day-one
// item of docs/maya-core/PROTOCOL.md section 11 (start lines, greedy answers, PP / T / STAT / DONE, the end ids,
// max_new, sampling, keys, the conversation cache's reuse counts, STOP / PAUSE / WRAP / QUIT and the end of input at
// the next step, strays, the thinking budget, refusals of malformed lines in one flush, commands, non-finite logits,
// backend failures), plus LP lines, stop_ids and the restore points' byte budget. The control lines are
// synchronised, not timed: the fake backend holds the engine at a chosen step until the reader has applied the line.
// Then the start's decisions: the end set against llama.cpp's (tests/maya-core/eog_goldens.json) and the Qwen4 /
// Qwen3.8 signals on the chat templates.
// The last part runs the same protocol over the CPU reference backend (q4_backend_cpu) on bench/qwen4moe/
// q4tiny-full.gguf when it is there (tools/qwen4/make_tiny_gguf.py), checking its restore points and steps against
// the reference engine run directly.
// Usage: test_serve (from the repository root, as ctest runs it).

#include "q4_backend.h"
#include "q4_fake_backend.h"
#include "q4_model.h"
#include "q4_modes.h"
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
#include <fstream>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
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

bool digits(const std::string & s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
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
        CHECKF(w.size() == 5 && w[1].rfind("tok_s=", 0) == 0 && w[2].rfind("ms_tok=", 0) == 0 &&
                   w[3].rfind("kv_used=", 0) == 0 && w[4].rfind("kv_cap=", 0) == 0,
               "%s", l.c_str());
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
                           "vision", "spec", "mtp", "cpu_threads", "logit_bias", "logprobs", "eos", "think_soft",
                           "think_open"}) {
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
    CHECK(info["think_soft"] == "1");
    CHECK(info["think_open"] == "1");
    CHECKF(info["eos"] == "1,2", "eos=%s", info["eos"].c_str());
    bool up = false;
    for (const auto & l : e.plog.all()) {
        up = up || l.text == "maya-core: session is up (serve, context 4096)";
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
                                                            "read_chunks=2 marks=8,16 tail=24 shared=4 cvec=1 rid=7"));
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

    // GEN cold=1 (prefix-reuse row): the same prompt again, read from token 0 - nothing is reused, no restore point
    // is taken, and the tokens are the ones the cache gave (a measurement's cold request reads what a fresh start
    // reads); the request after it reuses again (the cold run took no point, so it reads from 0 too)
    c0          = e.be.computed;
    reply cold  = e.ask(gen_line(16, p, "cold=1"));
    check_answer(cold, p.size(), 16, {END_A, END_B}, "cold");
    CHECKF(cold.T == head(ref, 16), "%s want %s", str(cold.T).c_str(), str(head(ref, 16)).c_str());
    CHECKF(cold.reused() == 0, "reused %lld", (long long) cold.reused());
    CHECKF(e.be.computed - c0 == (int64_t) p.size() + 15, "%lld appends", (long long) (e.be.computed - c0));
    for (const std::string & line : cold.pp) {  // PP done n ms tok/s reused: nothing reused, every step
        CHECKF(!line.empty() && line.compare(line.size() - 2, 2, " 0") == 0, "%s", line.c_str());
    }
    reply warm = e.ask(gen_line(16, p, NO_END));
    CHECK(warm.T == head(ref, 16));
    CHECKF(warm.reused() >= (int64_t) p.size() - 1, "reused %lld", (long long) warm.reused());
    // a value that is not 0 or 1 is refused, naming the key
    check_refused(e.ask(gen_line(2, p, "cold=2")), p.size(), "cold=2");
    check_refused(e.ask(gen_line(2, p, "cold=x")), p.size(), "cold=x");
}

// cold: reuse off (MAYA_Q4_NO_REUSE at the start, or cold=1 on one request) - every prompt read from token 0,
// the same tokens, and the state kept so a later request still goes on from it
void test_cold() {
    {
        engine      e;  // (the default: reuse on)
        const ids_t p   = prompt_of(6, 14);
        reply       a   = e.ask(gen_line(16, p, NO_END));
        check_answer(a, p.size(), 16, {END_A, END_B}, "cold: first");
        int64_t c0 = e.be.computed;
        reply   b  = e.ask(gen_line(16, p, std::string(NO_END) + " cold=1"));
        check_answer(b, p.size(), 16, {END_A, END_B}, "cold: cold=1");
        CHECKF(b.reused() == 0, "cold=1 reused %lld", (long long) b.reused());
        CHECK(e.be.computed - c0 == (int64_t) p.size() + 15);
        CHECKF(b.T == a.T, "cold=1 wrote other tokens");
        // the cold read planned its points as usual: the next request reuses the prompt's end
        reply c = e.ask(gen_line(16, p, NO_END));
        check_answer(c, p.size(), 16, {END_A, END_B}, "cold: warm after");
        CHECKF(c.reused() == (int64_t) p.size() - 1, "after cold=1 reused %lld", (long long) c.reused());
        CHECK(c.T == a.T);
        // cold=0 is the configured behaviour
        reply d = e.ask(gen_line(16, p, std::string(NO_END) + " cold=0"));
        CHECKF(d.reused() == (int64_t) p.size() - 1, "cold=0 reused %lld", (long long) d.reused());
    }
    {
        engine e(fake_backend::options(), [](q4::serve_options & o) { o.no_reuse = true; });  // (MAYA_Q4_NO_REUSE=1)
        const ids_t p = prompt_of(6, 14);
        const ids_t ref = q4test::fake_greedy(p, V, 16, no_end());
        for (int k = 0; k < 3; ++k) {
            reply r = e.ask(gen_line(16, p, NO_END));
            check_answer(r, p.size(), 16, {END_A, END_B}, "no_reuse");
            CHECKF(r.reused() == 0, "request %d reused %lld with reuse off", k, (long long) r.reused());
            CHECK(r.T == head(ref, 16));
        }
        // and its points are kept: with the switch off again on the next start, the file's state is not needed,
        // but this engine's own live state still goes on from the prompt's end
        CHECK(e.be.restore_points_held() > 0);
    }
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
    CHECK(e.be.peak_rps == 4);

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
        CHECKF(e.be.peak_rps <= (size_t) max, "%d kept: %zu at once", max, e.be.peak_rps);
    }
}

// at most snapshot_bytes in restore points (q4_main: MAYA_Q4_SNAPSHOT_MIB): the least recently used is given up
// first, a point larger than the whole budget is not kept, 0 keeps none. Three prompts, each the one before + what
// it wrote + 6 more, take points at 9, 19 and 29: 52, 92 and 132 bytes (the fake's 16 + 4 an input).
void test_cache_bytes() {
    struct run {
        uint64_t             cap;
        bool                 sizes;  // the backend says what a point holds (else the engine counts state_per_seq: 8)
        std::vector<int64_t> held;   // the points held after the third prompt
        int64_t              first;  // what the first prompt reuses then
    };
    const std::vector<run> runs = {
        {UINT64_MAX, true, {9, 19, 29}, 9}, {276, true, {9, 19, 29}, 9}, {275, true, {19, 29}, 0},
        {144, true, {29}, 0},               {131, true, {19}, 0},        {0, true, {}, 0},
        {24, false, {9, 19, 29}, 9},        {16, false, {19, 29}, 0},
    };
    for (const run & u : runs) {
        fake_backend::options bo;
        bo.rp_sizes = u.sizes;
        engine e(bo, [&u](q4::serve_options & o) {
            o.snapshots_max  = 8;
            o.snapshot_every = 0;
            o.snapshot_bytes = u.cap;
        });
        const std::string tag = "cap " + std::to_string(u.cap) + (u.sizes ? "" : " (sizes not said)");
        auto within = [&](const char * when) {
            CHECKF(e.be.memory().restore_points == e.be.restore_bytes_held(), "%s", tag.c_str());
            // the budget counts its peak: room is made before a point is taken, never after (q4_convo)
            CHECKF(e.be.peak_rps <= 8, "%s, %s: %zu points at once", tag.c_str(), when, e.be.peak_rps);
            if (u.sizes) {
                CHECKF(e.be.peak_rp_bytes <= u.cap, "%s, %s: %llu bytes at once", tag.c_str(), when,
                       (unsigned long long) e.be.peak_rp_bytes);
                CHECKF(e.be.restore_bytes_held() <= u.cap, "%s, %s: %llu bytes held", tag.c_str(), when,
                       (unsigned long long) e.be.restore_bytes_held());
            } else {
                CHECKF(e.be.restore_points_held() * 8 <= u.cap, "%s, %s: %zu points held", tag.c_str(), when,
                       e.be.restore_points_held());
            }
        };
        const ids_t p1 = prompt_of(40, 10);
        reply       r1 = e.ask(gen_line(4, p1, NO_END));
        within("first");
        const ids_t p2 = cat(cat(p1, r1.T), prompt_of(41, 6));
        reply       r2 = e.ask(gen_line(4, p2, NO_END));
        CHECKF(r2.reused() == 13, "%s: reused %lld", tag.c_str(), (long long) r2.reused());
        within("second");
        const ids_t p3 = cat(cat(p2, r2.T), prompt_of(42, 6));
        reply       r3 = e.ask(gen_line(4, p3, NO_END));
        CHECKF(r3.reused() == 23, "%s: reused %lld", tag.c_str(), (long long) r3.reused());
        within("third");
        CHECKF(e.be.restore_positions() == u.held, "%s: held %zu points", tag.c_str(), e.be.restore_points_held());
        if (u.cap == 0) {
            CHECK(e.be.taken == 0);
        }
        if (u.cap == 131) {
            // the point at 29 (132 bytes) was never kept: the second prompt again goes on from 19
            reply r = e.ask(gen_line(4, p2, NO_END));
            CHECKF(r.reused() == 19 && r.T == r2.T, "%s: reused %lld", tag.c_str(), (long long) r.reused());
            continue;
        }
        reply r4 = e.ask(gen_line(4, p1, NO_END));
        CHECKF(r4.reused() == u.first && r4.T == r1.T, "%s: the first prompt again reused %lld", tag.c_str(),
               (long long) r4.reused());
        within("again");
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

// PROTOCOL.md 6.4: think_soft=N with the stop tables - past the soft budget, the token after the first boundary is
// think_end (and the answer goes on); think_budget stays the hard limit
void test_think_soft() {
    auto ban = no_end();
    ban[THINK] = -100.0f;  // (the model never closes the reasoning by itself here)

    // a token in think_stop past think_soft: </think> is the next token, and the answer runs on
    {
        engine      e;
        const ids_t p = prompt_of(41, 10);
        const ids_t g = q4test::fake_greedy(p, V, 14, ban);
        const size_t k = 5;  // the 6th token is the boundary: think_soft=6 counts it
        reply       r = e.ask(gen_line(14, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=14 think_end=3 "
                                             "think_soft=6 think_stop=" + std::to_string(g[k])));
        check_answer(r, p.size(), 14, {END_A, END_B}, "the soft close");
        CHECK(r.finish() == "length" && r.T.size() == 14);
        CHECK(head(r.T, k + 1) == head(g, k + 1));  // (the boundary itself is written)
        CHECK(r.T[k + 1] == THINK);
        CHECK(ids_t(r.T.begin() + (ptrdiff_t) k + 2, r.T.end()) ==
              q4test::fake_greedy(cat(p, head(r.T, k + 2)), V, (int) (14 - k - 2), ban));
    }

    // think_weak closes only when the token before it is not in think_dig: here it is (no close at k), then
    // think_stop at a later token does close it
    {
        engine        e;
        const ids_t   p = prompt_of(43, 10);
        const ids_t   g = q4test::fake_greedy(p, V, 18, ban);
        const size_t  k = 6;
        size_t        m = k + 1;  // a later token that occurs once from k + 1 on, so no earlier position matches
        while (m < g.size() && (g[m] == g[k] ||
                                std::find(g.begin() + (ptrdiff_t) k + 1, g.begin() + (ptrdiff_t) m, g[m]) !=
                                    g.begin() + (ptrdiff_t) m)) {
            ++m;
        }
        CHECK(m < g.size());
        if (m < g.size()) {
            reply r = e.ask(gen_line(18, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=18 think_end=3 "
                                             "think_soft=7 think_weak=" + std::to_string(g[k]) +
                                             " think_dig=" + std::to_string(g[k - 1]) +
                                             " think_stop=" + std::to_string(g[m])));
            check_answer(r, p.size(), 18, {END_A, END_B}, "weak after dig");
            CHECK(head(r.T, m + 1) == head(g, m + 1));  // (no close at g[k]: the token before it ends in a digit)
            CHECK(r.T[m + 1] == THINK);
        }
    }

    // the same weak token closes when the token before it is not in think_dig
    {
        engine        e;
        const ids_t   p = prompt_of(47, 10);
        const ids_t   g = q4test::fake_greedy(p, V, 12, ban);
        const size_t  k = 6;
        reply r = e.ask(gen_line(12, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=12 think_end=3 "
                                         "think_soft=7 think_weak=" + std::to_string(g[k])));
        check_answer(r, p.size(), 12, {END_A, END_B}, "a bare weak boundary");
        CHECK(head(r.T, k + 1) == head(g, k + 1) && r.T[k + 1] == THINK);
    }

    // the token before the first written one is the prompt's last (a request restarted inside the reasoning has its
    // predecessor there): a weak boundary that opens the answer closes only when that id is not in think_dig
    {
        engine        e;
        const ids_t   p    = prompt_of(61, 10);
        const int32_t w    = 5;  // (starts=: the answer's first written token is the bare weak boundary)
        const std::string keys = "logit_bias=1:-100,2:-100,3:-100 think_budget=6 think_end=3 think_soft=1 "
                                 "think_weak=" + std::to_string(w) + " starts=" + std::to_string(w);
        reply open = e.ask(gen_line(6, p, keys + " think_dig=" + std::to_string(p.back())));
        CHECK(!open.T.empty() && open.T[0] == w);
        CHECK(open.T.size() > 1 && open.T[1] != THINK);  // (the prompt's last token, before the boundary, is in think_dig)
        CHECK(open.T == cat(ids_t{w}, q4test::fake_greedy(cat(p, ids_t{w}), V, 5, ban)));
        reply shut = e.ask(gen_line(6, p, keys));  // (nothing before the boundary in think_dig: it closes)
        CHECK(!shut.T.empty() && shut.T[0] == w);
        CHECK(shut.T.size() > 1 && shut.T[1] == THINK);
    }

    // think_budget stays the hard limit: with both, the budget's close comes first and the tables change nothing
    {
        engine      e;
        const ids_t p    = prompt_of(53, 10);
        const ids_t g    = q4test::fake_greedy(p, V, 10, ban);
        const std::string base = "logit_bias=1:-100,2:-100,3:-100 think_budget=2 think_end=3";
        reply       a = e.ask(gen_line(8, p, base));
        reply       b = e.ask(gen_line(8, p, std::string(base) + " think_soft=1 think_stop=" + std::to_string(g[5]) +
                                                    " think_weak=" + std::to_string(g[6])));
        CHECK(a.T == b.T && b.T.size() > 2 && b.T[2] == THINK);
    }

    // without think_end (no reasoning is open) the tables force nothing
    {
        engine      e;
        const ids_t p = prompt_of(59, 10);
        reply       r = e.ask(gen_line(8, p, "logit_bias=1:-100,2:-100,3:-100 think_soft=1 think_stop=" +
                                           std::to_string(p[0])));
        CHECK(r.T == q4test::fake_greedy(p, V, 8, ban));
    }
}

// Native think_open=1 contract: explicit opening token delays reasoning budget counting until opened,
// while omitted think_open keeps pre-opened behavior across single-slot and multi-slot decode paths.
void test_think_open() {
    const std::map<int32_t, float> ban = {{END_A, -100.0f}, {END_B, -100.0f}, {THINK, -100.0f}};

    // 1. Pre-opened reasoning (think_open omitted): think_budget=0 closes at 0, capped budget closes at B
    {
        engine      e;
        const ids_t p = prompt_of(61, 10);
        const reply z = e.ask(gen_line(6, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=0 think_end=3"));
        CHECK(z.ok && z.T.size() == 6 && z.T[0] == THINK);
        CHECK(std::count(z.T.begin(), z.T.end(), THINK) == 1);

        const reply c = e.ask(gen_line(10, p, "logit_bias=1:-100,2:-100,3:-100 think_budget=3 think_end=3"));
        CHECK(c.ok && c.T.size() == 10 && c.T[3] == THINK);
        CHECK(std::count(c.T.begin(), c.T.end(), THINK) == 1);
    }

    // Pick a prompt where token at index k >= 2 is distinct from earlier generated tokens.
    ids_t   p_open;
    ids_t   g_open;
    size_t  k_open = 0;
    int32_t open_id = -1;
    for (uint64_t seed = 70; seed < 200 && open_id < 0; ++seed) {
        ids_t cand = prompt_of(seed, 10);
        ids_t g    = q4test::fake_greedy(cand, V, 16, ban);
        for (size_t k = 2; k <= 4; ++k) {
            bool earlier = false;
            for (size_t j = 0; j < k; ++j) {
                if (g[j] == g[k]) {
                    earlier = true;
                    break;
                }
            }
            if (!earlier && g[k] != THINK && g[k] != END_A && g[k] != END_B) {
                p_open  = cand;
                g_open  = g;
                k_open  = k;
                open_id = g[k];
                break;
            }
        }
    }
    CHECKF(open_id >= 4, "found distinct later-opening token id");

    // 2. Later-opened with capped budget: tokens before open_id are not counted; closes after B reasoning tokens
    {
        engine      e;
        const size_t budget = 3;
        const reply  r      = e.ask(gen_line(14, p_open,
                                             "logit_bias=1:-100,2:-100,3:-100 think_open=" + std::to_string(open_id) +
                                             " think_budget=" + std::to_string(budget) + " think_end=3"));
        CHECK(r.ok && r.T.size() == 14);
        CHECK(head(r.T, k_open + 1) == head(g_open, k_open + 1));
        CHECK(r.T[k_open + budget + 1] == THINK);
        CHECK(std::count(r.T.begin(), r.T.end(), THINK) == 1);
        ids_t exp = head(g_open, k_open + budget + 1);
        exp.push_back(THINK);
        const ids_t tail = q4test::fake_greedy(cat(p_open, exp), V, 14 - exp.size(), ban);
        CHECK(r.T == cat(exp, tail));
    }

    // 3. Later-opened with think_budget=0: does NOT close before open_id, closes immediately after open_id
    {
        engine      e;
        const reply r = e.ask(gen_line(10, p_open,
                                       "logit_bias=1:-100,2:-100,3:-100 think_open=" + std::to_string(open_id) +
                                       " think_budget=0 think_end=3"));
        CHECK(r.ok && r.T.size() == 10);
        CHECK(head(r.T, k_open + 1) == head(g_open, k_open + 1));
        CHECK(r.T[k_open + 1] == THINK);
        CHECK(std::count(r.T.begin(), r.T.end(), THINK) == 1);
    }

    // 4. Un-opened reasoning (open_id banned/never emitted): think_end is never forced for budget=0 or capped
    {
        engine                   e;
        std::map<int32_t, float> ban_open = ban;
        ban_open[open_id]                 = -100.0f;
        const ids_t       exp             = q4test::fake_greedy(p_open, V, 10, ban_open);
        const std::string lb =
            "logit_bias=1:-100,2:-100,3:-100," + std::to_string(open_id) + ":-100 think_open=" +
            std::to_string(open_id) + " think_end=3";
        const reply z = e.ask(gen_line(10, p_open, lb + " think_budget=0"));
        CHECK(z.ok && z.T == exp && std::count(z.T.begin(), z.T.end(), THINK) == 0);
        const reply c = e.ask(gen_line(10, p_open, lb + " think_budget=2 think_soft=1 think_stop=" +
                                                   std::to_string(exp[0])));
        CHECK(c.ok && c.T == exp && std::count(c.T.begin(), c.T.end(), THINK) == 0);
    }

    // 5. Later-opened with think_soft: stop token before open_id ignored, stop token after open_id closes
    {
        engine        e;
        const int32_t pre_stop  = g_open[0];
        const int32_t post_stop = g_open[k_open + 2];
        if (pre_stop != post_stop && post_stop != open_id) {
            const reply r = e.ask(gen_line(14, p_open,
                                           "logit_bias=1:-100,2:-100,3:-100 think_open=" + std::to_string(open_id) +
                                           " think_budget=14 think_end=3 think_soft=2 think_stop=" +
                                           std::to_string(pre_stop) + "," + std::to_string(post_stop)));
            CHECK(r.ok && r.T.size() == 14);
            CHECK(r.T[k_open + 3] == THINK);
            CHECK(std::count(r.T.begin(), r.T.end(), THINK) == 1);
        }
    }

    // 6. Multi-slot (--parallel 2) honors later-opened capped, 0-budget, and un-opened identically
    {
        engine e(fake_backend::options(), [](q4::serve_options & o) { o.parallel = 2; });
        const auto ask_rid = [&](int64_t rid, int64_t max_new, const ids_t & p, const std::string & keys) {
            e.send("GEN " + std::to_string(max_new) + " rid=" + std::to_string(rid) + " " + keys + " " + str(p));
            ids_t          out;
            pipe_out::line l;
            while (e.pout.next(l, 10.0)) {
                auto w = words(l.text);
                if (w.size() >= 3 && w[0] == "T" && w[1] == std::to_string(rid)) {
                    out.push_back((int32_t) std::stoll(w[2]));
                } else if (w.size() >= 2 && w[0] == "DONE" && w[1] == std::to_string(rid)) {
                    break;
                }
            }
            return out;
        };
        const ids_t capped = ask_rid(1, 14, p_open,
                                     "logit_bias=1:-100,2:-100,3:-100 think_open=" + std::to_string(open_id) +
                                     " think_budget=2 think_end=3");
        CHECK(capped.size() == 14 && capped[k_open + 3] == THINK &&
              std::count(capped.begin(), capped.end(), THINK) == 1);

        const ids_t zero_b = ask_rid(2, 10, p_open,
                                     "logit_bias=1:-100,2:-100,3:-100 think_open=" + std::to_string(open_id) +
                                     " think_budget=0 think_end=3");
        CHECK(zero_b.size() == 10 && zero_b[k_open + 1] == THINK &&
              std::count(zero_b.begin(), zero_b.end(), THINK) == 1);

        const ids_t unopened = ask_rid(3, 10, p_open,
                                       "logit_bias=1:-100,2:-100,3:-100," + std::to_string(open_id) +
                                       ":-100 think_open=" + std::to_string(open_id) +
                                       " think_budget=0 think_end=3");
        CHECK(unopened.size() == 10 && std::count(unopened.begin(), unopened.end(), THINK) == 0);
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
        {"GEN 4 marks=1,x 5,5", 2, "marks=1,x"},
        {"GEN 4 tail=-1 5,5", 2, "tail=-1"},
        {"GEN 4 shared=abc 5,5", 2, "shared=abc"},
        {"GEN 4 temperature=nan 5,5", 2, "temperature=nan"},
        {"GEN 4 top_p=inf 5,5", 2, "top_p=inf"},
        {"GEN 4 top_k=1.5 5,5", 2, "top_k=1.5"},
        {"GEN 4 temperature=inf 5,5", 2, "temperature=inf"},
        {"GEN 4 temperature=-inf 5,5", 2, "temperature=-inf"},
        {"GEN 4 temperature=1e39 5,5", 2, "temperature=1e39 (infinite as a float)"},
        {"GEN 4 min_p=1e400 5,5", 2, "min_p=1e400"},
        {"GEN 4 penalty_freq=nan 5,5", 2, "penalty_freq=nan"},
        {"GEN 4 penalty_present=-inf 5,5", 2, "penalty_present=-inf"},
        {"GEN 4 seed=-1 5,5", 2, "seed=-1"},
        {"GEN 4 seed=+5 5,5", 2, "seed=+5"},
        {"GEN 4 seed=1x 5,5", 2, "seed=1x"},
        {"GEN 4 seed=1.5 5,5", 2, "seed=1.5"},
        {"GEN 4 seed=0x10 5,5", 2, "seed=0x10"},
        {"GEN 4 seed= 5,5", 2, "seed without digits"},
        {"GEN 4 penalty_last_n=-2 5,5", 2, "penalty_last_n=-2"},
        {"GEN 4 penalty_last_n=-99999999999999999999 5,5", 2, "penalty_last_n far below -1"},
        {"GEN 4 think_budget=-99999999999999999999 think_end=3 5,5", 2, "think_budget far below 0"},
        {"GEN 4 penalty_repeat=0 5,5", 2, "penalty_repeat=0"},
        {"GEN 4 penalty_repeat=-1 5,5", 2, "penalty_repeat=-1"},
        {"GEN 4 logit_bias=5 5,5", 2, "logit_bias without a bias"},
        {"GEN 4 logit_bias=" + v + ":1 5,5", 2, "logit_bias outside the vocabulary"},
        {"GEN 4 logit_bias=5:nan 5,5", 2, "logit_bias nan"},
        {"GEN 4 think_end=" + v + " 5,5", 2, "think_end outside the vocabulary"},
        {"GEN 4 think_open=-1 think_end=3 5,5", 2, "think_open=-1"},
        {"GEN 4 think_open=x think_end=3 5,5", 2, "think_open=x"},
        {"GEN 4 think_open=" + v + " think_end=3 5,5", 2, "think_open outside the vocabulary"},
        {"GEN 4 think_budget=x think_end=3 5,5", 2, "think_budget=x"},
        {"GEN 4 think_soft=-1 5,5", 2, "think_soft=-1"},
        {"GEN 4 think_soft=x 5,5", 2, "think_soft=x"},
        {"GEN 4 think_stop=1,x 5,5", 2, "think_stop not ids"},
        {"GEN 4 think_stop=" + v + " 5,5", 2, "think_stop outside the vocabulary"},
        {"GEN 4 think_weak=-5 5,5", 2, "think_weak=-5"},
        {"GEN 4 think_dig=1.5 5,5", 2, "think_dig=1.5"},
        {"GEN 4 logprobs=21 5,5", 2, "logprobs=21"},
        {"GEN 4 foo 5,5", 2, "a field that is not key=value"},
        {"GEN 4 =1 5,5", 2, "an empty key"},
        {"GENI 4 /tmp/pictures.sve 5,5", 2, "GENI on a text-only engine"},
        {"GENI 4 5,5", 0, "GENI without a file"},
        {"GEN 121 5,5,5", 3, "len + max_new + 8 > context"},
        {"GEN 9223372036854775807 5,5,5", 3, "max_new = INT64_MAX (no overflow in the room check)"},
        {"GEN 99999999999999999999999999999 5,5,5", 3, "max_new past int64"},
        {gen_line(1, prompt_of(21, 129)), 129, "a prompt longer than the context"},
    };
    for (const bad & c : cases) {
        const reply r = e.ask(c.line);
        check_refused(r, c.n, c.what);
        if (c.line.rfind("GEN 9223372036854775807 ", 0) == 0) {
            CHECKF(!r.err.empty() && r.err[0].find("room for 117 new tokens") != std::string::npos, "%s",
                   r.err.empty() ? "-" : r.err[0].c_str());
        }
    }
    CHECK(e.be.clears == clears);  // nothing was read or dropped
    // at the limit: accepted
    reply lim = e.ask(gen_line(117, {5, 5, 5}, NO_END));
    CHECK(lim.ok && lim.err.empty() && lim.finish() == "length" && lim.T.size() == 117);
    // and the conversation is as before the refusals... (the limit request replaced it): the first prompt again
    reply b = e.ask(gen_line(8, p, NO_END));
    CHECK(b.T == ref);

    // accepted extremes: a 30-digit seed is taken modulo 2^64; top_k and penalty_last_n past int32 are off and the
    // whole history; a think_budget past int64 is never reached
    const std::string seeded = std::string(NO_END) + " temperature=0.9 seed=";
    reply             s30    = e.ask(gen_line(8, p, seeded + "123456789012345678901234567890"));
    reply             s64    = e.ask(gen_line(8, p, seeded + "14083847773837265618"));
    CHECKF(s30.ok && s30.err.empty() && s30.T.size() == 8 && s30.T == s64.T, "%s / %s", str(s30.T).c_str(),
           str(s64.T).c_str());
    reply tk = e.ask(gen_line(8, p, std::string(NO_END) + " top_k=99999999999999999999"));
    CHECK(tk.ok && tk.err.empty() && tk.T == ref);
    reply pl = e.ask(gen_line(8, p, std::string(NO_END) + " penalty_present=5 penalty_last_n=99999999999999999999"));
    reply pa = e.ask(gen_line(8, p, std::string(NO_END) + " penalty_present=5 penalty_last_n=-1"));
    CHECK(pl.ok && pl.err.empty() && pl.T.size() == 8 && pl.T == pa.T);
    reply tb = e.ask(gen_line(8, p, std::string(NO_END) + " think_budget=99999999999999999999 think_end=3"));
    CHECK(tb.ok && tb.err.empty() && tb.T.size() == 8);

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
// the start's decisions (q4_main): the end set (4.4), Qwen4 or Qwen3.8 (docs/QWEN4MOE_PLAN.md 2.3)

// A JSON reader for the goldens: objects, arrays, strings (every escape), numbers, true, false, null.
std::string read_file(const std::string & path);

// q4_modes: the one-shot greedy run (--ids / --tokens, -n, --dump-logits) on the fake backend
void test_modes() {
    ids_t       got;
    std::string why = q4::parse_id_text(" 5,6\n7\t8 ,, 9\r\n", got);
    CHECKF(why.empty() && got == ids_t({5, 6, 7, 8, 9}), "%s %s", why.c_str(), str(got).c_str());
    for (const char * bad : {"", " , ", "5,x", "5,-1", "5,6a", "2147483648", "99999999999"}) {
        CHECKF(!q4::parse_id_text(bad, got).empty(), "'%s' taken", bad);
    }
    CHECK(q4::parse_id_text("2147483647", got).empty() && got == ids_t({INT32_MAX}));
    {
        const float r[5] = {1.0f, std::nanf(""), 3.0f, 3.0f, -1.0f};
        CHECK(q4::greedy_pick(r, 5) == 2);
        const float n[2] = {-std::numeric_limits<float>::infinity(), std::nanf("")};
        CHECK(q4::greedy_pick(n, 2) == -1);
    }

    fake_backend        be{fake_backend::options()};
    const ids_t         p = prompt_of(61, 11);
    q4::ids_run_options o;
    o.ids       = p;
    o.n_predict = 20;
    o.chunk     = 4;
    const std::filesystem::path dump =
        std::filesystem::temp_directory_path() / ("q4_test_modes_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) +
                                                ".bin");
    o.dump_logits = dump.string();
    const q4::ids_run_result r = q4::run_ids(be, o);
    const ids_t              ref = q4test::fake_greedy(p, V, 20);
    CHECKF(r.out == ref && !r.ended && r.rows == 20, "%s want %s", str(r.out).c_str(), str(ref).c_str());
    CHECK(be.restore_points_held() == 0);
    {
        const std::string b = read_file(dump.string());
        CHECKF(b.size() == 8 + 20 * 4 * (size_t) V, "%zu bytes", b.size());
        if (b.size() == 8 + 20 * 4 * (size_t) V) {
            uint32_t h[2];
            std::memcpy(h, b.data(), 8);
            CHECK(h[0] == V && h[1] == 0);
            ids_t              seq = p;
            std::vector<float> l(V);
            bool               same = true;
            for (size_t k = 0; k < 20; ++k) {
                q4test::fake_logits(q4test::fake_state(seq.data(), seq.size()), V, l.data());
                same = same && std::memcmp(l.data(), b.data() + 8 + k * 4 * V, 4 * V) == 0;
                seq.push_back(ref[k]);
            }
            CHECK(same);
        }
    }
    // an end id ends it (and is written); -n 0 reads the prompt only, one row
    o.end_ids = {ref[5]};
    const q4::ids_run_result e = q4::run_ids(be, o);
    const size_t             at = (size_t) (std::find(ref.begin(), ref.end(), ref[5]) - ref.begin());
    CHECK(e.ended && e.out == head(ref, at + 1) && e.rows == (int64_t) at + 1);
    o.n_predict = 0;
    const q4::ids_run_result z = q4::run_ids(be, o);
    CHECK(z.out.empty() && z.rows == 1 && read_file(dump.string()).size() == 8 + 4 * (size_t) V);
    std::filesystem::remove(dump);
    // refused: an id outside the vocabulary, past the context, an empty prompt, a file that cannot be written
    auto refused = [&](q4::ids_run_options x) {
        try {
            q4::run_ids(be, x);
        } catch (const q4::error &) {
            return true;
        }
        return false;
    };
    q4::ids_run_options x;
    x.ids = {5, (int32_t) V};
    CHECK(refused(x));
    x.ids       = p;
    x.n_predict = 4096;
    CHECK(refused(x));
    x.ids.clear();
    x.n_predict = 4;
    CHECK(refused(x));
    x.ids         = p;
    x.dump_logits = (std::filesystem::temp_directory_path() / "q4-no-such-dir" / "x.bin").string();
    CHECK(refused(x));
    // the sequence is freed every time (a later run still gets one)
    x.dump_logits.clear();
    CHECK(!refused(x));
    // sampled (--temperature and the other sampler flags): the same seed gives the same tokens; top_k = 1 is the
    // greedy pick; a temperature of 0 is refused (a run without --temperature is the greedy one)
    {
        x.n_predict = 12;
        x.end_ids.clear();
        x.sampled        = true;
        x.sp.temperature = 0.9f;
        x.seed           = 12345;
        const q4::ids_run_result a1 = q4::run_ids(be, x);
        const q4::ids_run_result a2 = q4::run_ids(be, x);
        CHECKF(a1.out == a2.out && a1.out.size() == 12, "%s / %s", str(a1.out).c_str(), str(a2.out).c_str());
        CHECK(a1.seed == 12345 && a1.logprob.size() == a1.out.size());
        for (const float lp : a1.logprob) {
            CHECK(lp <= 0.0f && std::isfinite(lp));  // a log-probability: at most 1, never +inf
        }
        x.sp.top_k = 1;  // one token left: the most likely one, whatever the temperature
        const q4::ids_run_result g = q4::run_ids(be, x);
        CHECKF(g.out == head(ref, 12), "%s want %s", str(g.out).c_str(), str(head(ref, 12)).c_str());
        q4::ids_run_options bad = x;
        bad.sp.temperature      = 0.0f;
        CHECK(refused(bad));
        bad.sp.temperature    = 0.5f;
        bad.sp.repeat_penalty = 0.0f;  // the sampler refuses it, naming the setting
        CHECK(refused(bad));
    }
    // --parts-check: the prompt read in one step and in parts (the fake backend is exact in every shape, so the two
    // reads must agree bit for bit and in the tokens after them); the readings it refuses
    {
        q4::parts_check_options pc;
        pc.ids       = prompt_of(62, 24);
        pc.n_predict = 6;
        const q4::parts_check_result a = q4::run_parts_check(be, pc);
        CHECK(a.steps_whole == 1 && a.steps_parts == 8 && a.part == 3);
        CHECKF(a.same_row && a.same_tokens, "row %d tokens %d (diff %g)", (int) a.same_row, (int) a.same_tokens,
               a.max_diff);
        CHECK(a.max_diff == 0.0);
        CHECK(a.tokens == head(q4test::fake_greedy(pc.ids, V, 6), 6));
        pc.parts = 5;  // 5 parts of 5, the last one short
        const q4::parts_check_result b = q4::run_parts_check(be, pc);
        CHECK(b.steps_parts == 5 && b.part == 5 && b.same_row && b.same_tokens);
        auto pc_refused = [&](q4::parts_check_options x) {
            try {
                q4::run_parts_check(be, x);
            } catch (const q4::error &) {
                return true;
            }
            return false;
        };
        pc.ids = {5};
        CHECK(pc_refused(pc));
        pc.ids   = prompt_of(63, 4);
        pc.parts = 4;  // one part of the whole prompt: no comparison
        CHECK(pc_refused(pc));
        pc.parts = 0;
        pc.n_predict = 4096;
        CHECK(pc_refused(pc));
        // a non-finite row is refused, also with -n 0: nothing is picked from it, and two NaN bit patterns would
        // otherwise compare equal and pass the check as "the same bit for bit" (as run_ids refuses the same row)
        {
            const int64_t keep = be.nan_at;
            pc.ids             = prompt_of(62, 24);
            pc.n_predict       = 0;
            be.nan_at          = (int64_t) pc.ids.size();
            CHECK(pc_refused(pc));
            be.nan_at = keep;
        }
    }
}

// PROTOCOL.md 3.2 starts=: the answer opens with one of the sequences (the server's openings_left rule): the greedy
// pick among the next tokens of those still matched; free once one is written whole or none matches
ids_t starts_greedy(ids_t seq, size_t n, const std::vector<ids_t> & starts) {
    ids_t              out;
    std::vector<float> l(V);
    bool               on = !starts.empty();
    for (size_t k = 0; k < n; ++k) {
        q4test::fake_logits(q4test::fake_state(seq.data(), seq.size()), V, l.data());
        for (const auto & b : no_end()) {
            l[(size_t) b.first] += b.second;
        }
        std::set<int32_t> allowed;
        for (const ids_t & q : starts) {
            if (!on) {
                break;
            }
            if (q.size() >= out.size() && std::equal(out.begin(), out.end(), q.begin())) {
                if (q.size() == out.size()) {
                    on = false;
                } else {
                    allowed.insert(q[out.size()]);
                }
            }
        }
        on = on && !allowed.empty();
        int32_t best = -1;
        for (uint32_t i = 0; i < V; ++i) {
            if ((!on || allowed.count((int32_t) i)) && (best < 0 || l[i] > l[(size_t) best])) {
                best = (int32_t) i;
            }
        }
        out.push_back(best);
        seq.push_back(best);
    }
    return out;
}

void test_starts() {
    engine e;
    bool   seen = false;
    for (const std::string & l : e.start) {
        seen = seen || (" " + l + " ").find(" starts=1 ") != std::string::npos;
    }
    CHECK(seen);
    const ids_t free_ref = q4test::fake_greedy(prompt_of(51, 9), V, 12, no_end());
    struct one_case {
        const char *       keys;
        std::vector<ids_t> starts;
    };
    const ids_t   p = prompt_of(51, 9);
    const int32_t g = free_ref[0];  // the free answer's first token
    const int32_t x = g == 40 ? 41 : 40, y = g == 50 ? 51 : 50;
    const std::vector<one_case> cases = {
        {"", {}},
        {"starts=40,41,42", {{40, 41, 42}}},
        {"starts=40;50,51;60", {{40}, {50, 51}, {60}}},       // the greedy pick among 40, 50 and 60
        {"starts=40,41;40,42,43;40", {{40, 41}, {40, 42, 43}, {40}}},  // 40 is written whole at once: free after it
        {"starts=40,41,42;40,41,43,44", {{40, 41, 42}, {40, 41, 43, 44}}},
    };
    for (const one_case & c : cases) {
        const std::string keys = std::string(NO_END) + (*c.keys ? std::string(" ") + c.keys : std::string());
        reply             r    = e.ask(gen_line(12, p, keys));
        check_answer(r, p.size(), 12, {END_A, END_B}, c.keys);
        const ids_t want = starts_greedy(p, 12, c.starts);
        CHECKF(r.T == want, "%s: %s, want %s", c.keys, str(r.T).c_str(), str(want).c_str());
        bool opens = c.starts.empty();
        for (const ids_t & q : c.starts) {
            opens = opens || (r.T.size() >= q.size() && std::equal(q.begin(), q.end(), r.T.begin()));
        }
        CHECKF(opens, "%s: %s opens with none", c.keys, str(r.T).c_str());
    }
    CHECK(starts_greedy(p, 12, {}) == free_ref);
    // the free answer's own first token: nothing changes; another: it opens with it
    reply same = e.ask(gen_line(12, p, std::string(NO_END) + " starts=" + std::to_string(g)));
    CHECK(same.ok && same.T == free_ref);
    reply other = e.ask(gen_line(12, p, std::string(NO_END) + " starts=" + std::to_string(x) + "," + std::to_string(y)));
    CHECK(other.ok && other.T.size() == 12 && other.T[0] == x && other.T[1] == y);
    // with logprobs, the LP lines follow the masked row (the picked token's logprob is finite)
    reply lp = e.ask(gen_line(4, p, std::string(NO_END) + " logprobs=2 starts=40,41"));
    check_answer(lp, p.size(), 4, {END_A, END_B}, "starts + logprobs");
    CHECK(lp.T.size() == 4 && lp.T[0] == 40 && lp.T[1] == 41 && lp.lp.size() == 4);
    if (lp.lp.size() == 4) {
        CHECKF(words(lp.lp[0]).size() >= 3 && words(lp.lp[0])[2] != "-9999", "%s", lp.lp[0].c_str());
    }
    // refused: not ids, an empty sequence, an id outside the vocabulary
    for (const char * bad : {"starts=1,x", "starts=;5", "starts=5;", "starts=96", "starts=-1"}) {
        reply r = e.ask(gen_line(4, p, std::string(NO_END) + " " + bad));
        check_refused(r, (int64_t) p.size(), bad);
    }
}

// PROTOCOL.md 1.6 and 7.5: INFO watchdog_s and kv_cap, STAT kv_used and kv_cap, the watchdog's line (issue #29)
// once for a request that makes no progress, never between requests
std::map<std::string, std::string> keys_of(const std::string & line) {
    std::map<std::string, std::string> k;
    const auto                         w = words(line);
    for (size_t i = 1; i < w.size(); ++i) {
        const size_t eq = w[i].find('=');
        if (eq != std::string::npos) {
            k[w[i].substr(0, eq)] = w[i].substr(eq + 1);
        }
    }
    return k;
}

void test_watchdog() {
    {
        engine                             e;  // off by default
        std::map<std::string, std::string> info;
        for (const std::string & l : e.start) {
            for (const auto & kv : keys_of(l)) {
                info[kv.first] = kv.second;
            }
        }
        CHECKF(info["watchdog_s"] == "0", "watchdog_s=%s", info["watchdog_s"].c_str());
        CHECKF(info["kv_cap"] == "0.016", "kv_cap=%s", info["kv_cap"].c_str());  // (8 + 4096 * 4) bytes
        const ids_t p = prompt_of(41, 12);
        reply       r = e.ask(gen_line(16, p, NO_END));
        check_answer(r, p.size(), 16, {END_A, END_B}, "watchdog off");
        CHECK(r.stat.size() == 2);
        for (const std::string & st : r.stat) {
            auto k = keys_of(st);
            CHECKF(k.count("tok_s") && k.count("ms_tok") && k.count("kv_used") && k["kv_cap"] == "0.016", "%s",
                   st.c_str());
            CHECKF(k.count("kv_used") && std::stod(k["kv_used"]) >= 0.0, "%s", st.c_str());
        }
    }
    struct hangs {
        std::mutex               m;
        std::vector<std::string> lines;
        size_t size() {
            std::lock_guard<std::mutex> lk(m);
            return lines.size();
        }
    };
    auto   h = std::make_shared<hangs>();
    engine e(fake_backend::options(), [h](q4::serve_options & o) {
        o.watchdog_s = 0.25;
        o.on_hang    = [h](const std::string & l) {
            std::lock_guard<std::mutex> lk(h->m);
            h->lines.push_back(l);
        };
    });
    bool seen = false;
    for (const std::string & l : e.start) {
        seen = seen || keys_of(l)["watchdog_s"] == "0.25";
    }
    CHECK(seen);
    const ids_t p = prompt_of(42, 10);
    reply       r = e.ask(gen_line(12, p, NO_END));  // steps faster than the limit: no line
    check_answer(r, p.size(), 12, {END_A, END_B}, "watchdog, quick");
    std::this_thread::sleep_for(std::chrono::milliseconds(700));  // idle between requests: no line
    CHECKF(h->size() == 0, "%zu watchdog lines", h->size());
    // steps slower than the limit but each writing a T line in time: no line
    e.step_ms = 100;
    hold_after(e, p.size(), 2);
    e.g.release_forever();
    r = e.ask(gen_line(6, p, NO_END));
    check_answer(r, p.size(), 6, {END_A, END_B}, "watchdog, slow steps");
    CHECKF(h->size() == 0, "%zu watchdog lines", h->size());
    // a step held for 3 limits: one line, naming the request and issue #29; the request then ends as usual
    e.step_ms = 0;
    gate held;
    held.close();
    e.be.on_step = [&held, &p](int32_t, int64_t len, int64_t) {
        if (len == (int64_t) p.size() + 3) {
            held.pass();
        }
    };
    e.send(gen_line(8, p, NO_END));
    CHECK(held.wait_held());
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    held.release();
    r = e.collect();
    check_answer(r, p.size(), 8, {END_A, END_B}, "watchdog, held");
    CHECKF(h->size() == 1, "%zu watchdog lines", h->size());
    if (h->size() == 1) {
        const std::string & l = h->lines[0];
        CHECKF(l.find("issue #29") != std::string::npos && l.find("request 3 ") != std::string::npos &&
                   l.rfind("maya-core: ", 0) == 0,
               "%s", l.c_str());
    }
    e.be.on_step = nullptr;
}

struct jv {
    enum kind_t { j_null, j_bool, j_num, j_str, j_arr, j_obj } kind = j_null;
    bool                     b   = false;
    double                   num = 0.0;
    std::string              s;
    std::vector<jv>          items;  // an array's values, an object's values
    std::vector<std::string> keys;   // an object's keys

    const jv * get(const std::string & k) const {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) {
                return &items[i];
            }
        }
        return nullptr;
    }
};

struct json_reader {
    const std::string & t;
    size_t              p = 0;

    [[noreturn]] void fail(const char * what) const {
        throw std::runtime_error(std::string("json: ") + what + " at byte " + std::to_string(p));
    }
    void ws() {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\n' || t[p] == '\r')) {
            ++p;
        }
    }
    bool eat(char c) {
        ws();
        if (p < t.size() && t[p] == c) {
            ++p;
            return true;
        }
        return false;
    }
    static void utf8(std::string & o, uint32_t c) {
        if (c < 0x80) {
            o += (char) c;
        } else if (c < 0x800) {
            o += (char) (0xC0 | (c >> 6));
            o += (char) (0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            o += (char) (0xE0 | (c >> 12));
            o += (char) (0x80 | ((c >> 6) & 0x3F));
            o += (char) (0x80 | (c & 0x3F));
        } else {
            o += (char) (0xF0 | (c >> 18));
            o += (char) (0x80 | ((c >> 12) & 0x3F));
            o += (char) (0x80 | ((c >> 6) & 0x3F));
            o += (char) (0x80 | (c & 0x3F));
        }
    }
    uint32_t hex4() {
        if (p + 4 > t.size()) {
            fail("a short \\u escape");
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = t[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= (uint32_t) (c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= (uint32_t) (c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= (uint32_t) (c - 'A' + 10);
            } else {
                fail("a \\u escape that is not hexadecimal");
            }
        }
        return v;
    }
    std::string str() {
        if (!eat('"')) {
            fail("a string is needed");
        }
        std::string o;
        for (;;) {
            if (p >= t.size()) {
                fail("a string without its end");
            }
            const char c = t[p++];
            if (c == '"') {
                return o;
            }
            if (c != '\\') {
                o += c;
                continue;
            }
            if (p >= t.size()) {
                fail("an escape without its letter");
            }
            switch (t[p++]) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    uint32_t c1 = hex4();
                    if (c1 >= 0xD800 && c1 < 0xDC00) {
                        if (p + 2 > t.size() || t[p] != '\\' || t[p + 1] != 'u') {
                            fail("a lone surrogate");
                        }
                        p += 2;
                        const uint32_t c2 = hex4();
                        if (c2 < 0xDC00 || c2 >= 0xE000) {
                            fail("a lone surrogate");
                        }
                        c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                    }
                    utf8(o, c1);
                    break;
                }
                default: fail("an unknown escape");
            }
        }
    }
    jv value() {
        ws();
        if (p >= t.size()) {
            fail("a value is needed");
        }
        jv v;
        if (t[p] == '{') {
            ++p;
            v.kind = jv::j_obj;
            if (eat('}')) {
                return v;
            }
            do {
                v.keys.push_back(str());
                if (!eat(':')) {
                    fail("':' is needed");
                }
                v.items.push_back(value());
            } while (eat(','));
            if (!eat('}')) {
                fail("'}' is needed");
            }
        } else if (t[p] == '[') {
            ++p;
            v.kind = jv::j_arr;
            if (eat(']')) {
                return v;
            }
            do {
                v.items.push_back(value());
            } while (eat(','));
            if (!eat(']')) {
                fail("']' is needed");
            }
        } else if (t[p] == '"') {
            v.kind = jv::j_str;
            v.s    = str();
        } else if (t.compare(p, 4, "true") == 0) {
            p += 4;
            v.kind = jv::j_bool;
            v.b    = true;
        } else if (t.compare(p, 5, "false") == 0) {
            p += 5;
            v.kind = jv::j_bool;
        } else if (t.compare(p, 4, "null") == 0) {
            p += 4;
        } else {
            const char * b = t.c_str() + p;
            char *       e = nullptr;
            v.num          = std::strtod(b, &e);
            if (e == b) {
                fail("a value is needed");
            }
            p += (size_t) (e - b);
            v.kind = jv::j_num;
        }
        return v;
    }
};

jv parse_json(const std::string & text) {
    json_reader r{text};
    jv          v = r.value();
    r.ws();
    if (r.p != text.size()) {
        r.fail("text after the value");
    }
    return v;
}

std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return std::string();
    }
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

q4::vocab_facts::id_key * id_key_of(q4::vocab_facts & v, const std::string & key) {
    const std::pair<const char *, q4::vocab_facts::id_key *> keys[] = {
        {"tokenizer.ggml.eos_token_id", &v.eos},         {"tokenizer.ggml.eot_token_id", &v.eot},
        {"tokenizer.ggml.eom_token_id", &v.eom},         {"tokenizer.ggml.fim_pad_token_id", &v.fim_pad},
        {"tokenizer.ggml.fim_rep_token_id", &v.fim_rep}, {"tokenizer.ggml.fim_sep_token_id", &v.fim_sep},
    };
    for (const auto & k : keys) {
        if (key == k.first) {
            return k.second;
        }
    }
    return nullptr;
}

void test_end_set() {
    // 1. llama.cpp's own answers (llama_vocab_is_eog over every id, tests/maya-core/eog_goldens.json) for the tiny
    //    GGUFs and variants of their vocabulary: q4::default_end_ids over the same facts gives the same set
    const std::string gpath = "tests/maya-core/eog_goldens.json";
    const std::string text  = read_file(gpath);
    CHECKF(!text.empty(), "%s is missing", gpath.c_str());
    jv root;
    try {
        root = parse_json(text);
    } catch (const std::exception & e) {
        CHECKF(false, "%s: %s", gpath.c_str(), e.what());
    }
    const jv * cases = root.get("cases");
    CHECK(cases != nullptr && cases->kind == jv::j_arr && cases->items.size() >= 20);
    CHECK(root.get("command") != nullptr && root.get("llama_cpp") != nullptr);
    std::map<std::string, q4::vocab_facts> files;
    int                                    compared = 0, absent = 0;
    const std::vector<jv>                  none;
    for (const jv & c : cases ? cases->items : none) {
        const jv * name = c.get("name");
        const jv * file = c.get("file");
        const jv * eog  = c.get("eog");
        const jv * nv   = c.get("n_vocab");
        CHECK(name && file && eog && nv);
        if (!name || !file || !eog || !nv) {
            continue;
        }
        const std::string & n = name->s;
        std::error_code     ec;
        if (!std::filesystem::exists(file->s, ec)) {
            ++absent;
            continue;
        }
        if (!files.count(file->s)) {
            std::vector<std::string> notes;
            files[file->s] = q4::vocab_facts_of(*q4::gguf_model_file::open(file->s), &notes);
            CHECKF(notes.empty(), "%s: %s", file->s.c_str(), notes.empty() ? "" : notes[0].c_str());
        }
        q4::vocab_facts v = files[file->s];
        if (const jv * rm = c.get("remove")) {
            for (const jv & k : rm->items) {
                q4::vocab_facts::id_key * ik = id_key_of(v, k.s);
                CHECKF(ik != nullptr, "%s: remove %s", n.c_str(), k.s.c_str());
                if (ik) {
                    *ik = q4::vocab_facts::id_key();
                }
            }
        }
        if (const jv * su = c.get("set_u32")) {
            for (size_t i = 0; i < su->keys.size(); ++i) {
                q4::vocab_facts::id_key * ik = id_key_of(v, su->keys[i]);
                CHECKF(ik != nullptr, "%s: set_u32 %s", n.c_str(), su->keys[i].c_str());
                if (ik) {
                    ik->present = true;
                    ik->value   = (uint64_t) su->items[i].num;
                }
            }
        }
        if (const jv * ss = c.get("set_str")) {
            for (size_t i = 0; i < ss->keys.size(); ++i) {
                if (ss->keys[i] == "tokenizer.ggml.model") {
                    v.model = ss->items[i].s;
                } else if (ss->keys[i] == "tokenizer.ggml.pre") {
                    v.pre = ss->items[i].s;
                } else {
                    CHECKF(false, "%s: set_str %s", n.c_str(), ss->keys[i].c_str());
                }
            }
        }
        if (const jv * tx = c.get("texts")) {
            for (const jv & it : tx->items) {
                const double id = it.items.size() == 2 ? it.items[0].num : -1.0;
                const bool   ok = id >= 0.0 && id < (double) v.tokens.size();
                CHECKF(ok, "%s: a text outside the vocabulary", n.c_str());
                if (ok) {
                    v.tokens[(size_t) id] = it.items[1].s;
                }
            }
        }
        CHECKF((double) v.tokens.size() == nv->num, "%s: %zu tokens, llama.cpp read %g", n.c_str(), v.tokens.size(),
               nv->num);
        std::vector<int32_t> want;
        for (const jv & x : eog->items) {
            want.push_back((int32_t) x.num);
        }
        std::vector<std::string> notes;
        const std::vector<int32_t> got = q4::default_end_ids(v, &notes);
        CHECKF(got == want, "%s: %s, llama.cpp: %s", n.c_str(), str(got).c_str(), str(want).c_str());
        if (n == "fim-keys-outside" || n == "eos-outside") {
            CHECKF(!notes.empty(), "%s: no note for a key outside the vocabulary", n.c_str());
        }
        ++compared;
    }
    std::printf("end set: %d of llama.cpp's cases compared, %d skipped (their file is absent)\n", compared, absent);

    // 2. what the goldens do not reach (a vocabulary of 40 plain texts, the gpt2 model: its default eos is 11)
    q4::vocab_facts u;
    u.model = "gpt2";
    u.pre   = "qwen4";
    for (int i = 0; i < 40; ++i) {
        u.tokens.push_back("t" + std::to_string(i));
    }
    CHECK(q4::default_end_ids(u) == std::vector<int32_t>{11});
    {  // two texts for one FIM role: llama.cpp takes one by its hash order, the engine the lowest id, with a note
        q4::vocab_facts w = u;
        w.tokens[30]      = "<|fim_pad|>";
        w.tokens[20]      = "<PAD>";
        std::vector<std::string> notes;
        CHECK(q4::default_end_ids(w, &notes) == (std::vector<int32_t>{11, 20}));
        CHECKF(notes.size() == 1 && notes[0].find("fim_pad") != std::string::npos, "%zu notes", notes.size());
    }
    for (const char * m : {"no_vocab", "none"}) {  // no vocabulary: no end id, whatever the keys and texts say
        q4::vocab_facts w = u;
        w.model           = m;
        w.eos             = {true, 5};
        w.tokens[6]       = "<|im_end|>";
        CHECK(q4::default_end_ids(w).empty());
    }
    {  // a tokenizer model llama.cpp does not know: no default eos, a note; keys and texts still count
        q4::vocab_facts w = u;
        w.model           = "sentencepiece";
        w.eot             = {true, 7};
        std::vector<std::string> notes;
        CHECK(q4::default_end_ids(w, &notes) == std::vector<int32_t>{7});
        CHECK(notes.size() == 1 && notes[0].find("sentencepiece") != std::string::npos);
    }
    {  // the default eos outside a small vocabulary: none; a text given twice: its later id, a note
        q4::vocab_facts w;
        w.model  = "gpt2";
        w.tokens = {"a", "<|im_end|>", "b", "<|im_end|>"};
        std::vector<std::string> notes;
        CHECK(q4::default_end_ids(w, &notes) == std::vector<int32_t>{3});
        CHECK(notes.size() == 1);
    }
}

void test_qwen4_signal() {
    using q4::qwen4_signal;
    // Qwen3.8's (serve/chat_template.jinja): '<think>\n\n</think>\n\n' as one literal, no tool turn
    const std::string q38 = read_file("serve/chat_template.jinja");
    if (!q38.empty()) {
        CHECK(!q4::template_compact_think(q38) && !q4::template_tool_turn(q38));
        CHECK(q4::qwen4_decide("qwen35", q38, 48) == qwen4_signal::none);
        CHECK(q4::qwen4_decide("", q38, 48) == qwen4_signal::none);
        CHECK(q4::qwen4_decide("qwen35", q38, 40) == qwen4_signal::trunk);
        CHECK(q4::qwen4_decide("qwen4", q38, 48) == qwen4_signal::pre);
    }

    // made-up templates
    const std::string qwen3 = R"({%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}
{%- endif %})";
    const std::string qwq   = R"({%- set content = message.content.split('</think>')[-1] %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %})";
    const std::string split = R"({%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{{- '<think>' -}}
{%- if not enable_thinking %}{{- '</think>' -}}{%- endif %}{%- endif %})";
    const std::string dq    = R"({%- if add_generation_prompt %}{{ "<think>" }}{% if x %}{{ "</think>" }}{% endif %}
{%- endif %})";
    const std::string joined =
        "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think></think>' }}{% endif %}";
    const std::string before = R"({{- '<think>' }}{{- '</think>' }}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %})";
    const std::string none   = "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
    CHECK(!q4::template_compact_think(qwen3) && !q4::template_compact_think(qwq));
    CHECK(q4::template_compact_think(split) && q4::template_compact_think(dq) && q4::template_compact_think(joined));
    CHECK(!q4::template_compact_think(before) && !q4::template_compact_think(none));
    CHECK(!q4::template_compact_think("{{ '</think>' }}{{ 'think' }}"));  // (no "<think>": no reasoning)

    CHECK(q4::template_tool_turn("{{- '<|im_start|>tool\\n' }}"));
    CHECK(q4::template_tool_turn("{{- '<|im_start|>tool' }}"));
    CHECK(q4::template_tool_turn("x<|im_start|>tool"));
    CHECK(!q4::template_tool_turn("{{- '<|im_start|>tool_response\\n' }}"));
    CHECK(!q4::template_tool_turn("{{- '<|im_start|>tools' }}{{- '<|im_start|>tool2' }}"));
    CHECK(q4::template_tool_turn("{{- '<|im_start|>tool_response\\n' }}{{- '<|im_start|>tool\\n' }}"));
    CHECK(!q4::template_tool_turn(qwen3) && !q4::template_tool_turn(""));

    // the order: pre, the thinking text, the tool turn, the trunk
    const std::string tool = "{{- '<|im_start|>tool\\n' }}";
    CHECK(q4::qwen4_decide("qwen4", qwen3, 48) == qwen4_signal::pre);
    CHECK(q4::qwen4_decide("qwen35", split + tool, 40) == qwen4_signal::template_think);
    CHECK(q4::qwen4_decide("qwen35", qwen3 + tool, 40) == qwen4_signal::template_tool);
    CHECK(q4::qwen4_decide("qwen35", qwen3, 40) == qwen4_signal::trunk);
    CHECK(q4::qwen4_decide("qwen35", qwen3, 0) == qwen4_signal::trunk);
    CHECK(q4::qwen4_decide("qwen35", qwen3, 48) == qwen4_signal::none);
    CHECK(q4::qwen4_decide("qwen35", "", 48) == qwen4_signal::none);
    for (qwen4_signal s : {qwen4_signal::pre, qwen4_signal::template_think, qwen4_signal::template_tool,
                           qwen4_signal::trunk}) {
        CHECK(q4::qwen4_signal_text(s, 40).rfind("decided by ", 0) == 0);
    }
    CHECK(q4::qwen4_signal_text(qwen4_signal::trunk, 40).find("40") != std::string::npos);
    CHECK(q4::qwen4_signal_text(qwen4_signal::none, 48).find("48") != std::string::npos);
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
    std::string tmpl;
    CHECK(m->file().get("tokenizer.chat_template", tmpl));
    CHECK(q4::template_compact_think(tmpl) && q4::template_tool_turn(tmpl));
    CHECK(q4::qwen4_decide("qwen35", tmpl, 48) == q4::qwen4_signal::template_think);
    CHECK(q4::qwen4_decide("qwen4", tmpl, 48) == q4::qwen4_signal::pre);
    // the end set as q4_main makes it (llama.cpp's, 4.4)
    std::vector<std::string>   notes;
    const std::vector<int32_t> ends = q4::default_end_ids(q4::vocab_facts_of(m->file(), &notes), &notes);
    CHECKF(ends == (std::vector<int32_t>{556, 558, 575, 576, 577}) && notes.empty(), "the end set %s",
           str(ends).c_str());
    // the prompt: ordinary ids of the tiny vocabulary; the end ids banned as the contract test does
    ids_t p;
    for (int i = 0; i < 31; ++i) {
        p.push_back((int32_t) (32 + (7 * i) % 500));
    }
    std::string bans = "logit_bias=";
    for (size_t i = 0; i < ends.size(); ++i) {
        bans += (i ? "," : "") + std::to_string(ends[i]) + ":-100";
    }

    // the reference: greedy over ref_engine's logits, token by token
    q4::ref_options ro;
    ro.n_threads = 2;
    q4::ref_engine      ref(*m, ro);
    const int32_t       s0 = ref.seq_new();
    q4::sampler         smp((int32_t) vocab);
    q4::sampling_params sp;
    for (int32_t id : ends) {
        sp.logit_bias.emplace_back(id, -100.0f);
    }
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
        so.end_ids       = ends;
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
    // a point says what it holds (the uncuttable part: the same size at any length), as memory() does
    CHECK(ar.snaps.size() == 2 && ar.snaps[0].bytes > 0 && ar.snaps[1].bytes == ar.snaps[0].bytes &&
          be->memory().restore_points == ar.snaps[0].bytes + ar.snaps[1].bytes);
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

    // the default step_batch skips an entry with no logits to write, as its contract says (a caller with nothing to
    // read: nothing appended, no throw)
    {
        q4::cpu_backend_options c3;
        c3.n_threads = 1;
        c3.n_ctx     = 64;
        c3.n_seq_max = 1;
        std::unique_ptr<q4::backend> be3 = q4::make_cpu_backend(*m, c3);
        const int32_t                q3  = be3->seq_new();
        std::vector<float>           row;
        std::vector<q4::step_input>  two(2);
        two[0].seq        = q3;
        two[0].token      = 40;
        two[0].logits_out = &row;
        two[1].seq        = q3;
        two[1].token      = 41;
        two[1].logits_out = nullptr;
        be3->step_batch(two);
        CHECKF(be3->seq_len(q3) == 1 && row.size() == (size_t) vocab, "a skipped entry was appended: %lld, %zu logits",
               (long long) be3->seq_len(q3), row.size());
        std::vector<q4::step_input> none(1);
        none[0].seq   = q3;
        none[0].token = 42;
        be3->step_batch(none);
        CHECK(be3->seq_len(q3) == 1);
    }

    // several conversations on the CPU backend itself: two at once write what they write alone (the same bits)
    {
        q4::cpu_backend_options c2;
        c2.n_threads = 2;
        c2.n_ctx     = 1024;
        c2.n_seq_max = 2;
        std::unique_ptr<q4::backend> be2 = q4::make_cpu_backend(*m, c2);
        // the reference answers of the second prompt
        ids_t p2;
        for (int i = 0; i < 27; ++i) {
            p2.push_back((int32_t) (32 + (11 * i) % 500));
        }
        const int32_t      s2 = ref.seq_new();
        q4::sampler        smp2((int32_t) vocab);
        smp2.reset(sp, 2);
        std::vector<float> l2 = ref.forward_tokens(s2, p2);
        ids_t              want2;
        for (int i = 0; i < 20; ++i) {
            const int32_t t = smp2.sample(l2.data());
            want2.push_back(t);
            l2 = ref.forward_tokens(s2, {t});
        }

        q4test::pipe_in pin2;
        pipe_out        pout2, plog2;
        std::istream    in2(&pin2);
        std::ostream    out2(&pout2), log2(&plog2);
        q4::serve_options so2;
        so2.end_ids      = ends;
        so2.n_ctx        = 1024;
        so2.parallel     = 2;
        q4::serve_session sess(*be2, so2, in2, out2, log2);
        int               rc2 = -1;
        std::thread       th2([&] { rc2 = sess.run(); });
        pipe_out::line    ln2;
        std::string       ready;
        while (pout2.next(ln2, 60.0)) {
            if (ln2.text.rfind("READY", 0) == 0) {
                ready = ln2.text;
                break;
            }
        }
        CHECKF(ready == "READY 1024 stop pause multi=2", "cpu parallel: %s", ready.c_str());
        pin2.write("GEN 20 " + bans + " rid=1 " + str(p) + "\n");
        pin2.write("GEN 20 " + bans + " rid=2 " + str(p2) + "\n");
        std::map<int64_t, reply> got;
        int                      dones = 0;
        while (dones < 2 && pout2.next(ln2, 300.0)) {
            const auto w = words(ln2.text);
            if (w.size() < 3 || !digits(w[1])) {
                continue;  // (STAT is the engine's, untagged)
            }
            reply & r = got[std::stoll(w[1])];
            if (w[0] == "T" && w.size() == 3) {
                r.T.push_back((int32_t) std::stol(w[2]));
            } else if (w[0] == "PP") {
                r.pp.push_back(ln2.text);
            } else if (w[0] == "ERR") {
                r.err.push_back(ln2.text);
            } else if (w[0] == "DONE") {
                r.done = std::vector<std::string>(w.begin() + 2, w.end());
                r.ok   = true;
                ++dones;
            }
        }
        CHECK(dones == 2);
        CHECKF(got[1].T == head(want, 20), "cpu parallel rid 1: %s vs %s", str(got[1].T).c_str(),
               str(head(want, 20)).c_str());
        CHECKF(got[2].T == head(want2, 20), "cpu parallel rid 2: %s vs %s", str(got[2].T).c_str(),
               str(head(want2, 20)).c_str());
        CHECK(got[1].err.empty() && got[2].err.empty());
        CHECK(got[1].ok && got[1].done.size() == 10 && got[2].ok && got[2].done.size() == 10);
        pin2.write("QUIT\n");
        th2.join();
        CHECK(rc2 == 0);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// several conversations (--parallel: READY's multi=, GEN rid=, the tagged lines, the batched step)

// One conversation's reply lines, from the tagged stream.
struct mreply {
    ids_t                    T;
    std::vector<std::string> pp, lp, dp, err, order;
    std::vector<std::string> done;  // the DONE's ten fields (after its rid)
    bool                     ok = false;

    int64_t     generated() const { return done.size() == 10 ? std::stoll(done[0]) : -1; }
    int64_t     prompt() const { return done.size() == 10 ? std::stoll(done[1]) : -1; }
    std::string finish() const { return done.size() == 10 ? done[4] : std::string("?"); }
    int64_t     reused() const { return done.size() == 10 ? std::stoll(done[7]) : -1; }
};

struct mlines {
    std::map<int64_t, mreply>                    by;     // by rid
    std::vector<std::string>                     stat;   // STAT, untagged
    std::vector<std::string>                     other;  // untagged lines, and tagged ones of no request
    std::vector<std::pair<int64_t, std::string>> order;  // (rid, keyword) in arrival order
    int                                          dones = 0;
};

// The lines of `want_dones` requests (T / LP / PP / ERR / DONE tagged with their rid; STAT untagged).
mlines collect_multi(engine & e, int want_dones, double timeout = 20.0) {
    mlines          m;
    pipe_out::line  l;
    while (m.dones < want_dones && e.pout.next(l, timeout)) {
        const auto        w = words(l.text);
        const std::string h = w.empty() ? std::string() : w[0];
        if (h == "STAT") {
            m.stat.push_back(l.text);
            continue;
        }
        if ((h != "T" && h != "LP" && h != "PP" && h != "DP" && h != "ERR" && h != "DONE") || w.size() < 2 || !digits(w[1])) {
            m.other.push_back(l.text);
            continue;
        }
        const int64_t rid = std::stoll(w[1]);
        mreply &      r   = m.by[rid];
        m.order.emplace_back(rid, h);
        r.order.push_back(h);
        if (h == "T" && w.size() == 3) {
            r.T.push_back((int32_t) std::stol(w[2]));
        } else if (h == "PP") {
            r.pp.push_back(l.text);
        } else if (h == "DP") {
            r.dp.push_back(l.text);
        } else if (h == "LP") {
            r.lp.push_back(l.text);
        } else if (h == "ERR") {
            r.err.push_back(l.text);
        } else if (h == "DONE") {
            r.done = std::vector<std::string>(w.begin() + 2, w.end());
            r.ok   = true;
            ++m.dones;
        }
    }
    return m;
}

// PROTOCOL.md 4.1-4.8 for one conversation of a multi run
void check_multi(const mreply & r, size_t n_ids, int64_t max_new, const std::string & what) {
    CHECKF(r.ok, "%s: no DONE", what.c_str());
    if (!r.ok) {
        return;
    }
    CHECKF(r.done.size() == 10, "%s: DONE has %zu fields", what.c_str(), r.done.size());
    CHECKF(r.generated() == (int64_t) r.T.size(), "%s: generated %lld, %zu T lines", what.c_str(),
           (long long) r.generated(), r.T.size());
    CHECKF(r.prompt() == (int64_t) n_ids, "%s: prompt_tokens %lld of %zu", what.c_str(), (long long) r.prompt(), n_ids);
    CHECKF(r.err.empty(), "%s: ERR %s", what.c_str(), r.err.empty() ? "" : r.err[0].c_str());
    const std::string f = r.finish();
    CHECKF(f == "stop" || f == "length" || f == "cancel", "%s: finish %s", what.c_str(), f.c_str());
    if (f == "length") {
        CHECKF(r.generated() == max_new, "%s: length after %lld", what.c_str(), (long long) r.generated());
    } else if (f == "stop") {
        CHECKF(!r.T.empty() && (r.T.back() == END_A || r.T.back() == END_B), "%s: stop without the end id last",
               what.c_str());
    }
    CHECKF(r.reused() >= 0 && r.reused() < (int64_t) n_ids, "%s: reused %lld", what.c_str(), (long long) r.reused());
    if (!r.T.empty()) {
        CHECKF(!r.pp.empty(), "%s: no PP line", what.c_str());
        const auto w = words(r.pp.back());
        CHECKF(w.size() >= 7 && std::stoll(w[2]) == std::stoll(w[3]), "%s: last PP %s", what.c_str(),
               r.pp.back().c_str());
    }
}

ids_t alone(engine & e, const ids_t & p, int64_t max_new, const std::string & keys = NO_END) {
    reply r = e.ask(gen_line(max_new, p, keys));
    check_answer(r, p.size(), max_new, {END_A, END_B}, "alone");
    return r.T;
}

void test_parallel() {
    // READY: multi=<n>; --parallel above what the backend holds refuses the start
    {
        engine e(fake_backend::options(), [](q4::serve_options & o) { o.parallel = 2; });
        CHECKF(e.ready == "READY 4096 stop pause multi=2", "READY %s", e.ready.c_str());
        bool said = false;
        for (const auto & l : e.plog.all()) {
            said = said || l.text.find("2 conversations at once (--parallel)") != std::string::npos;
        }
        CHECK(said);
    }
    // No loaded head or lookup: INFO must not promise drafts.
    {
        fake_backend be;
        q4::serve_options o;
        o.parallel     = 2;
        o.spec         = "mtp";
        o.mtp          = true;
        o.draft.mtp    = true;
        const auto lines = q4::serve_info_lines(be, o);
        bool found_info = false;
        for (const auto & line : lines) {
            if (line.find("spec=none mtp=0 lookup=0") != std::string::npos) {
                found_info = true;
                CHECK(line.find("spec_min_p=") == std::string::npos);
            }
        }
        CHECKF(found_info, "unavailable MTP must emit spec=none mtp=0 lookup=0");
    }
    // Separate draft sources and histories, with both rollback implementations and a mixed plain request.
    for (int window : {0, 4, 8}) {
        fake_backend::options bo;
        bo.mtp = true;
        bo.verify_window = window;
        bo.per_slot_verify = window == 8;
        engine e(bo, [](q4::serve_options & o) {
            o.parallel = 2;
            o.mtp = o.draft.mtp = o.draft.lookup = true;
            o.snapshot_written = 5;
        });
        CHECK(std::any_of(e.start.begin(), e.start.end(), [](const std::string & l) {
            return l.find("spec=mtp+lookup mtp=1 lookup=1") != std::string::npos;
        }));
        const ids_t p1(12, 33), p2(12, 44);
        const std::string k1 = std::string(NO_END) + " starts=33,33,33,33 logprobs=2 suffix_draft=0";
        const std::string k2 = std::string(NO_END) + " starts=44,44,44,44 logprobs=2 spec_mtp=0 lookup_trust=1";
        engine solo;
        const ids_t a = alone(solo, p1, 16, k1), b = alone(solo, p2, 16, k2);
        hold_after(e, p1.size(), 1);
        e.send(gen_line(16, p1, k1 + " rid=1"));
        CHECK(e.g.wait_held());
        e.send(gen_line(16, p2, k2 + " rid=2"));
        CHECK(e.pin.wait_drained());
        e.g.release();
        mlines m = collect_multi(e, 2);
        CHECK(m.dones == 2 && m.other.empty());
        CHECK(m.by[1].T == a && m.by[2].T == b);
        for (int rid : {1, 2}) {
            const mreply & r = m.by[rid];
            check_multi(r, 12, 16, "parallel drafts");
            CHECK(r.lp.size() == 16 && r.dp.size() == 1);
            CHECK(r.order.size() >= 2 && r.order[r.order.size() - 2] == "DP");
            CHECK(r.done.size() == 10 && std::stoll(r.done[5]) > 0 && std::stoll(r.done[6]) >= std::stoll(r.done[5]));
            CHECK(!r.dp.empty() && r.dp[0].find(rid == 1 ? "lk_offered=0" : "ds_offered=0") != std::string::npos);
        }
        CHECK(window ? e.be.window_keeps > 0 : e.be.restores > 0);
        CHECK((e.be.grouped_windows > 0) == bo.per_slot_verify);
        if (bo.per_slot_verify) {
            // Stop one of two MTP requests inside a later verify. The other still finishes its own rows.
            const auto before = e.be.grouped_windows;
            gate verifying;
            verifying.close();
            e.g.close();
            e.be.on_step = [&](int32_t, int64_t len, int64_t) {
                if (!len) e.g.pass();
                if (e.be.grouped_windows > before) verifying.pass();
            };
            e.send(gen_line(16, p1, k1 + " rid=1 cold=1"));
            CHECK(e.g.wait_held());
            e.send(gen_line(16, p2, std::string(NO_END) +
                                    " starts=44,44,44,44 logprobs=2 rid=2 cold=1 suffix_draft=0"));
            CHECK(e.pin.wait_drained());
            e.g.release();
            CHECK(verifying.wait_held());
            e.send("STOP 1");
            CHECK(e.pin.wait_drained());
            verifying.release();
            m = collect_multi(e, 2);
            CHECK(m.by[1].finish() == "cancel" && m.by[1].T == head(a, m.by[1].T.size()));
            CHECK(m.by[2].finish() == "length" && m.by[2].T == b);
            e.be.on_step = nullptr;
        }
        hold_after(e, p1.size(), 1);
        e.send(gen_line(16, p1, k1 + " rid=1 cold=1"));
        CHECK(e.g.wait_held());
        e.send(gen_line(16, p2, k2 + " rid=2 spec=1"));
        e.send("STOP 1");
        CHECK(e.pin.wait_drained());
        e.g.release();
        m = collect_multi(e, 2);
        CHECK(m.by[1].finish() == "cancel" && m.by[1].generated() < 16);
        CHECK(m.by[2].T == b && m.by[2].dp.empty() && e.be.batch_items == 15);
    }
    {
        fake_backend::options bo;
        bo.n_seq_max = 4;
        engine e(bo, [](q4::serve_options & o) { o.parallel = 4; });
        CHECKF(e.ready == "READY 4096 stop pause multi=4", "READY %s", e.ready.c_str());
    }
    {
        fake_backend be;
        q4test::pipe_in pin;
        pipe_out        pout, plog;
        std::istream    in(&pin);
        std::ostream    out(&pout), log(&plog);
        q4::serve_options o;
        o.parallel  = 3;  // (the fake holds 2)
        bool        threw = false;
        std::string msg;
        try {
            q4::serve_session s(be, o, in, out, log);
        } catch (const std::exception & ex) {
            threw = true;
            msg   = ex.what();
        }
        CHECKF(threw && msg.find("holds 2 sequences") != std::string::npos, "%s", msg.c_str());
    }

    // Each conversation's tokens are the ones it writes alone: 1, 2 and 4 at once
    {
        const ids_t p1 = prompt_of(41, 24), p2 = prompt_of(42, 31), p3 = prompt_of(43, 9), p4 = prompt_of(44, 17);
        const std::vector<ids_t> ps = {p1, p2, p3, p4};
        ids_t                    solo[4];
        {
            engine s;  // one conversation at a time: the reference answers
            for (int i = 0; i < 4; ++i) {
                solo[i] = alone(s, ps[(size_t) i], 20);
            }
            CHECK(s.be.batch_calls == 0);  // (the single path never batches)
        }
        for (int n : {1, 2, 4}) {
            fake_backend::options bo;
            bo.n_seq_max = n;
            engine e(bo, [n](q4::serve_options & o) { o.parallel = n; });
            if (n == 1) {
                for (int i = 0; i < 4; ++i) {
                    reply r = e.ask(gen_line(20, ps[(size_t) i], NO_END));
                    check_answer(r, ps[(size_t) i].size(), 20, {END_A, END_B}, "parallel 1");
                    CHECK(r.T == solo[i]);
                }
                CHECK(e.be.batch_calls == 0);
                continue;
            }
            for (int i = 0; i < n; ++i) {
                e.send(gen_line(20, ps[(size_t) i], std::string(NO_END) + " rid=" + std::to_string(i + 1)));
            }
            mlines m = collect_multi(e, n);
            CHECKF(m.dones == n && m.other.empty(), "parallel %d: %d DONEs, %zu odd lines", n, m.dones,
                   m.other.size());
            for (int i = 0; i < n; ++i) {
                const mreply & r = m.by[i + 1];
                check_multi(r, ps[(size_t) i].size(), 20, "parallel " + std::to_string(n) + " rid " + std::to_string(i + 1));
                CHECKF(r.T == solo[i], "parallel %d rid %d: %s vs alone %s", n, i + 1, str(r.T).c_str(),
                       str(solo[i]).c_str());
            }
            // the batched step: every token after the first is appended in a batched call (19 per conversation), and a
            // round appends every conversation that has a held token at once. The conversations are stepped in one
            // call each round while they are in step; a request whose line the reader handed over after the first
            // round began is one round ahead of the others, and then each one's token takes its own call - the
            // number of calls follows that scheduling, the appends do not
            CHECKF(e.be.batch_items == 19LL * n, "parallel %d: %lld batched appends, wanted %lld", n,
                   (long long) e.be.batch_items, 19LL * n);
            CHECKF(e.be.batch_calls >= 19 && e.be.batch_calls <= 19LL * n, "parallel %d: %lld batched steps of %lld",
                   n, (long long) e.be.batch_calls, (long long) e.be.batch_items);
            // STAT is the engine's, untagged
            CHECK(!m.stat.empty() && m.stat[0].rfind("STAT tok_s=", 0) == 0);
        }
    }

    // Two conversations at once take turns: the one that holds the worker has its token, then the other's comes
    // between its own (a round gives every running conversation one token)
    {
        fake_backend::options bo;
        bo.n_seq_max = 2;
        engine      e(bo, [](q4::serve_options & o) { o.parallel = 2; });
        const ids_t p1 = prompt_of(45, 20), p2 = prompt_of(46, 20);
        hold_after(e, p1.size(), 2);  // (its second token's step holds the worker)
        e.send(gen_line(20, p1, std::string(NO_END) + " rid=1"));
        CHECK(e.g.wait_held());
        e.send(gen_line(20, p2, std::string(NO_END) + " rid=2"));  // (the second while the first runs)
        CHECK(e.pin.wait_drained());
        e.g.release();
        mlines m = collect_multi(e, 2);
        e.be.on_step = nullptr;  // (only once the worker is idle: the hook is the worker's)
        std::vector<std::pair<int64_t, int>> runs;  // (rid, how many of its tokens came in a row)
        for (const auto & o : m.order) {
            if (o.second != "T") {
                continue;
            }
            if (!runs.empty() && runs.back().first == o.first) {
                ++runs.back().second;
            } else {
                runs.emplace_back(o.first, 1);
            }
        }
        CHECKF(runs.size() > 20, "the two conversations did not take turns: %zu runs", runs.size());
        for (size_t k = 1; k + 1 < runs.size(); ++k) {
            CHECKF(runs[k].second == 1, "run %zu: %lld tokens of one conversation in a row", k,
                   (long long) runs[k].second);
        }
        CHECK(m.by[1].T == q4test::fake_greedy(p1, V, 20, no_end()));
        CHECK(m.by[2].T == q4test::fake_greedy(p2, V, 20, no_end()));
    }

    // STOP <rid> ends that request; the other goes on; both wrote what they write alone
    {
        fake_backend::options bo;
        bo.n_seq_max = 2;
        engine       e(bo, [](q4::serve_options & o) { o.parallel = 2; });
        const ids_t  p1 = prompt_of(51, 16), p2 = prompt_of(52, 16);
        const ids_t  g1 = q4test::fake_greedy(p1, V, 40, no_end()), g2 = q4test::fake_greedy(p2, V, 40, no_end());
        hold_after(e, p1.size(), 3);  // the third token's batched step holds the worker
        e.send(gen_line(40, p1, std::string(NO_END) + " rid=1"));
        e.send(gen_line(40, p2, std::string(NO_END) + " rid=2"));
        CHECK(e.g.wait_held());
        e.send("STOP 1");
        CHECK(e.pin.wait_drained());
        e.g.release();
        mlines m = collect_multi(e, 2, 60.0);
        CHECK(m.dones == 2);
        CHECKF(m.by[1].finish() == "cancel", "rid 1: %s", m.by[1].finish().c_str());
        CHECKF(m.by[1].T.size() >= 3 && m.by[1].T == head(g1, m.by[1].T.size()), "rid 1: %s of %s",
               str(m.by[1].T).c_str(), str(g1).c_str());
        CHECKF(m.by[2].finish() == "length" && m.by[2].T == g2, "rid 2: %s, %s", m.by[2].finish().c_str(),
               str(m.by[2].T).c_str());
        e.be.on_step = nullptr;
        // the stopped conversation goes on from what was written: the same tokens as the alone run
        const ids_t f = cat(p1, m.by[1].T);
        e.send(gen_line(20, f, std::string(NO_END) + " rid=3"));
        mlines m2 = collect_multi(e, 1);
        const mreply & c = m2.by[3];
        CHECKF(c.reused() == (int64_t) f.size() - 1, "the stopped conversation reused %lld of %zu",
               (long long) c.reused(), f.size());
        CHECKF(cat(m.by[1].T, c.T) == head(g1, m.by[1].T.size() + 20), "%s + %s vs %s", str(m.by[1].T).c_str(),
               str(c.T).c_str(), str(head(g1, m.by[1].T.size() + 20)).c_str());
    }

    // PAUSE <rid> keep: the state stays for its next turn, beside another conversation's answers
    {
        fake_backend::options bo;
        bo.n_seq_max = 2;
        engine      e(bo, [](q4::serve_options & o) { o.parallel = 2; });
        const ids_t p1 = prompt_of(53, 14), p2 = prompt_of(54, 12);
        const ids_t g1 = q4test::fake_greedy(p1, V, 40, no_end()), g2 = q4test::fake_greedy(p2, V, 24, no_end());
        hold_after(e, p1.size(), 2);
        e.send(gen_line(40, p1, std::string(NO_END) + " rid=1"));
        e.send(gen_line(24, p2, std::string(NO_END) + " rid=2"));
        CHECK(e.g.wait_held());
        e.send("PAUSE 1 keep");
        CHECK(e.pin.wait_drained());
        e.g.release();
        mlines m = collect_multi(e, 2, 60.0);
        CHECK(m.by[1].finish() == "cancel" && m.by[2].finish() == "length" && m.by[2].T == g2);
        CHECK(head(g1, m.by[1].T.size()) == m.by[1].T);
        e.be.on_step = nullptr;
        // the kept conversation comes back: the prompt + what it wrote reads one token and goes on as alone
        const ids_t f   = cat(p1, m.by[1].T);
        const size_t was = m.by[1].T.size();
        e.send(gen_line(20, f, std::string(NO_END) + " rid=3"));
        mlines m2 = collect_multi(e, 1);
        CHECKF(m2.by[3].reused() == (int64_t) f.size() - 1, "the kept conversation reused %lld of %zu",
               (long long) m2.by[3].reused(), f.size());
        CHECK(cat(m.by[1].T, m2.by[3].T) == head(g1, was + 20));
    }

    // the refusals of the mode: no rid, a rid already running, every conversation busy; strays are silent
    {
        fake_backend::options bo;
        bo.n_seq_max = 2;
        engine      e(bo, [](q4::serve_options & o) { o.parallel = 2; });
        const ids_t p = prompt_of(61, 12);
        // a GEN with no rid: an engine-wide ERR (and logged to stderr), and the mode goes on
        e.send(gen_line(4, p, NO_END));
        CHECK(e.pin.wait_drained());
        mlines m0 = collect_multi(e, 1, 2.0);
        CHECK(m0.dones == 0);
        CHECKF(m0.other.size() == 1 && m0.other[0] == "ERR this engine runs several conversations: GEN needs rid=<id>",
               "%s", m0.other.empty() ? "" : m0.other[0].c_str());
        {
            bool logged = false;
            for (const auto & l : e.plog.all()) {
                if (l.text.find("refused a request:") != std::string::npos &&
                    l.text.find("GEN needs rid=<id>") != std::string::npos) {
                    logged = true;
                }
            }
            CHECKF(logged, "missing rid refusal was not logged to stderr");
        }
        // non-numeric, negative and empty rid= values: refused on stdout with the bad token named and logged to stderr
        for (const char * bad : {"rid=w", "rid=-1", "rid="}) {
            e.send(gen_line(4, p, std::string(NO_END) + " " + bad));
            CHECK(e.pin.wait_drained());
            mlines mbad = collect_multi(e, 1, 0.5);
            const std::string want =
                std::string("ERR this engine runs several conversations: GEN needs rid=<id> (a whole number, 0 up; got '") +
                bad + "')";
            CHECK(mbad.dones == 0);
            CHECKF(mbad.other.size() == 1 && mbad.other[0] == want, "got '%s', want '%s'",
                   mbad.other.empty() ? "" : mbad.other[0].c_str(), want.c_str());
            bool logged = false;
            for (const auto & l : e.plog.all()) {
                if (l.text.find("refused a request:") != std::string::npos && l.text.find(bad) != std::string::npos) {
                    logged = true;
                }
            }
            CHECKF(logged, "bad %s refusal was not logged to stderr", bad);
        }
        // a single valid numeric rid=0 with the other slot idle answers at once
        e.send(gen_line(4, p, std::string(NO_END) + " rid=0"));
        mlines m0ok = collect_multi(e, 1);
        check_multi(m0ok.by[0], p.size(), 4, "single rid=0 after bad rid refusals");
        e.send(gen_line(4, p, std::string(NO_END) + " rid=1"));
        mlines ma = collect_multi(e, 1);
        check_multi(ma.by[1], p.size(), 4, "after a GEN with no rid");
        // a rid already running; every conversation busy
        hold_after(e, 0, 1);  // both prompts read from 0: the first step holds
        e.send(gen_line(6, prompt_of(65, 12), std::string(NO_END) + " rid=1"));
        e.send(gen_line(6, prompt_of(62, 12), std::string(NO_END) + " rid=2"));
        CHECK(e.g.wait_held());
        e.send(gen_line(6, prompt_of(63, 12), std::string(NO_END) + " rid=1"));
        e.send(gen_line(6, prompt_of(64, 12), std::string(NO_END) + " rid=3"));
        CHECK(e.pin.wait_drained());
        e.g.release();
        mlines m = collect_multi(e, 3, 60.0);
        CHECK(m.dones == 3);
        CHECKF(m.by[1].err.size() == 1 && m.by[1].err[0] == "ERR 1 request 1 is already running", "%zu ERRs",
               m.by[1].err.size());
        // a busy refusal: ERR + DONE, as the mode's other refusals (4.1: the same rule serves both modes)
        CHECKF(m.by[3].err.size() == 1 && m.by[3].err[0] == "ERR 3 all 2 conversation states are busy", "%zu ERRs",
               m.by[3].err.size());
        CHECKF(m.by[3].done.size() == 10 && m.by[3].generated() == 0 && m.by[3].prompt() == 12 &&
                   m.by[3].finish() == "cancel" && m.by[3].done[2] == "0.0" && m.by[3].done[3] == "0.0" &&
                   m.by[3].done[5] == "0" && m.by[3].done[6] == "0" && m.by[3].reused() == 0 &&
                   m.by[3].done[8] == "0" && m.by[3].done[9] == "0",
               "the busy refusal's DONE is not 0 tokens of %zu, cancel, all zero", m.by[3].done.size());
        for (int64_t rid : {1, 2}) {  // (the two that held the states answered in full)
            CHECKF(m.by[rid].finish() == "length" && m.by[rid].generated() == 6,
                   "rid %lld: finish %s, %lld tokens", (long long) rid, m.by[rid].finish().c_str(),
                   (long long) m.by[rid].generated());
        }
        CHECK(m.by[2].err.empty());  // (rid 1's one ERR is its duplicate GEN's, above)
        e.be.on_step = nullptr;
        // a refused rid has no request: a control line for it is a stray (5.2) and the rid is free again
        e.send("STOP 3");
        CHECK(e.pin.wait_drained());
        CHECK(e.quiet(0.2).empty());
        e.send(gen_line(6, prompt_of(63, 12), std::string(NO_END) + " rid=3"));
        mlines m3 = collect_multi(e, 1);
        CHECKF(m3.by[3].err.empty() && m3.by[3].finish() == "length" && m3.by[3].generated() == 6,
               "the refused rid kept a halt: finish %s, %lld tokens, %zu ERRs", m3.by[3].finish().c_str(),
               (long long) m3.by[3].generated(), m3.by[3].err.size());
        // strays: a control line for no request is silent, and the next request runs as ever
        for (const char * l : {"STOP 9", "PAUSE 9 keep", "WRAP 9", "STOP 9x"}) {
            e.send(l);
        }
        CHECK(e.pin.wait_drained());
        CHECK(e.quiet(0.2).empty());
        e.send(gen_line(6, p, std::string(NO_END) + " rid=4"));
        mlines mb = collect_multi(e, 1);
        check_multi(mb.by[4], p.size(), 6, "strays");
    }

    // logprobs with several conversations: every LP line tagged, one after its T
    {
        fake_backend::options bo;
        bo.n_seq_max = 2;
        engine      e(bo, [](q4::serve_options & o) { o.parallel = 2; });
        const ids_t p1 = prompt_of(71, 10), p2 = prompt_of(72, 11);
        e.send(gen_line(6, p1, std::string(NO_END) + " rid=1 logprobs=3"));
        e.send(gen_line(6, p2, std::string(NO_END) + " rid=2 logprobs=3"));
        mlines m = collect_multi(e, 2);
        for (int64_t rid : {1, 2}) {
            const mreply & r = m.by[rid];
            CHECK(r.lp.size() == r.T.size());
            for (size_t i = 0; i < r.lp.size(); ++i) {
                const auto w = words(r.lp[i]);
                CHECKF(w.size() >= 5 && w[0] == "LP" && std::stoll(w[1]) == rid && std::stoll(w[2]) == r.T[i],
                       "rid %lld: %s", (long long) rid, r.lp[i].c_str());
            }
        }
    }

    // a bare STOP and WRAP concern every conversation; QUIT ends them all with DONE cancel
    {
        fake_backend::options bo;
        bo.n_seq_max = 2;
        engine      e(bo, [](q4::serve_options & o) { o.parallel = 2; });
        const ids_t p1 = prompt_of(81, 10), p2 = prompt_of(82, 10);
        hold_after(e, p1.size(), 2);
        e.send(gen_line(20, p1, std::string(NO_END) + " rid=1"));
        e.send(gen_line(20, p2, std::string(NO_END) + " rid=2"));
        CHECK(e.g.wait_held());
        e.send("STOP");  // bare: both
        CHECK(e.pin.wait_drained());
        e.g.release();
        mlines m = collect_multi(e, 2, 60.0);
        CHECK(m.by[1].finish() == "cancel" && m.by[2].finish() == "cancel");
        e.be.on_step = nullptr;
        // WRAP <rid>: that conversation's thinking closes, the other's does not. The worker is held mid-answer so the
        // WRAP lands while rid 5 runs: sent with the two GENs it can be read after its answer, and dropped as a
        // stray (5.2)
        const ids_t q1 = prompt_of(83, 12), q2 = prompt_of(84, 12);
        hold_after(e, q1.size(), 3);
        e.send(gen_line(20, q1, std::string(NO_END) + " rid=5 think_end=3"));  // (no think_budget: thinks till WRAP)
        e.send(gen_line(20, q2, std::string(NO_END) + " rid=6"));
        CHECK(e.g.wait_held());
        e.send("WRAP 5");
        CHECK(e.pin.wait_drained());
        e.g.release();
        mlines w = collect_multi(e, 2, 60.0);
        e.be.on_step = nullptr;
        CHECK(!w.by[5].T.empty() && w.by[5].T.back() != THINK);  // (it went on after the forced token)
        size_t hits = 0;
        for (int32_t t : w.by[5].T) {
            hits += t == THINK;
        }
        CHECKF(hits == 1, "WRAP 5: %zu think-end tokens", hits);
        size_t other = 0;
        for (int32_t t : w.by[6].T) {
            other += t == THINK;
        }
        CHECK(other == 0);
        // QUIT in flight: both end with DONE cancel
        hold_after(e, q1.size(), 2);
        e.send(gen_line(20, q1, std::string(NO_END) + " rid=7"));
        e.send(gen_line(20, q2, std::string(NO_END) + " rid=8"));
        CHECK(e.g.wait_held());
        e.send("QUIT");
        CHECK(e.pin.wait_taken());
        // the reader takes the characters of the line before it ends the channel: a moment for it, else the gate lets
        // the two run to their max_new first (finish length, not cancel)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        e.g.release();
        mlines q = collect_multi(e, 2, 60.0);
        CHECK(q.by[7].finish() == "cancel" && q.by[8].finish() == "cancel");
        CHECK(e.wait_end());
        CHECK(e.rc.load() == 0);
    }
}

// PROTOCOL.md 1.6 with several conversations: an engine whose requests are all answered watches nothing (an idle
// engine is not a hang), and a request that comes after an idle is watched from its own start
void test_parallel_watchdog() {
    struct hangs {
        std::mutex               m;
        std::vector<std::string> lines;
        size_t size() {
            std::lock_guard<std::mutex> lk(m);
            return lines.size();
        }
    };
    auto                 h = std::make_shared<hangs>();
    fake_backend::options bo;
    bo.n_seq_max = 2;
    engine e(bo, [h](q4::serve_options & o) {
        o.parallel   = 2;
        o.watchdog_s = 0.25;
        o.on_hang    = [h](const std::string & l) {
            std::lock_guard<std::mutex> lk(h->m);
            h->lines.push_back(l);
        };
    });
    const ids_t p = prompt_of(43, 10);
    e.send(gen_line(8, p, std::string(NO_END) + " rid=1"));
    mlines m = collect_multi(e, 1);
    CHECKF(m.by[1].finish() == "length", "the first: %s", m.by[1].finish().c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(700));  // (idle with --parallel: nothing to watch)
    CHECKF(h->size() == 0, "%zu watchdog lines while idle with --parallel", h->size());
    e.send(gen_line(8, p, std::string(NO_END) + " rid=2"));  // (its clock starts at its own start)
    mlines m2 = collect_multi(e, 1);
    CHECKF(m2.by[2].finish() == "length", "the second: %s", m2.by[2].finish().c_str());
    CHECKF(h->size() == 0, "%zu watchdog lines for a request after an idle", h->size());
    // rid=0 (tools/maya_bench.py's id) is watched like any other id: a held step triggers the watchdog once
    gate held;
    held.close();
    e.be.on_step = [&held, &p](int32_t, int64_t len, int64_t) {
        if (len == (int64_t) p.size() + 3) {
            held.pass();
        }
    };
    e.send(gen_line(8, p, std::string(NO_END) + " rid=0"));
    CHECK(held.wait_held());
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    held.release();
    mlines m0 = collect_multi(e, 1);
    CHECKF(m0.by[0].finish() == "length", "rid=0 held: %s", m0.by[0].finish().c_str());
    CHECKF(h->size() == 1, "%zu watchdog lines for held rid=0", h->size());
    if (h->size() == 1) {
        std::lock_guard<std::mutex> lk(h->m);
        const std::string &         l = h->lines[0];
        CHECKF(l.find("issue #29") != std::string::npos && l.find("request 0 ") != std::string::npos &&
                   l.rfind("maya-core: ", 0) == 0,
               "%s", l.c_str());
    }
    e.be.on_step = nullptr;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));  // (idle after rid=0: no second firing)
    CHECKF(h->size() == 1, "%zu watchdog lines while idle after rid=0", h->size());
}

void test_vision_prefix_and_cache() {
    // Issue #2215: reused-KV prefix skip + adaptive picture LRU cache
    CHECK(!q4::picture_needs_encode(10, 64, 74));   // [10, 74) wholly within reused 74 -> skip
    CHECK(!q4::picture_needs_encode(10, 64, 100));  // wholly before reused 100 -> skip
    CHECK(q4::picture_needs_encode(10, 64, 73));    // extends 1 token past reused 73 -> encode
    CHECK(q4::picture_needs_encode(10, 64, 0));     // cold prompt -> encode

    CHECK(q4::default_vision_cache_bytes(0) == (UINT64_C(2048) << 20));
    CHECK(q4::default_vision_cache_bytes(UINT64_C(8) << 30) == (UINT64_C(512) << 20));
    CHECK(q4::default_vision_cache_bytes(UINT64_C(64) << 30) == (UINT64_C(2048) << 20));
    CHECK(q4::default_vision_cache_bytes(UINT64_C(256) << 30) == (UINT64_C(4096) << 20));

    q4::picture_lru_cache<int> cache(100, 3);
    CHECK(cache.put("a", 1, 40));
    CHECK(cache.put("b", 2, 40));
    CHECK(cache.size() == 2 && cache.bytes() == 80);
    // Oversized entry (> cap) must not be cached and must NOT wipe existing entries
    CHECK(!cache.put("huge", 99, 120));
    CHECK(cache.size() == 2 && cache.bytes() == 80);
    CHECK(cache.find("a") != nullptr && *cache.find("a") == 1);  // refresh "a"
    // Putting "c" (40 B) evicts LRU "b", keeping refreshed "a"
    CHECK(cache.put("c", 3, 40));
    CHECK(cache.find("b") == nullptr);
    CHECK(cache.find("a") != nullptr && cache.find("c") != nullptr);
    // Zero cap disables caching cleanly
    cache.set_limits(0, 512);
    CHECK(cache.size() == 0 && !cache.put("d", 4, 10));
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
        {"cold", test_cold},            {"cache limits", test_cache_limits}, {"cache bytes", test_cache_bytes},
        {"long prompt", test_long_prompt},
        {"stop", test_stop},            {"think", test_think},         {"think soft", test_think_soft},
        {"think open", test_think_open},
        {"quit and eof", test_quit_and_eof}, {"refusals", test_refusals}, {"failures", test_failures},
        {"end set", test_end_set},      {"qwen4 signal", test_qwen4_signal},
        {"cpu backend", test_cpu_backend}, {"watchdog", test_watchdog},
        {"starts", test_starts},       {"modes", test_modes},
        {"parallel", test_parallel},     {"parallel watchdog", test_parallel_watchdog},
        {"vision cache", test_vision_prefix_and_cache},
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
