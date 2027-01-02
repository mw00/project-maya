// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
//
// The conversation state of the protocol loop (maya-core/q4_convo.h), driven as q4_serve drives it:
//   - the restore points' kinds: len - 1, the root (the second turn token, or `shared=`), the last turn token,
//     `marks=` / `tail=`, every M prompt inputs, every K written tokens; which of them a later prompt goes on from;
//   - the budget counts its peak: never more points, or more bytes, than allowed at any moment (room made before a
//     point is taken), the root given up last;
//   - kept conversations: a prompt that continues a conversation set aside takes it back (its points too); an agent's
//     parent and a worker forked from the shared system prompt each go on from their own state; PAUSE keep pins one;
//     the limits; what they hold (kept_bytes: the file's records' conversation sizes);
//   - the file: written at the end, read at the next start; a file that is another model's, damaged (in its framing,
//     or in bytes the backend refuses), or cut at any length is skipped without a fault, and the prompt reads from 0;
//   - on the CPU reference with the tiny models: logits after a conversation taken back, from RAM and from the file of
//     another backend instance, equal a fresh run's bit for bit;
//   - reuse off (cold): every prompt read from 0, the state, its points and the kept conversations still kept.
// The fake backend (q4_fake_backend.h) checks every restore against the sequence's inputs (a stale point throws).
// Usage: test_convo (from the repository root, as ctest runs it). A tiny model that is absent: its part is skipped,
// and the exit code is CTest's skip code (77), not a pass.

#include "q4_backend.h"
#include "q4_check.h"
#include "q4_convo.h"
#include "q4_fake_backend.h"
#include "q4_model.h"
#include "src/exec/inspect.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_fail   = 0;
bool g_skipped = false;  // a part had no model: CTest's skip code (77), not a pass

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
#define CHECK(cond) CHECKF(cond, "%s", "")

using ids_t = std::vector<int32_t>;
using q4test::fake_backend;

constexpr uint32_t V    = 96;
constexpr int32_t  TURN = 7;  // the fake vocabulary's turn token

ids_t cat(ids_t a, const ids_t & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

ids_t head(const ids_t & a, size_t n) {
    return ids_t(a.begin(), a.begin() + (ptrdiff_t) std::min(n, a.size()));
}

// n ordinary tokens (never TURN)
ids_t run_of(uint64_t seed, size_t n) {
    ids_t v;
    for (size_t i = 0; i < n; ++i) {
        int32_t t = (int32_t) (10 + q4test::splitmix(seed * 1000003 + i) % (V - 10));
        v.push_back(t);
    }
    return v;
}

int32_t argmax(const std::vector<float> & l) {
    int32_t b = 0;
    for (size_t i = 1; i < l.size(); ++i) {
        if (l[i] > l[(size_t) b]) {
            b = (int32_t) i;
        }
    }
    return b;
}

struct answer {
    int64_t              reused = 0;
    ids_t                T;       // the greedy tokens written (the last one not read)
    std::vector<int64_t> snap_at;  // what was planned
    std::vector<float>   first;   // the logits after the prompt
};

// One request as q4_serve's gen() makes it: prepare, the prompt's append with the planned points, read, then n
// greedy tokens (each appended but the last, through written()).
answer ask(q4::backend & be, q4::convo & cv, const ids_t & ids, int n, const q4::convo_marks & mk = {},
           int64_t chunk = 0, bool cold = false) {
    answer a;
    std::vector<int64_t> at;
    a.reused          = cv.prepare(ids, mk, at, cold);
    a.snap_at         = at;
    const int32_t seq = cv.seq();
    std::vector<float>  lg;
    q4::append_options ao;
    ao.logits     = q4::logits_mode::last;
    ao.logits_out = &lg;
    ao.chunk      = chunk;
    ao.snap_at    = at;
    q4::seq_input in;
    in.n                     = (int64_t) ids.size() - a.reused;
    in.tokens                = ids.data() + a.reused;
    const q4::append_result r = be.append(seq, in, ao);
    cv.read(ids, a.reused, r.n_done, r.snaps);
    a.first = lg;
    for (int k = 0; k < n; ++k) {
        const int32_t t = argmax(lg);
        a.T.push_back(t);
        if (k + 1 < n) {
            q4::seq_input one;
            one.n      = 1;
            one.tokens = &t;
            q4::append_options ad;
            ad.logits     = q4::logits_mode::last;
            ad.logits_out = &lg;
            be.append(seq, one, ad);
            cv.written(t);
        }
    }
    return a;
}

q4::convo::log_fn quiet() {
    return [](const std::string &) {};
}

q4::convo::log_fn into(std::vector<std::string> & lines) {
    return [&lines](const std::string & s) { lines.push_back(s); };
}

bool has_line(const std::vector<std::string> & lines, const char * what) {
    for (const std::string & l : lines) {
        if (l.find(what) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// the live sequence holds what the convo says, and the answer is the one a fresh run gives
void consistent(fake_backend & be, q4::convo & cv, const ids_t & ids, const answer & a, const char * what) {
    CHECKF(be.tokens(cv.seq()) == cv.live(), "%s: the sequence holds %zu inputs, the history %zu", what,
           be.tokens(cv.seq()).size(), cv.live().size());
    CHECKF(a.T == q4test::fake_greedy(ids, V, a.T.size()), "%s: other tokens than a fresh run", what);
}

// --- restore points ------------------------------------------------------------------------------------------------

void test_kinds() {
    fake_backend::options bo;
    bo.n_vocab = V;
    fake_backend      be(bo);
    q4::convo_options o;
    o.points_max    = 12;
    o.every         = 32;
    o.written_every = 4;
    o.turn_id       = TURN;
    q4::convo cv(be, o, quiet());

    // <turn> system (20) <turn> user (40) <turn> assistant (5): turns at 0, 21, 62
    const ids_t sys  = cat({TURN}, run_of(1, 20));
    const ids_t usr  = cat({TURN}, run_of(2, 40));
    const ids_t asst = cat({TURN}, run_of(3, 5));
    const ids_t p    = cat(cat(sys, usr), asst);  // 68 tokens
    q4::convo_marks mk;
    mk.marks = {30, 500, 0};
    mk.tail  = 58;  // (the server's tail=<pos>: a position of the prompt, 10 tokens before its end)
    answer a = ask(be, cv, p, 10, mk);
    consistent(be, cv, p, a, "kinds");
    // len - 1 (67), root 21, last turn 62, marks 30, tail 58, every 32 and 64 (the 500 and 0 are outside)
    const std::vector<int64_t> want = {21, 30, 32, 58, 62, 64, 67};
    CHECKF(a.snap_at == want, "planned %zu points", a.snap_at.size());
    // and one every 4 written tokens: 9 appended, at 68 + 4 and 68 + 8
    std::vector<int64_t> held = cv.point_positions();
    CHECKF(held == (std::vector<int64_t>{21, 30, 32, 58, 62, 64, 67, 72, 76}), "held %zu points", held.size());

    // the next turn, with the reasoning dropped: from the last turn token's point
    const ids_t next = cat(cat(head(p, 62), cat({TURN}, run_of(4, 3))), cat({TURN}, run_of(5, 6)));
    answer      b    = ask(be, cv, next, 4);
    CHECKF(b.reused == 62, "the next turn reused %lld", (long long) b.reused);
    consistent(be, cv, next, b, "next turn");

    // a rewritten tail inside the answer (a soft close): from the point 4 written tokens in, not the prompt's
    const ids_t q  = cat(next, head(b.T, 3));
    answer      c  = ask(be, cv, q, 12);
    const ids_t rw = cat(cat(q, head(c.T, 9)), {c.T[9] == 50 ? 51 : 50});
    answer      d  = ask(be, cv, rw, 3);
    CHECKF(d.reused == (int64_t) q.size() + 8, "the rewritten tail reused %lld of %zu", (long long) d.reused,
           rw.size());
    consistent(be, cv, rw, d, "rewritten tail");

    // another system prompt: shares nothing; the first one's root comes back for a new user turn behind it
    const ids_t other = cat(cat({TURN}, run_of(9, 30)), cat({TURN}, run_of(10, 8)));
    answer      e     = ask(be, cv, other, 3);
    CHECK(e.reused == 0);
    consistent(be, cv, other, e, "other");
    answer f = ask(be, cv, cat(cat(sys, cat({TURN}, run_of(11, 9))), asst), 3);
    CHECK(f.reused == 0);  // (the live sequence moved on: its points were of the other prompt)

    // shared= overrides the second turn token as the root
    fake_backend be2(bo);
    q4::convo    cv2(be2, o, quiet());
    q4::convo_marks sh;
    sh.shared = 15;
    answer g = ask(be2, cv2, p, 2, sh);
    CHECK(std::find(g.snap_at.begin(), g.snap_at.end(), 15) != g.snap_at.end());
    CHECK(std::find(g.snap_at.begin(), g.snap_at.end(), 21) == g.snap_at.end());
}

// the budget is never exceeded, not even while a prompt is read; a root point is given up last
void test_budget_peak() {
    for (int sizes = 0; sizes < 2; ++sizes) {
        for (uint64_t cap : {UINT64_MAX, (uint64_t) 2000, (uint64_t) 700, (uint64_t) 300, (uint64_t) 100,
                             (uint64_t) 0}) {
            for (int max : {1, 3, 6}) {
                fake_backend::options bo;
                bo.n_vocab  = V;
                bo.rp_sizes = sizes != 0;
                fake_backend      be(bo);
                q4::convo_options o;
                o.points_max    = max;
                o.points_bytes  = cap;
                o.every         = 16;
                o.written_every = 5;
                o.turn_id       = TURN;
                q4::convo cv(be, o, quiet());
                ids_t     p = cat(cat({TURN}, run_of(20, 30)), cat({TURN}, run_of(21, 70)));
                for (int k = 0; k < 6; ++k) {
                    answer a = ask(be, cv, p, 12);
                    consistent(be, cv, p, a, "peak");
                    p = cat(cat(p, head(a.T, 11)), cat({TURN}, run_of(30 + (uint64_t) k, 13)));
                }
                CHECKF(be.peak_rps <= (size_t) max, "max %d cap %llu: %zu at once", max, (unsigned long long) cap,
                       be.peak_rps);
                const uint64_t peak = sizes ? be.peak_rp_bytes : be.peak_rps * 8;  // (unsaid: state_per_seq each)
                CHECKF(cap == UINT64_MAX || peak <= cap, "max %d cap %llu: %llu bytes at once", max,
                       (unsigned long long) cap, (unsigned long long) peak);
                CHECK(cv.point_bytes() <= cap);
                if (cap == 0) {
                    CHECK(be.taken == 0);
                }
            }
        }
    }
    // the root outlives the others: 2 points, every new prompt behind the same system prompt
    fake_backend::options bo;
    bo.n_vocab = V;
    fake_backend      be(bo);
    q4::convo_options o;
    o.points_max = 2;
    o.every      = 0;
    o.turn_id    = TURN;
    q4::convo   cv(be, o, quiet());
    const ids_t sys = cat({TURN}, run_of(40, 25));
    for (int k = 0; k < 4; ++k) {
        const ids_t p = cat(sys, cat({TURN}, run_of(41 + (uint64_t) k, 12)));
        answer      a = ask(be, cv, p, 3);
        consistent(be, cv, p, a, "root");
        CHECKF(k == 0 || a.reused == 26, "turn %d reused %lld", k, (long long) a.reused);
    }
}

// --- kept conversations --------------------------------------------------------------------------------------------

q4::convo_options keep_opts() {
    q4::convo_options o;
    o.points_max    = 8;
    o.every         = 0;
    o.written_every = 0;
    o.turn_id       = TURN;
    o.keep_max      = 2;
    o.keep_min      = 8;
    return o;
}

void test_kept() {
    fake_backend::options bo;
    bo.n_vocab   = V;
    bo.n_seq_max = 1;  // (the convo needs only the live sequence)
    fake_backend             be(bo);
    std::vector<std::string> log;
    q4::convo                cv(be, keep_opts(), into(log));

    // an agent: the parent, then a worker behind the same system prompt, then the parent again, then the worker
    const ids_t sys    = cat({TURN}, run_of(50, 30));
    const ids_t parent = cat(sys, cat({TURN}, run_of(51, 40)));
    answer      a      = ask(be, cv, parent, 6);
    const ids_t worker = cat(sys, cat({TURN}, run_of(52, 20)));
    answer      w      = ask(be, cv, worker, 6);
    CHECKF(w.reused == 31, "the worker reused %lld (the root)", (long long) w.reused);
    consistent(be, cv, worker, w, "worker");
    CHECK(cv.kept() == 1);  // the parent, a copy set aside before the cut
    CHECKF(cv.kept_bytes() > 0, "a kept conversation holds no bytes");
    const ids_t parent2 = cat(cat(parent, head(a.T, 5)), cat({TURN}, run_of(53, 9)));
    const int64_t c0    = be.computed;
    answer        b     = ask(be, cv, parent2, 4);
    CHECKF(b.reused == (int64_t) parent.size() + 5, "the parent reused %lld of %zu", (long long) b.reused,
           parent2.size());
    CHECK(be.computed - c0 == (int64_t) parent2.size() - b.reused + 3);
    consistent(be, cv, parent2, b, "parent again");
    CHECK(has_line(log, "took back"));
    const ids_t worker2 = cat(cat(worker, head(w.T, 5)), run_of(54, 4));
    answer      w2      = ask(be, cv, worker2, 4);
    CHECKF(w2.reused == (int64_t) worker.size() + 5, "the worker reused %lld", (long long) w2.reused);
    consistent(be, cv, worker2, w2, "worker again");
    CHECK(cv.kept() <= 2);

    // the limit: 2 kept besides the live one, the least recently used given up
    for (uint64_t k = 0; k < 4; ++k) {
        const ids_t p = cat({TURN}, run_of(60 + k, 20));
        answer      x = ask(be, cv, p, 3);
        consistent(be, cv, p, x, "many");
        CHECK(x.reused == 0);
        CHECK(cv.kept() <= 2);
        CHECK((cv.kept() == 0) == (cv.kept_bytes() == 0));
    }
    // the eviction order: the two most recent are still there, the first of them given up
    {
        const ids_t p2 = cat({TURN}, run_of(62, 20));  // the third of the four, kept
        const ids_t p0 = cat({TURN}, run_of(60, 20));  // the first, given up
        answer      k2 = ask(be, cv, p2, 2);
        CHECKF(k2.reused == (int64_t) p2.size() - 1, "a kept conversation reused %lld", (long long) k2.reused);
        consistent(be, cv, p2, k2, "kept again");
        answer k0 = ask(be, cv, p0, 2);
        CHECKF(k0.reused == 0, "the least recently used was not given up (reused %lld)", (long long) k0.reused);
        consistent(be, cv, p0, k0, "given up");
    }
    // a short conversation is not set aside (keep_min)
    q4::convo_options o2 = keep_opts();
    o2.keep_min          = 1000;
    fake_backend be2(bo);
    q4::convo    cv2(be2, o2, quiet());
    ask(be2, cv2, parent, 3);
    ask(be2, cv2, worker, 3);
    CHECK(cv2.kept() == 0);

    // the RAM budget: one is kept even when alone over it
    q4::convo_options o3 = keep_opts();
    o3.keep_bytes        = 10;
    fake_backend be3(bo);
    q4::convo    cv3(be3, o3, quiet());
    ask(be3, cv3, cat({TURN}, run_of(70, 30)), 3);
    ask(be3, cv3, cat({TURN}, run_of(71, 30)), 3);
    ask(be3, cv3, cat({TURN}, run_of(72, 30)), 3);
    CHECK(cv3.kept() == 1);

    // no state as bytes: nothing set aside, the same answers
    fake_backend be4(bo);
    be4.io = false;
    q4::convo cv4(be4, keep_opts(), quiet());
    ask(be4, cv4, parent, 3);
    answer y = ask(be4, cv4, worker, 3);
    consistent(be4, cv4, worker, y, "no io");
    CHECK(cv4.kept() == 0);
}

// PAUSE keep: the prompt's state survives other conversations until its next turn
void test_pause_keep() {
    fake_backend::options bo;
    bo.n_vocab = V;
    fake_backend      be(bo);
    q4::convo_options o = keep_opts();
    o.keep_max          = 0;  // (no other kept conversations: the pinned one alone)
    o.keep_min          = 100000;
    q4::convo   cv(be, o, quiet());
    const ids_t chat = cat(cat({TURN}, run_of(80, 25)), cat({TURN}, run_of(81, 15)));
    answer      a    = ask(be, cv, chat, 4);
    cv.keep();
    const ids_t other = cat({TURN}, run_of(82, 30));
    answer      x     = ask(be, cv, other, 4);
    CHECK(x.reused == 0);
    CHECK(cv.kept() == 1);
    CHECKF(cv.kept_bytes() > 0, "a pinned conversation holds no bytes");
    // the next turn: the history without the answer as written
    const ids_t next = cat(chat, cat({TURN}, run_of(83, 7)));
    answer      b    = ask(be, cv, next, 3);
    CHECKF(b.reused == (int64_t) chat.size() - 1, "the next turn reused %lld", (long long) b.reused);
    consistent(be, cv, next, b, "after PAUSE keep");
    CHECK(cv.kept() == 0);
    CHECKF(cv.kept_bytes() == 0, "a conversation taken back is still counted (%llu)",
           (unsigned long long) cv.kept_bytes());
    // without the pin: given up
    fake_backend be2(bo);
    q4::convo    cv2(be2, o, quiet());
    ask(be2, cv2, chat, 4);
    ask(be2, cv2, other, 4);
    answer c = ask(be2, cv2, next, 3);
    CHECK(c.reused == 0 && cv2.kept() == 0);
    // another prompt behind the same system prompt (it shares the root point, 26): not the pinned one's follow-up,
    // which is set aside before the live sequence goes back to the root
    fake_backend be3(bo);
    q4::convo    cv3(be3, o, quiet());
    ask(be3, cv3, chat, 4);
    cv3.keep();
    const ids_t sib = cat(cat({TURN}, run_of(80, 25)), cat({TURN}, run_of(84, 12)));
    answer      s3  = ask(be3, cv3, sib, 4);
    CHECKF(s3.reused == 26, "the other prompt reused %lld (the root)", (long long) s3.reused);
    consistent(be3, cv3, sib, s3, "shared root");
    CHECK(cv3.kept() == 1);
    answer b3 = ask(be3, cv3, next, 3);
    CHECKF(b3.reused == (int64_t) chat.size() - 1, "the next turn reused %lld", (long long) b3.reused);
    consistent(be3, cv3, next, b3, "after the shared root");
    (void) a;
}

// a long answer: the points taken while writing give up only each other, never the root, the prompt's len - 1 or
// its last turn token's point (where the next turn goes on from)
void test_long_answer() {
    fake_backend::options bo;
    bo.n_vocab = V;
    fake_backend      be(bo);
    q4::convo_options o;
    o.points_max    = 8;
    o.every         = 0;
    o.written_every = 4;
    o.turn_id       = TURN;
    q4::convo cv(be, o, quiet());
    // turns at 0, 21, 37; 40 tokens
    const ids_t p = cat(cat(cat({TURN}, run_of(20, 20)), cat({TURN}, run_of(21, 15))), cat({TURN}, run_of(22, 2)));
    answer      a = ask(be, cv, p, 41);  // 40 written: 10 points, more than points_max
    consistent(be, cv, p, a, "long answer");
    const std::vector<int64_t> held = cv.point_positions();
    CHECKF(held.size() == 8, "held %zu points", held.size());
    for (int64_t want : {21, 37, 39}) {
        CHECKF(std::find(held.begin(), held.end(), want) != held.end(), "the point at %lld was given up",
               (long long) want);
    }
    CHECK(held.back() == 80);  // the newest written one
    const ids_t next = cat(cat(head(p, 37), cat({TURN}, run_of(23, 3))), cat({TURN}, run_of(24, 6)));
    answer      b    = ask(be, cv, next, 3);
    CHECKF(b.reused == 37, "the next turn reused %lld of %zu", (long long) b.reused, next.size());
    consistent(be, cv, next, b, "after a long answer");
}

// --- the file ------------------------------------------------------------------------------------------------------

std::string utf8(const std::filesystem::path & p) {
    const auto u = p.u8string();
    return std::string((const char *) u.data(), u.size());
}

// a folder of this test's own in the temp directory
std::filesystem::path scratch() {
    const std::filesystem::path d = std::filesystem::temp_directory_path() / "q4_test_convo";
    std::error_code             ec;
    std::filesystem::create_directories(d, ec);
    return d;
}

std::vector<uint8_t> slurp(const std::filesystem::path & p) {
    std::ifstream        f(p, std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return b;
}

void spit(const std::filesystem::path & p, const std::vector<uint8_t> & b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write((const char *) b.data(), (std::streamsize) b.size());
}

// The conversation size (history + state + its points' bytes: what convo::kept_bytes counts) of each record of a
// kept conversations' file (STATE.md section 4): the header, then per record u64 length, u32 CRC and the body.
void file_records(const std::vector<uint8_t> & f, std::vector<uint64_t> & conv) {
    conv.clear();
    size_t p = 4;  // magic
    auto   u32 = [&](size_t & q) {
        uint32_t v = 0;
        for (int i = 0; i < 4 && q + 4 <= f.size(); ++i) {
            v |= (uint32_t) f[q + (size_t) i] << (8 * i);
        }
        q += 4;
        return v;
    };
    auto u64 = [&](size_t & q) {
        uint64_t v = 0;
        for (int i = 0; i < 8 && q + 8 <= f.size(); ++i) {
            v |= (uint64_t) f[q + (size_t) i] << (8 * i);
        }
        q += 8;
        return v;
    };
    if (f.size() < 24) {
        return;
    }
    const uint32_t ver   = u32(p);
    const size_t   steer = ver == 2 ? 16 : 0;  // Q4CV v2 carries 16-byte steering_binding in header and each record
    p += u32(p);  // the key
    if (ver == 2) {
        p += u32(p);  // projector_key (v2)
        p += 4;       // n_vocab (v2)
        p += steer;   // header steering_binding (v2)
    }
    const uint32_t n = u32(p);
    p += 4;  // the header's CRC
    for (uint32_t i = 0; i < n && p + 12 <= f.size(); ++i) {
        const uint64_t len = u64(p);
        p += 4;  // the body's CRC
        const size_t body = p;
        p += (size_t) len;
        const size_t min_len = ver == 2 ? (33 + steer) : 29;
        if (body + len > f.size() || len < min_len) {
            return;
        }
        size_t q = body + 9 + steer;  // used, pinned, steering_binding (v2)
        q += 4 * (size_t) u64(q);
        q += (size_t) u64(q);       // the state
        const uint32_t np = u32(q);  // its points
        if (ver == 2) {
            for (uint32_t k = 0; k < np; ++k) {
                q += 9;
                q += (size_t) u64(q);
            }
            const uint32_t nsp = u32(q);  // image spans (v2)
            conv.push_back(len - min_len - 17 * (uint64_t) np - 28 * (uint64_t) nsp);
        } else {
            conv.push_back(len - min_len - 17 * (uint64_t) np);
        }
    }
}

void test_file() {
    const std::filesystem::path dir = scratch() / "files";
    std::error_code             ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path file = dir / "slots é.q4convo";

    fake_backend::options bo;
    bo.n_vocab = V;
    q4::convo_options o = keep_opts();
    o.file              = utf8(file);
    o.key               = "test-key 1";
    const ids_t a1 = cat({TURN}, run_of(90, 40));
    const ids_t b1 = cat({TURN}, run_of(91, 30));
    answer      ra, rb;
    uint64_t    kept_b = 0;
    {
        fake_backend be(bo);
        q4::convo    cv(be, o, quiet());
        cv.load();  // (no file yet)
        ra = ask(be, cv, a1, 5);
        rb = ask(be, cv, b1, 5);
        CHECK(cv.kept() == 1);
        kept_b = cv.kept_bytes();
        CHECK(kept_b > 0);
        cv.save();
    }
    CHECK(std::filesystem::exists(file));
    std::filesystem::path tmp = file;
    tmp += ".tmp";
    CHECK(!std::filesystem::exists(tmp));
    const std::vector<uint8_t> good = slurp(file);
    // the file's records (STATE.md section 4): the live one first, then the kept one; its conversation's bytes
    // (history + state + points) are what kept_bytes() counts
    {
        std::vector<uint64_t> conv;
        file_records(good, conv);
        CHECKF(conv.size() == 2, "%zu records in the file", conv.size());
        CHECKF(conv.size() == 2 && kept_b == conv[1], "kept_bytes %llu, the record's conversation %llu",
               (unsigned long long) kept_b, (unsigned long long) (conv.size() == 2 ? conv[1] : 0));
    }
    {  // a save cut short left its .tmp: the next start removes it
        spit(tmp, {1, 2, 3});
        fake_backend be(bo);
        q4::convo    cv(be, o, quiet());
        cv.load();
        CHECK(!std::filesystem::exists(tmp));
        CHECK(cv.kept() == 2);
    }

    // the next start: both come back
    auto restart = [&](const q4::convo_options & oo, std::vector<std::string> * lines, size_t * kept) {
        fake_backend             be(bo);
        std::vector<std::string> dummy;
        q4::convo                cv(be, oo, into(lines ? *lines : dummy));
        cv.load();
        if (kept) {
            *kept = cv.kept();
        }
        const ids_t f1 = cat(cat(a1, head(ra.T, 4)), run_of(92, 3));
        answer      x  = ask(be, cv, f1, 3);
        consistent(be, cv, f1, x, "after the file");
        const ids_t f2 = cat(cat(b1, head(rb.T, 4)), run_of(93, 3));
        answer      y  = ask(be, cv, f2, 3);
        consistent(be, cv, f2, y, "after the file");
        return std::make_pair(x.reused, y.reused);
    };
    size_t kept = 0;
    auto   r    = restart(o, nullptr, &kept);
    CHECK(kept == 2);
    CHECKF(r.first == (int64_t) a1.size() + 4 && r.second == (int64_t) b1.size() + 4, "reused %lld, %lld",
           (long long) r.first, (long long) r.second);
    // all that was written is read: the live one besides keep_max kept ones
    q4::convo_options o1 = o;
    o1.keep_max          = 1;
    r                    = restart(o1, nullptr, &kept);
    CHECKF(kept == 2, "kept %zu of 2 (keep_max 1)", kept);
    CHECKF(r.first == (int64_t) a1.size() + 4 && r.second == (int64_t) b1.size() + 4, "reused %lld, %lld",
           (long long) r.first, (long long) r.second);

    // another key (engine, model, settings): not read
    q4::convo_options o2 = o;
    o2.key               = "test-key 2";
    std::vector<std::string> lines;
    r = restart(o2, &lines, &kept);
    CHECK(kept == 0 && r.first == 0 && r.second == 0);
    CHECK(has_line(lines, "not read"));

    // every cut length and a flip of every byte: no fault, and what is read is right (consistent() checks it)
    for (size_t n = 0; n < good.size(); n += (n < 64 ? 1 : 7)) {
        spit(file, std::vector<uint8_t>(good.begin(), good.begin() + (ptrdiff_t) n));
        r = restart(o, nullptr, &kept);
        CHECK(kept <= 1);
    }
    for (size_t i = 0; i < good.size(); i += (i < 64 ? 1 : 5)) {
        std::vector<uint8_t> bad = good;
        bad[i] ^= 0x5a;
        spit(file, bad);
        r = restart(o, nullptr, &kept);
        CHECK(kept <= 2);
    }
    // damage the backend refuses past a good CRC: the first record's state, its CRC made right again
    {
        std::vector<uint8_t> bad   = good;
        const uint32_t       ver   = (uint32_t) bad[4] | ((uint32_t) bad[5] << 8);
        const size_t         steer = ver == 2 ? 16 : 0;
        const size_t         kl    = (size_t) bad[8] | ((size_t) bad[9] << 8);
        const size_t         po    = 12 + kl;
        const size_t         pl    = ver == 2 ? ((size_t) bad[po] | ((size_t) bad[po + 1] << 8)) : 0;
        const size_t         rec   = ver == 2 ? (po + 4 + pl + 4 + steer + 4 + 4) : (po + 4 + 4);
        const size_t         body  = rec + 12;
        const size_t         nh    = (size_t) bad[body + 9 + steer] | ((size_t) bad[body + 10 + steer] << 8);
        const size_t         st    = body + 8 + 1 + steer + 8 + 4 * nh + 8;  // its state's bytes
        bad[st + 12] ^= 0x01;                                                // a token of the fake's state
        uint64_t len = 0;
        for (int k = 0; k < 8; ++k) {
            len |= (uint64_t) bad[rec + (size_t) k] << (8 * k);
        }
        const uint32_t crc = q4::crc32_of(bad.data() + body, (size_t) len);
        for (int k = 0; k < 4; ++k) {
            bad[rec + 8 + (size_t) k] = (uint8_t) (crc >> (8 * k));
        }
        spit(file, bad);
        lines.clear();
        r = restart(o, &lines, &kept);
        CHECK(kept == 1);
        CHECK(has_line(lines, "is not read"));
    }
    // a file over the cap is not read
    q4::convo_options o3 = o;
    o3.file_bytes        = good.size() - 1;
    spit(file, good);
    r = restart(o3, nullptr, &kept);
    CHECK(kept == 0);
    // ... and a cap that holds one conversation writes the most recently used one
    {
        fake_backend be(bo);
        q4::convo    cv(be, o3, quiet());
        ask(be, cv, a1, 5);
        ask(be, cv, b1, 5);
        cv.save();
    }
    CHECK(std::filesystem::file_size(file) < good.size());
    q4::convo_options o4 = o;
    r = restart(o4, nullptr, &kept);
    CHECK(kept == 1 && r.second == (int64_t) b1.size() + 4);
    std::filesystem::remove_all(dir, ec);
    CHECK(q4::crc32_of((const uint8_t *) "123456789", 9) == 0xCBF43926u);  // the standard check value
}

// --- the shared directory store ------------------------------------------------------------------------------------

std::vector<std::filesystem::path> entry_files(const std::filesystem::path & root) {
    std::vector<std::filesystem::path> out;
    std::error_code                    ec;
    if (!std::filesystem::is_directory(root, ec)) {
        return out;
    }
    std::filesystem::recursive_directory_iterator it(
        root, std::filesystem::directory_options::skip_permission_denied, ec);
    const std::filesystem::recursive_directory_iterator end;
    while (!ec && it != end) {
        if (it->is_regular_file(ec) && it->path().extension() == ".q4ce") {
            out.push_back(it->path());
        }
        it.increment(ec);
    }
    std::sort(out.begin(), out.end());
    return out;
}

uint64_t tree_bytes(const std::filesystem::path & root) {
    uint64_t      total = 0;
    std::error_code ec;
    std::filesystem::recursive_directory_iterator it(
        root, std::filesystem::directory_options::skip_permission_denied, ec);
    const std::filesystem::recursive_directory_iterator end;
    while (!ec && it != end) {
        if (it->is_regular_file(ec)) {
            const uint64_t sz = (uint64_t) std::filesystem::file_size(it->path(), ec);
            if (!ec) total += sz;
        }
        it.increment(ec);
    }
    return total;
}

void test_slot_env() {
    std::map<std::string, std::string> env;
    auto getter = [&](const char * k) -> const char * {
        auto it = env.find(k ? k : "");
        return it == env.end() ? nullptr : it->second.c_str();
    };
    auto cfg = q4::resolve_slot_env("def.slots", nullptr, getter);
    CHECK(cfg.dir.empty() && !cfg.dir_from_env && cfg.dir_mib == 16384 && cfg.dir_entries == 256);
    env["MAYA_Q4_SLOT_DIR"] = "q4dir";
    env["MAYA_Q4_SLOT_DIR_MIB"] = "4096";
    env["MAYA_Q4_SLOT_DIR_ENTRIES"] = "7";
    cfg = q4::resolve_slot_env("def.slots", nullptr, getter);
    CHECK(cfg.dir == "q4dir" && cfg.dir_from_env && cfg.dir_mib == 4096 && cfg.dir_entries == 7);
    env["MAYA_NC_SLOT_DIR"] = "ncdir";
    env["MAYA_NC_SLOT_DIR_MIB"] = "8192";
    env["MAYA_NC_SLOT_DIR_ENTRIES"] = "0";
    cfg = q4::resolve_slot_env("def.slots", nullptr, getter);
    CHECK(cfg.dir == "ncdir" && cfg.dir_mib == 8192 && cfg.dir_entries == 0);
    // empty NC aliases fall back to Q4
    env["MAYA_NC_SLOT_DIR"] = "";
    env["MAYA_NC_SLOT_DIR_MIB"] = "";
    env["MAYA_NC_SLOT_DIR_ENTRIES"] = "";
    cfg = q4::resolve_slot_env("def.slots", nullptr, getter);
    CHECK(cfg.dir == "q4dir" && cfg.dir_mib == 4096 && cfg.dir_entries == 7);
}

void test_dir() {
    const std::filesystem::path base = scratch() / "dir";
    std::error_code             ec;
    std::filesystem::remove_all(base, ec);
    const std::filesystem::path dir = base / "share";

    fake_backend::options bo;
    bo.n_vocab = V;
    q4::convo_options o = keep_opts();
    o.dir              = utf8(dir);
    o.file             = "";
    o.key              = "dir-key 1";
    const ids_t a1 = cat({TURN}, run_of(110, 40));
    const ids_t b1 = cat({TURN}, run_of(111, 30));
    answer      ra, rb;
    {
        fake_backend be(bo);
        q4::convo    cv(be, o, quiet());
        cv.load();
        ra = ask(be, cv, a1, 5);
        rb = ask(be, cv, b1, 5);
        CHECK(cv.kept() == 1);
        cv.save();
    }
    auto files = entry_files(dir);
    CHECKF(files.size() == 2, "%zu directory entries after save", files.size());

    auto restart_dir = [&](const q4::convo_options & oo, std::vector<std::string> * lines,
                           size_t * kept) -> std::pair<int64_t, int64_t> {
        fake_backend be(bo);
        std::vector<std::string> dummy;
        q4::convo cv(be, oo, into(lines ? *lines : dummy));
        cv.load();
        if (kept) *kept = cv.kept();
        const ids_t f1 = cat(cat(a1, head(ra.T, 4)), run_of(112, 3));
        answer      x  = ask(be, cv, f1, 3);
        consistent(be, cv, f1, x, "directory restart");
        const ids_t f2 = cat(cat(b1, head(rb.T, 4)), run_of(113, 3));
        answer      y  = ask(be, cv, f2, 3);
        consistent(be, cv, f2, y, "directory restart");
        return std::make_pair(x.reused, y.reused);
    };

    size_t kept = 0;
    std::vector<std::string> lines;
    auto r = restart_dir(o, &lines, &kept);
    CHECK(kept == 2);
    CHECKF(r.first == (int64_t) a1.size() + 4 && r.second == (int64_t) b1.size() + 4,
           "directory reused %lld, %lld", (long long) r.first, (long long) r.second);
    CHECK(has_line(lines, "read 2"));

    // keep_max=1 still reads the live + kept limit as the file store does
    q4::convo_options o1 = o;
    o1.keep_max          = 1;
    r = restart_dir(o1, nullptr, &kept);
    CHECK(kept == 2);

    // a different identity key sees nothing in the same directory
    q4::convo_options o2 = o;
    o2.key              = "dir-key 2";
    r = restart_dir(o2, &lines, &kept);
    CHECK(kept == 0 && r.first == 0 && r.second == 0);

    // transfer the directory (simulating another host with the same model/config)
    const std::filesystem::path moved = base / "share-copy";
    std::filesystem::copy(dir, moved, std::filesystem::copy_options::recursive |
                                          std::filesystem::copy_options::overwrite_existing, ec);
    CHECK(!ec);
    q4::convo_options om = o;
    om.dir              = utf8(moved);
    lines.clear();
    r = restart_dir(om, &lines, &kept);
    CHECK(kept == 2);
    CHECKF(r.first == (int64_t) a1.size() + 4 && r.second == (int64_t) b1.size() + 4,
           "copied directory reused %lld, %lld", (long long) r.first, (long long) r.second);

    // two models share one directory and each keeps its own cache
    const std::filesystem::path cross = base / "cross";
    q4::convo_options oa = keep_opts();
    oa.dir              = utf8(cross);
    oa.key              = "model-A";
    q4::convo_options ob = oa;
    ob.key              = "model-B";
    const ids_t c1 = cat({TURN}, run_of(120, 40));
    const ids_t c2 = cat({TURN}, run_of(121, 30));
    {
        fake_backend be(bo);
        q4::convo    cv(be, oa, quiet());
        ask(be, cv, a1, 5);
        ask(be, cv, b1, 5);
        cv.save();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    {
        fake_backend be(bo);
        q4::convo    cv(be, ob, quiet());
        ask(be, cv, c1, 5);
        ask(be, cv, c2, 5);
        cv.save();
    }
    CHECK(entry_files(cross).size() == 4);
    {
        fake_backend be(bo);
        q4::convo    cv(be, oa, quiet());
        cv.load();
        CHECK(cv.kept() == 2);
    }
    {
        fake_backend be(bo);
        q4::convo    cv(be, ob, quiet());
        cv.load();
        CHECK(cv.kept() == 2);
    }

    // global entry cap across models: oldest entries are evicted first
    const std::filesystem::path capdir = base / "cap-entries";
    q4::convo_options ca = keep_opts();
    ca.dir              = utf8(capdir);
    ca.key              = "model-A";
    ca.dir_entries      = 3;
    q4::convo_options cb = ca;
    cb.key              = "model-B";
    {
        fake_backend be(bo);
        q4::convo    cv(be, ca, quiet());
        ask(be, cv, a1, 5);
        ask(be, cv, b1, 5);
        cv.save();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    {
        fake_backend be(bo);
        q4::convo    cv(be, cb, quiet());
        ask(be, cv, c1, 5);
        ask(be, cv, c2, 5);
        cv.save();
    }
    CHECKF(entry_files(capdir).size() == 3, "%zu entries under cap 3", entry_files(capdir).size());
    {
        fake_backend be(bo);
        q4::convo    cv(be, ca, quiet());
        cv.load();
        CHECK(cv.kept() == 1);  // A's live entry survives; its older kept entry was evicted
    }
    {
        fake_backend be(bo);
        q4::convo    cv(be, cb, quiet());
        cv.load();
        CHECK(cv.kept() == 2);  // B's entries are newest and survive
    }

    // global byte cap across models: old model A is evicted to fit model B's two entries
    const std::filesystem::path measure = base / "measure-B";
    q4::convo_options mb = keep_opts();
    mb.dir              = utf8(measure);
    mb.key              = "model-B";
    {
        fake_backend be(bo);
        q4::convo    cv(be, mb, quiet());
        ask(be, cv, c1, 5);
        ask(be, cv, c2, 5);
        cv.save();
    }
    const uint64_t b_total = tree_bytes(measure);
    CHECK(b_total > 0);
    const std::filesystem::path bcapdir = base / "cap-bytes";
    q4::convo_options bca = keep_opts();
    bca.dir              = utf8(bcapdir);
    bca.key              = "model-A";
    {
        fake_backend be(bo);
        q4::convo    cv(be, bca, quiet());
        ask(be, cv, a1, 5);
        ask(be, cv, b1, 5);
        cv.save();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    q4::convo_options bcb = keep_opts();
    bcb.dir              = utf8(bcapdir);
    bcb.key              = "model-B";
    bcb.dir_bytes        = b_total;
    {
        fake_backend be(bo);
        q4::convo    cv(be, bcb, quiet());
        ask(be, cv, c1, 5);
        ask(be, cv, c2, 5);
        cv.save();
    }
    CHECKF(tree_bytes(bcapdir) <= b_total, "directory bytes %llu over cap %llu",
           (unsigned long long) tree_bytes(bcapdir), (unsigned long long) b_total);
    CHECK(entry_files(bcapdir).size() == 2);
    {
        fake_backend be(bo);
        q4::convo    cv(be, bcb, quiet());
        cv.load();
        CHECK(cv.kept() == 2);
    }
    {
        fake_backend be(bo);
        q4::convo    cv(be, bca, quiet());
        cv.load();
        CHECK(cv.kept() == 0);
    }

    // damaged entry is skipped, the others in the directory are read
    const std::filesystem::path bad_dir = base / "bad";
    q4::convo_options oo = keep_opts();
    oo.dir              = utf8(bad_dir);
    oo.key              = "bad-key";
    {
        fake_backend be(bo);
        q4::convo    cv(be, oo, quiet());
        ask(be, cv, a1, 5);
        cv.save();
    }
    auto dfiles = entry_files(bad_dir);
    CHECK(dfiles.size() == 1);
    if (dfiles.size() == 1) {
        const std::vector<uint8_t> good = slurp(dfiles[0]);
        CHECKF(good.size() > 32, "entry too small");
        std::vector<uint8_t> bad = good;
        bad.back() ^= 0x5a;
        spit(dfiles[0], bad);
        lines.clear();
        {
            fake_backend be(bo);
            q4::convo    cv(be, oo, into(lines));
            cv.load();
            CHECK(cv.kept() == 0);
        }
        CHECK(has_line(lines, "not read"));
        spit(dfiles[0], std::vector<uint8_t>(good.begin(), good.begin() + (ptrdiff_t) (good.size() / 2)));
        lines.clear();
        {
            fake_backend be(bo);
            q4::convo    cv(be, oo, into(lines));
            cv.load();
            CHECK(cv.kept() == 0);
        }
        CHECK(has_line(lines, "not read"));
    }

    // concurrent writers to one namespace: unique temp files, both records survive
    const std::filesystem::path conc = base / "concurrent";
    q4::convo_options co = keep_opts();
    co.dir              = utf8(conc);
    co.key              = "concurrent-key";
    auto writer = [&](uint64_t seed) {
        fake_backend::options bx;
        bx.n_vocab = V;
        fake_backend be(bx);
        q4::convo    cv(be, co, quiet());
        ask(be, cv, cat({TURN}, run_of(seed, 30)), 4);
        cv.save();
    };
    std::thread t1(writer, 130), t2(writer, 131);
    t1.join();
    t2.join();
    CHECK(entry_files(conc).size() == 2);
    {
        fake_backend be(bo);
        q4::convo    cv(be, co, quiet());
        cv.load();
        CHECK(cv.kept() == 2);
    }
    std::filesystem::remove_all(base, ec);
}

// --- the shared directory's portable identity --------------------------------------------------------------------

// Two identical local copies at different paths/inodes must share the directory namespace; approved
// members use their SHA-256, unapproved local files the host-independent content sample.
void test_portable_identity() {
    const std::string path = "bench/qwen4moe/q4tiny-full.gguf";
    std::error_code   ec;
    if (!std::filesystem::exists(path, ec)) {
        std::printf("portable id %s is absent (tools/qwen4/make_tiny_gguf.py writes it): skipped\n", path.c_str());
        g_skipped = true;
        return;
    }
    const std::filesystem::path base = scratch() / "portable";
    std::filesystem::remove_all(base, ec);
    const std::filesystem::path a = base / "a" / "q4tiny-full.gguf";
    const std::filesystem::path b = base / "b" / "q4tiny-full.gguf";
    const std::filesystem::path c = base / "c" / "q4tiny-full.gguf";
    std::filesystem::create_directories(a.parent_path(), ec);
    std::filesystem::create_directories(b.parent_path(), ec);
    std::filesystem::create_directories(c.parent_path(), ec);
    const std::vector<uint8_t> bytes = slurp(path);
    spit(a, bytes);
    spit(b, bytes);
    std::vector<uint8_t> changed = bytes;
    changed.back() ^= 0x5a;
    spit(c, changed);
    const auto va = q4::check::verify_local_model_files(utf8(a), {}, "", "", "");
    const auto vb = q4::check::verify_local_model_files(utf8(b), {}, "", "", "");
    const auto vc = q4::check::verify_local_model_files(utf8(c), {}, "", "", "");
    CHECKF(va.ok && vb.ok && vc.ok, "verify copies: %s / %s / %s", va.error.c_str(), vb.error.c_str(),
           vc.error.c_str());
    if (va.ok && vb.ok && vc.ok) {
        const std::string pa = maya::exec::compute_verified_saved_state_identity(va, false, nullptr, true);
        const std::string pb = maya::exec::compute_verified_saved_state_identity(vb, false, nullptr, true);
        const std::string pc = maya::exec::compute_verified_saved_state_identity(vc, false, nullptr, true);
        const std::string la = maya::exec::compute_verified_saved_state_identity(va, false);
        const std::string lb = maya::exec::compute_verified_saved_state_identity(vb, false);
        CHECK(pa.size() == 64 && pa == pb);
        CHECK(pa != pc);
        CHECK(la != lb);
    }
    std::filesystem::remove_all(base, ec);
}

// --- the CPU reference: bit for bit ------------------------------------------------------------------------------

std::vector<float> fresh(q4::backend & be, const ids_t & ids) {
    const int32_t       s = be.seq_new();
    std::vector<float>  lg;
    q4::append_options ao;
    ao.logits     = q4::logits_mode::last;
    ao.logits_out = &lg;
    q4::seq_input in;
    in.n      = (int64_t) ids.size();
    in.tokens = ids.data();
    be.append(s, in, ao);
    be.seq_free(s);
    return lg;
}

bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void test_cpu(const char * name) {
    const std::string path = std::string("bench/qwen4moe/q4tiny-") + name + ".gguf";
    std::error_code   ec;
    if (!std::filesystem::exists(path, ec)) {
        std::printf("cpu %-8s %s is absent (tools/qwen4/make_tiny_gguf.py writes it): skipped\n", name, path.c_str());
        g_skipped = true;
        return;
    }
    std::unique_ptr<q4::model> m = q4::model::load(path);
    const uint32_t             Vm = m->hp().n_vocab;
    q4::cpu_backend_options    co;
    co.n_threads = 2;
    co.n_ctx     = 256;
    co.n_seq_max = 2;
    co.n_ubatch  = 5;
    auto      be = q4::make_cpu_backend(*m, co);
    auto      tk = [&](uint64_t seed, size_t n) {
        ids_t v;
        for (size_t i = 0; i < n; ++i) {
            v.push_back((int32_t) (16 + q4test::splitmix(seed * 7919 + i) % (Vm - 32)));
        }
        return v;
    };
    const std::filesystem::path file = scratch() / (std::string("cpu_") + name + ".bin");
    std::filesystem::remove(file, ec);
    q4::convo_options o;
    o.points_max    = 6;
    o.every         = 16;
    o.written_every = 4;
    o.keep_max      = 3;  // (the file holds 3: the live one, the parent's copy, the worker)
    o.keep_min      = 8;
    o.file          = utf8(file);
    o.key           = std::string("cpu ") + name;
    const ids_t a1  = tk(1, 41);
    const ids_t b1  = cat(head(a1, 20), tk(2, 17));  // a worker: shares 20 tokens
    answer      ra, rb;
    {
        q4::convo cv(*be, o, quiet());
        ra = ask(*be, cv, a1, 7, {}, 7);
        CHECKF(same(ra.first, fresh(*be, a1)), "%s: the first prompt", name);
        rb = ask(*be, cv, b1, 7, {}, 7);
        CHECKF(rb.reused == 16, "%s: the worker reused %lld", name, (long long) rb.reused);
        CHECKF(same(rb.first, fresh(*be, b1)), "%s: the worker", name);
        const ids_t a2 = cat(cat(a1, head(ra.T, 6)), tk(3, 5));
        answer      x  = ask(*be, cv, a2, 3, {}, 3);
        CHECKF(x.reused == (int64_t) a1.size() + 6, "%s: the parent reused %lld", name, (long long) x.reused);
        CHECKF(same(x.first, fresh(*be, a2)), "%s: the parent taken back", name);
        // inside the answer, from a written-token point
        const ids_t a3 = cat(cat(a1, head(ra.T, 5)), tk(4, 2));
        answer      y  = ask(*be, cv, a3, 2, {}, 3);
        CHECKF(y.reused == (int64_t) a1.size() + 4, "%s: inside the answer, reused %lld", name, (long long) y.reused);
        CHECKF(same(y.first, fresh(*be, a3)), "%s: from a written-token point", name);
        cv.save();
    }
    {
        auto      be2 = q4::make_cpu_backend(*m, co);  // another start
        q4::convo cv(*be2, o, quiet());
        cv.load();
        CHECKF(cv.kept() == 3, "%s: %zu read from the file", name, cv.kept());
        const ids_t b2 = cat(cat(b1, head(rb.T, 6)), tk(5, 4));
        answer      z  = ask(*be2, cv, b2, 2, {}, 5);
        CHECKF(z.reused == (int64_t) b1.size() + 6, "%s: the worker from the file reused %lld", name,
               (long long) z.reused);
        CHECKF(same(z.first, fresh(*be2, b2)), "%s: the worker from the file", name);
    }
    std::filesystem::remove(file, ec);
}

// cold: reuse off for a request (a cold measurement) - every prompt read from 0, the state and its points still kept
void test_cold() {
    fake_backend::options bo;
    bo.n_vocab = V;
    fake_backend      be(bo);
    q4::convo_options o = keep_opts();
    q4::convo         cv(be, o, quiet());
    const ids_t       p = cat(cat({TURN}, run_of(90, 30)), cat({TURN}, run_of(91, 10)));
    answer            a = ask(be, cv, p, 4);
    CHECK(a.reused == 0);
    // the same prompt, cold: read from 0 although the live state holds it, and the same tokens
    const int64_t c0 = be.computed;
    answer        b  = ask(be, cv, p, 4, {}, 0, true);
    CHECKF(b.reused == 0, "a cold request reused %lld", (long long) b.reused);
    CHECKF(be.computed - c0 == (int64_t) p.size() + 3, "a cold request computed %lld inputs, not the whole prompt",
           (long long) (be.computed - c0));
    consistent(be, cv, p, b, "cold");
    CHECKF(b.T == a.T, "a cold request wrote other tokens than the warm one");
    CHECK(cv.kept() == 1);  // the conversation it cut was set aside, not dropped
    // its points were planned as usual: the next warm request goes on from the prompt's end
    answer c = ask(be, cv, p, 4);
    CHECKF(c.reused == (int64_t) p.size() - 1, "after a cold request a warm one reused %lld", (long long) c.reused);
    consistent(be, cv, p, c, "warm after cold");
    // a kept conversation is not taken back either, even when the prompt goes on from it: the same requests with
    // reuse on take it back (42 + 3 tokens), the cold run reads from 0
    auto extend = [&](bool cold) {
        fake_backend::options bx;
        bx.n_vocab = V;
        fake_backend bex(bx);
        q4::convo    cvx(bex, o, quiet());
        answer       a1 = ask(bex, cvx, p, 4);
        ask(bex, cvx, cat({TURN}, run_of(92, 12)), 3);  // (another conversation sets it aside)
        CHECKF(cvx.kept() == 1, "%s: %zu conversations kept", cold ? "cold" : "warm", cvx.kept());
        const ids_t   ext = cat(cat(p, head(a1.T, 3)), run_of(93, 6));  // past the kept conversation's end
        const int64_t c0  = bex.computed;
        answer        e   = ask(bex, cvx, ext, 3, {}, 0, cold);
        if (cold) {
            CHECKF(e.reused == 0, "a cold request took a kept conversation back (%lld)", (long long) e.reused);
            CHECKF(bex.computed - c0 == (int64_t) ext.size() + 2,
                   "%s: a cold request computed %lld inputs, not the whole prompt", cold ? "cold" : "warm",
                   (long long) (bex.computed - c0));
        } else {
            CHECKF(e.reused == (int64_t) p.size() + 3,
                   "a warm request did not take the kept conversation back (%lld)", (long long) e.reused);
        }
        consistent(bex, cvx, ext, e, cold ? "cold on a kept conversation" : "warm on a kept conversation");
        return e.T;
    };
    CHECKF(extend(false) == extend(true), "a cold request wrote other tokens than the warm one");
    // with no keep at all the live conversation is dropped: no kept copy, and the next prompt reads from 0
    q4::convo_options o2 = o;
    o2.keep_max          = 0;
    o2.keep_min          = 100000;
    fake_backend be2(bo);
    q4::convo    cv2(be2, o2, quiet());
    ask(be2, cv2, p, 3);
    answer e = ask(be2, cv2, p, 3, {}, 0, true);
    CHECK(e.reused == 0 && cv2.kept() == 0);
    consistent(be2, cv2, p, e, "cold without keep");
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    struct part {
        const char * name;
        void (*fn)();
    };
    const part parts[] = {
        {"kinds", test_kinds},   {"budget peak", test_budget_peak}, {"kept", test_kept},
        {"pause keep", test_pause_keep}, {"long answer", test_long_answer}, {"file", test_file},
        {"slot env", test_slot_env}, {"dir", test_dir}, {"portable id", test_portable_identity},
        {"cold", test_cold},
        {"cpu full", [] { test_cpu("full"); }},  {"cpu split", [] { test_cpu("split"); }},
        {"cpu sparse", [] { test_cpu("sparse"); }}, {"cpu wide", [] { test_cpu("wide"); }},
    };
    for (const part & p : parts) {
        const int  f0 = g_fail, c0 = g_checks;
        const auto t  = std::chrono::steady_clock::now();
        try {
            p.fn();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "FAIL %s: exception: %s\n", p.name, e.what());
            ++g_fail;
        }
        std::printf("%-12s %4d checks, %d failed, %.2f s\n", p.name, g_checks - c0, g_fail - f0,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    }
    std::error_code ec;
    std::filesystem::remove_all(scratch(), ec);
    std::printf("test_convo: %d checks, %d failed, %.2f s\n", g_checks, g_fail,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_fail ? 1 : (g_skipped ? 77 : 0);
}
