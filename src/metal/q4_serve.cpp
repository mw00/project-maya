// src/metal/q4_serve.cpp - maya-metal-q4 --serve: the serve protocol serve/server.py drives its engines with, for
// Qwen4-35B-A3B on the Metal engine.  The loop is mm3_serve.cpp's (the MiniMax Metal engine); the keys, the INFO
// facts and the conversation cache are the ones the server's Qwen4 chat layer (serve/qwen4moe_chat.py) reads and
// sends, so one config with this program as its "exe" serves the model.
//
//   in:  GEN <max_new> [key=value ...] <id,id,...>   STOP   PAUSE [keep]   WRAP   QUIT
//   out: INFO ... / NOTE ... / READY <ctx> stop pause, then per request PP ..., T <id> ... (each followed by its
//        LP line with logprobs=), STAT ..., DONE ...
//        (a refused request: ERR <message> and DONE 0 ... cancel)
//
// The conversation cache.  The K, V and indexer caches are positional, so they are cut by moving the position.  The
// 30 Gated DeltaNet layers and the PLE conv window keep a fixed-size state that cannot be rewound: going back to
// position p needs a copy of it taken at p (Q4Snapshot).  The live state is kept after every request (the prompt
// and what was written, the last written token not read).  Restore points are taken while a prompt is read: before
// its last token, at the end of its first turn (or the server's shared=), at its last turn token, at the server's
// marks= and tail=, every MAYA_Q4_SNAPSHOT_EVERY prompt tokens, and every MAYA_Q4_SNAPSHOT_WRITTEN written tokens.
// A new prompt goes on from the live state when that is a prefix of it, else from the furthest point whose tokens
// are a prefix of it.  At most MAYA_Q4_SNAPSHOTS points are held (8), the least recently used given up first.  A
// point is good only while the cells under it are unchanged, so every point past the position a prompt goes back
// to is given up with it.
//
// The thinking budget: think_budget / think_end (the hard close), think_end_also, WRAP, and the soft close at a
// sentence's or line's end (think_soft with the server's tables), all in the decode, so a close never restarts the
// request.  Sampling is the shared chain (sampler.cpp).  logprobs=<n> adds an LP line after each T (PROTOCOL.md 4.5).
// Not here: pictures (GENI is refused), drafting (the spec keys are read and change nothing), several conversations
// at once.
#include "q4_metal.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef MAYA_VERSION
#define MAYA_VERSION "dev"
#endif

namespace maya::metal {

namespace {

long long env_ll(const char* k, long long def) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoll(v) : def;
}

// "1,2,3" -> ids; false when a part is not a whole number
bool parse_list(const std::string& s, std::vector<long long>& out) {
    out.clear();
    for (size_t at = 0; at < s.size();) {
        char* end = nullptr;
        const long long v = std::strtoll(s.c_str() + at, &end, 10);
        if (end == s.c_str() + at) return false;
        out.push_back(v);
        at = (size_t) (end - s.c_str());
        if (at < s.size()) {
            if (s[at] != ',') return false;
            ++at;
        }
    }
    return true;
}

bool whole(const std::string& s, long long& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtoll(s.c_str(), &end, 10);
    return *end == '\0';
}

bool real(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtof(s.c_str(), &end);
    return *end == '\0' && std::isfinite(out);
}

constexpr long long kLogprobsMax = 20;   // INFO logprobs=: the most alternatives an LP line lists (the server's most)
constexpr double kLogprobFloor = -9999.0;   // a token with no chance (the server's LOGPROB_FLOOR)

// "LP <id> <logprob>[ <id>:<logprob>]..." (PROTOCOL.md 4.5): the log-softmax of the row after the logit bias and the
// penalties, at temperature 1, over the whole vocabulary; the n most likely tokens that have a chance, most likely
// first, a tie to the lower id
std::string lp_line(const std::vector<float>& row, int32_t t, long long n) {
    double mx = -INFINITY;
    for (const float v : row)
        if (v > mx) mx = v;
    double sum = 0.0;
    for (const float v : row)
        if (std::isfinite(v)) sum += std::exp((double) v - mx);
    const double lse = mx + std::log(sum);
    auto lp = [&](int32_t id) {
        const float v = row[(size_t) id];
        return std::isfinite(v) ? std::max(kLogprobFloor, (double) v - lse) : kLogprobFloor;
    };
    std::vector<int32_t> top;   // the best n so far, best first
    for (int32_t id = 0; id < (int32_t) row.size() && n > 0; ++id) {
        const float v = row[(size_t) id];
        if (!std::isfinite(v) || ((long long) top.size() == n && v <= row[(size_t) top.back()])) continue;
        size_t at = top.size();
        while (at > 0 && row[(size_t) top[at - 1]] < v) --at;   // (an equal figure keeps the lower id first)
        top.insert(top.begin() + (long) at, id);
        if ((long long) top.size() > n) top.pop_back();
    }
    char buf[48];
    std::snprintf(buf, sizeof buf, "LP %d %.6f", t, lp(t));
    std::string out = buf;
    for (const int32_t id : top) {
        std::snprintf(buf, sizeof buf, " %d:%.6f", id, lp(id));
        out += buf;
    }
    return out;
}

bool has(const std::vector<int32_t>& sorted, int32_t t) { return std::binary_search(sorted.begin(), sorted.end(), t); }

// stdin on its own thread: STOP / PAUSE / WRAP act at once (a running request sees them), the rest queue up
struct Input {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    std::atomic<bool> stop{false}, wrap{false};
    bool eof = false;

    void run() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.empty()) continue;
            if (line == "STOP" || line.rfind("STOP ", 0) == 0 || line == "PAUSE" || line.rfind("PAUSE ", 0) == 0) {
                stop.store(true);   // (PAUSE is STOP here: the live state is kept after every request)
                continue;
            }
            if (line == "WRAP") {
                wrap.store(true);
                continue;
            }
            if (line == "QUIT") stop.store(true);
            if (line.rfind("GEN", 0) == 0) {   // a STOP or WRAP read before this line was for a request before it
                stop.store(false);
                wrap.store(false);
            }
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(line);
            cv.notify_all();
        }
        stop.store(true);
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_all();
    }
    bool next(std::string& line) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        line = std::move(q.front());
        q.pop_front();
        return true;
    }
};

struct Request {
    long long max_new = 0;
    std::vector<int32_t> prompt;
    Sampling sp;
    long long think_budget = 0, think_soft = -1;
    int32_t think_end = -1, think_end_also = -1;
    std::vector<int32_t> think_stop, think_weak, think_dig, stop_ids;   // sorted
    std::vector<long long> marks;
    long long tail = 0, shared = 0;
    long long logprobs = -1;   // -1: no LP lines; 0..kLogprobsMax: an LP line after each T with that many alternatives
    bool cold = false;
};

struct Point {
    Q4Snapshot snap;
    uint64_t used = 0;
    bool root = false;   // the end of the first turn: given up last
};

struct Server {
    Q4Metal& model;
    Input in;
    std::vector<int32_t> eos;          // the end set, sorted
    std::vector<Point> points;
    uint64_t tick = 0;
    size_t max_points = 8;
    long long every = 4096, written_every = 1024;
    int chunk = 256;                   // prompt tokens a forward() takes
    bool no_reuse = false;

    void done_refused(size_t n) {
        std::printf("DONE 0 %zu 0.0 0.0 cancel 0 0 0 0 0\n", n);
        std::fflush(stdout);
    }
    void refuse(const std::string& m, size_t n = 0) {
        std::printf("ERR %s\n", m.c_str());
        done_refused(n);
    }

    // ---- the request line
    bool parse(const std::string& line, Request& r, std::string& e) {
        std::istringstream ss(line);
        std::string cmd, tok, ids_s, mx;
        ss >> cmd >> mx;
        const long long n_vocab = model.geometry().n_vocab;
        bool any_key = false, greedy_req = false, seeded = false;
        long long pen_n = 64;
        float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
        auto id_list = [&](const std::string& k, const std::string& v, std::vector<int32_t>& out) {
            std::vector<long long> l;
            if (!v.empty() && !parse_list(v, l)) {
                e = "malformed " + k + " '" + v + "'";
                return false;
            }
            out.clear();
            for (const long long t : l) {
                if (t < 0 || t >= n_vocab) {
                    e = k + ": token " + std::to_string(t) + " is outside the vocabulary";
                    return false;
                }
                out.push_back((int32_t) t);
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            return true;
        };
        auto one_id = [&](const std::string& k, const std::string& v, int32_t& out) {
            long long t = 0;
            if (!whole(v, t) || t < 0 || t >= n_vocab) {
                e = k + " '" + v + "' is not a token of the vocabulary";
                return false;
            }
            out = (int32_t) t;
            return true;
        };
        auto num = [&](const std::string& k, const std::string& v, float& out) {
            if (real(v, out)) return true;
            e = k + " '" + v + "' is not a finite number";
            return false;
        };
        auto count = [&](const std::string& k, const std::string& v, long long lo, long long& out) {
            if (whole(v, out) && out >= lo) return true;
            e = k + " '" + v + "' is not a whole number of " + std::to_string(lo) + " or more";
            return false;
        };
        std::vector<std::string> fields;
        while (ss >> tok) fields.push_back(tok);
        if (fields.empty()) {
            e = "malformed GEN line: no token ids";
            return false;
        }
        ids_s = fields.back();
        fields.pop_back();
        for (const std::string& f : fields) {
            const size_t eq = f.find('=');
            if (eq == std::string::npos || eq == 0) {
                e = "malformed GEN line: '" + f + "' is not key=value";
                return false;
            }
            const std::string k = f.substr(0, eq), v = f.substr(eq + 1);
            long long w = 0;
            if (k == "temperature") {
                if (!num(k, v, r.sp.temperature)) return false;
                if (r.sp.temperature <= 0.0f) greedy_req = true;
                else any_key = true;
            } else if (k == "top_p") {
                if (!num(k, v, r.sp.top_p)) return false;
                any_key = true;
            } else if (k == "top_k") {
                if (!count(k, v, LLONG_MIN, w)) return false;
                r.sp.top_k = w <= 0 || w >= n_vocab ? 0 : (int) w;
                any_key = true;
            } else if (k == "min_p") {
                if (!num(k, v, r.sp.min_p)) return false;
                any_key = true;
            } else if (k == "seed") {
                if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos) {
                    e = "seed '" + v + "' is not a whole number";
                    return false;
                }
                uint64_t s = 0;
                for (const char c : v) s = s * 10u + (uint64_t) (c - '0');   // modulo 2^64
                r.sp.seed = s;
                seeded = true;
            } else if (k == "penalty_last_n") {
                if (!count(k, v, -1, pen_n)) return false;
            } else if (k == "penalty_repeat") {
                if (!num(k, v, pen_repeat)) return false;
                if (pen_repeat <= 0.0f) {
                    e = "penalty_repeat must be above 0";
                    return false;
                }
            } else if (k == "penalty_freq") {
                if (!num(k, v, pen_freq)) return false;
            } else if (k == "penalty_present") {
                if (!num(k, v, pen_present)) return false;
            } else if (k == "logit_bias") {   // <id>:<bias>,... - -100 or below bans the token
                for (size_t at = 0; at < v.size();) {
                    size_t end = v.find(',', at);
                    if (end == std::string::npos) end = v.size();
                    const std::string e1 = v.substr(at, end - at);
                    const size_t colon = e1.find(':');
                    char* p1 = nullptr;
                    char* p2 = nullptr;
                    const long long id = colon == std::string::npos ? -1 : std::strtoll(e1.c_str(), &p1, 10);
                    const float b = colon == std::string::npos ? 0.0f : std::strtof(e1.c_str() + colon + 1, &p2);
                    if (id < 0 || id >= n_vocab || p1 != e1.c_str() + colon || p2 == nullptr || *p2 != '\0' ||
                        std::isnan(b)) {
                        e = "malformed logit_bias entry '" + e1 + "'";
                        return false;
                    }
                    r.sp.bias.emplace_back((int32_t) id, b <= -100.0f ? -INFINITY : b);
                    at = end + 1;
                }
            } else if (k == "think_budget") {
                if (!count(k, v, 0, r.think_budget)) return false;
            } else if (k == "think_end") {
                if (!one_id(k, v, r.think_end)) return false;
            } else if (k == "think_end_also") {
                if (!one_id(k, v, r.think_end_also)) return false;
            } else if (k == "think_soft") {
                if (!count(k, v, 0, r.think_soft)) return false;
            } else if (k == "think_stop") {
                if (!id_list(k, v, r.think_stop)) return false;
            } else if (k == "think_weak") {
                if (!id_list(k, v, r.think_weak)) return false;
            } else if (k == "think_dig") {
                if (!id_list(k, v, r.think_dig)) return false;
            } else if (k == "stop_ids") {
                if (!id_list(k, v, r.stop_ids)) return false;
            } else if (k == "marks") {
                if (!parse_list(v, r.marks)) {
                    e = "malformed marks '" + v + "'";
                    return false;
                }
            } else if (k == "tail") {
                if (!count(k, v, LLONG_MIN, r.tail)) return false;
            } else if (k == "shared") {
                if (!count(k, v, LLONG_MIN, r.shared)) return false;
            } else if (k == "logprobs") {
                if (!whole(v, r.logprobs) || r.logprobs < 0 || r.logprobs > kLogprobsMax) {
                    e = "logprobs '" + v + "' is not a whole number from 0 to " + std::to_string(kLogprobsMax);
                    return false;
                }
            } else if (k == "cold") {
                if (v != "0" && v != "1") {
                    e = "cold must be 0 or 1";
                    return false;
                }
                r.cold = v == "1";
            }
            // any other key: not this engine's (the calibration's, another engine's, a later one), ignored
        }
        if (any_key) r.sp.greedy = false;
        if (greedy_req) r.sp.greedy = true;
        if (!r.sp.greedy && !seeded) {   // no seed: a fresh one for this request
            std::random_device rd;
            r.sp.seed = ((uint64_t) rd() << 32) ^ (uint64_t) rd();
        }
        if (pen_n < 0 || pen_n > INT_MAX) pen_n = INT_MAX;
        if (pen_n > 0 && (pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f)) {
            r.sp.pen_n = (int) pen_n;
            r.sp.pen_repeat = pen_repeat;
            r.sp.pen_freq = pen_freq;
            r.sp.pen_present = pen_present;
        }
        std::vector<long long> ids;
        if (!parse_list(ids_s, ids) || ids.empty()) {
            e = "malformed GEN line: the token ids";
            return false;
        }
        for (const long long t : ids) {
            if (t < 0 || t >= n_vocab) {
                e = "token " + std::to_string(t) + " out of range [0, " + std::to_string(n_vocab) + ")";
                return false;
            }
            r.prompt.push_back((int32_t) t);
        }
        if (!whole(mx, r.max_new) || r.max_new < 1) {
            e = "max_new '" + mx + "' is not a whole number of 1 or more";
            return false;
        }
        const long long room = model.max_context() - (long long) r.prompt.size();
        if (room <= 0) {
            e = "the prompt (" + std::to_string(r.prompt.size()) + " tokens) fills the context (" +
                std::to_string(model.max_context()) + ")";
            return false;
        }
        r.max_new = std::min(r.max_new, room);
        return true;
    }

    void gen(const std::string& line) {
        if (line.rfind("GENI", 0) == 0)
            return refuse("maya-metal-q4 serves text only (the vision tower is not wired on this backend yet)");
        Request r;
        std::string e;
        if (!parse(line, r, e)) return refuse(e, r.prompt.size());
        run(r);
    }

    // ---- restore points
    Point* find_point(int64_t pos) {
        for (Point& p : points)
            if (p.snap.pos == pos) return &p;
        return nullptr;
    }
    void take_point(bool root) {
        if (max_points == 0) return;
        if (Point* have = find_point(model.position())) {
            have->used = ++tick;
            have->root = have->root || root;
            return;
        }
        if (points.size() >= max_points) {   // the least recently used goes, a root point last
            size_t worst = 0;
            for (size_t i = 1; i < points.size(); ++i)
                if (std::make_pair(points[i].root, points[i].used) < std::make_pair(points[worst].root, points[worst].used))
                    worst = i;
            points.erase(points.begin() + (long) worst);
        }
        points.emplace_back();
        model.snapshot_save(points.back().snap);
        points.back().used = ++tick;
        points.back().root = root;
    }
    void drop_points_after(int64_t pos) {
        points.erase(std::remove_if(points.begin(), points.end(), [&](const Point& p) { return p.snap.pos > pos; }),
                     points.end());
    }
    double kv_used_mib() const {
        return ((double) model.position() * (double) model.stats().token_state_bytes +
                (double) model.snapshot_bytes() * (double) (1 + points.size())) / 1048576.0;
    }

    // ---- one request
    void run(Request& r) {
        const std::vector<int32_t>& prompt = r.prompt;
        const int n_vocab = model.geometry().n_vocab;
        const size_t n = prompt.size();
        std::string e;
        const char* finish = "length";
        const auto t0 = std::chrono::steady_clock::now();
        auto fail = [&](const std::string& m, long long produced) {
            model.reset();
            points.clear();
            std::printf("ERR %s\n", m.c_str());
            std::printf("DONE %lld %zu 0.0 0.0 cancel 0 0 0 0 0\n", produced, n);
            std::fflush(stdout);
        };

        // where the prompt goes on from: the live state, else the furthest point under the common prefix
        size_t reuse = 0;
        if (!r.cold && !no_reuse) {
            const std::vector<int32_t>& live = model.tokens();
            size_t common = 0;
            while (common < live.size() && common < n && live[common] == prompt[common]) ++common;
            const size_t most = std::min(common, n - 1);   // one token at least is read, for the logits
            if (live.size() == common && live.size() <= most) {
                reuse = live.size();
            } else {
                Point* best = nullptr;
                for (Point& p : points)
                    if (p.snap.pos > 0 && (size_t) p.snap.pos <= most && (!best || p.snap.pos > best->snap.pos))
                        best = &p;
                if (best && model.snapshot_restore(best->snap)) {
                    best->used = ++tick;
                    reuse = (size_t) best->snap.pos;
                }
            }
        }
        if (reuse == 0) model.reset();
        drop_points_after((int64_t) reuse);

        // the points this read takes, by priority: before the last token, the root, the last turn, the server's,
        // then every `every` tokens from the end back; the first max_points of them
        std::vector<std::pair<size_t, bool>> plan;   // (position, root)
        auto want = [&](long long p, bool root) {
            if (p <= (long long) reuse || p < 1 || p > (long long) n - 1 || plan.size() >= max_points) return;
            for (auto& q : plan)
                if (q.first == (size_t) p) {
                    q.second = q.second || root;
                    return;
                }
            plan.emplace_back((size_t) p, root);
        };
        want((long long) n - 1, false);
        const int32_t turn = model.geometry().im_start;
        long long second = 0, last = 0;
        if (turn >= 0) {
            int seen = 0;
            for (size_t i = 0; i < n; ++i)
                if (prompt[i] == turn) {
                    if (++seen == 2) second = (long long) i;
                    last = (long long) i;
                }
        }
        want(r.shared > 0 ? r.shared : second, true);
        want(last, false);
        for (const long long m : r.marks) want(m, false);
        want(r.tail, false);
        if (every > 0)
            for (long long p = ((long long) n - 1) / every * every; p > (long long) reuse; p -= every) want(p, false);
        std::sort(plan.begin(), plan.end());

        std::vector<float> logits;
        auto pp = [&](size_t read) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("PP %zu %zu %.1f %.1f %zu\n", read, n, ms, ms > 0 ? (read - reuse) * 1000.0 / ms : 0.0, reuse);
            std::fflush(stdout);
        };
        size_t next_plan = 0;
        for (size_t at = reuse; at + 1 < n;) {   // every prompt token but the last
            if (in.stop.load()) {
                finish = "cancel";   // what was read stays the live state
                break;
            }
            while (next_plan < plan.size() && plan[next_plan].first <= at) ++next_plan;
            size_t end = std::min(at + (size_t) chunk, n - 1);
            if (next_plan < plan.size()) end = std::min(end, plan[next_plan].first);
            if (!model.forward(std::vector<int32_t>(prompt.begin() + (long) at, prompt.begin() + (long) end), logits, e))
                return fail(e, 0);
            at = end;
            if (next_plan < plan.size() && plan[next_plan].first == at) take_point(plan[next_plan].second);
            pp(at);
        }
        long long produced = 0;
        auto t1 = std::chrono::steady_clock::now();
        const bool reading_done = std::strcmp(finish, "cancel") != 0;
        if (reading_done) {
            if (model.position() == (int64_t) n - 1 && n > 1) take_point(false);   // (also when all of it was reused)
            if (!model.forward({prompt.back()}, logits, e)) return fail(e, 0);
            pp(n);
            t1 = std::chrono::steady_clock::now();
        }

        Sampling& sp = r.sp;
        std::vector<int32_t> hist;   // the penalties' window: the prompt, then what was written
        if (sp.pen_n > 0) hist = prompt;
        bool in_think = r.think_budget > 0 && r.think_end >= 0;
        const bool soft = in_think && r.think_soft >= 0 && (!r.think_stop.empty() || !r.think_weak.empty());
        int32_t forced = -1, prev = prompt.back();
        std::string lp;   // the LP line of the token on_token writes next (a request with logprobs=)
        auto on_token = [&](int32_t t) -> bool {   // false: the request ends with this token
            std::printf("T %d\n", t);
            if (!lp.empty()) std::printf("%s\n", lp.c_str());   // right after its T, nothing between
            ++produced;
            if (sp.pen_n > 0) hist.push_back(t);
            if (in_think) {
                if (t == r.think_end || t == r.think_end_also) {
                    in_think = false;
                } else if (produced >= r.think_budget || in.wrap.load() ||
                           (soft && produced > r.think_soft &&
                            (has(r.think_stop, t) || (has(r.think_weak, t) && !has(r.think_dig, prev))))) {
                    forced = r.think_end;   // the next token closes the reasoning; the answer goes on
                    in_think = false;
                }
            }
            prev = t;
            if (produced % 8 == 0) {   // the Monitor's live counters
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                std::printf("STAT tok_s=%.2f ms_tok=%.2f kv_used=%.3f kv_cap=%.3f\n", produced / std::max(1e-9, el),
                            1000.0 * el / (double) produced, kv_used_mib(),
                            (double) model.stats().state_bytes / 1048576.0);
            }
            std::fflush(stdout);
            if (has(eos, t) || has(r.stop_ids, t)) {
                finish = "stop";
                return false;
            }
            if (in.stop.load()) {
                finish = "cancel";
                return false;
            }
            return produced < r.max_new;
        };
        if (reading_done) {
            if (in.stop.load()) {
                finish = "cancel";
            } else {
                for (int32_t fed = -1;;) {
                    if (fed >= 0) {   // (on_token checked STOP: the last token written is never read)
                        if (!model.forward({fed}, logits, e)) return fail(e, produced);
                        if (written_every > 0 && produced % written_every == 0) take_point(false);
                    }
                    int32_t t;
                    std::vector<float> row;   // the logits after the bias and the penalties
                    if (forced < 0 || r.logprobs >= 0) {
                        for (size_t v = 0; v < (size_t) n_vocab; ++v)
                            if (!std::isfinite(logits[v])) return fail("non-finite logits", produced);
                        row = adjusted(logits, sp, hist);
                    }
                    if (forced >= 0) {
                        t = forced;
                        forced = -1;
                    } else {
                        t = pick_adjusted(row, sp);
                    }
                    if (r.logprobs >= 0) lp = lp_line(row, t, r.logprobs);
                    sp.counter += 1;
                    if (!on_token(t)) break;
                    fed = t;
                }
            }
        }
        const auto t2 = std::chrono::steady_clock::now();
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0\n", produced, n,
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count(), finish, reuse);
        std::fflush(stdout);
        const double ps = std::chrono::duration<double>(t1 - t0).count();
        const double ds = std::chrono::duration<double>(t2 - t1).count();
        std::fprintf(stderr,
                     "maya-metal-q4: prompt %zu tokens (%zu reused) in %.2f s, %lld tokens written in %.2f s "
                     "(%.2f tok/s), %s, %zu restore points\n",
                     n, reuse, ps, produced, ds, produced > 0 ? produced / std::max(1e-9, ds) : 0.0, finish,
                     points.size());
    }
};

}  // namespace

int q4_serve(Q4Metal& model, const std::vector<std::string>& args) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Server s{model, {}, {}, {}};
    const Q4Geometry& g = model.geometry();
    s.eos = g.eog;
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == "--eos") {   // replaces the end set
            std::vector<long long> l;
            if (!parse_list(args[i + 1], l) || l.empty()) {
                std::fprintf(stderr, "maya-metal-q4: --eos takes token ids, id,id,...\n");
                return 2;
            }
            s.eos.clear();
            for (const long long t : l) {
                if (t < 0 || t >= g.n_vocab) {
                    std::fprintf(stderr, "maya-metal-q4: --eos %lld is outside the vocabulary\n", t);
                    return 2;
                }
                s.eos.push_back((int32_t) t);
            }
            std::sort(s.eos.begin(), s.eos.end());
            s.eos.erase(std::unique(s.eos.begin(), s.eos.end()), s.eos.end());
        }
    s.chunk = model.ubatch();
    if (const char* c = std::getenv("MAYA_METAL_PP_CHUNK")) s.chunk = std::max(1, std::atoi(c));
    s.every = env_ll("MAYA_Q4_SNAPSHOT_EVERY", 4096);
    s.written_every = env_ll("MAYA_Q4_SNAPSHOT_WRITTEN", 1024);
    s.no_reuse = env_ll("MAYA_Q4_NO_REUSE", 0) != 0;
    // the points' two bounds: a count, and the bytes they hold together
    const double point_mib = (double) model.snapshot_bytes() / 1048576.0;
    const long long cap = std::max(0LL, env_ll("MAYA_Q4_SNAPSHOTS", 8));
    const long long budget_mib = std::max(0LL, env_ll("MAYA_Q4_SNAPSHOT_MIB", 2048));
    s.max_points = (size_t) std::min(cap, point_mib > 0 ? (long long) ((double) budget_mib / point_mib) : cap);

    const auto& st = model.stats();
    const int n_moe = g.n_layer;   // every trunk layer has a router
    std::string eos_s;
    for (const int32_t t : s.eos) eos_s += (eos_s.empty() ? "" : ",") + std::to_string(t);
    std::fprintf(stderr, "maya-metal-q4: %s (serve, context %lld); end ids %s; a restore point holds %.1f MiB, at most "
                         "%zu kept, one every %lld prompt and %lld written tokens%s\n",
                 MAYA_VERSION, (long long) model.max_context(), eos_s.empty() ? "none" : eos_s.c_str(), point_mib,
                 s.max_points, s.every, s.written_every, s.no_reuse ? "; reuse off (MAYA_Q4_NO_REUSE)" : "");
    std::printf("INFO engine=%s engine_kind=qwen4moe arch=qwen4exp backend=metal context=%lld kv=%s logit_bias=1 "
                "think_soft=1 logprobs=%lld vision=none spec=off mtp=0 lookup=0\n",
                MAYA_VERSION, (long long) model.max_context(), model.kv_f16() ? "f16" : "f32", kLogprobsMax);
    std::printf("INFO experts=%d expert_slots=%d ram_slots=0 kv_ctx=%lld kv_gb=%.3f kv_cap=%.3f vram_gb=%.1f "
                "path=resident%s%s\n",
                n_moe * g.n_expert, n_moe * g.n_expert, (long long) model.max_context(), st.state_bytes / 1e9,
                (double) st.state_bytes / 1048576.0, (st.weight_bytes + st.state_bytes) / 1e9,
                eos_s.empty() ? "" : " eos=", eos_s.c_str());
    std::printf("NOTE %s\n", model.describe().c_str());
    std::fprintf(stderr, "maya-metal-q4: session is up (serve, context %lld)\n", (long long) model.max_context());
    std::printf("READY %lld stop pause\n", (long long) model.max_context());
    std::fflush(stdout);
    std::thread reader([&] { s.in.run(); });
    reader.detach();   // blocked in getline until stdin closes; the process exits around it
    std::string line;
    auto quit = [] {
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(0);
    };
    while (s.in.next(line)) {
        if (line == "QUIT") quit();
        const std::string head = line.substr(0, line.find(' '));
        if (head == "GEN" || head == "GENI") {
            s.gen(line);
        } else {
            std::printf("ERR unsupported command '%s'\n", head.c_str());
            std::fflush(stdout);
        }
    }
    quit();
    return 0;
}

}  // namespace maya::metal
