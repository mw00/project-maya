// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Spec: docs/maya-core/spec/mongrelkv.md
// Project Maya - Maya-Core
//
// The protocol loop (q4_serve.h; docs/maya-core/PROTOCOL.md). The reader thread applies the control lines and queues
// the rest; the worker answers the queue in order and is the only writer of the protocol stream.

#include "src/exec/parallel_batch.h"
#include "src/exec/program.h"
#include "src/exec/state_tx_guards.h"
#include "q4_serve.h"

#include "q4_convo.h"
#include "q4_mmproj.h"
#include "q4_mongrelkv.h"
#include "q4_os.h"
#include "q4_sampler.h"
#include "q4_vision.h"
#include "src/vision/vision_live.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <istream>
#include <limits>
#include <map>
#include <mutex>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/poll.h>
#include <unistd.h>
#endif

#ifndef Q4_VERSION
#define Q4_VERSION "0.1.0-dev"
#endif

namespace q4 {

namespace {

// Finding 12: Record the process-startup standard std::cin streambuf pointer and an
// optional CLI-registered trusted pointer (bound right after std::ios::sync_with_stdio(false))
// so replacing std::cin.rdbuf(...) with an unknown blocking or foreign-pipe buffer is rejected.
std::streambuf * const        g_initial_std_cin_rdbuf = std::cin.rdbuf();
std::atomic<std::streambuf *> g_trusted_std_cin_rdbuf{nullptr};

}  // namespace

const char * engine_version() {
    return Q4_VERSION;
}

void register_trusted_std_cin_rdbuf(std::streambuf * sb) noexcept {
    g_trusted_std_cin_rdbuf.store(sb, std::memory_order_release);
}

namespace {

using clk = std::chrono::steady_clock;

double ms_between(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string strf(const char * f, ...) {
    va_list ap;
    va_start(ap, f);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    std::string s;
    if (n > 0) {
        s.resize((size_t) n + 1);
        std::vsnprintf(&s[0], s.size(), f, ap2);
        s.resize((size_t) n);
    }
    va_end(ap2);
    return s;
}

// a number for the protocol: plain decimal, never nan or inf (the server parses it with float())
std::string num(double v, int decimals) {
    if (!std::isfinite(v)) {
        v = 0.0;
    }
    return strf("%.*f", decimals, v);
}

// a message for an ERR line or the log: one line
std::string one_line(std::string s) {
    for (char & c : s) {
        if (c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    return s;
}

// --- parsing ---------------------------------------------------------------------------------------------------

bool is_space(char c) {
    return c == ' ' || c == '\t';
}

struct field {
    const char * b;
    const char * e;
    std::string  str() const { return std::string(b, e); }
    bool         is(const char * s) const {
        const char * p = b;
        for (; *s && p < e; ++s, ++p) {
            if (*s != *p) {
                return false;
            }
        }
        return *s == 0 && p == e;
    }
};

void split(const std::string & line, std::vector<field> & out) {
    out.clear();
    const char * p = line.data();
    const char * e = p + line.size();
    while (p < e) {
        while (p < e && is_space(*p)) {
            ++p;
        }
        const char * b = p;
        while (p < e && !is_space(*p)) {
            ++p;
        }
        if (p > b) {
            out.push_back(field{b, p});
        }
    }
}

// a decimal integer, the whole of [b, e)
bool to_i64(const char * b, const char * e, int64_t & v) {
    if (b == e) {
        return false;
    }
    bool neg = false;
    if (*b == '-' || *b == '+') {
        neg = *b == '-';
        ++b;
    }
    if (b == e) {
        return false;
    }
    uint64_t acc = 0;
    for (; b < e; ++b) {
        if (*b < '0' || *b > '9') {
            return false;
        }
        if (acc > 922337203685477580ull) {  // (2^63 - 1) / 10: one more digit could overflow
            return false;
        }
        acc = acc * 10 + (uint64_t) (*b - '0');
    }
    if (acc > (uint64_t) INT64_MAX) {
        return false;
    }
    v = neg ? -(int64_t) acc : (int64_t) acc;
    return true;
}

// a decimal integer of any number of digits, the whole of [b, e), saturated to int64's range
bool to_i64_sat(const char * b, const char * e, int64_t & v) {
    bool neg = false;
    if (b < e && (*b == '-' || *b == '+')) {
        neg = *b == '-';
        ++b;
    }
    if (b == e) {
        return false;
    }
    const uint64_t lim = neg ? (uint64_t) INT64_MAX + 1 : (uint64_t) INT64_MAX;
    uint64_t       acc = 0;
    for (; b < e; ++b) {
        if (*b < '0' || *b > '9') {
            return false;
        }
        const uint64_t d = (uint64_t) (*b - '0');
        acc              = acc > (lim - d) / 10 ? lim : acc * 10 + d;  // (stays at lim once there)
    }
    v = !neg ? (int64_t) acc : acc == lim ? INT64_MIN : -(int64_t) acc;
    return true;
}

// a seed: unsigned decimal digits only, any number of them, taken modulo 2^64 (unsigned arithmetic wraps so)
bool to_seed(const std::string & s, uint64_t & v) {
    if (s.empty()) {
        return false;
    }
    uint64_t acc = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        acc = acc * 10u + (uint64_t) (c - '0');
    }
    v = acc;
    return true;
}

// a float, the whole string (strtod's forms: 0.8, 1e-05, inf, nan)
bool to_f64(const std::string & s, double & v) {
    if (s.empty() || is_space(s[0])) {
        return false;
    }
    char * end = nullptr;
    v          = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
}

// a real number the sampler takes: finite once it is a float. A double past float's range would become an infinity
// in the cast (IEEE rounding; the C++ cast itself is undefined there), so it is refused before the cast.
bool to_finite_f32(const std::string & s, float & out) {
    double d = 0.0;
    if (!to_f64(s, d) || !std::isfinite(d) || std::fabs(d) > (double) std::numeric_limits<float>::max()) {
        return false;
    }
    out = (float) d;
    return std::isfinite(out);
}

// comma-separated ids, the whole of [b, e)
bool to_ids(const char * b, const char * e, std::vector<int32_t> & out, std::string & err) {
    out.clear();
    size_t n = 1;
    for (const char * p = b; p < e; ++p) {
        n += *p == ',';
    }
    out.reserve(n);
    const char * p = b;
    for (;;) {
        const char * q = p;
        while (q < e && *q != ',') {
            ++q;
        }
        int64_t v = 0;
        if (!to_i64(p, q, v) || v < INT32_MIN || v > INT32_MAX) {
            err = strf("'%.*s' (number %zu of the list) is not a token id", (int) std::min<ptrdiff_t>(q - p, 40), p,
                       out.size() + 1);
            out.clear();
            return false;
        }
        out.push_back((int32_t) v);
        if (q == e) {
            return true;
        }
        p = q + 1;
    }
}

// --- a request -------------------------------------------------------------------------------------------------

struct gen_req {
    bool                 geni    = false;
    std::string          pictures;  // GENI: the MMI1 file (read while the request runs; the server deletes it after)
    int64_t              max_new = 0;
    std::vector<int32_t> ids;
    int64_t              n_ids = 0;  // the DONE's prompt_tokens for a refusal: 0 while the ids are not counted
    sampling_params      sp;
    bool                 has_seed     = false;
    uint64_t             seed         = 0;
    int64_t              think_budget = -1;  // -1: none
    int32_t              think_open   = -1;  // -1: pre-opened (when think_end >= 0); >= 0: opening token id
    int32_t              think_end    = -1;  // -1: none
    int32_t              think_also   = -1;  // think_end_also: another id that ends the reasoning (-1: none)
    int64_t              think_soft   = -1;  // -1: none; the soft close (6.4): a boundary token past it ends it
    std::vector<int32_t> think_stop;         // the soft close's tables (6.4), ascending: a sentence's or line's end,
    std::vector<int32_t> think_weak;         // a bare . ! ? (only when the token before is not in think_dig),
    std::vector<int32_t> think_dig;          // and the tokens that end in a digit or a dot
    std::vector<int32_t> stop_ids;
    int32_t              logprobs = -1;      // -1: no LP lines
    bool                 cvec       = true;  // the control vector for this request (absent = on)
    bool                 ablate     = false; // the refusal direction: absent = --ablate-default (has_ablate)
    bool                 has_ablate = false; // the request carried ablate=0|1
    convo_marks          marks;              // marks= tail= shared= (7.4)
    bool                 cold = false;       // cold=1: reuse off for this request (every prompt read from 0)
    bool                 keep = true;        // keep=0: read-only prefix hit without evicting/overwriting kept slots (#1619)
    int32_t              slot = -1;          // slot=<N> / id_slot=<N>: -1 = auto, 0..n_par-1 = pin to slot (#1863)
    std::vector<std::vector<int32_t>> starts;  // starts= (3.2): the answer opens with one of these
    draft_params         draft;              // the start's drafting with this request's keys over it
    // MongrelKV per-request fields (all empty/default when disabled -> zero overhead)
    std::string          mk_path;
    std::string          mk_b64;
    bool                 mk_has_pos_offset = false;
    int64_t              mk_pos_offset     = 0;
    std::string          mk_tenant         = "default";
    bool                 mk_has_tenant     = false;
    bool                 mk_has_crc32      = false;
    uint32_t             mk_crc32          = 0;
    std::string          mk_sha256;
    std::string          cache_salt;

    bool has_mongrel_kv() const {
        return !mk_path.empty() || !mk_b64.empty() || mk_has_pos_offset || mk_has_tenant || mk_has_crc32 || !mk_sha256.empty();
    }

    void reset() {
        geni    = false;
        pictures.clear();
        max_new = 0;
        ids.clear();
        n_ids = 0;
        sp    = sampling_params();
        has_seed     = false;
        seed         = 0;
        think_budget = -1;
        think_open   = -1;
        think_end    = -1;
        think_also   = -1;
        think_soft   = -1;
        think_stop.clear();
        think_weak.clear();
        think_dig.clear();
        stop_ids.clear();
        logprobs = -1;
        cvec       = true;
        ablate     = false;
        has_ablate = false;
        marks      = convo_marks();
        cold       = false;
        keep       = true;
        slot       = -1;
        starts.clear();
        mk_path.clear();
        mk_b64.clear();
        mk_has_pos_offset = false;
        mk_pos_offset     = 0;
        mk_tenant         = "default";
        mk_has_tenant     = false;
        mk_has_crc32      = false;
        mk_crc32          = 0;
        mk_sha256.clear();
        cache_salt.clear();
    }
};

bool percent_decode_path(const std::string & in, std::string & out) {
    out.clear();
    out.reserve(in.size());
    auto hex_v = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%') {
            if (i + 2 >= in.size()) {
                return false;
            }
            const int hi = hex_v(in[i + 1]);
            const int lo = hex_v(in[i + 2]);
            if (hi < 0 || lo < 0) {
                return false;
            }
            const unsigned char b = (unsigned char) ((hi << 4) | lo);
            if (b == 0u) {
                return false;  // reject encoded NUL byte
            }
            out.push_back((char) b);
            i += 2;
        } else {
            if (in[i] == '\0') {
                return false;
            }
            out.push_back(in[i]);
        }
    }
    return !out.empty();
}

bool parse_hex_u32(const std::string & s, uint32_t & out) {
    if (s.empty() || s.size() > 8) {
        return false;
    }
    uint32_t v = 0;
    for (char c : s) {
        uint32_t d = 0;
        if (c >= '0' && c <= '9') d = (uint32_t) (c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t) (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t) (c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

// One of a sorted id list (the soft close's tables, 6.4).
bool in_table(const std::vector<int32_t> & ids, int32_t id) {
    return !ids.empty() && std::binary_search(ids.begin(), ids.end(), id);
}

// Parses a GEN / GENI line into r. Returns "" or the reason it is refused (one sentence for the ERR line).
std::string parse_gen(const std::string & line, uint32_t n_vocab, int logprobs_max, const draft_params & draft,
                      std::vector<field> & f, gen_req & r) {
    r.reset();
    r.draft = draft;
    split(line, f);
    r.geni             = f[0].is("GENI");
    const char * what  = r.geni ? "GENI" : "GEN";
    const size_t min_f = r.geni ? 4 : 3;
    if (f.size() < min_f) {
        return strf("%s needs max_new%s and the prompt's ids: the line has %zu field%s", what,
                    r.geni ? ", the pictures' file" : "", f.size(), f.size() == 1 ? "" : "s");
    }
    std::string err;
    if (!to_ids(f.back().b, f.back().e, r.ids, err)) {
        return "the prompt's ids: " + err;
    }
    r.n_ids = (int64_t) r.ids.size();
    if (!to_i64_sat(f[1].b, f[1].e, r.max_new)) {  // (a huge one is refused by the room check, 4.9)
        return strf("max_new '%.*s' is not a whole number", (int) std::min<ptrdiff_t>(f[1].e - f[1].b, 40), f[1].b);
    }
    if (r.max_new < 1) {
        return strf("max_new must be at least 1, not %lld", (long long) r.max_new);
    }
    if (r.geni) {
        // (3.3: the second-to-last field is the pictures' MMI1 file, an absolute path written as it is; whether this
        // start reads pictures at all is decided where the request runs - INFO vision says it)
        const field & pf = f[f.size() - 2];
        if (pf.b == pf.e) {
            return "GENI: the pictures' file is an empty path";
        }
        r.pictures.assign(pf.b, pf.e);
    }
    const size_t keys_end = f.size() - (r.geni ? 2 : 1);
    for (size_t i = 2; i < keys_end; ++i) {
        const char * eq = f[i].b;
        while (eq < f[i].e && *eq != '=') {
            ++eq;
        }
        if (eq == f[i].e || eq == f[i].b) {
            return strf("'%.*s' is not a key=value field (the ids are the last field)",
                        (int) std::min<ptrdiff_t>(f[i].e - f[i].b, 40), f[i].b);
        }
        const field       key{f[i].b, eq};
        const std::string val(eq + 1, f[i].e);
        const std::string k = key.str();

        auto bad = [&](const char * want) {
            return strf("%s=%s: %s", k.c_str(), val.substr(0, 40).c_str(), want);
        };
        float   x = 0.0f;
        int64_t v = 0;
        auto    real  = [&]() { return to_finite_f32(val, x); };
        auto    whole = [&]() { return to_i64(val.data(), val.data() + val.size(), v); };
        auto    wide  = [&]() { return to_i64_sat(val.data(), val.data() + val.size(), v); };  // any length
        auto    i32   = [&]() { return (int32_t) std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, v)); };
        const char * const FINITE = "a finite number is needed (nan, inf and values past float's range are refused)";

        if (k == "temperature") {  // <= 0: greedy
            if (!real()) {
                return bad(FINITE);
            }
            r.sp.temperature = x;
        } else if (k == "top_p") {  // >= 1: off; <= 0: the most likely token alone (llama.cpp's top_p)
            if (!real()) {
                return bad(FINITE);
            }
            r.sp.top_p = x;
        } else if (k == "min_p") {  // <= 0: off; above 1: the most likely token alone
            if (!real()) {
                return bad(FINITE);
            }
            r.sp.min_p = x;
        } else if (k == "top_k") {  // <= 0 or past the vocabulary: off (saturated to int32)
            if (!wide()) {
                return bad("a whole number is needed");
            }
            r.sp.top_k = i32();
        } else if (k == "seed") {
            if (!to_seed(val, r.seed)) {
                return bad("decimal digits are needed (an unsigned number of any length, taken modulo 2^64)");
            }
            r.has_seed = true;
        } else if (k == "penalty_repeat") {
            if (!real()) {
                return bad(FINITE);
            }
            if (!(x > 0.0f)) {
                return bad("a number above 0 is needed (1: off)");
            }
            r.sp.repeat_penalty = x;  // (the sampler also refuses one whose reciprocal is not finite: below ~3e-39)
        } else if (k == "penalty_freq") {
            if (!real()) {
                return bad(FINITE);
            }
            r.sp.frequency_penalty = x;
        } else if (k == "penalty_present") {
            if (!real()) {
                return bad(FINITE);
            }
            r.sp.presence_penalty = x;
        } else if (k == "penalty_last_n") {  // -1: the whole history; past int32: the whole history too
            if (!wide() || v < -1) {
                return bad("a whole number >= -1 is needed (-1: the whole history, 0: no penalties)");
            }
            r.sp.penalty_last_n = i32();
        } else if (k == "think_budget") {
            if (!wide() || v < 0) {
                return bad("a whole number >= 0 is needed");
            }
            r.think_budget = v;
        } else if (k == "think_open") {
            if (!whole() || v < 0 || v >= (int64_t) n_vocab) {
                return bad(strf("a token id of the vocabulary (0..%u) is needed", n_vocab - 1).c_str());
            }
            r.think_open = (int32_t) v;
        } else if (k == "think_end") {
            if (!whole() || v < 0 || v >= (int64_t) n_vocab) {
                return bad(strf("a token id of the vocabulary (0..%u) is needed", n_vocab - 1).c_str());
            }
            r.think_end = (int32_t) v;
        } else if (k == "think_end_also") {
            if (!whole() || v < 0 || v >= (int64_t) n_vocab) {
                return bad(strf("a token id of the vocabulary (0..%u) is needed", n_vocab - 1).c_str());
            }
            r.think_also = (int32_t) v;
        } else if (k == "think_soft") {  // the soft close (6.4): a sentence's or line's end past it closes the reasoning
            if (!wide() || v < 0) {
                return bad("a whole number >= 0 is needed");
            }
            r.think_soft = v;
        } else if (k == "think_stop" || k == "think_weak" || k == "think_dig") {
            // the soft close's tables (6.4), ids of the vocabulary (an empty table: none)
            std::vector<int32_t> & ids = k == "think_stop" ? r.think_stop : k == "think_weak" ? r.think_weak : r.think_dig;
            ids.clear();
            if (!val.empty()) {
                std::string e2;
                if (!to_ids(val.data(), val.data() + val.size(), ids, e2)) {
                    return bad(e2.c_str());
                }
                for (int32_t id : ids) {
                    if (id < 0 || (uint32_t) id >= n_vocab) {
                        return bad(strf("the id %d is outside the vocabulary (0..%u)", id, n_vocab - 1).c_str());
                    }
                }
                std::sort(ids.begin(), ids.end());
                ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            }
        } else if (k == "logprobs") {
            if (logprobs_max <= 0) {
                return bad("this engine writes no LP lines (no INFO logprobs)");
            }
            if (!whole() || v < 0 || v > logprobs_max) {
                return bad(strf("a whole number from 0 to %d is needed", logprobs_max).c_str());
            }
            r.logprobs    = (int32_t) v;
            r.sp.logprobs = (int32_t) v;
        } else if (k == "cvec") {  // 0 / 1: the control vector off / on for this request (PROTOCOL.md 3.2)
            if (!whole() || v < 0 || v > 1) {
                return bad("0 or 1 is needed");
            }
            r.cvec = v == 1;
        } else if (k == "ablate") {  // 1: project the refusal direction out (0: the request says not to)
            if (!whole() || v < 0 || v > 1) {
                return bad("0 or 1 is needed");
            }
            r.ablate     = v == 1;
            r.has_ablate = true;
        } else if (k == "logit_bias") {
            r.sp.logit_bias.clear();
            const char * p = val.data();
            const char * e = p + val.size();
            while (p < e) {
                const char * q = p;
                while (q < e && *q != ',') {
                    ++q;
                }
                const char * c = p;
                while (c < q && *c != ':') {
                    ++c;
                }
                int64_t     id = 0;
                double      b  = 0.0;
                std::string bs(c < q ? c + 1 : q, q);
                if (c == q || !to_i64(p, c, id) || !to_f64(bs, b) || std::isnan(b)) {
                    return bad("<id>:<bias>,... is needed");
                }
                if (id < 0 || id >= (int64_t) n_vocab) {
                    return bad(strf("the id %lld is outside the vocabulary (0..%u)", (long long) id, n_vocab - 1)
                                   .c_str());
                }
                // -inf bans the token, +inf forces it (llama.cpp's convention); past float's range is an infinity
                const float fb = std::fabs(b) > (double) std::numeric_limits<float>::max()
                                     ? (b > 0 ? std::numeric_limits<float>::infinity()
                                              : -std::numeric_limits<float>::infinity())
                                     : (float) b;
                r.sp.logit_bias.emplace_back((int32_t) id, fb);
                p = q < e ? q + 1 : q;
            }
        } else if (k == "stop_ids") {
            r.stop_ids.clear();
            if (!val.empty()) {
                std::string e2;
                if (!to_ids(val.data(), val.data() + val.size(), r.stop_ids, e2)) {
                    return bad(e2.c_str());
                }
                for (int32_t id : r.stop_ids) {
                    if (id < 0 || (uint32_t) id >= n_vocab) {
                        return bad(strf("the id %d is outside the vocabulary (0..%u)", id, n_vocab - 1).c_str());
                    }
                }
            }
        } else if (k == "starts") {  // ids;ids;...: the answer opens with one of these sequences (3.2)
            r.starts.clear();
            const char * p = val.data();
            const char * e = val.data() + val.size();
            while (!val.empty()) {
                const char * q = p;
                while (q < e && *q != ';') {
                    ++q;
                }
                std::vector<int32_t> one;
                std::string          e2;
                if (!to_ids(p, q, one, e2)) {
                    return bad(e2.c_str());
                }
                for (int32_t id : one) {
                    if (id < 0 || (uint32_t) id >= n_vocab) {
                        return bad(strf("the id %d is outside the vocabulary (0..%u)", id, n_vocab - 1).c_str());
                    }
                }
                r.starts.push_back(std::move(one));
                if (q == e) {
                    break;
                }
                p = q + 1;
            }
        } else if (k == "marks") {  // positions of this prompt where a later one is likely to leave it (7.4)
            r.marks.marks.clear();
            std::string e2;
            if (!val.empty() && !to_ids(val.data(), val.data() + val.size(), r.marks.marks, e2)) {
                return bad("positions <p>,<p>,... are needed");
            }
        } else if (k == "tail" || k == "shared") {
            if (!wide() || v < 0) {
                return bad("a whole number >= 0 is needed");
            }
            (k == "tail" ? r.marks.tail : r.marks.shared) = v;
        } else if (k == "cold") {  // 1: reuse off for this request (every prompt read from 0), 0: as configured
            if (!whole() || (v != 0 && v != 1)) {
                return bad("0 or 1 is needed (1: every prompt read from 0)");
            }
            r.cold = v == 1;
        } else if (k == "keep") {  // #1619: 0: read-only fork (hit prefix KV without evicting or overwriting kept slots)
            if (!whole() || (v != 0 && v != 1)) {
                return bad("0 or 1 is needed (0: read-only prefix hit without keeping this turn)");
            }
            r.keep = v == 1;
        } else if (k == "slot" || k == "id_slot") {  // #1863: -1 = auto, 0..n_par-1 = pin request to slot N
            if (!whole() || v < -1 || v > INT32_MAX) {
                return bad("a whole number >= -1 is needed (-1: auto, 0..N-1: pin to slot)");
            }
            r.slot = (int32_t) v;
        } else if (k == "mongrel_kv_path") {
            if (!percent_decode_path(val, r.mk_path)) {
                return bad("a valid non-empty percent-encoded page path without NUL bytes is needed");
            }
        } else if (k == "mongrel_kv_b64") {
            if (val.empty()) {
                return bad("a non-empty base64 payload is needed");
            }
            r.mk_b64 = val;
        } else if (k == "mongrel_kv_pos_offset") {
            if (!whole() || v < 0 || v > (int64_t) UINT32_MAX) {
                return bad("a non-negative 32-bit integer is needed");
            }
            r.mk_has_pos_offset = true;
            r.mk_pos_offset     = v;
        } else if (k == "mongrel_kv_tenant") {
            std::string decoded_tenant;
            if (!percent_decode_path(val, decoded_tenant) || decoded_tenant.size() > 128u) {
                return bad("a valid non-empty tenant id (<= 128 chars) without NUL bytes is needed");
            }
            r.mk_tenant     = std::move(decoded_tenant);
            r.mk_has_tenant = true;
        } else if (k == "mongrel_kv_crc32") {
            uint32_t crc = 0;
            if (!parse_hex_u32(val, crc)) {
                return bad("an 8-digit hex IEEE CRC32 value is needed");
            }
            r.mk_has_crc32 = true;
            r.mk_crc32     = crc;
        } else if (k == "mongrel_kv_sha256") {
            if (val.size() != 64u) {
                return bad("a 64-digit hex SHA-256 digest is needed");
            }
            r.mk_sha256 = val;
        } else if (k == "cache_salt") {
            std::string decoded_salt;
            if (!percent_decode_path(val, decoded_salt)) {
                return bad("a valid non-empty percent-encoded cache_salt without NUL bytes is needed");
            }
            r.cache_salt = mongrelkv_escape_standard_salt(decoded_salt);
        } else {
            // the drafting's keys (q4_draft.h); any other key is a later one or another engine's (3.2): ignored
            std::string e2;
            if (draft_key(k, val, r.draft, e2) && !e2.empty()) {
                return e2;
            }
        }
    }
    for (size_t i = 0; i < r.ids.size(); ++i) {
        if (r.ids[i] < 0 || (uint32_t) r.ids[i] >= n_vocab) {
            return strf("the prompt's id %d (number %zu) is outside the vocabulary (0..%u)", r.ids[i], i + 1,
                        n_vocab - 1);
        }
    }
    return "";
}

// --- a prompt with pictures (3.3, GENI) ------------------------------------------------------------------------

// One request's prompt laid out for the backend: a run of text tokens, a picture's rows, text again. A prompt without
// a picture is one token piece, exactly as before. A prompt with one carries every token's position, because the text
// after a picture continues at the position the picture ended at (p0 + max(nx, ny)), not one past its last index -
// mtmd's M-RoPE rule, q4_vision.h's vision_text_positions / vision_text_advance.
struct prompt_plan {
    struct piece {
        int64_t         at     = 0;  // the index in the prompt's ids of its first input
        int64_t         n      = 0;  // the inputs it covers
        const int32_t * tokens = nullptr;  // n ids, or
        const float *   embd   = nullptr;  // n rows of n_embd floats,
        const int32_t * pos    = nullptr;  // with their positions: n for tokens, 4 a row for embd
    };
    struct pending_picture {
        size_t              piece_index = 0;
        int64_t             start       = 0;
        int64_t             rows        = 0;
        int64_t             span_tokens = 0;
        int32_t             p0          = 0;
        int32_t             nx          = 0;
        int32_t             ny          = 0;
        std::vector<size_t> row_piece_indices;
        mmi1_picture        pic;
    };
    std::vector<piece>                                pieces;
    std::vector<pending_picture>                      pending;    // pictures waiting for encoding after cv.prepare
    std::vector<maya::vision::VisionImageSpan>        spans;      // #2215 content-addressed image spans
    std::vector<std::shared_ptr<const vision_output>> held;       // the pictures the pieces point into
    std::deque<std::vector<int32_t>>                  owned_pos;  // plan-owned 4-comp positions (e.g. interleaved Pixtral)
    std::vector<int32_t>                              token_pos;  // every token's position (a picture was read)
    std::string                                       signature;  // the pictures and where they sit ("" : none)
    int64_t                                           n = 0;
    // The position the first token of the answer takes (mtmd's p0 + max(nx, ny) when the prompt ends at a picture);
    // -1: no picture, so the answer continues one past the sequence's last position, as it always has.
    int32_t next_pos      = -1;
    bool    has_pictures_ = false;
    bool has_pictures() const { return has_pictures_; }
};

// A picture's bytes, as the key of the rows the tower made of it (a conversation sends its pictures with every turn).
uint64_t picture_digest(const rgb_image & pic) {
    uint64_t h = 1469598103934665603ull;  // (FNV-1a; a cache key, not a checksum anyone else reads)
    const auto eat = [&h](const void * p, size_t n) {
        const unsigned char * b = (const unsigned char *) p;
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ b[i]) * 1099511628211ull;
        }
    };
    const int32_t wh[2] = {pic.width, pic.height};
    eat(wh, sizeof wh);
    eat(pic.rgb.data(), pic.rgb.size());
    return h;
}

// The restore points of `all` (the prompt's, in id indices) that this append covers: (from, to].
void snaps_between(const std::vector<int64_t> & all, int64_t from, int64_t to, std::vector<int64_t> & out) {
    out.clear();
    for (int64_t q : all) {
        if (q > from && q <= to) {
            out.push_back(q);
        }
    }
}

// --- the reader's and the worker's shared state ----------------------------------------------------------------

enum class halt : uint8_t { none, stop, pause, pause_keep, quit, eof };

const char * halt_name(halt h) {
    switch (h) {
        case halt::stop: return "STOP";
        case halt::pause: return "PAUSE";
        case halt::pause_keep: return "PAUSE keep";
        case halt::quit: return "QUIT";
        case halt::eof: return "the end of input";
        default: return "";
    }
}

struct channel {
    struct item {
        std::string line;
        int64_t     index         = 0;     // a GEN / GENI: its number (1, 2, ...); 0 for another line
        int64_t     rid           = -1;    // several conversations: the GEN's rid=<id> (-1: none)
        bool        duplicate_rid = false; // Finding 12: duplicate live rid observed at queue push time
    };

    std::mutex              m;
    std::condition_variable cv;
    std::deque<item>        q;
    bool                    ended     = false;  // QUIT or the end of input: nothing comes after what q holds
    int64_t                 gens_read = 0;      // GEN / GENI lines read
    int64_t                 dones     = 0;      // the highest request number whose DONE is written
    bool                    multi     = false;  // several conversations (READY's multi=): the rid fields are used

    // set by the reader, read by the worker between steps: the request number each control line is for
    std::atomic<int64_t> stop_at{0};
    std::atomic<int64_t> pause_at{0};
    std::atomic<int64_t> wrap_at{0};
    std::atomic<bool>    pause_keep{false};
    std::atomic<int>     ending{0};  // 1: QUIT, 2: the end of input
    std::atomic<bool>    stop_reader{false};
    std::atomic<bool>    reader_done{false};

    // Finding 12: Interruptible reader shutdown transport handles (POSIX poll + self-pipe for stdin
    // and filebuf fds, Windows pipe/disk/console polling, and explicit InterruptibleStreamBuf).
#if !defined(_WIN32)
    int  read_fd = -1;
    int  wake_fd[2] = {-1, -1};
#else
    HANDLE                               win_in_handle = INVALID_HANDLE_VALUE;
    maya::exec::WinStdinTransportMode    win_in_mode   = maya::exec::WinStdinTransportMode::Unsupported;
#endif
    enum class ReaderTransportKind : uint8_t {
        Unset = 0,
        PosixFdPoll,
        WinStdinPoll,
        StringBufDirect,
        InterruptibleCustom,
        CustomStreamBuf,
    };
    ReaderTransportKind                  transport         = ReaderTransportKind::Unset;
    maya::exec::InterruptibleStreamBuf * interruptible_sb  = nullptr;
    std::streambuf *                     admitted_posix_sb = nullptr;

    ~channel() {
#if !defined(_WIN32)
        if (wake_fd[0] >= 0) ::close(wake_fd[0]);
        if (wake_fd[1] >= 0) ::close(wake_fd[1]);
#endif
    }

    // Findings 12 & 41: Classify and validate input transport BEFORE spawning the reader thread.
    // Fail closed by default: accept ONLY known finite inputs (stringbuf, FiniteStreamBuf,
    // seekable filebuf), stdin, an explicit DescriptorStreamBuf (with zero invalid base-to-derived
    // std::filebuf* downcasts), or an explicit InterruptibleStreamBuf. Plain custom streambufs are
    // refused by default unless legacy compatibility opt-in Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF=1
    // is explicitly requested.
    bool init_reader_wake(std::istream * in, std::string * reason_out = nullptr) {
        auto fail = [&](const char * why) -> bool {
            if (reason_out) *reason_out = why;
            return false;
        };
        if (!in) return fail("null input stream");
        std::streambuf * sb = in->rdbuf();
        if (sb == nullptr || in->bad()) return fail("input stream has null or bad streambuf");
        // Finding 12: Require EXACT runtime types for known-finite buffers and ordinary filebuf
        // so blocking derived subclasses are rejected before spawning the reader thread.
        const std::type_info & sb_type = typeid(*sb);
        if (sb_type == typeid(std::stringbuf) ||
            sb_type == typeid(maya::exec::FiniteStreamBuf)) {
            transport = ReaderTransportKind::StringBufDirect;
            return true;
        }
        if (auto * isb = dynamic_cast<maya::exec::InterruptibleStreamBuf *>(sb)) {
            transport        = ReaderTransportKind::InterruptibleCustom;
            interruptible_sb = isb;
            return true;
        }
        std::filebuf * fb = (sb_type == typeid(std::filebuf)) ? static_cast<std::filebuf *>(sb) : nullptr;
#if !defined(_WIN32)
        auto arm_posix_fd = [&](int fd, std::streambuf * cur_sb) -> bool {
            if (fd < 0 || ::fcntl(fd, F_GETFD) == -1) {
                return fail("invalid POSIX input file descriptor");
            }
            read_fd           = fd;
            admitted_posix_sb = cur_sb;
            if (::pipe(wake_fd) == 0) {
                (void)::fcntl(wake_fd[0], F_SETFL, O_NONBLOCK);
                (void)::fcntl(wake_fd[1], F_SETFL, O_NONBLOCK);
            } else {
                wake_fd[0] = -1;
                wake_fd[1] = -1;
            }
            transport = ReaderTransportKind::PosixFdPoll;
            return true;
        };
        if (sb_type == typeid(maya::exec::DescriptorStreamBuf)) {
            auto * dsb = static_cast<maya::exec::DescriptorStreamBuf *>(sb);
            return arm_posix_fd(dsb->fd(), sb);
        }
        // Finding 12: Check the actual runtime rdbuf() even when in == &std::cin so a
        // custom or foreign-pipe filebuf/stdio_filebuf installed via std::cin.rdbuf(...)
        // is rejected by default. Admit ONLY exact g_initial_std_cin_rdbuf or the
        // CLI-registered g_trusted_std_cin_rdbuf pointer (zero ABI type-name heuristics).
        if (in == &std::cin) {
            std::streambuf * const trusted_cin_sb = g_trusted_std_cin_rdbuf.load(std::memory_order_acquire);
            const bool is_std_cin_buf =
                (g_initial_std_cin_rdbuf != nullptr && sb == g_initial_std_cin_rdbuf) ||
                (trusted_cin_sb != nullptr && sb == trusted_cin_sb);
            if (is_std_cin_buf) {
                return arm_posix_fd(STDIN_FILENO, sb);
            }
        }
        if (fb != nullptr) {
            if (!fb->is_open()) {
                transport = ReaderTransportKind::StringBufDirect;
                return true;
            }
            // Seekable regular files are finite; non-seekable streams (e.g. std::ifstream on a FIFO)
            // cannot expose a safe portable fd without UB and must use DescriptorStreamBuf or stdin.
            if (fb->pubseekoff(0, std::ios::cur, std::ios::in) != std::filebuf::pos_type(-1)) {
                transport = ReaderTransportKind::StringBufDirect;
                return true;
            }
            return fail("non-seekable POSIX filebuf cannot be interrupted safely; use DescriptorStreamBuf or stdin");
        }
#else
        {
            std::streambuf * const trusted_cin_sb = g_trusted_std_cin_rdbuf.load(std::memory_order_acquire);
            const bool is_std_cin_buf =
                (g_initial_std_cin_rdbuf != nullptr && sb == g_initial_std_cin_rdbuf) ||
                (trusted_cin_sb != nullptr && sb == trusted_cin_sb);
            if (in == &std::cin && is_std_cin_buf) {
                HANDLE      h          = GetStdHandle(STD_INPUT_HANDLE);
                const bool  valid      = (h != nullptr && h != INVALID_HANDLE_VALUE);
                const DWORD ft         = valid ? GetFileType(h) : FILE_TYPE_UNKNOWN;
                DWORD       cmode      = 0;
                const bool  is_console = (valid && ft == FILE_TYPE_CHAR && GetConsoleMode(h, &cmode) != 0);
                const auto  mode       = maya::exec::classify_win_stdin_mode(valid, static_cast<uint32_t>(ft), is_console);
                if (mode == maya::exec::WinStdinTransportMode::Unsupported) {
                    return fail("unsupported Windows stdin handle type");
                }
                win_in_handle = h;
                win_in_mode   = mode;
                transport     = ReaderTransportKind::WinStdinPoll;
                return true;
            }
        }
        if (fb != nullptr) {
            if (!fb->is_open() || fb->pubseekoff(0, std::ios::cur, std::ios::in) != std::filebuf::pos_type(-1)) {
                transport = ReaderTransportKind::StringBufDirect;
                return true;
            }
            return fail("non-seekable Windows filebuf cannot be interrupted safely");
        }
#endif
        const char * strict_env = std::getenv("MAYA_SERVE_STRICT_INPUT");
        const bool   strict_on  = (strict_env != nullptr && strict_env[0] != '\0' && std::strcmp(strict_env, "0") != 0);
        // Finding 12: Parse opt-in legacy bridge strictly ("1" ONLY; reject "false", "no", etc.).
        const char * legacy_env = std::getenv("Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF");
        const bool   legacy_ok  = !strict_on && legacy_env != nullptr && std::strcmp(legacy_env, "1") == 0;
        if (!legacy_ok) {
            return fail("unsupported custom streambuf: provide a known finite buffer, supported descriptor, or InterruptibleStreamBuf");
        }
        // Opt-in legacy custom streambuf bridge (never enabled by default; never calls concurrent pubsync()).
        transport = ReaderTransportKind::CustomStreamBuf;
        return true;
    }

    void signal_stop_reader() noexcept {
        stop_reader.store(true, std::memory_order_release);
#if !defined(_WIN32)
        if (wake_fd[1] >= 0) {
            const int wfd = wake_fd[1];
            const uint8_t b = 1;
            (void)maya::exec::write_wake_byte_with_retry(
                [wfd, b](int & err_out) -> int64_t {
                    const ssize_t wr = ::write(wfd, &b, 1);
                    err_out          = (wr < 0) ? errno : 0;
                    return static_cast<int64_t>(wr);
                },
                EINTR, EAGAIN, EWOULDBLOCK);
        }
#endif
        if (transport == ReaderTransportKind::InterruptibleCustom && interruptible_sb != nullptr &&
            !reader_done.load(std::memory_order_acquire)) {
            interruptible_sb->interrupt_read();
        }
    }

    // several conversations: each request's control, by its rid, and the requests in flight (pushed, no DONE yet)
    std::map<int64_t, halt>                           halt_of_rid;
    std::set<int64_t>                                 wrap_of_rid;
    std::set<int64_t>                                 running;
    std::map<int64_t, std::shared_ptr<std::atomic<bool>>> cancel_of_rid;
    std::map<int64_t, std::shared_ptr<std::atomic<bool>>> cancel_of_idx;

    void push(std::string && line, bool gen, int64_t rid = -1) {
        std::lock_guard<std::mutex> lk(m);
        item                        it;
        it.line                = std::move(line);
        const int64_t next_idx = gen ? (gens_read + 1) : 0;
        it.index               = next_idx;
        it.rid                 = gen ? rid : -1;

        // Finding 12: Keep queue registration + duplicate-rid preservation atomic so:
        //  (1) a duplicate rid NEVER overwrites the live request's cancellation atomic, and
        //  (2) an allocation failure during q.push_back rolls back all registration state.
        bool inserted_running    = false;
        bool inserted_cancel_rid = false;
        bool inserted_cancel_idx = false;
        auto rollback_reg = maya::exec::make_scope_exit([&]() noexcept {
            if (inserted_cancel_rid) cancel_of_rid.erase(rid);
            if (inserted_running) running.erase(rid);
            if (inserted_cancel_idx) cancel_of_idx.erase(next_idx);
        });

        if (gen) {
            if (rid >= 0) {
                if (running.count(rid) == 0) {
                    auto cf = std::make_shared<std::atomic<bool>>(false);
                    inserted_running    = running.insert(rid).second;
                    inserted_cancel_rid = cancel_of_rid.emplace(rid, std::move(cf)).second;
                } else {
                    it.duplicate_rid = true;
                }
            } else {
                auto cf = std::make_shared<std::atomic<bool>>(false);
                inserted_cancel_idx = cancel_of_idx.emplace(next_idx, std::move(cf)).second;
            }
        }
        q.push_back(std::move(it));
        if (gen) {
            gens_read = next_idx;
        }
        rollback_reg.dismiss();
        cv.notify_all();
    }

    std::shared_ptr<std::atomic<bool>> cancel_flag_for_idx(int64_t idx) {
        std::lock_guard<std::mutex> lk(m);
        auto it = cancel_of_idx.find(idx);
        if (it != cancel_of_idx.end()) return it->second;
        auto cf = std::make_shared<std::atomic<bool>>(ending.load() != 0 || stop_at.load() == idx ||
                                                      pause_at.load() == idx);
        cancel_of_idx[idx] = cf;
        return cf;
    }

    std::shared_ptr<std::atomic<bool>> cancel_flag_for_rid(int64_t rid) {
        std::lock_guard<std::mutex> lk(m);
        auto it = cancel_of_rid.find(rid);
        if (it != cancel_of_rid.end()) return it->second;
        auto cf = std::make_shared<std::atomic<bool>>(ending.load() != 0 || halt_of_rid.count(rid) > 0);
        cancel_of_rid[rid] = cf;
        return cf;
    }

    // STOP / PAUSE / WRAP: for the request read last when its DONE is not written; a stray otherwise (5.2)
    void control(halt h, bool wrap) {
        std::lock_guard<std::mutex> lk(m);
        if (gens_read <= dones) {
            return;
        }
        if (wrap) {
            wrap_at.store(gens_read);
        } else if (h == halt::stop) {
            stop_at.store(gens_read);
            if (auto it = cancel_of_idx.find(gens_read); it != cancel_of_idx.end()) {
                it->second->store(true, std::memory_order_relaxed);
            }
        } else {
            pause_keep.store(h == halt::pause_keep);
            pause_at.store(gens_read);
            if (auto it = cancel_of_idx.find(gens_read); it != cancel_of_idx.end()) {
                it->second->store(true, std::memory_order_relaxed);
            }
        }
    }

    // Several conversations (3.4): STOP <rid> / PAUSE <rid> [keep] concern that request, WRAP <rid> that one's
    // thinking, and a bare STOP / PAUSE / WRAP every request in flight. A rid with no request is a stray (5.2).
    void control_rid(int64_t rid, halt h, bool all) {
        std::lock_guard<std::mutex> lk(m);
        if (all) {
            if (h == halt::none) {
                wrap_of_rid.insert(running.begin(), running.end());
            } else {
                for (int64_t r : running) {
                    halt_of_rid[r] = h;
                    if (auto it = cancel_of_rid.find(r); it != cancel_of_rid.end()) {
                        it->second->store(true, std::memory_order_relaxed);
                    }
                }
            }
            return;
        }
        if (!running.count(rid)) {
            return;
        }
        if (h == halt::none) {
            wrap_of_rid.insert(rid);
        } else {
            halt_of_rid[rid] = h;
            if (auto it = cancel_of_rid.find(rid); it != cancel_of_rid.end()) {
                it->second->store(true, std::memory_order_relaxed);
            }
        }
    }

    // The halt a conversation has been asked for (taken: once only), and whether its thinking is to be wrapped
    halt halt_of(int64_t rid, bool & wrap) {
        std::lock_guard<std::mutex> lk(m);
        halt                        h  = halt::none;
        auto                        it = halt_of_rid.find(rid);
        if (it != halt_of_rid.end()) {
            h = it->second;
            halt_of_rid.erase(it);
        }
        wrap = wrap_of_rid.count(rid) > 0;
        return h;
    }

    // WRAP <rid>: its thinking is to be closed at the next token (it stays set for the rest of that request)
    bool wrap_of(int64_t rid) {
        std::lock_guard<std::mutex> lk(m);
        return wrap_of_rid.count(rid) > 0;
    }

    void end(int how) {
        std::lock_guard<std::mutex> lk(m);
        if (ending.load() == 0) {
            ending.store(how);
        }
        for (auto & kv : cancel_of_idx) kv.second->store(true, std::memory_order_relaxed);
        for (auto & kv : cancel_of_rid) kv.second->store(true, std::memory_order_relaxed);
        ended = true;
        cv.notify_all();
    }

    bool pop(item & it) {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return !q.empty() || ended; });
        if (q.empty()) {
            return false;
        }
        it = std::move(q.front());
        q.pop_front();
        return true;
    }

    // Several conversations: the worker takes what waits without blocking while a conversation runs.
    bool try_pop(item & it) {
        std::lock_guard<std::mutex> lk(m);
        if (q.empty()) {
            return false;
        }
        it = std::move(q.front());
        q.pop_front();
        return true;
    }

    void done(int64_t index) {
        std::lock_guard<std::mutex> lk(m);
        dones = std::max(dones, index);
        cancel_of_idx.erase(index);
    }

    // A conversation's request has its DONE: its id is free again, and its control lines are done
    void done_rid(int64_t rid) {
        std::lock_guard<std::mutex> lk(m);
        running.erase(rid);
        halt_of_rid.erase(rid);
        wrap_of_rid.erase(rid);
        cancel_of_rid.erase(rid);
    }

    bool is_ended() {
        std::lock_guard<std::mutex> lk(m);
        return ended && q.empty();
    }
};

// The rid= of a GEN line, in the several-conversation mode: the field after the command word that starts `rid=`, its
// value all decimal digits (an id of any length, saturated). False when there is none or it is not that shape.
bool rid_field(const std::string & line, size_t b, size_t, int64_t & rid) {
    const size_t e = line.size();
    size_t       p = b;
    for (int word = 0; p < e; ++word) {
        while (p < e && is_space(line[p])) {
            ++p;
        }
        size_t q = p;
        while (q < e && !is_space(line[q])) {
            ++q;
        }
        if (word >= 1 && q - p >= 4 && line.compare(p, 4, "rid=") == 0) {
            const char * v0 = line.data() + p + 4;
            const char * v1 = line.data() + q;
            if (v0 == v1) {
                return false;
            }
            for (const char * c = v0; c < v1; ++c) {
                if (*c < '0' || *c > '9') {
                    return false;
                }
            }
            return to_i64_sat(v0, v1, rid);
        }
        p = q;
    }
    return false;
}

// The decimal id after a control word (`STOP 3`): false when the second field is missing or not digits.
bool id_field(const std::string & line, size_t e, int64_t & rid) {
    size_t p = e;
    while (p < line.size() && is_space(line[p])) {
        ++p;
    }
    size_t q = p;
    while (q < line.size() && !is_space(line[q])) {
        ++q;
    }
    if (p == q) {
        return false;
    }
    for (size_t c = p; c < q; ++c) {
        if (line[c] < '0' || line[c] > '9') {
            return false;
        }
    }
    return to_i64_sat(line.data() + p, line.data() + q, rid);
}

void reader_main(std::shared_ptr<channel> ch, std::istream * in) {
    int how = 2;
    auto on_exit = maya::exec::make_scope_exit([&]() noexcept {
        try {
            ch->end(how);
        } catch (...) {
        }
        ch->reader_done.store(true, std::memory_order_release);
    });
    try {
        const bool multi = ch->multi;
        auto process_line = [&](std::string & line) -> bool {
            if (ch->stop_reader.load(std::memory_order_acquire)) {
                return false;
            }
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            size_t b = 0;
            while (b < line.size() && is_space(line[b])) {
                ++b;
            }
            if (b == line.size()) {
                return true;  // an empty line: ignored
            }
            size_t e = b;
            while (e < line.size() && !is_space(line[e])) {
                ++e;
            }
            const std::string word = line.substr(b, e - b);
            if (word == "STOP") {
                if (multi) {
                    int64_t rid = -1;
                    if (id_field(line, e, rid)) {
                        ch->control_rid(rid, halt::stop, false);
                    } else if (line.find_first_not_of(" \t", e) == std::string::npos) {
                        ch->control_rid(-1, halt::stop, true);  // a bare STOP: every conversation
                    }
                } else {
                    ch->control(halt::stop, false);  // (`STOP <rid>` with one conversation: one is all there is)
                }
            } else if (word == "PAUSE") {
                const bool keep = line.find(" keep", e) != std::string::npos || line.find("\tkeep", e) != std::string::npos;
                if (multi) {
                    int64_t rid = -1;
                    if (id_field(line, e, rid)) {
                        ch->control_rid(rid, keep ? halt::pause_keep : halt::pause, false);
                    } else if (line.find_first_not_of(" \t", e) == std::string::npos) {
                        ch->control_rid(-1, keep ? halt::pause_keep : halt::pause, true);
                    }
                } else {
                    ch->control(keep ? halt::pause_keep : halt::pause, false);
                }
            } else if (word == "WRAP") {
                if (multi) {
                    int64_t rid = -1;
                    if (id_field(line, e, rid)) {
                        ch->control_rid(rid, halt::none, false);
                    } else if (line.find_first_not_of(" \t", e) == std::string::npos) {
                        ch->control_rid(-1, halt::none, true);
                    }
                } else {
                    ch->control(halt::none, true);
                }
            } else if (word == "QUIT") {
                how = 1;
                return false;
            } else {
                const bool gen = word == "GEN" || word == "GENI";
                int64_t    rid = -1;
                if (gen && multi) {
                    rid_field(line, b, e, rid);  // (-1 when it has none: the worker refuses it)
                }
                ch->push(std::move(line), gen, rid);
                line = std::string();
            }
            return true;
        };

#if !defined(_WIN32)
        if (ch->transport == channel::ReaderTransportKind::PosixFdPoll) {
            std::string pending;
            auto drain_pending = [&]() -> bool {
                for (;;) {
                    const size_t nl = pending.find('\n');
                    if (nl == std::string::npos) return true;
                    std::string line = pending.substr(0, nl);
                    pending.erase(0, nl + 1u);
                    if (!process_line(line)) return false;
                }
            };
            // Findings 12 & 41: Drain any bytes already prefetched inside the streambuf in small
            // bounded chunks, checking stop_reader and dispatching every completed line immediately
            // so prefetched bytes are neither dropped nor double-read before polling read_fd.
            if (std::streambuf * sb = in->rdbuf(); sb != nullptr && sb == ch->admitted_posix_sb) {
                while (!ch->stop_reader.load(std::memory_order_acquire) && sb->in_avail() > 0) {
                    constexpr size_t kMaxDrainChunk = 256u;
                    size_t drained = 0u;
                    while (drained < kMaxDrainChunk && sb->in_avail() > 0) {
                        const int c = sb->sbumpc();
                        if (c == std::streambuf::traits_type::eof()) break;
                        pending.push_back(static_cast<char>(c));
                        ++drained;
                        if (c == '\n') break;
                    }
                    if (!drain_pending()) return;
                    if (drained == 0u) break;
                }
            }
            while (!ch->stop_reader.load(std::memory_order_acquire)) {
                struct pollfd pfds[2];
                pfds[0].fd      = ch->read_fd;
                pfds[0].events  = POLLIN;
                pfds[0].revents = 0;
                nfds_t nfds     = 1;
                if (ch->wake_fd[0] >= 0) {
                    pfds[1].fd      = ch->wake_fd[0];
                    pfds[1].events  = POLLIN;
                    pfds[1].revents = 0;
                    nfds            = 2;
                }
                // Finding 12: Bounded 50 ms poll timeout guarantees timely shutdown even if wake_fd
                // creation failed or a wake write failed/was interrupted.
                const int prc = ::poll(pfds, nfds, 50);
                if (prc < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (ch->stop_reader.load(std::memory_order_acquire) ||
                    (nfds == 2 && (pfds[1].revents & POLLIN))) {
                    break;
                }
                if (prc == 0) {
                    continue;
                }
                if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
                    char buf[4096];
                    const ssize_t n = ::read(ch->read_fd, buf, sizeof(buf));
                    if (n < 0) {
                        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                        break;
                    }
                    if (n == 0) {
                        if (!pending.empty()) {
                            (void)process_line(pending);
                        }
                        break;
                    }
                    pending.append(buf, static_cast<size_t>(n));
                    if (!drain_pending()) break;
                }
            }
            return;
        }
#else
        if (ch->transport == channel::ReaderTransportKind::WinStdinPoll) {
            HANDLE h = ch->win_in_handle;
            std::string pending;
            auto drain_pending = [&]() -> bool {
                for (;;) {
                    const size_t nl = pending.find('\n');
                    if (nl == std::string::npos) return true;
                    std::string line = pending.substr(0, nl);
                    pending.erase(0, nl + 1u);
                    if (!process_line(line)) return false;
                }
            };
            if (ch->win_in_mode == maya::exec::WinStdinTransportMode::Pipe ||
                ch->win_in_mode == maya::exec::WinStdinTransportMode::Disk) {
                while (!ch->stop_reader.load(std::memory_order_acquire)) {
                    if (ch->win_in_mode == maya::exec::WinStdinTransportMode::Pipe) {
                        DWORD avail = 0;
                        if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr)) {
                            if (!pending.empty()) (void)process_line(pending);
                            break;
                        }
                        if (avail == 0) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                            continue;
                        }
                    }
                    char  buf[4096];
                    DWORD n = 0;
                    if (!ReadFile(h, buf, static_cast<DWORD>(sizeof(buf)), &n, nullptr) || n == 0) {
                        if (!pending.empty()) (void)process_line(pending);
                        break;
                    }
                    pending.append(buf, static_cast<size_t>(n));
                    if (!drain_pending()) break;
                }
                return;
            }
            if (ch->win_in_mode == maya::exec::WinStdinTransportMode::Console) {
                // Finding 12: Bounded 50 ms WaitForSingleObject + ConsoleInput read so an open
                // Windows console never hangs shutdown when stop_reader is signalled.
                while (!ch->stop_reader.load(std::memory_order_acquire)) {
                    const DWORD wr = WaitForSingleObject(h, 50);
                    if (ch->stop_reader.load(std::memory_order_acquire)) break;
                    if (wr == WAIT_TIMEOUT) continue;
                    if (wr != WAIT_OBJECT_0) break;
                    DWORD n_ev = 0;
                    if (!GetNumberOfConsoleInputEvents(h, &n_ev)) {
                        if (!pending.empty()) (void)process_line(pending);
                        break;
                    }
                    if (n_ev == 0) continue;
                    INPUT_RECORD recs[64];
                    DWORD        got = 0;
                    if (!ReadConsoleInputA(h, recs, static_cast<DWORD>(std::min<DWORD>(n_ev, 64u)), &got) ||
                        got == 0) {
                        if (!pending.empty()) (void)process_line(pending);
                        break;
                    }
                    bool saw_eof = false;
                    for (DWORD i = 0; i < got; ++i) {
                        if (recs[i].EventType == KEY_EVENT && recs[i].Event.KeyEvent.bKeyDown) {
                            const char ch_in = recs[i].Event.KeyEvent.uChar.AsciiChar;
                            if (ch_in == 0x1a) {  // Ctrl+Z EOF
                                saw_eof = true;
                                break;
                            }
                            if (ch_in == '\r' || ch_in == '\n') {
                                pending.push_back('\n');
                            } else if (ch_in != '\0') {
                                pending.push_back(ch_in);
                            }
                        }
                    }
                    if (!drain_pending()) break;
                    if (saw_eof) {
                        if (!pending.empty()) (void)process_line(pending);
                        break;
                    }
                }
                return;
            }
        }
#endif
        std::string line;
        while (!ch->stop_reader.load(std::memory_order_acquire) && std::getline(*in, line)) {
            if (!process_line(line)) {
                break;
            }
        }
    } catch (...) {
    }
}

}  // namespace

// --- the start lines -------------------------------------------------------------------------------------------

namespace {

std::string token_safe(std::string s) {
    for (char & c : s) {
        if (c == ' ' || c == '\t' || c == '=' || c == '\n' || c == '\r') {
            c = '_';
        }
    }
    return s.empty() ? std::string("-") : s;
}

int64_t context_of(const backend & be, const serve_options & opt) {
    return opt.n_ctx > 0 ? opt.n_ctx : be.info().n_ctx;
}

// MiB one conversation holds at the full context (INFO and STAT kv_cap, PROTOCOL.md 7.5)
double kv_cap_mib(const backend & be, const serve_options & opt) {
    const backend_memory m = be.memory();
    return ((double) m.state_per_seq + (double) context_of(be, opt) * (double) m.kv_per_input) / (1u << 20);
}

const char * kind_of(const serve_options & opt) {
    return opt.engine_kind.empty() ? q4::legacy_module_id() : opt.engine_kind.c_str();
}

}  // namespace

std::vector<std::string> serve_info_lines(const backend & be, const serve_options & opt) {
    const backend_info & bi = be.info();
    const char * const   ek = kind_of(opt);
    std::vector<std::string> out;
    out.push_back(strf("INFO engine=%s engine_kind=%s arch=%s context=%lld kv=%s cpu_threads=%d backend=%s",
                       token_safe(engine_version()).c_str(), token_safe(ek).c_str(), token_safe(opt.arch).c_str(),
                       (long long) context_of(be, opt), token_safe(opt.kv).c_str(), std::max(1, bi.n_threads),
                       token_safe(bi.name).c_str()));
    for (const auto &line : be.device_info()) out.push_back(line);
    const bool mtp_on     = opt.parallel > 1 ? opt.draft.mtp && (bi.mtp || be.has_native_spec()) : opt.mtp;
    const bool lookup_on  = opt.draft.lookup;
    const bool trained_on = !opt.extra_drafters.empty() && opt.draft.window > 1;
    std::string spec_str  = opt.parallel <= 1 ? token_safe(opt.spec)
                            : (mtp_on || lookup_on) ? draft_choice_name(mtp_on, lookup_on)
                                                    : "none";
    if (trained_on && (spec_str == "off" || spec_str == "none")) {
        spec_str = token_safe(opt.extra_drafters.front()->name());
    } else if (trained_on && spec_str == "lookup") {
        spec_str = token_safe(opt.extra_drafters.front()->name()) + "+lookup";
    }
    const bool vision_on = (opt.vision_proj != nullptr) || opt.vision_enabled;
    std::string l = strf("INFO experts=%llu expert_slots=%llu ram_slots=%llu vision=%s spec=%s mtp=%d lookup=%d "
                         "logit_bias=1 starts=1 think_soft=1 think_open=1",
                         (unsigned long long) bi.experts_total, (unsigned long long) bi.experts_vram,
                         (unsigned long long) bi.experts_ram, vision_on ? ek : "none",
                         spec_str.c_str(), mtp_on ? 1 : 0, lookup_on ? 1 : 0);
    if (const uint64_t vlend_cap = be.vision_lend_cap(); vlend_cap > 0) {
        l += strf(" vision_lend=%llu", (unsigned long long) vlend_cap);
    }
    if (bi.gpus > 0) {
        constexpr double k_gib = (double) (1ull << 30);
        const uint64_t total_ram_b = bi.experts_ram_bytes + bi.experts_draft_ram_bytes;
        l += strf(" gpus=%d vram_slots=%llu vram_gb=%s ram_gb=%s disk_gb=%s", bi.gpus,
                  (unsigned long long) bi.experts_vram, num((double) bi.experts_vram_bytes / k_gib, 2).c_str(),
                  num((double) total_ram_b / k_gib, 2).c_str(),
                  num((double) bi.experts_file_bytes / k_gib, 2).c_str());
        if (bi.experts_draft_ram_bytes > 0u) {
            l += strf(" trunk_ram_gb=%s draft_ram_gb=%s",
                      num((double) bi.experts_ram_bytes / k_gib, 2).c_str(),
                      num((double) bi.experts_draft_ram_bytes / k_gib, 2).c_str());
        }
        if (bi.experts_tp_sharded > 0u) {
            l += strf(" tp_sharded_experts=%llu tp_shard_gb=%s",
                      (unsigned long long) bi.experts_tp_sharded,
                      num((double) bi.experts_tp_shard_bytes / k_gib, 2).c_str());
            if (bi.experts_tp_replica_bytes > 0u) {
                l += strf(" tp_replica_gb=%s", num((double) bi.experts_tp_replica_bytes / k_gib, 2).c_str());
            }
        }
    }
    if (vision_on) {
        // what the server needs to write a picture's tokens and its pixels' size (3.3, vision server)
        l += strf(" vision_patch=%d vision_merge=%d vision_min_pixels=%d vision_max_pixels=%d", opt.vision_patch,
                  opt.vision_merge, opt.vision_min_pixels, opt.vision_max_pixels);
        if (opt.image_token >= 0) {
            l += strf(" image_token=%d", opt.image_token);
            if (opt.image_start >= 0 || opt.image_break < 0) {
                l += strf(" image_start=%d", opt.image_start);
            }
            if (opt.image_break >= 0) {
                l += strf(" image_break=%d", opt.image_break);
            }
            l += strf(" image_end=%d", opt.image_end);
        }
    }
    if (mtp_on || lookup_on || trained_on) {
        l += strf(" spec_min_p=%s", num(opt.draft.min_p, 3).c_str());
        if (opt.draft.draft_floor > 0.0f) {
            l += strf(" draft_floor=%s", num(opt.draft.draft_floor, 3).c_str());
        }
    }
    if (opt.logprobs_max > 0) {
        l += strf(" logprobs=%d", opt.logprobs_max);
    }
    if (opt.cvec_loaded) {
        l += " cvec=1";  // a control vector is loaded: a request switches it with cvec=0|1
    }
    if (opt.ablate_loaded) {
        l += strf(" ablate=1 ablate_default=%d", opt.ablate_default ? 1 : 0);
    }
#if Q4_ENABLE_MONGRELKV
    if (opt.mongrelkv.enabled()) {
        l += " mongrel_kv=1 mongrel_kv_formats=mhsp_v1,mhsp_v2";
    }
#endif
    // the conversation state's size (7.5): kv_cap, one conversation at the full context; the watchdog (1.6)
    l += " kv_cap=" + num(kv_cap_mib(be, opt), 3) + " watchdog_s=" + strf("%g", std::max(0.0, opt.watchdog_s));
    // where the weights are read from (ik2's INFO path=, the same key with this build's one value)
    l += " path=" + token_safe(opt.path);
    if (!opt.end_ids.empty()) {
        std::vector<int32_t> e = opt.end_ids;
        std::sort(e.begin(), e.end());
        e.erase(std::unique(e.begin(), e.end()), e.end());
        l += " eos=";
        for (size_t i = 0; i < e.size(); ++i) {
            l += strf(i ? ",%d" : "%d", e[i]);
        }
    }
    for (const std::string & x : opt.info_extra) {
        if (x.find('=') != std::string::npos && x.find(' ') == std::string::npos) {
            l += " " + x;
        }
    }
    out.push_back(l);
    return out;
}

std::string serve_ready_line(const backend & be, const serve_options & opt) {
    std::string l = strf("READY %lld stop pause", (long long) context_of(be, opt));
    if (opt.parallel > 1) {
        l += strf(" multi=%d", opt.parallel);
    }
    return l;
}

// --- the start's decisions: the end set, Qwen4 or Qwen3.8 ------------------------------------------------------

vocab_facts vocab_facts_of(const gguf_model_file & f, std::vector<std::string> * notes) {
    vocab_facts v;
    auto        note = [&](const std::string & s) {
        if (notes) {
            notes->push_back(s);
        }
    };
    auto text = [&](const char * key, std::string & out) {
        try {
            f.get(key, out);
        } catch (const std::exception & e) {
            out.clear();
            note(std::string(key) + " is not a string (" + e.what() + "): read as absent");
        }
    };
    text("tokenizer.ggml.model", v.model);
    text("tokenizer.ggml.pre", v.pre);
    try {
        f.get_arr("tokenizer.ggml.tokens", v.tokens);
    } catch (const std::exception & e) {
        v.tokens.clear();
        note(std::string("tokenizer.ggml.tokens is not a list of strings (") + e.what() + ")");
    }
    auto id = [&](const char * name, vocab_facts::id_key & k) {
        const std::string key = std::string("tokenizer.ggml.") + name + "_token_id";
        try {
            uint64_t x = 0;
            if (f.get(key, x)) {
                k.present = true;
                k.value   = x;
            }
        } catch (const std::exception & e) {
            note(key + " is not an unsigned integer (" + e.what() + "): read as absent");
        }
    };
    id("eos", v.eos);
    id("eot", v.eot);
    id("eom", v.eom);
    id("fim_pad", v.fim_pad);
    id("fim_rep", v.fim_rep);
    id("fim_sep", v.fim_sep);
    return v;
}

namespace {

// "<｜end▁of▁sentence｜>" (DeepSeek's), spelled in bytes: U+FF5C is EF BD 9C, U+2581 is E2 96 81
#define Q4_DS_EOS "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>"

// src/llama-vocab.cpp at c1ba741d: the texts that find an id still without one (in llama_vocab::impl::load)
const char * const EOT_TEXTS[]     = {"<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>",
                                      "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]", Q4_DS_EOS, "<end_of_utterance>"};
const char * const EOM_TEXTS[]     = {"<|eom_id|>"};
const char * const FIM_PAD_TEXTS[] = {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"};
const char * const FIM_REP_TEXTS[] = {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"};
const char * const FIM_SEP_TEXTS[] = {"<|file_sep|>", "<|plamo:file_separator|>"};
// ... and the texts that are an end of generation by themselves (special_eog_ids)
const char * const END_TEXTS[] = {"<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>",
                                  "<|flush|>", "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>",
                                  "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>",
                                  "<eos>", "<turn|>", "<|tool_response>", Q4_DS_EOS, "[e~[", "<|ifm|im_end|>"};
const char * const FLINT_END_TEXTS[] = {"<|user|>", "<|observation|>"};  // with tokenizer.ggml.pre "flint" only

#undef Q4_DS_EOS

constexpr int64_t NO_ID = -1;  // LLAMA_TOKEN_NULL

}  // namespace

std::vector<int32_t> default_end_ids(const vocab_facts & v, std::vector<std::string> * notes) {
    auto note = [&](const std::string & s) {
        if (notes) {
            notes->push_back(s);
        }
    };
    const std::string & m = v.model;
    if (m == "no_vocab" || m == "none") {
        return {};  // llama.cpp returns before any special token
    }
    const int64_t n = (int64_t) v.tokens.size();
    // When a model loader provides explicit tokenizer.ggml.{eos,eot,eom}_token_id metadata
    // without an embedded token-text table (e.g. EXL3 directories without tokenizer.json),
    // preserve those explicit stop IDs instead of discarding them against n == 0.
    if (n == 0) {
        std::set<int32_t> explicit_eog;
        auto take_explicit = [&](const vocab_facts::id_key & k) {
            if (k.present && k.value <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                explicit_eog.insert(static_cast<int32_t>(k.value));
            }
        };
        take_explicit(v.eos);
        take_explicit(v.eot);
        take_explicit(v.eom);
        if (!explicit_eog.empty()) {
            return std::vector<int32_t>(explicit_eog.begin(), explicit_eog.end());
        }
    }

    // 1. the tokenizer model's defaults; only BPE models have a pre-tokenizer (flint, soprano)
    int64_t eos = NO_ID;
    bool    bpe = false;
    if (m == "gpt2" || m == "hybriddna" || m == "whitespace") {
        eos = 11;
        bpe = true;
    } else if (m == "llama" || m == "plamo2" || m == "plamo3") {
        eos = 2;
    } else if (m == "t5") {
        eos = 1;
    } else if (m == "gemma4") {
        bpe = true;  // (its pre-tokenizer is forced to "gemma4")
    } else if (m != "bert" && m != "rwkv" && m != "test") {
        note("tokenizer.ggml.model \"" + m + "\" is not one llama.cpp knows (it refuses such a file): no default eos");
    }
    const bool flint = bpe && m != "gemma4" && v.pre == "flint";

    // 2. the keys: a default outside the vocabulary is disabled; a key outside it keeps the default
    auto key = [&](const vocab_facts::id_key & k, int64_t def, const char * name) -> int64_t {
        int64_t id = def >= n ? NO_ID : def;
        if (k.present) {
            if (k.value >= (uint64_t) n) {
                note(strf("tokenizer.ggml.%s_token_id %llu is outside the vocabulary of %lld: %s", name,
                          (unsigned long long) k.value, (long long) n,
                          id == NO_ID ? "no id" : strf("the default %lld stays", (long long) id).c_str()));
            } else {
                id = (int64_t) k.value;
            }
        }
        return id;
    };
    int64_t e_eos = key(v.eos, eos, "eos");
    int64_t e_eot = key(v.eot, NO_ID, "eot");
    int64_t e_eom = key(v.eom, NO_ID, "eom");
    int64_t pad   = key(v.fim_pad, NO_ID, "fim_pad");
    int64_t rep   = key(v.fim_rep, NO_ID, "fim_rep");
    int64_t sep   = key(v.fim_sep, NO_ID, "fim_sep");

    // the text -> id map llama.cpp keeps (token_to_id: a later id wins a text given twice, an empty text is
    // "[EMPTY_<i>]"), and an id's text as id_to_token has it
    std::unordered_map<std::string, int64_t> by_text;
    by_text.reserve(v.tokens.size());
    auto text_of = [&](int64_t id) {
        const std::string & t = v.tokens[(size_t) id];
        return t.empty() ? "[EMPTY_" + std::to_string(id) + "]" : t;
    };
    for (int64_t i = 0; i < n; ++i) {
        by_text[text_of(i)] = i;
    }
    if ((int64_t) by_text.size() != n) {
        note(strf("%lld token texts are given twice (llama.cpp refuses such a vocabulary)",
                  (long long) (n - (int64_t) by_text.size())));
    }
    auto has = [&](const char * t) -> int64_t {
        const auto it = by_text.find(t);
        return it == by_text.end() ? NO_ID : it->second;
    };

    // 3. by text, for what is still without an id (the first match in llama.cpp's hash order: here the lowest id)
    auto find = [&](const char * const * texts, size_t nt, const char * role, bool tell) -> int64_t {
        std::vector<int64_t> got;
        std::string          names;
        for (size_t i = 0; i < nt; ++i) {
            const int64_t id = has(texts[i]);
            if (id != NO_ID) {
                got.push_back(id);
                names += std::string(names.empty() ? "" : ", ") + texts[i];
            }
        }
        if (got.empty()) {
            return NO_ID;
        }
        std::sort(got.begin(), got.end());
        if (got.size() > 1 && tell) {
            note(strf("%zu tokens can be the %s token (%s): llama.cpp takes one of them by its hash order, this engine "
                      "the lowest id, %lld", got.size(), role, names.c_str(), (long long) got[0]));
        }
        return got[0];
    };
    // (every eot / eom text is an end text too, so which one is taken changes nothing: no note)
    if (e_eot == NO_ID) {
        e_eot = find(EOT_TEXTS, sizeof EOT_TEXTS / sizeof *EOT_TEXTS, "eot", false);
    }
    if (e_eom == NO_ID) {
        e_eom = find(EOM_TEXTS, sizeof EOM_TEXTS / sizeof *EOM_TEXTS, "eom", false);
    }
    if (pad == NO_ID) {
        pad = find(FIM_PAD_TEXTS, sizeof FIM_PAD_TEXTS / sizeof *FIM_PAD_TEXTS, "fim_pad", true);
    }
    if (rep == NO_ID) {
        rep = find(FIM_REP_TEXTS, sizeof FIM_REP_TEXTS / sizeof *FIM_REP_TEXTS, "fim_rep", true);
    }
    if (sep == NO_ID) {
        sep = find(FIM_SEP_TEXTS, sizeof FIM_SEP_TEXTS / sizeof *FIM_SEP_TEXTS, "fim_sep", true);
    }

    // 4. the set
    std::set<int64_t> eog;
    for (const int64_t id : {pad, rep, sep}) {
        if (id != NO_ID) {
            eog.insert(id);
        }
    }
    for (const char * t : END_TEXTS) {
        if (has(t) != NO_ID) {
            eog.insert(has(t));
        }
    }
    if (flint) {
        for (const char * t : FLINT_END_TEXTS) {
            if (has(t) != NO_ID) {
                eog.insert(has(t));
            }
        }
    }
    // (the soprano pre-tokenizer's rule inserts eos, which these lines insert anyway; an eos of no id is no id)
    for (const int64_t id : {e_eos, e_eot, e_eom}) {
        if (id != NO_ID) {
            eog.insert(id);
        }
    }
    // o200k_harmony / solar-open: <|end|> is not an end with <|return|> and <|call|> (or <|calls|> and <|flush|>)
    {
        bool    has_return = false, has_call = false, has_end = false, has_flush = false;
        int64_t end_id = NO_ID;
        for (const int64_t id : eog) {
            const std::string t = text_of(id);
            if (t == "<|return|>") {
                has_return = true;
            } else if (t == "<|call|>" || t == "<|calls|>") {
                has_call = true;
            } else if (t == "<|flush|>") {
                has_flush = true;
            } else if (t == "<|end|>") {
                has_end = true;
                end_id  = id;
            }
        }
        if ((has_return && has_call && has_end) || (has_call && has_flush && has_end)) {
            eog.erase(end_id);
        }
    }
    // gemma4, plamo, beam: </s> is a normal token
    {
        bool    marker = has("<rfl:parameter name=\"") != NO_ID;
        int64_t s_id   = NO_ID;
        for (const int64_t id : eog) {
            const std::string t = text_of(id);
            if (t == "<|tool_response>" || t == "<|plamo:eos|>") {
                marker = true;
            } else if (t == "</s>") {
                s_id = id;
            }
        }
        if (marker && s_id != NO_ID) {
            eog.erase(s_id);
        }
    }
    return std::vector<int32_t>(eog.begin(), eog.end());
}

bool template_compact_think(const std::string & t) {
    if (t.find("<think>") == std::string::npos) {
        return false;  // (the probe runs only for a template that supports reasoning)
    }
    const size_t      at   = t.rfind("add_generation_prompt");
    const std::string tail = at == std::string::npos ? t : t.substr(at);
    if (tail.find("<think></think>") != std::string::npos) {
        return true;
    }
    auto literal = [&](const std::string & s) {
        return tail.find("'" + s + "'") != std::string::npos || tail.find("\"" + s + "\"") != std::string::npos;
    };
    return literal("<think>") && literal("</think>");
}

bool template_tool_turn(const std::string & t) {
    static const std::string turn = "<|im_start|>tool";
    for (size_t p = t.find(turn); p != std::string::npos; p = t.find(turn, p + 1)) {
        const size_t q = p + turn.size();
        if (q == t.size()) {
            return true;
        }
        const char c = t[q];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
            return true;
        }
    }
    return false;
}

qwen4_signal qwen4_decide(const std::string & pre, const std::string & tmpl, uint32_t trunk_layers) {
    if (pre == "qwen4") {
        return qwen4_signal::pre;
    }
    if (template_compact_think(tmpl)) {
        return qwen4_signal::template_think;
    }
    if (template_tool_turn(tmpl)) {
        return qwen4_signal::template_tool;
    }
    if (trunk_layers != 48) {
        return qwen4_signal::trunk;
    }
    return qwen4_signal::none;
}

std::string qwen4_signal_text(qwen4_signal s, uint32_t trunk_layers) {
    switch (s) {
        case qwen4_signal::pre: return "decided by tokenizer.ggml.pre \"qwen4\"";
        case qwen4_signal::template_think:
            return "decided by the chat template's text (with thinking off it writes <think></think>)";
        case qwen4_signal::template_tool: return "decided by the chat template (it has the <|im_start|>tool turn)";
        case qwen4_signal::trunk:
            return strf("decided by the trunk layers (%u; Qwen3.8 has 48)", trunk_layers);
        default:
            return strf("no Qwen4 signal: tokenizer.ggml.pre is not \"qwen4\", the chat template has neither Qwen4's "
                        "thinking-off <think></think> nor its <|im_start|>tool turn, and the trunk has %u layers, as "
                        "Qwen3.8's", trunk_layers);
    }
}

// --- the session -----------------------------------------------------------------------------------------------

struct serve_session::impl {
    backend &       be;
    serve_options   opt;
    std::istream &  in;
    std::ostream &  out;
    std::ostream &  log;
    int64_t         n_ctx   = 0;
    uint32_t        n_vocab = 0;
    bool            out_broken = false;
    std::shared_ptr<channel> ch = std::make_shared<channel>();

    sampler              smp;
    gen_req              req;
    std::vector<field>   fields;
    std::vector<float>   logits;
    std::vector<uint8_t> end_mask;  // 1: the end set; 2: a request's stop_ids
    std::string          buf;

    // the conversation cache (7): q4_convo
    convo cv;

    // Pictures (3.3, GENI). The tower is built when the first picture arrives: its weights stay in the mmproj file,
    // it runs on the CPU, and nothing of it is kept beside the model on a GPU. A picture's rows are kept in a bounded
    // LRU cache (1/32 of host RAM clamped to 512..4096 MiB, or MAYA_VISION_CACHE_MIB), and any picture wholly within
    // the reused KV prefix skips vision encoding completely (#2215).
    std::unique_ptr<vision_tower>                              tower_;
    picture_lru_cache<std::shared_ptr<const vision_output>>    pictures_;
    // #2215: per-picture content spans of the live conversation so Turn 2 with cached img1 + new img2
    // reuses KV up to img2.start and skips encoding img1 completely, while invalidating if img1 changed.
    std::vector<maya::vision::VisionImageSpan>                 last_picture_spans;
    uint64_t                                                   vision_encode_calls_ = 0;
    uint64_t                                                   vision_encode_skips_ = 0;

    // Several conversations (--parallel, 3.4): a slot per conversation, each with its own sequence (its own convo),
    // sampler, end set, logits and request. One thread drives them (the worker), a step each in turn.
    struct mslot {
        int64_t              rid = -1;      // its request in flight (-1: free)
        gen_req              r;             // the request
        std::unique_ptr<sampler> smp;       // its sampler: its history and seed, its picks
        std::unique_ptr<convo>   cv;        // its conversation state (7)
        std::vector<uint8_t> end_mask;      // the end set plus its request's stop_ids (1 / 2)
        std::vector<float>   logits;        // the row its next token is picked from
        logprob_out          lp;
        enum class ph : uint8_t { free, prompt, decode } ph = ph::free;
        bool    prepared = false;           // cv.prepare has run
        int64_t n = 0, n_gen = 0, reused = 0, read = 0, off = 0;  // prompt length, written, reused, read, read here
        double  prompt_ms = 0.0, decode_ms = 0.0;
        clk::time_point  t0, t_dec;
        backend_counters c0, c0_dec;
        std::string      finish   = "cancel";
        std::string      err;
        bool             has_err  = false;
        halt             stopped_by = halt::none;
        bool             want_lp = false, think_open = false, think_done = false, st_on = false;
        int64_t          think_written = 0;
        std::vector<int32_t>                    st_written;  // starts= (3.2)
        std::vector<std::pair<int32_t, float>>  st_keep;
        std::vector<int64_t>                    snap_at;     // cv.prepare's points for this prompt
        prompt_plan                             plan;        // its pieces (a picture's rows among the text's tokens)
        std::vector<maya::vision::VisionImageSpan> picture_spans; // #2215: image spans cached in this slot's KV
        bool             cvec_on = false, ablate_on = false;  // its request's steering (the single path's rule)
        int32_t          pending = -1;      // the token written, not yet appended (the batched step)
        bool             fresh   = false;   // logits holds the row to pick from
        std::vector<int32_t> live;           // decoder's view of the sequence, including provisional inputs
        bool                 soft_close = false;
        int32_t              think_prev = -1;
        std::unique_ptr<spec_decoder> dec;
        std::unique_ptr<nc_json_lookup_drafter> nc_json_drafter;
        std::shared_ptr<std::atomic<bool>> cancel_flag;  // Finding 08: live cancellation atomic for grouped verify
        uint64_t                            used = 0;       // when this slot was last used
        maya::exec::SingleTerminalEventLatch terminal_latch;  // D2: single terminal event per request owner
        bool                 use_mk = false;
        std::vector<uint8_t> mk_q4rs;
        std::vector<int32_t> mk_prefix_ids;
        std::string          mk_salt;
    };
    int                                 n_par = 1;  // conversations at once (1: the path above)
    std::vector<std::unique_ptr<mslot>> slots;
    uint64_t                            use_clock = 0;
    maya::exec::ServeParallelLookupState par_lookup_{};

    uint32_t active_busy_slots() const {
        if (n_par <= 1) return 1u;
        uint32_t cnt = 0u;
        for (const auto & sp : slots) if (sp && sp->rid >= 0) ++cnt;
        return cnt;
    }

    // the watchdog (1.6): the last progress (steady-clock ns), the request it watches (< 0: none), writes under way
    std::atomic<int64_t>    wd_last{0};
    std::atomic<int64_t>    wd_req{-1};
    std::atomic<int>        wd_writing{0};
    std::mutex              wd_m;
    std::condition_variable wd_cv;
    bool                    wd_stop = false;

    static int64_t now_ns() {
        return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
    }
    impl(backend & b, const serve_options & o, std::istream & i, std::ostream & w, std::ostream & l) :
        be(b),
        opt(o),
        in(i),
        out(w),
        log(l),
        smp((int32_t) std::max<uint32_t>(1, b.info().n_vocab)),
        cv(b, convo_options_of(o, o.parallel <= 1), [&l](const std::string & s) {
            try {
                l << s << '\n';
                l.flush();
            } catch (...) {
            }
        }) {
        const backend_info & bi = be.info();
        n_vocab                 = bi.n_vocab;
        n_ctx                   = context_of(be, opt);
        if (n_vocab == 0) {
            throw error("serve: the backend has no vocabulary");
        }
        if (n_ctx <= 0 || n_ctx > bi.n_ctx) {
            throw error(strf("serve: a context of %lld positions, the backend holds %lld", (long long) n_ctx,
                             (long long) bi.n_ctx));
        }
        if (opt.prefill_chunk < 1) {
            throw error("serve: the prompt step must be at least one token");
        }
        end_mask.assign(n_vocab, 0);
        for (int32_t id : opt.end_ids) {
            if (id < 0 || (uint32_t) id >= n_vocab) {
                throw error(strf("serve: the end id %d is outside the vocabulary (0..%u)", id, n_vocab - 1));
            }
            end_mask[(size_t) id] = 1;
        }
        logits.reserve(n_vocab);
        par_lookup_.init(opt.engine_kind, opt.arch, opt.has_ds4_par_lookup, opt.ds4_par_lookup, opt.nc_lookup_json);
        {
            uint64_t vcap = opt.vision_cache_bytes;
            if (vcap == UINT64_MAX) {
                const char * env_v = std::getenv("MAYA_VISION_CACHE_MIB");
                if (env_v == nullptr || *env_v == '\0') {
                    env_v = std::getenv("MAYA_NC_VISION_CACHE_MIB");
                }
                if (env_v != nullptr && *env_v != '\0') {
                    char * end = nullptr;
                    const unsigned long long mib = std::strtoull(env_v, &end, 10);
                    if (end != env_v && *end == '\0') {
                        vcap = (mib > (UINT64_MAX >> 20)) ? (UINT64_C(4096) << 20) : (uint64_t) mib << 20;
                    } else {
                        vcap = default_vision_cache_bytes(os::query_memory().ram_total);
                    }
                } else {
                    vcap = default_vision_cache_bytes(os::query_memory().ram_total);
                }
            }
            pictures_.set_limits(vcap, 512);
        }
        if (o.parallel > 1) {
            if (o.parallel > bi.n_seq_max) {
                throw error(strf("serve: --parallel %d, and the backend holds %d sequence%s at once", o.parallel,
                                 bi.n_seq_max, bi.n_seq_max == 1 ? "" : "s"));
            }
            n_par = o.parallel;
            for (int i = 0; i < n_par; ++i) {
                slots.emplace_back(new mslot());
                mslot & s = *slots.back();
                s.smp.reset(new sampler((int32_t) std::max<uint32_t>(1, n_vocab)));
                // the first conversation keeps the conversations set aside in the file; the others in RAM only
                s.cv.reset(new convo(be, convo_options_of(opt, i == 0), [this](const std::string & x) { say(x); }));
                s.end_mask = end_mask;
                s.logits.reserve(n_vocab);
                s.used = ++use_clock;
            }
            ch->multi = true;
            say(strf("maya-core: %d conversations at once (--parallel): a GEN carries rid=<id>, its lines are tagged "
                     "with it; STOP <rid> / PAUSE <rid> end that one, a bare STOP / WRAP every one",
                     n_par));
            if (!opt.keep_file.empty()) {
                say(strf("maya-core: kept conversations are written to %s from the first conversation's state; the "
                         "others keep theirs in RAM", opt.keep_file.c_str()));
            }
        }
    }

    static convo_options convo_options_of(const serve_options & o, bool keep_file) {
        convo_options c;
        c.points_max    = o.snapshots_max;
        c.points_bytes  = o.snapshot_bytes;
        c.every         = o.snapshot_every;
        c.written_every = o.snapshot_written;
        c.turn_id       = o.turn_id;
        c.keep_max      = o.keep_max;
        c.keep_bytes    = o.keep_bytes;
        c.keep_min      = o.keep_min;
        c.file          = keep_file ? o.keep_file : std::string();
        c.key           = keep_file ? o.keep_key : std::string();
        c.projector_key = o.keep_projector_key.empty() ? std::string("none") : o.keep_projector_key;
        c.n_vocab       = o.keep_n_vocab;
        c.file_bytes    = o.keep_file_bytes;
        return c;
    }

    static std::vector<convo_image_span> to_convo_spans(const std::vector<maya::vision::VisionImageSpan> & spans) {
        std::vector<convo_image_span> out;
        out.reserve(spans.size());
        for (const auto & sp : spans) {
            out.push_back(convo_image_span{sp.start, sp.length, sp.p0, sp.content_hash});
        }
        return out;
    }

    // --- output ----------------------------------------------------------------------------------------------
    bool emit_raw(const char * data, size_t len) noexcept {
        ++wd_writing;  // a write the reader of stdout holds up is not a hang
        bool ok = false;
        try {
            out.write(data, static_cast<std::streamsize>(len));
            out.flush();
            ok = static_cast<bool>(out);
        } catch (...) {
            ok = false;
        }
        wd_last.store(now_ns());
        --wd_writing;
        if (!ok) {
            out_broken = true;
        }
        return ok;
    }

    void emit(const std::string & s) noexcept {
        (void) emit_raw(s.data(), s.size());
    }

    // The watchdog's thread: a request with no progress for opt.watchdog_s is a hang (issue #29).
    void watchdog_main() {
        const int64_t                limit = (int64_t) (opt.watchdog_s * 1e9);
        const auto                   nap   = std::chrono::nanoseconds(std::max<int64_t>(1000000, std::min<int64_t>(
                                                 limit / 8, INT64_C(1000000000))));
        std::unique_lock<std::mutex> lk(wd_m);
        while (!wd_stop) {
            wd_cv.wait_for(lk, nap);
            const int64_t r = wd_req.load();
            if (wd_stop || r < 0 || wd_writing.load() > 0) {
                continue;
            }
            const int64_t quiet = now_ns() - wd_last.load();
            if (quiet < limit) {
                continue;
            }
            const std::string line = strf("maya-core: the watchdog: request %lld made no progress for %.1f s "
                                          "(a hang, issue #29) - the engine ends (exit 4)", (long long) r,
                                          (double) quiet / 1e9);
            if (opt.on_hang) {
                wd_req.store(-1);  // once per request
                opt.on_hang(line);
                continue;
            }
            std::fprintf(stderr, "%s\n", line.c_str());
            std::fflush(nullptr);
            std::_Exit(4);
        }
    }

    // starts= (3.2): while the answer may still open with one of r.starts, only the next tokens of those it still
    // matches can be written; free once one is written whole or none matches (the server's openings_left)
    std::vector<int32_t> st_written;
    bool                 st_on = false;
    std::vector<std::pair<int32_t, float>> st_keep;

    std::vector<float>   st_row;

    const float * starts_mask(const gen_req & r, const float * row) {
        const size_t n = st_written.size();
        st_keep.clear();
        for (const std::vector<int32_t> & q : r.starts) {
            if (q.size() < n || !std::equal(st_written.begin(), st_written.end(), q.begin())) {
                continue;
            }
            if (q.size() == n) {
                st_on = false;
                return row;
            }
            st_keep.emplace_back(q[n], row[(size_t) q[n]]);
        }
        if (st_keep.empty()) {
            st_on = false;
            return row;
        }
        st_row.assign(n_vocab, -std::numeric_limits<float>::infinity());
        for (const auto & k : st_keep) {
            st_row[(size_t) k.first] = k.second;
        }
        return st_row.data();
    }

    // STAT's conversation-state keys (7.5): MiB held now (sequences, restore points, kept conversations), and kv_cap
    std::string kv_stat() const {
        const backend_memory m = be.memory();
        // with several conversations every slot owns its own state, so the kept ones are the slots' (the single
        // conversation's `cv` is not used then: n_par > 1 has every slot its own)
        uint64_t kept = 0;
        if (n_par > 1) {
            for (const auto & sp : slots) {
                kept += sp->cv->kept_bytes();
            }
        } else {
            kept = cv.kept_bytes();
        }
        return " kv_used=" + num((double) (m.sequences + m.restore_points + kept) / (1u << 20), 3) +
               " kv_cap=" + num(kv_cap_mib(be, opt), 3) + be.capture_stat();
    }

    // STAT's GPU expert-tier keys (PROTOCOL.md 10.3, serve/web/monitor.js TIER_SETS.qwen4moe): hit rate, RAM/file
    // fetches and promotions per token, tier counts and GiB. Empty on the CPU backend.
    std::string tier_stat(const backend_counters & c0_dec, int64_t n_gen) const {
        const backend_info & bi = be.info();
        if (bi.gpus <= 0) {
            return {};
        }
        constexpr double       k_gib = (double) (1ull << 30);
        const backend_counters c     = be.counters();
        const uint64_t         dh    = c.vram_hits >= c0_dec.vram_hits ? c.vram_hits - c0_dec.vram_hits : 0;
        const uint64_t         dl    = c.vram_lookups >= c0_dec.vram_lookups ? c.vram_lookups - c0_dec.vram_lookups : 0;
        const uint64_t         dram  = c.ram_fetches >= c0_dec.ram_fetches ? c.ram_fetches - c0_dec.ram_fetches : 0;
        const uint64_t         ddsk  = c.disk_fetches >= c0_dec.disk_fetches ? c.disk_fetches - c0_dec.disk_fetches : 0;
        const uint64_t         dpro  = c.promotions >= c0_dec.promotions ? c.promotions - c0_dec.promotions : 0;
        const double           inv   = n_gen > 0 ? 1.0 / (double) n_gen : 0.0;
        const double           hit   = dl > 0 ? (double) dh / (double) dl
                                              : (bi.experts_vram >= bi.experts_total ? 1.0 : 0.0);
        const uint64_t total_ram_b = bi.experts_ram_bytes + bi.experts_draft_ram_bytes;
        std::string s = strf(" vram_hit=%s ram_fetch=%s disk=%s promo=%s vram_used=%llu vram_slots=%llu ram_used=%llu "
                             "ram_slots=%llu vram_gb=%s ram_gb=%s disk_gb=%s",
                             num(hit, 4).c_str(), num((double) dram * inv, 2).c_str(), num((double) ddsk * inv, 2).c_str(),
                             num((double) dpro * inv, 2).c_str(), (unsigned long long) bi.experts_vram,
                             (unsigned long long) bi.experts_vram, (unsigned long long) bi.experts_ram,
                             (unsigned long long) bi.experts_ram, num((double) bi.experts_vram_bytes / k_gib, 2).c_str(),
                             num((double) total_ram_b / k_gib, 2).c_str(),
                             num((double) bi.experts_file_bytes / k_gib, 2).c_str());
        if (bi.experts_draft_ram_bytes > 0u) {
            s += strf(" trunk_ram_gb=%s draft_ram_gb=%s",
                      num((double) bi.experts_ram_bytes / k_gib, 2).c_str(),
                      num((double) bi.experts_draft_ram_bytes / k_gib, 2).c_str());
        }
        return s;
    }

    static std::pair<uint64_t, uint64_t> done_hits_lookups(const backend_counters & c0,
                                                           const backend_counters & c0_dec,
                                                           const backend_counters & c1) {
        if (c1.vram_lookups > c0_dec.vram_lookups) {
            return {c1.vram_hits - c0_dec.vram_hits, c1.vram_lookups - c0_dec.vram_lookups};
        }
        if (c1.vram_lookups > c0.vram_lookups) {
            return {c1.vram_hits - c0.vram_hits, c1.vram_lookups - c0.vram_lookups};
        }
        return {c1.expert_hits - c0.expert_hits, c1.expert_lookups - c0.expert_lookups};
    }

    void say(const std::string & s) noexcept {
        try {
            log << s << '\n';
            log.flush();
        } catch (...) {
        }
    }

    // --- control ---------------------------------------------------------------------------------------------
    halt halted(int64_t idx) const {
        const int how = ch->ending.load();
        if (how) {
            return how == 1 ? halt::quit : halt::eof;
        }
        if (ch->stop_at.load() == idx) {
            return halt::stop;
        }
        if (ch->pause_at.load() == idx) {
            return ch->pause_keep.load() ? halt::pause_keep : halt::pause;
        }
        return halt::none;
    }

    // Finding 11: Bind error cleanup strictly to request ownership. A keep=0 read-only request
    // performs ONLY idempotent ephemeral disposal and never calls destructive convo::drop().
    static void cleanup_request_convo(convo & c, bool keep_slot) {
        if (keep_slot) {
            c.drop();
        } else {
            c.end_ephemeral();
        }
    }

    // --- requests --------------------------------------------------------------------------------------------
    // Finding 12: noexcept const char * overload avoids std::string allocation BEFORE entering the guard.
    void refuse(const char * why, int64_t n_ids, int64_t idx) noexcept {
        char fallback_buf[256];
        int  fallback_len = std::snprintf(
            fallback_buf, sizeof(fallback_buf),
            "ERR request refused\nDONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0\n",
            (long long) n_ids);
        if (fallback_len < 0) fallback_len = 0;
        if (fallback_len >= (int) sizeof(fallback_buf)) fallback_len = (int) sizeof(fallback_buf) - 1;
        bool retired = false;
        bool emitted = false;
        try {
            const std::string msg = one_line((why && *why) ? std::string(why) : std::string("request refused"));
            say(std::string(kind_of(opt)) + " serve: refused a request: " + msg);
            const std::string line =
                "ERR " + msg + "\n" + strf("DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0\n", (long long) n_ids);
            ch->done(idx);
            retired = true;
            emitted = true;
            emit(line);
        } catch (...) {
            if (!retired) {
                try {
                    ch->done(idx);
                } catch (...) {
                }
            }
            if (!emitted && fallback_len > 0) {
                (void) emit_raw(fallback_buf, static_cast<size_t>(fallback_len));
            }
        }
    }

    void refuse(const std::string & why, int64_t n_ids, int64_t idx) noexcept {
        refuse(why.c_str(), n_ids, idx);
    }

    void command(const std::string & line) {
        std::vector<field> f;
        split(line, f);
        const std::string w = f.empty() ? std::string() : f[0].str();
        std::string       msg;
        if (w == "VLEND") {
            const uint64_t cap = be.vision_lend_cap();
            if (cap == 0) {
                msg = "VLEND: this engine lends no memory to a picture encoder (it sends no INFO vision_lend)";
            } else {
                uint64_t req = cap;
                if (f.size() >= 2) {
                    int64_t parsed = -1;
                    if (!to_i64(f[1].b, f[1].e, parsed) || parsed <= 0) {
                        emit("ERR VLEND: requested byte count must be a positive integer\n");
                        return;
                    }
                    req = static_cast<uint64_t>(parsed);
                }
                const uint64_t granted = be.vision_lend(req);
                if (granted == 0) {
                    emit("ERR VLEND: no lendable memory available\n");
                } else {
                    emit(strf("VLENT %llu\n", (unsigned long long) granted));
                }
                return;
            }
        } else if (w == "VRECLAIM") {
            const uint64_t cap = be.vision_lend_cap();
            if (cap == 0) {
                msg = "VRECLAIM: this engine has lent no memory";
            } else {
                uint64_t req = 0;
                if (f.size() >= 2) {
                    int64_t parsed = -1;
                    if (!to_i64(f[1].b, f[1].e, parsed) || parsed < 0) {
                        emit("ERR VRECLAIM: requested byte count must be a non-negative integer\n");
                        return;
                    }
                    req = static_cast<uint64_t>(parsed);
                }
                const uint64_t taken = be.vision_reclaim(req);
                emit(strf("VRECLAIMED %llu\n", (unsigned long long) taken));
                return;
            }
        } else {
            msg = "unknown command '" + w.substr(0, 40) + "'";
        }
        emit("ERR " + one_line(msg) + "\n");
    }

    bool finite_row() const {
        for (float x : logits) {
            if (!std::isfinite(x)) {
                return false;
            }
        }
        return true;
    }

    // --- pictures (3.3, GENI) -----------------------------------------------------------------------------------

    // The tower, built the first time a picture arrives (never at the start: a text-only session pays nothing).
    vision_tower & tower() {
        if (!tower_) {
            if (!opt.vision_proj) {
                throw error("GENI: this engine reads no pictures (it was started without --mmproj); send the prompt "
                            "with GEN");
            }
            vision_options vo;
            vo.n_threads = opt.vision_threads > 0 ? opt.vision_threads : be.info().n_threads;
            tower_.reset(new vision_tower(*opt.vision_proj, vo));
        }
        return *tower_;
    }

    // A picture's rows at the text position p0: the same arithmetic as --encode-image (the tower's own prepare(), then
    // encode()), kept in pictures_ LRU cache by the picture's pixels and p0. A miss runs the tower - the one slow step
    // of a request with a picture, said on a NOTE line so the server's log and the watchdog see it.
    std::shared_ptr<const vision_output> rows_for(const rgb_image & pic, int32_t p0,
                                                  const std::atomic<bool> * cancel = nullptr) {
        const std::string key = strf("%016llx:%d", (unsigned long long) picture_digest(pic), (int) p0);
        if (const auto * hit = pictures_.find(key)) {
            return *hit;
        }
        if (cancel && cancel->load(std::memory_order_relaxed)) {
            throw request_cancelled();
        }
        const rgb_image prepared = tower().prepare(pic);  // (MMI1 brings the size already: a copy)
        emit(strf("NOTE the vision tower reads a picture of %d x %d pixels (%d x %d after the resize) at position "
                  "%d\n", pic.width, pic.height, prepared.width, prepared.height, (int) p0));
        const clk::time_point          t0 = clk::now();
        std::shared_ptr<vision_output> out(new vision_output());
        if (!be.vision_encode_image(prepared, p0, *out, cancel)) {
            if (cancel && cancel->load(std::memory_order_relaxed)) {
                throw request_cancelled();
            }
            *out = tower().encode(prepared, p0);
        }
        ++vision_encode_calls_;
        const double                   ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (out->n_rows() <= 0 || (int64_t) out->embd.size() != out->n_rows() * out->n_embd ||
            (int64_t) out->pos.size() != out->n_rows() * 4) {
            throw error(strf("the vision tower gave %lld rows of %d for a picture of %d x %d pixels",
                             (long long) out->n_rows(), out->n_embd, prepared.width, prepared.height));
        }
        const uint64_t bytes = (uint64_t) out->embd.size() * sizeof(float) + (uint64_t) out->pos.size() * sizeof(int32_t);
        pictures_.put(key, out, bytes);
        say(strf("maya-core: vision: picture %d x %d, %lld rows of %d read in %s ms at position %d; the text "
                 "after it continues at %d", prepared.width, prepared.height, (long long) out->n_rows(), out->n_embd,
                 num(ms, 1).c_str(), (int) p0, (int) (p0 + out->n_pos)));
        return out;
    }

    // Lays the request's prompt out (prompt_plan) and validates picture placements WITHOUT invoking the vision encoder
    // yet (#2215), so cv.prepare() can determine `reused` first and skip encoding any picture wholly in [0, reused).
    std::string plan_prompt_layout(const gen_req & r, prompt_plan & plan) {
        plan = prompt_plan();
        plan.n = (int64_t) r.ids.size();
        if (!r.geni) {
            plan.pieces.push_back(prompt_plan::piece{0, plan.n, r.ids.data(), nullptr, nullptr});
            return "";
        }
        if (!opt.vision_proj) {
            return "GENI: this engine reads no pictures (" +
                   (opt.vision_off.empty() ? std::string("it was started without --mmproj, so it has no vision tower")
                                           : "--mmproj could not be used: " + opt.vision_off) +
                   "); send the prompt with GEN";
        }
        std::vector<mmi1_picture> pics;
        try {
            pics = vision_read_mmi1(r.pictures);
        } catch (const std::exception & e) {
            return std::string("GENI: ") + e.what();
        }
        if (pics.empty()) {
            return "GENI: " + r.pictures + " holds no picture";
        }
        std::sort(pics.begin(), pics.end(),
                  [](const mmi1_picture & a, const mmi1_picture & b) { return a.start < b.start; });
        const int64_t n_embd = (int64_t) be.info().n_embd;
        vision_tower * tw    = nullptr;
        try {
            tw = &tower();
        } catch (const std::exception & e) {
            return std::string("GENI: ") + e.what();
        }
        if (tw->proj().hp().n_out != n_embd) {
            return strf("GENI: the vision tower gave rows of %d, the text model reads %lld",
                        tw->proj().hp().n_out, (long long) n_embd);
        }
        const int32_t f          = tw->factor();
        const bool    hy4_flash  = tw->proj().hp().is_hy4_flash();
        const bool    pixtral    = tw->proj().hp().is_pixtral();
        const bool    linear_pos = hy4_flash || pixtral;
        if (opt.image_token < -1 || opt.image_break < -1 || opt.image_end < -1) {
            return "GENI: negative image token/break/end override is invalid";
        }
        if (pixtral && (tw->proj().hp().image_token_id < -1 || tw->proj().hp().image_break_token_id < -1 ||
                        tw->proj().hp().image_end_token_id < -1)) {
            return "GENI: projector carries invalid negative Pixtral token ID";
        }
        const int32_t img_tok_id = opt.image_token >= 0 ? opt.image_token : tw->proj().hp().image_token_id;
        const int32_t img_brk_id = opt.image_break >= 0 ? opt.image_break : tw->proj().hp().image_break_token_id;
        const int32_t img_end_id = opt.image_end   >= 0 ? opt.image_end   : tw->proj().hp().image_end_token_id;
        plan.token_pos.resize((size_t) plan.n);  // every input's t position (the text's are the tokens' positions)
        int64_t next   = 0;                      // the position the next input gets
        int64_t cursor = 0;
        std::string sig;
        for (size_t i = 0; i < pics.size(); ++i) {
            const mmi1_picture & p = pics[i];
            if (p.start < cursor || p.start >= plan.n) {
                return strf("GENI: picture %zu is placed at %lld: it must lie inside the prompt's %lld ids and after "
                            "the picture before it (input %lld)", i + 1, (long long) p.start, (long long) plan.n,
                            (long long) cursor);
            }
            if (p.start - cursor > INT32_MAX - next) {
                return strf("GENI: the text before picture %zu does not fit the positions an answer has", i + 1);
            }
            if (p.start > cursor) {
                for (int64_t k = cursor; k < p.start; ++k) {
                    plan.token_pos[(size_t) k] = (int32_t) (next + (k - cursor));
                }
                plan.pieces.push_back(prompt_plan::piece{cursor, p.start - cursor, r.ids.data() + cursor, nullptr,
                                                         plan.token_pos.data() + cursor});
                next += p.start - cursor;
            }
            image_size sz{};
            try {
                if (p.image.width <= 0 || p.image.height <= 0 ||
                    p.image.rgb.size() != (size_t) p.image.width * (size_t) p.image.height * 3u) {
                    throw error("GENI: picture has invalid dimensions or byte length");
                }
                sz = tw->target_size(p.image.width, p.image.height);
            } catch (const std::exception & e) {
                return std::string("GENI: ") + e.what();
            }
            const int64_t rows = tw->n_rows(sz.width, sz.height);
            if (rows <= 0 || rows > tw->max_rows()) {
                return strf("GENI: picture %zu (%dx%d) yields invalid row count %lld", i + 1, sz.width, sz.height,
                            (long long) rows);
            }
            const int32_t nx       = sz.width / f;
            const int32_t ny       = sz.height / f;
            const int64_t brk_span = (int64_t) ny * ((int64_t) nx + 1) - 1;
            bool has_img_breaks = false;
            int64_t span_toks   = rows;
            if (pixtral && ny > 1) {
                bool interleaved_ok = (img_brk_id >= 0 && p.start + brk_span <= plan.n);
                if (interleaved_ok) {
                    for (int32_t ry = 0; ry < ny && interleaved_ok; ++ry) {
                        const int64_t row_at = p.start + (int64_t) ry * ((int64_t) nx + 1);
                        if (img_tok_id >= 0) {
                            for (int32_t rx = 0; rx < nx; ++rx) {
                                if (r.ids[(size_t) (row_at + rx)] != img_tok_id) {
                                    interleaved_ok = false;
                                    break;
                                }
                            }
                        }
                        if (interleaved_ok && ry + 1 < ny && r.ids[(size_t) (row_at + nx)] != img_brk_id) {
                            interleaved_ok = false;
                        }
                    }
                }
                bool dense_ok = (p.start + rows <= plan.n);
                if (dense_ok) {
                    for (int64_t k = 0; k < rows; ++k) {
                        const int32_t tid = r.ids[(size_t) (p.start + k)];
                        if (img_tok_id >= 0) {
                            if (tid != img_tok_id) { dense_ok = false; break; }
                        } else if (img_brk_id >= 0 && tid == img_brk_id) {
                            dense_ok = false;
                            break;
                        }
                    }
                    if (dense_ok && img_brk_id >= 0 && p.start + rows < plan.n &&
                        r.ids[(size_t) (p.start + rows)] == img_brk_id) {
                        dense_ok = false;
                    }
                }
                if (interleaved_ok) {
                    has_img_breaks = true;
                    span_toks      = brk_span;
                    if (img_end_id >= 0 &&
                        (p.start + span_toks >= plan.n || r.ids[(size_t) (p.start + span_toks)] != img_end_id)) {
                        return strf("GENI: picture %zu is missing image end token (id %d) at %lld",
                                    i + 1, img_end_id, (long long) (p.start + span_toks));
                    }
                } else if (dense_ok) {
                    has_img_breaks = false;
                    span_toks      = rows;
                    if (img_end_id >= 0 &&
                        (p.start + span_toks >= plan.n || r.ids[(size_t) (p.start + span_toks)] != img_end_id)) {
                        return strf("GENI: picture %zu is missing image end token (id %d) at %lld",
                                    i + 1, img_end_id, (long long) (p.start + span_toks));
                    }
                } else {
                    if (p.start + rows > plan.n) {
                        return strf("GENI: picture %zu needs %lld image tokens from %lld; the prompt's ids hold %lld",
                                    i + 1, (long long) (img_brk_id >= 0 ? brk_span : rows), (long long) p.start,
                                    (long long) (plan.n - p.start));
                    }
                    return strf("GENI: picture %zu at %lld has malformed Pixtral placeholder/break layout "
                                "(expected %dx%d placeholders id=%d with break id=%d)",
                                i + 1, (long long) p.start, nx, ny, img_tok_id, img_brk_id);
                }
            } else {
                if (p.start + span_toks > plan.n) {
                    return strf("GENI: picture %zu needs %lld image tokens from %lld; the prompt's ids hold %lld",
                                i + 1, (long long) span_toks, (long long) p.start, (long long) (plan.n - p.start));
                }
                if (img_tok_id >= 0) {
                    for (int64_t k = 0; k < rows; ++k) {
                        if (r.ids[(size_t) (p.start + k)] != img_tok_id) {
                            return strf("GENI: the prompt's ids from %lld are not the picture's image tokens (id %d); the "
                                        "server writes %lld of them there", (long long) p.start, img_tok_id,
                                        (long long) rows);
                        }
                    }
                }
                if (pixtral && img_end_id >= 0) {
                    if (p.start + span_toks >= plan.n || r.ids[(size_t) (p.start + span_toks)] != img_end_id) {
                        return strf("GENI: picture %zu is missing image end token (id %d) at %lld",
                                    i + 1, img_end_id, (long long) (p.start + span_toks));
                    }
                }
            }
            const int32_t n_pos = linear_pos ? (int32_t) span_toks : vision_text_advance(nx, ny);
            if (next + (int64_t) n_pos > INT32_MAX) {
                return strf("GENI: picture %zu does not fit the positions an answer has", i + 1);
            }
            for (int64_t k = 0; k < span_toks; ++k) {
                plan.token_pos[(size_t) (p.start + k)] = linear_pos ? (int32_t) (next + k) : (int32_t) next;
            }
            prompt_plan::pending_picture pp;
            pp.start       = p.start;
            pp.rows        = rows;
            pp.span_tokens = span_toks;
            pp.p0          = (int32_t) next;
            pp.nx          = nx;
            pp.ny          = ny;
            pp.pic         = std::move(pics[i]);
            if (has_img_breaks) {
                pp.row_piece_indices.reserve((size_t) ny);
                for (int32_t ry = 0; ry < ny; ++ry) {
                    const int64_t row_at = p.start + (int64_t) ry * ((int64_t) nx + 1);
                    pp.row_piece_indices.push_back(plan.pieces.size());
                    plan.pieces.push_back(prompt_plan::piece{row_at, nx, nullptr, nullptr, nullptr});
                    if (ry + 1 < ny) {
                        const int64_t brk_at = row_at + nx;
                        plan.pieces.push_back(prompt_plan::piece{brk_at, 1, r.ids.data() + brk_at, nullptr,
                                                                 plan.token_pos.data() + brk_at});
                    }
                }
                pp.piece_index = pp.row_piece_indices.front();
            } else {
                pp.piece_index = plan.pieces.size();
                plan.pieces.push_back(prompt_plan::piece{p.start, rows, nullptr, nullptr, nullptr});
            }
            plan.pending.push_back(std::move(pp));
            plan.has_pictures_ = true;
            const uint64_t dig = picture_digest(plan.pending.back().pic.image);
            plan.spans.push_back(maya::vision::VisionImageSpan{p.start, span_toks, (int32_t) next, dig});
            sig += strf("%016llx@%lld;", (unsigned long long) dig, (long long) next);
            next += n_pos;
            cursor = p.start + span_toks;
        }
        if (cursor < plan.n) {
            for (int64_t k = cursor; k < plan.n; ++k) {
                plan.token_pos[(size_t) k] = (int32_t) (next + (k - cursor));
            }
            plan.pieces.push_back(prompt_plan::piece{cursor, plan.n - cursor, r.ids.data() + cursor, nullptr,
                                                     plan.token_pos.data() + cursor});
        }
        plan.signature = sig;
        // where the answer's first token goes: after the prompt's last input. A prompt that ends at a picture's last
        // row would otherwise put it at that row's t (p0) + 1 instead of the picture's advance (next)
        if (next + (plan.n - cursor) > (int64_t) INT32_MAX) {
            return "GENI: the prompt's last position does not fit the positions an answer has";
        }
        plan.next_pos = (int32_t) (next + (plan.n - cursor));
        return "";
    }

    // Encodes only those pictures whose token span extends past the reused KV prefix (#2215).
    void encode_prompt_pictures(prompt_plan & plan, int64_t reused, const std::atomic<bool> * cancel = nullptr) {
        if (plan.pending.empty()) {
            return;
        }
        for (const prompt_plan::pending_picture & pp : plan.pending) {
            const int64_t span = pp.span_tokens > 0 ? pp.span_tokens : pp.rows;
            if (!picture_needs_encode(pp.start, span, reused)) {
                ++vision_encode_skips_;
                continue;
            }
            std::shared_ptr<const vision_output> out = rows_for(pp.pic.image, pp.p0, cancel);
            if (out->n_rows() != pp.rows) {
                throw error(strf("GENI: vision tower row count %lld disagreed with planned %lld",
                                 (long long) out->n_rows(), (long long) pp.rows));
            }
            if (!pp.row_piece_indices.empty()) {
                for (size_t ry = 0; ry < pp.row_piece_indices.size(); ++ry) {
                    const int64_t row_off = (int64_t) ry * pp.nx;
                    std::vector<int32_t> row_pos((size_t) pp.nx * 4u);
                    for (int32_t rx = 0; rx < pp.nx; ++rx) {
                        const int32_t p = pp.p0 + (int32_t) ry * (pp.nx + 1) + rx;
                        row_pos[(size_t) rx * 4u + 0u] = p;
                        row_pos[(size_t) rx * 4u + 1u] = p;
                        row_pos[(size_t) rx * 4u + 2u] = p;
                        row_pos[(size_t) rx * 4u + 3u] = p;
                    }
                    plan.owned_pos.push_back(std::move(row_pos));
                    plan.pieces[pp.row_piece_indices[ry]].embd = out->embd.data() + row_off * out->n_embd;
                    plan.pieces[pp.row_piece_indices[ry]].pos  = plan.owned_pos.back().data();
                }
            } else {
                plan.pieces[pp.piece_index].embd = out->embd.data();
                plan.pieces[pp.piece_index].pos  = out->pos.data();
            }
            plan.held.push_back(std::move(out));
        }
        plan.pending.clear();
    }

    void gen(const std::string & line, int64_t idx) {
        // Finding 12: Install outermost non-allocating retirement & fallback terminal guard at entry.
        char entry_fallback_buf[256];
        int  entry_fallback_len = std::snprintf(
            entry_fallback_buf, sizeof(entry_fallback_buf),
            "ERR internal error\nDONE 0 0 0.0 0.0 cancel 0 0 0 0 0\n");
        if (entry_fallback_len < 0) entry_fallback_len = 0;
        if (entry_fallback_len >= (int) sizeof(entry_fallback_buf)) {
            entry_fallback_len = (int) sizeof(entry_fallback_buf) - 1;
        }
        bool solo_settled = false;
        auto entry_guard = maya::exec::make_scope_exit([&]() noexcept {
            if (!solo_settled) {
                solo_settled = true;
                try {
                    ch->done(idx);
                } catch (...) {
                }
                if (entry_fallback_len > 0) {
                    (void) emit_raw(entry_fallback_buf, static_cast<size_t>(entry_fallback_len));
                }
            }
        });

        const clk::time_point t0 = clk::now();
        struct watch {  // the watchdog watches this request until its DONE is written (1.6)
            impl & p;
            watch(impl & q, int64_t i) : p(q) {
                p.wd_last.store(now_ns());
                p.wd_req.store(i);
            }
            ~watch() { p.wd_req.store(-1); }
        } watching(*this, idx);
        gen_req &             r  = req;
        std::string           why = parse_gen(line, n_vocab, opt.logprobs_max, opt.draft, fields, r);
        r.draft.mtp    = r.draft.mtp && opt.draft.mtp;  // (a request turns a source off, never on)
        par_lookup_.adjust_draft_params(r.draft, opt.draft.lookup);
        // len(ids) + max_new + 8 > context, without the sum: max_new may be as large as int64 (n_ctx and the ids are
        // far below that, so the room cannot overflow)
        const int64_t room = n_ctx - 8 - (int64_t) r.ids.size();
        if (why.empty() && r.slot >= 0 && r.slot != 0) {
            why = strf("slot %d is out of range (0..0)", r.slot);
        }
        if (why.empty() && r.max_new > room) {
            why = strf("the prompt's %lld tokens and max_new %lld do not fit the context of %lld positions with 8 kept "
                       "free: there is room for %lld new tokens", (long long) r.ids.size(), (long long) r.max_new,
                       (long long) n_ctx, (long long) std::max<int64_t>(0, room));
        }
        if (why.empty()) {
            try {
                smp.reset(r.sp, r.has_seed ? r.seed : sampler::entropy_seed());
            } catch (const std::exception & e) {
                why = e.what();
                if (why.empty()) why = "failed to configure sampler";
            }
        }
        if (!why.empty()) {
            refuse(why.c_str(), r.n_ids, idx);
            solo_settled = true;
            return;
        }
        // the prompt's layout: text tokens, a picture's rows, text again (3.3). Pictures are validated here and
        // encoded only after cv.prepare() determines `reused`, skipping pictures wholly inside the reused KV prefix.
        prompt_plan plan;
        try {
            why = plan_prompt_layout(r, plan);
        } catch (const std::exception & e) {
            why = e.what();
            if (why.empty()) why = "failed to plan prompt layout";
        }
        if (!why.empty()) {
            refuse(why.c_str(), r.n_ids, idx);
            solo_settled = true;
            return;
        }
        std::vector<uint8_t> mk_q4rs;
        std::vector<int32_t> mk_prefix_ids;
        std::string          mk_salt;
        const bool           use_mk = r.has_mongrel_kv();
        if (use_mk) {
            why = prepare_mongrel_kv_req(r, mk_q4rs, mk_prefix_ids, mk_salt);
            if (!why.empty()) {
                refuse(why.c_str(), r.n_ids, idx);
                solo_settled = true;
                return;
            }
        }

        const int64_t    n = (int64_t) r.ids.size();
        backend_counters c0{};
        backend_counters c0_dec{};
        int64_t                n_gen = 0, reused = 0, read = 0;
        double                 prompt_ms = 0.0, decode_ms = 0.0;
        const char *           finish = "cancel";
        halt                   stopped_by = halt::none;
        std::string            err;
        bool                   has_err = false;
        clk::time_point        t_dec = t0;
        const bool             want_lp = r.logprobs >= 0;
        std::unique_ptr<spec_decoder> dec;  // the decode loop, with or without drafts (q4_draft.h)
        std::string            native_dp_line;
        uint64_t               native_kept = 0, native_offered = 0;
        // steering (PARITY.md rows control-vectors, ablation): a loaded vector or direction is on by the request's
        // key; one that is not loaded is not applied (the key is then moot, PROTOCOL.md 3.2)
        const bool cvec_on   = opt.cvec_loaded && r.cvec;
        const bool ablate_on = opt.ablate_loaded && (r.has_ablate ? r.ablate : opt.ablate_default);

        for (int32_t id : r.stop_ids) {
            if (end_mask[(size_t) id] == 0) {
                end_mask[(size_t) id] = 2;
            }
        }
        bool eph_disposed = false;
        auto solo_cleanup = maya::exec::make_scope_exit([&]() noexcept {
            for (int32_t id : r.stop_ids) {
                if (end_mask[(size_t) id] == 2) {
                    end_mask[(size_t) id] = 0;
                }
            }
            if (!r.keep && !eph_disposed) {
                try {
                    cv.end_ephemeral();
                } catch (...) {
                }
            }
        });

        const auto req_cancel = ch->cancel_flag_for_idx(idx);
        try {
            c0     = be.counters();
            c0_dec = c0;
            stopped_by = halted(idx);  // a STOP that came with its GEN: nothing is read
            if (stopped_by == halt::none) {
                // where it goes on from, and the restore points to take while it is read (room made for them)
                append_options ao;
                ao.cvec   = cvec_on;
                ao.ablate = ablate_on;
                ao.cancel = req_cancel.get();
                // exact Q4CV v2 steering binding: parks mismatched live state on keep=1, isolated on keep=0
                cv.set_steering_binding(make_steering_binding(opt.cvec_hash, opt.cvec_scale, opt.cvec_add, cvec_on,
                                                              opt.ablate_hash, opt.ablate_scale, ablate_on),
                                        r.keep);
                // #2215 + H41b: pass ordered image spans + digests into convo::prepare so KV trims cleanly to
                // pic_mismatch (keeping valid earlier image/text prefix) instead of dropping all the way to 0.
                const std::vector<convo_image_span> cv_spans = to_convo_spans(plan.spans);
                if (use_mk) {
                    cv.inject_mongrel_kv(mk_prefix_ids, mk_q4rs, mk_salt);
                    reused = cv.prepare_mongrel_continuation(r.ids, r.marks, ao.snap_at);
                    mk_q4rs.clear();
                } else {
                    if (r.keep && cv.live().empty()) last_picture_spans.clear();
                    reused = cv.prepare(r.ids, r.marks, ao.snap_at, opt.no_reuse || r.cold, cv_spans, r.keep, r.cache_salt);
                }
                if (!r.keep) ao.snap_at.clear();
                encode_prompt_pictures(plan, reused, req_cancel.get());
                const std::vector<int64_t> snaps = ao.snap_at;  // the prompt's points, in id indices
                const int32_t seq = cv.seq();

                // the prompt: its pieces (a picture's rows among the text's tokens), one PP line per step; the control
                // lines are looked at between steps
                ao.logits              = logits_mode::last;
                ao.logits_out          = &logits;
                ao.chunk               = opt.prefill_chunk;
                ao.allow_prefix_attach = !(opt.no_reuse || r.cold || use_mk || !r.cache_salt.empty());
                ao.allow_prefix_seal   = !(use_mk || !r.cache_salt.empty());
                logits.clear();
                int64_t done_before = 0;  // the inputs of the pieces before this one (from `reused` on)
                bool    quiet       = stopped_by != halt::none || out_broken;
                for (size_t pi = 0; !quiet && pi < plan.pieces.size(); ++pi) {
                    const prompt_plan::piece & pc = plan.pieces[pi];
                    if (pc.at + pc.n <= reused) {
                        continue;
                    }
                    const int64_t skip = std::max<int64_t>(0, reused - pc.at);
                    seq_input     pin;
                    pin.n = pc.n - skip;
                    if (pc.tokens) {
                        pin.tokens = pc.tokens + skip;
                        pin.pos    = pc.pos ? pc.pos + skip : nullptr;
                    } else {
                        pin.embd = pc.embd + skip * (int64_t) be.info().n_embd;
                        pin.pos  = pc.pos + 4 * skip;
                    }
                    if (r.keep) {
                        snaps_between(snaps, pc.at + skip, pc.at + pc.n, ao.snap_at);
                    } else {
                        ao.snap_at.clear();
                    }
                    ao.progress = [&](int64_t done, int64_t) {
                        const double ms = ms_between(t0, clk::now());
                        emit(strf("PP %lld %lld %s %s %lld\n", (long long) (reused + done_before + done),
                                  (long long) n, num(ms, 1).c_str(),
                                  num(ms > 0.0 ? (double) (done_before + done) * 1000.0 / ms : 0.0, 1).c_str(),
                                  (long long) reused));
                        stopped_by = halted(idx);
                        return stopped_by == halt::none && !out_broken;
                    };
                    const append_result ar = be.append(seq, pin, ao);
                    cv.read(r.ids, pc.at + skip, ar.n_done, ar.snaps);
                    read += ar.n_done;
                    done_before += ar.n_done;
                    if (stopped_by == halt::none) stopped_by = halted(idx);
                    quiet = stopped_by != halt::none || out_broken || ar.n_done != pin.n;
                }
                prompt_ms = ms_between(t0, clk::now());
                t_dec     = clk::now();
                c0_dec    = be.counters();
                cv.set_image_spans(cv_spans);
                if (r.keep) {
                    last_picture_spans.clear();
                    for (const auto & sp : cv.live_image_spans()) {
                        last_picture_spans.push_back(
                            maya::vision::VisionImageSpan{sp.start, sp.length, sp.p0, sp.digest});
                    }
                }

                if (stopped_by == halt::none && !out_broken && read == n - reused) {
                    if (logits.size() != n_vocab) {
                        throw error(strf("the backend gave %zu logits for a vocabulary of %u", logits.size(),
                                         n_vocab));
                    }
                    if (!finite_row()) {
                        std::string extra;
                        try {
                            cleanup_request_convo(cv, r.keep);
                        } catch (const std::exception & ce) {
                            extra = std::string(" (cleanup also failed: ") + ce.what() + ")";
                        } catch (...) {
                            extra = " (cleanup also failed)";
                        }
                        throw error(strf("non-finite logits (NaN or infinity) after the prompt's %lld tokens: the "
                                         "conversation's state was dropped", (long long) n) + extra);
                    }
                    smp.accept(r.ids.data(), r.ids.size());

                    // the answer: rounds of the decode loop, each one append (the pending token and its drafts)
                    std::vector<int32_t> live = cv.live();  // what the sequence holds; the decoder keeps it true
                    st_written.clear();
                    st_on = !r.starts.empty();
                    // the soft close (6.4): past think_soft, a boundary token (one in think_stop, or one in think_weak
                    // when the token before it is not in think_dig) closes the reasoning with think_end at the next
                    // step, as WRAP does; the decoder forces that token (no sampler call, no draw) and think_prev is
                    // the weak table's token before it
                    bool    think_open    = r.think_end >= 0 && r.think_open < 0;
                    bool    think_done    = false;
                    bool    soft_close    = false;
                    // the weak table's "token before it": the last prompt token, since a request restarted inside the
                    // reasoning (a PAUSE slice, the loop guard, a fair slice) has that predecessor in the prompt
                    int32_t think_prev    = live.empty() ? -1 : live.back();
                    int64_t think_written = 0;
                    int64_t dec_gen       = 0;
                    decode_setup ds;
                    ds.be           = &be;
                    ds.seq          = seq;
                    ds.live         = &live;
                    ds.smp          = &smp;
                    ds.end_mask     = end_mask.data();
                    ds.prompt       = r.ids.data();
                    ds.n_prompt     = r.ids.size();
                    ds.max_new      = r.max_new;
                    ds.think_budget = r.think_open >= 0 ? -1 : r.think_budget;
                    ds.think_end    = r.think_end;
                    ds.think_also   = r.think_also;
                    ds.want_lp      = want_lp;
                    ds.cvec         = cvec_on;
                    ds.ablate       = ablate_on;
                    ds.draft        = r.draft;
                    ds.more         = opt.extra_drafters;
                    auto solo_nc_json_drafter = par_lookup_.make_nc_drafter(r.draft);
                    if (solo_nc_json_drafter) ds.more.push_back(solo_nc_json_drafter.get());
                    ds.first_pos    = plan.next_pos;  // (a prompt that ended at a picture: the text goes on at p0 + max(nx, ny))
                    ds.stat_every   = opt.stat_every;
                    ds.emit         = [&](const std::string & s) { emit(s); };
                    ds.halted       = [&]() {
                        stopped_by = halted(idx);
                        return stopped_by != halt::none || out_broken ? 1 : 0;
                    };
                    ds.wrap = [&]() {
                        return think_open &&
                               ((r.think_open >= 0 && r.think_budget >= 0 && think_written >= r.think_budget) ||
                                soft_close || ch->wrap_at.load() == idx);
                    };
                    if (st_on) {
                        ds.shape = [&](const float * row) -> const float * {
                            return st_on ? starts_mask(r, row) : row;
                        };
                    }
                    ds.wrote = [&](int32_t tok) {
                        ++dec_gen;
                        if (think_open) {
                            ++think_written;
                            if (tok == r.think_end || (r.think_also >= 0 && tok == r.think_also)) {
                                think_open = false;  // (6.2: think_end_also ends the reasoning, and its budget, too)
                                think_done = true;
                                soft_close = false;
                            } else if (r.think_soft >= 0 && think_written >= r.think_soft &&
                                       (in_table(r.think_stop, tok) ||
                                        (in_table(r.think_weak, tok) && !in_table(r.think_dig, think_prev)))) {
                                soft_close = true;  // (6.4: past the soft budget, a sentence's or line's end closes it)
                            }
                        } else if (r.think_open >= 0 && r.think_end >= 0 && !think_done && tok == r.think_open) {
                            think_open    = true;
                            think_written = 0;
                            soft_close    = false;
                        }
                        think_prev = tok;
                        if (st_on) {
                            st_written.push_back(tok);
                        }
                    };
                    ds.stat_extra = [&]() { return kv_stat() + tier_stat(c0_dec, dec_gen); };
                    // Finding 11: Disable periodic snapshot sync on keep=0 read-only requests.
                    ds.sync_every = r.keep ? opt.snapshot_written : 0;
                    ds.held       = [&](const std::vector<int32_t> & now) {
                        for (size_t i = cv.live().size(); i < now.size(); ++i) {
                            cv.written(now[i]);
                        }
                    };
                    // Fast native GPU speculative loop (e.g., GGUF DSpark on ik2) when no MTP/trained
                    // spec_decoder source is active and the request is plain greedy.
                    const bool try_native_spec =
                        be.has_native_spec() && !be.info().mtp && opt.extra_drafters.empty() &&
                        r.draft.mtp && opt.draft.mtp && r.draft.window > 1 &&
                        smp.plain_greedy() && !want_lp && !st_on && !cvec_on && !ablate_on &&
                        r.think_end < 0 && plan.next_pos < 0 && opt.snapshot_written <= 0;
                    bool used_native_spec = false;
                    if (try_native_spec) {
                        const int32_t first_tok = smp.sample(logits.data());
                        if (first_tok >= 0 && static_cast<uint32_t>(first_tok) < n_vocab) {
                            std::vector<int32_t> nout;
                            if (be.run_native_spec_greedy(seq, first_tok, r.max_new, end_mask.data(), nout,
                                                          native_dp_line)) {
                                used_native_spec = true;
                                for (size_t ni = 0; ni < nout.size(); ++ni) {
                                    const int32_t tok = nout[ni];
                                    smp.accept(tok);
                                    if (ni + 1u < nout.size()) {
                                        cv.written(tok);
                                    }
                                    emit(strf("T %d\n", tok));
                                }
                                n_gen = static_cast<int64_t>(nout.size());
                                if (!nout.empty() && end_mask[static_cast<size_t>(nout.back())]) {
                                    finish = "stop";
                                } else if (n_gen >= r.max_new) {
                                    finish = "length";
                                }
                                unsigned long long k_u = 0, o_u = 0;
                                if (std::sscanf(native_dp_line.c_str(), "DP kept=%llu offered=%llu", &k_u, &o_u) == 2) {
                                    native_kept    = k_u;
                                    native_offered = o_u;
                                }
                            }
                        }
                    }
                    if (!used_native_spec) {
                        dec.reset(new spec_decoder(ds));
                        dec->begin(logits.data());
                        while (!dec->done()) {
                            dec->round();
                        }
                        dec->settle();
                        if (dec->halt_code() == 0) {
                            finish = dec->finish_word();
                        }
                    }
                    decode_ms = ms_between(t_dec, clk::now());
                }
            }
        } catch (const std::exception & e) {
            has_err = true;
            try {
                err = e.what();
                if (err.empty()) err = "the request failed";
            } catch (...) {
                err.clear();
            }
            if (prompt_ms == 0.0) {
                prompt_ms = ms_between(t0, clk::now());
            } else {
                decode_ms = ms_between(t_dec, clk::now());
            }
            if (dec) {
                try { dec->abandon(); } catch (...) {}
            }
            try {
                cleanup_request_convo(cv, r.keep);
            } catch (...) {
            }
            finish = "cancel";
        } catch (...) {
            has_err = true;
            err.clear();
            if (prompt_ms == 0.0) {
                prompt_ms = ms_between(t0, clk::now());
            } else {
                decode_ms = ms_between(t_dec, clk::now());
            }
            if (dec) {
                try { dec->abandon(); } catch (...) {}
            }
            try {
                cleanup_request_convo(cv, r.keep);
            } catch (...) {
            }
            finish = "cancel";
        }
        // Finding 11: Dispose keep=0 ephemeral fork & restore any suspended live owner BEFORE emitting DONE,
        // so restoration failures surface as ERR + DONE cancel instead of false success.
        if (!r.keep) {
            eph_disposed = true;
            try {
                cv.end_ephemeral();
            } catch (const std::exception & e) {
                if (!has_err) {
                    has_err = true;
                    try { err = e.what(); } catch (...) { err.clear(); }
                }
                finish = "cancel";
            } catch (...) {
                has_err = true;
                finish  = "cancel";
            }
        }
        if (!has_err && err.empty() && stopped_by == halt::pause_keep && r.keep) {
            try {
                cv.keep();  // PAUSE keep: this conversation's state stays for its next turn (7.3)
            } catch (const std::exception & e) {
                has_err = true;
                try { err = e.what(); } catch (...) { err.clear(); }
                finish = "cancel";
            } catch (...) {
                has_err = true;
                finish  = "cancel";
            }
        }
        if (dec) {
            n_gen = dec->generated();
        }
        const draft_stats dst = dec ? dec->stats() : draft_stats();
        const bool is_err = has_err || !err.empty();

        char fallback_buf[256];
        int  fallback_len = 0;
        if (is_err) {
            fallback_len = std::snprintf(
                fallback_buf, sizeof(fallback_buf),
                "ERR internal error\nDONE %lld %lld 0.0 0.0 cancel 0 0 %lld 0 0\n",
                (long long) n_gen, (long long) n, (long long) reused);
        } else {
            fallback_len = std::snprintf(
                fallback_buf, sizeof(fallback_buf),
                "DONE %lld %lld 0.0 0.0 %s 0 0 %lld 0 0\n",
                (long long) n_gen, (long long) n, finish, (long long) reused);
        }
        if (fallback_len < 0) fallback_len = 0;
        if (fallback_len >= (int) sizeof(fallback_buf)) fallback_len = (int) sizeof(fallback_buf) - 1;

        backend_counters c1 = c0_dec;
        try {
            c1 = be.counters();
        } catch (...) {
        }
        solo_settled = true;
        bool emitted_terminal = false;
        try {
            std::string fin = finish;
            if (is_err) {
                fin += " (error)";
            } else if (stopped_by != halt::none && std::string(finish) == "cancel") {
                fin += strf(" (%s)", halt_name(stopped_by));
            }
            const bool has_trained = !opt.extra_drafters.empty() || par_lookup_.has_nc_table();
            const bool drafted = !native_dp_line.empty() ||
                                 (r.draft.on(has_trained) && (opt.draft.mtp || opt.draft.lookup || has_trained));
            const uint64_t total_kept    = !native_dp_line.empty() ? native_kept : dst.kept_all();
            const uint64_t total_offered = !native_dp_line.empty() ? native_offered : dst.offered_all();
            if (drafted) {
                fin += strf("; drafts %llu of %llu kept (mtp %llu/%llu, lookup %llu/%llu), %llu appends",
                            (unsigned long long) total_kept, (unsigned long long) total_offered,
                            (unsigned long long) (dst.kept[(int) draft_source::mtp] + dst.kept[(int) draft_source::trained] +
                                                  native_kept),
                            (unsigned long long) (dst.offered[(int) draft_source::mtp] + dst.offered[(int) draft_source::trained] +
                                                  native_offered),
                            (unsigned long long) dst.kept[(int) draft_source::lookup],
                            (unsigned long long) dst.offered[(int) draft_source::lookup],
                            (unsigned long long) dst.appends);
            }
            say(strf("%s serve: prompt %lld tokens (%lld reused) in %s ms, %s tok/s; decode %lld tokens in %s ms, "
                     "%s tok/s; %s", kind_of(opt), (long long) n, (long long) reused, num(prompt_ms, 1).c_str(),
                     num(prompt_ms > 0.0 ? (double) read * 1000.0 / prompt_ms : 0.0, 1).c_str(), (long long) n_gen,
                     num(decode_ms, 1).c_str(), num(decode_ms > 0.0 ? (double) n_gen * 1000.0 / decode_ms : 0.0, 1).c_str(),
                     fin.c_str()));
            std::string tail;
            if (is_err) {
                const std::string emsg = err.empty() ? std::string("internal error") : one_line(err);
                say("maya-core: error: " + emsg);
                tail = "ERR " + emsg + "\n";
            } else if (drafted) {
                tail = (!native_dp_line.empty() ? native_dp_line : dst.dp_line("")) + "\n";
            }
            const auto hl = done_hits_lookups(c0, c0_dec, c1);
            tail += strf("DONE %lld %lld %s %s %s %llu %llu %lld %llu %llu\n", (long long) n_gen, (long long) n,
                         num(prompt_ms, 1).c_str(), num(decode_ms, 1).c_str(), finish,
                         (unsigned long long) total_kept, (unsigned long long) total_offered, (long long) reused,
                         (unsigned long long) hl.first, (unsigned long long) hl.second);
            ch->done(idx);
            emitted_terminal = true;
            emit(tail);
        } catch (...) {
            try {
                ch->done(idx);
            } catch (...) {
            }
            if (!emitted_terminal && fallback_len > 0) {
                (void) emit_raw(fallback_buf, static_cast<size_t>(fallback_len));
            }
        }
    }

    // --- several conversations (3.4) -----------------------------------------------------------------------------

    static bool finite_row_of(const std::vector<float> & v) {
        for (float x : v) {
            if (!std::isfinite(x)) {
                return false;
            }
        }
        return true;
    }

    mslot * slot_of(int64_t rid) {
        for (auto & sp : slots) {
            if (sp->rid == rid) {
                return sp.get();
            }
        }
        return nullptr;
    }

    // Validate & stage a MongrelKV request BEFORE mutating any sequence state (two-phase atomic).
    // Returns "" on success, or an error string prefixed with `mongrel_kv:<status_code>: `.
    std::string prepare_mongrel_kv_req(const gen_req & r, std::vector<uint8_t> & out_q4rs,
                                       std::vector<int32_t> & out_prefix_ids, std::string & out_salt) const {
        out_q4rs.clear();
        out_prefix_ids.clear();
        out_salt.clear();

        auto fail = [](mongrelkv_status st, const std::string & msg) {
            return std::string("mongrel_kv:") + mongrelkv_status_code(st) + ": " + msg;
        };
#if !Q4_ENABLE_MONGRELKV
        (void) r;
        return fail(mongrelkv_status::unsupported_architecture,
                    "MongrelKV support is disabled in this build (-DQ4_ENABLE_MONGRELKV=OFF)");
#else
        if (!opt.mongrelkv.enabled()) {
            return fail(mongrelkv_status::security_violation,
                        "MongrelKV is disabled; start engine with --enable-mongrel-kv-dir");
        }
        if (r.geni) {
            return fail(mongrelkv_status::invalid_request,
                        "MongrelKV injection cannot be combined with GENI image prompts");
        }
        if (!r.mk_path.empty() && !r.mk_b64.empty()) {
            return fail(mongrelkv_status::invalid_request,
                        "cannot specify both mongrel_kv_path and mongrel_kv_b64");
        }
        if (r.mk_path.empty() && r.mk_b64.empty()) {
            return fail(mongrelkv_status::invalid_request,
                        "MongrelKV metadata keys require mongrel_kv_path or mongrel_kv_b64");
        }
        const hparams * hp = be.model_hparams() ? be.model_hparams() : opt.model_hp;
        if (hp == nullptr || !be.state_io()) {
            return fail(mongrelkv_status::unsupported_architecture,
                        "active backend does not expose model geometry or state_io() for MongrelKV hydration");
        }

        mongrelkv_load_request lreq;
        lreq.tenant_id = r.mk_tenant;
        lreq.pos_offset = r.mk_pos_offset;
        lreq.check_crc32 = r.mk_has_crc32;
        lreq.expected_crc32 = r.mk_crc32;
        lreq.expected_sha256 = r.mk_sha256;
        if (!r.mk_b64.empty()) {
            lreq.is_inline = true;
            std::string b64_err;
            const size_t cap = std::min<size_t>(opt.mongrelkv.max_inline_bytes, 256u * 1024u * 1024u);
            if (!opt.mongrelkv.allow_inline_pages) {
                return fail(mongrelkv_status::security_violation,
                            "inline MongrelKV payloads are disabled by policy");
            }
            if (!mongrelkv_base64_decode(r.mk_b64, cap, lreq.inline_bytes, b64_err)) {
                return fail(mongrelkv_status::invalid_request, "mongrel_kv_b64: " + b64_err);
            }
        } else {
            lreq.is_inline = false;
            lreq.page_path = r.mk_path;
        }

        mongrelkv_loaded_page loaded;
        std::string merr;
        const mongrelkv_status lst = mongrelkv_load_and_verify(opt.mongrelkv, lreq, loaded, merr);
        if (lst != mongrelkv_status::ok) {
            return fail(lst, merr);
        }
        if (loaded.format == mongrelkv_page_format::chsp) {
            const mongrelkv_status cst = mongrelkv_validate_chsp_fail_closed(
                loaded.wire_bytes.data(), loaded.wire_bytes.size(), opt.mongrelkv, merr);
            return fail(cst, merr);
        }
        if (loaded.format == mongrelkv_page_format::mkkv) {
            const mongrelkv_status mst = mongrelkv_validate_mkkv_fail_closed(
                loaded.wire_bytes.data(), loaded.wire_bytes.size(), merr);
            return fail(mst, merr);
        }
        if (loaded.format != mongrelkv_page_format::mhsp) {
            return fail(mongrelkv_status::invalid_request, "unsupported MongrelKV page format");
        }

        uint32_t n_layers = 0;
        const backend_info & bi = be.info();
        const mongrelkv_status mst = mongrelkv_mhsp_to_q4rs(
            loaded.wire_bytes.data(), loaded.wire_bytes.size(),
            *hp, bi.kv_type, bi.mtp, n_ctx, lreq.pos_offset, opt.mongrelkv,
            out_q4rs, out_prefix_ids, n_layers, merr);
        if (mst != mongrelkv_status::ok) {
            return fail(mst, merr);
        }
        if (r.ids.size() <= out_prefix_ids.size() ||
            !std::equal(out_prefix_ids.begin(), out_prefix_ids.end(), r.ids.begin())) {
            return fail(mongrelkv_status::invalid_request,
                        "prompt token ids must extend the MHSP prefix tok_hist by at least one continuation token");
        }
        out_salt = loaded.isolation_salt;
        return "";
#endif
    }

    // The conversation to take a request: when pinned_slot >= 0 (#1863), pin strictly to that slot (reporting
    // out-of-range or busy in slot_err); otherwise pick a free one whose state its prompt goes on from furthest,
    // else the least recently used.
    mslot * slot_for(const std::vector<int32_t> & ids, int32_t pinned_slot, std::string & slot_err,
                     bool is_mongrel_kv = false, const std::string & req_cache_salt = {}) {
        slot_err.clear();
        if (pinned_slot >= 0) {
            if (pinned_slot >= (int32_t) slots.size()) {
                slot_err = strf("slot %d is out of range (0..%d)", pinned_slot, (int) slots.size() - 1);
                return nullptr;
            }
            mslot & s = *slots[(size_t) pinned_slot];
            if (s.rid >= 0) {
                slot_err = strf("slot %d is busy", pinned_slot);
                return nullptr;
            }
            return &s;
        }
        mslot * best     = nullptr;
        size_t  best_pre = 0;
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid >= 0) {
                continue;
            }
            if (is_mongrel_kv) {
                // MongrelKV requests always replace slot state: prefer an empty or already-isolated LRU slot
                // over evicting a warm standard-cached conversation slot.
                const bool s_warm_std = s.cv->isolation_salt().empty() && !s.cv->live().empty();
                const bool b_warm_std = best != nullptr && best->cv->isolation_salt().empty() && !best->cv->live().empty();
                if (best == nullptr || (!s_warm_std && b_warm_std) ||
                    (s_warm_std == b_warm_std && s.used < best->used)) {
                    best = &s;
                }
                continue;
            }
            size_t pre = 0;
            // Never prefix-match standard requests against a MongrelKV-isolated slot or a different cache_salt partition.
            if (s.cv->isolation_salt().empty() && s.cv->cache_salt() == req_cache_salt) {
                const std::vector<int32_t> & live = s.cv->live();
                while (pre < live.size() && pre < ids.size() && live[pre] == ids[pre]) {
                    ++pre;
                }
            }
            if (best == nullptr || pre > best_pre || (pre == best_pre && s.used < best->used)) {
                best     = &s;
                best_pre = pre;
            }
        }
        if (best == nullptr) {
            slot_err = strf("all %d conversation states are busy", n_par);
        }
        return best;
    }

    // The halt this conversation has been asked for: QUIT and the end of input concern every one (5.1)
    halt halted_rid(int64_t rid) {
        const int how = ch->ending.load();
        if (how) {
            return how == 1 ? halt::quit : halt::eof;
        }
        bool wrap = false;
        return ch->halt_of(rid, wrap);
    }

    std::string lp_text(const mslot & s, int32_t tok) const {
        std::string b = strf("LP %lld %d %s", (long long) s.rid, tok,
                             std::isfinite(s.lp.logprob) ? num(s.lp.logprob, 6).c_str() : "-9999");
        for (const auto & a : s.lp.top) {
            b += strf(" %d:%s", a.first, std::isfinite(a.second) ? num(a.second, 6).c_str() : "-9999");
        }
        return b + "\n";
    }

    // starts= (3.2), one conversation's: while the answer may still open with one of them, only their next tokens
    void starts_mask(mslot & s) {
        const size_t n = s.st_written.size();
        s.st_keep.clear();
        for (const std::vector<int32_t> & q : s.r.starts) {
            if (q.size() < n || !std::equal(s.st_written.begin(), s.st_written.end(), q.begin())) {
                continue;
            }
            if (q.size() == n) {
                s.st_on = false;
                return;
            }
            s.st_keep.emplace_back(q[n], s.logits[(size_t) q[n]]);
        }
        if (s.st_keep.empty()) {
            s.st_on = false;
            return;
        }
        std::fill(s.logits.begin(), s.logits.end(), -std::numeric_limits<float>::infinity());
        for (const auto & k : s.st_keep) {
            s.logits[(size_t) k.first] = k.second;
        }
    }

    // Finding 12: noexcept const char * overload avoids std::string allocation BEFORE entering the guard.
    void refuse_rid(int64_t rid, const char * why, int64_t n_ids) noexcept {
        char fallback_buf[256];
        int  fallback_len = std::snprintf(
            fallback_buf, sizeof(fallback_buf),
            "ERR %lld request refused\nDONE %lld 0 %lld 0.0 0.0 cancel 0 0 0 0 0\n",
            (long long) rid, (long long) rid, (long long) n_ids);
        if (fallback_len < 0) fallback_len = 0;
        if (fallback_len >= (int) sizeof(fallback_buf)) fallback_len = (int) sizeof(fallback_buf) - 1;
        bool retired = false;
        bool emitted = false;
        try {
            const std::string msg = one_line((why && *why) ? std::string(why) : std::string("request refused"));
            say(std::string(kind_of(opt)) + " serve: refused a request: " + msg);
            // the rid has no request before its DONE is written: a control line for it is a stray (5.2), and none is
            // kept for a rid that has ended (a client that reuses the rid: tools/maya_bench.py's rid=0)
            const std::string line = strf("ERR %lld %s\nDONE %lld 0 %lld 0.0 0.0 cancel 0 0 0 0 0\n",
                                          (long long) rid, msg.c_str(), (long long) rid, (long long) n_ids);
            ch->done_rid(rid);
            retired = true;
            emitted = true;
            emit(line);
        } catch (...) {
            if (!retired) {
                try {
                    ch->done_rid(rid);
                } catch (...) {
                }
            }
            if (!emitted && fallback_len > 0) {
                (void) emit_raw(fallback_buf, static_cast<size_t>(fallback_len));
            }
        }
    }

    void refuse_rid(int64_t rid, const std::string & why, int64_t n_ids) noexcept {
        refuse_rid(rid, why.c_str(), n_ids);
    }

    // A conversation's request is over: its log line, the DONE (and ERR, in the same flush), its id free again.
    // D2 & Findings 11/12: Dispose ephemeral keep=0 forks BEFORE emitting DONE so restoration errors surface
    // before reporting success; prepare a zero-allocation fallback BEFORE claiming the latch; guarantee request
    // retirement before emission and full slot reset even on formatting or counter faults.
    void slot_end(mslot & s) noexcept {
        if (s.rid < 0 || s.terminal_latch.emitted()) {
            return;
        }
        const int64_t rid      = s.rid;
        const int64_t n_gen    = s.n_gen;
        const int64_t n_prompt = s.n;
        const int64_t reused   = s.reused;
        const bool    was_keep = s.r.keep;
        char          fallback_buf[256];
        int           fallback_len = 0;
        auto          format_fallback = [&](bool is_err, const char * fin_word) noexcept {
            if (is_err) {
                fallback_len = std::snprintf(
                    fallback_buf, sizeof(fallback_buf),
                    "ERR %lld internal error\nDONE %lld %lld %lld 0.0 0.0 cancel 0 0 %lld 0 0\n",
                    (long long) rid, (long long) rid, (long long) n_gen, (long long) n_prompt, (long long) reused);
            } else {
                fallback_len = std::snprintf(
                    fallback_buf, sizeof(fallback_buf),
                    "DONE %lld %lld %lld 0.0 0.0 %s 0 0 %lld 0 0\n",
                    (long long) rid, (long long) n_gen, (long long) n_prompt,
                    (fin_word && *fin_word) ? fin_word : "cancel", (long long) reused);
            }
            if (fallback_len < 0) {
                fallback_len = 0;
            } else if (fallback_len >= (int) sizeof(fallback_buf)) {
                fallback_len = (int) sizeof(fallback_buf) - 1;
            }
        };
        format_fallback(s.has_err || !s.err.empty(), s.finish.c_str());

        if (!s.terminal_latch.try_claim()) {
            return;
        }
        bool rid_retired      = false;
        bool emitted_terminal = false;
        bool eph_disposed     = false;
        auto ensure_retired   = [&]() noexcept {
            if (!rid_retired) {
                rid_retired = true;
                try {
                    ch->done_rid(rid);
                } catch (...) {
                }
            }
        };
        auto reset_slot = maya::exec::make_scope_exit([&]() noexcept {
            if (!was_keep && !eph_disposed && s.cv) {
                try {
                    s.cv->end_ephemeral();
                } catch (...) {
                    if (!emitted_terminal) {
                        format_fallback(true, "cancel");
                    }
                }
            }
            ensure_retired();
            if (!emitted_terminal && fallback_len > 0) {
                emitted_terminal = true;
                (void) emit_raw(fallback_buf, static_cast<size_t>(fallback_len));
            }
            s.dec.reset();
            s.nc_json_drafter.reset();
            s.cancel_flag.reset();
            s.rid       = -1;
            s.ph        = mslot::ph::free;
            s.prepared  = false;
            s.pending   = -1;
            s.fresh     = false;
            s.err.clear();
            s.has_err = false;
            try {
                s.finish = "cancel";
            } catch (...) {
                s.finish.clear();
            }
            s.stopped_by = halt::none;
            s.used       = ++use_clock;
        });

        // Finding 11: Dispose keep=0 ephemeral fork and restore any suspended live owner BEFORE
        // formatting or emitting terminal DONE so a restore error is surfaced instead of success.
        if (!was_keep && s.cv) {
            eph_disposed = true;
            try {
                s.cv->end_ephemeral();
            } catch (const std::exception & e) {
                if (!s.has_err) {
                    s.has_err = true;
                    try { s.err = e.what(); } catch (...) { s.err.clear(); }
                }
                try { s.finish = "cancel"; } catch (...) {}
                format_fallback(true, "cancel");
            } catch (...) {
                s.has_err = true;
                try { s.finish = "cancel"; } catch (...) {}
                format_fallback(true, "cancel");
            }
        }

        try {
            if (s.ph == mslot::ph::decode) {
                s.decode_ms = ms_between(s.t_dec, clk::now());
            }
            if (!s.has_err && s.err.empty() && s.stopped_by == halt::pause_keep && s.r.keep) {
                try {
                    s.cv->keep();  // PAUSE keep: this conversation's state stays for its next turn (7.3)
                } catch (const std::exception & e) {
                    s.has_err = true;
                    try { s.err = e.what(); } catch (...) { s.err.clear(); }
                    s.finish = "cancel";
                    format_fallback(true, "cancel");
                } catch (...) {
                    s.has_err = true;
                    s.finish  = "cancel";
                    format_fallback(true, "cancel");
                }
            }
            const bool  is_err = s.has_err || !s.err.empty();
            std::string fin    = s.finish;
            if (is_err) {
                fin += " (error)";
            } else if (s.stopped_by != halt::none && s.finish == "cancel") {
                fin += strf(" (%s)", halt_name(s.stopped_by));
            }
            say(strf("%s serve: prompt %lld tokens (%lld reused) in %s ms, %s tok/s; decode %lld tokens in %s ms, "
                     "%s tok/s; %s", kind_of(opt), (long long) s.n, (long long) s.reused, num(s.prompt_ms, 1).c_str(),
                     num(s.prompt_ms > 0.0 ? (double) s.read * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                     (long long) s.n_gen, num(s.decode_ms, 1).c_str(),
                     num(s.decode_ms > 0.0 ? (double) s.n_gen * 1000.0 / s.decode_ms : 0.0, 1).c_str(), fin.c_str()));
            backend_counters c1 = s.c0_dec;
            try {
                c1 = be.counters();
            } catch (...) {
            }
            std::string tail;
            if (is_err) {
                const std::string emsg = s.err.empty() ? std::string("internal error") : one_line(s.err);
                say("maya-core: error: " + emsg);
                tail = strf("ERR %lld %s\n", (long long) rid, emsg.c_str());
            }
            const auto        hl  = done_hits_lookups(s.c0, s.c0_dec, c1);
            const draft_stats dst = s.dec ? s.dec->stats() : draft_stats();
            if (!is_err && s.r.draft.on(!opt.extra_drafters.empty())) {
                tail += dst.dp_line(std::to_string(rid) + " ") + "\n";
            }
            s.dec.reset();
            tail += strf("DONE %lld %lld %lld %s %s %s %llu %llu %lld %llu %llu\n", (long long) rid,
                         (long long) s.n_gen, (long long) s.n, num(s.prompt_ms, 1).c_str(),
                         num(s.decode_ms, 1).c_str(), s.finish.c_str(), (unsigned long long) dst.kept_all(),
                         (unsigned long long) dst.offered_all(), (long long) s.reused, (unsigned long long) hl.first,
                         (unsigned long long) hl.second);
            // the rid is free before its DONE is written (5.2): a control line the client sends after it read the DONE
            // cannot be stored for a request that has ended (a client that reuses the rid)
            ensure_retired();
            emitted_terminal = true;
            emit(tail);
        } catch (...) {
            // reset_slot retires rid and emits fallback_buf atomically.
        }
    }

    // A conversation failed: bind cleanup strictly to request ownership (Finding 11) and avoid
    // throwing allocations on the error path (Finding 12).
    void slot_error(mslot & s, const char * what) noexcept {
        if (s.rid < 0 || s.terminal_latch.emitted()) {
            return;
        }
        if (s.ph != mslot::ph::decode) {
            s.prompt_ms = ms_between(s.t0, clk::now());
        }
        s.pending = -1;
        s.fresh   = false;
        if (s.dec) {
            try {
                s.dec->abandon();
            } catch (...) {
            }
        }
        if (s.cv) {
            try {
                cleanup_request_convo(*s.cv, s.r.keep);
            } catch (...) {
            }
        }
        s.has_err = true;
        try {
            s.err = (what && *what) ? std::string(what) : std::string("the request failed");
        } catch (...) {
            s.err.clear();
        }
        try {
            s.finish = "cancel";
        } catch (...) {
        }
        slot_end(s);
    }

    void slot_error(mslot & s, const std::string & what) noexcept {
        slot_error(s, what.c_str());
    }

    // A step of one conversation, a failure ending it
    template <class F> void run_step(mslot & s, F fn) {
        wd_req.store(s.rid);
        try {
            fn();
        } catch (const std::exception & e) {
            slot_error(s, e.what());
        } catch (...) {
            slot_error(s, "the request failed");
        }
    }

    // One prompt step: the next chunk of ids, a PP line, and on the last one the row the first token is picked from
    void prompt_step(mslot & s) {
        const halt h = halted_rid(s.rid);
        if (h != halt::none) {
            s.stopped_by = h;
            s.finish     = "cancel";
            slot_end(s);
            return;
        }
        if (!s.prepared) {
            // exact Q4CV v2 steering binding: parks mismatched live state on keep=1, isolated on keep=0
            s.cv->set_steering_binding(make_steering_binding(opt.cvec_hash, opt.cvec_scale, opt.cvec_add, s.cvec_on,
                                                             opt.ablate_hash, opt.ablate_scale, s.ablate_on),
                                       s.r.keep);
            // #2215 + H41b: pass ordered image spans + digests into convo::prepare so KV trims cleanly to pic_mismatch.
            const std::vector<convo_image_span> cv_spans = to_convo_spans(s.plan.spans);
            if (s.use_mk) {
                s.cv->inject_mongrel_kv(s.mk_prefix_ids, s.mk_q4rs, s.mk_salt);
                s.reused = s.cv->prepare_mongrel_continuation(s.r.ids, s.r.marks, s.snap_at);
                s.mk_q4rs.clear();
            } else {
                if (s.r.keep && s.cv->live().empty()) s.picture_spans.clear();
                s.reused = s.cv->prepare(s.r.ids, s.r.marks, s.snap_at, opt.no_reuse || s.r.cold, cv_spans, s.r.keep, s.r.cache_salt);
            }
            // Cross-slot immutable PrefixBlockPool + Q4RF checkpoint attachment (Unified Cache Phase 3):
            // when this slot starts empty, attach any shared prefix sealed by an active or completed sibling slot
            // so prefill runs strictly on divergent suffix tokens [reused .. len).
            // Never attach shared prefixes for MongrelKV or salted requests (tenant/cache_salt isolation).
            if (opt.prefix_sharing && !opt.no_reuse && !s.r.cold && !s.use_mk && s.r.cache_salt.empty() &&
                !s.plan.has_pictures() && s.reused == 0 && be.prefix_sharing_enabled() && s.r.ids.size() > 1u) {
                const int64_t attached = be.seq_attach_shared_prefix(
                    s.cv->seq(), s.r.ids.data(), (int64_t) s.r.ids.size(), s.cvec_on, s.ablate_on);
                if (attached > 0 && attached < (int64_t) s.r.ids.size()) {
                    s.cv->adopt_shared_prefix(s.r.ids, attached, s.r.marks, s.snap_at);
                    s.reused = attached;
                }
            }
            const auto slot_cancel = ch->cancel_flag_for_rid(s.rid);
            encode_prompt_pictures(s.plan, s.reused, slot_cancel.get());
            s.prepared = true;
            s.cv->set_image_spans(cv_spans);
            if (s.r.keep) {
                s.picture_spans = s.plan.spans;
            }
        }
        const int64_t total = (int64_t) s.r.ids.size() - s.reused;
        const int64_t off   = s.reused + s.off;  // the id index the next input is
        // the piece this input belongs to (a picture's rows are appended with their own positions)
        const prompt_plan::piece * pc = nullptr;
        for (const prompt_plan::piece & p : s.plan.pieces) {
            if (off >= p.at && off < p.at + p.n) {
                pc = &p;
                break;
            }
        }
        if (pc == nullptr) {
            throw error(strf("serve: the prompt's plan does not cover input %lld", (long long) off));
        }
        const int64_t chunk = std::min<int64_t>(std::max<int64_t>(1, opt.prefill_chunk),
                                                std::min(total - s.off, pc->at + pc->n - off));
        const auto slot_cancel = ch->cancel_flag_for_rid(s.rid);
        append_options ao;
        ao.logits     = logits_mode::last;
        ao.logits_out = &s.logits;
        ao.chunk      = chunk;
        ao.cvec                = s.cvec_on;
        ao.ablate              = s.ablate_on;
        ao.allow_prefix_attach = !(opt.no_reuse || s.r.cold || s.use_mk || !s.r.cache_salt.empty());
        ao.allow_prefix_seal   = !(s.use_mk || !s.r.cache_salt.empty());
        ao.cancel              = slot_cancel.get();
        const int64_t skip = off - pc->at;
        seq_input     pin;
        pin.n = chunk;
        if (pc->tokens) {
            pin.tokens = pc->tokens + skip;
            pin.pos    = pc->pos ? pc->pos + skip : nullptr;
        } else {
            pin.embd = pc->embd + skip * (int64_t) be.info().n_embd;
            pin.pos  = pc->pos + 4 * skip;
        }
        if (s.r.keep) {
            snaps_between(s.snap_at, off, off + chunk, ao.snap_at);
        } else {
            ao.snap_at.clear();
        }
        s.logits.clear();
        const append_result ar = be.append(s.cv->seq(), pin, ao);
        s.cv->read(s.r.ids, off, ar.n_done, ar.snaps);
        s.cv->set_image_spans(to_convo_spans(s.plan.spans));
        if (ar.n_done != pin.n && halted_rid(s.rid) != halt::none) {
            s.stopped_by = halted_rid(s.rid);
            s.finish     = "cancel";
            slot_end(s);
            return;
        }
        s.off += ar.n_done;
        s.read      = s.off;
        s.prompt_ms = ms_between(s.t0, clk::now());
        emit(strf("PP %lld %lld %lld %s %s %lld\n", (long long) s.rid, (long long) (s.reused + s.off),
                  (long long) s.n, num(s.prompt_ms, 1).c_str(),
                  num(s.prompt_ms > 0.0 ? (double) s.off * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                  (long long) s.reused));
        if (s.off < total) {
            return;  // the rest at its next turn: another conversation's step in between
        }
        s.read   = s.off;
        s.t_dec  = clk::now();
        s.c0_dec = be.counters();
        if (s.logits.size() != n_vocab) {
            throw error(strf("the backend gave %zu logits for a vocabulary of %u", s.logits.size(), n_vocab));
        }
        if (!finite_row_of(s.logits)) {
            const int64_t n = s.n;
            std::string extra;
            try {
                cleanup_request_convo(*s.cv, s.r.keep);
            } catch (const std::exception & ce) {
                extra = std::string(" (cleanup also failed: ") + ce.what() + ")";
            } catch (...) {
                extra = " (cleanup also failed)";
            }
            throw error(strf("non-finite logits (NaN or infinity) after the prompt's %lld tokens: the "
                             "conversation's state was dropped", (long long) n) + extra);
        }
        s.smp->accept(s.r.ids.data(), s.r.ids.size());
        s.ph    = mslot::ph::decode;
        s.fresh = true;
    }

    // All callbacks survive the turn. A slot owns its sampler, lookup history and rollback state until DONE.
    void begin_drafts(mslot & s) {
        s.live       = s.cv->live();
        s.think_prev = s.live.empty() ? -1 : s.live.back();
        s.soft_close = false;
        decode_setup ds;
        ds.be           = &be;
        ds.seq          = s.cv->seq();
        ds.live         = &s.live;
        ds.smp          = s.smp.get();
        ds.end_mask     = s.end_mask.data();
        ds.prompt       = s.r.ids.data();
        ds.n_prompt     = s.r.ids.size();
        ds.max_new      = s.r.max_new;
        ds.think_budget = s.r.think_open >= 0 ? -1 : s.r.think_budget;
        ds.think_end    = s.r.think_end;
        ds.think_also   = s.r.think_also;
        ds.want_lp      = s.want_lp;
        ds.cvec         = s.cvec_on;
        ds.ablate       = s.ablate_on;
        ds.draft        = s.r.draft;
        ds.more         = opt.extra_drafters;
        s.nc_json_drafter = par_lookup_.make_nc_drafter(s.r.draft);
        if (s.nc_json_drafter) ds.more.push_back(s.nc_json_drafter.get());
        if (par_lookup_.is_ds4 && n_par > 1) {
            ds.lookup_allowed = [this]() {
                return par_lookup_.ds4_par_gate.allow(static_cast<uint32_t>(n_par), active_busy_slots());
            };
        }
        ds.first_pos    = s.plan.next_pos;
        ds.tag          = std::to_string(s.rid) + " ";
        ds.stat_every   = opt.stat_every;
        ds.emit         = [this](const std::string & line) { emit(line); };
        ds.halted       = [this, &s] {
            s.stopped_by = halted_rid(s.rid);
            return s.stopped_by != halt::none || out_broken ? 1 : 0;
        };
        ds.wrap = [this, &s] {
            return s.think_open &&
                   ((s.r.think_open >= 0 && s.r.think_budget >= 0 && s.think_written >= s.r.think_budget) ||
                    s.soft_close || ch->wrap_of(s.rid));
        };
        if (s.st_on) {
            ds.shape = [this, &s](const float * row) -> const float * {
                if (!s.st_on) {
                    return row;
                }
                if (row != s.logits.data()) {
                    s.logits.assign(row, row + n_vocab);
                }
                starts_mask(s);
                return s.logits.data();
            };
        }
        ds.wrote = [&s](int32_t tok) {
            ++s.n_gen;
            const gen_req & r = s.r;
            if (s.think_open) {
                ++s.think_written;
                if (tok == r.think_end || (r.think_also >= 0 && tok == r.think_also)) {
                    s.think_open = s.soft_close = false;
                    s.think_done = true;
                } else if (r.think_soft >= 0 && s.think_written >= r.think_soft &&
                           (in_table(r.think_stop, tok) ||
                            (in_table(r.think_weak, tok) && !in_table(r.think_dig, s.think_prev)))) {
                    s.soft_close = true;
                }
            } else if (r.think_open >= 0 && r.think_end >= 0 && !s.think_done && tok == r.think_open) {
                s.think_open    = true;
                s.think_written = 0;
                s.soft_close    = false;
            }
            s.think_prev = tok;
            if (s.st_on) {
                s.st_written.push_back(tok);
            }
        };
        ds.stat_extra = [this, &s] { return kv_stat() + tier_stat(s.c0_dec, s.n_gen); };
        ds.sync_every = s.r.keep ? opt.snapshot_written : 0;
        ds.held = [&s](const std::vector<int32_t> & now) {
            for (size_t i = s.cv->live().size(); i < now.size(); ++i) {
                s.cv->written(now[i]);
            }
        };
        s.dec.reset(new spec_decoder(ds));
        s.dec->begin(s.logits.data());
    }

    void draft_done(mslot & s) {
        if (!s.dec->done()) {
            return;
        }
        if (!s.dec->halt_code()) {
            s.finish = s.dec->finish_word();
        }
        s.dec->settle();
        slot_end(s);
    }

    void draft_step(mslot & s, std::vector<append_entry> & batch, std::vector<mslot *> & owners, bool group) {
        s.stopped_by = halted_rid(s.rid);
        if (s.stopped_by == halt::none && !out_broken) {
            if (!s.dec) {
                s.fresh = false;
                begin_drafts(s);
            } else if (group) {
                // Finding 08: Propagate per-request cancellation atomic into grouped verify!
                append_entry entry = s.dec->prepare_batch();
                s.cancel_flag      = ch->cancel_flag_for_rid(s.rid);
                entry.opt.cancel   = s.cancel_flag.get();
                batch.push_back(std::move(entry));
                owners.push_back(&s);
                return;
            } else {
                s.dec->round();
            }
            return draft_done(s);
        }
        if (s.dec) {
            s.dec->settle();
        }
        slot_end(s);
    }

    // One decode step: a token picked from the row, its T (and LP, STAT), then the end checks; else it is held for the
    // batched step (every conversation's token appended in one call)
    void decode_step(mslot & s) {
        s.fresh = false;
        if (s.logits.size() != n_vocab) {
            throw error(strf("the backend gave %zu logits for a vocabulary of %u", s.logits.size(), n_vocab));
        }
        if (!finite_row_of(s.logits)) {
            const int64_t at = (int64_t) s.cv->live().size();
            std::string extra;
            try {
                cleanup_request_convo(*s.cv, s.r.keep);
            } catch (const std::exception & ce) {
                extra = std::string(" (cleanup also failed: ") + ce.what() + ")";
            } catch (...) {
                extra = " (cleanup also failed)";
            }
            throw error(strf("non-finite logits (NaN or infinity) at position %lld: the conversation's state was "
                             "dropped", (long long) at) + extra);
        }
        const bool wrap = ch->wrap_of(s.rid);
        int32_t    tok  = -1;
        bool       forced = false;
        if (s.think_open && ((s.r.think_budget >= 0 && s.think_written >= s.r.think_budget) ||
                             s.soft_close || wrap)) {
            tok    = s.r.think_end;  // the budget is spent, soft-closed, or WRAP: close the reasoning now (6.2)
            forced = true;
        } else {
            if (s.st_on) {
                starts_mask(s);
            }
            tok = s.smp->sample(s.logits.data(), s.want_lp ? &s.lp : nullptr);
            if (tok < 0) {
                throw error("every token is banned (logit_bias): nothing can be written");
            }
        }
        if (forced && s.want_lp) {
            s.smp->logprobs(s.logits.data(), tok, s.lp);
        }
        s.smp->accept(tok);
        if (s.st_on) {
            s.st_written.push_back(tok);
        }
        ++s.n_gen;
        if (s.think_open) {
            ++s.think_written;
            if (tok == s.r.think_end || (s.r.think_also >= 0 && tok == s.r.think_also)) {
                s.think_open = s.soft_close = false;  // (6.2: think_end_also ends the reasoning, and its budget, too)
                s.think_done = true;
            } else if (s.r.think_soft >= 0 && s.think_written >= s.r.think_soft &&
                       (in_table(s.r.think_stop, tok) ||
                        (in_table(s.r.think_weak, tok) && !in_table(s.r.think_dig, s.think_prev)))) {
                s.soft_close = true;
            }
        } else if (s.r.think_open >= 0 && s.r.think_end >= 0 && !s.think_done && tok == s.r.think_open) {
            s.think_open    = true;
            s.think_written = 0;
            s.soft_close    = false;
        }
        s.think_prev = tok;
        std::string b = strf("T %lld %d\n", (long long) s.rid, tok);
        if (s.want_lp) {
            b += lp_text(s, tok);
        }
        if (opt.stat_every > 0 && s.n_gen % opt.stat_every == 0) {
            const double ms = ms_between(s.t_dec, clk::now());
            b += strf("STAT tok_s=%s ms_tok=%s", num(ms > 0.0 ? (double) s.n_gen * 1000.0 / ms : 0.0, 2).c_str(),
                      num(ms / (double) s.n_gen, 3).c_str()) + kv_stat() + tier_stat(s.c0_dec, s.n_gen) + "\n";
        }
        emit(b);
        if (s.end_mask[(size_t) tok]) {
            s.finish = "stop";
            slot_end(s);
            return;
        }
        if (s.n_gen >= s.r.max_new) {
            s.finish = "length";
            slot_end(s);
            return;
        }
        const halt h = halted_rid(s.rid);
        if (h != halt::none || out_broken) {
            s.stopped_by = h;
            s.finish     = "cancel";
            slot_end(s);
            return;
        }
        s.pending = tok;
    }

    // A turn: a prompt chunk each, the held tokens in one batched step, then a token each
    void multi_round() {
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid >= 0 && s.ph == mslot::ph::prompt) {
                run_step(s, [&] { prompt_step(s); });
            }
        }
        std::vector<step_input> items;
        std::vector<mslot *>    owners;
        try {
            items.reserve(slots.size());
            owners.reserve(slots.size());
        } catch (const std::exception & e) {
            for (auto & sp : slots) {
                if (sp->rid >= 0 && sp->ph == mslot::ph::decode && sp->pending >= 0) {
                    slot_error(*sp, e.what());
                }
            }
        } catch (...) {
            for (auto & sp : slots) {
                if (sp->rid >= 0 && sp->ph == mslot::ph::decode && sp->pending >= 0) {
                    slot_error(*sp, "failed to prepare batched step");
                }
            }
        }
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid >= 0 && s.ph == mslot::ph::decode && s.pending >= 0) {
                try {
                    step_input si;
                    si.seq        = s.cv->seq();
                    si.token      = s.pending;
                    si.logits_out = &s.logits;
                    si.cvec       = s.cvec_on;  // each conversation with its own setting (a batch may mix them)
                    si.ablate     = s.ablate_on;
                    items.push_back(si);
                    owners.push_back(&s);
                } catch (const std::exception & e) {
                    slot_error(s, e.what());
                } catch (...) {
                    slot_error(s, "failed to prepare sequence for batched step");
                }
            }
        }
        if (!items.empty()) {
            wd_req.store(owners[0]->rid);
            // Finding 30 & 51: Track step_batch failure explicitly and handle guaranteed
            // pre-mutation BatchGroupUnsupportedException declines via per-slot serial
            // be.append(...) fallback with independent per-slot settlement.
            bool        step_failed          = false;
            bool        step_fallback_serial = false;
            std::string why;
            try {
                be.step_batch(items);
            } catch (const maya::exec::BatchGroupUnsupportedException &) {
                step_fallback_serial = true;
            } catch (const std::exception & e) {
                step_failed = true;
                try {
                    why = e.what();
                } catch (...) {
                }
            } catch (...) {
                step_failed = true;
            }
            if (step_fallback_serial) {
                for (size_t i = 0; i < items.size(); ++i) {
                    mslot &            s  = *owners[i];
                    const step_input & si = items[i];
                    wd_req.store(s.rid);
                    try {
                        append_options ao{};
                        ao.cvec       = si.cvec;
                        ao.ablate     = si.ablate;
                        ao.logits     = logits_mode::last;
                        ao.logits_out = si.logits_out;
                        const seq_input one{1, &si.token, nullptr, nullptr};
                        if (be.append(si.seq, one, ao).n_done != 1) {
                            throw error("the serial step fallback did not advance");
                        }
                        s.cv->written(s.pending);  // the token is in the sequence now
                        s.pending = -1;
                        s.fresh   = true;
                    } catch (const std::exception & e) {
                        const char * msg = (e.what() && *e.what()) ? e.what() : "the serial step fallback failed";
                        slot_error(s, msg);
                    } catch (...) {
                        slot_error(s, "the serial step fallback failed");
                    }
                }
            } else if (step_failed) {
                const char * msg = why.empty() ? "the batched step failed" : why.c_str();
                for (mslot * s : owners) {
                    slot_error(*s, msg);  // the sequences it worked on are unknown: cleared
                }
            } else {
                for (size_t i = 0; i < items.size(); ++i) {
                    mslot & s = *owners[i];
                    try {
                        s.cv->written(s.pending);  // the token is in the sequence now
                    } catch (const std::exception & e) {
                        slot_error(s, e.what());
                        continue;
                    } catch (...) {
                        slot_error(s, "failed to record written token");
                        continue;
                    }
                    s.pending = -1;
                    s.fresh   = true;
                }
            }
        }
        // Only per-sequence windows survive another slot's verify. Keep the solo fast paths for one decoder.
        // Finding 12: Guard throwing capability queries and vector reservations so active slots fail cleanly.
        bool group = false;
        std::vector<append_entry> drafts;
        owners.clear();
        try {
            const auto n_dec = std::count_if(slots.begin(), slots.end(),
                                             [](const auto & sp) { return sp->rid >= 0 && !!sp->dec; });
            group = be.grouped_verify() && n_dec > 1;
            if (group) {
                drafts.reserve(slots.size());
                owners.reserve(slots.size());
            }
        } catch (const std::exception & e) {
            for (auto & sp : slots) {
                if (sp->rid >= 0 && sp->ph == mslot::ph::decode) {
                    slot_error(*sp, e.what());
                }
            }
            group = false;
        } catch (...) {
            for (auto & sp : slots) {
                if (sp->rid >= 0 && sp->ph == mslot::ph::decode) {
                    slot_error(*sp, "grouped verify capability query failed");
                }
            }
            group = false;
        }
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid < 0 || s.ph != mslot::ph::decode) {
                continue;
            }
            if (s.r.draft.on(!opt.extra_drafters.empty())) {
                run_step(s, [&] { draft_step(s, drafts, owners, group); });
            } else if (s.fresh) {
                run_step(s, [&] { decode_step(s); });
            }
        }
        if (!drafts.empty()) {
            wd_req.store(owners.front()->rid);
            // Finding 08: Record each sequence's physical length BEFORE grouped append_batch so
            // cancellation recovery never retries without verified rollback proof!
            std::vector<int64_t> pre_lens(drafts.size(), -1);
            bool pre_lens_ok = true;
            try {
                for (size_t i = 0; i < drafts.size(); ++i) {
                    pre_lens[i] = be.seq_len(drafts[i].seq);
                }
            } catch (const std::exception & e) {
                const char * msg = (e.what() && *e.what()) ? e.what() : "failed to inspect sequence length before grouped verify";
                for (auto * s : owners) slot_error(*s, msg);
                owners.clear();
                pre_lens_ok = false;
            } catch (...) {
                for (auto * s : owners) slot_error(*s, "failed to inspect sequence length before grouped verify");
                owners.clear();
                pre_lens_ok = false;
            }
            const uint32_t V = be.info().n_vocab;
            // Finding 08: ONE unified completion check (stop/halt flag, exact physical sequence length,
            // and exact logits_out/argmax_out shapes) applied on BOTH normal returns and exceptional exits!
            auto check_slot_completed = [&](size_t i, int64_t *cur_len_out, bool *len_ok_out) -> bool {
                bool    l_ok = false;
                int64_t clen = -1;
                try {
                    clen = be.seq_len(drafts[i].seq);
                    l_ok = true;
                } catch (...) {
                    l_ok = false;
                }
                if (cur_len_out) *cur_len_out = clen;
                if (len_ok_out) *len_ok_out = l_ok;
                if (!l_ok || pre_lens[i] < 0 || drafts[i].in.n < 1 ||
                    clen != (pre_lens[i] + drafts[i].in.n)) {
                    return false;
                }
                size_t want_logits = 0u;
                if (drafts[i].opt.logits == logits_mode::all) {
                    const size_t n_u = static_cast<size_t>(drafts[i].in.n);
                    const size_t v_u = static_cast<size_t>(V);
                    if (v_u != 0u && n_u > (std::numeric_limits<size_t>::max() / v_u)) return false;
                    want_logits = n_u * v_u;
                } else if (drafts[i].opt.logits == logits_mode::last) {
                    want_logits = static_cast<size_t>(V);
                }
                const bool has_logits_ok =
                    (drafts[i].opt.logits_out == nullptr)
                        ? (want_logits == 0u)
                        : (drafts[i].opt.logits_out->size() == want_logits);
                const bool has_argmax_ok =
                    (drafts[i].opt.argmax_out == nullptr) ||
                    (drafts[i].opt.argmax_out->size() == static_cast<size_t>(drafts[i].in.n));
                return has_logits_ok && has_argmax_ok;
            };
            auto slot_halted_now = [&](mslot & s, halt *h_out = nullptr) -> bool {
                const halt h = halted_rid(s.rid);
                if (h_out) *h_out = h;
                return (h != halt::none) ||
                       (s.cancel_flag && s.cancel_flag->load(std::memory_order_relaxed)) ||
                       out_broken;
            };
            auto settle_cancelled_slot = [&](mslot & s, halt h, bool drop_dirty) noexcept {
                s.stopped_by = (h != halt::none) ? h : halt::stop;
                try {
                    s.finish = "cancel";
                } catch (...) {
                    s.finish.clear();
                }
                if (s.dec) {
                    try { s.dec->abandon(); } catch (...) {}
                }
                if (drop_dirty && s.cv) {
                    try { s.cv->drop(); } catch (...) {}
                }
                slot_end(s);
            };
            if (pre_lens_ok) {
                // Clear output buffers BEFORE append_batch so stale shapes from a prior turn
                // can never pass completion verification.
                for (size_t i = 0; i < drafts.size(); ++i) {
                    if (drafts[i].opt.logits_out) drafts[i].opt.logits_out->clear();
                    if (drafts[i].opt.argmax_out) drafts[i].opt.argmax_out->clear();
                }
            }
            const auto start = clk::now();
            // Finding 09 & 40: Inspect BatchCancelledException::reports() directly by const pointer
            // inside the catch block (zero vector copy/alloc) and reject contradictory duplicate
            // entries or mismatched positions.
            auto handle_batch_cancelled = [&](bool has_cancel_report, bool final_selection_restored,
                                              const std::vector<maya::exec::BatchCancelSlotReport> *cancel_reports_ptr) {
                auto find_report = [&](int32_t seq, uint32_t *pos_before_out) -> maya::exec::BatchCancelSlotOutcome {
                    if (cancel_reports_ptr == nullptr || seq < 0) {
                        if (pos_before_out) *pos_before_out = 0u;
                        return maya::exec::BatchCancelSlotOutcome::Unresolved;
                    }
                    bool                               found = false;
                    maya::exec::BatchCancelSlotOutcome out   = maya::exec::BatchCancelSlotOutcome::Unresolved;
                    uint32_t                           pos   = 0u;
                    for (const auto & r : *cancel_reports_ptr) {
                        if (r.slot == static_cast<uint32_t>(seq)) {
                            if (!found) {
                                found = true;
                                out   = r.outcome;
                                pos   = r.pos_before;
                            } else if (r.outcome != out || r.pos_before != pos) {
                                if (pos_before_out) *pos_before_out = 0u;
                                return maya::exec::BatchCancelSlotOutcome::Unresolved;
                            }
                        }
                    }
                    if (!found) {
                        if (pos_before_out) *pos_before_out = 0u;
                        return maya::exec::BatchCancelSlotOutcome::Unresolved;
                    }
                    if (pos_before_out) *pos_before_out = pos;
                    return out;
                };
                // Finding 08 & 09: Retry or cleanly settle ONLY when final_selection_restored is true
                // AND rollback proof matches (Untouched with pos_before 0 or pre_lens[i], or RolledBack
                // with rep.pos_before == pre_lens[i], AND physical cur_len == pre_lens[i]). When
                // final_selection_restored is false, halted slots drop dirty state and survivors are NEVER retried!
                for (size_t i = 0; i < owners.size(); ++i) {
                    mslot * s = owners[i];
                    halt h = halt::none;
                    const bool is_cancelled = slot_halted_now(*s, &h);
                    int64_t cur_len = -1;
                    bool    len_ok  = false;
                    const bool completed_ok = check_slot_completed(i, &cur_len, &len_ok);
                    uint32_t rep_pos_before = 0u;
                    const auto outcome = has_cancel_report
                                             ? find_report(drafts[i].seq, &rep_pos_before)
                                             : maya::exec::BatchCancelSlotOutcome::Unresolved;
                    const bool pos_before_matches =
                        (outcome == maya::exec::BatchCancelSlotOutcome::Untouched &&
                         (rep_pos_before == 0u ||
                          (pre_lens[i] >= 0 && static_cast<int64_t>(rep_pos_before) == pre_lens[i]))) ||
                        (outcome == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                         pre_lens[i] >= 0 &&
                         static_cast<int64_t>(rep_pos_before) == pre_lens[i]);
                    const bool confirmed_at_pre =
                        has_cancel_report && final_selection_restored && pos_before_matches &&
                        len_ok && pre_lens[i] >= 0 && cur_len == pre_lens[i];
                    if (is_cancelled) {
                        settle_cancelled_slot(*s, h, /*drop_dirty=*/!confirmed_at_pre);
                    } else if (confirmed_at_pre) {
                        run_step(*s, [&] {
                            halt h_pre = halt::none;
                            if (slot_halted_now(*s, &h_pre)) {
                                settle_cancelled_slot(*s, h_pre, /*drop_dirty=*/false);
                                return;
                            }
                            try {
                                if (drafts[i].opt.logits_out) {
                                    drafts[i].opt.logits_out->clear();
                                }
                                if (drafts[i].opt.argmax_out) {
                                    drafts[i].opt.argmax_out->clear();
                                }
                                const auto          t_sub = clk::now();
                                const append_result ar    = be.append(drafts[i].seq, drafts[i].in, drafts[i].opt);
                                halt                h2    = halt::none;
                                const bool          post_cancel = slot_halted_now(*s, &h2);
                                int64_t             post_len    = -1;
                                bool                post_len_ok = false;
                                const bool          post_ok =
                                    (ar.n_done == drafts[i].in.n) &&
                                    check_slot_completed(i, &post_len, &post_len_ok);
                                if (post_cancel) {
                                    const bool dirty = !(post_len_ok && post_len == pre_lens[i]);
                                    settle_cancelled_slot(*s, h2, dirty);
                                    return;
                                }
                                if (!post_ok) {
                                    throw error("grouped verify retry returned short input count or invalid output shape");
                                }
                                s->dec->finish_batch(ms_between(t_sub, clk::now()));
                                draft_done(*s);
                            } catch (const request_cancelled &) {
                                halt h2 = halt::none;
                                (void)slot_halted_now(*s, &h2);
                                bool dirty = true;
                                try {
                                    dirty = (be.seq_len(drafts[i].seq) != pre_lens[i]);
                                } catch (...) {
                                    dirty = true;
                                }
                                settle_cancelled_slot(*s, h2, dirty);
                            }
                        });
                    } else if (!has_cancel_report && completed_ok) {
                        run_step(*s, [&] {
                            halt h2 = halt::none;
                            if (slot_halted_now(*s, &h2)) {
                                settle_cancelled_slot(*s, h2, /*drop_dirty=*/true);
                                return;
                            }
                            s->dec->finish_batch(ms_between(start, clk::now()));
                            draft_done(*s);
                        });
                    } else {
                        slot_error(*s, "grouped verify cancelled without confirmed rollback");
                    }
                }
                owners.clear();
            };
            if (pre_lens_ok) {
                try {
                    be.append_batch(drafts);
                } catch (const maya::exec::BatchCancelledException & bce) {
                    handle_batch_cancelled(true, bce.final_selection_restored(), &bce.reports());
                } catch (const request_cancelled &) {
                    handle_batch_cancelled(false, false, nullptr);
                } catch (const std::exception & e) {
                    const char * msg = (e.what() && *e.what()) ? e.what() : "the grouped verify failed";
                    for (auto * s : owners) slot_error(*s, msg);
                    owners.clear();
                } catch (...) {
                    for (auto * s : owners) slot_error(*s, "the grouped verify failed");
                    owners.clear();
                }
            }
            const double ms = ms_between(start, clk::now());
            // Finding 08: Run the SAME unified completion check on normal append_batch return
            // (catching short initial serial fallback, missing stop-flag checks, or short shapes!).
            for (size_t i = 0; i < owners.size(); ++i) {
                mslot * s = owners[i];
                halt h = halt::none;
                const bool post_cancel = slot_halted_now(*s, &h);
                int64_t cur_len = -1;
                bool    len_ok  = false;
                const bool completed_ok = check_slot_completed(i, &cur_len, &len_ok);
                if (post_cancel) {
                    const bool dirty = !(len_ok && pre_lens[i] >= 0 && cur_len == pre_lens[i]);
                    settle_cancelled_slot(*s, h, dirty);
                } else if (!completed_ok) {
                    slot_error(*s, "grouped verify returned short input count or invalid output shape");
                } else {
                    run_step(*s, [&] {
                        s->dec->finish_batch(ms);
                        draft_done(*s);
                    });
                }
            }
        }
        // the watchdog (1.6): a request it watched is over, and no other one is running, so there is nothing to watch
        // (the single path's `watch` disarms at its request's end: an idle engine must not look like a hang)
        bool any = false;
        for (auto & sp : slots) {
            any = any || sp->rid >= 0;
        }
        if (!any) {
            wd_req.store(-1);
        }
    }

    void multi_gen(const std::string & line, int64_t rid, bool duplicate_rid = false) {
        // Finding 12: Install non-allocating admission retirement & terminal fallback guard BEFORE
        // parsing or prompt planning so any unexpected exception retires `rid` and emits ERR + DONE.
        // Duplicate live rid items NEVER own or retire the live request's rid.
        const bool own_rid = (!duplicate_rid && rid >= 0 && slot_of(rid) == nullptr);
        char admit_fallback_buf[256];
        int  admit_fallback_len = 0;
        if (own_rid) {
            admit_fallback_len = std::snprintf(
                admit_fallback_buf, sizeof(admit_fallback_buf),
                "ERR %lld request failed\nDONE %lld 0 0 0.0 0.0 cancel 0 0 0 0 0\n",
                (long long) rid, (long long) rid);
            if (admit_fallback_len < 0) admit_fallback_len = 0;
            if (admit_fallback_len >= (int) sizeof(admit_fallback_buf)) {
                admit_fallback_len = (int) sizeof(admit_fallback_buf) - 1;
            }
        }
        bool rid_settled = !own_rid;
        auto admit_guard = maya::exec::make_scope_exit([&]() noexcept {
            if (!rid_settled) {
                rid_settled = true;
                try {
                    ch->done_rid(rid);
                } catch (...) {
                }
                if (admit_fallback_len > 0) {
                    (void) emit_raw(admit_fallback_buf, static_cast<size_t>(admit_fallback_len));
                }
            }
        });

        gen_req            tmp;
        std::vector<field> fs;
        std::string        why = parse_gen(line, n_vocab, opt.logprobs_max, opt.draft, fs, tmp);
        tmp.draft.mtp    = tmp.draft.mtp && opt.draft.mtp && (be.info().mtp || be.has_native_spec());
        par_lookup_.adjust_draft_params(tmp.draft, opt.draft.lookup);
        if (rid < 0) {
            // (no valid numeric rid: no request to end; the engine says so as an engine-wide line, 3.4, and logs it)
            std::string bad_rid;
            for (size_t i = 1; i < fs.size(); ++i) {
                if (fs[i].e - fs[i].b >= 4 && std::string(fs[i].b, fs[i].b + 4) == "rid=") {
                    bad_rid = fs[i].str().substr(0, 40);
                    break;
                }
            }
            std::string msg = "this engine runs several conversations: GEN needs rid=<id>";
            if (!bad_rid.empty()) {
                msg += " (a whole number, 0 up; got '" + one_line(bad_rid) + "')";
            }
            say(std::string(kind_of(opt)) + " serve: refused a request: " + msg);
            emit("ERR " + msg + "\n");
            return;
        }
        if (duplicate_rid || slot_of(rid) != nullptr) {
            const std::string msg = strf("request %lld is already running", (long long) rid);
            say(std::string(kind_of(opt)) + " serve: refused a request: " + msg);
            emit(strf("ERR %lld %s\n", (long long) rid, msg.c_str()));
            return;
        }
        if (!why.empty()) {
            refuse_rid(rid, why.c_str(), tmp.n_ids);
            rid_settled = true;
            return;
        }
        std::string slot_err;
        mslot * sp = slot_for(tmp.ids, tmp.slot, slot_err, tmp.has_mongrel_kv(), tmp.cache_salt);
        if (sp == nullptr) {
            // Finding 12: Keep admit_guard armed across strf allocation; refuse_rid(const char*) is noexcept.
            if (slot_err.empty()) {
                slot_err = strf("all %d conversation states are busy", n_par);
            }
            refuse_rid(rid, slot_err.c_str(), tmp.n_ids);
            rid_settled = true;
            return;
        }
        mslot & s = *sp;
        // len(ids) + max_new + 8 > context, without the sum
        const int64_t room = n_ctx - 8 - (int64_t) tmp.ids.size();
        if (why.empty() && tmp.max_new > room) {
            why = strf("the prompt's %lld tokens and max_new %lld do not fit the context of %lld positions with 8 kept "
                       "free: there is room for %lld new tokens", (long long) tmp.ids.size(), (long long) tmp.max_new,
                       (long long) n_ctx, (long long) std::max<int64_t>(0, room));
        }
        if (why.empty()) {
            try {
                s.smp->reset(tmp.sp, tmp.has_seed ? tmp.seed : sampler::entropy_seed());
            } catch (const std::exception & e) {
                why = e.what();
                if (why.empty()) why = "failed to configure sampler";
            }
        }
        if (!why.empty()) {
            refuse_rid(rid, why.c_str(), tmp.n_ids);
            rid_settled = true;
            return;
        }
        // Finding 12: Validate prompt layout on local `tmp_plan` BEFORE binding `s.rid`.
        prompt_plan tmp_plan;
        try {
            why = plan_prompt_layout(tmp, tmp_plan);
        } catch (const std::exception & e) {
            why = e.what();
            if (why.empty()) why = "failed to plan prompt layout";
        }
        if (!why.empty()) {
            refuse_rid(rid, why.c_str(), tmp.n_ids);
            rid_settled = true;
            return;
        }
        if (tmp_plan.has_pictures() && !tmp_plan.pieces.empty() && tmp_plan.pieces.back().tokens == nullptr) {
            // Finding 12: Call noexcept const char * overload BEFORE dismissing admit_guard (zero allocation before handoff).
            refuse_rid(rid,
                       "GENI: a prompt that ends at its picture needs --parallel 1 (a batched step places its "
                       "tokens one past the sequence's last position)",
                       tmp.n_ids);
            rid_settled = true;
            return;
        }
        const bool tmp_use_mk = tmp.has_mongrel_kv();
        std::vector<uint8_t> tmp_mk_q4rs;
        std::vector<int32_t> tmp_mk_prefix_ids;
        std::string          tmp_mk_salt;
        if (tmp_use_mk) {
            why = prepare_mongrel_kv_req(tmp, tmp_mk_q4rs, tmp_mk_prefix_ids, tmp_mk_salt);
            if (!why.empty()) {
                refuse_rid(rid, why.c_str(), tmp.n_ids);
                rid_settled = true;
                return;
            }
        }
        s.rid = rid;
        s.terminal_latch.reset();
        s.has_err = false;
        s.err.clear();
        s.finish = "cancel";
        s.r      = std::move(tmp);
        s.plan   = std::move(tmp_plan);
        s.use_mk        = tmp_use_mk;
        s.mk_q4rs       = std::move(tmp_mk_q4rs);
        s.mk_prefix_ids = std::move(tmp_mk_prefix_ids);
        s.mk_salt       = std::move(tmp_mk_salt);
        // From this point on, `slot_error` / `slot_end` owns `rid`'s terminal event and retirement.
        rid_settled = true;
        // the watchdog (1.6) watches this request from now, as the single path's `watch` does
        wd_last.store(now_ns());
        wd_req.store(rid);
        try {
            s.end_mask = end_mask;
            for (int32_t id : s.r.stop_ids) {
                if (s.end_mask[(size_t) id] == 0) {
                    s.end_mask[(size_t) id] = 2;
                }
            }
            s.n         = (int64_t) s.r.ids.size();
            s.n_gen     = 0;
            s.read      = 0;
            s.off       = 0;
            s.reused    = 0;
            s.prepared  = false;
            s.prompt_ms = 0.0;
            s.decode_ms = 0.0;
            s.t0        = clk::now();
            s.t_dec     = s.t0;
            s.c0        = backend_counters{};
            s.c0_dec    = s.c0;
            s.finish    = "cancel";
            s.err.clear();
            s.has_err   = false;
            s.stopped_by = halt::none;
            s.want_lp       = s.r.logprobs >= 0;
            s.think_open    = s.r.think_end >= 0 && s.r.think_open < 0;
            s.think_done    = false;
            s.think_written = 0;
            s.soft_close    = false;
            s.think_prev    = s.r.ids.empty() ? -1 : s.r.ids.back();
            s.st_written.clear();
            s.st_on = !s.r.starts.empty();
            // steering (PARITY.md rows control-vectors, ablation), the single path's rule: a loaded vector or direction
            // is on by the request's key, the direction's absent key by --ablate-default
            s.cvec_on   = opt.cvec_loaded && s.r.cvec;
            s.ablate_on = opt.ablate_loaded && (s.r.has_ablate ? s.r.ablate : opt.ablate_default);
            s.snap_at.clear();
            s.pending = -1;
            s.fresh   = false;
            s.ph      = mslot::ph::prompt;
            s.used    = ++use_clock;
            s.c0      = be.counters();
            s.c0_dec  = s.c0;
        } catch (const std::exception & e) {
            slot_error(s, e.what());
        } catch (...) {
            slot_error(s, "the request failed");
        }
    }

    // The worker with several conversations: the lines that wait, then a turn
    int work_multi() {
        auto cleanup_on_exit = maya::exec::make_scope_exit([&]() noexcept {
            for (auto & sp : slots) {
                if (!sp) continue;
                if (sp->rid >= 0) {
                    slot_error(*sp, out_broken ? "output stream closed" : "session interrupted");
                }
                if (sp->cv) {
                    try {
                        sp->cv->end_ephemeral();
                    } catch (...) {
                    }
                }
            }
        });
        auto handle_item = [&](const channel::item & it) {
            if (it.index > 0) {
                try {
                    if (be.vision_lend_cap() > 0) be.vision_reclaim(0);
                } catch (const std::exception & e) {
                    if (!it.duplicate_rid && it.rid >= 0 && slot_of(it.rid) == nullptr) {
                        refuse_rid(it.rid, e.what(), 0);
                    } else {
                        try {
                            emit(std::string("ERR ") + one_line(e.what()) + "\n");
                        } catch (...) {
                            (void) emit_raw("ERR vision reclaim failed\n", 26u);
                        }
                    }
                    return;
                } catch (...) {
                    if (!it.duplicate_rid && it.rid >= 0 && slot_of(it.rid) == nullptr) {
                        refuse_rid(it.rid, "vision reclaim failed", 0);
                    } else {
                        (void) emit_raw("ERR vision reclaim failed\n", 26u);
                    }
                    return;
                }
                multi_gen(it.line, it.rid, it.duplicate_rid);
            } else {
                try {
                    command(it.line);
                } catch (const std::exception & e) {
                    emit(std::string("ERR ") + one_line(e.what()) + "\n");
                } catch (...) {
                    emit("ERR command failed\n");
                }
            }
        };
        for (;;) {
            if (out_broken) {
                return 1;  // the server is gone: no request of ours can be answered (1.6)
            }
            channel::item it;
            while (!out_broken && ch->try_pop(it)) {
                handle_item(it);
            }
            bool busy = false;
            for (auto & sp : slots) {
                if (sp->rid >= 0) {
                    busy = true;
                    break;
                }
            }
            if (!busy) {
                if (ch->is_ended()) {
                    return out_broken ? 1 : 0;
                }
                channel::item w;
                if (!ch->pop(w)) {
                    return out_broken ? 1 : 0;
                }
                handle_item(w);
                continue;
            }
            multi_round();
        }
    }

    int work() {
        if (n_par > 1) {
            return work_multi();
        }
        channel::item it;
        while (!out_broken && ch->pop(it)) {
            if (it.index > 0) {
                try {
                    if (be.vision_lend_cap() > 0) be.vision_reclaim(0);
                } catch (const std::exception & e) {
                    refuse(e.what(), 0, it.index);
                    continue;
                } catch (...) {
                    refuse("vision reclaim failed", 0, it.index);
                    continue;
                }
                gen(it.line, it.index);
            } else {
                try {
                    command(it.line);
                } catch (const std::exception & e) {
                    emit(std::string("ERR ") + one_line(e.what()) + "\n");
                } catch (...) {
                    emit("ERR command failed\n");
                }
            }
        }
        return out_broken ? 1 : 0;
    }
};

serve_session::serve_session(backend & be, const serve_options & opt, std::istream & in, std::ostream & out,
                             std::ostream & log) :
    p_(nullptr) {
    if (opt.image_token < -1 || opt.image_break < -1 || opt.image_end < -1) {
        throw error("serve: negative image token/break/end override is invalid");
    }
    p_.reset(new impl(be, opt, in, out, log));
}

serve_session::~serve_session() = default;

int serve_session::run() {
    impl & P = *p_;
    P.say(strf("maya-core: session is up (serve, context %lld)", (long long) P.n_ctx));
    // the conversations kept at the last QUIT (7.3): before READY, so the start time covers it
    if (P.n_par > 1) {
        P.slots[0]->cv->load();
    } else {
        P.cv.load();
    }
    std::string s;
    for (const std::string & l : serve_info_lines(P.be, P.opt)) {
        s += l + "\n";
    }
    const backend_info & bi = P.be.info();
    if (!bi.vram.empty()) {
        constexpr double k_gib = (double) (1ull << 30);
        const char *     tag   = bi.name == "hip"     ? "HIP"
                                 : bi.name == "sycl"  ? "SYCL"
                                 : bi.name == "metal" ? "Metal"
                                                      : "CUDA";
        for (const backend_vram & v : bi.vram) {
            P.say(strf("%s%d VRAM before the expert pool: total %s GB, weights %s GB, state/KV (%lld ctx) %s GB",
                       tag, v.dev, num((double) v.total / k_gib, 2).c_str(),
                       num((double) (v.weights + v.drafter) / k_gib, 2).c_str(), (long long) v.ctx,
                       num((double) v.kv / k_gib, 2).c_str()));
            s += strf("VRAM dev=%d pci=%s%s total=%llu free=%llu weights=%llu kv=%llu kv_ram=%llu act=%llu "
                      "drafter=%llu window=0 pool=%llu tail=0 borrow=0 vision=0 slots=%llu layers=%d-%d ctx=%lld\n",
                      v.dev, v.pci.empty() ? "-" : v.pci.c_str(), v.integrated ? " integrated=1" : "",
                      (unsigned long long) v.total, (unsigned long long) v.free, (unsigned long long) v.weights,
                      (unsigned long long) v.kv, (unsigned long long) v.kv_ram, (unsigned long long) v.act,
                      (unsigned long long) v.drafter, (unsigned long long) v.pool, (unsigned long long) v.slots,
                      v.layer_a, v.layer_b, (long long) v.ctx);
        }
    }
    s += serve_ready_line(P.be, P.opt) + "\n";
    P.emit(s);
    if (P.out_broken) {
        return 1;
    }

    P.in.tie(nullptr);  // the reader must not flush `out` behind the worker's back
    std::string init_in_err;
    if (!P.ch->init_reader_wake(&P.in, &init_in_err)) {
        P.say(std::string("maya-core: serve: input transport rejected before reader start: ") + init_in_err);
        return 1;
    }
    // Finding 12: Install RAII join guards at session entry and NEVER detach `rd` while it
    // references the borrowed input stream `&P.in`. Signal interruptible shutdown before join.
    std::thread rd;
    auto rd_guard = maya::exec::make_scope_exit([&]() noexcept {
        P.ch->signal_stop_reader();
        if (rd.joinable()) {
            rd.join();
        }
    });
    std::thread wd;
    auto wd_guard = maya::exec::make_scope_exit([&]() noexcept {
        if (wd.joinable()) {
            {
                std::lock_guard<std::mutex> lk(P.wd_m);
                P.wd_stop = true;
            }
            P.wd_cv.notify_all();
            wd.join();
        }
    });
    if (P.opt.watchdog_s > 0.0) {
        wd = std::thread([&P] { P.watchdog_main(); });
    }
    rd = std::thread(reader_main, P.ch, &P.in);
    const int rc = P.work();
    // Stop watchdog before final reclaim/save; rd_guard always signals and joins `rd` before `&P.in` leaves scope.
    if (wd.joinable()) {
        {
            std::lock_guard<std::mutex> lk(P.wd_m);
            P.wd_stop = true;
        }
        P.wd_cv.notify_all();
        wd.join();
    }
    try {
        if (P.be.vision_lend_cap() > 0) {
            P.be.vision_reclaim(0);
        }
    } catch (const std::exception & e) {
        P.say(std::string("maya-core: vision reclaim on exit failed: ") + e.what());
    } catch (...) {
    }
    // QUIT, the end of input or a closed output: what is kept goes to its file (7.3)
    try {
        if (P.n_par > 1) {
            P.slots[0]->cv->save();
        } else {
            P.cv.save();
        }
    } catch (...) {
    }
    P.ch->signal_stop_reader();
    if (rd.joinable()) {
        rd.join();
    }
    return rc;
}

}  // namespace q4
