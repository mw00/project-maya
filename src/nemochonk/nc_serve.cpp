// Project Maya - qwen4moe
//
// The protocol loop (nc_serve.h; docs/qwen4moe/PROTOCOL.md). The reader thread applies the control lines and queues
// the rest; the worker answers the queue in order and is the only writer of the protocol stream.

#include "nc_serve.h"

#include "nc_convo.h"
#include "nc_mmproj.h"
#include "nc_sampler.h"
#include "nc_vision.h"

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
#include <istream>
#include <limits>
#include <map>
#include <mutex>
#include <ostream>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef NC_VERSION
#define NC_VERSION "0.1.0-dev"
#endif

namespace nc {

const char * engine_version() {
    return NC_VERSION;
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

// Budgeted-scheduling env flags (read once at serve start, in the impl ctor): unset/invalid keeps the
// serve_options fallback; a negative token count clamps to 0 (legacy unlimited).
bool env_sched_flag(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr || *e == '\0') {
        return false;
    }
    const std::string v(e);
    if (v == "true" || v == "yes") {
        return true;
    }
    char *            end = nullptr;
    const long long   x   = std::strtoll(e, &end, 10);
    return end != e && x != 0;
}

int64_t env_sched_i64(const char * name, int64_t fallback) {
    const char * e = std::getenv(name);
    if (e == nullptr || *e == '\0') {
        return fallback;
    }
    char *          end = nullptr;
    const long long x   = std::strtoll(e, &end, 10);
    if (end == e) {
        return fallback;
    }
    return x < 0 ? 0 : (int64_t) x;
}

// MAYA_NC_STEP_NUCLEUS=0: sample from whole rows of logits instead of the backend's list of the likely tokens
bool step_nucleus_on() {
    static const bool on = (std::getenv("MAYA_NC_STEP_NUCLEUS") == nullptr || env_sched_flag("MAYA_NC_STEP_NUCLEUS"));
    return on;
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
    int32_t              slot = -1;          // slot=<n>: only conversation n (0-based) may take this request; -1: any
    std::vector<std::vector<int32_t>> starts;  // starts= (3.2): the answer opens with one of these
    draft_params         draft;              // the start's drafting with this request's keys over it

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
        slot       = -1;
        starts.clear();
    }
};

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
        } else if (k == "slot") {  // the one conversation that may take this request (--parallel), 0-based
            if (!whole() || v < 0) {
                return bad("a conversation number (0 up) is needed");
            }
            r.slot = i32();
        } else {
            // the drafting's keys (nc_draft.h); any other key is a later one or another engine's (3.2): ignored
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
// mtmd's M-RoPE rule, nc_vision.h's vision_text_positions / vision_text_advance.
struct prompt_plan {
    struct piece {
        int64_t         at     = 0;  // the index in the prompt's ids of its first input
        int64_t         n      = 0;  // the inputs it covers
        const int32_t * tokens = nullptr;  // n ids, or
        const float *   embd   = nullptr;  // n rows of n_embd floats,
        const int32_t * pos    = nullptr;  // with their positions: n for tokens, 4 a row for embd
    };
    std::vector<piece>                                pieces;
    std::vector<std::shared_ptr<const vision_output>> held;       // the pictures the pieces point into
    std::vector<std::vector<float>>                   spliced;    // spliced [IMG]/[IMG_BREAK]/[IMG_END] rows
    std::vector<int32_t>                              token_pos;  // every token's position (a picture was read)
    std::vector<picture_mark>                         pictures;   // [{start, digest, span_len}] for prefix reuse cap
    std::string                                       signature;  // the pictures and where they sit ("" : none)
    int64_t                                           n = 0;
    // The position the first token of the answer takes (-1: linear, one past the sequence's last position).
    int32_t next_pos = -1;
    bool has_pictures() const { return !held.empty(); }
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
        int64_t     index = 0;   // a GEN / GENI: its number (1, 2, ...); 0 for another line
        int64_t     rid   = -1;  // several conversations: the GEN's rid=<id> (-1: none)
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
    std::atomic<bool>    reader_done{false};

    // several conversations: each request's control, by its rid, and the requests in flight (pushed, no DONE yet)
    std::map<int64_t, halt> halt_of_rid;
    std::set<int64_t>       wrap_of_rid;
    std::set<int64_t>       running;

    void push(std::string && line, bool gen, int64_t rid = -1) {
        std::lock_guard<std::mutex> lk(m);
        item                        it;
        it.line  = std::move(line);
        it.index = gen ? ++gens_read : 0;
        it.rid   = gen ? rid : -1;
        if (gen && rid >= 0) {
            running.insert(rid);
        }
        q.push_back(std::move(it));
        cv.notify_all();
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
        } else {
            pause_keep.store(h == halt::pause_keep);
            pause_at.store(gens_read);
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
    }

    // A conversation's request has its DONE: its id is free again, and its control lines are done
    void done_rid(int64_t rid) {
        std::lock_guard<std::mutex> lk(m);
        running.erase(rid);
        halt_of_rid.erase(rid);
        wrap_of_rid.erase(rid);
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
    std::string line;
    int         how   = 2;
    const bool  multi = ch->multi;
    while (std::getline(*in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        size_t b = 0;
        while (b < line.size() && is_space(line[b])) {
            ++b;
        }
        if (b == line.size()) {
            continue;  // an empty line: ignored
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
            break;
        } else {
            const bool    gen = word == "GEN" || word == "GENI";
            int64_t       rid = -1;
            if (gen && multi) {
                rid_field(line, b, e, rid);  // (-1 when it has none: the worker refuses it)
            }
            ch->push(std::move(line), gen, rid);
            line = std::string();
        }
    }
    ch->end(how);
    ch->reader_done.store(true);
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

}  // namespace

// Opt-in parallel drafting (MAYA_NC_PAR_DRAFT=1, or serve_options::par_draft): with --parallel > 1 each slot runs
// its own spec_decoder (nc_draft.h), so lookup (and MTP, when the backend has a head) draft per slot. Default off:
// the historical behavior -- --parallel > 1 disables all drafting -- is unchanged.
bool par_draft_on(const serve_options & opt) {
    if (opt.parallel <= 1) {
        return false;
    }
    if (opt.par_draft) {
        return true;
    }
    const char * e = std::getenv("MAYA_NC_PAR_DRAFT");
    return e != nullptr && std::string(e) == "1";
}

std::vector<std::string> serve_info_lines(const backend & be, const serve_options & opt) {
    const backend_info & bi = be.info();
    std::vector<std::string> out;
    out.push_back(strf("INFO engine=%s engine_kind=nemochonk arch=%s context=%lld kv=%s cpu_threads=%d backend=%s",
                       token_safe(engine_version()).c_str(), token_safe(opt.arch).c_str(),
                       (long long) context_of(be, opt), token_safe(opt.kv).c_str(), std::max(1, bi.n_threads),
                       token_safe(bi.name).c_str()));
    const bool        par_no_draft = opt.parallel > 1 && !par_draft_on(opt);
    const std::string spec_str     = par_no_draft ? std::string("none") : token_safe(opt.spec);
    const bool        mtp_on       = !par_no_draft && opt.mtp;
    const bool        lookup_on    = !par_no_draft && opt.draft.lookup;
    const backend_memory bm = be.memory();
    const double gib = (double) (1ull << 30);
    std::string l = strf("INFO experts=%llu expert_slots=%llu ram_slots=%llu",
                         (unsigned long long) bi.experts_total, (unsigned long long) bi.experts_vram,
                         (unsigned long long) bi.experts_ram);
    if (bi.experts_total > 0) {
        l += strf(" vram_gb=%s ram_gb=%s",
                  num((double) bm.experts_vram_bytes / gib, 2).c_str(),
                  num((double) bm.experts_ram_bytes / gib, 2).c_str());
    }
    l += strf(" vision=%s spec=%s mtp=%d lookup=%d logit_bias=1 starts=1 think_soft=1 slot=1",
              opt.vision_proj ? "nemochonk" : "none",
              spec_str.c_str(), mtp_on ? 1 : 0, lookup_on ? 1 : 0);
    if (opt.vision_proj) {
        l += strf(" vision_patch=%d vision_merge=%d vision_max_size=%d", opt.vision_patch,
                  opt.vision_merge, opt.vision_max_size);
        if (opt.image_token >= 0) {
            l += strf(" image_token=%d image_break=%d image_end=%d", opt.image_token, opt.image_break,
                      opt.image_end);
        }
    }
    if (mtp_on || lookup_on) {
        l += strf(" spec_min_p=%s", num(opt.draft.min_p, 3).c_str());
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
#define NC_DS_EOS "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>"

// src/llama-vocab.cpp at c1ba741d: the texts that find an id still without one (in llama_vocab::impl::load)
const char * const EOT_TEXTS[]     = {"<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>",
                                      "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]", NC_DS_EOS, "<end_of_utterance>"};
const char * const EOM_TEXTS[]     = {"<|eom_id|>"};
const char * const FIM_PAD_TEXTS[] = {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"};
const char * const FIM_REP_TEXTS[] = {"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"};
const char * const FIM_SEP_TEXTS[] = {"<|file_sep|>", "<|plamo:file_separator|>"};
// ... and the texts that are an end of generation by themselves (special_eog_ids)
const char * const END_TEXTS[] = {"<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>",
                                  "<|flush|>", "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>",
                                  "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>",
                                  "<eos>", "<turn|>", "<|tool_response>", NC_DS_EOS, "[e~[", "<|ifm|im_end|>"};
const char * const FLINT_END_TEXTS[] = {"<|user|>", "<|observation|>"};  // with tokenizer.ggml.pre "flint" only

#undef NC_DS_EOS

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

    // the conversation cache (7): nc_convo
    convo cv;

    // Pictures (3.3, GENI). The tower is built when the first picture arrives: its weights stay in the mmproj file,
    // it runs on the CPU, and nothing of it is kept beside the model on a GPU. A picture's rows are kept by its
    // pixels and the position it is placed at (cached_picture), so the next turn of a conversation costs the tower
    // nothing: the KV cache holds the model's state of the picture, this holds what the picture cost to read.
    std::unique_ptr<vision_tower> tower_;
    struct cached_picture {
        std::shared_ptr<const vision_output> out;
        uint64_t                             bytes = 0;
        uint64_t                             used  = 0;
    };
    std::map<std::string, cached_picture> pictures_;
    uint64_t                              pictures_bytes = 0;
    uint64_t                              picture_clock  = 0;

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
        backend_counters c0;
        std::string      finish   = "cancel";
        std::string      err;
        halt             stopped_by = halt::none;
        bool             want_lp = false, think_open = false, st_on = false;
        std::vector<int32_t>                    st_written;  // starts= (3.2)
        std::vector<std::pair<int32_t, float>>  st_keep;
        std::vector<int64_t>                    snap_at;     // cv.prepare's points for this prompt
        prompt_plan                             plan;        // its pieces (a picture's rows among the text's tokens)
        bool             cvec_on = false, ablate_on = false;  // its request's steering (the single path's rule)
        int32_t          pending    = -1;      // the token written, not yet appended (the batched step)
        top_nucleus      nuc;                  // its row as the most likely tokens only (ok: `logits` is empty)
        int32_t          pre_argmax = -1;      // GPU argmax result from step_batch (-1: none, -2: non-finite)
        bool             fresh   = false;   // logits holds the row to pick from
        uint64_t         used    = 0;       // when this slot was last used
        // Parallel drafting (MAYA_NC_PAR_DRAFT=1 only): this slot's own decode loop (nc_draft.h spec_decoder over
        // its own sequence, sampler and lookup state), the live-inputs vector it keeps true, and its draft figures
        // for the DONE / DP lines. Null unless par_draft_on and the request drafts; the 1-token batched step then
        // remains the path, unchanged.
        std::unique_ptr<spec_decoder> dec;
        std::vector<top_nucleus> dec_nucs;     // its rows of a step it shares with other slots (multi_decode_phase)
        std::vector<int32_t>     dec_ids;
        int32_t                  dec_rows = 0;
        std::vector<int32_t>          dec_live;  // the inputs dec's sequence holds (dec keeps it true, as gen()'s live)
        draft_stats                   dst;
        backend_counters              stat_prev, stat_base;  // STAT's tier keys (the single path's stat state)
        int64_t                       stat_gen0 = 0, stat_gen_cur = 0;
        std::vector<float>            st_row;  // starts= masked row (the single path's st_row, per slot)
    };
    int                                 n_par = 1;  // conversations at once (1: the path above)
    convo_pool                          pool;       // (opt.keep_shared) what they share
    std::vector<std::unique_ptr<mslot>> slots;
    uint64_t                            use_clock = 0;
    draft_policy                        dpol;

    // Budgeted mixed scheduling for multi_round (opt-in; seeded from serve_options, MAYA_NC_* env read
    // once in the ctor). All off/0: legacy round (full prefill_chunk per prompting slot, then decode).
    bool    sched_decode_first   = false;
    int64_t sched_decode_burst   = 1;  // decode steps per round when decode_first is on (MAYA_NC_DECODE_BURST)
    int64_t sched_mixed_burst    = 0;  // decode burst while any slot is prompting (MAYA_NC_MIXED_BURST; 0: use decode_burst)
    int64_t sched_burst_max_pp   = 1024;  // only burst >1 while prompting if a decoder has prompt <= this (0: any decoder)
    int64_t sched_rp_min_prompt  = 0;     // skip snapshots for prompts shorter than this (MAYA_NC_RP_MIN_PROMPT; 0: keep all)
    bool    sched_srpt           = true;  // pack shortest-remaining prompts first (MAYA_NC_SRPT=0 turns off)
    int64_t sched_prefill_budget = 0;  // per-round prompt-token cap across slots (0: unlimited)
    int64_t sched_mixed_chunk    = 0;  // per-chunk cap while any slot decodes (0: opt.prefill_chunk)
    size_t  sched_cursor         = 0;  // next prompting slot to serve first (round-robin fairness)
    // Cross-slot batched prefill (default on; MAYA_NC_BATCH_PREFILL=0 turns it off): when several slots
    // have pending prompt tokens, pack their spans into ONE backend pass (one weight read for the whole
    // batch) instead of one full prefill chunk per slot in turn. Only spans the backend can pack exactly
    // (backend::prefill_batch_rows() > 0, plain token pieces at contiguous positions, no restore point
    // inside the chunk) take the packed path; everything else keeps the serial prompt_step below.
    bool batch_prefill_on = true;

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
            l << s << '\n';
            l.flush();
        }) {
        const backend_info & bi = be.info();
        dpol.set_repeatable(opt.repeatable);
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
        // Budgeted scheduling: serve_options seeds it, the MAYA_NC_* env (read once here, at serve
        // start, never per round) overrides it when set.
        sched_decode_first   = opt.decode_first;
        sched_prefill_budget = std::max<int64_t>(0, opt.prefill_budget);
        sched_mixed_chunk    = std::max<int64_t>(0, opt.mixed_chunk);
        if (std::getenv("MAYA_NC_DECODE_FIRST") != nullptr) {
            sched_decode_first = env_sched_flag("MAYA_NC_DECODE_FIRST");
        }
        sched_decode_burst   = std::max<int64_t>(1, env_sched_i64("MAYA_NC_DECODE_BURST", 1));
        sched_mixed_burst    = std::max<int64_t>(0, env_sched_i64("MAYA_NC_MIXED_BURST", 0));
        sched_burst_max_pp   = std::max<int64_t>(0, env_sched_i64("MAYA_NC_WRITER_BURST_MAX_PROMPT", 1024));
        sched_rp_min_prompt  = std::max<int64_t>(0, env_sched_i64("MAYA_NC_RP_MIN_PROMPT", 0));
        sched_srpt           = (std::getenv("MAYA_NC_SRPT") == nullptr || env_sched_flag("MAYA_NC_SRPT"));
        sched_prefill_budget = env_sched_i64("MAYA_NC_PREFILL_BUDGET", sched_prefill_budget);
        sched_mixed_chunk    = env_sched_i64("MAYA_NC_MIXED_CHUNK", sched_mixed_chunk);
        if (const char * bp = std::getenv("MAYA_NC_BATCH_PREFILL")) {
            const std::string v(bp);
            batch_prefill_on = !(v == "0" || v == "false" || v == "no" || v == "off");
        }
        end_mask.assign(n_vocab, 0);
        for (int32_t id : opt.end_ids) {
            if (id < 0 || (uint32_t) id >= n_vocab) {
                throw error(strf("serve: the end id %d is outside the vocabulary (0..%u)", id, n_vocab - 1));
            }
            end_mask[(size_t) id] = 1;
        }
        logits.reserve(n_vocab);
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
                s.cv.reset(new convo(be, convo_options_of(opt, i == 0), [this](const std::string & x) { say(x); },
                                     opt.keep_shared ? &pool : nullptr));
                s.end_mask = end_mask;
                s.logits.reserve(n_vocab);
                s.used = ++use_clock;
            }
            ch->multi = true;
            say(strf("maya-nemochonk: %d conversations at once (--parallel): a GEN carries rid=<id>, its lines are tagged "
                     "with it; STOP <rid> / PAUSE <rid> end that one, a bare STOP / WRAP every one",
                     n_par));
            if (opt.keep_shared) {
                say("maya-nemochonk: the conversations share the ones set aside and their prompts' common prefixes "
                    "(MAYA_NC_SLOT_SHARE=0 turns it off)");
            }
            if (!opt.keep_file.empty()) {
                say(strf("maya-nemochonk: kept conversations are written to %s from the first conversation's state; the "
                         "others keep theirs in RAM", opt.keep_file.c_str()));
            }
            if (sched_decode_first || sched_prefill_budget > 0 || sched_mixed_chunk > 0) {
                say(strf("maya-nemochonk: budgeted scheduling on: decode_first=%d prefill_budget=%lld mixed_chunk=%lld "
                         "(prompt_chunk=%lld)",
                         sched_decode_first ? 1 : 0, (long long) sched_prefill_budget, (long long) sched_mixed_chunk,
                         (long long) opt.prefill_chunk));
            }
            if (batch_prefill_on && be.prefill_batch_rows() > 0) {
                say(strf("maya-nemochonk: cross-slot batched prefill on: packed prompt spans share one pass "
                         "(up to %lld rows; MAYA_NC_BATCH_PREFILL=0 turns it off)",
                         (long long) be.prefill_batch_rows()));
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
        c.keep_points   = o.keep_points;
        c.file          = keep_file ? o.keep_file : std::string();
        c.key           = keep_file ? o.keep_key : std::string();
        c.file_bytes    = o.keep_file_bytes;
        return c;
    }

    // --- output ----------------------------------------------------------------------------------------------
    void emit(const std::string & s) {
        ++wd_writing;  // a write the reader of stdout holds up is not a hang
        out.write(s.data(), (std::streamsize) s.size());
        out.flush();
        wd_last.store(now_ns());
        --wd_writing;
        if (!out) {
            out_broken = true;
        }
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
            const std::string line = strf("maya-nemochonk: the watchdog: request %lld made no progress for %.1f s "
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
                kept = opt.keep_shared ? sp->cv->kept_bytes() : kept + sp->cv->kept_bytes();
            }
        } else {
            kept = cv.kept_bytes();
        }
        return " kv_used=" + num((double) (m.sequences + m.restore_points + kept) / (1u << 20), 3) +
               " kv_cap=" + num(kv_cap_mib(be, opt), 3);
    }

    // STAT's expert-tier keys for the Monitor UI (vram_hit, ram_fetch, disk, promo, vram_used/ram_used/gb).
    std::string tier_stat(backend_counters & prev, int64_t & prev_gen, int64_t cur_gen,
                          const backend_counters & base) const {
        const backend_info & bi = be.info();
        if (bi.experts_total == 0 || bi.name == "cpu") {
            return {};
        }
        const backend_counters cur = be.counters();
        const backend_memory   m   = be.memory();
        uint64_t dh = cur.expert_hits     - prev.expert_hits;
        uint64_t dl = cur.expert_lookups  - prev.expert_lookups;
        uint64_t dr = cur.expert_ram_hits - prev.expert_ram_hits;
        uint64_t ds = cur.expert_ssd_hits - prev.expert_ssd_hits;
        uint64_t dp = cur.expert_promos   - prev.expert_promos;
        int64_t  dg = cur_gen - prev_gen;
        if (dl == 0) {
            dh = cur.expert_hits     - base.expert_hits;
            dl = cur.expert_lookups  - base.expert_lookups;
            dr = cur.expert_ram_hits - base.expert_ram_hits;
            ds = cur.expert_ssd_hits - base.expert_ssd_hits;
            dp = cur.expert_promos   - base.expert_promos;
            dg = cur_gen;
        }
        if (dl == 0 && cur.expert_lookups > 0) {
            dh = cur.expert_hits;
            dl = cur.expert_lookups;
        }
        prev     = cur;
        prev_gen = cur_gen;
        const double hit = (dl > 0) ? ((double) dh / (double) dl)
                                    : (bi.experts_vram >= bi.experts_total ? 1.0 : 0.0);
        const double denom = (double) std::max<int64_t>(1, dg);
        const double gib   = (double) (1ull << 30);
        return strf(" vram_hit=%s ram_fetch=%s disk=%s promo=%s vram_used=%llu ram_used=%llu vram_gb=%s ram_gb=%s disk_gb=%s",
                    num(hit, 4).c_str(), num((double) dr / denom, 3).c_str(),
                    num((double) ds / denom, 3).c_str(), num((double) dp / denom, 3).c_str(),
                    (unsigned long long) bi.experts_vram, (unsigned long long) bi.experts_ram,
                    num((double) m.experts_vram_bytes / gib, 2).c_str(),
                    num((double) m.experts_ram_bytes / gib, 2).c_str(),
                    num((double) m.experts_ssd_bytes / gib, 2).c_str());
    }

    void say(const std::string & s) {
        log << s << '\n';
        log.flush();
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

    // --- requests --------------------------------------------------------------------------------------------
    void refuse(const std::string & why, int64_t n_ids, int64_t idx) {
        const std::string msg = one_line(why);
        say("nemochonk serve: refused a request: " + msg);
        emit("ERR " + msg + "\n" + strf("DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0\n", (long long) n_ids));
        ch->done(idx);
    }

    void command(const std::string & line) {
        std::vector<field> f;
        split(line, f);
        const std::string w = f.empty() ? std::string() : f[0].str();
        std::string       msg;
        if (w == "VLEND") {
            msg = "VLEND: this engine lends no memory to a picture encoder (it sends no INFO vision_lend)";
        } else if (w == "VRECLAIM") {
            msg = "VRECLAIM: this engine has lent no memory";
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
            vo.n_threads  = opt.vision_threads > 0 ? opt.vision_threads : be.info().n_threads;
            vo.gpu_device = opt.vision_gpu;
            tower_.reset(new vision_tower(*opt.vision_proj, vo));
        }
        return *tower_;
    }

    // A picture's rows at the text position p0: the same arithmetic as --encode-image (the tower's own prepare(), then
    // encode()), kept by the picture's pixels and p0. A miss runs the tower - the one slow step of a request with a
    // picture, said on NOTE / PP lines so the server's log, heartbeat and watchdog see progress, and STOP is checked
    // between tower layers.
    std::shared_ptr<const vision_output> rows_for(const rgb_image & pic, int32_t p0, size_t pic_idx, size_t pic_total,
                                                  int64_t prompt_n, clk::time_point req_t0, int64_t rid,
                                                  const std::function<bool()> & cancel_fn) {
        if (cancel_fn && cancel_fn()) {
            throw vision_cancelled();
        }
        const std::string key = strf("%016llx", (unsigned long long) picture_digest(pic));
        const auto        it  = pictures_.find(key);
        if (it != pictures_.end()) {
            it->second.used = ++picture_clock;
            return it->second.out;
        }
        auto emit_vis_pp = [&]() {
            const double ms = ms_between(req_t0, clk::now());
            if (rid >= 0) {
                emit(strf("PP %lld 0 %lld %s 0.0 0\n", (long long) rid, (long long) prompt_n, num(ms, 1).c_str()));
            } else {
                emit(strf("PP 0 %lld %s 0.0 0\n", (long long) prompt_n, num(ms, 1).c_str()));
            }
        };
        const image_size tgt = vision_target_size(pic.width, pic.height, (int32_t) opt.vision_proj->hp().factor(),
                                                  (int32_t) opt.vision_proj->hp().image_size);
        emit(strf("NOTE the vision tower reads a picture of %d x %d pixels (%d x %d after the resize) at position "
                  "%d (picture %zu/%zu)\n", pic.width, pic.height, tgt.width, tgt.height, (int) p0,
                  pic_idx + 1, pic_total));
        emit_vis_pp();
        const clk::time_point t0 = clk::now();
        clk::time_point last_prog = t0;
        vision_hooks hooks;
        hooks.cancel = cancel_fn;
        hooks.progress = [&](int32_t done, int32_t total, const char * dev) {
            wd_last.store(now_ns());
            const clk::time_point now = clk::now();
            const double since = std::chrono::duration<double>(now - last_prog).count();
            if (since >= 2.0 || (done == total && std::chrono::duration<double>(now - t0).count() >= 2.0)) {
                last_prog = now;
                const double sec = std::chrono::duration<double>(now - t0).count();
                emit(strf("NOTE encoding picture %zu/%zu (%s): layer %d/%d (%s s)\n",
                          pic_idx + 1, pic_total, dev ? dev : "CPU", (int) done, (int) total, num(sec, 1).c_str()));
                emit_vis_pp();
            }
        };
        std::shared_ptr<vision_output> out(new vision_output(tower().encode(pic, p0, &hooks)));
        const double                   ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (out->n_rows() <= 0 || (int64_t) out->embd.size() != out->n_rows() * out->n_embd ||
            (int64_t) out->pos.size() != out->n_rows() * 4) {
            throw error(strf("the vision tower gave %lld rows of %d for a picture of %d x %d pixels",
                             (long long) out->n_rows(), out->n_embd, out->width, out->height));
        }
        const uint64_t bytes = (uint64_t) out->embd.size() * sizeof(float) + (uint64_t) out->pos.size() * sizeof(int32_t);
        // room: the rows at most 512 MiB together (the least recently used first), and at most 64 entries - a count far
        // above any prompt's pictures, since a turn walks them in prompt order: at 8 every turn dropped the picture it
        // began with and missed on all of them (a kept conversation ran the tower again for every picture)
        const uint64_t cap = UINT64_C(512) << 20;
        while (!pictures_.empty() && (pictures_.size() > 64 || pictures_bytes + bytes > cap)) {
            auto lru = pictures_.begin();
            for (auto q = pictures_.begin(); q != pictures_.end(); ++q) {
                if (q->second.used < lru->second.used) {
                    lru = q;
                }
            }
            pictures_bytes -= lru->second.bytes;
            pictures_.erase(lru);
        }
        cached_picture cp;
        cp.out   = out;
        cp.bytes = bytes;
        cp.used  = ++picture_clock;
        pictures_bytes += bytes;
        pictures_[key] = cp;
        say(strf("maya-nemochonk: vision: picture %d x %d, %lld rows of %d read in %s ms at position %d; the text "
                 "after it continues at %d", out->width, out->height, (long long) out->n_rows(), out->n_embd,
                 num(ms, 1).c_str(), (int) p0, (int) (p0 + out->n_pos)));
        emit_vis_pp();
        return out;
    }

    // Lays the request's prompt out (prompt_plan): text tokens, a picture's rows at the positions mtmd gives them,
    // text again. Returns "" or the reason the request is refused. A prompt without pictures is one token piece and
    // no positions, as every request was before. If cancelled via STOP during vision encoding, sets *cancelled = true
    // and returns "".
    std::string plan_prompt(const gen_req & r, prompt_plan & plan, clk::time_point req_t0, int64_t rid,
                            const std::function<bool()> & cancel_fn, bool * cancelled = nullptr) {
        if (cancelled) { *cancelled = false; }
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
        plan.spliced.reserve(pics.size());
        plan.pictures.reserve(pics.size());
        plan.token_pos.resize((size_t) plan.n);  // every input's t position (the text's are the tokens' positions)
        int64_t next   = 0;                      // the position the next input gets
        int64_t cursor = 0;
        std::string sig;
        for (size_t i = 0; i < pics.size(); ++i) {
            if (cancel_fn && cancel_fn()) {
                if (cancelled) { *cancelled = true; }
                return "";
            }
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
                plan.pieces.push_back(prompt_plan::piece{cursor, p.start - cursor, r.ids.data() + cursor, nullptr,
                                                         nullptr});
                next += p.start - cursor;
            }
            std::shared_ptr<const vision_output> out;
            try {
                out = rows_for(p.image, (int32_t) next, i, pics.size(), plan.n, req_t0, rid, cancel_fn);
            } catch (const vision_cancelled &) {
                if (cancelled) { *cancelled = true; }
                return "";
            } catch (const std::exception & e) {
                return std::string("GENI: ") + e.what();
            }
            const int64_t nx = (int64_t) out->nx;
            const int64_t ny = (int64_t) out->ny;
            const int64_t rows = out->n_rows();
            if (out->n_embd != n_embd) {
                return strf("GENI: the vision tower gave rows of %d, the text model reads %lld", out->n_embd,
                            (long long) n_embd);
            }
            const bool use_breaks = opt.image_break >= 0 && opt.image_end >= 0 &&
                                    (int64_t) opt.image_break_embd.size() == n_embd &&
                                    (int64_t) opt.image_end_embd.size() == n_embd;
            const int64_t span_len = use_breaks ? out->n_span_tokens() : rows;
            if (p.start + span_len > plan.n) {
                return strf("GENI: picture %zu needs %lld tokens from %lld; the prompt's ids hold %lld",
                            i + 1, (long long) span_len, (long long) p.start, (long long) (plan.n - p.start));
            }
            if (use_breaks) {
                if (opt.image_token >= 0) {
                    for (int64_t rr = 0; rr < ny; ++rr) {
                        const int64_t base = p.start + rr * (nx + 1);
                        for (int64_t cc = 0; cc < nx; ++cc) {
                            if (r.ids[(size_t) (base + cc)] != opt.image_token) {
                                return strf("GENI: expected image token %d at offset %lld (row %lld col %lld), got %d",
                                            opt.image_token, (long long) (base + cc), (long long) rr, (long long) cc,
                                            r.ids[(size_t) (base + cc)]);
                            }
                        }
                        const int32_t want_sep = (rr + 1 < ny) ? opt.image_break : opt.image_end;
                        if (r.ids[(size_t) (base + nx)] != want_sep) {
                            return strf("GENI: expected image %s token %d at offset %lld, got %d",
                                        (rr + 1 < ny) ? "break" : "end", want_sep, (long long) (base + nx),
                                        r.ids[(size_t) (base + nx)]);
                        }
                    }
                }
                std::vector<float> sp((size_t) (span_len * n_embd));
                for (int64_t rr = 0; rr < ny; ++rr) {
                    const float * src_row = out->embd.data() + (size_t) (rr * nx * n_embd);
                    float *       dst_row = sp.data() + (size_t) (rr * (nx + 1) * n_embd);
                    std::memcpy(dst_row, src_row, (size_t) (nx * n_embd) * sizeof(float));
                    const float * sep = (rr + 1 < ny) ? opt.image_break_embd.data() : opt.image_end_embd.data();
                    std::memcpy(dst_row + (size_t) (nx * n_embd), sep, (size_t) n_embd * sizeof(float));
                }
                plan.spliced.push_back(std::move(sp));
                plan.pieces.push_back(prompt_plan::piece{p.start, span_len, nullptr, plan.spliced.back().data(), nullptr});
            } else {
                if (opt.image_token >= 0) {
                    for (int64_t k = 0; k < rows; ++k) {
                        if (r.ids[(size_t) (p.start + k)] != opt.image_token) {
                            return strf("GENI: the prompt's ids from %lld are not the picture's image tokens (id %d); "
                                        "the server writes %lld of them there", (long long) p.start, opt.image_token,
                                        (long long) rows);
                        }
                    }
                }
                plan.pieces.push_back(prompt_plan::piece{p.start, rows, nullptr, out->embd.data(), nullptr});
            }
            plan.held.push_back(out);
            const uint64_t digest = picture_digest(p.image);
            plan.pictures.push_back(picture_mark{p.start, digest, span_len});
            sig += strf("%016llx@%lld;", (unsigned long long) digest, (long long) next);
            if (span_len > INT32_MAX - next) {
                return strf("GENI: picture %zu does not fit the positions an answer has", i + 1);
            }
            next += span_len;
            cursor = p.start + span_len;
        }
        if (cursor < plan.n) {
            plan.pieces.push_back(prompt_plan::piece{cursor, plan.n - cursor, r.ids.data() + cursor, nullptr, nullptr});
        }
        plan.signature = sig;
        plan.next_pos  = -1;  // NemoChonk is NoPE (linear sequence positions)
        return "";
    }

    void gen(const std::string & line, int64_t idx) {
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
        r.draft.lookup = r.draft.lookup && opt.draft.lookup;
        // len(ids) + max_new + 8 > context, without the sum: max_new may be as large as int64 (n_ctx and the ids are
        // far below that, so the room cannot overflow)
        const int64_t room = n_ctx - 8 - (int64_t) r.ids.size();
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
            }
        }
        if (!why.empty()) {
            refuse(why, r.n_ids, idx);
            return;
        }
        // the prompt's layout: text tokens, a picture's rows, text again (3.3). A picture is read by the tower here,
        // before anything is read into the model; STOP is checked between pictures and tower layers.
        prompt_plan plan;
        bool        plan_cancelled = false;
        halt        stopped_by     = halted(idx);  // a STOP that came with its GEN: nothing is read
        if (stopped_by == halt::none) {
            auto vis_cancel = [&]() {
                stopped_by = halted(idx);
                return stopped_by != halt::none || out_broken;
            };
            why = plan_prompt(r, plan, t0, -1, vis_cancel, &plan_cancelled);
            if (!why.empty()) {
                refuse(why, r.n_ids, idx);
                return;
            }
        }

        const int64_t          n = (int64_t) r.ids.size();
        const backend_counters c0 = be.counters();
        int64_t                n_gen = 0, reused = 0, read = 0;
        double                 prompt_ms = plan_cancelled ? ms_between(t0, clk::now()) : 0.0, decode_ms = 0.0;
        const char *           finish = "cancel";
        std::string            err;
        clk::time_point        t_dec = t0;
        const bool             want_lp = r.logprobs >= 0;
        std::unique_ptr<spec_decoder> dec;  // the decode loop, with or without drafts (nc_draft.h)
        // steering (PARITY.md rows control-vectors, ablation): a loaded vector or direction is on by the request's
        // key; one that is not loaded is not applied (the key is then moot, PROTOCOL.md 3.2)
        const bool cvec_on   = opt.cvec_loaded && r.cvec;
        const bool ablate_on = opt.ablate_loaded && (r.has_ablate ? r.ablate : opt.ablate_default);

        for (int32_t id : r.stop_ids) {
            if (end_mask[(size_t) id] == 0) {
                end_mask[(size_t) id] = 2;
            }
        }

        try {
            if (!plan_cancelled && stopped_by == halt::none) {
                stopped_by = halted(idx);
            }
            if (!plan_cancelled && stopped_by == halt::none) {
                // where it goes on from, and the restore points to take while it is read (room made for them)
                append_options ao;
                ao.cvec   = cvec_on;
                ao.ablate = ablate_on;
                cv.set_steer((cvec_on ? 1u : 0u) | (ablate_on ? 2u : 0u));  // (a change starts the conversation over)
                reused = cv.prepare(r.ids, r.marks, ao.snap_at, opt.no_reuse || r.cold, plan.pictures);
                const std::vector<int64_t> snaps = ao.snap_at;  // the prompt's points, in id indices
                const int32_t seq = cv.seq();

                // the prompt: its pieces (a picture's rows among the text's tokens), one PP line per step; the control
                // lines are looked at between steps
                ao.logits     = logits_mode::last;
                ao.logits_out = &logits;
                ao.chunk      = opt.prefill_chunk;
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
                    ao.logits = (pi + 1 == plan.pieces.size()) ? logits_mode::last : logits_mode::none;
                    if (pc.tokens) {
                        pin.tokens = pc.tokens + skip;
                        pin.pos    = pc.pos ? pc.pos + skip : nullptr;
                    } else {
                        pin.embd = pc.embd + skip * (int64_t) be.info().n_embd;
                        pin.pos  = pc.pos ? pc.pos + 4 * skip : nullptr;
                    }
                    snaps_between(snaps, pc.at + skip, pc.at + pc.n, ao.snap_at);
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
                    quiet = stopped_by != halt::none || out_broken || ar.n_done != pin.n;
                }
                prompt_ms = ms_between(t0, clk::now());
                t_dec     = clk::now();

                if (stopped_by == halt::none && !out_broken && read == n - reused) {
                    if (logits.size() != n_vocab) {
                        throw error(strf("the backend gave %zu logits for a vocabulary of %u", logits.size(),
                                         n_vocab));
                    }
                    if (!finite_row()) {
                        cv.drop();
                        throw error(strf("non-finite logits (NaN or infinity) after the prompt's %lld tokens: the "
                                         "conversation's state was dropped", (long long) n));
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
                    bool    think_open    = r.think_end >= 0;
                    bool    soft_close    = false;
                    // the weak table's "token before it": the last prompt token, since a request restarted inside the
                    // reasoning (a PAUSE slice, the loop guard, a fair slice) has that predecessor in the prompt
                    int32_t think_prev    = live.empty() ? -1 : live.back();
                    int64_t think_written = 0;
                    decode_setup ds;
                    ds.be           = &be;
                    ds.seq          = seq;
                    ds.live         = &live;
                    ds.smp          = &smp;
                    ds.end_mask     = end_mask.data();
                    ds.prompt       = r.ids.data();
                    ds.n_prompt     = r.ids.size();
                    ds.max_new      = r.max_new;
                    ds.think_budget = r.think_budget;
                    ds.think_end    = r.think_end;
                    ds.think_also   = r.think_also;
                    ds.want_lp      = want_lp;
                    ds.cvec         = cvec_on;
                    ds.ablate       = ablate_on;
                    ds.draft        = r.draft;
                    ds.policy       = &dpol;
                    ds.first_pos    = plan.next_pos;  // (a prompt that ended at a picture: the text goes on at p0 + max(nx, ny))
                    ds.stat_every   = opt.stat_every;
                    ds.emit         = [&](const std::string & s) { emit(s); };
                    ds.halted       = [&]() {
                        stopped_by = halted(idx);
                        return stopped_by != halt::none || out_broken ? 1 : 0;
                    };
                    ds.wrap = [&]() { return soft_close || ch->wrap_at.load() == idx; };
                    if (st_on) {
                        ds.shape = [&](const float * row) -> const float * {
                            return st_on ? starts_mask(r, row) : row;
                        };
                    }
                    const backend_counters stat_base = be.counters();
                    backend_counters       stat_prev = stat_base;
                    int64_t                stat_gen0 = 0;
                    int64_t                stat_gen_cur = 0;
                    ds.wrote = [&](int32_t tok) {
                        ++stat_gen_cur;
                        ++think_written;
                        if (tok == r.think_end || (r.think_also >= 0 && tok == r.think_also)) {
                            think_open = false;  // (6.2: think_end_also ends the reasoning, and its budget, too)
                            soft_close = false;
                        } else if (think_open && r.think_soft >= 0 && think_written >= r.think_soft &&
                                   (in_table(r.think_stop, tok) ||
                                    (in_table(r.think_weak, tok) && !in_table(r.think_dig, think_prev)))) {
                            soft_close = true;  // (6.4: past the soft budget, a sentence's or line's end closes it)
                        }
                        think_prev = tok;
                        if (st_on) {
                            st_written.push_back(tok);
                        }
                    };
                    ds.stat_extra = [&]() {
                        return tier_stat(stat_prev, stat_gen0, stat_gen_cur, stat_base) + kv_stat();
                    };
                    // the conversation state follows what the sequence holds; its written-token points need the
                    // sequence at their own length, so no round holds past one of them but at its end
                    ds.sync_every = opt.snapshot_written;
                    ds.held       = [&](const std::vector<int32_t> & now) {
                        for (size_t i = cv.live().size(); i < now.size(); ++i) {
                            cv.written(now[i]);
                        }
                    };
                    dec.reset(new spec_decoder(ds));
                    dec->begin(logits.data());
                    while (!dec->done()) {
                        dec->round();
                    }
                    dec->settle();
                    if (dec->halt_code() == 0) {
                        finish = dec->finish_word();
                    }
                    decode_ms = ms_between(t_dec, clk::now());
                }
            }
        } catch (const std::exception & e) {
            err = e.what();
            if (err.empty()) {
                err = "the request failed";
            }
            if (prompt_ms == 0.0) {
                prompt_ms = ms_between(t0, clk::now());
            } else {
                decode_ms = ms_between(t_dec, clk::now());
            }
            if (dec) {
                dec->abandon();
            }
            cv.drop();
            finish = "cancel";
        }
        if (err.empty() && stopped_by == halt::pause_keep) {
            try {
                cv.keep();  // PAUSE keep: this conversation's state stays for its next turn (7.3)
            } catch (const std::exception & e) {
                err = e.what();
            }
        }
        if (dec) {
            n_gen = dec->generated();
        }
        const draft_stats dst = dec ? dec->stats() : draft_stats();

        for (int32_t id : r.stop_ids) {
            if (end_mask[(size_t) id] == 2) {
                end_mask[(size_t) id] = 0;
            }
        }

        const backend_counters c1 = be.counters();
        std::string            fin = finish;
        if (!err.empty()) {
            fin += " (error)";
        } else if (stopped_by != halt::none && std::string(finish) == "cancel") {
            fin += strf(" (%s)", halt_name(stopped_by));
        }
        const bool drafted = r.draft.on() && (opt.draft.mtp || opt.draft.lookup);
        if (drafted) {
            fin += strf("; drafts %llu of %llu kept (mtp %llu/%llu, lookup %llu/%llu), %llu appends, "
                        "draft %sms verify %sms",
                        (unsigned long long) dst.kept_all(), (unsigned long long) dst.offered_all(),
                        (unsigned long long) dst.kept[(int) draft_source::mtp],
                        (unsigned long long) dst.offered[(int) draft_source::mtp],
                        (unsigned long long) dst.kept[(int) draft_source::lookup],
                        (unsigned long long) dst.offered[(int) draft_source::lookup],
                        (unsigned long long) dst.appends, num(dst.draft_ms, 1).c_str(), num(dst.verify_ms, 1).c_str());
        }
        say(strf("nemochonk serve: prompt %lld tokens (%lld reused) in %s ms, %s tok/s; decode %lld tokens in %s ms, "
                 "%s tok/s; %s", (long long) n, (long long) reused, num(prompt_ms, 1).c_str(),
                 num(prompt_ms > 0.0 ? (double) read * 1000.0 / prompt_ms : 0.0, 1).c_str(), (long long) n_gen,
                 num(decode_ms, 1).c_str(), num(decode_ms > 0.0 ? (double) n_gen * 1000.0 / decode_ms : 0.0, 1).c_str(),
                 fin.c_str()));
        std::string tail;
        if (!err.empty()) {
            say("maya-nemochonk: error: " + one_line(err));
            tail = "ERR " + one_line(err) + "\n";
        } else if (drafted) {
            tail = dst.dp_line("") + "\n";  // what the drafting did (4.7), right before the DONE
        }
        tail += strf("DONE %lld %lld %s %s %s %llu %llu %lld %llu %llu\n", (long long) n_gen, (long long) n,
                     num(prompt_ms, 1).c_str(), num(decode_ms, 1).c_str(), finish,
                     (unsigned long long) dst.kept_all(), (unsigned long long) dst.offered_all(), (long long) reused,
                     (unsigned long long) (c1.expert_hits - c0.expert_hits),
                     (unsigned long long) (c1.expert_lookups - c0.expert_lookups));
        emit(tail);
        ch->done(idx);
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

    // The conversation to take a request: a free one whose state its prompt goes on from furthest, else the least
    // recently used (the same choice brings a conversation back to the state it left).
    // pin >= 0 (the request's slot=<n>): only that conversation, when it is free. A caller that keeps its own
    // conversations on one number each (a chat on 0, background work on 1) is never taken for another's by the prefix
    // choice: a short shared prefix (the system prompt's start) would otherwise send an unrelated prompt to the
    // conversation whose state it overwrites.
    // keep_shared: the longest prefix decides only when the prompt goes on with that conversation (at least half of it
    // stays). A prompt that shares just its start (another agent with the same system prompt) takes the least recently
    // used one instead, where convo::prepare copies the shared start in and sets aside what was there.
    mslot * slot_for(const std::vector<int32_t> & ids, int32_t pin = -1) {
        if (opt.keep_shared && pin < 0) {
            mslot * cont = nullptr, * lru = nullptr;
            int64_t cont_n = 0;
            for (auto & sp : slots) {
                if (sp->rid >= 0) {
                    continue;
                }
                const int64_t held = (int64_t) sp->cv->live().size();
                const int64_t r    = sp->cv->reach(ids);
                if (r > cont_n && 2 * r >= held) {
                    cont   = sp.get();
                    cont_n = r;
                }
                if (lru == nullptr || (held == 0) > (lru->cv->live().empty()) ||
                    ((held == 0) == lru->cv->live().empty() && sp->used < lru->used)) {
                    lru = sp.get();
                }
            }
            return cont != nullptr ? cont : lru;
        }
        mslot * best     = nullptr;
        size_t  best_pre = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            mslot & s = *slots[i];
            if (s.rid >= 0 || (pin >= 0 && (size_t) pin != i)) {
                continue;
            }
            const std::vector<int32_t> & live = s.cv->live();
            size_t                       pre  = 0;
            while (pre < live.size() && pre < ids.size() && live[pre] == ids[pre]) {
                ++pre;
            }
            if (best == nullptr || pre > best_pre || (pre == best_pre && s.used < best->used)) {
                best     = &s;
                best_pre = pre;
            }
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

    void refuse_rid(int64_t rid, const std::string & why, int64_t n_ids) {
        const std::string msg = one_line(why);
        say("nemochonk serve: refused a request: " + msg);
        // the rid has no request before its DONE is written: a control line for it is a stray (5.2), and none is kept
        // for a rid that has ended (a client that reuses the rid: tools/maya_bench.py's rid=0)
        ch->done_rid(rid);
        emit(strf("ERR %lld %s\nDONE %lld 0 %lld 0.0 0.0 cancel 0 0 0 0 0\n", (long long) rid, msg.c_str(),
                  (long long) rid, (long long) n_ids));
    }

    // A conversation's request is over: its log line, the DONE (and ERR, in the same flush), its id free again
    void slot_end(mslot & s) {
        const int64_t rid = s.rid;
        if (s.ph == mslot::ph::decode) {
            s.decode_ms = ms_between(s.t_dec, clk::now());
        }
        if (s.err.empty() && s.stopped_by == halt::pause_keep) {
            try {
                s.cv->keep();  // PAUSE keep: this conversation's state stays for its next turn (7.3)
            } catch (const std::exception & e) {
                s.err = e.what();
            }
        }
        std::string fin = s.finish;
        if (!s.err.empty()) {
            fin += " (error)";
        } else if (s.stopped_by != halt::none && s.finish == "cancel") {
            fin += strf(" (%s)", halt_name(s.stopped_by));
        }
        say(strf("nemochonk serve: prompt %lld tokens (%lld reused) in %s ms, %s tok/s; decode %lld tokens in %s ms, "
                 "%s tok/s; %s", (long long) s.n, (long long) s.reused, num(s.prompt_ms, 1).c_str(),
                 num(s.prompt_ms > 0.0 ? (double) s.read * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                 (long long) s.n_gen, num(s.decode_ms, 1).c_str(),
                 num(s.decode_ms > 0.0 ? (double) s.n_gen * 1000.0 / s.decode_ms : 0.0, 1).c_str(), fin.c_str()));
        const backend_counters c1 = be.counters();
        std::string            tail;
        if (!s.err.empty()) {
            say("maya-nemochonk: error: " + one_line(s.err));
            tail = strf("ERR %lld %s\n", (long long) rid, one_line(s.err).c_str());
        } else if (s.dec && s.r.draft.on()) {
            tail = s.dst.dp_line(strf("%lld ", (long long) rid)) + "\n";  // what its drafting did (4.7)
        }
        tail += strf("DONE %lld %lld %lld %s %s %s %llu %llu %lld %llu %llu\n", (long long) rid, (long long) s.n_gen,
                     (long long) s.n, num(s.prompt_ms, 1).c_str(), num(s.decode_ms, 1).c_str(), s.finish.c_str(),
                     (unsigned long long) s.dst.kept_all(), (unsigned long long) s.dst.offered_all(),
                     (long long) s.reused, (unsigned long long) (c1.expert_hits - s.c0.expert_hits),
                     (unsigned long long) (c1.expert_lookups - s.c0.expert_lookups));
        // the rid is free before its DONE is written (5.2): a control line the client sends after it read the DONE
        // cannot be stored for a request that has ended (a client that reuses the rid)
        ch->done_rid(rid);
        emit(tail);
        s.dec.reset();  // frees its restore point (its stats were captured into dst before slot_end)
        s.dec_live.clear();
        s.st_row.clear();
        s.err.clear();
        s.dst        = draft_stats();
        s.finish     = "cancel";
        s.stopped_by = halt::none;
        s.ph         = mslot::ph::free;
        s.rid        = -1;
        s.pending    = -1;
        s.prepared   = false;
        s.fresh      = false;
        s.used       = ++use_clock;
    }

    // A conversation failed: nothing of its state is trusted; its request ends with ERR + DONE
    void slot_error(mslot & s, const std::string & what) {
        if (s.rid < 0) {
            return;
        }
        if (s.ph != mslot::ph::decode) {
            s.prompt_ms = ms_between(s.t0, clk::now());
        }
        s.pending = -1;
        s.fresh   = false;
        s.dec.reset();  // its restore point goes with it; the sequence is dropped below anyway
        s.dst       = draft_stats();
        try {
            s.cv->drop();
        } catch (...) {
        }
        s.err    = what.empty() ? std::string("the request failed") : what;
        s.finish = "cancel";
        slot_end(s);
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

    // The next prompt chunk of a prepared slot: the piece it belongs to (a picture's rows are appended
    // with their own positions), where it starts in the prompt's ids, how much is left to read in all,
    // and this step's length (opt.prefill_chunk, piece-bounded, chunk_cap-bounded when > 0).
    void prompt_chunk_plan(mslot & s, int64_t chunk_cap, const prompt_plan::piece *& pc, int64_t & off,
                           int64_t & total, int64_t & chunk) {
        total = (int64_t) s.r.ids.size() - s.reused;
        off   = s.reused + s.off;  // the id index the next input is
        pc    = nullptr;
        for (const prompt_plan::piece & p : s.plan.pieces) {
            if (off >= p.at && off < p.at + p.n) {
                pc = &p;
                break;
            }
        }
        if (pc == nullptr) {
            throw error(strf("serve: the prompt's plan does not cover input %lld", (long long) off));
        }
        chunk = std::min<int64_t>(std::max<int64_t>(1, opt.prefill_chunk),
                                  std::min(total - s.off, pc->at + pc->n - off));
        if (chunk_cap > 0) {
            chunk = std::max<int64_t>(1, std::min(chunk, chunk_cap));
        }
    }

    // One prompt step: the next chunk of ids, a PP line, and on the last one the row the first token is picked from.
    // chunk_cap > 0 caps this step's chunk below opt.prefill_chunk (budgeted scheduling); 0 is the legacy chunk.
    // Returns the prompt tokens appended this step (0 when the slot was halted before appending).
    int64_t prompt_step(mslot & s, int64_t chunk_cap = 0) {
        const halt h = halted_rid(s.rid);
        if (h != halt::none) {
            s.stopped_by = h;
            s.finish     = "cancel";
            slot_end(s);
            return 0;
        }
        if (!s.prepared) {
            // the steering setting the conversation is read with: a change starts it over (as in the single path)
            s.cv->set_steer((s.cvec_on ? 1u : 0u) | (s.ablate_on ? 2u : 0u));
            s.reused   = s.cv->prepare(s.r.ids, s.r.marks, s.snap_at, opt.no_reuse || s.r.cold, s.plan.pictures);
            if (sched_rp_min_prompt > 0 && s.n < sched_rp_min_prompt) { s.snap_at.clear(); }
            s.prepared = true;
        }
        const prompt_plan::piece * pc = nullptr;
        int64_t                    off = 0, total = 0, chunk = 0;
        prompt_chunk_plan(s, chunk_cap, pc, off, total, chunk);
        append_options ao;
        ao.logits     = logits_mode::last;
        ao.logits_out = &s.logits;
        ao.chunk      = chunk;
        ao.cvec       = s.cvec_on;
        ao.ablate     = s.ablate_on;
        const int64_t skip = off - pc->at;
        seq_input     pin;
        pin.n = chunk;
        if (pc->tokens) {
            pin.tokens = pc->tokens + skip;
            pin.pos    = pc->pos ? pc->pos + skip : nullptr;
        } else {
            pin.embd = pc->embd + skip * (int64_t) be.info().n_embd;
            pin.pos  = pc->pos ? pc->pos + 4 * skip : nullptr;
        }
        snaps_between(s.snap_at, off, off + chunk, ao.snap_at);
        s.logits.clear();
        const append_result ar = be.append(s.cv->seq(), pin, ao);
        s.cv->read(s.r.ids, off, ar.n_done, ar.snaps);
        s.off += ar.n_done;
        s.read      = s.off;
        s.prompt_ms = ms_between(s.t0, clk::now());
        emit(strf("PP %lld %lld %lld %s %s %lld\n", (long long) s.rid, (long long) (s.reused + s.off),
                  (long long) s.n, num(s.prompt_ms, 1).c_str(),
                  num(s.prompt_ms > 0.0 ? (double) s.off * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                  (long long) s.reused));
        if (s.off < total) {
            return ar.n_done;  // the rest at its next turn: another conversation's step in between
        }
        s.read  = s.off;
        s.t_dec = clk::now();
        if (s.logits.size() != n_vocab) {
            throw error(strf("the backend gave %zu logits for a vocabulary of %u", s.logits.size(), n_vocab));
        }
        if (!finite_row_of(s.logits)) {
            const int64_t n = s.n;
            s.cv->drop();
            throw error(strf("non-finite logits (NaN or infinity) after the prompt's %lld tokens: the "
                             "conversation's state was dropped", (long long) n));
        }
        s.smp->accept(s.r.ids.data(), s.r.ids.size());
        s.ph    = mslot::ph::decode;
        s.fresh = true;
        return ar.n_done;
    }

    // One decode step: a token picked from the row, its T (and LP, STAT), then the end checks; else it is held for the
    // batched step (every conversation's token appended in one call)
    // The next token from the row's most likely ones: the backend checked that the request's cut lies inside them.
    static int32_t nucleus_token(mslot & s) {
        int32_t    tok = -1;
        const bool got = s.smp->sample_nucleus(s.nuc, tok);
        s.nuc.ok       = false;
        return got ? tok : -1;
    }

    void decode_step(mslot & s, bool pre_sampled = false, bool pre_finite = true, int32_t pre_tok = -1) {
        s.fresh = false;
        const bool have_nuc = !pre_sampled && s.nuc.ok;  // finite, checked where it was made
        if (!pre_sampled && !have_nuc && s.logits.size() != n_vocab) {
            throw error(strf("the backend gave %zu logits for a vocabulary of %u", s.logits.size(), n_vocab));
        }
        if (!(pre_sampled ? pre_finite : have_nuc || finite_row_of(s.logits))) {
            const int64_t at = (int64_t) s.cv->live().size();
            s.cv->drop();
            throw error(strf("non-finite logits (NaN or infinity) at position %lld: the conversation's state was "
                             "dropped", (long long) at));
        }
        const bool wrap = ch->wrap_of(s.rid);
        int32_t    tok  = -1;
        bool       forced = false;
        if (s.think_open && ((s.r.think_budget >= 0 && s.n_gen >= s.r.think_budget) || wrap)) {
            tok    = s.r.think_end;  // the budget is spent, or WRAP: close the reasoning now (6.2)
            forced = true;
        } else {
            if (!pre_sampled && s.st_on) {
                starts_mask(s);
            }
            tok = pre_sampled ? pre_tok
                  : have_nuc  ? nucleus_token(s)
                              : s.smp->sample(s.logits.data(), s.want_lp ? &s.lp : nullptr);
            if (tok < 0) {
                throw error("every token is banned (logit_bias): nothing can be written");
            }
        }
        if (forced && s.want_lp) {
            s.smp->logprobs(s.logits.data(), tok, s.lp);
        }
        s.nuc.ok = false;  // a forced token leaves the row unused
        s.smp->accept(tok);
        if (s.st_on) {
            s.st_written.push_back(tok);
        }
        ++s.n_gen;
        if (tok == s.r.think_end || (s.r.think_also >= 0 && tok == s.r.think_also)) {
            s.think_open = false;  // (6.2: think_end_also ends the reasoning, and its budget, too)
        }
        std::string b = strf("T %lld %d\n", (long long) s.rid, tok);
        if (s.want_lp) {
            b += lp_text(s, tok);
        }
        if (opt.stat_every > 0 && s.n_gen % opt.stat_every == 0) {
            const double ms = ms_between(s.t_dec, clk::now());
            backend_counters prev_c = s.c0;
            int64_t          prev_g = 0;
            b += strf("STAT tok_s=%s ms_tok=%s", num(ms > 0.0 ? (double) s.n_gen * 1000.0 / ms : 0.0, 2).c_str(),
                      num(ms / (double) s.n_gen, 3).c_str()) +
                 tier_stat(prev_c, prev_g, s.n_gen, s.c0) + kv_stat() + "\n";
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

    // starts= (3.2) over a row the decode loop hands us (its own, not s.logits): the single path's starts_mask
    // rule, into this slot's st_row
    const float * starts_mask_row(mslot & s, const float * row) {
        const size_t n = s.st_written.size();
        s.st_keep.clear();
        for (const std::vector<int32_t> & q : s.r.starts) {
            if (q.size() < n || !std::equal(s.st_written.begin(), s.st_written.end(), q.begin())) {
                continue;
            }
            if (q.size() == n) {
                s.st_on = false;
                return row;
            }
            s.st_keep.emplace_back(q[n], row[(size_t) q[n]]);
        }
        if (s.st_keep.empty()) {
            s.st_on = false;
            return row;
        }
        s.st_row.assign(n_vocab, -std::numeric_limits<float>::infinity());
        for (const auto & k : s.st_keep) {
            s.st_row[(size_t) k.first] = k.second;
        }
        return s.st_row.data();
    }

    // Whether this slot decodes through its own spec_decoder this request: parallel drafting opted in
    // (MAYA_NC_PAR_DRAFT=1), drafting on for the request, and no picture in the prompt (a picture's rows are not
    // ids, so the lookup's history and the batched positions stay the plain path's). Anything else keeps the
    // 1-token step_batch path exactly as before.
    bool par_dec_eligible(const mslot & s) const {
        return par_draft_on(opt) && s.r.draft.on() && !s.plan.has_pictures();
    }

    // One parallel-drafting step: one round of this slot's own spec_decoder (nc_draft.h) on its own sequence --
    // lookup (and MTP, when the backend has a head) propose drafts that its verify-window append checks, with the
    // same token law as the single-stream loop. No other slot is touched: the appends are per-sequence, on this
    // one worker thread, so there is no cross-slot interference. The first step builds the decoder on the prompt's
    // last row (s.logits, as prompt_step left it) and writes the first token.
    void par_draft_step(mslot & s) {
        s.fresh = false;
        if (!s.dec) {
            s.dec_live = s.cv->live();
            s.stat_base = be.counters();
            s.stat_prev = s.stat_base;
            s.stat_gen0 = 0;
            s.stat_gen_cur = 0;
            decode_setup ds;
            ds.be                  = &be;
            ds.seq                 = s.cv->seq();
            ds.policy              = &dpol;  // one worker thread: the shared policy's updates stay race-free
            ds.draft               = s.r.draft;
            ds.live                = &s.dec_live;
            ds.first_pos           = s.plan.next_pos;
            ds.stat_every          = opt.stat_every;
            ds.tag                 = strf("%lld ", (long long) s.rid);
            ds.want_lp             = s.want_lp;
            ds.cvec                = s.cvec_on;
            ds.ablate              = s.ablate_on;
            ds.allow_verify_window = be.info().step_rows > 0 ||
                                     (std::getenv("MAYA_NC_BATCH_MTP") != nullptr &&
                                      std::strcmp(std::getenv("MAYA_NC_BATCH_MTP"), "0") == 0);
            ds.max_new             = s.r.max_new;
            ds.prompt              = s.r.ids.data();
            ds.n_prompt            = s.r.ids.size();
            ds.end_mask            = s.end_mask.data();
            ds.smp                 = s.smp.get();
            ds.think_budget        = s.r.think_budget;
            ds.think_end           = s.r.think_end;
            ds.think_also          = s.r.think_also;
            ds.emit                = [&](const std::string & x) { emit(x); };
            ds.halted       = [&]() { return halted_rid(s.rid) != halt::none || out_broken ? 1 : 0; };
            ds.wrap         = [&]() { return ch->wrap_of(s.rid); };
            if (s.st_on) {
                ds.shape = [&](const float * row) -> const float * { return starts_mask_row(s, row); };
            }
            ds.wrote = [&](int32_t tok) {
                ++s.stat_gen_cur;
                if (s.st_on) {
                    s.st_written.push_back(tok);
                }
            };
            ds.stat_extra = [&]() { return tier_stat(s.stat_prev, s.stat_gen0, s.stat_gen_cur, s.stat_base) + kv_stat(); };
            ds.sync_every = opt.snapshot_written;
            ds.held       = [&](const std::vector<int32_t> & now) {
                for (size_t i = s.cv->live().size(); i < now.size(); ++i) {
                    s.cv->written(now[i]);
                }
            };
            s.dec.reset(new spec_decoder(ds));
            s.dec->begin(s.logits.data());
        } else if (!s.dec->done()) {
            s.dec->round();
        }
        s.n_gen = s.dec->generated();
        if (s.dec->done()) {
            s.dec->settle();
            s.dst = s.dec->stats();
            if (s.dec->halt_code() != 0) {
                s.stopped_by = halted_rid(s.rid);
                s.finish     = "cancel";
            } else {
                s.finish = s.dec->finish_word();
            }
            slot_end(s);  // resets the decoder and its figures for the slot's next request
        }
    }

    // Cross-slot batched prefill (MAYA_NC_BATCH_PREFILL, default on): pack the pending prompt spans of
    // several prompting slots into ONE backend pass (backend::step_prefill_batch: the weights are read
    // once for the whole packed batch) instead of one full prefill chunk per slot in turn. Spans are
    // allocated in slot order from `start` (the budgeted round-robin cursor, or 0), capped per slot by
    // per_slot_cap, in total by `budget` prompt tokens and by the backend's packed-row cap. A span is
    // packed only when the backend can reproduce append() exactly for it: a plain token piece at
    // contiguous positions (no picture rows, no explicit M-RoPE positions) with no restore point inside
    // the chunk; anything else (and a lone packed candidate) keeps the serial prompt_step, unchanged.
    // Each packed span appends to its own slot's sequence only: its K/V entries and recurrent state are
    // that slot's, at its positions, and only a span finishing its prompt asks for logits. Post-step
    // bookkeeping (cv->read, the PP line, the finish checks) is prompt_step's own, per slot. Returns
    // false when fewer than two spans pack, leaving the whole phase to the serial path below.
    bool batched_prompt_phase(int64_t budget, int64_t per_slot_cap, size_t start, size_t & last_served) {
        struct cand {
            mslot *         s        = nullptr;
            int32_t         seq      = -1;
            const int32_t * tokens   = nullptr;  // the piece's ids for this span (prompt_step's pointer)
            int64_t         off      = 0;  // prompt id index of the span's first token
            int64_t         chunk    = 0;  // tokens in the span
            int64_t         total    = 0;  // prompt tokens still to read when the phase started
            int64_t         rem      = 0;  // remaining tokens for SRPT ordering
            bool            finish   = false;  // the span ends the prompt (logits wanted)
            bool            snap_end = false;  // take a restore point at the end of this span
            bool            tail_one = false;  // penultimate snap: finish the final 1 token right after rp_take
            int64_t         cap      = 0;  // serial_chunk cap for slots that keep prompt_step this phase
            size_t          idx      = 0;
            size_t          order    = 0;  // round-robin order for tie-breaking
        };
        const size_t n         = slots.size();
        const int64_t rows_cap = be.prefill_batch_rows();
        if (rows_cap <= 0 || n == 0) {
            return false;
        }
        std::vector<cand>  cands;
        std::vector<cand>  packed;
        std::vector<cand>  serial;
        int64_t            rows_left   = rows_cap;
        int64_t            budget_left = budget;
        for (size_t k = 0; k < n; ++k) {
            const size_t idx = (start + k) % n;
            mslot &      s   = *slots[idx];
            if (s.rid < 0 || s.ph != mslot::ph::prompt) {
                continue;
            }
            cand c;
            c.s     = &s;
            c.idx   = idx;
            c.order = k;
            c.cap   = per_slot_cap;
            try {
                const halt h = halted_rid(s.rid);
                if (h != halt::none) {
                    s.stopped_by = h;
                    s.finish     = "cancel";
                    slot_end(s);
                    continue;
                }
                if (!s.prepared) {
                    s.cv->set_steer((s.cvec_on ? 1u : 0u) | (s.ablate_on ? 2u : 0u));
                    s.reused   = s.cv->prepare(s.r.ids, s.r.marks, s.snap_at, opt.no_reuse || s.r.cold, s.plan.pictures);
                    if (sched_rp_min_prompt > 0 && s.n < sched_rp_min_prompt) { s.snap_at.clear(); }
                    s.prepared = true;
                }
                const prompt_plan::piece * pc = nullptr;
                int64_t                    off = 0, total = 0, chunk = 0;
                prompt_chunk_plan(s, per_slot_cap, pc, off, total, chunk);
                c.off   = off;
                c.total = total;
                c.rem   = total - s.off;
                if (pc->tokens == nullptr || pc->pos != nullptr) {
                    if (budget_left > 0) {
                        c.chunk            = chunk;
                        const int64_t take = std::min(budget_left, c.chunk);
                        budget_left       -= take;
                        c.cap              = take;
                        serial.push_back(c);
                    }
                    continue;
                }
                // Trim at the first restore point in (off, off + chunk] so packed spans preserve exact
                // prefix-cache snapshots via rp_take() immediately after step_prefill_batch().
                std::vector<int64_t> snaps;
                snaps_between(s.snap_at, off, off + chunk, snaps);
                if (!snaps.empty()) {
                    const int64_t snap_chunk = snaps[0] - off;
                    if (snap_chunk <= 0) {
                        if (budget_left > 0) {
                            c.chunk            = chunk;
                            const int64_t take = std::min(budget_left, c.chunk);
                            budget_left       -= take;
                            c.cap              = take;
                            serial.push_back(c);
                        }
                        continue;
                    }
                    chunk      = snap_chunk;
                    c.snap_end = true;
                }
                c.seq    = s.cv->seq();
                c.tokens = pc->tokens + (off - pc->at);
                c.chunk  = chunk;
                cands.push_back(c);
            } catch (const std::exception & e) {
                slot_error(s, e.what());
            } catch (...) {
                slot_error(s, "the request failed");
            }
        }
        if (sched_srpt && cands.size() >= 2) {
            std::stable_sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
                if (a.rem != b.rem) { return a.rem < b.rem; }
                return a.order < b.order;
            });
        }
        for (cand & c : cands) {
            int64_t chunk = std::min(c.chunk, rows_left);
            if (budget_left < chunk) {
                chunk = std::max<int64_t>(0, budget_left);
            }
            if (chunk <= 0) {
                continue;  // no packed room left this phase: the slot waits for the next round
            }
            if (chunk < c.chunk) {
                c.snap_end = false;  // stopped before the restore point; it will be hit next round
            }
            c.chunk      = chunk;
            c.finish     = (c.s->off + chunk >= c.total);
            c.tail_one   = (!c.finish && c.snap_end && c.total <= 512 && (c.s->off + chunk + 1 == c.total));
            c.cap        = chunk;
            rows_left   -= chunk;
            budget_left -= chunk;
            packed.push_back(c);
        }
        if (packed.size() < 2) {
            return false;  // a lone span gains nothing packed: the serial path runs the phase exactly as before
        }
        std::vector<prefill_span_input> spans;
        spans.reserve(packed.size());
        for (const cand & c : packed) {
            prefill_span_input sp;
            sp.seq         = c.seq;
            sp.tokens      = c.tokens;
            sp.n           = c.chunk;
            sp.want_logits = c.finish;
            sp.logits_out  = c.finish ? &c.s->logits : nullptr;
            sp.cvec        = c.s->cvec_on;
            sp.ablate      = c.s->ablate_on;
            if (c.finish) {
                c.s->logits.clear();
            }
            spans.push_back(sp);
        }
        wd_req.store(packed[0].s->rid);
        std::string why;
        try {
            be.step_prefill_batch(spans);
        } catch (const std::exception & e) {
            why = e.what();
        } catch (...) {
            why = "the batched prefill failed";
        }
        if (!why.empty()) {
            for (const cand & c : packed) {
                slot_error(*c.s, why);  // the sequences it worked on are unknown: cleared
            }
        } else {
            std::vector<cand> tails;
            for (const cand & c : packed) {
                mslot & s = *c.s;
                try {
                    std::vector<restore_point> rps;
                    if (c.snap_end) {
                        rps.push_back(be.rp_take(c.seq));
                    }
                    s.cv->read(s.r.ids, c.off, c.chunk, rps);
                    s.off += c.chunk;
                    s.read      = s.off;
                    s.prompt_ms = ms_between(s.t0, clk::now());
                    emit(strf("PP %lld %lld %lld %s %s %lld\n", (long long) s.rid, (long long) (s.reused + s.off),
                              (long long) s.n, num(s.prompt_ms, 1).c_str(),
                              num(s.prompt_ms > 0.0 ? (double) s.off * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                              (long long) s.reused));
                    if (c.tail_one) {
                        cand tc;
                        tc.s      = &s;
                        tc.seq    = c.seq;
                        tc.tokens = c.tokens + c.chunk;
                        tc.off    = c.off + c.chunk;
                        tc.chunk  = 1;
                        tc.total  = c.total;
                        tc.finish = true;
                        tc.idx    = c.idx;
                        tails.push_back(tc);
                        continue;
                    }
                    if (!c.finish) {
                        continue;
                    }
                    s.t_dec = clk::now();
                    if (s.logits.size() != n_vocab) {
                        throw error(strf("the backend gave %zu logits for a vocabulary of %u", s.logits.size(), n_vocab));
                    }
                    if (!finite_row_of(s.logits)) {
                        s.cv->drop();
                        throw error(strf("non-finite logits (NaN or infinity) after the prompt's %lld tokens: the "
                                         "conversation's state was dropped",
                                         (long long) s.n));
                    }
                    s.smp->accept(s.r.ids.data(), s.r.ids.size());
                    s.ph    = mslot::ph::decode;
                    s.fresh = true;
                } catch (const std::exception & e) {
                    slot_error(s, e.what());
                } catch (...) {
                    slot_error(s, "the request failed");
                }
            }
            // Immediately run the 1-token tails left behind by penultimate (n - 1) snapshots in one tiny packed pass
            // so writers hit decode in the same round without waiting for a decode burst.
            if (!tails.empty()) {
                std::vector<prefill_span_input> tspans;
                tspans.reserve(tails.size());
                for (const cand & c : tails) {
                    prefill_span_input sp;
                    sp.seq         = c.seq;
                    sp.tokens      = c.tokens;
                    sp.n           = 1;
                    sp.want_logits = true;
                    sp.logits_out  = &c.s->logits;
                    sp.cvec        = c.s->cvec_on;
                    sp.ablate      = c.s->ablate_on;
                    c.s->logits.clear();
                    tspans.push_back(sp);
                }
                std::string twhy;
                try {
                    be.step_prefill_batch(tspans);
                } catch (const std::exception & e) {
                    twhy = e.what();
                } catch (...) {
                    twhy = "the batched prefill tail failed";
                }
                if (!twhy.empty()) {
                    for (const cand & c : tails) { slot_error(*c.s, twhy); }
                } else {
                    for (const cand & c : tails) {
                        mslot & s = *c.s;
                        try {
                            s.cv->read(s.r.ids, c.off, 1, {});
                            s.off += 1;
                            s.read      = s.off;
                            s.prompt_ms = ms_between(s.t0, clk::now());
                            emit(strf("PP %lld %lld %lld %s %s %lld\n", (long long) s.rid, (long long) (s.reused + s.off),
                                      (long long) s.n, num(s.prompt_ms, 1).c_str(),
                                      num(s.prompt_ms > 0.0 ? (double) s.off * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                                      (long long) s.reused));
                            s.t_dec = clk::now();
                            if (s.logits.size() != n_vocab) {
                                throw error(strf("the backend gave %zu logits for a vocabulary of %u", s.logits.size(), n_vocab));
                            }
                            if (!finite_row_of(s.logits)) {
                                s.cv->drop();
                                throw error(strf("non-finite logits (NaN or infinity) after the prompt's %lld tokens: the "
                                                 "conversation's state was dropped",
                                                 (long long) s.n));
                            }
                            s.smp->accept(s.r.ids.data(), s.r.ids.size());
                            s.ph    = mslot::ph::decode;
                            s.fresh = true;
                        } catch (const std::exception & e) {
                            slot_error(s, e.what());
                        } catch (...) {
                            slot_error(s, "the request failed");
                        }
                    }
                }
            }
        }
        last_served = packed.back().idx;
        for (const cand & c : serial) {
            if (c.chunk <= 0 || c.s->rid < 0) {
                continue;
            }
            last_served = c.idx;
            run_step(*c.s, [&] { (void) prompt_step(*c.s, c.cap); });
        }
        return true;
    }

    // The prompt phase of a turn. Legacy (no budget, no mixed chunk): one full prefill_chunk per
    // prompting slot, in slot order - zero behavior change. Budgeted (MAYA_NC_PREFILL_BUDGET /
    // MAYA_NC_MIXED_CHUNK): at most sched_prefill_budget prompt tokens in total this phase, each
    // chunk additionally capped to sched_mixed_chunk while any slot is decoding, starting after the
    // slot served last round (sched_cursor) so a long prompt never starves the ones behind it.
    // run_step keeps wd_req on the rid actually executing; stop/cancel is still prompt_step's first check.
    // Cross-slot batched prefill (batched_prompt_phase, default on) runs first when the backend packs
    // spans; it honours the same budget/caps/cursor and falls back to the serial phase below otherwise.
    void multi_prompt_phase() {
        const size_t n = slots.size();
        if (n == 0) {
            return;
        }
        bool any_decode = false;
        for (auto & sp : slots) {
            any_decode = any_decode || (sp->rid >= 0 && sp->ph == mslot::ph::decode);
        }
        // Cross-slot batched prefill first (default on): one packed backend pass for the pending prompt
        // spans, honouring the same prefill budget / mixed cap / round-robin cursor as the serial phases
        // below. Fewer than two packable spans (or the env gate off) leaves the phase exactly as before.
        if (batch_prefill_on && be.prefill_batch_rows() > 0) {
            const bool    budgeted    = sched_prefill_budget > 0 || sched_mixed_chunk > 0;
            const int64_t budget      = sched_prefill_budget > 0 ? sched_prefill_budget : INT64_MAX;
            const int64_t per_slot_cap = (any_decode && sched_mixed_chunk > 0) ? sched_mixed_chunk : 0;
            const size_t  start       = budgeted ? sched_cursor % n : 0;
            size_t        last        = start;
            if (batched_prompt_phase(budget, per_slot_cap, start, last)) {
                if (budgeted) {
                    sched_cursor = (last + 1) % n;
                }
                return;
            }
        }
        if (sched_prefill_budget <= 0 && sched_mixed_chunk <= 0) {
            for (auto & sp : slots) {
                mslot & s = *sp;
                if (s.rid >= 0 && s.ph == mslot::ph::prompt) {
                    run_step(s, [&] { (void) prompt_step(s); });
                }
            }
            return;
        }
        int64_t remaining = sched_prefill_budget > 0 ? sched_prefill_budget : INT64_MAX;
        const size_t start = sched_cursor % n;
        size_t       last  = start;
        bool         served = false;
        for (size_t k = 0; k < n && remaining > 0; ++k) {
            const size_t idx = (start + k) % n;
            mslot &      s   = *slots[idx];
            if (s.rid < 0 || s.ph != mslot::ph::prompt) {
                continue;
            }
            int64_t cap = 0;
            if (any_decode && sched_mixed_chunk > 0) {
                cap = sched_mixed_chunk;
            }
            if (sched_prefill_budget > 0) {
                cap = cap > 0 ? std::min(cap, remaining) : remaining;
            }
            int64_t did = 0;
            run_step(s, [&] { did = prompt_step(s, cap); });
            last   = idx;
            served = true;
            if (did > 0) {
                remaining -= std::min(remaining, did);
            }
        }
        if (served) {
            sched_cursor = (last + 1) % n;
        }
    }

    // What a shared decode step takes by its rows (ms, a line fitted to the steps so far, the old ones fading): how
    // many drafts pay depends on how many conversations write, on their length and on the card.
    struct step_cost {
        double n = 0.0, r = 0.0, rr = 0.0, t = 0.0, rt = 0.0;
        uint64_t seen[65] = {};
        double ms(int rows) const {
            const double det = n * rr - r * r;
            double       b   = det > 1e-6 * n * n ? (n * rt - r * t) / det : 0.0;
            if (n < 8.0 || !(b > 0.0)) { b = n > 0.0 ? 0.15 * (t / n) : 0.15; }
            const double a = n > 0.0 ? std::max(0.0, (t - b * r) / n) : 1.0;
            return a + b * (double) rows;
        }
        void add(int rows, double x) {
            if (rows < 1 || rows > 64 || seen[rows]++ == 0) { return; }  // (the first step of a size builds its graph)
            if (n >= 8.0 && x > 4.0 * ms(rows)) { return; }
            constexpr double keep = 0.99;
            n = keep * n + 1.0; r = keep * r + rows; rr = keep * rr + (double) rows * rows;
            t = keep * t + x;   rt = keep * rt + rows * x;
        }
    };
    step_cost cost;

    // MAYA_NC_DRAFT_LOG=1: a line on stderr every 256 shared steps
    struct draft_log {
        uint64_t steps = 0, writers = 0, rows = 0, offered = 0, kept = 0;
        double   ms = 0.0;
    } dlog;

    // Cuts the drafts of the slots in one step to those that pay. A row makes the step longer for every conversation in
    // it, so what counts is each one's own speed: the drafts taken are the ones with the largest sum of the logarithms
    // of the conversations' tokens a second (proportional fairness: a draft goes in when the factor its conversation
    // gains is more than what all of them lose). Alone, that is the fastest step; the more write, the surer a draft
    // has to be.
    void share_drafts(const std::vector<mslot *> & v, int n_plain) {
        const double        writers = (double) (v.size() + (size_t) n_plain);
        std::vector<double> odds(v.size()), gain(v.size()), tokens(v.size(), 1.0);
        std::vector<size_t> take(v.size(), 0), best_take = take;
        for (size_t i = 0; i < v.size(); ++i) { gain[i] = odds[i] = v[i]->dec->drafts() > 0 ? v[i]->dec->draft_odds() : 0.0; }
        int    rows = (int) writers, wins = 0;
        double sum = 0.0, best_sum = 0.015;  // (a gain under 1.5% is not worth a rollback)
        const double t0 = cost.ms(rows);
        while (rows < be.info().step_rows) {
            size_t at = v.size();
            double up = 0.0;
            for (size_t i = 0; i < v.size(); ++i) {
                if (take[i] >= v[i]->dec->drafts() || (take[i] == 0 && wins >= be.info().verify_window)) { continue; }
                const double x = std::log1p(gain[i] / tokens[i]);
                if (x > up) { up = x; at = i; }
            }
            if (at == v.size()) { break; }
            sum += up;
            tokens[at] += gain[at];
            gain[at] *= odds[at];
            wins += take[at]++ == 0;
            ++rows;
            const double net = sum - writers * std::log(cost.ms(rows) / t0);
            if (net > best_sum) { best_sum = net; best_take = take; }
        }
        for (size_t i = 0; i < v.size(); ++i) { v[i]->dec->keep_drafts(best_take[i]); }
    }

    // After a drafting slot's round: its count, and its end.
    void par_draft_after(mslot & s) {
        s.n_gen = s.dec->generated();
        if (!s.dec->done()) { return; }
        s.dec->settle();
        s.dst = s.dec->stats();
        if (s.dec->halt_code() != 0) {
            s.stopped_by = halted_rid(s.rid);
            s.finish     = "cancel";
        } else {
            s.finish = s.dec->finish_word();
        }
        slot_end(s);
    }

    // The decode phase of a turn: the held tokens in one batched step, then a token each. The batch
    // is never split - only prefill is sliced (see multi_prompt_phase). wd_req names the batch's
    // first owner during step_batch, then each fresh slot as its token is picked.
    void multi_decode_phase() {
        // Parallel drafting (opt-in via MAYA_NC_PAR_DRAFT=1): when >= 2 slots are ready in decode,
        // batch their spec_decoder::prepare() verification spans into ONE backend::step_prefill_batch
        // pass (shared weight reads across all slots) before calling finish() per slot.
        std::vector<mslot *> draft_ready;
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid >= 0 && s.ph == mslot::ph::decode && (s.dec || par_dec_eligible(s))) {
                draft_ready.push_back(&s);
            }
        }
        static const bool batch_mtp_on = (std::getenv("MAYA_NC_BATCH_MTP") == nullptr ||
                                          std::strcmp(std::getenv("MAYA_NC_BATCH_MTP"), "0") != 0);
        // A backend that takes drafts in its batched step (backend_info::step_rows): all slots, drafting or not, in one.
        const bool shared = be.info().step_rows > 0;
        std::vector<mslot *> drafting;
        if (shared) {
            for (mslot * sp : draft_ready) {
                mslot & s = *sp;
                if (!s.dec) {
                    run_step(s, [&] { par_draft_step(s); });  // the prompt's row: the first token
                    continue;
                }
                bool ok = false;
                run_step(s, [&] { (void) s.dec->prepare_shared(); ok = true; });
                if (ok) { drafting.push_back(&s); }
            }
        } else if (batch_mtp_on && draft_ready.size() >= 2) {
            std::vector<mslot *>            batch_slots;
            std::vector<prefill_span_input> spans;
            batch_slots.reserve(draft_ready.size());
            spans.reserve(draft_ready.size());
            for (mslot * sp : draft_ready) {
                mslot & s = *sp;
                if (!s.dec) {
                    run_step(s, [&] { par_draft_step(s); });
                    continue;
                }
                if (s.dec->done()) { continue; }
                bool ok = false;
                run_step(s, [&] {
                    const spec_decoder::plan & pl = s.dec->prepare();
                    if (!pl.input.empty()) {
                        prefill_span_input psi;
                        psi.seq         = s.cv->seq();
                        psi.tokens      = pl.input.data();
                        psi.n           = (int64_t) pl.input.size();
                        psi.logits_out  = &s.logits;
                        psi.want_logits = true;
                        psi.all_logits  = (pl.logits == logits_mode::all);
                        psi.cvec        = s.cvec_on;
                        psi.ablate      = s.ablate_on;
                        spans.push_back(psi);
                        batch_slots.push_back(&s);
                    }
                    ok = true;
                });
                (void) ok;
            }
            if (!spans.empty()) {
                try {
                    be.step_prefill_batch(spans);
                } catch (const std::exception & e) {
                    for (mslot * sp : batch_slots) { slot_error(*sp, e.what()); }
                    batch_slots.clear();
                } catch (...) {
                    for (mslot * sp : batch_slots) { slot_error(*sp, "unknown error"); }
                    batch_slots.clear();
                }
                for (mslot * sp : batch_slots) {
                    mslot & s = *sp;
                    if (s.rid < 0 || !s.dec) { continue; }
                    run_step(s, [&] {
                        s.dec->finish(s.logits);
                        par_draft_after(s);
                    });
                }
            }
        } else {
            for (mslot * sp : draft_ready) {
                run_step(*sp, [&] { par_draft_step(*sp); });
            }
        }
        std::vector<step_input> items;
        std::vector<mslot *>    owners;
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid >= 0 && s.ph == mslot::ph::decode && s.pending >= 0 && !s.dec) {
                int32_t seq_id = -1;
                try {
                    seq_id = s.cv->seq();
                } catch (const std::exception & e) {
                    slot_error(s, e.what());
                    continue;
                } catch (...) {
                    slot_error(s, "could not acquire conversation sequence");
                    continue;
                }
                step_input si;
                si.seq        = seq_id;
                si.token      = s.pending;
                si.logits_out = &s.logits;
                s.pre_argmax  = -1;
                s.nuc.ok      = false;
                const bool pure_greedy = (s.r.sp.temperature <= 0.0f && !s.want_lp && !s.st_on &&
                                          s.r.sp.logit_bias.empty() && s.r.sp.repeat_penalty == 1.0f &&
                                          s.r.sp.frequency_penalty == 0.0f && s.r.sp.presence_penalty == 0.0f);
                if (pure_greedy) {
                    si.argmax_out = &s.pre_argmax;
                } else if (step_nucleus_on() && !s.want_lp && !s.st_on && s.smp->nucleus_eligible()) {
                    si.nucleus_out   = &s.nuc;
                    si.nucleus_top_k = s.r.sp.top_k;
                    si.nucleus_top_p = s.r.sp.top_p;
                    si.nucleus_min_p = s.r.sp.min_p;
                }
                si.cvec       = s.cvec_on;  // each conversation with its own setting (a batch may mix them)
                si.ablate     = s.ablate_on;
                items.push_back(si);
                owners.push_back(&s);
            }
        }
        if (!drafting.empty()) {
            share_drafts(drafting, (int) owners.size());
            for (mslot * sp : drafting) {
                mslot &    s  = *sp;
                const auto & in = s.dec->plan_now().input;
                s.dec_nucs.clear();
                s.dec_ids.clear();
                step_input si;
                si.seq        = -1;
                run_step(s, [&] { si.seq = s.cv->seq(); });
                if (si.seq < 0 || !s.dec) { continue; }
                si.token      = in[0];
                si.more       = in.data() + 1;
                si.n_more     = (int32_t) in.size() - 1;
                si.n_done     = &s.dec_rows;
                si.logits_out = &s.logits;
                si.cvec       = s.cvec_on;
                si.ablate     = s.ablate_on;
                if (s.dec->reads_argmax()) {
                    s.dec_ids.assign(in.size(), -1);
                    si.argmax_out = s.dec_ids.data();
                } else if (step_nucleus_on() && s.dec->reads_nucleus()) {
                    s.dec_nucs.resize(in.size());
                    for (top_nucleus & x : s.dec_nucs) { x.ok = false; }
                    si.nucleus_out   = s.dec_nucs.data();
                    si.nucleus_top_k = s.r.sp.top_k;
                    si.nucleus_top_p = s.r.sp.top_p;
                    si.nucleus_min_p = s.r.sp.min_p;
                }
                items.push_back(si);
                owners.push_back(&s);
            }
        }
        if (!items.empty()) {
            wd_req.store(owners[0]->rid);
            std::string why;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                be.step_batch(items);
            } catch (const std::exception & e) {
                why = e.what();
            } catch (...) {
                why = "the batched step failed";
            }
            if (!why.empty()) {
                for (mslot * s : owners) {
                    slot_error(*s, why);  // the sequences it worked on are unknown: cleared
                }
            } else {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int          rows = 0;
                for (const step_input & si : items) { rows += si.n_done != nullptr ? *si.n_done : 1; }
                if (shared) {
                    cost.add(rows, ms);
                    static const bool log = env_sched_flag("MAYA_NC_DRAFT_LOG");
                    dlog.writers += items.size();
                    dlog.rows += (uint64_t) rows;
                    dlog.ms += ms;
                    if (++dlog.steps == 256) {
                        if (log) {
                            std::fprintf(stderr, "drafts: 256 steps, %.1f writers, %.1f rows, %.1f ms a step; %llu of %llu stood; "
                                                 "a step of 1/4/8/16 rows: %.1f/%.1f/%.1f/%.1f ms\n",
                                         (double) dlog.writers / 256.0, (double) dlog.rows / 256.0, dlog.ms / 256.0,
                                         (unsigned long long) dlog.kept, (unsigned long long) dlog.offered, cost.ms(1),
                                         cost.ms(4), cost.ms(8), cost.ms(16));
                        }
                        dlog = draft_log();
                    }
                }
                for (size_t i = 0; i < items.size(); ++i) {
                    mslot & s = *owners[i];
                    if (s.dec) {
                        const size_t n = (size_t) s.dec_rows;
                        s.dec_nucs.resize(std::min(n, s.dec_nucs.size()));
                        s.dec_ids.resize(std::min(n, s.dec_ids.size()));
                        for (const top_nucleus & x : s.dec_nucs) { if (!x.ok) { s.dec_nucs.clear(); break; } }
                        for (int32_t x : s.dec_ids) { if (x == -1) { s.dec_ids.clear(); break; } }  // (-2: not finite)
                        run_step(s, [&] {
                            const uint64_t k0 = s.dec->stats().kept_all();
                            s.dec->finish_shared(n, s.dec_ids, s.dec_nucs, s.logits, ms);
                            dlog.offered += n - 1;
                            dlog.kept += s.dec->stats().kept_all() - k0;
                            par_draft_after(s);
                        });
                        continue;
                    }
                    try {
                        s.cv->written(s.pending);  // the token is in the sequence now
                    } catch (const std::exception & e) {
                        slot_error(s, e.what());
                        continue;
                    }
                    s.pending = -1;
                    s.fresh   = true;
                }
            }
        }
        std::vector<mslot *> ready_dec;
        bool any_need_cpu = false;
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid >= 0 && s.ph == mslot::ph::decode && s.fresh && !s.dec) {
                ready_dec.push_back(&s);
                if (s.pre_argmax == -1 && !s.nuc.ok) { any_need_cpu = true; }
            }
        }
        if (any_need_cpu && ready_dec.size() >= 2) {
            const size_t nr = ready_dec.size();
            std::vector<uint8_t> pre_ok(nr, 0);
            std::vector<uint8_t> pre_fin(nr, 1);
            std::vector<int32_t> pre_tok(nr, -1);
            std::vector<std::thread> ths;
            ths.reserve(nr > 1 ? nr - 1 : 0);
            auto work = [&](size_t i) {
                mslot & s = *ready_dec[i];
                if (s.pre_argmax != -1) {
                    pre_fin[i] = (s.pre_argmax != -2) ? 1 : 0;
                    pre_tok[i] = s.pre_argmax;
                    pre_ok[i]  = 1;
                    return;
                }
                if (s.nuc.ok) { pre_tok[i] = nucleus_token(s); pre_ok[i] = 1; return; }
                if (s.logits.size() != n_vocab) { return; }
                const bool fin = finite_row_of(s.logits);
                pre_fin[i] = fin ? 1 : 0;
                if (fin) {
                    if (s.st_on) { starts_mask(s); }
                    pre_tok[i] = s.smp->sample(s.logits.data(), s.want_lp ? &s.lp : nullptr);
                }
                pre_ok[i] = 1;
            };
            for (size_t i = 1; i < nr; ++i) {
                ths.emplace_back(work, i);
            }
            work(0);
            for (auto & th : ths) { th.join(); }
            for (size_t i = 0; i < nr; ++i) {
                mslot & s = *ready_dec[i];
                s.pre_argmax = -1;
                run_step(s, [&] { decode_step(s, pre_ok[i] != 0, pre_fin[i] != 0, pre_tok[i]); });
            }
        } else {
            for (mslot * sp : ready_dec) {
                mslot & s = *sp;
                const int32_t am = s.pre_argmax;
                s.pre_argmax = -1;
                if (am != -1) {
                    run_step(s, [&] { decode_step(s, true, am != -2, am); });
                } else {
                    run_step(s, [&] { decode_step(s); });
                }
            }
        }
    }

    // A turn: legacy is a prompt chunk each, then the held tokens in one batched step, then a token
    // each. With MAYA_NC_DECODE_FIRST the decode phase runs first, so decoding slots advance one
    // token per round regardless of how much prompt work the budget admits behind them; a slot that
    // finishes its prompt in this round's prompt phase emits its first token next round.
    void multi_round() {
        if (sched_decode_first) {
            bool any_prompt = false;
            bool any_writer_dec = false;
            for (auto & sp : slots) {
                if (sp->rid < 0) { continue; }
                if (sp->ph == mslot::ph::prompt) { any_prompt = true; }
                if (sp->ph == mslot::ph::decode &&
                    (sched_burst_max_pp <= 0 || sp->n <= sched_burst_max_pp)) {
                    any_writer_dec = true;
                }
            }
            int64_t burst = (any_prompt && sched_mixed_burst > 0) ? sched_mixed_burst : sched_decode_burst;
            if (any_prompt && !any_writer_dec && sched_burst_max_pp > 0) {
                burst = 1;  // do not let long-prompt readers burst solo while other prompts wait
            }
            for (int64_t b = 0; b < burst; ++b) {
                bool any_dec = false;
                for (auto & sp : slots) {
                    if (sp->rid >= 0 && sp->ph == mslot::ph::decode) { any_dec = true; break; }
                }
                if (!any_dec) { break; }
                multi_decode_phase();
            }
            multi_prompt_phase();
        } else {
            multi_prompt_phase();
            multi_decode_phase();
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

    void multi_gen(const std::string & line, int64_t rid) {
        gen_req            tmp;
        std::vector<field> fs;
        std::string        why = parse_gen(line, n_vocab, opt.logprobs_max, opt.draft, fs, tmp);
        tmp.draft.mtp    = tmp.draft.mtp && opt.draft.mtp;  // (a request turns a source off, never on; the
        tmp.draft.lookup = tmp.draft.lookup && opt.draft.lookup;  // single path's rule)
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
            say("nemochonk serve: refused a request: " + msg);
            emit("ERR " + msg + "\n");
            return;
        }
        if (slot_of(rid) != nullptr) {
            const std::string msg = strf("request %lld is already running", (long long) rid);
            say("nemochonk serve: refused a request: " + msg);
            emit(strf("ERR %lld %s\n", (long long) rid, msg.c_str()));
            return;
        }
        if (tmp.slot >= n_par) {
            refuse_rid(rid, strf("slot=%d: this engine has %d conversations (0..%d)", (int) tmp.slot, n_par, n_par - 1),
                       tmp.n_ids);
            return;
        }
        mslot * sp = slot_for(tmp.ids, tmp.slot);
        if (sp == nullptr) {
            refuse_rid(rid, tmp.slot >= 0 ? strf("conversation state %d is busy", (int) tmp.slot)
                                          : strf("all %d conversation states are busy", n_par), tmp.n_ids);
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
                s.nuc.ok = false;
            } catch (const std::exception & e) {
                why = e.what();
            }
        }
        if (!why.empty()) {
            refuse_rid(rid, why, tmp.n_ids);
            return;
        }
        s.rid      = rid;
        s.r        = std::move(tmp);
        const clk::time_point admit_t0 = clk::now();
        // the prompt's layout (3.3): a picture is read by the tower here, before the slot is taken
        s.plan          = prompt_plan();
        bool plan_cancelled = false;
        auto vis_cancel = [&]() { return halted_rid(rid) != halt::none || out_broken; };
        const std::string plan_why = plan_prompt(s.r, s.plan, admit_t0, rid, vis_cancel, &plan_cancelled);
        if (plan_cancelled) {
            const int64_t n_ids = (int64_t) s.r.ids.size();
            const double  ms    = ms_between(admit_t0, clk::now());
            s.r                 = gen_req();
            s.rid               = -1;
            ch->done_rid(rid);
            emit(strf("DONE %lld 0 %lld %s 0.0 cancel 0 0 0 0 0\n",
                      (long long) rid, (long long) n_ids, num(ms, 1).c_str()));
            return;
        }
        if (!plan_why.empty()) {
            const int64_t n_ids = s.r.n_ids;
            s.r                 = gen_req();
            s.rid               = -1;
            refuse_rid(rid, plan_why, n_ids);
            return;
        }
        if (s.plan.has_pictures() && !s.plan.pieces.empty() && s.plan.pieces.back().tokens == nullptr) {
            // the answer's first token would take the position after the picture (p0 + max(nx, ny)), and a batched
            // step (several conversations at once) appends its tokens one past the sequence's last position
            const int64_t n_ids = s.r.n_ids;
            s.r                 = gen_req();
            s.rid               = -1;
            refuse_rid(rid, "GENI: a prompt that ends at its picture needs --parallel 1 (a batched step places its "
                            "tokens one past the sequence's last position)", n_ids);
            return;
        }
        // the watchdog (1.6) watches this request from now, as the single path's `watch` does
        wd_last.store(now_ns());
        wd_req.store(rid);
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
        s.c0        = be.counters();
        s.finish    = "cancel";
        s.err.clear();
        s.stopped_by = halt::none;
        s.want_lp    = s.r.logprobs >= 0;
        s.think_open = s.r.think_end >= 0;
        s.st_written.clear();
        s.st_on = !s.r.starts.empty();
        // steering (PARITY.md rows control-vectors, ablation), the single path's rule: a loaded vector or direction is
        // on by the request's key, the direction's absent key by --ablate-default
        s.cvec_on   = opt.cvec_loaded && s.r.cvec;
        s.ablate_on = opt.ablate_loaded && (s.r.has_ablate ? s.r.ablate : opt.ablate_default);
        s.snap_at.clear();
        s.pending = -1;
        s.fresh   = false;
        s.dec.reset();
        s.dec_live.clear();
        s.dst       = draft_stats();
        s.st_row.clear();
        s.ph      = mslot::ph::prompt;
        s.used    = ++use_clock;
    }

    // The worker with several conversations: the lines that wait, then a turn
    int work_multi() {
        for (;;) {
            if (out_broken) {
                return 1;  // the server is gone: no request of ours can be answered (1.6)
            }
            channel::item it;
            while (!out_broken && ch->try_pop(it)) {
                if (it.index > 0) {
                    multi_gen(it.line, it.rid);
                } else {
                    command(it.line);
                }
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
                if (w.index > 0) {
                    multi_gen(w.line, w.rid);
                } else {
                    command(w.line);
                }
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
                gen(it.line, it.index);
            } else {
                command(it.line);
            }
        }
        return out_broken ? 1 : 0;
    }
};

serve_session::serve_session(backend & be, const serve_options & opt, std::istream & in, std::ostream & out,
                             std::ostream & log) :
    p_(new impl(be, opt, in, out, log)) {}

serve_session::~serve_session() = default;

int serve_session::run() {
    impl & P = *p_;
    P.say(strf("maya-nemochonk: session is up (serve, context %lld)", (long long) P.n_ctx));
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
    for (const std::string & l : P.be.vram_report(P.n_ctx)) {
        s += l + "\n";
    }
    s += serve_ready_line(P.be, P.opt) + "\n";
    P.emit(s);
    if (P.out_broken) {
        return 1;
    }

    P.in.tie(nullptr);  // the reader must not flush `out` behind the worker's back
    std::thread wd;
    if (P.opt.watchdog_s > 0.0) {
        wd = std::thread([&P] { P.watchdog_main(); });
    }
    std::thread rd(reader_main, P.ch, &P.in);
    auto wd_end = [&] {
        if (wd.joinable()) {
            {
                std::lock_guard<std::mutex> lk(P.wd_m);
                P.wd_stop = true;
            }
            P.wd_cv.notify_all();
            wd.join();
        }
    };
    int rc = 0;
    try {
        rc = P.work();
    } catch (...) {
        wd_end();
        if (rd.joinable()) {
            if (P.ch->reader_done.load()) {
                rd.join();
            } else {
                rd.detach();
            }
        }
        throw;
    }
    wd_end();
    // QUIT, the end of input or a closed output: what is kept goes to its file (7.3)
    if (P.n_par > 1) {
        P.slots[0]->cv->save();
    } else {
        P.cv.save();
    }
    if (P.ch->reader_done.load() || !P.out_broken) {
        rd.join();
    } else {
        rd.detach();  // blocked on the input; the caller ends the process
    }
    return rc;
}

}  // namespace nc
