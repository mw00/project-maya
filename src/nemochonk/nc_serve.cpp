// Project Maya - qwen4moe
//
// The protocol loop (nc_serve.h; docs/qwen4moe/PROTOCOL.md). The reader thread applies the control lines and queues
// the rest; the worker answers the queue in order and is the only writer of the protocol stream.

#include "nc_serve.h"

#include "nc_convo.h"
#include "nc_startup.h"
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

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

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

uint64_t query_host_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (uint64_t) ms.ullTotalPhys;
    }
    return 0;
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t   len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
        return mem;
    }
    return 0;
#elif defined(__linux__)
    std::FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return 0;
    }
    char     line[256];
    uint64_t bytes = 0;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
            bytes = (uint64_t) kb * 1024u;
            break;
        }
    }
    std::fclose(f);
    return bytes;
#else
    return 0;
#endif
}

uint64_t resolve_vision_cache_bytes(const serve_options & opt) {
    if (const char * e = std::getenv("MAYA_NC_VISION_CACHE_MIB"); e != nullptr && *e != '\0') {
        char *          end = nullptr;
        const long long mib = std::strtoll(e, &end, 10);
        if (end != e && mib >= 0) {
            const uint64_t max_mib = UINT64_MAX >> 20;
            const uint64_t u       = (uint64_t) mib > max_mib ? max_mib : (uint64_t) mib;
            return u << 20;
        }
    }
    if (opt.vision_cache_bytes != UINT64_MAX) {
        return opt.vision_cache_bytes;
    }
    return default_vision_cache_bytes(query_host_ram_bytes());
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
    int32_t              think_open   = -1;  // -1: open at start when think_end >= 0; >= 0: opens on this id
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
    // A request can disable either source, but cannot enable a source absent at startup.
    r.draft.mtp    = r.draft.mtp && draft.mtp;
    r.draft.lookup = r.draft.lookup && draft.lookup;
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
    struct pending_pic {
        size_t    piece_idx  = 0;
        int64_t   start      = 0;
        int64_t   span_len   = 0;
        int32_t   p0         = 0;
        int64_t   nx         = 0;
        int64_t   ny         = 0;
        bool      use_breaks = false;
        rgb_image image;
    };
    std::vector<piece>                                pieces;
    std::vector<pending_pic>                          pending_pics;  // unencoded pictures; drained after reused is known
    std::vector<std::shared_ptr<const vision_output>> held;          // the pictures the pieces point into
    std::vector<std::vector<float>>                   spliced;       // spliced [IMG]/[IMG_BREAK]/[IMG_END] rows
    std::vector<int32_t>                              token_pos;     // every token's position (a picture was read)
    std::vector<picture_mark>                         pictures;      // [{start, digest, span_len}] for prefix reuse cap
    std::string                                       signature;     // the pictures and where they sit ("" : none)
    int64_t                                           n = 0;
    // The position the first token of the answer takes (-1: linear, one past the sequence's last position).
    int32_t next_pos = -1;
    bool has_pictures() const { return !pictures.empty(); }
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

    // Whether a halt is waiting for this conversation, without taking it (halt_of takes it, once only)
    bool halt_pending(int64_t rid) {
        std::lock_guard<std::mutex> lk(m);
        return halt_of_rid.count(rid) > 0;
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
    // a line is there to be taken
    bool waiting() {
        std::lock_guard<std::mutex> lk(m);
        return !q.empty();
    }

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
                } else {
                    const size_t arg = line.find_first_not_of(" \t", e);
                    if (arg == std::string::npos) {
                        ch->control_rid(-1, halt::pause, true);
                    } else if (line.compare(arg, 4, "keep") == 0 &&
                               line.find_first_not_of(" \t", arg + 4) == std::string::npos) {
                        ch->control_rid(-1, halt::pause_keep, true);
                    }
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

std::vector<std::string> serve_info_lines(const backend & be, const serve_options & opt) {
    const backend_info & bi = be.info();
    std::vector<std::string> out;
    out.push_back(strf("INFO engine=%s engine_kind=nemochonk arch=%s context=%lld kv=%s cpu_threads=%d backend=%s",
                       token_safe(engine_version()).c_str(), token_safe(opt.arch).c_str(),
                       (long long) context_of(be, opt), token_safe(opt.kv).c_str(), std::max(1, bi.n_threads),
                       token_safe(bi.name).c_str()));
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
    l += strf(" vision=%s spec=%s mtp=%d lookup=%d logit_bias=1 starts=1 think_soft=1 think_open=1 slot=1",
              opt.vision_proj ? "nemochonk" : "none",
              token_safe(opt.spec).c_str(), opt.mtp ? 1 : 0, opt.draft.lookup ? 1 : 0);
    if (opt.vision_proj) {
        l += strf(" vision_patch=%d vision_merge=%d vision_max_size=%d", opt.vision_patch,
                  opt.vision_merge, opt.vision_max_size);
        if (opt.image_token >= 0) {
            l += strf(" image_token=%d image_break=%d image_end=%d", opt.image_token, opt.image_break,
                      opt.image_end);
        }
    }
    if (opt.mtp || opt.draft.lookup) {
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
    std::unique_ptr<vision_tower>                               tower_;
    picture_lru_cache<std::shared_ptr<const vision_output>>     pictures_;

    // Several conversations (--parallel, 3.4): a slot per conversation, each with its own sequence (its own convo),
    // sampler, end set, logits and request. One thread drives them (the worker), a step each in turn.
    struct mslot {
        int64_t              rid = -1;      // its request in flight (-1: free)
        gen_req              r;             // the request
        std::unique_ptr<sampler> smp;       // its sampler: its history and seed, its picks
        std::unique_ptr<convo>   cv;        // its conversation state (7)
        std::vector<uint8_t> end_mask;      // the end set plus its request's stop_ids (1 / 2)
        std::vector<float>   logits;        // the row its next token is picked from
        std::vector<top_nucleus> nucs;      // a batched step's compact nucleus summary (else empty)
        logprob_out          lp;
        enum class ph : uint8_t { free, prompt, decode } ph = ph::free;
        bool    prepared = false;           // cv.prepare has run
        int64_t n = 0, n_gen = 0, reused = 0, read = 0, off = 0;  // prompt length, written, reused, read, read here
        double  prompt_ms = 0.0, decode_ms = 0.0;
        clk::time_point  t0, t_dec;
        backend_counters usage, round_base, stat_prev;
        int64_t          stat_gen0 = 0;
        std::string      finish   = "cancel";
        std::string      err;
        halt             stopped_by = halt::none;
        bool             want_lp = false, think_open = false, think_closed = false, st_on = false;
        bool             soft_close = false;
        int32_t          think_prev = -1;
        int64_t          think_n    = 0;
        std::vector<int32_t>                    st_written;  // starts= (3.2)
        std::vector<std::pair<int32_t, float>>  st_keep;
        std::vector<int64_t>                    snap_at;     // cv.prepare's points for this prompt
        prompt_plan                             plan;        // its pieces (a picture's rows among the text's tokens)
        bool             cvec_on = false, ablate_on = false;  // its request's steering (the single path's rule)
        int32_t          pending = -1;      // the token written, not yet appended (the batched step)
        int64_t          ride_left = 0;     // MAYA_NC_FOLLOWUP_BATCH: the prompt's tokens that still ride in batched
                                            // steps (pending is the next of them, not a written token)
        bool             fresh   = false;   // logits holds the row to pick from
        std::vector<int32_t>          live;  // the decoder's provisional inputs, separate from the committed prefix
        draft_policy                  policy;
        uint64_t                      policy_gen = 0;
        std::unique_ptr<spec_decoder> dec;
        // batched drafting: its rounds whose window went through a batched step, whose single row did, and that
        // were appended alone (the log line)
        uint64_t                      bd_win = 0, bd_plain = 0, bd_alone = 0;
        uint64_t         used    = 0;       // when this slot was last used
        // the prompt's share anchor (-1: none) and the steps a read of it from 0 starts at (ending
        // with its length): a step read as one of them keeps the conversation's state shareable
        int64_t                       anchor = -1;
        std::vector<int64_t>          sched;
        // arrival order, and the request it waits for (it reads the same system prompt; -1: none)
        uint64_t                      arrive  = 0;
        int64_t                       wait_on = -1;
        clk::time_point               t_wait;
    };
    int                                 n_par = 1;  // conversations at once (1: the path above)
    size_t                              prealloc_next = 0;  // the next slot whose state is made while idle
                                                            // (MAYA_NC_SEQ_PREALLOC_BG); slots.size(): none left
    size_t                              il_next = 0;  // prefill interleave: the next reading conversation
    convo_pool                          pool;       // (opt.keep_shared) what they share
    std::vector<std::unique_ptr<mslot>> slots;
    uint64_t                            use_clock = 0;
    uint64_t                            arrive_clock = 0;
    draft_policy                        dpol;
    uint64_t                            dpol_gen    = 0;
    uint64_t                            dpol_rounds = 0;

    // Budgeted mixed scheduling for multi_round (opt-in; seeded from serve_options, MAYA_NC_* env read
    // once in the ctor). All off/0: legacy round (full prefill_chunk per prompting slot, then decode).
    bool    sched_decode_first   = false;
    int64_t sched_prefill_budget = 0;  // per-round prompt-token cap across slots (0: unlimited)
    double  sched_par_share      = 0.0;  // MAYA_NC_PAR_SHARE: decode time per prompt time in a round (0: one decode step)
    int64_t sched_mixed_chunk    = 0;  // per-chunk cap while any slot decodes (0: opt.prefill_chunk)
    size_t  sched_cursor         = 0;  // next prompting slot to serve first (round-robin fairness)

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
        sched_par_share      = std::max(0.0, opt.par_share);
        if (const char * v = std::getenv("MAYA_NC_PAR_SHARE"); v != nullptr && *v != '\0') {
            sched_par_share = std::max(0.0, std::atof(v));
        }
        if (std::getenv("MAYA_NC_DECODE_FIRST") != nullptr) {
            sched_decode_first = env_sched_flag("MAYA_NC_DECODE_FIRST");
        }
        sched_prefill_budget = env_sched_i64("MAYA_NC_PREFILL_BUDGET", sched_prefill_budget);
        sched_mixed_chunk    = env_sched_i64("MAYA_NC_MIXED_CHUNK", sched_mixed_chunk);
        const uint64_t vis_cap = resolve_vision_cache_bytes(opt);
        pictures_.set_limits(vis_cap, 512);
        if (opt.vision_proj) {
            say(strf("maya-nemochonk: vision: picture cache budget %llu MiB (MAYA_NC_VISION_CACHE_MIB overrides)",
                     (unsigned long long) (vis_cap >> 20)));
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
        c.share         = o.prefix_share && o.parallel > 1;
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
                          const backend_counters & base, const backend_counters & cur) const {
        const backend_info & bi = be.info();
        if (bi.experts_total == 0 || bi.name == "cpu") {
            return {};
        }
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
        if (const auto * hit = pictures_.find(key)) {
            return *hit;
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
        pictures_.put(key, out, bytes);
        say(strf("maya-nemochonk: vision: picture %d x %d, %lld rows of %d read in %s ms at position %d; the text "
                 "after it continues at %d", out->width, out->height, (long long) out->n_rows(), out->n_embd,
                 num(ms, 1).c_str(), (int) p0, (int) (p0 + out->n_pos)));
        emit_vis_pp();
        return out;
    }

    // Phase 1 of prompt layout (3.3, GENI): validates the MMI1 pictures, dimensions, and image placeholder tokens,
    // building plan.pieces (with embd == nullptr for pictures) and plan.pictures ([{start, digest, span_len}]) without
    // running the vision tower. Encoding is deferred to encode_prompt_pictures() once reused KV length is known.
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
        const int32_t factor = (int32_t) opt.vision_proj->hp().factor();
        const int32_t max_sz = (int32_t) opt.vision_proj->hp().image_size;
        const bool use_breaks = opt.image_break >= 0 && opt.image_end >= 0 &&
                                (int64_t) opt.image_break_embd.size() == n_embd &&
                                (int64_t) opt.image_end_embd.size() == n_embd;
        plan.pending_pics.reserve(pics.size());
        plan.pictures.reserve(pics.size());
        plan.token_pos.resize((size_t) plan.n);  // every input's t position (the text's are the tokens' positions)
        int64_t next   = 0;                      // the position the next input gets
        int64_t cursor = 0;
        std::string sig;
        for (size_t i = 0; i < pics.size(); ++i) {
            mmi1_picture & p = pics[i];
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
            if (p.image.width <= 0 || p.image.height <= 0 ||
                (int64_t) p.image.rgb.size() != (int64_t) p.image.width * (int64_t) p.image.height * 3) {
                return strf("GENI: picture %zu has invalid RGB dimensions (%d x %d, %zu bytes)",
                            i + 1, p.image.width, p.image.height, p.image.rgb.size());
            }
            const image_size tgt = vision_target_size(p.image.width, p.image.height, factor, max_sz);
            if (factor <= 0 || tgt.width <= 0 || tgt.height <= 0 || (tgt.width % factor) != 0 ||
                (tgt.height % factor) != 0) {
                return strf("GENI: picture %zu (%d x %d) cannot be resized for vision factor %d",
                            i + 1, p.image.width, p.image.height, factor);
            }
            const int64_t nx       = (int64_t) (tgt.width / factor);
            const int64_t ny       = (int64_t) (tgt.height / factor);
            const int64_t rows     = nx * ny;
            const int64_t span_len = use_breaks ? ny * (nx + 1) : rows;
            if (rows <= 0 || span_len <= 0) {
                return strf("GENI: picture %zu (%d x %d) yielded an empty token grid", i + 1, p.image.width, p.image.height);
            }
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
            }
            const uint64_t digest    = picture_digest(p.image);
            const size_t   piece_idx = plan.pieces.size();
            plan.pieces.push_back(prompt_plan::piece{p.start, span_len, nullptr, nullptr, nullptr});
            prompt_plan::pending_pic pp;
            pp.piece_idx  = piece_idx;
            pp.start      = p.start;
            pp.span_len   = span_len;
            pp.p0         = (int32_t) next;
            pp.nx         = nx;
            pp.ny         = ny;
            pp.use_breaks = use_breaks;
            pp.image      = std::move(p.image);
            plan.pending_pics.push_back(std::move(pp));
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

    // Phase 2 of prompt layout: encodes only pictures whose spans extend past `reused` (pictures wholly inside the
    // reused KV prefix never need their embeddings re-computed), fills plan.pieces[*].embd, and frees raw RGB buffers.
    std::string encode_prompt_pictures(prompt_plan & plan, int64_t reused, clk::time_point req_t0, int64_t rid,
                                       const std::function<bool()> & cancel_fn, bool * cancelled = nullptr) {
        if (cancelled) { *cancelled = false; }
        if (plan.pending_pics.empty()) {
            return "";
        }
        size_t need_total = 0;
        size_t skipped    = 0;
        for (const prompt_plan::pending_pic & pp : plan.pending_pics) {
            if (picture_needs_encode(pp.start, pp.span_len, reused)) {
                ++need_total;
            } else {
                ++skipped;
            }
        }
        if (skipped > 0) {
            say(strf("maya-nemochonk: vision: skipped %zu of %zu picture(s) covered by reused KV prefix (%lld tokens)",
                     skipped, plan.pending_pics.size(), (long long) reused));
        }
        if (need_total == 0) {
            plan.pending_pics.clear();
            return "";
        }
        const int64_t n_embd = (int64_t) be.info().n_embd;
        plan.spliced.reserve(plan.spliced.size() + need_total);
        plan.held.reserve(plan.held.size() + need_total);
        size_t need_idx = 0;
        for (prompt_plan::pending_pic & pp : plan.pending_pics) {
            if (!picture_needs_encode(pp.start, pp.span_len, reused)) {
                pp.image.rgb.clear();
                pp.image.rgb.shrink_to_fit();
                continue;
            }
            if (cancel_fn && cancel_fn()) {
                if (cancelled) { *cancelled = true; }
                plan.pending_pics.clear();
                return "";
            }
            std::shared_ptr<const vision_output> out;
            try {
                out = rows_for(pp.image, pp.p0, need_idx, need_total, plan.n, req_t0, rid, cancel_fn);
            } catch (const vision_cancelled &) {
                if (cancelled) { *cancelled = true; }
                plan.pending_pics.clear();
                return "";
            } catch (const std::exception & e) {
                plan.pending_pics.clear();
                return std::string("GENI: ") + e.what();
            }
            ++need_idx;
            pp.image.rgb.clear();
            pp.image.rgb.shrink_to_fit();
            if (out->n_embd != n_embd) {
                plan.pending_pics.clear();
                return strf("GENI: the vision tower gave rows of %d, the text model reads %lld", out->n_embd,
                            (long long) n_embd);
            }
            if ((int64_t) out->nx != pp.nx || (int64_t) out->ny != pp.ny) {
                plan.pending_pics.clear();
                return strf("GENI: vision grid mismatch (%d x %d vs planned %lld x %lld)",
                            out->nx, out->ny, (long long) pp.nx, (long long) pp.ny);
            }
            if (pp.use_breaks) {
                std::vector<float> sp((size_t) (pp.span_len * n_embd));
                for (int64_t rr = 0; rr < pp.ny; ++rr) {
                    const float * src_row = out->embd.data() + (size_t) (rr * pp.nx * n_embd);
                    float *       dst_row = sp.data() + (size_t) (rr * (pp.nx + 1) * n_embd);
                    std::memcpy(dst_row, src_row, (size_t) (pp.nx * n_embd) * sizeof(float));
                    const float * sep = (rr + 1 < pp.ny) ? opt.image_break_embd.data() : opt.image_end_embd.data();
                    std::memcpy(dst_row + (size_t) (pp.nx * n_embd), sep, (size_t) n_embd * sizeof(float));
                }
                plan.spliced.push_back(std::move(sp));
                plan.pieces[pp.piece_idx].embd = plan.spliced.back().data();
            } else {
                plan.pieces[pp.piece_idx].embd = out->embd.data();
            }
            plan.held.push_back(std::move(out));
        }
        plan.pending_pics.clear();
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
        // the prompt's layout: validate pictures and token spans before touching cv; actual vision encoding runs
        // after cv.prepare() so pictures wholly covered by the reused KV prefix skip the vision tower.
        prompt_plan plan;
        bool        plan_cancelled = false;
        halt        stopped_by     = halted(idx);  // a STOP that came with its GEN: nothing is read
        if (stopped_by == halt::none) {
            why = plan_prompt_layout(r, plan);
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
                if (!plan.pending_pics.empty()) {
                    auto vis_cancel = [&]() {
                        stopped_by = halted(idx);
                        return stopped_by != halt::none || out_broken;
                    };
                    const std::string enc_why = encode_prompt_pictures(plan, reused, t0, -1, vis_cancel, &plan_cancelled);
                    if (!enc_why.empty()) {
                        throw error(enc_why);
                    }
                }
                const std::vector<int64_t> snaps = ao.snap_at;  // the prompt's points, in id indices
                const int32_t seq = cv.seq();

                // the prompt: its pieces (a picture's rows among the text's tokens), one PP line per step; the control
                // lines are looked at between steps
                ao.logits     = logits_mode::last;
                ao.logits_out = &logits;
                ao.chunk      = opt.prefill_chunk;
                logits.clear();
                int64_t done_before = 0;  // the inputs of the pieces before this one (from `reused` on)
                bool    quiet       = plan_cancelled || stopped_by != halt::none || out_broken;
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
                        if (pc.embd == nullptr) {
                            throw error("serve: picture piece missing embeddings");
                        }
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
                    bool    think_open    = r.think_end >= 0 && r.think_open < 0;
                    bool    think_closed  = false;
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
                    ds.think_open   = r.think_open;
                    ds.think_end    = r.think_end;
                    ds.think_also   = r.think_also;
                    ds.want_lp      = want_lp;
                    ds.cvec         = cvec_on;
                    ds.ablate       = ablate_on;
                    ds.draft        = r.draft;
                    ds.policy       = &dpol;
                    ds.vocab        = opt.lookup_vocab;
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
                        if (!think_open) {
                            if (!think_closed && r.think_end >= 0 && r.think_open >= 0 && tok == r.think_open) {
                                think_open    = true;
                                think_written = 0;
                            }
                        } else if (tok == r.think_end || (r.think_also >= 0 && tok == r.think_also)) {
                            think_open   = false;  // (6.2: think_end_also ends the reasoning, and its budget, too)
                            think_closed = true;
                            soft_close   = false;
                        } else {
                            ++think_written;
                            if (r.think_soft >= 0 && think_written >= r.think_soft &&
                                (in_table(r.think_stop, tok) ||
                                 (in_table(r.think_weak, tok) && !in_table(r.think_dig, think_prev)))) {
                                soft_close = true;  // (6.4: past the soft budget, a sentence's or line's end closes it)
                            }
                        }
                        think_prev = tok;
                        if (st_on) {
                            st_written.push_back(tok);
                        }
                    };
                    ds.stat_extra = [&]() {
                        return tier_stat(stat_prev, stat_gen0, stat_gen_cur, stat_base, be.counters()) + kv_stat();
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
        // a start any conversation can be given (a shared root point) is not a reason to take the one that holds
        // it: its own conversation stays, and the least recently used one takes the prompt (with a copy of the point)
        size_t share_pre = 0;
        if (opt.prefix_share && pin < 0) {
            for (const auto & sp : slots) {
                share_ref ref;
                share_pre = std::max<size_t>(share_pre, (size_t) sp->cv->share_find(ids, {}, sp->cv->steer_key(), ref));
            }
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            mslot & s = *slots[i];
            if (s.rid >= 0 || (pin >= 0 && (size_t) pin != i)) {
                continue;
            }
            // how far the prompt goes on from this conversation's live state or one it set aside (a
            // returning conversation finds its parked state whichever conversation it parked in)
            size_t pre = (size_t) std::max<int64_t>(0, s.cv->reach_of(ids));
            if (pre <= share_pre) {
                pre = 0;  // (0019)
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

    // As halted_rid, but the halt stays for the step that acts on it: a check that only decides something else (a
    // stopped conversation never waits for a shared prefix) must not take the STOP, or the request runs on unstopped
    bool halt_waiting(int64_t rid) const {
        return ch->ending.load() != 0 || ch->halt_pending(rid);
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
    const float * starts_mask(mslot & s, const float * row) {
        if (!s.st_on) {
            return row;
        }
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
        // The first row can alias s.logits. Subsequent verify rows belong to the decoder.
        std::fill(s.logits.begin(), s.logits.end(), -std::numeric_limits<float>::infinity());
        for (const auto & k : s.st_keep) {
            s.logits[(size_t) k.first] = k.second;
        }
        return s.logits.data();
    }

    static void slot_wrote(mslot & s, int32_t tok) {
        ++s.n_gen;
        const gen_req & r = s.r;
        if (!s.think_open) {
            if (!s.think_closed && r.think_end >= 0 && r.think_open >= 0 && tok == r.think_open) {
                s.think_open = true;
                s.think_n    = 0;
            }
        } else if (tok == r.think_end || (r.think_also >= 0 && tok == r.think_also)) {
            s.think_open   = false;
            s.think_closed = true;
            s.soft_close   = false;
        } else {
            ++s.think_n;
            if (r.think_soft >= 0 && s.think_n >= r.think_soft &&
                (in_table(r.think_stop, tok) ||
                 (in_table(r.think_weak, tok) && !in_table(r.think_dig, s.think_prev)))) {
                s.soft_close = true;
            }
        }
        s.think_prev = tok;
        if (s.st_on) {
            s.st_written.push_back(tok);
        }
    }

    // A STAT can be emitted midway through a verification window, before its turn is accounted for.
    backend_counters slot_usage(const mslot & s) const {
        backend_counters cur = s.usage;
        if (s.dec) {
            cur.add_delta(s.round_base, be.counters());
        }
        return cur;
    }

    std::string slot_stat(mslot & s) const {
        return tier_stat(s.stat_prev, s.stat_gen0, s.n_gen, {}, slot_usage(s)) + kv_stat();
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
        if (s.dec && s.err.empty()) {
            // A rejection can leave accepted inputs waiting for replay, including on STOP or PAUSE.
            s.dec->settle();
        }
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
        if (opt.batch_draft && s.dec && s.bd_win + s.bd_plain + s.bd_alone > 0) {  // its batched rounds, by how they ran
            fin += strf("; batched drafting: %llu windows + %llu plain rows in batched steps, %llu rounds alone",
                        (unsigned long long) s.bd_win, (unsigned long long) s.bd_plain,
                        (unsigned long long) s.bd_alone);
        }
        if (opt.lookup_vocab != nullptr && s.dec) {  // the lookup's drafts that came through JSON escaping
            uint64_t jr = 0, jo = 0, jk = 0;
            s.dec->json_stats(jr, jo, jk);
            fin += strf("; json lookup %llu/%llu in %llu rounds", (unsigned long long) jk, (unsigned long long) jo,
                        (unsigned long long) jr);
        }
        say(strf("nemochonk serve: prompt %lld tokens (%lld reused) in %s ms, %s tok/s; decode %lld tokens in %s ms, "
                 "%s tok/s; %s", (long long) s.n, (long long) s.reused, num(s.prompt_ms, 1).c_str(),
                 num(s.prompt_ms > 0.0 ? (double) s.read * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                 (long long) s.n_gen, num(s.decode_ms, 1).c_str(),
                 num(s.decode_ms > 0.0 ? (double) s.n_gen * 1000.0 / s.decode_ms : 0.0, 1).c_str(), fin.c_str()));
        if (bd_stats && opt.batch_draft && s.dec) {
            bd_stats_say();
        }
        const backend_counters usage = slot_usage(s);
        const draft_stats      dst = s.dec ? s.dec->stats() : draft_stats();
        std::string            tail;
        if (!s.err.empty()) {
            say("maya-nemochonk: error: " + one_line(s.err));
            tail = strf("ERR %lld %s\n", (long long) rid, one_line(s.err).c_str());
        } else if (s.r.draft.on()) {
            tail = dst.dp_line(std::to_string(rid) + " ") + "\n";
        }
        tail += strf("DONE %lld %lld %lld %s %s %s %llu %llu %lld %llu %llu\n", (long long) rid, (long long) s.n_gen,
                     (long long) s.n, num(s.prompt_ms, 1).c_str(), num(s.decode_ms, 1).c_str(), s.finish.c_str(),
                     (unsigned long long) dst.kept_all(), (unsigned long long) dst.offered_all(),
                     (long long) s.reused, (unsigned long long) usage.expert_hits,
                     (unsigned long long) usage.expert_lookups);
        // the rid is free before its DONE is written (5.2): a control line the client sends after it read the DONE
        // cannot be stored for a request that has ended (a client that reuses the rid)
        ch->done_rid(rid);
        emit(tail);
        if (!opt.repeatable && s.err.empty() && s.stopped_by == halt::none && s.dec && dst.rounds_all() > 0 &&
            (s.policy_gen == dpol_gen || dst.rounds_all() >= dpol_rounds)) {
            dpol        = s.policy;
            dpol_rounds = dst.rounds_all();
            ++dpol_gen;
        }
        s.dec.reset();
        s.live.clear();
        s.err.clear();
        s.finish     = "cancel";
        s.stopped_by = halt::none;
        s.ph         = mslot::ph::free;
        s.rid        = -1;
        s.pending    = -1;
        s.ride_left  = 0;
        s.prepared   = false;
        s.fresh      = false;
        s.used       = ++use_clock;
    }

    // A conversation failed: nothing of its state is trusted; its request ends with ERR + DONE
    void slot_error(mslot & s, const std::string & what) {
        if (s.rid < 0) {
            return;
        }
        if (s.ride_left > 0) {  // MAYA_NC_FOLLOWUP_BATCH: its prompt was still being read
            s.ride_left = 0;
            s.ph        = mslot::ph::prompt;
        }
        if (s.ph != mslot::ph::decode) {
            s.prompt_ms = ms_between(s.t0, clk::now());
        }
        s.pending = -1;
        s.fresh   = false;
        if (s.dec) {
            s.dec->abandon();
        }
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

    // --- prefix share ----------------------------------------------------------------------------
    // The steps a read of the prompt from 0 takes (prompt_step without the interleave's cap): prefill_chunk at most,
    // ending at a piece's end (a picture's rows) and at the share anchor.
    void share_schedule(mslot & s) {
        s.anchor = s.cv->share_anchor(s.r.ids);
        s.sched.clear();
        const int64_t n   = (int64_t) s.r.ids.size();
        const int64_t c   = std::max<int64_t>(1, opt.prefill_chunk);
        int64_t       pos = 0;
        size_t        pi  = 0;
        while (pos < n) {
            s.sched.push_back(pos);
            int64_t end = std::min<int64_t>(pos + c, n);
            while (pi < s.plan.pieces.size() && s.plan.pieces[pi].at + s.plan.pieces[pi].n <= pos) {
                ++pi;
            }
            if (pi < s.plan.pieces.size() && pos >= s.plan.pieces[pi].at) {
                end = std::min<int64_t>(end, s.plan.pieces[pi].at + s.plan.pieces[pi].n);
            }
            if (s.anchor > pos) {
                end = std::min<int64_t>(end, s.anchor);
            }
            pos = std::max<int64_t>(end, pos + 1);
        }
        s.sched.push_back(n);
    }

    // Starts the prompt from another conversation's shared root point when that goes further than this
    // conversation's own state (live or kept) reaches; -1: not (the caller prepares as usual).
    int64_t share_from_other(mslot & s) {
        const int64_t own  = std::max<int64_t>(0, s.cv->reach_of(s.r.ids));
        const uint32_t key = s.cv->steer_key();
        mslot *   src  = nullptr;
        share_ref best;
        size_t    src_i = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            mslot & o = *slots[i];
            if (&o == &s) {
                continue;
            }
            share_ref     ref;
            const int64_t p = o.cv->share_find(s.r.ids, s.plan.pictures, key, ref);
            if (p > own && p > best.pos) {
                best  = ref;
                src   = &o;
                src_i = i;
            }
        }
        if (src == nullptr) {
            return -1;
        }
        const clk::time_point t = clk::now();
        try {
            const int64_t r = s.cv->prepare_shared(s.r.ids, s.r.marks, s.snap_at, s.plan.pictures, *src->cv, best,
                                                   s.sched);
            if (r > 0) {
                say(strf("maya-nemochonk: prefix shared from conversation %zu%s: %lld tokens reused (%.1f ms)%s", src_i,
                         best.kept >= 0 ? " (a kept one)" : "", (long long) r, ms_between(t, clk::now()),
                         s.wait_on >= 0 ? strf(", after waiting %.1f ms for its read", ms_between(s.t_wait, t)).c_str()
                                        : ""));
            }
            return r;
        } catch (const std::exception & e) {
            say(std::string("maya-nemochonk: prefix share failed (the prompt is read as usual): ") + e.what());
            return -1;
        }
    }

    // --- in-flight prefix share ------------------------------------------------------------------
    // A prompt not prepared yet whose system prompt another conversation is reading right now waits for that read to
    // reach the share anchor, then starts from its point instead of reading the system prompt again.
    // True: skip this conversation's prompt step this turn. A cancelled one never waits (its step ends it).
    share_reader reader_of(const mslot & o) const {
        share_reader r;
        r.ids    = &o.r.ids;
        r.anchor = o.prepared ? o.anchor : o.cv->share_anchor(o.r.ids);
        r.at     = o.prepared ? o.reused + o.off : 0;
        r.arrive = o.arrive;
        r.steer  = (o.cvec_on ? 1u : 0u) | (o.ablate_on ? 2u : 0u);
        // any cap under the prompt chunk makes the steps non-canonical: no shareable point
        r.ok = (opt.interleave_tokens <= 0 || opt.interleave_tokens >= opt.prefill_chunk) &&
               (sched_prefill_budget <= 0 || sched_prefill_budget >= opt.prefill_chunk) &&
               (sched_mixed_chunk <= 0 || sched_mixed_chunk >= opt.prefill_chunk);
        for (const picture_mark & pm : o.plan.pictures) {
            r.ok = r.ok && pm.start >= r.anchor;
        }
        return r;
    }

    bool share_waits(mslot & s) {
        if (!opt.prefix_share || !opt.prefix_wait || s.prepared || s.rid < 0 || s.ph != mslot::ph::prompt ||
            opt.no_reuse || s.r.cold || halt_waiting(s.rid)) {
            return false;
        }
        const share_reader me = reader_of(s);
        if (me.anchor <= 0 || !me.ok) {
            return false;
        }
        // a start is already there (its own state, or a shareable point any conversation holds): no wait
        if (s.cv->reach_of(s.r.ids) >= me.anchor) {
            return false;
        }
        for (const auto & op : slots) {
            share_ref ref;
            if (op.get() != &s && op->cv->share_find(s.r.ids, s.plan.pictures, me.steer, ref) >= me.anchor) {
                return false;
            }
        }
        std::vector<share_reader> rs;
        std::vector<mslot *>      who;
        for (const auto & op : slots) {
            if (op.get() != &s && op->rid >= 0 && op->ph == mslot::ph::prompt) {
                rs.push_back(reader_of(*op));
                who.push_back(op.get());
            }
        }
        const int k = share_wait_for(me, rs);
        if (k < 0) {
            if (s.wait_on >= 0) {
                say(strf("maya-nemochonk: request %lld waited %.1f ms but no shared point came (the reader ended or "
                         "its point is gone): it reads its prompt itself", (long long) s.rid,
                         ms_between(s.t_wait, clk::now())));
                s.wait_on = -1;
            }
            return false;
        }
        if (s.wait_on != who[(size_t) k]->rid) {
            if (s.wait_on < 0) {
                s.t_wait = clk::now();
            }
            s.wait_on = who[(size_t) k]->rid;
            size_t ci = 0;
            for (size_t i = 0; i < slots.size(); ++i) {
                ci = slots[i].get() == who[(size_t) k] ? i : ci;
            }
            say(strf("maya-nemochonk: waiting for conversation %zu to finish reading the shared prefix (%lld tokens)", ci,
                     (long long) me.anchor));
        }
        return true;
    }

    // --- MAYA_NC_FOLLOWUP_BATCH=N (default off): a short follow-up rides in the batched steps ---------------------
    // A prompt that goes on from its conversation's state with at most N new tokens (a turn's closing token, the
    // answer's start after the reasoning) was read by a prompt pass of its own while every decoding conversation
    // waited. With the setting, and while another conversation decodes, its new tokens are appended as plain rows of
    // the batched decode steps instead, one a step: the conversation is put in the decode phase with the prompt's
    // next token as its held token, the round builders take it for a written one, and plain_done() below tells them
    // apart. The last row's logits are the row the first token is picked from, as the prompt pass's were. The rows
    // are the ones a decode step makes of the same tokens (a written token re-read as a prompt gives the same
    // sequence); against the prompt pass only the order of floating-point sums differs.
    // A restore point the prompt's plan has among them is taken when its token is in, as the prompt pass takes it.
    // Not taken (the prompt pass as before): no conversation decodes, the sequence is empty, the tokens are not
    // plain text at the sequence's next positions (a picture's rows, positions of their own), or the share anchor
    // lies inside them.
    bool ride_starts(mslot & s, const prompt_plan::piece & pc, int64_t total, int64_t off) {
        if (opt.followup_batch <= 0 || s.off != 0 || s.reused <= 0 || total < 1 || total > opt.followup_batch ||
            pc.tokens == nullptr || pc.pos != nullptr || pc.at + pc.n != (int64_t) s.r.ids.size() ||
            off + total != (int64_t) s.r.ids.size() || (opt.prefix_share && s.anchor > off)) {
            return false;
        }
        bool others = false;
        for (auto & op : slots) {
            others = others || (op.get() != &s && op->rid >= 0 && op->ph == mslot::ph::decode);
        }
        if (!others) {
            return false;
        }
        s.ride_left = total;
        s.pending   = s.r.ids[(size_t) off];
        s.fresh     = false;
        s.ph        = mslot::ph::decode;
        s.t_dec     = clk::now();  // (set again when the last of them is in)
        ++fu_rides;
        return true;
    }
    uint64_t fu_rides = 0;
    // its prompt's last tokens are still riding: its held token is the prompt's, no draft loop starts yet
    static bool rides(const mslot & s) { return s.ride_left > 0; }

    // A plain row of a batched step is in its sequence: a written token - or the next token of a riding prompt
    // (above), and after its last one the conversation stands where prompt_step leaves it
    void plain_done(mslot & s) {
        if (s.ride_left <= 0) {
            s.cv->written(s.pending);  // the token is in the sequence now
            s.pending = -1;
            s.fresh   = true;
            return;
        }
        const int64_t off = s.reused + s.off;
        std::vector<restore_point> snaps;  // the plan's point after this token (at most one)
        for (int64_t q : s.snap_at) {
            if (q == off + 1 && snaps.empty()) {
                snaps.push_back(be.rp_take(s.cv->seq()));
            }
        }
        s.cv->read(s.r.ids, off, 1, snaps, false);  // (not a prompt step: the state is no shareable one)
        ++s.off;
        --s.ride_left;
        s.read      = s.off;
        s.prompt_ms = ms_between(s.t0, clk::now());
        emit(strf("PP %lld %lld %lld %s %s %lld\n", (long long) s.rid, (long long) (s.reused + s.off),
                  (long long) s.n, num(s.prompt_ms, 1).c_str(),
                  num(s.prompt_ms > 0.0 ? (double) s.off * 1000.0 / s.prompt_ms : 0.0, 1).c_str(),
                  (long long) s.reused));
        const halt h = halted_rid(s.rid);
        if (h != halt::none) {
            s.ride_left  = 0;
            s.pending    = -1;
            s.ph         = mslot::ph::prompt;  // (it ends as a prompt that was stopped: no decode time)
            s.stopped_by = h;
            s.finish     = "cancel";
            slot_end(s);
            return;
        }
        if (s.ride_left > 0) {
            s.pending = s.r.ids[(size_t) (off + 1)];
            return;
        }
        s.pending = -1;
        s.t_dec   = clk::now();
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
        s.fresh = true;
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
        const bool first = !s.prepared;
        if (!s.prepared) {
            // the steering setting the conversation is read with: a change starts it over (as in the single path)
            s.cv->set_steer((s.cvec_on ? 1u : 0u) | (s.ablate_on ? 2u : 0u));
            s.reused = -1;
            if (opt.prefix_share) {
                share_schedule(s);
                if (!(opt.no_reuse || s.r.cold)) {
                    s.reused = share_from_other(s);
                }
            }
            if (s.reused < 0) {
                s.reused = s.cv->prepare(s.r.ids, s.r.marks, s.snap_at, opt.no_reuse || s.r.cold, s.plan.pictures);
            }
            s.prepared = true;
            s.wait_on  = -1;
            if (!s.plan.pending_pics.empty()) {
                bool enc_cancelled = false;
                auto vis_cancel = [&]() { return halted_rid(s.rid) != halt::none || out_broken; };
                const std::string enc_why = encode_prompt_pictures(s.plan, s.reused, s.t0, s.rid, vis_cancel,
                                                                   &enc_cancelled);
                if (enc_cancelled) {
                    s.stopped_by = halted_rid(s.rid);
                    s.finish     = "cancel";
                    s.prompt_ms  = ms_between(s.t0, clk::now());
                    slot_end(s);
                    return 0;
                }
                if (!enc_why.empty()) {
                    throw error(enc_why);
                }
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
        int64_t chunk = std::min<int64_t>(std::max<int64_t>(1, opt.prefill_chunk),
                                          std::min(total - s.off, pc->at + pc->n - off));
        if (chunk_cap > 0 && pc->tokens) {
            chunk = std::max<int64_t>(1, std::min(chunk, chunk_cap));
        }
        if (opt.prefix_share && s.anchor > off) {
            chunk = std::min<int64_t>(chunk, s.anchor - off);  // a step ends at the share anchor
        }
        if (first && ride_starts(s, *pc, total, off)) {
            return 0;
        }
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
            if (pc->embd == nullptr) {
                throw error("serve: picture piece missing embeddings");
            }
            pin.embd = pc->embd + skip * (int64_t) be.info().n_embd;
            pin.pos  = pc->pos ? pc->pos + 4 * skip : nullptr;
        }
        snaps_between(s.snap_at, off, off + chunk, ao.snap_at);
        s.logits.clear();
        const append_result ar = be.append(s.cv->seq(), pin, ao);
        bool canon = false;  // this step is the one a read from 0 takes here, no point inside it
        if (opt.prefix_share && ar.n_done == chunk) {
            const auto it = std::lower_bound(s.sched.begin(), s.sched.end(), off);
            canon = it != s.sched.end() && *it == off && it + 1 != s.sched.end() && *(it + 1) == off + chunk;
            for (int64_t q : ao.snap_at) {
                canon = canon && q == off + chunk;
            }
        }
        s.cv->read(s.r.ids, off, ar.n_done, ar.snaps, canon);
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

    decode_setup slot_setup(mslot & s) {
        decode_setup ds;
        ds.first_pos    = s.plan.next_pos;
        ds.tag          = std::to_string(s.rid) + " ";
        ds.stat_every   = opt.stat_every;
        ds.policy       = &s.policy;
        ds.vocab        = opt.lookup_vocab;
        ds.draft        = s.r.draft;
        ds.be           = &be;
        ds.seq          = s.cv->seq();
        ds.live         = &s.live;
        ds.end_mask     = s.end_mask.data();
        ds.smp          = s.smp.get();
        ds.prompt       = s.r.ids.data();
        ds.n_prompt     = s.r.ids.size();
        ds.cvec         = s.cvec_on;
        ds.ablate       = s.ablate_on;
        ds.want_lp      = s.want_lp;
        ds.max_new      = s.r.max_new;
        ds.think_open   = s.r.think_open;
        ds.think_end    = s.r.think_end;
        ds.think_also   = s.r.think_also;
        ds.think_budget = s.r.think_budget;
        ds.sync_every   = opt.snapshot_written;
        ds.stat_extra   = [this, &s] { return slot_stat(s); };
        ds.wrote        = [&s](int32_t tok) { slot_wrote(s, tok); };
        ds.emit         = [this](const std::string & line) { emit(line); };
        ds.wrap         = [this, &s] { return s.soft_close || ch->wrap_of(s.rid); };
        ds.halted       = [this, &s] {
            s.stopped_by = halted_rid(s.rid);
            return (s.stopped_by != halt::none || out_broken) ? 1 : 0;
        };
        if (s.st_on) {
            ds.shape = [this, &s](const float * row) { return starts_mask(s, row); };
        }
        ds.held = [&s](const std::vector<int32_t> & now) {
            for (size_t i = s.cv->live().size(); i < now.size(); ++i) {
                s.cv->written(now[i]);
            }
        };
        return ds;
    }

    // The slot outlives every callback. Only inputs retained after verification reach the prefix cache.
    void begin_drafts(mslot & s, int32_t round_cap = -1) {
        s.live       = s.cv->live();
        s.policy     = opt.repeatable ? draft_policy() : dpol;
        s.policy_gen = dpol_gen;
        s.policy.set_repeatable(opt.repeatable);
        decode_setup ds = slot_setup(s);
        s.dec.reset(new spec_decoder(ds));
        s.bd_win = s.bd_plain = s.bd_alone = 0;
        s.dec->set_round_cap(round_cap);
        s.dec->begin(s.logits.data());
    }

    // Finish a whole verification window (including rollback) before another slot reuses backend scratch.
    void draft_step(mslot & s, int32_t round_cap = -1) {
        s.round_base = be.counters();
        s.stopped_by = halted_rid(s.rid);
        if (s.stopped_by != halt::none || out_broken) {
            slot_end(s);
            return;
        }
        if (!s.dec) {
            s.fresh = false;
            begin_drafts(s, round_cap);
        } else {
            s.dec->set_no_draft(false);
            s.dec->set_round_cap(round_cap);
            s.dec->set_row_cap(0);  // (a round of its own again after batched drafting: no share of a step's rows)
            s.dec->set_mtp_ask_cap(0);
            s.dec->round();
        }
        if (s.dec->done()) {
            s.finish = s.dec->finish_word();
            slot_end(s);
        } else {
            s.usage = slot_usage(s);
        }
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
            s.cv->drop();
            throw error(strf("non-finite logits (NaN or infinity) at position %lld: the conversation's state was "
                             "dropped", (long long) at));
        }
        const bool wrap = s.soft_close || ch->wrap_of(s.rid);
        int32_t    tok  = -1;
        bool       forced = false;
        if (s.think_open && ((s.r.think_budget >= 0 && s.think_n >= s.r.think_budget) || wrap)) {
            tok    = s.r.think_end;  // the budget is spent, or WRAP: close the reasoning now (6.2)
            forced = true;
        } else {
            tok = s.smp->sample(starts_mask(s, s.logits.data()), s.want_lp ? &s.lp : nullptr);
            if (tok < 0) {
                throw error("every token is banned (logit_bias): nothing can be written");
            }
        }
        if (forced && s.want_lp) {
            s.smp->logprobs(s.logits.data(), tok, s.lp);
        }
        s.smp->accept(tok);
        slot_wrote(s, tok);
        std::string b = strf("T %lld %d\n", (long long) s.rid, tok);
        if (s.want_lp) {
            b += lp_text(s, tok);
        }
        if (opt.stat_every > 0 && s.n_gen % opt.stat_every == 0) {
            const double ms = ms_between(s.t_dec, clk::now());
            b += strf("STAT tok_s=%s ms_tok=%s", num(ms > 0.0 ? (double) s.n_gen * 1000.0 / ms : 0.0, 2).c_str(),
                      num(ms / (double) s.n_gen, 3).c_str()) +
                 slot_stat(s) + "\n";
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

    // The prompt phase of a turn. Legacy (no budget, no mixed chunk): one full prefill_chunk per
    // prompting slot, in slot order - zero behavior change. Budgeted (MAYA_NC_PREFILL_BUDGET /
    // MAYA_NC_MIXED_CHUNK): at most sched_prefill_budget prompt tokens in total this phase, each
    // chunk additionally capped to sched_mixed_chunk while any slot is decoding, starting after the
    // slot served last round (sched_cursor) so a long prompt never starves the ones behind it.
    // run_step keeps wd_req on the rid actually executing; stop/cancel is still prompt_step's first check.
    void multi_prompt_phase() {
        const size_t n = slots.size();
        if (n == 0) {
            return;
        }
        if (sched_prefill_budget <= 0 && sched_mixed_chunk <= 0) {
            std::vector<mslot *> waiting;
            for (auto & sp : slots) {
                mslot & s = *sp;
                if (s.rid >= 0 && s.ph == mslot::ph::prompt) {
                    if (share_waits(s)) {
                        waiting.push_back(&s);
                        continue;
                    }
                    run_step(s, [&] { (void) prompt_step(s); });
                }
            }
            for (mslot * w : waiting) {
                if (w->rid >= 0 && w->ph == mslot::ph::prompt && !share_waits(*w)) {
                    run_step(*w, [&] { (void) prompt_step(*w); });
                }
            }
            return;
        }
        bool any_decode = false;
        for (auto & sp : slots) {
            any_decode = any_decode || (sp->rid >= 0 && sp->ph == mslot::ph::decode);
        }
        int64_t remaining = sched_prefill_budget > 0 ? sched_prefill_budget : INT64_MAX;
        const size_t start = sched_cursor % n;
        size_t       last  = start;
        bool         served = false;
        std::vector<size_t> waiting_idx;
        for (size_t k = 0; k < n && remaining > 0; ++k) {
            const size_t idx = (start + k) % n;
            mslot &      s   = *slots[idx];
            if (s.rid < 0 || s.ph != mslot::ph::prompt) {
                continue;
            }
            if (share_waits(s)) {
                waiting_idx.push_back(idx);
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
        for (size_t idx : waiting_idx) {
            if (remaining <= 0) { break; }
            mslot & s = *slots[idx];
            if (s.rid < 0 || s.ph != mslot::ph::prompt || share_waits(s)) { continue; }
            int64_t cap = 0;
            if (any_decode && sched_mixed_chunk > 0) { cap = sched_mixed_chunk; }
            if (sched_prefill_budget > 0) { cap = cap > 0 ? std::min(cap, remaining) : remaining; }
            int64_t did = 0;
            run_step(s, [&] { did = prompt_step(s, cap); });
            last   = idx;
            served = true;
            if (did > 0) { remaining -= std::min(remaining, did); }
        }
        if (served) {
            sched_cursor = (last + 1) % n;
        }
    }

    // A drafting conversation's round with its window dropped, for a batched step shared with the others
    // (MAYA_NC_PAR_DRAFT_MAX): true when its one token is to go into the batch (tok), false when the round is over
    // (a first begin, an end, or a plan that is not one plain token, which appends on its own).
    bool plain_draft_item(mslot & s, int32_t & tok) {
        s.round_base = be.counters();
        s.stopped_by = halted_rid(s.rid);
        if (s.stopped_by != halt::none || out_broken) {
            slot_end(s);
            return false;
        }
        if (!s.dec) {
            s.fresh = false;
            begin_drafts(s, -1);
            if (s.dec->done()) {
                s.finish = s.dec->finish_word();
                slot_end(s);
            } else {
                s.usage = slot_usage(s);
            }
            return false;
        }
        s.dec->set_no_draft(true);
        s.dec->set_row_cap(0);
        s.dec->set_mtp_ask_cap(0);
        const spec_decoder::plan & p = s.dec->prepare();
        if (p.input.size() == 1 && p.logits == logits_mode::last && !p.verify_window) {
            tok = p.input[0];
            return true;
        }
        s.dec->run_planned();  // a carry or a window: its own append, the single path's
        if (s.dec->done()) {
            s.finish = s.dec->finish_word();
            slot_end(s);
        } else {
            s.usage = slot_usage(s);
        }
        return false;
    }

    // --- batched drafting (MAYA_NC_BATCH_DRAFT=mtp) ----------------------------------------------------------------
    // While several conversations decode, every one of them drafts and a round's verify windows (each conversation's
    // pending token and its drafts) go through ONE batched step; each conversation then keeps or cuts back its own
    // window. Drafts only propose: every written token is picked from the model's own row by the request's decode
    // loop, exactly as in a round of its own.
    uint64_t   bd_turn = 0;       // the conversation that plans first, moving on a round
    bd_cost    bd_costs;          // what a round cost its conversation, for its draft policy
    bd_rows_ms bd_rows;           // what a round of a row count takes (without its draft): the fit's cost of a row
    // MAYA_NC_BATCH_FIT_CONVS=1: the fit's cost of a row from steps of one conversation count (bd_rows_ms::line_convs)
    const bool bd_fit_convs = [] { const char * e = std::getenv("MAYA_NC_BATCH_FIT_CONVS"); return e && e[0] == '1' && !e[1]; }();
    int        bd_last_convs = 0;
    // MAYA_NC_BATCH_DRAFT_STATS=1: the batched steps by their rows (count, time) and the batched drafts, a line when a
    // request ends
    const bool bd_stats = [] { const char * e = std::getenv("MAYA_NC_BATCH_DRAFT_STATS"); return e && e[0] == '1' && !e[1]; }();
    uint64_t   bd_steps[SPEC_MAX + 1]   = {};
    double     bd_step_ms[SPEC_MAX + 1] = {}, bd_round_ms[SPEC_MAX + 1] = {}, bd_draft_ms[SPEC_MAX + 1] = {};
    uint64_t   bd_chains = 0, bd_chain_steps = 0, bd_drafts_in = 0, bd_drafts_cut = 0;
    void       bd_stats_say() {
        std::string b = "nemochonk serve: batched drafting rounds by rows (rows:rounds@mean ms round = draft + step + "
                        "rest):";
        for (int r = 1; r <= SPEC_MAX; ++r) {
            if (bd_steps[r] > 0) {
                const double n = (double) bd_steps[r];
                b += strf(" %d:%llu@%.2f=%.2f+%.2f+%.2f", r, (unsigned long long) bd_steps[r], bd_round_ms[r] / n,
                          bd_draft_ms[r] / n, bd_step_ms[r] / n,
                          (bd_round_ms[r] - bd_draft_ms[r] - bd_step_ms[r]) / n);
            }
        }
        say(b);
        double     step_ms = 0.0, row_ms = 0.0;
        const bool fit = bd_fit_convs ? bd_rows.line_convs(bd_last_convs, bd_last_convs, step_ms, row_ms)
                                      : bd_rows.line(1, step_ms, row_ms);
        say(strf("nemochonk serve: batched MTP drafts: %llu chains, %llu head steps, %llu drafts proposed, %llu cut by the "
                 "fit; a row costs %s ms",
                 (unsigned long long) bd_chains, (unsigned long long) bd_chain_steps, (unsigned long long) bd_drafts_in,
                 (unsigned long long) bd_drafts_cut, fit ? num(row_ms, 2).c_str() : "(not measured)"));
    }

    // A step of one drafting conversation in a batched-drafting round: backend work that is its own alone (an append,
    // a cut-back) is counted to its usage; a failure ends it. fn returns nothing; the request may end in it.
    template <class F> void bd_own_step(mslot & s, F fn) {
        run_step(s, [&] {
            s.round_base = be.counters();
            fn();
            if (s.rid >= 0 && s.dec) {
                s.usage      = slot_usage(s);
                s.round_base = be.counters();
            }
        });
    }
    void bd_done(mslot & s) {
        s.finish = s.dec->finish_word();
        slot_end(s);
    }

    // The plans of a batched-drafting round. Every decode loop plans up to the MTP head (its prompt lookup first, as
    // alone); the loops that ask the head are drafted for in ONE backend::draft_batch(); the plans are then made and
    // their drafts fitted to the step's rows by expected value (bd_fit: the drafts most likely to be kept, while a
    // draft pays for its row). A plan that cannot ride (a carry, first positions, no verify window) is appended
    // alone, as in a round of its own. Fills the step's entries; draft_ms: the batched draft; alone: a conversation
    // appended on its own beside the step.
    struct bd_ent {
        mslot * s     = nullptr;
        int     chain = -1;     // its chain in the batched draft (-1: the head was not asked)
        bool    rides = false;  // its plan goes into the batched step
        bool    win   = false;  // ... as a verify window
    };
    void batch_draft_plan(std::vector<step_input> & items, std::vector<mslot *> & owners, std::vector<bool> & is_dec,
                          double & draft_ms, bool & alone) {
        const size_t n_slots = slots.size();
        const size_t first   = n_slots > 0 ? (size_t) (bd_turn++ % n_slots) : 0;
        const int    vw      = (int) be.info().verify_window;
        const int    cap     = vw >= 2 ? vw : 8;  // (a backend without a window takes them one by one: any cap serves)
        draft_ms = 0.0;
        alone    = false;
        std::vector<bd_ent> ents;
        int                 n_loops = 0;
        for (size_t k = 0; k < n_slots; ++k) {
            mslot & s = *slots[(first + k) % n_slots];
            if (s.rid < 0 || s.ph != mslot::ph::decode) {
                continue;
            }
            if (s.r.draft.on() && !rides(s)) {
                bd_own_step(s, [&] {
                    s.stopped_by = halted_rid(s.rid);
                    if (s.stopped_by != halt::none || out_broken) {
                        slot_end(s);
                    } else if (!s.dec) {  // a prompt just read: its loop starts on the prompt's last row
                        s.fresh = false;
                        begin_drafts(s, -1);
                        if (s.dec->done()) {
                            bd_done(s);
                        }
                    }
                });
                if (s.rid < 0 || !s.dec) {
                    continue;
                }
                ++n_loops;
            } else if (s.pending < 0 || s.dec) {
                continue;
            }
            bd_ent e;
            e.s = &s;
            ents.push_back(e);
        }
        const int n_conv = (int) ents.size();
        // a plan's inputs at most: every other conversation keeps its row. The head's chains are an even share of
        // the draft rows and one more deep (what a round with weak drafts leaves the others)
        const int each  = std::max(1, cap - (n_conv - 1));
        const int spare = std::max(0, cap - n_conv);
        const int depth = n_loops > 0 ? (spare + n_loops - 1) / n_loops + 1 : 1;
        std::vector<draft_chain> chains;
        chains.reserve(ents.size());
        for (bd_ent & e : ents) {
            mslot & s = *e.s;
            if (!s.dec) {
                continue;
            }
            bool        asked = false;
            draft_chain c;
            bd_own_step(s, [&] {
                s.dec->set_no_draft(false);
                s.dec->set_round_cap(-1);
                s.dec->set_row_cap(each);
                s.dec->set_mtp_ask_cap(depth);
                asked = s.dec->prepare_split(c);
            });
            if (s.rid >= 0 && s.dec && asked) {
                e.chain = (int) chains.size();
                chains.push_back(std::move(c));
            }
        }
        if (!chains.empty()) {
            std::string            why;
            const clk::time_point  t      = clk::now();
            const backend_counters before = be.counters();
            for (const bd_ent & e : ents) {
                if (e.chain >= 0) {
                    wd_req.store(e.s->rid);
                    break;
                }
            }
            try {
                be.draft_batch(chains);
            } catch (const std::exception & e) {
                why = e.what();
            } catch (...) {
                why = "the batched draft failed";
            }
            draft_ms = ms_between(t, clk::now());
            // the chains ran as one draft: each conversation that asked gets an equal share of what it counted
            backend_counters rest;
            rest.add_delta(before, be.counters());
            uint64_t left        = chains.size();
            int64_t  asked_steps = 0;
            for (const draft_chain & c : chains) {
                asked_steps += std::max<int32_t>(1, c.steps > 0 ? c.steps : c.n_max);
            }
            for (bd_ent & e : ents) {
                if (e.chain < 0) {
                    continue;
                }
                mslot & s = *e.s;
                const auto part = [&](uint64_t backend_counters::* f) {
                    const uint64_t x = rest.*f / left;
                    s.usage.*f += x;
                    rest.*f -= x;
                };
                part(&backend_counters::expert_hits);     part(&backend_counters::expert_lookups);
                part(&backend_counters::expert_ram_hits); part(&backend_counters::expert_ssd_hits);
                part(&backend_counters::expert_promos);   part(&backend_counters::inputs);
                --left;
                if (!why.empty()) {
                    slot_error(s, why);  // (its pick reads the decode loop: nothing of the chain is used after it)
                    continue;
                }
                draft_chain & c = chains[(size_t) e.chain];
                const int32_t steps = std::max<int32_t>(1, c.steps > 0 ? c.steps : c.n_max);
                ++bd_chains;
                bd_chain_steps += (uint64_t) steps;
                const double share = draft_ms * (double) steps / (double) std::max<int64_t>(1, asked_steps);
                bd_own_step(s, [&] { s.dec->prepare_join(c, share); });
            }
        }
        // the plans that ride, and the fit of their drafts to the step's rows
        std::vector<std::vector<float>> keep_p(ents.size());
        std::vector<bd_fit_in>          fit_in;
        std::vector<size_t>             fit_of;
        int                             base_rows = 0;
        for (size_t i = 0; i < ents.size(); ++i) {
            bd_ent & e = ents[i];
            mslot &  s = *e.s;
            if (s.rid < 0 || (!s.dec && s.pending < 0)) {
                continue;  // (ended in its draft)
            }
            if (!s.dec) {
                e.rides = true;
                ++base_rows;
                continue;
            }
            const spec_decoder::plan & p = s.dec->planned();
            e.rides = p.input.size() == 1 && p.logits == logits_mode::last && !p.verify_window;
            if (!e.rides && p.logits == logits_mode::all && p.input.size() >= 2 && p.input.size() <= (size_t) each &&
                s.dec->plan_carry() == 0 && s.dec->plan_placed() && (p.verify_window || vw < 2)) {
                e.rides = true;
                e.win   = p.verify_window;
                s.dec->plan_keep_p(keep_p[i]);
                bd_fit_in f;
                f.p      = keep_p[i].data();
                f.n      = (int) keep_p[i].size();
                f.n_free = (int) s.dec->plan_free();
                fit_in.push_back(f);
                fit_of.push_back(i);
            }
            base_rows += e.rides ? 1 : 0;
        }
        if (!fit_in.empty()) {
            std::vector<int> take;
            double           step_ms = 0.0, row_ms = 0.0;
            if (!(bd_fit_convs ? bd_rows.line_convs(base_rows, base_rows, step_ms, row_ms)
                               : bd_rows.line(base_rows, step_ms, row_ms))) {
                step_ms = row_ms = 0.0;  // (not measured yet: every draft that fits rides)
            }
            if (bd_fit_convs && bd_rows.probe_due()) {
                step_ms = row_ms = 0.0;
            }
            bd_fit(fit_in, cap, base_rows, step_ms, row_ms, take);
            int offered = 0, taken = 0;
            for (size_t j = 0; j < fit_in.size(); ++j) {
                offered += fit_in[j].n;
                taken += take[j];
            }
            bd_rows.fitted(offered, taken);
            for (size_t j = 0; j < fit_in.size(); ++j) {
                mslot & s = *ents[fit_of[j]].s;
                bd_drafts_in += (uint64_t) fit_in[j].n;
                if (take[j] < fit_in[j].n) {
                    bd_drafts_cut += (uint64_t) (fit_in[j].n - take[j]);
                    s.dec->trim_plan((size_t) take[j]);
                }
            }
        }
        for (bd_ent & e : ents) {
            mslot & s = *e.s;
            if (s.rid < 0 || (!s.dec && s.pending < 0)) {
                continue;
            }
            int32_t seq_id = -1;
            try {
                seq_id = s.cv->seq();
            } catch (const std::exception & ex) {
                slot_error(s, ex.what());
                continue;
            } catch (...) {
                slot_error(s, "could not acquire conversation sequence");
                continue;
            }
            step_input si;
            si.seq        = seq_id;
            si.logits_out = &s.logits;
            si.usage      = &s.usage;
            si.cvec       = s.cvec_on;  // each conversation with its own setting (a batch may mix them)
            si.ablate     = s.ablate_on;
            if (!s.dec) {  // the held token of a conversation that does not draft
                si.token = s.pending;
                items.push_back(si);
                owners.push_back(&s);
                is_dec.push_back(false);
                continue;
            }
            if (!e.rides) {
                alone = true;
                bd_own_step(s, [&] {
                    s.dec->run_planned();  // (a carry, first positions): its own append, the single path's
                    if (s.dec->done()) {
                        bd_done(s);
                    }
                });
                if (s.rid >= 0 && s.dec) {
                    ++s.bd_alone;
                }
                continue;
            }
            const spec_decoder::plan & p    = s.dec->planned();
            const size_t               n_in = p.input.size();
            ++(n_in > 1 ? s.bd_win : s.bd_plain);
            si.token     = p.input[0];
            si.mtp_later = true;  // (its next round drafts: the head's catch-up rides with that pass)
            if (n_in > 1) {  // the drafts after the pending token (the plan lives until its finish)
                si.more          = p.input.data() + 1;
                si.n_more        = (int32_t) (n_in - 1);
                si.verify_window = e.win;
            }
            s.nucs.clear();
            if (s.dec->nucleus_request(si.nucleus_top_k, si.nucleus_top_p, si.nucleus_min_p)) {
                si.want_nucleus = true;
                si.nucleus_out  = &s.nucs;
            }
            items.push_back(si);
            owners.push_back(&s);
            is_dec.push_back(true);
        }
    }

    // The decode phase of a turn: the held tokens in one batched step, then a token each; false when nothing decodes.
    // With MAYA_NC_PAR_DRAFT_MAX=n and more than n conversations decoding, no conversation drafts that round: every
    // one's single token goes through the batched step together (n = 0, the default: every one drafts, unchanged).
    // With MAYA_NC_BATCH_DRAFT=mtp and several conversations decoding (more than MAYA_NC_PAR_DRAFT_MAX, when that is
    // set), every one drafts and the round's verify windows share the batched step (batch_draft_plan).
    // The batch is never split - only prefill is sliced (see multi_prompt_phase). wd_req names the batch's
    // first owner during step_batch, then each fresh slot as its token is picked.
    bool multi_decode_phase() {
        int  n_dec = 0, n_active_draft = 0;
        bool any_prompt = false;
        for (auto & sp : slots) {
            const mslot & s = *sp;
            if (s.rid >= 0 && s.ph == mslot::ph::prompt) {
                any_prompt = true;
            }
            if (s.rid >= 0 && s.ph == mslot::ph::decode) {
                ++n_dec;
                n_active_draft += s.r.draft.on() ? 1 : 0;
            }
        }
        if (n_dec == 0) {
            return false;
        }
        const bool bd           = opt.batch_draft && n_active_draft > 0 && n_dec > std::max(1, opt.par_draft_max);
        const bool batch_drafts = !bd && opt.par_draft_max > 0 && n_dec > opt.par_draft_max;
        std::vector<step_input> items;
        std::vector<mslot *>    owners;
        std::vector<bool>       is_dec;  // per item: a drafting conversation's entry (else a held token)
        const clk::time_point   bd_t0 = clk::now();
        double                  bd_dms = 0.0;
        bool                    bd_alone = false;
        if (bd) {
            batch_draft_plan(items, owners, is_dec, bd_dms, bd_alone);
        }
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (bd || s.rid < 0 || s.ph != mslot::ph::decode) {
                continue;
            }
            if (batch_drafts && s.r.draft.on() && !rides(s)) {
                bool    take = false;
                int32_t tok  = -1;
                run_step(s, [&] { take = plain_draft_item(s, tok); });
                if (!take || s.rid < 0 || !s.dec) {
                    continue;
                }
                step_input si;
                si.seq        = s.cv->seq();
                si.token      = tok;
                si.logits_out = &s.logits;
                si.usage      = &s.usage;
                si.cvec       = s.cvec_on;
                si.ablate     = s.ablate_on;
                s.nucs.clear();
                if (s.dec->nucleus_request(si.nucleus_top_k, si.nucleus_top_p, si.nucleus_min_p)) {
                    si.want_nucleus = true;
                    si.nucleus_out  = &s.nucs;
                }
                items.push_back(si);
                owners.push_back(&s);
                is_dec.push_back(true);
            } else if (s.pending >= 0 && !s.dec) {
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
                si.usage      = &s.usage;
                si.cvec       = s.cvec_on;  // each conversation with its own setting (a batch may mix them)
                si.ablate     = s.ablate_on;
                items.push_back(si);
                owners.push_back(&s);
                is_dec.push_back(false);
            }
        }
        size_t bd_step_rows = 0;  // batched drafting: the step's rows (0: no step, or it failed) and its time
        double bd_sms       = 0.0;
        if (!items.empty()) {
            wd_req.store(owners[0]->rid);
            std::string           why;
            const clk::time_point t = clk::now();
            try {
                be.step_batch(items);
            } catch (const std::exception & e) {
                why = e.what();
            } catch (...) {
                why = "the batched step failed";
            }
            const double ms = ms_between(t, clk::now());
            if (!why.empty()) {
                for (mslot * s : owners) {
                    slot_error(*s, why);  // the sequences it worked on are unknown: cleared
                }
            } else {
                size_t rows = 0;
                for (const step_input & si : items) {
                    rows += (size_t) 1 + (size_t) si.n_more;
                }
                if (bd) {
                    bd_costs.observe((int) items.size(), (int) rows, ms);
                    bd_step_rows = rows;
                    bd_sms       = ms;
                }
                for (size_t i = 0; i < items.size(); ++i) {
                    mslot & s = *owners[i];
                    if (is_dec[i]) {
                        run_step(s, [&] {
                            s.round_base = be.counters();  // the batch's counters are in s.usage already
                            if (bd) {  // what its own rows added to the step; its window is cut back in the finish
                                s.dec->note_verify_ms(bd_costs.charge((int) items.size(), (int) rows, ms,
                                                                      1 + (int) items[i].n_more));
                            } else {
                                s.dec->add_verify_ms(ms / (double) items.size());
                            }
                            s.dec->finish_batched(s.logits, s.nucs);   // the summary when the backend gave one
                            if (s.dec->done()) {
                                s.finish = s.dec->finish_word();
                                slot_end(s);
                            } else {
                                s.usage = slot_usage(s);
                            }
                        });
                        continue;
                    }
                    try {
                        plain_done(s);
                    } catch (const std::exception & e) {
                        slot_error(s, e.what());
                        continue;
                    }
                }
            }
        }
        const int32_t round_cap = any_prompt ? 2 : (n_active_draft >= 4 ? 3 : (n_active_draft >= 2 ? 4 : -1));
        for (auto & sp : slots) {
            mslot & s = *sp;
            if (s.rid < 0 || s.ph != mslot::ph::decode || rides(s)) {
                continue;
            }
            if (s.r.draft.on()) {
                if (!batch_drafts && !bd) {
                    run_step(s, [&] { draft_step(s, round_cap); });
                }
            } else if (s.fresh) {
                run_step(s, [&] { decode_step(s); });
            }
        }
        if (bd && bd_step_rows > 0 && bd_step_rows <= (size_t) SPEC_MAX) {
            // what the round took by its step's rows: the fit's cost of a row (the batched draft is not a row's
            // cost: it is left out). A round that paid a warm-up (a graph's capture) or held an append of its own is
            // left out.
            const double round_ms = ms_between(bd_t0, clk::now());
            if (!be.last_step_warmup() && !bd_alone) {
                if (bd_fit_convs) {
                    bd_rows.observe((int) items.size(), (int) bd_step_rows, round_ms - bd_dms);
                    bd_last_convs = (int) items.size();
                } else {
                    bd_rows.observe((int) bd_step_rows, round_ms - bd_dms);
                }
                ++bd_steps[bd_step_rows];
                bd_step_ms[bd_step_rows]  += bd_sms;
                bd_round_ms[bd_step_rows] += round_ms;
                bd_draft_ms[bd_step_rows] += bd_dms;
            }
        }
        return true;
    }

    // A turn: legacy is a prompt chunk each, then the held tokens in one batched step, then a token
    // each. With MAYA_NC_PREFILL_INTERLEAVE and a conversation decoding: one reading conversation's chunk a turn
    // (in turn), then decode rounds. With MAYA_NC_DECODE_FIRST the decode phase runs first, so decoding slots advance
    // one token per round regardless of how much prompt work the budget admits behind them.
    void multi_round() {
        if (opt.interleave_tokens >= 0) {
            bool decoding = false;
            for (auto & sp : slots) {
                decoding = decoding || (sp->rid >= 0 && sp->ph == mslot::ph::decode);
            }
            int    rounds  = 1;
            double turn_ms = 0.0;
            if (decoding) {
                mslot * pick = nullptr;
                for (size_t k = 0; k < slots.size() && pick == nullptr; ++k) {
                    mslot & s = *slots[(il_next + k) % slots.size()];
                    if (s.rid >= 0 && s.ph == mslot::ph::prompt && !share_waits(s)) {
                        pick    = &s;
                        il_next = (il_next + k + 1) % slots.size();
                    }
                }
                if (pick != nullptr) {
                    const clk::time_point t = clk::now();
                    run_step(*pick, [&] { (void) prompt_step(*pick, opt.interleave_tokens); });
                    turn_ms = ms_between(t, clk::now());
                    rounds  = opt.interleave_rounds;
                }
            } else {
                multi_prompt_phase();
            }
            const double gap_ms = opt.interleave_pct > 0 && turn_ms > 0.0
                                      ? turn_ms * (double) opt.interleave_pct / (double) (100 - opt.interleave_pct) : 0.0;
            const clk::time_point d0 = clk::now();
            for (int r = 0; r < 4096; ++r) {
                if (out_broken || !multi_decode_phase()) {
                    break;
                }
                if (r + 1 >= rounds && ms_between(d0, clk::now()) >= gap_ms) {
                    break;
                }
            }
        } else if (sched_decode_first) {
            (void) multi_decode_phase();
            multi_prompt_phase();
        } else {
            bool prompting = false;
            for (auto & sp : slots) {
                prompting = prompting || (sp->rid >= 0 && sp->ph == mslot::ph::prompt);
            }
            const clk::time_point t_prompt = clk::now();
            multi_prompt_phase();
            const clk::time_point t_decode = clk::now();
            // the decoding slots get sched_par_share times as long as this round's prompt chunks took; a new
            // request that waits ends it, so it waits no longer than for the chunk itself
            const double budget_ms = prompting ? sched_par_share * ms_between(t_prompt, t_decode) : 0.0;
            bool         decoding  = true;
            do {
                (void) multi_decode_phase();
                decoding = false;
                for (auto & sp : slots) {
                    decoding = decoding || (sp->rid >= 0 && sp->ph == mslot::ph::decode);
                }
            } while (decoding && !out_broken && !ch->waiting() && ms_between(t_decode, clk::now()) < budget_ms);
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
        // the prompt's layout (3.3): validate pictures and token spans before taking the slot; encoding runs in
        // prompt_step once s.reused is known so pictures covered by reused KV skip the vision tower.
        s.plan                     = prompt_plan();
        const std::string plan_why = plan_prompt_layout(s.r, s.plan);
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
        s.usage     = {};
        s.stat_prev = {};
        s.stat_gen0 = 0;
        s.finish    = "cancel";
        s.err.clear();
        s.stopped_by = halt::none;
        s.want_lp      = s.r.logprobs >= 0;
        s.think_open   = s.r.think_end >= 0 && s.r.think_open < 0;
        s.think_closed = false;
        s.think_n      = 0;
        s.soft_close   = false;
        s.think_prev   = s.r.ids.empty() ? -1 : s.r.ids.back();
        s.st_written.clear();
        s.st_on = !s.r.starts.empty();
        // steering (PARITY.md rows control-vectors, ablation), the single path's rule: a loaded vector or direction is
        // on by the request's key, the direction's absent key by --ablate-default
        s.cvec_on   = opt.cvec_loaded && s.r.cvec;
        s.ablate_on = opt.ablate_loaded && (s.r.has_ablate ? s.r.ablate : opt.ablate_default);
        s.snap_at.clear();
        s.pending = -1;
        s.ride_left = 0;
        s.fresh   = false;
        s.dec.reset();
        s.ph      = mslot::ph::prompt;
        s.used    = ++use_clock;
        s.arrive  = ++arrive_clock;
        s.wait_on = -1;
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
                if (prealloc_next > 0 && prealloc_next < slots.size()) {   // idle: make the next state
                    const size_t          i = prealloc_next++;
                    const clk::time_point t = clk::now();
                    try {
                        slots[i]->cv->seq();
                        say(strf("maya-nemochonk: conversation state %zu made while idle in %s ms", i,
                                 num(ms_between(t, clk::now()), 1).c_str()));
                    } catch (const std::exception & e) {
                        say(std::string("maya-nemochonk: conversation state not made while idle (made on first "
                                        "use): ") + one_line(e.what()));
                    }
                    continue;   // a request that came meanwhile is read first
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
    nc::startup_phase("saved conversations restored (slot file)");
    // MAYA_NC_SEQ_PREALLOC=1 (opt-in, default 0): conversation state(s) made before READY (unset: on first use),
    // so a first request does not wait for its state (pinned host KV) to be allocated. After the file's restore,
    // which makes the sequences it fills; a sequence made here is kept by every later clear (convo::drop clears it).
    {
        const char * pe = std::getenv("MAYA_NC_SEQ_PREALLOC");
        if (pe != nullptr && std::string(pe) == "1") {
            const clk::time_point t = clk::now();
            // with several conversations, only the first state before READY; the rest are made by the worker
            // while it is idle (one at a time, between waits), or on first use by a request that comes sooner
            // (MAYA_NC_SEQ_PREALLOC_BG=0: all of them before READY, as before)
            const char * bg = std::getenv("MAYA_NC_SEQ_PREALLOC_BG");
            const bool   in_bg = P.n_par > 1 && !(bg != nullptr && std::string(bg) == "0");
            try {
                int made = 1;
                if (P.n_par > 1) {
                    if (in_bg) {
                        P.slots[0]->cv->seq();
                        P.prealloc_next = 1;
                    } else {
                        for (auto & sp : P.slots) {
                            sp->cv->seq();
                        }
                        P.prealloc_next = P.slots.size();
                        made = P.n_par;
                    }
                } else {
                    P.cv.seq();
                }
                P.say(strf("maya-nemochonk: %d conversation state(s) allocated before READY in %s ms%s "
                           "(MAYA_NC_SEQ_PREALLOC=1)", made,
                           num(ms_between(t, clk::now()), 1).c_str(),
                           in_bg ? strf("; %d more made while idle after READY (MAYA_NC_SEQ_PREALLOC_BG=0: all before)",
                                        P.n_par - 1).c_str() : ""));
                nc::startup_phase("conversation states preallocated");
            } catch (const std::exception & e) {
                P.say(std::string("maya-nemochonk: conversation states not allocated before READY (made on first "
                                  "use): ") + one_line(e.what()));
            }
        }
    }
    std::string s;
    for (const std::string & l : serve_info_lines(P.be, P.opt)) {
        s += l + "\n";
    }
    for (const std::string & l : P.be.vram_report(P.n_ctx)) {
        s += l + "\n";
    }
    s += serve_ready_line(P.be, P.opt) + "\n";
    nc::startup_phase("READY");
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
