// Project Maya - qwen4moe
//
// The protocol loop (q4_serve.h; docs/qwen4moe/PROTOCOL.md). The reader thread applies the control lines and queues
// the rest; the worker answers the queue in order and is the only writer of the protocol stream.

#include "q4_serve.h"

#include "q4_sampler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <istream>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef Q4_VERSION
#define Q4_VERSION "0.1.0-dev"
#endif

namespace q4 {

const char * engine_version() {
    return Q4_VERSION;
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

// a float, the whole string (strtod's forms: 0.8, 1e-05, inf, nan)
bool to_f64(const std::string & s, double & v) {
    if (s.empty() || is_space(s[0])) {
        return false;
    }
    char * end = nullptr;
    v          = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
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
    int64_t              max_new = 0;
    std::vector<int32_t> ids;
    int64_t              n_ids = 0;  // the DONE's prompt_tokens for a refusal: 0 while the ids are not counted
    sampling_params      sp;
    bool                 has_seed     = false;
    uint64_t             seed         = 0;
    int64_t              think_budget = -1;  // -1: none
    int32_t              think_end    = -1;  // -1: none
    std::vector<int32_t> stop_ids;
    int32_t              logprobs = -1;      // -1: no LP lines

    void reset() {
        geni    = false;
        max_new = 0;
        ids.clear();
        n_ids = 0;
        sp    = sampling_params();
        has_seed     = false;
        seed         = 0;
        think_budget = -1;
        think_end    = -1;
        stop_ids.clear();
        logprobs = -1;
    }
};

// Parses a GEN / GENI line into r. Returns "" or the reason it is refused (one sentence for the ERR line).
std::string parse_gen(const std::string & line, uint32_t n_vocab, int logprobs_max, std::vector<field> & f,
                      gen_req & r) {
    r.reset();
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
    if (!to_i64(f[1].b, f[1].e, r.max_new)) {
        return strf("max_new '%.*s' is not a whole number", (int) std::min<ptrdiff_t>(f[1].e - f[1].b, 40), f[1].b);
    }
    if (r.max_new < 1) {
        return strf("max_new must be at least 1, not %lld", (long long) r.max_new);
    }
    if (r.geni) {
        return "GENI: this engine reads no pictures (it has no vision tower, INFO vision=none); send the prompt with GEN";
    }
    const size_t keys_end = f.size() - 1;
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
        double  d = 0.0;
        int64_t v = 0;
        auto    real = [&]() { return to_f64(val, d) && std::isfinite(d); };
        auto    whole = [&]() { return to_i64(val.data(), val.data() + val.size(), v); };

        if (k == "temperature") {
            if (!real()) {
                return bad("a finite number is needed");
            }
            r.sp.temperature = (float) d;
        } else if (k == "top_p") {
            if (!real()) {
                return bad("a finite number is needed");
            }
            r.sp.top_p = (float) d;
        } else if (k == "min_p") {
            if (!real()) {
                return bad("a finite number is needed");
            }
            r.sp.min_p = (float) d;
        } else if (k == "top_k") {
            if (!whole() || v < INT32_MIN || v > INT32_MAX) {
                return bad("a whole number is needed");
            }
            r.sp.top_k = (int32_t) v;
        } else if (k == "seed") {
            if (!whole() || v < 0) {
                return bad("a whole number >= 0 is needed");
            }
            r.has_seed = true;
            r.seed     = (uint64_t) v;
        } else if (k == "penalty_repeat") {
            if (!real()) {
                return bad("a finite number is needed");
            }
            r.sp.repeat_penalty = (float) d;
        } else if (k == "penalty_freq") {
            if (!real()) {
                return bad("a finite number is needed");
            }
            r.sp.frequency_penalty = (float) d;
        } else if (k == "penalty_present") {
            if (!real()) {
                return bad("a finite number is needed");
            }
            r.sp.presence_penalty = (float) d;
        } else if (k == "penalty_last_n") {
            if (!whole() || v < -1 || v > INT32_MAX) {
                return bad("a whole number >= -1 is needed");
            }
            r.sp.penalty_last_n = (int32_t) v;
        } else if (k == "think_budget") {
            if (!whole() || v < 0) {
                return bad("a whole number >= 0 is needed");
            }
            r.think_budget = v;
        } else if (k == "think_end") {
            if (!whole() || v < 0 || v >= (int64_t) n_vocab) {
                return bad(strf("a token id of the vocabulary (0..%u) is needed", n_vocab - 1).c_str());
            }
            r.think_end = (int32_t) v;
        } else if (k == "logprobs") {
            if (logprobs_max <= 0) {
                return bad("this engine writes no LP lines (no INFO logprobs)");
            }
            if (!whole() || v < 0 || v > logprobs_max) {
                return bad(strf("a whole number from 0 to %d is needed", logprobs_max).c_str());
            }
            r.logprobs    = (int32_t) v;
            r.sp.logprobs = (int32_t) v;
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
                r.sp.logit_bias.emplace_back((int32_t) id, (float) b);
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
        }
        // any other key: a later one or another engine's (3.2): ignored
    }
    for (size_t i = 0; i < r.ids.size(); ++i) {
        if (r.ids[i] < 0 || (uint32_t) r.ids[i] >= n_vocab) {
            return strf("the prompt's id %d (number %zu) is outside the vocabulary (0..%u)", r.ids[i], i + 1,
                        n_vocab - 1);
        }
    }
    return "";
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
        int64_t     index = 0;  // a GEN / GENI: its number (1, 2, ...); 0 for another line
    };

    std::mutex              m;
    std::condition_variable cv;
    std::deque<item>        q;
    bool                    ended     = false;  // QUIT or the end of input: nothing comes after what q holds
    int64_t                 gens_read = 0;      // GEN / GENI lines read
    int64_t                 dones     = 0;      // the highest request number whose DONE is written

    // set by the reader, read by the worker between steps: the request number each control line is for
    std::atomic<int64_t> stop_at{0};
    std::atomic<int64_t> pause_at{0};
    std::atomic<int64_t> wrap_at{0};
    std::atomic<bool>    pause_keep{false};
    std::atomic<int>     ending{0};  // 1: QUIT, 2: the end of input
    std::atomic<bool>    reader_done{false};

    void push(std::string && line, bool gen) {
        std::lock_guard<std::mutex> lk(m);
        item                        it;
        it.line  = std::move(line);
        it.index = gen ? ++gens_read : 0;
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

    void done(int64_t index) {
        std::lock_guard<std::mutex> lk(m);
        dones = std::max(dones, index);
    }
};

void reader_main(std::shared_ptr<channel> ch, std::istream * in) {
    std::string line;
    int         how = 2;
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
            ch->control(halt::stop, false);  // (`STOP <rid>` of several conversations: one is all there is)
        } else if (word == "PAUSE") {
            const bool keep = line.find(" keep", e) != std::string::npos || line.find("\tkeep", e) != std::string::npos;
            ch->control(keep ? halt::pause_keep : halt::pause, false);
        } else if (word == "WRAP") {
            ch->control(halt::none, true);
        } else if (word == "QUIT") {
            how = 1;
            break;
        } else {
            ch->push(std::move(line), word == "GEN" || word == "GENI");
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

}  // namespace

std::vector<std::string> serve_info_lines(const backend & be, const serve_options & opt) {
    const backend_info & bi = be.info();
    std::vector<std::string> out;
    out.push_back(strf("INFO engine=%s engine_kind=qwen4moe arch=%s context=%lld kv=%s cpu_threads=%d",
                       token_safe(engine_version()).c_str(), token_safe(opt.arch).c_str(),
                       (long long) context_of(be, opt), token_safe(opt.kv).c_str(), std::max(1, bi.n_threads)));
    std::string l = strf("INFO experts=%llu expert_slots=%llu ram_slots=%llu vision=none spec=%s mtp=%d logit_bias=1",
                         (unsigned long long) bi.experts_total, (unsigned long long) bi.experts_vram,
                         (unsigned long long) bi.experts_ram, token_safe(opt.spec).c_str(), opt.mtp ? 1 : 0);
    if (opt.logprobs_max > 0) {
        l += strf(" logprobs=%d", opt.logprobs_max);
    }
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
    return strf("READY %lld stop pause", (long long) context_of(be, opt));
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
    logprob_out          lp;
    std::vector<uint8_t> end_mask;  // 1: the end set; 2: a request's stop_ids
    std::string          buf;

    // the conversation cache (7.2)
    struct snap {
        int32_t  id   = -1;
        int64_t  pos  = 0;
        uint64_t used = 0;
    };
    int32_t              seq = -1;
    std::vector<int32_t> live;  // the inputs the sequence holds
    std::vector<snap>    snaps;
    uint64_t             tick = 0;

    impl(backend & b, const serve_options & o, std::istream & i, std::ostream & w, std::ostream & l) :
        be(b),
        opt(o),
        in(i),
        out(w),
        log(l),
        smp((int32_t) std::max<uint32_t>(1, b.info().n_vocab)) {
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
    }

    // --- output ----------------------------------------------------------------------------------------------
    void emit(const std::string & s) {
        out.write(s.data(), (std::streamsize) s.size());
        out.flush();
        if (!out) {
            out_broken = true;
        }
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

    // --- the cache -------------------------------------------------------------------------------------------
    void snaps_free_above(int64_t p) {
        for (size_t i = 0; i < snaps.size();) {
            if (snaps[i].pos > p) {
                be.rp_free(snaps[i].id);
                snaps.erase(snaps.begin() + (ptrdiff_t) i);
            } else {
                ++i;
            }
        }
    }

    void snap_add(const restore_point & rp) {
        for (size_t i = 0; i < snaps.size(); ++i) {
            if (snaps[i].pos == rp.pos) {  // (a newer copy of the same state)
                be.rp_free(snaps[i].id);
                snaps.erase(snaps.begin() + (ptrdiff_t) i);
                break;
            }
        }
        snaps.push_back(snap{rp.id, rp.pos, ++tick});
        while (!snaps.empty() && (int64_t) snaps.size() > (int64_t) std::max(0, opt.snapshots_max)) {
            size_t lru = 0;
            for (size_t i = 1; i < snaps.size(); ++i) {
                if (snaps[i].used < snaps[lru].used) {
                    lru = i;
                }
            }
            be.rp_free(snaps[lru].id);
            snaps.erase(snaps.begin() + (ptrdiff_t) lru);
        }
    }

    bool snap_at(int64_t p) const {
        for (const snap & s : snaps) {
            if (s.pos == p) {
                return true;
            }
        }
        return false;
    }

    // Where restore points are taken while ids[from..] is read: every snapshot_every inputs (the last
    // snapshots_max - 1 of those) and len - 1.
    void snap_plan(int64_t n, int64_t from, std::vector<int64_t> & at) const {
        at.clear();
        if (opt.snapshots_max <= 0) {
            return;
        }
        const int64_t last = n - 1;
        if (opt.snapshot_every > 0) {
            for (int64_t p = (from / opt.snapshot_every + 1) * opt.snapshot_every; p < last; p += opt.snapshot_every) {
                at.push_back(p);
            }
            const size_t keep = (size_t) std::max(0, opt.snapshots_max - 1);
            if (at.size() > keep) {
                at.erase(at.begin(), at.end() - (ptrdiff_t) keep);
            }
        }
        if (last > from) {
            at.push_back(last);
        }
    }

    // Brings the sequence to the longest usable prefix of ids that is shorter than ids; returns its length.
    int64_t cache_prepare(const std::vector<int32_t> & ids) {
        if (seq < 0) {
            seq = be.seq_new();
            live.clear();
        }
        const int64_t n   = (int64_t) ids.size();
        const int64_t m   = std::min<int64_t>((int64_t) live.size(), n);
        int64_t       lcp = 0;
        while (lcp < m && live[(size_t) lcp] == ids[(size_t) lcp]) {
            ++lcp;
        }
        if (lcp == (int64_t) live.size() && lcp < n) {
            return lcp;  // the live state goes on (pattern 2), or an empty sequence
        }
        snap * best = nullptr;
        for (snap & s : snaps) {
            if (s.pos <= lcp && s.pos < n && (best == nullptr || s.pos > best->pos)) {
                best = &s;
            }
        }
        if (best != nullptr) {
            const int64_t p = best->pos;
            be.seq_restore(seq, best->id);
            best->used = ++tick;
            live.resize((size_t) p);
            snaps_free_above(p);
            return p;
        }
        be.seq_clear(seq);
        live.clear();
        snaps_free_above(-1);
        return 0;
    }

    // after a failure: nothing of the conversation is trusted
    void cache_drop() {
        live.clear();
        try {
            snaps_free_above(-1);
        } catch (...) {
            snaps.clear();
        }
        if (seq >= 0) {
            try {
                be.seq_clear(seq);
            } catch (...) {
                try {
                    be.seq_free(seq);
                } catch (...) {
                }
                seq = -1;  // a new one on the next request
            }
        }
    }

    // --- requests --------------------------------------------------------------------------------------------
    void refuse(const std::string & why, int64_t n_ids, int64_t idx) {
        const std::string msg = one_line(why);
        say("qwen4moe serve: refused a request: " + msg);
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

    void lp_line(int32_t tok) {
        buf += strf("LP %d %s", tok, std::isfinite(lp.logprob) ? num(lp.logprob, 6).c_str() : "-9999");
        for (const auto & a : lp.top) {
            buf += strf(" %d:%s", a.first, std::isfinite(a.second) ? num(a.second, 6).c_str() : "-9999");
        }
        buf += '\n';
    }

    void gen(const std::string & line, int64_t idx) {
        const clk::time_point t0 = clk::now();
        gen_req &             r  = req;
        std::string           why = parse_gen(line, n_vocab, opt.logprobs_max, fields, r);
        if (why.empty() && (int64_t) r.ids.size() + r.max_new + 8 > n_ctx) {
            why = strf("the prompt's %lld tokens and max_new %lld need %lld positions with 8 kept free; the context "
                       "holds %lld", (long long) r.ids.size(), (long long) r.max_new,
                       (long long) ((int64_t) r.ids.size() + r.max_new + 8), (long long) n_ctx);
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

        const int64_t          n = (int64_t) r.ids.size();
        const backend_counters c0 = be.counters();
        int64_t                n_gen = 0, reused = 0, read = 0;
        double                 prompt_ms = 0.0, decode_ms = 0.0;
        const char *           finish = "cancel";
        halt                   stopped_by = halt::none;
        std::string            err;
        clk::time_point        t_dec = t0;
        const bool             want_lp = r.logprobs >= 0;

        for (int32_t id : r.stop_ids) {
            if (end_mask[(size_t) id] == 0) {
                end_mask[(size_t) id] = 2;
            }
        }

        try {
            stopped_by = halted(idx);  // a STOP that came with its GEN: nothing is read
            if (stopped_by == halt::none) {
                reused = cache_prepare(r.ids);

                // the prompt (one PP line per step; the control lines looked at between steps)
                append_options ao;
                ao.logits     = logits_mode::last;
                ao.logits_out = &logits;
                ao.chunk      = opt.prefill_chunk;
                snap_plan(n, reused, ao.snap_at);
                if (reused > 0 && reused == n - 1 && opt.snapshots_max > 0 && !snap_at(reused)) {
                    snap_add(be.rp_take(seq));  // len - 1, when the live state ended right there
                }
                ao.progress = [&](int64_t done, int64_t) {
                    const double ms = ms_between(t0, clk::now());
                    emit(strf("PP %lld %lld %s %s %lld\n", (long long) (reused + done), (long long) n,
                              num(ms, 1).c_str(), num(ms > 0.0 ? (double) done * 1000.0 / ms : 0.0, 1).c_str(),
                              (long long) reused));
                    stopped_by = halted(idx);
                    return stopped_by == halt::none && !out_broken;
                };
                seq_input pin;
                pin.n      = n - reused;
                pin.tokens = r.ids.data() + reused;
                logits.clear();
                const append_result ar = be.append(seq, pin, ao);
                live.insert(live.end(), r.ids.begin() + (ptrdiff_t) reused,
                            r.ids.begin() + (ptrdiff_t) (reused + ar.n_done));
                for (const restore_point & rp : ar.snaps) {
                    snap_add(rp);
                }
                read      = ar.n_done;
                prompt_ms = ms_between(t0, clk::now());
                t_dec     = clk::now();

                if (stopped_by == halt::none && ar.n_done == pin.n) {
                    if (logits.size() != n_vocab) {
                        throw error(strf("the backend gave %zu logits for a vocabulary of %u", logits.size(),
                                         n_vocab));
                    }
                    if (!finite_row()) {
                        cache_drop();
                        throw error(strf("non-finite logits (NaN or infinity) after the prompt's %lld tokens: the "
                                         "conversation's state was dropped", (long long) n));
                    }
                    smp.accept(r.ids.data(), r.ids.size());

                    // the answer
                    bool think_open = r.think_end >= 0;
                    for (;;) {
                        int32_t tok    = -1;
                        bool    forced = false;
                        if (think_open && ((r.think_budget >= 0 && n_gen >= r.think_budget) ||
                                           ch->wrap_at.load() == idx)) {
                            tok    = r.think_end;  // the budget is spent, or WRAP: close the reasoning now (6.2)
                            forced = true;
                        } else {
                            tok = smp.sample(logits.data(), want_lp ? &lp : nullptr);
                            if (tok < 0) {
                                throw error("every token is banned (logit_bias): nothing can be written");
                            }
                        }
                        if (forced && want_lp) {
                            smp.logprobs(logits.data(), tok, lp);
                        }
                        smp.accept(tok);
                        ++n_gen;
                        if (tok == r.think_end) {
                            think_open = false;
                        }
                        buf.clear();
                        buf += strf("T %d\n", tok);
                        if (want_lp) {
                            lp_line(tok);
                        }
                        if (opt.stat_every > 0 && n_gen % opt.stat_every == 0) {
                            const double ms = ms_between(t_dec, clk::now());
                            buf += strf("STAT tok_s=%s ms_tok=%s\n",
                                        num(ms > 0.0 ? (double) n_gen * 1000.0 / ms : 0.0, 2).c_str(),
                                        num(ms / (double) n_gen, 3).c_str());
                        }
                        emit(buf);
                        if (end_mask[(size_t) tok]) {
                            finish = "stop";
                            break;
                        }
                        if (n_gen >= r.max_new) {
                            finish = "length";
                            break;
                        }
                        stopped_by = halted(idx);
                        if (stopped_by != halt::none || out_broken) {
                            break;
                        }
                        seq_input one;
                        one.n      = 1;
                        one.tokens = &tok;
                        append_options ad;
                        ad.logits     = logits_mode::last;
                        ad.logits_out = &logits;
                        be.append(seq, one, ad);
                        live.push_back(tok);
                        if (logits.size() != n_vocab || !finite_row()) {
                            const int64_t at = (int64_t) live.size();
                            cache_drop();
                            throw error(strf("non-finite logits (NaN or infinity) at position %lld: the "
                                             "conversation's state was dropped", (long long) at));
                        }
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
            cache_drop();
            finish = "cancel";
        }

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
        say(strf("qwen4moe serve: prompt %lld tokens (%lld reused) in %s ms, %s tok/s; decode %lld tokens in %s ms, "
                 "%s tok/s; %s", (long long) n, (long long) reused, num(prompt_ms, 1).c_str(),
                 num(prompt_ms > 0.0 ? (double) read * 1000.0 / prompt_ms : 0.0, 1).c_str(), (long long) n_gen,
                 num(decode_ms, 1).c_str(), num(decode_ms > 0.0 ? (double) n_gen * 1000.0 / decode_ms : 0.0, 1).c_str(),
                 fin.c_str()));
        std::string tail;
        if (!err.empty()) {
            say("maya-qwen4moe: error: " + one_line(err));
            tail = "ERR " + one_line(err) + "\n";
        }
        tail += strf("DONE %lld %lld %s %s %s 0 0 %lld %llu %llu\n", (long long) n_gen, (long long) n,
                     num(prompt_ms, 1).c_str(), num(decode_ms, 1).c_str(), finish, (long long) reused,
                     (unsigned long long) (c1.expert_hits - c0.expert_hits),
                     (unsigned long long) (c1.expert_lookups - c0.expert_lookups));
        emit(tail);
        ch->done(idx);
    }

    int work() {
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
    P.say(strf("maya-qwen4moe: session is up (serve, context %lld)", (long long) P.n_ctx));
    std::string s;
    for (const std::string & l : serve_info_lines(P.be, P.opt)) {
        s += l + "\n";
    }
    s += serve_ready_line(P.be, P.opt) + "\n";
    P.emit(s);
    if (P.out_broken) {
        return 1;
    }

    P.in.tie(nullptr);  // the reader must not flush `out` behind the worker's back
    std::thread rd(reader_main, P.ch, &P.in);
    const int rc = P.work();
    if (P.ch->reader_done.load() || !P.out_broken) {
        rd.join();
    } else {
        rd.detach();  // blocked on the input; the caller ends the process
    }
    return rc;
}

}  // namespace q4
