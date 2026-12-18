// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - common/speculative.cpp (the draft-mtp sampler, checked
// in the mtp part); every other part checks properties of the reference engine itself.
//
// Tests for the FP32 CPU reference forward pass (src/qwen4moe/q4_ref.cpp), on the tiny models in bench/qwen4moe
// (tools/qwen4/make_tiny_gguf.py). Each part skips, with a note, when its files are absent. The comparison with
// llama.cpp's own dumps (tests/qwen4moe/oracle) is tests/qwen4moe/test_oracle.cpp.
//   batch      a prompt in one call, token by token, in uneven chunks, in micro-batches of 8 and of 3, on 1, 2 and 3
//              threads: the same logits, bit for bit (every output element is computed in one fixed order)
//   positions  explicit positions equal the implicit ones; the prompt moved by 101 positions agrees to rounding
//   seq2       two sequences interleaved in one call equal each sequence run alone
//   state      seq_copy, seq_save/seq_load and seq_clear: the continuation equals the uninterrupted run, the bytes
//              round-trip, and truncated, corrupt or foreign states are refused without touching the target
//   embd       embedding rows equal to the token embeddings give the token logits (models without PLE; with PLE an
//              embedding row hashes as the image token); a picture span (rows sharing t) chunks consistently
//   mtp        the draft is the chain of mtp_step under the draft-mtp sampler, is repeatable (the MTP cache is rolled
//              back), does not depend on how the prompt was batched, follows an accepted token as a fresh run does,
//              and survives seq_save/seq_load and seq_copy
//   inputs     bad spans, options and sequence ids throw before any state changes
//   dumps      activations are reported under llama.cpp's cb_eval names; result_output equals the returned logits
//   quant      every quantized q4tiny-wide variant: batch equals token by token; its distance to the F32 model
// Usage:
//   test_ref              everything (from the repository root, as ctest runs it)
//   test_ref FILE.gguf    the engine parts on FILE

#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

// as CHECK, with a printf-style note
#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

using vecf  = std::vector<float>;
using veci  = std::vector<int32_t>;
using bytes = std::vector<uint8_t>;
using clk   = std::chrono::steady_clock;

double seconds_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

bool exists(const std::string & p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

// ---------------------------------------------------------------------------------------------------------------
// comparisons

struct diff {
    bool   same_size = true;
    size_t n_diff    = 0;    // elements that are not equal (a NaN never is)
    double max_abs   = 0.0;  // max |a - b|
    double max_rel   = 0.0;  // max_abs / max |a|
    double rms_rel   = 0.0;  // sqrt(sum (a - b)^2 / sum a^2)
};

diff compare(const vecf & a, const vecf & b) {
    diff d;
    if (a.size() != b.size()) {
        d.same_size = false;
        d.n_diff    = std::max(a.size(), b.size());
        d.max_abs   = std::numeric_limits<double>::infinity();
        d.max_rel   = d.max_abs;
        d.rms_rel   = d.max_abs;
        return d;
    }
    bool   nan  = false;
    double amax = 0.0, se = 0.0, sa = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i])) {
            ++d.n_diff;
        }
        const double e = std::fabs((double) a[i] - (double) b[i]);
        if (std::isnan(e)) {
            nan = true;
        } else {
            d.max_abs = std::max(d.max_abs, e);
            se += e * e;
        }
        amax = std::max(amax, std::fabs((double) a[i]));
        sa += (double) a[i] * (double) a[i];
    }
    if (nan) {
        d.max_abs = std::numeric_limits<double>::quiet_NaN();
        se        = d.max_abs;
    }
    d.max_rel = amax > 0.0 ? d.max_abs / amax : d.max_abs;
    d.rms_rel = sa > 0.0 ? std::sqrt(se / sa) : std::sqrt(se);
    return d;
}

bool identical(const diff & d) {
    return d.same_size && d.n_diff == 0;
}

void report(const std::string & tag, const std::string & what, const diff & d, size_t n) {
    std::printf("  %-8s %-50s max_abs %-9.3g rel %-9.3g (%zu of %zu differ)\n", tag.c_str(), what.c_str(), d.max_abs,
                d.max_rel, d.n_diff, n);
}

// bit-identical to the reference run
void expect_same(const std::string & tag, const std::string & what, const vecf & ref, const vecf & got) {
    const diff d = compare(ref, got);
    report(tag, what, d, ref.size());
    CHECKF(identical(d), "%s: %s differs from the reference run", tag.c_str(), what.c_str());
}

bool all_finite(const vecf & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

float max_abs_value(const vecf & v) {
    float m = 0.0f;
    for (float x : v) {
        m = std::max(m, std::fabs(x));
    }
    return m;
}

// the first index of the largest value
int32_t argmax(const float * x, int64_t n) {
    int32_t best = 0;
    for (int64_t i = 1; i < n; ++i) {
        if (x[i] > x[best]) {
            best = (int32_t) i;
        }
    }
    return best;
}

int32_t argmax(const vecf & x) {
    return argmax(x.data(), (int64_t) x.size());
}

// rows whose largest logit is at the same index
size_t same_top1(const vecf & a, const vecf & b, int64_t n_vocab) {
    size_t n = 0;
    for (size_t r = 0; r + (size_t) n_vocab <= std::min(a.size(), b.size()); r += (size_t) n_vocab) {
        n += argmax(a.data() + r, n_vocab) == argmax(b.data() + r, n_vocab) ? 1 : 0;
    }
    return n;
}

vecf cat(const vecf & a, const vecf & b) {
    vecf r = a;
    r.insert(r.end(), b.begin(), b.end());
    return r;
}

vecf rows_of(const vecf & L, int64_t r0, int64_t r1, int64_t n_vocab) {
    return vecf(L.begin() + r0 * n_vocab, L.begin() + r1 * n_vocab);
}

// ---------------------------------------------------------------------------------------------------------------
// inputs

veci make_prompt(int64_t n, uint32_t n_vocab, uint64_t seed, int32_t eos, int64_t eos_at) {
    veci     t((size_t) n);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 12345u;
    for (int64_t i = 0; i < n; ++i) {
        x             = x * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i] = (int32_t) ((x >> 33) % n_vocab);
    }
    if (eos >= 0 && eos_at >= 0 && eos_at < n) {
        t[(size_t) eos_at] = eos;
    }
    return t;
}

// n rows of n_embd values in [-0.1, 0.1)
vecf make_rows(int64_t n, int64_t n_embd, uint64_t seed) {
    vecf     e((size_t) (n * n_embd));
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 777u;
    for (float & v : e) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v = ((float) ((x >> 40) & 0xFFFF) / 65536.0f - 0.5f) * 0.2f;
    }
    return e;
}

q4::ref_options opts(int n_threads = 2, uint32_t n_ubatch = 512, bool mtp = false) {
    q4::ref_options o;
    o.n_threads = n_threads;
    o.n_ubatch  = n_ubatch;
    o.mtp       = mtp;
    return o;
}

q4::ref_span tok_span(int32_t         seq,
                      const int32_t * toks,
                      int64_t         n,
                      q4::ref_logits  lg  = q4::ref_logits::all,
                      const int32_t * pos = nullptr) {
    q4::ref_span sp;
    sp.seq    = seq;
    sp.n      = n;
    sp.tokens = toks;
    sp.pos    = pos;
    sp.logits = lg;
    return sp;
}

q4::ref_span emb_span(int32_t         seq,
                      const float *   rows,
                      int64_t         n,
                      const int32_t * pos4,
                      q4::ref_logits  lg = q4::ref_logits::all) {
    q4::ref_span sp;
    sp.seq    = seq;
    sp.n      = n;
    sp.embd   = rows;
    sp.pos    = pos4;
    sp.logits = lg;
    return sp;
}

// the logits of every row of toks, fed to seq in calls of the given sizes (the last size repeats)
vecf run_calls(q4::ref_engine & e, int32_t seq, const veci & toks, const std::vector<int64_t> & sizes) {
    vecf    out;
    size_t  k = 0;
    int64_t i = 0;
    while (i < (int64_t) toks.size()) {
        const int64_t n = std::min<int64_t>(sizes[std::min(k, sizes.size() - 1)], (int64_t) toks.size() - i);
        ++k;
        q4::ref_output o;
        e.forward({ tok_span(seq, toks.data() + i, n) }, &o);
        out.insert(out.end(), o.logits[0].begin(), o.logits[0].end());
        i += n;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// the parts, on one model

struct subject {
    std::string       name;
    const q4::model * m   = nullptr;
    int32_t           eos = -1;
    veci              toks;    // the prompt
    vecf              L;       // its logits (every row), one call, 2 threads
    vecf              h_last;  // last_hidden after it
    int64_t           V = 0;   // n_vocab
};

void part_batch(subject & S) {
    const q4::model & m = *S.m;
    const int64_t     n = (int64_t) S.toks.size();
    q4::ref_engine    e(m, opts());
    S.V = e.n_vocab();

    const int32_t s = e.seq_new();
    S.L             = e.forward_tokens(s, S.toks, q4::ref_logits::all);
    S.h_last        = e.last_hidden(s);
    CHECK((int64_t) S.L.size() == n * S.V);
    CHECKF(all_finite(S.L), "%s: logits are not finite", S.name.c_str());
    CHECKF(max_abs_value(S.L) > 0.0f, "%s: logits are all zero", S.name.c_str());
    CHECK(e.seq_n_tokens(s) == n && e.seq_pos_max(s) == n - 1);
    CHECK(S.h_last.size() == e.hc_dim() && max_abs_value(S.h_last) > 0.0f);
    std::printf("  %-8s prompt of %lld tokens: top-1 of the last row %d, max |logit| %.4g\n", S.name.c_str(),
                (long long) n, argmax(S.L.data() + (n - 1) * S.V, S.V), (double) max_abs_value(S.L));

    {
        const int32_t s2   = e.seq_new();
        const vecf    last = e.forward_tokens(s2, S.toks, q4::ref_logits::last);
        expect_same(S.name, "logits=last vs the last row", rows_of(S.L, n - 1, n, S.V), last);
        const int32_t s3 = e.seq_new();
        CHECK(e.forward_tokens(s3, S.toks, q4::ref_logits::none).empty());
        CHECK(e.last_hidden(s3) == S.h_last);
    }
    {
        const int32_t s4 = e.seq_new();
        expect_same(S.name, "token by token", S.L, run_calls(e, s4, S.toks, { 1 }));
        CHECK(e.last_hidden(s4) == S.h_last);
        const int32_t s5 = e.seq_new();
        expect_same(S.name, "calls of 7, 1, 13, 5, 5, ... tokens", S.L, run_calls(e, s5, S.toks, { 7, 1, 13, 5 }));
    }
    for (uint32_t ub : { 8u, 3u }) {
        q4::ref_engine eu(m, opts(2, ub));
        const int32_t  su = eu.seq_new();
        expect_same(S.name, "one call, micro-batches of " + std::to_string(ub), S.L,
                    eu.forward_tokens(su, S.toks, q4::ref_logits::all));
        CHECK(eu.last_hidden(su) == S.h_last);
    }
    for (int th : { 1, 3 }) {
        q4::ref_engine et(m, opts(th));
        CHECK(et.n_threads() == th);
        expect_same(S.name, std::to_string(th) + " thread(s) instead of 2", S.L,
                    et.forward_tokens(et.seq_new(), S.toks, q4::ref_logits::all));
    }
}

void part_positions(const subject & S) {
    const int64_t  n = (int64_t) S.toks.size();
    q4::ref_engine e(*S.m, opts());
    veci           pos((size_t) n);
    std::iota(pos.begin(), pos.end(), 0);
    q4::ref_output o;
    e.forward({ tok_span(e.seq_new(), S.toks.data(), n, q4::ref_logits::all, pos.data()) }, &o);
    expect_same(S.name, "explicit positions 0..n-1", S.L, o.logits[0]);

    // the same prompt from position 101: the rotary angles change (k-pools are grouped by rank, so they do not move);
    // the result changes only by rounding
    for (int32_t & p : pos) {
        p += 101;
    }
    const int32_t s2 = e.seq_new();
    e.forward({ tok_span(s2, S.toks.data(), n, q4::ref_logits::all, pos.data()) }, &o);
    const diff d = compare(S.L, o.logits[0]);
    report(S.name, "positions 101..: agree to rounding", d, S.L.size());
    std::printf("  %-8s %-50s %zu of %lld rows\n", S.name.c_str(), "positions 101..: same top-1",
                same_top1(S.L, o.logits[0], S.V), (long long) n);
    CHECKF(d.same_size && d.max_rel <= 1e-3, "%s: moving the prompt changes the logits by %.3g", S.name.c_str(),
           d.max_rel);
    CHECK(e.seq_pos_max(s2) == 100 + (int32_t) n);
}

void part_seq2(const subject & S) {
    const int64_t n  = (int64_t) S.toks.size();
    const veci    tb = make_prompt(29, (uint32_t) S.V, 77, S.eos, 3);
    vecf          Lb;
    {
        q4::ref_engine e(*S.m, opts());
        Lb = e.forward_tokens(e.seq_new(), tb, q4::ref_logits::all);
    }

    q4::ref_engine e(*S.m, opts());
    const int32_t  a = e.seq_new(), b = e.seq_new();
    const int64_t  ka = 17, kb = 11;
    q4::ref_output o;
    e.forward({ tok_span(a, S.toks.data(), ka), tok_span(b, tb.data(), kb),
                tok_span(b, tb.data() + kb, (int64_t) tb.size() - kb), tok_span(a, S.toks.data() + ka, n - ka) },
              &o);
    CHECK(o.logits.size() == 4);
    expect_same(S.name, "seq A interleaved with seq B in one call", S.L, cat(o.logits[0], o.logits[3]));
    expect_same(S.name, "seq B interleaved with seq A in one call", Lb, cat(o.logits[1], o.logits[2]));

    // the other order and other ids, in micro-batches of 8
    q4::ref_engine e8(*S.m, opts(2, 8));
    const int32_t  b8 = e8.seq_new(), a8 = e8.seq_new();
    e8.forward({ tok_span(b8, tb.data(), (int64_t) tb.size()), tok_span(a8, S.toks.data(), n) }, &o);
    expect_same(S.name, "seq A after seq B, micro-batches of 8", S.L, o.logits[1]);
    expect_same(S.name, "seq B before seq A, micro-batches of 8", Lb, o.logits[0]);
}

void part_state(const subject & S, const q4::model * other) {
    const int64_t n = (int64_t) S.toks.size();
    const int64_t k = n * 3 / 5;
    const veci    head(S.toks.begin(), S.toks.begin() + k), tail(S.toks.begin() + k, S.toks.end());
    const vecf    L_tail = rows_of(S.L, k, n, S.V);

    q4::ref_engine e(*S.m, opts());
    const int32_t  s = e.seq_new();
    e.forward_tokens(s, head, q4::ref_logits::none);
    const bytes saved = e.seq_save(s);
    std::printf("  %-8s state after %lld tokens: %zu bytes\n", S.name.c_str(), (long long) k, saved.size());

    // a copy and a restored state replace what their sequences held
    const int32_t c = e.seq_new();
    e.forward_tokens(c, make_prompt(9, (uint32_t) S.V, 5, -1, -1), q4::ref_logits::none);
    e.seq_copy(s, c);
    const int32_t d = e.seq_new();
    e.forward_tokens(d, make_prompt(4, (uint32_t) S.V, 6, -1, -1), q4::ref_logits::none);
    e.seq_load(d, saved.data(), saved.size());
    CHECK(e.seq_save(c) == saved);
    CHECK(e.seq_save(d) == saved);
    CHECK(e.seq_n_tokens(d) == k && e.seq_pos_max(d) == k - 1);
    CHECK(e.last_hidden(d) == e.last_hidden(s));

    expect_same(S.name, "continuation of the original", L_tail, e.forward_tokens(s, tail, q4::ref_logits::all));
    expect_same(S.name, "continuation of a seq_copy", L_tail, e.forward_tokens(c, tail, q4::ref_logits::all));
    expect_same(S.name, "continuation after seq_save/seq_load", L_tail, e.forward_tokens(d, tail, q4::ref_logits::all));
    CHECK(e.last_hidden(d) == S.h_last);
    {
        q4::ref_engine f(*S.m, opts(1, 8));  // another engine, thread count and micro-batch size
        const int32_t  q = f.seq_new();
        f.seq_load(q, saved.data(), saved.size());
        expect_same(S.name, "continuation in another engine", L_tail, f.forward_tokens(q, tail, q4::ref_logits::all));
    }

    // refused states leave the target as it was
    const bytes before  = e.seq_save(c);
    int         refusal = 0;
    auto        refused = [&](const char * what, const void * data, size_t nb) {
        bool threw = false;
        try {
            e.seq_load(c, data, nb);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECKF(threw, "%s: seq_load accepted %s", S.name.c_str(), what);
        CHECKF(e.seq_save(c) == before, "%s: refusing %s changed the sequence", S.name.c_str(), what);
        refusal += threw ? 1 : 0;
    };
    refused("a truncated state", saved.data(), saved.size() - 1);
    bytes bad = saved;
    bad[0] ^= 0xFF;
    refused("a state with a bad magic", bad.data(), bad.size());
    bad = saved;
    bad[4] ^= 0x01;
    refused("a state of another version", bad.data(), bad.size());
    bad = saved;
    bad.push_back(0);
    refused("a state with trailing bytes", bad.data(), bad.size());
    refused("no data", nullptr, 16);
    refused("an empty state", saved.data(), 0);
    if (other != nullptr) {
        q4::ref_engine eo(*other, opts());
        const int32_t  so = eo.seq_new();
        eo.forward_tokens(so, veci{ 1, 2, 3 }, q4::ref_logits::none);
        const bytes ob = eo.seq_save(so);
        refused("the state of another model", ob.data(), ob.size());
    }
    if (S.m->has_mtp()) {
        q4::ref_engine em(*S.m, opts(2, 512, true));
        const int32_t  sm = em.seq_new();
        em.forward_tokens(sm, head, q4::ref_logits::none);
        const bytes mb = em.seq_save(sm);
        refused("a state saved with MTP on", mb.data(), mb.size());
        bool threw = false;
        try {
            em.seq_load(sm, saved.data(), saved.size());
        } catch (const q4::error &) {
            threw = true;
        }
        CHECKF(threw, "%s: an MTP engine accepted a state saved without MTP", S.name.c_str());
        CHECK(em.seq_save(sm) == mb);
        ++refusal;
    }
    std::printf("  %-8s %-50s %d refused, no state changed\n", S.name.c_str(), "bad states", refusal);

    // clear, copy onto itself, free, ids
    e.seq_clear(c);
    CHECK(e.seq_n_tokens(c) == 0 && e.seq_pos_max(c) == -1);
    CHECK(e.last_hidden(c) == vecf(e.hc_dim(), 0.0f));
    expect_same(S.name, "a cleared sequence runs as a new one", S.L, e.forward_tokens(c, S.toks, q4::ref_logits::all));
    e.seq_copy(c, c);
    CHECK(e.seq_n_tokens(c) == n && e.last_hidden(c) == S.h_last);
    e.seq_free(d);
    CHECK(!e.seq_exists(d));
    bool threw = false;
    try {
        e.seq_n_tokens(d);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw);
    CHECK(e.seq_new() == d);  // the lowest free id
    CHECK(e.seq_n_tokens(d) == 0);
}

void part_embd(const subject & S) {
    const q4::model &       m   = *S.m;
    const int64_t           n   = (int64_t) S.toks.size();
    const int64_t           E   = m.hp().n_embd;
    const bool              ple = m.hp().has_ple();
    const q4::gguf_tensor * te  = m.w().tok_embd;
    const uint64_t          rb  = q4::row_bytes(te->type, te->ne[0]);

    // the prompt as embedding rows at [p, p, p, 0]
    vecf rows((size_t) (n * E));
    veci pos4((size_t) (4 * n));
    for (int64_t i = 0; i < n; ++i) {
        q4::dequantize_row(te->type, te->data + (uint64_t) S.toks[(size_t) i] * rb, rows.data() + i * E, E);
        for (int j = 0; j < 3; ++j) {
            pos4[(size_t) (4 * i + j)] = (int32_t) i;
        }
        pos4[(size_t) (4 * i + 3)] = 0;
    }
    {
        q4::ref_engine e(m, opts());
        q4::ref_output o;
        e.forward({ emb_span(e.seq_new(), rows.data(), n, pos4.data()) }, &o);
        if (!ple) {
            expect_same(S.name, "embedding rows of the prompt's tokens", S.L, o.logits[0]);
        } else {
            const diff d = compare(S.L, o.logits[0]);
            report(S.name, "embedding rows (PLE hashes the image token)", d, S.L.size());
            CHECKF(all_finite(o.logits[0]) && !identical(d), "%s: PLE did not see the embedding rows", S.name.c_str());
        }
    }

    // a picture: 5 text tokens, 6 rows on a 2x3 grid at t = 5, 5 text tokens from t = 8
    const vecf pic = make_rows(6, E, 31);
    veci       ppos;
    for (int32_t r = 0; r < 6; ++r) {
        for (int32_t v : { 5, 5 + r / 3, 5 + r % 3, 0 }) {
            ppos.push_back(v);
        }
    }
    const veci tpos  = { 8, 9, 10, 11, 12 };
    auto       spans = [&](int32_t seq) {
        return std::vector<q4::ref_span>{ tok_span(seq, S.toks.data(), 5), emb_span(seq, pic.data(), 6, ppos.data()),
                                          tok_span(seq, S.toks.data() + 5, 5, q4::ref_logits::all, tpos.data()) };
    };
    auto flat = [](const q4::ref_output & o) {
        vecf r;
        for (const vecf & l : o.logits) {
            r.insert(r.end(), l.begin(), l.end());
        }
        return r;
    };
    q4::ref_engine e(m, opts());
    const int32_t  s1 = e.seq_new();
    q4::ref_output o1;
    e.forward(spans(s1), &o1);
    const vecf one = flat(o1);
    CHECK((int64_t) one.size() == 16 * S.V && all_finite(one));
    CHECK(e.seq_n_tokens(s1) == 16 && e.seq_pos_max(s1) == 12);
    {
        const int32_t s2 = e.seq_new();
        vecf          sep;
        for (const q4::ref_span & sp : spans(s2)) {
            q4::ref_output o;
            e.forward({ sp }, &o);
            sep = cat(sep, o.logits[0]);
        }
        expect_same(S.name, "picture: three calls vs one", one, sep);
    }
    if (!ple) {
        // with PLE, llama.cpp resolves the n-gram predecessors of an embedding micro-batch by its row order, so
        // cutting a picture whose rows share t into micro-batches changes the PLE input: only checked without PLE
        q4::ref_engine e4(m, opts(2, 4));
        q4::ref_output o4;
        e4.forward(spans(e4.seq_new()), &o4);
        expect_same(S.name, "picture: micro-batches of 4", one, flat(o4));
    }
    {
        // after the picture, a token needs a later t; a row may repeat it
        q4::ref_engine ex(m, opts());
        const int32_t  sx = ex.seq_new();
        auto           sp = spans(sx);
        ex.forward({ sp[0], sp[1] });
        const int32_t t5    = 5;
        bool          threw = false;
        try {
            ex.forward({ tok_span(sx, S.toks.data(), 1, q4::ref_logits::last, &t5) });
        } catch (const q4::error &) {
            threw = true;
        }
        CHECKF(threw, "%s: a token at the picture's t was accepted", S.name.c_str());
        const veci p5 = { 5, 6, 8, 0 };
        ex.forward({ emb_span(sx, pic.data(), 1, p5.data(), q4::ref_logits::none) });
        CHECK(ex.seq_n_tokens(sx) == 12 && ex.seq_pos_max(sx) == 5);
    }
}

// the draft-mtp sampler's probability of its token (common/speculative.cpp): the top 10 by logit, a softmax over
// them in float
float p_top10(const vecf & lg) {
    veci ord(lg.size());
    std::iota(ord.begin(), ord.end(), 0);
    const size_t k = std::min<size_t>(10, lg.size());
    std::partial_sort(ord.begin(), ord.begin() + (std::ptrdiff_t) k, ord.end(), [&](int32_t a, int32_t b) {
        return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b);
    });
    const float mx  = lg[(size_t) ord[0]];
    float       sum = 0.0f;
    for (size_t j = 0; j < k; ++j) {
        sum += std::exp(lg[(size_t) ord[j]] - mx);
    }
    return 1.0f / sum;
}

std::string draft_str(const q4::ref_draft & d) {
    std::string s;
    char        buf[48];
    for (size_t i = 0; i < d.tokens.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%s%d (p %.3f)", i ? ", " : "", d.tokens[i], (double) d.p_top[i]);
        s += buf;
    }
    return s.empty() ? "none" : s;
}

void same_draft(const std::string & tag, const std::string & what, const q4::ref_draft & a, const q4::ref_draft & b) {
    const bool same = a.tokens == b.tokens && a.p_top == b.p_top && a.logits == b.logits;
    std::printf("  %-8s %-50s %s\n", tag.c_str(), what.c_str(), same ? "identical" : "DIFFERENT");
    CHECKF(same, "%s: %s: %s vs %s", tag.c_str(), what.c_str(), draft_str(a).c_str(), draft_str(b).c_str());
}

template <class F> bool throws(F && fn) {
    try {
        fn();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

void part_mtp(const subject & S) {
    const q4::model & m = *S.m;
    if (!m.has_mtp()) {
        CHECKF(throws([&] { q4::ref_engine e(m, opts(2, 512, true)); }), "%s: MTP on a model without it",
               S.name.c_str());
        q4::ref_engine e(m, opts());
        const int32_t  s = e.seq_new();
        vecf           lg((size_t) S.V), h(e.hc_dim(), 0.0f), ho(e.hc_dim());
        CHECK(!e.mtp_enabled());
        CHECK(throws([&] { e.mtp_draft(s, 1, 2); }));
        CHECK(throws([&] { e.mtp_step(s, 1, 0, h.data(), lg.data(), ho.data()); }));
        CHECK(throws([&] { e.mtp_rollback(s, 0); }));
        std::printf("  %-8s mtp: the model has no MTP block (refused when asked for)\n", S.name.c_str());
        return;
    }

    const int64_t  n  = (int64_t) S.toks.size();
    const int      nd = 4;
    q4::ref_engine em(m, opts(2, 512, true));
    CHECK(em.mtp_enabled());
    const int32_t s = em.seq_new();
    expect_same(S.name, "trunk logits with MTP on", S.L, em.forward_tokens(s, S.toks, q4::ref_logits::all));
    CHECK(em.last_hidden(s) == S.h_last);

    // the token the target samples after the prompt, and the draft that follows it
    const int32_t       x     = argmax(S.L.data() + (n - 1) * S.V, S.V);
    const bytes         state = em.seq_save(s);
    const q4::ref_draft d     = em.mtp_draft(s, x, nd, 0.0f, true);
    std::printf("  %-8s draft after %d: %s\n", S.name.c_str(), x, draft_str(d).c_str());
    CHECKF(em.seq_save(s) == state, "%s: mtp_draft changed the sequence's state", S.name.c_str());
    CHECK(d.tokens.size() == (size_t) nd && d.p_top.size() == (size_t) nd && d.logits.size() == (size_t) nd);
    for (size_t i = 0; i < d.tokens.size() && i < d.logits.size(); ++i) {
        CHECK((int64_t) d.logits[i].size() == S.V && all_finite(d.logits[i]));
        CHECK(d.tokens[i] == argmax(d.logits[i]));
        CHECK(d.p_top[i] == p_top10(d.logits[i]));
        CHECK(d.p_top[i] > 0.0f && d.p_top[i] <= 1.0f);
    }
    same_draft(S.name, "the draft again (the MTP cache rolled back)", d, em.mtp_draft(s, x, nd, 0.0f, true));

    // the draft is the chain of mtp_step: each step's token and hidden state feed the next
    {
        vecf          h    = em.last_hidden(s), lg((size_t) S.V), hn(em.hc_dim());
        int32_t       tok  = x;
        const int32_t pos0 = em.seq_pos_max(s) + 1;
        q4::ref_draft chain;
        for (int i = 0; i < nd; ++i) {
            em.mtp_step(s, tok, pos0 + i, h.data(), lg.data(), hn.data());
            tok = argmax(lg);
            chain.tokens.push_back(tok);
            chain.p_top.push_back(p_top10(lg));
            chain.logits.push_back(lg);
            h.swap(hn);
        }
        same_draft(S.name, "the draft vs a chain of mtp_step", d, chain);
        CHECK(throws([&] { em.mtp_step(s, x, pos0, h.data(), lg.data(), hn.data()); }));
        em.mtp_rollback(s, pos0);
        same_draft(S.name, "the draft after mtp_rollback", d, em.mtp_draft(s, x, nd, 0.0f, true));
    }

    // p_min and n_max
    CHECK(em.mtp_draft(s, x, nd, 1.5f).tokens.empty());
    CHECK(em.mtp_draft(s, x, 0).tokens.empty());
    {
        const float pm     = d.p_top[0];
        size_t      expect = 0;
        while (expect < d.p_top.size() && d.p_top[expect] >= pm) {
            ++expect;
        }
        CHECK(em.mtp_draft(s, x, nd, pm).tokens.size() == expect);
    }

    // the MTP block's cache does not depend on how the prompt was batched
    {
        q4::ref_engine et(m, opts(2, 512, true));
        const int32_t  st = et.seq_new();
        expect_same(S.name, "MTP on, token by token", S.L, run_calls(et, st, S.toks, { 1 }));
        same_draft(S.name, "the draft after a token-by-token prompt", d, et.mtp_draft(st, x, nd, 0.0f, true));
        q4::ref_engine e8(m, opts(1, 8, true));
        const int32_t  s8 = e8.seq_new();
        e8.forward_tokens(s8, S.toks, q4::ref_logits::none);
        same_draft(S.name, "the draft after micro-batches of 8", d, e8.mtp_draft(s8, x, nd, 0.0f, true));
        const int32_t sc = e8.seq_new();
        run_calls(e8, sc, S.toks, { 7, 1, 13, 5 });
        same_draft(S.name, "the draft after calls of 7, 1, 13, 5, ...", d, e8.mtp_draft(sc, x, nd, 0.0f, true));
    }

    // the target accepts x: its logits and the next draft are those of a fresh run over prompt + x, also when manual
    // mtp_step calls left cells in the MTP block (the forward drops them)
    q4::ref_draft d2;
    int32_t       y = 0;
    {
        vecf          lg((size_t) S.V), h1(em.hc_dim()), h2(em.hc_dim());
        const vecf    h0   = em.last_hidden(s);
        const int32_t pos0 = em.seq_pos_max(s) + 1;
        em.mtp_step(s, x, pos0, h0.data(), lg.data(), h1.data());
        em.mtp_step(s, argmax(lg), pos0 + 1, h1.data(), lg.data(), h2.data());
        const vecf lx = em.forward_tokens(s, veci{ x }, q4::ref_logits::last);
        y             = argmax(lx);
        d2            = em.mtp_draft(s, y, nd, 0.0f, true);
        q4::ref_engine ef(m, opts(2, 512, true));
        veci           px = S.toks;
        px.push_back(x);
        const int32_t sf = ef.seq_new();
        expect_same(S.name, "logits of the accepted token", ef.forward_tokens(sf, px, q4::ref_logits::last), lx);
        same_draft(S.name, "the draft after an accepted token", ef.mtp_draft(sf, y, nd, 0.0f, true), d2);
    }

    // seq_save/seq_load and seq_copy carry the MTP block's cache and the pending hidden state
    {
        const int64_t  k = n * 3 / 5;
        q4::ref_engine ea(m, opts(2, 512, true));
        const int32_t  sa = ea.seq_new();
        ea.forward_tokens(sa, veci(S.toks.begin(), S.toks.begin() + k), q4::ref_logits::none);
        const bytes   saved = ea.seq_save(sa);
        const int32_t sb    = ea.seq_new();
        ea.seq_load(sb, saved.data(), saved.size());
        const int32_t sc = ea.seq_new();
        ea.seq_copy(sa, sc);
        const veci tail(S.toks.begin() + k, S.toks.end());
        ea.forward_tokens(sb, tail, q4::ref_logits::none);
        ea.forward_tokens(sc, tail, q4::ref_logits::none);
        same_draft(S.name, "the draft after seq_save/seq_load", d, ea.mtp_draft(sb, x, nd, 0.0f, true));
        same_draft(S.name, "the draft after seq_copy", d, ea.mtp_draft(sc, x, nd, 0.0f, true));
    }

    // the draft's activations are reported under the MTP block's layer index
    {
        const std::string          il = "-" + std::to_string(m.hp().n_layer);
        std::map<std::string, int> names;
        vecf                       out;
        em.set_dump([&](const q4::ref_tensor & t) {
            names[t.name]++;
            if (std::strcmp(t.name, "result_output") == 0) {
                out.insert(out.end(), t.data, t.data + t.ne[0] * t.ne[1]);
            }
        });
        const q4::ref_draft d3 = em.mtp_draft(s, y, nd, 0.0f, true);
        em.set_dump(nullptr);
        same_draft(S.name, "the draft with dumps on", d2, d3);
        vecf all;
        for (const vecf & l : d3.logits) {
            all = cat(all, l);
        }
        expect_same(S.name, "dumped result_output of the draft steps", all, out);
        CHECK(names["mtp_eh_proj" + il] == nd && names["hc_mixed" + il] == 2 * nd && names["h_nextn" + il] == nd);
        CHECK(names["result_norm"] == nd && names["result_output"] == nd);
    }
}

void part_inputs(const subject & S) {
    const q4::model & m = *S.m;
    const int64_t     n = (int64_t) S.toks.size();
    const int64_t     E = m.hp().n_embd;
    q4::ref_engine    e(m, opts());
    const int32_t     a = e.seq_new(), b = e.seq_new();
    e.forward_tokens(a, veci(S.toks.begin(), S.toks.begin() + 10), q4::ref_logits::none);
    const bytes sa = e.seq_save(a), sb = e.seq_save(b);

    int  n_refused = 0;
    auto refused   = [&](const char * what, const std::vector<q4::ref_span> & spans) {
        const bool threw = throws([&] { e.forward(spans); });
        CHECKF(threw, "%s: forward accepted %s", S.name.c_str(), what);
        CHECKF(e.seq_save(a) == sa && e.seq_save(b) == sb, "%s: refusing %s changed a sequence", S.name.c_str(), what);
        n_refused += threw ? 1 : 0;
    };
    const int32_t bad_tok = (int32_t) S.V, neg_tok = -1, p9 = 9, p11 = 11;
    const int32_t p_dec[2] = { 12, 11 };
    const vecf    row((size_t) E, 0.01f);
    const int32_t p8[4] = { 8, 8, 8, 0 }, p10[4] = { 10, 10, 10, 0 };
    refused("a token outside the vocabulary", { tok_span(a, &bad_tok, 1) });
    refused("a negative token", { tok_span(a, &neg_tok, 1) });
    refused("a token at the last position", { tok_span(a, S.toks.data(), 1, q4::ref_logits::last, &p9) });
    refused("decreasing positions", { tok_span(a, S.toks.data(), 2, q4::ref_logits::last, p_dec) });
    refused("a bad span after a good one", { tok_span(b, S.toks.data(), 5), tok_span(a, &bad_tok, 1) });
    refused("a span that goes back after an earlier one",
            { tok_span(a, S.toks.data(), 3), tok_span(a, S.toks.data(), 1, q4::ref_logits::last, &p11) });
    {
        q4::ref_span sp = tok_span(a, S.toks.data(), 1);
        sp.embd         = row.data();
        sp.pos          = p10;
        refused("tokens and rows in one span", { sp });
        q4::ref_span none;
        none.seq = a;
        none.n   = 1;
        refused("a span with neither tokens nor rows", { none });
    }
    refused("rows without positions", { emb_span(a, row.data(), 1, nullptr) });
    refused("a row before the last position", { emb_span(a, row.data(), 1, p8) });
    refused("an unknown sequence", { tok_span(99, S.toks.data(), 1) });
    refused("a negative sequence id", { tok_span(-1, S.toks.data(), 1) });
    refused("a negative length", { tok_span(a, S.toks.data(), -1) });
    {
        q4::ref_output o;
        e.forward({ tok_span(a, nullptr, 0) }, &o);  // an empty span does nothing
        CHECK(o.logits.size() == 1 && o.logits[0].empty() && e.seq_save(a) == sa);
    }
    CHECK(throws([&] { q4::ref_engine bad(m, opts(2, 0)); }));
    CHECK(throws([&] { e.seq_save(99); }));
    CHECK(throws([&] { e.seq_copy(a, 99); }));
    CHECK(throws([&] { e.seq_copy(99, a); }));
    CHECK(throws([&] { e.seq_clear(99); }));
    CHECK(throws([&] { e.seq_free(99); }));
    CHECK(throws([&] { e.last_hidden(-1); }));
    CHECK(throws([&] { e.seq_load(99, sa.data(), sa.size()); }));
    std::printf("  %-8s %-50s %d refused, no state changed\n", S.name.c_str(), "bad inputs", n_refused);
    expect_same(S.name, "the continuation after the refusals", rows_of(S.L, 10, n, S.V),
                e.forward_tokens(a, veci(S.toks.begin() + 10, S.toks.end()), q4::ref_logits::all));
}

void part_dumps(const subject & S) {
    const q4::model &   m  = *S.m;
    const q4::hparams & hp = m.hp();
    q4::ref_engine      e(m, opts());
    const int32_t       s0 = e.seq_new(), s = e.seq_new();

    std::map<std::string, int> names;
    vecf                       out;
    bool                       seq_ok = true, shape_ok = true;
    long long                  n_tensors = 0, n_floats = 0;
    e.set_dump([&](const q4::ref_tensor & t) {
        names[t.name]++;
        ++n_tensors;
        const int64_t cnt = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        n_floats += cnt;
        seq_ok   = seq_ok && t.seq == s;
        shape_ok = shape_ok && t.data != nullptr && cnt > 0;
        if (std::strcmp(t.name, "result_output") == 0) {
            out.insert(out.end(), t.data, t.data + cnt);
        }
    });
    const vecf L = e.forward_tokens(s, S.toks, q4::ref_logits::all);
    expect_same(S.name, "dumped result_output vs the logits", L, out);
    CHECK(seq_ok && shape_ok);

    std::vector<std::string> need = { "model.input_embed", "hc_init", "h_nextn", "result_norm", "result_output" };
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const std::string sfx = "-" + std::to_string(il);
        for (const char * nm : { "hc_mixed", "hc_combine", "l_last", "ffn_moe_topk", "ffn_out" }) {
            need.push_back(nm + sfx);
        }
        need.push_back((hp.is_recr[il] ? "linear_attn_out" : "attn_output") + sfx);
        if (!hp.is_recr[il] && m.w().layers[il].idx_q_proj != nullptr) {
            need.push_back("indexer_score" + sfx);
        }
        if (hp.is_ple[il]) {
            need.push_back("ple_conv_out" + sfx);
        }
    }
    size_t missing = 0;
    for (const std::string & nm : need) {
        if (names.count(nm) == 0) {
            std::fprintf(stderr, "  %s: no dump named %s\n", S.name.c_str(), nm.c_str());
            ++missing;
        }
    }
    CHECKF(missing == 0, "%s: %zu expected dump names missing", S.name.c_str(), missing);
    CHECK(names["hc_mixed-0"] == 2 && names["result_output"] == 1);

    e.set_dump(nullptr);
    e.forward_tokens(s0, veci{ 1, 2 }, q4::ref_logits::last);
    CHECK(names["result_output"] == 1);
    std::printf("  %-8s dumps of one %zu-token call: %zu names, %lld tensors, %lld floats\n", S.name.c_str(),
                S.toks.size(), names.size(), n_tensors, n_floats);
}

// ref_options.kv_type: K, V and the QSA indexer keys rounded through the cache type when written (llama.cpp's
// stored values; docs/qwen4moe/GPU_DESIGN.md 3.6 and 4.0). The whole run must not depend on the call pattern, the
// pooled keys must lie on the type's grid, and the logits must stay near the F32 run's.
void part_kv(const subject & S) {
    const q4::model &   m  = *S.m;
    const q4::hparams & hp = m.hp();
    const int64_t       n  = (int64_t) S.toks.size();
    const int64_t       V  = (int64_t) S.V;
    const int64_t       idx_dim = (int64_t) hp.indexer_head_size;

    {
        q4::ref_options o = opts();
        o.kv_type         = q4::T_BF16;
        CHECKF(throws([&] { q4::ref_engine e(m, o); }), "%s: a BF16 KV cache was accepted", S.name.c_str());
        q4::ref_options q = opts();
        q.kv_type         = q4::T_Q4_0;
        CHECKF(throws([&] { q4::ref_engine e(m, q); }), "%s: a Q4_0 KV cache was accepted", S.name.c_str());
    }

    // every value of a row of n is exactly what the type stores
    auto on_grid = [](uint32_t type, const float * v, int64_t len) {
        std::vector<uint8_t> buf((size_t) q4::row_bytes(type, len));
        std::vector<float>   back((size_t) len);
        q4::quantize_row(type, v, buf.data(), len);
        q4::dequantize_row(type, buf.data(), back.data(), len);
        for (int64_t i = 0; i < len; ++i) {
            if (!(back[i] == v[i])) {
                return false;
            }
        }
        return true;
    };

    std::map<std::string, vecf> k32;
    {
        q4::ref_engine e(m, opts());
        e.set_dump([&](const q4::ref_tensor & t) {
            const std::string nm(t.name);
            if (nm.rfind("indexer_k_raw-", 0) == 0 || nm.rfind("indexer_k-", 0) == 0) {
                k32[nm].assign(t.data, t.data + t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
            }
        });
        const vecf L = e.forward_tokens(e.seq_new(), S.toks, q4::ref_logits::all);
        expect_same(S.name, "the F32 run with dumps vs the batch run", S.L, L);
    }

    for (uint32_t type : { q4::T_F16, q4::T_Q8_0 }) {
        const char * tn = type == q4::T_F16 ? "F16" : "Q8_0";
        q4::ref_options o = opts();
        o.kv_type         = type;
        if (type == q4::T_Q8_0 && (hp.head_dim % 32 != 0 || (idx_dim > 0 && idx_dim % 32 != 0))) {
            std::printf("  %-8s %s KV: skipped (head %u, indexer %lld are not multiples of 32)\n", S.name.c_str(),
                        tn, hp.head_dim, (long long) idx_dim);
            continue;
        }
        std::map<std::string, vecf> keys;
        q4::ref_engine              e(m, o);
        e.set_dump([&](const q4::ref_tensor & t) {
            const std::string nm(t.name);
            if (nm.rfind("indexer_k_raw-", 0) == 0 || nm.rfind("indexer_k-", 0) == 0) {
                keys[nm].assign(t.data, t.data + t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
            }
        });
        const vecf L = e.forward_tokens(e.seq_new(), S.toks, q4::ref_logits::all);
        CHECKF(all_finite(L), "%s: %s KV logits are not finite", S.name.c_str(), tn);

        // the rounding is applied when a value is written, so the call pattern does not change one bit
        q4::ref_engine e1(m, o);
        expect_same(S.name, std::string(tn) + " KV one call vs token by token", L,
                    run_calls(e1, e1.seq_new(), S.toks, { 1 }));

        // a saved and restored sequence keeps the rounded cache
        {
            const veci head(S.toks.begin(), S.toks.begin() + 8), tail(S.toks.begin() + 8, S.toks.end());
            q4::ref_engine a(m, o);
            const int32_t  sa = a.seq_new();
            a.forward_tokens(sa, head, q4::ref_logits::none);
            const bytes st = a.seq_save(sa);
            const vecf  cont = a.forward_tokens(sa, tail, q4::ref_logits::all);
            q4::ref_engine b(m, o);
            const int32_t  sb = b.seq_new();
            b.seq_load(sb, st.data(), st.size());
            expect_same(S.name, std::string(tn) + " KV state save/load", cont, b.forward_tokens(sb, tail, q4::ref_logits::all));
        }

        // the logits move by the rounding, F16 less than Q8_0 (info; bounded loosely)
        const diff d = compare(S.L, L);
        const size_t top1 = same_top1(S.L, L, V);
        const double bound = type == q4::T_F16 ? 5e-3 : 5e-2;
        CHECKF(d.max_rel < bound, "%s: %s KV moves the logits by rel %.3g (bound %.0e)", S.name.c_str(), tn,
               d.max_rel, bound);
        CHECKF(d.n_diff > 0, "%s: %s KV changed no logit", S.name.c_str(), tn);
        std::printf("  %-8s %s KV vs F32: rel %-9.3g rms rel %-9.3g, top-1 %zu of %lld\n", S.name.c_str(), tn,
                    d.max_rel, d.rms_rel, top1, (long long) (n > 0 ? n : 0));

        // the indexer: the raw keys are dumped before the store (as llama.cpp's k_raw), the pooled keys after it
        size_t n_raw = 0, n_pool = 0, n_off_grid = 0, n_raw_moved = 0, n_pool_moved = 0;
        for (const auto & kv : keys) {
            const bool pool = kv.first.rfind("indexer_k-", 0) == 0;
            const auto f32  = k32.find(kv.first);
            if (f32 == k32.end()) {
                continue;
            }
            if (kv.second.size() != f32->second.size()) {
                CHECKF(false, "%s: %s KV %s has %zu values, F32 has %zu", S.name.c_str(), tn, kv.first.c_str(),
                       kv.second.size(), f32->second.size());
                continue;
            }
            size_t moved = 0;
            for (size_t i = 0; i < kv.second.size(); ++i) {
                moved += kv.second[i] == f32->second[i] ? 0 : 1;
            }
            if (!pool) {
                ++n_raw;
                n_raw_moved += moved;
                continue;
            }
            ++n_pool;
            n_pool_moved += moved;
            CHECKF(idx_dim > 0 && (int64_t) kv.second.size() % idx_dim == 0,
                   "%s: %s KV pooled key %s does not hold whole rows", S.name.c_str(), tn, kv.first.c_str());
            for (size_t i = 0; idx_dim > 0 && i + (size_t) idx_dim <= kv.second.size(); i += (size_t) idx_dim) {
                n_off_grid += on_grid(type, kv.second.data() + i, idx_dim) ? 0 : 1;
            }
        }
        CHECKF(n_off_grid == 0, "%s: %s KV has %zu pooled indexer rows off the type's grid", S.name.c_str(), tn, n_off_grid);
        if (idx_dim > 0) {
            CHECKF(n_pool > 0 && n_pool_moved > 0, "%s: %s KV rounded no pooled indexer key (%zu records)", S.name.c_str(),
                   tn, n_pool);
        }
        std::printf("  %-8s %s KV indexer: %zu raw records (%zu values moved by earlier layers), "
                    "%zu pooled records on the grid (%zu moved)\n",
                    S.name.c_str(), tn, n_raw, n_raw_moved, n_pool, n_pool_moved);
    }
}

// ref_engine::set_moe_select: the engine's own picks given back change nothing; another expert at one (layer,
// position) changes that row from there on and is what ffn_moe_topk reports; a bad list throws
void part_moe_select(const subject & S) {
    const q4::model & m  = *S.m;
    const int64_t     n  = (int64_t) S.toks.size();
    const int32_t     at = (int32_t) std::min<int64_t>(3, n - 1);
    {
        q4::ref_engine e(m, opts());
        const int32_t  s     = e.seq_new();
        long long      calls = 0;
        e.set_moe_select([&](const q4::ref_moe_step & st, veci & ex) {
            ++calls;
            ex.assign(st.picked, st.picked + st.n_used);
            return true;
        });
        expect_same(S.name, "own picks forced vs the batch run", S.L, e.forward_tokens(s, S.toks, q4::ref_logits::all));
        CHECKF(calls == (long long) m.hp().n_layer * n, "%s: %lld selections seen, want %lld", S.name.c_str(), calls,
               (long long) m.hp().n_layer * n);
    }
    veci want;
    vecf topk_row;
    q4::ref_engine e(m, opts());
    const int32_t  s = e.seq_new();
    e.set_moe_select([&](const q4::ref_moe_step & st, veci & ex) {
        if (st.il != 0 || st.pos != at) {
            return false;
        }
        ex.assign(st.picked, st.picked + st.n_used);
        for (int32_t c = 0; c < (int32_t) st.n_expert; ++c) {  // the last pick becomes the first expert not picked
            if (std::find(ex.begin(), ex.end(), c) == ex.end()) {
                ex.back() = c;
                break;
            }
        }
        want = ex;
        return true;
    });
    e.set_dump([&](const q4::ref_tensor & t) {
        if (std::strcmp(t.name, "ffn_moe_topk-0") == 0 && t.ne[1] == n) {
            topk_row.assign(t.data + at * t.ne[0], t.data + (at + 1) * t.ne[0]);
        }
    });
    const vecf    L = e.forward_tokens(s, S.toks, q4::ref_logits::all);
    const int64_t V = S.V;
    CHECKF(std::equal(L.begin(), L.begin() + at * V, S.L.begin()), "%s: rows before the forced position moved",
           S.name.c_str());
    CHECKF(!std::equal(L.begin() + at * V, L.begin() + (at + 1) * V, S.L.begin() + at * V),
           "%s: the forced expert did not change row %d", S.name.c_str(), at);
    bool same = topk_row.size() == want.size();
    for (size_t j = 0; same && j < want.size(); ++j) {
        same = (int32_t) topk_row[j] == want[j];
    }
    CHECKF(same, "%s: ffn_moe_topk-0 does not report the forced experts", S.name.c_str());

    bool threw = false;
    e.set_dump(nullptr);
    e.set_moe_select([&](const q4::ref_moe_step & st, veci & ex) {
        ex.assign(st.n_used, st.picked[0]);  // the same expert n_used times
        return true;
    });
    try {
        e.forward_tokens(e.seq_new(), veci{ 1, 2 }, q4::ref_logits::last);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECKF(threw, "%s: a repeated expert was accepted", S.name.c_str());
    std::printf("  %-8s forced expert selection: own picks bit-identical, one swap at layer 0 position %d moves "
                "its row\n", S.name.c_str(), at);
}

void guarded(const subject & S, const char * part, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL %s/%s: unexpected exception: %s\n", S.name.c_str(), part, ex.what());
        ++g_fail;
    }
}

void run_suite(const std::string & name, const q4::model & m, const q4::model * other) {
    const auto          t0 = clk::now();
    const q4::hparams & hp = m.hp();
    subject             S;
    S.name = name;
    S.m    = &m;
    S.eos  = hp.has_ple() ? (int32_t) hp.ple_eos_token_id : -1;
    S.toks = make_prompt(48, hp.n_vocab, 1, S.eos, 5);  // with PLE: an EOS ends the n-gram window at 5
    std::printf("%s: n_embd %u, hc %u, %u layers, %u experts, vocab %u%s%s\n", name.c_str(), hp.n_embd, hp.hc_mult,
                hp.n_layer, hp.n_expert, hp.n_vocab, hp.has_ple() ? ", PLE" : "", m.has_mtp() ? ", MTP" : "");

    guarded(S, "batch", [&] { part_batch(S); });
    if (S.L.empty()) {
        return;  // every other part compares with the batch run
    }
    guarded(S, "positions", [&] { part_positions(S); });
    guarded(S, "seq2", [&] { part_seq2(S); });
    guarded(S, "state", [&] { part_state(S, other); });
    guarded(S, "embd", [&] { part_embd(S); });
    guarded(S, "mtp", [&] { part_mtp(S); });
    guarded(S, "inputs", [&] { part_inputs(S); });
    guarded(S, "dumps", [&] { part_dumps(S); });
    guarded(S, "kv_type", [&] { part_kv(S); });
    guarded(S, "moe_select", [&] { part_moe_select(S); });
    std::printf("%s: %.2f s\n", name.c_str(), seconds_since(t0));
}

// ---------------------------------------------------------------------------------------------------------------
// the quantized variants of q4tiny-wide

void test_quant(const std::string & dir, const q4::model * wide) {
    std::vector<std::string> files;
    std::error_code          ec;
    for (auto it = std::filesystem::directory_iterator(dir, ec); !ec && it != std::filesystem::directory_iterator();
         it.increment(ec)) {
        const std::string f = it->path().filename().string();
        if (f.rfind("q4tiny-wide-", 0) == 0 && it->path().extension() == ".gguf") {
            files.push_back(f);
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        std::printf("quant: skipped (no quantized q4tiny-wide variant in %s)\n", dir.c_str());
        return;
    }
    const auto t0 = clk::now();
    vecf       Lf;
    veci       toks;
    if (wide != nullptr) {
        toks = make_prompt(24, wide->hp().n_vocab, 3, (int32_t) wide->hp().ple_eos_token_id, 5);
        q4::ref_engine e(*wide, opts());
        Lf = e.forward_tokens(e.seq_new(), toks, q4::ref_logits::all);
    }
    std::printf("quant: %zu variants of q4tiny-wide, a %zu-token prompt; distance to the F32 model:\n", files.size(),
                toks.size());
    for (const std::string & f : files) {
        const std::string tag = f.substr(12, f.size() - 12 - 5);
        try {
            auto m = q4::model::load(dir + f);
            if (toks.empty()) {
                toks = make_prompt(24, m->hp().n_vocab, 3, (int32_t) m->hp().ple_eos_token_id, 5);
            }
            q4::ref_engine e(*m, opts());
            const vecf     L  = e.forward_tokens(e.seq_new(), toks, q4::ref_logits::all);
            const vecf     Lt = run_calls(e, e.seq_new(), toks, { 1 });
            const diff     dt = compare(L, Lt);
            CHECKF(identical(dt), "%s: token by token differs from one call", tag.c_str());
            CHECKF(all_finite(L), "%s: logits are not finite", tag.c_str());
            if (!Lf.empty()) {
                const diff   d   = compare(Lf, L);
                const size_t top = same_top1(Lf, L, e.n_vocab());
                std::printf(
                    "  %-10s max_abs %-9.3g rel %-9.3g rms rel %-9.3g top-1 %2zu of %zu; batch vs token by "
                    "token: %s\n",
                    tag.c_str(), d.max_abs, d.max_rel, d.rms_rel, top, toks.size(),
                    identical(dt) ? "identical" : "DIFFERENT");
                // a weight read wrongly (type, row size, expert slice) gives unrelated logits, rms rel >= 1; on these
                // random tiny weights Q2_K is the farthest format, near 0.5 (the decoders are tested in test_quant)
                CHECKF(d.rms_rel < 0.8, "%s: logits far from the F32 model's (rms rel %.3g)", tag.c_str(), d.rms_rel);
            }
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "FAIL quant %s: %s\n", tag.c_str(), ex.what());
            ++g_fail;
        }
    }
    std::printf("quant: %.2f s\n", seconds_since(t0));
}

}  // namespace

int main(int argc, char ** argv) {
    const auto t0 = clk::now();
    if (argc > 1) {
        try {
            auto              m    = q4::model::load(argv[1]);
            const std::string stem = std::filesystem::path(argv[1]).stem().string();
            run_suite(stem.size() > 8 ? stem.substr(0, 8) : stem, *m, nullptr);
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "error: %s\n", ex.what());
            return 1;
        }
    } else {
        const std::string dir = "bench/qwen4moe/";
        if (!exists(dir + "q4tiny-full.gguf")) {
            std::printf("test_ref: skipped (no tiny models: run python3 tools/qwen4/make_tiny_gguf.py)\n");
            return g_fail ? 1 : 0;
        }
        std::map<std::string, std::unique_ptr<q4::model>> models;
        for (const char * v : { "full", "split", "sparse", "wide" }) {
            const std::string path = dir + "q4tiny-" + v + ".gguf";
            if (!exists(path)) {
                std::printf("%s: skipped (no %s)\n", v, path.c_str());
                continue;
            }
            try {
                models[v] = q4::model::load(path);
            } catch (const std::exception & ex) {
                std::fprintf(stderr, "FAIL %s: %s\n", path.c_str(), ex.what());
                ++g_fail;
            }
        }
        // the state of another model (other geometry) must be refused
        const char * other_of[][2] = {
            { "full",   "split"  },
            { "split",  "full"   },
            { "sparse", "wide"   },
            { "wide",   "sparse" }
        };
        for (const auto & p : other_of) {
            auto it = models.find(p[0]);
            if (it == models.end()) {
                continue;
            }
            auto ot = models.find(p[1]);
            run_suite(p[0], *it->second, ot != models.end() ? ot->second.get() : nullptr);
        }
        auto wide = models.find("wide");
        test_quant(dir, wide != models.end() ? wide->second.get() : nullptr);
    }
    std::printf("runtime: %.2f s\n", seconds_since(t0));
    if (g_fail) {
        std::fprintf(stderr, "test_ref: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_ref: all checks passed\n");
    return 0;
}
