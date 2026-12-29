// Project Maya - qwen4moe
//
// The decode loop with speculative drafts, the draft sources and the sampler check (nc_draft.h).

#include "nc_draft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <ostream>
#include <set>
#include <utility>

namespace nc {

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point a) {
    return std::chrono::duration<double, std::milli>(clk::now() - a).count();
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

std::string num(double v, int decimals) {
    if (!std::isfinite(v)) {
        v = 0.0;
    }
    return strf("%.*f", decimals, v);
}

// a whole number, the whole string
bool to_whole(const std::string & s, int64_t & v) {
    if (s.empty() || s.size() > 18) {
        return false;
    }
    size_t i   = 0;
    bool   neg = false;
    if (s[0] == '-' || s[0] == '+') {
        neg = s[0] == '-';
        i   = 1;
    }
    if (i == s.size()) {
        return false;
    }
    int64_t acc = 0;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') {
            return false;
        }
        acc = acc * 10 + (s[i] - '0');
    }
    v = neg ? -acc : acc;
    return true;
}

// a share: a finite number from 0 to 1, the whole string
bool to_share(const std::string & s, float & v) {
    if (s.empty() || s[0] == ' ' || s[0] == '\t') {
        return false;
    }
    char *       end = nullptr;
    const double d   = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(d) || d < 0.0 || d > 1.0) {
        return false;
    }
    v = (float) d;
    return true;
}

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// --- the verify rule (rejection sampling) --------------------------------------------------------------------------
// A draft d drawn from q stands with probability min(1, p(d) / q(d)): with u uniform on [0, 1), u * q(d) < p(d) is
// the same thing (u < 1 always stands a draft the target does not rule out). llama.cpp's speculative sampling at
// c1ba741d (common/speculative.cpp) and Maya's sampled drafting (docs/SETTINGS.md, MAYA_GLM_SPEC_SAMPLE) verify a
// draft this way; the code is this engine's.
bool spec_accept(double pd, double qd, double u) {
    return qd > 0.0 && u * qd < pd;
}

// One draw from a distribution (id order, probabilities summing to 1) with u uniform on [0, 1).
int32_t spec_draw(const std::vector<std::pair<int32_t, double>> & dist, double u) {
    double acc = 0.0;
    for (const auto & x : dist) {
        acc += x.second;
        if (u < acc) {
            return x.first;
        }
    }
    return dist.empty() ? -1 : dist.back().first;
}

// One draw from the normalised max(0, p - q): a rejected draft's token keeps the target's distribution. `q` is
// indexed by id (n_vocab values); only p's support can have mass here (p is 0 elsewhere).
int32_t spec_residual(const std::vector<std::pair<int32_t, double>> & p, const float * q, double u) {
    double sum = 0.0;
    for (const auto & x : p) {
        const double r = x.second - (double) q[(size_t) x.first];
        if (r > 0.0) {
            sum += r;
        }
    }
    if (!(sum > 0.0)) {
        return p.empty() ? -1 : p.back().first;  // cannot happen: a test that rejects has q(d) > p(d)
    }
    const double target = u * sum;
    double       acc    = 0.0;
    int32_t      last   = p.back().first;
    for (const auto & x : p) {
        const double r = x.second - (double) q[(size_t) x.first];
        if (r > 0.0) {
            last = x.first;
            acc += r;
            if (target < acc) {
                return x.first;
            }
        }
    }
    return last;
}

double sparse_prob(const std::vector<std::pair<int32_t, double>> & dist, int32_t id) {
    for (const auto & x : dist) {
        if (x.first == id) { return x.second; }
        if (x.first > id) { break; }
    }
    return 0.0;
}

int32_t spec_residual_sparse(const std::vector<std::pair<int32_t, double>> & p,
                             const std::vector<std::pair<int32_t, double>> & q, double u) {
    double sum = 0.0;
    for (const auto & x : p) {
        const double r = x.second - sparse_prob(q, x.first);
        if (r > 0.0) { sum += r; }
    }
    if (!(sum > 0.0)) {
        return p.empty() ? -1 : p.back().first;
    }
    const double target = u * sum;
    double       acc    = 0.0;
    int32_t      last   = p.back().first;
    for (const auto & x : p) {
        const double r = x.second - sparse_prob(q, x.first);
        if (r > 0.0) {
            last = x.first;
            acc += r;
            if (target < acc) { return x.first; }
        }
    }
    return last;
}

// The row a step reads must be finite: a NaN there is the conversation's state dropped.
void check_row(const float * row, uint32_t n_vocab, int64_t at) {
    for (uint32_t i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(row[i])) {
            throw error(strf("non-finite logits (NaN or infinity) at position %lld: the conversation's state was "
                             "dropped", (long long) at));
        }
    }
}

}  // namespace

// --- keys ------------------------------------------------------------------------------------------------------------

bool draft_key(const std::string & key, const std::string & value, draft_params & p, std::string & err) {
    err.clear();
    int64_t v = 0;
    auto    bad = [&](const char * want) { err = key + "=" + value.substr(0, 40) + ": " + want; };
    if (key == "spec") {
        if (!to_whole(value, v) || v < 1 || v > SPEC_MAX) {
            bad("a whole number from 1 to 16 is needed (1: no drafting)");
        } else {
            p.window          = (int32_t) v;
            p.window_explicit = true;
        }
    } else if (key == "spec_n_min") {
        if (!to_whole(value, v) || v < 0 || v > SPEC_MAX - 1) {
            bad("a whole number from 0 to 15 is needed");
        } else {
            p.n_min = (int32_t) v;
        }
    } else if (key == "spec_min_p") {
        if (!to_share(value, p.min_p)) {
            bad("a number from 0 to 1 is needed");
        } else {
            p.min_p_explicit = true;
        }
    } else if (key == "spec_cum") {
        if (!to_share(value, p.cum)) {
            bad("a number from 0 to 1 is needed");
        }
    } else if (key == "suffix_draft") {
        if (!to_whole(value, v) || v < 0 || v > 64) {
            bad("0 (no prompt lookup), 1 (on) or the shortest suffix it matches, 2 to 64, is needed");
        } else if (v == 0) {
            p.lookup = false;
        } else {
            p.lookup = true;
            if (v > 1) {
                p.lookup_min          = (int32_t) v;
                p.lookup_min_explicit = true;
            }
        }
    } else if (key == "lookup_trust") {
        if (!to_whole(value, v) || v < 0 || v > 1) {
            bad("0 or 1 is needed");
        } else {
            p.lookup_trust = v == 1;
        }
    } else if (key == "spec_mtp") {
        if (!to_whole(value, v) || v < 0 || v > 1) {
            bad("0 or 1 is needed");
        } else {
            p.mtp = v == 1;
        }
    } else {
        return false;
    }
    return true;
}

const char * draft_choice_name(bool mtp, bool lookup) {
    return mtp ? (lookup ? "mtp+lookup" : "mtp") : (lookup ? "lookup" : "off");
}

// --- the MTP head ----------------------------------------------------------------------------------------------------

void mtp_drafter::propose(const draft_query & q, draft_proposal & out) {
    out.clear();
    if (q.be == nullptr || q.n_hist == 0 || q.n_max <= 0) {
        return;
    }
    const int32_t last = q.hist[q.n_hist - 1];
    // A request with a sample draws every draft from the head's own row through the request's sampler, one head
    // step at a time so that each row follows the draft drawn before it; the row's distribution is the draft's q
    // and the head's confidence in its top token (what draft() measures p_min against) is the same floor as there.
    if (q.q_smp != nullptr && q.rng != nullptr) {
        if (q.q_smp->nucleus_eligible()) {
            std::vector<std::pair<int32_t, double>> dist;
            int32_t tok = last;
            float   c   = 1.0f;
            bool    nuc_ok = true;
            bool    any_step = false;
            for (int32_t i = 0; i < q.n_max; ++i) {
                top_nucleus tn;
                float       p_top = 0.0f;
                if (!q.be->draft_nucleus(q.seq, tok, i == 0, tn, p_top)) {
                    if (!any_step) { nuc_ok = false; }
                    break;
                }
                ++out.steps_run;
                any_step = true;
                const float eff_p_min = sampled_mtp_step_min_p(i, q.p_min, q.progressive_conf);
                if (i >= q.n_free && p_top < eff_p_min) {
                    break;
                }
                if (!q.q_smp->distribution_nucleus(tn, dist)) {
                    if (out.tokens.empty()) { nuc_ok = false; }
                    break;
                }
                const int32_t d = spec_draw(dist, q.rng->uniform());
                if (d < 0) {
                    break;
                }
                const double qd = sparse_prob(dist, d);
                const float  sp = std::min(1.0f, std::max(0.0f, (float) qd));
                out.q_sparse.push_back(dist);
                out.tokens.push_back(d);
                out.step_p.push_back(sp);
                c *= sp;
                out.cum.push_back(c);
                tok = d;
            }
            if (nuc_ok && any_step) {
                return;
            }
            out.clear();
        }
        const uint32_t                         V = q.be->info().n_vocab;
        std::vector<float>                     row;
        std::vector<std::pair<int32_t, double>> dist;
        int32_t                                tok = last;
        float                                  c   = 1.0f;
        bool                                   rows = false;
        for (int32_t i = 0; i < q.n_max; ++i) {
            float p_top = 0.0f;
            if (!q.be->draft_row(q.seq, tok, i == 0, row, p_top) || row.size() != (size_t) V) {
                break;
            }
            ++out.steps_run;
            rows = true;
            const float eff_p_min = sampled_mtp_step_min_p(i, q.p_min, q.progressive_conf);
            if (i >= q.n_free && p_top < eff_p_min) {
                break;
            }
            q.q_smp->distribution(row.data(), dist);
            const int32_t d = spec_draw(dist, q.rng->uniform());
            if (d < 0) {
                break;
            }
            out.q.resize((out.tokens.size() + 1) * (size_t) V, 0.0f);
            float * qr = out.q.data() + out.tokens.size() * (size_t) V;
            for (const auto & x : dist) {
                qr[(size_t) x.first] = (float) x.second;
            }
            const float sp = std::min(1.0f, std::max(0.0f, qr[(size_t) d]));
            out.tokens.push_back(d);
            out.step_p.push_back(sp);
            // the confidence in the draft that was drawn (what draft() reports for its top token when it is that one)
            c *= sp;
            out.cum.push_back(c);
            tok = d;
        }
        if (rows) {
            return;  // the head gave its rows: the drafts are drawn from q
        }
        out.clear();  // no rows: the point-mass path below
    }
    // the first n_free drafts come whatever their confidence: the head is then asked without a floor and the
    // floor is applied here, from its confidences
    const bool own_floor = q.n_free > 0;
    q.be->draft_p(q.seq, last, q.n_max, own_floor ? 0.0f : q.p_min, out.tokens, p_);
    from_top(q, out, 0);
}

// The proposal from the head's top tokens (out.tokens) and their confidences (p_), as draft_p() gave them.
// steps: the head steps that ran, when the backend said (a batched chain); 0: as draft_p() runs them.
void mtp_drafter::from_top(const draft_query & q, draft_proposal & out, int32_t steps) {
    const bool own_floor = q.n_free > 0;
    if (out.tokens.size() > (size_t) q.n_max) {
        out.tokens.resize((size_t) q.n_max);
    }
    const size_t raw_n = out.tokens.size();
    out.steps_run      = steps > 0 ? steps
                                   : own_floor ? (int32_t) raw_n
                                               : (raw_n < (size_t) q.n_max ? (int32_t) raw_n + 1 : q.n_max);
    const bool told    = p_.size() >= out.tokens.size();
    if (own_floor && told) {
        for (size_t i = (size_t) q.n_free; i < out.tokens.size(); ++i) {
            if (p_[i] < q.p_min) {
                out.tokens.resize(i);
                break;
            }
        }
    }
    float c = 1.0f;
    out.step_p.reserve(out.tokens.size());
    out.cum.reserve(out.tokens.size());
    for (size_t i = 0; i < out.tokens.size(); ++i) {
        const float sp = told ? std::min(1.0f, std::max(0.0f, p_[i])) : 1.0f;
        out.step_p.push_back(sp);
        c *= sp;
        out.cum.push_back(c);
    }
}

// batched MTP drafting: propose() around backend::draft_batch(). The chain asks the backend for what propose()
// asks it: the head's top tokens (draft_p) or, for a request with a sample that reads the compact summaries, the
// head's rows one step at a time (draft_nucleus), each drawn from here as propose() draws it. Everything else
// (a request whose draws read the full rows, a query without a backend) is left to batch_end(), which then
// proposes alone.
void mtp_drafter::batch_begin(const draft_query & q, draft_chain & c, draft_proposal & out) {
    out.clear();
    c       = draft_chain();
    b_mode_ = 0;
    b_ok_   = true;
    b_any_  = false;
    b_c_    = 1.0f;
    if (q.be == nullptr || q.n_hist == 0 || q.n_max <= 0) {
        return;
    }
    const int32_t last = q.hist[q.n_hist - 1];
    if (q.q_smp != nullptr && q.rng != nullptr) {
        if (!q.q_smp->nucleus_eligible()) {
            return;
        }
        b_mode_ = 2;
        c.seq   = q.seq;
        c.last  = last;
        c.n_max = q.n_max;
        draft_proposal * const o  = &out;
        const draft_query      qq = q;
        c.pick = [this, o, qq](int32_t i, const top_nucleus * tn, float p_top) -> int32_t {
            if (tn == nullptr) {
                if (!b_any_) { b_ok_ = false; }
                return -1;
            }
            ++o->steps_run;
            b_any_ = true;
            const float eff_p_min = sampled_mtp_step_min_p(i, qq.p_min, qq.progressive_conf);
            if (i >= qq.n_free && p_top < eff_p_min) {
                return -1;
            }
            std::vector<std::pair<int32_t, double>> dist;
            if (!qq.q_smp->distribution_nucleus(*tn, dist)) {
                if (o->tokens.empty()) { b_ok_ = false; }
                return -1;
            }
            const int32_t d = spec_draw(dist, qq.rng->uniform());
            if (d < 0) {
                return -1;
            }
            const double qd = sparse_prob(dist, d);
            const float  sp = std::min(1.0f, std::max(0.0f, (float) qd));
            o->q_sparse.push_back(std::move(dist));
            o->tokens.push_back(d);
            o->step_p.push_back(sp);
            b_c_ *= sp;
            o->cum.push_back(b_c_);
            return d;
        };
        return;
    }
    b_mode_ = 1;
    c.seq   = q.seq;
    c.last  = last;
    c.n_max = q.n_max;
    c.p_min = q.n_free > 0 ? 0.0f : q.p_min;
}

void mtp_drafter::batch_end(const draft_query & q, draft_chain & c, draft_proposal & out) {
    if (b_mode_ == 2) {
        c.pick = nullptr;
        if (b_ok_ && b_any_) {
            return;  // drawn from the head's rows, as propose() does
        }
        propose(q, out);  // no summary for its first row: alone, through the full rows (nothing was drawn yet)
        return;
    }
    if (b_mode_ != 1) {
        propose(q, out);
        return;
    }
    out.clear();
    out.tokens = c.tokens;
    p_         = c.p;
    from_top(q, out, c.steps);
}

// --- the prompt lookup -------------------------------------------------------------------------------------------------

uint64_t lookup_drafter::key_at(size_t end) const {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t i = end + 1 - (size_t) m_; i <= end; ++i) {
        h ^= (uint64_t) (uint32_t) toks_[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
    }
    return h | 1ull;  // non-zero (0 marks empty slot)
}

void lookup_drafter::grow_table() {
    const size_t next_cap = table_.empty() ? 1024u : table_.size() * 2u;
    std::vector<slot> next(next_cap);
    const size_t nmask = next_cap - 1u;
    for (const slot & s : table_) {
        if (s.key == 0) {
            continue;
        }
        size_t p = (size_t) (s.key & nmask);
        while (next[p].key != 0) {
            p = (p + 1u) & nmask;
        }
        next[p] = s;
    }
    table_.swap(next);
    mask_ = nmask;
}

void lookup_drafter::index(size_t i) {
    if (i + 1 < (size_t) m_ || i > (size_t) std::numeric_limits<int32_t>::max()) {
        return;
    }
    if (used_ * 2u >= table_.size()) {
        grow_table();
    }
    const uint64_t k = key_at(i);
    size_t         p = (size_t) (k & mask_);
    for (;;) {
        slot & s = table_[p];
        if (s.key == 0) {
            s.key = k;
            s.pos = (int32_t) i;
            ++used_;
            return;
        }
        if (s.key == k) {
            prev_[i] = s.pos;
            s.pos    = (int32_t) i;
            return;
        }
        p = (p + 1u) & mask_;
    }
}

void lookup_drafter::begin(const int32_t * prompt, size_t n) {
    toks_.assign(prompt, prompt + n);
    prev_.assign(n, -1);
    size_t cap = 1024u;
    while (cap < (n + 256u) * 2u) {
        cap <<= 1u;
    }
    table_.assign(cap, slot{});
    mask_  = cap - 1u;
    used_  = 0;
    match_ = 0;
    for (size_t i = 0; i < n; ++i) {
        index(i);
    }
}

void lookup_drafter::wrote(int32_t tok) {
    toks_.push_back(tok);
    prev_.push_back(-1);
    index(toks_.size() - 1);
}

void lookup_drafter::propose(const draft_query & q, draft_proposal & out) {
    out.clear();
    match_ = 0;
    pos_   = -1;
    if (q.n_max <= 0 || toks_.size() < (size_t) m_ + 1) {
        return;
    }
    const int64_t e = (int64_t) toks_.size() - 1;
    constexpr int CAND_MAX  = 64;  // earlier occurrences looked at, the latest first
    constexpr int MATCH_MAX = 64;  // a suffix is compared this far back
    int32_t       cand[CAND_MAX];
    int           cand_len[CAND_MAX];
    int           n_cand = 0;
    int64_t       best = -1;
    int           best_len = 0;
    for (int64_t c = prev_[(size_t) e]; c >= 0 && n_cand < CAND_MAX; c = prev_[(size_t) c]) {
        int len = 0;  // tokens that agree, going back from c and from e
        while (len < MATCH_MAX && c - len >= 0 && toks_[(size_t) (c - len)] == toks_[(size_t) (e - len)]) {
            ++len;
        }
        if (len < m_) {
            continue;  // two suffixes with one key
        }
        cand[n_cand]     = (int32_t) c;
        cand_len[n_cand] = len;
        ++n_cand;
        if (len > best_len) {  // (the latest of the longest: the walk goes from the latest back)
            best_len = len;
            best     = c;
        }
    }
    if (best < 0) {
        return;
    }
    match_ = best_len;
    pos_   = best;
    // what followed an occurrence at c: its tokens up to the conversation's end, then the same again (a text that
    // repeats with the period e - c goes on repeating)
    auto follow = [&](int64_t c, int i) {
        const int64_t d = e - c;
        return toks_[(size_t) (c + 1 + (int64_t) i % d)];
    };
    const int n = q.n_max;
    out.tokens.resize((size_t) n);
    for (int i = 0; i < n; ++i) {
        out.tokens[(size_t) i] = follow(best, i);
    }
    // When draft_policy (or lookup_trust) gates the proposal by match length, return the full longest-suffix
    // continuation without diluting it against unrelated shorter collisions.
    if (q.p_min <= 0.0f || q.n_free >= n) {
        out.step_p.assign((size_t) n, 1.0f);
        out.cum.assign((size_t) n, 1.0f);
        return;
    }
    // Legacy floor path: only compare candidates matching at the same best_len specificity.
    int32_t top_cand[CAND_MAX];
    int     n_top = 0;
    for (int j = 0; j < n_cand; ++j) {
        if (cand_len[j] == best_len) {
            top_cand[n_top++] = cand[j];
        }
    }
    bool agree[CAND_MAX];
    std::fill(agree, agree + n_top, true);
    for (int i = 0; i < n; ++i) {
        int a = 0;
        for (int j = 0; j < n_top; ++j) {
            agree[j] = agree[j] && follow(top_cand[j], i) == out.tokens[(size_t) i];
            a += agree[j];
        }
        const float c = (float) a / (float) (n_top + 1);
        if (i >= q.n_free && c < q.p_min) {
            out.tokens.resize((size_t) i);
            break;
        }
        out.step_p.push_back(c);
        out.cum.push_back(c);
    }
}

void lookup_drafter::propose_after(const int32_t * tail, size_t n_tail, int32_t n_max,
                                   std::vector<int32_t> & ext, int32_t & match_len) const {
    ext.clear();
    match_len = 0;
    if (n_max <= 0 || n_tail == 0 || table_.empty()) {
        return;
    }
    const size_t N   = toks_.size();
    const size_t tot = N + n_tail;
    if (tot < (size_t) m_ + 1u) {
        return;
    }
    auto at = [&](size_t idx) -> int32_t {
        return idx < N ? toks_[idx] : tail[idx - N];
    };
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t i = tot - (size_t) m_; i < tot; ++i) {
        h ^= (uint64_t) (uint32_t) at(i) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
    }
    const uint64_t k = h | 1ull;
    size_t         p = (size_t) (k & mask_);
    int32_t        head = -1;
    for (;;) {
        const slot & s = table_[p];
        if (s.key == 0) {
            return;
        }
        if (s.key == k) {
            head = s.pos;
            break;
        }
        p = (p + 1u) & mask_;
    }
    constexpr int CAND_MAX  = 64;
    constexpr int MATCH_MAX = 64;
    int64_t       best      = -1;
    int           best_len  = 0;
    int           n_cand    = 0;
    const int64_t e         = (int64_t) tot - 1;
    for (int64_t c = head; c >= 0 && n_cand < CAND_MAX; c = prev_[(size_t) c]) {
        int len = 0;
        while (len < MATCH_MAX && c - len >= 0 && toks_[(size_t) (c - len)] == at((size_t) (e - len))) {
            ++len;
        }
        if (len < m_) {
            continue;
        }
        ++n_cand;
        if (len > best_len) {
            best_len = len;
            best     = c;
        }
    }
    if (best < 0 || best_len < 4) {
        return;
    }
    match_len       = best_len;
    const int64_t d = e - best;
    if (d <= 0) {
        return;
    }
    ext.resize((size_t) n_max);
    for (int i = 0; i < n_max; ++i) {
        ext[(size_t) i] = at((size_t) (best + 1 + (int64_t) i % d));
    }
}

// --- the lookup through JSON escaping --------------------------------------------------------------------------------

bool draft_vocab::from_gguf(const std::vector<std::string> & tokens, const std::vector<int32_t> & types,
                            const std::string & args_text) {
    bytes.clear();
    ids_.clear();
    max_len_ = 0;
    args_id  = -1;
    if (tokens.empty() || types.size() != tokens.size()) {
        return false;
    }
    // GPT-2's byte alphabet: the printable Latin-1 bytes are their own characters, the others U+0100 up in order
    int32_t of_cp[256 + 256];
    std::fill(of_cp, of_cp + 512, -1);
    int n_other = 0;
    for (int b = 0; b < 256; ++b) {
        const bool self = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        of_cp[self ? b : 256 + n_other++] = b;
    }
    bytes.assign(tokens.size(), std::string());
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == args_text && args_id < 0) {
            args_id = (int32_t) i;
        }
        if (types[i] != 1) {
            continue;  // (control, user-defined, unused: not text a string is made of)
        }
        const std::string & t = tokens[i];
        std::string         raw;
        bool                ok = !t.empty();
        for (size_t k = 0; ok && k < t.size();) {
            const uint8_t c = (uint8_t) t[k];
            uint32_t      cp;
            if (c < 0x80) {
                cp = c;
                k += 1;
            } else if ((c & 0xe0) == 0xc0 && k + 1 < t.size()) {
                cp = ((uint32_t) (c & 0x1f) << 6) | ((uint8_t) t[k + 1] & 0x3f);
                k += 2;
            } else {
                ok = false;
                break;
            }
            if (cp >= 512 || of_cp[cp] < 0) {
                ok = false;
                break;
            }
            raw.push_back((char) of_cp[cp]);
        }
        if (ok) {
            bytes[i].swap(raw);
        }
    }
    if (args_id < 0) {
        bytes.clear();
        return false;
    }
    bytes[(size_t) args_id].clear();
    index();
    return true;
}

void draft_vocab::index() {
    ids_.clear();
    max_len_ = 0;
    ids_.reserve(bytes.size() * 2u);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const std::string & b = bytes[i];
        if (b.empty() || b.size() > 48u) {  // (longer tokens are runs of one character: shorter ones make them up)
            continue;
        }
        ids_.emplace(std::string_view(b), (int32_t) i);  // (the first id of a text)
        max_len_ = std::max(max_len_, b.size());
    }
}

void draft_vocab::encode(const char * s, size_t n, int32_t n_max, std::vector<int32_t> & out) const {
    size_t p = 0;
    for (int32_t k = 0; k < n_max && p < n; ++k) {
        size_t l = std::min(max_len_, n - p);
        for (; l > 0; --l) {
            const auto it = ids_.find(std::string_view(s + p, l));
            if (it != ids_.end()) {
                out.push_back(it->second);
                break;
            }
        }
        if (l == 0) {
            return;
        }
        p += l;
    }
}

void json_lookup::text_to(size_t n_tokens) {
    if (off_.empty()) {
        off_.push_back(0);
    }
    const std::vector<int32_t> & h = *hist_;
    for (size_t i = off_.size() - 1; i < n_tokens && i < h.size(); ++i) {
        const int32_t t = h[i];
        if (t >= 0 && (size_t) t < v_->bytes.size() && !v_->bytes[(size_t) t].empty()) {
            text_ += v_->bytes[(size_t) t];
        } else {
            text_.push_back('\0');  // a control token: no source runs across it
        }
        off_.push_back((uint64_t) text_.size());
    }
}

void json_lookup::begin() {
    text_.clear();
    off_.clear();
    on_ = in_str_ = quit_ = false;
    anchor_ = -1;
    if (v_ == nullptr || v_->args_id < 0 || hist_ == nullptr) {
        return;
    }
    // a prompt that ends inside a tool call's arguments: the last control token before its end is [ARGS]
    const std::vector<int32_t> & h   = *hist_;
    const size_t                 n   = h.size();
    const size_t                 far = n > 262144u ? n - 262144u : 0;
    for (size_t i = n; i > far; --i) {
        const int32_t t = h[i - 1];
        if (t >= 0 && (size_t) t < v_->bytes.size() && !v_->bytes[(size_t) t].empty()) {
            continue;
        }
        if (t == v_->args_id) {
            text_to(n);
            on_     = true;
            in_str_ = false;
            depth_  = 0;
            part_   = 0;
            for (size_t k = i; k < n && on_; ++k) {
                feed(h[k], k);
            }
        }
        break;
    }
}

void json_lookup::wrote() {
    if (v_ == nullptr || v_->args_id < 0 || hist_ == nullptr || hist_->empty()) {
        return;
    }
    const size_t  at = hist_->size() - 1;
    const int32_t t  = (*hist_)[at];
    if (t == v_->args_id) {
        text_to(at + 1);  // (the first time: the whole conversation so far)
        on_     = true;
        in_str_ = false;
        quit_   = false;
        depth_  = 0;
        part_   = 0;
        anchor_ = -1;
        return;
    }
    if (!on_) {
        return;
    }
    text_to(at + 1);
    feed(t, at);
}

void json_lookup::ubyte(uint8_t b) {
    if (n_tail_ < 8) {
        tail_[n_tail_++] = b;
    } else {
        std::copy(tail_ + 1, tail_ + 8, tail_);
        tail_[7] = b;
    }
    if (anchor_ >= 0) {
        if ((uint64_t) anchor_ < text_.size() && (uint8_t) text_[(size_t) anchor_] == b) {
            ++anchor_;
            ++run_;
        } else {
            anchor_ = -1;
            run_    = 0;
        }
    }
}

void json_lookup::feed(int32_t tok, size_t index) {
    if (tok < 0 || (size_t) tok >= v_->bytes.size() || v_->bytes[(size_t) tok].empty()) {
        on_ = in_str_ = false;  // a control token: the call is over
        anchor_ = -1;
        return;
    }
    for (const char ch : v_->bytes[(size_t) tok]) {
        const uint8_t c = (uint8_t) ch;
        if (!in_str_) {
            if (c == '"') {
                in_str_  = true;
                quit_    = false;
                part_    = 0;
                str_tok_ = (int64_t) index;
                anchor_  = -1;
                run_     = 0;
                n_tail_  = 0;
                strikes_ = 0;
                crossed_ = false;
            } else if (c == '{' || c == '[') {
                ++depth_;
            } else if (c == '}' || c == ']') {
                if (--depth_ <= 0) {
                    on_ = false;  // the arguments are closed
                    return;
                }
            }
            continue;
        }
        if (part_ == 1) {  // the character after a backslash
            part_ = 0;
            if (c == 'u') {
                part_   = 2;  // \uXXXX: not followed (models write such text as it is)
                anchor_ = -1;
                run_    = 0;
                continue;
            }
            const bool    had = anchor_ >= 0;
            const uint8_t u   = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
            ubyte(u);
            if (had && anchor_ < 0) {
                // the source did not go on with the escaped character. A source that is escaped text itself (an
                // earlier tool call) fails so at every escape: after two such, this string is the token lookup's
                if (++strikes_ >= 2 && !crossed_) {
                    quit_ = true;
                }
            } else if (had) {
                crossed_ = true;
            }
        } else if (part_ >= 2) {
            part_ = part_ < 5 ? part_ + 1 : 0;
        } else if (c == '\\') {
            part_ = 1;
        } else if (c == '"') {
            in_str_ = false;
            anchor_ = -1;
        } else {
            ubyte(c);
        }
    }
}

bool json_lookup::propose(int64_t lk_pos, int32_t lk_match, int32_t n_max, std::vector<int32_t> & out, int32_t & match) {
    out.clear();
    if (!in_string() || part_ > 1 || n_max <= 0) {
        return false;
    }
    if (anchor_ < 0 && part_ == 0 && lk_pos >= 0 && lk_pos < str_tok_ && (size_t) lk_pos + 1 < off_.size() &&
        n_tail_ > 0) {
        // the token lookup found the string's last tokens before the string: the source goes on after them, when
        // the string's last bytes are the bytes there
        const uint64_t a = off_[(size_t) lk_pos + 1];
        if (a >= (uint64_t) n_tail_ && std::equal(tail_, tail_ + n_tail_, text_.data() + (size_t) a - (size_t) n_tail_,
                                                   [](uint8_t x, char y) { return x == (uint8_t) y; })) {
            anchor_ = (int64_t) a;
            run_    = n_tail_;
        }
    }
    if (anchor_ < 0) {
        return false;
    }
    // The source's own tokens first, while the anchor stands at one's start and the token needs no escaping: they
    // are the tokenizer's cut of that text, which the longest match below only approximates.
    size_t a = (size_t) anchor_;
    if (part_ == 0) {
        const auto it = std::lower_bound(off_.begin(), off_.end(), (uint64_t) a);
        if (it != off_.end() && *it == (uint64_t) a) {
            for (size_t idx = (size_t) (it - off_.begin()); idx + 1 < off_.size() && (int32_t) out.size() < n_max; ++idx) {
                const int32_t t = (*hist_)[idx];
                if (t < 0 || (size_t) t >= v_->bytes.size() || v_->bytes[(size_t) t].empty()) {
                    break;
                }
                const std::string & b = v_->bytes[(size_t) t];
                bool                plain = true;
                for (const char ch : b) {
                    const uint8_t c = (uint8_t) ch;
                    plain           = plain && c >= 0x20 && c != '"' && c != '\\';
                }
                if (!plain) {
                    break;
                }
                out.push_back(t);
                a += b.size();
            }
        }
    }
    const int32_t n_copied = (int32_t) out.size();
    n_max -= n_copied;
    // then the source's next bytes, up to a control token, as a JSON string writes them
    const size_t lim = std::min(text_.size(), a + (size_t) n_max * 16u + 64u + v_->max_len());
    esc_.clear();
    size_t e = a;
    for (; e < lim; ++e) {
        const uint8_t c = (uint8_t) text_[e];
        if (c == 0) {
            break;
        }
        switch (c) {
            case '"':  esc_ += "\\\""; break;
            case '\\': esc_ += "\\\\"; break;
            case '\n': esc_ += "\\n"; break;
            case '\r': esc_ += "\\r"; break;
            case '\t': esc_ += "\\t"; break;
            case '\b': esc_ += "\\b"; break;
            case '\f': esc_ += "\\f"; break;
            default:
                if (c < 0x20) {
                    static const char hex[] = "0123456789abcdef";
                    esc_ += "\\u00";
                    esc_.push_back(hex[c >> 4]);
                    esc_.push_back(hex[c & 15]);
                } else {
                    esc_.push_back((char) c);
                }
        }
    }
    size_t from = 0;
    if (part_ == 1) {  // the string ends at a backslash: the source's next character must be an escaped one
        if (esc_.empty() || esc_[0] != '\\') {
            return false;
        }
        from = 1;
    }
    if (n_max <= 0) {
        esc_.clear();
        from = 0;
    }
    // (a text cut by `lim` and not by its end: the last max_len bytes are not cut into tokens, their tokens could
    // be other ones with the bytes that follow)
    size_t n = esc_.size() - from;
    if (e == lim && lim < text_.size() && n > v_->max_len()) {
        n -= v_->max_len();
    }
    v_->encode(esc_.data() + from, n, n_max, out);
    if (out.empty()) {
        return false;
    }
    match = std::max<int32_t>(lk_match, (int32_t) std::min<int64_t>(64, run_ / 3));
    return true;
}

// --- online cost-aware drafting policy -------------------------------------------------------------------------------

namespace {

// Relative verify-forward cost curve for unmeasured window sizes (replaced as soon as each size is measured).
constexpr double kPolShape[draft_policy::kMaxT + 1] = {
    0.0,  1.00, 1.15, 1.32, 1.50, 1.70, 1.92, 2.15, 2.40,
    2.65, 2.90, 3.15, 3.40, 3.65, 3.90, 4.15, 4.40,
};
constexpr int64_t kPolBandEdge[draft_policy::kBands - 1] = {8192, 65536};
constexpr double  kPolLkPriorQ[draft_policy::kBuckets]   = {0.65, 0.84, 0.92, 0.96};
constexpr double  kPolPriorN                             = 4.0;
constexpr double  kPolCostAlpha                          = 0.10;
constexpr double  kPolDraftAlpha                         = 0.12;
constexpr double  kPolMtpAlpha                           = 0.06;
constexpr double  kPolMtpLockMinN                        = 16.0;
constexpr double  kPolMtpLockRatio                       = 0.94;
constexpr double  kPolMtpCooldownBase                    = 16.0;
constexpr int     kPolMtpMaxBackoff                      = 3;
constexpr int     kPolMtpProbeRounds                     = 4;
constexpr double  kPolLkDecay                            = 0.97;
constexpr double  kPolOddsDecay                          = 0.995;
constexpr double  kPolPosDecay                           = 0.96;
constexpr double  kPolOutlier                            = 2.0;
constexpr double  kPolOutlierW                           = 0.25;
constexpr double  kPolStale                              = 256.0;
constexpr double  kPolTryOdds                            = 0.50;
constexpr double  kPolLkMargin                           = 0.05;
constexpr int     kPolProbes                             = 3;

double pol_unit(double c) {
    return c > 0.0 ? std::min(c, 1.0) : 0.0;
}

}  // namespace

draft_policy::draft_policy() = default;

void draft_policy::set_repeatable(bool on) {
    repeatable_ = on;
}

int draft_policy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

void draft_policy::set_context(int64_t pos) {
    int b = 0;
    while (b < kBands - 1 && pos >= kPolBandEdge[b]) {
        ++b;
    }
    if (b == band_) {
        return;
    }
    auto measured = [&](int k) {
        for (int t = 1; t <= kMaxT; ++t) {
            if (cost_n_[k][t] > 0.0) {
                return true;
            }
        }
        return false;
    };
    if (!measured(b)) {
        for (int d = 1; d < kBands; ++d) {
            const int src = (b - d >= 0 && measured(b - d))      ? b - d
                            : (b + d < kBands && measured(b + d)) ? b + d
                                                                  : -1;
            if (src < 0) {
                continue;
            }
            for (int t = 1; t <= kMaxT; ++t) {
                if (cost_n_[src][t] > 0.0) {
                    cost_[b][t]   = cost_[src][t];
                    cost_n_[b][t] = 1.0;
                    last_[b][t]   = rounds_;
                }
            }
            break;
        }
    }
    band_ = b;
}

double draft_policy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (repeatable_) {
        return kPolShape[t];
    }
    const auto & c  = cost_[band_];
    const auto & cn = cost_n_[band_];
    if (cn[t] > 0.0) {
        return c[t];
    }
    double num = 0.0, den = 0.0;
    for (int u = 1; u <= kMaxT; ++u) {
        if (cn[u] > 0.0) {
            const double w = std::min(cn[u], 20.0);
            num += w * c[u] * kPolShape[t] / kPolShape[u];
            den += w;
        }
    }
    return den > 0.0 ? num / den : kPolShape[t];
}

bool draft_policy::stale(int rows) const {
    if (repeatable_) {
        return false;
    }
    rows = std::clamp(rows, 1, kMaxT);
    return cost_n_[band_][rows] > 0.0 && rounds_ - last_[band_][rows] > kPolStale;
}

bool draft_policy::unsure(int rows) const {
    if (repeatable_) {
        return false;
    }
    rows = std::clamp(rows, 1, kMaxT);
    return cost_n_[band_][rows] < (double) kPolProbes || stale(rows);
}

double draft_policy::row_ms(int rows) const {
    rows = std::clamp(rows, 1, kMaxT);
    if (repeatable_) {
        return kPolShape[rows];
    }
    double c = cost_ms(rows);
    for (int u = rows + 1; u <= kMaxT; ++u) {
        if (cost_n_[band_][u] > 0.0 && !stale(u)) {
            c = std::min(c, cost_[band_][u]);
        }
    }
    return std::max(c, 1e-4);
}

double draft_policy::sample_cap(int rows) const {
    const auto & c  = cost_[band_];
    const auto & cn = cost_n_[band_];
    if (cn[rows] > 0.0) {
        return kPolOutlier * c[rows];
    }
    for (int u = rows + 1; u <= kMaxT; ++u) {
        if (cn[u] > 0.0) {
            return kPolOutlier * c[u];
        }
    }
    for (int u = rows - 1; u >= 1; --u) {
        if (cn[u] > 0.0) {
            return kPolOutlier * c[u] * kPolShape[rows] / kPolShape[u];
        }
    }
    return std::numeric_limits<double>::infinity();
}

double draft_policy::draft_step_ms() const {
    if (repeatable_) {
        return 0.15 * kPolShape[1];
    }
    // Prefer slope between measured multi-step MTP runs (separates step-0 catchup from marginal draft step).
    int lo = 0, hi = 0;
    for (int k = 1; k < kMaxT; ++k) {
        if (dcost_n_[k] >= 2.0) {
            if (lo == 0) {
                lo = k;
            }
            hi = k;
        }
    }
    if (lo > 0 && hi > lo) {
        const double slope = (dcost_[hi] - dcost_[lo]) / (double) (hi - lo);
        if (slope > 0.0) {
            return slope;
        }
    }
    if (dstep_n_ > 0.0) {
        return dstep_;
    }
    return 0.15 * row_ms(1);
}

double draft_policy::mtp_draft_ms(int k) const {
    if (k <= 0) {
        return 0.0;
    }
    k = std::clamp(k, 1, kMaxT - 1);
    if (repeatable_) {
        return (double) k * draft_step_ms();
    }
    if (dcost_n_[k] > 0.0) {
        return dcost_[k];
    }
    const double step = draft_step_ms();
    int          near = 0;
    for (int d = 1; d < kMaxT; ++d) {
        if (k - d >= 1 && dcost_n_[k - d] > 0.0) {
            near = k - d;
            break;
        }
        if (k + d < kMaxT && dcost_n_[k + d] > 0.0) {
            near = k + d;
            break;
        }
    }
    if (near > 0) {
        return std::max(0.0, dcost_[near] + (double) (k - near) * step);
    }
    return (double) k * step;
}

double draft_policy::mtp_tps() const {
    if (mtp_n_ > 0.0 && mtp_ms_ema_ > 0.0) {
        return mtp_tok_ema_ / mtp_ms_ema_;
    }
    const double e = 1.0 + 0.72 + 0.72 * 0.72 + 0.72 * 0.72 * 0.72;
    return e / (mtp_draft_ms(3) + row_ms(4));
}

double draft_policy::accept_rate(int i, double conf) const {
    conf        = pol_unit(conf);
    const int p = std::clamp(i, 0, kOddsPos - 1);
    const int b = std::min((int) (conf * kOddsBins), kOddsBins - 1);
    return (held_[p][b] + kPolPriorN * conf) / (seen_[p][b] + kPolPriorN);
}

double draft_policy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (lk_ok_[b] + kPolPriorN * kPolLkPriorQ[b]) / (lk_ok_[b] + lk_bad_[b] + kPolPriorN);
}

int draft_policy::choose_lookup(int max_k, int lk_avail, int match, bool mtp_on, bool lookup_trust) const {
    int cap = std::min(lk_avail, max_k);
    if (cap <= 0 || match <= 0) {
        return 0;
    }
    if (lookup_trust) {
        return cap;
    }
    // When MTP is available, require at least a 4-token suffix match so noisy prose trigrams do not displace MTP,
    // and cap short 4-5 token matches at 4 drafts so only longer matches (>= 6) fill the full verify window.
    if (mtp_on && match < 4) {
        return 0;
    }
    if (mtp_on && match < 6) {
        cap = std::min(cap, 4);
    }
    const double base   = mtp_on ? mtp_tps() : (1.0 / row_ms(1));
    const double q      = lookup_rate(match);
    double       e      = 1.0;
    double       qi     = 1.0;
    double       best_r = 0.0;
    int          best_k = 0;
    for (int k = 1; k <= cap; ++k) {
        qi *= q;
        e += qi;
        const double r = e / row_ms(k + 1);
        if (r > best_r) {
            best_r = r;
            best_k = k;
        }
    }
    if (best_k > 0 && best_r > base * (1.0 + kPolLkMargin)) {
        return best_k;
    }
    // Probe strong matches (>= 6 tokens) when either the bucket or the verify size has not been measured yet.
    if (match >= 6 && q >= 0.85) {
        const int probe_k = best_k > 0 ? best_k : std::min(cap, 4);
        if (lk_win_[bucket(match)] < (double) kPolProbes || unsure(probe_k + 1)) {
            return probe_k;
        }
    }
    return 0;
}

int draft_policy::plan_mtp_ask(int hard_max, int n_min) const {
    if (hard_max <= 0) {
        return 0;
    }
    const int floor_k = std::clamp(n_min, 0, hard_max);
    // If MTP has been measured enough times and consistently loses to plain 1-token decode
    // (e.g. heavy CPU-offload where verify_ms(2) + draft_ms(1) outweighs expected gain), skip MTP
    // for a bounded backoff cooldown and then re-probe a short burst so regime shifts (such as
    // thinking -> answer code segments) recover quickly without re-locking on a single probe.
    const char * min_k_env = std::getenv("MAYA_NC_MTP_MIN_K");
    const int eff_floor = (min_k_env && *min_k_env) ? std::clamp(std::atoi(min_k_env), floor_k, hard_max) : floor_k;
    const bool cold_stale = (mtp_ms_ema_ > 0.0 && mtp_ms_ema_ > row_ms(1) * 3.0 && !unsure(1));
    const bool reprobing  = mtp_locked_ && (mtp_probe_left_ > 0 || rounds_ >= mtp_lock_until_);
    if (eff_floor == 0 && mtp_locked_ && !reprobing && !cold_stale) {
        return 0;
    }
    // Evaluate maximum profitable burst depth k <= hard_max from exact conditional per-position acceptance
    // (blended with a high-confidence burst prior) and measured draft_ms(k) + verify_ms(k+1).
    double best_v = 1.0 / row_ms(1);
    int    max_k  = floor_k;
    double e      = 1.0;
    double qi     = 1.0;
    for (int k = 1; k <= hard_max; ++k) {
        const double burst_p = accept_rate(k - 1, 0.90);
        const double cond_p  = pos_tried_[k - 1] >= 4.0
                                   ? (pos_kept_[k - 1] + 1.5 * burst_p) / (pos_tried_[k - 1] + 1.5)
                                   : burst_p;
        qi *= cond_p;
        e += qi;
        const double v = e / (mtp_draft_ms(k) + row_ms(k + 1));
        if (v >= best_v * 0.98) {
            max_k = k;
        }
        if (v > best_v) {
            best_v = v;
        } else if (unsure(k + 1) && qi >= kPolTryOdds) {
            max_k = std::max(max_k, k);
        }
    }
    // Empirical mtp_locked_ (with bounded cooldown + re-probe) is the sole authority for disabling MTP.
    // While MTP is active or re-probing, keep at least k=1 so temporary per-position dips tighten
    // burst depth instead of silently returning 0 and freezing out MTP without a cooldown timer.
    if (max_k == 0) {
        max_k = 1;
    }
    return std::clamp(max_k, eff_floor, hard_max);
}

float draft_policy::plan_mtp_min_p(float fallback_min_p) const {
    if (mtp_n_ < 5.0 || (!repeatable_ && dstep_n_ < 3.0)) {
        return fallback_min_p;
    }
    const double v        = std::max(1.0 / row_ms(1), mtp_tps());
    const double avg_v_ms = std::max(0.0, (row_ms(4) - row_ms(1)) / 3.0);
    const double dc       = draft_step_ms() + avg_v_ms;
    const double p        = v * dc * 1.25;
    return (float) std::clamp(p, 0.35, 0.55);
}

int draft_policy::trim_mtp(const float * step_p, int n_avail, int n_min) const {
    if (n_avail <= n_min || step_p == nullptr) {
        return std::max(0, n_avail);
    }
    const int lo = std::clamp(n_min, 0, n_avail);
    double    q[kMaxT];
    double    all = 1.0;
    for (int i = 0; i < n_avail && i < kMaxT; ++i) {
        all *= accept_rate(i, step_p[i]);
        q[i] = all;
    }
    const int lim    = std::min(n_avail, kMaxT - 1);
    double    e      = 1.0;
    double    best_v = -1.0;
    int       best_k = lo;
    for (int k = 0; k <= lim; ++k) {
        if (k > 0) {
            e += q[k - 1];
        }
        if (k < lo) {
            continue;
        }
        const double v = e / row_ms(k + 1);
        if (v > best_v) {
            best_v = v;
            best_k = k;
        }
    }
    // Probe one step further when that verify size is unmeasured or stale and the next draft holds >= 50%.
    if (best_k < lim && q[best_k] >= kPolTryOdds && unsure(best_k + 2)) {
        return best_k + 1;
    }
    return best_k;
}

void draft_policy::observe_verify(int rows, double verify_ms) {
    rows = std::clamp(rows, 1, kMaxT);
    rounds_ += 1.0;
    if (repeatable_ || !(verify_ms > 0.0) || !std::isfinite(verify_ms)) {
        return;
    }
    double &     c   = cost_[band_][rows];
    double &     cn  = cost_n_[band_][rows];
    const double cap = sample_cap(rows);
    const double w   = verify_ms > cap ? kPolOutlierW : 1.0;
    const double ms  = std::min(verify_ms, cap);
    if (stale(rows)) {
        c  = ms;
        cn = (double) kPolProbes;
    } else {
        const double a = w * std::max(kPolCostAlpha, 1.0 / (cn + w));
        c              = cn > 0.0 ? (1.0 - a) * c + a * ms : ms;
        cn += w;
    }
    last_[band_][rows] = rounds_;
}

void draft_policy::observe_draft_steps(int steps, double draft_ms) {
    if (repeatable_ || steps <= 0 || steps >= kMaxT || !(draft_ms > 0.0) || !std::isfinite(draft_ms)) {
        return;
    }
    double &     dc  = dcost_[steps];
    double &     dcn = dcost_n_[steps];
    const double cap = dcn > 0.0 ? kPolOutlier * dc : std::numeric_limits<double>::infinity();
    const double w   = draft_ms > cap ? kPolOutlierW : 1.0;
    const double ms  = std::min(draft_ms, cap);
    const double a   = w * std::max(kPolDraftAlpha, 1.0 / (dcn + w));
    dc               = dcn > 0.0 ? (1.0 - a) * dc + a * ms : ms;
    dcn += w;

    const double per  = ms / (double) steps;
    const double scap = dstep_n_ > 0.0 ? kPolOutlier * dstep_ : std::numeric_limits<double>::infinity();
    const double sw   = per > scap ? kPolOutlierW : 1.0;
    const double sa   = sw * std::max(kPolDraftAlpha, 1.0 / (dstep_n_ + sw));
    dstep_            = dstep_n_ > 0.0 ? (1.0 - sa) * dstep_ + sa * std::min(per, scap) : per;
    dstep_n_ += sw;
}

void draft_policy::observe_mtp(const float * step_p, int offered, int accepted, int steps_run, int asked_k,
                               double draft_ms, double verify_ms) {
    const bool probe_due = mtp_locked_ && (mtp_probe_left_ > 0 || rounds_ >= mtp_lock_until_);
    if (probe_due && mtp_probe_left_ <= 0) {
        mtp_probe_left_ = kPolMtpProbeRounds;
        mtp_probe_tok_  = 0.0;
        mtp_probe_ms_   = 0.0;
        // Softly decay stale pre-lockout per-position odds so the fresh re-probe burst can
        // immediately reflect a regime shift (e.g. hard thinking -> structured code answer).
        for (int i = 0; i < kOddsPos; ++i) {
            pos_kept_[i] *= 0.25;
            pos_tried_[i] *= 0.25;
        }
    }
    observe_draft_steps(steps_run, draft_ms);
    observe_verify(offered + 1, verify_ms);
    if (step_p != nullptr) {
        for (int i = 0; i < offered && i <= accepted; ++i) {
            const double c = pol_unit(step_p[i]);
            const int    p = std::min(i, kOddsPos - 1);
            const int    b = std::min((int) (c * kOddsBins), kOddsBins - 1);
            held_[p][b]    = kPolOddsDecay * held_[p][b] + (i < accepted ? 1.0 : 0.0);
            seen_[p][b]    = kPolOddsDecay * seen_[p][b] + 1.0;
        }
    }
    const int ak = std::clamp(asked_k, 0, kOddsPos);
    // Conditional per-position acceptance: position i is reachable only when positions 0..i-1 held (i <= accepted).
    for (int i = 0; i < ak && i <= accepted; ++i) {
        pos_kept_[i]  = kPolPosDecay * pos_kept_[i] + (i < accepted ? 1.0 : 0.0);
        pos_tried_[i] = kPolPosDecay * pos_tried_[i] + 1.0;
    }
    const double got       = (double) accepted + 1.0;
    const bool   timing_ok = repeatable_ || (verify_ms > 0.0 && std::isfinite(verify_ms) && std::isfinite(draft_ms));
    if (!timing_ok) {
        return;
    }
    const double raw_total = repeatable_
                                 ? (mtp_draft_ms(steps_run) + row_ms(offered + 1))
                                 : (std::max(0.0, draft_ms) + verify_ms);
    if (!(raw_total > 0.0) || !std::isfinite(raw_total)) {
        return;
    }
    double cap = std::numeric_limits<double>::infinity();
    if (!repeatable_ && mtp_n_ >= 3.0 && mtp_ms_ema_ > 0.0) {
        cap = std::max(kPolOutlier * mtp_ms_ema_, mtp_draft_ms(steps_run) + sample_cap(offered + 1));
    }
    const double w     = raw_total > cap ? kPolOutlierW : 1.0;
    const double total = std::min(raw_total, cap);

    if (probe_due) {
        mtp_probe_tok_ += got;
        mtp_probe_ms_  += total;
        --mtp_probe_left_;
        if (mtp_probe_left_ == 0) {
            const double plain_v   = 1.0 / row_ms(1);
            const double probe_tps = mtp_probe_ms_ > 0.0 ? mtp_probe_tok_ / mtp_probe_ms_ : 0.0;
            if (probe_tps >= plain_v * kPolMtpLockRatio) {
                mtp_locked_      = false;
                mtp_lock_streak_ = 0;
                mtp_tok_ema_     = mtp_probe_tok_ / (double) kPolMtpProbeRounds;
                mtp_ms_ema_      = mtp_probe_ms_ / (double) kPolMtpProbeRounds;
                mtp_n_           = std::max(mtp_n_, kPolMtpLockMinN);
            } else {
                mtp_lock_streak_ = std::min(mtp_lock_streak_ + 1, kPolMtpMaxBackoff);
                mtp_lock_until_  = rounds_ + kPolMtpCooldownBase * (double) (1 << mtp_lock_streak_);
                const double a   = std::max(kPolMtpAlpha, 1.0 / (mtp_n_ + 1.0));
                mtp_tok_ema_     = (1.0 - a) * mtp_tok_ema_ + a * (mtp_probe_tok_ / (double) kPolMtpProbeRounds);
                mtp_ms_ema_      = (1.0 - a) * mtp_ms_ema_ + a * (mtp_probe_ms_ / (double) kPolMtpProbeRounds);
            }
        }
        return;
    }

    const double a = w * std::max(kPolMtpAlpha, 1.0 / (mtp_n_ + w));
    mtp_tok_ema_   = mtp_n_ > 0.0 ? (1.0 - a) * mtp_tok_ema_ + a * got : got;
    mtp_ms_ema_    = mtp_n_ > 0.0 ? (1.0 - a) * mtp_ms_ema_ + a * total : total;
    mtp_n_ += w;

    if (mtp_locked_) {
        const double plain_v = 1.0 / row_ms(1);
        if (mtp_tps() >= plain_v * kPolMtpLockRatio) {
            mtp_locked_      = false;
            mtp_lock_streak_ = 0;
            mtp_probe_left_  = 0;
        }
        return;
    }

    if (mtp_n_ >= kPolMtpLockMinN && (repeatable_ || dstep_n_ >= 3.0) && !unsure(1) && !unsure(2)) {
        const double plain_v    = 1.0 / row_ms(1);
        const bool   cold_stale = (mtp_ms_ema_ > 0.0 && mtp_ms_ema_ > row_ms(1) * 3.0 && !unsure(1));
        if (!cold_stale && mtp_tps() < plain_v * kPolMtpLockRatio) {
            mtp_locked_     = true;
            mtp_probe_left_ = 0;
            mtp_lock_until_ = rounds_ + kPolMtpCooldownBase * (double) (1 << mtp_lock_streak_);
        }
    }
}

void draft_policy::observe_lookup(int offered, int accepted, int match, double verify_ms) {
    observe_verify(offered + 1, verify_ms);
    const int b = bucket(match);
    lk_ok_[b]   = kPolLkDecay * lk_ok_[b] + (double) accepted;
    lk_bad_[b]  = kPolLkDecay * lk_bad_[b] + (accepted < offered ? 1.0 : 0.0);
    lk_win_[b]  = kPolLkDecay * lk_win_[b] + 1.0;
}

std::string draft_policy::summary() const {
    if (repeatable_) {
        return strf("dstep=%.2fms (repeatable)", draft_step_ms());
    }
    std::string s = strf("dstep=%.2fms", draft_step_ms());
    for (int t = 1; t <= 8 && t <= kMaxT; ++t) {
        if (cost_n_[band_][t] > 0.0) {
            s += strf(" v%d=%.1f(%.0f)", t, cost_[band_][t], cost_n_[band_][t]);
        }
    }
    return s;
}

// --- the figures -------------------------------------------------------------------------------------------------------

uint64_t draft_stats::kept_all() const {
    uint64_t n = 0;
    for (uint64_t x : kept) {
        n += x;
    }
    return n;
}

uint64_t draft_stats::offered_all() const {
    uint64_t n = 0;
    for (uint64_t x : offered) {
        n += x;
    }
    return n;
}

uint64_t draft_stats::rounds_all() const {
    uint64_t n = 0;
    for (uint64_t x : rounds) {
        n += x;
    }
    return n;
}

std::string draft_stats::dp_line(const std::string & tag) const {
    const int m = (int) draft_source::mtp, l = (int) draft_source::lookup, t = (int) draft_source::trained;
    std::string s = strf("DP %skept=%llu offered=%llu ds_kept=%llu ds_offered=%llu lk_kept=%llu lk_offered=%llu "
                         "rounds=%llu", tag.c_str(), (unsigned long long) kept_all(),
                         (unsigned long long) offered_all(), (unsigned long long) (kept[m] + kept[t]),
                         (unsigned long long) (offered[m] + offered[t]), (unsigned long long) kept[l],
                         (unsigned long long) offered[l], (unsigned long long) rounds[l]);
    bool first = true;
    for (int i = 0; i < SPEC_MAX; ++i) {
        if (pos_offered[i] == 0) {
            continue;
        }
        s += strf("%s%d:%llu/%llu", first ? " pos=" : ",", i + 1, (unsigned long long) pos_kept[i],
                  (unsigned long long) pos_offered[i]);
        first = false;
    }
    return s;
}

void draft_stats::add(const draft_stats & o) {
    for (int i = 0; i < DRAFT_SOURCES; ++i) {
        kept[i] += o.kept[i];
        offered[i] += o.offered[i];
        rounds[i] += o.rounds[i];
    }
    for (int i = 0; i < SPEC_MAX; ++i) {
        pos_kept[i] += o.pos_kept[i];
        pos_offered[i] += o.pos_offered[i];
    }
    appends += o.appends;
    rollbacks += o.rollbacks;
    replayed += o.replayed;
    draft_ms += o.draft_ms;
    verify_ms += o.verify_ms;
}

// --- the decode loop ---------------------------------------------------------------------------------------------------

spec_decoder::spec_decoder(const decode_setup & s) : s_(s), dp_(s.draft) {
    if (s_.be == nullptr || s_.live == nullptr || s_.smp == nullptr || s_.end_mask == nullptr) {
        throw error("decode: the backend, the sequence's inputs, the sampler and the end set are needed");
    }
    n_vocab_ = s_.be->info().n_vocab;
    if (!s_.be->info().mtp) {
        dp_.mtp = false;
    }
    dp_.window = std::max<int32_t>(1, std::min<int32_t>(SPEC_MAX, dp_.window));
    dp_.n_min  = std::max<int32_t>(0, std::min<int32_t>(SPEC_MAX - 1, dp_.n_min));
    if (dp_.window <= 1 || (!dp_.mtp && !dp_.lookup && s_.more.empty())) {
        dp_.window = 1;  // no source, or spec=1: the plain loop
        dp_.mtp = dp_.lookup = false;
    }
    pol_        = s_.policy != nullptr ? s_.policy : &local_pol_;
    adaptive_   = dp_.on() && dp_.adaptive;
    eff_window_ = dp_.window;
    if (adaptive_ && !dp_.window_explicit && s_.be->info().verify_window > eff_window_) {
        eff_window_ = std::min<int32_t>(SPEC_MAX, s_.be->info().verify_window);
    }
    n_cur_        = std::min<int32_t>(2, eff_window_ - 1);
    think_open_   = s_.think_end >= 0 && s_.think_open < 0;
    think_closed_ = false;
    think_n_      = 0;
    rp_.id        = -1;
    live0_      = s_.live->size();
    if (eff_window_ > 1) {
        hist_.assign(s_.prompt, s_.prompt + s_.n_prompt);
        // A sampled request that the MTP head drafts for verifies with rejection sampling: the draft's distribution
        // q is the request's own sampler on the head's row. So a copy of the sampler (its settings and the history
        // the prompt left) turns those rows into q, and a stream of its own draws the drafts, the acceptance tests
        // and the residuals (the request's seed picks it, so a seed repeats its answer).
        if (dp_.mtp && !s_.smp->greedy()) {
            q_smp_.reset(new sampler(*s_.smp));
            d_rng_.seed(mix64(s_.smp->seed() ^ 0x51ed270bf7d1a1e5ull));
        }
        if (dp_.lookup) {
            lookup_.reset(new lookup_drafter(dp_.lookup_min));
            lookup_->begin(s_.prompt, s_.n_prompt);
            if (s_.vocab != nullptr && s_.vocab->args_id >= 0) {
                json_.reset(new json_lookup(s_.vocab, &hist_));
                json_->begin();
            }
        }
        for (drafter * d : s_.more) {
            d->begin(s_.prompt, s_.n_prompt);
        }
    }
}

spec_decoder::~spec_decoder() {
    abandon();
}

void spec_decoder::rp_drop() {
    if (rp_.id >= 0) {
        const int32_t id = rp_.id;
        rp_.id           = -1;
        s_.be->rp_free(id);
    }
}

void spec_decoder::abandon() noexcept {
    try {
        rp_drop();
    } catch (...) {
        rp_.id = -1;
    }
}

double spec_decoder::rate(draft_source s) const {
    const int i = (int) s;
    return ((double) st_.kept[i] + 1.0) / ((double) st_.offered[i] + 2.0);
}

void spec_decoder::cut(draft_proposal & p, bool trusted) const {
    if (trusted || dp_.cum <= 0.0f) {
        return;
    }
    for (size_t i = (size_t) dp_.n_min; i < p.tokens.size() && i < p.cum.size(); ++i) {
        if (p.cum[i] < dp_.cum) {
            p.resize_to(i, n_vocab_);
            return;
        }
    }
}

void spec_decoder::record_round(size_t k, size_t kept) {
    if (json_round_ && k > 0 && src_ == draft_source::lookup) {
        ++json_rounds_;
        json_offered_ += k;
        json_kept_ += kept;
    }
    if (adaptive_ && pol_ != nullptr && base_ == 0) {
        pol_->set_context((int64_t) s_.live->size());
        const double v_ms = (s_.be != nullptr && s_.be->last_step_warmup()) ? 0.0 : last_verify_ms_;
        if (k == 0) {
            if (last_draft_steps_ > 0) {
                pol_->observe_mtp(nullptr, 0, 0, last_draft_steps_, last_asked_k_, last_draft_ms_, v_ms);
            } else {
                pol_->observe_verify(1, v_ms);
            }
        } else if (src_ == draft_source::mtp) {
            pol_->observe_mtp(prop_.step_p.empty() ? nullptr : prop_.step_p.data(), (int) k, (int) kept,
                              last_draft_steps_, last_asked_k_, last_draft_ms_, v_ms);
        } else if (src_ == draft_source::lookup) {
            pol_->observe_lookup((int) k, (int) kept, last_match_, v_ms);
        } else {
            pol_->observe_verify((int) k + 1, v_ms);
        }
    }
    if (k > 0) {
        if (adaptive_) {
            n_cur_ = kept == k ? std::min<int32_t>(SPEC_MAX - 1, std::max<int32_t>(2, (int32_t) k + 2))
                               : std::max<int32_t>(1, (int32_t) kept + 1);
        } else {
            n_cur_ = kept == k ? std::min<int32_t>(SPEC_MAX - 1, n_cur_ * 2)
                               : std::max<int32_t>(1, (int32_t) kept + 1);
        }
    } else if (adaptive_ && last_draft_steps_ > 0) {
        n_cur_ = 1;  // MTP step 0 failed p_min: stay tight on the next round
    }
}

// One decode step on one row: the token (forced or sampled), its lines, and whether the request goes on. `at` is
// the number of inputs the row follows (for the message of a row that is not finite).
bool spec_decoder::consume(const float * row, int64_t at) {
    check_row(row, n_vocab_, at);
    if (forced_now()) {
        // the budget is spent, or WRAP: close the reasoning now (PROTOCOL.md 6.2)
        if (s_.want_lp) {
            s_.smp->logprobs(row, s_.think_end, lp_);
        }
        return write_token(row, at, s_.think_end, /*lp_done=*/true);
    }
    const float * r   = s_.shape ? s_.shape(row) : row;
    const int32_t tok = s_.smp->sample(r, s_.want_lp ? &lp_ : nullptr);
    if (tok < 0) {
        throw error("every token is banned (logit_bias): nothing can be written");
    }
    return write_token(row, at, tok, /*lp_done=*/s_.want_lp);
}

bool spec_decoder::consume_argmax(int32_t tok, int64_t at) {
    if (tok < 0 || (uint32_t) tok >= n_vocab_) {
        throw error(strf("non-finite logits (NaN or infinity) after input %lld", (long long) at));
    }
    if (forced_now()) {
        return write_token(nullptr, at, s_.think_end, /*lp_done=*/true);
    }
    return write_token(nullptr, at, tok, /*lp_done=*/true);
}

bool spec_decoder::consume_top(const top_logit * t, int64_t at) {
    if (forced_now()) {
        return write_token(nullptr, at, s_.think_end, /*lp_done=*/true);
    }
    const int32_t tok = s_.smp->sample_top(t, (size_t) s_.smp->top_need());
    if (tok < 0) {
        throw error(strf("the backend gave an empty top list after input %lld", (long long) at));
    }
    return write_token(nullptr, at, tok, /*lp_done=*/true);
}

bool spec_decoder::forced_now() const {
    return think_open_ && ((s_.think_budget >= 0 && think_n_ >= s_.think_budget) || (s_.wrap && s_.wrap()));
}

// The rest of a step whose token is known: sampled, forced, a draft kept by the verify step, or a residual's draw.
bool spec_decoder::write_token(const float * row, int64_t at, int32_t tok, bool lp_done) {
    (void) at;
    if (s_.want_lp && !lp_done) {
        s_.smp->logprobs(row, tok, lp_);  // a token that was not drawn from the row (a draft, a forced close)
    }
    s_.smp->accept(tok);
    if (q_smp_) {
        q_smp_->accept(tok);  // the draft's sampler follows the same history (its settings are the request's)
    }
    ++n_gen_;
    last_tok_ = tok;
    if (!think_open_) {
        if (!think_closed_ && s_.think_end >= 0 && s_.think_open >= 0 && tok == s_.think_open) {
            think_open_ = true;
            think_n_    = 0;
        }
    } else if (tok == s_.think_end || (s_.think_also >= 0 && tok == s_.think_also)) {
        think_open_   = false;  // (think_end_also ends the reasoning, and its budget, too)
        think_closed_ = true;
    } else {
        ++think_n_;
    }
    if (s_.wrote) {
        s_.wrote(tok);
    }
    if (eff_window_ > 1) {
        hist_.push_back(tok);
        if (lookup_) {
            lookup_->wrote(tok);
        }
        if (json_) {
            json_->wrote();
        }
        for (drafter * d : s_.more) {
            d->wrote(tok);
        }
    }

    buf_.clear();
    buf_ += strf("T %s%d\n", s_.tag.c_str(), tok);
    if (s_.want_lp) {
        buf_ += strf("LP %s%d %s", s_.tag.c_str(), tok,
                     std::isfinite(lp_.logprob) ? num(lp_.logprob, 6).c_str() : "-9999");
        for (const auto & a : lp_.top) {
            buf_ += strf(" %d:%s", a.first, std::isfinite(a.second) ? num(a.second, 6).c_str() : "-9999");
        }
        buf_ += '\n';
    }
    if (s_.stat_every > 0 && n_gen_ % s_.stat_every == 0) {
        const double ms = ms_since(t0_);
        buf_ += strf("STAT tok_s=%s ms_tok=%s", num(ms > 0.0 ? (double) n_gen_ * 1000.0 / ms : 0.0, 2).c_str(),
                     num(ms / (double) n_gen_, 3).c_str());
        if (eff_window_ > 1) {  // the drafting of the interval since the last STAT
            const uint64_t r = st_.rounds_all();
            buf_ += strf(" draft_acc=%llu draft_off=%llu", (unsigned long long) stat_kept_,
                         (unsigned long long) stat_offered_);
            buf_ += strf(" draft_rounds=%llu draft_ms=%s verify_ms=%s", (unsigned long long) (r - stat_rounds0_),
                         num(st_.draft_ms - stat_draft0_, 3).c_str(), num(st_.verify_ms - stat_verify0_, 3).c_str());
            stat_rounds0_ = r;
            stat_draft0_  = st_.draft_ms;
            stat_verify0_ = st_.verify_ms;
        }
        if (s_.stat_extra) {
            buf_ += s_.stat_extra();
        }
        buf_ += '\n';
    }
    s_.emit(buf_);

    if (s_.end_mask[(size_t) tok]) {
        finish_ = "stop";
        done_   = true;
        return false;
    }
    if (n_gen_ >= s_.max_new) {
        finish_ = "length";
        done_   = true;
        return false;
    }
    const int h = s_.halted ? s_.halted() : 0;
    if (h != 0) {
        halt_ = h;
        done_ = true;
        return false;
    }
    pending_ = tok;
    return true;
}

void spec_decoder::begin(const float * row) {
    t0_ = clk::now();
    consume(row, (int64_t) s_.live->size());
}

// The first append's positions, when the prompt ended at a picture: its tokens go where the plan puts the text after
// the picture (mtmd's p0 + max(nx, ny)), not one past the last row's t. After it the sequence's own last position is
// the answer's, so every later append passes nullptr again - also the carry a rollback gives back (it is replayed at
// the positions it was written at).
const int32_t * spec_decoder::first_positions(size_t n) {
    if (placed_ || s_.first_pos < 0) {
        return nullptr;
    }
    placed_ = true;
    first_pos_buf_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        first_pos_buf_[i] = s_.first_pos + (int32_t) i;
    }
    return first_pos_buf_.data();
}

void spec_decoder::flush_carry() {
    if (carry_.empty()) {
        return;
    }
    seq_input in;
    in.n      = (int64_t) carry_.size();
    in.tokens = carry_.data();
    append_options ao;
    ao.logits = logits_mode::none;
    ao.cvec   = s_.cvec;
    ao.ablate = s_.ablate;
    in.pos    = first_positions((size_t) in.n);
    const clk::time_point t = clk::now();
    s_.be->append(s_.seq, in, ao);
    last_verify_ms_ = ms_since(t);
    st_.verify_ms += last_verify_ms_;
    ++st_.appends;
    st_.replayed += carry_.size();
    s_.live->insert(s_.live->end(), carry_.begin(), carry_.end());
    carry_.clear();
    rp_drop();  // (it is below the sequence's length now)
    if (s_.held) {
        s_.held(*s_.live);
    }
}

// prepare() in three pieces, so that the head's drafts may come from a batched draft of several conversations
// (prepare_split / prepare_join): prepare_ask() is the round up to the head's proposal and says whether the head is
// to be asked (pq_.qm), prepare_head() takes its proposal (prop_, last_draft_ms_), prepare_plan() is the rest.
const spec_decoder::plan & spec_decoder::prepare() {
    if (prepare_ask()) {
        const clk::time_point tm = clk::now();
        mtp_.propose(pq_.qm, prop_);
        last_draft_ms_ = ms_since(tm);
        prepare_head();
    }
    return prepare_plan();
}

bool spec_decoder::prepare_split(draft_chain & ask) {
    if (!prepare_ask()) {
        prepare_plan();
        return false;
    }
    mtp_.batch_begin(pq_.qm, ask, prop_);
    pq_.held_ms = ms_since(pq_.t);
    return true;
}

const spec_decoder::plan & spec_decoder::prepare_join(draft_chain & ask, double draft_ms) {
    const clk::time_point tm = clk::now();
    mtp_.batch_end(pq_.qm, ask, prop_);
    last_draft_ms_ = draft_ms + ms_since(tm);
    // (the round's draft time: its own two halves and its share of the batched draft, not the wait between them)
    pq_.t = clk::now() - std::chrono::duration_cast<clk::duration>(
                             std::chrono::duration<double, std::milli>(pq_.held_ms + last_draft_ms_));
    prepare_head();
    return prepare_plan();
}

void spec_decoder::trim_plan(size_t k) {
    if (k >= prop_.tokens.size()) {
        return;
    }
    prop_.resize_to(k, n_vocab_);
    plan_.input.resize(base_ + 1 + k);
    if (k == 0) {  // a round without drafts, as prepare() leaves one (finish() frees a restore point taken for them)
        plan_.logits        = logits_mode::last;
        plan_.verify_window = false;
        src_                = draft_source::none;
    }
}

void spec_decoder::plan_keep_p(std::vector<float> & out) const {
    out.clear();
    const size_t k = prop_.tokens.size();
    // the lookup's drafts: how its drafts fared in this request so far, when that says more than the proposal
    const double r = src_ == draft_source::lookup ? rate(draft_source::lookup) : 0.0;
    double       rp = 1.0;
    float        lo = 1.0f;
    for (size_t i = 0; i < k; ++i) {
        rp *= r;
        float c = i < prop_.cum.size() ? prop_.cum[i] : 0.0f;
        c       = std::max(c, (float) rp);
        lo      = std::min(lo, std::min(1.0f, std::max(0.0f, c)));
        out.push_back(lo);
    }
}

bool spec_decoder::prepare_ask() {
    // STAT can fire mid-verification, before the current token is counted. Report completed rounds only.
    if (s_.stat_every > 0 && eff_window_ > 1) {
        stat_kept_    = st_.kept_all();
        stat_offered_ = st_.offered_all();
    }
    plan_.input.clear();
    prop_.clear();
    src_              = draft_source::none;
    json_round_       = false;
    last_match_       = 0;
    last_asked_k_     = 0;
    last_draft_steps_ = 0;
    last_draft_ms_    = 0.0;
    last_verify_ms_   = 0.0;
    if (done_) {
        throw error("decode: the request has ended");
    }
    const int64_t room = s_.max_new - n_gen_ - 1;  // tokens the drafts' rows could still write
    int32_t       hard_max = eff_window_ > 1 ? (int32_t) std::min<int64_t>(eff_window_ - 1, room) : 0;
    if (round_cap_ >= 0 && !dp_.window_explicit) {
        hard_max = std::min<int32_t>(hard_max, round_cap_);
    }
    if (hard_max > 0 && s_.sync_every > 0) {  // the round may hold up to the next multiple, not past it
        const int64_t held = (int64_t) (s_.live->size() - live0_);
        const int64_t next = (held / s_.sync_every + 1) * s_.sync_every;
        const int64_t cap  = next - held - (int64_t) carry_.size() - 1;
        hard_max           = (int32_t) std::max<int64_t>(0, std::min<int64_t>(hard_max, cap));
    }
    if (row_cap_ > 0) {  // batched drafting: this round's share of the batched step's rows
        hard_max = std::max<int32_t>(0, std::min<int32_t>(hard_max, row_cap_ - 1));
    }
    // Legacy mode (and sampled MTP with q, which must stay seed-deterministic independent of wall-clock jitter)
    // caps drafts at n_cur_; greedy adaptive policy opens up to hard_max and sizes each round from measured
    // draft_ms / verify_ms and acceptance rates.
    const bool    use_pol = adaptive_ && pol_ != nullptr && !q_smp_;
    const int32_t n       = use_pol
                                ? hard_max
                                : std::min<int32_t>(hard_max, std::max(n_cur_, dp_.n_min));
    pq_          = prep();
    pq_.hard_max = hard_max;
    pq_.n        = n;
    pq_.use_pol  = use_pol;
    pq_.drafting = n >= 1 && !no_draft_;
    if (pq_.drafting) {
        if (adaptive_ && pol_ != nullptr) {
            pol_->set_context((int64_t) s_.live->size());
        }
        pq_.t = clk::now();
        draft_query q;
        q.be     = s_.be;
        q.seq    = s_.seq;
        q.n_max  = n;
        q.n_free = std::min(dp_.n_min, n);
        q.p_min  = dp_.min_p;
        q.q_smp  = q_smp_.get();
        q.rng    = q_smp_ ? &d_rng_ : nullptr;
        for (drafter * d : s_.more) {
            if (d->reads_sequence()) {
                flush_carry();
            }
            q.hist   = hist_.data();
            q.n_hist = hist_.size();
            d->propose(q, prop_);
            cut(prop_, false);
            if (!prop_.tokens.empty()) {
                src_ = d->source();
                break;
            }
        }
        if (src_ == draft_source::none) {
            q.hist       = hist_.data();
            q.n_hist     = hist_.size();
            bool & have_lk = pq_.have_lk;
            int &  lk_take = pq_.lk_take;
            if (lookup_) {
                draft_query ql = q;
                if (adaptive_ || dp_.lookup_trust) {
                    ql.n_max  = hard_max;
                    ql.n_free = hard_max;
                    ql.p_min  = 0.0f;
                }
                lookup_->propose(ql, lk_);
                cut(lk_, adaptive_ || dp_.lookup_trust);
                have_lk     = !lk_.tokens.empty();
                last_match_ = lookup_->last_match();
                if (json_ && json_->in_string()) {
                    // a string of a tool call's arguments: the source's own continuation, escaped, when the
                    // string has been following one (MAYA_NC_LOOKUP_JSON)
                    int32_t jm = 0;
                    if (json_->propose(lookup_->last_pos(), last_match_, ql.n_max, json_toks_, jm)) {
                        lk_.clear();
                        lk_.tokens = json_toks_;
                        lk_.step_p.assign(json_toks_.size(), 1.0f);
                        lk_.cum.assign(json_toks_.size(), 1.0f);
                        have_lk     = true;
                        last_match_ = jm;
                        json_round_ = true;
                    }
                }
                if (have_lk && use_pol) {
                    lk_take = pol_->choose_lookup(n, (int) lk_.tokens.size(), last_match_, dp_.mtp, dp_.lookup_trust);
                } else if (have_lk && adaptive_ && q_smp_) {
                    // Seed-deterministic lookup gate for sampled MTP: take strong matches (>= 4 tokens; >= 6 uses full
                    // hard_max window) without depending on wall-clock timing.
                    if (dp_.lookup_trust || !dp_.mtp || last_match_ >= 6) {
                        lk_take = std::min<int>(hard_max, (int) lk_.tokens.size());
                    } else if (last_match_ >= 4) {
                        lk_take = std::min<int>(std::min<int>(hard_max, 4), (int) lk_.tokens.size());
                    }
                }
            }
            const bool lk_first =
                adaptive_
                    ? (have_lk && lk_take > 0)
                    : (have_lk &&
                       (dp_.lookup_trust || !dp_.mtp || rate(draft_source::lookup) >= rate(draft_source::mtp)));
            if (!lk_first && dp_.mtp) {
                draft_query qm = q;
                const bool is_repeatable = (pol_ != nullptr && pol_->repeatable());
                qm.progressive_conf = dp_.progressive_conf && !dp_.min_p_explicit && !is_repeatable;
                if (use_pol) {
                    const int k_cap = pol_->plan_mtp_ask(n, dp_.n_min);
                    // Combine platform ceiling k_cap with local burst momentum n_cur_ so hard tokens stay at 1-2
                    // drafts (low draft_ms) while predictable bursts ramp up to k_cap (up to verify_window - 1).
                    qm.n_max  = k_cap > 0 ? std::min<int32_t>(k_cap, std::max(n_cur_, dp_.n_min)) : 0;
                    qm.n_free = std::min(dp_.n_min, qm.n_max);
                    if (!dp_.min_p_explicit && dp_.min_p == 0.5f) {
                        qm.p_min = pol_->plan_mtp_min_p(dp_.min_p);
                    }
                }
                if (mtp_ask_cap_ > 0 && qm.n_max > mtp_ask_cap_) {  // batched drafting: the chains' depth
                    qm.n_max  = mtp_ask_cap_;
                    qm.n_free = std::min(qm.n_free, qm.n_max);
                }
                last_asked_k_ = qm.n_max;
                if (qm.n_max > 0) {
                    flush_carry();  // the head reads the sequence's last hidden state
                    pq_.qm  = qm;
                    pq_.ask = true;
                }
            }
        }
    }
    return pq_.ask;
}

// the head's proposal (prop_, made by prepare() or prepare_join()): cut, trimmed by the policy, a lookup tail added
void spec_decoder::prepare_head() {
    const int32_t hard_max = pq_.hard_max;
    const bool    use_pol  = pq_.use_pol;
    last_draft_steps_ = prop_.steps_run;
    cut(prop_, false);
    if (use_pol && !prop_.tokens.empty()) {
        const int keep_k = pol_->trim_mtp(prop_.step_p.data(), (int) prop_.tokens.size(),
                                          std::min(dp_.n_min, (int) prop_.tokens.size()));
        prop_.resize_to((size_t) std::max(0, keep_k), n_vocab_);
    }
    if (!prop_.tokens.empty()) {
        const bool can_chain_sparse = (q_smp_ != nullptr) && (prop_.q_sparse.size() == prop_.tokens.size());
        if (lookup_ && (!q_smp_ || can_chain_sparse) && (int32_t) prop_.tokens.size() < hard_max) {
            const int32_t rem = hard_max - (int32_t) prop_.tokens.size();
            std::vector<int32_t> tail_ext;
            int32_t tail_m = 0;
            lookup_->propose_after(prop_.tokens.data(), prop_.tokens.size(), rem, tail_ext, tail_m);
            int take_ext = 0;
            if (tail_m >= 4 && !tail_ext.empty()) {
                take_ext = use_pol
                    ? pol_->choose_lookup(rem, (int) tail_ext.size(), tail_m, /*mtp_on=*/false, dp_.lookup_trust)
                    : std::min<int>(rem, tail_m >= 6 ? (int) tail_ext.size() : std::min<int>(4, (int) tail_ext.size()));
            }
            if (take_ext > 0) {
                float c = prop_.cum.empty() ? 1.0f : prop_.cum.back();
                for (int i = 0; i < take_ext && i < (int) tail_ext.size(); ++i) {
                    const int32_t te = tail_ext[(size_t) i];
                    prop_.tokens.push_back(te);
                    prop_.step_p.push_back(1.0f);
                    prop_.cum.push_back(c);
                    if (can_chain_sparse) {
                        prop_.q_sparse.push_back({{te, 1.0}});
                    }
                }
                cut(prop_, true);
            }
        }
        src_ = draft_source::mtp;
    }
}

const spec_decoder::plan & spec_decoder::prepare_plan() {
    const int32_t n       = pq_.n;
    const bool    use_pol = pq_.use_pol;
    const bool    have_lk = pq_.have_lk;
    const int     lk_take = pq_.lk_take;
    if (pq_.drafting) {
        if (src_ == draft_source::none && have_lk) {
            if (adaptive_ && lk_take > 0 && (size_t) lk_take < lk_.tokens.size()) {
                lk_.resize_to((size_t) lk_take, n_vocab_);
            }
            if (!adaptive_ || lk_take > 0 || !dp_.mtp || last_match_ >= dp_.lookup_min) {
                int use_lk = lk_take;
                if (use_pol && use_lk == 0) {
                    use_lk = pol_->choose_lookup(n, (int) lk_.tokens.size(), last_match_, /*mtp_on=*/false,
                                                 dp_.lookup_trust);
                } else if (adaptive_ && !use_pol && use_lk == 0 && (dp_.lookup_trust || last_match_ >= 4)) {
                    use_lk = std::min<int>(n, (int) lk_.tokens.size());
                }
                if (!adaptive_ || use_lk > 0) {
                    if (adaptive_ && (size_t) use_lk < lk_.tokens.size()) {
                        lk_.resize_to((size_t) use_lk, n_vocab_);
                    }
                    std::swap(prop_, lk_);
                    src_ = draft_source::lookup;
                }
            }
        }
        if (prop_.tokens.size() > (size_t) n) {
            prop_.resize_to((size_t) n, n_vocab_);
        }
        st_.draft_ms += ms_since(pq_.t);
    }
    if (!carry_.empty() && carry_.size() + 1 + prop_.tokens.size() > (size_t) SPEC_MAX) {
        flush_carry();  // too many to ride along with this round
    }
    base_ = carry_.size();
    plan_.input = carry_;
    plan_.input.push_back(pending_);
    plan_.input.insert(plan_.input.end(), prop_.tokens.begin(), prop_.tokens.end());
    if (prop_.tokens.empty()) {
        plan_.logits        = logits_mode::last;
        plan_.verify_window = false;
    } else {
        plan_.logits = logits_mode::all;
        const int32_t vw    = s_.be->info().verify_window;
        plan_.verify_window = vw >= 2 && plan_.input.size() >= 2 && plan_.input.size() <= (size_t) vw;
        if (plan_.verify_window) {
            rp_drop();
        } else if (rp_.id < 0 || rp_.pos != (int64_t) s_.live->size()) {
            rp_drop();
            rp_ = s_.be->rp_take(s_.seq);
        }
    }
    return plan_;
}

void spec_decoder::finish(const std::vector<float> & rows) {
    const size_t k    = prop_.tokens.size();
    const size_t n_in = plan_.input.size();
    const size_t want = (k > 0 ? n_in : 1) * (size_t) n_vocab_;
    if (rows.size() != want) {
        throw error(strf("the backend gave %zu logits for %zu rows of a vocabulary of %u", rows.size(),
                         want / n_vocab_, n_vocab_));
    }
    const int64_t len0 = (int64_t) s_.live->size();
    s_.live->insert(s_.live->end(), plan_.input.begin(), plan_.input.end());
    ++st_.appends;
    st_.replayed += base_;
    if (k == 0) {
        carry_.clear();
        rp_drop();
        if (s_.held) {
            s_.held(*s_.live);
        }
        consume(rows.data(), len0 + (int64_t) n_in);
        record_round(0, 0);
        return;
    }
    const int si = (int) src_;
    st_.offered[si] += k;
    ++st_.rounds[si];
    for (size_t i = 0; i < k && i < (size_t) SPEC_MAX; ++i) {
        ++st_.pos_offered[i];
    }
    // row base_ + j follows the pending token and j drafts
    // The verify step. Greedy, and a request whose drafts are point masses, write the plain draw of each row and
    // keep a draft that is that draw (the residual is p without d: the same law, and the same tokens for a seed).
    // A request with a sample and drafts that carry their distributions q is rejection sampling: d stands with
    // probability min(1, p(d)/q(d)) and a reject writes a draw from the normalised max(0, p - q), so the written
    // tokens have the plain draw's distribution whatever the drafts were.
    const bool            has_q_sparse = !s_.smp->greedy() && prop_.q_sparse.size() >= k;
    const bool            reject = !s_.smp->greedy() && (has_q_sparse || prop_.q.size() >= k * (size_t) n_vocab_);
    const size_t          V      = (size_t) n_vocab_;
    size_t                j = 0, kept = 0;
    for (;;) {
        const float * row = rows.data() + (base_ + j) * V;
        const int64_t at  = len0 + (int64_t) (base_ + 1 + j);
        bool          go = false, hit = false;
        if (!reject || j >= k || forced_now()) {
            go  = consume(row, at);  // (a forced close ends the round before any draft is considered)
            hit = j < k && last_tok_ == prop_.tokens[j];
        } else {
            check_row(row, n_vocab_, at);
            const int32_t d = prop_.tokens[j];
            // the row the plain path samples from (a start mask leaves this engine's own buffer): p is built from it,
            // so the LP line of the accepted draft and of the residual's token comes from it too
            const float * sr = s_.shape ? s_.shape(row) : row;
            s_.smp->distribution(sr, pdist_);
            const double pd = sparse_prob(pdist_, d);
            const double qd = has_q_sparse ? sparse_prob(prop_.q_sparse[j], d)
                                           : (double) prop_.q[j * V + (size_t) d];
            if (spec_accept(pd, qd, d_rng_.uniform())) {
                go  = write_token(sr, at, d, /*lp_done=*/false);
                hit = true;
            } else {
                const int32_t t = has_q_sparse ? spec_residual_sparse(pdist_, prop_.q_sparse[j], d_rng_.uniform())
                                               : spec_residual(pdist_, prop_.q.data() + j * V, d_rng_.uniform());
                if (t < 0) {
                    throw error("decode: the residual of the target's and the draft's distributions is empty");
                }
                go = write_token(sr, at, t, /*lp_done=*/false);
            }
        }
        if (hit) {
            ++kept;
            ++st_.kept[si];
            if (j < (size_t) SPEC_MAX) {
                ++st_.pos_kept[j];
            }
        }
        if (!go || !hit) {
            break;
        }
        ++j;
    }
    // the sequence keeps the inputs before the last written token: the carry, the pending token and j drafts
    const size_t keep = base_ + 1 + j;
    if (plan_.verify_window) {
        s_.be->window_keep(s_.seq, len0 + (int64_t) keep);
        s_.live->resize((size_t) (len0 + (int64_t) keep));
        carry_.clear();
        if (keep < n_in) {
            ++st_.rollbacks;
        }
    } else if (keep < n_in) {
        s_.be->seq_restore(s_.seq, rp_.id);
        s_.live->resize((size_t) rp_.pos);
        carry_.assign(plan_.input.begin(), plan_.input.begin() + (ptrdiff_t) keep);
        ++st_.rollbacks;
    } else {
        carry_.clear();
    }
    if (s_.held) {
        s_.held(*s_.live);
    }
    record_round(k, kept);
}

template <class F>
void spec_decoder::finish_known(size_t got, const char * what, F && step) {
    const size_t k    = prop_.tokens.size();
    const size_t n_in = plan_.input.size();
    const size_t want = k > 0 ? n_in : 1;
    if (got != want) {
        throw error(strf("the backend gave %zu %s for %zu rows", got, what, want));
    }
    const int64_t len0 = (int64_t) s_.live->size();
    s_.live->insert(s_.live->end(), plan_.input.begin(), plan_.input.end());
    ++st_.appends;
    st_.replayed += base_;
    if (k == 0) {
        carry_.clear();
        rp_drop();
        if (s_.held) {
            s_.held(*s_.live);
        }
        step((size_t) 0, len0 + (int64_t) n_in);
        record_round(0, 0);
        return;
    }
    const int si = (int) src_;
    st_.offered[si] += k;
    ++st_.rounds[si];
    for (size_t i = 0; i < k && i < (size_t) SPEC_MAX; ++i) {
        ++st_.pos_offered[i];
    }
    size_t j = 0, kept = 0;
    for (;;) {
        const int64_t at  = len0 + (int64_t) (base_ + 1 + j);
        const bool    go  = step(base_ + j, at);
        const bool    hit = j < k && last_tok_ == prop_.tokens[j];
        if (hit) {
            ++kept;
            ++st_.kept[si];
            if (j < (size_t) SPEC_MAX) {
                ++st_.pos_kept[j];
            }
        }
        if (!go || !hit) {
            break;
        }
        ++j;
    }
    const size_t keep = base_ + 1 + j;
    if (plan_.verify_window) {
        s_.be->window_keep(s_.seq, len0 + (int64_t) keep);
        s_.live->resize((size_t) (len0 + (int64_t) keep));
        carry_.clear();
        if (keep < n_in) {
            ++st_.rollbacks;
        }
    } else if (keep < n_in) {
        s_.be->seq_restore(s_.seq, rp_.id);
        s_.live->resize((size_t) rp_.pos);
        carry_.assign(plan_.input.begin(), plan_.input.begin() + (ptrdiff_t) keep);
        ++st_.rollbacks;
    } else {
        carry_.clear();
    }
    if (s_.held) {
        s_.held(*s_.live);
    }
    record_round(k, kept);
}

void spec_decoder::finish_argmax(const std::vector<int32_t> & ids) {
    finish_known(ids.size(), "argmax ids", [&](size_t r, int64_t at) { return consume_argmax(ids[r], at); });
}

void spec_decoder::finish_top(const std::vector<top_logit> & t) {
    const size_t K = (size_t) s_.smp->top_need();
    if (K == 0 || t.size() % K != 0) {
        throw error(strf("the backend gave %zu top-list entries for lists of %zu", t.size(), K));
    }
    finish_known(t.size() / K, "top lists", [&](size_t r, int64_t at) { return consume_top(t.data() + r * K, at); });
}

void spec_decoder::finish_nucleus(const std::vector<top_nucleus> & nucs) {
    const size_t k    = prop_.tokens.size();
    const size_t n_in = plan_.input.size();
    const size_t want = k > 0 ? n_in : 1;
    if (nucs.size() != want) {
        throw error(strf("the backend gave %zu nucleus summaries for %zu rows", nucs.size(), want));
    }
    const int64_t len0 = (int64_t) s_.live->size();
    s_.live->insert(s_.live->end(), plan_.input.begin(), plan_.input.end());
    ++st_.appends;
    st_.replayed += base_;
    auto draw_plain = [&](const top_nucleus & tn, int64_t at) -> bool {
        if (forced_now()) {
            return write_token(nullptr, at, s_.think_end, /*lp_done=*/true);
        }
        int32_t tok = -1;
        if (!s_.smp->sample_nucleus(tn, tok) || tok < 0) {
            throw error("decode: nucleus summary did not cover the target distribution");
        }
        return write_token(nullptr, at, tok, /*lp_done=*/true);
    };
    if (k == 0) {
        carry_.clear();
        rp_drop();
        if (s_.held) { s_.held(*s_.live); }
        draw_plain(nucs[0], len0 + (int64_t) n_in);
        record_round(0, 0);
        return;
    }
    const int si = (int) src_;
    st_.offered[si] += k;
    ++st_.rounds[si];
    for (size_t i = 0; i < k && i < (size_t) SPEC_MAX; ++i) {
        ++st_.pos_offered[i];
    }
    const bool has_q_sparse = !s_.smp->greedy() && prop_.q_sparse.size() >= k;
    const bool reject       = !s_.smp->greedy() && (has_q_sparse || prop_.q.size() >= k * (size_t) n_vocab_);
    const size_t V          = (size_t) n_vocab_;
    size_t j = 0, kept = 0;
    for (;;) {
        const top_nucleus & tn = nucs[base_ + j];
        const int64_t       at = len0 + (int64_t) (base_ + 1 + j);
        bool go = false, hit = false;
        if (!reject || j >= k || forced_now()) {
            go  = draw_plain(tn, at);
            hit = j < k && last_tok_ == prop_.tokens[j];
        } else {
            const int32_t d = prop_.tokens[j];
            if (!s_.smp->distribution_nucleus(tn, pdist_)) {
                throw error("decode: nucleus summary did not cover the target distribution");
            }
            const double pd = sparse_prob(pdist_, d);
            const double qd = has_q_sparse ? sparse_prob(prop_.q_sparse[j], d)
                                           : (double) prop_.q[j * V + (size_t) d];
            if (spec_accept(pd, qd, d_rng_.uniform())) {
                go  = write_token(nullptr, at, d, /*lp_done=*/true);
                hit = true;
            } else {
                const int32_t t = has_q_sparse ? spec_residual_sparse(pdist_, prop_.q_sparse[j], d_rng_.uniform())
                                               : spec_residual(pdist_, prop_.q.data() + j * V, d_rng_.uniform());
                if (t < 0) {
                    throw error("decode: the residual of the target's and the draft's distributions is empty");
                }
                go = write_token(nullptr, at, t, /*lp_done=*/true);
            }
        }
        if (hit) {
            ++kept;
            ++st_.kept[si];
            if (j < (size_t) SPEC_MAX) { ++st_.pos_kept[j]; }
        }
        if (!go || !hit) { break; }
        ++j;
    }
    const size_t keep = base_ + 1 + j;
    if (plan_.verify_window) {
        s_.be->window_keep(s_.seq, len0 + (int64_t) keep);
        s_.live->resize((size_t) (len0 + (int64_t) keep));
        carry_.clear();
        if (keep < n_in) { ++st_.rollbacks; }
    } else if (keep < n_in) {
        s_.be->seq_restore(s_.seq, rp_.id);
        s_.live->resize((size_t) rp_.pos);
        carry_.assign(plan_.input.begin(), plan_.input.begin() + (ptrdiff_t) keep);
        ++st_.rollbacks;
    } else {
        carry_.clear();
    }
    if (s_.held) { s_.held(*s_.live); }
    record_round(k, kept);
}

void spec_decoder::round() {
    prepare();
    run_planned();
}

void spec_decoder::run_planned() {
    const plan &   p = plan_;
    seq_input      in;
    in.n      = (int64_t) p.input.size();
    in.tokens = p.input.data();
    in.pos    = first_positions((size_t) in.n);
    append_options ao;
    ao.logits        = p.logits;
    ao.cvec          = s_.cvec;
    ao.ablate        = s_.ablate;
    ao.verify_window = p.verify_window;
    const bool use_argmax = s_.be->info().fast_greedy_argmax && s_.smp->plain_greedy() && !s_.want_lp && !s_.shape;
    if (use_argmax) {
        ao.logits_out = nullptr;
        ao.argmax_out = &argmax_rows_;
        argmax_rows_.clear();
        const clk::time_point t = clk::now();
        s_.be->append(s_.seq, in, ao);
        last_verify_ms_ = ms_since(t);
        st_.verify_ms += last_verify_ms_;
        finish_argmax(argmax_rows_);
        return;
    }
    // Compact GPU nucleus fast path (handles top_k <= 64, top_p, min_p, both plain and MTP sparse rejection sampling).
    const bool use_nucleus = !s_.want_lp && !s_.shape && s_.smp->nucleus_eligible();
    if (use_nucleus) {
        ao.want_nucleus  = true;
        ao.nucleus_top_k = s_.smp->params().top_k;
        ao.nucleus_top_p = s_.smp->params().top_p;
        ao.nucleus_min_p = s_.smp->params().min_p;
        ao.nucleus_out   = &nuclei_;
    }
    nuclei_.clear();
    // A plain draw that reads only the row's top_k best (sampler::top_need) may take each row's top list from the
    // backend instead of the row; the backend gives the rows when it has no lists or a row is not finite.
    const int32_t top_k = s_.smp->top_need();
    // (drafts that carry their distributions q take finish()'s rejection sampling, which reads the rows)
    const bool use_top = !use_nucleus && top_k > 0 && !s_.want_lp && !s_.shape &&
                         (prop_.tokens.empty() ||
                          (prop_.q.size() < prop_.tokens.size() * (size_t) n_vocab_ && prop_.q_sparse.empty()));
    if (use_top) {
        ao.top_k   = top_k;
        ao.top_out = &tops_;
    }
    tops_.clear();
    ao.logits_out = &rows_;
    rows_.clear();
    const clk::time_point t = clk::now();
    s_.be->append(s_.seq, in, ao);
    last_verify_ms_ = ms_since(t);
    st_.verify_ms += last_verify_ms_;
    if (use_nucleus && !nuclei_.empty()) {
        finish_nucleus(nuclei_);
        return;
    }
    if (use_top && !tops_.empty()) {
        finish_top(tops_);
        return;
    }
    finish(rows_);
}

// the same choice as run_planned() makes for its append (argmax first, then the nucleus summary)
bool spec_decoder::nucleus_request(int32_t & top_k, float & top_p, float & min_p) const {
    const bool use_argmax = s_.be->info().fast_greedy_argmax && s_.smp->plain_greedy() && !s_.want_lp && !s_.shape;
    if (use_argmax || s_.want_lp || s_.shape || !s_.smp->nucleus_eligible()) {
        return false;
    }
    top_k = s_.smp->params().top_k;
    top_p = s_.smp->params().top_p;
    min_p = s_.smp->params().min_p;
    return true;
}

void spec_decoder::finish_batched(const std::vector<float> & rows, const std::vector<top_nucleus> & nucs) {
    if (!nucs.empty()) {
        finish_nucleus(nucs);
        return;
    }
    finish(rows);
}

void spec_decoder::settle() {
    flush_carry();
    rp_drop();
}

// --- the sampler check -------------------------------------------------------------------------------------------------

namespace {

// logits of a made-up model: a few likely tokens and a long tail, from a state
void toy_row(uint64_t h, uint32_t n_vocab, float sharp, float * out) {
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const uint64_t r = mix64(h + 0x632be59bd9b4e019ull * (i + 1));
        const double   u = (double) (r >> 11) / (double) (1ull << 53);
        out[i]           = (float) (-sharp * std::log(1.0 - u * 0.999999));  // exponential: a peaked softmax
    }
}

// A backend whose model is a hash of a sequence's inputs: enough to run the real decode loop without a model file.
class toy_backend final : public backend {
  public:
    toy_backend(uint32_t n_vocab, float sharp, uint64_t salt, int wrong_every) :
        sharp_(sharp), salt_(salt), wrong_every_(wrong_every) {
        info_.name      = "toy";
        info_.n_vocab   = n_vocab;
        info_.n_embd    = 1;
        info_.n_ctx     = 1 << 20;
        info_.n_seq_max = 4;
        info_.mtp       = true;
    }
    const backend_info & info() const override { return info_; }
    backend_memory       memory() const override { return backend_memory(); }
    backend_counters     counters() const override { return backend_counters(); }
    int32_t              seq_new() override {
        seqs_.emplace_back();
        return (int32_t) seqs_.size() - 1;
    }
    void    seq_free(int32_t) override {}
    void    seq_clear(int32_t s) override { seqs_.at((size_t) s).clear(); }
    void    seq_copy(int32_t a, int32_t b) override { seqs_.at((size_t) b) = seqs_.at((size_t) a); }
    int64_t seq_len(int32_t s) const override { return (int64_t) seqs_.at((size_t) s).size(); }

    uint64_t state(const std::vector<int32_t> & t, size_t n) const {
        uint64_t h = salt_;
        for (size_t i = 0; i < n; ++i) {
            h = mix64(h ^ (0x2545f4914f6cdd1dull * (uint64_t) (uint32_t) (t[i] + 1)));
        }
        return h;
    }
    append_result append(int32_t s, const seq_input & in, const append_options & opt) override {
        std::vector<int32_t> & t = seqs_.at((size_t) s);
        std::vector<float>     rows;
        for (int64_t i = 0; i < in.n; ++i) {
            t.push_back(in.tokens[i]);
            if (opt.logits == logits_mode::all || (opt.logits == logits_mode::last && i == in.n - 1)) {
                const size_t at = rows.size();
                rows.resize(at + info_.n_vocab);
                toy_row(state(t, t.size()), info_.n_vocab, sharp_, rows.data() + at);
            }
        }
        if (opt.logits_out && opt.logits != logits_mode::none) {
            opt.logits_out->swap(rows);
        }
        append_result r;
        r.n_done = in.n;
        return r;
    }
    restore_point rp_take(int32_t s) override {
        rps_.push_back(seqs_.at((size_t) s).size());
        return restore_point{(int32_t) rps_.size() - 1, (int64_t) rps_.back(), 0};
    }
    void rp_free(int32_t) override {}
    void seq_restore(int32_t s, int32_t rp) override { seqs_.at((size_t) s).resize(rps_.at((size_t) rp)); }
    // the "head": the most likely token of each next row, a wrong one every wrong_every-th draft
    int32_t draft(int32_t s, int32_t last, int32_t n_max, float, std::vector<int32_t> & out) override {
        out.clear();
        std::vector<int32_t> t = seqs_.at((size_t) s);
        std::vector<float>   row(info_.n_vocab);
        t.push_back(last);
        for (int32_t i = 0; i < n_max; ++i) {
            toy_row(state(t, t.size()), info_.n_vocab, sharp_, row.data());
            int32_t best = (int32_t) (std::max_element(row.begin(), row.end()) - row.begin());
            if (wrong_every_ > 0 && ++drafts_ % (uint64_t) wrong_every_ == 0) {
                best = (best + 1) % (int32_t) info_.n_vocab;
            }
            out.push_back(best);
            t.push_back(best);
        }
        return (int32_t) out.size();
    }

    // the head's own row: the same made-up model on a salt of its own and flatter, so q is p's shape and not p
    bool draft_row(int32_t s, int32_t last, bool, std::vector<float> & out, float & p_top) override {
        std::vector<int32_t> t = seqs_.at((size_t) s);
        t.push_back(last);
        out.resize(info_.n_vocab);
        toy_row(state(t, t.size()) ^ 0x5bf03635ull, info_.n_vocab, sharp_ * 0.75f, out.data());
        float  mx  = out[0];
        double sum = 0.0;
        for (float v : out) {
            mx = std::max(mx, v);
        }
        for (float v : out) {
            sum += std::exp((double) (v - mx));
        }
        p_top = (float) (1.0 / sum);
        return true;
    }

  private:
    backend_info                      info_;
    float                             sharp_;
    uint64_t                          salt_;
    int                               wrong_every_;
    uint64_t                          drafts_ = 0;
    std::vector<std::vector<int32_t>> seqs_;
    std::vector<size_t>               rps_;
};

}  // namespace

// the upper tail of a chi-square statistic as a normal deviate (Wilson and Hilferty); the checks' arithmetic, shared
// with tests/qwen4moe/test_draft.cpp so that both read a statistic the same way
double chi2_z(double chi2, double df) {
    if (df <= 0.0) {
        return 0.0;
    }
    const double a = 2.0 / (9.0 * df);
    return (std::cbrt(chi2 / df) - (1.0 - a)) / std::sqrt(a);
}

// chi-square of two samples against "one distribution" (a 2 x K table), cells expecting under 5 draws pooled
double chi2_homogeneity(const std::map<int32_t, int> & a, const std::map<int32_t, int> & b, double & df) {
    std::set<int32_t> keys;
    for (const auto & x : a) {
        keys.insert(x.first);
    }
    for (const auto & x : b) {
        keys.insert(x.first);
    }
    double chi2 = 0.0, pe = 0.0;
    double pa = 0.0, pb = 0.0;
    df        = -1.0;
    for (int32_t k : keys) {
        const double ca = (double) (a.count(k) ? a.at(k) : 0);
        const double cb = (double) (b.count(k) ? b.at(k) : 0);
        const double e  = 0.5 * (ca + cb);
        if (e < 5.0) {
            pe += e;
            pa += ca;
            pb += cb;
            continue;
        }
        chi2 += (ca - e) * (ca - e) / e + (cb - e) * (cb - e) / e;
        df += 1.0;
    }
    if (pe >= 5.0) {
        chi2 += (pa - pe) * (pa - pe) / pe + (pb - pe) * (pb - pe) / pe;
        df += 1.0;
    }
    return chi2;
}

namespace {

// chi-square of counts against probabilities over n draws; cells expecting under 5 draws are pooled
double chi2_of(const std::vector<uint64_t> & cnt, const std::vector<double> & p, uint64_t n, double & df) {
    double chi2 = 0.0, pool_e = 0.0, pool_c = 0.0;
    df = -1.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = p[i] * (double) n;
        if (e < 5.0) {
            pool_e += e;
            pool_c += (double) cnt[i];
            continue;
        }
        chi2 += ((double) cnt[i] - e) * ((double) cnt[i] - e) / e;
        df += 1.0;
    }
    if (pool_e >= 5.0) {
        chi2 += (pool_c - pool_e) * (pool_c - pool_e) / pool_e;
        df += 1.0;
    } else if (pool_c > 5.0 + 6.0 * std::sqrt(pool_e + 1.0)) {
        chi2 += 1e9;  // draws where next to none can be
    }
    return chi2;
}

// one request through the real decode loop on the toy model
std::vector<int32_t> toy_decode(const sampling_params & sp, uint64_t seed, int window, int wrong_every, int n_new,
                                uint64_t salt, draft_stats * st) {
    constexpr uint32_t V = 48;
    toy_backend        be(V, 1.6f, salt, wrong_every);
    sampler            smp((int32_t) V);
    smp.reset(sp, seed);
    const std::vector<int32_t> prompt = {5, 9, 2, 7, 5, 9, 2, 11};
    std::vector<int32_t>       live;
    const int32_t              seq = be.seq_new();
    std::vector<float>         row;
    seq_input                  in;
    in.n      = (int64_t) prompt.size();
    in.tokens = prompt.data();
    append_options ao;
    ao.logits_out = &row;
    be.append(seq, in, ao);
    live = prompt;
    smp.accept(prompt.data(), prompt.size());
    std::vector<uint8_t> ends(V, 0);
    std::vector<int32_t> written;
    decode_setup         ds;
    ds.be         = &be;
    ds.seq        = seq;
    ds.live       = &live;
    ds.smp        = &smp;
    ds.end_mask   = ends.data();
    ds.prompt     = prompt.data();
    ds.n_prompt   = prompt.size();
    ds.max_new    = n_new;
    ds.stat_every = 0;
    ds.draft.mtp    = window > 1;
    ds.draft.lookup = window > 1 && sp.temperature <= 0.0f;  // (a sampled run drafts with the head alone: its q)
    ds.draft.window = window;
    ds.draft.min_p  = 0.0f;
    ds.emit = [&](const std::string & s) {
        if (s.size() > 2 && s[0] == 'T' && s[1] == ' ') {
            written.push_back((int32_t) std::atoi(s.c_str() + 2));
        }
    };
    spec_decoder d(ds);
    d.begin(row.data());
    while (!d.done()) {
        d.round();
    }
    d.settle();
    if (st) {
        *st = d.stats();
    }
    return written;
}

}  // namespace

int sampler_test(std::ostream & out, uint64_t seed, int64_t draws) {
    constexpr uint32_t V = 64;
    draws                = std::max<int64_t>(20000, draws);
    int fails = 0, checks = 0;
    auto report = [&](bool ok, const std::string & what) {
        ++checks;
        fails += ok ? 0 : 1;
        out << "sampler-test: " << (ok ? "ok   " : "FAIL ") << what << "\n";
    };

    struct setting {
        const char *    name;
        sampling_params sp;
    };
    std::vector<setting> sets;
    {
        setting s;
        s.name           = "temperature=1";
        s.sp.temperature = 1.0f;
        sets.push_back(s);
        s.name           = "temperature=0.7 top_k=20";
        s.sp.temperature = 0.7f;
        s.sp.top_k       = 20;
        sets.push_back(s);
        s                = setting();
        s.name           = "temperature=1.3 top_p=0.9";
        s.sp.temperature = 1.3f;
        s.sp.top_p       = 0.9f;
        sets.push_back(s);
        s                = setting();
        s.name           = "temperature=0.8 min_p=0.05 logit_bias=3:1.5";
        s.sp.temperature = 0.8f;
        s.sp.min_p       = 0.05f;
        s.sp.logit_bias.emplace_back(3, 1.5f);
        sets.push_back(s);
    }
    const double Z = 4.5;  // a check fails beyond 4.5 standard deviations (about 7 in a million by chance)
    std::vector<float> row(V);
    for (size_t si = 0; si < sets.size(); ++si) {
        toy_row(mix64(seed * 977 + si), V, 1.4f, row.data());
        sampler smp((int32_t) V);
        smp.reset(sets[si].sp, mix64(seed + 31 * si));
        std::vector<std::pair<int32_t, double>> dist;
        smp.distribution(row.data(), dist);
        std::vector<double> p(V, 0.0);
        for (const auto & d : dist) {
            p[(size_t) d.first] = d.second;
        }
        // three drafts: the most likely token, one of middling probability, one the sampler cannot pick
        std::vector<int32_t> order(V);
        for (uint32_t i = 0; i < V; ++i) {
            order[i] = (int32_t) i;
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return p[(size_t) a] > p[(size_t) b]; });
        int32_t mid = order[2];
        int32_t off = -1;
        for (uint32_t i = 0; i < V; ++i) {
            if (p[i] == 0.0) {
                off = (int32_t) i;
                break;
            }
        }
        std::vector<int32_t> ds = {order[0], mid};
        if (off >= 0) {
            ds.push_back(off);
        }
        for (int32_t d : ds) {
            // speculative sampling of the point-mass draft d: the request's own draw; d stands when it is d
            std::vector<uint64_t> all(V, 0), rej(V, 0);
            uint64_t              stood = 0;
            for (int64_t i = 0; i < draws; ++i) {
                const int32_t t = smp.sample(row.data());
                ++all[(size_t) t];
                if (t == d) {
                    ++stood;
                } else {
                    ++rej[(size_t) t];
                }
            }
            const double pd = p[(size_t) d];
            const double sd = std::sqrt((double) draws * pd * (1.0 - pd));
            const double z  = sd > 0.0 ? ((double) stood - (double) draws * pd) / sd : 0.0;
            const bool   ok_stand = sd > 0.0 ? std::fabs(z) < Z : stood == (pd > 0.5 ? (uint64_t) draws : 0);
            report(ok_stand, strf("%s, draft %d: stood %llu of %lld draws, p(d) %.5f (z %.2f)", sets[si].name, d,
                                  (unsigned long long) stood, (long long) draws, pd, z));
            double       df = 0.0;
            const double c2 = chi2_of(all, p, (uint64_t) draws, df);
            const double z2 = chi2_z(c2, df);
            report(z2 < Z, strf("%s, draft %d: the written tokens have the plain draw's distribution (chi2 %.1f, "
                                "%.0f df, z %.2f)", sets[si].name, d, c2, df, z2));
            if (pd < 1.0 && (uint64_t) draws > stood) {
                std::vector<double> pr(p);
                pr[(size_t) d] = 0.0;
                for (double & x : pr) {
                    x /= 1.0 - pd;
                }
                const double c3 = chi2_of(rej, pr, (uint64_t) draws - stood, df);
                const double z3 = chi2_z(c3, df);
                report(z3 < Z, strf("%s, draft %d: a rejected draft's token is a draw from p with d removed (chi2 "
                                    "%.1f, %.0f df, z %.2f)", sets[si].name, d, c3, df, z3));
            }
        }
    }

    // the verify rule itself, on two distributions of a made-up model: a draft d drawn from q stands
    // min(1, p(d)/q(d)) of the time, and the tokens written have p's distribution either way
    for (size_t si = 0; si < sets.size(); ++si) {
        constexpr uint32_t V2 = 24;
        std::vector<float> ra(V2), rb(V2);
        toy_row(mix64(seed * 613 + si), V2, 1.2f, ra.data());
        toy_row(mix64(seed * 617 + si), V2, 1.2f, rb.data());
        sampler smp((int32_t) V2);
        smp.reset(sets[si].sp, mix64(seed + 97 * si));
        std::vector<std::pair<int32_t, double>> p, q;
        smp.distribution(ra.data(), p);
        smp.distribution(rb.data(), q);
        std::vector<double> pd(V2, 0.0), qd(V2, 0.0);
        std::vector<float>  qf(V2, 0.0f);
        for (const auto & x : p) {
            pd[(size_t) x.first] = x.second;
        }
        for (const auto & x : q) {
            qd[(size_t) x.first] = x.second;
            qf[(size_t) x.first] = (float) x.second;
        }
        double smin = 0.0;
        for (uint32_t i = 0; i < V2; ++i) {
            smin += std::min(pd[i], qd[i]);
        }
        rng256                rng(mix64(seed + 5 * si));
        std::vector<uint64_t> all(V2, 0), rej(V2, 0);
        uint64_t              stood = 0;
        for (int64_t i = 0; i < draws; ++i) {
            const int32_t d = spec_draw(q, rng.uniform());
            if (spec_accept(pd[(size_t) d], qd[(size_t) d], rng.uniform())) {
                ++stood;
                ++all[(size_t) d];
            } else {
                const int32_t t = spec_residual(p, qf.data(), rng.uniform());
                ++all[(size_t) t];
                ++rej[(size_t) t];
            }
        }
        double       df = 0.0;
        const double c1 = chi2_of(all, pd, (uint64_t) draws, df);
        report(chi2_z(c1, df) < Z, strf("%s, two rows: the tokens written from q have p's distribution (chi2 %.1f, "
                                        "%.0f df, z %.2f)", sets[si].name, c1, df, chi2_z(c1, df)));
        const double sd = std::sqrt((double) draws * smin * (1.0 - smin));
        const double zs = sd > 0.0 ? ((double) stood - (double) draws * smin) / sd : 0.0;
        report(std::fabs(zs) < Z, strf("%s, two rows: drafts stand sum(min(p,q)) of the time (stood %llu of %lld, "
                                       "%.5f, z %.2f)", sets[si].name, (unsigned long long) stood, (long long) draws,
                                       smin, zs));
        if (stood < (uint64_t) draws) {
            std::vector<double> pr(V2, 0.0);
            double              rs = 0.0;
            for (uint32_t i = 0; i < V2; ++i) {
                pr[i] = std::max(0.0, pd[i] - qd[i]);
                rs += pr[i];
            }
            for (double & x : pr) {
                x /= rs;
            }
            const double c3 = chi2_of(rej, pr, (uint64_t) draws - stood, df);
            report(chi2_z(c3, df) < Z, strf("%s, two rows: a rejected draft's token is a draw from max(0, p - q) "
                                            "(chi2 %.1f, %.0f df, z %.2f)", sets[si].name, c3, df, chi2_z(c3, df)));
        }
        // the test's power: q's own tokens (a draft taken with no verify step at all, as a greedy check would keep
        // it) are told apart from p by the same test
        {
            std::vector<uint64_t> qc(V2, 0);
            for (int64_t i = 0; i < draws; ++i) {
                ++qc[(size_t) spec_draw(q, rng.uniform())];
            }
            double       df2 = 0.0;
            const double c4  = chi2_of(qc, pd, (uint64_t) draws, df2);
            report(chi2_z(c4, df2) > 8.0, strf("%s, two rows: q's tokens, unverified, are told apart from p (chi2 "
                                               "%.1f, %.0f df, z %.2f)", sets[si].name, c4, df2, chi2_z(c4, df2)));
        }
    }

    // greedy: the same tokens as without drafts, at every window, whatever the drafts were
    {
        sampling_params sp;  // temperature 0
        bool            same = true;
        uint64_t        kept = 0, offered = 0;
        for (int i = 0; i < 20; ++i) {
            const uint64_t             sd    = mix64(seed * 31 + (uint64_t) i);
            const std::vector<int32_t> plain = toy_decode(sp, sd, 1, 0, 40, seed, nullptr);
            same                             = same && plain.size() == 40;
            for (int window : {2, 3, 4, 8, 16}) {
                for (int wrong : {0, 3, 1}) {
                    draft_stats                st;
                    const std::vector<int32_t> got = toy_decode(sp, sd, window, wrong, 40, seed, &st);
                    same                           = same && got == plain;
                    kept += st.kept_all();
                    offered += st.offered_all();
                }
            }
        }
        report(same && offered > 0 && kept > 0 && kept < offered,
               strf("greedy, 20 seeds: 40 tokens are the same without drafts and with them at windows 2..16 "
                    "(%llu of %llu drafts kept)", (unsigned long long) kept, (unsigned long long) offered));
    }
    // a seeded sampled request repeats its answer with drafting on (the drafts' stream comes from the seed), it is
    // not the plain run's answer (the drafts carry a q, so the draws come from their own stream), and the drafts are
    // drawn from a distribution of their own, so some are rejected
    {
        sampling_params sp;
        sp.temperature = 0.9f;
        sp.top_k       = 20;
        bool     same = true, moved = true;
        uint64_t kept = 0, offered = 0;
        for (int i = 0; i < 12; ++i) {
            const uint64_t sd = mix64(seed + 31 * (uint64_t) i);
            draft_stats    s1, s2;
            const std::vector<int32_t> x = toy_decode(sp, sd, 8, 0, 16, seed, &s1);
            const std::vector<int32_t> y = toy_decode(sp, sd, 8, 0, 16, seed, &s2);
            const std::vector<int32_t> p = toy_decode(sp, sd, 1, 0, 16, seed, nullptr);
            same                         = same && x == y && x.size() == 16 && s1.kept_all() == s2.kept_all();
            moved                        = moved && x != p;
            kept += s1.kept_all();
            offered += s1.offered_all();
        }
        report(same && moved && kept > 0 && kept < offered,
               strf("sampled, 12 seeds: a seed writes the same 16 tokens twice with drafts, and not the 16 of the "
                    "same seed without (%llu of %llu drafts kept)", (unsigned long long) kept,
                    (unsigned long long) offered));
    }
    // ... and over many seeded requests the tokens' distribution with drafting on is the one without: chi-square
    // over the third token of every run, drafts on against off
    {
        sampling_params sp;
        sp.temperature = 1.0f;
        constexpr int         N = 12000;
        std::map<int32_t, int> a, b;
        uint64_t               kept = 0, offered = 0, moved = 0;
        for (int i = 0; i < N; ++i) {
            const uint64_t sd = mix64(seed * 101 + 7919ull * (uint64_t) i);
            draft_stats    st;
            const std::vector<int32_t> plain = toy_decode(sp, sd, 1, 0, 3, seed, nullptr);
            const std::vector<int32_t> spec  = toy_decode(sp, sd, 8, 0, 3, seed, &st);
            ++a[plain.back()];
            ++b[spec.back()];
            moved += plain != spec;
            kept += st.kept_all();
            offered += st.offered_all();
        }
        double              df = 0.0;
        const double        c2 = chi2_homogeneity(a, b, df);
        // the distribution alone cannot tell a q that is used from the point-mass fallback (both write p): the drafts
        // of this model stand at sum(min(p,q)) = 15% of the time, a point mass at the head's top token would keep 2%,
        // and the fallback writes the plain run's very tokens (moved 0). Both are read here.
        report(chi2_z(c2, df) < Z && kept > 0 && kept < offered && kept * 12 > offered && moved > (uint64_t) N / 2,
               strf("%d seeds: the third token's distribution is the same with drafts and without, and the drafts are "
                    "the ones drawn from q (chi2 %.1f, %.0f df, z %.2f; %zu tokens; %llu of %llu drafts kept; %llu of "
                    "%d runs wrote another token)", N, c2, df, chi2_z(c2, df), a.size(), (unsigned long long) kept,
                    (unsigned long long) offered, (unsigned long long) moved, N));
    }
    // adaptive draft_policy: cost-aware sizing, lookup selection, and greedy bit-exactness with lookup + MTP active
    {
        draft_policy pol;
        // Feed realistic timings: verify grows slowly (10 -> 15 ms), MTP step costs 2.0 ms.
        for (int r = 0; r < 5; ++r) {
            pol.observe_verify(1, 10.0);
            pol.observe_verify(4, 12.5);
            pol.observe_verify(6, 14.0);
            pol.observe_verify(8, 15.5);
            const float sp[3] = {0.92f, 0.88f, 0.85f};
            pol.observe_mtp(sp, 3, 2, 3, 3, 6.0, 12.5);  // pos 0,1 always hold, pos 2 fails 5/5 -> tightens to 2
        }
        const int ask_tight = pol.plan_mtp_ask(7, 0);
        for (int r = 0; r < 10; ++r) {
            const float sp[3] = {0.96f, 0.95f, 0.94f};
            pol.observe_mtp(sp, 3, 3, 3, 3, 6.0, 12.5);  // all 3 hold -> expands past 3
        }
        const int ask_wide = pol.plan_mtp_ask(7, 0);
        const float pmin = pol.plan_mtp_min_p(0.5f);
        const float hi_p[6] = {0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.93f};
        const float lo_p[4] = {0.95f, 0.05f, 0.05f, 0.05f};
        const int keep_hi = pol.trim_mtp(hi_p, 6, 0);
        const int keep_lo = pol.trim_mtp(lo_p, 4, 0);
        const int lk_strong = pol.choose_lookup(7, 7, 12, /*mtp_on=*/true, /*lookup_trust=*/false);
        const int lk_short  = pol.choose_lookup(7, 7, 3,  /*mtp_on=*/true, /*lookup_trust=*/false);
        report(ask_tight == 2 && ask_wide >= 4 && pmin >= 0.35f && pmin <= 0.55f && keep_hi >= 4 && keep_lo <= 2 &&
                   lk_strong >= 3 && lk_short == 0,
               strf("draft_policy: cost-aware ask=(tight=%d,wide=%d) pmin=%.2f trim(hi=%d,lo=%d) lookup(m12=%d,m3=%d)",
                    ask_tight, ask_wide, pmin, keep_hi, keep_lo, lk_strong, lk_short));
        // Cold-SSD warmup outlier must not permanently lock out MTP once plain verify warms up.
        draft_policy cold_pol;
        const float sp_ok[2] = {0.95f, 0.92f};
        for (int r = 0; r < 14; ++r) {
            cold_pol.observe_mtp(sp_ok, 2, 2, 2, 2, 4.0, 260.0);  // cold-SSD warmup burst
        }
        for (int r = 0; r < 6; ++r) {
            cold_pol.observe_verify(1, 50.0);
            cold_pol.observe_verify(2, 62.0);
            cold_pol.observe_verify(3, 72.0);
        }
        const int ask_recovered = cold_pol.plan_mtp_ask(4, 0);
        report(ask_recovered > 0, strf("draft_policy: cold-SSD warmup recovery ask=%d", ask_recovered));
    }
    // prompt lookup: activates on repeating sequences (lk_offered > 0, lk_kept > 0) and stays greedy bit-exact
    {
        // Deterministic backend that cycles a repeating 12-token pattern so lookup finds exact long matches.
        class repeat_backend final : public backend {
          public:
            repeat_backend() {
                info_.name          = "repeat";
                info_.n_vocab       = 32;
                info_.n_embd        = 1;
                info_.n_ctx         = 1024;
                info_.n_seq_max     = 2;
                info_.mtp           = true;
                info_.verify_window = 8;
            }
            const backend_info & info() const override { return info_; }
            backend_memory       memory() const override { return backend_memory(); }
            backend_counters     counters() const override { return backend_counters(); }
            int32_t              seq_new() override {
                seqs_.emplace_back();
                return (int32_t) seqs_.size() - 1;
            }
            void    seq_free(int32_t) override {}
            void    seq_clear(int32_t s) override { seqs_.at((size_t) s).clear(); }
            void    seq_copy(int32_t a, int32_t b) override { seqs_.at((size_t) b) = seqs_.at((size_t) a); }
            int64_t seq_len(int32_t s) const override { return (int64_t) seqs_.at((size_t) s).size(); }
            append_result append(int32_t s, const seq_input & in, const append_options & opt) override {
                std::vector<int32_t> & t = seqs_.at((size_t) s);
                std::vector<float>     rows;
                for (int64_t i = 0; i < in.n; ++i) {
                    t.push_back(in.tokens[i]);
                    if (opt.logits == logits_mode::all || (opt.logits == logits_mode::last && i == in.n - 1)) {
                        const size_t at = rows.size();
                        rows.resize(at + info_.n_vocab, 0.0f);
                        const int32_t nxt = (int32_t) (t.size() % 12) + 1;
                        rows[at + (size_t) nxt] = 10.0f;
                    }
                }
                if (opt.logits_out && opt.logits != logits_mode::none) {
                    opt.logits_out->swap(rows);
                }
                append_result r;
                r.n_done = in.n;
                return r;
            }
            void window_keep(int32_t s, int64_t len) override { seqs_.at((size_t) s).resize((size_t) len); }
            restore_point rp_take(int32_t s) override {
                rps_.push_back(seqs_.at((size_t) s).size());
                return restore_point{(int32_t) rps_.size() - 1, (int64_t) rps_.back(), 0};
            }
            void rp_free(int32_t) override {}
            void seq_restore(int32_t s, int32_t rp) override { seqs_.at((size_t) s).resize(rps_.at((size_t) rp)); }
            int32_t draft_p(int32_t s, int32_t last, int32_t n_max, float, std::vector<int32_t> & out,
                            std::vector<float> & p_out) override {
                out.clear();
                p_out.clear();
                size_t len = seqs_.at((size_t) s).size() + 1;
                (void) last;
                for (int32_t i = 0; i < n_max; ++i) {
                    // Weak MTP (only matches position 0) so lookup should clearly take over.
                    const int32_t nxt = i == 0 ? (int32_t) (len % 12) + 1 : 29;
                    out.push_back(nxt);
                    p_out.push_back(i == 0 ? 0.85f : 0.40f);
                    ++len;
                }
                return (int32_t) out.size();
            }
          private:
            backend_info                      info_;
            std::vector<std::vector<int32_t>> seqs_;
            std::vector<size_t>               rps_;
        };
        repeat_backend           be;
        std::vector<int32_t>     prompt;
        for (int i = 0; i < 24; ++i) {
            prompt.push_back((i % 12) + 1);
        }
        auto run_rep = [&](bool draft_on, draft_stats * st_out) {
            const int32_t seq = be.seq_new();
            std::vector<float> lg;
            seq_input in;
            in.n = (int64_t) prompt.size();
            in.tokens = prompt.data();
            append_options ao;
            ao.logits = logits_mode::last;
            ao.logits_out = &lg;
            be.append(seq, in, ao);
            std::vector<int32_t> live = prompt, out_ids;
            sampler smp(32);
            sampling_params sp;
            smp.reset(sp, 1);
            std::vector<uint8_t> end_mask(32, 0);
            decode_setup ds;
            ds.be = &be;
            ds.seq = seq;
            ds.live = &live;
            ds.smp = &smp;
            ds.end_mask = end_mask.data();
            ds.prompt = prompt.data();
            ds.n_prompt = prompt.size();
            ds.max_new = 48;
            ds.stat_every = 4;
            ds.draft.mtp = draft_on;
            ds.draft.lookup = draft_on;
            ds.draft.window = draft_on ? 4 : 1;
            std::string expected;
            bool live_ok = true, saw_stat = false;
            ds.emit = [&](const std::string & line) {
                if (line.find("STAT ") != std::string::npos) {
                    saw_stat = true;
                    live_ok &= draft_on ? line.find(expected) != std::string::npos
                                        : line.find(" draft_off=") == std::string::npos;
                }
                if (line.size() > 2 && line[0] == 'T' && line[1] == ' ') {
                    out_ids.push_back((int32_t) std::atoi(line.c_str() + 2));
                }
            };
            spec_decoder dec(ds);
            dec.begin(lg.data());
            while (!dec.done()) {
                expected = strf(" draft_acc=%llu draft_off=%llu ", (unsigned long long) dec.stats().kept_all(),
                                (unsigned long long) dec.stats().offered_all());
                dec.round();
            }
            report(saw_stat && live_ok, draft_on ? "STAT: cumulative drafts from completed rounds"
                                                : "STAT: no draft counters on plain decode");
            dec.settle();
            if (st_out) {
                *st_out = dec.stats();
            }
            return out_ids;
        };
        draft_stats st;
        const auto  plain = run_rep(false, nullptr);
        const auto  spec  = run_rep(true, &st);
        const uint64_t lk_k = st.kept[(int) draft_source::lookup];
        const uint64_t lk_o = st.offered[(int) draft_source::lookup];
        const uint64_t pos5 = st.pos_offered[4];  // verifies adaptive expansion past default window=4 into verify_window=8
        report(plain == spec && plain.size() == 48 && lk_k > 0 && lk_k == lk_o && pos5 > 0,
               strf("adaptive lookup+window8: 48 tokens exact vs plain (lk %llu/%llu, pos5 offered=%llu)",
                    (unsigned long long) lk_k, (unsigned long long) lk_o, (unsigned long long) pos5));
    }
    out << "sampler-test: " << (fails ? "FAIL" : "PASS") << " (" << checks - fails << " of " << checks
        << " checks; speculative sampling keeps the plain draw's distribution, greedy its tokens, and a seed its "
           "answer)\n";
    out.flush();
    return fails;
}

}  // namespace nc
