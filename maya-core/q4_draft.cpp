// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// The decode loop with speculative drafts, the draft sources and the sampler check (q4_draft.h).

#include "q4_draft.h"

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

namespace q4 {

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
            p.window = (int32_t) v;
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
        }
    } else if (key == "spec_cum") {
        if (!to_share(value, p.cum)) {
            bad("a number from 0 to 1 is needed");
        }
    } else if (key == "draft_floor") {
        if (!to_share(value, p.draft_floor)) {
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
                p.lookup_min = (int32_t) v;
            }
        }
    } else if (key == "spec_adapt") {
        if (!to_whole(value, v) || v < 0 || v > 1) {
            bad("0 or 1 is needed");
        } else {
            p.adapt = v == 1;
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
            rows = true;
            if (i >= q.n_free && p_top < q.p_min) {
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
            out.tokens.push_back(d);
            // the confidence in the draft that was drawn (what draft() reports for its top token when it is that one)
            c *= std::min(1.0f, std::max(0.0f, qr[(size_t) d]));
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
    if (q.want_top3) {
        q.be->draft_p_tree(q.seq, last, q.n_max, own_floor ? 0.0f : q.p_min, out.tokens, p_, out.step_top3);
    } else {
        q.be->draft_p(q.seq, last, q.n_max, own_floor ? 0.0f : q.p_min, out.tokens, p_);
    }
    if (out.tokens.size() > (size_t) q.n_max) {
        out.tokens.resize((size_t) q.n_max);
    }
    const bool told = p_.size() >= out.tokens.size();
    if (own_floor && told) {
        for (size_t i = (size_t) q.n_free; i < out.tokens.size(); ++i) {
            if (p_[i] < q.p_min) {
                out.tokens.resize(i);
                break;
            }
        }
    }
    float c = 1.0f;
    for (size_t i = 0; i < out.tokens.size(); ++i) {
        const float sp = told ? std::min(1.0f, std::max(0.0f, p_[i])) : 1.0f;
        out.step_p.push_back(sp);
        if (told) {
            c *= sp;
        }
        out.cum.push_back(c);
    }
}

// --- the prompt lookup -------------------------------------------------------------------------------------------------

uint64_t lookup_drafter::key_at(size_t end) const {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t i = end + 1 - (size_t) m_; i <= end; ++i) {
        h ^= (uint64_t) (uint32_t) toks_[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
    }
    return h;
}

void lookup_drafter::index(size_t i) {
    if (i + 1 < (size_t) m_ || i > (size_t) std::numeric_limits<int32_t>::max()) {
        return;
    }
    const uint64_t k  = key_at(i);
    const auto     it = head_.find(k);
    if (it == head_.end()) {
        head_.emplace(k, (int32_t) i);
    } else {
        prev_[i]   = it->second;
        it->second = (int32_t) i;
    }
}

void lookup_drafter::begin(const int32_t * prompt, size_t n) {
    toks_.assign(prompt, prompt + n);
    prev_.assign(n, -1);
    head_.clear();
    head_.reserve(n + 256);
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
    if (q.n_max <= 0 || toks_.size() < (size_t) m_ + 1) {
        return;
    }
    const int64_t e = (int64_t) toks_.size() - 1;
    constexpr int CAND_MAX  = 32;  // earlier occurrences looked at, the latest first
    constexpr int MATCH_MAX = 64;  // a suffix is compared this far back
    int32_t       cand[CAND_MAX];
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
        cand[n_cand++] = (int32_t) c;
        if (len > best_len) {  // (the latest of the longest: the walk goes from the latest back)
            best_len = len;
            best     = c;
        }
    }
    if (best < 0) {
        return;
    }
    match_ = best_len;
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
    bool agree[CAND_MAX];
    std::fill(agree, agree + n_cand, true);
    for (int i = 0; i < n; ++i) {
        int a = 0;
        for (int j = 0; j < n_cand; ++j) {
            agree[j] = agree[j] && follow(cand[j], i) == out.tokens[(size_t) i];
            a += agree[j];
        }
        const float c = (float) a / (float) (n_cand + 1);
        if (i >= q.n_free && c < q.p_min) {
            out.tokens.resize((size_t) i);
            break;
        }
        out.cum.push_back(c);
    }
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
    if (zero_offers > 0) {
        s += strf(" zero_offers=%llu/%llu", (unsigned long long) zero_offers, (unsigned long long) mtp_passes);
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
    lockout_entries += o.lockout_entries;
    lockout_probes += o.lockout_probes;
    lockout_recoveries += o.lockout_recoveries;
    cooldown_tokens += o.cooldown_tokens;
    mtp_passes += o.mtp_passes;
    zero_offers += o.zero_offers;
    draft_ms += o.draft_ms;
    verify_ms += o.verify_ms;
}

// --- the decode loop ---------------------------------------------------------------------------------------------------

spec_decoder::spec_decoder(const decode_setup & s) : s_(s), dp_(s.draft) {
    if (s_.be == nullptr || s_.live == nullptr || s_.smp == nullptr || s_.end_mask == nullptr) {
        throw error("decode: the backend, the sequence's inputs, the sampler and the end set are needed");
    }
    n_vocab_ = s_.be->info().n_vocab;
    if (!(s_.be->info().mtp || s_.be->has_native_spec())) {
        dp_.mtp = false;
    }
    dp_.window = std::max<int32_t>(1, std::min<int32_t>(SPEC_MAX, dp_.window));
    dp_.n_min  = std::max<int32_t>(0, std::min<int32_t>(SPEC_MAX - 1, dp_.n_min));
    dp_.lockout_probe = std::max<int32_t>(1, std::min<int32_t>(kMtpLockoutProbe, dp_.lockout_probe));
    const int32_t pdb = s_.be->info().parallel_draft_block;
    const int32_t vw  = s_.be->info().verify_window;
    if (dp_.window == 4) {
        if (pdb > 0 && dp_.mtp) {
            dp_.window = (dp_.lookup && vw >= SPEC_MAX) ? SPEC_MAX : std::min<int32_t>(SPEC_MAX, pdb + 1);
        } else if (dp_.lookup && vw >= SPEC_MAX) {
            dp_.window = SPEC_MAX;
        }
    }
    if (dp_.window <= 1 || (!dp_.mtp && !dp_.lookup && s_.more.empty())) {
        dp_.window = 1;  // no source, or spec=1: the plain loop
        dp_.mtp = dp_.lookup = false;
    }
    n_cur_      = (pdb > 0 && dp_.mtp) ? std::min<int32_t>(pdb, dp_.window - 1) : std::min<int32_t>(2, dp_.window - 1);
    think_open_ = s_.think_end >= 0;
    rp_.id      = -1;
    live0_      = s_.live->size();
    if (dp_.window > 1) {
        hist_.assign(s_.prompt, s_.prompt + s_.n_prompt);
        // A sampled request that the MTP head drafts for verifies with rejection sampling: the draft's distribution
        // q is the request's own sampler on the head's row. So a copy of the sampler (its settings and the history
        // the prompt left) turns those rows into q, and a stream of its own draws the drafts, the acceptance tests
        // and the residuals (the request's seed picks it, so a seed repeats its answer).
        if ((dp_.mtp || !s_.more.empty()) && !s_.smp->greedy()) {
            q_smp_.reset(new sampler(*s_.smp));
            d_rng_.seed(mix64(s_.smp->seed() ^ 0x51ed270bf7d1a1e5ull));
        }
        if (dp_.lookup) {
            lookup_.reset(new lookup_drafter(dp_.lookup_min));
            lookup_->begin(s_.prompt, s_.n_prompt);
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
            p.tokens.resize(i);
            p.cum.resize(i);
            if (p.q.size() > i * (size_t) n_vocab_) {
                p.q.resize(i * (size_t) n_vocab_);  // (one row per token still: the verify step reads row j for j)
            }
            return;
        }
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
    return think_open_ && ((s_.think_budget >= 0 && n_gen_ >= s_.think_budget) || (s_.wrap && s_.wrap()));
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
    if (tok == s_.think_end || (s_.think_also >= 0 && tok == s_.think_also)) {
        think_open_ = false;  // (think_end_also ends the reasoning, and its budget, too)
    }
    if (s_.wrote) {
        s_.wrote(tok);
    }
    if (dp_.window > 1) {
        hist_.push_back(tok);
        if (lookup_) {
            lookup_->wrote(tok);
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
        if (dp_.window > 1) {  // the drafting of the interval since the last STAT, and cumulative kept/offered
            const uint64_t r = st_.rounds_all();
            buf_ += strf(" draft_rounds=%llu draft_acc=%llu draft_off=%llu draft_ms=%s verify_ms=%s",
                         (unsigned long long) (r - stat_rounds0_), (unsigned long long) st_.kept_all(),
                         (unsigned long long) st_.offered_all(),
                         num(st_.draft_ms - stat_draft0_, 3).c_str(), num(st_.verify_ms - stat_verify0_, 3).c_str());
            if (st_.zero_offers > 0) {
                buf_ += strf(" draft_zero=%llu", (unsigned long long) (st_.zero_offers - stat_zero0_));
            }
            stat_rounds0_ = r;
            stat_zero0_   = st_.zero_offers;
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
    const double ms = ms_since(t);
    st_.verify_ms += ms;
    note_append(carry_.size(), ms);
    ++st_.appends;
    st_.replayed += carry_.size();
    s_.live->insert(s_.live->end(), carry_.begin(), carry_.end());
    carry_.clear();
    rp_drop();  // (it is below the sequence's length now)
    if (s_.held) {
        s_.held(*s_.live);
    }
}

const spec_decoder::plan & spec_decoder::prepare() {
    plan_.input.clear();
    prop_.clear();
    src_ = draft_source::none;
    if (done_) {
        throw error("decode: the request has ended");
    }
    const int64_t room = s_.max_new - n_gen_ - 1;  // tokens the drafts' rows could still write
    // the adaptive length, never below spec_n_min (those drafts are offered whatever their confidence)
    const int32_t want   = std::min(std::max(n_cur_, dp_.n_min), dp_.window - 1);
    int32_t       n      = dp_.window > 1 ? (int32_t) std::min<int64_t>(want, room) : 0;
    int32_t       lk_cap = dp_.window > 1 ? (int32_t) std::min<int64_t>(dp_.window - 1, room) : 0;
    if (lk_cap > 0 && s_.sync_every > 0) {  // the round may hold up to the next multiple, not past it
        const int64_t held = (int64_t) (s_.live->size() - live0_);
        const int64_t next = (held / s_.sync_every + 1) * s_.sync_every;
        const int64_t cap  = next - held - (int64_t) carry_.size() - 1;
        n                  = (int32_t) std::max<int64_t>(0, std::min<int64_t>(n, cap));
        lk_cap             = (int32_t) std::max<int64_t>(0, std::min<int64_t>(lk_cap, cap));
    }
    if (n >= 1 || lk_cap >= 1) {
        const clk::time_point t = clk::now();
        draft_query           q;
        q.be     = s_.be;
        q.seq    = s_.seq;
        q.n_max  = n;
        q.n_free = std::min(dp_.n_min, n);
        q.p_min  = dp_.min_p;
        q.q_smp  = q_smp_.get();
        q.rng    = q_smp_ ? &d_rng_ : nullptr;
        // #1935 bounded lockout probe cooldown: when acceptance drops below draft_floor,
        // pause MTP/trained drafting for at most kMtpLockoutProbe (16) target tokens,
        // then issue a recovery probe instead of locking out permanently.
        mtp_in_probe_       = false;
        pdb_in_probe_       = false;
        pdb_ran_this_round_ = false;
        pdb_last_pass_ms_   = 0.0;
        bool allow_model_draft = true;
        if (dp_.draft_floor > 0.0f && mtp_locked_out_) {
            if (mtp_cooldown_tokens_ > 0) {
                allow_model_draft = false;
            } else {
                mtp_in_probe_ = true;
                ++st_.lockout_probes;
            }
        }
        const int32_t pdb_gate = s_.be->info().parallel_draft_block;
        if (allow_model_draft && pdb_gate > 0 && dp_.n_min == 0 && dp_.draft_floor <= 0.0f && pdb_cooldown_ > 0) {
            allow_model_draft = false;
        } else if (allow_model_draft && pdb_gate > 0 && dp_.n_min == 0 && dp_.draft_floor <= 0.0f &&
                   pdb_zero_streak_ >= 3u) {
            pdb_in_probe_ = true;
        }
        // H29a: Run zero-cost context suffix-copy (lookup_drafter) ahead of external neural drafters;
        // let suffix-copy use the full verify window (lk_cap) instead of truncating to n_cur_!
        bool have_lk = false;
        if (lookup_ && lk_cap >= 1 && (!s_.lookup_allowed || s_.lookup_allowed())) {
            q.hist         = hist_.data();
            q.n_hist       = hist_.size();
            draft_query ql = q;
            ql.n_max       = lk_cap;
            if (dp_.lookup_trust) {
                ql.n_free = lk_cap;
                ql.p_min  = 0.0f;
            }
            lookup_->propose(ql, lk_);
            cut(lk_, dp_.lookup_trust);
            // Scale suffix-copy burst length with match confidence so short 2-3 token accidental matches
            // never launch expensive T=16 verify windows, while strong >=6-token verbatim matches use full lk_cap.
            if (!dp_.lookup_trust && !lk_.tokens.empty()) {
                const int lm = lookup_->last_match();
                const size_t lim = (lm >= 6) ? (size_t) lk_cap : (lm >= 4) ? 7u : (lm >= 3) ? 4u : 2u;
                if (lk_.tokens.size() > lim) {
                    lk_.tokens.resize(lim);
                    if (lk_.cum.size() > lim) lk_.cum.resize(lim);
                }
            }
            have_lk = !lk_.tokens.empty();
            if (have_lk && (lookup_->last_match() >= 4 || dp_.lookup_trust)) {
                std::swap(prop_, lk_);
                src_ = draft_source::lookup;
            }
        }
        if (src_ == draft_source::none && allow_model_draft) {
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
        }
        if (src_ == draft_source::none) {
            q.hist       = hist_.data();
            q.n_hist     = hist_.size();
            const bool lk_first = have_lk && (dp_.lookup_trust || !dp_.mtp || !allow_model_draft ||
                                              rate(draft_source::lookup) >= rate(draft_source::mtp));
            // (spec_n_min drafts whatever their worth; parallel 1-shot drafters like DFly2.1 adapt across discrete
            // block depths {2, 4, pdb} so low-yield stretches avoid projecting unused slots while preserving cached graphs)
            const int32_t pdb   = s_.be->info().parallel_draft_block;
            int32_t       n_mtp = 0;
            if (allow_model_draft && !lk_first && dp_.mtp) {
                if (pdb > 0) {
                    const int32_t full_pdb = std::min<int32_t>(pdb, lk_cap);
                    int32_t       want_pdb = full_pdb;
                    if (dp_.n_min == 0 && full_pdb >= 4 && pdb_obs_passes_ >= 4u) {
                        const bool probe_full = (mtp_rounds_ % static_cast<uint64_t>(kMtpLockoutProbe)) ==
                                                static_cast<uint64_t>(kMtpLockoutProbe - 1);
                        if (!probe_full) {
                            if (pdb_offer_ema_ < 1.25) {
                                want_pdb = std::min<int32_t>(2, full_pdb);
                            } else if (pdb_offer_ema_ < 3.25) {
                                want_pdb = std::min<int32_t>(4, full_pdb);
                            }
                        }
                    }
                    n_mtp = std::max<int32_t>(std::min<int32_t>(dp_.n_min, full_pdb), want_pdb);
                } else {
                    n_mtp = dp_.adapt ? std::max(std::min(n, dp_.n_min), mtp_len(n)) : n;
                }
            }
            mtp_rounds_ += (allow_model_draft && !lk_first && dp_.mtp) ? 1u : 0u;  // (mtp_len's probes count these)
            if (n_mtp > 0) {
                flush_carry();  // the head reads the sequence's last hidden state
                draft_query qm = q;
                static const int tree_spec_want = [] {
                    const char * e = std::getenv("MAYA_TREE_SPEC");
                    return (e && *e) ? std::atoi(e) : 0;
                }();
                if (tree_spec_want > 0 && s_.be->info().tree_verify && s_.be->info().fast_greedy_argmax &&
                    s_.smp->plain_greedy() && !s_.want_lp && !s_.shape) {
                    qm.want_top3 = true;
                }
                qm.n_max       = n_mtp;
                qm.n_free      = std::min(dp_.n_min, n_mtp);
                const clk::time_point tm = clk::now();
                mtp_.propose(qm, prop_);
                const double pass_ms = ms_since(tm);
                ++st_.mtp_passes;
                // the head's steps: one a draft, and the one whose confidence ended the run short of n_mtp
                const size_t steps = (pdb > 0) ? 1u : std::min<size_t>((size_t) n_mtp, prop_.tokens.size() + 1);
                const double per   = pass_ms / (double) steps;
                draft_step_ms_     = draft_step_ms_ > 0.0 ? 0.8 * draft_step_ms_ + 0.2 * per : per;
                cut(prop_, false);
                if (pdb > 0) {
                    pdb_ran_this_round_ = true;
                    pdb_last_pass_ms_   = pass_ms;
                    pdb_pass_ms_ema_    = pdb_pass_ms_ema_ > 0.0 ? 0.8 * pdb_pass_ms_ema_ + 0.2 * pass_ms : pass_ms;
                    const double off_d  = static_cast<double>(prop_.tokens.size());
                    pdb_offer_ema_      = pdb_obs_passes_ > 0u ? (0.75 * pdb_offer_ema_ + 0.25 * off_d) : off_d;
                    ++pdb_obs_passes_;
                }
                if (!prop_.tokens.empty()) {
                    src_ = draft_source::mtp;
                    if (pdb > 0) {
                        pdb_zero_streak_ = 0u;
                        pdb_in_probe_    = false;
                    }
                } else {
                    ++st_.zero_offers;
                    if (pdb > 0 && dp_.n_min == 0 && dp_.draft_floor <= 0.0f) {
                        ++pdb_zero_streak_;
                        if (pdb_in_probe_ || pdb_zero_streak_ >= 3u) {
                            pdb_cooldown_    = std::min<int32_t>(kMtpLockoutProbe, pdb_backoff_len_);
                            pdb_backoff_len_ = std::min<int32_t>(kMtpLockoutProbe, pdb_backoff_len_ * 2);
                            pdb_in_probe_    = false;
                        }
                    } else if (dp_.draft_floor > 0.0f) {
                        observe_floor_outcome(draft_source::mtp, 1u, 0u);
                    }
                }
            }
            if (src_ == draft_source::none && have_lk) {
                std::swap(prop_, lk_);
                src_ = draft_source::lookup;
            }
        }
        // If a probe round yielded 0 drafts (e.g., confidence below min_p), re-enter bounded cooldown.
        if (mtp_in_probe_ && src_ != draft_source::mtp && src_ != draft_source::trained) {
            mtp_in_probe_        = false;
            mtp_locked_out_      = true;
            mtp_cooldown_tokens_ = bounded_lockout_tokens();
        }
        const int32_t pdb_fin = s_.be->info().parallel_draft_block;
        const int32_t cap_fin =
            (src_ == draft_source::lookup || (src_ == draft_source::mtp && pdb_fin > 0)) ? lk_cap : n;
        if (prop_.tokens.size() > (size_t) cap_fin) {
            prop_.tokens.resize((size_t) cap_fin);
            if (prop_.cum.size() > (size_t) cap_fin) {
                prop_.cum.resize((size_t) cap_fin);
            }
            if (prop_.q.size() > (size_t) cap_fin * (size_t) n_vocab_) {
                prop_.q.resize((size_t) cap_fin * (size_t) n_vocab_);  // (the verify step wants one row per draft)
            }
        }
        st_.draft_ms += ms_since(t);
    }
    if (!carry_.empty() && carry_.size() + 1 + prop_.tokens.size() > (size_t) SPEC_MAX) {
        flush_carry();  // too many to ride along with this round
    }
    base_ = carry_.size();
    plan_.tree    = {};
    plan_.chain_k = static_cast<int32_t>(prop_.tokens.size());

    static const int tree_spec_on = [] {
        const char * e = std::getenv("MAYA_TREE_SPEC");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    static const float tree_min_p_cfg = [] {
        const char * e = std::getenv("MAYA_TREE_MIN_P");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 0.115f;
    }();
    static const float tree_uncert_max = [] {
        const char * e = std::getenv("MAYA_TREE_UNCERT_MAX");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 0.72f;
    }();
    static const int tree_sunk_on = [] {
        const char * e = std::getenv("MAYA_TREE_SUNK");
        return (e && *e) ? std::atoi(e) : 1;
    }();

    if (tree_spec_on > 0 && base_ == 0 && s_.be->info().tree_verify && s_.be->info().fast_greedy_argmax &&
        s_.smp->plain_greedy() && !s_.want_lp && !s_.shape && !prop_.step_top3.empty()) {
        zero_tax_tree_cfg tcfg{};
        tcfg.min_p       = tree_min_p_cfg;
        tcfg.uncert_max  = tree_uncert_max;
        tcfg.sunk_rescue = tree_sunk_on > 0;
        tcfg.max_rows    = std::min<int>({static_cast<int>(s_.be->info().verify_window), 8, 7});
        const int32_t lk_alt = (!lk_.tokens.empty()) ? lk_.tokens[0] : -1;
        const float   lk_ev  = (lk_alt >= 0) ? 0.15f : 0.0f;
        zero_tax_tree_plan tp = build_zero_tax_tree(pending_, n_vocab_, prop_.tokens, prop_.step_p,
                                                    prop_.step_top3, tcfg, lk_alt, lk_ev);
        if (tp.valid()) {
            if (src_ == draft_source::none && tp.chain_k > 0) {
                src_ = draft_source::mtp;
            }
            plan_.input         = std::move(tp.input);
            plan_.tree          = tp.tree;
            plan_.chain_k       = tp.chain_k;
            plan_.logits        = logits_mode::all;
            plan_.verify_window = true;
            rp_drop();
            return plan_;
        }
    }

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
        if (dp_.draft_floor > 0.0f && mtp_locked_out_ && mtp_cooldown_tokens_ > 0) {
            --mtp_cooldown_tokens_;
            ++st_.cooldown_tokens;
        }
        if (pdb_cooldown_ > 0 && !pdb_ran_this_round_) {
            --pdb_cooldown_;
            ++st_.cooldown_tokens;
        }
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
    const bool            reject = !s_.smp->greedy() && prop_.q.size() >= k * (size_t) n_vocab_;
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
            double pd = 0.0;
            for (const auto & x : pdist_) {
                if (x.first == d) {
                    pd = x.second;
                    break;
                }
            }
            const float * qr = prop_.q.data() + j * V;
            const double  qd = (double) qr[(size_t) d];
            if (spec_accept(pd, qd, d_rng_.uniform())) {
                go  = write_token(sr, at, d, /*lp_done=*/false);
                hit = true;
            } else {
                const int32_t t = spec_residual(pdist_, qr, d_rng_.uniform());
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
    if (src_ == draft_source::mtp) {  // the positions the verify reached: those kept and the first not kept
        for (size_t i = 0; i < k && i <= kept && i < (size_t) SPEC_MAX; ++i) {
            ++mtp_seen_[i];
            mtp_kept_[i] += i < kept ? 1u : 0u;
        }
        if (s_.be->info().parallel_draft_block > 0) {
            const double kd = static_cast<double>(kept);
            pdb_kept_ema_   = pdb_obs_passes_ > 1u ? (0.75 * pdb_kept_ema_ + 0.25 * kd) : kd;
            if (kept > 0u) {
                pdb_backoff_len_ = 2;
                pdb_zero_streak_ = 0u;
            }
            const double v_ms = append_ms_[std::min<size_t>(n_in, (size_t) SPEC_MAX)];
            if (v_ms > 0.0 && pdb_last_pass_ms_ > 0.0) {
                const double ms_per_tok = (pdb_last_pass_ms_ + v_ms) / static_cast<double>(1u + kept);
                pdb_eff_ms_tok_ema_ =
                    pdb_eff_ms_tok_ema_ > 0.0 ? (0.8 * pdb_eff_ms_tok_ema_ + 0.2 * ms_per_tok) : ms_per_tok;
                if (dp_.n_min == 0 && dp_.draft_floor <= 0.0f && pdb_obs_passes_ >= 8u && append_ms_[1] > 0.0 &&
                    kept == 0u && pdb_eff_ms_tok_ema_ > append_ms_[1] * 1.08) {
                    pdb_cooldown_    = std::min<int32_t>(kMtpLockoutProbe, pdb_backoff_len_);
                    pdb_backoff_len_ = std::min<int32_t>(kMtpLockoutProbe, pdb_backoff_len_ * 2);
                }
            }
        }
    }
    observe_floor_outcome(src_, k, kept);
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
    n_cur_ = kept == k ? std::min<int32_t>(SPEC_MAX - 1, n_cur_ * 2) : std::max<int32_t>(1, (int32_t) kept + 1);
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
        if (dp_.draft_floor > 0.0f && mtp_locked_out_ && mtp_cooldown_tokens_ > 0) {
            --mtp_cooldown_tokens_;
            ++st_.cooldown_tokens;
        }
        if (pdb_cooldown_ > 0 && !pdb_ran_this_round_) {
            --pdb_cooldown_;
            ++st_.cooldown_tokens;
        }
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
    if (src_ == draft_source::mtp) {  // the positions the verify reached: those kept and the first not kept
        for (size_t i = 0; i < k && i <= kept && i < (size_t) SPEC_MAX; ++i) {
            ++mtp_seen_[i];
            mtp_kept_[i] += i < kept ? 1u : 0u;
        }
        if (s_.be->info().parallel_draft_block > 0) {
            const double kd = static_cast<double>(kept);
            pdb_kept_ema_   = pdb_obs_passes_ > 1u ? (0.75 * pdb_kept_ema_ + 0.25 * kd) : kd;
            if (kept > 0u) {
                pdb_backoff_len_ = 2;
                pdb_zero_streak_ = 0u;
            }
            const double v_ms = append_ms_[std::min<size_t>(n_in, (size_t) SPEC_MAX)];
            if (v_ms > 0.0 && pdb_last_pass_ms_ > 0.0) {
                const double ms_per_tok = (pdb_last_pass_ms_ + v_ms) / static_cast<double>(1u + kept);
                pdb_eff_ms_tok_ema_ =
                    pdb_eff_ms_tok_ema_ > 0.0 ? (0.8 * pdb_eff_ms_tok_ema_ + 0.2 * ms_per_tok) : ms_per_tok;
                if (dp_.n_min == 0 && dp_.draft_floor <= 0.0f && pdb_obs_passes_ >= 8u && append_ms_[1] > 0.0 &&
                    kept == 0u && pdb_eff_ms_tok_ema_ > append_ms_[1] * 1.08) {
                    pdb_cooldown_    = std::min<int32_t>(kMtpLockoutProbe, pdb_backoff_len_);
                    pdb_backoff_len_ = std::min<int32_t>(kMtpLockoutProbe, pdb_backoff_len_ * 2);
                }
            }
        }
    }
    observe_floor_outcome(src_, k, kept);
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
    n_cur_ = kept == k ? std::min<int32_t>(SPEC_MAX - 1, n_cur_ * 2) : std::max<int32_t>(1, (int32_t) kept + 1);
}

void spec_decoder::finish_argmax(const std::vector<int32_t> & ids) {
    finish_known(ids.size(), "argmax ids", [&](size_t r, int64_t at) { return consume_argmax(ids[r], at); });
}

void spec_decoder::finish_argmax_tree(const std::vector<int32_t> & ids) {
    const int T = static_cast<int>(plan_.input.size());
    if (static_cast<int>(ids.size()) != T || !plan_.tree.active() || plan_.tree.n != T) {
        throw error(strf("tree verify: backend gave %zu argmax ids for %d tree nodes", ids.size(), T));
    }
    const int64_t len0 = static_cast<int64_t>(s_.live->size());
    ++st_.appends;

    const int si = static_cast<int>(src_);
    st_.offered[si] += static_cast<uint64_t>(T - 1);
    ++st_.rounds[si];

    int32_t kept_nodes[8];
    int32_t n_kept_nodes = 0;
    int     cur          = 0;
    size_t  depth        = 0;
    size_t  kept         = 0;

    kept_nodes[n_kept_nodes++] = 0;
    s_.live->push_back(plan_.input[0]);

    for (;;) {
        bool cur_has_child = false;
        for (int c = cur + 1; c < T; ++c) {
            if (static_cast<int>(plan_.tree.parent[c]) == cur) {
                cur_has_child = true;
                break;
            }
        }
        if (cur_has_child && depth < static_cast<size_t>(SPEC_MAX)) {
            ++st_.pos_offered[depth];
        }
        const int64_t at = len0 + 1 + static_cast<int64_t>(depth);
        const bool    go = consume_argmax(ids[static_cast<size_t>(cur)], at);
        int next_node = -1;
        if (go && cur_has_child) {
            for (int c = cur + 1; c < T; ++c) {
                if (static_cast<int>(plan_.tree.parent[c]) == cur && plan_.input[static_cast<size_t>(c)] == last_tok_) {
                    next_node = c;
                    break;
                }
            }
        }
        if (next_node >= 0) {
            ++kept;
            ++st_.kept[si];
            if (depth < static_cast<size_t>(SPEC_MAX)) {
                ++st_.pos_kept[depth];
            }
            kept_nodes[n_kept_nodes++] = next_node;
            s_.live->push_back(plan_.input[static_cast<size_t>(next_node)]);
            cur = next_node;
            ++depth;
        } else {
            break;
        }
    }

    const size_t k_chain = static_cast<size_t>(std::max<int32_t>(1, plan_.chain_k));
    observe_floor_outcome(src_, k_chain, std::min(kept, k_chain));

    const int64_t new_len = len0 + static_cast<int64_t>(n_kept_nodes);
    s_.be->window_keep_tree(s_.seq, kept_nodes, n_kept_nodes, new_len);
    s_.live->resize(static_cast<size_t>(new_len));
    carry_.clear();
    if (n_kept_nodes < T) {
        ++st_.rollbacks;
    }
    if (s_.held) {
        s_.held(*s_.live);
    }
    n_cur_ = (kept >= k_chain) ? std::min<int32_t>(SPEC_MAX - 1, n_cur_ * 2)
                               : std::max<int32_t>(1, static_cast<int32_t>(kept) + 1);
}

zero_tax_tree_plan build_zero_tax_tree(int32_t pending, uint32_t n_vocab,
                                       const std::vector<int32_t> & primary_tokens,
                                       const std::vector<float> & primary_step_p,
                                       const std::vector<mtp_step_top3> & step_top3,
                                       const zero_tax_tree_cfg & cfg,
                                       int32_t lookup_alt_tok,
                                       float lookup_alt_ev) {
    zero_tax_tree_plan out{};
    const int max_rows = std::min<int>(std::max<int>(cfg.max_rows, 0), 8);
    if (max_rows < 3 || n_vocab == 0 || step_top3.empty()) {
        return out;
    }

    std::vector<int32_t> prim = primary_tokens;
    std::vector<float>   sp   = primary_step_p;

    if (cfg.sunk_rescue && prim.empty()) {
        const mtp_step_top3 & s0 = step_top3[0];
        if (s0.id[0] >= 0 && static_cast<uint32_t>(s0.id[0]) < n_vocab && s0.p[0] >= cfg.min_p) {
            prim.push_back(s0.id[0]);
            sp.push_back(s0.p[0]);
        }
    }
    if (prim.empty() || static_cast<int>(prim.size()) + 2 > max_rows) {
        return out;
    }

    int n_d = static_cast<int>(prim.size());
    if (cfg.sunk_rescue && n_d == 1 && step_top3.size() >= 2 && n_d + 2 < max_rows &&
        step_top3[0].id[0] == prim[0]) {
        const mtp_step_top3 & s1 = step_top3[1];
        const float p0 = !sp.empty() ? sp[0] : step_top3[0].p[0];
        if (s1.id[0] >= 0 && static_cast<uint32_t>(s1.id[0]) < n_vocab &&
            (p0 * s1.p[0]) >= cfg.min_p * 1.15f) {
            prim.push_back(s1.id[0]);
            sp.push_back(s1.p[0]);
            n_d = 2;
        }
    }

    struct branch_cand {
        int8_t  parent;
        int32_t tok;
        float   ev;
    };
    branch_cand cands[10];
    int         n_cands = 0;

    float reach_p = 1.0f;
    for (int s = 0; s < n_d && s < static_cast<int>(step_top3.size()) && s < 3; ++s) {
        const mtp_step_top3 & ts = step_top3[static_cast<size_t>(s)];
        const int32_t prim_tok   = prim[static_cast<size_t>(s)];
        const float   prim_p     = (static_cast<size_t>(s) < sp.size()) ? sp[static_cast<size_t>(s)] : ts.p[0];
        if (s > 0 && step_top3[static_cast<size_t>(s - 1)].id[0] != prim[static_cast<size_t>(s - 1)]) {
            break;
        }
        if (prim_p < cfg.uncert_max) {
            for (int j = 0; j < 3; ++j) {
                const int32_t cid = ts.id[j];
                if (cid < 0 || static_cast<uint32_t>(cid) >= n_vocab || cid == prim_tok) {
                    continue;
                }
                const float cev = reach_p * ts.p[j];
                if (cev >= cfg.min_p && n_cands < 10) {
                    cands[n_cands++] = {static_cast<int8_t>(s), cid, cev};
                }
            }
            if (s == 0 && lookup_alt_tok >= 0 && static_cast<uint32_t>(lookup_alt_tok) < n_vocab &&
                lookup_alt_tok != prim_tok && lookup_alt_ev > 0.0f) {
                bool dup = false;
                for (int q = 0; q < n_cands; ++q) {
                    if (cands[q].parent == 0 && cands[q].tok == lookup_alt_tok) {
                        cands[q].ev = std::min(0.95f, cands[q].ev + 0.12f);
                        dup = true;
                        break;
                    }
                }
                if (!dup && lookup_alt_ev >= cfg.min_p && n_cands < 10) {
                    cands[n_cands++] = {0, lookup_alt_tok, lookup_alt_ev};
                }
            }
        }
        reach_p *= prim_p;
    }

    if (n_cands == 0) {
        return out;
    }
    for (int i = 0; i < n_cands; ++i) {
        for (int j = i + 1; j < n_cands; ++j) {
            if (cands[j].ev > cands[i].ev) {
                std::swap(cands[i], cands[j]);
            }
        }
    }

    int32_t t_toks[8];
    int8_t  t_par[8];
    t_toks[0] = pending;
    t_par[0]  = -1;
    for (int i = 0; i < n_d; ++i) {
        t_toks[1 + i] = prim[static_cast<size_t>(i)];
        t_par[1 + i]  = static_cast<int8_t>(i);
    }
    int T_tree = 1 + n_d;
    const int max_extra = std::min<int>(std::max<int>(cfg.max_extra, 0), max_rows - T_tree);
    for (int i = 0; i < n_cands && (T_tree - (1 + n_d)) < max_extra; ++i) {
        t_toks[T_tree] = cands[i].tok;
        t_par[T_tree]  = cands[i].parent;
        ++T_tree;
    }
    if (T_tree <= 1 + n_d) {
        return out;
    }

    out.input.assign(t_toks, t_toks + T_tree);
    out.tree    = make_tree_topo8(t_par, T_tree);
    out.chain_k = n_d;
    return out;
}

tree_verify_result verify_tree_greedy(const std::vector<int32_t> & tree_input,
                                      const tree_topo8 & topo,
                                      const std::vector<int32_t> & argmax_ids) {
    tree_verify_result res{};
    const int T = static_cast<int>(tree_input.size());
    if (!topo.active() || topo.n != T || static_cast<int>(argmax_ids.size()) != T) {
        return res;
    }
    int cur = 0;
    res.kept_nodes.push_back(0);
    for (;;) {
        const int32_t tok = argmax_ids[static_cast<size_t>(cur)];
        res.emitted_tokens.push_back(tok);
        int next_node = -1;
        for (int c = cur + 1; c < T; ++c) {
            if (static_cast<int>(topo.parent[c]) == cur && tree_input[static_cast<size_t>(c)] == tok) {
                next_node = c;
                break;
            }
        }
        if (next_node < 0) {
            break;
        }
        if (next_node != cur + 1) {
            res.on_primary = false;
        }
        res.kept_nodes.push_back(next_node);
        ++res.kept_drafts;
        cur = next_node;
    }
    return res;
}

void spec_decoder::finish_top(const std::vector<top_logit> & t) {
    const size_t K = (size_t) s_.smp->top_need();
    if (K == 0 || t.size() % K != 0) {
        throw error(strf("the backend gave %zu top-list entries for lists of %zu", t.size(), K));
    }
    finish_known(t.size() / K, "top lists", [&](size_t r, int64_t at) { return consume_top(t.data() + r * K, at); });
}

int32_t spec_decoder::bounded_lockout_tokens() const {
    return std::max<int32_t>(1, std::min<int32_t>(kMtpLockoutProbe, dp_.lockout_probe));
}

void spec_decoder::observe_floor_outcome(draft_source src, size_t offered, size_t kept) {
    if (dp_.draft_floor <= 0.0f || offered == 0) {
        return;
    }
    if (src != draft_source::mtp && src != draft_source::trained) {
        // Prompt-lookup round while model drafter is cooling down still advances target tokens.
        if (mtp_locked_out_ && mtp_cooldown_tokens_ > 0) {
            const int32_t emitted = static_cast<int32_t>(kept + 1u);
            const int32_t dec     = std::min<int32_t>(mtp_cooldown_tokens_, emitted);
            mtp_cooldown_tokens_ -= dec;
            st_.cooldown_tokens  += static_cast<uint64_t>(dec);
        }
        return;
    }
    const double round_acc = static_cast<double>(kept) / static_cast<double>(offered);
    if (mtp_in_probe_) {
        mtp_in_probe_ = false;
        if (round_acc >= static_cast<double>(dp_.draft_floor)) {
            mtp_locked_out_      = false;
            mtp_cooldown_tokens_ = 0;
            ++st_.lockout_recoveries;
            floor_offered_ = offered;
            floor_kept_    = kept;
        } else {
            mtp_locked_out_      = true;
            mtp_cooldown_tokens_ = bounded_lockout_tokens();
            floor_offered_       = 0;
            floor_kept_          = 0;
        }
        return;
    }
    floor_offered_ += offered;
    floor_kept_    += kept;
    if (floor_offered_ >= 2u) {
        const double acc = static_cast<double>(floor_kept_) / static_cast<double>(floor_offered_);
        if (acc < static_cast<double>(dp_.draft_floor)) {
            mtp_locked_out_      = true;
            mtp_cooldown_tokens_ = bounded_lockout_tokens();
            ++st_.lockout_entries;
            floor_offered_ = 0;
            floor_kept_    = 0;
        } else if (floor_offered_ >= 16u) {
            // Keep rolling window responsive to regime shifts.
            floor_offered_ /= 2u;
            floor_kept_    /= 2u;
        }
    }
}

void spec_decoder::note_append(size_t T, double ms) {
    if (T >= 1 && T <= (size_t) SPEC_MAX) {
        double & a = append_ms_[T];
        a          = a > 0.0 ? 0.8 * a + 0.2 * ms : ms;
    }
}

// How many MTP drafts a round offers, of the n it may: a draft at position i (counted from 0) pays when the verify
// keeps it often enough. Kept, it saves a step (s, the time of an append of one input); offered, it costs a draft step
// (d) and what one more input adds to the verify step (m); not kept, the round's accepted inputs are appended again.
// So position i pays while its rate a_i of being kept, once reached, is at least (m + d + s) / (2 s). Before two
// append sizes are timed the bar is 0.75. Every 16th round probes one position past the bar. Written tokens do not
// depend on it.
int32_t spec_decoder::mtp_len(int32_t n) const {
    if (n <= 0) {
        return 0;
    }
    double s = 0.0, m = -1.0;
    size_t t_lo = 0, t_hi = 0;
    for (size_t T = 1; T <= (size_t) SPEC_MAX; ++T) {
        if (append_ms_[T] > 0.0) {
            t_lo = t_lo == 0 ? T : t_lo;
            t_hi = T;
        }
    }
    if (t_lo > 0 && t_hi > t_lo) {
        m = std::max(0.0, (append_ms_[t_hi] - append_ms_[t_lo]) / (double) (t_hi - t_lo));
        s = append_ms_[t_lo] - m * (double) (t_lo - 1);
    }
    double bar = 0.75;
    if (m >= 0.0 && s > 0.0) {
        bar = std::min(0.95, std::max(0.5, (m + draft_step_ms_ + s) / (2.0 * s)));
    }
    const bool probe = mtp_rounds_ % static_cast<uint64_t>(kMtpLockoutProbe) ==
                       static_cast<uint64_t>(kMtpLockoutProbe - 1);
    for (int32_t i = 0; i < n && i < SPEC_MAX; ++i) {
        const double a = ((double) mtp_kept_[i] + 4.0) / ((double) mtp_seen_[i] + 5.0);
        if (a < bar) {
            return std::min(n, i + (probe ? 1 : 0));
        }
    }
    return n;
}

append_entry spec_decoder::prepare_batch() {
    const plan &   p = prepare();
    append_entry entry;
    entry.seq = s_.seq;
    auto & in = entry.in;
    in.n      = (int64_t) p.input.size();
    in.tokens = p.input.data();
    in.pos    = first_positions((size_t) in.n);
    auto & ao = entry.opt;
    ao.logits        = p.logits;
    ao.cvec          = s_.cvec;
    ao.ablate        = s_.ablate;
    ao.verify_window = p.verify_window;
    ao.tree          = p.tree;
    rows_.clear();
    ao.logits_out = &rows_;
    return entry;
}

void spec_decoder::finish_batch(double elapsed_ms) {
    st_.verify_ms += elapsed_ms;
    note_append(plan_.input.size(), elapsed_ms);
    finish(rows_);
}

void spec_decoder::round() {
    append_entry entry = prepare_batch();
    auto & ao = entry.opt;
    const bool use_argmax = s_.be->info().fast_greedy_argmax && s_.smp->plain_greedy() && !s_.want_lp && !s_.shape;
    if (use_argmax) {
        ao.logits_out = nullptr;
        ao.argmax_out = &argmax_rows_;
        argmax_rows_.clear();
        const clk::time_point t = clk::now();
        s_.be->append(entry.seq, entry.in, ao);
        const double ms = ms_since(t);
        st_.verify_ms += ms;
        note_append(plan_.input.size(), ms);
        if (plan_.tree.active()) {
            finish_argmax_tree(argmax_rows_);
        } else {
            finish_argmax(argmax_rows_);
        }
        return;
    }
    // A plain draw that reads only the row's top_k best (sampler::top_need) may take each row's top list from the
    // backend instead of the row; the backend gives the rows when it has no lists or a row is not finite.
    const int32_t top_k = s_.smp->top_need();
    // (drafts that carry their distributions q take finish()'s rejection sampling, which reads the rows)
    const bool use_top = top_k > 0 && !s_.want_lp && !s_.shape &&
                         (prop_.tokens.empty() || prop_.q.size() < prop_.tokens.size() * (size_t) n_vocab_);
    if (use_top) {
        ao.top_k   = top_k;
        ao.top_out = &tops_;
    }
    tops_.clear();
    const clk::time_point t = clk::now();
    s_.be->append(entry.seq, entry.in, ao);
    const double ms = ms_since(t);
    if (use_top && !tops_.empty()) {
        st_.verify_ms += ms;
        note_append(plan_.input.size(), ms);
        finish_top(tops_);
        return;
    }
    finish_batch(ms);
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
// with tests/maya-core/test_draft.cpp so that both read a statistic the same way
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
    out << "sampler-test: " << (fails ? "FAIL" : "PASS") << " (" << checks - fails << " of " << checks
        << " checks; speculative sampling keeps the plain draw's distribution, greedy its tokens, and a seed its "
           "answer)\n";
    out.flush();
    return fails;
}

}  // namespace q4
