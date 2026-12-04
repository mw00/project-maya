// Project Maya - qwen4moe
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
    // the first n_free drafts come whatever their confidence: the head is then asked without a floor and the
    // floor is applied here, from its confidences
    const bool own_floor = q.n_free > 0;
    q.be->draft_p(q.seq, last, q.n_max, own_floor ? 0.0f : q.p_min, out.tokens, p_);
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
        if (told) {
            c *= std::min(1.0f, std::max(0.0f, p_[i]));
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
    n_cur_      = std::min<int32_t>(2, dp_.window - 1);
    think_open_ = s_.think_end >= 0;
    rp_.id      = -1;
    live0_      = s_.live->size();
    if (dp_.window > 1) {
        hist_.assign(s_.prompt, s_.prompt + s_.n_prompt);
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
            return;
        }
    }
}

// One decode step on one row: the token (forced or sampled), its lines, and whether the request goes on. `at` is
// the number of inputs the row follows (for the message of a row that is not finite).
bool spec_decoder::consume(const float * row, int64_t at) {
    for (uint32_t i = 0; i < n_vocab_; ++i) {
        if (!std::isfinite(row[i])) {
            throw error(strf("non-finite logits (NaN or infinity) at position %lld: the conversation's state was "
                             "dropped", (long long) at));
        }
    }
    int32_t tok    = -1;
    bool    forced = false;
    if (think_open_ && ((s_.think_budget >= 0 && n_gen_ >= s_.think_budget) || (s_.wrap && s_.wrap()))) {
        tok    = s_.think_end;  // the budget is spent, or WRAP: close the reasoning now (PROTOCOL.md 6.2)
        forced = true;
    } else {
        const float * r = s_.shape ? s_.shape(row) : row;
        tok             = s_.smp->sample(r, s_.want_lp ? &lp_ : nullptr);
        if (tok < 0) {
            throw error("every token is banned (logit_bias): nothing can be written");
        }
    }
    if (forced && s_.want_lp) {
        s_.smp->logprobs(row, tok, lp_);
    }
    s_.smp->accept(tok);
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
        if (dp_.window > 1) {  // the drafting of the interval since the last STAT
            const uint64_t r = st_.rounds_all();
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
    const clk::time_point t = clk::now();
    s_.be->append(s_.seq, in, ao);
    st_.verify_ms += ms_since(t);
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
    const int32_t want = std::min(std::max(n_cur_, dp_.n_min), dp_.window - 1);
    int32_t       n    = dp_.window > 1 ? (int32_t) std::min<int64_t>(want, room) : 0;
    if (n > 0 && s_.sync_every > 0) {  // the round may hold up to the next multiple, not past it
        const int64_t held = (int64_t) (s_.live->size() - live0_);
        const int64_t next = (held / s_.sync_every + 1) * s_.sync_every;
        const int64_t cap  = next - held - (int64_t) carry_.size() - 1;
        n                  = (int32_t) std::max<int64_t>(0, std::min<int64_t>(n, cap));
    }
    if (n >= 1) {
        const clk::time_point t = clk::now();
        draft_query           q;
        q.be     = s_.be;
        q.seq    = s_.seq;
        q.n_max  = n;
        q.n_free = std::min(dp_.n_min, n);
        q.p_min  = dp_.min_p;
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
            bool have_lk = false;
            if (lookup_) {
                draft_query ql = q;
                if (dp_.lookup_trust) {
                    ql.n_free = n;
                    ql.p_min  = 0.0f;
                }
                lookup_->propose(ql, lk_);
                cut(lk_, dp_.lookup_trust);
                have_lk = !lk_.tokens.empty();
            }
            const bool lk_first = have_lk && (dp_.lookup_trust || !dp_.mtp ||
                                              rate(draft_source::lookup) >= rate(draft_source::mtp));
            if (!lk_first && dp_.mtp) {
                flush_carry();  // the head reads the sequence's last hidden state
                mtp_.propose(q, prop_);
                cut(prop_, false);
                if (!prop_.tokens.empty()) {
                    src_ = draft_source::mtp;
                }
            }
            if (src_ == draft_source::none && have_lk) {
                std::swap(prop_, lk_);
                src_ = draft_source::lookup;
            }
        }
        if (prop_.tokens.size() > (size_t) n) {
            prop_.tokens.resize((size_t) n);
        }
        st_.draft_ms += ms_since(t);
    }
    if (!carry_.empty() && carry_.size() + 1 + prop_.tokens.size() > (size_t) SPEC_MAX) {
        flush_carry();  // too many to ride along with this round
    }
    base_ = carry_.size();
    plan_.input = carry_;
    plan_.input.push_back(pending_);
    plan_.input.insert(plan_.input.end(), prop_.tokens.begin(), prop_.tokens.end());
    if (prop_.tokens.empty()) {
        plan_.logits = logits_mode::last;
    } else {
        plan_.logits = logits_mode::all;
        if (rp_.id < 0 || rp_.pos != (int64_t) s_.live->size()) {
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
        return;
    }
    const int si = (int) src_;
    st_.offered[si] += k;
    ++st_.rounds[si];
    for (size_t i = 0; i < k && i < (size_t) SPEC_MAX; ++i) {
        ++st_.pos_offered[i];
    }
    // row base_ + j follows the pending token and j drafts
    size_t j = 0, kept = 0;
    for (;;) {
        const bool go  = consume(rows.data() + (base_ + j) * (size_t) n_vocab_, len0 + (int64_t) (base_ + 1 + j));
        const bool hit = j < k && last_tok_ == prop_.tokens[j];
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
    if (keep < n_in) {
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

void spec_decoder::round() {
    const plan &   p = prepare();
    seq_input      in;
    in.n      = (int64_t) p.input.size();
    in.tokens = p.input.data();
    append_options ao;
    ao.logits     = p.logits;
    ao.logits_out = &rows_;
    ao.cvec       = s_.cvec;
    ao.ablate     = s_.ablate;
    rows_.clear();
    const clk::time_point t = clk::now();
    s_.be->append(s_.seq, in, ao);
    st_.verify_ms += ms_since(t);
    finish(rows_);
}

void spec_decoder::settle() {
    flush_carry();
    rp_drop();
}

// --- the sampler check -------------------------------------------------------------------------------------------------

namespace {

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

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

  private:
    backend_info                      info_;
    float                             sharp_;
    uint64_t                          salt_;
    int                               wrong_every_;
    uint64_t                          drafts_ = 0;
    std::vector<std::vector<int32_t>> seqs_;
    std::vector<size_t>               rps_;
};

// the upper tail of a chi-square statistic as a normal deviate (Wilson and Hilferty)
double chi2_z(double chi2, double df) {
    if (df <= 0.0) {
        return 0.0;
    }
    const double a = 2.0 / (9.0 * df);
    return (std::cbrt(chi2 / df) - (1.0 - a)) / std::sqrt(a);
}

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
    ds.draft.lookup = window > 1;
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

    // a seed with drafting on: the same tokens as without drafts, at every window, whatever the drafts were
    for (size_t si = 0; si < sets.size(); ++si) {
        const uint64_t             sd    = mix64(seed * 131 + si);
        const std::vector<int32_t> plain = toy_decode(sets[si].sp, sd, 1, 0, 160, seed, nullptr);
        bool                       same  = plain.size() == 160;
        uint64_t                   kept = 0, offered = 0;
        for (int window : {2, 3, 4, 8, 16}) {
            for (int wrong : {0, 3, 1}) {
                draft_stats                st;
                const std::vector<int32_t> got = toy_decode(sets[si].sp, sd, window, wrong, 160, seed, &st);
                same = same && got == plain;
                kept += st.kept_all();
                offered += st.offered_all();
            }
        }
        report(same && offered > 0 && kept > 0 && kept < offered,
               strf("%s seed=%llu: 160 tokens are the same without drafts and with them at windows 2, 3, 4, 8, 16 "
                    "(%llu of %llu drafts kept)", sets[si].name, (unsigned long long) sd, (unsigned long long) kept,
                    (unsigned long long) offered));
    }
    // ... and the distribution over many seeded requests: the first token after a draft round, drafts on against off
    {
        sampling_params sp;
        sp.temperature = 1.0f;
        constexpr int   N = 4000;
        std::map<int32_t, int> a, b;
        bool same = true;
        for (int i = 0; i < N; ++i) {
            const std::vector<int32_t> x = toy_decode(sp, mix64(seed + 7919ull * (uint64_t) i), 1, 0, 3, seed, nullptr);
            const std::vector<int32_t> y = toy_decode(sp, mix64(seed + 7919ull * (uint64_t) i), 8, 2, 3, seed, nullptr);
            same = same && x == y;
            ++a[x.back()];
            ++b[y.back()];
        }
        report(same && a == b && a.size() > 1,
               strf("%d seeds: the third token's counts are the same with drafts and without (%zu different tokens)",
                    N, a.size()));
    }
    out << "sampler-test: " << (fails ? "FAIL" : "PASS") << " (" << checks - fails << " of " << checks
        << " checks; speculative sampling keeps the plain draw's distribution, and a seed its tokens)\n";
    out.flush();
    return fails;
}

}  // namespace q4
