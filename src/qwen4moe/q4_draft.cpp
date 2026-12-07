// Project Maya - qwen4moe
//
// The decode loop with speculative drafts, the draft sources and the sampler check (q4_draft.h).

#include "q4_draft.h"
#include "q4_model.h"
#include "q4_quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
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
            const float fl = (i < q.n_free) ? 0.0f : (i == 0 && q.p_min_first >= 0.0f ? q.p_min_first : q.p_min);
            if (p_top < fl) {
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
            if (i + 1 < q.n_max && i + 1 >= q.n_free && p_top < q.p_min) {
                break;
            }
        }
        if (rows) {
            return;  // the head gave its rows: the drafts are drawn from q
        }
        out.clear();  // no rows: the point-mass path below
    }
    // the first n_free drafts come whatever their confidence; later steps stop early inside the backend on p < p_min
    q.be->draft_p_free(q.seq, last, q.n_max, q.n_free, q.p_min, out.tokens, p_, q.p_min_first);
    if (out.tokens.size() > (size_t) q.n_max) {
        out.tokens.resize((size_t) q.n_max);
    }
    const bool told = p_.size() >= out.tokens.size();
    float      c    = 1.0f;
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

// --- external drafters: model_drafter and tap_drafter ---------------------------------------------------------------

namespace {

void pick_draft_from_row(const float * row, size_t n_vocab, sampler * q_smp, rng256 * rng, int32_t & tok_out,
                         float & p_out, std::vector<float> * q_dist_append) {
    if (q_smp != nullptr && rng != nullptr) {
        std::vector<std::pair<int32_t, double>> dist;
        q_smp->distribution(row, dist);
        if (dist.empty()) {
            tok_out = 0;
            p_out   = 0.0f;
            return;
        }
        const double u = rng->uniform();
        double       c = 0.0;
        size_t       k = dist.size() - 1;
        for (size_t i = 0; i < dist.size(); ++i) {
            c += dist[i].second;
            if (u < c) {
                k = i;
                break;
            }
        }
        tok_out = dist[k].first;
        p_out   = (float) dist[k].second;
        if (q_dist_append != nullptr) {
            const size_t base = q_dist_append->size();
            q_dist_append->resize(base + n_vocab, 0.0f);
            for (const auto & kv : dist) {
                if (kv.first >= 0 && (size_t) kv.first < n_vocab) {
                    (*q_dist_append)[base + (size_t) kv.first] = (float) kv.second;
                }
            }
        }
        return;
    }
    const size_t         k = std::min<size_t>(10, n_vocab);
    std::vector<int32_t> ord(n_vocab);
    std::iota(ord.begin(), ord.end(), 0);
    std::partial_sort(ord.begin(), ord.begin() + (ptrdiff_t) k, ord.end(), [&](int32_t a, int32_t b) {
        return row[(size_t) a] > row[(size_t) b] || (row[(size_t) a] == row[(size_t) b] && a < b);
    });
    const float mx  = row[(size_t) ord[0]];
    double      sum = 0.0;
    for (size_t j = 0; j < k; ++j) {
        sum += std::exp((double) (row[(size_t) ord[j]] - mx));
    }
    tok_out = ord[0];
    p_out   = (float) (1.0 / sum);
}

void matvec_gguf(const gguf_tensor & w, const float * x, int64_t n_in, float * y, int64_t n_out) {
    const uint64_t     rb = row_bytes(w.type, n_in);
    std::vector<float> row((size_t) n_in);
    for (int64_t r = 0; r < n_out; ++r) {
        dequantize_row(w.type, w.data + (uint64_t) r * rb, row.data(), n_in);
        double acc = 0.0;
        for (int64_t i = 0; i < n_in; ++i) {
            acc += (double) row[(size_t) i] * (double) x[i];
        }
        y[r] = (float) acc;
    }
}

}  // namespace

model_drafter::model_drafter(std::unique_ptr<model> own_model, std::unique_ptr<backend> own_be, std::string label) :
    own_m_(std::move(own_model)), own_be_(std::move(own_be)), be_(own_be_.get()), label_(std::move(label)) {
    if (be_ == nullptr) {
        throw error("model_drafter: null draft backend");
    }
    seq_ = be_->seq_new();
}

model_drafter::model_drafter(backend & borrowed_be, std::string label) : be_(&borrowed_be), label_(std::move(label)) {
    seq_ = be_->seq_new();
}

model_drafter::~model_drafter() {
    drop_rp();
    if (be_ != nullptr && seq_ >= 0) {
        try {
            be_->seq_free(seq_);
        } catch (...) {
        }
    }
}

void model_drafter::drop_rp() {
    if (be_ != nullptr && rp_.id >= 0) {
        try {
            be_->rp_free(rp_.id);
        } catch (...) {
        }
        rp_.id  = -1;
        rp_len_ = 0;
    }
}

void model_drafter::begin(const int32_t *, size_t) {}

void model_drafter::wrote(int32_t) {}

void model_drafter::propose(const draft_query & q, draft_proposal & out) {
    out.clear();
    if (be_ == nullptr || seq_ < 0 || q.hist == nullptr || q.n_hist == 0 || q.n_max <= 0) {
        return;
    }
    const int64_t n_ctx = be_->info().n_ctx;
    if ((int64_t) q.n_hist >= n_ctx) {
        return;
    }
    size_t lcp = 0;
    while (lcp < synced_.size() && lcp < q.n_hist && synced_[lcp] == q.hist[lcp]) {
        ++lcp;
    }
    if (lcp < synced_.size()) {
        if (rp_.id >= 0 && rp_len_ > 0 && (size_t) rp_len_ <= lcp && (size_t) rp_len_ <= q.n_hist) {
            be_->seq_restore(seq_, rp_.id);
            synced_.resize((size_t) rp_len_);
        } else {
            drop_rp();
            be_->seq_clear(seq_);
            synced_.clear();
        }
    }
    if (synced_.size() == q.n_hist) {
        if (rp_.id >= 0 && rp_len_ > 0 && (size_t) rp_len_ < q.n_hist) {
            be_->seq_restore(seq_, rp_.id);
            synced_.resize((size_t) rp_len_);
        } else {
            drop_rp();
            be_->seq_clear(seq_);
            synced_.clear();
        }
    }
    const size_t miss = q.n_hist - synced_.size();
    if (miss == 0) {
        return;
    }
    seq_input in;
    in.n      = (int64_t) miss;
    in.tokens = q.hist + synced_.size();
    append_options ao;
    ao.logits     = logits_mode::last;
    ao.logits_out = &logits_;
    be_->append(seq_, in, ao);
    synced_.insert(synced_.end(), q.hist + synced_.size(), q.hist + q.n_hist);
    drop_rp();
    if (!synced_.empty()) {
        rp_     = be_->rp_take(seq_);
        rp_len_ = (int64_t) synced_.size();
    }
    const uint32_t V = be_->info().n_vocab;
    if (logits_.size() < (size_t) V) {
        return;
    }
    float cum = 1.0f;
    for (int32_t i = 0; i < q.n_max; ++i) {
        int32_t tok = -1;
        float   p   = 0.0f;
        pick_draft_from_row(logits_.data(), V, q.q_smp, q.rng, tok, p, q.q_smp ? &out.q : nullptr);
        if (tok < 0 || (uint32_t) tok >= V) {
            break;
        }
        if (i >= q.n_free && p < q.p_min) {
            if (q.q_smp != nullptr && out.q.size() >= (size_t) V) {
                out.q.resize(out.q.size() - (size_t) V);
            }
            break;
        }
        cum *= p;
        out.tokens.push_back(tok);
        out.cum.push_back(cum);
        if (i + 1 < q.n_max && (int64_t) synced_.size() + 1 < n_ctx) {
            seq_input one;
            one.n      = 1;
            one.tokens = &tok;
            be_->append(seq_, one, ao);
            synced_.push_back(tok);
            if (logits_.size() < (size_t) V) {
                break;
            }
        } else {
            break;
        }
    }
}

tap_drafter::tap_drafter(const std::string & path, const model & target_m, backend & target_be) :
    target_be_(&target_be), target_m_(&target_m), label_("dflash") {
    file_    = gguf_model_file::open_file(path);
    n_embd_  = (int64_t) target_m.hp().n_embd;
    n_vocab_ = (int64_t) target_m.hp().n_vocab;
    std::string arch;
    file_->get("general.architecture", arch);
    if (!arch.empty()) {
        label_ = arch;
    }
    if (!file_->get_arr("dflash.target_layers", tap_layers_)) {
        file_->get_arr("drafter.tap_layers", tap_layers_);
    }
    if (tap_layers_.empty()) {
        tap_layers_.push_back((int32_t) target_m.hp().n_layer - 1);
    }
    file_->get("dflash.rms_norm_eps", eps_);
    fc_w_   = file_->tensor("fc.weight");
    fc_b_   = file_->tensor("fc.bias");
    norm_w_ = file_->tensor("norm.weight");
    for (int k = 0; k < SPEC_MAX; ++k) {
        if (const gguf_tensor * h = file_->tensor("head." + std::to_string(k) + ".weight")) {
            heads_.push_back(h);
        } else {
            break;
        }
    }
    if (heads_.empty()) {
        if (const gguf_tensor * o = file_->tensor("output.weight")) {
            heads_.push_back(o);
        } else if (target_m.w().output != nullptr) {
            heads_.push_back(target_m.w().output);
        }
    }
    if (heads_.empty()) {
        throw error("tap_drafter: " + path + " has no output head and target has none");
    }
    const int64_t expect_in = (int64_t) tap_layers_.size() * n_embd_;
    if (fc_w_ != nullptr && (fc_w_->ne[0] != expect_in || fc_w_->ne[1] != n_embd_)) {
        throw error("tap_drafter: fc.weight shape does not match tapped layers x n_embd");
    }
    if (!target_be_->tap_layers(tap_layers_)) {
        throw error("tap_drafter: target backend does not support layer taps");
    }
}

tap_drafter::~tap_drafter() {
    if (target_be_ != nullptr) {
        try {
            target_be_->tap_layers({});
        } catch (...) {
        }
    }
}

void tap_drafter::propose(const draft_query & q, draft_proposal & out) {
    out.clear();
    if (q.be == nullptr || q.seq < 0 || q.n_max <= 0 || heads_.empty()) {
        return;
    }
    if (!q.be->tap_read(q.seq, tapped_) || tapped_.empty()) {
        return;
    }
    const size_t n_taps = tap_layers_.size();
    if (n_taps == 0 || tapped_.size() % (n_taps * (size_t) n_embd_) != 0) {
        return;
    }
    const size_t T_tap = tapped_.size() / (n_taps * (size_t) n_embd_);
    if (T_tap == 0) {
        return;
    }
    h_in_.resize(n_taps * (size_t) n_embd_);
    for (size_t k = 0; k < n_taps; ++k) {
        const size_t off = (k * T_tap + (T_tap - 1)) * (size_t) n_embd_;
        std::copy(tapped_.data() + off, tapped_.data() + off + (size_t) n_embd_, h_in_.data() + k * (size_t) n_embd_);
    }
    h_proj_.resize((size_t) n_embd_);
    if (fc_w_ != nullptr) {
        matvec_gguf(*fc_w_, h_in_.data(), (int64_t) h_in_.size(), h_proj_.data(), n_embd_);
        if (fc_b_ != nullptr && fc_b_->ne[0] == n_embd_) {
            std::vector<float> b((size_t) n_embd_);
            dequantize_row(fc_b_->type, fc_b_->data, b.data(), n_embd_);
            for (int64_t i = 0; i < n_embd_; ++i) {
                h_proj_[(size_t) i] += b[(size_t) i];
            }
        }
    } else {
        std::fill(h_proj_.begin(), h_proj_.end(), 0.0f);
        const float inv = 1.0f / (float) n_taps;
        for (size_t k = 0; k < n_taps; ++k) {
            for (int64_t i = 0; i < n_embd_; ++i) {
                h_proj_[(size_t) i] += h_in_[k * (size_t) n_embd_ + (size_t) i] * inv;
            }
        }
    }
    if (norm_w_ != nullptr && norm_w_->ne[0] == n_embd_) {
        double ss = 0.0;
        for (int64_t i = 0; i < n_embd_; ++i) {
            ss += (double) h_proj_[(size_t) i] * (double) h_proj_[(size_t) i];
        }
        const float        inv = 1.0f / std::sqrt((float) (ss / (double) n_embd_) + eps_);
        std::vector<float> nw((size_t) n_embd_);
        dequantize_row(norm_w_->type, norm_w_->data, nw.data(), n_embd_);
        for (int64_t i = 0; i < n_embd_; ++i) {
            h_proj_[(size_t) i] = h_proj_[(size_t) i] * inv * nw[(size_t) i];
        }
    }
    logits_.resize((size_t) n_vocab_);
    const int32_t n_run = std::min<int32_t>(q.n_max, (int32_t) heads_.size());
    float         cum   = 1.0f;
    for (int32_t k = 0; k < n_run; ++k) {
        const gguf_tensor & hw = *heads_[(size_t) k];
        if (hw.ne[0] != n_embd_ || hw.ne[1] != n_vocab_) {
            break;
        }
        matvec_gguf(hw, h_proj_.data(), n_embd_, logits_.data(), n_vocab_);
        int32_t tok = -1;
        float   p   = 0.0f;
        pick_draft_from_row(logits_.data(), (size_t) n_vocab_, q.q_smp, q.rng, tok, p, q.q_smp ? &out.q : nullptr);
        if (tok < 0 || tok >= n_vocab_) {
            break;
        }
        if (k >= q.n_free && p < q.p_min) {
            if (q.q_smp != nullptr && out.q.size() >= (size_t) n_vocab_) {
                out.q.resize(out.q.size() - (size_t) n_vocab_);
            }
            break;
        }
        cum *= p;
        out.tokens.push_back(tok);
        out.cum.push_back(cum);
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

bool spec_decoder::consume_greedy(int32_t tok, int64_t at) {
    if (tok < 0 || (uint32_t) tok >= n_vocab_) {
        throw error("the model produced a non-finite logit after " + std::to_string(at) + " inputs");
    }
    if (forced_now()) {
        return write_token(nullptr, at, s_.think_end, /*lp_done=*/true);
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
        if (dp_.window > 1) {  // live speculation stats (cumulative kept/offered since request start + interval times)
            const uint64_t r   = st_.rounds_all();
            const uint64_t acc = st_.kept_all();
            const uint64_t off = st_.offered_all();
            buf_ += strf(" draft_rounds=%llu draft_acc=%llu draft_off=%llu draft_ms=%s verify_ms=%s",
                         (unsigned long long) (r - stat_rounds0_), (unsigned long long) acc, (unsigned long long) off,
                         num(st_.draft_ms - stat_draft0_, 3).c_str(), num(st_.verify_ms - stat_verify0_, 3).c_str());
            if (off > 0) {
                buf_ += " drafts=" + num((double) acc / (double) off, 4);
            }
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
    ao.pcie_frac = s_.pcie_frac;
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
    const int32_t want = std::min(std::max(n_cur_, dp_.n_min), dp_.window - 1);
    int32_t       n    = dp_.window > 1 ? (int32_t) std::min<int64_t>(want, room) : 0;
    if (n > 0 && s_.sync_every > 0) {  // the round may hold up to the next multiple, not past it
        const int64_t held = (int64_t) (s_.live->size() - live0_);
        const int64_t next = (held / s_.sync_every + 1) * s_.sync_every;
        const int64_t cap  = next - held - (int64_t) carry_.size() - 1;
        n                  = (int32_t) std::max<int64_t>(0, std::min<int64_t>(n, cap));
    }
    if (n >= 1) {
        const clk::time_point t          = clk::now();
        double                flushed_ms = 0.0;
        draft_query           q;
        q.be     = s_.be;
        q.seq    = s_.seq;
        q.n_max  = n;
        q.n_free = std::min(dp_.n_min, n);
        q.p_min  = dp_.min_p;
        q.q_smp  = q_smp_.get();
        q.rng    = q_smp_ ? &d_rng_ : nullptr;
        for (drafter * d : s_.more) {
            if (d->reads_sequence()) {
                const clk::time_point tf = clk::now();
                flush_carry();
                flushed_ms += ms_since(tf);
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
            // (spec_n_min drafts whatever their worth)
            const int32_t n_mtp = !lk_first && dp_.mtp
                                      ? (dp_.adapt ? std::max(std::min(n, dp_.n_min), mtp_len(n)) : n)
                                      : 0;
            mtp_rounds_ += !lk_first && dp_.mtp ? 1u : 0u;  // (mtp_len's probes count these)
            if (n_mtp > 0) {
                const clk::time_point tf = clk::now();
                flush_carry();  // the head reads the sequence's last hidden state
                flushed_ms += ms_since(tf);
                draft_query qm = q;
                qm.n_max       = n_mtp;
                qm.n_free      = std::min(dp_.n_min, n_mtp);
                // On fast zero-replay GPU verify, step 0 is already computed before its confidence is known; when all
                // experts fit in VRAM, keeping step 0 unconditionally beats discarding it; when experts spill to RAM/SSD,
                // keep step 0 above a softer floor (0.22) so low-confidence drafts do not trigger extra PCIe misses.
                if (qm.n_free == 0 && s_.be->supports_fast_verify() && dp_.adapt && dp_.min_p > 0.15f && n_mtp >= 1) {
                    const auto & bi        = s_.be->info();
                    const bool   high_vram = bi.experts_total <= bi.experts_vram || bi.fast_offload ||
                                             (bi.experts_vram * 4u >= bi.experts_total * 3u);
                    if (high_vram) {
                        qm.n_free = 1;
                        if (dp_.min_p > 0.32f) {
                            qm.p_min = 0.32f;
                        }
                    } else {
                        qm.p_min_first = std::min(dp_.min_p, 0.22f);
                    }
                }
                const clk::time_point tm = clk::now();
                mtp_.propose(qm, prop_);
                // the head's steps: one a draft, and the one whose confidence ended the run short of n_mtp
                const size_t steps = std::min<size_t>((size_t) n_mtp, prop_.tokens.size() + 1);
                const double per   = ms_since(tm) / (double) steps;
                if (per > 0.0) {
                    if (draft_cnt_ == 0 || (draft_cnt_ == 1 && per < 0.55 * draft_step_ms_)) {
                        draft_step_ms_ = per;
                    } else if (draft_cnt_ < 4) {
                        const double w = 1.0 / (double) (draft_cnt_ + 1);
                        draft_step_ms_ = (1.0 - w) * draft_step_ms_ + w * std::min(per, 2.5 * draft_step_ms_);
                    } else {
                        draft_step_ms_ = 0.8 * draft_step_ms_ + 0.2 * std::min(per, 2.5 * draft_step_ms_);
                    }
                    ++draft_cnt_;
                }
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
            if (prop_.cum.size() > (size_t) n) {
                prop_.cum.resize((size_t) n);
            }
            if (prop_.q.size() > (size_t) n * (size_t) n_vocab_) {
                prop_.q.resize((size_t) n * (size_t) n_vocab_);  // (the verify step wants one row per draft)
            }
        }
        st_.draft_ms += std::max(0.0, ms_since(t) - flushed_ms);
    }
    if (!carry_.empty() && carry_.size() + 1 + prop_.tokens.size() > (size_t) SPEC_MAX) {
        flush_carry();  // too many to ride along with this round
    }
    base_ = carry_.size();
    plan_.input = carry_;
    plan_.input.push_back(pending_);
    plan_.input.insert(plan_.input.end(), prop_.tokens.begin(), prop_.tokens.end());
    plan_.spec_verify = false;
    if (prop_.tokens.empty()) {
        plan_.logits        = logits_mode::last;
        plan_.verify_window = false;
    } else {
        plan_.logits = logits_mode::all;
        if (s_.be->supports_fast_verify() && carry_.empty() && plan_.input.size() >= 2 && plan_.input.size() <= 8) {
            plan_.spec_verify   = true;
            plan_.verify_window = false;
            rp_drop();
        } else if (const int32_t vw = s_.be->info().verify_window;
                   vw >= 2 && plan_.input.size() >= 2 && plan_.input.size() <= (size_t) vw) {
            plan_.verify_window = true;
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
    }
    // the sequence keeps the inputs before the last written token: the carry, the pending token and j drafts
    const size_t keep = base_ + 1 + j;
    if (plan_.spec_verify) {
        s_.be->verify_commit(s_.seq, (int32_t) keep);
        if (keep < n_in) {
            s_.live->resize((size_t) len0 + keep);
            ++st_.rollbacks;
        }
        carry_.clear();
    } else if (plan_.verify_window) {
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

void spec_decoder::finish_greedy(const std::vector<int32_t> & toks) {
    const size_t k    = prop_.tokens.size();
    const size_t n_in = plan_.input.size();
    const size_t want = k > 0 ? n_in : 1;
    if (toks.size() != want) {
        throw error(strf("the backend gave %zu greedy tokens for %zu rows", toks.size(), want));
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
        consume_greedy(toks[0], len0 + (int64_t) n_in);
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
        const bool    go  = consume_greedy(toks[base_ + j], at);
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
    if (src_ == draft_source::mtp) {
        for (size_t i = 0; i < k && i <= kept && i < (size_t) SPEC_MAX; ++i) {
            ++mtp_seen_[i];
            mtp_kept_[i] += i < kept ? 1u : 0u;
        }
    }
    const size_t keep = base_ + 1 + j;
    if (plan_.spec_verify) {
        s_.be->verify_commit(s_.seq, (int32_t) keep);
        if (keep < n_in) {
            s_.live->resize((size_t) len0 + keep);
            ++st_.rollbacks;
        }
        carry_.clear();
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

void spec_decoder::note_append(size_t T, double ms) {
    if (T >= 1 && T <= (size_t) SPEC_MAX && ms > 0.0) {
        double &   a = append_ms_[T];
        uint32_t & c = append_cnt_[T];
        if (c == 0 || (c == 1 && ms < 0.70 * a)) {
            a = ms;
        } else if (c < 4) {
            const double w = 1.0 / (double) (c + 1);
            a              = (1.0 - w) * a + w * std::min(ms, 1.8 * a);
        } else {
            a = 0.8 * a + 0.2 * std::min(ms, 1.8 * a);
        }
        ++c;
    }
}

// How many MTP drafts a round offers, of the n it may: picks k in [0..n] that minimizes expected ms/token
// T_round(k) / E_tok(k), using the joint acceptance probability P(0..j all kept) = prod_{i<=j} p_i, actual
// measured verify/draft times, and rollback cost (tiny for fast zero-replay verify, ~1 step otherwise).
// Periodically probes one position past k_best so acceptance improvements (e.g. prose -> code) expand k.
int32_t spec_decoder::mtp_len(int32_t n) const {
    if (n <= 0) {
        return 0;
    }
    const int32_t k_max       = std::min<int32_t>(n, SPEC_MAX - 1);
    const bool    fast_v      = s_.be->supports_fast_verify();
    const auto &  bi          = s_.be->info();
    const bool    high_vram   = bi.experts_total <= bi.experts_vram || bi.fast_offload ||
                                (bi.experts_vram * 4u >= bi.experts_total * 3u);
    const bool    has_offload = !high_vram;
    double        s = 0.0, m = -1.0;
    size_t        t_lo = 0, t_hi = 0, any_t = 0;
    for (size_t T = 1; T <= (size_t) SPEC_MAX; ++T) {
        if (append_cnt_[T] > 0 && any_t == 0) {
            any_t = T;
        }
        if (append_cnt_[T] >= 2) {
            t_lo = t_lo == 0 ? T : t_lo;
            t_hi = T;
        }
    }
    const bool have_slope = t_lo > 0 && t_hi > t_lo;
    if (have_slope) {
        m = std::max(0.0, (append_ms_[t_hi] - append_ms_[t_lo]) / (double) (t_hi - t_lo));
        if (append_cnt_[1] >= 2) {
            s = append_ms_[1];
            if (fast_v && !has_offload) {
                m = std::min(m, 0.30 * s);
            }
        } else {
            if (!has_offload) {
                m = std::min(m, 0.30 * append_ms_[t_lo]);
            }
            s = std::max(0.65 * append_ms_[t_lo], append_ms_[t_lo] - m * (double) (t_lo - 1));
        }
    }
    const double m_frac = fast_v ? (has_offload ? 0.30 : 0.14) : 0.25;
    double       s_eff  = 1.0;
    if (have_slope && s > 0.0) {
        s_eff = s;
    } else if (append_cnt_[1] >= 1) {
        s_eff = append_ms_[1];
    } else if (any_t > 0) {
        s_eff = append_ms_[any_t] / (1.0 + m_frac * (double) (any_t - 1));
    }
    const double m_eff = have_slope ? m : (m_frac * s_eff);
    const double d_eff = (draft_cnt_ > 0 && (have_slope || any_t > 0)) ? draft_step_ms_ : (0.10 * s_eff);

    double     best_mpt = s_eff;
    int32_t    k_best   = 0;
    double     e_tok    = 1.0;
    double     p_joint  = 1.0;
    const bool conf_cut = fast_v && dp_.min_p > 0.0f;
    for (int32_t k = 1; k <= k_max; ++k) {
        const int32_t i     = k - 1;
        const double  p_num = i == 0 ? 3.0 : (i == 1 ? (conf_cut ? 2.5 : 2.0) : (conf_cut ? 2.2 : 1.4));
        const double  p_den = 4.0;
        const double  p_i   = ((double) mtp_kept_[i] + p_num) / ((double) mtp_seen_[i] + p_den);
        p_joint *= p_i;
        e_tok += p_joint;
        const double v_lin   = s_eff + (double) k * m_eff;
        const bool   direct  = have_slope && append_cnt_[(size_t) (k + 1)] >= (fast_v ? (has_offload ? 2u : 4u) : 2u);
        double       v_ms    = direct ? std::max(s_eff, append_ms_[(size_t) (k + 1)]) : v_lin;
        if (fast_v && direct && !has_offload) {
            v_ms = std::min(v_ms, s_eff * (1.0 + 0.35 * (double) k));
        }
        const double rb_ms   = (1.0 - p_joint) * (fast_v ? 0.04 * s_eff : s_eff);
        const double t_round = v_ms + (double) k * d_eff + rb_ms;
        const double mpt     = t_round / e_tok;
        if (mpt < best_mpt) {
            best_mpt = mpt;
            k_best   = k;
        }
    }
    const uint64_t period = k_best == 0 ? 8u : 12u;
    const bool     probe  = (mtp_rounds_ == 3u && k_best == 1) || (mtp_rounds_ % period == (period - 1u));
    if (probe && k_best < k_max) {
        return k_best + 1;
    }
    return k_best;
}

void spec_decoder::round() {
    const plan &   p = prepare();
    seq_input      in;
    in.n      = (int64_t) p.input.size();
    in.tokens = p.input.data();
    in.pos    = first_positions((size_t) in.n);
    append_options ao;
    ao.logits        = p.logits;
    ao.cvec          = s_.cvec;
    ao.ablate        = s_.ablate;
    ao.pcie_frac     = s_.pcie_frac;
    ao.spec_verify   = p.spec_verify;
    ao.verify_window = p.verify_window;
    const bool use_gpu_greedy = s_.smp->pure_greedy() && !s_.want_lp && !s_.shape &&
                                s_.be->supports_greedy_out() && p.input.size() <= 8;
    if (use_gpu_greedy) {
        ao.logits_out = nullptr;
        ao.greedy_out = &greedy_toks_;
        greedy_toks_.clear();
    } else {
        ao.logits_out = &rows_;
        rows_.clear();
    }
    const clk::time_point t = clk::now();
    s_.be->append(s_.seq, in, ao);
    const double ms = ms_since(t);
    st_.verify_ms += ms;
    note_append(p.input.size(), ms);
    if (use_gpu_greedy) {
        finish_greedy(greedy_toks_);
    } else {
        finish(rows_);
    }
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
    out << "sampler-test: " << (fails ? "FAIL" : "PASS") << " (" << checks - fails << " of " << checks
        << " checks; speculative sampling keeps the plain draw's distribution, greedy its tokens, and a seed its "
           "answer)\n";
    out.flush();
    return fails;
}

}  // namespace q4
