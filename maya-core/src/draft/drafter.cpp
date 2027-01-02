// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/drafter.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace maya::draft {
namespace {

uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

bool valid_family(uint32_t f) { return f >= mtp && f <= dflash2; }

constexpr size_t   kMaxLookupHistory  = 4096u;
constexpr uint32_t kMinSuffixMatchLen = 2u;
constexpr uint32_t kMaxSuffixMatchLen = 16u;

}  // namespace

// V1 q4_draft.cpp:544,778-779,1353 dynamic MTP + Lookup trust-rate selection helpers.
// Laplace-smoothed acceptance rate prevents early 0/0 or 1/1 oscillation.
double source_accept_rate(uint64_t kept, uint64_t offered) {
    return (static_cast<double>(kept) + 1.0) / (static_cast<double>(offered) + 2.0);
}

// V1 q4_draft.cpp:1353: suffix-copy lookup activates on greedy multi-token windows (window > 1 && temperature <= 0).
bool lookup_enabled_for_window(uint32_t window, float temperature) {
    return window > 1u && std::isfinite(temperature) && temperature <= 0.0f;
}

// V1 q4_draft.cpp:778-779: prefer suffix-copy lookup over MTP when lookup has a proposal and either
// lookup_trust is forced, MTP is disabled, or lookup's running acceptance rate >= MTP's rate.
bool choose_lookup_first(bool have_lk, bool lookup_trust, bool mtp_enabled,
                         uint64_t lk_kept, uint64_t lk_offered,
                         uint64_t mtp_kept, uint64_t mtp_offered) {
    if (!have_lk) return false;
    return lookup_trust || !mtp_enabled ||
           source_accept_rate(lk_kept, lk_offered) >= source_accept_rate(mtp_kept, mtp_offered);
}

const char *family_name(family f) {
    switch (f) {
    case mtp:
        return "mtp";
    case lookup:
        return "lookup";
    case dfly2:
        return "dfly2";
    case dspark:
        return "dspark";
    case dflash2:
        return "dflash2";
    }
    return "unknown";
}

std::string check_config(const config &cfg) {
    if (!valid_family(cfg.family)) return "unknown drafter family";
    if (cfg.max_drafts == 0 || cfg.max_drafts > 32) return "max_drafts out of range";
    if (cfg.vocab == 0) return "vocab must be positive";
    if (cfg.n_embd == 0 || cfg.n_embd > 8192) return "n_embd out of range";
    if (cfg.n_layer == 0) return "n_layer must be positive";
    if (!(cfg.temperature >= 0.0f) || !std::isfinite(cfg.temperature)) return "temperature must be finite and >= 0";
    const bool needs_taps = cfg.family == dfly2 || cfg.family == dflash2;
    if (needs_taps && (cfg.n_taps == 0 || !cfg.tap_layers)) return "family needs hidden tap layers";
    if (cfg.n_taps > cfg.n_layer || cfg.n_taps > 64) return "too many tap layers";
    if (cfg.n_taps > 0 && !cfg.tap_layers) return "tap_layers is null";
    std::unordered_set<uint32_t> seen;
    for (uint32_t i = 0; i < cfg.n_taps; ++i) {
        const uint32_t layer = cfg.tap_layers[i];
        if (layer >= cfg.n_layer) return "tap layer out of range";
        if (!seen.insert(layer).second) return "duplicate tap layer";
    }
    return {};
}

struct Drafter::impl {
    config cfg{};
    std::vector<uint32_t> taps;
    std::vector<uint8_t> has_tap;
    std::vector<float> tap_values;
    std::vector<uint32_t> history;
    bool began = false;
    bool base_token_observed = false;
    uint32_t base_token = 0;
    uint32_t position = 0;
    bool has_position = false;
    bool has_token = false;
    uint32_t last_token = 0;
    family last_prop_source = mtp;
    uint64_t lk_kept = 0;
    uint64_t lk_offered = 0;
    uint64_t mtp_kept = 0;
    uint64_t mtp_offered = 0;
    metrics m{};

    void append_history(uint32_t tok) {
        if (tok >= cfg.vocab) return;
        history.push_back(tok);
        if (history.size() > kMaxLookupHistory) {
            const size_t drop = history.size() - kMaxLookupHistory;
            history.erase(history.begin(), history.begin() + static_cast<std::ptrdiff_t>(drop));
        }
    }

    // Finds the longest suffix match (>= 2 tokens, preferring most recent on tie) in history
    // and copies up to k continuation tokens into out. Returns number of tokens copied.
    uint32_t find_suffix_match(uint32_t k, uint32_t * out) const {
        const size_t n = history.size();
        if (k == 0 || n < static_cast<size_t>(kMinSuffixMatchLen) + 1u) return 0u;
        const size_t max_len = std::min<size_t>(static_cast<size_t>(kMaxSuffixMatchLen), n - 1u);
        size_t best_len = 0u;
        size_t best_end = 0u;
        // Scan backwards from the most recent valid match end position (< n - 1 so >= 1 continuation token exists).
        for (size_t end = n - 1u; end >= static_cast<size_t>(kMinSuffixMatchLen); --end) {
            const size_t lim = std::min<size_t>(max_len, end);
            size_t len = 0u;
            while (len < lim && history[end - 1u - len] == history[n - 1u - len]) {
                ++len;
            }
            if (len >= static_cast<size_t>(kMinSuffixMatchLen) && len > best_len) {
                best_len = len;
                best_end = end;
                if (best_len == max_len) break;
            }
        }
        if (best_len == 0u || best_end >= n) return 0u;
        const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(k), n - best_end));
        for (uint32_t i = 0; i < avail; ++i) {
            out[i] = history[best_end + i];
        }
        return avail;
    }

    bool is_tapped(uint32_t layer) const {
        return std::find(taps.begin(), taps.end(), layer) != taps.end();
    }

    bool evidence() const {
        if (!began) return false;
        if (cfg.family == dfly2 || cfg.family == dflash2) {
            for (uint32_t l : taps) {
                if (has_tap[l]) return true;
            }
            return false;
        }
        if (has_token) return true;
        for (uint32_t l : taps) {
            if (has_tap[l]) return true;
        }
        return false;
    }

    uint64_t base_hash() const {
        uint64_t h = 0xcbf29ce484222325ull;
        auto feed = [&](uint64_t v) {
            h ^= mix64(v + h);
            h *= 0x100000001b3ull;
        };
        feed(cfg.family);
        feed(cfg.vocab);
        feed(cfg.seed);
        feed(base_token);
        feed(position);
        if (has_token) feed(static_cast<uint64_t>(last_token) + 0x100000000ull);
        if (cfg.temperature > 0.0f) feed(static_cast<uint64_t>(cfg.temperature * 1000.0f) + 77ull);
        for (uint32_t l : taps) {
            feed(l + 0x55ull);
            if (!has_tap[l]) {
                feed(0xdeadbeefull);
                continue;
            }
            const float * row = tap_values.data() + static_cast<size_t>(l) * cfg.n_embd;
            for (uint32_t i = 0; i < cfg.n_embd; ++i) {
                const int32_t q = static_cast<int32_t>(std::lrint(static_cast<double>(row[i]) * 1024.0));
                feed(static_cast<uint64_t>(static_cast<uint32_t>(q)) + (static_cast<uint64_t>(i) << 32));
            }
        }
        return h;
    }

    uint32_t next_token(uint64_t h, uint32_t step, uint32_t used_mask_unused) const {
        (void) used_mask_unused;
        uint64_t x = mix64(h ^ (static_cast<uint64_t>(step + 1) * 0x9e3779b97f4a7c15ull));
        if (cfg.temperature > 0.0f) x = mix64(x ^ (static_cast<uint64_t>(cfg.seed) << 17));
        return static_cast<uint32_t>(x % cfg.vocab);
    }

    float confidence_for(uint32_t step) const {
        double c = 0.9;
        switch (cfg.family) {
        case dfly2:
            c = 0.9 * std::pow(0.8, step);
            break;
        case dspark:
            c = 0.95 / (step + 1.0);
            break;
        case dflash2:
            c = 0.85 * std::pow(0.75, step);
            break;
        case mtp:
            c = 0.8 * std::pow(0.7, step);
            break;
        case lookup:
            c = 0.7 * std::pow(0.6, step);
            break;
        default:
            break;
        }
        c = std::max(0.0, std::min(1.0, c));
        return static_cast<float>(c);
    }
};

Drafter::Drafter(config cfg) : p_(new impl) {
    const std::string err = check_config(cfg);
    if (!err.empty()) throw std::invalid_argument("drafter: " + err);
    p_->cfg = cfg;
    if (cfg.n_taps > 0) p_->taps.assign(cfg.tap_layers, cfg.tap_layers + cfg.n_taps);
    p_->has_tap.assign(cfg.n_layer, 0);
    p_->tap_values.assign(static_cast<size_t>(cfg.n_layer) * cfg.n_embd, 0.0f);
}

Drafter::~Drafter() = default;

void Drafter::begin(uint32_t base_token, uint32_t position) {
    if (base_token >= p_->cfg.vocab) throw std::invalid_argument("drafter: base token out of range");
    if (p_->has_position && position < p_->position) {
        p_->history.clear();
    }
    p_->began = true;
    p_->base_token_observed = false;
    p_->base_token = base_token;
    p_->position = position;
    p_->has_position = true;
    p_->has_token = false;
    p_->last_token = 0;
    std::fill(p_->has_tap.begin(), p_->has_tap.end(), uint8_t{0});
    if (p_->history.empty() || p_->history.back() != base_token) {
        p_->append_history(base_token);
    }
}

void Drafter::observe_layer(uint32_t layer, const float * hidden) {
    if (layer >= p_->cfg.n_layer) throw std::invalid_argument("drafter: layer out of range");
    if (!hidden) throw std::invalid_argument("drafter: null hidden row");
    if (!p_->is_tapped(layer)) return;
    std::memcpy(p_->tap_values.data() + static_cast<size_t>(layer) * p_->cfg.n_embd, hidden,
                static_cast<size_t>(p_->cfg.n_embd) * sizeof(float));
    p_->has_tap[layer] = 1;
}

void Drafter::observe_token(uint32_t token) {
    if (token >= p_->cfg.vocab) throw std::invalid_argument("drafter: token out of range");
    p_->has_token = true;
    p_->last_token = token;
    if (p_->began && !p_->base_token_observed && token == p_->base_token &&
        !p_->history.empty() && p_->history.back() == token) {
        p_->base_token_observed = true;
        return;
    }
    p_->base_token_observed = true;
    p_->append_history(token);
}

void Drafter::reset() {
    p_->began = false;
    p_->base_token_observed = false;
    p_->has_position = false;
    p_->has_token = false;
    p_->history.clear();
    p_->lk_kept = 0;
    p_->lk_offered = 0;
    p_->mtp_kept = 0;
    p_->mtp_offered = 0;
    std::fill(p_->has_tap.begin(), p_->has_tap.end(), uint8_t{0});
    ++p_->m.resets;
}

uint32_t Drafter::propose(uint32_t k, uint32_t * tokens, float * confidence) {
    if (k > p_->cfg.max_drafts) throw std::invalid_argument("drafter: requested more than max_drafts");
    if (k == 0) return 0;
    if (!tokens || !confidence) throw std::invalid_argument("drafter: null proposal buffer");
    if (!p_->evidence()) return 0;
    ++p_->m.proposer_calls;

    const family fam = static_cast<family>(p_->cfg.family);
    const bool lk_win_ok = lookup_enabled_for_window(p_->cfg.max_drafts + 1u, p_->cfg.temperature);
    if (fam == lookup || (fam == mtp && lk_win_ok)) {
        uint32_t lk_buf[32] = {};
        const uint32_t lk_n = p_->find_suffix_match(k, lk_buf);
        const bool have_lk  = lk_n > 0u;
        const bool use_lk   = (fam == lookup)
                                  ? have_lk
                                  : choose_lookup_first(have_lk, /*lookup_trust=*/false, /*mtp_enabled=*/true,
                                                        p_->lk_kept, p_->lk_offered, p_->mtp_kept, p_->mtp_offered);
        if (use_lk) {
            for (uint32_t i = 0; i < lk_n; ++i) {
                tokens[i] = lk_buf[i];
                confidence[i] = p_->confidence_for(i);
            }
            p_->last_prop_source = lookup;
            p_->m.proposed += lk_n;
            return lk_n;
        }
    }

    p_->last_prop_source = fam;
    const uint64_t h = p_->base_hash();
    uint32_t produced = 0;
    uint32_t guard = 0;
    const uint32_t max_guard = std::min<uint32_t>(p_->cfg.vocab, 1024u);
    while (produced < k && guard < max_guard) {
        const uint32_t tok = p_->next_token(h + guard * 0x1000003ull, produced + guard, 0);
        bool duplicate = false;
        for (uint32_t j = 0; j < produced; ++j) {
            if (tokens[j] == tok) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            ++guard;
            continue;
        }
        tokens[produced] = tok;
        confidence[produced] = p_->confidence_for(produced);
        ++produced;
    }
    p_->m.proposed += produced;
    return produced;
}

uint32_t Drafter::verify(const uint32_t * drafts, uint32_t n, const int32_t * model_argmax,
                         uint32_t * accepted_count, uint32_t * emitted, uint32_t emitted_capacity) {
    if (!accepted_count || !emitted || !model_argmax)
        throw std::invalid_argument("drafter: null verify buffer");
    if (n > 0 && !drafts) throw std::invalid_argument("drafter: null draft list");
    if (n > p_->cfg.max_drafts) throw std::invalid_argument("drafter: too many drafts to verify");
    if (emitted_capacity < n + 1) throw std::invalid_argument("drafter: emitted buffer too small");
    uint32_t accepted = 0, out = 0;
    bool mismatch = false;
    for (uint32_t i = 0; i < n; ++i) {
        if (model_argmax[i] < 0) {
            mismatch = true;
            break;
        }
        if (drafts[i] >= p_->cfg.vocab) {
            mismatch = true;
            break;
        }
        if (model_argmax[i] == static_cast<int32_t>(drafts[i])) {
            emitted[out++] = drafts[i];
            ++accepted;
        } else {
            emitted[out++] = static_cast<uint32_t>(model_argmax[i]);
            mismatch = true;
            break;
        }
    }
    if (!mismatch && model_argmax[n] >= 0) {
        emitted[out++] = static_cast<uint32_t>(model_argmax[n]);
        ++p_->m.bonus_emitted;
    }
    if (n > 0u) {
        if (p_->last_prop_source == lookup) {
            p_->lk_kept += accepted;
            p_->lk_offered += n;
        } else if (p_->last_prop_source == mtp) {
            p_->mtp_kept += accepted;
            p_->mtp_offered += n;
        }
    }
    for (uint32_t i = 0; i < out; ++i) {
        p_->append_history(emitted[i]);
    }
    p_->m.accepted += accepted;
    if (n > accepted) p_->m.rejected += n - accepted;
    (void) mismatch;
    *accepted_count = accepted;
    return out;
}

metrics Drafter::stats() const { return p_->m; }
bool Drafter::has_evidence() const { return p_->evidence(); }
family Drafter::drafter_family() const { return static_cast<family>(p_->cfg.family); }

}  // namespace maya::draft
