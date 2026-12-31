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

}  // namespace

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
    bool began = false;
    uint32_t base_token = 0;
    uint32_t position = 0;
    bool has_token = false;
    uint32_t last_token = 0;
    metrics m{};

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
    p_->began = true;
    p_->base_token = base_token;
    p_->position = position;
    p_->has_token = false;
    p_->last_token = 0;
    std::fill(p_->has_tap.begin(), p_->has_tap.end(), 0);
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
}

void Drafter::reset() {
    p_->began = false;
    p_->has_token = false;
    std::fill(p_->has_tap.begin(), p_->has_tap.end(), 0);
    ++p_->m.resets;
}

uint32_t Drafter::propose(uint32_t k, uint32_t * tokens, float * confidence) {
    if (k > p_->cfg.max_drafts) throw std::invalid_argument("drafter: requested more than max_drafts");
    if (k == 0) return 0;
    if (!tokens || !confidence) throw std::invalid_argument("drafter: null proposal buffer");
    if (!p_->evidence()) return 0;
    ++p_->m.proposer_calls;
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
