// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// Phase C.2 (#2008, #2014): DSpark 2-block chaining, per-seq MtpGraphCache,
// bit-exact coarse pre-filter top-k sampler, and chunk embedding dedup.

#include "src/draft/dspark_chain.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace maya::draft {
namespace {

inline uint32_t ordered_f32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

}  // namespace

ChunkEmbedDedup dedup_chunk_tokens(const uint32_t *tokens, size_t n) {
    ChunkEmbedDedup out;
    out.tok_map.resize(n);
    out.unique_tokens.reserve(n);
    std::unordered_map<uint32_t, int32_t> seen;
    seen.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t tok = tokens[i];
        auto it = seen.find(tok);
        if (it != seen.end()) {
            out.tok_map[i] = it->second;
        } else {
            const int32_t id = static_cast<int32_t>(out.unique_tokens.size());
            out.unique_tokens.push_back(tok);
            seen.emplace(tok, id);
            out.tok_map[i] = id;
        }
    }
    return out;
}

DSparkChainConfig DSparkChainConfig::from_env() {
    DSparkChainConfig c;
    if (const char *e = std::getenv("DS4_DSPARK_CHAIN"); e && *e) c.chain_enabled = (std::atoi(e) != 0);
    if (const char *e = std::getenv("DS4_DSPARK_CHAIN_CUM"); e && *e) c.chain_cum_min = static_cast<float>(std::atof(e));
    if (const char *e = std::getenv("DS4_DSPARK_CHAIN_C4"); e && *e) c.chain_last_min = static_cast<float>(std::atof(e));
    if (const char *e = std::getenv("DS4_DSPARK_CHAIN_SCALE"); e && *e) c.chain_scale = static_cast<float>(std::atof(e));
    if (const char *e = std::getenv("DS4_DSPARK_SAMPLE"); e && *e) c.sample_drafts = (std::atoi(e) != 0);
    if (const char *e = std::getenv("DS4_DSPARK_QTEMP"); e && *e) {
        const float v = static_cast<float>(std::atof(e));
        if (v > 0.0f && std::isfinite(v)) c.q_temp_scale = v;
    }
    return c;
}

uint32_t dspark_block2_trim_rows(uint32_t b1_drafts, uint32_t max_drafts, uint32_t max_n) {
    uint32_t cap = 2u * b1_drafts;
    if (max_drafts > 0 && max_drafts < cap) cap = max_drafts;
    if (max_n > 0 && max_n < cap) cap = max_n;
    return cap > b1_drafts ? (cap - b1_drafts) : 0u;
}

bool should_chain_dspark_block2(const DSparkChainConfig &cfg, const float *b1_conf, uint32_t n_b1,
                                uint32_t b1_block_drafts, uint32_t max_drafts, uint32_t max_n) {
    if (!cfg.chain_enabled || !b1_conf || n_b1 == 0 || n_b1 < b1_block_drafts) return false;
    if (dspark_block2_trim_rows(b1_block_drafts, max_drafts, max_n) == 0) return false;
    double cum = 1.0;
    for (uint32_t i = 0; i < b1_block_drafts; ++i) {
        const float p = b1_conf[i];
        if (!std::isfinite(p)) return false;
        cum *= static_cast<double>(std::max(0.0f, std::min(1.0f, p)));
    }
    const float last_p = b1_conf[b1_block_drafts - 1u];
    return cum >= static_cast<double>(cfg.chain_cum_min) && last_p >= cfg.chain_last_min;
}

MtpGraphCache::MtpGraphCache(DestroyFn destroy_fn) : destroy_(std::move(destroy_fn)) {}

MtpGraphCache::~MtpGraphCache() { invalidate_all(); }

int32_t MtpGraphCache::find(const MtpGraphKey &key) const {
    auto it = map_.find(key);
    if (it == map_.end()) {
        ++misses_;
        return -1;
    }
    ++hits_;
    return it->second;
}

void MtpGraphCache::put(const MtpGraphKey &key, int32_t handle) {
    auto it = map_.find(key);
    if (it != map_.end()) {
        if (destroy_ && it->second >= 0 && it->second != handle) destroy_(it->second);
        it->second = handle;
        return;
    }
    map_.emplace(key, handle);
}

void MtpGraphCache::invalidate_seq(uint32_t seq_slot) {
    for (auto it = map_.begin(); it != map_.end();) {
        if (it->first.seq_slot == seq_slot) {
            if (destroy_ && it->second >= 0) destroy_(it->second);
            it = map_.erase(it);
        } else {
            ++it;
        }
    }
}

void MtpGraphCache::invalidate_all() {
    if (destroy_) {
        for (const auto &kv : map_) {
            if (kv.second >= 0) destroy_(kv.second);
        }
    }
    map_.clear();
}

std::vector<std::pair<int32_t, float>> topk_coarse_prefilter(const float *logits, int32_t n_vocab, int32_t k) {
    if (!logits || n_vocab <= 0 || k <= 0) return {};
    const int32_t want = std::min(k, n_vocab);

    // #2014 lower-bound coarse pre-filter (emulating 1024-lane striped thread maxima over 2048 11-bit bins).
    constexpr int32_t kLanes = 1024;
    constexpr int32_t kBins = 2048;
    constexpr size_t kCap = 2048;

    std::array<uint32_t, kLanes> lane_max{};
    std::array<uint8_t, kLanes> lane_has{};
    for (int32_t v = 0; v < n_vocab; ++v) {
        const int32_t lane = v & (kLanes - 1);
        const uint32_t u = ordered_f32(logits[v]);
        if (!lane_has[static_cast<size_t>(lane)] || u > lane_max[static_cast<size_t>(lane)]) {
            lane_max[static_cast<size_t>(lane)] = u;
            lane_has[static_cast<size_t>(lane)] = 1u;
        }
    }

    std::array<uint32_t, kBins> hist{};
    for (int32_t l = 0; l < kLanes; ++l) {
        if (lane_has[static_cast<size_t>(l)]) ++hist[lane_max[static_cast<size_t>(l)] >> 21];
    }

    // Find bin holding the want-th largest lane maximum (mathematical lower bound on global want-th largest bin).
    uint32_t above = 0;
    int32_t cut_bin = 0;
    for (int32_t b = kBins - 1; b >= 0; --b) {
        above += hist[static_cast<size_t>(b)];
        if (above >= static_cast<uint32_t>(want)) {
            cut_bin = b;
            break;
        }
    }

    std::vector<std::pair<int32_t, float>> cands;
    cands.reserve(kCap);
    bool overflow = false;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const int32_t lane = v & (kLanes - 1);
        if (static_cast<int32_t>(lane_max[static_cast<size_t>(lane)] >> 21) < cut_bin) continue;
        const uint32_t u = ordered_f32(logits[v]);
        if (static_cast<int32_t>(u >> 21) >= cut_bin) {
            if (cands.size() >= kCap) {
                overflow = true;
                break;
            }
            cands.emplace_back(v, logits[v]);
        }
    }

    if (overflow) {
        cands.clear();
        cands.reserve(static_cast<size_t>(n_vocab));
        for (int32_t v = 0; v < n_vocab; ++v) cands.emplace_back(v, logits[v]);
    }

    auto cmp = [](const std::pair<int32_t, float> &a, const std::pair<int32_t, float> &b) {
        const uint32_t ua = ordered_f32(a.second);
        const uint32_t ub = ordered_f32(b.second);
        if (ua != ub) return ua > ub;
        return a.first < b.first;
    };
    if (static_cast<int32_t>(cands.size()) > want) {
        std::partial_sort(cands.begin(), cands.begin() + want, cands.end(), cmp);
        cands.resize(static_cast<size_t>(want));
    } else {
        std::sort(cands.begin(), cands.end(), cmp);
    }
    return cands;
}

}  // namespace maya::draft
