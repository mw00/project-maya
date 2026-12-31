// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// box_index.cpp - Unified Cache Phase 2: clean-room exact min-max bounding-box
// index implementation.

#include "src/mem/box_index.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace maya::kv {
namespace {

constexpr uint32_t kBoxMagic   = 0x31584251u;  // "QBX1"
constexpr uint32_t kBoxVersion = 1u;

[[noreturn]] void fail(const std::string &msg) {
    throw std::runtime_error("box_index: " + msg);
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            const float v = static_cast<float>(std::ldexp(static_cast<double>(mant), -24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Rounds a non-negative finite float UP to the smallest representable positive
// FP16 >= x (clamped to 65504.0f), ensuring quantized int8 bounds never shrink
// below the true FP32 extrema.
uint16_t f32_to_fp16_ceil_pos(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return 0u;
    if (x >= 65504.0f) return 0x7bffu;  // max finite FP16

    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const int32_t exp32 = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
    const uint32_t mant32 = u & 0x7fffffu;

    uint16_t h = 0;
    if (exp32 < -24) {
        h = 0x0001u;  // smallest positive subnormal FP16 (2^-24)
    } else if (exp32 < -14) {
        const int shift = -14 - exp32 + 13;
        const uint32_t full = mant32 | 0x800000u;
        const uint32_t q = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        h = static_cast<uint16_t>(q + (rem != 0u ? 1u : 0u));
    } else {
        const uint32_t exp16 = static_cast<uint32_t>(exp32 + 15);
        const uint32_t q = mant32 >> 13;
        const uint32_t rem = mant32 & 0x1fffu;
        uint32_t raw = (exp16 << 10) | q;
        if (rem != 0u) ++raw;
        if (raw > 0x7bffu) raw = 0x7bffu;
        h = static_cast<uint16_t>(raw);
    }

    // Extra defensive step in case float comparison still sees fp16_to_f32(h) < x.
    if (h < 0x7bffu && fp16_to_f32(h) < x) {
        ++h;
    }
    return h;
}

void push_u32(std::vector<uint8_t> &out, uint32_t v) {
    for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
}

uint32_t read_u32(const uint8_t *p, size_t n, size_t &off) {
    if (n - off < 4u) fail("deserialize: truncated u32");
    const uint32_t v = static_cast<uint32_t>(p[off]) | (static_cast<uint32_t>(p[off + 1]) << 8) |
                       (static_cast<uint32_t>(p[off + 2]) << 16) | (static_cast<uint32_t>(p[off + 3]) << 24);
    off += 4u;
    return v;
}

}  // namespace

BoxIndex::BoxIndex(const BoxIndexConfig &cfg) : cfg_(cfg) {
    if (cfg_.n_kv_heads == 0 || cfg_.head_dim == 0) {
        fail("n_kv_heads and head_dim must be positive");
    }
    if (cfg_.block_size == 0 || cfg_.block_size > 1024u) {
        fail("block_size out of range (1..1024)");
    }
    if (cfg_.refresh_interval != 1u) {
        fail("refresh_interval must be 1 for exact bounding-box soundness");
    }
    const uint64_t hd_tot_u64 = static_cast<uint64_t>(cfg_.n_kv_heads) * cfg_.head_dim;
    if (hd_tot_u64 == 0u || hd_tot_u64 > (1ull << 24)) {
        fail("n_kv_heads * head_dim out of range");
    }
    const size_t hd_tot = static_cast<size_t>(hd_tot_u64);
    tail_min_.assign(hd_tot, std::numeric_limits<float>::infinity());
    tail_max_.assign(hd_tot, -std::numeric_limits<float>::infinity());
}

size_t BoxIndex::index_bytes() const {
    return lo_q_.size() * sizeof(int8_t) + hi_q_.size() * sizeof(int8_t) +
           scale_f16_.size() * sizeof(uint16_t);
}

BoxIndexStats BoxIndex::stats() const {
    BoxIndexStats s = stats_;
    s.total_tokens  = n_tokens_;
    s.total_blocks  = n_blocks_;
    s.index_bytes   = index_bytes();
    return s;
}

void BoxIndex::ensure_block_capacity(uint32_t want_blocks) {
    if (want_blocks <= cap_blocks_) return;
    uint32_t new_cap = cap_blocks_ == 0 ? 64u : cap_blocks_;
    while (new_cap < want_blocks) {
        if (new_cap > (UINT32_MAX / 2u)) {
            new_cap = want_blocks;
            break;
        }
        new_cap *= 2u;
    }
    const size_t hd_tot = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
    lo_q_.resize(static_cast<size_t>(new_cap) * hd_tot, 0);
    hi_q_.resize(static_cast<size_t>(new_cap) * hd_tot, 0);
    scale_f16_.resize(static_cast<size_t>(new_cap) * cfg_.n_kv_heads, 0u);
    cap_blocks_ = new_cap;
}

void BoxIndex::reset_active_block_bounds() {
    std::fill(tail_min_.begin(), tail_min_.end(), std::numeric_limits<float>::infinity());
    std::fill(tail_max_.begin(), tail_max_.end(), -std::numeric_limits<float>::infinity());
    tail_valid_ = false;
}

void BoxIndex::quantize_active_block(uint32_t block_id) {
    const uint32_t H = cfg_.n_kv_heads;
    const uint32_t D = cfg_.head_dim;
    const size_t blk_vec_off = static_cast<size_t>(block_id) * H * D;
    const size_t blk_sc_off  = static_cast<size_t>(block_id) * H;

    for (uint32_t h = 0; h < H; ++h) {
        const float *mn = tail_min_.data() + static_cast<size_t>(h) * D;
        const float *mx = tail_max_.data() + static_cast<size_t>(h) * D;
        float amax = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            const float a0 = std::fabs(mn[d]);
            const float a1 = std::fabs(mx[d]);
            if (a0 > amax) amax = a0;
            if (a1 > amax) amax = a1;
        }

        int8_t *lo_dst = lo_q_.data() + blk_vec_off + static_cast<size_t>(h) * D;
        int8_t *hi_dst = hi_q_.data() + blk_vec_off + static_cast<size_t>(h) * D;
        if (!(amax > 0.0f)) {
            scale_f16_[blk_sc_off + h] = 0u;
            std::memset(lo_dst, 0, D);
            std::memset(hi_dst, 0, D);
            continue;
        }

        const uint16_t sc16 = f32_to_fp16_ceil_pos(amax / 127.0f);
        const float sc = fp16_to_f32(sc16);
        const float inv_sc = 1.0f / sc;
        scale_f16_[blk_sc_off + h] = sc16;

        for (uint32_t d = 0; d < D; ++d) {
            // Conservative floor for min and ceil for max so lo_q * sc <= mn <= mx <= hi_q * sc.
            int32_t ql = static_cast<int32_t>(std::floor(static_cast<double>(mn[d]) * static_cast<double>(inv_sc)));
            int32_t qh = static_cast<int32_t>(std::ceil(static_cast<double>(mx[d]) * static_cast<double>(inv_sc)));
            if (ql < -127) ql = -127;
            if (ql > 127)  ql = 127;
            if (qh < -127) qh = -127;
            if (qh > 127)  qh = 127;
            // Guard against float multiplication rounding underestimating mx or overestimating mn.
            if (ql > -127 && static_cast<float>(ql) * sc > mn[d]) --ql;
            if (qh < 127  && static_cast<float>(qh) * sc < mx[d]) ++qh;
            lo_dst[d] = static_cast<int8_t>(ql);
            hi_dst[d] = static_cast<int8_t>(qh);
        }
    }
}

void BoxIndex::append_tokens(uint32_t pos0, uint32_t count, const float *keys) {
    if (pos0 != n_tokens_) {
        fail("append_tokens requires contiguous pos0 == n_tokens()");
    }
    if (count == 0) return;
    if (!keys) fail("append_tokens: null keys pointer");

    const uint32_t B = cfg_.block_size;
    const uint32_t H = cfg_.n_kv_heads;
    const uint32_t D = cfg_.head_dim;
    const size_t row_floats = static_cast<size_t>(H) * D;

    const uint64_t end_tok_u64 = static_cast<uint64_t>(pos0) + count;
    if (end_tok_u64 > static_cast<uint64_t>(UINT32_MAX)) {
        fail("append_tokens: token count overflow");
    }
    const uint32_t need_blocks = static_cast<uint32_t>((end_tok_u64 + B - 1u) / B);
    ensure_block_capacity(need_blocks);

    uint32_t cur_tok = pos0;
    uint32_t idx = 0;
    while (idx < count) {
        const uint32_t blk = cur_tok / B;
        const uint32_t in_blk = cur_tok % B;
        if (in_blk == 0u) {
            reset_active_block_bounds();
        } else if (!tail_valid_) {
            // Reconstruct conservative FP32 tail bounds from quantized block after truncate(null) / deserialize.
            const size_t blk_vec_off = static_cast<size_t>(blk) * H * D;
            const size_t blk_sc_off  = static_cast<size_t>(blk) * H;
            for (uint32_t h = 0; h < H; ++h) {
                const float sc = fp16_to_f32(scale_f16_[blk_sc_off + h]);
                const int8_t *lo = lo_q_.data() + blk_vec_off + static_cast<size_t>(h) * D;
                const int8_t *hi = hi_q_.data() + blk_vec_off + static_cast<size_t>(h) * D;
                float *mn = tail_min_.data() + static_cast<size_t>(h) * D;
                float *mx = tail_max_.data() + static_cast<size_t>(h) * D;
                for (uint32_t d = 0; d < D; ++d) {
                    mn[d] = static_cast<float>(lo[d]) * sc;
                    mx[d] = static_cast<float>(hi[d]) * sc;
                }
            }
            tail_valid_ = true;
        }

        const uint32_t take = std::min(count - idx, B - in_blk);
        for (uint32_t t = 0; t < take; ++t) {
            const float *krow = keys + static_cast<size_t>(idx + t) * row_floats;
            for (size_t i = 0; i < row_floats; ++i) {
                const float v = krow[i];
                if (!std::isfinite(v)) fail("append_tokens: non-finite key element");
                if (v < tail_min_[i]) tail_min_[i] = v;
                if (v > tail_max_[i]) tail_max_[i] = v;
            }
        }
        tail_valid_ = true;
        quantize_active_block(blk);

        cur_tok += take;
        idx += take;
        n_tokens_ = cur_tok;
        n_blocks_ = static_cast<uint32_t>((static_cast<uint64_t>(n_tokens_) + B - 1u) / B);
    }
    ++stats_.appends;
}

float BoxIndex::score_block(const float *q_head, uint32_t kv_head, uint32_t block_id) const {
    if (!q_head) fail("score_block: null q_head");
    if (kv_head >= cfg_.n_kv_heads) fail("score_block: kv_head out of range");
    if (block_id >= n_blocks_) fail("score_block: block_id out of range");

    const uint32_t D = cfg_.head_dim;
    const size_t sc_idx = static_cast<size_t>(block_id) * cfg_.n_kv_heads + kv_head;
    const float sc = fp16_to_f32(scale_f16_[sc_idx]);
    if (sc == 0.0f) return 0.0f;

    const size_t vec_off = sc_idx * D;
    const int8_t *lo = lo_q_.data() + vec_off;
    const int8_t *hi = hi_q_.data() + vec_off;

    double acc = 0.0;
    for (uint32_t d = 0; d < D; ++d) {
        const float qv = q_head[d];
        if (!std::isfinite(qv)) fail("score_block: non-finite query element");
        const int8_t bound = (qv >= 0.0f) ? hi[d] : lo[d];
        acc += static_cast<double>(qv) * static_cast<double>(bound);
    }
    return static_cast<float>(acc * static_cast<double>(sc));
}

BoxSelection BoxIndex::select_blocks(const float *q, const BoxQueryParams &params) const {
    BoxSelection sel;
    if (n_blocks_ == 0) return sel;
    if (!q) fail("select_blocks: null query pointer");
    if (params.n_q_heads == 0 || (params.n_q_heads % cfg_.n_kv_heads) != 0) {
        fail("select_blocks: n_q_heads must be a positive multiple of n_kv_heads");
    }

    const uint32_t q_per_kv = params.n_q_heads / cfg_.n_kv_heads;
    const uint32_t nb = n_blocks_;
    std::vector<uint8_t> picked(nb, 0u);
    std::vector<std::pair<float, uint32_t>> scores(nb);

    // 1. Per-query-head top-K bounding-box selection + union across heads.
    const uint32_t k = std::min(params.top_k_blocks, nb);
    for (uint32_t qh = 0; qh < params.n_q_heads; ++qh) {
        const uint32_t kvh = qh / q_per_kv;
        const float *q_ptr = q + static_cast<size_t>(qh) * cfg_.head_dim;
        for (uint32_t b = 0; b < nb; ++b) {
            scores[b] = {score_block(q_ptr, kvh, b), b};
        }
        stats_.blocks_scored += nb;
        if (k > 0 && k < nb) {
            std::partial_sort(scores.begin(), scores.begin() + k, scores.end(),
                              [](const auto &a, const auto &b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
        }
        for (uint32_t i = 0; i < k; ++i) {
            picked[scores[i].second] = 1u;
        }
    }

    uint32_t pre_count = 0;
    for (uint8_t p : picked) pre_count += p;
    sel.n_pre_expand = pre_count;

    // 2. [-neighbor_radius .. +neighbor_radius] neighbor expansion.
    std::vector<uint8_t> expanded = picked;
    if (params.neighbor_radius > 0) {
        const uint32_t r = params.neighbor_radius;
        for (uint32_t b = 0; b < nb; ++b) {
            if (!picked[b]) continue;
            const uint32_t lo = (b > r) ? (b - r) : 0u;
            const uint32_t hi = (r >= nb - 1u - b) ? (nb - 1u) : (b + r);
            for (uint32_t nb_id = lo; nb_id <= hi; ++nb_id) {
                expanded[nb_id] = 1u;
            }
        }
    }

    // 3. Always include pinned prefix sink blocks and trailing local window blocks.
    const uint32_t sinks = std::min(params.sink_blocks, nb);
    for (uint32_t b = 0; b < sinks; ++b) expanded[b] = 1u;
    const uint32_t locals = std::min(params.local_blocks, nb);
    for (uint32_t b = nb - locals; b < nb; ++b) expanded[b] = 1u;

    sel.block_ids.reserve(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        if (expanded[b]) sel.block_ids.push_back(b);
    }

    // Optional hard cap (keep pinned sinks + locals + highest max-across-heads blocks).
    if (params.max_blocks > 0 && sel.block_ids.size() > params.max_blocks) {
        std::vector<std::pair<float, uint32_t>> ranked;
        ranked.reserve(sel.block_ids.size());
        for (uint32_t b : sel.block_ids) {
            const bool pinned = (b < sinks) || (b >= nb - locals);
            float best = pinned ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
            if (!pinned) {
                for (uint32_t qh = 0; qh < params.n_q_heads; ++qh) {
                    best = std::max(best, score_block(q + static_cast<size_t>(qh) * cfg_.head_dim, qh / q_per_kv, b));
                }
            }
            ranked.push_back({best, b});
        }
        std::partial_sort(ranked.begin(), ranked.begin() + params.max_blocks, ranked.end(),
                          [](const auto &a, const auto &b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        sel.block_ids.clear();
        for (uint32_t i = 0; i < params.max_blocks; ++i) sel.block_ids.push_back(ranked[i].second);
        std::sort(sel.block_ids.begin(), sel.block_ids.end());
    }

    ++stats_.queries;
    stats_.blocks_selected += sel.block_ids.size();
    return sel;
}

std::vector<CoalescedRun> BoxIndex::plan_cold_fetch(const float *q, const BoxQueryParams &params,
                                                    size_t block_disk_bytes, uint32_t max_gap_blocks,
                                                    size_t max_span_bytes) const {
    const BoxSelection sel = select_blocks(q, params);
    return plan_coalesced_runs(sel.block_ids, block_disk_bytes, max_gap_blocks, max_span_bytes);
}

void BoxIndex::truncate(uint32_t new_token_count, const float *tail_keys) {
    if (new_token_count > n_tokens_) {
        fail("truncate: new_token_count exceeds current n_tokens()");
    }
    const uint32_t B = cfg_.block_size;
    n_tokens_ = new_token_count;
    n_blocks_ = static_cast<uint32_t>((static_cast<uint64_t>(n_tokens_) + B - 1u) / B);
    ++stats_.truncations;

    if (n_tokens_ == 0u) {
        reset_active_block_bounds();
        return;
    }

    const uint32_t rem = n_tokens_ % B;
    if (rem == 0u) {
        reset_active_block_bounds();
        return;
    }

    if (tail_keys != nullptr) {
        reset_active_block_bounds();
        const size_t row_floats = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
        for (uint32_t t = 0; t < rem; ++t) {
            const float *krow = tail_keys + static_cast<size_t>(t) * row_floats;
            for (size_t i = 0; i < row_floats; ++i) {
                const float v = krow[i];
                if (!std::isfinite(v)) fail("truncate: non-finite key element");
                if (v < tail_min_[i]) tail_min_[i] = v;
                if (v > tail_max_[i]) tail_max_[i] = v;
            }
        }
        tail_valid_ = true;
        quantize_active_block(n_blocks_ - 1u);
    } else {
        // Without tail_keys, keep existing quantized bounds for the partial block (still a sound superset).
        tail_valid_ = false;
    }
}

void BoxIndex::clear() {
    n_tokens_ = 0;
    n_blocks_ = 0;
    reset_active_block_bounds();
}

void BoxIndex::serialize(std::vector<uint8_t> &out) const {
    push_u32(out, kBoxMagic);
    push_u32(out, kBoxVersion);
    push_u32(out, cfg_.n_kv_heads);
    push_u32(out, cfg_.head_dim);
    push_u32(out, cfg_.block_size);
    push_u32(out, cfg_.refresh_interval);
    push_u32(out, n_tokens_);
    push_u32(out, n_blocks_);

    const size_t hd_tot = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
    const size_t vec_bytes = static_cast<size_t>(n_blocks_) * hd_tot;
    const size_t sc_bytes  = static_cast<size_t>(n_blocks_) * cfg_.n_kv_heads * sizeof(uint16_t);
    if (vec_bytes > 0) {
        const auto *lo_p = reinterpret_cast<const uint8_t *>(lo_q_.data());
        const auto *hi_p = reinterpret_cast<const uint8_t *>(hi_q_.data());
        out.insert(out.end(), lo_p, lo_p + vec_bytes);
        out.insert(out.end(), hi_p, hi_p + vec_bytes);
    }
    if (sc_bytes > 0) {
        const auto *sc_p = reinterpret_cast<const uint8_t *>(scale_f16_.data());
        out.insert(out.end(), sc_p, sc_p + sc_bytes);
    }
}

BoxIndex BoxIndex::deserialize(const uint8_t *data, size_t nbytes) {
    if (!data || nbytes < 32u) fail("deserialize: truncated header");
    size_t off = 0;
    if (read_u32(data, nbytes, off) != kBoxMagic) fail("deserialize: magic mismatch");
    if (read_u32(data, nbytes, off) != kBoxVersion) fail("deserialize: unsupported version");

    BoxIndexConfig cfg{};
    cfg.n_kv_heads       = read_u32(data, nbytes, off);
    cfg.head_dim         = read_u32(data, nbytes, off);
    cfg.block_size       = read_u32(data, nbytes, off);
    cfg.refresh_interval = read_u32(data, nbytes, off);
    const uint32_t ntok  = read_u32(data, nbytes, off);
    const uint32_t nblk  = read_u32(data, nbytes, off);

    // Validate config before dividing by cfg.block_size or allocating any block arrays.
    BoxIndex idx(cfg);
    const uint64_t expect_blk = (static_cast<uint64_t>(ntok) + cfg.block_size - 1u) / cfg.block_size;
    if (static_cast<uint64_t>(nblk) != expect_blk) {
        fail("deserialize: n_blocks disagrees with n_tokens");
    }

    const size_t rem = nbytes - off;
    const size_t hd_tot = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;
    const size_t per_blk_sc = static_cast<size_t>(cfg.n_kv_heads) * sizeof(uint16_t);
    const size_t per_blk_bytes = 2u * hd_tot + per_blk_sc;
    if (nblk > 0u && per_blk_bytes > rem / nblk) {
        fail("deserialize: payload size mismatch");
    }
    const size_t expected_bytes = static_cast<size_t>(nblk) * per_blk_bytes;
    if (rem != expected_bytes) {
        fail("deserialize: payload size mismatch");
    }

    idx.ensure_block_capacity(nblk);
    idx.n_tokens_ = ntok;
    idx.n_blocks_ = nblk;
    idx.tail_valid_ = false;

    const size_t vec_bytes = static_cast<size_t>(nblk) * hd_tot;
    const size_t sc_bytes  = static_cast<size_t>(nblk) * per_blk_sc;
    if (vec_bytes > 0) {
        std::memcpy(idx.lo_q_.data(), data + off, vec_bytes);
        off += vec_bytes;
        std::memcpy(idx.hi_q_.data(), data + off, vec_bytes);
        off += vec_bytes;
    }
    if (sc_bytes > 0) {
        std::memcpy(idx.scale_f16_.data(), data + off, sc_bytes);
    }
    return idx;
}

const int8_t *BoxIndex::block_lo(uint32_t kv_head, uint32_t block_id) const {
    if (kv_head >= cfg_.n_kv_heads || block_id >= n_blocks_) fail("block_lo: index out of range");
    return lo_q_.data() + (static_cast<size_t>(block_id) * cfg_.n_kv_heads + kv_head) * cfg_.head_dim;
}

const int8_t *BoxIndex::block_hi(uint32_t kv_head, uint32_t block_id) const {
    if (kv_head >= cfg_.n_kv_heads || block_id >= n_blocks_) fail("block_hi: index out of range");
    return hi_q_.data() + (static_cast<size_t>(block_id) * cfg_.n_kv_heads + kv_head) * cfg_.head_dim;
}

uint16_t BoxIndex::block_scale_f16(uint32_t kv_head, uint32_t block_id) const {
    if (kv_head >= cfg_.n_kv_heads || block_id >= n_blocks_) fail("block_scale_f16: index out of range");
    return scale_f16_[static_cast<size_t>(block_id) * cfg_.n_kv_heads + kv_head];
}

float BoxIndex::block_scale_f32(uint32_t kv_head, uint32_t block_id) const {
    return fp16_to_f32(block_scale_f16(kv_head, block_id));
}

}  // namespace maya::kv
