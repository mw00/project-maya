// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// draft_policy_h41k.cpp - Wave-4B Tier-2 H41k shared-core policies:
//   - #2069: quant-block-aligned TP byte ranges
//   - #1816: DraftPolicy least-squares quadratic cost fit + MAYA_DS4_DRAFT_MAX
//   - #1280: 16-token Hy4 copy-draft verify window
//   - #2052: tied token_embd/output deduplication

#include "src/draft/draft_policy_h41k.h"

#include "q4_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace maya::draft {
namespace {

bool quant_block_geometry(uint32_t q4_type, uint32_t &block_elems, uint64_t &block_bytes) {
    const q4::type_info *ti = q4::get_type_info(q4_type);
    if (!ti || ti->block == 0 || ti->bytes == 0) {
        block_elems = 0;
        block_bytes = 0;
        return false;
    }
    block_elems = static_cast<uint32_t>(ti->block);
    block_bytes = static_cast<uint64_t>(q4::row_bytes(q4_type, ti->block));
    if (block_bytes == 0) block_bytes = static_cast<uint64_t>(ti->bytes);
    return block_bytes > 0;
}

bool solve_3x3(double a[3][3], double b[3], double x[3]) {
    double m[3][4];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) m[r][c] = a[r][c];
        m[r][3] = b[r];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = std::fabs(m[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double v = std::fabs(m[r][col]);
            if (v > best) {
                best = v;
                piv  = r;
            }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(m[col][c], m[piv][c]);
        }
        const double inv = 1.0 / m[col][col];
        for (int c = col; c < 4; ++c) m[col][c] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = m[r][col];
            for (int c = col; c < 4; ++c) m[r][c] -= f * m[col][c];
        }
    }
    for (int r = 0; r < 3; ++r) {
        if (!std::isfinite(m[r][3])) return false;
        x[r] = m[r][3];
    }
    return true;
}

double expected_tokens_for_k(int k, double alpha) {
    if (k <= 0) return 1.0;
    const double a = std::max(0.0, std::min(1.0, alpha));
    if (a >= 1.0 - 1e-9) return static_cast<double>(k + 1);
    return (1.0 - std::pow(a, static_cast<double>(k + 1))) / (1.0 - a);
}

}  // namespace

// -----------------------------------------------------------------------------
// #2069: Quant-block-aligned TP byte ranges
// -----------------------------------------------------------------------------

TpByteRange align_tp_byte_range(uint32_t q4_type, uint64_t req_begin_byte, uint64_t req_end_byte,
                                uint64_t total_bytes) {
    TpByteRange out{};
    uint32_t b_elems = 0;
    uint64_t b_bytes = 0;
    if (!quant_block_geometry(q4_type, b_elems, b_bytes)) {
        throw std::invalid_argument("align_tp_byte_range: unsupported quant type");
    }
    out.block_elems = b_elems;
    out.block_bytes = b_bytes;

    // Clamp total_bytes down to whole quant blocks so we never read past the last complete block.
    const uint64_t total_blocks = total_bytes / b_bytes;
    const uint64_t max_bytes    = total_blocks * b_bytes;

    if (req_begin_byte >= max_bytes || req_end_byte <= req_begin_byte) {
        const uint64_t clamped_blk = std::min(req_begin_byte / b_bytes, total_blocks);
        out.begin_byte = clamped_blk * b_bytes;
        out.end_byte   = out.begin_byte;
        out.begin_elem = clamped_blk * b_elems;
        out.end_elem   = out.begin_elem;
        return out;
    }

    const uint64_t b0 = req_begin_byte / b_bytes;
    const uint64_t clamped_end = std::min(req_end_byte, max_bytes);
    const uint64_t b1 = std::min<uint64_t>(total_blocks, (clamped_end + b_bytes - 1ull) / b_bytes);

    out.begin_byte = b0 * b_bytes;
    out.end_byte   = std::max(b0, b1) * b_bytes;
    out.begin_elem = b0 * b_elems;
    out.end_elem   = std::max(b0, b1) * b_elems;
    return out;
}

std::vector<TpByteRange> split_tp_quant_ranges(uint32_t q4_type, uint64_t total_elems, uint32_t world_size) {
    if (world_size == 0u) {
        throw std::invalid_argument("split_tp_quant_ranges: world_size must be > 0");
    }
    uint32_t b_elems = 0;
    uint64_t b_bytes = 0;
    if (!quant_block_geometry(q4_type, b_elems, b_bytes)) {
        throw std::invalid_argument("split_tp_quant_ranges: unsupported quant type");
    }
    if ((total_elems % b_elems) != 0ull) {
        throw std::invalid_argument("split_tp_quant_ranges: total_elems not divisible by quant block size");
    }
    const uint64_t total_blocks = total_elems / b_elems;
    const uint64_t base_blocks  = total_blocks / world_size;
    const uint64_t rem_blocks   = total_blocks % world_size;

    std::vector<TpByteRange> ranges(world_size);
    uint64_t cur = 0;
    for (uint32_t r = 0; r < world_size; ++r) {
        const uint64_t cnt = base_blocks + (r < rem_blocks ? 1ull : 0ull);
        const uint64_t nxt = cur + cnt;
        ranges[r].begin_byte  = cur * b_bytes;
        ranges[r].end_byte    = nxt * b_bytes;
        ranges[r].begin_elem  = cur * b_elems;
        ranges[r].end_elem    = nxt * b_elems;
        ranges[r].block_bytes = b_bytes;
        ranges[r].block_elems = b_elems;
        cur = nxt;
    }
    return ranges;
}

// -----------------------------------------------------------------------------
// #1816: DraftPolicy quadratic cost fit + MAYA_DS4_DRAFT_MAX
// -----------------------------------------------------------------------------

int parse_ds4_draft_max(int default_max, const char *env_override) {
    const int def = std::max(1, std::min(kDraftMaxHardCap, default_max));
    const char *raw = env_override ? env_override : std::getenv("MAYA_DS4_DRAFT_MAX");
    if (!raw || !*raw) return def;
    char *end = nullptr;
    const long val = std::strtol(raw, &end, 10);
    if (end == raw || (end && *end != '\0')) return def;
    if (val <= 0) return def;
    if (val > kDraftMaxHardCap) return kDraftMaxHardCap;
    return static_cast<int>(val);
}

DraftPolicy::DraftPolicy(int max_drafts)
    : max_drafts_(std::max(1, std::min(kDraftMaxHardCap, max_drafts))) {}

void DraftPolicy::set_max_drafts(int max_drafts) {
    max_drafts_ = std::max(1, std::min(kDraftMaxHardCap, max_drafts));
}

void DraftPolicy::observe_timing(int k, double verify_ms) {
    if (k < 0 || !std::isfinite(verify_ms) || verify_ms <= 0.0) return;
    constexpr size_t kMaxHistory = 256u;
    if (samples_.size() >= kMaxHistory) {
        samples_.erase(samples_.begin());
    }
    samples_.push_back(Sample{k, verify_ms});
}

void DraftPolicy::observe_accept(int proposed, int accepted) {
    if (proposed <= 0) return;
    const int clamped = std::max(0, std::min(proposed, accepted));
    constexpr double kDecay = 0.95;
    acc_num_ = acc_num_ * kDecay + static_cast<double>(clamped);
    acc_den_ = acc_den_ * kDecay + static_cast<double>(proposed);
}

double DraftPolicy::accept_rate() const {
    if (acc_den_ <= 0.0) return 0.65;  // sensible neutral prior before observations
    return std::max(0.0, std::min(1.0, acc_num_ / acc_den_));
}

QuadraticCostFit DraftPolicy::fit() const {
    QuadraticCostFit out{};
    if (samples_.size() < 3u) return out;

    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
    double y0 = 0.0, y1 = 0.0, y2 = 0.0;
    for (const Sample &s : samples_) {
        const double k  = static_cast<double>(s.k);
        const double k2 = k * k;
        s0 += 1.0;
        s1 += k;
        s2 += k2;
        s3 += k2 * k;
        s4 += k2 * k2;
        y0 += s.ms;
        y1 += k * s.ms;
        y2 += k2 * s.ms;
    }

    double A[3][3] = {
        {s0, s1, s2},
        {s1, s2, s3},
        {s2, s3, s4},
    };
    double B[3] = {y0, y1, y2};
    double X[3] = {0.0, 0.0, 0.0};
    if (!solve_3x3(A, B, X)) {
        // Fall back to linear least-squares fit (c2 = 0) when fewer than 3 distinct k values exist.
        const double det = s0 * s2 - s1 * s1;
        if (std::fabs(det) < 1e-12) return out;
        out.c0    = (y0 * s2 - y1 * s1) / det;
        out.c1    = (s0 * y1 - s1 * y0) / det;
        out.c2    = 0.0;
        out.valid = std::isfinite(out.c0) && std::isfinite(out.c1) && out.c0 > 0.0;
        return out;
    }

    out.c0    = X[0];
    out.c1    = X[1];
    out.c2    = X[2];
    out.valid = true;
    return out;
}

int DraftPolicy::optimal_k(double alpha_override) const {
    const double alpha = (alpha_override >= 0.0) ? std::max(0.0, std::min(1.0, alpha_override)) : accept_rate();
    const QuadraticCostFit f = fit();
    if (!f.valid) {
        // Without a fitted cost curve, scale heuristically with acceptance rate within [1, max_drafts_].
        if (alpha < 0.20) return 0;
        if (alpha < 0.45) return std::min(max_drafts_, 2);
        if (alpha < 0.70) return std::min(max_drafts_, 4);
        return max_drafts_;
    }

    int    best_k   = 0;
    double best_tps = -1.0;
    for (int k = 0; k <= max_drafts_; ++k) {
        const double t_ms = f.eval(static_cast<double>(k));
        if (!std::isfinite(t_ms) || t_ms <= 1e-6) continue;
        const double e_tok = expected_tokens_for_k(k, alpha);
        const double tps   = e_tok / t_ms;
        if (tps > best_tps) {
            best_tps = tps;
            best_k   = k;
        }
    }
    return best_k;
}

void DraftPolicy::reset() {
    samples_.clear();
    acc_num_ = 0.0;
    acc_den_ = 0.0;
}

// -----------------------------------------------------------------------------
// #1280: 16-token Hy4 copy-draft verify support
// -----------------------------------------------------------------------------

uint32_t hy4_copy_draft_verify_window(uint32_t requested_drafts, uint32_t remaining_ctx) {
    if (remaining_ctx == 0u) return 0u;
    const uint32_t want = (requested_drafts == 0u) ? kHy4CopyDraftMax : requested_drafts;
    return std::min<uint32_t>(std::min<uint32_t>(want, kHy4CopyDraftMax), remaining_ctx);
}

// -----------------------------------------------------------------------------
// #2052: Tied token_embd.weight / output.weight deduplication
// -----------------------------------------------------------------------------

TiedEmbedDedupResult dedup_tied_embed_output(const q4::gguf_tensor *tok_embd,
                                             const q4::gguf_tensor *output_w) {
    TiedEmbedDedupResult res{};
    if (!tok_embd || !output_w) return res;
    if (tok_embd == output_w) {
        res.tied        = true;
        res.bytes_saved = tok_embd->nbytes;
        return res;
    }
    if (tok_embd->type != output_w->type || tok_embd->n_dims != output_w->n_dims ||
        tok_embd->nbytes != output_w->nbytes || tok_embd->nbytes == 0u) {
        return res;
    }
    for (uint32_t d = 0; d < tok_embd->n_dims; ++d) {
        if (tok_embd->ne[d] != output_w->ne[d]) return res;
    }
    if (tok_embd->data == output_w->data) {
        res.tied        = true;
        res.bytes_saved = output_w->nbytes;
        return res;
    }
    if (tok_embd->data && output_w->data &&
        std::memcmp(tok_embd->data, output_w->data, static_cast<size_t>(tok_embd->nbytes)) == 0) {
        res.tied        = true;
        res.bytes_saved = output_w->nbytes;
    }
    return res;
}

}  // namespace maya::draft
