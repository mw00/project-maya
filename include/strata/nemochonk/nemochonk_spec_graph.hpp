#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_spec_graph.hpp
//
// DMTP-5 + LiteTree + D-Cut Conditional Speculative Graph Architecture:
//   1. `DynamicDraftScreeningHead` (`51.0 MiB` L2 `32K MXFP4` + `kDraftCtxRows`
//      live context rows with on-the-fly rare-token injection & O(1) lookup)
//   2. `Dmtp5ConditionalGraphDrafter` (single-launch Conditional Graph across all
//      5 DMTP steps, `0.70f * dcut_min_cum_conf` & entropy gate, dual-threshold
//      `host_th`/`cum_th` + `SpinWait` + `draft_more()`, 8-gram Prompt-Lookup
//      Fast-Skip feeding adaptive batch draft policy, `first_needed_prompt_cell`,
//      and C1..C8 per-slot lazy ring stores sharing one fixed graph address)
//   3. `build_dmtp5_litetree_plan(...)` (`SpecTreePlan` with BS<=8 causal mask &
//      conv4_taps) + `GdpStateRingRollbackManager` (`5.75 MiB` anchor-immutable
//      GDP Rank-3 Householder Delta & Conv Ring)
//   4. `Philox4x32_10` + `OnGpuVerifyPacket` (exact 64 B) lossless SpecInfer
//      on-device greedy & stochastic verifier (`temp > 0, min_p = 0.005`)
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Portable `CODEC_MXFP4 = 9` Planar `[E2M1 | UE8M0]` Codec Helpers
// -----------------------------------------------------------------------------
namespace spec_detail {

inline constexpr float kMxfp4E2m1Lut[16] = {
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline constexpr int8_t kMxfp4DoubledInt8Lut[16] = {
     0, +1, +2, +3, +4, +6, +8, +12,
     0, -1, -2, -3, -4, -6, -8, -12
};

STRATA_NC_HD float ue8m0_to_scale(uint8_t e) noexcept {
    if (e == 255u) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

} // namespace spec_detail

STRATA_NC_HD void dequantize_mxfp4_planar(
    const uint8_t* weight_u8, // [M, K / 2]
    const uint8_t* scale_u8,  // [M, K / 32]
    size_t         M,
    size_t         K,
    float*         out_f32    // [M, K]
) noexcept {
    const size_t k_half = K / 2u;
    const size_t k_blk  = K / kMxfp4BlockWeights;
    for (size_t r = 0; r < M; ++r) {
        const uint8_t* w_row = weight_u8 + r * k_half;
        const uint8_t* s_row = scale_u8  + r * k_blk;
        float*         o_row = out_f32   + r * K;
        for (size_t b = 0; b < k_blk; ++b) {
            const float    sc = spec_detail::ue8m0_to_scale(s_row[b]);
            const uint8_t* wb = w_row + b * 16u;
            float*         ob = o_row + b * kMxfp4BlockWeights;
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t byte_v = wb[j];
                ob[2u * j + 0u] = mxfp4_nib_e2m1_f32(byte_v & 0x0Fu) * sc;
                ob[2u * j + 1u] = mxfp4_nib_e2m1_f32((byte_v >> 4) & 0x0Fu) * sc;
            }
        }
    }
}

STRATA_NC_HD void quantize_fp32_to_mxfp4_planar(
    const float* in_f32,        // [M, K] (`K % 32 == 0`)
    size_t       M,
    size_t       K,
    uint8_t*     out_weight_u8, // [M, K / 2]
    uint8_t*     out_scale_u8   // [M, K / 32]
) noexcept {
    constexpr float kThresh[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    const size_t n_blocks = (M * K) / kMxfp4BlockWeights;
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const float* x = in_f32 + blk * kMxfp4BlockWeights;
        float amax = 1e-30f;
        for (size_t i = 0; i < kMxfp4BlockWeights; ++i) {
            amax = std::max(amax, std::fabs(x[i]));
        }
        int e_base = static_cast<int>(std::ceil(std::log2(amax / 6.0f) + 127.0f));
        e_base = std::clamp(e_base, 1, 254);

        float   best_err = 1e38f;
        int     best_e   = e_base;
        uint8_t best_nib[32]{};

        for (int de = -1; de <= 1; ++de) {
            const int     e_cand = std::clamp(e_base + de, 0, 254);
            const float   sc     = std::ldexp(1.0f, e_cand - 127);
            const float   inv_sc = 1.0f / std::max(sc, 1e-38f);
            uint8_t       cand_nib[32]{};
            float         err = 0.0f;
            for (size_t i = 0; i < kMxfp4BlockWeights; ++i) {
                const float xn = std::fabs(x[i]) * inv_sc;
                uint8_t mag = 0u;
                while (mag < 7u && xn > kThresh[mag]) {
                    ++mag;
                }
                const uint8_t sgn = (x[i] < 0.0f) ? 0x08u : 0x00u;
                const uint8_t nib = static_cast<uint8_t>(mag | sgn);
                cand_nib[i] = nib;
                const float diff = x[i] - mxfp4_nib_e2m1_f32(nib) * sc;
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_e   = e_cand;
                std::memcpy(best_nib, cand_nib, 32u);
            }
        }
        out_scale_u8[blk] = static_cast<uint8_t>(best_e);
        uint8_t* dst_w = out_weight_u8 + blk * 16u;
        for (size_t j = 0; j < 16u; ++j) {
            dst_w[j] = static_cast<uint8_t>(best_nib[2u * j] | (best_nib[2u * j + 1u] << 4));
        }
    }
}

STRATA_NC_HD float mxfp4_row_dot_fp32(
    const uint8_t* w_e2m1_row,  // [K / 2]
    const uint8_t* s_ue8m0_row, // [K / 32]
    const float*   h_fp32,      // [K]
    size_t         K
) noexcept {
    const size_t n_blk = K / kMxfp4BlockWeights;
    float acc = 0.0f;
    for (size_t b = 0; b < n_blk; ++b) {
        const float half_sc = std::ldexp(1.0f, static_cast<int>(s_ue8m0_row[b]) - 128);
        const uint8_t* wb   = w_e2m1_row + b * 16u;
        const float*   hb   = h_fp32 + b * kMxfp4BlockWeights;
        float blk_dot = 0.0f;
        for (size_t j = 0; j < 16u; ++j) {
            const uint8_t byte_v = wb[j];
            const int8_t q0 = mxfp4_nib_doubled_i8(byte_v & 0x0Fu);
            const int8_t q1 = mxfp4_nib_doubled_i8((byte_v >> 4) & 0x0Fu);
            blk_dot += static_cast<float>(q0) * hb[2u * j + 0u]
                     + static_cast<float>(q1) * hb[2u * j + 1u];
        }
        acc += half_sc * blk_dot;
    }
    return acc;
}

// -----------------------------------------------------------------------------
// 2. `DynamicDraftScreeningHead` (`51.0 MiB` 32K MXFP4 + `kDraftCtxRows` Tail)
// -----------------------------------------------------------------------------
using RowExtractorFn = std::function<bool(uint32_t token_id, float* dst_fp32)>;

class DynamicDraftScreeningHead {
public:
    DynamicDraftScreeningHead() = default;

    // Initializes static `screen_vocab_size` MXFP4 rows + `dynamic_ctx_rows`
    // ring-evicted live context tail over `[0 .. full_vocab_size - 1]`.
    bool init(
        uint32_t       full_vocab_size,
        uint32_t       hidden_dim,
        uint32_t       screen_vocab_size,
        uint32_t       dynamic_ctx_rows,
        const int32_t* static_top_ids_i32, // [screen_vocab_size]
        const uint8_t* static_w_e2m1,      // [screen_vocab_size, hidden_dim / 2]
        const uint8_t* static_s_ue8m0      // [screen_vocab_size, hidden_dim / 32]
    );

    // Convenience initializer from packed planar `mtp_screen_head_mxfp4` blob
    // (`[E2M1 (V_s * K / 2) | UE8M0 (V_s * K / 32)]`).
    bool init_from_planar_blob(
        uint32_t       full_vocab_size,
        uint32_t       hidden_dim,
        uint32_t       screen_vocab_size,
        uint32_t       dynamic_ctx_rows,
        const int32_t* static_top_ids_i32,
        const uint8_t* planar_mxfp4_blob
    );

    // Synthetic/fixture initializer from `FP32` weights `[screen_vocab_size, hidden_dim]`.
    bool init_from_fp32(
        uint32_t       full_vocab_size,
        uint32_t       hidden_dim,
        uint32_t       screen_vocab_size,
        uint32_t       dynamic_ctx_rows,
        const int32_t* static_top_ids_i32,
        const float*   static_weights_fp32
    );

    void clear() noexcept;

    // Clears previous request's dynamic context tail and injects any prompt tokens
    // absent from the static `screen_vocab_size` table into `dynamic_ctx_rows`.
    size_t begin_request(
        const int32_t*        prompt_ids,
        size_t                n,
        const RowExtractorFn& extract_row
    );

    // Injects newly committed target tokens absent from the current table on the fly.
    size_t note_committed_tokens(
        const int32_t*        committed_ids,
        size_t                n,
        const RowExtractorFn& extract_row
    );

    // O(1) lookup returning row index in `[0 .. screen_vocab_size + dynamic_ctx_rows - 1]` or `-1`.
    int32_t lookup_row(int32_t token_id) const noexcept {
        if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_to_row_.size()) return -1;
        return vocab_to_row_[static_cast<size_t>(token_id)];
    }

    int32_t token_at_row(uint32_t row_idx) const noexcept {
        if (row_idx >= row_to_vocab_id_.size()) return -1;
        return row_to_vocab_id_[row_idx];
    }

    // Evaluates active static + occupied dynamic rows against hidden vector `h_fp32 [hidden_dim]`.
    // Returns number of active rows written to `out_logits` and `out_token_ids`.
    uint32_t project_logits(
        const float* h_fp32,
        float*       out_logits,
        int32_t*     out_token_ids = nullptr
    ) const noexcept;

    // Projects active rows and extracts sorted top-`k` Tekken token IDs, logits,
    // normalized softmax probabilities, and optional Shannon entropy (nats).
    uint32_t project_top_k(
        const float* h_fp32,
        uint32_t     k,
        int32_t*     out_tok_ids,
        float*       out_logits,
        float*       out_probs,
        float*       out_entropy_nats = nullptr,
        float        temperature = 1.0f
    ) const;

    bool     ready() const noexcept { return hidden_dim_ > 0u && screen_vocab_size_ > 0u; }
    uint32_t full_vocab_size() const noexcept { return full_vocab_size_; }
    uint32_t hidden_dim() const noexcept { return hidden_dim_; }
    uint32_t screen_vocab_size() const noexcept { return screen_vocab_size_; }
    uint32_t dynamic_ctx_rows() const noexcept { return dynamic_ctx_rows_; }
    uint32_t dynamic_occupied_rows() const noexcept { return dynamic_occupied_; }
    uint32_t active_rows() const noexcept { return screen_vocab_size_ + dynamic_occupied_; }

    size_t   static_bytes() const noexcept {
        return encoded_matrix_bytes(screen_vocab_size_, hidden_dim_, CODEC_MXFP4);
    }
    size_t   total_mxfp4_bytes() const noexcept {
        return w_e2m1_.size() + s_ue8m0_.size();
    }

    uint64_t static_hits() const noexcept { return static_hits_; }
    uint64_t dynamic_hits() const noexcept { return dynamic_hits_; }
    uint64_t dynamic_injections() const noexcept { return dynamic_injections_; }
    uint64_t dynamic_evictions() const noexcept { return dynamic_evictions_; }

    const uint8_t* w_e2m1_data() const noexcept { return w_e2m1_.data(); }
    const uint8_t* s_ue8m0_data() const noexcept { return s_ue8m0_.data(); }

private:
    size_t inject_tokens_impl(const int32_t* ids, size_t n, const RowExtractorFn& extract_row);
    void   clear_dynamic_slots() noexcept;

    uint32_t full_vocab_size_   = 0u;
    uint32_t hidden_dim_        = 0u;
    uint32_t screen_vocab_size_ = 0u;
    uint32_t dynamic_ctx_rows_  = 0u;
    uint32_t ring_cursor_       = 0u;
    uint32_t dynamic_occupied_  = 0u;

    uint64_t static_hits_        = 0u;
    uint64_t dynamic_hits_       = 0u;
    uint64_t dynamic_injections_ = 0u;
    uint64_t dynamic_evictions_  = 0u;

    std::vector<uint8_t> w_e2m1_;          // [screen + dyn, K / 2]
    std::vector<uint8_t> s_ue8m0_;         // [screen + dyn, K / 32]
    std::vector<int32_t> row_to_vocab_id_; // [screen + dyn]
    std::vector<int32_t> vocab_to_row_;    // [full_vocab_size] O(1) lookup (-1 = absent)
    std::vector<float>   row_fp32_tmp_;    // [hidden_dim] scratch
};

// -----------------------------------------------------------------------------
// 3. `DMTP-5 + LiteTree + D-Cut` Tree Builder & `5.75 MiB` `GDP` State Ring
// -----------------------------------------------------------------------------
inline constexpr uint64_t kProductionGdpRingSlotBytes  = 23552ull;
inline constexpr uint64_t kProductionGdpRingTotalBytes =
    32ull * static_cast<uint64_t>(kMaxSpecTreeNodes) * kProductionGdpRingSlotBytes;
static_assert(kProductionGdpRingTotalBytes == 6029312ull, "GDP circular ring must be exact 5.75 MiB");

struct DcutPolicy {
    uint32_t max_nodes           = kMaxSpecTreeNodes; // 8 full-VRAM; 3..5 PCIe
    float    entropy_cutoff      = 2.40f;             // nats
    float    min_cumulative_conf = 0.35f;             // cumulative survival floor
};

struct RunnerUpForkCandidate {
    uint32_t slot_depth;              // 1..5
    int32_t  token_id;                // Global Tekken ID
    float    delta_log_prob;          // log p(fork) - log p(primary) <= 0
    float    litetree_bilinear_score; // h_k^T U_lt e(v_fork)
};

struct SpecTreeNode {
    int32_t  token_id         = 0;
    int32_t  parent_idx       = -1;
    uint32_t depth            = 0u;
    float    cumulative_conf  = 1.0f;
    bool     is_primary_chain = true;
};

struct SpecTreePlan {
    uint32_t num_nodes = 0u;
    std::array<SpecTreeNode, kMaxSpecTreeNodes> nodes{};
    std::array<std::array<uint8_t, kMaxSpecTreeDepth>, kMaxSpecTreeNodes> ancestors{};
    std::array<std::array<uint8_t, kMaxSpecTreeNodes>, kMaxSpecTreeNodes> causal_mask{};
    std::array<uint8_t, kMaxSpecTreeNodes> causal_row_bits{};
    // `conv4_taps[u][0..3]`: negative `-3,-2,-1` index `conv_anchor[0,1,2]`,
    // non-negative `0..7` index tree node `a`'s `qkv_tap`.
    std::array<std::array<int8_t, 4>, kMaxSpecTreeNodes> conv4_taps{};
};

STRATA_NC_HD float score_litetree_confidence(
    float    delta_log_prob,
    float    slot_entropy,
    uint32_t slot_depth,
    float    bilinear_score
) noexcept {
    const float logit = 2.45f
                      + 1.15f * delta_log_prob
                      - 0.65f * slot_entropy
                      - 0.14f * static_cast<float>(slot_depth)
                      + 0.45f * bilinear_score;
    return 1.0f / (1.0f + std::exp(-logit));
}

inline void finalize_spec_tree_masks_and_taps(SpecTreePlan& plan) noexcept {
    for (uint32_t u = 0; u < plan.num_nodes; ++u) {
        plan.causal_mask[u].fill(0u);
        plan.causal_row_bits[u] = 0u;

        uint8_t  rev_chain[kMaxSpecTreeDepth]{};
        uint32_t len = 0u;
        int32_t  cur = static_cast<int32_t>(u);
        while (cur >= 0 && len < kMaxSpecTreeDepth) {
            rev_chain[len++] = static_cast<uint8_t>(cur);
            cur = plan.nodes[static_cast<size_t>(cur)].parent_idx;
        }
        plan.nodes[u].depth = (len > 0u) ? (len - 1u) : 0u;
        for (uint32_t i = 0; i < len; ++i) {
            const uint8_t anc = rev_chain[len - 1u - i];
            plan.ancestors[u][i] = anc;
            plan.causal_mask[u][anc] = 1u;
            plan.causal_row_bits[u] = static_cast<uint8_t>(plan.causal_row_bits[u] | (1u << anc));
        }
        for (int tap = 0; tap < 4; ++tap) {
            const int rel = static_cast<int>(len) - 4 + tap;
            if (rel < 0) {
                plan.conv4_taps[u][static_cast<size_t>(tap)] = static_cast<int8_t>(rel);
            } else {
                plan.conv4_taps[u][static_cast<size_t>(tap)] =
                    static_cast<int8_t>(plan.ancestors[u][static_cast<size_t>(rel)]);
            }
        }
    }
}

SpecTreePlan build_dmtp5_litetree_plan(
    int32_t                                   committed_anchor_token,
    const std::array<int32_t, 5>&             primary_chain_tokens,
    const std::array<float, 5>&               primary_slot_entropies,
    const std::array<float, 5>&               primary_bilinear_scores,
    const std::vector<RunnerUpForkCandidate>& fork_candidates,
    const DcutPolicy&                         policy = DcutPolicy{}
);

// -----------------------------------------------------------------------------
// 4. `Philox4x32_10` Counter-Based RNG & `64 B` `OnGpuVerifyPacket`
// -----------------------------------------------------------------------------
struct alignas(64) OnGpuVerifyPacket {
    uint32_t accepted_len;            // +0x00: number of accepted drafts (0..5)
    int32_t  accepted_tokens[6];      // +0x04: accepted draft tokens [0 .. accepted_len-1]
    int32_t  bonus_token;             // +0x1C: final target-verified bonus token
    uint8_t  accepted_tree_nodes[8];  // +0x20: root-to-accepted node path [0, n_1, ..., n_k]
    float    accepted_conf_sum;       // +0x28: sum of accepted LiteTree confidences
    uint32_t flags;                   // +0x2C: status/mode bitmask
    uint8_t  pad[16];                 // +0x30: zero pad to exact 64 bytes
};
static_assert(sizeof(OnGpuVerifyPacket) == 64, "OnGpuVerifyPacket must be exactly 64 bytes");

inline constexpr uint32_t kVerifyFlagStochastic     = 1u << 0;
inline constexpr uint32_t kVerifyFlagAllAccepted    = 1u << 1;
inline constexpr uint32_t kVerifyFlagTreeForkPicked = 1u << 2;

struct Philox4x32_10 {
    STRATA_NC_HD static std::array<uint32_t, 4> generate(
        uint64_t seed,
        uint64_t counter,
        uint32_t stream_id = 0u
    ) noexcept {
        uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFull);
        uint32_t c1 = static_cast<uint32_t>(counter >> 32);
        uint32_t c2 = stream_id;
        uint32_t c3 = 0x5BD1E995u;
        uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);

        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(c0);
            const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(c2);
            const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
            const uint32_t n1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
            const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
            const uint32_t n3 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
            c0 = n0;
            c1 = n1;
            c2 = n2;
            c3 = n3;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        return {c0, c1, c2, c3};
    }

    // Uniform float in [0.0f, 1.0f) using 24-bit IEEE-754 mantissa precision
    STRATA_NC_HD static float uniform_f32(
        uint64_t seed,
        uint64_t counter,
        uint32_t stream_id = 0u
    ) noexcept {
        const auto w = generate(seed, counter, stream_id);
        return static_cast<float>(w[0] >> 8) * (1.0f / 16777216.0f);
    }
};

struct DraftNodeProposal {
    static constexpr uint32_t kMaxDraftDistTop = 64u;
    uint32_t num_entries = 0u; // 0 = point-mass q(draft_tok) = 1.0
    std::array<int32_t, kMaxDraftDistTop> token_ids{};
    std::array<float,   kMaxDraftDistTop> probs{};
};

struct OnGpuVerifyConfig {
    float    temperature = 0.0f;   // 0.0f = exact greedy; > 0 = lossless SpecInfer
    float    min_p       = 0.005f;
    float    top_p       = 1.0f;
    uint32_t top_k       = 0u;     // 0 = full min_p support
    uint64_t seed        = 1ull;
    uint64_t counter     = 0ull;
};

class OnGpuSpecVerifier {
public:
    // Executes exact greedy OR lossless SpecInfer rejection/residual verification
    // over `target_logits [plan.num_nodes, vocab_size]` completely on-device (or
    // host simulator), returning ONLY the compact 64-byte `OnGpuVerifyPacket`.
    OnGpuVerifyPacket verify_tree(
        const SpecTreePlan&                             plan,
        const float*                                    target_logits, // [plan.num_nodes, vocab_size]
        size_t                                          vocab_size,
        const std::array<DraftNodeProposal, kMaxSpecTreeNodes>* draft_dists, // nullable
        const OnGpuVerifyConfig&                        cfg
    ) const;
};

// -----------------------------------------------------------------------------
// 5. `GdpStateRingRollbackManager` (`5.75 MiB` Anchor-Immutable Delta Ring)
// -----------------------------------------------------------------------------
class GdpStateRingRollbackManager {
public:
    static constexpr uint32_t kGdpNumHeads     = 24u;
    static constexpr uint32_t kGdpKeyDim       = 128u;
    static constexpr uint32_t kGdpValDim       = 64u;
    static constexpr uint32_t kGdpHouseholderP = 3u;

    explicit GdpStateRingRollbackManager(
        uint32_t num_gdp_layers = 32u,
        uint32_t num_heads      = kGdpNumHeads,
        uint32_t conv_channels  = 16896u
    );

    void reset() noexcept;

    // Evaluates `layer_slot` across all `BS = plan.num_nodes` tree nodes WITHOUT
    // mutating `s_anchor_` or `conv_anchor_`.
    void verify_layer_tree_forward(
        uint32_t            layer_slot,
        const SpecTreePlan& plan,
        const float*        q_tree,       // [BS, H, 128]
        const float*        k_tree,       // [BS, H, 3, 128]
        const float*        v_tree,       // [BS, H, 3, 64]
        const float*        beta_tree,    // [BS, H, 3]
        const float*        decay_tree,   // [BS, H]
        const float*        qkv_pre_conv, // [BS, conv_channels] or nullptr
        float*              out_tree      // [BS, H, 64]
    ) noexcept;

    // Commits ONLY `accepted_nodes = [0, n_1, ..., n_k]` into `s_anchor_` and
    // `conv_anchor_` in O(1), discarding rejected sibling forks with 0 copy overhead.
    void commit_accepted_path(const std::vector<uint32_t>& accepted_nodes) noexcept;
    void commit_accepted_path(const uint8_t* nodes, size_t count) noexcept;
    void commit_from_verify_packet(const OnGpuVerifyPacket& pkt) noexcept;

    void rollback_to_anchor() noexcept { has_uncommitted_tree_ = false; }

    const float* s_anchor_ptr(uint32_t layer_slot, uint32_t head) const noexcept {
        return s_anchor_.data() +
               (static_cast<size_t>(layer_slot) * num_heads_ + head) * (kGdpValDim * kGdpKeyDim);
    }
    float* s_anchor_ptr(uint32_t layer_slot, uint32_t head) noexcept {
        return s_anchor_.data() +
               (static_cast<size_t>(layer_slot) * num_heads_ + head) * (kGdpValDim * kGdpKeyDim);
    }
    const float* conv_anchor_layer_ptr(uint32_t layer_slot) const noexcept {
        return conv_anchor_.data() + static_cast<size_t>(layer_slot) * conv_channels_ * 3u;
    }

    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t num_heads() const noexcept { return num_heads_; }
    uint32_t conv_channels() const noexcept { return conv_channels_; }
    uint64_t production_ring_bytes() const noexcept { return kProductionGdpRingTotalBytes; }

private:
    uint32_t ring_slot(uint32_t tree_node_idx) const noexcept {
        return (ring_base_ + tree_node_idx) % kMaxSpecTreeNodes;
    }
    float* decay_ptr(uint32_t l, uint32_t slot, uint32_t h) noexcept {
        return &ring_decay_[(static_cast<size_t>(l) * kMaxSpecTreeNodes + slot) * num_heads_ + h];
    }
    float* k_ptr(uint32_t l, uint32_t slot, uint32_t h) noexcept {
        return ring_k_.data() +
               ((static_cast<size_t>(l) * kMaxSpecTreeNodes + slot) * num_heads_ + h) * (3u * kGdpKeyDim);
    }
    float* delta_ptr(uint32_t l, uint32_t slot, uint32_t h) noexcept {
        return ring_delta_.data() +
               ((static_cast<size_t>(l) * kMaxSpecTreeNodes + slot) * num_heads_ + h) * (3u * kGdpValDim);
    }
    float* qkv_tap_ptr(uint32_t l, uint32_t slot) noexcept {
        return ring_qkv_tap_.data() +
               (static_cast<size_t>(l) * kMaxSpecTreeNodes + slot) * conv_channels_;
    }

    uint32_t num_layers_;
    uint32_t num_heads_;
    uint32_t conv_channels_;
    uint32_t ring_base_            = 0u;
    bool     has_uncommitted_tree_ = false;

    std::vector<float> s_anchor_;
    std::vector<float> conv_anchor_;
    std::vector<float> ring_decay_;
    std::vector<float> ring_k_;
    std::vector<float> ring_delta_;
    std::vector<float> ring_qkv_tap_;
};

// -----------------------------------------------------------------------------
// 6. `Dmtp5ConditionalGraphDrafter` (Single-Launch Conditional Graph + C1..C8)
// -----------------------------------------------------------------------------
struct Dmtp5DrafterConfig {
    uint32_t dim                  = 3072u;
    uint32_t lora_rank            = 64u;
    uint32_t litetree_proj_dim    = 64u;
    uint32_t mtp_window           = 2048u;
    float    dcut_entropy_thresh  = 2.40f;
    float    dcut_min_cum_conf    = 0.35f; // Device gate = 0.70f * dcut_min_cum_conf
    float    host_th              = 0.50f; // Tighter SpinWait host harvest threshold
    float    cum_th               = 0.35f; // Looser opportunistic draft_more() threshold
    uint32_t prompt_lookup_ngram  = 8u;    // 8-token prompt lookup fast-skip length
    uint32_t num_slots            = kMaxRunningSlots; // C1..C8 continuous batching
    uint32_t dcut_max_nodes       = kMaxSpecTreeNodes;
};

struct alignas(64) PinnedDraftOutput {
    volatile int32_t  tokens[5]{-1, -1, -1, -1, -1};
    volatile float    probs[5]{};
    volatile float    entropies[5]{};
    volatile float    cum_conf[5]{};
    volatile int32_t  runner_up_tokens[5]{-1, -1, -1, -1, -1};
    volatile float    runner_up_delta_lp[5]{};
    volatile float    runner_up_bilinear[5]{};
    volatile uint32_t device_steps_executed = 0u;
    volatile uint32_t cond_handles_mask     = 0u; // bit j == cond_handles[j]
    volatile uint32_t done_flag             = 0u;
};

struct DraftHarvestResult {
    uint32_t               count                 = 0u; // harvested steps (0..5)
    uint32_t               host_waited_steps     = 0u; // steps harvested via SpinWait >= host_th
    uint32_t               opportunistic_steps   = 0u; // extra steps swept by draft_more() >= cum_th
    bool                   used_prompt_lookup    = false;
    bool                   graph_launched        = false;
    std::array<int32_t, 5> tokens{};
    std::array<float,   5> probs{};
    std::array<float,   5> entropies{};
    std::array<float,   5> cum_conf{};
    std::vector<RunnerUpForkCandidate> forks;
};

struct AdaptiveBatchDraftPolicy {
    double   mtp_accept_ema                = 0.78;
    double   lookup_accept_ema             = 0.85;
    uint64_t total_windows                 = 0u;
    uint64_t mtp_windows                   = 0u;
    uint64_t lookup_skipped_windows        = 0u;
    uint64_t total_drafts_proposed         = 0u;
    uint64_t total_drafts_accepted         = 0u;
    uint64_t lookup_drafts_proposed        = 0u;
    uint64_t lookup_drafts_accepted        = 0u;
    std::array<uint32_t, kMaxRunningSlots> slot_draft_cap{5u, 5u, 5u, 5u, 5u, 5u, 5u, 5u};

    void observe_outcome(
        uint32_t slot_id,
        bool     used_lookup_skip,
        uint32_t drafted,
        uint32_t accepted,
        double   round_ms = 0.0
    ) noexcept;

    uint32_t recommended_steps(uint32_t slot_id) const noexcept;
};

class Dmtp5ConditionalGraphDrafter {
public:
    static constexpr float kDeviceCutoffScale = 0.70f;

    Dmtp5ConditionalGraphDrafter();
    ~Dmtp5ConditionalGraphDrafter();
    Dmtp5ConditionalGraphDrafter(Dmtp5ConditionalGraphDrafter&&) noexcept;
    Dmtp5ConditionalGraphDrafter& operator=(Dmtp5ConditionalGraphDrafter&&) noexcept;
    Dmtp5ConditionalGraphDrafter(const Dmtp5ConditionalGraphDrafter&) = delete;
    Dmtp5ConditionalGraphDrafter& operator=(const Dmtp5ConditionalGraphDrafter&) = delete;

    // Initializes drafter projections (`CODEC_MXFP4` planar weights + Pass-2 rank-64 LoRA)
    // and binds the `DynamicDraftScreeningHead` + single fixed working graph arena.
    bool init_synthetic(
        const Dmtp5DrafterConfig&  cfg,
        DynamicDraftScreeningHead* screen_head,
        uint64_t                   seed = 20261218ull
    );

    bool init_with_mxfp4_weights(
        const Dmtp5DrafterConfig&  cfg,
        DynamicDraftScreeningHead* screen_head,
        const uint8_t*             pass1_w_e2m1,  // [dim, dim / 2]
        const uint8_t*             pass1_s_ue8m0, // [dim, dim / 32]
        const uint8_t*             lora_a_e2m1,   // [4, dim, lora_rank / 2] or nullptr
        const uint8_t*             lora_a_ue8m0,  // [4, dim, lora_rank / 32] or nullptr
        const uint8_t*             lora_b_e2m1,   // [4, lora_rank, dim / 2] or nullptr
        const uint8_t*             lora_b_ue8m0,  // [4, lora_rank, dim / 32] or nullptr
        const float*               slot_pos_emb   // [4, dim] or nullptr
    );

    void reset() noexcept;

    // Skips computing MTP KV for early prompt cells `pos < prompt_len - mtp_window - 64`
    // during long `32K..256K` prefills.
    static constexpr size_t first_needed_prompt_cell(
        size_t prompt_len,
        size_t mtp_window
    ) noexcept {
        if (mtp_window == 0u) return 0u;
        const size_t keep = mtp_window + 64u;
        return (prompt_len > keep) ? (prompt_len - keep) : 0u;
    }

    size_t first_needed_cell(size_t prompt_len) const noexcept {
        return first_needed_prompt_cell(prompt_len, cfg_.mtp_window);
    }

    // Per-slot lazy ring store binding for `C1..C8` continuous batching:
    // all 8 slots share ONE fixed working graph address (`working_arena_`).
    bool bind_slot_store(uint32_t slot_id, bool lazy = true);
    bool is_slot_allocated(uint32_t slot_id) const noexcept;
    uintptr_t fixed_working_graph_address() const noexcept;

    // Defers uncommitted/catchup KV rows into `slot_id`'s lazy store without launching a graph.
    bool defer_catchup_rows(
        uint32_t       slot_id,
        const int32_t* token_ids,
        const float*   hidden_rows, // [count, dim]
        size_t         count
    );
    size_t deferred_catchup_count(uint32_t slot_id) const noexcept;
    bool   flush_deferred_catchup(uint32_t slot_id);

    // 8-token prompt lookup fast-skip detector
    static bool find_prompt_lookup_match(
        const int32_t*        history,
        size_t                n,
        uint32_t              ngram_len,
        uint32_t              max_drafts,
        std::vector<int32_t>& out_drafts
    );

    // Dual-threshold harvest configuration (`host_th` for SpinWait, `cum_th` for draft_more())
    void set_harvest_thresholds(float host_th, float cum_th) noexcept {
        cfg_.host_th = host_th;
        cfg_.cum_th  = cum_th;
    }

    // Launches the single Conditional Graph (or fast-skips if an 8-token prompt lookup hits),
    // executes dual-threshold host harvest (`SpinWait` down to `host_th` + zero-wait `draft_more()`
    // down to `cum_th`), and returns harvested drafts + runner-up `LiteTree` forks.
    bool draft_for_slot(
        uint32_t            slot_id,
        int32_t             anchor_token,
        const float*        h_target,       // [dim]
        const int32_t*      history_tokens, // optional full/suffix history for 8-gram lookup
        size_t              history_len,
        DraftHarvestResult& out_result
    );

    // Low-level single-launch Conditional Graph execution (`step 0 -> IF cond[1..4]`)
    // writing into the volatile `PinnedDraftOutput` buffer without host round-trips.
    bool launch_conditional_graph(
        uint32_t     slot_id,
        int32_t      anchor_token,
        const float* h_target,
        uint32_t     max_steps = 5u
    );

    // Spins on volatile `PinnedDraftOutput` up to `host_th`
    bool SpinWait(uint32_t step_idx) const noexcept;
    bool harvest_host(DraftHarvestResult& out_result) const;
    // Zero-wait opportunistic sweep of any extra already-completed steps >= `cum_th`
    uint32_t draft_more(DraftHarvestResult& out_result) const;

    // Feeds ALL window outcomes — including prompt-lookup fast-skip rounds — into
    // `AdaptiveBatchDraftPolicy` so lookup acceptance rates never freeze.
    void observe_verify_outcome(
        uint32_t slot_id,
        bool     used_lookup_skip,
        uint32_t drafted,
        uint32_t accepted,
        double   round_ms = 0.0
    ) noexcept;

    // Convenience helper assembling a `SpecTreePlan` directly from `DraftHarvestResult`
    SpecTreePlan build_litetree_from_harvest(
        int32_t                   committed_anchor_token,
        const DraftHarvestResult& harvest,
        const DcutPolicy&         policy = DcutPolicy{}
    ) const;

    const Dmtp5DrafterConfig&       config() const noexcept { return cfg_; }
    const AdaptiveBatchDraftPolicy& adaptive_policy() const noexcept { return policy_; }
    const PinnedDraftOutput&        pinned_output() const noexcept { return *pinned_out_; }
    uint32_t                        active_slot_id() const noexcept { return active_slot_id_; }
    bool                            conditional_graph_captured() const noexcept { return cond_graph_ready_; }
    uint64_t                        conditional_graph_launches() const noexcept { return graph_launches_; }
    uint64_t                        prompt_lookup_skips() const noexcept { return lookup_skips_; }

private:
    struct GraphState;
    struct SlotRingStore {
        bool                 allocated = false;
        uint32_t             cursor    = 0u;
        uint32_t             filled    = 0u;
        std::vector<float>   kv_ring;
        std::vector<int32_t> deferred_tokens;
        std::vector<float>   deferred_hidden;
    };

    bool ensure_slot_allocated(uint32_t slot_id);
    void sync_slot_into_working_arena(uint32_t slot_id);
    void sync_working_arena_back_to_slot(uint32_t slot_id);
    void run_device_conditional_step(
        uint32_t     step_idx,
        const float* in_h,
        int32_t      in_tok,
        float*       out_h,
        float&       cum_conf_io
    );

    Dmtp5DrafterConfig               cfg_{};
    DynamicDraftScreeningHead*       screen_head_ = nullptr;
    std::unique_ptr<GraphState>      graph_state_;
    std::unique_ptr<PinnedDraftOutput> pinned_out_;

    // Planar CODEC_MXFP4 drafter projections (`Pass 1` M=1 + `Pass 2` 4-slot rank-64 LoRA)
    std::vector<uint8_t> pass1_w_e2m1_;
    std::vector<uint8_t> pass1_s_ue8m0_;
    std::vector<uint8_t> lora_a_e2m1_;
    std::vector<uint8_t> lora_a_ue8m0_;
    std::vector<uint8_t> lora_b_e2m1_;
    std::vector<uint8_t> lora_b_ue8m0_;
    std::vector<float>   slot_pos_emb_;
    std::vector<float>   litetree_proj_;

    // Single fixed working graph arena shared across C1..C8 slots
    std::vector<float>   working_kv_ring_;
    std::vector<float>   working_h_cur_;
    std::vector<float>   working_h_next_;
    std::vector<float>   working_logits_;

    std::array<SlotRingStore, kMaxRunningSlots> slot_stores_{};
    uint32_t                 active_slot_id_   = 0u;
    bool                     cond_graph_ready_ = false;
    uint64_t                 graph_launches_   = 0u;
    uint64_t                 lookup_skips_     = 0u;
    AdaptiveBatchDraftPolicy policy_{};
};

} // namespace strata::nemochonk
