#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_bitplane_head.hpp
//
// Progressive Split Bit-Plane `CODEC_S8_K` LM Head for Strata NemoChonk:
//   - Plane H4 (`4 bpw`, 384 MiB @ 262K x 3072): q_hi4 = (q >> 4) in [-8..+7]
//   - Plane M2 (`2 bpw`, 192 MiB @ 262K x 3072): q_mid2 = (q >> 2) & 0x03 in [0..3]
//   - Plane L2 (`2 bpw`, 192 MiB @ 262K x 3072): q_lo2  = q & 0x03 in [0..3]
//
// Exact Decomposition Identities (0.0 ULP for all int8_t q in [-128..+127]):
//   Mode 1 (4b + 4b, C1 decode):
//     q_lo  = 4 * q_mid2 + q_lo2 in [0..15],  q_lo_c = float(q_lo) - 7.5f
//     q    == 16 * q_hi4 + 7.5f + q_lo_c,     |q_lo_c| <= 7.5f
//     UB_1(v) = 7.5f * sum_g eff_{v,g} * ||h_g||_1
//
//   Mode 2 (6b + 2b, LiteTree / C2..C8 wide verify windows, <= 3 CTAs/SM):
//     q_hi6 = 4 * q_hi4 + q_mid2 == (q >> 2) in [-32..+31]
//     q_lo2_c = float(q_lo2) - 1.5f
//     q    == 4 * q_hi6 + 1.5f + q_lo2_c,     |q_lo2_c| <= 1.5f (5x tighter UB!)
//     UB_2(v) = 1.5f * sum_g eff_{v,g} * ||h_g||_1
//
// Both modes guarantee mathematically ZERO missed min_p survivors (`0` false
// negatives) while sharing the exact same 8-bit progressive weight planes!
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace strata::nemochonk {

namespace bitplane_detail {

STRATA_NC_HD float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 15u + 1u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

STRATA_NC_HD uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t b    = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((b >> 16) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift    = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t sticky   = (mant & (half_bit - 1u)) | ((mant >> shift) & 1u);
        uint32_t m16 = mant >> shift;
        if ((mant & half_bit) && sticky) ++m16;
        return static_cast<uint16_t>(sign | m16);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky    = (mant & 0x00000FFFu) | ((mant >> 13) & 1u);
    uint32_t m16 = mant >> 13;
    int32_t  e16 = exp;
    if ((mant & round_bit) && sticky) {
        ++m16;
        if (m16 == 0x0400u) {
            m16 = 0u;
            ++e16;
            if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(e16) << 10) | static_cast<uint16_t>(m16));
}

} // namespace bitplane_detail

// -----------------------------------------------------------------------------
// 1. Standard `CODEC_S8_K` (262 B / 256w) Pack / Unpack / Dot Helpers
// -----------------------------------------------------------------------------
inline void pack_s8k_row_from_fp32(
    const float* w_row,   // [dim] (`dim % 256 == 0`)
    size_t       dim,
    uint8_t*     out_s8k  // [(dim / 256) * 262]
) noexcept {
    const size_t n_sb = dim / kSuperblockWeights;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const float* wb = w_row + sb * kSuperblockWeights;
        uint8_t*     bp = out_s8k + sb * 262u;

        float amax_sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float amax_sb = 0.0f;
        for (size_t g = 0; g < 4u; ++g) {
            float m = 0.0f;
            for (size_t j = 0; j < kSubgroupWeights; ++j) {
                m = std::max(m, std::fabs(wb[g * kSubgroupWeights + j]));
            }
            amax_sub[g] = m;
            amax_sb = std::max(amax_sb, m);
        }

        const uint16_t d_f16 = bitplane_detail::fp32_to_fp16(amax_sb / 127.0f);
        const float    d_eff = bitplane_detail::fp16_to_fp32(d_f16);
        std::memcpy(bp, &d_f16, sizeof(uint16_t));

        uint8_t u[4]{};
        const float denom = (amax_sb > 0.0f) ? amax_sb : 1.0f;
        for (size_t g = 0; g < 4u; ++g) {
            int ug = static_cast<int>(std::lround((amax_sub[g] / denom) * 255.0f));
            ug = std::clamp(ug, 0, 255);
            if (amax_sub[g] > 0.0f && ug == 0) ug = 1;
            u[g] = static_cast<uint8_t>(ug);
            bp[2u + g] = u[g];
        }

        int8_t* q_dst = reinterpret_cast<int8_t*>(bp + 6u);
        for (size_t g = 0; g < 4u; ++g) {
            const float eff = d_eff * (static_cast<float>(u[g]) / 255.0f);
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            for (size_t j = 0; j < kSubgroupWeights; ++j) {
                int qi = static_cast<int>(std::lround(wb[g * kSubgroupWeights + j] * inv));
                qi = std::clamp(qi, -127, 127);
                q_dst[g * kSubgroupWeights + j] = static_cast<int8_t>(qi);
            }
        }
    }
}

STRATA_NC_HD void unpack_s8k_row_to_fp32(
    const uint8_t* s8k_row, // [(dim / 256) * 262]
    size_t         dim,
    float*         out_fp32 // [dim]
) noexcept {
    const size_t n_sb = dim / kSuperblockWeights;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = s8k_row + sb * 262u;
        uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, bp, sizeof(uint16_t));
        const float d_eff = bitplane_detail::fp16_to_fp32(d_f16);
        const int8_t* q = reinterpret_cast<const int8_t*>(bp + 6u);
        for (size_t g = 0; g < 4u; ++g) {
            const float eff = d_eff * (static_cast<float>(bp[2u + g]) / 255.0f);
            float* dst = out_fp32 + sb * kSuperblockWeights + g * kSubgroupWeights;
            const int8_t* qg = q + g * kSubgroupWeights;
            for (size_t j = 0; j < kSubgroupWeights; ++j) {
                dst[j] = eff * static_cast<float>(qg[j]);
            }
        }
    }
}

STRATA_NC_HD float s8k_row_exact_dot_fp32(
    const uint8_t* s8k_row, // [(dim / 256) * 262]
    const float*   h,       // [dim]
    size_t         dim
) noexcept {
    const size_t n_sb = dim / kSuperblockWeights;
    float total = 0.0f;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = s8k_row + sb * 262u;
        uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, bp, sizeof(uint16_t));
        const float d_eff = bitplane_detail::fp16_to_fp32(d_f16);
        const int8_t* q = reinterpret_cast<const int8_t*>(bp + 6u);
        for (size_t g = 0; g < 4u; ++g) {
            const float eff = d_eff * (static_cast<float>(bp[2u + g]) / 255.0f);
            const float*  hg = h + sb * kSuperblockWeights + g * kSubgroupWeights;
            const int8_t* qg = q + g * kSubgroupWeights;
            float sub_dot = 0.0f;
            for (size_t j = 0; j < kSubgroupWeights; ++j) {
                sub_dot += static_cast<float>(qg[j]) * hg[j];
            }
            total += eff * sub_dot;
        }
    }
    return total;
}

// -----------------------------------------------------------------------------
// 2. Progressive Bit-Plane LM Head Types & Certification Structures
// -----------------------------------------------------------------------------
enum class BitplaneMode : uint8_t {
    Auto       = 0, // Mode1_4b4b for M == 1; Mode2_6b2b for M >= 2 (LiteTree / C2..C8)
    Mode1_4b4b = 1, // Split 4-bit + 4-bit Hi/Lo (384 MiB Pass 1 @ 262K x 3072)
    Mode2_6b2b = 2, // Exact 6-bit + 2-bit Short-List (5x tighter UB, <= 3 CTAs/SM)
};

struct BitplaneEvalStats {
    BitplaneMode mode_used               = BitplaneMode::Mode1_4b4b;
    size_t       batch_rows              = 1;
    size_t       vocab_rows              = 0;
    size_t       pass2_evaluated_rows    = 0;
    double       pass2_fraction          = 0.0;
    double       effective_bpw           = 0.0;
    uint32_t     producer_ctas_launched  = 0;
    uint32_t     max_ctas_per_sm_applied = 0;
};

struct BitplaneCertificationReport {
    BitplaneMode mode                        = BitplaneMode::Mode1_4b4b;
    size_t       num_vectors_tested          = 0;
    size_t       vocab_size                  = 0;
    size_t       hidden_dim                  = 0;
    float        min_p                       = 0.005f;
    float        temperature                 = 1.0f;
    size_t       total_missed_minp_survivors = 0;
    size_t       top1_exact_matches          = 0;
    double       avg_pass2_fraction          = 0.0;
    double       avg_pruned_fraction         = 0.0;
    float        max_survivor_abs_err        = 0.0f;
};

// -----------------------------------------------------------------------------
// 3. `ProgressiveBitplaneLmHead`
// -----------------------------------------------------------------------------
class ProgressiveBitplaneLmHead {
public:
    static constexpr uint32_t kMaxMode2ProducerCtasPerSm = 3u;
    static constexpr uint32_t kDefaultSimSmCount         = 64u;

    ProgressiveBitplaneLmHead();
    ~ProgressiveBitplaneLmHead();
    ProgressiveBitplaneLmHead(ProgressiveBitplaneLmHead&&) noexcept;
    ProgressiveBitplaneLmHead& operator=(ProgressiveBitplaneLmHead&&) noexcept;
    ProgressiveBitplaneLmHead(const ProgressiveBitplaneLmHead&) = delete;
    ProgressiveBitplaneLmHead& operator=(const ProgressiveBitplaneLmHead&) = delete;

    // Decomposes contiguous `CODEC_S8_K` matrix `[vocab_size, hidden_dim]` (`262 B / 256w`)
    // into progressive bit-planes:
    //   - `plane_hi4_`  (`4 bpw`): biased signed 4-bit `(q >> 4) + 8`
    //   - `plane_mid2_` (`2 bpw`): unsigned 2-bit `(q >> 2) & 0x03`
    //   - `plane_lo2_`  (`2 bpw`): unsigned 2-bit `q & 0x03`
    //   - `eff_scales_` (`FP32` `[vocab_size, hidden_dim / 64]`)
    bool init_from_s8k_bytes(
        const uint8_t* s8k_raw,
        size_t         vocab_size,
        size_t         hidden_dim,
        bool           upload_device = true
    );

    // Convenience helper: packs `w_fp32` `[vocab_size, hidden_dim]` to `CODEC_S8_K`
    // and initializes progressive bit-planes.
    bool init_from_fp32_weights(
        const float* w_fp32,
        size_t       vocab_size,
        size_t       hidden_dim,
        bool         upload_device = true
    );

    void clear() noexcept;

    // Mode 1: Split `4-Bit + 4-Bit` Hi/Lo Cauchy-Schwarz (`L1-Linf` Holder) `min_p`-Lossless Screen
    BitplaneEvalStats evaluate_mode1_4b4b(
        const float*          h,           // [hidden_dim]
        float*                out_logits,  // [vocab_size]
        std::vector<uint8_t>& pass2_mask,  // [vocab_size]
        float                 min_p = 0.005f,
        float                 temperature = 1.0f
    ) const;

    // Mode 2: Exact `6-Bit + 2-Bit` Short-List Screen (`5x` tighter bound, bounded <= 3 CTAs/SM)
    BitplaneEvalStats evaluate_mode2_6b2b(
        const float*          h,           // [hidden_dim]
        float*                out_logits,  // [vocab_size]
        std::vector<uint8_t>& pass2_mask,  // [vocab_size]
        float                 min_p = 0.005f,
        float                 temperature = 1.0f,
        uint32_t              sm_count = 0u
    ) const;

    // Unified single-vector 2-pass evaluation supporting either Mode 1 or Mode 2
    BitplaneEvalStats evaluate_two_pass_min_p(
        const float*          h,
        float*                out_logits,
        std::vector<uint8_t>& pass2_mask,
        float                 min_p = 0.005f,
        float                 temperature = 1.0f,
        BitplaneMode          mode = BitplaneMode::Mode1_4b4b
    ) const;

    // Multi-row batch / LiteTree window evaluation (`C2..C8` / `BS=8` verify):
    // `BitplaneMode::Auto` selects `Mode1_4b4b` for `batch_rows == 1` and `Mode2_6b2b` for `batch_rows >= 2`.
    BitplaneEvalStats evaluate_batch_min_p(
        const float* h_batch,                        // [batch_rows, hidden_dim]
        size_t       batch_rows,
        float*       out_logits_batch,               // [batch_rows, vocab_size]
        uint8_t*     out_pass2_mask_batch = nullptr, // optional [batch_rows, vocab_size]
        float        min_p = 0.005f,
        float        temperature = 1.0f,
        BitplaneMode mode = BitplaneMode::Auto,
        uint32_t     sm_count = 0u
    ) const;

    // Row gather helper used by `DynamicDraftScreeningHead` / `DMTP-5` to extract an exact
    // dequantized `FP32` vocabulary row `[hidden_dim]` from `output.weight` on the fly.
    bool extract_exact_vocab_row_fp32(uint32_t token_id, float* dst_row) const noexcept;

    // Optional hardware stream binding (`cudaStream_t` / `hipStream_t` passed opaquely)
    void set_native_stream(void* stream) noexcept;
    void set_simulated_sm_count(uint32_t sm_count) noexcept;

    bool   ready() const noexcept { return vocab_size_ > 0u && hidden_dim_ > 0u; }
    size_t vocab_size() const noexcept { return vocab_size_; }
    size_t hidden_dim() const noexcept { return hidden_dim_; }
    size_t num_superblocks_per_row() const noexcept { return num_sb_row_; }
    size_t num_subgroups() const noexcept { return num_groups_; }

    size_t plane_hi4_bytes() const noexcept { return q_hi4_packed_.size(); }
    size_t plane_mid2_bytes() const noexcept { return q_mid2_packed_.size(); }
    size_t plane_lo2_bytes() const noexcept { return q_lo2_packed_.size(); }
    size_t eff_scales_bytes() const noexcept { return eff_scales_.size() * sizeof(float); }
    size_t total_bytes() const noexcept {
        return q_hi4_packed_.size() + q_mid2_packed_.size() + q_lo2_packed_.size() + eff_scales_bytes();
    }

    const float*   eff_scales_data() const noexcept { return eff_scales_.data(); }
    const uint8_t* plane_hi4_data() const noexcept { return q_hi4_packed_.data(); }
    const uint8_t* plane_mid2_data() const noexcept { return q_mid2_packed_.data(); }
    const uint8_t* plane_lo2_data() const noexcept { return q_lo2_packed_.data(); }

private:
    struct DeviceState;
    std::unique_ptr<DeviceState> dev_;

    size_t   vocab_size_   = 0;
    size_t   hidden_dim_   = 0;
    size_t   num_sb_row_   = 0;
    size_t   num_groups_   = 0;
    uint32_t sim_sm_count_ = kDefaultSimSmCount;

    std::vector<float>   eff_scales_;    // [V, K / 64]
    std::vector<uint8_t> q_hi4_packed_;  // [V, K / 2] (4 bpw: (q >> 4) + 8)
    std::vector<uint8_t> q_mid2_packed_; // [V, K / 4] (2 bpw: (q >> 2) & 0x03)
    std::vector<uint8_t> q_lo2_packed_;  // [V, K / 4] (2 bpw: q & 0x03)
};

// -----------------------------------------------------------------------------
// 4. Oracle Verification Helper (`0` False Negatives Under `min_p`)
// -----------------------------------------------------------------------------
BitplaneCertificationReport certify_zero_false_negatives(
    const ProgressiveBitplaneLmHead& bitplane_head,
    const uint8_t*                   s8k_raw,
    const float*                     h_batch,     // [num_vecs, hidden_dim]
    size_t                           num_vecs,
    float                            min_p = 0.005f,
    float                            temperature = 1.0f,
    BitplaneMode                     mode = BitplaneMode::Mode1_4b4b
);

} // namespace strata::nemochonk
