// include/strata/core/mtp_head_rule.hpp - the bytes of one row of the MTP draft head's subset buffer (src/core/mtp.cpp bind / make_q4_head).
//
// #5841: --mtp-q4 head|all rewrites the gathered subset in place as Q4_0 rows (n_embd / 32 * 18 bytes).  The buffer was sized for the head's own row, and a
// head in IQ4_XS (n_embd / 256 * 136 bytes: 1,360 against Q4_0's 1,440 at n_embd 2560) has the narrower row, so the host-to-device copy wrote 8.1 MiB past
// the buffer ("mtp: writing the draft head", exit 1).  The buffer takes the wider of the two rows.  Pure: no GPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {

/// the bytes a subset row needs: the head's own row, or the Q4_0 row when --mtp-q4 rewrites the subset (and n_embd is a multiple of 32), whichever is wider
inline int64_t mtp_draft_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) {
    const int64_t q4_row = (q4_head && n_embd > 0 && n_embd % 32 == 0) ? (n_embd / 32) * 18 : 0;
    return std::max(head_row_bytes, q4_row);
}

/// Detects the Tier-0 (base English/code + special) prefix length of a sorted-tier draft_vocab.bin.
/// Multi-script vocab files append script tiers after the sorted base tier, producing a descent
/// `ids[i] < ids[i - 1]` at the tier boundary (e.g. index 40525: 248319 -> 33253).
/// Returns `n` when monotonic (single tier) or `0` when `n <= 0`.
inline int64_t mtp_draft_vocab_tier1_count(const int32_t* ids, int64_t n) {
    if (ids == nullptr || n <= 0) return 0;
    for (int64_t i = 1; i < n; ++i) {
        if (ids[i] < ids[i - 1]) return i;
    }
    return n;
}

/// Pure per-slot 2-tier draft vocabulary controller (STRATA_MTP_2TIER_VOCAB=1).
/// Keeps Tier-0 (base prefix) active on English/code while immediately promoting to Tier-1 (full subset)
/// for `kHoldRounds` consecutive rounds whenever any verified or prompt token lies in Tier-1 only.
struct MtpVocabTierState {
    static constexpr int kHoldRounds = 32;
    int64_t n_tier1 = 0;
    int64_t n_total = 0;
    std::vector<uint8_t> tier2_mask;
    int hold_rounds = 0;
    int active_tier = 0;

    void reset() {
        n_tier1 = 0;
        n_total = 0;
        tier2_mask.clear();
        hold_rounds = 0;
        active_tier = 0;
    }

    void init(const int32_t* ids, int64_t n, int64_t n_vocab) {
        reset();
        if (ids == nullptr || n <= 0 || n_vocab <= 0) return;
        const int64_t t1 = mtp_draft_vocab_tier1_count(ids, n);
        n_tier1 = t1;
        n_total = n;
        if (t1 <= 0 || t1 >= n) return;
        tier2_mask.assign((size_t) n_vocab, 0u);
        for (int64_t i = t1; i < n; ++i) {
            const int32_t id = ids[i];
            if (id >= 0 && id < n_vocab) tier2_mask[(size_t) id] = 1u;
        }
        // Any token already covered by Tier-0 never needs promotion to Tier-1.
        for (int64_t i = 0; i < t1; ++i) {
            const int32_t id = ids[i];
            if (id >= 0 && id < n_vocab) tier2_mask[(size_t) id] = 0u;
        }
    }

    void init_shared_from(const MtpVocabTierState& src) {
        n_tier1 = src.n_tier1;
        n_total = src.n_total;
        tier2_mask = src.tier2_mask;
        hold_rounds = 0;
        active_tier = 0;
    }

    bool enabled() const { return !tier2_mask.empty() && n_tier1 > 0 && n_tier1 < n_total; }

    void note_prefill(const int32_t* tokens, int64_t n, int64_t cell0) {
        if (!enabled()) return;
        if (cell0 == 0) {
            hold_rounds = 0;
            active_tier = 0;
        }
        if (tokens == nullptr || n <= 0) return;
        const int64_t cap = (int64_t) tier2_mask.size();
        for (int64_t i = 0; i < n; ++i) {
            const int32_t tok = tokens[i];
            if (tok >= 0 && tok < cap && tier2_mask[(size_t) tok] != 0u) {
                hold_rounds = kHoldRounds;
                active_tier = 1;
                return;
            }
        }
    }

    int step_round(const int32_t* tokens, int T) {
        if (!enabled()) {
            active_tier = 0;
            return 0;
        }
        if (tokens != nullptr && T > 0) {
            const int64_t cap = (int64_t) tier2_mask.size();
            for (int t = 0; t < T; ++t) {
                const int32_t tok = tokens[t];
                if (tok >= 0 && tok < cap && tier2_mask[(size_t) tok] != 0u) {
                    hold_rounds = kHoldRounds;
                    break;
                }
            }
        }
        active_tier = hold_rounds > 0 ? 1 : 0;
        if (hold_rounds > 0) --hold_rounds;
        return active_tier;
    }

    int64_t rows_for_tier(int tier) const { return (enabled() && tier == 0) ? n_tier1 : n_total; }
};

}  // namespace strata::core
