#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_suffix_drafter.hpp
//
// Zero-VRAM Online Suffix-Automaton (`SAM`) Speculative `LiteTree` Drafter
// for Strata NemoChonk:
//   - True O(1) amortized online Suffix Automaton over `int32_t` token IDs
//     (`extend(tok)` with transition map, suffix `link`, `len`, `last_end_pos`,
//     `prev_end_pos`, and `hit_count`), bounded to `max_tokens` (`65,536`
//     sliding/rebuild window) using `0 B` GPU VRAM.
//   - Walks context tail (up to `32` tokens) to find the longest matching suffix
//     (`match_len >= min_match_len`, default `2`), jumps to `last_end_pos + 1`
//     in the recorded token tape, and extracts up to `max_draft_len` (`7`)
//     deterministic continuation tokens + primary & secondary branch forks.
//   - Provides:
//       1) `draft_standalone_tree(...)`: full `SpecTreePlan` (`LiteTree` with
//          `nodes[0..K-1]`, `parent_idx[]`, causal `8x8` mask) for `--dmtp5`-free
//          `0`-VRAM speculative decoding on `12 GB` cards.
//       2) `fuse_into_dmtp5_tree(...)`: grafts high-confidence (`match_len >= 3`)
//          SAM continuation tokens into unused or low-confidence `LiteTree`
//          slots (`6..7`) while preserving topological ordering (`parent_idx[i] < i`)
//          and recomputing the `8x8` causal tree mask.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_spec_graph.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

struct SamConfig {
    uint32_t max_tokens            = 65536u;
    uint32_t min_match_len         = 2u;
    uint32_t max_draft_len         = 7u;
    uint32_t max_tail_len          = 32u;
    uint32_t fuse_min_match_len    = 3u;
    uint32_t max_branch_candidates = 4u;
};

struct SamBranchCandidate {
    uint32_t             fork_depth = 1u; // 1..max_draft_len relative to anchor
    int32_t              token_id   = -1;
    std::vector<int32_t> continuation;    // tokens following `token_id` on this branch
    uint32_t             hit_count  = 0u;
    int32_t              end_pos    = -1;
    float                confidence = 0.0f;
};

struct SamDraftResult {
    bool                            matched       = false;
    uint32_t                        match_len     = 0u;
    int32_t                         matched_state = -1;
    int32_t                         last_end_pos  = -1;
    uint32_t                        hit_count     = 0u;
    float                           confidence    = 0.0f;
    std::vector<int32_t>            primary_tokens; // up to `max_draft_len` (7)
    std::vector<SamBranchCandidate> branches;
};

struct SamStats {
    size_t   tape_size             = 0u;
    size_t   num_states            = 0u;
    size_t   num_transitions       = 0u;
    uint64_t total_tokens_extended = 0u;
    uint64_t window_rebuilds       = 0u;
    uint64_t queries               = 0u;
    uint64_t query_hits            = 0u;
    size_t   gpu_vram_bytes        = 0u;
};

class SuffixAutomatonDrafter {
public:
    explicit SuffixAutomatonDrafter(const SamConfig& cfg = SamConfig{});

    void clear() noexcept;
    void configure(const SamConfig& cfg);
    const SamConfig& config() const noexcept { return cfg_; }

    // O(1) amortized online SAM extension over `int32_t` token IDs
    void extend(int32_t tok);
    void extend_batch(const int32_t* tokens, size_t count);
    void extend_batch(const std::vector<int32_t>& tokens) {
        extend_batch(tokens.data(), tokens.size());
    }

    // Walks up to `max_tail_len` (32) tokens ending at `anchor_tok`, finds longest
    // suffix (`>= min_match_len`), and extracts up to `max_draft_len` (7) primary
    // tokens plus secondary branch alternatives.
    SamDraftResult query_continuation(
        int32_t        anchor_tok,
        const int32_t* tail,
        uint32_t       tail_len
    ) const;

    // Builds a standalone `LiteTree` (`SpecTreePlan`, `max_nodes <= 8`, depth <= 5
    // to match `kMaxSpecTreeDepth`) with `nodes[0..K-1]`, `parent_idx`, and `8x8`
    // causal attention mask for 0-VRAM `--dmtp5`-free speculative decoding.
    SpecTreePlan draft_standalone_tree(
        int32_t        anchor_tok,
        const int32_t* tail,
        uint32_t       tail_len,
        uint32_t       max_nodes = kMaxSpecTreeNodes
    ) const;

    // Grafts high-confidence (`match_len >= fuse_min_match_len`, default 3) SAM
    // continuation tokens into unused or low-confidence `LiteTree` slots (`6..7`)
    // without breaking `parent_idx[i] < i` or the `8x8` causal mask.
    // Returns number of grafted/updated tree nodes.
    uint32_t fuse_into_dmtp5_tree(
        SpecTreePlan&  plan,
        const int32_t* tail,
        uint32_t       tail_len,
        uint32_t       max_nodes = kMaxSpecTreeNodes
    ) const;

    SamStats                    stats() const noexcept;
    const std::vector<int32_t>& token_tape() const noexcept { return tape_; }
    size_t                      gpu_vram_bytes() const noexcept { return 0u; }

    // Low-level SAM inspection accessors
    int32_t  state_link(int32_t state) const noexcept;
    int32_t  state_len(int32_t state) const noexcept;
    int32_t  state_last_end_pos(int32_t state) const noexcept;
    uint32_t state_hit_count(int32_t state) const noexcept;
    int32_t  transition(int32_t state, int32_t tok) const noexcept;
    int32_t  find_pattern_state(const int32_t* seq, uint32_t len) const noexcept;

private:
    static constexpr uint32_t kInlineEdgeCap    = 4u;
    static constexpr uint32_t kMaxAncPropagate  = 64u;

    struct Edge {
        int32_t tok    = 0;
        int32_t target = -1;
    };

    struct SamState {
        int32_t  link         = -1;
        int32_t  len          = 0;
        int32_t  last_end_pos = -1;
        int32_t  prev_end_pos = -1;
        uint32_t hit_count    = 0u;
        uint8_t  inline_deg   = 0u;
        std::array<Edge, kInlineEdgeCap> inline_edges{};
        std::unique_ptr<std::unordered_map<int32_t, int32_t>> overflow;

        SamState() = default;
        SamState(const SamState& o)
            : link(o.link),
              len(o.len),
              last_end_pos(o.last_end_pos),
              prev_end_pos(o.prev_end_pos),
              hit_count(o.hit_count),
              inline_deg(o.inline_deg),
              inline_edges(o.inline_edges),
              overflow(o.overflow ? std::make_unique<std::unordered_map<int32_t, int32_t>>(*o.overflow)
                                  : nullptr) {}
        SamState& operator=(const SamState& o) {
            if (this == &o) return *this;
            link         = o.link;
            len          = o.len;
            last_end_pos = o.last_end_pos;
            prev_end_pos = o.prev_end_pos;
            hit_count    = o.hit_count;
            inline_deg   = o.inline_deg;
            inline_edges = o.inline_edges;
            overflow     = o.overflow
                ? std::make_unique<std::unordered_map<int32_t, int32_t>>(*o.overflow)
                : nullptr;
            return *this;
        }
        SamState(SamState&&) noexcept = default;
        SamState& operator=(SamState&&) noexcept = default;
    };

    void init_root() noexcept;
    void extend_raw(int32_t tok);
    void rebuild_sliding_window();
    int32_t get_trans(int32_t state, int32_t tok) const noexcept;
    void    set_trans(int32_t state, int32_t tok, int32_t target);
    void    collect_outgoing(int32_t state, std::vector<Edge>& out) const;
    int32_t pick_valid_end_pos(int32_t state) const noexcept;

    SamConfig             cfg_{};
    std::vector<int32_t>  tape_;
    std::vector<SamState> states_;
    int32_t               last_                 = 0;
    size_t                num_transitions_      = 0u;
    uint64_t              total_tokens_extended_ = 0u;
    uint64_t              window_rebuilds_      = 0u;
    mutable uint64_t      queries_              = 0u;
    mutable uint64_t      query_hits_           = 0u;
};

} // namespace strata::nemochonk
