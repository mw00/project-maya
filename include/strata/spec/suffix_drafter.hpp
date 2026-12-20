// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: 3-gram + 6-gram open-addressing hash tables (WAYS=8 each) + O(1) sequential cursor hint so common
// code trigrams (indentation, braces, semicolons) never evict the true match in long files.
//
// Two opt-in extensions (lane Q4-C1, 0.2.27; both off unless asked for, so the default proposals are unchanged):
//   set_consensus(N)  structured output: with two or more earlier occurrences of the suffix only the continuation they
//                     AGREE on is proposed (the keys, braces and separators of a repeated record, not its values); a single
//                     occurrence is taken only when its context match is N+ tokens (a real copy).
//   set_numeric(d0)   a numeric progression drafter (counting, ids, table columns that are polynomials of the row) over
//                     the digit tokens d0 .. d0+9; wins over the lookup when it proposes at least as many tokens.
// Environment (read once by the GGUF engine's constructors): STRATA_SUFFIX_CONS=N, STRATA_SUFFIX_DIGIT0=id.
//
// Lazy shadow suffix automata (JSON-escaped & unified-diff copy proposers):
//   When a ShadowCodec is attached and set_prompt_len() marks the prompt boundary, reply tokens are scanned lazily
//   for JSON escape cues (\" / \n) or unified-diff cues (@@, --- /+++ , \n-/\n+). On first cue, a compact linear-time
//   Suffix Automaton is built over the transformed prompt slice so BPE boundary shifts in tool calls / diffs recover
//   full multi-token copies with zero overhead on plain prose and 100% token-exactness.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::spec {

// the numeric progression drafter on a token history (digit0 .. digit0 + 9 are the digit tokens): up to max_k continuation tokens, how many is returned
int numeric_progression_draft(const std::vector<int32_t>& hist, int digit0, int max_k, int32_t* out);

/// Tokenizer-agnostic callback interface for lazy JSON-escaped & unified-diff shadow suffix automata.
struct ShadowCodec {
    void* ctx = nullptr;
    /// Zero-alloc fast-path token piece lookup (UTF-8 or GPT-2 byte-level piece). Returns false if OOB/special.
    bool (*piece)(void* ctx, int32_t id, const char** data, size_t* len) = nullptr;
    /// Decode token IDs -> raw UTF-8 bytes (called lazily at most once per shadow on cue).
    bool (*decode)(void* ctx, const int32_t* ids, size_t n, std::string& out) = nullptr;
    /// Encode raw UTF-8 bytes -> token IDs (called lazily at most once per shadow on cue).
    bool (*encode)(void* ctx, const char* data, size_t len, std::vector<int32_t>& out) = nullptr;
};

/// Escape raw UTF-8 text as a JSON string body (without enclosing quotes): ", \, \n, \r, \t, and C0 < 0x20.
std::string shadow_json_escape(const std::string& raw);
/// Strip contiguous monotonic line-number prefixes (>= 5 consecutive lines with n_{i+1} == n_i + 1 and identical
/// delimiter ':', '|', '\t', or '→', excluding pure-numeric YAML port maps / timestamps / switch cases).
/// Returns true iff at least one valid run was stripped into `out`.
bool shadow_strip_line_numbers(const std::string& raw, std::string& out);

/// One distinct continuation branch following a matched suffix in the 128K Incremental Suffix Automaton.
struct SamBranch {
    static constexpr int kMaxCont = 28;
    int32_t  next_tok   = -1;          ///< first continuation token
    uint32_t source_pos = 0;           ///< index of next_tok in history (continuation starts here)
    uint32_t count      = 0;           ///< occurrences of matched suffix followed by next_tok
    uint32_t last_pos   = 0;           ///< most recent end position of the matched suffix for this branch
    int32_t  cont_len   = 0;           ///< number of continuation tokens populated in cont_toks (<= kMaxCont)
    int32_t  cont_toks[kMaxCont] = {}; ///< continuation tokens starting at source_pos
    float    step_prob[kMaxCont] = {}; ///< Dirichlet-smoothed empirical SAM survival prob at each step k
};

/// Multi-branch result from a 128K Incremental Suffix Automaton query.
struct SamProposal {
    static constexpr int kMaxBranches = 3;
    int32_t  match_len           = 0;  ///< exact longest suffix match length (0 = no match >= min_match)
    uint32_t occ_count           = 0;  ///< total occurrences of matched suffix with a continuation
    uint32_t most_recent_end_pos = 0;  ///< most recent end position of matched suffix in history
    uint32_t hist_len            = 0;  ///< history length at query time (for recency computation)
    int32_t  source              = 0;  ///< 0=none, 1=sam_raw, 2=numeric, 3=json_shadow, 4=diff_shadow
    int32_t  n_branches          = 0;  ///< 0..3 distinct continuation branches, sorted best-first
    SamBranch branches[kMaxBranches];
};

/// Dirichlet-smoothed empirical SAM first-token continuation probability.
float sam_calibrate_first_prob(int match_len, uint32_t c_branch, uint32_t c_total,
                               uint32_t hist_len, uint32_t last_pos, bool is_dominant);

/// Dirichlet-smoothed empirical SAM per-step continuation survival probability at step k >= 1.
float sam_calibrate_step_prob(int eff_match_len, uint32_t c_step, uint32_t c_step_total);

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;
    static constexpr size_t kSamMaxTokens = 135168;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    /// The index of a drafter made after this call (REVIEW-NV M3): true = the #8211 index (8 ways, the 6-gram table, the cursor hint; about 3x the
    /// released index memory), false = the 0.1.75.1 index (4 ways of the trigram table only; the same proposals as released).  The engines set it
    /// at start: the GGUF engine on a CUDA card of the #8211 table (strata/core/nv8211.hpp), strata-q4-lite with STRATA_NV_Q4 on; HIP, Metal and
    /// SYCL keep the released index.  STRATA_SUFFIX_V2=0 / 1 wins over it.  Unset (tests, tools): true.
    static void set_v2_default(bool on);
    static bool v2_default();
    /// Opt-in Stage 3A editing generalization (STRATA_SUFFIX_V3=0/1; unset defaults to false / nv8211 on supported CUDA cards):
    /// forward-cursor proximity re-lock (+16 bonus in [cursor, cursor+512], partial-accept cursor retention), yield-based
    /// SilenceTracker (<0.25 yield AND <2.0 mean accepted), longest-continuation ShadowSam endpos, reverse-chunked 128K
    /// prompt coverage, monotonic line-number stripping, and <think>/reply shadow indexing.
    static void set_v3_default(bool on);
    static bool v3_default();
    void set_v3(bool on) { v3_ = on; }
    bool v3_enabled() const { return v3_; }

    /// Opt-in 128K O(1)-amortized Incremental Suffix Automaton mode (default false; enabled under STRATA_R9700_Q4=1 on R9700).
    static void set_sam_default(bool on);
    static bool sam_default();
    void set_sam_mode(bool on);
    bool sam_mode() const { return sam_mode_; }
    size_t sam_state_count() const;
    size_t sam_memory_bytes() const;
    ~SuffixDrafter();
    SuffixDrafter(SuffixDrafter&&) noexcept;
    SuffixDrafter& operator=(SuffixDrafter&&) noexcept;
    SuffixDrafter(const SuffixDrafter&) = delete;
    SuffixDrafter& operator=(const SuffixDrafter&) = delete;

    void reset();
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Opt-in extensions (see the top of the file); 0 / -1 = off.
    void set_consensus(int single_min) { cons_single_ = single_min; }
    void set_numeric(int digit0) { digit0_ = digit0; }
    /// set_consensus / set_numeric from STRATA_SUFFIX_CONS / STRATA_SUFFIX_DIGIT0 when they are set (the GGUF engine's drafters)
    void configure_from_env();

    /// Bind tokenizer callbacks for lazy JSON/diff shadow suffix automata (kept across reset()).
    void set_shadow_codec(ShadowCodec codec);
    /// Mark where the prompt ends and the reply begins (cue scanning inspects only indices >= prompt_len).
    void set_prompt_len(size_t prompt_len);
    /// Feed verification outcome for the last proposal into per-shadow silence trackers.
    /// `source_override >= 0` attributes to that specific source (useful for pipelined windows).
    void observe(int proposed, int accepted, int source_override = -1);

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. Preserves committed cursor, last_match/last_source,
    /// cue scanners and silence trackers; pass `match_out` / `src_out` to read this probe's match length / source.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out,
                      int* match_out = nullptr, int* src_out = nullptr);

    /// Multi-branch 128K Incremental SAM query at the end of history (falls back cleanly if sam_mode_ is off).
    /// Returns true iff at least one branch matched (out.n_branches > 0).
    bool propose_sam(int max_k, SamProposal& out);

    /// Multi-branch 128K Incremental SAM query for history followed by `extra[0..n_extra-1]` in O(n_extra) time.
    /// Does not mutate history or SAM state. Returns true iff at least one branch matched.
    bool propose_after_sam(const int32_t* extra, int n_extra, int max_k, SamProposal& out);

    /// Length of the match behind the last proposal (0 if none); a numeric proposal reports max_match.
    int last_match() const { return last_match_; }
    /// 0 = none, 1 = raw suffix lookup, 2 = numeric progression, 3 = json_shadow, 4 = diff_shadow, 5 = line_shadow
    int last_source() const { return last_source_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;             // n-gram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    struct ShadowState;
    struct SamEngine;

    Slot* find_slot(std::vector<Slot>& tab, uint64_t key, bool insert);
    uint64_t key3_at(size_t end) const;
    uint64_t key6_at(size_t end) const;
    int propose_plain(int max_k, int32_t* out);
    int propose_consensus(int max_k, int32_t* out);
    int propose_impl(size_t committed_len, int max_k, int32_t* out, bool tick_silence);
    bool propose_sam_impl(const int32_t* extra, int n_extra, int max_k, SamProposal& out);

    int min_match_, max_match_;
    size_t capacity_tokens_ = 1u << 19;
    bool v2_ = true;                  // the #8211 index (v2_default() when made)
    bool v3_ = false;                 // opt-in Stage 3A generalization (v3_default() when made)
    bool sam_mode_ = false;           // opt-in 128K Incremental SAM (STRATA_R9700_Q4=1)
    int ways_ = WAYS;                 // WAYS, or 4 (the released index)
    int cons_single_ = 0;
    int digit0_ = -1;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;         // 3-gram index
    std::vector<Slot> table6_;        // 6-gram index (unique matches in long code files!)
    size_t mask_ = 0;
    int last_match_ = 0;
    int last_source_ = 0;
    size_t last_hit_end_ = 0;
    size_t last_hit_cur_ = 0;
    size_t confirmed_end_ = 0;
    size_t confirmed_cur_ = 0;
    bool has_cursor_ = false;
    bool cursor_confirmed_ = false;
    std::unique_ptr<ShadowState> shadow_;
    std::unique_ptr<SamEngine> sam_;
};

}  // namespace strata::spec
