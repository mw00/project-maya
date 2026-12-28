// Project Maya - qwen4moe
//
// Drafting: the decode loop of a request, with and without speculative drafts (docs/qwen4moe/PROTOCOL.md section 8).
// It runs in the engine process on the backend contract alone (nc_backend.h: draft(), append() with
// logits_mode::all, rp_take(), seq_restore()), so the CPU reference and the GPU backends decode through the same
// code. Specification read for the MTP draft's semantics: llama.cpp at c1ba741d (MIT); the code is this engine's.
//
// A ROUND. The loop keeps one written token that the sequence does not hold yet (the pending token: the protocol's
// "last written token not read"). A round appends it, and with it up to window - 1 draft tokens that a draft source
// proposes to follow it, in ONE append with a logits row for every input. Row j is the model's own row after the
// pending token and j drafts: the plain decode step is run on row 0, then on row 1 if what row 0 wrote is draft 1,
// and so on. The first written token that is not the next draft ends the round; it is the next pending token. So
// every written token comes from the model's row at its own position, through the same sampler calls in the same
// order as a decode without drafts, and whatever ends a request inside a window (an end id, max_new, a stop id, the
// thinking budget's forced close, STOP, PAUSE, WRAP) ends it at the same token -- a greedy request, or one whose
// drafts are point masses; a sampled request whose drafts carry a q (below) draws from a stream of its own, so its
// tokens, the end included, are a draw of the same law and not the same draw.
//   GREEDY: the tokens are those of plain decoding, on a backend whose rows do not depend on how its inputs were
//   batched (the CPU reference; a GPU backend to its rounding, which can move a near tie).
//   SAMPLED (temperature above 0): the verify step is rejection sampling over the two distributions the request's
//   own sampler gives, p of the target's row and q of the draft's (backend::draft_row, through a copy of the
//   request's sampler: the same temperature, top_k, top_p, min_p, penalties and bias on both; the draft's penalty
//   window is the tokens the request has written, the drafts themselves being the head's own conditioning). A draft d
//   stands with probability min(1, p(d) / q(d)); when it does not, the written token is a draw from the normalised
//   max(0, p - q). The written tokens then keep the plain draw's distribution exactly, whatever q is, and d stands
//   sum(min(p, q)) of the time rather than p(the head's top token). A draft source that hands no distribution (the
//   lookup's drafts, a backend without draft_row) drafts a point mass: d stands with probability p(d), the residual
//   is p with d removed, and the check IS the plain draw, so with those sources a seed gives the same tokens with
//   drafting on, off, or at any window. sampler_test() checks both.
//
// ROLLING BACK. Before a round with drafts the loop holds a restore point at the sequence's length. When drafts are
// rejected the sequence goes back to that point (seq_restore) and the kept inputs are appended again: at once when
// the next round's source reads the sequence's state (the MTP head), else together with the next round's inputs in
// its one append (the restore point stays in use: no new one is taken). When a request ends, the sequence holds the
// prompt and everything written but the last token, as after a decode without drafts.
//
// DRAFT SOURCES (a drafter each; one is chosen per round):
//   mtp     the model's own MTP head (backend::draft): greedy drafts, cut where the head's confidence in its top
//           token falls below spec_min_p;
//   lookup  prompt lookup: the conversation's own tokens. The longest earlier occurrence of the current suffix
//           (at least `lookup_min` tokens) proposes what followed it; its confidence in draft i is the share of
//           the suffix's earlier occurrences that go on with the same i tokens, counted with one more that does not;
//   a trained drafter can be added through the same interface (drafter; backend::tap_* gives it the trunk's layer
//   inputs, llama.cpp's t_layer_inp); none ships.
// A round takes the lookup's proposal when it has one and lookup_trust is set, the MTP head is off, or the lookup's
// drafts have been kept at least as often as the head's in this request; else the head's, and the lookup's when
// the head offers nothing.
//
// LENGTH. A round offers at most min(window - 1, max(n, spec_n_min)) drafts, n starting at 2, doubling after a round
// whose drafts were all kept and falling to kept + 1 after a rejection. The first spec_n_min drafts are offered
// whatever their confidence; after them a draft below spec_min_p (the MTP head) or with a cumulative confidence below
// spec_cum (the product of the head's confidences; the lookup's share) ends the proposal. lookup_trust offers a lookup
// proposal at its full length.

#pragma once

#include "nc_backend.h"
#include "nc_sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nc {

enum class draft_source : uint8_t { none = 0, mtp = 1, lookup = 2, trained = 3 };
constexpr int     DRAFT_SOURCES = 4;
constexpr int32_t SPEC_MAX      = 16;  // the largest window: the pending token and 15 drafts

// One request's drafting settings: the start's (serve_options::draft) with the request's keys over them.
struct draft_params {
    bool    mtp          = false;  // the MTP head drafts (needs backend_info::mtp)
    bool    lookup       = false;  // the prompt lookup drafts (GEN suffix_draft)
    int32_t window       = 4;      // GEN spec: inputs a round checks, 1..16 (1: no drafts)
    int32_t n_min        = 0;      // GEN spec_n_min: drafts offered whatever their confidence, 0..15
    float   min_p        = 0.5f;   // GEN spec_min_p: the confidence floor of one draft, 0..1
    float   cum          = 0.0f;   // GEN spec_cum: the cumulative floor, 0..1 (0: off)
    int32_t lookup_min   = 3;      // shortest suffix the lookup matches (GEN suffix_draft=<n> above 1)
    bool    lookup_trust = false;  // GEN lookup_trust
    // Explicit override flags: when false and adaptive is true, draft_policy expands the verify window up to
    // backend_info::verify_window (capped at SPEC_MAX) and tunes per-draft cutoff from measured draft_ms / verify_ms.
    bool    window_explicit     = false;
    bool    min_p_explicit      = false;
    bool    lookup_min_explicit = false;
    bool    adaptive            = true;
    // Opt-in progressive sampled MTP confidence schedule (MAYA_NC_DRAFT_PROG_CONF=1): off by default,
    // and never overrides explicit min_p or repeatable mode.
    bool    progressive_conf    = false;

    bool on() const { return window > 1 && (mtp || lookup); }
};

// A GEN key of the drafting: returns false when `key` is not one. For one that is, sets the field, or writes why
// the value cannot be used into `err` (the request is refused). Keys: spec, spec_n_min, spec_min_p, spec_cum,
// suffix_draft, lookup_trust, and the engine's own spec_mtp=0|1 (the MTP head off / on for this request).
bool draft_key(const std::string & key, const std::string & value, draft_params & p, std::string & err);

// "off", "mtp", "lookup" or "mtp+lookup": INFO spec=
const char * draft_choice_name(bool mtp, bool lookup);

// --- draft sources -----------------------------------------------------------------------------------------------

struct draft_query {
    backend *       be     = nullptr;
    int32_t         seq    = -1;       // holds hist[0 .. n_hist - 1) when the drafter reads the sequence
    const int32_t * hist   = nullptr;  // the conversation: the prompt and what was written; hist[n_hist - 1] is the
    size_t          n_hist = 0;        // pending token, which the drafts follow
    int32_t         n_max  = 0;        // drafts wanted at most
    int32_t         n_free = 0;        // the first n_free drafts are wanted whatever their confidence
    float           p_min  = 0.0f;     // after them, the floor of one draft's confidence
    // A request with a sample (temperature above 0): the drafter draws each draft from the head's own row through
    // this sampler (a copy of the request's, so the same settings and history; its distribution is the draft's q)
    // instead of proposing the head's top token, and draws from this generator. Null: a point-mass draft.
    sampler * q_smp            = nullptr;
    rng256 *  rng              = nullptr;
    bool      progressive_conf = false;  // opt-in step-dependent sampled MTP confidence schedule
};

// Effective per-step confidence threshold for sampled MTP drafting.
// Honours p_min verbatim unless progressive_conf is explicitly opted in (step 0 capped at 0.22,
// step 1 unchanged, step >= 2 floored at 0.65).
static inline float sampled_mtp_step_min_p(int32_t step, float p_min, bool progressive_conf) {
    if (!progressive_conf) {
        return p_min;
    }
    if (step == 0) {
        return std::min(p_min, 0.22f);
    }
    if (step == 1) {
        return p_min;
    }
    return std::max(p_min, 0.65f);
}

struct draft_proposal {
    std::vector<int32_t> tokens;
    std::vector<float>   step_p;  // per-draft confidence p_i in [0, 1] (one per token)
    std::vector<float>   cum;     // the confidence that drafts 0..i are all right, non-increasing; one per token: the
                                  // head's probability of each draft (the top token's without q, the drawn one's with)
    std::vector<float>   q;       // when the tokens were drawn: their distributions, tokens.size() rows of n_vocab
                                  // (0 where the sampler gives no chance); empty for point-mass drafts
    std::vector<std::vector<std::pair<int32_t, double>>> q_sparse;  // compact sparse q (id-sorted) from draft_nucleus
    int32_t              steps_run = 0;  // MTP steps actually executed to build this proposal
    void                 clear() {
        tokens.clear();
        step_p.clear();
        cum.clear();
        q.clear();
        q_sparse.clear();
        steps_run = 0;
    }
    void resize_to(size_t n, uint32_t n_vocab) {
        if (tokens.size() > n) {
            tokens.resize(n);
        }
        if (step_p.size() > n) {
            step_p.resize(n);
        }
        if (cum.size() > n) {
            cum.resize(n);
        }
        if (q.size() > n * (size_t) n_vocab) {
            q.resize(n * (size_t) n_vocab);
        }
        if (q_sparse.size() > n) {
            q_sparse.resize(n);
        }
    }
};

class drafter {
  public:
    virtual ~drafter() = default;
    virtual draft_source source() const = 0;
    virtual const char * name() const   = 0;
    // true: propose() reads the backend sequence's state, which must then hold every token before the pending one
    virtual bool reads_sequence() const = 0;
    // a request starts: its prompt
    virtual void begin(const int32_t * prompt, size_t n) {
        (void) prompt;
        (void) n;
    }
    // a token was written (it is hist's new last token at the next propose)
    virtual void wrote(int32_t tok) { (void) tok; }
    virtual void propose(const draft_query & q, draft_proposal & out) = 0;
};

// The model's MTP head, through backend::draft_p.
class mtp_drafter final : public drafter {
  public:
    draft_source source() const override { return draft_source::mtp; }
    const char * name() const override { return "mtp"; }
    bool         reads_sequence() const override { return true; }
    void         propose(const draft_query & q, draft_proposal & out) override;
    // batched MTP drafting (MAYA_NC_BATCH_DRAFT=mtp): propose() in two halves around backend::draft_batch(), which
    // runs several conversations' chains together. batch_begin() fills the chain (n_max 0: nothing for the backend,
    // batch_end() then proposes alone); batch_end() makes the proposal from what the chain gave: propose()'s
    // proposal from the same head rows. `out` and the query's sampler and generator must live until batch_end().
    void         batch_begin(const draft_query & q, draft_chain & c, draft_proposal & out);
    void         batch_end(const draft_query & q, draft_chain & c, draft_proposal & out);

  private:
    void from_top(const draft_query & q, draft_proposal & out, int32_t steps);
    std::vector<float> p_;
    int                b_mode_ = 0;  // batch_begin: 0 alone, 1 the head's top tokens, 2 drawn from the head's rows
    bool               b_ok_ = true, b_any_ = false;
    float              b_c_ = 1.0f;
};

// Prompt lookup over the conversation's own tokens.
class lookup_drafter final : public drafter {
  public:
    explicit lookup_drafter(int32_t suffix_min = 3) : m_(suffix_min < 1 ? 1 : suffix_min) {}
    draft_source source() const override { return draft_source::lookup; }
    const char * name() const override { return "lookup"; }
    bool         reads_sequence() const override { return false; }
    void         begin(const int32_t * prompt, size_t n) override;
    void         wrote(int32_t tok) override;
    void         propose(const draft_query & q, draft_proposal & out) override;
    void         propose_after(const int32_t * tail, size_t n_tail, int32_t n_max,
                               std::vector<int32_t> & ext, int32_t & match_len) const;

    int32_t last_match() const { return match_; }  // the suffix length the last proposal matched (0: none)
    int64_t last_pos() const { return pos_; }      // ... and where: the earlier occurrence's last token (-1: none)

  private:
    struct slot {
        uint64_t key = 0;   // m-gram hash | 1 (0 = empty)
        int32_t  pos = -1;  // latest position where this m-gram ended
    };
    void     grow_table();
    void     index(size_t i);
    uint64_t key_at(size_t end) const;

    int32_t              m_;      // the suffix length that is indexed
    std::vector<int32_t> toks_;   // the conversation
    std::vector<int32_t> prev_;   // per position: the earlier position with the same m-gram key
    std::vector<slot>    table_;  // flat open-addressing map (zero per-token heap allocs)
    size_t               mask_  = 0;
    size_t               used_  = 0;
    int32_t              match_ = 0;
    int64_t              pos_   = -1;
};

// --- the lookup through JSON escaping (MAYA_NC_LOOKUP_JSON=1) --------------------------------------------------------
// A tool call's arguments are JSON ([ARGS]{"path": "...", "content": "..."}), so text the model copies into a string
// argument - a file it writes back - is written escaped: a line break is the two characters \n, a quote is \". The
// tokens of the escaped text are not the tokens of the plain text it copies (the text of a line is, the tokens
// around every line break and quote are not), so the token lookup above loses its match at every line and needs
// lookup_min tokens of the next one to find it again.
//
// json_lookup follows the written text instead. While the request writes a string inside a tool call's arguments,
// it keeps an ANCHOR: the place in the conversation's plain text (its tokens' bytes) that the string's own text,
// unescaped, has been following. The anchor is taken from the token lookup's match (the earlier occurrence must lie
// before the string, and the string's last bytes must be the bytes before it) and moves on with every byte the
// string writes that is the source's next byte; a byte that is not drops it. A round then proposes the source's next
// bytes, escaped as JSON and cut into tokens by longest match over the vocabulary. That is not the tokenizer (no
// pre-tokenizer, no merge ranks), and need not be: a draft only proposes, the model's own row at each position
// decides what is written, exactly as for every other draft; a token the model would not have written ends the
// round there. Nothing here depends on the tool, its argument names or the kind of text.

// The vocabulary as bytes, and the token after which a tool call's JSON arguments follow.
struct draft_vocab {
    std::vector<std::string> bytes;         // per id: the token's bytes; empty: not ordinary text (a control token)
    int32_t                  args_id = -1;  // [ARGS] (-1: the model has none: nothing is followed)

    // From a GGUF's tokenizer.ggml.tokens in the byte-level alphabet (tokenizer.ggml.model "gpt2": a byte is the
    // character GPT-2's table gives it) and tokenizer.ggml.token_type (1: ordinary text). `args_text` is the
    // arguments token's text. False (and nothing kept) when the lists do not fit or the token is not there.
    bool from_gguf(const std::vector<std::string> & tokens, const std::vector<int32_t> & types,
                   const std::string & args_text);
    // After `bytes` was filled by hand (a test): the encoder's table.
    void index();
    // `n` bytes cut into at most n_max tokens, the longest token first at every place; stops at a byte no token
    // starts with. Appends to `out`.
    void encode(const char * s, size_t n, int32_t n_max, std::vector<int32_t> & out) const;
    size_t max_len() const { return max_len_; }

  private:
    std::unordered_map<std::string_view, int32_t> ids_;
    size_t                                        max_len_ = 0;
};

class json_lookup {
  public:
    // `hist`: the conversation's tokens, kept by the caller (the prompt, then every written token)
    json_lookup(const draft_vocab * v, const std::vector<int32_t> * hist) : v_(v), hist_(hist) {}
    // a request starts (hist holds its prompt): a prompt that ends inside a tool call's arguments - a request that
    // goes on from a cut answer - is followed from there
    void begin();
    // a token was written (hist's new last token)
    void wrote();
    // true while the request writes a string of a tool call's arguments
    bool in_string() const { return on_ && in_str_ && !quit_; }
    // The round's drafts from the anchor: at most n_max tokens into `out`; false when there is none. `lk_pos` and
    // `lk_match` are the token lookup's match for this round (last_pos(), last_match()), from which an anchor is
    // taken when there is none. `match` is the length the policy should take the proposal for (in tokens).
    bool propose(int64_t lk_pos, int32_t lk_match, int32_t n_max, std::vector<int32_t> & out, int32_t & match);

  private:
    void text_to(size_t n_tokens);
    void feed(int32_t tok, size_t index);
    void ubyte(uint8_t b);

    const draft_vocab *          v_    = nullptr;
    const std::vector<int32_t> * hist_ = nullptr;
    std::string                  text_;     // the bytes of hist[0 .. off_.size() - 1); a control token is one 0 byte
    std::vector<uint64_t>        off_;      // per token: where its bytes start in text_ (one more: the end)
    bool     on_     = false;  // after [ARGS], until the arguments close
    bool     in_str_ = false;
    bool     quit_   = false;  // this string's source is escaped text itself: left to the token lookup
    int      depth_  = 0;
    int      part_   = 0;      // 0: none; 1: after a backslash; 2..5: the hex digits of a \u still to come
    int64_t  str_tok_ = -1;    // the token that opened the string
    int64_t  anchor_  = -1;    // in text_: the source's next byte (-1: none)
    int64_t  run_     = 0;     // bytes the string has followed the source
    int      strikes_ = 0;     // anchors lost at an escape before any escape was followed
    bool     crossed_ = false;
    uint8_t  tail_[8] = {};    // the string's last bytes, unescaped
    int      n_tail_  = 0;
    std::string esc_;          // (propose: the escaped continuation)
};

// --- online cost-aware drafting policy (modeled on maya-ds4 DraftPolicy) -------------------------------------------
// Measures per-platform verify_ms(T) across context bands (<8K, <64K, >=64K), autoregressive MTP draft_ms(k),
// per-position confidence-calibrated MTP acceptance, and per-match-length lookup acceptance to choose:
//   (1) whether prompt lookup beats MTP (zero draft_ms) and its optimal draft count k;
//   (2) MTP's cost-derived effective p_min cutoff, probe budget, and post-draft verify window trim.
// Verification stays exact: the policy only affects speed, never the greedy tokens or sampled distribution.
class draft_policy {
  public:
    static constexpr int kMaxT    = SPEC_MAX;
    static constexpr int kBands   = 3;
    static constexpr int kBuckets = 4;
    static constexpr int kOddsPos = SPEC_MAX - 1;
    static constexpr int kOddsBins = 10;

    draft_policy();

    void set_repeatable(bool on);
    bool repeatable() const { return repeatable_; }

    void set_context(int64_t pos);

    // Measured verify forward time (ms) for `rows` tokens (1..kMaxT), monotone-floored.
    double row_ms(int rows) const;
    // Measured MTP draft time (ms) for `k` autoregressive head steps (0..kMaxT-1).
    double mtp_draft_ms(int k) const;
    // Per-step marginal MTP draft time (ms).
    double draft_step_ms() const;
    // Empirical MTP throughput (tokens / ms) including draft + verify.
    double mtp_tps() const;
    // Calibrated probability that draft at position `i` with reported confidence `conf` holds.
    double accept_rate(int i, double conf) const;
    // Calibrated per-token continuation probability for a prompt-lookup suffix match of length `match`.
    double lookup_rate(int match) const;

    // Decide whether to take prompt lookup (returns draft count k >= 1, or 0 to use MTP / plain).
    int choose_lookup(int max_k, int lk_avail, int match, bool mtp_on, bool lookup_trust) const;
    // Decide the platform-optimal maximum MTP draft depth k_cap (0..hard_max) and cost-derived p_min floor.
    int   plan_mtp_ask(int hard_max, int n_min) const;
    float plan_mtp_min_p(float fallback_min_p) const;
    // Trim a returned MTP proposal to the verify-optimal draft count k* (in [n_min, n_avail]).
    int trim_mtp(const float * step_p, int n_avail, int n_min) const;

    // Record measured round outcomes (from draft_ms / verify_ms timers).
    void observe_verify(int rows, double verify_ms);
    void observe_draft_steps(int steps, double draft_ms);
    void observe_mtp(const float * step_p, int offered, int accepted, int steps_run, int asked_k, double draft_ms,
                     double verify_ms);
    void observe_lookup(int offered, int accepted, int match, double verify_ms);

    std::string summary() const;

  private:
    static int bucket(int match);
    double     cost_ms(int t) const;
    bool       stale(int rows) const;
    bool       unsure(int rows) const;
    double     sample_cap(int rows) const;

    int    band_       = 0;
    double rounds_     = 0.0;
    bool   repeatable_ = false;

    // Per context band: verify_ms(T) EMA, observation weight, and last-measured round.
    double cost_[kBands][kMaxT + 1]   = {};
    double cost_n_[kBands][kMaxT + 1] = {};
    double last_[kBands][kMaxT + 1]   = {};

    // MTP draft_ms(steps) EMA per step count 1..kMaxT-1, plus aggregate per-step fallback.
    double dcost_[kMaxT]   = {};
    double dcost_n_[kMaxT] = {};
    double dstep_          = 0.0;
    double dstep_n_        = 0.0;

    // Empirical MTP tokens/round and total ms/round (draft + verify).
    double mtp_tok_ema_ = 0.0;
    double mtp_ms_ema_  = 0.0;
    double mtp_n_       = 0.0;

    // Bounded MTP lockout cooldown with periodic re-probe bursts so a brief hard-entropy
    // segment recovers quickly while genuinely unprofitable hardware backs off cleanly.
    bool   mtp_locked_      = false;
    double mtp_lock_until_  = 0.0;
    int    mtp_lock_streak_ = 0;
    int    mtp_probe_left_  = 0;
    double mtp_probe_tok_   = 0.0;
    double mtp_probe_ms_    = 0.0;

    // Conditional per-position acceptance P(pos i holds | pos 0..i-1 held).
    double pos_kept_[kOddsPos]  = {};
    double pos_tried_[kOddsPos] = {};

    // Calibrated per-position, per-confidence-bin MTP acceptance.
    double held_[kOddsPos][kOddsBins] = {};
    double seen_[kOddsPos][kOddsBins] = {};

    // Per match-length bucket lookup acceptance.
    double lk_ok_[kBuckets]  = {};
    double lk_bad_[kBuckets] = {};
    double lk_win_[kBuckets] = {};
};

// --- what drafting did ---------------------------------------------------------------------------------------------

struct draft_stats {
    uint64_t kept[DRAFT_SOURCES]    = {};  // drafts kept, per source
    uint64_t offered[DRAFT_SOURCES] = {};  // drafts proposed, per source
    uint64_t rounds[DRAFT_SOURCES]  = {};  // rounds with drafts, per source
    uint64_t pos_kept[SPEC_MAX]     = {};  // per draft position (0: the first draft of a round)
    uint64_t pos_offered[SPEC_MAX]  = {};
    uint64_t appends   = 0;                // backend appends of the decode
    uint64_t rollbacks = 0;                // rounds that went back to their restore point
    uint64_t replayed  = 0;                // kept inputs appended again after a rollback
    double   draft_ms  = 0.0;              // time in the draft sources
    double   verify_ms = 0.0;              // time in the appends

    uint64_t kept_all() const;
    uint64_t offered_all() const;
    uint64_t rounds_all() const;
    // `DP <tag>kept=.. offered=.. ds_kept=.. ds_offered=.. lk_kept=.. lk_offered=.. rounds=..[ pos=1:k/r,...]`
    // (PROTOCOL.md 4.7; ds_*: the MTP head's and a trained drafter's, lk_*: the lookup's, rounds: the lookup's)
    std::string dp_line(const std::string & tag) const;
    void        add(const draft_stats & o);
};

// --- the decode loop -----------------------------------------------------------------------------------------------

struct decode_setup {
    backend *              be       = nullptr;
    int32_t                seq      = -1;
    std::vector<int32_t> * live     = nullptr;  // the inputs the sequence holds; the loop keeps it true
    sampler *              smp      = nullptr;  // reset for the request, the prompt accepted
    const uint8_t *        end_mask = nullptr;  // n_vocab flags: non-zero ends the request (finish `stop`)
    const int32_t *        prompt   = nullptr;  // the request's ids
    size_t                 n_prompt = 0;
    int64_t                max_new  = 1;
    int64_t                think_budget = -1;   // -1: none
    int32_t                think_open   = -1;   // -1: open at start when think_end >= 0; >= 0: opens on this id
    int32_t                think_end    = -1;   // -1: none
    int32_t                think_also   = -1;   // another id that ends the reasoning (-1: none)
    bool                   want_lp      = false;
    bool                   cvec         = false;  // every append steers with the loaded control vector (append_options)
    bool                   ablate       = false;  // every append projects the loaded refusal direction out
    draft_params           draft;               // (mtp is dropped when the backend has no MTP head)
    draft_policy *         policy   = nullptr;  // optional persistent policy across requests (serve_session)
    const draft_vocab *    vocab    = nullptr;  // optional: the lookup follows JSON-escaped copies (MAYA_NC_LOOKUP_JSON)
    std::vector<drafter *> more;                // further draft sources (a trained drafter), asked before the others
    std::string            tag;                 // "" or "<rid> ": after every reply line's type
    int                    stat_every = 8;      // a STAT line after every n-th T (0: none)
    std::function<void(const std::string &)> emit;    // protocol lines, written and flushed
    std::function<int()>                     halted;  // non-zero: stop at this token (the caller knows why)
    std::function<bool()>                    wrap;    // WRAP came: close the reasoning at the next token
    // optional: the row a token is sampled from (a mask over it, as starts=; the returned row lives until the next
    // call); a token was written; more keys for the STAT line (" k=v ...")
    std::function<const float *(const float *)> shape;
    std::function<void(int32_t)>                wrote;
    std::function<std::string()>                stat_extra;
    // optional: the inputs the sequence holds changed (a caller that follows them, as the conversation state). With
    // sync_every > 0, the number of inputs held past the first n_prompt never passes a multiple of it but at the
    // end of a change: held() then sees the sequence at that length.
    std::function<void(const std::vector<int32_t> &)> held;
    int64_t                                           sync_every = 0;
    // optional: the position the first written token takes, when it is not one past the sequence's last position (a
    // prompt that ends at a picture: the text continues at the picture's p0 + max(nx, ny), its rows all at p0).
    int32_t                                           first_pos = -1;
};

class spec_decoder {
  public:
    explicit spec_decoder(const decode_setup & s);
    ~spec_decoder();

    spec_decoder(const spec_decoder &)             = delete;
    spec_decoder & operator=(const spec_decoder &) = delete;

    // The request's first step, on the prompt's last row (n_vocab logits, checked finite by the caller).
    void begin(const float * row);

    bool done() const { return done_; }

    // One round, in two halves so that a caller can run several requests' appends side by side: prepare() says
    // what to append to the sequence and which rows it wants; finish() takes them (n_vocab floats a row: one for
    // logits_mode::last, input.size() for logits_mode::all) after the append. round() does both.
    struct plan {
        std::vector<int32_t> input;
        logits_mode          logits        = logits_mode::last;
        bool                 verify_window = false;
    };
    const plan & prepare();
    void         finish(const std::vector<float> & rows);
    void         round();
    // Optional per-round draft cap for multi-slot scheduling (-1: uncapped; ignored when window_explicit).
    void         set_round_cap(int32_t max_drafts) { round_cap_ = max_drafts; }
    // several conversations (--parallel): run_planned() is round()'s second half (the append of the plan
    // prepare() made, then its finish); set_no_draft(true) makes the following prepare()s propose no drafts (a plain
    // one-token step the caller may batch with other conversations'); add_verify_ms() counts a batched step's time.
    void         run_planned();
    void         set_no_draft(bool v) { no_draft_ = v; }
    // what run_planned() would ask the backend for on a plain one-token plan: true and the sampler's
    // top_k / top_p / min_p when it takes the compact nucleus path; finish_batched() then takes the batched step's
    // summary when the backend gave one, else the row, exactly as run_planned() does.
    bool         nucleus_request(int32_t & top_k, float & top_p, float & min_p) const;
    void         finish_batched(const std::vector<float> & rows, const std::vector<top_nucleus> & nucs);
    void         add_verify_ms(double ms) { st_.verify_ms += ms; }
    // batched drafting (MAYA_NC_BATCH_DRAFT; several conversations' verify windows in one batched step):
    // set_row_cap(n) holds the following plans to n inputs at most (the pending token and n - 1 drafts; 0: no cap).
    // A plan with drafts, no carry (plan_carry() == 0) and no first positions (plan_placed()) may then be appended
    // by the caller as a step_input with `more` (its verify_window as the plan says); finish_batched() takes its
    // rows or summaries, one per input, and cuts the sequence back as finish() does. note_verify_ms() is
    // add_verify_ms() that also gives the round's policy record its share of the step's time.
    void         set_row_cap(int32_t rows) { row_cap_ = rows; }
    const plan & planned() const { return plan_; }
    size_t       plan_carry() const { return base_; }
    bool         plan_placed() const { return placed_ || s_.first_pos < 0; }
    void         note_verify_ms(double ms) {
        st_.verify_ms += ms;
        last_verify_ms_ = ms;
    }
    // prepare() in two halves, so that the caller can ask the MTP head for several conversations in one
    // backend::draft_batch(). prepare_split() is prepare() up to the head: it returns false when the round does not
    // ask the head (the plan is made: planned()), or true with `ask` filled for draft_batch(); prepare_join() then
    // takes the chain back, with this round's share of the batched draft's time, and makes the plan. The two
    // together plan what prepare() plans from the same head rows.
    // set_mtp_ask_cap(n): the head is asked for n drafts at most (0: no cap of its own).
    // trim_plan(k) cuts the planned round back to its first k drafts (the caller's fit of several rounds to one
    // step's rows; 0: a round without drafts), before the plan is appended. plan_keep_p() gives, for each planned
    // draft, the confidence that it and the drafts before it are kept (non-increasing): the head's own for its
    // drafts, for the lookup's also what its drafts did in this request so far. plan_free(): the first drafts
    // the request wants whatever their confidence (spec_n_min).
    bool         prepare_split(draft_chain & ask);
    const plan & prepare_join(draft_chain & ask, double draft_ms);
    void         set_mtp_ask_cap(int32_t n) { mtp_ask_cap_ = n; }
    void         trim_plan(size_t k);
    void         plan_keep_p(std::vector<float> & out) const;
    size_t       plan_drafts() const { return prop_.tokens.size(); }
    size_t       plan_free() const { return std::min(prop_.tokens.size(), (size_t) std::max(0, dp_.n_min)); }

    // After the last round, also after a halt: brings the sequence to the prompt and everything written but the
    // last token, and frees the restore point. Not after an exception: abandon() then frees what it can.
    void settle();
    void abandon() noexcept;

    int64_t             generated() const { return n_gen_; }
    const char *        finish_word() const { return finish_; }  // "stop", "length", or "cancel" (a halt)
    int                 halt_code() const { return halt_; }
    const draft_stats & stats() const { return st_; }
    bool                drafting() const { return dp_.on(); }
    // the lookup through JSON escaping: its rounds, drafts offered and kept (they are in stats() as the lookup's)
    void                json_stats(uint64_t & rounds, uint64_t & offered, uint64_t & kept) const {
        rounds  = json_rounds_;
        offered = json_offered_;
        kept    = json_kept_;
    }

  private:
    bool   consume(const float * row, int64_t at);
    bool   consume_argmax(int32_t tok, int64_t at);
    void   finish_argmax(const std::vector<int32_t> & ids);
    // The verify step from each row's top list (sampler::sample_top): the backend copied top_need() entries a row
    // instead of the rows. Only for a request the plain draw serves (no LP row, no start mask, point-mass drafts).
    bool   consume_top(const top_logit * t, int64_t at);
    void   finish_top(const std::vector<top_logit> & t);
    void   finish_nucleus(const std::vector<top_nucleus> & nucs);
    // finish_argmax's and finish_top's round: `got` rows, step(r, at) writes row r's token and says whether to go on
    template <class F>
    void   finish_known(size_t got, const char * what, F && step);
    // The rest of a decode step, its token already chosen (sampled, forced, a draft kept, or a residual's draw):
    // the history, the T / LP / STAT lines, the end set and the halt. `lp_done`: lp_ already holds the token's row.
    bool   write_token(const float * row, int64_t at, int32_t tok, bool lp_done);
    bool   forced_now() const;  // the thinking budget is spent, or WRAP came
    void   flush_carry();
    // the positions of the first append after a prompt that ended at a picture (nullptr otherwise, and from the second
    // append on: those follow the sequence's own last position)
    const int32_t * first_positions(size_t n);
    void           rp_drop();
    double rate(draft_source s) const;
    void   cut(draft_proposal & p, bool trusted) const;
    void   record_round(size_t k, size_t kept);
    // prepare()'s pieces (nc_draft.cpp) and what they hand one another
    struct prep {
        int32_t     hard_max = 0, n = 0;
        bool        use_pol = false, drafting = false, ask = false, have_lk = false;
        int         lk_take = 0;
        draft_query qm;             // ask: what the head is asked
        double      held_ms = 0.0;  // prepare_split: the draft time before the batched draft
        std::chrono::steady_clock::time_point t;
    };
    bool         prepare_ask();
    void         prepare_head();
    const plan & prepare_plan();
    prep         pq_;
    int32_t      row_cap_     = 0;  // batched drafting: inputs of one plan at most (0: no cap)
    int32_t      mtp_ask_cap_ = 0;  // ... and drafts the head is asked for at most (0: no cap of its own)

    decode_setup s_;
    draft_params dp_;
    uint32_t     n_vocab_    = 0;
    int32_t      eff_window_ = 1;
    bool         adaptive_   = false;
    bool         no_draft_   = false;
    draft_policy   local_pol_;
    draft_policy * pol_      = nullptr;

    bool         done_   = false;
    const char * finish_ = "cancel";
    int          halt_   = 0;
    int64_t      n_gen_        = 0;
    bool         think_open_   = false;
    bool         think_closed_ = false;
    int64_t      think_n_      = 0;
    int32_t      round_cap_    = -1;
    int32_t      pending_      = -1;
    int32_t      last_tok_   = -1;

    std::vector<int32_t> hist_;   // the prompt and everything written
    std::vector<int32_t> carry_;  // written tokens the sequence gave up in a rollback, to append again
    std::vector<int32_t> first_pos_buf_;  // first_positions(): one per input of the request's first append
    bool                 placed_  = false;  // the first append was made (its positions are not needed again)
    restore_point        rp_;     // at the sequence's length before the round (id -1: none)
    plan                 plan_;
    size_t               live0_ = 0;  // the inputs the sequence held at the start (the prompt)
    size_t               base_ = 0;  // plan_.input: carry_ [0, base_), the pending token, the drafts
    draft_proposal       prop_, lk_;
    draft_source         src_              = draft_source::none;
    int32_t              n_cur_            = 2;
    int32_t              last_match_       = 0;
    int32_t              last_asked_k_     = 0;
    int32_t              last_draft_steps_ = 0;
    double               last_draft_ms_    = 0.0;
    double               last_verify_ms_   = 0.0;

    mtp_drafter                     mtp_;
    std::unique_ptr<lookup_drafter> lookup_;
    std::unique_ptr<json_lookup>    json_;   // the lookup through JSON escaping (decode_setup::vocab)
    std::vector<int32_t>            json_toks_;
    uint64_t                        json_rounds_ = 0, json_offered_ = 0, json_kept_ = 0;
    bool                            json_round_  = false;
    std::unique_ptr<sampler>        q_smp_;  // the draft's distribution q: the request's settings, a copy
    rng256                          d_rng_;  // the drafts' draws, the acceptance tests, the residuals
    std::vector<std::pair<int32_t, double>> pdist_;  // the target's distribution at the row being verified
    logprob_out                     lp_;
    std::string                     buf_;
    draft_stats                     st_;
    uint64_t                        stat_kept_ = 0, stat_offered_ = 0;
    uint64_t                        stat_rounds0_ = 0;
    double                          stat_draft0_ = 0.0, stat_verify0_ = 0.0;
    std::vector<float>              rows_;
    std::vector<int32_t>            argmax_rows_;
    std::vector<top_logit>          tops_;
    std::vector<top_nucleus>        nuclei_;
    std::chrono::steady_clock::time_point t0_;
};

// --- batched drafting: fitting several rounds' drafts to one batched step ---------------------------------------------
// What one conversation's round cost of a batched step, for its draft policy (note_verify_ms): the policy weighs a
// round with drafts against a plain one, so it must see what its drafts add to the step and not a share of the
// whole. A step of g conversations without drafts (rows == g) costs base(g), kept as a moving mean; a step with
// drafts costs that and `extra` for its rows - g draft rows. A conversation with n rows is charged base / g and
// (n - 1) draft rows of the extra. Before base(g) is known: its rows' share of the step.
struct bd_cost {
    static constexpr int kMax = 32;
    double base[kMax + 1] = {};
    bool   known[kMax + 1] = {};
    // a step of `g` conversations and `rows` rows took `ms`
    void observe(int g, int rows, double ms) {
        if (g < 1 || g > kMax || rows != g || !(ms > 0.0)) {
            return;
        }
        base[g]  = known[g] ? 0.8 * base[g] + 0.2 * ms : ms;
        known[g] = true;
    }
    // what a conversation with n of the step's rows is charged
    double charge(int g, int rows, double ms, int n) const {
        if (g < 1 || rows < g || n < 1) {
            return ms;
        }
        if (rows == g || g > kMax || !known[g]) {
            return ms * (double) n / (double) rows;
        }
        const double b = std::min(base[g], ms);
        return b / (double) g + (ms - b) * (double) (n - 1) / (double) (rows - g);
    }
};

// What a batched round of a given row count takes, learned from the rounds themselves: a moving mean per row count
// and, from two counts on, the line through them. line() gives the time of a step of `rows` rows and what one more
// row adds; false while fewer than two row counts were seen or the fit does not rise with the rows.
struct bd_rows_ms {
    static constexpr int kMax = 32;
    double ms[kMax + 1] = {};
    bool   known[kMax + 1] = {};
    void   observe(int rows, double t) {
        if (rows < 1 || rows > kMax || !(t > 0.0) || !std::isfinite(t)) {
            return;
        }
        ms[rows]    = known[rows] ? 0.8 * ms[rows] + 0.2 * t : t;
        known[rows] = true;
    }
    bool line(int rows, double & step_ms, double & row_ms) const {
        double n = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (int r = 1; r <= kMax; ++r) {
            if (known[r]) {
                n += 1.0;
                sx += r;
                sy += ms[r];
                sxx += (double) r * r;
                sxy += (double) r * ms[r];
            }
        }
        const double den = n * sxx - sx * sx;
        if (n < 2.0 || !(den > 0.0)) {
            return false;
        }
        const double b = (n * sxy - sx * sy) / den;
        const double a = (sy - b * sx) / n;
        step_ms        = a + b * (double) rows;
        row_ms         = b;
        return b > 0.0 && step_ms > 0.0;
    }
    // MAYA_NC_BATCH_FIT_CONVS=1: the same by the step's conversations. One line through every row count mixes steps
    // of different conversation counts: with one or two conversations a step has one or two rows and no weight read
    // in common with a third, so the line from them to the 8 rows of four conversations is far steeper than what a
    // draft row adds to a step of four (measured: 1.1 to 2.4 ms a row from the line, 0.65 ms from 4 to 8 rows), and
    // drafts that pay are cut. Here a moving mean is kept per (conversations, rows) and the cost of a row is the
    // slope within the conversation counts, pooled over them (each count with its own level); the step's time is
    // the level of its own count. False while no count was seen with two row counts or the slope does not rise.
    static constexpr int kMaxConvs = 16;
    double gms[kMaxConvs + 1][kMax + 1] = {};
    bool   gknown[kMaxConvs + 1][kMax + 1] = {};
    void   observe(int convs, int rows, double t) {
        observe(rows, t);
        if (convs < 1 || convs > kMaxConvs || rows < convs || rows > kMax || !(t > 0.0) || !std::isfinite(t)) {
            return;
        }
        // a round held up by something else (a request that starts or ends) says little about its rows: capped
        double & m          = gms[convs][rows];
        m                   = gknown[convs][rows] ? 0.8 * m + 0.2 * std::min(t, 1.5 * m) : t;
        gknown[convs][rows] = true;
    }
    // Rounds whose drafts were all cut measure one row count only, so a cost of a row that came out too high would
    // stay: after kProbeEvery of them in a row the next round's drafts ride whatever the cost, and are measured.
    static constexpr int kProbeEvery = 32;
    int  cut_run = 0;
    bool probe_due() const { return cut_run >= kProbeEvery; }
    void fitted(int offered, int taken) {
        if (offered > 0) {
            cut_run = taken > 0 ? 0 : cut_run + 1;
        }
    }
    bool line_convs(int convs, int rows, double & step_ms, double & row_ms) const {
        double sxx = 0.0, sxy = 0.0, own_x = 0.0, own_y = 0.0;
        bool   own = false;
        for (int g = 1; g <= kMaxConvs; ++g) {
            double n = 0.0, sx = 0.0, sy = 0.0;
            for (int r = g; r <= kMax; ++r) {
                if (gknown[g][r]) {
                    n += 1.0;
                    sx += r;
                    sy += gms[g][r];
                }
            }
            if (n < 1.0) {
                continue;
            }
            const double mx = sx / n, my = sy / n;
            for (int r = g; r <= kMax; ++r) {
                if (gknown[g][r]) {
                    sxx += ((double) r - mx) * ((double) r - mx);
                    sxy += ((double) r - mx) * (gms[g][r] - my);
                }
            }
            if (g == convs) {
                own   = true;
                own_x = mx;
                own_y = my;
            }
        }
        if (!(sxx > 0.0)) {
            return false;
        }
        const double b = sxy / sxx;
        if (!(b > 0.0) || !own) {
            return false;
        }
        step_ms = own_y + b * ((double) rows - own_x);
        row_ms  = b;
        return step_ms > 0.0;
    }
};

// One round's drafts for bd_fit: p[i] is the confidence that drafts 0..i are all kept (spec_decoder::plan_keep_p,
// non-increasing), n their count, n_free the first of them that are wanted whatever their confidence.
struct bd_fit_in {
    const float * p      = nullptr;
    int           n      = 0;
    int           n_free = 0;
};

// The drafts of several rounds that go into one batched step of at most `cap` rows, `base_rows` of which are there
// whatever the drafts (a row a conversation: its pending token). take[i] becomes the number of round i's drafts
// that ride, always its first ones. They are taken by expected value: the draft most likely to be kept next (a
// tie: the round that has fewer so far), while a row is left and the draft pays for its row. It pays when the
// step's tokens a millisecond rise with it: a step of the rows so far takes step_ms and writes E tokens (a token a
// conversation, and each draft taken counts its confidence), one more row adds row_ms, so a draft of confidence p
// pays when (E + p) / (step_ms + row_ms) > E / step_ms. step_ms <= 0 or row_ms <= 0 (not measured yet): every
// draft pays. A round's first n_free drafts need no pay. Returns the expected tokens of the step.
inline double bd_fit(const std::vector<bd_fit_in> & in, int cap, int base_rows, double step_ms, double row_ms,
                     std::vector<int> & take) {
    take.assign(in.size(), 0);
    int    rows = base_rows;
    double e    = (double) base_rows;
    double t    = step_ms;
    while (rows < cap) {
        int   best = -1;
        float bp   = -1.0f;
        for (size_t i = 0; i < in.size(); ++i) {
            const int k = take[i];
            if (k >= in[i].n || in[i].p == nullptr) {
                continue;
            }
            const float p = in[i].p[k];
            if (p > bp || (p == bp && best >= 0 && k < take[(size_t) best])) {
                best = (int) i;
                bp   = p;
            }
        }
        if (best < 0) {
            break;
        }
        const bool   free_one = take[(size_t) best] < in[(size_t) best].n_free;
        const double p        = (double) bp;
        bool         pays     = true;
        if (!free_one && step_ms > 0.0 && row_ms > 0.0) {
            pays = p * t > e * row_ms;
        }
        if (!pays) {
            // (the best draft left does not pay: none after it does, but a round's free drafts still come)
            for (size_t i = 0; i < in.size() && rows < cap; ++i) {
                while (in[i].p != nullptr && take[i] < in[i].n && take[i] < in[i].n_free && rows < cap) {
                    e += (double) in[i].p[take[i]];
                    ++take[i];
                    ++rows;
                }
            }
            break;
        }
        ++take[(size_t) best];
        ++rows;
        e += p;
        t += row_ms > 0.0 ? row_ms : 0.0;
    }
    return e;
}

// --- checks ----------------------------------------------------------------------------------------------------------

// `--sampler-test`: speculative sampling against the plain draw, on rows of its own (no model) and on the decode
// loop's made-up model. For several sampler settings and rows it checks the verify rule between two distributions
// p and q (drafts stand min(1, p/q) of the time, the tokens have p's distribution, a rejected draft's token
// max(0, p - q)), that greedy drafting writes the plain tokens, that a seeded sampled request repeats its answer,
// and over many seeded requests (chi-square) that drafting keeps the plain draw's distribution. One line per check
// on `out`, then `sampler-test: PASS|FAIL ...`. Returns the number of failed checks.
int sampler_test(std::ostream & out, uint64_t seed = 1, int64_t draws = 200000);

// The statistics those checks read, for any other check: the upper tail of a chi-square as a normal deviate, and the
// chi-square of two count samples against "one distribution" (a 2 x K table, cells expecting under 5 draws pooled).
double chi2_z(double chi2, double df);
double chi2_homogeneity(const std::map<int32_t, int> & a, const std::map<int32_t, int> & b, double & df);

}  // namespace nc
