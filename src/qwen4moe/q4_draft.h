// Project Maya - qwen4moe
//
// Drafting: the decode loop of a request, with and without speculative drafts (docs/qwen4moe/PROTOCOL.md section 8).
// It runs in the engine process on the backend contract alone (q4_backend.h: draft(), append() with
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
// proposal at its full length. The MTP head's drafts are also held to their worth (spec_adapt, on by default):
// position i is offered while the share of drafts the verify keeps there pays for what it costs in this request's
// measured times (spec_decoder::mtp_len) - a backend whose verify step of a few inputs costs close to as many steps
// (or a model whose head is often wrong) gets short rounds, one with cheap verifies longer ones.

#pragma once

#include "q4_backend.h"
#include "q4_sampler.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

enum class draft_source : uint8_t { none = 0, mtp = 1, lookup = 2, trained = 3 };
constexpr int     DRAFT_SOURCES = 4;
constexpr int32_t SPEC_MAX      = 16;  // the largest window: the pending token and 15 drafts

// One request's drafting settings: the start's (serve_options::draft) with the request's keys over them.
struct draft_params {
    bool    mtp          = false;  // the MTP head drafts (needs backend_info::mtp)
    bool    lookup       = false;  // the prompt lookup drafts (GEN suffix_draft)
    int32_t window       = 8;      // GEN spec: inputs a round checks, 1..16 (1: no drafts)
    int32_t n_min        = 0;      // GEN spec_n_min: drafts offered whatever their confidence, 0..15
    float   min_p        = 0.5f;   // GEN spec_min_p: the confidence floor of one draft, 0..1
    float   cum          = 0.0f;   // GEN spec_cum: the cumulative floor, 0..1 (0: off)
    int32_t lookup_min   = 2;      // the shortest suffix the lookup matches (GEN suffix_draft=<n> above 1)
    bool    lookup_trust = false;  // GEN lookup_trust
    bool    adapt        = true;   // GEN spec_adapt: the MTP drafts held to their measured worth (0: off)

    bool on() const { return window > 1 && (mtp || lookup); }
};

// A GEN key of the drafting: returns false when `key` is not one. For one that is, sets the field, or writes why
// the value cannot be used into `err` (the request is refused). Keys: spec, spec_n_min, spec_min_p, spec_cum,
// suffix_draft, lookup_trust, spec_adapt=0|1, and the engine's own spec_mtp=0|1 (the MTP head off / on for this
// request).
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
    int32_t         n_free      = 0;      // the first n_free drafts are wanted whatever their confidence
    float           p_min       = 0.0f;   // after them, the floor of one draft's confidence
    float           p_min_first = -1.0f;  // optional softer keep floor for step 0 (>= 0) while stopping step 1+ on p_min
    // A request with a sample (temperature above 0): the drafter draws each draft from the head's own row through
    // this sampler (a copy of the request's, so the same settings and history; its distribution is the draft's q)
    // instead of proposing the head's top token, and draws from this generator. Null: a point-mass draft.
    sampler * q_smp = nullptr;
    rng256 *  rng   = nullptr;
};

struct draft_proposal {
    std::vector<int32_t> tokens;
    std::vector<float>   cum;  // the confidence that drafts 0..i are all right, non-increasing; one per token: the
                               // head's probability of each draft (the top token's without q, the drawn one's with)
    std::vector<float>   q;    // when the tokens were drawn: their distributions, tokens.size() rows of n_vocab
                               // (0 where the sampler gives no chance); empty for point-mass drafts
    void                 clear() {
        tokens.clear();
        cum.clear();
        q.clear();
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

  private:
    std::vector<float> p_;
};

// Prompt lookup over the conversation's own tokens.
class lookup_drafter final : public drafter {
  public:
    explicit lookup_drafter(int32_t suffix_min = 2) : m_(suffix_min < 1 ? 1 : suffix_min) {}
    draft_source source() const override { return draft_source::lookup; }
    const char * name() const override { return "lookup"; }
    bool         reads_sequence() const override { return false; }
    void         begin(const int32_t * prompt, size_t n) override;
    void         wrote(int32_t tok) override;
    void         propose(const draft_query & q, draft_proposal & out) override;

    int32_t last_match() const { return match_; }  // the suffix length the last proposal matched (0: none)

  private:
    void     index(size_t i);
    uint64_t key_at(size_t end) const;

    int32_t                               m_;      // the suffix length that is indexed
    std::vector<int32_t>                  toks_;   // the conversation
    std::vector<int32_t>                  prev_;   // per position: the earlier position with the same m-gram key
    std::unordered_map<uint64_t, int32_t> head_;   // m-gram key -> the latest position it ends at
    int32_t                               match_ = 0;
};

// External draft-model drafter (--draft-model <file|dir> or --dflash <model>): runs a secondary q4::backend
// synchronized incrementally with the target conversation via restore points, proposing greedy or sampled drafts.
class model_drafter final : public drafter {
  public:
    model_drafter(std::unique_ptr<model> own_model, std::unique_ptr<backend> own_be, std::string label = "draft_model");
    explicit model_drafter(backend & borrowed_be, std::string label = "draft_model");
    ~model_drafter() override;

    draft_source source() const override { return draft_source::trained; }
    const char * name() const override { return label_.c_str(); }
    bool         reads_sequence() const override { return false; }
    void         begin(const int32_t * prompt, size_t n) override;
    void         wrote(int32_t tok) override;
    void         propose(const draft_query & q, draft_proposal & out) override;

  private:
    void drop_rp();

    std::unique_ptr<model>   own_m_;
    std::unique_ptr<backend> own_be_;
    backend *                be_     = nullptr;
    int32_t                  seq_    = -1;
    restore_point            rp_;
    int64_t                  rp_len_ = 0;
    std::vector<int32_t>     synced_;
    std::vector<float>       logits_;
    std::string              label_;
};

// Hidden-state-conditioned external drafter (--dflash <drafter.gguf>): attaches layer taps via backend::tap_layers(),
// reads trunk hidden states via backend::tap_read(), fuses tapped features through fc + norm + output head(s).
class tap_drafter final : public drafter {
  public:
    // Loads drafter GGUF and attaches taps on target_be. target_m supplies shared output.weight / n_embd / n_vocab
    // when the drafter file omits its own head. Throws q4::error on invalid file or incompatible target.
    tap_drafter(const std::string & path, const model & target_m, backend & target_be);
    ~tap_drafter() override;

    draft_source                source() const override { return draft_source::trained; }
    const char *                name() const override { return label_.c_str(); }
    bool                        reads_sequence() const override { return true; }
    void                        propose(const draft_query & q, draft_proposal & out) override;
    const std::vector<int32_t> & layers() const { return tap_layers_; }

  private:
    std::unique_ptr<gguf_model_file> file_;
    backend *                        target_be_ = nullptr;
    const model *                    target_m_  = nullptr;
    std::vector<int32_t>             tap_layers_;
    int64_t                          n_embd_    = 0;
    int64_t                          n_vocab_   = 0;
    float                            eps_       = 1e-6f;
    const gguf_tensor *              fc_w_      = nullptr;
    const gguf_tensor *              fc_b_      = nullptr;
    const gguf_tensor *              norm_w_    = nullptr;
    std::vector<const gguf_tensor *> heads_;  // output.weight or head.0.weight .. head.<k>.weight
    std::vector<float>               tapped_, h_in_, h_proj_, logits_;
    std::string                      label_;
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
    int32_t                think_end    = -1;   // -1: none
    int32_t                think_also   = -1;   // another id that ends the reasoning (-1: none)
    bool                   want_lp      = false;
    bool                   cvec         = false;  // every append steers with the loaded control vector (append_options)
    bool                   ablate       = false;  // every append projects the loaded refusal direction out
    float                  pcie_frac    = -1.0f;  // >= 0: per-request PCIe share override for hybrid CPU expert lane
    draft_params           draft;               // (mtp is dropped when the backend has no MTP head)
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
        bool                 spec_verify   = false;
        bool                 verify_window = false;
    };
    const plan & prepare();
    void         finish(const std::vector<float> & rows);
    void         round();

    // After the last round, also after a halt: brings the sequence to the prompt and everything written but the
    // last token, and frees the restore point. Not after an exception: abandon() then frees what it can.
    void settle();
    void abandon() noexcept;

    int64_t             generated() const { return n_gen_; }
    const char *        finish_word() const { return finish_; }  // "stop", "length", or "cancel" (a halt)
    int                 halt_code() const { return halt_; }
    const draft_stats & stats() const { return st_; }
    bool                drafting() const { return dp_.window > 1 && (dp_.mtp || dp_.lookup || !s_.more.empty()); }

  private:
    bool   consume(const float * row, int64_t at);
    bool   consume_greedy(int32_t tok, int64_t at);
    void   finish_greedy(const std::vector<int32_t> & toks);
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
    // The MTP drafts a round offers at most, of n: positions while each is worth its cost (prepare's note)
    int32_t mtp_len(int32_t n) const;
    void    note_append(size_t T, double ms);  // an append's time, by its inputs (mtp_len's costs)

    decode_setup s_;
    draft_params dp_;
    uint32_t     n_vocab_ = 0;

    bool         done_   = false;
    const char * finish_ = "cancel";
    int          halt_   = 0;
    int64_t      n_gen_  = 0;
    bool         think_open_ = false;
    int32_t      pending_    = -1;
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
    draft_source         src_   = draft_source::none;
    int32_t              n_cur_ = 2;
    // mtp_len's measurements: per draft position, the MTP drafts the verify reached and those it kept; the time of
    // an append of T inputs (a moving average, 0: none yet) and of one MTP draft step
    uint32_t mtp_seen_[SPEC_MAX] = {}, mtp_kept_[SPEC_MAX] = {};
    double   append_ms_[SPEC_MAX + 1]   = {};
    uint32_t append_cnt_[SPEC_MAX + 1]  = {};
    double   draft_step_ms_             = 0.0;
    uint32_t draft_cnt_                 = 0;
    uint64_t mtp_rounds_                = 0;

    mtp_drafter                     mtp_;
    std::unique_ptr<lookup_drafter> lookup_;
    std::unique_ptr<sampler>        q_smp_;  // the draft's distribution q: the request's settings, a copy
    rng256                          d_rng_;  // the drafts' draws, the acceptance tests, the residuals
    std::vector<std::pair<int32_t, double>> pdist_;  // the target's distribution at the row being verified
    logprob_out                     lp_;
    std::string                     buf_;
    draft_stats                     st_;
    uint64_t                        stat_rounds0_ = 0;
    double                          stat_draft0_ = 0.0, stat_verify0_ = 0.0;
    std::vector<float>              rows_;
    std::vector<int32_t>            greedy_toks_;
    std::chrono::steady_clock::time_point t0_;
};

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

}  // namespace q4
