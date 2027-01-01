// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/grammar.md
// Project Maya - Maya-Core
//
// The engine's token sampler. It runs on the host over one row of FP32 logits (n_vocab values) and picks the next
// token: temperature, top_k, top_p, min_p, the repetition / frequency / presence penalties over a window of the
// token history, a logit bias and a seed; it also gives the row's log-probabilities for the LP lines.
// An explicit native grammar optionally masks decoded token pieces before filtering; otherwise the sampler
// sees token ids only. Stop tokens remain the caller's responsibility.
//
// Specification: llama.cpp at commit c1ba741d (MIT), read for its semantics; the code here is written for this
// engine. The places read:
//   common/sampling.cpp:337-350   the logit bias is pushed first, before the configurable list (with the GGUF's
//                                 tokenizer.ggml.suppress_tokens as -inf biases; Qwen4's converter writes none)
//   common/common.h:268-278       the default list: penalties, dry, top_n_sigma, top_k, typ_p, top_p, min_p, xtc,
//                                 temperature (dry, top_n_sigma, typ_p and xtc are off by default and not here)
//   common/sampling.cpp:409-414   last, dist (a softmax and one draw), or greedy for temperature 0
//   src/llama-sampler.cpp         logit bias 3898, penalties 2892-2953, top_k 322, top_p 1556, min_p 1756,
//                                 temperature 266, dist 1157, greedy 1054
// One difference: a penalty_last_n of -1 counts the whole history here, as Maya's server describes the window
// (serve/server.py:1675-1678; its engine client sends a request's -1 as 4096, 1699-1700), where c1ba741d clamps a
// negative window to 0, no penalties (src/llama-sampler.cpp:3182), and its server and CLI refuse one.
//
// THE CHAIN, in this order (llama.cpp's default chain for these knobs, as c1ba741d builds it):
//   1. logit_bias    logit[id] += bias; -inf bans the token; an id given twice gets both biases
//   2. penalties     for each token that is c > 0 times in the window:
//                      logit = logit <= 0 ? logit * repeat_penalty : logit / repeat_penalty
//                      logit -= c * frequency_penalty + presence_penalty
//   3. top_k         the k largest logits (k <= 0 or k >= n_vocab: off)
//   4. top_p         softmax over what is left, at temperature 1, most likely first: the shortest prefix whose
//                    probability reaches top_p (top_p >= 1: off; top_p <= 0 keeps the most likely token)
//   5. min_p         the tokens whose probability, at temperature 1, is at least min_p times the most likely one's
//                    (min_p <= 0: off; above 1 the most likely token alone)
//   6. temperature   logit / temperature, then a softmax over what is left
//   7. draw          one 64-bit draw of the request's generator picks a token by its probability
// The bias comes before the penalties: c1ba741d pushes it ahead of the configurable list, whose first entry is the
// penalties. That matters for a biased token that is also penalised: (logit + bias) / repeat_penalty, not
// logit / repeat_penalty + bias. top_p and min_p see the distribution at temperature 1: the temperature only
// reshapes the tokens they keep.
// GREEDY (temperature <= 0): the largest logit after steps 1-2, the lowest id winning a tie; steps 3-7 do not
// change it and no draw is made. A temperature of +inf draws uniformly from what steps 3-5 keep.
//
// SAME SEED + SAME LOGITS = SAME TOKEN, on every OS and compiler (same parameters and history):
//   - the generator is xoshiro256** (Blackman and Vigna, public domain) seeded with splitmix64: integer-only;
//   - the decisions (top_p, min_p, the draw) use integer weights, w = 2^40 * 2^-y, y = (max logit - logit) *
//     log2(e) / T computed in double (a subtraction, then a product: nothing a compiler may fuse into an FMA),
//     then a 64-entry table and a cubic in fixed point. Sums are exact uint64 sums, so neither the summation
//     order, a libm exp nor FMA contraction can move a token; the penalties are computed in double with exact
//     products, for the same reason;
//   - ties go to the lower id everywhere (top_k's boundary, top_p's order, greedy);
//   - the draw walks the surviving tokens in id order and picks the first whose running weight passes
//     floor(r * W / 2^64), r the 64-bit draw and W the total weight.
// A token whose probability is below about 2^-40 of the most likely token's has weight 0 and is never drawn
// (llama.cpp's float softmax would draw it once in 10^12 tries). A NaN logit counts as -inf, +inf as FLT_MAX.
// Every sample() in sampled mode costs exactly one 64-bit draw (also with one token left), greedy none: so a run
// that checks drafts by sampling the target row at each draft position, keeping drafts while they match, emits
// the tokens of a run without drafts, and a request that goes on from one whose k tokens were sampled continues
// its stream after advance(k).
//
// LOG-PROBABILITIES (LP lines; serve/server.py:702-708, docs/SETTINGS.md "Token log-probabilities"): the
// log-softmax of the row after steps 1-2, at temperature 1, over the whole vocabulary, before top_k / top_p / min_p.
// That is OpenAI's convention as Maya's server documents it: the same numbers whatever the request's temperature,
// greedy included, and a sampled token may be missing from its own top list. "After the penalties" includes the
// bias, which comes before them in the chain: a banned token reads -inf (the server writes -9999) and is never
// listed. (llama.cpp's own server reports the raw logits' softmax instead, tools/server/server-common.cpp:1830;
// Maya's server reads these numbers.) The top list: the n most likely tokens with a chance, most likely first, a
// tie by the lower id; n is sampling_params::logprobs, at most n_vocab (the server asks 0..20; 0 = the token's own
// logprob only). These are reported numbers, not decisions: the exps are a polynomial in float, summed in double,
// so a logprob is within about 1e-6 of the exact value, plus its own float rounding.
//
// GEN keys (the server's engine client, serve/server.py:1594-1726) and the fields they set: temperature, top_p,
// top_k, min_p, penalty_repeat (repeat_penalty), penalty_freq (frequency_penalty), penalty_present
// (presence_penalty), penalty_last_n, logit_bias=<id>:<bias>,... (logit_bias), logprobs=<n> (logprobs); seed=<n>
// is reset()'s seed (sampler::entropy_seed() for a request without one). A key that is absent keeps the default
// below, which is the protocol's (docs/maya-core/PROTOCOL.md 3.2): greedy, no filter, no penalty, no bias.
//
// USE (one sampler per conversation slot; not thread-safe; a copy is a snapshot that continues identically):
//   q4::sampler s(n_vocab);
//   s.reset(params, seed);                    // a request
//   s.accept(prompt.data(), prompt.size());   // the prompt counts for the penalties, as in llama.cpp's server
//   loop: id = s.sample(logits, want_lp ? &lp : nullptr); s.accept(id);
// sample() does not add its token to the history: accept() every token the sequence gets (sampled, forced or a
// verified draft). A forced token's LP figures come from logprobs(logits, id, out).
// Without an explicit grammar, after the first sample() of a request no call allocates (the buffers live in the sampler; out-vectors keep their
// capacity), except the penalty window's first growth to its size beyond 4096 tokens.

#pragma once

#include "q4_grammar.h"
#include <optional>
#include <memory>
#include <string>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

class q4_dev_ops;
struct q4_launch;

namespace q4 {

// A request's sampling settings. The defaults are a GEN line without sampler keys: greedy, the whole vocabulary,
// no penalty, no bias, no LP row.
struct sampling_params {
    float   temperature       = 0.0f;   // <= 0: greedy (the protocol's default); > 0: sampled
    int32_t top_k             = 0;      // <= 0: off
    float   top_p             = 1.0f;   // >= 1: off
    float   min_p             = 0.0f;   // <= 0: off
    float   repeat_penalty    = 1.0f;   // 1: off; finite and > 0
    float   frequency_penalty = 0.0f;   // 0: off (negative values favour repeats)
    float   presence_penalty  = 0.0f;   // 0: off
    int32_t penalty_last_n    = 64;     // the window: the last n accepted tokens; 0: no penalties; -1: all of them
    std::vector<std::pair<int32_t, float>> logit_bias;  // (id, additive bias); -inf bans, +inf forces
    int32_t logprobs          = 0;      // alternatives in an LP row (0..n_vocab), when sample() is given an out
};

// One entry of a row's top list (the verify step's lists from the GPU): a logit and its id.
struct top_logit {
    float   v;
    int32_t id;
};

// One LP row: the token's log-probability and the row's most likely tokens.
struct logprob_out {
    int32_t                                id      = -1;
    float                                  logprob = 0.0f;  // -inf: the reported distribution gives it no chance
    std::vector<std::pair<int32_t, float>> top;             // (id, logprob), most likely first
};

// xoshiro256** seeded with splitmix64: the same stream from the same seed everywhere.
class rng256 {
  public:
    explicit rng256(uint64_t s = 0) { seed(s); }
    void     seed(uint64_t s);                                     // the state: four splitmix64 outputs of s
    void     set_state(uint64_t a, uint64_t b, uint64_t c, uint64_t d);  // a raw state (not all zero)
    uint64_t next();
    double   uniform();  // [0, 1): the top 53 bits of next() times 2^-53

  private:
    uint64_t s_[4];
};

class sampler {
  public:
    // n_vocab: the logit row's length, 1 .. 2^23. Throws q4::error outside that.
    explicit sampler(int32_t n_vocab);

    // Starts a request: its settings, its seed, an empty history. Throws q4::error, naming the GEN key, for a
    // setting that cannot be used (a NaN, repeat_penalty <= 0, penalty_last_n < -1, a bias id outside the vocabulary);
    // the sampler is then unchanged.
    void reset(const sampling_params & p, uint64_t seed);

    // Adds a token to the history the penalties count. Ids outside [0, n_vocab) (a picture's slots) are skipped.
    void accept(int32_t id);
    // Attach after penalty prompt history; prompt/cache tokens never enter the grammar.
    void constrain(const grammar &state, std::shared_ptr<const std::vector<std::string>> pieces,
                   std::shared_ptr<const std::vector<uint8_t>> ends, int32_t after = -1);
    bool constrained() const { return grammar_.has_value(); }
    void accept(const int32_t * ids, size_t n);  // the same as n accept(id), but reads only the window's tail

    // Picks the next token from logits[0 .. n_vocab). With lp, also fills its LP row. Returns -1 only when every
    // token is banned (-inf or NaN after the bias): the request cannot go on.
    int32_t sample(const float * logits, logprob_out * lp = nullptr);

    // True when this sampler can run directly on device logits without copying [n_vocab] back to host
    // (no logit_bias and no active repetition/frequency/presence penalties).
    bool gpu_eligible() const { return !adjust_; }

    // Queues the exact GPU nucleus / top-p sampler (F31) directly on device logits [n_vocab], writing
    // the sampled token id to d_out_tok[0] without copying logits to host. Returns true if queued on GPU
    // (consuming 1 RNG draw when non-greedy); returns false without modifying RNG state if ineligible or
    // unsupported by the backend (CPU / SYCL / emu).
    bool sample_device_async(q4_dev_ops & ops, const q4_launch & l, const float * d_logits, int32_t * d_out_tok);

    // Samples directly from device logits [n_vocab] via F31 GPU nucleus/top-p when eligible and supported,
    // copying only 4 bytes (the winning token id) back to host; seamlessly falls back to host copy + sample()
    // when ineligible (bias/penalties/logprobs) or on CPU / SYCL / emu backends.
    int32_t sample_device(q4_dev_ops & ops, const q4_launch & l, const float * d_logits, int32_t * d_out_tok,
                          logprob_out * lp = nullptr);

    // The length of the top list sample_top() takes in place of the whole row: top_k when a draw reads only the
    // row's top_k best logits (sampled, no bias, no penalties, 1 <= top_k < n_vocab, top_k at most the heap's
    // bound); 0 when it needs the row (greedy among them).
    int32_t top_need() const;

    // sample() from the row's top list: t[0 .. n) are the row's n = top_need() best logits by (logit descending, id
    // ascending), and every logit of the row is finite. The same token and the same use of the generator as
    // sample() on the whole row. No LP row.
    int32_t sample_top(const top_logit * t, size_t n);

    // The LP row of a given token at this row, without a draw (a forced token: the end of thinking, a start).
    void logprobs(const float * logits, int32_t id, logprob_out & out);

    // The distribution sample() draws from at this row: (id, probability) of every token it can pick, in id order
    // (greedy: the one token, 1.0). For tests and for a draft check that needs the target distribution.
    void distribution(const float * logits, std::vector<std::pair<int32_t, double>> & out);

    // Skips n draws of the generator, as n sampled tokens would (a greedy sampler has none to skip).
    void advance(uint64_t n);

    bool                    greedy() const { return greedy_; }
    bool                    plain_greedy() const { return greedy_ && !adjust_; }
    int32_t                 n_vocab() const { return n_vocab_; }
    const sampling_params & params() const { return p_; }
    uint64_t                draws() const { return draws_; }  // generator outputs used since reset()
    uint64_t                seed() const { return seed_; }    // reset()'s seed (another stream derives from it)

    // A seed for a request without one: the clock, std::random_device and a call counter. Not reproducible.
    static uint64_t entropy_seed();

  private:
    struct cand {
        float    logit;  // after bias and penalties; +inf as FLT_MAX
        int32_t  id;
        uint64_t w;      // integer weight (2^40 for the most likely token)
    };
    static bool better(const cand & a, const cand & b) {  // the total order: larger logit, then lower id
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    }
    struct better_t {  // better() as a function object, which the algorithms inline
        bool operator()(const cand & a, const cand & b) const { return better(a, b); }
    };

    const float * adjusted(const float * logits);    // the row after bias and penalties (logits itself without them)
    int32_t       argmax(const float * src) const;
    size_t        filter(const float * src);         // steps 3-6: the survivors in cand_, id order; sets wsum_
    size_t        cut(size_t n, bool sorted, bool have1, uint64_t total1, float lmax);  // filter()'s steps 4-6
    int32_t       draw(size_t n);                    // the draw over cand_[0, n) and wsum_ (n > 0)
    size_t        nucleus(size_t n, double target);  // top_p's cut over cand_ in id order, without a sort
    size_t        keep_best(size_t n, bool sorted);
    void          fill_lp(const float * src, int32_t id, logprob_out & out);
    void          count(int32_t id);
    void          uncount(int32_t id);
    void          clear_history();

    int32_t grammar_after_ = -1;
    std::optional<grammar> grammar_;
    std::shared_ptr<const std::vector<std::string>> pieces_;
    std::shared_ptr<const std::vector<uint8_t>> ends_;
    int32_t         n_vocab_;
    sampling_params p_;
    uint64_t        seed_   = 0;
    bool            greedy_ = true;
    bool            adjust_ = false;  // a bias or penalties: the row is copied to work_ and changed there
    bool            pen_on_ = false;
    double          s1_     = 0.0;    // log2(e): weights at temperature 1 (top_p, min_p)
    double          sT_     = 0.0;    // log2(e) / temperature: the draw's weights
    rng256          rng_;
    uint64_t        draws_ = 0;
    uint64_t        wsum_  = 0;

    std::vector<float>    work_;     // n_vocab: the adjusted row
    std::vector<float>    dev_buf_;  // n_vocab: host fallback buffer for sample_device()
    std::vector<cand>     cand_;     // n_vocab: candidates
    std::vector<int32_t>  idx_;      // n_vocab: nucleus()'s working list
    std::vector<uint64_t> hist_;     // 2048: nucleus()'s histogram
    std::vector<cand>     lp_heap_;  // logprobs: the n most likely

    // the penalties' history: counts of the window's tokens
    std::vector<int32_t> ring_;   // the window's tokens (penalty_last_n > 0), oldest at ring_head_ once full
    size_t               ring_head_ = 0;
    std::vector<int32_t> cnt_;    // n_vocab: times each id is in the window
    std::vector<int32_t> seen_;   // n_vocab: the ids with cnt_ > 0 (seen_n_ of them, unordered)
    std::vector<int32_t> slot_;   // n_vocab: an id's place in seen_
    size_t               seen_n_ = 0;
};

// Internals, exposed for the tests.
namespace sampling_detail {
uint64_t splitmix64(uint64_t & state);          // advances state, returns the next output
uint64_t mulhi64(uint64_t a, uint64_t b);       // the high 64 bits of a * b
uint64_t pow2_neg_q40(double y);                // about 2^40 * 2^-y for y >= 0 (0 from y >= 41), integer arithmetic
float    exp_neg(float x);  // exp(x) for x <= 0 within 1e-6 relative; 0 for x <= -87, -inf and NaN; 1 for x >= 0
}  // namespace sampling_detail

}  // namespace q4
