// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// The engine's small modes besides --serve (docs/maya-core/PROTOCOL.md 10.1): a one-shot run over prompt ids
// given on the command line (--ids / --prompt-ids) or in a file (--tokens), greedy or with --temperature and the other
// sampler flags, its logit rows written to a file for
// comparing two builds bit for bit (--dump-logits); the measurements against a reference (--ppl over sequences of
// ids, --kld against a reference's logits, with --kld-save); the CPU lane's own speed (--bench-lane); and one picture
// through the vision tower alone (--encode-image / --dump-image). q4_main parses the flags and prints; this file does
// the work. Everything that reads the model goes through the backend contract (q4_backend.h), so the tests run it on
// the fake backend too; --bench-lane times the CPU lane's kernels and --encode-image runs the CPU tower, which needs
// no text model.

#pragma once

#include "q4_backend.h"
#include "q4_draft.h"
#include "q4_sampler.h"  // sampling_params: --temperature and the other sampler flags of a one-shot run
#include "q4_vision.h"  // rgb_image, image_size

#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

class model;
class drafter;

// Token ids in a text: whole numbers separated by commas and / or white space (a file of --tokens, the value of
// --ids). Returns "" or what is wrong (the first bad entry); an empty list is wrong.
std::string parse_id_text(const std::string & text, std::vector<int32_t> & out);

struct ids_run_options {
    std::vector<int32_t> ids;            // the prompt: at least one id, each in [0, n_vocab)
    int64_t              n_predict = 16;  // tokens to write (0: only read the prompt)
    std::vector<int32_t> end_ids;        // the answer ends at the first of these (it is written)
    int64_t              chunk     = 512;  // prompt inputs per step
    // --temperature and the other sampler flags: sampled = false keeps the greedy pick (the default of a run
    // without them, and of the protocol); with sampled = true sp's temperature must be above 0 and the seed is
    // o.seed (q4_sampler.h has the chain, the same one --serve's GEN runs).
    bool                 sampled = false;
    sampling_params      sp;
    uint64_t             seed    = 0;
    // --dump-logits: every row a token is picked from (with n_predict 0: the prompt's last row) goes to this file:
    // int32 n_vocab, int32 0, then the rows as float32, all little-endian. "": none.
    std::string dump_logits;
    bool                 cvec   = false;  // the run is steered with the backend's control vector (--control-vector*)
    bool                 ablate = false;  // ... and/or with its refusal direction projected out (--ablate)
    drafter *            trained = nullptr;  // optional greedy verifier, owned by the caller
    int                  window = 8;
    draft_params         draft;              // optional MTP / lookup speculative drafting
};

enum class oneshot_draft_source : uint8_t {
    none = 0,
    lookup,
    mtp,
    mtp_lookup,
    dflash2,
    dflash2_lookup,
    dspark,
};

struct ids_run_result {
    std::vector<int32_t> out;               // the tokens written
    std::vector<float>   logprob;           // sampled: the chosen token's log-probability at its row (unused: empty)
    bool                 ended     = false;  // the last one is an end id
    int64_t              rows      = 0;      // rows written to the dump file
    double               prompt_ms = 0.0;
    double               decode_ms = 0.0;
    uint64_t             seed      = 0;      // the seed the sampler ran with (sampled: what a repeated run needs)
    std::string          draft_stats;
    oneshot_draft_source draft_source = oneshot_draft_source::none;  // R7-P1-02: actual drafting source used by run_ids
};

// Greedy: the largest logit, the lowest id of equal ones; -inf and NaN never win (-1 when none is finite or +inf).
int32_t greedy_pick(const float * logits, uint32_t n_vocab);

// Reads the prompt into a new sequence, writes the tokens (greedy, or sampled with --temperature and the other
// sampler flags), frees the sequence. Throws q4::error on a bad option (an id outside the vocabulary, a prompt plus
// n_predict past the context, a sampler setting q4_sampler.h refuses), a non-finite row, or a dump file that cannot be
// written.
ids_run_result run_ids(backend & be, const ids_run_options & o);

// --- --parts-check: the prompt read in one step and in parts -----------------------------------------------------
//
// The check-modes row's CPU part (docs/maya-core/PARITY.md 3, the other engines' --parts-check): the --ids / --tokens
// prompt read as one step of the backend, then again in parts of --parts tokens, must give the last row's logits bit
// for bit and the same greedy tokens after it. Bit for bit is what the CPU lane promises (the same arithmetic
// whatever the number of rows a step holds: tests/maya-core/test_cpu_lane.cpp); a lane that breaks it shows here
// before a real prompt does. The two reads are separate sequences, one after the other.

struct parts_check_options {
    std::vector<int32_t> ids;            // the prompt (two ids at least)
    int64_t              n_predict = 8;  // greedy tokens compared after the prompt (0: the row alone)
    int64_t              parts     = 0;  // tokens a part; 0: 8 parts, each the prompt's length / 8
};

struct parts_check_result {
    int64_t              steps_whole = 0;  // steps the one-step read took (1)
    int64_t              steps_parts = 0;
    int64_t              part        = 0;  // tokens a part
    bool                 same_row    = false;
    bool                 same_tokens = false;
    double               max_diff    = 0.0;  // the largest |whole - parts| of the last row
    std::vector<int32_t> tokens;             // the greedy tokens after the prompt (the whole read's)
};

// Throws q4::error: an empty or one-id prompt, a part size outside 1..(the prompt's length - 1), a non-finite row.
parts_check_result run_parts_check(backend & be, const parts_check_options & o);

// --- the logits' log-softmax (--ppl and --kld) -------------------------------------------------------------------
//
// Both measurements score a row the same way, in double, as the other engines do: mx = the largest logit, z = the sum
// of exp(x - mx) over the vocabulary, l = mx + log z, and the row's log-probabilities are x - l. A row's perplexity
// contribution is l - x[the id that follows it]. The tests recompute these numbers from the rows' logits.

// --- --ppl: perplexity over sequences of token ids, one a line ---------------------------------------------------

struct ppl_sequence {
    std::vector<int32_t> ids;
    double               nll    = 0.0;  // the sum of -log p(next id): natural log, over the sequence's ids 0..n-2
    int64_t              scored = 0;    // ids.size() - 1
    double               ppl    = 0.0;  // exp(nll / scored)
};

struct ppl_options {
    std::string path;           // the file: one sequence a line, ids separated by commas and / or white space
    int64_t     chunk = 512;    // prompt inputs per step
};

struct ppl_result {
    std::vector<ppl_sequence> seq;      // the sequences scored (two ids or more)
    int64_t                   skipped = 0;  // lines that held a single id (there is no next token to score)
    double                    nll     = 0.0;  // every sequence's nll
    int64_t                   scored  = 0;
    double                    ppl     = 0.0;  // exp(nll / scored); 0 when nothing was scored
    double                    ms      = 0.0;
};

// Each line of the file is one sequence (a blank line is none); every token from the second on is scored against the
// row before it. The sequence is read in steps of o.chunk, a row per input, so a prompt of any length up to the
// context is scored from one position 0 and no window holds more than o.chunk rows. Throws q4::error: the file cannot
// be read, an id is outside the vocabulary, a sequence is longer than the context, or a row is not finite.
ppl_result run_ppl(backend & be, const ppl_options & o);

// --- --kld: this engine against a reference's logits -------------------------------------------------------------
//
// The reference file is a perplexity tool's --kl-divergence-base file (AngelSlim's llama.cpp fork; maya-hy4 reads and
// writes the same layout), every integer and every float little endian:
//   char[8] "_logits_"; int32 n_ctx, n_vocab, n_chunk;
//   int32 tokens[n_chunk][n_ctx];
//   per chunk: n_ctx - 1 - n_ctx / 2 rows of 2 * ((n_vocab + 1) / 2) + 4 uint16: a float32 scale, a float32 min,
//   then one uint16 per vocabulary entry (log p = min + scale * q; the last values pad the row).
// Row r of a chunk is the row of position n_ctx / 2 + r, and it is scored against the token after that position
// (tokens[n_ctx / 2 + r + 1]); the first half of the chunk is the prompt that fills the context, as the tool that
// wrote the file read it.

struct kld_options {
    std::string path;             // the reference file
    std::string save;             // --kld-save: this run's own log-probabilities in the same layout ("" none)
    int64_t     chunks = 0;       // --chunks: chunks to score; 0: every chunk of the file
    int64_t     chunk  = 512;     // prompt inputs per step
    bool        tokens_only = false; // --kld-tokens: create a reference without comparing to one
};

struct kld_result {
    int64_t n_ctx   = 0;   // the reference file's geometry
    int64_t n_vocab = 0;
    int64_t n_chunk = 0;
    int64_t chunks  = 0;   // chunks scored
    int64_t scored  = 0;   // rows scored
    int64_t same    = 0;   // rows whose largest logit is the reference's most likely token
    double  kl      = 0.0; // mean of KL(reference || this), the reference's probabilities weighted
    double  median  = 0.0;
    double  p99     = 0.0;
    double  max     = 0.0;
    double  ppl     = 0.0; // exp(mean of -log p_this(the next token))
    double  ppl_ref = 0.0; // the same from the reference's (quantised) log-probabilities
    double  ms      = 0.0;
};

// Throws q4::error: the file is not a reference logits file, its vocabulary is not the backend's, its n_ctx is past
// the backend's context, a token is outside the vocabulary, a chunk is cut short, a row is not finite, or --kld-save
// cannot be written.
kld_result run_kld(backend & be, const kld_options & o);

// --- --bench-lane: the CPU lane's own speed on this model's weights ------------------------------------------------

struct bench_lane_measure {
    int    threads    = 1;
    double decode_us  = 0.0;  // one token through the layer's routed experts (and its shared expert)
    double prefill_ms = 0.0;  // a step of n_tokens tokens through the same
    double tokens_s   = 0.0;
};

struct bench_lane_options {
    int     layer    = -1;   // the trunk layer to time; -1: the first one with routed experts
    int     threads  = 0;    // the engine's threads (0: std::thread::hardware_concurrency())
    int64_t n_tokens = 128;  // tokens of a prefill step
    int     n_calls  = 8;    // timed calls per measure, after one warm-up
};

struct bench_lane_result {
    std::string  lane;        // cpu::describe(): the lane the reference runs
    int          layer    = -1;
    uint32_t     n_expert = 0;
    uint32_t     n_used   = 0;
    int64_t      n_embd   = 0;
    int64_t      n_ff     = 0;
    int64_t      n_tokens = 0;  // the tokens of one prefill step
    uint64_t     bytes    = 0;  // the expert weights one token reads
    std::vector<bench_lane_measure> at;  // one thread, then the engine's threads (once when they are 1)
};

// Times the CPU lane's matmuls and its routed-expert FFN on the model's own weights (the same views and the same
// arithmetic the reference's forward pass runs). Not a correctness check: the numbers depend on the host. Throws
// q4::error: the layer has no routed experts, the lane is off (MAYA_Q4_CPU_LANE=off), or the threads are refused.
bench_lane_result run_bench_lane(const model & m, const bench_lane_options & o);

// --- --encode-image: one picture through the vision tower alone ----------------------------------------------------

struct encode_image_options {
    std::string mmproj;           // the vision projector file (--mmproj)
    std::string image;            // an MMI1 file (its first picture; the server sends it already resized) or raw RGB
    int32_t     width  = 0;       // the raw file's size (--size WxH); 0: an MMI1 file
    int32_t     height = 0;
    std::string dump_image;       // the rows: nx * ny rows of n_embd float32, little endian ("" none)
    int         n_threads = 0;    // 0: std::thread::hardware_concurrency()
};

struct encode_image_result {
    image_size source;             // the picture as it came (an MMI1 picture: its own size)
    image_size prepared;           // the size the tower encoded (bicubic resize to the pixel budget)
    int32_t    nx     = 0;         // rows across and down: (width / patch) / 2
    int32_t    ny     = 0;
    int32_t    n_embd = 0;
    int32_t    p0     = 0;         // the text position the picture was placed at (an MMI1 file's `start`)
    int32_t    n_pos  = 0;         // the text after the picture continues at p0 + n_pos
    int64_t    n_rows = 0;
    // The rows' M-RoPE positions, four per row (t, y, x, z): the multi-section position type the Qwen4 text model
    // reads a picture at, whatever else is loaded - this mode runs the tower alone, with no text model and so no
    // vocabulary to ask for it.  Row i is at (p0, p0 + i / nx, p0 + i % nx, 0).
    std::vector<int32_t> pos;
    double     ms     = 0.0;       // the first encode (cold)
    double     ms_warm = 0.0;      // the second (its weights in the caches)
};

// Encodes the picture twice, writes the second pass's rows. Throws q4::error: the mmproj cannot be read, the picture
// is not MMI1 and no --size was given, the file is not the size it was said to be, or the dump cannot be written.
encode_image_result run_encode_image(const encode_image_options & o);

}  // namespace q4
