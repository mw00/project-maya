// Project Maya - qwen4moe
//
// The engine's side of Maya's stdio protocol, as docs/qwen4moe/PROTOCOL.md describes it (written from that document;
// section numbers below are its sections). One conversation at a time unless `parallel` is above 1: then READY carries
// `multi=<n>`, a GEN carries `rid=<id>`, its lines are tagged with it (T / LP / PP / DP / DONE / ERR), STOP <rid> and
// PAUSE <rid> concern it alone, and n conversations take turns a step each (3.4).
//
// THREADS. run() starts a reader thread on `in` and answers on the calling thread (the worker):
//   - the reader takes the input line by line (no length limit, a trailing '\r' dropped) and applies the control
//     lines at once: STOP, PAUSE [keep], WRAP and QUIT concern the request whose GEN was read last and whose DONE is
//     not written yet, so a STOP in the same write as its GEN is that request's; one that comes while every GEN read
//     has its DONE is a stray and is ignored without a reply (5.2). Every other line goes to the worker's queue, in
//     order; an empty line is ignored.
//   - the worker answers the queued lines in order and is the only writer of `out`; it looks at the control flags
//     between two prompt steps and between two decode steps ("at the next step", 5.3).
//   QUIT and the end of input end the request in flight as a STOP does (DONE ... cancel), then run() returns 0.
//
// A REQUEST (3, 4): `GEN <max_new>[ key=value]... <ids>` -> PP lines (one per prompt step, the last at read == total),
// then per token `T <id>` (and `LP <id> <logprob>[ <id>:<logprob>]...` with logprobs=, six decimals, -9999 for no
// chance), `STAT tok_s=.. ms_tok=..` after every 8th T, a `nemochonk serve: prompt ...` log line, and `DONE <generated>
// <prompt> <prompt_ms> <decode_ms> <finish> <kept> <offered> <reused> <hits> <lookups>`. finish: `stop` at an end id,
// `length` at max_new, `cancel` after STOP / PAUSE / QUIT / the end of input or an error. A refused or failed request
// writes `ERR <message>` and its DONE in one flush.
//   Keys: temperature top_p top_k min_p seed penalty_repeat penalty_freq penalty_present penalty_last_n logit_bias
//   (sampling: nc_sampler.h), think_budget think_end think_end_also (6.2), think_soft think_stop think_weak think_dig
//   (6.4), logprobs (LP lines, 4.5), cvec=0|1 (the control vector for this request; absent = on, and ignored without
//   INFO cvec), ablate=0|1 (the refusal direction; absent = INFO ablate_default, and ignored without INFO ablate),
//   and stop_ids=<id,...>, an
//   engine extension that adds end ids for one request (the server sends none), cold=0|1 (reuse off for this
//   request: every prompt read from 0; MAYA_NC_NO_REUSE does it for every request), slot=<n> (with --parallel: only
//   conversation n, 0-based, may take this request; busy: ERR; absent: the one its prompt goes on from furthest) and
//   marks=<p>,... tail=<p> shared=<p> (restore positions, 7.4). Any other key is ignored. A key above
//   whose value does not parse refuses the request (4.9), as do a real number that is not finite once it is a float
//   (nan, inf, 1e39), penalty_repeat <= 0, a seed that is not all digits, an id outside the vocabulary, no ids,
//   len(ids) + max_new + 8 > context, and GENI on a start without --mmproj (3.3, pictures are off). Ranges follow
//   llama.cpp: top_k <= 0
//   or past the vocabulary is off, top_p <= 0 keeps the most likely token, min_p <= 0 is off, a penalty_last_n past
//   int32 counts the whole history (as -1 does), a seed of any length is taken modulo 2^64.
//   The thinking budget: with think_end=E (the prompt ends inside the reasoning), think_budget=N writes E as token
//   N + 1 when the first N did not hold it, and WRAP writes E as the next token; E is then fed like any token and the
//   answer goes on. Forced tokens skip the sampler (no bias, no penalty, no draw) but count as tokens.
//   The soft close (6.4): think_soft=N with the tables closes the reasoning with E as the token after the first
//   boundary it writes from token N on - one in think_stop, or one in think_weak when the token before it is not in
//   think_dig; think_budget stays the hard limit. INFO think_soft=1 says so.
//
// THE CONVERSATION CACHE (7), in nc_convo.h. One backend sequence holds the last request's prompt and what it wrote
// (the last written token not read). Restore points (each the uncuttable part, fixed in size) are planned before a
// prompt is read: len(prompt) - 1, the root (`shared=`, else the prompt's second turn token), its last turn token,
// `marks=` and `tail=`, every snapshot_every inputs; then one every snapshot_written written tokens. At most
// snapshots_max are kept, holding at most snapshot_bytes together, room made before a point is taken (the least
// recently used given up first, a root one last). A new prompt goes on from the longest of: the live sequence, when
// it is a prefix of the prompt and shorter than it; the restore points whose inputs are a prefix of it, shorter than
// it; a conversation set aside (keep_max) that goes further, taken back. Anything else reads from 0. `reused` (DONE
// field 8, PP's last value) says how many prompt tokens were not read. A failure (an error, non-finite logits) drops
// the live state. PAUSE keep pins the conversation until its next turn; keep_file holds the kept ones across starts.
//
// SEVERAL CONVERSATIONS (3.4). With parallel N above 1, READY carries `multi=N`: N conversations take turns, a step
// each (a prompt chunk, a plain token or a verified window). Each conversation has its own sequence, sampler,
// restore points and kept states (its own convo, 7). Plain tokens share backend::step_batch. Each drafting request
// has its own spec_decoder and completes verification and rollback before the next takes its turn. Its DP line
// gives the split by source immediately before DONE. A conversation's logits are independent of its peers. The
// keep file belongs to the first conversation (the others keep theirs in RAM only). Lines of a request carry its rid
// after the keyword (T <rid> <id>, PP <rid> ..., DONE <rid> ...); STAT and NOTE stay untagged; STOP <rid> / PAUSE
// <rid> concern that request, a bare STOP / WRAP every one. A GEN with no rid, or one for a rid already running, is
// refused; a GEN when every conversation is busy gets `ERR <rid> all <n> conversation states are busy`.

//
// The start lines (1.3-1.5): run() writes `maya-nemochonk: session is up (serve, context N)` to the log, then the INFO
// lines and READY to `out` (nc_main writes the lines before those).

#pragma once

#include "nc_backend.h"
#include "nc_draft.h"

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nc {

// The engine's version: NC_VERSION, which cmake/qwen4moe.cmake sets from the tree's git description (INFO 2, and the
// calibration store's key: a rebuild is another build); a build outside that CMake falls back to a development tag
// (never all digits, 2).
const char * engine_version();

class mmproj;  // nc_mmproj.h: the vision projector (serve_options::vision_proj)

struct serve_options {
    // what INFO says (2)
    std::string arch  = "qwen4exp";  // INFO arch: the GGUF's general.architecture
    std::string kv    = "f16";       // INFO kv: the --kv choice (f16 | q8)
    std::string spec  = "off";       // INFO spec: the drafting this start chose
    // INFO path: where the weights are read from, as on the engines that have expert tiers - the CPU path reads
    // every expert from the model file, mapped and read as it is used ("map")
    std::string path  = "map";
    bool        mtp   = false;       // INFO mtp
    std::vector<std::string> info_extra;  // more key=value tokens for INFO

    int64_t              n_ctx          = 0;     // READY's context; 0: the backend's n_ctx
    int                  parallel       = 1;     // conversations at once: READY's multi=<n>; 1: one, no multi=
    int64_t              prefill_chunk  = 4096;   // prompt inputs per step: one PP line each, STOP looked at between
    // Budgeted mixed scheduling (multi_round, --parallel > 1 only; opt-in, default off = legacy round).
    // MAYA_NC_DECODE_FIRST=1: run the batched decode step before prompt chunks each round.
    // MAYA_NC_PREFILL_BUDGET=<tokens>: per-round cap on total prompt tokens across all prompting slots
    //   (0: unlimited/legacy); a persistent round-robin cursor keeps long prompts fair.
    // MAYA_NC_MIXED_CHUNK=<tokens>: per-chunk cap while any slot is decoding (0: prefill_chunk).
    // MAYA_NC_PAR_SHARE=<x>: after a round's prompt chunks the decoding slots keep going for x times as long as those
    //   chunks took (0: one step a round; 1: equal time). Without decode_first only.
    // The env values are read once at serve start (serve_session ctor) and override these fields when set.
    bool                 decode_first    = false;
    int64_t              prefill_budget  = 0;
    int64_t              mixed_chunk     = 0;
    double               par_share       = 0.0;
    // --parallel: a new prompt is read while other conversations decode (MAYA_NC_PREFILL_INTERLEAVE). < 0: off (keeps
    // the default / budgeted scheduling above); 0: chunks of prefill_chunk; n: at most n tokens a chunk while another
    // conversation decodes. One reading conversation a turn (in turn), then interleave_rounds decode rounds at least,
    // and more while their time is under interleave_pct % of the turn.
    int64_t              interleave_tokens = -1;
    int                  interleave_rounds = 1;
    int                  interleave_pct    = 0;
    // --parallel above 1 drafts (each conversation its own decode loop and draft policy); par_draft_max > 0
    // (MAYA_NC_PAR_DRAFT_MAX): only while at most that many conversations decode, else plain batched steps for every one.
    int                  par_draft_max     = 0;
    // batched drafting (MAYA_NC_BATCH_DRAFT=mtp): while more than max(1, par_draft_max) conversations decode, every
    // one drafts, the MTP head drafts for all of them in one backend::draft_batch(), and a round's verify windows
    // (each conversation's pending token and its drafts) go through ONE batched step, the drafts fitted to its rows
    // by expected value (nc_draft.h, bd_fit). Otherwise, and when unset, a round is the one above.
    bool                 batch_draft       = false;
    // MAYA_NC_LOOKUP_JSON=1: the vocabulary as bytes (it outlives the session), with which a request's prompt
    // lookup follows text it copies into a JSON string of a tool call's arguments (nc_draft.h, json_lookup)
    const draft_vocab *  lookup_vocab      = nullptr;
    std::vector<int32_t> end_ids;                // the end set (4.4): INFO eos=
    int                  stat_every     = 8;     // a STAT line after every n-th T (0: none)
    int                  snapshots_max  = 8;     // restore points kept (0: none, a prompt is reused only from the
                                                 // live sequence)
    uint64_t             snapshot_bytes = UINT64_MAX;  // the most bytes they hold together (restore_point::bytes;
                                                 // UINT64_MAX: no limit, 0: none kept)
    int64_t              snapshot_every = 4096;  // a restore point every n inputs of a long prompt too (0: only at
                                                 // len(prompt) - 1)
    int64_t              snapshot_written = 0;   // a restore point every n written tokens too (0: none)
    int32_t              turn_id        = -1;    // the turn token (<|im_start|>): points at the prompt's root and
                                                 // last turn (-1: none)
    int                  keep_max       = 0;     // conversations set aside besides the live one (0: none; PAUSE
                                                 // keep's still is, with backend::state_io)
    int                  keep_points    = 0;     // restore points one of them takes along (0: all)
    bool                 keep_shared    = false; // --parallel: one list for every conversation, prefixes copied between them
    uint64_t             keep_bytes     = UINT64_MAX;  // the RAM they may hold together
    int64_t              keep_min       = 1024;  // the shortest conversation set aside (tokens)
    std::string          keep_file;              // where they are written at the end and read at the start ("": none)
    std::string          keep_key;               // the identity that file must carry (engine, model, settings)
    uint64_t             keep_file_bytes = UINT64_MAX;  // the most that file may hold
    // MAYA_NC_PREFIX_SHARE, --parallel above 1: a prompt starts from another conversation's root
    // point at the end of its system prompt (live or kept, busy or not) when its own state reaches less; prompt steps
    // end at that point (so a read from 0 and a read from the point take the same steps after it), and only points
    // read in those steps are shared (the state a read from 0 gives, bit for bit).
    bool                 prefix_share   = false;
    // MAYA_NC_PREFIX_WAIT, with prefix_share: a new prompt whose system prompt another conversation
    // is reading right now waits for that read to reach the shared point, then starts from it
    bool                 prefix_wait    = true;
    // MAYA_NC_FOLLOWUP_BATCH=N (--parallel above 1, default 0 = off): a prompt that goes on from its conversation's
    // state with at most N new tokens is appended as plain rows of the batched decode steps, one a step, while
    // another conversation decodes, instead of by a prompt pass of its own that the others wait for
    int                  followup_batch = 0;
    bool                 no_reuse       = false;  // every prompt is read from 0 (MAYA_NC_NO_REUSE: cold measurements;
                                                 // state, restore points and kept conversations are still kept)
    int                  logprobs_max   = 20;    // INFO logprobs: the most LP alternatives (0: no LP lines, a
                                                 // logprobs= key is refused)
    bool                 cvec_loaded    = false;  // INFO cvec: a control vector is loaded (--control-vector*), so a
                                                 // request's `cvec=0|1` switches it
    bool                 ablate_loaded  = false;  // INFO ablate: a refusal direction is loaded (--ablate)
    bool                 ablate_default = true;   // INFO ablate_default: requests without `ablate` project it out
    // The watchdog (PROTOCOL.md 1.6, INFO watchdog_s): a request that writes no line for this long (a PP or a T; the
    // time a write to stdout blocks does not count) is a hang; the engine says so on stderr naming "issue #29" and
    // ends with exit code 4. 0: off. on_hang (tests): called with that line instead, and the session goes on.
    double                                   watchdog_s = 0.0;
    std::function<void(const std::string &)> on_hang;
    // Drafting (8; nc_draft.h): the sources this start chose (INFO mtp=, lookup=; `spec` above names them) and the
    // settings a request starts from. A request's keys change the settings and can turn a source off, never on.
    draft_params         draft;
    bool                 repeatable     = false;  // --repeatable / MAYA_NC_REPEATABLE=1: freeze draft_policy cost curve

    // --- pictures (3.3, GENI) -------------------------------------------------------------------------------------
    // The vision projector this start loaded (nullptr: text only, INFO vision=none). The tower runs in this process,
    // on the CPU, when a picture arrives - never at the start and never on the GPU. The picture is read from the
    // request's MMI1 file, its rows are placed at the image tokens' positions, and the text after it goes on at the
    // position the picture moved to (mtmd's M-RoPE rule, nc_vision.h).
    std::shared_ptr<const mmproj> vision_proj;
    int32_t vision_patch      = 14;   // INFO vision_patch
    int32_t vision_merge      = 2;    // INFO vision_merge
    int32_t vision_max_size   = 1540; // INFO vision_max_size
    int32_t vision_min_pixels = 0;
    int32_t vision_max_pixels = 0;
    int32_t image_token       = 10;   // INFO image_token ([IMG])
    int32_t image_break       = 12;   // INFO image_break ([IMG_BREAK])
    int32_t image_start       = -1;
    int32_t image_end         = 13;   // INFO image_end ([IMG_END])
    std::string vision_off;           // why a --mmproj this start was given leaves pictures off
    int         vision_threads = 0;   // CPU threads for vision tower (0: backend's)
    int         vision_gpu     = -1;  // >= 0: run vision tower on demand on this GPU
    uint64_t    vision_cache_bytes = UINT64_MAX;  // UINT64_MAX: auto from host RAM / MAYA_NC_VISION_CACHE_MIB; 0: off
    std::vector<float> image_break_embd;  // token_embd row for image_break (spliced at row ends)
    std::vector<float> image_end_embd;    // token_embd row for image_end (spliced at last row end)
};

// Returns true when a picture covering prompt inputs [start, start + span_len) extends past the reused KV prefix
// and therefore still needs vision-tower embeddings; pictures with start + span_len <= reused are already in KV.
inline bool picture_needs_encode(int64_t start, int64_t span_len, int64_t reused) {
    return start + span_len > reused;
}

// Adaptive host RAM budget for the vision picture embedding cache when MAYA_NC_VISION_CACHE_MIB is unset:
// 1/32 of host RAM clamped to [512 MiB, 4096 MiB] (2048 MiB fallback when host RAM is unknown).
inline uint64_t default_vision_cache_bytes(uint64_t host_ram_bytes) {
    constexpr uint64_t kMin      = UINT64_C(512) << 20;
    constexpr uint64_t kMax      = UINT64_C(4096) << 20;
    constexpr uint64_t kFallback = UINT64_C(2048) << 20;
    if (host_ram_bytes == 0) {
        return kFallback;
    }
    const uint64_t share = host_ram_bytes / 32u;
    if (share < kMin) {
        return kMin;
    }
    if (share > kMax) {
        return kMax;
    }
    return share;
}

// Bounded LRU cache for encoded vision picture outputs (keyed by pixel digest).
// Entries larger than cap_bytes (or when cap_bytes == 0) are not stored, avoiding full-cache wipes.
template <typename T>
class picture_lru_cache {
  public:
    struct entry {
        T        value;
        uint64_t bytes = 0;
        uint64_t used  = 0;
    };

    explicit picture_lru_cache(uint64_t cap_bytes = UINT64_C(2048) << 20, size_t max_entries = 512)
        : cap_bytes_(cap_bytes), max_entries_(max_entries) {}

    void set_limits(uint64_t cap_bytes, size_t max_entries = 512) {
        cap_bytes_   = cap_bytes;
        max_entries_ = max_entries;
        evict_to_fit(max_entries_, cap_bytes_);
    }

    uint64_t cap_bytes() const { return cap_bytes_; }
    size_t   max_entries() const { return max_entries_; }
    uint64_t bytes() const { return bytes_; }
    size_t   size() const { return map_.size(); }

    const T * find(const std::string & key) {
        auto it = map_.find(key);
        if (it == map_.end()) {
            return nullptr;
        }
        it->second.used = ++clock_;
        return &it->second.value;
    }

    bool put(const std::string & key, T value, uint64_t entry_bytes) {
        if (cap_bytes_ == 0 || max_entries_ == 0 || entry_bytes > cap_bytes_) {
            return false;
        }
        auto existing = map_.find(key);
        if (existing != map_.end()) {
            bytes_ -= existing->second.bytes;
            map_.erase(existing);
        }
        evict_to_fit(max_entries_ - 1, cap_bytes_ - entry_bytes);
        entry e;
        e.value   = std::move(value);
        e.bytes   = entry_bytes;
        e.used    = ++clock_;
        bytes_   += entry_bytes;
        map_[key] = std::move(e);
        return true;
    }

    void clear() {
        map_.clear();
        bytes_ = 0;
    }

  private:
    void evict_to_fit(size_t target_entries, uint64_t target_bytes) {
        while (!map_.empty() && (map_.size() > target_entries || bytes_ > target_bytes)) {
            auto lru = map_.begin();
            for (auto q = map_.begin(); q != map_.end(); ++q) {
                if (q->second.used < lru->second.used) {
                    lru = q;
                }
            }
            bytes_ -= lru->second.bytes;
            map_.erase(lru);
        }
    }

    std::map<std::string, entry> map_;
    uint64_t                     cap_bytes_   = 0;
    size_t                       max_entries_ = 0;
    uint64_t                     bytes_       = 0;
    uint64_t                     clock_       = 0;
};

// --- what nc_main decides at the start (here, where test_serve reaches it) -----------------------------------------

// THE END SET (4.4): llama.cpp's end-of-generation set at c1ba741d (llama_vocab_is_eog), from what its vocabulary
// loader reads (src/llama-vocab.cpp, llama_vocab::impl::load):
//   1. the default eos of the tokenizer model (gpt2, hybriddna, whitespace: 11; llama, plamo2, plamo3: 2; t5: 1; the
//      others none; no_vocab / none: no end id at all), disabled when it is outside the vocabulary;
//   2. the keys tokenizer.ggml.{eos,eot,eom,fim_pad,fim_rep,fim_sep}_token_id; a key outside the vocabulary keeps the
//      default ("bad special token");
//   3. eot, eom, fim_pad, fim_rep and fim_sep still without an id are found by their text (eot: <|eot_id|>
//      <|im_end|> <|end|> ...; fim_pad: <|fim_pad|> <fim-pad> <fim_pad> <PAD> [PAD]; fim_rep: <|fim_repo|>
//      <|repo_name|> <fim-repo> <REPO> <reponame>; fim_sep: <|file_sep|> <|plamo:file_separator|>). With two
//      candidates for one FIM role llama.cpp takes the first in its hash map's order; here the lowest id, noted;
//   4. the set: fim_pad, fim_rep, fim_sep, every id whose text is on llama.cpp's end list (<|im_end|>,
//      <|endoftext|>, </s>, <|end|>, <|return|>, <|call|> ...; <|user|> and <|observation|> with the flint
//      pre-tokenizer), eos (also by the soprano pre-tokenizer's rule), eot and eom; then <|end|> is dropped when
//      <|return|> and <|call|> (or <|calls|> and <|flush|>) are in it, and </s> when the vocabulary has
//      `<rfl:parameter name="` or the set holds <|tool_response> or <|plamo:eos|>.
// For Qwen4's vocabulary that is <|endoftext|>, <|im_end|>, <|fim_pad|>, <|repo_name|> and <|file_sep|>.
// tests/qwen4moe/eog_goldens.json holds llama.cpp's own answers for the tiny GGUFs and variants of them.
struct vocab_facts {
    struct id_key {
        bool     present = false;  // the key is there with an unsigned integer value
        uint64_t value   = 0;
    };
    std::string              model;   // tokenizer.ggml.model
    std::string              pre;     // tokenizer.ggml.pre
    std::vector<std::string> tokens;  // tokenizer.ggml.tokens
    id_key eos, eot, eom, fim_pad, fim_rep, fim_sep;  // tokenizer.ggml.<name>_token_id
};

// What a GGUF says of them. Never throws: a key of another type counts as absent (a line in `notes`).
vocab_facts          vocab_facts_of(const gguf_model_file & f, std::vector<std::string> * notes = nullptr);
// The end set of 1-4, ascending; `notes` gets a line for what is odd (a key outside the vocabulary, an unknown
// tokenizer model, two texts for one FIM role).
std::vector<int32_t> default_end_ids(const vocab_facts & v, std::vector<std::string> * notes = nullptr);

// QWEN4 OR QWEN3.8 (docs/QWEN4MOE_PLAN.md 2.3): a qwen4exp MoE file is Qwen4 when one of these holds, tried in this
// order; with none it is Qwen3.8-Flash-Next, which Maya runs on its own engine.
enum class qwen4_signal : uint8_t {
    none,
    pre,             // tokenizer.ggml.pre is "qwen4" (a hint: the converter writes it only with ignore_merges)
    template_think,  // the chat template's thinking-off generation prompt ends in <think></think>, read from its text
    template_tool,   // the chat template has Qwen4's <|im_start|>tool turn
    trunk,           // block_count - nextn_predict_layers is not Qwen3.8's 48
};
// The PR's probe (common/parsers/qwen3-coder.cpp: a user turn "x" rendered with add_generation_prompt and
// enable_thinking false ends in "<think></think>") read from the template's text, without rendering it: the template
// has "<think>", and after its last `add_generation_prompt` it writes "<think></think>" or both '<think>' and
// '</think>' as whole string literals. (Qwen4's writes `{{- '<think>' -}}{%- if effort == 'off' -%}{{- '</think>'
// -}}`, and thinking off is effort 'off'; Qwen3.x writes '<think>\n\n</think>\n\n' as one literal.)
bool         template_compact_think(const std::string & tmpl);
// "<|im_start|>tool" not followed by a letter, a digit or '_' (not StepFun's <|im_start|>tool_response)
bool         template_tool_turn(const std::string & tmpl);
qwen4_signal qwen4_decide(const std::string & pre, const std::string & tmpl, uint32_t trunk_layers);
// "decided by ..." for the log
std::string  qwen4_signal_text(qwen4_signal s, uint32_t trunk_layers);

// The stdout lines before READY: INFO key=value lines only (1.3, 2).
std::vector<std::string> serve_info_lines(const backend & be, const serve_options & opt);
// `READY <context> stop pause`
std::string              serve_ready_line(const backend & be, const serve_options & opt);

class serve_session {
  public:
    // Throws nc::error for options the backend cannot serve (a context above the backend's, an end id outside the
    // vocabulary). The backend and the streams must outlive the session.
    serve_session(backend & be, const serve_options & opt, std::istream & in, std::ostream & out,
                  std::ostream & log);
    ~serve_session();

    serve_session(const serve_session &)             = delete;
    serve_session & operator=(const serve_session &) = delete;

    // Writes the start lines, answers until QUIT or the end of input, and returns the exit code: 0, or 1 when `out`
    // failed (the server is gone). The reader thread has ended by then, except after a failed `out`: it is detached,
    // blocked on `in`, and the caller should end the process.
    int run();

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace nc
