// Project Maya - qwen4moe
//
// The engine's side of Maya's stdio protocol, as docs/qwen4moe/PROTOCOL.md describes it (written from that document;
// section numbers below are its sections). One conversation at a time: READY carries `stop pause`, not `multi=`.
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
// then per token `T <id>` (and `LP ...` with logprobs=), `STAT tok_s=.. ms_tok=..` after every 8th T, a
// `qwen4moe serve: prompt ...` log line, and `DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> 0 0 <reused>
// <hits> <lookups>`. finish: `stop` at an end id (its T last), `length` at max_new, `cancel` after STOP / PAUSE /
// QUIT / the end of input or an error. A refused or failed request writes `ERR <message>` and its DONE in one flush.
//   Keys: temperature top_p top_k min_p seed penalty_repeat penalty_freq penalty_present penalty_last_n logit_bias
//   (sampling: q4_sampler.h), think_budget think_end (6.2), logprobs (LP lines, 4.5), and stop_ids=<id,...>, an
//   engine extension that adds end ids for one request (the server sends none today). Any other key is ignored. A key
//   above whose value does not parse refuses the request (4.9), as do an id outside the vocabulary, no ids,
//   len(ids) + max_new + 8 > context, and GENI (this engine reads no pictures).
//   The thinking budget: with think_end=E (the prompt ends inside the reasoning), think_budget=N writes E as token
//   N + 1 when the first N did not hold it, and WRAP writes E as the next token; E is then fed like any token and the
//   answer goes on. Forced tokens skip the sampler (no bias, no penalty, no draw) but count as tokens.
//
// THE CONVERSATION CACHE (7). One backend sequence holds the last request's prompt and what it wrote (the last
// written token not read). Restore points are taken at len(prompt) - 1 of every prompt and at every multiple of
// snapshot_every inside a long one (at most snapshots_max kept, the least recently used given up first). A new prompt
// goes on from the longest of: the live sequence, when it is a prefix of the prompt and shorter than it; the restore
// points whose inputs are a prefix of it, shorter than it. Anything else reads from 0. `reused` (DONE field 8, PP's
// last value) says how many prompt tokens were not read. A failure (an error, non-finite logits) drops the state.
//
// The start lines (1.3-1.5): run() writes `maya-qwen4moe: session is up (serve, context N)` to the log, then the INFO
// lines and READY to `out` (q4_main writes the lines before those).

#pragma once

#include "q4_backend.h"

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

// The engine's version: Q4_VERSION when the build defines it, else a development tag (never all digits, 2).
const char * engine_version();

struct serve_options {
    // what INFO says (2)
    std::string arch  = "qwen4exp";  // INFO arch: the GGUF's general.architecture
    std::string kv    = "f16";       // INFO kv: the --kv choice (f16 | q8)
    std::string spec  = "off";       // INFO spec: the drafting this start chose
    bool        mtp   = false;       // INFO mtp
    std::vector<std::string> info_extra;  // more key=value tokens for INFO

    int64_t              n_ctx          = 0;     // READY's context; 0: the backend's n_ctx
    int64_t              prefill_chunk  = 512;   // prompt inputs per step: one PP line each, STOP looked at between
    std::vector<int32_t> end_ids;                // the end set (4.4): INFO eos=
    int                  stat_every     = 8;     // a STAT line after every n-th T (0: none)
    int                  snapshots_max  = 8;     // restore points kept (0: none, a prompt is reused only from the
                                                 // live sequence)
    int64_t              snapshot_every = 4096;  // a restore point every n inputs of a long prompt too (0: only at
                                                 // len(prompt) - 1)
    int                  logprobs_max   = 20;    // INFO logprobs: the most LP alternatives (0: no LP lines, a
                                                 // logprobs= key is refused)
};

// The stdout lines before READY: INFO key=value lines only (1.3, 2).
std::vector<std::string> serve_info_lines(const backend & be, const serve_options & opt);
// `READY <context> stop pause`
std::string              serve_ready_line(const backend & be, const serve_options & opt);

class serve_session {
  public:
    // Throws q4::error for options the backend cannot serve (a context above the backend's, an end id outside the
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

}  // namespace q4
