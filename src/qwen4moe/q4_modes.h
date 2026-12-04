// Project Maya - qwen4moe
//
// The engine's small modes besides --serve (docs/qwen4moe/PROTOCOL.md 10.1): a one-shot greedy run over prompt ids
// given on the command line (--ids / --prompt-ids) or in a file (--tokens), its logit rows written to a file for
// comparing two builds bit for bit (--dump-logits). q4_main parses the flags and prints; this file does the work, on
// any backend, so the tests run it on the fake backend too.

#pragma once

#include "q4_backend.h"

#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

// Token ids in a text: whole numbers separated by commas and / or white space (a file of --tokens, the value of
// --ids). Returns "" or what is wrong (the first bad entry); an empty list is wrong.
std::string parse_id_text(const std::string & text, std::vector<int32_t> & out);

struct ids_run_options {
    std::vector<int32_t> ids;            // the prompt: at least one id, each in [0, n_vocab)
    int64_t              n_predict = 16;  // greedy tokens to write (0: only read the prompt)
    std::vector<int32_t> end_ids;        // the answer ends at the first of these (it is written)
    int64_t              chunk     = 512;  // prompt inputs per step
    // --dump-logits: every row a token is picked from (with n_predict 0: the prompt's last row) goes to this file:
    // int32 n_vocab, int32 0, then the rows as float32, all little-endian. "": none.
    std::string dump_logits;
};

struct ids_run_result {
    std::vector<int32_t> out;               // the tokens written
    bool                 ended     = false;  // the last one is an end id
    int64_t              rows      = 0;      // rows written to the dump file
    double               prompt_ms = 0.0;
    double               decode_ms = 0.0;
};

// Greedy: the largest logit, the lowest id of equal ones; -inf and NaN never win (-1 when none is finite or +inf).
int32_t greedy_pick(const float * logits, uint32_t n_vocab);

// Reads the prompt into a new sequence, writes greedy tokens, frees the sequence. Throws q4::error on a bad option
// (an id outside the vocabulary, a prompt plus n_predict past the context), a non-finite row, or a dump file that
// cannot be written.
ids_run_result run_ids(backend & be, const ids_run_options & o);

}  // namespace q4
