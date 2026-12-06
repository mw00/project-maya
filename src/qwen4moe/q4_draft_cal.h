// Project Maya - qwen4moe
//
// What a start decides about drafting, and its measurements (docs/qwen4moe/PROTOCOL.md section 8):
//   --drafting auto|on|off|mtp|lookup|mtp+lookup   the draft sources of this start (on: the MTP block where the
//            model has one, and the prompt lookup);
//   auto     the choice measured on this PC and kept in --cal-file; measured when the file has none for this model,
//            backend and engine version, on the requests of the draft-ids file (the server writes it in the model's
//            chat template and names it in MAYA_Q4_DRAFT_IDS); without such requests nothing is measured and the
//            choice is the backend's default (the CPU reference: off; a GPU backend: the MTP block).
// The log lines are the ones Maya's server and tools read: `measuring this PC once, before the first answer:
// drafting (...)`, `measuring this PC: <i> of <n> choices done in <s> s - about <r> s more`, `measured this PC once
// in <n> s: drafting - <choice> (...)`, and the caller's `drafting: <choice> - <why>`.
//
// THE CAL-FILE is the calibration store (q4_cal.h), one record a line, and a record is keyed by this PC (host=), the
// engine version, the model file and the backend:
// `drafting model=<file>:<bytes> backend=<b> engine=<v> host=<key> choice=<c> spec_min_p=<p> tok_s=<x> off_tok_s=<y>`.
// Lines of other kinds and comments are kept as they are; the file is written under a temporary name and renamed.
// A record measured on another PC or by another build is stale: it is read as absent. A file that cannot be read or
// holds no usable record is a warning, never a failure.

#pragma once

#include "q4_backend.h"
#include "q4_draft.h"

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

// A file of requests: a line of comma-separated token ids each; empty lines and lines that start with '#' are
// skipped, as is a line with anything but ids of the vocabulary (counted in `skipped`). Empty when the file cannot
// be read (`err` says why).
std::vector<std::vector<int32_t>> read_ids_file(const std::string & path, uint32_t n_vocab, size_t * skipped,
                                                std::string * err);

struct drafting_choice {
    bool        mtp    = false;
    bool        lookup = false;
    float       min_p  = 0.2f;
    std::string why;  // for the `drafting: <choice> - <why>` line
    const char * name() const { return draft_choice_name(mtp, lookup); }
};

struct drafting_request {
    std::string mode = "auto";   // auto | on | off | mtp | lookup | mtp+lookup
    bool        has_mtp = false; // the model has a usable MTP head
    float       min_p   = 0.2f;  // --spec-min-p
    bool        min_p_given = false;
    std::string cal_file;        // "" : nothing is kept
    std::string model_key;       // names the model in the cal-file (no spaces)
    std::string backend_name;    // "cpu", "cuda", ...
    std::string engine;          // the engine's version
    std::string host_gpu;        // the store's host key: this backend's devices and driver ("" on the CPU path; a GPU
    std::string host_driver;     // backend passes them, so a new GPU or driver invalidates the record)
    bool        remeasure = false;  // measure even when the cal-file has a record
    double      budget_s  = 60.0;   // plain decoding gets budget_s / choices; the requests it ran, every choice runs
    int64_t     max_new   = 48;     // tokens a measured request writes at most
    std::vector<std::vector<int32_t>> requests;  // the draft-ids file's
    int64_t     n_ctx = 0;       // requests that do not fit are left out
    bool        strict_match = true;  // abort drafting on any greedy mismatch (CPU / --repeatable)
};

// Makes a backend with or without the MTP block running (a measurement compares both; one that drafts with the
// head pays for it on every input).
using backend_factory = std::function<std::unique_ptr<backend>(bool mtp)>;

// Decides. `log` gets the lines above and warnings (`maya-qwen4moe: WARNING - ...`). Never throws for a bad cal-file
// or a failed measurement: the choice then falls back and `why` says so. When `reuse_out` is given and the last
// measured backend matches the chosen `mtp` setting, it is moved there so the caller avoids reloading weights.
drafting_choice choose_drafting(const drafting_request & rq, const backend_factory & make, std::ostream & log,
                                std::unique_ptr<backend> * reuse_out = nullptr, bool * reuse_mtp_out = nullptr);

// The cal-file's record for a model, backend and engine version, if it has one for this PC. `gpu` and `driver` are
// the backend's (q4_cal.h's host key); empty on the CPU path.
bool cal_read(const std::string & path, const std::string & model_key, const std::string & backend_name,
              const std::string & engine, drafting_choice & out, std::string * warn,
              const std::string & gpu = "", const std::string & driver = "");
// Adds or replaces that record; false (and `warn`) when the file cannot be written.
bool cal_write(const std::string & path, const std::string & model_key, const std::string & backend_name,
               const std::string & engine, const drafting_choice & c, double tok_s, double off_tok_s,
               std::string * warn, const std::string & gpu = "", const std::string & driver = "");

// The decode rate of one choice over the requests, tokens a second (0: nothing was written); `tokens` gets what
// each request wrote. Greedy, max_new tokens each, stopped when `budget_s` is spent.
double measure_drafting(backend & be, const std::vector<std::vector<int32_t>> & requests, const draft_params & dp,
                        int64_t max_new, double budget_s, std::vector<std::vector<int32_t>> * tokens,
                        draft_stats * stats);

}  // namespace q4
