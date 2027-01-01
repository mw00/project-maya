// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// What a start decides about drafting, and its measurements (docs/maya-core/PROTOCOL.md section 8):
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
#include "q4_cal.h"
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

// Filters raw draft-ids requests to the exact eligible subset that fits inside n_ctx + max_new + 8 (P1-05),
// shared by calibration key builders and choose_drafting so keys always match the executed workload.
std::vector<std::vector<int32_t>> filter_eligible_draft_requests(
    const std::vector<std::vector<int32_t>> & requests,
    int64_t n_ctx,
    int64_t max_new,
    size_t * dropped_out = nullptr);

struct drafting_choice {
    bool        mtp     = false;
    bool        lookup  = false;
    bool        trained = false;  // P1-05: explicit trained drafter (DFlash2) decision, never smuggled on off/lookup
    int32_t     window  = 4;
    float       min_p   = 0.5f;
    bool        blocked = false;  // true when refused due to mismatch, negative/corrupt cache, or failed verification
    bool        used_cache_or_measurement = false;  // R8-P1-02: true when derived from cache hit or measured candidate
    std::string why;  // for the `drafting: <choice> - <why>` line
    const char * name() const {
        if (trained) return lookup ? "dflash2+lookup" : "dflash2";
        return draft_choice_name(mtp, lookup);
    }
};

// Exact 1.05x minimum speedup threshold used by choose_drafting() to select an enabled candidate over plain off.
bool draft_choice_meets_gain_threshold(double cand_tok_s, double off_tok_s) noexcept;

struct drafting_request {
    std::string mode = "auto";   // auto | on | off | mtp | lookup | mtp+lookup
    bool        has_mtp = false; // the model has a usable MTP head
    bool        has_trained = false; // P1-05: a trained external drafter (DFlash2) asset was supplied
    bool        trained_measurable = false; // true only when the factory actually measures the trained drafter
    bool        require_mtp = false; // --require-mtp: exclude non-MTP winners and never force MTP after off/lookup
    int32_t     explicit_window = 0; // 0: auto-select across 2/4/8; 2..8: constrain candidates & cache to exact --spec
    bool        negative_check_only = false; // check persisted/in-memory negatives & store validity without measuring
    float       min_p   = 0.5f;  // --spec-min-p
    bool        min_p_given = false;
    std::string cal_file;        // "" : nothing is kept
    bool        cal_store_unavailable = false; // P1-07: true when store path resolution failed (fail closed, not disabled!)
    std::string cal_store_error;               // P1-07: diagnostic for invalid/unresolvable calibration store path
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
    // R4-P1-01: Optional diagnostic naming missing/malformed evidence (e.g. --draft-ids) when failing closed.
    std::string missing_evidence_hint;
    // P1-04: Optional post-open reconciliation callback validating the measured or cache-hit backend's
    // actual devices, split, context, residency, K/V format, batch, and loaded runtime.
    std::function<bool(const backend & be, std::string & why_uncertain)> reconcile_measured_backend;
    // P1-04: Optional pre-open cache-hit reconciliation callback.
    std::function<bool(const drafting_choice & cached, std::string & why_uncertain)> reconcile_cached_plan;
    // P1-04: Optional slot receiving the verified backend opened during a cache-hit reconciliation so
    // callers (e.g. q4_main) can reuse it directly without double-loading the model.
    std::unique_ptr<backend> * adopted_backend_out = nullptr;
    // Optional factories for measuring a trained external drafter (e.g. DFlash2) end-to-end against
    // the plain off baseline (prefill + decode + greedy exactness) when trained_measurable is true.
    std::function<std::unique_ptr<backend>()>          make_trained_backend;
    std::function<std::unique_ptr<drafter>(backend &)> make_trained_drafter;
};

// R4-P1-02 / P1-05: Resolved final serve drafting options derived without unmeasured substitution.
struct final_serve_drafting_plan {
    bool        mtp           = false;
    bool        lookup        = false;
    int32_t     window        = 0;
    float       min_p         = 0.5f;
    bool        attach_dflash = false;
    bool        attach_mtp_path = false;
    std::string spec          = "off";
};

final_serve_drafting_plan resolve_serve_drafting_plan(const drafting_choice & dc,
                                                      bool backend_has_mtp,
                                                      bool backend_has_native_spec,
                                                      bool has_dflash2,
                                                      int32_t dflash2_max_draft_tokens,
                                                      int32_t explicit_window,
                                                      bool min_p_given,
                                                      float explicit_min_p,
                                                      int32_t gpu_count);

// Makes a backend with or without the MTP block running (a measurement compares both; one that drafts with the
// head pays for it on every input).
using backend_factory = std::function<std::unique_ptr<backend>(bool mtp)>;

// Decides. `log` gets the lines above and warnings (`maya-core: WARNING - ...`). Never throws for a bad cal-file
// or a failed measurement: the choice then falls back and `why` says so.
drafting_choice choose_drafting(const drafting_request & rq, const backend_factory & make, std::ostream & log);

enum class cal_lookup_status : uint8_t {
    miss = 0,
    verified_positive,
    verified_negative,
    uncertain_corrupt,
};

// Atomically reads BOTH lookup status AND generation watermark under ONE cal_file_lock (P1-06).
cal_lookup_status cal_read_status_and_generation(const std::string & path, const std::string & model_key,
                                                 const std::string & backend_name, const std::string & engine,
                                                 drafting_choice & out,
                                                 uint64_t & max_gen_out, bool & has_neg_out, uint64_t & neg_gen_out,
                                                 bool & gen_ok_out, std::string * warn,
                                                 const std::string & gpu = "", const std::string & driver = "");

// Distinguishes a clean cache miss from a verified positive record, a verified negative
// mismatch record, or an uncertain/corrupt/unreadable store (which must fail closed).
cal_lookup_status cal_read_status(const std::string & path, const std::string & model_key,
                                  const std::string & backend_name, const std::string & engine,
                                  drafting_choice & out, std::string * warn,
                                  const std::string & gpu = "", const std::string & driver = "");

// The cal-file's record for a model, backend and engine version, if it has one for this PC. `gpu` and `driver` are
// the backend's (q4_cal.h's host key); empty on the CPU path. Returns true only for verified_positive or verified_negative.
bool cal_read(const std::string & path, const std::string & model_key, const std::string & backend_name,
              const std::string & engine, drafting_choice & out, std::string * warn,
              const std::string & gpu = "", const std::string & driver = "");
// Adds or replaces that record; false (and `warn`) when the file cannot be written.
bool cal_write_with_outcome(const std::string & path, const std::string & model_key, const std::string & backend_name,
                            const std::string & engine, const drafting_choice & c, double tok_s, double off_tok_s,
                            cal_append_outcome * outcome_out, std::string * warn,
                            const std::string & gpu = "", const std::string & driver = "");
bool cal_write(const std::string & path, const std::string & model_key, const std::string & backend_name,
               const std::string & engine, const drafting_choice & c, double tok_s, double off_tok_s,
               std::string * warn, const std::string & gpu = "", const std::string & driver = "");

// Reads the current store generation watermark (across primary + .neg) for race detection (P1-06).
bool cal_read_generation(const std::string & path, const std::string & model_key, const std::string & backend_name,
                         const std::string & engine, uint64_t & max_gen_out, bool & has_neg_out,
                         uint64_t & neg_gen_out, std::string * warn = nullptr,
                         const std::string & gpu = "", const std::string & driver = "");

// Atomically commits a positive calibration record under cal_file_lock ONLY if no newer negative
// mismatch for the same key committed after `start_max_gen` (P1-06 stale-positive race guard).
bool cal_write_if_not_superseded_with_outcome(const std::string & path, const std::string & model_key,
                                              const std::string & backend_name, const std::string & engine,
                                              const drafting_choice & c, double tok_s, double off_tok_s,
                                              uint64_t start_max_gen, bool had_neg_at_start, uint64_t start_neg_gen,
                                              bool * stale_conflict_out, cal_append_outcome * outcome_out,
                                              std::string * warn,
                                              const std::string & gpu = "", const std::string & driver = "");
bool cal_write_if_not_superseded(const std::string & path, const std::string & model_key,
                                 const std::string & backend_name, const std::string & engine,
                                 const drafting_choice & c, double tok_s, double off_tok_s,
                                 uint64_t start_max_gen, bool had_neg_at_start, uint64_t start_neg_gen,
                                 bool * stale_conflict_out, std::string * warn,
                                 const std::string & gpu = "", const std::string & driver = "");

// The decode rate of one choice over the requests, tokens a second (0: nothing was written); `tokens` gets what
// each request wrote. Greedy, max_new tokens each, stopped when `budget_s` is spent.
double measure_drafting(backend & be, const std::vector<std::vector<int32_t>> & requests, const draft_params & dp,
                        int64_t max_new, double budget_s, std::vector<std::vector<int32_t>> * tokens,
                        draft_stats * stats);

// R7-P1-02: Resolves one-shot (non-serve) drafting mode explicitly BEFORE inferring default MTP
// from a supplied asset (so `--mtp <file> --drafting lookup` enables ONLY lookup, never MTP).
drafting_choice resolve_non_serve_drafting_choice(const std::string & mode,
                                                  bool has_mtp_source,
                                                  bool has_ext_mtp_asset,
                                                  bool has_dflash2,
                                                  bool require_mtp,
                                                  int32_t explicit_window,
                                                  float min_p);

// R7-P1-02: Formats one-shot drafting statistics naming the actual active drafting source
// (including native GPU DSpark when run_ids executed run_native_spec_greedy).
std::string format_oneshot_draft_stats_line(bool has_trained,
                                            bool mtp_active,
                                            bool lookup_active,
                                            const std::string & draft_stats,
                                            bool native_spec_active = false);

// R7-P1-03: Populates serve drafting options ONCE from the resolved plan so skipping an unchosen
// trained drafter leaves any independently selected lookup winner, window, and spec intact.
void apply_serve_drafting_plan(const final_serve_drafting_plan & plan,
                               bool draft_floor_given,
                               float draft_floor,
                               std::string & out_spec,
                               bool & out_mtp,
                               draft_params & out_draft);

}  // namespace q4
