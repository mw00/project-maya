// Project Maya - qwen4moe
//
// In-place GPU runtime auto-calibration (q4_gpu_cal.h):
//   - Derives the GPU hardware descriptor used in q4_cal.h's host key (`gpu=<devices> driver=<driver>`).
//   - Empirically calibrates the hybrid CPU compute lane (off vs on across physical-core thread counts) directly on
//     the already-loaded GPU backend without reloading weights, persisting the winning `gpu_lane` record in
//     `--cal-file`.

#pragma once

#include "q4_backend.h"
#include "q4_dev.h"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace q4 {

// Builds the canonical GPU hardware label for the calibration host key from the active device set
// (e.g. "NVIDIA GeForce RTX 5060 Ti 16GiB sm_120" or "... x2").
std::string gpu_cal_device_key(const q4_dev_ops & ops);

struct gpu_lane_cal_request {
    std::string          cal_file;
    std::string          model_key;
    std::string          backend_name;
    std::string          engine;
    std::string          host_gpu;
    std::string          host_driver;
    int                  forced_threads    = 0;     // from --cpu-threads (0 = auto-sweep physical-core counts)
    bool                 remeasure         = false; // ignore any cached record and measure fresh
    bool                 allow_measure     = true;  // false: apply cached record only (one-shot CLI runs)
    int64_t              bench_tokens      = 12;    // timed decode tokens per candidate
    double               per_cand_budget_s = 2.5;   // time cap per candidate (after at least 4 tokens)
    std::vector<int32_t> prompt;                    // optional valid token ids for the probe sequence
};

struct gpu_lane_cal_result {
    bool        applied    = false;
    bool        measured   = false;
    bool        from_cache = false;
    bool        enabled    = false;
    int         threads    = 0;
    double      tok_s      = 0.0;
    double      off_tok_s  = 0.0;
    double      on_tok_s   = 0.0;
    std::string why;
};

// Reads a `gpu_lane` record for this model, backend, engine, GPU set and driver, verifying that tensor-parallel and
// expert residency tiers still match the loaded backend.
bool gpu_lane_cal_read(const std::string & path, const std::string & model_key, const std::string & backend_name,
                       const std::string & engine, const std::string & host_gpu, const std::string & host_driver,
                       const backend_info & bi, gpu_lane_cal_result & out, std::string * warn = nullptr);

// Atomically persists a `gpu_lane` calibration record into `path`.
bool gpu_lane_cal_write(const std::string & path, const std::string & model_key, const std::string & backend_name,
                        const std::string & engine, const std::string & host_gpu, const std::string & host_driver,
                        const backend_info & bi, const gpu_lane_cal_result & res, std::string * warn = nullptr);

// Applies a cached `gpu_lane` decision or runs a brief in-place decode benchmark directly on `be` (zero weight reload),
// toggling `be.set_cpu_lane()` to the winner and saving the record to `rq.cal_file` when non-empty. Never throws.
gpu_lane_cal_result calibrate_gpu_lane(backend & be, const gpu_lane_cal_request & rq, std::ostream & log);

}  // namespace q4
