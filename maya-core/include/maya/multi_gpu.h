// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::multigpu {

struct tp_shard {
    uint32_t device = 0;
    uint64_t begin  = 0;
    uint64_t end    = 0;
    uint64_t count() const { return end - begin; }
};

struct tp_plan {
    uint32_t devices = 0;
    uint64_t total   = 0;
    std::vector<tp_shard> shards;
    std::string check() const;
};

// Splits units (layers, heads or output rows) evenly over devices with the
// remainder spread over the lowest device indices.
tp_plan plan_uneven_tp(uint32_t devices, uint64_t units);

// Device capacity and relative compute speed for uneven VRAM / mixed-generation
// layer-split and TP planning (e.g. mixed Ampere sm_86 + Blackwell sm_120 rigs).
struct device_profile {
    uint32_t device         = 0;
    uint64_t free_vram      = 0;     // usable free VRAM in bytes (must be > 0)
    double   relative_speed = 1.0;   // relative throughput weight (must be > 0, finite)
};

// Speed- and VRAM-weighted --layer-split auto planner. Fails closed (throws
// std::invalid_argument) if devices is empty, any device has free_vram == 0 or
// non-positive/non-finite speed, or total free_vram < total_layers * bytes_per_layer.
tp_plan plan_weighted_layer_split(const std::vector<device_profile> &profiles, uint64_t total_layers,
                                  uint64_t bytes_per_layer = 0);

// Asymmetric Lead+Helper layer-split planner: reserves lead_extra_bytes (embeddings +
// LM head + hot KV headroom) on Lead (profiles[0]) before distributing layers weighted
// by usable VRAM and relative bandwidth/speed across Lead and Helpers.
tp_plan plan_lead_helper_layer_split(const std::vector<device_profile> &profiles, uint64_t total_layers,
                                     uint64_t bytes_per_layer = 0, uint64_t lead_extra_bytes = 0);

// Half-chunk ping-pong prompt prefill split descriptor.
struct half_chunk_split {
    uint32_t total      = 0;
    uint32_t first      = 0;  // T_a = T / 2 when overlapped, else T
    uint32_t second     = 0;  // T_b = T - T_a when overlapped, else 0
    bool     overlapped = false;
};

// Plan half-chunk ping-pong split for a prompt chunk of total_tokens across stages.
// Enables overlap (T_a = T / 2, T_b = T - T_a) when stages >= 2 and total_tokens >=
// max(2, min_split_tokens); handles odd T cleanly with T_a + T_b == total_tokens.
half_chunk_split plan_half_chunk_split(uint32_t total_tokens, uint32_t stages,
                                       uint32_t min_split_tokens = 64u);

// Exact host all-reduce of elements per-device partial vectors in fixed device
// order with a double accumulator. out may alias none of the partials.
int host_all_reduce(const tp_plan &plan, const float *const *partials, uint64_t elements, float *out);

struct ep_plan {
    uint32_t devices = 0;
    uint32_t experts = 0;
    std::vector<uint32_t> owner;  // expert -> device
    std::vector<uint64_t> load;   // device -> assigned bytes
    std::string check() const;
    bool within_capacity(const uint64_t *capacities) const;
};

// Assigns each expert to the least-loaded device that still has capacity (ties
// go to the lowest device index). Without capacities every device is allowed.
ep_plan plan_expert_parallel(uint32_t devices, const uint64_t *expert_bytes, uint32_t experts,
                             const uint64_t *capacities = nullptr);

struct pipeline_step {
    uint32_t microbatch = 0;
    uint32_t stage      = 0;
    uint64_t start_ns   = 0;
    uint64_t end_ns     = 0;
};

struct pipeline_plan {
    uint32_t stages       = 0;
    uint32_t microbatches = 0;
    uint64_t slot_ns      = 0;
    std::vector<uint64_t> stage_latency_ns;
    std::vector<pipeline_step> steps;
    uint64_t makespan_ns  = 0;
    tp_plan  layer_plan;
    std::string check() const;
};

// Three-or-more GPU decode token pipeline schedule. Each microbatch visits every
// stage in order with a hop latency between stages. layers_per_stage > 0 also
// partitions that many layers over the stages.
pipeline_plan plan_token_pipeline(uint32_t stages, const uint64_t *stage_latency_ns, uint32_t microbatches,
                                  uint64_t hop_ns, uint32_t layers = 0);

enum class helper_status : uint32_t { ok = 0, busy = 1, timeout = 2, failed = 3, missing = 4 };

struct helper_request {
    uint32_t layer   = 0;
    uint64_t task_id = 0;
    uint64_t bytes   = 0;
    const void *args = nullptr;
};

using helper_fn = int (*)(void *context, const helper_request &request, uint64_t *elapsed_ns,
                          uint32_t *result_code);

struct helper_config {
    uint32_t device_index  = 0;
    uint32_t max_inflight  = 1;
    uint64_t timeout_ns    = 1000000;
    helper_fn handler      = nullptr;
    void *context          = nullptr;
};

// In-process helper GPU interface with bounded in-flight work and timeout
// fallback. Tasks are queued by submit() and executed on poll().
class HelperDevice {
public:
    explicit HelperDevice(helper_config cfg);
    ~HelperDevice();
    HelperDevice(const HelperDevice &) = delete;
    HelperDevice &operator=(const HelperDevice &) = delete;

    // Returns a positive task id, 0 when full or when a handler is absent.
    uint32_t submit(const helper_request &request, uint64_t now_ns);
    // Runs the queued task in-process. timeout sets fallback true and is
    // counted; a handler failure also sets fallback true.
    helper_status poll(uint32_t task_id, uint32_t *result_code, bool *fallback);
    // Convenience submit + poll; returns busy when the device is full.
    helper_status run(const helper_request &request, uint64_t now_ns, uint32_t *result_code, bool *fallback);

    uint32_t device() const;
    uint32_t inflight() const;
    uint64_t completed() const;
    uint64_t timed_out() const;
    uint64_t failed() const;
    uint64_t busy_rejects() const;
    uint64_t missing_rejects() const;
    std::string check() const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// Cross-group chunk-signal host synchronization and abort wakeup (#1948, #2105).
// Before enqueuing a cross-GPU stream wait on a host-mapped sequence flag, workers
// either observe completion on the host (when host_timeout_ms > 0) or register the
// flag for abort_and_wake() to release immediately on any peer failure or timeout.
class ChunkSignalSync {
public:
    ChunkSignalSync();
    ~ChunkSignalSync();
    ChunkSignalSync(const ChunkSignalSync &) = delete;
    ChunkSignalSync &operator=(const ChunkSignalSync &) = delete;

    // Resets abort/timeout state for a new run. host_timeout_ms > 0 enables host-side
    // observation with deadline enforcement before GPU stream wait submission.
    void reset_run(uint64_t host_timeout_ms = 0);

    // Resets with a bounded cross-group deadline (uses MAYA_CHUNK_SYNC_TIMEOUT_MS or
    // 30000 ms default when timeout_ms == 0).
    void reset_run_bounded(uint64_t timeout_ms = 0);

    // Default cross-group chunk deadline in ms (MAYA_CHUNK_SYNC_TIMEOUT_MS or 30000).
    static uint64_t default_timeout_ms();

    // Waits on host (when host_timeout_ms > 0) or registers [flags + i*stride] for
    // i in [0, n) to reach sequence number `seq`. Returns false if aborted or timed out.
    bool register_wait(uint32_t *flags, int32_t n, int32_t stride, uint32_t seq);

    // Waits with an explicit per-call bounded deadline in ms (falls back to default_timeout_ms() if 0).
    bool register_wait_deadline(uint32_t *flags, int32_t n, int32_t stride, uint32_t seq, uint64_t timeout_ms);

    // Aborts the run and wakes every registered flag word immediately.
    void abort_and_wake();

    bool is_aborted() const;
    bool is_timed_out() const;
    const char *abort_reason() const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace maya::multigpu
