// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// step_graph.h - reusable CUDA/HIP T=1 and batched B=1..8 multi-slot decode-step
// graph capture & replay helper ({d_tok, d_pos} async H2D + preallocated scratch
// + batched device argmax D2H), with automatic invalidation on (active_mask,
// kv_cap, generation) changes and clean uncaptured fallback when graphs are
// unsupported or disabled.
#pragma once

#include "q4_dev.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace maya::exec {

static constexpr uint32_t kMaxBatchSlots = 8u;

struct StepGraphKey {
    uint64_t kv_cap     = 0;
    uint64_t pool_cap   = 0;
    uint32_t flags      = 0;
    uint64_t generation = 0;
    uint32_t mode_flags = 0;       // dispatch/stage mode bits (separate from DS4 per-source restriction bits)
    uint64_t src_mask[4] = {};     // up to 256 per-source restriction bits (zero modulo-32 / mode-bit collision)

    bool operator==(const StepGraphKey &o) const {
        return kv_cap == o.kv_cap && pool_cap == o.pool_cap && flags == o.flags &&
               generation == o.generation && mode_flags == o.mode_flags &&
               src_mask[0] == o.src_mask[0] && src_mask[1] == o.src_mask[1] &&
               src_mask[2] == o.src_mask[2] && src_mask[3] == o.src_mask[3];
    }
    bool operator!=(const StepGraphKey &o) const { return !(*this == o); }
};

struct BatchStepGraphKey {
    uint32_t active_mask = 0;
    uint64_t kv_cap      = 0;
    uint64_t pool_cap    = 0;
    uint32_t flags       = 0;
    uint64_t generation  = 0;

    bool operator==(const BatchStepGraphKey &o) const noexcept {
        return active_mask == o.active_mask && kv_cap == o.kv_cap && pool_cap == o.pool_cap &&
               flags == o.flags && generation == o.generation;
    }
    bool operator!=(const BatchStepGraphKey &o) const noexcept { return !(*this == o); }
};

struct BatchGraphKeyTransition {
    bool captured    = false;
    bool replayed    = false;
    bool invalidated = false;
};

enum class StepGraphFailurePhase : uint8_t {
    None        = 0,
    Begin       = 1,
    Emit        = 2,
    End         = 3,
    Instantiate = 4,
    Launch      = 5,
};

struct StepGraphFailureInfo {
    bool                  has_failure     = false;
    StepGraphFailurePhase phase           = StepGraphFailurePhase::None;
    bool                  aborted_cleanly = false;
    std::string           message;
};

struct StepGraphStats {
    uint64_t captures            = 0;
    uint64_t replays             = 0;
    uint64_t fallbacks           = 0;
    uint64_t invalidations       = 0;
    uint64_t batch_captures      = 0;
    uint64_t batch_replays       = 0;
    uint64_t batch_fallbacks     = 0;
    uint64_t batch_invalidations = 0;
    uint64_t capture_failures    = 0;
};

// Shared capture-or-fallback helper for independent capture sites (e.g. DSpark/ik2 graphs).
// On recoverable capture/OOM failure at begin/emit/end/instantiate, records first failure metadata
// before unwinding, aborts any abandoned capture cleanly, invokes disarm_fn(), and returns false
// so the caller can execute eagerly without double-launching uncertain work.
// On unrecoverable device faults or uncertain launch failures, records first failure, calls
// disarm_fn(), and rethrows.
bool capture_graph_safe(q4_dev_ops &ops, const q4_launch &launch, int &graph_handle,
                        const std::function<void()> &emit_fn, const std::function<void()> &disarm_fn,
                        StepGraphFailureInfo *first_failure = nullptr, uint64_t *capture_failures = nullptr);

// Pure-logic batched graph key state machine tracking (active_mask, kv_cap, generation)
// capture/replay/invalidation transitions across both CPU and GPU executors.
class BatchGraphKeyCache {
public:
    BatchGraphKeyTransition transition(const BatchStepGraphKey &key) {
        BatchGraphKeyTransition tr{};
        if (has_active_) {
            if (active_key_ == key) {
                tr.replayed = true;
                ++stats_.batch_replays;
                return tr;
            }
            tr.invalidated = true;
            ++stats_.batch_invalidations;
        }
        active_key_ = key;
        has_active_ = true;
        tr.captured = true;
        ++stats_.batch_captures;
        ++stats_.batch_replays;
        return tr;
    }

    void invalidate() noexcept {
        if (has_active_) {
            has_active_ = false;
            active_key_ = BatchStepGraphKey{};
            ++stats_.batch_invalidations;
        }
    }

    bool has_active() const noexcept { return has_active_; }
    const BatchStepGraphKey &active_key() const noexcept { return active_key_; }
    const StepGraphStats &stats() const noexcept { return stats_; }

private:
    bool              has_active_ = false;
    BatchStepGraphKey active_key_{};
    StepGraphStats    stats_{};
};

// Full physical slot mapping preserved across single- and multi-device batch boundaries.
struct BatchSlotMapping {
    uint32_t              active_mask       = 0;
    uint32_t              active_count      = 0;
    bool                  uses_dense_mask   = false;
    uint64_t              active_slots_hash = 0;
    std::vector<uint32_t> physical_slots;
};

template <class Dst, class Src>
inline void copy_batch_slot_mapping(Dst &dst, const Src &src) {
    dst.active_mask       = src.active_mask;
    dst.active_count      = src.active_count;
    dst.uses_dense_mask   = src.uses_dense_mask;
    dst.active_slots_hash = src.active_slots_hash;
    dst.physical_slots    = src.physical_slots;
}

// Batched multi-slot decode request/response types (--parallel N, B=1..8).
struct BatchDecodeItem {
    uint32_t slot        = 0;
    uint32_t token       = 0;
    bool     active      = true;   // false: masked/cancelled slot, untouched
    bool     ablate      = false;
    bool     want_logits = true;
};

struct BatchDecodeResult {
    uint32_t                        active_mask       = 0;
    uint32_t                        active_count      = 0;
    bool                            uses_dense_mask   = false;
    uint64_t                        active_slots_hash = 0;
    std::vector<uint32_t>           physical_slots;
    uint64_t                        graph_generation  = 0;
    bool                            graph_captured    = false;
    bool                            graph_replayed    = false;
    bool                            graph_invalidated = false;
    std::vector<std::vector<float>> logits;  // indexed by input item index
    std::vector<uint32_t>           argmax;  // indexed by input item index (UINT32_MAX if !active)
};

// Multi-conversation batched MTP verify request/response types (#2238/#2240).
struct BatchMtpVerifyItem {
    uint32_t                  slot          = 0;
    std::vector<uint32_t>     tokens;       // pending token + draft tokens
    bool                      active        = true;
    bool                      ablate        = false;
    bool                      verify_window = true;
    bool                      want_logits   = true;
    const std::atomic<bool>  *cancel        = nullptr;  // optional per-request cancellation atomic (Finding 08)
};

struct BatchMtpVerifySlotResult {
    uint32_t              slot          = 0;
    bool                  active        = false;
    uint32_t              proposed      = 0;  // tokens.size() - 1
    uint32_t              accepted      = 0;  // greedy-matched draft prefix length
    uint32_t              committed_pos = 0;  // slot position after rewind (or post-verify if !auto_rewind)
    uint32_t              bonus_token   = 0;  // argmax at position `accepted`
    std::vector<uint32_t> emitted;            // accepted drafts + bonus token
    std::vector<float>    logits;             // tokens.size() * vocab if want_logits
    std::vector<int32_t>  argmax;             // per-input greedy argmax
};

struct BatchMtpVerifyResult {
    uint32_t                              active_mask       = 0;
    uint32_t                              active_count      = 0;
    bool                                  uses_dense_mask   = false;
    uint64_t                              active_slots_hash = 0;
    std::vector<uint32_t>                 physical_slots;
    std::vector<BatchMtpVerifySlotResult> slots;
};

class StepGraph {
public:
    using AllocHook         = std::function<void(uint64_t bytes, q4_mem kind)>;
    using FreeHook          = std::function<void(q4_mem kind)>;
    using PreAllocHook      = std::function<void(size_t new_allocs)>;
    using FreeBytesHook     = std::function<void(uint64_t bytes, q4_mem kind)>;
    using FailedReleaseHook = std::function<void(void *ptr, int dev, q4_mem kind,
                                                 q4_release_status status, uint64_t dev_bytes)>;
    // Emit callback receives device pointers (d_tok, d_pos) and whether device argmax should run.
    using EmitFn    = std::function<void(const int32_t *d_tok, const int32_t *d_pos, bool with_argmax)>;
    // Batched emit callback receives arrays d_tokens[active_count], d_positions[active_count].
    using BatchEmitFn = std::function<void(const int32_t *d_tokens, const int32_t *d_positions,
                                           uint32_t active_count, bool with_argmax)>;

    StepGraph() = default;
    ~StepGraph();

    StepGraph(const StepGraph &)            = delete;
    StepGraph &operator=(const StepGraph &) = delete;

    void init(q4_dev_ops &ops, int dev, uint32_t vocab_size, bool enabled,
              AllocHook on_alloc = {}, FreeHook on_free = {},
              PreAllocHook on_pre_alloc = {}, FreeBytesHook on_free_bytes = {},
              FailedReleaseHook on_failed_release = {});

    void set_enabled(bool enable);
    bool enabled() const { return enabled_ && dev_graphs_; }
    bool is_initialized() const { return ops_ != nullptr; }

    // Free any captured graphs (safe to call anytime, e.g. on KV grow or reset).
    void invalidate() noexcept;
    void invalidate_batch() noexcept;
    void release() noexcept;
    void swap(StepGraph &o) noexcept;

    // Emit device argmax over d_logits into internal d_argmax_out_ (call inside EmitFn).
    // Returns false if backend does not support argmax_rows.
    bool emit_argmax(const q4_launch &launch, const float *d_logits);

    // Emit batched device argmax over active_count contiguous rows in d_batch_logits.
    bool emit_batch_argmax(const q4_launch &launch, const float *d_batch_logits, uint32_t active_count);

    // Run T=1 decode returning greedy argmax token ID (4B D2H when argmax_rows is available).
    // Falls back cleanly to uncaptured execution if graphs are disabled, unsupported, or !can_capture.
    uint32_t run_argmax(const q4_launch &launch, uint32_t token, uint32_t position,
                        const StepGraphKey &key, bool can_capture, const EmitFn &emit_fn);

    // Run T=1 decode returning full FP32 logits vector (via pinned host buffer).
    std::vector<float> run_logits(const q4_launch &launch, uint32_t token, uint32_t position,
                                  const StepGraphKey &key, bool can_capture,
                                  const float *d_logits, const EmitFn &emit_fn);

    // Run T=1 pipeline stage asynchronously (no host sync; leaves output in stage device buffer
    // for downstream copy_peer). Captures and replays a dedicated per-stage graph when enabled.
    void run_void(const q4_launch &launch, uint32_t token, uint32_t position,
                  const StepGraphKey &key, bool can_capture, const EmitFn &emit_fn);

    // Run a graph-capturable sub-segment (e.g., contiguous 100%-VRAM layers or dense/attention blocks
    // inside a hybrid VRAM+RAM decode step where cold MoE layers execute eagerly on CpuRamExpertLane).
    std::pair<const int32_t *, const int32_t *> prepare_step_state(const q4_launch &launch,
                                                                   uint32_t token, uint32_t position);
    void run_segment(const q4_launch &launch, uint32_t seg_id, const StepGraphKey &key,
                     const std::function<void()> &emit_fn);
    // Run a ping-pong segment where capture and any recoverable eager retry
    // both receive the exact immutable (cur, alt) buffer pair; swaps host
    // ownership exactly once after successful completion (B4 / F1).
    template <class T, class EmitPairFn>
    void run_segment_ping_pong(const q4_launch &launch, uint32_t seg_id, const StepGraphKey &key,
                               T *&live_cur, T *&live_alt, EmitPairFn &&emit_pair) {
        T *const fixed_src = live_cur;
        T *const fixed_dst = live_alt;
        run_segment(launch, seg_id, key, [&emit_pair, fixed_src, fixed_dst]() {
            emit_pair(fixed_src, fixed_dst);
        });
        std::swap(live_cur, live_alt);
    }
    bool has_segment(uint32_t seg_id, const StepGraphKey &key) const noexcept;
    bool capture_segment_only(const q4_launch &launch, uint32_t seg_id, const StepGraphKey &key,
                              const std::function<void()> &emit_fn);
    void launch_segment(const q4_launch &launch, uint32_t seg_id);
    void invalidate_segments() noexcept;

    // Run batched B=1..8 multi-slot decode returning greedy argmax IDs via batched CUDA/HIP graph
    // keyed by (active_mask, kv_cap, pool_cap, flags, generation).
    BatchGraphKeyTransition run_batch_argmax(const q4_launch &launch, const uint32_t *tokens,
                                             const uint32_t *positions, uint32_t active_count,
                                             const BatchStepGraphKey &key, bool can_capture,
                                             const BatchEmitFn &emit_fn, std::vector<uint32_t> &argmax_out);

    // Run batched B=1..8 multi-slot decode returning full FP32 logits per active slot via batched
    // CUDA/HIP graph keyed by (active_mask, kv_cap, pool_cap, flags, generation).
    BatchGraphKeyTransition run_batch_logits(const q4_launch &launch, const uint32_t *tokens,
                                             const uint32_t *positions, uint32_t active_count,
                                             const BatchStepGraphKey &key, bool can_capture,
                                             const float *d_batch_logits, const BatchEmitFn &emit_fn,
                                             std::vector<std::vector<float>> &logits_out);

    const StepGraphStats &stats() const { return stats_; }
    const StepGraphFailureInfo &first_failure() const { return first_failure_; }
    bool has_argmax_graph() const { return graph_argmax_ >= 0; }
    bool has_logits_graph() const { return graph_logits_ >= 0; }
    bool has_batch_argmax_graph() const { return graph_batch_argmax_ >= 0; }
    bool has_batch_logits_graph() const { return graph_batch_logits_ >= 0; }
    const BatchStepGraphKey &batch_argmax_key() const { return key_batch_argmax_; }
    const BatchStepGraphKey &batch_logits_key() const { return key_batch_logits_; }

private:
    void *alloc_tracked(size_t bytes, q4_mem kind);
    void free_tracked(void *&p, size_t &bytes, q4_mem kind) noexcept;
    void ensure_logits_pinned();
    void ensure_batch_buffers(uint32_t active_count, bool need_logits);
    void upload_step_state(const q4_launch &launch, uint32_t token, uint32_t position);
    void upload_batch_state(const q4_launch &launch, const uint32_t *tokens, const uint32_t *positions,
                            uint32_t active_count);

    q4_dev_ops   *ops_         = nullptr;
    int           dev_         = 0;
    uint32_t      vocab_size_  = 0;
    bool          enabled_     = false;
    bool          dev_graphs_  = false;
    AllocHook     on_alloc_;
    FreeHook      on_free_;

    void         *d_step_state_       = nullptr;
    size_t        d_step_state_b_     = 0;
    void         *h_step_state_       = nullptr;
    size_t        h_step_state_b_     = 0;
    void         *d_argmax_scratch_   = nullptr;
    size_t        d_argmax_scr_b_     = 0;
    void         *d_argmax_out_       = nullptr;
    size_t        d_argmax_out_b_     = 0;
    void         *h_argmax_out_       = nullptr;
    size_t        h_argmax_out_b_     = 0;
    void         *h_logits_pinned_    = nullptr;
    size_t        h_logits_pin_b_     = 0;

    static constexpr uint32_t kStepStateSlots = 32u;
    uint32_t      step_state_slot_  = 0;
    uint32_t      void_in_flight_   = 0;

    // Lazy-allocated batched B=1..8 buffers (zero overhead for single-slot users).
    void         *d_batch_state_      = nullptr;
    size_t        d_batch_state_b_    = 0;
    void         *h_batch_state_      = nullptr;
    size_t        h_batch_state_b_    = 0;
    void         *d_batch_argmax_scr_ = nullptr;
    size_t        d_batch_argmax_sb_  = 0;
    void         *d_batch_argmax_out_ = nullptr;
    size_t        d_batch_argmax_ob_  = 0;
    void         *h_batch_argmax_out_ = nullptr;
    size_t        h_batch_argmax_hb_  = 0;
    void         *h_batch_logits_pin_ = nullptr;
    size_t        h_batch_logits_pb_  = 0;

    int               graph_argmax_       = -1;
    int               graph_logits_       = -1;
    int               graph_void_         = -1;
    int               graph_batch_argmax_ = -1;
    int               graph_batch_logits_ = -1;
    std::vector<int>  seg_graphs_;
    StepGraphKey      key_seg_{};
    StepGraphKey      key_argmax_{};
    StepGraphKey      key_logits_{};
    StepGraphKey      key_void_{};
    BatchStepGraphKey key_batch_argmax_{};
    BatchStepGraphKey key_batch_logits_{};
    uint64_t          invalidation_epoch_ = 0;
    StepGraphStats    stats_{};
    StepGraphFailureInfo first_failure_{};
    PreAllocHook         on_pre_alloc_;
    FreeBytesHook        on_free_bytes_;
    FailedReleaseHook    on_failed_release_;
};

}  // namespace maya::exec
