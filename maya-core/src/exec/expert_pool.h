// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// expert_pool.h - model-agnostic 3-tier routed-expert pool (VRAM hot cache,
// pinned/mapped RAM tier, and disk fallback) with profile-driven hysteresis
// replacement, #2166 per-device swap event fences, #2113 thread-safe worker
// pool, #2119 external VRAM reserve accounting, #2162 low-reserve late-alloc
// guard with graceful spill-to-RAM, and deterministic cold reset for A/B runs.
#pragma once

#include "gpu/q4a_mm.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_os.h"
#include "runtime_policy.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::exec {

class CpuRamExpertLane;

enum class ExpertTier : uint8_t {
    Disk    = 0,
    Ram     = 1,
    Vram    = 2,
    Unowned = 3,
};

// Pure cross-platform physical-core descriptor (supports Windows >64-LP multi-group
// GetLogicalProcessorInformationEx(RelationProcessorCore) and Linux sysfs topology).
struct PhysicalCoreDescriptor {
    uint16_t processor_group = 0;  // Windows processor group (0 on single-group / Linux)
    uint64_t group_mask      = 0;  // bitmask of logical processors (SMT siblings) in this core
    int      numa_node       = 0;  // NUMA node ID
};

struct PhysicalCorePlan {
    int                   numa_nodes       = 1;
    int                   processor_groups = 1;
    std::vector<int>      physical_cpus;     // global CPU IDs (1 LP per physical core), interleaved across NUMA/groups
    std::vector<int>      physical_nodes;    // parallel NUMA node ID per entry
    std::vector<uint16_t> physical_groups;   // parallel processor group per entry
};

// Pure testable planner: converts raw physical-core descriptors + processor group sizes
// into an interleaved 1-LP-per-physical-core placement plan across all NUMA nodes and
// Windows processor groups (supports synthetic 64c/128t 2x64-LP, 96c/192t, etc. on any OS).
PhysicalCorePlan build_interleaved_physical_core_plan(
    const std::vector<int> &group_max_cpus,
    const std::vector<PhysicalCoreDescriptor> &cores,
    int requested_threads = 0,
    int max_threads = 256);

// Live host discovery using Windows GetLogicalProcessorInformationEx(RelationProcessorCore)
// + GetNumaProcessorNodeEx (or Linux sysfs / q4::os fallback).
PhysicalCorePlan discover_host_physical_core_plan(int max_threads = 256);

// #2113: Thread-safe RAII worker pool supporting concurrent multi-caller batch
// submission (--parallel / multi-GPU) with strict mutex + condition_variable +
// atomic epoch/shutdown synchronization and deterministic clean join on teardown.
class ExpertWorkerPool {
public:
    explicit ExpertWorkerPool(int n_threads = 0, bool numa_pin = false);
    ~ExpertWorkerPool() noexcept;

    ExpertWorkerPool(const ExpertWorkerPool &)            = delete;
    ExpertWorkerPool &operator=(const ExpertWorkerPool &) = delete;

    int size() const noexcept { return n_threads_; }
    int numa_nodes() const noexcept { return numa_nodes_; }
    int processor_groups() const noexcept { return processor_groups_; }
    int pinned_workers() const noexcept { return pinned_workers_; }
    int worker_cpu(int worker_id) const noexcept {
        if (worker_id < 0 || static_cast<size_t>(worker_id) >= worker_cpus_.size()) return -1;
        return worker_cpus_[static_cast<size_t>(worker_id)];
    }
    int node_threads(int node) const noexcept {
        int cnt = 0;
        for (int nd : worker_numa_) {
            if (nd == node) ++cnt;
        }
        return cnt;
    }
    uint64_t epoch() const noexcept { return epoch_.load(std::memory_order_acquire); }
    uint64_t tasks_completed() const noexcept { return tasks_completed_.load(std::memory_order_acquire); }
    uint64_t batches_submitted() const noexcept { return batches_submitted_.load(std::memory_order_acquire); }
    bool is_shutdown() const noexcept { return shutdown_.load(std::memory_order_acquire); }

    // Execute fn(begin, end) over [0, count) in chunks of at least min_chunk.
    // Safe to invoke concurrently from multiple threads (each call gets an
    // independent BatchState; workers steal chunks lock-free via atomic index).
    void parallel_for(size_t count, const std::function<void(size_t, size_t)> &fn, size_t min_chunk = 1);

    // Low-latency NUMA-aware worker barrier: invokes fn(worker_id, numa_node) on all
    // n_threads_ threads (worker_id 0 = caller, 1..n_threads_-1 = pinned workers).
    // Uses lock-free atomic-generation spin-then-sleep fast path when uncontended (~1 us wakeup).
    void run_workers(const std::function<void(int worker_id, int numa_node)> &fn);

private:
    struct BatchState {
        const std::function<void(size_t, size_t)> *fn = nullptr;
        size_t                                     count     = 0;
        size_t                                     chunk     = 1;
        size_t                                     n_chunks  = 0;
        std::atomic<size_t>                        next{0};
        std::atomic<size_t>                        remaining{0};
        std::atomic<size_t>                        active_workers{0};
        std::mutex                                 err_mtx;
        std::exception_ptr                         err;
        std::mutex                                 done_mtx;
        std::condition_variable                    done_cv;
        bool                                       done = false;
    };

    void worker_loop(int worker_id, int worker_numa);
    bool execute_one_chunk(BatchState *batch);

    int                      n_threads_        = 1;
    int                      numa_nodes_       = 1;
    int                      processor_groups_ = 1;
    int                      pinned_workers_   = 0;
    int                      caller_numa_      = 0;
    uint32_t                 spin_us_          = 0;
    std::vector<int>         worker_numa_;
    std::vector<int>         worker_cpus_;
    std::vector<std::thread> workers_;
    std::mutex               queue_mtx_;
    std::condition_variable  cv_work_;
    std::deque<BatchState *> queue_;
    std::atomic<uint64_t>    epoch_{0};
    std::atomic<bool>        shutdown_{false};
    std::atomic<uint64_t>    tasks_completed_{0};
    std::atomic<uint64_t>    batches_submitted_{0};

    // Lock-free single-caller spin-then-sleep fast barrier state for run_workers().
    std::atomic<bool>                                       fast_busy_{false};
    std::atomic<uint64_t>                                   fast_epoch_{0};
    std::atomic<int>                                        fast_remaining_{0};
    std::atomic<int>                                        sleeping_workers_{0};
    const std::function<void(int, int)>                    *fast_fn_ = nullptr;
    std::mutex                                              fast_err_mtx_;
    std::exception_ptr                                      fast_err_;
};

// #2119: External VRAM reserve inputs (mmproj vision lender peak, DFly2.1 / DSpark
// external drafters, user --reserve-gb, and MAYA_NC_RESERVE_COVERS_EXTERNAL).
struct ExternalVramReserve {
    uint64_t user_reserve_bytes      = 0;
    uint64_t vision_mmproj_bytes     = 0;
    uint64_t external_drafter_bytes  = 0;
    uint64_t runtime_headroom_bytes  = 0;  // subtracted from initial expert slots only, NOT the late-alloc floor
    uint64_t driver_margin_bytes     = 0;
    bool     explicit_driver_margin  = false;
    bool     reserve_covers_external = false;
    bool     use_env_covers_flag     = true;
};

// #2119: Transparent VRAM budget breakdown exposed by ExpertPool and gpu_model.
struct VramBudgetBreakdown {
    uint64_t device_total_bytes      = 0;
    uint64_t device_free_bytes       = 0;
    uint64_t user_reserve_bytes      = 0;
    uint64_t vision_mmproj_bytes     = 0;
    uint64_t external_drafter_bytes  = 0;
    uint64_t driver_margin_bytes     = 0;
    uint64_t effective_reserve_bytes = 0;
    uint64_t usable_vram_bytes       = 0;
    uint64_t expert_vram_allocated   = 0;
    bool     reserve_covers_external = false;
};

// Parse MAYA_NC_RESERVE_COVERS_EXTERNAL (or explicit override string).
bool parse_reserve_covers_external_env(const char *val = nullptr);

// Pure host-side #2119 VRAM budget calculation (unit-testable without a GPU).
VramBudgetBreakdown compute_vram_budget(const q4_dev_info &di, const q4::os::memory_info &mi,
                                        const ExternalVramReserve &ext, uint64_t vram_cap = 0);

// #2162: Low-reserve late VRAM allocation guard classification & decision record.
enum class LateAllocKind : uint8_t {
    KvGrow         = 0,
    ScratchExpand  = 1,
    ExpertSlotGrow = 2,
    Other          = 3,
};

struct LateAllocDecision {
    bool        allowed             = true;
    bool        spilled_experts     = false;
    uint32_t    experts_demoted     = 0;
    uint64_t    bytes_reclaimed     = 0;
    uint64_t    live_free_before    = 0;
    uint64_t    live_free_after     = 0;
    uint64_t    reserve_floor_bytes = 0;
    std::string reason;
};

struct ExpertPoolStats {
    uint64_t total_experts        = 0;
    uint64_t unowned_experts      = 0;
    uint64_t vram_experts         = 0;
    uint64_t ram_experts          = 0;
    uint64_t disk_experts         = 0;
    uint64_t vram_bytes           = 0;
    uint64_t ram_bytes            = 0;
    uint64_t disk_bytes           = 0;
    uint64_t draft_vram_experts   = 0;
    uint64_t draft_ram_experts    = 0;
    uint64_t draft_disk_experts   = 0;
    uint64_t draft_vram_bytes     = 0;
    uint64_t draft_ram_bytes      = 0;
    uint64_t draft_disk_bytes     = 0;
    uint64_t lookups              = 0;
    uint64_t vram_hits            = 0;
    uint64_t ram_hits             = 0;
    uint64_t disk_hits            = 0;
    uint64_t promotions           = 0;
    uint64_t evictions            = 0;
    uint64_t demotions            = 0;
    uint64_t cools                = 0;
    uint64_t hysteresis_skips     = 0;
    uint64_t swap_fences          = 0;
    uint64_t residency_generation = 0;
    uint64_t late_alloc_denials   = 0;
    uint64_t late_alloc_spills    = 0;
    uint64_t spill_bytes_reclaimed = 0;

    uint64_t total_ram_bytes() const noexcept { return ram_bytes + draft_ram_bytes; }

    double vram_hit_rate() const {
        return lookups > 0 ? static_cast<double>(vram_hits) / static_cast<double>(lookups) : 0.0;
    }
};

// Thread-safe host pinned RAM budget shared across pipeline stages and late demotions.
// Tracks expert RAM allocations against expert_limit_bytes and separately accounts for
// auxiliary pinned allocations (mapped tok_embeddings, temporary host buffers) against
// physical OS pin capacity.
class SharedRamBudget {
public:
    explicit SharedRamBudget(uint64_t expert_limit_bytes, uint64_t os_pin_cap_bytes = 0) noexcept
        : limit_bytes_(expert_limit_bytes), os_pin_cap_bytes_(os_pin_cap_bytes) {}

    uint64_t limit_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return limit_bytes_;
    }
    uint64_t os_pin_cap_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return os_pin_cap_bytes_;
    }
    uint64_t used_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return used_bytes_;
    }
    uint64_t pageable_used_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return pageable_used_bytes_;
    }
    uint64_t total_expert_used_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return used_bytes_ + pageable_used_bytes_;
    }
    uint64_t aux_pinned_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return aux_pinned_bytes_;
    }
    uint64_t peak_pinned_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return peak_pinned_bytes_;
    }
    uint64_t remaining_usable_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t total_exp = used_bytes_ + pageable_used_bytes_;
        return (limit_bytes_ > total_exp) ? (limit_bytes_ - total_exp) : 0ull;
    }
    uint64_t remaining_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t total_exp = used_bytes_ + pageable_used_bytes_;
        const uint64_t exp_rem   = (limit_bytes_ > total_exp) ? (limit_bytes_ - total_exp) : 0ull;
        if (os_pin_cap_bytes_ == 0u) return exp_rem;
        const uint64_t total_pinned = used_bytes_ + aux_pinned_bytes_;
        const uint64_t os_rem = (os_pin_cap_bytes_ > total_pinned) ? (os_pin_cap_bytes_ - total_pinned) : 0ull;
        return std::min(exp_rem, os_rem);
    }

    void tighten_limit(uint64_t expert_cap_bytes, uint64_t os_cap_bytes = 0) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (expert_cap_bytes < limit_bytes_) limit_bytes_ = expert_cap_bytes;
        if (os_cap_bytes > 0u && (os_pin_cap_bytes_ == 0u || os_cap_bytes < os_pin_cap_bytes_)) {
            os_pin_cap_bytes_ = os_cap_bytes;
        }
    }

    // Decouple usable host RAM limit from OS pin cap in place when module_backend pre-created
    // SharedRamBudget(os_pin_cap, os_pin_cap) with no explicit --ram-gb cap (#2465).
    void expand_usable_limit_for_pageable(uint64_t usable_limit_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (usable_limit_bytes > limit_bytes_) {
            limit_bytes_ = usable_limit_bytes;
        }
    }

    bool try_reserve(uint64_t bytes) noexcept {
        if (bytes == 0u) return true;
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t total_exp = used_bytes_ + pageable_used_bytes_;
        if (bytes > limit_bytes_ || total_exp > limit_bytes_ - bytes) return false;
        if (os_pin_cap_bytes_ > 0u) {
            const uint64_t total_pinned = used_bytes_ + aux_pinned_bytes_;
            if (bytes > os_pin_cap_bytes_ || total_pinned > os_pin_cap_bytes_ - bytes) return false;
        }
        used_bytes_ += bytes;
        const uint64_t cur = used_bytes_ + aux_pinned_bytes_;
        if (cur > peak_pinned_bytes_) peak_pinned_bytes_ = cur;
        return true;
    }

    void release(uint64_t bytes) noexcept {
        if (bytes == 0u) return;
        std::lock_guard<std::mutex> lk(mtx_);
        used_bytes_ = (used_bytes_ > bytes) ? (used_bytes_ - bytes) : 0ull;
    }

    // Reserve aligned pageable host RAM against usable RAM budget without consuming OS pin cap (#2465).
    bool try_reserve_pageable(uint64_t bytes) noexcept {
        if (bytes == 0u) return true;
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t total_exp = used_bytes_ + pageable_used_bytes_;
        if (bytes > limit_bytes_ || total_exp > limit_bytes_ - bytes) return false;
        pageable_used_bytes_ += bytes;
        return true;
    }

    void release_pageable(uint64_t bytes) noexcept {
        if (bytes == 0u) return;
        std::lock_guard<std::mutex> lk(mtx_);
        pageable_used_bytes_ = (pageable_used_bytes_ > bytes) ? (pageable_used_bytes_ - bytes) : 0ull;
    }

    bool try_reserve_aux_pinned(uint64_t bytes) noexcept {
        if (bytes == 0u) return true;
        std::lock_guard<std::mutex> lk(mtx_);
        if (os_pin_cap_bytes_ > 0u) {
            const uint64_t total_pinned = used_bytes_ + aux_pinned_bytes_;
            if (bytes > os_pin_cap_bytes_ || total_pinned > os_pin_cap_bytes_ - bytes) return false;
        }
        aux_pinned_bytes_ += bytes;
        const uint64_t cur = used_bytes_ + aux_pinned_bytes_;
        if (cur > peak_pinned_bytes_) peak_pinned_bytes_ = cur;
        return true;
    }

    void release_aux_pinned(uint64_t bytes) noexcept {
        if (bytes == 0u) return;
        std::lock_guard<std::mutex> lk(mtx_);
        aux_pinned_bytes_ = (aux_pinned_bytes_ > bytes) ? (aux_pinned_bytes_ - bytes) : 0ull;
    }

private:
    mutable std::mutex mtx_;
    uint64_t           limit_bytes_         = 0;
    uint64_t           os_pin_cap_bytes_    = 0;
    uint64_t           used_bytes_          = 0;
    uint64_t           pageable_used_bytes_ = 0;
    uint64_t           aux_pinned_bytes_    = 0;
    uint64_t           peak_pinned_bytes_   = 0;
};

struct ExpertSwap {
    uint32_t group       = 0;
    uint32_t hot_expert  = 0;  // currently in RAM -> promoted to VRAM
    uint32_t cold_expert = 0;  // currently in VRAM -> evicted to RAM
};

// Pure host-side placement & replacement policy (unit-testable without a GPU).
class ExpertPoolPolicy {
public:
    struct GroupSpec {
        uint32_t layer_id     = 0;
        uint32_t n_expert     = 0;
        uint64_t expert_bytes = 0;  // aligned bytes per expert across coupled tensors
        uint32_t owner_mod    = 1;  // >1: rank owns experts with (expert_id % owner_mod) == owner_rank
        uint32_t owner_rank   = 0;

        bool owns_expert(uint32_t e) const noexcept {
            return owner_mod <= 1u || (e % owner_mod) == owner_rank;
        }
    };

    // Full-model logical-to-physical mapping for NCEPROF1 profiles (built before stage splits)
    // and optional exact dimension bounds for DS4 GGUF raw packed uint32 profiles.
    struct ProfileLayerMap {
        uint32_t                               logical_layers       = 0;
        uint32_t                               physical_layers      = 0;
        uint32_t                               mtp_phys_layer       = UINT32_MAX;
        std::unordered_map<uint32_t, uint32_t> phys_to_logical;
        bool                                   allow_raw_u32        = false;
        uint32_t                               raw_u32_layers       = 0;
        uint32_t                               raw_u32_extra_layers = 0;
        uint32_t                               raw_u32_n_expert     = 0;
    };

    uint32_t add_group(const GroupSpec &spec);
    void clear();
    void set_profile_layer_map(ProfileLayerMap map) { profile_map_ = std::move(map); }
    const ProfileLayerMap &profile_layer_map() const { return profile_map_; }

    // Configure hysteresis guard:
    //   cooldown_steps: minimum step_clock ticks after a swap before either participant
    //                   can be swapped again (prevents VRAM/RAM thrashing).
    //   cool_interval:  if > 0, automatically halve recent_picks every cool_interval record_picks calls.
    void set_hysteresis(uint64_t cooldown_steps, uint64_t cool_interval = 0);
    uint64_t cooldown_steps() const { return cooldown_steps_; }
    uint64_t cool_interval() const { return cool_interval_; }

    // Plan initial placement across VRAM, RAM, and Disk budgets.
    // hot_scores: optional flat profile scores (sum of preceding group n_experts + expert)
    // or empty for deterministic index order.
    void plan(uint64_t vram_budget_bytes, uint64_t ram_budget_bytes,
              const std::vector<uint64_t> &hot_scores = {});

    // Record expert selections for a group (updates hit/miss counters & frequencies).
    void record_picks(uint32_t group, const int32_t *sel, size_t count);

    // Halve recent pick counts so shifting workloads adapt without staleness.
    void cool();

    // Propose up to max_swaps RAM->VRAM promotions for selected experts in a group
    // whose recent frequency exceeds the coldest eligible VRAM resident by at least min_lead,
    // respecting hysteresis cooldowns.
    std::vector<ExpertSwap> propose_swaps(uint32_t group, const int32_t *sel, size_t count,
                                          uint32_t max_swaps = 2, uint64_t min_lead = 2,
                                          uint64_t *hysteresis_skips_out = nullptr) const;

    // Lazy-decay hot-expert promotion policy (O(1) per-step decay = 0.90, renorm near 1e30):
    // Picks up to max_swaps (<= 2) RAM experts from sel[0..count) whose decayed heat exceeds the
    // coldest victim among the oldest 16 resident VRAM slots by at least min_heat_margin (default 2.0),
    // preferring VRAM slots unused since the last step (#1868 anti-thrash) and skipping busy/cooled slots.
    std::vector<ExpertSwap> propose_swaps_lazy_decay(uint32_t group, const int32_t *sel, size_t count,
                                                     uint32_t max_swaps = 2, double min_heat_margin = 2.0,
                                                     uint64_t *hysteresis_skips_out = nullptr,
                                                     const uint8_t *busy_mask = nullptr) const;

    double expert_heat(uint32_t g, uint32_t e) const;
    uint64_t group_step_clock(uint32_t g) const;
    double group_heat_scale(uint32_t g) const;

    // Commit a swap in the policy state (swaps tiers and slot indices, sets hysteresis cooldown,
    // bumps residency_generation).
    bool apply_swap(const ExpertSwap &sw);

    // Propose coldest VRAM-resident experts across all groups to demote to RAM until at least
    // target_bytes are covered (used by #2162 low-reserve late-alloc guard).
    std::vector<std::pair<uint32_t, uint32_t>> propose_demotions(uint64_t target_bytes) const;

    // Commit a VRAM -> RAM demotion in policy state, assigning new_ram_slot, incrementing
    // demotions & residency_generation.
    bool apply_demotion(uint32_t group, uint32_t expert, int32_t new_ram_slot);

    // Repair plan when RAM allocation stops early at allocated_ram_slots: demote any planned
    // RAM experts with slot >= allocated_ram_slots to Disk (slot = -1) and refresh stats.
    void demote_unallocated_ram_to_disk(uint32_t group, uint32_t allocated_ram_slots);

    // Commit a VRAM -> Disk demotion in policy state (when host RAM cap is full), clearing slot to -1.
    bool apply_demotion_to_disk(uint32_t group, uint32_t expert);

    // Restore a RAM- or Disk-tier expert back into VRAM at new_vram_slot (used by VisionVramLease).
    // Preserves pick history, restores cooldown_until_step, increments promotions & residency_generation.
    bool apply_promotion_to_vram(uint32_t group, uint32_t expert, int32_t new_vram_slot,
                                 uint64_t restore_cooldown_until = 0);

    // Reconcile partial host pinned-slab allocation: reassign every planned RAM entry in `group`
    // whose slot >= max_valid_ram_slots (or < 0) to Disk, clear its slot, update init_tier/init_slot,
    // recompute counts, and bump residency_generation. Returns number of experts reassigned.
    uint32_t demote_unplaced_ram_to_disk(uint32_t group, uint32_t max_valid_ram_slots);

    // Demote pin-failed ExpertTier::Ram entries (slot >= pinned_ram_slots) to ExpertTier::Disk
    // in policy & init placement during ExpertPool::finalize. Returns number demoted.
    uint32_t demote_unpinned_ram_to_disk(uint32_t group, uint32_t pinned_ram_slots);

    // Restore initial deterministic cold placement and zero all counters/frequencies.
    void reset_cold();

    // Load/save profile scores (compatible with q4-expert-profile text format).
    // Returns flat scores array indexed by group_offset[g] + e.
    std::vector<uint64_t> load_profile(const std::string &path) const;
    void save_profile(const std::string &path) const;
    // Generates a unique temporary filename (PID + monotonic counter) alongside path.
    static std::string make_unique_profile_tmp_path(const std::string &path);
    // Test seam allowing deterministic atomic-replace failure injection while using the exact same write/unlink path.
    void save_profile_with_rename(const std::string &path,
                                  const std::function<bool(const std::string &tmp, const std::string &dst)> &rename_fn) const;

    uint32_t group_count() const { return static_cast<uint32_t>(groups_.size()); }
    const GroupSpec &group(uint32_t g) const { return groups_[g].spec; }
    ExpertTier tier(uint32_t g, uint32_t e) const;
    int32_t slot(uint32_t g, uint32_t e) const;
    ExpertTier init_tier(uint32_t g, uint32_t e) const;
    int32_t init_slot(uint32_t g, uint32_t e) const;
    uint64_t recent_picks(uint32_t g, uint32_t e) const;
    uint64_t total_picks(uint32_t g, uint32_t e) const;
    uint64_t cooldown_until(uint32_t g, uint32_t e) const;
    uint64_t step_clock() const { return step_clock_; }
    uint64_t residency_generation() const { return residency_generation_; }
    bool all_vram(uint32_t g) const;
    bool all_gpu_accessible(uint32_t g) const;
    bool has_ram_experts(uint32_t g) const;
    bool owns_expert(uint32_t g, uint32_t e) const;
    uint32_t group_owned_count(uint32_t g) const { return groups_.at(g).owned_count; }
    uint32_t group_ram_count(uint32_t g) const { return groups_.at(g).ram_count; }
    const ExpertPoolStats &stats() const { return stats_; }
    void note_hysteresis_skips(uint64_t n) { stats_.hysteresis_skips += n; }

private:
    struct Entry {
        ExpertTier tier                = ExpertTier::Disk;
        ExpertTier init_tier           = ExpertTier::Disk;
        int32_t    slot                = -1;
        int32_t    init_slot           = -1;
        uint64_t   recent_picks        = 0;
        uint64_t   total_picks         = 0;
        uint64_t   last_step           = 0;
        uint64_t   last_group_step     = 0;
        double     raw_heat            = 0.0;
        uint64_t   cooldown_until_step = 0;
    };

    struct GroupState {
        GroupSpec          spec;
        std::vector<Entry> entries;
        uint32_t           owned_count = 0;
        uint32_t           vram_count  = 0;
        uint32_t           ram_count   = 0;
        uint32_t           disk_count  = 0;
        uint64_t           group_step  = 0;
        double             heat_scale  = 1.0;
    };

    void recompute_tier_stats();

    std::vector<GroupState> groups_;
    ProfileLayerMap         profile_map_{};
    ExpertPoolStats         stats_{};
    uint64_t                step_clock_           = 0;
    uint64_t                cooldown_steps_       = 4;
    uint64_t                cool_interval_        = 0;
    uint64_t                residency_generation_ = 0;
};

// GPU-backed 3-tier ExpertPool wrapping ExpertPoolPolicy + q4_dev_ops memory.
class ExpertPool {
public:
    struct TensorSpec {
        const q4::gguf_tensor *tensor        = nullptr;
        uint32_t               type          = 0;
        int32_t                n_in          = 0;
        int32_t                n_out         = 0;
        uint64_t               row_bytes     = 0;
        uint64_t               slice_bytes   = 0;
        uint64_t               aligned_bytes = 0;
        bool                   native_ok     = true;
    };

    using AllocHook               = std::function<void(uint64_t bytes, q4_mem kind)>;
    using FreeHook                = std::function<void(q4_mem kind)>;
    using DeferredReclaimFn       = maya_reclaim_cb_v1;
    using HostMemoryQueryFn       = std::function<q4::os::memory_info()>;
    using DeviceLedgerRemainingFn = std::function<uint64_t()>;

    struct RamSpillSummary {
        uint64_t total_experts              = 0;
        uint64_t ram_experts                = 0;
        uint32_t n_ram_groups               = 0;
        uint64_t est_cold_ram_bytes_per_tok = 0;
    };

    ExpertPool() = default;
    ~ExpertPool();

    ExpertPool(const ExpertPool &)            = delete;
    ExpertPool &operator=(const ExpertPool &) = delete;

    // Register a MoE layer's coupled 3-D expert tensors (1..3 tensors sharing n_expert).
    // When owner_mod > 1, this rank owns only experts with (expert_id % owner_mod) == owner_rank;
    // unowned IDs preserve global indexing while consuming zero VRAM, RAM, or Disk budget.
    // Returns the group handle.
    uint32_t register_group(uint32_t layer_id, uint32_t n_expert,
                            const std::vector<const q4::gguf_tensor *> &tensors,
                            uint32_t owner_mod = 1u, uint32_t owner_rank = 0u);

    // #2119: Configure external VRAM reserve consumers before or after finalize().
    void set_external_reserve(const ExternalVramReserve &ext);
    VramBudgetBreakdown vram_budget() const;

    // Optional explicit RAM cap in bytes (e.g. from --ram-gb; 0 = SSD/disk tier).
    void set_ram_budget_cap(uint64_t bytes);
    void clear_ram_budget_cap();

    // Optional shared host RAM budget across pipeline stages and late demotions.
    void set_shared_ram_budget(std::shared_ptr<SharedRamBudget> budget);
    std::shared_ptr<SharedRamBudget> shared_ram_budget() const;

    // Optional test seam overriding live q4::os::query_memory() for host RAM headroom checks.
    void set_host_memory_query_for_test(HostMemoryQueryFn fn);

    // Optional hook reporting remaining DeviceMemoryLedger headroom (UINT64_MAX when inactive)
    // so lazy DMA staging banks stay safely within R3 ledger budget.
    void set_device_ledger_remaining_hook(DeviceLedgerRemainingFn fn);

    // Sticky corruption quarantine latched if pointer-table creation/sync or unrecoverable unwind fails.
    bool is_quarantined() const noexcept { return is_quarantined_locked(); }
    std::string quarantine_reason() const;
    void quarantine(const std::string &reason, int32_t group = -1) noexcept;
    void assert_not_quarantined(int32_t group = -1) const;
    bool is_vision_borrow_active() const noexcept { return vision_borrow_active_.load(std::memory_order_acquire); }

    // Optional full-model logical-to-physical layer map for NCEPROF1 profile loading.
    void set_profile_layer_map(ExpertPoolPolicy::ProfileLayerMap map);

    // Configure hysteresis parameters on the underlying placement policy.
    void set_hysteresis(uint64_t cooldown_steps, uint64_t cool_interval = 0);

    // Finalize memory placement across VRAM, pinned/mapped RAM, and Disk fallback.
    // vram_budget_override == 0 computes budget automatically from device info, external reserve, and env knobs.
    // reserve_bytes: extra VRAM headroom to keep free for dense weights / KV / scratch.
    // source_file (optional): acquires an mmap_lease during cold upload and keeps a persistent
    // lease whenever RAM/Disk experts still require host mmap backing.
    // profile_is_auto: true when profile_path was auto-discovered (unusable file logs a warning
    // and falls back to default placement instead of aborting startup; explicit profiles throw).
    void finalize(q4_dev_ops &ops, int dev, const q4_launch &launch, uint64_t reserve_bytes,
                  const std::string &profile_path = {}, uint64_t vram_budget_override = 0,
                  uint64_t ram_budget_override = 0, AllocHook on_alloc = {}, FreeHook on_free = {},
                  q4::gguf_model_file *source_file = nullptr, bool profile_is_auto = false,
                  bool disable_ram_tier = false);

    // Returns a GPU-ready q4_wdesc for tensor_idx in group (with w.experts device table,
    // or contiguous w.data + w.expert_stride when 100% contiguous VRAM resident).
    const q4_wdesc &wdesc(uint32_t group, uint32_t tensor_idx) const;

    // Returns a GPU-ready q4_wdesc where ONLY permanent VRAM-tier experts have non-null entries
    // in w.experts (excluding both RAM and Disk tiers; used by Hy4 lead+helper cold-expert split).
    const q4_wdesc &wdesc_vram_only(uint32_t group, uint32_t tensor_idx) const;

    // Returns a GPU-ready q4_wdesc for ordinary CPU/GPU mixed-lane execution: includes BOTH
    // permanent VRAM-tier experts AND currently staged Disk-ring owners while excluding CPU-owned
    // RAM-tier experts (nullptr in w.experts).
    const q4_wdesc &wdesc_gpu_visible(uint32_t group, uint32_t tensor_idx) const;

    // Host-side accessors for the CPU-assisted RAM expert lane (discrete GPU hybrid execution).
    const TensorSpec &tensor_spec(uint32_t group, uint32_t tensor_idx) const;
    const uint8_t *ram_host_ptr(uint32_t group, uint32_t tensor_idx, uint32_t expert) const;
    bool is_vram_resident(uint32_t group, uint32_t expert) const;
    bool has_vram_pointers(uint32_t group, uint32_t expert) const;
    bool vram_only_tensor_present(uint32_t group, uint32_t tensor_idx, uint32_t expert) const;
    const uint8_t *expected_vram_only_ptr(uint32_t group, uint32_t tensor_idx, uint32_t expert) const;
    const uint8_t *expected_gpu_visible_ptr(uint32_t group, uint32_t tensor_idx, uint32_t expert) const;
    bool is_corrupted() const noexcept { return corrupted_.load(std::memory_order_acquire); }
    size_t deferred_alloc_count() const noexcept;
    void set_deferred_reclaim_hooks(DeferredReclaimFn on_backend_reclaimed, void *user,
                                    FreeHook on_deferred_adopted = {}) noexcept;

    // Deterministic one-shot host fault injection points for mutation-boundary regression tests.
    enum class MutationFaultPoint : uint8_t {
        None                 = 0,
        PreReserveSlotExtend = 1,
        PostMutateReclaim    = 2,
    };
    void set_test_mutation_fault_once(MutationFaultPoint pt);
    bool is_ram_resident(uint32_t group, uint32_t expert) const;
    bool is_ram_pinned(uint32_t group, uint32_t expert) const;
    bool discrete_device() const { return !integrated_; }

    // True when every expert of group is in VRAM or host_mapped RAM (zero host sync needed).
    bool all_gpu_accessible(uint32_t group) const;
    bool all_vram_resident() const;
    bool all_vram(uint32_t group) const;
    bool all_gpu_accessible_all() const;
    bool has_ram_experts(uint32_t group) const;
    bool has_ram_experts_any() const;
    bool has_disk_experts_any() const;
    bool can_dma_stage_ram() const;
    RamSpillSummary ram_spill_summary(uint32_t k_used) const;
    bool needs_source_mmap() const;
    bool is_finalized() const { return finalized_; }
    uint32_t group_n_expert(uint32_t group) const;
    uint64_t dma_stage_bank_generation() const;
    uint64_t dma_stage_hit_count() const;
    uint64_t dma_stage_miss_count() const;
    uint64_t dma_stage_bank_bytes() const;
    size_t   tracked_chunk_slots() const;
    size_t   quarantined_retained_count() const;
    uint64_t pinned_ram_bytes_allocated() const;
    uint64_t pinned_ram_bytes_peak() const;
    uint64_t pageable_ram_bytes_allocated() const;
    uint64_t usable_ram_budget_bytes() const;
    uint64_t pin_budget_bytes() const;
    // Decoupled usable host RAM budget (including aligned pageable RAM overflow beyond OS pin cap).
    static uint64_t compute_usable_ram_budget(const q4::os::memory_info &mi, bool honor_wsl2_cap = true) noexcept;

    // Pre-reserve 2-bank VRAM DMA staging pool immediately after finalize() inside runtime_headroom
    // so the first prefill never lazily allocates 128-256 MiB and triggers w31a_late expert demotions.
    bool pre_reserve_dma_stage_banks(q4_dev_ops &ops, const q4_launch &launch);

    // Monotonic generation bumped on every VRAM residency change (promotion, demotion, cold reset).
    // Wired directly into StepGraphKey::generation so captured graphs auto-invalidate.
    uint64_t residency_generation() const noexcept { return residency_gen_.load(std::memory_order_acquire); }

    // Monotonic generation bumped on structural/tier changes (finalize, demotion, vision borrow/restore,
    // cold reset, disk ring change, quarantine) but NOT on in-place VRAM<->RAM slot swaps inside an
    // already-hybrid group. Used by partial non-RAM segment graphs that exclude hybrid RAM layers.
    uint64_t structural_residency_generation() const noexcept {
        return structural_residency_gen_.load(std::memory_order_acquire);
    }

    // Number of #2166 per-device swap event fences executed on device `dev`.
    uint64_t device_swap_fences(int dev) const;

    // Ensure disk-tier experts in sel[0..count) are staged into the device/mapped ring
    // and update the group's device pointer tables. No-op when all_gpu_accessible(group).
    void prepare_disk_experts(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                              const int32_t *sel, size_t count);

    // Reserve-aware disk staging: stages all selected experts in one shot and returns true when
    // they fit within the current ring or affordable ring growth; returns false cleanly (without
    // throwing) when >= 1 ring slot fits so the caller can invoke bounded multi-wave execution via
    // run_gpu_disk_staged_masked. Throws ONLY when 0 slots can fit above the VRAM reserve floor.
    bool prepare_disk_experts_or_fit(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                     const int32_t *sel, size_t count);

    // Double-buffered async pinned H2D DMA staging of active RAM-tier experts into VRAM scratch
    // (12+ GB/s Copy Engine DMA overlapped with GPU VRAM compute, zero uncached SM PCIe reads).
    // Returns false if staging cannot be used (caller falls back to CpuRamExpertLane or mapped).
    bool run_gpu_dma_staged(
        q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
        const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
        const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch,
        bool *used_multi_bank_out = nullptr, bool allow_rebalance = true);

    // Split-aware 2-bank async PCIe H2D DMA staging: skips slots where cpu_only_mask[i] != 0
    // (evaluated concurrently on CPU by CpuRamExpertLane) while overlapping Bank 0/1 H2D copies
    // on q4_queue_copy (synchronized strictly via ops.event_record / ops.event_wait) with
    // resident VRAM GPU compute.
    bool run_gpu_dma_split(
        q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
        const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
        const uint8_t *cpu_only_mask,
        const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch,
        bool *used_multi_bank_out = nullptr, bool allow_rebalance = true,
        const int32_t *h_sel_pre = nullptr);

    // Calibrate per-expert CPU SIMD vs PCIe H2D vs GPU compute costs once during startup.
    void calibrate_pcie_split(q4_dev_ops &ops, const q4_launch &launch, CpuRamExpertLane &cpu_lane);

    // Plan which non-VRAM picks in h_sel[0..n_sel) stay on CPU (cpu_only_mask_out[i] == 1) vs
    // stream over PCIe to GPU (cpu_only_mask_out[i] == 0). Returns true when any non-VRAM expert
    // is assigned to GPU PCIe staging; always returns false on integrated UMA or repeatable mode.
    bool plan_cpu_vs_pcie_split(uint32_t group, const int32_t *h_sel, size_t n_sel, uint32_t T_rows,
                                std::vector<uint8_t> &cpu_only_mask_out) const;

    maya::policy::CpuVsPcieSplitCosts pcie_split_costs() const;
    void set_pcie_split_costs_for_test(const maya::policy::CpuVsPcieSplitCosts &costs);

    // Bounded-batch execution for groups with Disk-tier experts: processes distinct disk selections
    // in batches capped by the pre-budgeted disk_ring_slots (never growing the ring unboundedly)
    // while preserving deterministic accumulation order.
    bool run_gpu_disk_staged(
        q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
        const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
        const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch);

    // Masked bounded multi-wave disk-staging execution: skips CPU-owned RAM picks
    // (cpu_only_mask != nullptr && cpu_only_mask[i] != 0) and negative masks cleanly, passing
    // accumulate = false ONLY on wave 0 and accumulate = true on waves >= 1 so shared-expert
    // additions are never double-counted.
    bool run_gpu_disk_staged_masked(
        q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
        const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
        const uint8_t *cpu_only_mask,
        const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch);

    uint32_t disk_ring_slots(uint32_t group) const;
    uint64_t disk_ring_bytes(uint32_t group) const;
    // The staging area the layers of a card share for experts held on the drive (0 when none).
    uint64_t stage_arena_bytes() const { return stage_arena_bytes_; }
    // Tests: the RAM tier bytes the pools of this process hold that may use pageable RAM.
    static uint64_t test_pageable_ram_tier_bytes_held() noexcept;
    static void     test_add_pageable_ram_tier_bytes_held(int64_t delta) noexcept;
    uint64_t live_device_bytes() const;
    uint64_t peak_device_bytes() const;

    // Classify a selection batch under a single lock acquisition: writes cpu_lane_mask[i] = 1
    // iff sel[i] is RAM-resident with a live host RAM slot (for CpuRamExpertLane), and accumulates
    // exact tier hit counts into vram_hits_out / ram_hits_out / disk_hits_out.
    void classify_selection(uint32_t group, const int32_t *sel, size_t count,
                            uint8_t *cpu_lane_mask,
                            uint64_t &vram_hits_out, uint64_t &ram_hits_out,
                            uint64_t &disk_hits_out) const;

    // Lock-free rollup of per-step lookup hit counts (at most 3 relaxed atomic adds per call)
    // used when note_and_rebalance() / policy_.record_picks() is bypassed.
    void record_lookup_summary(uint64_t vram_hits, uint64_t ram_hits, uint64_t disk_hits) noexcept;

    // Classify sel[0..count) under a single lock and roll up its tier counts once.
    void note_selection_lookups(uint32_t group, const int32_t *sel, size_t count) noexcept;

    // Record picks and perform bounded VRAM <-> RAM promotions guarded by the #2166
    // per-device compute -> copy -> compute GPU event fence and hysteresis cooldown.
    // Returns number of swapped experts. Bumps residency_generation() when > 0.
    uint32_t note_and_rebalance(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                const int32_t *sel, size_t count, uint32_t max_swaps = 2,
                                uint64_t min_lead = 2);

    // Non-stalling 3-phase asynchronous live hot-expert promotion:
    //   Phase 1 + 2 (poll_async_swaps): commit completed D2H/H2D swaps in O(1) host pointer swap
    //     and enqueue async pointer-table flush on `launch` from pinned ring (zero host sync).
    //     When target_group != UINT32_MAX, ensures any in-flight swap on target_group is retired
    //     before layer execution reads target_group's VRAM slots.
    //   Phase 3 (note_and_queue_async_swaps): record routing picks, select <= max_swaps (<= 2)
    //     lazy-decay promotions (hot_heat >= cold_heat + min_heat_margin, oldest-16 LRU victim),
    //     and enqueue coalesced async D2H + H2D on q4_queue_copy fenced by event_record/event_wait.
    //   drain_async_swaps: complete & commit all pending async swaps (used before reset/demote/teardown).
    uint32_t poll_async_swaps(q4_dev_ops &ops, const q4_launch &launch, uint32_t target_group = UINT32_MAX);
    uint32_t note_and_queue_async_swaps(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                        const int32_t *sel, size_t count, uint32_t max_swaps = 2,
                                        double min_heat_margin = 2.0, bool record_picks_now = true);
    void drain_async_swaps(q4_dev_ops &ops, const q4_launch &launch);
    size_t in_flight_async_swaps() const;

    // #2162: Demote coldest VRAM experts to host_mapped RAM behind a #2166 per-device
    // swap event fence, freeing vacated VRAM allocations back to the device driver.
    // Returns number of demoted experts (and bytes reclaimed if bytes_reclaimed_out != nullptr).
    uint32_t demote_cold_vram_experts(q4_dev_ops &ops, const q4_launch &launch, uint64_t target_bytes,
                                      uint64_t *bytes_reclaimed_out = nullptr);

    // Standard on-demand Vision VRAM borrow & expert restore:
    // Captures the exact (group, expert) items temporarily demoted out of VRAM during GPU vision
    // encoding together with their pre-borrow tier/slot/cooldown metadata and backing location.
    struct BorrowedExpertItem {
        uint32_t   group               = 0;
        uint32_t   expert              = 0;
        ExpertTier pre_borrow_tier     = ExpertTier::Vram;
        int32_t    pre_borrow_slot     = -1;
        uint64_t   pre_cooldown_until  = 0;
        bool       was_contiguous_vram = false;
        ExpertTier parked_tier         = ExpertTier::Ram;
        int32_t    parked_ram_slot     = -1;
        int32_t    parked_ram_chunk_id = -1;
    };

    // RAII lease returned by borrow_vram_for_vision(). Must be destroyed strictly AFTER vision
    // GPU buffers are freed and strictly BEFORE ExpertPool / q4_dev_ops destruction.
    // If active on destruction (e.g. early return, cancel, or exception), automatically restores
    // borrowed experts back into VRAM with noexcept cleanup.
    struct VisionVramLease {
        ExpertPool                     *pool                = nullptr;
        q4_dev_ops                     *ops                 = nullptr;
        q4_launch                       launch{};
        std::vector<BorrowedExpertItem> items;
        uint64_t                        requested_bytes     = 0;
        uint64_t                        borrowed_bytes      = 0;
        uint32_t                        reclaimed_experts   = 0;
        uint32_t                        restored_experts    = 0;
        uint64_t                        restored_bytes          = 0;
        double                          restore_ms              = 0.0;
        uint32_t                        unrestored_disk_experts = 0;
        uint32_t                        missing_disk_ring_groups = 0;
        bool                            exact_parity_restored   = false;
        bool                            acquired_mmap_lease     = false;
        bool                            active                  = false;

        VisionVramLease() = default;
        ~VisionVramLease() noexcept;
        VisionVramLease(const VisionVramLease &)            = delete;
        VisionVramLease &operator=(const VisionVramLease &) = delete;
        VisionVramLease(VisionVramLease &&other) noexcept;
        VisionVramLease &operator=(VisionVramLease &&other) noexcept;

        explicit operator bool() const noexcept { return active && reclaimed_experts > 0u; }
        uint32_t restore();
    };

    // Maximum net VRAM bytes currently demotable from ExpertPool to RAM/Disk for on-demand vision.
    uint64_t demotable_vram_bytes() const;

    // Temporarily demotes just enough cold VRAM chunks (64 MiB slabs / contiguous groups) to free
    // at least shortfall_bytes back to the GPU driver under the #2166 swap fence.
    VisionVramLease borrow_vram_for_vision(q4_dev_ops &ops, const q4_launch &launch, uint64_t shortfall_bytes);

    // Allocates fresh VRAM chunks respecting live effective_reserve_bytes and promotes/copies
    // borrowed experts back from RAM/Disk under the #2166 swap fence, freeing temporary borrow
    // RAM buffers. Any experts that cannot fit under external VRAM contention remain safely in
    // RAM/Disk tier with zero leaks, zero dangling pointers, and accurate stats.
    uint32_t restore_vram_after_vision(q4_dev_ops &ops, const q4_launch &launch, VisionVramLease &lease);

    // #2162: Check live free VRAM headroom against the #2119 reserve floor before any
    // dynamic late VRAM allocation (KV grow, scratch expand, expert slot grow).
    // On tight reserve discrete devices, denies non-essential VRAM growth and gracefully
    // spills/demotes cold VRAM experts to RAM (CpuRamExpertLane) instead of fatal OOM.
    LateAllocDecision check_late_vram_alloc(q4_dev_ops &ops, const q4_launch &launch, uint64_t request_bytes,
                                            LateAllocKind kind, bool essential = false);

    void cool();

    // Deterministic cold reset: restores initial placement on GPU behind #2166 fence & zeroes counters.
    void reset_cold(q4_dev_ops &ops, const q4_launch &launch);

    void save_profile(const std::string &path) const;
    const ExpertPoolStats &stats() const { return policy_.stats(); }
    ExpertPoolStats stats_snapshot() const;
    // Trunk-only residency stats for groups with layer_id < n_trunk_layers.
    ExpertPoolStats trunk_stats_snapshot(uint32_t n_trunk_layers) const;
    const ExpertPoolPolicy &policy() const { return policy_; }
    void dump_placement_stats(const char *tag, bool dump_groups = false) const noexcept;

    void release() noexcept;

private:
    enum class RamStorageKind : uint8_t {
        None       = 0,
        HostMapped = 1,
        HostPinned = 2,
        Pageable   = 3,
    };

    struct AllocChunk {
        void    *ptr                    = nullptr;
        uint64_t bytes                  = 0;
        q4_mem   kind                   = q4_mem::device;
        bool     pageable               = false;
        uint32_t live_refs              = 0;
        uint64_t ram_reserved           = 0;      // bytes reserved from shared_ram_budget_ for host RAM chunks
        bool     temp_borrow            = false;  // temporary RAM backing chunk for VisionVramLease (reclaimed on restore)
        bool     ram_is_pageable_budget = false;  // true iff ram_reserved came from try_reserve_pageable()
    };

    struct RetainedUndrainedAlloc {
        void    *ptr      = nullptr;
        uint64_t bytes    = 0;
        q4_mem   kind     = q4_mem::device;
        bool     pageable = false;
    };

    struct DeferredAlloc {
        void  *ptr  = nullptr;
        q4_mem kind = q4_mem::device;
    };

    struct VramSlotAlloc {
        uint8_t *ptr      = nullptr;
        int32_t  chunk_id = -1;  // index into chunks_ if slot owns/shares a releasable VRAM chunk
    };

    struct TensorRuntime {
        TensorSpec                   spec;
        q4_wdesc                     wdesc{};
        q4_wdesc                     wdesc_vram{};
        q4_wdesc                     wdesc_gpu_visible{};
        void                        *d_ptr_table             = nullptr;  // device const uint8_t*[n_expert]
        void                        *d_vram_ptr_table        = nullptr;  // permanent VRAM-only (nullptr for RAM & Disk)
        void                        *d_gpu_visible_ptr_table = nullptr;  // VRAM + staged Disk ring (nullptr for RAM)
        uint64_t                     d_ptr_bytes             = 0;
        std::vector<const uint8_t *> h_ptrs;                 // host-accessible pointers (RAM tier) or device ptrs (VRAM/Disk)
        std::vector<const uint8_t *> d_ptrs;                 // GPU-accessible pointers uploaded to d_ptr_table
        std::vector<const uint8_t *> d_vram_ptrs;            // permanent VRAM-only pointers uploaded to d_vram_ptr_table
        std::vector<const uint8_t *> d_gpu_visible_ptrs;     // VRAM + staged Disk ring pointers uploaded to d_gpu_visible_ptr_table
        bool                         contiguous_vram = false;
        int32_t                      contig_chunk_id = -1;
    };

    struct GroupRuntime {
        uint32_t                   group_id      = 0;
        uint32_t                   layer_id      = 0;
        uint32_t                   n_expert      = 0;
        uint32_t                   owner_mod     = 1;
        uint32_t                   owner_rank    = 0;
        uint32_t                   owned_experts = 0;
        uint64_t                   expert_bytes  = 0;
        bool owns_expert(uint32_t e) const noexcept {
            return owner_mod <= 1u || (e % owner_mod) == owner_rank;
        }
        std::vector<TensorRuntime> tensors;
        // Per-slot base pointers for VRAM and RAM slabs (indexed by policy slot).
        std::vector<uint8_t *>     vram_slot_ptrs;
        std::vector<int32_t>       vram_slot_chunk;  // chunk index in chunks_ per VRAM slot
        std::vector<uint8_t *>        ram_slot_ptrs;
        std::vector<uint8_t *>        ram_slot_dev_ptrs;  // validated GPU device alias (nullptr when host-only)
        std::vector<RamStorageKind>   ram_slot_kind;
        std::vector<int32_t>          ram_slot_chunk;     // chunk index in chunks_ per RAM slot (-1 if non-reclaimable)
        uint32_t                      init_ram_slots = 0; // initial RAM slot count for reset_cold retirement
        // Disk/host-only staging ring (allocated on demand when any expert lacks a validated device ptr).
        void                      *disk_ring_ptr     = nullptr;
        uint64_t                   disk_ring_bytes   = 0;
        uint32_t                   disk_ring_slots   = 0;
        std::vector<int32_t>       disk_ring_owner;     // expert currently in ring slot, or -1
        std::vector<uint64_t>      disk_ring_slot_gen;  // generation tag of current occupant in ring slot
        std::vector<int32_t>       expert_ring_slot;    // current ring slot backing expert e, or -1
        std::vector<uint64_t>      expert_ring_gen;     // generation tag matching disk_ring_slot_gen
        uint64_t                   disk_ring_gen_seq   = 0;
        uint32_t                   disk_ring_cursor    = 0;
        bool                       disk_ring_missing   = false;
        // While the group leases the pool's staging area these hold its own small ring.
        void                      *disk_ring_own_ptr   = nullptr;
        uint64_t                   disk_ring_own_bytes = 0;
        uint32_t                   disk_ring_own_slots = 0;
        bool                       disk_ring_leased    = false;
        bool                       quarantined         = false;
    };

    void *alloc_tracked(size_t bytes, q4_mem kind);
    void *try_alloc_aux_pinned_locked(size_t bytes);
    bool free_tracked(void *&p, q4_mem kind) noexcept;
    void free_tracked_val(void *p, q4_mem kind) noexcept { (void) free_tracked(p, kind); }
    void *lease_stage_arena_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t group, uint64_t need_bytes);
    void  detach_stage_arena_holder_locked(q4_dev_ops &ops, const q4_launch &launch);
    void  account_pageable_ram_tier_locked() noexcept;
    int32_t register_chunk_locked(const AllocChunk &chunk);
    int32_t add_chunk_locked(const AllocChunk &ch) { return register_chunk_locked(ch); }
    void retain_undrained_alloc_locked(void *&p, uint64_t bytes, q4_mem kind, bool pageable) noexcept;
    void retain_undrained_chunk_locked(int32_t cid) noexcept;
    void retain_undrained_host_buf_locked(std::vector<uint8_t> &&buf) noexcept;
    void retain_undrained_ptr_buf_locked(std::vector<const uint8_t *> &&buf) noexcept;
    bool is_quarantined_locked() const noexcept {
        return dma_stage_quarantined_.load(std::memory_order_acquire) ||
               pool_quarantined_.load(std::memory_order_acquire) ||
               corrupted_.load(std::memory_order_acquire) ||
               poisoned_.load(std::memory_order_acquire);
    }
    void quarantine_all_locked() noexcept {
        dma_stage_quarantined_.store(true, std::memory_order_release);
        dma_stage_disabled_.store(true, std::memory_order_release);
        pool_quarantined_.store(true, std::memory_order_release);
        corrupted_.store(true, std::memory_order_release);
        poisoned_.store(true, std::memory_order_release);
    }
    void quarantine_locked(const std::string &reason, int32_t group = -1) noexcept;
    void ensure_not_quarantined_locked(int32_t group = -1) const;
    bool live_vram_fits_locked(q4_dev_ops &ops, uint64_t need_dev_bytes) const;
    uint64_t live_vram_headroom_locked(q4_dev_ops &ops) const;
    uint64_t live_host_ram_headroom_locked() const;
    int32_t assign_vram_slot_locked(GroupRuntime &gr, uint8_t *ptr, int32_t cid, int32_t preferred_slot = -1);
    int32_t assign_ram_slot_locked(GroupRuntime &gr, uint8_t *hp, uint8_t *dp, int32_t cid,
                                   RamStorageKind kind = RamStorageKind::HostMapped);
    uint64_t reclaim_unused_temp_ram_chunks_locked();
    std::tuple<uint8_t *, uint8_t *, int32_t> alloc_temp_ram_chunk_locked(q4_dev_ops &ops, uint64_t bytes);
    bool ensure_dma_h_sel_locked(q4_dev_ops &ops, size_t sel_bytes);
    bool ensure_disk_sel_buffers_locked(q4_dev_ops &ops, size_t sel_bytes);
    void copy_expert_from_source(q4_dev_ops &ops, const q4_launch &launch, const TensorSpec &ts,
                                 uint32_t expert, uint8_t *dst_ptr, bool dst_is_device);
    void sync_ptr_tables(q4_dev_ops &ops, const q4_launch &launch, GroupRuntime &gr, bool do_sync = true);
    void upload_and_commit_ptr_tables_locked(q4_dev_ops &ops, const q4_launch &launch, GroupRuntime &gr,
                                             const std::vector<void *> &tbls, const std::vector<void *> &vram_tbls,
                                             bool do_sync = true);
    void upload_staged_ptr_tables(q4_dev_ops &ops, const q4_launch &launch, const GroupRuntime &gr,
                                  const std::vector<std::vector<const uint8_t *>> &staged_d,
                                  const std::vector<std::vector<const uint8_t *>> &staged_vram,
                                  const std::vector<std::vector<const uint8_t *>> &staged_vis);
    bool disk_expert_staged_locked(const GroupRuntime &gr, uint32_t expert) const noexcept;
    void dump_placement_stats_locked(const char *tag, bool dump_groups) const noexcept;
    void upload_ptr_tables_from(q4_dev_ops &ops, const q4_launch &launch, GroupRuntime &gr,
                                const std::vector<std::vector<const uint8_t *>> &d_ptrs_in, bool do_sync = false);
    void detach_ring_owner_locked(GroupRuntime &gr, uint32_t e) noexcept;
    void clear_ring_slot_owner_locked(GroupRuntime &gr, uint32_t rslot) noexcept;
    void run_device_swap_fence(q4_dev_ops &ops, const q4_launch &launch,
                               const std::function<void(const q4_launch &copy_launch)> &dma_fn,
                               bool *copy_drained_out = nullptr);
    uint64_t reclaim_unused_vram_chunks_locked();
    uint64_t reclaim_unused_ram_chunks_locked() noexcept;
    uint64_t effective_bank_reserve_locked(uint64_t local_reserve) const noexcept;
    uint32_t demote_contiguous_group_to_ram_locked(q4_dev_ops &ops, const q4_launch &l_copy, uint32_t g,
                                                   uint64_t *new_vram_spent_out = nullptr,
                                                   bool *ram_unavailable_out = nullptr,
                                                   bool allow_clean_rollback = false);
    uint32_t demote_contiguous_group_to_disk_locked(q4_dev_ops &ops, const q4_launch &l_copy, uint32_t g,
                                                    uint64_t *new_vram_spent_out = nullptr);
    bool has_disk_source_locked(const GroupRuntime &gr) const;
    bool ensure_disk_source_retained_locked(const GroupRuntime &gr);
    bool ensure_group_disk_ring_locked(q4_dev_ops &ops, GroupRuntime &gr, uint32_t max_slots,
                                       uint64_t extra_dev_bytes = 0, uint64_t *allocated_bytes_out = nullptr);
    uint32_t max_affordable_ring_slots_locked(q4_dev_ops &ops, uint32_t group,
                                              bool accounting_for_old_ring) const;
    bool prepare_disk_experts_impl(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                   const int32_t *sel, size_t count, bool allow_bounded_fallback);
    uint8_t *resolve_mapped_dev_ptr_locked(q4_dev_ops &ops, uint8_t *host_ptr) const;
    struct RamSlotAllocResult {
        uint8_t       *host_ptr = nullptr;
        uint8_t       *dev_ptr  = nullptr;
        RamStorageKind kind     = RamStorageKind::None;
        int32_t        chunk_id = -1;
    };
    RamSlotAllocResult alloc_ram_slot_locked(q4_dev_ops &ops, uint64_t expert_bytes);
    void clear_vision_borrow_active_noexcept() noexcept;
    void release_locked() noexcept;
    void throw_if_poisoned() const;

    mutable std::mutex             dma_lease_mtx_;  // outer exclusive lease for staging/rebalance/demote/reset/release
    mutable std::mutex             pool_mtx_;
    q4_dev_ops                    *ops_ = nullptr;
    int                            dev_ = 0;
    AllocHook                      on_alloc_;
    FreeHook                       on_free_;
    DeferredReclaimFn              deferred_reclaim_cb_   = nullptr;
    void                          *deferred_reclaim_user_ = nullptr;
    FreeHook                       on_deferred_adopted_;
    ExpertPoolPolicy               policy_;
    std::vector<GroupRuntime>      groups_;
    std::vector<AllocChunk>        chunks_;
    std::vector<DeferredAlloc>                deferred_allocs_;
    size_t                                    live_tracked_allocs_ = 0u;
    std::vector<RetainedUndrainedAlloc>       quarantined_allocs_;
    std::vector<std::vector<uint8_t>>         quarantined_host_bufs_;
    std::vector<std::vector<const uint8_t *>> quarantined_ptr_bufs_;
    std::vector<uint8_t>           swap_tmp_;
    void                          *swap_tmp_pinned_       = nullptr;
    uint64_t                       swap_tmp_pinned_bytes_ = 0;
    // Double-buffered async pinned H2D DMA staging pool for discrete CUDA hybrid VRAM+RAM.
    static constexpr uint32_t      kDmaBanks = 2u;
    void                          *dma_stage_vram_[kDmaBanks]   = {nullptr, nullptr};
    uint64_t                       dma_stage_bank_bytes_        = 0;
    uint32_t                       dma_stage_cur_               = 0;
    int                            dma_comp_ev_[kDmaBanks]      = {-1, -1};
    int                            dma_copy_ev_[kDmaBanks]      = {-1, -1};
    int                            dma_stage_copy_ev_           = -1;
    std::atomic<bool>              dma_stage_disabled_{false};
    bool                           dma_stage_grown_             = false;
    void                          *dma_h_sel_                   = nullptr;
    uint64_t                       dma_h_sel_bytes_             = 0;
    void                          *dma_h_vram_sel_              = nullptr;
    void                          *dma_d_vram_sel_              = nullptr;
    uint64_t                       dma_vram_sel_bytes_          = 0;
    void                          *dma_h_mask_sel_[kDmaBanks]   = {nullptr, nullptr};
    void                          *dma_d_mask_sel_[kDmaBanks]   = {nullptr, nullptr};
    uint64_t                       dma_mask_sel_bytes_          = 0;
    void                          *dma_h_ptrs_[kDmaBanks]       = {nullptr, nullptr};
    void                          *dma_d_ptrs_[kDmaBanks]       = {nullptr, nullptr};
    uint64_t                       dma_ptrs_bytes_              = 0;
    struct DmaStageSlot {
        uint64_t bank_gen       = 0;
        uint32_t group          = UINT32_MAX;
        uint32_t expert         = UINT32_MAX;
        uint64_t lru            = 0;
        bool     pending        = false;
        int      verified_queue = -1;
    };
    std::vector<DmaStageSlot>      dma_stage_slots_;
    uint64_t                       dma_stage_slot_eb_           = 0;
    uint64_t                       dma_stage_lru_clock_         = 0;
    uint64_t                       dma_stage_bank_gen_          = 0;  // monotonic across release(), never reset
    std::atomic<bool>              dma_stage_quarantined_{false};
    std::atomic<bool>              pool_quarantined_{false};
    bool                           needs_cold_restore_          = false;
    bool                           vram_budget_override_used_   = false;
    uint64_t                       ram_pin_cap_                 = UINT64_MAX;
    bool                           ram_pin_exhausted_           = false;
    q4::gguf_model_file           *source_file_                 = nullptr;
    void invalidate_dma_stage_cache_locked() noexcept {
        dma_stage_slots_.clear();
        dma_stage_slot_eb_   = 0;
        dma_stage_lru_clock_ = 0;
    }
    void invalidate_access_cache_locked() noexcept {
        ++access_cache_epoch_;
    }
    void ensure_access_cache_locked() const;
    mutable uint64_t               access_cache_epoch_            = 0;
    mutable uint64_t               access_cache_built_epoch_      = UINT64_MAX;
    mutable uint64_t               access_cache_built_policy_gen_ = UINT64_MAX;
    mutable bool                   cached_all_gpu_accessible_all_ = false;
    mutable bool                   cached_can_dma_stage_ram_      = false;
    mutable std::vector<uint8_t>   cached_group_all_gpu_accessible_;
    uint32_t rebalance_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                              const int32_t *sel, size_t count, uint32_t max_swaps, uint64_t min_lead);
    bool ensure_dma_stage_vram_banks_locked(q4_dev_ops &ops, size_t min_sel_bytes, size_t min_ptr_bytes,
                                            bool pre_reserve_mode);
    bool ensure_dma_host_stage_locked(q4_dev_ops &ops, size_t need_bank_bytes);
    struct AsyncSpareSlot {
        uint8_t       *host_ptr   = nullptr;
        uint8_t       *dev_ptr    = nullptr;
        uint64_t       slot_bytes = 0;
        RamStorageKind kind       = RamStorageKind::None;
        int32_t        chunk_id   = -1;
        bool           in_use     = false;
    };
    struct AsyncSwapItem {
        ExpertSwap     sw{};
        int32_t        hot_ram_slot   = -1;
        int32_t        cold_vram_slot = -1;
        int32_t        spare_idx      = -1;
        int32_t        bounce_idx     = -1;  // pinned H2D bounce slot when hot_kind == Pageable
        uint8_t       *vram_ptr       = nullptr;
        uint8_t       *hot_ram_ptr    = nullptr;
        uint8_t       *hot_ram_dev    = nullptr;
        RamStorageKind hot_kind       = RamStorageKind::None;
        int32_t        hot_ram_chunk  = -1;
    };
    struct AsyncSwapFlight {
        uint32_t                   group   = UINT32_MAX;
        int                        ev_done = -1;
        std::vector<AsyncSwapItem> items;
    };
    struct AsyncPtrTableRingSlot {
        void *h_ptr   = nullptr;
        int   ev_used = -1;
    };
    static constexpr uint32_t kAsyncSpareSlots = 6u;
    static constexpr uint32_t kAsyncTblRing    = 32u;
    bool ensure_async_swap_resources_locked(q4_dev_ops &ops, uint64_t expert_bytes, size_t max_tbl_bytes);
    uint32_t commit_async_flight_locked(q4_dev_ops &ops, const q4_launch &launch, AsyncSwapFlight &flight);
    uint32_t poll_async_swaps_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t target_group,
                                     bool wait_target);
    uint32_t queue_async_swaps_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                      const int32_t *sel, size_t count, uint32_t max_swaps,
                                      double min_heat_margin, bool record_picks_now);
    void drain_async_swaps_locked(q4_dev_ops &ops, const q4_launch &launch);
    void *dma_host_stage_[kDmaBanks] = {nullptr, nullptr};
    uint64_t dma_host_stage_bytes_   = 0;
    std::vector<AsyncSpareSlot>        async_spare_slots_;
    uint64_t                           async_spare_eb_      = 0;
    std::vector<AsyncPtrTableRingSlot> async_tbl_ring_;
    uint64_t                           async_tbl_slot_bytes_ = 0;
    uint32_t                           async_tbl_cursor_     = 0;
    std::vector<AsyncSwapFlight>       async_flights_;
    uint64_t                       dma_lru_calls_               = 0;
    uint64_t                       dma_stage_hits_              = 0;
    uint64_t                       dma_stage_misses_            = 0;
    ExternalVramReserve            ext_reserve_{};
    VramBudgetBreakdown            vram_budget_{};
    std::unordered_map<int, uint64_t> per_device_fences_;
    std::atomic<uint64_t>          residency_gen_{0};
    std::atomic<uint64_t>          structural_residency_gen_{0};
    std::atomic<uint64_t>          extra_vram_hits_{0};
    std::atomic<uint64_t>          extra_ram_hits_{0};
    std::atomic<uint64_t>          extra_disk_hits_{0};
    std::atomic<bool>              corrupted_{false};
    uint64_t                       total_swap_fences_     = 0;
    uint64_t                       late_alloc_denials_    = 0;
    uint64_t                       late_alloc_spills_     = 0;
    uint64_t                       spill_bytes_reclaimed_ = 0;
    uint64_t                       pinned_ram_bytes_       = 0;
    uint64_t                       pinned_ram_peak_bytes_  = 0;
    uint64_t                       pageable_ram_bytes_     = 0;
    uint64_t                       usable_ram_budget_bytes_ = 0;
    uint64_t                       pin_budget_bytes_       = 0;
    bool                           finalized_             = false;
    bool                           integrated_            = false;
    bool                           allow_pageable_ram_    = false;
    bool                           is_win_hip_discrete_   = false;
    MutationFaultPoint             test_mutation_fault_   = MutationFaultPoint::None;
    bool                           has_ram_cap_           = false;
    uint64_t                       ram_cap_bytes_         = 0;
    std::shared_ptr<SharedRamBudget> shared_ram_budget_;
    std::unordered_map<void *, uint64_t> aux_pinned_reserved_;
    std::unordered_map<void *, uint64_t> device_alloc_sizes_;
    std::atomic<uint64_t>          live_device_bytes_{0};
    std::atomic<uint64_t>          peak_device_bytes_{0};
    std::atomic<bool>              poisoned_{false};
    q4::gguf_model_file::mmap_lease persistent_mmap_lease_;
    HostMemoryQueryFn              host_mem_query_;
    DeviceLedgerRemainingFn        device_ledger_remaining_fn_;
    void                          *stage_arena_ptr_           = nullptr;
    uint64_t                       stage_arena_bytes_         = 0;
    uint64_t                       stage_arena_planned_bytes_ = 0;
    int32_t                        stage_arena_holder_        = -1;
    uint64_t                       pageable_ram_tier_counted_ = 0;
    std::string                    quarantine_reason_;
    std::atomic<bool>              vision_borrow_active_{false};
    maya::policy::CpuVsPcieSplitCosts pcie_split_costs_{};
};

}  // namespace maya::exec
