// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cpu_schedule_policy.h - Shared CPU worker-count default (#1957) and
// deterministic cache-off repeatable scheduling / reduction policy (#2073).
#pragma once

#include <cstdint>
#include <vector>

namespace q4 {
namespace cpu {

// #1957: Input parameters for selecting the default CPU worker count.
struct WorkerDefaultInput {
    int physical_cores   = 1;
    int logical_cpus     = 1;
    int explicit_threads = 0;  // >0: explicit CLI --cpu-threads / --threads
    int env_threads      = 0;  // >0: explicit env override (MAYA_CPU_THREADS)
    int calibrated       = 0;  // >0: measured calibration thread count
};

// Pure policy resolver for #1957:
//   1. Explicit CLI threads win (clamped >= 1).
//   2. Explicit env override wins (clamped >= 1).
//   3. Calibrated thread count wins (if > 0).
//   4. Default picks physical cores (never logical hyperthreads). When
//      physical_cores <= 8, keeps all physical cores active without HT
//      oversubscription or unnecessary core subtraction.
int select_default_worker_threads(const WorkerDefaultInput & in) noexcept;

// Hybrid-lane / background CPU expert worker policy (#1957):
//   - Honors explicit_threads then env_threads (clamped to [1, max_cap]).
//   - When physical_cores <= 8, selects exact physical_cores (clamped to [1, max_cap]),
//     avoiding hyperthread oversubscription (e.g. 4c/8t -> 4, 6c/12t -> 6, 8c/16t -> 8).
//   - When physical_cores > 8, bounds cleanly to min(physical_cores, max_cap).
int select_hybrid_worker_threads(int physical_cores, int logical_cpus, int explicit_threads, int env_threads,
                                 int max_cap = 16) noexcept;

// Live host resolvers reading q4::physical_core_count() and environment overrides.
int resolve_default_worker_threads(int explicit_threads = 0, int calibrated_threads = 0) noexcept;
int resolve_hybrid_worker_threads(int explicit_threads = 0, int max_cap = 16) noexcept;

// #2073: Repeatable cache-off CPU execution order.
// Active when set programmatically via set_cpu_repeatable_mode(true) or when
// MAYA_CPU_REPEATABLE=1 (or MAYA_CPU_CACHE_OFF=1) is set in the environment.
bool cpu_repeatable_mode_enabled() noexcept;
void set_cpu_repeatable_mode(bool enabled) noexcept;

class ScopedCpuRepeatableMode {
  public:
    explicit ScopedCpuRepeatableMode(bool enabled) noexcept;
    ~ScopedCpuRepeatableMode() noexcept;
    ScopedCpuRepeatableMode(const ScopedCpuRepeatableMode &)             = delete;
    ScopedCpuRepeatableMode & operator=(const ScopedCpuRepeatableMode &) = delete;

  private:
    int prev_state_ = -1;
};

// Canonical half-open work chunk [begin, end), independent of thread count.
struct ChunkRange {
    int64_t begin = 0;
    int64_t end   = 0;
};

// Partitions [0, total_items) into canonical fixed-size chunks independent of pool size.
std::vector<ChunkRange> deterministic_chunk_ranges(int64_t total_items, int64_t chunk_size);

// Canonical deterministic FP32 reduction (8-way pairwise matching k_reduce8),
// strictly independent of worker count or scheduling order.
float deterministic_reduce_f32(const float * values, int64_t n) noexcept;

}  // namespace cpu
}  // namespace q4
