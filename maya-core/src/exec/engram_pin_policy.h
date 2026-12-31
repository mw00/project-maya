// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// engram_pin_policy.h - #1931 MAYA_DS4_ENGRAM_PIN_THREADS policy & parallel
// Engram table prefaulting / cache warming bounded cleanly to physical cores.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::side {
class Reader;
}

namespace maya::exec {

struct EngramPinPolicy {
    int  requested_threads = -1;  // -1 = unset/auto, 0 = disabled, >= 1 = requested N
    int  effective_threads = 0;   // resolved worker count in [0, min(physical_cores, max_cap)]
    bool enabled           = false;
};

struct EngramPrefaultStats {
    size_t   bytes_touched = 0;
    size_t   pages_touched = 0;
    uint64_t rows_warmed   = 0;
    int      threads_used  = 0;
    uint64_t checksum      = 0;
};

// Parses MAYA_DS4_ENGRAM_PIN_THREADS value:
//   - nullptr / empty -> -1 (unset)
//   - "0" / "off" / "false" / "no" -> 0 (disabled)
//   - "auto" -> -2 (auto-bounded to physical cores)
//   - positive integer N -> N
//   - negative or invalid -> 0 (fail-closed)
int parse_engram_pin_threads_value(const char * val) noexcept;

// Resolves MAYA_DS4_ENGRAM_PIN_THREADS bounded cleanly to physical_cores and max_cap.
// When unset (nullptr/empty) or "0", pinning/prefaulting stays disabled (effective_threads = 0)
// so DS4's zero-RAM O_DIRECT default is preserved unless explicitly requested.
EngramPinPolicy resolve_engram_pin_policy(const char * env_val, int physical_cores, int max_cap = 32) noexcept;

// Reads MAYA_DS4_ENGRAM_PIN_THREADS from the environment and bounds by q4::physical_core_count().
EngramPinPolicy resolve_engram_pin_policy_from_env(int max_cap = 32) noexcept;

// Prefaults (page-touches) [data, data + bytes) across up to n_threads workers in deterministic
// contiguous page ranges. Returns exact bytes/pages touched and a thread-count-independent checksum.
EngramPrefaultStats prefault_engram_bytes(const uint8_t * data, size_t bytes, int n_threads,
                                          size_t page_bytes = 4096u);

// Warms up to min(reader.table().rows, reader.capacity(), max_rows) rows of a bounded-LRU
// maya::side::Reader using n_threads workers (no-op when n_threads <= 0 or reader.capacity() == 0).
EngramPrefaultStats prefault_engram_reader(maya::side::Reader & reader, int n_threads, uint64_t max_rows = 0);

}  // namespace maya::exec
