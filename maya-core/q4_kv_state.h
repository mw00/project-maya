// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "q4_kv_config.h"
#include "q4_kvarn.h"

#include <algorithm>

namespace q4 {

// The open group has no valid packed bytes until all 128 cells are committed.
inline uint64_t kv_plane_bytes(int64_t n, uint32_t heads, uint32_t channels, int bits, uint64_t row_bytes) {
    return bits ? uint64_t(n / 128) * heads * (channels / 128) * kvarn::tile_bytes(bits)
                : uint64_t(n) * heads * row_bytes;
}

inline int64_t kv_saved_first(const kv_config & cfg, int64_t n) {
    const int64_t sealed = kvarn_bits(cfg.k) ? n - n % 128 : n;
    return std::max<int64_t>(0, sealed - cfg.tail);
}

// Emit chronological runs, independent of the physical wrap point.
template<class Visit>
void kv_ring_ranges(int64_t first, int64_t n, uint32_t cells, Visit visit) {
    while (first < n) {
        const uint32_t start = uint32_t(first) & (cells - 1);
        const int64_t count = std::min<int64_t>(n - first, cells - start);
        visit(start, count);
        first += count;
    }
}

} // namespace q4
