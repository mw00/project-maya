// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include "q4a_ds4.h"

#include <cstdint>

struct q4_engram_offsets {
    uint64_t out_floats;
    uint64_t raw_bytes;
};

inline constexpr q4_engram_offsets q4_engram_row_offsets(int32_t base_row, int32_t width, int32_t mode) {
    // Both dimensions are nonnegative int32_t. Widen before multiplying:
    // even the MXFP8 byte offset is below 2^62 * 33/32, hence fits in uint64_t.
    const uint64_t base = static_cast<uint64_t>(base_row);
    const uint64_t w    = static_cast<uint64_t>(width);
    return {base * w, mode == 1 ? base * static_cast<uint64_t>(width / 32) * 33u : 0u};
}

template <class Launch>
inline void q4_for_each_engram_chunk(const q4a_ds4 & a, Launch launch) {
    constexpr int32_t max_y = 65535;
    if (a.T <= max_y) {
        if (a.T > 0) launch(a);
        return;
    }

    // Each blockIdx.y starts at zero again. Rebase all row-indexed buffers
    // from the original descriptor, leaving the caller's pointers untouched.
    for (int32_t base_row = 0; base_row < a.T;) {
        const int32_t remaining  = a.T - base_row;
        const int32_t chunk_rows = remaining < max_y ? remaining : max_y;
        const auto    offsets    = q4_engram_row_offsets(base_row, a.E, a.mode);
        q4a_ds4       part       = a;
        part.T                   = chunk_rows;
        part.out                += offsets.out_floats;
        if (part.x) part.x += base_row;
        if (part.raw_u8 && part.mode == 1) part.raw_u8 += offsets.raw_bytes;
        launch(part);
        base_row += chunk_rows;
    }
}
