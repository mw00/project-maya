// The indexer's exchange sends historical pool IDs, never positions or the local tail.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace hy4 {

// max_ctx is rounded up to a pool boundary at load. At position p the largest
// selectable ID is p / pool - 1, so 65,536 pools need at most ID 65,534.
// Count pools, not the extra row in the score stride. Multiply in 64 bits.
constexpr bool ix_split_fits(int64_t max_ctx, int pool) {
    return pool > 0 && max_ctx > 0 && max_ctx <= int64_t{65536} * pool;
}

// Keep the existing backend default below the boundary. Opt in to the 65,536th pool.
inline bool ix_split_enabled(const char* env, bool backend_default, int64_t ctx, int pool) {
    if (ctx == int64_t{65536} * pool) return env && std::strcmp(env, "1") == 0;
    return env ? std::atoi(env) != 0 : backend_default;
}

}  // namespace hy4
