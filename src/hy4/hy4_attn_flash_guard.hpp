#pragma once

#include <cstdint>

namespace hy4 {

// k::attn_flash reads and writes floats. The FP16 and FP8 prompt pipelines
// keep qcat and o in half precision for the whole chunk, even when an early
// sub-batch can still attend to every key.
struct AttnFlashFlags {
    bool fl_on;
    bool fl_dense;
    bool fl_swa;
};

constexpr AttnFlashFlags attn_prompt_flash_flags(bool prompt_path, bool wrapped, bool flash_enabled,
                                                 bool attn_fp8_ok, bool attn_f16_ok, int heads,
                                                 int kv_fmt, bool flash_4bit_ok, bool swa_flash_force) {
    const bool base = prompt_path && !wrapped && flash_enabled && !attn_fp8_ok && !attn_f16_ok;
    const bool aligned = heads % 32 == 0;
    const bool dense = base && (kv_fmt < 2 || (aligned && flash_4bit_ok));
    return {dense && aligned, dense, dense && (heads >= 16 || swa_flash_force)};
}

// A chunk [p0, p0 + T) crosses the first position that needs indexed picks.
constexpr bool attn_chunk_straddles_ix_top(std::int64_t p0, int T, int kp, int top) {
    if (p0 < 0 || T <= 0 || kp <= 0 || top < 0) return false;
    const auto boundary = (std::int64_t{top} + 1) * kp;
    return p0 < boundary && T > boundary - p0;
}

}  // namespace hy4
