#pragma once

#include <cstdint>

namespace hy4 {

// Prompt-path flash-attention dispatch flags.
// k::attn_flash() reads float* qcat and writes float* o, so every flash path
// must be gated off whenever the chunk entered the end-to-end FP16
// (attn_f16_ok) or FP8 (attn_fp8_ok) attention pipeline, where qcat/o hold
// uint16_t half values.
struct AttnFlashFlags {
    bool fl_on;
    bool fl_dense;
    bool fl_swa;
};

inline AttnFlashFlags attn_prompt_flash_flags(bool prompt_path, bool wrapped, bool flash_enabled,
                                              bool attn_fp8_ok, bool attn_f16_ok, int heads,
                                              int kv_fmt, bool flash_4bit_ok, bool swa_flash_force) {
    const bool base = prompt_path && !wrapped && flash_enabled && !attn_fp8_ok && !attn_f16_ok;
    const bool kv_ok_32 = kv_fmt < 2 || flash_4bit_ok;
    const bool kv_ok_any = kv_fmt < 2 || ((heads % 32 == 0) && flash_4bit_ok);
    return {
        base && (heads % 32 == 0) && kv_ok_32,
        base && kv_ok_any,
        base && kv_ok_any && (heads >= 16 || swa_flash_force),
    };
}

// True when an indexed-attention prompt chunk [p0, p0 + T) straddles the dense
// top-k pool boundary (top pools of size kp): early sub-batches still have
// all == true while the full chunk exceeds top pools, which disables
// fl_ix_check on H % 32 != 0 (e.g. TP4 H=8 or TP2 H=16) and enables
// attn_f16_ok while the per-sub-batch loop still sees all == true.
inline bool attn_chunk_straddles_ix_top(std::int64_t p0, int T, int kp, int top) {
    if (T <= 0 || kp <= 0 || top < 0) return false;
    return (p0 / kp) <= top && ((p0 + T - 1) / kp) > top;
}

}  // namespace hy4
