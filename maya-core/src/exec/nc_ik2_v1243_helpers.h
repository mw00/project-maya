// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// nc_ik2_v1243_helpers.h - Standalone v1.2.43 NemoChonk (Mistral 5 Nano) & Inkling 2 Mini (ik2)
// host helpers and policies (Track 3B):
//   - NemoChonk MAYA_NC_LOOKUP_JSON JSON-escaped tool-call string prompt lookup (efe03544)
//   - NemoChonk MAYA_NC_THINK_OFF=1 (#1989) & preserve_thinking / clear_thinking (#1993)
//   - NemoChonk #2235 streamed tool-call empty {} arguments sanitizer
//   - NemoChonk MAYA_NC_RESERVE_COVERS_EXTERNAL external VRAM reserve accounting (f16c900e)
//   - NemoChonk MSVC-safe CPU MXFP4 next-band prefetch helper (f52dc2e4 / 235a8593)
//   - ik2 IK2_CAPE_POOL & IK2_CASE_SKIP dispatch eligibility & env parsers (fa27b5d7 / c5cbaff2)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace maya::v1243 {

// ---- NemoChonk CPU MXFP4 next-band prefetch (f52dc2e4 + 235a8593 MSVC guard) ----------------------
inline void nc_prefetch_t2(const void *ptr) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(reinterpret_cast<const char *>(ptr), _MM_HINT_T2);
#else
    (void) ptr;
#endif
}

inline void nc_prefetch_band(const uint8_t *base, size_t bytes, size_t stride = 128u) {
    if (base == nullptr || stride == 0u) return;
    for (size_t off = 0; off < bytes; off += stride) {
        nc_prefetch_t2(base + off);
    }
}

// ---- NemoChonk MAYA_NC_LOOKUP_JSON (efe03544) -----------------------------------------------------
// Unescapes a JSON string fragment (supporting \n, \r, \t, \", \\, \/) into plain text, and
// re-escapes a plain-text continuation back into JSON string form for prompt-lookup drafting.
std::string nc_json_unescape_fragment(const std::string &escaped, bool *trailing_backslash = nullptr);
std::string nc_json_escape_continuation(const std::string &plain);

// Given conversation plain text `context_text` and the current escaped JSON string tail `json_tail`
// (text emitted after an opening '"' inside a tool call's [ARGS] payload), finds the longest suffix
// match (>= min_match_chars) in `context_text` and returns the JSON-escaped continuation of up to
// `max_plain_chars` plain characters (empty string if no match).
std::string nc_lookup_json_propose(const std::string &context_text,
                                   const std::string &json_tail,
                                   size_t min_match_chars = 12u,
                                   size_t max_plain_chars = 64u);

// ---- NemoChonk #1989 MAYA_NC_THINK_OFF & #1993 preserve_thinking / clear_thinking -----------------
struct NcThinkingConfig {
    bool think_off         = false;  // MAYA_NC_THINK_OFF=1 or explicit request think=false
    bool preserve_thinking = false;  // keep prior-turn <think> blocks in history
    bool clear_thinking    = false;  // strip prior-turn <think> blocks from history
};
NcThinkingConfig nc_resolve_thinking_config(bool req_think_off,
                                            bool req_preserve_thinking,
                                            bool req_clear_thinking,
                                            bool env_think_off);

// Strips <think>...</think> spans from prior assistant history when clear_thinking is active.
std::string nc_strip_thinking_blocks(const std::string &text);

// ---- NemoChonk #2235 streamed tool-call {} arguments sanitizer ------------------------------------
// Ensures an empty/whitespace streamed tool-call argument payload becomes "{}" instead of
// being dropped or malformed, while preserving non-empty JSON argument payloads untouched.
std::string nc_sanitize_tool_call_args(const std::string &raw_args);

// ---- NemoChonk f16c900e MAYA_NC_RESERVE_COVERS_EXTERNAL -------------------------------------------
// Computes the effective additional reserve to hold on a GPU when external processes already
// occupy `external_used_bytes`. When `covers_external` is true, external VRAM counts inside
// `reserve_bytes` (so effective additional reserve = reserve_bytes > external_used ? diff : 0).
uint64_t nc_effective_reserve_bytes(uint64_t reserve_bytes, uint64_t external_used_bytes, bool covers_external);

// Parses a comma-separated GPU flag list like "1,0,1" into per-GPU booleans.
std::vector<bool> nc_parse_gpu_flag_list(const std::string &csv, size_t n_gpus);

// ---- ik2 IK2_CAPE_POOL (fa27b5d7), IK2_CASE_SKIP (c5cbaff2), and MAYA_IK2_PROFIMOE policies -------
bool ik2_allow_cape_pool(int pool_size, int T, int E, int K,
                         bool all_logits, bool is_multi_gpu, bool is_recording);
int  ik2_clamp_case_skip(int requested_skip, int K);
// Parses MAYA_IK2_PROFIMOE env string: "1" -> drop 2 of 8 (paper default), "2".."4" -> drop count, else 0.
int  ik2_parse_profimoe_drop(const char *val);
int  ik2_resolve_profimoe_drop(int drop_count, int K);
bool ik2_allow_profimoe(int drop_count, int case_skip, int T, int E, int K, bool repeatable);

}  // namespace maya::v1243
