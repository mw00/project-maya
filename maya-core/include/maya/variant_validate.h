// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "gguf_view.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace maya::variant {

inline constexpr const char *kV1245ReleaseUrl =
    "https://github.com/mw00/MayaEngine/releases/tag/v1.2.45";

inline std::string to_lower_ascii(std::string s) {
    for (char &c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

inline bool starts_with(const std::string &s, const char *p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(0, n, p) == 0;
}

// Unified Qwen4 vs retired Qwen3.8/Qwen3.5 signal classifier shared across
// inspect.cpp and q4_model.cpp (P0-03). Never accepts bare "<|im_start|>" or trunk count alone.
inline bool classify_qwen4_signal(const std::string &tok_pre,
                                  const std::string &chat_template,
                                  const std::string &general_name,
                                  bool &retired_out,
                                  std::string &reason_out) {
    retired_out = false;
    reason_out.clear();
    const std::string pre_low  = to_lower_ascii(tok_pre);
    const std::string name_low = to_lower_ascii(general_name);
    if (pre_low == "qwen35" || pre_low == "qwen3_5" || pre_low == "qwen38") {
        retired_out = true;
        reason_out = "tokenizer.ggml.pre=" + tok_pre;
        return false;
    }
    if (name_low.find("qwen3.8") != std::string::npos || name_low.find("qwen38") != std::string::npos ||
        name_low.find("qwen3.5") != std::string::npos || name_low.find("qwen35") != std::string::npos) {
        retired_out = true;
        reason_out = "general.name=" + general_name;
        return false;
    }
    const bool positive =
        (pre_low == "qwen4") ||
        (chat_template.find("<think></think>") != std::string::npos) ||
        (chat_template.find("<|im_start|>tool") != std::string::npos) ||
        (chat_template.find("enable_thinking") != std::string::npos);
    if (!positive) {
        retired_out = true;
        reason_out = "missing positive Qwen4 tokenizer or chat_template signal";
        return false;
    }
    return true;
}

// Uses strict integer-only meta_int_array when the host view provides it (R3-P1-02 / P0-03),
// falling back to meta_array ONLY on older v1 hosts whose struct_size precedes meta_int_array.
inline int view_meta_int_array(const maya_gguf_view &g, const char *key, uint64_t *out, uint32_t cap, uint32_t *count) {
    if (g.struct_size >= offsetof(maya_gguf_view, meta_int_array) + sizeof(g.meta_int_array) &&
        g.meta_int_array != nullptr) {
        return g.meta_int_array(g.context, key, out, cap, count);
    }
    return g.meta_array ? g.meta_array(g.context, key, out, cap, count) : -1;
}

// Strict typed unsigned 32-bit key reader over maya_gguf_view.
// Distinguishes absent (rc == 0) from unreadable / wrong type / boolean / out-of-range / inconsistent array (returns false).
// When exact_len_a > 0, uniform arrays MUST have length == exact_len_a OR (exact_len_b > 0 && length == exact_len_b).
inline bool read_strict_u32_key(const maya_gguf_view &g,
                                const std::string &key,
                                bool allow_uniform_array,
                                uint32_t &out_val,
                                bool &present_out,
                                std::string &err_out,
                                uint32_t exact_len_a = 0,
                                uint32_t exact_len_b = 0) {
    present_out = false;
    if (!g.meta_u64) return true;
    uint64_t scalar = 0;
    const int rc = g.meta_u64(g.context, key.c_str(), &scalar);
    if (rc == 1) {
        if (scalar > std::numeric_limits<uint32_t>::max()) {
            err_out = "metadata key '" + key + "' value out of uint32 range";
            return false;
        }
        out_val = static_cast<uint32_t>(scalar);
        present_out = true;
        return true;
    }
    if (rc == 0) {
        return true;
    }
    // rc < 0: key exists with a non-scalar, boolean, negative, or non-integer type.
    {
        uint32_t cnt = 0;
        const int arc = view_meta_int_array(g, key.c_str(), nullptr, 0, &cnt);
        if (arc == 1) {
            if (!allow_uniform_array) {
                err_out = "metadata key '" + key + "' must be a non-negative integer scalar (array not permitted)";
                return false;
            }
            if (cnt == 0) {
                err_out = "metadata array key '" + key + "' is empty";
                return false;
            }
            if (exact_len_a > 0) {
                const bool ok_len = (cnt == exact_len_a) || (exact_len_b > 0 && cnt == exact_len_b);
                if (!ok_len) {
                    err_out = "metadata array key '" + key + "' length " + std::to_string(cnt) +
                              " must equal " + std::to_string(exact_len_a) +
                              (exact_len_b > 0 && exact_len_b != exact_len_a ? (" or " + std::to_string(exact_len_b)) : "");
                    return false;
                }
            }
            std::vector<uint64_t> vals(cnt, 0);
            uint32_t got = 0;
            if (view_meta_int_array(g, key.c_str(), vals.data(), cnt, &got) != 1 || got != cnt) {
                err_out = "metadata array key '" + key + "' could not be read cleanly";
                return false;
            }
            if (vals[0] > std::numeric_limits<uint32_t>::max()) {
                err_out = "metadata array key '" + key + "' element 0 out of uint32 range";
                return false;
            }
            for (uint32_t i = 1; i < cnt; ++i) {
                if (vals[i] > std::numeric_limits<uint32_t>::max()) {
                    err_out = "metadata array key '" + key + "' element " + std::to_string(i) + " out of uint32 range";
                    return false;
                }
                if (vals[i] != vals[0]) {
                    err_out = "metadata array key '" + key + "' has inconsistent element " + std::to_string(i) +
                              " (" + std::to_string(vals[i]) + " vs " + std::to_string(vals[0]) + ")";
                    return false;
                }
            }
            out_val = static_cast<uint32_t>(vals[0]);
            present_out = true;
            return true;
        }
    }
    err_out = "metadata key '" + key + "' is unreadable, boolean, negative, or has invalid type";
    return false;
}

// Reads all aliases across all prefixes and suffixes; rejects ANY unreadable alias or value contradiction.
inline bool read_strict_aliased_u32(const maya_gguf_view &g,
                                    const std::vector<std::string> &prefixes,
                                    const std::vector<std::string> &suffixes,
                                    const char *field_name,
                                    bool allow_uniform_array,
                                    uint32_t &out_val,
                                    bool &found_out,
                                    std::string &err_out,
                                    uint32_t exact_len_a = 0,
                                    uint32_t exact_len_b = 0) {
    found_out = false;
    for (const auto &pfx : prefixes) {
        if (pfx.empty()) continue;
        for (const auto &suf : suffixes) {
            uint32_t cand = 0;
            bool present = false;
            if (!read_strict_u32_key(g, pfx + "." + suf, allow_uniform_array, cand, present, err_out,
                                     exact_len_a, exact_len_b)) {
                return false;
            }
            if (present) {
                if (found_out && cand != out_val) {
                    err_out = std::string("contradictory ") + field_name + " metadata (" +
                              std::to_string(out_val) + " vs " + std::to_string(cand) + ")";
                    return false;
                }
                out_val = cand;
                found_out = true;
            }
        }
    }
    return true;
}

// Reads a u32 array or scalar across prefixes, rejecting unreadable, boolean, or conflicting aliases.
inline bool read_strict_aliased_u32_array(const maya_gguf_view &g,
                                          const std::vector<std::string> &prefixes,
                                          const std::string &suffix,
                                          const char *field_name,
                                          std::vector<uint32_t> &out_arr,
                                          bool &found_out,
                                          bool &was_scalar_out,
                                          std::string &err_out) {
    out_arr.clear();
    found_out = false;
    was_scalar_out = false;
    for (const auto &pfx : prefixes) {
        if (pfx.empty()) continue;
        const std::string key = pfx + "." + suffix;
        if (!g.meta_u64 && !g.meta_array) continue;

        bool got_this = false;
        bool this_scalar = false;
        std::vector<uint32_t> cand;

        uint64_t scalar = 0;
        const int src = g.meta_u64 ? g.meta_u64(g.context, key.c_str(), &scalar) : 0;
        if (src == 1) {
            if (scalar > std::numeric_limits<uint32_t>::max()) {
                err_out = "metadata key '" + key + "' out of uint32 range";
                return false;
            }
            cand.push_back(static_cast<uint32_t>(scalar));
            got_this = true;
            this_scalar = true;
        } else if (src < 0) {
            uint32_t cnt = 0;
            const int arc = view_meta_int_array(g, key.c_str(), nullptr, 0, &cnt);
            if (arc != 1 || cnt == 0) {
                err_out = "metadata key '" + key + "' is unreadable, boolean, empty, or invalid type";
                return false;
            }
            std::vector<uint64_t> tmp(cnt, 0);
            uint32_t got = 0;
            if (view_meta_int_array(g, key.c_str(), tmp.data(), cnt, &got) != 1 || got != cnt) {
                err_out = "metadata array key '" + key + "' failed read";
                return false;
            }
            cand.reserve(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                if (tmp[i] > std::numeric_limits<uint32_t>::max()) {
                    err_out = "metadata array key '" + key + "' element " + std::to_string(i) + " out of uint32 range";
                    return false;
                }
                cand.push_back(static_cast<uint32_t>(tmp[i]));
            }
            got_this = true;
            this_scalar = false;
        }

        if (got_this) {
            if (found_out) {
                if (this_scalar != was_scalar_out || cand != out_arr) {
                    err_out = std::string("contradictory ") + field_name + " metadata across prefixes";
                    return false;
                }
            } else {
                out_arr = std::move(cand);
                was_scalar_out = this_scalar;
                found_out = true;
            }
        }
    }
    return true;
}

inline bool view_has_any_key(const maya_gguf_view &g, const std::string &key) {
    if (g.meta_u64) {
        uint64_t v = 0;
        if (g.meta_u64(g.context, key.c_str(), &v) != 0) return true;
    }
    if (g.meta_f32) {
        float v = 0.0f;
        if (g.meta_f32(g.context, key.c_str(), &v) != 0) return true;
    }
    if (g.meta_str) {
        const char *s = nullptr;
        uint32_t len = 0;
        if (g.meta_str(g.context, key.c_str(), &s, &len) != 0) return true;
    }
    if (g.meta_array) {
        uint32_t cnt = 0;
        if (g.meta_array(g.context, key.c_str(), nullptr, 0, &cnt) != 0) return true;
    }
    return false;
}

inline bool view_get_tensor(const maya_gguf_view &g, const std::string &name, maya_gguf_tensor &out) {
    if (!g.tensor) return false;
    out = maya_gguf_tensor{};
    out.struct_size = sizeof(out);
    return g.tensor(g.context, name.c_str(), &out) == 1;
}

inline bool view_has_tensor(const maya_gguf_view &g, const std::string &name) {
    maya_gguf_tensor t{};
    return view_get_tensor(g, name, t);
}

// =============================================================================
// Unified Inkling 2 Mini Production Geometry Validator (P0-03)
// =============================================================================

struct Ik2MiniValidation {
    bool ok = false;
    bool retired = false;
    uint32_t block_count = 0;
    uint32_t physical_layers = 0;
    uint32_t logical_visits = 0;
    uint32_t n_embd = 0;
    uint32_t n_expert = 0;
    uint32_t num_loops = 0;
    uint32_t loop_core_start = 0;
    uint32_t loop_core_end = 0;
    std::string canonical_prefix;
    std::string error;
};

// Checks a physical Inkling 2 block:
// - `any_present_out`: true if any recognized tensor for `blk.<idx>.*` exists (used for extra-block detection).
// - `complete_out`: true only if complete Mini per-layer coverage (attn norm(s), ffn_norm, attn_q/k/v/output/gate
//                   with full weight OR compressed trellis/exl3 shapes, plus ffn_gate_inp [2304,128]) passes (P0-03).
inline bool ik2_check_physical_block(const maya_gguf_view &g,
                                     uint32_t blk_idx,
                                     uint32_t expected_embd,
                                     bool &any_present_out,
                                     std::string &shape_err,
                                     bool *complete_out = nullptr,
                                     int64_t expected_q_dim = 0,
                                     int64_t expected_kv_dim = 0) {
    any_present_out = false;
    if (complete_out) *complete_out = false;
    if (!g.tensor) return true;
    const std::string bp = "blk." + std::to_string(blk_idx) + ".";
    maya_gguf_tensor ti{};

    auto check_norm_1d = [&](const char *nm, bool &found) -> bool {
        found = false;
        if (!view_get_tensor(g, bp + nm, ti)) return true;
        found = true;
        any_present_out = true;
        if (expected_embd > 0 && (ti.n_dims != 1u || ti.ne[0] != static_cast<int64_t>(expected_embd))) {
            shape_err = "ik2: tensor '" + bp + nm + "' shape mismatch (rank=" + std::to_string(ti.n_dims) +
                        ", ne[0]=" + std::to_string(ti.ne[0]) + ", expected [" + std::to_string(expected_embd) + "])";
            return false;
        }
        return true;
    };

    auto check_proj_2d = [&](const char *stem, int64_t want_d0, int64_t want_d1, bool &found) -> bool {
        found = false;
        if (view_get_tensor(g, bp + stem + ".weight", ti)) {
            found = true;
            any_present_out = true;
            if (expected_embd > 0) {
                if (ti.n_dims != 2u ||
                    (want_d0 > 0 && ti.ne[0] != want_d0) ||
                    (want_d1 > 0 && ti.ne[1] != want_d1)) {
                    shape_err = "ik2: tensor '" + bp + stem + ".weight' shape mismatch (got rank=" +
                                std::to_string(ti.n_dims) + " [" + std::to_string(ti.ne[0]) + "," +
                                std::to_string(ti.ne[1]) + "], expected [" + std::to_string(want_d0) + "," +
                                std::to_string(want_d1) + "])";
                    return false;
                }
            }
            return true;
        }
        if (view_get_tensor(g, bp + stem + ".exl3", ti)) {
            found = true;
            any_present_out = true;
            if (expected_embd > 0) {
                if (ti.n_dims != 2u ||
                    (want_d0 > 0 && ti.ne[0] != want_d0) ||
                    (want_d1 > 0 && ti.ne[1] != want_d1)) {
                    shape_err = "ik2: tensor '" + bp + stem + ".exl3' shape mismatch (got rank=" +
                                std::to_string(ti.n_dims) + " [" + std::to_string(ti.ne[0]) + "," +
                                std::to_string(ti.ne[1]) + "], expected [" + std::to_string(want_d0) + "," +
                                std::to_string(want_d1) + "])";
                    return false;
                }
            }
            return true;
        }
        if (view_get_tensor(g, bp + stem + ".trellis", ti)) {
            found = true;
            any_present_out = true;
            if (expected_embd > 0) {
                const bool ok_pt = (ti.n_dims == 3u && ti.ne[0] > 0 && ti.ne[1] > 0 && ti.ne[2] > 0 &&
                                    (ti.ne[2] % 8) == 0 &&
                                    (want_d0 <= 0 || ti.ne[0] * 16 == want_d0) &&
                                    (want_d1 <= 0 || ti.ne[1] * 16 == want_d1));
                const bool ok_gg = (ti.n_dims == 3u && ti.ne[0] > 0 && ti.ne[1] > 0 && ti.ne[2] > 0 &&
                                    (ti.ne[0] % 8) == 0 &&
                                    (want_d0 <= 0 || ti.ne[2] * 16 == want_d0) &&
                                    (want_d1 <= 0 || ti.ne[1] * 16 == want_d1));
                const bool ok_2d = (ti.n_dims == 2u &&
                                    (want_d0 <= 0 || ti.ne[0] == want_d0) &&
                                    (want_d1 <= 0 || ti.ne[1] == want_d1));
                if (!ok_pt && !ok_gg && !ok_2d) {
                    shape_err = "ik2: tensor '" + bp + stem + ".trellis' compressed shape mismatch (rank=" +
                                std::to_string(ti.n_dims) + " [" + std::to_string(ti.ne[0]) + "," +
                                std::to_string(ti.ne[1]) + "," + std::to_string(ti.ne[2]) + "], expected [" +
                                std::to_string(want_d0) + "," + std::to_string(want_d1) + "])";
                    return false;
                }
            }
            return true;
        }
        return true;
    };

    bool has_attn_norm = false, has_q_norm = false, has_k_norm = false, has_v_norm = false, has_ffn_norm = false;
    if (!check_norm_1d("attn_norm.weight", has_attn_norm) ||
        !check_norm_1d("attn_q_inp_norm.weight", has_q_norm) ||
        !check_norm_1d("attn_k_inp_norm.weight", has_k_norm) ||
        !check_norm_1d("attn_v_inp_norm.weight", has_v_norm) ||
        !check_norm_1d("ffn_norm.weight", has_ffn_norm)) {
        return false;
    }
    const bool attn_norm_ok = has_attn_norm || (has_q_norm && has_k_norm && has_v_norm);

    const int64_t E = static_cast<int64_t>(expected_embd);
    bool has_attn_q = false, has_attn_k = false, has_attn_v = false, has_attn_out = false, has_attn_gate = false;
    if (!check_proj_2d("attn_q", E, expected_q_dim, has_attn_q) ||
        !check_proj_2d("attn_k", E, expected_kv_dim, has_attn_k) ||
        !check_proj_2d("attn_v", E, expected_kv_dim, has_attn_v) ||
        !check_proj_2d("attn_output", expected_q_dim, E, has_attn_out) ||
        !check_proj_2d("attn_gate", E, expected_q_dim, has_attn_gate)) {
        return false;
    }

    bool has_gate_inp = false;
    if (view_get_tensor(g, bp + "ffn_gate_inp.weight", ti)) {
        any_present_out = true;
        if (expected_embd > 0) {
            if (ti.n_dims != 2u || ti.ne[0] != static_cast<int64_t>(expected_embd) || ti.ne[1] != 128) {
                shape_err = "ik2: tensor '" + bp + "ffn_gate_inp.weight' shape mismatch (got rank=" +
                            std::to_string(ti.n_dims) + " [" + std::to_string(ti.ne[0]) + "," +
                            std::to_string(ti.ne[1]) + "], expected [" +
                            std::to_string(expected_embd) + ",128])";
                return false;
            }
        }
        has_gate_inp = true;
    }

    if (complete_out) {
        *complete_out = attn_norm_ok && has_ffn_norm && has_attn_q && has_attn_k && has_attn_v &&
                        has_attn_out && has_attn_gate && has_gate_inp;
    }
    return true;
}

inline Ik2MiniValidation validate_ik2_mini_view(const maya_gguf_view &g) {
    Ik2MiniValidation res;
    const std::string retired_tail = std::string(" Use v1.2.45 (") + kV1245ReleaseUrl + "). Your files remain intact.";
    const std::vector<std::string> pfxs = {"inkling2", "inkling2_loop", "ik2"};

    bool has_layer = false, has_embd = false, has_exp = false;
    bool has_loops = false, has_start = false, has_end = false;
    std::string err;

    if (!read_strict_aliased_u32(g, pfxs, {"block_count"}, "block_count", false, res.block_count, has_layer, err) ||
        !read_strict_aliased_u32(g, pfxs, {"embedding_length"}, "embedding_length", false, res.n_embd, has_embd, err) ||
        !read_strict_aliased_u32(g, pfxs, {"expert_count"}, "expert_count", false, res.n_expert, has_exp, err) ||
        !read_strict_aliased_u32(g, pfxs, {"num_loops", "loop.count", "loop_count", "n_loops"},
                                 "loop count", false, res.num_loops, has_loops, err) ||
        !read_strict_aliased_u32(g, pfxs, {"loop.core_start", "loop_core_start"},
                                 "loop.core_start", false, res.loop_core_start, has_start, err) ||
        !read_strict_aliased_u32(g, pfxs, {"loop.core_end", "loop_core_end"},
                                 "loop.core_end", false, res.loop_core_end, has_end, err)) {
        res.error = "ik2: " + err;
        return res;
    }

    // Choose canonical prefix consistently across inspect and gguf_source.
    res.canonical_prefix = "inkling2";
    for (const auto &pfx : pfxs) {
        if (view_has_any_key(g, pfx + ".block_count")) {
            res.canonical_prefix = pfx;
            break;
        }
    }

    if (!has_layer || !has_embd || !has_exp || res.block_count == 0 || res.n_embd == 0 || res.n_expert == 0) {
        res.error = "ik2: missing required explicit metadata (block_count, embedding_length, or expert_count); "
                    "defaults alone are insufficient";
        return res;
    }

    // Check for retired Inkling 2 Small geometry (48 physical layers / 4608 dim / 384 experts / 1-loop 48L).
    bool has_blk24_plus = false;
    uint32_t first_extra_blk = 0;
    if (g.tensor) {
        for (uint32_t idx = 24u; idx < 96u; ++idx) {
            bool pres = false;
            std::string serr;
            (void)ik2_check_physical_block(g, idx, 0, pres, serr);
            if (pres) {
                has_blk24_plus = true;
                first_extra_blk = idx;
                break;
            }
        }
    }
    if (res.n_embd >= 4096u || res.n_expert >= 300u ||
        (res.block_count >= 40u && (!has_loops || res.num_loops <= 1u)) ||
        (has_blk24_plus && first_extra_blk >= 24u && res.block_count >= 40u)) {
        res.retired = true;
        res.error = "Inkling 2 Small (48L / 4608 dim / 1 loop) is out of scope and retired in v2.0.0; "
                    "only Inkling 2 Mini (24 physical layers / 2304 dim / 3 loops / 128 experts / core [6,18)) is supported." +
                    retired_tail;
        return res;
    }

    if (res.n_embd != 2304u) {
        res.error = "ik2: variant mismatch: Inkling 2 Mini requires embedding_length 2304 (got " +
                    std::to_string(res.n_embd) + ")." + retired_tail;
        return res;
    }
    if (res.n_expert != 128u) {
        res.error = "ik2: variant mismatch: Inkling 2 Mini requires expert_count 128 (got " +
                    std::to_string(res.n_expert) + ")." + retired_tail;
        return res;
    }
    if (!has_loops || res.num_loops != 3u) {
        res.error = "ik2: variant mismatch: Inkling 2 Mini requires explicit num_loops 3 (got " +
                    std::to_string(has_loops ? res.num_loops : 0u) + ")." + retired_tail;
        return res;
    }
    if (!has_start || !has_end || res.loop_core_start != 6u || res.loop_core_end != 18u) {
        res.error = "ik2: invalid Inkling 2 Mini loop interval: expected core [6,18), got [" +
                    std::to_string(has_start ? res.loop_core_start : 0u) + "," +
                    std::to_string(has_end ? res.loop_core_end : 0u) + ").";
        return res;
    }

    const uint32_t core_len = res.loop_core_end - res.loop_core_start;  // 12
    const uint32_t extra_visits = (res.num_loops - 1u) * core_len;      // 24
    if (res.block_count == 24u) {
        res.physical_layers = 24u;
        res.logical_visits = 24u + extra_visits;
    } else if (res.block_count == 48u) {
        res.physical_layers = 24u;
        res.logical_visits = 48u;
    } else {
        res.error = "ik2: invalid block_count for Inkling 2 Mini: expected 24 physical or 48 folded visits (got " +
                    std::to_string(res.block_count) + ").";
        return res;
    }
    if (res.logical_visits != 48u) {
        res.error = "ik2: Inkling 2 Mini requires 48 logical visits over 24 physical layers";
        return res;
    }

    // Validate attention.head_count & attention.head_count_kv: exact length 24 OR block_count (24/48), NEVER 25..47!
    uint32_t head_count = 0;
    bool has_head = false;
    if (!read_strict_aliased_u32(g, pfxs, {"attention.head_count"}, "attention.head_count", true,
                                 head_count, has_head, err, res.physical_layers, res.block_count)) {
        res.error = "ik2: " + err;
        return res;
    }
    if (!has_head || head_count == 0) {
        res.error = "ik2: missing required explicit attention.head_count metadata";
        return res;
    }
    uint32_t kv_head_count = head_count;
    bool has_kv_head = false;
    if (!read_strict_aliased_u32(g, pfxs, {"attention.head_count_kv"}, "attention.head_count_kv", true,
                                 kv_head_count, has_kv_head, err, res.physical_layers, res.block_count)) {
        res.error = "ik2: " + err;
        return res;
    }
    if (!has_kv_head) kv_head_count = head_count;
    if (kv_head_count == 0 || (head_count % kv_head_count) != 0) {
        res.error = "ik2: invalid attention.head_count_kv (must be > 0 and divide attention.head_count)";
        return res;
    }
    uint32_t head_dim = 128u;
    bool has_hd = false;
    if (!read_strict_aliased_u32(g, pfxs, {"attention.key_length"}, "attention.key_length", false,
                                 head_dim, has_hd, err)) {
        res.error = "ik2: " + err;
        return res;
    }
    if (!has_hd) head_dim = 128u;
    if (head_dim == 0) {
        res.error = "ik2: attention.key_length must be > 0";
        return res;
    }
    const int64_t expected_q_dim  = static_cast<int64_t>(head_count) * static_cast<int64_t>(head_dim);
    const int64_t expected_kv_dim = static_cast<int64_t>(kv_head_count) * static_cast<int64_t>(head_dim);

    if (g.tensor) {
        maya_gguf_tensor gt{};
        if (!view_get_tensor(g, "token_embd.weight", gt) || gt.n_dims != 2u || gt.ne[0] != 2304) {
            res.error = "ik2: missing or misshapen global token_embd.weight (expected 2D [2304, V])";
            return res;
        }
        if (!view_get_tensor(g, "output_norm.weight", gt) || gt.n_dims != 1u || gt.ne[0] != 2304) {
            res.error = "ik2: missing or misshapen global output_norm.weight (expected 1D [2304])";
            return res;
        }
        for (uint32_t i = 0; i < 24u; ++i) {
            bool pres = false;
            bool complete = false;
            std::string serr;
            if (!ik2_check_physical_block(g, i, res.n_embd, pres, serr, &complete, expected_q_dim, expected_kv_dim)) {
                res.error = serr;
                return res;
            }
            if (!complete) {
                res.error = "ik2: Inkling 2 Mini physical block blk." + std::to_string(i) +
                            " lacks complete required layer tensors (attn norm, ffn_norm, attn_{q,k,v,output,gate}, ffn_gate_inp)";
                return res;
            }
        }
        if (has_blk24_plus) {
            res.retired = true;
            res.error = "ik2: unexpected physical block blk." + std::to_string(first_extra_blk) +
                        " above Mini 24-layer limit." + retired_tail;
            return res;
        }
    }

    res.ok = true;
    return res;
}

// =============================================================================
// Unified GLM-5.3-Flash Production Geometry Validator (P0-03)
// =============================================================================

struct Glm53FlashValidation {
    bool ok = false;
    bool retired = false;
    uint32_t block_count = 0;
    uint32_t trunk_layers = 0;
    uint32_t nextn_predict_layers = 0;
    bool has_nextn_block = false;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_expert = 0;
    std::string canonical_prefix;
    std::vector<uint32_t> head_count_kv;
    std::string error;
};

inline bool has_any_glm_dsa_metadata(const maya_gguf_view &g) {
    if (g.architecture) {
        const std::string al = to_lower_ascii(g.architecture);
        if (al == "glm-dsa" || al == "glm_dsa") return true;
    }
    // Unified full-key prefix scan when the host view provides has_key_prefix (P0-03).
    if (g.struct_size >= offsetof(maya_gguf_view, has_key_prefix) + sizeof(g.has_key_prefix) &&
        g.has_key_prefix) {
        if (g.has_key_prefix(g.context, "glm-dsa.") == 1 ||
            g.has_key_prefix(g.context, "glm_dsa.") == 1) {
            return true;
        }
        return false;
    }
    static const char *const kDsaPrefixes[2] = {"glm-dsa", "glm_dsa"};
    static const char *const kDsaSuffixes[] = {
        "block_count",
        "context_length",
        "embedding_length",
        "leading_dense_block_count",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length_mla",
        "attention.value_length_mla",
        "attention.q_lora_rank",
        "attention.kv_lora_rank",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
        "expert_count",
        "expert_used_count",
        "expert_feed_forward_length",
        "expert_shared_feed_forward_length",
        "nextn_predict_layers",
        "rope.dimension_count",
        "vocab_size",
    };
    for (const char *pfx : kDsaPrefixes) {
        for (const char *suf : kDsaSuffixes) {
            if (view_has_any_key(g, std::string(pfx) + "." + suf)) return true;
        }
    }
    return false;
}

inline Glm53FlashValidation validate_glm53_flash_view(const maya_gguf_view &g) {
    Glm53FlashValidation res;
    const std::string retired_tail = std::string(" Use v1.2.45 (") + kV1245ReleaseUrl + "). Your files remain intact.";

    // Reject any glm-dsa / glm_dsa architecture or mixed metadata immediately.
    if (has_any_glm_dsa_metadata(g)) {
        res.retired = true;
        res.error = "GLM-5.3 (744B / glm-dsa) is out of scope and retired in v2.0.0; "
                    "only GLM-5.3-Flash (45 trunk layers / 4096 dim / 288 experts) is supported." +
                    retired_tail;
        return res;
    }

    const std::vector<std::string> pfxs = {"glm5-next", "glm5next", "glm53"};
    bool has_layer = false, has_embd = false, has_head = false, has_exp = false, has_nextn = false;
    std::string err;

    if (!read_strict_aliased_u32(g, pfxs, {"block_count"}, "block_count", false, res.block_count, has_layer, err) ||
        !read_strict_aliased_u32(g, pfxs, {"embedding_length"}, "embedding_length", false, res.n_embd, has_embd, err) ||
        !read_strict_aliased_u32(g, pfxs, {"expert_count"}, "expert_count", false, res.n_expert, has_exp, err) ||
        !read_strict_aliased_u32(g, pfxs, {"nextn_predict_layers"}, "nextn_predict_layers", false,
                                 res.nextn_predict_layers, has_nextn, err)) {
        res.error = "glm53: " + err;
        return res;
    }

    if (!has_layer || !has_embd || !has_exp ||
        res.block_count == 0 || res.n_embd == 0 || res.n_expert == 0) {
        res.error = "glm53: missing required explicit metadata (block_count, embedding_length, "
                    "attention.head_count, or expert_count); default values alone are insufficient";
        return res;
    }

    // Choose canonical prefix consistently (preferring whichever prefix owns block_count).
    res.canonical_prefix = "glm5-next";
    for (const auto &pfx : pfxs) {
        if (view_has_any_key(g, pfx + ".block_count")) {
            res.canonical_prefix = pfx;
            break;
        }
    }

    // Reject 744B geometry or >46 blocks immediately.
    if (res.block_count >= 70u || res.n_embd >= 6144u || view_has_tensor(g, "blk.70.attn_norm.weight")) {
        res.retired = true;
        res.error = "GLM-5.3 (744B) is out of scope and retired in v2.0.0; "
                    "only GLM-5.3-Flash (45 trunk layers / 4096 dim / 288 experts) is supported." +
                    retired_tail;
        return res;
    }

    // Reconcile exact Flash 45 trunk + optional 1 prediction block boundary cleanly
    // without EVER dropping a 45-block header down to 44 trunk blocks.
    const bool has_blk44_nextn = view_has_tensor(g, "blk.44.nextn.eh_proj.weight");
    const bool has_blk45_nextn = view_has_tensor(g, "blk.45.nextn.eh_proj.weight");
    const bool has_blk45_any = has_blk45_nextn ||
                               view_has_tensor(g, "blk.45.attn_norm.weight") ||
                               view_has_tensor(g, "blk.45.ffn_norm.weight");
    if (has_blk44_nextn) {
        res.error = "glm53: invalid prediction block at blk.44 (would reduce trunk below 45 layers)";
        return res;
    }
    if (res.nextn_predict_layers > 1u) {
        res.error = "glm53: unsupported nextn_predict_layers=" + std::to_string(res.nextn_predict_layers) +
                    " (GLM-5.3-Flash supports 0 or 1 prediction block)";
        return res;
    }
    if (res.block_count == 45u) {
        if (has_nextn && res.nextn_predict_layers != 0u) {
            res.error = "glm53: contradictory prediction metadata on 45-block Flash header "
                        "(nextn_predict_layers=" + std::to_string(res.nextn_predict_layers) +
                        " requires 46 total blocks with blk.45.nextn.*)";
            return res;
        }
        if (has_blk45_any) {
            res.error = "glm53: unexpected block blk.45 tensor in 45-block header";
            return res;
        }
        res.trunk_layers = 45u;
        res.has_nextn_block = false;
    } else if (res.block_count == 46u) {
        if (!has_nextn || res.nextn_predict_layers != 1u) {
            res.error = "glm53: 46-block Flash header requires nextn_predict_layers=1";
            return res;
        }
        if (g.tensor && !has_blk45_nextn) {
            res.error = "glm53: 46-block Flash header with nextn_predict_layers=1 missing blk.45.nextn.eh_proj.weight";
            return res;
        }
        res.trunk_layers = 45u;
        res.has_nextn_block = true;
    } else {
        res.error = "glm53: variant mismatch: GLM-5.3-Flash requires 45 trunk layers (+ optional 1 NextN block = 46), "
                    "got block_count=" + std::to_string(res.block_count) + "." + retired_tail;
        return res;
    }

    if (res.n_embd != 4096u || res.n_expert != 288u) {
        res.error = "glm53: variant mismatch: GLM-5.3-Flash requires width 4096 and 288 experts (got width=" +
                    std::to_string(res.n_embd) + ", experts=" + std::to_string(res.n_expert) + ")." + retired_tail;
        return res;
    }

    // Validate attention.head_count with exact layer array length bounds [trunk_layers, block_count].
    if (!read_strict_aliased_u32(g, pfxs, {"attention.head_count"}, "attention.head_count", true,
                                 res.n_head, has_head, err, res.trunk_layers, res.block_count)) {
        res.error = "glm53: " + err;
        return res;
    }
    if (!has_head || res.n_head == 0) {
        res.error = "glm53: missing required explicit attention.head_count metadata";
        return res;
    }

    uint32_t q_lora_rank = 1536u;
    bool has_qlora = false;
    if (!read_strict_aliased_u32(g, pfxs, {"attention.q_lora_rank"}, "attention.q_lora_rank", false,
                                 q_lora_rank, has_qlora, err)) {
        res.error = "glm53: " + err;
        return res;
    }
    if (!has_qlora) q_lora_rank = 1536u;

    uint32_t kv_lora_rank = 512u;
    bool has_kvlora = false;
    if (!read_strict_aliased_u32(g, pfxs, {"attention.kv_lora_rank"}, "attention.kv_lora_rank", false,
                                 kv_lora_rank, has_kvlora, err)) {
        res.error = "glm53: " + err;
        return res;
    }
    if (!has_kvlora) kv_lora_rank = 512u;

    uint32_t n_rot = 0u;
    bool has_rot = false;
    if (!read_strict_aliased_u32(g, pfxs, {"rope.dimension_count"}, "rope.dimension_count", false,
                                 n_rot, has_rot, err)) {
        res.error = "glm53: " + err;
        return res;
    }
    if (!has_rot) n_rot = 0u;

    uint32_t kda_head_dim = 128u;
    bool has_kda_hd = false;
    if (!read_strict_aliased_u32(g, pfxs, {"kda.head_dim"}, "kda.head_dim", false,
                                 kda_head_dim, has_kda_hd, err)) {
        res.error = "glm53: " + err;
        return res;
    }
    if (!has_kda_hd) kda_head_dim = 128u;

    uint32_t ssm_conv_kernel = 4u;
    bool has_ck = false;
    if (!read_strict_aliased_u32(g, pfxs, {"ssm.conv_kernel"}, "ssm.conv_kernel", false,
                                 ssm_conv_kernel, has_ck, err)) {
        res.error = "glm53: " + err;
        return res;
    }
    if (!has_ck) ssm_conv_kernel = 4u;

    if (q_lora_rank == 0 || kv_lora_rank == 0 || kda_head_dim == 0 || ssm_conv_kernel == 0) {
        res.error = "glm53: invalid zero rank or KDA dimension metadata";
        return res;
    }

    // Reconcile attention.head_count_kv across all 3 Flash prefixes without conflict.
    // NEVER synthesize a missing KV pattern; enforce exact length bounds [trunk_layers, block_count] (P0-03).
    bool has_kv = false;
    bool kv_scalar = false;
    std::vector<uint32_t> kv_vals;
    if (!read_strict_aliased_u32_array(g, pfxs, "attention.head_count_kv", "attention.head_count_kv",
                                       kv_vals, has_kv, kv_scalar, err)) {
        res.error = "glm53: " + err;
        return res;
    }
    if (!has_kv) {
        res.error = "glm53: missing required per-layer hybrid attention.head_count_kv array (synthetic fallback is disabled)";
        return res;
    }
    if (kv_scalar) {
        res.error = "glm53: GLM-5.3-Flash requires a per-layer hybrid attention.head_count_kv array, not a uniform scalar";
        return res;
    }
    if (kv_vals.size() < res.trunk_layers || kv_vals.size() > res.block_count) {
        res.error = "glm53: attention.head_count_kv array length " + std::to_string(kv_vals.size()) +
                    " out of valid range [" + std::to_string(res.trunk_layers) + "," +
                    std::to_string(res.block_count) + "]";
        return res;
    }
    size_t kda_cnt = 0, mla_cnt = 0;
    for (uint32_t i = 0; i < res.trunk_layers; ++i) {
        if (kv_vals[i] == 0u) ++kda_cnt;
        else ++mla_cnt;
    }
    if (kda_cnt == 0u || mla_cnt == 0u) {
        res.error = "glm53: GLM-5.3-Flash requires hybrid KDA + MLA layers in attention.head_count_kv";
        return res;
    }
    res.head_count_kv = std::move(kv_vals);

    if (g.tensor) {
        maya_gguf_tensor gt{};
        if (!view_get_tensor(g, "token_embd.weight", gt) || gt.n_dims != 2u || gt.ne[0] != 4096) {
            res.error = "glm53: missing or misshapen global token_embd.weight (expected 2D [4096, V])";
            return res;
        }
        if (!view_get_tensor(g, "output_norm.weight", gt) || gt.n_dims != 1u || gt.ne[0] != 4096) {
            res.error = "glm53: missing or misshapen global output_norm.weight (expected 1D [4096])";
            return res;
        }

        // Enforce complete per-layer norm and KDA/MLA tensor coverage and exact shapes across all 45 trunk blocks.
        for (uint32_t il = 0; il < res.trunk_layers; ++il) {
            const std::string bp = "blk." + std::to_string(il) + ".";
            maya_gguf_tensor an{}, fn{};
            if (!view_get_tensor(g, bp + "attn_norm.weight", an) || an.n_dims != 1u || an.ne[0] != 4096) {
                res.error = "glm53: missing or misshapen '" + bp + "attn_norm.weight' (expected 1D [4096])";
                return res;
            }
            if (!view_get_tensor(g, bp + "ffn_norm.weight", fn) || fn.n_dims != 1u || fn.ne[0] != 4096) {
                res.error = "glm53: missing or misshapen '" + bp + "ffn_norm.weight' (expected 1D [4096])";
                return res;
            }
            if (res.head_count_kv[il] == 0u) {
                // KDA layer (P0-03): Require genuine convolution tensors (NOT ssm_a alone!) AND exact
                // 2D [4096, H] shape on ssm_beta.weight and 1D [H] on ssm_a matching tensor_map.h:601-607!
                const int64_t H  = static_cast<int64_t>(res.n_head);
                const int64_t DI = H * static_cast<int64_t>(kda_head_dim);
                const int64_t CK = static_cast<int64_t>(ssm_conv_kernel);
                auto conv_shape_ok = [&](const char *nm) -> bool {
                    maya_gguf_tensor cv{};
                    if (!view_get_tensor(g, bp + nm, cv)) return false;
                    const int64_t nel = cv.ne[0] * cv.ne[1] * cv.ne[2] * cv.ne[3];
                    const bool exact_2d = (cv.n_dims == 2u && cv.ne[0] == CK && cv.ne[1] == DI);
                    const bool flat_ok  = (cv.n_dims >= 1u && nel == CK * DI);
                    return exact_2d || flat_ok;
                };
                if (!conv_shape_ok("ssm_conv1d_q.weight") ||
                    !conv_shape_ok("ssm_conv1d_k.weight") ||
                    !conv_shape_ok("ssm_conv1d_v.weight")) {
                    res.error = "glm53: KDA block blk." + std::to_string(il) +
                                " missing or misshapen convolution tensors ssm_conv1d_{q,k,v}.weight (expected [" +
                                std::to_string(CK) + "," + std::to_string(DI) + "])";
                    return res;
                }
                maya_gguf_tensor sa{}, beta{};
                if (!view_get_tensor(g, bp + "ssm_a", sa) || sa.n_dims != 1u || sa.ne[0] != H) {
                    res.error = "glm53: KDA block blk." + std::to_string(il) +
                                " missing or misshapen ssm_a (expected 1D [" + std::to_string(H) + "])";
                    return res;
                }
                if (!view_get_tensor(g, bp + "ssm_beta.weight", beta) ||
                    beta.n_dims != 2u || beta.ne[0] != 4096 || beta.ne[1] != H) {
                    res.error = "glm53: KDA block blk." + std::to_string(il) +
                                " missing or misshapen ssm_beta.weight (expected 2D [4096," +
                                std::to_string(H) + "])";
                    return res;
                }
            } else {
                // MLA layer (P0-03): Enforce BOTH dimensions on attn_q_a.weight [4096, QR] and
                // attn_kv_a_mqa.weight [4096, KVR + ROT] matching tensor_map.h:613-616!
                const int64_t want_kva_out = static_cast<int64_t>(kv_lora_rank) + static_cast<int64_t>(n_rot);
                maya_gguf_tensor qa{}, kva{};
                if (!view_get_tensor(g, bp + "attn_q_a.weight", qa) || qa.n_dims != 2u ||
                    qa.ne[0] != 4096 || qa.ne[1] != static_cast<int64_t>(q_lora_rank)) {
                    res.error = "glm53: MLA block blk." + std::to_string(il) +
                                " missing or misshapen attn_q_a.weight (expected 2D [4096," +
                                std::to_string(q_lora_rank) + "])";
                    return res;
                }
                if (!view_get_tensor(g, bp + "attn_kv_a_mqa.weight", kva) || kva.n_dims != 2u ||
                    kva.ne[0] != 4096 || kva.ne[1] != want_kva_out) {
                    res.error = "glm53: MLA block blk." + std::to_string(il) +
                                " missing or misshapen attn_kv_a_mqa.weight (expected 2D [4096," +
                                std::to_string(want_kva_out) + "])";
                    return res;
                }
            }
        }

        // Enforce exact NextN prediction block tensor shapes matching models/glm53/src/tensor_map.h:499-503 ([2*E, E])!
        if (res.has_nextn_block) {
            maya_gguf_tensor eh{}, en{}, hn{}, sn{};
            if (!view_get_tensor(g, "blk.45.nextn.eh_proj.weight", eh) ||
                eh.n_dims != 2u || eh.ne[0] != 8192 || eh.ne[1] != 4096) {
                res.error = "glm53: blk.45.nextn.eh_proj.weight shape mismatch (expected 2D [8192,4096], got [" +
                            std::to_string(eh.ne[0]) + "," + std::to_string(eh.ne[1]) + "])";
                return res;
            }
            if (!view_get_tensor(g, "blk.45.nextn.enorm.weight", en) || en.n_dims != 1u || en.ne[0] != 4096 ||
                !view_get_tensor(g, "blk.45.nextn.hnorm.weight", hn) || hn.n_dims != 1u || hn.ne[0] != 4096 ||
                !view_get_tensor(g, "blk.45.nextn.shared_head_norm.weight", sn) || sn.n_dims != 1u || sn.ne[0] != 4096) {
                res.error = "glm53: blk.45 NextN block missing or misshapen norm tensors (expected 1D [4096])";
                return res;
            }
        }

        for (uint32_t extra = 46u; extra < 96u; ++extra) {
            const std::string ep = "blk." + std::to_string(extra) + ".";
            if (view_has_tensor(g, ep + "attn_norm.weight") || view_has_tensor(g, ep + "ffn_norm.weight") ||
                view_has_tensor(g, ep + "nextn.eh_proj.weight")) {
                res.retired = (extra >= 70u);
                res.error = "glm53: unexpected block blk." + std::to_string(extra) +
                            " in GLM-5.3-Flash." + retired_tail;
                return res;
            }
        }
    }

    res.ok = true;
    return res;
}

}  // namespace maya::variant
