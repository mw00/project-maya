// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// nc_ik2_v1243_helpers.cpp - Implementation of Track 3B v1.2.43 NemoChonk & ik2 host helpers.

#include "nc_ik2_v1243_helpers.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace maya::v1243 {

std::string nc_json_unescape_fragment(const std::string &escaped, bool *trailing_backslash) {
    if (trailing_backslash != nullptr) *trailing_backslash = false;
    std::string out;
    out.reserve(escaped.size());
    for (size_t i = 0; i < escaped.size(); ++i) {
        const char c = escaped[i];
        if (c == '\\') {
            if (i + 1 >= escaped.size()) {
                if (trailing_backslash != nullptr) *trailing_backslash = true;
                break;
            }
            const char n = escaped[++i];
            switch (n) {
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                default:   out.push_back(n);    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string nc_json_escape_continuation(const std::string &plain) {
    std::string out;
    out.reserve(plain.size() + 16u);
    for (unsigned char uc : plain) {
        switch (uc) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            default:
                if (uc >= 0x20u) {
                    out.push_back((char) uc);
                }
                break;
        }
    }
    return out;
}

std::string nc_lookup_json_propose(const std::string &context_text,
                                   const std::string &json_tail,
                                   size_t min_match_chars,
                                   size_t max_plain_chars) {
    if (context_text.empty() || json_tail.empty() || max_plain_chars == 0u) return {};
    bool trailing_bs = false;
    const std::string plain_tail = nc_json_unescape_fragment(json_tail, &trailing_bs);
    if (trailing_bs || plain_tail.size() < min_match_chars) return {};

    // Longest-suffix match against context_text (search from longest reasonable window down to min_match_chars).
    const size_t max_w = std::min<size_t>(plain_tail.size(), 96u);
    for (size_t w = max_w; w >= min_match_chars; --w) {
        const std::string needle = plain_tail.substr(plain_tail.size() - w);
        const size_t pos = context_text.rfind(needle);
        if (pos != std::string::npos && pos + w < context_text.size()) {
            const size_t avail = context_text.size() - (pos + w);
            const size_t take  = std::min(avail, max_plain_chars);
            return nc_json_escape_continuation(context_text.substr(pos + w, take));
        }
        if (w == min_match_chars) break;
    }
    return {};
}

NcThinkingConfig nc_resolve_thinking_config(bool req_think_off,
                                            bool req_preserve_thinking,
                                            bool req_clear_thinking,
                                            bool env_think_off) {
    NcThinkingConfig cfg{};
    cfg.think_off = req_think_off || env_think_off;
    if (req_preserve_thinking) {
        cfg.preserve_thinking = true;
        cfg.clear_thinking    = false;
    } else if (req_clear_thinking) {
        cfg.preserve_thinking = false;
        cfg.clear_thinking    = true;
    } else {
        cfg.preserve_thinking = false;
        cfg.clear_thinking    = false;
    }
    return cfg;
}

std::string nc_strip_thinking_blocks(const std::string &text) {
    const std::string open_tag  = "<think>";
    const std::string close_tag = "</think>";
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t o = text.find(open_tag, pos);
        if (o == std::string::npos) {
            out.append(text, pos, text.size() - pos);
            break;
        }
        out.append(text, pos, o - pos);
        const size_t c = text.find(close_tag, o + open_tag.size());
        if (c == std::string::npos) {
            break;  // unclosed thinking block stripped to end
        }
        pos = c + close_tag.size();
        while (pos < text.size() && (text[pos] == '\n' || text[pos] == '\r')) ++pos;
    }
    return out;
}

std::string nc_sanitize_tool_call_args(const std::string &raw_args) {
    size_t b = 0;
    while (b < raw_args.size() && std::isspace(static_cast<unsigned char>(raw_args[b]))) ++b;
    size_t e = raw_args.size();
    while (e > b && std::isspace(static_cast<unsigned char>(raw_args[e - 1]))) --e;
    if (b == e) return "{}";
    return raw_args.substr(b, e - b);
}

uint64_t nc_effective_reserve_bytes(uint64_t reserve_bytes, uint64_t external_used_bytes, bool covers_external) {
    if (!covers_external) return reserve_bytes;
    return reserve_bytes > external_used_bytes ? (reserve_bytes - external_used_bytes) : 0ull;
}

std::vector<bool> nc_parse_gpu_flag_list(const std::string &csv, size_t n_gpus) {
    std::vector<bool> flags(n_gpus, false);
    if (csv.empty() || n_gpus == 0u) return flags;
    size_t idx = 0;
    size_t pos = 0;
    while (pos <= csv.size() && idx < n_gpus) {
        size_t comma = csv.find(',', pos);
        if (comma == std::string::npos) comma = csv.size();
        std::string tok = csv.substr(pos, comma - pos);
        size_t b = 0;
        while (b < tok.size() && std::isspace(static_cast<unsigned char>(tok[b]))) ++b;
        size_t e = tok.size();
        while (e > b && std::isspace(static_cast<unsigned char>(tok[e - 1]))) --e;
        tok = tok.substr(b, e - b);
        flags[idx++] = (!tok.empty() && tok != "0" && tok != "false" && tok != "FALSE");
        if (comma == csv.size()) break;
        pos = comma + 1;
    }
    return flags;
}

bool ik2_allow_cape_pool(int pool_size, int T, int E, int K,
                         bool all_logits, bool is_multi_gpu, bool is_recording) {
    if (all_logits || is_multi_gpu || is_recording) return false;
    if (E <= 0 || K <= 0 || K >= E) return false;
    if (pool_size <= K || pool_size >= E) return false;
    if (T < 16 || T > 4096) return false;
    return true;
}

int ik2_clamp_case_skip(int requested_skip, int K) {
    if (requested_skip <= 0 || K <= 1) return 0;
    return std::min(requested_skip, K - 1);
}

int ik2_parse_profimoe_drop(const char *val) {
    if (val == nullptr || *val == '\0') return 0;
    char *end = nullptr;
    const long parsed = std::strtol(val, &end, 10);
    if (end == val) return 0;
    const int n = static_cast<int>(parsed);
    if (n == 1) return 2;
    return (n >= 2 && n <= 4) ? n : 0;
}

int ik2_resolve_profimoe_drop(int drop_count, int K) {
    if (K != 8 || drop_count <= 0 || drop_count > 4) return 0;
    return drop_count;
}

bool ik2_allow_profimoe(int drop_count, int case_skip, int T, int E, int K, bool repeatable) {
    if (repeatable || case_skip > 0) return false;
    if (T != 1 || E <= 0 || E > 128 || K != 8) return false;
    return drop_count > 0 && drop_count <= 4 && drop_count < K;
}

}  // namespace maya::v1243
