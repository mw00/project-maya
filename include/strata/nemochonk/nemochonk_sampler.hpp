#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_sampler.hpp
//
// First-party Strata C++20 Sampling, Unicode Script Guard & Reasoning/Tool
// Guard for `NemoChonk-Nano-95B-A7B` (Tekken `n4-v6`, `262,144` vocab):
//   1. `NemoChonkSamplingConfig` (`temperature=0.70f`, `thinking_temperature=0.60f`
//      inside `[THINK]..[/THINK]` / `<think>..</think>`, `min_p=0.005f`,
//      `top_p=0.95f`, `top_k=64`, `penalty_repeat=1.00f`, `penalty_freq=0.05f`)
//   2. `UnicodeScriptGuard` (`--script-filter off|auto|strict`) with Markdown
//      backtick & fenced ``` code-block ASCII/Latin preservation
//   3. `ThinkingAndToolGuard` (`--thinking-max-codeblocks N`, 12-gram dual-coda
//      repetition breaker, Tekken `[TOOL_CALLS]` / JSON finite-choice constraints,
//      and cut-off incomplete-tool-call detector/cleaner)
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Tekken `n4-v6` Control Token Constants (`0 .. 999`)
// -----------------------------------------------------------------------------
inline constexpr int32_t kTekkenUnkId            = 0;
inline constexpr int32_t kTekkenBosId            = 1;
inline constexpr int32_t kTekkenEosId            = 2;
inline constexpr int32_t kTekkenInstOpenId       = 3;
inline constexpr int32_t kTekkenInstCloseId      = 4;
inline constexpr int32_t kTekkenAvailToolsOpenId = 5;
inline constexpr int32_t kTekkenAvailToolsCloseId = 6;
inline constexpr int32_t kTekkenToolResultsOpenId = 7;
inline constexpr int32_t kTekkenToolResultsCloseId = 8;
inline constexpr int32_t kTekkenToolCallsId      = 9;
inline constexpr int32_t kTekkenImgId            = 10;
inline constexpr int32_t kTekkenImgBreakId       = 12;
inline constexpr int32_t kTekkenImgEndId         = 13;
inline constexpr int32_t kTekkenSysOpenId        = 17;
inline constexpr int32_t kTekkenSysCloseId       = 18;
inline constexpr int32_t kTekkenThinkOpenId      = 32;
inline constexpr int32_t kTekkenThinkCloseId     = 33;
inline constexpr int32_t kTekkenNumSpecialTokens = 1000;

// -----------------------------------------------------------------------------
// 2. `NemoChonkSamplingConfig` & Additive Frequency Penalty / `min_p` Sampler
// -----------------------------------------------------------------------------
struct NemoChonkSamplingConfig {
    float temperature          = 0.70f;
    float thinking_temperature = 0.60f; // Applied dynamically inside [THINK]..[/THINK] or <think>..</think>
    float min_p                = 0.005f;
    float top_p                = 0.95f;
    int   top_k                = 64;
    float penalty_repeat       = 1.00f; // Keep 1.00f for CJK/Cyrillic/JSON stability
    float penalty_freq         = 0.05f; // Mild additive frequency penalty
    float penalty_present      = 0.00f;
    int   penalty_last_n       = 64;
    int   pen_from             = -1;    // >= 0 protects prompt prefix [0 .. pen_from)

    constexpr float effective_temperature(bool inside_thinking) const noexcept {
        if (temperature <= 0.0f) return 0.0f;
        if (inside_thinking && thinking_temperature >= 0.0f) return thinking_temperature;
        return temperature;
    }
};

inline void apply_sampling_penalties(
    float*                        logits,
    int                           vocab_size,
    const NemoChonkSamplingConfig& cfg,
    const std::vector<int32_t>&   sequence,
    std::vector<int32_t>&         count_scratch
) {
    if (logits == nullptr || vocab_size <= 0 || cfg.penalty_last_n == 0) return;
    if (cfg.penalty_repeat == 1.0f && cfg.penalty_freq == 0.0f && cfg.penalty_present == 0.0f) {
        return;
    }

    const int n = static_cast<int>(sequence.size());
    int lo = (cfg.penalty_last_n < 0) ? 0 : std::max(0, n - cfg.penalty_last_n);
    if (cfg.pen_from >= 0) {
        lo = std::max(lo, std::min(cfg.pen_from, n));
    }
    if (lo >= n) return;

    count_scratch.clear();
    count_scratch.reserve(static_cast<size_t>(n - lo));
    for (int i = lo; i < n; ++i) {
        const int32_t tid = sequence[static_cast<size_t>(i)];
        if (tid >= 0 && tid < vocab_size) {
            count_scratch.push_back(tid);
        }
    }
    std::sort(count_scratch.begin(), count_scratch.end());

    for (size_t a = 0u; a < count_scratch.size();) {
        size_t b = a + 1u;
        while (b < count_scratch.size() && count_scratch[b] == count_scratch[a]) ++b;
        const int32_t tid = count_scratch[a];
        float& x = logits[tid];
        if (cfg.penalty_repeat != 1.0f) {
            x = (x > 0.0f) ? (x / cfg.penalty_repeat) : (x * cfg.penalty_repeat);
        }
        x -= cfg.penalty_freq * static_cast<float>(b - a) + cfg.penalty_present;
        a = b;
    }
}

inline int32_t sample_logits_nemochonk(
    const float*                  logits,
    int                           vocab_size,
    const NemoChonkSamplingConfig& cfg,
    bool                          inside_thinking,
    std::mt19937_64&              rng
) {
    if (logits == nullptr || vocab_size <= 0) return 0;

    const float eff_temp = cfg.effective_temperature(inside_thinking);
    if (eff_temp <= 0.0f) {
        int32_t best = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > best_val) {
                best_val = logits[i];
                best = static_cast<int32_t>(i);
            }
        }
        return best;
    }

    const int K = (cfg.top_k <= 0) ? std::min(vocab_size, 256) : std::min(cfg.top_k, vocab_size);
    std::vector<int32_t> idx;
    std::vector<float>   val;
    idx.reserve(static_cast<size_t>(K));
    val.reserve(static_cast<size_t>(K));

    int n = 0;
    for (int i = 0; i < vocab_size; ++i) {
        const float x = logits[i];
        if (!std::isfinite(x)) continue;
        if (n == K && !(x > val.back())) continue;
        if (n < K) {
            idx.push_back(static_cast<int32_t>(i));
            val.push_back(x);
            ++n;
        } else {
            idx.back() = static_cast<int32_t>(i);
            val.back() = x;
        }
        int p = n - 1;
        while (p > 0 && val[static_cast<size_t>(p - 1)] < val[static_cast<size_t>(p)]) {
            std::swap(val[static_cast<size_t>(p - 1)], val[static_cast<size_t>(p)]);
            std::swap(idx[static_cast<size_t>(p - 1)], idx[static_cast<size_t>(p)]);
            --p;
        }
    }
    if (n == 0) return 0;

    std::vector<double> pr(static_cast<size_t>(n));
    const double inv_t = 1.0 / static_cast<double>(eff_temp);
    double z = 0.0;
    for (int i = 0; i < n; ++i) {
        const double p = std::exp(
            (static_cast<double>(val[static_cast<size_t>(i)]) -
             static_cast<double>(val[0])) * inv_t
        );
        pr[static_cast<size_t>(i)] = p;
        z += p;
    }

    int cut = n;
    if (cfg.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && pr[static_cast<size_t>(c2)] >= static_cast<double>(cfg.min_p)) {
            ++c2;
        }
        cut = std::min(cut, c2);
    }

    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f && z > 0.0) {
        double acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += pr[static_cast<size_t>(i)] / z;
            if (acc >= static_cast<double>(cfg.top_p)) {
                cut = i + 1;
                break;
            }
        }
    }

    double z_cut = 0.0;
    for (int i = 0; i < cut; ++i) z_cut += pr[static_cast<size_t>(i)];
    if (!(z_cut > 0.0)) return idx[0];

    double draw = std::uniform_real_distribution<double>(0.0, z_cut)(rng);
    for (int i = 0; i < cut; ++i) {
        draw -= pr[static_cast<size_t>(i)];
        if (draw <= 0.0) return idx[static_cast<size_t>(i)];
    }
    return idx[static_cast<size_t>(cut - 1)];
}

// -----------------------------------------------------------------------------
// 3. `UnicodeScriptGuard` (`--script-filter off|auto|strict`)
// -----------------------------------------------------------------------------
enum class ScriptFilterMode : uint8_t {
    Off    = 0,
    Auto   = 1,
    Strict = 2,
};

inline ScriptFilterMode parse_script_filter_mode(std::string_view mode_str) noexcept {
    if (mode_str == "off" || mode_str == "OFF" || mode_str == "0" || mode_str == "false") {
        return ScriptFilterMode::Off;
    }
    if (mode_str == "strict" || mode_str == "STRICT" || mode_str == "2") {
        return ScriptFilterMode::Strict;
    }
    return ScriptFilterMode::Auto;
}

inline const char* script_filter_mode_name(ScriptFilterMode m) noexcept {
    switch (m) {
        case ScriptFilterMode::Off:    return "off";
        case ScriptFilterMode::Auto:   return "auto";
        case ScriptFilterMode::Strict: return "strict";
    }
    return "auto";
}

enum ScriptBits : uint8_t {
    kScriptNone           = 0,
    kNeutralAsciiCodeMath = 1u << 0,
    kHan                  = 1u << 1,
    kZhOnlyParticle       = 1u << 2,
    kHangul               = 1u << 3,
    kCyrillic             = 1u << 4,
    kKana                 = 1u << 5,
    kArabicThaiOther      = 1u << 6,

    // Canonical descriptive aliases
    NeutralAsciiCodeMath  = kNeutralAsciiCodeMath,
    Han                   = kHan,
    ZhOnlyParticle        = kZhOnlyParticle,
    Hangul                = kHangul,
    Cyrillic              = kCyrillic,
    Kana                  = kKana,
    ArabicThaiOther       = kArabicThaiOther,
};

namespace sampler_detail {

inline bool is_zh_only_particle_cp(uint32_t cp) noexcept {
    switch (cp) {
        case 0x7684u: // 的
        case 0x4E86u: // 了
        case 0x4EECu: // 们
        case 0x8FD9u: // 这
        case 0x90A3u: // 那
        case 0x5462u: // 呢
        case 0x5417u: // 吗
        case 0x4E48u: // 么
        case 0x5427u: // 吧
        case 0x554Au: // 啊
        case 0x54E6u: // 哦
        case 0x561Bu: // 嘛
        case 0x54EAu: // 哪
        case 0x5565u: // 啥
        case 0x54B1u: // 咱
        case 0x60A8u: // 您
        case 0x5B83u: // 它
        case 0x5979u: // 她
        case 0x7740u: // 着
            return true;
        default:
            return false;
    }
}

inline bool is_neutral_unicode_cp(uint32_t cp) noexcept {
    if (cp <= 0x007Fu) return true;
    if (cp >= 0x0080u && cp <= 0x024Fu) return true;
    if (cp >= 0x2000u && cp <= 0x27BFu) return true;
    if (cp >= 0x3000u && cp <= 0x303Fu) return true;
    if (cp >= 0xFF00u && cp <= 0xFF64u) return true;
    if (cp >= 0xFFE0u && cp <= 0xFFEFu) return true;
    if (cp >= 0x1F000u && cp <= 0x1FAFFu) return true;
    return false;
}

inline uint8_t classify_codepoint(uint32_t cp) noexcept {
    if (is_neutral_unicode_cp(cp)) {
        return kNeutralAsciiCodeMath;
    }
    if ((cp >= 0xAC00u && cp <= 0xD7AFu) || (cp >= 0x1100u && cp <= 0x11FFu) ||
        (cp >= 0x3130u && cp <= 0x318Fu) || (cp >= 0xA960u && cp <= 0xA97Fu) ||
        (cp >= 0xD7B0u && cp <= 0xD7FFu)) {
        return kHangul;
    }
    if ((cp >= 0x0400u && cp <= 0x052Fu) || (cp >= 0x2DE0u && cp <= 0x2DFFu) ||
        (cp >= 0xA640u && cp <= 0xA69Fu) || (cp >= 0x1C80u && cp <= 0x1C8Fu)) {
        return kCyrillic;
    }
    if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu) ||
        (cp >= 0xFF65u && cp <= 0xFF9Fu)) {
        return kKana;
    }
    if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x2EBFFu)) {
        uint8_t mask = kHan;
        if (is_zh_only_particle_cp(cp)) {
            mask |= kZhOnlyParticle;
        }
        return mask;
    }
    return kArabicThaiOther;
}

inline uint8_t classify_utf8_piece(std::string_view piece) noexcept {
    if (piece.empty()) return kNeutralAsciiCodeMath;

    // Tekken and chat control symbols are strictly neutral
    if (piece.size() >= 3u &&
        ((piece.front() == '<' && piece.back() == '>') ||
         (piece.front() == '[' && piece.back() == ']'))) {
        if (piece == "<s>" || piece == "</s>" || piece == "<unk>" ||
            piece == "<think>" || piece == "</think>" ||
            piece == "[INST]" || piece == "[/INST]" ||
            piece == "[THINK]" || piece == "[/THINK]" ||
            piece == "[TOOL_CALLS]" || piece == "[AVAILABLE_TOOLS]" ||
            piece == "[/AVAILABLE_TOOLS]" || piece == "[TOOL_RESULTS]" ||
            piece == "[/TOOL_RESULTS]" || piece == "[SYSTEM_PROMPT]" ||
            piece == "[/SYSTEM_PROMPT]" || piece == "[IMG]" ||
            piece == "[IMG_BREAK]" || piece == "[IMG_END]" ||
            piece.rfind("<|", 0) == 0 || piece.rfind("<SPECIAL_", 0) == 0) {
            return kNeutralAsciiCodeMath;
        }
    }

    uint8_t mask = kScriptNone;
    const size_t n = piece.size();
    size_t i = 0u;

    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(piece[i]);
        if (b0 < 0x80u) {
            mask |= kNeutralAsciiCodeMath;
            ++i;
            continue;
        }

        auto is_cont = [&](size_t pos) -> bool {
            return pos < n && (static_cast<uint8_t>(piece[pos]) & 0xC0u) == 0x80u;
        };

        if ((b0 & 0xE0u) == 0xC0u) {
            if (is_cont(i + 1u)) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                                    static_cast<uint32_t>(static_cast<uint8_t>(piece[i + 1u]) & 0x3Fu);
                if (cp >= 0x80u) {
                    mask |= classify_codepoint(cp);
                    i += 2u;
                    continue;
                }
            } else if (b0 >= 0xD0u && b0 <= 0xD2u) {
                mask |= kCyrillic;
                ++i;
                continue;
            }
            mask |= kNeutralAsciiCodeMath;
            ++i;
            continue;
        }

        if ((b0 & 0xF0u) == 0xE0u) {
            if (is_cont(i + 1u) && is_cont(i + 2u)) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                    (static_cast<uint32_t>(static_cast<uint8_t>(piece[i + 1u]) & 0x3Fu) << 6) |
                                    static_cast<uint32_t>(static_cast<uint8_t>(piece[i + 2u]) & 0x3Fu);
                if (cp >= 0x0800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                    mask |= classify_codepoint(cp);
                    i += 3u;
                    continue;
                }
            } else if (b0 >= 0xEAu && b0 <= 0xEDu) {
                if (b0 != 0xEAu || !is_cont(i + 1u) || static_cast<uint8_t>(piece[i + 1u]) >= 0xB0u) {
                    mask |= kHangul;
                } else {
                    mask |= kArabicThaiOther;
                }
                i += (is_cont(i + 1u) ? 2u : 1u);
                continue;
            }
            mask |= kNeutralAsciiCodeMath;
            ++i;
            continue;
        }

        if ((b0 & 0xF8u) == 0xF0u) {
            if (is_cont(i + 1u) && is_cont(i + 2u) && is_cont(i + 3u)) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                                    (static_cast<uint32_t>(static_cast<uint8_t>(piece[i + 1u]) & 0x3Fu) << 12) |
                                    (static_cast<uint32_t>(static_cast<uint8_t>(piece[i + 2u]) & 0x3Fu) << 6) |
                                    static_cast<uint32_t>(static_cast<uint8_t>(piece[i + 3u]) & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                    mask |= classify_codepoint(cp);
                    i += 4u;
                    continue;
                }
            }
            mask |= kNeutralAsciiCodeMath;
            ++i;
            continue;
        }

        mask |= kNeutralAsciiCodeMath;
        ++i;
    }

    return (mask == kScriptNone) ? static_cast<uint8_t>(kNeutralAsciiCodeMath) : mask;
}

inline bool contains_ascii_ci(std::string_view haystack, std::string_view needle_lower) noexcept {
    if (needle_lower.empty() || haystack.size() < needle_lower.size()) return false;
    for (size_t i = 0u; i + needle_lower.size() <= haystack.size(); ++i) {
        bool match = true;
        for (size_t j = 0u; j < needle_lower.size(); ++j) {
            const unsigned char ch = static_cast<unsigned char>(haystack[i + j]);
            const unsigned char lc = (ch >= 'A' && ch <= 'Z')
                ? static_cast<unsigned char>(ch + ('a' - 'A'))
                : ch;
            if (lc != static_cast<unsigned char>(needle_lower[j])) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

inline bool contains_exact(std::string_view haystack, std::string_view needle) noexcept {
    return !needle.empty() && haystack.find(needle) != std::string_view::npos;
}

} // namespace sampler_detail

struct PromptScriptDecision {
    uint8_t allowed_mask           = kNeutralAsciiCodeMath;
    uint8_t forbidden_mask         = kScriptNone;
    float   penalty                = 0.0f;
    bool    has_translation_intent = false;
};

class UnicodeScriptGuard {
public:
    static constexpr float kAutoPenalty   = -5.5f;
    static constexpr float kStrictPenalty = -12.0f;

    UnicodeScriptGuard() = default;
    explicit UnicodeScriptGuard(ScriptFilterMode mode) : mode_(mode) {}

    void set_mode(ScriptFilterMode mode) noexcept { mode_ = mode; }
    ScriptFilterMode mode() const noexcept { return mode_; }

    void init(const std::vector<std::string>& vocab_pieces, int vocab_size = -1) {
        const size_t n = (vocab_size >= 0)
            ? std::min(static_cast<size_t>(vocab_size), vocab_pieces.size())
            : vocab_pieces.size();
        pieces_.assign(vocab_pieces.begin(), vocab_pieces.begin() + static_cast<std::ptrdiff_t>(n));
        token_masks_.resize(n);
        const bool enforce_tekken_special_block = (n >= 2000u);
        for (size_t i = 0u; i < n; ++i) {
            if (enforce_tekken_special_block && i < static_cast<size_t>(kTekkenNumSpecialTokens)) {
                token_masks_[i] = kNeutralAsciiCodeMath;
            } else {
                token_masks_[i] = sampler_detail::classify_utf8_piece(pieces_[i]);
            }
        }
        initialized_ = true;
        reset_generation_state();
    }

    bool   initialized() const noexcept { return initialized_; }
    size_t vocab_size() const noexcept { return token_masks_.size(); }

    uint8_t token_mask(int32_t token_id) const noexcept {
        if (token_id < 0 || static_cast<size_t>(token_id) >= token_masks_.size()) {
            return kNeutralAsciiCodeMath;
        }
        return token_masks_[static_cast<size_t>(token_id)];
    }

    static uint8_t classify_piece(std::string_view utf8_piece) noexcept {
        return sampler_detail::classify_utf8_piece(utf8_piece);
    }

    void reset_generation_state() noexcept {
        in_fenced_code_       = false;
        in_inline_code_       = false;
        in_tool_calls_        = false;
        backtick_run_         = 0u;
    }

    bool in_fenced_code() const noexcept { return in_fenced_code_; }
    bool in_inline_code() const noexcept { return in_inline_code_; }
    bool in_code_span() const noexcept {
        return in_fenced_code_ ||
               (in_inline_code_ != (!in_fenced_code_ && (backtick_run_ == 1u || backtick_run_ == 2u)));
    }
    bool in_tool_calls() const noexcept { return in_tool_calls_; }

    // Tracks Markdown backtick spans (`...`), fenced ``` code blocks, and [TOOL_CALLS]
    void observe_generated_text(std::string_view chunk) noexcept {
        for (char ch : chunk) {
            if (ch == '`') {
                ++backtick_run_;
                if (backtick_run_ == 3u) {
                    if (in_fenced_code_) {
                        in_fenced_code_ = false;
                    } else {
                        in_fenced_code_ = true;
                        in_inline_code_ = false;
                    }
                    backtick_run_ = 0u;
                }
            } else {
                if (backtick_run_ > 0u) {
                    // Single or double backticks toggle inline code span when outside fenced blocks
                    if (!in_fenced_code_ && (backtick_run_ == 1u || backtick_run_ == 2u)) {
                        in_inline_code_ = !in_inline_code_;
                    }
                    backtick_run_ = 0u;
                }
                if (ch == '\n' && in_inline_code_ && !in_fenced_code_) {
                    // Unclosed inline code spans do not bleed across lines
                    in_inline_code_ = false;
                }
            }
        }
        if (sampler_detail::contains_exact(chunk, "[TOOL_CALLS]")) {
            in_tool_calls_ = true;
        }
        if (sampler_detail::contains_exact(chunk, "[TOOL_RESULTS]") ||
            sampler_detail::contains_exact(chunk, "</s>")) {
            in_tool_calls_ = false;
        }
    }

    void observe_generated_token(int32_t token_id) noexcept {
        const bool tekken_id_layout = pieces_.empty() || pieces_.size() >= 2000u;
        if (tekken_id_layout) {
            if (token_id == kTekkenToolCallsId) {
                in_tool_calls_ = true;
                return;
            }
            if (token_id == kTekkenEosId || token_id == kTekkenToolResultsOpenId ||
                token_id == kTekkenInstCloseId) {
                in_tool_calls_ = false;
            }
        }
        if (token_id >= 0 && static_cast<size_t>(token_id) < pieces_.size()) {
            observe_generated_text(pieces_[static_cast<size_t>(token_id)]);
        }
    }

    PromptScriptDecision prepare_prompt(
        const std::vector<int32_t>& prompt_ids,
        std::string_view            prompt_text_override = {}
    ) const {
        PromptScriptDecision dec{};
        dec.allowed_mask = kNeutralAsciiCodeMath;

        if (mode_ == ScriptFilterMode::Off) {
            dec.forbidden_mask = kScriptNone;
            dec.penalty        = 0.0f;
            return dec;
        }

        uint32_t cnt_han      = 0u;
        uint32_t cnt_zh_part  = 0u;
        uint32_t cnt_hangul   = 0u;
        uint32_t cnt_cyrillic = 0u;
        uint32_t cnt_kana     = 0u;
        uint32_t cnt_other    = 0u;

        std::string reconstructed;
        if (prompt_text_override.empty() && !pieces_.empty()) {
            reconstructed.reserve(prompt_ids.size() * 4u);
        }

        for (int32_t tid : prompt_ids) {
            const uint8_t m = token_mask(tid);
            if (m & kHan)             ++cnt_han;
            if (m & kZhOnlyParticle)  ++cnt_zh_part;
            if (m & kHangul)          ++cnt_hangul;
            if (m & kCyrillic)        ++cnt_cyrillic;
            if (m & kKana)            ++cnt_kana;
            if (m & kArabicThaiOther) ++cnt_other;

            if (prompt_text_override.empty() && tid >= 0 &&
                static_cast<size_t>(tid) < pieces_.size()) {
                reconstructed.append(pieces_[static_cast<size_t>(tid)]);
            }
        }

        const std::string_view text = prompt_text_override.empty()
            ? std::string_view(reconstructed)
            : prompt_text_override;

        // If prompt_ids is empty or uninitialized vocab, also inspect raw text override!
        if (prompt_ids.empty() && !text.empty()) {
            const uint8_t tm = sampler_detail::classify_utf8_piece(text);
            if (tm & kHan)             ++cnt_han;
            if (tm & kZhOnlyParticle)  ++cnt_zh_part;
            if (tm & kHangul)          ++cnt_hangul;
            if (tm & kCyrillic)        ++cnt_cyrillic;
            if (tm & kKana)            ++cnt_kana;
            if (tm & kArabicThaiOther) ++cnt_other;
        }

        if (cnt_han > 0u) {
            dec.allowed_mask |= kHan;
            if (cnt_zh_part > 0u || cnt_kana == 0u) {
                dec.allowed_mask |= kZhOnlyParticle;
            }
        }
        if (cnt_hangul > 0u)   dec.allowed_mask |= kHangul;
        if (cnt_cyrillic > 0u) dec.allowed_mask |= kCyrillic;
        if (cnt_kana > 0u)     dec.allowed_mask |= (kKana | kHan);
        if (cnt_other > 0u)    dec.allowed_mask |= kArabicThaiOther;

        uint8_t requested_lang_mask = kScriptNone;
        if (sampler_detail::contains_ascii_ci(text, "korean") ||
            sampler_detail::contains_exact(text, "\xE9\x9F\xA9\xE8\xAF\xAD") ||
            sampler_detail::contains_exact(text, "\xE6\x9C\x9D\xE9\xB2\x9C\xE8\xAF\xAD") ||
            sampler_detail::contains_exact(text, "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4")) {
            requested_lang_mask |= kHangul;
        }
        if (sampler_detail::contains_ascii_ci(text, "russian") ||
            sampler_detail::contains_exact(text, "\xE4\xBF\x84\xE8\xAF\xAD") ||
            sampler_detail::contains_exact(text, "\xD1\x80\xD1\x83\xD1\x81\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9")) {
            requested_lang_mask |= kCyrillic;
        }
        if (sampler_detail::contains_ascii_ci(text, "chinese") ||
            sampler_detail::contains_exact(text, "\xE4\xB8\xAD\xE6\x96\x87") ||
            sampler_detail::contains_exact(text, "\xE6\xB1\x89\xE8\xAF\xAD") ||
            sampler_detail::contains_exact(text, "\xEC\xA4\x91\xEA\xB5\xAD\xEC\x96\xB4")) {
            requested_lang_mask |= (kHan | kZhOnlyParticle);
        }
        if (sampler_detail::contains_ascii_ci(text, "japanese") ||
            sampler_detail::contains_exact(text, "\xE6\x97\xA5\xE8\xAF\xAD") ||
            sampler_detail::contains_exact(text, "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E")) {
            requested_lang_mask |= (kKana | kHan);
        }
        if (sampler_detail::contains_ascii_ci(text, "translate") ||
            sampler_detail::contains_exact(text, "\xE7\xBF\xBB\xE8\xAF\x91") ||
            sampler_detail::contains_exact(text, "\xEB\xB2\x88\xEC\x97\xAD") ||
            sampler_detail::contains_exact(text, "\xD0\xBF\xD0\xB5\xD1\x80\xD0\xB5\xD0\xB2\xD0\xBE\xD0\xB4") ||
            sampler_detail::contains_exact(text, "\xE7\xBF\xBB\xE8\xA8\xB3")) {
            dec.has_translation_intent = true;
        }

        if (requested_lang_mask != kScriptNone) {
            dec.has_translation_intent = true;
            dec.allowed_mask |= requested_lang_mask;
        }

        if (cnt_hangul > 0u && cnt_han == 0u && (requested_lang_mask & kZhOnlyParticle) == 0u) {
            dec.allowed_mask &= static_cast<uint8_t>(~kZhOnlyParticle);
        }

        constexpr uint8_t kAllGuardedScripts =
            kHan | kZhOnlyParticle | kHangul | kCyrillic | kKana | kArabicThaiOther;

        dec.forbidden_mask = static_cast<uint8_t>(kAllGuardedScripts & (~dec.allowed_mask));
        dec.penalty = (mode_ == ScriptFilterMode::Strict) ? kStrictPenalty : kAutoPenalty;
        return dec;
    }

    // Applies soft logit bias while explicitly preserving ASCII/Latin inside Markdown
    // backtick code spans and bypassing cross-script penalties inside fenced ``` code
    // blocks and `[TOOL_CALLS]` payloads.
    void apply(float* logits, int vocab_size, const PromptScriptDecision& decision) const noexcept {
        if (logits == nullptr || mode_ == ScriptFilterMode::Off ||
            decision.forbidden_mask == kScriptNone || decision.penalty == 0.0f ||
            !initialized_) {
            return;
        }
        if (in_fenced_code_ || in_tool_calls_) {
            return; // Full bypass inside fenced ``` blocks & JSON tool calls
        }
        const int n = std::min(vocab_size, static_cast<int>(token_masks_.size()));
        const uint8_t forbid = decision.forbidden_mask;
        const float bias = decision.penalty;
        const bool preserve_ascii_code = in_inline_code_ || (backtick_run_ > 0u);

        for (int i = 0; i < n; ++i) {
            const uint8_t m = token_masks_[static_cast<size_t>(i)];
            if (preserve_ascii_code && (m & kNeutralAsciiCodeMath) != 0u) {
                continue; // Explicitly preserve ASCII/Latin tokens inside Markdown backtick spans
            }
            if ((m & forbid) != 0u) {
                logits[i] += bias;
            }
        }
    }

private:
    ScriptFilterMode         mode_ = ScriptFilterMode::Auto;
    std::vector<std::string> pieces_;
    std::vector<uint8_t>     token_masks_;
    bool                     initialized_          = false;
    bool                     in_fenced_code_       = false;
    bool                     in_inline_code_       = false;
    bool                     in_tool_calls_        = false;
    uint32_t                 backtick_run_         = 0u;
};

// -----------------------------------------------------------------------------
// 4. `ThinkingAndToolGuard`: `--thinking-max-codeblocks`, 12-Gram Dual-Coda
//    Breaker, Tekken `[TOOL_CALLS]` Finite-Choice & Cut-Off Truncated-Call Guard
// -----------------------------------------------------------------------------
struct FiniteChoiceConstraint {
    std::string          field_name;
    std::vector<int32_t> allowed_token_ids;
};

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

struct ToolCallCleanupResult {
    std::string                 clean_text;
    std::vector<ParsedToolCall> valid_calls;
    bool                        had_truncated_tool_call = false;
    size_t                      dropped_truncated_count = 0u;
    bool                        all_calls_dropped       = false;
};

class ThinkingAndToolGuard {
public:
    static constexpr int kNGramLen      = 12;
    static constexpr int kRepeatTrigger = 3;

    struct Config {
        int32_t think_open_id           = kTekkenThinkOpenId;  // 32 (`[THINK]`)
        int32_t think_close_id          = kTekkenThinkCloseId; // 33 (`[/THINK]`)
        int32_t alt_think_open_id       = -1;                  // optional `<think>`
        int32_t alt_think_close_id      = -1;                  // optional `</think>`
        int32_t tool_calls_id           = kTekkenToolCallsId;  // 9 (`[TOOL_CALLS]`)
        int32_t eos_id                  = kTekkenEosId;        // 2 (`</s>`)
        int     thinking_max_codeblocks = 0;                   // 0 = unlimited; N > 0 closes thinking after N fenced code blocks
        int     max_think_tokens        = 8192;
        float   soft_wrap_ratio         = 0.85f;
        float   max_close_boost         = 6.0f;
        float   loop_close_boost        = 8.0f;
        float   codeblock_close_boost   = 24.0f;
        float   ngram_repeat_dampening  = -6.0f;
        int     lookback_window         = 512;
    };

    ThinkingAndToolGuard() = default;
    explicit ThinkingAndToolGuard(const Config& cfg) : cfg_(cfg) {}

    void set_config(const Config& cfg) noexcept { cfg_ = cfg; }
    const Config& config() const noexcept { return cfg_; }

    void set_vocab_pieces(const std::vector<std::string>& pieces) {
        pieces_ = pieces;
    }

    void reset(bool start_inside_think = false) noexcept {
        in_think_                  = start_inside_think;
        think_tokens_              = 0;
        thinking_codeblocks_       = 0;
        in_think_fence_            = false;
        backtick_run_              = 0u;
        codeblock_cap_triggered_   = false;
        consecutive_ngram_repeats_ = 0;
        dual_coda_repeats_         = 0;
        recent_tokens_.clear();
        think_text_tail_.clear();
    }

    void seed_from_prompt(const std::vector<int32_t>& prompt_ids) {
        reset(false);
        for (int32_t tid : prompt_ids) {
            observe_token(tid);
        }
    }

    void observe_token(int32_t token_id, std::string_view piece_override = {}) {
        const std::string_view piece = (!piece_override.empty())
            ? piece_override
            : ((token_id >= 0 && static_cast<size_t>(token_id) < pieces_.size())
                ? std::string_view(pieces_[static_cast<size_t>(token_id)])
                : std::string_view{});

        bool opened = (token_id == cfg_.think_open_id) ||
                      (cfg_.alt_think_open_id >= 0 && token_id == cfg_.alt_think_open_id);
        bool closed = (token_id == cfg_.think_close_id) ||
                      (cfg_.alt_think_close_id >= 0 && token_id == cfg_.alt_think_close_id);

        if (!piece.empty()) {
            think_text_tail_.append(piece);
            if (think_text_tail_.size() > 32u) {
                think_text_tail_.erase(0u, think_text_tail_.size() - 32u);
            }
            if (sampler_detail::contains_exact(piece, "[THINK]") ||
                sampler_detail::contains_exact(piece, "<think>") ||
                sampler_detail::contains_exact(think_text_tail_, "[THINK]") ||
                sampler_detail::contains_exact(think_text_tail_, "<think>")) {
                if (!in_think_) opened = true;
            }
            if (sampler_detail::contains_exact(piece, "[/THINK]") ||
                sampler_detail::contains_exact(piece, "</think>") ||
                sampler_detail::contains_exact(think_text_tail_, "[/THINK]") ||
                sampler_detail::contains_exact(think_text_tail_, "</think>")) {
                if (in_think_) closed = true;
            }
        }

        if (opened) {
            in_think_                = true;
            think_tokens_            = 0;
            thinking_codeblocks_     = 0;
            in_think_fence_          = false;
            backtick_run_            = 0u;
            codeblock_cap_triggered_ = false;
            think_text_tail_.clear();
        } else if (closed) {
            in_think_       = false;
            in_think_fence_ = false;
            backtick_run_   = 0u;
            think_text_tail_.clear();
        } else if (in_think_) {
            ++think_tokens_;
            if (!piece.empty()) {
                for (char ch : piece) {
                    if (ch == '`') {
                        ++backtick_run_;
                        if (backtick_run_ >= 3u) {
                            if (!in_think_fence_) {
                                in_think_fence_ = true;
                            } else {
                                in_think_fence_ = false;
                                ++thinking_codeblocks_;
                                if (cfg_.thinking_max_codeblocks > 0 &&
                                    thinking_codeblocks_ >= cfg_.thinking_max_codeblocks) {
                                    codeblock_cap_triggered_ = true;
                                }
                            }
                            backtick_run_ = 0u;
                        }
                    } else {
                        backtick_run_ = 0u;
                    }
                }
            }
        }

        recent_tokens_.push_back(token_id);
        if (static_cast<int>(recent_tokens_.size()) > cfg_.lookback_window) {
            recent_tokens_.erase(recent_tokens_.begin());
        }
        update_repeat_stats();
    }

    // Dual-coda 12-gram repetition detector:
    //   1) Strict / periodic 12-gram cycles (`>= 3` consecutive occurrences)
    //   2) Dual-coda alternating / shifted-stem 12-gram cycles (`[stem + coda_A][stem + coda_B]...`)
    // Returns primary and optional secondary continuation token IDs (`-1` if none).
    void detect_repeating_continuations(
        int32_t& out_primary_tok,
        int32_t& out_secondary_tok,
        int&     out_repeat_count
    ) const noexcept {
        out_primary_tok   = -1;
        out_secondary_tok = -1;
        out_repeat_count  = std::max(consecutive_ngram_repeats_, dual_coda_repeats_);
        if (out_repeat_count < kRepeatTrigger) return;

        const int n = static_cast<int>(recent_tokens_.size());
        if (n < 2 * kNGramLen) return;

        const int tail_start = n - kNGramLen;
        if (consecutive_ngram_repeats_ >= kRepeatTrigger) {
            for (int p = tail_start - kNGramLen; p >= 0; --p) {
                bool eq = true;
                for (int k = 0; k < kNGramLen; ++k) {
                    if (recent_tokens_[static_cast<size_t>(p + k)] !=
                        recent_tokens_[static_cast<size_t>(tail_start + k)]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    out_primary_tok = recent_tokens_[static_cast<size_t>(p + kNGramLen)];
                    break;
                }
            }
        }

        // Secondary coda check: match on the 10-token stem `[tail_start .. tail_start + 10)`
        // or `[tail_start - 1 .. tail_start + 11)` to catch dual-coda alternating loops
        if (dual_coda_repeats_ >= kRepeatTrigger) {
            const int stem_len = kNGramLen - 2; // 10-token stem + 2-token coda
            const int stem_start = n - stem_len;
            for (int p = stem_start - stem_len; p >= 0; --p) {
                bool eq = true;
                for (int k = 0; k < stem_len; ++k) {
                    if (recent_tokens_[static_cast<size_t>(p + k)] !=
                        recent_tokens_[static_cast<size_t>(stem_start + k)]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    const int32_t cand = recent_tokens_[static_cast<size_t>(p + stem_len)];
                    if (out_primary_tok < 0) {
                        out_primary_tok = cand;
                    } else if (cand != out_primary_tok && out_secondary_tok < 0) {
                        out_secondary_tok = cand;
                        break;
                    }
                }
            }
        }
    }

    void apply(float* logits, int vocab_size) const noexcept {
        if (logits == nullptr || vocab_size <= 0) return;

        // 1. `--thinking-max-codeblocks N` runaway thinking codeblock stopper + token budget ramp
        if (in_think_) {
            if (codeblock_cap_triggered_) {
                if (cfg_.think_close_id >= 0 && cfg_.think_close_id < vocab_size) {
                    logits[cfg_.think_close_id] += cfg_.codeblock_close_boost;
                }
                if (cfg_.alt_think_close_id >= 0 && cfg_.alt_think_close_id < vocab_size) {
                    logits[cfg_.alt_think_close_id] += cfg_.codeblock_close_boost;
                }
            } else if (cfg_.max_think_tokens > 0) {
                const int soft_start = static_cast<int>(
                    static_cast<float>(cfg_.max_think_tokens) * cfg_.soft_wrap_ratio
                );
                if (think_tokens_ >= soft_start) {
                    const int span = std::max(1, cfg_.max_think_tokens - soft_start);
                    const float frac = std::min(
                        1.0f, static_cast<float>(think_tokens_ - soft_start) / static_cast<float>(span)
                    );
                    if (cfg_.think_close_id >= 0 && cfg_.think_close_id < vocab_size) {
                        logits[cfg_.think_close_id] += frac * cfg_.max_close_boost;
                    }
                    if (cfg_.alt_think_close_id >= 0 && cfg_.alt_think_close_id < vocab_size) {
                        logits[cfg_.alt_think_close_id] += frac * cfg_.max_close_boost;
                    }
                }
            }
        }

        // 2. 12-gram dual-coda repetition breaker
        int32_t cont1 = -1;
        int32_t cont2 = -1;
        int     rep_count = 0;
        detect_repeating_continuations(cont1, cont2, rep_count);
        if (rep_count >= kRepeatTrigger) {
            const float mult = static_cast<float>(std::min(rep_count - kRepeatTrigger + 1, 4));
            if (cont1 >= 0 && cont1 < vocab_size) {
                logits[cont1] += cfg_.ngram_repeat_dampening * mult;
            }
            if (cont2 >= 0 && cont2 < vocab_size && cont2 != cont1) {
                logits[cont2] += cfg_.ngram_repeat_dampening * mult;
            }
            if (in_think_) {
                if (cfg_.think_close_id >= 0 && cfg_.think_close_id < vocab_size) {
                    logits[cfg_.think_close_id] += cfg_.loop_close_boost;
                }
                if (cfg_.alt_think_close_id >= 0 && cfg_.alt_think_close_id < vocab_size) {
                    logits[cfg_.alt_think_close_id] += cfg_.loop_close_boost;
                }
            }
        }
    }

    // Constrains `logits` to the allowed finite-choice token IDs (e.g. tool names / JSON enum values)
    static void apply_finite_choice_mask(
        float*                      logits,
        int                         vocab_size,
        const std::vector<int32_t>& allowed_ids
    ) noexcept {
        if (logits == nullptr || vocab_size <= 0 || allowed_ids.empty()) return;
        std::vector<uint8_t> allow(static_cast<size_t>(vocab_size), 0u);
        bool any_valid = false;
        for (int32_t id : allowed_ids) {
            if (id >= 0 && id < vocab_size) {
                allow[static_cast<size_t>(id)] = 1u;
                any_valid = true;
            }
        }
        if (!any_valid) return;
        for (int i = 0; i < vocab_size; ++i) {
            if (allow[static_cast<size_t>(i)] == 0u) {
                logits[i] = -std::numeric_limits<float>::infinity();
            }
        }
    }

    // Checks if `partial_tool_json` is currently expecting a finite-choice field value
    // (e.g. `"tool_name": "` or `"mode":"`) and applies the matching constraint.
    static bool apply_tool_json_finite_choice(
        float*                                     logits,
        int                                        vocab_size,
        std::string_view                           partial_tool_text,
        const std::vector<FiniteChoiceConstraint>& rules
    ) {
        if (logits == nullptr || vocab_size <= 0 || rules.empty()) return false;
        const size_t tc_pos = partial_tool_text.rfind("[TOOL_CALLS]");
        if (tc_pos == std::string_view::npos) return false;
        const std::string_view tail = partial_tool_text.substr(tc_pos);

        // Trim trailing whitespace and optional opening quote `"`
        size_t end = tail.size();
        while (end > 0u && (tail[end - 1u] == ' ' || tail[end - 1u] == '\t' ||
                            tail[end - 1u] == '\n' || tail[end - 1u] == '\r')) {
            --end;
        }
        if (end > 0u && tail[end - 1u] == '"') {
            --end;
            while (end > 0u && (tail[end - 1u] == ' ' || tail[end - 1u] == '\t')) --end;
        }
        if (end == 0u || tail[end - 1u] != ':') return false;
        --end;
        while (end > 0u && (tail[end - 1u] == ' ' || tail[end - 1u] == '\t')) --end;
        if (end == 0u || tail[end - 1u] != '"') return false;
        const size_t key_end = end - 1u;
        const size_t key_beg_q = tail.rfind('"', key_end - 1u);
        if (key_beg_q == std::string_view::npos) return false;
        const std::string_view field = tail.substr(key_beg_q + 1u, key_end - key_beg_q - 1u);

        for (const auto& rule : rules) {
            if (rule.field_name == field) {
                apply_finite_choice_mask(logits, vocab_size, rule.allowed_token_ids);
                return true;
            }
        }
        return false;
    }

    // Detects and cleanly drops any truncated / cut-off Tekken `[TOOL_CALLS]` payload
    // (supporting both Format A JSON array `[TOOL_CALLS][{...}, ...]` and Format B
    // compact repeated `[TOOL_CALLS]fn1{...}[TOOL_CALLS]fn2{...}`).
    static ToolCallCleanupResult parse_and_clean_tool_calls(std::string_view generated_text) {
        ToolCallCleanupResult res{};
        const std::string_view tag = "[TOOL_CALLS]";
        const size_t first_tag = generated_text.find(tag);
        if (first_tag == std::string_view::npos) {
            res.clean_text.assign(generated_text);
            return res;
        }

        const std::string_view prose_prefix = generated_text.substr(0u, first_tag);
        std::string_view rest = generated_text.substr(first_tag);

        auto skip_ws = [](std::string_view sv, size_t pos) -> size_t {
            while (pos < sv.size() &&
                   (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == '\n' || sv[pos] == '\r')) {
                ++pos;
            }
            return pos;
        };

        // Scans balanced JSON object `{...}` or array `[...]` starting at `start`
        // Returns `npos` if truncated / unclosed!
        auto scan_balanced = [](std::string_view sv, size_t start, char open_ch, char close_ch) -> size_t {
            if (start >= sv.size() || sv[start] != open_ch) return std::string_view::npos;
            int  depth  = 0;
            bool in_str = false;
            bool esc    = false;
            for (size_t i = start; i < sv.size(); ++i) {
                const char c = sv[i];
                if (in_str) {
                    if (esc) {
                        esc = false;
                    } else if (c == '\\') {
                        esc = true;
                    } else if (c == '"') {
                        in_str = false;
                    }
                    continue;
                }
                if (c == '"') {
                    in_str = true;
                } else if (c == open_ch) {
                    ++depth;
                } else if (c == close_ch) {
                    --depth;
                    if (depth == 0) return i + 1u;
                }
            }
            return std::string_view::npos;
        };

        auto extract_json_string_field = [](std::string_view obj, std::string_view key) -> std::string {
            const std::string needle = "\"" + std::string(key) + "\"";
            size_t p = obj.find(needle);
            if (p == std::string_view::npos) return {};
            p += needle.size();
            while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == ':')) ++p;
            if (p >= obj.size() || obj[p] != '"') return {};
            ++p;
            std::string out;
            bool esc = false;
            while (p < obj.size()) {
                const char c = obj[p++];
                if (esc) {
                    out.push_back(c);
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    return out;
                } else {
                    out.push_back(c);
                }
            }
            return {};
        };

        auto extract_json_object_field = [&](std::string_view obj, std::string_view key) -> std::string {
            const std::string needle = "\"" + std::string(key) + "\"";
            size_t p = obj.find(needle);
            if (p == std::string_view::npos) return {};
            p += needle.size();
            while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == ':')) ++p;
            if (p >= obj.size()) return {};
            if (obj[p] == '{') {
                const size_t end = scan_balanced(obj, p, '{', '}');
                if (end == std::string_view::npos) return {};
                return std::string(obj.substr(p, end - p));
            }
            return {};
        };

        const size_t after_first = skip_ws(rest, tag.size());
        if (after_first < rest.size() && rest[after_first] == '[') {
            // Format A: `[TOOL_CALLS][{...}, {...}]`
            size_t pos = skip_ws(rest, after_first + 1u);
            std::vector<std::string> raw_complete_objs;
            bool truncated = false;

            while (pos < rest.size()) {
                if (rest[pos] == ']') {
                    break;
                }
                if (rest[pos] == ',') {
                    pos = skip_ws(rest, pos + 1u);
                    continue;
                }
                if (rest[pos] != '{') {
                    truncated = true;
                    break;
                }
                const size_t obj_end = scan_balanced(rest, pos, '{', '}');
                if (obj_end == std::string_view::npos) {
                    truncated = true;
                    ++res.dropped_truncated_count;
                    break;
                }
                const std::string_view obj = rest.substr(pos, obj_end - pos);
                const std::string fname = extract_json_string_field(obj, "name");
                const std::string fargs = extract_json_object_field(obj, "arguments");
                if (fname.empty() || fargs.empty()) {
                    truncated = true;
                    ++res.dropped_truncated_count;
                    break;
                }
                res.valid_calls.push_back(ParsedToolCall{fname, fargs});
                raw_complete_objs.emplace_back(obj);
                pos = skip_ws(rest, obj_end);
            }

            if (pos >= rest.size()) {
                // Array itself was never closed with ']'
                truncated = true;
                if (res.dropped_truncated_count == 0u && raw_complete_objs.empty()) {
                    res.dropped_truncated_count = 1u;
                }
            }

            res.had_truncated_tool_call = truncated;
            res.clean_text.assign(prose_prefix);
            if (!raw_complete_objs.empty()) {
                res.clean_text.append(tag);
                res.clean_text.push_back('[');
                for (size_t i = 0u; i < raw_complete_objs.size(); ++i) {
                    if (i > 0u) res.clean_text.append(", ");
                    res.clean_text.append(raw_complete_objs[i]);
                }
                res.clean_text.push_back(']');
            } else if (truncated) {
                res.all_calls_dropped = true;
            }
            return res;
        }

        // Format B: `[TOOL_CALLS]fn1{...}[TOOL_CALLS]fn2{...}`
        size_t cur = 0u;
        std::string valid_segments;
        while (cur < rest.size()) {
            const size_t tpos = rest.find(tag, cur);
            if (tpos == std::string_view::npos) break;
            size_t p = skip_ws(rest, tpos + tag.size());
            const size_t name_start = p;
            while (p < rest.size() && rest[p] != '{' && rest[p] != '[' &&
                   rest[p] != ' ' && rest[p] != '\t' && rest[p] != '\n' && rest[p] != '\r') {
                ++p;
            }
            const std::string fname(rest.substr(name_start, p - name_start));
            p = skip_ws(rest, p);
            if (fname.empty() || p >= rest.size() || rest[p] != '{') {
                res.had_truncated_tool_call = true;
                ++res.dropped_truncated_count;
                break;
            }
            const size_t obj_end = scan_balanced(rest, p, '{', '}');
            if (obj_end == std::string_view::npos) {
                res.had_truncated_tool_call = true;
                ++res.dropped_truncated_count;
                break;
            }
            const std::string_view args = rest.substr(p, obj_end - p);
            res.valid_calls.push_back(ParsedToolCall{fname, std::string(args)});
            valid_segments.append(tag);
            valid_segments.append(fname);
            valid_segments.append(args);
            cur = obj_end;
        }

        res.clean_text.assign(prose_prefix);
        if (!valid_segments.empty()) {
            res.clean_text.append(valid_segments);
        } else if (res.had_truncated_tool_call) {
            res.all_calls_dropped = true;
        }
        return res;
    }

    bool in_think() const noexcept { return in_think_; }
    int  think_tokens() const noexcept { return think_tokens_; }
    int  thinking_codeblocks() const noexcept { return thinking_codeblocks_; }
    bool should_close_thinking() const noexcept { return in_think_ && codeblock_cap_triggered_; }
    int  consecutive_ngram_repeats() const noexcept { return consecutive_ngram_repeats_; }
    int  dual_coda_repeats() const noexcept { return dual_coda_repeats_; }

private:
    void update_repeat_stats() noexcept {
        consecutive_ngram_repeats_ = 0;
        dual_coda_repeats_         = 0;
        const int n = static_cast<int>(recent_tokens_.size());
        if (n < kNGramLen) return;

        // 1. Primary strict/periodic 12-gram check
        const int tail_start = n - kNGramLen;
        int contiguous = 1;
        int pos = tail_start - kNGramLen;
        while (pos >= 0) {
            bool eq = true;
            for (int k = 0; k < kNGramLen; ++k) {
                if (recent_tokens_[static_cast<size_t>(pos + k)] !=
                    recent_tokens_[static_cast<size_t>(tail_start + k)]) {
                    eq = false;
                    break;
                }
            }
            if (!eq) break;
            ++contiguous;
            pos -= kNGramLen;
        }
        consecutive_ngram_repeats_ = contiguous;

        if (contiguous < kRepeatTrigger) {
            for (int period = kNGramLen + 1; period <= 64 && tail_start - period >= 0; ++period) {
                int p_count = 1;
                int p_pos = tail_start - period;
                while (p_pos >= 0) {
                    bool eq = true;
                    for (int k = 0; k < kNGramLen; ++k) {
                        if (recent_tokens_[static_cast<size_t>(p_pos + k)] !=
                            recent_tokens_[static_cast<size_t>(tail_start + k)]) {
                            eq = false;
                            break;
                        }
                    }
                    if (!eq) break;
                    ++p_count;
                    p_pos -= period;
                }
                if (p_count >= kRepeatTrigger) {
                    consecutive_ngram_repeats_ = p_count;
                    break;
                }
            }
        }

        // 2. Dual-coda stem check: catches alternating 12-gram suffixes (`[stem_10 + coda_A][stem_10 + coda_B]...`)
        constexpr int kStemLen = kNGramLen - 2; // 10-token anchor stem + 2-token coda
        const int stem_start = n - kStemLen;
        int best_dual = 1;
        for (int period = kNGramLen; period <= 64 && stem_start - period >= 0; ++period) {
            int p_count = 1;
            int p_pos = stem_start - period;
            while (p_pos >= 0) {
                bool eq = true;
                for (int k = 0; k < kStemLen; ++k) {
                    if (recent_tokens_[static_cast<size_t>(p_pos + k)] !=
                        recent_tokens_[static_cast<size_t>(stem_start + k)]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq) break;
                ++p_count;
                p_pos -= period;
            }
            best_dual = std::max(best_dual, p_count);
            if (best_dual >= kRepeatTrigger) break;
        }
        dual_coda_repeats_ = best_dual;
    }

    Config                   cfg_{};
    std::vector<std::string> pieces_;
    bool                     in_think_                  = false;
    int                      think_tokens_              = 0;
    int                      thinking_codeblocks_       = 0;
    bool                     in_think_fence_            = false;
    uint32_t                 backtick_run_              = 0u;
    bool                     codeblock_cap_triggered_   = false;
    int                      consecutive_ngram_repeats_ = 0;
    int                      dual_coda_repeats_         = 0;
    std::vector<int32_t>     recent_tokens_;
    std::string              think_text_tail_;
};

} // namespace strata::nemochonk
