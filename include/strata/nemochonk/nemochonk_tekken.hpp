#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_tekken.hpp
//
// Tier 2 Native Tekken BPE Tokenizer, Streaming UTF-8 Detokenizer, and
// OpenAI-Compatible Tekken Chat / Tool-Call Formatter & Parser for Strata
// NemoChonk (`NemoChonk-Nano-95B-A7B`, `131,072` & `262,144`+ dynamic vocabs).
//
// Features:
//   - Dynamic `vocab_size` (no `131,072` cap: supports `262,144+` production
//     Tekken vocabularies and small synthetic vocabs alike).
//   - Loads from:
//       1) Mistral `tekken.json` (`config`, `special_tokens`, `vocab` with
//          base64 `token_bytes` or `token_str`),
//       2) `.strata` Section-0 / Section-2 embedded JSON or binary `"STKN"`
//          tokenizer blobs (`load_from_json_bytes`),
//       3) `make_synthetic_tekken(vocab_size)` with canonical control IDs,
//          all 256 single-byte fallbacks, and programming/JSON BPE merges.
//   - Exact special-token trie splitting + Tekken pre-tokenizer + O(N log N)
//     priority-queue lowest-rank BPE merge + guaranteed 256-byte fallback.
//   - `Utf8StreamDetokenizer`: per-slot incremental byte buffer emitting ONLY
//     complete valid UTF-8 codepoint sequences across split multi-byte tokens.
//   - `TekkenChatFormatter`: formats OpenAI `ChatMessage` lists + tool schemas
//     and parses `{reasoning_content, content, tool_calls[]}` cleanly.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Canonical Tekken Special Token IDs (Dynamically Overridden on Load)
// -----------------------------------------------------------------------------
struct TekkenSpecialIds {
    int32_t unk               = 0;
    int32_t bos               = 1;
    int32_t eos               = 2;
    int32_t inst_open         = 3;
    int32_t inst_close        = 4;
    int32_t avail_tools_open  = 5;
    int32_t avail_tools_close = 6;
    int32_t tool_results_open = 7;
    int32_t tool_results_close = 8;
    int32_t tool_calls        = 9;
    int32_t img               = 10;
    int32_t img_break         = 12;
    int32_t img_end           = 13;
    int32_t sys_open          = 17;
    int32_t sys_close         = 18;
    int32_t think_open        = 20;
    int32_t think_close       = 21;
};

// -----------------------------------------------------------------------------
// 2. `TekkenTokenizer` (Dynamic `131K / 262K+` Byte-Level BPE)
// -----------------------------------------------------------------------------
class TekkenTokenizer {
public:
    static constexpr uint8_t kBinaryMagic[8] = {'S', 'T', 'K', 'N', '\x01', '\0', '\0', '\0'};

    TekkenTokenizer() = default;

    // Builds a deterministic self-contained Tekken vocabulary of arbitrary
    // `vocab_size` (>= 280; default 2048; supports 131072, 262144, etc.) with
    // canonical special tokens, all 256 byte fallbacks, and JSON/code merges.
    static TekkenTokenizer make_synthetic_tekken(uint32_t vocab_size = 2048u);

    bool load_from_file(const std::string& path, std::string* err = nullptr);
    bool load_from_json_bytes(const uint8_t* data, size_t len, std::string* err = nullptr);
    bool load_from_json_str(std::string_view json, std::string* err = nullptr);
    bool load_from_binary_bytes(const uint8_t* data, size_t len, std::string* err = nullptr);
    std::vector<uint8_t> serialize_binary() const;

    void clear() noexcept;

    bool     ready() const noexcept { return vocab_size_ > 0u && has_full_byte_fallback_; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t num_special_tokens() const noexcept { return num_special_tokens_; }
    const std::string&      version() const noexcept { return version_; }
    const std::string&      pattern() const noexcept { return pattern_; }
    const TekkenSpecialIds& special_ids() const noexcept { return special_; }

    bool is_special_token(int32_t token_id) const noexcept {
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) return false;
        return is_special_[static_cast<size_t>(token_id)] != 0u;
    }

    std::string_view token_bytes(int32_t token_id) const noexcept {
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) return {};
        const size_t idx = static_cast<size_t>(token_id);
        const uint32_t off = byte_offsets_[idx];
        const uint32_t end = byte_offsets_[idx + 1u];
        return std::string_view(byte_arena_.data() + off, end - off);
    }

    uint32_t token_rank(int32_t token_id) const noexcept {
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
            return UINT32_MAX;
        }
        return ranks_[static_cast<size_t>(token_id)];
    }

    int32_t byte_token_id(uint8_t byte_val) const noexcept {
        return byte_to_id_[byte_val];
    }

    int32_t find_token(std::string_view raw_bytes) const noexcept;
    int32_t find_special_token(std::string_view special_str) const noexcept;

    std::vector<int32_t> encode(
        std::string_view text,
        bool             add_bos       = false,
        bool             add_eos       = false,
        bool             parse_special = true
    ) const;

    std::string decode(
        const int32_t* tokens,
        size_t         count,
        bool           skip_special_tokens = false
    ) const;

    std::string decode(
        const std::vector<int32_t>& tokens,
        bool                        skip_special_tokens = false
    ) const {
        return decode(tokens.data(), tokens.size(), skip_special_tokens);
    }

    std::string decode_token(int32_t token_id, bool skip_special_tokens = false) const {
        return decode(&token_id, 1u, skip_special_tokens);
    }

    std::vector<std::string> export_vocab_pieces() const;

private:
    struct SpecialTrieNode {
        int32_t children[256];
        int32_t token_id = -1;
        SpecialTrieNode() noexcept {
            for (int i = 0; i < 256; ++i) children[i] = -1;
        }
    };

    void finalize_tables();
    void build_special_trie();
    void bpe_encode_slice(std::string_view slice, std::vector<int32_t>& out) const;
    void resolve_special_ids_from_vocab();
    void init_empty_vocab(uint32_t vocab_size, uint32_t num_special);

    uint32_t         vocab_size_             = 0u;
    uint32_t         num_special_tokens_     = 0u;
    uint32_t         digit_max_len_          = 1u;
    bool             has_full_byte_fallback_ = false;
    std::string      version_                = "n4-v6";
    std::string      pattern_;
    TekkenSpecialIds special_{};

    // Contiguous token byte storage for cache-friendly O(1) lookup across 262K+ vocabs
    std::string           byte_arena_;
    std::vector<uint32_t> byte_offsets_;
    std::vector<uint32_t> ranks_;
    std::vector<uint8_t>  is_special_;
    uint32_t              max_bpe_token_len_ = 0u;

    // Open-addressing flat hash map: raw token bytes -> non-special token ID
    std::vector<int32_t>  hash_slots_;
    uint32_t              hash_mask_ = 0u;
    int32_t               byte_to_id_[256]{};

    // Trie for O(N) longest-match special token splitting
    std::vector<SpecialTrieNode> special_trie_;
    bool                         special_start_byte_[256]{};
};

// -----------------------------------------------------------------------------
// 3. `Utf8StreamDetokenizer` (Zero-U+FFFD Streaming Multi-Byte UTF-8 Buffer)
// -----------------------------------------------------------------------------
class Utf8StreamDetokenizer {
public:
    Utf8StreamDetokenizer() = default;

    void reset() noexcept { pending_.clear(); }

    // Feeds incremental raw bytes from a token and emits ONLY complete valid
    // UTF-8 codepoint sequences, holding trailing 1..3 incomplete lead/continuation
    // bytes until completing bytes arrive.
    std::string push_bytes(std::string_view bytes);

    std::string push_token(
        int32_t                token_id,
        const TekkenTokenizer& tok,
        bool                   skip_special_tokens = true
    );

    // Flushes any remaining incomplete bytes at end-of-stream with U+FFFD.
    std::string flush();

    size_t pending_byte_count() const noexcept { return pending_.size(); }
    bool   has_pending() const noexcept { return !pending_.empty(); }

private:
    std::string pending_;
};

// -----------------------------------------------------------------------------
// 4. OpenAI-Compatible `TekkenChatFormatter` & Assistant Response Parser
// -----------------------------------------------------------------------------
struct ChatToolCall {
    std::string id;
    std::string type = "function";
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string               role;              // "system", "user", "assistant", "tool"
    std::string               content;
    std::string               reasoning_content; // optional assistant thinking trace
    std::vector<ChatToolCall> tool_calls;        // optional assistant tool calls
    std::string               tool_call_id;      // optional for role == "tool"
    std::string               name;              // optional tool name
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json; // JSON Schema object text
};

struct ParsedAssistantResponse {
    std::string               reasoning_content;
    std::string               content;
    std::vector<ChatToolCall> tool_calls;
    bool                      has_reasoning      = false;
    bool                      has_tool_calls     = false;
    bool                      reasoning_unclosed = false;
};

struct ChatFormatOptions {
    bool add_bos               = true;
    bool add_generation_prompt = true;
    bool start_thinking        = false;
};

class TekkenChatFormatter {
public:
    static std::vector<int32_t> format_prompt_tokens(
        const TekkenTokenizer&           tok,
        const std::vector<ChatMessage>&  messages,
        const std::vector<ToolDefinition>& tools = {},
        const ChatFormatOptions&         opts  = ChatFormatOptions{}
    );

    static std::string format_prompt_text(
        const TekkenTokenizer&           tok,
        const std::vector<ChatMessage>&  messages,
        const std::vector<ToolDefinition>& tools = {},
        const ChatFormatOptions&         opts  = ChatFormatOptions{}
    );

    static ParsedAssistantResponse parse_assistant_output(std::string_view raw_assistant_text);

    static ParsedAssistantResponse parse_assistant_tokens(
        const TekkenTokenizer& tok,
        const int32_t*         tokens,
        size_t                 count
    );
};

} // namespace strata::nemochonk
