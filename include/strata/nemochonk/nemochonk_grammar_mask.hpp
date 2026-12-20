#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_grammar_mask.hpp
//
// Stage-1 JSON Schema Grammar Bitmask & Bit-Plane Pre-Filtered LM Head
// Evaluator for Strata NemoChonk:
//   1. `JsonSchemaGrammarMask`: compiles `GrammarMode::JsonObject` or
//      `JsonSchemaSpec` (`object` with ordered/required properties, types
//      `String`, `Number`, `Integer`, `Boolean`, `Null`, `Array`, `Enum`,
//      nested `Object`) into a `<= 128 B` trivially-copyable pushdown state
//      machine (`JsonGrammarState`) for O(1) speculative tree rollback.
//   2. Pre-indexes any `TekkenTokenizer` vocabulary (`up to 262,144+` tokens)
//      by first byte & character class so computing packed `uint64_t`
//      allowed-token bitmasks (`ceil(vocab_size / 64)` words) takes microseconds.
//   3. `BitplaneGrammarEvaluator`: executes `ProgressiveBitplaneLmHead`
//      Stage-1 `4b` or `6b` Cauchy-Schwarz upper bounds ONLY on grammar-legal
//      tokens, guaranteeing:
//        - `0` grammar-illegal tokens evaluated in Stage-2 (`stage2_evaluated_illegal == 0`),
//        - `0` false negatives among grammar-legal `min_p` survivors,
//        - `100%` exact legal-argmax parity vs full `S8_K` exact dot product.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_tekken.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. JSON Schema Specification & Compact Cloneable Pushdown State (< 128 B)
// -----------------------------------------------------------------------------
enum class GrammarMode : uint8_t {
    JsonObject = 0,
    JsonSchema = 1,
};

enum class JsonPropType : uint8_t {
    String  = 0,
    Number  = 1,
    Integer = 2,
    Boolean = 3,
    Null    = 4,
    Array   = 5,
    Enum    = 6,
    Object  = 7,
};

struct JsonSchemaProperty {
    std::string                     name;
    JsonPropType                    type            = JsonPropType::String;
    bool                            required        = true;
    JsonPropType                    array_item_type = JsonPropType::String;
    std::vector<std::string>        enum_values;
    std::vector<JsonSchemaProperty> nested_properties;
};

struct JsonSchemaSpec {
    std::vector<JsonSchemaProperty> properties;
    bool                            ordered                     = true;
    bool                            allow_additional_properties = false;
};

struct JsonStackFrame {
    uint32_t present_mask   = 0u;   // Bitmask of emitted properties (unordered mode)
    uint8_t  container_kind = 0u;   // 0 = Object, 1 = Array
    uint8_t  schema_idx     = 255u; // Index in compiled object table; 255 = generic object
    uint8_t  next_prop_idx  = 0u;   // Next property cursor in ordered mode
    uint8_t  active_prop    = 0u;   // Active property index (or array item_type)
};
static_assert(sizeof(JsonStackFrame) == 8u);

struct JsonGrammarState {
    static constexpr uint32_t kMaxDepth = 12u;

    JsonStackFrame frames[kMaxDepth]{}; // 96 bytes
    uint32_t       eligible_mask = 0u;  // +0x60: cached bitmask of eligible next properties
    uint16_t       trie_node     = 0u;  // +0x64: property or enum trie node cursor
    uint8_t        phase         = 0u;  // +0x66: internal JsonPhase
    uint8_t        sub_state     = 0u;  // +0x67: number / literal / escape / hex substate
    uint8_t        depth         = 0u;  // +0x68: active stack depth (0..kMaxDepth)
    uint8_t        active_type   = 0u;  // +0x69: JsonPropType or 255 = generic JSON value
    uint8_t        active_sub    = 0u;  // +0x6A: nested schema_idx / enum_idx / array_item_type
    uint8_t        utf8_rem      = 0u;  // +0x6B: remaining UTF-8 continuation bytes (0..3)
    uint8_t        utf8_mode     = 0u;  // +0x6C: continuation range constraint
    uint8_t        flags         = 0u;  // +0x6D: internal bitflags
    uint8_t        min_elig_idx  = 0u;  // +0x6E: ordered min eligible property index
    uint8_t        max_elig_idx  = 0u;  // +0x6F: ordered max eligible property index

    bool is_complete() const noexcept { return phase == 14u; }
    bool is_failed() const noexcept { return phase == 15u; }
    uint8_t current_phase() const noexcept { return phase; }
};
static_assert(sizeof(JsonGrammarState) <= 128u, "JsonGrammarState must be <= 128 bytes for O(1) tree rollback");
static_assert(std::is_trivially_copyable_v<JsonGrammarState>, "JsonGrammarState must be trivially copyable");

// -----------------------------------------------------------------------------
// 2. `JsonSchemaGrammarMask` (262K+ Pre-Indexed Packed `uint64_t` Bitmask)
// -----------------------------------------------------------------------------
class JsonSchemaGrammarMask {
public:
    enum class TokenCharClass : uint8_t {
        Whitespace    = 0,
        Quote         = 1,
        LBrace        = 2,
        RBrace        = 3,
        LBracket      = 4,
        RBracket      = 5,
        Colon         = 6,
        Comma         = 7,
        DigitOrMinus  = 8,
        TrueFalseNull = 9,
        IdentAscii    = 10,
        Other         = 11,
        kCount        = 12
    };

    JsonSchemaGrammarMask() = default;

    bool compile(
        const TekkenTokenizer& tok,
        GrammarMode            mode   = GrammarMode::JsonObject,
        const JsonSchemaSpec&  schema = JsonSchemaSpec{},
        std::string*           err    = nullptr
    );

    bool compile_from_json_schema_str(
        const TekkenTokenizer& tok,
        std::string_view       json_schema,
        bool                   ordered = true,
        std::string*           err     = nullptr
    );

    void clear() noexcept;

    bool     ready() const noexcept { return vocab_size_ > 0u && bitset_words_ > 0u; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    size_t   bitset_words() const noexcept { return bitset_words_; }
    int32_t  eos_token_id() const noexcept { return eos_id_; }
    GrammarMode mode() const noexcept { return mode_; }

    JsonGrammarState initial_state() const noexcept;

    bool step_byte(JsonGrammarState& state, uint8_t b) const noexcept;
    bool step_bytes(JsonGrammarState& state, std::string_view bytes) const noexcept;
    bool step_token(JsonGrammarState& state, int32_t token_id) const noexcept;

    bool is_token_allowed(const JsonGrammarState& state, int32_t token_id) const noexcept;

    // Populates `out_words` (`>= bitset_words()`) with packed 64-bit allowed-token
    // bitmask using pre-indexed first-byte & character-class buckets. Returns count
    // of legal tokens.
    size_t compute_allowed_bitset(
        const JsonGrammarState& state,
        uint64_t*               out_words,
        size_t                  num_words
    ) const noexcept;

    size_t compute_allowed_bitset(
        const JsonGrammarState& state,
        std::vector<uint64_t>&  out_words
    ) const;

    static bool is_bit_set(
        const uint64_t* words,
        uint32_t        vocab_size,
        int32_t         token_id
    ) noexcept {
        if (words == nullptr || token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size) {
            return false;
        }
        const size_t idx = static_cast<size_t>(token_id);
        return ((words[idx >> 6] >> (idx & 63u)) & 1ull) != 0ull;
    }

    static void apply_bitset_to_logits(
        const uint64_t* words,
        uint32_t        vocab_size,
        float*          logits
    ) noexcept {
        if (words == nullptr || logits == nullptr || vocab_size == 0u) return;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            if (((words[i >> 6] >> (i & 63u)) & 1ull) == 0ull) {
                logits[i] = neg_inf;
            }
        }
    }

    TokenCharClass token_char_class(int32_t token_id) const noexcept;
    size_t         bucket_size(uint8_t first_byte) const noexcept {
        return tokens_by_first_byte_[first_byte].size();
    }
    size_t         class_count(TokenCharClass cls) const noexcept {
        return class_counts_[static_cast<size_t>(cls)];
    }

private:
    struct TrieTransition {
        uint8_t  byte = 0u;
        uint16_t next = 0u;
    };

    struct ByteTrieNode {
        int32_t                     terminal_id = -1; // >= 0 for property index / enum terminal
        uint32_t                    prop_mask   = 0u;
        uint16_t                    min_prop    = UINT16_MAX;
        uint16_t                    max_prop    = 0u;
        std::vector<TrieTransition> edges;

        int32_t find_child(uint8_t b) const noexcept {
            for (const auto& e : edges) {
                if (e.byte == b) return static_cast<int32_t>(e.next);
            }
            return -1;
        }
    };

    struct CompiledProperty {
        std::string  name;
        JsonPropType type              = JsonPropType::String;
        bool         required          = true;
        JsonPropType array_item_type   = JsonPropType::String;
        uint8_t      nested_schema_idx = 255u; // 255 = generic object
        uint16_t     enum_trie_idx     = UINT16_MAX;
    };

    struct CompiledObjectSchema {
        bool                          ordered              = true;
        bool                          allow_additional     = false;
        uint32_t                      required_mask        = 0u;
        std::vector<CompiledProperty> properties;
        std::vector<ByteTrieNode>     prop_trie;
    };

    bool compile_object_schema(
        const JsonSchemaSpec& spec,
        uint8_t&              out_schema_idx,
        std::string*          err
    );
    uint16_t build_enum_trie(const std::vector<std::string>& values);
    void     index_vocabulary(const TekkenTokenizer& tok);
    void     refresh_object_eligibility(JsonGrammarState& st) const noexcept;
    bool     can_close_top_object(const JsonGrammarState& st) const noexcept;
    bool     can_add_another_prop(const JsonGrammarState& st) const noexcept;
    bool     enter_value_byte(JsonGrammarState& st, uint8_t b) const noexcept;
    bool     finish_value_and_redispatch(JsonGrammarState& st, uint8_t b) const noexcept;
    bool     step_byte_internal(JsonGrammarState& st, uint8_t b, bool mid_token) const noexcept;
    bool     step_token_internal(JsonGrammarState& state, int32_t token_id) const noexcept;

    GrammarMode mode_         = GrammarMode::JsonObject;
    uint32_t    vocab_size_   = 0u;
    size_t      bitset_words_ = 0u;
    int32_t     eos_id_       = -1;

    std::vector<CompiledObjectSchema>       obj_schemas_;
    std::vector<std::vector<ByteTrieNode>>  enum_tries_;

    // Flat token byte storage copied from TekkenTokenizer for cache-local scanning
    std::string           token_arena_;
    std::vector<uint32_t> token_offsets_;
    std::vector<uint8_t>  token_classes_;
    std::vector<uint8_t>  token_flags_;
    std::vector<uint8_t>  token_is_special_;

    std::array<std::vector<uint32_t>, 256> tokens_by_first_byte_;
    std::array<size_t, static_cast<size_t>(TokenCharClass::kCount)> class_counts_{};

    // Precomputed static packed masks & narrow edge lists for microsecond bitmask construction
    std::vector<uint64_t> mask_pure_ws_;
    std::vector<uint64_t> mask_pure_string_safe_;
    std::vector<uint64_t> mask_pure_digits_;
    std::vector<uint32_t> string_edge_tokens_;
    std::vector<uint32_t> digit_mixed_tokens_;
};

// -----------------------------------------------------------------------------
// 3. `BitplaneGrammarEvaluator` (Stage-1 Grammar Pre-Filtered Bit-Plane Head)
// -----------------------------------------------------------------------------
struct GrammarBitplaneEvalStats {
    BitplaneMode mode_used                   = BitplaneMode::Mode1_4b4b;
    size_t       vocab_rows                  = 0u;
    size_t       grammar_legal_rows          = 0u;
    size_t       stage1_evaluated_rows       = 0u;
    size_t       stage1_skipped_illegal_rows = 0u;
    size_t       stage2_evaluated_rows       = 0u;
    size_t       stage2_evaluated_illegal    = 0u; // Proven 0!
    int32_t      legal_argmax_token          = -1;
    float        legal_argmax_logit          = -std::numeric_limits<float>::infinity();
    double       bitmask_build_us            = 0.0;
    double       eval_us                     = 0.0;
    double       pass2_fraction_of_vocab     = 0.0;
    double       pass2_fraction_of_legal     = 0.0;
};

class BitplaneGrammarEvaluator {
public:
    // Evaluates Stage-1 (`4b` or `6b`) Cauchy-Schwarz upper bounds ONLY on
    // tokens with grammar bit `1`, and Stage-2 exact `S8_K` residual ONLY on
    // legal `min_p` survivors (`stage2_evaluated_illegal == 0`).
    static GrammarBitplaneEvalStats evaluate_with_bitset(
        const ProgressiveBitplaneLmHead& head,
        const float*                     h,
        const uint64_t*                  allowed_bitset,
        size_t                           bitset_words,
        float*                           out_logits,
        std::vector<uint8_t>&            pass2_mask,
        float                            min_p       = 0.005f,
        float                            temperature = 1.0f,
        BitplaneMode                     mode        = BitplaneMode::Mode1_4b4b
    );

    static GrammarBitplaneEvalStats evaluate_with_state(
        const ProgressiveBitplaneLmHead& head,
        const float*                     h,
        const JsonSchemaGrammarMask&     grammar,
        const JsonGrammarState&          state,
        float*                           out_logits,
        std::vector<uint8_t>&            pass2_mask,
        std::vector<uint64_t>&           scratch_bitset,
        float                            min_p       = 0.005f,
        float                            temperature = 1.0f,
        BitplaneMode                     mode        = BitplaneMode::Mode1_4b4b
    );

    // Proves 0 illegal Stage-2 evaluations, 0 missed legal `min_p` survivors,
    // and 100% legal-argmax parity against exact `s8k_row_exact_dot_fp32`.
    static bool verify_legal_argmax_parity(
        const ProgressiveBitplaneLmHead& head,
        const uint8_t*                   s8k_raw,
        const float*                     h,
        const uint64_t*                  allowed_bitset,
        size_t                           bitset_words,
        float                            min_p,
        float                            temperature,
        BitplaneMode                     mode,
        GrammarBitplaneEvalStats*        out_stats = nullptr
    );
};

} // namespace strata::nemochonk
