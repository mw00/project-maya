// tests/ds4_rsd_vocab_test.cpp - Unit tests for RsdVocab (RFC-8259 unescaping, GPT-2 ByteLevel
// including Cyrillic UTF-8, SentencePiece Metaspace, tokenizer.json + vocab.json + token_type.json
// overlay, fail-closed missing files) and 2-pass ThinkState (interleaved tool-thinking + DSML
// live closing + quoted <think> latch).
#include "ds4_rsd_vocab.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace maya::ds4;

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++fails; } \
} while (0)

static void write_txt(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f.write(s.data(), (std::streamsize) s.size());
}

int main() {
    // 1. RFC-8259 JSON unescaping + surrogate pair (U+1F600 = \uD83D\uDE00)
    {
        std::string js = "\"a\\\"b\\\\c\\n\\t\\u0041\\uD83D\\uDE00\"";
        size_t pos = 0;
        std::string out;
        CHECK(RsdVocab::parse_json_string(js, pos, out), "parse_json_string");
        CHECK(out == std::string("a\"b\\c\n\tA\xF0\x9F\x98\x80"), "surrogate + escape match");
    }

    // 2. GPT-2 ByteLevel decoding: space (Ġ=U+0120), newline (Ċ=U+010A), and Russian Cyrillic "привет"
    // UTF-8 of "привет": D0 BF D1 80 D0 B8 D0 B2 D0 B5 D1 82.
    // Under GPT-2 bytes_to_unicode: D0..FF are direct (U+00D0..U+00FF); 80..9F map to U+0122..U+0141 (0x7F -> U+0121).
    // Check 0x80 -> U+0122 (C4 A2), 0x82 -> U+0124 (C4 A4), 0xD0 -> U+00D0 (C3 90), 0xBF -> U+00BF (C2 BF),
    // 0xD1 -> U+00D1 (C3 91), 0xB8 -> U+00B8 (C2 B8), 0xB2 -> U+00B2 (C2 B2), 0xB5 -> U+00B5 (C2 B5).
    {
        std::string enc = "\xC4\xA0\xC3\x90\xC2\xBF\xC3\x91\xC4\xA2\xC3\x90\xC2\xB8\xC3\x90\xC2\xB2\xC3\x90\xC2\xB5\xC3\x91\xC4\xA4\xC4\x8A";
        std::string dec = RsdVocab::decode_byte_level(enc);
        std::string expected = " \xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82\n";
        CHECK(dec == expected, "GPT-2 ByteLevel Cyrillic UTF-8 exact decode");
        uint16_t fl = RsdVocab::classify_bytes(dec, false);
        CHECK(fl == 0u, "Cyrillic prose with space/newline must trigger ZERO ASCII guard bits");
    }

    // 3. Synthetic converted maya-ds4 pack (tokenizer.json with empty added_tokens + token_type.json overlay)
    const fs::path tmp = fs::temp_directory_path() / "maya_rsd_vocab_test_pack";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    {
        // Build minimal tokenizer.json + token_type.json mirroring live DeepSeek-V4.1-Flash pack
        std::string tj = R"({
            "decoder": null,
            "added_tokens": [],
            "model": {
                "vocab": {
                    "<｜end▁of▁sentence｜>": 0,
                    "<｜User｜>": 1,
                    "<｜Assistant｜>": 2,
                    "<think>": 3,
                    "</think>": 4,
                    "｜DSML｜": 5,
                    "<｜tool▁outputs▁end｜>": 6,
                    "Ġhello": 7,
                    "Ġ42": 8,
                    "foo_bar": 9,
                    ".cpp": 10,
                    "Ġ.": 11,
                    "```": 12,
                    "`": 13,
                    "\"": 14,
                    "'t": 15,
                    "Ġ+=": 16,
                    "Ġ(": 17,
                    "</tool_result>": 18,
                    "Ċ": 19,
                    "Ġworld": 20,
                    "Ġthe": 21,
                    "Ġand": 22,
                    "Ġis": 23,
                    "Ġa": 24,
                    "Ġto": 25,
                    "Ġof": 26,
                    "Ġin": 27,
                    "Ġfor": 28,
                    "Ġon": 29
                }
            }
        })";
        write_txt(tmp / "tokenizer/tokenizer.json", tj);
        // token_type: 0..6 are control/special (3/4), 7..29 normal (1)
        write_txt(tmp / "tokenizer/token_type.json",
                  "[3,4,4,4,4,4,4,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]");

        RsdVocab v;
        std::string warn;
        CHECK(v.load_from_pack(tmp.string(), 30, -1, -1, &warn), "load synthetic pack");
        CHECK(v.ok, "vocab ok");
        CHECK(v.byte_level_bpe, "auto-detected ByteLevel BPE");
        CHECK(v.think_open_id == 3 && v.think_end_id == 4, "think_open/end resolved");
        CHECK((v.flags[5] & kRsdGuardSpecial) != 0, "DSML locked special via token_type==4");
        CHECK((v.role[5] & kRsdRoleLiveClose) != 0, "DSML has LiveClose role");
        CHECK((v.role[6] & kRsdRoleToolOutEnd) != 0, "tool_outputs_end has ToolOutEnd role");
        CHECK(v.flags[7] == 0u, "' hello' has no guard bits");
        CHECK((v.flags[8] & kRsdGuardDigit) != 0, "' 42' flagged digit");
        CHECK((v.flags[9] & kRsdGuardIdent) != 0, "'foo_bar' flagged ident");
        CHECK((v.flags[10] & kRsdGuardIdent) != 0, "'.cpp' leading-dot flagged ident");
        CHECK((v.flags[11] & kRsdGuardIdent) == 0, "' .' sentence dot NOT flagged ident");
        CHECK((v.flags[12] & kRsdGuardFence) != 0 && (v.flags[12] & kRsdGuardTick) != 0, "triple tick flagged fence+tick");
        CHECK((v.flags[16] & kRsdGuardCodeOp) != 0, "'+=' flagged code_op");
        CHECK((v.flags[17] & kRsdGuardSoftPunct) != 0 && (v.flags[17] & kRsdGuardCodeOp) == 0, "'(' soft_punct only");

        // 4. ThinkState 2-pass consistency:
        // Case A: restored turn with quoted <think> AFTER </think> MUST keep in_think == false!
        // Tokens: [User(1), hello(7), Assistant(2), <think>(3), hello(7), </think>(4), world(20), <think>(3), world(20)]
        std::vector<int32_t> tA = {1, 7, 2, 3, 7, 4, 20, 3, 20};
        ThinkState st;
        st.reinit(v, tA.data(), (int64_t) tA.size(), 1);
        CHECK(!st.in_think && st.think_closed, "Case A: quoted <think> after </think> stays closed");

        // Case B: interleaved tool-thinking via special <｜tool▁outputs▁end｜>(6) -> new <think>(3)
        std::vector<int32_t> tB = {2, 3, 7, 4, 5, 20, 6, 3, 7};
        st.reinit(v, tB.data(), (int64_t) tB.size(), 2);
        CHECK(st.in_think && !st.think_closed, "Case B: interleaved tool_outputs_end resets think_closed -> new <think> active");

        // Case C: interleaved tool-thinking via literal </tool_result>(18) inside prompt Pass 2 -> new <think>(3)
        std::vector<int32_t> tC = {2, 3, 7, 4, 5, 20, 18, 3, 7};
        st.reinit(v, tC.data(), (int64_t) tC.size(), 3);
        CHECK(st.in_think && !st.think_closed, "Case C: literal </tool_result> in prompt re-enables post-tool <think>");

        // Case D: live DSML(5) without </think> immediately shuts down in_think & latches think_closed
        st.sync_to(v, tC.data(), (int64_t) tC.size(), 5, 3);
        CHECK(!st.in_think && st.think_closed, "Case D: live DSML closes in_think and latches think_closed");
        // Live </tool_result>(18) during generation must NOT reset think_closed!
        st.step_token(v, 18, false);
        st.step_token(v, 3, false);
        CHECK(!st.in_think && st.think_closed, "Case D2: live </tool_result> does NOT reopen in_think");

        // Case E: cancelled earlier turn with unclosed <think> followed by new User + Assistant non-thinking turn
        std::vector<int32_t> tE = {1, 7, 2, 3, 7, 1, 20, 2, 20};
        st.reinit(v, tE.data(), (int64_t) tE.size(), 4);
        CHECK(!st.in_think && !st.think_closed, "Case E: unclosed <think> in earlier turn does NOT leak across User/Assistant");
    }

    // 4b. Standard HF key order: added_tokens BEFORE model.vocab + lowercase <|assistant|> + UTF-8 separated ticks
    {
        const fs::path hf = fs::temp_directory_path() / "maya_rsd_vocab_hf_order";
        fs::remove_all(hf, ec);
        std::string hfj = R"({
            "added_tokens": [
                {"id": 0, "content": "<|end_of_text|>", "special": true},
                {"id": 1, "content": "<|assistant|>", "special": true},
                {"id": 2, "content": "<think>", "special": true},
                {"id": 3, "content": "</think>", "special": true}
            ],
            "decoder": {"type": "ByteLevel"},
            "model": {
                "vocab": {
                    "<|end_of_text|>": 0,
                    "<|assistant|>": 1,
                    "Ġ<think>": 2,
                    "</think>": 3,
                    "Ġok": 4
                }
            }
        })";
        write_txt(hf / "tokenizer/tokenizer.json", hfj);
        RsdVocab vh;
        std::string w;
        CHECK(vh.load_from_pack(hf.string(), 5, -1, -1, &w), "HF added_tokens before model.vocab loads");
        CHECK(vh.token_bytes(2) == "<think>" && vh.think_open_id == 2 && vh.think_end_id == 3, "added_tokens not overwritten by model.vocab");
        CHECK((vh.role[1] & kRsdRoleTurnDelim) != 0, "lowercase <|assistant|> classified TurnDelim");
        CHECK((vh.role[0] & kRsdRoleLiveClose) != 0, "<|end_of_text|> classified LiveClose");
        // Live TurnDelim closes in_think
        ThinkState ts;
        std::vector<int32_t> seq = {1, 2, 4};
        ts.reinit(vh, seq.data(), 3, 1);
        CHECK(ts.in_think, "in_think active");
        ts.step_token(vh, 1, false);
        CHECK(!ts.in_think && ts.think_closed, "live TurnDelim closes in_think");
        // Backticks separated by UTF-8 bytes must NOT trigger kRsdGuardFence
        CHECK(RsdVocab::looks_like_special_text("\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C"), "looks_like_special_text raw UTF-8 DSML");
        uint16_t tf = RsdVocab::classify_bytes("`\xD0\xB0``", false);
        CHECK((tf & kRsdGuardTick) != 0 && (tf & kRsdGuardFence) == 0, "UTF-8 byte resets backtick run");
        fs::remove_all(hf, ec);
    }

    // 5. Fail-closed test on empty directory
    {
        const fs::path empty_dir = fs::temp_directory_path() / "maya_rsd_vocab_empty";
        fs::remove_all(empty_dir, ec);
        fs::create_directories(empty_dir);
        RsdVocab v;
        std::string warn;
        CHECK(!v.load_from_pack(empty_dir.string(), 100, -1, -1, &warn), "fail-closed on missing tokenizer");
        CHECK(!v.ok && !warn.empty(), "vocab not ok and warning populated");
        fs::remove_all(empty_dir, ec);
    }
    fs::remove_all(tmp, ec);

    if (fails == 0) {
        std::printf("ds4_rsd_vocab_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_rsd_vocab_test: %d FAILURES\n", fails);
    return 1;
}
