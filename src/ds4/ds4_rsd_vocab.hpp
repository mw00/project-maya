// src/ds4/ds4_rsd_vocab.hpp - Universal fail-closed tokenizer loader and UTF-8 token-class table
// for <think>-scoped Guarded RSD. Zero hardcoded model token IDs.
//
// Resolution order:
//   1. <pack>/tokenizer/tokenizer.json (model.vocab, decoder.type, added_tokens [raw UTF-8, special:true])
//      falling back to <pack>/tokenizer/vocab.json if tokenizer.json is absent or lacks model.vocab.
//   2. Overlay <pack>/tokenizer/token_type.json whenever present (converted maya-ds4 packs carry exact
//      GGUF token_type flags: 3 = control, 4 = user-defined special -> raw UTF-8 + locked Bit 0).
//   3. Fail-closed: if neither vocab source exists or think_open/think_end cannot be resolved (and no
//      explicit override IDs were passed), `ok == false` and RSD stays disabled.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace maya::ds4 {

// Configurable token-class guard bitmask (uint16_t per vocab entry, ~256 KB for 129K vocab).
enum RsdGuardBit : uint16_t {
    kRsdGuardSpecial   = 1u << 0,  // locked ON: control/special tokens, think/DSML/tool/EOS
    kRsdGuardFence     = 1u << 1,  // triple-backtick markdown code fences
    kRsdGuardTick      = 1u << 2,  // single/double inline backticks
    kRsdGuardDQuote    = 1u << 3,  // double quotes and triple double quotes
    kRsdGuardSQuote    = 1u << 4,  // single quotes (contraction-aware) and triple single quotes
    kRsdGuardDigit     = 1u << 5,  // ASCII 0-9
    kRsdGuardCodeOp    = 1u << 6,  // {}[]=<>+*/\|&^%~@$#
    kRsdGuardSoftPunct = 1u << 7,  // ():;-! (ablated separately from code_op)
    kRsdGuardIdent     = 1u << 8,  // _, /, \, ::, ->, internal camelCase (aB), .alnum
};

constexpr uint16_t kRsdGuardsDefault =
    kRsdGuardSpecial | kRsdGuardFence | kRsdGuardTick | kRsdGuardDQuote |
    kRsdGuardSQuote | kRsdGuardDigit | kRsdGuardCodeOp | kRsdGuardIdent;

// Per-token semantic role bits for Layer 2 (<think> / turn / DSML / tool-output state machine).
enum RsdRoleBit : uint8_t {
    kRsdRoleNone        = 0,
    kRsdRoleThinkOpen   = 1u << 0,  // <think>
    kRsdRoleThinkClose  = 1u << 1,  // </think>
    kRsdRoleLiveClose   = 1u << 2,  // DSML / tool_call / function_call / <｜answer｜> / EOS -> latch think_closed
    kRsdRoleTurnDelim   = 1u << 3,  // <｜User｜>, <｜Assistant｜>, <｜System｜>, <|EOT|>, <|im_start|>, <|im_end|>, EOS
    kRsdRoleToolOutEnd  = 1u << 4,  // special tool_outputs_end / tool_output_end / </tool_response> / </tool_result>
};

struct RsdVocab {
    bool ok = false;
    int vocab_size = 0;
    int think_open_id = -1;
    int think_end_id = -1;
    bool byte_level_bpe = false;
    bool spm_metaspace = false;

    std::vector<uint16_t> flags;        // [vocab_size] RsdGuardBit mask
    std::vector<uint8_t>  role;         // [vocab_size] RsdRoleBit mask
    std::vector<uint32_t> str_off;      // [vocab_size + 1] offsets into raw UTF-8 decoded `str_pool`
    std::string           str_pool;     // concatenated raw UTF-8 token bytes for FSM transitions

    std::string token_bytes(int id) const {
        if (id < 0 || id >= vocab_size || (size_t) (id + 1) >= str_off.size()) return {};
        return str_pool.substr(str_off[(size_t) id], str_off[(size_t) id + 1] - str_off[(size_t) id]);
    }
    const char* token_data(int id, size_t& len) const {
        if (id < 0 || id >= vocab_size || (size_t) (id + 1) >= str_off.size()) { len = 0; return ""; }
        const uint32_t a = str_off[(size_t) id], b = str_off[(size_t) id + 1];
        len = (size_t) (b - a);
        return str_pool.data() + a;
    }

    // ---- Internal RFC-8259 JSON & GPT-2 ByteLevel helpers ----
    static inline void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back((char) cp);
        } else if (cp <= 0x7FFu) {
            out.push_back((char) (0xC0u | (cp >> 6)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char) (0xE0u | (cp >> 12)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back((char) (0xF0u | (cp >> 18)));
            out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        }
    }

    static inline bool ascii_digit(char c) { return c >= '0' && c <= '9'; }
    static inline bool ascii_alnum(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
    static inline int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    static inline bool parse_hex4(const std::string& s, size_t pos, uint32_t& out) {
        if (pos + 4 > s.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(s[pos + (size_t) i]);
            if (h < 0) return false;
            v = (v << 4) | (uint32_t) h;
        }
        out = v;
        return true;
    }

    // Parse an RFC-8259 JSON string starting at s[pos] == '"', advancing pos past closing '"'.
    static bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
        out.clear();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos >= s.size()) return false;
            char esc = s[pos++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(s, pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= s.size() &&
                        s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(s, pos + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(esc); break;
            }
        }
        return false;
    }

    static inline void skip_ws(const std::string& s, size_t& pos) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }

    static bool skip_json_value(const std::string& s, size_t& pos) {
        skip_ws(s, pos);
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            std::string tmp;
            return parse_json_string(s, pos, tmp);
        }
        if (c == '{' || c == '[') {
            char close = (c == '{') ? '}' : ']';
            int depth = 0;
            while (pos < s.size()) {
                char ch = s[pos];
                if (ch == '"') {
                    std::string tmp;
                    if (!parse_json_string(s, pos, tmp)) return false;
                    continue;
                }
                ++pos;
                if (ch == c) ++depth;
                else if (ch == close && --depth == 0) return true;
            }
            return false;
        }
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') ++pos;
        return true;
    }

    static bool parse_json_int(const std::string& s, size_t& pos, int& out) {
        skip_ws(s, pos);
        if (pos >= s.size()) return false;
        bool neg = false;
        if (s[pos] == '-') { neg = true; ++pos; }
        if (pos >= s.size() || !ascii_digit(s[pos])) return false;
        int64_t v = 0;
        while (pos < s.size() && ascii_digit(s[pos])) {
            v = v * 10 + (s[pos++] - '0');
        }
        out = (int) (neg ? -v : v);
        return true;
    }

    // Exact 256-entry GPT-2 bytes_to_unicode inverse bijection (codepoint -> byte in 0..255, or -1).
    static const std::array<int16_t, 512>& gpt2_u2b() {
        static const std::array<int16_t, 512> tab = [] {
            std::array<int16_t, 512> t;
            t.fill(-1);
            bool direct[256] = {};
            for (int b = 33; b <= 126; ++b) direct[b] = true;
            for (int b = 161; b <= 172; ++b) direct[b] = true;
            for (int b = 174; b <= 255; ++b) direct[b] = true;
            int n = 0;
            for (int b = 0; b < 256; ++b) {
                int cp = direct[b] ? b : (256 + n++);
                if (cp >= 0 && cp < 512) t[(size_t) cp] = (int16_t) b;
            }
            return t;
        }();
        return tab;
    }

    // Decode a GPT-2 ByteLevel-encoded UTF-8 string into exact raw UTF-8 bytes.
    static std::string decode_byte_level(const std::string& in) {
        const auto& u2b = gpt2_u2b();
        std::string out;
        out.reserve(in.size());
        size_t i = 0;
        while (i < in.size()) {
            uint8_t c0 = (uint8_t) in[i];
            uint32_t cp = 0;
            size_t step = 1;
            if (c0 < 0x80u) {
                cp = c0;
            } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < in.size()) {
                cp = ((uint32_t) (c0 & 0x1Fu) << 6) | ((uint32_t) ((uint8_t) in[i + 1] & 0x3Fu));
                step = 2;
            } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < in.size()) {
                cp = ((uint32_t) (c0 & 0x0Fu) << 12) | ((uint32_t) ((uint8_t) in[i + 1] & 0x3Fu) << 6) |
                     ((uint32_t) ((uint8_t) in[i + 2] & 0x3Fu));
                step = 3;
            } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < in.size()) {
                cp = ((uint32_t) (c0 & 0x07u) << 18) | ((uint32_t) ((uint8_t) in[i + 1] & 0x3Fu) << 12) |
                     ((uint32_t) ((uint8_t) in[i + 2] & 0x3Fu) << 6) | ((uint32_t) ((uint8_t) in[i + 3] & 0x3Fu));
                step = 4;
            } else {
                out.push_back((char) c0);
                ++i;
                continue;
            }
            if (cp < 512u && u2b[cp] >= 0) {
                out.push_back((char) (uint8_t) u2b[cp]);
            } else {
                out.append(in, i, step);
            }
            i += step;
        }
        return out;
    }

    // Replace SentencePiece metaspace U+2581 (0xE2 0x96 0x81) with ASCII space.
    static std::string decode_metaspace(const std::string& in) {
        std::string out;
        out.reserve(in.size());
        for (size_t i = 0; i < in.size();) {
            if (i + 2 < in.size() && (uint8_t) in[i] == 0xE2u &&
                (uint8_t) in[i + 1] == 0x96u && (uint8_t) in[i + 2] == 0x81u) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(in[i++]);
            }
        }
        return out;
    }

    static std::string ascii_lower(const std::string& s) {
        std::string r = s;
        for (char& c : r) if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        return r;
    }

    static bool looks_like_special_text(const std::string& s) {
        if (s == "<think>" || s == "</think>" || s == "[THINK]" || s == "[/THINK]" ||
            s == "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" || s == "<dsml:" || s == "</dsml:" ||
            s == "<end_of_turn>" || s == "<start_of_turn>") return true;
        if (s.size() >= 4 && s[0] == '<' && s[1] == '|' && s[s.size() - 2] == '|' && s.back() == '>') return true;
        // Fullwidth vertical bar U+FF5C = 0xEF 0xBD 0x9C
        if (s.size() >= 8 && s[0] == '<' &&
            (uint8_t) s[1] == 0xEFu && (uint8_t) s[2] == 0xBDu && (uint8_t) s[3] == 0x9Cu && s.back() == '>')
            return true;
        return false;
    }

    static uint16_t classify_bytes(const std::string& raw, bool is_special) {
        uint16_t f = is_special ? kRsdGuardSpecial : 0u;
        if (is_special) return f;
        int ticks = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            unsigned char ch = (unsigned char) raw[i];
            if (ch >= 0x80u) { ticks = 0; continue; }  // UTF-8 multi-byte: reset tick run, never collides with ASCII
            if (ch == '`') {
                f |= kRsdGuardTick;
                if (++ticks >= 3) f |= kRsdGuardFence;
            } else {
                ticks = 0;
            }
            if (ch == '"') f |= kRsdGuardDQuote;
            else if (ch == '\'') f |= kRsdGuardSQuote;
            else if (ch >= '0' && ch <= '9') f |= kRsdGuardDigit;
            else if (ch == '{' || ch == '}' || ch == '[' || ch == ']' || ch == '=' || ch == '<' || ch == '>' ||
                     ch == '+' || ch == '*' || ch == '/' || ch == '\\' || ch == '|' || ch == '&' || ch == '^' ||
                     ch == '%' || ch == '~' || ch == '@' || ch == '$' || ch == '#') {
                f |= kRsdGuardCodeOp;
            } else if (ch == '(' || ch == ')' || ch == ':' || ch == ';' || ch == '-' || ch == '!') {
                f |= kRsdGuardSoftPunct;
            }
            // Identifier heuristics: _, /, \, ::, ->, internal camelCase (aB), or . followed by ASCII alnum
            if (ch == '_' || ch == '/' || ch == '\\') f |= kRsdGuardIdent;
            if (ch == ':' && i + 1 < raw.size() && raw[i + 1] == ':') f |= kRsdGuardIdent;
            if (ch == '-' && i + 1 < raw.size() && raw[i + 1] == '>') f |= kRsdGuardIdent;
            if (ch == '.' && i + 1 < raw.size() && ascii_alnum(raw[i + 1])) f |= kRsdGuardIdent;
            if (i > 0 && raw[i - 1] >= 'a' && raw[i - 1] <= 'z' && ch >= 'A' && ch <= 'Z') f |= kRsdGuardIdent;
        }
        return f;
    }

    static uint8_t classify_role(const std::string& raw, bool is_special) {
        if (!is_special && !looks_like_special_text(raw)) return kRsdRoleNone;
        uint8_t r = kRsdRoleNone;
        const std::string lo = ascii_lower(raw);
        if (raw == "<think>" || raw == "[THINK]") r |= kRsdRoleThinkOpen;
        if (raw == "</think>" || raw == "[/THINK]") r |= kRsdRoleThinkClose;
        // Turn / role / EOS boundaries
        const bool is_eos =
            lo.find("end\xE2\x96\x81" "of" "\xE2\x96\x81" "sentence") != std::string::npos ||
            lo.find("end_of_sentence") != std::string::npos ||
            lo.find("<|eot|>") != std::string::npos || lo.find("<|eot_id|>") != std::string::npos ||
            lo.find("<|end_of_text|>") != std::string::npos || lo.find("<|endoftext|>") != std::string::npos ||
            lo.find("</s>") != std::string::npos || lo.find("im_end") != std::string::npos ||
            lo.find("<end_of_turn>") != std::string::npos;
        if (is_eos || lo.find("im_start") != std::string::npos ||
            lo.find("<|start_header_id|>") != std::string::npos || lo.find("<start_of_turn>") != std::string::npos ||
            lo.find("user") != std::string::npos || lo.find("assistant") != std::string::npos ||
            lo.find("system") != std::string::npos) {
            r |= kRsdRoleTurnDelim;
            if (is_eos) r |= kRsdRoleLiveClose;
        }
        // Live tool-call / DSML / answer shutdown markers
        if (lo.find("dsml") != std::string::npos || lo.find("tool\xE2\x96\x81" "call") != std::string::npos ||
            lo.find("tool_call") != std::string::npos || lo.find("function_call") != std::string::npos ||
            lo.find("answer\xEF\xBD\x9C" ">") != std::string::npos || lo.find("answer|>") != std::string::npos) {
            r |= kRsdRoleLiveClose;
        }
        // Special tool-output closing markers (for interleaved tool-thinking resets)
        if (lo.find("tool\xE2\x96\x81" "outputs" "\xE2\x96\x81" "end") != std::string::npos ||
            lo.find("tool\xE2\x96\x81" "output" "\xE2\x96\x81" "end") != std::string::npos ||
            lo.find("tool_outputs_end") != std::string::npos || lo.find("tool_output_end") != std::string::npos ||
            lo.find("/tool_response") != std::string::npos || lo.find("tool_response|>") != std::string::npos ||
            lo.find("/tool_result") != std::string::npos) {
            r |= kRsdRoleToolOutEnd;
        }
        return r;
    }

    static bool read_file_str(const std::string& path, std::string& out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        out = ss.str();
        return !out.empty();
    }

    static bool parse_vocab_object(const std::string& js, size_t& pos, std::vector<std::string>& raw_toks,
                                   std::vector<uint8_t>& has_tok) {
        skip_ws(js, pos);
        if (pos >= js.size() || js[pos] != '{') return false;
        ++pos;
        std::string key;
        while (pos < js.size()) {
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == '}') { ++pos; return true; }
            if (!parse_json_string(js, pos, key)) return false;
            skip_ws(js, pos);
            if (pos >= js.size() || js[pos] != ':') return false;
            ++pos;
            int id = -1;
            if (!parse_json_int(js, pos, id)) return false;
            if (id >= 0) {
                if ((size_t) id >= raw_toks.size()) {
                    raw_toks.resize((size_t) id + 1);
                    has_tok.resize((size_t) id + 1, 0);
                }
                raw_toks[(size_t) id] = key;
                has_tok[(size_t) id] = 1;
            }
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == ',') ++pos;
        }
        return false;
    }

    static bool parse_tokenizer_json(const std::string& js, std::vector<std::string>& raw_toks,
                                     std::vector<uint8_t>& has_tok, std::vector<uint8_t>& is_added_raw,
                                     std::vector<uint8_t>& is_special, std::string& decoder_type) {
        size_t pos = 0;
        skip_ws(js, pos);
        if (pos >= js.size() || js[pos] != '{') return false;
        ++pos;
        bool got_vocab = false;
        struct AddedEnt { int id; std::string content; bool special; };
        std::vector<AddedEnt> added_list;
        std::string k;
        while (pos < js.size()) {
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == '}') break;
            if (!parse_json_string(js, pos, k)) return false;
            skip_ws(js, pos);
            if (pos >= js.size() || js[pos] != ':') return false;
            ++pos;
            skip_ws(js, pos);
            if (k == "decoder" && pos < js.size() && js[pos] == '{') {
                size_t end_d = pos;
                if (!skip_json_value(js, end_d)) return false;
                std::string sub = js.substr(pos, end_d - pos);
                if (sub.find("ByteLevel") != std::string::npos) decoder_type = "ByteLevel";
                else if (sub.find("Metaspace") != std::string::npos) decoder_type = "Metaspace";
                pos = end_d;
            } else if (k == "model" && pos < js.size() && js[pos] == '{') {
                ++pos;
                std::string mk;
                while (pos < js.size()) {
                    skip_ws(js, pos);
                    if (pos < js.size() && js[pos] == '}') { ++pos; break; }
                    if (!parse_json_string(js, pos, mk)) return false;
                    skip_ws(js, pos);
                    if (pos >= js.size() || js[pos] != ':') return false;
                    ++pos;
                    skip_ws(js, pos);
                    if (mk == "vocab" && pos < js.size() && js[pos] == '{') {
                        if (parse_vocab_object(js, pos, raw_toks, has_tok)) got_vocab = true;
                        else return false;
                    } else {
                        if (!skip_json_value(js, pos)) return false;
                    }
                    skip_ws(js, pos);
                    if (pos < js.size() && js[pos] == ',') ++pos;
                }
            } else if (k == "added_tokens" && pos < js.size() && js[pos] == '[') {
                ++pos;
                while (pos < js.size()) {
                    skip_ws(js, pos);
                    if (pos < js.size() && js[pos] == ']') { ++pos; break; }
                    if (pos >= js.size() || js[pos] != '{') return false;
                    ++pos;
                    int tid = -1;
                    std::string content;
                    bool sp = false;
                    std::string ak;
                    while (pos < js.size()) {
                        skip_ws(js, pos);
                        if (pos < js.size() && js[pos] == '}') { ++pos; break; }
                        if (!parse_json_string(js, pos, ak)) return false;
                        skip_ws(js, pos);
                        if (pos >= js.size() || js[pos] != ':') return false;
                        ++pos;
                        skip_ws(js, pos);
                        if (ak == "id") {
                            if (!parse_json_int(js, pos, tid)) return false;
                        } else if (ak == "content") {
                            if (!parse_json_string(js, pos, content)) return false;
                        } else if (ak == "special") {
                            if (js.compare(pos, 4, "true") == 0) { sp = true; pos += 4; }
                            else if (js.compare(pos, 5, "false") == 0) { sp = false; pos += 5; }
                            else if (!skip_json_value(js, pos)) return false;
                        } else {
                            if (!skip_json_value(js, pos)) return false;
                        }
                        skip_ws(js, pos);
                        if (pos < js.size() && js[pos] == ',') ++pos;
                    }
                    if (tid >= 0) added_list.push_back({tid, std::move(content), sp});
                    skip_ws(js, pos);
                    if (pos < js.size() && js[pos] == ',') ++pos;
                }
            } else {
                if (!skip_json_value(js, pos)) return false;
            }
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == ',') ++pos;
        }
        // Overlay added_tokens strictly AFTER model.vocab so HF key order never clobbers raw UTF-8 added tokens.
        for (const auto& ae : added_list) {
            size_t need = (size_t) ae.id + 1;
            if (raw_toks.size() < need) {
                raw_toks.resize(need);
                has_tok.resize(need, 0);
            }
            if (is_added_raw.size() < need) is_added_raw.resize(need, 0);
            if (is_special.size() < need) is_special.resize(need, 0);
            raw_toks[(size_t) ae.id] = ae.content;
            has_tok[(size_t) ae.id] = 1;
            is_added_raw[(size_t) ae.id] = 1;
            if (ae.special) is_special[(size_t) ae.id] = 1;
        }
        return got_vocab;
    }

    static bool parse_token_type_json(const std::string& js, std::vector<int>& types) {
        size_t pos = 0;
        skip_ws(js, pos);
        if (pos >= js.size() || js[pos] != '[') return false;
        ++pos;
        types.clear();
        while (pos < js.size()) {
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == ']') return true;
            int v = 0;
            if (!parse_json_int(js, pos, v)) return false;
            types.push_back(v);
            skip_ws(js, pos);
            if (pos < js.size() && js[pos] == ',') ++pos;
        }
        return false;
    }

    bool load_from_pack(const std::string& pack_dir, int expected_vocab, int override_open = -1,
                        int override_end = -1, std::string* warn_out = nullptr) {
        *this = RsdVocab{};
        const std::string tdir = pack_dir + "/tokenizer";
        std::vector<std::string> raw_toks;
        std::vector<uint8_t> has_tok, is_added_raw, is_special;
        std::string decoder_type;
        bool loaded_vocab = false;

        std::string tj;
        if (read_file_str(tdir + "/tokenizer.json", tj)) {
            loaded_vocab = parse_tokenizer_json(tj, raw_toks, has_tok, is_added_raw, is_special, decoder_type);
        }
        if (!loaded_vocab) {
            raw_toks.clear(); has_tok.clear(); is_added_raw.clear(); is_special.clear(); decoder_type.clear();
            std::string vj;
            if (read_file_str(tdir + "/vocab.json", vj)) {
                size_t pos = 0;
                loaded_vocab = parse_vocab_object(vj, pos, raw_toks, has_tok);
            }
        }
        if (!loaded_vocab || raw_toks.empty()) {
            if (warn_out) *warn_out = "no tokenizer.json or vocab.json found under " + tdir;
            return false;
        }

        const int V = std::max(expected_vocab, (int) raw_toks.size());
        raw_toks.resize((size_t) V);
        has_tok.resize((size_t) V, 0);
        is_added_raw.resize((size_t) V, 0);
        is_special.resize((size_t) V, 0);

        std::string ttj;
        std::vector<int> ttypes;
        if (read_file_str(tdir + "/token_type.json", ttj) && parse_token_type_json(ttj, ttypes)) {
            const size_t lim = std::min<size_t>(ttypes.size(), (size_t) V);
            for (size_t i = 0; i < lim; ++i) {
                if (ttypes[i] == 3 || ttypes[i] == 4) {
                    is_special[i] = 1;
                    is_added_raw[i] = 1;
                }
            }
        }

        if (decoder_type == "ByteLevel") {
            byte_level_bpe = true;
        } else if (decoder_type == "Metaspace") {
            spm_metaspace = true;
        } else {
            int g_hits = 0, c_hits = 0, m_hits = 0;
            for (int i = 0; i < V; ++i) {
                if (!has_tok[(size_t) i] || is_special[(size_t) i] || is_added_raw[(size_t) i]) continue;
                const std::string& s = raw_toks[(size_t) i];
                if (s.find("\xC4\xA0") != std::string::npos) ++g_hits;
                if (s.find("\xC4\x8A") != std::string::npos) ++c_hits;
                if (s.find("\xE2\x96\x81") != std::string::npos) ++m_hits;
                if (g_hits >= 16 && c_hits >= 4) break;
            }
            if (g_hits >= 8 || c_hits >= 2) byte_level_bpe = true;
            else if (m_hits >= 16) spm_metaspace = true;
        }

        vocab_size = V;
        flags.assign((size_t) V, 0u);
        role.assign((size_t) V, kRsdRoleNone);
        str_off.resize((size_t) V + 1u, 0u);
        str_pool.reserve((size_t) V * 6u);

        for (int i = 0; i < V; ++i) {
            str_off[(size_t) i] = (uint32_t) str_pool.size();
            if (!has_tok[(size_t) i]) { flags[(size_t) i] = kRsdGuardSpecial; continue; }
            const std::string& src = raw_toks[(size_t) i];
            const bool sp = is_special[(size_t) i] != 0 || looks_like_special_text(src);
            const bool keep_raw = is_added_raw[(size_t) i] != 0 || sp;
            std::string dec = src;
            if (!keep_raw) {
                if (byte_level_bpe) dec = decode_byte_level(src);
                else if (spm_metaspace) dec = decode_metaspace(src);
            }
            str_pool.append(dec);
            flags[(size_t) i] = classify_bytes(dec, sp);
            const uint8_t rl = classify_role(dec, sp);
            role[(size_t) i] = rl;
            if ((rl & kRsdRoleThinkOpen) && think_open_id < 0) think_open_id = i;
            if ((rl & kRsdRoleThinkClose) && think_end_id < 0) think_end_id = i;
        }
        str_off[(size_t) V] = (uint32_t) str_pool.size();

        if (override_open >= 0 && override_open < V) {
            think_open_id = override_open;
            role[(size_t) override_open] |= kRsdRoleThinkOpen;
            flags[(size_t) override_open] |= kRsdGuardSpecial;
        }
        if (override_end >= 0 && override_end < V) {
            think_end_id = override_end;
            role[(size_t) override_end] |= kRsdRoleThinkClose;
            flags[(size_t) override_end] |= kRsdGuardSpecial;
        }

        if (think_open_id < 0 || think_end_id < 0) {
            if (warn_out) *warn_out = "could not resolve <think>/</think> token IDs in " + tdir;
            ok = false;
            return false;
        }
        ok = true;
        return true;
    }
};

// Lightweight 2-pass <think> state tracker (extended by RsdSeqState).
struct ThinkState {
    bool in_think = false;
    bool think_closed = false;
    int64_t synced_pos = -1;
    uint64_t synced_epoch = 0;
    std::string tail_utf8;

    void reset_turn() {
        in_think = false;
        think_closed = false;
        tail_utf8.clear();
    }

    void step_token(const RsdVocab& v, int tok, bool allow_prompt_tool_reset) {
        if (!v.ok || tok < 0 || tok >= v.vocab_size) return;
        const uint8_t rl = v.role[(size_t) tok];
        if (rl & (kRsdRoleThinkClose | kRsdRoleLiveClose | kRsdRoleTurnDelim)) {
            in_think = false;
            think_closed = true;
            tail_utf8.clear();
            return;
        }
        if (rl & kRsdRoleThinkOpen) {
            if (!think_closed) in_think = true;
            tail_utf8.clear();
            return;
        }
        if (allow_prompt_tool_reset && !in_think) {
            if (rl & kRsdRoleToolOutEnd) {
                think_closed = false;
                tail_utf8.clear();
                return;
            }
            size_t len = 0;
            const char* p = v.token_data(tok, len);
            if (len > 0) {
                tail_utf8.append(p, len);
                if (tail_utf8.size() > 48) tail_utf8.erase(0, tail_utf8.size() - 48);
                if (tail_utf8.find("</function_results>") != std::string::npos ||
                    tail_utf8.find("</tool_result>") != std::string::npos) {
                    think_closed = false;
                    tail_utf8.clear();
                }
            }
        }
    }

    void reinit(const RsdVocab& v, const int32_t* toks, int64_t p0, uint64_t epoch) {
        reset_turn();
        synced_pos = p0;
        synced_epoch = epoch;
        if (!v.ok || toks == nullptr || p0 <= 0) return;
        int64_t turn_start = 0;
        for (int64_t i = p0 - 1; i >= 0; --i) {
            const int t = toks[i];
            if (t >= 0 && t < v.vocab_size &&
                (v.role[(size_t) t] & (kRsdRoleTurnDelim | kRsdRoleToolOutEnd))) {
                turn_start = i + 1;
                break;
            }
        }
        for (int64_t i = turn_start; i < p0; ++i) {
            step_token(v, toks[i], true);
        }
        tail_utf8.clear();
    }

    void sync_to(const RsdVocab& v, const int32_t* toks, int64_t p0, int y, uint64_t epoch) {
        if (synced_pos < 0 || p0 < synced_pos || synced_epoch != epoch) {
            reinit(v, toks, p0, epoch);
        } else {
            if (toks != nullptr) {
                for (int64_t i = synced_pos; i < p0; ++i) step_token(v, toks[i], false);
            }
            synced_pos = p0;
        }
        step_token(v, y, false);
        synced_pos = p0 + 1;
    }
};

}  // namespace maya::ds4
