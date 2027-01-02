// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/grammar.md
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace q4 {
class grammar_error : public std::runtime_error {
  public: explicit grammar_error(const std::string &message) : std::runtime_error(message) {}
};
// A grammar is immutable; each decoder owns its frontier and partial UTF-8 scalar.
class grammar {
    struct symbol {
        int rule = -1;
        bool invert = false;
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
        bool matches(uint32_t c) const {
            bool hit = false;
            for (auto r : ranges) hit = hit || (c >= r.first && c <= r.second);
            return invert != hit;
        }
    };
    using sequence = std::vector<symbol>;
    using alternatives = std::vector<sequence>;
    struct program { std::vector<alternatives> rules; int root = -1; };
    std::shared_ptr<const program> code_;
    std::vector<sequence> frontier_;
    uint32_t scalar_ = 0, minimum_ = 0;
    int remaining_ = 0;
    static constexpr size_t limit = 4096;
    static void require(bool ok, const char *why) { if (!ok) throw grammar_error(std::string("grammar: ") + why); }
    class compiler {
        std::string source;
        size_t pos = 0;
        program code;
        std::map<std::string, int> names;
        std::vector<bool> defined;
        char peek() const { return pos < source.size() ? source[pos] : 0; }
        void space(bool lines = true) {
            while (pos < source.size()) {
                char c = peek();
                if (c == '#') { while (pos < source.size() && peek() != '\n') ++pos; }
                else if (c == ' ' || c == '\t' || c == '\r' || (lines && c == '\n')) ++pos;
                else break;
            }
        }
        static bool ident(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_'; }
        std::string name() {
            size_t begin = pos;
            while (ident(peek())) ++pos;
            require(pos > begin, "expected rule name");
            return source.substr(begin, pos - begin);
        }
        int allocate() {
            require(code.rules.size() < limit, "too many rules");
            code.rules.emplace_back(); defined.push_back(false);
            return int(code.rules.size() - 1);
        }
        int named(const std::string &n) {
            auto it = names.find(n);
            if (it != names.end()) return it->second;
            int id = allocate(); names[n] = id; return id;
        }
        static symbol ref(int id) { symbol s; s.rule = id; return s; }
        int generated(alternatives a) { int id = allocate(); code.rules[id] = std::move(a); defined[id] = true; return id; }
        uint32_t hex(int n) {
            uint32_t value = 0;
            for (int i = 0; i < n; ++i) {
                char c = peek(); ++pos;
                int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
                require(d >= 0, "invalid hexadecimal escape"); value = value * 16 + uint32_t(d);
            }
            return value;
        }
        uint32_t character() {
            require(pos < source.size(), "unfinished character");
            uint32_t c = uint8_t(source[pos++]);
            if (c == '\\') {
                require(pos < source.size(), "unfinished escape");
                char e = source[pos++];
                switch (e) {
                    case 'n': return 10; case 'r': return 13; case 't': return 9;
                    case '\\': case '"': case '[': case ']': case '-': return uint8_t(e);
                    case 'x': c = hex(2); break; case 'u': c = hex(4); break; case 'U': c = hex(8); break;
                    default: require(false, "unsupported escape");
                }
            } else if (c >= 128) {
                int n = c >= 0xc2 && c <= 0xdf ? 1 : c >= 0xe0 && c <= 0xef ? 2 : c >= 0xf0 && c <= 0xf4 ? 3 : -1;
                require(n >= 0, "invalid UTF-8"); uint32_t low = n == 1 ? 128 : n == 2 ? 2048 : 65536;
                c &= (1u << (6 - n)) - 1;
                for (int i = 0; i < n; ++i) { require(pos < source.size(), "unfinished UTF-8"); uint8_t b = uint8_t(source[pos++]); require((b & 192) == 128, "invalid UTF-8"); c = c * 64 + (b & 63); }
                require(c >= low, "overlong UTF-8");
            }
            require(c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff), "invalid Unicode scalar");
            return c;
        }
        sequence atom(int depth) {
            require(depth < 64, "group nesting limit");
            sequence out;
            if (peek() == '"') {
                ++pos;
                while (peek() && peek() != '"') { require(peek() != '\n', "newline in literal"); symbol s; uint32_t c = character(); s.ranges.push_back({c,c}); out.push_back(s); require(out.size() <= limit, "literal limit"); }
                require(peek() == '"', "unfinished literal"); ++pos;
            } else if (peek() == '[') {
                ++pos; symbol s;
                if (peek() == '^') { s.invert = true; ++pos; }
                while (peek() && peek() != ']') {
                    uint32_t a = character(), b = a;
                    if (peek() == '-' && pos + 1 < source.size() && source[pos + 1] != ']') { ++pos; b = character(); }
                    require(a <= b, "reversed character range"); s.ranges.push_back({a,b});
                }
                require(peek() == ']' && !s.ranges.empty(), "empty or unfinished character class"); ++pos; out.push_back(s);
            } else if (peek() == '.') {
                ++pos; symbol s; s.invert = true; out.push_back(s);
            } else if (peek() == '(') {
                ++pos; auto a = expression(true, depth + 1); space(); require(peek() == ')', "unfinished group"); ++pos;
                out.push_back(ref(generated(std::move(a))));
            } else { out.push_back(ref(named(name()))); }
            space(false);
            char q = peek();
            if (q == '*' || q == '+' || q == '?') {
                ++pos;
                if (q == '?') out = {ref(generated({{}, out}))};
                else {
                    int id = allocate(); sequence tail = out; tail.push_back(ref(id));
                    code.rules[id] = {{}, tail}; defined[id] = true;
                    if (q == '*') out = {ref(id)}; else out.push_back(ref(id));
                }
            } else if (q == '{') {
                ++pos;
                auto number = [&]() { int n = 0; require(peek() >= '0' && peek() <= '9', "expected repetition count"); while (peek() >= '0' && peek() <= '9') { n = n * 10 + peek() - '0'; ++pos; require(n <= 256, "repetition count exceeds 256"); } return n; };
                int lo = number(), hi = lo; bool unlimited = false;
                if (peek() == ',') { ++pos; if (peek() == '}') unlimited = true; else hi = number(); }
                require(peek() == '}' && (unlimited || hi >= lo), "invalid repetition"); ++pos;
                sequence unit = out; out.clear();
                require(unit.size() <= limit / size_t(std::max(lo, 1)), "repetition size limit");
                for (int i = 0; i < lo; ++i) out.insert(out.end(), unit.begin(), unit.end());
                if (unlimited) { int id = allocate(); auto tail = unit; tail.push_back(ref(id)); code.rules[id] = {{},tail}; defined[id] = true; out.push_back(ref(id)); }
                else for (int i = lo; i < hi; ++i) out.push_back(ref(generated({{},unit})));
            }
            return out;
        }
        alternatives expression(bool group, int depth) {
            alternatives result(1);
            while (true) {
                space(group);
                if (!group && peek() == '\n') {
                    size_t newline = pos; ++pos; space();
                    if (peek() == '|') { ++pos; result.emplace_back(); continue; }
                    pos = newline; break;
                }
                if (!peek() || peek() == ')') break;
                if (peek() == '|') { ++pos; result.emplace_back(); continue; }
                auto a = atom(depth); result.back().insert(result.back().end(), a.begin(), a.end());
                require(result.back().size() <= limit && result.size() <= limit, "expression limit");
            }
            return result;
        }
        void validate() {
            for (bool d : defined) require(d, "undefined rule");
            std::vector<bool> nullable(code.rules.size()), productive(code.rules.size());
            bool changed = true;
            while (changed) {
                changed = false;
                for (size_t i = 0; i < code.rules.size(); ++i) for (const auto &seq : code.rules[i]) {
                    bool n = true, p = true;
                    for (const auto &s : seq) { n = n && s.rule >= 0 && nullable[s.rule]; p = p && (s.rule < 0 || productive[s.rule]); }
                    if (n && !nullable[i]) { nullable[i] = true; changed = true; }
                    if (p && !productive[i]) { productive[i] = true; changed = true; }
                }
            }
            for (bool p : productive) require(p, "nonproductive rule");
            std::vector<int> mark(code.rules.size());
            auto visit = [&](auto &&self, int i) -> void {
                require(mark[i] != 1, "left recursion is unsupported"); if (mark[i] == 2) return; mark[i] = 1;
                for (const auto &seq : code.rules[i]) for (const auto &s : seq) {
                    if (s.rule < 0) break;
                    self(self, s.rule); if (!nullable[s.rule]) break;
                }
                mark[i] = 2;
            };
            for (size_t i = 0; i < code.rules.size(); ++i) visit(visit, int(i));
        }
      public:
        explicit compiler(const std::string &text) : source(text) {}
        program run() {
            require(source.find(char(0)) == std::string::npos, "NUL in source");
            require(!source.empty() && source.size() <= 65536, "source must contain 1..65536 bytes");
            while (true) {
                space(); if (!peek()) break;
                int id = named(name()); space(false);
                require(!defined[id], "duplicate rule");
                require(source.compare(pos, 3, "::=") == 0, "expected ::="); pos += 3;
                code.rules[id] = expression(false, 0); defined[id] = true;
                space(false); require(!peek() || peek() == '\n', "unexpected input");
            }
            require(names.count("root") != 0, "missing root rule"); code.root = names["root"];
            validate(); return std::move(code);
        }
    };
    void expand(std::vector<sequence> pending) {
        frontier_.clear(); size_t work = 0;
        while (!pending.empty()) {
            require(++work <= 65536, "expansion limit exceeded");
            auto s = std::move(pending.back()); pending.pop_back();
            require(s.size() <= limit, "stack depth limit exceeded");
            if (s.empty() || s.back().rule < 0) frontier_.push_back(std::move(s));
            else {
                int id = s.back().rule; s.pop_back();
                for (const auto &seq : code_->rules[id]) { auto copy = s; copy.insert(copy.end(), seq.rbegin(), seq.rend()); pending.push_back(std::move(copy)); }
            }
            require(pending.size() + frontier_.size() <= limit, "frontier limit exceeded");
        }
    }
    bool possible(uint32_t lo, uint32_t hi) const {
        lo = std::max(lo, minimum_); hi = std::min(hi, uint32_t(0x10ffff));
        if (lo > hi) return false;
        for (const auto &s : frontier_) if (!s.empty()) {
            const auto &t = s.back();
            // Every change of membership occurs at a range boundary.
            std::vector<uint32_t> candidates{lo};
            for (auto r : t.ranges) { if (r.first >= lo && r.first <= hi) candidates.push_back(r.first); if (r.second < hi && r.second >= lo) candidates.push_back(r.second + 1); }
            if (lo <= 0xdfff && hi >= 0xe000) candidates.push_back(0xe000);
            for (auto c : candidates) if (!(c >= 0xd800 && c <= 0xdfff) && t.matches(c)) return true;
        }
        return false;
    }
    bool push_scalar(uint32_t c) {
        std::vector<sequence> next;
        for (auto s : frontier_) if (!s.empty() && s.back().matches(c)) { s.pop_back(); next.push_back(std::move(s)); }
        expand(std::move(next)); return !frontier_.empty();
    }
  public:
    explicit grammar(const std::string &source) : code_(std::make_shared<program>(compiler(source).run())) {
        symbol root; root.rule = code_->root; expand({{root}});
    }
    bool complete() const { return remaining_ == 0 && std::any_of(frontier_.begin(), frontier_.end(), [](const sequence &s) { return s.empty(); }); }
    bool feed(const std::string &bytes) {
        for (uint8_t b : bytes) {
            if (remaining_) {
                if ((b & 192) != 128) return false;
                scalar_ = scalar_ * 64 + (b & 63);
                if (--remaining_ == 0) {
                    if (scalar_ < minimum_ || scalar_ > 0x10ffff || (scalar_ >= 0xd800 && scalar_ <= 0xdfff) || !push_scalar(scalar_)) return false;
                }
            } else if (b < 128) { if (!push_scalar(b)) return false; }
            else {
                remaining_ = b >= 0xc2 && b <= 0xdf ? 1 : b >= 0xe0 && b <= 0xef ? 2 : b >= 0xf0 && b <= 0xf4 ? 3 : -1;
                if (remaining_ < 0) return false;
                minimum_ = remaining_ == 1 ? 128 : remaining_ == 2 ? 2048 : 65536;
                scalar_ = b & ((1u << (6 - remaining_)) - 1);
            }
        }
        if (remaining_) {
            uint32_t lo = scalar_ << (6 * remaining_);
            uint32_t hi = lo + ((1u << (6 * remaining_)) - 1);
            if (!possible(lo, hi)) return false;
        }
        return !frontier_.empty();
    }
    bool allows(const std::string &bytes) const { if (bytes.empty()) return false; auto copy = *this; return copy.feed(bytes); }
};
} // namespace q4
