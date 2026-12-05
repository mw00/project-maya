// src/mgpu/json_lite.hpp - the little JSON the mgpu layer needs: a writer for numbers and strings, and a strict parser into a tree.
// Private to strata_mgpu (no dependency, no exceptions).  Numbers are doubles; the topology holds no integer above 2^53.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace maya::qwen::mgpu::json {

inline std::string quote(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    return o + "\"";
}

// a number as the shortest text that reads back close enough for a measured figure (6 significant digits), integers exactly
inline std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    char b[40];
    if (v == std::floor(v) && std::fabs(v) < 9e15) std::snprintf(b, sizeof(b), "%.0f", v);
    else std::snprintf(b, sizeof(b), "%.6g", v);
    return b;
}
inline std::string u64(uint64_t v) { return std::to_string((unsigned long long) v); }

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<Value> a;
    std::vector<std::pair<std::string, Value>> o;

    const Value* get(const std::string& key) const {
        if (type != Object) return nullptr;
        for (const auto& kv : o) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    double num_or(const std::string& key, double d) const { const Value* v = get(key); return v && v->type == Number ? v->n : d; }
    bool bool_or(const std::string& key, bool d) const { const Value* v = get(key); return v && v->type == Bool ? v->b : d; }
    std::string str_or(const std::string& key, const std::string& d) const { const Value* v = get(key); return v && v->type == String ? v->s : d; }
};

class Parser {
public:
    explicit Parser(const std::string& t) : t_(t) {}
    bool parse(Value& out, std::string& err) {
        ws();
        if (!value(out, 0)) { err = err_.empty() ? "invalid JSON" : err_; return false; }
        ws();
        if (p_ != t_.size()) { err = "trailing text after the JSON value at offset " + std::to_string(p_); return false; }
        return true;
    }

private:
    const std::string& t_;
    size_t p_ = 0;
    std::string err_;

    void ws() { while (p_ < t_.size() && std::isspace((unsigned char) t_[p_])) ++p_; }
    bool fail(const char* m) { if (err_.empty()) err_ = std::string(m) + " at offset " + std::to_string(p_); return false; }
    bool lit(const char* w) {
        size_t n = std::char_traits<char>::length(w);
        if (t_.compare(p_, n, w) != 0) return fail("bad literal");
        p_ += n;
        return true;
    }
    bool str(std::string& out) {
        if (p_ >= t_.size() || t_[p_] != '"') return fail("expected a string");
        ++p_;
        out.clear();
        while (p_ < t_.size()) {
            char c = t_[p_++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (p_ >= t_.size()) break;
            char e = t_[p_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    if (p_ + 4 > t_.size()) return fail("short \\u escape");
                    unsigned cp = (unsigned) std::strtoul(t_.substr(p_, 4).c_str(), nullptr, 16);
                    p_ += 4;
                    if (cp < 0x80) out += (char) cp;                         // the layer writes ASCII; others become '?'
                    else out += '?';
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool value(Value& v, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (p_ >= t_.size()) return fail("unexpected end");
        char c = t_[p_];
        if (c == '{') {
            ++p_;
            v.type = Value::Object;
            ws();
            if (p_ < t_.size() && t_[p_] == '}') { ++p_; return true; }
            while (true) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (p_ >= t_.size() || t_[p_] != ':') return fail("expected ':'");
                ++p_;
                Value child;
                if (!value(child, depth + 1)) return false;
                v.o.emplace_back(std::move(k), std::move(child));
                ws();
                if (p_ < t_.size() && t_[p_] == ',') { ++p_; continue; }
                if (p_ < t_.size() && t_[p_] == '}') { ++p_; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p_;
            v.type = Value::Array;
            ws();
            if (p_ < t_.size() && t_[p_] == ']') { ++p_; return true; }
            while (true) {
                Value child;
                if (!value(child, depth + 1)) return false;
                v.a.push_back(std::move(child));
                ws();
                if (p_ < t_.size() && t_[p_] == ',') { ++p_; continue; }
                if (p_ < t_.size() && t_[p_] == ']') { ++p_; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = Value::String; return str(v.s); }
        if (c == 't') { v.type = Value::Bool; v.b = true; return lit("true"); }
        if (c == 'f') { v.type = Value::Bool; v.b = false; return lit("false"); }
        if (c == 'n') { v.type = Value::Null; return lit("null"); }
        if (c == '-' || std::isdigit((unsigned char) c)) {
            char* end = nullptr;
            v.n = std::strtod(t_.c_str() + p_, &end);
            if (end == t_.c_str() + p_) return fail("bad number");
            p_ = (size_t) (end - t_.c_str());
            v.type = Value::Number;
            return true;
        }
        return fail("unexpected character");
    }
};

}  // namespace strata::mgpu::json
