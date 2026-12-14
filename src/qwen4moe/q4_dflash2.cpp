// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// Clean-room C++17 implementation of DFlash / DFlash2 draft loading, context KV projection,
// grouped causal convolution, sliding-window GQA decoding, and candidate-selector greedy walk.

#include "q4_dflash2.h"

#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_rope_math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace q4 {
namespace {

// --- minimal strict JSON reader (self-contained, no external dependency) -----------------------------------------

struct json_val {
    enum class kind : uint8_t { null, boolean, number, string, array, object };
    kind                               type = kind::null;
    bool                               b    = false;
    double                             num  = 0.0;
    std::string                        str;
    std::vector<json_val>              arr;
    std::map<std::string, json_val>    obj;

    const json_val * get(const std::string & key) const {
        if (type != kind::object) {
            return nullptr;
        }
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class json_parser {
  public:
    json_parser(const char * s, size_t n) : p_(s), end_(s + n) {}

    json_val parse() {
        skip_ws();
        json_val v = parse_val(0);
        skip_ws();
        if (p_ != end_) {
            throw error("dflash2 json: unexpected trailing bytes");
        }
        return v;
    }

  private:
    static constexpr int k_max_depth = 64;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    char take() {
        if (p_ >= end_) {
            throw error("dflash2 json: unexpected end of input");
        }
        return *p_++;
    }

    void expect_lit(const char * lit) {
        for (const char * q = lit; *q; ++q) {
            if (take() != *q) {
                throw error(std::string("dflash2 json: expected ") + lit);
            }
        }
    }

    static uint32_t hex4(const char * s) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s[i];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= (uint32_t) (c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= (uint32_t) (c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= (uint32_t) (c - 'A' + 10);
            } else {
                throw error("dflash2 json: bad unicode escape");
            }
        }
        return v;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7fu) {
            out.push_back((char) cp);
        } else if (cp <= 0x7ffu) {
            out.push_back((char) (0xc0u | (cp >> 6)));
            out.push_back((char) (0x80u | (cp & 0x3fu)));
        } else if (cp <= 0xffffu) {
            out.push_back((char) (0xe0u | (cp >> 12)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3fu)));
            out.push_back((char) (0x80u | (cp & 0x3fu)));
        } else {
            out.push_back((char) (0xf0u | (cp >> 18)));
            out.push_back((char) (0x80u | ((cp >> 12) & 0x3fu)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3fu)));
            out.push_back((char) (0x80u | (cp & 0x3fu)));
        }
    }

    std::string parse_string() {
        if (take() != '"') {
            throw error("dflash2 json: expected '\"'");
        }
        std::string out;
        for (;;) {
            const char c = take();
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                const char e = take();
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - p_ < 4) {
                            throw error("dflash2 json: truncated unicode escape");
                        }
                        uint32_t cp = hex4(p_);
                        p_ += 4;
                        if (cp >= 0xd800u && cp <= 0xdbffu && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                            const uint32_t lo = hex4(p_ + 2);
                            if (lo >= 0xdc00u && lo <= 0xdfffu) {
                                p_ += 6;
                                cp = 0x10000u + (((cp - 0xd800u) << 10) | (lo - 0xdc00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw error("dflash2 json: invalid escape");
                }
            } else {
                out.push_back(c);
            }
        }
    }

    json_val parse_number() {
        const char * start = p_;
        if (p_ < end_ && *p_ == '-') {
            ++p_;
        }
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
            throw error("dflash2 json: invalid number");
        }
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            ++p_;
        }
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw error("dflash2 json: invalid fraction");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                ++p_;
            }
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw error("dflash2 json: invalid exponent");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                ++p_;
            }
        }
        std::string tmp(start, p_);
        char *      stop = nullptr;
        const double d   = std::strtod(tmp.c_str(), &stop);
        if (stop != tmp.c_str() + tmp.size() || !std::isfinite(d)) {
            throw error("dflash2 json: non-finite number");
        }
        json_val v;
        v.type = json_val::kind::number;
        v.num  = d;
        return v;
    }

    json_val parse_val(int depth) {
        if (depth > k_max_depth) {
            throw error("dflash2 json: nesting too deep");
        }
        skip_ws();
        if (p_ >= end_) {
            throw error("dflash2 json: unexpected end");
        }
        const char c = *p_;
        if (c == 'n') {
            expect_lit("null");
            return json_val{};
        }
        if (c == 't') {
            expect_lit("true");
            json_val v;
            v.type = json_val::kind::boolean;
            v.b    = true;
            return v;
        }
        if (c == 'f') {
            expect_lit("false");
            json_val v;
            v.type = json_val::kind::boolean;
            v.b    = false;
            return v;
        }
        if (c == '"') {
            json_val v;
            v.type = json_val::kind::string;
            v.str  = parse_string();
            return v;
        }
        if (c == '[') {
            ++p_;
            json_val v;
            v.type = json_val::kind::array;
            skip_ws();
            if (p_ < end_ && *p_ == ']') {
                ++p_;
                return v;
            }
            for (;;) {
                v.arr.push_back(parse_val(depth + 1));
                skip_ws();
                const char sep = take();
                if (sep == ']') {
                    return v;
                }
                if (sep != ',') {
                    throw error("dflash2 json: expected ',' or ']'");
                }
            }
        }
        if (c == '{') {
            ++p_;
            json_val v;
            v.type = json_val::kind::object;
            skip_ws();
            if (p_ < end_ && *p_ == '}') {
                ++p_;
                return v;
            }
            for (;;) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (take() != ':') {
                    throw error("dflash2 json: expected ':'");
                }
                json_val val = parse_val(depth + 1);
                v.obj[std::move(k)] = std::move(val);
                skip_ws();
                const char sep = take();
                if (sep == '}') {
                    return v;
                }
                if (sep != ',') {
                    throw error("dflash2 json: expected ',' or '}'");
                }
            }
        }
        return parse_number();
    }

    const char * p_;
    const char * end_;
};

std::string read_text_file(const std::filesystem::path & path, size_t max_bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw error("dflash2: cannot open " + path.u8string());
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0 || (uint64_t) sz > max_bytes) {
        throw error("dflash2: unexpected file size for " + path.u8string());
    }
    std::string out((size_t) sz, '\0');
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(&out[0], sz)) {
        throw error("dflash2: failed reading " + path.u8string());
    }
    return out;
}

bool get_int(const json_val & obj, const char * key, int32_t & out) {
    const json_val * v = obj.get(key);
    if (!v || v->type == json_val::kind::null) {
        return false;
    }
    if (v->type != json_val::kind::number) {
        throw error(std::string("dflash2 config: ") + key + " must be a number");
    }
    const double d = v->num;
    if (d < (double) std::numeric_limits<int32_t>::min() || d > (double) std::numeric_limits<int32_t>::max() ||
        std::floor(d) != d) {
        throw error(std::string("dflash2 config: ") + key + " is out of int32 range");
    }
    out = (int32_t) d;
    return true;
}

bool get_float(const json_val & obj, const char * key, float & out) {
    const json_val * v = obj.get(key);
    if (!v || v->type == json_val::kind::null) {
        return false;
    }
    if (v->type != json_val::kind::number) {
        throw error(std::string("dflash2 config: ") + key + " must be a number");
    }
    out = (float) v->num;
    return true;
}

bool get_bool(const json_val & obj, const char * key, bool & out) {
    const json_val * v = obj.get(key);
    if (!v || v->type == json_val::kind::null) {
        return false;
    }
    if (v->type != json_val::kind::boolean) {
        throw error(std::string("dflash2 config: ") + key + " must be a boolean");
    }
    out = v->b;
    return true;
}

dflash2_config parse_config(const std::filesystem::path & path) {
    const std::string text = read_text_file(path, 8u << 20);
    const json_val    root = json_parser(text.data(), text.size()).parse();
    if (root.type != json_val::kind::object) {
        throw error("dflash2 config: root must be a JSON object");
    }

    dflash2_config c;
    if (!get_int(root, "hidden_size", c.hidden_size) || c.hidden_size <= 0) {
        throw error("dflash2 config: missing or invalid hidden_size");
    }
    if (!get_int(root, "intermediate_size", c.intermediate_size) || c.intermediate_size <= 0) {
        throw error("dflash2 config: missing or invalid intermediate_size");
    }
    if (!get_int(root, "vocab_size", c.vocab_size) || c.vocab_size <= 0) {
        throw error("dflash2 config: missing or invalid vocab_size");
    }
    if (!get_int(root, "num_hidden_layers", c.num_hidden_layers) || c.num_hidden_layers <= 0) {
        throw error("dflash2 config: missing or invalid num_hidden_layers");
    }
    if (!get_int(root, "num_attention_heads", c.num_attention_heads) || c.num_attention_heads <= 0) {
        throw error("dflash2 config: missing or invalid num_attention_heads");
    }
    if (!get_int(root, "num_key_value_heads", c.num_key_value_heads)) {
        c.num_key_value_heads = c.num_attention_heads;
    }
    if (c.num_key_value_heads <= 0 || c.num_attention_heads % c.num_key_value_heads != 0) {
        throw error("dflash2 config: num_key_value_heads must divide num_attention_heads");
    }
    if (!get_int(root, "head_dim", c.head_dim)) {
        if (c.hidden_size % c.num_attention_heads != 0) {
            throw error("dflash2 config: hidden_size not divisible by num_attention_heads");
        }
        c.head_dim = c.hidden_size / c.num_attention_heads;
    }
    if (c.head_dim <= 0) {
        throw error("dflash2 config: invalid head_dim");
    }
    get_float(root, "rms_norm_eps", c.rms_norm_eps);
    get_bool(root, "use_gemma_norm", c.use_gemma_norm);
    get_bool(root, "has_embed_tokens", c.has_embed_tokens);
    get_bool(root, "rope_is_neox_style", c.rope_is_neox_style);
    get_bool(root, "is_neox_style", c.rope_is_neox_style);

    if (!get_float(root, "rope_theta", c.rope_theta)) {
        if (const json_val * rs = root.get("rope_scaling")) {
            get_float(*rs, "rope_theta", c.rope_theta);
        }
        if (const json_val * rp = root.get("rope_parameters")) {
            get_float(*rp, "rope_theta", c.rope_theta);
        }
    }
    get_float(root, "partial_rotary_factor", c.partial_rotary_factor);
    if (!(c.partial_rotary_factor > 0.0f && c.partial_rotary_factor <= 1.0f)) {
        throw error("dflash2 config: partial_rotary_factor must lie in (0, 1]");
    }

    // Attention causality & sliding window (matches HF / SGLang rules: sliding_attention defaults causal).
    bool has_sliding = false;
    if (const json_val * lts = root.get("layer_types")) {
        if (lts->type != json_val::kind::array || (int32_t) lts->arr.size() != c.num_hidden_layers) {
            throw error("dflash2 config: layer_types length must equal num_hidden_layers");
        }
        for (const json_val & lt : lts->arr) {
            if (lt.type != json_val::kind::string) {
                throw error("dflash2 config: layer_types entries must be strings");
            }
            if (lt.str == "sliding_attention") {
                has_sliding = true;
            } else if (lt.str != "full_attention") {
                throw error("dflash2 config: unsupported layer type " + lt.str);
            }
        }
    }
    bool explicit_causal = false;
    if (get_bool(root, "is_causal", explicit_causal)) {
        c.is_causal = explicit_causal;
    } else {
        c.is_causal = has_sliding;
    }
    if (has_sliding) {
        if (!get_int(root, "sliding_window", c.sliding_window) || c.sliding_window <= 0) {
            throw error("dflash2 config: sliding_attention requires a positive sliding_window");
        }
    }

    get_int(root, "block_size", c.block_size);
    const json_val * df = root.get("dflash_config");
    const json_val & d  = (df && df->type == json_val::kind::object) ? *df : root;
    get_int(d, "block_size", c.block_size);
    if (c.block_size < 2) {
        throw error("dflash2 config: block_size must be at least 2");
    }
    get_int(d, "mask_token_id", c.mask_token_id);
    if (c.mask_token_id < 0 || c.mask_token_id >= c.vocab_size) {
        throw error("dflash2 config: mask_token_id out of vocabulary range");
    }
    if (const json_val * tl = d.get("target_layer_ids")) {
        if (tl->type != json_val::kind::array || tl->arr.empty()) {
            throw error("dflash2 config: target_layer_ids must be a non-empty array");
        }
        c.target_layer_ids.clear();
        for (const json_val & el : tl->arr) {
            if (el.type != json_val::kind::number || el.num < 0.0 || std::floor(el.num) != el.num) {
                throw error("dflash2 config: target_layer_ids entries must be non-negative integers");
            }
            c.target_layer_ids.push_back((int32_t) el.num);
        }
    } else {
        throw error("dflash2 config: missing target_layer_ids");
    }
    get_int(d, "conv_kernel_size", c.conv_kernel_size);
    get_int(d, "conv_group_size", c.conv_group_size);
    if (c.conv_kernel_size < 0) {
        throw error("dflash2 config: conv_kernel_size must be non-negative");
    }
    if (c.conv_kernel_size > 0) {
        if (c.conv_group_size <= 0 || c.hidden_size % c.conv_group_size != 0) {
            throw error("dflash2 config: conv_group_size must divide hidden_size");
        }
    }
    get_int(d, "selector_rank", c.selector_rank);
    get_int(d, "selector_top_k", c.selector_top_k);
    if (c.selector_rank < 0) {
        throw error("dflash2 config: selector_rank must be non-negative");
    }
    if (c.selector_rank > 0 && c.selector_top_k <= 0) {
        throw error("dflash2 config: selector_top_k must be positive when selector_rank > 0");
    }
    get_float(d, "output_multiplier", c.output_multiplier);
    float sc = 0.0f;
    if (get_float(d, "final_logit_softcapping", sc) && sc > 0.0f) {
        c.has_logit_softcap       = true;
        c.final_logit_softcapping = sc;
    }
    return c;
}

// --- compact safetensors loader (F32 / F16 / BF16) ---------------------------------------------------------------

enum class st_dtype : uint8_t { f32, f16, bf16 };

size_t dtype_bytes(st_dtype t) {
    return t == st_dtype::f32 ? 4u : 2u;
}

struct st_tensor {
    st_dtype             dtype = st_dtype::f32;
    std::vector<int64_t> shape;
    uint64_t             offset = 0;  // relative to data section start
    uint64_t             nbytes = 0;
    std::vector<uint8_t> data;

    int64_t numel() const {
        int64_t p = 1;
        for (int64_t d : shape) {
            p *= d;
        }
        return p;
    }

    void check_shape(std::initializer_list<int64_t> want, const std::string & name) const {
        if (shape.size() != want.size()) {
            throw error("dflash2 safetensors: rank mismatch for " + name);
        }
        size_t i = 0;
        for (int64_t d : want) {
            if (shape[i++] != d) {
                throw error("dflash2 safetensors: shape mismatch for " + name);
            }
        }
    }

    void read_row(int64_t row, int64_t cols, float * dst) const {
        const size_t elem = dtype_bytes(dtype);
        const uint8_t * p = data.data() + (size_t) row * (size_t) cols * elem;
        if (dtype == st_dtype::f32) {
            std::memcpy(dst, p, (size_t) cols * 4u);
        } else if (dtype == st_dtype::bf16) {
            for (int64_t i = 0; i < cols; ++i) {
                uint16_t u = 0;
                std::memcpy(&u, p + (size_t) i * 2u, 2u);
                dst[i] = bf16_to_fp32(u);
            }
        } else {
            for (int64_t i = 0; i < cols; ++i) {
                uint16_t u = 0;
                std::memcpy(&u, p + (size_t) i * 2u, 2u);
                dst[i] = fp16_to_fp32(u);
            }
        }
    }

    float at(int64_t idx) const {
        const size_t elem = dtype_bytes(dtype);
        const uint8_t * p = data.data() + (size_t) idx * elem;
        if (dtype == st_dtype::f32) {
            float f = 0.0f;
            std::memcpy(&f, p, 4u);
            return f;
        }
        uint16_t u = 0;
        std::memcpy(&u, p, 2u);
        return dtype == st_dtype::bf16 ? bf16_to_fp32(u) : fp16_to_fp32(u);
    }

    float dot_row(int64_t row, const float * x, int64_t cols) const {
        const size_t elem = dtype_bytes(dtype);
        const uint8_t * p = data.data() + (size_t) row * (size_t) cols * elem;
        double acc = 0.0;
        if (dtype == st_dtype::f32) {
            const auto * pf = reinterpret_cast<const float *>(p);
            for (int64_t i = 0; i < cols; ++i) {
                acc += (double) pf[i] * (double) x[i];
            }
        } else if (dtype == st_dtype::bf16) {
            for (int64_t i = 0; i < cols; ++i) {
                uint16_t u = 0;
                std::memcpy(&u, p + (size_t) i * 2u, 2u);
                acc += (double) bf16_to_fp32(u) * (double) x[i];
            }
        } else {
            for (int64_t i = 0; i < cols; ++i) {
                uint16_t u = 0;
                std::memcpy(&u, p + (size_t) i * 2u, 2u);
                acc += (double) fp16_to_fp32(u) * (double) x[i];
            }
        }
        return (float) acc;
    }

    // y[r] = dot(W[r, :], x) for r in [0, rows).
    void matvec(const float * x, int64_t rows, int64_t cols, float * y) const {
        for (int64_t r = 0; r < rows; ++r) {
            y[r] = dot_row(r, x, cols);
        }
    }

    // Decode whole tensor to FP32 (for small 1D norms and base kernels).
    std::vector<float> to_f32() const {
        const int64_t n = numel();
        std::vector<float> out((size_t) n);
        read_row(0, n, out.data());
        return out;
    }
};

uint64_t read_u64_le(const uint8_t * b) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (uint64_t) b[i] << (8 * i);
    }
    return v;
}

std::map<std::string, st_tensor> load_safetensors(const std::filesystem::path & path, size_t & total_bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw error("dflash2: cannot open " + path.u8string());
    }
    const std::streamoff fsz_off = f.tellg();
    if (fsz_off < 8) {
        throw error("dflash2 safetensors: truncated file " + path.u8string());
    }
    const uint64_t fsz = (uint64_t) fsz_off;
    f.seekg(0, std::ios::beg);
    uint8_t hdr_len_bytes[8];
    if (!f.read(reinterpret_cast<char *>(hdr_len_bytes), 8)) {
        throw error("dflash2 safetensors: failed reading header length");
    }
    const uint64_t hdr_len = read_u64_le(hdr_len_bytes);
    if (hdr_len == 0 || hdr_len > (100ull << 20) || hdr_len > fsz - 8) {
        throw error("dflash2 safetensors: invalid header length");
    }
    std::string hdr((size_t) hdr_len, '\0');
    if (!f.read(&hdr[0], (std::streamsize) hdr_len)) {
        throw error("dflash2 safetensors: failed reading header JSON");
    }
    const json_val root = json_parser(hdr.data(), hdr.size()).parse();
    if (root.type != json_val::kind::object) {
        throw error("dflash2 safetensors: header must be a JSON object");
    }
    const uint64_t data_base = 8 + hdr_len;
    const uint64_t data_size = fsz - data_base;

    std::map<std::string, st_tensor> out;
    total_bytes = 0;
    for (const auto & kv : root.obj) {
        if (kv.first == "__metadata__") {
            continue;
        }
        const json_val & meta = kv.second;
        if (meta.type != json_val::kind::object) {
            throw error("dflash2 safetensors: bad metadata for tensor " + kv.first);
        }
        const json_val * dt = meta.get("dtype");
        const json_val * sh = meta.get("shape");
        const json_val * of = meta.get("data_offsets");
        if (!dt || dt->type != json_val::kind::string || !sh || sh->type != json_val::kind::array || !of ||
            of->type != json_val::kind::array || of->arr.size() != 2) {
            throw error("dflash2 safetensors: incomplete metadata for tensor " + kv.first);
        }
        st_tensor t;
        if (dt->str == "F32") {
            t.dtype = st_dtype::f32;
        } else if (dt->str == "BF16") {
            t.dtype = st_dtype::bf16;
        } else if (dt->str == "F16") {
            t.dtype = st_dtype::f16;
        } else {
            throw error("dflash2 safetensors: unsupported dtype " + dt->str + " for " + kv.first);
        }
        uint64_t numel = 1;
        for (const json_val & d : sh->arr) {
            if (d.type != json_val::kind::number || d.num < 0.0 || std::floor(d.num) != d.num) {
                throw error("dflash2 safetensors: invalid shape for " + kv.first);
            }
            const int64_t dim = (int64_t) d.num;
            if (dim > 0 && numel > (std::numeric_limits<uint64_t>::max() / (uint64_t) dim)) {
                throw error("dflash2 safetensors: shape overflow for " + kv.first);
            }
            numel *= (uint64_t) dim;
            t.shape.push_back(dim);
        }
        const double s_off = of->arr[0].num;
        const double e_off = of->arr[1].num;
        if (of->arr[0].type != json_val::kind::number || of->arr[1].type != json_val::kind::number || s_off < 0.0 ||
            e_off < s_off || std::floor(s_off) != s_off || std::floor(e_off) != e_off) {
            throw error("dflash2 safetensors: invalid data_offsets for " + kv.first);
        }
        const uint64_t off0 = (uint64_t) s_off;
        const uint64_t off1 = (uint64_t) e_off;
        const uint64_t span = off1 - off0;
        const uint64_t elem = (uint64_t) dtype_bytes(t.dtype);
        if (off1 > data_size || numel > std::numeric_limits<uint64_t>::max() / elem || span != numel * elem) {
            throw error("dflash2 safetensors: byte range mismatch for " + kv.first);
        }
        t.offset = off0;
        t.nbytes = span;
        t.data.resize((size_t) span);
        if (span > 0) {
            f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
            if (!f.read(reinterpret_cast<char *>(t.data.data()), (std::streamsize) span)) {
                throw error("dflash2 safetensors: failed reading tensor " + kv.first);
            }
        }
        total_bytes += (size_t) span;
        out.emplace(kv.first, std::move(t));
    }
    return out;
}

st_tensor take_tensor(std::map<std::string, st_tensor> & tensors, const std::string & name,
                      const std::string & alt = std::string()) {
    auto it = tensors.find(name);
    if (it != tensors.end()) {
        st_tensor out = std::move(it->second);
        tensors.erase(it);
        return out;
    }
    if (!alt.empty()) {
        it = tensors.find(alt);
        if (it != tensors.end()) {
            st_tensor out = std::move(it->second);
            tensors.erase(it);
            return out;
        }
    }
    throw error("dflash2 safetensors: missing tensor " + name);
}

// --- elementary math helpers (double accumulation, deterministic) ------------------------------------------------

void rms_norm(const float * x, const float * w, int32_t n, float eps, bool gemma, float * out) {
    double sum2 = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double v = (double) x[i];
        sum2 += v * v;
    }
    const double inv = 1.0 / std::sqrt(sum2 / (double) n + (double) eps);
    for (int32_t i = 0; i < n; ++i) {
        const double scale = gemma ? (1.0 + (double) w[i]) : (double) w[i];
        out[i]             = (float) ((double) x[i] * inv * scale);
    }
}

void apply_rope_neox(float * vec, int32_t n_heads, int32_t head_dim, int32_t n_rot, float theta, int32_t pos,
                     bool neox) {
    const int32_t half = n_rot / 2;
    const float   exp_step = -2.0f / (float) n_rot;
    for (int32_t p = 0; p < half; ++p) {
        const float freq  = q4r_pow(theta, (float) p * exp_step);
        const float angle = (float) pos * freq;
        const float c     = q4r_cos(angle);
        const float s     = q4r_sin(angle);
        for (int32_t h = 0; h < n_heads; ++h) {
            float * hd = vec + (size_t) h * (size_t) head_dim;
            float & x0 = neox ? hd[p] : hd[2 * p];
            float & x1 = neox ? hd[p + half] : hd[2 * p + 1];
            const float r0 = x0 * c - x1 * s;
            const float r1 = x0 * s + x1 * c;
            x0             = r0;
            x1             = r1;
        }
    }
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

struct conv_weights {
    std::vector<float> base_kernel;  // [2, taps, H]
    st_tensor          kernel_proj;  // [2 * taps * num_groups, H]
    int32_t            taps       = 0;
    int32_t            group_size = 0;
    int32_t            num_groups = 0;
};

struct layer_weights {
    std::vector<float> input_ln;
    std::vector<float> post_attn_ln;
    st_tensor          q_proj;
    st_tensor          k_proj;
    st_tensor          v_proj;
    st_tensor          o_proj;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    st_tensor          gate_proj;
    st_tensor          up_proj;
    st_tensor          down_proj;
    conv_weights       attn_conv;
    conv_weights       mlp_conv;
};

}  // namespace

struct dflash2_model::impl {
    dflash2_config             cfg;
    size_t                     total_bytes  = 0;
    size_t                     tensor_count = 0;
    int32_t                    q_dim        = 0;
    int32_t                    kv_dim       = 0;
    int32_t                    n_rot        = 0;
    bool                       has_embed    = false;
    bool                       has_conv     = false;
    bool                       has_selector = false;
    st_tensor                  embed_tokens;
    st_tensor                  fc;
    std::vector<float>         hidden_norm;
    std::vector<float>         final_norm;
    std::vector<layer_weights> layers;
    st_tensor                  sel_h_proj;
    st_tensor                  sel_pred;
    st_tensor                  sel_succ;

    void apply_conv(const conv_weights & cw, const float * x, int32_t n, const float * delta_all, int32_t side,
                    std::vector<float> & out) const {
        const int32_t H          = cfg.hidden_size;
        const int32_t T          = cw.taps;
        const int32_t G          = cw.num_groups;
        const int32_t GS         = cw.group_size;
        const int32_t stride_tok = 2 * T * G;
        const float * base_side  = cw.base_kernel.data() + (size_t) side * (size_t) T * (size_t) H;
        out.assign((size_t) n * (size_t) H, 0.0f);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t bpos = i % cfg.block_size;
            const float * drow = delta_all + (size_t) i * (size_t) stride_tok + (size_t) side * (size_t) T * (size_t) G;
            float *       y    = out.data() + (size_t) i * (size_t) H;
            for (int32_t t = 0; t < T; ++t) {
                if (t > bpos) {
                    continue;
                }
                const float * xsrc = x + (size_t) (i - t) * (size_t) H;
                const float * brow = base_side + (size_t) t * (size_t) H;
                const float * dt   = drow + (size_t) t * (size_t) G;
                for (int32_t g = 0; g < G; ++g) {
                    const float dv = dt[g];
                    const int32_t base_c = g * GS;
                    for (int32_t s = 0; s < GS; ++s) {
                        const int32_t c = base_c + s;
                        y[c] += (brow[c] + dv) * xsrc[c];
                    }
                }
            }
        }
    }
};

dflash2_model::dflash2_model(std::unique_ptr<impl> p) : p_(std::move(p)) {}
dflash2_model::~dflash2_model() = default;

std::unique_ptr<dflash2_model> dflash2_model::load(const std::string & dir) {
    const std::filesystem::path root = std::filesystem::u8path(dir);
    auto                        p    = std::make_unique<impl>();
    p->cfg                           = parse_config(root / "config.json");
    const dflash2_config & c         = p->cfg;
    p->q_dim                         = c.num_attention_heads * c.head_dim;
    p->kv_dim                        = c.num_key_value_heads * c.head_dim;
    p->n_rot                         = (int32_t) ((float) c.head_dim * c.partial_rotary_factor);
    if (p->n_rot <= 0 || (p->n_rot & 1) != 0) {
        throw error("dflash2 config: rotary dimension must be a positive even integer");
    }

    auto tensors = load_safetensors(root / "model.safetensors", p->total_bytes);
    p->tensor_count = tensors.size();

    const int64_t H  = c.hidden_size;
    const int64_t I  = c.intermediate_size;
    const int64_t C  = (int64_t) c.target_layer_ids.size();
    const int64_t V  = c.vocab_size;
    const int64_t Q  = p->q_dim;
    const int64_t KV = p->kv_dim;
    const int64_t D  = c.head_dim;

    auto opt_embed = tensors.find("embed_tokens.weight");
    if (opt_embed == tensors.end()) {
        opt_embed = tensors.find("model.embed_tokens.weight");
    }
    if (opt_embed != tensors.end()) {
        opt_embed->second.check_shape({V, H}, opt_embed->first);
        p->embed_tokens = std::move(opt_embed->second);
        p->has_embed    = true;
    }

    {
        st_tensor t = take_tensor(tensors, "fc.weight");
        t.check_shape({H, C * H}, "fc.weight");
        p->fc = std::move(t);
    }
    {
        st_tensor t = take_tensor(tensors, "hidden_norm.weight");
        t.check_shape({H}, "hidden_norm.weight");
        p->hidden_norm = t.to_f32();
    }
    {
        st_tensor t = take_tensor(tensors, "norm.weight", "model.norm.weight");
        t.check_shape({H}, "norm.weight");
        p->final_norm = t.to_f32();
    }

    p->has_conv = c.conv_kernel_size > 0;
    p->layers.resize((size_t) c.num_hidden_layers);
    for (int32_t l = 0; l < c.num_hidden_layers; ++l) {
        layer_weights &   lw   = p->layers[(size_t) l];
        const std::string p0   = "layers." + std::to_string(l) + ".";
        const std::string p1   = "model.layers." + std::to_string(l) + ".";
        auto get_l = [&](const std::string & suffix) -> st_tensor {
            return take_tensor(tensors, p0 + suffix, p1 + suffix);
        };
        {
            st_tensor t = get_l("input_layernorm.weight");
            t.check_shape({H}, p0 + "input_layernorm.weight");
            lw.input_ln = t.to_f32();
        }
        {
            st_tensor t = get_l("post_attention_layernorm.weight");
            t.check_shape({H}, p0 + "post_attention_layernorm.weight");
            lw.post_attn_ln = t.to_f32();
        }
        {
            st_tensor t = get_l("self_attn.q_proj.weight");
            t.check_shape({Q, H}, p0 + "self_attn.q_proj.weight");
            lw.q_proj = std::move(t);
        }
        {
            st_tensor t = get_l("self_attn.k_proj.weight");
            t.check_shape({KV, H}, p0 + "self_attn.k_proj.weight");
            lw.k_proj = std::move(t);
        }
        {
            st_tensor t = get_l("self_attn.v_proj.weight");
            t.check_shape({KV, H}, p0 + "self_attn.v_proj.weight");
            lw.v_proj = std::move(t);
        }
        {
            st_tensor t = get_l("self_attn.o_proj.weight");
            t.check_shape({H, Q}, p0 + "self_attn.o_proj.weight");
            lw.o_proj = std::move(t);
        }
        {
            st_tensor t = get_l("self_attn.q_norm.weight");
            t.check_shape({D}, p0 + "self_attn.q_norm.weight");
            lw.q_norm = t.to_f32();
        }
        {
            st_tensor t = get_l("self_attn.k_norm.weight");
            t.check_shape({D}, p0 + "self_attn.k_norm.weight");
            lw.k_norm = t.to_f32();
        }
        {
            st_tensor t = get_l("mlp.gate_proj.weight");
            t.check_shape({I, H}, p0 + "mlp.gate_proj.weight");
            lw.gate_proj = std::move(t);
        }
        {
            st_tensor t = get_l("mlp.up_proj.weight");
            t.check_shape({I, H}, p0 + "mlp.up_proj.weight");
            lw.up_proj = std::move(t);
        }
        {
            st_tensor t = get_l("mlp.down_proj.weight");
            t.check_shape({H, I}, p0 + "mlp.down_proj.weight");
            lw.down_proj = std::move(t);
        }
        if (p->has_conv) {
            const int64_t T = c.conv_kernel_size;
            const int64_t G = c.hidden_size / c.conv_group_size;
            auto load_conv = [&](const std::string & sub, conv_weights & cw) {
                cw.taps       = c.conv_kernel_size;
                cw.group_size = c.conv_group_size;
                cw.num_groups = (int32_t) G;
                st_tensor bk = get_l(sub + ".base_kernel");
                bk.check_shape({2, T, H}, p0 + sub + ".base_kernel");
                cw.base_kernel = bk.to_f32();
                st_tensor kp = get_l(sub + ".kernel_projection.weight");
                kp.check_shape({2 * T * G, H}, p0 + sub + ".kernel_projection.weight");
                cw.kernel_proj = std::move(kp);
            };
            load_conv("attention_conv", lw.attn_conv);
            load_conv("mlp_conv", lw.mlp_conv);
        }
    }

    p->has_selector = c.selector_rank > 0;
    if (p->has_selector) {
        const int64_t R = c.selector_rank;
        {
            st_tensor t = take_tensor(tensors, "candidate_selector.hidden_projection.weight");
            t.check_shape({R, H}, "candidate_selector.hidden_projection.weight");
            p->sel_h_proj = std::move(t);
        }
        {
            st_tensor t = take_tensor(tensors, "candidate_selector.predecessor_codebook");
            t.check_shape({V, R}, "candidate_selector.predecessor_codebook");
            p->sel_pred = std::move(t);
        }
        {
            st_tensor t = take_tensor(tensors, "candidate_selector.successor_codebook");
            t.check_shape({V, R}, "candidate_selector.successor_codebook");
            p->sel_succ = std::move(t);
        }
    }

    return std::unique_ptr<dflash2_model>(new dflash2_model(std::move(p)));
}

const dflash2_config & dflash2_model::cfg() const {
    return p_->cfg;
}
size_t dflash2_model::tensor_bytes() const {
    return p_->total_bytes;
}
size_t dflash2_model::tensor_count() const {
    return p_->tensor_count;
}
bool dflash2_model::has_embed_tokens() const {
    return p_->has_embed;
}
bool dflash2_model::has_selector() const {
    return p_->has_selector;
}

bool dflash2_model::embed_row(int32_t token_id, float * out) const {
    if (!p_->has_embed) {
        return false;
    }
    if (token_id < 0 || token_id >= p_->cfg.vocab_size) {
        throw error("dflash2: token id outside embedding vocabulary");
    }
    p_->embed_tokens.read_row(token_id, p_->cfg.hidden_size, out);
    return true;
}

void dflash2_model::conv_prepare(int32_t layer, bool is_mlp, const float * x, int32_t n, std::vector<float> & x_out,
                                 std::vector<float> & coeffs_out) const {
    const layer_weights & lw = p_->layers.at((size_t) layer);
    const conv_weights &  cw = is_mlp ? lw.mlp_conv : lw.attn_conv;
    if (cw.taps <= 0) {
        x_out.assign(x, x + (size_t) n * (size_t) p_->cfg.hidden_size);
        coeffs_out.clear();
        return;
    }
    const int32_t stride = 2 * cw.taps * cw.num_groups;
    coeffs_out.resize((size_t) n * (size_t) stride);
    for (int32_t i = 0; i < n; ++i) {
        cw.kernel_proj.matvec(x + (size_t) i * (size_t) p_->cfg.hidden_size, stride, p_->cfg.hidden_size,
                              coeffs_out.data() + (size_t) i * (size_t) stride);
    }
    p_->apply_conv(cw, x, n, coeffs_out.data(), /*side=*/0, x_out);
}

void dflash2_model::conv_finish(int32_t layer, bool is_mlp, const float * x, int32_t n, const float * coeffs,
                                std::vector<float> & x_out) const {
    const layer_weights & lw = p_->layers.at((size_t) layer);
    const conv_weights &  cw = is_mlp ? lw.mlp_conv : lw.attn_conv;
    if (cw.taps <= 0) {
        x_out.assign(x, x + (size_t) n * (size_t) p_->cfg.hidden_size);
        return;
    }
    p_->apply_conv(cw, x, n, coeffs, /*side=*/1, x_out);
}

void dflash2_model::project_context(const float * taps_concat, int32_t n, std::vector<float> & out) const {
    const int32_t H = p_->cfg.hidden_size;
    const int32_t W = (int32_t) p_->cfg.target_layer_ids.size() * H;
    out.resize((size_t) n * (size_t) H);
    std::vector<float> proj((size_t) H);
    for (int32_t i = 0; i < n; ++i) {
        p_->fc.matvec(taps_concat + (size_t) i * (size_t) W, H, W, proj.data());
        rms_norm(proj.data(), p_->hidden_norm.data(), H, p_->cfg.rms_norm_eps, p_->cfg.use_gemma_norm,
                 out.data() + (size_t) i * (size_t) H);
    }
}

void dflash2_model::context_kv(int32_t layer, const float * h, int32_t pos, float * k_out, float * v_out) const {
    const layer_weights & lw = p_->layers.at((size_t) layer);
    const int32_t         H  = p_->cfg.hidden_size;
    const int32_t         KV = p_->kv_dim;
    const int32_t         D  = p_->cfg.head_dim;
    lw.k_proj.matvec(h, KV, H, k_out);
    lw.v_proj.matvec(h, KV, H, v_out);
    for (int32_t kh = 0; kh < p_->cfg.num_key_value_heads; ++kh) {
        float * head = k_out + (size_t) kh * (size_t) D;
        rms_norm(head, lw.k_norm.data(), D, p_->cfg.rms_norm_eps, p_->cfg.use_gemma_norm, head);
    }
    apply_rope_neox(k_out, p_->cfg.num_key_value_heads, D, p_->n_rot, p_->cfg.rope_theta, pos,
                    p_->cfg.rope_is_neox_style);
}

void dflash2_model::init_cache(kv_cache & c) const {
    const int32_t L = p_->cfg.num_hidden_layers;
    c.cap           = p_->cfg.sliding_window;
    c.k.assign((size_t) L, std::vector<float>());
    c.v.assign((size_t) L, std::vector<float>());
    if (c.cap > 0) {
        for (int32_t l = 0; l < L; ++l) {
            c.k[(size_t) l].assign((size_t) c.cap * (size_t) p_->kv_dim, 0.0f);
            c.v[(size_t) l].assign((size_t) c.cap * (size_t) p_->kv_dim, 0.0f);
        }
        c.pos.assign((size_t) c.cap, -1);
    } else {
        c.pos.clear();
    }
    c.len       = 0;
    c.first_pos = 0;
    c.count     = 0;
}

void dflash2_model::reset_cache(kv_cache & c) const {
    if (c.k.size() != (size_t) p_->cfg.num_hidden_layers) {
        init_cache(c);
        return;
    }
    if (c.cap == 0) {
        for (auto & v : c.k) {
            v.clear();
        }
        for (auto & v : c.v) {
            v.clear();
        }
        c.pos.clear();
    } else {
        std::fill(c.pos.begin(), c.pos.end(), -1);
    }
    c.len       = 0;
    c.first_pos = 0;
    c.count     = 0;
}

bool dflash2_model::rewind_cache(kv_cache & c, int32_t target_len) const {
    if (target_len < 0) {
        return false;
    }
    if (target_len == 0) {
        reset_cache(c);
        return true;
    }
    if (target_len == c.len) {
        return true;
    }
    if (target_len < c.first_pos || target_len > c.len) {
        return false;
    }
    if (c.cap == 0) {
        const size_t n = (size_t) target_len;
        for (auto & v : c.k) {
            v.resize(n * (size_t) p_->kv_dim);
        }
        for (auto & v : c.v) {
            v.resize(n * (size_t) p_->kv_dim);
        }
        c.pos.resize(n);
    }
    c.len   = target_len;
    c.count = c.len - c.first_pos;
    return true;
}

void dflash2_model::append_context(kv_cache & c, const float * taps_concat, int32_t n, int32_t pos_start) const {
    if (n <= 0) {
        return;
    }
    if (c.k.size() != (size_t) p_->cfg.num_hidden_layers) {
        init_cache(c);
    }
    if (pos_start != c.len) {
        throw error("dflash2: non-contiguous context append position");
    }
    const int32_t L  = p_->cfg.num_hidden_layers;
    const int32_t H  = p_->cfg.hidden_size;
    const int32_t KV = p_->kv_dim;
    std::vector<float> ctx_h;
    project_context(taps_concat, n, ctx_h);
    std::vector<float> krow((size_t) KV), vrow((size_t) KV);

    for (int32_t i = 0; i < n; ++i) {
        const int32_t pos = pos_start + i;
        const float * h   = ctx_h.data() + (size_t) i * (size_t) H;
        for (int32_t l = 0; l < L; ++l) {
            context_kv(l, h, pos, krow.data(), vrow.data());
            if (c.cap > 0) {
                const size_t slot = (size_t) (pos % c.cap);
                std::memcpy(c.k[(size_t) l].data() + slot * (size_t) KV, krow.data(), (size_t) KV * sizeof(float));
                std::memcpy(c.v[(size_t) l].data() + slot * (size_t) KV, vrow.data(), (size_t) KV * sizeof(float));
            } else {
                c.k[(size_t) l].insert(c.k[(size_t) l].end(), krow.begin(), krow.end());
                c.v[(size_t) l].insert(c.v[(size_t) l].end(), vrow.begin(), vrow.end());
            }
        }
        if (c.cap > 0) {
            c.pos[(size_t) (pos % c.cap)] = pos;
        } else {
            c.pos.push_back(pos);
        }
        c.len = pos + 1;
        if (c.cap > 0 && c.len - c.first_pos > c.cap) {
            c.first_pos = c.len - c.cap;
        }
        c.count = c.len - c.first_pos;
    }
}

void dflash2_model::forward_block(const kv_cache & ctx, const float * block_embd, int32_t n,
                                  std::vector<float> & hidden_out) const {
    if (n <= 0) {
        hidden_out.clear();
        return;
    }
    const dflash2_config & c     = p_->cfg;
    const int32_t          L     = c.num_hidden_layers;
    const int32_t          H     = c.hidden_size;
    const int32_t          I     = c.intermediate_size;
    const int32_t          NH    = c.num_attention_heads;
    const int32_t          NKV   = c.num_key_value_heads;
    const int32_t          GRP   = NH / NKV;
    const int32_t          D     = c.head_dim;
    const int32_t          Q     = p_->q_dim;
    const int32_t          KV    = p_->kv_dim;
    const double           scale = 1.0 / std::sqrt((double) D);

    std::vector<float> res(block_embd, block_embd + (size_t) n * (size_t) H);
    std::vector<float> h((size_t) n * (size_t) H);
    std::vector<float> conv_in, conv_coeff, conv_out;
    std::vector<float> q_all((size_t) n * (size_t) Q);
    std::vector<float> k_blk((size_t) n * (size_t) KV);
    std::vector<float> v_blk((size_t) n * (size_t) KV);
    std::vector<float> attn_ctx((size_t) n * (size_t) Q);
    std::vector<float> sub_out((size_t) n * (size_t) H);
    std::vector<float> gate((size_t) I), up((size_t) I), mid((size_t) I);
    std::vector<double> scores;

    for (int32_t l = 0; l < L; ++l) {
        const layer_weights & lw = p_->layers[(size_t) l];
        // Pre-attention RMSNorm
        for (int32_t i = 0; i < n; ++i) {
            rms_norm(res.data() + (size_t) i * (size_t) H, lw.input_ln.data(), H, c.rms_norm_eps, c.use_gemma_norm,
                     h.data() + (size_t) i * (size_t) H);
        }
        const float * attn_x = h.data();
        if (p_->has_conv) {
            conv_prepare(l, /*is_mlp=*/false, h.data(), n, conv_in, conv_coeff);
            attn_x = conv_in.data();
        }
        // Q, K, V projections + Q/K RMSNorm + NeoX RoPE (block K/V stays local: save_kv_cache = false)
        for (int32_t i = 0; i < n; ++i) {
            const float * xi  = attn_x + (size_t) i * (size_t) H;
            float *       qi  = q_all.data() + (size_t) i * (size_t) Q;
            float *       ki  = k_blk.data() + (size_t) i * (size_t) KV;
            float *       vi  = v_blk.data() + (size_t) i * (size_t) KV;
            const int32_t pos = ctx.len + i;
            lw.q_proj.matvec(xi, Q, H, qi);
            lw.k_proj.matvec(xi, KV, H, ki);
            lw.v_proj.matvec(xi, KV, H, vi);
            for (int32_t qh = 0; qh < NH; ++qh) {
                float * qd = qi + (size_t) qh * (size_t) D;
                rms_norm(qd, lw.q_norm.data(), D, c.rms_norm_eps, c.use_gemma_norm, qd);
            }
            for (int32_t kh = 0; kh < NKV; ++kh) {
                float * kd = ki + (size_t) kh * (size_t) D;
                rms_norm(kd, lw.k_norm.data(), D, c.rms_norm_eps, c.use_gemma_norm, kd);
            }
            apply_rope_neox(qi, NH, D, p_->n_rot, c.rope_theta, pos, c.rope_is_neox_style);
            apply_rope_neox(ki, NKV, D, p_->n_rot, c.rope_theta, pos, c.rope_is_neox_style);
        }

        // GQA attention over retained context KV + current draft block KV
        const std::vector<float> & ck = ctx.k[(size_t) l];
        const std::vector<float> & cv = ctx.v[(size_t) l];
        for (int32_t i = 0; i < n; ++i) {
            const int32_t q_pos    = ctx.len + i;
            const int32_t blk_end  = c.is_causal ? (i + 1) : n;
            const int32_t win_lo   = c.sliding_window > 0 ? (q_pos - (c.sliding_window - 1)) : 0;
            const int32_t ctx_lo   = std::max(ctx.first_pos, win_lo);
            const int32_t ctx_span = ctx.len > ctx_lo ? (ctx.len - ctx_lo) : 0;
            const int32_t total_kv = ctx_span + blk_end;
            scores.resize((size_t) total_kv);

            for (int32_t qh = 0; qh < NH; ++qh) {
                const int32_t kh   = qh / GRP;
                const float * qrow = q_all.data() + (size_t) i * (size_t) Q + (size_t) qh * (size_t) D;
                double        mx   = -std::numeric_limits<double>::infinity();
                int32_t       idx  = 0;

                for (int32_t kp = ctx_lo; kp < ctx.len; ++kp) {
                    const size_t  slot = ctx.cap > 0 ? (size_t) (kp % ctx.cap) : (size_t) kp;
                    const float * krow = ck.data() + slot * (size_t) KV + (size_t) kh * (size_t) D;
                    double        dot  = 0.0;
                    for (int32_t d = 0; d < D; ++d) {
                        dot += (double) qrow[d] * (double) krow[d];
                    }
                    const double s = dot * scale;
                    scores[(size_t) idx++] = s;
                    if (s > mx) {
                        mx = s;
                    }
                }
                for (int32_t bj = 0; bj < blk_end; ++bj) {
                    const float * krow = k_blk.data() + (size_t) bj * (size_t) KV + (size_t) kh * (size_t) D;
                    double        dot  = 0.0;
                    for (int32_t d = 0; d < D; ++d) {
                        dot += (double) qrow[d] * (double) krow[d];
                    }
                    const double s = dot * scale;
                    scores[(size_t) idx++] = s;
                    if (s > mx) {
                        mx = s;
                    }
                }
                double denom = 0.0;
                for (int32_t t = 0; t < total_kv; ++t) {
                    scores[(size_t) t] = std::exp(scores[(size_t) t] - mx);
                    denom += scores[(size_t) t];
                }
                const double inv_denom = denom > 0.0 ? (1.0 / denom) : 0.0;
                float *      o_dst     = attn_ctx.data() + (size_t) i * (size_t) Q + (size_t) qh * (size_t) D;
                for (int32_t d = 0; d < D; ++d) {
                    double  acc = 0.0;
                    int32_t t   = 0;
                    for (int32_t kp = ctx_lo; kp < ctx.len; ++kp) {
                        const size_t  slot = ctx.cap > 0 ? (size_t) (kp % ctx.cap) : (size_t) kp;
                        const float * vrow = cv.data() + slot * (size_t) KV + (size_t) kh * (size_t) D;
                        acc += scores[(size_t) t++] * (double) vrow[d];
                    }
                    for (int32_t bj = 0; bj < blk_end; ++bj) {
                        const float * vrow = v_blk.data() + (size_t) bj * (size_t) KV + (size_t) kh * (size_t) D;
                        acc += scores[(size_t) t++] * (double) vrow[d];
                    }
                    o_dst[d] = (float) (acc * inv_denom);
                }
            }
        }

        // o_proj + optional output conv + residual add + post_attention_layernorm
        for (int32_t i = 0; i < n; ++i) {
            lw.o_proj.matvec(attn_ctx.data() + (size_t) i * (size_t) Q, H, Q,
                             sub_out.data() + (size_t) i * (size_t) H);
        }
        const float * attn_delta = sub_out.data();
        if (p_->has_conv) {
            conv_finish(l, /*is_mlp=*/false, sub_out.data(), n, conv_coeff.data(), conv_out);
            attn_delta = conv_out.data();
        }
        for (size_t k = 0; k < (size_t) n * (size_t) H; ++k) {
            res[k] += attn_delta[k];
        }
        for (int32_t i = 0; i < n; ++i) {
            rms_norm(res.data() + (size_t) i * (size_t) H, lw.post_attn_ln.data(), H, c.rms_norm_eps, c.use_gemma_norm,
                     h.data() + (size_t) i * (size_t) H);
        }

        // MLP (SwiGLU) + optional grouped conv + residual add
        const float * mlp_x = h.data();
        if (p_->has_conv) {
            conv_prepare(l, /*is_mlp=*/true, h.data(), n, conv_in, conv_coeff);
            mlp_x = conv_in.data();
        }
        for (int32_t i = 0; i < n; ++i) {
            const float * xi = mlp_x + (size_t) i * (size_t) H;
            lw.gate_proj.matvec(xi, I, H, gate.data());
            lw.up_proj.matvec(xi, I, H, up.data());
            for (int32_t j = 0; j < I; ++j) {
                mid[(size_t) j] = silu(gate[(size_t) j]) * up[(size_t) j];
            }
            lw.down_proj.matvec(mid.data(), H, I, sub_out.data() + (size_t) i * (size_t) H);
        }
        const float * mlp_delta = sub_out.data();
        if (p_->has_conv) {
            conv_finish(l, /*is_mlp=*/true, sub_out.data(), n, conv_coeff.data(), conv_out);
            mlp_delta = conv_out.data();
        }
        for (size_t k = 0; k < (size_t) n * (size_t) H; ++k) {
            res[k] += mlp_delta[k];
        }
    }

    hidden_out.resize((size_t) n * (size_t) H);
    for (int32_t i = 0; i < n; ++i) {
        rms_norm(res.data() + (size_t) i * (size_t) H, p_->final_norm.data(), H, c.rms_norm_eps, c.use_gemma_norm,
                 hidden_out.data() + (size_t) i * (size_t) H);
    }
}

void dflash2_model::select_tokens(const float * hidden_out, int32_t n_slots, int32_t anchor_id, int32_t n_max,
                                  int32_t n_free, float p_min, const head_logits_fn & head_fn,
                                  std::vector<int32_t> & tokens_out, std::vector<float> & cum_out) const {
    tokens_out.clear();
    cum_out.clear();
    const int32_t count = std::min(n_slots, n_max);
    if (count <= 0) {
        return;
    }
    const dflash2_config & c = p_->cfg;
    const int32_t          H = c.hidden_size;
    const int32_t          V = c.vocab_size;

    std::vector<float>   logits;
    std::vector<int32_t> ord;
    std::vector<float>   pred_row, succ_row, h_proj, ctx_vec, scores;
    if (p_->has_selector) {
        const int32_t R = c.selector_rank;
        pred_row.resize((size_t) R);
        succ_row.resize((size_t) R);
        h_proj.resize((size_t) R);
        ctx_vec.resize((size_t) R);
    }

    int32_t prev_id = anchor_id;
    float   cum     = 1.0f;

    for (int32_t e = 0; e < count; ++e) {
        // Slot 0 of the block is the anchor; predictions read hidden rows 1 .. n_slots.
        const float * hrow = hidden_out + (size_t) (e + 1) * (size_t) H;
        if (!head_fn(hrow, logits) || (int32_t) logits.size() != V) {
            throw error("dflash2: target head_logits failed or returned wrong vocabulary size");
        }
        // Optional unary logit scaling / softcap (matches DFlash2DraftModel._transform_unary_logits).
        if (c.output_multiplier != 1.0f || c.has_logit_softcap) {
            const float mul = c.output_multiplier;
            const float cap = c.final_logit_softcapping;
            for (int32_t v = 0; v < V; ++v) {
                float lv = logits[(size_t) v] * mul;
                if (c.has_logit_softcap) {
                    lv = std::tanh(lv / cap) * cap;
                }
                logits[(size_t) v] = lv;
            }
        }
        for (int32_t v = 0; v < V; ++v) {
            if (!std::isfinite(logits[(size_t) v])) {
                return;
            }
        }

        if ((int32_t) ord.size() != V) {
            ord.resize((size_t) V);
        }
        for (int32_t v = 0; v < V; ++v) {
            ord[(size_t) v] = v;
        }
        const int32_t top_k = p_->has_selector ? std::min(c.selector_top_k, V) : std::min<int32_t>(10, V);
        std::partial_sort(ord.begin(), ord.begin() + top_k, ord.end(), [&](int32_t a, int32_t b) {
            const float la = logits[(size_t) a];
            const float lb = logits[(size_t) b];
            return la > lb || (la == lb && a < b);
        });

        int32_t chosen_id = ord[0];
        float   chosen_p  = 1.0f;

        if (p_->has_selector) {
            if (prev_id < 0 || prev_id >= V) {
                return;
            }
            const int32_t R = c.selector_rank;
            p_->sel_h_proj.matvec(hrow, R, H, h_proj.data());
            p_->sel_pred.read_row(prev_id, R, pred_row.data());
            for (int32_t r = 0; r < R; ++r) {
                ctx_vec[(size_t) r] = pred_row[(size_t) r] * h_proj[(size_t) r];
            }
            scores.resize((size_t) top_k);
            int32_t best_k = 0;
            for (int32_t k = 0; k < top_k; ++k) {
                const int32_t cid = ord[(size_t) k];
                p_->sel_succ.read_row(cid, R, succ_row.data());
                double dot = 0.0;
                for (int32_t r = 0; r < R; ++r) {
                    dot += (double) ctx_vec[(size_t) r] * (double) succ_row[(size_t) r];
                }
                scores[(size_t) k] = (float) ((double) logits[(size_t) cid] + dot);
                if (k == 0 || scores[(size_t) k] > scores[(size_t) best_k] ||
                    (scores[(size_t) k] == scores[(size_t) best_k] && cid < ord[(size_t) best_k])) {
                    best_k = k;
                }
            }
            const float mx = scores[(size_t) best_k];
            double      sum = 0.0;
            for (int32_t k = 0; k < top_k; ++k) {
                sum += std::exp((double) (scores[(size_t) k] - mx));
            }
            chosen_id = ord[(size_t) best_k];
            chosen_p  = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
        } else {
            const float mx  = logits[(size_t) ord[0]];
            double      sum = 0.0;
            for (int32_t k = 0; k < top_k; ++k) {
                sum += std::exp((double) (logits[(size_t) ord[(size_t) k]] - mx));
            }
            chosen_p = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
        }

        if (e >= n_free && chosen_p < p_min) {
            break;
        }
        cum *= chosen_p;
        tokens_out.push_back(chosen_id);
        cum_out.push_back(cum);
        prev_id = chosen_id;
    }
}

// --- dflash2_drafter ---------------------------------------------------------------------------------------------

dflash2_drafter::dflash2_drafter(std::shared_ptr<const dflash2_model> mdl) : mdl_(std::move(mdl)) {
    if (!mdl_) {
        throw error("dflash2_drafter: null model");
    }
    mdl_->init_cache(ctx_);
}

dflash2_drafter::~dflash2_drafter() = default;

void dflash2_drafter::reset_context() {
    mdl_->reset_cache(ctx_);
}

bool dflash2_drafter::rewind_context(int64_t target_len) {
    if (target_len < 0 || target_len > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    return mdl_->rewind_cache(ctx_, (int32_t) target_len);
}

void dflash2_drafter::begin(const int32_t *, size_t) {
    // Context KV is filled via observe_append() from prefill and verified rounds.
}

void dflash2_drafter::observe_append(backend * be, int32_t seq, int64_t pos0, int64_t n_appended, int64_t n_keep) {
    if (be == nullptr || n_keep <= 0 || n_appended <= 0) {
        return;
    }
    if (n_keep > n_appended) {
        throw error("dflash2: n_keep exceeds n_appended");
    }
    // Skip positions already retained in context cache (e.g. carried tokens replayed after seq_restore).
    const int64_t end_keep = pos0 + n_keep;
    if (pos0 >= ctx_.first_pos && end_keep <= ctx_.len) {
        return;
    }
    int64_t skip = 0;
    if (pos0 < ctx_.len) {
        if (pos0 >= ctx_.first_pos) {
            skip = ctx_.len - pos0;
        } else {
            throw error("dflash2: cannot append behind evicted sliding-window position");
        }
    } else if (pos0 > ctx_.len) {
        throw error("dflash2: context cache gap before append");
    }

    const dflash2_config & c = mdl_->cfg();
    const int64_t          C = (int64_t) c.target_layer_ids.size();
    const int64_t          H = c.hidden_size;
    if (!be->tap_read(seq, taps_)) {
        throw error("dflash2: backend did not supply tapped layer inputs");
    }
    const size_t want = (size_t) (C * n_appended * H);
    if (taps_.size() != want) {
        throw error("dflash2: unexpected tap_read element count");
    }

    // Reorder [C, n_appended, H] -> [n_use, C * H] for rows [skip .. n_keep - 1].
    const int64_t n_use = n_keep - skip;
    taps_concat_.resize((size_t) (n_use * C * H));
    for (int64_t i = 0; i < n_use; ++i) {
        float * dst = taps_concat_.data() + (size_t) (i * C * H);
        for (int64_t li = 0; li < C; ++li) {
            const float * src = taps_.data() + (size_t) ((li * n_appended + (skip + i)) * H);
            std::memcpy(dst + (size_t) (li * H), src, (size_t) H * sizeof(float));
        }
    }
    mdl_->append_context(ctx_, taps_concat_.data(), (int32_t) n_use, (int32_t) (pos0 + skip));
}

void dflash2_drafter::propose(const draft_query & q, draft_proposal & out) {
    out.clear();
    if (q.be == nullptr || q.hist == nullptr || q.n_hist == 0 || q.n_max <= 0) {
        return;
    }
    const dflash2_config & c        = mdl_->cfg();
    const int32_t          n_slots  = std::min(c.block_size - 1, q.n_max);
    if (n_slots <= 0) {
        return;
    }
    const int32_t anchor = q.hist[q.n_hist - 1];
    // For non-causal (bidirectional) blocks, run the full trained block_size so earlier slots see all mask slots.
    const int32_t blk_n  = c.is_causal ? (n_slots + 1) : c.block_size;
    const int32_t H      = c.hidden_size;

    block_embd_.resize((size_t) blk_n * (size_t) H);
    embd_row_.resize((size_t) H);
    auto fetch_embd = [&](int32_t tok, float * dst) {
        if (mdl_->embed_row(tok, dst)) {
            return;
        }
        if (!q.be->token_embd_row(tok, embd_row_) || (int32_t) embd_row_.size() != H) {
            throw error("dflash2: backend does not provide token_embd_row()");
        }
        std::memcpy(dst, embd_row_.data(), (size_t) H * sizeof(float));
    };

    fetch_embd(anchor, block_embd_.data());
    fetch_embd(c.mask_token_id, embd_row_.data());
    for (int32_t i = 1; i < blk_n; ++i) {
        std::memcpy(block_embd_.data() + (size_t) i * (size_t) H, embd_row_.data(), (size_t) H * sizeof(float));
    }

    mdl_->forward_block(ctx_, block_embd_.data(), blk_n, hidden_);
    auto head_fn = [&](const float * hidden_row, std::vector<float> & logits) {
        return q.be->head_logits(hidden_row, logits);
    };
    mdl_->select_tokens(hidden_.data(), n_slots, anchor, q.n_max, q.n_free, q.p_min, head_fn, out.tokens, out.cum);
}

}  // namespace q4
