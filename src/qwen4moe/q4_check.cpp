// Project Maya - qwen4moe
//
// maya-qwen4moe --check-file (plan step 8.0): a GGUF file set against tools/qwen4/spec_manifest.json. q4_check.h
// says what it prints; this is how it follows llama.cpp c1ba741d (the manifest's layout_rules name every rule with
// its source line, and each finding names the rule's source):
//   - a header is read the way gguf_init_from_file reads it (gguf.*) and the tensor data is never read; the file's
//     size says whether the data is all there (gguf.data_bounds; --headers-only leaves that out for header stubs);
//   - a model's files are put together the way llama_model_loader does (split.*): the main file, the other parts
//     <prefix>-%05d-of-%05d.gguf next to it, an extra table given with --ple (a PLE-only extra replaces the model's
//     table, and the model's own table part may then be absent);
//   - the keys the loader reads (form, type, array length, required) and its checks on their values, the tensors it
//     creates (name, shape, required) with every tensor of the files used, the weight scales, the tensor types
//     c1ba741d's converter and llama-quantize write, the vocabulary; an mmproj the way libmtmd loads it;
//   - a key that no part of c1ba741d knows is unknown; a tensor that nothing creates is unknown (its load fails).

#include "q4_check.h"

#include "q4_gguf.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#if defined(_MSC_VER)
#pragma comment(lib, "shell32.lib")
#endif
#endif

// the manifest and the template, as cmake/qwen4moe.cmake writes them into the build tree
#if defined(__has_include)
#if __has_include("q4_check_data.h")
#include "q4_check_data.h"
#define Q4_CHECK_BUILTIN 1
#endif
#endif

#if defined(__GNUC__)
#define Q4C_PRINTF(a, b) __attribute__((format(printf, a, b)))
#else
#define Q4C_PRINTF(a, b)
#endif

namespace q4 {
namespace check {

namespace {

Q4C_PRINTF(1, 2) std::string strf(const char * f, ...) {
    va_list ap;
    va_start(ap, f);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    std::string s(n > 0 ? (size_t) n : 0, '\0');
    if (n > 0) {
        std::vsnprintf(&s[0], (size_t) n + 1, f, ap2);
    }
    va_end(ap2);
    return s;
}

bool starts_with(const std::string & s, const std::string & p) { return s.compare(0, p.size(), p) == 0; }

bool ends_with(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

std::string upper(std::string s) {
    for (char & c : s) {
        if (c >= 'a' && c <= 'z') {
            c = (char) (c - 'a' + 'A');
        }
    }
    return s;
}

// a string for one report line: no control characters, at most n bytes
std::string clip(const std::string & s, size_t n = 96) {
    std::string o;
    for (unsigned char c : s) {
        if (o.size() >= n) {
            o += "...";
            break;
        }
        if (c == '\n') {
            o += "\\n";
        } else if (c == '\t') {
            o += "\\t";
        } else if (c < 0x20 || c == 0x7f) {
            o += strf("\\x%02x", c);
        } else {
            o += (char) c;
        }
    }
    return o;
}

// "23.01 GiB", "3.77 MiB", "512 bytes"
std::string gib(uint64_t bytes) {
    if (bytes >= (1ull << 30)) {
        return strf("%.2f GiB", (double) bytes / (double) (1ull << 30));
    }
    if (bytes >= (1ull << 20)) {
        return strf("%.2f MiB", (double) bytes / (double) (1ull << 20));
    }
    if (bytes >= (1ull << 10)) {
        return strf("%.2f KiB", (double) bytes / (double) (1ull << 10));
    }
    return strf("%llu bytes", (unsigned long long) bytes);
}

// ---------------------------------------------------------------------------------------------------------------
// files: UTF-8 paths everywhere (wide calls on Windows), 64-bit sizes

#if defined(_WIN32)
std::wstring widen(const std::string & s) {
    if (s.empty()) {
        return std::wstring();
    }
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return std::wstring();
    }
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), &w[0], n);
    return w;
}

std::string narrow(const wchar_t * w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) {
        return std::string();
    }
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    s.resize((size_t) n - 1);
    return s;
}
#endif

FILE * open_read(const std::string & path) {
#if defined(_WIN32)
    const std::wstring w = widen(path);
    if (w.empty()) {
        errno = ENOENT;
        return nullptr;
    }
    return _wfopen(w.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

bool size_of(FILE * f, uint64_t & size) {
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) {
        return false;
    }
    const long long n = _ftelli64(f);
    if (n < 0 || _fseeki64(f, 0, SEEK_SET) != 0) {
        return false;
    }
#else
    if (fseeko(f, 0, SEEK_END) != 0) {
        return false;
    }
    const long long n = (long long) ftello(f);
    if (n < 0 || fseeko(f, 0, SEEK_SET) != 0) {
        return false;
    }
#endif
    size = (uint64_t) n;
    return true;
}

bool file_exists(const std::string & path) {
    FILE * f = open_read(path);
    if (f == nullptr) {
        return false;
    }
    std::fclose(f);
    return true;
}

// one spelling per file, so that a file given twice (or as a part and by name) is read once
std::string canon(const std::string & path) {
#if defined(_WIN32)
    const std::wstring w = widen(path);
    wchar_t            buf[4096];
    if (!w.empty() && _wfullpath(buf, w.c_str(), 4096) != nullptr) {
        std::string s = narrow(buf);
        for (char & c : s) {
            c = c == '\\' ? '/' : (c >= 'A' && c <= 'Z' ? (char) (c - 'A' + 'a') : c);
        }
        return s;
    }
    return path;
#else
    char * r = realpath(path.c_str(), nullptr);
    if (r == nullptr) {
        return path;
    }
    std::string s(r);
    std::free(r);
    return s;
#endif
}

std::string base_name(const std::string & p) {
    const size_t k = p.find_last_of("/\\");
    return k == std::string::npos ? p : p.substr(k + 1);
}

struct file_closer {
    FILE * f;
    ~file_closer() {
        if (f) {
            std::fclose(f);
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------
// GGUF headers

enum gtype : uint32_t {
    G_U8 = 0, G_I8 = 1, G_U16 = 2, G_I16 = 3, G_U32 = 4, G_I32 = 5, G_F32 = 6, G_BOOL = 7, G_STR = 8, G_ARR = 9,
    G_U64 = 10, G_I64 = 11, G_F64 = 12, G_COUNT = 13,
};

const char * gname(uint32_t t) {
    static const char * const names[G_COUNT] = {"u8",  "i8",  "u16", "i16", "u32", "i32", "f32",
                                                "bool", "str", "arr", "u64", "i64", "f64"};
    return t < G_COUNT ? names[t] : "?";
}

size_t gsize(uint32_t t) {
    switch (t) {
        case G_U8: case G_I8: case G_BOOL: return 1;
        case G_U16: case G_I16: return 2;
        case G_U32: case G_I32: case G_F32: return 4;
        case G_U64: case G_I64: case G_F64: return 8;
        default: return 0;
    }
}

constexpr uint64_t k_max_string = 1ull << 30;  // GGUF_MAX_STRING_LENGTH
constexpr size_t   k_max_name   = 64;          // GGML_MAX_NAME: a tensor name is shorter
constexpr size_t   k_keep_strs  = 4096;        // a longer string array keeps its length only (tokens excepted)
// A numeric array keeps its length and its first k_keep_nums values: the rules index per-layer arrays (at most
// LLAMA_MAX_LAYERS = 512 values) and the PLE heads; the header as a whole keeps at most k_keep_total values of
// numeric and short string arrays, so a hostile header cannot make the check use many times the file's size
constexpr size_t   k_keep_nums  = 4096;
constexpr size_t   k_keep_total = (size_t) 1 << 20;

struct kvv {
    std::string              key;
    uint32_t                 type  = 0;
    uint32_t                 atype = 0;  // arrays: the element type
    uint64_t                 n     = 0;  // arrays: the length
    int64_t                  i     = 0;  // integers and bool (u64: its bits)
    double                   f     = 0;  // f32, f64
    std::string              s;
    std::vector<int64_t>     ai;  // integer and bool arrays (u64: the bits)
    std::vector<double>      af;  // f32 and f64 arrays
    std::vector<std::string> as;  // string arrays (kept when short; the tokens: the first k_keep_strs)
    std::vector<uint64_t>    ah;  // tokenizer.ggml.tokens: the FNV-1a hash of every token (8 bytes each)
    bool                     is_arr() const { return type == G_ARR; }
    // how many elements are kept (the first ones): n when the array is kept whole
    uint64_t kept() const {
        return atype == G_STR ? as.size() : (atype == G_F32 || atype == G_F64) ? af.size() : ai.size();
    }
};

struct tinf {
    std::string name;
    uint32_t    n_dims  = 0;
    int64_t     ne[4]   = {1, 1, 1, 1};
    int32_t     type    = -1;
    bool        type_ok = false;  // an existing type and whole blocks: nbytes is known
    uint64_t    offset  = 0;
    uint64_t    nbytes  = 0;

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int     ggml_n_dims() const {
        for (int d = 3; d >= 1; --d) {
            if (ne[d] > 1) {
                return d + 1;
            }
        }
        return 1;
    }
    bool is_scalar() const { return ne[0] == 1 && ne[1] == 1 && ne[2] == 1 && ne[3] == 1; }
    bool is_vector() const { return ne[1] == 1 && ne[2] == 1 && ne[3] == 1; }
};

std::string shape_str(const int64_t * ne, size_t n) {
    std::string s = "[";
    for (size_t d = 0; d < n; ++d) {
        s += strf(d ? ", %lld" : "%lld", (long long) ne[d]);
    }
    return s + "]";
}

std::string shape_of(const tinf & t) { return shape_str(t.ne, t.n_dims ? t.n_dims : 1); }

std::string shape_str(const std::vector<int64_t> & ne) { return shape_str(ne.data(), ne.size()); }

std::string type_upper(int32_t type) {
    const type_info * ti = type >= 0 ? get_type_info((uint32_t) type) : nullptr;
    return ti ? upper(ti->name) : strf("type %d", type);
}

struct problem {
    std::string rule;  // a layout rule id
    std::string kind;  // missing | unknown | mismatched
    std::string subject;
    std::string detail;
};

struct gguf_head {
    std::string path;               // as given
    bool        readable = false;   // a GGUF file whose header could be read (it may still break a rule)
    std::string why;                // when not readable
    bool        complete = false;   // the tensor infos were read to their end
    uint64_t    size     = 0;
    uint32_t    version  = 0;
    uint64_t    alignment    = 32;
    uint64_t    header_bytes = 0;
    uint64_t    data_offset  = 0;
    uint64_t    data_bytes   = 0;

    std::vector<kvv>                        kv;
    std::unordered_map<std::string, size_t> kvi;
    std::vector<tinf>                       t;
    std::unordered_map<std::string, size_t> ti;
    std::vector<problem>                    problems;  // what reading the header found

    const kvv * get(const std::string & k) const {
        const auto it = kvi.find(k);
        return it == kvi.end() ? nullptr : &kv[it->second];
    }
    const tinf * tensor(const std::string & n) const {
        const auto it = ti.find(n);
        return it == ti.end() ? nullptr : &t[it->second];
    }
    bool ple_only() const { return t.size() == 1 && t[0].name == "per_layer_token_embd.weight"; }
    bool get_u16(const std::string & k, int64_t & v) const {
        const kvv * x = get(k);
        if (x == nullptr || x->type != G_U16) {
            return false;
        }
        v = x->i;
        return true;
    }
    std::string str(const std::string & k) const {
        const kvv * x = get(k);
        return x && x->type == G_STR ? x->s : std::string();
    }
    uint64_t total_bytes() const {
        uint64_t s = 0;
        for (const tinf & x : t) {
            s += x.nbytes;
        }
        return s;
    }
};

class byte_reader {
public:
    byte_reader(FILE * f, uint64_t size) : f_(f), size_(size), buf_((size_t) 1 << 20) {}

    uint64_t pos() const { return pos_; }
    uint64_t remain() const { return size_ - pos_; }

    bool read(void * dst, size_t n) {
        uint8_t * d = (uint8_t *) dst;
        while (n > 0) {
            if (bpos_ == blen_) {
                blen_ = std::fread(buf_.data(), 1, buf_.size(), f_);
                bpos_ = 0;
                if (blen_ == 0) {
                    return false;
                }
            }
            const size_t k = std::min(n, blen_ - bpos_);
            std::memcpy(d, buf_.data() + bpos_, k);
            bpos_ += k;
            d += k;
            n -= k;
            pos_ += k;
        }
        return true;
    }

    bool skip(uint64_t n) {
        while (n > 0) {
            if (bpos_ == blen_) {
                blen_ = std::fread(buf_.data(), 1, buf_.size(), f_);
                bpos_ = 0;
                if (blen_ == 0) {
                    return false;
                }
            }
            const size_t k = (size_t) std::min<uint64_t>(n, blen_ - bpos_);
            bpos_ += k;
            n -= k;
            pos_ += k;
        }
        return true;
    }

    template <typename T> bool get(T & v) { return read(&v, sizeof(v)); }

    bool str(std::string & s) {
        uint64_t n = 0;
        if (!get(n) || n > k_max_string || n > remain()) {
            return false;
        }
        s.resize((size_t) n);
        return n == 0 || read(&s[0], (size_t) n);
    }

    bool skip_str() {
        uint64_t n = 0;
        return get(n) && n <= k_max_string && n <= remain() && skip(n);
    }

private:
    FILE *            f_;
    uint64_t          size_;
    uint64_t          pos_ = 0;
    std::vector<char> buf_;
    size_t            bpos_ = 0;
    size_t            blen_ = 0;
};

bool read_scalar(byte_reader & r, uint32_t t, kvv & v) {
    switch (t) {
        case G_U8:   { uint8_t x;  if (!r.get(x)) return false; v.i = x; return true; }
        case G_I8:   { int8_t x;   if (!r.get(x)) return false; v.i = x; return true; }
        case G_U16:  { uint16_t x; if (!r.get(x)) return false; v.i = x; return true; }
        case G_I16:  { int16_t x;  if (!r.get(x)) return false; v.i = x; return true; }
        case G_U32:  { uint32_t x; if (!r.get(x)) return false; v.i = x; return true; }
        case G_I32:  { int32_t x;  if (!r.get(x)) return false; v.i = x; return true; }
        case G_BOOL: { uint8_t x;  if (!r.get(x)) return false; v.i = x != 0; return true; }
        case G_U64:  { uint64_t x; if (!r.get(x)) return false; v.i = (int64_t) x; return true; }
        case G_I64:  { int64_t x;  if (!r.get(x)) return false; v.i = x; return true; }
        case G_F32:  { float x;    if (!r.get(x)) return false; v.f = x; return true; }
        case G_F64:  { double x;   if (!r.get(x)) return false; v.f = x; return true; }
        default: return false;
    }
}

std::unique_ptr<gguf_head> read_head(const std::string & path) {
    auto  h  = std::make_unique<gguf_head>();
    auto & H = *h;
    H.path   = path;
    FILE * f = open_read(path);
    if (f == nullptr) {
        H.why = strf("cannot open it (%s)", std::strerror(errno));
        return h;
    }
    file_closer fc{f};
    if (!size_of(f, H.size)) {
        H.why = "cannot read its size";
        return h;
    }
    byte_reader r(f, H.size);
    auto        truncated = [&](const char * what) {
        H.readable = false;
        H.why      = strf("its header ends early (in %s, at byte %llu of %llu): an incomplete or broken file", what,
                          (unsigned long long) r.pos(), (unsigned long long) H.size);
        return std::move(h);
    };
    auto layout = [&](const char * rule, const std::string & subject, const std::string & detail) {
        H.problems.push_back({rule, "mismatched", subject, detail});
    };

    char magic[4];
    if (!r.read(magic, 4)) {
        H.why = "it is shorter than a GGUF header";
        return h;
    }
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        H.why = "it is not a GGUF file (it does not start with \"GGUF\")";
        return h;
    }
    H.readable = true;
    if (!r.get(H.version)) {
        return truncated("the version");
    }
    if (H.version == 0 || (H.version & 0xFFFFu) == 0 || H.version == 1 || H.version > 3) {
        layout("gguf.version", "file", strf("GGUF version %u; c1ba741d reads versions 2 and 3", H.version));
        return h;
    }
    int64_t n_tensors = 0, n_kv = 0;
    if (!r.get(n_tensors) || !r.get(n_kv)) {
        return truncated("the counts");
    }
    if (n_tensors >= 0 && n_kv >= 0 && ((uint64_t) n_tensors > r.remain() / 24 || (uint64_t) n_kv > r.remain() / 12)) {
        // the rest of the file cannot hold what the counts announce: a cut file (or counts it cannot hold either way)
        const std::string what = strf("the %lld tensor infos and %lld keys the counts announce", (long long) n_tensors,
                                      (long long) n_kv);
        return truncated(what.c_str());
    }
    if (n_tensors < 0 || n_kv < 0) {
        layout("gguf.key", "file", strf("%lld tensors and %lld keys: a count below 0", (long long) n_tensors,
                                        (long long) n_kv));
        return h;
    }

    // keys
    size_t budget = k_keep_total;  // the array values the header may still keep (numeric and short string arrays)
    for (int64_t k = 0; k < n_kv; ++k) {
        kvv v;
        if (!r.str(v.key)) {
            return truncated("a key name");
        }
        if (v.key.empty()) {
            layout("gguf.key", strf("key #%lld", (long long) k), "the key's name is empty");
        } else if (v.key.find('\0') != std::string::npos) {
            layout("gguf.key", "key " + clip(v.key), "the key's name holds a NUL byte");
        }
        if (!r.get(v.type)) {
            return truncated("a key type");
        }
        if (v.type == G_ARR) {
            if (!r.get(v.atype) || !r.get(v.n)) {
                return truncated("an array header");
            }
            if (v.atype >= G_COUNT || v.atype == G_ARR) {
                layout("gguf.key", "key " + clip(v.key), strf("an array of the GGUF type %u (unknown, or nested)", v.atype));
                return h;
            }
            if (v.atype == G_STR) {
                // the tokens: the first k_keep_strs strings and a hash of every one (the uniqueness rule);
                // another string array: whole when short, else its length only
                const bool tokens = v.key == "tokenizer.ggml.tokens";
                const bool keep   = tokens || (v.n <= k_keep_strs && v.n <= budget);
                if (tokens) {
                    if (v.n > r.remain() / 8) {
                        return truncated("a string array");
                    }
                    v.ah.reserve((size_t) v.n);
                }
                if (keep) {
                    v.as.reserve((size_t) std::min<uint64_t>(v.n, k_keep_strs));
                }
                std::string s;
                for (uint64_t j = 0; j < v.n; ++j) {
                    if (keep) {
                        if (!r.str(s)) {
                            return truncated("a string array");
                        }
                        if (tokens) {
                            v.ah.push_back(fnv1a64(s));
                        }
                        if (j < k_keep_strs) {
                            v.as.push_back(s);
                        }
                    } else if (!r.skip_str()) {
                        return truncated("a string array");
                    }
                }
                if (!tokens) {
                    budget -= (size_t) v.as.size();
                }
            } else {
                const size_t es = gsize(v.atype);
                if (v.n > r.remain() / es) {
                    return truncated("an array");
                }
                const bool   flt  = v.atype == G_F32 || v.atype == G_F64;
                const size_t keep = (size_t) std::min<uint64_t>(v.n, std::min(k_keep_nums, budget));
                budget -= keep;
                (flt ? (void) v.af.reserve(keep) : (void) v.ai.reserve(keep));
                kvv x;
                for (uint64_t j = 0; j < v.n; ++j) {
                    if (j >= keep) {
                        if (!r.skip((v.n - j) * es)) {
                            return truncated("an array");
                        }
                        break;
                    }
                    if (!read_scalar(r, v.atype, x)) {
                        return truncated("an array");
                    }
                    if (flt) {
                        v.af.push_back(x.f);
                    } else {
                        v.ai.push_back(x.i);
                    }
                }
            }
        } else if (v.type == G_STR) {
            if (!r.str(v.s)) {
                return truncated("a string value");
            }
        } else if (v.type < G_COUNT) {
            if (!read_scalar(r, v.type, v)) {
                return truncated("a value");
            }
        } else {
            layout("gguf.key", "key " + clip(v.key), strf("the unknown GGUF type %u", v.type));
            return h;
        }
        if (H.kvi.count(v.key)) {
            layout("gguf.key", "key " + clip(v.key), "the key is in the file twice");
            continue;
        }
        H.kvi[v.key] = H.kv.size();
        H.kv.push_back(std::move(v));
    }

    if (const kvv * a = H.get("general.alignment")) {
        if (a->type != G_U32) {
            layout("gguf.alignment", "key general.alignment", strf("a %s; it is a u32", gname(a->type)));
            return h;
        }
        if (a->i == 0 || (a->i & (a->i - 1)) != 0) {
            layout("gguf.alignment", "key general.alignment", strf("%lld is not a power of 2", (long long) a->i));
            return h;
        }
        H.alignment = (uint64_t) a->i;
    }

    // tensor infos
    H.t.reserve((size_t) n_tensors);
    for (int64_t k = 0; k < n_tensors; ++k) {
        tinf t;
        if (!r.str(t.name)) {
            return truncated("a tensor name");
        }
        const std::string subj = "tensor " + clip(t.name);
        if (t.name.size() >= k_max_name) {
            layout("gguf.tensor_name", subj, strf("the name is %zu bytes long; at most %zu", t.name.size(), k_max_name - 1));
        }
        if (t.name.find('\0') != std::string::npos) {
            layout("gguf.tensor_name", subj, "the name holds a NUL byte");
        }
        if (!r.get(t.n_dims)) {
            return truncated("a tensor's dimensions");
        }
        if (t.n_dims > 4) {
            layout("gguf.tensor_dims", subj, strf("%u dimensions; at most 4", t.n_dims));
            return h;
        }
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            if (!r.get(t.ne[d])) {
                return truncated("a tensor's dimensions");
            }
            if (t.ne[d] < 0) {
                layout("gguf.tensor_dims", subj, strf("dimension %u is %lld", d, (long long) t.ne[d]));
                return h;
            }
        }
        int64_t nel = t.ne[0];
        for (int d = 1; d < 4; ++d) {
            if (t.ne[d] > 1 && nel > INT64_MAX / t.ne[d]) {
                layout("gguf.tensor_dims", subj, "the element count overflows");
                return h;
            }
            nel *= t.ne[d];
        }
        if (!r.get(t.type)) {
            return truncated("a tensor type");
        }
        const type_info * ti = t.type >= 0 && (uint32_t) t.type < T_COUNT ? get_type_info((uint32_t) t.type) : nullptr;
        if (ti == nullptr) {
            layout("gguf.tensor_type", subj, strf("the ggml type %d does not exist", (int) t.type));
        } else if (t.ne[0] % ti->block != 0) {
            layout("gguf.tensor_block", subj, strf("rows of %lld values are not whole %s blocks of %lld",
                                                   (long long) t.ne[0], upper(ti->name).c_str(), (long long) ti->block));
        } else {
            const uint64_t blocks = (uint64_t) nel / (uint64_t) ti->block;
            if (ti->bytes != 0 && blocks > UINT64_MAX / (uint64_t) ti->bytes) {
                layout("gguf.tensor_dims", subj, "the size in bytes overflows");
            } else {
                t.type_ok = true;
                t.nbytes  = blocks * (uint64_t) ti->bytes;
            }
        }
        if (!r.get(t.offset)) {
            return truncated("a tensor offset");
        }
        if (H.ti.count(t.name)) {
            layout("gguf.tensor_name", subj, "two tensors have this name");
        } else {
            H.ti[t.name] = H.t.size();
        }
        H.t.push_back(std::move(t));
    }
    H.header_bytes = r.pos();
    H.data_offset  = n_tensors > 0 ? (H.header_bytes + H.alignment - 1) / H.alignment * H.alignment : H.header_bytes;

    // the data: tensor after tensor, each padded to the alignment
    uint64_t at = 0, n_bad = 0;
    std::string first_bad;
    for (const tinf & t : H.t) {
        if (!t.type_ok) {
            break;
        }
        if (t.offset != at) {
            if (n_bad++ == 0) {
                first_bad = strf("at offset %llu; the data of the tensors before it ends at %llu", (unsigned long long) t.offset,
                                 (unsigned long long) at);
                first_bad = t.name + "\x1f" + first_bad;
            }
        }
        at += (t.nbytes + H.alignment - 1) / H.alignment * H.alignment;
    }
    if (n_bad) {
        const size_t k = first_bad.find('\x1f');
        layout("gguf.tensor_offset", "tensor " + clip(first_bad.substr(0, k)),
               first_bad.substr(k + 1) + (n_bad > 1 ? strf(" (and %llu more tensors)", (unsigned long long) n_bad - 1) : ""));
    }
    H.data_bytes = at;
    H.complete   = true;
    return h;
}

// the tensor data must all be in the file (the header stubs of the tests hold none: --headers-only)
void data_bounds(const gguf_head & h, std::vector<problem> & out) {
    uint64_t n_bad = 0;
    std::string first;
    for (const tinf & t : h.t) {
        if (!t.type_ok) {
            continue;
        }
        const uint64_t end = h.data_offset + t.offset + t.nbytes;
        if (end < h.data_offset || end > h.size) {
            if (n_bad++ == 0) {
                first = t.name + "\x1f" + strf("its data ends at byte %llu, the file has %llu: an incomplete download?",
                                               (unsigned long long) end, (unsigned long long) h.size);
            }
        }
    }
    if (n_bad) {
        const size_t k = first.find('\x1f');
        out.push_back({"gguf.data_bounds", "mismatched", "tensor " + first.substr(0, k),
                       first.substr(k + 1) + (n_bad > 1 ? strf(" (and %llu more tensors)", (unsigned long long) n_bad - 1) : "")});
    }
}

std::string types_signature(const gguf_head & h) {
    std::vector<std::pair<std::string, int32_t>> v;
    v.reserve(h.t.size());
    for (const tinf & t : h.t) {
        v.emplace_back(t.name, t.type);
    }
    std::sort(v.begin(), v.end());
    std::string s;
    for (const auto & x : v) {
        s += x.first + "=" + std::to_string(x.second) + "\n";
    }
    return strf("%016llx", (unsigned long long) fnv1a64(s));
}

// ---------------------------------------------------------------------------------------------------------------
// the manifest's expressions

struct node {
    enum kind_t { k_num, k_str, k_var, k_call, k_unary, k_binary, k_cond };
    kind_t                     kind = k_num;
    int64_t                    num  = 0;
    std::string                text;  // the string, the variable or function name, the operator
    std::vector<const node *>  kid;
};

struct func_info {
    const char * name;
    int          arity;
    int          n_str;  // the first n_str arguments are string literals (key or tensor names)
};

const func_info k_funcs[] = {
    {"has", 1, 1},          {"key", 1, 1},           {"key_or", 2, 1},       {"arr_len", 1, 1},
    {"arr_len_or", 2, 1},   {"arr_at", 3, 1},        {"arr_has", 2, 1},      {"arr_max", 3, 1},
    {"arr_max_sum", 3, 2},  {"arr_nz_common", 2, 1}, {"arr_ranges_ok", 3, 2}, {"is_arr", 1, 1},
    {"has_tensor", 2, 1},   {"tensor_ne", 3, 1},     {"tensor_type", 1, 1},  {"count_layers", 2, 1},
    {"max", 2, 0},          {"min", 2, 0},           {"is_recr", 1, 0},      {"is_ple", 1, 0},
};

const func_info * find_func(const std::string & n) {
    for (const func_info & f : k_funcs) {
        if (n == f.name) {
            return &f;
        }
    }
    return nullptr;
}

class expr_parser {
public:
    expr_parser(const std::string & src, std::deque<node> & pool) : s_(src), pool_(pool) {}

    const node * parse() {
        const node * n = cond();
        ws();
        if (p_ != s_.size()) {
            fail("unexpected text");
        }
        return n;
    }

private:
    const std::string & s_;
    std::deque<node> &  pool_;
    size_t              p_ = 0;

    [[noreturn]] void fail(const char * what) {
        throw std::runtime_error(strf("expression \"%s\": %s at %zu", s_.c_str(), what, p_));
    }
    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n')) {
            ++p_;
        }
    }
    bool eat(const char * op) {
        ws();
        const size_t n = std::strlen(op);
        if (s_.compare(p_, n, op) != 0) {
            return false;
        }
        // "<" must not take the start of "<=", "!" not the start of "!=", "=" is never alone
        if (n == 1 && p_ + 1 < s_.size() && s_[p_ + 1] == '=' && (op[0] == '<' || op[0] == '>' || op[0] == '!')) {
            return false;
        }
        if (n == 1 && p_ + 1 < s_.size() && ((op[0] == '|' && s_[p_ + 1] == '|') || (op[0] == '&' && s_[p_ + 1] == '&'))) {
            return false;
        }
        p_ += n;
        return true;
    }
    const node * make(node::kind_t k, std::string text, std::vector<const node *> kid, int64_t num = 0) {
        pool_.emplace_back();
        node & n = pool_.back();
        n.kind   = k;
        n.text   = std::move(text);
        n.kid    = std::move(kid);
        n.num    = num;
        return &n;
    }
    const node * cond() {
        const node * c = lor();
        if (eat("?")) {
            const node * a = cond();
            if (!eat(":")) {
                fail("':' expected");
            }
            const node * b = cond();
            return make(node::k_cond, "?:", {c, a, b});
        }
        return c;
    }
    const node * lor() {
        const node * a = land();
        while (eat("||")) {
            a = make(node::k_binary, "||", {a, land()});
        }
        return a;
    }
    const node * land() {
        const node * a = equality();
        while (eat("&&")) {
            a = make(node::k_binary, "&&", {a, equality()});
        }
        return a;
    }
    const node * equality() {
        const node * a = relation();
        for (;;) {
            if (eat("==")) {
                a = make(node::k_binary, "==", {a, relation()});
            } else if (eat("!=")) {
                a = make(node::k_binary, "!=", {a, relation()});
            } else {
                return a;
            }
        }
    }
    const node * relation() {
        const node * a = additive();
        for (;;) {
            if (eat("<=")) {
                a = make(node::k_binary, "<=", {a, additive()});
            } else if (eat(">=")) {
                a = make(node::k_binary, ">=", {a, additive()});
            } else if (eat("<")) {
                a = make(node::k_binary, "<", {a, additive()});
            } else if (eat(">")) {
                a = make(node::k_binary, ">", {a, additive()});
            } else {
                return a;
            }
        }
    }
    const node * additive() {
        const node * a = multiplicative();
        for (;;) {
            if (eat("+")) {
                a = make(node::k_binary, "+", {a, multiplicative()});
            } else if (eat("-")) {
                a = make(node::k_binary, "-", {a, multiplicative()});
            } else {
                return a;
            }
        }
    }
    const node * multiplicative() {
        const node * a = unary();
        for (;;) {
            if (eat("*")) {
                a = make(node::k_binary, "*", {a, unary()});
            } else if (eat("/")) {
                a = make(node::k_binary, "/", {a, unary()});
            } else if (eat("%")) {
                a = make(node::k_binary, "%", {a, unary()});
            } else {
                return a;
            }
        }
    }
    const node * unary() {
        if (eat("!")) {
            return make(node::k_unary, "!", {unary()});
        }
        if (eat("-")) {
            return make(node::k_unary, "-", {unary()});
        }
        if (eat("+")) {
            return unary();
        }
        return primary();
    }
    const node * primary() {
        ws();
        if (p_ >= s_.size()) {
            fail("the expression ends early");
        }
        const char c = s_[p_];
        if (c == '(') {
            ++p_;
            const node * n = cond();
            if (!eat(")")) {
                fail("')' expected");
            }
            return n;
        }
        if (c >= '0' && c <= '9') {
            uint64_t v = 0;
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
                const uint64_t d = (uint64_t) (s_[p_] - '0');
                if (v > (UINT64_MAX - d) / 10) {
                    fail("the number is too large");
                }
                v = v * 10 + d;
                ++p_;
            }
            if (v > (uint64_t) INT64_MAX) {
                fail("the number is too large");
            }
            return make(node::k_num, "", {}, (int64_t) v);
        }
        if (c == '\'') {
            ++p_;
            std::string v;
            while (p_ < s_.size() && s_[p_] != '\'') {
                if (s_[p_] == '\\' && p_ + 1 < s_.size()) {
                    ++p_;
                }
                v += s_[p_++];
            }
            if (p_ >= s_.size()) {
                fail("the string does not end");
            }
            ++p_;
            return make(node::k_str, v, {});
        }
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
            const size_t b = p_;
            while (p_ < s_.size() && (std::isalnum((unsigned char) s_[p_]) || s_[p_] == '_')) {
                ++p_;
            }
            std::string name = s_.substr(b, p_ - b);
            if (eat("(")) {
                std::vector<const node *> args;
                if (!eat(")")) {
                    for (;;) {
                        args.push_back(cond());
                        if (eat(")")) {
                            break;
                        }
                        if (!eat(",")) {
                            fail("',' or ')' expected");
                        }
                    }
                }
                return make(node::k_call, name, std::move(args));
            }
            return make(node::k_var, name, {});
        }
        fail("a value expected");
    }
};

// ---------------------------------------------------------------------------------------------------------------
// the manifest

struct form_t {
    bool                     arr = false;
    std::string              type;  // the scalar type, or the array
    std::vector<std::string> elem;  // arrays: the element types ("*": any)
    std::string              len_op;
    const node *             len = nullptr;
};

struct key_read {
    std::string         key;
    std::string         via;
    std::vector<form_t> forms;
    const node *        required = nullptr;
    const node *        when     = nullptr;
    std::string         src;
    bool                scalar_absent = false;
    bool                array_absent  = false;
};

struct rule_t {
    std::string  id;
    std::string  text;
    const node * expr = nullptr;
    const node * when = nullptr;
    std::string  src;
};

struct tensor_t {
    std::string               name;
    std::vector<const node *> ne;
    bool                      reshape  = false;
    const node *              required = nullptr;
    const node *              when     = nullptr;
    const node *              lo       = nullptr;  // layers [lo, hi) (null: not a layer tensor)
    const node *              hi       = nullptr;
    std::string               op;
    bool                      mm   = false;
    bool                      lazy = false;
    std::string               src;
};

struct type_rule_t {
    std::string              cls;
    std::vector<std::string> names, contains;
    std::string              suffix;
    int                      max_ndims = -1;
    bool                     any       = false;
    std::string              src;
};

struct known_file_t {
    std::string path, sha256, sig;
    uint64_t    size    = 0;
    int64_t     tensors = 0;
};

struct manifest {
    std::string spec_ref, spec_commit, arch, projector, repo, revision;

    std::deque<node>                     pool;
    std::map<std::string, const node *>  vars, mm_vars, layer_funcs;
    std::vector<key_read>                keys, mm_keys;
    std::vector<rule_t>                  rules, mm_rules;
    std::vector<tensor_t>                tensors, mm_tensors;
    std::vector<std::string>             layout_ids;
    std::map<std::string, std::string>   layout_src;
    std::vector<type_rule_t>             type_rules;
    std::map<std::string, std::vector<std::string>> type_classes;
    std::string                          type_classes_src;
    std::unordered_set<std::string>      known_exact;
    std::vector<std::string>             known_patterns;
    std::string                          template_path, template_sha256;
    int64_t                              template_bytes = 0;
    std::vector<known_file_t>            known_files;
    std::set<std::string>                lazy_names;
    std::vector<std::string>             special_id_keys;
};

std::string join_src(const json & j) {
    std::string s;
    if (j.kind == json::arr_v) {
        for (const json & x : j.a) {
            s += (s.empty() ? "" : " ") + x.s;
        }
    } else if (j.kind == json::str_v) {
        s = j.s;
    }
    return s;
}

const std::string & jstr(const json & j, const char * k) {
    const json & v = j.at(k);
    if (v.kind != json::str_v) {
        throw std::runtime_error(std::string("manifest: \"") + k + "\" is not a string");
    }
    return v.s;
}

bool jbool(const json & j, const char * k) {
    const json * v = j.find(k);
    return v && v->kind == json::bool_v && v->b;
}

std::unique_ptr<manifest> load_manifest(const std::string & text) {
    const json j = parse_json(text);
    auto       m = std::make_unique<manifest>();
    if (jstr(j, "format") != "maya-qwen4moe spec manifest" || !j.at("version").is_int() || j.at("version").i != 1) {
        throw std::runtime_error("not a maya-qwen4moe spec manifest of version 1");
    }
    m->spec_ref    = jstr(j, "spec_ref");
    m->spec_commit = jstr(j, "spec_commit");
    m->arch        = jstr(j, "arch");
    m->projector   = jstr(j, "projector");

    auto ex = [&](const json & v) -> const node * {
        std::string s;
        if (v.kind == json::str_v) {
            s = v.s;
        } else if (v.kind == json::int_v) {
            s = std::to_string(v.i);
        } else if (v.kind == json::bool_v) {
            s = v.b ? "1" : "0";
        } else {
            throw std::runtime_error("manifest: an expression is not a string");
        }
        return expr_parser(s, m->pool).parse();
    };
    auto vars = [&](const json & o, std::map<std::string, const node *> & out) {
        for (const auto & kv : o.o) {
            out[kv.first] = ex(kv.second.at("expr"));
        }
    };
    auto reads = [&](const json & a, std::vector<key_read> & out) {
        for (const json & r : a.a) {
            key_read k;
            k.key           = jstr(r, "key");
            k.via           = jstr(r, "via");
            k.required      = ex(r.at("required"));
            k.when          = ex(r.at("when"));
            k.src           = join_src(r.at("src"));
            k.scalar_absent = jbool(r, "scalar_absent");
            k.array_absent  = jbool(r, "array_absent");
            for (const json & f : r.at("forms").a) {
                form_t fm;
                fm.type = jstr(f, "type");
                fm.arr  = fm.type == "arr";
                if (fm.arr) {
                    for (const json & e : f.at("elem").a) {
                        fm.elem.push_back(e.s);
                    }
                    if (const json * op = f.find("len_op")) {
                        fm.len_op = op->s;
                        fm.len    = ex(f.at("len"));
                    }
                }
                k.forms.push_back(std::move(fm));
            }
            out.push_back(std::move(k));
        }
    };
    auto rules = [&](const json & a, std::vector<rule_t> & out) {
        for (const json & r : a.a) {
            rule_t x;
            x.id   = jstr(r, "id");
            x.text = jstr(r, "expr");
            x.expr = ex(r.at("expr"));
            x.when = ex(r.at("when"));
            x.src  = join_src(r.at("src"));
            out.push_back(std::move(x));
        }
    };
    auto tensors = [&](const json & a, std::vector<tensor_t> & out) {
        for (const json & r : a.a) {
            tensor_t t;
            t.name     = jstr(r, "name");
            t.required = ex(r.at("required"));
            t.when     = ex(r.at("when"));
            t.src      = join_src(r.at("src"));
            if (const json * ne = r.find("ne")) {
                for (const json & e : ne->a) {
                    t.ne.push_back(ex(e));
                }
            }
            const json & lay = r.at("layers");
            if (lay.kind == json::arr_v) {
                if (lay.a.size() != 2) {
                    throw std::runtime_error("manifest: tensor " + t.name + ": layers is not [lo, hi]");
                }
                t.lo = ex(lay.a[0]);
                t.hi = ex(lay.a[1]);
            }
            t.reshape = jbool(r, "reshape");
            t.mm      = jbool(r, "mm");
            t.lazy    = jbool(r, "lazy");
            if (const json * op = r.find("op")) {
                t.op = op->s;
            }
            out.push_back(std::move(t));
        }
    };

    const json & model = j.at("model");
    vars(model.at("vars"), m->vars);
    for (const auto & kv : model.at("layer_funcs").o) {
        m->layer_funcs[kv.first] = ex(kv.second.at("expr"));
    }
    reads(model.at("keys"), m->keys);
    rules(model.at("rules"), m->rules);
    tensors(model.at("tensors"), m->tensors);
    const json & mm = j.at("mmproj");
    vars(mm.at("vars"), m->mm_vars);
    reads(mm.at("keys"), m->mm_keys);
    rules(mm.at("rules"), m->mm_rules);
    tensors(mm.at("tensors"), m->mm_tensors);

    for (const json & r : j.at("layout_rules").a) {
        m->layout_ids.push_back(jstr(r, "id"));
        m->layout_src[jstr(r, "id")] = join_src(r.at("src"));
    }
    for (const json & r : j.at("type_rules").a) {
        type_rule_t t;
        t.cls = jstr(r, "class");
        t.src = join_src(r.at("src"));
        if (const json * v = r.find("names")) {
            for (const json & x : v->a) {
                t.names.push_back(x.s);
            }
        }
        if (const json * v = r.find("contains")) {
            for (const json & x : v->a) {
                t.contains.push_back(x.s);
            }
        }
        if (const json * v = r.find("suffix")) {
            t.suffix = v->s;
        }
        if (const json * v = r.find("max_ndims")) {
            t.max_ndims = (int) v->i;
        }
        t.any = jbool(r, "any");
        m->type_rules.push_back(std::move(t));
    }
    for (const auto & kv : j.at("type_classes").o) {
        for (const json & x : kv.second.at("types").a) {
            m->type_classes[kv.first].push_back(x.s);
        }
    }
    for (const auto & kv : j.at("known_keys").at("exact").o) {
        m->known_exact.insert(kv.first);
    }
    for (const auto & kv : j.at("known_keys").at("patterns").o) {
        m->known_patterns.push_back(kv.first);
    }
    const json & tm      = j.at("template");
    m->template_path     = jstr(tm, "path");
    m->template_sha256   = jstr(tm, "sha256");
    m->template_bytes    = tm.at("bytes").i;
    const json & kf      = j.at("known_files");
    m->repo              = jstr(kf, "repo");
    m->revision          = jstr(kf, "revision");
    for (const json & f : kf.at("files").a) {
        known_file_t k;
        k.path    = jstr(f, "path");
        k.sha256  = f.at("sha256").kind == json::str_v ? f.at("sha256").s : std::string();
        k.sig     = jstr(f, "types_fnv1a64");
        k.size    = f.at("size").u64();
        k.tensors = f.at("tensors").i;
        m->known_files.push_back(std::move(k));
    }
    for (const tensor_t & t : m->tensors) {
        if (t.lazy) {
            m->lazy_names.insert(t.name);
        }
    }
    for (const key_read & k : m->keys) {
        if (starts_with(k.key, "tokenizer.ggml.") && ends_with(k.key, "_token_id") &&
            std::find(m->special_id_keys.begin(), m->special_id_keys.end(), k.key) == m->special_id_keys.end()) {
            m->special_id_keys.push_back(k.key);
        }
    }
    return m;
}

// '*' matches any run of characters (gguf-py's {id} and llama-arch's %s / %d placeholders)
bool glob_match(const char * p, const char * s) {
    for (; *p; ++p, ++s) {
        if (*p == '*') {
            for (const char * t = s;; ++t) {
                if (glob_match(p + 1, t)) {
                    return true;
                }
                if (*t == 0) {
                    return false;
                }
            }
        }
        if (*s != *p) {
            return false;
        }
    }
    return *s == 0;
}

bool known_key(const manifest & m, const std::string & k) {
    if (m.known_exact.count(k)) {
        return true;
    }
    for (const std::string & p : m.known_patterns) {
        if (glob_match(p.c_str(), k.c_str())) {
            return true;
        }
    }
    return false;
}

// a manifest tensor name with %d against a file's name: the layer is digits
bool name_match(const std::string & pat, const std::string & name) {
    const size_t k = pat.find("%d");
    if (k == std::string::npos) {
        return pat == name;
    }
    if (name.size() <= pat.size() - 2 || name.compare(0, k, pat, 0, k) != 0) {
        return false;
    }
    const std::string tail = pat.substr(k + 2);
    if (!ends_with(name, tail)) {
        return false;
    }
    const size_t n = name.size() - k - tail.size();
    if (n == 0) {
        return false;
    }
    for (size_t i = k; i < k + n; ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return false;
        }
    }
    return true;
}

std::string layer_name(const std::string & fmt, int64_t il) {
    const size_t k = fmt.find("%d");
    return k == std::string::npos ? fmt : fmt.substr(0, k) + std::to_string(il) + fmt.substr(k + 2);
}

// ---------------------------------------------------------------------------------------------------------------
// evaluating

struct eval_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct value {
    enum kind_t { i_v, f_v, s_v };
    kind_t      k = i_v;
    int64_t     i = 0;
    double      f = 0;
    std::string s;

    static value I(int64_t x) { value v; v.i = x; return v; }
    static value F(double x) { value v; v.k = f_v; v.f = x; return v; }
    static value S(std::string x) { value v; v.k = s_v; v.s = std::move(x); return v; }

    double num() const { return k == f_v ? f : (double) i; }
    bool   truth() const { return k == s_v ? !s.empty() : (k == f_v ? f != 0 : i != 0); }
    std::string show() const {
        if (k == s_v) {
            return "'" + clip(s, 40) + "'";
        }
        if (k == f_v) {
            return strf("%g", f);
        }
        return std::to_string(i);
    }
};

value scalar_value(const kvv & v) {
    switch (v.type) {
        case G_F32: case G_F64: return value::F(v.f);
        case G_STR: return value::S(v.s);
        default: return value::I(v.i);
    }
}

value elem_value(const kvv & v, uint64_t i) {
    if (v.atype == G_STR) {
        return i < v.as.size() ? value::S(v.as[(size_t) i]) : value::S("");
    }
    if (v.atype == G_F32 || v.atype == G_F64) {
        return i < v.af.size() ? value::F(v.af[(size_t) i]) : value::F(0);
    }
    return i < v.ai.size() ? value::I(v.ai[(size_t) i]) : value::I(0);
}

uint64_t elem_u64(const kvv * v, uint64_t i) {
    if (v == nullptr) {
        return 0;
    }
    if (!v->is_arr()) {
        return (uint64_t) v->i;
    }
    if (i >= v->kept() || v->atype == G_STR) {
        return 0;
    }
    if (v->atype == G_F32 || v->atype == G_F64) {
        return (uint64_t) v->af[(size_t) i];
    }
    return (uint64_t) v->ai[(size_t) i];
}

using tensor_lookup = std::function<const tinf *(const std::string &)>;

class evaluator {
public:
    evaluator(const manifest & m, const std::map<std::string, const node *> & vars, const gguf_head * meta,
              tensor_lookup tensor)
        : m_(m), vars_(vars), meta_(meta), tensor_(std::move(tensor)) {}

    int64_t has_extras    = 0;
    int64_t split_skipped = 0;

    value eval(const node * n) {
        switch (n->kind) {
            case node::k_num: return value::I(n->num);
            case node::k_str: return value::S(n->text);
            case node::k_var: return var(n->text);
            case node::k_cond: return eval(n->kid[0]).truth() ? eval(n->kid[1]) : eval(n->kid[2]);
            case node::k_unary: {
                const value a = eval(n->kid[0]);
                if (n->text == "!") {
                    return value::I(!a.truth());
                }
                if (a.k == value::s_v) {
                    throw eval_error("a string is negated");
                }
                return a.k == value::f_v ? value::F(-a.f) : value::I((int64_t) (0 - (uint64_t) a.i));
            }
            case node::k_binary: return binary(n);
            case node::k_call: return call(n);
        }
        throw eval_error("a broken expression");
    }
    bool    truth(const node * n) { return eval(n).truth(); }
    int64_t integer(const node * n) {
        const value v = eval(n);
        if (v.k == value::s_v) {
            throw eval_error("a string where a number belongs");
        }
        return v.k == value::f_v ? (int64_t) v.f : v.i;
    }
    void set_layer(bool on, int64_t il) {
        il_set_ = on;
        il_     = il;
    }
    const gguf_head * meta() const { return meta_; }
    const tinf * tensor(const std::string & n) const { return tensor_(n); }

    // the variables and calls an expression reads, with their values, for a report line
    std::string explain(const node * n) {
        std::vector<const node *> parts;
        std::function<void(const node *)> walk = [&](const node * x) {
            if (x->kind == node::k_var || (x->kind == node::k_call && x->text != "max" && x->text != "min")) {
                parts.push_back(x);
                return;
            }
            for (const node * k : x->kid) {
                walk(k);
            }
        };
        walk(n);
        std::string s;
        std::set<std::string> seen;
        for (const node * x : parts) {
            const std::string name = show(x);
            if (!seen.insert(name).second || seen.size() > 6) {
                continue;
            }
            std::string v;
            try {
                v = eval(x).show();
            } catch (const eval_error & e) {
                v = std::string("(") + e.what() + ")";
            }
            s += (s.empty() ? "" : ", ") + name + " = " + v;
        }
        return s;
    }

    static std::string show(const node * n) {
        switch (n->kind) {
            case node::k_num: return std::to_string(n->num);
            case node::k_str: return "'" + n->text + "'";
            case node::k_var: return n->text;
            case node::k_call: {
                std::string s = n->text + "(";
                for (size_t i = 0; i < n->kid.size(); ++i) {
                    s += (i ? ", " : "") + show(n->kid[i]);
                }
                return s + ")";
            }
            case node::k_unary: return n->text + show(n->kid[0]);
            case node::k_binary: return "(" + show(n->kid[0]) + " " + n->text + " " + show(n->kid[1]) + ")";
            case node::k_cond: return "(" + show(n->kid[0]) + " ? " + show(n->kid[1]) + " : " + show(n->kid[2]) + ")";
        }
        return "?";
    }

private:
    const manifest &                            m_;
    const std::map<std::string, const node *> & vars_;
    const gguf_head *                           meta_;
    tensor_lookup                               tensor_;
    bool                                        il_set_ = false;
    int64_t                                     il_     = 0;
    std::map<std::pair<std::string, int64_t>, value> memo_;
    std::set<std::string>                       active_;

    const kvv * kv(const std::string & k) const { return meta_ ? meta_->get(k) : nullptr; }

    value var(const std::string & name) {
        if (name == "il") {
            if (!il_set_) {
                throw eval_error("il outside a layer");
            }
            return value::I(il_);
        }
        if (name == "has_extras") {
            return value::I(has_extras);
        }
        if (name == "split_skipped") {
            return value::I(split_skipped);
        }
        const auto it = vars_.find(name);
        if (it == vars_.end()) {
            throw eval_error("unknown variable " + name);
        }
        const std::pair<std::string, int64_t> key(name, il_set_ ? il_ : INT64_MIN);
        const auto                            mt = memo_.find(key);
        if (mt != memo_.end()) {
            return mt->second;
        }
        if (!active_.insert(name).second) {
            throw eval_error("the variable " + name + " depends on itself");
        }
        value v;
        try {
            v = eval(it->second);
        } catch (...) {
            active_.erase(name);
            throw;
        }
        active_.erase(name);
        memo_[key] = v;
        return v;
    }

    value binary(const node * n) {
        const std::string & op = n->text;
        if (op == "&&") {
            return value::I(truth(n->kid[0]) && truth(n->kid[1]));
        }
        if (op == "||") {
            return value::I(truth(n->kid[0]) || truth(n->kid[1]));
        }
        const value a = eval(n->kid[0]);
        const value b = eval(n->kid[1]);
        if (op == "==" || op == "!=") {
            bool eq = false;
            if (a.k == value::s_v || b.k == value::s_v) {
                if (a.k != b.k) {
                    throw eval_error("a string is compared with a number");
                }
                eq = a.s == b.s;
            } else if (a.k == value::f_v || b.k == value::f_v) {
                eq = a.num() == b.num();
            } else {
                eq = a.i == b.i;
            }
            return value::I(op == "==" ? eq : !eq);
        }
        if (a.k == value::s_v || b.k == value::s_v) {
            throw eval_error("a string in arithmetic");
        }
        if (a.k == value::f_v || b.k == value::f_v) {
            const double x = a.num(), y = b.num();
            if (op == "<") return value::I(x < y);
            if (op == "<=") return value::I(x <= y);
            if (op == ">") return value::I(x > y);
            if (op == ">=") return value::I(x >= y);
            if (op == "+") return value::F(x + y);
            if (op == "-") return value::F(x - y);
            if (op == "*") return value::F(x * y);
            if (op == "/") {
                if (y == 0) {
                    throw eval_error("a division by zero");
                }
                return value::F(x / y);
            }
            throw eval_error("'" + op + "' on a floating-point value");
        }
        const int64_t x = a.i, y = b.i;
        if (op == "<") return value::I(x < y);
        if (op == "<=") return value::I(x <= y);
        if (op == ">") return value::I(x > y);
        if (op == ">=") return value::I(x >= y);
        if (op == "+") return value::I((int64_t) ((uint64_t) x + (uint64_t) y));
        if (op == "-") return value::I((int64_t) ((uint64_t) x - (uint64_t) y));
        if (op == "*") return value::I((int64_t) ((uint64_t) x * (uint64_t) y));
        if (op == "/" || op == "%") {
            if (y == 0) {
                throw eval_error("a division by zero");
            }
            if (x == INT64_MIN && y == -1) {
                throw eval_error("an overflowing division");
            }
            return value::I(op == "/" ? x / y : x % y);
        }
        throw eval_error("the operator " + op);
    }

    std::string name_arg(const node * n, size_t k) {
        const value v = eval(n->kid[k]);
        if (v.k != value::s_v) {
            throw eval_error(n->text + ": a name is a string");
        }
        return v.s;
    }

    value call(const node * n) {
        const std::string & f = n->text;
        const auto &        a = n->kid;
        if (f == "max" || f == "min") {
            const value x = eval(a[0]), y = eval(a[1]);
            if (x.k == value::s_v || y.k == value::s_v) {
                throw eval_error(f + " of a string");
            }
            const bool first = f == "max" ? x.num() >= y.num() : x.num() <= y.num();
            return first ? x : y;
        }
        if (f == "is_recr" || f == "is_ple") {
            const int64_t x  = integer(a[0]);
            const auto    it = m_.layer_funcs.find(f);
            if (it == m_.layer_funcs.end()) {
                throw eval_error("no layer function " + f);
            }
            const bool    was = il_set_;
            const int64_t old = il_;
            il_set_           = true;
            il_               = x;
            value r;
            try {
                r = value::I(truth(it->second));
            } catch (...) {
                il_set_ = was;
                il_     = old;
                throw;
            }
            il_set_ = was;
            il_     = old;
            return r;
        }
        if (f == "has_tensor") {
            return value::I(tensor_(layer_name(name_arg(n, 0), integer(a[1]))) != nullptr);
        }
        if (f == "tensor_ne") {
            const tinf *  t = tensor_(name_arg(n, 0));
            const int64_t d = integer(a[1]);
            if (t == nullptr || d < 0 || d > 3) {
                return eval(a[2]);
            }
            return value::I(t->ne[d]);
        }
        if (f == "tensor_type") {
            const tinf * t = tensor_(name_arg(n, 0));
            return value::I(t ? (int64_t) t->type : -1);
        }
        if (f == "count_layers") {
            const std::string fmt = name_arg(n, 0);
            const int64_t     hi  = integer(a[1]);
            int64_t           c   = 0;
            for (int64_t il = 0; il < hi && il < 100000; ++il) {
                c += tensor_(layer_name(fmt, il)) != nullptr;
            }
            return value::I(c);
        }
        const std::string k = name_arg(n, 0);
        const kvv *       v = kv(k);
        if (f == "has") {
            return value::I(v != nullptr);
        }
        if (f == "is_arr") {
            return value::I(v != nullptr && v->is_arr());
        }
        if (f == "key") {
            if (v == nullptr) {
                throw eval_error("the key " + k + " is absent");
            }
            if (v->is_arr()) {
                throw eval_error("the key " + k + " is an array");
            }
            return scalar_value(*v);
        }
        if (f == "key_or") {
            return v == nullptr || v->is_arr() ? eval(a[1]) : scalar_value(*v);
        }
        if (f == "arr_len") {
            return value::I(v != nullptr && v->is_arr() ? (int64_t) v->n : 0);
        }
        if (f == "arr_len_or") {
            return v != nullptr && v->is_arr() ? value::I((int64_t) v->n) : eval(a[1]);
        }
        if (f == "arr_at") {
            const int64_t i = integer(a[1]);
            if (v == nullptr) {
                return eval(a[2]);
            }
            if (!v->is_arr()) {
                return scalar_value(*v);
            }
            if (i < 0 || (uint64_t) i >= v->n || (uint64_t) i >= v->kept()) {
                return eval(a[2]);
            }
            return elem_value(*v, (uint64_t) i);
        }
        if (f == "arr_has") {
            const int64_t x = integer(a[1]);
            if (v == nullptr) {
                return value::I(0);
            }
            if (!v->is_arr()) {
                return value::I(v->i == x);
            }
            for (int64_t y : v->ai) {
                if (y == x) {
                    return value::I(1);
                }
            }
            return value::I(0);
        }
        if (f == "arr_max") {
            const int64_t cnt = integer(a[1]);
            if (v == nullptr) {
                return eval(a[2]);
            }
            if (!v->is_arr()) {
                return scalar_value(*v);
            }
            bool    any  = false;
            int64_t best = 0;
            for (size_t i = 0; i < v->ai.size() && (int64_t) i < cnt; ++i) {
                best = any ? std::max(best, v->ai[i]) : v->ai[i];
                any  = true;
            }
            return any ? value::I(best) : eval(a[2]);
        }
        if (f == "arr_nz_common") {
            const int64_t cnt = integer(a[1]);
            if (v == nullptr) {
                return value::I(0);
            }
            if (!v->is_arr()) {
                return value::I(v->i);
            }
            int64_t common = 0;
            for (size_t i = 0; i < v->ai.size() && (int64_t) i < cnt; ++i) {
                const int64_t r = v->ai[i];
                if (r == 0) {
                    continue;
                }
                if (common != 0 && r != common) {
                    return value::I(-1);
                }
                common = r;
            }
            return value::I(common);
        }
        if (f == "arr_max_sum" || f == "arr_ranges_ok") {
            const kvv *   sizes = kv(name_arg(n, 1));
            const int64_t cnt   = integer(a[2]);
            uint64_t      best  = 0;
            for (int64_t h = 0; h < cnt && h < 100000; ++h) {
                const uint64_t o = elem_u64(v, (uint64_t) h), s = elem_u64(sizes, (uint64_t) h);
                if (f == "arr_ranges_ok") {
                    if (s == 0 || o > (uint64_t) INT32_MAX || s > (uint64_t) INT32_MAX || o + s > (uint64_t) INT32_MAX) {
                        return value::I(0);
                    }
                } else {
                    best = std::max(best, o + s);
                }
            }
            return value::I(f == "arr_ranges_ok" ? 1 : (int64_t) best);
        }
        throw eval_error("the unknown function " + f);
    }
};

// every function and variable an expression uses exists, names are string literals
void validate_expr(const node * n, const std::map<std::string, const node *> & vars, bool model, std::string & err,
                   const std::string & where) {
    if (!err.empty()) {
        return;
    }
    if (n->kind == node::k_var) {
        if (n->text != "il" && !(model && (n->text == "has_extras" || n->text == "split_skipped")) && !vars.count(n->text)) {
            err = where + ": the variable " + n->text + " is not defined";
        }
        return;
    }
    if (n->kind == node::k_call) {
        const func_info * f = find_func(n->text);
        if (f == nullptr) {
            err = where + ": the function " + n->text + " does not exist";
            return;
        }
        if ((int) n->kid.size() != f->arity) {
            err = where + strf(": %s takes %d arguments, not %zu", f->name, f->arity, n->kid.size());
            return;
        }
        for (int k = 0; k < f->n_str; ++k) {
            if (n->kid[(size_t) k]->kind != node::k_str) {
                err = where + ": " + n->text + " takes a name in quotes";
                return;
            }
        }
        if (!model && (n->text == "is_recr" || n->text == "is_ple")) {
            err = where + ": " + n->text + " is a model function";
            return;
        }
    }
    for (const node * k : n->kid) {
        validate_expr(k, vars, model, err, where);
    }
}

std::string validate(const manifest & m) {
    std::string err;
    auto        v = [&](const node * n, bool model, const std::string & where) {
        if (n) {
            validate_expr(n, model ? m.vars : m.mm_vars, model, err, where);
        }
    };
    for (const auto & kv : m.vars) {
        v(kv.second, true, "variable " + kv.first);
    }
    for (const auto & kv : m.layer_funcs) {
        v(kv.second, true, "layer function " + kv.first);
    }
    for (const auto & kv : m.mm_vars) {
        v(kv.second, false, "mmproj variable " + kv.first);
    }
    for (int pass = 0; pass < 2; ++pass) {
        const bool model = pass == 0;
        for (const key_read & k : model ? m.keys : m.mm_keys) {
            v(k.required, model, "key " + k.key);
            v(k.when, model, "key " + k.key);
            for (const form_t & f : k.forms) {
                v(f.len, model, "key " + k.key);
            }
        }
        for (const rule_t & r : model ? m.rules : m.mm_rules) {
            v(r.expr, model, "rule " + r.id);
            v(r.when, model, "rule " + r.id);
        }
        for (const tensor_t & t : model ? m.tensors : m.mm_tensors) {
            v(t.required, model, "tensor " + t.name);
            v(t.when, model, "tensor " + t.name);
            v(t.lo, model, "tensor " + t.name);
            v(t.hi, model, "tensor " + t.name);
            for (const node * e : t.ne) {
                v(e, model, "tensor " + t.name);
            }
        }
    }
    if (err.empty() && !m.layer_funcs.count("is_recr")) {
        err = "the layer function is_recr is missing";
    }
    if (err.empty()) {
        const std::vector<std::string> impl = implemented_layout_rules();
        for (const std::string & id : m.layout_ids) {
            if (std::find(impl.begin(), impl.end(), id) == impl.end()) {
                err = "the layout rule " + id + " is not implemented by this build of the check";
                break;
            }
        }
    }
    if (err.empty()) {
        for (const type_rule_t & t : m.type_rules) {
            if (!m.type_classes.count(t.cls)) {
                err = "the type class " + t.cls + " is not defined";
                break;
            }
        }
    }
    return err;
}

// ---------------------------------------------------------------------------------------------------------------
// the report

class report {
public:
    explicit report(std::ostream & out) : out_(out) {}

    int n_missing = 0, n_unknown = 0, n_mismatched = 0, n_refused = 0, n_unreadable = 0;

    // one line: "<kind> <subject>: <detail> (<file>) [<src>]"
    void finding(const std::string & kind, const std::string & subject, const std::string & detail,
                 const std::string & file, const std::string & src) {
        const std::string key = kind + "\x1f" + subject + "\x1f" + detail + "\x1f" + file;
        if (!seen_.insert(key).second) {
            return;
        }
        std::string l = kind + " " + subject + ": " + detail;
        if (!file.empty()) {
            l += " (" + file + ")";
        }
        if (!src.empty()) {
            l += " [" + src + "]";
        }
        out_ << l << "\n";
        if (kind == "missing") {
            ++n_missing;
        } else if (kind == "unknown") {
            ++n_unknown;
        } else if (kind == "refused") {
            ++n_refused;
        } else if (kind == "unreadable") {
            ++n_unreadable;
        } else {
            ++n_mismatched;
        }
    }
    void line(const std::string & s) { out_ << s << "\n"; }
    void note(const std::string & s) { out_ << "  " << s << "\n"; }
    int  findings() const { return n_missing + n_unknown + n_mismatched + n_refused + n_unreadable; }

private:
    std::ostream &        out_;
    std::set<std::string> seen_;
};

std::string type_desc(const kvv & v) {
    if (v.is_arr()) {
        return strf("an array of %llu %s", (unsigned long long) v.n, gname(v.atype));
    }
    std::string s = strf("a %s", gname(v.type));
    if (v.type == G_STR) {
        s += " '" + clip(v.s, 40) + "'";
    } else if (v.type == G_F32 || v.type == G_F64) {
        s += strf(" %g", v.f);
    } else if (v.type == G_U64) {
        s += strf(" %llu", (unsigned long long) v.i);
    } else {
        s += strf(" %lld", (long long) v.i);
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// putting a model's files together, as llama_model_loader does

struct tref {
    const tinf *      t;
    const gguf_head * h;
};

struct tensor_index {
    std::vector<std::pair<std::string, tref>>  order;
    std::unordered_map<std::string, size_t>    at;

    const tref * find(const std::string & n) const {
        const auto it = at.find(n);
        return it == at.end() ? nullptr : &order[it->second].second;
    }
    void add(const tinf & t, const gguf_head & h) {
        at[t.name] = order.size();
        order.push_back({t.name, {&t, &h}});
    }
    void replace(const tinf & t, const gguf_head & h) {
        const auto it = at.find(t.name);
        order[it->second].second = {&t, &h};
    }
};

struct part_t {
    int               idx = 0;  // 1-based place in the split
    std::string       path;
    const gguf_head * h       = nullptr;
    bool              missing = false;
    bool              skipped = false;
};

struct model_t {
    const gguf_head *               main = nullptr;
    int64_t                         n_split = 0;
    std::vector<part_t>             parts;   // places 2..n
    std::vector<const gguf_head *>  extras;  // --ple
    int64_t                         n_skipped = 0;
    tensor_index                    index;
    std::vector<problem>            problems;
    bool                            refused = false;
    std::vector<const gguf_head *>  files() const {
        std::vector<const gguf_head *> v{main};
        for (const part_t & p : parts) {
            if (p.h) {
                v.push_back(p.h);
            }
        }
        v.insert(v.end(), extras.begin(), extras.end());
        return v;
    }
};

class head_cache {
public:
    const gguf_head * get(const std::string & path) {
        const std::string c  = canon(path);
        auto              it = by_canon_.find(c);
        if (it != by_canon_.end()) {
            return it->second;
        }
        heads_.push_back(read_head(path));
        by_canon_[c] = heads_.back().get();
        return heads_.back().get();
    }

private:
    std::vector<std::unique_ptr<gguf_head>>              heads_;
    std::unordered_map<std::string, const gguf_head *>   by_canon_;
};

// "<prefix>-%05d-of-%05d.gguf": the prefix, or "" when the name does not follow the pattern
std::string split_prefix(const std::string & path, int64_t no, int64_t count) {
    const std::string post = strf("-%05lld-of-%05lld.gguf", (long long) no + 1, (long long) count);
    if (path.size() <= post.size() || !ends_with(path, post)) {
        return std::string();
    }
    return path.substr(0, path.size() - post.size());
}

std::string split_path(const std::string & prefix, int64_t no, int64_t count) {
    return prefix + strf("-%05lld-of-%05lld.gguf", (long long) no + 1, (long long) count);
}

void assemble(model_t & M, head_cache & cache, const std::vector<std::string> & given,
              const std::vector<const gguf_head *> & extras) {
    const gguf_head & H = *M.main;
    for (const tinf & t : H.t) {
        if (!M.index.find(t.name)) {
            M.index.add(t, H);
        }
    }
    M.extras = extras;
    int64_t n_split = 0;
    H.get_u16("split.count", n_split);
    const bool has_extras = !extras.empty();
    bool       skip       = false;  // a PLE-only extra: the model's own table part may be skipped or absent
    for (const gguf_head * e : extras) {
        skip = skip || e->ple_only();
    }
    int64_t n_backbone_tensors = (int64_t) H.t.size();
    if (n_split > 1) {
        int64_t no = -1;
        if (!H.get_u16("split.no", no) || no != 0) {
            M.problems.push_back({"split.first", "mismatched", "key split.no",
                                  no < 0 ? "a split model's first part has split.no (u16) 0; this file has none"
                                         : strf("this is part %lld of %lld; a split model is opened at its first part",
                                                (long long) no + 1, (long long) n_split)});
            return;
        }
        const std::string prefix = split_prefix(H.path, 0, n_split);
        if (prefix.empty()) {
            M.problems.push_back({"split.name", "mismatched", "file " + base_name(H.path),
                                  strf("the first of %lld parts is named <prefix>-00001-of-%05lld.gguf",
                                       (long long) n_split, (long long) n_split)});
            return;
        }
        M.n_split = n_split;
        for (int64_t idx = 1; idx < n_split; ++idx) {
            part_t p;
            p.idx  = (int) idx + 1;
            p.path = split_path(prefix, idx, n_split);
            for (const std::string & g : given) {  // a part given by name wins (the parts may be in other folders)
                if (base_name(g) == base_name(p.path)) {
                    p.path = g;
                }
            }
            if (!file_exists(p.path)) {
                p.missing = true;
                if (skip) {
                    p.skipped = true;
                    ++M.n_skipped;
                } else {
                    M.problems.push_back({"split.part_missing", "missing", "file " + base_name(p.path),
                                          strf("part %d of %lld is not there", p.idx, (long long) n_split)});
                }
                M.parts.push_back(p);
                continue;
            }
            p.h = cache.get(p.path);
            if (!p.h->readable) {
                M.parts.push_back(p);
                continue;
            }
            int64_t pno = -1;
            const kvv * k = p.h->get("split.no");
            if (k == nullptr) {
                M.problems.push_back({"split.part_no", "missing", "key split.no",
                                      strf("part %d of %lld has no split.no", p.idx, (long long) n_split)});
            } else if (k->type != G_U16) {
                M.problems.push_back({"split.part_no", "mismatched", "key split.no",
                                      strf("%s in part %d; it is a u16", type_desc(*k).c_str(), p.idx)});
            } else if ((pno = k->i) != idx) {
                M.problems.push_back({"split.part_no", "mismatched", "key split.no",
                                      strf("%lld in part %d of %lld; it is %lld there", (long long) pno, p.idx,
                                           (long long) n_split, (long long) idx)});
            }
            if (skip && p.h->ple_only()) {
                p.skipped = true;
                ++M.n_skipped;
                M.parts.push_back(p);
                continue;
            }
            n_backbone_tensors += (int64_t) p.h->t.size();
            for (const tinf & t : p.h->t) {
                if (M.index.find(t.name)) {
                    M.problems.push_back({"split.duplicate", "mismatched", "tensor " + t.name,
                                          strf("in part %d and in an earlier part", p.idx)});
                    continue;
                }
                M.index.add(t, *p.h);
            }
            M.parts.push_back(p);
        }
    }
    std::set<const gguf_head *> backbone{&H};
    for (const part_t & p : M.parts) {
        if (p.h && !p.skipped) {
            backbone.insert(p.h);
        }
    }
    for (const gguf_head * e : extras) {
        if (!e->readable) {
            continue;
        }
        const bool may_override = e->ple_only();
        for (const tinf & t : e->t) {
            const tref * r = M.index.find(t.name);
            if (r != nullptr) {
                if (!may_override || !backbone.count(r->h)) {
                    M.problems.push_back({"split.duplicate", "mismatched", "tensor " + t.name,
                                          "in --ple " + base_name(e->path) + " and in " + base_name(r->h->path)});
                    continue;
                }
                M.index.replace(t, *e);
                continue;
            }
            M.index.add(t, *e);
        }
    }
    if (M.n_skipped > 0) {
        const kvv * d = H.get("split.tensors.count");
        if (d == nullptr || d->type != G_I32) {
            M.problems.push_back({"split.skipped", d ? "mismatched" : "missing", "key split.tensors.count",
                                  "a part was skipped for the separate table, so the model's tensor count is needed "
                                  "(an i32)"});
        } else if (M.n_skipped != 1 || n_backbone_tensors + 1 != d->i) {
            M.problems.push_back({"split.skipped", "mismatched", "file " + base_name(H.path),
                                  strf("%lld parts skipped, %lld of %lld tensors in the parts; only the table's part "
                                       "may be left out", (long long) M.n_skipped, (long long) n_backbone_tensors,
                                       (long long) d->i)});
        }
    }
    if (M.n_split > 1 || has_extras) {
        int64_t     declared = (int64_t) H.t.size();
        const kvv * d        = H.get("split.tensors.count");
        if (d && d->type == G_I32) {
            declared = d->i;
        }
        if (declared != (int64_t) M.index.order.size() && M.n_split > 1 && !has_extras) {
            M.problems.push_back({"split.tensor_count", "mismatched", "key split.tensors.count",
                                  strf("%lld, but the %lld parts hold %zu tensors", (long long) declared,
                                       (long long) M.n_split, M.index.order.size())});
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// checking

struct checker {
    const manifest &  m;
    report &          rep;
    const options &   opt;
    const std::string tmpl;

    std::string src_of(const std::string & rule) const {
        const auto it = m.layout_src.find(rule);
        return it == m.layout_src.end() ? std::string() : it->second;
    }

    void put(const problem & p, const std::string & file) { rep.finding(p.kind, p.subject, p.detail, file, src_of(p.rule)); }

    void file_rules(const gguf_head & h) {
        for (const problem & p : h.problems) {
            put(p, h.path);
        }
        if (!opt.headers_only && h.complete) {
            std::vector<problem> v;
            data_bounds(h, v);
            for (const problem & p : v) {
                put(p, h.path);
            }
        }
    }

    void unknown_keys(const gguf_head & h) {
        for (const kvv & v : h.kv) {
            if (!known_key(m, v.key)) {
                rep.finding("unknown", "key " + clip(v.key), type_desc(v) + "; no part of c1ba741d knows this key",
                            h.path, "");
            }
        }
    }

    std::string forms_desc(evaluator & ev, const std::vector<form_t> & forms) {
        std::string s;
        for (const form_t & f : forms) {
            std::string d;
            if (f.arr) {
                std::string el;
                for (const std::string & e : f.elem) {
                    el += (el.empty() ? "" : "|") + (e == "*" ? std::string("any type") : e);
                }
                d = "an array of " + el;
                if (f.len) {
                    std::string n;
                    try {
                        n = std::to_string(ev.integer(f.len));
                    } catch (const eval_error &) {
                        n = evaluator::show(f.len);
                    }
                    d += " with length " + f.len_op + " " + n;
                }
            } else {
                d = "a " + f.type;
            }
            s += (s.empty() ? "" : ", or ") + d;
        }
        return s;
    }

    bool form_ok(evaluator & ev, const form_t & f, const kvv & v) {
        if (!f.arr) {
            return !v.is_arr() && f.type == gname(v.type);
        }
        if (!v.is_arr()) {
            return false;
        }
        if (std::find(f.elem.begin(), f.elem.end(), "*") == f.elem.end() &&
            std::find(f.elem.begin(), f.elem.end(), gname(v.atype)) == f.elem.end()) {
            return false;
        }
        if (f.len) {
            const int64_t L = ev.integer(f.len), n = (int64_t) v.n;
            if (f.len_op == "==") return n == L;
            if (f.len_op == "<=") return n <= L;
            if (f.len_op == ">=") return n >= L;
            if (f.len_op == "<") return n < L;
            if (f.len_op == ">") return n > L;
            throw eval_error("the length operator " + f.len_op);
        }
        return true;
    }

    // returns how many keys the loader needs are missing (it stops there, before it creates any tensor)
    int key_reads(evaluator & ev, const std::vector<key_read> & reads, const std::string & file) {
        const int before = rep.n_missing;
        for (const key_read & kr : reads) {
            const std::string subj = "key " + kr.key;
            try {
                if (!ev.truth(kr.when)) {
                    continue;
                }
                const kvv * v       = ev.meta()->get(kr.key);
                const bool  ignored = v && ((kr.scalar_absent && !v->is_arr()) || (kr.array_absent && v->is_arr()));
                if (v == nullptr || ignored) {
                    const bool req = ev.truth(kr.required);
                    if (ignored) {
                        rep.finding(req ? "missing" : "mismatched", subj,
                                    type_desc(*v) + " is not read: the loader reads " + forms_desc(ev, kr.forms), file,
                                    kr.src);
                    } else if (req) {
                        rep.finding("missing", subj, "the loader needs " + forms_desc(ev, kr.forms), file, kr.src);
                    }
                    continue;
                }
                bool ok = false;
                for (const form_t & f : kr.forms) {
                    if (form_ok(ev, f, *v)) {
                        ok = true;
                        break;
                    }
                }
                if (!ok) {
                    rep.finding("mismatched", subj, type_desc(*v) + "; the loader reads " + forms_desc(ev, kr.forms),
                                file, kr.src);
                }
            } catch (const eval_error & e) {
                rep.finding("mismatched", subj, std::string("cannot be checked: ") + e.what(), file, kr.src);
            }
        }
        return rep.n_missing - before;
    }

    void rules(evaluator & ev, const std::vector<rule_t> & rules, const std::string & file) {
        for (const rule_t & r : rules) {
            try {
                if (!ev.truth(r.when)) {
                    continue;
                }
                if (!ev.truth(r.expr)) {
                    const std::string why = ev.explain(r.expr);
                    rep.finding("mismatched", "rule " + r.id, r.text + " fails" + (why.empty() ? "" : " (" + why + ")"),
                                file, r.src);
                }
            } catch (const eval_error & e) {
                rep.finding("mismatched", "rule " + r.id, r.text + " cannot be evaluated: " + e.what(), file, r.src);
            }
        }
    }

    const type_rule_t * type_rule_for(const tinf & t) const {
        for (const type_rule_t & r : m.type_rules) {
            if (r.any) {
                return &r;
            }
            if (r.max_ndims >= 0 && t.ggml_n_dims() <= r.max_ndims) {
                return &r;
            }
            if (!r.suffix.empty() && ends_with(t.name, r.suffix)) {
                return &r;
            }
            for (const std::string & p : r.names) {
                if (name_match(p, t.name)) {
                    return &r;
                }
            }
            for (const std::string & c : r.contains) {
                if (t.name.find(c) != std::string::npos) {
                    return &r;
                }
            }
        }
        return nullptr;
    }

    // the type c1ba741d's converter and llama-quantize write for this tensor: "" or what is wrong
    std::string type_problem(const tinf & t, std::string & src) const {
        const type_rule_t * r = type_rule_for(t);
        if (r == nullptr) {
            return std::string();
        }
        const auto it = m.type_classes.find(r->cls);
        if (it == m.type_classes.end()) {
            return std::string();
        }
        const std::string tn = type_upper(t.type);
        for (const std::string & x : it->second) {
            if (x == "*" || x == tn) {
                return std::string();
            }
        }
        std::string allowed;
        for (const std::string & x : it->second) {
            allowed += (allowed.empty() ? "" : ", ") + x;
        }
        src = r->src;
        return "type " + tn + "; c1ba741d writes " + allowed + " here";
    }

    struct created_t {
        std::string      name;
        const tensor_t * te;
        const tref *     r;
    };

    void tensors(model_t & M, evaluator & ev) {
        std::unordered_set<std::string> wanted;
        std::vector<created_t>          created;
        auto                            unchecked = [&](const tensor_t & te, const eval_error & e) {
            rep.finding("mismatched", "tensor " + te.name, std::string("cannot be checked: ") + e.what(), M.main->path,
                        te.src);
        };
        for (const tensor_t & te : m.tensors) {
            int64_t lo = 0, hi = 1;
            if (te.lo) {
                try {
                    lo = ev.integer(te.lo);
                    hi = std::min<int64_t>(ev.integer(te.hi), lo + 4096);
                } catch (const eval_error & e) {
                    unchecked(te, e);
                    continue;
                }
            }
            for (int64_t il = lo; il < hi; ++il) {
                ev.set_layer(te.lo != nullptr, il);
                const std::string name = te.lo ? layer_name(te.name, il) : te.name;
                try {
                    if (!ev.truth(te.when)) {
                        continue;
                    }
                    wanted.insert(name);
                    std::vector<int64_t> ne;
                    for (const node * e : te.ne) {
                        ne.push_back(ev.integer(e));
                    }
                    const tref * r = M.index.find(name);
                    if (r == nullptr) {
                        if (ev.truth(te.required)) {
                            rep.finding("missing", "tensor " + name,
                                        shape_str(ne) + (te.reshape ? " (or any shape of as many values)" : "") +
                                            " is needed",
                                        M.main->path, te.src);
                        }
                        continue;
                    }
                    const tinf & t  = *r->t;
                    bool         ok = true;
                    if (te.reshape) {
                        int64_t n = 1;
                        for (int64_t x : ne) {
                            n *= x;
                        }
                        ok = n == t.nelements();
                    } else {
                        for (size_t d = 0; d < 4; ++d) {
                            if ((d < ne.size() && ne[d] != t.ne[d]) || (d >= ne.size() && t.ne[d] != 1)) {
                                ok = false;
                            }
                        }
                    }
                    if (!ok) {
                        rep.finding("mismatched", "tensor " + name,
                                    "shape " + shape_of(t) + ", the loader asks for " + shape_str(ne) +
                                        (te.reshape ? " (any shape of as many values)" : ""),
                                    r->h->path, te.src);
                    }
                    created.push_back({name, &te, r});
                } catch (const eval_error & e) {
                    unchecked(te, e);
                    break;  // one line for the entry, not one per layer
                }
            }
            ev.set_layer(false, 0);
        }

        // the weight scales of matmul weights; NVFP4 and F8_E4M3 need theirs
        std::set<std::string> scales;
        for (const created_t & c : created) {
            if (!c.te->mm || !ends_with(c.name, ".weight")) {
                continue;
            }
            const std::string base = c.name.substr(0, c.name.size() - 7);
            const tinf &      w    = *c.r->t;
            for (const char * suffix : {"scale", "input_scale"}) {
                const std::string sn = base + "." + suffix;
                const tref *      sr = M.index.find(sn);
                if (sr == nullptr) {
                    continue;
                }
                wanted.insert(sn);
                scales.insert(sn);
                const tinf & s = *sr->t;
                if (s.type != (int32_t) T_F32) {
                    rep.finding("mismatched", "tensor " + sn, "type " + type_upper(s.type) + "; a weight scale is F32",
                                sr->h->path, src_of("model.scale"));
                }
                const bool id = c.te->op == "GGML_OP_MUL_MAT_ID";
                bool       ok = s.is_scalar();
                if (std::strcmp(suffix, "scale") == 0) {
                    ok = ok || (!id && s.is_vector() && s.ne[0] == w.ne[1]) ||
                         (id && s.is_vector() && s.ne[0] == w.ne[2]) ||
                         (id && s.ne[0] == w.ne[1] && s.ne[1] == w.ne[2] && s.ne[2] == 1 && s.ne[3] == 1);
                } else {
                    ok = ok || (id && s.is_vector() && s.ne[0] == w.ne[2]);
                }
                if (!ok) {
                    rep.finding("mismatched", "tensor " + sn,
                                "shape " + shape_of(s) + " does not fit the weight " + shape_of(w), sr->h->path,
                                src_of("model.scale"));
                }
            }
        }
        std::unordered_map<std::string, const created_t *> by_name;
        for (const created_t & c : created) {
            by_name[c.name] = &c;
        }
        for (const auto & e : M.index.order) {
            const tinf & t = *e.second.t;
            if (t.type != (int32_t) T_NVFP4 && t.type != (int32_t) T_F8_E4M3) {
                continue;
            }
            const auto it = by_name.find(e.first);
            if (it == by_name.end()) {
                continue;  // not created: an unknown tensor below
            }
            const created_t & c = *it->second;
            if (!c.te->mm || !ends_with(c.name, ".weight")) {
                rep.finding("mismatched", "tensor " + c.name,
                            "type " + type_upper(t.type) + " needs a weight scale, which this tensor cannot have",
                            e.second.h->path, src_of("model.needs_scale"));
            } else if (!M.index.find(c.name.substr(0, c.name.size() - 7) + ".scale")) {
                rep.finding("missing", "tensor " + c.name.substr(0, c.name.size() - 7) + ".scale",
                            "the " + type_upper(t.type) + " weight " + c.name + " needs it", e.second.h->path,
                            src_of("model.needs_scale"));
            }
        }

        // the types c1ba741d writes
        for (const created_t & c : created) {
            std::string       src;
            const std::string why = type_problem(*c.r->t, src);
            if (!why.empty()) {
                rep.finding("mismatched", "tensor " + c.name, why, c.r->h->path, src);
            }
        }

        // every tensor of the files is used
        for (const auto & e : M.index.order) {
            if (!wanted.count(e.first)) {
                const tinf & t = *e.second.t;
                rep.finding("unknown", "tensor " + e.first,
                            type_upper(t.type) + " " + shape_of(t) +
                                ": nothing in c1ba741d creates it, so the load fails (wrong number of tensors)",
                            e.second.h->path, src_of("model.tensor_count"));
            }
        }
    }

    void vocab(evaluator & ev, const gguf_head & H) {
        const kvv * tk = H.get("tokenizer.ggml.tokens");
        if (tk == nullptr || !tk->is_arr() || tk->atype != G_STR) {
            rep.finding(tk ? "mismatched" : "missing", "key tokenizer.ggml.tokens",
                        tk ? type_desc(*tk) + "; the vocabulary is an array of strings" : "the vocabulary is needed",
                        H.path, src_of("vocab.tokens"));
            return;
        }
        // every token's hash was kept (8 bytes a token): sort (hash, index) pairs, so equal tokens are neighbours in
        // index order; two kept strings are compared as strings (a hash collision is no repeat), a token past the
        // kept ones repeats the earlier token of the same hash
        std::vector<std::pair<uint64_t, size_t>> hs(tk->ah.size());
        for (size_t i = 0; i < hs.size(); ++i) {
            hs[i] = {tk->ah[i], i};
        }
        std::sort(hs.begin(), hs.end());
        const size_t kept  = tk->as.size();
        size_t       n_dup = 0, dup_i = SIZE_MAX, dup_j = 0;
        for (size_t g = 0, e = 0; g < hs.size(); g = e) {
            for (e = g + 1; e < hs.size() && hs[e].first == hs[g].first; ++e) {
            }
            for (size_t k = g + 1; k < e; ++k) {
                const size_t i = hs[k].second;
                for (size_t q = g; q < k; ++q) {
                    const size_t j = hs[q].second;
                    if (i >= kept || j >= kept || tk->as[i] == tk->as[j]) {
                        ++n_dup;
                        if (i < dup_i) {
                            dup_i = i;
                            dup_j = j;
                        }
                        break;
                    }
                }
            }
        }
        if (n_dup) {
            const std::string first = strf("token %zu repeats token %zu", dup_i, dup_j) +
                                      (dup_i < kept ? " ('" + clip(tk->as[dup_i], 40) + "')" : std::string());
            rep.finding("mismatched", "key tokenizer.ggml.tokens",
                        first + (n_dup > 1 ? strf(" and %zu more repeat", n_dup - 1) : "") +
                            "; every token string is unique",
                        H.path, src_of("vocab.unique"));
        }
        for (const std::string & k : m.special_id_keys) {
            const kvv * v = H.get(k);
            if (v && !v->is_arr() && v->type != G_STR && v->type != G_F32 && v->type != G_F64 &&
                (v->i < 0 || (uint64_t) v->i >= tk->n)) {
                rep.finding("mismatched", "key " + k,
                            strf("token %lld is outside the vocabulary of %llu (llama.cpp warns and keeps its default)",
                                 (long long) v->i, (unsigned long long) tk->n),
                            H.path, src_of("vocab.special_ids"));
            }
        }
        (void) ev;
    }

    // the dense Qwen4 is refused (plan decision 3): expert_count absent or 0, or no router tensor at all
    bool dense(const model_t & M) {
        const kvv * e = M.main->get(m.arch + ".expert_count");
        if (e == nullptr || e->is_arr() || e->i == 0) {
            return true;
        }
        for (const auto & t : M.index.order) {
            if (starts_with(t.first, "blk.") && ends_with(t.first, ".ffn_gate_inp.weight")) {
                return false;
            }
        }
        return true;
    }

    std::string try_var(evaluator & ev, const char * name) {
        try {
            node n;
            n.kind = node::k_var;
            n.text = name;
            return ev.eval(&n).show();
        } catch (const eval_error &) {
            return "?";
        }
    }

    int64_t try_int(evaluator & ev, const char * name, int64_t def) {
        try {
            node n;
            n.kind = node::k_var;
            n.text = name;
            return ev.integer(&n);
        } catch (const eval_error &) {
            return def;
        }
    }

    std::string known_as(const gguf_head & h, std::string * dir = nullptr, size_t * count = nullptr) const {
        const std::string sig = types_signature(h);
        std::vector<const known_file_t *> hits;
        for (const known_file_t & k : m.known_files) {
            if (k.sig == sig && k.tensors == (int64_t) h.t.size()) {
                hits.push_back(&k);
            }
        }
        if (count) {
            *count = hits.size();
        }
        if (hits.empty()) {
            return std::string();
        }
        // the file of the same name first
        const known_file_t * best = hits[0];
        for (const known_file_t * k : hits) {
            if (base_name(k->path) == base_name(h.path)) {
                best = k;
            }
        }
        if (dir) {
            const size_t s = best->path.find('/');
            *dir           = s == std::string::npos ? best->path : best->path.substr(0, s);
            if (ends_with(*dir, ".gguf")) {
                dir->resize(dir->size() - 5);
            }
        }
        return best->path;
    }

    void template_line(const gguf_head & H) {
        const kvv * t = H.get("tokenizer.chat_template");
        if (t == nullptr || t->type != G_STR) {
            rep.note("template: the file has no tokenizer.chat_template (the server needs its own)");
            return;
        }
        if (t->s == tmpl) {
            rep.note(strf("template: the same as %s (%zu bytes)", base_name(m.template_path).c_str(), tmpl.size()));
            return;
        }
        size_t line = 1, i = 0;
        while (i < t->s.size() && i < tmpl.size() && t->s[i] == tmpl[i]) {
            line += t->s[i] == '\n';
            ++i;
        }
        auto line_at = [&](const std::string & s) {
            size_t b = i;
            while (b > 0 && s[b - 1] != '\n') {
                --b;
            }
            const size_t e = s.find('\n', b);
            return s.substr(b, e == std::string::npos ? std::string::npos : e - b);
        };
        template_differs = true;
        rep.note(strf("template: DIFFERS from %s (%zu bytes in the file, %zu in c1ba741d's) from line %zu: the file "
                      "has \"%s\", c1ba741d \"%s\"; the owner decides which one the server renders",
                      base_name(m.template_path).c_str(), t->s.size(), tmpl.size(), line,
                      clip(i <= t->s.size() ? line_at(t->s) : std::string(), 60).c_str(),
                      clip(i <= tmpl.size() ? line_at(tmpl) : std::string(), 60).c_str()));
    }

    // the tensor type mix by role, the routed experts' bits per weight, and the memory the weights take
    void quant_lines(const model_t & M, evaluator & ev) {
        std::map<std::string, std::map<std::string, int>> mix;
        uint64_t exp_bytes = 0, exp_values = 0, vram = 0, ram = 0, mtp = 0;
        const int64_t n_layer = try_int(ev, "n_layer", INT64_MAX);
        for (const auto & e : M.index.order) {
            const tinf &      t = *e.second.t;
            const std::string n = e.first;
            std::string       role;
            if (n.find("_exps.") != std::string::npos) {
                role = "routed experts";
                exp_bytes += t.nbytes;
                exp_values += (uint64_t) t.nelements();
            } else if (starts_with(n, "per_layer_token_embd.")) {
                role = "table";
            } else if (n == "token_embd.weight" || n == "output.weight") {
                role = "embeddings";
            } else if (t.type == (int32_t) T_F32) {
                role = "F32 vectors";
            } else {
                role = "other weights";
            }
            mix[role][type_upper(t.type)]++;
            bool lazy = false;
            for (const std::string & l : m.lazy_names) {
                lazy = lazy || name_match(l, n);
            }
            (lazy ? ram : vram) += t.nbytes;
            if (starts_with(n, "blk.")) {
                const int64_t il = std::strtoll(n.c_str() + 4, nullptr, 10);
                if (il >= n_layer) {
                    mtp += t.nbytes;
                }
            }
        }
        std::string mixs;
        for (const char * role : {"routed experts", "other weights", "embeddings", "table", "F32 vectors"}) {
            const auto it = mix.find(role);
            if (it == mix.end()) {
                continue;
            }
            std::string s;
            for (const auto & x : it->second) {
                s += (s.empty() ? "" : " + ") + x.first + strf(" x%d", x.second);
            }
            mixs += (mixs.empty() ? "" : "; ") + std::string(role) + " " + s;
        }
        std::string dir;
        const std::string kp  = known_as(*M.main, &dir);
        const double      bpw = exp_values ? 8.0 * (double) exp_bytes / (double) exp_values : 0.0;
        // tools/maya_quants.py: the tier by the routed experts' bits, XS ~1.6-1.7, S ~2-2.5, M ~3-3.5, L ~4+
        const char *      tier = bpw <= 0 ? "-" : bpw < 1.85 ? "XS" : bpw < 2.75 ? "S" : bpw < 3.75 ? "M" : "L";
        std::string q;
        if (!kp.empty()) {
            q = strf("%s of %s@%.8s (its tensor types are the pinned file's)", dir.c_str(), m.repo.c_str(),
                     m.revision.c_str());
        } else {
            q = "not a file of " + m.repo + "@" + m.revision.substr(0, 8) + " (no pinned file has these tensor types)";
        }
        if (bpw > 0) {
            q += strf("; routed experts %.2f bits per weight, the Maya-%s range of tools/maya_quants.py", bpw, tier);
        }
        q += "; no Maya quant of Qwen4 exists yet";
        rep.note("quant: " + q);
        rep.note("types: " + mixs);
        rep.note("memory: VRAM " + gib(vram) + strf(" (%llu bytes) of weights", (unsigned long long) vram) +
                 (mtp ? " (the MTP block " + gib(mtp) + " of it, plan D8)" : std::string()) + ", RAM " + gib(ram) +
                 strf(" (%llu bytes)", (unsigned long long) ram) +
                 (ram ? " (per_layer_token_embd, the n-gram table, plan D7)" : std::string()) +
                 "; the KV cache and buffers come on top");
    }

    bool template_differs = false;

    void model(model_t & M, std::vector<std::pair<std::string, int64_t>> & n_embd_of) {
        const gguf_head & H = *M.main;
        evaluator ev(m, m.vars, &H, [&M](const std::string & n) -> const tinf * {
            const tref * r = M.index.find(n);
            return r ? r->t : nullptr;
        });
        ev.has_extras    = M.extras.empty() ? 0 : 1;
        ev.split_skipped = M.n_skipped;

        const std::string arch = H.str("general.architecture");
        if (!H.complete) {  // what stopped the reading is the finding
            rep.line("model " + H.path + ": the header cannot be read to its end");
            file_rules(H);
            return;
        }
        if (arch != m.arch) {  // another model: one line, not a line per key it lacks
            std::string src;
            for (const rule_t & r : m.rules) {
                if (r.id == "model.arch") {
                    src = r.src;
                }
            }
            rep.finding("mismatched", "key general.architecture",
                        (arch.empty() ? std::string("absent") : "'" + clip(arch, 40) + "'") + ", not '" + m.arch +
                            "': this is no Qwen4 model, nothing else is checked",
                        H.path, src);
            return;
        }
        if (dense(M)) {
            const kvv * e = H.get(m.arch + ".expert_count");
            rep.finding("refused", "model " + H.path,
                        std::string("the dense Qwen4 (") +
                            (e ? strf("expert_count %lld", (long long) e->i) : std::string("no expert_count")) +
                            ", Qwen4ForCausalLM); maya-qwen4moe runs the Qwen4 MoE models only (plan decision 3)",
                        "", "");
            M.refused = true;
            return;
        }

        const bool    trunk  = ev.tensor("blk.0.hc_attn_norm.weight") != nullptr || try_int(ev, "n_layer_nextn", 0) == 0;
        const int64_t layers = try_int(ev, "n_layer", -1), nextn = try_int(ev, "n_layer_nextn", 0);
        std::string   what   = arch.empty() ? std::string("no general.architecture") : arch;
        if (trunk) {
            what += strf(", %lld trunk layers", (long long) layers) +
                    (nextn ? strf(" + %lld MTP", (long long) nextn) : std::string());
        } else {
            what += strf(", the MTP block only (layer %lld of %lld)", (long long) layers,
                         (long long) try_int(ev, "n_layer_all", 0));
        }
        rep.line("model " + H.path + ": " + what + ", " + try_var(ev, "n_expert") + " experts (" +
                 try_var(ev, "n_expert_used") + " used), n_embd " + try_var(ev, "n_embd") + ", vocabulary " +
                 try_var(ev, "n_vocab") + strf(", %zu tensors", M.index.order.size()) +
                 strf(" in %zu file%s", M.files().size(), M.files().size() == 1 ? "" : "s"));
        for (const part_t & p : M.parts) {
            std::string s = strf("part %d/%lld %s: ", p.idx, (long long) M.n_split, p.path.c_str());
            if (p.missing) {
                if (p.skipped) {
                    s += "not there; allowed, the table comes from --ple";
                } else if (p.idx == M.n_split && M.extras.empty()) {
                    s += "not there (if the setup paired this model with a standalone engram table, pass --ple <engram-file>)";
                } else {
                    s += "not there";
                }
            } else if (p.h && !p.h->readable) {
                s += "cannot be read";
            } else if (p.h) {
                s += p.skipped ? "skipped, the table comes from --ple"
                               : strf("%zu tensors", p.h->t.size()) +
                                     (p.h->ple_only() ? " (the n-gram table, " + type_upper(p.h->t[0].type) + ")"
                                                      : std::string());
            }
            rep.note(s);
        }
        for (const gguf_head * e : M.extras) {
            rep.note("--ple " + e->path + ": " +
                     (e->ple_only() ? "an n-gram table (" + type_upper(e->t[0].type) + ") replacing the model's"
                                    : strf("%zu tensors", e->t.size())) +
                     "; its own split numbering is ignored");
        }
        // the engine's own Qwen4 test (plan 2.3), not a rule of the format: c1ba741d loads any pre-tokenizer it knows
        const kvv * pre = H.get("tokenizer.ggml.pre");
        if (pre == nullptr || pre->type != G_STR || pre->s != "qwen4") {
            rep.note((pre == nullptr ? std::string("pre-tokenizer: tokenizer.ggml.pre is absent")
                                     : "pre-tokenizer: tokenizer.ggml.pre is " +
                                           (pre->type == G_STR ? "'" + clip(pre->s, 40) + "'" : type_desc(*pre))) +
                     ", not Qwen4's 'qwen4': maya-qwen4moe runs the file as Qwen4 only on another signal (the chat "
                     "template, trunk layers other than 48), else it refuses it as Qwen3.8 (plan 2.3)");
        }
        template_line(H);
        quant_lines(M, ev);

        for (const gguf_head * f : M.files()) {
            if (!f->readable) {
                rep.finding("unreadable", "file " + f->path, f->why, "", "");
                continue;
            }
            file_rules(*f);
            unknown_keys(*f);
        }
        for (const problem & p : M.problems) {
            put(p, H.path);
        }
        if (!H.complete) {
            return;
        }
        const int missing = key_reads(ev, m.keys, H.path);
        rules(ev, m.rules, H.path);
        vocab(ev, H);
        if (missing > 0) {
            // the shapes would come from defaults the loader never reaches
            rep.note(strf("tensors: not checked - the loader stops at the missing key%s above, before it creates any "
                          "tensor", missing == 1 ? "" : "s"));
        } else {
            tensors(M, ev);
        }
        if (arch == m.arch) {
            n_embd_of.push_back({H.path, try_int(ev, "n_embd", -1)});
        }
    }

    void mmproj(const gguf_head & H, const std::vector<std::pair<std::string, int64_t>> & n_embd_of) {
        evaluator ev(m, m.mm_vars, &H, [&H](const std::string & n) { return H.tensor(n); });
        const std::string proj = H.str("clip.projector_type").empty() ? H.str("clip.vision.projector_type")
                                                                       : H.str("clip.projector_type");
        std::string dir;
        const std::string kp = known_as(H, &dir);
        rep.line("mmproj " + H.path + ": " + (proj.empty() ? std::string("no projector type") : "projector " + proj) +
                 ", " + try_var(ev, "mm_n_layer") + " vision blocks, n_embd " + try_var(ev, "mm_n_embd") +
                 ", output width " + try_var(ev, "mm_out_embd") + strf(" (%s deepstack layers)", try_var(ev, "mm_n_deepstack").c_str()) +
                 strf(", %zu tensors", H.t.size()));
        rep.note("quant: " + (kp.empty() ? "not a file of " + m.repo + "@" + m.revision.substr(0, 8)
                                         : dir + " of " + m.repo + "@" + m.revision.substr(0, 8)) +
                 "; memory: VRAM " + gib(H.total_bytes()));
        file_rules(H);
        unknown_keys(H);
        if (!H.complete) {
            return;
        }
        key_reads(ev, m.mm_keys, H.path);
        rules(ev, m.mm_rules, H.path);

        std::unordered_set<std::string> asked;
        for (const tensor_t & te : m.mm_tensors) {
            int64_t lo = 0, hi = 1;
            try {
                if (te.lo) {
                    lo = ev.integer(te.lo);
                    hi = std::min<int64_t>(ev.integer(te.hi), lo + 4096);
                }
            } catch (const eval_error & e) {
                rep.finding("mismatched", "tensor " + te.name, std::string("cannot be checked: ") + e.what(), H.path, te.src);
                continue;
            }
            for (int64_t il = lo; il < hi; ++il) {
                ev.set_layer(te.lo != nullptr, il);
                const std::string name = te.lo ? layer_name(te.name, il) : te.name;
                try {
                    if (!ev.truth(te.when)) {
                        continue;
                    }
                    if (!asked.insert(name).second) {
                        rep.finding("mismatched", "tensor " + name, "libmtmd would ask for it twice", H.path,
                                    src_of("mmproj.duplicate"));
                        continue;
                    }
                    if (H.tensor(name) == nullptr && ev.truth(te.required)) {
                        rep.finding("missing", "tensor " + name, "libmtmd needs it", H.path, te.src);
                    }
                } catch (const eval_error & e) {
                    rep.finding("mismatched", "tensor " + name, std::string("cannot be checked: ") + e.what(), H.path, te.src);
                }
            }
            ev.set_layer(false, 0);
        }
        for (const tinf & t : H.t) {
            if (!asked.count(t.name)) {
                rep.finding("unknown", "tensor " + t.name,
                            type_upper(t.type) + " " + shape_of(t) + ": libmtmd at c1ba741d does not read it", H.path, "");
            }
        }
        const int64_t out = try_int(ev, "mm_out_embd", -1);
        if (n_embd_of.empty()) {
            rep.note(strf("width: the projector writes %lld values per position; give the model too to compare its n_embd",
                          (long long) out));
        }
        for (const auto & me : n_embd_of) {
            if (me.second != out) {
                rep.finding("mismatched", "rule mmproj.width",
                            strf("the projector writes %lld values per position, the text model %s has n_embd %lld",
                                 (long long) out, me.first.c_str(), (long long) me.second),
                            H.path, src_of("mmproj.width"));
            }
        }
    }

    // an n-gram table given on its own: its header, and whether it fits the models given with it as their --ple
    void table(const gguf_head & H, std::vector<model_t> & models) {
        size_t n_known = 0;
        std::string dir;
        const std::string kp = known_as(H, &dir, &n_known);
        const tinf &      t  = H.t[0];
        rep.line("table " + H.path + ": per_layer_token_embd.weight " + type_upper(t.type) + " " + shape_of(t) + ", " +
                 gib(t.nbytes) + " in RAM (plan D7)" +
                 (kp.empty() ? std::string("; not a file of ") + m.repo
                             : strf("; the same tensor as %zu pinned file%s (%s)", n_known, n_known == 1 ? "" : "s",
                                    kp.c_str())));
        file_rules(H);
        unknown_keys(H);
        int n_fit = 0, n_tried = 0;
        for (model_t & M : models) {
            if (M.refused || !M.main->complete) {
                continue;
            }
            evaluator ev(m, m.vars, M.main, [&M, &H](const std::string & n) -> const tinf * {
                if (starts_with(n, "per_layer_token_embd.")) {
                    return H.tensor(n);
                }
                const tref * r = M.index.find(n);
                return r ? r->t : nullptr;
            });
            ev.has_extras    = 1;
            ev.split_skipped = M.n_skipped;
            bool fits = true, wants = false;
            for (const tensor_t & te : m.tensors) {
                if (te.name != "per_layer_token_embd.weight") {
                    continue;
                }
                try {
                    if (!ev.truth(te.when)) {
                        continue;
                    }
                    wants = true;
                    std::vector<int64_t> ne;
                    for (const node * e : te.ne) {
                        ne.push_back(ev.integer(e));
                    }
                    bool ok = true;
                    for (size_t d = 0; d < 4; ++d) {
                        if ((d < ne.size() && ne[d] != t.ne[d]) || (d >= ne.size() && t.ne[d] != 1)) {
                            ok = false;
                        }
                    }
                    if (!ok) {
                        fits = false;
                        rep.finding("mismatched", "tensor " + t.name,
                                    "shape " + shape_of(t) + "; as --ple of " + M.main->path + " the loader asks for " +
                                        shape_str(ne),
                                    H.path, te.src);
                    }
                } catch (const eval_error & e) {
                    fits = false;
                    rep.finding("mismatched", "tensor " + t.name, std::string("cannot be checked: ") + e.what(), H.path, te.src);
                }
            }
            if (!wants) {
                continue;
            }
            ++n_tried;
            std::string src;
            const std::string why = type_problem(t, src);
            if (!why.empty()) {
                fits = false;
                rep.finding("mismatched", "tensor " + t.name, why, H.path, src);
            }
            n_fit += fits;
        }
        if (n_tried == 0) {
            rep.note("fit: no model with an n-gram table was given with it, so its shape was checked against none");
        } else {
            rep.note(strf("fit: as --ple it fits %d of the %d models given", n_fit, n_tried));
        }
    }
};

const char * const k_layout_ids[] = {
    "gguf.magic",        "gguf.version",       "gguf.key",           "gguf.alignment",     "gguf.tensor_name",
    "gguf.tensor_dims",  "gguf.tensor_type",   "gguf.tensor_block",  "gguf.tensor_offset", "gguf.data_bounds",
    "split.name",        "split.first",        "split.part_no",      "split.part_missing", "split.ple_only",
    "split.skipped",     "split.tensor_count", "split.extra",        "split.duplicate",    "model.tensor_count",
    "model.tensor_shape", "model.tensor_missing", "model.needs_scale", "model.scale",      "vocab.tokens",
    "vocab.unique",      "vocab.special_ids",  "mmproj.projector",   "mmproj.merge",       "mmproj.mean_std",
    "mmproj.gelu_silu",  "mmproj.width",       "mmproj.duplicate",
};

bool read_text_file(const std::string & path, std::string & out) {
    FILE * f = open_read(path);
    if (f == nullptr) {
        return false;
    }
    file_closer fc{f};
    out.clear();
    char   buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    return !std::ferror(f);
}

bool is_mmproj(const gguf_head & h) {
    return h.str("general.architecture") == "clip" || h.get("clip.projector_type") || h.get("clip.has_vision_encoder");
}

}  // namespace

// -----------------------------------------------------------------------------------------------------------------
// JSON

const json * json::find(const std::string & key) const {
    if (kind != obj_v) {
        return nullptr;
    }
    for (const auto & kv : o) {
        if (kv.first == key) {
            return &kv.second;
        }
    }
    return nullptr;
}

const json & json::at(const std::string & key) const {
    const json * j = find(key);
    if (j == nullptr) {
        throw std::runtime_error("JSON: no key \"" + key + "\"");
    }
    return *j;
}

namespace {

class json_parser {
public:
    explicit json_parser(const std::string & t) : t_(t) {}

    json parse() {
        json v = value(0);
        ws();
        if (p_ != t_.size()) {
            fail("text after the value");
        }
        return v;
    }

private:
    const std::string & t_;
    size_t              p_ = 0;

    [[noreturn]] void fail(const char * what) { throw std::runtime_error(strf("JSON: %s at byte %zu", what, p_)); }
    void ws() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\t' || t_[p_] == '\n' || t_[p_] == '\r')) {
            ++p_;
        }
    }
    bool lit(const char * s) {
        const size_t n = std::strlen(s);
        if (t_.compare(p_, n, s) == 0) {
            p_ += n;
            return true;
        }
        return false;
    }
    static void utf8(std::string & o, uint32_t c) {
        if (c < 0x80) {
            o += (char) c;
        } else if (c < 0x800) {
            o += (char) (0xC0 | (c >> 6));
            o += (char) (0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            o += (char) (0xE0 | (c >> 12));
            o += (char) (0x80 | ((c >> 6) & 0x3F));
            o += (char) (0x80 | (c & 0x3F));
        } else {
            o += (char) (0xF0 | (c >> 18));
            o += (char) (0x80 | ((c >> 12) & 0x3F));
            o += (char) (0x80 | ((c >> 6) & 0x3F));
            o += (char) (0x80 | (c & 0x3F));
        }
    }
    uint32_t hex4() {
        if (p_ + 4 > t_.size()) {
            fail("a short \\u escape");
        }
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = t_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= (uint32_t) (c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= (uint32_t) (c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= (uint32_t) (c - 'A' + 10);
            } else {
                fail("a bad \\u escape");
            }
        }
        return v;
    }
    std::string str() {
        if (p_ >= t_.size() || t_[p_] != '"') {
            fail("a string expected");
        }
        ++p_;
        std::string o;
        for (;;) {
            if (p_ >= t_.size()) {
                fail("the string does not end");
            }
            const char c = t_[p_++];
            if (c == '"') {
                return o;
            }
            if (c != '\\') {
                o += c;
                continue;
            }
            if (p_ >= t_.size()) {
                fail("the string does not end");
            }
            const char e = t_[p_++];
            switch (e) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    uint32_t c1 = hex4();
                    if (c1 >= 0xD800 && c1 < 0xDC00 && p_ + 1 < t_.size() && t_[p_] == '\\' && t_[p_ + 1] == 'u') {
                        const size_t save = p_;
                        p_ += 2;
                        const uint32_t c2 = hex4();
                        if (c2 >= 0xDC00 && c2 < 0xE000) {
                            c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                        } else {
                            p_ = save;
                        }
                    }
                    if (c1 >= 0xDC80 && c1 < 0xDD00) {
                        o += (char) (c1 - 0xDC00);  // a byte kept by Python's surrogateescape
                    } else {
                        utf8(o, c1);
                    }
                    break;
                }
                default: fail("a bad escape");
            }
        }
    }
    json value(int depth) {
        if (depth > 256) {
            fail("nested too deep");
        }
        ws();
        if (p_ >= t_.size()) {
            fail("a value expected");
        }
        json         v;
        const char   c = t_[p_];
        if (c == '{') {
            ++p_;
            v.kind = json::obj_v;
            ws();
            if (p_ < t_.size() && t_[p_] == '}') {
                ++p_;
                return v;
            }
            for (;;) {
                ws();
                std::string k = str();
                ws();
                if (p_ >= t_.size() || t_[p_] != ':') {
                    fail("':' expected");
                }
                ++p_;
                v.o.emplace_back(std::move(k), value(depth + 1));
                ws();
                if (p_ < t_.size() && t_[p_] == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < t_.size() && t_[p_] == '}') {
                    ++p_;
                    return v;
                }
                fail("',' or '}' expected");
            }
        }
        if (c == '[') {
            ++p_;
            v.kind = json::arr_v;
            ws();
            if (p_ < t_.size() && t_[p_] == ']') {
                ++p_;
                return v;
            }
            for (;;) {
                v.a.push_back(value(depth + 1));
                ws();
                if (p_ < t_.size() && t_[p_] == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < t_.size() && t_[p_] == ']') {
                    ++p_;
                    return v;
                }
                fail("',' or ']' expected");
            }
        }
        if (c == '"') {
            v.kind = json::str_v;
            v.s    = str();
            return v;
        }
        if (lit("true")) {
            v.kind = json::bool_v;
            v.b    = true;
            return v;
        }
        if (lit("false")) {
            v.kind = json::bool_v;
            return v;
        }
        if (lit("null")) {
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t b   = p_;
            bool         flt = false;
            if (t_[p_] == '-') {
                ++p_;
            }
            while (p_ < t_.size() && ((t_[p_] >= '0' && t_[p_] <= '9') || t_[p_] == '.' || t_[p_] == 'e' ||
                                      t_[p_] == 'E' || t_[p_] == '+' || t_[p_] == '-')) {
                flt = flt || t_[p_] == '.' || t_[p_] == 'e' || t_[p_] == 'E';
                ++p_;
            }
            const std::string num = t_.substr(b, p_ - b);
            if (!flt) {
                const bool neg = num[0] == '-';
                uint64_t   u   = 0;
                for (size_t k = neg ? 1 : 0; k < num.size(); ++k) {
                    if (num[k] < '0' || num[k] > '9') {
                        fail("a bad number");
                    }
                    const uint64_t d = (uint64_t) (num[k] - '0');
                    if (u > (UINT64_MAX - d) / 10) {
                        flt = true;
                        break;
                    }
                    u = u * 10 + d;
                }
                if (!flt && (!neg || u <= (uint64_t) INT64_MAX + 1)) {
                    v.kind = json::int_v;
                    if (neg) {
                        v.i = (int64_t) (0 - u);
                    } else {
                        v.i   = (int64_t) u;
                        v.big = u > (uint64_t) INT64_MAX;
                    }
                    v.d = neg ? -(double) u : (double) u;
                    return v;
                }
            }
            char *       end = nullptr;
            const double d   = std::strtod(num.c_str(), &end);
            if (end != num.c_str() + num.size()) {
                fail("a bad number");
            }
            v.kind = json::num_v;
            v.d    = d;
            return v;
        }
        fail("a value expected");
    }
};

// SHA-256 (FIPS 180-4)
struct sha256_ctx {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t  buf[64];
    size_t   n     = 0;
    uint64_t total = 0;

    static uint32_t rotr(uint32_t x, int k) { return (x >> k) | (x << (32 - k)); }

    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g;
            g  = f;
            f  = e;
            e  = d + t1;
            d  = c;
            c  = b;
            b  = a;
            a  = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const uint8_t * p, size_t len) {
        total += len;
        while (len > 0) {
            const size_t k = std::min(len, (size_t) 64 - n);
            std::memcpy(buf + n, p, k);
            n += k;
            p += k;
            len -= k;
            if (n == 64) {
                block(buf);
                n = 0;
            }
        }
    }
    std::string hex() {
        const uint64_t bits = total * 8;
        const uint8_t  one  = 0x80, zero = 0;
        update(&one, 1);
        while (n != 56) {
            update(&zero, 1);
        }
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) {
            len[i] = (uint8_t) (bits >> (56 - 8 * i));
        }
        update(len, 8);
        std::string s;
        for (uint32_t x : h) {
            s += strf("%08x", x);
        }
        return s;
    }
};

}  // namespace

json parse_json(const std::string & text) { return json_parser(text).parse(); }

std::string sha256_hex(const void * data, size_t n) {
    sha256_ctx c;
    c.update((const uint8_t *) data, n);
    return c.hex();
}

uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
}

const std::string & builtin_manifest() {
#if defined(Q4_CHECK_BUILTIN)
    static const std::string s((const char *) q4_check_manifest_data, (size_t) q4_check_manifest_size);
#else
    static const std::string s;
#endif
    return s;
}

const std::string & builtin_template() {
#if defined(Q4_CHECK_BUILTIN)
    static const std::string s((const char *) q4_check_template_data, (size_t) q4_check_template_size);
#else
    static const std::string s;
#endif
    return s;
}

std::vector<std::string> implemented_layout_rules() {
    return std::vector<std::string>(std::begin(k_layout_ids), std::end(k_layout_ids));
}

std::string validate_manifest(const std::string & text) {
    try {
        const auto m = load_manifest(text);
        return validate(*m);
    } catch (const std::exception & e) {
        return e.what();
    }
}

const char * usage() {
    return "usage: maya-qwen4moe --check-file FILE... [--ple FILE] [--headers-only] [--manifest FILE] [--template FILE]\n"
           "\n"
           "Reads only the headers of the files and checks them against the GGUF format of llama.cpp c1ba741d\n"
           "(tools/qwen4/spec_manifest.json, built in): every key the loader reads, every tensor it creates with its\n"
           "shape, the split layout, the allowed tensor types, the vocabulary, the mmproj. FILE is any mix of:\n"
           "  a model's first part        its other parts <prefix>-0000N-of-0000M.gguf are read from next to it\n"
           "  a later part                its model is checked from the first part next to it\n"
           "  the MTP file, an mmproj     each checked as llama.cpp / libmtmd load it\n"
           "  an n-gram table (engram)    its header, and whether it fits the models given with it as their --ple\n"
           "  --ple FILE        give FILE to every model as llama.cpp's --ple (the model's own table part may be absent)\n"
           "  --headers-only    the files are header stubs: the tensor data is not looked for\n"
           "  --manifest FILE   another manifest than the built-in one\n"
           "  --template FILE   compare tokenizer.chat_template with FILE, not the built-in Qwen4-35B-A3B.jinja\n"
           "\n"
           "One line per missing, unknown or mismatched key, tensor or rule, a few lines on each model (its chat\n"
           "template, quant, type mix, VRAM and RAM), then a verdict line.\n"
           "exit status: 0 clean; 1 missing, unknown or mismatched, or refused (the dense Qwen4: plan decision 3);\n"
           "             2 a file cannot be read, or a bad command line\n";
}

int run(const options & opt, std::ostream & out) {
    report rep(out);

    std::string mtext = builtin_manifest();
    if (!opt.manifest_path.empty() && !read_text_file(opt.manifest_path, mtext)) {
        out << "unreadable manifest " << opt.manifest_path << ": cannot read it\n";
        out << "verdict: unreadable (the manifest) spec_ref=" << k_spec_ref << "\n";
        return k_unreadable;
    }
    std::string ttext = builtin_template();
    if (!opt.template_path.empty() && !read_text_file(opt.template_path, ttext)) {
        out << "unreadable template " << opt.template_path << ": cannot read it\n";
        out << "verdict: unreadable (the template) spec_ref=" << k_spec_ref << "\n";
        return k_unreadable;
    }
    std::unique_ptr<manifest> m;
    std::string               merr;
    if (mtext.empty()) {
        merr = "this build has no manifest built in; give one with --manifest";
    } else {
        try {
            m    = load_manifest(mtext);
            merr = validate(*m);
        } catch (const std::exception & e) {
            merr = e.what();
        }
    }
    if (merr.empty() && m->spec_ref != k_spec_ref) {
        merr = "it describes " + m->spec_ref + ", this build checks against " + k_spec_ref;
    }
    if (merr.empty() && opt.template_path.empty() && sha256_hex(ttext.data(), ttext.size()) != m->template_sha256) {
        merr = "the built-in template is not the manifest's " + m->template_path;
    }
    if (!merr.empty()) {
        out << "unreadable manifest: " << merr << "\n";
        out << "verdict: unreadable (the manifest) spec_ref=" << k_spec_ref << "\n";
        return k_unreadable;
    }
    if (opt.files.empty()) {
        out << "verdict: unreadable (no file given) spec_ref=" << k_spec_ref << "\n";
        return k_unreadable;
    }

    checker    ck{*m, rep, opt, ttext};
    head_cache cache;

    std::vector<const gguf_head *> extras;
    for (const std::string & p : opt.ple) {
        const gguf_head * h = cache.get(p);
        if (!h->readable) {
            rep.finding("unreadable", "file " + p, h->why, "", "");
            continue;
        }
        extras.push_back(h);
    }

    // sort the files: models (by their first part), mmproj files, tables on their own
    std::vector<std::string> model_paths, mmproj_paths, table_paths;
    std::set<std::string>    seen;
    auto                     add_once = [&](std::vector<std::string> & v, const std::string & p) {
        if (seen.insert(canon(p)).second) {
            v.push_back(p);
        }
    };
    for (const std::string & p : opt.files) {
        const gguf_head * h = cache.get(p);
        if (!h->readable) {
            if (seen.insert(canon(p)).second) {
                rep.finding("unreadable", "file " + p, h->why, "", "");
            }
            continue;
        }
        if (is_mmproj(*h)) {
            add_once(mmproj_paths, p);
            continue;
        }
        int64_t count = 0, no = 0;
        if (h->get_u16("split.count", count) && count > 1 && h->get_u16("split.no", no) && no > 0) {
            const std::string prefix = split_prefix(p, no, count);
            const std::string first  = prefix.empty() ? std::string() : split_path(prefix, 0, count);
            if (!first.empty() && file_exists(first)) {
                add_once(model_paths, first);
                continue;
            }
            if (!h->ple_only()) {
                rep.finding("mismatched", "file " + p,
                            strf("part %lld of %lld, and its first part%s is not there: a split model is opened at its "
                                 "first part", (long long) no + 1, (long long) count,
                                 first.empty() ? "" : (" " + base_name(first)).c_str()),
                            "", ck.src_of("split.first"));
                continue;
            }
        }
        if (h->ple_only()) {
            add_once(table_paths, p);
            continue;
        }
        add_once(model_paths, p);
    }

    std::vector<model_t>                          models;
    std::vector<std::pair<std::string, int64_t>>  n_embd_of;
    models.reserve(model_paths.size());
    for (const std::string & p : model_paths) {
        model_t M;
        M.main = cache.get(p);
        if (!M.main->readable) {
            rep.finding("unreadable", "file " + p, M.main->why, "", "");
            continue;
        }
        assemble(M, cache, opt.files, extras);
        models.push_back(std::move(M));
    }
    for (model_t & M : models) {
        ck.model(M, n_embd_of);
    }
    for (const std::string & p : mmproj_paths) {
        ck.mmproj(*cache.get(p), n_embd_of);
    }
    for (const std::string & p : table_paths) {
        ck.table(*cache.get(p), models);
    }

    size_t n_models = 0;
    for (const model_t & M : models) {
        n_models += !M.refused;
    }
    const std::string what = strf("%zu model%s, %zu mmproj, %zu table%s", n_models, n_models == 1 ? "" : "s",
                                  mmproj_paths.size(), table_paths.size(), table_paths.size() == 1 ? "" : "s");
    const std::string counts = strf("%d missing, %d unknown, %d mismatched", rep.n_missing, rep.n_unknown,
                                    rep.n_mismatched);
    const std::string tail = (opt.headers_only ? "; headers only, the tensor data not looked for" : "") +
                             std::string(ck.template_differs ? "; the chat template differs (the owner decides)" : "") +
                             "; spec_ref=" + k_spec_ref;
    if (rep.n_unreadable) {
        rep.line(strf("verdict: unreadable - %d file%s cannot be read; ", rep.n_unreadable, rep.n_unreadable == 1 ? "" : "s") +
                 counts + " in " + what + tail);
        return k_unreadable;
    }
    if (rep.n_missing + rep.n_unknown + rep.n_mismatched) {
        rep.line("verdict: mismatch - " + counts + " in " + what + tail);
        return k_mismatch;
    }
    if (rep.n_refused) {
        rep.line(strf("verdict: refused - %d file%s refused; ", rep.n_refused, rep.n_refused == 1 ? "" : "s") + what + tail);
        return k_mismatch;
    }
    rep.line("verdict: clean - " + what + " in the " + std::string(k_spec_ref) + " format" + tail);
    return k_clean;
}

int main_check_file(const std::vector<std::string> & args, std::ostream & out, std::ostream & err) {
    options opt;
    bool    seen_flag = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & a     = args[i];
        auto                value = [&](std::string & v) -> bool {
            if (i + 1 >= args.size()) {
                return false;
            }
            v = args[++i];
            return true;
        };
        std::string v;
        if (a == "--check-file") {
            seen_flag = true;
        } else if (a == "--help" || a == "-h") {
            out << usage();
            return k_clean;
        } else if (a == "--headers-only") {
            opt.headers_only = true;
        } else if (a == "--ple" || a == "--shard") {
            if (!value(v)) {
                err << "maya-qwen4moe: error: " << a << " needs a file\n" << usage();
                return k_unreadable;
            }
            size_t p = 0;
            while (p <= v.size()) {
                const size_t q = std::min(v.find(',', p), v.size());
                if (q > p) {
                    opt.ple.push_back(v.substr(p, q - p));
                }
                p = q + 1;
            }
        } else if (a == "--manifest" || a == "--template") {
            if (!value(v)) {
                err << "maya-qwen4moe: error: " << a << " needs a file\n" << usage();
                return k_unreadable;
            }
            (a == "--manifest" ? opt.manifest_path : opt.template_path) = v;
        } else if (a.size() > 1 && a[0] == '-' && a != "-") {
            err << "maya-qwen4moe: error: --check-file does not take " << a << "\n" << usage();
            return k_unreadable;
        } else {
            opt.files.push_back(a);
        }
    }
    if (!seen_flag || opt.files.empty()) {
        err << "maya-qwen4moe: error: --check-file needs at least one file\n" << usage();
        return k_unreadable;
    }
    return run(opt, out);
}

int main_check_file(int argc, char ** argv) {
    std::vector<std::string> args;
#if defined(_WIN32)
    int        n  = 0;
    LPWSTR *   wv = CommandLineToArgvW(GetCommandLineW(), &n);
    if (wv != nullptr) {
        for (int i = 1; i < n; ++i) {
            args.push_back(narrow(wv[i]));
        }
        LocalFree(wv);
    }
    if (args.empty()) {
        for (int i = 1; i < argc; ++i) {
            args.push_back(argv[i]);
        }
    }
#else
    for (int i = 1; i < argc; ++i) {
        args.push_back(argv[i]);
    }
#endif
    std::ostringstream os;
    const int          rc = main_check_file(args, os, std::cerr);
    std::cout << os.str();
    std::cout.flush();
    return rc;
}

}  // namespace check
}  // namespace q4
