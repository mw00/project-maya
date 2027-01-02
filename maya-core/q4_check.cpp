// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// maya-core --check-file (plan step 8.0): a GGUF file set against tools/qwen4/spec_manifest.json. q4_check.h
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

#include "src/exec/program.h"
#include "q4_check.h"

#include "q4_gguf.h"
#include "q4_mmproj.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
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
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// the manifest, as cmake/maya-core.cmake writes them into the build tree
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
    std::string              path, sha256, sig;
    std::vector<std::string> sha256_all;
    std::string              revision;
    std::string              role = "model";
    std::string              group_id;
    std::string              release_choice_id;
    std::vector<std::string> shared_choices;
    bool                     shared   = false;
    bool                     optional = false;
    std::vector<std::string> required_companions;
    uint32_t                 shard_ordinal = 0;
    uint32_t                 shard_count   = 0;
    uint64_t                 size    = 0;
    int64_t                  tensors = 0;

    bool matches_sha256(const std::string & hex) const {
        std::string want_low;
        if (!is_valid_sha256_hex(hex, &want_low)) return false;
        for (const std::string & cand : sha256_all) {
            std::string cand_low;
            if (is_valid_sha256_hex(cand, &cand_low) && cand_low == want_low) {
                return true;
            }
        }
        return false;
    }
};

struct manifest {
    std::string spec_ref, spec_commit, arch, projector, repo, revision, model_id;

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
    if (jstr(j, "format") != std::string("maya-") + q4::legacy_module_id() + " spec manifest" || !j.at("version").is_int() || j.at("version").i != 1) {
        throw std::runtime_error(std::string("not a maya-") + q4::legacy_module_id() + " spec manifest of version 1");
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
    if (const json * jmid = kf.find("model_id"); jmid && jmid->kind == json::str_v && !jmid->s.empty()) {
        m->model_id = jmid->s;
    } else if (const json * jmid2 = j.find("model_id"); jmid2 && jmid2->kind == json::str_v && !jmid2->s.empty()) {
        m->model_id = jmid2->s;
    }
    std::unordered_set<std::string> seen_kf_fold;
    for (const json & f : kf.at("files").a) {
        known_file_t k;
        const std::string raw_path = jstr(f, "path");
        std::string norm_path, path_err;
        if (!normalize_relative_path(raw_path, norm_path, &path_err)) {
            throw std::runtime_error("manifest: invalid known_files path '" + raw_path + "': " + path_err);
        }
        std::string folded = norm_path;
        for (char & ch : folded) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (!seen_kf_fold.insert(folded).second) {
            throw std::runtime_error("manifest: duplicate or case-colliding known_files path '" + norm_path + "'");
        }
        k.path = norm_path;
        const json & jsha = f.at("sha256");
        if (jsha.kind == json::str_v) {
            if (!jsha.s.empty()) {
                std::string low;
                if (!is_valid_sha256_hex(jsha.s, &low)) {
                    throw std::runtime_error("manifest: invalid sha256 for '" + norm_path + "'");
                }
                k.sha256 = low;
                k.sha256_all.push_back(low);
            }
        } else if (jsha.kind == json::arr_v) {
            for (const json & item : jsha.a) {
                if (item.kind == json::str_v && !item.s.empty()) {
                    std::string low;
                    if (!is_valid_sha256_hex(item.s, &low)) {
                        throw std::runtime_error("manifest: invalid sha256 array entry for '" + norm_path + "'");
                    }
                    k.sha256_all.push_back(low);
                }
            }
            if (!k.sha256_all.empty()) {
                k.sha256 = k.sha256_all[0];
            }
        }
        if (const json * jrev = f.find("revision"); jrev && jrev->kind == json::str_v && !jrev->s.empty()) {
            k.revision = jrev->s;
        } else {
            k.revision = m->revision;
        }
        if (const json * jrole = f.find("role"); jrole && jrole->kind == json::str_v && !jrole->s.empty()) {
            k.role = jrole->s;
        } else {
            std::string bn = base_name(norm_path);
            for (char & ch : bn) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (starts_with(bn, "mmproj")) k.role = "mmproj";
            else if (starts_with(bn, "mtp-") || bn == "mtp.gguf") k.role = "mtp";
            else if (starts_with(bn, "no-ple-") || bn.find("-no-ple-") != std::string::npos || ends_with(bn, "-no-ple.gguf")) k.role = "model";
            else if (starts_with(bn, "ple-") || bn.find("engram") != std::string::npos) k.role = "ple";
            else k.role = "model";
        }
        if (const json * jgrp = f.find("group_id"); jgrp && jgrp->kind == json::str_v && !jgrp->s.empty()) {
            k.group_id = jgrp->s;
        }
        if (const json * jchoice = f.find("release_choice_id"); jchoice && jchoice->kind == json::str_v && !jchoice->s.empty()) {
            k.release_choice_id = jchoice->s;
        } else if (const json * jchoice2 = f.find("choice"); jchoice2 && jchoice2->kind == json::str_v && !jchoice2->s.empty()) {
            k.release_choice_id = jchoice2->s;
        }
        if (const json * jsh = f.find("shared"); jsh && jsh->kind == json::bool_v) {
            k.shared = jsh->b;
        }
        if (const json * jopt = f.find("optional"); jopt && jopt->kind == json::bool_v) {
            k.optional = jopt->b;
        } else if (const json * jreqf = f.find("required"); jreqf && jreqf->kind == json::bool_v && !jreqf->b) {
            k.optional = true;
        }
        if (const json * jshc = f.find("shared_choices"); jshc && jshc->kind == json::arr_v) {
            for (const json & item : jshc->a) {
                if (item.kind == json::str_v && !item.s.empty()) {
                    k.shared_choices.push_back(item.s);
                }
            }
        }
        if (const json * jreq = f.find("required_companions"); jreq && jreq->kind == json::arr_v) {
            for (const json & item : jreq->a) {
                if (item.kind == json::str_v && !item.s.empty()) {
                    k.required_companions.push_back(item.s);
                }
            }
        }
        if (is_malformed_split_filename(norm_path)) {
            throw std::runtime_error("manifest: malformed split shard filename '" + norm_path + "'");
        }
        std::string gpref;
        uint32_t ord = 0, cnt = 0;
        if (parse_shard_filename(norm_path, gpref, ord, cnt)) {
            k.shard_ordinal = ord;
            k.shard_count   = cnt;
        }
        if (const json * jord = f.find("shard_ordinal")) {
            if (!jord->is_int() || jord->i < 0 || jord->i > 65535) {
                throw std::runtime_error("manifest: invalid shard_ordinal for '" + norm_path + "' (must be 0..65535)");
            }
            if (jord->i > 0) k.shard_ordinal = static_cast<uint32_t>(jord->i);
        }
        if (const json * jcnt = f.find("shard_count")) {
            if (!jcnt->is_int() || jcnt->i < 0 || jcnt->i > 65535) {
                throw std::runtime_error("manifest: invalid shard_count for '" + norm_path + "' (must be 0..65535)");
            }
            if (jcnt->i > 0) k.shard_count = static_cast<uint32_t>(jcnt->i);
        }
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

    // Header-signature lookup for informational quant identification ONLY.
    // Never use types_fnv1a64 / known_as for file integrity verification (use H3 verify_rooted_shard_set).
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
        if (opt.template_path.empty()) {
            template_differs = t->s.size() != static_cast<size_t>(m.template_bytes) ||
                               sha256_hex(t->s.data(), t->s.size()) != m.template_sha256;
            rep.note(strf("template: %s %s (%zu bytes)", template_differs ? "DIFFERS from" : "the same as",
                          base_name(m.template_path).c_str(), t->s.size()));
            return;
        }
        if (t->s == tmpl) {
            rep.note(strf("template: the same as %s (%zu bytes)", base_name(opt.template_path).c_str(), tmpl.size()));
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
        rep.note(strf("template: DIFFERS from %s (%zu bytes in the file, %zu in the comparison template) from line %zu: the file "
                      "has \"%s\", comparison \"%s\"; the owner decides which one the server renders",
                      base_name(opt.template_path).c_str(), t->s.size(), tmpl.size(), line,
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
                            ", Qwen4ForCausalLM); maya-core runs the Qwen4 MoE models only (plan decision 3)",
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
                     ", not Qwen4's 'qwen4': maya-core runs the file as Qwen4 only on another signal (the chat "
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

std::atomic<uint64_t> & verified_hash_bytes_counter() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter;
}

std::atomic<uint64_t> & verified_snapshot_copy_bytes_counter() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter;
}

std::atomic<uint64_t> & verified_snapshot_hash_bytes_counter() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter;
}

uint64_t verified_hash_bytes_total() noexcept {
    return verified_hash_bytes_counter().load(std::memory_order_relaxed);
}

void reset_verified_hash_bytes_total() noexcept {
    verified_hash_bytes_counter().store(0u, std::memory_order_relaxed);
}

uint64_t verified_snapshot_copy_bytes_total() noexcept {
    return verified_snapshot_copy_bytes_counter().load(std::memory_order_relaxed);
}

uint64_t verified_snapshot_hash_bytes_total() noexcept {
    return verified_snapshot_hash_bytes_counter().load(std::memory_order_relaxed);
}

void add_verified_snapshot_copy_bytes(uint64_t n) noexcept {
    verified_snapshot_copy_bytes_counter().fetch_add(n, std::memory_order_relaxed);
}

void add_verified_snapshot_hash_bytes(uint64_t n) noexcept {
    verified_snapshot_hash_bytes_counter().fetch_add(n, std::memory_order_relaxed);
}

void reset_verified_io_counters() noexcept {
    verified_hash_bytes_counter().store(0u, std::memory_order_relaxed);
    verified_snapshot_copy_bytes_counter().store(0u, std::memory_order_relaxed);
    verified_snapshot_hash_bytes_counter().store(0u, std::memory_order_relaxed);
}

bool validate_canonical_bound_model_id(const std::string & bound_id,
                                       const std::string & expected_canonical_id,
                                       std::string & err_out) {
    err_out.clear();
    if (bound_id.empty()) return true;
    if (bound_id != expected_canonical_id) {
        err_out = "verified model_id '" + bound_id + "' does not match canonical model id '" +
                  expected_canonical_id + "'";
        return false;
    }
    return true;
}

bool read_verified_handle_range(const verified_os_handle & handle,
                                uint64_t file_size,
                                uint64_t offset,
                                uint64_t length,
                                std::vector<uint8_t> & out,
                                std::string & err_out) {
    out.clear();
    err_out.clear();
    if (!handle.valid()) {
        err_out = "verified handle is invalid";
        return false;
    }
    if (offset > file_size || length > file_size - offset) {
        err_out = "requested byte range exceeds verified file size";
        return false;
    }
    if (length == 0u) return true;
    out.resize(static_cast<size_t>(length));
    uint64_t done = 0;
#if defined(_WIN32)
    std::lock_guard<std::mutex> lk(handle.io_mutex());
    HANDLE h = reinterpret_cast<HANDLE>(handle.native_handle());
    LARGE_INTEGER zero{}, cur{}, pos{};
    if (!SetFilePointerEx(h, zero, &cur, FILE_CURRENT)) {
        out.clear();
        err_out = "SetFilePointerEx query failed on verified handle";
        return false;
    }
    pos.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(h, pos, nullptr, FILE_BEGIN)) {
        out.clear();
        err_out = "SetFilePointerEx seek failed on verified handle";
        return false;
    }
    while (done < length) {
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(length - done, 1u << 20));
        DWORD got = 0;
        if (!ReadFile(h, out.data() + static_cast<size_t>(done), chunk, &got, nullptr) || got == 0) {
            (void)SetFilePointerEx(h, cur, nullptr, FILE_BEGIN);
            out.clear();
            err_out = "ReadFile failed on verified handle";
            return false;
        }
        done += static_cast<uint64_t>(got);
    }
    (void)SetFilePointerEx(h, cur, nullptr, FILE_BEGIN);
#else
    const int fd = static_cast<int>(handle.native_handle());
    while (done < length) {
        const ssize_t got = ::pread(fd, out.data() + static_cast<size_t>(done),
                                    static_cast<size_t>(length - done),
                                    static_cast<off_t>(offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            out.clear();
            err_out = std::string("pread failed on verified handle: ") + std::strerror(errno);
            return false;
        }
        if (got == 0) {
            out.clear();
            err_out = "short pread on verified handle";
            return false;
        }
        done += static_cast<uint64_t>(got);
    }
#endif
    return true;
}

bool verified_member_has_magic(const verified_shard_member & mem, const char magic[4], std::string & err_out) {
    err_out.clear();
    if (!mem.handle || !mem.handle->valid()) {
        err_out = "verified member has no valid pinned handle: " + mem.rel_path;
        return false;
    }
    unsigned char hdr[4] = {};
#if defined(_WIN32)
    std::lock_guard<std::mutex> lk(mem.handle->io_mutex());
    HANDLE h = reinterpret_cast<HANDLE>(mem.handle->native_handle());
    LARGE_INTEGER zero{}, cur{};
    if (!SetFilePointerEx(h, zero, &cur, FILE_CURRENT)) {
        err_out = "SetFilePointerEx query failed on verified member: " + mem.rel_path;
        return false;
    }
    if (!SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
        err_out = "SetFilePointerEx rewind failed on verified member: " + mem.rel_path;
        return false;
    }
    DWORD got = 0;
    const BOOL ok = ReadFile(h, hdr, 4u, &got, nullptr);
    (void)SetFilePointerEx(h, cur, nullptr, FILE_BEGIN);
    if (!ok) {
        err_out = "ReadFile failed reading magic from verified member: " + mem.rel_path;
        return false;
    }
    if (got < 4u) {
        if (mem.size >= 4u) {
            err_out = "unexpected EOF reading magic from verified member: " + mem.rel_path;
        }
        return false;
    }
#else
    const int fd = static_cast<int>(mem.handle->native_handle());
    size_t have = 0;
    while (have < 4u) {
        const ssize_t got = ::pread(fd, hdr + have, 4u - have, static_cast<off_t>(have));
        if (got < 0) {
            if (errno == EINTR) continue;
            err_out = "pread failed on verified member: " + mem.rel_path;
            return false;
        }
        if (got == 0) {
            if (mem.size >= 4u) {
                err_out = "unexpected EOF reading magic from verified member: " + mem.rel_path;
            }
            return false;
        }
        have += static_cast<size_t>(got);
    }
#endif
    return std::memcmp(hdr, magic, 4u) == 0;
}

bool verified_member_has_gguf_magic(const verified_shard_member & mem, std::string & err_out) {
    return verified_member_has_magic(mem, "GGUF", err_out);
}

bool verified_member_has_fitq_magic(const verified_shard_member & mem, std::string & err_out) {
    return verified_member_has_magic(mem, "FITQ", err_out);
}

bool read_verified_member_bytes(const verified_shard_member & mem,
                                std::string & out,
                                std::string & err_out,
                                size_t max_bytes) {
    out.clear();
    err_out.clear();
    if (!mem.handle || !mem.handle->valid()) {
        err_out = "verified member has no valid pinned handle: " + mem.rel_path;
        return false;
    }
    if (mem.size > max_bytes) {
        err_out = "verified member exceeds read limit (" + std::to_string(mem.size) + " > " +
                  std::to_string(max_bytes) + "): " + mem.rel_path;
        return false;
    }
    std::vector<uint8_t> tmp;
    if (!read_verified_handle_range(*mem.handle, mem.size, 0u, mem.size, tmp, err_out)) {
        err_out += ": " + mem.rel_path;
        return false;
    }
    out.assign(reinterpret_cast<const char *>(tmp.data()), tmp.size());
    return true;
}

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

// =================================================================================================================
// Phase 5B H3: Path-bound shard SHA-256 and rooted stable-handle verification
// =================================================================================================================

namespace {

std::string path_u8(const std::filesystem::path & p) {
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

std::string fold_ascii_lower(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool is_windows_reserved_segment(const std::string & seg) {
    const size_t dot = seg.find('.');
    const std::string stem = fold_ascii_lower(dot == std::string::npos ? seg : seg.substr(0, dot));
    if (stem == "con" || stem == "prn" || stem == "aux" || stem == "nul") return true;
    if (stem.size() == 4 && (stem.compare(0, 3, "com") == 0 || stem.compare(0, 3, "lpt") == 0) &&
        stem[3] >= '1' && stem[3] <= '9') {
        return true;
    }
    return false;
}

std::vector<std::string> split_norm_segments(const std::string & norm) {
    std::vector<std::string> segs;
    size_t pos = 0;
    while (pos < norm.size()) {
        const size_t slash = norm.find('/', pos);
        if (slash == std::string::npos) {
            segs.push_back(norm.substr(pos));
            break;
        }
        segs.push_back(norm.substr(pos, slash - pos));
        pos = slash + 1;
    }
    return segs;
}

#if defined(_WIN32)
struct q4_unicode_string {
    USHORT Length;
    USHORT MaximumLength;
    PWSTR  Buffer;
};
struct q4_object_attributes {
    ULONG               Length;
    HANDLE              RootDirectory;
    q4_unicode_string * ObjectName;
    ULONG               Attributes;
    PVOID               SecurityDescriptor;
    PVOID               SecurityQualityOfService;
};
struct q4_io_status_block {
    union {
        LONG  Status;
        PVOID Pointer;
    };
    ULONG_PTR Information;
};
using q4_nt_create_file_fn = LONG(NTAPI *)(PHANDLE, ACCESS_MASK, q4_object_attributes *, q4_io_status_block *,
                                           PLARGE_INTEGER, ULONG, ULONG, ULONG, ULONG, PVOID, ULONG);

q4_nt_create_file_fn resolve_nt_create_file() noexcept {
    static const q4_nt_create_file_fn fn = []() -> q4_nt_create_file_fn {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        if (!ntdll) return nullptr;
        FARPROC p = GetProcAddress(ntdll, "NtCreateFile");
        q4_nt_create_file_fn out = nullptr;
        if (p) std::memcpy(&out, &p, sizeof(out));
        return out;
    }();
    return fn;
}

HANDLE win_open_relative_nt(HANDLE parent_dir, const std::wstring & name, bool want_dir,
                            DWORD desired_access, DWORD share_access, std::string & err,
                            const std::string & label) {
    const auto nt_create = resolve_nt_create_file();
    if (!nt_create || name.empty() || name.size() > 32760u) return INVALID_HANDLE_VALUE;
    q4_unicode_string us{};
    us.Length        = static_cast<USHORT>(name.size() * sizeof(wchar_t));
    us.MaximumLength = static_cast<USHORT>(us.Length + sizeof(wchar_t));
    us.Buffer        = const_cast<PWSTR>(name.c_str());

    q4_object_attributes oa{};
    oa.Length        = sizeof(oa);
    oa.RootDirectory = parent_dir;
    oa.ObjectName    = &us;
    oa.Attributes    = 0x00000040u;  // OBJ_CASE_INSENSITIVE

    q4_io_status_block iosb{};
    // FILE_OPEN = 1, FILE_DIRECTORY_FILE = 0x1, FILE_SYNCHRONOUS_IO_NONALERT = 0x20,
    // FILE_NON_DIRECTORY_FILE = 0x40, FILE_OPEN_REPARSE_POINT = 0x200000
    const ULONG opts = 0x00200000u | 0x00000020u | (want_dir ? 0x00000001u : 0x00000040u);
    HANDLE h = INVALID_HANDLE_VALUE;
    const LONG st = nt_create(&h, desired_access | SYNCHRONIZE, &oa, &iosb, nullptr, 0u, share_access, 1u, opts,
                              nullptr, 0u);
    if (st < 0 || !h || h == INVALID_HANDLE_VALUE) {
        err = want_dir ? ("cannot open non-reparse directory component for: " + label)
                       : ("cannot open non-reparse file via rooted handle: " + label);
        return INVALID_HANDLE_VALUE;
    }
    BY_HANDLE_FILE_INFORMATION bfi{};
    if (!GetFileInformationByHandle(h, &bfi) || (bfi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
        (want_dir ? ((bfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0)
                  : ((bfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0))) {
        CloseHandle(h);
        err = "refusing reparse point or wrong file type: " + label;
        return INVALID_HANDLE_VALUE;
    }
    return h;
}

bool win_has_reparse_point_in_ancestry(const std::filesystem::path & abs_p, std::string & err) {
    std::filesystem::path cur;
    for (const auto & part : abs_p) {
        cur /= part;
        if (cur == abs_p.root_path() || cur == abs_p.root_name()) continue;
        const DWORD attrs = GetFileAttributesW(cur.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES) {
            err = "path component does not exist: " + path_u8(cur);
            return true;
        }
        if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            err = "refusing symlink or junction reparse point: " + path_u8(cur);
            return true;
        }
    }
    return false;
}

file_identity win_identity_from_handle(HANDLE h) {
    file_identity id;
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(h, &info)) return id;
    id.valid      = true;
    id.dev_or_vol = static_cast<uint64_t>(info.dwVolumeSerialNumber);
    id.ino_or_idx = (static_cast<uint64_t>(info.nFileIndexHigh) << 32) | static_cast<uint64_t>(info.nFileIndexLow);
    id.size       = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | static_cast<uint64_t>(info.nFileSizeLow);
    const uint64_t ft = (static_cast<uint64_t>(info.ftLastWriteTime.dwHighDateTime) << 32) |
                        static_cast<uint64_t>(info.ftLastWriteTime.dwLowDateTime);
    id.mtime_ns = static_cast<int64_t>(ft);
    return id;
}

HANDLE open_rooted_dir_win(const std::filesystem::path & abs_root, file_identity & out_id, std::string & err) {
    if (win_has_reparse_point_in_ancestry(abs_root, err)) return INVALID_HANDLE_VALUE;
    // P1-03: Component-by-component handle-relative anchoring via NtCreateFile from drive root.
    // Fail closed if NtCreateFile is unavailable or root is not a local drive-rooted path
    // (ZERO silent unsafe pathname fallback!).
    const std::wstring root_w = abs_root.root_path().wstring();
    if (!resolve_nt_create_file() || root_w.size() < 3 || root_w[1] != L':' ||
        (root_w[2] != L'\\' && root_w[2] != L'/')) {
        err = "handle-relative Windows verification requires NtCreateFile on a local drive-rooted path: " +
              path_u8(abs_root);
        return INVALID_HANDLE_VALUE;
    }
    HANDLE cur = CreateFileW(root_w.c_str(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                             FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (cur == INVALID_HANDLE_VALUE) {
        err = "cannot open drive root handle for model_root: " + path_u8(abs_root);
        return INVALID_HANDLE_VALUE;
    }
    bool ok = true;
    std::filesystem::path rel = abs_root.relative_path();
    for (const auto & part : rel) {
        const std::wstring seg = part.wstring();
        if (seg.empty() || seg == L".") continue;
        HANDLE next = win_open_relative_nt(cur, seg, true,
                                           FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                                           err, path_u8(abs_root));
        CloseHandle(cur);
        cur = next;
        if (cur == INVALID_HANDLE_VALUE) {
            ok = false;
            break;
        }
    }
    if (ok && cur != INVALID_HANDLE_VALUE) {
        out_id = win_identity_from_handle(cur);
        if (out_id.valid) return cur;
        CloseHandle(cur);
    }
    if (err.empty()) {
        err = "cannot anchor model_root directory handle: " + path_u8(abs_root);
    }
    return INVALID_HANDLE_VALUE;
}

bool open_rooted_verify_win(HANDLE root_h,
                            const std::filesystem::path & /*abs_root*/,
                            const std::string & norm_rel,
                            bool compute_hash,
                            file_identity & out_id,
                            std::string & out_sha,
                            HANDLE * out_keep_handle,
                            std::string & err) {
    if (out_keep_handle) *out_keep_handle = INVALID_HANDLE_VALUE;
    const auto segs = split_norm_segments(norm_rel);
    if (segs.empty()) {
        err = "empty relative path";
        return false;
    }
    // P1-03: Strict handle-relative open via NtCreateFile ONLY (zero pathname fallback).
    if (!resolve_nt_create_file() || root_h == INVALID_HANDLE_VALUE) {
        err = "handle-relative Windows file verification unavailable for: " + norm_rel;
        return false;
    }
    HANDLE cur_dir = root_h;
    HANDLE owned_dir = INVALID_HANDLE_VALUE;
    for (size_t i = 0; i + 1 < segs.size(); ++i) {
        const std::wstring wseg = std::filesystem::u8path(segs[i]).wstring();
        HANDLE next = win_open_relative_nt(cur_dir, wseg, true,
                                           FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                                           err, norm_rel);
        if (owned_dir != INVALID_HANDLE_VALUE) CloseHandle(owned_dir);
        if (next == INVALID_HANDLE_VALUE) return false;
        owned_dir = next;
        cur_dir = next;
    }
    const std::wstring wleaf = std::filesystem::u8path(segs.back()).wstring();
    // FILE_SHARE_READ ONLY (no FILE_SHARE_DELETE / FILE_SHARE_WRITE) prevents swap/overwrite!
    HANDLE h = win_open_relative_nt(cur_dir, wleaf, false, FILE_GENERIC_READ, FILE_SHARE_READ, err, norm_rel);
    if (owned_dir != INVALID_HANDLE_VALUE) CloseHandle(owned_dir);
    if (h == INVALID_HANDLE_VALUE) return false;
    BY_HANDLE_FILE_INFORMATION bfi{};
    if (!GetFileInformationByHandle(h, &bfi) || (bfi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
        (bfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        (bfi.dwFileAttributes & FILE_ATTRIBUTE_DEVICE) != 0) {
        CloseHandle(h);
        err = "refusing non-regular or reparse-point object: " + norm_rel;
        return false;
    }
    out_id = win_identity_from_handle(h);
    if (!compute_hash) {
        if (out_keep_handle) *out_keep_handle = h;
        else CloseHandle(h);
        return true;
    }
    sha256_ctx sc;
    std::vector<uint8_t> buf(4u * 1024u * 1024u);
    uint64_t total_read = 0;
    for (;;) {
        DWORD got = 0;
        if (!ReadFile(h, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr)) {
            CloseHandle(h);
            err = "read error while hashing shard member: " + norm_rel;
            return false;
        }
        if (got == 0) break;
        sc.update(buf.data(), static_cast<size_t>(got));
        total_read += static_cast<uint64_t>(got);
    }
    q4::check::verified_hash_bytes_counter().fetch_add(total_read, std::memory_order_relaxed);
    const file_identity id2 = win_identity_from_handle(h);
    if (!id2.same_object(out_id) || total_read != out_id.size) {
        CloseHandle(h);
        err = "shard member changed while being verified: " + norm_rel;
        return false;
    }
    LARGE_INTEGER zero{};
    (void)SetFilePointerEx(h, zero, nullptr, FILE_BEGIN);
    out_sha = sc.hex();
    if (out_keep_handle) *out_keep_handle = h;
    else CloseHandle(h);
    return true;
}

bool walk_unexpected_win_handle(HANDLE dir_h,
                                const std::string & rel_prefix,
                                const std::unordered_set<std::string> & expected_rel,
                                std::string & err) {
    if (dir_h == INVALID_HANDLE_VALUE) {
        err = "invalid directory handle while scanning model root";
        return false;
    }
    std::vector<uint8_t> buf(65536u);
    bool first = true;
    for (;;) {
        const FILE_INFO_BY_HANDLE_CLASS cls =
            first ? FileIdBothDirectoryRestartInfo : FileIdBothDirectoryInfo;
        first = false;
        if (!GetFileInformationByHandleEx(dir_h, cls, buf.data(), static_cast<DWORD>(buf.size()))) {
            const DWORD le = GetLastError();
            if (le == ERROR_NO_MORE_FILES) break;
            err = "handle-relative directory enumeration error inside model root '" + rel_prefix +
                  "' (Windows error " + std::to_string(le) + ")";
            return false;
        }
        size_t off = 0;
        for (;;) {
            const auto * info = reinterpret_cast<const FILE_ID_BOTH_DIR_INFO *>(buf.data() + off);
            const size_t wlen = info->FileNameLength / sizeof(WCHAR);
            const std::wstring wname(info->FileName, wlen);
            if (wname != L"." && wname != L"..") {
                const std::string name = narrow(wname.c_str());
                const std::string rel  = rel_prefix.empty() ? name : (rel_prefix + "/" + name);
                if ((info->FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                    err = "refusing symlink or junction inside model root: " + rel;
                    return false;
                }
                if ((info->FileAttributes & FILE_ATTRIBUTE_DEVICE) != 0) {
                    err = "refusing device object inside model root: " + rel;
                    return false;
                }
                if ((info->FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
                    HANDLE sub = win_open_relative_nt(dir_h, wname, true,
                                                      FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                                                      FILE_SHARE_READ | FILE_SHARE_WRITE,
                                                      err, rel);
                    if (sub == INVALID_HANDLE_VALUE) return false;
                    const bool sub_ok = walk_unexpected_win_handle(sub, rel, expected_rel, err);
                    CloseHandle(sub);
                    if (!sub_ok) return false;
                } else {
                    if (!expected_rel.count(rel)) {
                        err = "unexpected file under model root: " + rel;
                        return false;
                    }
                }
            }
            if (info->NextEntryOffset == 0) break;
            off += static_cast<size_t>(info->NextEntryOffset);
        }
    }
    return true;
}

bool walk_unexpected_win(HANDLE root_h,
                         const std::filesystem::path & /*dir*/,
                         const std::string & rel_prefix,
                         const std::unordered_set<std::string> & expected_rel,
                         std::string & err) {
    // P1-03: Strict handle-relative directory enumeration ONLY (zero pathname FindFirstFileW fallback).
    if (!resolve_nt_create_file() || root_h == INVALID_HANDLE_VALUE) {
        err = "handle-relative Windows directory inventory requires NtCreateFile and an anchored root handle";
        return false;
    }
    return walk_unexpected_win_handle(root_h, rel_prefix, expected_rel, err);
}

bool list_regular_files_anchored_win(HANDLE dir_h,
                                     const std::string & rel_prefix,
                                     bool recursive,
                                     std::vector<std::string> & out_files,
                                     std::string & err,
                                     bool ignore_non_regular = false) {
    std::vector<uint8_t> buf(65536u);
    bool first = true;
    for (;;) {
        const FILE_INFO_BY_HANDLE_CLASS cls =
            first ? FileIdBothDirectoryRestartInfo : FileIdBothDirectoryInfo;
        first = false;
        if (!GetFileInformationByHandleEx(dir_h, cls, buf.data(), static_cast<DWORD>(buf.size()))) {
            const DWORD le = GetLastError();
            if (le == ERROR_NO_MORE_FILES) break;
            err = "directory enumeration failed under '" + rel_prefix + "' (Windows error " + std::to_string(le) + ")";
            return false;
        }
        size_t off = 0;
        for (;;) {
            const auto * info = reinterpret_cast<const FILE_ID_BOTH_DIR_INFO *>(buf.data() + off);
            const size_t wlen = info->FileNameLength / sizeof(WCHAR);
            const std::wstring wname(info->FileName, wlen);
            if (wname != L"." && wname != L"..") {
                const std::string name = narrow(wname.c_str());
                const std::string rel  = rel_prefix.empty() ? name : (rel_prefix + "/" + name);
                if ((info->FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                    if (!ignore_non_regular) {
                        err = "refusing symlink or junction inside model directory: " + rel;
                        return false;
                    }
                } else if ((info->FileAttributes & FILE_ATTRIBUTE_DEVICE) != 0) {
                    if (!ignore_non_regular) {
                        err = "refusing device object inside model directory: " + rel;
                        return false;
                    }
                } else if ((info->FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
                    if (recursive) {
                        HANDLE sub = win_open_relative_nt(dir_h, wname, true,
                                                          FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                                                          FILE_SHARE_READ | FILE_SHARE_WRITE,
                                                          err, rel);
                        if (sub == INVALID_HANDLE_VALUE) return false;
                        const bool ok = list_regular_files_anchored_win(sub, rel, true, out_files, err, ignore_non_regular);
                        CloseHandle(sub);
                        if (!ok) return false;
                    }
                } else {
                    out_files.push_back(rel);
                }
            }
            if (info->NextEntryOffset == 0) break;
            off += static_cast<size_t>(info->NextEntryOffset);
        }
    }
    return true;
}

bool list_subdir_regular_files_anchored_win(HANDLE root_h,
                                            const std::string & subdir_rel,
                                            bool recursive,
                                            std::vector<std::string> & out_files,
                                            std::string & err,
                                            bool ignore_non_regular = false) {
    if (subdir_rel.empty()) {
        return list_regular_files_anchored_win(root_h, "", recursive, out_files, err, ignore_non_regular);
    }
    const auto segs = split_norm_segments(subdir_rel);
    HANDLE cur = root_h;
    HANDLE owned = INVALID_HANDLE_VALUE;
    for (const auto & s : segs) {
        const std::wstring ws = std::filesystem::u8path(s).wstring();
        HANDLE next = win_open_relative_nt(cur, ws, true,
                                           FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
                                           FILE_SHARE_READ | FILE_SHARE_WRITE,
                                           err, subdir_rel);
        if (owned != INVALID_HANDLE_VALUE) CloseHandle(owned);
        if (next == INVALID_HANDLE_VALUE) return false;
        owned = next;
        cur = next;
    }
    const bool ok = list_regular_files_anchored_win(cur, subdir_rel, recursive, out_files, err, ignore_non_regular);
    if (owned != INVALID_HANDLE_VALUE) CloseHandle(owned);
    return ok;
}
#else
struct fd_guard {
    int fd = -1;
    ~fd_guard() {
        if (fd >= 0) ::close(fd);
    }
    fd_guard() = default;
    explicit fd_guard(int f) : fd(f) {}
    fd_guard(const fd_guard &) = delete;
    fd_guard & operator=(const fd_guard &) = delete;
    int release() noexcept {
        int out = fd;
        fd = -1;
        return out;
    }
};

file_identity posix_identity_from_stat(const struct stat & st) {
    file_identity id;
    id.valid      = true;
    id.dev_or_vol = static_cast<uint64_t>(st.st_dev);
    id.ino_or_idx = static_cast<uint64_t>(st.st_ino);
    id.size       = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    id.mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                  static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    id.mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                  static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    return id;
}

// Anchors abs_root component-by-component from "/" using openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
// so no intermediate component can be swapped to a symlink between check and open.
int open_rooted_dir_posix(const std::filesystem::path & abs_root, file_identity & out_id, std::string & err) {
    if (!abs_root.is_absolute()) {
        err = "model_root must be absolute: " + path_u8(abs_root);
        return -1;
    }
    fd_guard cur(::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (cur.fd < 0) {
        err = "cannot open filesystem root '/'";
        return -1;
    }
    for (const auto & part : abs_root.relative_path()) {
        const std::string seg = path_u8(part);
        if (seg.empty() || seg == ".") continue;
        if (seg == "..") {
            err = "refusing traversal component '..' in model_root: " + path_u8(abs_root);
            return -1;
        }
        const int next_fd = ::openat(cur.fd, seg.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next_fd < 0) {
            err = (errno == ELOOP) ? ("refusing symlink in model_root path component '" + seg + "'")
                                   : ("cannot open model_root component '" + seg + "' in " + path_u8(abs_root));
            return -1;
        }
        ::close(cur.fd);
        cur.fd = next_fd;
    }
    struct stat st{};
    if (::fstat(cur.fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
        err = "model_root is not a directory: " + path_u8(abs_root);
        return -1;
    }
    out_id = posix_identity_from_stat(st);
    return cur.release();
}

bool open_rooted_verify_posix(int root_fd,
                              const std::string & norm_rel,
                              bool compute_hash,
                              file_identity & out_id,
                              std::string & out_sha,
                              int * out_keep_fd,
                              std::string & err) {
    if (out_keep_fd) *out_keep_fd = -1;
    const auto segs = split_norm_segments(norm_rel);
    if (segs.empty()) {
        err = "empty relative path";
        return false;
    }
    int cur_fd = root_fd;
    fd_guard owned_dir;
    for (size_t i = 0; i + 1 < segs.size(); ++i) {
        const int next_fd = ::openat(cur_fd, segs[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next_fd < 0) {
            err = (errno == ELOOP || errno == ENOTDIR)
                      ? ("refusing symlink or non-directory component for: " + norm_rel)
                      : ("missing directory component for shard member: " + norm_rel);
            return false;
        }
        if (owned_dir.fd >= 0) ::close(owned_dir.fd);
        owned_dir.fd = next_fd;
        cur_fd = next_fd;
    }

    // O_NONBLOCK prevents blocking on a FIFO or special device before fstat checks S_ISREG.
    fd_guard file_fd(::openat(cur_fd, segs.back().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
    if (file_fd.fd < 0) {
        err = (errno == ELOOP) ? ("refusing symlink for shard member: " + norm_rel)
                               : ("missing or unreadable shard member: " + norm_rel);
        return false;
    }
    struct stat st{};
    if (::fstat(file_fd.fd, &st) != 0) {
        err = "fstat failed on shard member: " + norm_rel;
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "refusing non-regular file for shard member: " + norm_rel;
        return false;
    }
    out_id = posix_identity_from_stat(st);
    if (!compute_hash) {
        if (out_keep_fd) *out_keep_fd = file_fd.release();
        return true;
    }

    sha256_ctx sc;
    std::vector<uint8_t> buf(4u * 1024u * 1024u);
    uint64_t total_read = 0;
    for (;;) {
        const ssize_t got = ::read(file_fd.fd, buf.data(), buf.size());
        if (got < 0) {
            if (errno == EINTR) continue;
            err = "read error while hashing shard member: " + norm_rel;
            return false;
        }
        if (got == 0) break;
        sc.update(buf.data(), static_cast<size_t>(got));
        total_read += static_cast<uint64_t>(got);
    }
    q4::check::verified_hash_bytes_counter().fetch_add(total_read, std::memory_order_relaxed);
    struct stat st2{};
    if (::fstat(file_fd.fd, &st2) != 0 || !posix_identity_from_stat(st2).same_object(out_id) ||
        total_read != out_id.size) {
        err = "shard member changed while being verified: " + norm_rel;
        return false;
    }
    (void)::lseek(file_fd.fd, 0, SEEK_SET);
    out_sha = sc.hex();
    if (out_keep_fd) *out_keep_fd = file_fd.release();
    return true;
}

bool walk_unexpected_posix(int dir_fd,
                           const std::string & rel_prefix,
                           const std::unordered_set<std::string> & expected_rel,
                           std::string & err) {
    const int dup_fd = ::dup(dir_fd);
    if (dup_fd < 0) {
        err = "dup failed while scanning model root";
        return false;
    }
    (void)::lseek(dup_fd, 0, SEEK_SET);
    DIR * d = ::fdopendir(dup_fd);
    if (!d) {
        ::close(dup_fd);
        err = "fdopendir failed while scanning model root";
        return false;
    }
    for (;;) {
        errno = 0;
        struct dirent * ent = ::readdir(d);
        if (!ent) {
            if (errno != 0) {
                const int e = errno;
                ::closedir(d);
                err = std::string("directory enumeration error while scanning model root: ") + std::strerror(e);
                return false;
            }
            break;
        }
        const std::string name = ent->d_name;
        if (name == "." || name == "..") continue;
        const std::string rel = rel_prefix.empty() ? name : (rel_prefix + "/" + name);
        struct stat st{};
        if (::fstatat(dir_fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
            ::closedir(d);
            err = "fstatat failed inside model root: " + rel;
            return false;
        }
        if (S_ISLNK(st.st_mode)) {
            ::closedir(d);
            err = "refusing symlink inside model root: " + rel;
            return false;
        }
        if (S_ISDIR(st.st_mode)) {
            fd_guard sub(::openat(dir_fd, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            if (sub.fd < 0) {
                ::closedir(d);
                err = "cannot traverse subdirectory inside model root: " + rel;
                return false;
            }
            if (!walk_unexpected_posix(sub.fd, rel, expected_rel, err)) {
                ::closedir(d);
                return false;
            }
        } else if (S_ISREG(st.st_mode)) {
            if (!expected_rel.count(rel)) {
                ::closedir(d);
                err = "unexpected file under model root: " + rel;
                return false;
            }
        } else {
            ::closedir(d);
            err = "refusing non-regular object inside model root: " + rel;
            return false;
        }
    }
    ::closedir(d);
    return true;
}

bool list_regular_files_anchored_posix(int dir_fd,
                                       const std::string & rel_prefix,
                                       bool recursive,
                                       std::vector<std::string> & out_files,
                                       std::string & err,
                                       bool ignore_non_regular = false) {
    const int dup_fd = ::dup(dir_fd);
    if (dup_fd < 0) {
        err = "dup failed while listing anchored directory";
        return false;
    }
    (void)::lseek(dup_fd, 0, SEEK_SET);
    DIR * d = ::fdopendir(dup_fd);
    if (!d) {
        ::close(dup_fd);
        err = "fdopendir failed while listing anchored directory";
        return false;
    }
    for (;;) {
        errno = 0;
        struct dirent * ent = ::readdir(d);
        if (!ent) {
            if (errno != 0) {
                const int e = errno;
                ::closedir(d);
                err = std::string("readdir error inside model directory: ") + std::strerror(e);
                return false;
            }
            break;
        }
        const std::string name = ent->d_name;
        if (name == "." || name == "..") continue;
        const std::string rel = rel_prefix.empty() ? name : (rel_prefix + "/" + name);
        struct stat st{};
        if (::fstatat(dir_fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
            if (ignore_non_regular) continue;
            ::closedir(d);
            err = "fstatat failed inside model directory: " + rel;
            return false;
        }
        if (S_ISLNK(st.st_mode)) {
            if (ignore_non_regular) continue;
            ::closedir(d);
            err = "refusing symlink inside model directory: " + rel;
            return false;
        }
        if (S_ISDIR(st.st_mode)) {
            if (recursive) {
                fd_guard sub(::openat(dir_fd, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
                if (sub.fd < 0) {
                    if (ignore_non_regular) continue;
                    ::closedir(d);
                    err = "cannot traverse subdirectory inside model directory: " + rel;
                    return false;
                }
                if (!list_regular_files_anchored_posix(sub.fd, rel, true, out_files, err, ignore_non_regular)) {
                    ::closedir(d);
                    return false;
                }
            }
        } else if (S_ISREG(st.st_mode)) {
            out_files.push_back(rel);
        } else {
            if (ignore_non_regular) continue;
            ::closedir(d);
            err = "refusing non-regular object inside model directory: " + rel;
            return false;
        }
    }
    ::closedir(d);
    return true;
}

bool list_subdir_regular_files_anchored_posix(int root_fd,
                                              const std::string & subdir_rel,
                                              bool recursive,
                                              std::vector<std::string> & out_files,
                                              std::string & err,
                                              bool ignore_non_regular = false) {
    if (subdir_rel.empty()) {
        return list_regular_files_anchored_posix(root_fd, "", recursive, out_files, err, ignore_non_regular);
    }
    const auto segs = split_norm_segments(subdir_rel);
    int cur_fd = root_fd;
    fd_guard owned;
    for (const auto & s : segs) {
        const int next_fd = ::openat(cur_fd, s.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next_fd < 0) {
            err = (errno == ELOOP || errno == ENOTDIR)
                      ? ("refusing symlink or non-directory component for: " + subdir_rel)
                      : ("missing subdirectory inside model root: " + subdir_rel);
            return false;
        }
        if (owned.fd >= 0) ::close(owned.fd);
        owned.fd = next_fd;
        cur_fd = next_fd;
    }
    return list_regular_files_anchored_posix(cur_fd, subdir_rel, recursive, out_files, err, ignore_non_regular);
}
#endif

}  // namespace

}  // namespace check

namespace h3 {

const char * proof_kind_name(proof_kind kind) noexcept {
    switch (kind) {
        case proof_kind::approved_release: return "approved-release";
        case proof_kind::approved_file:    return "approved-file";
        case proof_kind::local_unapproved: return "local-unapproved";
        default: return "unverified";
    }
}

struct verified_os_handle_factory {
    static std::shared_ptr<verified_os_handle> wrap(intptr_t raw) {
        auto h = std::make_shared<verified_os_handle>();
        h->handle_ = raw;
        return h;
    }
};

verified_os_handle::~verified_os_handle() {
    if (!valid()) return;
#if defined(_WIN32)
    CloseHandle(reinterpret_cast<HANDLE>(handle_));
    handle_ = -1;
#else
    ::close(static_cast<int>(handle_));
    handle_ = -1;
#endif
}

bool verified_os_handle::valid() const noexcept {
#if defined(_WIN32)
    return handle_ != -1 && handle_ != 0 && reinterpret_cast<HANDLE>(handle_) != INVALID_HANDLE_VALUE;
#else
    return handle_ >= 0;
#endif
}

intptr_t verified_os_handle::duplicate_native_handle() const noexcept {
    if (!valid()) return -1;
#if defined(_WIN32)
    HANDLE dup = INVALID_HANDLE_VALUE;
    if (!DuplicateHandle(GetCurrentProcess(), reinterpret_cast<HANDLE>(handle_),
                         GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS) ||
        dup == INVALID_HANDLE_VALUE) {
        return -1;
    }
    return reinterpret_cast<intptr_t>(dup);
#else
#ifdef F_DUPFD_CLOEXEC
    const int d = ::fcntl(static_cast<int>(handle_), F_DUPFD_CLOEXEC, 0);
#else
    const int d = ::dup(static_cast<int>(handle_));
#endif
    return d >= 0 ? static_cast<intptr_t>(d) : static_cast<intptr_t>(-1);
#endif
}

void verified_shard_set::release_handles() noexcept {
    for (auto & m : members) {
        m.handle.reset();
        m.external_root_handle.reset();
    }
    root_handle.reset();
}

const verified_shard_member * verified_shard_set::find_member(const std::string & rel_path) const noexcept {
    std::string norm;
    if (!q4::check::normalize_relative_path(rel_path, norm)) return nullptr;
    for (const auto & m : members) {
        if (m.rel_path == norm) return &m;
    }
    return nullptr;
}

}  // namespace h3

namespace check {

using h3::verified_os_handle_factory;

bool normalize_relative_path(const std::string & raw, std::string & out_norm, std::string * err) {
    out_norm.clear();
    auto fail = [&](const std::string & why) {
        if (err) *err = why;
        return false;
    };
    if (raw.empty()) return fail("empty relative path");
    for (unsigned char c : raw) {
        if (c == '\0' || c < 0x20 || c == 0x7f) return fail("control or NUL byte in relative path");
    }
    // Reject absolute POSIX, UNC, Windows rooted, or drive-letter paths.
    if (raw[0] == '/' || raw[0] == '\\') return fail("absolute or rooted path is not allowed");
    if (raw.size() >= 2 && std::isalpha(static_cast<unsigned char>(raw[0])) && raw[1] == ':') {
        return fail("Windows drive-prefixed path is not allowed");
    }
    if (raw.find(':') != std::string::npos) return fail("colon / alternate data stream is not allowed");

    std::string norm;
    size_t pos = 0;
    while (pos <= raw.size()) {
        size_t sep = raw.find_first_of("/\\", pos);
        if (sep == std::string::npos) sep = raw.size();
        const std::string seg = raw.substr(pos, sep - pos);
        if (seg.empty()) return fail("empty path segment or trailing slash");
        if (seg == "." || seg == "..") return fail("path traversal segment '.' or '..' is not allowed");
        if (seg.back() == ' ' || seg.back() == '.') return fail("trailing space or dot in path segment");
        if (is_windows_reserved_segment(seg)) return fail("Windows reserved device name in path segment");
        if (!norm.empty()) norm.push_back('/');
        norm += seg;
        if (sep == raw.size()) break;
        pos = sep + 1;
    }
    if (norm.empty()) return fail("empty normalized path");
    out_norm = std::move(norm);
    return true;
}

bool is_valid_sha256_hex(const std::string & hex, std::string * out_lower) {
    if (hex.size() != 64u) return false;
    std::string low(64u, '\0');
    for (size_t i = 0; i < 64u; ++i) {
        const char c = hex[i];
        if (c >= '0' && c <= '9') low[i] = c;
        else if (c >= 'a' && c <= 'f') low[i] = c;
        else if (c >= 'A' && c <= 'F') low[i] = static_cast<char>(c - 'A' + 'a');
        else return false;
    }
    if (out_lower) *out_lower = std::move(low);
    return true;
}

bool parse_shard_filename(const std::string & rel_path, std::string & group_prefix,
                          uint32_t & ordinal, uint32_t & count) {
    group_prefix.clear();
    ordinal = 0;
    count   = 0;
    const std::string low_path = fold_ascii_lower(rel_path);
    size_t ext_len = 0;
    if (ends_with(low_path, ".gguf")) ext_len = 5u;
    else if (ends_with(low_path, ".gguf_file")) ext_len = 10u;
    else return false;

    const std::string ext = rel_path.substr(rel_path.size() - ext_len);
    const size_t stem_len = rel_path.size() - ext_len;
    // Suffix format: -NNNNN-of-MMMMM (15 chars)
    if (stem_len <= 15u) return false;
    const size_t base = stem_len - 15u;
    if (rel_path[base] != '-' || rel_path.compare(base + 6u, 4u, "-of-") != 0) return false;
    uint32_t ord = 0, cnt = 0;
    for (size_t i = 0; i < 5u; ++i) {
        const char c1 = rel_path[base + 1u + i];
        const char c2 = rel_path[base + 10u + i];
        if (c1 < '0' || c1 > '9' || c2 < '0' || c2 > '9') return false;
        ord = ord * 10u + static_cast<uint32_t>(c1 - '0');
        cnt = cnt * 10u + static_cast<uint32_t>(c2 - '0');
    }
    if (ord == 0 || cnt == 0 || ord > cnt || cnt > 65535u) return false;
    group_prefix = rel_path.substr(0, base) + ext;
    ordinal      = ord;
    count        = cnt;
    return true;
}

bool is_malformed_split_filename(const std::string & rel_path) {
    const std::string low_path = fold_ascii_lower(rel_path);
    size_t ext_len = 0;
    if (ends_with(low_path, ".gguf")) ext_len = 5u;
    else if (ends_with(low_path, ".gguf_file")) ext_len = 10u;
    else return false;

    std::string gpref;
    uint32_t ord = 0, cnt = 0;
    if (parse_shard_filename(rel_path, gpref, ord, cnt)) return false;

    const std::string stem = base_name(rel_path.substr(0, rel_path.size() - ext_len));
    std::string low = fold_ascii_lower(stem);
    const size_t of_pos = low.rfind("-of-");
    if (of_pos == std::string::npos || of_pos == 0) return false;
    const size_t dash_before = low.rfind('-', of_pos - 1u);
    if (dash_before == std::string::npos) return false;
    const std::string left  = low.substr(dash_before + 1u, of_pos - dash_before - 1u);
    const std::string right = low.substr(of_pos + 4u);
    if (left.empty() || right.empty()) return true;
    auto has_digit = [](const std::string & s) {
        for (char c : s) {
            if (c >= '0' && c <= '9') return true;
        }
        return false;
    };
    return has_digit(left) || has_digit(right);
}

bool verify_known_sha256(const std::string & relative_path, const std::string & sha256_hex,
                         const std::string & manifest_text, const std::string & expected_revision) {
    std::string norm_rel;
    if (!normalize_relative_path(relative_path, norm_rel)) return false;
    std::string want_sha;
    if (!is_valid_sha256_hex(sha256_hex, &want_sha)) return false;
    try {
        const std::string & src = manifest_text.empty() ? builtin_manifest() : manifest_text;
        if (src.empty()) return false;
        const auto m = load_manifest(src);
        if (!expected_revision.empty() && m->revision != expected_revision) {
            return false;
        }
        // Phase 5B H3: Exact normalized relative-path match ONLY (NO basename fallback).
        for (const known_file_t & k : m->known_files) {
            if (k.path == norm_rel) {
                if (!expected_revision.empty() && !k.revision.empty() && k.revision != expected_revision) {
                    return false;
                }
                return k.matches_sha256(want_sha);
            }
        }
    } catch (...) {
        return false;
    }
    return false;
}

namespace {
std::string canonical_manifest_model_id(const manifest & m) {
    if (!m.model_id.empty()) return fold_ascii_lower(m.model_id);
    const std::string a = fold_ascii_lower(m.arch);
    if (a == "qwen4exp" || a == "qwen4moe" || a == "qwen4_moe") return "qwen4moe";
    if (a == "glm53" || a == "glm5_3" || a == "glm53_flash") return "glm53";
    if (a == "inkling2" || a == "inkling2_loop" || a == "ik2") return "ik2";
    if (a == "deepseek4" || a == "deepseek_v4" || a == "ds4") return "ds4";
    if (a == "hy4" || a == "hunyuan4" || a == "hunyuan_4") return "hy4";
    if (a == "nemochonk") return "nemochonk";
    return a;
}

// P1-02: ONE canonical member-eligibility predicate applied identically across:
//   - evaluate_manifest_release_selection (verification, rebind, complete_release_roster)
//   - build_shard_set_from_manifest (selection validation)
//   - build_release_choice_from_manifest (automatic selection AND explicit companion admission)
// Precedence rule (uniform across labelled AND directory-grouped manifests):
//   1. Non-empty `shared_choices` ALWAYS takes precedence over `shared=true`, label defaults,
//      AND directory-prefix grouping (`A/extra.json` with `shared_choices=["B"]` is restricted to B).
//   2. Labelled manifest: exact `release_choice_id` match; unlabelled primary models are invalid;
//      unlabelled companions require `shared=true` (when `shared_choices` is empty).
//   3. Directory-grouped manifest: members under `<release_choice_id>/` belong to that choice;
//      outside primary models belong to another choice; outside companions are required if
//      `shared=true && !optional`, otherwise optional.
struct companion_share_policy {
    bool valid     = true;
    bool permitted = false;
    bool required  = false;
    std::string error;
};

companion_share_policy evaluate_manifest_member_for_choice(const known_file_t & kf,
                                                           const std::string & norm_kf_path,
                                                           const std::string & release_choice_id,
                                                           bool has_explicit_choice_labels) {
    companion_share_policy pol;
    // Precedence 1: Explicit `shared_choices` list ALWAYS governs before `shared=true`, label, or dir prefix!
    if (!kf.shared_choices.empty()) {
        const bool listed =
            std::find(kf.shared_choices.begin(), kf.shared_choices.end(), release_choice_id) !=
            kf.shared_choices.end();
        if (kf.role == "model") {
            const bool owned_by_choice = has_explicit_choice_labels
                                             ? (kf.release_choice_id == release_choice_id)
                                             : starts_with(norm_kf_path, release_choice_id + "/");
            pol.permitted = listed && owned_by_choice;
            pol.required  = pol.permitted && !kf.optional;
            return pol;
        }
        pol.permitted = listed;
        pol.required  = listed && !kf.optional;
        return pol;
    }
    if (has_explicit_choice_labels) {
        if (kf.release_choice_id == release_choice_id) {
            pol.permitted = true;
            pol.required  = !kf.optional;
            return pol;
        }
        if (!kf.release_choice_id.empty()) {
            pol.permitted = false;
            pol.required  = false;
            return pol;
        }
        if (kf.role == "model") {
            pol.valid = false;
            pol.error = "unlabelled primary model in labelled manifest";
            return pol;
        }
        if (kf.shared) {
            pol.permitted = true;
            pol.required  = !kf.optional;
            return pol;
        }
        pol.valid = false;
        pol.error = "unlabelled non-primary companion lacks shared/shared_choices";
        return pol;
    }
    const std::string choice_prefix = release_choice_id + "/";
    if (starts_with(norm_kf_path, choice_prefix)) {
        pol.permitted = true;
        pol.required  = !kf.optional;
        return pol;
    }
    if (kf.role == "model") {
        pol.permitted = false;
        pol.required  = false;
        return pol;
    }
    if (kf.shared) {
        pol.permitted = true;
        pol.required  = !kf.optional;
        return pol;
    }
    // Shipped directory-grouped manifests allow unflagged outside optional companions (MTP/, engram/, mmproj).
    pol.permitted = true;
    pol.required  = false;
    return pol;
}

// P1-02: ONE canonical evaluator of required paths, optional alternatives, groups, roles,
// and shared membership used by build_release_choice_from_manifest, build_shard_set_from_manifest,
// verify_rooted_shard_set, and rebind_moved_shard_set!
// Exact normalized paths are required for membership; case-folding is used ONLY to detect collisions.
struct release_choice_evaluation {
    bool                            valid_manifest_choice = false;
    bool                            exact_permitted_release = false;
    std::unordered_set<std::string> required_exact;
    std::unordered_set<std::string> permitted_exact;
    std::string                     reason;
};

release_choice_evaluation evaluate_manifest_release_selection(
    const manifest & m,
    const std::string & approved_revision,
    const std::string & model_id,
    const std::string & release_choice_id,
    const std::vector<shard_member_spec> & members) {
    release_choice_evaluation ev;
    if (approved_revision.empty() || release_choice_id.empty() || model_id.empty()) {
        ev.reason = "missing model_id, approved_revision, or release_choice_id";
        return ev;
    }
    if (m.revision != approved_revision) {
        ev.reason = "manifest revision mismatch";
        return ev;
    }
    const std::string manifest_mid = canonical_manifest_model_id(m);
    if (manifest_mid.empty() || model_id != manifest_mid) {
        ev.reason = "manifest model_id mismatch";
        return ev;
    }

    std::unordered_map<std::string, const known_file_t *> by_exact;
    std::unordered_set<std::string> manifest_fold_seen;
    bool has_explicit_choice_labels = false;
    for (const auto & kf : m.known_files) {
        std::string norm_kf;
        if (!normalize_relative_path(kf.path, norm_kf)) {
            ev.reason = "invalid manifest relative path";
            return ev;
        }
        if (!manifest_fold_seen.insert(fold_ascii_lower(norm_kf)).second) {
            ev.reason = "duplicate or case-colliding manifest path '" + norm_kf + "'";
            return ev;
        }
        by_exact[norm_kf] = &kf;
        if (!kf.release_choice_id.empty()) has_explicit_choice_labels = true;
    }

    bool has_primary_required_or_permitted = false;
    std::string effective_choice = release_choice_id;
    if (!has_explicit_choice_labels) {
        if (!normalize_relative_path(release_choice_id, effective_choice) ||
            effective_choice.find('/') != std::string::npos) {
            ev.reason = "invalid directory release_choice_id";
            return ev;
        }
    }
    for (const auto & kf : m.known_files) {
        if (!kf.revision.empty() && kf.revision != approved_revision) continue;
        std::string norm_kf;
        (void)normalize_relative_path(kf.path, norm_kf);
        const auto sp = evaluate_manifest_member_for_choice(
            kf, norm_kf, effective_choice, has_explicit_choice_labels);
        if (!sp.valid) {
            ev.reason = sp.error;
            return ev;
        }
        if (sp.permitted) {
            ev.permitted_exact.insert(norm_kf);
            if (sp.required) ev.required_exact.insert(norm_kf);
            if (kf.role == "model") has_primary_required_or_permitted = true;
        }
    }
    if (!has_primary_required_or_permitted || ev.permitted_exact.empty()) {
        ev.reason = "manifest defines no primary model for release choice";
        return ev;
    }
    ev.valid_manifest_choice = true;

    std::unordered_set<std::string> present_exact;
    std::unordered_set<std::string> present_fold_seen;
    std::set<std::string> present_roles;
    std::set<std::string> required_comp_roles;
    for (const auto & ms : members) {
        std::string norm;
        if (!normalize_relative_path(ms.rel_path, norm)) {
            ev.reason = "invalid member relative path";
            return ev;
        }
        if (!present_fold_seen.insert(fold_ascii_lower(norm)).second) {
            ev.reason = "duplicate or case-colliding member path '" + norm + "'";
            return ev;
        }
        if (!ev.permitted_exact.count(norm)) {
            ev.reason = "member '" + norm + "' is not permitted in release choice '" + release_choice_id + "'";
            return ev;
        }
        const auto kfit = by_exact.find(norm);
        if (kfit == by_exact.end()) {
            ev.reason = "member missing from manifest";
            return ev;
        }
        const known_file_t & kf = *kfit->second;
        if (!ms.has_size || kf.size == 0 || ms.expected_size != kf.size) {
            ev.reason = "member size disagrees with manifest";
            return ev;
        }
        if (ms.role != kf.role || ms.group_id != kf.group_id) {
            ev.reason = "member role or group disagrees with manifest";
            return ev;
        }
        if (kf.shard_ordinal != 0 && ms.shard_ordinal != kf.shard_ordinal) {
            ev.reason = "member shard ordinal disagrees with manifest";
            return ev;
        }
        if (kf.shard_count != 0 && ms.shard_count != kf.shard_count) {
            ev.reason = "member shard count disagrees with manifest";
            return ev;
        }
        if (!kf.release_choice_id.empty() && !ms.release_choice_id.empty() &&
            ms.release_choice_id != kf.release_choice_id) {
            ev.reason = "member release_choice_id disagrees with manifest";
            return ev;
        }
        if (!ms.shared_choices.empty() && ms.shared_choices != kf.shared_choices) {
            ev.reason = "member shared_choices disagrees with manifest";
            return ev;
        }
        if (ms.approved_sha256.empty()) {
            ev.reason = "member has no approved SHA-256";
            return ev;
        }
        for (const std::string & h : ms.approved_sha256) {
            if (!kf.matches_sha256(h)) {
                ev.reason = "member SHA-256 not approved by manifest";
                return ev;
            }
        }
        present_exact.insert(norm);
        present_roles.insert(ms.role);
        for (const auto & cr : kf.required_companions) required_comp_roles.insert(cr);
    }
    if (!present_roles.count("model")) {
        ev.reason = "missing primary model member";
        return ev;
    }
    for (const std::string & cr : required_comp_roles) {
        if (!present_roles.count(cr)) {
            ev.reason = "missing required companion role '" + cr + "'";
            return ev;
        }
    }
    for (const std::string & req_p : ev.required_exact) {
        if (!present_exact.count(req_p)) {
            ev.reason = "missing required release member '" + req_p + "'";
            return ev;
        }
    }
    ev.exact_permitted_release = true;
    return ev;
}

bool rederive_trusted_release_approval(const shard_set_spec & spec) {
    if (!spec.trusted_release.valid) return false;
    if (spec.model_id.empty() || spec.release_choice_id.empty() || spec.approved_revision.empty()) return false;
    if (spec.trusted_release.model_id != spec.model_id ||
        spec.trusted_release.approved_revision != spec.approved_revision ||
        spec.trusted_release.release_choice_id != spec.release_choice_id) {
        return false;
    }
    try {
        const std::string & src =
            spec.trusted_release.manifest_text.empty() ? builtin_manifest() : spec.trusted_release.manifest_text;
        if (src.empty()) return false;
        if (sha256_hex(src.data(), src.size()) != spec.trusted_release.manifest_sha256) return false;
        const auto m = load_manifest(src);
        const auto ev = evaluate_manifest_release_selection(
            *m, spec.approved_revision, spec.model_id, spec.release_choice_id, spec.members);
        return ev.valid_manifest_choice && ev.exact_permitted_release;
    } catch (...) {
        return false;
    }
}
}  // namespace

bool build_shard_set_from_manifest(const std::string & model_root,
                                   const std::string & approved_revision,
                                   const std::vector<std::string> & selected_rel_paths,
                                   shard_set_spec & out,
                                   std::string & err_out,
                                   const std::string & manifest_text,
                                   const std::string & model_id,
                                   const std::string & release_choice_id) {
    out = shard_set_spec{};
    err_out.clear();
    if (model_root.empty() || approved_revision.empty() || selected_rel_paths.empty()) {
        err_out = "model_root, approved_revision, and selected_rel_paths must be non-empty";
        return false;
    }
    try {
        const std::string & src = manifest_text.empty() ? builtin_manifest() : manifest_text;
        const auto m = load_manifest(src);
        if (m->revision != approved_revision) {
            err_out = "manifest revision mismatch: expected '" + approved_revision + "', got '" + m->revision + "'";
            return false;
        }
        // P1-02: Enforce model membership when model_id is specified.
        const std::string manifest_mid = canonical_manifest_model_id(*m);
        if (!model_id.empty() && !manifest_mid.empty() &&
            fold_ascii_lower(model_id) != manifest_mid) {
            err_out = "manifest model_id mismatch: expected '" + model_id + "', manifest describes '" +
                      manifest_mid + "'";
            return false;
        }
        std::unordered_map<std::string, const known_file_t *> by_path;
        bool has_explicit_choice_labels = false;
        for (const auto & kf : m->known_files) {
            by_path[kf.path] = &kf;
            if (!kf.release_choice_id.empty()) has_explicit_choice_labels = true;
        }
        out.model_root          = model_root;
        out.model_id            = model_id.empty() ? manifest_mid : model_id;
        out.approved_revision   = approved_revision;
        out.release_choice_id   = release_choice_id;
        out.require_exact_size  = true;
        out.require_primary_model = true;

        std::string observed_choice = release_choice_id;
        std::set<std::string> req_comp_roles;
        std::unordered_set<std::string> seen_fold;
        std::vector<const known_file_t *> selected_kfs;
        for (const std::string & raw : selected_rel_paths) {
            std::string norm, perr;
            if (!normalize_relative_path(raw, norm, &perr)) {
                err_out = "invalid relative path '" + raw + "': " + perr;
                return false;
            }
            if (!seen_fold.insert(fold_ascii_lower(norm)).second) {
                err_out = "duplicate or case-colliding relative path '" + norm + "'";
                return false;
            }
            const auto it = by_path.find(norm);
            if (it == by_path.end()) {
                err_out = "relative path not found in approved manifest (no basename fallback): " + norm;
                return false;
            }
            const known_file_t & kf = *it->second;
            if (!kf.revision.empty() && kf.revision != approved_revision) {
                err_out = "cross-revision manifest entry for '" + norm + "'";
                return false;
            }
            if (kf.size == 0) {
                err_out = "manifest entry missing exact size for '" + norm + "'";
                return false;
            }
            if (kf.sha256_all.empty()) {
                err_out = "manifest entry has no approved SHA-256 digest: " + norm;
                return false;
            }
            for (const auto & cr : kf.required_companions) {
                req_comp_roles.insert(cr);
            }
            selected_kfs.push_back(&kf);
            shard_member_spec ms;
            ms.rel_path          = norm;
            ms.expected_size     = kf.size;
            ms.has_size          = true;
            ms.approved_sha256   = kf.sha256_all;
            ms.shard_ordinal     = kf.shard_ordinal;
            ms.shard_count       = kf.shard_count;
            ms.role              = kf.role;
            ms.group_id          = kf.group_id;
            ms.release_choice_id = kf.release_choice_id;
            ms.shared_choices    = kf.shared_choices;
            ms.revision          = approved_revision;
            out.members.push_back(std::move(ms));
        }
        // P1-02: Determine choice ownership from the requested choice OR selected primary model(s)
        // FIRST, then apply `shared_choices` rules to companions BEFORE comparing raw labels
        // (while keeping each member's original `release_choice_id` intact for manifest comparison!).
        if (observed_choice.empty()) {
            for (const known_file_t * kfp : selected_kfs) {
                if (kfp->role == "model" && !kfp->release_choice_id.empty()) {
                    if (observed_choice.empty()) {
                        observed_choice = kfp->release_choice_id;
                    } else if (observed_choice != kfp->release_choice_id) {
                        err_out = "incompatible release choices mixed in primary models: '" + observed_choice +
                                  "' vs '" + kfp->release_choice_id + "' at '" + kfp->path + "'";
                        out = shard_set_spec{};
                        return false;
                    }
                }
            }
        }
        if (observed_choice.empty()) {
            for (const known_file_t * kfp : selected_kfs) {
                if (!kfp->release_choice_id.empty() && kfp->shared_choices.empty()) {
                    if (observed_choice.empty()) {
                        observed_choice = kfp->release_choice_id;
                    } else if (observed_choice != kfp->release_choice_id) {
                        err_out = "incompatible release choices mixed in shard set: '" + observed_choice +
                                  "' vs '" + kfp->release_choice_id + "' at '" + kfp->path + "'";
                        out = shard_set_spec{};
                        return false;
                    }
                }
            }
        }
        // P1-02: Enforce the exact same unified member-eligibility predicate (including shared_choices
        // precedence over raw release_choice_id, shared=true, and directory prefixes!) across EVERY selected member!
        if (!observed_choice.empty()) {
            std::string eff_choice = observed_choice;
            if (!has_explicit_choice_labels) {
                if (!normalize_relative_path(observed_choice, eff_choice) ||
                    eff_choice.find('/') != std::string::npos) {
                    err_out = "invalid directory release_choice_id '" + observed_choice + "'";
                    out = shard_set_spec{};
                    return false;
                }
            }
            for (const known_file_t * kfp : selected_kfs) {
                std::string norm_kfp;
                (void)normalize_relative_path(kfp->path, norm_kfp);
                const auto sp = evaluate_manifest_member_for_choice(
                    *kfp, norm_kfp, eff_choice, has_explicit_choice_labels);
                if (!sp.valid || !sp.permitted) {
                    err_out = !sp.valid
                                  ? (sp.error + ": " + norm_kfp)
                                  : ("member '" + norm_kfp + "' is not permitted in release choice '" +
                                     observed_choice + "'");
                    out = shard_set_spec{};
                    return false;
                }
            }
        }
        // P1-02: Compute complete_release_roster via ONE shared manifest evaluator (including
        // required shared members and explicit optional alternatives) and attach trusted provenance
        // so verify_rooted_shard_set() and rebind_moved_shard_set() always rederive from manifest!
        out.release_choice_id = observed_choice;
        out.required_companion_roles.assign(req_comp_roles.begin(), req_comp_roles.end());
        if (!observed_choice.empty()) {
            const auto ev = evaluate_manifest_release_selection(
                *m, approved_revision, out.model_id, observed_choice, out.members);
            out.complete_release_roster = ev.valid_manifest_choice && ev.exact_permitted_release;
            if (ev.valid_manifest_choice) {
                out.trusted_release.valid             = true;
                out.trusted_release.manifest_text     = manifest_text;
                out.trusted_release.manifest_sha256   = sha256_hex(src.data(), src.size());
                out.trusted_release.model_id          = out.model_id;
                out.trusted_release.approved_revision = approved_revision;
                out.trusted_release.release_choice_id = observed_choice;
            }
        } else {
            out.complete_release_roster = false;
        }
        return true;
    } catch (const std::exception & e) {
        err_out = e.what();
        return false;
    }
}

bool build_release_choice_from_manifest(const std::string & model_root,
                                        const std::string & approved_revision,
                                        const std::string & release_choice_id,
                                        shard_set_spec & out,
                                        std::string & err_out,
                                        const std::string & manifest_text,
                                        const std::string & model_id,
                                        const std::vector<std::string> & companion_rel_paths) {
    out = shard_set_spec{};
    err_out.clear();
    if (model_root.empty() || approved_revision.empty()) {
        err_out = "model_root and approved_revision must be non-empty";
        return false;
    }
    // P1-02: Require explicit release_choice_id (no unlabelled whole-revision fallback).
    if (release_choice_id.empty()) {
        err_out = "release_choice_id must be non-empty (whole-revision fallback is disallowed)";
        return false;
    }
    try {
        const std::string & src = manifest_text.empty() ? builtin_manifest() : manifest_text;
        const auto m = load_manifest(src);
        if (m->revision != approved_revision) {
            err_out = "manifest revision mismatch: expected '" + approved_revision + "', got '" + m->revision + "'";
            return false;
        }
        const std::string manifest_mid = canonical_manifest_model_id(*m);
        if (!model_id.empty() && !manifest_mid.empty() &&
            fold_ascii_lower(model_id) != manifest_mid) {
            err_out = "manifest model_id mismatch: expected '" + model_id + "', manifest describes '" +
                      manifest_mid + "'";
            return false;
        }
        std::unordered_map<std::string, const known_file_t *> by_path;
        bool has_explicit_choice_labels = false;
        for (const auto & kf : m->known_files) {
            by_path[kf.path] = &kf;
            if (!kf.release_choice_id.empty()) has_explicit_choice_labels = true;
        }

        std::vector<std::string> selected;
        std::unordered_set<std::string> selected_fold;
        auto add_selected = [&](const std::string & p) {
            const std::string fl = fold_ascii_lower(p);
            if (selected_fold.insert(fl).second) selected.push_back(p);
        };

        // P1-02: Apply ONE unified member-eligibility predicate (shared_choices precedence BEFORE
        // shared=true, label defaults, and directory-prefix grouping) across BOTH labelled and
        // directory-grouped manifests for automatic selection AND explicit companion admission!
        std::string eff_choice = release_choice_id;
        if (!has_explicit_choice_labels) {
            std::string cerr;
            if (!normalize_relative_path(release_choice_id, eff_choice, &cerr) ||
                eff_choice.find('/') != std::string::npos) {
                err_out = "invalid directory release_choice_id '" + release_choice_id + "'";
                return false;
            }
        }
        bool found_primary_model = false;
        for (const auto & kf : m->known_files) {
            if (!kf.revision.empty() && kf.revision != approved_revision) continue;
            std::string norm_kf;
            if (!normalize_relative_path(kf.path, norm_kf)) continue;
            const auto sp = evaluate_manifest_member_for_choice(
                kf, norm_kf, eff_choice, has_explicit_choice_labels);
            if (!sp.valid) {
                err_out = sp.error + ": " + norm_kf;
                return false;
            }
            if (sp.required) {
                add_selected(norm_kf);
            }
            if (sp.permitted && kf.role == "model") {
                found_primary_model = true;
            }
        }
        if (selected.empty() || !found_primary_model) {
            err_out = "no primary model members found in manifest for revision '" + approved_revision +
                      "' and release choice '" + release_choice_id + "'";
            return false;
        }
        for (const std::string & raw_c : companion_rel_paths) {
            std::string norm_c, perr;
            if (!normalize_relative_path(raw_c, norm_c, &perr)) {
                err_out = "invalid companion relative path '" + raw_c + "': " + perr;
                return false;
            }
            const auto it = by_path.find(norm_c);
            if (it == by_path.end()) {
                err_out = "companion relative path not found in approved manifest: " + norm_c;
                return false;
            }
            const known_file_t & ckf = *it->second;
            if (!ckf.revision.empty() && ckf.revision != approved_revision) {
                err_out = "cross-revision companion rejected: " + norm_c;
                return false;
            }
            const auto sp = evaluate_manifest_member_for_choice(
                ckf, norm_c, eff_choice, has_explicit_choice_labels);
            if (!sp.valid || !sp.permitted) {
                err_out = !sp.valid
                              ? (sp.error + ": " + norm_c)
                              : ("companion '" + norm_c + "' is not permitted in release choice '" +
                                 release_choice_id + "'");
                return false;
            }
            add_selected(norm_c);
        }
        return build_shard_set_from_manifest(model_root, approved_revision, selected, out, err_out,
                                             manifest_text, model_id, release_choice_id) &&
               [&]() -> bool {
                   // P1-02: Reject multi-part/sharded companions AND competing companion tuples in one release choice!
                   std::map<std::string, std::string> companion_tuple_owner;
                   for (const auto & ms : out.members) {
                       if (ms.role == "model" || ms.role == "metadata") continue;
                       const std::string slot = (ms.role == "ple" || ms.role == "engram") ? "table" : ms.role;
                       std::string gpref;
                       uint32_t po = 0, pc = 0;
                       (void)parse_shard_filename(ms.rel_path, gpref, po, pc);
                       if (ms.shard_count > 1u || pc > 1u || ms.shard_ordinal > 0u || po > 0u) {
                           err_out = "multi-part/sharded '" + ms.role + "' companion is unsupported in release choice '" +
                                     release_choice_id + "': " + ms.rel_path;
                           out = shard_set_spec{};
                           return false;
                       }
                       const std::string owner = "single:" + ms.rel_path;
                       auto it = companion_tuple_owner.find(slot);
                       if (it != companion_tuple_owner.end() && it->second != owner) {
                           err_out = "competing '" + slot + "' companions mixed in release choice '" +
                                     release_choice_id + "': '" + it->second + "' vs '" + owner + "'";
                           out = shard_set_spec{};
                           return false;
                       }
                       companion_tuple_owner[slot] = owner;
                   }
                   return true;
               }();
    } catch (const std::exception & e) {
        err_out = e.what();
        return false;
    }
}

verified_shard_set verify_rooted_shard_set(const shard_set_spec & spec) {
    verified_shard_set res;
    res.model_id                = spec.model_id;
    res.approved_revision       = spec.approved_revision;
    res.release_choice_id       = spec.release_choice_id;
    res.reject_unexpected_files = spec.reject_unexpected_files;

    if (spec.model_root.empty()) {
        res.error = "empty model_root";
        return res;
    }
    if (spec.approved_revision.empty()) {
        res.error = "empty approved_revision";
        return res;
    }
    if (spec.members.empty()) {
        res.error = "empty shard member set";
        return res;
    }

    // 1. Validate relative paths, uniqueness, case collisions, revisions, choices, digests,
    //    malformed split suffixes, mandatory roles, and complete 1..N shard ordinals.
    struct norm_member {
        std::string              rel_path;
        shard_member_spec        spec;
        std::vector<std::string> lower_digests;
        std::string              eff_group_key;
        uint32_t                 ord = 0;
        uint32_t                 cnt = 0;
    };
    std::vector<norm_member> norm_members;
    norm_members.reserve(spec.members.size());
    std::unordered_set<std::string> expected_exact;
    std::unordered_set<std::string> expected_fold;
    std::set<std::string> present_roles;

    struct shard_group_state {
        uint32_t           expected_count = 0;
        std::set<uint32_t> ordinals;
    };
    std::map<std::string, shard_group_state> groups;
    // P1-02: Enforce a UNIQUE compatible companion tuple per companion slot (ple/engram share "table",
    // mmproj, mtp, drafter) and track exact sizes across all members for approved_release eligibility.
    std::map<std::string, std::string> companion_slot_owner;
    bool all_members_have_exact_size = true;

    for (const auto & m : spec.members) {
        std::string norm, perr;
        if (!normalize_relative_path(m.rel_path, norm, &perr)) {
            res.error = "invalid shard relative path '" + m.rel_path + "': " + perr;
            return res;
        }
        if (is_malformed_split_filename(norm)) {
            res.error = "malformed split shard filename rejected: " + norm;
            return res;
        }
        const std::string folded = fold_ascii_lower(norm);
        if (!expected_fold.insert(folded).second) {
            res.error = "duplicate or case-colliding shard relative path: " + norm;
            return res;
        }
        expected_exact.insert(norm);

        if (m.role.empty()) {
            res.error = "shard member '" + norm + "' has empty role";
            return res;
        }
        present_roles.insert(m.role);
        if (!m.has_size || m.expected_size == 0) {
            all_members_have_exact_size = false;
        }

        if (!m.revision.empty() && m.revision != spec.approved_revision) {
            res.error = "cross-revision shard member '" + norm + "' (member revision '" + m.revision +
                        "' != approved '" + spec.approved_revision + "')";
            return res;
        }
        // P1-02: Apply `shared_choices` precedence to companions BEFORE comparing raw
        // `release_choice_id` labels, while still requiring primary ownership for models!
        if (!spec.release_choice_id.empty()) {
            if (m.role != "model" && !m.shared_choices.empty()) {
                const bool listed =
                    std::find(m.shared_choices.begin(), m.shared_choices.end(), spec.release_choice_id) !=
                    m.shared_choices.end();
                if (!listed) {
                    res.error = "shard member '" + norm + "' is not permitted by shared_choices for choice '" +
                                spec.release_choice_id + "'";
                    return res;
                }
            } else if (!m.release_choice_id.empty() && m.release_choice_id != spec.release_choice_id) {
                res.error = "cross-choice shard member '" + norm + "' (choice '" + m.release_choice_id +
                            "' != expected '" + spec.release_choice_id + "')";
                return res;
            }
        }
        if (spec.require_exact_size && (!m.has_size || m.expected_size == 0)) {
            res.error = "exact expected size required for shard member '" + norm + "'";
            return res;
        }
        if (m.approved_sha256.empty()) {
            res.error = "shard member '" + norm + "' has no approved SHA-256 digest";
            return res;
        }
        std::vector<std::string> low_shas;
        for (const auto & h : m.approved_sha256) {
            std::string low;
            if (!is_valid_sha256_hex(h, &low)) {
                res.error = "invalid approved SHA-256 digest for '" + norm + "'";
                return res;
            }
            low_shas.push_back(std::move(low));
        }

        std::string gpref;
        uint32_t parsed_ord = 0, parsed_cnt = 0;
        const bool is_parsed_shard = parse_shard_filename(norm, gpref, parsed_ord, parsed_cnt);
        uint32_t eff_ord = m.shard_ordinal ? m.shard_ordinal : parsed_ord;
        uint32_t eff_cnt = m.shard_count ? m.shard_count : parsed_cnt;
        if (is_parsed_shard) {
            if (m.shard_ordinal && m.shard_ordinal != parsed_ord) {
                res.error = "shard ordinal mismatch for '" + norm + "'";
                return res;
            }
            if (m.shard_count && m.shard_count != parsed_cnt) {
                res.error = "shard count mismatch for '" + norm + "'";
                return res;
            }
        }
        std::string gkey;
        if (eff_ord != 0 || eff_cnt != 0) {
            if (eff_ord == 0 || eff_cnt == 0 || eff_ord > eff_cnt || eff_cnt > 65535u) {
                res.error = "invalid shard ordinal/count for '" + norm + "'";
                return res;
            }
            if (!m.group_id.empty()) {
                gkey = "group:" + m.group_id;
            } else if (is_parsed_shard) {
                gkey = gpref;
            } else {
                // Approved mixed-name companion layout (e.g. Engram/PLE sharing an ordinal group with a role)
                gkey = "role:" + m.role;
            }
            auto & g = groups[gkey];
            if (g.expected_count == 0) g.expected_count = eff_cnt;
            else if (g.expected_count != eff_cnt) {
                res.error = "inconsistent shard count in group '" + gkey + "'";
                return res;
            }
            if (!g.ordinals.insert(eff_ord).second) {
                res.error = "duplicate shard ordinal " + std::to_string(eff_ord) + " in group '" + gkey + "'";
                return res;
            }
        }

        if (m.role != "model" && m.role != "metadata") {
            // P1-02: Enforce consistent single-file companion contract across q4_check, inspect, and q4_model.
            if (eff_cnt > 1u || eff_ord > 0u) {
                res.error = "multi-part/sharded companion for role '" + m.role +
                            "' is unsupported: " + norm;
                return res;
            }
            const std::string slot = (m.role == "ple" || m.role == "engram") ? "table" : m.role;
            const std::string owner = "single:" + norm;
            auto cit = companion_slot_owner.find(slot);
            if (cit != companion_slot_owner.end() && cit->second != owner) {
                res.error = "competing '" + slot + "' companions in shard set: '" + cit->second +
                            "' vs '" + owner + "'";
                return res;
            }
            companion_slot_owner[slot] = owner;
        }

        norm_members.push_back({norm, m, std::move(low_shas), gkey, eff_ord, eff_cnt});
    }

    if (spec.require_primary_model && !present_roles.count("model")) {
        res.error = "shard set is missing mandatory primary 'model' member";
        return res;
    }
    for (const std::string & req_role : spec.required_companion_roles) {
        if (!present_roles.count(req_role)) {
            res.error = "shard set is missing mandatory companion role '" + req_role + "'";
            return res;
        }
    }

    // Require complete 1..N ordinals for every sharded group.
    for (const auto & kv : groups) {
        for (uint32_t ord = 1u; ord <= kv.second.expected_count; ++ord) {
            if (!kv.second.ordinals.count(ord)) {
                res.error = "incomplete shard set for '" + kv.first + "': missing shard " + std::to_string(ord) +
                            " of " + std::to_string(kv.second.expected_count);
                return res;
            }
        }
    }

    // 2. Anchor and lock onto the verified model root component-by-component, keeping the root handle open.
    std::error_code ec;
    const std::filesystem::path abs_root = std::filesystem::absolute(std::filesystem::u8path(spec.model_root), ec);
    if (ec || abs_root.empty()) {
        res.error = "cannot resolve model_root: " + spec.model_root;
        return res;
    }
    res.verified_root = path_u8(abs_root);

#if defined(_WIN32)
    HANDLE root_raw = open_rooted_dir_win(abs_root, res.root_identity, res.error);
    if (root_raw == INVALID_HANDLE_VALUE) {
        return res;
    }
    res.root_handle = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(root_raw));
#else
    const int root_raw = open_rooted_dir_posix(abs_root, res.root_identity, res.error);
    if (root_raw < 0) {
        return res;
    }
    res.root_handle = verified_os_handle_factory::wrap(static_cast<intptr_t>(root_raw));
#endif

    // 3. Verify every expected member once through the anchored root handle, rejecting duplicate
    //    underlying file objects (hard links / aliases) and cross-choice digest mismatches, and
    //    retaining each verified member's OS handle open.
    std::set<std::pair<uint64_t, uint64_t>> seen_objects;
    bool   has_set_digest_tuple = false;
    size_t set_digest_idx       = 0;
    size_t set_digest_len       = 0;

    for (const auto & nm : norm_members) {
        file_identity fid;
        std::string actual_sha;
        std::string verr;
        std::shared_ptr<verified_os_handle> member_handle;
#if defined(_WIN32)
        HANDLE keep_h = INVALID_HANDLE_VALUE;
        const bool opened = open_rooted_verify_win(reinterpret_cast<HANDLE>(res.root_handle->native_handle()),
                                                   abs_root, nm.rel_path, true, fid, actual_sha, &keep_h, verr);
        if (opened && keep_h != INVALID_HANDLE_VALUE) {
            member_handle = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(keep_h));
        }
#else
        int keep_fd = -1;
        const bool opened = open_rooted_verify_posix(static_cast<int>(res.root_handle->native_handle()),
                                                     nm.rel_path, true, fid, actual_sha, &keep_fd, verr);
        if (opened && keep_fd >= 0) {
            member_handle = verified_os_handle_factory::wrap(static_cast<intptr_t>(keep_fd));
        }
#endif
        if (!opened || !member_handle || !member_handle->valid()) {
            res.error = verr.empty() ? ("cannot pin verified member handle: " + nm.rel_path) : verr;
            return res;
        }
        if (!seen_objects.emplace(fid.dev_or_vol, fid.ino_or_idx).second) {
            res.error = "duplicate physical file object (hard link or alias) detected for '" + nm.rel_path + "'";
            return res;
        }
        if (nm.spec.has_size && fid.size != nm.spec.expected_size) {
            res.error = "size mismatch for '" + nm.rel_path + "': expected " +
                        std::to_string(static_cast<unsigned long long>(nm.spec.expected_size)) + ", got " +
                        std::to_string(static_cast<unsigned long long>(fid.size));
            return res;
        }
        const auto dig_it = std::find(nm.lower_digests.begin(), nm.lower_digests.end(), actual_sha);
        if (dig_it == nm.lower_digests.end()) {
            res.error = "SHA-256 mismatch for '" + nm.rel_path + "': got " + actual_sha;
            return res;
        }
        const size_t dig_idx = static_cast<size_t>(std::distance(nm.lower_digests.begin(), dig_it));
        // P1-02: Enforce compatible multi-digest tuple alignment across ALL groups in the release choice.
        if (nm.lower_digests.size() > 1u) {
            if (!has_set_digest_tuple) {
                has_set_digest_tuple = true;
                set_digest_idx       = dig_idx;
                set_digest_len       = nm.lower_digests.size();
            } else if (nm.lower_digests.size() != set_digest_len || dig_idx != set_digest_idx) {
                res.error = "incompatible multi-digest variant tuple mixed across release choice members at '" +
                            nm.rel_path + "'";
                return res;
            }
        }
        verified_shard_member vm;
        vm.rel_path             = nm.rel_path;
        vm.role                 = nm.spec.role;
        vm.group_id             = nm.spec.group_id;
        vm.revision             = spec.approved_revision;
        vm.shard_ordinal        = nm.ord;
        vm.shard_count          = nm.cnt;
        vm.size                 = fid.size;
        vm.sha256               = actual_sha;
        vm.matched_digest_index = dig_idx;
        vm.identity             = fid;
        vm.handle               = std::move(member_handle);
        vm.release_choice_id    = nm.spec.release_choice_id;
        vm.shared_choices       = nm.spec.shared_choices;
        res.members.push_back(std::move(vm));
    }

    // 4. Reject unexpected files, symlinks, or non-regular objects inside model_root.
    if (spec.reject_unexpected_files) {
        std::string werr;
#if defined(_WIN32)
        if (!walk_unexpected_win(reinterpret_cast<HANDLE>(res.root_handle->native_handle()),
                                 abs_root, "", expected_exact, werr)) {
            res.error = werr;
            return res;
        }
#else
        if (!walk_unexpected_posix(static_cast<int>(res.root_handle->native_handle()), "", expected_exact, werr)) {
            res.error = werr;
            return res;
        }
#endif
    }

    // P1-02: NEVER trust caller-mutable complete_release_roster alone!
    // Default to approved_file; grant approved_release ONLY when rederiving required paths,
    // groups, alternatives, roles, and shared membership from trusted manifest provenance succeeds!
    const bool trusted_release_ok = rederive_trusted_release_approval(spec);
    const bool complete_release_approval =
        trusted_release_ok &&
        !spec.model_id.empty() &&
        !spec.release_choice_id.empty() &&
        spec.reject_unexpected_files &&
        spec.require_primary_model &&
        spec.require_exact_size &&
        present_roles.count("model") > 0u &&
        all_members_have_exact_size;

    res.ok              = true;
    res.trusted_release = spec.trusted_release;
    res.kind            = complete_release_approval ? proof_kind::approved_release : proof_kind::approved_file;
    return res;
}

bool revalidate_verified_member(const verified_shard_set & verified,
                                const std::string & rel_path,
                                std::string & err_out,
                                bool rehash_content) {
    err_out.clear();
    if (!verified.ok || verified.verified_root.empty() || !verified.root_identity.valid) {
        err_out = "cannot revalidate against an unverified shard set";
        return false;
    }
    std::string norm_rel;
    if (!normalize_relative_path(rel_path, norm_rel, &err_out)) {
        return false;
    }
    const verified_shard_member * target = nullptr;
    for (const auto & m : verified.members) {
        if (m.rel_path == norm_rel) {
            target = &m;
            break;
        }
    }
    if (!target) {
        err_out = "member not in verified shard set: " + norm_rel;
        return false;
    }

    const bool is_external = !target->external_root.empty();
    const std::filesystem::path abs_root =
        std::filesystem::u8path(is_external ? target->external_root : verified.verified_root);
    const file_identity & expected_root_id =
        is_external ? target->external_root_identity : verified.root_identity;
    const std::string & check_rel = is_external ? target->external_leaf : norm_rel;
    if (is_external && (target->external_leaf.empty() || !expected_root_id.valid)) {
        err_out = "external verified member lacks rooted parent identity: " + norm_rel;
        return false;
    }
    const bool effective_rehash =
        rehash_content && (verified.kind != proof_kind::local_unapproved || !target->sha256.empty());
    file_identity cur_id;
    std::string cur_sha;

#if defined(_WIN32)
    file_identity cur_root;
    HANDLE root_h = open_rooted_dir_win(abs_root, cur_root, err_out);
    if (root_h == INVALID_HANDLE_VALUE) return false;
    if (!cur_root.valid || !cur_root.same_inode(expected_root_id)) {
        CloseHandle(root_h);
        err_out = is_external ? "verified external companion parent directory changed since verification"
                              : "verified model_root object changed since verification";
        return false;
    }
    const bool ok_open = open_rooted_verify_win(root_h, abs_root, check_rel, effective_rehash,
                                                cur_id, cur_sha, nullptr, err_out);
    CloseHandle(root_h);
    if (!ok_open) return false;
    if (target->handle && target->handle->valid()) {
        const file_identity held_id = win_identity_from_handle(reinterpret_cast<HANDLE>(target->handle->native_handle()));
        if (!held_id.same_object(target->identity)) {
            err_out = "held verified member handle changed since verification: " + norm_rel;
            return false;
        }
    }
#else
    file_identity cur_root;
    fd_guard root_fd(open_rooted_dir_posix(abs_root, cur_root, err_out));
    if (root_fd.fd < 0) return false;
    if (!cur_root.valid || !cur_root.same_inode(expected_root_id)) {
        err_out = is_external ? "verified external companion parent directory changed since verification"
                              : "verified model_root object changed since verification";
        return false;
    }
    if (!open_rooted_verify_posix(root_fd.fd, check_rel, effective_rehash, cur_id, cur_sha, nullptr, err_out)) {
        return false;
    }
    if (target->handle && target->handle->valid()) {
        struct stat held_st{};
        if (::fstat(static_cast<int>(target->handle->native_handle()), &held_st) != 0 ||
            !posix_identity_from_stat(held_st).same_object(target->identity)) {
            err_out = "held verified member descriptor changed since verification: " + norm_rel;
            return false;
        }
    }
#endif

    if (!cur_id.same_object(target->identity)) {
        err_out = "shard member object identity changed since verification: " + norm_rel;
        return false;
    }
    if (effective_rehash && cur_sha != target->sha256) {
        err_out = "shard member content SHA-256 changed since verification: " + norm_rel;
        return false;
    }
    return true;
}

bool revalidate_verified_shard_set(const verified_shard_set & verified,
                                   std::string & err_out,
                                   bool rehash_content) {
    err_out.clear();
    if (!verified.ok || verified.members.empty() || !verified.root_identity.valid) {
        err_out = "cannot revalidate unverified or empty shard set";
        return false;
    }
    std::unordered_set<std::string> expected_exact;
    for (const auto & m : verified.members) {
        if (!revalidate_verified_member(verified, m.rel_path, err_out, rehash_content)) {
            return false;
        }
        if (m.external_root.empty()) {
            expected_exact.insert(m.rel_path);
        }
    }
    // P1-03: Always run full unexpected-file directory inventory check on approved reuse!
    if (verified.reject_unexpected_files || verified.kind == proof_kind::approved_release) {
        const std::filesystem::path abs_root = std::filesystem::u8path(verified.verified_root);
#if defined(_WIN32)
        file_identity cur_root;
        HANDLE root_h = open_rooted_dir_win(abs_root, cur_root, err_out);
        if (root_h == INVALID_HANDLE_VALUE) return false;
        const bool same = cur_root.valid && cur_root.same_inode(verified.root_identity);
        if (!same) {
            CloseHandle(root_h);
            err_out = "verified model_root object changed since verification";
            return false;
        }
        const bool ok_walk = walk_unexpected_win(root_h, abs_root, "", expected_exact, err_out);
        CloseHandle(root_h);
        if (!ok_walk) {
            return false;
        }
#else
        file_identity cur_root;
        fd_guard root_fd(open_rooted_dir_posix(abs_root, cur_root, err_out));
        if (root_fd.fd < 0) return false;
        if (!cur_root.valid || !cur_root.same_inode(verified.root_identity)) {
            err_out = "verified model_root object changed since verification";
            return false;
        }
        if (!walk_unexpected_posix(root_fd.fd, "", expected_exact, err_out)) {
            return false;
        }
#endif
    }
    return true;
}

verified_shard_set rebind_moved_shard_set(const verified_shard_set & previous,
                                          const std::string & new_model_root) {
    verified_shard_set out;
    if (!previous.ok || previous.members.empty()) {
        out.error = "cannot rebind an unverified or empty shard set";
        return out;
    }
    shard_set_spec spec;
    spec.model_root              = new_model_root;
    spec.model_id                = previous.model_id;
    spec.approved_revision       = previous.approved_revision;
    spec.release_choice_id       = previous.release_choice_id;
    spec.require_exact_size      = true;
    spec.require_primary_model   = (previous.kind == proof_kind::approved_release);
    // P1-02 + P1-03: Preserve full directory unexpected-file inventory checking AND rederive
    // release approval strictly from trusted manifest provenance on moved-root rebind!
    spec.reject_unexpected_files =
        previous.reject_unexpected_files || (previous.kind == proof_kind::approved_release);
    spec.complete_release_roster = false;
    spec.trusted_release         = previous.trusted_release;
    for (const auto & m : previous.members) {
        shard_member_spec ms;
        ms.rel_path        = m.rel_path;
        ms.expected_size   = m.size;
        ms.has_size        = true;
        ms.approved_sha256 = {m.sha256};
        ms.shard_ordinal   = m.shard_ordinal;
        ms.shard_count     = m.shard_count;
        ms.role              = m.role;
        ms.group_id          = m.group_id;
        ms.release_choice_id = m.release_choice_id;
        ms.shared_choices    = m.shared_choices;
        ms.revision          = previous.approved_revision;
        spec.members.push_back(std::move(ms));
    }
    out = verify_rooted_shard_set(spec);
    if (out.ok) {
        out.primary_container_kind = previous.primary_container_kind;
        out.primary_rel_path       = previous.primary_rel_path;
        if (previous.kind == proof_kind::local_unapproved) {
            out.kind = proof_kind::local_unapproved;
        }
    }
    return out;
}

namespace {

bool is_approved_companion_dir_for_role(const std::string & dir_name, const std::string & role) {
    const std::string low = fold_ascii_lower(dir_name);
    if (role == "mtp") return low == "mtp";
    if (role == "ple" || role == "engram") return low == "engram" || low == "ple";
    if (role == "mmproj") return low == "mmproj" || low == "vision";
    if (role == "drafter" || role == "drafter_aux") {
        return low == "drafter" || low == "draft" || low == "dflash" ||
               low == "dfly2" || low == "dspark" || low == "eagle";
    }
    return false;
}

bool is_disallowed_generic_root(const std::filesystem::path & p) {
    if (p.empty() || p == p.root_path()) return true;
    const std::string u = path_u8(p);
    if (u == "/" || u == "/tmp" || u == "/var/tmp" || u == "/home" || u == "/Users") return true;
    return false;
}

// N-P1-01: Validate EACH candidate's own approved relative location & role individually!
// Widening the package root for one accepted sibling (e.g. MTP/draft.gguf) can NEVER admit
// an unrelated sibling like other/sub/table.gguf or a wrong-role directory!
bool validate_local_member_location(const std::string & norm_rel,
                                    const std::string & prim_subdir,
                                    const std::string & role,
                                    bool container_dir_mode,
                                    std::string & err_out) {
    const auto segs = split_norm_segments(norm_rel);
    if (segs.empty()) {
        err_out = "empty normalized relative path";
        return false;
    }
    const size_t slash = norm_rel.rfind('/');
    const std::string parent_rel = (slash == std::string::npos) ? std::string() : norm_rel.substr(0, slash);
    if (role == "model" || role == "metadata") {
        if (container_dir_mode) {
            if (prim_subdir.empty()) return true;
            if (parent_rel == prim_subdir || starts_with(norm_rel, prim_subdir + "/")) return true;
            err_out = "container member '" + norm_rel + "' escapes container directory '" + prim_subdir + "'";
            return false;
        }
        if (parent_rel == prim_subdir) return true;
        err_out = "primary/model member '" + norm_rel + "' must reside in primary model directory '" +
                  (prim_subdir.empty() ? "." : prim_subdir) + "'";
        return false;
    }
    // Companion role (ple, engram, mtp, mmproj, drafter):
    // 1. Inside primary directory (or inside container directory when container_dir_mode)
    if (parent_rel == prim_subdir) return true;
    if (container_dir_mode && !prim_subdir.empty() && starts_with(norm_rel, prim_subdir + "/")) return true;
    // 2. Direct child of package root (e.g. <pkg>/mmproj-BF16.gguf, <pkg>/ple-foo.gguf)
    if (segs.size() == 1u) return true;
    // 3. Inside an approved sibling directory matching THIS companion's role (depth 2: <role_dir>/<file>)
    if (segs.size() == 2u && is_approved_companion_dir_for_role(segs[0], role)) return true;
    // 4. Inside an approved companion subdirectory inside primary directory (e.g. Q4/vision/vision.json)
    if (!prim_subdir.empty()) {
        const auto p_segs = split_norm_segments(prim_subdir);
        if (segs.size() == p_segs.size() + 2u) {
            bool prefix_ok = true;
            for (size_t i = 0; i < p_segs.size(); ++i) {
                if (segs[i] != p_segs[i]) {
                    prefix_ok = false;
                    break;
                }
            }
            if (prefix_ok && is_approved_companion_dir_for_role(segs[p_segs.size()], role)) return true;
        }
    }
    err_out = "companion '" + norm_rel + "' for role '" + role +
              "' is outside approved package locations (same directory, package root, or matching sibling directory)";
    return false;
}

// Resolves ONE approved package root for local model + role-tagged companions (N-P1-01):
// stays at primary_parent unless an explicit companion lives in the immediate package
// parent (e.g. <pkg>/mmproj-BF16.gguf) or a role-appropriate sibling directory
// (<pkg>/MTP/..., <pkg>/engram/..., <pkg>/drafter/...) one level up from primary's quant dir.
std::filesystem::path resolve_local_package_root(
    const std::filesystem::path & abs_primary_parent,
    const std::vector<std::pair<std::string, std::string>> & role_companions,
    bool check_auto_sibling_dirs) {
    if (abs_primary_parent.empty()) return abs_primary_parent;
    const std::filesystem::path grandparent = abs_primary_parent.parent_path();
    if (grandparent.empty() || is_disallowed_generic_root(grandparent)) {
        return abs_primary_parent;
    }
    bool need_grandparent = false;
    for (const auto & rc : role_companions) {
        const std::string & raw  = rc.first;
        const std::string & role = rc.second;
        if (raw.empty()) continue;
        std::error_code ec;
        const std::filesystem::path ap = std::filesystem::absolute(std::filesystem::u8path(raw), ec);
        if (ec || ap.empty()) continue;
        std::string norm_in_primary;
        const std::filesystem::path rel_prim = ap.lexically_relative(abs_primary_parent);
        if (!rel_prim.empty() && normalize_relative_path(path_u8(rel_prim), norm_in_primary)) {
            continue;  // already inside primary_parent
        }
        std::string norm_in_gp;
        const std::filesystem::path rel_gp = ap.lexically_relative(grandparent);
        if (rel_gp.empty() || !normalize_relative_path(path_u8(rel_gp), norm_in_gp)) {
            continue;  // outside grandparent too; add_file_path will reject it cleanly
        }
        const auto segs = split_norm_segments(norm_in_gp);
        if (segs.size() == 1u) {
            need_grandparent = true;
        } else if (segs.size() == 2u && is_approved_companion_dir_for_role(segs[0], role)) {
            need_grandparent = true;
        }
    }
    if (!need_grandparent && check_auto_sibling_dirs) {
        // Check if dedicated package sibling companion directories (engram/, MTP/) exist next to primary_parent
        // as ordinary non-symlink directories (used for automatic anchored-package pairing, N-P1-01).
        for (const char *sib : {"engram", "MTP", "mtp", "ple"}) {
            std::error_code sec;
            const auto sp = grandparent / sib;
            const auto st = std::filesystem::symlink_status(sp, sec);
            if (!sec && std::filesystem::exists(st) && st.type() == std::filesystem::file_type::directory) {
#if defined(_WIN32)
                const DWORD attrs = GetFileAttributesW(sp.c_str());
                if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) continue;
#endif
                need_grandparent = true;
                break;
            }
        }
    }
    return need_grandparent ? grandparent : abs_primary_parent;
}

std::string strip_primary_model_stem(const std::string & filename) {
    std::string base = filename;
    const std::string low = fold_ascii_lower(base);
    if (ends_with(low, ".gguf_file")) base.resize(base.size() - 10u);
    else if (ends_with(low, ".gguf")) base.resize(base.size() - 5u);
    // Strip -00001-of-0000N if present
    if (base.size() > 15u) {
        const size_t pos = base.size() - 15u;
        if (base[pos] == '-' && base.compare(pos + 6u, 4u, "-of-") == 0) {
            bool digits = true;
            for (size_t k = 1u; k <= 5u; ++k) {
                if (!std::isdigit(static_cast<unsigned char>(base[pos + k])) ||
                    !std::isdigit(static_cast<unsigned char>(base[pos + 9u + k]))) {
                    digits = false;
                    break;
                }
            }
            if (digits) base.resize(pos);
        }
    }
    const std::string blow = fold_ascii_lower(base);
    if (starts_with(blow, "no-ple-")) {
        base = base.substr(7u);
    } else if (ends_with(blow, "-no-ple")) {
        base.resize(base.size() - 7u);
    }
    return base;
}

// N-P1-01: Canonical full model+quant stem for mixed-name split membership.
// Strips only extension, -NNNNN-of-MMMMM, no-ple prefix/suffix, and shipped -engram/-ple
// shard-role tags while preserving full model + quant identity so no-ple-A-00001-of-00002.gguf
// can NEVER pair with no-ple-B-00002-of-00002.gguf or a different quantization.
std::string canonical_model_quant_stem(const std::string & filename) {
    std::string s = fold_ascii_lower(strip_primary_model_stem(filename));
    auto erase_token = [&](const std::string & tok) {
        size_t pos = 0;
        while ((pos = s.find(tok, pos)) != std::string::npos) {
            if (tok == "-engram-" || tok == "-ple-" || tok == "-no-ple-") {
                s.replace(pos, tok.size(), "-");
            } else if (pos + tok.size() == s.size()) {
                s.resize(pos);
                break;
            } else {
                pos += tok.size();
            }
        }
    };
    erase_token("-no-ple-");
    erase_token("-no-ple");
    erase_token("-engram-");
    erase_token("-engram");
    erase_token("-ple-");
    erase_token("-ple");
    return s;
}

struct mtp_tensor_entry {
    enum class role_t : uint8_t { eh_proj, eh_proj_embd, eh_proj_hidden, mtp_fc, norm, other };
    role_t   role    = role_t::other;
    bool     has_blk = false;
    uint32_t blk_idx = 0;
    uint32_t ndims   = 0;
    uint64_t ne0     = 0;
    uint64_t ne1     = 0;
};

struct gguf_header_companion_info {
    bool                  is_gguf          = false;
    bool                  complete         = false;
    bool                  inconclusive     = false;
    std::string           error;
    std::string           arch;
    std::string           general_name;
    bool                  has_split_no     = false;
    uint16_t              split_no         = 0;
    bool                  has_split_count  = false;
    uint16_t              split_count      = 0;
    bool                  has_split_tensors_count = false;
    uint64_t              split_tensors_count     = 0;
    bool                  declares_ple     = false;
    bool                  has_embedded_ple = false;
    bool                  declares_mtp     = false;
    uint32_t              nextn_predict_layers = 0;
    bool                  has_embedded_mtp = false;
    bool                  has_block_count  = false;
    uint32_t              block_count      = 0;
    bool                  has_embedding_length = false;
    uint32_t              embedding_length = 0;
    bool                  has_trunk_blk0   = false;
    std::vector<mtp_tensor_entry> mtp_tensors;
    uint32_t              ple_dim          = 0;
    uint64_t              ple_rows_needed  = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
    uint64_t              tensor_count     = 0;
    bool                  has_ple_weight   = false;
    uint32_t              ple_weight_ndims = 0;
    uint64_t              ple_weight_ne0   = 0;
    uint64_t              ple_weight_ne1   = 0;
};

// N-P1-01: Unified structured MTP projection validator keeping tensor role, block index,
// and projection dimensions together for BOTH embedded-presence detection and sibling matching!
bool has_valid_mtp_projection(const gguf_header_companion_info & info,
                              uint32_t expected_embd,
                              bool allow_split_proj,
                              uint32_t * trunk_idx_out = nullptr) {
    if (!info.declares_mtp || info.nextn_predict_layers == 0u) return false;
    const std::string arch_low = fold_ascii_lower(info.arch);
    const bool is_qwen4 = (arch_low == "qwen4exp" || arch_low == "qwen4moe" || arch_low == "qwen4_moe");
    const uint32_t embd = expected_embd > 0u ? expected_embd
                                             : (info.has_embedding_length ? info.embedding_length : 0u);
    auto dims_match = [&](const mtp_tensor_entry & e) -> bool {
        if (e.ndims != 2u || e.ne0 == 0u || e.ne1 == 0u) return false;
        // N-P1-01: Require known embedding width for positive 2D dimension validation
        // (never accept arbitrary positive 2D sizes when neither width is known!).
        if (embd == 0u) return false;
        if (e.role == mtp_tensor_entry::role_t::eh_proj) {
            return e.ne0 == 2ull * static_cast<uint64_t>(embd) && e.ne1 == static_cast<uint64_t>(embd);
        }
        if (e.role == mtp_tensor_entry::role_t::eh_proj_embd ||
            e.role == mtp_tensor_entry::role_t::eh_proj_hidden) {
            return e.ne0 == static_cast<uint64_t>(embd) && e.ne1 == static_cast<uint64_t>(embd);
        }
        if (e.role == mtp_tensor_entry::role_t::mtp_fc) {
            return e.ne1 == static_cast<uint64_t>(embd) &&
                   (e.ne0 == 2ull * static_cast<uint64_t>(embd) || e.ne0 == static_cast<uint64_t>(embd));
        }
        return false;
    };

    if (info.has_block_count) {
        if (info.nextn_predict_layers >= info.block_count) return false;
        const uint32_t trunk = info.block_count - info.nextn_predict_layers;
        if (trunk_idx_out) *trunk_idx_out = trunk;
        bool found_eh = false;
        bool found_split_embd = false;
        bool found_split_hidden = false;
        bool found_unindexed_fc = false;
        for (const auto & e : info.mtp_tensors) {
            if (e.has_blk) {
                if (e.blk_idx != trunk) continue;
                if (e.role == mtp_tensor_entry::role_t::eh_proj && dims_match(e)) {
                    found_eh = true;
                } else if (allow_split_proj && e.role == mtp_tensor_entry::role_t::eh_proj_embd && dims_match(e)) {
                    found_split_embd = true;
                } else if (allow_split_proj && e.role == mtp_tensor_entry::role_t::eh_proj_hidden && dims_match(e)) {
                    found_split_hidden = true;
                }
            } else if (!is_qwen4 &&
                       (e.role == mtp_tensor_entry::role_t::eh_proj || e.role == mtp_tensor_entry::role_t::mtp_fc) &&
                       dims_match(e)) {
                found_unindexed_fc = true;
            }
        }
        if (found_eh) return true;
        if (allow_split_proj && found_split_embd && found_split_hidden) return true;
        if (!is_qwen4 && found_unindexed_fc) return true;
        return false;
    }

    if (is_qwen4) return false;
    for (const auto & e : info.mtp_tensors) {
        if ((e.role == mtp_tensor_entry::role_t::eh_proj || e.role == mtp_tensor_entry::role_t::mtp_fc) &&
            dims_match(e)) {
            return true;
        }
    }
    return false;
}

// N-P1-01: Streaming handle reader with O(1) offset skipping and NO 8 MiB truncation cap.
// Reports incomplete/truncated/corrupt headers explicitly via out.inconclusive + out.error.
bool sniff_gguf_header_from_handle(intptr_t native_h, uint64_t fsize, gguf_header_companion_info & out,
                                   std::mutex * win_io_mu = nullptr) {
    out = gguf_header_companion_info{};
    if (fsize < 4u) return false;

    struct stream_reader {
        intptr_t             h = -1;
        uint64_t             size = 0;
        uint64_t             pos = 0;
        uint64_t             buf_off = 0;
        size_t               buf_len = 0;
        std::vector<uint8_t> buf;
        std::mutex *         mu = nullptr;
        std::string          err;

        bool read_at(uint64_t off, uint8_t * dst, size_t n) {
            if (off > size || n > size - off) {
                err = "unexpected EOF while reading GGUF header";
                return false;
            }
            size_t done = 0;
#if defined(_WIN32)
            std::unique_lock<std::mutex> lk;
            if (mu) lk = std::unique_lock<std::mutex>(*mu);
            HANDLE wh = reinterpret_cast<HANDLE>(h);
            LARGE_INTEGER zero{}, cur{}, seekp{};
            if (!SetFilePointerEx(wh, zero, &cur, FILE_CURRENT)) {
                err = "SetFilePointerEx query failed";
                return false;
            }
            seekp.QuadPart = static_cast<LONGLONG>(off);
            if (!SetFilePointerEx(wh, seekp, nullptr, FILE_BEGIN)) {
                err = "SetFilePointerEx seek failed";
                return false;
            }
            while (done < n) {
                const DWORD chunk = static_cast<DWORD>(std::min<size_t>(n - done, 1u << 20));
                DWORD got = 0;
                if (!ReadFile(wh, dst + done, chunk, &got, nullptr) || got == 0) {
                    (void)SetFilePointerEx(wh, cur, nullptr, FILE_BEGIN);
                    err = "ReadFile failed while reading GGUF header";
                    return false;
                }
                done += static_cast<size_t>(got);
            }
            (void)SetFilePointerEx(wh, cur, nullptr, FILE_BEGIN);
#else
            (void)mu;
            const int fd = static_cast<int>(h);
            while (done < n) {
                const ssize_t got = ::pread(fd, dst + done, n - done, static_cast<off_t>(off + done));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    err = std::string("pread failed while reading GGUF header: ") + std::strerror(errno);
                    return false;
                }
                if (got == 0) {
                    err = "short pread while reading GGUF header";
                    return false;
                }
                done += static_cast<size_t>(got);
            }
#endif
            return true;
        }

        bool read_bytes(uint8_t * dst, size_t n) {
            if (pos > size || n > size - pos) {
                err = "unexpected EOF while reading GGUF header";
                return false;
            }
            while (n > 0) {
                if (pos >= buf_off && pos < buf_off + buf_len) {
                    const size_t avail = static_cast<size_t>(buf_off + buf_len - pos);
                    const size_t take = std::min(avail, n);
                    std::memcpy(dst, buf.data() + static_cast<size_t>(pos - buf_off), take);
                    dst += take;
                    pos += take;
                    n -= take;
                    continue;
                }
                if (n >= buf.size()) {
                    if (!read_at(pos, dst, n)) return false;
                    pos += n;
                    return true;
                }
                const size_t want = static_cast<size_t>(std::min<uint64_t>(buf.size(), size - pos));
                if (!read_at(pos, buf.data(), want)) return false;
                buf_off = pos;
                buf_len = want;
            }
            return true;
        }

        bool skip(uint64_t n) {
            if (n > size - pos) {
                err = "GGUF header field extends past end of file";
                return false;
            }
            pos += n;
            return true;
        }

        bool rd_u32(uint32_t & v) {
            uint8_t b[4];
            if (!read_bytes(b, 4u)) return false;
            std::memcpy(&v, b, 4u);
            return true;
        }
        bool rd_u64(uint64_t & v) {
            uint8_t b[8];
            if (!read_bytes(b, 8u)) return false;
            std::memcpy(&v, b, 8u);
            return true;
        }
        bool rd_str(std::string & s, size_t max_keep = (1u << 20)) {
            uint64_t n = 0;
            if (!rd_u64(n)) return false;
            if (n > size - pos) {
                err = "GGUF string length extends past end of file";
                return false;
            }
            if (n > max_keep) {
                // Skip giant string payload in O(1) without truncating the rest of the header!
                s.clear();
                return skip(n);
            }
            s.resize(static_cast<size_t>(n));
            if (n > 0 && !read_bytes(reinterpret_cast<uint8_t *>(&s[0]), static_cast<size_t>(n))) {
                s.clear();
                return false;
            }
            return true;
        }
    };

    stream_reader sr;
    sr.h = native_h;
    sr.size = fsize;
    sr.mu = win_io_mu;
    sr.buf.resize(65536u);

    uint8_t magic[4] = {};
    if (!sr.read_bytes(magic, 4u)) {
        out.inconclusive = true;
        out.error = sr.err;
        return false;
    }
    if (std::memcmp(magic, "GGUF", 4u) != 0) {
        return false;
    }
    out.is_gguf = true;

    auto mark_inconclusive = [&](const std::string & why) -> bool {
        out.inconclusive = true;
        out.error = why.empty() ? (sr.err.empty() ? "incomplete GGUF header" : sr.err) : why;
        return false;
    };

    auto scalar_sz = [](uint32_t vt) -> size_t {
        switch (vt) {
            case 0: case 1: case 7: return 1u;
            case 2: case 3: return 2u;
            case 4: case 5: case 6: return 4u;
            case 10: case 11: case 12: return 8u;
            default: return 0u;
        }
    };
    auto read_u64_elem = [&](uint32_t et, uint64_t & val) -> bool {
        const size_t sz = scalar_sz(et);
        if (sz == 0u) return false;
        uint8_t raw[8] = {};
        if (!sr.read_bytes(raw, sz)) return false;
        if (et == 0u) val = raw[0];
        else if (et == 1u) { const int8_t s = static_cast<int8_t>(raw[0]); if (s < 0) return false; val = static_cast<uint64_t>(s); }
        else if (et == 2u) { uint16_t u = 0; std::memcpy(&u, raw, 2u); val = u; }
        else if (et == 3u) { int16_t s = 0; std::memcpy(&s, raw, 2u); if (s < 0) return false; val = static_cast<uint64_t>(s); }
        else if (et == 4u) { uint32_t u = 0; std::memcpy(&u, raw, 4u); val = u; }
        else if (et == 5u) { int32_t s = 0; std::memcpy(&s, raw, 4u); if (s < 0) return false; val = static_cast<uint64_t>(s); }
        else if (et == 10u) { uint64_t u = 0; std::memcpy(&u, raw, 8u); val = u; }
        else if (et == 11u) { int64_t s = 0; std::memcpy(&s, raw, 8u); if (s < 0) return false; val = static_cast<uint64_t>(s); }
        else return false;
        return true;
    };
    auto skip_val = [&](uint32_t vt, int64_t * out_int, std::vector<uint64_t> * out_u64_arr) -> bool {
        if (vt == 8u) {
            uint64_t n = 0;
            if (!sr.rd_u64(n)) return false;
            return sr.skip(n);
        }
        if (vt == 9u) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!sr.rd_u32(et) || !sr.rd_u64(cnt)) return false;
            if (et == 8u) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t sl = 0;
                    if (!sr.rd_u64(sl) || !sr.skip(sl)) return false;
                }
                return true;
            }
            const size_t esz = scalar_sz(et);
            if (esz == 0u || cnt > (sr.size - sr.pos) / esz) {
                sr.err = "GGUF array extends past end of file";
                return false;
            }
            if (out_u64_arr && cnt <= 65536u && et != 6u && et != 7u && et != 12u) {
                out_u64_arr->clear();
                out_u64_arr->reserve(static_cast<size_t>(cnt));
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t v = 0;
                    if (!read_u64_elem(et, v)) {
                        out_u64_arr->clear();
                        return sr.skip((cnt - i - 1u) * esz);
                    }
                    out_u64_arr->push_back(v);
                }
                return true;
            }
            return sr.skip(cnt * esz);
        }
        const size_t sz = scalar_sz(vt);
        if (sz == 0u) {
            sr.err = "unknown GGUF metadata value type";
            return false;
        }
        uint8_t raw[8] = {};
        if (!sr.read_bytes(raw, sz)) return false;
        if (out_int) {
            if (vt == 0u) *out_int = static_cast<int64_t>(raw[0]);
            else if (vt == 1u) *out_int = static_cast<int64_t>(static_cast<int8_t>(raw[0]));
            else if (vt == 2u) { uint16_t u = 0; std::memcpy(&u, raw, 2u); *out_int = static_cast<int64_t>(u); }
            else if (vt == 3u) { int16_t i = 0; std::memcpy(&i, raw, 2u); *out_int = i; }
            else if (vt == 4u) { uint32_t u = 0; std::memcpy(&u, raw, 4u); *out_int = static_cast<int64_t>(u); }
            else if (vt == 5u) { int32_t i = 0; std::memcpy(&i, raw, 4u); *out_int = i; }
            else if (vt == 10u) { uint64_t u = 0; std::memcpy(&u, raw, 8u); *out_int = static_cast<int64_t>(u); }
            else if (vt == 11u) { int64_t i = 0; std::memcpy(&i, raw, 8u); *out_int = i; }
        }
        return true;
    };

    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!sr.rd_u32(ver) || (ver != 2u && ver != 3u) || !sr.rd_u64(n_tensors) || !sr.rd_u64(n_kv)) {
        return mark_inconclusive("invalid or truncated GGUF preamble");
    }
    out.tensor_count = n_tensors;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!sr.rd_str(key, 65536u) || !sr.rd_u32(vt)) {
            return mark_inconclusive("truncated GGUF metadata key/type");
        }
        if (key == "general.architecture" && vt == 8u) {
            if (!sr.rd_str(out.arch, 4096u)) {
                return mark_inconclusive("truncated general.architecture value");
            }
            continue;
        }
        if (key == "general.name" && vt == 8u) {
            if (!sr.rd_str(out.general_name, 4096u)) {
                return mark_inconclusive("truncated general.name value");
            }
            continue;
        }
        const bool is_ple_dim = ends_with(key, ".embedding_length_per_layer_input");
        const bool is_ple_mult = ends_with(key, ".ple.layer_multipliers");
        const bool is_ple_offs = ends_with(key, ".ple.head_offsets");
        const bool is_ple_vsz  = ends_with(key, ".ple.head_vocab_sizes");
        if (ends_with(key, ".ple.layers") || ends_with(key, ".engram.layers") ||
            is_ple_offs || is_ple_dim) {
            out.declares_ple = true;
        }
        int64_t ival = 0;
        const bool is_nextn  = ends_with(key, ".nextn_predict_layers");
        const bool is_blks   = ends_with(key, ".block_count");
        const bool is_embd   = ends_with(key, ".embedding_length");
        const bool is_sp_no  = (key == "split.no");
        const bool is_sp_cnt = (key == "split.count");
        const bool is_sp_tc  = (key == "split.tensors.count");
        std::vector<uint64_t> * arr_dst = is_ple_mult ? &out.ple_multipliers
                                        : is_ple_offs ? &out.ple_head_offsets
                                        : is_ple_vsz  ? &out.ple_head_vocab_sizes
                                                      : nullptr;
        if (!skip_val(vt, (is_nextn || is_ple_dim || is_blks || is_embd || is_sp_no || is_sp_cnt || is_sp_tc) ? &ival : nullptr, arr_dst)) {
            return mark_inconclusive("truncated GGUF metadata value for key '" + key + "'");
        }
        if (is_sp_no && vt == 2u && ival >= 0 && ival <= 65535) {
            out.has_split_no = true;
            out.split_no = static_cast<uint16_t>(ival);
        }
        if (is_sp_cnt && vt == 2u && ival >= 0 && ival <= 65535) {
            out.has_split_count = true;
            out.split_count = static_cast<uint16_t>(ival);
        }
        if (is_sp_tc && vt != 7u && vt != 6u && vt != 8u && vt != 9u && vt != 12u && ival >= 0) {
            out.has_split_tensors_count = true;
            out.split_tensors_count = static_cast<uint64_t>(ival);
        }
        if (is_nextn && ival > 0 && ival <= std::numeric_limits<uint32_t>::max()) {
            out.declares_mtp = true;
            out.nextn_predict_layers = static_cast<uint32_t>(ival);
        }
        if (is_ple_dim && ival > 0 && ival <= std::numeric_limits<uint32_t>::max()) {
            out.ple_dim = static_cast<uint32_t>(ival);
        }
        if (is_blks && ival > 0 && ival <= std::numeric_limits<uint32_t>::max()) {
            out.has_block_count = true;
            out.block_count = static_cast<uint32_t>(ival);
        }
        if (is_embd && ival > 0 && ival <= std::numeric_limits<uint32_t>::max()) {
            out.has_embedding_length = true;
            out.embedding_length = static_cast<uint32_t>(ival);
        }
    }
    if (!out.ple_head_offsets.empty() && out.ple_head_offsets.size() == out.ple_head_vocab_sizes.size()) {
        for (size_t h = 0; h < out.ple_head_offsets.size(); ++h) {
            const uint64_t end = out.ple_head_offsets[h] + out.ple_head_vocab_sizes[h];
            if (end > out.ple_rows_needed) out.ple_rows_needed = end;
        }
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string tname;
        uint32_t nd = 0;
        if (!sr.rd_str(tname, 65536u) || !sr.rd_u32(nd) || nd > 8u) {
            return mark_inconclusive("truncated GGUF tensor directory entry");
        }
        uint64_t dims[8] = {};
        for (uint32_t d = 0; d < nd; ++d) {
            if (!sr.rd_u64(dims[d])) {
                return mark_inconclusive("truncated GGUF tensor dimensions");
            }
        }
        if (!sr.skip(12u)) {
            return mark_inconclusive("truncated GGUF tensor type/offset");
        }
        if (tname == "per_layer_token_embd.weight") {
            out.has_embedded_ple = true;
            out.has_ple_weight   = true;
            out.ple_weight_ndims = nd;
            out.ple_weight_ne0   = (nd >= 1u) ? dims[0] : 0u;
            out.ple_weight_ne1   = (nd >= 2u) ? dims[1] : 1u;
        } else if (tname.find("engram.") != std::string::npos) {
            out.has_embedded_ple = true;
        }
        if (tname == "blk.0.hc_attn_norm.weight" || tname == "blk.0.attn_norm.weight" ||
            tname == "layers.0.attention_norm.weight") {
            out.has_trunk_blk0 = true;
        }
        // N-P1-01: Keep tensor role, block index, and dimensions TOGETHER (never decouple file-wide
        // projection flag from block indices or discard projection dimensions!).
        const uint64_t d0 = (nd >= 1u) ? dims[0] : 0u;
        const uint64_t d1 = (nd >= 2u) ? dims[1] : 0u;
        if (starts_with(tname, "blk.")) {
            const size_t dot2 = tname.find('.', 4u);
            if (dot2 != std::string::npos && dot2 > 4u && tname.compare(dot2, 7u, ".nextn.") == 0) {
                const std::string idx_str = tname.substr(4u, dot2 - 4u);
                // N-P1-01: Require canonical loader decimal index spelling (`blk.0.*`, `blk.1.*`, ...;
                // reject zero-padded `blk.01.*` / `blk.00.*` that exact loader tensor lookup rejects!).
                bool canonical_digits = !idx_str.empty() && idx_str.size() <= 6u &&
                                        (idx_str.size() == 1u || idx_str[0] != '0');
                for (char ch : idx_str) {
                    if (!std::isdigit(static_cast<unsigned char>(ch))) {
                        canonical_digits = false;
                        break;
                    }
                }
                if (canonical_digits) {
                    const uint32_t blk_i = static_cast<uint32_t>(std::strtoul(idx_str.c_str(), nullptr, 10));
                    const std::string suf = tname.substr(dot2 + 7u);
                    if (suf == "eh_proj.weight") {
                        out.mtp_tensors.push_back({mtp_tensor_entry::role_t::eh_proj, true, blk_i, nd, d0, d1});
                    } else if (suf == "eh_proj_embd.weight") {
                        out.mtp_tensors.push_back({mtp_tensor_entry::role_t::eh_proj_embd, true, blk_i, nd, d0, d1});
                    } else if (suf == "eh_proj_hidden.weight") {
                        out.mtp_tensors.push_back({mtp_tensor_entry::role_t::eh_proj_hidden, true, blk_i, nd, d0, d1});
                    } else if (suf == "enorm.weight" || suf == "hnorm.weight" || suf == "shared_head_norm.weight") {
                        out.mtp_tensors.push_back({mtp_tensor_entry::role_t::norm, true, blk_i, nd, d0, d1});
                    } else if (suf == "shared_head_output.weight" || suf == "hc_attn_norm.weight" ||
                               suf == "hc_ffn_norm.weight" || suf == "attn_norm.weight" || suf == "ffn_norm.weight") {
                        out.mtp_tensors.push_back({mtp_tensor_entry::role_t::other, true, blk_i, nd, d0, d1});
                    }
                }
            }
        } else if (tname == "mtp.eh_proj.weight") {
            out.mtp_tensors.push_back({mtp_tensor_entry::role_t::eh_proj, false, 0u, nd, d0, d1});
        } else if (tname == "mtp.fc.weight") {
            out.mtp_tensors.push_back({mtp_tensor_entry::role_t::mtp_fc, false, 0u, nd, d0, d1});
        } else if (tname == "mtp.enorm.weight" || tname == "mtp.hnorm.weight" ||
                   tname == "mtp.norm.weight" || tname == "mtp.shared_head.norm.weight") {
            out.mtp_tensors.push_back({mtp_tensor_entry::role_t::norm, false, 0u, nd, d0, d1});
        }
    }
    // N-P1-01: Embedded MTP presence requires a supported projection tensor with valid dimensions
    // at the computed trunk index (a lone norm MUST NOT suppress sibling MTP discovery!).
    out.has_embedded_mtp = has_valid_mtp_projection(out, /*expected_embd=*/0u, /*allow_split_proj=*/true);
    out.complete = true;
    return true;
}

bool sniff_gguf_companion_info_rooted(const verified_os_handle & root_handle,
                                      const std::filesystem::path & root_dir,
                                      const std::string & norm_rel,
                                      gguf_header_companion_info & out) {
    out = gguf_header_companion_info{};
    file_identity fid;
    std::string dummy_sha, verr;
#if defined(_WIN32)
    HANDLE kh = INVALID_HANDLE_VALUE;
    if (!open_rooted_verify_win(reinterpret_cast<HANDLE>(root_handle.native_handle()),
                                root_dir, norm_rel, /*compute_hash=*/false, fid, dummy_sha, &kh, verr) ||
        kh == INVALID_HANDLE_VALUE) {
        out.inconclusive = true;
        out.error = verr;
        return false;
    }
    const bool ok = sniff_gguf_header_from_handle(reinterpret_cast<intptr_t>(kh), fid.size, out);
    CloseHandle(kh);
    return ok;
#else
    (void)root_dir;
    int kfd = -1;
    if (!open_rooted_verify_posix(static_cast<int>(root_handle.native_handle()),
                                  norm_rel, /*compute_hash=*/false, fid, dummy_sha, &kfd, verr) ||
        kfd < 0) {
        out.inconclusive = true;
        out.error = verr;
        return false;
    }
    const bool ok = sniff_gguf_header_from_handle(static_cast<intptr_t>(kfd), fid.size, out);
    ::close(kfd);
    return ok;
#endif
}

// R4-P1-04: Probe ONE optional known filename relative to a pinned root handle without
// enumerating unrelated directory siblings, distinguishing absence from symlink/FIFO/access error!
bool probe_optional_rooted_file(const verified_os_handle & root_handle,
                                const std::filesystem::path & root_dir,
                                const std::string & rel_path,
                                bool & exists_out,
                                std::string & err_out) {
    exists_out = false;
    err_out.clear();
    std::string norm_rel;
    if (!normalize_relative_path(rel_path, norm_rel, &err_out)) return false;
    const auto segs = split_norm_segments(norm_rel);
    if (segs.empty()) {
        err_out = "empty optional sibling relative path";
        return false;
    }
#if defined(_WIN32)
    (void)root_handle;
    std::filesystem::path cur = root_dir;
    for (size_t i = 0; i + 1u < segs.size(); ++i) {
        cur /= std::filesystem::u8path(segs[i]);
        const DWORD attrs = GetFileAttributesW(cur.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES) {
            const DWORD le = GetLastError();
            if (le == ERROR_FILE_NOT_FOUND || le == ERROR_PATH_NOT_FOUND) return true;
            err_out = "cannot inspect directory for optional sibling '" + norm_rel +
                      "' (Windows error " + std::to_string(le) + ")";
            return false;
        }
        if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0 || (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            err_out = "refusing symlink/junction or non-directory component for optional sibling: " + norm_rel;
            return false;
        }
    }
    cur /= std::filesystem::u8path(segs.back());
    const DWORD attrs = GetFileAttributesW(cur.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        const DWORD le = GetLastError();
        if (le == ERROR_FILE_NOT_FOUND || le == ERROR_PATH_NOT_FOUND) return true;
        err_out = "cannot access optional sibling '" + norm_rel + "' (Windows error " + std::to_string(le) + ")";
        return false;
    }
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
        (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        (attrs & FILE_ATTRIBUTE_DEVICE) != 0) {
        err_out = "refusing symlink, junction, directory, or device for selected optional sibling: " + norm_rel;
        return false;
    }
    exists_out = true;
    return true;
#else
    (void)root_dir;
    int cur_fd = static_cast<int>(root_handle.native_handle());
    fd_guard owned_dir;
    for (size_t i = 0; i + 1u < segs.size(); ++i) {
        const int next_fd = ::openat(cur_fd, segs[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next_fd < 0) {
            if (errno == ENOENT) return true;
            err_out = (errno == ELOOP || errno == ENOTDIR)
                          ? ("refusing symlink or non-directory component for optional sibling: " + norm_rel)
                          : ("cannot access directory for optional sibling '" + norm_rel + "': " + std::strerror(errno));
            return false;
        }
        if (owned_dir.fd >= 0) ::close(owned_dir.fd);
        owned_dir.fd = next_fd;
        cur_fd = next_fd;
    }
    struct stat st{};
    if (::fstatat(cur_fd, segs.back().c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
        if (errno == ENOENT) return true;
        err_out = "cannot inspect optional sibling '" + norm_rel + "': " + std::strerror(errno);
        return false;
    }
    if (S_ISLNK(st.st_mode)) {
        err_out = "refusing symlink for selected optional sibling: " + norm_rel;
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err_out = "refusing non-regular file for selected optional sibling: " + norm_rel;
        return false;
    }
    exists_out = true;
    return true;
#endif
}

bool is_companion_like_basename(const std::string & filename) {
    const std::string low = fold_ascii_lower(filename);
    return starts_with(low, "mmproj") || low == "vision.json" || low == "vision.bin" ||
           starts_with(low, "mtp-") || low == "mtp.gguf" ||
           starts_with(low, "ple-") || starts_with(low, "drafter") || starts_with(low, "draft") ||
           starts_with(low, "dspark") || starts_with(low, "dflash") || starts_with(low, "dfly2");
}

bool is_explicit_external_drafter_role(const std::string & role) {
    return role == "drafter" || role == "drafter_aux" || role == "mtp";
}

bool is_explicit_external_companion_role(const std::string & role) {
    return is_explicit_external_drafter_role(role) || role == "mmproj" || role == "ple";
}

bool has_parent_traversal_or_control(const std::string & raw_p, std::string & err_out) {
    err_out.clear();
    if (raw_p.empty()) {
        err_out = "empty external companion path";
        return true;
    }
    for (unsigned char c : raw_p) {
        if (c == '\0' || c < 0x20 || c == 0x7f) {
            err_out = "control or NUL byte in external companion path";
            return true;
        }
    }
    size_t pos = 0;
    while (pos <= raw_p.size()) {
        size_t sep = raw_p.find_first_of("/\\", pos);
        if (sep == std::string::npos) sep = raw_p.size();
        const std::string seg = raw_p.substr(pos, sep - pos);
        if (seg == "..") {
            err_out = "path traversal segment '..' is not allowed in external companion path";
            return true;
        }
        if (sep == raw_p.size()) break;
        pos = sep + 1u;
    }
    return false;
}

std::string resolve_mmproj_dir_to_vision_json(const std::string & raw_p) {
    if (raw_p.empty()) return raw_p;
    std::string trimmed = raw_p;
    while (trimmed.size() > 1u &&
           (trimmed.back() == '/' || trimmed.back() == '\\') &&
           trimmed[trimmed.size() - 2u] != ':') {
        trimmed.pop_back();
    }
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::u8path(trimmed);
    const auto st                 = std::filesystem::symlink_status(p, ec);
    if (!ec && std::filesystem::exists(st) && std::filesystem::is_directory(st) &&
        !std::filesystem::is_symlink(st)) {
        return path_u8(p / "vision.json");
    }
    return raw_p;
}

// Validates a rooted MoonViT mmproj companion (vision.json or vision.bin + sibling vision.json).
// Sets handled_out = true when leaf_low ends with .json or .bin (so callers skip GGUF sniffing).
bool validate_rooted_moonvit_mmproj(const verified_shard_member & vm,
                                    const verified_os_handle & dir_handle,
                                    const std::filesystem::path & dir_path,
                                    const std::string & rel_prefix,
                                    const std::string & leaf_low,
                                    const std::string & display_name,
                                    const char * msg_prefix,
                                    bool & handled_out,
                                    std::string & err_out) {
    handled_out = false;
    err_out.clear();
    if (ends_with(leaf_low, ".json")) {
        handled_out = true;
        if (leaf_low != "vision.json") {
            err_out = std::string(msg_prefix) + " JSON companion must be named vision.json: " + display_name;
            return false;
        }
        std::string body, rerr;
        if (!read_verified_member_bytes(vm, body, rerr, 8u * 1024u * 1024u)) {
            err_out = std::string(msg_prefix) + " vision.json unreadable: " + rerr;
            return false;
        }
        const std::string bin_rel = rel_prefix.empty() ? std::string("vision.bin") : (rel_prefix + "vision.bin");
        file_identity bin_fid;
        std::string bin_sha, berr;
#if defined(_WIN32)
        HANDLE bin_h = INVALID_HANDLE_VALUE;
        const bool bin_ok = open_rooted_verify_win(
            reinterpret_cast<HANDLE>(dir_handle.native_handle()),
            dir_path, bin_rel, /*compute_hash=*/false, bin_fid, bin_sha, &bin_h, berr);
        if (bin_h != INVALID_HANDLE_VALUE) CloseHandle(bin_h);
#else
        (void) dir_path;
        int bin_fd = -1;
        const bool bin_ok = open_rooted_verify_posix(
            static_cast<int>(dir_handle.native_handle()),
            bin_rel, /*compute_hash=*/false, bin_fid, bin_sha, &bin_fd, berr);
        if (bin_fd >= 0) ::close(bin_fd);
#endif
        if (!bin_ok || !bin_fid.valid || bin_fid.size == 0u) {
            err_out = std::string(msg_prefix) + " vision.json requires a valid non-empty sibling vision.bin: " +
                      (berr.empty() ? bin_rel : berr);
            return false;
        }
        std::string verr;
        if (!validate_vision_json_manifest(body, bin_fid.size, verr)) {
            err_out = std::string(msg_prefix) + " vision.json invalid: " + verr;
            return false;
        }
        return true;
    }
    if (ends_with(leaf_low, ".bin")) {
        handled_out = true;
        if (leaf_low != "vision.bin") {
            err_out = std::string(msg_prefix) + " binary companion must be named vision.bin: " + display_name;
            return false;
        }
        if (vm.size == 0u) {
            err_out = std::string(msg_prefix) + " vision.bin is empty: " + display_name;
            return false;
        }
        const std::string json_rel = rel_prefix.empty() ? std::string("vision.json") : (rel_prefix + "vision.json");
        file_identity json_fid;
        std::string json_sha, jerr;
        std::shared_ptr<verified_os_handle> jh;
#if defined(_WIN32)
        HANDLE json_h = INVALID_HANDLE_VALUE;
        const bool json_ok = open_rooted_verify_win(
            reinterpret_cast<HANDLE>(dir_handle.native_handle()),
            dir_path, json_rel, /*compute_hash=*/false, json_fid, json_sha, &json_h, jerr);
        if (json_ok && json_h != INVALID_HANDLE_VALUE) {
            jh = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(json_h));
        } else if (json_h != INVALID_HANDLE_VALUE) {
            CloseHandle(json_h);
        }
#else
        (void) dir_path;
        int json_fd = -1;
        const bool json_ok = open_rooted_verify_posix(
            static_cast<int>(dir_handle.native_handle()),
            json_rel, /*compute_hash=*/false, json_fid, json_sha, &json_fd, jerr);
        if (json_ok && json_fd >= 0) {
            jh = verified_os_handle_factory::wrap(static_cast<intptr_t>(json_fd));
        } else if (json_fd >= 0) {
            ::close(json_fd);
        }
#endif
        if (!json_ok || !json_fid.valid || !jh || !jh->valid() || json_fid.size == 0u) {
            err_out = std::string(msg_prefix) + " vision.bin requires a valid non-empty sibling vision.json: " +
                      (jerr.empty() ? json_rel : jerr);
            return false;
        }
        constexpr uint64_t kMaxVisionJsonBytes = 8ull * 1024ull * 1024ull;
        if (json_fid.size > kMaxVisionJsonBytes) {
            err_out = std::string(msg_prefix) + " sibling vision.json exceeds size limit: " + json_rel;
            return false;
        }
        std::vector<uint8_t> raw_json;
        std::string rerr;
        if (!read_verified_handle_range(*jh, json_fid.size, 0u, json_fid.size, raw_json, rerr)) {
            err_out = std::string(msg_prefix) + " sibling vision.json unreadable: " + rerr;
            return false;
        }
        const std::string body(reinterpret_cast<const char *>(raw_json.data()), raw_json.size());
        std::string verr;
        if (!validate_vision_json_manifest(body, vm.size, verr)) {
            err_out = std::string(msg_prefix) + " vision.json invalid: " + verr;
            return false;
        }
        return true;
    }
    return true;
}

bool validate_external_companion_format(const verified_shard_member & vm, std::string & err_out) {
    err_out.clear();
    if (!vm.handle || !vm.handle->valid()) {
        err_out = "external companion lacks pinned verified handle: " + vm.external_leaf;
        return false;
    }
    const std::string low_leaf = fold_ascii_lower(vm.external_leaf);
    if (vm.role == "mtp") {
        std::string merr;
        if (!verified_member_has_gguf_magic(vm, merr)) {
            err_out = merr.empty()
                          ? ("external MTP companion lacks valid GGUF header: " + vm.external_leaf)
                          : ("external MTP companion header check failed: " + merr);
            return false;
        }
        gguf_header_companion_info ginfo;
        if (!sniff_gguf_header_from_handle(vm.handle->native_handle(), vm.size, ginfo) ||
            !ginfo.is_gguf || !ginfo.complete) {
            err_out = "external MTP companion is not a complete valid GGUF file: " + vm.external_leaf +
                      (ginfo.error.empty() ? "" : (": " + ginfo.error));
            return false;
        }
        return true;
    }
    if (vm.role == "mmproj") {
        if (ends_with(low_leaf, ".json") || ends_with(low_leaf, ".bin")) {
            if (!vm.external_root_handle || !vm.external_root_handle->valid() || vm.external_root.empty()) {
                err_out = "external mmproj companion lacks pinned parent directory handle: " + vm.external_leaf;
                return false;
            }
            bool handled = false;
            const std::filesystem::path ext_root_fs =
#if defined(_WIN32)
                std::filesystem::path(widen(vm.external_root));
#else
                std::filesystem::u8path(vm.external_root);
#endif
            const bool ok = validate_rooted_moonvit_mmproj(
                vm, *vm.external_root_handle, ext_root_fs, /*rel_prefix=*/"", low_leaf, vm.external_leaf,
                "external mmproj", handled, err_out);
            if (handled) return ok;
        }
        std::string merr;
        if (!verified_member_has_gguf_magic(vm, merr)) {
            err_out = merr.empty()
                          ? ("external mmproj companion lacks valid GGUF header: " + vm.external_leaf)
                          : ("external mmproj companion header check failed: " + merr);
            return false;
        }
        gguf_header_companion_info ginfo;
        if (!sniff_gguf_header_from_handle(vm.handle->native_handle(), vm.size, ginfo) ||
            !ginfo.is_gguf || !ginfo.complete) {
            err_out = "external mmproj companion is not a complete valid GGUF file: " + vm.external_leaf +
                      (ginfo.error.empty() ? "" : (": " + ginfo.error));
            return false;
        }
        if (fold_ascii_lower(ginfo.arch) != "clip") {
            err_out = "external mmproj companion must have general.architecture='clip' (got '" +
                      ginfo.arch + "'): " + vm.external_leaf;
            return false;
        }
        return true;
    }
    if (vm.role == "ple") {
        std::string merr;
        if (!verified_member_has_gguf_magic(vm, merr)) {
            err_out = merr.empty()
                          ? ("external PLE companion lacks valid GGUF header: " + vm.external_leaf)
                          : ("external PLE companion header check failed: " + merr);
            return false;
        }
        gguf_header_companion_info ginfo;
        if (!sniff_gguf_header_from_handle(vm.handle->native_handle(), vm.size, ginfo) ||
            !ginfo.is_gguf || !ginfo.complete) {
            err_out = "external PLE companion is not a complete valid GGUF file: " + vm.external_leaf +
                      (ginfo.error.empty() ? "" : (": " + ginfo.error));
            return false;
        }
        if (!ginfo.has_ple_weight || ginfo.tensor_count != 1u) {
            err_out = "external PLE companion must contain exactly one per_layer_token_embd.weight tensor: " +
                      vm.external_leaf;
            return false;
        }
        return true;
    }
    if (vm.role == "drafter" || vm.role == "drafter_aux") {
        if (ends_with(low_leaf, ".json")) {
            std::string body, rerr;
            if (!read_verified_member_bytes(vm, body, rerr, 8u * 1024u * 1024u)) {
                err_out = "external drafter JSON manifest unreadable: " + rerr;
                return false;
            }
            size_t i = 0;
            while (i < body.size() && std::isspace(static_cast<unsigned char>(body[i]))) ++i;
            if (i >= body.size() || body[i] != '{') {
                err_out = "external drafter JSON manifest does not begin with a JSON object: " + vm.external_leaf;
                return false;
            }
            return true;
        }
        if (ends_with(low_leaf, ".bin")) {
            if (vm.size == 0u) {
                err_out = "external drafter binary weights file is empty: " + vm.external_leaf;
                return false;
            }
            return true;
        }
        // GGUF / DFly2 external drafters (--dspark GGUF, --draft-model DFlash2 GGUF, --dfly2 DFly2 GGUF)
        std::string merr;
        if (!verified_member_has_gguf_magic(vm, merr)) {
            err_out = merr.empty()
                          ? ("external drafter companion lacks valid GGUF/DFly2 header: " + vm.external_leaf)
                          : ("external drafter companion header check failed: " + merr);
            return false;
        }
        gguf_header_companion_info ginfo;
        if (!sniff_gguf_header_from_handle(vm.handle->native_handle(), vm.size, ginfo) ||
            !ginfo.is_gguf || !ginfo.complete) {
            err_out = "external drafter companion is not a complete valid GGUF/DFly2 file: " + vm.external_leaf +
                      (ginfo.error.empty() ? "" : (": " + ginfo.error));
            return false;
        }
        return true;
    }
    err_out = "unsupported external companion role: " + vm.role;
    return false;
}

bool pin_external_companion_file(const std::string & raw_p,
                                 const std::string & role,
                                 const std::string & revision,
                                 bool compute_hash,
                                 std::set<std::pair<uint64_t, uint64_t>> & seen_objects,
                                 verified_shard_member & out_vm,
                                 std::string & err_out) {
    err_out.clear();
    if (!is_explicit_external_companion_role(role)) {
        err_out = "role '" + role + "' is not permitted outside verified model root";
        return false;
    }
    const std::string eff_raw_p = (role == "mmproj") ? resolve_mmproj_dir_to_vision_json(raw_p) : raw_p;
    if (has_parent_traversal_or_control(eff_raw_p, err_out)) {
        return false;
    }
    std::error_code ec;
    const std::filesystem::path abs_p = std::filesystem::absolute(std::filesystem::u8path(eff_raw_p), ec);
    if (ec || abs_p.empty()) {
        err_out = "cannot resolve external companion path: " + eff_raw_p;
        return false;
    }
    const std::filesystem::path ext_dir = abs_p.parent_path();
    const std::filesystem::path leaf_p  = abs_p.filename();
    if (ext_dir.empty() || leaf_p.empty()) {
        err_out = "external companion path lacks valid parent directory or filename: " + raw_p;
        return false;
    }
    std::string norm_leaf, nerr;
    if (!normalize_relative_path(path_u8(leaf_p), norm_leaf, &nerr) || norm_leaf.find('/') != std::string::npos) {
        err_out = "invalid external companion filename '" + raw_p + "': " + nerr;
        return false;
    }

    file_identity ext_root_id;
    std::shared_ptr<verified_os_handle> ext_root_handle;
#if defined(_WIN32)
    HANDLE root_raw = open_rooted_dir_win(ext_dir, ext_root_id, err_out);
    if (root_raw == INVALID_HANDLE_VALUE) return false;
    ext_root_handle = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(root_raw));
#else
    const int root_raw = open_rooted_dir_posix(ext_dir, ext_root_id, err_out);
    if (root_raw < 0) return false;
    ext_root_handle = verified_os_handle_factory::wrap(static_cast<intptr_t>(root_raw));
#endif

    file_identity fid;
    std::string actual_sha;
    std::string verr;
    std::shared_ptr<verified_os_handle> mh;
#if defined(_WIN32)
    HANDLE keep_h = INVALID_HANDLE_VALUE;
    const bool opened = open_rooted_verify_win(reinterpret_cast<HANDLE>(ext_root_handle->native_handle()),
                                               ext_dir, norm_leaf, compute_hash, fid, actual_sha, &keep_h, verr);
    if (opened && keep_h != INVALID_HANDLE_VALUE) {
        mh = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(keep_h));
    }
#else
    int keep_fd = -1;
    const bool opened = open_rooted_verify_posix(static_cast<int>(ext_root_handle->native_handle()),
                                                 norm_leaf, compute_hash, fid, actual_sha, &keep_fd, verr);
    if (opened && keep_fd >= 0) {
        mh = verified_os_handle_factory::wrap(static_cast<intptr_t>(keep_fd));
    }
#endif
    if (!opened || !mh || !mh->valid()) {
        err_out = verr.empty() ? ("failed to verify external companion file: " + raw_p) : verr;
        return false;
    }
    if (!seen_objects.emplace(fid.dev_or_vol, fid.ino_or_idx).second) {
        err_out = "duplicate physical file object detected for external companion '" + raw_p + "'";
        return false;
    }

    const std::string ext_root_u8 = path_u8(ext_dir);
    const std::string dir_hash    = sha256_hex(ext_root_u8.data(), ext_root_u8.size()).substr(0u, 12u);

    verified_shard_member vm;
    vm.rel_path               = "external_companion/" + role + "/" + dir_hash + "/" + norm_leaf;
    vm.role                   = role;
    vm.revision               = revision;
    vm.size                   = fid.size;
    vm.sha256                 = actual_sha;
    vm.identity               = fid;
    vm.handle                 = std::move(mh);
    vm.external_root          = ext_root_u8;
    vm.external_leaf          = norm_leaf;
    vm.external_root_identity = ext_root_id;
    vm.external_root_handle   = std::move(ext_root_handle);

    if (!validate_external_companion_format(vm, err_out)) {
        return false;
    }
    out_vm = std::move(vm);
    return true;
}

}  // namespace

verified_shard_set verify_local_model_files(const std::string & primary_path,
                                            const std::vector<std::string> & extra_paths,
                                            const std::string & ple_path,
                                            const std::string & mtp_path,
                                            const std::string & mmproj_path,
                                            const std::string & model_id,
                                            const std::string & revision,
                                            const std::string & drafter_path,
                                            bool auto_pair_companions,
                                            bool compute_hash) {
    verified_shard_set res;
    res.model_id                = model_id;
    res.approved_revision       = revision.empty() ? "local-verified" : revision;
    res.reject_unexpected_files = false;

    if (primary_path.empty()) {
        res.error = "empty primary model path";
        return res;
    }
    std::error_code ec;
    const std::filesystem::path abs_primary = std::filesystem::absolute(std::filesystem::u8path(primary_path), ec);
    if (ec || abs_primary.empty()) {
        res.error = "cannot resolve primary model path: " + primary_path;
        return res;
    }
    const std::filesystem::path primary_parent = abs_primary.parent_path();
    if (primary_parent.empty()) {
        res.error = "cannot determine parent directory for model path: " + primary_path;
        return res;
    }

    const std::string eff_mmproj_path = resolve_mmproj_dir_to_vision_json(mmproj_path);

    // N-P1-01: Resolve one approved package root supporting sibling MTP/, Q8_0/, engram/, drafter/
    // before opening any part, then validate EVERY candidate's own role and location individually!
    std::vector<std::pair<std::string, std::string>> role_companions;
    for (const auto & ep : extra_paths) role_companions.emplace_back(ep, "model");
    if (!ple_path.empty()) role_companions.emplace_back(ple_path, "ple");
    if (!mtp_path.empty()) role_companions.emplace_back(mtp_path, "mtp");
    if (!eff_mmproj_path.empty()) role_companions.emplace_back(eff_mmproj_path, "mmproj");
    if (!drafter_path.empty()) role_companions.emplace_back(drafter_path, "drafter");
    const bool check_auto_sibs = auto_pair_companions && (ple_path.empty() || mtp_path.empty());
    const std::filesystem::path root_dir =
        resolve_local_package_root(primary_parent, role_companions, check_auto_sibs);
    res.verified_root = path_u8(root_dir);

#if defined(_WIN32)
    HANDLE root_raw = open_rooted_dir_win(root_dir, res.root_identity, res.error);
    if (root_raw == INVALID_HANDLE_VALUE) return res;
    res.root_handle = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(root_raw));
#else
    const int root_raw = open_rooted_dir_posix(root_dir, res.root_identity, res.error);
    if (root_raw < 0) return res;
    res.root_handle = verified_os_handle_factory::wrap(static_cast<intptr_t>(root_raw));
#endif

    std::string prim_subdir;
    if (primary_parent != root_dir) {
        std::string nerr;
        if (!normalize_relative_path(path_u8(primary_parent.lexically_relative(root_dir)), prim_subdir, &nerr)) {
            res.error = "primary directory outside verified root: " + nerr;
            return res;
        }
    }

    struct pending_file {
        std::string rel;
        std::string role;
        uint32_t    ord = 0;
        uint32_t    cnt = 0;
    };
    std::vector<pending_file> pending;
    std::unordered_map<std::string, std::string> seen_role_by_fold;
    std::set<uint32_t> covered_model_ordinals;

    auto add_rel_checked = [&](const std::string & norm_rel, const std::string & role,
                               uint32_t forced_ord = 0, uint32_t forced_cnt = 0) -> bool {
        if (is_malformed_split_filename(norm_rel)) {
            res.error = "malformed split shard filename rejected: " + norm_rel;
            return false;
        }
        std::string loc_err;
        if (!validate_local_member_location(norm_rel, prim_subdir, role, /*container_dir_mode=*/false, loc_err)) {
            res.error = loc_err;
            return false;
        }
        const std::string fl = fold_ascii_lower(norm_rel);
        auto sit = seen_role_by_fold.find(fl);
        if (sit != seen_role_by_fold.end()) {
            // N-P1-01: Reject duplicate normalized path with a CONFLICTING role!
            if (sit->second != role) {
                res.error = "conflicting roles assigned to path '" + norm_rel + "': '" +
                            sit->second + "' vs '" + role + "'";
                return false;
            }
            return true;
        }
        seen_role_by_fold[fl] = role;
        std::string gpref;
        uint32_t ord = forced_ord, cnt = forced_cnt;
        if (ord == 0 && cnt == 0) {
            (void)parse_shard_filename(norm_rel, gpref, ord, cnt);
        }
        if (role == "model" && ord > 0) covered_model_ordinals.insert(ord);
        pending.push_back({norm_rel, role, ord, cnt});
        return true;
    };

    struct pending_external_file {
        std::string raw_path;
        std::string role;
    };
    std::vector<pending_external_file> pending_external;

    auto add_file_path = [&](const std::string & raw_p, const std::string & role) -> bool {
        if (raw_p.empty()) return true;
        std::error_code pec;
        const std::filesystem::path ap = std::filesystem::absolute(std::filesystem::u8path(raw_p), pec);
        if (pec || ap.empty()) {
            res.error = "cannot resolve model companion path: " + raw_p;
            return false;
        }
        const std::filesystem::path rel_p = ap.lexically_relative(root_dir);
        std::string norm_rel, nerr;
        if (!rel_p.empty() && normalize_relative_path(path_u8(rel_p), norm_rel, &nerr)) {
            std::string loc_err;
            if (validate_local_member_location(norm_rel, prim_subdir, role, /*container_dir_mode=*/false, loc_err)) {
                return add_rel_checked(norm_rel, role);
            }
            // In-root disallowed subdirectories remain strictly rejected for ple/mmproj (H3/N-P1-01);
            // only drafter/mtp keep in-root fallback while ple/mmproj external pinning applies strictly
            // outside verified_root.
            if (!is_explicit_external_drafter_role(role)) {
                res.error = loc_err;
                return false;
            }
        } else if (!is_explicit_external_companion_role(role)) {
            res.error = "model file '" + raw_p + "' is outside verified model root '" + res.verified_root + "': " + nerr;
            return false;
        }
        std::string terr;
        if (has_parent_traversal_or_control(raw_p, terr)) {
            res.error = "model file '" + raw_p + "' is outside verified model root '" + res.verified_root + "': " + terr;
            return false;
        }
        pending_external.push_back({raw_p, role});
        return true;
    };

    // R4-P1-04: Optional local-dir candidate listing ignores unrelated symlinks/FIFOs without
    // following them; every SELECTED path still opens strictly no-follow regular via open_rooted_verify!
    auto list_dir_anchored = [&](const std::string & subdir, std::vector<std::string> & out_entries) -> bool {
        out_entries.clear();
        std::string lerr;
#if defined(_WIN32)
        if (!list_subdir_regular_files_anchored_win(
                reinterpret_cast<HANDLE>(res.root_handle->native_handle()),
                subdir, false, out_entries, lerr, /*ignore_non_regular=*/true)) {
            res.error = lerr;
            return false;
        }
#else
        if (!list_subdir_regular_files_anchored_posix(
                static_cast<int>(res.root_handle->native_handle()),
                subdir, false, out_entries, lerr, /*ignore_non_regular=*/true)) {
            res.error = lerr;
            return false;
        }
#endif
        std::sort(out_entries.begin(), out_entries.end());
        return true;
    };

    if (!add_file_path(primary_path, "model")) return res;
    for (const std::string & ep : extra_paths) {
        if (!add_file_path(ep, "model")) return res;
    }

    std::vector<std::string> prim_dir_entries;
    bool listed_prim_dir = false;
    auto ensure_prim_dir_listed = [&]() -> bool {
        if (listed_prim_dir) return true;
        listed_prim_dir = true;
        return list_dir_anchored(prim_subdir, prim_dir_entries);
    };

    // N-P1-01 + R7-P1-01: Determine complete model split package identity BEFORE choosing the
    // identity anchor!
    // - Permit an isolated numbered singleton (model-00001-of-00001.gguf with split.count=1 and NO extra parts).
    // - Reject additional model parts alongside a 1-of-1 singleton.
    // - Reject non-first numbered primaries, mixed numbered/unnumbered parts, duplicate ordinals, foreign stems.
    // - For multiple unnumbered local parts, require a verified common split package identity while keeping
    //   a genuine single-file input valid.
    {
        const auto p0 = pending.front();
        size_t model_part_count = 0u;
        bool any_numbered_model = false;
        for (size_t idx = 0u; idx < pending.size(); ++idx) {
            if (pending[idx].role == "model") {
                ++model_part_count;
                if (pending[idx].ord > 0u || pending[idx].cnt > 1u) {
                    any_numbered_model = true;
                }
            }
        }
        if (p0.ord == 1u && p0.cnt == 1u) {
            // R7-P1-01: Valid numbered singleton (00001-of-00001) permitted ONLY when isolated!
            if (model_part_count > 1u) {
                res.error = "numbered singleton split shard '" + p0.rel +
                            "' (1 of 1) cannot be combined with additional model parts";
                return res;
            }
            gguf_header_companion_info s1_info;
            if (sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, p0.rel, s1_info) &&
                s1_info.is_gguf && s1_info.complete) {
                if (s1_info.has_split_count && s1_info.split_count != 1u) {
                    res.error = strf("numbered singleton '%s' declares incompatible split.count=%u (expected 1)",
                                     p0.rel.c_str(), static_cast<unsigned>(s1_info.split_count));
                    return res;
                }
                if (s1_info.has_split_no && s1_info.split_no != 0u) {
                    res.error = strf("numbered singleton '%s' declares incompatible split.no=%u (expected 0)",
                                     p0.rel.c_str(), static_cast<unsigned>(s1_info.split_no));
                    return res;
                }
            }
        } else if (any_numbered_model) {
            if (p0.ord != 1u || p0.cnt <= 1u) {
                res.error = strf("split model primary '%s' must be part 1 of N (got ordinal %u of %u); "
                                 "pass part 1 as primary instead of a non-first or unnumbered shard",
                                 p0.rel.c_str(), p0.ord, p0.cnt);
                return res;
            }
            std::string gpref;
            uint32_t ord0 = 0, cnt0 = 0;
            if (!parse_shard_filename(p0.rel, gpref, ord0, cnt0) || ord0 != 1u || cnt0 <= 1u) {
                res.error = "failed to parse split primary shard filename: " + p0.rel;
                return res;
            }
            const std::string low_rel = fold_ascii_lower(p0.rel);
            const size_t ext_len = ends_with(low_rel, ".gguf_file") ? 10u : 5u;
            const std::string ext = p0.rel.substr(p0.rel.size() - ext_len);
            const std::string base_prefix = gpref.substr(0, gpref.size() - ext_len);
            const size_t p0_slash = p0.rel.rfind('/');
            const std::string p0_leaf = (p0_slash == std::string::npos) ? p0.rel : p0.rel.substr(p0_slash + 1u);
            const std::string p0_canon = canonical_model_quant_stem(p0_leaf);

            // Validate EVERY explicit extra model part against part 1's canonical package identity!
            std::set<uint32_t> explicit_ordinals = {1u};
            for (size_t idx = 1u; idx < pending.size(); ++idx) {
                const auto & ep = pending[idx];
                if (ep.role != "model") continue;
                const size_t es = ep.rel.rfind('/');
                const std::string eleaf = (es == std::string::npos) ? ep.rel : ep.rel.substr(es + 1u);
                if (is_companion_like_basename(eleaf)) {
                    res.error = "explicit extra part looks like a companion, not a backbone shard: " + ep.rel;
                    return res;
                }
                if (!ends_with(fold_ascii_lower(eleaf), fold_ascii_lower(ext))) {
                    res.error = "explicit extra part extension mismatch against primary shard: " + ep.rel;
                    return res;
                }
                if (ep.cnt != cnt0 || ep.ord < 2u || ep.ord > cnt0) {
                    res.error = strf("explicit extra part '%s' has incompatible shard ordinal/count (%u/%u, expected 2..%u/%u)",
                                     ep.rel.c_str(), ep.ord, ep.cnt, cnt0, cnt0);
                    return res;
                }
                if (!explicit_ordinals.insert(ep.ord).second) {
                    res.error = strf("duplicate explicit split shard ordinal %u of %u: %s",
                                     ep.ord, cnt0, ep.rel.c_str());
                    return res;
                }
                if (p0_canon.empty() || canonical_model_quant_stem(eleaf) != p0_canon) {
                    res.error = "explicit split shard '" + ep.rel +
                                "' does not match primary package identity '" + p0_canon + "'";
                    return res;
                }
            }

            for (uint32_t i = 2u; i <= cnt0; ++i) {
                if (covered_model_ordinals.count(i)) continue;
                const std::string same_stem = base_prefix + strf("-%05u-of-%05u", i, cnt0) + ext;
                if (seen_role_by_fold.count(fold_ascii_lower(same_stem))) continue;

                if (!ensure_prim_dir_listed()) return res;
                std::string chosen;
                for (const std::string & cand : prim_dir_entries) {
                    if (fold_ascii_lower(cand) == fold_ascii_lower(same_stem)) {
                        chosen = cand;
                        break;
                    }
                }
                if (chosen.empty()) {
                    // N-P1-01: Search for a unique mixed-name split part (-0000i-of-0000N):
                    // require matching extension, non-companion basename, AND full canonical
                    // model+quant identity match (never match on just the first dash token!).
                    std::vector<std::string> mixed_cands;
                    for (const std::string & cand : prim_dir_entries) {
                        const size_t cs = cand.rfind('/');
                        const std::string cleaf = (cs == std::string::npos) ? cand : cand.substr(cs + 1u);
                        if (is_companion_like_basename(cleaf)) continue;
                        if (!ends_with(fold_ascii_lower(cleaf), fold_ascii_lower(ext))) continue;
                        if (p0_canon.empty() || canonical_model_quant_stem(cleaf) != p0_canon) continue;
                        std::string cg;
                        uint32_t cord = 0, ccnt = 0;
                        if (parse_shard_filename(cand, cg, cord, ccnt) && cord == i && ccnt == cnt0) {
                            mixed_cands.push_back(cand);
                        }
                    }
                    if (mixed_cands.size() == 1u) {
                        chosen = mixed_cands[0];
                    } else if (mixed_cands.size() > 1u) {
                        res.error = strf("ambiguous mixed-name split shard candidates for part %u of %u in '%s'",
                                         i, cnt0, prim_subdir.empty() ? "." : prim_subdir.c_str());
                        return res;
                    } else {
                        // Phase 6 Hotfix 1: Match gguf_model_file::open()'s sibling shared Engram/PLE
                        // split shard convention (<family>-engram-0000i-of-0000N.gguf), strictly gated
                        // on rooted GGUF header metadata (arch, split.count, split.no, split.tensors.count,
                        // and single PLE tensor) so unrelated or untrusted files can never match.
                        const std::string engram_tail =
                            fold_ascii_lower(strf("-engram-%05u-of-%05u", i, cnt0) + ext);
                        const std::string p0_low_leaf = fold_ascii_lower(p0_leaf);
                        gguf_header_companion_info p0_hdr;
                        const bool p0_ok =
                            sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, p0.rel, p0_hdr) &&
                            p0_hdr.is_gguf && p0_hdr.complete && !p0_hdr.arch.empty();
                        std::vector<std::string> engram_cands;
                        if (p0_ok) {
                            for (const std::string & cand : prim_dir_entries) {
                                const size_t cs = cand.rfind('/');
                                const std::string cleaf =
                                    (cs == std::string::npos) ? cand : cand.substr(cs + 1u);
                                if (is_companion_like_basename(cleaf)) continue;
                                const std::string clow = fold_ascii_lower(cleaf);
                                if (clow.size() <= engram_tail.size() || !ends_with(clow, engram_tail)) continue;
                                const std::string fam = clow.substr(0, clow.size() - engram_tail.size());
                                if (fam.empty()) continue;
                                if (!starts_with(p0_low_leaf, fam + "-")) continue;
                                gguf_header_companion_info chdr;
                                if (!sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, cand, chdr) ||
                                    !chdr.is_gguf || !chdr.complete) {
                                    continue;
                                }
                                if (chdr.tensor_count != 1u || !chdr.has_ple_weight) continue;
                                if (chdr.arch != p0_hdr.arch) continue;
                                if (!chdr.has_split_count || chdr.split_count != cnt0) continue;
                                if (!chdr.has_split_no || chdr.split_no != static_cast<uint16_t>(i - 1u)) continue;
                                if (p0_hdr.has_split_tensors_count &&
                                    (!chdr.has_split_tensors_count ||
                                     chdr.split_tensors_count != p0_hdr.split_tensors_count)) {
                                    continue;
                                }
                                engram_cands.push_back(cand);
                            }
                        }
                        if (engram_cands.size() == 1u) {
                            chosen = engram_cands[0];
                        } else if (engram_cands.size() > 1u) {
                            res.error = strf("ambiguous sibling engram split shard candidates for part %u of %u in '%s'",
                                             i, cnt0, prim_subdir.empty() ? "." : prim_subdir.c_str());
                            return res;
                        } else {
                            // Fall back to expected same-stem path so handle-open reports exact missing file.
                            chosen = same_stem;
                        }
                    }
                }
                if (!add_rel_checked(chosen, "model", i, cnt0)) return res;
            }
        } else if (model_part_count > 1u) {
            // N-P1-01: Multiple unnumbered local parts MUST establish a verified common split
            // package identity (matching canonical model+quant stem, complete GGUF split metadata,
            // AND matching non-empty architecture + general.name) instead of trusting split counts alone!
            const std::string low_rel = fold_ascii_lower(p0.rel);
            const size_t ext_len = ends_with(low_rel, ".gguf_file") ? 10u : (ends_with(low_rel, ".gguf") ? 5u : 0u);
            if (ext_len == 0u) {
                res.error = "multi-part unnumbered model primary must be a GGUF file: " + p0.rel;
                return res;
            }
            const std::string ext = p0.rel.substr(p0.rel.size() - ext_len);
            const size_t p0_slash = p0.rel.rfind('/');
            const std::string p0_leaf = (p0_slash == std::string::npos) ? p0.rel : p0.rel.substr(p0_slash + 1u);
            const std::string p0_canon = canonical_model_quant_stem(p0_leaf);

            gguf_header_companion_info p0_hdr;
            if (!sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, p0.rel, p0_hdr) ||
                !p0_hdr.is_gguf || !p0_hdr.complete) {
                res.error = "multi-part unnumbered model primary is not a readable GGUF: " + p0.rel;
                return res;
            }
            if (p0_hdr.arch.empty() || p0_hdr.general_name.empty()) {
                res.error = "multi-part unnumbered local split requires common general.architecture and "
                            "general.name package identity on every shard: " + p0.rel;
                return res;
            }
            if (!p0_hdr.has_split_count || p0_hdr.split_count != model_part_count ||
                !p0_hdr.has_split_no || p0_hdr.split_no != 0u || !p0_hdr.has_split_tensors_count) {
                res.error = "multi-part unnumbered primary lacks complete split metadata (split.no=0, split.count, "
                            "split.tensors.count): " + p0.rel;
                return res;
            }
            uint64_t total_tensors_seen = p0_hdr.tensor_count;
            uint16_t part_idx = 0u;
            for (size_t idx = 1u; idx < pending.size(); ++idx) {
                const auto & ep = pending[idx];
                if (ep.role != "model") continue;
                ++part_idx;
                const size_t es = ep.rel.rfind('/');
                const std::string eleaf = (es == std::string::npos) ? ep.rel : ep.rel.substr(es + 1u);
                if (is_companion_like_basename(eleaf)) {
                    res.error = "unnumbered extra part looks like a companion, not a backbone shard: " + ep.rel;
                    return res;
                }
                if (!ends_with(fold_ascii_lower(eleaf), fold_ascii_lower(ext))) {
                    res.error = "unnumbered extra part extension mismatch against primary shard: " + ep.rel;
                    return res;
                }
                if (p0_canon.empty() || canonical_model_quant_stem(eleaf) != p0_canon) {
                    res.error = "unnumbered multi-part model shard '" + ep.rel +
                                "' does not match primary package identity '" + p0_canon + "'";
                    return res;
                }
                gguf_header_companion_info ep_hdr;
                if (!sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, ep.rel, ep_hdr) ||
                    !ep_hdr.is_gguf || !ep_hdr.complete) {
                    res.error = "unnumbered extra model shard is not a readable GGUF: " + ep.rel;
                    return res;
                }
                if (ep_hdr.arch != p0_hdr.arch || ep_hdr.general_name != p0_hdr.general_name) {
                    res.error = "unnumbered multi-part model shard '" + ep.rel +
                                "' lacks matching common split package identity (general.architecture/general.name)";
                    return res;
                }
                if (!ep_hdr.has_split_count || ep_hdr.split_count != model_part_count ||
                    !ep_hdr.has_split_no || ep_hdr.split_no != part_idx ||
                    !ep_hdr.has_split_tensors_count || ep_hdr.split_tensors_count != p0_hdr.split_tensors_count) {
                    res.error = "unnumbered multi-part model shard '" + ep.rel +
                                "' has inconsistent split metadata";
                    return res;
                }
                total_tensors_seen += ep_hdr.tensor_count;
            }
            if (total_tensors_seen != p0_hdr.split_tensors_count) {
                res.error = "unnumbered multi-part model aggregate tensor count disagrees with split.tensors.count";
                return res;
            }
        }
    }

    if (!add_file_path(ple_path, "ple")) return res;
    if (!add_file_path(mtp_path, "mtp")) return res;
    if (!add_file_path(eff_mmproj_path, "mmproj")) return res;
    if (!add_file_path(drafter_path, "drafter")) return res;
    // P1-01: For non-GGUF DSpark XS2 drafters (.json / .bin pair), pin the paired sibling
    // file strictly inside the verified root as "drafter_aux" so downstream loaders NEVER reopen by path!
    if (!drafter_path.empty()) {
        const std::string dlow = fold_ascii_lower(drafter_path);
        std::string paired_aux;
        if (ends_with(dlow, ".json")) {
            paired_aux = drafter_path.substr(0, drafter_path.size() - 5u) + ".bin";
        } else if (ends_with(dlow, ".bin")) {
            paired_aux = drafter_path.substr(0, drafter_path.size() - 4u) + ".json";
        }
        if (!paired_aux.empty()) {
            bool drafter_is_external = false;
            for (const auto & pe : pending_external) {
                if (pe.role == "drafter") {
                    drafter_is_external = true;
                    break;
                }
            }
            if (drafter_is_external) {
                std::error_code aec;
                const std::filesystem::path ap = std::filesystem::absolute(std::filesystem::u8path(paired_aux), aec);
                if (!aec && !ap.empty() && !ap.parent_path().empty() && !ap.filename().empty()) {
                    file_identity ext_dir_id;
                    std::string derr;
                    std::shared_ptr<verified_os_handle> ext_dir_h;
#if defined(_WIN32)
                    HANDLE rh = open_rooted_dir_win(ap.parent_path(), ext_dir_id, derr);
                    if (rh != INVALID_HANDLE_VALUE) {
                        ext_dir_h = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(rh));
                    }
#else
                    const int rfd = open_rooted_dir_posix(ap.parent_path(), ext_dir_id, derr);
                    if (rfd >= 0) {
                        ext_dir_h = verified_os_handle_factory::wrap(static_cast<intptr_t>(rfd));
                    }
#endif
                    if (!ext_dir_h || !ext_dir_h->valid()) {
                        res.error = derr.empty() ? ("cannot open external drafter directory for: " + paired_aux) : derr;
                        return res;
                    }
                    std::string norm_aux_leaf;
                    if (normalize_relative_path(path_u8(ap.filename()), norm_aux_leaf)) {
                        bool aux_exists = false;
                        std::string perr;
                        if (!probe_optional_rooted_file(*ext_dir_h, ap.parent_path(), norm_aux_leaf, aux_exists, perr)) {
                            res.error = perr;
                            return res;
                        }
                        if (aux_exists) {
                            pending_external.push_back({paired_aux, "drafter_aux"});
                        }
                    }
                }
            } else {
                std::error_code aec;
                const std::filesystem::path ap = std::filesystem::absolute(std::filesystem::u8path(paired_aux), aec);
                if (!aec && !ap.empty()) {
                    const std::filesystem::path rel_p = ap.lexically_relative(root_dir);
                    std::string norm_rel;
                    if (!rel_p.empty() && normalize_relative_path(path_u8(rel_p), norm_rel)) {
                        bool aux_exists = false;
                        std::string perr;
                        if (!probe_optional_rooted_file(*res.root_handle, root_dir, norm_rel, aux_exists, perr)) {
                            res.error = perr;
                            return res;
                        }
                        if (aux_exists) {
                            if (!add_rel_checked(norm_rel, "drafter_aux")) return res;
                        }
                    }
                }
            }
        }
    }

    // N-P1-01: Determine backbone companion requirements from the COMPLETE backbone tensor inventory
    // across ALL model parts (part 1 AND later parts 2..N), reporting incomplete/truncated header
    // reads explicitly instead of silently truncating at 8 MiB!
    if (auto_pair_companions && (ple_path.empty() || mtp_path.empty())) {
        const std::string p0_rel = pending.front().rel;
        const size_t p0_slash = p0_rel.rfind('/');
        const std::string p0_leaf = (p0_slash == std::string::npos) ? p0_rel : p0_rel.substr(p0_slash + 1u);
        const std::string p0_low  = fold_ascii_lower(p0_leaf);
        const bool is_no_ple_primary = starts_with(p0_low, "no-ple-") ||
                                       p0_low.find("-no-ple-") != std::string::npos ||
                                       ends_with(p0_low, "-no-ple.gguf") ||
                                       ends_with(p0_low, "-no-ple.gguf_file");
        const std::string stem = strip_primary_model_stem(p0_leaf);
        const std::string stem_low = fold_ascii_lower(stem);
        const std::string p0_canon = canonical_model_quant_stem(p0_leaf);

        gguf_header_companion_info pinfo;
        for (const auto & pf : pending) {
            if (pf.role != "model") continue;
            gguf_header_companion_info part_info;
            const bool ok_sniff = sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, pf.rel, part_info);
            if (!ok_sniff && part_info.is_gguf && part_info.inconclusive) {
                res.error = "incomplete or truncated GGUF header while inspecting backbone part '" +
                            pf.rel + "': " + part_info.error;
                return res;
            }
            if (part_info.is_gguf && part_info.complete) {
                pinfo.is_gguf = true;
                pinfo.complete = true;
                if (pinfo.arch.empty() && !part_info.arch.empty()) pinfo.arch = part_info.arch;
                pinfo.declares_ple     = pinfo.declares_ple || part_info.declares_ple;
                pinfo.has_embedded_ple = pinfo.has_embedded_ple || part_info.has_embedded_ple;
                pinfo.declares_mtp     = pinfo.declares_mtp || part_info.declares_mtp;
                if (pinfo.nextn_predict_layers == 0u && part_info.nextn_predict_layers > 0u) {
                    pinfo.nextn_predict_layers = part_info.nextn_predict_layers;
                }
                pinfo.mtp_tensors.insert(pinfo.mtp_tensors.end(),
                                         part_info.mtp_tensors.begin(),
                                         part_info.mtp_tensors.end());
                if (!pinfo.has_block_count && part_info.has_block_count) {
                    pinfo.has_block_count = true;
                    pinfo.block_count = part_info.block_count;
                }
                if (!pinfo.has_embedding_length && part_info.has_embedding_length) {
                    pinfo.has_embedding_length = true;
                    pinfo.embedding_length = part_info.embedding_length;
                }
                if (pinfo.ple_dim == 0u && part_info.ple_dim > 0u) pinfo.ple_dim = part_info.ple_dim;
                if (part_info.ple_rows_needed > pinfo.ple_rows_needed) pinfo.ple_rows_needed = part_info.ple_rows_needed;
                if (pinfo.ple_multipliers.empty() && !part_info.ple_multipliers.empty())
                    pinfo.ple_multipliers = part_info.ple_multipliers;
                if (pinfo.ple_head_offsets.empty() && !part_info.ple_head_offsets.empty())
                    pinfo.ple_head_offsets = part_info.ple_head_offsets;
                if (pinfo.ple_head_vocab_sizes.empty() && !part_info.ple_head_vocab_sizes.empty())
                    pinfo.ple_head_vocab_sizes = part_info.ple_head_vocab_sizes;
            }
        }
        // N-P1-01: Apply the EXACT same projection-at-trunk-with-valid-dims rule for embedded
        // presence across ALL backbone parts (a norm alone never suppresses sibling MTP discovery!).
        pinfo.has_embedded_mtp = has_valid_mtp_projection(pinfo, /*expected_embd=*/0u, /*allow_split_proj=*/true);
        const bool backbone_needs_ple =
            pinfo.is_gguf && !pinfo.has_embedded_ple && (is_no_ple_primary || pinfo.declares_ple);
        const bool backbone_needs_mtp =
            pinfo.is_gguf && pinfo.declares_mtp && !pinfo.has_embedded_mtp;

        auto cand_ple_compatible = [&](const std::string & cand_rel, bool require_strong_identity) -> bool {
            if (!pinfo.is_gguf || pinfo.arch.empty()) return false;
            gguf_header_companion_info cinfo;
            if (!sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, cand_rel, cinfo)) return false;
            if (!cinfo.is_gguf || !cinfo.complete) return false;
            if (cinfo.tensor_count != 1u || !cinfo.has_ple_weight) return false;
            if (cinfo.arch.empty() || cinfo.arch != pinfo.arch) return false;
            if (pinfo.ple_dim > 0u) {
                if (cinfo.ple_dim > 0u && cinfo.ple_dim != pinfo.ple_dim) return false;
                if (cinfo.ple_weight_ndims != 2u || cinfo.ple_weight_ne0 != pinfo.ple_dim) return false;
            }
            if (pinfo.ple_rows_needed > 0u && cinfo.ple_weight_ne1 < pinfo.ple_rows_needed) return false;
            if (!pinfo.ple_head_offsets.empty() && !cinfo.ple_head_offsets.empty() &&
                cinfo.ple_head_offsets != pinfo.ple_head_offsets) return false;
            if (!pinfo.ple_head_vocab_sizes.empty() && !cinfo.ple_head_vocab_sizes.empty() &&
                cinfo.ple_head_vocab_sizes != pinfo.ple_head_vocab_sizes) return false;
            if (!pinfo.ple_multipliers.empty() && !cinfo.ple_multipliers.empty() &&
                cinfo.ple_multipliers != pinfo.ple_multipliers) return false;
            if (require_strong_identity) {
                // N-P1-01: Require exact canonical package identity OR complete matching PLE hash metadata
                // (NEVER accept weak 3-character prefix matches like ple-Alp.gguf vs no-ple-Alpha-Q4.gguf!).
                const bool has_matching_hash_meta =
                    !pinfo.ple_head_offsets.empty() && !cinfo.ple_head_offsets.empty() &&
                    !pinfo.ple_head_vocab_sizes.empty() && !cinfo.ple_head_vocab_sizes.empty() &&
                    cinfo.ple_head_offsets == pinfo.ple_head_offsets &&
                    cinfo.ple_head_vocab_sizes == pinfo.ple_head_vocab_sizes &&
                    (pinfo.ple_multipliers.empty() || cinfo.ple_multipliers.empty() ||
                     cinfo.ple_multipliers == pinfo.ple_multipliers);
                const size_t cs = cand_rel.rfind('/');
                const std::string cleaf = (cs == std::string::npos) ? cand_rel : cand_rel.substr(cs + 1u);
                std::string cstem = canonical_model_quant_stem(cleaf);
                if (starts_with(cstem, "ple-")) cstem = cstem.substr(4u);
                const bool exact_stem_match = !p0_canon.empty() && (cstem == p0_canon);
                if (!has_matching_hash_meta && !exact_stem_match) return false;
            }
            return true;
        };

        auto cand_mtp_compatible = [&](const std::string & cand_rel) -> bool {
            if (!pinfo.is_gguf || pinfo.arch.empty()) return false;
            gguf_header_companion_info cinfo;
            if (!sniff_gguf_companion_info_rooted(*res.root_handle, root_dir, cand_rel, cinfo)) return false;
            if (!cinfo.is_gguf || !cinfo.complete) return false;
            // N-P1-01: Require non-empty matching architecture, declared MTP block, MTP-only layout
            // (no trunk blk.0), AND a supported projection tensor with valid dimensions AT the
            // exact computed trunk index (never decouple projection flag from block index or dims!).
            if (cinfo.arch.empty() || cinfo.arch != pinfo.arch) return false;
            if (!cinfo.declares_mtp || cinfo.has_trunk_blk0) return false;
            if (pinfo.has_embedding_length && cinfo.has_embedding_length &&
                cinfo.embedding_length != pinfo.embedding_length) {
                return false;
            }
            const uint32_t expected_embd =
                pinfo.has_embedding_length ? pinfo.embedding_length
                                           : (cinfo.has_embedding_length ? cinfo.embedding_length : 0u);
            uint32_t c_trunk = 0u;
            if (!has_valid_mtp_projection(cinfo, expected_embd, /*allow_split_proj=*/false, &c_trunk)) {
                return false;
            }
            const std::string arch_low = fold_ascii_lower(pinfo.arch);
            const bool is_qwen4 = (arch_low == "qwen4exp" || arch_low == "qwen4moe" || arch_low == "qwen4_moe");
            if (is_qwen4) {
                if (pinfo.has_block_count) {
                    if (!cinfo.has_block_count ||
                        pinfo.nextn_predict_layers >= pinfo.block_count ||
                        cinfo.nextn_predict_layers >= cinfo.block_count) {
                        return false;
                    }
                    const uint32_t p_trunk = pinfo.block_count - pinfo.nextn_predict_layers;
                    if (c_trunk != p_trunk) return false;
                }
            } else {
                if (pinfo.has_block_count && cinfo.has_block_count) {
                    if (pinfo.nextn_predict_layers >= pinfo.block_count ||
                        cinfo.nextn_predict_layers >= cinfo.block_count) {
                        return false;
                    }
                    if (cinfo.block_count != pinfo.block_count) return false;
                    const uint32_t p_trunk = pinfo.block_count - pinfo.nextn_predict_layers;
                    if (c_trunk != p_trunk) return false;
                }
            }
            return true;
        };

        auto try_auto_list_subdir = [&](const std::string & subdir, std::vector<std::string> & out_entries) -> bool {
            out_entries.clear();
            std::error_code sec;
            const auto sp = subdir.empty() ? root_dir : (root_dir / std::filesystem::u8path(subdir));
            const auto st = std::filesystem::symlink_status(sp, sec);
            if (sec || !std::filesystem::exists(st) || st.type() != std::filesystem::file_type::directory) {
                return false;
            }
            return list_dir_anchored(subdir, out_entries);
        };

        if (ple_path.empty() && backbone_needs_ple) {
            std::string paired_ple;
            if (ensure_prim_dir_listed()) {
                std::vector<std::string> fallback_ples;
                for (const auto & cand : prim_dir_entries) {
                    const size_t cs = cand.rfind('/');
                    const std::string cl = fold_ascii_lower(cs == std::string::npos ? cand : cand.substr(cs + 1u));
                    if (cl == "ple-" + stem_low + ".gguf" || cl == "ple-" + stem_low + ".gguf_file") {
                        if (cand_ple_compatible(cand, /*require_strong_identity=*/false)) {
                            paired_ple = cand;
                            break;
                        }
                    }
                    if (is_no_ple_primary && starts_with(cl, "ple-") &&
                        (ends_with(cl, ".gguf") || ends_with(cl, ".gguf_file")) &&
                        cand_ple_compatible(cand, /*require_strong_identity=*/true)) {
                        fallback_ples.push_back(cand);
                    }
                }
                if (paired_ple.empty() && fallback_ples.size() == 1u) {
                    paired_ple = fallback_ples[0];
                }
            } else {
                return res;
            }
            if (paired_ple.empty() && !prim_subdir.empty()) {
                for (const char *sib : {"engram", "ple"}) {
                    std::vector<std::string> sib_entries;
                    if (!try_auto_list_subdir(sib, sib_entries)) continue;
                    std::vector<std::string> cands;
                    for (const auto & cand : sib_entries) {
                        const size_t cs = cand.rfind('/');
                        const std::string cleaf = (cs == std::string::npos) ? cand : cand.substr(cs + 1u);
                        const std::string cl = fold_ascii_lower(cleaf);
                        if (!ends_with(cl, ".gguf") && !ends_with(cl, ".gguf_file")) continue;
                        if (cl == "ple-" + stem_low + ".gguf" || cl == "ple-" + stem_low + ".gguf_file" ||
                            (!p0_canon.empty() && canonical_model_quant_stem(cleaf) == p0_canon)) {
                            if (cand_ple_compatible(cand, /*require_strong_identity=*/false)) {
                                paired_ple = cand;
                                break;
                            }
                        }
                        if ((starts_with(cl, "ple-") || cl.find("engram") != std::string::npos) &&
                            cand_ple_compatible(cand, /*require_strong_identity=*/true)) {
                            cands.push_back(cand);
                        }
                    }
                    if (paired_ple.empty() && cands.size() == 1u) paired_ple = cands[0];
                    if (!paired_ple.empty()) break;
                }
            }
            if (!paired_ple.empty()) {
                if (!add_rel_checked(paired_ple, "ple")) return res;
            }
        }

        if (mtp_path.empty() && backbone_needs_mtp) {
            std::string paired_mtp;
            if (ensure_prim_dir_listed()) {
                for (const auto & cand : prim_dir_entries) {
                    const size_t cs = cand.rfind('/');
                    const std::string cl = fold_ascii_lower(cs == std::string::npos ? cand : cand.substr(cs + 1u));
                    if ((cl == "mtp-" + stem_low + ".gguf" || cl == "mtp-" + stem_low + ".gguf_file") &&
                        cand_mtp_compatible(cand)) {
                        paired_mtp = cand;
                        break;
                    }
                }
            } else {
                return res;
            }
            if (paired_mtp.empty() && !prim_subdir.empty()) {
                for (const char *sib : {"MTP", "mtp"}) {
                    std::vector<std::string> sib_entries;
                    if (!try_auto_list_subdir(sib, sib_entries)) continue;
                    std::vector<std::string> cands;
                    for (const auto & cand : sib_entries) {
                        const size_t cs = cand.rfind('/');
                        const std::string cl = fold_ascii_lower(cs == std::string::npos ? cand : cand.substr(cs + 1u));
                        if (!ends_with(cl, ".gguf") && !ends_with(cl, ".gguf_file")) continue;
                        if ((cl == "mtp-" + stem_low + ".gguf" || cl == "mtp-" + stem_low + ".gguf_file") &&
                            cand_mtp_compatible(cand)) {
                            paired_mtp = cand;
                            break;
                        }
                        std::string mstem = canonical_model_quant_stem(cs == std::string::npos ? cand : cand.substr(cs + 1u));
                        if (starts_with(mstem, "mtp-")) mstem = mstem.substr(4u);
                        const bool identity_ok = (!p0_canon.empty() && mstem == p0_canon) || (cl == "mtp.gguf");
                        if (identity_ok && cand_mtp_compatible(cand)) {
                            cands.push_back(cand);
                        }
                    }
                    if (paired_mtp.empty() && cands.size() == 1u) paired_mtp = cands[0];
                    if (!paired_mtp.empty()) break;
                }
            }
            if (!paired_mtp.empty()) {
                if (!add_rel_checked(paired_mtp, "mtp")) return res;
            }
        }
    }

    std::set<std::pair<uint64_t, uint64_t>> seen_objects;
    for (const auto & pf : pending) {
        file_identity fid;
        std::string actual_sha;
        std::string verr;
        std::shared_ptr<verified_os_handle> mh;
#if defined(_WIN32)
        HANDLE keep_h = INVALID_HANDLE_VALUE;
        const bool opened = open_rooted_verify_win(reinterpret_cast<HANDLE>(res.root_handle->native_handle()),
                                                   root_dir, pf.rel, compute_hash, fid, actual_sha, &keep_h, verr);
        if (opened && keep_h != INVALID_HANDLE_VALUE) {
            mh = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(keep_h));
        }
#else
        int keep_fd = -1;
        const bool opened = open_rooted_verify_posix(static_cast<int>(res.root_handle->native_handle()),
                                                     pf.rel, compute_hash, fid, actual_sha, &keep_fd, verr);
        if (opened && keep_fd >= 0) {
            mh = verified_os_handle_factory::wrap(static_cast<intptr_t>(keep_fd));
        }
#endif
        if (!opened || !mh || !mh->valid()) {
            res.error = verr.empty() ? ("failed to verify local model file: " + pf.rel) : verr;
            return res;
        }
        if (!seen_objects.emplace(fid.dev_or_vol, fid.ino_or_idx).second) {
            res.error = "duplicate physical file object detected for '" + pf.rel + "'";
            return res;
        }
        verified_shard_member vm;
        vm.rel_path      = pf.rel;
        vm.role          = pf.role;
        vm.revision      = res.approved_revision;
        vm.shard_ordinal = pf.ord;
        vm.shard_count   = pf.cnt;
        vm.size          = fid.size;
        vm.sha256        = actual_sha;
        vm.identity      = fid;
        vm.handle        = std::move(mh);
        if (vm.role == "mmproj") {
            const size_t sl = vm.rel_path.rfind('/');
            const std::string leaf_low =
                fold_ascii_lower(sl == std::string::npos ? vm.rel_path : vm.rel_path.substr(sl + 1u));
            const std::string rel_prefix = (sl == std::string::npos) ? std::string() : vm.rel_path.substr(0, sl + 1u);
            bool handled = false;
            std::string merr;
            if (!validate_rooted_moonvit_mmproj(
                    vm, *res.root_handle, root_dir, rel_prefix, leaf_low, vm.rel_path, "mmproj", handled, merr)) {
                res.error = merr;
                return res;
            }
        }
        res.members.push_back(std::move(vm));
    }

    for (const auto & pe : pending_external) {
        verified_shard_member ext_vm;
        std::string eerr;
        if (!pin_external_companion_file(pe.raw_path, pe.role, res.approved_revision,
                                         compute_hash, seen_objects, ext_vm, eerr)) {
            res.error = eerr;
            return res;
        }
        res.members.push_back(std::move(ext_vm));
    }

    res.ok                     = true;
    res.kind                   = proof_kind::local_unapproved;
    res.primary_container_kind = container_kind::gguf;
    res.primary_rel_path       = pending.front().rel;
    return res;
}

verified_shard_set verify_local_container_files(const std::string & container_path,
                                                const std::string & ple_path,
                                                const std::string & mtp_path,
                                                const std::string & mmproj_path,
                                                const std::string & drafter_path,
                                                const std::string & model_id,
                                                const std::string & revision,
                                                bool compute_hash) {
    verified_shard_set res;
    res.model_id                = model_id;
    res.approved_revision       = revision.empty() ? "local-verified" : revision;
    res.reject_unexpected_files = false;

    if (container_path.empty()) {
        res.error = "empty container model path";
        return res;
    }
    std::error_code ec;
    const std::filesystem::path abs_p = std::filesystem::absolute(std::filesystem::u8path(container_path), ec);
    if (ec || abs_p.empty()) {
        res.error = "cannot resolve container path: " + container_path;
        return res;
    }
    const auto st = std::filesystem::symlink_status(abs_p, ec);
    if (ec || !std::filesystem::exists(st)) {
        res.error = "container path does not exist: " + container_path;
        return res;
    }
    if (std::filesystem::is_symlink(st)) {
        res.error = "refusing symlink container path: " + container_path;
        return res;
    }
    const bool is_dir = std::filesystem::is_directory(st);
    const std::filesystem::path base_dir = is_dir ? abs_p : abs_p.parent_path();
    const std::string eff_mmproj_path = resolve_mmproj_dir_to_vision_json(mmproj_path);
    std::vector<std::pair<std::string, std::string>> role_companions;
    if (!ple_path.empty()) role_companions.emplace_back(ple_path, "ple");
    if (!mtp_path.empty()) role_companions.emplace_back(mtp_path, "mtp");
    if (!eff_mmproj_path.empty()) role_companions.emplace_back(eff_mmproj_path, "mmproj");
    if (!drafter_path.empty()) role_companions.emplace_back(drafter_path, "drafter");
    const std::filesystem::path root_dir =
        resolve_local_package_root(base_dir, role_companions, /*check_auto_sibling_dirs=*/false);
    res.verified_root = path_u8(root_dir);

#if defined(_WIN32)
    HANDLE root_raw = open_rooted_dir_win(root_dir, res.root_identity, res.error);
    if (root_raw == INVALID_HANDLE_VALUE) return res;
    res.root_handle = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(root_raw));
#else
    const int root_raw = open_rooted_dir_posix(root_dir, res.root_identity, res.error);
    if (root_raw < 0) return res;
    res.root_handle = verified_os_handle_factory::wrap(static_cast<intptr_t>(root_raw));
#endif

    std::string sub_rel;
    if (base_dir != root_dir) {
        std::string nerr;
        if (!normalize_relative_path(path_u8(base_dir.lexically_relative(root_dir)), sub_rel, &nerr)) {
            res.error = "container directory outside root: " + nerr;
            return res;
        }
    }

    struct pending_file {
        std::string rel;
        std::string role;
    };
    std::vector<pending_file> pending;
    std::unordered_map<std::string, std::string> seen_role_by_fold;

    auto add_rel = [&](const std::string & rel_raw, const std::string & role, bool skip_if_assigned) -> bool {
        std::string norm_rel, nerr;
        if (!normalize_relative_path(rel_raw, norm_rel, &nerr)) {
            res.error = "invalid container member path '" + rel_raw + "': " + nerr;
            return false;
        }
        std::string loc_err;
        if (!validate_local_member_location(norm_rel, sub_rel, role, /*container_dir_mode=*/is_dir, loc_err)) {
            res.error = loc_err;
            return false;
        }
        const std::string fl = fold_ascii_lower(norm_rel);
        auto it = seen_role_by_fold.find(fl);
        if (it != seen_role_by_fold.end()) {
            if (skip_if_assigned) return true;
            if (it->second != role) {
                res.error = "incompatible duplicate role assignment for container path '" + norm_rel +
                            "': '" + it->second + "' vs '" + role + "'";
                return false;
            }
            return true;
        }
        seen_role_by_fold[fl] = role;
        pending.push_back({norm_rel, role});
        return true;
    };
    struct pending_external_file {
        std::string raw_path;
        std::string role;
    };
    std::vector<pending_external_file> pending_external;

    auto add_abs = [&](const std::string & raw_p, const std::string & role, bool skip_if_assigned = false) -> bool {
        if (raw_p.empty()) return true;
        std::error_code pec;
        const std::filesystem::path ap = std::filesystem::absolute(std::filesystem::u8path(raw_p), pec);
        if (pec || ap.empty()) {
            res.error = "cannot resolve container companion path: " + raw_p;
            return false;
        }
        const std::filesystem::path rel_p = ap.lexically_relative(root_dir);
        std::string norm_rel, nerr;
        if (!rel_p.empty() && normalize_relative_path(path_u8(rel_p), norm_rel, &nerr)) {
            std::string loc_err;
            if (validate_local_member_location(norm_rel, sub_rel, role, /*container_dir_mode=*/is_dir, loc_err)) {
                return add_rel(path_u8(rel_p), role, skip_if_assigned);
            }
            if (!is_explicit_external_drafter_role(role)) {
                res.error = loc_err;
                return false;
            }
        } else if (!is_explicit_external_companion_role(role)) {
            return add_rel(path_u8(rel_p), role, skip_if_assigned);
        }
        std::string terr;
        if (has_parent_traversal_or_control(raw_p, terr)) {
            res.error = "invalid container companion path '" + raw_p + "': " + terr;
            return false;
        }
        pending_external.push_back({raw_p, role});
        return true;
    };

    // R3-P1-03: Resolve explicit companion roles BEFORE expanding FITQ/EXL3 directory files as "model",
    // exclude those explicitly assigned members from the backbone list, and reject conflicting role assignments!
    if (!add_abs(ple_path, "ple")) return res;
    if (!add_abs(mtp_path, "mtp")) return res;
    if (!add_abs(eff_mmproj_path, "mmproj")) return res;
    if (!add_abs(drafter_path, "drafter")) return res;
    if (!drafter_path.empty()) {
        const std::string dlow = fold_ascii_lower(drafter_path);
        std::string paired_aux;
        if (ends_with(dlow, ".json")) {
            paired_aux = drafter_path.substr(0, drafter_path.size() - 5u) + ".bin";
        } else if (ends_with(dlow, ".bin")) {
            paired_aux = drafter_path.substr(0, drafter_path.size() - 4u) + ".json";
        }
        if (!paired_aux.empty()) {
            bool drafter_is_external = false;
            for (const auto & pe : pending_external) {
                if (pe.role == "drafter") {
                    drafter_is_external = true;
                    break;
                }
            }
            if (drafter_is_external) {
                std::error_code aec;
                const std::filesystem::path ap = std::filesystem::absolute(std::filesystem::u8path(paired_aux), aec);
                if (!aec && !ap.empty() && !ap.parent_path().empty() && !ap.filename().empty()) {
                    file_identity ext_dir_id;
                    std::string derr;
                    std::shared_ptr<verified_os_handle> ext_dir_h;
#if defined(_WIN32)
                    HANDLE rh = open_rooted_dir_win(ap.parent_path(), ext_dir_id, derr);
                    if (rh != INVALID_HANDLE_VALUE) {
                        ext_dir_h = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(rh));
                    }
#else
                    const int rfd = open_rooted_dir_posix(ap.parent_path(), ext_dir_id, derr);
                    if (rfd >= 0) {
                        ext_dir_h = verified_os_handle_factory::wrap(static_cast<intptr_t>(rfd));
                    }
#endif
                    if (!ext_dir_h || !ext_dir_h->valid()) {
                        res.error = derr.empty() ? ("cannot open external drafter directory for: " + paired_aux) : derr;
                        return res;
                    }
                    std::string norm_aux_leaf;
                    if (normalize_relative_path(path_u8(ap.filename()), norm_aux_leaf)) {
                        bool aux_exists = false;
                        std::string perr;
                        if (!probe_optional_rooted_file(*ext_dir_h, ap.parent_path(), norm_aux_leaf, aux_exists, perr)) {
                            res.error = perr;
                            return res;
                        }
                        if (aux_exists) {
                            pending_external.push_back({paired_aux, "drafter_aux"});
                        }
                    }
                }
            } else {
                std::error_code aec;
                const std::filesystem::path ap = std::filesystem::absolute(std::filesystem::u8path(paired_aux), aec);
                if (!aec && !ap.empty()) {
                    const std::filesystem::path rel_p = ap.lexically_relative(root_dir);
                    std::string norm_rel;
                    if (!rel_p.empty() && normalize_relative_path(path_u8(rel_p), norm_rel)) {
                        bool aux_exists = false;
                        std::string perr;
                        if (!probe_optional_rooted_file(*res.root_handle, root_dir, norm_rel, aux_exists, perr)) {
                            res.error = perr;
                            return res;
                        }
                        if (aux_exists) {
                            if (!add_rel(norm_rel, "drafter_aux", /*skip_if_assigned=*/false)) return res;
                        }
                    }
                }
            }
        }
    }

    std::string primary_rel_hint;
    if (is_dir) {
        std::vector<std::string> files;
        std::string lerr;
        // Phase 6 Hotfix 1: Do NOT recurse into unrelated sibling subdirectories (e.g. engram/,
        // backups/, other quants) and only pin files actually opened by FITQ/EXL3 containers!
#if defined(_WIN32)
        if (!list_subdir_regular_files_anchored_win(
                reinterpret_cast<HANDLE>(res.root_handle->native_handle()),
                sub_rel, false, files, lerr)) {
            res.error = lerr;
            return res;
        }
#else
        if (!list_subdir_regular_files_anchored_posix(
                static_cast<int>(res.root_handle->native_handle()),
                sub_rel, false, files, lerr)) {
            res.error = lerr;
            return res;
        }
#endif
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            res.error = "container directory holds no regular files: " + container_path;
            return res;
        }
        size_t added_model = 0;
        for (const auto & rf : files) {
            const size_t sl = rf.rfind('/');
            const std::string leaf = fold_ascii_lower(sl == std::string::npos ? rf : rf.substr(sl + 1u));
            const bool is_meta = (leaf == "config.json" || leaf == "tokenizer.json" || leaf == "tokenizer_config.json" ||
                                  leaf == "chat_template.jinja" || leaf == "tiktoken.model" ||
                                  leaf == "generation_config.json" || leaf == "special_tokens_map.json" ||
                                  leaf == "model.safetensors.index.json" || leaf == "quantize_config.json" ||
                                  leaf == "quantization_config.json" || leaf == "exl3_config.json");
            const bool is_container_weight = ends_with(leaf, ".safetensors") || ends_with(leaf, ".fitq");
            if (!is_meta && !is_container_weight) continue;
            const size_t prev_n = pending.size();
            if (!add_rel(rf, is_meta ? "metadata" : "model", /*skip_if_assigned=*/true)) return res;
            if (!is_meta && pending.size() > prev_n) ++added_model;
        }
        if (added_model == 0u) {
            res.error = "container directory holds no primary backbone model files after explicit companion roles: " +
                        container_path;
            return res;
        }
    } else {
        const size_t before_prim = pending.size();
        if (!add_abs(container_path, "model")) return res;
        if (pending.size() > before_prim) {
            primary_rel_hint = pending.back().rel;
        }
        // R4-P1-04: In single-file FITQ discovery, probe ONLY known optional metadata sibling names
        // relative to the pinned root handle (NEVER enumerate unrelated directory siblings so an
        // unrelated symlink or FIFO does not fail a valid standalone FITQ checkpoint, while a
        // symlinked/FIFO/inaccessible selected metadata sibling STILL fails closed!).
        static constexpr const char * k_optional_meta_siblings[] = {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "tiktoken.model",
            "generation_config.json",
            "special_tokens_map.json",
        };
        for (const char * mname : k_optional_meta_siblings) {
            const std::string cand_rel = sub_rel.empty() ? std::string(mname) : (sub_rel + "/" + mname);
            bool exists = false;
            std::string perr;
            if (!probe_optional_rooted_file(*res.root_handle, root_dir, cand_rel, exists, perr)) {
                res.error = perr;
                return res;
            }
            if (exists) {
                if (!add_rel(cand_rel, "metadata", /*skip_if_assigned=*/true)) return res;
            }
        }
    }

    // R3-P1-03: Verify every explicitly requested companion role survived with exact count 1!
    auto check_req_role = [&](const std::string & path_arg, const char * role_name) -> bool {
        if (path_arg.empty()) return true;
        size_t cnt = 0;
        for (const auto & pf : pending) {
            if (pf.role == role_name) ++cnt;
        }
        for (const auto & pe : pending_external) {
            if (pe.role == role_name) ++cnt;
        }
        if (cnt != 1u) {
            res.error = std::string("requested companion role '") + role_name +
                        "' failed to survive container selection uniquely (count=" + std::to_string(cnt) + ")";
            return false;
        }
        return true;
    };
    if (!check_req_role(ple_path, "ple") || !check_req_role(mtp_path, "mtp") ||
        !check_req_role(mmproj_path, "mmproj") || !check_req_role(drafter_path, "drafter")) {
        return res;
    }

    std::set<std::pair<uint64_t, uint64_t>> seen_objects;
    for (const auto & pf : pending) {
        file_identity fid;
        std::string actual_sha;
        std::string verr;
        std::shared_ptr<verified_os_handle> mh;
#if defined(_WIN32)
        HANDLE keep_h = INVALID_HANDLE_VALUE;
        const bool opened = open_rooted_verify_win(reinterpret_cast<HANDLE>(res.root_handle->native_handle()),
                                                   root_dir, pf.rel, compute_hash, fid, actual_sha, &keep_h, verr);
        if (opened && keep_h != INVALID_HANDLE_VALUE) {
            mh = verified_os_handle_factory::wrap(reinterpret_cast<intptr_t>(keep_h));
        }
#else
        int keep_fd = -1;
        const bool opened = open_rooted_verify_posix(static_cast<int>(res.root_handle->native_handle()),
                                                     pf.rel, compute_hash, fid, actual_sha, &keep_fd, verr);
        if (opened && keep_fd >= 0) {
            mh = verified_os_handle_factory::wrap(static_cast<intptr_t>(keep_fd));
        }
#endif
        if (!opened || !mh || !mh->valid()) {
            res.error = verr.empty() ? ("failed to verify container file: " + pf.rel) : verr;
            return res;
        }
        if (!seen_objects.emplace(fid.dev_or_vol, fid.ino_or_idx).second) {
            res.error = "duplicate physical file object detected for '" + pf.rel + "'";
            return res;
        }
        verified_shard_member vm;
        vm.rel_path = pf.rel;
        vm.role     = pf.role;
        vm.revision = res.approved_revision;
        vm.size     = fid.size;
        vm.sha256   = actual_sha;
        vm.identity = fid;
        vm.handle   = std::move(mh);
        if (vm.role == "mmproj") {
            const size_t sl = vm.rel_path.rfind('/');
            const std::string leaf_low =
                fold_ascii_lower(sl == std::string::npos ? vm.rel_path : vm.rel_path.substr(sl + 1u));
            const std::string rel_prefix = (sl == std::string::npos) ? std::string() : vm.rel_path.substr(0, sl + 1u);
            bool handled = false;
            std::string merr;
            if (!validate_rooted_moonvit_mmproj(
                    vm, *res.root_handle, root_dir, rel_prefix, leaf_low, vm.rel_path, "mmproj", handled, merr)) {
                res.error = merr;
                return res;
            }
        }
        res.members.push_back(std::move(vm));
    }

    for (const auto & pe : pending_external) {
        verified_shard_member ext_vm;
        std::string eerr;
        if (!pin_external_companion_file(pe.raw_path, pe.role, res.approved_revision,
                                         compute_hash, seen_objects, ext_vm, eerr)) {
            res.error = eerr;
            return res;
        }
        res.members.push_back(std::move(ext_vm));
    }

    // R5-P1-03: Retain resolved primary relative path and container kind, confirming the
    // 4-byte FITQ signature directly on the pinned member handle (restoring direct opening
    // of valid FITQ files without a .fitq suffix while preserving the unambiguous directory rule!).
    if (!is_dir) {
        const verified_shard_member * pmem =
            primary_rel_hint.empty() ? nullptr : res.find_member(primary_rel_hint);
        if (!pmem) {
            for (const auto & m : res.members) {
                if (m.role == "model") {
                    pmem = &m;
                    break;
                }
            }
        }
        if (!pmem) {
            res.error = "missing pinned primary member in single-file container";
            return res;
        }
        std::string merr;
        const bool is_fitq_sig = verified_member_has_fitq_magic(*pmem, merr);
        if (!merr.empty()) {
            res.error = "failed checking FITQ signature on '" + pmem->rel_path + "': " + merr;
            return res;
        }
        if (!is_fitq_sig) {
            res.error = "file lacks required 4-byte FITQ signature: " + pmem->rel_path;
            return res;
        }
        res.primary_container_kind = container_kind::fitq;
        res.primary_rel_path       = pmem->rel_path;
    } else {
        std::vector<const verified_shard_member *> fitq_cands;
        const verified_shard_member * cfg_mem = nullptr;
        bool has_exl3_st = false;
        for (const auto & m : res.members) {
            if (m.role != "model" && m.role != "metadata") continue;
            const size_t sl = m.rel_path.rfind('/');
            const std::string leaf = fold_ascii_lower(sl == std::string::npos ? m.rel_path : m.rel_path.substr(sl + 1u));
            if (m.role == "model" && ends_with(leaf, ".fitq")) fitq_cands.push_back(&m);
            if (leaf == "config.json") cfg_mem = &m;
            if (m.role == "model" && ends_with(leaf, ".safetensors")) has_exl3_st = true;
        }
        if (fitq_cands.size() > 1u) {
            res.error = "ambiguous FITQ folder: multiple *.fitq files found";
            return res;
        }
        if (fitq_cands.size() == 1u) {
            std::string merr;
            const bool is_fitq_sig = verified_member_has_fitq_magic(*fitq_cands[0], merr);
            if (!merr.empty()) {
                res.error = "failed checking FITQ signature on '" + fitq_cands[0]->rel_path + "': " + merr;
                return res;
            }
            if (!is_fitq_sig) {
                res.error = "directory *.fitq file lacks required 4-byte FITQ signature: " + fitq_cands[0]->rel_path;
                return res;
            }
            res.primary_container_kind = container_kind::fitq;
            res.primary_rel_path       = fitq_cands[0]->rel_path;
        } else if (cfg_mem && has_exl3_st) {
            res.primary_container_kind = container_kind::exl3;
            res.primary_rel_path       = cfg_mem->rel_path;
        } else {
            res.error = "container directory holds neither an unambiguous *.fitq file nor an EXL3 safetensors checkpoint";
            return res;
        }
    }

    res.ok   = true;
    res.kind = proof_kind::local_unapproved;
    return res;
}

const char * usage() {
    return "usage: maya-core --check-file FILE... [--ple FILE] [--headers-only] [--manifest FILE] [--template FILE]\n"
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
           "  --template FILE   compare tokenizer.chat_template with FILE instead of the manifest digest\n"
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
    std::string ttext;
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

const cli_opt_spec * find_cli_opt(const std::string & tok) {
    constexpr uint32_t kAllowV1Modes =
        cli_mode_list | cli_mode_inspect | cli_mode_module_check | cli_mode_backend_probe |
        cli_mode_probe | cli_mode_plan | cli_mode_kv_caps | cli_mode_model_exec;
    constexpr uint32_t kJsonModes =
        cli_mode_inspect | cli_mode_module_check | cli_mode_backend_probe |
        cli_mode_exact_suite | cli_mode_probe | cli_mode_plan;
    static const cli_opt_spec k_table[] = {
        // Shared meta / both-parser options
        {"--help", 0, cli_opt_owner::shared_meta, cli_mode_all},
        {"-h", 0, cli_opt_owner::shared_meta, cli_mode_all},
        {"--ple", 1, cli_opt_owner::shared_both, cli_mode_check_file | cli_mode_inspect | cli_mode_plan | cli_mode_model_exec},
        // --check-file exclusive options
        {"--check-file", 0, cli_opt_owner::check_file_only, cli_mode_check_file},
        {"--headers-only", 0, cli_opt_owner::check_file_only, cli_mode_check_file},
        {"--shard", 1, cli_opt_owner::check_file_only, cli_mode_check_file},
        {"--manifest", 1, cli_opt_owner::check_file_only, cli_mode_check_file},
        {"--template", 1, cli_opt_owner::check_file_only, cli_mode_check_file},
        // main() short options
        {"-m", 1, cli_opt_owner::main_only, cli_mode_inspect | cli_mode_probe | cli_mode_plan | cli_mode_model_exec},
        {"-n", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"-k", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"-v", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        // main() long options
        {"--serve", 0, cli_opt_owner::main_only, cli_mode_serve},
        {"--info", 0, cli_opt_owner::main_only, cli_mode_info},
        {"--inspect", -1, cli_opt_owner::main_only, cli_mode_inspect},
        {"--module-check", -1, cli_opt_owner::main_only, cli_mode_module_check},
        {"--backend-probe", 1, cli_opt_owner::main_only, cli_mode_backend_probe},
        {"--expected-module", 1, cli_opt_owner::main_only, cli_mode_module_check},
        {"--expected-module-build-id", 1, cli_opt_owner::main_only, cli_mode_module_check},
        {"--expected-pack", 1, cli_opt_owner::main_only, cli_mode_backend_probe},
        {"--expected-vendor", 1, cli_opt_owner::main_only, cli_mode_backend_probe},
        {"--expected-build-id", 1, cli_opt_owner::main_only, cli_mode_backend_probe},
        {"--expected-device-id", 1, cli_opt_owner::main_only, cli_mode_backend_probe},
        {"--allow-pack-v1", 0, cli_opt_owner::main_only, kAllowV1Modes},
        {"--diagnostic-pack-probe", 0, cli_opt_owner::main_only, cli_mode_backend_probe},
        {"--exact-suite", 1, cli_opt_owner::main_only, cli_mode_exact_suite},
        {"--verify-planted-faults", 0, cli_opt_owner::main_only, cli_mode_exact_suite},
        {"--probe", 0, cli_opt_owner::main_only, cli_mode_probe},
        {"--plan", -1, cli_opt_owner::main_only, cli_mode_plan},
        {"--context", 1, cli_opt_owner::main_only, cli_mode_plan | cli_mode_model_exec},
        {"--model-bytes", 1, cli_opt_owner::main_only, cli_mode_plan},
        {"--json", 0, cli_opt_owner::main_only, kJsonModes},
        {"--version", 0, cli_opt_owner::main_only, cli_mode_meta},
        {"--backends", 0, cli_opt_owner::main_only, cli_mode_list},
        {"--packs", 0, cli_opt_owner::main_only, cli_mode_list},
        {"--licence", 0, cli_opt_owner::main_only, cli_mode_meta},
        {"--license", 0, cli_opt_owner::main_only, cli_mode_meta},
        {"--model", 1, cli_opt_owner::main_only, cli_mode_inspect | cli_mode_probe | cli_mode_plan | cli_mode_model_exec},
        {"--gguf", 1, cli_opt_owner::main_only, cli_mode_inspect | cli_mode_probe | cli_mode_plan | cli_mode_model_exec},
        {"--mtp", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--require-mtp", 0, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--dfly2", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--dspark", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--max-context", 1, cli_opt_owner::main_only, cli_mode_plan | cli_mode_model_exec},
        {"--ctx", 1, cli_opt_owner::main_only, cli_mode_plan | cli_mode_model_exec},
        {"--kv-capabilities", 0, cli_opt_owner::main_only, cli_mode_kv_caps},
        {"--kv-streaming", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-resident", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-prefetch", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-host-register", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-host-dma", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-kvarn-iters", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv", 1, cli_opt_owner::main_only, cli_mode_plan | cli_mode_model_exec},
        {"--k", 1, cli_opt_owner::main_only, cli_mode_plan | cli_mode_model_exec},
        {"--v", 1, cli_opt_owner::main_only, cli_mode_plan | cli_mode_model_exec},
        {"--kv-tail", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-tail-tokens", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--draft", 1, cli_opt_owner::main_only, cli_mode_serve | cli_mode_ids},
        {"--draft-model", 1, cli_opt_owner::main_only, cli_mode_serve | cli_mode_ids},
        {"--spec", 1, cli_opt_owner::main_only, cli_mode_serve | cli_mode_ids},
        {"--dflash-tree", 1, cli_opt_owner::main_only, cli_mode_serve | cli_mode_ids},
        {"--drafting", 1, cli_opt_owner::main_only, cli_mode_model_exec | cli_mode_plan},
        {"--spec-min-p", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--draft-floor", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--draft-ids", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--sampler-test", 0, cli_opt_owner::main_only, cli_mode_sampler_test},
        {"--cpu-threads", 1, cli_opt_owner::main_only, cli_mode_exact_suite | cli_mode_encode_image | cli_mode_model_exec},
        {"--threads", 1, cli_opt_owner::main_only, cli_mode_exact_suite | cli_mode_encode_image | cli_mode_model_exec},
        {"--prefill-chunk", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--prefill", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--parallel", 1, cli_opt_owner::main_only, cli_mode_plan | cli_mode_model_exec},
        {"--prompt-cache", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--ids", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--prompt-ids", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--tokens", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--n-predict", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--dump-logits", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--temperature", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--top-p", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--min-p", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--top-k", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--seed", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--greedy", 0, cli_opt_owner::main_only, cli_mode_ids},
        {"--print-text", 0, cli_opt_owner::main_only, cli_mode_ids},
        {"--no-stop", 0, cli_opt_owner::main_only, cli_mode_ids},
        {"--parts-check", 0, cli_opt_owner::main_only, cli_mode_ids},
        {"--parts", 1, cli_opt_owner::main_only, cli_mode_ids},
        {"--ppl", 1, cli_opt_owner::main_only, cli_mode_ppl},
        {"--kld", 1, cli_opt_owner::main_only, cli_mode_kld},
        {"--kld-tokens", 1, cli_opt_owner::main_only, cli_mode_kld},
        {"--kld-save", 1, cli_opt_owner::main_only, cli_mode_kld},
        {"--kld-topk", 1, cli_opt_owner::main_only, cli_mode_kld},
        {"--chunks", 1, cli_opt_owner::main_only, cli_mode_kld},
        {"--bench-lane", -1, cli_opt_owner::main_only, cli_mode_bench_lane},
        {"--encode-image", 1, cli_opt_owner::main_only, cli_mode_encode_image},
        {"--dump-image", 1, cli_opt_owner::main_only, cli_mode_encode_image},
        {"--mmproj", 1, cli_opt_owner::main_only, cli_mode_serve | cli_mode_encode_image},
        {"--size", 1, cli_opt_owner::main_only, cli_mode_encode_image},
        {"--repeatable", 0, cli_opt_owner::main_only, cli_mode_model_exec | cli_mode_plan},
        {"--eos", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--backend", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--cal-file", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--ignore-cal", 0, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--recalibrate", 0, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--profile", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--control-vector", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--control-vector-scaled", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--control-vector-layer-range", 2, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--cvec-mode", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--cvec-dir", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--ablate", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--ablate-default", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--ablate-layer", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--ablate-scale", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--gpus", 1, cli_opt_owner::main_only, cli_mode_backend_probe | cli_mode_plan | cli_mode_model_exec},
        {"--reserve-gb", 1, cli_opt_owner::main_only, cli_mode_probe | cli_mode_plan | cli_mode_model_exec},
        {"--layer-split", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--ram-gb", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--vram-reserve-mib", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--expert-cache", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--dflash", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--prefix-sharing", -1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--prefix-block-tokens", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-cold-dir", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--engram-ram", 0, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--kv-warm-cache-mib", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--quant", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--vision", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--engram-table", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--mtp-mode", 1, cli_opt_owner::main_only, cli_mode_model_exec},
        {"--config", 1, cli_opt_owner::main_only, cli_mode_model_exec},
    };
    for (const auto & item : k_table) {
        if (tok == item.name) return &item;
    }
    return nullptr;
}

bool is_known_cli_opt(const std::string & tok) {
    return find_cli_opt(tok) != nullptr;
}

bool is_cli_option_token(const std::string & tok) {
    return (tok.size() >= 2 && tok[0] == '-' && tok[1] == '-') || is_known_cli_opt(tok);
}

bool consume_cli_operands(const cli_opt_spec & spec,
                          const std::vector<std::string> & args,
                          size_t & idx,
                          std::vector<std::string> & out_vals,
                          std::string & err_out) {
    out_vals.clear();
    err_out.clear();
    if (spec.operands == 0) return true;
    if (spec.operands > 0) {
        for (int8_t k = 0; k < spec.operands; ++k) {
            if (idx + 1u >= args.size()) {
                err_out = std::string(spec.name) + " needs a value";
                return false;
            }
            const std::string & nxt = args[idx + 1u];
            if (nxt.empty()) {
                err_out = std::string(spec.name) + " needs a non-empty value";
                return false;
            }
            if (is_cli_option_token(nxt)) {
                err_out = std::string(spec.name) + " needs a value (got option '" + nxt + "')";
                return false;
            }
            out_vals.push_back(args[++idx]);
        }
        return true;
    }
    // spec.operands == -1: optional single operand (do not consume known/dash options; allow "" so empty args fail cleanly).
    if (idx + 1u < args.size()) {
        const std::string & nxt = args[idx + 1u];
        if (!is_cli_option_token(nxt) && (nxt.empty() || nxt[0] != '-')) {
            out_vals.push_back(args[++idx]);
        }
    }
    return true;
}

int main_check_file(const std::vector<std::string> & args, std::ostream & out, std::ostream & err) {
    options opt;
    bool    seen_flag = false;
    bool    want_help = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & a = args[i];
        const cli_opt_spec * spec = find_cli_opt(a);
        if (spec != nullptr) {
            if (spec->owner == cli_opt_owner::main_only || (spec->allowed_modes & cli_mode_check_file) == 0u) {
                err << "maya-core: error: --check-file cannot be combined with " << a << "\n" << usage();
                return k_unreadable;
            }
            std::vector<std::string> vals;
            std::string cerr;
            if (!consume_cli_operands(*spec, args, i, vals, cerr)) {
                err << "maya-core: error: " << a << " needs a file\n" << usage();
                return k_unreadable;
            }
            if (a == "--check-file") {
                seen_flag = true;
            } else if (a == "--help" || a == "-h") {
                // P0-05: Finish parsing and validating ALL arguments BEFORE returning help!
                want_help = true;
            } else if (a == "--headers-only") {
                opt.headers_only = true;
            } else if (a == "--ple" || a == "--shard") {
                const std::string & v = vals[0];
                const size_t before_ple = opt.ple.size();
                size_t p = 0;
                while (p <= v.size()) {
                    const size_t q = std::min(v.find(',', p), v.size());
                    if (q > p) {
                        opt.ple.push_back(v.substr(p, q - p));
                    }
                    p = q + 1;
                }
                if (opt.ple.size() == before_ple) {
                    err << "maya-core: error: " << a << " needs a non-empty file path\n" << usage();
                    return k_unreadable;
                }
            } else if (a == "--manifest" || a == "--template") {
                if (vals[0].empty()) {
                    err << "maya-core: error: " << a << " needs a non-empty file path\n" << usage();
                    return k_unreadable;
                }
                (a == "--manifest" ? opt.manifest_path : opt.template_path) = vals[0];
            }
        } else if (a.size() > 1 && a[0] == '-' && a != "-") {
            err << "maya-core: error: --check-file does not take " << a << "\n" << usage();
            return k_unreadable;
        } else if (a.empty()) {
            // P0-05: Reject explicitly empty positional file operands BEFORE --help!
            err << "maya-core: error: --check-file file path cannot be empty\n" << usage();
            return k_unreadable;
        } else {
            opt.files.push_back(a);
        }
    }
    if (want_help) {
        out << usage();
        return k_clean;
    }
    if (!seen_flag || opt.files.empty()) {
        err << "maya-core: error: --check-file needs at least one file\n" << usage();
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
