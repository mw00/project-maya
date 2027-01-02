// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// Tests for maya-core --check-file (maya-core/q4_check.cpp, plan step 8.0).
//   test_check_file          writes header stubs of all 55 files of unsloth/Qwen4-35B-A3B-GGUF at the pinned revision
//                            from tests/maya-core/real_stubs/real_headers.json into a temporary folder (the rules of
//                            tools/qwen4/make_header_stubs.py: the tensor infos byte for byte, every key exact but the
//                            long tokenizer arrays) and checks that every file comes out clean - alone, all together,
//                            as split parts, with the n-gram tables as --ple and swapped in - that broken stubs (a
//                            missing tensor, a wrong shape or type, a missing part, a stray key or tensor, ...) are
//                            each caught by their own line, and that the tiny fixtures of bench/qwen4moe (when
//                            tools/qwen4/make_tiny_gguf.py has written them) come out clean, the dense one refused in
//                            one line, and that q4tiny-full.gguf edited byte by byte (a renamed tensor or key, a
//                            wrong shape or type, cut data, cut / hostile / fuzzed headers) is caught by its own line
//                            and never crashes the check
//   test_check_file FILE...  the same as maya-core --check-file FILE...

#include "q4_check.h"
#include "q4_gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#    include <sys/resource.h>
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace qc = q4::check;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                  \
        }                                                                              \
    } while (0)

// --- the stubs ------------------------------------------------------------------------------------------------

const char * const k_gtypes[] = {"u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "str", "arr", "u64", "i64", "f64"};

uint32_t gtype(const std::string & t) {
    for (uint32_t i = 0; i < 13; ++i) {
        if (t == k_gtypes[i]) {
            return i;
        }
    }
    throw std::runtime_error("unknown GGUF type " + t);
}

struct bytes {
    std::string b;
    template <typename T> void put(T v) { b.append(reinterpret_cast<const char *>(&v), sizeof(T)); }
    void str(const std::string & s) {
        put<uint64_t>(s.size());
        b += s;
    }
};

void put_scalar(bytes & o, uint32_t t, const qc::json & v) {
    const int64_t i = v.kind == qc::json::bool_v ? (v.b ? 1 : 0) : v.i;
    const double  d = v.kind == qc::json::int_v ? (double) v.i : v.d;
    switch (t) {
        case 0: o.put<uint8_t>((uint8_t) i); break;
        case 1: o.put<int8_t>((int8_t) i); break;
        case 2: o.put<uint16_t>((uint16_t) i); break;
        case 3: o.put<int16_t>((int16_t) i); break;
        case 4: o.put<uint32_t>((uint32_t) i); break;
        case 5: o.put<int32_t>((int32_t) i); break;
        case 6: o.put<float>((float) d); break;
        case 7: o.put<uint8_t>(i ? 1 : 0); break;
        case 10: o.put<uint64_t>(v.u64()); break;
        case 11: o.put<int64_t>(i); break;
        case 12: o.put<double>(d); break;
        default: throw std::runtime_error("not a scalar type");
    }
}

struct kv_rec {
    std::string key;
    uint32_t    type = 0;
    std::string payload;  // the value's bytes after the type
};

struct t_rec {
    std::string           name;
    std::vector<uint64_t> dims;
    uint32_t              type = 0;
};

struct stub {
    std::string         path;  // as in the repo: "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    uint32_t            version = 3;
    std::vector<kv_rec> kv;
    std::vector<t_rec>  t;
    std::string         tinfo_sha256;

    kv_rec * key(const std::string & k) {
        for (kv_rec & r : kv) {
            if (r.key == k) {
                return &r;
            }
        }
        return nullptr;
    }
    t_rec * tensor(const std::string & n) {
        for (t_rec & r : t) {
            if (r.name == n) {
                return &r;
            }
        }
        return nullptr;
    }
    template <typename T> void set(const std::string & k, uint32_t type, T v) {
        bytes o;
        o.put<T>(v);
        kv_rec * r = key(k);
        if (r == nullptr) {
            kv.push_back({k, type, o.b});
        } else {
            r->type    = type;
            r->payload = o.b;
        }
    }
    void drop_key(const std::string & k) {
        for (size_t i = 0; i < kv.size(); ++i) {
            if (kv[i].key == k) {
                kv.erase(kv.begin() + (std::ptrdiff_t) i);
                return;
            }
        }
    }
    void drop_tensor(const std::string & n) {
        for (size_t i = 0; i < t.size(); ++i) {
            if (t[i].name == n) {
                t.erase(t.begin() + (std::ptrdiff_t) i);
                return;
            }
        }
    }

    // the header as make_header_stubs.py writes it: the offsets laid out again, padded to the alignment
    std::string bytes_of(std::string * tinfo_out = nullptr) const {
        uint64_t align = 32;
        for (const kv_rec & r : kv) {
            if (r.key == "general.alignment" && r.type == 4) {
                uint32_t a = 0;
                std::memcpy(&a, r.payload.data(), 4);
                align = a;
            }
        }
        bytes o;
        o.b = "GGUF";
        o.put<uint32_t>(version);
        o.put<uint64_t>(t.size());
        o.put<uint64_t>(kv.size());
        for (const kv_rec & r : kv) {
            o.str(r.key);
            o.put<uint32_t>(r.type);
            o.b += r.payload;
        }
        bytes    ti;
        uint64_t off = 0;
        for (const t_rec & r : t) {
            ti.str(r.name);
            ti.put<uint32_t>((uint32_t) r.dims.size());
            uint64_t n = 1;
            for (uint64_t d : r.dims) {
                ti.put<uint64_t>(d);
                n *= d;
            }
            ti.put<uint32_t>(r.type);
            ti.put<uint64_t>(off);
            const q4::type_info * tt = q4::get_type_info(r.type);
            const uint64_t nbytes = tt ? n / (uint64_t) tt->block * (uint64_t) tt->bytes : 0;
            off = (off + nbytes + align - 1) / align * align;
        }
        if (tinfo_out) {
            *tinfo_out = ti.b;
        }
        o.b += ti.b;
        o.b.resize((o.b.size() + align - 1) / align * align, '\0');
        return o.b;
    }
};

struct stub_set {
    std::vector<stub>                  files;
    std::map<std::string, std::string> big;  // the payloads of the long arrays, by the real array's sha256

    std::string payload(uint32_t t, const qc::json & v, const qc::json & strings) {
        bytes o;
        if (t == 8) {
            o.str(v.kind == qc::json::obj_v ? strings.at(v.at("ref").s).s : v.s);
            return o.b;
        }
        if (t != 9) {
            put_scalar(o, t, v);
            return o.b;
        }
        const uint32_t et = gtype(v.at("type").s);
        if (const qc::json * vals = v.find("values")) {
            o.put<uint32_t>(et);
            o.put<uint64_t>(vals->a.size());
            for (const qc::json & x : vals->a) {
                if (et == 8) {
                    o.str(x.s);
                } else {
                    put_scalar(o, et, x);
                }
            }
            return o.b;
        }
        const std::string sha = v.at("sha256").s + "/" + v.at("synth").s;
        auto              it  = big.find(sha);
        if (it != big.end()) {
            return it->second;
        }
        const uint64_t    n     = v.at("n").u64();
        const std::string synth = v.at("synth").s;
        o.put<uint32_t>(et);
        o.put<uint64_t>(n);
        if (synth == "tokens") {
            std::vector<std::string> toks((size_t) n);
            for (uint64_t i = 0; i < n; ++i) {
                toks[(size_t) i] = "<stub-" + std::to_string(i) + ">";
            }
            for (const qc::json & k : v.at("keep").a) {
                toks[(size_t) k.a[0].i] = k.a[1].s;
            }
            for (const std::string & s : toks) {
                o.str(s);
            }
        } else if (synth == "empty") {
            for (uint64_t i = 0; i < n; ++i) {
                o.str("");
            }
        } else if (synth == "rle") {
            uint64_t m = 0;
            for (const qc::json & run : v.at("runs").a) {
                for (int64_t k = 0; k < run.a[1].i; ++k, ++m) {
                    put_scalar(o, et, run.a[0]);
                }
            }
            if (m != n) {
                throw std::runtime_error("the runs do not add up");
            }
        } else {
            throw std::runtime_error("unknown synth " + synth);
        }
        big[sha] = o.b;
        return o.b;
    }

    void load(const std::string & text) {
        const qc::json doc = qc::parse_json(text);
        if (doc.at("format").s != "maya-qwen4moe header stubs" || doc.at("version").i != 1) {
            throw std::runtime_error("not a header stub file of version 1");
        }
        const qc::json & strings = doc.at("strings");
        const qc::json & layouts = doc.at("layouts");
        for (const qc::json & f : doc.at("files").a) {
            stub s;
            s.path         = f.at("path").s;
            s.version      = (uint32_t) f.at("version").i;
            s.tinfo_sha256 = f.at("tinfo_sha256").s;
            for (const qc::json & r : f.at("kv").a) {
                const uint32_t t = gtype(r.a[1].s);
                s.kv.push_back({r.a[0].s, t, payload(t, r.a[2], strings)});
            }
            std::vector<uint32_t> types;
            for (const qc::json & run : f.at("types").a) {
                types.insert(types.end(), (size_t) run.a[1].i, (uint32_t) run.a[0].i);
            }
            const qc::json & lay = layouts.a.at((size_t) f.at("layout").i);
            if (lay.a.size() != types.size()) {
                throw std::runtime_error(s.path + ": the types do not match the layout");
            }
            for (size_t i = 0; i < lay.a.size(); ++i) {
                t_rec r;
                r.name = lay.a[i].a[0].s;
                for (const qc::json & d : lay.a[i].a[1].a) {
                    r.dims.push_back(d.u64());
                }
                r.type = types[i];
                s.t.push_back(std::move(r));
            }
            files.push_back(std::move(s));
        }
    }

    const stub & get(const std::string & path) const {
        for (const stub & s : files) {
            if (s.path == path) {
                return s;
            }
        }
        throw std::runtime_error("no stub " + path);
    }
};

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

void write_file(const fs::path & p, const std::string & b) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(b.data(), (std::streamsize) b.size());
    if (!f) {
        throw std::runtime_error("cannot write " + p.string());
    }
}

// --- running the check ------------------------------------------------------------------------------------------

struct result {
    int         rc = -1;
    std::string out;

    bool line(const std::string & prefix, const std::string & part = std::string()) const {
        std::istringstream in(out);
        std::string        l;
        while (std::getline(in, l)) {
            if (l.compare(0, prefix.size(), prefix) == 0 && l.find(part) != std::string::npos) {
                return true;
            }
        }
        return false;
    }
    int lines(const std::string & prefix = std::string()) const {
        std::istringstream in(out);
        std::string        l;
        int                n = 0;
        while (std::getline(in, l)) {
            n += l.compare(0, prefix.size(), prefix) == 0;
        }
        return n;
    }
    bool clean() const { return rc == qc::k_clean && line("verdict: clean"); }
};

result check(const std::vector<std::string> & files, const std::vector<std::string> & ple = {}, bool headers_only = true,
             const std::string & compare = {}) {
    qc::options o;
    o.template_path = compare;
    o.files         = files;
    o.ple          = ple;
    o.headers_only = headers_only;
    std::ostringstream os;
    result             r;
    r.rc  = qc::run(o, os);
    r.out = os.str();
    return r;
}

// a failed expectation shows what the check printed
void show(const char * what, const result & r) {
    std::fprintf(stderr, "---- %s (exit %d):\n", what, r.rc);
    std::istringstream in(r.out);
    std::string        l;
    int                n = 0;
    while (std::getline(in, l) && n++ < 40) {
        std::fprintf(stderr, "  %s\n", l.c_str());
    }
}

#define EXPECT(what, r, cond)   \
    do {                        \
        const bool ok_ = (cond); \
        CHECK(cond);            \
        if (!ok_) {             \
            show(what, r);      \
        }                       \
    } while (0)

std::string find_json() {
    const std::string rel = "tests/maya-core/real_stubs/real_headers.json";
    if (fs::exists(rel)) {
        return rel;
    }
    const fs::path here = fs::path(__FILE__).parent_path() / "real_stubs" / "real_headers.json";
    return here.string();
}

std::string first_part_of(const std::string & dir_prefix, const std::vector<stub> & files, const std::string & quant) {
    for (const stub & s : files) {
        if (s.path.rfind(quant + "/", 0) == 0 && s.path.find("-00001-of-") != std::string::npos) {
            return dir_prefix + s.path;
        }
    }
    return std::string();
}

// --- byte edits of a real GGUF file (the tiny fixtures) -----------------------------------------------------------

template <typename T> T get_at(const std::string & b, size_t at) {
    T v{};
    if (at + sizeof(T) <= b.size()) {
        std::memcpy(&v, b.data() + at, sizeof(T));
    }
    return v;
}

template <typename T> void put_at(std::string & b, size_t at, T v) {
    std::memcpy(&b[at], &v, sizeof(T));
}

// where the u64 length + text of s starts in the header (the first occurrence), or npos
size_t find_str(const std::string & b, const std::string & s) {
    std::string pat(8, '\0');
    put_at<uint64_t>(pat, 0, s.size());
    return b.find(pat + s);
}

// the offsets of a GGUF v3 header: [after the keys, after the tensor infos]; {0, 0} when it cannot be walked
std::pair<size_t, size_t> header_ends(const std::string & b) {
    static const size_t scalar[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    size_t              p          = 24;
    auto skip_value = [&](uint32_t t) {
        if (t == 8) {
            p += 8 + get_at<uint64_t>(b, p);
        } else {
            p += scalar[t];
        }
    };
    const uint64_t n_t = get_at<uint64_t>(b, 8), n_kv = get_at<uint64_t>(b, 16);
    for (uint64_t i = 0; i < n_kv && p < b.size(); ++i) {
        p += 8 + get_at<uint64_t>(b, p);
        const uint32_t t = get_at<uint32_t>(b, p);
        p += 4;
        if (t > 12) {
            return {0, 0};
        }
        if (t == 9) {
            const uint32_t at = get_at<uint32_t>(b, p);
            const uint64_t n  = get_at<uint64_t>(b, p + 4);
            p += 12;
            if (at > 12 || at == 9) {
                return {0, 0};
            }
            for (uint64_t k = 0; k < n && p < b.size(); ++k) {
                skip_value(at);
            }
        } else {
            skip_value(t);
        }
    }
    const size_t kv_end = p;
    for (uint64_t i = 0; i < n_t && p < b.size(); ++i) {
        p += 8 + get_at<uint64_t>(b, p);
        p += 4 + 8 * (size_t) get_at<uint32_t>(b, p) + 4 + 8;
    }
    return p <= b.size() ? std::make_pair(kv_end, p) : std::make_pair(size_t(0), size_t(0));
}

// A hostile header that is only big arrays (32 MiB of u8, 4M empty tokens): the check keeps the first values of a
// numeric array and a hash per token, so it stays within twice the file's size; run in a child with an address space
// limit of 160 MiB above its size (Linux, without a sanitizer, which reserves address space of its own)
#if defined(__linux__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#    define Q4_TEST_MEMORY 1
#endif
#if defined(__has_feature)
#    if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#        undef Q4_TEST_MEMORY
#    endif
#endif

void hostile_memory(const std::string & path) {
#ifdef Q4_TEST_MEMORY
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        {
            std::string b("GGUF");
            auto        u32 = [&](uint32_t v) { b.append((const char *) &v, 4); };
            auto        u64 = [&](uint64_t v) { b.append((const char *) &v, 8); };
            auto        str = [&](const std::string & s) {
                u64(s.size());
                b += s;
            };
            const uint64_t n_u8 = uint64_t(32) << 20, n_tok = uint64_t(4) << 20;
            u32(3);
            u64(0);
            u64(2);
            str("hostile.u8");
            u32(9);
            u32(0);
            u64(n_u8);
            b.append((size_t) n_u8, '\1');
            str("tokenizer.ggml.tokens");
            u32(9);
            u32(8);
            u64(n_tok);
            b.append((size_t) n_tok * 8, '\0');
            write_file(path, b);
        }
        uint64_t      vm = 0;
        std::ifstream status("/proc/self/status");
        std::string   l;
        while (std::getline(status, l)) {
            if (l.compare(0, 7, "VmSize:") == 0) {
                vm = std::strtoull(l.c_str() + 7, nullptr, 10) * 1024;
            }
        }
        const rlim_t cap = (rlim_t) (vm + (uint64_t(160) << 20));
        const rlimit lim{cap, cap};
        if (vm == 0 || setrlimit(RLIMIT_AS, &lim) != 0) {
            _exit(10);
        }
        try {
            const result r = check({path}, {}, true);
            // read whole: the verdict is about the keys (no general.architecture), not a failed allocation
            _exit(r.rc == qc::k_mismatch && r.line("mismatched key general.architecture") ? 0 : 11);
        } catch (...) {
            _exit(12);
        }
    }
    int st = 0;
    CHECK(pid > 0 && waitpid(pid, &st, 0) == pid);
    if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) {
        std::fprintf(stderr, "FAIL hostile memory: the child ended with status %d\n", st);
        ++g_fail;
    }
    std::error_code ec;
    fs::remove(path, ec);
#else
    (void) path;
#endif
}

// q4tiny-full.gguf broken by hand: each fault is caught by its own line; truncated and hostile headers are refused
// as unreadable (or mismatched), never crash the check nor make it allocate what the header claims
void tiny_broken(const std::string & path, const std::string & T) {
    std::string good;
    if (!read_file(path, good)) {
        CHECK(!"cannot read the tiny fixture");
        return;
    }
    const auto [kv_end, ti_end] = header_ends(good);
    CHECK(kv_end > 24 && ti_end > kv_end);
    if (!(kv_end > 24 && ti_end > kv_end)) {
        return;
    }
    int  n    = 0;
    auto run = [&](const std::string & b, bool headers_only) {
        const std::string f = T + std::to_string(++n) + "/q4tiny-full.gguf";
        write_file(f, b);
        return check({f}, {}, headers_only);
    };
    // the tensor info of name: the offset of its n_dims
    auto tinfo = [&](const std::string & b, const std::string & name) {
        const size_t at = find_str(b.substr(0, ti_end), name);
        CHECK(at != std::string::npos && at >= kv_end);
        return at + 8 + name.size();
    };
    {
        std::string  b  = good;
        const size_t at = find_str(b, "blk.3.ffn_down_exps.weight");
        CHECK(at != std::string::npos);
        b[at + 8 + std::strlen("blk.3.ffn_down_exp")] = 'z';
        const result r = run(b, false);
        EXPECT("tiny: renamed tensor", r, r.rc == qc::k_mismatch && r.line("missing tensor blk.3.ffn_down_exps.weight") &&
               r.line("unknown tensor blk.3.ffn_down_expz.weight"));
    }
    {
        std::string  b  = good;
        const size_t at = tinfo(b, "blk.0.ffn_gate_inp.weight");
        CHECK(get_at<uint32_t>(b, at) == 2 && get_at<uint64_t>(b, at + 12) == 8);
        put_at<uint64_t>(b, at + 12, 4);
        const result r = run(b, false);
        EXPECT("tiny: wrong shape", r, r.rc == qc::k_mismatch &&
               r.line("mismatched tensor blk.0.ffn_gate_inp.weight: shape [64, 4], the loader asks for [64, 8]"));
    }
    {
        std::string  b  = good;
        const size_t at = tinfo(b, "blk.0.ssm_norm.weight");
        CHECK(get_at<uint32_t>(b, at) == 1 && get_at<uint32_t>(b, at + 12) == q4::T_F32);
        put_at<uint32_t>(b, at + 12, q4::T_F16);
        const result r = run(b, false);
        EXPECT("tiny: wrong type", r, r.rc == qc::k_mismatch &&
               r.line("mismatched tensor blk.0.ssm_norm.weight: type F16; c1ba741d writes F32 here"));
    }
    {
        std::string  b  = good;
        const size_t at = find_str(b, "qwen4exp.embedding_length");
        CHECK(at != std::string::npos && at < kv_end);
        b[at + 8 + std::strlen("qwen4exp.embedding_lengt")] = 'z';
        const result r = run(b, false);
        EXPECT("tiny: renamed key", r, r.rc == qc::k_mismatch && r.line("missing key qwen4exp.embedding_length") &&
               r.line("unknown key qwen4exp.embedding_lengtz"));
    }
    {
        const result r = run(good.substr(0, good.size() / 2), false);
        EXPECT("tiny: data cut", r, r.rc == qc::k_mismatch && r.line("mismatched tensor ", "an incomplete download?"));
        const result h = run(good.substr(0, good.size() / 2), true);
        EXPECT("tiny: data cut, headers only", h, h.clean());
    }
    // the pre-tokenizer: c1ba741d loads any name it knows (a note says it is not Qwen4's), refuses an unknown one
    {
        const std::string key = "tokenizer.ggml.pre";
        const size_t      at  = find_str(good, key);
        CHECK(at != std::string::npos && at < kv_end && get_at<uint32_t>(good, at + 8 + key.size()) == 8);
        const size_t val = at + 8 + key.size() + 4;
        CHECK(get_at<uint64_t>(good, val) == 5 && good.compare(val + 8, 5, "qwen4") == 0);
        std::string b = good;
        b.replace(val + 8, 5, "qwen2");
        result r = run(b, true);
        EXPECT("tiny: pre-tokenizer qwen2", r,
               r.clean() && r.line("  pre-tokenizer: tokenizer.ggml.pre is 'qwen2', not Qwen4's 'qwen4'"));
        b.replace(val + 8, 5, "qwenX");
        r = run(b, true);
        EXPECT("tiny: pre-tokenizer qwenX", r, r.rc == qc::k_mismatch && r.line("mismatched rule vocab.pre"));
        const result g = run(good, true);
        EXPECT("tiny: pre-tokenizer qwen4", g, g.clean() && !g.line("  pre-tokenizer:"));
    }
    // every cut inside the header (each byte of the first 64, then about 400 points): unreadable, one line
    const std::string head = good.substr(0, ti_end);
    int               n_cut = 0, n_cut_bad = 0;
    for (size_t len = 0; len < ti_end; len += (len < 64 ? 1 : std::max<size_t>(1, ti_end / 400))) {
        const result r = run(head.substr(0, len), true);
        ++n_cut;
        if (!(r.rc == qc::k_unreadable && r.line("unreadable file ") && r.line("verdict: unreadable"))) {
            if (++n_cut_bad <= 3) {
                show(("tiny: cut at " + std::to_string(len)).c_str(), r);
            }
        }
    }
    CHECK(n_cut_bad == 0);
    // hostile counts and lengths: refused, quickly, without an allocation of that size
    struct hostile {
        const char * what;
        size_t       at;
        int          width;
        uint64_t     v;
    };
    const size_t        k0    = 24;  // the first key
    const size_t        t_emb = tinfo(good, "blk.0.ssm_norm.weight");
    const std::vector<hostile> hs = {
        {"n_tensors", 8, 8, UINT64_MAX},          {"n_tensors", 8, 8, uint64_t(1) << 40},
        {"n_kv", 16, 8, UINT64_MAX},              {"n_kv", 16, 8, uint64_t(1) << 40},
        {"key length", k0, 8, UINT64_MAX},        {"key length", k0, 8, uint64_t(1) << 40},
        {"key type", k0 + 8 + get_at<uint64_t>(good, k0), 4, 77},
        {"n_dims", t_emb, 4, 0xFFFFFFFFu},        {"n_dims", t_emb, 4, 5},
        {"dim", t_emb + 4, 8, UINT64_MAX},        {"dim", t_emb + 4, 8, uint64_t(1) << 62},
        {"tensor type", t_emb + 12, 4, 1000},     {"tensor offset", t_emb + 16, 8, UINT64_MAX - 7},
    };
    for (const hostile & h : hs) {
        std::string b = head;
        if (h.width == 8) {
            put_at<uint64_t>(b, h.at, h.v);
        } else {
            put_at<uint32_t>(b, h.at, (uint32_t) h.v);
        }
        const result r = run(b, true);
        EXPECT(h.what, r, (r.rc == qc::k_unreadable || r.rc == qc::k_mismatch) && r.lines("verdict: ") == 1 &&
               !r.line("verdict: clean"));
    }
    // 400 random byte changes in the header (a fixed seed): any verdict, but always one, and no crash
    std::mt19937 rng(8001);
    int          n_fuzz_bad = 0;
    for (int i = 0; i < 400; ++i) {
        std::string b = head;
        for (int k = 0; k < 1 + i % 4; ++k) {
            b[rng() % b.size()] = (char) (rng() & 0xff);
        }
        result r;
        try {
            r = run(b, true);
        } catch (const std::exception & e) {
            r.out = std::string("exception: ") + e.what();
        }
        if (r.rc < 0 || r.rc > 2 || r.lines("verdict: ") != 1) {
            if (++n_fuzz_bad <= 3) {
                show("tiny: fuzz", r);
            }
        }
    }
    CHECK(n_fuzz_bad == 0);
    hostile_memory(T + "mem.gguf");
    std::printf("test_check_file: tiny broken: %d edits, %d header cuts, %zu hostile headers, 400 fuzzed headers\n", 5,
                n_cut, hs.size());
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1) {
        std::vector<std::string> args{"--check-file"};
        for (int i = 1; i < argc; ++i) {
            args.push_back(argv[i]);
        }
        std::ostringstream os;
        const int          rc = qc::main_check_file(args, os, std::cerr);
        std::fputs(os.str().c_str(), stdout);
        return rc;
    }

    // 1. the manifest, as built in
    {
        CHECK(qc::validate_manifest(qc::builtin_manifest()).empty());
        if (!qc::validate_manifest(qc::builtin_manifest()).empty()) {
            std::fprintf(stderr, "manifest: %s\n", qc::validate_manifest(qc::builtin_manifest()).c_str());
        }
        const qc::json m = qc::parse_json(qc::builtin_manifest());
        CHECK(m.at("spec_ref").s == qc::k_spec_ref);
        CHECK(m.at("template").at("sha256").s == "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78");
        CHECK(qc::sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        CHECK(qc::sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        CHECK(qc::fnv1a64("") == 0xcbf29ce484222325ull && qc::fnv1a64("a") == 0xaf63dc4c8601ec8cull);
        std::vector<std::string> impl = qc::implemented_layout_rules();
        for (const qc::json & r : m.at("layout_rules").a) {
            CHECK(std::find(impl.begin(), impl.end(), r.at("id").s) != impl.end());
        }
        CHECK(!qc::validate_manifest("{}").empty());
        const qc::json j = qc::parse_json("{\"a\": [1, -2, 18446744073709551615, 1.5, \"\\u00e9\\ud83d\\ude00\", true, null]}");
        CHECK(j.at("a").a.size() == 7 && j.at("a").a[1].i == -2 && j.at("a").a[2].u64() == UINT64_MAX);
        CHECK(j.at("a").a[3].kind == qc::json::num_v && j.at("a").a[3].d == 1.5);
        CHECK(j.at("a").a[4].s == "\xc3\xa9\xf0\x9f\x98\x80" && j.at("a").a[5].b && j.at("a").a[6].kind == qc::json::null_v);
    }

    // 2. the stubs of the 55 real files: the tensor infos are the real ones byte for byte
    std::string text;
    const std::string json_path = find_json();
    if (!read_file(json_path, text)) {
        std::fprintf(stderr, "FAIL cannot read %s\n", json_path.c_str());
        return 1;
    }
    stub_set S;
    S.load(text);
    CHECK(S.files.size() == 55);

    std::random_device rd;
    const fs::path     tmp = fs::temp_directory_path() / ("q4_check_file_" + std::to_string(rd() % 100000000u));
    const std::string  T   = tmp.string() + "/";
    fs::remove_all(tmp);
    int n_exact = 0;
    std::vector<std::string> all;
    for (const stub & s : S.files) {
        std::string tinfo;
        const std::string b = s.bytes_of(&tinfo);
        n_exact += qc::sha256_hex(tinfo.data(), tinfo.size()) == s.tinfo_sha256;
        write_file(T + "real/" + s.path, b);
        all.push_back(T + "real/" + s.path);
    }
    CHECK(n_exact == 55);
    std::printf("test_check_file: %d of 55 stubs carry the real tensor infos byte for byte\n", n_exact);

    // 3. every file alone: each model at its first part (its other parts found next to it), at a later part, the MTP
    // file, each mmproj, each n-gram table
    int n_models = 0, n_other = 0, n_bad = 0;
    for (const stub & s : S.files) {
        const std::string p = T + "real/" + s.path;
        const result      r = check({p});
        if (!r.clean()) {
            ++n_bad;
            show(s.path.c_str(), r);
            continue;
        }
        if (s.path.find("-00001-of-") != std::string::npos || s.path.rfind("MTP/", 0) == 0) {
            ++n_models;
            EXPECT(s.path.c_str(), r, r.line("verdict: clean - 1 model, 0 mmproj, 0 tables"));
            EXPECT(s.path.c_str(), r, r.line("  template: the same as Qwen4-35B-A3B.jinja"));
            EXPECT(s.path.c_str(), r, r.line("  quant: ", "of unsloth/Qwen4-35B-A3B-GGUF@85a51187"));
            EXPECT(s.path.c_str(), r, r.line("  memory: VRAM "));
        } else {
            ++n_other;
        }
    }
    CHECK(n_bad == 0);
    CHECK(n_models == 24);  // 23 quants and the MTP file
    CHECK(n_other == 31);   // 24 later parts, 4 tables, 3 mmproj
    std::printf("test_check_file: %d of 55 files alone come out clean (%d models)\n", 55 - n_bad, n_models);
    {
        const result r = check({T + "real/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"});
        EXPECT("a later part", r, r.clean() && r.line("model ", "UD-Q4_K_XL-00001-of-00002.gguf"));
        const result b = check({T + "real/BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf"});
        EXPECT("BF16 part 2", b, b.clean() && b.line("  part 3/3 ", "(the n-gram table, BF16)"));
        const result m = check({T + "real/mmproj-F16.gguf", T + "real/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"});
        EXPECT("mmproj with a model", m, m.clean() && m.line("mmproj ", "projector qwen3vl_merger") && !m.line("  width:"));
        const result u = check({T + "real/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"});
        EXPECT("UD-Q4_K_XL", u, u.line("  quant: UD-Q4_K_XL of unsloth/Qwen4-35B-A3B-GGUF@85a51187"));
        EXPECT("UD-Q4_K_XL", u, u.line("  memory: VRAM ", "RAM 10.73 GiB (11520258048 bytes) (per_layer_token_embd"));
        const result t = check({T + "real/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"});
        EXPECT("MTP", t, t.line("model ", "the MTP block only (layer 40 of 41)"));
    }

    // 4. all 55 at once
    {
        const result r = check(all);
        EXPECT("all 55", r, r.clean() && r.line("verdict: clean - 24 models, 3 mmproj, 4 tables in the c1ba741d format"));
        EXPECT("all 55", r, r.lines("  fit: as --ple it fits 23 of the 23 models given") == 4);
        std::printf("test_check_file: all 55 at once: exit %d, %d lines\n", r.rc, r.lines());
    }

    // 5. the n-gram tables (engram/*.gguf_file): as --ple with the model's own table part there (it is skipped) and
    // not there (allowed), and swapped in by hand as part 2 of 2 (split.no and split.count stamped)
    {
        const stub & p1 = S.get("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        const std::string lone = T + "lone/" + p1.path;
        write_file(lone, p1.bytes_of());
        const std::string first = T + "real/" + p1.path;
        for (const char * q : {"BF16", "IQ4_NL", "Q5_1", "Q8_0"}) {
            const std::string e = T + "real/engram/Qwen4-35B-A3B-engram-" + q + ".gguf_file";
            const result      a = check({first}, {e});
            EXPECT(q, a, a.clean() && a.line("  part 2/2 ", "skipped, the table comes from --ple"));
            const result b = check({lone}, {e});
            EXPECT(q, b, b.clean() && b.line("  part 2/2 ", "not there; allowed, the table comes from --ple"));
            stub sw = S.get(std::string("engram/Qwen4-35B-A3B-engram-") + q + ".gguf_file");
            sw.set<uint16_t>("split.no", 2, 1);
            sw.set<uint16_t>("split.count", 2, 2);
            const std::string dir = T + "swap-" + q + "/";
            write_file(dir + p1.path, p1.bytes_of());
            write_file(dir + "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", sw.bytes_of());
            const result c = check({dir + p1.path});
            EXPECT(q, c, c.clean() && c.line("  part 2/2 ", std::string("(the n-gram table, ") + q + ")"));
            // not stamped: llama.cpp refuses the part
            write_file(dir + "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                       S.get(std::string("engram/Qwen4-35B-A3B-engram-") + q + ".gguf_file").bytes_of());
            const result d = check({dir + p1.path});
            EXPECT(q, d, d.rc == qc::k_mismatch && d.line("mismatched key split.no: 0 in part 2 of 2; it is 1 there"));
        }
        const result n = check({lone});
        EXPECT("no table", n, n.rc == qc::k_mismatch && n.line("missing file Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"));
        EXPECT("no table", n, n.line("missing tensor per_layer_token_embd.weight"));
        EXPECT("no table", n, n.line("  part 2/2 ", "pass --ple <engram-file>"));
    }

    // 6. broken stubs: each caught by its own line
    {
        const stub & base = S.get("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        const stub & part = S.get("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
        int          n_case = 0;
        auto run = [&](const char * name, const stub & s, bool with_part = true, const stub * part2 = nullptr,
                       bool headers_only = true) {
            const std::string dir = T + "broken/" + std::to_string(++n_case) + "/";
            write_file(dir + s.path, s.bytes_of());
            if (with_part) {
                write_file(dir + part.path, (part2 ? *part2 : part).bytes_of());
            }
            result r = check({dir + s.path}, {}, headers_only);
            (void) name;
            return r;
        };
        {
            stub s = base;
            auto & payload = s.key("tokenizer.chat_template")->payload;
            payload.back() ^= 1;
            const result r = run("changed template", s);
            EXPECT("changed template", r, r.line("  template: DIFFERS from Qwen4-35B-A3B.jinja"));
            write_file(T + "custom.jinja", payload.substr(sizeof(uint64_t)));
            const result match = check({T + "broken/" + std::to_string(n_case) + "/" + s.path}, {}, true,
                                       T + "custom.jinja");
            EXPECT("explicit template", match, match.line("  template: the same as custom.jinja"));
        }
        {
            stub s = base;
            s.drop_tensor("blk.7.ffn_down_exps.weight");
            const result r = run("missing tensor", s);
            EXPECT("missing tensor", r, r.rc == qc::k_mismatch && r.line("missing tensor blk.7.ffn_down_exps.weight: [512, 2048, 256] is needed"));
        }
        {
            stub s = base;
            s.tensor("blk.0.ffn_gate_inp.weight")->dims = {2048, 128};
            const result r = run("wrong shape", s);
            EXPECT("wrong shape", r, r.rc == qc::k_mismatch &&
                   r.line("mismatched tensor blk.0.ffn_gate_inp.weight: shape [2048, 128], the loader asks for [2048, 256]"));
        }
        {
            stub s = base;
            s.tensor("blk.0.ffn_gate_inp.weight")->type = q4::T_Q8_0;
            s.tensor("blk.0.ssm_norm.weight")->type     = q4::T_F16;
            const result r = run("wrong type", s);
            EXPECT("wrong type", r, r.rc == qc::k_mismatch &&
                   r.line("mismatched tensor blk.0.ffn_gate_inp.weight: type Q8_0; c1ba741d writes F32 here") &&
                   r.line("mismatched tensor blk.0.ssm_norm.weight: type F16; c1ba741d writes F32 here"));
        }
        {
            const result r = run("missing part", base, false);
            EXPECT("missing part", r, r.rc == qc::k_mismatch &&
                   r.line("missing file Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf: part 2 of 2 is not there"));
        }
        {
            stub s = base;
            s.set<uint32_t>("qwen4exp.bogus", 4, 7);
            const result r = run("stray key", s);
            EXPECT("stray key", r, r.rc == qc::k_mismatch && r.lines("unknown ") == 1 &&
                   r.line("unknown key qwen4exp.bogus: a u32 7; no part of c1ba741d knows this key"));
        }
        {
            stub s = base;
            s.t.push_back({"blk.0.bogus.weight", {16}, q4::T_F32});
            const result r = run("stray tensor", s);
            EXPECT("stray tensor", r, r.rc == qc::k_mismatch && r.line("unknown tensor blk.0.bogus.weight: F32 [16]"));
        }
        {
            stub s = base;
            s.set<int32_t>("qwen4exp.block_count", 5, 41);
            const result r = run("wrong key type", s);
            EXPECT("wrong key type", r, r.rc == qc::k_mismatch && r.line("mismatched key qwen4exp.block_count: a i32 41"));
        }
        {
            stub s = base;
            s.drop_key("qwen4exp.embedding_length");
            const result r = run("missing key", s);
            EXPECT("missing key", r, r.rc == qc::k_mismatch && r.line("missing key qwen4exp.embedding_length") &&
                   !r.line("mismatched tensor", "cannot be checked") && r.line("  tensors: ", "not checked"));
        }
        {
            stub s = base;
            s.set<uint32_t>("qwen4exp.expert_count", 4, 0);
            const result r = run("dense", s);
            EXPECT("dense", r, r.rc == qc::k_mismatch && r.lines("refused ") == 1 && r.lines() == 2 &&
                   r.line("refused model ", "plan decision 3") && r.line("verdict: refused"));
        }
        {
            stub s = base;
            s.tensor("blk.0.ssm_out.weight")->type = q4::T_NVFP4;
            const result r = run("NVFP4 without its scale", s);
            EXPECT("NVFP4", r, r.rc == qc::k_mismatch && r.line("missing tensor blk.0.ssm_out.scale: the NVFP4 weight"));
        }
        {
            stub s = base;
            s.t.push_back({"blk.0.ssm_out.scale", {7}, q4::T_F32});
            s.t.push_back({"blk.0.ffn_gate_exps.scale", {1}, q4::T_F16});
            const result r = run("scales", s);
            EXPECT("scales", r, r.rc == qc::k_mismatch &&
                   r.line("mismatched tensor blk.0.ssm_out.scale: shape [7] does not fit the weight [4096, 2048]") &&
                   r.line("mismatched tensor blk.0.ffn_gate_exps.scale: type F16; a weight scale is F32"));
            stub ok = base;
            ok.t.push_back({"blk.0.ssm_out.scale", {2048}, q4::T_F32});
            ok.t.push_back({"blk.0.ffn_gate_exps.scale", {512, 256}, q4::T_F32});
            ok.t.push_back({"blk.0.ffn_gate_exps.input_scale", {256}, q4::T_F32});
            ok.set<int32_t>("split.tensors.count", 5, 915);
            const result g = run("good scales", ok);
            EXPECT("good scales", g, g.clean());
        }
        {
            stub s = base;
            s.version = 1;
            const result r = run("GGUF version 1", s);
            EXPECT("version", r, r.rc == qc::k_mismatch && r.line("mismatched file: GGUF version 1"));
        }
        {
            stub p2 = part;
            p2.t.push_back(base.t[0]);
            const result r = run("a tensor in two parts", base, true, &p2);
            EXPECT("duplicate", r, r.rc == qc::k_mismatch && r.line("mismatched tensor " + base.t[0].name + ": in part 2"));
        }
        {
            const result r = run("tensor data not there", base, true, nullptr, false);
            EXPECT("data bounds", r, r.rc == qc::k_mismatch && r.line("mismatched tensor ", "an incomplete download?"));
        }
        {
            stub mm = S.get("mmproj-F16.gguf");
            mm.tensor("mm.2.bias")->dims = {1024};
            mm.tensor("mm.2.weight")->dims[1] = 1024;
            mm.drop_tensor("mm.0.weight");
            const std::string d = T + "broken/mmproj/";
            write_file(d + "mmproj-F16.gguf", mm.bytes_of());
            const result r = check({d + "mmproj-F16.gguf", T + "real/" + base.path});
            EXPECT("mmproj", r, r.rc == qc::k_mismatch && r.line("mismatched rule mmproj.width: the projector writes 1024") &&
                   r.line("missing tensor mm.0.weight: libmtmd needs it"));
        }
        {
            stub tb = S.get("engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file");
            tb.tensor("per_layer_token_embd.weight")->dims = {128, 1024};
            const std::string d = T + "broken/table/";
            write_file(d + "small.gguf_file", tb.bytes_of());
            const result r = check({d + "small.gguf_file", T + "real/" + base.path});
            EXPECT("small table", r, r.rc == qc::k_mismatch &&
                   r.line("mismatched tensor per_layer_token_embd.weight: shape [128, 1024]; as --ple of"));
            const result p = check({T + "real/" + base.path}, {d + "small.gguf_file"});
            EXPECT("small table as --ple", p, p.rc == qc::k_mismatch && p.line("mismatched tensor per_layer_token_embd.weight: shape [128, 1024]"));
        }
        {
            const std::string d = T + "broken/files/";
            const std::string b = base.bytes_of();
            write_file(d + "truncated.gguf", b.substr(0, b.size() / 3));
            write_file(d + "text.gguf", "this is not a GGUF file\n");
            const result t = check({d + "truncated.gguf"});
            EXPECT("truncated", t, t.rc == qc::k_unreadable && t.line("unreadable file ", "its header ends early"));
            const result x = check({d + "text.gguf"});
            EXPECT("not GGUF", x, x.rc == qc::k_unreadable && x.line("unreadable file ", "not a GGUF file"));
            const result n = check({d + "nothing-here.gguf"});
            EXPECT("no file", n, n.rc == qc::k_unreadable && n.line("unreadable file ", "cannot open it"));
            const result m = check({d + "nothing-here.gguf", T + "real/" + base.path});
            EXPECT("no file and a clean one", m, m.rc == qc::k_unreadable && m.line("verdict: unreadable"));
        }
        std::printf("test_check_file: %d broken stubs\n", n_case);
    }

    // 7. the tiny fixtures (tools/qwen4/make_tiny_gguf.py writes them to bench/qwen4moe)
    {
        const std::string dir = "bench/qwen4moe/";
        if (!fs::exists(dir + "q4tiny-full.gguf")) {
            std::printf("test_check_file: tiny fixtures skipped (run python3 tools/qwen4/make_tiny_gguf.py)\n");
        } else {
            for (const char * v : {"q4tiny-full", "q4tiny-split", "q4tiny-sparse", "q4tiny-wide"}) {
                const result r = check({dir + v + ".gguf"}, {}, false);
                EXPECT(v, r, r.clean());
            }
            const result d = check({dir + "q4tiny-dense.gguf"}, {}, false);
            EXPECT("q4tiny-dense", d, d.rc == qc::k_mismatch && d.lines("refused ") == 1 && d.lines() == 2);
            std::printf("test_check_file: tiny fixtures checked (4 clean, the dense one refused)\n");
            tiny_broken(dir + "q4tiny-full.gguf", T + "tiny/");
        }
    }

    // 8. the command line
    {
        std::ostringstream o, e;
        CHECK(qc::main_check_file({"--check-file"}, o, e) == qc::k_unreadable);
        CHECK(qc::main_check_file({"--check-file", "--bogus", "x.gguf"}, o, e) == qc::k_unreadable);
        CHECK(qc::main_check_file({"--check-file", "--ple"}, o, e) == qc::k_unreadable);
        std::ostringstream h;
        CHECK(qc::main_check_file({"--check-file", "--help"}, h, e) == qc::k_clean);
        CHECK(h.str().find("exit status: 0 clean") != std::string::npos);
        std::ostringstream c;
        CHECK(qc::main_check_file({"--check-file", "--headers-only", T + "real/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"}, c, e) ==
              qc::k_clean);
        std::ostringstream c2;
        CHECK(qc::main_check_file({"--headers-only", T + "real/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                                   "--check-file", "--ple", T + "real/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file"},
                                  c2, e) == qc::k_clean);
        CHECK(c2.str().find("an n-gram table (Q5_1) replacing the model's") != std::string::npos);
        std::ostringstream w;
        CHECK(qc::main_check_file({"--check-file", "--manifest", T + "nothing.json", "x.gguf"}, w, e) == qc::k_unreadable);
    }

    // 9. DeepSeek-V4.1 vision/vision.json + vision.bin companion validation in verify_local_model_files
    {
        const fs::path vroot = fs::path(tmp) / "ds4_vision_check";
        const fs::path model_dir = vroot / "UD-IQ1_M";
        const fs::path in_vis_dir = vroot / "vision";
        const fs::path ext_vis_dir = fs::path(tmp) / "ds4_ext_vision";
        std::error_code vec;
        fs::create_directories(model_dir, vec);
        fs::create_directories(in_vis_dir, vec);
        fs::create_directories(ext_vis_dir, vec);

        // Minimal valid model GGUF in UD-IQ1_M/
        const stub base = S.get("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        stub solo = base;
        solo.drop_key("split.no");
        solo.drop_key("split.count");
        solo.drop_key("split.tensors.count");
        const fs::path model_p = model_dir / "ds4-test.gguf";
        write_file(model_p.string(), solo.bytes_of());

        // Minimal valid vision.json + vision.bin
        const int64_t D = 16, I = 32, P = 2, M = 3, O = 24;
        std::vector<uint8_t> vbin;
        std::ostringstream tarr;
        bool first_t = true;
        auto add_vt = [&](const std::string & name, std::initializer_list<int64_t> shape) {
            uint64_t n = 1;
            for (int64_t d : shape) n *= static_cast<uint64_t>(d);
            const uint64_t nb = n * 2u;
            const uint64_t off = vbin.size();
            vbin.resize(static_cast<size_t>(off + nb), 0x11u);
            const size_t pad = (256u - (vbin.size() % 256u)) % 256u;
            vbin.resize(vbin.size() + pad, 0u);
            if (!first_t) tarr << ",";
            first_t = false;
            tarr << "[\"" << name << "\",\"BF16\"," << off << "," << nb << ",[";
            size_t di = 0;
            for (int64_t d : shape) {
                if (di++) tarr << ",";
                tarr << d;
            }
            tarr << "]]";
        };
        add_vt("aligner.w1.bias", {O});
        add_vt("aligner.w1.weight", {O, D * M * M});
        add_vt("aligner.w2.bias", {O});
        add_vt("aligner.w2.weight", {O, O});
        add_vt("vision.blocks.0.norm1.weight", {D});
        add_vt("vision.blocks.0.norm2.weight", {D});
        add_vt("vision.blocks.0.attn.wqkv.weight", {3 * D, D});
        add_vt("vision.blocks.0.attn.wqkv.bias", {3 * D});
        add_vt("vision.blocks.0.attn.wo.weight", {D, D});
        add_vt("vision.blocks.0.attn.wo.bias", {D});
        add_vt("vision.blocks.0.mlp.w1.weight", {2 * I, D});
        add_vt("vision.blocks.0.mlp.w2.weight", {D, I});
        add_vt("vision.norm.weight", {D});
        add_vt("vision.patch_embed.proj.bias", {D});
        add_vt("vision.patch_embed.proj.weight", {D, 3 * P * P});
        add_vt("image_newline", {O});

        const std::string vj_ok =
            "{\"from\":\"test\",\"config\":{"
            "\"vision.num_hidden_layers\":1,\"vision.hidden_size\":16,"
            "\"vision.num_attention_heads\":2,\"vision.intermediate_size\":32,"
            "\"vision.patch_size\":2,\"vision.downsample_ratio\":3,"
            "\"vision.rope_theta\":10000,\"vision.max_image_tokens\":256,"
            "\"image_token_id\":129264},\"tensors\":[" + tarr.str() + "]}";
        const std::string vbin_str(reinterpret_cast<const char *>(vbin.data()), vbin.size());

        // 9a. Valid in-root <pkg>/vision/vision.json + vision.bin
        write_file((in_vis_dir / "vision.json").string(), vj_ok);
        write_file((in_vis_dir / "vision.bin").string(), vbin_str);
        {
            const auto vs = qc::verify_local_model_files(
                model_p.string(), {}, "", "", (in_vis_dir / "vision.json").string(), "ds4", "local", "", false, false);
            CHECK(vs.ok);
        }

        // 9b. Valid external vision/vision.json + vision.bin
        write_file((ext_vis_dir / "vision.json").string(), vj_ok);
        write_file((ext_vis_dir / "vision.bin").string(), vbin_str);
        {
            const auto vs = qc::verify_local_model_files(
                model_p.string(), {}, "", "", (ext_vis_dir / "vision.json").string(), "ds4", "local", "", false, false);
            CHECK(vs.ok);
        }

        // 9c. External arbitrary JSON, malformed JSON, wrong filename, missing vision.bin, OOB offset MUST fail
        {
            const fs::path bad_dir = fs::path(tmp) / "ds4_ext_bad_json";
            fs::create_directories(bad_dir, vec);
            write_file((bad_dir / "vision.bin").string(), vbin_str);
            write_file((bad_dir / "vision.json").string(), "{\"hello\":\"world\"}");
            const auto v1 = qc::verify_local_model_files(
                model_p.string(), {}, "", "", (bad_dir / "vision.json").string(), "ds4", "local", "", false, false);
            CHECK(!v1.ok);

            write_file((bad_dir / "vision.json").string(), "{malformed");
            const auto v2 = qc::verify_local_model_files(
                model_p.string(), {}, "", "", (bad_dir / "vision.json").string(), "ds4", "local", "", false, false);
            CHECK(!v2.ok);

            write_file((bad_dir / "other.json").string(), vj_ok);
            const auto v3 = qc::verify_local_model_files(
                model_p.string(), {}, "", "", (bad_dir / "other.json").string(), "ds4", "local", "", false, false);
            CHECK(!v3.ok);

            // Truncated vision.bin -> OOB offset rejected
            write_file((bad_dir / "vision.json").string(), vj_ok);
            write_file((bad_dir / "vision.bin").string(), vbin_str.substr(0, 64));
            const auto v4 = qc::verify_local_model_files(
                model_p.string(), {}, "", "", (bad_dir / "vision.json").string(), "ds4", "local", "", false, false);
            CHECK(!v4.ok);

            // Missing sibling vision.bin -> rejected
            fs::remove(bad_dir / "vision.bin", vec);
            const auto v5 = qc::verify_local_model_files(
                model_p.string(), {}, "", "", (bad_dir / "vision.json").string(), "ds4", "local", "", false, false);
            CHECK(!v5.ok);
        }
        std::printf("test_check_file: ds4 vision.json companion checks passed\n");
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    if (g_fail) {
        std::fprintf(stderr, "test_check_file: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_check_file: all checks passed\n");
    return 0;
}
