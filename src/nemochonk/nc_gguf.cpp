// Project Maya - qwen4moe
//
// GGUF reader: see nc_gguf.h.

#include "nc_gguf.h"
#include "nc_fitq.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <system_error>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nc {

namespace {

std::string fmt(const char * f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// ggml type layouts (block elements, block bytes), indexed by type id. Removed ids are left empty.
const type_info k_types[T_COUNT] = {
    /*  0 */ {"f32", 1, 4},        /*  1 */ {"f16", 1, 2},
    /*  2 */ {"nc_0", 32, 18},     /*  3 */ {"nc_1", 32, 20},
    /*  4 */ {nullptr, 0, 0},      /*  5 */ {nullptr, 0, 0},
    /*  6 */ {"q5_0", 32, 22},     /*  7 */ {"q5_1", 32, 24},
    /*  8 */ {"q8_0", 32, 34},     /*  9 */ {"q8_1", 32, 36},
    /* 10 */ {"q2_K", 256, 84},    /* 11 */ {"q3_K", 256, 110},
    /* 12 */ {"nc_K", 256, 144},   /* 13 */ {"q5_K", 256, 176},
    /* 14 */ {"q6_K", 256, 210},   /* 15 */ {"q8_K", 256, 292},
    /* 16 */ {"iq2_xxs", 256, 66}, /* 17 */ {"iq2_xs", 256, 74},
    /* 18 */ {"iq3_xxs", 256, 98}, /* 19 */ {"iq1_s", 256, 50},
    /* 20 */ {"inc_nl", 32, 18},   /* 21 */ {"iq3_s", 256, 110},
    /* 22 */ {"iq2_s", 256, 82},   /* 23 */ {"inc_xs", 256, 136},
    /* 24 */ {"i8", 1, 1},         /* 25 */ {"i16", 1, 2},
    /* 26 */ {"i32", 1, 4},        /* 27 */ {"i64", 1, 8},
    /* 28 */ {"f64", 1, 8},        /* 29 */ {"iq1_m", 256, 56},
    /* 30 */ {"bf16", 1, 2},       /* 31 */ {nullptr, 0, 0},
    /* 32 */ {nullptr, 0, 0},      /* 33 */ {nullptr, 0, 0},
    /* 34 */ {"tq1_0", 256, 54},   /* 35 */ {"tq2_0", 256, 66},
    /* 36 */ {nullptr, 0, 0},      /* 37 */ {nullptr, 0, 0},
    /* 38 */ {nullptr, 0, 0},      /* 39 */ {"mxfp4", 32, 17},
    /* 40 */ {"nvfp4", 64, 36},    /* 41 */ {"q1_0", 128, 18},
    /* 42 */ {"q2_0", 64, 18},     /* 43 */ {"f8_e4m3", 1, 1},
};

constexpr uint32_t k_magic        = 0x46554747u;  // "GGUF" read as a little-endian u32
constexpr uint64_t k_max_kv       = 1u << 20;
constexpr uint64_t k_max_tensors  = 1u << 20;
constexpr uint64_t k_max_str      = 1u << 30;
constexpr uint32_t k_max_dims     = 4;

size_t gv_size(gv t) {
    switch (t) {
        case gv::u8: case gv::i8: case gv::boolean: return 1;
        case gv::u16: case gv::i16: return 2;
        case gv::u32: case gv::i32: case gv::f32: return 4;
        case gv::u64: case gv::i64: case gv::f64: return 8;
        default: return 0;
    }
}

bool gv_is_int(gv t) {
    switch (t) {
        case gv::u8: case gv::i8: case gv::u16: case gv::i16: case gv::u32: case gv::i32: case gv::u64: case gv::i64:
        case gv::boolean:
            return true;
        default:
            return false;
    }
}

bool gv_is_signed(gv t) { return t == gv::i8 || t == gv::i16 || t == gv::i32 || t == gv::i64; }

// Bounds-checked little-endian cursor over a mapped file.
class cursor {
public:
    cursor(const uint8_t * base, uint64_t size, const std::string & path) : base_(base), size_(size), path_(path) {}

    uint64_t pos() const { return pos_; }

    void need(uint64_t n, const char * what) const {
        if (n > size_ || pos_ > size_ - n) {
            throw error(fmt("%s: truncated GGUF file (reading %s at byte %" PRIu64 ")", path_.c_str(), what, pos_));
        }
    }

    template <typename T> T rd(const char * what) {
        need(sizeof(T), what);
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string str(const char * what) {
        const uint64_t n = rd<uint64_t>(what);
        if (n > k_max_str) {
            throw error(fmt("%s: implausible string length %" PRIu64 " (%s)", path_.c_str(), n, what));
        }
        need(n, what);
        std::string s(reinterpret_cast<const char *>(base_ + pos_), (size_t) n);
        pos_ += n;
        return s;
    }

    const uint8_t * take(uint64_t n, const char * what) {
        need(n, what);
        const uint8_t * p = base_ + pos_;
        pos_ += n;
        return p;
    }

private:
    const uint8_t *     base_;
    uint64_t            size_;
    uint64_t            pos_ = 0;
    const std::string & path_;
};

// Reads one integer element of type t from p.
bool read_int(gv t, const uint8_t * p, int64_t & sv, uint64_t & uv, bool & neg) {
    neg = false;
    switch (t) {
        case gv::u8:      { uint8_t v;  std::memcpy(&v, p, 1); uv = v; break; }
        case gv::boolean: { uint8_t v;  std::memcpy(&v, p, 1); uv = v ? 1 : 0; break; }
        case gv::u16:     { uint16_t v; std::memcpy(&v, p, 2); uv = v; break; }
        case gv::u32:     { uint32_t v; std::memcpy(&v, p, 4); uv = v; break; }
        case gv::u64:     { uint64_t v; std::memcpy(&v, p, 8); uv = v; break; }
        case gv::i8:      { int8_t v;   std::memcpy(&v, p, 1); sv = v; break; }
        case gv::i16:     { int16_t v;  std::memcpy(&v, p, 2); sv = v; break; }
        case gv::i32:     { int32_t v;  std::memcpy(&v, p, 4); sv = v; break; }
        case gv::i64:     { int64_t v;  std::memcpy(&v, p, 8); sv = v; break; }
        default: return false;
    }
    if (gv_is_signed(t)) {
        neg = sv < 0;
        uv  = neg ? 0 : (uint64_t) sv;
    } else {
        sv = uv > (uint64_t) std::numeric_limits<int64_t>::max() ? std::numeric_limits<int64_t>::max() : (int64_t) uv;
    }
    return true;
}

template <typename T> bool fits(bool neg, int64_t sv, uint64_t uv) {
    if (std::numeric_limits<T>::is_signed) {
        if (neg) {
            return sv >= (int64_t) std::numeric_limits<T>::min();
        }
        return uv <= (uint64_t) std::numeric_limits<T>::max();
    }
    return !neg && uv <= (uint64_t) std::numeric_limits<T>::max();
}

template <typename T> T int_as(const gguf_kv & kv, const std::string & key) {
    int64_t  sv  = 0;
    uint64_t uv  = 0;
    bool     neg = false;
    if (gv_is_signed(kv.type)) {
        sv  = kv.i;
        neg = sv < 0;
        uv  = neg ? 0 : (uint64_t) sv;
    } else if (gv_is_int(kv.type)) {
        uv = kv.u;
        sv = uv > (uint64_t) std::numeric_limits<int64_t>::max() ? std::numeric_limits<int64_t>::max() : (int64_t) uv;
    } else {
        throw error(fmt("GGUF key %s has type %s, expected an integer", key.c_str(), gv_name(kv.type)));
    }
    if (!fits<T>(neg, sv, uv)) {
        throw error(fmt("GGUF key %s: value out of range", key.c_str()));
    }
    return neg ? (T) sv : (T) uv;
}

template <typename T> void int_arr_as(const gguf_kv & kv, const std::string & key, std::vector<T> & out) {
    if (kv.type != gv::arr || !gv_is_int(kv.arr_type)) {
        throw error(fmt("GGUF key %s is not an integer array", key.c_str()));
    }
    const size_t es = gv_size(kv.arr_type);
    out.resize((size_t) kv.n);
    for (uint64_t i = 0; i < kv.n; ++i) {
        int64_t  sv  = 0;
        uint64_t uv  = 0;
        bool     neg = false;
        read_int(kv.arr_type, kv.raw.data() + i * es, sv, uv, neg);
        if (!fits<T>(neg, sv, uv)) {
            throw error(fmt("GGUF key %s: element %" PRIu64 " out of range", key.c_str(), i));
        }
        out[(size_t) i] = neg ? (T) sv : (T) uv;
    }
}

}  // namespace

const char * gv_name(gv t) {
    switch (t) {
        case gv::u8: return "u8";
        case gv::i8: return "i8";
        case gv::u16: return "u16";
        case gv::i16: return "i16";
        case gv::u32: return "u32";
        case gv::i32: return "i32";
        case gv::f32: return "f32";
        case gv::boolean: return "bool";
        case gv::str: return "str";
        case gv::arr: return "arr";
        case gv::u64: return "u64";
        case gv::i64: return "i64";
        case gv::f64: return "f64";
    }
    return "?";
}

const type_info * get_type_info(uint32_t type) {
    if (type >= T_COUNT || k_types[type].name == nullptr) {
        return nullptr;
    }
    return &k_types[type];
}

const char * type_name(uint32_t type) {
    if (type == T_FITQ) {
        return "fitq";
    }
    if (type == T_FITQ_TABLE) {
        return "fitq_table";
    }
    if (type == T_I8G128) {
        return "i8g128";
    }
    const type_info * ti = get_type_info(type);
    return ti ? ti->name : "unknown";
}

uint64_t row_bytes(uint32_t type, int64_t ne0) {
    if (type == T_I8G128) {
        if (ne0 < 0 || (ne0 % 128) != 0) {
            throw error(fmt("a row of %" PRId64 " elements is not a multiple of 128 for i8g128", ne0));
        }
        return nc_i8g128_row_bytes(ne0);
    }
    const type_info * ti = get_type_info(type);
    if (!ti) {
        throw error(fmt("unknown tensor type %u", type));
    }
    if (ne0 < 0 || ne0 % ti->block != 0) {
        throw error(fmt("a row of %" PRId64 " elements is not a whole number of %s blocks", ne0, ti->name));
    }
    return (uint64_t) (ne0 / ti->block) * (uint64_t) ti->bytes;
}

std::string gguf_tensor::shape_str() const {
    std::ostringstream o;
    o << "[";
    for (uint32_t d = 0; d < std::max<uint32_t>(n_dims, 1); ++d) {
        o << (d ? ", " : "") << ne[d];
    }
    o << "]";
    return o.str();
}

// ---------------------------------------------------------------------------------------------------------------
// file mapping

#ifdef _WIN32
// a UTF-8 path as UTF-16 for the wide Win32 calls; empty when it does not convert
static std::wstring widen(const std::string & path) {
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) {
        return std::wstring();
    }
    std::wstring w((size_t) wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wn);
    w.resize((size_t) wn - 1);  // drop the terminator the count includes
    return w;
}

// UTF-16 to UTF-8; empty when it does not convert
static std::string narrow(const wchar_t * w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) {
        return std::string();
    }
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    s.resize((size_t) n - 1);
    return s;
}

// a Win32 error code in words, as strerror gives a POSIX one: the common ones in fixed words, others as the system
// says them, with the code
static std::string win_error(unsigned long e) {
    std::string what;
    switch (e) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND: what = "no such file or directory"; break;
        case ERROR_ACCESS_DENIED: what = "access denied"; break;
        case ERROR_SHARING_VIOLATION: what = "the file is in use by another program"; break;
        default: {
            wchar_t * buf = nullptr;
            const DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                               FORMAT_MESSAGE_IGNORE_INSERTS,
                                           nullptr, (DWORD) e, 0, (LPWSTR) &buf, 0, nullptr);
            if (n > 0 && buf) {
                what = narrow(buf);
                while (!what.empty() && (what.back() == '\n' || what.back() == '\r' || what.back() == ' ' ||
                                         what.back() == '.')) {
                    what.pop_back();
                }
            }
            if (buf) {
                LocalFree(buf);
            }
            break;
        }
    }
    return (what.empty() ? std::string("error") : what) + fmt(" (Windows error %lu)", e);
}
#endif

class mapped_file {
public:
    explicit mapped_file(const std::string & path) : path_(path) {
#ifdef _WIN32
        const std::wstring wpath = widen(path);
        if (wpath.empty()) {
            throw error("cannot convert the path to UTF-16: " + path);
        }
        // CreateFileW refuses a directory with "access denied": say what it is instead
        const DWORD attr = GetFileAttributesW(wpath.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
            throw error(path + " is a directory, not a GGUF file");
        }
        file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            const DWORD e = GetLastError();
            file_ = nullptr;
            throw error("cannot open " + path + ": " + win_error(e));
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(file_, &sz)) {
            const DWORD e = GetLastError();
            close();
            throw error("cannot read the size of " + path + ": " + win_error(e));
        }
        size_ = (uint64_t) sz.QuadPart;
        if (size_ == 0) {
            close();
            throw error(path + " is empty");
        }
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            const DWORD e = GetLastError();
            close();
            throw error("cannot map " + path + ": " + win_error(e));
        }
        addr_ = (uint8_t *) MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
        if (!addr_) {
            const DWORD e = GetLastError();
            close();
            throw error("cannot map a view of " + path + ": " + win_error(e));
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            throw error("cannot open " + path + ": " + std::strerror(errno));
        }
        struct stat st;
        if (fstat(fd_, &st) != 0) {
            const std::string e = std::strerror(errno);
            close();
            throw error("cannot stat " + path + ": " + e);
        }
        if (S_ISDIR(st.st_mode)) {
            close();
            throw error(path + " is a directory, not a GGUF file");
        }
        if (!S_ISREG(st.st_mode) || st.st_size < 0) {
            close();
            throw error(path + " is not a regular file");
        }
        size_ = (uint64_t) st.st_size;
        if (size_ == 0) {
            close();
            throw error(path + " is empty");
        }
        void * a = mmap(nullptr, (size_t) size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (a == MAP_FAILED) {
            const std::string e = std::strerror(errno);
            close();
            throw error("cannot map " + path + ": " + e);
        }
        addr_ = (uint8_t *) a;
        // Release the file descriptor now that the mapping holds the kernel reference (prevents ulimit -n exhaustion on split models).
        ::close(fd_);
        fd_ = -1;
#endif
    }

    ~mapped_file() { close(); }

    // munmap in pieces of `piece` bytes (the mapping start is page-aligned and `piece` a page multiple, so each
    // piece starts on a page; the last one's length is rounded up by the kernel), then close as usual
    void unmap_in_pieces(uint64_t piece) {
#ifndef _WIN32
        if (addr_ && piece > 0) {
            for (uint64_t o = 0; o < size_; o += piece) {
                munmap(addr_ + o, (size_t) std::min<uint64_t>(piece, size_ - o));
            }
            addr_ = nullptr;
        }
#endif
        close();
    }

    mapped_file(const mapped_file &) = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    const uint8_t *     data() const { return addr_; }
    uint64_t            size() const { return size_; }
    const std::string & path() const { return path_; }

private:
    void close() {
#ifdef _WIN32
        if (addr_) {
            UnmapViewOfFile(addr_);
            addr_ = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (file_) {
            CloseHandle(file_);
            file_ = nullptr;
        }
#else
        if (addr_) {
            munmap(addr_, (size_t) size_);
            addr_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    std::string path_;
#ifdef _WIN32
    HANDLE file_    = nullptr;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
    uint8_t * addr_ = nullptr;
    uint64_t  size_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------
// parsing

const char * const k_ple_table_tensor = "per_layer_token_embd.weight";

namespace {

// one GGUF file, parsed: its metadata and its tensor directory, the tensors pointing into its mapping
struct parsed_file {
    std::unique_ptr<mapped_file> mf;
    std::string                  path;
    uint32_t                     version = 0;
    std::vector<gguf_kv>         kvs;
    std::vector<gguf_tensor>     tensors;

    const gguf_kv * kv(const std::string & key) const {
        for (const gguf_kv & k : kvs) {
            if (k.key == key) {
                return &k;
            }
        }
        return nullptr;
    }
    // a PLE table file (convert_hf_to_gguf.py --ple-only): one tensor, the per-layer token embedding table
    bool is_ple_only() const { return tensors.size() == 1 && tensors[0].name == k_ple_table_tensor; }
    bool has_split_keys() const { return kv("split.no") || kv("split.count") || kv("split.tensors.count"); }
};

parsed_file parse_file(const std::string & path) {
    parsed_file pf;
    pf.path = path;
    pf.mf   = std::make_unique<mapped_file>(path);
    const mapped_file & mf = *pf.mf;

    cursor c(mf.data(), mf.size(), path);
    const uint32_t magic = c.rd<uint32_t>("magic");
    if (magic != k_magic) {
        throw error(path + " is not a GGUF file (bad magic)");
    }
    const uint32_t version = c.rd<uint32_t>("version");
    if (version == 1) {
        throw error(path + " is GGUF version 1, which is no longer supported: convert it again");
    }
    if (version != 2 && version != 3) {
        // a big-endian file reads as a huge version number
        throw error(path + fmt(" has GGUF version %u (supported: 2 and 3; big-endian files are not supported)", version));
    }
    pf.version = version;
    const uint64_t n_tensors = c.rd<uint64_t>("tensor count");
    const uint64_t n_kv      = c.rd<uint64_t>("key count");
    if (n_tensors > k_max_tensors || n_kv > k_max_kv) {
        throw error(path + fmt(": implausible counts (%" PRIu64 " tensors, %" PRIu64 " keys)", n_tensors, n_kv));
    }

    uint32_t alignment = 32;
    std::unordered_map<std::string, size_t> seen;
    pf.kvs.reserve((size_t) n_kv);
    for (uint64_t k = 0; k < n_kv; ++k) {
        gguf_kv kv;
        kv.key  = c.str("key name");
        kv.type = (gv) c.rd<uint32_t>("value type");
        switch (kv.type) {
            case gv::u8:      kv.u = c.rd<uint8_t>("u8"); break;
            case gv::boolean: kv.u = c.rd<uint8_t>("bool") ? 1 : 0; break;
            case gv::u16:     kv.u = c.rd<uint16_t>("u16"); break;
            case gv::u32:     kv.u = c.rd<uint32_t>("u32"); break;
            case gv::u64:     kv.u = c.rd<uint64_t>("u64"); break;
            case gv::i8:      kv.i = c.rd<int8_t>("i8"); break;
            case gv::i16:     kv.i = c.rd<int16_t>("i16"); break;
            case gv::i32:     kv.i = c.rd<int32_t>("i32"); break;
            case gv::i64:     kv.i = c.rd<int64_t>("i64"); break;
            case gv::f32:     kv.f = c.rd<float>("f32"); break;
            case gv::f64:     kv.f = c.rd<double>("f64"); break;
            case gv::str:     kv.s = c.str("string value"); break;
            case gv::arr: {
                kv.arr_type = (gv) c.rd<uint32_t>("array type");
                kv.n        = c.rd<uint64_t>("array length");
                if (kv.arr_type == gv::str) {
                    const uint64_t rem = mf.size() >= c.pos() ? mf.size() - c.pos() : 0;
                    if (kv.n > rem / sizeof(uint64_t)) {
                        throw error(path + ": implausible array length for key " + kv.key);
                    }
                    kv.strs.reserve((size_t) kv.n);
                    for (uint64_t i = 0; i < kv.n; ++i) {
                        kv.strs.push_back(c.str("array string"));
                    }
                } else if (kv.arr_type == gv::arr) {
                    throw error(path + ": nested arrays are not supported (key " + kv.key + ")");
                } else {
                    const size_t es = gv_size(kv.arr_type);
                    if (es == 0) {
                        throw error(path + fmt(": unknown array element type %u (key %s)", (unsigned) kv.arr_type,
                                               kv.key.c_str()));
                    }
                    if (kv.n > (mf.size() / es)) {
                        throw error(path + ": implausible array length for key " + kv.key);
                    }
                    const uint8_t * p = c.take(kv.n * es, "array data");
                    kv.raw.assign(p, p + kv.n * es);
                }
                break;
            }
            default:
                throw error(path + fmt(": unknown value type %u (key %s)", (unsigned) kv.type, kv.key.c_str()));
        }
        if (kv.key == "general.alignment") {
            const uint32_t a = int_as<uint32_t>(kv, kv.key);
            if (a == 0 || (a & (a - 1)) != 0) {
                throw error(path + fmt(": general.alignment %u is not a power of two", a));
            }
            alignment = a;
        }
        if (!seen.emplace(kv.key, pf.kvs.size()).second) {
            throw error(path + ": duplicate key " + kv.key);
        }
        pf.kvs.push_back(std::move(kv));
    }

    seen.clear();
    pf.tensors.reserve((size_t) n_tensors);
    for (uint64_t t = 0; t < n_tensors; ++t) {
        gguf_tensor ti;
        ti.name   = c.str("tensor name");
        ti.n_dims = c.rd<uint32_t>("tensor dims");
        if (ti.n_dims == 0 || ti.n_dims > k_max_dims) {
            throw error(path + fmt(": tensor %s has %u dimensions", ti.name.c_str(), ti.n_dims));
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            const int64_t ne = c.rd<int64_t>("tensor shape");
            if (ne < 0) {
                throw error(path + ": tensor " + ti.name + " has a negative dimension");
            }
            ti.ne[d] = ne;
        }
        ti.type   = c.rd<uint32_t>("tensor type");
        ti.offset = c.rd<uint64_t>("tensor offset");
        if (!get_type_info(ti.type)) {
            throw error(path + fmt(": tensor %s has unknown type %u (a newer llama.cpp format?)", ti.name.c_str(),
                                   ti.type));
        }
        // overflow-safe element count and byte size
        uint64_t n = 1;
        for (int d = 0; d < 4; ++d) {
            if (ti.ne[d] != 0 && n > std::numeric_limits<uint64_t>::max() / (uint64_t) ti.ne[d]) {
                throw error(path + ": tensor " + ti.name + " is too large");
            }
            n *= (uint64_t) ti.ne[d];
        }
        uint64_t rows = 1;
        for (int d = 1; d < 4; ++d) {
            if (ti.ne[d] != 0 && rows > std::numeric_limits<uint64_t>::max() / (uint64_t) ti.ne[d]) {
                throw error(path + ": tensor " + ti.name + " is too large");
            }
            rows *= (uint64_t) ti.ne[d];
        }
        const uint64_t rb = row_bytes(ti.type, ti.ne[0]);
        if (rows != 0 && rb > std::numeric_limits<uint64_t>::max() / rows) {
            throw error(path + ": tensor " + ti.name + " byte size overflows");
        }
        ti.nbytes = rb * rows;
        if (!seen.emplace(ti.name, (size_t) t).second) {
            throw error(path + ": duplicate tensor " + ti.name);
        }
        pf.tensors.push_back(std::move(ti));
    }

    // the data section starts at the next multiple of the alignment
    if (c.pos() > std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
        throw error(path + ": truncated before the tensor data");
    }
    const uint64_t data_off = (c.pos() + alignment - 1) / alignment * alignment;
    if (data_off > mf.size()) {
        throw error(path + ": truncated before the tensor data");
    }
    const uint64_t data_size = mf.size() - data_off;
    for (gguf_tensor & ti : pf.tensors) {
        if (ti.offset % alignment != 0) {
            throw error(path + ": tensor " + ti.name + " is not aligned");
        }
        if (ti.offset > data_size || ti.nbytes > data_size - ti.offset) {
            throw error(path + ": tensor " + ti.name + " runs past the end of the file (truncated download?)");
        }
        ti.file_offset = data_off + ti.offset;
        ti.data        = mf.data() + data_off + ti.offset;
    }
    return pf;
}

std::string file_name(const std::string & path) {
    const size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

bool ends_with(const std::string & s, const std::string & tail) {
    return s.size() > tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// llama.cpp takes a numbered part it cannot open (ggml_fopen fails) as one that held only the PLE table
bool can_open(const std::string & path) {
#ifdef _WIN32
    const std::wstring w = widen(path);
    if (w.empty()) {
        return false;
    }
    HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    CloseHandle(h);
    return true;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    ::close(fd);
    return true;
#endif
}

}  // namespace

gguf_model_file::gguf_model_file()  = default;
gguf_model_file::~gguf_model_file() = default;

std::unique_ptr<gguf_model_file> gguf_model_file::open_fitq(const std::string &) {
    throw error("FITQ checkpoints are not supported by this engine");
}

std::unique_ptr<gguf_model_file> gguf_model_file::open(const std::string & path) {
    return open(std::vector<std::string>{path});
}

std::unique_ptr<gguf_model_file> gguf_model_file::open_file(const std::string & path) {
    {
        std::string fp, dp;
        if (fitq_resolve_path(path, fp, dp)) {
            return open_fitq(path);
        }
    }
    std::unique_ptr<gguf_model_file> f(new gguf_model_file());
    parsed_file pf = parse_file(path);
    f->path_    = path;
    f->version_ = pf.version;
    for (gguf_kv & kv : pf.kvs) {
        f->kv_index_[kv.key] = f->kvs_.size();
        f->kvs_.push_back(std::move(kv));
    }
    f->file_bytes_ = pf.mf->size();
    f->parts_.push_back(std::move(pf.mf));
    f->part_paths_.push_back(path);
    for (gguf_tensor & t : pf.tensors) {
        f->tensor_index_[t.name] = f->tensors_.size();
        f->data_bytes_ += t.nbytes;
        f->tensors_.push_back(std::move(t));
    }
    return f;
}

// Specification: src/llama-model-loader.cpp, the llama_model_loader constructor (the file set rules; SPEC.md 1.6).
std::unique_ptr<gguf_model_file> gguf_model_file::open(const std::vector<std::string> & given) {
    // the same path twice counts once, as common_params::get_paths() lists them
    std::vector<std::string> paths;
    for (const std::string & p : given) {
        if (p.empty()) {
            throw error("an empty model file path was given");
        }
        if (std::find(paths.begin(), paths.end(), p) == paths.end()) {
            paths.push_back(p);
        }
    }
    if (paths.empty()) {
        throw error("no model file was given");
    }
    if (paths.size() > 65535) {
        throw error("too many model files");
    }
    {
        std::string fp, dp;
        if (fitq_resolve_path(paths[0], fp, dp)) {
            if (paths.size() > 1) {
                throw error(paths[0] + ": FITQ checkpoints are self-contained and do not take extra shard files");
            }
            return open_fitq(paths[0]);
        }
    }

    std::unique_ptr<gguf_model_file> f(new gguf_model_file());
    gguf_model_file & m = *f;

    // adds one file's tensors; an override may only replace a tensor of the model's own numbered parts
    auto add = [&m](parsed_file & pf, bool allow_override, size_t n_backbone_files) {
        const uint32_t idx = (uint32_t) m.parts_.size();
        m.file_bytes_ += pf.mf->size();
        m.parts_.push_back(std::move(pf.mf));
        m.part_paths_.push_back(pf.path);
        for (gguf_tensor & t : pf.tensors) {
            t.part = idx;
            auto it = m.tensor_index_.find(t.name);
            if (it != m.tensor_index_.end()) {
                gguf_tensor & old = m.tensors_[it->second];
                if (!allow_override || old.part >= n_backbone_files) {
                    throw error("invalid model: tensor " + t.name + " is in both " + m.part_paths_[old.part] +
                                " and " + pf.path);
                }
                m.notes_.push_back("tensor " + t.name + " of " + m.part_paths_[old.part] + " replaced by the one in " +
                                   pf.path);
                m.data_bytes_ = m.data_bytes_ - old.nbytes + t.nbytes;
                old           = std::move(t);
                continue;
            }
            m.tensor_index_[t.name] = m.tensors_.size();
            m.data_bytes_ += t.nbytes;
            m.tensors_.push_back(std::move(t));
        }
    };

    // the first file: the metadata of the model
    const std::string fname = paths[0];
    parsed_file first = parse_file(fname);
    m.path_    = fname;
    m.version_ = first.version;
    for (gguf_kv & kv : first.kvs) {
        m.kv_index_[kv.key] = m.kvs_.size();
        m.kvs_.push_back(std::move(kv));
    }
    first.kvs.clear();
    const uint64_t n_first_tensors = first.tensors.size();
    add(first, false, 1);

    // the numbered parts ("backbone") and the extra files
    uint32_t n_split = 0;
    if (const gguf_kv * kv = m.kv("split.count")) {
        if (kv->type != gv::u16) {
            throw error(fname + ": split.count has type " + gv_name(kv->type) + ", expected u16");
        }
        n_split = (uint32_t) kv->u;
    }
    size_t                   n_backbone = 1;
    std::vector<std::string> list       = paths;
    if (n_split > 1) {
        const gguf_kv * kno = m.kv("split.no");
        if (!kno) {
            throw error(fname + fmt(" says it is split in %u parts, but has no split.no key", n_split));
        }
        if (kno->type != gv::u16) {
            throw error(fname + ": split.no has type " + gv_name(kno->type) + ", expected u16");
        }
        const uint32_t idx = (uint32_t) kno->u;
        if (idx != 0) {
            throw error(fname + fmt(" is part %u of %u of a split model: load the model from part 1", idx + 1,
                                    n_split));
        }
        const std::string tail = fmt("-%05u-of-%05u.gguf", 1u, n_split);
        if (ends_with(fname, tail)) {
            const std::string        prefix = fname.substr(0, fname.size() - tail.size());
            std::vector<std::string> backbone, extras;
            for (uint32_t i = 0; i < n_split; ++i) {
                backbone.push_back(prefix + fmt("-%05u-of-%05u.gguf", i + 1, n_split));
            }
            for (const std::string & p : paths) {
                auto it = std::find_if(backbone.begin(), backbone.end(),
                                       [&](const std::string & b) { return file_name(b) == file_name(p); });
                if (it != backbone.end()) {
                    *it = p;  // a given path wins: the parts may be in different directories
                } else {
                    extras.push_back(p);
                }
            }
            list = backbone;
            list.insert(list.end(), extras.begin(), extras.end());
        } else if (paths.size() != n_split) {
            throw error(fname + fmt(" is part 1 of %u, but its name does not end in %s, so its other parts cannot "
                                    "be found by name: give all %u parts, in order (%zu given)",
                                    n_split, tail.c_str(), n_split, paths.size()));
        }
        n_backbone = n_split;
    }
    const bool has_extras = list.size() > n_backbone;

    // the extra files first: a PLE table among them allows a numbered part to be missing
    std::vector<parsed_file> extra_files;
    bool                     ple_given = false;
    for (size_t i = n_backbone; i < list.size(); ++i) {
        extra_files.push_back(parse_file(list[i]));
        ple_given = ple_given || extra_files.back().is_ple_only();
    }

    // a part that cannot be opened may only stand for the table if no part that was read holds it
    auto holds_table = [](const parsed_file & pf) {
        for (const gguf_tensor & t : pf.tensors) {
            if (t.name == k_ple_table_tensor) {
                return true;
            }
        }
        return false;
    };
    bool                     backbone_has_table = m.tensor_index_.count(k_ple_table_tensor) > 0;
    std::vector<std::string> missing;
    size_t                   n_skipped          = 0;
    size_t                   n_backbone_files   = 1;
    uint64_t                 n_backbone_tensors = n_first_tensors;
    for (size_t i = 1; i < list.size(); ++i) {
        const std::string & p = list[i];
        if (i < n_backbone) {
            if (ple_given && !can_open(p)) {
                m.notes_.push_back("part " + p + " cannot be opened: taken to have held only the PLE table, which is "
                                   "given separately");
                missing.push_back(p);
                ++n_skipped;
                continue;
            }
            parsed_file     pf  = parse_file(p);
            const gguf_kv * kno = pf.kv("split.no");
            if (!kno) {
                throw error(p + ": a part of a split model must have the key split.no");
            }
            if (kno->type != gv::u16) {
                throw error(p + ": split.no has type " + gv_name(kno->type) + ", expected u16");
            }
            if (kno->u != i) {
                throw error(p + fmt(" says it is part %u, expected part %zu", (unsigned) kno->u + 1, i + 1));
            }
            if (ple_given && pf.is_ple_only()) {
                m.notes_.push_back("part " + p + " skipped: it holds only the PLE table, which is given separately");
                ++n_skipped;
                continue;
            }
            backbone_has_table = backbone_has_table || holds_table(pf);
            n_backbone_tensors += pf.tensors.size();
            add(pf, false, n_backbone_files);
            n_backbone_files = m.parts_.size();
        } else {
            parsed_file & pf  = extra_files[i - n_backbone];
            const bool    ple = pf.is_ple_only();
            m.notes_.push_back(std::string(ple ? "PLE table file " : "extra file ") + p +
                               (pf.has_split_keys() ? " (its split numbering is ignored)" : ""));
            add(pf, ple, n_backbone_files);
        }
    }
    m.n_skipped_ = n_skipped;

    if (!missing.empty() && backbone_has_table) {
        // the table is already in a part that was read, so the missing part held something else
        parse_file(missing[0]);  // throws "cannot open <part>: ..."
        throw error("cannot open " + missing[0]);
    }
    if (n_skipped > 0) {
        // the separate table can stand in for one tensor of the numbered set only
        const gguf_kv * kd = m.kv("split.tensors.count");
        if (!kd) {
            throw error(fname + ": a split model without split.tensors.count cannot be checked for a skipped part");
        }
        const uint64_t declared = int_as<uint64_t>(*kd, "split.tensors.count");
        if (n_skipped != 1 || n_backbone_tensors + 1 != declared) {
            throw error(fmt("incomplete model: %zu part(s) of %s skipped, %" PRIu64 " of its %" PRIu64
                            " tensors found in the other parts (only one part may be missing, and it may hold "
                            "nothing but the PLE table)",
                            n_skipped, fname.c_str(), n_backbone_tensors, declared));
        }
    }
    if (n_split > 1 || has_extras) {
        uint64_t declared = n_first_tensors;
        if (const gguf_kv * kd = m.kv("split.tensors.count")) {
            declared = int_as<uint64_t>(*kd, "split.tensors.count");
        } else if (n_split > 1 && !has_extras) {
            throw error(fname + ": a split model must have the key split.tensors.count");
        }
        if (declared != m.tensors_.size()) {
            if (n_split > 1 && !has_extras) {
                throw error(fmt("%s: the split model lists %" PRIu64 " tensors, its parts hold %zu (corrupted model)",
                                fname.c_str(), declared, m.tensors_.size()));
            }
            m.notes_.push_back(fmt("%zu tensors in use, %s declares %" PRIu64, m.tensors_.size(), fname.c_str(),
                                   declared));
        }
    }
    return f;
}

const uint8_t * gguf_model_file::part_data(size_t i) const {
    return (i < parts_.size() && parts_[i]) ? parts_[i]->data() : nullptr;
}

uint64_t gguf_model_file::part_size(size_t i) const {
    return (i < parts_.size() && parts_[i]) ? parts_[i]->size() : 0;
}

bool gguf_model_file::is_mapped() const {
    for (const auto & p : parts_) {
        if (p && p->data() != nullptr) {
            return true;
        }
    }
    return false;
}

void gguf_model_file::unmap_files() {
    parts_.clear();
    for (gguf_tensor & t : tensors_) {
        t.data = nullptr;
    }
}

std::thread gguf_model_file::unmap_files_background(const std::vector<gguf_model_file *> & files, uint64_t piece,
                                                    std::function<void()> done) {
    std::vector<std::unique_ptr<mapped_file>> parts;
    for (gguf_model_file * f : files) {
        if (!f) { continue; }
        for (auto & p : f->parts_) {
            if (p) { parts.push_back(std::move(p)); }
        }
        f->parts_.clear();
        for (gguf_tensor & t : f->tensors_) {
            t.data = nullptr;
        }
    }
    piece = std::max<uint64_t>(UINT64_C(1) << 20, piece & ~(uint64_t) 0xFFFFF);   // a whole MiB, so a page multiple
#ifdef _WIN32
    parts.clear();
    if (done) { done(); }
    return {};
#else
    struct job {
        std::vector<std::unique_ptr<mapped_file>> parts;
        uint64_t                                  piece;
        std::function<void()>                     done;
        void run() {
            for (auto & p : parts) { p->unmap_in_pieces(piece); }
            parts.clear();
            if (done) { done(); }
        }
    };
    auto j = std::make_shared<job>(job{std::move(parts), piece, std::move(done)});
    try {
        return std::thread([j]() { j->run(); });
    } catch (const std::system_error &) {   // no thread: unmap here, as unmap_files() does
        j->run();
        return {};
    }
#endif
}

const gguf_kv * gguf_model_file::kv(const std::string & key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &kvs_[it->second];
}

const gguf_tensor * gguf_model_file::tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

bool gguf_model_file::get(const std::string & key, uint32_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as<uint32_t>(*k, key);
    return true;
}

bool gguf_model_file::get(const std::string & key, int32_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as<int32_t>(*k, key);
    return true;
}

bool gguf_model_file::get(const std::string & key, uint64_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as<uint64_t>(*k, key);
    return true;
}

bool gguf_model_file::get(const std::string & key, int64_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as<int64_t>(*k, key);
    return true;
}

bool gguf_model_file::get(const std::string & key, float & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type == gv::f32 || k->type == gv::f64) {
        out = (float) k->f;
    } else if (gv_is_int(k->type) && k->type != gv::boolean) {
        out = gv_is_signed(k->type) ? (float) k->i : (float) k->u;
    } else {
        throw error(fmt("GGUF key %s has type %s, expected a number", key.c_str(), gv_name(k->type)));
    }
    return true;
}

bool gguf_model_file::get(const std::string & key, bool & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type == gv::boolean || (gv_is_int(k->type) && !gv_is_signed(k->type))) {
        out = k->u != 0;
    } else if (gv_is_signed(k->type)) {
        out = k->i != 0;
    } else {
        throw error(fmt("GGUF key %s has type %s, expected bool", key.c_str(), gv_name(k->type)));
    }
    return true;
}

bool gguf_model_file::get(const std::string & key, std::string & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type != gv::str) {
        throw error(fmt("GGUF key %s has type %s, expected a string", key.c_str(), gv_name(k->type)));
    }
    out = k->s;
    return true;
}

bool gguf_model_file::arr_len(const std::string & key, uint64_t & n) const {
    const gguf_kv * k = kv(key);
    n = 0;
    if (!k || k->type != gv::arr) return false;
    n = k->n;
    return true;
}

bool gguf_model_file::get_arr(const std::string & key, std::vector<uint32_t> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    int_arr_as<uint32_t>(*k, key, out);
    return true;
}

bool gguf_model_file::get_arr(const std::string & key, std::vector<uint64_t> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    int_arr_as<uint64_t>(*k, key, out);
    return true;
}

bool gguf_model_file::get_arr(const std::string & key, std::vector<int32_t> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    int_arr_as<int32_t>(*k, key, out);
    return true;
}

bool gguf_model_file::get_arr(const std::string & key, std::vector<float> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type != gv::arr || (k->arr_type != gv::f32 && k->arr_type != gv::f64)) {
        throw error(fmt("GGUF key %s is not a float array", key.c_str()));
    }
    out.resize((size_t) k->n);
    for (uint64_t i = 0; i < k->n; ++i) {
        if (k->arr_type == gv::f32) {
            float v;
            std::memcpy(&v, k->raw.data() + i * 4, 4);
            out[(size_t) i] = v;
        } else {
            double v;
            std::memcpy(&v, k->raw.data() + i * 8, 8);
            out[(size_t) i] = (float) v;
        }
    }
    return true;
}

bool gguf_model_file::get_arr(const std::string & key, std::vector<std::string> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type != gv::arr || k->arr_type != gv::str) {
        throw error(fmt("GGUF key %s is not a string array", key.c_str()));
    }
    out = k->strs;
    return true;
}

bool gguf_model_file::get_key_or_arr(const std::string & key, std::vector<uint32_t> & out, size_t n) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type == gv::arr) {
        if (k->n != n) {
            throw error(fmt("GGUF key %s has %" PRIu64 " entries, expected %zu", key.c_str(), k->n, n));
        }
        int_arr_as<uint32_t>(*k, key, out);
        return true;
    }
    out.assign(n, int_as<uint32_t>(*k, key));
    return true;
}

bool gguf_model_file::get_key_or_arr(const std::string & key, std::vector<float> & out, size_t n) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type == gv::arr) {
        if (k->n != n) {
            throw error(fmt("GGUF key %s has %" PRIu64 " entries, expected %zu", key.c_str(), k->n, n));
        }
        return get_arr(key, out);
    }
    float v = 0.0f;
    get(key, v);
    out.assign(n, v);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// directories

std::vector<std::string> list_files(const std::string & dir) {
    std::vector<std::string> out;
    const std::string d = dir.empty() ? std::string(".") : dir;
#ifdef _WIN32
    const std::wstring pattern = widen(d + "\\*");
    if (pattern.empty()) {
        return out;
    }
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return out;
    }
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
            const std::string name = narrow(fd.cFileName);
            if (!name.empty()) {
                out.push_back(name);
            }
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR * dp = opendir(d.c_str());
    if (!dp) {
        return out;
    }
    while (const struct dirent * e = readdir(dp)) {
        const std::string name = e->d_name;
        if (name == "." || name == "..") {
            continue;
        }
        struct stat st;
        if (stat((d + "/" + name).c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            out.push_back(name);
        }
    }
    closedir(dp);
#endif
    std::sort(out.begin(), out.end());
    return out;
}

bool file_exists(const std::string & path) {
#ifdef _WIN32
    const std::wstring w = widen(path);
    if (w.empty()) {
        return false;
    }
    const DWORD a = GetFileAttributesW(w.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
#endif
}

}  // namespace nc
