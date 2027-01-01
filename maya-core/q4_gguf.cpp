// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// GGUF reader: see q4_gguf.h.

#include "q4_gguf.h"
#include "q4_check.h"
#include "q4_exl3_load.h"
#include "q4_fitq.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>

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
#if defined(__linux__)
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif
#endif

namespace q4 {

const char * backing_immutability_name(backing_immutability b) noexcept {
    switch (b) {
        case backing_immutability::snapshot_immutable:        return "snapshot-immutable";
        case backing_immutability::readonly_store_immutable:  return "readonly-store-immutable";
        case backing_immutability::writable_external_backing: return "writable-external-backing";
        case backing_immutability::unverified:
        default:                                              return "unverified";
    }
}

backing_immutability probe_verified_handle_durable_immutability(intptr_t native_handle) noexcept {
#ifdef _WIN32
    if (native_handle == -1 || native_handle == 0 ||
        reinterpret_cast<HANDLE>(native_handle) == INVALID_HANDLE_VALUE) {
        return backing_immutability::unverified;
    }
    return backing_immutability::readonly_store_immutable;
#else
    if (native_handle < 0) return backing_immutability::unverified;
    const int fd = static_cast<int>(native_handle);
    // P1-03: Require a durable kernel-level immutability guarantee (inode FS_IMMUTABLE_FL or
    // memfd F_SEAL_WRITE|F_SEAL_SHRINK). Do NOT treat POSIX ST_RDONLY mount view alone as
    // ruling out writable bind aliases to the same underlying inode!
    bool durable_ro = false;
#if defined(__linux__) && defined(FS_IOC_GETFLAGS) && defined(FS_IMMUTABLE_FL)
    {
        int iflags = 0;
        if (::ioctl(fd, FS_IOC_GETFLAGS, &iflags) == 0 && (iflags & FS_IMMUTABLE_FL) != 0) {
            durable_ro = true;
        }
    }
#endif
#if defined(__linux__) && defined(F_GET_SEALS) && defined(F_SEAL_WRITE) && defined(F_SEAL_SHRINK)
    if (!durable_ro) {
        const int seals = ::fcntl(fd, F_GET_SEALS);
        if (seals >= 0 && (seals & (F_SEAL_WRITE | F_SEAL_SHRINK)) == (F_SEAL_WRITE | F_SEAL_SHRINK)) {
            durable_ro = true;
        }
    }
#endif
    (void)fd;
    return durable_ro ? backing_immutability::readonly_store_immutable
                      : backing_immutability::writable_external_backing;
#endif
}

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
    /*  2 */ {"q4_0", 32, 18},     /*  3 */ {"q4_1", 32, 20},
    /*  4 */ {nullptr, 0, 0},      /*  5 */ {nullptr, 0, 0},
    /*  6 */ {"q5_0", 32, 22},     /*  7 */ {"q5_1", 32, 24},
    /*  8 */ {"q8_0", 32, 34},     /*  9 */ {"q8_1", 32, 36},
    /* 10 */ {"q2_K", 256, 84},    /* 11 */ {"q3_K", 256, 110},
    /* 12 */ {"q4_K", 256, 144},   /* 13 */ {"q5_K", 256, 176},
    /* 14 */ {"q6_K", 256, 210},   /* 15 */ {"q8_K", 256, 292},
    /* 16 */ {"iq2_xxs", 256, 66}, /* 17 */ {"iq2_xs", 256, 74},
    /* 18 */ {"iq3_xxs", 256, 98}, /* 19 */ {"iq1_s", 256, 50},
    /* 20 */ {"iq4_nl", 32, 18},   /* 21 */ {"iq3_s", 256, 110},
    /* 22 */ {"iq2_s", 256, 82},   /* 23 */ {"iq4_xs", 256, 136},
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

template <typename T> T int_as_strict(const gguf_kv & kv, const std::string & key) {
    if (kv.type == gv::boolean) {
        throw error(fmt("GGUF key %s has type boolean, expected a strict integer", key.c_str()));
    }
    return int_as<T>(kv, key);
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

template <typename T> void int_arr_as_strict(const gguf_kv & kv, const std::string & key, std::vector<T> & out) {
    if (kv.type != gv::arr || !gv_is_int(kv.arr_type) || kv.arr_type == gv::boolean) {
        throw error(fmt("GGUF key %s is not a strict integer array (boolean arrays are rejected)", key.c_str()));
    }
    int_arr_as<T>(kv, key, out);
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
    if (type == T_EXL3) {
        return "exl3";
    }
    const type_info * ti = get_type_info(type);
    return ti ? ti->name : "unknown";
}

uint64_t row_bytes(uint32_t type, int64_t ne0) {
    if (type == T_I8G128) {
        if (ne0 < 0 || (ne0 % 128) != 0) {
            throw error(fmt("a row of %" PRId64 " elements is not a multiple of 128 for i8g128", ne0));
        }
        return q4_i8g128_row_bytes(ne0);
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
#endif
    }

    // Maps an already-open H3-verified OS handle (taking ownership of dup_handle) after
    // confirming its live object identity matches the verified (dev_or_vol, ino_or_idx, size).
    // P1-03: On POSIX, files <= 64 MiB are copied from the pinned descriptor into private
    // anonymous read-only memory and verified against expected_sha256 so concurrent in-place
    // writes cannot mutate live mapped bytes; larger shards map MAP_PRIVATE (never MAP_SHARED).
    static std::unique_ptr<mapped_file> from_verified_handle(const std::string & display_path,
                                                             intptr_t dup_handle,
                                                             uint64_t expected_dev_or_vol,
                                                             uint64_t expected_ino_or_idx,
                                                             uint64_t expected_size,
                                                             const std::string & expected_sha256 = std::string(),
                                                             bool require_lifetime_immutability = false) {
        std::unique_ptr<mapped_file> mf(new mapped_file());
        mf->path_ = display_path;
#ifdef _WIN32
        (void)expected_sha256;
        (void)require_lifetime_immutability;
        if (dup_handle == -1 || dup_handle == 0 || reinterpret_cast<HANDLE>(dup_handle) == INVALID_HANDLE_VALUE) {
            throw error("invalid verified handle for " + display_path);
        }
        mf->file_ = reinterpret_cast<HANDLE>(dup_handle);
        BY_HANDLE_FILE_INFORMATION bfi{};
        if (!GetFileInformationByHandle(mf->file_, &bfi) ||
            (bfi.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) {
            mf->close();
            throw error("verified handle is not an ordinary file: " + display_path);
        }
        const uint64_t vol = static_cast<uint64_t>(bfi.dwVolumeSerialNumber);
        const uint64_t idx = (static_cast<uint64_t>(bfi.nFileIndexHigh) << 32) |
                             static_cast<uint64_t>(bfi.nFileIndexLow);
        const uint64_t sz  = (static_cast<uint64_t>(bfi.nFileSizeHigh) << 32) |
                             static_cast<uint64_t>(bfi.nFileSizeLow);
        if (vol != expected_dev_or_vol || idx != expected_ino_or_idx || sz != expected_size) {
            mf->close();
            throw error("verified handle identity mismatch for " + display_path);
        }
        mf->size_ = sz;
        if (mf->size_ == 0) {
            mf->close();
            throw error(display_path + " is empty");
        }
        mf->mapping_ = CreateFileMappingW(mf->file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mf->mapping_) {
            const DWORD e = GetLastError();
            mf->close();
            throw error("cannot map verified handle " + display_path + ": " + win_error(e));
        }
        mf->addr_ = static_cast<uint8_t *>(MapViewOfFile(mf->mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!mf->addr_) {
            const DWORD e = GetLastError();
            mf->close();
            throw error("cannot map view of verified handle " + display_path + ": " + win_error(e));
        }
        mf->immutability_ = backing_immutability::readonly_store_immutable;
#else
        if (dup_handle < 0) {
            throw error("invalid verified file descriptor for " + display_path);
        }
        mf->fd_ = static_cast<int>(dup_handle);
        struct stat st{};
        if (::fstat(mf->fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
            mf->close();
            throw error("verified descriptor is not a regular file: " + display_path);
        }
        if (static_cast<uint64_t>(st.st_dev) != expected_dev_or_vol ||
            static_cast<uint64_t>(st.st_ino) != expected_ino_or_idx ||
            static_cast<uint64_t>(st.st_size) != expected_size) {
            mf->close();
            throw error("verified file descriptor identity mismatch for " + display_path);
        }
        mf->size_ = static_cast<uint64_t>(st.st_size);
        if (mf->size_ == 0) {
            mf->close();
            throw error(display_path + " is empty");
        }
        constexpr uint64_t kImmutableSnapshotLimit = 64ull << 20;
        if (mf->size_ <= kImmutableSnapshotLimit) {
            void * a = ::mmap(nullptr, static_cast<size_t>(mf->size_), PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (a == MAP_FAILED) {
                const std::string e = std::strerror(errno);
                mf->close();
                throw error("cannot allocate immutable snapshot for verified descriptor " + display_path + ": " + e);
            }
            mf->addr_ = static_cast<uint8_t *>(a);
            uint64_t off = 0;
            while (off < mf->size_) {
                const ssize_t got = ::pread(mf->fd_, mf->addr_ + off, static_cast<size_t>(mf->size_ - off),
                                            static_cast<off_t>(off));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    const std::string e = std::strerror(errno);
                    mf->close();
                    throw error("read error snapshotting verified descriptor " + display_path + ": " + e);
                }
                if (got == 0) {
                    mf->close();
                    throw error("short read snapshotting verified descriptor " + display_path);
                }
                off += static_cast<uint64_t>(got);
            }
            check::add_verified_snapshot_copy_bytes(mf->size_);
            if (!expected_sha256.empty()) {
                const std::string got_sha = check::sha256_hex(mf->addr_, static_cast<size_t>(mf->size_));
                check::add_verified_snapshot_hash_bytes(mf->size_);
                if (got_sha != expected_sha256) {
                    mf->close();
                    throw error("verified content changed during snapshot mapping for " + display_path);
                }
            }
            if (::mprotect(mf->addr_, static_cast<size_t>(mf->size_), PROT_READ) != 0) {
                const std::string e = std::strerror(errno);
                mf->close();
                throw error("cannot lock verified snapshot read-only for " + display_path + ": " + e);
            }
            mf->immutability_ = backing_immutability::snapshot_immutable;
        } else {
            // P1-03: For files > 64 MiB, require a durable kernel immutability guarantee
            // (FS_IMMUTABLE_FL or sealed memfd). Do NOT trust ST_RDONLY mount view alone,
            // because another writable bind mount can alias the same underlying inode!
            const backing_immutability durable = probe_verified_handle_durable_immutability(mf->fd_);
            const bool provably_ro = (durable == backing_immutability::readonly_store_immutable);
            if (!provably_ro && require_lifetime_immutability) {
                mf->close();
                throw error("verified file exceeds 64 MiB snapshot limit on writable external backing "
                            "(lifetime immutability unavailable): " + display_path);
            }
            void * a = ::mmap(nullptr, static_cast<size_t>(mf->size_), PROT_READ, MAP_PRIVATE, mf->fd_, 0);
            if (a == MAP_FAILED) {
                const std::string e = std::strerror(errno);
                mf->close();
                throw error("cannot map verified descriptor " + display_path + ": " + e);
            }
            mf->addr_         = static_cast<uint8_t *>(a);
            mf->immutability_ = provably_ro ? backing_immutability::readonly_store_immutable
                                            : backing_immutability::writable_external_backing;
        }
#endif
        return mf;
    }

    ~mapped_file() { close(); }

    mapped_file(const mapped_file &) = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    const uint8_t *      data() const { return addr_; }
    uint64_t             size() const { return size_; }
    const std::string &  path() const { return path_; }
    backing_immutability immutability() const noexcept { return immutability_; }
    void                 unmap() { close(); }

private:
    mapped_file() = default;
    backing_immutability immutability_ = backing_immutability::unverified;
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

parsed_file parse_mapped_file(std::unique_ptr<mapped_file> mf_in) {
    parsed_file pf;
    pf.path = mf_in->path();
    pf.mf   = std::move(mf_in);
    const std::string & path = pf.path;
    const mapped_file & mf   = *pf.mf;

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
                    if (kv.n > mf.size()) {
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
        // overflow-safe element count
        uint64_t n = 1;
        for (int d = 0; d < 4; ++d) {
            if (ti.ne[d] != 0 && n > std::numeric_limits<uint64_t>::max() / (uint64_t) ti.ne[d]) {
                throw error(path + ": tensor " + ti.name + " is too large");
            }
            n *= (uint64_t) ti.ne[d];
        }
        ti.nbytes = row_bytes(ti.type, ti.ne[0]) * (uint64_t) (ti.ne[1] * ti.ne[2] * ti.ne[3]);
        if (!seen.emplace(ti.name, (size_t) t).second) {
            throw error(path + ": duplicate tensor " + ti.name);
        }
        pf.tensors.push_back(std::move(ti));
    }

    // the data section starts at the next multiple of the alignment (only when the file holds tensors)
    if (!pf.tensors.empty()) {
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
            ti.data        = mf.data() + ti.file_offset;
        }
    }
    return pf;
}

parsed_file parse_file(const std::string & path) {
    return parse_mapped_file(std::make_unique<mapped_file>(path));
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

// Find a sibling Engram shard named `<stem>-engram-NNNNN-of-MMMMM.gguf` in the same directory
// when the exact stem-matched part does not exist (e.g., Hy4.1-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf
// paired with Hy4.1-Flash-engram-00002-of-00002.gguf).
std::string find_sibling_engram_shard(const std::string & first_path, uint32_t part_1based, uint32_t n_split) {
    const size_t sep = first_path.find_last_of("/\\");
    const std::string dir  = (sep == std::string::npos) ? std::string(".") : first_path.substr(0, sep);
    const std::string base = (sep == std::string::npos) ? first_path : first_path.substr(sep + 1);
    const std::string engram_tail = fmt("-engram-%05u-of-%05u.gguf", part_1based, n_split);
    const std::vector<std::string> files = list_files(dir);
    std::string best;
    size_t best_prefix = 0;
    size_t matches = 0;
    for (const std::string & name : files) {
        if (!ends_with(name, engram_tail)) {
            continue;
        }
        ++matches;
        size_t cp = 0;
        const size_t lim = std::min(base.size(), name.size());
        while (cp < lim && base[cp] == name[cp]) {
            ++cp;
        }
        if (best.empty() || cp > best_prefix) {
            best = name;
            best_prefix = cp;
        }
    }
    if (best.empty() || (matches > 1 && best_prefix == 0)) {
        return {};
    }
    if (sep == std::string::npos) {
        return best;
    }
    return dir + first_path[sep] + best;
}

}  // namespace

gguf_model_file::gguf_model_file()  = default;
gguf_model_file::~gguf_model_file() = default;

void gguf_model_file::release_exl3_range_cache(uint32_t part, uint64_t off, uint64_t len) const noexcept {
    if (exl3_range_obs_) exl3_range_obs_(part, off, len, exl3_obs_ctx_);
    if (exl3_) exl3_->release_shard_range_cache(part, off, len);
}

void gguf_model_file::release_all_exl3_caches() const noexcept {
    if (exl3_all_obs_) exl3_all_obs_(exl3_obs_ctx_);
    if (exl3_) exl3_->release_all_shard_caches();
}

void gguf_model_file::set_exl3_cache_release_observer(exl3_range_release_observer_fn range_fn,
                                                      exl3_all_release_observer_fn   all_fn,
                                                      void *                         ctx) noexcept {
    exl3_range_obs_ = range_fn;
    exl3_all_obs_   = all_fn;
    exl3_obs_ctx_   = ctx;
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
        std::string ed;
        if (exl3_safetensors_resolve_dir(path, ed)) {
            return open_exl3_safetensors(ed);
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

std::unique_ptr<gguf_model_file> gguf_model_file::open_verified_member(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    const std::string & rel_path,
    bool require_lifetime_immutability) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw error("cannot open member from unverified or empty shard set");
    }
    // P1-03: Run FULL approved-set inventory & content revalidation on EVERY reuse boundary,
    // including single-member opens!
    std::string verr;
    if (!check::revalidate_verified_shard_set(*verified, verr, /*rehash_content=*/true)) {
        throw error("verified shard set revalidation failed for '" + rel_path + "': " + verr);
    }
    const check::verified_shard_member * m = verified->find_member(rel_path);
    if (!m || !m->handle || !m->handle->valid()) {
        throw error("verified member handle unavailable for '" + rel_path + "'");
    }
    const std::string display_path = m->display_path(verified->verified_root);
    auto mf = mapped_file::from_verified_handle(
        display_path, m->handle->duplicate_native_handle(),
        m->identity.dev_or_vol, m->identity.ino_or_idx, m->identity.size, m->sha256,
        require_lifetime_immutability);
    parsed_file pf = parse_mapped_file(std::move(mf));
    std::unique_ptr<gguf_model_file> f(new gguf_model_file());
    f->path_           = display_path;
    f->version_        = pf.version;
    f->verified_proof_ = verified;
    for (gguf_kv & kv : pf.kvs) {
        f->kv_index_[kv.key] = f->kvs_.size();
        f->kvs_.push_back(std::move(kv));
    }
    f->file_bytes_ = pf.mf->size();
    if (pf.mf->immutability() == backing_immutability::writable_external_backing) {
        f->notes_.push_back("verified file > 64 MiB mapped from writable external backing "
                            "(lifetime immutability downgraded): " + display_path);
    }
    f->parts_.push_back(std::move(pf.mf));
    f->part_paths_.push_back(display_path);
    for (gguf_tensor & t : pf.tensors) {
        f->tensor_index_[t.name] = f->tensors_.size();
        f->data_bytes_ += t.nbytes;
        f->tensors_.push_back(std::move(t));
    }
    return f;
}

backing_immutability gguf_model_file::immutability() const noexcept {
    // P1-03: Compute weakest backing across ALL effective owners (both mapped GGUF `parts_` AND
    // container owners `fitq_`/`exl3_` held outside `parts_`), so merging a small snapshot table
    // into a large writable container NEVER upgrades the reported backing to immutable!
    auto fold = [](backing_immutability cur, backing_immutability next) noexcept -> backing_immutability {
        if (cur == backing_immutability::unverified || next == backing_immutability::unverified) {
            return backing_immutability::unverified;
        }
        if (cur == backing_immutability::writable_external_backing ||
            next == backing_immutability::writable_external_backing) {
            return backing_immutability::writable_external_backing;
        }
        if (cur == backing_immutability::readonly_store_immutable ||
            next == backing_immutability::readonly_store_immutable) {
            return backing_immutability::readonly_store_immutable;
        }
        return backing_immutability::snapshot_immutable;
    };

    bool any_owner = false;
    backing_immutability weakest = backing_immutability::snapshot_immutable;
    if (has_container_backing_) {
        any_owner = true;
        weakest   = fold(weakest, container_backing_);
    } else if (fitq_ || exl3_) {
        any_owner = true;
        weakest   = fold(weakest, (verified_proof_ && verified_proof_->ok)
                                      ? backing_immutability::writable_external_backing
                                      : backing_immutability::unverified);
    }
    for (const auto & p : parts_) {
        any_owner = true;
        if (!p) return backing_immutability::unverified;
        weakest = fold(weakest, p->immutability());
    }
    if (!any_owner) {
        return (verified_proof_ && verified_proof_->ok) ? backing_immutability::writable_external_backing
                                                        : backing_immutability::unverified;
    }
    return weakest;
}

bool gguf_model_file::has_lifetime_immutability() const noexcept {
    const backing_immutability b = immutability();
    return b == backing_immutability::snapshot_immutable ||
           b == backing_immutability::readonly_store_immutable;
}

void gguf_model_file::merge_verified_companion(std::unique_ptr<gguf_model_file> companion, bool allow_override) {
    if (!companion) {
        throw error("merge_verified_companion: null companion file");
    }
    if (companion->parts_.size() != 1u || companion->part_paths_.size() != 1u) {
        throw error("merge_verified_companion: companion must be a single verified file");
    }
    // R6-P2-02: Public tensor `part` indexes `part_paths_`, NOT `parts_` (FITQ/EXL3 containers
    // register their backbone paths in `part_paths_` while keeping storage outside `parts_`).
    const uint32_t idx = static_cast<uint32_t>(part_paths_.size());
    const std::string cpath = companion->part_paths_[0];
    if (companion->has_container_backing_) {
        if (!has_container_backing_) {
            has_container_backing_ = true;
            container_backing_     = companion->container_backing_;
        } else if (companion->container_backing_ == backing_immutability::unverified) {
            container_backing_ = backing_immutability::unverified;
        } else if (companion->container_backing_ == backing_immutability::writable_external_backing &&
                   container_backing_ != backing_immutability::unverified) {
            container_backing_ = backing_immutability::writable_external_backing;
        }
    }
    file_bytes_ += companion->parts_[0]->size();
    parts_.push_back(std::move(companion->parts_[0]));
    part_paths_.push_back(cpath);
    notes_.push_back(std::string(allow_override ? "verified PLE table " : "verified companion ") + cpath);
    for (gguf_tensor & t : companion->tensors_) {
        t.part = idx;
        auto it = tensor_index_.find(t.name);
        if (it != tensor_index_.end()) {
            gguf_tensor & old = tensors_[it->second];
            if (!allow_override || old.part >= n_backbone_files_) {
                throw error("invalid verified model: tensor " + t.name + " is in both " +
                            part_paths_[old.part] + " and " + cpath);
            }
            notes_.push_back("tensor " + t.name + " of " + part_paths_[old.part] +
                             " replaced by verified companion " + cpath);
            data_bytes_ = data_bytes_ - old.nbytes + t.nbytes;
            old         = std::move(t);
            continue;
        }
        tensor_index_[t.name] = tensors_.size();
        data_bytes_ += t.nbytes;
        tensors_.push_back(std::move(t));
    }
}

namespace {

// Full PLE table compatibility check against primary model metadata before merging a PLE companion (N-P0-02).
void check_verified_ple_companion_against_primary(const gguf_model_file & primary,
                                                  const parsed_file & pf) {
    if (!pf.is_ple_only()) {
        throw error(pf.path + fmt(": verified PLE companion is not a table-only file (holds %zu tensor(s), expected only %s)",
                                  pf.tensors.size(), k_ple_table_tensor));
    }
    std::string primary_arch;
    if (!primary.get("general.architecture", primary_arch) || primary_arch.empty()) {
        throw error(primary.path() + ": missing general.architecture while verifying PLE companion");
    }
    const std::string a = primary_arch + ".";
    uint64_t n_ple_layers = 0;
    if (!primary.arr_len(a + "ple.layers", n_ple_layers) || n_ple_layers == 0) {
        throw error(pf.path + ": the model has no PLE layer (no " + a + "ple.layers), so it takes no PLE table file");
    }
    if (const gguf_kv * karch = pf.kv("general.architecture")) {
        if (karch->type != gv::str || karch->s != primary_arch) {
            throw error(pf.path + ": the PLE table file is for architecture \"" +
                        (karch->type == gv::str ? karch->s : std::string("<non-string>")) +
                        "\", the model is \"" + primary_arch + "\"");
        }
    }
    uint32_t model_head_dim = 0;
    if (!primary.get(a + "embedding_length_per_layer_input", model_head_dim) || model_head_dim == 0) {
        throw error(primary.path() + ": missing or invalid " + a + "embedding_length_per_layer_input");
    }
    if (const gguf_kv * kdim = pf.kv(a + "embedding_length_per_layer_input")) {
        const uint32_t pf_dim = int_as_strict<uint32_t>(*kdim, a + "embedding_length_per_layer_input");
        if (pf_dim != model_head_dim) {
            throw error(pf.path + fmt(": the PLE table file's embedding_length_per_layer_input is %u, the model's %u",
                                      pf_dim, model_head_dim));
        }
    }
    auto read_pf_u64_arr = [&](const std::string & key, std::vector<uint64_t> & out) -> bool {
        const gguf_kv * k = pf.kv(key);
        if (!k) return false;
        if (k->type != gv::arr) {
            throw error(pf.path + ": PLE key " + key + " is not an array");
        }
        out.clear();
        out.reserve(static_cast<size_t>(k->n));
        if (!gv_is_int(k->arr_type) || k->arr_type == gv::boolean) {
            throw error(pf.path + ": PLE array key " + key + " has non-integer elements");
        }
        const size_t esz = gv_size(k->arr_type);
        if (esz == 0 || k->raw.size() < static_cast<size_t>(k->n) * esz) {
            throw error(pf.path + ": truncated PLE array key " + key);
        }
        for (uint64_t i = 0; i < k->n; ++i) {
            const uint8_t * ptr = k->raw.data() + static_cast<size_t>(i) * esz;
            gguf_kv elem;
            elem.type = k->arr_type;
            if (gv_is_signed(k->arr_type)) {
                int64_t sv = 0;
                if (esz == 1) sv = static_cast<int8_t>(ptr[0]);
                else if (esz == 2) { int16_t t; std::memcpy(&t, ptr, 2); sv = t; }
                else if (esz == 4) { int32_t t; std::memcpy(&t, ptr, 4); sv = t; }
                else if (esz == 8) { int64_t t; std::memcpy(&t, ptr, 8); sv = t; }
                elem.i = sv;
            } else {
                uint64_t uv = 0;
                for (size_t b = 0; b < esz; ++b) uv |= static_cast<uint64_t>(ptr[b]) << (8u * b);
                elem.u = uv;
            }
            out.push_back(int_as<uint64_t>(elem, key));
        }
        return true;
    };
    for (const char * k : {"ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes"}) {
        std::vector<uint64_t> mine, theirs;
        if (read_pf_u64_arr(a + k, theirs) && primary.get_arr_strict(a + k, mine) && mine != theirs) {
            throw error(pf.path + ": the PLE table file's " + a + k + " differs from the model's");
        }
    }
    std::vector<uint64_t> offs, sizes;
    int64_t rows_needed = 0;
    if (primary.get_arr_strict(a + "ple.head_offsets", offs) &&
        primary.get_arr_strict(a + "ple.head_vocab_sizes", sizes)) {
        const size_t nh = std::min(offs.size(), sizes.size());
        for (size_t h = 0; h < nh; ++h) {
            rows_needed = std::max<int64_t>(rows_needed, static_cast<int64_t>(offs[h] + sizes[h]));
        }
    }
    const gguf_tensor & t = pf.tensors[0];
    if (t.ne[0] != static_cast<int64_t>(model_head_dim) || t.ne[1] < rows_needed || t.ne[2] != 1 || t.ne[3] != 1) {
        throw error(pf.path + ": per_layer_token_embd.weight has shape " + t.shape_str() +
                    fmt(", expected [%u, >= %" PRId64 "] for the PLE head ranges", model_head_dim, rows_needed));
    }
}

}  // namespace

std::unique_ptr<gguf_model_file> gguf_model_file::open_verified(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    bool merge_ple,
    bool require_lifetime_immutability) {
    auto bundle = open_verified_bundle(verified, merge_ple, /*open_drafter_as_gguf=*/false,
                                       /*already_just_verified=*/false, require_lifetime_immutability);
    return std::move(bundle.model);
}

gguf_model_file::verified_open_bundle gguf_model_file::open_verified_bundle(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    bool merge_ple,
    bool open_drafter_as_gguf,
    bool already_just_verified,
    bool require_lifetime_immutability) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw error("cannot open model from unverified or empty shard set");
    }
    // R4-P1-03: Revalidate the WHOLE verified set ONCE (with full content rehash on reuse;
    // handle/identity/inventory check when already_just_verified is true), then open backbone
    // and every companion directly from their pinned OS handles with ZERO per-member re-hashing!
    std::string verr;
    if (!check::revalidate_verified_shard_set(*verified, verr, /*rehash_content=*/!already_just_verified)) {
        throw error("verified shard set revalidation failed: " + verr);
    }

    std::vector<const check::verified_shard_member *> model_members;
    std::vector<const check::verified_shard_member *> ple_members;
    std::vector<const check::verified_shard_member *> mtp_members;
    std::vector<const check::verified_shard_member *> mmproj_members;
    std::vector<const check::verified_shard_member *> drafter_members;
    for (const auto & mem : verified->members) {
        if (mem.role == "model") {
            model_members.push_back(&mem);
        } else if (mem.role == "ple" || mem.role == "engram") {
            ple_members.push_back(&mem);
        } else if (mem.role == "mtp") {
            mtp_members.push_back(&mem);
        } else if (mem.role == "mmproj") {
            mmproj_members.push_back(&mem);
        } else if (mem.role == "drafter") {
            drafter_members.push_back(&mem);
        }
    }
    if (model_members.empty()) {
        throw error("verified shard set contains no primary 'model' members");
    }
    if (ple_members.size() > 1u) {
        throw error("verified shard set contains multiple 'ple'/'engram' companions");
    }
    if (mtp_members.size() > 1u) {
        throw error("verified shard set contains multiple 'mtp' companions");
    }
    if (mmproj_members.size() > 1u) {
        throw error("verified shard set contains multiple 'mmproj' companions");
    }
    if (drafter_members.size() > 1u) {
        throw error("verified shard set contains multiple 'drafter' companions");
    }
    std::stable_sort(model_members.begin(), model_members.end(),
                     [](const check::verified_shard_member * a, const check::verified_shard_member * b) {
                         return a->shard_ordinal < b->shard_ordinal;
                     });

    std::unique_ptr<gguf_model_file> f(new gguf_model_file());
    gguf_model_file & m = *f;
    m.verified_proof_ = verified;

    auto add = [&m](parsed_file & pf, bool allow_override, size_t n_backbone_files) {
        const uint32_t idx = (uint32_t) m.part_paths_.size();
        m.file_bytes_ += pf.mf->size();
        if (pf.mf->immutability() == backing_immutability::writable_external_backing) {
            m.notes_.push_back("verified file > 64 MiB mapped from writable external backing "
                               "(lifetime immutability downgraded): " + pf.path);
        }
        m.parts_.push_back(std::move(pf.mf));
        m.part_paths_.push_back(pf.path);
        for (gguf_tensor & t : pf.tensors) {
            t.part = idx;
            auto it = m.tensor_index_.find(t.name);
            if (it != m.tensor_index_.end()) {
                gguf_tensor & old = m.tensors_[it->second];
                if (!allow_override || old.part >= n_backbone_files) {
                    throw error("invalid verified model: tensor " + t.name + " is in both " +
                                m.part_paths_[old.part] + " and " + pf.path);
                }
                m.notes_.push_back("tensor " + t.name + " of " + m.part_paths_[old.part] +
                                   " replaced by verified companion " + pf.path);
                m.data_bytes_ = m.data_bytes_ - old.nbytes + t.nbytes;
                old           = std::move(t);
                continue;
            }
            m.tensor_index_[t.name] = m.tensors_.size();
            m.data_bytes_ += t.nbytes;
            m.tensors_.push_back(std::move(t));
        }
    };

    auto open_member_handle = [&](const check::verified_shard_member & mem) -> parsed_file {
        if (!mem.handle || !mem.handle->valid()) {
            throw error("missing pinned OS handle for verified member '" + mem.rel_path + "'");
        }
        const std::string display_path = mem.display_path(verified->verified_root);
        auto mf = mapped_file::from_verified_handle(
            display_path, mem.handle->duplicate_native_handle(),
            mem.identity.dev_or_vol, mem.identity.ino_or_idx, mem.identity.size, mem.sha256,
            require_lifetime_immutability);
        return parse_mapped_file(std::move(mf));
    };

    auto wrap_single_member = [&](const check::verified_shard_member & mem) -> std::unique_ptr<gguf_model_file> {
        parsed_file pf = open_member_handle(mem);
        std::unique_ptr<gguf_model_file> cf(new gguf_model_file());
        cf->path_           = pf.path;
        cf->version_        = pf.version;
        cf->verified_proof_ = verified;
        for (gguf_kv & kv : pf.kvs) {
            cf->kv_index_[kv.key] = cf->kvs_.size();
            cf->kvs_.push_back(std::move(kv));
        }
        cf->file_bytes_ = pf.mf->size();
        if (pf.mf->immutability() == backing_immutability::writable_external_backing) {
            cf->notes_.push_back("verified file > 64 MiB mapped from writable external backing "
                                 "(lifetime immutability downgraded): " + pf.path);
        }
        cf->parts_.push_back(std::move(pf.mf));
        cf->part_paths_.push_back(pf.path);
        for (gguf_tensor & t : pf.tensors) {
            cf->tensor_index_[t.name] = cf->tensors_.size();
            cf->data_bytes_ += t.nbytes;
            cf->tensors_.push_back(std::move(t));
        }
        return cf;
    };

    // R4-P1-03 + R5-P1-03: Detect container kind (FITQ / EXL3 / GGUF) from retained primary_container_kind
    // OR pinned 4-byte FITQ magic (NOT suffix alone!) and distribute ALL opened companions from this
    // SAME single bundle operation without calling open_verified_member() or repeating whole-set hashes!
    check::container_kind ckind = verified->primary_container_kind;
    if (ckind == check::container_kind::unknown) {
        bool has_cfg = false, has_st = false, has_fitq_sig = false;
        const check::verified_shard_member * primary_cand =
            verified->primary_rel_path.empty() ? nullptr : verified->find_member(verified->primary_rel_path);
        if (!primary_cand && model_members.size() == 1u) {
            primary_cand = model_members[0];
        }
        if (primary_cand) {
            std::string merr;
            const bool is_f = check::verified_member_has_fitq_magic(*primary_cand, merr);
            if (!merr.empty()) {
                throw error("open_verified_bundle: failed inspecting primary member magic for '" +
                            primary_cand->rel_path + "': " + merr);
            }
            has_fitq_sig = is_f;
        }
        for (const auto & mem : verified->members) {
            if (mem.role != "model" && mem.role != "metadata") continue;
            const size_t sl = mem.rel_path.rfind('/');
            std::string leaf = (sl == std::string::npos) ? mem.rel_path : mem.rel_path.substr(sl + 1u);
            for (char & c : leaf) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (leaf == "config.json") has_cfg = true;
            if (mem.role == "model" && leaf.size() >= 12u &&
                leaf.compare(leaf.size() - 12u, 12u, ".safetensors") == 0) {
                has_st = true;
            }
            if (!has_fitq_sig && mem.role == "model" && leaf.size() >= 5u &&
                leaf.compare(leaf.size() - 5u, 5u, ".fitq") == 0) {
                std::string merr;
                const bool is_f = check::verified_member_has_fitq_magic(mem, merr);
                if (!merr.empty()) {
                    throw error("open_verified_bundle: failed inspecting FITQ magic for '" +
                                mem.rel_path + "': " + merr);
                }
                if (!is_f) {
                    throw error("open_verified_bundle: *.fitq member lacks 4-byte FITQ signature: " + mem.rel_path);
                }
                has_fitq_sig = true;
            }
        }
        if (has_fitq_sig) ckind = check::container_kind::fitq;
        else if (has_cfg && has_st) ckind = check::container_kind::exl3;
        else ckind = check::container_kind::gguf;
    }

    auto populate_companions = [&](verified_open_bundle & bundle, gguf_model_file & target_model) {
        if (!ple_members.empty()) {
            const check::verified_shard_member * cm = ple_members[0];
            if (merge_ple) {
                auto ple_file = wrap_single_member(*cm);
                parsed_file pf;
                pf.path = ple_file->path();
                for (const auto & kv : ple_file->kvs()) pf.kvs.push_back(kv);
                for (const auto & t : ple_file->tensors()) pf.tensors.push_back(t);
                // N-P0-02: Require table-only predicate AND full PLE metadata/shape compatibility BEFORE merge!
                check_verified_ple_companion_against_primary(target_model, pf);
                target_model.merge_verified_companion(std::move(ple_file), /*allow_override=*/true);
            } else {
                bundle.ple       = wrap_single_member(*cm);
                bundle.ple_label = cm->display_path(verified->verified_root);
            }
        }
        if (!mtp_members.empty()) {
            const check::verified_shard_member * cm = mtp_members[0];
            bundle.mtp       = wrap_single_member(*cm);
            bundle.mtp_label = cm->display_path(verified->verified_root);
        }
        if (!mmproj_members.empty()) {
            const check::verified_shard_member * cm = mmproj_members[0];
            bundle.mmproj       = wrap_single_member(*cm);
            bundle.mmproj_label = cm->display_path(verified->verified_root);
        }
        if (!drafter_members.empty()) {
            const check::verified_shard_member * cm = drafter_members[0];
            bundle.drafter_label    = cm->display_path(verified->verified_root);
            bundle.drafter_rel_path = cm->rel_path;
            std::string merr;
            const bool has_gguf_magic = check::verified_member_has_gguf_magic(*cm, merr);
            // P1-01: Treat a failed magic read as an error (never silently leave drafter empty!).
            if (!merr.empty()) {
                throw error("open_verified_bundle: failed reading drafter magic for '" + cm->rel_path + "': " + merr);
            }
            bundle.drafter_is_gguf = has_gguf_magic;
            if (open_drafter_as_gguf || has_gguf_magic) {
                bundle.drafter = wrap_single_member(*cm);
            }
        }
    };

    if (ckind == check::container_kind::fitq) {
        verified_open_bundle bundle;
        bundle.model = open_fitq_verified_no_revalidate(verified, require_lifetime_immutability);
        populate_companions(bundle, *bundle.model);
        return bundle;
    }
    if (ckind == check::container_kind::exl3) {
        verified_open_bundle bundle;
        bundle.model = open_exl3_safetensors_verified_no_revalidate(verified, require_lifetime_immutability);
        populate_companions(bundle, *bundle.model);
        return bundle;
    }

    parsed_file first = open_member_handle(*model_members[0]);
    m.path_           = first.path;
    m.version_        = first.version;
    for (gguf_kv & kv : first.kvs) {
        m.kv_index_[kv.key] = m.kvs_.size();
        m.kvs_.push_back(std::move(kv));
    }
    first.kvs.clear();
    add(first, false, 1);

    uint32_t n_split = 0;
    if (const gguf_kv * kv = m.kv("split.count")) {
        if (kv->type != gv::u16) {
            throw error(m.path_ + ": split.count has type " + gv_name(kv->type) + ", expected u16");
        }
        n_split = static_cast<uint32_t>(kv->u);
    }
    const bool is_split = (n_split > 1u || model_members.size() > 1u);
    uint64_t expected_t = 0;
    if (is_split) {
        if (n_split <= 1u) {
            throw error(m.path_ + fmt(": verified multipart model (%zu parts) must declare split.count == %zu",
                                      model_members.size(), model_members.size()));
        }
        const gguf_kv * kno = m.kv("split.no");
        if (!kno || kno->type != gv::u16 || kno->u != 0u) {
            throw error(m.path_ + ": verified split model part 1 must declare split.no == 0 (u16)");
        }
        if (model_members.size() != static_cast<size_t>(n_split)) {
            throw error(m.path_ + fmt(": verified split model declares %u parts but verified set holds %zu",
                                      n_split, model_members.size()));
        }
        // N-P1-02: Require valid strict-integer (non-boolean!) split.tensors.count on part 0 AND every part!
        const gguf_kv * kd0 = m.kv("split.tensors.count");
        if (!kd0) {
            throw error(m.path_ + ": verified split model part 0 must declare split.tensors.count");
        }
        expected_t = int_as_strict<uint64_t>(*kd0, "split.tensors.count");
    }
    size_t n_backbone_files = 1;
    for (size_t i = 1; i < model_members.size(); ++i) {
        parsed_file pf = open_member_handle(*model_members[i]);
        // N-P1-02: Enforce consistent split.count, split.no, AND strict integer split.tensors.count on EVERY part!
        const gguf_kv * kcnt = pf.kv("split.count");
        if (!kcnt || kcnt->type != gv::u16 || kcnt->u != n_split) {
            throw error(pf.path + fmt(": verified split shard must declare split.count == %u (u16)", n_split));
        }
        const gguf_kv * kno = pf.kv("split.no");
        if (!kno || kno->type != gv::u16 || kno->u != i) {
            throw error(pf.path + fmt(": verified split shard expected split.no == %zu (u16)", i));
        }
        const gguf_kv * kdt = pf.kv("split.tensors.count");
        if (!kdt) {
            throw error(pf.path + fmt(": verified split shard part %zu must declare split.tensors.count", i));
        }
        const uint64_t part_t = int_as_strict<uint64_t>(*kdt, "split.tensors.count");
        if (part_t != expected_t) {
            throw error(pf.path + fmt(": verified split shard part %zu declares split.tensors.count %" PRIu64
                                      ", disagreeing with part 0 total %" PRIu64,
                                      i, part_t, expected_t));
        }
        add(pf, false, n_backbone_files);
        n_backbone_files = m.part_paths_.size();
    }
    m.n_backbone_files_ = n_backbone_files;

    // N-P1-02: Verify EXACT backbone tensor equality BEFORE merging ANY companions!
    if (is_split) {
        if (m.tensors_.size() != expected_t) {
            throw error(m.path_ + fmt(": verified split model backbone holds %zu tensors, expected exact split.tensors.count %" PRIu64,
                                      m.tensors_.size(), expected_t));
        }
    }

    verified_open_bundle bundle;
    populate_companions(bundle, m);
    bundle.model = std::move(f);
    return bundle;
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
        std::string ed;
        if (exl3_safetensors_resolve_dir(paths[0], ed)) {
            if (paths.size() > 1) {
                throw error(paths[0] + ": EXL3 safetensors directories are self-contained and do not take extra shard files");
            }
            return open_exl3_safetensors(ed);
        }
    }

    std::unique_ptr<gguf_model_file> f(new gguf_model_file());
    gguf_model_file & m = *f;

    // adds one file's tensors; an override may only replace a tensor of the model's own numbered parts
    auto add = [&m](parsed_file & pf, bool allow_override, size_t n_backbone_files) {
        const uint32_t idx = (uint32_t) m.part_paths_.size();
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
        const std::string tail_gguf      = fmt("-%05u-of-%05u.gguf", 1u, n_split);
        const std::string tail_gguf_file = fmt("-%05u-of-%05u.gguf_file", 1u, n_split);
        const bool        is_hub_file    = ends_with(fname, tail_gguf_file);
        const std::string tail           = is_hub_file ? tail_gguf_file : tail_gguf;
        if (ends_with(fname, tail)) {
            const std::string        prefix = fname.substr(0, fname.size() - tail.size());
            std::vector<std::string> backbone, extras;
            for (uint32_t i = 0; i < n_split; ++i) {
                if (i == 0) {
                    backbone.push_back(fname);
                } else {
                    const std::string std_part = prefix + fmt("-%05u-of-%05u.gguf", i + 1, n_split);
                    const std::string hub_part = prefix + fmt("-%05u-of-%05u.gguf_file", i + 1, n_split);
                    backbone.push_back((is_hub_file && !can_open(std_part) && can_open(hub_part)) ? hub_part : std_part);
                }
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
            for (uint32_t i = 1; i < n_split; ++i) {
                if (!can_open(backbone[i])) {
                    const std::string sib = find_sibling_engram_shard(fname, i + 1, n_split);
                    if (!sib.empty() && can_open(sib)) {
                        backbone[i] = sib;
                    }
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

const gguf_kv * gguf_model_file::kv(const std::string & key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &kvs_[it->second];
}

const gguf_tensor * gguf_model_file::tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

gguf_model_file::mmap_lease::mmap_lease(gguf_model_file * owner) noexcept : owner_(owner) {
    if (owner_ != nullptr) {
        owner_->mmap_leases_.fetch_add(1u, std::memory_order_acq_rel);
    }
}

gguf_model_file::mmap_lease::~mmap_lease() { reset(); }

gguf_model_file::mmap_lease::mmap_lease(mmap_lease && o) noexcept : owner_(o.owner_) {
    o.owner_ = nullptr;
}

gguf_model_file::mmap_lease & gguf_model_file::mmap_lease::operator=(mmap_lease && o) noexcept {
    if (this != &o) {
        reset();
        owner_   = o.owner_;
        o.owner_ = nullptr;
    }
    return *this;
}

void gguf_model_file::mmap_lease::reset() noexcept {
    if (owner_ != nullptr) {
        gguf_model_file * o = owner_;
        owner_              = nullptr;
        o->release_mmap_lease();
    }
}

gguf_model_file::mmap_lease gguf_model_file::acquire_mmap_lease() noexcept {
    std::lock_guard<std::mutex> lk(mmap_mu_);
    if (unmapped_.load(std::memory_order_acquire)) {
        return mmap_lease{};
    }
    return mmap_lease(this);
}

uint64_t gguf_model_file::total_mapped_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mmap_mu_);
    uint64_t tot = 0u;
    for (const auto & mf : parts_) {
        if (mf && mf->data() != nullptr) {
            tot += mf->size();
        }
    }
    return tot;
}

bool gguf_model_file::unmap_parts_locked() noexcept {
    if (unmapped_.load(std::memory_order_acquire)) return true;
    for (auto & mf : parts_) {
        if (mf) mf->unmap();
    }
    for (auto & t : tensors_) {
        t.data = nullptr;
    }
    unmapped_.store(true, std::memory_order_release);
    deferred_unmap_ = false;
    return true;
}

void gguf_model_file::release_mmap_lease() noexcept {
    std::lock_guard<std::mutex> lk(mmap_mu_);
    const uint32_t prev = mmap_leases_.fetch_sub(1u, std::memory_order_acq_rel);
    if (prev == 1u && deferred_unmap_) {
        uint64_t tot = 0u;
        for (const auto & mf : parts_) {
            if (mf && mf->data() != nullptr) tot += mf->size();
        }
        if (tot > deferred_threshold_) {
            unmap_parts_locked();
        }
    }
}

bool gguf_model_file::try_unmap_over_threshold(uint64_t threshold_bytes, bool defer_if_leased) noexcept {
    std::lock_guard<std::mutex> lk(mmap_mu_);
    if (unmapped_.load(std::memory_order_acquire)) return true;
    uint64_t tot = 0u;
    for (const auto & mf : parts_) {
        if (mf && mf->data() != nullptr) tot += mf->size();
    }
    if (tot <= threshold_bytes) return false;
    if (mmap_leases_.load(std::memory_order_acquire) > 0u) {
        if (defer_if_leased) {
            deferred_unmap_     = true;
            deferred_threshold_ = threshold_bytes;
        }
        return false;
    }
    return unmap_parts_locked();
}

bool gguf_model_file::get(const std::string & key, uint32_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as_strict<uint32_t>(*k, key);
    return true;
}

bool gguf_model_file::get(const std::string & key, int32_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as_strict<int32_t>(*k, key);
    return true;
}

bool gguf_model_file::get(const std::string & key, uint64_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as_strict<uint64_t>(*k, key);
    return true;
}

bool gguf_model_file::get(const std::string & key, int64_t & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    out = int_as_strict<int64_t>(*k, key);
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

bool gguf_model_file::get_arr_strict(const std::string & key, std::vector<uint32_t> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    int_arr_as_strict<uint32_t>(*k, key, out);
    return true;
}

bool gguf_model_file::get_arr_strict(const std::string & key, std::vector<uint64_t> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    int_arr_as_strict<uint64_t>(*k, key, out);
    return true;
}

bool gguf_model_file::get_arr_strict(const std::string & key, std::vector<int32_t> & out) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    int_arr_as_strict<int32_t>(*k, key, out);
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
        int_arr_as_strict<uint32_t>(*k, key, out);
        return true;
    }
    out.assign(n, int_as_strict<uint32_t>(*k, key));
    return true;
}

bool gguf_model_file::get_bool_key_or_arr(const std::string & key, std::vector<uint8_t> & out, size_t n) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    if (k->type == gv::arr) {
        if (k->n != n) {
            throw error(fmt("GGUF key %s has %" PRIu64 " entries, expected %zu", key.c_str(), k->n, n));
        }
        std::vector<uint32_t> tmp;
        int_arr_as<uint32_t>(*k, key, tmp);
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = tmp[i] ? 1 : 0;
        }
        return true;
    }
    bool bv = false;
    get(key, bv);
    out.assign(n, bv ? 1 : 0);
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

}  // namespace q4
