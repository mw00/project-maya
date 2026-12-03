// Project Maya - qwen4moe
//
// GGUF reader: see q4_gguf.h.

#include "q4_gguf.h"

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
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4 {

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
    const type_info * ti = get_type_info(type);
    return ti ? ti->name : "unknown";
}

uint64_t row_bytes(uint32_t type, int64_t ne0) {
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

class mapped_file {
public:
    explicit mapped_file(const std::string & path) : path_(path) {
#ifdef _WIN32
        const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wn <= 0) {
            throw error("cannot convert the path to UTF-16: " + path);
        }
        std::wstring wpath((size_t) wn, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wn);
        file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            file_ = nullptr;
            throw error("cannot open " + path + fmt(" (Windows error %lu)", (unsigned long) GetLastError()));
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(file_, &sz)) {
            close();
            throw error("cannot read the size of " + path);
        }
        size_ = (uint64_t) sz.QuadPart;
        if (size_ == 0) {
            close();
            throw error(path + " is empty");
        }
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            close();
            throw error("cannot map " + path + fmt(" (Windows error %lu)", (unsigned long) GetLastError()));
        }
        addr_ = (uint8_t *) MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
        if (!addr_) {
            close();
            throw error("cannot map a view of " + path + fmt(" (Windows error %lu)", (unsigned long) GetLastError()));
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

    ~mapped_file() { close(); }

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

gguf_model_file::~gguf_model_file() = default;

std::unique_ptr<gguf_model_file> gguf_model_file::open(const std::string & path) {
    std::unique_ptr<gguf_model_file> f(new gguf_model_file());
    f->path_ = path;
    f->parse_part(0, path, true);

    uint32_t n_split = 1;
    if (const gguf_kv * kv = f->kv("split.count")) {
        n_split = int_as<uint32_t>(*kv, "split.count");
    }
    if (n_split > 1) {
        uint32_t split_no = 0;
        if (const gguf_kv * kv = f->kv("split.no")) {
            split_no = int_as<uint32_t>(*kv, "split.no");
        }
        if (split_no != 0) {
            throw error(path + " is part " + std::to_string(split_no + 1) + " of a split model: open part 1");
        }
        // "<prefix>-00001-of-0000N.gguf"
        const std::string tail = fmt("-%05u-of-%05u.gguf", 1u, n_split);
        if (path.size() <= tail.size() || path.compare(path.size() - tail.size(), tail.size(), tail) != 0) {
            throw error(path + " says it is split in " + std::to_string(n_split) +
                        " parts, but its name does not end in " + tail);
        }
        const std::string prefix = path.substr(0, path.size() - tail.size());
        for (uint32_t i = 1; i < n_split; ++i) {
            f->parse_part(i, prefix + fmt("-%05u-of-%05u.gguf", i + 1, n_split), false);
        }
        uint64_t want = 0;
        if (const gguf_kv * kv = f->kv("split.tensors.count")) {
            want = int_as<uint64_t>(*kv, "split.tensors.count");
            if (want != f->tensors_.size()) {
                throw error(fmt("%s: the split model lists %" PRIu64 " tensors, its parts hold %zu", path.c_str(), want,
                                f->tensors_.size()));
            }
        }
    }
    return f;
}

void gguf_model_file::parse_part(uint32_t part_no, const std::string & path, bool first) {
    parts_.push_back(std::make_unique<mapped_file>(path));
    const mapped_file & mf = *parts_.back();
    file_bytes_ += mf.size();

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
    if (first) {
        version_ = version;
    }
    const uint64_t n_tensors = c.rd<uint64_t>("tensor count");
    const uint64_t n_kv      = c.rd<uint64_t>("key count");
    if (n_tensors > k_max_tensors || n_kv > k_max_kv) {
        throw error(path + fmt(": implausible counts (%" PRIu64 " tensors, %" PRIu64 " keys)", n_tensors, n_kv));
    }

    uint32_t alignment = 32;
    std::vector<gguf_kv> part_kvs;
    part_kvs.reserve((size_t) n_kv);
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
        part_kvs.push_back(std::move(kv));
    }

    if (first) {
        for (gguf_kv & kv : part_kvs) {
            if (kv_index_.count(kv.key)) {
                throw error(path + ": duplicate key " + kv.key);
            }
            kv_index_[kv.key] = kvs_.size();
            kvs_.push_back(std::move(kv));
        }
    } else {
        // the later parts carry their own split.no; everything else comes from part 1
        uint32_t no = part_no;
        for (const gguf_kv & kv : part_kvs) {
            if (kv.key == "split.no") {
                no = int_as<uint32_t>(kv, kv.key);
            }
        }
        if (no != part_no) {
            throw error(path + fmt(" says it is part %u, expected part %u", no + 1, part_no + 1));
        }
    }

    std::vector<gguf_tensor> part_tensors;
    part_tensors.reserve((size_t) n_tensors);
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
        ti.part   = part_no;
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
        part_tensors.push_back(std::move(ti));
    }

    // the data section starts at the next multiple of the alignment
    const uint64_t data_off = (c.pos() + alignment - 1) / alignment * alignment;
    if (data_off > mf.size()) {
        throw error(path + ": truncated before the tensor data");
    }
    const uint64_t data_size = mf.size() - data_off;
    for (gguf_tensor & ti : part_tensors) {
        if (ti.offset % alignment != 0) {
            throw error(path + ": tensor " + ti.name + " is not aligned");
        }
        if (ti.offset > data_size || ti.nbytes > data_size - ti.offset) {
            throw error(path + ": tensor " + ti.name + " runs past the end of the file (truncated download?)");
        }
        ti.data = mf.data() + data_off + ti.offset;
        data_bytes_ += ti.nbytes;
        if (tensor_index_.count(ti.name)) {
            throw error(path + ": duplicate tensor " + ti.name);
        }
        tensor_index_[ti.name] = tensors_.size();
        tensors_.push_back(std::move(ti));
    }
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
            throw error(fmt("GGUF key %s has %" PRIu64 " entries, expected %zu (one per layer)", key.c_str(), k->n, n));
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
            throw error(fmt("GGUF key %s has %" PRIu64 " entries, expected %zu (one per layer)", key.c_str(), k->n, n));
        }
        return get_arr(key, out);
    }
    float v = 0.0f;
    get(key, v);
    out.assign(n, v);
    return true;
}

}  // namespace q4
