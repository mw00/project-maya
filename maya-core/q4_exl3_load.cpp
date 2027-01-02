// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// q4_exl3_load.cpp - Clean-room multi-shard HuggingFace safetensors EXL3 directory
// loader exposing DeepSeek-V4.1-Flash (deepseek41) EXL3 checkpoints through
// q4::gguf_model_file with zero-copy lazy OS mmap across all shards.

#include "q4_exl3_load.h"
#include "q4_check.h"
#include "q4_gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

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

namespace fs = std::filesystem;

#ifdef _WIN32
std::wstring widen_utf8(const std::string & s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    w.resize(static_cast<size_t>(n) - 1u);
    return w;
}
#endif

bool read_file_bytes(const std::string & path, std::string & out, size_t max_bytes = (256ull << 20)) {
    std::FILE * fp = nullptr;
#ifdef _WIN32
    const std::wstring wp = widen_utf8(path);
    fp                    = wp.empty() ? nullptr : _wfopen(wp.c_str(), L"rb");
#else
    fp = std::fopen(path.c_str(), "rb");
#endif
    if (!fp) return false;
    out.clear();
    char buf[65536];
    for (;;) {
        const size_t nr = std::fread(buf, 1, sizeof(buf), fp);
        if (nr > 0) {
            if (out.size() + nr > max_bytes) {
                std::fclose(fp);
                return false;
            }
            out.append(buf, nr);
        }
        if (nr < sizeof(buf)) break;
    }
    std::fclose(fp);
    return true;
}

std::string join_p(const std::string & dir, const std::string & name) {
    if (dir.empty() || dir == ".") return name;
    const char c = dir.back();
    if (c == '/' || c == '\\') return dir + name;
    return dir + "/" + name;
}

// ---- Clean-room read-only lazy OS file mapping (POSIX mmap / Win32 MapViewOfFile) ----
class shard_mapping {
public:
    static std::unique_ptr<shard_mapping> from_verified_handle(const std::string & display_path,
                                                               intptr_t dup_handle,
                                                               uint64_t expected_dev_or_vol,
                                                               uint64_t expected_ino_or_idx,
                                                               uint64_t expected_size) {
        auto m = std::unique_ptr<shard_mapping>(new shard_mapping());
        m->path_ = display_path;
#ifdef _WIN32
        HANDLE h = reinterpret_cast<HANDLE>(dup_handle);
        if (h == nullptr || h == INVALID_HANDLE_VALUE) {
            throw error("exl3 loader: invalid verified handle " + display_path);
        }
        m->fh_ = h;
        BY_HANDLE_FILE_INFORMATION bfi{};
        if (!GetFileInformationByHandle(m->fh_, &bfi)) {
            throw error("exl3 loader: cannot query verified handle " + display_path);
        }
        const uint64_t vol = static_cast<uint64_t>(bfi.dwVolumeSerialNumber);
        const uint64_t idx = (static_cast<uint64_t>(bfi.nFileIndexHigh) << 32) |
                             static_cast<uint64_t>(bfi.nFileIndexLow);
        const uint64_t sz  = (static_cast<uint64_t>(bfi.nFileSizeHigh) << 32) |
                             static_cast<uint64_t>(bfi.nFileSizeLow);
        if (vol != expected_dev_or_vol || idx != expected_ino_or_idx || sz != expected_size || sz == 0) {
            throw error("exl3 loader: verified handle identity mismatch " + display_path);
        }
        m->size_ = sz;
        m->mh_   = CreateFileMappingW(m->fh_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m->mh_) {
            throw error("exl3 loader: CreateFileMapping failed for verified " + display_path);
        }
        m->data_ = static_cast<const uint8_t *>(MapViewOfFile(m->mh_, FILE_MAP_READ, 0, 0, 0));
        if (!m->data_) {
            throw error("exl3 loader: MapViewOfFile failed for verified " + display_path);
        }
#else
        if (dup_handle < 0) {
            throw error("exl3 loader: invalid verified descriptor " + display_path);
        }
        m->fd_ = static_cast<int>(dup_handle);
        struct stat st{};
        if (::fstat(m->fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
            throw error("exl3 loader: verified descriptor not regular " + display_path);
        }
        if (static_cast<uint64_t>(st.st_dev) != expected_dev_or_vol ||
            static_cast<uint64_t>(st.st_ino) != expected_ino_or_idx ||
            static_cast<uint64_t>(st.st_size) != expected_size || st.st_size <= 0) {
            throw error("exl3 loader: verified descriptor identity mismatch " + display_path);
        }
        m->size_ = static_cast<uint64_t>(st.st_size);
        void * p = ::mmap(nullptr, static_cast<size_t>(m->size_), PROT_READ, MAP_PRIVATE, m->fd_, 0);
        if (p == MAP_FAILED) {
            throw error("exl3 loader: mmap failed for verified " + display_path);
        }
        m->data_ = static_cast<const uint8_t *>(p);
#endif
        return m;
    }

    static std::unique_ptr<shard_mapping> open(const std::string & path) {
        auto m = std::unique_ptr<shard_mapping>(new shard_mapping());
        m->path_ = path;
#ifdef _WIN32
        const std::wstring wp = widen_utf8(path);
        m->fh_ = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
        if (m->fh_ == INVALID_HANDLE_VALUE) {
            throw error("exl3 loader: cannot open shard " + path);
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(m->fh_, &sz) || sz.QuadPart <= 0) {
            throw error("exl3 loader: invalid shard size " + path);
        }
        m->size_ = static_cast<uint64_t>(sz.QuadPart);
        m->mh_   = CreateFileMappingW(m->fh_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m->mh_) {
            throw error("exl3 loader: CreateFileMapping failed for " + path);
        }
        m->data_ = static_cast<const uint8_t *>(MapViewOfFile(m->mh_, FILE_MAP_READ, 0, 0, 0));
        if (!m->data_) {
            throw error("exl3 loader: MapViewOfFile failed for " + path);
        }
#else
        m->fd_ = ::open(path.c_str(), O_RDONLY);
        if (m->fd_ < 0) {
            throw error("exl3 loader: cannot open shard " + path);
        }
        struct stat st{};
        if (::fstat(m->fd_, &st) != 0 || st.st_size <= 0) {
            throw error("exl3 loader: invalid shard size " + path);
        }
        m->size_ = static_cast<uint64_t>(st.st_size);
        void * p = ::mmap(nullptr, static_cast<size_t>(m->size_), PROT_READ, MAP_PRIVATE, m->fd_, 0);
        if (p == MAP_FAILED) {
            throw error("exl3 loader: mmap failed for " + path);
        }
        m->data_ = static_cast<const uint8_t *>(p);
#endif
        return m;
    }

    ~shard_mapping() {
#ifdef _WIN32
        if (data_) UnmapViewOfFile(data_);
        if (mh_) CloseHandle(mh_);
        if (fh_ != INVALID_HANDLE_VALUE) CloseHandle(fh_);
#else
        if (data_) ::munmap(const_cast<uint8_t *>(data_), static_cast<size_t>(size_));
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    const uint8_t * data() const { return data_; }
    uint64_t        size() const { return size_; }
    const std::string & path() const { return path_; }
#if !defined(_WIN32)
    int             fd() const noexcept { return fd_; }
#endif

private:
    shard_mapping() = default;
    std::string     path_;
    const uint8_t * data_ = nullptr;
    uint64_t        size_ = 0;
#ifdef _WIN32
    HANDLE fh_ = INVALID_HANDLE_VALUE;
    HANDLE mh_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// ---- Clean-room recursive-descent JSON parser (config.json / safetensors header) ----
struct jval {
    enum kind_t : uint8_t { k_null, k_bool, k_num, k_str, k_arr, k_obj } kind = k_null;
    bool                         b = false;
    double                       d = 0.0;
    int64_t                      i = 0;
    bool                         is_int = false;
    std::string                  s;
    std::vector<jval>            arr;
    std::map<std::string, jval>  obj;

    const jval * get(const std::string & key) const {
        if (kind != k_obj) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    bool is_num() const { return kind == k_num; }
    bool is_str() const { return kind == k_str; }
    bool is_bool() const { return kind == k_bool; }
    bool is_arr() const { return kind == k_arr; }
    bool is_obj() const { return kind == k_obj; }
};

class jparser {
public:
    jparser(const char * p, size_t n) : p_(p), end_(p + n) {}

    jval parse() {
        skip_ws();
        jval v = parse_val(0);
        skip_ws();
        return v;
    }

private:
    const char * p_;
    const char * end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    char peek() const { return p_ < end_ ? *p_ : '\0'; }

    std::string parse_str() {
        if (p_ >= end_ || *p_ != '"') throw error("exl3 json: expected string");
        ++p_;
        std::string out;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= end_) throw error("exl3 json: truncated escape");
                const char e = *p_++;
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
                        if (end_ - p_ < 4) throw error("exl3 json: truncated \\u escape");
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = *p_++;
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else throw error("exl3 json: invalid hex escape");
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xc0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
                        } else {
                            out.push_back(static_cast<char>(0xe0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw error("exl3 json: unterminated string");
    }

    jval parse_val(int depth) {
        if (depth > 64) throw error("exl3 json: nesting too deep");
        skip_ws();
        if (p_ >= end_) throw error("exl3 json: unexpected EOF");
        const char c = *p_;
        if (c == '"') {
            jval v;
            v.kind = jval::k_str;
            v.s    = parse_str();
            return v;
        }
        if (c == '{') {
            ++p_;
            jval v;
            v.kind = jval::k_obj;
            skip_ws();
            if (peek() == '}') {
                ++p_;
                return v;
            }
            for (;;) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (peek() != ':') throw error("exl3 json: expected ':'");
                ++p_;
                v.obj.emplace(std::move(k), parse_val(depth + 1));
                skip_ws();
                if (peek() == ',') {
                    ++p_;
                    continue;
                }
                if (peek() == '}') {
                    ++p_;
                    return v;
                }
                throw error("exl3 json: expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p_;
            jval v;
            v.kind = jval::k_arr;
            skip_ws();
            if (peek() == ']') {
                ++p_;
                return v;
            }
            for (;;) {
                v.arr.push_back(parse_val(depth + 1));
                skip_ws();
                if (peek() == ',') {
                    ++p_;
                    continue;
                }
                if (peek() == ']') {
                    ++p_;
                    return v;
                }
                throw error("exl3 json: expected ',' or ']'");
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            jval v;
            v.kind = jval::k_bool;
            v.b    = true;
            return v;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            jval v;
            v.kind = jval::k_bool;
            v.b    = false;
            return v;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return jval{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char * s0 = p_;
            bool is_float   = false;
            if (*p_ == '-') ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ < end_ && *p_ == '.') {
                is_float = true;
                ++p_;
                while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            }
            if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
                is_float = true;
                ++p_;
                if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
                while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            }
            std::string num_s(s0, p_);
            jval v;
            v.kind   = jval::k_num;
            v.d      = std::strtod(num_s.c_str(), nullptr);
            v.is_int = !is_float;
            v.i      = !is_float ? std::strtoll(num_s.c_str(), nullptr, 10) : static_cast<int64_t>(v.d);
            return v;
        }
        throw error(std::string("exl3 json: unexpected char '") + c + "'");
    }
};

// Fast dedicated safetensors header parser: extracts {name -> (dtype, shape, off0, off1)}
// without constructing a giant DOM tree across 192K+ tensors.
struct st_entry {
    uint32_t             part = 0;
    uint32_t             ggml_type = T_COUNT;
    std::vector<int64_t> shape;      // PyTorch order as stored in safetensors
    uint64_t             file_off = 0;
    uint64_t             nbytes   = 0;
    const uint8_t      * data     = nullptr;
};

uint32_t safetensors_dtype_to_ggml(const std::string & dt) {
    if (dt == "F32")  return T_F32;
    if (dt == "F16")  return T_F16;
    if (dt == "BF16") return T_BF16;
    if (dt == "I8")   return T_I8;
    if (dt == "I16")  return T_I16;
    if (dt == "I32")  return T_I32;
    if (dt == "I64")  return T_I64;
    if (dt == "F64")  return T_F64;
    if (dt == "F8_E4M3") return T_F8_E4M3;
    return T_COUNT;
}

void parse_safetensors_header(const shard_mapping & shard, uint32_t part_idx,
                              std::unordered_map<std::string, st_entry> & out) {
    if (shard.size() < 8u) throw error("exl3 safetensors: truncated header in " + shard.path());
    uint64_t hlen = 0;
    std::memcpy(&hlen, shard.data(), 8u);
    if (hlen == 0u || hlen > (256ull << 20) || 8u + hlen > shard.size()) {
        throw error("exl3 safetensors: invalid header length in " + shard.path());
    }
    const uint64_t data_base = 8u + hlen;
    const char * p           = reinterpret_cast<const char *>(shard.data() + 8u);
    const char * end         = p + hlen;

    auto skip_ws = [&]() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (p >= end || *p != '"') throw error("exl3 safetensors: expected string in " + shard.path());
        ++p;
        const char * s0 = p;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p < end) ++p;
            } else {
                ++p;
            }
        }
        if (p >= end) throw error("exl3 safetensors: unterminated string in " + shard.path());
        std::string res(s0, p);
        ++p;
        return res;
    };
    auto skip_json = [&](auto & self) -> void {
        skip_ws();
        if (p >= end) return;
        if (*p == '"') { (void)read_str(); return; }
        if (*p == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return; }
            for (;;) {
                (void)read_str();
                skip_ws();
                if (p < end && *p == ':') ++p;
                self(self);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return; }
                throw error("exl3 safetensors: malformed object in " + shard.path());
            }
        }
        if (*p == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return; }
            for (;;) {
                self(self);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return; }
                throw error("exl3 safetensors: malformed array in " + shard.path());
            }
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
    };
    auto read_u64 = [&]() -> uint64_t {
        skip_ws();
        if (p >= end || (*p < '0' || *p > '9')) throw error("exl3 safetensors: expected integer in " + shard.path());
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10u + static_cast<uint64_t>(*p++ - '0');
        }
        return v;
    };

    skip_ws();
    if (p >= end || *p != '{') throw error("exl3 safetensors: header must be JSON object in " + shard.path());
    ++p;
    skip_ws();
    if (p < end && *p == '}') return;

    for (;;) {
        std::string tname = read_str();
        skip_ws();
        if (p >= end || *p != ':') throw error("exl3 safetensors: expected ':' in " + shard.path());
        ++p;
        if (tname == "__metadata__") {
            skip_json(skip_json);
        } else {
            skip_ws();
            if (p >= end || *p != '{') throw error("exl3 safetensors: expected tensor object in " + shard.path());
            ++p;
            st_entry ent{};
            ent.part = part_idx;
            uint64_t off0 = 0, off1 = 0;
            bool has_offs = false;
            skip_ws();
            if (p < end && *p != '}') {
                for (;;) {
                    std::string fkey = read_str();
                    skip_ws();
                    if (p >= end || *p != ':') throw error("exl3 safetensors: expected ':'");
                    ++p;
                    if (fkey == "dtype") {
                        ent.ggml_type = safetensors_dtype_to_ggml(read_str());
                    } else if (fkey == "shape") {
                        skip_ws();
                        if (p >= end || *p != '[') throw error("exl3 safetensors: expected '[' for shape");
                        ++p;
                        skip_ws();
                        if (p < end && *p != ']') {
                            for (;;) {
                                ent.shape.push_back(static_cast<int64_t>(read_u64()));
                                skip_ws();
                                if (p < end && *p == ',') { ++p; continue; }
                                if (p < end && *p == ']') { ++p; break; }
                                throw error("exl3 safetensors: bad shape array");
                            }
                        } else if (p < end) {
                            ++p;
                        }
                    } else if (fkey == "data_offsets") {
                        skip_ws();
                        if (p >= end || *p != '[') throw error("exl3 safetensors: expected '[' for data_offsets");
                        ++p;
                        off0 = read_u64();
                        skip_ws();
                        if (p >= end || *p != ',') throw error("exl3 safetensors: expected ',' in data_offsets");
                        ++p;
                        off1 = read_u64();
                        skip_ws();
                        if (p >= end || *p != ']') throw error("exl3 safetensors: expected ']' in data_offsets");
                        ++p;
                        has_offs = true;
                    } else {
                        skip_json(skip_json);
                    }
                    skip_ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; break; }
                    throw error("exl3 safetensors: malformed tensor entry in " + shard.path());
                }
            } else if (p < end) {
                ++p;
            }
            if (!has_offs || off1 < off0 || data_base + off1 > shard.size()) {
                throw error("exl3 safetensors: out-of-range offsets for " + tname + " in " + shard.path());
            }
            ent.file_off = data_base + off0;
            ent.nbytes   = off1 - off0;
            ent.data     = shard.data() + ent.file_off;
            out.emplace(std::move(tname), std::move(ent));
        }
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == '}') break;
        throw error("exl3 safetensors: malformed top-level header in " + shard.path());
    }
}

std::string read_env_str(const char * name) {
    if (!name || !*name) return {};
#ifdef _WIN32
    char buf[256];
    const DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0u) return {};
    if (n < static_cast<DWORD>(sizeof(buf))) return std::string(buf, static_cast<size_t>(n));
    std::string out(static_cast<size_t>(n), '\0');
    const DWORD n2 = GetEnvironmentVariableA(name, &out[0], n);
    out.resize(static_cast<size_t>(n2));
    return out;
#else
    const char * v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
#endif
}

struct exl3_view_backing final : exl3_backing {
    std::vector<std::unique_ptr<shard_mapping>> shards;
    std::deque<exl3_tensor_desc>                descs;
    exl3_companions_desc                        companions;

    void release_shard_range_cache(uint32_t part, uint64_t off, uint64_t len) noexcept override {
        if (part >= shards.size() || !shards[part] || len == 0u) return;
        const shard_mapping & sm = *shards[part];
        if (!sm.data() || off > UINT64_MAX - len || off >= sm.size()) return;
        const uint64_t clamped_len = std::min<uint64_t>(len, sm.size() - off);
#if defined(__linux__)
        const long pg_l = ::sysconf(_SC_PAGESIZE);
        const uint64_t pg = (pg_l > 0) ? static_cast<uint64_t>(pg_l) : 4096ull;
        const uint64_t rem = off % pg;
        const uint64_t skip = (rem == 0u) ? 0ull : (pg - rem);
        if (skip >= clamped_len) return;
        const uint64_t begin = off + skip;
        const uint64_t end   = ((off + clamped_len) / pg) * pg;
        if (end <= begin || end > sm.size()) return;
        const uint64_t span = end - begin;
        (void) ::madvise(const_cast<uint8_t *>(sm.data() + begin), static_cast<size_t>(span), MADV_DONTNEED);
        if (sm.fd() >= 0 && end <= static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
            (void) ::posix_fadvise(sm.fd(), static_cast<off_t>(begin), static_cast<off_t>(span), POSIX_FADV_DONTNEED);
        }
#elif defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const uint64_t pg = si.dwPageSize ? static_cast<uint64_t>(si.dwPageSize) : 4096ull;
        const uint64_t rem = off % pg;
        const uint64_t skip = (rem == 0u) ? 0ull : (pg - rem);
        if (skip >= clamped_len) return;
        const uint64_t begin = off + skip;
        const uint64_t end   = ((off + clamped_len) / pg) * pg;
        if (end <= begin || end > sm.size()) return;
        (void) ::VirtualUnlock(const_cast<uint8_t *>(sm.data() + begin), static_cast<SIZE_T>(end - begin));
#else
        (void) clamped_len;
#endif
    }

    void release_all_shard_caches() noexcept override {
        for (const auto & sp : shards) {
            if (!sp || !sp->data() || sp->size() == 0u) continue;
#if defined(__linux__)
            (void) ::madvise(const_cast<uint8_t *>(sp->data()), static_cast<size_t>(sp->size()), MADV_DONTNEED);
            if (sp->fd() >= 0) {
                (void) ::posix_fadvise(sp->fd(), 0, 0, POSIX_FADV_DONTNEED);
            }
#elif defined(_WIN32)
            (void) ::VirtualUnlock(const_cast<uint8_t *>(sp->data()), static_cast<SIZE_T>(sp->size()));
#endif
        }
    }
};

uint32_t j_u32(const jval & obj, const char * key, uint32_t def = 0u) {
    const jval * v = obj.get(key);
    if (!v || !v->is_num()) return def;
    return v->d < 0.0 ? def : static_cast<uint32_t>(v->is_int ? v->i : static_cast<int64_t>(v->d));
}

uint64_t j_u64(const jval & obj, const char * key, uint64_t def = 0u) {
    const jval * v = obj.get(key);
    if (!v || !v->is_num()) return def;
    return v->d < 0.0 ? def : static_cast<uint64_t>(v->is_int ? v->i : static_cast<int64_t>(v->d));
}

int32_t j_i32(const jval & obj, const char * key, int32_t def = -1) {
    const jval * v = obj.get(key);
    if (!v || !v->is_num()) return def;
    return static_cast<int32_t>(v->is_int ? v->i : static_cast<int64_t>(v->d));
}

float j_f32(const jval & obj, const char * key, float def = 0.0f) {
    const jval * v = obj.get(key);
    if (!v || !v->is_num()) return def;
    return static_cast<float>(v->d);
}

std::vector<uint32_t> j_u32_arr(const jval & obj, const char * key) {
    std::vector<uint32_t> out;
    const jval * v = obj.get(key);
    if (!v || !v->is_arr()) return out;
    out.reserve(v->arr.size());
    for (const auto & e : v->arr) {
        if (e.is_num() && e.d >= 0.0) {
            out.push_back(static_cast<uint32_t>(e.is_int ? e.i : static_cast<int64_t>(e.d)));
        }
    }
    return out;
}

bool is_ds4_exl3_config(const jval & cfg) {
    const jval * qc = cfg.get("quantization_config");
    if (!qc || !qc->is_obj()) return false;
    const jval * qm = qc->get("quant_method");
    if (!qm || !qm->is_str() || qm->s != "exl3") return false;
    const jval * mt = cfg.get("model_type");
    if (mt && mt->is_str() && (mt->s == "deepseek_v41" || mt->s == "deepseek_v41_text")) return true;
    const jval * archs = cfg.get("architectures");
    if (archs && archs->is_arr()) {
        for (const auto & a : archs->arr) {
            if (a.is_str() && a.s.find("DeepseekV41") != std::string::npos) return true;
        }
    }
    return false;
}

}  // namespace

bool exl3_safetensors_resolve_dir(const std::string & path, std::string & dir_out) {
    dir_out.clear();
    if (path.empty()) return false;
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    fs::path dir;
    if (fs::is_directory(p, ec) && !ec) {
        dir = p;
    } else if (fs::is_regular_file(p, ec) && !ec) {
        const std::string fn = p.filename().u8string();
        if (fn == "config.json" || fn == "model.safetensors.index.json" || fn == "model.safetensors" ||
            fn == "exl3_k_map.json") {
            dir = p.parent_path();
        } else {
            return false;
        }
    } else {
        return false;
    }

    const fs::path cfg_p = dir / "config.json";
    if (!fs::is_regular_file(cfg_p, ec) || ec) return false;
    const bool has_idx = fs::is_regular_file(dir / "model.safetensors.index.json", ec) && !ec;
    const bool has_one = fs::is_regular_file(dir / "model.safetensors", ec) && !ec;
    if (!has_idx && !has_one) return false;

    std::string cfg_txt;
    if (!read_file_bytes(cfg_p.u8string(), cfg_txt, 4ull << 20)) return false;
    try {
        jparser jp(cfg_txt.data(), cfg_txt.size());
        const jval cfg = jp.parse();
        if (!is_ds4_exl3_config(cfg)) return false;
    } catch (...) {
        return false;
    }
    dir_out = dir.u8string();
    return true;
}

struct exl3_view_builder {
    gguf_model_file   & m;
    exl3_view_backing & bk;

    void put_kv(gguf_kv kv) {
        auto it = m.kv_index_.find(kv.key);
        if (it != m.kv_index_.end()) {
            m.kvs_[it->second] = std::move(kv);
        } else {
            m.kv_index_[kv.key] = m.kvs_.size();
            m.kvs_.push_back(std::move(kv));
        }
    }
    void add_str(const std::string & k, const std::string & v) {
        gguf_kv kv; kv.key = k; kv.type = gv::str; kv.s = v;
        put_kv(std::move(kv));
    }
    void add_bool(const std::string & k, bool v) {
        gguf_kv kv; kv.key = k; kv.type = gv::boolean; kv.u = v ? 1u : 0u;
        put_kv(std::move(kv));
    }
    void add_u32(const std::string & k, uint32_t v) {
        gguf_kv kv; kv.key = k; kv.type = gv::u32; kv.u = v;
        put_kv(std::move(kv));
    }
    void add_f32(const std::string & k, float v) {
        gguf_kv kv; kv.key = k; kv.type = gv::f32; kv.f = static_cast<double>(v);
        put_kv(std::move(kv));
    }
    void add_u32_arr(const std::string & k, const std::vector<uint32_t> & vals) {
        gguf_kv kv;
        kv.key      = k;
        kv.type     = gv::arr;
        kv.arr_type = gv::u32;
        kv.n        = vals.size();
        kv.raw.resize(vals.size() * sizeof(uint32_t));
        for (size_t i = 0; i < vals.size(); ++i) {
            std::memcpy(kv.raw.data() + i * sizeof(uint32_t), &vals[i], sizeof(uint32_t));
        }
        put_kv(std::move(kv));
    }
    void add_i32_arr(const std::string & k, const std::vector<int32_t> & vals) {
        gguf_kv kv;
        kv.key      = k;
        kv.type     = gv::arr;
        kv.arr_type = gv::i32;
        kv.n        = vals.size();
        kv.raw.resize(vals.size() * sizeof(int32_t));
        if (!vals.empty()) {
            std::memcpy(kv.raw.data(), vals.data(), vals.size() * sizeof(int32_t));
        }
        put_kv(std::move(kv));
    }
    void add_str_arr(const std::string & k, std::vector<std::string> vals) {
        gguf_kv kv;
        kv.key      = k;
        kv.type     = gv::arr;
        kv.arr_type = gv::str;
        kv.n        = vals.size();
        kv.strs     = std::move(vals);
        put_kv(std::move(kv));
    }
    void add_tensor(gguf_tensor t) {
        m.tensor_index_[t.name] = m.tensors_.size();
        m.data_bytes_ += t.nbytes;
        m.tensors_.push_back(std::move(t));
    }

    static std::unique_ptr<gguf_model_file> build(
        const std::string & dir,
        const std::function<bool(const std::string &, std::string &, size_t)> & read_file_fn,
        const std::function<std::unique_ptr<shard_mapping>(const std::string &)> & open_shard_fn,
        const std::function<std::unique_ptr<shard_mapping>(const std::string &)> & try_open_optional_shard_fn);

    static bool inspect_companions(const gguf_model_file & model, exl3_companions_desc & out) {
        out = {};
        if (!model.exl3_) return false;
        const auto * bk = dynamic_cast<const exl3_view_backing *>(model.exl3_.get());
        if (!bk) return false;
        out = bk->companions;
        return true;
    }
};

bool exl3_parse_mtp_quant(const char * spec, bool allow_off, exl3_mtp_quant_policy & out,
                          std::string * err_out) {
    out = {};
    out.requested = false;
    out.ggml_type = T_EXL3;
    out.tag       = "exl3";
    if (err_out) err_out->clear();
    if (spec == nullptr || *spec == '\0') return true;
    std::string s(spec);
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "none" || s == "off" || s == "0" || s == "exl3") {
        if (allow_off) return true;
        if (err_out) {
            *err_out = "DS4_MTP_QUANT=" + s +
                       " not supported when explicit quant required (use mxfp4, q2_k, iq2_xxs, iq2_xs, iq2_s, "
                       "iq3_xxs, iq3_s, q3_k, or iq4_xs)";
        }
        return false;
    }
    if (s == "mxfp4" || s == "4") {
        out = {true, T_MXFP4, "mxfp4"};
        return true;
    }
    if (s == "q2_k" || s == "q2") {
        out = {true, T_Q2_K, "q2_k"};
        return true;
    }
    if (s == "iq2_xxs" || s == "iq2") {
        out = {true, T_IQ2_XXS, "iq2_xxs"};
        return true;
    }
    if (s == "iq2_xs") {
        out = {true, T_IQ2_XS, "iq2_xs"};
        return true;
    }
    if (s == "iq2_s") {
        out = {true, T_IQ2_S, "iq2_s"};
        return true;
    }
    if (s == "iq3_xxs") {
        out = {true, T_IQ3_XXS, "iq3_xxs"};
        return true;
    }
    if (s == "iq3_s") {
        out = {true, T_IQ3_S, "iq3_s"};
        return true;
    }
    if (s == "q3_k" || s == "q3") {
        out = {true, T_Q3_K, "q3_k"};
        return true;
    }
    if (s == "iq4_xs") {
        out = {true, T_IQ4_XS, "iq4_xs"};
        return true;
    }
    if (err_out) {
        *err_out = "DS4_MTP_QUANT=" + s +
                   " not supported (use mxfp4, q2_k, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, q3_k, or iq4_xs)";
    }
    return false;
}

bool exl3_inspect_companions(const gguf_model_file & model, exl3_companions_desc & out) {
    return exl3_view_builder::inspect_companions(model, out);
}

std::unique_ptr<gguf_model_file> exl3_view_builder::build(
    const std::string & dir,
    const std::function<bool(const std::string &, std::string &, size_t)> & read_file_fn,
    const std::function<std::unique_ptr<shard_mapping>(const std::string &)> & open_shard_fn,
    const std::function<std::unique_ptr<shard_mapping>(const std::string &)> & try_open_optional_shard_fn) {
    std::string cfg_txt;
    if (!read_file_fn("config.json", cfg_txt, 8ull << 20)) {
        throw error(dir + ": cannot read config.json");
    }
    jparser cjp(cfg_txt.data(), cfg_txt.size());
    const jval cfg = cjp.parse();
    const jval & tc = (cfg.get("text_config") && cfg.get("text_config")->is_obj()) ? *cfg.get("text_config") : cfg;

    // 1. Discover unique shard files from model.safetensors.index.json (or single model.safetensors).
    std::vector<std::string> shard_names;
    std::string idx_txt;
    if (read_file_fn("model.safetensors.index.json", idx_txt, 128ull << 20)) {
        const std::string idx_path = join_p(dir, "model.safetensors.index.json");
        // Scan unique shard filenames in weight_map quickly without full DOM expansion.
        std::map<std::string, bool> seen;
        const size_t wm_pos = idx_txt.find("\"weight_map\"");
        if (wm_pos == std::string::npos) {
            throw error(idx_path + ": missing weight_map");
        }
        size_t pos = idx_txt.find('{', wm_pos);
        if (pos == std::string::npos) throw error(idx_path + ": malformed weight_map");
        ++pos;
        const size_t n = idx_txt.size();
        while (pos < n) {
            while (pos < n && idx_txt[pos] != '"' && idx_txt[pos] != '}') ++pos;
            if (pos >= n || idx_txt[pos] == '}') break;
            // skip key string
            ++pos;
            while (pos < n && idx_txt[pos] != '"') {
                if (idx_txt[pos] == '\\') ++pos;
                ++pos;
            }
            if (pos < n) ++pos;
            while (pos < n && idx_txt[pos] != '"') ++pos;
            if (pos >= n) break;
            ++pos;
            const size_t v0 = pos;
            while (pos < n && idx_txt[pos] != '"') {
                if (idx_txt[pos] == '\\') ++pos;
                ++pos;
            }
            std::string sf = idx_txt.substr(v0, pos - v0);
            if (pos < n) ++pos;
            if (!sf.empty() && seen.find(sf) == seen.end()) {
                seen[sf] = true;
                shard_names.push_back(std::move(sf));
            }
        }
        std::sort(shard_names.begin(), shard_names.end());
    } else {
        shard_names.push_back("model.safetensors");
    }
    if (shard_names.empty()) {
        throw error(dir + ": no safetensors shards found");
    }

    auto f = std::unique_ptr<gguf_model_file>(new gguf_model_file());
    f->path_    = dir;
    f->version_ = 3u;
    auto bk_ptr = std::make_unique<exl3_view_backing>();
    exl3_view_backing & bk = *bk_ptr;
    exl3_view_builder vb{*f, bk};

    // 2. Lazily map all backbone shards and parse only their JSON headers.
    std::unordered_map<std::string, st_entry> st_map;
    st_map.reserve(shard_names.size() * 4096u);
    bk.shards.reserve(shard_names.size() + 2u);
    std::vector<std::string> shard_rel_names;
    shard_rel_names.reserve(shard_names.size() + 2u);
    std::map<std::string, bool> loaded_shard_set;
    for (size_t i = 0; i < shard_names.size(); ++i) {
        auto sm = open_shard_fn(shard_names[i]);
        f->file_bytes_ += sm->size();
        f->part_paths_.push_back(sm->path());
        parse_safetensors_header(*sm, static_cast<uint32_t>(i), st_map);
        bk.shards.push_back(std::move(sm));
        shard_rel_names.push_back(shard_names[i]);
        loaded_shard_set[shard_names[i]] = true;
    }
    const size_t backbone_shard_count = bk.shards.size();
    f->n_backbone_files_              = f->part_paths_.size();

    // 2b. Discover and lazily map sibling Engram-BF16 shards (model-00047/00048-of-00048.safetensors,
    //     either directly in the checkpoint root or under Engram-BF16/, matching the 1214 pins).
    if (try_open_optional_shard_fn) {
        static constexpr const char * k_engram_pair[2][2] = {
            {"model-00047-of-00048.safetensors", "Engram-BF16/model-00047-of-00048.safetensors"},
            {"model-00048-of-00048.safetensors", "Engram-BF16/model-00048-of-00048.safetensors"},
        };
        for (int sidx = 0; sidx < 2; ++sidx) {
            if (loaded_shard_set.count(k_engram_pair[sidx][0]) ||
                loaded_shard_set.count(k_engram_pair[sidx][1])) {
                continue;
            }
            for (int variant = 0; variant < 2; ++variant) {
                const std::string rel = k_engram_pair[sidx][variant];
                auto sm = try_open_optional_shard_fn(rel);
                if (!sm) continue;
                const uint32_t part_idx = static_cast<uint32_t>(bk.shards.size());
                f->file_bytes_ += sm->size();
                f->part_paths_.push_back(sm->path());
                parse_safetensors_header(*sm, part_idx, st_map);
                bk.shards.push_back(std::move(sm));
                shard_rel_names.push_back(rel);
                bk.companions.engram.sibling_shards.push_back(rel);
                loaded_shard_set[rel] = true;
                break;
            }
        }
    }

    // 3. Synthesize deepseek41 GGUF metadata KVs from config.json.
    const std::string p = "deepseek41.";
    const uint32_t n_layer   = j_u32(tc, "num_hidden_layers", 40u);
    const uint32_t n_embd    = j_u32(tc, "hidden_size", 5120u);
    const uint32_t n_vocab   = j_u32(tc, "vocab_size", 129280u);
    const uint32_t n_head    = j_u32(tc, "num_attention_heads", 64u);
    const uint32_t n_kv_head = j_u32(tc, "num_key_value_heads", 1u);
    const uint32_t head_dim  = j_u32(tc, "head_dim", 512u);
    const uint32_t q_lora    = j_u32(tc, "q_lora_rank", 1280u);
    const uint32_t o_lora    = j_u32(tc, "o_lora_rank", 1024u);
    const uint32_t o_groups  = j_u32(tc, "o_groups", 8u);
    const uint32_t n_rot     = j_u32(tc, "qk_rope_head_dim", 64u);
    const uint32_t n_expert  = j_u32(tc, "n_routed_experts", 384u);
    const uint32_t n_used    = j_u32(tc, "num_experts_per_tok", 6u);
    const uint32_t n_ff      = j_u32(tc, "moe_intermediate_size", 2304u);
    const uint32_t hc_mult   = j_u32(tc, "hc_mult", 4u);

    vb.add_str("general.architecture", "deepseek41");
    vb.add_str("general.name", fs::u8path(dir).filename().u8string());
    vb.add_str("general.format", "exl3-safetensors");
    vb.add_u32(p + "block_count", n_layer);
    vb.add_u32(p + "context_length", j_u32(tc, "max_position_embeddings", 1048576u));
    vb.add_u32(p + "embedding_length", n_embd);
    vb.add_u32(p + "vocab_size", n_vocab);
    vb.add_u32(p + "attention.head_count", n_head);
    vb.add_u32(p + "attention.head_count_kv", n_kv_head);
    vb.add_u32(p + "attention.key_length", head_dim);
    vb.add_u32(p + "attention.qk_head_dim", head_dim);
    vb.add_u32(p + "attention.q_lora_rank", q_lora);
    vb.add_u32(p + "attention.output_lora_rank", o_lora);
    vb.add_u32(p + "attention.output_group_count", o_groups);
    vb.add_u32(p + "rope.dimension_count", n_rot);
    vb.add_u32(p + "attention.sliding_window", j_u32(tc, "sliding_window", 128u));
    vb.add_u32(p + "attention.indexer.head_count", j_u32(tc, "index_n_heads", 32u));
    vb.add_u32(p + "attention.indexer.key_length", j_u32(tc, "index_head_dim", 128u));
    vb.add_u32(p + "attention.indexer.top_k", j_u32(tc, "index_topk", 512u));
    vb.add_u32(p + "attention.indexer.candidate_block_size", j_u32(tc, "candidate_block_size", 8u));
    vb.add_u32(p + "attention.indexer.candidate_source_layer", j_u32(tc, "candidate_source_layer_id", 20u));
    vb.add_u32(p + "attention.indexer.candidate_top_k_blocks", j_u32(tc, "candidate_topk_blocks", 2048u));
    vb.add_u32(p + "expert_count", n_expert);
    vb.add_u32(p + "expert_used_count", n_used);
    vb.add_u32(p + "expert_feed_forward_length", n_ff);
    vb.add_u32(p + "hyper_connection.count", hc_mult);
    vb.add_u32(p + "hyper_connection.sinkhorn_iterations", j_u32(tc, "hc_sinkhorn_iters", 20u));
    vb.add_f32(p + "hyper_connection.epsilon", j_f32(tc, "hc_eps", 1e-6f));
    const auto eg_lids = j_u32_arr(tc, "engram_layer_ids");
    const bool has_exl3_engram = !eg_lids.empty() || !bk.companions.engram.sibling_shards.empty() ||
                                 tc.get("engram_max_ngram_size") != nullptr ||
                                 tc.get("engram_n_heads") != nullptr ||
                                 tc.get("engram_head_dim") != nullptr ||
                                 tc.get("engram_pad_token_id") != nullptr;
    if (has_exl3_engram) {
        vb.add_u32(p + "engram.max_ngram_size", j_u32(tc, "engram_max_ngram_size", 4u));
        vb.add_u32(p + "engram.head_count", j_u32(tc, "engram_n_heads", 8u));
        vb.add_u32(p + "engram.head_dim", j_u32(tc, "engram_head_dim", 256u));
        vb.add_u32(p + "engram.pad_token_id", j_u32(tc, "engram_pad_token_id", 2u));
    }
    vb.add_f32(p + "attention.layer_norm_rms_epsilon", j_f32(tc, "rms_norm_eps", 1e-20f));
    vb.add_f32(p + "rope.freq_base", j_f32(tc, "rope_theta", 10000.0f));
    vb.add_f32(p + "attention.compress_rope_freq_base", j_f32(tc, "compress_rope_theta", 160000.0f));
    vb.add_f32(p + "expert_weights_scale", j_f32(tc, "routed_scaling_factor", 1.5f));
    vb.add_f32(p + "swiglu_limit", j_f32(tc, "swiglu_limit", 10.0f));
    if (const jval * rs = tc.get("rope_scaling"); rs && rs->is_obj()) {
        vb.add_f32(p + "rope.scaling.factor", j_f32(*rs, "factor", 16.0f));
        vb.add_u32(p + "rope.scaling.original_context_length", j_u32(*rs, "original_max_position_embeddings", 65536u));
        vb.add_f32(p + "rope.scaling.yarn_beta_fast", j_f32(*rs, "beta_fast", 32.0f));
        vb.add_f32(p + "rope.scaling.yarn_beta_slow", j_f32(*rs, "beta_slow", 1.0f));
    }
    if (const jval * qc = cfg.get("quantization_config"); qc && qc->is_obj()) {
        vb.add_f32("exl3.avg_bits", j_f32(*qc, "avg_bits", 3.5f));
        vb.add_u32("exl3.head_bits", j_u32(*qc, "head_bits", 6u));
        if (const jval * cb = qc->get("codebook"); cb && cb->is_str()) {
            vb.add_str("exl3.codebook", cb->s);
        }
    }

    auto compress_ratios = j_u32_arr(tc, "compress_ratios");
    if (compress_ratios.size() > n_layer) compress_ratios.resize(n_layer);
    const auto kv_srcs  = j_u32_arr(tc, "kv_source_layer_ids");
    const auto idx_srcs = j_u32_arr(tc, "index_source_layer_ids");
    if (!compress_ratios.empty()) vb.add_u32_arr(p + "attention.compress_ratios", compress_ratios);
    if (!kv_srcs.empty())         vb.add_u32_arr(p + "attention.kv_source_layers", kv_srcs);
    if (!idx_srcs.empty())        vb.add_u32_arr(p + "attention.indexer.source_layers", idx_srcs);
    if (!eg_lids.empty())         vb.add_u32_arr(p + "engram.layers", eg_lids);

    // 3b. Synthesize tokenizer metadata (including DS4 EOS token 1 = <|end_of_sentence|>)
    //     and load tokenizer.json vocabulary table when present in the EXL3 directory.
    auto j_token_id = [](const jval & obj, const char * key, bool & found, uint32_t & val_out) {
        const jval * v = obj.get(key);
        if (!v) return;
        if (v->is_num() && v->d >= 0.0) {
            found   = true;
            val_out = static_cast<uint32_t>(v->is_int ? v->i : static_cast<int64_t>(v->d));
        } else if (v->is_arr() && !v->arr.empty() && v->arr[0].is_num() && v->arr[0].d >= 0.0) {
            found   = true;
            val_out = static_cast<uint32_t>(v->arr[0].is_int ? v->arr[0].i : static_cast<int64_t>(v->arr[0].d));
        }
    };
    bool     has_eos = false, has_bos = false;
    uint32_t eos_id  = 1u;  // DeepSeek-V4.1 <|end_of_sentence|>
    uint32_t bos_id  = 0u;  // DeepSeek-V4.1 <|begin_of_sentence|>
    j_token_id(tc, "eos_token_id", has_eos, eos_id);
    if (!has_eos) j_token_id(cfg, "eos_token_id", has_eos, eos_id);
    j_token_id(tc, "bos_token_id", has_bos, bos_id);
    if (!has_bos) j_token_id(cfg, "bos_token_id", has_bos, bos_id);
    if (!has_eos || !has_bos) {
        std::string gcfg_txt;
        if (read_file_fn("generation_config.json", gcfg_txt, 4ull << 20) && !gcfg_txt.empty()) {
            try {
                jparser gjp(gcfg_txt.data(), gcfg_txt.size());
                const jval gcfg = gjp.parse();
                if (!has_eos) j_token_id(gcfg, "eos_token_id", has_eos, eos_id);
                if (!has_bos) j_token_id(gcfg, "bos_token_id", has_bos, bos_id);
            } catch (...) {
            }
        }
    }
    vb.add_str("tokenizer.ggml.model", "gpt2");
    vb.add_str("tokenizer.ggml.pre", "deepseek3");
    vb.add_u32("tokenizer.ggml.eos_token_id", eos_id);
    vb.add_u32("tokenizer.ggml.bos_token_id", bos_id);
    vb.add_bool("tokenizer.ggml.add_bos_token", true);
    vb.add_bool("tokenizer.ggml.add_space_prefix", false);
    {
        std::string tok_txt;
        if (read_file_fn("tokenizer.json", tok_txt, 128ull << 20) && !tok_txt.empty()) {
            try {
                jparser tjp(tok_txt.data(), tok_txt.size());
                const jval tj = tjp.parse();
                std::vector<std::string> tokens(n_vocab);
                std::vector<int32_t>     ttypes(n_vocab, 1);
                bool                     have_any = false;
                auto name_tok = [&](int64_t id, const std::string & text, bool special) {
                    if (id >= 0 && id < static_cast<int64_t>(n_vocab)) {
                        tokens[static_cast<size_t>(id)] = text;
                        if (special) ttypes[static_cast<size_t>(id)] = 3;
                        have_any = true;
                    }
                };
                if (const jval * jm = tj.get("model"); jm && jm->is_obj()) {
                    if (const jval * jv = jm->get("vocab"); jv && jv->is_obj()) {
                        for (const auto & kv : jv->obj) {
                            if (kv.second.is_num() && kv.second.is_int) {
                                name_tok(kv.second.i, kv.first, false);
                            }
                        }
                    }
                }
                if (const jval * ja = tj.get("added_tokens"); ja && ja->is_arr()) {
                    for (const jval & at : ja->arr) {
                        const jval * jid  = at.get("id");
                        const jval * jcnt = at.get("content");
                        const jval * jsp  = at.get("special");
                        if (jid && jid->is_num() && jid->is_int && jcnt && jcnt->is_str()) {
                            name_tok(jid->i, jcnt->s, jsp && jsp->is_bool() && jsp->b);
                        }
                    }
                }
                if (have_any) {
                    vb.add_str_arr("tokenizer.ggml.tokens", std::move(tokens));
                    vb.add_i32_arr("tokenizer.ggml.token_type", ttypes);
                }
            } catch (...) {
            }
        }
    }

    // 4. Helpers to bind unquantized tensors and EXL3 trellis triples.
    auto find_st = [&](const std::string & name) -> const st_entry * {
        auto it = st_map.find(name);
        return it == st_map.end() ? nullptr : &it->second;
    };

    auto add_plain = [&](const std::string & st_name, const std::string & gguf_name, bool required) {
        const st_entry * e = find_st(st_name);
        if (!e) {
            if (required) throw error("exl3 loader: missing required tensor " + st_name);
            return;
        }
        if (e->ggml_type >= T_COUNT) {
            throw error("exl3 loader: unsupported dtype for " + st_name);
        }
        gguf_tensor gt{};
        gt.name        = gguf_name;
        gt.type        = e->ggml_type;
        gt.n_dims      = static_cast<uint32_t>(std::min<size_t>(e->shape.size(), 4u));
        gt.part        = e->part;
        gt.offset      = e->file_off;
        gt.file_offset = e->file_off;
        gt.data        = e->data;
        gt.nbytes      = e->nbytes;
        // Reverse PyTorch shape [d_outer, ..., d_inner] -> ggml ne[0]=d_inner, ...
        for (uint32_t d = 0; d < gt.n_dims; ++d) {
            gt.ne[d] = e->shape[e->shape.size() - 1u - d];
        }
        vb.add_tensor(std::move(gt));
    };

    auto parse_exl3_piece = [&](const std::string & base, uint32_t expect_k, uint32_t expect_n,
                                exl3_piece & out) -> bool {
        const st_entry * tr  = find_st(base + ".trellis");
        const st_entry * suh = find_st(base + ".suh");
        const st_entry * svh = find_st(base + ".svh");
        if (!tr || !suh || !svh) return false;
        if (tr->shape.size() != 3u || tr->ggml_type != T_I16 ||
            suh->shape.size() != 1u || suh->ggml_type != T_F16 ||
            svh->shape.size() != 1u || svh->ggml_type != T_F16) {
            throw error("exl3 loader: invalid EXL3 tensor shape/dtype at " + base);
        }
        const uint32_t k = static_cast<uint32_t>(tr->shape[0] * 16);
        const uint32_t n = static_cast<uint32_t>(tr->shape[1] * 16);
        const int64_t  s2 = tr->shape[2];
        if (k != expect_k || n != expect_n || static_cast<uint32_t>(suh->shape[0]) != k ||
            static_cast<uint32_t>(svh->shape[0]) != n || s2 <= 0 || (s2 % 8) != 0) {
            throw error("exl3 loader: EXL3 shape mismatch at " + base);
        }
        const uint32_t k2 = static_cast<uint32_t>(s2 / 8);
        if (!((k2 >= 2u && k2 <= 16u && (k2 & 1u) == 0u) || k2 == 3u || k2 == 5u || k2 == 7u)) {
            throw error("exl3 loader: unsupported EXL3 k2=" + std::to_string(k2) + " at " + base);
        }
        uint8_t cb = EXL3_CB_3INST;
        if (find_st(base + ".mul1") != nullptr) {
            cb = EXL3_CB_MUL1;
        } else if (find_st(base + ".mcg") != nullptr) {
            cb = EXL3_CB_MCG;
        }
        out.trellis       = tr->data;
        out.suh           = reinterpret_cast<const uint16_t *>(suh->data);
        out.svh           = reinterpret_cast<const uint16_t *>(svh->data);
        out.trellis_part  = tr->part;
        out.trellis_off   = tr->file_off;
        out.trellis_bytes = tr->nbytes;
        out.suh_part      = suh->part;
        out.suh_off       = suh->file_off;
        out.svh_part      = svh->part;
        out.svh_off       = svh->file_off;
        out.k2            = k2;
        out.codebook      = cb;
        return true;
    };

    auto add_exl3_single = [&](const std::string & base, const std::string & gguf_name,
                               uint32_t k, uint32_t n, bool required) {
        exl3_piece pc{};
        if (!parse_exl3_piece(base, k, n, pc)) {
            // Fall back to plain unquantized weight if present (e.g. mixed checkpoints).
            if (find_st(base + ".weight")) {
                add_plain(base + ".weight", gguf_name, required);
                return;
            }
            if (required) throw error("exl3 loader: missing EXL3 matrix " + base);
            return;
        }
        exl3_tensor_desc desc{};
        desc.n_in     = k;
        desc.n_out    = n;
        desc.n_slices = 1u;
        desc.k2       = pc.k2;
        desc.codebook = pc.codebook;
        desc.pieces.push_back(pc);
        bk.descs.push_back(std::move(desc));
        const exl3_tensor_desc * dp = &bk.descs.back();

        gguf_tensor gt{};
        gt.name        = gguf_name;
        gt.type        = T_EXL3;
        gt.n_dims      = 2u;
        gt.ne[0]       = static_cast<int64_t>(k);
        gt.ne[1]       = static_cast<int64_t>(n);
        gt.part        = pc.trellis_part;
        gt.offset      = pc.trellis_off;
        gt.file_offset = pc.trellis_off;
        gt.data        = pc.trellis;
        gt.nbytes      = pc.trellis_bytes + static_cast<uint64_t>(k + n) * sizeof(uint16_t);
        gt.exl3        = dp;
        vb.add_tensor(std::move(gt));
    };

    // 5. Bind top-level tensors.
    add_plain("embed.weight", "token_embd.weight", true);
    add_plain("norm.weight", "output_norm.weight", true);
    add_exl3_single("head", "output.weight", n_embd, n_vocab, true);

    // 6. Bind all 0..n_layer-1 trunk layers.
    const uint32_t qb_out = n_head * head_dim;
    const uint32_t oa_per = (o_groups > 0u) ? ((n_head / o_groups) * head_dim) : (n_head * head_dim);
    const uint32_t oa_tot = o_groups * o_lora;
    const uint32_t ih     = j_u32(tc, "index_n_heads", 32u);
    const uint32_t id     = j_u32(tc, "index_head_dim", 128u);

    auto has_id = [](const std::vector<uint32_t> & v, uint32_t x) {
        return std::find(v.begin(), v.end(), x) != v.end();
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string lp = "layers." + std::to_string(il) + ".";
        const std::string gp = "blk." + std::to_string(il) + ".";

        add_plain(lp + "attn_norm.weight", gp + "attn_norm.weight", true);
        add_plain(lp + "ffn_norm.weight", gp + "ffn_norm.weight", true);

        if (hc_mult > 1u) {
            add_plain(lp + "hc_attn_fn", gp + "hc_attn_fn.weight", false);
            add_plain(lp + "hc_attn_base", gp + "hc_attn_base.weight", false);
            add_plain(lp + "hc_attn_scale", gp + "hc_attn_scale.weight", false);
            add_plain(lp + "hc_ffn_fn", gp + "hc_ffn_fn.weight", false);
            add_plain(lp + "hc_ffn_base", gp + "hc_ffn_base.weight", false);
            add_plain(lp + "hc_ffn_scale", gp + "hc_ffn_scale.weight", false);
        }

        add_exl3_single(lp + "attn.wq_a", gp + "attn_q_a.weight", n_embd, q_lora, true);
        add_plain(lp + "attn.q_norm.weight", gp + "attn_q_a_norm.weight", true);
        add_exl3_single(lp + "attn.wq_b", gp + "attn_q_b.weight", q_lora, qb_out, true);
        add_exl3_single(lp + "attn.wkv", gp + "attn_kv.weight", n_embd, head_dim, true);
        add_plain(lp + "attn.kv_norm.weight", gp + "attn_kv_a_norm.weight", true);
        add_plain(lp + "attn.attn_sink", gp + "attn_sinks.weight", false);

        if (o_lora > 0u && o_groups > 0u) {
            exl3_tensor_desc oa_desc{};
            oa_desc.n_in     = oa_per;
            oa_desc.n_out    = o_lora;
            oa_desc.n_slices = o_groups;
            oa_desc.pieces.resize(o_groups);
            uint64_t total_b = 0;
            bool ok_oa       = true;
            for (uint32_t gi = 0; gi < o_groups; ++gi) {
                const std::string sb = lp + "attn.wo_a.slice." + std::to_string(gi);
                if (!parse_exl3_piece(sb, oa_per, o_lora, oa_desc.pieces[gi])) {
                    ok_oa = false;
                    break;
                }
                total_b += oa_desc.pieces[gi].trellis_bytes +
                           static_cast<uint64_t>(oa_per + o_lora) * sizeof(uint16_t);
            }
            if (ok_oa) {
                oa_desc.k2       = oa_desc.pieces[0].k2;
                oa_desc.codebook = oa_desc.pieces[0].codebook;
                bk.descs.push_back(std::move(oa_desc));
                const exl3_tensor_desc * dp = &bk.descs.back();
                gguf_tensor gt{};
                gt.name        = gp + "attn_output_a.weight";
                gt.type        = T_EXL3;
                gt.n_dims      = 2u;
                gt.ne[0]       = static_cast<int64_t>(oa_per);
                gt.ne[1]       = static_cast<int64_t>(oa_tot);
                gt.part        = dp->pieces[0].trellis_part;
                gt.offset      = dp->pieces[0].trellis_off;
                gt.file_offset = dp->pieces[0].trellis_off;
                gt.data        = dp->pieces[0].trellis;
                gt.nbytes      = total_b;
                gt.exl3        = dp;
                vb.add_tensor(std::move(gt));
                add_exl3_single(lp + "attn.wo_b", gp + "attn_output_b.weight", oa_tot, n_embd, true);
            } else {
                add_exl3_single(lp + "attn.wo", gp + "attn_output.weight", n_head * head_dim, n_embd, true);
            }
        } else {
            add_exl3_single(lp + "attn.wo", gp + "attn_output.weight", n_head * head_dim, n_embd, true);
        }

        if (has_id(kv_srcs, il)) {
            add_plain(lp + "attn.compressor.norm.weight", gp + "attn_compressor_norm.weight", false);
            add_exl3_single(lp + "attn.compressor.wgate", gp + "attn_compressor_gate.weight", n_embd, head_dim, false);
            add_exl3_single(lp + "attn.compressor.wkv", gp + "attn_compressor_kv.weight", n_embd, head_dim, false);
        }
        if (has_id(idx_srcs, il)) {
            add_plain(lp + "attn.indexer.k_norm.weight", gp + "indexer.k_norm.weight", false);
            add_plain(lp + "attn.indexer.weights_proj.weight", gp + "indexer.proj.weight", true);
            add_plain(lp + "attn.indexer.wk.weight", gp + "indexer.attn_k.weight", false);
            add_exl3_single(lp + "attn.indexer.wq_b", gp + "indexer.attn_q_b.weight", q_lora, ih * id, true);
        }
        if (has_id(eg_lids, il)) {
            if (const st_entry * wkv_tr = find_st(lp + "engram.wkv.trellis");
                wkv_tr && wkv_tr->shape.size() == 3u && wkv_tr->shape[0] > 0 && wkv_tr->shape[1] > 0) {
                add_exl3_single(lp + "engram.wkv", gp + "engram_kv.weight",
                                static_cast<uint32_t>(wkv_tr->shape[0] * 16),
                                static_cast<uint32_t>(wkv_tr->shape[1] * 16), false);
            } else {
                add_plain(lp + "engram.wkv.weight", gp + "engram_kv.weight", false);
            }
            if (find_st(lp + "engram.gate.weight") != nullptr) {
                add_plain(lp + "engram.gate.weight", gp + "engram_gate.weight", false);
            } else {
                add_plain(lp + "engram.q_weight", gp + "engram_gate.weight", false);
            }
            if (find_st(lp + "engram.embed.weight") != nullptr) {
                add_plain(lp + "engram.embed.weight", gp + "engram_embd.weight", false);
            }
        }

        // MoE router + shared experts + 3D routed experts stack.
        add_plain(lp + "ffn.gate.weight", gp + "ffn_gate_inp.weight", true);
        add_plain(lp + "ffn.gate.bias", gp + "exp_probs_b.bias", true);
        add_plain(lp + "ffn.gate.bias_vl", gp + "exp_probs_b_vl.bias", false);

        add_exl3_single(lp + "ffn.shared_experts.w1", gp + "ffn_gate_shexp.weight", n_embd, n_ff, true);
        add_exl3_single(lp + "ffn.shared_experts.w3", gp + "ffn_up_shexp.weight", n_embd, n_ff, true);
        add_exl3_single(lp + "ffn.shared_experts.w2", gp + "ffn_down_shexp.weight", n_ff, n_embd, true);

        auto add_exl3_experts = [&](const char * w_suf, const std::string & gguf_name, uint32_t k, uint32_t n) {
            exl3_tensor_desc ed{};
            ed.n_in     = k;
            ed.n_out    = n;
            ed.n_slices = n_expert;
            ed.pieces.resize(n_expert);
            uint64_t total_b = 0;
            uint32_t common_k2 = 0;
            bool mixed_k2 = false;
            for (uint32_t e = 0; e < n_expert; ++e) {
                const std::string eb = lp + "ffn.experts." + std::to_string(e) + "." + w_suf;
                if (!parse_exl3_piece(eb, k, n, ed.pieces[e])) {
                    throw error("exl3 loader: missing routed expert EXL3 tensor " + eb);
                }
                if (e == 0u) common_k2 = ed.pieces[e].k2;
                else if (ed.pieces[e].k2 != common_k2) mixed_k2 = true;
                total_b += ed.pieces[e].trellis_bytes + static_cast<uint64_t>(k + n) * sizeof(uint16_t);
            }
            ed.k2       = mixed_k2 ? 0u : common_k2;
            ed.codebook = ed.pieces[0].codebook;
            bk.descs.push_back(std::move(ed));
            const exl3_tensor_desc * dp = &bk.descs.back();

            gguf_tensor gt{};
            gt.name        = gguf_name;
            gt.type        = T_EXL3;
            gt.n_dims      = 3u;
            gt.ne[0]       = static_cast<int64_t>(k);
            gt.ne[1]       = static_cast<int64_t>(n);
            gt.ne[2]       = static_cast<int64_t>(n_expert);
            gt.part        = dp->pieces[0].trellis_part;
            gt.offset      = dp->pieces[0].trellis_off;
            gt.file_offset = dp->pieces[0].trellis_off;
            gt.data        = dp->pieces[0].trellis;
            gt.nbytes      = total_b;
            gt.exl3        = dp;
            vb.add_tensor(std::move(gt));
        };
        add_exl3_experts("w1", gp + "ffn_gate_exps.weight", n_embd, n_ff);
        add_exl3_experts("w3", gp + "ffn_up_exps.weight", n_embd, n_ff);
        add_exl3_experts("w2", gp + "ffn_down_exps.weight", n_ff, n_embd);
    }

    // 7. Bind companion metadata & zero-copy descriptors outside gguf_model_file::tensors_
    //    (keeping inspect_model() unmapped_tensors == 0 while exposing full Engram-BF16,
    //     in-shard mtp.* + DS4_MTP_QUANT, and vision.*/aligner.* bindings).
    auto make_plain_view = [&](const std::string & st_name, exl3_plain_tensor & out, bool required) -> bool {
        const st_entry * e = find_st(st_name);
        if (!e) {
            if (required) throw error("exl3 loader: missing required companion tensor " + st_name);
            return false;
        }
        if (e->ggml_type >= T_COUNT) {
            throw error("exl3 loader: unsupported dtype for companion tensor " + st_name);
        }
        out.name      = st_name;
        out.ggml_type = e->ggml_type;
        out.part      = e->part;
        out.file_off  = e->file_off;
        out.nbytes    = e->nbytes;
        out.data      = e->data;
        out.shape     = e->shape;
        return true;
    };

    auto make_matrix_ref = [&](const std::string & base, uint32_t k, uint32_t n, exl3_matrix_ref & out,
                               bool required) -> bool {
        out = {};
        exl3_piece pc{};
        if (parse_exl3_piece(base, k, n, pc)) {
            exl3_tensor_desc desc{};
            desc.n_in     = k;
            desc.n_out    = n;
            desc.n_slices = 1u;
            desc.k2       = pc.k2;
            desc.codebook = pc.codebook;
            desc.pieces.push_back(pc);
            bk.descs.push_back(std::move(desc));
            out.exl3 = &bk.descs.back();
            return true;
        }
        if (make_plain_view(base + ".weight", out.plain, false)) {
            return true;
        }
        if (required) throw error("exl3 loader: missing companion matrix " + base);
        return false;
    };

    // 7a. Engram-BF16 companion table descriptors (sibling 47/48 or in-shard).
    for (uint32_t il : eg_lids) {
        const std::string lp = "layers." + std::to_string(il) + ".";
        exl3_engram_layer_binding eb{};
        eb.layer_id = il;
        const bool has_emb = make_plain_view(lp + "engram.embed.weight", eb.embed_weight, false);
        (void) make_plain_view(lp + "engram.embed.scale", eb.embed_scale, false);
        (void) make_plain_view(lp + "engram.q_weight", eb.q_weight, false);
        (void) make_plain_view(lp + "engram.k_weight", eb.k_weight, false);
        (void) make_plain_view(lp + "engram.gate.weight", eb.gate_weight, false);
        if (has_emb) {
            eb.shard_part         = eb.embed_weight.part;
            eb.from_sibling_shard = (eb.shard_part >= static_cast<uint32_t>(backbone_shard_count));
            if (eb.shard_part < shard_rel_names.size()) {
                eb.shard_rel_path = shard_rel_names[eb.shard_part];
            }
            bk.companions.engram.layers.push_back(std::move(eb));
        }
    }
    vb.add_u32("exl3.engram.sibling_shard_count",
               static_cast<uint32_t>(bk.companions.engram.sibling_shards.size()));
    vb.add_u32("exl3.engram.bound_count", static_cast<uint32_t>(bk.companions.engram.layers.size()));

    // 7b. In-shard MTP (DSpark) drafter layers + DS4_MTP_QUANT policy.
    {
        const std::string mtp_q_env = read_env_str("DS4_MTP_QUANT");
        std::string qerr;
        if (!exl3_parse_mtp_quant(mtp_q_env.empty() ? nullptr : mtp_q_env.c_str(), /*allow_off=*/true,
                                  bk.companions.mtp.quant_policy, &qerr)) {
            throw error("exl3 loader: " + qerr);
        }
        uint32_t n_mtp = 0u;
        while (find_st("mtp." + std::to_string(n_mtp) + ".attn.wq_a.trellis") != nullptr ||
               find_st("mtp." + std::to_string(n_mtp) + ".attn.wq_a.weight") != nullptr) {
            ++n_mtp;
        }
        bk.companions.mtp.n_layers = n_mtp;
        if (n_mtp > 0u) {
            // mtp.0.main_proj can have input dim n_embd or 2*n_embd depending on checkpoint revision.
            uint32_t mp_k = n_embd;
            if (const st_entry * mptr = find_st("mtp.0.main_proj.trellis");
                mptr && mptr->shape.size() == 3u && mptr->shape[0] > 0) {
                mp_k = static_cast<uint32_t>(mptr->shape[0] * 16);
            }
            (void) make_matrix_ref("mtp.0.main_proj", mp_k, n_embd, bk.companions.mtp.main_proj, false);
            (void) make_plain_view("mtp.0.main_norm.weight", bk.companions.mtp.main_norm, false);
            const std::string zpre = "mtp." + std::to_string(n_mtp - 1u) + ".";
            (void) make_plain_view(zpre + "norm.weight", bk.companions.mtp.final_norm, false);
            (void) make_plain_view(zpre + "markov_head.embed.weight", bk.companions.mtp.markov_embed, false);
            (void) make_plain_view(zpre + "markov_head.head.weight", bk.companions.mtp.markov_head, false);
            (void) make_plain_view(zpre + "confidence_head.proj.weight", bk.companions.mtp.confidence_weight, false);
            (void) make_plain_view(zpre + "confidence_head.proj.bias", bk.companions.mtp.confidence_bias, false);

            bk.companions.mtp.layers.reserve(n_mtp);
            for (uint32_t mi = 0; mi < n_mtp; ++mi) {
                const std::string mp = "mtp." + std::to_string(mi) + ".";
                exl3_mtp_layer_desc ml{};
                ml.index = mi;
                (void) make_plain_view(mp + "attn_norm.weight", ml.attn_norm, true);
                (void) make_plain_view(mp + "ffn_norm.weight", ml.ffn_norm, true);
                if (hc_mult > 1u) {
                    (void) make_plain_view(mp + "hc_attn_fn", ml.hc_attn_fn, false);
                    (void) make_plain_view(mp + "hc_attn_base", ml.hc_attn_base, false);
                    (void) make_plain_view(mp + "hc_attn_scale", ml.hc_attn_scale, false);
                    (void) make_plain_view(mp + "hc_ffn_fn", ml.hc_ffn_fn, false);
                    (void) make_plain_view(mp + "hc_ffn_base", ml.hc_ffn_base, false);
                    (void) make_plain_view(mp + "hc_ffn_scale", ml.hc_ffn_scale, false);
                }
                (void) make_matrix_ref(mp + "attn.wq_a", n_embd, q_lora, ml.attn_q_a, true);
                (void) make_plain_view(mp + "attn.q_norm.weight", ml.attn_q_a_norm, true);
                (void) make_matrix_ref(mp + "attn.wq_b", q_lora, qb_out, ml.attn_q_b, true);
                (void) make_matrix_ref(mp + "attn.wkv", n_embd, head_dim, ml.attn_kv, true);
                (void) make_plain_view(mp + "attn.kv_norm.weight", ml.attn_kv_a_norm, true);
                (void) make_plain_view(mp + "attn.attn_sink", ml.attn_sinks, false);
                if (o_lora > 0u && o_groups > 0u) {
                    exl3_tensor_desc oa_desc{};
                    oa_desc.n_in     = oa_per;
                    oa_desc.n_out    = o_lora;
                    oa_desc.n_slices = o_groups;
                    oa_desc.pieces.resize(o_groups);
                    bool ok_oa = true;
                    for (uint32_t gi = 0; gi < o_groups; ++gi) {
                        if (!parse_exl3_piece(mp + "attn.wo_a.slice." + std::to_string(gi),
                                              oa_per, o_lora, oa_desc.pieces[gi])) {
                            ok_oa = false;
                            break;
                        }
                    }
                    if (ok_oa) {
                        oa_desc.k2       = oa_desc.pieces[0].k2;
                        oa_desc.codebook = oa_desc.pieces[0].codebook;
                        bk.descs.push_back(std::move(oa_desc));
                        ml.attn_output_a.exl3 = &bk.descs.back();
                        (void) make_matrix_ref(mp + "attn.wo_b", oa_tot, n_embd, ml.attn_output_b, true);
                    } else {
                        (void) make_matrix_ref(mp + "attn.wo", n_head * head_dim, n_embd, ml.attn_output, true);
                    }
                } else {
                    (void) make_matrix_ref(mp + "attn.wo", n_head * head_dim, n_embd, ml.attn_output, true);
                }

                (void) make_plain_view(mp + "ffn.gate.weight", ml.ffn_gate_inp, false);
                (void) make_plain_view(mp + "ffn.gate.bias", ml.exp_probs_b, false);
                (void) make_plain_view(mp + "ffn.gate.bias_vl", ml.exp_probs_b_vl, false);
                (void) make_matrix_ref(mp + "ffn.shared_experts.w1", n_embd, n_ff, ml.ffn_gate_shexp, false);
                (void) make_matrix_ref(mp + "ffn.shared_experts.w3", n_embd, n_ff, ml.ffn_up_shexp, false);
                (void) make_matrix_ref(mp + "ffn.shared_experts.w2", n_ff, n_embd, ml.ffn_down_shexp, false);

                uint32_t m_exp = 0u;
                while (find_st(mp + "ffn.experts." + std::to_string(m_exp) + ".w1.trellis") != nullptr ||
                       find_st(mp + "ffn.experts." + std::to_string(m_exp) + ".w1.weight") != nullptr) {
                    ++m_exp;
                }
                ml.n_routed_experts = m_exp;
                if (m_exp > 0u) {
                    const bool exl3_exp = find_st(mp + "ffn.experts.0.w1.trellis") != nullptr;
                    if (exl3_exp) {
                        auto bind_mtp_exps = [&](const char * w_suf, uint32_t k, uint32_t n) -> const exl3_tensor_desc * {
                            exl3_tensor_desc ed{};
                            ed.n_in     = k;
                            ed.n_out    = n;
                            ed.n_slices = m_exp;
                            ed.pieces.resize(m_exp);
                            uint32_t common_k2 = 0u;
                            bool     mixed_k2  = false;
                            for (uint32_t e = 0; e < m_exp; ++e) {
                                const std::string eb = mp + "ffn.experts." + std::to_string(e) + "." + w_suf;
                                if (!parse_exl3_piece(eb, k, n, ed.pieces[e])) {
                                    throw error("exl3 loader: missing MTP routed expert EXL3 tensor " + eb);
                                }
                                if (e == 0u) common_k2 = ed.pieces[e].k2;
                                else if (ed.pieces[e].k2 != common_k2) mixed_k2 = true;
                            }
                            ed.k2       = mixed_k2 ? 0u : common_k2;
                            ed.codebook = ed.pieces[0].codebook;
                            bk.descs.push_back(std::move(ed));
                            return &bk.descs.back();
                        };
                        ml.ffn_gate_exps = bind_mtp_exps("w1", n_embd, n_ff);
                        ml.ffn_up_exps   = bind_mtp_exps("w3", n_embd, n_ff);
                        ml.ffn_down_exps = bind_mtp_exps("w2", n_ff, n_embd);
                    } else {
                        ml.ffn_gate_exps_plain.resize(m_exp);
                        ml.ffn_up_exps_plain.resize(m_exp);
                        ml.ffn_down_exps_plain.resize(m_exp);
                        for (uint32_t e = 0; e < m_exp; ++e) {
                            const std::string eb = mp + "ffn.experts." + std::to_string(e) + ".";
                            (void) make_plain_view(eb + "w1.weight", ml.ffn_gate_exps_plain[e], true);
                            (void) make_plain_view(eb + "w3.weight", ml.ffn_up_exps_plain[e], true);
                            (void) make_plain_view(eb + "w2.weight", ml.ffn_down_exps_plain[e], true);
                        }
                    }
                }
                bk.companions.mtp.layers.push_back(std::move(ml));
            }
        }
        vb.add_u32("exl3.mtp.layer_count", n_mtp);
        vb.add_str("exl3.mtp.quant", bk.companions.mtp.quant_policy.tag);
        vb.add_u32("exl3.mtp.quant_type", bk.companions.mtp.quant_policy.ggml_type);
        if (!bk.companions.mtp.layers.empty()) {
            vb.add_u32("exl3.mtp.expert_count", bk.companions.mtp.layers[0].n_routed_experts);
        }
    }

    // 7c. In-shard Vision encoder & Aligner (vision.* / aligner.* / image_*).
    {
        const jval * vcfg_ptr = cfg.get("vision_config");
        const jval & vc       = (vcfg_ptr && vcfg_ptr->is_obj()) ? *vcfg_ptr : cfg;
        uint32_t     v_layers = (vcfg_ptr && vcfg_ptr->is_obj()) ? j_u32(vc, "num_hidden_layers", 0u) : 0u;
        if (v_layers == 0u && find_st("vision.patch_embed.proj.weight") != nullptr) {
            while (find_st("vision.blocks." + std::to_string(v_layers) + ".norm1.weight") != nullptr) {
                ++v_layers;
            }
        }
        if (v_layers > 0u && find_st("vision.patch_embed.proj.weight") != nullptr) {
            auto & vbnd            = bk.companions.vision;
            vbnd.n_layers          = v_layers;
            vbnd.hidden_size       = j_u32(vc, "hidden_size", 1024u);
            vbnd.num_heads         = j_u32(vc, "num_attention_heads", 16u);
            vbnd.intermediate_size = j_u32(vc, "intermediate_size", 2816u);
            vbnd.patch_size        = j_u32(vc, "patch_size", 14u);
            vbnd.downsample_ratio  = j_u32(vc, "downsample_ratio", 3u);
            vbnd.max_image_tokens  = j_u32(vc, "max_image_tokens", 1024u);
            vbnd.rope_theta        = j_f32(vc, "rope_theta", 10000.0f);
            vbnd.min_pixels        = j_u64(vc, "min_pixels", 0u);
            vbnd.max_wh_ratio      = j_u32(vc, "max_wh_ratio", 0u);
            vbnd.out_dim           = n_embd;
            int32_t img_tok        = j_i32(cfg, "image_token_id", -1);
            if (img_tok < 0) img_tok = j_i32(tc, "image_token_id", -1);
            if (img_tok < 0) img_tok = j_i32(vc, "image_token_id", -1);
            vbnd.image_token_id = img_tok;

            const int64_t vd = static_cast<int64_t>(vbnd.hidden_size);
            const int64_t vi = static_cast<int64_t>(vbnd.intermediate_size);
            const int64_t vp = static_cast<int64_t>(vbnd.patch_size);
            const int64_t vm = static_cast<int64_t>(vbnd.downsample_ratio);
            const int64_t vo = static_cast<int64_t>(vbnd.out_dim);

            auto check_shape = [](const exl3_plain_tensor & t, const std::vector<int64_t> & expect) {
                if (t.shape != expect) {
                    throw error("exl3 loader: vision tensor shape mismatch for " + t.name);
                }
            };

            (void) make_plain_view("vision.patch_embed.proj.weight", vbnd.patch_embed_weight, true);
            const std::vector<int64_t> pe_flat{vd, 3 * vp * vp};
            const std::vector<int64_t> pe_conv{vd, 3, vp, vp};
            if (vbnd.patch_embed_weight.shape != pe_flat && vbnd.patch_embed_weight.shape != pe_conv) {
                throw error("exl3 loader: vision.patch_embed.proj.weight shape mismatch");
            }
            (void) make_plain_view("vision.patch_embed.proj.bias", vbnd.patch_embed_bias, true);
            check_shape(vbnd.patch_embed_bias, {vd});
            (void) make_plain_view("vision.norm.weight", vbnd.norm_weight, true);
            check_shape(vbnd.norm_weight, {vd});
            (void) make_plain_view("aligner.w1.weight", vbnd.aligner_w1_weight, true);
            check_shape(vbnd.aligner_w1_weight, {vo, vd * vm * vm});
            (void) make_plain_view("aligner.w1.bias", vbnd.aligner_w1_bias, true);
            check_shape(vbnd.aligner_w1_bias, {vo});
            (void) make_plain_view("aligner.w2.weight", vbnd.aligner_w2_weight, true);
            check_shape(vbnd.aligner_w2_weight, {vo, vo});
            (void) make_plain_view("aligner.w2.bias", vbnd.aligner_w2_bias, true);
            check_shape(vbnd.aligner_w2_bias, {vo});
            (void) make_plain_view("image_start", vbnd.image_start, false);
            (void) make_plain_view("image_newline", vbnd.image_newline, false);
            (void) make_plain_view("image_end", vbnd.image_end, false);

            vbnd.blocks.reserve(v_layers);
            for (uint32_t vl = 0; vl < v_layers; ++vl) {
                const std::string vpfx = "vision.blocks." + std::to_string(vl) + ".";
                exl3_vision_block_desc blk{};
                blk.index = vl;
                (void) make_plain_view(vpfx + "norm1.weight", blk.norm1, true);
                check_shape(blk.norm1, {vd});
                (void) make_plain_view(vpfx + "norm2.weight", blk.norm2, true);
                check_shape(blk.norm2, {vd});
                (void) make_plain_view(vpfx + "attn.wqkv.weight", blk.attn_qkv_weight, true);
                check_shape(blk.attn_qkv_weight, {3 * vd, vd});
                (void) make_plain_view(vpfx + "attn.wqkv.bias", blk.attn_qkv_bias, true);
                check_shape(blk.attn_qkv_bias, {3 * vd});
                (void) make_plain_view(vpfx + "attn.wo.weight", blk.attn_out_weight, true);
                check_shape(blk.attn_out_weight, {vd, vd});
                (void) make_plain_view(vpfx + "attn.wo.bias", blk.attn_out_bias, true);
                check_shape(blk.attn_out_bias, {vd});
                if (make_plain_view(vpfx + "mlp.w1.weight", blk.mlp_w1_weight, false)) {
                    check_shape(blk.mlp_w1_weight, {2 * vi, vd});
                } else {
                    (void) make_plain_view(vpfx + "mlp.gate.weight", blk.mlp_gate_weight, true);
                    check_shape(blk.mlp_gate_weight, {vi, vd});
                    (void) make_plain_view(vpfx + "mlp.up.weight", blk.mlp_up_weight, true);
                    check_shape(blk.mlp_up_weight, {vi, vd});
                }
                if (!make_plain_view(vpfx + "mlp.w2.weight", blk.mlp_w2_weight, false)) {
                    (void) make_plain_view(vpfx + "mlp.down.weight", blk.mlp_w2_weight, true);
                }
                check_shape(blk.mlp_w2_weight, {vd, vi});
                vbnd.blocks.push_back(std::move(blk));
            }
            vb.add_u32("exl3.vision.layer_count", vbnd.n_layers);
            vb.add_u32("exl3.vision.hidden_size", vbnd.hidden_size);
            vb.add_u32("exl3.vision.head_count", vbnd.num_heads);
            vb.add_u32("exl3.vision.intermediate_size", vbnd.intermediate_size);
            vb.add_u32("exl3.vision.patch_size", vbnd.patch_size);
            vb.add_u32("exl3.vision.downsample_ratio", vbnd.downsample_ratio);
            vb.add_u32("exl3.vision.max_image_tokens", vbnd.max_image_tokens);
            vb.add_f32("exl3.vision.rope_theta", vbnd.rope_theta);
            if (vbnd.image_token_id >= 0) {
                vb.add_u32("exl3.vision.image_token_id", static_cast<uint32_t>(vbnd.image_token_id));
            }
        } else {
            vb.add_u32("exl3.vision.layer_count", 0u);
        }
    }

    f->notes_.push_back("loaded multi-shard HF safetensors EXL3 directory (" + std::to_string(bk.shards.size()) +
                        " shards, " + std::to_string(f->tensors_.size()) + " bound logical tensors, " +
                        std::to_string(bk.companions.engram.layers.size()) + " engram tables, " +
                        std::to_string(bk.companions.mtp.n_layers) + " mtp layers, " +
                        std::to_string(bk.companions.vision.n_layers) + " vision blocks)");
    f->exl3_ = std::move(bk_ptr);
    return f;
}

std::unique_ptr<gguf_model_file> gguf_model_file::open_exl3_safetensors(const std::string & path) {
    std::string dir;
    if (!exl3_safetensors_resolve_dir(path, dir)) {
        throw error(path + ": not a supported HuggingFace safetensors EXL3 model directory");
    }
    return exl3_view_builder::build(
        dir,
        [&dir](const std::string & name, std::string & out, size_t max_bytes) -> bool {
            return read_file_bytes(join_p(dir, name), out, max_bytes);
        },
        [&dir](const std::string & name) -> std::unique_ptr<shard_mapping> {
            return shard_mapping::open(join_p(dir, name));
        },
        [&dir](const std::string & name) -> std::unique_ptr<shard_mapping> {
            std::error_code ec;
            const std::string full = join_p(dir, name);
            if (!fs::is_regular_file(fs::u8path(full), ec) || ec) return nullptr;
            return shard_mapping::open(full);
        });
}

std::unique_ptr<gguf_model_file> gguf_model_file::open_exl3_safetensors_verified_no_revalidate(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    bool require_lifetime_immutability) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw error("open_exl3_safetensors_verified: unverified or empty shard set");
    }
    // Locate config.json inside the verified container members to derive container directory prefix.
    const check::verified_shard_member * cfg_mem = nullptr;
    for (const auto & mem : verified->members) {
        if (mem.role != "model" && mem.role != "metadata") continue;
        const size_t sl = mem.rel_path.rfind('/');
        const std::string leaf = (sl == std::string::npos) ? mem.rel_path : mem.rel_path.substr(sl + 1u);
        if (leaf == "config.json") {
            cfg_mem = &mem;
            break;
        }
    }
    if (!cfg_mem) {
        throw error("open_exl3_safetensors_verified: no verified config.json member found");
    }
    const size_t csl = cfg_mem->rel_path.rfind('/');
    const std::string prefix = (csl == std::string::npos) ? std::string() : cfg_mem->rel_path.substr(0, csl + 1u);
    const std::string display_dir =
        prefix.empty() ? verified->verified_root
                       : (verified->verified_root + "/" + prefix.substr(0, prefix.size() - 1u));

    auto find_verified = [&](const std::string & name, bool allow_companion_roles) -> const check::verified_shard_member * {
        std::string norm_sub, nerr;
        if (!check::normalize_relative_path(name, norm_sub, &nerr)) return nullptr;
        const std::string target_rel = prefix + norm_sub;
        for (const auto & mem : verified->members) {
            const bool ok_role = (mem.role == "model" || mem.role == "metadata") ||
                                 (allow_companion_roles &&
                                  (mem.role == "engram" || mem.role == "ple" || mem.role == "side_table" ||
                                   mem.role == "companion"));
            if (ok_role && mem.rel_path == target_rel) return &mem;
        }
        return nullptr;
    };

    backing_immutability weakest_backing = backing_immutability::readonly_store_immutable;
    bool any_mapped_shard = false;

    auto open_verified_member = [&](const check::verified_shard_member & mem) -> std::unique_ptr<shard_mapping> {
        if (!mem.handle || !mem.handle->valid()) {
            throw error("open_exl3_safetensors_verified: invalid verified handle for " + mem.rel_path);
        }
        const backing_immutability sb =
            probe_verified_handle_durable_immutability(mem.handle->native_handle());
        any_mapped_shard = true;
        if (sb == backing_immutability::writable_external_backing) {
            weakest_backing = backing_immutability::writable_external_backing;
            if (require_lifetime_immutability) {
                throw error("open_exl3_safetensors_verified: shard mapped from writable external backing "
                            "(lifetime immutability unavailable): " + mem.rel_path);
            }
        }
        return shard_mapping::from_verified_handle(
            verified->verified_root + "/" + mem.rel_path,
            mem.handle->duplicate_native_handle(),
            mem.identity.dev_or_vol, mem.identity.ino_or_idx, mem.identity.size);
    };

    auto f = exl3_view_builder::build(
        display_dir,
        [&](const std::string & name, std::string & out, size_t max_bytes) -> bool {
            const auto * mem = find_verified(name, false);
            if (!mem) return false;
            std::string rerr;
            if (!check::read_verified_member_bytes(*mem, out, rerr, max_bytes)) {
                throw error("open_exl3_safetensors_verified: " + rerr);
            }
            return true;
        },
        [&](const std::string & name) -> std::unique_ptr<shard_mapping> {
            const auto * mem = find_verified(name, false);
            if (!mem) {
                throw error("open_exl3_safetensors_verified: shard missing from verified set: " + name);
            }
            return open_verified_member(*mem);
        },
        [&](const std::string & name) -> std::unique_ptr<shard_mapping> {
            const auto * mem = find_verified(name, true);
            if (!mem) return nullptr;
            return open_verified_member(*mem);
        });
    f->set_verified_proof(verified);
    f->set_container_immutability(any_mapped_shard ? weakest_backing
                                                   : backing_immutability::writable_external_backing);
    return f;
}

std::unique_ptr<gguf_model_file> gguf_model_file::open_exl3_safetensors_verified(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    bool already_just_verified,
    bool require_lifetime_immutability) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw error("open_exl3_safetensors_verified: unverified or empty shard set");
    }
    std::string verr;
    if (!check::revalidate_verified_shard_set(*verified, verr, /*rehash_content=*/!already_just_verified)) {
        throw error("verified EXL3 container revalidation failed: " + verr);
    }
    return open_exl3_safetensors_verified_no_revalidate(verified, require_lifetime_immutability);
}

}  // namespace q4
