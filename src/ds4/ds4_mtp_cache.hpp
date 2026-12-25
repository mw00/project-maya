// src/ds4/ds4_mtp_cache.hpp - versioned, source-bound, atomic cache for compacted EXL3 MTP routed experts.
// Pure C++17 (depends only on ds4_os.hpp) so rebuild, reload, and concurrent writer tests run directly on CPU.
#pragma once

#include "ds4_os.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace maya::ds4::mtp_cache {

inline constexpr uint64_t kCacheMagic   = 0x33584D4D43414348ull;  // "3XMMCACH"
inline constexpr uint64_t kCacheVersion = 2ull;

struct Header {
    uint64_t magic       = kCacheMagic;
    uint64_t version     = kCacheVersion;
    uint64_t quant_type  = 0ull;
    uint64_t total_bytes = 0ull;
    uint8_t  source_id[32] = {};
};
static_assert(sizeof(Header) == 64, "MTP cache header must be 64 bytes");

// Fast local cache identifier over declared source metadata and file slices (4-way striped SipHash-2-4).
// Intended only to detect accidental local pack edits or version mismatches, not cryptographic authentication.
struct SourceHash {
    struct Lane {
        uint64_t v0, v1, v2, v3;

        static inline uint64_t rotl64(uint64_t x, int b) { return (x << b) | (x >> (64 - b)); }

        inline void sipround() {
            v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
            v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
            v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
            v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
        }

        void init(uint64_t k0, uint64_t k1) {
            v0 = 0x736f6d6570736575ull ^ k0;
            v1 = 0x646f72616e646f6dull ^ k1;
            v2 = 0x6c7967656e657261ull ^ k0;
            v3 = 0x7465646279746573ull ^ k1;
        }

        inline void block_u64(uint64_t m) {
            v3 ^= m;
            sipround();
            sipround();
            v0 ^= m;
        }

        uint64_t finish(uint64_t total_len) {
            block_u64(total_len);
            v2 ^= 0xffull;
            sipround();
            sipround();
            sipround();
            sipround();
            return v0 ^ v1 ^ v2 ^ v3;
        }
    };

    Lane     lanes[4];
    uint64_t total   = 0ull;
    uint8_t  buf[32] = {};
    size_t   blen    = 0u;

    static inline uint64_t load_le64(const uint8_t* p) {
        uint64_t v = 0ull;
        for (int i = 0; i < 8; ++i) v |= ((uint64_t) p[i]) << (i * 8);
        return v;
    }

    SourceHash() {
        lanes[0].init(0x243f6a8885a308d3ull, 0x13198a2e03707344ull);
        lanes[1].init(0xa4093822299f31d0ull, 0x082efa98ec4e6c89ull);
        lanes[2].init(0x452821e638d01377ull, 0xbe5466cf34e90c6cull);
        lanes[3].init(0xc0ac29b7c97c50ddull, 0x3f84d5b5b5470917ull);
    }

    inline void consume32(const uint8_t* p) {
        const uint64_t m0 = load_le64(p + 0);
        const uint64_t m1 = load_le64(p + 8);
        const uint64_t m2 = load_le64(p + 16);
        const uint64_t m3 = load_le64(p + 24);
        lanes[0].block_u64(m0);
        lanes[1].block_u64(m1);
        lanes[2].block_u64(m2);
        lanes[3].block_u64(m3);
    }

    void update(const void* data, size_t n) {
        if (n == 0u) return;
        const auto* p = static_cast<const uint8_t*>(data);
        total += (uint64_t) n;
        if (blen > 0u) {
            const size_t take = std::min(32u - blen, n);
            std::memcpy(buf + blen, p, take);
            blen += take;
            p += take;
            n -= take;
            if (blen == 32u) {
                consume32(buf);
                blen = 0u;
            }
        }
        while (n >= 32u) {
            consume32(p);
            p += 32u;
            n -= 32u;
        }
        if (n > 0u) {
            std::memcpy(buf, p, n);
            blen = n;
        }
    }

    void update_u64(uint64_t v) {
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = (uint8_t) ((v >> (i * 8)) & 0xffu);
        update(le, 8u);
    }

    void update_str(const std::string& s) {
        update_u64((uint64_t) s.size());
        if (!s.empty()) update(s.data(), s.size());
    }

    void finish(uint8_t out[32]) {
        if (blen > 0u) {
            std::memset(buf + blen, 0, 32u - blen);
            consume32(buf);
            blen = 0u;
        }
        uint64_t d[4];
        for (int i = 0; i < 4; ++i) d[i] = lanes[i].finish(total);
        // Mix the 4 lane outputs into the 32-byte local cache identifier.
        for (int i = 0; i < 4; ++i) {
            const uint64_t mixed = d[i] ^ Lane::rotl64(d[(i + 1) & 3], 17) ^ Lane::rotl64(d[(i + 2) & 3], 37);
            for (int b = 0; b < 8; ++b) out[i * 8 + b] = (uint8_t) ((mixed >> (b * 8)) & 0xffu);
        }
    }
};

inline bool fd_size_checked(os::fd_t fd, uint64_t& out_size) {
    if (fd == os::kBadFd) return false;
#if defined(_WIN32)
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx((HANDLE) fd, &sz) || sz.QuadPart < 0) return false;
    out_size = (uint64_t) sz.QuadPart;
    return true;
#else
    struct stat sb;
    if (::fstat((int) fd, &sb) != 0 || sb.st_size < 0) return false;
    out_size = (uint64_t) sb.st_size;
    return true;
#endif
}

inline bool hash_fd_size(SourceHash& h, os::fd_t fd) {
    uint64_t sz = 0ull;
    if (!fd_size_checked(fd, sz)) return false;
    h.update_u64(sz);
    return true;
}

inline bool hash_fd_slice_full(SourceHash& h, os::fd_t fd, uint64_t off, uint64_t bytes,
                               std::vector<uint8_t>& scratch) {
    if (fd == os::kBadFd) return false;
    if (bytes > 0ull && off > UINT64_MAX - bytes) return false;
    h.update_u64(off);
    h.update_u64(bytes);
    if (bytes == 0ull) return true;
    constexpr size_t kChunk = 1u << 20;  // 1 MiB streaming buffer
    if (scratch.size() < kChunk) scratch.resize(kChunk);
    uint64_t cur = off;
    uint64_t rem = bytes;
    while (rem > 0ull) {
        const size_t take = (size_t) std::min<uint64_t>(rem, (uint64_t) kChunk);
        if (!os::pread_full(fd, scratch.data(), (uint64_t) take, cur)) return false;
        h.update(scratch.data(), take);
        cur += (uint64_t) take;
        rem -= (uint64_t) take;
    }
    return true;
}

inline bool hash_file_contents(SourceHash& h, const std::string& path, std::vector<uint8_t>& scratch) {
    os::fd_t fd = os::open_ro(path);
    if (fd == os::kBadFd) return false;
    uint64_t sz = 0ull;
    const bool ok = fd_size_checked(fd, sz) && hash_fd_slice_full(h, fd, 0ull, sz, scratch);
    os::close_fd(fd);
    return ok;
}

inline bool read_cache(const std::string& path, const Header& expected, uint8_t* dst, size_t dst_bytes) {
    os::fd_t fd = os::open_ro(path);
    if (fd == os::kBadFd) return false;
    const uint64_t fsz = os::file_size(fd);
    if (fsz != (uint64_t) sizeof(Header) + (uint64_t) dst_bytes) {
        os::close_fd(fd);
        return false;
    }
    Header got{};
    bool ok = os::pread_full(fd, &got, sizeof(Header), 0ull) &&
              got.magic == expected.magic &&
              got.version == expected.version &&
              got.quant_type == expected.quant_type &&
              got.total_bytes == expected.total_bytes &&
              std::memcmp(got.source_id, expected.source_id, sizeof(got.source_id)) == 0;
    if (ok && dst_bytes > 0u) {
        ok = os::pread_full(fd, dst, (uint64_t) dst_bytes, (uint64_t) sizeof(Header));
    }
    os::close_fd(fd);
    return ok;
}

inline bool write_cache_atomic(const std::string& path, const Header& hdr, const uint8_t* data, size_t nbytes) {
    static std::atomic<uint64_t> seq_gen{1ull};
#if defined(_WIN32)
    const uint64_t pid = (uint64_t) _getpid();
#else
    const uint64_t pid = (uint64_t) ::getpid();
#endif
    const uint64_t seq = seq_gen.fetch_add(1ull, std::memory_order_relaxed);
    std::string tmp;
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 64; ++attempt) {
        tmp = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq) + "." + std::to_string(attempt);
        h = CreateFileW(os::wide(tmp).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) break;
        if (GetLastError() != ERROR_FILE_EXISTS) return false;
    }
    if (h == INVALID_HANDLE_VALUE) return false;
    auto write_all = [&](const uint8_t* p, size_t n) -> bool {
        while (n > 0u) {
            const DWORD chunk = (DWORD) std::min<size_t>(n, 1u << 26);
            DWORD wrote = 0;
            if (!WriteFile(h, p, chunk, &wrote, nullptr) || wrote == 0) return false;
            p += wrote;
            n -= (size_t) wrote;
        }
        return true;
    };
    const bool wr_ok = write_all(reinterpret_cast<const uint8_t*>(&hdr), sizeof(Header)) &&
                       (nbytes == 0u || write_all(data, nbytes));
    const bool cl_ok = CloseHandle(h) != 0;
    if (!wr_ok || !cl_ok || !os::replace_file(tmp, path)) {
        DeleteFileW(os::wide(tmp).c_str());
        return false;
    }
    return true;
#else
    int fd = -1;
    for (int attempt = 0; attempt < 64; ++attempt) {
        tmp = path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq) + "." + std::to_string(attempt);
        fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) return false;
    }
    if (fd < 0) return false;
    auto write_all = [&](const uint8_t* p, size_t n) -> bool {
        while (n > 0u) {
            const size_t chunk = std::min<size_t>(n, 1u << 26);
            const ssize_t w = ::write(fd, p, chunk);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            p += w;
            n -= (size_t) w;
        }
        return true;
    };
    const bool wr_ok = write_all(reinterpret_cast<const uint8_t*>(&hdr), sizeof(Header)) &&
                       (nbytes == 0u || write_all(data, nbytes));
    const bool cl_ok = (::close(fd) == 0);
    if (!wr_ok || !cl_ok || !os::replace_file(tmp, path)) {
        (void) ::unlink(tmp.c_str());
        return false;
    }
    return true;
#endif
}

}  // namespace maya::ds4::mtp_cache
