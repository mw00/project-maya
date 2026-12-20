// Project Maya - nemochonk
//
// nc_tiers.h - Direct I/O file reader (O_DIRECT with automatic buffered fallback), parallel SSD/RAM staging reads,
// and expert hot-order profile persistence for 3-tier MoE expert offloading (VRAM / pinned RAM / SSD).
#pragma once

#include "nc_gguf.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__) && defined(STATX_DIOALIGN)
#include <sys/syscall.h>
#endif
#endif

namespace nc {
namespace tiers {

inline void drop_clean_pages(const void * src, uint64_t n) {
#if !defined(_WIN32) && defined(MADV_DONTNEED)
    if (!src || n == 0) { return; }
    static const size_t ps = []() {
        const long r = ::sysconf(_SC_PAGESIZE);
        return r > 0 ? (size_t) r : (size_t) 4096;
    }();
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(src);
    const uintptr_t a1 = a0 + (uintptr_t) n;
    const uintptr_t p0 = (a0 + ps - 1u) & ~(uintptr_t) (ps - 1u);
    const uintptr_t p1 = a1 & ~(uintptr_t) (ps - 1u);
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void *>(p0), (size_t) (p1 - p0), MADV_DONTNEED);
    }
#else
    (void) src;
    (void) n;
#endif
}

struct AlignedBounce {
    uint8_t * ptr = nullptr;
    size_t    cap = 0;
    size_t    al  = 0;
    ~AlignedBounce() {
        if (ptr) { std::free(ptr); ptr = nullptr; }
    }
    uint8_t * get(size_t want, size_t align) {
        const size_t a = std::max<size_t>(align, sizeof(void *));
        if (ptr && cap >= want && al >= a) { return ptr; }
        void * p = nullptr;
#ifndef _WIN32
        if (::posix_memalign(&p, a, want) != 0) { return nullptr; }
#else
        p = std::malloc(want);
        if (!p) { return nullptr; }
#endif
        if (ptr) { std::free(ptr); }
        ptr = static_cast<uint8_t *>(p);
        cap = want;
        al  = a;
        return ptr;
    }
};

class DirectFile {
  public:
    DirectFile() = default;
    ~DirectFile() { close(); }
    DirectFile(const DirectFile &) = delete;
    DirectFile & operator=(const DirectFile &) = delete;

    bool open(const std::string & path, uint64_t size_hint, bool want_direct = true) {
        close();
        path_ = path;
        size_ = size_hint;
#ifdef _WIN32
        (void) want_direct;
        return false;
#else
        if (path.empty()) { return false; }
        if (want_direct) {
#ifdef O_DIRECT
            fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd_ >= 0) {
                struct stat st{};
                if (::fstat(fd_, &st) == 0 && S_ISREG(st.st_mode)) {
                    size_ = (uint64_t) st.st_size;
                    align_ = 4096u;
#if defined(__linux__) && defined(STATX_DIOALIGN)
                    struct statx sx{};
                    if (::statx(fd_, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
                        (sx.stx_mask & STATX_DIOALIGN)) {
                        if (sx.stx_dio_mem_align == 0) {
                            const int fl = ::fcntl(fd_, F_GETFL);
                            if (fl != -1) { (void) ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT); }
                            direct_.store(false, std::memory_order_relaxed);
                        } else {
                            align_ = std::max<size_t>(sx.stx_dio_mem_align,
                                                      std::max<size_t>(sx.stx_dio_offset_align, 512u));
                            direct_.store(true, std::memory_order_relaxed);
                        }
                    } else {
                        direct_.store(true, std::memory_order_relaxed);
                    }
#else
                    direct_.store(true, std::memory_order_relaxed);
#endif
                    return true;
                }
                ::close(fd_);
                fd_ = -1;
            }
#endif
        }
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { return false; }
        struct stat st{};
        if (::fstat(fd_, &st) == 0) { size_ = (uint64_t) st.st_size; }
        direct_.store(false, std::memory_order_relaxed);
        return true;
#endif
    }

    void close() {
#ifndef _WIN32
        if (bfd_ >= 0) { ::close(bfd_); bfd_ = -1; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        direct_.store(false, std::memory_order_relaxed);
    }

    bool   is_open() const {
#ifndef _WIN32
        return fd_ >= 0;
#else
        return false;
#endif
    }
    bool   is_direct() const { return direct_.load(std::memory_order_relaxed); }
    size_t alignment() const { return align_; }

    bool read_at(void * dst, size_t n, uint64_t offset) {
        if (n == 0) { return true; }
#ifdef _WIN32
        (void) dst;
        (void) offset;
        return false;
#else
        if (fd_ < 0 || offset >= size_ || n > size_ - offset) { return false; }
        uint8_t * out = static_cast<uint8_t *>(dst);
        if (!direct_.load(std::memory_order_acquire)) {
            return buffered_read(out, n, offset);
        }
        const size_t a = align_;
        size_t done = 0;
        if ((offset % a) == 0 && (reinterpret_cast<uintptr_t>(out) % a) == 0 && n >= a) {
            const size_t body = n - (n % a);
            const int64_t r = direct_pread(out, body, offset, true);
            if (r == -2) {
                // EFAULT on caller-supplied USM/device-mapped host memory: keep O_DIRECT via aligned
                // anonymous bounce buffer below instead of polluting the OS page cache via buffered_read.
                done = 0;
            } else if (r < 0) {
                return buffered_read(out, n, offset);
            } else {
                done = (size_t) r;
                if (done < body) { return false; }
            }
        }
        static thread_local AlignedBounce tl_bounce;
        const size_t cap = std::max<size_t>(a, 2u << 20);
        while (done < n) {
            const uint64_t pos   = offset + done;
            const uint64_t start = pos - (pos % a);
            const size_t   skip  = (size_t) (pos - start);
            const size_t   want  = std::min<size_t>(((skip + (n - done) + a - 1u) / a) * a, cap);
            uint8_t * b = tl_bounce.get(want, std::max<size_t>(a, 4096u));
            if (!b) { return false; }
            const int64_t r = direct_pread(b, want, start, false);
            if (r < 0) { return buffered_read(out + done, n - done, pos); }
            if ((size_t) r <= skip) { return false; }
            const size_t got = std::min<size_t>((size_t) r - skip, n - done);
            std::memcpy(out + done, b + skip, got);
            done += got;
        }
        return done == n;
#endif
    }

  private:
#ifndef _WIN32
    int buffered_fd() {
        if (!direct_.load(std::memory_order_acquire)) { return fd_; }
        std::lock_guard<std::mutex> lk(mu_);
        if (bfd_ < 0) { bfd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC); }
        return bfd_ >= 0 ? bfd_ : fd_;
    }

    int64_t direct_pread(void * buf, size_t n, uint64_t off, bool caller_mem) {
        size_t done = 0;
        while (done < n) {
            const ssize_t rr = ::pread(fd_, static_cast<uint8_t *>(buf) + done, n - done, (off_t) (off + done));
            if (rr < 0) {
                const int e = errno;
                if (e == EINTR) { continue; }
                if (caller_mem && e == EFAULT) { return -2; }
                if (e == EINVAL || e == EOPNOTSUPP || e == EIO) {
                    direct_.store(false, std::memory_order_release);
                    return -1;
                }
                return -1;
            }
            if (rr == 0) { break; }
            done += (size_t) rr;
        }
        return (int64_t) done;
    }

    bool buffered_read(uint8_t * out, size_t n, uint64_t off) {
        const int f = buffered_fd();
        if (f < 0) { return false; }
        size_t done = 0;
        while (done < n) {
            const ssize_t r = ::pread(f, out + done, n - done, (off_t) (off + done));
            if (r < 0) {
                if (errno == EINTR) { continue; }
                return false;
            }
            if (r == 0) { break; }
            done += (size_t) r;
        }
        return done == n;
    }

    int        fd_  = -1;
    int        bfd_ = -1;
    std::mutex mu_;
#endif
    std::string       path_;
    uint64_t          size_ = 0;
    size_t            align_ = 4096;
    std::atomic<bool> direct_{false};
};

struct SsdCopyJob {
    uint8_t *       dst = nullptr;
    const uint8_t * mmap_src = nullptr;
    DirectFile *    df = nullptr;
    uint64_t        file_off = 0;
    size_t          nbytes = 0;
};

inline void run_ssd_jobs(const std::vector<SsdCopyJob> & jobs, bool drop_mmap) {
    if (jobs.empty()) { return; }
    auto run_one = [drop_mmap](const SsdCopyJob & j) {
        if (j.df && j.df->is_open() && j.df->read_at(j.dst, j.nbytes, j.file_off)) {
            return;
        }
        std::memcpy(j.dst, j.mmap_src, j.nbytes);
        if (drop_mmap) { drop_clean_pages(j.mmap_src, j.nbytes); }
    };
    if (jobs.size() < 4) {
        for (const auto & j : jobs) { run_one(j); }
        return;
    }
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    const size_t nt = std::min<size_t>({jobs.size(), (size_t) hw, 8u});
    std::vector<std::thread> th;
    th.reserve(nt);
    for (size_t t = 0; t < nt; ++t) {
        th.emplace_back([&jobs, t, nt, &run_one]() {
            for (size_t i = t; i < jobs.size(); i += nt) {
                run_one(jobs[i]);
            }
        });
    }
    for (auto & x : th) { x.join(); }
}

inline std::vector<std::vector<uint64_t>> load_expert_profile_counts(const std::string & path, uint32_t n_layers, uint32_t n_expert) {
    if (path.empty() || n_layers == 0 || n_expert == 0) { return {}; }
    std::ifstream f(path);
    if (!f) { return {}; }
    std::string tag;
    uint32_t pl = 0, pe = 0;
    if (!(f >> tag >> pl >> pe) || (tag != "nc-expert-profile" && tag != "q4-expert-profile") || pe != n_expert) {
        return {};
    }
    std::vector<std::vector<uint64_t>> counts(n_layers, std::vector<uint64_t>(n_expert, 0));
    uint32_t l = 0, e = 0;
    uint64_t c = 0;
    while (f >> l >> e >> c) {
        if (l < n_layers && e < n_expert) {
            counts[l][e] = c;
        }
    }
    return counts;
}

inline std::vector<uint32_t> load_expert_hot_order(const std::string & path, uint32_t n_layers, uint32_t n_expert) {
    if (path.empty() || n_layers == 0 || n_expert == 0) { return {}; }
    std::ifstream f(path);
    if (!f) { return {}; }
    std::string tag;
    uint32_t pl = 0, pe = 0;
    if (!(f >> tag >> pl >> pe) || (tag != "nc-expert-profile" && tag != "q4-expert-profile") || pe != n_expert) {
        return {};
    }
    std::vector<uint64_t> counts((size_t) n_layers * (size_t) n_expert, 0);
    uint32_t l = 0, e = 0;
    uint64_t c = 0;
    while (f >> l >> e >> c) {
        if (l < n_layers && e < n_expert) {
            counts[(size_t) l * (size_t) n_expert + (size_t) e] = c;
        }
    }
    std::vector<uint32_t> order((size_t) n_layers * (size_t) n_expert);
    for (uint32_t il = 0; il < n_layers; ++il) {
        std::vector<uint32_t> idx(n_expert);
        for (uint32_t i = 0; i < n_expert; ++i) { idx[i] = i; }
        const size_t base = (size_t) il * (size_t) n_expert;
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            return counts[base + a] > counts[base + b];
        });
        for (uint32_t i = 0; i < n_expert; ++i) { order[base + i] = idx[i]; }
    }
    return order;
}

inline void save_expert_profile(const std::string & path, uint32_t n_layers, uint32_t n_expert,
                                const std::vector<uint64_t> & counts) {
    if (path.empty() || n_layers == 0 || n_expert == 0) { return; }
    if (counts.size() < (size_t) n_layers * (size_t) n_expert) { return; }
    const std::string tmp = path + ".tmp";
    std::FILE * f = std::fopen(tmp.c_str(), "w");
    if (!f) { return; }
    bool ok = std::fprintf(f, "nc-expert-profile %u %u\n", n_layers, n_expert) > 0;
    for (uint32_t il = 0; ok && il < n_layers; ++il) {
        for (uint32_t e = 0; ok && e < n_expert; ++e) {
            const uint64_t c = counts[(size_t) il * (size_t) n_expert + (size_t) e];
            if (c > 0 && std::fprintf(f, "%u %u %llu\n", il, e, (unsigned long long) c) <= 0) {
                ok = false;
            }
        }
    }
    if (std::ferror(f)) { ok = false; }
    if (std::fclose(f) != 0) { ok = false; }
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
    }
}

}  // namespace tiers
}  // namespace nc
