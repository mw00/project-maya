// Project Maya - nemochonk
//
// nc_tiers.h - Direct I/O file reader (O_DIRECT with automatic buffered fallback, or the page cache on request),
// parallel SSD/RAM staging reads, a page-cache lookahead thread, a ring prefetch thread, and expert hot-order profile persistence for 3-tier MoE expert offloading (VRAM / pinned RAM / SSD).
#pragma once

#include "nc_gguf.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#if defined(__linux__) && defined(STATX_DIOALIGN)
#include <sys/syscall.h>
#endif
#endif

namespace nc {
namespace tiers {

inline void drop_clean_pages(const void * src, uint64_t n) {
    if (!src || n == 0) { return; }
#if defined(_WIN32)
    static const size_t ps = []() {
        SYSTEM_INFO si{};
        ::GetSystemInfo(&si);
        return si.dwPageSize > 0 ? (size_t) si.dwPageSize : (size_t) 4096u;
    }();
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(src);
    const uintptr_t a1 = a0 + (uintptr_t) n;
    if (a1 < a0) { return; }
    const uintptr_t p0 = (a0 + ps - 1u) & ~(uintptr_t) (ps - 1u);
    const uintptr_t p1 = a1 & ~(uintptr_t) (ps - 1u);
    if (p1 > p0) {
        // Documented Win32 behavior: calling VirtualUnlock on unlocked pages removes them
        // from the process working set without unmapping the file view. Callers must only
        // pass unregistered, unlocked read-only file mapping ranges.
        (void) ::VirtualUnlock(reinterpret_cast<LPVOID>(p0), (SIZE_T) (p1 - p0));
    }
#elif defined(MADV_DONTNEED)
    static const size_t ps = []() {
        const long r = ::sysconf(_SC_PAGESIZE);
        return r > 0 ? (size_t) r : (size_t) 4096;
    }();
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(src);
    const uintptr_t a1 = a0 + (uintptr_t) n;
    if (a1 < a0) { return; }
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
        if (ptr) {
#ifdef _WIN32
            ::_aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
        }
    }
    uint8_t * get(size_t want, size_t align) {
        const size_t a = std::max<size_t>(align, sizeof(void *));
        if (ptr && cap >= want && al >= a) { return ptr; }
        void * p = nullptr;
#ifdef _WIN32
        p = ::_aligned_malloc(want, a);
        if (!p) { return nullptr; }
        if (ptr) { ::_aligned_free(ptr); }
#else
        if (::posix_memalign(&p, a, want) != 0) { return nullptr; }
        if (ptr) { std::free(ptr); }
#endif
        ptr = static_cast<uint8_t *>(p);
        cap = want;
        al  = a;
        return ptr;
    }
};

#ifdef _WIN32
struct WinOverlappedEvent {
    HANDLE ev = nullptr;
    WinOverlappedEvent() : ev(::CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
    ~WinOverlappedEvent() {
        if (ev) {
            ::CloseHandle(ev);
            ev = nullptr;
        }
    }
    WinOverlappedEvent(const WinOverlappedEvent &) = delete;
    WinOverlappedEvent & operator=(const WinOverlappedEvent &) = delete;
};

inline std::wstring widen_path_utf8(const std::string & s) {
    if (s.empty()) { return {}; }
    int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    UINT cp = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (n <= 0) {
        cp = CP_ACP;
        flags = 0;
        n = ::MultiByteToWideChar(cp, flags, s.data(), (int) s.size(), nullptr, 0);
    }
    if (n <= 0) { return {}; }
    std::wstring w((size_t) n, L'\0');
    if (::MultiByteToWideChar(cp, flags, s.data(), (int) s.size(), &w[0], n) <= 0) {
        return {};
    }
    return w;
}
#endif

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
        align_ = 4096u;
        if (path.empty()) { return false; }
#ifdef _WIN32
        wpath_ = widen_path_utf8(path);
        if (wpath_.empty()) { return false; }
        if (want_direct) {
            HANDLE h = ::CreateFileW(wpath_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                     FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                LARGE_INTEGER sz{};
                if (::GetFileSizeEx(h, &sz) && sz.QuadPart >= 0) {
                    h_ = h;
                    h_unbuffered_ = true;
                    size_ = (uint64_t) sz.QuadPart;
                    FILE_STORAGE_INFO fsi{};
                    if (::GetFileInformationByHandleEx(h_, FileStorageInfo, &fsi, sizeof(fsi))) {
                        const size_t sec = std::max<size_t>((size_t) fsi.LogicalBytesPerSector,
                                                            (size_t) fsi.PhysicalBytesPerSectorForAtomicity);
                        if (sec > align_ && (sec & (sec - 1u)) == 0 && sec <= (1u << 20)) {
                            align_ = sec;
                        }
                    }
                    direct_.store(true, std::memory_order_relaxed);
                    return true;
                }
                ::CloseHandle(h);
            }
        }
        HANDLE h = ::CreateFileW(wpath_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) { return false; }
        LARGE_INTEGER sz{};
        if (::GetFileSizeEx(h, &sz) && sz.QuadPart >= 0) {
            size_ = (uint64_t) sz.QuadPart;
        }
        h_ = h;
        h_unbuffered_ = false;
        direct_.store(false, std::memory_order_relaxed);
        return true;
#else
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
                            if (fl != -1 && ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) == 0) {
                                fd_direct_ = false;
                            } else {
                                fd_direct_ = true;
                            }
                            direct_.store(false, std::memory_order_relaxed);
                        } else {
                            align_ = std::max<size_t>(sx.stx_dio_mem_align,
                                                      std::max<size_t>(sx.stx_dio_offset_align, 512u));
                            fd_direct_ = true;
                            direct_.store(true, std::memory_order_relaxed);
                        }
                    } else {
                        fd_direct_ = true;
                        direct_.store(true, std::memory_order_relaxed);
                    }
#else
                    fd_direct_ = true;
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
        fd_direct_ = false;
        direct_.store(false, std::memory_order_relaxed);
        return true;
#endif
    }

    void close() {
#ifdef _WIN32
        if (bh_ != INVALID_HANDLE_VALUE) { ::CloseHandle(bh_); bh_ = INVALID_HANDLE_VALUE; }
        if (h_ != INVALID_HANDLE_VALUE) { ::CloseHandle(h_); h_ = INVALID_HANDLE_VALUE; }
        h_unbuffered_ = false;
        wpath_.clear();
#else
        if (bfd_ >= 0) { ::close(bfd_); bfd_ = -1; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        fd_direct_ = false;
#endif
        direct_.store(false, std::memory_order_relaxed);
        test_direct_fail_mode_.store(0, std::memory_order_relaxed);
        test_max_read_chunk_.store(0, std::memory_order_relaxed);
        test_zero_progress_.store(false, std::memory_order_relaxed);
    }

    bool   is_open() const {
#ifdef _WIN32
        return h_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }
    bool   is_direct() const { return direct_.load(std::memory_order_acquire); }
    bool   primary_is_unbuffered() const {
#ifdef _WIN32
        return h_unbuffered_;
#else
        return fd_direct_;
#endif
    }
    bool   has_buffered_handle() {
        std::lock_guard<std::mutex> lk(mu_);
#ifdef _WIN32
        return bh_ != INVALID_HANDLE_VALUE;
#else
        return bfd_ >= 0;
#endif
    }
    // bytes read straight into the caller's memory / through the bounce buffer (every file; MAYA_NC_TIER_STATS)
    static std::atomic<uint64_t> & direct_bytes() { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & bounce_bytes() { static std::atomic<uint64_t> v{0}; return v; }
    size_t alignment() const { return align_; }
    // MAYA_NC_SSD_CACHED: the bytes read through the page cache - those it already held / those read from the disk
    static std::atomic<uint64_t> & cached_hit_bytes() { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & cached_disk_bytes() { static std::atomic<uint64_t> v{0}; return v; }

    // MAYA_NC_SSD_CACHED: the same bytes as read_at, through the page cache (a buffered descriptor of the file, opened
    // once beside an O_DIRECT one).  What the cache holds is copied without waiting (RWF_NOWAIT, Linux); for the rest
    // the kernel is asked to read the whole range at once (advise_willneed - many requests in flight, as one O_DIRECT
    // read has) and then waited for.  The pages stay cached (no DONTNEED): the LRU keeps the hot ones in free RAM,
    // and the kernel takes them back when anything needs the memory - they count as MemAvailable.  hit (optional): the
    // bytes the cache held (copied without waiting), for the keep set's stats (MAYA_NC_SSD_KEEP_GIB)
    bool read_cached(void * dst, size_t n, uint64_t offset, size_t * hit = nullptr) {
        if (n == 0) { return true; }
#ifdef _WIN32
        (void) dst;
        (void) offset;
        return false;
#else
        if (fd_ < 0 || offset >= size_ || n > size_ - offset) { return false; }
        const int f = cached_fd();
        if (f < 0) { return false; }
        uint8_t * out = static_cast<uint8_t *>(dst);
        size_t done = 0;
#if defined(__linux__) && defined(RWF_NOWAIT)
        while (done < n) {
            struct iovec iv{out + done, n - done};
            const ssize_t r = ::preadv2(f, &iv, 1, (off_t) (offset + done), RWF_NOWAIT);
            if (r <= 0) { break; }   // (EAGAIN: the next page is not cached; anything else: the plain path below)
            done += (size_t) r;
        }
        cached_hit_bytes().fetch_add(done, std::memory_order_relaxed);
#endif
        if (hit != nullptr) { *hit = done; }
        if (done == n) { return true; }
        advise_willneed(offset + done, n - done);
        const size_t miss = n - done;
        while (done < n) {
            const ssize_t r = ::pread(f, out + done, n - done, (off_t) (offset + done));
            if (r < 0) {
                if (errno == EINTR) { continue; }
                return false;
            }
            if (r == 0) { break; }
            done += (size_t) r;
        }
        cached_disk_bytes().fetch_add(miss, std::memory_order_relaxed);
        return done == n;
#endif
    }

    // MAYA_NC_SSD_KEEP_GIB: drop the page cache's pages of [off, off + n) (POSIX_FADV_DONTNEED) - only the pages wholly
    // inside the range (its first and last partial page may hold a neighbouring expert's bytes, which may be in the
    // keep set; the kernel itself skips a folio that reaches past the range).  Clean pages of a read-only file:
    // nothing is written back.  Not on Linux: nothing.  The bytes dropped
    uint64_t drop_cached(uint64_t off, uint64_t n) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (n == 0 || fd_ < 0) { return 0; }
        const int f = cached_fd();
        if (f < 0) { return 0; }
        static const uint64_t ps = []() {
            const long r = ::sysconf(_SC_PAGESIZE);
            return r > 0 ? (uint64_t) r : (uint64_t) 4096;
        }();
        const uint64_t p0 = ((off + ps - 1u) / ps) * ps;
        const uint64_t p1 = ((off + n) / ps) * ps;
        if (p1 <= p0) { return 0; }
        (void) ::posix_fadvise(f, (off_t) p0, (off_t) (p1 - p0), POSIX_FADV_DONTNEED);
        return p1 - p0;
#else
        (void) off;
        (void) n;
        return 0;
#endif
    }

    // MAYA_NC_SSD_KEEP_WARM: read [off, off + n) through the page cache into buf (cap bytes, a scratch buffer) - the
    // pages stay cached.  Not counted in the read stats.  False on a failed read
    bool warm_read(uint64_t off, uint64_t n, uint8_t * buf, size_t cap) {
#ifdef _WIN32
        (void) off; (void) n; (void) buf; (void) cap;
        return false;
#else
        if (fd_ < 0 || buf == nullptr || cap == 0 || off >= size_) { return false; }
        const int f = cached_fd();
        if (f < 0) { return false; }
        const uint64_t end = std::min<uint64_t>(off + n, size_);
        while (off < end) {
            const size_t want = (size_t) std::min<uint64_t>(cap, end - off);
            const ssize_t r = ::pread(f, buf, want, (off_t) off);
            if (r < 0) {
                if (errno == EINTR) { continue; }
                return false;
            }
            if (r == 0) { break; }
            off += (uint64_t) r;
        }
        return true;
#endif
    }

    // Ask the kernel to read [off, off + n) into the page cache and return (POSIX_FADV_WILLNEED).  The kernel reads at
    // most a readahead window (read_ahead_kb / the device's largest request) a call, so the range goes in pieces of
    // 128 KiB, every piece's I/O submitted before the first completes.  Not on Linux: nothing.
    void advise_willneed(uint64_t off, uint64_t n) {
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
        if (n == 0 || fd_ < 0) { return; }
        const int f = cached_fd();
        if (f < 0) { return; }
        constexpr uint64_t kPiece = 128u << 10;
        const uint64_t end = std::min<uint64_t>(off + n, size_);
        for (uint64_t o = off - (off % 4096u); o < end; o += kPiece) {
            (void) ::posix_fadvise(f, (off_t) o, (off_t) std::min<uint64_t>(kPiece, end - o), POSIX_FADV_WILLNEED);
        }
#else
        (void) off;
        (void) n;
#endif
    }

    // Test-only fault injection hooks (no-ops unless explicitly configured by unit tests).
    // fail_mode: 0 = off, 1 = immediate unsupported direct error, 2 = pending unsupported direct error.
    void set_test_direct_fail_mode(int fail_mode) {
        test_direct_fail_mode_.store(fail_mode, std::memory_order_release);
    }
    void set_test_max_read_chunk(size_t max_bytes) {
        test_max_read_chunk_.store(max_bytes, std::memory_order_release);
    }
    void set_test_zero_progress(bool enable) {
        test_zero_progress_.store(enable, std::memory_order_release);
    }

    bool read_at(void * dst, size_t n, uint64_t offset) {
        if (n == 0) { return true; }
        if (!dst || offset >= size_ || n > size_ - offset) { return false; }
        uint8_t * out = static_cast<uint8_t *>(dst);
#ifdef _WIN32
        if (h_ == INVALID_HANDLE_VALUE) { return false; }
        if (!direct_.load(std::memory_order_acquire)) {
            return buffered_read_win(out, n, offset);
        }
        const size_t a = align_;
        size_t done = 0;
        if ((offset % a) == 0 && (reinterpret_cast<uintptr_t>(out) % a) == 0 && n >= a) {
            const size_t body = n - (n % a);
            const int64_t r = win_read_handle(h_, out, body, offset, /*caller_mem=*/true, /*is_dio=*/true);
            if (r == -2) {
                // Caller buffer rejected by unbuffered ReadFile (e.g. GPU-mapped / pinned memory):
                // keep FILE_FLAG_NO_BUFFERING via the aligned bounce buffer below.
                done = 0;
            } else if (r < 0) {
                return buffered_read_win(out, n, offset);
            } else if (r == 0) {
                return false;
            } else {
                done = (size_t) r;
                if (done < body && !direct_.load(std::memory_order_acquire)) {
                    return buffered_read_win(out + done, n - done, offset + done);
                }
            }
        }
        static thread_local AlignedBounce tl_bounce;
        const size_t cap = std::max<size_t>(a, 2u << 20);
        while (done < n) {
            if (!direct_.load(std::memory_order_acquire)) {
                return buffered_read_win(out + done, n - done, offset + done);
            }
            const uint64_t pos   = offset + done;
            const uint64_t start = pos - (pos % a);
            const size_t   skip  = (size_t) (pos - start);
            const size_t   want  = std::min<size_t>(((skip + (n - done) + a - 1u) / a) * a, cap);
            uint8_t * b = tl_bounce.get(want, std::max<size_t>(a, 4096u));
            if (!b) { return false; }
            const int64_t r = win_read_handle(h_, b, want, start, /*caller_mem=*/false, /*is_dio=*/true);
            if (r < 0) { return buffered_read_win(out + done, n - done, pos); }
            if ((size_t) r <= skip) { return false; }
            const size_t got = std::min<size_t>((size_t) r - skip, n - done);
            if (got == 0) { return false; }
            std::memcpy(out + done, b + skip, got);
            done += got;
        }
        return done == n;
#else
        if (fd_ < 0) { return false; }
        if (!direct_.load(std::memory_order_acquire)) {
            return buffered_read(out, n, offset);
        }
        const size_t a = align_;
        size_t done = 0;
        static thread_local AlignedBounce tl_bounce;
        // The destination and the file offset the same distance into a block (both on one: the distance 0): the
        // blocks between go straight into the destination - only the partial first and last block pass through the
        // bounce buffer.  (A staging ring slot is laid out for this: the backend's ssd_ring_congruent_.)
        const size_t mis  = (size_t) (offset % a);
        const size_t head = (a - mis) % a;
        if (mis == (size_t) (reinterpret_cast<uintptr_t>(out) % a) && n >= head + a) {
            bool head_ok = true;
            if (head != 0) {
                uint8_t * b = tl_bounce.get(a, std::max<size_t>(a, 4096u));
                head_ok = b != nullptr && direct_pread(b, a, offset - mis, false) == (int64_t) a;
                if (head_ok) { std::memcpy(out, b + mis, head); }
            }
            if (head_ok) {
                const size_t body = (n - head) - ((n - head) % a);
                const int64_t r = direct_pread(out + head, body, offset + head, true);
                if (r == -2) {
                    // EFAULT on caller-supplied USM/device-mapped host memory: keep O_DIRECT via aligned
                    // anonymous bounce buffer below instead of polluting the OS page cache via buffered_read.
                    done = 0;
                } else if (r < 0) {
                    return buffered_read(out, n, offset);
                } else if (r == 0) {
                    return false;
                } else {
                    done = head + (size_t) r;
                    direct_bytes().fetch_add((size_t) r, std::memory_order_relaxed);
                    if ((size_t) r < body && !direct_.load(std::memory_order_acquire)) {
                        return buffered_read(out + done, n - done, offset + done);
                    }
                }
            }
        }
        const size_t cap = std::max<size_t>(a, 2u << 20);
        while (done < n) {
            if (!direct_.load(std::memory_order_acquire)) {
                return buffered_read(out + done, n - done, offset + done);
            }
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
            if (got == 0) { return false; }
            std::memcpy(out + done, b + skip, got);
            done += got;
            bounce_bytes().fetch_add(got, std::memory_order_relaxed);
        }
        return done == n;
#endif
    }

  private:
#ifdef _WIN32
    HANDLE buffered_handle_win() {
        // Primary handle's original unbuffered mode is immutable: only reuse h_ if it was opened buffered.
        if (!h_unbuffered_) { return h_; }
        std::lock_guard<std::mutex> lk(mu_);
        if (bh_ == INVALID_HANDLE_VALUE && !wpath_.empty()) {
            bh_ = ::CreateFileW(wpath_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        }
        return bh_;
    }

    int64_t classify_win_read_error(DWORD e, bool caller_mem, bool is_dio) {
        if (is_dio && caller_mem &&
            (e == ERROR_INVALID_USER_BUFFER || e == ERROR_NOACCESS ||
             e == ERROR_INVALID_PARAMETER || e == ERROR_NOT_ENOUGH_MEMORY)) {
            return -2;
        }
        if (is_dio &&
            (e == ERROR_INVALID_PARAMETER || e == ERROR_NOT_SUPPORTED ||
             e == ERROR_INVALID_FUNCTION || e == ERROR_GEN_FAILURE)) {
            direct_.store(false, std::memory_order_release);
        }
        return -1;
    }

    int64_t win_read_handle(HANDLE h, void * buf, size_t n, uint64_t off, bool caller_mem, bool is_dio) {
        static thread_local WinOverlappedEvent tl_ev;
        if (!tl_ev.ev) { return -1; }
        size_t done = 0;
        const size_t max_chunk = test_max_read_chunk_.load(std::memory_order_acquire);
        while (done < n) {
            if (test_zero_progress_.load(std::memory_order_acquire)) {
                break;
            }
            if (is_dio) {
                const int fm = test_direct_fail_mode_.load(std::memory_order_acquire);
                if (fm == 1) {
                    return classify_win_read_error(ERROR_NOT_SUPPORTED, caller_mem, /*is_dio=*/true);
                }
                if (fm == 2) {
                    // Simulate pending completion error (GetOverlappedResult failure).
                    return classify_win_read_error(ERROR_NOT_SUPPORTED, caller_mem, /*is_dio=*/true);
                }
            }
            OVERLAPPED ov{};
            const uint64_t at = off + done;
            ov.Offset     = (DWORD) (at & 0xffffffffull);
            ov.OffsetHigh = (DWORD) (at >> 32);
            ov.hEvent     = tl_ev.ev;
            ::ResetEvent(tl_ev.ev);
            size_t step = std::min<size_t>(n - done, (size_t) (1u << 28));
            if (max_chunk > 0) {
                size_t cap_step = max_chunk;
                if (is_dio && align_ > 0) {
                    cap_step = std::max<size_t>(align_, (cap_step / align_) * align_);
                }
                step = std::min<size_t>(step, cap_step);
            }
            const DWORD want = (DWORD) step;
            DWORD got = 0;
            if (!::ReadFile(h, static_cast<uint8_t *>(buf) + done, want, nullptr, &ov)) {
                const DWORD e = ::GetLastError();
                if (e == ERROR_HANDLE_EOF) { break; }
                if (e != ERROR_IO_PENDING) {
                    return classify_win_read_error(e, caller_mem, is_dio);
                }
            }
            if (!::GetOverlappedResult(h, &ov, &got, TRUE)) {
                const DWORD e = ::GetLastError();
                if (e == ERROR_HANDLE_EOF) { break; }
                return classify_win_read_error(e, caller_mem, is_dio);
            }
            if (got == 0) { break; }
            done += (size_t) got;
            // On an unbuffered handle, reaching EOF or receiving a non-sector-aligned final tail
            // means no further aligned ReadFile is possible; stop cleanly without issuing an unaligned read.
            if (is_dio && (off + done >= size_ || (align_ > 0 && (got % align_) != 0))) { break; }
        }
        return (int64_t) done;
    }

    bool buffered_read_win(uint8_t * out, size_t n, uint64_t off) {
        const HANDLE h = buffered_handle_win();
        if (h == INVALID_HANDLE_VALUE) { return false; }
        const int64_t r = win_read_handle(h, out, n, off, /*caller_mem=*/false, /*is_dio=*/false);
        return r >= 0 && (size_t) r == n;
    }

    HANDLE       h_            = INVALID_HANDLE_VALUE;
    HANDLE       bh_           = INVALID_HANDLE_VALUE;
    bool         h_unbuffered_ = false;
    std::wstring wpath_;
    std::mutex   mu_;
#else
    // The descriptor of the page-cache path: the buffered one (opened once), told the reads are random so a read
    // brings in its own range and no readahead window past it (the next expert in the file is rarely the next read)
    int cached_fd() {
        const int f = buffered_fd();
        if (f >= 0 && f != fd_) {
            std::call_once(random_once_, [f]() {
#if defined(__linux__) && defined(POSIX_FADV_RANDOM)
                (void) ::posix_fadvise(f, 0, 0, POSIX_FADV_RANDOM);
#else
                (void) f;
#endif
            });
        }
        return f;
    }

    int buffered_fd() {
        // Primary descriptor's original O_DIRECT mode is immutable: only reuse fd_ if opened buffered.
        if (!fd_direct_) { return fd_; }
        std::lock_guard<std::mutex> lk(mu_);
        if (bfd_ < 0 && !path_.empty()) {
            bfd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        }
        return bfd_;
    }

    int64_t direct_pread(void * buf, size_t n, uint64_t off, bool caller_mem) {
        size_t done = 0;
        const size_t max_chunk = test_max_read_chunk_.load(std::memory_order_acquire);
        while (done < n) {
            if (test_zero_progress_.load(std::memory_order_acquire)) {
                break;
            }
            if (test_direct_fail_mode_.load(std::memory_order_acquire) != 0) {
                direct_.store(false, std::memory_order_release);
                return -1;
            }
            size_t step = n - done;
            if (max_chunk > 0) {
                const size_t cap_step = align_ > 0 ? std::max<size_t>(align_, (max_chunk / align_) * align_) : max_chunk;
                step = std::min<size_t>(step, cap_step);
            }
            const ssize_t rr = ::pread(fd_, static_cast<uint8_t *>(buf) + done, step, (off_t) (off + done));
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
        const size_t max_chunk = test_max_read_chunk_.load(std::memory_order_acquire);
        while (done < n) {
            if (test_zero_progress_.load(std::memory_order_acquire)) {
                break;
            }
            size_t step = n - done;
            if (max_chunk > 0) {
                step = std::min<size_t>(step, max_chunk);
            }
            const ssize_t r = ::pread(f, out + done, step, (off_t) (off + done));
            if (r < 0) {
                if (errno == EINTR) { continue; }
                return false;
            }
            if (r == 0) { break; }
            done += (size_t) r;
        }
        return done == n;
    }

    int        fd_        = -1;
    int        bfd_       = -1;
    bool       fd_direct_ = false;
    std::mutex mu_;
    std::once_flag random_once_;
#endif
    std::string         path_;
    uint64_t            size_ = 0;
    size_t              align_ = 4096;
    std::atomic<bool>   direct_{false};
    std::atomic<int>    test_direct_fail_mode_{0};
    std::atomic<size_t> test_max_read_chunk_{0};
    std::atomic<bool>   test_zero_progress_{false};
};

// Read [file_off, file_off + nbytes) into dst without growing the process mapped working set:
// uses DirectFile when unbuffered direct I/O is active, else copies from mmap_src and (when
// allow_drop is true) immediately drops clean mapped pages from the process working set.
inline bool read_slice_no_cache(DirectFile * df, const uint8_t * mmap_src, uint64_t file_off,
                                uint8_t * dst, size_t nbytes, bool allow_drop) {
    if (nbytes == 0) { return true; }
    if (!dst) { return false; }
    if (df && df->is_open() && df->is_direct() && df->read_at(dst, nbytes, file_off)) {
        return true;
    }
    if (!mmap_src) {
        return df && df->is_open() && df->read_at(dst, nbytes, file_off);
    }
    std::memcpy(dst, mmap_src, nbytes);
    if (allow_drop) { drop_clean_pages(mmap_src, nbytes); }
    return true;
}

struct SsdCopyJob {
    uint8_t *       dst = nullptr;
    const uint8_t * mmap_src = nullptr;
    DirectFile *    df = nullptr;
    uint64_t        file_off = 0;
    size_t          nbytes = 0;
    // MAYA_NC_SSD_KEEP_GIB (page-cache reads only): -1 the knob is off (a plain read_cached); 1 the expert is in the
    // keep set (read_cached, its pages stay cached); 0 it is not (read_cached, then its pages dropped: DONTNEED)
    int8_t          keep = -1;
};

// MAYA_NC_SSD_KEEP_GIB: the page-cache reads of the keep set and of the other NVMe experts (MAYA_NC_TIER_STATS) - the
// bytes, those the cache held (copied without waiting), those of reads above 10 GB/s, and the bytes dropped after
// the other experts' reads.  active / last_ns: reads in flight and when the last one ended (the warm thread waits
// for a quiet drive)
struct KeepStats {
    static std::atomic<uint64_t> & keep_bytes()  { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & keep_hit()    { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & keep_fast()   { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & other_bytes() { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & other_hit()   { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & other_fast()  { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & dropped()     { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & warmed()      { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<int> &      active()      { static std::atomic<int> v{0}; return v; }
    static std::atomic<int64_t> &  last_ns()     { static std::atomic<int64_t> v{0}; return v; }
    static int64_t now_ns() {
        return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }
};

// MAYA_NC_SSD_KEEP_GIB: an NVMe-tier expert the keep set may take - its block, its id, its bytes (up + down), its
// heat (the expert profile's hits; 0 without one) and its rank among the block's NVMe experts in the placement's
// order (0 = the hottest the placement left to the NVMe tier)
struct KeepCandidate {
    uint32_t layer = 0;
    uint32_t eid   = 0;
    uint64_t bytes = 0;
    uint64_t hits  = 0;
    uint32_t rank  = 0;
};

// The keep set: the hottest candidates (hits, then rank - without a profile the blocks take turns - then block and
// id) while their bytes fit budget; one that does not fit is passed over for a smaller one.  Returns the indices
// into c, hottest first (the warm thread's order)
inline std::vector<size_t> select_keep_set(const std::vector<KeepCandidate> & c, uint64_t budget) {
    std::vector<size_t> idx(c.size());
    for (size_t i = 0; i < c.size(); ++i) { idx[i] = i; }
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        const KeepCandidate & x = c[a];
        const KeepCandidate & y = c[b];
        if (x.hits != y.hits) { return x.hits > y.hits; }
        if (x.rank != y.rank) { return x.rank < y.rank; }
        if (x.layer != y.layer) { return x.layer < y.layer; }
        return x.eid < y.eid;
    });
    std::vector<size_t> out;
    uint64_t used = 0;
    for (size_t i : idx) {
        if (c[i].bytes == 0 || c[i].bytes > budget - used) { continue; }
        used += c[i].bytes;
        out.push_back(i);
        if (used == budget) { break; }
    }
    return out;
}

// MemAvailable (Linux, /proc/meminfo); UINT64_MAX where it cannot be read
inline uint64_t mem_available_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    uint64_t kb = 0;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") { return kb * 1024ull; }
    }
#endif
    return UINT64_MAX;
}

// MAYA_NC_TIER_STATS: every NVMe-tier read run_ssd_jobs makes (an expert's part: the ring fill, the prefetch thread's)
// - how many, the bytes, the time each took (summed over the reader threads), and those that ran above 10 GB/s: no
// drive behind this tier does that, so they are the reads the page cache held (MAYA_NC_SSD_CACHED=1).  The rest ran
// at the drive's speed
struct ReadStats {
    static constexpr double kFastBytesPerSec = 10e9;
    static std::atomic<uint64_t> & reads()      { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & bytes()      { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & ns()         { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & fast_reads() { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & fast_bytes() { static std::atomic<uint64_t> v{0}; return v; }
    static std::atomic<uint64_t> & fast_ns()    { static std::atomic<uint64_t> v{0}; return v; }
    static void add(uint64_t n, uint64_t t_ns) {
        reads().fetch_add(1, std::memory_order_relaxed);
        bytes().fetch_add(n, std::memory_order_relaxed);
        ns().fetch_add(t_ns, std::memory_order_relaxed);
        if ((double) n * 1e9 > kFastBytesPerSec * (double) std::max<uint64_t>(1, t_ns)) {
            fast_reads().fetch_add(1, std::memory_order_relaxed);
            fast_bytes().fetch_add(n, std::memory_order_relaxed);
            fast_ns().fetch_add(t_ns, std::memory_order_relaxed);
        }
    }
};

// cached (MAYA_NC_SSD_CACHED): the reads go through the page cache (DirectFile::read_cached) and the mapped fallback
// keeps its pages - drop_mmap is then not applied.  A job's keep class (MAYA_NC_SSD_KEEP_GIB, cached only): 1 as
// any cached read, 0 its pages dropped once read (DirectFile::drop_cached) so that the other NVMe experts never push
// the keep set out of the cache; both counted in KeepStats
inline void run_ssd_jobs(const std::vector<SsdCopyJob> & jobs, bool drop_mmap, bool cached = false) {
    if (jobs.empty()) { return; }
    struct ActiveGuard {
        ActiveGuard() { KeepStats::active().fetch_add(1, std::memory_order_relaxed); }
        ~ActiveGuard() {
            KeepStats::last_ns().store(KeepStats::now_ns(), std::memory_order_relaxed);
            KeepStats::active().fetch_sub(1, std::memory_order_relaxed);
        }
    } active_guard;
    auto run_one = [drop_mmap, cached](const SsdCopyJob & j) {
        const auto t0 = std::chrono::steady_clock::now();
        auto done = [&]() -> uint64_t {
            const uint64_t t = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            ReadStats::add(j.nbytes, t);
            return t;
        };
        const bool klass = cached && j.keep >= 0;
        size_t hit = 0;
        if (j.df && j.df->is_open() &&
            (cached ? j.df->read_cached(j.dst, j.nbytes, j.file_off, klass ? &hit : nullptr)
                    : j.df->read_at(j.dst, j.nbytes, j.file_off))) {
            const uint64_t t = done();
            if (klass) {
                const bool fast = (double) j.nbytes * 1e9 > ReadStats::kFastBytesPerSec * (double) std::max<uint64_t>(1, t);
                if (j.keep > 0) {
                    KeepStats::keep_bytes().fetch_add(j.nbytes, std::memory_order_relaxed);
                    KeepStats::keep_hit().fetch_add(hit, std::memory_order_relaxed);
                    if (fast) { KeepStats::keep_fast().fetch_add(j.nbytes, std::memory_order_relaxed); }
                } else {
                    KeepStats::other_bytes().fetch_add(j.nbytes, std::memory_order_relaxed);
                    KeepStats::other_hit().fetch_add(hit, std::memory_order_relaxed);
                    if (fast) { KeepStats::other_fast().fetch_add(j.nbytes, std::memory_order_relaxed); }
                    KeepStats::dropped().fetch_add(j.df->drop_cached(j.file_off, j.nbytes), std::memory_order_relaxed);
                }
            }
            return;
        }
        std::memcpy(j.dst, j.mmap_src, j.nbytes);
        if (drop_mmap && !cached) { drop_clean_pages(j.mmap_src, j.nbytes); }
        done();
    };
    // MAYA_NC_SSD_SPLIT_KB=n (opt-in, 256 .. 65536): each job is cut into pieces of n KiB (cut at multiples of n KiB
    // of the file, so the pieces' page-cache drops line up) and the pieces go to the reader threads - a decode block
    // that misses one or two experts (two to four jobs) reads them with every thread instead of one, the drive
    // seeing that many reads in flight.  The same bytes to the same places: only who reads which part changes
    static const uint64_t split_b = [] {
        const char * v = std::getenv("MAYA_NC_SSD_SPLIT_KB");
        const long kb = v != nullptr ? std::atol(v) : 0;
        return kb <= 0 ? (uint64_t) 0 : (uint64_t) std::min(65536L, std::max(256L, kb)) * 1024ull;
    }();
    std::vector<SsdCopyJob> pieces;
    const std::vector<SsdCopyJob> * work = &jobs;
    if (split_b != 0) {
        for (const SsdCopyJob & j : jobs) {
            uint64_t done = 0;
            while (done < j.nbytes) {
                const uint64_t at   = j.file_off + done;
                const uint64_t next = (at / split_b + 1) * split_b;   // (the next cut of the file)
                const uint64_t n    = std::min<uint64_t>(j.nbytes - done, next - at);
                SsdCopyJob q = j;
                q.dst      = j.dst + done;
                q.mmap_src = j.mmap_src != nullptr ? j.mmap_src + done : nullptr;
                q.file_off = at;
                q.nbytes   = (size_t) n;
                pieces.push_back(q);
                done += n;
            }
        }
        work = &pieces;
    }
    const std::vector<SsdCopyJob> & wk = *work;
    if (wk.size() < 4) {
        for (const auto & j : wk) { run_one(j); }
        return;
    }
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    // MAYA_NC_SSD_THREADS: the readers of one staging call (8; 1 .. 32)
    static const size_t max_nt = [] {
        const char * v = std::getenv("MAYA_NC_SSD_THREADS");
        const int n = v != nullptr ? std::atoi(v) : 8;
        return (size_t) std::min(32, std::max(1, n));
    }();
    const size_t nt = std::min<size_t>({wk.size(), (size_t) hw, max_nt});
    std::vector<std::thread> th;
    th.reserve(nt);
    for (size_t t = 0; t < nt; ++t) {
        th.emplace_back([&wk, t, nt, &run_one]() {
            for (size_t i = t; i < wk.size(); i += nt) {
                run_one(wk[i]);
            }
        });
    }
    for (auto & x : th) { x.join(); }
}

// MAYA_NC_SSD_AHEAD: one thread that asks the kernel to read file ranges into the page cache (advise_willneed) - the
// experts a block is expected to read, while the block before it computes.  Nothing waits for it: post() replaces
// whatever is still queued (a newer block's ranges make an older block's moot - that block is reading its own now),
// and a range it never reaches, or reads for nothing, costs only the bandwidth.  It touches no ring slot and no
// pointer table; the reads that fill the ring stay where they were (run_ssd_jobs), and find the pages cached.
class AheadReader {
  public:
    struct Range {
        DirectFile * df  = nullptr;
        uint64_t     off = 0;
        uint64_t     n   = 0;
    };
    AheadReader() = default;
    AheadReader(const AheadReader &) = delete;
    AheadReader & operator=(const AheadReader &) = delete;
    ~AheadReader() { stop(); }

    void post(std::vector<Range> && rs) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) { return; }
            if (!th_.joinable()) { th_ = std::thread([this]() { run(); }); }
            q_    = std::move(rs);
            head_ = 0;
        }
        cv_.notify_one();
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            q_.clear();
            head_ = 0;
        }
        cv_.notify_one();
        if (th_.joinable()) { th_.join(); }
    }
    // the bytes advised (MAYA_NC_TIER_STATS)
    static std::atomic<uint64_t> & advised_bytes() { static std::atomic<uint64_t> v{0}; return v; }

  private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this]() { return stop_ || head_ < q_.size(); });
            if (stop_) { return; }
            const Range r = q_[head_++];
            lk.unlock();
            if (r.df != nullptr && r.df->is_open()) {
                r.df->advise_willneed(r.off, r.n);
                advised_bytes().fetch_add(r.n, std::memory_order_relaxed);
            }
            lk.lock();
        }
    }

    std::mutex              mu_;
    std::condition_variable cv_;
    std::vector<Range>      q_;
    size_t                  head_ = 0;
    bool                    stop_ = false;
    std::thread             th_;
};

// MAYA_NC_SSD_PREFETCH: one thread that runs ring reads (run_ssd_jobs) the main thread queued - a MoE block's NVMe
// experts, into ring slots the main thread assigned and no pointer table names yet - while the cards and the helper
// compute the blocks before it.  The main thread owns the ring's bookkeeping and the tables; this thread only copies
// bytes.  wait() returns once everything posted so far is in the ring.  stop() finishes the batch it is in and drops
// the rest (the owner calls it before the ring's memory goes).
class RingReader {
  public:
    RingReader() = default;
    RingReader(const RingReader &) = delete;
    RingReader & operator=(const RingReader &) = delete;
    ~RingReader() { stop(); }

    void post(std::vector<SsdCopyJob> && jobs, bool drop_mmap, bool cached) {
        if (jobs.empty()) { return; }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) { return; }
            if (!th_.joinable()) { th_ = std::thread([this]() { run(); }); }
            drop_mmap_ = drop_mmap;
            cached_    = cached;
            for (SsdCopyJob & j : jobs) { q_.push_back(j); }
        }
        cv_.notify_one();
    }
    // true when it had to wait (something posted was still being read)
    bool wait() {
        std::unique_lock<std::mutex> lk(mu_);
        if (q_.empty() && !busy_) { return false; }
        done_cv_.wait(lk, [this]() { return (q_.empty() && !busy_) || stop_; });
        return true;
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            q_.clear();
        }
        cv_.notify_one();
        done_cv_.notify_all();
        if (th_.joinable()) { th_.join(); }
    }
    // the bytes read (MAYA_NC_TIER_STATS)
    static std::atomic<uint64_t> & read_bytes() { static std::atomic<uint64_t> v{0}; return v; }

  private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this]() { return stop_ || !q_.empty(); });
            if (stop_) { return; }
            std::vector<SsdCopyJob> batch;
            batch.swap(q_);
            const bool drop = drop_mmap_, cached = cached_;
            busy_ = true;
            lk.unlock();
            uint64_t n = 0;
            for (const SsdCopyJob & j : batch) { n += j.nbytes; }
            run_ssd_jobs(batch, drop, cached);
            read_bytes().fetch_add(n, std::memory_order_relaxed);
            lk.lock();
            busy_ = false;
            if (q_.empty()) { done_cv_.notify_all(); }
        }
    }

    std::mutex              mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<SsdCopyJob> q_;
    bool                    busy_ = false;
    bool                    stop_ = false;
    bool                    drop_mmap_ = true;
    bool                    cached_ = false;
    std::thread             th_;
};

// MAYA_NC_SSD_KEEP_WARM=1: one low-priority thread that reads the keep set into the page cache once after the load,
// hottest first, so that the first requests find it there.  It never competes with a ring read: before each piece
// (warm_piece bytes) it waits until no run_ssd_jobs is in flight and none ended in the last quiet_ms, so a ring
// read waits at most for one piece.  It runs at nice 19 and in the idle I/O class (Linux; where the scheduler
// honours it).  It stops when MemAvailable falls below floor (the cache it adds would only push something out), at
// the end of the list, or at stop().  The pages it reads are those the keep set's reads would cache anyway
class KeepWarmer {
  public:
    struct Range {
        DirectFile * df  = nullptr;
        uint64_t     off = 0;
        uint64_t     n   = 0;
    };
    KeepWarmer() = default;
    KeepWarmer(const KeepWarmer &) = delete;
    KeepWarmer & operator=(const KeepWarmer &) = delete;
    ~KeepWarmer() { stop(); }

    void start(std::vector<Range> && rs, uint64_t floor, int quiet_ms = 100, size_t warm_piece = 1u << 20) {
        stop();
        stop_.store(false, std::memory_order_relaxed);
        done_.store(false, std::memory_order_relaxed);
        rs_ = std::move(rs);
        floor_ = floor;
        quiet_ns_ = (int64_t) std::max(0, quiet_ms) * 1000000;
        piece_ = std::max<size_t>(4096u, warm_piece);
        th_ = std::thread([this]() { run(); });
    }
    void stop() {
        stop_.store(true, std::memory_order_relaxed);
        if (th_.joinable()) { th_.join(); }
    }
    bool done() const { return done_.load(std::memory_order_relaxed); }
    // why it ended: 0 still running / the list read, 1 MemAvailable below the floor, 2 a read failed, 3 stopped
    int why() const { return why_.load(std::memory_order_relaxed); }

  private:
    void run() {
#if defined(__linux__)
        (void) ::setpriority(PRIO_PROCESS, (id_t) ::syscall(SYS_gettid), 19);
#if defined(SYS_ioprio_set)
        // IOPRIO_WHO_PROCESS (1) with 0: this thread; IOPRIO_CLASS_IDLE (3) << IOPRIO_CLASS_SHIFT (13)
        (void) ::syscall(SYS_ioprio_set, 1, 0, 3 << 13);
#endif
#endif
        std::vector<uint8_t> buf(piece_);
        uint64_t since_check = 0;
        int why = 0;
        for (const Range & r : rs_) {
            if (r.df == nullptr || !r.df->is_open()) { continue; }
            for (uint64_t o = 0; o < r.n && why == 0;) {
                // a quiet drive: no ring read in flight and none for quiet_ns_
                for (;;) {
                    if (stop_.load(std::memory_order_relaxed)) { why = 3; break; }
                    const bool busy = KeepStats::active().load(std::memory_order_relaxed) > 0 ||
                                      KeepStats::now_ns() - KeepStats::last_ns().load(std::memory_order_relaxed) < quiet_ns_;
                    if (!busy) { break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                if (why != 0) { break; }
                if (since_check >= (256ull << 20) || since_check == 0) {
                    since_check = 0;
                    if (mem_available_bytes() < floor_) { why = 1; break; }
                }
                const uint64_t n = std::min<uint64_t>(piece_, r.n - o);
                if (!r.df->warm_read(r.off + o, n, buf.data(), buf.size())) { why = 2; break; }
                KeepStats::warmed().fetch_add(n, std::memory_order_relaxed);
                since_check += n;
                o += n;
            }
            if (why != 0) { break; }
        }
        why_.store(why, std::memory_order_relaxed);
        done_.store(true, std::memory_order_relaxed);
    }

    std::vector<Range> rs_;
    uint64_t           floor_ = 0;
    int64_t            quiet_ns_ = 0;
    size_t             piece_ = 1u << 20;
    std::atomic<bool>  stop_{false};
    std::atomic<bool>  done_{false};
    std::atomic<int>   why_{0};
    std::thread        th_;
};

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
