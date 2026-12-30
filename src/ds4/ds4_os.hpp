// src/ds4/ds4_os.hpp - the few OS services maya-ds4 needs, on Linux and on Windows: files read at an offset and
// mapped read-only (the experts read in place), page-cache hints, anonymous host memory on a NUMA node, thread pinning,
// each NUMA node's physical cores, the RAM this process can still get.  (On Windows as src/core/expert_source.cpp
// does it for GLM: no FILE_FLAG_RANDOM_ACCESS - the page cache must keep what it read.)
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>   // (K32QueryWorkingSetEx: kernel32's, no psapi.lib)
#include "maya/platform/commit.hpp"
#else
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace maya::ds4::os {

using fd_t = intptr_t;
constexpr fd_t kBadFd = -1;

#if defined(_WIN32)
inline std::wstring wide(const std::string& s) {   // UTF-8 -> UTF-16 (a path with non-ASCII characters)
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t) (n > 0 ? n : 1), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}
#endif

/// A file opened for reading (kBadFd: it could not be).
inline fd_t open_ro(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
#endif
}
/// The same file opened for unbuffered reads (Linux: O_DIRECT - no page cache, the disk straight into the buffer;
/// kBadFd where the filesystem refuses it, or on Windows, whose unbuffered reads of a mapped file take a slow path)
inline fd_t open_direct(const std::string& path) {
#if defined(_WIN32)
    (void) path;
    return kBadFd;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    return fd < 0 ? kBadFd : (fd_t) fd;
#endif
}
/// [off, off + n) through an unbuffered descriptor into dst, a kDirectAlign-aligned buffer of at least
/// direct_span(off, n) bytes: the file read from off rounded down, so the bytes land at dst + (off % kDirectAlign).
/// False if a read fails (the caller reads buffered instead, the same bytes). A descriptor whose read the system
/// refused (any errno but EFAULT) takes no more unbuffered reads - each later call returns false at once - and the first
/// refusal is logged with its errno and file. EFAULT (#1076) is the destination's doing, memory O_DIRECT cannot pin:
/// that call alone returns false (logged once) and the descriptor keeps its unbuffered reads.
constexpr uint64_t kDirectAlign = 4096;
inline uint64_t direct_span(uint64_t off, uint64_t n) {
    const uint64_t a0 = off & ~(kDirectAlign - 1), a1 = (off + n + kDirectAlign - 1) & ~(kDirectAlign - 1);
    return a1 - a0;
}
#if !defined(_WIN32)
struct DirectRefused {
    std::mutex mu;
    std::vector<int> fds;      // (the refused descriptors)
    std::atomic<int> n{0};     // (their count: 0 - the reads take no lock)
    bool said = false;
    std::atomic<bool> said_dst{false};   // (the EFAULT line: once)
};
inline DirectRefused& direct_refused() {
    static DirectRefused r;
    return r;
}
inline bool direct_is_refused(int fd) {
    DirectRefused& r = direct_refused();
    if (r.n.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> lk(r.mu);
    return std::find(r.fds.begin(), r.fds.end(), fd) != r.fds.end();
}
inline void direct_refuse(int fd, int err) {
    DirectRefused& r = direct_refused();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (std::find(r.fds.begin(), r.fds.end(), fd) != r.fds.end()) return;
        r.fds.push_back(fd);
        r.n.store((int) r.fds.size(), std::memory_order_release);
        if (r.said) return;
        r.said = true;
    }
    char link[48], path[4096];
    std::snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    const ssize_t k = ::readlink(link, path, sizeof path - 1);
    path[k > 0 ? (size_t) k : 0] = '\0';
    std::fprintf(stderr, "ds4: an unbuffered (O_DIRECT) read of %s was refused (errno %d: %s) - a file whose unbuffered "
                 "read is refused is read through the page cache from then on (the same bytes)\n",
                 k > 0 ? path : link, err, std::strerror(err));
}
inline void direct_forget(int fd) {   // (the descriptor closed: its number may name another file next)
    DirectRefused& r = direct_refused();
    if (r.n.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(r.mu);
    r.fds.erase(std::remove(r.fds.begin(), r.fds.end(), fd), r.fds.end());
    r.n.store((int) r.fds.size(), std::memory_order_release);
}
#endif
inline bool pread_direct(fd_t f, void* dst, uint64_t n, uint64_t off) {
#if defined(_WIN32)
    if (f == kBadFd || dst == nullptr || n == 0) return false;
    if (((uintptr_t) dst & (kDirectAlign - 1)) != 0 || off > UINT64_MAX - n) return false;
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    struct Ev {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() {
            if (h != nullptr) CloseHandle(h);
        }
    };
    static thread_local Ev ev;
    if (ev.h == nullptr) return false;
    uint8_t* p = (uint8_t*) dst;
    uint64_t got = 0;
    while (got < need) {
        const DWORD chunk = (DWORD) std::min<uint64_t>(need - got, 1ull << 30);
        const uint64_t cur = a0 + got;
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (cur & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (cur >> 32);
        ov.hEvent = ev.h;
        ResetEvent(ev.h);
        DWORD r = 0;
        if (!ReadFile((HANDLE) f, p + got, chunk, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) return false;
        if (!GetOverlappedResult((HANDLE) f, &ov, &r, TRUE)) return false;
        if (r == 0) break;
        got += (uint64_t) r;
        if ((uint64_t) r % kDirectAlign != 0) break;
    }
    return got >= want;
#else
    if (direct_is_refused((int) f)) return false;
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) dst;
    uint64_t got = 0;
    while (got < need) {
        const ssize_t r = ::pread((int) f, p + got, (size_t) std::min<uint64_t>(need - got, 1ull << 30), (off_t) (a0 + got));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) {
            if (errno == EFAULT) {   // the destination's doing (memory O_DIRECT cannot pin), not the file's: this call only, the descriptor keeps its unbuffered reads
                if (!direct_refused().said_dst.exchange(true))
                    std::fprintf(stderr, "ds4: an unbuffered (O_DIRECT) read was refused with EFAULT: the destination memory cannot be pinned "
                                 "by O_DIRECT (a hipHostMalloc staging buffer, say) - that read goes through the page cache (the same bytes), "
                                 "the file's other unbuffered reads go on\n");
                return false;
            }
            direct_refuse((int) f, errno);
            return false;
        }
        if (r == 0) break;   // (the file's end: the last aligned read is short)
        got += (uint64_t) r;
        if ((uint64_t) r % kDirectAlign != 0) break;
    }
    return got >= want;
#endif
}
/// Read an arbitrarily aligned expert span through O_DIRECT into a reusable aligned staging buffer,
/// then copy its exact bytes to the NUMA destination. A failure leaves the caller to use buffered I/O.
inline bool copy_direct(fd_t f, uint64_t off, uint64_t n, void* dst, std::vector<uint8_t>& staging) {
    if (f == kBadFd || n == 0 || off > UINT64_MAX - n || off + n > (uint64_t) INT64_MAX - kDirectAlign) return false;
    const uint64_t span = direct_span(off, n);
    if (span > SIZE_MAX - kDirectAlign) return false;
    staging.resize((size_t) span + kDirectAlign);
    auto* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(staging.data()) + kDirectAlign - 1) & ~(uintptr_t)(kDirectAlign - 1));
    if (!pread_direct(f, aligned, n, off)) return false;
    std::memcpy(dst, aligned + off % kDirectAlign, (size_t) n);
    return true;
}

/// Windows: the file opened for unbuffered reads (FILE_FLAG_NO_BUFFERING), for a file no view of this process maps -
/// unbuffered reads of a mapped file take a slow path there (open_direct); kBadFd elsewhere
inline fd_t open_unbuffered(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    (void) path;
    return kBadFd;
#endif
}
/// Windows: shared overlapped unbuffered handle for concurrent pread_direct() / IOCP across IoQueue threads
inline fd_t open_direct_par(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    return open_direct(path);
#endif
}
/// [off, off + n) through open_unbuffered's handle (one thread's) into buf, kDirectAlign-aligned and at least
/// direct_span(off, n) bytes: the bytes land at buf + off % kDirectAlign
inline bool pread_unbuffered_aligned(fd_t f, void* buf, uint64_t n, uint64_t off, uint64_t alignment) {
#if defined(_WIN32)
    if (alignment == 0 || off > UINT64_MAX - n) return false;
    const uint64_t a0 = off - off % alignment, delta = off - a0;
    if (delta > UINT64_MAX - n || delta + n > UINT64_MAX - (alignment - 1)) return false;
    const uint64_t span = (delta + n + alignment - 1) / alignment * alignment;
    if (span > MAXDWORD) return false;
    OVERLAPPED ov{};
    ov.Offset = (DWORD) a0;
    ov.OffsetHigh = (DWORD) (a0 >> 32);
    DWORD got = 0;
    return ReadFile((HANDLE) f, buf, (DWORD) span, &got, &ov) && got >= delta + n;
#else
    (void) f, (void) buf, (void) n, (void) off, (void) alignment;
    return false;
#endif
}
inline bool pread_unbuffered(fd_t f, void* buf, uint64_t n, uint64_t off) {
    return pread_unbuffered_aligned(f, buf, n, off, kDirectAlign);
}
/// The same file opened for reads from many threads at once (Windows runs the reads of a synchronous handle one at a
/// time, so an overlapped one; Linux: a plain descriptor, pread is concurrent anyway)
inline fd_t open_par(const std::string& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    return h == INVALID_HANDLE_VALUE ? kBadFd : (fd_t) h;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
#endif
}
/// n bytes at off through open_par's handle (any thread, concurrently)
inline bool pread_par(fd_t f, void* dst, uint64_t n, uint64_t off) {
#if defined(_WIN32)
    struct Ev {   // (each thread its own, closed when it ends)
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() {
            if (h != nullptr) CloseHandle(h);
        }
    };
    static thread_local Ev ev;
    if (ev.h == nullptr) return false;
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const DWORD want = (DWORD) std::min<uint64_t>(n, 1ull << 30);
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (off >> 32);
        ov.hEvent = ev.h;
        ResetEvent(ev.h);
        DWORD got = 0;
        if (!ReadFile((HANDLE) f, p, want, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) return false;
        if (!GetOverlappedResult((HANDLE) f, &ov, &got, TRUE) || got == 0) return false;
        p += got, off += got, n -= got;
    }
    return true;
#else
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const ssize_t r = ::pread((int) f, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
        if (r <= 0) return false;
        p += r, off += (uint64_t) r, n -= (uint64_t) r;
    }
    return true;
#endif
}
/// `from` renamed to `to`, replacing `to` if it exists (rename(2) does; Windows' rename fails on an existing file, so
/// MoveFileExW with MOVEFILE_REPLACE_EXISTING)
inline bool replace_file(const std::string& from, const std::string& to) {
#if defined(_WIN32)
    return MoveFileExW(wide(from).c_str(), wide(to).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(from.c_str(), to.c_str()) == 0;
#endif
}
inline void close_fd(fd_t f) {
    if (f == kBadFd) return;
#if defined(_WIN32)
    CloseHandle((HANDLE) f);
#else
    direct_forget((int) f);
    ::close((int) f);
#endif
}
inline uint64_t file_size(fd_t f) {
#if defined(_WIN32)
    LARGE_INTEGER sz{};
    return GetFileSizeEx((HANDLE) f, &sz) ? (uint64_t) sz.QuadPart : 0;
#else
    struct stat sb;
    return ::fstat((int) f, &sb) == 0 && sb.st_size > 0 ? (uint64_t) sb.st_size : 0;
#endif
}
/// n bytes at offset off into dst (any thread, concurrently); false if the file ends first or a read fails.
inline bool pread_full(fd_t f, void* dst, uint64_t n, uint64_t off) {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const uint64_t want = std::min<uint64_t>(n, 1ull << 30);
#if defined(_WIN32)
        OVERLAPPED ov{};
        ov.Offset = (DWORD) (off & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (off >> 32);
        DWORD got = 0;
        if (!ReadFile((HANDLE) f, p, (DWORD) want, &got, &ov) || got == 0) return false;
        const uint64_t r = got;
#else
        const ssize_t rr = ::pread((int) f, p, (size_t) want, (off_t) off);
        if (rr <= 0) return false;
        const uint64_t r = (uint64_t) rr;
#endif
        p += r, off += r, n -= r;
    }
    return true;
}
/// The whole file mapped read-only (nullptr: it could not be).
#if defined(_WIN32)
/// fd -> the view map_ro returned for it (advise's Windows branch unlocks through the view; a mapping is per fd here,
/// and a stale entry can only name a dead or reused view - VirtualUnlock on it fails harmlessly).
inline std::unordered_map<fd_t, const uint8_t*>& view_of_fd() {
    static std::unordered_map<fd_t, const uint8_t*> r;
    return r;
}
inline std::mutex& view_mu() { static std::mutex m; return m; }
#endif
inline void* map_ro(fd_t f, uint64_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    HANDLE m = CreateFileMappingW((HANDLE) f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) return nullptr;
    void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);   // (the view keeps the mapping)
    if (v != nullptr) {
        const std::lock_guard<std::mutex> lk(view_mu());
        view_of_fd()[(size_t) f] = (const uint8_t*) v;
    }
    return v;
#else
    void* p = ::mmap(nullptr, (size_t) bytes, PROT_READ, MAP_SHARED, (int) f, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}
inline void unmap(void* p, uint64_t bytes) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) bytes;
    {
        const std::lock_guard<std::mutex> lk(view_mu());
        auto& r = view_of_fd();
        for (auto it = r.begin(); it != r.end();)
            it = it->second == p ? r.erase(it) : std::next(it);
    }
    UnmapViewOfFile(p);
#else
    ::munmap(p, (size_t) bytes);
#endif
}
/// Demote [p, p + n)'s whole interior pages of this process's working set to the standby list (Windows: VirtualUnlock
/// on unlocked pages removes them from the working set even though it reports ERROR_NOT_LOCKED - the working set
/// documentation; a clean file-backed page stays resident and soft-faults back with its contents, so this only makes
/// it count as available again). Returns the bytes accepted. Interior pages only: an edge page may hold a neighbour's
/// bytes. Linux has no equivalent for a shared map - its page cache already counts as available.
inline uint64_t unlock_range(const void* p, uint64_t n) {
#if defined(_WIN32)
    if (p == nullptr || n < 4096) return 0;
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uint64_t pg = si.dwPageSize ? si.dwPageSize : 4096;
    const uint64_t a = ((uint64_t) (uintptr_t) p + pg - 1) & ~(pg - 1);
    const uint64_t b = ((uint64_t) (uintptr_t) p + n) & ~(pg - 1);
    if (b <= a) return 0;
    SetLastError(ERROR_SUCCESS);
    const BOOL unlocked = VirtualUnlock((LPVOID) (uintptr_t) a, (SIZE_T) (b - a));
    // (NOT_LOCKED is the documented success path for pages this process never locked)
    return unlocked || GetLastError() == ERROR_NOT_LOCKED ? b - a : 0;
#else
    (void) p, (void) n;
    return 0;
#endif
}

/// A hint that [off, off + n) of the file is needed soon (need) or not again soon (!need); nothing where the OS has
/// no such hint for a file. Windows' !need, where this process maps the file, demotes the range's interior pages out
/// of its working set (Linux: the page cache is reclaimable and counts as available, so the hint stays a no-op there).
inline void advise(fd_t f, uint64_t off, uint64_t n, bool need) {
#if defined(_WIN32)
    if (need || f == kBadFd) return;
    const uint8_t* base = nullptr;
    {
        const std::lock_guard<std::mutex> lk(view_mu());
        const auto it = view_of_fd().find((size_t) f);
        if (it == view_of_fd().end()) return;
        base = it->second;
    }
    if (off > UINT64_MAX - n) return;
    (void) unlock_range(base + off, n);
#else
    posix_fadvise((int) f, (off_t) off, (off_t) n, need ? POSIX_FADV_WILLNEED : POSIX_FADV_DONTNEED);
#endif
}

/// This process's resident working-set bytes (the trimmer's measure; 0: it could not be read).
inline uint64_t working_set_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pm{};
    pm.cb = sizeof pm;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pm, pm.cb) ? (uint64_t) pm.WorkingSetSize : 0;
#else
    std::FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) return 0;
    unsigned long long size = 0, resident = 0;
    const int got = std::fscanf(f, "%llu %llu", &size, &resident);
    std::fclose(f);
    return got == 2 ? resident * 4096ull : 0;
#endif
}

/// Release only whole source-file pages after their bytes have been copied to private RAM.
/// Edge pages may contain another tensor or a concurrent reader's bytes: leave them cached.
/// Windows trims those pages from this process's working set with VirtualUnlock: clean file-backed contents stay
/// recoverable by a later fault, unlike MEM_RESET. Linux advises DONTNEED. Returns bytes accepted as a hint;
/// neither interface promises global cache eviction (another process may still map the pages).
inline uint64_t release_copied_cache(fd_t f, const void* mapped_base, uint64_t off, uint64_t n) {
#if defined(_WIN32)
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uint64_t p = si.dwPageSize;
    if (mapped_base == nullptr) return 0;
#else
    const long page = sysconf(_SC_PAGESIZE);
    const uint64_t p = page > 0 ? (uint64_t) page : 0;
    (void) mapped_base;
#endif
    if (f == kBadFd || p == 0 || n == 0 || off > UINT64_MAX - n || off + n > (uint64_t) INT64_MAX - p) return 0;
    const uint64_t rem = off % p;
    const uint64_t skip = rem == 0 ? 0 : p - rem;
    if (skip >= n) return 0;
    const uint64_t begin = off + skip, end = (off + n) / p * p;
    if (end <= begin || end > (uint64_t) INT64_MAX) return 0;
#if defined(_WIN32)
    void* address = const_cast<uint8_t*>(static_cast<const uint8_t*>(mapped_base)) + begin;
    SetLastError(ERROR_SUCCESS);
    const BOOL unlocked = VirtualUnlock(address, (SIZE_T) (end - begin));
    const DWORD error = GetLastError();
    // Microsoft's Working Set documentation: unlocked pages are removed even though the call reports NOT_LOCKED.
    return unlocked || error == ERROR_NOT_LOCKED ? end - begin : 0;
#else
    return posix_fadvise((int) f, (off_t) begin, (off_t) (end - begin), POSIX_FADV_DONTNEED) == 0
               ? end - begin : 0;
#endif
}

/// Ranges of a file's mapping about to be read: the OS reads them in now, with large requests side by side, instead of
/// a page fault at a time later (Windows: PrefetchVirtualMemory - cold expert-sized pieces came in 5x faster on an NVMe;
/// Linux: madvise WILLNEED, the kernel's read-ahead of the whole range).  Best effort: a failure changes nothing.
inline void prefetch(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (ranges.empty()) return;
#if defined(_WIN32)
    std::vector<WIN32_MEMORY_RANGE_ENTRY> r(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
        r[i].VirtualAddress = const_cast<void*>(ranges[i].first);
        r[i].NumberOfBytes = ranges[i].second;
    }
    PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) r.size(), r.data(), 0);
#else
    const uintptr_t pg = 4096;
    for (const auto& x : ranges) {
        const uintptr_t a = (uintptr_t) x.first, b = a & ~(pg - 1);
        madvise((void*) b, x.second + (a - b), MADV_WILLNEED);
    }
#endif
}

/// Whether every page of [p, p + n) of a file's mapping is in the page cache (Linux mincore; elsewhere false: the
/// caller reads buffered anyway, which the cache serves)
inline bool resident(const void* p, size_t n) {
#if defined(_WIN32)
    (void) p, (void) n;
    return false;
#else
    const uintptr_t pg = 4096, a = (uintptr_t) p, b = a & ~(pg - 1);
    const size_t len = n + (a - b), np = (len + pg - 1) / pg;
    thread_local std::vector<unsigned char> v;
    if (v.size() < np) v.resize(np);
    if (mincore((void*) b, len, v.data()) != 0) return false;
    for (size_t i = 0; i < np; ++i)
        if ((v[i] & 1) == 0) return false;
    return true;
#endif
}

/// Whether a range of a file's mapping looks resident, so that prefetch() would only cost CPU time (it walks every page:
/// ~50 ns a 4 KiB page on Windows - 0.34 ms for a 6.3 MB expert matrix on a Strix Halo): `samples` pages spread over
/// it all resident (Linux: mincore, the page cache; Windows: QueryWorkingSetEx, the process's working set - a page on
/// the standby list counts as not resident, and prefetch() is what brings those back cheaply).  An expert's pages are
/// read together, so they come and go together: a wrong "yes" costs page faults, a wrong "no" a prefetch.
inline bool resident_sampled(const void* p, size_t bytes, int samples = 8) {
    if (bytes == 0) return true;
    if (p == nullptr) return false;
    const uintptr_t pg = 4096, a = (uintptr_t) p, span = bytes - 1;
    samples = std::max(1, std::min(samples, 16));
#if defined(_WIN32)
    PSAPI_WORKING_SET_EX_INFORMATION w[16] = {};
    for (int i = 0; i < samples; ++i)
        w[i].VirtualAddress = (PVOID) ((a + (samples > 1 ? span / (samples - 1) * i : 0)) & ~(pg - 1));
    if (!K32QueryWorkingSetEx(GetCurrentProcess(), w, (DWORD) (samples * sizeof w[0]))) return false;
    for (int i = 0; i < samples; ++i)
        if (!w[i].VirtualAttributes.Valid) return false;
    return true;
#else
    for (int i = 0; i < samples; ++i) {
        unsigned char v = 0;
        const uintptr_t at = (a + (samples > 1 ? span / (samples - 1) * i : 0)) & ~(pg - 1);
        if (mincore((void*) at, pg, &v) != 0 || !(v & 1)) return false;
    }
    return true;
#endif
}
/// prefetch() of the ranges that do not look resident (resident_sampled) - on Windows, where PrefetchVirtualMemory walks
/// every page of a resident range (0.34 ms a 6.3 MB expert matrix on a Strix Halo); Linux's madvise(WILLNEED) on cached
/// pages costs ~1 us a matrix (a Core i5-12600T), less than the residency check (2.5 us): every range there
inline void prefetch_cold(const std::vector<std::pair<const void*, size_t>>& ranges) {
#if defined(_WIN32)
    static const bool all = [] {   // (DS4_PF_ALL=1: every range, as before)
        const char* v = std::getenv("DS4_PF_ALL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (all) return prefetch(ranges);
    std::vector<std::pair<const void*, size_t>> cold;
    for (const auto& x : ranges)
        if (x.first != nullptr && !resident_sampled(x.first, x.second)) cold.push_back(x);
    prefetch(cold);
#else
    prefetch(ranges);
#endif
}

/// Whether [p, p + n) of a file's mapping is in RAM now: every page (Linux, one mincore), sampled pages of the working
/// set (Windows; a page on the standby list counts as not in RAM)
inline bool in_ram(const void* p, size_t n) {
#if defined(_WIN32)
    return resident_sampled(p, n, 8);
#else
    return resident(p, n);
#endif
}

/// (a test of DISK_SKIP_AUTO's switch back) this process's file mappings out of RAM: Linux - its pages unmapped
/// (madvise DONTNEED) and the files' cached pages dropped (posix_fadvise DONTNEED; clean pages, no root needed);
/// Windows - the mapped views out of the working set (VirtualUnlock of unlocked pages), then the rest of it
inline void drop_cached(const std::vector<std::pair<uint8_t*, size_t>>& maps, const std::vector<fd_t>& fds) {
#if defined(_WIN32)
    (void) fds;
    for (const auto& m : maps)
        if (m.first != nullptr && m.second > 0) VirtualUnlock((LPVOID) m.first, m.second);
    K32EmptyWorkingSet(GetCurrentProcess());
#else
    for (const auto& m : maps)
        if (m.first != nullptr && m.second > 0) madvise((void*) m.first, m.second, MADV_DONTNEED);
    for (fd_t f : fds)
        if (f != kBadFd) posix_fadvise((int) f, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

/// Anonymous memory on NUMA node `node` of `nodes` (node < 0 or nodes < 2: wherever the first touch puts it), on huge
/// pages where the OS gives them and `thp` asks for them; nullptr if it cannot be had.  Linux: the node is preferred,
/// not required (MPOL_PREFERRED) - a node that fills up (locked Engram tables, another program's memory) lends the rest
/// from the other nodes, where MPOL_BIND had the kernel end the process with RAM free on the other node (#507)
inline void* anon_alloc(size_t bytes, int node, int nodes, bool thp = true) {
#if defined(_WIN32)
    (void) thp;
    if (node >= 0 && nodes > 1)
        return VirtualAllocExNuma(GetCurrentProcess(), nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                  (DWORD) node);
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (thp) madvise(m, bytes, MADV_HUGEPAGE);
    if (node >= 0 && nodes > 1) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        if (syscall(SYS_mbind, m, bytes, 1 /* MPOL_PREFERRED */, mask, 256, 0) != 0) {
            // (said once: without it the per-node copies land wherever first touch puts them and nothing shows it -
            //  Docker's default seccomp profile refuses mbind to a container without CAP_SYS_NICE)
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "ds4: mbind to NUMA node %d failed (%s): the RAM copies do not prefer their node "
                                     "(a container needs SYS_NICE)\n", node, std::strerror(errno));
        }
    }
    return m;
#endif
}
inline void anon_free(void* p, size_t bytes) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, bytes);
#endif
}

/// A NUMA node's memory as the kernel counts it, bytes: free, and the file cache on its LRU lists - what a reclaim
/// can take - less the part of it mapped into processes (a model another engine reads in place stays)
struct NodeMem {
    uint64_t free = 0, file = 0;
};
/// Linux: /sys/devices/system/node/node<N>/meminfo; false where it cannot be read (another OS, no such node)
inline bool node_mem(int node, NodeMem& m) {
#if defined(_WIN32)
    (void) node, (void) m;
    return false;
#else
    char path[96];
    std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", node);
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return false;
    unsigned long long fr = 0, act = 0, inact = 0, mapped = 0, v = 0;
    bool got_free = false;
    char line[160], key[64];
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::sscanf(line, "Node %*d %63[^:]: %llu", key, &v) != 2) continue;
        if (std::strcmp(key, "MemFree") == 0) fr = v, got_free = true;
        else if (std::strcmp(key, "Active(file)") == 0) act = v;
        else if (std::strcmp(key, "Inactive(file)") == 0) inact = v;
        else if (std::strcmp(key, "Mapped") == 0) mapped = v;
    }
    std::fclose(f);
    if (!got_free) return false;
    m.free = (uint64_t) fr << 10;
    m.file = (uint64_t) (act + inact > mapped ? act + inact - mapped : 0) << 10;
    return true;
#endif
}

/// The file cache to release on a node before `need` bytes are first touched there: what its free memory lacks (and
/// `slack` for whatever else lands there meanwhile), at most nine tenths of its reclaimable file cache - none where
/// the node holds the bytes already, or where less than `least` could be released (nothing worth a pass)
inline uint64_t node_room_short(const NodeMem& m, uint64_t need, uint64_t slack, uint64_t least) {
    if (m.free >= need + slack) return 0;
    const uint64_t take = std::min(need + slack - m.free, m.file / 10 * 9);
    return take >= least ? take : 0;
}

/// Makes room on NUMA node `node` for `need` bytes about to be first touched there with the node preferred
/// (anon_alloc).  A node whose free memory is short but whose file cache is not - another model's files read before
/// this one, the usual state after a switch of models - would lend the bytes from the other nodes (MPOL_PREFERRED falls
/// back before it reclaims), so a NUMA part's copies end up on the wrong node and what is left for them is too
/// fragmented for huge pages.  Here a scratch mapping bound to the node, on small pages, is touched - the node's free
/// memory, then what its reclaim releases of the file cache - and unmapped: the bytes are free on the node, in whole
/// 2 MB runs where the cache lay in them.  In steps, each only while the node still has that much to give (a bound
/// allocation the node cannot serve ends in the kernel's OOM killer, #507).  Returns the file cache released, bytes
/// (0: nothing to do, or the node cannot be bound - a container without SYS_NICE).  Linux only.
inline uint64_t node_make_room(int node, uint64_t need, int threads) {
#if defined(_WIN32)
    (void) node, (void) need, (void) threads;
    return 0;
#else
    constexpr uint64_t kSlack = (uint64_t) 1 << 30, kLeast = (uint64_t) 256 << 20, kStep = (uint64_t) 4 << 30;
    NodeMem m;
    if (node < 0 || node >= 256 || !node_mem(node, m)) return 0;
    const uint64_t take = node_room_short(m, need, kSlack, kLeast);
    if (take == 0) return 0;
    const uint64_t free0 = m.free, want = free0 + take;   // (the mapping takes the node's free memory first)
    const long page = sysconf(_SC_PAGESIZE);
    const uint64_t ps = page > 0 ? (uint64_t) page : 4096;
    std::vector<std::pair<void*, uint64_t>> held;
    uint64_t done = 0;
    unsigned long mask[4] = {0, 0, 0, 0};
    mask[node / 64] = 1ul << (node % 64);
    while (done < want) {
        const uint64_t step = std::min(kStep, want - done);
        // (the node's memory now: a step it can no longer give is not asked of it)
        if (!node_mem(node, m) || m.free + m.file / 10 * 9 < step) break;
        void* p = ::mmap(nullptr, step, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) break;
        madvise(p, step, MADV_NOHUGEPAGE);
        if (syscall(SYS_mbind, p, step, 2 /* MPOL_BIND */, mask, 256, 0) != 0) {
            ::munmap(p, step);
            break;
        }
        const int nt = (int) std::max<uint64_t>(1, std::min<uint64_t>((uint64_t) std::max(1, threads), step / ps));
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([=] {
                volatile uint8_t* b = (volatile uint8_t*) p;
                const uint64_t pages = step / ps, a = pages * (uint64_t) t / (uint64_t) nt * ps,
                               e = pages * (uint64_t) (t + 1) / (uint64_t) nt * ps;
                for (uint64_t o = a; o < e; o += ps) b[o] = 1;
            });
        for (auto& t : th) t.join();
        held.push_back({p, step});
        done += step;
    }
    for (auto& h : held) ::munmap(h.first, h.second);
    return done > free0 ? done - free0 : 0;
#endif
}

/// First touches a fresh anonymous mapping now (its own policy and page size decide where and how the pages land):
/// the kernel's MADV_POPULATE_WRITE (Linux 5.14), else a zero written a page - so only before anything is stored
/// there.  Linux only; elsewhere nothing.
inline void populate_fresh(void* p, uint64_t bytes) {
#if defined(_WIN32)
    (void) p, (void) bytes;
#else
    if (p == nullptr || bytes == 0) return;
    if (madvise(p, bytes, 23 /* MADV_POPULATE_WRITE */) == 0) return;
    const long page = sysconf(_SC_PAGESIZE);
    const uint64_t ps = page > 0 ? (uint64_t) page : 4096;
    volatile uint8_t* b = (volatile uint8_t*) p;
    for (uint64_t o = 0; o < bytes; o += ps) b[o] = 0;
#endif
}

/// The kernel's pool of explicit 2 MB huge pages (reserved by the admin: `sysctl vm.nr_hugepages=N`): the bytes a new
/// mapping can still take from it (free less already reserved); 0 where there is none or it cannot be read, and on
/// Windows.  MemAvailable does not count this pool.
constexpr size_t kHuge2M = (size_t) 2 << 20;
inline uint64_t huge2m_free() {
#if defined(_WIN32)
    return 0;
#else
    auto num = [](const char* path) -> uint64_t {
        std::FILE* f = std::fopen(path, "r");
        if (f == nullptr) return 0;
        unsigned long long v = 0;
        const bool ok = std::fscanf(f, "%llu", &v) == 1;
        std::fclose(f);
        return ok ? (uint64_t) v : 0;
    };
    const uint64_t fr = num("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages"),
                   rs = num("/sys/kernel/mm/hugepages/hugepages-2048kB/resv_hugepages");
    return fr > rs ? (fr - rs) * kHuge2M : 0;
#endif
}

/// Anonymous memory on explicit 2 MB pages from that pool (MAP_HUGETLB): `bytes` rounded up to whole pages, `*got` the
/// size mapped (what anon_free takes back), NUMA node `node` of `nodes` preferred as anon_alloc does.  The pages are
/// reserved at the call, so a mapping it returns does not fault for want of them later; nullptr: the pool cannot hold
/// it (or Windows).  Unlike a transparent-huge-page arena, a pin (cudaHostRegister) of it keeps its 2 MB pages.
#if defined(_WIN32)
inline bool win_enable_lock_memory_privilege() {
    static const bool ok = [] {
        HANDLE tok = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return false;
        TOKEN_PRIVILEGES tp{};
        bool good = false;
        if (LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &tp.Privileges[0].Luid)) {
            tp.PrivilegeCount = 1;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            if (AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), nullptr, nullptr) &&
                GetLastError() == ERROR_SUCCESS)
                good = true;
        }
        CloseHandle(tok);
        return good;
    }();
    return ok;
}
#endif

inline void* huge_alloc(size_t bytes, int node, int nodes, size_t* got) {
#if defined(_WIN32)
    const size_t gran = (size_t) GetLargePageMinimum();
    if (gran == 0 || !win_enable_lock_memory_privilege()) return nullptr;
    const size_t hb = (bytes + gran - 1) / gran * gran;
    void* m = (node >= 0 && nodes > 1)
                  ? VirtualAllocExNuma(GetCurrentProcess(), nullptr, hb,
                                       MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE, (DWORD) node)
                  : VirtualAlloc(nullptr, hb, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
    if (m == nullptr) return nullptr;
    if (got != nullptr) *got = hb;
    return m;
#else
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
    const size_t hb = (bytes + kHuge2M - 1) / kHuge2M * kHuge2M;
    void* m = ::mmap(nullptr, hb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << MAP_HUGE_SHIFT),
                     -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (node >= 0 && nodes > 1) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        syscall(SYS_mbind, m, hb, 1 /* MPOL_PREFERRED */, mask, 256, 0);
    }
    if (got != nullptr) *got = hb;
    return m;
#endif
}

/// A physical core: the logical CPUs of it this process may run on (the first one first), and its efficiency class
/// (Windows' EfficiencyClass - higher is faster; Linux: 1 for a hybrid Intel CPU's performance cores, 0 otherwise).
struct Core {
    std::vector<int> cpus;
    int eff = 0;
};

/// Physical cores grouped by L3 cache domain (CCD / LLC slice) across processor groups, sorted by L3 cache size
/// descending (putting larger/3D V-Cache domains first) then lowest CPU ID ascending. Empty if OS does not report L3.
struct L3Domain {
    std::vector<Core> cores;
    size_t cache_bytes = 0;
};

namespace detail {
constexpr int kWinGroupBits = 64;
constexpr int kWinMaxGroups = 64;

struct WinGroupMask {
    uint16_t group = 0;
    uint64_t mask = 0;
};

struct WinNumaRecord {
    uint32_t node = 0;
    std::vector<WinGroupMask> groups;
};

struct WinCoreRecord {
    int eff = 0;
    std::vector<WinGroupMask> groups;
};

inline bool win_cpu_affinity(int cpu, uint16_t& group, uint64_t& mask) {
    if (cpu < 0 || cpu >= kWinMaxGroups * kWinGroupBits) return false;
    group = (uint16_t) (cpu / kWinGroupBits);
    mask = uint64_t{1} << (cpu % kWinGroupBits);
    return true;
}

// Windows threads belong to one processor group at a time (SetThreadGroupAffinity): pick the group of the
// first valid CPU and accumulate the bitmask of all requested CPUs in that group.
inline bool win_group_mask_for_cpus(const std::vector<int>& cpus, uint16_t& group, uint64_t& mask) {
    bool has_grp = false;
    uint16_t target_grp = 0;
    uint64_t combined = 0;
    for (int cpu : cpus) {
        uint16_t g = 0;
        uint64_t bit = 0;
        if (!win_cpu_affinity(cpu, g, bit)) continue;
        if (!has_grp) {
            target_grp = g;
            has_grp = true;
        }
        if (g == target_grp) combined |= bit;
    }
    if (!has_grp || combined == 0) return false;
    group = target_grp;
    mask = combined;
    return true;
}

struct WinL3Record {
    size_t cache_bytes = 0;
    std::vector<WinGroupMask> groups;
};

inline std::vector<L3Domain> build_win_l3_domains(const std::vector<WinL3Record>& caches,
                                                  const std::vector<WinCoreRecord>& cores,
                                                  bool single_group, uint16_t pgrp,
                                                  uint64_t proc_mask, uint64_t sys_mask) {
    std::vector<L3Domain> out;
    if (caches.empty() || cores.empty()) return out;
    const bool have_mask = proc_mask != 0;
    const bool restricted = single_group && have_mask && sys_mask != 0 && proc_mask != sys_mask;

    struct DomKey {
        std::vector<WinGroupMask> groups;   // canonicalized: sorted by group, merged masks, non-zero only
        size_t sz = 0;
    };
    std::vector<DomKey> dms;
    for (const WinL3Record& rec : caches) {
        std::vector<WinGroupMask> gms;
        for (const WinGroupMask& gm : rec.groups) {
            uint64_t m = gm.mask;
            if (restricted && gm.group != pgrp) m = 0;
            else if (single_group && gm.group == pgrp && have_mask) m &= proc_mask;
            if (m == 0) continue;
            bool merged = false;
            for (WinGroupMask& existing : gms)
                if (existing.group == gm.group) {
                    existing.mask |= m;
                    merged = true;
                    break;
                }
            if (!merged) gms.push_back({gm.group, m});
        }
        if (gms.empty()) continue;
        std::sort(gms.begin(), gms.end(),
                  [](const WinGroupMask& a, const WinGroupMask& b) { return a.group < b.group; });
        bool dup = false;
        for (const DomKey& dm : dms) {
            if (dm.groups.size() != gms.size()) continue;
            bool eq = true;
            for (size_t i = 0; i < gms.size(); ++i)
                if (dm.groups[i].group != gms[i].group || dm.groups[i].mask != gms[i].mask) {
                    eq = false;
                    break;
                }
            if (eq) {
                dup = true;
                break;
            }
        }
        if (!dup) dms.push_back({std::move(gms), rec.cache_bytes});
    }
    if (dms.empty()) return out;

    out.resize(dms.size());
    for (size_t i = 0; i < dms.size(); ++i) out[i].cache_bytes = dms[i].sz;
    for (const WinCoreRecord& cr : cores) {
        Core c;
        c.eff = cr.eff;
        for (const WinGroupMask& gm : cr.groups) {
            uint64_t m = gm.mask;
            if (restricted && gm.group != pgrp) m = 0;
            else if (single_group && gm.group == pgrp && have_mask) m &= proc_mask;
            for (int b = 0; b < kWinGroupBits; ++b)
                if (((m >> b) & 1u) != 0) c.cpus.push_back((int) gm.group * kWinGroupBits + b);
        }
        if (c.cpus.empty()) continue;
        const uint16_t grp0 = (uint16_t) (c.cpus[0] / kWinGroupBits);
        const int bit0 = c.cpus[0] % kWinGroupBits;
        for (size_t i = 0; i < dms.size(); ++i) {
            bool matched = false;
            for (const WinGroupMask& gm : dms[i].groups) {
                if (gm.group == grp0 && (((gm.mask >> bit0) & 1u) != 0)) {
                    out[i].cores.push_back(std::move(c));
                    matched = true;
                    break;
                }
            }
            if (matched) break;
        }
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const L3Domain& d) { return d.cores.empty(); }), out.end());
    for (L3Domain& d : out)
        std::sort(d.cores.begin(), d.cores.end(), [](const Core& a, const Core& b) { return a.cpus[0] < b.cpus[0]; });
    std::sort(out.begin(), out.end(), [](const L3Domain& a, const L3Domain& b) {
        if (a.cache_bytes != b.cache_bytes) return a.cache_bytes > b.cache_bytes;
        return a.cores[0].cpus[0] < b.cores[0].cpus[0];
    });
    return out;
}

inline std::vector<std::vector<Core>> build_win_numa_nodes(std::vector<WinNumaRecord> numa_nodes,
                                                           const std::vector<WinCoreRecord>& cores,
                                                           bool single_group, uint16_t pgrp,
                                                           uint64_t proc_mask, uint64_t sys_mask) {
    std::vector<std::vector<Core>> nodes;
    if (numa_nodes.empty()) return nodes;
    std::sort(numa_nodes.begin(), numa_nodes.end(),
              [](const WinNumaRecord& a, const WinNumaRecord& b) { return a.node < b.node; });
    nodes.resize(numa_nodes.size());
    const bool have_mask = proc_mask != 0;
    const bool restricted = single_group && have_mask && sys_mask != 0 && proc_mask != sys_mask;
    for (const WinCoreRecord& cr : cores) {
        Core c;
        c.eff = cr.eff;
        for (const WinGroupMask& gm : cr.groups) {
            uint64_t m = gm.mask;
            if (restricted && gm.group != pgrp) m = 0;
            else if (single_group && gm.group == pgrp && have_mask) m &= proc_mask;
            for (int b = 0; b < kWinGroupBits; ++b)
                if (((m >> b) & 1u) != 0) c.cpus.push_back((int) gm.group * kWinGroupBits + b);
        }
        if (c.cpus.empty()) continue;
        const uint16_t grp0 = (uint16_t) (c.cpus[0] / kWinGroupBits);
        const int bit0 = c.cpus[0] % kWinGroupBits;
        for (size_t n = 0; n < numa_nodes.size(); ++n) {
            bool matched = false;
            for (const WinGroupMask& gm : numa_nodes[n].groups) {
                if (gm.group == grp0 && (((gm.mask >> bit0) & 1u) != 0)) {
                    nodes[n].push_back(std::move(c));
                    matched = true;
                    break;
                }
            }
            if (matched) break;
        }
    }
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [](const std::vector<Core>& v) { return v.empty(); }),
                nodes.end());
    for (auto& v : nodes)
        std::sort(v.begin(), v.end(), [](const Core& a, const Core& b) { return a.cpus[0] < b.cpus[0]; });
    return nodes;
}

#if defined(_WIN32)
template <typename T, typename = void>
struct has_numa_group_masks : std::false_type {};
template <typename T>
struct has_numa_group_masks<T, std::void_t<decltype(std::declval<const T&>().GroupCount),
                                           decltype(std::declval<const T&>().GroupMasks[0])>> : std::true_type {};

template <typename NumaRel>
inline void append_numa_groups(const NumaRel& r, bool is_ex, std::vector<WinGroupMask>& out) {
    if constexpr (has_numa_group_masks<NumaRel>::value) {
        if (is_ex && r.GroupCount > 0) {
            for (WORD g = 0; g < r.GroupCount; ++g)
                out.push_back({(uint16_t) r.GroupMasks[g].Group, (uint64_t) r.GroupMasks[g].Mask});
            return;
        }
    } else {
        (void) is_ex;
    }
    out.push_back({(uint16_t) r.GroupMask.Group, (uint64_t) r.GroupMask.Mask});
}

template <typename CacheRel>
inline void append_cache_groups(const CacheRel& r, std::vector<WinGroupMask>& out) {
    if constexpr (has_numa_group_masks<CacheRel>::value) {
        // Win11 SDK exposes GroupCount/GroupMasks[], while Win10 runtimes leave GroupCount == 0 -> fall back to GroupMask.
        if (r.GroupCount > 0) {
            for (WORD g = 0; g < r.GroupCount; ++g)
                out.push_back({(uint16_t) r.GroupMasks[g].Group, (uint64_t) r.GroupMasks[g].Mask});
            return;
        }
    }
    out.push_back({(uint16_t) r.GroupMask.Group, (uint64_t) r.GroupMask.Mask});
}
#endif
}  // namespace detail

/// Total active logical CPUs across all processor groups (Windows: GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)).
inline unsigned logical_cpu_count() {
#if defined(_WIN32)
    const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n > 0) return (unsigned) n;
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

/// The calling thread, or `t`, on logical CPU `cpu` (Windows: any processor group; cpu = group * 64 + bit).
/// The group is always set explicitly via SetThreadGroupAffinity: SetThreadAffinityMask applies to the thread's
/// current processor group, so a process launched in group 1 would otherwise pin cpu 0..31 onto socket 1 (#2201).
inline void pin_self(int cpu) {
#if defined(_WIN32)
    uint16_t grp = 0;
    uint64_t mask = 0;
    if (detail::win_cpu_affinity(cpu, grp, mask)) {
        GROUP_AFFINITY ga{};
        ga.Group = (WORD) grp;
        ga.Mask = (KAFFINITY) mask;
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    }
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof set, &set);
#endif
}
inline void pin_thread(std::thread& t, int cpu) {
#if defined(_WIN32)
    uint16_t grp = 0;
    uint64_t mask = 0;
    if (detail::win_cpu_affinity(cpu, grp, mask)) {
        GROUP_AFFINITY ga{};
        ga.Group = (WORD) grp;
        ga.Mask = (KAFFINITY) mask;
        SetThreadGroupAffinity((HANDLE) t.native_handle(), &ga, nullptr);
    }
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
#endif
}
inline void pin_thread_mask(std::thread& t, const std::vector<int>& cpus) {
    if (cpus.empty()) return;
#if defined(_WIN32)
    uint16_t grp = 0;
    uint64_t mask = 0;
    if (detail::win_group_mask_for_cpus(cpus, grp, mask)) {
        GROUP_AFFINITY ga{};
        ga.Group = (WORD) grp;
        ga.Mask = (KAFFINITY) mask;
        SetThreadGroupAffinity((HANDLE) t.native_handle(), &ga, nullptr);
    }
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    int n = 0;
    for (int cpu : cpus)
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
            ++n;
        }
    if (n > 0) pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
#endif
}

#if defined(_WIN32)
/// Each NUMA node's physical cores (their logical CPUs the process's affinity allows), across all processor groups -
/// Windows' answer to /sys/devices/system/node; empty if the OS does not say.
inline std::vector<std::vector<Core>> node_core_threads() {
    auto query = [](LOGICAL_PROCESSOR_RELATIONSHIP rel, std::vector<uint8_t>& buf) {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(rel, nullptr, &len);
        buf.resize(len);
        return len > 0 && GetLogicalProcessorInformationEx(rel, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len);
    };
    std::vector<uint8_t> nb, cb;
    bool numa_ex = false;
    if constexpr (detail::has_numa_group_masks<NUMA_NODE_RELATIONSHIP>::value) {
        // RelationNumaNodeEx (6, Win10 2004+ / Win11 / Server 2022) returns all groups when one node exceeds 64 CPUs.
        numa_ex = query((LOGICAL_PROCESSOR_RELATIONSHIP) 6, nb);
    }
    if ((!numa_ex && !query(RelationNumaNode, nb)) || !query(RelationProcessorCore, cb)) return {};
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool have_mask = GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0;
    USHORT pgrp_n = 1, pgrp = 0;
    const bool single_group = GetProcessGroupAffinity(GetCurrentProcess(), &pgrp_n, &pgrp) && pgrp_n == 1;
    std::vector<detail::WinNumaRecord> numa_nodes;
    for (size_t o = 0; o < nb.size();) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (nb.data() + o);
        detail::WinNumaRecord rec{(uint32_t) e->NumaNode.NodeNumber, {}};
        detail::append_numa_groups(e->NumaNode, numa_ex, rec.groups);
        numa_nodes.push_back(std::move(rec));
        o += e->Size;
    }
    std::vector<detail::WinCoreRecord> cores;
    for (size_t o = 0; o < cb.size();) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (cb.data() + o);
        detail::WinCoreRecord rec{(int) e->Processor.EfficiencyClass, {}};
        for (WORD g = 0; g < e->Processor.GroupCount; ++g)
            rec.groups.push_back({(uint16_t) e->Processor.GroupMask[g].Group, (uint64_t) e->Processor.GroupMask[g].Mask});
        cores.push_back(std::move(rec));
        o += e->Size;
    }
    return detail::build_win_numa_nodes(std::move(numa_nodes), cores, single_group, (uint16_t) pgrp,
                                        have_mask ? (uint64_t) proc_mask : 0, have_mask ? (uint64_t) sys_mask : 0);
}
/// The RAM this process can still get (~0: not known).
inline uint64_t ram_avail() {
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    return GlobalMemoryStatusEx(&s) ? (uint64_t) s.ullAvailPhys : ~uint64_t{0};
}
#endif

inline std::vector<L3Domain> l3_core_groups() {
    std::vector<L3Domain> out;
#if defined(_WIN32)
    auto query = [](LOGICAL_PROCESSOR_RELATIONSHIP rel, std::vector<uint8_t>& buf) {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(rel, nullptr, &len);
        buf.resize(len);
        return len > 0 && GetLogicalProcessorInformationEx(rel, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len);
    };
    std::vector<uint8_t> kb, cb;
    if (!query(RelationCache, kb) || !query(RelationProcessorCore, cb)) return out;
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool have_mask = GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0;
    USHORT pgrp_n = 1, pgrp = 0;
    const bool single_group = GetProcessGroupAffinity(GetCurrentProcess(), &pgrp_n, &pgrp) && pgrp_n == 1;
    std::vector<detail::WinL3Record> caches;
    for (size_t o = 0; o < kb.size();) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (kb.data() + o);
        if (e->Relationship == RelationCache && e->Cache.Level == 3) {
            detail::WinL3Record rec{(size_t) e->Cache.CacheSize, {}};
            detail::append_cache_groups(e->Cache, rec.groups);
            caches.push_back(std::move(rec));
        }
        o += e->Size;
    }
    std::vector<detail::WinCoreRecord> cores;
    for (size_t o = 0; o < cb.size();) {
        auto* e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (cb.data() + o);
        if (e->Relationship == RelationProcessorCore) {
            detail::WinCoreRecord rec{(int) e->Processor.EfficiencyClass, {}};
            for (WORD g = 0; g < e->Processor.GroupCount; ++g)
                rec.groups.push_back({(uint16_t) e->Processor.GroupMask[g].Group, (uint64_t) e->Processor.GroupMask[g].Mask});
            cores.push_back(std::move(rec));
        }
        o += e->Size;
    }
    return detail::build_win_l3_domains(caches, cores, single_group, (uint16_t) pgrp,
                                        have_mask ? (uint64_t) proc_mask : 0, have_mask ? (uint64_t) sys_mask : 0);
#else
    auto read_str = [](const std::string& p) -> std::string {
        std::FILE* f = std::fopen(p.c_str(), "r");
        if (!f) return {};
        char buf[512];
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        buf[n] = 0;
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        return s;
    };
    auto parse_cpulist = [](const std::string& s) -> std::vector<int> {
        std::vector<int> res;
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && (s[i] == ',' || s[i] == ' ')) ++i;
            if (i >= s.size()) break;
            char* e1 = nullptr;
            long a = std::strtol(s.c_str() + i, &e1, 10);
            if (e1 == s.c_str() + i) break;
            long b = a;
            i = (size_t) (e1 - s.c_str());
            if (i < s.size() && s[i] == '-') {
                char* e2 = nullptr;
                b = std::strtol(s.c_str() + i + 1, &e2, 10);
                i = (size_t) (e2 - s.c_str());
            }
            for (long c = a; c <= b && c < CPU_SETSIZE; ++c)
                if (c >= 0) res.push_back((int) c);
        }
        return res;
    };
    auto parse_size = [](const std::string& s) -> size_t {
        if (s.empty()) return 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (end && (*end == 'K' || *end == 'k')) v *= 1024ULL;
        else if (end && (*end == 'M' || *end == 'm')) v *= 1024ULL * 1024ULL;
        return (size_t) v;
    };
    cpu_set_t aff;
    CPU_ZERO(&aff);
    if (sched_getaffinity(0, sizeof(aff), &aff) != 0) return out;
    std::vector<int> pcore_set = parse_cpulist(read_str("/sys/devices/cpu_core/cpus"));
    auto is_pcore = [&](int cpu) {
        return !pcore_set.empty() && std::find(pcore_set.begin(), pcore_set.end(), cpu) != pcore_set.end();
    };
    std::vector<char> seen_cpu(CPU_SETSIZE, 0);
    std::vector<Core> all_cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &aff) || seen_cpu[(size_t) cpu]) continue;
        std::vector<int> sibs = parse_cpulist(
            read_str("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list"));
        Core c;
        c.eff = is_pcore(cpu) ? 1 : 0;
        if (sibs.empty()) {
            c.cpus.push_back(cpu);
            seen_cpu[(size_t) cpu] = 1;
        } else {
            for (int sc : sibs) {
                if (sc >= 0 && sc < CPU_SETSIZE && CPU_ISSET(sc, &aff) && !seen_cpu[(size_t) sc]) {
                    c.cpus.push_back(sc);
                    seen_cpu[(size_t) sc] = 1;
                }
            }
        }
        if (!c.cpus.empty()) all_cores.push_back(std::move(c));
    }
    if (all_cores.empty()) return out;
    std::vector<std::string> keys;
    for (const Core& c : all_cores) {
        std::string key;
        size_t sz = 0;
        for (int idx_i = 0; idx_i < 10; ++idx_i) {
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c.cpus[0]) +
                                     "/cache/index" + std::to_string(idx_i) + "/";
            if (read_str(base + "level") == "3") {
                key = read_str(base + "shared_cpu_list");
                sz = parse_size(read_str(base + "size"));
                break;
            }
        }
        if (key.empty()) continue;
        size_t idx = keys.size();
        for (size_t i = 0; i < keys.size(); ++i)
            if (keys[i] == key) { idx = i; break; }
        if (idx == keys.size()) {
            keys.push_back(key);
            out.push_back(L3Domain{{}, sz});
        }
        out[idx].cores.push_back(c);
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const L3Domain& d) { return d.cores.empty(); }), out.end());
    for (L3Domain& d : out)
        std::sort(d.cores.begin(), d.cores.end(), [](const Core& a, const Core& b) { return a.cpus[0] < b.cpus[0]; });
    std::sort(out.begin(), out.end(), [](const L3Domain& a, const L3Domain& b) {
        if (a.cache_bytes != b.cache_bytes) return a.cache_bytes > b.cache_bytes;
        return a.cores[0].cpus[0] < b.cores[0].cpus[0];
    });
    return out;
#endif
}

/// Windows' commit (RAM + page file, what every private allocation is charged to - on an integrated GPU the GPU's
/// own allocations too): the limit, what this process can still commit, the RAM; all ~0 where there is no such limit
/// (Linux overcommits; its RAM is ram_avail's business).
struct Commit {
    uint64_t limit = ~uint64_t{0}, avail = ~uint64_t{0}, ram = ~uint64_t{0};
};
inline Commit commit() {
    Commit c;
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    if (GlobalMemoryStatusEx(&s)) {
        c.limit = (uint64_t) s.ullTotalPageFile;
        // (+ what a page file Windows manages may still grow by)
        c.avail = (uint64_t) s.ullAvailPageFile + maya::platform::commit_growth((uint64_t) s.ullTotalPhys);
        c.ram = (uint64_t) s.ullTotalPhys;
    }
#endif
    return c;
}

}  // namespace maya::ds4::os
