// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// The operating-system layer (see q4_os.h). Written from the platform documentation:
//   POSIX and Linux: open(2) with O_DIRECT, statx(2) STATX_DIOALIGN, pread(2), fcntl(2) F_SETFL, posix_fadvise(2),
//     mmap(2), madvise(2), mlock(2), getrlimit(2), mbind(2), get_mempolicy(2), sched_setaffinity(2), sched_getcpu(3),
//     getcpu(2), readlink(2), proc(5) (meminfo, status, self/cgroup, self/exe, sys/vm/overcommit_memory,
//     sys/kernel/osrelease, version), statfs(2), the sysfs ABI of /sys/devices/system/{node,cpu}, and the cgroup
//     files: v2 cpu.max, memory.max, memory.current, memory.stat; v1 cpu.cfs_quota_us / cpu.cfs_period_us,
//     memory.limit_in_bytes, memory.usage_in_bytes, memory.stat.
//   Win32: CreateFileW (FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED), ReadFile with OVERLAPPED offsets,
//     GetFileInformationByHandleEx (FileStorageInfo), CreateFileMappingW / MapViewOfFile, PrefetchVirtualMemory,
//     VirtualAlloc / VirtualAllocExNuma / VirtualLock / SetProcessWorkingSetSize, QueryWorkingSetEx,
//     GlobalMemoryStatusEx, processor groups (GetActiveProcessorCount, GetLogicalProcessorInformationEx,
//     SetThreadGroupAffinity, GetCurrentProcessorNumberEx), GetNumaHighestNodeNumber, GetNumaNodeProcessorMask2 /
//     GetNumaNodeProcessorMaskEx, GetNumaProcessorNodeEx, GetNumaAvailableMemoryNodeEx, GetModuleFileNameW,
//     GetFileInformationByHandle (FILE_FLAG_BACKUP_SEMANTICS, for links), CreateWaitableTimerExW
//     (CREATE_WAITABLE_TIMER_HIGH_RESOLUTION), GetCommandLineW and the C runtime's argv rules, _setmode, _wfopen.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/llama-mmap.cpp, for one choice only: the errors
// after which a direct read falls back to buffered reads (EINVAL, EFAULT, EIO; ERROR_INVALID_PARAMETER,
// ERROR_NOACCESS, ERROR_INVALID_USER_BUFFER).

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS  // MSVC's C4996 for _wfopen and the C runtime's other calls: the paths are checked
#endif

#include "q4_os.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0601
#        undef _WIN32_WINNT
#        define _WIN32_WINNT 0x0601  // Windows 7: processor groups, NUMA masks, GetCurrentProcessorNumberEx
#    endif
#    include <windows.h>
#    include <fcntl.h>
#    include <io.h>
#    include <malloc.h>
#else
#    include <dirent.h>
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/resource.h>
#    include <sys/stat.h>
#    include <sys/types.h>
#    include <sys/utsname.h>
#    include <unistd.h>
#    include <csignal>
#    if defined(__linux__)
#        include <sched.h>
#        include <sys/syscall.h>
#        include <sys/vfs.h>
#    endif
#endif

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#    include <immintrin.h>
#elif defined(_M_ARM64)
#    include <intrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <mutex>
#include <thread>

namespace q4 {
namespace os {

// ---------------------------------------------------------------------------------------------------------------
// Fault injection (tests only)

namespace {
std::atomic<unsigned> g_faults{0};
}  // namespace

namespace testing {
void set_faults(unsigned mask) {
    g_faults.store(mask, std::memory_order_relaxed);
}
unsigned faults() {
    return g_faults.load(std::memory_order_relaxed);
}
}  // namespace testing

namespace {

bool faulted(unsigned f) {
    return (g_faults.load(std::memory_order_relaxed) & f) != 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Small helpers

constexpr uint64_t KiB = uint64_t(1) << 10;
constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

uint64_t round_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

std::string trim(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace((unsigned char) s[b])) {
        ++b;
    }
    while (e > b && std::isspace((unsigned char) s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string lower(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

void add_note(std::string & notes, const std::string & n) {
    if (!notes.empty()) {
        notes += "; ";
    }
    notes += n;
}

void cpu_pause() {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__) && defined(__GNUC__)
    __asm__ __volatile__("yield");
#else
    std::this_thread::yield();
#endif
}

void * aligned_bytes(size_t align, size_t n) {
#if defined(_WIN32)
    return _aligned_malloc(n, align);
#else
    void * p = nullptr;
    return posix_memalign(&p, align, n) == 0 ? p : nullptr;
#endif
}

void aligned_free(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// A per-thread aligned scratch buffer for the unaligned parts of direct reads.
struct bounce_buffer {
    uint8_t * p     = nullptr;
    size_t    cap   = 0;
    size_t    align = 0;

    bounce_buffer() = default;
    bounce_buffer(const bounce_buffer &) = delete;
    bounce_buffer & operator=(const bounce_buffer &) = delete;
    ~bounce_buffer() { aligned_free(p); }

    uint8_t * get(size_t n, size_t a) {
        if (cap < n || align < a) {
            aligned_free(p);
            p     = static_cast<uint8_t *>(aligned_bytes(a, n));
            cap   = p ? n : 0;
            align = p ? a : 0;
        }
        return p;
    }
};

thread_local bounce_buffer tl_bounce;

constexpr size_t bounce_bytes = size_t(1) << 20;  // the bounce buffer: at most this much per read call
constexpr size_t max_io       = size_t(1) << 30;  // one read call: at most this much (a multiple of any alignment)

#if !defined(_WIN32)
bool read_text(const std::string & path, std::string & out) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    out.clear();
    char   buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        out.append(buf, n);
    }
    std::fclose(f);
    return true;
}

// open(2) of a file to read, refusing what is not a regular file without waiting on it: O_NONBLOCK keeps a FIFO with
// no writer (or a device) from holding the open, and is cleared again once fstat has shown a regular file. The
// descriptor, or -1 with errno set; not_regular tells the refused kinds of file apart.
int open_regular(const std::string & path, int flags, bool & not_regular) {
    not_regular  = false;
    const int fd = ::open(path.c_str(), flags | O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        return -1;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        errno = e;
        return -1;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        not_regular = true;
        errno       = S_ISDIR(st.st_mode) ? EISDIR : EINVAL;
        return -1;
    }
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl != -1) {
        ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
    }
    return fd;
}

// "Key:   1234 kB" anywhere in text (also "Node 0 Key: ..." as the per-node meminfo writes it), in kB
bool meminfo_kb(const std::string & text, const char * key, uint64_t & kb) {
    const std::string k = std::string(key) + ":";
    size_t            pos = 0;
    while ((pos = text.find(k, pos)) != std::string::npos) {
        if (pos == 0 || text[pos - 1] == ' ' || text[pos - 1] == '\n') {
            const char * s   = text.c_str() + pos + k.size();
            char *       end = nullptr;
            errno            = 0;
            const unsigned long long v = std::strtoull(s, &end, 10);
            if (end != s && errno == 0) {
                kb = (uint64_t) v;
                return true;
            }
            return false;
        }
        pos += k.size();
    }
    return false;
}
#endif

#if defined(_WIN32)
// ---------------------------------------------------------------------------------------------------------------
// Windows helpers

bool to_wide(const std::string & s, std::wstring & w) {
    std::u16string u;
    if (!utf8_to_utf16(s, u)) {
        w.clear();
        return false;
    }
    w.assign(u.begin(), u.end());
    return true;
}

bool from_wide(const wchar_t * w, size_t n, std::string & out) {
    std::u16string u;
    u.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        u.push_back((char16_t) w[i]);
    }
    return utf16_to_utf8(u, out);
}

std::string win_error_text(DWORD e) {
    wchar_t *   buf = nullptr;
    const DWORD n   = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                         FORMAT_MESSAGE_IGNORE_INSERTS,
                                     nullptr, e, 0, reinterpret_cast<LPWSTR>(&buf), 0, nullptr);
    std::string s;
    if (n > 0 && buf) {
        from_wide(buf, n, s);
    }
    if (buf) {
        LocalFree(buf);
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) {
        s.pop_back();
    }
    const std::string code = "Windows error " + std::to_string((unsigned long) e);
    return s.empty() ? code : s + " (" + code + ")";
}

// A UTF-8 path as a wide path; one whose full path is long (248 characters or more, also a short relative path under a
// deep current directory) absolute in the \\?\ form, which has no MAX_PATH limit. false when it is not valid UTF-8.
bool win_path(const std::string & path, std::wstring & out) {
    if (!to_wide(path, out)) {
        return false;
    }
    if (out.empty() || out.rfind(L"\\\\?\\", 0) == 0 || out.rfind(L"\\\\.\\", 0) == 0) {
        return true;
    }
    const DWORD n = GetFullPathNameW(out.c_str(), 0, nullptr, nullptr);
    if (n == 0) {
        return true;  // left as it is: the call that uses it reports the error
    }
    std::wstring full((size_t) n, L'\0');
    const DWORD  m = GetFullPathNameW(out.c_str(), n, &full[0], nullptr);
    if (m == 0 || m >= n || m < 248) {
        return true;  // short enough as it is
    }
    full.resize(m);
    if (full.rfind(L"\\\\?\\", 0) == 0 || full.rfind(L"\\\\.\\", 0) == 0) {
        out = full;
    } else if (full.rfind(L"\\\\", 0) == 0) {
        out = L"\\\\?\\UNC\\" + full.substr(2);
    } else {
        out = L"\\\\?\\" + full;
    }
    return true;
}

std::wstring win_path_or_throw(const std::string & path) {
    std::wstring w;
    if (!win_path(path, w)) {
        throw os_error("the path is not valid UTF-8: " + path);
    }
    return w;
}

// A kernel32 export that older Windows versions lack, or nullptr.
template <typename F> F kernel32_fn(const char * name) {
    const HMODULE k = GetModuleHandleW(L"kernel32.dll");
    if (!k) {
        return nullptr;
    }
    const FARPROC p = GetProcAddress(k, name);
    return p ? reinterpret_cast<F>(reinterpret_cast<void (*)(void)>(p)) : nullptr;
}

constexpr int kaffinity_bits = (int) (8 * sizeof(KAFFINITY));  // 64, or 32 in a 32-bit build

// This machine's processor groups (group_layout in q4_os.h: the CPU number of group g's processor n is base[g] + n)
const group_layout & groups() {
    static const group_layout g = [] {
        WORD n = GetMaximumProcessorGroupCount();
        if (n == 0) {
            n = 1;
        }
        std::vector<int> counts;
        for (WORD i = 0; i < n; ++i) {
            counts.push_back(std::min((int) GetMaximumProcessorCount(i), kaffinity_bits));
        }
        return make_group_layout(counts);
    }();
    return g;
}

int global_cpu(WORD group, int number) {
    return group_cpu(groups(), (uint16_t) group, number);
}

void add_mask_cpus(WORD group, KAFFINITY mask, cpu_list & out) {
    group_mask_cpus(groups(), (uint16_t) group, (uint64_t) mask, out);
}

// The size and kind of what a path names, following a symbolic link, junction or other reparse point to its target
// as stat() does (GetFileAttributesExW describes the link itself: size 0). 0, or the Windows error.
DWORD win_stat(const std::wstring & wp, uint64_t & size, bool & dir) {
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExW(wp.c_str(), GetFileExInfoStandard, &a)) {
        return GetLastError();
    }
    if ((a.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0) {
        dir  = (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        size = ((uint64_t) a.nFileSizeHigh << 32) | (uint64_t) a.nFileSizeLow;
        return 0;
    }
    // CreateFileW follows the link; FILE_FLAG_BACKUP_SEMANTICS opens a directory too, and attributes need no read
    // access, so nothing is locked
    const DWORD  share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    const HANDLE h     = CreateFileW(wp.c_str(), FILE_READ_ATTRIBUTES, share, nullptr, OPEN_EXISTING,
                                     FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) {
            return e;  // a link whose target is missing
        }
        // a reparse point that cannot be opened this way (an app execution alias, for one): the entry as it is
        dir  = (a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        size = ((uint64_t) a.nFileSizeHigh << 32) | (uint64_t) a.nFileSizeLow;
        return 0;
    }
    BY_HANDLE_FILE_INFORMATION fi;
    std::memset(&fi, 0, sizeof fi);
    const DWORD e = GetFileInformationByHandle(h, &fi) ? 0 : GetLastError();
    CloseHandle(h);
    if (e == 0) {
        dir  = (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        size = ((uint64_t) fi.nFileSizeHigh << 32) | (uint64_t) fi.nFileSizeLow;
    }
    return e;
}

// A short sleep for gpu_wait: a high-resolution waitable timer (Windows 10 1803 and later), one per thread; false
// when there is none (Sleep would last a timer tick, 15.6 ms by default)
bool win_short_sleep(int64_t ns) {
    struct waitable_timer {
        HANDLE h = nullptr;
        waitable_timer() {
            const DWORD high_resolution = 0x00000002;  // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
            h = CreateWaitableTimerExW(nullptr, nullptr, high_resolution, TIMER_ALL_ACCESS);
        }
        ~waitable_timer() {
            if (h) {
                CloseHandle(h);
            }
        }
        waitable_timer(const waitable_timer &)             = delete;
        waitable_timer & operator=(const waitable_timer &) = delete;
    };
    thread_local waitable_timer t;
    if (!t.h) {
        return false;
    }
    LARGE_INTEGER due;
    due.QuadPart = -(LONGLONG) std::max<int64_t>(ns / 100, 1);  // relative, in units of 100 ns
    if (!SetWaitableTimer(t.h, &due, 0, nullptr, nullptr, FALSE)) {
        return false;
    }
    return WaitForSingleObject(t.h, INFINITE) == WAIT_OBJECT_0;
}

// A positional read on a handle opened with FILE_FLAG_OVERLAPPED. Returns 0 or the Windows error; got is the bytes
// read (0 at or past the end of the file).
DWORD win_pread(HANDLE h, void * buf, DWORD n, uint64_t off, DWORD & got) {
    OVERLAPPED ov;
    std::memset(&ov, 0, sizeof ov);
    ov.Offset     = (DWORD) (off & 0xffffffffu);
    ov.OffsetHigh = (DWORD) (off >> 32);
    ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ov.hEvent) {
        return GetLastError();
    }
    got       = 0;
    DWORD err = 0;
    if (!ReadFile(h, buf, n, nullptr, &ov)) {
        err = GetLastError();
        if (err == ERROR_IO_PENDING) {
            err = GetOverlappedResult(h, &ov, &got, TRUE) ? 0 : GetLastError();
        }
    } else {
        err = GetOverlappedResult(h, &ov, &got, FALSE) ? 0 : GetLastError();
    }
    CloseHandle(ov.hEvent);
    if (err == ERROR_HANDLE_EOF) {
        err = 0;
        got = 0;
    }
    return err;
}

// The sector alignment unbuffered reads need on this file's volume (FileStorageInfo, Windows 8 and later); 4096
// when the system does not say.
size_t win_sector_alignment(HANDLE h) {
    struct storage_info {  // FILE_STORAGE_INFO
        ULONG LogicalBytesPerSector;
        ULONG PhysicalBytesPerSectorForAtomicity;
        ULONG PhysicalBytesPerSectorForPerformance;
        ULONG FileSystemEffectivePhysicalBytesPerSectorForAtomicity;
        ULONG Flags;
        ULONG ByteOffsetForSectorAlignment;
        ULONG ByteOffsetForPartitionAlignment;
    } si;
    std::memset(&si, 0, sizeof si);
    const FILE_INFO_BY_HANDLE_CLASS storage_class = (FILE_INFO_BY_HANDLE_CLASS) 16;  // FileStorageInfo
    if (!GetFileInformationByHandleEx(h, storage_class, &si, (DWORD) sizeof si)) {
        return 4096;
    }
    size_t a = std::max<size_t>(si.LogicalBytesPerSector, si.PhysicalBytesPerSectorForPerformance);
    if (a < 512 || a > 65536 || (a & (a - 1)) != 0) {
        a = 4096;
    }
    return a;
}

std::mutex g_ws_mu;  // the working-set size changes that VirtualLock needs

bool win_lock(void * p, size_t len, std::string & why) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    const HANDLE proc = GetCurrentProcess();
    SIZE_T       mn   = 0;
    SIZE_T       mx   = 0;
    if (!GetProcessWorkingSetSize(proc, &mn, &mx)) {
        why = "GetProcessWorkingSetSize: " + win_error_text(GetLastError());
        return false;
    }
    if (len > static_cast<size_t>(std::numeric_limits<SIZE_T>::max()) - mn ||
        len > static_cast<size_t>(std::numeric_limits<SIZE_T>::max()) - mx) {
        why = "the working set request overflows SIZE_T for " + format_bytes(len);
        return false;
    }
    if (!SetProcessWorkingSetSizeEx(proc, mn + len, mx + len, 0) &&
        !SetProcessWorkingSetSize(proc, mn + len, mx + len)) {
        why = "the working set cannot grow by " + format_bytes(len) + ": " + win_error_text(GetLastError());
        return false;
    }
    if (!VirtualLock(p, len)) {
        const DWORD e = GetLastError();
        SetProcessWorkingSetSize(proc, mn, mx);
        why = "VirtualLock: " + win_error_text(e);
        return false;
    }
    return true;
}

void win_unlock(void * p, size_t len) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    VirtualUnlock(p, len);
    const HANDLE proc = GetCurrentProcess();
    SIZE_T       mn   = 0;
    SIZE_T       mx   = 0;
    if (GetProcessWorkingSetSize(proc, &mn, &mx) && mn >= len && mx >= len) {
        SetProcessWorkingSetSize(proc, mn - len, mx - len);
    }
}
#endif  // _WIN32

#if defined(__linux__)
// ---------------------------------------------------------------------------------------------------------------
// Linux helpers

// The direct-I/O alignment of an open file (statx STATX_DIOALIGN, Linux 6.1 and later), read from the kernel's
// struct statx at its fixed offsets: stx_mask at 0x00, stx_dio_mem_align at 0x98, stx_dio_offset_align at 0x9c.
// 1: supported, with mem and off set; 0: the file system said it does not support direct I/O; -1: unknown.
int dio_alignment(int fd, size_t & mem, size_t & off) {
#    if defined(SYS_statx) && defined(AT_EMPTY_PATH)
    alignas(8) unsigned char buf[256];
    std::memset(buf, 0, sizeof buf);
    const unsigned want = 0x2000u;  // STATX_DIOALIGN
    if (syscall(SYS_statx, fd, "", AT_EMPTY_PATH, want, buf) != 0) {
        return -1;
    }
    uint32_t mask = 0;
    uint32_t m    = 0;
    uint32_t o    = 0;
    std::memcpy(&mask, buf, 4);
    if ((mask & want) == 0) {
        return -1;
    }
    std::memcpy(&m, buf + 0x98, 4);
    std::memcpy(&o, buf + 0x9c, 4);
    if (o == 0) {
        return 0;
    }
    mem = m;
    off = o;
    return 1;
#    else
    (void) fd;
    (void) mem;
    (void) off;
    return -1;
#    endif
}

// mbind(MPOL_PREFERRED, or MPOL_BIND with safe MPOL_PREFERRED fallback when strict=true) of
// [p, p + len) to one node, before the pages are first touched.
bool bind_to_node(void * p, size_t len, int node, std::string & why, bool strict = false) {
#    if defined(SYS_mbind)
    const size_t               bits = 8 * sizeof(unsigned long);
    std::vector<unsigned long> mask((size_t) node / bits + 1, 0UL);
    mask[(size_t) node / bits] |= 1UL << ((size_t) node % bits);
    // the kernel reads maxnode - 1 bits of the mask
    const unsigned long maxnode        = (unsigned long) (mask.size() * bits + 1);
    const int           mpol_preferred = 1;
    const int           mpol_bind      = 2;
    if (strict && syscall(SYS_mbind, p, (unsigned long) len, mpol_bind, mask.data(), maxnode, 0U) == 0) {
        return true;
    }
    if (syscall(SYS_mbind, p, (unsigned long) len, mpol_preferred, mask.data(), maxnode, 0U) != 0) {
        why = std::string("mbind: ") + std::strerror(errno);
        return false;
    }
    return true;
#    else
    (void) p;
    (void) len;
    (void) node;
    (void) strict;
    why = "mbind is not available";
    return false;
#    endif
}

// sched_setaffinity of the calling thread to cpus (sorted, not empty, each in 0 .. 2^22)
bool linux_set_affinity(const cpu_list & cpus, std::string * why) {
    const int   ncpu = std::max(1024, cpus.back() + 1);
    cpu_set_t * s    = CPU_ALLOC(ncpu);
    if (!s) {
        if (why) {
            *why = "out of memory";
        }
        return false;
    }
    const size_t sz = CPU_ALLOC_SIZE(ncpu);
    CPU_ZERO_S(sz, s);
    for (const int c : cpus) {
        CPU_SET_S(c, sz, s);
    }
    const int r = ::sched_setaffinity(0, sz, s);
    const int e = errno;
    CPU_FREE(s);
    if (r != 0) {
        if (why) {
            *why = std::string("sched_setaffinity: ") + std::strerror(e);
        }
        return false;
    }
    return true;
}

bool has_cap_ipc_lock() {
    std::string st;
    if (!read_text("/proc/self/status", st)) {
        return false;
    }
    const size_t pos = st.find("CapEff:");
    if (pos == std::string::npos) {
        return false;
    }
    const unsigned long long caps = std::strtoull(st.c_str() + pos + 7, nullptr, 16);
    return ((caps >> 14) & 1ULL) != 0;  // CAP_IPC_LOCK
}

std::string memlock_text() {
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        return "unknown";
    }
    return rl.rlim_cur == RLIM_INFINITY ? std::string("unlimited") : format_bytes((uint64_t) rl.rlim_cur);
}

// cpu.max: "max 100000" or "<quota> <period>"; the quota in CPUs, 0 when unlimited or unreadable
double cgroup2_quota(const std::string & dir) {
    std::string t;
    if (!read_text(dir + "/cpu.max", t)) {
        return 0.0;
    }
    t = trim(t);
    if (t.compare(0, 3, "max") == 0) {
        return 0.0;
    }
    char *       end = nullptr;
    const double q   = std::strtod(t.c_str(), &end);
    const double p   = end ? std::strtod(end, nullptr) : 0.0;
    return (q > 0.0 && p > 0.0) ? q / p : 0.0;
}

// A byte count from a cgroup file. false when it is missing, unreadable, "max", or v1's "no limit" (about 2^63).
bool cgroup_bytes(const std::string & path, uint64_t & v) {
    std::string t;
    if (!read_text(path, t)) {
        return false;
    }
    t = trim(t);
    if (t.empty() || !std::isdigit((unsigned char) t[0])) {
        return false;
    }
    char * end = nullptr;
    errno      = 0;
    const unsigned long long x = std::strtoull(t.c_str(), &end, 10);
    if (errno != 0 || x >= (1ULL << 62)) {
        return false;
    }
    v = (uint64_t) x;
    return true;
}

// "key value" lines (memory.stat): the value of key
bool stat_line(const std::string & text, const std::string & key, uint64_t & v) {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) {
            eol = text.size();
        }
        if (eol - pos > key.size() && text.compare(pos, key.size(), key) == 0 && text[pos + key.size()] == ' ') {
            v = (uint64_t) std::strtoull(text.c_str() + pos + key.size() + 1, nullptr, 10);
            return true;
        }
        pos = eol + 1;
    }
    return false;
}

// The memory cgroup level with the least room (limit less its working set), from the process's group up to the root
// of the mount: see memory_info::cgroup_limit.
void cgroup_memory(uint64_t & limit, uint64_t & used) {
    limit = 0;
    used  = 0;
    std::string cg;
    if (!read_text("/proc/self/cgroup", cg)) {
        return;
    }
    uint64_t best_room = std::numeric_limits<uint64_t>::max();
    // walks one hierarchy: root (the mount), rel (the group's path in it), and the v1 or v2 file names
    const auto walk = [&](const std::string & root, std::string rel, bool v2) {
        while (!rel.empty() && rel.back() == '/') {
            rel.pop_back();
        }
        std::string dir = root + rel;
        struct stat st;
        if (::stat(dir.c_str(), &st) != 0) {
            dir = root;  // a container that mounts only its own group
        }
        for (;;) {
            uint64_t lim = 0;
            if (cgroup_bytes(dir + (v2 ? "/memory.max" : "/memory.limit_in_bytes"), lim)) {
                uint64_t    cur      = 0;
                uint64_t    inactive = 0;
                std::string ms;
                cgroup_bytes(dir + (v2 ? "/memory.current" : "/memory.usage_in_bytes"), cur);
                if (read_text(dir + "/memory.stat", ms)) {
                    stat_line(ms, v2 ? "inactive_file" : "total_inactive_file", inactive);
                }
                const uint64_t ws   = cur > inactive ? cur - inactive : 0;
                const uint64_t room = lim > ws ? lim - ws : 0;
                if (room < best_room) {
                    best_room = room;
                    limit     = lim;
                    used      = ws;
                }
            }
            if (dir.size() <= root.size()) {
                break;
            }
            dir = dir.substr(0, dir.rfind('/'));
        }
    };
    size_t pos = 0;
    while (pos < cg.size()) {
        size_t eol = cg.find('\n', pos);
        if (eol == std::string::npos) {
            eol = cg.size();
        }
        const std::string line = cg.substr(pos, eol - pos);
        pos                    = eol + 1;
        // "<id>:<controllers>:<path>"; v2 is "0::<path>"
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? std::string::npos : line.find(':', a + 1);
        if (b == std::string::npos) {
            continue;
        }
        const std::string ctl  = "," + line.substr(a + 1, b - a - 1) + ",";
        const std::string path = line.substr(b + 1);
        if (ctl == ",,") {
            walk("/sys/fs/cgroup", path, true);
        } else if (ctl.find(",memory,") != std::string::npos) {
            walk("/sys/fs/cgroup/memory", path, false);
        }
    }
}
#endif  // __linux__

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Text and paths

bool utf8_to_utf16(const std::string & in, std::u16string & out) {
    out.clear();
    out.reserve(in.size());
    const unsigned char * s = reinterpret_cast<const unsigned char *>(in.data());
    const size_t          n = in.size();
    size_t                i = 0;
    while (i < n) {
        uint32_t c = s[i];
        if (c < 0x80) {
            out.push_back((char16_t) c);
            ++i;
            continue;
        }
        size_t   len  = 0;
        uint32_t least = 0;
        if ((c & 0xE0) == 0xC0) {
            len   = 2;
            c    &= 0x1F;
            least = 0x80;
        } else if ((c & 0xF0) == 0xE0) {
            len   = 3;
            c    &= 0x0F;
            least = 0x800;
        } else if ((c & 0xF8) == 0xF0) {
            len   = 4;
            c    &= 0x07;
            least = 0x10000;
        } else {
            out.clear();
            return false;
        }
        if (n - i < len) {
            out.clear();
            return false;
        }
        for (size_t k = 1; k < len; ++k) {
            const uint32_t b = s[i + k];
            if ((b & 0xC0) != 0x80) {
                out.clear();
                return false;
            }
            c = (c << 6) | (b & 0x3F);
        }
        if (c < least || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) {
            out.clear();
            return false;
        }
        if (c >= 0x10000) {
            c -= 0x10000;
            out.push_back((char16_t) (0xD800 + (c >> 10)));
            out.push_back((char16_t) (0xDC00 + (c & 0x3FF)));
        } else {
            out.push_back((char16_t) c);
        }
        i += len;
    }
    return true;
}

bool utf16_to_utf8(const std::u16string & in, std::string & out) {
    out.clear();
    out.reserve(in.size());
    const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) {
        uint32_t c = in[i];
        if (c >= 0xD800 && c <= 0xDBFF) {
            if (i + 1 >= n || in[i + 1] < 0xDC00 || in[i + 1] > 0xDFFF) {
                out.clear();
                return false;
            }
            c = 0x10000 + ((c - 0xD800) << 10) + ((uint32_t) in[i + 1] - 0xDC00);
            ++i;
        } else if (c >= 0xDC00 && c <= 0xDFFF) {
            out.clear();
            return false;
        }
        if (c < 0x80) {
            out.push_back((char) c);
        } else if (c < 0x800) {
            out.push_back((char) (0xC0 | (c >> 6)));
            out.push_back((char) (0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            out.push_back((char) (0xE0 | (c >> 12)));
            out.push_back((char) (0x80 | ((c >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (c & 0x3F)));
        } else {
            out.push_back((char) (0xF0 | (c >> 18)));
            out.push_back((char) (0x80 | ((c >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((c >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (c & 0x3F)));
        }
    }
    return true;
}

std::vector<std::u16string> split_command_line(const std::u16string & cl) {
    std::vector<std::u16string> args;
    const size_t                n = cl.size();
    size_t                      i = 0;
    if (n == 0) {
        return args;
    }
    // the program: quotes group, nothing else is special
    {
        std::u16string a;
        bool           quoted = false;
        while (i < n) {
            const char16_t c = cl[i];
            if (c == u'"') {
                quoted = !quoted;
                ++i;
                continue;
            }
            if (!quoted && (c == u' ' || c == u'\t')) {
                break;
            }
            a.push_back(c);
            ++i;
        }
        args.push_back(a);
    }
    for (;;) {
        while (i < n && (cl[i] == u' ' || cl[i] == u'\t')) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        std::u16string a;
        bool           quoted = false;
        while (i < n) {
            const char16_t c = cl[i];
            if (c == u'\\') {
                size_t slashes = 0;
                while (i < n && cl[i] == u'\\') {
                    ++slashes;
                    ++i;
                }
                if (i < n && cl[i] == u'"') {
                    a.append(slashes / 2, u'\\');
                    if (slashes % 2 == 1) {
                        a.push_back(u'"');  // an escaped quote
                        ++i;
                    }
                    // an even count: the quote is a delimiter, handled next
                } else {
                    a.append(slashes, u'\\');
                }
                continue;
            }
            if (c == u'"') {
                if (quoted && i + 1 < n && cl[i + 1] == u'"') {
                    a.push_back(u'"');  // "" inside quotes: one literal quote, still quoted
                    i += 2;
                    continue;
                }
                quoted = !quoted;
                ++i;
                continue;
            }
            if (!quoted && (c == u' ' || c == u'\t')) {
                break;
            }
            a.push_back(c);
            ++i;
        }
        args.push_back(a);
    }
    return args;
}

std::vector<std::string> utf8_args(int argc, char ** argv) {
    std::vector<std::string> out;
#if defined(_WIN32)
    const wchar_t * cl = GetCommandLineW();
    if (cl) {
        std::u16string u;
        for (const wchar_t * p = cl; *p; ++p) {
            u.push_back((char16_t) *p);
        }
        const std::vector<std::u16string> parts = split_command_line(u);
        bool                              ok    = (int) parts.size() == argc;
        for (size_t k = 0; ok && k < parts.size(); ++k) {
            std::string s;
            ok = utf16_to_utf8(parts[k], s);
            out.push_back(s);
        }
        if (ok) {
            return out;
        }
        out.clear();
    }
#endif
    for (int k = 0; argv && k < argc; ++k) {
        out.push_back(argv[k] ? argv[k] : "");
    }
    return out;
}

bool env_get(const std::string & name, std::string & value) {
#if defined(_WIN32)
    std::wstring wn;
    if (!to_wide(name, wn)) {
        return false;
    }
    std::vector<wchar_t> buf(256);
    for (int tries = 0; tries < 4; ++tries) {
        SetLastError(0);
        const DWORD n = GetEnvironmentVariableW(wn.c_str(), buf.data(), (DWORD) buf.size());
        if (n == 0) {
            if (GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
                return false;
            }
            value.clear();
            return true;
        }
        if (n < buf.size()) {
            return from_wide(buf.data(), n, value);
        }
        buf.resize((size_t) n);  // the size with the terminating null
    }
    return false;
#else
    const char * v = std::getenv(name.c_str());
    if (!v) {
        return false;
    }
    value = v;
    return true;
#endif
}

std::FILE * fopen_utf8(const std::string & path, const char * mode) {
#if defined(_WIN32)
    std::wstring wp;
    std::wstring wm;
    if (!win_path(path, wp) || !to_wide(mode ? mode : "", wm)) {
        errno = EINVAL;
        return nullptr;
    }
    return _wfopen(wp.c_str(), wm.c_str());
#else
    return std::fopen(path.c_str(), mode);
#endif
}

bool remove_file(const std::string & path) {
#if defined(_WIN32)
    std::wstring wp;
    return win_path(path, wp) && DeleteFileW(wp.c_str()) != 0;
#else
    return ::unlink(path.c_str()) == 0;
#endif
}

bool file_size(const std::string & path, uint64_t & size, std::string * why) {
#if defined(_WIN32)
    std::wstring wp;
    if (!win_path(path, wp)) {
        if (why) {
            *why = "the path is not valid UTF-8";
        }
        return false;
    }
    uint64_t    sz  = 0;
    bool        dir = false;
    const DWORD e   = win_stat(wp, sz, dir);
    if (e != 0) {
        if (why) {
            *why = win_error_text(e);
        }
        return false;
    }
    if (dir) {
        if (why) {
            *why = "it is a directory";
        }
        return false;
    }
    size = sz;
    return true;
#else
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        if (why) {
            *why = std::strerror(errno);
        }
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        if (why) {
            *why = "it is not a regular file";
        }
        return false;
    }
    size = (uint64_t) st.st_size;
    return true;
#endif
}

bool file_exists(const std::string & path) {
#if defined(_WIN32)
    std::wstring wp;
    uint64_t     sz  = 0;
    bool         dir = false;
    return win_path(path, wp) && win_stat(wp, sz, dir) == 0;
#else
    struct stat st;
    return ::stat(path.c_str(), &st) == 0;
#endif
}

bool absolute_path(const std::string & path, std::string & out) {
    if (path.empty()) {
        return false;
    }
#if defined(_WIN32)
    std::wstring wp;
    if (!to_wide(path, wp)) {
        return false;
    }
    const DWORD n = GetFullPathNameW(wp.c_str(), 0, nullptr, nullptr);
    if (n == 0) {
        return false;
    }
    std::wstring full((size_t) n, L'\0');
    const DWORD  m = GetFullPathNameW(wp.c_str(), n, &full[0], nullptr);
    if (m == 0 || m >= n) {
        return false;
    }
    return from_wide(full.c_str(), m, out);
#else
    char * r = ::realpath(path.c_str(), nullptr);
    if (r) {
        out = r;
        std::free(r);
        return true;
    }
    if (path[0] == '/') {
        out = path;
        return true;
    }
    std::vector<char> cwd(4096);
    while (!::getcwd(cwd.data(), cwd.size())) {
        if (errno != ERANGE || cwd.size() > (size_t(1) << 20)) {
            return false;
        }
        cwd.resize(cwd.size() * 2);
    }
    out = std::string(cwd.data()) + "/" + path;
    return true;
#endif
}

std::string temp_dir() {
#if defined(_WIN32)
    wchar_t     buf[MAX_PATH + 2];
    const DWORD n = GetTempPathW(MAX_PATH + 1, buf);
    std::string s;
    if (n > 0 && n <= MAX_PATH + 1 && from_wide(buf, n, s)) {
        while (s.size() > 3 && (s.back() == '\\' || s.back() == '/')) {
            s.pop_back();
        }
        return s;
    }
    return ".";
#else
    std::string t;
    if (!env_get("TMPDIR", t) || t.empty()) {
        t = "/tmp";
    }
    while (t.size() > 1 && t.back() == '/') {
        t.pop_back();
    }
    return t;
#endif
}

std::string executable_path() {
#if defined(_WIN32)
    std::vector<wchar_t> buf(MAX_PATH + 1);
    for (int tries = 0; tries < 6; ++tries) {
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
        if (n == 0) {
            return std::string();
        }
        if (n < buf.size()) {  // otherwise the name was cut to fit
            std::string s;
            return from_wide(buf.data(), n, s) ? s : std::string();
        }
        buf.resize(buf.size() * 4);
    }
    return std::string();
#elif defined(__linux__)
    std::vector<char> buf(4096);
    for (int tries = 0; tries < 4; ++tries) {
        const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size());
        if (n < 0) {
            return std::string();
        }
        if ((size_t) n < buf.size()) {
            return std::string(buf.data(), (size_t) n);
        }
        buf.resize(buf.size() * 4);
    }
    return std::string();
#else
    return std::string();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// mapped_file

struct mapped_file::impl {
    std::string path;
    uint8_t *   addr = nullptr;
    uint64_t    size = 0;
};

mapped_file::mapped_file(const std::string & path, access_hint hint) : p_(new impl) {
    p_->path = path;
#if defined(_WIN32)
    const std::wstring wp    = win_path_or_throw(path);
    DWORD              flags = FILE_ATTRIBUTE_NORMAL;
    if (hint == access_hint::sequential) {
        flags |= FILE_FLAG_SEQUENTIAL_SCAN;
    } else if (hint == access_hint::random) {
        flags |= FILE_FLAG_RANDOM_ACCESS;
    }
    const HANDLE f = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        throw os_error("cannot open " + path + ": " + win_error_text(GetLastError()));
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) {
        const DWORD e = GetLastError();
        CloseHandle(f);
        throw os_error("cannot read the size of " + path + ": " + win_error_text(e));
    }
    p_->size = (uint64_t) sz.QuadPart;
    if (p_->size == 0) {
        CloseHandle(f);
        return;
    }
    if (p_->size > (uint64_t) std::numeric_limits<size_t>::max()) {
        CloseHandle(f);
        throw os_error("cannot map " + path + ": it is larger than this build's address space");
    }
    const HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    DWORD        e = GetLastError();
    CloseHandle(f);
    if (!m) {
        throw os_error("cannot map " + path + ": " + win_error_text(e));
    }
    void * a = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    e        = GetLastError();
    CloseHandle(m);
    if (!a) {
        throw os_error("cannot map a view of " + path + ": " + win_error_text(e));
    }
    p_->addr = static_cast<uint8_t *>(a);
    if (hint == access_hint::willneed) {
        advise(0, 0, hint);  // sequential and random went into the open above
    }
#else
    bool      not_regular = false;
    const int fd          = open_regular(path, 0, not_regular);
    if (fd < 0) {
        throw os_error(not_regular ? "cannot map " + path + ": it is not a regular file"
                                   : "cannot open " + path + ": " + std::strerror(errno));
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        throw os_error("cannot read the size of " + path + ": " + std::strerror(e));
    }
    p_->size = (uint64_t) st.st_size;
    if (p_->size == 0) {
        ::close(fd);
        return;
    }
    if (p_->size > (uint64_t) std::numeric_limits<size_t>::max()) {
        ::close(fd);
        throw os_error("cannot map " + path + ": it is larger than this build's address space");
    }
    void *    a = ::mmap(nullptr, (size_t) p_->size, PROT_READ, MAP_SHARED, fd, 0);
    const int e = errno;
    ::close(fd);  // the mapping keeps the file
    if (a == MAP_FAILED) {
        throw os_error("cannot map " + path + ": " + std::strerror(e));
    }
    p_->addr = static_cast<uint8_t *>(a);
    if (hint != access_hint::normal) {
        advise(0, 0, hint);
    }
#endif
}

mapped_file::~mapped_file() {
    if (p_ && p_->addr) {
#if defined(_WIN32)
        UnmapViewOfFile(p_->addr);
#else
        ::munmap(p_->addr, (size_t) p_->size);
#endif
    }
}

const uint8_t * mapped_file::data() const {
    return p_->addr;
}
uint64_t mapped_file::size() const {
    return p_->size;
}
const std::string & mapped_file::path() const {
    return p_->path;
}

bool mapped_file::advise(uint64_t offset, uint64_t len, access_hint hint) const {
    if (!p_->addr || offset >= p_->size) {
        return false;
    }
    const uint64_t end   = (len == 0 || len > p_->size - offset) ? p_->size : offset + len;
    const uint64_t ps    = page_size();
    const uint64_t begin = offset - offset % ps;
    uint8_t *      a     = p_->addr + begin;
    const size_t   n     = (size_t) (end - begin);
#if defined(_WIN32)
    if (hint == access_hint::willneed) {
        struct range_entry {  // WIN32_MEMORY_RANGE_ENTRY
            PVOID  VirtualAddress;
            SIZE_T NumberOfBytes;
        } r;
        r.VirtualAddress    = a;
        r.NumberOfBytes     = n;
        typedef BOOL(WINAPI * prefetch_fn)(HANDLE, ULONG_PTR, range_entry *, ULONG);
        static const prefetch_fn prefetch = kernel32_fn<prefetch_fn>("PrefetchVirtualMemory");
        return prefetch && prefetch(GetCurrentProcess(), 1, &r, 0) != 0;
    }
    if (hint == access_hint::dontneed) {
        // VirtualUnlock on pages that are not locked takes them out of the working set (and fails NOT_LOCKED)
        return VirtualUnlock(a, n) != 0 || GetLastError() == ERROR_NOT_LOCKED;
    }
    return false;
#else
    int adv = MADV_NORMAL;
    switch (hint) {
        case access_hint::normal:
            adv = MADV_NORMAL;
            break;
        case access_hint::sequential:
            adv = MADV_SEQUENTIAL;
            break;
        case access_hint::random:
            adv = MADV_RANDOM;
            break;
        case access_hint::willneed:
            adv = MADV_WILLNEED;
            break;
        case access_hint::dontneed:
            adv = MADV_DONTNEED;
            break;
    }
    return ::madvise(a, n, adv) == 0;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// direct_file

struct direct_file::impl {
    std::string       path;
    uint64_t          size = 0;
    std::atomic<bool> direct{false};
    size_t            align = 1;  // set at open, never changed
    std::mutex        mu;         // the fallback and the opening of the buffered handle
    std::string       reason;
#if defined(_WIN32)
    HANDLE              h = INVALID_HANDLE_VALUE;  // the first handle (unbuffered when direct)
    std::atomic<HANDLE> hb{INVALID_HANDLE_VALUE};  // a buffered handle, opened when h is unbuffered and one is needed
    std::wstring        wpath;
    DWORD               buffered_flags = 0;
#else
    int              fd = -1;
    std::atomic<int> bfd{-1};  // a buffered descriptor, opened when fd has O_DIRECT and one is needed
    access_hint      hint = access_hint::normal;  // the buffered path's read-ahead hint, for every buffered descriptor
#endif

    // what direct_read returns instead of a byte count
    static constexpr int64_t refused    = -1;  // the file system refused: the file has fallen back to buffered reads
    static constexpr int64_t bad_memory = -2;  // the caller's memory cannot take a direct read: this read only goes
                                               // buffered

    ~impl() {
#if defined(_WIN32)
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
        const HANDLE b = hb.load();
        if (b != INVALID_HANDLE_VALUE) {
            CloseHandle(b);
        }
#else
        if (fd >= 0) {
            ::close(fd);
        }
        if (bfd.load() >= 0) {
            ::close(bfd.load());
        }
#endif
    }

#if defined(_WIN32)
    // The buffered handle, opened once (mu held). Throws os_error.
    HANDLE open_buffered_locked() {
        HANDLE b = hb.load(std::memory_order_acquire);
        if (b == INVALID_HANDLE_VALUE) {
            b = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, buffered_flags,
                            nullptr);
            if (b == INVALID_HANDLE_VALUE) {
                throw os_error("cannot open " + path + " for buffered reads: " + win_error_text(GetLastError()));
            }
            hb.store(b, std::memory_order_release);
        }
        return b;
    }

    // The handle for a buffered read: h once it reads buffered (opened so, or fallen back with hb beside it), else hb.
    HANDLE buffered_handle() {
        if (!direct.load(std::memory_order_acquire)) {  // what the fallback stored before it is seen now
            const HANDLE b = hb.load(std::memory_order_acquire);
            return b != INVALID_HANDLE_VALUE ? b : h;
        }
        std::lock_guard<std::mutex> lk(mu);
        return open_buffered_locked();
    }
#else
    // The read-ahead hint on a descriptor that reads buffered.
    void advise(int f) const {
#    if defined(POSIX_FADV_SEQUENTIAL)
        if (hint == access_hint::sequential) {
            ::posix_fadvise(f, 0, 0, POSIX_FADV_SEQUENTIAL);
        } else if (hint == access_hint::random) {
            ::posix_fadvise(f, 0, 0, POSIX_FADV_RANDOM);
        }
#    else
        (void) f;
#    endif
    }

    // The buffered descriptor, opened once (mu held). Throws os_error.
    int open_buffered_locked() {
        int b = bfd.load(std::memory_order_acquire);
        if (b < 0) {
            bool not_regular = false;
            b                = open_regular(path, 0, not_regular);
            if (b < 0) {
                throw os_error("cannot open " + path + " for buffered reads: " +
                               (not_regular ? std::string("it is no longer a regular file") : std::strerror(errno)));
            }
            advise(b);
            bfd.store(b, std::memory_order_release);
        }
        return b;
    }

    // The descriptor for a buffered read: fd once it reads buffered (opened so, or O_DIRECT cleared), else bfd.
    int buffered_fd() {
        if (!direct.load(std::memory_order_acquire)) {  // what the fallback stored before it is seen now
            const int b = bfd.load(std::memory_order_acquire);
            return b >= 0 ? b : fd;
        }
        std::lock_guard<std::mutex> lk(mu);
        return open_buffered_locked();
    }
#endif

    // Turns the file into a buffered one (once). Throws os_error when not even that works.
    void fall_back(const std::string & why) {
        std::lock_guard<std::mutex> lk(mu);
        if (!direct.load(std::memory_order_acquire)) {
            return;
        }
#if defined(_WIN32)
        open_buffered_locked();
#else
        if (bfd.load(std::memory_order_acquire) < 0) {
            bool cleared = false;
#    if defined(O_DIRECT)
            const int fl = ::fcntl(fd, F_GETFL);
            cleared      = fl != -1 && ::fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0;
#    endif
            if (cleared) {
                advise(fd);
            } else {
                open_buffered_locked();
            }
        }
#endif
        reason = why;
        direct.store(false, std::memory_order_release);
    }

    // A direct read of n bytes at off into buf (all aligned; callers_memory: buf is the caller's, not the bounce
    // buffer). The bytes read (short only at the end of the file), refused (the file system refused direct I/O: the
    // file has fallen back, the caller reads again buffered) or bad_memory (the caller's memory cannot take a direct
    // read: the caller reads again buffered, the file stays direct).
    int64_t direct_read(void * buf, size_t n, uint64_t off, bool callers_memory) {
        if (faulted(testing::fault_direct_read)) {
            fall_back("the file system refused a direct read (simulated)");
            return refused;
        }
        if (callers_memory && faulted(testing::fault_direct_memory)) {
            return bad_memory;
        }
        size_t done = 0;
        while (done < n) {
            const size_t want = std::min(n - done, max_io);
#if defined(_WIN32)
            DWORD       got = 0;
            const DWORD e   = win_pread(h, static_cast<uint8_t *>(buf) + done, (DWORD) want, off + done, got);
            if (callers_memory && (e == ERROR_NOACCESS || e == ERROR_INVALID_USER_BUFFER)) {
                return bad_memory;
            }
            if (e == ERROR_INVALID_PARAMETER || e == ERROR_NOT_SUPPORTED) {
                fall_back("the file system refused an unbuffered read (" + win_error_text(e) + ")");
                return refused;
            }
            if (e != 0) {
                throw os_error("cannot read " + path + " at offset " + std::to_string(off + done) + ": " +
                               win_error_text(e));
            }
            size_t r = got;
#else
            const ssize_t rr = ::pread(fd, static_cast<uint8_t *>(buf) + done, want, (off_t) (off + done));
            if (rr < 0) {
                const int e = errno;
                if (e == EINTR) {
                    continue;
                }
                if (callers_memory && e == EFAULT) {
                    return bad_memory;
                }
                // EIO as well, as the specification has it: a FUSE or network file system may answer a direct read
                // with it; a disk that really fails fails the buffered read too
                if (e == EINVAL || e == EOPNOTSUPP || e == EIO) {
                    fall_back(std::string("the file system refused a direct read (") + std::strerror(e) + ")");
                    return refused;
                }
                throw os_error("cannot read " + path + " at offset " + std::to_string(off + done) + ": " +
                               std::strerror(e));
            }
            size_t r = (size_t) rr;
#endif
            if (r == want && want > 1 && off + done + r < size && faulted(testing::fault_direct_short)) {
                r = want / 2;  // as a network file system may answer
            }
            if (r == 0) {
                break;  // the end of the file
            }
            done += r;
            if (r < want) {
                if (off + done >= size) {
                    break;  // the end of the file
                }
                // short before the end (a network file system): the next direct read would start unaligned
                fall_back("a direct read returned " + std::to_string(r) + " of " + std::to_string(want) +
                          " bytes before the end of the file");
                return refused;
            }
        }
        return (int64_t) done;
    }

    size_t buffered_read(uint8_t * out, size_t n, uint64_t off) {
        size_t done = 0;
#if defined(_WIN32)
        const HANDLE hh = buffered_handle();
        while (done < n) {
            const DWORD want = (DWORD) std::min(n - done, max_io);
            DWORD       got  = 0;
            const DWORD e    = win_pread(hh, out + done, want, off + done, got);
            if (e != 0) {
                throw os_error("cannot read " + path + " at offset " + std::to_string(off + done) + ": " +
                               win_error_text(e));
            }
            if (got == 0) {
                break;
            }
            done += got;
        }
#else
        const int f = buffered_fd();
        while (done < n) {
            const size_t  want = std::min(n - done, max_io);
            const ssize_t r    = ::pread(f, out + done, want, (off_t) (off + done));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw os_error("cannot read " + path + " at offset " + std::to_string(off + done) + ": " +
                               std::strerror(errno));
            }
            if (r == 0) {
                break;
            }
            done += (size_t) r;
        }
#endif
        return done;
    }
};

direct_file::direct_file(const std::string & path, const direct_options & opt) : p_(new impl) {
    impl & d = *p_;
    d.path   = path;
    // #2247: honor MAYA_EXPERT_DIRECT=0 (or off/false) to allow buffered reads consistently.
    bool want_direct = opt.direct;
    if (want_direct) {
        if (const char * ev = std::getenv("MAYA_EXPERT_DIRECT");
            ev != nullptr && (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0)) {
            want_direct = false;
            d.reason    = "disabled by MAYA_EXPERT_DIRECT=0";
        }
    }
#if defined(_WIN32)
    d.wpath           = win_path_or_throw(path);
    const DWORD base  = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
    DWORD       cache = 0;
    if (opt.hint == access_hint::sequential) {
        cache = FILE_FLAG_SEQUENTIAL_SCAN;
    } else if (opt.hint == access_hint::random) {
        cache = FILE_FLAG_RANDOM_ACCESS;
    }
    d.buffered_flags = base | cache;
    if (want_direct) {
        if (faulted(testing::fault_direct_open)) {
            d.reason = "the file system refused unbuffered I/O at open (simulated)";
        } else {
            d.h = CreateFileW(d.wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              base | FILE_FLAG_NO_BUFFERING, nullptr);
            if (d.h == INVALID_HANDLE_VALUE) {
                const DWORD e = GetLastError();
                if (e != ERROR_INVALID_PARAMETER && e != ERROR_NOT_SUPPORTED) {
                    throw os_error("cannot open " + path + ": " + win_error_text(e));
                }
                d.reason = "the file system refused unbuffered I/O at open (" + win_error_text(e) + ")";
            } else {
                d.direct = true;
                d.align  = win_sector_alignment(d.h);
            }
        }
    }
    if (d.h == INVALID_HANDLE_VALUE) {
        d.h = CreateFileW(d.wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, d.buffered_flags,
                          nullptr);
        if (d.h == INVALID_HANDLE_VALUE) {
            throw os_error("cannot open " + path + ": " + win_error_text(GetLastError()));
        }
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(d.h, &sz)) {
        throw os_error("cannot read the size of " + path + ": " + win_error_text(GetLastError()));
    }
    d.size = (uint64_t) sz.QuadPart;
#else
    d.hint = opt.hint;
    if (want_direct) {
#    if defined(O_DIRECT)
        if (faulted(testing::fault_direct_open)) {
            d.reason = "the file system refused direct I/O at open (simulated)";
        } else {
            bool not_regular = false;
            d.fd             = open_regular(path, O_DIRECT, not_regular);
            if (d.fd < 0) {
                const int e = errno;
                if (not_regular) {
                    throw os_error("cannot read " + path + ": it is not a regular file");
                }
                if (e != EINVAL && e != EOPNOTSUPP) {
                    throw os_error("cannot open " + path + ": " + std::strerror(e));
                }
                d.reason = std::string("the file system refused direct I/O at open (") + std::strerror(e) + ")";
            } else {
                size_t mem = 0;
                size_t off = 0;
                int    dio = -1;
#        if defined(__linux__)
                dio = dio_alignment(d.fd, mem, off);
#        endif
                if (dio == 0) {
                    // statx says this file cannot be read directly: drop O_DIRECT on the descriptor
                    const int fl = ::fcntl(d.fd, F_GETFL);
                    if (fl == -1 || ::fcntl(d.fd, F_SETFL, fl & ~O_DIRECT) != 0) {
                        ::close(d.fd);
                        d.fd = -1;
                    }
                    d.reason = "the file system does not support direct I/O for this file (statx)";
                } else {
                    d.direct = true;
                    d.align  = dio == 1 ? std::max<size_t>({mem, off, 512}) : 4096;
                }
            }
        }
#    else
        d.reason = "direct I/O is not available on this system";
#    endif
    }
    if (d.fd < 0) {
        bool not_regular = false;
        d.fd             = open_regular(path, 0, not_regular);
        if (d.fd < 0) {
            throw os_error(not_regular ? "cannot read " + path + ": it is not a regular file"
                                       : "cannot open " + path + ": " + std::strerror(errno));
        }
    }
    struct stat st;
    if (::fstat(d.fd, &st) != 0) {
        throw os_error("cannot read the size of " + path + ": " + std::strerror(errno));
    }
    d.size = (uint64_t) st.st_size;
    if (!d.direct.load()) {
        d.advise(d.fd);
    }
#endif
}

direct_file::~direct_file() = default;

uint64_t direct_file::size() const {
    return p_->size;
}
const std::string & direct_file::path() const {
    return p_->path;
}
bool direct_file::direct() const {
    return p_->direct.load(std::memory_order_acquire);
}
size_t direct_file::alignment() const {
    return direct() ? p_->align : 1;
}
std::string direct_file::fallback_reason() const {
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->reason;
}

void direct_file::window(uint64_t offset, size_t n, size_t align, uint64_t & win_offset, size_t & win_len) {
    if (align == 0) {
        align = 1;
    }
    win_offset = offset - offset % align;
    win_len    = (size_t) round_up(offset + n - win_offset, align);
}

size_t direct_file::read(void * dst, size_t n, uint64_t offset) {
    impl &    d   = *p_;
    uint8_t * out = static_cast<uint8_t *>(dst);
    // within the file as it was at open: nothing past it is asked of the system (an offset of 2^63 or more would be a
    // negative off_t, which the kernel refuses with the EINVAL that means "no direct I/O" elsewhere)
    if (n == 0 || offset >= d.size) {
        return 0;
    }
    if (n > d.size - offset) {
        n = (size_t) (d.size - offset);
    }
    if (!d.direct.load(std::memory_order_acquire)) {
        return d.buffered_read(out, n, offset);
    }
    const size_t a    = d.align;
    size_t       done = 0;
    // the aligned body straight into dst
    if (offset % a == 0 && reinterpret_cast<uintptr_t>(out) % a == 0 && n >= a) {
        const size_t  body = n - n % a;
        const int64_t r    = d.direct_read(out, body, offset, true);
        if (r < 0) {
            return d.buffered_read(out, n, offset);  // refused (the file fell back) or bad_memory (this read only)
        }
        done = (size_t) r;
        if (done < body) {
            return done;  // the end of the file
        }
    }
    // the rest through the bounce buffer, an aligned window at a time
    const size_t cap = std::max(a, bounce_bytes);
    while (done < n) {
        const uint64_t pos   = offset + done;
        const uint64_t start = pos - pos % a;
        const size_t   skip  = (size_t) (pos - start);
        const size_t   want  = (size_t) std::min<uint64_t>(round_up(skip + (n - done), a), cap);
        uint8_t *      b     = tl_bounce.get(cap, std::max(a, page_size()));
        if (!b) {
            throw os_error("cannot read " + d.path + ": no memory for a read buffer");
        }
        const int64_t r = d.direct_read(b, want, start, false);
        if (r < 0) {
            return done + d.buffered_read(out + done, n - done, pos);
        }
        if ((size_t) r <= skip) {
            break;  // the end of the file
        }
        const size_t got = std::min((size_t) r - skip, n - done);
        std::memcpy(out + done, b + skip, got);
        done += got;
        if ((size_t) r < want) {
            break;  // the end of the file
        }
    }
    return done;
}

// ---------------------------------------------------------------------------------------------------------------
// Host memory

size_t page_size() {
#if defined(_WIN32)
    static const size_t ps = [] {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return si.dwPageSize > 0 ? (size_t) si.dwPageSize : (size_t) 4096;
    }();
#else
    static const size_t ps = [] {
        const long p = ::sysconf(_SC_PAGESIZE);
        return p > 0 ? (size_t) p : (size_t) 4096;
    }();
#endif
    return ps;
}

host_buffer::host_buffer(size_t bytes, const host_alloc_options & opt) {
    if (bytes == 0) {
        return;
    }
    const size_t ps = page_size();
    if (bytes > std::numeric_limits<size_t>::max() - ps) {
        throw os_error("cannot allocate " + format_bytes(bytes) + " of host memory: too large");
    }
    const size_t len = (size_t) round_up(bytes, ps);
    if (opt.check_commit && bytes >= 64 * MiB) {
        const commit_verdict v = check_commit(bytes);
        if (!v.fits) {
            throw os_error(v.message);
        }
    }
    std::string notes;
    void *      p    = nullptr;
    int         node = -1;
#if defined(_WIN32)
    if (opt.numa_node >= 0) {
        ULONG highest = 0;
        if (faulted(testing::fault_numa)) {
            add_note(notes, "not placed on NUMA node " + std::to_string(opt.numa_node) + ": refused (simulated)");
        } else if (!GetNumaHighestNodeNumber(&highest) || (ULONG) opt.numa_node > highest) {
            // the node is only a preference to VirtualAllocExNuma, which may take a node that does not exist
            add_note(notes, "not placed on NUMA node " + std::to_string(opt.numa_node) + ": the highest node is " +
                                std::to_string((unsigned long) highest));
        } else {
            p = VirtualAllocExNuma(GetCurrentProcess(), nullptr, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE,
                                   (DWORD) opt.numa_node);
            if (p) {
                node = opt.numa_node;
            } else {
                add_note(notes, "not placed on NUMA node " + std::to_string(opt.numa_node) +
                                    ": VirtualAllocExNuma: " + win_error_text(GetLastError()));
            }
        }
    }
    if (!p) {
        p = VirtualAlloc(nullptr, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    }
    if (!p) {
        const DWORD e   = GetLastError();
        std::string msg = "cannot allocate " + format_bytes(bytes) + " of host memory: " + win_error_text(e);
        if (e == ERROR_COMMITMENT_LIMIT || e == ERROR_NOT_ENOUGH_MEMORY || e == ERROR_OUTOFMEMORY) {
            const commit_verdict v = check_commit(bytes, query_commit(), 0);
            if (!v.fits) {
                msg = v.message;
            }
        }
        throw os_error(msg);
    }
#else
    p = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        const int   e   = errno;
        std::string msg = "cannot allocate " + format_bytes(bytes) + " of host memory: " + std::strerror(e);
        if (e == ENOMEM) {
            const commit_verdict v = check_commit(bytes, query_commit(), 0);
            if (!v.fits) {
                msg = v.message;
            }
        }
        throw os_error(msg);
    }
#endif
    data_   = p;
    size_   = bytes;
    mapped_ = len;
    try {
#if !defined(_WIN32)
        if (opt.numa_node >= 0) {
            std::string why;
            if (faulted(testing::fault_numa)) {
                add_note(notes, "not placed on NUMA node " + std::to_string(opt.numa_node) + ": refused (simulated)");
#    if defined(__linux__)
            } else if (bind_to_node(p, len, opt.numa_node, why, opt.numa_bind_strict)) {
                node = opt.numa_node;
            } else {
                add_note(notes, "not placed on NUMA node " + std::to_string(opt.numa_node) + ": " + why);
#    else
            } else {
                add_note(notes, "not placed on NUMA node " + std::to_string(opt.numa_node) +
                                    ": no NUMA placement on this system");
#    endif
            }
        }
#    if defined(MADV_HUGEPAGE)
        if (opt.huge_pages && ::madvise(p, len, MADV_HUGEPAGE) != 0) {
            add_note(notes, std::string("no transparent huge pages: ") + std::strerror(errno));
        }
#    endif
#endif
        if (opt.lock) {
            if (faulted(testing::fault_lock)) {
                add_note(notes, "not page-locked: refused (simulated)");
            } else {
#if defined(_WIN32)
                std::string why;
                if (win_lock(p, len, why)) {
                    locked_ = true;
                } else {
                    add_note(notes, "not page-locked: " + why);
                }
#else
                if (::mlock(p, len) == 0) {
                    locked_ = true;
                } else {
                    const int e = errno;
#    if defined(__linux__)
                    add_note(notes, std::string("not page-locked: mlock: ") + std::strerror(e) + " (RLIMIT_MEMLOCK " +
                                        memlock_text() + ")");
#    else
                    add_note(notes, std::string("not page-locked: mlock: ") + std::strerror(e));
#    endif
                }
#endif
            }
        }
        if (opt.populate && !locked_) {
            volatile uint8_t * q = static_cast<volatile uint8_t *>(p);
            for (size_t i = 0; i < len; i += ps) {
                q[i] = 0;
            }
        }
        node_ = node;
        note_ = notes;
    } catch (...) {
        reset();
        throw;
    }
}

host_buffer::~host_buffer() {
    reset();
}

host_buffer::host_buffer(host_buffer && o) noexcept
    : data_(o.data_), size_(o.size_), mapped_(o.mapped_), locked_(o.locked_), node_(o.node_),
      note_(std::move(o.note_)) {
    o.data_   = nullptr;
    o.size_   = 0;
    o.mapped_ = 0;
    o.locked_ = false;
    o.node_   = -1;
    o.note_.clear();
}

host_buffer & host_buffer::operator=(host_buffer && o) noexcept {
    if (this != &o) {
        reset();
        data_     = o.data_;
        size_     = o.size_;
        mapped_   = o.mapped_;
        locked_   = o.locked_;
        node_     = o.node_;
        note_     = std::move(o.note_);
        o.data_   = nullptr;
        o.size_   = 0;
        o.mapped_ = 0;
        o.locked_ = false;
        o.node_   = -1;
        o.note_.clear();
    }
    return *this;
}

void host_buffer::reset() {
    if (data_) {
#if defined(_WIN32)
        if (locked_) {
            win_unlock(data_, mapped_);
        }
        VirtualFree(data_, 0, MEM_RELEASE);
#else
        ::munmap(data_, mapped_);  // unlocks too
#endif
    }
    data_   = nullptr;
    size_   = 0;
    mapped_ = 0;
    locked_ = false;
    node_   = -1;
    note_.clear();
}

host_buffer local_host_buffer(size_t bytes, host_alloc_options opt) {
    if (opt.numa_node < 0 && numa_nodes().size() > 1) {
        opt.numa_node = current_numa_node();  // -1 when unknown: the system's placement
    }
    return host_buffer(bytes, opt);
}

int numa_node_of_page(const void * p) {
    if (!p) {
        return -1;
    }
#if defined(_WIN32)
    struct ws_entry {  // PSAPI_WORKING_SET_EX_INFORMATION
        PVOID     VirtualAddress;
        ULONG_PTR attributes;  // Valid:1 ShareCount:3 Win32Protection:11 Shared:1 Node:6 ...
    } w;
    w.VirtualAddress = const_cast<void *>(p);
    w.attributes     = 0;
    typedef BOOL(WINAPI * query_fn)(HANDLE, PVOID, DWORD);
    static const query_fn query = kernel32_fn<query_fn>("K32QueryWorkingSetEx");
    if (!query || !query(GetCurrentProcess(), &w, (DWORD) sizeof w) || (w.attributes & 1) == 0) {
        return -1;
    }
    return (int) ((w.attributes >> 16) & 0x3F);
#elif defined(__linux__) && defined(SYS_get_mempolicy)
    int                 node  = -1;
    const unsigned long flags = 1UL | 2UL;  // MPOL_F_NODE | MPOL_F_ADDR: the node of the page at the address
    if (syscall(SYS_get_mempolicy, &node, nullptr, 0UL, const_cast<void *>(p), flags) != 0) {
        return -1;
    }
    return node;
#else
    return -1;
#endif
}

bool query_numa_node_mem(int node, numa_node_mem & out) {
    out = numa_node_mem{};
#if defined(__linux__)
    if (node < 0 || node >= 256) return false;
    char path[96];
    std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", node);
    std::string text;
    if (!read_text(path, text)) return false;
    uint64_t fr = 0, act = 0, inact = 0, mapped = 0;
    if (!meminfo_kb(text, "MemFree", fr)) return false;
    (void) meminfo_kb(text, "Active(file)", act);
    (void) meminfo_kb(text, "Inactive(file)", inact);
    (void) meminfo_kb(text, "Mapped", mapped);
    out.free_bytes = fr * KiB;
    const uint64_t file_tot = act + inact;
    out.file_bytes = (file_tot > mapped) ? ((file_tot - mapped) * KiB) : 0ull;
    return true;
#else
    (void) node;
    return false;
#endif
}

uint64_t make_numa_room(int node, uint64_t need_bytes, int threads) {
#if defined(__linux__) && defined(SYS_mbind)
    if (node < 0 || node >= 256 || need_bytes == 0u) return 0ull;
    constexpr uint64_t kSlack         = 1ull * GiB;
    constexpr uint64_t kLeast         = 256ull * MiB;
    constexpr uint64_t kStep          = 4ull * GiB;
    constexpr uint64_t kMinNodeMargin = 512ull * MiB;
    numa_node_mem m{};
    if (!query_numa_node_mem(node, m)) return 0ull;
    const uint64_t target = (need_bytes > UINT64_MAX - kSlack) ? UINT64_MAX : (need_bytes + kSlack);
    if (m.free_bytes >= target) return 0ull;
    const uint64_t take = std::min<uint64_t>(target - m.free_bytes, (m.file_bytes / 10u) * 9u);
    if (take < kLeast) return 0ull;
    const uint64_t free0 = m.free_bytes;
    const uint64_t want  = free0 + take;
    const size_t   ps    = page_size();
    const int      nt_cfg =
        threads > 0 ? threads : static_cast<int>(std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2u)));

    const size_t               bits = 8 * sizeof(unsigned long);
    std::vector<unsigned long> mask(static_cast<size_t>(node) / bits + 1u, 0UL);
    mask[static_cast<size_t>(node) / bits] |= 1UL << (static_cast<size_t>(node) % bits);
    const unsigned long maxnode   = static_cast<unsigned long>(mask.size() * bits + 1u);
    const int           mpol_bind = 2;

    std::vector<std::pair<void *, size_t>> held;
    uint64_t done = 0ull;
    while (done < want) {
        const uint64_t step = std::min<uint64_t>(kStep, want - done);
        if (!query_numa_node_mem(node, m) || m.free_bytes + (m.file_bytes / 10u) * 9u < step + kMinNodeMargin) break;
        void * p = ::mmap(nullptr, static_cast<size_t>(step), PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) break;
#    if defined(MADV_NOHUGEPAGE)
        (void) ::madvise(p, static_cast<size_t>(step), MADV_NOHUGEPAGE);
#    endif
        if (syscall(SYS_mbind, p, static_cast<unsigned long>(step), mpol_bind, mask.data(), maxnode, 0U) != 0) {
            ::munmap(p, static_cast<size_t>(step));
            break;
        }
        const uint64_t total_pages = step / ps;
        const int      nt = static_cast<int>(std::max<uint64_t>(1u, std::min<uint64_t>(static_cast<uint64_t>(nt_cfg), total_pages)));
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) {
            th.emplace_back([p, ps, total_pages, t, nt]() {
                volatile uint8_t * b = static_cast<volatile uint8_t *>(p);
                const uint64_t     a = (total_pages * static_cast<uint64_t>(t) / static_cast<uint64_t>(nt)) * ps;
                const uint64_t     e = (total_pages * static_cast<uint64_t>(t + 1) / static_cast<uint64_t>(nt)) * ps;
                for (uint64_t o = a; o < e; o += ps) b[o] = 1u;
            });
        }
        for (auto & t : th) t.join();
        held.emplace_back(p, static_cast<size_t>(step));
        done += step;
    }
    for (const auto & h : held) {
        ::munmap(h.first, h.second);
    }
    return (done > free0) ? (done - free0) : 0ull;
#else
    (void) node;
    (void) need_bytes;
    (void) threads;
    return 0ull;
#endif
}

void populate_fresh_pages(void * p, size_t bytes) {
#if defined(__linux__)
    if (!p || bytes == 0u) return;
    // MADV_POPULATE_WRITE == 23 (Linux 5.14+); fallback to page-stride touch on older kernels.
    if (::madvise(p, bytes, 23) == 0) return;
    const size_t       ps = page_size();
    volatile uint8_t * b  = static_cast<volatile uint8_t *>(p);
    for (size_t o = 0; o < bytes; o += ps) b[o] = 0u;
#else
    (void) p;
    (void) bytes;
#endif
}

void advise_dontneed_mapping(const void * p, size_t bytes) noexcept {
#if defined(__linux__)
    if (!p || bytes < 8192u) return;
    const size_t pg = page_size();
    if (pg == 0u) return;
    const uintptr_t start = reinterpret_cast<uintptr_t>(p);
    const uintptr_t end   = start + bytes;
    if (end < start) return;
    const uintptr_t p0    = (start + pg - 1u) & ~(pg - 1u);
    const uintptr_t p1    = end & ~(pg - 1u);
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void *>(p0), static_cast<size_t>(p1 - p0), MADV_DONTNEED);
    }
#else
    (void) p;
    (void) bytes;
#endif
}

commit_info query_commit() {
    commit_info c;
    c.ram_available_known = false;  // until the system reports it
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        c.known               = true;
        c.enforced            = true;
        c.windows             = true;
        c.limit               = ms.ullTotalPageFile;
        c.available           = ms.ullAvailPageFile;
        c.ram_total           = ms.ullTotalPhys;
        c.ram_available       = ms.ullAvailPhys;
        c.ram_available_known = true;
    }
#elif defined(__linux__)
    std::string mi;
    if (read_text("/proc/meminfo", mi)) {
        uint64_t kb = 0;
        if (meminfo_kb(mi, "MemTotal", kb)) {
            c.ram_total = kb * KiB;
        }
        if (meminfo_kb(mi, "MemAvailable", kb) || meminfo_kb(mi, "MemFree", kb)) {
            c.ram_available       = kb * KiB;  // 0 kB is an answer: the kernel is out of memory
            c.ram_available_known = true;
        }
        uint64_t lim  = 0;
        uint64_t used = 0;
        if (meminfo_kb(mi, "CommitLimit", lim) && meminfo_kb(mi, "Committed_AS", used)) {
            c.known     = true;
            c.limit     = lim * KiB;
            c.available = lim > used ? (lim - used) * KiB : 0;
        }
    }
    std::string oc;
    c.enforced = c.known && read_text("/proc/sys/vm/overcommit_memory", oc) && trim(oc) == "2";
#else
#    if defined(_SC_PHYS_PAGES)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    if (pages > 0) {
        c.ram_total = (uint64_t) pages * page_size();
    }
#    endif
#    if defined(_SC_AVPHYS_PAGES)
    const long avail = ::sysconf(_SC_AVPHYS_PAGES);
    if (avail >= 0) {
        c.ram_available       = (uint64_t) avail * page_size();
        c.ram_available_known = true;
    }
#    endif
#endif
    return c;
}

commit_verdict check_commit(uint64_t bytes, const commit_info & ci, uint64_t headroom) {
    commit_verdict v;
    if (!ci.known || !ci.enforced) {
        return v;
    }
    const uint64_t big  = std::numeric_limits<uint64_t>::max();
    const uint64_t need = bytes > big - headroom ? big : bytes + headroom;
    if (ci.available >= need) {
        return v;
    }
    v.fits      = false;
    v.shortfall = need - ci.available;
    const std::string kept = headroom ? ", " + format_bytes(headroom) + " kept free" : std::string();
    if (ci.windows) {
        const uint64_t pf_now = ci.limit > ci.ram_total ? ci.limit - ci.ram_total : 0;
        // saturated: a request near 2^64 must not wrap into a small page file
        const bool     huge   = v.shortfall > big - pf_now || pf_now + v.shortfall > big - (GiB - 1);
        v.pagefile_hint       = huge ? 0 : round_up(pf_now + v.shortfall, GiB);
        v.message = "cannot allocate " + format_bytes(bytes) + " of host memory: Windows' commit limit has " +
                    format_bytes(ci.available) + " left of " + format_bytes(ci.limit) + " (RAM " +
                    format_bytes(ci.ram_total) + " + page file " + format_bytes(pf_now) + kept + "); ";
        if (huge || (ci.ram_total > 0 && ci.ram_total <= big / 3 && v.pagefile_hint > 3 * ci.ram_total)) {
            // past the largest page file Windows manages by itself (3 times RAM): no page file is the answer, and none
            // is suggested (INFO pagefile_hint_gb goes out only when it is not 0)
            v.pagefile_hint = 0;
            v.message += "lower the RAM caps";
        } else {
            v.message += "a page file of " + std::to_string(v.pagefile_hint / GiB) + " GB (" +
                         std::to_string(v.pagefile_hint / MiB) +
                         " MB in System > About > Advanced system settings > Performance > Advanced > Virtual "
                         "memory) makes room, or lower the RAM caps";
        }
    } else {
        v.message = "cannot allocate " + format_bytes(bytes) +
                    " of host memory: the kernel's commit limit (vm.overcommit_memory=2) has " +
                    format_bytes(ci.available) + " left of " + format_bytes(ci.limit) +
                    (headroom ? " (" + format_bytes(headroom) + " kept free)" : std::string()) +
                    "; add swap, raise vm.overcommit_ratio, or lower the RAM caps";
    }
    return v;
}

commit_verdict check_commit(uint64_t bytes) {
    return check_commit(bytes, query_commit());
}

memory_info query_memory() {
    memory_info m;
    m.commit              = query_commit();
    m.ram_total           = m.commit.ram_total;
    m.ram_available       = m.commit.ram_available;
    m.ram_available_known = m.commit.ram_available_known;
    m.wsl                 = wsl_version();
#if defined(_WIN32)
    m.lock_limit = std::numeric_limits<uint64_t>::max();
#else
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        m.lock_limit = rl.rlim_cur == RLIM_INFINITY ? std::numeric_limits<uint64_t>::max() : (uint64_t) rl.rlim_cur;
    }
#    if defined(__linux__)
    if (has_cap_ipc_lock()) {
        m.lock_limit = std::numeric_limits<uint64_t>::max();
    }
    cgroup_memory(m.cgroup_limit, m.cgroup_used);
#    endif
#endif
    return m;
}

uint64_t usable_ram(const memory_info & m) {
    uint64_t v = m.ram_available_known ? m.ram_available : m.ram_total;
    if (m.cgroup_limit > 0) {
        v = std::min(v, m.cgroup_limit > m.cgroup_used ? m.cgroup_limit - m.cgroup_used : 0);
    }
    return v;
}

pin_budget pin_budget_for(const memory_info & m, bool honor_wsl_cap) {
    pin_budget b;
    if (m.ram_total == 0) {
        b.why = "the RAM size is unknown: nothing pinned";
        return b;
    }
    const uint64_t total    = m.cgroup_limit > 0 ? std::min(m.ram_total, m.cgroup_limit) : m.ram_total;
    const uint64_t headroom = std::max<uint64_t>(4 * GiB, total / 8);
    const uint64_t avail    = usable_ram(m);
    const uint64_t system   = m.ram_available_known ? m.ram_available : m.ram_total;  // before the cgroup's limit
    uint64_t       v        = avail > headroom ? avail - headroom : 0;
    b.why = "RAM available " + format_bytes(avail) +
            (m.ram_available_known ? std::string() : std::string(" (the system reports no free figure: all of it)")) +
            (m.cgroup_limit > 0 && avail < system
                 ? " (memory cgroup limit " + format_bytes(m.cgroup_limit) + ", " + format_bytes(m.cgroup_used) +
                       " used)"
                 : std::string()) +
            " less " + format_bytes(headroom) + " for the system";
    if (m.commit.known && m.commit.enforced) {
        const uint64_t room =
            m.commit.available > default_commit_headroom ? m.commit.available - default_commit_headroom : 0;
        if (room < v) {
            v = room;
            b.why += "; the commit limit leaves " + format_bytes(room);
        }
    }
    if (honor_wsl_cap && m.wsl == 2 && v > wsl_pin_cap) {
        v = wsl_pin_cap;
        b.why += "; WSL2: at most " + format_bytes(wsl_pin_cap) + ", the WSL GPU driver pins about 1 GB in all";
    }
    b.bytes = v - v % MiB;
    return b;
}

pin_budget ram_tier_budget_for(const memory_info & m, bool honor_wsl_cap) {
    // Allow pageable RAM tier overflow beyond host pinning caps (e.g. Windows VirtualLock ~90 GiB limit)
    // while keeping the same OS headroom and enforced commit-limit guard.
    pin_budget b = pin_budget_for(m, false);
    if (honor_wsl_cap && m.wsl == 2) {
        // Under WSL2 keep the full usable RAM minus headroom available for pageable overflow beyond wsl_pin_cap.
        b.why += "; pageable RAM overflow enabled beyond pin cap";
    }
    return b;
}

pin_budget query_pin_budget() {
    return pin_budget_for(query_memory());
}

// ---------------------------------------------------------------------------------------------------------------
// CPUs, affinity, NUMA

int cpu_count_online() {
#if defined(_WIN32)
    const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n > 0) {
        return (int) n;
    }
#elif defined(_SC_NPROCESSORS_ONLN)
    const long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) {
        return (int) n;
    }
#endif
    const unsigned h = std::thread::hardware_concurrency();
    return h > 0 ? (int) h : 1;
}

uint64_t l1d_cache_bytes() {
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (!info.empty() && GetLogicalProcessorInformation(info.data(), &len)) {
        for (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION & e : info) {
            if (e.Relationship == RelationCache && e.Cache.Level == 1 && e.Cache.Type == CacheData && e.Cache.Size > 0) {
                return (uint64_t) e.Cache.Size;
            }
        }
    }
    return 0;
#else
#    if defined(_SC_LEVEL1_DCACHE_SIZE)
    const long n = ::sysconf(_SC_LEVEL1_DCACHE_SIZE);
    if (n > 0) {
        return (uint64_t) n;
    }
#    endif
#    if defined(__linux__)
    // (sysconf knows no cache sizes on some C libraries and CPUs: the kernel's own list, the data or unified level 1)
    for (int i = 0; i < 4; ++i) {
        const std::string dir = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(i) + "/";
        std::string       level, type, size;
        std::FILE *       f = nullptr;
        char              b[64];
        const auto        read = [&](const char * name, std::string & out) {
            f = std::fopen((dir + name).c_str(), "r");
            if (f == nullptr) {
                return false;
            }
            out = std::fgets(b, sizeof b, f) != nullptr ? std::string(b) : std::string();
            std::fclose(f);
            while (!out.empty() && std::isspace((unsigned char) out.back())) {
                out.pop_back();
            }
            return !out.empty();
        };
        if (!read("level", level) || !read("type", type) || !read("size", size)) {
            continue;
        }
        if (level == "1" && (type == "Data" || type == "Unified")) {
            char *             end = nullptr;
            unsigned long long v   = std::strtoull(size.c_str(), &end, 10);
            if (end != nullptr && (*end == 'K' || *end == 'k')) {
                v <<= 10;
            } else if (end != nullptr && (*end == 'M' || *end == 'm')) {
                v <<= 20;
            }
            if (v > 0) {
                return (uint64_t) v;
            }
        }
    }
#    endif
    return 0;
#endif
}

int cpu_count() {
#if defined(_WIN32)
    if (GetActiveProcessorGroupCount() <= 1) {
        DWORD_PTR pm = 0;
        DWORD_PTR sm = 0;
        if (GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) && pm != 0) {
            return (int) std::bitset<64>((unsigned long long) pm).count();
        }
    }
    return cpu_count_online();
#elif defined(__linux__)
    cpu_list l;
    if (thread_affinity(l) && !l.empty()) {
        return (int) l.size();
    }
    return cpu_count_online();
#else
    return cpu_count_online();
#endif
}

double cpu_quota() {
#if defined(__linux__)
    double      best = 0.0;
    std::string cg;
    if (read_text("/proc/self/cgroup", cg)) {
        // cgroup v2: "0::<path>"; the limit of the group and of every parent counts
        size_t pos = 0;
        while (pos < cg.size()) {
            size_t eol = cg.find('\n', pos);
            if (eol == std::string::npos) {
                eol = cg.size();
            }
            const std::string line = cg.substr(pos, eol - pos);
            pos                    = eol + 1;
            if (line.compare(0, 3, "0::") != 0) {
                continue;
            }
            const std::string root = "/sys/fs/cgroup";
            std::string       dir  = root + trim(line.substr(3));
            while (dir.size() > 1 && dir.back() == '/') {
                dir.pop_back();
            }
            for (;;) {
                const double q = cgroup2_quota(dir);
                if (q > 0.0 && (best == 0.0 || q < best)) {
                    best = q;
                }
                if (dir.size() <= root.size()) {
                    break;
                }
                dir = dir.substr(0, dir.rfind('/'));
            }
        }
    }
    if (best == 0.0) {
        // cgroup v1
        const char * dirs[] = {"/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"};
        for (const char * d : dirs) {
            std::string q;
            std::string p;
            if (read_text(std::string(d) + "/cpu.cfs_quota_us", q) &&
                read_text(std::string(d) + "/cpu.cfs_period_us", p)) {
                const double qv = std::strtod(trim(q).c_str(), nullptr);
                const double pv = std::strtod(trim(p).c_str(), nullptr);
                if (qv > 0.0 && pv > 0.0) {
                    best = qv / pv;
                    break;
                }
            }
        }
    }
    return best;
#else
    return 0.0;
#endif
}

int current_cpu() {
#if defined(_WIN32)
    PROCESSOR_NUMBER pn;
    GetCurrentProcessorNumberEx(&pn);
    return global_cpu(pn.Group, (int) pn.Number);
#elif defined(__linux__)
    const int c = ::sched_getcpu();
    return c >= 0 ? c : -1;
#else
    return -1;
#endif
}

int current_numa_node() {
#if defined(_WIN32)
    PROCESSOR_NUMBER pn;
    GetCurrentProcessorNumberEx(&pn);
    USHORT node = 0;
    return GetNumaProcessorNodeEx(&pn, &node) && node != 0xFFFF ? (int) node : -1;
#elif defined(__linux__) && defined(SYS_getcpu)
    unsigned cpu  = 0;
    unsigned node = 0;
    if (syscall(SYS_getcpu, &cpu, &node, nullptr) != 0) {
        return -1;
    }
    return (int) node;
#else
    return -1;
#endif
}

std::vector<cpu_list> processor_groups() {
    std::vector<cpu_list> out;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationGroup, nullptr, &len);
    if (len > 0 && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        std::vector<uint64_t> raw(len / sizeof(uint64_t) + 1);  // 8-byte aligned storage
        auto * info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(raw.data());
        if (GetLogicalProcessorInformationEx(RelationGroup, info, &len) && info->Relationship == RelationGroup) {
            const GROUP_RELATIONSHIP & gr = info->Group;
            for (WORD g = 0; g < gr.ActiveGroupCount; ++g) {
                cpu_list c;
                add_mask_cpus(g, gr.GroupInfo[g].ActiveProcessorMask, c);
                if (!c.empty()) {
                    out.push_back(c);
                }
            }
        }
    }
#endif
    if (out.empty()) {
        cpu_list all;
#if defined(__linux__)
        std::string t;
        if (read_text("/sys/devices/system/cpu/online", t)) {
            parse_cpu_list(t, all);
        }
#endif
        if (all.empty()) {
            for (int c = 0; c < cpu_count_online(); ++c) {
                all.push_back(c);
            }
        }
        out.push_back(all);
    }
    return out;
}

bool thread_affinity(cpu_list & out) {
    out.clear();
#if defined(_WIN32)
    GROUP_AFFINITY ga;
    std::memset(&ga, 0, sizeof ga);
    if (!GetThreadGroupAffinity(GetCurrentThread(), &ga)) {
        return false;
    }
    add_mask_cpus(ga.Group, ga.Mask, out);
    std::sort(out.begin(), out.end());
    return !out.empty();
#elif defined(__linux__)
    for (int ncpu = 1024; ncpu <= (1 << 22); ncpu *= 2) {
        cpu_set_t * s = CPU_ALLOC(ncpu);
        if (!s) {
            return false;
        }
        const size_t sz = CPU_ALLOC_SIZE(ncpu);
        CPU_ZERO_S(sz, s);
        if (::sched_getaffinity(0, sz, s) == 0) {
            for (int c = 0; c < ncpu; ++c) {
                if (CPU_ISSET_S(c, sz, s)) {
                    out.push_back(c);
                }
            }
            CPU_FREE(s);
            return !out.empty();
        }
        const int e = errno;
        CPU_FREE(s);
        if (e != EINVAL) {
            return false;
        }
    }
    return false;
#else
    return false;
#endif
}

bool set_thread_affinity(const cpu_list & cpus, std::string * why) {
    if (cpus.empty()) {
        if (why) {
            *why = "no CPU given";
        }
        return false;
    }
#if defined(_WIN32)
    const group_pick pick = pick_group(groups(), cpus);
    if (!pick.ok) {
        if (why) {
            *why = pick.why;
        }
        return false;
    }
    GROUP_AFFINITY ga;
    GROUP_AFFINITY prev;
    std::memset(&ga, 0, sizeof ga);
    std::memset(&prev, 0, sizeof prev);
    ga.Group = (WORD) pick.group;
    ga.Mask  = (KAFFINITY) pick.mask;
    if (!SetThreadGroupAffinity(GetCurrentThread(), &ga, &prev)) {
        if (why) {
            *why = "SetThreadGroupAffinity: " + win_error_text(GetLastError());
        }
        return false;
    }
    // what Windows applied: processors that are not active (a group sized for more than it holds) would be left out
    GROUP_AFFINITY now;
    std::memset(&now, 0, sizeof now);
    if (GetThreadGroupAffinity(GetCurrentThread(), &now) && (now.Group != ga.Group || now.Mask != ga.Mask)) {
        cpu_list missing;
        add_mask_cpus(ga.Group, now.Group == ga.Group ? ga.Mask & ~now.Mask : ga.Mask, missing);
        SetThreadGroupAffinity(GetCurrentThread(), &prev, nullptr);
        if (why) {
            *why = "CPUs " + format_cpu_list(missing) + " are not available to this thread";
        }
        return false;
    }
    if (why) {
        *why = pick.why;
    }
    return true;
#elif defined(__linux__)
    cpu_list want = cpus;
    std::sort(want.begin(), want.end());
    want.erase(std::unique(want.begin(), want.end()), want.end());
    if (want.front() < 0 || want.back() >= (1 << 22)) {
        if (why) {
            *why = "a CPU number is out of range";
        }
        return false;
    }
    cpu_list   before;
    const bool had = thread_affinity(before);
    if (!linux_set_affinity(want, why)) {
        return false;
    }
    // the kernel leaves out, without a word, the CPUs that are offline or outside the process's cpuset (only a list
    // with none left is refused): read back what it applied
    cpu_list now;
    if (thread_affinity(now) && now != want) {
        cpu_list missing;
        std::set_difference(want.begin(), want.end(), now.begin(), now.end(), std::back_inserter(missing));
        if (had) {
            linux_set_affinity(before, nullptr);
        }
        if (why) {
            *why = "CPUs " + format_cpu_list(missing) +
                   " are not available to this thread (offline, or outside the process's cpuset)";
        }
        return false;
    }
    if (why) {
        why->clear();
    }
    return true;
#else
    if (why) {
        *why = "thread affinity is not available on this system";
    }
    return false;
#endif
}

affinity_guard::affinity_guard() {
    ok_ = thread_affinity(saved_);
}

affinity_guard::~affinity_guard() {
    cpu_list now;
    if (ok_ && (!thread_affinity(now) || now != saved_)) {
        // (unchanged: nothing to do, and on Windows 11 a thread that runs in every group keeps doing so)
        set_thread_affinity(saved_);
    }
}

bool parse_cpu_list(const std::string & text, cpu_list & out) {
    out.clear();
    const std::string s = trim(text);
    size_t            i = 0;
    const auto        number = [&](long & v) -> bool {
        if (i >= s.size() || !std::isdigit((unsigned char) s[i])) {
            return false;
        }
        v = 0;
        while (i < s.size() && std::isdigit((unsigned char) s[i])) {
            v = v * 10 + (s[i] - '0');
            if (v >= (1L << 22)) {
                return false;
            }
            ++i;
        }
        return true;
    };
    while (i < s.size()) {
        long a = 0;
        long b = 0;
        if (!number(a)) {
            out.clear();
            return false;
        }
        b = a;
        if (i < s.size() && s[i] == '-') {
            ++i;
            if (!number(b) || b < a) {
                out.clear();
                return false;
            }
        }
        for (long c = a; c <= b; ++c) {
            out.push_back((int) c);
        }
        if (i < s.size()) {
            if (s[i] != ',' || i + 1 >= s.size()) {
                out.clear();
                return false;
            }
            ++i;
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return true;
}

std::string format_cpu_list(const cpu_list & cpus) {
    cpu_list c = cpus;
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    std::string s;
    for (size_t i = 0; i < c.size();) {
        size_t j = i;
        while (j + 1 < c.size() && c[j + 1] == c[j] + 1) {
            ++j;
        }
        if (!s.empty()) {
            s += ",";
        }
        s += std::to_string(c[i]);
        if (j > i) {
            s += "-" + std::to_string(c[j]);
        }
        i = j + 1;
    }
    return s;
}

group_layout make_group_layout(const std::vector<int> & counts) {
    group_layout l;
    int          acc = 0;
    for (const int c : counts) {
        const int n = std::min(std::max(c, 0), 64);
        l.base.push_back(acc);
        l.count.push_back(n);
        acc += n;
    }
    return l;
}

int group_cpu(const group_layout & l, uint16_t group, int number) {
    if ((size_t) group >= l.base.size() || (size_t) group >= l.count.size() || number < 0 ||
        number >= l.count[group]) {
        return -1;
    }
    return l.base[group] + number;
}

bool split_group_cpu(const group_layout & l, int cpu, uint16_t & group, int & number) {
    const size_t n = std::min(std::min(l.base.size(), l.count.size()), (size_t) 0x10000);
    for (size_t i = 0; i < n; ++i) {
        if (cpu >= l.base[i] && cpu - l.base[i] < l.count[i]) {
            group  = (uint16_t) i;
            number = cpu - l.base[i];
            return true;
        }
    }
    return false;
}

void group_mask_cpus(const group_layout & l, uint16_t group, uint64_t mask, cpu_list & out) {
    for (int b = 0; b < 64; ++b) {
        if (((mask >> b) & 1u) != 0) {
            const int c = group_cpu(l, group, b);
            if (c >= 0) {
                out.push_back(c);
            }
        }
    }
}

group_pick pick_group(const group_layout & l, const cpu_list & cpus) {
    group_pick p;
    if (cpus.empty()) {
        p.why = "no CPU given";
        return p;
    }
    const size_t          ng = std::min(std::min(l.base.size(), l.count.size()), (size_t) 0x10000);
    std::vector<uint64_t> masks(ng, 0);
    std::vector<int>      counts(ng, 0);
    for (const int c : cpus) {
        uint16_t g = 0;
        int      n = 0;
        if (!split_group_cpu(l, c, g, n)) {
            p.why = "CPU " + std::to_string(c) + " does not exist";
            return p;
        }
        const uint64_t bit = uint64_t(1) << n;
        if ((masks[g] & bit) == 0) {
            masks[g] |= bit;
            ++counts[g];
        }
    }
    size_t best = 0;
    int    all  = 0;
    for (size_t i = 0; i < ng; ++i) {
        p.groups += counts[i] > 0 ? 1 : 0;
        all += counts[i];
        if (counts[i] > counts[best]) {
            best = i;
        }
    }
    p.ok    = true;
    p.group = (uint16_t) best;
    p.mask  = masks[best];
    p.used  = counts[best];
    if (p.groups > 1) {
        p.why = "the CPUs span " + std::to_string(p.groups) + " processor groups and a thread runs in one: group " +
                std::to_string(best) + "'s " + std::to_string(p.used) + " were used, " + std::to_string(all - p.used) +
                " left out";
    }
    return p;
}

std::vector<numa_node> numa_nodes() {
    std::vector<numa_node> out;
#if defined(_WIN32)
    ULONG highest = 0;
    if (GetNumaHighestNodeNumber(&highest)) {
        typedef BOOL(WINAPI * mask2_fn)(USHORT, PGROUP_AFFINITY, USHORT, PUSHORT);
        static const mask2_fn mask2 = kernel32_fn<mask2_fn>("GetNumaNodeProcessorMask2");
        for (ULONG node = 0; node <= highest && node < 0xFFFF; ++node) {
            numa_node n;
            n.id = (int) node;
            std::vector<GROUP_AFFINITY> gas;
            if (mask2) {
                USHORT         need = 0;
                GROUP_AFFINITY one;
                std::memset(&one, 0, sizeof one);
                if (mask2((USHORT) node, &one, 1, &need)) {
                    gas.push_back(one);
                } else if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && need > 0) {
                    gas.resize(need);
                    if (mask2((USHORT) node, gas.data(), need, &need)) {
                        gas.resize(need);
                    } else {
                        gas.clear();
                    }
                }
            }
            if (gas.empty()) {
                GROUP_AFFINITY ga;
                std::memset(&ga, 0, sizeof ga);
                if (GetNumaNodeProcessorMaskEx((USHORT) node, &ga)) {
                    gas.push_back(ga);
                }
            }
            for (const GROUP_AFFINITY & ga : gas) {
                add_mask_cpus(ga.Group, ga.Mask, n.cpus);
            }
            std::sort(n.cpus.begin(), n.cpus.end());
            n.cpus.erase(std::unique(n.cpus.begin(), n.cpus.end()), n.cpus.end());
            ULONGLONG avail = 0;
            if (GetNumaAvailableMemoryNodeEx((USHORT) node, &avail)) {
                n.mem_free = (uint64_t) avail;
            }
            if (!n.cpus.empty() || n.mem_free > 0) {
                out.push_back(n);
            }
        }
    }
#elif defined(__linux__)
    const std::string base = "/sys/devices/system/node";
    std::string       online;
    cpu_list          ids;
    if (!read_text(base + "/online", online) || !parse_cpu_list(online, ids) || ids.empty()) {
        ids.clear();
        if (DIR * d = ::opendir(base.c_str())) {
            while (const struct dirent * e = ::readdir(d)) {
                const char * nm = e->d_name;
                if (std::strncmp(nm, "node", 4) == 0 && std::isdigit((unsigned char) nm[4])) {
                    ids.push_back(std::atoi(nm + 4));
                }
            }
            ::closedir(d);
            std::sort(ids.begin(), ids.end());
        }
    }
    for (const int id : ids) {
        numa_node n;
        n.id                  = id;
        const std::string dir = base + "/node" + std::to_string(id);
        std::string       t;
        if (read_text(dir + "/cpulist", t)) {
            parse_cpu_list(t, n.cpus);
        }
        if (read_text(dir + "/meminfo", t)) {
            uint64_t kb = 0;
            if (meminfo_kb(t, "MemTotal", kb)) {
                n.mem_total = kb * KiB;
            }
            if (meminfo_kb(t, "MemFree", kb)) {
                n.mem_free = kb * KiB;
            }
        }
        out.push_back(n);
    }
#endif
    if (out.empty()) {
        numa_node n;
        n.id = 0;
#if defined(__linux__)
        std::string t;
        if (read_text("/sys/devices/system/cpu/online", t)) {
            parse_cpu_list(t, n.cpus);
        }
#endif
        if (n.cpus.empty()) {
            for (int c = 0; c < cpu_count_online(); ++c) {
                n.cpus.push_back(c);
            }
        }
        const commit_info ci = query_commit();
        n.mem_total          = ci.ram_total;
        n.mem_free           = ci.ram_available;
        out.push_back(n);
    }
    return out;
}

int numa_node_of_cpu(int cpu) {
    for (const numa_node & n : numa_nodes()) {
        if (std::binary_search(n.cpus.begin(), n.cpus.end(), cpu)) {
            return n.id;
        }
    }
    return -1;
}

// ---------------------------------------------------------------------------------------------------------------
// stdio

bool stdio_binary() {
#if defined(_WIN32)
    bool ok = true;
    if (_setmode(_fileno(stdin), _O_BINARY) == -1) {
        ok = false;
    }
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) {
        ok = false;
    }
    if (_setmode(_fileno(stderr), _O_BINARY) == -1) {
        ok = false;
    }
    return ok;
#else
    return true;
#endif
}

void stdio_line_buffered() {
    std::setvbuf(stderr, nullptr, _IONBF, 0);
#if defined(_WIN32)
    std::setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
#else
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
#endif
}

bool stdio_for_protocol() {
    const bool ok = stdio_binary();
    stdio_line_buffered();
#if !defined(_WIN32) && defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    return ok;
}

bool write_line(std::FILE * f, const std::string & line) {
    if (!f) {
        return false;
    }
    bool ok = line.empty() || std::fwrite(line.data(), 1, line.size(), f) == line.size();
    if (ok && (line.empty() || line.back() != '\n')) {
        ok = std::fputc('\n', f) != EOF;
    }
    const bool flushed = std::fflush(f) == 0;
    return ok && flushed;
}

// ---------------------------------------------------------------------------------------------------------------
// WSL

int wsl_version_from(const std::string & osrelease, const std::string & proc_version) {
    std::string       r = lower(trim(osrelease));
    const std::string v = lower(proc_version);
    if (r.empty()) {
        // "Linux version <release> ...": the release is the third word
        const size_t a = v.find("linux version ");
        if (a != std::string::npos) {
            const size_t b = a + 14;
            const size_t e = v.find(' ', b);
            r              = v.substr(b, e == std::string::npos ? std::string::npos : e - b);
        }
    }
    if (r.find("microsoft") == std::string::npos && v.find("microsoft") == std::string::npos) {
        return 0;
    }
    if (r.find("microsoft-standard") != std::string::npos || r.find("wsl2") != std::string::npos ||
        v.find("microsoft-standard") != std::string::npos || v.find("wsl2") != std::string::npos) {
        return 2;
    }
    const std::string wsl1 = "-microsoft";
    if (r.size() >= wsl1.size() && r.compare(r.size() - wsl1.size(), wsl1.size(), wsl1) == 0) {
        return 1;
    }
    return 2;
}

int wsl_version() {
#if defined(__linux__)
    static const int v = [] {
        std::string r;
        std::string p;
        read_text("/proc/sys/kernel/osrelease", r);
        read_text("/proc/version", p);
        return wsl_version_from(r, p);
    }();
    return v;
#else
    return 0;
#endif
}

std::string wsl_drive_warning_for(const std::string & abs_path, int wsl) {
    if (wsl == 0) {
        return std::string();
    }
    if (abs_path.size() >= 6 && abs_path.compare(0, 5, "/mnt/") == 0 &&
        std::isalpha((unsigned char) abs_path[5]) && (abs_path.size() == 6 || abs_path[6] == '/')) {
        const std::string drive = abs_path.substr(0, 6);
        return "warning: the model is on a Windows drive (" + abs_path + "): WSL reads " + drive +
               " through drvfs at about 0.6 GB/s; copy it to WSL's own disk (for example ~/models) to load it at "
               "full speed";
    }
    return std::string();
}

std::string wsl_drive_warning(const std::string & model_path) {
    const int w = wsl_version();
    if (w == 0) {
        return std::string();
    }
    std::string abs;
    if (!absolute_path(model_path, abs)) {
        abs = model_path;
    }
    const std::string s = wsl_drive_warning_for(abs, w);
    if (!s.empty()) {
        return s;
    }
#if defined(__linux__)
    struct statfs fs;
    if (::statfs(abs.c_str(), &fs) == 0 && (unsigned long) fs.f_type == 0x01021997UL) {  // V9FS_MAGIC
        return "warning: the model is on a 9p file system (" + abs +
               "), which is how WSL mounts Windows drives (about 0.6 GB/s); copy it to WSL's own disk (for example "
               "~/models) to load it at full speed";
    }
#endif
    return std::string();
}

// ---------------------------------------------------------------------------------------------------------------
// gpu_wait

namespace {
// gpu_wait between two polls, after the spin: sleep ns (> 0) or yield
void idle_between_polls(int64_t ns) {
    if (ns > 0) {
#if defined(_WIN32)
        if (win_short_sleep(ns)) {
            return;
        }
#else
        std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
        return;
#endif
    }
    std::this_thread::yield();
}
}  // namespace

wait_status gpu_wait(const std::function<bool()> & ready, const std::function<bool()> & query,
                     const gpu_wait_options & opt, gpu_wait_stats * stats) {
    const auto now = [&opt]() -> int64_t {
        if (opt.clock_ns) {
            return opt.clock_ns();
        }
        return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const int64_t  every = opt.query_every_ns > 0 ? opt.query_every_ns : 1000000;
    const int64_t  due   = std::max<int64_t>(every / 2, 1);
    // a sleep takes at most half of the time left before the next query is due
    const int64_t  nap   = opt.sleep_ns > 0 ? std::min(opt.sleep_ns, std::max<int64_t>(due / 2, 1)) : 0;
    gpu_wait_stats st;
    const int64_t  t0       = now();
    int64_t        last_q   = t0;
    wait_status    res      = wait_status::ready;
    bool           failed   = false;
    int64_t        nap_from = -1;     // the clock before the last nap; -1 when the last pass did not nap
    int            overran  = 0;      // of the first four naps, those that lasted a quarter of the bound longer
    bool           coarse   = false;  // the timer cannot nap within the bound
    if (query) {
        ++st.queries;
        if (!query()) {
            res    = wait_status::query_failed;
            failed = true;
        }
    }
    while (!failed) {
        ++st.polls;
        if (ready()) {
            break;
        }
        const int64_t t = now();
        if (nap_from >= 0 && st.naps <= 4) {
            // (measured with the query and the poll around the nap)
            overran += t - nap_from > nap + every / 4 ? 1 : 0;
            coarse = st.naps == 4 && overran >= 3;
        }
        nap_from = -1;
        if (opt.timeout_ns > 0 && t - t0 >= opt.timeout_ns) {
            res = wait_status::timed_out;
            break;
        }
        if (query && t - last_q >= due) {
            st.max_query_gap_ns = std::max(st.max_query_gap_ns, t - last_q);
            last_q              = t;
            ++st.queries;
            if (!query()) {
                res = wait_status::query_failed;
                break;
            }
        }
        if (t - t0 < opt.spin_ns) {
            cpu_pause();
        } else if (nap > 0 && !(query && coarse)) {
            // a nap lasts what the system's timer can do: when three of the first four lasted more than a quarter of
            // the bound longer than asked, the timer is too coarse for it (Wine's wakes about 1 ms later, now and
            // then sooner; a preempted nap now and then is no sign), and the wait yields instead
            ++st.naps;
            nap_from = t;
            if (opt.sleeper) {
                opt.sleeper(nap);
            } else {
                idle_between_polls(nap);
            }
        } else {
            idle_between_polls(0);
        }
    }
    const int64_t t1 = now();
    if (query) {
        st.max_query_gap_ns = std::max(st.max_query_gap_ns, t1 - last_q);
    }
    st.waited_ns = t1 - t0;
    if (stats) {
        *stats = st;
    }
    return res;
}

// ---------------------------------------------------------------------------------------------------------------
// Reports

std::string format_bytes(uint64_t bytes) {
    char buf[64];
    if (bytes >= (uint64_t(1) << 40)) {
        std::snprintf(buf, sizeof buf, "%.1f TiB", (double) bytes / (double) (uint64_t(1) << 40));
    } else if (bytes >= GiB) {
        std::snprintf(buf, sizeof buf, "%.1f GiB", (double) bytes / (double) GiB);
    } else if (bytes >= MiB) {
        std::snprintf(buf, sizeof buf, "%.0f MiB", (double) bytes / (double) MiB);
    } else if (bytes >= KiB) {
        std::snprintf(buf, sizeof buf, "%.0f KiB", (double) bytes / (double) KiB);
    } else {
        std::snprintf(buf, sizeof buf, "%u B", (unsigned) bytes);
    }
    return buf;
}

std::string describe_system() {
    std::string os_name;
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetNativeSystemInfo(&si);
    const WORD arch = si.wProcessorArchitecture;
    os_name         = std::string("Windows ") + (arch == 9 ? "x86_64" : arch == 12 ? "arm64" : arch == 0 ? "x86" : "?");
#else
    struct utsname u;
    if (::uname(&u) == 0) {
        os_name = std::string(u.sysname) + " " + u.release + " " + u.machine;
    } else {
        os_name = "POSIX";
    }
#endif
    const int w = wsl_version();
    if (w != 0) {
        os_name += w == 2 ? " (WSL2)" : " (WSL1)";
    }
    const std::vector<numa_node> nodes = numa_nodes();
    const memory_info            m     = query_memory();
    const pin_budget             pb    = pin_budget_for(m);
    std::string s = "os: " + os_name + ", " + std::to_string(cpu_count_online()) + " CPUs (" +
                    std::to_string(cpu_count()) + " usable";
    const double q = cpu_quota();
    if (q > 0.0) {
        char buf[48];
        std::snprintf(buf, sizeof buf, ", cgroup quota %.1f", q);
        s += buf;
    }
    s += "), " + std::to_string(nodes.size()) + (nodes.size() == 1 ? " NUMA node" : " NUMA nodes");
    s += ", RAM " + format_bytes(m.ram_total) + " (" +
         (m.ram_available_known ? format_bytes(m.ram_available) : std::string("unknown")) + " available)";
    if (m.cgroup_limit > 0) {
        s += ", memory cgroup " + format_bytes(m.cgroup_used) + " used of " + format_bytes(m.cgroup_limit);
    }
    if (m.commit.known && m.commit.enforced) {
        s += ", commit " + format_bytes(m.commit.available) + " free of " + format_bytes(m.commit.limit);
    }
    s += ", pin budget " + format_bytes(pb.bytes);
    return s;
}

}  // namespace os
}  // namespace q4
