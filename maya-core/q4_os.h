// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// The engine's operating-system layer (plan 2.5). Everything the engine asks of the operating system goes through
// here, so the rest of maya-core stays portable C++. Written fresh from the platform documentation: POSIX, the
// Linux man pages and sysfs ABI, and Win32.
//
//   text and paths  UTF-8 everywhere. On Windows every path goes through a wide-char API (UTF-16), and utf8_args()
//                   gives the command line in UTF-8 (main()'s argv is in the ANSI code page there).
//   files           whole-file read-only mappings with access hints; direct (unbuffered) reads that fall back to the
//                   page cache when the file system refuses them; file size.
//   host memory     page-aligned buffers, optionally page-locked and placed on a NUMA node, each with a fallback (the
//                   GPU backends register them with their own runtime later); the commit-limit check before large
//                   allocations (Windows, and Linux in strict overcommit); RAM within a container's memory cgroup;
//                   the pinned-memory budget.
//   CPUs            counts, thread affinity (more than 64 CPUs on Windows: processor groups), NUMA nodes and their
//                   CPUs, the calling thread's node (for NUMA-local buffers).
//   stdio           binary mode and per-line flushing for the serve protocol.
//   WSL2            detection, the warning for a model on a Windows drive (/mnt/<x>, drvfs), the WSL pinned budget.
//   gpu_wait()      a host wait on GPU-written memory that calls the runtime's stream query at least every 1 ms:
//                   HIP on Windows holds kernel launches until the host calls into the runtime, so a plain spin hangs.
//
// Errors: what can only fail for a reason the user must see (a file that cannot be opened or read, memory that cannot
// be had) throws q4::os::os_error with a message that names the path or the size and the system's reason. Queries
// return false or a neutral value. Every fallback says what it did (note(), fallback_reason()).
//
// C++17. Builds with GCC, Clang, MSVC, MinGW-w64, ROCm clang and icx/icpx; this header includes no system header.
// Linux and Windows are the supported systems; another POSIX system builds, with what it lacks reported as absent.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4 {
namespace os {

struct os_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------------------------------------------------------
// Text and paths

// Strict UTF-8 <-> UTF-16. An invalid sequence (an overlong form, a surrogate code point, a value above U+10FFFF, a
// truncated sequence) or an unpaired surrogate makes the conversion fail (false, out cleared): nothing is replaced
// silently. Portable code, used by every Windows path and string conversion, so the Linux tests cover it.
bool utf8_to_utf16(const std::string & in, std::u16string & out);
bool utf16_to_utf8(const std::u16string & in, std::string & out);

// Splits a Windows command line as the Microsoft C runtime does for argv: arguments are separated by spaces and tabs;
// "..." groups (and "" inside quotes is one literal quote); 2n backslashes before a quote give n backslashes and the
// quote delimits, 2n+1 give n backslashes and a literal quote; other backslashes are literal. The first argument (the
// program) only knows quotes. Used by utf8_args() on Windows; exposed for the tests.
std::vector<std::u16string> split_command_line(const std::u16string & cmdline);

// The program's arguments in UTF-8: on Windows read again with GetCommandLineW and split_command_line (argv as given
// when that split does not give argc arguments, or is not valid UTF-16); elsewhere argv as given.
std::vector<std::string> utf8_args(int argc, char ** argv);

// An environment variable as UTF-8 (Windows: GetEnvironmentVariableW). false when it is not set.
bool env_get(const std::string & name, std::string & value);

// fopen with a UTF-8 path (Windows: _wfopen). nullptr on failure, with errno set as by fopen.
std::FILE * fopen_utf8(const std::string & path, const char * mode);
// Deletes a file (UTF-8 path). false when it could not.
bool remove_file(const std::string & path);
// Size in bytes of a regular file. false (and why, when asked) when it is missing, not a regular file or unreadable.
// A symbolic link (on Windows also a junction or another reparse point) counts as its target, as POSIX stat() has it:
// a model in a Hugging Face cache snapshot is a link into blobs/.
bool file_size(const std::string & path, uint64_t & size, std::string * why = nullptr);
bool file_exists(const std::string & path);  // any kind of file; a link whose target is missing does not exist
// The absolute form of a path: POSIX realpath (symlinks resolved; a missing file gets the current directory in front),
// Windows GetFullPathNameW. false when it cannot be formed.
bool absolute_path(const std::string & path, std::string & out);
// The system's directory for temporary files, without a trailing separator: TMPDIR or /tmp; Windows GetTempPathW.
std::string temp_dir();
// The running program's own file (Linux /proc/self/exe, Windows GetModuleFileNameW); "" when the system cannot tell.
std::string executable_path();

// ---------------------------------------------------------------------------------------------------------------
// Files

enum class access_hint { normal, sequential, random, willneed, dontneed };

// A whole file mapped read-only. Both handles are closed once the view exists; the view keeps the file open.
class mapped_file {
  public:
    // Throws os_error naming the path and the system's reason, also for what is not a regular file (a FIFO or a
    // device is refused, never waited on: POSIX opens it with O_NONBLOCK). An empty file opens with data() == nullptr
    // and size() == 0 (neither system maps zero bytes). hint applies to the whole file (advise); on Windows random and
    // sequential choose the cache mode of the open instead.
    explicit mapped_file(const std::string & path, access_hint hint = access_hint::normal);
    ~mapped_file();

    mapped_file(const mapped_file &)             = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    const uint8_t *     data() const;
    uint64_t            size() const;
    const std::string & path() const;

    // A hint for the bytes [offset, offset + len) of the file, clamped to it (len 0: to the end); the range is widened
    // to whole pages. Never changes the data. POSIX: madvise. Windows: willneed is PrefetchVirtualMemory (Windows 8
    // and later), dontneed takes the pages out of the working set (VirtualUnlock on unlocked pages); sequential, random
    // and normal only exist when the file is opened there. Returns false when the system has no such hint or refused.
    bool advise(uint64_t offset, uint64_t len, access_hint hint) const;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

struct direct_options {
    bool        direct = true;                     // bypass the page cache (O_DIRECT / FILE_FLAG_NO_BUFFERING)
    access_hint hint   = access_hint::sequential;  // the buffered path's read-ahead hint (posix_fadvise, Windows
                                                   // FILE_FLAG_SEQUENTIAL_SCAN / FILE_FLAG_RANDOM_ACCESS)
};

// A file read with explicit offsets, bypassing the page cache when the file system allows it. When it refuses (at open,
// in statx's direct-I/O alignment on Linux, or at an aligned read with EINVAL, EOPNOTSUPP or EIO / Windows
// ERROR_INVALID_PARAMETER or ERROR_NOT_SUPPORTED), or a direct read comes back short before the end of the file (a
// network file system), the file is read through the page cache from then on: direct() turns false and
// fallback_reason() says why. When the destination memory cannot take a direct read (EFAULT / ERROR_NOACCESS or
// ERROR_INVALID_USER_BUFFER: memory a driver mapped, for one), that one read goes through the page cache and the file
// stays direct; a destination that cannot be written at all still fails, with os_error. A host_buffer is page-aligned,
// so it takes copy-free direct reads.
class direct_file {
  public:
    // Throws os_error when the file cannot be opened at all, or is not a regular file (a FIFO or a device is refused,
    // never waited on).
    explicit direct_file(const std::string & path, const direct_options & opt = direct_options());
    ~direct_file();

    direct_file(const direct_file &)             = delete;
    direct_file & operator=(const direct_file &) = delete;

    uint64_t            size() const;       // at open
    const std::string & path() const;
    bool                direct() const;     // reads bypass the page cache now
    size_t              alignment() const;  // what direct reads need of the offset, the length and the buffer; 1 when
                                            // buffered
    std::string         fallback_reason() const;  // "" unless a direct open was turned into a buffered one

    // Reads [offset, offset + n) into dst and returns the bytes read: n, or fewer only at the end of the file as size()
    // has it (an offset at or past it reads nothing and changes nothing). Any dst, offset and n: what is not aligned
    // goes through a small per-thread bounce buffer. With direct() and an aligned dst and offset, the whole multiple of
    // alignment() is read straight into dst (no copy): see window(). Safe from several threads at once. Throws
    // os_error on a read error.
    size_t read(void * dst, size_t n, uint64_t offset);

    // The aligned window holding [offset, offset + n): reading win_len bytes at win_offset into an aligned buffer is
    // a copy-free direct read, and the wanted bytes start at buffer + (offset - win_offset).
    static void window(uint64_t offset, size_t n, size_t align, uint64_t & win_offset, size_t & win_len);

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// ---------------------------------------------------------------------------------------------------------------
// Host memory

size_t page_size();

struct host_alloc_options {
    bool lock         = false;  // page-lock it (mlock / VirtualLock, which on Windows first grows the working set);
                                // refused: the buffer stays pageable, locked() is false and note() says why
    int  numa_node    = -1;     // place the pages on this NUMA node (Linux mbind MPOL_PREFERRED before the first
                                // touch, Windows VirtualAllocExNuma); refused: the system's placement, numa_node() -1.
                                // local_host_buffer() picks the calling thread's node.
    bool huge_pages   = false;  // Linux: transparent huge pages (madvise MADV_HUGEPAGE); ignored elsewhere
    bool populate     = false;  // write every page now, so the memory exists before it is used (a locked buffer
                                // is always resident)
    bool check_commit = true;   // from 64 MiB on: refuse with check_commit()'s message when the commit limit
                                // (Windows; Linux with vm.overcommit_memory=2) would not hold the buffer
    bool numa_bind_strict = false;  // Linux: try mbind(MPOL_BIND) first with safe fallback to MPOL_PREFERRED
};

struct numa_node_mem {
    uint64_t free_bytes = 0;  // Node MemFree
    uint64_t file_bytes = 0;  // Reclaimable clean file cache: max(0, Active(file) + Inactive(file) - Mapped)
};

// Linux: reads /sys/devices/system/node/node<N>/meminfo; returns false elsewhere or if unavailable.
bool query_numa_node_mem(int node, numa_node_mem & out);

// Linux: proactively releases clean file cache on `node` in bounded safe MPOL_BIND steps so
// upcoming NUMA-local anonymous allocations land strictly on `node` on 2 MB THP without spilling
// across sockets or fragmenting. Returns file-cache bytes released (0 elsewhere or if not needed).
uint64_t make_numa_room(int node, uint64_t need_bytes, int threads = 0);

// Linux: first-touches a fresh anonymous mapping now (MADV_POPULATE_WRITE if supported, else
// page-stride zero write) while per-node free room is clean. No-op elsewhere.
void populate_fresh_pages(void * p, size_t bytes);

// Linux: drops process page-table mappings (madvise MADV_DONTNEED) on the page-aligned interior
// of [p, p + bytes) without evicting clean file pages from the OS page cache (no posix_fadvise).
// Reduces RssFile / Mapped so make_numa_room can reclaim clean cache when needed while leaving
// uncopied file ranges warm in OS page cache. No-op on other OSes.
void advise_dontneed_mapping(const void * p, size_t bytes) noexcept;

// Page-aligned anonymous memory (mmap / VirtualAlloc), zero-filled. Movable, not copyable.
class host_buffer {
  public:
    host_buffer() = default;
    // Throws os_error when not even pageable memory can be had; the message gives the commit numbers when the
    // commit limit is the cause. bytes == 0 gives an empty buffer.
    explicit host_buffer(size_t bytes, const host_alloc_options & opt = host_alloc_options());
    ~host_buffer();

    host_buffer(host_buffer && o) noexcept;
    host_buffer & operator=(host_buffer && o) noexcept;
    host_buffer(const host_buffer &)             = delete;
    host_buffer & operator=(const host_buffer &) = delete;

    void *              data() const { return data_; }
    size_t              size() const { return size_; }  // as asked; the mapping is whole pages
    bool                locked() const { return locked_; }
    int                 numa_node() const { return node_; }  // the node the pages were bound to, -1 when not bound
    const std::string & note() const { return note_; }       // the fallbacks taken, "" when none
    void                reset();                             // frees it now

  private:
    void *      data_   = nullptr;
    size_t      size_   = 0;
    size_t      mapped_ = 0;
    bool        locked_ = false;
    int         node_   = -1;
    std::string note_;
};

// The NUMA-local allocation: a host_buffer on the node of the calling thread (opt.numa_node = current_numa_node())
// when the machine has more than one node and opt names none; otherwise host_buffer(bytes, opt) as it is. For a
// worker pinned to its CPUs (set_thread_affinity) that fills and reads the buffer itself.
host_buffer local_host_buffer(size_t bytes, host_alloc_options opt = host_alloc_options());

// The node of the page that holds p: Linux get_mempolicy (which faults the page in first when it is not resident),
// Windows QueryWorkingSetEx (-1 when the page is not resident); -1 when unknown.
int numa_node_of_page(const void * p);

// The system's commit limit: what may be allocated in all, RAM plus page file (Windows) or by the kernel's rule.
struct commit_info {
    bool     known         = false;  // the system reported it
    bool     enforced      = false;  // an allocation past `available` fails: always on Windows; on Linux only with
                                     // vm.overcommit_memory=2 (strict)
    bool     windows       = false;  // the numbers are Windows' (the messages then speak of the page file)
    uint64_t limit         = 0;      // Windows ullTotalPageFile (RAM + page files); Linux CommitLimit
    uint64_t available     = 0;      // Windows ullAvailPageFile; Linux CommitLimit - Committed_AS
    uint64_t ram_total     = 0;      // physical memory
    uint64_t ram_available = 0;      // Windows ullAvailPhys; Linux MemAvailable (MemFree on kernels without it)
    bool     ram_available_known = true;  // ram_available is what the system reported, 0 included (memory pressure);
                                          // false when it reported nothing, and RAM tiers then go by ram_total. The
                                          // queries set it; a struct filled by hand is taken as given
};
commit_info query_commit();

struct commit_verdict {
    bool        fits          = true;
    uint64_t    shortfall     = 0;  // bytes missing, the headroom included
    uint64_t    pagefile_hint = 0;  // Windows: a page file size (whole GiB) with which it fits, for INFO
                                    // pagefile_hint_gb; 0 when no page file helps: past 3 times RAM, the most Windows
                                    // manages itself (the message then says to lower the RAM caps), and on Linux
    std::string message;            // one line for the user when it does not fit
};
constexpr uint64_t default_commit_headroom = uint64_t(1) << 30;  // left for the rest of the process and the system
// Would `bytes` more fit under the commit limit, keeping `headroom` free? Fits whenever the limit is unknown or not
// enforced.
commit_verdict check_commit(uint64_t bytes, const commit_info & ci, uint64_t headroom = default_commit_headroom);
commit_verdict check_commit(uint64_t bytes);  // with query_commit()

struct memory_info {
    uint64_t    ram_total     = 0;
    uint64_t    ram_available = 0;  // Linux MemAvailable (MemFree on kernels without it); Windows ullAvailPhys
    bool        ram_available_known = true;  // as commit_info's: false only when the system reported nothing
    uint64_t    lock_limit    = 0;  // what this process may page-lock with mlock: RLIMIT_MEMLOCK, UINT64_MAX when
                                    // unlimited (or with CAP_IPC_LOCK, and on Windows, where the working set grows)
    int         wsl           = 0;  // wsl_version()
    // Linux memory cgroup (a container's or a service's memory limit): past it the kernel kills the process instead of
    // failing an allocation. Of the process's group and its parents, the one with the least room: its limit (v2
    // memory.max, v1 memory.limit_in_bytes) and what it holds now less its inactive page cache, which the kernel takes
    // back first (v2 memory.current - inactive_file, v1 memory.usage_in_bytes - total_inactive_file). 0: no limit.
    uint64_t    cgroup_limit  = 0;
    uint64_t    cgroup_used   = 0;
    commit_info commit;
};
memory_info query_memory();

// RAM the process can still take: ram_available (ram_total when the system reported no available figure), within the
// memory cgroup's room when it has a limit. What RAM tiers are sized from.
uint64_t usable_ram(const memory_info & m);

// The most page-locked (pinned) host memory the engine should hold: usable_ram() less a headroom for the system
// (4 GiB or an eighth of RAM, the larger; RAM here is the cgroup limit when that is smaller), within the commit
// limit's room when it is enforced; under WSL2 at most 896 MiB, because the WSL GPU driver pins only about 1 GB in
// all (128 MiB stay for the GPU runtime's own staging buffers; plan 2.5; WSL itself gets half the host's RAM by
// default, which ram_total already shows). GPU runtimes pin through their driver, so RLIMIT_MEMLOCK does not bound
// this budget (it bounds host_buffer's own mlock). A user cap (--pin-ram-gib) applies on top of it.
struct pin_budget {
    uint64_t    bytes = 0;
    std::string why;  // how it was sized, for the log
};
constexpr uint64_t wsl_pin_cap = uint64_t(896) << 20;
pin_budget         pin_budget_for(const memory_info & m, bool honor_wsl_cap = true);
pin_budget         ram_tier_budget_for(const memory_info & m, bool honor_wsl_cap = true);
pin_budget         query_pin_budget();  // pin_budget_for(query_memory())

// ---------------------------------------------------------------------------------------------------------------
// CPUs, affinity, NUMA
//
// A CPU is one logical processor, numbered as the system numbers them: Linux's CPU ids; on Windows processor n of
// group g is base(g) + n, where base(g) adds up the maximum processor counts of the groups before g.

using cpu_list = std::vector<int>;  // sorted, no duplicates

int    cpu_count();         // logical CPUs to size a thread pool by; at least 1. Linux: the calling thread's
                            // affinity (a new thread takes it from the one that made it, so from main() it is the
                            // process's). Windows: the process's affinity mask, or every active processor of every
                            // group when the machine has more than one processor group
int    cpu_count_online();  // logical CPUs online in the machine; at least 1
uint64_t l1d_cache_bytes(); // a core's level-1 data cache as the system reports it, in bytes; 0 when it does not say
double cpu_quota();         // Linux cgroup CPU limit in CPUs (cpu.max, or cfs quota / period); 0 when none or unknown
int    current_cpu();       // the CPU the calling thread runs on now; -1 when unknown
int    current_numa_node(); // the NUMA node of that CPU (Linux getcpu, Windows GetNumaProcessorNodeEx); -1 when unknown

// Windows runs a thread on the CPUs of one processor group (at most 64), and before Windows 11 every thread of a
// process stays in the group it started in. A pool that should use every CPU of a larger machine gives each worker the
// CPUs of one group (set_thread_affinity). One entry per group with active CPUs (GetLogicalProcessorInformationEx);
// elsewhere one entry holding every CPU online.
std::vector<cpu_list> processor_groups();

// The processor-group arithmetic behind the Windows calls (thread_affinity, set_thread_affinity, processor_groups,
// numa_nodes, current_cpu). Portable code, so that the tests check it everywhere on made-up layouts: a test machine
// with more than 64 CPUs is rare.
struct group_layout {
    std::vector<int> base;   // per group: the CPU number of its processor 0 (the counts of the groups before it)
    std::vector<int> count;  // per group: how many processors it can hold (GetMaximumProcessorCount), 0 to 64
};
// The layout of groups with these processor counts (each clamped to 0..64).
group_layout make_group_layout(const std::vector<int> & counts);
// The CPU of processor `number` of `group`: base + number; -1 when the layout has no such processor.
int group_cpu(const group_layout & l, uint16_t group, int number);
// The group and number of a CPU; false when no group holds it.
bool split_group_cpu(const group_layout & l, int cpu, uint16_t & group, int & number);
// Appends the CPUs of a group's 64-bit affinity mask (bits past the group's count are ignored).
void group_mask_cpus(const group_layout & l, uint16_t group, uint64_t mask, cpu_list & out);
// What a thread can be pinned to for cpus: the group that holds most of them (the lowest one on a tie), and its mask.
struct group_pick {
    bool        ok     = false;  // false when cpus is empty or names a CPU the layout does not have (why says which)
    uint16_t    group  = 0;
    uint64_t    mask   = 0;
    int         used   = 0;      // the CPUs of cpus in that group
    int         groups = 0;      // the groups cpus spans
    std::string why;             // the refusal, or, when cpus spans groups, which were left out
};
group_pick pick_group(const group_layout & l, const cpu_list & cpus);

// The calling thread's affinity. false when the system cannot tell. Windows: the CPUs of the thread's primary group
// (Windows 11 lets a thread that was never pinned run in every group; this reports its primary group only).
bool thread_affinity(cpu_list & out);
// Pins the calling thread to cpus. true: the thread runs on exactly those CPUs, except that on Windows, where a thread
// runs in one processor group, a list that spans groups is cut to the group that holds most of them (pick_group; why
// says so). false (and why) when the system refused, or when it would leave out some of the CPUs (offline, outside the
// process's cpuset, not active): the affinity is then as it was.
bool set_thread_affinity(const cpu_list & cpus, std::string * why = nullptr);

// Saves the calling thread's affinity and puts it back when it goes out of scope (on the same thread), unless it is
// unchanged then. On Windows only the primary group is saved: a thread that Windows 11 let run in every group, and that
// was pinned in the guard's scope, comes back in its primary group alone. A pool on a machine with more than one
// processor group pins each worker to one group (processor_groups()) instead of relying on the guard.
class affinity_guard {
  public:
    affinity_guard();
    ~affinity_guard();
    affinity_guard(const affinity_guard &)             = delete;
    affinity_guard & operator=(const affinity_guard &) = delete;
    bool saved() const { return ok_; }

  private:
    cpu_list saved_;
    bool     ok_ = false;
};

struct numa_node {
    int      id = 0;         // the system's node number
    cpu_list cpus;           // every CPU of the node (also those outside this process's affinity); may be empty
    uint64_t mem_total = 0;  // bytes; 0 when unknown (Windows reports only the free memory)
    uint64_t mem_free  = 0;  // bytes; 0 when unknown
};
// Never empty: a machine without NUMA, or a system that hides it, gives one node 0 holding every online CPU.
// Linux /sys/devices/system/node; Windows GetNumaNodeProcessorMask2 (when present) or GetNumaNodeProcessorMaskEx.
std::vector<numa_node> numa_nodes();
int                    numa_node_of_cpu(int cpu);  // -1 when unknown

// The Linux CPU-list format ("0-3,8,10-11"), as sysfs writes it. parse: false on a malformed list; "" is empty.
bool        parse_cpu_list(const std::string & text, cpu_list & out);
std::string format_cpu_list(const cpu_list & cpus);

// ---------------------------------------------------------------------------------------------------------------
// stdio for the serve protocol (docs/maya-core/PROTOCOL.md: lines end in \n, stdout flushed after every line, stderr
// unbuffered)

// Windows: stdin, stdout and stderr in binary mode (_setmode _O_BINARY): no \r\n translation, and a 0x1A byte is not
// the end of the input. Elsewhere a no-op. false when a stream could not be switched (it is not open).
bool stdio_binary();
// stderr unbuffered; stdout line-buffered on POSIX. The Windows C runtime has no line buffering (_IOLBF means full
// buffering there), so stdout is fully buffered there and every line must be flushed by its writer (write_line, or
// the serve loop's flush). Call before the first read or write of either stream.
void stdio_line_buffered();
// stdio_binary() + stdio_line_buffered(), and on POSIX SIGPIPE ignored, so a write to a server that is gone fails
// (EPIPE) instead of killing the engine. Call first thing in main(). Returns stdio_binary()'s result.
bool stdio_for_protocol();
// Writes line plus '\n' (unless it already ends with one) and flushes. false when the write or the flush failed.
bool write_line(std::FILE * f, const std::string & line);

// ---------------------------------------------------------------------------------------------------------------
// WSL

// 0: not WSL (or not Linux); 1: WSL1; 2: WSL2. From /proc/sys/kernel/osrelease and /proc/version (read once).
int wsl_version();
// The rule, from the two strings: "microsoft" anywhere (any case) is WSL; WSL1's release ends in "-Microsoft";
// "microsoft-standard" or "WSL2" is WSL2, and so is any other kernel that names Microsoft.
int wsl_version_from(const std::string & osrelease, const std::string & proc_version);
// One warning line when the model file lies on a Windows drive under WSL: /mnt/<letter>/... (drvfs, read at about
// 0.6 GB/s), or any other path on a 9p/drvfs file system; "" otherwise. The path is made absolute (symlinks
// resolved) first.
std::string wsl_drive_warning(const std::string & model_path);
// The path rule alone (abs_path as given; wsl as wsl_version()).
std::string wsl_drive_warning_for(const std::string & abs_path, int wsl);

// ---------------------------------------------------------------------------------------------------------------
// Waiting on GPU-written memory (plan 2.5)

enum class wait_status { ready, timed_out, query_failed };

struct gpu_wait_options {
    int64_t query_every_ns = 1000000;  // the longest time between two query() calls (plan 2.5: at most 1 ms). The
                                       // wait queries once half of it has passed, so the gap stays under it as long
                                       // as one poll takes less than the other half.
    int64_t timeout_ns     = 0;        // give up after this long (0: no limit)
    int64_t spin_ns        = 50000;    // poll with a CPU pause this long first
    int64_t sleep_ns       = 0;        // then, between polls: 0 yields the CPU (the thread stays runnable and polls
                                       // again as soon as it gets a CPU back); above 0 sleeps this long, at most a
                                       // quarter of query_every_ns (Linux nanosleep; Windows a high-resolution
                                       // waitable timer, Windows 10 1803 and later, else a yield: a plain Sleep lasts
                                       // a timer tick, 15.6 ms by default). Sleeping costs about that much latency
                                       // when the flag comes, but while other threads keep every CPU busy (CPU-lane
                                       // workers) a sleeper is woken ahead of them, where a yielder waits its turn
                                       // for milliseconds: about 100 us is the choice then. A nap lasts what the
                                       // system's timer can do: when three of the first four lasted more than a
                                       // quarter of query_every_ns longer than asked (Wine's timer: about 1 ms), the
                                       // wait yields instead (stats.naps counts the naps).
    std::function<int64_t()> clock_ns;  // the clock in nanoseconds; empty: std::chrono::steady_clock (tests pass a
                                        // fake one)
    std::function<void(int64_t)> sleeper;  // a nap of that many nanoseconds; empty: the system's timer (tests pass
                                           // one that moves their fake clock on)
};

struct gpu_wait_stats {
    int64_t polls            = 0;  // ready() calls
    int64_t queries          = 0;  // query() calls
    int64_t max_query_gap_ns = 0;  // the longest time between two query() calls, and from the last one to the end
    int64_t waited_ns        = 0;
    int64_t naps             = 0;  // sleeps between polls (opt.sleep_ns)
};

// Waits until ready() returns true. ready() reads the GPU-written memory (a flag, a counter in mapped host memory).
// query() is the runtime's stream query, called once before the first poll (on HIP for Windows that releases the
// launches it holds) and then at least every opt.query_every_ns: it returns true while the runtime answers
// success or not-ready (hipStreamQuery / cudaStreamQuery), false on a real error, which ends the wait with
// query_failed. An empty query() is never called. The bound holds while the waiting thread runs: no wait can query
// while the scheduler keeps its thread off every CPU, so the engine leaves the waiting thread a core (or raises its
// priority) rather than giving every core to CPU-lane workers, and sleeps between polls (opt.sleep_ns) when it
// does not.
wait_status gpu_wait(const std::function<bool()> & ready, const std::function<bool()> & query,
                     const gpu_wait_options & opt = gpu_wait_options(), gpu_wait_stats * stats = nullptr);

// ---------------------------------------------------------------------------------------------------------------
// The system in one line for the log: OS, CPUs, NUMA nodes, RAM, WSL, the pin budget.
std::string describe_system();

// "1.5 GiB", "896 MiB", "12 KiB", "100 B"
std::string format_bytes(uint64_t bytes);

// ---------------------------------------------------------------------------------------------------------------
// Fault injection for the tests: while a bit is set, that operation takes its fallback path as if the system refused.
namespace testing {
enum fault : unsigned {
    fault_direct_open   = 1u << 0,  // direct_file: the direct open refused (EINVAL)
    fault_direct_read   = 1u << 1,  // direct_file: a direct read refused (EINVAL), at the first read
    fault_lock          = 1u << 2,  // host_buffer: mlock / VirtualLock refused
    fault_numa          = 1u << 3,  // host_buffer: NUMA placement refused
    fault_direct_short  = 1u << 4,  // direct_file: a direct read returns half of what it asked before the end
    fault_direct_memory = 1u << 5,  // direct_file: a direct read into the caller's memory refused (EFAULT), as for
                                    // memory a driver mapped
};
void     set_faults(unsigned mask);
unsigned faults();
}  // namespace testing

}  // namespace os
}  // namespace q4
