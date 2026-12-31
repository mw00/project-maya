#pragma once
// The GLM engine on Intel GPUs, Linux: the RAM tier's pages held, for the card and the processor lane alike.
//
// maya's RAM tier is page-locked host memory: the card's kernels copy experts out of it and the processor's lane reads
// them in place, by one address on both sides.  This route takes the runtime's host allocation for it (cudaHostAlloc).
// On a card under the xe driver that is a buffer object of system memory, and every such object of a process is the
// driver's shrinker's to back up whenever the kernel reclaims for a large-page allocation - any program's.  From then
// on a fault on the tier waits for the card job holding the object, and the lane, which must fault every page of every
// expert, reads 34 to 254 us a fault instead of 1.5.  Measured: an Arc Pro B60, GLM Maya-XS, the tier pinned
// (MAYA_GLM_INTEL_PLAIN_RAM=0, 2026-12-18), one answer of nine at 4.3 tokens/s against 12.2, its lane 183 ms a token
// against 32; the port on the same card, two of nine starts at 3.7 to 8.5 s a token.  No process can ask the driver
// for an object it may not take, and plain memory is no answer where a kernel reads the tier: its pages move toward the
// card once the card has read them, and the processor reading while the card first takes a page costs the card its job.
// So the tier's memory is made here of what nothing takes away: the pages of a memory file, made present in huge pages,
// exported by the kernel's exporter (/dev/udmabuf, which holds them: they are never swapped), imported into the runtime
// as host memory - which binds the held buffer at the processor's address, as it binds its own - and mapped over the
// runtime's mapping from the file, so that the processor reads cached huge pages.  The card reaches them at the address
// it had before, as fast as before (the port: the processor 66 to 67 GB/s alone, 52 while the card reads; the card
// 6.43 s an 8 GB round against the object's 6.44).
// An import may not be larger than the card's largest allocation: a held tier is pinned in pieces no larger than
// held_piece_mb() says.  Where any of it is missing - not Linux, no exporter for this account, a runtime that binds
// something else - the allocation is the runtime's own, as before, and the engine says so once.
// MAYA_GLM_INTEL_HELD=0 turns it off.  (tools/intel_src_pass.py, LINE_PATCH: the tier's piece; maya_glm_sycl.h:
// tier_alloc, tier_free.  tests/sycl_held_memory.cpp.)
// A piece comes whole in huge pages or the load asks for it.  A small page the export holds is the kernel's background
// compactor's to take in each of its runs while no block is free.  Measured on a 62 GB host (2026-12-22): with the last
// 5.1 GB of one part's tier in small pages, those pages were taken in each of the compactor's runs and that part's half
// of a prompt was held for 2.5 to 5.9 s after each, its helper program idle for want of the lead's rows; with the other
// part's tier whole, no page of it was taken and its half was never held; with the tier whole in both, no page was
// taken and nothing was held.  So: the file of a piece is a whole number of 2 MiB, mapped at a boundary of one; what the
// write left small - a page that found no free block of 2 MiB - is asked for by MADV_COLLAPSE before the export holds it,
// and the pages read so far are given back before each piece is written (posix_fadvise DONTNEED on the files held open
// for reading only) and again where the first pass of the ask is refused.  Those steps are not enough on their own, and
// the size of the tier is why: a host's free memory is not all in blocks.  Measured on the 62 GB host (2026-12-22, the
// tier as the engine sized it, 46 GB): 51 GB free and 41 GiB of them in blocks at the burst; the ask alone left 3.7 GiB
// small, the ask and the give-back together 2.3 to 3.5 GiB, and a tail of any of those sizes held the half (one to five
// holds in 336 calls).  So the whole of a tier is the blocks the host has free, less 2 GiB (held_budget), and with a
// tier that need not be larger (gdtr29, the engine `ff456a6290f1`): a budget of 46.20 GB held to 37.38 GB, the host
// having 39.4 GiB in free blocks; both tiers whole in four pieces, no page taken in 374 passes, and no call of 336 held.
// A smaller tier is a cost where a model's experts do not fit without what it gives back.  Measured on the same host
// (2026-12-22, Maya-L, the budget held to the blocks alone): 45.88 GB came to 36.59 GB - 843 experts fewer in the tier,
// read from the disk 4.3 to 6.8 times a token at 46 ms: decode 2.6 tokens/s against 5.9 to 9.3 with every expert in
// memory, a 2K prompt 61 against 123 tokens/s.  Maya-M, whose experts all fit in the VRAM pools, the MI50s' caches and
// the smaller tier, lost nothing by it.  So held_budget() sizes the tier by what it must hold, the experts outside the
// VRAM pools less what the helpers' cards hold free (read from amdgpu's sysfs: the helpers are programs of their own,
// made after the tier): the whole of the blocks where they fit in it (Maya-M: 39.48 GB of a budget of 46.10, gdtr31),
// the budget where even that is less than they are, and what they are where that lies between (Maya-L: 43.01 of
// 46.11, fitoff-a) - the whole of what the blocks give first, the rest in small pages, the tail.  What they are is an
// estimate, and it comes short: their bytes are counted by the tier's own slot sizes and the helpers' are not (a
// helper's experts run larger than a slot: 2,799 in 31.25 GiB on an MI50, 11.97 MB against a Maya-L slot's 11.13), so
// Maya-L's tier holds 3,873 slots for the 4,076 a full one held, and the experts it leaves out are read from the disk
// 0.01 to 0.05 times a token - against a tail of 255 extents of 2 MiB, half a GiB, where a full tier's ran to GiBs - and
// a decode of 7.8 to 8.7 tokens/s with the setting off, the full tier's runs' 5.9 to 9.3.  The blocks are not to be made
// instead: the host's memory free outside its blocks (13 GB after a stand-in read 30 GB through a mapping and gave the
// pages back) lies where the compactor cannot coalesce it - faults that asked for it in the caller's own turn made
// 284 MB of blocks in 17 s, 3,039 of 3,149 compactions refused.  And the pages read so far are given back before the
// tier is sized: they lie in blocks the tier can take.  MAYA_GLM_INTEL_WHOLE=1 holds the tier to the blocks whatever
// the experts.
// MAYA_GLM_INTEL_COLLAPSE_S is the budget in seconds for a piece's ask (20; 0 asks for nothing); one line says what came
// of it.
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#ifdef __linux__
#include <sycl/backend.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <dlfcn.h>
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#endif

namespace maya::sycl_compat::glm {
#ifdef __linux__
namespace held_detail {
// Level Zero's definitions of the three things this needs (oneapi-src/level-zero, include/ze_api.h: the structure
// types are 0x16 and 0x19, the dma-buf flag is bit 1), under names of this route's own: the toolkit may ship without
// that header, and the loader's two calls are looked up by name, so nothing else has to be installed for this.
struct ZeHostAllocDesc {
    int32_t type = 0x16;
    const void* next = nullptr;
    uint32_t flags = 0;
};
struct ZeImportFd {
    int32_t type = 0x19;
    const void* next = nullptr;
    uint32_t flags = 0x2;
    int fd = -1;
};
using ZeMemAllocHostFn = int32_t (*)(void* context, const ZeHostAllocDesc* desc, size_t bytes, size_t alignment,
                                     void** p);
using ZeMemFreeFn = int32_t (*)(void* context, void* p);
inline ZeMemAllocHostFn& ze_alloc_host() {
    static ZeMemAllocHostFn fn = [] {
        if (void* loader = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL))
            return reinterpret_cast<ZeMemAllocHostFn>(dlsym(loader, "zeMemAllocHost"));
        return static_cast<ZeMemAllocHostFn>(nullptr);
    }();
    return fn;
}
inline ZeMemFreeFn& ze_free() {
    static ZeMemFreeFn fn = [] {
        if (void* loader = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL))
            return reinterpret_cast<ZeMemFreeFn>(dlsym(loader, "zeMemFree"));
        return static_cast<ZeMemFreeFn>(nullptr);
    }();
    return fn;
}
inline void* ze_context(sycl::queue& q) {
    return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
}

struct HeldBuffer {
    int memory_file = -1;
    int export_handle = -1;
};
inline std::mutex& held_mutex() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<void*, HeldBuffer>& held_buffers() {
    static std::unordered_map<void*, HeldBuffer> m;
    return m;
}

// The exporter holds the pages that are there when it is asked, and nothing else: so every page is made present
// here, through a mapping advised to huge pages (one fault per 2 MiB), before the export.  A thread a piece of
// 2 MiB multiple, as many as fill at the memory's speed (eight at most).
inline void make_present(void* p, size_t bytes) {
    const size_t piece = size_t{2} << 20;
    const unsigned cores = std::thread::hardware_concurrency();
    const size_t threads = std::max<size_t>(1, std::min<size_t>({8, cores ? cores : 1, (bytes + piece - 1) / piece}));
    const size_t step = ((bytes + threads - 1) / threads + piece - 1) / piece * piece;
    std::vector<std::thread> pool;
    for (size_t t = 1; t * step < bytes; ++t)
        pool.emplace_back([p, step, bytes, t] {
            const size_t begin = t * step, end = std::min(bytes, begin + step);
            std::memset(static_cast<char*>(p) + begin, 0, end - begin);
        });
    std::memset(p, 0, std::min(bytes, step));
    for (auto& th : pool) th.join();
}

constexpr size_t kExtent = size_t{2} << 20;   // one huge page of 2 MiB: the unit a piece is made whole in

// The first boundary of a huge page at or after p.
inline char* extent_boundary(const char* p) {
    return reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + kExtent - 1) & ~uintptr_t{kExtent - 1});
}
// The bytes a held block of `bytes` takes: a whole number of 2 MiB - the part of one at a piece's end would be small
// for good - where that is not more than the card's largest import.
inline size_t held_bytes(size_t bytes, size_t most) {
    const size_t whole = (bytes + kExtent - 1) / kExtent * kExtent;
    return whole <= most ? whole : bytes;
}
inline double collapse_budget_s() {
    static const double seconds = [] {
        const char* v = std::getenv("MAYA_GLM_INTEL_COLLAPSE_S");
        return v != nullptr ? std::atof(v) : 20.0;
    }();
    return seconds;
}

// The KB of the mapping holding p that huge pages map (its ShmemPmdMapped in /proc/self/smaps), or -1 when not read.
inline long huge_mapped_kb(const void* p) {
    FILE* const f = std::fopen("/proc/self/smaps", "r");
    if (f == nullptr) return -1;
    const uintptr_t want = reinterpret_cast<uintptr_t>(p);
    char line[256];
    bool inside = false;
    long kb = -1;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long a = 0, b = 0;
        if (std::sscanf(line, "%lx-%lx", &a, &b) == 2 && std::strchr(line, ' ') != nullptr) {
            inside = want >= a && want < b;
        } else if (inside && std::strncmp(line, "ShmemPmdMapped:", 15) == 0) {
            kb = std::atol(line + 15);
            break;
        }
    }
    std::fclose(f);
    return kb;
}

// The pages this process has read from the regular files it holds open for reading only, given back before they are aged
// out: posix_fadvise(POSIX_FADV_DONTNEED) on each.  A load reads the model through the page cache, and those pages take
// the free blocks of 2 MiB a tier's pieces need: the dense weights read before the pieces, and the experts read while
// the last ones are made.  Given back, a block that held only them is free.  MAYA_GLM_DROP_CACHE=0 keeps the cache, as
// it does where the fast path's tier gives it back on a host of two nodes.  Returns whether any file took it.
inline bool drop_read_cache() {
    const char* const keep = std::getenv("MAYA_GLM_DROP_CACHE");   // the engine's switch, read each time like the fast path's
    if (keep != nullptr && std::atoi(keep) == 0) return false;
    DIR* const dir = opendir("/proc/self/fd");
    if (dir == nullptr) return false;
    bool any = false;
    while (const dirent* e = readdir(dir)) {
        char* end = nullptr;
        const long fd = std::strtol(e->d_name, &end, 10);
        if (end == e->d_name || *end != '\0') continue;
        struct stat st {};
        const int flags = fcntl(static_cast<int>(fd), F_GETFL);
        if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || fstat(static_cast<int>(fd), &st) != 0 || !S_ISREG(st.st_mode))
            continue;
        if (posix_fadvise(static_cast<int>(fd), 0, 0, POSIX_FADV_DONTNEED) == 0) any = true;
    }
    closedir(dir);
    return any;
}

// What the write left small, asked for whole.  Each 2 MiB of the mapping that lies whole inside [p, p + bytes) and is
// not whole is asked for by MADV_COLLAPSE, which compacts in the caller's own turn; a refusal is asked again while the
// budget lasts and the pass before it won something.  The ask ends at the budget even inside a pass: what was not
// reached is counted with what is left.  Where the first pass is refused, the pages this process has read from the
// files it holds open for reading only are given back before the second (drop_read_cache): a load reads the model
// through the page cache while it makes its pieces, and those pages hold the free blocks of 2 MiB a refused extent
// needs - 51 GB of them at one load's last piece - which the ask's own path does not reclaim.
struct Collapse {
    size_t extents = 0;                // the 2 MiB of the mapping there to be asked for
    size_t whole_after_the_write = 0;  // of them, mapped through huge pages before any ask (0 and not counted when smaps is not read)
    size_t whole_at_once = 0;          // of the others, whole at the first ask
    size_t refused = 0;                // of the others, not whole at the first ask
    size_t made_whole = 0;             // of those refused, whole at the end
    size_t unasked = 0;                // never asked: the budget's end
    size_t left = 0;                   // not whole at the end
    bool counted = false;              // whole_after_the_write was read
    bool gave_back = false;            // the pages read so far were given back before the second pass
    double seconds = 0;
};
inline Collapse collapse_small(void* p, size_t bytes, double budget_s) {
    const char* const base = static_cast<const char*>(p);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(extent_boundary(base));
    const uintptr_t end = reinterpret_cast<uintptr_t>(base + bytes) & ~uintptr_t{kExtent - 1};
    Collapse c;
    c.extents = begin < end ? (end - begin) / kExtent : 0;
    const long kb = huge_mapped_kb(p);
    if (kb >= 0) {
        c.counted = true;
        c.whole_after_the_write = std::min<size_t>(static_cast<size_t>(kb) / (kExtent >> 10), c.extents);
    }
    std::vector<unsigned char> state(c.extents, 0);   // 0: never asked, 1: small at the last ask, 2: whole
    const auto began = std::chrono::steady_clock::now();
    const auto spent = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    };
    for (size_t pass = 0;; ++pass) {
        size_t won = 0;
        bool out = false;
        for (size_t i = 0; i < c.extents; ++i) {
            if (state[i] == 2 || (pass > 0 && state[i] != 1)) continue;
            const bool whole = madvise(reinterpret_cast<void*>(begin + i * kExtent), kExtent, MADV_COLLAPSE) == 0;
            state[i] = whole ? 2 : 1;
            if (whole) ++won;
            if (spent() >= budget_s) {
                out = true;
                break;
            }
        }
        if (pass == 0) {
            c.whole_at_once = won;
            c.refused = static_cast<size_t>(std::count(state.begin(), state.end(), 1));
            c.gave_back = c.refused != 0 && drop_read_cache();
        }
        if (out || spent() >= budget_s || c.refused == 0 || (pass > 0 && won == 0)) break;
    }
    // whole_at_once counted every extent the first ask found whole, those whole after the write among them
    c.whole_at_once = c.whole_at_once > c.whole_after_the_write ? c.whole_at_once - c.whole_after_the_write : 0;
    c.made_whole = c.refused - static_cast<size_t>(std::count(state.begin(), state.end(), 1));
    c.unasked = static_cast<size_t>(std::count(state.begin(), state.end(), 0));
    c.left = c.extents - c.whole_after_the_write - c.whole_at_once - c.made_whole;
    c.seconds = spent();
    return c;
}

// The line a piece says of its ask, when anything of it came small or stayed so.
inline void say_collapse(size_t bytes, const Collapse& c) {
    if (c.left == 0 && c.refused == 0 && c.whole_at_once == 0) return;
    std::fprintf(stderr, "glm fast: a held piece of %.2f GiB: %s%zu of %zu extents of 2 MiB whole after the write; "
                         "%zu more whole at the first ask, %zu refused%s; %zu of those made whole in %.1f s; "
                         "%zu left small (%zu of them never asked)\n",
                 static_cast<double>(bytes) / 1073741824.0, c.counted ? "" : "before the ask not counted; ",
                 c.whole_after_the_write, c.extents, c.whole_at_once, c.refused,
                 c.gave_back ? " (the pages read so far given back before asking again)" : "", c.made_whole, c.seconds,
                 c.left, c.unasked);
}

// The card reads the first page of the memory and sums it, into a word of its own: the sum is of what the processor
// wrote there, or the runtime bound something else at the address (a runtime to come that ignores the import: then
// the file's mapping put over its own would show one memory to the processor and another to the card).  The page is
// zeroed again, as the rest is.
inline bool card_reads_what_was_written(void* p, sycl::queue& q) {
    constexpr size_t page = 4096;
    const unsigned char mark = 0x5a;
    std::memset(p, mark, page);
    unsigned int* sum = sycl::malloc_device<unsigned int>(1, q);
    unsigned int seen = 0;
    bool same = false;
    try {
        // waited on its own event: a copy back queued right after a kernel came back before the kernel's result in a
        // test of this memory (3 ms against the kernel's 3.7 s), and the word read was not the card's
        q.submit([&](sycl::handler& h) {
            h.single_task([=] {
                const unsigned char* b = static_cast<const unsigned char*>(p);
                unsigned int s = 0;
                for (size_t i = 0; i < page; i += 64) s += b[i];
                sum[0] = s;
            });
        }).wait_and_throw();
        q.memcpy(&seen, sum, sizeof seen).wait_and_throw();
        same = seen == static_cast<unsigned int>((page / 64) * mark);
    } catch (const sycl::exception&) {
        same = false;
    }
    sycl::free(sum, q);
    std::memset(p, 0, page);
    return same;
}

// The bytes free in blocks of 2 MiB and up in every zone: /proc/buddyinfo names the zone as the fourth word of a line
// and counts orders 0 to 10 as the words after it (an order's count is worth 2^(order - 9) blocks of 2 MiB).
inline size_t free_blocks_bytes() {
    size_t bytes = 0;
    FILE* const f = std::fopen("/proc/buddyinfo", "r");
    if (f == nullptr) return 0;
    char line[512];
    while (std::fgets(line, sizeof line, f) != nullptr) {
        int word = 0;
        for (char* t = std::strtok(line, " \n"); t != nullptr; t = std::strtok(nullptr, " \n"), ++word) {
            if (word < 4) continue;
            const int order = word - 4;
            if (order >= 9) bytes += static_cast<size_t>(std::atol(t)) << (order + 12);
        }
    }
    std::fclose(f);
    return bytes;
}

// A RAM-tier budget of `total` bytes held to what the host holds in free blocks of 2 MiB, less a margin: the pages a
// held tier can take whole.  The margin is what else the load takes in blocks while the pieces are made (1.1 GiB in
// one load), against the 3 GiB the reading's pages give back at the first piece.
constexpr int64_t kHeldBudgetMargin = int64_t{2} << 30;
inline int64_t budget_cap(int64_t total, int64_t free_blocks) {
    return std::min(total, std::max<int64_t>(0, free_blocks - kHeldBudgetMargin));
}

// What an AMD card keeps of what it finds free when a helper program makes its expert cache in it: the 512 MiB of
// headroom (remote_experts.cpp, reserve), its prompt path's scratch (8192 rows: 325 MB) and its four slots for a staged
// expert (72 MB for Maya-L); 0.73 GiB measured on an MI50 of 32 GiB (2799 experts in 31.25 GiB).
constexpr int64_t kHelperKeeps = int64_t{1} << 30;

// The number in the file at `path` as the kernel writes it (a decimal, or 0x and a hexadecimal), or -1 where it is not read.
inline long long file_number(const char* path) {
    FILE* const f = std::fopen(path, "r");
    if (f == nullptr) return -1;
    char text[64] = {0};
    long long v = -1;
    if (std::fgets(text, sizeof text, f) != nullptr) {
        char* end = nullptr;
        const unsigned long long n = std::strtoull(text, &end, 0);
        v = end != text ? static_cast<long long>(n) : -1;
    }
    std::fclose(f);
    return v;
}

// The bytes the AMD cards of this host hold free for the expert helper programs' caches: of every PCI device that is
// AMD's (vendor 0x1002) and has amdgpu's two memory files, mem_info_vram_total less mem_info_vram_used less what a
// helper keeps - so the AMD-branded bridges between the cards, which have no such files, count for nothing.  The
// helpers are programs of their own: the lead learns what they hold when they start, after the RAM tier is made, and
// this is what can be known of it before.  A card another program has taken memory on counts for what it has left; a
// card that is no helper's is counted as one.  0 where there is none or nothing is read.
inline int64_t helper_vram_bytes() {
    int64_t bytes = 0;
    DIR* const dir = opendir("/sys/bus/pci/devices");
    if (dir == nullptr) return 0;
    while (const dirent* e = readdir(dir)) {
        if (e->d_name[0] == '.') continue;
        std::string base = "/sys/bus/pci/devices/";
        base += e->d_name;
        if (file_number((base + "/vendor").c_str()) != 0x1002) continue;
        const long long total = file_number((base + "/mem_info_vram_total").c_str());
        const long long used = file_number((base + "/mem_info_vram_used").c_str());
        if (total < 0 || used < 0) continue;
        bytes += std::max<long long>(0, total - used - kHelperKeeps);
    }
    closedir(dir);
    return bytes;
}

// One held buffer of whole pages at the address the runtime binds it at, or nullptr and why (said once by the
// caller).  The memory file is closed at an exec unless the block is `inheritable`: the expert helper link's tier
// hands its file to a second program.
inline void* held_try(size_t bytes, sycl::queue& q, const char** why, bool inheritable = false) {
    HeldBuffer b;
    const auto drop = [&]() -> void* {
        if (b.export_handle >= 0) close(b.export_handle);
        if (b.memory_file >= 0) close(b.memory_file);
        return nullptr;
    };
    b.memory_file = memfd_create(inheritable ? "maya-glm-tier" : "maya-host-held",
                                 (inheritable ? 0 : MFD_CLOEXEC) | MFD_ALLOW_SEALING);
    if (b.memory_file < 0 || ftruncate(b.memory_file, static_cast<off_t>(bytes)) != 0 ||
        fcntl(b.memory_file, F_ADD_SEALS, F_SEAL_SHRINK) != 0) {
        *why = "the memory file could not be made";
        return drop();
    }
    // the file's extents of 2 MiB at boundaries of one, for the ask below: the mapping is taken an extent larger and trimmed
    char* const base = static_cast<char*>(mmap(nullptr, bytes + kExtent, PROT_READ | PROT_WRITE, MAP_SHARED, b.memory_file, 0));
    char* const first = base == MAP_FAILED ? base : extent_boundary(base);
    if (first != MAP_FAILED) {
        if (first != base) munmap(base, static_cast<size_t>(first - base));
        munmap(first + bytes, static_cast<size_t>(base + bytes + kExtent - (first + bytes)));
    }
    if (first == MAP_FAILED || madvise(first, bytes, MADV_HUGEPAGE) != 0) {
        *why = "the memory file could not be mapped";
        if (first != MAP_FAILED) munmap(first, bytes);
        return drop();
    }
    // the pages read so far hold free blocks of 2 MiB (the dense weights among them, not read again): given back before
    // the write, so that the piece finds blocks at it
    if (collapse_budget_s() > 0) drop_read_cache();
    make_present(first, bytes);
    // what the write still left small is asked for whole here: the export below holds a small page for good
    if (collapse_budget_s() > 0) say_collapse(bytes, collapse_small(first, bytes, collapse_budget_s()));
    const int exporter = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    udmabuf_create create = {};
    create.memfd = static_cast<__u32>(b.memory_file);
    create.size = bytes;
    b.export_handle = exporter >= 0 ? ioctl(exporter, UDMABUF_CREATE, &create) : -1;
    if (exporter >= 0) close(exporter);
    // the export is this process's alone, whatever flags the kernel gave a descriptor an ioctl made
    if (b.export_handle >= 0) fcntl(b.export_handle, F_SETFD, FD_CLOEXEC);
    if (b.export_handle < 0) {
        *why = exporter < 0 ? "/dev/udmabuf is not open to this account" : "the exporter refused the memory file";
        munmap(first, bytes);
        return drop();
    }
    ZeImportFd imported;
    imported.fd = b.export_handle;
    ZeHostAllocDesc desc;
    desc.next = &imported;
    void* p = nullptr;
    if (ze_alloc_host()(ze_context(q), &desc, bytes, 0, &p) != 0 || p == nullptr) {
        *why = "the runtime did not import the held buffer";
        munmap(first, bytes);
        return drop();
    }
    munmap(first, bytes);
    // the runtime left its own mapping of the object at the address: the file's goes over it
    if (mmap(p, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, b.memory_file, 0) == p)
        madvise(p, bytes, MADV_HUGEPAGE);
    if (!card_reads_what_was_written(p, q)) {
        *why = "the runtime bound something else than the file's pages at the address";
        ze_free()(ze_context(q), p);
        return drop();
    }
    std::lock_guard<std::mutex> lk(held_mutex());
    held_buffers()[p] = b;
    return p;
}
}  // namespace held_detail

// Whether the tier's pages can be held here: not switched off, the kernel's exporter open to this account, Level
// Zero's loader with the two calls, under a Level Zero queue.
inline bool held_on() {
    static const bool possible = [] {
        const char* v = std::getenv("MAYA_GLM_INTEL_HELD");
        if (v != nullptr && std::atoi(v) == 0) return false;
        const int exporter = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (exporter < 0) return false;
        close(exporter);
        return held_detail::ze_alloc_host() != nullptr && held_detail::ze_free() != nullptr;
    }();
    return possible && ::maya::sycl_compat::default_queue().get_backend() == sycl::backend::ext_oneapi_level_zero;
}
// One import may not be larger than the card's largest allocation: the size of the pieces a held tier is pinned in,
// in MiB (16 GiB at most, 2 GiB under the card's figure), or 0 where the tier is to stay in one block.
inline int64_t held_piece_mb() {
    if (!held_on()) return 0;
    const int64_t most = static_cast<int64_t>(
        ::maya::sycl_compat::default_queue().get_device().get_info<sycl::info::device::max_mem_alloc_size>() >> 20);
    return std::max<int64_t>(64, std::min<int64_t>(16384, most - 2048));
}
// (maya_glm_sycl.h, which includes this file: the RAM tier in ordinary memory, its pages not held)
bool plain_tier_on();
// The bytes a held RAM tier takes of a budget of `total`, the experts the VRAM pools of all the parts do not hold
// being `outside` bytes.  The pages read so far are given back first: they lie in blocks the tier can take.  A held
// tier's pieces are whole pages or the kernel's compactor takes their tail and holds the half that reads it (the
// account at the top of the file), and whole, a tier is at most the host's free blocks less 2 GiB (budget_cap).  A
// smaller tier is a cost where the experts outside the pools do not fit in it with what the helpers' cards hold free
// (helper_vram_bytes, where the expert helper link is on): those experts are read from the disk, 46 ms a read.  So the
// tier is what holds them - as far as the budget goes, in whole pages as far as the blocks go: the whole of what the
// blocks give where they fit in it, the budget where they fill it, and what they need where that lies between; what is
// taken past the blocks is small pages, the tail.  What they need is an estimate, a few per cent short (the account at
// the top of the file): that sends the coldest experts to the disk, and they are rarely routed; a tier of the whole
// budget would send none, and carry a tail several times as long.  One line wherever the budget does not come back as
// it went.  MAYA_GLM_INTEL_WHOLE=1 holds the tier to the blocks whatever the experts.  Where the pages are not held, or
// MAYA_GLM_RAM_GB sets the budget: `total` as it came.
inline int64_t held_budget(int64_t total, int64_t outside) {
    if (total <= 0 || !held_on() || plain_tier_on() || std::getenv("MAYA_GLM_RAM_GB") != nullptr) return total;
    held_detail::drop_read_cache();
    const int64_t free_blocks = static_cast<int64_t>(held_detail::free_blocks_bytes());
    const int64_t whole = held_detail::budget_cap(total, free_blocks);
    if (whole == total) return total;
    const char* const force = std::getenv("MAYA_GLM_INTEL_WHOLE");
    const bool helpers_on = std::getenv("MAYA_GLM_EXPERT_HELPER") != nullptr &&
                            std::strcmp(std::getenv("MAYA_GLM_EXPERT_HELPER"), "link") == 0;
    const int64_t helpers = helpers_on ? held_detail::helper_vram_bytes() : 0;
    const int64_t need = std::max<int64_t>(0, outside - helpers);
    const int64_t most = force != nullptr && std::atoi(force) != 0 ? whole : std::min(total, std::max(whole, need));
    const double gb = 1073741824.0;
    if (most > whole)
        std::fprintf(stderr, "glm fast: the RAM tier's budget %.2f GB, taken as %.2f GB: %.2f GB of it is whole (the host has %.1f "
                         "GiB in free blocks of 2 MiB less the margin) and the %.1f GiB of experts outside the VRAM pools, less the "
                         "%.1f GiB the helpers' cards hold free, do not fit in that - the rest is taken in small pages, which the "
                         "kernel's compactor takes in its runs, holding the half that reads them (MAYA_GLM_INTEL_WHOLE=1 holds the "
                         "tier to the blocks: those experts are read from the disk)\n",
                     static_cast<double>(total) / gb, static_cast<double>(most) / gb, static_cast<double>(whole) / gb,
                     static_cast<double>(free_blocks) / gb, static_cast<double>(outside) / gb, static_cast<double>(helpers) / gb);
    else
        std::fprintf(stderr, "glm fast: the RAM tier's budget %.2f GB, held to %.2f GB: the host has %.1f GiB in free blocks of 2 MiB "
                         "and a held tier is whole pages%s (MAYA_GLM_RAM_GB sets the budget past it: what finds no block is held "
                         "small)\n",
                     static_cast<double>(total) / gb, static_cast<double>(most) / gb, static_cast<double>(free_blocks) / gb,
                     need <= whole ? "; the experts outside the VRAM pools fit in it with what the helpers' cards hold free"
                                   : "; the experts outside the VRAM pools do not fit in it: those that do not are read "
                                     "from the disk");
    return most;
}
// The expert helper link's RAM tier (MAYA_GLM_EXPERT_HELPER=link): held memory whose memory file a second program
// inherits at its start - maya's link hands its regions to the helper by descriptor.  `fd` is that descriptor for as
// long as the block lives.  One block is one import, so no larger than the card's largest allocation: the link's tier
// is taken in pieces (maya_glm_sycl.h, link_tier).  Where the memory cannot be held there is nothing to answer with
// - the runtime's memory has no descriptor - so: zeroed, or nullptr and why.
inline void* held_shared_malloc(size_t bytes, sycl::queue& q, int& fd, const char** why) {
    fd = -1;
    if (bytes == 0) {
        *why = "no bytes asked for";
        return nullptr;
    }
    if (!held_on()) {
        *why = "host memory cannot be held here (MAYA_GLM_INTEL_HELD=0, no exporter for this account, or no Level "
               "Zero runtime)";
        return nullptr;
    }
    const size_t pages = (bytes + 4095) & ~size_t{4095};
    const size_t most = q.get_device().get_info<sycl::info::device::max_mem_alloc_size>();
    if (pages > most) {
        *why = "more than the card's largest import: the tier's pieces are too large";
        return nullptr;
    }
    void* const p = held_detail::held_try(held_detail::held_bytes(pages, most), q, why, true);
    if (p == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(held_detail::held_mutex());
    fd = held_detail::held_buffers()[p].memory_file;
    return p;
}
// The tier's memory: held where it can be, the runtime's own where it cannot (said once).  Zeroed either way.
inline cudaError_t held_alloc(void** p, size_t bytes) {
    static bool said_held = false, said_more = false;
    sycl::queue& q = ::maya::sycl_compat::default_queue();
    if (bytes != 0 && held_on()) {
        const size_t most = q.get_device().get_info<sycl::info::device::max_mem_alloc_size>();
        const size_t pages = (bytes + 4095) & ~size_t{4095};
        if (pages <= most) {
            const char* why = "the runtime did not take it";
            void* got = held_detail::held_try(held_detail::held_bytes(pages, most), q, &why);
            if (got != nullptr) {
                if (!said_held) {
                    said_held = true;
                    std::fprintf(stderr, "maya (Intel): the RAM tier's pages are held: the pages of a memory file, exported "
                                         "to the card's driver and imported again (MAYA_GLM_INTEL_HELD=0: the runtime's own)\n");
                }
                *p = got;
                return cudaSuccess;
            }
            if (!said_more) {
                said_more = true;
                std::fprintf(stderr, "maya (Intel): the RAM tier is the runtime's own memory, which the card's driver may "
                                     "back up: %s\n", why);
            }
        } else if (!said_more) {
            said_more = true;
            std::fprintf(stderr, "maya (Intel): %.2f GiB of host memory asked for at once is more than the card's largest "
                                 "allocation (%.2f GiB): the runtime's own memory, which the card's driver may back up\n",
                         static_cast<double>(bytes) / 1073741824.0, static_cast<double>(most) / 1073741824.0);
        }
    }
    void* got = sycl::malloc_host(bytes ? bytes : 1, q);
    *p = got;
    return got ? cudaSuccess : cudaErrorMemoryAllocation;
}
// Frees what held_alloc or held_shared_malloc gave - through the runtime, which unmaps the range the file's mapping
// lies over - then the file and its export, which the unmapping does not close - and the runtime's own memory as
// before.
inline void held_free(void* p) {
    if (p == nullptr) return;
    sycl::queue& q = ::maya::sycl_compat::default_queue();
    bool held = false;
    held_detail::HeldBuffer b;
    {
        std::lock_guard<std::mutex> lk(held_detail::held_mutex());
        const auto it = held_detail::held_buffers().find(p);
        if (it != held_detail::held_buffers().end()) {
            b = it->second;
            held_detail::held_buffers().erase(it);
            held = true;
        }
    }
    if (held) {
        held_detail::ze_free()(held_detail::ze_context(q), p);
        if (b.export_handle >= 0) close(b.export_handle);
        if (b.memory_file >= 0) close(b.memory_file);
        return;
    }
    sycl::free(p, q);
}
// Whether a block held_alloc gave is held.
inline bool held_is(const void* p) {
    std::lock_guard<std::mutex> lk(held_detail::held_mutex());
    return held_detail::held_buffers().count(const_cast<void*>(p)) != 0;
}
#else
inline bool held_on() { return false; }
inline int64_t held_piece_mb() { return 0; }
inline bool held_is(const void*) { return false; }
inline cudaError_t held_alloc(void** p, size_t bytes) { return cudaHostAlloc(p, bytes, cudaHostAllocDefault); }
inline void held_free(void* p) { cudaFreeHost(p); }
inline void* held_shared_malloc(size_t, sycl::queue&, int& fd, const char** why) {
    fd = -1;
    *why = "host memory is held on Linux only";
    return nullptr;
}
#endif
}  // namespace maya::sycl_compat::glm
