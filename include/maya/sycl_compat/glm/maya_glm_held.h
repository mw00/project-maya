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
#include <cstring>
#include <mutex>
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
    void* first = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, b.memory_file, 0);
    if (first == MAP_FAILED || madvise(first, bytes, MADV_HUGEPAGE) != 0) {
        *why = "the memory file could not be mapped";
        if (first != MAP_FAILED) munmap(first, bytes);
        return drop();
    }
    make_present(first, bytes);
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
    void* const p = held_detail::held_try(pages, q, why, true);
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
            void* got = held_detail::held_try(pages, q, &why);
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
