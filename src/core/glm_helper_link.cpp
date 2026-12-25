#include "maya/core/glm_helper_link.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#ifndef MADV_COLLAPSE
#define MADV_COLLAPSE 25   // (a kernel before 6.1 refuses it: the exchange then stays in small pages, as before this rule)
#endif
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace maya::core::hlink {
namespace {
std::mutex g_mu;
std::vector<Block> g_blocks;
constexpr double kXchgHugeWaitS = 5.0;   // how long the exchange's writer waits, in all, for a free 2 MB block

#ifdef __linux__
int fd_create(const char* name, size_t bytes) {
    // (no MFD_CLOEXEC: the helper program inherits it.  Sealing allowed and the file a whole number of pages: an AMD
    // helper seals it against shrinking and imports its pages as buffers - see maya-glm-helper)
    const int fd = memfd_create(name, MFD_ALLOW_SEALING);
    if (fd < 0) return -1;
    if (ftruncate(fd, (off_t) ((bytes + 4095) & ~(size_t) 4095)) == 0) return fd;
    ::close(fd);
    return -1;
}
void* map_populate(int fd, size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (p == MAP_FAILED) return nullptr;
    madvise(p, bytes, MADV_HUGEPAGE);   // (honoured where shmem_enabled allows it)
    return p;
}
void* map_fd(const char* name, size_t bytes, int& fd) {
    fd = fd_create(name, bytes);
    if (fd < 0) return nullptr;
    if (fallocate(fd, 0, 0, (off_t) ((bytes + 4095) & ~(size_t) 4095)) == 0) {
        void* p = map_populate(fd, bytes);
        if (p != nullptr) return p;
    }
    ::close(fd);
    fd = -1;
    return nullptr;
}
#endif
}  // namespace

void* shared_alloc(size_t bytes) {
#ifdef __linux__
    int fd = -1;
    void* p = map_fd("maya-glm-tier", bytes, fd);
    if (p == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    g_blocks.push_back({p, bytes, fd});
    std::fprintf(stderr, "glm helper link: RAM tier block %.2f GB in shared memory (fd %d)\n", bytes / 1073741824.0, fd);
    return p;
#else
    (void) bytes;
    return nullptr;
#endif
}

const std::vector<Block>& blocks() { return g_blocks; }

bool in_shared(const void* p, size_t bytes) {
    for (const auto& b : g_blocks) {
        const uintptr_t off = (uintptr_t) p - (uintptr_t) b.base;
        if ((uintptr_t) p >= (uintptr_t) b.base && off <= b.bytes && bytes <= b.bytes - off) return true;
    }
    return false;
}

size_t huge_free_in(const std::string& text) {
    size_t free_bytes = 0;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t eol = text.find('\n', at);
        const std::string line = text.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
        const char* z = std::strstr(line.c_str(), "zone");
        if (z != nullptr) {
            z += 4;
            while (*z == ' ') ++z;
            while (*z != ' ' && *z != '\0') ++z;   // the zone's name
            unsigned long long c[16] = {};
            int k = 0;
            char* end = nullptr;
            for (const char* q = z; k < 16; ++k, q = end) {
                c[k] = std::strtoull(q, &end, 10);
                if (end == q) break;
            }
            for (int o = 9; o < k; ++o) free_bytes += (size_t) c[o] << (o + 12);
        }
        if (eol == std::string::npos) break;
        at = eol + 1;
    }
    return free_bytes;
}
#ifdef __linux__
bool huge_free_bytes(size_t& free_bytes) {
    free_bytes = 0;
    FILE* bf = std::fopen("/proc/buddyinfo", "r");
    if (bf == nullptr) return false;
    std::string text;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, bf)) > 0) text.append(buf, n);
    std::fclose(bf);
    free_bytes = huge_free_in(text);
    return true;
}
long huge_mapped_kb(const void* p) {
    FILE* f = std::fopen("/proc/self/smaps", "r");
    if (f == nullptr) return -1;
    char line[256];
    bool in = false;
    long kb = -1;
    unsigned long a = 0, b = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "%lx-%lx", &a, &b) == 2) in = (const char*) a <= p && p < (const char*) b;
        else if (in && std::sscanf(line, "ShmemPmdMapped: %ld kB", &kb) == 1) break;
        else if (in && std::sscanf(line, "FilePmdMapped: %ld kB", &kb) == 1) break;
    }
    std::fclose(f);
    return kb;
}
#else
bool huge_free_bytes(size_t& free_bytes) {
    free_bytes = 0;
    return false;
}
long huge_mapped_kb(const void* p) {
    (void) p;
    return -1;
}
#endif

int xchg_create(size_t bytes) {
#ifdef __linux__
    return fd_create("maya-glm-xchg", bytes);
#else
    (void) bytes;
    return -1;
#endif
}

// The helper program registers the whole exchange with its card, and the AMD driver stops that program's queues
// each time the kernel's compaction tries one of the registered pages - 512 tries a 2 MB range in small pages, one in
// a huge page.  A memory file's pages come small from MAP_POPULATE (it maps the zero page into every hole, and each
// later write gets its own small page).  They are made huge here, where the machine has the blocks for it - and the
// helper program opens right after the lead has read the model, when what is free is almost all inside a few hundred
// MB of 2 MB blocks.  So a huge page is written at a time, each while a block is free to be taken whole at the fault
// (written small first, the blocks are split for the small pages: of two helper programs so measured, the second got
// 87 of its exchange's 128 pages); and at the first write that finds none - slow, and fallen back to small pages -
// the rest is written small and every page left small is asked for by MADV_COLLAPSE (a free block makes a huge page
// at once, none refuses at once, and a page already huge is answered so), again while up to kXchgHugeWaitS pass in
// all.  What is left small costs: measured on two B60s with two MI50s (Maya-M, 2026-12-22), the helper program with
// five small pages at the end of its exchange had its calls of 8K prompts held for seven seconds each, the one with
// 41 had calls of 2K prompts held too, while the helper program whose exchange was whole in huge pages was never held
// in three benches.
void* xchg_map_huge(int fd, size_t bytes) {
#ifdef __linux__
    if (fd < 0) return nullptr;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return nullptr;
    const size_t huge = (size_t) 2 << 20;
    char* at = (char*) (((uintptr_t) p + huge - 1) & ~(huge - 1));
    char* const end = (char*) p + bytes;
    size_t free_bytes = 0;
    if (huge_free_bytes(free_bytes) && madvise(p, bytes, MADV_HUGEPAGE) == 0) {
        while (at + huge <= end && free_bytes >= 2 * huge) {
            const auto t0 = std::chrono::steady_clock::now();
            std::memset(at, 0, huge);   // (the file's zeros: a write whose fault takes a free block whole)
            if (std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(8) || !huge_free_bytes(free_bytes)) break;
            at += huge;
        }
        if (at < end) {
            // (the rest: no write of it compacts; then each huge page's worth left small is collapsed, a refusal retried
            // while the wait lasts)
            (void) madvise(p, bytes, MADV_NOHUGEPAGE);
            std::memset(at, 0, (size_t) (end - at));
            (void) madvise(p, bytes, MADV_HUGEPAGE);
            auto short_since = std::chrono::steady_clock::time_point();   // (the steady clock's zero: no wait begun)
            while (at + huge <= end) {
                const auto now = std::chrono::steady_clock::now();
                if (madvise(at, huge, MADV_COLLAPSE) == 0) {
                    at += huge;
                    continue;
                }
                if (errno == EINVAL) break;   // (a kernel without the collapse: not a shortage, nothing to wait for)
                if (short_since == std::chrono::steady_clock::time_point()) short_since = now;
                if (now - short_since >= std::chrono::duration<double>(kXchgHugeWaitS)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (at < end) (void) madvise(at, (size_t) (end - at), MADV_NOHUGEPAGE);   // (what stayed small: no attempt on it later)
        }
        return p;
    }
    munmap(p, bytes);
    return map_populate(fd, bytes);
#else
    (void) fd;
    (void) bytes;
    return nullptr;
#endif
}

// (the lead's mapping as it ever was: populated over the helper's pages.  A mapping populated over the helper's huge
// ones takes them whole, advised or not - measured, xchg-two, in the stall record - and a mapping populated everywhere
// is never written into an empty 2 MB range, where a write would ask the kernel to compact)
void* xchg_map(int fd, size_t bytes) {
#ifdef __linux__
    return fd >= 0 ? map_populate(fd, bytes) : nullptr;
#else
    (void) fd;
    (void) bytes;
    return nullptr;
#endif
}

Ctl* ctl_alloc(int& fd) {
#ifdef __linux__
    void* p = map_fd("maya-glm-link", sizeof(Ctl), fd);
    if (p == nullptr) return nullptr;
    std::memset(p, 0, sizeof(Ctl));
    Ctl* c = (Ctl*) p;
    c->magic = kMagic;
    return c;
#else
    fd = -1;
    return nullptr;
#endif
}

namespace {
struct View { uintptr_t host; size_t bytes; uint8_t* dev; };
std::vector<View> g_views;
}  // namespace

void add_device_view(const void* host, size_t bytes, void* dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_views.push_back({(uintptr_t) host, bytes, (uint8_t*) dev});
}

void* device_view(const void* p) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (const auto& v : g_views)
        if ((uintptr_t) p >= v.host && (uintptr_t) p - v.host < v.bytes) return v.dev + ((uintptr_t) p - v.host);
    return nullptr;
}

}  // namespace maya::core::hlink
