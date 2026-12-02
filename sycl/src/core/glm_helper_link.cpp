#include "maya/core/glm_helper_link.hpp"
#include <dpct/dpct.hpp>
#include "maya/sycl_held_memory.hpp"

#include <cstdio>
#include <mutex>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace maya::core::hlink {
namespace {
std::mutex g_mu;
std::vector<Block> g_blocks;

#ifdef __linux__
void* map_fd(const char* name, size_t bytes, int& fd) {
    // (no MFD_CLOEXEC: the helper program inherits it.  Sealing allowed and the file a whole number of pages: an AMD
    // helper seals it against shrinking and imports its pages as buffers - see maya-glm-helper)
    fd = memfd_create(name, MFD_ALLOW_SEALING);
    if (fd < 0) return nullptr;
    const size_t file_bytes = (bytes + 4095) & ~(size_t) 4095;
    if (ftruncate(fd, (off_t) file_bytes) != 0 || fallocate(fd, 0, 0, (off_t) file_bytes) != 0) {
        ::close(fd);
        fd = -1;
        return nullptr;
    }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (p == MAP_FAILED) {
        ::close(fd);
        fd = -1;
        return nullptr;
    }
    madvise(p, bytes, MADV_HUGEPAGE);   // (honoured where shmem_enabled allows it)
    return p;
}
#endif
}  // namespace

void* shared_alloc(size_t bytes) {
#ifdef __linux__
    int fd = -1;
    const char* why = nullptr;
    // held for this card (the head of the rules file): the file is still the helper's to inherit
    void* p = maya::gpuport::held_shared_malloc(bytes, dpct::get_in_order_queue(), fd, &why);
    if (p == nullptr) {
        std::fprintf(stderr, "glm helper link: the shared RAM tier could not be held for the card: %s\n", why);
        return nullptr;
    }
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

void* xchg_alloc(size_t bytes, int& fd) {
#ifdef __linux__
    return map_fd("maya-glm-xchg", bytes, fd);
#else
    (void) bytes;
    fd = -1;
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
