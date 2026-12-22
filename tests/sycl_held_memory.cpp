// tests/sycl_held_memory.cpp - the RAM tier's held memory on the card (include/maya/sycl_compat/glm/maya_glm_held.h):
// sizes a tier piece has and sizes it does not (a byte, a page less one, a page, an odd count, an odd gibibyte
// fraction), each taken, checked zero, filled with a pattern, read whole by the card and summed against the
// processor's own sum, freed and taken again; and that the piece a held tier is pinned in is no larger than a card's
// largest allocation.  Where the pages cannot be held (not Linux, no /dev/udmabuf for this account, no Level Zero
// runtime, MAYA_GLM_INTEL_HELD=0) the same is checked of the runtime's own memory, which held_alloc takes then, and
// the first line says so.  It needs a GPU and no model.
// Of a piece that comes whole (2026-12-22): a memory file written in small pages on purpose, then advised and asked,
// comes whole where the machine has the blocks for it and keeps its bytes; and a block the route itself gives for an
// odd size is whole through huge pages to its last 2 MiB.  Both take free blocks of 2 MiB (128 and 132 MiB).
// The pages a read leaves in the cache are given back by the step and by a piece's making, and kept with
// MAYA_GLM_DROP_CACHE=0; and a tier's budget is held to the host's free blocks of 2 MiB less 2 GiB, unless
// MAYA_GLM_RAM_GB sets it.
#include <sycl/sycl.hpp>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace sc = maya::sycl_compat::glm;
int failures = 0;

unsigned long long processor_sum(const unsigned char* p, size_t bytes) {
    unsigned long long total = 0;
    for (size_t i = 0; i < bytes; ++i) total += p[i];
    return total;
}

unsigned long long card_sum(sycl::queue& q, const unsigned char* p, size_t bytes) {
    constexpr size_t stretch = size_t{16} << 20;
    const size_t n = (bytes + stretch - 1) / stretch;
    unsigned long long* parts = sycl::malloc_device<unsigned long long>(n, q);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const size_t begin = i[0] * stretch, end = std::min(bytes, begin + stretch);
            unsigned long long s = 0;
            for (size_t b = begin; b < end; ++b) s += p[b];
            parts[i[0]] = s;
        });
    }).wait_and_throw();
    std::vector<unsigned long long> back(n);
    q.memcpy(back.data(), parts, n * sizeof back[0]).wait_and_throw();
    sycl::free(parts, q);
    unsigned long long total = 0;
    for (unsigned long long v : back) total += v;
    return total;
}

void check(bool ok, const char* what, size_t bytes) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s (%zu bytes)\n", what, bytes);
    }
}

void one_size(sycl::queue& q, size_t bytes, bool want_held) {
    void* p = nullptr;
    check(sc::held_alloc(&p, bytes) == cudaSuccess && p != nullptr, "no memory given", bytes);
    if (p == nullptr) return;
    check(sc::held_is(p) == want_held, want_held ? "the memory is the runtime's own, not held" : "the memory is held", bytes);
    unsigned char* b = static_cast<unsigned char*>(p);
    bool zeroed = true;
    for (size_t i = 0; i < bytes; ++i) zeroed = zeroed && b[i] == 0;
    check(zeroed, "the memory is not zero", bytes);
    for (size_t i = 0; i < bytes; ++i) b[i] = static_cast<unsigned char>((i * 131 + 7) & 0xff);
    check(card_sum(q, b, bytes) == processor_sum(b, bytes), "the card's sum of the memory is not the processor's", bytes);
    sc::held_free(p);
    p = nullptr;
    check(sc::held_alloc(&p, bytes) == cudaSuccess && p != nullptr, "freed, and no memory given again", bytes);
    if (p == nullptr) return;
    check(sc::held_is(p) == want_held, "freed, and taken again: not the kind of memory it was", bytes);
    sc::held_free(p);
}

#ifdef __linux__
constexpr size_t kExtent = size_t{2} << 20;
constexpr uintptr_t kExtentMask = kExtent - 1;

// The KB of the mapping holding p that huge pages map (its ShmemPmdMapped in /proc/self/smaps), or -1.
long huge_kb(const void* p) {
    const uintptr_t want = reinterpret_cast<uintptr_t>(p);
    FILE* const f = std::fopen("/proc/self/smaps", "r");
    if (f == nullptr) return -1;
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

// The 2 MiB of a block that lie whole inside its mapping: the mapping the runtime binds a block at may stand off a
// boundary, and the first mapping of the test may too.
size_t extents_inside(const void* p, size_t bytes) {
    const uintptr_t begin = (reinterpret_cast<uintptr_t>(p) + kExtentMask) & ~kExtentMask;
    const uintptr_t end = reinterpret_cast<uintptr_t>(p) + bytes;
    return begin < end ? ((end & ~kExtentMask) - begin) / kExtent : 0;
}

void small_then_whole() {
    constexpr size_t bytes = size_t{64} << 20;
    const size_t free_bytes = sc::held_detail::free_blocks_bytes();
    std::printf("  free in blocks of 2 MiB and up: %.2f GiB\n", static_cast<double>(free_bytes) / 1073741824.0);
    if (free_bytes < 2 * bytes) {
        ++failures;
        std::printf("FAIL: the small-then-whole piece needs %zu MiB of free blocks of 2 MiB (%zu MiB free)\n",
                    (2 * bytes) >> 20, free_bytes >> 20);
        return;
    }
    const int fd = memfd_create("maya-held-small", MFD_CLOEXEC);
    check(fd >= 0 && ftruncate(fd, static_cast<off_t>(bytes)) == 0, "the test's memory file could not be made", bytes);
    if (fd < 0) return;
    void* const p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    check(p != MAP_FAILED, "the test's memory file could not be mapped", bytes);
    if (p == MAP_FAILED) {
        close(fd);
        return;
    }
    madvise(p, bytes, MADV_NOHUGEPAGE);   // written in small pages on purpose
    std::memset(p, 0x5a, bytes);
    check(huge_kb(p) == 0, "written in small pages on purpose, and mapped through huge pages", bytes);
    madvise(p, bytes, MADV_HUGEPAGE);
    const sc::held_detail::Collapse c = sc::held_detail::collapse_small(p, bytes, 10.0);
    check(c.extents == extents_inside(p, bytes), "the extents of 2 MiB inside the piece miscounted", bytes);
    check(c.counted && c.whole_after_the_write == 0, "the piece's whole extents before the ask not counted as none", bytes);
    check(c.left == 0 && c.unasked == 0, "extents left small where the machine had the blocks", bytes);
    check(huge_kb(p) == static_cast<long>(c.extents * (kExtent >> 10)), "not whole through huge pages after the ask", bytes);
    bool same = true;
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < bytes; ++i) same = same && b[i] == 0x5a;
    check(same, "the ask changed the bytes", bytes);
    std::printf("  a piece written small: %zu of %zu extents of 2 MiB made whole in %.2f s (%zu at the first ask, %zu of %zu refused and made whole)\n",
                c.extents - c.whole_after_the_write, c.extents, c.seconds, c.whole_at_once, c.made_whole, c.refused);
    // asked again, the whole piece has nothing small, nothing more made whole - and that is the case that prints nothing
    const sc::held_detail::Collapse again = sc::held_detail::collapse_small(p, bytes, 10.0);
    check(again.whole_after_the_write == c.extents && again.whole_at_once == 0 && again.refused == 0 && again.left == 0,
          "a whole piece asked again: something counted whole after the write and more whole at the first ask", bytes);
    munmap(p, bytes);
    close(fd);
}

// A tier's budget is held to the host's free blocks of 2 MiB less 2 GiB (held_detail::budget_cap, held_budget): the
// cap of three pairs of numbers; with MAYA_GLM_RAM_GB set a budget over it comes back as it went; without it, where the
// pages can be held, a budget over it comes back held to the blocks read afresh less the margin (the machine's blocks
// move while it runs: 64 MiB either way), and one under it as it went.
void budget_held() {
    constexpr int64_t gib = int64_t{1} << 30, margin = sc::held_detail::kHeldBudgetMargin;
    const int64_t over = static_cast<int64_t>(sc::held_detail::free_blocks_bytes()) + 10 * gib;
    check(sc::held_detail::budget_cap(10 * gib, 20 * gib) == 10 * gib &&
              sc::held_detail::budget_cap(30 * gib, 20 * gib) == 18 * gib && sc::held_detail::budget_cap(30 * gib, gib) == 0,
          "the cap is not the free blocks less 2 GiB, at most the budget, never under 0", 0);
    setenv("MAYA_GLM_RAM_GB", "46", 1);
    const int64_t as_went = sc::held_budget(over);
    unsetenv("MAYA_GLM_RAM_GB");
    check(as_went == over, "with MAYA_GLM_RAM_GB set the budget was capped", 0);
    check(sc::held_budget(4 * gib) == 4 * gib, "a budget under the cap came back changed", 0);
    if (sc::held_on()) {
        const int64_t capped = sc::held_budget(over);
        const int64_t blocks = static_cast<int64_t>(sc::held_detail::free_blocks_bytes());
        check(capped <= blocks + gib / 16 && capped >= blocks - margin - gib / 16,
              "a budget over the cap did not come back held to the free blocks less the margin", static_cast<size_t>(capped));
    }
}

// The pages a read leaves in the cache are given back (held_detail::drop_read_cache): a file of 64 MiB, written and
// synced, opened for reading only and read through, sits in the cache - mincore on a mapping of it that is never
// touched reads that - and after the step it does not.  The first check says whether the machine had the memory for it.
// Then the same through a piece's making (held_try): read again, a held piece taken, and the pages are gone, the step
// not having been asked for.  With MAYA_GLM_DROP_CACHE=0 the step gives nothing back.
void read_cache_given_back(sycl::queue& q) {
    constexpr size_t bytes = size_t{64} << 20;
    char path[] = "/tmp/maya-held-cache-XXXXXX";
    int fd = mkstemp(path);
    check(fd >= 0, "the test's cache file could not be made", bytes);
    if (fd < 0) return;
    const std::vector<char> block(size_t{64} << 10, 1);
    size_t written = 0;
    while (written < bytes) {
        const ssize_t n = write(fd, block.data(), block.size());
        if (n <= 0) break;
        written += static_cast<size_t>(n);
    }
    check(written == bytes && fsync(fd) == 0, "the test's cache file could not be written", bytes);
    close(fd);
    fd = open(path, O_RDONLY | O_CLOEXEC);
    check(fd >= 0, "the test's cache file could not be opened for reading", bytes);
    if (fd < 0) return;
    unlink(path);   // the descriptor keeps the file; the name is of no further use
    void* const m = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    check(m != MAP_FAILED, "the test's cache file could not be mapped", bytes);
    if (m == MAP_FAILED) {
        close(fd);
        return;
    }
    std::vector<char> buf(size_t{1} << 20);
    ssize_t read_bytes = 0;
    for (size_t off = 0; off < bytes; off += buf.size()) read_bytes += pread(fd, buf.data(), buf.size(), static_cast<off_t>(off));
    check(read_bytes == static_cast<ssize_t>(bytes), "the test's cache file could not be read", bytes);
    std::vector<unsigned char> resident(bytes / 4096);
    const auto counted = [&resident] {
        return static_cast<size_t>(std::count_if(resident.begin(), resident.end(), [](unsigned char v) { return (v & 1) != 0; }));
    };
    check(mincore(m, bytes, resident.data()) == 0, "mincore refused the mapping", bytes);
    const size_t before = counted();
    check(before >= resident.size() - resident.size() / 16, "the file's pages did not stay in the cache: no memory for the check", bytes);
    if (before < resident.size() - resident.size() / 16) {
        munmap(m, bytes);
        close(fd);
        return;
    }
    check(sc::held_detail::drop_read_cache(), "no file opened for reading only took the step", bytes);
    check(mincore(m, bytes, resident.data()) == 0, "mincore refused the mapping a second time", bytes);
    const size_t after = counted();
    if (after != 0) {
        ++failures;
        std::printf("FAIL: %zu of %zu pages of the file still in the cache after the step\n", after, resident.size());
    }
    // the same through a piece's making: read again, a held piece taken, and the pages are gone
    read_bytes = 0;
    for (size_t off = 0; off < bytes; off += buf.size())
        read_bytes += pread(fd, buf.data(), buf.size(), static_cast<off_t>(off));
    check(read_bytes == static_cast<ssize_t>(bytes), "the test's cache file could not be read a second time", bytes);
    check(mincore(m, bytes, resident.data()) == 0, "mincore refused the mapping a third time", bytes);
    check(counted() != 0, "the file's pages did not come back to the cache when it was read again", bytes);
    // the engine's switch for keeping the cache is obeyed: with it off nothing is given back
    setenv("MAYA_GLM_DROP_CACHE", "0", 1);
    const bool kept = !sc::held_detail::drop_read_cache();
    unsetenv("MAYA_GLM_DROP_CACHE");
    check(mincore(m, bytes, resident.data()) == 0, "mincore refused the mapping a fourth time", bytes);
    check(kept && counted() != 0, "the cache was given back with MAYA_GLM_DROP_CACHE=0", bytes);
    // a piece's making gives the pages back on its own (held_try), the step not having been asked for
    const int before_piece = failures;
    if (failures == before_piece) {
        const char* why = nullptr;
        void* const p = sc::held_detail::held_try(size_t{16} << 20, q, &why);
        check(p != nullptr, why != nullptr ? why : "a held piece could not be made", bytes);
        if (p != nullptr) {
            check(mincore(m, bytes, resident.data()) == 0, "mincore refused the mapping a fifth time", bytes);
            const size_t after_piece = counted();
            if (after_piece != 0) {
                ++failures;
                std::printf("FAIL: %zu of %zu pages of the file still in the cache after a piece was made\n", after_piece,
                            resident.size());
            }
            sc::held_free(p);
        }
    }
    munmap(m, bytes);
    close(fd);
}

void whole_piece(sycl::queue& q, size_t bytes) {
    const size_t block = (bytes + kExtentMask) & ~kExtentMask;
    if (sc::held_detail::free_blocks_bytes() < 2 * block) {
        ++failures;
        std::printf("FAIL: the whole-piece check needs %zu MiB of free blocks of 2 MiB\n", (2 * block) >> 20);
        return;
    }
    int fd = -1;
    const char* why = nullptr;
    constexpr size_t odd = (size_t{64} << 20) + 4096;
    check(sc::held_detail::held_bytes(odd, size_t{1} << 30) == (size_t{66} << 20) &&
              sc::held_detail::held_bytes(odd, odd) == odd,
          "a held block's size is not a whole number of 2 MiB where the card's largest import allows it", bytes);
    void* const p = sc::held_shared_malloc(bytes, q, fd, &why);
    check(p != nullptr, "a held block was not given", bytes);
    if (p == nullptr) {
        std::printf("  why: %s\n", why != nullptr ? why : "");
        return;
    }
    // the engine's final mapping of a fresh block has no page-table entries until something touches it: use populates it
    madvise(p, block, MADV_POPULATE_READ);
    const size_t extents = extents_inside(p, block);
    check(extents + 1 >= block / kExtent, "a held block's mapping holds fewer whole extents of 2 MiB than its size allows", bytes);
    const long kb = huge_kb(p);
    if (kb != static_cast<long>(extents * (kExtent >> 10))) {
        ++failures;
        std::printf("FAIL: a held block is not whole through huge pages (%zu bytes): %ld KB mapped through them, %zu expected\n",
                    bytes, kb, extents * (kExtent >> 10));
    }
    sc::held_free(p);
}
#endif

}  // namespace

int main() {
    try {
        sycl::queue q;
        const bool held = sc::held_on();
        std::printf("on: %s; %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                    held ? "the tier's pages can be held here"
                         : "the pages cannot be held here (MAYA_GLM_INTEL_HELD=0, no exporter for this account, or no Level "
                           "Zero runtime): the runtime's own memory is checked");
        const int64_t piece = sc::held_piece_mb();
        check(held ? (piece > 0 && piece <= 16384) : piece == 0, "the piece of a held tier is not as the header says", 0);
        const size_t odd_gib = static_cast<size_t>(0.3333 * 1073741824.0);
        const size_t sizes[] = {1, 4095, 4096, 12345, 300000, (size_t{64} << 20) | 1, odd_gib};
        for (const size_t bytes : sizes) {
            one_size(q, bytes, held);
            std::printf("  %zu bytes: %s\n", bytes, failures == 0 ? "taken, read by the card, freed, taken again" : "FAILED");
        }
#ifdef __linux__
        small_then_whole();
        budget_held();
        std::printf("  a tier's budget: %s\n", failures == 0 ? "held to the host's free blocks of 2 MiB less 2 GiB" : "FAILED");
        read_cache_given_back(q);
        std::printf("  the pages a read leaves in the cache: %s\n", failures == 0 ? "given back by the step, and by a piece's making" : "FAILED");
        if (held) {
            whole_piece(q, (size_t{64} << 20) + 4096);
            std::printf("  a held block of an odd size: %s\n", failures == 0 ? "whole through huge pages" : "FAILED");
        }
#endif
        std::printf(failures == 0 ? "PASS\n" : "FAILED\n");
        return failures == 0 ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        return 2;
    }
}
