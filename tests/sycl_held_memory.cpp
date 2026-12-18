// tests/sycl_held_memory.cpp - the RAM tier's held memory on the card (include/maya/sycl_compat/glm/maya_glm_held.h):
// sizes a tier piece has and sizes it does not (a byte, a page less one, a page, an odd count, an odd gibibyte
// fraction), each taken, checked zero, filled with a pattern, read whole by the card and summed against the
// processor's own sum, freed and taken again; and that the piece a held tier is pinned in is no larger than a card's
// largest allocation.  Where the pages cannot be held (not Linux, no /dev/udmabuf for this account, no Level Zero
// runtime, MAYA_GLM_INTEL_HELD=0) the same is checked of the runtime's own memory, which held_alloc takes then, and
// the first line says so.  It needs a GPU and no model.
#include <sycl/sycl.hpp>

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
        std::printf(failures == 0 ? "PASS\n" : "FAILED\n");
        return failures == 0 ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        return 2;
    }
}
