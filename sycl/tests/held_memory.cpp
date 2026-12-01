// tests/held_memory.cpp - the port's held host memory on the card (include/maya/sycl_held_memory.hpp): sizes a tier
// piece has and sizes it does not (a byte, a page less one, a page, an odd count, an odd gibibyte fraction), each
// taken, filled with a pattern, read whole by the card and summed against the processor's own sum, freed and taken
// again. Skips (exit 77) where the memory cannot be held on this machine; MAYA_HOST_HELD=0 skips too.
#include "maya/sycl_held_memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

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

int failures = 0;

void check(bool ok, const char* what, size_t bytes) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s (%zu bytes)\n", what, bytes);
    }
}

}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    sycl::queue q{sycl::property::queue::in_order{}};
    if (!maya::gpuport::host_memory_can_be_held(q)) {
        std::printf("SKIP: host memory cannot be held on this machine (not Linux, no /dev/udmabuf for this account, "
                    "no Level Zero runtime under SYCL, or MAYA_HOST_HELD=0)\n");
        return 77;
    }
    const int64_t piece = maya::gpuport::held_piece_mb(q);
    std::printf("%s; a piece of at most %lld MiB\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                (long long) piece);
    check(piece > 0 && piece <= 16384, "the piece is larger than a card's allocation or none", 0);
    const size_t odd_gib = static_cast<size_t>(0.3333 * 1073741824.0);
    const size_t sizes[] = {1, 4095, 4096, 12345, 300000, (size_t{64} << 20) | 1, odd_gib};
    for (const size_t bytes : sizes) {
        unsigned char* p = static_cast<unsigned char*>(maya::gpuport::held_malloc(bytes, q));
        check(p != nullptr, "no memory given", bytes);
        if (p == nullptr) break;
        check(maya::gpuport::is_held(p), "the memory is the runtime's own, not held", bytes);
        bool zeroed = true;
        for (size_t i = 0; i < bytes; ++i) zeroed = zeroed && p[i] == 0;
        check(zeroed, "the memory did not come zeroed", bytes);
        for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<unsigned char>(i * 131 + 7);
        const unsigned long long mine = processor_sum(p, bytes);
        const unsigned long long theirs = card_sum(q, p, bytes);
        check(theirs == mine, "the card's sum of the memory is not the processor's", bytes);
        maya::gpuport::held_free(p, q);
        p = static_cast<unsigned char*>(maya::gpuport::held_malloc(bytes, q));
        check(p != nullptr && maya::gpuport::is_held(p), "freed, the memory could not be taken again", bytes);
        if (p == nullptr) break;
        bool zeroed_again = true;
        for (size_t i = 0; i < bytes; i += 4097) zeroed_again = zeroed_again && p[i] == 0;
        check(zeroed_again, "taken again, the memory is not zeroed", bytes);
        maya::gpuport::held_free(p, q);
        maya::gpuport::held_free(nullptr, q);
        std::printf("  %zu bytes: held, zeroed, the card's sum %llx = the processor's, freed and taken again\n", bytes,
                    mine);
    }
    if (failures != 0) {
        std::printf("FAIL: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS: held host memory, %zu sizes\n", sizeof sizes / sizeof sizes[0]);
    return 0;
}
