// src/ds4/ds4_slot_prefault.hpp - optional first touch of large DS4 snapshot buffers (host only).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace maya::ds4::slot_prefault {

inline bool supported(int n) noexcept { return n == 1 || n == 2 || n == 4 || n == 8; }

inline int configured_threads() noexcept {
    const char* v = std::getenv("MAYA_DS4_SLOT_PREFAULT");
    if (!v || !v[0] || v[1]) return 0;
    const int n = v[0] - '0';
    return supported(n) ? n : 0;
}

// Leave the vector's size and initialization to assign() even after a partial failure.
// Only ask the kernel to populate whole pages inside fresh storage. No worker accesses
// vector elements or the partial pages shared with the allocator.
inline int prepare(std::vector<uint8_t>& out, size_t bytes, int lanes) noexcept {
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    if (!supported(lanes) || bytes < (size_t(32) << 20) || out.capacity() != 0) return 0;
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) return 0;
    const size_t ps = (size_t) page, n = (size_t) lanes;
    try {
        out.reserve(bytes);
    } catch (...) {
        return 0;
    }
    if (!out.data()) return 0;
    const uintptr_t base = reinterpret_cast<uintptr_t>(out.data());
    const size_t skip = (ps - base % ps) % ps;
    if (bytes > UINTPTR_MAX - base || skip >= bytes) return 0;
    const size_t pages = (bytes - skip) / ps;
    if (pages < n) return 0;
    const size_t chunk = pages / n, extra = pages % n;
    std::array<bool, 8> ok{};
    const auto touch = [&](size_t i) {
        const size_t start = chunk * i + (i < extra ? i : extra);
        const size_t count = chunk + (i < extra);
        void* p = reinterpret_cast<void*>(base + skip + start * ps);
        ok[i] = ::madvise(p, count * ps, MADV_POPULATE_WRITE) == 0;
    };
    std::array<std::thread, 7> workers;
    try {
        for (size_t i = 1; i < n; ++i) workers[i - 1] = std::thread(touch, i);
        touch(0);
    } catch (...) {
        // If a thread could not start, join the others before the caller initializes the buffer.
    }
    for (auto& t : workers) if (t.joinable()) t.join();
    for (size_t i = 0; i < n; ++i) if (!ok[i]) return 0;
    return lanes;
#else
    (void) out, (void) bytes, (void) lanes;
    return 0;
#endif
}

}  // namespace maya::ds4::slot_prefault
