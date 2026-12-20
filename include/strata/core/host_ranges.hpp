#pragma once
// include/strata/core/host_ranges.hpp - host memory registered in pieces, and async copies that never span two ranges.
//
// STRATA_KV_HOST_LAZY=1 (src/core/layer.cpp) registers a streamed state's KV host copy in incremental steps, each a
// separate cudaHostRegister / hipHostRegister range. HIP refuses a single hipMemcpyAsync whose host side spans two
// separate registrations ("invalid argument", in both directions); splitting at every noted range boundary avoids that.
//
// Fast path:
//   - When no ranges are noted (default path): one atomic acquire load -> single plain cudaMemcpyAsync.
//   - When ranges are noted, transfers whose [src, src+bytes) and [dst, dst+bytes) both lie outside the atomic
//     bounding envelope [env_lo, env_hi) bypass the lock completely -> zero contention for GDN checkpoints,
//     idx_pooled copies, and non-lazy VRAM/host transfers even on multi-GPU prefill.
//   - Transfers touching [env_lo, env_hi) acquire a shared_lock once to collect split spans, then release the lock
//     before calling cudaMemcpyAsync.
//
// Header-only with a C++17 inline process-wide singleton so strata_core, strata_kernels, strata_engine, Metal, and
// standalone parity binaries share one registry without static library link cycles.
//
// Adapted from dzubakin/strata-scoria (MIT), adding gap/prefix split correctness, wraparound guards, and lock-free
// address-envelope + shared_mutex fast paths.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <vector>

#ifndef STRATA_HOST_RANGES_NO_GPU
#include <cuda_runtime.h>
#endif

namespace strata::core {

struct HostRangeState {
    std::shared_mutex mu;
    std::map<uintptr_t, uintptr_t> ranges;   // begin -> end (non-overlapping noted registrations)
    std::atomic<bool> any{false};
    std::atomic<uintptr_t> env_lo{(std::numeric_limits<uintptr_t>::max)()};
    std::atomic<uintptr_t> env_hi{0};
};

inline HostRangeState& host_range_state() {
    static HostRangeState s;
    return s;
}

/// True when half-open interval [p, p + bytes) intersects [env_lo, env_hi) (overflow-safe).
inline bool host_range_overlaps(uintptr_t env_lo, uintptr_t env_hi, uintptr_t p, size_t bytes) {
    if (bytes == 0 || env_lo >= env_hi) return false;
    const uintptr_t max_u = (std::numeric_limits<uintptr_t>::max)();
    const uintptr_t end = bytes > max_u - p ? max_u : p + bytes;
    return p < env_hi && end > env_lo;
}

/// Largest prefix of [p, p + bytes) that neither crosses out of nor crosses into any range in `ranges`.
/// Pure helper (tested without a GPU in tests/core/kv_lazy_test.cpp).
inline size_t host_range_room(const std::map<uintptr_t, uintptr_t>& ranges, uintptr_t p, size_t bytes) {
    if (bytes == 0 || ranges.empty()) return bytes;
    const auto next = ranges.upper_bound(p);
    if (next != ranges.begin()) {
        const auto prev = std::prev(next);
        if (p < prev->second) {
            const uintptr_t rem = prev->second - p;
            return rem < bytes ? static_cast<size_t>(rem) : bytes;
        }
    }
    if (next != ranges.end()) {
        const uintptr_t gap = next->first - p;
        return gap < bytes ? static_cast<size_t>(gap) : bytes;
    }
    return bytes;
}

inline void host_range_refresh_envelope_locked(HostRangeState& s) {
    if (s.ranges.empty()) {
        s.env_lo.store((std::numeric_limits<uintptr_t>::max)(), std::memory_order_release);
        s.env_hi.store(0, std::memory_order_release);
        s.any.store(false, std::memory_order_release);
        return;
    }
    const uintptr_t lo = s.ranges.begin()->first;
    uintptr_t hi = 0;
    for (const auto& kv : s.ranges)
        if (kv.second > hi) hi = kv.second;
    s.env_lo.store(lo, std::memory_order_release);
    s.env_hi.store(hi, std::memory_order_release);
    s.any.store(true, std::memory_order_release);
}

/// Note one registered host range [begin, begin + bytes).
inline void note_registered_range(const void* begin, size_t bytes) {
    if (begin == nullptr || bytes == 0) return;
    const uintptr_t b = reinterpret_cast<uintptr_t>(begin);
    const uintptr_t max_u = (std::numeric_limits<uintptr_t>::max)();
    const uintptr_t end = bytes > max_u - b ? max_u : b + bytes;
    auto& s = host_range_state();
    std::unique_lock<std::shared_mutex> lk(s.mu);
    s.ranges[b] = end;
    host_range_refresh_envelope_locked(s);
}

/// Forget the registered range noted at `begin` (unregistered by STRATA_KV_HOST_SHRINK=1 or session teardown).
inline void forget_registered_range(const void* begin) {
    if (begin == nullptr) return;
    auto& s = host_range_state();
    std::unique_lock<std::shared_mutex> lk(s.mu);
    s.ranges.erase(reinterpret_cast<uintptr_t>(begin));
    host_range_refresh_envelope_locked(s);
}

#ifndef STRATA_HOST_RANGES_NO_GPU
/// cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream) split into pieces that each stay inside at most one
/// noted range on both source and destination. With no overlapping noted range this is one plain call with no lock.
inline cudaError_t copy_split_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    auto& st = host_range_state();
    if (!st.any.load(std::memory_order_acquire))
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);
    const uintptr_t lo = st.env_lo.load(std::memory_order_acquire);
    const uintptr_t hi = st.env_hi.load(std::memory_order_acquire);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(src);
    if (!host_range_overlaps(lo, hi, s0, bytes) && !host_range_overlaps(lo, hi, d0, bytes))
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);

    // Collect all piece lengths under one shared_lock acquisition, then issue async copies unlocked.
    constexpr size_t kInlineCap = 16;
    size_t inline_lens[kInlineCap];
    size_t inline_n = 0;
    std::vector<size_t> heap_lens;
    {
        std::shared_lock<std::shared_mutex> lk(st.mu);
        uintptr_t d = d0, s = s0;
        size_t rem = bytes;
        while (rem > 0) {
            size_t n = (std::min)(host_range_room(st.ranges, s, rem), host_range_room(st.ranges, d, rem));
            if (n == 0) n = rem;
            if (heap_lens.empty() && inline_n < kInlineCap) {
                inline_lens[inline_n++] = n;
            } else {
                if (heap_lens.empty()) heap_lens.assign(inline_lens, inline_lens + inline_n);
                heap_lens.push_back(n);
            }
            d += n;
            s += n;
            rem -= n;
        }
    }
    const size_t* lens = heap_lens.empty() ? inline_lens : heap_lens.data();
    const size_t count = heap_lens.empty() ? inline_n : heap_lens.size();
    auto* dp = static_cast<uint8_t*>(dst);
    auto* sp = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < count; ++i) {
        const size_t n = lens[i];
        const cudaError_t e = cudaMemcpyAsync(dp, sp, n, cudaMemcpyDefault, stream);
        if (e != cudaSuccess) return e;
        dp += n;
        sp += n;
    }
    return cudaSuccess;
}
#endif

}  // namespace strata::core
