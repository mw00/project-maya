// include/maya/sycl_doorbell.hpp - the SYCL port: host <-> device flag traffic that must bypass the GPU's caches.
//
// maya's CPU-expert handshake runs through host-mapped memory: the GPU copies activations, expert ids and routing
// weights into it and increments a sequence number (doorbell_publish, doorbell_ring); the CPU computes the experts
// and writes a flag; a one-thread kernel spins on that flag (doorbell_wait, wait_flag_ge). In CUDA those are
// `volatile` loads and stores, which nvcc turns into cache-bypassing accesses. A `volatile` in SYCL device code
// carries no such meaning on Intel GPUs: the spin read its first value from cache forever (Strata measured it: the
// GPU at 100% and the host never seeing the ring). The accesses that go to memory are explicit uncached read and
// write hints, so every side of the handshake goes through the functions here. (Strata's port learned this on the
// same kernels, sycl/tools/fixups.py there.)
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include "maya/sycl_queue.hpp"

namespace maya::gpuport {
using sys_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system>;

using doorbell_uncached_read = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::read_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached,
        sycl::ext::oneapi::experimental::cache_level::L1, sycl::ext::oneapi::experimental::cache_level::L3>>));

// A system-scope atomic load of host USM is still served from the GPU's cache on an Arc Pro B60 (NEO 26.31,
// oneAPI 2026.1.1; Strata's measurement): a device spin never sees the host's store and runs to its bound every
// time (bounded host/GPU ping-pong: 263 ms per round trip, 168 of 200 waits hit the bound). An explicit uncached
// L1+L3 read hint goes to memory every time: 2.4 us per round trip, 0 of 200. The acquire fence keeps the compiler
// from hoisting the load out of a spin loop.
inline uint32_t sys_load(const volatile uint32_t* p) {
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    sycl::ext::oneapi::experimental::annotated_ptr<uint32_t, doorbell_uncached_read> u(const_cast<uint32_t*>(p));
    return u[0];
}

// The same read for a flag of another 32-bit integer type: pass 21b keeps the type a poll's source used, and a
// comparison of an int flag must stay signed.
template <class T>
inline std::enable_if_t<sizeof(T) == 4 && std::is_integral_v<T> && !std::is_same_v<T, uint32_t>, T> sys_load(
    const volatile T* p) {
    return static_cast<T>(sys_load(reinterpret_cast<const volatile uint32_t*>(p)));
}

using doorbell_uncached_write = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::write_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached,
        sycl::ext::oneapi::experimental::cache_level::L1, sycl::ext::oneapi::experimental::cache_level::L3>>));

// The store side (device -> host) needs the hint too. A system-scope atomic store, even followed by a release
// fence, is served from the GPU's cache on an Arc (xe) and reaches the host only when the kernel ends (measured on
// an A770: 482 ms into a 482 ms kernel), so a host that polls mid-window never sees it. The uncached L1+L3 write
// hint reaches memory at once (44 ms, the launch latency).
inline void sys_store(volatile uint32_t* p, uint32_t v) {
    sycl::ext::oneapi::experimental::annotated_ptr<uint32_t, doorbell_uncached_write> u(const_cast<uint32_t*>(p));
    u[0] = v;
    // Ordering, not visibility: the value is already in memory. The release fence keeps a later payload store (the
    // experts' ids the host reads after the ring) after the ring, the contract the atomic store had.
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
}

// The doorbell's PAYLOAD (activations, expert ids, routing weights) is the other half: a plain store to host USM
// reaches the host only when the kernel ends on an Arc (xe), so the host would see the ring and read a stale payload.
// Same uncached hint as sys_store. On the i915 driver (Arc A-series) a plain store is in time and the hint only
// slows the publish; the hint is still correct there, so this port does not switch it off.
template <class T>
inline void sys_store_mapped(T* p, std::remove_cv_t<T> v) {
    using V = std::remove_cv_t<T>;
    sycl::ext::oneapi::experimental::annotated_ptr<V, doorbell_uncached_write> u(const_cast<V*>(p));
    u[0] = v;
}

// The other direction of the payload: host-mapped memory the device READS, the helper's answer that a copy kernel
// takes over once the doorbell rang. The source reads it through `volatile`, an access to memory; the tool's plain
// vector load is not one for host USM (the cached read sys_load is about), so it gets the same hint. A pointer the
// source declares `volatile` deduces a volatile T: the qualifier was the source's word for this access, so it is
// dropped here and the plain type comes back.
// Not for a read a loop polls: there is no fence in it, and the compiler keeps such a read's first value in a
// register. Measured 2026-11-26 on an Arc Pro B60 (G004, ahead of time and just in time alike): a spin on
// `while (sys_load_mapped(&r->seq) != need)` never saw a store the host made 20 ms into the kernel, 2 M reads in
// 44 ms (22 ns a read: nothing reached memory), on sycl::malloc_host and on uncached host memory alike; the same
// spin on sys_load saw it as soon as it was written (about 0.9 us a read). Pass 21b gives a polled read that one.
template <class T>
inline std::remove_cv_t<T> sys_load_mapped(const T* p) {
    using V = std::remove_cv_t<T>;
    sycl::ext::oneapi::experimental::annotated_ptr<const V, doorbell_uncached_read> u(const_cast<const V*>(p));
    return u[0];
}

// Device memory that other work-items change or watch: a grid barrier's counter, a split's done-flag, the partials
// another work-group published. The source reaches those through `volatile` too, and nvcc keeps a volatile load off
// its caches. An Arc (xe) does not. Measured 2026-11-25 on two Arc Pro B60s (runtime 26.40.40196, oneAPI 2026.2)
// with a 32-work-group arrive-and-poll barrier: on one card a volatile poll hung in 6 of 6 runs whose arrivals were
// staggered, and in 1 of 3 with simultaneous arrivals (the other card, the same board: 0 of 8); the same poll with a
// device-scope fence inside the loop passed on both, so the load was reading a cached line. An atomic load is served
// where the increments landed: no hang in 18 of 18 staggered polls on the two cards (device and system scope).
template <class T>
inline std::remove_cv_t<T> dev_load(const T* p) {
    using V = std::remove_cv_t<T>;
    return sycl::atomic_ref<V, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::generic_space>(*const_cast<V*>(p)).load();
}
template <class T>
inline void dev_store(T* p, std::remove_cv_t<T> v) {
    using V = std::remove_cv_t<T>;
    sycl::atomic_ref<V, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::generic_space>(*const_cast<V*>(p)).store(v);
}
// The uncached hint is not for device memory: it skips the cache level the increments land in, and a poll on it
// hung on both cards (9 of 9 runs).

// Every device spin is bounded. An unbounded spin that never sees its flag is not a hang of one process: the xe
// driver times the queue out, resets the GT node by node, and the card stays wedged until a reboot (measured twice
// in Strata's port). With a bound the failure is a wrong window instead, which the verifier's checks catch.
// ~2 M host-memory reads is a few seconds at PCIe latency.
// The bound is per device, chosen at run time: 20,000 reads on a card under the xe driver (the B-series on Linux),
// whose plan windows only spin in a failure and where a longer spin is what makes the driver reset the GT; 2,000,000
// elsewhere. On an Arc A-series (i915) the CPU computes the experts the card does not hold and the GPU waits for it
// at every layer, so those waits must be able to last: 20,000 reads there gave up early and the answer was token 0.
// MAYA_SPIN_MAX=<reads> overrides both; -DMAYA_SYCL_SPIN_MAX=<reads> (CMake) fixes one bound for every device. The
// device functions take the bound as an argument: the launchers pass spin_max(queue).
inline uint32_t spin_max(const sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, uint32_t> cache;
    const sycl::device d = q.get_device();
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(d);
    if (it != cache.end()) return it->second;
    uint32_t v;
    if (const char* e = std::getenv("MAYA_SPIN_MAX"); e && std::atol(e) > 0) v = (uint32_t) std::atol(e);
#ifdef MAYA_SYCL_SPIN_MAX
    else v = MAYA_SYCL_SPIN_MAX;
#else
    else if (intel_gpu_driver() == "xe") v = 20000u;
    else v = 2000000u;
#endif
    cache.emplace(d, v);
    return v;
}

// The bound of the engine's own waits for the host's answer (maya's `while (...) { if (clock64() - t0 > 1ll << 36)
// ...; break; }`), in reads. No clock reaches a kernel here (dev_clock64 reads zero), and spin_max is too short for
// these: their answer may be a cold read from disk, or the service thread's deepest sleep. A fenced read takes about
// 0.9 us on an Arc Pro B60 (G004: 9,600-11,700 of them in about 10 ms), so 50,000,000 are about 45 s, maya's ~60 s.
inline constexpr uint32_t wait_reads() {
    return 50000000u;
}
}  // namespace maya::gpuport
