// Project Maya - qwen4moe
//
// test_ctx_sycl.cpp - the SYCL device contexts (maya-core/sycl/q4s_ctx.h/.cpp; docs/maya-core/GPU_DESIGN.md 3.2 and
// 3.8) at run time, on the device ONEAPI_DEVICE_SELECTOR picks (the OpenCL CPU device without an Intel GPU:
// ONEAPI_DEVICE_SELECTOR=opencl:cpu), at the sub-group width of the build (-DQ4_SYCL_SG=16 or 32). Unlike the CPU
// emulation of the CUDA/HIP context (tests/maya-core/gpu/test_ctx.cpp), the SYCL runtime is asynchronous here, so a
// missing wait between queues or a copy that returns early shows up as stale bytes:
//   start     the probe passes; device facts (backend, warp, an architecture name, memory, no graphs); bad device
//             lists and launches are refused
//   memory    device, pinned and mapped allocations; out of memory throws q4::error; release waits for every queue
//             (work queued before it is done when it returns); the arena of q4_dev.h replays its addresses
//   copies    round trips of odd sizes through every memory kind on both queues; fills of odd ranges; pageable host
//             memory on either side is synchronous (the source reused at once, the destination read at once)
//   events    record, cross-queue wait, query, q4_dev_wait, free and reuse; unknown handles
//   peer      two sub-devices of the CPU device in one context: copy_peer of 64 MiB, then the destination's compute
//             queue reads it back at once (its barrier makes it wait), directly and through the bounce buffer;
//             cross-device event waits; same-device copy_peer
//   graphs    graph_begin, graph_end and graph_launch throw q4::error (SYCL steps run eagerly, 6.3)
// Build: icpx -fsycl -fno-fast-math -ffp-contract=off -DQ4_SYCL_SG=16 (and 32), linked with q4_core only (this file
// includes the context's source). Usage: q4_sycl_test_ctx_sg16 (and _sg32).

#if !defined(SYCL_LANGUAGE_VERSION)
#    error "test_ctx_sycl.cpp: compile with icpx -fsycl"
#endif

#if defined(Q4T_LINKED_LAUNCHERS)
#    include "sycl/q4s_ctx.h"
void     q4s_test_fail_next_bounce_wait(bool on);
void     q4s_test_fail_next_d2h_wait(bool on);
uint64_t q4s_test_bounce_uses_count();
uint64_t q4s_test_d2h_uses_count();
uint64_t q4s_test_bounce_retained_count();
uint64_t q4s_test_d2h_retained_count();
#else
#    include "sycl/q4s_ctx.cpp"  // the context itself, compiled in this translation unit
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

template <class F> bool throws(F && f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "  (not a q4::error: %s)\n", ex.what());
    }
    return false;
}

// the families are the backend's (G12): stubs that throw
class ctx_ops : public q4s_ops_base {
  public:
    using q4s_ops_base::q4s_ops_base;
    using q4s_ops_base::queue;
#define Q4_STUB(name, arg) \
    void name(const q4_launch &, const arg &) override { throw q4::error("family " #name " is a stub"); }
    Q4_DEV_FAMILIES(Q4_STUB)
#undef Q4_STUB
};

q4_launch on(int dev, int queue) {
    q4_launch l;
    l.dev   = dev;
    l.queue = queue;
    return l;
}

size_t n_differ(const uint8_t * a, uint8_t want, size_t n) {
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) {
        k += a[i] != want;
    }
    return k;
}

void test_start(ctx_ops & ops) {
    CHECK(ops.n_devices() >= 1);
    for (int d = 0; d < ops.n_devices(); ++d) {
        const q4_dev_info i = ops.info(d);
        std::printf("start: device %d: %s, arch %s, warp %d, %d units, %llu MB (free %llu MB), max alloc %llu MB, "
                    "lds %llu B, integrated %d\n",
                    d, i.name.c_str(), i.arch.c_str(), i.warp, i.n_cu, (unsigned long long) (i.mem_total >> 20),
                    (unsigned long long) (i.mem_free >> 20), (unsigned long long) (i.max_alloc >> 20),
                    (unsigned long long) i.lds_max, (int) i.integrated);
        CHECK(i.index == d && i.backend == "sycl" && i.warp == Q4_SYCL_SG);
        CHECK(!i.arch.empty() && i.arch.find(' ') == std::string::npos);
        CHECK(i.mem_total > 0 && i.mem_free > 0 && i.mem_free <= i.mem_total && i.max_alloc > 0 && i.lds_max > 0);
        CHECK(!i.mma_f16 && !i.mma_bf16 && !i.dot_i8);
        if (ops.queue(on(d, 0)).get_device().is_cpu()) {
            CHECK(i.integrated);
        }
    }
    CHECK(&ops.queue(on(0, q4_queue_compute)) != &ops.queue(on(0, q4_queue_copy)));
    CHECK(throws([] { ctx_ops bad(std::vector<int>{ 7 }); }));
    CHECK(throws([] { ctx_ops bad(std::vector<int>{ -1 }); }));
    CHECK(throws([] { ctx_ops dup(std::vector<int>{ 0, 0 }); }));
    CHECK(throws([] { ctx_ops none(q4s_devices{}); }));
    CHECK(throws([&] { ops.sync(on(ops.n_devices(), 0)); }));
    CHECK(throws([&] { ops.sync(on(0, 2)); }));
    CHECK(throws([&] { ops.info(-1); }));
}

void test_memory(ctx_ops & ops) {
    for (q4_mem k : { q4_mem::device, q4_mem::host_pinned, q4_mem::host_mapped }) {
        void * p = ops.alloc(0, 4097, k);
        CHECK(p != nullptr && reinterpret_cast<uintptr_t>(p) % 256 == 0);
        ops.release(0, p, k);
    }
    ops.release(0, nullptr, q4_mem::device);
    CHECK(throws([&] { ops.alloc(0, (size_t) 1 << 62, q4_mem::device); }));

    // release waits for the work queued before it, on every queue (sycl::free alone does not)
    {
        const size_t n   = (size_t) 64 << 20;
        void *       a   = ops.alloc(0, n, q4_mem::device);
        void *       b   = ops.alloc(0, n, q4_mem::host_pinned);
        void *       tmp = ops.alloc(0, 256, q4_mem::device);
        int          done_before = 0, done_after = 0;
        for (int rep = 0; rep < 4; ++rep) {
            ops.fill(on(0, q4_queue_compute), a, rep, n);
            ops.copy(on(0, q4_queue_copy), b, a, n);  // unordered with the fill; only the release orders them
            const int e1 = ops.event_record(on(0, q4_queue_compute));
            const int e2 = ops.event_record(on(0, q4_queue_copy));
            done_before += ops.event_done(e1) && ops.event_done(e2);
            ops.release(0, tmp, q4_mem::device);
            done_after += ops.event_done(e1) && ops.event_done(e2);
            tmp = ops.alloc(0, 256, q4_mem::device);
            ops.event_free(e1);
            ops.event_free(e2);
        }
        CHECK(done_after == 4);
        std::printf("memory: device, pinned and mapped; out of memory refused; release waited for both queues 4 of 4 "
                    "times (queued work already done before it: %d of 4)\n",
                    done_before);
        ops.release(0, tmp, q4_mem::device);
        ops.release(0, b, q4_mem::host_pinned);
        ops.release(0, a, q4_mem::device);
    }

    // the arena: the same addresses after a reset, alignments up to 4096
    {
        q4_arena            ar(ops, 0, q4_mem::device, 1 << 20);
        std::vector<void *> first, second;
        const uint64_t      sizes[]  = { 1, 3, 255, 4097, 1 << 19, 1 << 21, 17 };
        const uint64_t      aligns[] = { 1, 2, 256, 4096, 16, 64, 8 };
        for (int i = 0; i < 7; ++i) {
            first.push_back(ar.take(sizes[i], aligns[i]));
            CHECK((reinterpret_cast<uintptr_t>(first.back()) & (aligns[i] - 1)) == 0);
        }
        ar.reset();
        for (int i = 0; i < 7; ++i) {
            second.push_back(ar.take(sizes[i], aligns[i]));
        }
        CHECK(first == second);
        CHECK(throws([&] { ar.take(8, 3); }));
        CHECK(throws([&] { ar.take(8, 8192); }));
    }
}

void test_copies(ctx_ops & ops) {
    std::mt19937 rng(5);
    int          n_trips = 0;
    for (q4_mem k : { q4_mem::device, q4_mem::host_pinned, q4_mem::host_mapped }) {
        for (size_t n : { (size_t) 1, (size_t) 3, (size_t) 4097, ((size_t) 1 << 20) + 7 }) {
            for (int q = 0; q < q4_n_queues; ++q) {
                std::vector<uint8_t> src(n), back(n, 0);
                for (uint8_t & b : src) {
                    b = (uint8_t) rng();
                }
                void * a = ops.alloc(0, n, q4_mem::device);
                void * b = ops.alloc(0, n, k);
                ops.copy(on(0, q), a, src.data(), n);
                ops.copy(on(0, q), b, a, n);
                ops.copy(on(0, q), back.data(), b, n);
                ops.sync(on(0, q));
                CHECK(std::memcmp(src.data(), back.data(), n) == 0);
                if (n > 2) {
                    ops.fill(on(0, q), static_cast<uint8_t *>(b) + 1, 0x5a, n - 2);
                    ops.copy(on(0, q), back.data(), b, n);
                    ops.sync(on(0, q));
                    CHECK(back[0] == src[0] && back[n - 1] == src[n - 1] && n_differ(back.data() + 1, 0x5a, n - 2) == 0);
                }
                ops.release(0, a, q4_mem::device);
                ops.release(0, b, k);
                ++n_trips;
            }
        }
    }
    ops.copy(on(0, 0), nullptr, nullptr, 0);  // empty copies and fills are no-ops
    ops.fill(on(0, 0), nullptr, 0, 0);

    // pageable host memory on either side: synchronous (q4_dev.h); the SYCL runtime alone would return early
    const size_t n       = (size_t) 16 << 20;
    int          bad_h2d = 0, bad_d2h = 0, bad_fill = 0;
    void *       a       = ops.alloc(0, n, q4_mem::device);
    for (int rep = 0; rep < 8; ++rep) {
        const int            q = rep & 1;
        std::vector<uint8_t> host(n, 1), back(n, 0);
        ops.copy(on(0, q), a, host.data(), n);
        std::memset(host.data(), 2, n);  // the source reused at once
        ops.copy(on(0, q), back.data(), a, n);
        bad_h2d += n_differ(back.data(), 1, n) != 0;  // the destination read at once
        ops.fill(on(0, q), a, 3, n);
        ops.copy(on(0, q), back.data(), a, n);
        bad_d2h += n_differ(back.data(), 3, n) != 0;
        ops.fill(on(0, q), back.data(), 9, n);  // a fill of pageable memory, read at once
        bad_fill += n_differ(back.data(), 9, n) != 0;
    }
    ops.release(0, a, q4_mem::device);
    CHECK(bad_h2d == 0 && bad_d2h == 0 && bad_fill == 0);
    std::printf("copies: %d round trips (1, 3, 4097 and 1 MiB + 7 bytes; device, pinned and mapped; both queues) with "
                "fills; pageable memory, 8 runs of 16 MiB: source reused at once %d wrong, destination read at once %d "
                "wrong, fill read at once %d wrong\n",
                n_trips, bad_h2d, bad_d2h, bad_fill);
}

void test_events(ctx_ops & ops) {
    const size_t         n = (size_t) 4 << 20;
    std::vector<uint8_t> src(n, 7), back(n, 0);
    void *               a = ops.alloc(0, n, q4_mem::device);
    void *               b = ops.alloc(0, n, q4_mem::device);
    const int            live0 = ops.live_events();
    ops.copy(on(0, q4_queue_copy), a, src.data(), n);
    const int e1 = ops.event_record(on(0, q4_queue_copy));
    ops.event_wait(on(0, q4_queue_compute), e1);  // the compute queue waits for the upload
    ops.copy(on(0, q4_queue_compute), b, a, n);
    ops.copy(on(0, q4_queue_compute), back.data(), b, n);
    const int e2 = ops.event_record(on(0, q4_queue_compute));
    q4_dev_wait(ops, e2);
    CHECK(ops.event_done(e2) && ops.event_done(e1));
    CHECK(n_differ(back.data(), 7, n) == 0);
    CHECK(ops.live_events() == live0 + 2);
    ops.event_free(e1);
    ops.event_free(e2);
    ops.event_free(e2);  // twice: ignored
    ops.event_free(-5);
    CHECK(ops.live_events() == live0);
    for (int i = 0; i < 100; ++i) {
        const int e = ops.event_record(on(0, i & 1));
        q4_dev_wait(ops, e);
        ops.event_free(e);
    }
    CHECK(ops.live_events() == live0);
    CHECK(throws([&] { ops.event_done(123456); }));
    CHECK(throws([&] { ops.event_wait(on(0, 0), 12345); }));
    ops.release(0, a, q4_mem::device);
    ops.release(0, b, q4_mem::device);
    std::printf("events: record, cross-queue wait, query, q4_dev_wait, 100 reuse cycles, unknown handles refused\n");
}

void test_graphs(ctx_ops & ops) {
    if (!ops.info(0).graphs) {
        CHECK(throws([&] { ops.graph_begin(on(0, 0)); }));
        CHECK(throws([&] { ops.graph_end(on(0, 0)); }));
        CHECK(throws([&] { ops.graph_launch(on(0, 0), 0); }));
        ops.graph_free(0);  // nothing to free: ignored
    } else {
        uint8_t * a = static_cast<uint8_t *>(ops.alloc(0, 256, q4_mem::device));
        uint8_t * b = static_cast<uint8_t *>(ops.alloc(0, 256, q4_mem::device));
        ops.fill(on(0, 0), a, 0x5a, 256);
        ops.fill(on(0, 0), b, 0x00, 256);
        ops.sync(on(0, 0));
        ops.graph_begin(on(0, 0));
        ops.copy(on(0, 0), b, a, 256);
        const int g = ops.graph_end(on(0, 0));
        ops.graph_launch(on(0, 0), g);
        ops.sync(on(0, 0));
        std::vector<uint8_t> h(256, 0);
        ops.copy(on(0, 0), h.data(), b, 256);
        CHECK(h[0] == 0x5a && h[255] == 0x5a);
        ops.graph_free(g);
        ops.release(0, a, q4_mem::device);
        ops.release(0, b, q4_mem::device);
    }
    alignas(16) unsigned char none[64] = {};
    CHECK(throws([&] { ops.attn(on(0, 0), *reinterpret_cast<const q4a_attn *>(none)); }));
}

// two sub-devices of one CPU device in one context: the destination's compute queue must wait for a peer copy
void test_peer() {
    sycl::device              root;
    std::vector<sycl::device> subs;
    try {
        root              = sycl::device(sycl::cpu_selector_v);  // none when ONEAPI_DEVICE_SELECTOR shows only a GPU
        const unsigned cu = root.get_info<sycl::info::device::max_compute_units>();
        if (cu >= 2) {
            subs = root.create_sub_devices<sycl::info::partition_property::partition_equally>(cu / 2);
        }
    } catch (const sycl::exception & ex) {
        std::printf("peer: skipped (no CPU device, or it cannot be partitioned: %s)\n", ex.what());
        return;
    }
    if (subs.size() < 2) {
        std::printf("peer: skipped (fewer than 2 sub-devices)\n");
        return;
    }
    subs.resize(2);
    ctx_ops ops(q4s_devices{ subs });
    CHECK(ops.n_devices() == 2);
    // CPU sub-devices have no peer access (OpenCL): both rounds below then go through the bounce buffer
    const bool peer01 = ops.peer_access(0, 1);
    CHECK(ops.peer_access(0, 0) && ops.peer_access(1, 0) == peer01);

    const size_t n    = ((size_t) 64 << 20) + 3;
    void *       d0   = ops.alloc(0, n, q4_mem::device);
    void *       d1   = ops.alloc(1, n, q4_mem::device);
    auto *       h    = static_cast<uint8_t *>(ops.alloc(1, n, q4_mem::host_pinned));
    int          bad  = 0;
    int          runs = 0;
    for (int staged = 0; staged < 2; ++staged) {
        ops.stage_peer_copies(staged != 0);
        CHECK(ops.peer_access(0, 1) == (peer01 && staged == 0));
        for (int rep = 0; rep < 3; ++rep, ++runs) {
            const uint8_t v = (uint8_t) (16 * staged + rep + 1);
            ops.fill(on(0, q4_queue_compute), d0, v, n);
            ops.fill(on(1, q4_queue_compute), d1, 0, n);
            ops.sync(on(1, q4_queue_compute));
            ops.copy_peer(1, d1, 0, d0, n);  // after the fill on device 0's compute queue
            ops.copy(on(1, q4_queue_compute), h, d1, n);  // device 1's compute queue, at once
            ops.sync(on(1, q4_queue_compute));
            bad += n_differ(h, v, n) != 0;
        }
    }
    ops.stage_peer_copies(false);
    CHECK(bad == 0);

    // the other way, a same-device copy_peer, and an event of one device waited for by the other
    ops.fill(on(1, q4_queue_compute), d1, 0x33, n);
    ops.copy_peer(0, d0, 1, d1, n);
    // disjoint ranges (overlapping copies are not asked: OpenCL refuses them, CL_MEM_COPY_OVERLAP)
    ops.copy_peer(0, static_cast<uint8_t *>(d0) + 1000, 0, static_cast<uint8_t *>(d0) + 1, 16);
    ops.copy(on(0, q4_queue_compute), h, d0, n);
    ops.sync(on(0, q4_queue_compute));
    CHECK(n_differ(h, 0x33, n) == 0);
    // device 0 fills the pinned buffer (host memory both devices use); device 1 copies it after the event
    ops.fill(on(0, q4_queue_copy), h, 0x44, n);
    const int e = ops.event_record(on(0, q4_queue_copy));
    ops.event_wait(on(1, q4_queue_compute), e);
    ops.copy(on(1, q4_queue_compute), d1, h, n);
    ops.copy(on(1, q4_queue_compute), h, d1, n);
    ops.sync(on(1, q4_queue_compute));
    CHECK(n_differ(h, 0x44, n) == 0);
    ops.event_free(e);
    CHECK(ops.live_events() == 0);
    ops.release(1, h, q4_mem::host_pinned);
    ops.release(1, d1, q4_mem::device);
    ops.release(0, d0, q4_mem::device);
    std::printf("peer: 2 sub-devices of %s: %d copies of %zu bytes read back at once on the destination (%s): %d "
                "wrong; the reverse direction, same-device and cross-device event waits pass\n",
                root.get_info<sycl::info::device::name>().c_str(), runs, n,
                peer01 ? "3 direct, 3 through the bounce buffer" : "no peer access: all through the bounce buffer",
                bad);
}

void test_h2d_ring_and_usm_ranges(ctx_ops & ops) {
    // P0.2 + F0.4 + P1.3 + F2.1:
    //  1. Direct USM range map invariants (adjacent, duplicate, overlap, gap-crossing, overflow, double-retire).
    //  2. Concurrent retirement race on the same USM pointer (exactly one succeeds, one throws).
    //  3. Foreign device USM fill MUST throw (F0.4); foreign host USM fill MUST succeed with pin held.
    //  4. Fresh context with force_h2d_single_half(true) BEFORE first allocation -> assert h2d_allocated_halves == 1.
    //  5. Hold queue A while queue B wraps twice across distinct patterns, on both 2-half and fresh 1-half contexts.
    //  6. Inject failed wait on wrap -> verify throw + quarantine + subsequent direct sync fallback succeeds!
    ops.test_usm_range_invariants();

    constexpr size_t kHalf = 8u << 20;
    std::vector<uint8_t> src_a1(kHalf, 0xA1u);
    std::vector<uint8_t> src_b1(kHalf, 0xB2u);
    std::vector<uint8_t> src_b2(kHalf, 0xC3u);
    std::vector<uint8_t> src_b3(kHalf, 0xD4u);
    std::vector<uint8_t> dst_check(kHalf, 0u);

    // Contract check: device_ptr() returns non-null for host_mapped USM and nullptr for pageable host memory.
    void * hm = ops.alloc(0, 4096, q4_mem::host_mapped);
    CHECK(ops.device_ptr(hm) != nullptr);
    CHECK(ops.device_ptr(src_a1.data()) == nullptr);
    CHECK(ops.device_ptr(nullptr) == nullptr);
    ops.release(0, hm, q4_mem::host_mapped);

    // P1.3: Synchronized concurrent retirement race on the same USM allocation (arrival barrier ensures both
    // threads contend simultaneously; exactly one wins, the other fails cleanly).
    {
        void * d_race = ops.alloc(0, 4096, q4_mem::device);
        std::atomic<int> arrived{0};
        std::atomic<int> go{0};
        std::atomic<int> ok_cnt{0};
        std::atomic<int> err_cnt{0};
        auto racer = [&]() {
            arrived.fetch_add(1, std::memory_order_acq_rel);
            while (go.load(std::memory_order_acquire) == 0) {
                std::this_thread::yield();
            }
            try {
                ops.release(0, d_race, q4_mem::device);
                ok_cnt.fetch_add(1);
            } catch (const std::exception &) {
                err_cnt.fetch_add(1);
            }
        };
        std::thread t1(racer), t2(racer);
        while (arrived.load(std::memory_order_acquire) < 2) {
            std::this_thread::yield();
        }
        go.store(1, std::memory_order_release);
        t1.join();
        t2.join();
        CHECK(ok_cnt.load() == 1 && err_cnt.load() == 1);
    }

    // P1.3: Failed wait and failed physical free MUST retain usm_ranges record and live_device_bytes until retry succeeds!
    {
        const size_t bytes_before = ops.live_device_bytes(0);
        void * d_ret = ops.alloc(0, 65536, q4_mem::device);
        CHECK(ops.usm_is_tracked(d_ret));
        CHECK(ops.live_device_bytes(0) == bytes_before + 65536u);
        ops.fail_next_release_wait(true);
        CHECK(throws([&] { ops.release(0, d_ret, q4_mem::device); }));
        CHECK(ops.usm_is_tracked(d_ret));
        CHECK(ops.live_device_bytes(0) == bytes_before + 65536u);
        ops.fail_next_release_free(true);
        CHECK(throws([&] { ops.release(0, d_ret, q4_mem::device); }));
        CHECK(ops.usm_is_tracked(d_ret));
        CHECK(ops.live_device_bytes(0) == bytes_before + 65536u);
        // Clean retry must now retire the allocation and reclaim byte accounting!
        ops.release(0, d_ret, q4_mem::device);
        CHECK(!ops.usm_is_tracked(d_ret));
        CHECK(ops.live_device_bytes(0) == bytes_before);
    }

    // F0.4 + F2.1: Foreign device USM vs foreign host USM across independent q4s_ops_base instances,
    // gating owner queue completion AND owner retirement during the foreign fill write!
    {
        ctx_ops other_ops(std::vector<int>{});
        void *  foreign_dev  = other_ops.alloc(0, 4096, q4_mem::device);
        void *  foreign_host = other_ops.alloc(0, 4096, q4_mem::host_pinned);
        std::memset(foreign_host, 0x11, 4096);
        // Foreign device-only allocation MUST be rejected via shared process-wide registry!
        CHECK(throws([&] { ops.fill(on(0, q4_queue_compute), foreign_dev, 0x5A, 4096); }));

        // Gate other_ops's compute queue with a host_task so ops.fill() pins foreign_host and blocks on
        // other_ops's queue while other_ops.release() concurrently attempts retirement!
        std::atomic<bool> owner_gate{false};
        std::atomic<bool> owner_entered{false};
        std::atomic<bool> fill_done{false};
        std::atomic<bool> rel_done{false};
        std::atomic<int>  conc_err{0};
        {
            sycl::queue & q_other = other_ops.queue(on(0, q4_queue_compute));
            q_other.submit([&](sycl::handler & h) {
                h.host_task([&] {
                    owner_entered.store(true, std::memory_order_release);
                    while (!owner_gate.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                });
            });
            q_other.memset(foreign_host, 0x22, 4096);
        }
        while (!owner_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::thread t_fill([&]() {
            try {
                ops.fill(on(0, q4_queue_compute), foreign_host, 0x5A, 4096);
                if (n_differ(static_cast<const uint8_t *>(foreign_host), 0x5Au, 4096) != 0) {
                    conc_err.fetch_add(1);
                }
                fill_done.store(true, std::memory_order_release);
            } catch (...) {
                conc_err.fetch_add(1);
                fill_done.store(true, std::memory_order_release);
            }
        });
        // Give t_fill a moment to acquire the shared pin and block on other_ops's queue, then start owner release.
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        CHECK(!fill_done.load(std::memory_order_acquire));
        std::thread t_rel([&]() {
            try {
                other_ops.release(0, foreign_host, q4_mem::host_pinned);
                rel_done.store(true, std::memory_order_release);
            } catch (...) {
                conc_err.fetch_add(1);
                rel_done.store(true, std::memory_order_release);
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        // Neither fill nor release may have completed while owner_gate holds other_ops's queue!
        CHECK(!fill_done.load(std::memory_order_acquire));
        CHECK(!rel_done.load(std::memory_order_acquire));
        owner_gate.store(true, std::memory_order_release);
        t_fill.join();
        t_rel.join();
        CHECK(conc_err.load() == 0);
        CHECK(fill_done.load(std::memory_order_acquire) && rel_done.load(std::memory_order_acquire));

        // Foreign host USM copy across instances (matching-context queue or host leg, never mismatched queue/bounce).
        void * foreign_host2 = other_ops.alloc(0, 4096, q4_mem::host_pinned);
        void * local_dev     = ops.alloc(0, 4096, q4_mem::device);
        std::memset(foreign_host2, 0x6B, 4096);
        ops.copy(on(0, q4_queue_compute), local_dev, foreign_host2, 4096);
        std::vector<uint8_t> rd_fh(4096, 0u);
        ops.copy(on(0, q4_queue_compute), rd_fh.data(), local_dev, 4096);
        CHECK(n_differ(rd_fh.data(), 0x6Bu, 4096) == 0);
        ops.release(0, local_dev, q4_mem::device);
        other_ops.release(0, foreign_host2, q4_mem::host_pinned);
        other_ops.release(0, foreign_dev, q4_mem::device);
    }

    // P0.2 + F2.1: Deterministically hold queue A blocked via a gated host_task while queue B wraps twice
    // across 3 distinct 8 MiB payloads (on both 2-half context ops AND fresh 1-half context ops1)!
    auto run_wrap_test = [&](ctx_ops & cur_ops, int expect_halves) {
        void * d_a1 = cur_ops.alloc(0, kHalf, q4_mem::device);
        void * d_b1 = cur_ops.alloc(0, kHalf, q4_mem::device);
        void * d_b2 = cur_ops.alloc(0, kHalf, q4_mem::device);
        void * d_b3 = cur_ops.alloc(0, kHalf, q4_mem::device);

        std::atomic<bool> gate_a{false};
        std::atomic<bool> entered_a{false};
        {
            sycl::queue & q_a = cur_ops.queue(on(0, q4_queue_compute));
            q_a.submit([&](sycl::handler & h) {
                h.host_task([&] {
                    entered_a.store(true, std::memory_order_release);
                    while (!gate_a.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                });
            });
        }
        while (!entered_a.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        cur_ops.copy(on(0, q4_queue_compute), d_a1, src_a1.data(), kHalf);
        const int ev_a = cur_ops.event_record(on(0, q4_queue_compute));
        // Queue A is guaranteed blocked behind gate_a while queue B performs 3 copies (2 wraps)!
        CHECK(!cur_ops.event_done(ev_a));
        cur_ops.copy(on(0, q4_queue_copy), d_b1, src_b1.data(), kHalf);
        cur_ops.copy(on(0, q4_queue_copy), d_b2, src_b2.data(), kHalf);
        cur_ops.copy(on(0, q4_queue_copy), d_b3, src_b3.data(), kHalf);
        cur_ops.sync(on(0, q4_queue_copy));
        // Queue A MUST STILL be blocked even after queue B finished both wraps!
        CHECK(!cur_ops.event_done(ev_a));
        gate_a.store(true, std::memory_order_release);

        CHECK(cur_ops.h2d_allocated_halves(0, q4_queue_compute) == expect_halves);
        CHECK(cur_ops.h2d_allocated_halves(0, q4_queue_copy)    == expect_halves);

        cur_ops.sync(on(0, q4_queue_compute));
        cur_ops.event_free(ev_a);

        cur_ops.copy(on(0, q4_queue_compute), dst_check.data(), d_a1, kHalf);
        CHECK(n_differ(dst_check.data(), 0xA1u, kHalf) == 0);
        cur_ops.copy(on(0, q4_queue_copy),    dst_check.data(), d_b1, kHalf);
        CHECK(n_differ(dst_check.data(), 0xB2u, kHalf) == 0);
        cur_ops.copy(on(0, q4_queue_copy),    dst_check.data(), d_b2, kHalf);
        CHECK(n_differ(dst_check.data(), 0xC3u, kHalf) == 0);
        cur_ops.copy(on(0, q4_queue_copy),    dst_check.data(), d_b3, kHalf);
        CHECK(n_differ(dst_check.data(), 0xD4u, kHalf) == 0);

        cur_ops.release(0, d_b3, q4_mem::device);
        cur_ops.release(0, d_b2, q4_mem::device);
        cur_ops.release(0, d_b1, q4_mem::device);
        cur_ops.release(0, d_a1, q4_mem::device);
    };

    // 2-half mode on main context:
    run_wrap_test(ops, 2);

    // Fresh context configured for 1-half mode BEFORE any H2D ring allocation!
    {
        ctx_ops ops1(std::vector<int>{});
        ops1.force_h2d_single_half(true);
        run_wrap_test(ops1, 1);

        // Inject failed wait on next H2D ring wrap -> must throw, quarantine ring, and fall back to direct sync copy!
        void * d_q = ops1.alloc(0, 65536, q4_mem::device);
        std::vector<uint8_t> p2(65536, 0x88u);
        std::vector<uint8_t> p3(65536, 0x99u);
        std::vector<uint8_t> rd(65536, 0u);
        // Fill half 0 to exact end (kHalf) so next copy wraps and hits wait_and_throw().
        void * d_fill = ops1.alloc(0, kHalf, q4_mem::device);
        ops1.copy(on(0, q4_queue_compute), d_fill, src_a1.data(), kHalf);
        ops1.fail_next_h2d_wait(true);
        CHECK(throws([&] { ops1.copy(on(0, q4_queue_compute), d_q, p2.data(), p2.size()); }));
        CHECK(ops1.h2d_ring_quarantined(0, q4_queue_compute));
        // Subsequent pageable H2D copy must still succeed cleanly via direct sync fallback!
        ops1.copy(on(0, q4_queue_compute), d_q, p3.data(), p3.size());
        ops1.copy(on(0, q4_queue_compute), rd.data(), d_q, rd.size());
        CHECK(n_differ(rd.data(), 0x99u, rd.size()) == 0);
        ops1.release(0, d_fill, q4_mem::device);
        ops1.release(0, d_q, q4_mem::device);
    }

    // P0.2: Uncertain ring half on failed submit + failed destroy waits MUST be retained (never sycl::free'd)!
    {
        const uint64_t retained_before = q4s_ops_base::h2d_retained_halves_count();
        {
            ctx_ops ops_uncertain(std::vector<int>{});
            ops_uncertain.force_h2d_single_half(true);
            void * d_u = ops_uncertain.alloc(0, 65536, q4_mem::device);
            std::vector<uint8_t> pu(65536, 0x55u);
            ops_uncertain.fail_h2d_destroy_waits(true);
            ops_uncertain.fail_next_h2d_submit(true);
            CHECK(throws([&] { ops_uncertain.copy(on(0, q4_queue_compute), d_u, pu.data(), pu.size()); }));
            // Inject failed release drain wait too so no successful queue drain occurs before teardown!
            ops_uncertain.fail_next_release_wait(true);
            CHECK(throws([&] { ops_uncertain.release(0, d_u, q4_mem::device); }));
        }
        CHECK(q4s_ops_base::h2d_retained_halves_count() > retained_before);
    }

    // P0.2: cs.d2h_buf runtime reuse-after-failed-wait + cross-queue teardown-guard tests!
    {
        struct ResetTestFaults {
            ~ResetTestFaults() {
                q4s_test_fail_next_d2h_wait(false);
                q4s_test_fail_next_bounce_wait(false);
            }
        } reset_faults;

        const uint64_t d2h_ret_before = q4s_test_d2h_retained_count();
        {
            ctx_ops ops_d2h(std::vector<int>{});
            void *  d1 = ops_d2h.alloc(0, 4096, q4_mem::device);
            void *  d2 = ops_d2h.alloc(0, 4096, q4_mem::device);
            ops_d2h.fill(on(0, q4_queue_compute), d1, 0x31, 4096);
            ops_d2h.fill(on(0, q4_queue_copy),    d2, 0x42, 4096);
            ops_d2h.sync(on(0, q4_queue_compute));
            ops_d2h.sync(on(0, q4_queue_copy));

            std::vector<uint8_t> out1(4096, 0u), out2(4096, 0u), out3(4096, 0u);
            const uint64_t u0 = q4s_test_d2h_uses_count();
            ops_d2h.copy(on(0, q4_queue_compute), out1.data(), d1, 4096);
            CHECK(q4s_test_d2h_uses_count() == u0 + 1u);
            CHECK(n_differ(out1.data(), 0x31u, 4096) == 0);

            // Inject failed wait on cs.d2h_buf on q4_queue_compute -> must throw and permanently quarantine cs.d2h_buf.
            q4s_test_fail_next_d2h_wait(true);
            CHECK(throws([&] { ops_d2h.copy(on(0, q4_queue_compute), out1.data(), d1, 4096); }));
            const uint64_t u_after_fail = q4s_test_d2h_uses_count();
            CHECK(u_after_fail == u0 + 2u);

            // Subsequent pageable D2H on ANOTHER queue in the same ctx_slot (q4_queue_copy) must NOT reuse cs.d2h_buf
            // and must NOT clear d2h_uncertain, falling back cleanly to direct sync copy!
            ops_d2h.copy(on(0, q4_queue_copy), out2.data(), d2, 4096);
            CHECK(q4s_test_d2h_uses_count() == u_after_fail);
            CHECK(n_differ(out2.data(), 0x42u, 4096) == 0);

            // Subsequent pageable D2H on q4_queue_compute must ALSO never reuse cs.d2h_buf!
            ops_d2h.copy(on(0, q4_queue_compute), out3.data(), d2, 4096);
            CHECK(q4s_test_d2h_uses_count() == u_after_fail);
            CHECK(n_differ(out3.data(), 0x42u, 4096) == 0);

            // Physically finish GPU queues before enabling destroy-wait failure so hardware is idle while
            // teardown sees ctx_all_drained[ci] == false and MUST retain uncertain cs.d2h_buf!
            ops_d2h.sync(on(0, q4_queue_compute));
            ops_d2h.sync(on(0, q4_queue_copy));
            ops_d2h.release(0, d2, q4_mem::device);
            ops_d2h.release(0, d1, q4_mem::device);
            ops_d2h.fail_h2d_destroy_waits(true);
        }
        CHECK(q4s_test_d2h_retained_count() == d2h_ret_before + 1u);

        // Clean teardown (ctx_all_drained[ci] == true) frees uncertain cs.d2h_buf cleanly without incrementing retained.
        const uint64_t d2h_ret_clean = q4s_test_d2h_retained_count();
        {
            ctx_ops ops_d2h_clean(std::vector<int>{});
            void *  d1 = ops_d2h_clean.alloc(0, 4096, q4_mem::device);
            ops_d2h_clean.fill(on(0, q4_queue_compute), d1, 0x53, 4096);
            ops_d2h_clean.sync(on(0, q4_queue_compute));
            std::vector<uint8_t> out(4096, 0u);
            q4s_test_fail_next_d2h_wait(true);
            CHECK(throws([&] { ops_d2h_clean.copy(on(0, q4_queue_compute), out.data(), d1, 4096); }));
            ops_d2h_clean.copy(on(0, q4_queue_copy), out.data(), d1, 4096);
            CHECK(n_differ(out.data(), 0x53u, 4096) == 0);
            ops_d2h_clean.release(0, d1, q4_mem::device);
        }
        CHECK(q4s_test_d2h_retained_count() == d2h_ret_clean);
    }

    // P0.2: cs.bounce runtime reuse-after-failed-wait + cross-queue teardown-guard tests (both staged_endpoints and staged)!
    {
        struct ResetTestFaults {
            ~ResetTestFaults() {
                q4s_test_fail_next_d2h_wait(false);
                q4s_test_fail_next_bounce_wait(false);
            }
        } reset_faults;

        // (a) staged_endpoints: failed wait on q4_queue_compute permanently disables cs.bounce; cross-queue call on
        //     q4_queue_copy fails closed for foreign host USM, falls back cleanly for plain pageable host, NEVER reuses
        //     cs.bounce, and NEVER clears bounce_uncertain before teardown!
        const uint64_t b_ret_before = q4s_test_bounce_retained_count();
        {
            ctx_ops ops_b(std::vector<int>{});
            ctx_ops ops_for(std::vector<int>{});
            void *  d_dev  = ops_b.alloc(0, 4096, q4_mem::device);
            void *  h_for  = ops_for.alloc(0, 4096, q4_mem::host_pinned);
            std::memset(h_for, 0x6A, 4096);
            std::vector<uint8_t> pg1(4096, 0x71u), pg2(4096, 0x77u), pg_rd(4096, 0u);

            const uint64_t bu0 = q4s_test_bounce_uses_count();
            ops_b.handoff_peer(0, d_dev, 0, pg1.data(), 4096, q4_queue_compute, q4_queue_compute);
            CHECK(q4s_test_bounce_uses_count() == bu0 + 1u);

            // Inject failed wait on cs.bounce on q4_queue_compute -> must throw and permanently quarantine cs.bounce.
            q4s_test_fail_next_bounce_wait(true);
            CHECK(throws([&] { ops_b.handoff_peer(0, d_dev, 0, pg1.data(), 4096, q4_queue_compute, q4_queue_compute); }));
            const uint64_t bu_after_fail = q4s_test_bounce_uses_count();
            CHECK(bu_after_fail == bu0 + 2u);

            // Cross-context foreign host USM on ANOTHER queue (q4_queue_copy) must fail closed without reusing cs.bounce!
            CHECK(throws([&] { ops_b.copy(on(0, q4_queue_copy), d_dev, h_for, 4096); }));
            CHECK(q4s_test_bounce_uses_count() == bu_after_fail);
            CHECK(throws([&] { ops_b.copy(on(0, q4_queue_copy), h_for, d_dev, 4096); }));
            CHECK(q4s_test_bounce_uses_count() == bu_after_fail);

            // Plain pageable host H2D and D2H via handoff_peer on q4_queue_copy fall back cleanly without reusing cs.bounce
            // and without clearing bounce_uncertain!
            ops_b.handoff_peer(0, d_dev, 0, pg2.data(), 4096, q4_queue_copy, q4_queue_copy);
            CHECK(q4s_test_bounce_uses_count() == bu_after_fail);
            ops_b.handoff_peer(0, pg_rd.data(), 0, d_dev, 4096, q4_queue_copy, q4_queue_copy);
            CHECK(q4s_test_bounce_uses_count() == bu_after_fail);
            CHECK(n_differ(pg_rd.data(), 0x77u, 4096) == 0);

            ops_b.sync(on(0, q4_queue_compute));
            ops_b.sync(on(0, q4_queue_copy));
            ops_for.release(0, h_for, q4_mem::host_pinned);
            ops_b.release(0, d_dev, q4_mem::device);
            ops_b.fail_h2d_destroy_waits(true);
        }
        CHECK(q4s_test_bounce_retained_count() == b_ret_before + 1u);

        // (b) staged() via copy_peer with stage_peer_copies(true): failed wait permanently disables cs.bounce and
        //     subsequent peer copies in BOTH directions fail closed without reusing cs.bounce, retaining on failed teardown!
        const uint64_t b_ret_peer = q4s_test_bounce_retained_count();
        {
            const sycl::device d0 = ops.queue(on(0, q4_queue_compute)).get_device();
            ctx_ops ops_peer(q4s_devices{ {d0, d0}, false });
            ops_peer.stage_peer_copies(true);
            void * p0 = ops_peer.alloc(0, 4096, q4_mem::device);
            void * p1 = ops_peer.alloc(1, 4096, q4_mem::device);
            ops_peer.fill(on(0, q4_queue_compute), p0, 0x81, 4096);
            ops_peer.fill(on(1, q4_queue_compute), p1, 0x82, 4096);
            ops_peer.sync(on(0, q4_queue_compute));
            ops_peer.sync(on(1, q4_queue_compute));

            const uint64_t bu0 = q4s_test_bounce_uses_count();
            q4s_test_fail_next_bounce_wait(true);
            CHECK(throws([&] { ops_peer.copy_peer(1, p1, 0, p0, 4096); }));
            const uint64_t bu_after_fail = q4s_test_bounce_uses_count();
            CHECK(bu_after_fail == bu0 + 1u);

            // Subsequent staged peer copies in both directions MUST fail closed without reusing cs.bounce!
            CHECK(throws([&] { ops_peer.copy_peer(1, p1, 0, p0, 4096); }));
            CHECK(q4s_test_bounce_uses_count() == bu_after_fail);
            CHECK(throws([&] { ops_peer.copy_peer(0, p0, 1, p1, 4096); }));
            CHECK(q4s_test_bounce_uses_count() == bu_after_fail);

            ops_peer.sync(on(0, q4_queue_compute));
            ops_peer.sync(on(1, q4_queue_compute));
            ops_peer.release(1, p1, q4_mem::device);
            ops_peer.release(0, p0, q4_mem::device);
            ops_peer.fail_h2d_destroy_waits(true);
        }
        CHECK(q4s_test_bounce_retained_count() > b_ret_peer);

        // Clean teardown (ctx_all_drained[ci] == true) frees uncertain cs.bounce cleanly without incrementing retained.
        const uint64_t b_ret_clean = q4s_test_bounce_retained_count();
        {
            ctx_ops ops_b_clean(std::vector<int>{});
            void *  d_dev = ops_b_clean.alloc(0, 4096, q4_mem::device);
            std::vector<uint8_t> pg(4096, 0x91u);
            q4s_test_fail_next_bounce_wait(true);
            CHECK(throws([&] { ops_b_clean.handoff_peer(0, d_dev, 0, pg.data(), 4096, q4_queue_compute, q4_queue_compute); }));
            ops_b_clean.release(0, d_dev, q4_mem::device);
        }
        CHECK(q4s_test_bounce_retained_count() == b_ret_clean);
    }

    // Concurrent multi-thread USM alloc/release + pageable H2D/D2H + event record/free stress (P0.2 + P1.3).
    std::atomic<int> th_err{0};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
        workers.emplace_back([&, tid]() {
            try {
                const int    qidx = (tid & 1) ? q4_queue_copy : q4_queue_compute;
                const size_t sz   = 262144u + (size_t) tid * 4096u;
                std::vector<uint8_t> in(sz, static_cast<uint8_t>(0x30u + tid));
                std::vector<uint8_t> out(sz, 0u);
                for (int it = 0; it < 6; ++it) {
                    const uint8_t pat = static_cast<uint8_t>(0x40u + tid * 16 + it);
                    std::fill(in.begin(), in.end(), pat);
                    void * db = ops.alloc(0, sz, q4_mem::device);
                    ops.copy(on(0, qidx), db, in.data(), sz);
                    const int ev = ops.event_record(on(0, qidx));
                    ops.event_wait(on(0, qidx), ev);
                    ops.copy(on(0, qidx), out.data(), db, sz);
                    ops.event_free(ev);
                    if (n_differ(out.data(), pat, sz) != 0) {
                        th_err.fetch_add(1);
                    }
                    ops.release(0, db, q4_mem::device);
                }
            } catch (...) {
                th_err.fetch_add(1);
            }
        });
    }
    for (auto & th : workers) th.join();
    CHECK(th_err.load() == 0);
    CHECK(ops.live_events() == 0);
    std::printf("h2d_ring_usm: USM invariants + retire race + F0.4 foreign dev/host fill + fresh 1-half + wrap quarantine + 4-thread stress passed\n");
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        ctx_ops ops(std::vector<int>{});
        test_start(ops);
        test_memory(ops);
        test_copies(ops);
        test_events(ops);
        test_graphs(ops);
        test_h2d_ring_and_usm_ranges(ops);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        ++g_fail;
    }
    try {
        test_peer();
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL (peer): %s\n", ex.what());
        ++g_fail;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (g_fail) {
        std::fprintf(stderr, "test_ctx_sycl (sub-group %d): %d check(s) failed (%.1f s)\n", Q4_SYCL_SG, g_fail, s);
        return 1;
    }
    std::printf("test_ctx_sycl (sub-group %d): all checks passed (%.1f s)\n", Q4_SYCL_SG, s);
    return 0;
}
