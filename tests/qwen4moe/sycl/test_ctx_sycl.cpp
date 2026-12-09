// Project Maya - qwen4moe
//
// test_ctx_sycl.cpp - the SYCL device contexts (src/qwen4moe/sycl/q4s_ctx.h/.cpp; docs/qwen4moe/GPU_DESIGN.md 3.2 and
// 3.8) at run time, on the device ONEAPI_DEVICE_SELECTOR picks (the OpenCL CPU device without an Intel GPU:
// ONEAPI_DEVICE_SELECTOR=opencl:cpu), at the sub-group width of the build (-DQ4_SYCL_SG=16 or 32). Unlike the CPU
// emulation of the CUDA/HIP context (tests/qwen4moe/gpu/test_ctx.cpp), the SYCL runtime is asynchronous here, so a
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

#include "sycl/q4s_ctx.cpp"  // the context itself, compiled in this translation unit

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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
