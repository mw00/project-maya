// SPDX-License-Identifier: Apache-2.0
// Project Maya - qwen4moe
// Spec: docs/maya-core/spec/test-runner.md
//
// Tests for the CUDA/HIP device contexts (maya-core/gpu/q4g_ctx.h/.cu; docs/maya-core/GPU_DESIGN.md 3.2 and 3.8)
// under the CPU emulation, built as C++ with -DQ4_GPU_EMU at warp widths 16, 32 and 64 (design 1.5 item 4); it
// includes q4g_ctx.cu itself, so it links q4_core only. Two emulated devices of 64 MiB each (Q4_EMU_DEVICES,
// Q4_EMU_MEM_MB, set before the first runtime call):
//   start    the probe passes; device facts (backend, warp, arch, memory, graphs); bad device lists are refused
//   memory   device, pinned and mapped allocations; free memory follows them; out of memory throws q4::error and
//            leaves no sticky runtime error; the arena of q4_dev.h hands out the same addresses after a reset
//   copies   host -> device -> peer device -> host round trips, fills, interior addresses of allocations, pageable
//            host memory on either side (done when the call returns); copy_peer returns its event to the pool
//   events   record, query, device-side wait, free and reuse; q4_dev_wait; unknown handles
//   graphs   a captured copy does not run while captured, runs at each launch with the bytes its source holds then
//            (a step record changed between launches), and is freed; copy_peer refuses while either device's compute
//            queue is captured and leaves the capture usable
//   families the kernel families are the derived class's (a stub here)
//   igpu     q4g_integrated_free: GTT only (host bound), a known carve-out (carve-out + host part), an unknown one
//            (bounded only while the runtime's total fits in RAM), a host without spare RAM
// The emulation runs every copy when it is issued and its stream waits do nothing, so a missing wait between queues
// or devices cannot fail here: tests/maya-core/sycl/test_ctx_sycl.cpp checks that ordering on an asynchronous runtime.
// Usage: q4_gpu_test_ctx_w32 (and _w16, _w64).

#include "gpu/q4g_ctx.cu"  // the context itself, compiled for the emulation in this translation unit

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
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
    }
    return false;
}

// the families are the backend's (G12): stubs that throw
class ctx_ops : public q4g_ops_base {
  public:
    using q4g_ops_base::q4g_ops_base;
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

void test_start(ctx_ops & ops) {
    CHECK(ops.n_devices() == 2);
    for (int d = 0; d < 2; ++d) {
        const q4_dev_info i = ops.info(d);
        CHECK(i.index == d && i.backend == "emu" && i.warp == Q4_EMU_WARP);
        CHECK(i.arch == "emu" + std::to_string(Q4_EMU_WARP));
        CHECK(i.mem_total == (64ull << 20) && i.mem_free == i.mem_total && i.max_alloc == i.mem_total);
        CHECK(i.integrated && i.graphs && i.lds_max == 65536 && i.n_cu == 1);
        CHECK(!i.mma_f16 && !i.mma_bf16 && !i.dot_i8);
        CHECK(ops.runtime_id(d) == d);
    }
    std::set<void *> streams;
    for (int d = 0; d < 2; ++d) {
        for (int q = 0; q < q4_n_queues; ++q) {
            streams.insert(ops.stream(on(d, q)));
        }
    }
    CHECK(streams.size() == 4 && !streams.count(nullptr));
    CHECK(throws([&] { ops.stream(on(2, 0)); }));
    CHECK(throws([&] { ops.stream(on(0, 2)); }));
    CHECK(throws([&] { ops.info(-1); }));
    CHECK(throws([] { ctx_ops bad(std::vector<int>{ 5 }); }));
    CHECK(throws([] { ctx_ops dup(std::vector<int>{ 0, 0 }); }));
    {
        ctx_ops one(std::vector<int>{ 1 });
        CHECK(one.n_devices() == 1 && one.runtime_id(0) == 1 && one.info(0).index == 0);
    }
    std::printf("start: 2 devices probed at warp %d (%s), 4 queues\n", Q4_EMU_WARP, ops.info(0).name.c_str());
}

void test_igpu() {
    const uint64_t G = 1ull << 30, U = UINT64_MAX;
    // a 192 GiB host with a 512 MiB carve-out, 176 GiB of GTT (UMA): the host's 150 GiB less 8% of RAM
    CHECK(q4g_integrated_free(176 * G, 176 * G, 191 * G, 150 * G, G / 2) == G / 2 + 150 * G - 191 * G / 100 * 8);
    CHECK(q4g_integrated_free(176 * G, 176 * G, 191 * G, 150 * G, U) == 150 * G - 191 * G / 100 * 8);
    CHECK(q4g_integrated_free(20 * G, 176 * G, 191 * G, 150 * G, G / 2) == 20 * G);  // the runtime's own figure
    // a 128 GiB host with a 96 GiB carve-out (Windows VGM): 31 GiB of RAM must not cap the carve-out
    CHECK(q4g_integrated_free(95 * G, 96 * G, 31 * G, 20 * G, 95 * G) == 95 * G);
    CHECK(q4g_integrated_free(95 * G, 96 * G, 31 * G, 20 * G, U) == 95 * G);
    CHECK(q4g_integrated_free(110 * G, 112 * G, 31 * G, 20 * G, 94 * G) == 94 * G + 12 * G);
    // no spare RAM: the 8 GiB floor of the headroom; nothing left but the carve-out
    CHECK(q4g_integrated_free(30 * G, 30 * G, 32 * G, 6 * G, U) == 0);
    CHECK(q4g_integrated_free(30 * G, 30 * G, 32 * G, 6 * G, G) == G);
    CHECK(q4g_integrated_free(U, U, 32 * G, 16 * G, U - 1) == U);  // no overflow
    std::printf("igpu: integrated free memory bounds\n");
}

void test_memory(ctx_ops & ops) {
    const uint64_t free0 = ops.info(0).mem_free, free1 = ops.info(1).mem_free;
    void *         d0    = ops.alloc(0, 1 << 20, q4_mem::device);
    CHECK(d0 != nullptr && reinterpret_cast<uintptr_t>(d0) % 256 == 0);
    CHECK(ops.info(0).mem_free == free0 - (1 << 20) && ops.info(1).mem_free == free1);
    void * h = ops.alloc(0, 4096, q4_mem::host_pinned);
    void * m = ops.alloc(1, 4096, q4_mem::host_mapped);
    CHECK(h != nullptr && m != nullptr && ops.device_ptr(m) == m);  // the emulation maps host memory as itself
    CHECK(ops.info(0).mem_free == free0 - (1 << 20));               // host memory is not device memory
    // out of memory: q4::error, nothing sticky afterwards
    CHECK(throws([&] { ops.alloc(1, 100u << 20, q4_mem::device); }));
    ops.sync(on(1, q4_queue_compute));  // would throw on a sticky runtime error
    ops.release(0, d0, q4_mem::device);
    ops.release(0, h, q4_mem::host_pinned);
    ops.release(1, m, q4_mem::host_mapped);
    ops.release(0, nullptr, q4_mem::device);
    CHECK(ops.info(0).mem_free == free0);

    // the arena: chunk growth, alignment, the same addresses after a reset, everything returned at the end
    {
        q4_arena  a(ops, 1, q4_mem::device, 1 << 20);
        void *    p1 = a.take(1000);
        void *    p2 = a.take(3000, 4096);
        void *    p3 = a.take(3u << 20);  // bigger than a chunk
        void *    p4 = a.take(64, 16);
        const auto al = [](void * p, uintptr_t k) { return reinterpret_cast<uintptr_t>(p) % k == 0; };
        CHECK(al(p1, 256) && al(p2, 4096) && al(p3, 256) && al(p4, 16));
        CHECK(a.n_chunks() == 2 && ops.info(1).mem_free < free1);
        a.reset();
        CHECK(a.take(1000) == p1 && a.take(3000, 4096) == p2 && a.take(3u << 20) == p3 && a.take(64, 16) == p4);
        CHECK(a.n_chunks() == 2);
    }
    CHECK(ops.info(1).mem_free == free1);
    std::printf("memory: device, pinned and mapped; out of memory refused cleanly; arena replays its addresses\n");
}

void test_copies(ctx_ops & ops) {
    const size_t n  = 1 << 16;
    auto *       h  = static_cast<uint8_t *>(ops.alloc(0, n, q4_mem::host_pinned));
    auto *       h2 = static_cast<uint8_t *>(ops.alloc(1, n, q4_mem::host_pinned));
    void *       d0 = ops.alloc(0, n, q4_mem::device);
    void *       d1 = ops.alloc(1, n, q4_mem::device);
    for (size_t i = 0; i < n; ++i) {
        h[i] = (uint8_t) (i * 7 + 3);
    }
    const int live0 = ops.live_events();
    ops.copy(on(0, q4_queue_copy), d0, h, n);
    ops.sync(on(0, q4_queue_copy));
    ops.copy_peer(1, d1, 0, d0, n);
    CHECK(ops.live_events() == live0);  // the event of the cross-device wait went back to the pool
    ops.fill(on(1, q4_queue_compute), static_cast<uint8_t *>(d1) + 100, 0xee, 50);
    ops.copy(on(1, q4_queue_compute), h2, d1, n);
    ops.sync(on(1, q4_queue_compute));
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t want = i >= 100 && i < 150 ? 0xee : (uint8_t) (i * 7 + 3);
        ok                 = ok && h2[i] == want;
    }
    CHECK(ok);
    // the reverse direction and a copy within one device, at interior addresses
    ops.copy_peer(0, static_cast<uint8_t *>(d0) + 1, 1, static_cast<uint8_t *>(d1) + 100, 50);
    ops.copy_peer(0, static_cast<uint8_t *>(d0) + 1000, 0, static_cast<uint8_t *>(d0) + 1, 50);
    ops.copy(on(0, q4_queue_compute), h + 1, static_cast<uint8_t *>(d0) + 1000, 50);
    ops.sync(on(0, q4_queue_compute));
    CHECK(h[0] == 3 && h[1] == 0xee && h[50] == 0xee && h[51] == (uint8_t) (51 * 7 + 3));
    CHECK(ops.live_events() == live0);
    CHECK(throws([&] { ops.copy_peer(2, d1, 0, d0, n); }));
    CHECK(throws([&] { ops.copy_peer(0, d0, -1, d1, n); }));

    // pageable host memory (not from alloc) on either side: the copy is done when the call returns, so the source
    // can be reused and the destination read at once (q4_dev.h)
    {
        std::vector<uint8_t> pg(n), back(n, 0);
        for (size_t i = 0; i < n; ++i) {
            pg[i] = (uint8_t) (i * 13 + 1);
        }
        ops.copy(on(1, q4_queue_copy), d1, pg.data(), n);
        std::fill(pg.begin(), pg.end(), (uint8_t) 0);
        ops.copy(on(1, q4_queue_copy), back.data(), d1, n);
        bool same = true;
        for (size_t i = 0; i < n; ++i) {
            same = same && back[i] == (uint8_t) (i * 13 + 1);
        }
        CHECK(same);
#if defined(Q4_GPU_EMU)
        // a fill of pageable memory (a runtime with heterogeneous memory management; the emulation is one)
        ops.fill(on(1, q4_queue_compute), back.data() + 3, 0x5c, n - 6);
        CHECK(back[2] == (uint8_t) (2 * 13 + 1) && back[3] == 0x5c && back[n - 4] == 0x5c &&
              back[n - 3] == (uint8_t) ((n - 3) * 13 + 1));
#endif
    }
    // sizes around the staging buffer's (4 slots of 1 MiB), at odd addresses, from both queues at once
    {
        ctx_ops          own(std::vector<int>{});
        constexpr size_t m  = ((size_t) 9 << 20) + 5;
        void *           da = own.alloc(0, m + 3, q4_mem::device);
        void *           db = own.alloc(0, m + 3, q4_mem::device);
        auto             round_trip = [&](int queue, void * d, int mul) {
            bool good = true;
            for (size_t len : {(size_t) 1, ((size_t) 1 << 20) + 1, ((size_t) 4 << 20) - 1, (size_t) 4 << 20, ((size_t) 4 << 20) + 1, m}) {
                std::vector<uint8_t> in(len + 1), out(len + 2, 0xa5);
                for (size_t i = 0; i < len; ++i) {
                    in[i + 1] = (uint8_t) (i * (size_t) mul + (i >> 12));
                }
                own.copy(on(0, queue), static_cast<uint8_t *>(d) + 3, in.data() + 1, len);
                own.copy(on(0, queue), out.data() + 1, static_cast<uint8_t *>(d) + 3, len);
                good = good && std::memcmp(out.data() + 1, in.data() + 1, len) == 0 && out[0] == 0xa5 &&
                       out[len + 1] == 0xa5;
            }
            return good;
        };
        bool        ok_a = false;
        std::thread other([&] { ok_a = round_trip(q4_queue_copy, da, 11); });
        const bool  ok_b = round_trip(q4_queue_compute, db, 29);
        other.join();
        CHECK(ok_a && ok_b);
        own.release(0, da, q4_mem::device);
        own.release(0, db, q4_mem::device);
        CHECK(own.live_events() == 0);
    }
    // a failed copy leaves the staging buffer usable when the queue drains, and retires it when it does not
    {
        ctx_ops              own(std::vector<int>{});
        void *               d = own.alloc(0, n, q4_mem::device);
        std::vector<uint8_t> a(n, 7), b(n, 0);
        own.copy(on(0, 0), d, a.data(), n);
        q4g_ctx_test_set_fail_stage_op(8);
        CHECK(throws([&] { own.copy(on(0, 0), b.data(), d, n); }));
        q4g_ctx_test_set_fail_stage_op(0);
        CHECK(b[0] == 0);  // nothing of a failed copy reaches the heap
        own.copy(on(0, 0), b.data(), d, n);
        CHECK(a == b);
        q4g_ctx_test_set_fail_stage_op(9);
        CHECK(throws([&] { own.copy(on(0, 0), b.data(), d, n); }));
        q4g_ctx_test_set_fail_stage_op(0);
        CHECK(throws([&] { own.copy(on(0, 0), b.data(), d, n); }));
        CHECK(own.live_events() == 0);
    }
    ops.copy(on(0, 0), d0, h, 0);  // empty copies and fills are no-ops
    ops.fill(on(0, 0), d0, 0, 0);
    ops.copy_peer(1, d1, 0, d0, 0);
    ops.release(0, h, q4_mem::host_pinned);
    ops.release(1, h2, q4_mem::host_pinned);
    ops.release(0, d0, q4_mem::device);
    ops.release(1, d1, q4_mem::device);
    std::printf("copies: host -> device -> peer -> host round trip of %zu bytes with a fill; peer copies both ways and "
                "within a device; pageable host memory both ways\n",
                n);
}

void test_events(ctx_ops & ops) {
    const int e1 = ops.event_record(on(0, q4_queue_compute));
    const int e2 = ops.event_record(on(1, q4_queue_copy));
    CHECK(e1 != e2 && ops.live_events() == 2);
    CHECK(ops.event_done(e1) && ops.event_done(e2));
    ops.event_wait(on(1, q4_queue_compute), e1);  // a queue of another device waits
    q4_dev_wait(ops, e2);
    ops.event_free(e1);
    CHECK(ops.live_events() == 1);
    const int e3 = ops.event_record(on(0, q4_queue_copy));
    CHECK(e3 == e1);  // the idle event of device 0 is reused
    const int e4 = ops.event_record(on(1, q4_queue_compute));
    CHECK(e4 != e1 && e4 != e2);
    ops.event_free(e2);
    ops.event_free(e3);
    ops.event_free(e4);
    ops.event_free(e4);  // twice: ignored
    ops.event_free(999);
    CHECK(ops.live_events() == 0);
    CHECK(throws([&] { ops.event_done(e1); }));
    CHECK(throws([&] { ops.event_wait(on(0, 0), 12345); }));
    std::printf("events: record, query, cross-device wait, free and reuse\n");
}

void test_graphs(ctx_ops & ops) {
    const q4_launch l   = on(0, q4_queue_compute);
    const size_t    n   = 256;
    auto *          rec = static_cast<uint8_t *>(ops.alloc(0, n, q4_mem::host_pinned));  // a step record slot
    auto *          out = static_cast<uint8_t *>(ops.alloc(0, n, q4_mem::host_pinned));
    void *          dev = ops.alloc(0, n, q4_mem::device);
    std::memset(rec, 1, n);
    std::memset(out, 0, n);
    ops.graph_begin(l);
    ops.copy(l, dev, rec, n);                                  // the record up
    ops.fill(l, static_cast<uint8_t *>(dev) + 8, 0x77, 8);     // "a kernel"
    ops.copy(l, out, dev, n);                                  // the results down
    const int ev = ops.event_record(l);                        // recorded inside the graph
    const int g  = ops.graph_end(l);
    CHECK(out[0] == 0 && out[100] == 0);  // nothing ran while captured
    ops.graph_launch(l, g);
    ops.sync(l);
    CHECK(out[0] == 1 && out[8] == 0x77 && out[15] == 0x77 && out[16] == 1);
    std::memset(rec, 9, n);  // the next step's record, same addresses
    ops.graph_launch(l, g);
    ops.sync(l);
    CHECK(out[0] == 9 && out[8] == 0x77 && out[255] == 9);
    CHECK(ops.event_done(ev));
    ops.event_free(ev);
    CHECK(ops.live_graphs() == 1);
    ops.graph_free(g);
    ops.graph_free(g);
    CHECK(ops.live_graphs() == 0);
    CHECK(throws([&] { ops.graph_launch(l, g); }));
    CHECK(throws([&] { ops.graph_end(l); }));  // no capture in progress

    // copy_peer while either device's compute queue is captured: refused before anything is queued, the capture stays
    // usable; a copy within the other device still runs
    void * a0 = ops.alloc(0, 64, q4_mem::device);
    void * a1 = ops.alloc(1, 64, q4_mem::device);
    for (int cap = 0; cap < 2; ++cap) {
        const q4_launch lc    = on(cap, q4_queue_compute);
        const int       other = 1 - cap;
        void *          mine  = cap == 0 ? a0 : a1;
        void *          their = cap == 0 ? a1 : a0;
        ops.graph_begin(lc);
        ops.fill(lc, mine, 0x21, 64);
        CHECK(throws([&] { ops.copy_peer(1, a1, 0, a0, 64); }));
        CHECK(throws([&] { ops.copy_peer(0, a0, 1, a1, 64); }));
        CHECK(throws([&] { ops.copy_peer(cap, mine, cap, mine, 32); }));
        ops.copy_peer(other, static_cast<uint8_t *>(their) + 32, other, their, 32);
        const int gc = ops.graph_end(lc);
        ops.graph_launch(lc, gc);
        ops.sync(lc);
        ops.graph_free(gc);
    }
    CHECK(ops.live_events() == 0 && ops.live_graphs() == 0);
    ops.release(0, a0, q4_mem::device);
    ops.release(1, a1, q4_mem::device);
    ops.release(0, rec, q4_mem::host_pinned);
    ops.release(0, out, q4_mem::host_pinned);
    ops.release(0, dev, q4_mem::device);
    std::printf("graphs: captured copies and fills replay with the record's new bytes; copy_peer refused while a "
                "compute queue is captured\n");
}

void test_caps() {
    const char * prev_ov    = std::getenv("MAYA_Q4_GPU_N_SM_OVERRIDE");
    const char * prev_scale = std::getenv("MAYA_Q4_GPU_SCALE");
    const std::string saved_ov    = prev_ov ? prev_ov : "";
    const std::string saved_scale = prev_scale ? prev_scale : "";
    const bool        had_ov      = prev_ov != nullptr;
    const bool        had_scale   = prev_scale != nullptr;

    unsetenv("MAYA_Q4_GPU_N_SM_OVERRIDE");
    unsetenv("MAYA_Q4_GPU_SCALE");
    {
        q4_gpu_caps base{};
        base.n_cu           = 80;
        base.warp           = 32;
        base.cc             = 70;
        base.smem_per_block = 49152;
        base.smem_per_sm    = 98304;
        base.smem_optin     = 98304;
        base.l2_bytes       = 6u << 20;
        const q4_gpu_caps c = q4_gpu_caps_finalize(base);
        CHECK(c.n_cu == 80 && c.hw_n_cu == 80 && !c.n_cu_overridden());
        CHECK(c.cc == 70 && c.cc_major == 7 && c.cc_minor == 0 && !c.has_sm80_mma);
        // unset: auto, which keeps the fixed sizes at 80 units or below
        CHECK(c.scale_mode == q4_gpu_scale_mode::auto_mode && !c.scale_enabled && c.scale_n_cu() == 0 && !c.high_cu());

        // unset: auto, adaptive sizing from 81 units up
        q4_gpu_caps big{};
        big.n_cu = 81;
        big.cc   = 86;
        const q4_gpu_caps r81 = q4_gpu_caps_finalize(big);
        CHECK(r81.scale_mode == q4_gpu_scale_mode::auto_mode && r81.scale_enabled && r81.scale_n_cu() == 81 &&
              r81.high_cu());
    }
    {
        // empty reads as unset; off, 0 and any unknown value select the fixed sizes on every card
        q4_gpu_caps big{};
        big.n_cu = 170;
        big.cc   = 120;
        setenv("MAYA_Q4_GPU_SCALE", "", 1);
        const q4_gpu_caps r_empty = q4_gpu_caps_finalize(big);
        CHECK(r_empty.scale_mode == q4_gpu_scale_mode::auto_mode && r_empty.scale_enabled);
        for (const char * v : {"off", "0", "no", "AUTO"}) {
            setenv("MAYA_Q4_GPU_SCALE", v, 1);
            const q4_gpu_caps r = q4_gpu_caps_finalize(big);
            CHECK(r.scale_mode == q4_gpu_scale_mode::off && !r.scale_enabled && r.scale_n_cu() == 0 && !r.high_cu());
        }
    }
    setenv("MAYA_Q4_GPU_SCALE", "auto", 1);
    {
        q4_gpu_caps c80{};
        c80.n_cu = 80;
        c80.cc   = 70;
        const q4_gpu_caps r80 = q4_gpu_caps_finalize(c80);
        CHECK(r80.scale_mode == q4_gpu_scale_mode::auto_mode && !r80.scale_enabled && r80.scale_n_cu() == 0);

        q4_gpu_caps c170{};
        c170.n_cu = 170;
        c170.cc   = 120;
        const q4_gpu_caps r170 = q4_gpu_caps_finalize(c170);
        CHECK(r170.scale_mode == q4_gpu_scale_mode::auto_mode && r170.scale_enabled && r170.scale_n_cu() == 170 &&
              r170.high_cu() && r170.has_sm80_mma && r170.cc_major == 12 && r170.cc_minor == 0);
    }
    setenv("MAYA_Q4_GPU_N_SM_OVERRIDE", "170", 1);
    {
        q4_gpu_caps base{};
        base.n_cu = 80;
        const q4_gpu_caps r = q4_gpu_caps_finalize(base);
        CHECK(r.hw_n_cu == 80 && r.n_cu == 170 && r.n_cu_overridden() && r.scale_enabled && r.scale_n_cu() == 170);
    }
    setenv("MAYA_Q4_GPU_SCALE", "off", 1);
    {
        q4_gpu_caps base{};
        base.n_cu = 80;
        const q4_gpu_caps r = q4_gpu_caps_finalize(base);
        CHECK(r.n_cu == 170 && !r.scale_enabled && r.scale_n_cu() == 0);
    }
    setenv("MAYA_Q4_GPU_N_SM_OVERRIDE", "36", 1);
    setenv("MAYA_Q4_GPU_SCALE", "on", 1);
    {
        q4_gpu_caps base{};
        base.n_cu = 80;
        const q4_gpu_caps r = q4_gpu_caps_finalize(base);
        CHECK(r.hw_n_cu == 80 && r.n_cu == 36 && r.scale_mode == q4_gpu_scale_mode::on && r.scale_enabled &&
              r.scale_n_cu() == 36 && !r.high_cu());
    }

    // Hardware unit resolution (RDNA WGP mode, RDNA CU mode, CDNA partitioned & full) and fast-GPU caps matrix.
    unsetenv("MAYA_Q4_GPU_N_SM_OVERRIDE");
    unsetenv("MAYA_Q4_GPU_SCALE");
    {
        int cu = 0, wgp = 0;
        // RDNA 3.5 (gfx1151, 20 WGPs -> 40 CUs), KFD confirmed and fallback (phys=0)
        q4_gpu_hip_resolve_units("gfx1151", 20, 40, cu, wgp);
        CHECK(cu == 40 && wgp == 20);
        q4_gpu_hip_resolve_units("gfx1151", 20, 0, cu, wgp);
        CHECK(cu == 40 && wgp == 20);
        // RDNA 4 (gfx1201, 32 WGPs -> 64 CUs)
        q4_gpu_hip_resolve_units("gfx1201", 32, 64, cu, wgp);
        CHECK(cu == 64 && wgp == 32);
        // RDNA 3 (gfx1100, 48 WGPs -> 96 CUs)
        q4_gpu_hip_resolve_units("gfx1100", 48, 96, cu, wgp);
        CHECK(cu == 96 && wgp == 48);
        // RDNA 2 (gfx1030, 40 WGPs -> 80 CUs)
        q4_gpu_hip_resolve_units("gfx1030", 40, 0, cu, wgp);
        CHECK(cu == 80 && wgp == 40);
        // RDNA explicitly in CU mode (phys == rt_mp -> 0 WGPs)
        q4_gpu_hip_resolve_units("gfx1100", 96, 96, cu, wgp);
        CHECK(cu == 96 && wgp == 0);
        // CDNA (gfx942, 304 CUs full and 38 CUs partitioned XCP)
        q4_gpu_hip_resolve_units("gfx942", 304, 304, cu, wgp);
        CHECK(cu == 304 && wgp == 0);
        q4_gpu_hip_resolve_units("gfx942", 38, 304, cu, wgp);
        CHECK(cu == 38 && wgp == 0);
    }
    {
        // Fast-GPU profiles: scaling threshold, sched_units, cache_bytes, lanes_per_cu, and attn_slots(nkv=2).
        auto make_nv = [](int sms, int cc, size_t l2_mib) {
            q4_gpu_caps c{};
            c.n_cu     = sms;
            c.cc       = cc;
            c.warp     = 32;
            c.l2_bytes = l2_mib << 20;
            return q4_gpu_caps_finalize(c);
        };
        const q4_gpu_caps v100 = make_nv(80, 70, 6);
        const q4_gpu_caps c3090 = make_nv(82, 86, 6);
        const q4_gpu_caps a100 = make_nv(108, 80, 40);
        const q4_gpu_caps c4090 = make_nv(128, 89, 72);
        const q4_gpu_caps h100 = make_nv(132, 90, 50);
        const q4_gpu_caps c5090 = make_nv(170, 120, 96);
        CHECK(!v100.scale_enabled && v100.lanes_per_cu == 64 && v100.attn_slots(2) == 64);
        CHECK(c3090.scale_enabled && c3090.lanes_per_cu == 128 && c3090.attn_slots(2) == 64);
        CHECK(a100.scale_enabled && a100.lanes_per_cu == 64 && a100.attn_slots(2) == 64);
        CHECK(c4090.scale_enabled && c4090.lanes_per_cu == 128 && c4090.attn_slots(2) == 64);
        CHECK(h100.scale_enabled && h100.lanes_per_cu == 128 && h100.attn_slots(2) == 64);
        CHECK(c5090.scale_enabled && c5090.lanes_per_cu == 128 && c5090.attn_slots(2) == 128);
        CHECK(c5090.attn_slots(1) == 192);

        auto make_amd = [](const char * arch, int rt_mp, int phys_cu, int warp, size_t l2_mib, size_t l3_mib) {
            int cu = 0, wgp = 0;
            q4_gpu_hip_resolve_units(arch, rt_mp, phys_cu, cu, wgp);
            q4_gpu_caps c{};
            c.hw_n_cu      = cu;
            c.n_cu         = cu;
            c.hw_n_wgp     = wgp;
            c.lanes_per_cu = 64;
            c.warp         = warp;
            c.l2_bytes     = l2_mib << 20;
            c.llc_bytes    = l3_mib << 20;
            return q4_gpu_caps_finalize(c);
        };
        const q4_gpu_caps r8065s = make_amd("gfx1151", 20, 40, 32, 2, 32);
        const q4_gpu_caps r9070  = make_amd("gfx1201", 32, 64, 32, 8, 64);
        const q4_gpu_caps r7900  = make_amd("gfx1100", 48, 96, 32, 6, 96);
        const q4_gpu_caps mi300x = make_amd("gfx942", 304, 304, 64, 32, 256);
        CHECK(r8065s.n_cu == 40 && r8065s.hw_n_wgp == 20 && r8065s.sched_units() == 20 && !r8065s.scale_enabled &&
              r8065s.cache_bytes() == (32u << 20) && r8065s.attn_slots(2) == 64);
        CHECK(r9070.n_cu == 64 && r9070.hw_n_wgp == 32 && r9070.sched_units() == 32 && !r9070.scale_enabled &&
              r9070.cache_bytes() == (64u << 20) && r9070.attn_slots(2) == 64);
        CHECK(r7900.n_cu == 96 && r7900.hw_n_wgp == 48 && r7900.sched_units() == 48 && r7900.scale_enabled &&
              r7900.high_cu() && r7900.cache_bytes() == (96u << 20) && r7900.attn_slots(2) == 64);
        CHECK(mi300x.n_cu == 304 && mi300x.hw_n_wgp == 0 && mi300x.sched_units() == 304 && mi300x.scale_enabled &&
              mi300x.high_cu() && mi300x.cache_bytes() == (256u << 20) && mi300x.attn_slots(2) == 192);

        auto make_xe = [](int xe, int raw_ve, size_t l2_mib) {
            q4_gpu_caps c{};
            c.hw_n_cu        = xe;
            c.n_cu           = xe;
            c.hw_n_sub_units = raw_ve;
            c.warp           = 16;
            c.l2_bytes       = l2_mib << 20;
            return q4_gpu_caps_finalize(c);
        };
        const q4_gpu_caps b580  = make_xe(20, 160, 18);
        const q4_gpu_caps pvc   = make_xe(128, 1024, 204);
        CHECK(b580.n_cu == 20 && b580.hw_n_sub_units == 160 && b580.lanes_per_cu == 128 && !b580.scale_enabled &&
              b580.attn_slots(2) == 64);
        CHECK(pvc.n_cu == 128 && pvc.hw_n_sub_units == 1024 && pvc.lanes_per_cu == 128 && pvc.scale_enabled &&
              pvc.attn_slots(2) == 64);
    }
    {
        // #1756: CUDA cc >= 70 multi-token projection capability and dispatch gate.
        // Pascal (sm_60 / sm_61) and older PTX/binary images must be rejected so dispatch falls back
        // to q4k_dec_mixed_v2_multi; Volta+ (sm_70+) with matching images keep the fast specialisations.
        CHECK(!q4g_cuda_cap_version_ok(60, 60, 60, 70));
        CHECK(!q4g_cuda_cap_version_ok(61, 61, 61, 70));
        CHECK(!q4g_cuda_cap_version_ok(61, 70, 70, 70));   // device below 7.0
        CHECK(!q4g_cuda_cap_version_ok(70, 70, 61, 70));   // sm_61 PTX JIT on V100 -> empty body
        CHECK(!q4g_cuda_cap_version_ok(70, 61, 70, 70));   // older binary on V100
        for (int cc : {70, 75, 80, 86, 89, 90, 120}) {
            CHECK(q4g_cuda_cap_version_ok(cc, cc, cc, 70));
        }
        CHECK(q4g_cuda_cap_version_ok(70, 70, 70, 70, 75));
        CHECK(!q4g_cuda_cap_version_ok(75, 75, 75, 70, 75));

        const bool pascal_ok = q4g_cuda_cap_version_ok(61, 61, 61, 70);
        const bool volta_ok  = q4g_cuda_cap_version_ok(70, 70, 70, 70);
        CHECK(!q4g_dec_mixed_v2_multi_use_fast(15, 2, 1, pascal_ok));
        CHECK(!q4g_dec_mixed_v2_multi_use_fast(15, 4, 8, pascal_ok));
        CHECK(q4g_dec_mixed_v2_multi_use_fast(80, 2, 1, volta_ok));
        CHECK(q4g_dec_mixed_v2_multi_use_fast(80, 4, 8, volta_ok));
        CHECK(q4g_dec_mixed_v2_multi_use_fast(80, 8, 1, volta_ok));
        CHECK(!q4g_dec_mixed_v2_multi_use_fast(0, 2, 1, volta_ok));   // n_cu == 0 forces generic
        CHECK(!q4g_dec_mixed_v2_multi_use_fast(80, 1, 1, volta_ok));  // single token
        CHECK(!q4g_dec_mixed_v2_multi_use_fast(80, 2, 4, volta_ok));  // unsupported g32
    }
    {
        // 36-SM sm_120 (32 MiB L2) vs Volta/Turing/low-L2 Ampere TC thresholds and L2 cache helpers.
        unsetenv("MAYA_Q4_GPU_N_SM_OVERRIDE");
        unsetenv("MAYA_Q4_GPU_SCALE");
        q4_gpu_caps sm120_36{};
        sm120_36.n_cu     = 36;
        sm120_36.cc       = 120;
        sm120_36.l2_bytes = 32u << 20;
        const q4_gpu_caps r120 = q4_gpu_caps_finalize(sm120_36);
        CHECK(!r120.scale_enabled && r120.large_cache() && r120.fast_tc_caps() && r120.tc_tile_n_cu() == 36 &&
              r120.cuda_tc_min_t() == 32 && r120.cuda_pftc_min_t() == 512);

        q4_gpu_caps v100{};
        v100.n_cu     = 80;
        v100.cc       = 70;
        v100.l2_bytes = 6u << 20;
        const q4_gpu_caps rv = q4_gpu_caps_finalize(v100);
        CHECK(!rv.large_cache() && !rv.fast_tc_caps() && rv.tc_tile_n_cu() == 0 &&
              rv.cuda_tc_min_t() == 16 && rv.cuda_pftc_min_t() == 64);

        q4_gpu_caps turing{};
        turing.n_cu     = 68;
        turing.cc       = 75;
        turing.l2_bytes = 5u << 20;
        const q4_gpu_caps rt = q4_gpu_caps_finalize(turing);
        CHECK(!rt.large_cache() && !rt.fast_tc_caps() && rt.tc_tile_n_cu() == 0 &&
              rt.cuda_tc_min_t() == 128 && rt.cuda_pftc_min_t() == 2048);

        q4_gpu_caps amp68{};
        amp68.n_cu     = 68;
        amp68.cc       = 86;
        amp68.l2_bytes = 5u << 20;
        const q4_gpu_caps ra = q4_gpu_caps_finalize(amp68);
        CHECK(!ra.large_cache() && !ra.fast_tc_caps() && ra.tc_tile_n_cu() == 0 &&
              ra.cuda_tc_min_t() == 128 && ra.cuda_pftc_min_t() == 2048);

        setenv("MAYA_Q4_GPU_SCALE", "off", 1);
        const q4_gpu_caps r120_off = q4_gpu_caps_finalize(sm120_36);
        CHECK(r120_off.large_cache() && !r120_off.fast_tc_caps() && r120_off.tc_tile_n_cu() == 0 &&
              r120_off.cuda_tc_min_t() == 128 && r120_off.cuda_pftc_min_t() == 2048);
    }

    if (had_ov) {
        setenv("MAYA_Q4_GPU_N_SM_OVERRIDE", saved_ov.c_str(), 1);
    } else {
        unsetenv("MAYA_Q4_GPU_N_SM_OVERRIDE");
    }
    if (had_scale) {
        setenv("MAYA_Q4_GPU_SCALE", saved_scale.c_str(), 1);
    } else {
        unsetenv("MAYA_Q4_GPU_SCALE");
    }
    std::printf("caps: q4_gpu_caps override and scale switch semantics\n");
}

}  // namespace

int main() {
    // two emulated devices of 64 MiB, before the first runtime call reads the settings
    setenv("Q4_EMU_DEVICES", "2", 1);
    setenv("Q4_EMU_MEM_MB", "64", 1);
    try {
        ctx_ops ops(std::vector<int>{});
        test_start(ops);
        test_memory(ops);
        test_copies(ops);
        test_events(ops);
        test_graphs(ops);
        test_igpu();
        test_caps();
        alignas(16) unsigned char none[64] = {};
        CHECK(throws([&] { ops.attn(on(0, 0), *reinterpret_cast<const q4a_attn *>(none)); }));
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        ++g_fail;
    }
    if (g_fail) {
        std::fprintf(stderr, "test_ctx (warp %d): %d check(s) failed\n", Q4_EMU_WARP, g_fail);
        return 1;
    }
    std::printf("test_ctx (warp %d): all checks passed\n", Q4_EMU_WARP);
    return 0;
}
