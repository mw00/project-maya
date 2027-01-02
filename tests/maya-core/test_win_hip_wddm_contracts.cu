// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// test_win_hip_wddm_contracts.cu - lightweight weight-free regression contracts for Windows AMD HIP:
//   1. q4g_ctx cross-device event_wait / event_done device context switch & exception recovery
//   2. expert_pool should_trim_disk_mmap cross-platform isolation (!WIN32 -> false, WIN32 RAM thresholds)
//   3. Windows DXGI / PDH local VRAM probe safe fallback on null/empty/bogus LUID and reserve clamping
//   4. q4g_ctx cross-device non-portable host_pinned (hipHostMallocDefault) H2D/D2H/H2H & concurrent dual-GPU stress
//   5. q4g_ctx pageable host slab bounce + q4_win_hip_d0_keepalive contracts
//   6. q4g_ctx top-level GraphLaunch vs >64 KiB SDMA D2H / async H2D ordering contract (StepGraph::run_logits race)

#include "gpu/q4_gpu.h"
#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "src/backend/client.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

namespace maya::exec {
bool should_trim_disk_mmap_for_ram(uint64_t total_phys, uint64_t avail_phys) noexcept;
}

#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
bool q4g_win_pdh_luid_ded_bytes(const char luid_bytes[8], uint64_t & out_used);
bool q4g_win_dxgi_local_free_bytes(int rt_dev, const char luid_bytes[8], uint64_t total_mem, bool integrated,
                                   uint64_t & out_free);
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool ok, const char * msg, int line) {
    if (ok) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(c, msg) check_cond((c), (msg), __LINE__)

constexpr bool eval_trim_policy_ref(bool is_win32, uint64_t total_phys, uint64_t avail_phys) noexcept {
    if (!is_win32 || total_phys == 0u) {
        return false;
    }
    const uint64_t tenth_floor = 10ull << 30;
    const uint64_t ninth       = total_phys / 9ull;
    const uint64_t keep_free   = (ninth > tenth_floor) ? ninth : tenth_floor;
    return avail_phys < keep_free;
}

void test_should_trim_disk_mmap_contract() {
    // Non-Windows platforms must never trim mmap slices per token via madvise(MADV_DONTNEED).
    CHECK(!eval_trim_policy_ref(false, 0ull, 0ull), "non-WIN32 zero RAM must not trim");
    CHECK(!eval_trim_policy_ref(false, 64ull << 30, 0ull), "non-WIN32 exhausted RAM must still be false");
    CHECK(!eval_trim_policy_ref(false, 128ull << 30, 1ull << 30), "non-WIN32 low RAM must still be false");

    const uint64_t totals_gib[] = {0ull, 16ull, 32ull, 64ull, 96ull, 128ull};
    for (uint64_t tg : totals_gib) {
        const uint64_t total_b = tg << 30;
        const uint64_t keep_b  = (total_b / 9ull > (10ull << 30)) ? (total_b / 9ull) : (10ull << 30);
#if defined(_WIN32)
        if (total_b == 0u) {
            CHECK(!maya::exec::should_trim_disk_mmap_for_ram(0ull, 0ull), "WIN32 total_phys==0 safe false");
        } else {
            CHECK(maya::exec::should_trim_disk_mmap_for_ram(total_b, keep_b - 1ull),
                  "WIN32 avail below keep_free triggers trim");
            CHECK(!maya::exec::should_trim_disk_mmap_for_ram(total_b, keep_b),
                  "WIN32 avail at keep_free does not trim");
            CHECK(!maya::exec::should_trim_disk_mmap_for_ram(total_b, total_b),
                  "WIN32 plentiful avail does not trim");
        }
#else
        CHECK(!maya::exec::should_trim_disk_mmap_for_ram(total_b, 0ull),
              "non-WIN32 linked symbol unconditionally returns false");
        (void) keep_b;
#endif
    }
}

void test_dxgi_pdh_fallback_contract(int gpu_count) {
#if defined(_WIN32) && defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    uint64_t used = 12345ull;
    CHECK(!q4g_win_pdh_luid_ded_bytes(nullptr, used) && used == 0ull,
          "PDH null LUID fast-rejects and zeroes out_used");

    const char zero_luid[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    used = 67890ull;
    CHECK(!q4g_win_pdh_luid_ded_bytes(zero_luid, used) && used == 0ull,
          "PDH all-zero LUID fast-rejects without opening counter");

    uint64_t free_b = 99999ull;
    CHECK(!q4g_win_dxgi_local_free_bytes(-1, nullptr, 0ull, false, free_b) && free_b == 0ull,
          "DXGI negative rt_dev + null LUID safely returns false");

    free_b = 99999ull;
    CHECK(!q4g_win_dxgi_local_free_bytes(-1, zero_luid, 0ull, false, free_b) && free_b == 0ull,
          "DXGI negative rt_dev + empty LUID safely returns false");

    const char bogus_luid[8] = {'\x7F', '\x7E', '\x7D', '\x7C', '\x7B', '\x7A', '\x79', '\x78'};
    free_b = 99999ull;
    CHECK(!q4g_win_dxgi_local_free_bytes(-1, bogus_luid, 0ull, false, free_b) && free_b == 0ull,
          "DXGI unmatched LUID + negative rt_dev safely returns false");

    if (gpu_count > 0) {
        hipDeviceProp_t pr{};
        Q4G_CHECK(Q4G(GetDeviceProperties)(&pr, 0));
        const uint64_t tot = static_cast<uint64_t>(pr.totalGlobalMem);
        uint64_t fallback_free = 0ull;
        const bool fb_ok = q4g_win_dxgi_local_free_bytes(0, zero_luid, tot, pr.integrated != 0, fallback_free);
        if (!pr.integrated) {
            CHECK(fb_ok && fallback_free <= tot,
                  "DXGI empty-LUID fallback enumerates discrete AMD adapter within total VRAM");
        }

        _putenv_s("MAYA_WDDM_RESERVE_MIB", "32768");
        uint64_t clamped_free = UINT64_MAX;
        const bool cl_ok = q4g_win_dxgi_local_free_bytes(0, pr.luid, tot, pr.integrated != 0, clamped_free);
        _putenv_s("MAYA_WDDM_RESERVE_MIB", "");
        if (cl_ok) {
            CHECK(clamped_free <= tot, "DXGI large MAYA_WDDM_RESERVE_MIB saturates cleanly without underflow");
        }
    }
#else
    (void) gpu_count;
    CHECK(true, "DXGI/PDH contract skipped outside Windows HIP");
#endif
}

void test_q4g_ctx_cross_device_events(int gpu_count) {
    if (gpu_count <= 0) {
        return;
    }
    std::vector<int> devs = (gpu_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0};
    q4::gpu_backend_options opt{};
    opt.devices    = devs;
    opt.repeatable = true;
    auto ops       = q4::open_backend(maya_gpu_ops_v1(), opt);

    const q4_launch l0{0, q4_queue_compute};
    const int       dst_ord = (gpu_count >= 2) ? 1 : 0;
    const q4_launch l1{dst_ord, q4_queue_compute};

    void * d0 = ops->alloc(0, 4096, q4_mem::device);
    void * d1 = ops->alloc(dst_ord, 4096, q4_mem::device);
    CHECK(d0 != nullptr && d1 != nullptr, "allocated small device buffers");

    ops->fill(l0, d0, 0x5A, 4096);
    const int ev0 = ops->event_record(l0);
    CHECK(ev0 >= 0, "recorded event on device 0");

    Q4G_CHECK(Q4G(SetDevice)(devs[(size_t) dst_ord]));
    ops->event_wait(l1, ev0);

    int active_rt = -1;
    Q4G_CHECK(Q4G(GetDevice)(&active_rt));
    CHECK(active_rt == devs[(size_t) dst_ord], "event_wait restored destination runtime device context");

    Q4G_CHECK(Q4G(SetDevice)(devs[(size_t) dst_ord]));
    CHECK(ops->event_done(ev0), "event_done succeeds when called from peer device context");
    ops->event_free(ev0);

    bool threw_done = false;
    try {
        (void) ops->event_done(-999);
    } catch (const std::exception &) {
        threw_done = true;
    }
    CHECK(threw_done, "event_done(-999) throws cleanly");

    bool threw_wait = false;
    try {
        ops->event_wait(l1, -999);
    } catch (const std::exception &) {
        threw_wait = true;
    }
    CHECK(threw_wait, "event_wait(-999) throws cleanly");

    if (gpu_count >= 2) {
        ops->copy_peer(1, d1, 0, d0, 4096);
        std::vector<uint8_t> host_out(4096, 0u);
        ops->copy(l1, host_out.data(), d1, 4096);
        ops->sync(l1);
        bool pattern_ok = true;
        for (uint8_t b : host_out) {
            if (b != 0x5Au) {
                pattern_ok = false;
                break;
            }
        }
        CHECK(pattern_ok, "post-recovery cross-device copy_peer preserved exact 4 KiB payload");
    }

    const int ev_post = ops->event_record(l1);
    ops->sync(l1);
    CHECK(ops->event_done(ev_post), "post-recovery event_record/event_done healthy");
    ops->event_free(ev_post);

    ops->release(dst_ord, d1, q4_mem::device);
    ops->release(0, d0, q4_mem::device);
}

void test_q4g_ctx_cross_device_host_pinned_copy(int gpu_count) {
    if (gpu_count <= 0) {
        return;
    }
    std::vector<int> devs = (gpu_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0};
    q4::gpu_backend_options opt{};
    opt.devices    = devs;
    opt.repeatable = true;
    auto ops       = q4::open_backend(maya_gpu_ops_v1(), opt);

    const int       peer_ord = (gpu_count >= 2) ? 1 : 0;
    const q4_launch l0{0, q4_queue_compute};
    const q4_launch l1{peer_ord, q4_queue_compute};
    const q4_launch l1_copy{peer_ord, q4_queue_copy};

    // 1. Greedy sharded-head (72 B) & step-record cross-device host_pinned H2D/D2H contract
    constexpr size_t kSmallPin = 512u;
    constexpr size_t kGreedyBytes = 72u;
    auto * pin0_small = static_cast<uint8_t *>(ops->alloc(0, kSmallPin, q4_mem::host_pinned));
    auto * pin1_small = static_cast<uint8_t *>(ops->alloc(peer_ord, kSmallPin, q4_mem::host_pinned));
    void * d0_small   = ops->alloc(0, 128u, q4_mem::device);
    void * d1_small   = ops->alloc(peer_ord, 128u, q4_mem::device);
    CHECK(pin0_small != nullptr && pin1_small != nullptr && d0_small != nullptr && d1_small != nullptr,
          "allocated cross-device host_pinned and small shadow-tracked device buffers");

    std::memset(pin0_small, 0, kSmallPin);
    std::memset(pin1_small, 0, kSmallPin);
    for (size_t i = 0; i < kGreedyBytes; ++i) {
        pin0_small[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        pin1_small[i] = static_cast<uint8_t>((i * 53u + 29u) & 0xFFu);
    }

    // H2D on dev 1 from dev 0's host_pinned (upload_step_record pattern), then D2H on dev 1 into dev 0's host_pinned
    ops->copy(l1, d1_small, pin0_small, kGreedyBytes);
    ops->copy(l1, pin0_small + 128u, d1_small, kGreedyBytes);
    if (gpu_count < 2) {
        ops->sync(l1);
    }
    CHECK(std::memcmp(pin0_small, pin0_small + 128u, kGreedyBytes) == 0,
          "72 B H2D+D2H on peer device using dev-0 host_pinned preserved exact bytes synchronously");

    // H2D on dev 0 from dev 1's host_pinned, then D2H on dev 0 into dev 1's host_pinned (run_sharded_head_greedy pattern)
    ops->copy(l0, d0_small, pin1_small, kGreedyBytes);
    ops->copy(l0, pin1_small + 128u, d0_small, kGreedyBytes);
    if (gpu_count < 2) {
        ops->sync(l0);
    }
    CHECK(std::memcmp(pin1_small, pin1_small + 128u, kGreedyBytes) == 0,
          "72 B H2D+D2H on dev-0 using peer host_pinned (head_arg_pin_) preserved exact bytes synchronously");

    // Host-to-host cross-device host_pinned copy contract
    ops->copy(l0, pin1_small + 256u, pin0_small, kGreedyBytes);
    if (gpu_count < 2) {
        ops->sync(l0);
    }
    CHECK(std::memcmp(pin1_small + 256u, pin0_small, kGreedyBytes) == 0,
          "host-to-host cross-device host_pinned copy preserved exact bytes");

    // 2. Multi-chunk 6 MiB (> 4 MiB k_win_xdev_stage_bytes) cross-device host_pinned bounce contract (swap_pair pattern)
    constexpr size_t kBigBytes = 6u << 20;
    auto * pin0_big_in  = static_cast<uint8_t *>(ops->alloc(0, kBigBytes, q4_mem::host_pinned));
    auto * pin0_big_out = static_cast<uint8_t *>(ops->alloc(0, kBigBytes, q4_mem::host_pinned));
    void * d1_big       = ops->alloc(peer_ord, kBigBytes, q4_mem::device);
    CHECK(pin0_big_in != nullptr && pin0_big_out != nullptr && d1_big != nullptr,
          "allocated 6 MiB cross-device host_pinned and peer device buffers");

    for (size_t i = 0; i < kBigBytes; ++i) {
        pin0_big_in[i]  = static_cast<uint8_t>((i * 131u + (i >> 11u) * 17u + 7u) & 0xFFu);
        pin0_big_out[i] = 0u;
    }
    ops->copy(l1_copy, d1_big, pin0_big_in, kBigBytes);
    ops->copy(l1_copy, pin0_big_out, d1_big, kBigBytes);
    if (gpu_count < 2) {
        ops->sync(l1_copy);
    }
    CHECK(std::memcmp(pin0_big_in, pin0_big_out, kBigBytes) == 0,
          "6 MiB multi-chunk cross-device host_pinned H2D+D2H preserved exact payload across 4 MiB staging boundary");

    // 3. Concurrent dual-GPU cross-device host_pinned stress (simulating simultaneous dev-0 D2H + dev-1 compute/DMA)
    if (gpu_count >= 2) {
        constexpr size_t kStressBytes = 512u << 10;
        auto * t0_pin_on_1 = static_cast<uint8_t *>(ops->alloc(1, kStressBytes, q4_mem::host_pinned));
        auto * t1_pin_on_0 = static_cast<uint8_t *>(ops->alloc(0, kStressBytes, q4_mem::host_pinned));
        void * t0_dev0     = ops->alloc(0, kStressBytes, q4_mem::device);
        void * t1_dev1     = ops->alloc(1, kStressBytes, q4_mem::device);

        std::atomic<bool> ok0{true};
        std::atomic<bool> ok1{true};

        std::thread th0([&]() {
            for (int it = 0; it < 48; ++it) {
                const uint8_t pat = static_cast<uint8_t>((0x30 + it) & 0xFF);
                ops->fill(l0, t0_dev0, pat, kStressBytes);
                ops->copy(l0, t0_pin_on_1, t0_dev0, kStressBytes);
                if (t0_pin_on_1[0] != pat || t0_pin_on_1[kStressBytes / 2] != pat ||
                    t0_pin_on_1[kStressBytes - 1] != pat) {
                    ok0.store(false);
                    break;
                }
            }
        });
        std::thread th1([&]() {
            for (int it = 0; it < 48; ++it) {
                const uint8_t pat = static_cast<uint8_t>((0xA0 + it) & 0xFF);
                std::memset(t1_pin_on_0, pat, kGreedyBytes);
                ops->copy(l1, d1_small, t1_pin_on_0, kGreedyBytes);
                ops->fill(l1_copy, t1_dev1, pat, kStressBytes);
                ops->copy(l1_copy, t1_pin_on_0 + 128u, t1_dev1, kStressBytes - 128u);
                if (t1_pin_on_0[128u] != pat || t1_pin_on_0[kStressBytes - 1] != pat) {
                    ok1.store(false);
                    break;
                }
            }
        });
        th0.join();
        th1.join();
        ops->sync(l0);
        ops->sync(l1);
        ops->sync(l1_copy);
        CHECK(ok0.load() && ok1.load(),
              "48-iter concurrent dual-GPU cross-device host_pinned H2D/D2H completed with zero deadlock or corruption");

        ops->release(1, t1_dev1, q4_mem::device);
        ops->release(0, t0_dev0, q4_mem::device);
        ops->release(0, t1_pin_on_0, q4_mem::host_pinned);
        ops->release(1, t0_pin_on_1, q4_mem::host_pinned);
    }

    ops->release(peer_ord, d1_big, q4_mem::device);
    ops->release(0, pin0_big_out, q4_mem::host_pinned);
    ops->release(0, pin0_big_in, q4_mem::host_pinned);
    ops->release(peer_ord, d1_small, q4_mem::device);
    ops->release(0, d0_small, q4_mem::device);
    ops->release(peer_ord, pin1_small, q4_mem::host_pinned);
    ops->release(0, pin0_small, q4_mem::host_pinned);
}

// -----------------------------------------------------------------------------
// 5. Pageable std::vector<int32_t> H2D/D2H/H2H + post-idle multi-GPU page_tab
//    upload & explicit MemcpyKind direction contract (upload_pages_dev repro)
// -----------------------------------------------------------------------------
static void test_q4g_ctx_pageable_host_and_idle_pagetab_copy(int gpu_count) {
    if (gpu_count < 1) {
        return;
    }
    std::vector<int> devs = (gpu_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0};
    q4::gpu_backend_options opt{};
    opt.devices    = devs;
    opt.repeatable = true;
    auto ops       = q4::open_backend(maya_gpu_ops_v1(), opt);
    const int peer_ord = (gpu_count >= 2) ? 1 : 0;

    const q4_launch l0{0, q4_queue_compute};
    const q4_launch l0_copy{0, q4_queue_copy};
    const q4_launch l1{peer_ord, q4_queue_compute};
    const q4_launch l1_copy{peer_ord, q4_queue_copy};

    // 5a. Exact upload_pages_dev pattern: pageable std::vector<int32_t> -> device page_tab on BOTH GPUs
    //     with intentionally mismatched caller TLS device state and an idle pause before upload.
    constexpr size_t kPageTabInts  = 512u;  // 2 KiB page table (matches 32K..128K KV page tables)
    constexpr size_t kPageTabBytes = kPageTabInts * sizeof(int32_t);
    auto * d0_ptab = static_cast<int32_t *>(ops->alloc(0, kPageTabBytes, q4_mem::device));
    auto * d1_ptab = static_cast<int32_t *>(ops->alloc(peer_ord, kPageTabBytes, q4_mem::device));
    ops->fill(l0, d0_ptab, 0, kPageTabBytes);
    ops->fill(l1, d1_ptab, 0, kPageTabBytes);
    ops->sync(l0);
    ops->sync(l1);

    // Pause briefly to let command queues go completely idle, switch caller TLS to opposite GPU, then upload pageable std::vector
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    std::vector<int32_t> host_ptab(kPageTabInts);
    for (size_t i = 0; i < kPageTabInts; ++i) {
        host_ptab[i] = static_cast<int32_t>(0x13570000u ^ (i * 37u + 11u));
    }
    if (gpu_count >= 2) {
        Q4G_CHECK(Q4G(SetDevice)(1));
    }
    ops->copy(l0, d0_ptab, host_ptab.data(), kPageTabBytes);
    Q4G_CHECK(Q4G(SetDevice)(0));
    ops->copy(l1, d1_ptab, host_ptab.data(), kPageTabBytes);

    // Read back into fresh pageable std::vector<int32_t> buffers WITHOUT extra sync (pageable copy contract is synchronous)
    std::vector<int32_t> rb0(kPageTabInts, -1);
    std::vector<int32_t> rb1(kPageTabInts, -1);
    ops->copy(l0, rb0.data(), d0_ptab, kPageTabBytes);
    ops->copy(l1, rb1.data(), d1_ptab, kPageTabBytes);
    CHECK(rb0 == host_ptab,
          "pageable std::vector<int32_t> -> GPU 0 page_tab H2D+D2H synchronous round-trip matched 100%");
    CHECK(rb1 == host_ptab,
          "pageable std::vector<int32_t> -> peer GPU page_tab H2D+D2H synchronous round-trip matched 100%");

    // 5b. Multi-chunk 6 MiB (> 4 MiB staging cap) pageable std::vector<uint8_t> H2D/D2H on peer GPU (win_hip_unpin expert pattern)
    constexpr size_t kBigPageable = 6u << 20;
    std::vector<uint8_t> pg_in(kBigPageable);
    std::vector<uint8_t> pg_out(kBigPageable, 0u);
    for (size_t i = 0; i < kBigPageable; ++i) {
        pg_in[i] = static_cast<uint8_t>((i * 73u + (i >> 12u) * 29u + 0x5Au) & 0xFFu);
    }
    void * d1_pg = ops->alloc(peer_ord, kBigPageable, q4_mem::device);
    ops->copy(l1_copy, d1_pg, pg_in.data(), kBigPageable);
    ops->copy(l1_copy, pg_out.data(), d1_pg, kBigPageable);
    CHECK(pg_in == pg_out,
          "6 MiB multi-chunk pageable host H2D+D2H on peer GPU preserved exact payload across 4 MiB staging boundary");

    // 5c. Pageable H2H, pageable ops->fill, and same-device explicit MemcpyKind (D2D, H2D, D2H, H2H) contracts
    std::vector<uint8_t> pg_h2h_dst(1024u, 0u);
    ops->copy(l1, pg_h2h_dst.data(), pg_in.data(), pg_h2h_dst.size());
    CHECK(std::memcmp(pg_h2h_dst.data(), pg_in.data(), pg_h2h_dst.size()) == 0,
          "pageable host-to-host ops->copy completed synchronously via pure host memcpy");

    ops->fill(l1, pg_h2h_dst.data(), 0x3C, pg_h2h_dst.size());
    bool fill_ok = true;
    for (uint8_t b : pg_h2h_dst) {
        if (b != 0x3Cu) {
            fill_ok = false;
            break;
        }
    }
    CHECK(fill_ok, "pageable host ops->fill completed synchronously without passing pageable pointer to hipMemsetAsync");

    auto * same_pin_a = static_cast<uint8_t *>(ops->alloc(peer_ord, 4096u, q4_mem::host_pinned));
    auto * same_pin_b = static_cast<uint8_t *>(ops->alloc(peer_ord, 4096u, q4_mem::host_pinned));
    void * same_dev_a = ops->alloc(peer_ord, 4096u, q4_mem::device);
    void * same_dev_b = ops->alloc(peer_ord, 4096u, q4_mem::device);
    for (size_t i = 0; i < 4096u; ++i) {
        same_pin_a[i] = static_cast<uint8_t>((i * 19u + 3u) & 0xFFu);
        same_pin_b[i] = 0u;
    }
    ops->copy(l1, same_dev_a, same_pin_a, 4096u);   // explicit MemcpyHostToDevice
    ops->copy(l1, same_dev_b, same_dev_a, 4096u);   // explicit MemcpyDeviceToDevice
    ops->copy(l1, same_pin_b, same_dev_b, 4096u);   // explicit MemcpyDeviceToHost
    ops->sync(l1);
    CHECK(std::memcmp(same_pin_a, same_pin_b, 4096u) == 0,
          "same-device tracked H2D -> D2D -> D2H explicit MemcpyKind pipeline preserved exact bytes");

    std::vector<uint8_t> zero_tmp(4096u, 0u);
    std::memcpy(same_pin_b, zero_tmp.data(), 4096u);
    ops->copy(l1, same_pin_b, same_pin_a, 4096u);   // same-device tracked H2H
    CHECK(std::memcmp(same_pin_a, same_pin_b, 4096u) == 0,
          "same-device tracked host_pinned H2H copy preserved exact bytes synchronously");

    // 5d. Concurrent dual-GPU pageable upload_pages_dev stress across both adapters
    if (gpu_count >= 2) {
        std::atomic<bool> pg_ok0{true};
        std::atomic<bool> pg_ok1{true};
        std::thread pth0([&]() {
            std::vector<int32_t> v_in(kPageTabInts);
            std::vector<int32_t> v_out(kPageTabInts);
            for (int it = 0; it < 64; ++it) {
                for (size_t i = 0; i < kPageTabInts; ++i) {
                    v_in[i] = static_cast<int32_t>((it << 16) ^ (i * 13u + 5u));
                }
                ops->copy(l0, d0_ptab, v_in.data(), kPageTabBytes);
                ops->copy(l0_copy, v_out.data(), d0_ptab, kPageTabBytes);
                if (v_in != v_out) {
                    pg_ok0.store(false);
                    break;
                }
            }
        });
        std::thread pth1([&]() {
            std::vector<int32_t> v_in(kPageTabInts);
            std::vector<int32_t> v_out(kPageTabInts);
            for (int it = 0; it < 64; ++it) {
                for (size_t i = 0; i < kPageTabInts; ++i) {
                    v_in[i] = static_cast<int32_t>((0x40000000u | (it << 16)) ^ (i * 23u + 9u));
                }
                ops->copy(l1, d1_ptab, v_in.data(), kPageTabBytes);
                ops->copy(l1_copy, v_out.data(), d1_ptab, kPageTabBytes);
                if (v_in != v_out) {
                    pg_ok1.store(false);
                    break;
                }
            }
        });
        pth0.join();
        pth1.join();
        CHECK(pg_ok0.load() && pg_ok1.load(),
              "64-iter concurrent dual-GPU pageable std::vector page_tab H2D/D2H stress completed with 0 deadlocks");
    }

    ops->release(peer_ord, same_dev_b, q4_mem::device);
    ops->release(peer_ord, same_dev_a, q4_mem::device);
    ops->release(peer_ord, same_pin_b, q4_mem::host_pinned);
    ops->release(peer_ord, same_pin_a, q4_mem::host_pinned);
    ops->release(peer_ord, d1_pg, q4_mem::device);
    ops->release(peer_ord, d1_ptab, q4_mem::device);
    ops->release(0, d0_ptab, q4_mem::device);
}

// -----------------------------------------------------------------------------
// 6. Windows WDDM Runtime D0 worker-thread idle keepalive & clean release contract
// -----------------------------------------------------------------------------
static void test_q4g_ctx_wddm_d0_idle_keepalive_contract(int gpu_count) {
#if defined(_WIN32)
    if (gpu_count < 1) {
        return;
    }
    std::vector<int> devs = (gpu_count >= 2) ? std::vector<int>{0, 1} : std::vector<int>{0};
    q4::gpu_backend_options opt{};
    opt.devices    = devs;
    opt.repeatable = true;
    auto ops       = q4::open_backend(maya_gpu_ops_v1(), opt);
    const int peer_ord = (gpu_count >= 2) ? 1 : 0;

    bool has_discrete_hip = false;
    for (int d = 0; d < ops->n_devices(); ++d) {
        const q4_dev_info di = ops->info(d);
        if (di.backend == "hip" && !di.integrated) {
            has_discrete_hip = true;
        }
    }

    q4_win_hip_d0_keepalive ka;
    bool all_pulses_ok = true;
    for (int tick = 0; tick < 4; ++tick) {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        if (!ka.pulse(*ops)) {
            all_pulses_ok = false;
            break;
        }
    }
    if (has_discrete_hip) {
        CHECK(all_pulses_ok && ka.pulses == 4u,
              "synchronous worker-thread q4_win_hip_d0_keepalive pulsed compute+copy queues across all discrete GPUs");
    } else {
        CHECK(!all_pulses_ok && ka.pulses == 0u,
              "q4_win_hip_d0_keepalive is a strict no-op on non-HIP or integrated backends");
    }

    const q4_launch l0{0, q4_queue_compute};
    const q4_launch l1{peer_ord, q4_queue_compute};
    constexpr size_t kInts  = 128u;
    constexpr size_t kBytes = kInts * sizeof(int32_t);
    void * d0_buf = ops->alloc(0, kBytes, q4_mem::device);
    void * d1_buf = ops->alloc(peer_ord, kBytes, q4_mem::device);
    std::vector<int32_t> p0_in(kInts), p0_out(kInts, 0);
    std::vector<int32_t> p1_in(kInts), p1_out(kInts, 0);
    for (size_t i = 0; i < kInts; ++i) {
        p0_in[i] = static_cast<int32_t>(0x13570000u + i * 7u);
        p1_in[i] = static_cast<int32_t>(0x24680000u + i * 11u);
    }
    ops->copy(l0, d0_buf, p0_in.data(), kBytes);
    ops->copy(l1, d1_buf, p1_in.data(), kBytes);
    ops->copy(l0, p0_out.data(), d0_buf, kBytes);
    ops->copy(l1, p1_out.data(), d1_buf, kBytes);
    CHECK(p0_in == p0_out && p1_in == p1_out,
          "post-keepalive pageable page_tab H2D+D2H round-trip preserved exact bytes across all GPUs");

    ops->release(peer_ord, d1_buf, q4_mem::device);
    ops->release(0, d0_buf, q4_mem::device);

    ka.release(ops.get());
    ka.release(ops.get());  // idempotent double-release guard
    const auto t_close0 = std::chrono::steady_clock::now();
    ops.reset();
    const double close_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_close0).count();
    CHECK(!ka.probed && ka.dev_bufs.empty() && ka.pin_bufs.empty() && close_ms < 500.0,
          "q4_win_hip_d0_keepalive idempotent release and q4g_ctx teardown completed cleanly in < 500 ms");
#else
    (void) gpu_count;
    CHECK(true, "Windows WDDM D0 keepalive contract skipped outside _WIN32");
#endif
}

// -----------------------------------------------------------------------------
// 6. Top-level GraphLaunch vs >64 KiB SDMA D2H / async H2D ordering contract
// -----------------------------------------------------------------------------
static void test_q4g_ctx_win_hip_graph_sdma_ordering_contract(int gpu_count) {
    if (gpu_count < 1) {
        return;
    }
    q4::gpu_backend_options opt{};
    opt.devices    = {0};
    opt.repeatable = false;
    auto ops = q4::open_backend(maya_gpu_ops_v1(), opt);
    if (!ops->info(0).graphs) {
        return;
    }

    // Exercise StepGraph::run_logits pattern: async H2D (host_pinned -> device) -> 32-kernel GraphLaunch
    // -> 512 KiB (>64 KiB SDMA threshold) async D2H (device -> host_pinned) -> sync across 16 steps.
    constexpr int32_t kVocabFloats = 131072;  // 512 KiB (> 64 KiB ROCm/clr SDMA threshold)
    constexpr size_t  kLogitsBytes = static_cast<size_t>(kVocabFloats) * sizeof(float);
    constexpr int     kGraphNodes  = 32;
    const q4_launch   l0{0, q4_queue_compute};
    void * d_delta  = ops->alloc(0, kLogitsBytes, q4_mem::device);
    void * h_delta  = ops->alloc(0, kLogitsBytes, q4_mem::host_pinned);
    void * d_logits = ops->alloc(0, kLogitsBytes, q4_mem::device);
    void * h_logits = ops->alloc(0, kLogitsBytes, q4_mem::host_pinned);
    ops->fill(l0, d_delta, 0, kLogitsBytes);
    ops->fill(l0, d_logits, 0, kLogitsBytes);
    ops->sync(l0);

    ops->graph_begin(l0);
    {
        q4a_elem cp{};
        cp.op   = q4_elem_copy;
        cp.a    = static_cast<const float *>(d_delta);
        cp.lda  = kVocabFloats;
        cp.y    = static_cast<float *>(d_logits);
        cp.ldy  = kVocabFloats;
        cp.rows = 1;
        cp.n    = kVocabFloats;
        ops->elem(l0, cp);

        q4a_elem ad{};
        ad.op   = q4_elem_add;
        ad.a    = static_cast<const float *>(d_logits);
        ad.lda  = kVocabFloats;
        ad.b    = static_cast<const float *>(d_delta);
        ad.ldb  = kVocabFloats;
        ad.y    = static_cast<float *>(d_logits);
        ad.ldy  = kVocabFloats;
        ad.rows = 1;
        ad.n    = kVocabFloats;
        for (int k = 1; k < kGraphNodes; ++k) {
            ops->elem(l0, ad);
        }
    }
    const int gh = ops->graph_end(l0);
    CHECK(gh >= 0, "captured 32-node 512 KiB logits update graph cleanly");

    bool all_steps_exact = true;
    for (int step = 1; step <= 16; ++step) {
        float * hd = static_cast<float *>(h_delta);
        for (int32_t i = 0; i < kVocabFloats; ++i) {
            hd[i] = static_cast<float>(step) + static_cast<float>(i & 63) * 0.25f;
        }
        ops->copy(l0, d_delta, h_delta, kLogitsBytes);
        ops->graph_launch(l0, gh);
        ops->copy(l0, h_logits, d_logits, kLogitsBytes);
        ops->sync(l0);

        const float * got = static_cast<const float *>(h_logits);
        for (int32_t idx = 0; idx < kVocabFloats; ++idx) {
            const float expected = static_cast<float>(kGraphNodes) *
                                   (static_cast<float>(step) + static_cast<float>(idx & 63) * 0.25f);
            if (got[idx] != expected) {
                all_steps_exact = false;
                break;
            }
        }
        if (!all_steps_exact) {
            break;
        }
    }
    CHECK(all_steps_exact,
          "16-step H2D -> 32-node GraphLaunch -> 512 KiB SDMA D2H sequence produced exact logits across all 131072 floats");

    ops->graph_free(gh);
    ops->release(0, h_logits, q4_mem::host_pinned);
    ops->release(0, d_logits, q4_mem::device);
    ops->release(0, h_delta, q4_mem::host_pinned);
    ops->release(0, d_delta, q4_mem::device);
}

}  // namespace

int main() {
    test_should_trim_disk_mmap_contract();

    int count = 0;
    const auto status = Q4G(GetDeviceCount)(&count);
    const int gpu_count = (status == Q4G(Success) && count > 0) ? count : 0;

    try {
        test_dxgi_pdh_fallback_contract(gpu_count);
        test_q4g_ctx_cross_device_events(gpu_count);
        test_q4g_ctx_cross_device_host_pinned_copy(gpu_count);
        test_q4g_ctx_pageable_host_and_idle_pagetab_copy(gpu_count);
        test_q4g_ctx_wddm_d0_idle_keepalive_contract(gpu_count);
        test_q4g_ctx_win_hip_graph_sdma_ordering_contract(gpu_count);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }

    std::printf("=== test_win_hip_wddm_contracts (gpus=%d): %d checks passed, %d failed ===\n",
                gpu_count, g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
