// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// Phase 5B W3 / B5 / A05 / A09 / B05 / B06 / N09 / N10 / R35 / R39 real q4g_ops (gpu/q4g_backend.cu)
// regression test under CPU emulation (w32/w64) and ThreadSanitizer.

#define Q4G_BACKEND_ENABLE_TP_COMM_EMU 1

#include "gpu/q4g_ctx.cu"
#include "gpu/q4g_tp_allreduce.cu"
#include "gpu/q4g_tp_host_sum.cpp"
#include "gpu/q4g_attn.cu"
#include "gpu/q4g_attn_fast.cu"
#include "gpu/q4g_decode.cu"
#include "gpu/q4g_elem.cu"
#include "gpu/q4g_gdn.cu"
#include "gpu/q4g_gdn_fast.cu"
#include "gpu/q4g_gemm_tc.cu"
#include "gpu/q4g_pf_tc.cu"
#include "gpu/q4g_attn_pf.cu"
#include "gpu/q4g_gemm.cu"
#include "gpu/q4g_gemvf.cu"
#include "gpu/q4g_gemvp.cu"
#include "gpu/q4g_gemv.cu"
#include "gpu/q4g_gemvx.cu"
#include "gpu/q4g_dec_mm.cu"
#include "gpu/q4g_hc.cu"
#include "gpu/q4g_head.cu"
#include "gpu/q4g_hcfast.cu"
#include "gpu/q4g_moe.cu"
#include "gpu/q4g_moefast.cu"
#include "gpu/q4g_norm.cu"
#include "gpu/q4g_ple.cu"
#include "gpu/q4g_qsa.cu"
#include "gpu/q4g_selftest.cu"
#include "gpu/q4g_pfil.cu"
#include "gpu/q4g_fitq.cu"
#include "gpu/q4g_w12.cu"
#include "gpu/q4g_w34.cu"
#include "gpu/q4g_w567.cu"
#include "gpu/q4g_backend.cu"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(__SANITIZE_THREAD__)
// R36: Deterministic global allocator failure switch & attempt counter for real ~q4g_ops() & pinned destroy tests.
static thread_local bool     g_r36_fail_global_new = false;
static thread_local uint64_t g_r36_new_attempts    = 0u;
#    if defined(__GNUC__)
#        define R36_NOINLINE __attribute__((noinline))
#    else
#        define R36_NOINLINE
#    endif
R36_NOINLINE void * operator new(std::size_t sz) {
    ++g_r36_new_attempts;
    if (g_r36_fail_global_new) throw std::bad_alloc();
    void * p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
R36_NOINLINE void * operator new(std::size_t sz, const std::nothrow_t &) noexcept {
    ++g_r36_new_attempts;
    if (g_r36_fail_global_new) return nullptr;
    return std::malloc(sz ? sz : 1u);
}
R36_NOINLINE void operator delete(void * p) noexcept { std::free(p); }
R36_NOINLINE void operator delete(void * p, std::size_t) noexcept { std::free(p); }
R36_NOINLINE void operator delete(void * p, const std::nothrow_t &) noexcept { std::free(p); }
#    undef R36_NOINLINE
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", msg);
        ++g_pass;
    }
}

void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    bool        had_prev = false;
    std::string prev;
    ScopedEnv(const char * n, const char * val) : name(n) {
        const char * old = std::getenv(n);
        if (old != nullptr) {
            had_prev = true;
            prev     = old;
        }
        set_env_var(n, val);
    }
    ~ScopedEnv() {
        set_env_var(name.c_str(), had_prev ? prev.c_str() : nullptr);
    }
};

}  // namespace

int main() {
    set_env_var("Q4_EMU_DEVICES", "4");
    set_env_var("Q4_EMU_MEM_MB", "128");
    set_env_var("MAYA_Q4_GPU_PEER", "0");

    std::printf("=== Phase 5B W3 + B5 + A09 Real q4g_ops Backend Test (warp=%d) ===\n", Q4_EMU_WARP);

    // 1. W3/B06/N10: Per-device FuncSetAttribute checks run on EVERY identical emulated card (all 4 distinct ordinals),
    //    AND an injected late-ordinal (dev == 3) failure aborts startup cleanly (proving validation, not just counting).
    {
        q4g_pf_tc_reset_check_invocations();
        q4g_pf_tc_test_set_fail_dev(3);
        bool late_ord_failed = false;
        try {
            q4::gpu_backend_options bad_opt{};
            bad_opt.devices    = { 0, 1, 2, 3 };
            bad_opt.repeatable = true;
            auto bad_ops       = q4::make_gpu_native_test_ops(bad_opt);
            (void) bad_ops;
        } catch (const q4::error &) {
            late_ord_failed = true;
        }
        q4g_pf_tc_test_set_fail_dev(-1);
        const uint64_t fail_calls = q4g_pf_tc_check_invocations();
        check(late_ord_failed && fail_calls == 4u,
              "W3/B06/N10 injected late-ordinal (dev=3) startup check fails backend construction after checking 0..3");

        q4g_pf_tc_reset_check_invocations();
        q4::gpu_backend_options opt{};
        opt.devices    = { 0, 1, 2, 3 };
        opt.repeatable = true;
        auto ops       = q4::make_gpu_native_test_ops(opt);
        const uint64_t calls = q4g_pf_tc_check_invocations();
        auto devs_checked    = q4g_pf_tc_checked_devices();
        std::sort(devs_checked.begin(), devs_checked.end());
        const std::vector<int> expect_devs = { 0, 1, 2, 3 };
        check(calls == 4u && devs_checked == expect_devs,
              "W3/B06 q4g_pf_tc_check runs on every distinct identical device {0,1,2,3} (4 invocations)");

        // 2. B5/A09: Repeatable mode concurrent reserve_fast across 4 threads + OOB/overflow rejection on BOTH
        //    reserve_fast and reserve_fitq.
        uint64_t free_before[4] = {};
        for (int d = 0; d < 4; ++d) free_before[d] = ops->info(d).mem_free;

        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&, t]() {
                for (int iter = 0; iter < 50; ++iter) {
                    const int d = (t + iter) % 4;
                    ops->reserve_fast(d, 4096u + (uint64_t) iter * 64u);
                }
            });
        }
        for (auto & th : ths) th.join();

        bool mem_unchanged = true;
        for (int d = 0; d < 4; ++d) {
            if (ops->info(d).mem_free != free_before[d]) mem_unchanged = false;
        }
        bool oob_fast_neg = false, oob_fast_hi = false;
        bool oob_fitq_neg = false, oob_fitq_hi = false;
        bool ovf_fast = false, ovf_fitq = false;
        try { ops->reserve_fast(-1, 1024u); } catch (const q4::error &) { oob_fast_neg = true; }
        try { ops->reserve_fast(4, 1024u); } catch (const q4::error &) { oob_fast_hi = true; }
        try { ops->reserve_fitq(-1, 1024u); } catch (const q4::error &) { oob_fitq_neg = true; }
        try { ops->reserve_fitq(4, 1024u); } catch (const q4::error &) { oob_fitq_hi = true; }
        try { ops->reserve_fast(0, UINT64_MAX / 2u); } catch (const q4::error &) { ovf_fast = true; }
        try { ops->reserve_fitq(0, UINT64_MAX / 2u); } catch (const q4::error &) { ovf_fitq = true; }
        check(mem_unchanged && oob_fast_neg && oob_fast_hi && oob_fitq_neg && oob_fitq_hi && ovf_fast && ovf_fitq,
              "B5/A09 repeatable reserve_fast has 0 allocs/races; reserve_fast & reserve_fitq reject OOB/negative/overflow");
    }

    // 3. A09: Non-repeatable reserve_fast OOM preserves old allocation & q8_scratch_generation(dev);
    //    successful growth increments q8_scratch_generation(dev); concurrent reserve_fast + reserve_fitq + info TSan-clean.
    {
        q4::gpu_backend_options opt{};
        opt.devices    = { 0, 1, 2, 3 };
        opt.repeatable = false;
        auto ops       = q4::make_gpu_native_test_ops(opt);
        auto * base    = dynamic_cast<q4g_ops_base *>(ops.get());
        check(base != nullptr, "A09 test ops exposes q4g_ops_base::q8_scratch_generation(dev)");

        // Initial small allocation on device 0 -> generation advances from 0 to 1.
        const uint64_t gen0 = base ? base->q8_scratch_generation(0) : 999u;
        ops->reserve_fast(0, 4096u);
        const uint64_t gen1      = base ? base->q8_scratch_generation(0) : 999u;
        const uint64_t free_gen1 = ops->info(0).mem_free;

        // OOM allocation (> 128 MiB EMU VRAM) MUST fail WITHOUT freeing old allocation or bumping generation,
        // AND the preserved old Q8 scratch MUST produce exact outputs through a real mm() consumer!
        bool oom_threw = false;
        try {
            ops->reserve_fast(0, 200ull * 1024ull * 1024ull);
        } catch (const q4::error &) {
            oom_threw = true;
        }
        const uint64_t gen_after_oom  = base ? base->q8_scratch_generation(0) : 999u;
        const uint64_t free_after_oom = ops->info(0).mem_free;

        bool old_q8_consumer_ok = true;
        {
            constexpr int32_t kIn = 32, kOut = 8;
            const size_t q8_rb = 34u;
            std::vector<uint8_t> hw((size_t) kOut * q8_rb, 0u);
            for (int32_t r = 0; r < kOut; ++r) {
                hw[(size_t) r * q8_rb + 0u] = 0x00u;
                hw[(size_t) r * q8_rb + 1u] = 0x3cu;
                for (int k = 0; k < 32; ++k) hw[(size_t) r * q8_rb + 2u + (size_t) k] = 1u;
            }
            std::vector<float> hx((size_t) kIn, 1.5f), hy((size_t) kOut, -99.0f);
            void * dw = ops->alloc(0, hw.size(), q4_mem::device);
            void * dx = ops->alloc(0, hx.size() * sizeof(float), q4_mem::device);
            void * dy = ops->alloc(0, hy.size() * sizeof(float), q4_mem::device);
            q4_launch l0{0, q4_queue_compute};
            l0.mode.fast     = 1;
            l0.mode.any_fast = 1;
            l0.mode.fast_cls = q4fast_attn;
            ops->copy(l0, dw, hw.data(), hw.size());
            ops->copy(l0, dx, hx.data(), hx.size() * sizeof(float));
            q4a_mm arg{};
            arg.w.data      = static_cast<const uint8_t *>(dw);
            arg.w.type      = q4::T_Q8_0;
            arg.w.n_in      = kIn;
            arg.w.n_out     = kOut;
            arg.w.row_bytes = q8_rb;
            arg.x           = static_cast<const float *>(dx);
            arg.ldx         = kIn;
            arg.y           = static_cast<float *>(dy);
            arg.ldy         = kOut;
            arg.T           = 1;
            ops->mm(l0, arg);
            ops->sync(l0);
            ops->copy(l0, hy.data(), dy, hy.size() * sizeof(float));
            for (float v : hy) {
                if (!std::isfinite(v) || std::fabs(v - 48.0f) > 0.5f) old_q8_consumer_ok = false;
            }
            ops->release(0, dw, q4_mem::device);
            ops->release(0, dx, q4_mem::device);
            ops->release(0, dy, q4_mem::device);
        }

        // Subsequent valid growth succeeds and bumps generation from 1 to 2.
        ops->reserve_fast(0, 16384u);
        const uint64_t gen2 = base ? base->q8_scratch_generation(0) : 999u;
        check(gen0 == 0u && gen1 == 1u && oom_threw && gen_after_oom == gen1 && free_after_oom == free_gen1 &&
                  old_q8_consumer_ok && gen2 == 2u,
              "A09/N10 reserve_fast OOM preserves old Q8 buffer (verified via real mm()) & generation; growth bumps gen");

        // Concurrent reserve_fast + reserve_fitq + info across 4 threads (same and distinct devices).
        uint64_t free_before[4] = {};
        for (int d = 0; d < 4; ++d) free_before[d] = ops->info(d).mem_free;

        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&, t]() {
                for (int iter = 0; iter < 30; ++iter) {
                    const int d = (t + iter) % 4;
                    ops->reserve_fast(d, 1024u + (uint64_t) iter * 256u);
                    ops->reserve_fitq(d, 512u + (uint64_t) iter * 128u);
                    (void) ops->info(d).mem_free;
                    if (base != nullptr) (void) base->q8_scratch_generation(d);
                }
            });
        }
        for (auto & th : ths) th.join();

        bool allocated = true;
        for (int d = 0; d < 4; ++d) {
            if (ops->info(d).mem_free >= free_before[d]) allocated = false;
        }
        check(allocated,
              "B5/A09 concurrent reserve_fast + reserve_fitq + info allocates cleanly across 4 devices with 0 races");

        // 4. N08: Repeated q4g_pf_tc_check calls use fixed bounded per-device counters (no unbounded history growth).
        {
            q4g_pf_tc_reset_check_invocations();
            for (int iter = 0; iter < 50; ++iter) {
                const int d = iter % 4;
                (void) base->stream(q4_launch{d, q4_queue_compute});
                q4g_pf_tc_check();
            }
            const uint64_t total_calls = q4g_pf_tc_check_invocations();
            const uint64_t c0 = q4g_pf_tc_checked_device_count(0);
            const uint64_t c1 = q4g_pf_tc_checked_device_count(1);
            const uint64_t c2 = q4g_pf_tc_checked_device_count(2);
            const uint64_t c3 = q4g_pf_tc_checked_device_count(3);
            const auto devs_list = q4g_pf_tc_checked_devices();
            check(total_calls == 50u && c0 == 13u && c1 == 13u && c2 == 12u && c3 == 12u &&
                      devs_list.size() == 4u && q4g_pf_tc_checked_device_count(-1) == 0u &&
                      q4g_pf_tc_checked_device_count(100) == 0u,
                  "N08 q4g_pf_tc_check tracks exact bounded per-device counts with zero unbounded vector growth");
        }

        // 5. B06: Pure capability attribute & cache-key validation (maxThreadsPerBlock, SMEM+static, zero-gen wildcard).
        {
            const int dummy_a = 1, dummy_b = 2;
            const bool attrs_ok =
                q4g_cuda_cap_attrs_ok(70, 70, 70, 70, 80, 256, 256, 98304u, 256u, 79040u) &&
                !q4g_cuda_cap_attrs_ok(70, 70, 70, 70, 80, 128, 256, 98304u, 0u, 79040u) &&
                !q4g_cuda_cap_attrs_ok(70, 70, 70, 70, 80, 256, 256, 79040u, 128u, 79040u) &&
                !q4g_cuda_cap_attrs_ok(70, 70, 70, 70, 80, 256, 256, SIZE_MAX, 128u, SIZE_MAX - 64u) &&
                !q4g_cuda_cap_attrs_ok(75, 75, 80, 70, 80, 256, 256, 98304u, 0u, 79040u);
            const bool cache_key_ok =
                q4g_cuda_cap_cache_key_matches(5u, &dummy_a, 65536u, 256, 5u, &dummy_a, 65536u, 256) &&
                !q4g_cuda_cap_cache_key_matches(5u, &dummy_a, 65536u, 256, 0u, &dummy_a, 65536u, 256) &&
                !q4g_cuda_cap_cache_key_matches(0u, &dummy_a, 65536u, 256, 5u, &dummy_a, 65536u, 256) &&
                !q4g_cuda_cap_cache_key_matches(5u, &dummy_a, 65536u, 256, 5u, &dummy_b, 65536u, 256) &&
                !q4g_cuda_cap_cache_key_matches(5u, &dummy_a, 65536u, 256, 5u, &dummy_a, 65536u, 128) &&
                !q4g_cuda_cap_cache_key_matches(5u, &dummy_a, 65536u, 256, 5u, &dummy_a, 32768u, 256) &&
                !q4g_cuda_cap_cache_key_matches(5u, nullptr, 65536u, 256, 5u, nullptr, 65536u, 256);
            check(attrs_ok && cache_key_ok,
                  "B06 capability attrs enforce maxThreadsPerBlock/SMEM and reject zero-generation cache wildcards");
        }

        // 6. A09/N10: Pin scratch from graph_begin THROUGH pre-publication graph_end (concurrent growth during
        //    capture publication retains replaced Q8 & FitQ buffers; replaying real Q8 mm() consumer matches
        //    exact reference; failed buffer free preserves ownership for retry; producer->grow->deferred consumer
        //    misses by generation even on pointer alias and materializes exact RMSNorm output!).
        {
            constexpr int32_t kIn = 32, kOut = 16;
            const size_t q8_rb = 34u;
            std::vector<uint8_t> hw((size_t) kOut * q8_rb, 0u);
            for (int32_t r = 0; r < kOut; ++r) {
                hw[(size_t) r * q8_rb + 0u] = 0x00u;
                hw[(size_t) r * q8_rb + 1u] = 0x3cu;
                for (int k = 0; k < 32; ++k) hw[(size_t) r * q8_rb + 2u + (size_t) k] = 1u;
            }
            std::vector<float> hx((size_t) kIn, 1.0f);
            void * dw = ops->alloc(0, hw.size(), q4_mem::device);
            void * dx = ops->alloc(0, hx.size() * sizeof(float), q4_mem::device);
            void * dy = ops->alloc(0, (size_t) kOut * sizeof(float), q4_mem::device);
            q4_launch l0{0, q4_queue_compute};
            l0.mode.fast     = 1;
            l0.mode.any_fast = 1;
            l0.mode.fast_cls = q4fast_attn;
            ops->copy(l0, dw, hw.data(), hw.size());
            ops->copy(l0, dx, hx.data(), hx.size() * sizeof(float));
            ops->reserve_fast(0, 32768u);
            ops->reserve_fitq(0, 32768u);
            const uint64_t q8g_pre = base->q8_scratch_generation(0);
            const uint64_t fqg_pre = base->fitq_scratch_generation(0);

            q4a_mm mm_cap{};
            mm_cap.w.data      = static_cast<const uint8_t *>(dw);
            mm_cap.w.type      = q4::T_Q8_0;
            mm_cap.w.n_in      = kIn;
            mm_cap.w.n_out     = kOut;
            mm_cap.w.row_bytes = q8_rb;
            mm_cap.x           = static_cast<const float *>(dx);
            mm_cap.ldx         = kIn;
            mm_cap.y           = static_cast<float *>(dy);
            mm_cap.ldy         = kOut;
            mm_cap.T           = 1;

            struct PubHook {
                std::mutex              mu;
                std::condition_variable cv;
                bool                    entered = false;
                bool                    release = false;
            } ph;
            q4g_ctx_test_set_graph_end_hook(
                [](int, int, void * ud) {
                    auto * h = static_cast<PubHook *>(ud);
                    std::unique_lock<std::mutex> lk(h->mu);
                    h->entered = true;
                    h->cv.notify_all();
                    h->cv.wait(lk, [&]() { return h->release; });
                },
                &ph);

            int g = -1;
            std::thread capturer([&]() {
                ops->graph_begin(l0);
                ops->mm(l0, mm_cap);
                g = ops->graph_end(l0);
            });
            {
                std::unique_lock<std::mutex> lk(ph.mu);
                ph.cv.wait(lk, [&]() { return ph.entered; });
            }
            // Capture has ended on runtime, BEFORE executable publication: live_graphs()==0, live_graphs_or_captures()==1!
            const bool cap_pin_active = (base->live_graphs() == 0 && base->live_graphs_or_captures() == 1);
            ops->reserve_fast(0, 65536u);
            ops->reserve_fitq(0, 65536u);
            const uint64_t q8g_post   = base->q8_scratch_generation(0);
            const uint64_t fqg_post   = base->fitq_scratch_generation(0);
            const size_t   ret_prepub = base->retired_scratch_count(0);
            {
                std::lock_guard<std::mutex> lk(ph.mu);
                ph.release = true;
            }
            ph.cv.notify_all();
            capturer.join();
            q4g_ctx_test_set_graph_end_hook(nullptr, nullptr);

            // Replay the published graph and verify real Q8 consumer output!
            std::vector<float> sent((size_t) kOut, -77.0f), hy((size_t) kOut, 0.0f);
            ops->copy(l0, dy, sent.data(), sent.size() * sizeof(float));
            ops->graph_launch(l0, g);
            ops->sync(l0);
            ops->copy(l0, hy.data(), dy, hy.size() * sizeof(float));
            bool replay_mm_ok = true;
            for (float v : hy) {
                if (!std::isfinite(v) || std::fabs(v - 32.0f) > 0.5f) replay_mm_ok = false;
            }

            // FitQ OOM MUST fail without advancing fitq_scratch_generation or freeing active buffer.
            const uint64_t free_before_oom = ops->info(0).mem_free;
            bool fitq_oom_threw = false;
            try {
                ops->reserve_fitq(0, 200ull * 1024ull * 1024ull);
            } catch (const q4::error &) {
                fitq_oom_threw = true;
            }
            const uint64_t fqg_after_oom  = base->fitq_scratch_generation(0);
            const uint64_t free_after_oom = ops->info(0).mem_free;

            // A09: Inject a failed buffer release on graph_free -> retired scratch ownership MUST be preserved for retry!
            q4g_ctx_test_set_fail_free_once(true);
            ops->graph_free(g);
            const size_t ret_after_fail_free = base->retired_scratch_count(0);
            // Retry reclaim via an empty graph_begin/end/free cycle -> remaining retired buffers free cleanly to 0!
            ops->graph_begin(l0);
            const int g_reclaim = ops->graph_end(l0);
            ops->graph_free(g_reclaim);
            const size_t ret_after_retry = base->retired_scratch_count(0);

            ops->release(0, dw, q4_mem::device);
            ops->release(0, dx, q4_mem::device);
            ops->release(0, dy, q4_mem::device);
            check(g >= 0 && cap_pin_active && q8g_post == q8g_pre + 1u && fqg_post == fqg_pre + 1u &&
                      ret_prepub == 2u && replay_mm_ok && fitq_oom_threw && fqg_after_oom == fqg_post &&
                      free_after_oom == free_before_oom && base->live_graphs() == 0 &&
                      base->live_graphs_or_captures() == 0 && ret_after_fail_free > 0u && ret_after_retry == 0u,
                  "A09/N10 pre-publication capture pin + concurrent growth + real Q8 replay + failed-free retry ownership");

            // A09: Producer -> grow -> deferred consumer generation miss (even with same-address alias!) materializes exact RMSNorm.
            constexpr int32_t kN = 32;
            std::vector<float> h_src((size_t) kN, 2.0f), h_nw((size_t) kN, 1.5f), h_xn_sent((size_t) kN, -999.0f),
                h_xn_out((size_t) kN, 0.0f);
            float * d_src = static_cast<float *>(ops->alloc(0, (size_t) kN * sizeof(float), q4_mem::device));
            float * d_nw  = static_cast<float *>(ops->alloc(0, (size_t) kN * sizeof(float), q4_mem::device));
            float * d_xn  = static_cast<float *>(ops->alloc(0, (size_t) kN * sizeof(float), q4_mem::device));
            ops->copy(l0, d_src, h_src.data(), (size_t) kN * sizeof(float));
            ops->copy(l0, d_nw, h_nw.data(), (size_t) kN * sizeof(float));
            ops->copy(l0, d_xn, h_xn_sent.data(), (size_t) kN * sizeof(float));
            bool hit1 = false, mat1 = false, hit2 = true, mat2 = false;
            const bool c1 = q4g_backend_test_deferred_q8_cycle(ops.get(), l0, d_xn, d_src, d_nw, 1, kN,
                                                               /*grow=*/false, /*alias=*/false, hit1, mat1);
            const bool c2 = q4g_backend_test_deferred_q8_cycle(ops.get(), l0, d_xn, d_src, d_nw, 1, kN,
                                                               /*grow=*/true, /*alias=*/true, hit2, mat2);
            ops->sync(l0);
            ops->copy(l0, h_xn_out.data(), d_xn, (size_t) kN * sizeof(float));
            bool mat_vals_ok = true;
            for (float v : h_xn_out) {
                // RMSNorm(2.0, ..., 2.0) * 1.5 = (2.0 / sqrt(4.0 + 1e-5)) * 1.5 ~= 1.5f
                if (!std::isfinite(v) || std::fabs(v - 1.5f) > 1e-3f) mat_vals_ok = false;
            }
            ops->release(0, d_src, q4_mem::device);
            ops->release(0, d_nw, q4_mem::device);
            ops->release(0, d_xn, q4_mem::device);
            check(c1 && hit1 && !mat1 && c2 && !hit2 && mat2 && mat_vals_ok,
                  "A09 producer->grow->deferred consumer rejects aliased stale Q8 generation and materializes exact RMSNorm");
        }

        // 7. A09/N10: Concurrent fast Q8 mm() consumer submission pinned against concurrent reserve_fast/reserve_fitq
        //    growth and info() reads across 4 threads - verify EVERY iteration output & monotonic generations!
        {
            constexpr int32_t kIn  = 32;
            constexpr int32_t kOut = 16;
            const size_t q8_row_bytes = 34u;
            std::vector<uint8_t> h_w((size_t) kOut * q8_row_bytes, 0u);
            for (int32_t r = 0; r < kOut; ++r) {
                h_w[(size_t) r * q8_row_bytes + 0u] = 0x00u;
                h_w[(size_t) r * q8_row_bytes + 1u] = 0x3cu;
                for (int k = 0; k < 32; ++k) {
                    h_w[(size_t) r * q8_row_bytes + 2u + (size_t) k] = 1u;
                }
            }
            std::vector<float> h_x((size_t) kIn, 1.0f);
            void * d_w = ops->alloc(1, h_w.size(), q4_mem::device);
            void * d_x = ops->alloc(1, h_x.size() * sizeof(float), q4_mem::device);
            void * d_y = ops->alloc(1, (size_t) kOut * sizeof(float), q4_mem::device);
            q4_launch l1{1, q4_queue_compute};
            l1.mode.fast     = 1;
            l1.mode.any_fast = 1;
            l1.mode.fast_cls = q4fast_attn;
            ops->copy(l1, d_w, h_w.data(), h_w.size());
            ops->copy(l1, d_x, h_x.data(), h_x.size() * sizeof(float));
            ops->reserve_fast(1, 4096u);
            ops->reserve_fitq(1, 4096u);
            const uint64_t gq8_0 = base->q8_scratch_generation(1);
            const uint64_t gfq_0 = base->fitq_scratch_generation(1);

            q4a_mm mm_arg{};
            mm_arg.w.data      = static_cast<const uint8_t *>(d_w);
            mm_arg.w.type      = q4::T_Q8_0;
            mm_arg.w.n_in      = kIn;
            mm_arg.w.n_out     = kOut;
            mm_arg.w.row_bytes = q8_row_bytes;
            mm_arg.x           = static_cast<const float *>(d_x);
            mm_arg.ldx         = kIn;
            mm_arg.y           = static_cast<float *>(d_y);
            mm_arg.ldy         = kOut;
            mm_arg.T           = 1;

            std::atomic<bool> mm_ok{true};
            std::atomic<bool> gens_monotonic{true};
            std::thread t_consumer([&]() {
                std::vector<float> h_y((size_t) kOut, 0.0f);
                for (int i = 0; i < 20; ++i) {
                    ops->mm(l1, mm_arg);
                    ops->sync(l1);
                    ops->copy(l1, h_y.data(), d_y, h_y.size() * sizeof(float));
                    for (float v : h_y) {
                        if (!std::isfinite(v) || std::fabs(v - 32.0f) > 0.5f) {
                            mm_ok.store(false, std::memory_order_relaxed);
                        }
                    }
                }
            });
            std::thread t_grow_q8([&]() {
                uint64_t prev = base->q8_scratch_generation(1);
                for (int i = 0; i < 12; ++i) {
                    ops->reserve_fast(1, 4096u + (uint64_t) (i + 1) * 2048u);
                    const uint64_t cur = base->q8_scratch_generation(1);
                    if (cur < prev) gens_monotonic.store(false, std::memory_order_relaxed);
                    prev = cur;
                }
            });
            std::thread t_grow_fitq([&]() {
                uint64_t prev = base->fitq_scratch_generation(1);
                for (int i = 0; i < 12; ++i) {
                    ops->reserve_fitq(1, 4096u + (uint64_t) (i + 1) * 2048u);
                    const uint64_t cur = base->fitq_scratch_generation(1);
                    if (cur < prev) gens_monotonic.store(false, std::memory_order_relaxed);
                    prev = cur;
                }
            });
            std::thread t_info([&]() {
                for (int i = 0; i < 25; ++i) {
                    (void) ops->info(1).caps.fitq_imma_state;
                }
            });
            t_consumer.join();
            t_grow_q8.join();
            t_grow_fitq.join();
            t_info.join();
            const bool advanced = (base->q8_scratch_generation(1) > gq8_0 && base->fitq_scratch_generation(1) > gfq_0);
            ops->release(1, d_w, q4_mem::device);
            ops->release(1, d_x, q4_mem::device);
            ops->release(1, d_y, q4_mem::device);
            check(mm_ok.load() && gens_monotonic.load() && advanced,
                  "A09/N10 concurrent pinned Q8 mm() + reserve_fast + reserve_fitq + info checks EVERY iter & monotonic gens");
        }
    }

    // 8. N09 + B05 + R39 + A05 + R35/N10: Real q4g_ops::tp_comm_* slot table, event RAII, generation-tagged
    //    comm_id rejection, all-rank null validation, deferred credit + unsafe-endpoint quarantine, and TSan races!
    {
        ScopedEnv peer_on("MAYA_Q4_GPU_PEER", nullptr);
        q4g_peer_invalidate_all();

        q4::gpu_backend_options opt{};
        opt.devices    = { 0, 1, 2, 3 };
        opt.repeatable = false;
        auto   ops     = q4::make_gpu_native_test_ops(opt);
        auto * base    = dynamic_cast<q4g_ops_base *>(ops.get());
        const int32_t devs[4] = { 0, 1, 2, 3 };

        // 8a. N09: Inject slot-table insertion throw AFTER all native pre/post events are created -> 0 leaked events!
        {
            const uint64_t c0 = q4g_backend_test_tp_event_created_count();
            const uint64_t d0 = q4g_backend_test_tp_event_destroyed_count();
            q4g_backend_test_set_fail_slot_insert(true);
            bool threw = false;
            int32_t cid = -1;
            try {
                (void) ops->tp_comm_create(devs, 4u, 8192u, 0u, false, &cid, nullptr, nullptr);
            } catch (const std::bad_alloc &) {
                threw = true;
            }
            q4g_backend_test_set_fail_slot_insert(false);
            const uint64_t c1 = q4g_backend_test_tp_event_created_count();
            const uint64_t d1 = q4g_backend_test_tp_event_destroyed_count();
            check(threw && cid == -1 && (c1 - c0) == 8u && (d1 - d0) == 8u && c1 == d1,
                  "N09 tp_comm_create slot-table growth throw destroys all 8 created native events (created == destroyed)");
        }

        // 8b. R39 + B05: All-rank null validation on fast_1k path (first, last, all-null) -> 0 launches, 0 credit,
        //     0 quarantine; then destroy & reuse slot 0 -> stale comm_id_1 rejected across all ops!
        {
            int32_t cid1 = -1;
            const bool created1 = ops->tp_comm_create(devs, 4u, 8192u, 0u, false, &cid1, nullptr, nullptr);
            auto * comm1 = q4g_backend_test_get_tp_comm(ops.get(), cid1);
            if (comm1) comm1->test_enable_fast_1k_emu();

            std::vector<float *>       din(4), dout(4);
            std::vector<const float *> cin(4);
            for (int r = 0; r < 4; ++r) {
                din[r]  = static_cast<float *>(ops->alloc(r, 1024u * sizeof(float), q4_mem::device));
                dout[r] = static_cast<float *>(ops->alloc(r, 1024u * sizeof(float), q4_mem::device));
                cin[r]  = din[r];
            }
            const uint64_t launches0 = comm1 ? comm1->gpu_launch_count() : 999u;
            const uint64_t calls0    = comm1 ? comm1->stats_snapshot().calls : 999u;

            bool null_first_threw = false, null_last_threw = false, all_null_threw = false;
            {
                std::vector<float *> bad_out = dout;
                bad_out[0] = nullptr;
                try { ops->tp_comm_all_reduce(cid1, cin.data(), bad_out.data(), 1024u, nullptr, false); }
                catch (const std::invalid_argument &) { null_first_threw = true; }
            }
            {
                std::vector<float *> bad_out = dout;
                bad_out[3] = nullptr;
                try { ops->tp_comm_all_reduce(cid1, cin.data(), bad_out.data(), 1024u, nullptr, false); }
                catch (const std::invalid_argument &) { null_last_threw = true; }
            }
            {
                std::vector<float *> bad_out(4, nullptr);
                try { ops->tp_comm_all_reduce(cid1, cin.data(), bad_out.data(), 1024u, nullptr, false); }
                catch (const std::invalid_argument &) { all_null_threw = true; }
            }
            const uint64_t launches1 = comm1 ? comm1->gpu_launch_count() : 999u;
            const uint64_t calls1    = comm1 ? comm1->stats_snapshot().calls : 999u;
            const bool     not_quar  = comm1 && !comm1->is_quarantined();
            check(created1 && comm1 != nullptr && null_first_threw && null_last_threw && all_null_threw &&
                      launches1 == launches0 && calls1 == calls0 && not_quar,
                  "R39 tp_comm_all_reduce rejects null first/last/all destinations before sequence/launch (0 launches, 0 quar)");

            // B05: Destroy cid1 and create cid2 reusing slot index 0 with a NEW generation -> cid1 rejected everywhere!
            ops->tp_comm_destroy(cid1);
            int32_t cid2 = -1;
            const bool created2 = ops->tp_comm_create(devs, 4u, 8192u, 0u, false, &cid2, nullptr, nullptr);
            const bool reused_idx_diff_gen = created2 && ((cid1 & 0xFF) == (cid2 & 0xFF)) && (cid1 != cid2);
            bool stale_ar_threw = false, stale_sync_threw = false, stale_rep_threw = false, stale_flush_threw = false;
            try { ops->tp_comm_all_reduce(cid1, cin.data(), dout.data(), 256u, nullptr, false); }
            catch (const q4::error &) { stale_ar_threw = true; }
            try { ops->tp_comm_sync(cid1); }
            catch (const q4::error &) { stale_sync_threw = true; }
            try { ops->tp_comm_replay(cid1, 0); }
            catch (const q4::error &) { stale_rep_threw = true; }
            try { ops->tp_comm_flush_rank_accounting(cid1, false, 0u, 0u); }
            catch (const q4::error &) { stale_flush_threw = true; }
            const bool stale_sup_false = !ops->tp_comm_supports_rank_sync(cid1, 256u);

            // Real q4g_backend concurrent TSan slot/pending-count/sync/reset race on cid2!
            auto * comm2 = q4g_backend_test_get_tp_comm(ops.get(), cid2);
            if (comm2) comm2->test_enable_device_sync_emu();
            std::atomic<bool> stop_poll{false};
            std::atomic<uint64_t> polls{0u};
            std::thread poller([&]() {
                while (!stop_poll.load(std::memory_order_acquire)) {
                    (void) ops->tp_comm_supports_rank_sync(cid2, 256u);
                    if (comm2) {
                        for (int r = 0; r < 4; ++r) (void) comm2->pending_rank_op_count(r);
                    }
                    polls.fetch_add(1u, std::memory_order_relaxed);
                }
            });
            for (int step = 0; step < 6; ++step) {
                if (comm2) {
                    comm2->test_preseed_sync_flags_emu((uint64_t) (step + 1));
                    comm2->test_preseed_sync_commit_emu((uint64_t) (step + 1), true, true);
                }
                std::vector<std::thread> rths;
                for (int r = 0; r < 4; ++r) {
                    rths.emplace_back([&, r]() {
                        (void) ops->tp_comm_all_reduce_rank(cid2, q4_launch{r, q4_queue_compute}, r, din[r], dout[r],
                                                            256u, nullptr);
                    });
                }
                for (auto & th : rths) th.join();
                ops->tp_comm_flush_rank_accounting(cid2, false, 0u, 0u);
            }
            stop_poll.store(true, std::memory_order_release);
            poller.join();
            const uint64_t calls_cid2 = comm2 ? comm2->stats_snapshot().calls : 0u;
            ops->tp_comm_destroy(cid2);
            for (int r = 0; r < 4; ++r) {
                ops->release(r, din[r], q4_mem::device);
                ops->release(r, dout[r], q4_mem::device);
            }
            check(reused_idx_diff_gen && stale_ar_threw && stale_sync_threw && stale_rep_threw && stale_flush_threw &&
                      stale_sup_false && calls_cid2 == 6u && polls.load() > 0u,
                  "B05/R35/N10 generation-tagged comm_id rejects stale reused slot & real backend rank/poll TSan race passes");
        }

        // 8c. A05: Injected post-handoff failure + failed drain in tp_comm_all_reduce AND tp_comm_replay ->
        //     withholds credit, latches device_drain_unsafe on ALL ranks, and quarantines caller allocations on release!
        {
            q4::gpu_backend_options opt_a05{};
            opt_a05.devices    = { 0, 1, 2, 3 };
            opt_a05.repeatable = false;
            auto   ops_a05     = q4::make_gpu_native_test_ops(opt_a05);
            auto * base_a05    = dynamic_cast<q4g_ops_base *>(ops_a05.get());
            int32_t cid = -1;
            (void) ops_a05->tp_comm_create(devs, 4u, 32768u, 3u /*HostSummerBf16 -> prefers_comm_streams*/, false, &cid,
                                           nullptr, nullptr);
            auto * comm = q4g_backend_test_get_tp_comm(ops_a05.get(), cid);
            std::vector<float *>       din(4), dout(4);
            std::vector<const float *> cin(4);
            for (int r = 0; r < 4; ++r) {
                din[r]  = static_cast<float *>(ops_a05->alloc(r, 1024u * sizeof(float), q4_mem::device));
                dout[r] = static_cast<float *>(ops_a05->alloc(r, 1024u * sizeof(float), q4_mem::device));
                cin[r]  = din[r];
            }
            const uint64_t qres0 = q4g_ctx_quarantined_resource_count();
            if (comm) comm->set_test_fail_retire(true);
            q4g_backend_test_set_fail_tp_post_ev(true);
            bool ar_post_threw = false;
            try {
                ops_a05->tp_comm_all_reduce(cid, cin.data(), dout.data(), 1024u, nullptr, false);
            } catch (const q4::error &) {
                ar_post_threw = true;
            }
            q4g_backend_test_set_fail_tp_post_ev(false);
            const uint64_t calls_after_fail = comm ? comm->stats_snapshot().calls : 999u;
            bool all_unsafe = (base_a05 != nullptr);
            for (int r = 0; r < 4 && all_unsafe; ++r) {
                if (!base_a05->device_drain_unsafe(r)) all_unsafe = false;
            }
            // Releasing caller allocations on unsafe endpoints MUST transfer them to quarantine!
            for (int r = 0; r < 4; ++r) {
                ops_a05->release(r, din[r], q4_mem::device);
                ops_a05->release(r, dout[r], q4_mem::device);
            }
            const uint64_t qres1 = q4g_ctx_quarantined_resource_count();
            ops_a05->tp_comm_destroy(cid);
            check(ar_post_threw && calls_after_fail == 0u && all_unsafe && qres1 >= qres0 + 8u,
                  "A05 tp_comm_all_reduce post-event fail + failed drain withholds credit, latches unsafe, quarantines allocs");
        }
        {
            q4::gpu_backend_options opt_rep{};
            opt_rep.devices    = { 0, 1, 2, 3 };
            opt_rep.repeatable = false;
            auto   ops_rep     = q4::make_gpu_native_test_ops(opt_rep);
            auto * base_rep    = dynamic_cast<q4g_ops_base *>(ops_rep.get());
            int32_t cid = -1;
            (void) ops_rep->tp_comm_create(devs, 4u, 8192u, 0u, false, &cid, nullptr, nullptr);
            auto * comm = q4g_backend_test_get_tp_comm(ops_rep.get(), cid);
            std::vector<float *>       din(4), dout(4);
            std::vector<const float *> cin(4);
            for (int r = 0; r < 4; ++r) {
                din[r]  = static_cast<float *>(ops_rep->alloc(r, 1024u * sizeof(float), q4_mem::device));
                dout[r] = static_cast<float *>(ops_rep->alloc(r, 1024u * sizeof(float), q4_mem::device));
                cin[r]  = din[r];
            }
            const int32_t gid = ops_rep->tp_comm_capture(cid, cin.data(), dout.data(), 1024u, nullptr);
            if (comm) comm->set_test_fail_retire(true);
            q4g_backend_test_set_fail_tp_post_ev(true);
            bool rep_post_threw = false;
            try {
                ops_rep->tp_comm_replay(cid, gid);
            } catch (const q4::error &) {
                rep_post_threw = true;
            }
            q4g_backend_test_set_fail_tp_post_ev(false);
            const uint64_t rep_calls = comm ? comm->stats_snapshot().graph_replays : 999u;
            bool all_unsafe = (base_rep != nullptr);
            for (int r = 0; r < 4 && all_unsafe; ++r) {
                if (!base_rep->device_drain_unsafe(r)) all_unsafe = false;
            }
            for (int r = 0; r < 4; ++r) {
                ops_rep->release(r, din[r], q4_mem::device);
                ops_rep->release(r, dout[r], q4_mem::device);
            }
            ops_rep->tp_comm_destroy(cid);
            check(gid >= 0 && rep_post_threw && rep_calls == 0u && all_unsafe,
                  "A05 tp_comm_replay post-event fail + failed drain withholds replay credit and latches unsafe endpoints");
        }
        // 8d. A09: Same-generation / same-address write invalidation on live deferred Q8 cache via fill(),
        //     copy(), and cross-queue mismatch; per-queue unmatched graph_end does not decrement another
        //     queue's active_captures; older tc_/moe_pf_ scratch pinned across live graphs; multi-buffer
        //     teardown clears each freed pointer immediately on mid-way free failure!
        {
            q4::gpu_backend_options opt_a09{};
            opt_a09.devices    = { 0 };
            opt_a09.repeatable = false;
            auto   ops_a09     = q4::make_gpu_native_test_ops(opt_a09);
            auto * base_a09    = dynamic_cast<q4g_ops_base *>(ops_a09.get());
            ops_a09->reserve_fast(0, 4096u);
            constexpr int32_t kT = 2, kN = 128;
            const size_t x_bytes = (size_t) kT * (size_t) kN * sizeof(float);
            float * d_x   = static_cast<float *>(ops_a09->alloc(0, x_bytes, q4_mem::device));
            float * d_src = static_cast<float *>(ops_a09->alloc(0, x_bytes, q4_mem::device));
            float * d_nw  = static_cast<float *>(ops_a09->alloc(0, (size_t) kN * sizeof(float), q4_mem::device));
            float * d_z   = static_cast<float *>(ops_a09->alloc(0, x_bytes, q4_mem::device));
            std::vector<float> h_ones((size_t) kT * (size_t) kN, 1.0f);
            std::vector<float> h_twos((size_t) kT * (size_t) kN, 2.0f);
            std::vector<float> h_zeros((size_t) kT * (size_t) kN, 0.0f);
            std::vector<float> h_nw((size_t) kN, 1.0f);
            ops_a09->copy(q4_launch{0, q4_queue_compute}, d_x, h_ones.data(), x_bytes);
            ops_a09->copy(q4_launch{0, q4_queue_compute}, d_src, h_twos.data(), x_bytes);
            ops_a09->copy(q4_launch{0, q4_queue_compute}, d_nw, h_nw.data(), (size_t) kN * sizeof(float));
            ops_a09->copy(q4_launch{0, q4_queue_compute}, d_z, h_zeros.data(), x_bytes);

            // Control: produce -> immediate consume on same queue hits cleanly.
            bool hit_ctrl = false, mat_ctrl = false;
            q4g_backend_test_deferred_q8_produce(ops_a09.get(), q4_launch{0, q4_queue_compute}, d_x, kT, kN);
            q4g_backend_test_deferred_q8_consume(ops_a09.get(), q4_launch{0, q4_queue_compute}, d_x, d_src, d_nw,
                                                 kT, kN, false, hit_ctrl, mat_ctrl);

            // A09 fill() invalidation at same address + same q8 generation -> MUST miss & rematerialize!
            bool hit_fill = true, mat_fill = false;
            q4g_backend_test_deferred_q8_produce(ops_a09.get(), q4_launch{0, q4_queue_compute}, d_x, kT, kN);
            ops_a09->fill(q4_launch{0, q4_queue_compute}, d_x, 0, x_bytes);
            q4g_backend_test_deferred_q8_consume(ops_a09.get(), q4_launch{0, q4_queue_compute}, d_x, d_src, d_nw,
                                                 kT, kN, true, hit_fill, mat_fill);
            std::vector<float> h_out_fill((size_t) kT * (size_t) kN, -9.0f);
            ops_a09->copy(q4_launch{0, q4_queue_compute}, h_out_fill.data(), d_x, x_bytes);
            ops_a09->sync(q4_launch{0, q4_queue_compute});
            bool fill_num_ok = true;
            for (float v : h_out_fill) {
                if (!std::isfinite(v) || std::fabs(v - 1.0f) > 1e-3f) fill_num_ok = false;
            }

            // A09 copy() invalidation at same address + same q8 generation -> MUST miss!
            bool hit_copy = true, mat_copy = false;
            q4g_backend_test_deferred_q8_produce(ops_a09.get(), q4_launch{0, q4_queue_compute}, d_x, kT, kN);
            ops_a09->copy(q4_launch{0, q4_queue_compute}, d_x, d_z, x_bytes);
            q4g_backend_test_deferred_q8_consume(ops_a09.get(), q4_launch{0, q4_queue_compute}, d_x, d_src, d_nw,
                                                 kT, kN, true, hit_copy, mat_copy);

            // A09 cross-queue mismatch (produced on compute, consumed on copy queue) -> MUST miss!
            bool hit_xqueue = true, mat_xqueue = false;
            q4g_backend_test_deferred_q8_produce(ops_a09.get(), q4_launch{0, q4_queue_compute}, d_x, kT, kN);
            q4g_backend_test_deferred_q8_consume(ops_a09.get(), q4_launch{0, q4_queue_copy}, d_x, d_src, d_nw,
                                                 kT, kN, true, hit_xqueue, mat_xqueue);

            check(hit_ctrl && !mat_ctrl && !hit_fill && mat_fill && fill_num_ok && !hit_copy && mat_copy &&
                      !hit_xqueue && mat_xqueue,
                  "A09 live deferred Q8 cache invalidates on fill(), copy(), and cross-queue even at identical address/gen");

            // A09 per-queue graph_end active_captures: unmatched graph_end on copy queue MUST NOT
            // decrement compute queue's active capture count!
            ops_a09->graph_begin(q4_launch{0, q4_queue_compute});
            const int cap_after_begin = base_a09 ? base_a09->live_graphs_or_captures() : -1;
            bool unmatched_end_threw = false;
            try {
                (void) ops_a09->graph_end(q4_launch{0, q4_queue_copy});
            } catch (const std::exception &) {
                unmatched_end_threw = true;
            }
            const int cap_after_bad_end = base_a09 ? base_a09->live_graphs_or_captures() : -1;
            const int g_ok = ops_a09->graph_end(q4_launch{0, q4_queue_compute});
            if (g_ok >= 0) ops_a09->graph_free(g_ok);
            const int cap_after_good_end = base_a09 ? base_a09->live_graphs_or_captures() : -1;
            check(cap_after_begin == 1 && unmatched_end_threw && cap_after_bad_end == 1 && cap_after_good_end == 0,
                  "A09 unmatched graph_end on another queue does not decrement active_captures of capturing queue");

            // A09 older tc_/moe_pf_ scratch buffers pinned across live graph while grown!
            q4g_backend_test_grow_tc_and_moe_pf(ops_a09.get(), 0, 256u, 256u);
            const uint64_t free_before_pin = ops_a09->info(0).mem_free;
            ops_a09->graph_begin(q4_launch{0, q4_queue_compute});
            const int g_pin = ops_a09->graph_end(q4_launch{0, q4_queue_compute});
            q4g_backend_test_grow_tc_and_moe_pf(ops_a09.get(), 0, 2048u, 2048u);
            const uint64_t free_while_live = ops_a09->info(0).mem_free;
            ops_a09->graph_free(g_pin);
            const uint64_t free_after_free = ops_a09->info(0).mem_free;
            // While g_pin is live, old 256-float tc_/moe_pf_ allocations stay pinned (free drops by old+new);
            // freeing g_pin retires & releases the pinned old buffers (free increases)!
            check(g_pin >= 0 && free_while_live + 8192u < free_before_pin && free_after_free > free_while_live,
                  "A09 tc_/moe_pf_ scratch buffers stay pinned across live graphs until retirement");

            // A09 multi-buffer teardown clears each freed pointer immediately on mid-way free failure!
            q4g_backend_test_alloc_tc_pair(ops_a09.get(), 0, 1024u, 1024u, 1024u);
            q4g_ctx_test_set_fail_free_once(true);
            bool clear_threw = false;
            try {
                ops_a09->reserve_tc(0, q4_tc_budget{});
            } catch (const std::exception &) {
                clear_threw = true;
            }
            q4g_ctx_test_set_fail_free_once(false);
            // Second clear MUST succeed with zero double-free (first pointer was already cleared before failure!).
            bool second_clear_ok = true;
            try {
                ops_a09->reserve_tc(0, q4_tc_budget{});
            } catch (const std::exception &) {
                second_clear_ok = false;
            }
            ops_a09->release(0, d_x, q4_mem::device);
            ops_a09->release(0, d_src, q4_mem::device);
            ops_a09->release(0, d_nw, q4_mem::device);
            ops_a09->release(0, d_z, q4_mem::device);
            check(clear_threw && second_clear_ok,
                  "A09 multi-buffer reserve_tc(0) clears freed pointers immediately on mid-way free failure (no double free)");
        }

        // 8e. R47 (N10): Post-free address reuse race asserting EXACT same recycled address (p2 == p1) in Release!
        {
            q4::gpu_backend_options opt_r47{};
            opt_r47.devices    = { 0 };
            opt_r47.repeatable = false;
            auto   ops_r47     = q4::make_gpu_native_test_ops(opt_r47);
            auto * base_r47    = dynamic_cast<q4g_ops_base *>(ops_r47.get());
            bool   hook_ran    = false;
            bool   same_addr   = false;
            void * p_keep      = nullptr;
            for (int iter = 0; iter < 32 && !same_addr; ++iter) {
                void * p1 = ops_r47->alloc(0, 4096u, q4_mem::device);
                void * p2 = nullptr;
                struct R47HookCtx {
                    q4_dev_ops * ops;
                    void **      p2_out;
                    bool *       ran_out;
                } hctx{ ops_r47.get(), &p2, &hook_ran };
                q4g_ctx_test_set_post_free_hook(
                    [](int /*dev*/, int /*kind*/, void * ud) {
                        auto * c = static_cast<R47HookCtx *>(ud);
                        *c->ran_out = true;
                        // Allocate inside post-free hook (immediately after native Free, before retiring erase!).
                        *c->p2_out = c->ops->alloc(0, 4096u, q4_mem::device);
                    },
                    &hctx);
                ops_r47->release(0, p1, q4_mem::device);
                q4g_ctx_test_set_post_free_hook(nullptr, nullptr);
                if (p2 == p1) {
                    same_addr = true;
                    p_keep    = p2;
                } else if (iter == 31) {
                    p_keep = p2;
                } else if (p2 != nullptr) {
                    ops_r47->release(0, p2, q4_mem::device);
                }
            }
            // Mark dev 0 unsafe and release p_keep -> MUST be recognized & quarantined (NEVER erased by p1's release!).
            const uint64_t q0 = q4g_ctx_quarantined_resource_count();
            if (base_r47) base_r47->mark_device_drain_unsafe(0);
            ops_r47->release(0, p_keep, q4_mem::device);
            const uint64_t q1 = q4g_ctx_quarantined_resource_count();
#if !defined(__SANITIZE_THREAD__)
            check(hook_ran && p_keep != nullptr && same_addr && q1 > q0,
                  "R47 concurrent alloc with EXACT same recycled address (p2 == p1) preserves new entry in allocs map");
#else
            check(hook_ran && p_keep != nullptr && q1 > q0,
                  "R47 concurrent alloc/address reuse during native Free() preserves new entry in allocs map");
#endif
        }

        // 8f. R49 + A05 + R36 + B05: Null outer tables in tp_comm_capture; failed rank/HC/barrier/fast_1k + failed
        //     drain latches unsafe endpoints immediately before unwind; sync_after=true keeps credit provisional;
        //     R36 preallocated TP event quarantine + checked reclaim; B05 writer contention vs concurrent preflight!
        {
            q4::gpu_backend_options opt_r49{};
            opt_r49.devices    = { 0, 1, 2, 3 };
            opt_r49.repeatable = false;
            auto   ops_r49     = q4::make_gpu_native_test_ops(opt_r49);
            auto * base_r49    = dynamic_cast<q4g_ops_base *>(ops_r49.get());
            int32_t cid = -1;
            (void) ops_r49->tp_comm_create(devs, 4u, 8192u, 0u, false, &cid, nullptr, nullptr);
            std::vector<float *>       din(4), dout(4);
            std::vector<const float *> cin(4);
            for (int r = 0; r < 4; ++r) {
                din[r]  = static_cast<float *>(ops_r49->alloc(r, 1024u * sizeof(float), q4_mem::device));
                dout[r] = static_cast<float *>(ops_r49->alloc(r, 1024u * sizeof(float), q4_mem::device));
                cin[r]  = din[r];
            }
            bool cap_null_in = false, cap_null_out = false, cap_null_elem = false;
            try { (void) ops_r49->tp_comm_capture(cid, nullptr, dout.data(), 1024u, nullptr); }
            catch (const std::invalid_argument &) { cap_null_in = true; }
            try { (void) ops_r49->tp_comm_capture(cid, cin.data(), nullptr, 1024u, nullptr); }
            catch (const std::invalid_argument &) { cap_null_out = true; }
            {
                std::vector<float *> bad_o = dout;
                bad_o[2] = nullptr;
                try { (void) ops_r49->tp_comm_capture(cid, cin.data(), bad_o.data(), 1024u, nullptr); }
                catch (const std::invalid_argument &) { cap_null_elem = true; }
            }
            check(cap_null_in && cap_null_out && cap_null_elem,
                  "R49 tp_comm_capture validates null outer tables and per-rank entries before constructing std::vector");

            // A05 sync_after=true credit stays provisional until sync_all() succeeds!
            auto * comm_r49 = q4g_backend_test_get_tp_comm(ops_r49.get(), cid);
            const uint64_t calls_before_sync_fail = comm_r49 ? comm_r49->stats_snapshot().calls : 999u;
            if (comm_r49) comm_r49->set_test_fail_sync_all(true);
            bool sync_after_threw = false;
            try {
                ops_r49->tp_comm_all_reduce(cid, cin.data(), dout.data(), 1024u, nullptr, /*sync_after=*/true);
            } catch (const std::exception &) {
                sync_after_threw = true;
            }
            const uint64_t calls_after_sync_fail = comm_r49 ? comm_r49->stats_snapshot().calls : 999u;
            if (comm_r49) {
                comm_r49->set_test_fail_sync_all(false);
                comm_r49->clear_fault_and_reset();
            }
            check(sync_after_threw && calls_after_sync_fail == calls_before_sync_fail,
                  "A05 tp_comm_all_reduce(sync_after=true) keeps credit provisional when sync_all() fails");

            // A05 failed rank launch + failed drain latches device_drain_unsafe IMMEDIATELY before unwind,
            // so immediate caller release() quarantines caller buffers WITHOUT a second sync!
            if (comm_r49) {
                comm_r49->test_enable_device_sync_emu();
                comm_r49->set_test_emu_single_rank_launch(true);
                comm_r49->set_test_fail_launch_rank(1);
                comm_r49->set_test_fail_retire(true);
                comm_r49->test_preseed_sync_flags_emu(1u);
                comm_r49->test_preseed_sync_commit_emu(1u, true, true);
            }
            bool rank_fail_threw = false;
            try {
                (void) ops_r49->tp_comm_all_reduce_rank(cid, q4_launch{0, q4_queue_compute}, 0, din[0], dout[0], 256u,
                                                        nullptr);
                (void) ops_r49->tp_comm_all_reduce_rank(cid, q4_launch{1, q4_queue_compute}, 1, din[1], dout[1], 256u,
                                                        nullptr);
            } catch (const std::exception &) {
                rank_fail_threw = true;
            }
            bool all_unsafe_rank = (base_r49 != nullptr);
            for (int r = 0; r < 4 && all_unsafe_rank; ++r) {
                if (!base_r49->device_drain_unsafe(r)) all_unsafe_rank = false;
            }
            const uint64_t qres_before_imm = q4g_ctx_quarantined_resource_count();
            for (int r = 0; r < 4; ++r) {
                ops_r49->release(r, din[r], q4_mem::device);
                ops_r49->release(r, dout[r], q4_mem::device);
            }
            const uint64_t qres_after_imm = q4g_ctx_quarantined_resource_count();

            // R36: Teardown on failed drain transfers preallocated TP event nodes to quarantine without static
            // vector push_back, and checked reclamation frees them cleanly!
            (void) q4g_backend_reclaim_quarantined_tp_events();
            const uint64_t qev0 = q4g_backend_quarantined_tp_event_count();
            ops_r49->tp_comm_destroy(cid);
            const uint64_t qev1 = q4g_backend_quarantined_tp_event_count();
            const size_t   qev_rec = q4g_backend_reclaim_quarantined_tp_events();
            const uint64_t qev2 = q4g_backend_quarantined_tp_event_count();
            check(rank_fail_threw && all_unsafe_rank && qres_after_imm >= qres_before_imm + 8u &&
                      qev1 >= qev0 + 8u && qev_rec >= 8u && qev2 == 0u,
                  "A05/R36 failed rank launch + drain latches unsafe before unwind (immediate quarantine) & prealloc TP event reclaim");
        }

        // 8g. B05: Slot writer contention (tp_comm_create/destroy on unrelated slot) vs concurrent rank preflight
        //     completes cleanly without writer-preference deadlock!
        {
            q4::gpu_backend_options opt_b05{};
            opt_b05.devices    = { 0, 1 };
            opt_b05.repeatable = false;
            auto ops_b05       = q4::make_gpu_native_test_ops(opt_b05);
            const int devs2[2] = { 0, 1 };
            int32_t cid = -1;
            (void) ops_b05->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid, nullptr, nullptr);
            auto * comm_b05 = q4g_backend_test_get_tp_comm(ops_b05.get(), cid);
            if (comm_b05) comm_b05->test_enable_device_sync_emu();
            float * d_in0  = static_cast<float *>(ops_b05->alloc(0, 256u * sizeof(float), q4_mem::device));
            float * d_in1  = static_cast<float *>(ops_b05->alloc(1, 256u * sizeof(float), q4_mem::device));
            float * d_out0 = static_cast<float *>(ops_b05->alloc(0, 256u * sizeof(float), q4_mem::device));
            float * d_out1 = static_cast<float *>(ops_b05->alloc(1, 256u * sizeof(float), q4_mem::device));
            if (comm_b05) {
                comm_b05->test_preseed_sync_flags_emu(1u);
                comm_b05->test_preseed_sync_commit_emu(1u, true, true);
            }
            std::atomic<bool> r0_entered{false};
            std::atomic<bool> writer_started{false};
            std::atomic<bool> r0_ok{false}, r1_ok{false}, writer_ok{false};
            std::thread t_r0([&]() {
                r0_entered.store(true, std::memory_order_release);
                r0_ok.store(ops_b05->tp_comm_all_reduce_rank(cid, q4_launch{0, q4_queue_compute}, 0, d_in0, d_out0,
                                                             256u, nullptr),
                            std::memory_order_release);
            });
            std::thread t_writer([&]() {
                while (!r0_entered.load(std::memory_order_acquire)) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                writer_started.store(true, std::memory_order_release);
                int32_t cid_tmp = -1;
                if (ops_b05->tp_comm_create(devs2, 2u, 1024u, 0u, false, &cid_tmp, nullptr, nullptr) && cid_tmp >= 0) {
                    ops_b05->tp_comm_destroy(cid_tmp);
                    writer_ok.store(true, std::memory_order_release);
                }
            });
            std::thread t_r1([&]() {
                while (!writer_started.load(std::memory_order_acquire)) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                r1_ok.store(ops_b05->tp_comm_all_reduce_rank(cid, q4_launch{1, q4_queue_compute}, 1, d_in1, d_out1,
                                                             256u, nullptr),
                            std::memory_order_release);
            });
            t_r0.join();
            t_r1.join();
            t_writer.join();
            ops_b05->tp_comm_flush_rank_accounting(cid, false, 0u, 0u);
            ops_b05->tp_comm_destroy(cid);
            ops_b05->release(0, d_in0, q4_mem::device);
            ops_b05->release(1, d_in1, q4_mem::device);
            ops_b05->release(0, d_out0, q4_mem::device);
            ops_b05->release(1, d_out1, q4_mem::device);
            check(r0_ok.load() && r1_ok.load() && writer_ok.load(),
                  "B05 waiting slot writer does not deadlock concurrent rank preflight (zero writer-preference stall)");
        }

        // 8h. A06 + B11 + R33 + N05 + R53 + R54 + R55 + R56 (P0/P1! / N10) through REAL q4g_ops
        //     graph_begin/end/launch/free counting ACTUAL native q4g_ctx.cu:3105-3118 launches via hook:
        //     - A06: Revoked rank-0 executable refused BEFORE reset AND after reset (0 native launches)!
        //     - A06: Unrelated copy-queue graph_end cannot steal compute-queue pending binding!
        //     - A06: Serial 2nd capture on already-bound rank 0 revokes 1st & refuses unregistered 2nd (0 launches)!
        //     - B11: Cross-device unrelated graph_free NEVER invalidates live TP plan!
        //     - R33: Mixed-stride 1 vs 3 selection rejects stride-3 graph BEFORE native launch (0 launches)!
        //     - N05: Duplicate replay, conflicting eager offset-0, and non-compute queue launch refused (0 launches)!
        //     - R53: Multi-communicator graph tracks/validates/pins/releases ALL participating owners together!
        //     - R54: Nested TP child-graph insertion into outer active capture refused before admission (0 launches)!
        //     - R55: Conflicting Plan A (64f) on rank 0 vs Plan B (128f) on rank 1 at off 0 refused pre-launch!
        //     - R56: Exception during graph_end binding frees context graph via RAII (0 orphan live graphs)!
        {
            q4::gpu_backend_options opt_g{};
            opt_g.devices    = { 0, 1 };
            opt_g.repeatable = false;
            auto ops_g       = q4::make_gpu_native_test_ops(opt_g);
            auto * base_g    = dynamic_cast<q4g_ops_base *>(ops_g.get());
            const int devs2[2] = { 0, 1 };
            int32_t cid = -1;
            (void) ops_g->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid, nullptr, nullptr);
            auto * comm_g = q4g_backend_test_get_tp_comm(ops_g.get(), cid);
            if (comm_g) comm_g->test_enable_graph_barrier_emu();
            float * d_in[2]  = { static_cast<float *>(ops_g->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                 static_cast<float *>(ops_g->alloc(1, 256u * sizeof(float), q4_mem::device)) };
            float * d_out[2] = { static_cast<float *>(ops_g->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                 static_cast<float *>(ops_g->alloc(1, 256u * sizeof(float), q4_mem::device)) };
            const q4_launch l0{ 0, q4_queue_compute };
            const q4_launch l1{ 1, q4_queue_compute };
            const q4_launch l0_copy{ 0, q4_queue_copy };

            std::atomic<uint64_t> native_graph_launches{0u};
            auto launch_hook_fn = [](int /*dev*/, int /*queue*/, void * ud) {
                static_cast<std::atomic<uint64_t> *>(ud)->fetch_add(1u, std::memory_order_relaxed);
            };
            q4g_ctx_test_set_launch_hook(launch_hook_fn, &native_graph_launches);

            // (a) A06: Rank 0 captures provisional graph g0_bad; rank 1 mismatches -> g0_bad REVOKED
            //     BEFORE clear_fault_and_reset() AND stays refused AFTER reset (0 native launches)!
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 0u, nullptr);
            const int g0_bad = ops_g->graph_end(l0);  // bound Provisional!
            ops_g->graph_begin(l1);
            bool r1_mismatch_threw = false;
            try {
                ops_g->tp_comm_graph_barrier_rank(cid, 1, d_in[1], d_out[1], 128u, 0u, nullptr);
            } catch (const std::invalid_argument &) {
                r1_mismatch_threw = true;
            }
            int g1_bad = -1;
            try { g1_bad = ops_g->graph_end(l1); } catch (...) {}
            // N10: Test revocation refusal BEFORE calling clear_fault_and_reset()!
            const uint64_t nl_pre_rev0 = native_graph_launches.load(std::memory_order_relaxed);
            bool revoked_before_reset_refused = false;
            try { ops_g->graph_launch(l0, g0_bad); } catch (const std::exception &) { revoked_before_reset_refused = true; }
            const uint64_t nl_post_rev0 = native_graph_launches.load(std::memory_order_relaxed);
            if (comm_g) comm_g->clear_fault_and_reset();
            // Even after reset + fresh begin_step, retained g0_bad MUST be refused BEFORE native launch!
            ops_g->tp_comm_graph_barrier_begin_step(cid, 2u);
            bool revoked_after_reset_refused = false;
            try { ops_g->graph_launch(l0, g0_bad); } catch (const std::exception &) { revoked_after_reset_refused = true; }
            const uint64_t nl_post_rev1 = native_graph_launches.load(std::memory_order_relaxed);
            ops_g->tp_comm_flush_rank_accounting(cid, false, 0u, 0u);
            ops_g->graph_free(g0_bad);
            if (g1_bad >= 0) ops_g->graph_free(g1_bad);

            // (a2) A06: Unrelated copy-queue graph_end while compute queue holds pending TP binding MUST NOT steal it!
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 0u, nullptr);
            ops_g->graph_begin(l0_copy);
            ops_g->fill(l0_copy, d_out[0], 0, 64u * sizeof(float));
            const int g_copy_unrel = ops_g->graph_end(l0_copy);  // MUST NOT steal compute rank 0's pending binding!
            const int g0_comp      = ops_g->graph_end(l0);       // Real compute graph gets binding!
            ops_g->graph_begin(l1);
            ops_g->tp_comm_graph_barrier_rank(cid, 1, d_in[1], d_out[1], 64u, 0u, nullptr);
            const int g1_comp = ops_g->graph_end(l1);
            const size_t plans_after_copy_interleave = comm_g ? comm_g->live_capture_plan_count() : 0u;
            ops_g->tp_comm_graph_barrier_begin_step(cid, 1u);
            if (comm_g) {
                comm_g->test_preseed_bar_flags_emu(3u);
                comm_g->test_preseed_bar_commit_emu(3u, true, true);
            }
            const uint64_t nl_pre_comp = native_graph_launches.load(std::memory_order_relaxed);
            ops_g->graph_launch(l0, g0_comp);
            ops_g->graph_launch(l1, g1_comp);
            const uint64_t nl_post_comp = native_graph_launches.load(std::memory_order_relaxed);
            const uint64_t wb_s1 = 2ull * 1ull * 64ull * sizeof(uint16_t);
            ops_g->tp_comm_flush_rank_accounting(cid, true, 1u, wb_s1);
            ops_g->graph_free(g_copy_unrel);
            ops_g->graph_free(g0_comp);
            ops_g->graph_free(g1_comp);

            // (a3) A06: Serial second capture on already-bound rank 0 while rank 1 is missing revokes 1st AND refuses
            //      any unregistered 2nd TP graph before native launch!
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 0u, nullptr);
            const int g0_ser1 = ops_g->graph_end(l0);
            ops_g->graph_begin(l0);
            bool ser2_threw = false;
            try {
                ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 1u, nullptr);
            } catch (const std::invalid_argument &) {
                ser2_threw = true;
            }
            int g0_ser2 = -1;
            try { g0_ser2 = ops_g->graph_end(l0); } catch (...) {}
            const uint64_t nl_pre_ser = native_graph_launches.load(std::memory_order_relaxed);
            bool ser1_refused = false, ser2_refused = false;
            try { ops_g->graph_launch(l0, g0_ser1); } catch (const std::exception &) { ser1_refused = true; }
            if (g0_ser2 >= 0) {
                try { ops_g->graph_launch(l0, g0_ser2); } catch (const std::exception &) { ser2_refused = true; }
            } else {
                ser2_refused = true;
            }
            if (comm_g) comm_g->clear_fault_and_reset();
            ops_g->tp_comm_graph_barrier_begin_step(cid, 2u);
            bool ser2_after_reset_refused = true;
            if (g0_ser2 >= 0) {
                ser2_after_reset_refused = false;
                try { ops_g->graph_launch(l0, g0_ser2); } catch (const std::exception &) { ser2_after_reset_refused = true; }
            }
            const uint64_t nl_post_ser = native_graph_launches.load(std::memory_order_relaxed);
            ops_g->tp_comm_flush_rank_accounting(cid, false, 0u, 0u);
            ops_g->graph_free(g0_ser1);
            if (g0_ser2 >= 0) ops_g->graph_free(g0_ser2);

            // (b) B11 + R33 + N05 + R54: Capture real stride-1 (g0_s1/g1_s1) and stride-3 (g0_s3/g1_s3) plans!
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 0u, nullptr);
            const int g0_s1 = ops_g->graph_end(l0);
            ops_g->graph_begin(l1);
            ops_g->tp_comm_graph_barrier_rank(cid, 1, d_in[1], d_out[1], 64u, 0u, nullptr);
            const int g1_s1 = ops_g->graph_end(l1);

            ops_g->graph_begin(l0);
            for (uint32_t off = 0u; off < 3u; ++off) {
                ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, off, nullptr);
            }
            const int g0_s3 = ops_g->graph_end(l0);
            ops_g->graph_begin(l1);
            for (uint32_t off = 0u; off < 3u; ++off) {
                ops_g->tp_comm_graph_barrier_rank(cid, 1, d_in[1], d_out[1], 64u, off, nullptr);
            }
            const int g1_s3 = ops_g->graph_end(l1);

            // B11: Free an unrelated non-TP graph on dev 1 -> live_capture_plan_count() MUST stay 2!
            ops_g->graph_begin(l1);
            ops_g->fill(l1, d_out[1], 0, 64u * sizeof(float));
            const int g_unrel = ops_g->graph_end(l1);
            ops_g->graph_free(g_unrel);
            const size_t plans_after_unrel_free = comm_g ? comm_g->live_capture_plan_count() : 0u;

            // R33 + N05 + R54: Open stride-1 step -> stride-3, copy-queue, and nested capture ALL refused (0 native)!
            ops_g->tp_comm_graph_barrier_begin_step(cid, 1u);
            const uint64_t nl_pre_gates = native_graph_launches.load(std::memory_order_relaxed);
            bool s3_refused_pre_launch = false, copyq_refused = false, nested_cap_refused = false;
            try { ops_g->graph_launch(l0, g0_s3); } catch (const std::invalid_argument &) { s3_refused_pre_launch = true; }
            try { ops_g->graph_launch(l0_copy, g0_s1); } catch (const q4::error &) { copyq_refused = true; }
            // R54: Nested TP child-graph insertion into outer active capture refused before admission!
            ops_g->graph_begin(l0);
            try { ops_g->graph_launch(l0, g0_s1); } catch (const q4::error &) { nested_cap_refused = true; }
            int g_outer_r54 = -1;
            try { g_outer_r54 = ops_g->graph_end(l0); } catch (...) {}
            if (g_outer_r54 >= 0) ops_g->graph_free(g_outer_r54);
            const uint64_t nl_post_gates = native_graph_launches.load(std::memory_order_relaxed);
            const size_t   r54_pending_replay = comm_g ? comm_g->pending_replay_launch_count() : 99u;

            // Launch g0_s1 validly -> N05: duplicate g0_s1 AND eager seq_off=0 MUST be rejected with 0 extra launches!
            if (comm_g) {
                comm_g->test_preseed_bar_flags_emu(3u);
                comm_g->test_preseed_bar_commit_emu(3u, true, true);
            }
            ops_g->graph_launch(l0, g0_s1);
            const uint64_t nl_after_valid_g0 = native_graph_launches.load(std::memory_order_relaxed);
            bool dup_s1_refused = false, eager_s1_refused = false;
            try { ops_g->graph_launch(l0, g0_s1); } catch (const std::exception &) { dup_s1_refused = true; }
            try { ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 0u, nullptr); }
            catch (const std::exception &) { eager_s1_refused = true; }
            const uint64_t nl_after_dup = native_graph_launches.load(std::memory_order_relaxed);
            if (comm_g) comm_g->clear_fault_and_reset();

            ops_g->graph_free(g0_s1);
            ops_g->graph_free(g1_s1);
            ops_g->graph_free(g0_s3);
            ops_g->graph_free(g1_s3);

            // (c) R55: Two complete plans at offset 0 (Plan A: 64f, Plan B: 128f); launch Plan A on rank 0,
            //     then attempt Plan B on rank 1 -> rejected BEFORE native launch (hook stays +1, not +2) & quarantines!
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 0u, nullptr);
            const int g0_pA = ops_g->graph_end(l0);
            ops_g->graph_begin(l1);
            ops_g->tp_comm_graph_barrier_rank(cid, 1, d_in[1], d_out[1], 64u, 0u, nullptr);
            const int g1_pA = ops_g->graph_end(l1);
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 128u, 0u, nullptr);
            const int g0_pB = ops_g->graph_end(l0);
            ops_g->graph_begin(l1);
            ops_g->tp_comm_graph_barrier_rank(cid, 1, d_in[1], d_out[1], 128u, 0u, nullptr);
            const int g1_pB = ops_g->graph_end(l1);
            ops_g->tp_comm_graph_barrier_begin_step(cid, 1u);
            if (comm_g) {
                comm_g->test_preseed_bar_flags_emu(1u);
                comm_g->test_preseed_bar_commit_emu(1u, true, true);
            }
            const uint64_t nl_pre_r55 = native_graph_launches.load(std::memory_order_relaxed);
            ops_g->graph_launch(l0, g0_pA);
            bool r55_conflict_refused = false;
            try { ops_g->graph_launch(l1, g1_pB); } catch (const std::runtime_error &) { r55_conflict_refused = true; }
            const uint64_t nl_post_r55 = native_graph_launches.load(std::memory_order_relaxed);
            const bool     r55_quar    = comm_g && comm_g->is_quarantined();
            if (comm_g) comm_g->clear_fault_and_reset();
            ops_g->graph_free(g0_pA); ops_g->graph_free(g1_pA);
            ops_g->graph_free(g0_pB); ops_g->graph_free(g1_pB);

            // (d) R56: Exception during bind_captured_plan_exec in graph_end frees context graph via RAII (0 orphans)!
            const size_t live_before_r56 = base_g ? base_g->live_graphs() : 99u;
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid, 0, d_in[0], d_out[0], 64u, 0u, nullptr);
            if (comm_g) comm_g->set_test_fail_bind_alloc(true);
            bool r56_threw = false;
            try { (void) ops_g->graph_end(l0); } catch (const std::bad_alloc &) { r56_threw = true; }
            const size_t live_after_r56  = base_g ? base_g->live_graphs() : 99u;
            const size_t plans_after_r56 = comm_g ? comm_g->live_capture_plan_count() : 99u;

            // (e) R53: Multi-communicator graph (Comm A + Comm B in ONE graph per rank) tracks, validates, pins,
            //     and releases ALL participating owners together!
            int32_t cid_b = -1;
            (void) ops_g->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid_b, nullptr, nullptr);
            auto * comm_b = q4g_backend_test_get_tp_comm(ops_g.get(), cid_b);
            if (comm_b) comm_b->test_enable_graph_barrier_emu();
            ops_g->graph_begin(l0);
            ops_g->tp_comm_graph_barrier_rank(cid,   0, d_in[0], d_out[0], 64u, 0u, nullptr);
            ops_g->tp_comm_graph_barrier_rank(cid_b, 0, d_in[0], d_out[0], 64u, 0u, nullptr);
            const int g0_ab = ops_g->graph_end(l0);
            ops_g->graph_begin(l1);
            ops_g->tp_comm_graph_barrier_rank(cid,   1, d_in[1], d_out[1], 64u, 0u, nullptr);
            ops_g->tp_comm_graph_barrier_rank(cid_b, 1, d_in[1], d_out[1], 64u, 0u, nullptr);
            const int g1_ab = ops_g->graph_end(l1);
            // Destroy Comm A while g0_ab/g1_ab live -> Comm A MUST stay pinned (not lost behind Comm B)!
            ops_g->tp_comm_destroy(cid);
            const size_t r53_pinned_live = q4g_backend_test_pinned_destroyed_comm_count(ops_g.get());
            // Opening Comm B's step MUST STILL REFUSE g0_ab because Comm A is destroyed (0 native launches)!
            ops_g->tp_comm_graph_barrier_begin_step(cid_b, 1u);
            const uint64_t nl_pre_r53 = native_graph_launches.load(std::memory_order_relaxed);
            bool r53_refused_dead_A = false;
            try { ops_g->graph_launch(l0, g0_ab); } catch (const q4::error &) { r53_refused_dead_A = true; }
            const uint64_t nl_post_r53 = native_graph_launches.load(std::memory_order_relaxed);
            ops_g->tp_comm_flush_rank_accounting(cid_b, false, 0u, 0u);
            ops_g->graph_free(g0_ab);
            const size_t r53_pinned_mid = q4g_backend_test_pinned_destroyed_comm_count(ops_g.get());
            ops_g->graph_free(g1_ab);
            const size_t r53_pinned_done = q4g_backend_test_pinned_destroyed_comm_count(ops_g.get());
            const size_t r53_commb_plans = comm_b ? comm_b->live_capture_plan_count() : 99u;
            ops_g->tp_comm_destroy(cid_b);

            q4g_ctx_test_set_launch_hook(nullptr, nullptr);
            for (int r = 0; r < 2; ++r) {
                ops_g->release(r, d_in[r], q4_mem::device);
                ops_g->release(r, d_out[r], q4_mem::device);
            }
            check(r1_mismatch_threw && revoked_before_reset_refused && revoked_after_reset_refused &&
                      nl_post_rev0 == nl_pre_rev0 && nl_post_rev1 == nl_pre_rev0 &&
                      plans_after_copy_interleave == 1u && nl_post_comp == nl_pre_comp + 2u &&
                      ser2_threw && ser1_refused && ser2_refused && ser2_after_reset_refused &&
                      nl_post_ser == nl_pre_ser && plans_after_unrel_free == 2u &&
                      s3_refused_pre_launch && copyq_refused && nested_cap_refused &&
                      nl_post_gates == nl_pre_gates && r54_pending_replay == 0u &&
                      nl_after_valid_g0 == nl_post_gates + 1u && dup_s1_refused && eager_s1_refused &&
                      nl_after_dup == nl_after_valid_g0 && r55_conflict_refused &&
                      nl_post_r55 == nl_pre_r55 + 1u && r55_quar &&
                      r56_threw && live_after_r56 == live_before_r56 && plans_after_r56 == 0u &&
                      r53_pinned_live == 1u && r53_refused_dead_A && nl_post_r53 == nl_pre_r53 &&
                      r53_pinned_mid == 1u && r53_pinned_done == 0u && r53_commb_plans == 0u,
                  "A06/B11/R33/N05/R53/R54/R55/R56 real launch-hook gates: pre-reset revoke, copy-q isolation, serial/nested/multi-comm/conflict/RAII rollback");
        }

        // 8i. A05 (P0! / N10): Direct first-exit observation (NO second call!), fatal checkpoint query exit,
        //     public tp_comm_check_barrier_fault wrapper drain/unsafe latch, deferred-credit pre-reserve,
        //     external replay admission pre-reserve & commit failure abort!
        {
            q4::gpu_backend_options opt_a05{};
            opt_a05.devices    = { 0, 1 };
            opt_a05.repeatable = false;
            auto   ops_a05     = q4::make_gpu_native_test_ops(opt_a05);
            auto * base_a05c   = dynamic_cast<q4g_ops_base *>(ops_a05.get());
            const int devs2[2] = { 0, 1 };
            int32_t cid = -1;
            (void) ops_a05->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid, nullptr, nullptr);
            auto * comm_a05 = q4g_backend_test_get_tp_comm(ops_a05.get(), cid);
            float * d_in[2]  = { static_cast<float *>(ops_a05->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                 static_cast<float *>(ops_a05->alloc(1, 256u * sizeof(float), q4_mem::device)) };
            float * d_out[2] = { static_cast<float *>(ops_a05->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                 static_cast<float *>(ops_a05->alloc(1, 256u * sizeof(float), q4_mem::device)) };
            const float * cin2[2] = { d_in[0], d_in[1] };

            // Deferred-credit pre-reserve failure throws std::bad_alloc with 0 GPU launches!
            const uint64_t l_pre_res = comm_a05 ? comm_a05->gpu_launch_count() : 999u;
            if (comm_a05) comm_a05->set_test_fail_deferred_credit_reserve(true);
            bool def_res_threw = false;
            try { ops_a05->tp_comm_all_reduce(cid, cin2, d_out, 256u, nullptr, false); }
            catch (const std::bad_alloc &) { def_res_threw = true; }
            const uint64_t l_post_res = comm_a05 ? comm_a05->gpu_launch_count() : 998u;

            // Capture-query failure inside submit_rank_op_common runs full abort guard!
            if (comm_a05) {
                comm_a05->clear_fault_and_reset();
                comm_a05->test_enable_device_sync_emu();
                comm_a05->set_test_fail_capture_query(true);
            }
            bool cap_q_threw = false;
            try {
                (void) ops_a05->tp_comm_all_reduce_rank(cid, q4_launch{ 0, q4_queue_compute }, 0, d_in[0], d_out[0],
                                                        64u, nullptr);
            } catch (const std::runtime_error &) { cap_q_threw = true; }
            const bool cap_q_quar = comm_a05 && comm_a05->is_quarantined();

            // Direct FIRST-EXIT observation (NO second call!): Rank 0 & Rank 1 pass preflight; Rank 0 pauses right
            // before fault_mu; Rank 1 fails launch under fault_mu & delays exclusive abort by 60ms; Rank 0 unpauses,
            // throws on its VERY FIRST call with 0 GPU launches, and IMMEDIATELY latches unsafe on BOTH devices!
            if (comm_a05) {
                comm_a05->clear_fault_and_reset();
                comm_a05->set_test_fail_launch_rank(1);
                comm_a05->set_test_delay_exclusive_abort_ms(60);
                comm_a05->set_test_pause_rank0_after_preflight(true);
                comm_a05->test_preseed_sync_flags_emu(1u);
                comm_a05->test_preseed_sync_commit_emu(1u, true, true);
            }
            const uint64_t l_pre_first = comm_a05 ? comm_a05->gpu_launch_count() : 999u;
            std::atomic<bool> r0_first_threw{false}, r0_first_unsafe{false}, r1_done{false};
            std::thread t_r0([&]() {
                try {
                    (void) ops_a05->tp_comm_all_reduce_rank(cid, q4_launch{ 0, q4_queue_compute }, 0, d_in[0], d_out[0],
                                                            64u, nullptr);
                } catch (const std::exception &) {
                    r0_first_threw.store(true, std::memory_order_release);
                }
                // Check IMMEDIATELY on VERY FIRST exit while Rank 1 is STILL inside its 60ms abort delay!
                if (!r1_done.load(std::memory_order_acquire) && base_a05c &&
                    base_a05c->device_drain_unsafe(0) && base_a05c->device_drain_unsafe(1)) {
                    r0_first_unsafe.store(true, std::memory_order_release);
                }
            });
            std::thread t_r1([&]() {
                try {
                    (void) ops_a05->tp_comm_all_reduce_rank(cid, q4_launch{ 1, q4_queue_compute }, 1, d_in[1], d_out[1],
                                                            64u, nullptr);
                } catch (...) {}
                r1_done.store(true, std::memory_order_release);
            });
            const auto dl_a05 = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (comm_a05 && (!comm_a05->test_rank0_after_preflight_arrived() || !comm_a05->drain_unsafe_any()) &&
                   std::chrono::steady_clock::now() < dl_a05) {
                std::this_thread::yield();
            }
            if (comm_a05) comm_a05->set_test_pause_rank0_after_preflight(false);
            t_r0.join();
            t_r1.join();
            const uint64_t l_post_first = comm_a05 ? comm_a05->gpu_launch_count() : 998u;
            if (comm_a05) {
                comm_a05->set_test_fail_launch_rank(-1);
                comm_a05->set_test_delay_exclusive_abort_ms(0);
            }
            ops_a05->tp_comm_destroy(cid);
            for (int r = 0; r < 2; ++r) {
                ops_a05->release(r, d_in[r], q4_mem::device);
                ops_a05->release(r, d_out[r], q4_mem::device);
            }

            // A05-b: Fresh backend -> public tp_comm_check_barrier_fault wrapper latches unsafe on detected fault!
            bool fault_wrapper_unsafe = false;
            {
                auto ops_fw = q4::make_gpu_native_test_ops(opt_a05);
                auto * base_fw = dynamic_cast<q4g_ops_base *>(ops_fw.get());
                int32_t cid_fw = -1;
                (void) ops_fw->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid_fw, nullptr, nullptr);
                auto * comm_fw = q4g_backend_test_get_tp_comm(ops_fw.get(), cid_fw);
                if (comm_fw) {
                    comm_fw->set_test_inject_fault(0u, 1u, 0u, q4k_tp_algo_barrier);
                    comm_fw->set_test_fail_retire(true);
                }
                const bool det = ops_fw->tp_comm_check_barrier_fault(cid_fw, nullptr, nullptr, nullptr, nullptr);
                fault_wrapper_unsafe =
                    det && base_fw && base_fw->device_drain_unsafe(0) && base_fw->device_drain_unsafe(1);
                ops_fw->tp_comm_destroy(cid_fw);
            }

            // A05-c: Fresh backend -> fatal checkpoint query publishes drain_unresolved BEFORE quarantine so sibling
            //        observes unsafe on its VERY FIRST exit, PLUS replay admit pre-reserve & commit failure!
            bool fatal_cp_first_unsafe = false, replay_res_zero = false, replay_commit_unsafe = false;
            {
                auto ops_cp = q4::make_gpu_native_test_ops(opt_a05);
                auto * base_cp = dynamic_cast<q4g_ops_base *>(ops_cp.get());
                int32_t cid_cp = -1;
                (void) ops_cp->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid_cp, nullptr, nullptr);
                auto * comm_cp = q4g_backend_test_get_tp_comm(ops_cp.get(), cid_cp);
                if (comm_cp) {
                    comm_cp->test_enable_device_sync_emu();
                    comm_cp->test_enable_graph_barrier_emu();
                }
                float * di[2] = { static_cast<float *>(ops_cp->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                  static_cast<float *>(ops_cp->alloc(1, 256u * sizeof(float), q4_mem::device)) };
                float * do_[2] = { static_cast<float *>(ops_cp->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                   static_cast<float *>(ops_cp->alloc(1, 256u * sizeof(float), q4_mem::device)) };
                // Arm checkpoint 0 (16 ops), inject fatal query error + 60ms delay on rank 1 -> rank 0 sees unsafe!
                for (uint64_t step = 1u; step <= 16u; ++step) {
                    if (comm_cp) {
                        comm_cp->test_preseed_sync_flags_emu(step);
                        comm_cp->test_preseed_sync_commit_emu(step, true, true);
                    }
                    const uint64_t gg = comm_cp->begin_rank_group(false);
                    comm_cp->all_reduce_rank_on_stream(0, comm_cp->stream_handle(0), di[0], do_[0], 64u, nullptr, gg);
                    comm_cp->all_reduce_rank_on_stream(1, comm_cp->stream_handle(1), di[1], do_[1], 64u, nullptr, gg);
                    comm_cp->end_rank_group(gg);
                }
                if (comm_cp) {
                    comm_cp->set_test_fail_retire_query_fatal(true);
                    comm_cp->set_test_delay_exclusive_abort_ms(60);
                }
                std::atomic<bool> r1_cp_done{false};
                std::thread t1_cp([&]() {
                    try {
                        (void) ops_cp->tp_comm_all_reduce_rank(cid_cp, q4_launch{ 1, q4_queue_compute }, 1, di[1],
                                                               do_[1], 64u, nullptr);
                    } catch (...) {}
                    r1_cp_done.store(true, std::memory_order_release);
                });
                const auto dl_cp = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                while (comm_cp && !comm_cp->is_quarantined() && std::chrono::steady_clock::now() < dl_cp) {
                    std::this_thread::yield();
                }
                bool r0_cp_threw = false;
                try {
                    (void) ops_cp->tp_comm_all_reduce_rank(cid_cp, q4_launch{ 0, q4_queue_compute }, 0, di[0], do_[0],
                                                           64u, nullptr);
                } catch (const std::exception &) { r0_cp_threw = true; }
                fatal_cp_first_unsafe = r0_cp_threw && !r1_cp_done.load(std::memory_order_acquire) && base_cp &&
                                        base_cp->device_drain_unsafe(0) && base_cp->device_drain_unsafe(1);
                t1_cp.join();
                if (comm_cp) {
                    comm_cp->set_test_delay_exclusive_abort_ms(0);
                    comm_cp->clear_fault_and_reset();
                }
                ops_cp->tp_comm_destroy(cid_cp);
                for (int r = 0; r < 2; ++r) {
                    ops_cp->release(r, di[r], q4_mem::device);
                    ops_cp->release(r, do_[r], q4_mem::device);
                }

                // External replay admission pre-reserve & post-launch commit failure on clean backend!
                auto ops_rc = q4::make_gpu_native_test_ops(opt_a05);
                auto * base_rc = dynamic_cast<q4g_ops_base *>(ops_rc.get());
                int32_t cid_rc = -1;
                (void) ops_rc->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid_rc, nullptr, nullptr);
                auto * comm_rc = q4g_backend_test_get_tp_comm(ops_rc.get(), cid_rc);
                if (comm_rc) comm_rc->test_enable_graph_barrier_emu();
                float * ri[2] = { static_cast<float *>(ops_rc->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                  static_cast<float *>(ops_rc->alloc(1, 256u * sizeof(float), q4_mem::device)) };
                float * ro[2] = { static_cast<float *>(ops_rc->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                  static_cast<float *>(ops_rc->alloc(1, 256u * sizeof(float), q4_mem::device)) };
                const q4_launch l0{ 0, q4_queue_compute }, l1{ 1, q4_queue_compute };
                ops_rc->graph_begin(l0);
                ops_rc->tp_comm_graph_barrier_rank(cid_rc, 0, ri[0], ro[0], 64u, 0u, nullptr);
                const int g0_rc = ops_rc->graph_end(l0);
                ops_rc->graph_begin(l1);
                ops_rc->tp_comm_graph_barrier_rank(cid_rc, 1, ri[1], ro[1], 64u, 0u, nullptr);
                const int g1_rc = ops_rc->graph_end(l1);
                ops_rc->tp_comm_graph_barrier_begin_step(cid_rc, 1u);
                std::atomic<uint64_t> rc_hooks{0u};
                q4g_ctx_test_set_launch_hook(
                    [](int, int, void * ud) { static_cast<std::atomic<uint64_t> *>(ud)->fetch_add(1u, std::memory_order_relaxed); },
                    &rc_hooks);
                if (comm_rc) comm_rc->set_test_fail_replay_admit_reserve(true);
                bool admit_res_threw = false;
                try { ops_rc->graph_launch(l0, g0_rc); } catch (const std::bad_alloc &) { admit_res_threw = true; }
                replay_res_zero = admit_res_threw && (rc_hooks.load(std::memory_order_relaxed) == 0u);
                if (comm_rc) {
                    comm_rc->test_preseed_bar_flags_emu(1u);
                    comm_rc->test_preseed_bar_commit_emu(1u, true, true);
                    comm_rc->set_test_fail_replay_commit(true);
                    comm_rc->set_test_fail_retire(true);
                }
                bool commit_threw = false;
                try { ops_rc->graph_launch(l0, g0_rc); } catch (const std::exception &) { commit_threw = true; }
                replay_commit_unsafe = commit_threw && comm_rc && comm_rc->is_quarantined() && base_rc &&
                                       base_rc->device_drain_unsafe(0) && base_rc->device_drain_unsafe(1);
                q4g_ctx_test_set_launch_hook(nullptr, nullptr);
                ops_rc->graph_free(g0_rc);
                ops_rc->graph_free(g1_rc);
                ops_rc->tp_comm_destroy(cid_rc);
                for (int r = 0; r < 2; ++r) {
                    ops_rc->release(r, ri[r], q4_mem::device);
                    ops_rc->release(r, ro[r], q4_mem::device);
                }
            }
            bool admit_abort_unsafe = false;
            {
                // A05 Round 8 regression: conflicting Plan B admission fails with cookies.size() == 0
                // and failed stream retirement; graph_launch MUST latch unsafe endpoints on the failing comm.
                auto ops_aa    = q4::make_gpu_native_test_ops(opt_a05);
                auto * base_aa = dynamic_cast<q4g_ops_base *>(ops_aa.get());
                int32_t cid_aa = -1;
                (void) ops_aa->tp_comm_create(devs2, 2u, 4096u, 0u, false, &cid_aa, nullptr, nullptr);
                auto * comm_aa = q4g_backend_test_get_tp_comm(ops_aa.get(), cid_aa);
                if (comm_aa) comm_aa->test_enable_graph_barrier_emu();
                float * ai[2] = { static_cast<float *>(ops_aa->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                  static_cast<float *>(ops_aa->alloc(1, 256u * sizeof(float), q4_mem::device)) };
                float * ao[2] = { static_cast<float *>(ops_aa->alloc(0, 256u * sizeof(float), q4_mem::device)),
                                  static_cast<float *>(ops_aa->alloc(1, 256u * sizeof(float), q4_mem::device)) };
                const q4_launch l0{ 0, q4_queue_compute }, l1{ 1, q4_queue_compute };
                ops_aa->graph_begin(l0);
                ops_aa->tp_comm_graph_barrier_rank(cid_aa, 0, ai[0], ao[0], 64u, 0u, nullptr);
                const int g0_a = ops_aa->graph_end(l0);
                ops_aa->graph_begin(l1);
                ops_aa->tp_comm_graph_barrier_rank(cid_aa, 1, ai[1], ao[1], 64u, 0u, nullptr);
                const int g1_a = ops_aa->graph_end(l1);
                ops_aa->graph_begin(l0);
                ops_aa->tp_comm_graph_barrier_rank(cid_aa, 0, ai[0], ao[0], 128u, 0u, nullptr);
                const int g0_b = ops_aa->graph_end(l0);
                ops_aa->graph_begin(l1);
                ops_aa->tp_comm_graph_barrier_rank(cid_aa, 1, ai[1], ao[1], 128u, 0u, nullptr);
                const int g1_b = ops_aa->graph_end(l1);
                ops_aa->tp_comm_graph_barrier_begin_step(cid_aa, 1u);
                if (comm_aa) {
                    comm_aa->test_preseed_bar_flags_emu(1u);
                    comm_aa->test_preseed_bar_commit_emu(1u, true, true);
                }
                ops_aa->graph_launch(l0, g0_a);
                if (comm_aa) comm_aa->set_test_fail_retire(true);
                bool admit_abort_threw = false;
                try {
                    ops_aa->graph_launch(l1, g1_b);
                } catch (const std::exception &) {
                    admit_abort_threw = true;
                }
                const bool unsafe_both = admit_abort_threw && comm_aa && comm_aa->is_quarantined() && base_aa &&
                                         base_aa->device_drain_unsafe(0) && base_aa->device_drain_unsafe(1);
                const uint64_t qres0 = q4g_ctx_quarantined_resource_count();
                ops_aa->release(0, ai[0], q4_mem::device);
                const uint64_t qres1 = q4g_ctx_quarantined_resource_count();
                admit_abort_unsafe   = unsafe_both && (qres1 > qres0);
                ops_aa->graph_free(g0_a);
                ops_aa->graph_free(g1_a);
                ops_aa->graph_free(g0_b);
                ops_aa->graph_free(g1_b);
                ops_aa->tp_comm_destroy(cid_aa);
                ops_aa->release(1, ai[1], q4_mem::device);
                ops_aa->release(0, ao[0], q4_mem::device);
                ops_aa->release(1, ao[1], q4_mem::device);
            }
            check(def_res_threw && l_post_res == l_pre_res && cap_q_threw && cap_q_quar &&
                      r0_first_threw.load() && r0_first_unsafe.load() && l_post_first == l_pre_first &&
                      fault_wrapper_unsafe && fatal_cp_first_unsafe && replay_res_zero && replay_commit_unsafe &&
                      admit_abort_unsafe,
                  "A05 direct first-exit unsafe latch (emitter & fatal checkpoint), fault wrapper drain, and replay reserve/commit/admit-abort guards");
        }

        // 8j. B05 (P1!): Exhausted 23-bit handle generation retires slot instead of wrapping to stale ID!
        {
            q4::gpu_backend_options opt_gen{};
            opt_gen.devices    = { 0, 1 };
            opt_gen.repeatable = false;
            auto ops_gen       = q4::make_gpu_native_test_ops(opt_gen);
            const int devs2[2] = { 0, 1 };
            int32_t c0 = -1, c_max = -1, c_next = -1;
            (void) ops_gen->tp_comm_create(devs2, 2u, 1024u, 0u, false, &c0, nullptr, nullptr);
            ops_gen->tp_comm_destroy(c0);
            // Advance slot 0 next_gen to kTpCommGenMax (0x7FFFFF) -> create uses 0x7FFFFF -> destroy retires slot 0!
            q4g_backend_test_set_tp_slot_next_gen(ops_gen.get(), 0u, 0x7FFFFFu);
            (void) ops_gen->tp_comm_create(devs2, 2u, 1024u, 0u, false, &c_max, nullptr, nullptr);
            ops_gen->tp_comm_destroy(c_max);
            (void) ops_gen->tp_comm_create(devs2, 2u, 1024u, 0u, false, &c_next, nullptr, nullptr);
            ops_gen->tp_comm_destroy(c_next);
            const bool slot0_retired = ((c0 & 0xFF) == 0) && ((c_max & 0xFF) == 0) &&
                                       (((uint32_t) c_max >> 8) == 0x7FFFFFu) && ((c_next & 0xFF) == 1) &&
                                       (c_next != c0);
            check(slot0_retired, "B05 exhausted 23-bit communicator slot generation permanently retires slot (no wrap)");
        }

        // 8k. A09 (P0! / N10): REAL IMMA producer/consumer path enabled in w32 EMU!
        //     Asserts ACTUAL IMMA launch count increments, real cache HIT on packed mm(ldx=128) -> mm_multi(ldx=128),
        //     real cache MISS + exact padded rows on mm(ldx=128) -> mm_multi(ldx=256),
        //     real cache MISS + exact output after hc_up_mix(lo), AND
        //     real cache MISS + updated output after shexp_gu_swiglu (1-row Q5_K gate/up writing into d_x)!
#if Q4_EMU_WARP == 32
        {
            q4::gpu_backend_options opt_hc{};
            opt_hc.devices    = { 0 };
            opt_hc.repeatable = false;
            auto ops_hc       = q4::make_gpu_native_test_ops(opt_hc);
            q4g_backend_test_enable_i8_imma_emu(ops_hc.get(), 0, true);
            q4g_backend_test_reset_hc_i8_cache_stats(ops_hc.get());
            constexpr int32_t kT = 16, kIn = 128, kPadLdx = 256, kOut = 128, kHc = 4, kEmbd = 32;
            const uint64_t rb = q4_i8g128_row_bytes(kIn);
            ops_hc->reserve_fast(0, (uint64_t) kT * (rb / sizeof(float)) * 4u + 1024u);

            auto make_i8_weights = [&](int32_t n_out, float scale_seed) -> uint8_t * {
                uint8_t * d_w = static_cast<uint8_t *>(ops_hc->alloc(0, (size_t) n_out * rb, q4_mem::device));
                std::vector<float> h_f((size_t) n_out * (size_t) kIn);
                for (int32_t r = 0; r < n_out; ++r) {
                    for (int32_t c = 0; c < kIn; ++c) {
                        h_f[(size_t) r * (size_t) kIn + (size_t) c] =
                            scale_seed * (float) (((r * 7 + c * 3) % 11) - 5) * 0.1f;
                    }
                }
                float * d_f = static_cast<float *>(ops_hc->alloc(0, h_f.size() * sizeof(float), q4_mem::device));
                ops_hc->copy(q4_launch{ 0, q4_queue_compute }, d_f, h_f.data(), h_f.size() * sizeof(float));
                q4g_quant_i8g128(
                    reinterpret_cast<q4g_stream_t>(
                        static_cast<q4g_ops_base *>(ops_hc.get())->stream(q4_launch{ 0, q4_queue_compute })),
                    d_f, kIn, n_out, kIn, d_w);
                ops_hc->sync(q4_launch{ 0, q4_queue_compute });
                ops_hc->release(0, d_f, q4_mem::device);
                return d_w;
            };
            uint8_t * d_w0 = make_i8_weights(kOut, 1.0f);
            uint8_t * d_w1 = make_i8_weights(kOut, 1.3f);
            uint8_t * d_w2 = make_i8_weights(kOut, -0.8f);
            uint8_t * d_wh = make_i8_weights(kHc * kEmbd, 0.7f);

            // Large X buffer supporting both packed (ldx=128) and padded (ldx=256) with DISTINCT row patterns!
            std::vector<float> h_x((size_t) kT * (size_t) kPadLdx);
            std::vector<float> h_lo((size_t) kT * (size_t) kIn);
            std::vector<float> h_xn((size_t) kT * (size_t) kHc * (size_t) kEmbd, 0.25f);
            for (int32_t r = 0; r < kT; ++r) {
                for (int32_t c = 0; c < kPadLdx; ++c) {
                    // Upper half of each 256-float row has negative values so padded row 1 (offset 256)
                    // differs sharply from packed row 1 (offset 128)!
                    h_x[(size_t) r * (size_t) kPadLdx + (size_t) c] =
                        (c < kIn) ? (1.5f + 0.2f * (float) r + 0.05f * (float) (c % 7))
                                  : (-12.0f - 0.3f * (float) r - 0.05f * (float) (c % 5));
                }
            }
            for (size_t i = 0; i < h_lo.size(); ++i) {
                h_lo[i] = -50.0f - 0.5f * (float) (i % 5u);
            }
            float * d_x     = static_cast<float *>(ops_hc->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
            float * d_lo    = static_cast<float *>(ops_hc->alloc(0, h_lo.size() * sizeof(float), q4_mem::device));
            float * d_xn    = static_cast<float *>(ops_hc->alloc(0, h_xn.size() * sizeof(float), q4_mem::device));
            float * d_mixed = static_cast<float *>(ops_hc->alloc(0, (size_t) kT * (size_t) kEmbd * sizeof(float), q4_mem::device));
            float * d_y0    = static_cast<float *>(ops_hc->alloc(0, (size_t) kT * (size_t) kOut * sizeof(float), q4_mem::device));
            float * d_ya1   = static_cast<float *>(ops_hc->alloc(0, (size_t) kT * (size_t) kOut * sizeof(float), q4_mem::device));
            float * d_ya2   = static_cast<float *>(ops_hc->alloc(0, (size_t) kT * (size_t) kOut * sizeof(float), q4_mem::device));
            float * d_yr1   = static_cast<float *>(ops_hc->alloc(0, (size_t) kT * (size_t) kOut * sizeof(float), q4_mem::device));
            float * d_yr2   = static_cast<float *>(ops_hc->alloc(0, (size_t) kT * (size_t) kOut * sizeof(float), q4_mem::device));
            const q4_launch l_pf{ 0, q4_queue_compute };
            q4_launch lm = l_pf;
            lm.mode.fast        = 1;
            lm.mode.prompt_fast = 1;
            lm.mode.any_fast    = 1;
            lm.mode.fast_cls    = q4fast_attn;
            ops_hc->copy(l_pf, d_x, h_x.data(), h_x.size() * sizeof(float));
            ops_hc->copy(l_pf, d_lo, h_lo.data(), h_lo.size() * sizeof(float));
            ops_hc->copy(l_pf, d_xn, h_xn.data(), h_xn.size() * sizeof(float));

            auto desc = [&](uint8_t * dw, int32_t nout) {
                q4_wdesc w{};
                w.data      = dw;
                w.type      = q4::T_I8G128;
                w.n_in      = kIn;
                w.n_out     = nout;
                w.row_bytes = rb;
                return w;
            };
            q4a_mm m0{};
            m0.w = desc(d_w0, kOut); m0.x = d_x; m0.y = d_y0; m0.T = kT; m0.ldx = kIn; m0.ldy = kOut;
            q4a_hc hc{};
            hc.mix.w_up = desc(d_wh, kHc * kEmbd); hc.mix.lo = d_lo; hc.mix.xn = d_xn; hc.mix.mixed = d_mixed;
            hc.mix.ldl = kIn; hc.mix.ldx = kHc * kEmbd; hc.mix.ldm = kEmbd;
            hc.mix.T = kT; hc.mix.hc = kHc; hc.mix.n_embd = kEmbd;
            q4a_mm mp[2] = {};
            mp[0].w = desc(d_w1, kOut); mp[0].x = d_x; mp[0].y = d_ya1; mp[0].T = kT; mp[0].ldx = kIn; mp[0].ldy = kOut;
            mp[1].w = desc(d_w2, kOut); mp[1].x = d_x; mp[1].y = d_ya2; mp[1].T = kT; mp[1].ldx = kIn; mp[1].ldy = kOut;

            auto cmp_exact = [&](float * a1, float * a2, float * r1, float * r2) -> bool {
                std::vector<float> ga1((size_t) kT * kOut), ga2((size_t) kT * kOut),
                                   gr1((size_t) kT * kOut), gr2((size_t) kT * kOut);
                ops_hc->copy(l_pf, ga1.data(), a1, ga1.size() * sizeof(float));
                ops_hc->copy(l_pf, ga2.data(), a2, ga2.size() * sizeof(float));
                ops_hc->copy(l_pf, gr1.data(), r1, gr1.size() * sizeof(float));
                ops_hc->copy(l_pf, gr2.data(), r2, gr2.size() * sizeof(float));
                ops_hc->sync(l_pf);
                for (size_t i = 0; i < ga1.size(); ++i) {
                    if (!std::isfinite(ga1[i]) || ga1[i] != gr1[i] || !std::isfinite(ga2[i]) || ga2[i] != gr2[i]) {
                        return false;
                    }
                }
                return true;
            };

            // (1) Real IMMA cache HIT: packed mm(ldx=128) -> packed mm_multi(ldx=128)
            const uint64_t imma0 = q4g_i8g128_imma_launch_count();
            ops_hc->mm(lm, m0);
            ops_hc->mm_multi(lm, mp, 2);
            ops_hc->sync(l_pf);
            const uint64_t imma1 = q4g_i8g128_imma_launch_count();
            const uint64_t hits1 = q4g_backend_test_hc_i8_cache_hits(ops_hc.get());
            const uint64_t miss1 = q4g_backend_test_hc_i8_cache_misses(ops_hc.get());
            ops_hc->copy(l_pf, d_x, h_x.data(), h_x.size() * sizeof(float));
            q4a_mm mref[2] = { mp[0], mp[1] }; mref[0].y = d_yr1; mref[1].y = d_yr2;
            ops_hc->mm_multi(lm, mref, 2);
            ops_hc->sync(l_pf);
            const bool packed_hit_ok = (imma1 > imma0) && (hits1 == 1u) && (miss1 == 0u) &&
                                       cmp_exact(d_ya1, d_ya2, d_yr1, d_yr2);

            // (2) Real IMMA padded consumer MISS: packed mm(ldx=128) -> padded mm_multi(ldx=256)!
            q4g_backend_test_reset_hc_i8_cache_stats(ops_hc.get());
            q4a_mm mp_pad[2] = { mp[0], mp[1] };
            mp_pad[0].ldx = kPadLdx; mp_pad[1].ldx = kPadLdx;
            ops_hc->mm(lm, m0);
            ops_hc->mm_multi(lm, mp_pad, 2);
            ops_hc->sync(l_pf);
            const uint64_t hits2 = q4g_backend_test_hc_i8_cache_hits(ops_hc.get());
            const uint64_t miss2 = q4g_backend_test_hc_i8_cache_misses(ops_hc.get());
            ops_hc->copy(l_pf, d_x, h_x.data(), h_x.size() * sizeof(float));
            q4a_mm mref_pad[2] = { mp_pad[0], mp_pad[1] }; mref_pad[0].y = d_yr1; mref_pad[1].y = d_yr2;
            ops_hc->mm_multi(lm, mref_pad, 2);
            ops_hc->sync(l_pf);
            const bool padded_miss_ok = (hits2 == 0u) && (miss2 == 1u) && cmp_exact(d_ya1, d_ya2, d_yr1, d_yr2);

            // (3) Real IMMA hc_up_mix invalidation MISS: mm(X) -> hc_up_mix(lo) -> mm_multi(X)
            q4g_backend_test_reset_hc_i8_cache_stats(ops_hc.get());
            ops_hc->mm(lm, m0);
            ops_hc->hc_up_mix(lm, hc);
            ops_hc->mm_multi(lm, mp, 2);
            ops_hc->sync(l_pf);
            const uint64_t hits3 = q4g_backend_test_hc_i8_cache_hits(ops_hc.get());
            const uint64_t miss3 = q4g_backend_test_hc_i8_cache_misses(ops_hc.get());
            ops_hc->copy(l_pf, d_x, h_x.data(), h_x.size() * sizeof(float));
            ops_hc->mm_multi(lm, mref, 2);
            ops_hc->sync(l_pf);
            const bool hc_miss_ok = (hits3 == 0u) && (miss3 == 1u) && cmp_exact(d_ya1, d_ya2, d_yr1, d_yr2);

            // (4) Real shexp_gu_swiglu output invalidation MISS: 1-row Q5_K gate/up (n_in=1024, n_out=128) writing y=d_x!
            constexpr int32_t kShIn = 1024, kShOut = 128;
            const uint64_t q5k_rb = (uint64_t) (kShIn / 256) * 176ull;  // 4 Q5_K blocks per row = 704 bytes
            std::vector<uint8_t> h_q5g((size_t) kShOut * q5k_rb, 0u);
            std::vector<uint8_t> h_q5u((size_t) kShOut * q5k_rb, 0u);
            for (int32_t row = 0; row < kShOut; ++row) {
                for (int b = 0; b < kShIn / 256; ++b) {
                    uint8_t * bg = &h_q5g[(size_t) row * q5k_rb + (size_t) b * 176u];
                    uint8_t * bu = &h_q5u[(size_t) row * q5k_rb + (size_t) b * 176u];
                    // fp16 d = 1.0 (0x3C00), dmin = 0, scales = 1, qs non-zero -> strong positive SwiGLU output into d_x!
                    bg[0] = 0x00u; bg[1] = 0x3Cu; bu[0] = 0x00u; bu[1] = 0x3Cu;
                    for (int s = 4; s < 16; ++s) { bg[s] = 0x01u; bu[s] = 0x01u; }
                    for (int q = 48; q < 176; ++q) { bg[q] = 0x33u; bu[q] = 0x22u; }
                }
            }
            uint8_t * d_q5g = static_cast<uint8_t *>(ops_hc->alloc(0, h_q5g.size(), q4_mem::device));
            uint8_t * d_q5u = static_cast<uint8_t *>(ops_hc->alloc(0, h_q5u.size(), q4_mem::device));
            std::vector<float> h_shx((size_t) kShIn, 1.25f);
            float * d_shx = static_cast<float *>(ops_hc->alloc(0, h_shx.size() * sizeof(float), q4_mem::device));
            ops_hc->copy(l_pf, d_q5g, h_q5g.data(), h_q5g.size());
            ops_hc->copy(l_pf, d_q5u, h_q5u.data(), h_q5u.size());
            ops_hc->copy(l_pf, d_shx, h_shx.data(), h_shx.size() * sizeof(float));
            q4a_mm sh_g{}, sh_u{};
            sh_g.w.data = d_q5g; sh_g.w.type = q4::T_Q5_K; sh_g.w.n_in = kShIn; sh_g.w.n_out = kShOut; sh_g.w.row_bytes = q5k_rb;
            sh_u.w.data = d_q5u; sh_u.w.type = q4::T_Q5_K; sh_u.w.n_in = kShIn; sh_u.w.n_out = kShOut; sh_u.w.row_bytes = q5k_rb;
            sh_g.x = d_shx; sh_g.ldx = kShIn; sh_g.T = 1; sh_g.y = d_x; sh_g.ldy = kShOut;
            sh_u.x = d_shx; sh_u.ldx = kShIn; sh_u.T = 1; sh_u.y = d_x; sh_u.ldy = kShOut;

            ops_hc->copy(l_pf, d_x, h_x.data(), h_x.size() * sizeof(float));
            q4g_backend_test_reset_hc_i8_cache_stats(ops_hc.get());
            ops_hc->mm(lm, m0);                                      // populates cache for d_x
            const bool sh_ran = ops_hc->shexp_gu_swiglu(lm, sh_g, sh_u, d_x);  // overwrites row 0 of d_x!
            ops_hc->mm_multi(lm, mp, 2);                             // MUST MISS cache and recompute updated d_x!
            ops_hc->sync(l_pf);
            const uint64_t hits4 = q4g_backend_test_hc_i8_cache_hits(ops_hc.get());
            const uint64_t miss4 = q4g_backend_test_hc_i8_cache_misses(ops_hc.get());
            // Reference on the ALREADY-MODIFIED d_x (force fresh quantisation via sync/no-cache):
            ops_hc->mm_multi(lm, mref, 2);
            ops_hc->sync(l_pf);
            const bool shexp_miss_ok = sh_ran && (hits4 == 0u) && (miss4 == 1u) && cmp_exact(d_ya1, d_ya2, d_yr1, d_yr2);

            ops_hc->release(0, d_q5g, q4_mem::device); ops_hc->release(0, d_q5u, q4_mem::device);
            ops_hc->release(0, d_shx, q4_mem::device);
            ops_hc->release(0, d_w0, q4_mem::device); ops_hc->release(0, d_w1, q4_mem::device);
            ops_hc->release(0, d_w2, q4_mem::device); ops_hc->release(0, d_wh, q4_mem::device);
            ops_hc->release(0, d_x, q4_mem::device);  ops_hc->release(0, d_lo, q4_mem::device);
            ops_hc->release(0, d_xn, q4_mem::device); ops_hc->release(0, d_mixed, q4_mem::device);
            ops_hc->release(0, d_y0, q4_mem::device); ops_hc->release(0, d_ya1, q4_mem::device);
            ops_hc->release(0, d_ya2, q4_mem::device); ops_hc->release(0, d_yr1, q4_mem::device);
            ops_hc->release(0, d_yr2, q4_mem::device);
            check(packed_hit_ok && padded_miss_ok && hc_miss_ok && shexp_miss_ok,
                  "A09 real IMMA path: packed HIT, padded ldx=256 MISS, hc_up_mix MISS, and shexp_gu_swiglu MISS all bit-exact");
        }
#endif

        // 8l. R36 (P1! / N10): Allocator failure + exact allocation-attempt & owner counting with BOUND live
        //     external graphs across tp_comm_destroy(), graph_free(), AND ~q4g_ops()!
#if !defined(__SANITIZE_THREAD__)
        {
            q4::gpu_backend_options opt_r36{};
            opt_r36.devices    = { 0, 1 };
            opt_r36.repeatable = false;
            auto ops_r36       = q4::make_gpu_native_test_ops(opt_r36);
            ops_r36->reserve_fast(0, 8192u);
            ops_r36->reserve_fitq(0, 8192u);
            q4g_backend_test_grow_tc_and_moe_pf(ops_r36.get(), 0, 4096u, 4096u);
            const int devs2[2] = { 0, 1 };
            int32_t cid1 = -1, cid2 = -1;
            (void) ops_r36->tp_comm_create(devs2, 2u, 2048u, 0u, false, &cid1, nullptr, nullptr);
            (void) ops_r36->tp_comm_create(devs2, 2u, 2048u, 0u, false, &cid2, nullptr, nullptr);
            auto * c1 = q4g_backend_test_get_tp_comm(ops_r36.get(), cid1);
            auto * c2 = q4g_backend_test_get_tp_comm(ops_r36.get(), cid2);
            if (c1) c1->test_enable_graph_barrier_emu();
            if (c2) c2->test_enable_graph_barrier_emu();
            float * di[2] = { static_cast<float *>(ops_r36->alloc(0, 256u * sizeof(float), q4_mem::device)),
                              static_cast<float *>(ops_r36->alloc(1, 256u * sizeof(float), q4_mem::device)) };
            float * do_[2] = { static_cast<float *>(ops_r36->alloc(0, 256u * sizeof(float), q4_mem::device)),
                               static_cast<float *>(ops_r36->alloc(1, 256u * sizeof(float), q4_mem::device)) };
            const q4_launch l0{ 0, q4_queue_compute }, l1{ 1, q4_queue_compute };
            ops_r36->graph_begin(l0); ops_r36->tp_comm_graph_barrier_rank(cid1, 0, di[0], do_[0], 64u, 0u, nullptr);
            const int g10 = ops_r36->graph_end(l0);
            ops_r36->graph_begin(l1); ops_r36->tp_comm_graph_barrier_rank(cid1, 1, di[1], do_[1], 64u, 0u, nullptr);
            const int g11 = ops_r36->graph_end(l1);
            ops_r36->graph_begin(l0); ops_r36->tp_comm_graph_barrier_rank(cid2, 0, di[0], do_[0], 64u, 0u, nullptr);
            const int g20 = ops_r36->graph_end(l0);
            ops_r36->graph_begin(l1); ops_r36->tp_comm_graph_barrier_rank(cid2, 1, di[1], do_[1], 64u, 0u, nullptr);
            const int g21 = ops_r36->graph_end(l1);

            bool pin_destroy_ok = true, unpin_ok = true, dtor_clean = true;
            g_r36_new_attempts    = 0u;
            g_r36_fail_global_new = true;
            try { ops_r36->tp_comm_destroy(cid1); } catch (...) { pin_destroy_ok = false; }
            const uint64_t allocs_destroy = g_r36_new_attempts;
            const size_t   pinned_1       = q4g_backend_test_pinned_destroyed_comm_count(ops_r36.get());
            const bool     stale_cid1_off = !ops_r36->tp_comm_supports_rank_sync(cid1, 64u);
            try { ops_r36->graph_free(g10); ops_r36->graph_free(g11); } catch (...) { unpin_ok = false; }
            const uint64_t allocs_unpin = g_r36_new_attempts;
            const size_t   pinned_0     = q4g_backend_test_pinned_destroyed_comm_count(ops_r36.get());
            // Leave cid2 + (g20, g21) live through ~q4g_ops() under failing global operator new!
            try { ops_r36.reset(); } catch (...) { dtor_clean = false; }
            const uint64_t allocs_dtor = g_r36_new_attempts;
            g_r36_fail_global_new = false;
            (void) g20; (void) g21;
            check(pin_destroy_ok && unpin_ok && dtor_clean && allocs_destroy == 0u && allocs_unpin == 0u &&
                      allocs_dtor == 0u && pinned_1 == 1u && pinned_0 == 0u && stale_cid1_off,
                  "R36 in-place pinned destroy, graph_free unpin, and ~q4g_ops() with bound graphs make 0 heap alloc attempts");
        }
#endif

        // 8m. B09 (P1! / N10): REAL q4g_ops::hy4_ext() suballocation & arena protection!
        //     - Offset > 0 suballocation in large arena before sentinel tensor -> Split-K REJECTED, sentinels intact!
        //     - Offset 0 suballocation in large arena before sentinel tensor -> backend uses dedicated mla_splitk_,
        //       so ZERO bytes of caller arena or sentinel tensor are ever touched!
        //     - Undersized dedicated 128-float allocation -> Split-K REJECTED, sentinels intact!
        //     - Full dedicated base-0 allocation disjoint from x/state/out -> Split-K RUNS (+1), exact FP32 ref!
        {
            q4::gpu_backend_options opt_b09{};
            opt_b09.devices    = { 0 };
            opt_b09.repeatable = false;
            auto ops_b09       = q4::make_gpu_native_test_ops(opt_b09);
            constexpr int kH = 4, kKL = 512, kROT = 64, kKR = kKL + kROT, kS = 32;
            const size_t need_floats = (size_t) kH * 32u * 516u;  // 66,048 floats
            std::vector<float> h_q((size_t) kH * kKR), h_kv((size_t) kS * kKR);
            for (int h = 0; h < kH; ++h)
                for (int d = 0; d < kKR; ++d) h_q[(size_t) h * kKR + d] = 0.03f * (float) ((h + d) % 7 - 3);
            for (int s = 0; s < kS; ++s)
                for (int d = 0; d < kKR; ++d) h_kv[(size_t) s * kKR + d] = 0.05f * (float) ((s + d) % 11 - 5);
            const float scale = 1.0f / std::sqrt((float) kKR);
            float * d_q   = static_cast<float *>(ops_b09->alloc(0, h_q.size() * sizeof(float), q4_mem::device));
            float * d_kv  = static_cast<float *>(ops_b09->alloc(0, h_kv.size() * sizeof(float), q4_mem::device));
            float * d_out = static_cast<float *>(ops_b09->alloc(0, (size_t) kH * kKL * sizeof(float), q4_mem::device));
            const q4_launch l_ref{ 0, q4_queue_compute };
            q4_launch l_fast = l_ref;
            l_fast.mode.fast = 1;
            ops_b09->copy(l_ref, d_q, h_q.data(), h_q.size() * sizeof(float));
            ops_b09->copy(l_ref, d_kv, h_kv.data(), h_kv.size() * sizeof(float));

            q4a_hy4 a_base{};
            a_base.op = q4_hy4_mla_attn; a_base.x = d_q; a_base.state = d_kv; a_base.out = d_out;
            a_base.H = kH; a_base.T = 1; a_base.kv_cap = kS; a_base.pos0 = kS - 1;
            a_base.KL = kKL; a_base.ROT = kROT; a_base.KM = kKR; a_base.attn_scale = scale;
            ops_b09->hy4_ext(l_ref, a_base);
            ops_b09->sync(l_ref);
            std::vector<float> h_ref((size_t) kH * kKL), h_got((size_t) kH * kKL);
            ops_b09->copy(l_ref, h_ref.data(), d_out, h_ref.size() * sizeof(float));
            ops_b09->sync(l_ref);

            auto out_matches = [&]() -> bool {
                ops_b09->copy(l_ref, h_got.data(), d_out, h_got.size() * sizeof(float));
                ops_b09->sync(l_ref);
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    if (!std::isfinite(h_got[i]) || std::fabs(h_got[i] - h_ref[i]) > 1e-3f) return false;
                }
                return true;
            };

            const size_t arena_n = need_floats + 256u;
            std::vector<float> h_sent(arena_n, -654.0f), h_chk(arena_n, 0.0f);
            float * d_arena = static_cast<float *>(ops_b09->alloc(0, arena_n * sizeof(float), q4_mem::device));
            ops_b09->copy(l_ref, d_arena, h_sent.data(), arena_n * sizeof(float));

            // Case 1: Offset > 0 suballocated 16B-aligned pointer inside large arena -> Split-K REJECTED!
            const uint64_t sk0 = q4g_hy4_splitk_launch_count();
            q4a_hy4 a_sub_off = a_base;
            a_sub_off.scratch = d_arena + 16;  // 16B-aligned, plenty of arena remaining, NOT base 0!
            ops_b09->hy4_ext(l_fast, a_sub_off);
            ops_b09->sync(l_ref);
            const uint64_t sk1 = q4g_hy4_splitk_launch_count();
            ops_b09->copy(l_ref, h_chk.data(), d_arena, arena_n * sizeof(float));
            ops_b09->sync(l_ref);
            bool c1_sent_ok = (sk1 == sk0) && out_matches();
            for (float v : h_chk) if (v != -654.0f) { c1_sent_ok = false; break; }

            // Case 2: Offset 0 slice inside large arena before live sentinel tensor -> ZERO caller arena writes!
            q4a_hy4 a_sub_zero = a_base;
            a_sub_zero.scratch = d_arena;
            ops_b09->hy4_ext(l_fast, a_sub_zero);
            ops_b09->sync(l_ref);
            ops_b09->copy(l_ref, h_chk.data(), d_arena, arena_n * sizeof(float));
            ops_b09->sync(l_ref);
            bool c2_arena_untouched = out_matches();
            for (float v : h_chk) if (v != -654.0f) { c2_arena_untouched = false; break; }

            // Case 3: Undersized dedicated 128-float allocation -> Split-K REJECTED, sentinels untouched!
            std::vector<float> h_sm(128u, -321.0f), h_sm_chk(128u, 0.0f);
            float * d_small = static_cast<float *>(ops_b09->alloc(0, 128u * sizeof(float), q4_mem::device));
            ops_b09->copy(l_ref, d_small, h_sm.data(), 128u * sizeof(float));
            const uint64_t sk2 = q4g_hy4_splitk_launch_count();
            q4a_hy4 a_small = a_base;
            a_small.scratch = d_small;
            ops_b09->hy4_ext(l_fast, a_small);
            ops_b09->sync(l_ref);
            const uint64_t sk3 = q4g_hy4_splitk_launch_count();
            ops_b09->copy(l_ref, h_sm_chk.data(), d_small, 128u * sizeof(float));
            ops_b09->sync(l_ref);
            bool c3_small_ok = (sk3 == sk2) && out_matches();
            for (float v : h_sm_chk) if (v != -321.0f) { c3_small_ok = false; break; }

            // Case 4: Full dedicated base-0 allocation -> Split-K RUNS (+1), exact FP32 ref!
            float * d_full = static_cast<float *>(ops_b09->alloc(0, need_floats * sizeof(float), q4_mem::device));
            const uint64_t sk4 = q4g_hy4_splitk_launch_count();
            q4a_hy4 a_full = a_base;
            a_full.scratch = d_full;
            ops_b09->hy4_ext(l_fast, a_full);
            ops_b09->sync(l_ref);
            const uint64_t sk5 = q4g_hy4_splitk_launch_count();
            const bool c4_full_ok = (sk5 == sk4 + 1u) && out_matches();

            ops_b09->release(0, d_q, q4_mem::device);
            ops_b09->release(0, d_kv, q4_mem::device);
            ops_b09->release(0, d_out, q4_mem::device);
            ops_b09->release(0, d_arena, q4_mem::device);
            ops_b09->release(0, d_small, q4_mem::device);
            ops_b09->release(0, d_full, q4_mem::device);
            check(c1_sent_ok && c2_arena_untouched && c3_small_ok && c4_full_ok,
                  "B09 real q4g_ops::hy4_ext rejects offset>0/undersized suballocs, protects offset-0 arena sentinels, runs full dedicated Split-K");
        }

        // 8n. P6-HF2 F2: mm_multi() on verify windows (T=9..16) MUST strip-chunk in 8-column slices so
        //     T=9, T=12, T=16 outputs match T=1 bit-for-bit on F32, Q8_0, and Q6_K projections.
        {
            q4::gpu_backend_options opt_f2{};
            opt_f2.devices    = { 0 };
            opt_f2.repeatable = false;
            auto ops_f2       = q4::make_gpu_native_test_ops(opt_f2);
            ops_f2->reserve_fast(0, 65536u);
            const q4_launch l_sync{ 0, q4_queue_compute };
            q4_launch l_vw = l_sync;
            l_vw.mode.fast          = 1;
            l_vw.mode.any_fast      = 1;
            l_vw.mode.prompt_fast   = 1;
            l_vw.mode.verify_window = 1;
            l_vw.mode.fast_cls      = q4fast_attn;

            auto check_mm_multi_t_invariance = [&](uint32_t ty, int32_t n_in, int32_t n_out) -> bool {
                constexpr int32_t kMaxT = 16;
                const uint64_t rb = q4::row_bytes(ty, n_in);
                std::vector<uint8_t> hw0((size_t) n_out * rb), hw1((size_t) n_out * rb);
                if (ty == q4::T_F32) {
                    auto * f0 = reinterpret_cast<float *>(hw0.data());
                    auto * f1 = reinterpret_cast<float *>(hw1.data());
                    for (size_t i = 0; i < hw0.size() / sizeof(float); ++i) {
                        f0[i] = std::sin((float) (i + 1u) * 0.031f) * 0.25f;
                        f1[i] = std::cos((float) (i + 7u) * 0.047f) * 0.25f;
                    }
                } else if (ty == q4::T_Q8_0) {
                    for (int32_t r = 0; r < n_out; ++r) {
                        for (int32_t b = 0; b < n_in / 32; ++b) {
                            uint8_t * p0 = hw0.data() + (size_t) r * rb + (size_t) b * 34u;
                            uint8_t * p1 = hw1.data() + (size_t) r * rb + (size_t) b * 34u;
                            const uint16_t d = 0x3400u;
                            std::memcpy(p0, &d, 2);
                            std::memcpy(p1, &d, 2);
                            for (int j = 0; j < 32; ++j) {
                                p0[2 + j] = (uint8_t) (int8_t) (((r * 7 + b * 11 + j * 3) % 121) - 60);
                                p1[2 + j] = (uint8_t) (int8_t) (((r * 5 + b * 13 + j * 7 + 19) % 121) - 60);
                            }
                        }
                    }
                } else {  // T_Q6_K
                    for (int32_t r = 0; r < n_out; ++r) {
                        for (int32_t b = 0; b < n_in / 256; ++b) {
                            uint8_t * p0 = hw0.data() + (size_t) r * rb + (size_t) b * 210u;
                            uint8_t * p1 = hw1.data() + (size_t) r * rb + (size_t) b * 210u;
                            for (int j = 0; j < 192; ++j) {
                                p0[j] = (uint8_t) ((r * 7 + b * 13 + j * 3) & 0xff);
                                p1[j] = (uint8_t) ((r * 5 + b * 17 + j * 11 + 29) & 0xff);
                            }
                            for (int j = 0; j < 16; ++j) {
                                p0[192 + j] = (uint8_t) (int8_t) (((r + b + j) % 29) - 14);
                                p1[192 + j] = (uint8_t) (int8_t) (((r * 3 + b + j + 5) % 29) - 14);
                            }
                            const uint16_t d = 0x3000u;
                            std::memcpy(p0 + 208, &d, 2);
                            std::memcpy(p1 + 208, &d, 2);
                        }
                    }
                }
                std::vector<float> hx((size_t) kMaxT * (size_t) n_in);
                for (size_t i = 0; i < hx.size(); ++i) {
                    hx[i] = std::sin((float) (i + 3u) * 0.113f) * 0.75f;
                }
                uint8_t * dw0 = static_cast<uint8_t *>(ops_f2->alloc(0, hw0.size(), q4_mem::device));
                uint8_t * dw1 = static_cast<uint8_t *>(ops_f2->alloc(0, hw1.size(), q4_mem::device));
                float *   dx  = static_cast<float *>(ops_f2->alloc(0, hx.size() * sizeof(float), q4_mem::device));
                float *   dy0 = static_cast<float *>(ops_f2->alloc(0, (size_t) kMaxT * (size_t) n_out * sizeof(float), q4_mem::device));
                float *   dy1 = static_cast<float *>(ops_f2->alloc(0, (size_t) kMaxT * (size_t) n_out * sizeof(float), q4_mem::device));
                ops_f2->copy(l_sync, dw0, hw0.data(), hw0.size());
                ops_f2->copy(l_sync, dw1, hw1.data(), hw1.size());
                ops_f2->copy(l_sync, dx, hx.data(), hx.size() * sizeof(float));

                q4_wdesc w0{}, w1{};
                w0.type = ty; w0.n_in = n_in; w0.n_out = n_out; w0.row_bytes = rb; w0.data = dw0; w0.scale = 1.0f;
                w1.type = ty; w1.n_in = n_in; w1.n_out = n_out; w1.row_bytes = rb; w1.data = dw1; w1.scale = 1.0f;

                // Collect exact T=1 reference for every token row t in 0..kMaxT-1
                std::vector<float> ref0((size_t) kMaxT * (size_t) n_out), ref1((size_t) kMaxT * (size_t) n_out);
                for (int32_t t = 0; t < kMaxT; ++t) {
                    q4a_mm a1[2] = {};
                    a1[0].w = w0; a1[0].x = dx + (int64_t) t * n_in; a1[0].ldx = n_in;
                    a1[0].y = dy0; a1[0].ldy = n_out; a1[0].T = 1; a1[0].alpha = 1.0f;
                    a1[1].w = w1; a1[1].x = dx + (int64_t) t * n_in; a1[1].ldx = n_in;
                    a1[1].y = dy1; a1[1].ldy = n_out; a1[1].T = 1; a1[1].alpha = 1.0f;
                    ops_f2->mm_multi(l_vw, a1, 2);
                    ops_f2->copy(l_sync, ref0.data() + (size_t) t * (size_t) n_out, dy0, (size_t) n_out * sizeof(float));
                    ops_f2->copy(l_sync, ref1.data() + (size_t) t * (size_t) n_out, dy1, (size_t) n_out * sizeof(float));
                    ops_f2->sync(l_sync);
                }

                bool ok = true;
                for (int32_t T : { 8, 9, 12, 16 }) {
                    q4a_mm am[2] = {};
                    am[0].w = w0; am[0].x = dx; am[0].ldx = n_in; am[0].y = dy0; am[0].ldy = n_out; am[0].T = T; am[0].alpha = 1.0f;
                    am[1].w = w1; am[1].x = dx; am[1].ldx = n_in; am[1].y = dy1; am[1].ldy = n_out; am[1].T = T; am[1].alpha = 1.0f;
                    ops_f2->mm_multi(l_vw, am, 2);
                    std::vector<float> got0((size_t) T * (size_t) n_out), got1((size_t) T * (size_t) n_out);
                    ops_f2->copy(l_sync, got0.data(), dy0, got0.size() * sizeof(float));
                    ops_f2->copy(l_sync, got1.data(), dy1, got1.size() * sizeof(float));
                    ops_f2->sync(l_sync);
                    for (size_t i = 0; i < got0.size(); ++i) {
                        if (!std::isfinite(got0[i]) || got0[i] != ref0[i] ||
                            !std::isfinite(got1[i]) || got1[i] != ref1[i]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                }
                ops_f2->release(0, dw0, q4_mem::device);
                ops_f2->release(0, dw1, q4_mem::device);
                ops_f2->release(0, dx, q4_mem::device);
                ops_f2->release(0, dy0, q4_mem::device);
                ops_f2->release(0, dy1, q4_mem::device);
                return ok;
            };

            const bool f32_ok = check_mm_multi_t_invariance(q4::T_F32, 128, 64);
            const bool q8_ok  = check_mm_multi_t_invariance(q4::T_Q8_0, 256, 64);
            const bool q6k_ok = check_mm_multi_t_invariance(q4::T_Q6_K, 256, 128);
            check(f32_ok && q8_ok && q6k_ok,
                  "P6-HF2 F2: mm_multi verify_window T=8,9,12,16 matches T=1 bit-for-bit across F32, Q8_0, and Q6_K");
        }
        (void) base;
    }

    std::printf("=== Result (warp=%d): %s (passed=%d, failed=%d, total=%d) ===\n", Q4_EMU_WARP,
                g_fail == 0 ? "ALL PASS" : "FAILED", g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
