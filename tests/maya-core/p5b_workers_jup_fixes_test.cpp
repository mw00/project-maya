// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
// Project Maya - Maya-Core
//
// Phase 5B Workers/Collectives (W1..W5) & Multi-GPU R2 Closure (A01..A10, B01..B12, C01..C03)
// verification suite under CPU emulation (w32 and w64) and ThreadSanitizer.
//
// Includes real q4g_ctx.cu, q4g_tp_allreduce.cu, q4g_tp_host_sum.cpp, q4g_pf_tc.cu, q4g_w34.cu,
// and q4k_glm53.h directly (zero mocks for core runtime, collectives, and kernel math).

#include "gpu/q4g_ctx.cu"
#include "gpu/q4g_tp_allreduce.cu"
#include "gpu/q4g_tp_host_sum.cpp"
#include "gpu/q4g_pfil.cu"
#include "gpu/q4g_pf_tc.cu"
#include "gpu/q4g_w34.cu"
#include "gpu/q4k_glm53.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::fflush(stderr);
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", msg);
        std::fflush(stdout);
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
        if (had_prev) {
            set_env_var(name.c_str(), prev.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
};

class MinimalCtxOps final : public q4g_ops_base {
  public:
    using q4g_ops_base::q4g_ops_base;
#define Q4_STUB(name, arg) \
    void name(const q4_launch &, const arg &) override { throw q4::error("stub " #name); }
    Q4_DEV_FAMILIES(Q4_STUB)
#undef Q4_STUB
};

q4_launch make_launch(int dev, int queue = q4_queue_compute) {
    q4_launch l{};
    l.dev   = dev;
    l.queue = queue;
    return l;
}

float ref_q8s512_sanitize(float v) {
    if (!std::isfinite(v)) {
        if (v != v) return 0.0f;
        return (v < 0.0f) ? -q4k_tp_q8s512_max_abs : q4k_tp_q8s512_max_abs;
    }
    if (v > q4k_tp_q8s512_max_abs) return q4k_tp_q8s512_max_abs;
    if (v < -q4k_tp_q8s512_max_abs) return -q4k_tp_q8s512_max_abs;
    return v;
}

int ref_q8s512_rne_clamp127(float s) {
    if (!(s == s)) return 0;
    if (s >= 127.0f) return 127;
    if (s <= -127.0f) return -127;
    const float a = (s < 0.0f) ? -s : s;
    const int   i = static_cast<int>(a);
    const float f = a - static_cast<float>(i);
    int         r = i;
    if (f > 0.5f || (f == 0.5f && (i & 1) != 0)) ++r;
    return (s < 0.0f) ? -r : r;
}

// Independent scalar Q8S512 reference (pack -> rank-order sum -> requant -> unpack + optional residual)
// matching B10 shared finite/underflow/rounding contract bit-for-bit.
void scalar_q8s512_pack_ref(const float * src, uint8_t * dst, size_t n) {
    const size_t n_sb = n >> 9;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const float * s_sb = src + sb * 512u;
        int8_t *      dq   = reinterpret_cast<int8_t *>(dst + sb * (size_t) q4k_tp_q8s512_bytes);
        uint16_t *    dd   = reinterpret_cast<uint16_t *>(dst + sb * (size_t) q4k_tp_q8s512_bytes + 512u);
        for (int blk = 0; blk < 16; ++blk) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k]        = ref_q8s512_sanitize(s_sb[blk * 32 + k]);
                const float av = std::fabs(vals[k]);
                if (av > amax) amax = av;
            }
            if (amax >= q4k_tp_q8s512_min_amax) {
                const float d   = amax * (1.0f / 127.0f);
                const float inv = 127.0f / amax;
                dd[blk]         = q4::fp32_to_bf16(d);
                for (int k = 0; k < 32; ++k) {
                    dq[blk * 32 + k] = (int8_t) ref_q8s512_rne_clamp127(vals[k] * inv);
                }
            } else {
                dd[blk] = 0u;
                for (int k = 0; k < 32; ++k) dq[blk * 32 + k] = 0;
            }
        }
    }
}

void scalar_q8s512_sum_ref(const std::vector<std::vector<uint8_t>> & packed, std::vector<uint8_t> & out, size_t n) {
    const size_t n_sb = n >> 9;
    const int    nr   = (int) packed.size();
    out.assign(n_sb * (size_t) q4k_tp_q8s512_bytes, 0u);
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const size_t off = sb * (size_t) q4k_tp_q8s512_bytes;
        int8_t *     dq  = reinterpret_cast<int8_t *>(out.data() + off);
        uint16_t *   dd  = reinterpret_cast<uint16_t *>(out.data() + off + 512u);
        for (int blk = 0; blk < 16; ++blk) {
            float acc[32] = {};
            for (int r = 0; r < nr; ++r) {
                const int8_t *   sq = reinterpret_cast<const int8_t *>(packed[(size_t) r].data() + off) + blk * 32;
                const uint16_t * sd = reinterpret_cast<const uint16_t *>(packed[(size_t) r].data() + off + 512u);
                const float      dr = ref_q8s512_sanitize(q4::bf16_to_fp32(sd[blk]));
                for (int k = 0; k < 32; ++k) {
                    const float prod = (float) (int) sq[k] * dr;
                    acc[k]           = acc[k] + prod;
                }
            }
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                acc[k]         = ref_q8s512_sanitize(acc[k]);
                const float av = std::fabs(acc[k]);
                if (av > amax) amax = av;
            }
            if (amax >= q4k_tp_q8s512_min_amax) {
                const float d   = amax * (1.0f / 127.0f);
                const float inv = 127.0f / amax;
                dd[blk]         = q4::fp32_to_bf16(d);
                for (int k = 0; k < 32; ++k) {
                    dq[blk * 32 + k] = (int8_t) ref_q8s512_rne_clamp127(acc[k] * inv);
                }
            } else {
                dd[blk] = 0u;
                for (int k = 0; k < 32; ++k) dq[blk * 32 + k] = 0;
            }
        }
    }
}

void scalar_q8s512_unpack_ref(const uint8_t * src, const float * res, float * dst, size_t n) {
    const size_t n_sb = n >> 9;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const size_t     off = sb * (size_t) q4k_tp_q8s512_bytes;
        const int8_t *   sq  = reinterpret_cast<const int8_t *>(src + off);
        const uint16_t * sd  = reinterpret_cast<const uint16_t *>(src + off + 512u);
        for (int blk = 0; blk < 16; ++blk) {
            const float d = q4::bf16_to_fp32(sd[blk]);
            for (int k = 0; k < 32; ++k) {
                const size_t idx = sb * 512u + (size_t) blk * 32u + (size_t) k;
                float        v   = (float) (int) sq[blk * 32 + k] * d;
                if (res != nullptr) v = v + res[idx];
                dst[idx] = v;
            }
        }
    }
}

void test_w1_internal_pools_and_a02_rank_pool_retry() {
    const auto rep = maya::tp::tp_run_internal_pool_selftests();
    check(rep.passed_bf16_widths, "W1/B3 TpHostSummerPool BF16 alternating widths 1/2/4/8/2/1 exact parity");
    check(rep.passed_q8s512_widths, "W1/B3 TpHostSummerPool Q8S512 alternating widths 1/2/4/8/2/1 exact parity");
    check(rep.passed_pre_sleep_race, "W1/B3 TpHostSummerPool pre-sleep lost-wakeup race stress (spin=0)");
    check(rep.passed_spawn_rollback, "W1/B3 TpHostSummerPool thread creation failure rollback + recovery");
    check(rep.passed_watchdog_quar, "W1/B3 TpHostSummerPool watchdog timeout quarantine + zero-UAF join");
    check(rep.passed_rank_pool_race, "W1/B3 TpRankWorkerPool pre-sleep race + spawn rollback");
    check(rep.passed_rank_pool_throw, "W1/B3 TpRankWorkerPool exception reuse + watchdog quarantine");
    check(rep.passed_malformed_watchdog, "A01/B03 strict env parser rejects malformed/signed/overflow watchdog strings");
    check(rep.passed_poison_inline, "A01 poisoned TpHostSummerPool rejects n_threads==1 inline shortcut");
    check(rep.passed_owned_ptr_tables, "A01 TpHostSummerPool owns copied pointer tables across delayed workers");
    check(rep.passed_rank_bind_rollback, "A02 TpRankWorkerPool rolls back completely on partial device bind failure");
    check(rep.passed_rank_running_join, "A01/N07 TpRankWorkerPool joins in-flight running rank submitter before throw (0 UAF)");
    check(rep.passed_host_running_join, "A01/N07 TpHostSummerPool joins in-flight running host worker before throw (0 UAF)");
    check(rep.passed_supervisor_escalate, "A01 internal TpRankWorkerPool independent supervisor escalates & reads watchdog_ms() deadlock-free");
    check(rep.passed_r37_infra_pre_run, "R37 internal rank & host pools capture pre-run infrastructure exceptions before ack");
    check(rep.passed_r37_infra_post_run, "R37 internal rank & host pools capture post-run infrastructure exceptions before ack");
    check(rep.passed_a01_supervisor_pre_pub, "A01 internal rank & host pools start supervisor before publish (0 abandoned jobs on spawn throw)");
    check(rep.passed_a01_hook_lockfree, "A01 internal rank pool escalation hook reads worker/slot counts deadlock-free & fires once");

    // A02: End-to-end communicator retry WITHOUT test calling rank_pool.init() directly.
    // Inject spawn failure at rank 1, then bind failure at rank 2 inside TpA2aCommunicator Q8S512 path;
    // verify the very next all_reduce retries init automatically and executes ALL 4 ranks cleanly.
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", "0");
        ScopedEnv env_q8("MAYA_TP_LARGE_Q8", "1");
#if defined(__SANITIZE_THREAD__)
        ScopedEnv env_wd("MAYA_TP_WORKER_WATCHDOG_MS", "300000");
#endif
        constexpr int    kNr = 4;
        constexpr size_t kN  = 65536u;
        std::vector<int> devs = { 0, 1, 2, 3 };
        maya::tp::TpA2aCommunicator comm(devs, kN, maya::tp::AllReduceMode::HostSummerBf16);
        std::vector<float *>       d_in(kNr), d_out(kNr);
        std::vector<const float *> c_in(kNr);
        for (int r = 0; r < kNr; ++r) {
            d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kN * sizeof(float)));
            d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kN * sizeof(float)));
            c_in[r]  = d_in[r];
        }
        auto load_vals = [&](float base) {
            for (int r = 0; r < kNr; ++r) {
                std::vector<float> tmp(kN, base + (float) (r + 1) * 0.5f);
                maya::tp::tp_copy_h2d(r, d_in[r], tmp.data(), kN * sizeof(float));
                std::vector<float> sentinel(kN, -55.0f);
                maya::tp::tp_copy_h2d(r, d_out[r], sentinel.data(), kN * sizeof(float));
            }
        };

        // 1) Partial spawn fail at rank 1 -> must roll back completely so next call retries init.
        load_vals(10.0f);
        comm.set_test_fail_rank_spawn_at(1);
        bool spawn_threw = false;
        try {
            comm.all_reduce(c_in, d_out, kN);
        } catch (const std::runtime_error &) {
            spawn_threw = true;
        }
        comm.set_test_fail_rank_spawn_at(-1);

        // 2) Partial bind fail at rank 2 -> must ALSO roll back completely (not leave active()==true!).
        load_vals(20.0f);
        comm.set_test_fail_rank_bind_at(2);
        bool bind_threw = false;
        try {
            comm.all_reduce(c_in, d_out, kN);
        } catch (const std::runtime_error &) {
            bind_threw = true;
        }
        comm.set_test_fail_rank_bind_at(-1);

        // 3) Immediate retry with distinct payload (base=4.0 -> sum = 4*4 + (0.5+1.0+1.5+2.0) = 21.0f).
        load_vals(4.0f);
        comm.all_reduce(c_in, d_out, kN);
        comm.sync_all();
        bool all_ranks_ok = (comm.last_call().algo == maya::tp::ExecutedAlgo::HostSummerQ8S512);
        std::vector<float> back(kN);
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_copy_d2h(r, back.data(), d_out[r], kN * sizeof(float));
            // N10: Verify EVERY element across ALL stripes & ranks (not just endpoints!).
            for (size_t i = 0; i < kN; ++i) {
                if (!std::isfinite(back[i]) || std::fabs(back[i] - 21.0f) > 0.25f) {
                    all_ranks_ok = false;
                    break;
                }
            }
        }
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(spawn_threw && bind_threw && all_ranks_ok,
              "A02 TpA2aCommunicator Q8S512 partial spawn/bind failure rolls back and retries all 4 ranks cleanly");
    }
}

void test_w2_peer_isolation_staging_and_a03_b01_b02() {
    // 1. MAYA_Q4_GPU_PEER=0: zero peer driver calls, DISTINCT forward & reverse payloads across 700 KiB staging.
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", "0");
        q4g_peer_invalidate_all();
        q4g_peer_reset_diag_stats();
        q4g_ctx_test_clear_force_edge_fails();
        q4g_ctx_test_set_fail_stage_op(0);

        MinimalCtxOps ops(std::vector<int>{ 0, 1, 2, 3 });
        check(ops.peer_disabled(), "W2/B01 MAYA_Q4_GPU_PEER=0 marks q4g_ops_base peer_disabled");
        const auto d_init = q4g_peer_get_diag_stats();
        check(d_init.can_access_calls == 0u && d_init.enable_calls == 0u && d_init.disable_calls == 0u &&
                  d_init.probe_calls == 0u,
              "W2/B01 MAYA_Q4_GPU_PEER=0 constructor issues 0 peer driver/probe calls");

        constexpr size_t kBytes = 700u * 1024u;
        std::vector<uint8_t> h_fwd(kBytes), h_rev(kBytes), h_dst(kBytes, 0u), h_back(kBytes, 0u);
        for (size_t i = 0; i < kBytes; ++i) {
            h_fwd[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xffu);
            h_rev[i] = static_cast<uint8_t>((i * 53u + 193u) & 0xffu);
        }
        void * d0 = ops.alloc(0, kBytes, q4_mem::device);
        void * d1 = ops.alloc(1, kBytes, q4_mem::device);
        void * d2 = ops.alloc(2, kBytes, q4_mem::device);
        void * d3 = ops.alloc(3, kBytes, q4_mem::device);
        ops.copy(make_launch(0, q4_queue_compute), d0, h_fwd.data(), kBytes);
        ops.copy_peer(1, d1, 0, d0, kBytes);
        ops.copy(make_launch(1, q4_queue_compute), h_dst.data(), d1, kBytes);
        // Load distinct reverse payload on GPU 1 before copying back to GPU 0!
        ops.copy(make_launch(1, q4_queue_compute), d1, h_rev.data(), kBytes);
        ops.copy_peer(0, d0, 1, d1, kBytes);
        ops.copy(make_launch(0, q4_queue_compute), h_back.data(), d0, kBytes);
        ops.sync(make_launch(0, q4_queue_compute));
        ops.sync(make_launch(1, q4_queue_compute));

        // A03: Inject staging failures (1=D2H record, 2=dst wait, 3=H2D record) -> must throw, drain, and recover
        // on reversed endpoints with fresh distinct payloads.
        bool stage_err_ok = true;
        for (int mode = 1; mode <= 3; ++mode) {
            q4g_ctx_test_set_fail_stage_op(mode);
            bool threw = false;
            try {
                ops.copy_peer(1, d1, 0, d0, kBytes);
            } catch (const q4::error &) {
                threw = true;
            }
            q4g_ctx_test_set_fail_stage_op(0);
            if (!threw) stage_err_ok = false;
            // Reversed copy 1 -> 0 with distinct payload after fault must succeed cleanly.
            std::vector<uint8_t> h_rec(kBytes, static_cast<uint8_t>(0xa0u + mode)), h_chk(kBytes, 0u);
            ops.copy(make_launch(1), d1, h_rec.data(), kBytes);
            ops.copy_peer(0, d0, 1, d1, kBytes);
            ops.copy(make_launch(0), h_chk.data(), d0, kBytes);
            if (h_chk != h_rec) stage_err_ok = false;
        }
        // A03 mode 6: staging drain failure on (0,1) quarantines slab 0 AND marks endpoints (0,1) drain_unsafe;
        // subsequent reuse of unsafe endpoints (0,1) is REFUSED while healthy endpoints (2,3) succeed on slab 1!
        const uint64_t qres_before = q4g_ctx_quarantined_resource_count();
        q4g_ctx_test_set_fail_stage_op(6);
        bool drain_fail_threw = false;
        try {
            ops.copy_peer(1, d1, 0, d0, kBytes);
        } catch (const q4::error &) {
            drain_fail_threw = true;
        }
        q4g_ctx_test_set_fail_stage_op(0);
        const bool ep01_unsafe = ops.device_drain_unsafe(0) && ops.device_drain_unsafe(1) &&
                                 !ops.device_drain_unsafe(2) && !ops.device_drain_unsafe(3);
        bool unsafe_reuse_refused = false;
        try {
            ops.copy_peer(1, d1, 0, d0, kBytes);
        } catch (const q4::error &) {
            unsafe_reuse_refused = true;
        }
        std::vector<uint8_t> h_s1(kBytes, 0x7eu), h_s1_chk(kBytes, 0u);
        ops.copy(make_launch(2), d2, h_s1.data(), kBytes);
        ops.copy_peer(3, d3, 2, d2, kBytes);
        ops.copy(make_launch(3), h_s1_chk.data(), d3, kBytes);

        // Release on drain_unsafe devices (0,1) MUST quarantine allocations instead of freeing live buffers.
        ops.release(0, d0, q4_mem::device);
        ops.release(1, d1, q4_mem::device);
        ops.release(2, d2, q4_mem::device);
        ops.release(3, d3, q4_mem::device);
        const uint64_t qres_after = q4g_ctx_quarantined_resource_count();

        const auto d_after = q4g_peer_get_diag_stats();
        check(h_dst == h_fwd && h_back == h_rev && d_after.peer_copy_calls == 0u && d_after.can_access_calls == 0u &&
                  d_after.enable_calls == 0u && d_after.disable_calls == 0u && d_after.probe_calls == 0u &&
                  ops.live_events() == 0,
              "W2/B01 MAYA_Q4_GPU_PEER=0 stages distinct forward/reverse 700 KiB cleanly with 0 peer driver calls");
        check(stage_err_ok && drain_fail_threw && ep01_unsafe && unsafe_reuse_refused && h_s1_chk == h_s1 &&
                  qres_after > qres_before,
              "A03 staging drain-fail quarantines slab 0 & endpoints (0,1), refuses reuse, while healthy (2,3) succeed");
    }

    // 2. B01: Forced P2pA2aCopy under MAYA_Q4_GPU_PEER=off falls back to HostSummerBf16 with 0 peer calls,
    //    AND explicit HostSummerBf16 under peer-enabled skips mesh discovery completely (0 peer calls)!
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", "off");
        q4g_peer_invalidate_all();
        q4g_peer_reset_diag_stats();

        maya::tp::TpA2aCommunicator comm_auto({ 0, 1, 2, 3 }, 16384u, maya::tp::AllReduceMode::Auto);
        maya::tp::TpA2aCommunicator comm_copy({ 0, 1, 2, 3 }, 16384u, maya::tp::AllReduceMode::P2pA2aCopy);
        const auto d = q4g_peer_get_diag_stats();
        check(comm_auto.effective_mode() == maya::tp::AllReduceMode::HostSummerBf16 &&
                  comm_copy.effective_mode() == maya::tp::AllReduceMode::HostSummerBf16 &&
                  comm_copy.peer_disabled() && !comm_copy.full_p2p_mesh() && d.can_access_calls == 0u &&
                  d.enable_calls == 0u && d.disable_calls == 0u && d.probe_calls == 0u && d.peer_copy_calls == 0u,
              "B01 MAYA_Q4_GPU_PEER=off forces BOTH Auto and explicit P2pA2aCopy to HostSummerBf16 with 0 peer calls");
    }
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
        q4g_peer_invalidate_all();
        q4g_peer_reset_diag_stats();
        // Explicit HostSummerBf16 MUST skip mesh discovery even when peer is enabled!
        maya::tp::TpA2aCommunicator comm_host({ 0, 1, 2, 3 }, 4096u, maya::tp::AllReduceMode::HostSummerBf16);
        const auto d = q4g_peer_get_diag_stats();
        check(comm_host.effective_mode() == maya::tp::AllReduceMode::HostSummerBf16 && d.can_access_calls == 0u &&
                  d.enable_calls == 0u && d.probe_calls == 0u,
              "B01 explicit HostSummerBf16 skips peer mesh discovery completely (0 peer calls)");
    }

    // 3. B02 & A03: Asymmetric directed edge (0->1 fails, 1->0 passes), direct post-copy record/wait failure
    //    invalidates edge cleanly, overlapping Owner A + disabled Owner B never disturbs Owner A.
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
        q4g_peer_invalidate_all();
        q4g_peer_reset_diag_stats();
        q4g_ctx_test_clear_force_edge_fails();
        q4g_ctx_test_set_fail_stage_op(0);

        MinimalCtxOps owner_a(std::vector<int>{ 0, 1 });
        const auto d0_stats = q4g_peer_get_diag_stats();
        check(d0_stats.probe_calls == 0u && d0_stats.enable_calls == 0u,
              "W2 lazy peer discovery defers probes until first copy_peer");

        constexpr size_t kN = 4096u;
        std::vector<uint8_t> pat_fwd(kN, 0x3du), pat_rev(kN, 0xc7u), back_a(kN, 0u), back_rev(kN, 0u), back_b(kN, 0u);
        void * a0 = owner_a.alloc(0, kN, q4_mem::device);
        void * a1 = owner_a.alloc(1, kN, q4_mem::device);

        // Asymmetric directed edge: force (0->1) probe failure while (1->0) succeeds!
        q4g_ctx_test_set_force_edge_fail(0, 1, true);
        owner_a.copy(make_launch(0), a0, pat_fwd.data(), kN);
        owner_a.copy_peer(1, a1, 0, a0, kN);  // exec=0 -> remote=1 fails probe -> stages!
        owner_a.copy(make_launch(1), back_a.data(), a1, kN);
        owner_a.copy(make_launch(1), a1, pat_rev.data(), kN);
        owner_a.copy_peer(0, a0, 1, a1, kN);  // exec=1 -> remote=0 succeeds -> direct!
        owner_a.copy(make_launch(0), back_rev.data(), a0, kN);
        const auto d_asym = q4g_peer_get_diag_stats();
        q4g_ctx_test_clear_force_edge_fails();
        check(back_a == pat_fwd && back_rev == pat_rev && d_asym.staged_copy_calls == 1u &&
                  d_asym.peer_copy_calls == 1u && d_asym.probe_calls == 2u,
              "B02 asymmetric directed edge (0->1 fail stages, 1->0 ok direct) preserves distinct payloads");

        // Now clear edge failure, invalidate, and verify direct (0->1) + A03 direct post-copy record/wait failure (4, 5).
        q4g_peer_invalidate_all();
        q4g_peer_reset_diag_stats();
        owner_a.copy(make_launch(0), a0, pat_fwd.data(), kN);
        owner_a.copy_peer(1, a1, 0, a0, kN);
        owner_a.copy_peer(1, a1, 0, a0, kN);  // cached
        owner_a.copy(make_launch(1), back_a.data(), a1, kN);
        const auto d1_stats = q4g_peer_get_diag_stats();
        check(back_a == pat_fwd && d1_stats.probe_calls == 1u && d1_stats.peer_copy_calls == 2u &&
                  d1_stats.staged_copy_calls == 0u,
              "W2/B02 lazy directed peer probe caches (0->1) on first copy_peer and reuses on second");

        // A03: Direct post-copy EventRecord (4) and StreamWaitEvent (5) fail -> drain & invalidate (0->1) so next re-probes!
        bool direct_err_ok = true;
        for (int mode = 4; mode <= 5; ++mode) {
            q4g_ctx_test_set_fail_stage_op(mode);
            bool threw = false;
            try {
                owner_a.copy_peer(1, a1, 0, a0, kN);
            } catch (const q4::error &) {
                threw = true;
            }
            q4g_ctx_test_set_fail_stage_op(0);
            if (!threw) direct_err_ok = false;
            const auto d_pre = q4g_peer_get_diag_stats();
            owner_a.copy_peer(1, a1, 0, a0, kN);
            const auto d_post = q4g_peer_get_diag_stats();
            if (d_post.probe_calls != d_pre.probe_calls + 1u) direct_err_ok = false;
        }
        check(direct_err_ok, "A03 direct copy_peer post-record/post-wait failure drains & invalidates edge for re-probe");

        // Overlapping disabled Owner B never revokes live Owner A's adopted edge.
        const auto d_pre_b = q4g_peer_get_diag_stats();
        {
            ScopedEnv disable_b("MAYA_Q4_GPU_PEER", "0");
            MinimalCtxOps owner_b(std::vector<int>{ 0, 1 });
            void * b0 = owner_b.alloc(0, kN, q4_mem::device);
            void * b1 = owner_b.alloc(1, kN, q4_mem::device);
            owner_b.copy(make_launch(0), b0, pat_rev.data(), kN);
            owner_b.copy_peer(1, b1, 0, b0, kN);
            owner_b.copy(make_launch(1), back_b.data(), b1, kN);
            owner_b.release(0, b0, q4_mem::device);
            owner_b.release(1, b1, q4_mem::device);
        }
        owner_a.copy_peer(1, a1, 0, a0, kN);
        const auto d_post_b = q4g_peer_get_diag_stats();
        check(back_b == pat_rev && d_post_b.disable_calls == 0u &&
                  d_post_b.staged_copy_calls == d_pre_b.staged_copy_calls + 1u &&
                  d_post_b.peer_copy_calls == d_pre_b.peer_copy_calls + 1u &&
                  d_post_b.probe_calls == d_pre_b.probe_calls,
              "W2/B02 disabled Owner B stages without disabling live Owner A adopted peer edge");

        const uint64_t gen_before = q4g_peer_context_generation();
        q4g_peer_invalidate_device(0);
        const uint64_t gen_after = q4g_peer_context_generation();
        owner_a.copy_peer(1, a1, 0, a0, kN);
        const auto d4_stats = q4g_peer_get_diag_stats();
        check(gen_after > gen_before && d4_stats.probe_calls == d_post_b.probe_calls + 1u &&
                  d4_stats.peer_copy_calls == d_post_b.peer_copy_calls + 1u,
              "W2/B02 context-generation invalidation forces fresh directed peer probe");

        // B02: Pause copy_peer AFTER cache hit via post-lookup hook -> invalidate on another thread ->
        // verify revoked admission lease rejects stale cached submit (re-probes on fresh epoch) AND
        // q4g_peer_set_edge / q4g_peer_merge_edge reject ctx_gen == 0 and stale ctx_gen!
        {
            struct LookupHook {
                std::mutex              mu;
                std::condition_variable cv;
                bool                    entered = false;
                bool                    release = false;
            } lh;
            q4g_ctx_test_set_post_lookup_hook(
                [](int, int, void * ud) {
                    auto * h = static_cast<LookupHook *>(ud);
                    std::unique_lock<std::mutex> lk(h->mu);
                    h->entered = true;
                    h->cv.notify_all();
                    h->cv.wait(lk, [&]() { return h->release; });
                },
                &lh);

            const auto d_pre_race = q4g_peer_get_diag_stats();
            std::vector<uint8_t> h_race(kN, 0x5au), h_race_out(kN, 0u);
            owner_a.copy(make_launch(0), a0, h_race.data(), kN);
            std::atomic<bool> stale_rejected{false};
            std::thread copier([&]() {
                try {
                    owner_a.copy_peer(1, a1, 0, a0, kN);
                } catch (const q4::error &) {
                    stale_rejected.store(true, std::memory_order_release);
                }
            });
            {
                std::unique_lock<std::mutex> lk(lh.mu);
                lh.cv.wait(lk, [&]() { return lh.entered; });
            }
            // Invalidate while copier is paused right after cache hit (before acquiring admission lease!).
            q4g_peer_invalidate_all();
            {
                std::lock_guard<std::mutex> lk(lh.mu);
                lh.release = true;
            }
            lh.cv.notify_all();
            copier.join();
            q4g_ctx_test_set_post_lookup_hook(nullptr, nullptr);
            // Fresh retry after invalidation re-probes cleanly and transfers the exact payload!
            owner_a.copy_peer(1, a1, 0, a0, kN);
            owner_a.copy(make_launch(1), h_race_out.data(), a1, kN);
            const auto d_post_race = q4g_peer_get_diag_stats();

            // Zero and stale ctx_gen MUST be rejected by set_edge and merge_edge!
            q4g_peer_edge_caps bad_caps{};
            bad_caps.probed   = true;
            bad_caps.copy_ok  = true;
            bad_caps.ctx_gen  = 0u;
            const bool rej_set_zero   = !q4g_peer_set_edge(0, 1, bad_caps);
            const bool rej_merge_zero = !q4g_peer_merge_edge(0, 1, bad_caps, true, false);
            bad_caps.ctx_gen          = q4g_peer_context_generation() - 1u;
            const bool rej_set_stale   = !q4g_peer_set_edge(0, 1, bad_caps);
            const bool rej_merge_stale = !q4g_peer_merge_edge(0, 1, bad_caps, true, false);
            check(stale_rejected.load() && h_race_out == h_race &&
                      d_post_race.probe_calls == d_pre_race.probe_calls + 1u &&
                      d_post_race.peer_copy_calls == d_pre_race.peer_copy_calls + 1u &&
                      rej_set_zero && rej_merge_zero && rej_set_stale && rej_merge_stale,
                  "B02 post-lookup invalidation rejects stale cached peer op (0 stale admit), re-probes on retry, rejects zero/stale ctx_gen");
        }

        // B03: Fatal probe EventQuery error propagates cleanly (not swallowed as false!), and timeout quarantines
        // probe node which q4g_ctx_reclaim_quarantined_probes() reclaims once completed!
        {
            q4g_peer_invalidate_all();
            q4g_ctx_test_set_fail_probe_wait_mode(1);
            bool fatal_probe_threw = false;
            try {
                owner_a.copy_peer(1, a1, 0, a0, kN);
            } catch (const q4::error &) {
                fatal_probe_threw = true;
            }
            q4g_ctx_test_set_fail_probe_wait_mode(0);
            (void) q4g_ctx_reclaim_quarantined_probes();  // flush mode-1 probe node before testing mode-2 retention

            q4g_peer_invalidate_all();
            const uint64_t qp0 = q4g_peer_quarantined_probe_count();
            q4g_ctx_test_set_fail_probe_wait_mode(2);
            bool timeout_probe_threw = false;
            try {
                owner_a.copy_peer(1, a1, 0, a0, kN);  // B03: unretired probe timeout MUST throw & quarantine (no silent fallback!)
            } catch (const q4::error &) {
                timeout_probe_threw = true;
            }
            q4g_ctx_test_set_fail_probe_wait_mode(0);
            const uint64_t qp1 = q4g_peer_quarantined_probe_count();
            // B03: Edge must NOT be cached as benign negative after unretired probe timeout!
            q4g_peer_edge_caps after_to{};
            const bool not_cached_benign = !q4g_peer_get_edge(0, 1, after_to) || !after_to.probed;
            // B03: Failed free during reclaim retains node until retry succeeds!
            q4g_ctx_test_set_fail_reclaim_free_once(true);
            const size_t reclaimed_fail = q4g_ctx_reclaim_quarantined_probes();
            q4g_ctx_test_set_fail_reclaim_free_once(false);
            const size_t reclaimed_probes = q4g_ctx_reclaim_quarantined_probes();
            q4g_peer_invalidate_all();
            check(fatal_probe_threw && timeout_probe_threw && not_cached_benign && qp1 > qp0 &&
                      reclaimed_fail == 0u && reclaimed_probes >= 1u,
                  "B03 ctx peer probe throws on fatal+timeout (no benign negative cache), retains on free fail, reclaims on retry");
        }

        owner_a.release(0, a0, q4_mem::device);
        owner_a.release(1, a1, q4_mem::device);

        // A03 mode 7: direct copy_peer post-fence + failed direct drain latches drain_unsafe BEFORE any
        // cleanup, refuses subsequent reuse, and retains unsafe resources on release/destroy.
        {
            const uint64_t q_pre = q4g_ctx_quarantined_resource_count();
            bool direct7_threw = false, reuse_refused = false, alloc_refused = false, ep_unsafe = false;
            {
                MinimalCtxOps dctx(std::vector<int>{ 0, 1 });
                void * p0 = dctx.alloc(0, 4096u, q4_mem::device);
                void * p1 = dctx.alloc(1, 4096u, q4_mem::device);
                dctx.copy_peer(1, p1, 0, p0, 4096u);  // warm up direct edge
                q4g_ctx_test_set_fail_stage_op(7);
                try {
                    dctx.copy_peer(1, p1, 0, p0, 4096u);
                } catch (const q4::error &) {
                    direct7_threw = true;
                }
                q4g_ctx_test_set_fail_stage_op(0);
                ep_unsafe = dctx.device_drain_unsafe(0) && dctx.device_drain_unsafe(1);
                try {
                    dctx.copy_peer(1, p1, 0, p0, 4096u);
                } catch (const q4::error &) {
                    reuse_refused = true;
                }
                try {
                    (void) dctx.alloc(0, 256u, q4_mem::device);
                } catch (const q4::error &) {
                    alloc_refused = true;
                }
                dctx.release(0, p0, q4_mem::device);
                dctx.release(1, p1, q4_mem::device);
            }
            const uint64_t q_post = q4g_ctx_quarantined_resource_count();
            check(direct7_threw && ep_unsafe && reuse_refused && alloc_refused && q_post > q_pre,
                  "A03 direct copy_peer drain failure latches drain_unsafe, refuses reuse, and quarantines resources");
        }
    }

    // 4. N03 + B02: Independent bad-copy / good-kernel probe rejects copy edges while keeping kernel edges;
    //    explicit P2pA2aCopy falls back to HostSummerBf16; stale adoption clears old fields; epoch invalidation
    //    blocks subsequent rank admission.
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
        ScopedEnv env_rs("MAYA_TP_P2P_RS_AG", "on");
        q4g_peer_invalidate_all();
        q4g_ctx_test_clear_force_edge_fails();
        q4g_ctx_test_clear_force_copy_fails();
        q4g_ctx_test_set_force_copy_fail(0, 1, true);

        constexpr int    kNr = 4;
        constexpr size_t kN  = 16384u;
        // Asymmetric push (0->1 fails) + pull-specific corruption (1->0 pull fails while 1->0 push succeeds!):
        // N03: NEVER authorize A->B on B's stream (pull) using evidence from B->A on B's stream (push)!
        q4g_ctx_test_clear_force_pull_copy_fails();
        q4g_ctx_test_clear_force_d2d_pull_fails();
        q4g_ctx_test_set_force_pull_copy_fail(1, 0, true);
        q4g_ctx_test_set_force_d2d_pull_fail(1, 0, true);
        q4g_peer_invalidate_all();

        maya::tp::TpA2aCommunicator comm_asym_pull({ 0, 1, 2, 3 }, 4096u, maya::tp::AllReduceMode::P2pA2aCopy);
        const bool pull_not_authorized_by_push =
            comm_asym_pull.p2p_copy_pair(1, 0) &&            // push 1->0 on dev 1 OK!
            !comm_asym_pull.p2p_copy_pull_pair(1, 0) &&      // pull 0->1 on dev 1 FAILED!
            !comm_asym_pull.p2p_d2d_pull_pair(1, 0) &&       // D2D pull 0->1 on dev 1 FAILED!
            !comm_asym_pull.full_p2p_d2d_pull_mesh() &&
            !comm_asym_pull.p2p_copy_pair(0, 1) &&           // push 0->1 on dev 0 FAILED!
            (comm_asym_pull.effective_mode() == maya::tp::AllReduceMode::HostSummerBf16);
        // Actually transfer distinct non-uniform payloads over comm_asym_pull and verify EVERY element on ALL 4 ranks!
        std::vector<float *>       pa_in(kNr), pa_out(kNr);
        std::vector<const float *> pa_cin(kNr);
        for (int r = 0; r < kNr; ++r) {
            pa_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, 1024u * sizeof(float)));
            pa_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 1024u * sizeof(float)));
            pa_cin[r] = pa_in[r];
            std::vector<float> vals(1024u);
            for (size_t i = 0; i < 1024u; ++i) vals[i] = (float) (r + 1) * 1.5f + (float) (i % 13u) * 0.25f;
            maya::tp::tp_copy_h2d(r, pa_in[r], vals.data(), 1024u * sizeof(float));
        }
        comm_asym_pull.all_reduce(pa_cin, pa_out, 1024u);
        comm_asym_pull.sync_all();
        bool asym_pull_vals_ok = true;
        for (int r = 0; r < kNr; ++r) {
            std::vector<float> got(1024u);
            maya::tp::tp_copy_d2h(r, got.data(), pa_out[r], 1024u * sizeof(float));
            for (size_t i = 0; i < 1024u; ++i) {
                const float exp_v = 15.0f + 4.0f * (float) (i % 13u) * 0.25f;
                if (!std::isfinite(got[i]) || std::fabs(got[i] - exp_v) > 0.25f) {
                    asym_pull_vals_ok = false;
                    break;
                }
            }
            maya::tp::tp_dev_free(r, pa_in[r]);
            maya::tp::tp_dev_free(r, pa_out[r]);
        }
        q4g_ctx_test_clear_force_pull_copy_fails();
        q4g_ctx_test_clear_force_d2d_pull_fails();
        q4g_peer_invalidate_all();

        maya::tp::TpA2aCommunicator comm_auto({ 0, 1, 2, 3 }, kN, maya::tp::AllReduceMode::Auto);
        // Asymmetric copy failure (0->1 push fails, 1->0 pull passes!): RS/AG is excluded (full_p2p_copy_mesh == false),
        // while explicit P2pA2aCopy qualifies ONLY because 1->0 pull explicitly passed!
        maya::tp::TpA2aCommunicator comm_copy_asym({ 0, 1, 2, 3 }, 4096u, maya::tp::AllReduceMode::P2pA2aCopy);

        const bool kernel_ok_copy_bad =
            comm_auto.p2p_pair(0, 1) && comm_auto.full_p2p_mesh() && !comm_auto.p2p_copy_pair(0, 1) &&
            comm_auto.p2p_copy_pair(1, 0) && comm_auto.p2p_copy_pull_pair(1, 0) && !comm_auto.full_p2p_copy_mesh() &&
            comm_copy_asym.effective_mode() == maya::tp::AllReduceMode::P2pA2aCopy;

        // Bidirectional copy failure (0->1 push AND 1->0 pull fail while kernel probes STILL pass!):
        // explicit P2pA2aCopy MUST fall back to HostSummerBf16!
        q4g_ctx_test_set_force_copy_fail(1, 0, true);
        q4g_ctx_test_set_force_pull_copy_fail(1, 0, true);
        q4g_peer_invalidate_all();
        maya::tp::TpA2aCommunicator comm_copy_bidir({ 0, 1, 2, 3 }, 4096u, maya::tp::AllReduceMode::P2pA2aCopy);
        const bool copy_fallback_host =
            comm_copy_bidir.p2p_pair(0, 1) && comm_copy_bidir.p2p_pair(1, 0) &&
            !comm_copy_bidir.p2p_copy_pair(0, 1) && !comm_copy_bidir.p2p_copy_pair(1, 0) &&
            !comm_copy_bidir.p2p_copy_pull_pair(1, 0) &&
            (comm_copy_bidir.effective_mode() == maya::tp::AllReduceMode::HostSummerBf16);
        q4g_ctx_test_clear_force_copy_fails();
        q4g_ctx_test_clear_force_pull_copy_fails();
        q4g_peer_invalidate_all();
        // Rebuild comm_auto on a clean epoch with asymmetric (0->1) copy fail to verify RS/AG skip AND B02 epoch check.
        q4g_ctx_test_set_force_copy_fail(0, 1, true);
        maya::tp::TpA2aCommunicator comm_auto2({ 0, 1, 2, 3 }, kN, maya::tp::AllReduceMode::Auto);

        std::vector<float *>       d_in(kNr), d_out(kNr);
        std::vector<const float *> c_in(kNr);
        for (int r = 0; r < kNr; ++r) {
            d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kN * sizeof(float)));
            d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kN * sizeof(float)));
            c_in[r]  = d_in[r];
            std::vector<float> tmp(kN, 1.0f + (float) r);
            maya::tp::tp_copy_h2d(r, d_in[r], tmp.data(), kN * sizeof(float));
        }
        // With bad directed copy edge (0->1), Auto 16384 MUST NOT select RS/AG (uses direct kernel path instead).
        comm_auto2.all_reduce(c_in, d_out, kN);
        const bool skipped_rs_ag = (comm_auto2.last_call().algo == maya::tp::ExecutedAlgo::P2pDirect);

        // B02: Invalidate global epoch -> adoption on fresh epoch wipes stale probed kernel/copy fields
        // (so q4g_peer_get_edge returns false while q4g_peer_is_edge_adopted returns true), AND active
        // communicator rejects subsequent rank admission on stale epoch!
        comm_auto2.test_enable_device_sync_emu();
        comm_auto2.set_test_emu_single_rank_launch(true);
        q4g_peer_invalidate_all();
        q4g_peer_mark_edge_adopted(0, 1);
        q4g_peer_edge_caps adopted_caps{};
        const bool got_probed_edge = q4g_peer_get_edge(0, 1, adopted_caps);
        const bool stale_fields_cleared = !got_probed_edge && q4g_peer_is_edge_adopted(0, 1);
        bool stale_rank_rejected = false;
        try {
            comm_auto2.all_reduce_rank_on_stream(0, comm_auto2.stream_handle(0), d_in[0], d_out[0], 1024u);
        } catch (const std::runtime_error &) {
            stale_rank_rejected = true;
        }
        q4g_ctx_test_clear_force_copy_fails();
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(pull_not_authorized_by_push && asym_pull_vals_ok && kernel_ok_copy_bad && copy_fallback_host &&
                  skipped_rs_ag,
              "N03 separate push/pull/D2D-pull probes reject reverse-push-as-pull and verify asymmetric payload transfer");
        check(stale_fields_cleared && stale_rank_rejected && comm_auto2.is_quarantined(),
              "B02 epoch invalidation clears stale adopted fields and blocks subsequent rank admission");

        // B03 + B04 + R38: TP communicator probe fatal query error, host-map fail-closed, and probe setup alloc throw!
        {
            q4g_peer_invalidate_all();
            maya::tp::q4g_tp_test_set_fail_host_map_probe(true);
            maya::tp::TpA2aCommunicator comm_b04({ 0, 1 }, 4096u, maya::tp::AllReduceMode::Auto);
            maya::tp::q4g_tp_test_set_fail_host_map_probe(false);
            q4g_peer_edge_caps ec01{};
            const bool b04_closed = q4g_peer_get_edge(0, 1, ec01) && !ec01.ordered_sig_ok &&
                                    !comm_b04.supports_graph_barrier() && !comm_b04.supports_rank_device_sync(1024u);

            q4g_peer_invalidate_all();
            maya::tp::q4g_tp_test_set_fail_probe_wait_mode(1);
            bool tp_probe_fatal_threw = false;
            try {
                maya::tp::TpA2aCommunicator comm_fatal({ 0, 1 }, 4096u, maya::tp::AllReduceMode::Auto);
                (void) comm_fatal;
            } catch (const std::runtime_error &) {
                tp_probe_fatal_threw = true;
            }
            maya::tp::q4g_tp_test_set_fail_probe_wait_mode(0);

            q4g_peer_invalidate_all();
            maya::tp::q4g_tp_test_set_fail_probe_setup_alloc(true);
            bool setup_alloc_threw = false;
            try {
                maya::tp::TpA2aCommunicator comm_r38({ 0, 1 }, 4096u, maya::tp::AllReduceMode::Auto);
                (void) comm_r38;
            } catch (const std::bad_alloc &) {
                setup_alloc_threw = true;
            }
            maya::tp::q4g_tp_test_set_fail_probe_setup_alloc(false);
            q4g_peer_invalidate_all();

            check(b04_closed && tp_probe_fatal_threw && setup_alloc_threw,
                  "B03/B04/R38 TP probe fails closed on missing host-map, propagates fatal query error, guards setup alloc");
        }
    }
}

void test_a04_mixed_block_timeout_and_auto_refusal() {
    // 1a. A04/N01: Mixed block 0 SUCCEEDS + block 1 TIMES OUT with explicit_gen = 0x300000001ull (block=1, seq_hi=3).
    //     Uses SEPARATE per-rank fault winner words + 2PC commit header: BOTH block 0 and block 1 dst stay untouched!
    {
        constexpr int      kNr   = 4;
        constexpr uint32_t kN    = 8192u;  // 2 CTAs (block 0: [0..4095], block 1: [4096..8191])
        constexpr uint64_t kGen  = 0x0000000300000001ull;
        std::vector<float>    src(kN, 1.25f);
        std::vector<float>    dst(kN, -777.0f);
        std::vector<float>    stage(kN, -888.0f);
        std::vector<uint16_t> recv0[kNr];
        std::vector<uint16_t> recv1[kNr];
        std::vector<uint64_t> flags[kNr];
        std::vector<uint64_t> local_seq(q4k_tp_sync_max_blocks, 0u);
        uint32_t              fault_rec[q4k_tp_fault_words] = {};
        uint32_t              fault_winners[kNr]            = {};
        uint64_t              coord_votes[q4k_tp_2pc_slots * q4k_tp_max_ranks] = {};
        uint64_t              coord_decisions[q4k_tp_2pc_slots]                = {};
        uint64_t              coord_acks[q4k_tp_2pc_slots * q4k_tp_max_ranks]  = {};
        uint64_t              peer_decisions[kNr][q4k_tp_2pc_slots]            = {};

        for (int r = 0; r < kNr; ++r) {
            recv0[r].assign((size_t) kNr * kN, 0u);
            recv1[r].assign((size_t) kNr * kN, 0u);
            flags[r].assign((size_t) q4k_tp_sync_max_blocks * (size_t) q4k_tp_max_ranks, 0u);
        }
        // Block 0: ALL peers (1, 2, 3) satisfied at kGen -> block 0 succeeds into stage!
        flags[0][0u * q4k_tp_max_ranks + 1u] = kGen;
        flags[0][0u * q4k_tp_max_ranks + 2u] = kGen;
        flags[0][0u * q4k_tp_max_ranks + 3u] = kGen;
        // Block 1: peer 1 satisfied, peers 2 and 3 stalled -> block 1 times out and elects min peer=2!
        flags[0][1u * q4k_tp_max_ranks + 1u] = kGen;

        q4a_tp_push_sync_bf16 a{};
        a.src            = src.data();
        a.dst            = dst.data();
        a.stage_dst      = stage.data();
        a.local_seq      = local_seq.data();
        a.explicit_gen   = kGen;
        a.n              = kN;
        a.recv_stride    = kN;
        a.n_ranks        = kNr;
        a.my_rank        = 0;
        a.d_fault        = fault_rec;
        a.d_fault_winner = &fault_winners[0];
        a.timeout_ticks  = 32u;
        for (int r = 0; r < kNr; ++r) {
            a.peer_recv0[r] = recv0[r].data();
            a.peer_recv1[r] = recv1[r].data();
            a.peer_flags[r] = flags[r].data();
        }
        launch_push_sync_bf16(nullptr, a);

        q4a_tp_commit_stage_f32 ca{};
        ca.hdr.explicit_gen    = kGen;
        ca.hdr.coord_votes     = coord_votes;
        ca.hdr.coord_decisions = coord_decisions;
        ca.hdr.coord_acks      = coord_acks;
        ca.hdr.d_fault         = fault_rec;
        ca.hdr.d_fault_winner  = &fault_winners[0];
        ca.hdr.timeout_ticks   = 32u;
        ca.hdr.algo_id         = q4k_tp_algo_device_sync;
        ca.hdr.my_rank         = 0;
        ca.hdr.n_ranks         = kNr;
        for (int r = 0; r < kNr; ++r) ca.hdr.peer_decisions[r] = peer_decisions[r];
        ca.dst       = dst.data();
        ca.stage_src = stage.data();
        ca.n         = kN;
        launch_commit_stage_f32(nullptr, ca);

        bool dst_all_untouched = true;
        for (float v : dst) {
            if (v != -777.0f) {
                dst_all_untouched = false;
                break;
            }
        }
        const size_t slot = (size_t) (kGen & (q4k_tp_2pc_slots - 1u));
        const bool stage_b0_written = (stage[0] != -888.0f);
        const bool peer_got_abort   = (peer_decisions[1][slot] == q4k_tp_2pc_abort_token(kGen)) &&
                                      (coord_decisions[slot] == q4k_tp_2pc_abort_token(kGen));
        check(fault_winners[0] == 1u && fault_winners[1] == 0u && fault_rec[0] == 1u && fault_rec[1] == 1u &&
                  fault_rec[2] == 0u && fault_rec[3] == 2u && fault_rec[4] == 1u && fault_rec[5] == 3u &&
                  fault_rec[6] == q4k_tp_algo_device_sync && fault_rec[7] == q4k_tp_fault_timeout &&
                  stage_b0_written && dst_all_untouched && peer_got_abort,
              "A04/N01 mixed block-0-ok + block-1-timeout records block=1, seq_hi=3, min_peer=2, leaves ALL dst untouched");
    }

    // 1b. A04/N10 Delayed remote peer fault counterexample + N05 unexpected generation 0 fault!
    {
        constexpr int      kNr  = 4;
        constexpr uint32_t kN   = 4096u;
        constexpr uint64_t kGen = 7u;
        std::vector<float>    src(kN, 2.5f);
        std::vector<float>    dst(kN, -666.0f);
        std::vector<float>    stage(kN, -555.0f);
        std::vector<uint16_t> recv0[kNr], recv1[kNr];
        std::vector<uint64_t> flags[kNr];
        std::vector<uint64_t> local_seq(q4k_tp_sync_max_blocks, 0u);
        uint32_t              fault_rec[q4k_tp_fault_words]                    = {};
        uint32_t              fault_winners[kNr]                               = {};
        uint64_t              coord_votes[q4k_tp_2pc_slots * q4k_tp_max_ranks] = {};
        uint64_t              coord_decisions[q4k_tp_2pc_slots]                = {};
        uint64_t              coord_acks[q4k_tp_2pc_slots * q4k_tp_max_ranks]  = {};
        uint64_t              peer_decisions[kNr][q4k_tp_2pc_slots]            = {};
        for (int r = 0; r < kNr; ++r) {
            recv0[r].assign((size_t) kNr * kN, 0u);
            recv1[r].assign((size_t) kNr * kN, 0u);
            flags[r].assign((size_t) q4k_tp_sync_max_blocks * (size_t) q4k_tp_max_ranks, 0u);
        }
        for (int p = 1; p < kNr; ++p) flags[0][p] = kGen;
        const size_t slot = (size_t) (kGen & (q4k_tp_2pc_slots - 1u));
        coord_votes[slot * q4k_tp_max_ranks + 2u] = q4k_tp_2pc_ok_vote(kGen);
        coord_votes[slot * q4k_tp_max_ranks + 3u] = q4k_tp_2pc_ok_vote(kGen);

        q4a_tp_push_sync_bf16 a{};
        a.src            = src.data();
        a.dst            = dst.data();
        a.stage_dst      = stage.data();
        a.local_seq      = local_seq.data();
        a.explicit_gen   = kGen;
        a.n              = kN;
        a.recv_stride    = kN;
        a.n_ranks        = kNr;
        a.my_rank        = 0;
        a.d_fault        = fault_rec;
        a.d_fault_winner = &fault_winners[0];
        a.timeout_ticks  = 32u;
        for (int r = 0; r < kNr; ++r) {
            a.peer_recv0[r] = recv0[r].data();
            a.peer_recv1[r] = recv1[r].data();
            a.peer_flags[r] = flags[r].data();
        }
        launch_push_sync_bf16(nullptr, a);
        const bool phase1_clean = (fault_winners[0] == 0u && stage[0] != -555.0f);

        q4a_tp_commit_stage_f32 ca{};
        ca.hdr.explicit_gen    = kGen;
        ca.hdr.coord_votes     = coord_votes;
        ca.hdr.coord_decisions = coord_decisions;
        ca.hdr.coord_acks      = coord_acks;
        ca.hdr.d_fault         = fault_rec;
        ca.hdr.d_fault_winner  = &fault_winners[0];
        ca.hdr.timeout_ticks   = 32u;
        ca.hdr.algo_id         = q4k_tp_algo_device_sync;
        ca.hdr.my_rank         = 0;
        ca.hdr.n_ranks         = kNr;
        for (int r = 0; r < kNr; ++r) ca.hdr.peer_decisions[r] = peer_decisions[r];
        ca.dst       = dst.data();
        ca.stage_src = stage.data();
        ca.n         = kN;
        launch_commit_stage_f32(nullptr, ca);

        bool dst_untouched = true;
        for (float v : dst) {
            if (v != -666.0f) {
                dst_untouched = false;
                break;
            }
        }
        check(phase1_clean && dst_untouched && fault_winners[0] == 1u && fault_rec[3] == 1u &&
                  peer_decisions[2][slot] == q4k_tp_2pc_abort_token(kGen),
              "A04/N10 2PC blocks early publication before late remote peer fault (separate fault words, gx==1)");

        // N05: Unexpected generation 0 MUST publish explicit q4k_tp_fault_bad_gen fault instead of silently declining!
        uint32_t bad_gen_fault[q4k_tp_fault_words] = {};
        uint32_t bad_gen_win                       = 0u;
        q4a_tp_commit_stage_f32 zc = ca;
        zc.hdr.explicit_gen        = 0ull;
        zc.hdr.d_fault             = bad_gen_fault;
        zc.hdr.d_fault_winner      = &bad_gen_win;
        launch_commit_stage_f32(nullptr, zc);
        check(bad_gen_win == 1u && bad_gen_fault[0] == 1u && bad_gen_fault[7] == q4k_tp_fault_bad_gen,
              "N05 unexpected generation 0 publishes explicit q4k_tp_fault_bad_gen fault instead of silently skipping");
    }

    // 1b2. A04 + N10 (P0!) Concurrent 2-thread 2PC atomic decision CAS race using ONE shared context struct
    //      (zero UB void* cast!) and running ACTUAL launch_commit_stage_f32 + launch_commit_hc_f32 kernels,
    //      verifying BOTH mutually exclusive outcomes (ABORT-wins with coord pause observed vs COMMIT-wins)
    //      with exact FP32 HC reference AND colliding-slot protection (stride=17, offsets 0 & 16)!
    {
        struct Race2pcCtx {
            std::mutex *              mu;
            std::condition_variable * cv;
            bool *                    paused;
            bool *                    release;
            bool                      follower_wins_abort;
        };

        auto run_2pc_race = [](bool follower_wins_abort) -> bool {
            constexpr int      kNr   = 2;
            constexpr uint32_t kHcE  = 128u;
            constexpr int32_t  kHcC  = 2;
            constexpr uint32_t kN    = 2u * kHcE;
            constexpr float    kEps  = 1e-5f;
            constexpr uint64_t kGen  = 11u;

            std::vector<float> stage[kNr], dst[kNr], hcs[kNr], hcp[kNr], hcw[kNr];
            for (int r = 0; r < kNr; ++r) {
                stage[r].resize(kN);
                for (uint32_t i = 0; i < kN; ++i) stage[r][i] = 1.5f + 0.25f * (float) (i % 7u);
                dst[r].assign(kN, -777.0f);
                hcs[r].assign(2u * (size_t) kHcC * kHcE, 5.0f);
                hcp[r] = { 0.5f, -0.25f, 0.75f, -0.5f };
                hcw[r].assign(kHcE, 1.25f);
            }
            uint64_t coord_votes[q4k_tp_2pc_slots * q4k_tp_max_ranks] = {};
            uint64_t coord_decisions[q4k_tp_2pc_slots]                = {};
            uint64_t coord_acks[q4k_tp_2pc_slots * q4k_tp_max_ranks]  = {};
            uint64_t peer_decisions[kNr][q4k_tp_2pc_slots]            = {};
            uint32_t fault_rec[kNr][q4k_tp_fault_words]               = {};
            uint32_t fault_win[kNr]                                   = {};

            std::mutex              mu;
            std::condition_variable cv;
            bool                    coord_paused_after_yes = false;
            bool                    release_coord          = false;

            maya::tp::Tp2pcHookFn pre_decide_hook = [](int32_t rank, uint64_t, void * ud) {
                auto * c = static_cast<Race2pcCtx *>(ud);
                if (rank == 0 && c->follower_wins_abort) {
                    // Delay coordinator AFTER accepting follower's yes-vote, BEFORE coordinator attempts COMMIT CAS!
                    std::unique_lock<std::mutex> lk(*c->mu);
                    *c->paused = true;
                    c->cv->notify_all();
                    c->cv->wait_for(lk, std::chrono::milliseconds(2000), [&]() { return *c->release; });
                }
            };
            Race2pcCtx hctx{ &mu, &cv, &coord_paused_after_yes, &release_coord, follower_wins_abort };

            auto make_hdr = [&](int r, uint64_t ticks, uint64_t gen,
                                uint64_t * votes, uint64_t * decs, uint64_t * acks,
                                uint64_t (*pdec)[q4k_tp_2pc_slots],
                                uint32_t (*frec)[q4k_tp_fault_words], uint32_t * fwin,
                                maya::tp::Tp2pcHookFn pre_dec, maya::tp::Tp2pcHookFn post_vote, void * ud) {
                q4a_tp_2pc_header h{};
                h.explicit_gen        = gen;
                h.coord_votes         = votes;
                h.coord_decisions     = decs;
                h.coord_acks          = acks;
                h.d_fault             = frec[r];
                h.d_fault_winner      = &fwin[r];
                h.timeout_ticks       = ticks;
                h.algo_id             = q4k_tp_algo_device_sync;
                h.my_rank             = r;
                h.n_ranks             = kNr;
                h.emu_pre_decide_hook = pre_dec;
                h.emu_post_vote_hook  = post_vote;
                h.emu_hook_ud         = ud;
                for (int p = 0; p < kNr; ++p) h.peer_decisions[p] = pdec[p];
                return h;
            };

            // Separate HC 2PC state so BOTH launch_commit_stage_f32 AND launch_commit_hc_f32 run real kernels!
            uint64_t hc_votes[q4k_tp_2pc_slots * q4k_tp_max_ranks] = {};
            uint64_t hc_decs[q4k_tp_2pc_slots]                     = {};
            uint64_t hc_acks[q4k_tp_2pc_slots * q4k_tp_max_ranks]  = {};
            uint64_t hc_pdec[kNr][q4k_tp_2pc_slots]                = {};
            uint32_t hc_frec[kNr][q4k_tp_fault_words]              = {};
            uint32_t hc_fwin[kNr]                                  = {};

            bool coord_paused_hc = false;
            bool release_hc      = false;
            Race2pcCtx hc_ctx{ &mu, &cv, &coord_paused_hc, &release_hc, follower_wins_abort };

            maya::tp::Tp2pcHookFn post_vote_commit_wins = [](int32_t rank, uint64_t gen, void * ud) {
                auto * c = static_cast<Race2pcCtx *>(ud);
                if (rank == 1 && !c->follower_wins_abort) {
                    // Follower voted YES inside real commit kernel -> wake coordinator to win COMMIT CAS!
                    std::unique_lock<std::mutex> lk(*c->mu);
                    *c->paused = true;
                    c->cv->notify_all();
                    c->cv->wait_for(lk, std::chrono::milliseconds(2000), [&]() { return *c->release; });
                }
                (void) gen;
            };

            std::atomic<bool> r0_stage_ok{false}, r1_stage_ok{false};
            std::atomic<bool> r0_hc_ok{false},    r1_hc_ok{false};

            // Step A: Genuine 2-thread concurrent atomic CAS race in q4k_tp_2pc_agree_lane0 (not serialized by
            // q4emu::launch_mutex!), using ONE shared Race2pcCtx struct (zero UB void* cast!).
            auto run_concurrent_agree = [&](uint64_t * votes, uint64_t * decs, uint64_t * acks,
                                            uint64_t (*pdec)[q4k_tp_2pc_slots],
                                            uint32_t (*frec)[q4k_tp_fault_words], uint32_t * fwin,
                                            Race2pcCtx & ctx, std::atomic<bool> & out0, std::atomic<bool> & out1) {
                std::atomic<bool> r0_started{false};
                std::thread t0([&]() {
                    if (!follower_wins_abort) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return *ctx.paused; });
                    } else {
                        r0_started.store(true, std::memory_order_release);
                    }
                    const auto h0 = make_hdr(0, 1000000u, kGen, votes, decs, acks, pdec, frec, fwin,
                                             pre_decide_hook, nullptr, &ctx);
                    out0.store(q4k_tp_2pc_agree_lane0(h0), std::memory_order_release);
                    if (!follower_wins_abort) {
                        std::lock_guard<std::mutex> lk(mu);
                        *ctx.release = true;
                        cv.notify_all();
                    }
                });
                std::thread t1([&]() {
                    if (follower_wins_abort) {
                        while (!r0_started.load(std::memory_order_acquire)) std::this_thread::yield();
                    }
                    const auto h1 = make_hdr(1, follower_wins_abort ? 50000u : 8u, kGen, votes, decs, acks, pdec,
                                             frec, fwin, nullptr,
                                             follower_wins_abort ? static_cast<maya::tp::Tp2pcHookFn>(nullptr)
                                                                 : post_vote_commit_wins,
                                             &ctx);
                    out1.store(q4k_tp_2pc_agree_lane0(h1), std::memory_order_release);
                    if (follower_wins_abort) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return *ctx.paused; });
                        *ctx.release = true;
                        cv.notify_all();
                    }
                });
                t0.join();
                t1.join();
            };

            run_concurrent_agree(coord_votes, coord_decisions, coord_acks, peer_decisions, fault_rec, fault_win,
                                 hctx, r0_stage_ok, r1_stage_ok);
            run_concurrent_agree(hc_votes, hc_decs, hc_acks, hc_pdec, hc_frec, hc_fwin,
                                 hc_ctx, r0_hc_ok, r1_hc_ok);

            // Step B: Execute ACTUAL launch_commit_stage_f32 & launch_commit_hc_f32 kernels on BOTH ranks using
            // the decided atomic state (verifying real kernel publication on COMMIT and untouched buffers on ABORT!).
            for (int r = 0; r < kNr; ++r) {
                q4a_tp_commit_stage_f32 ca{};
                ca.hdr = make_hdr(r, 10000u, kGen, coord_votes, coord_decisions, coord_acks, peer_decisions,
                                  fault_rec, fault_win, nullptr, nullptr, nullptr);
                ca.dst       = dst[r].data();
                ca.stage_src = stage[r].data();
                ca.n         = kN;
                launch_commit_stage_f32(nullptr, ca);

                q4a_tp_commit_hc_f32 ch{};
                ch.hdr = make_hdr(r, 10000u, kGen, hc_votes, hc_decs, hc_acks, hc_pdec, hc_frec, hc_fwin,
                                  nullptr, nullptr, nullptr);
                ch.dst        = dst[r].data();
                ch.stage_src  = stage[r].data();
                ch.hc_streams = hcs[r].data();
                ch.hc_post    = hcp[r].data();
                ch.hc_norm_w  = hcw[r].data();
                ch.hc_tokens  = 2u;
                ch.hc_E       = kHcE;
                ch.hc_count   = kHcC;
                ch.hc_eps     = kEps;
                launch_commit_hc_f32(nullptr, ch);
            }

            if (follower_wins_abort) {
                if (!coord_paused_after_yes || !coord_paused_hc ||
                    r0_stage_ok.load() || r1_stage_ok.load() || r0_hc_ok.load() || r1_hc_ok.load()) {
                    return false;
                }
                for (int r = 0; r < kNr; ++r) {
                    for (float v : dst[r]) if (v != -777.0f) return false;
                    for (float v : hcs[r]) if (v != 5.0f) return false;
                }
                return true;
            }
            if (!r0_stage_ok.load() || !r1_stage_ok.load() || !r0_hc_ok.load() || !r1_hc_ok.load()) return false;
            // Exact FP32 reference check for BOTH dst and HC streams on BOTH ranks!
            for (uint32_t i = 0; i < kN; ++i) {
                if (dst[0][i] != stage[0][i] || dst[1][i] != stage[1][i]) return false;
            }
            for (uint32_t t = 0; t < 2u; ++t) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < kHcE; ++d) {
                    const float v = stage[0][t * kHcE + d];
                    ss += v * v;
                }
                const float r_rms = 1.0f / std::sqrt(ss / (float) kHcE + kEps);
                for (int s = 0; s < kHcC; ++s) {
                    for (uint32_t d = 0; d < kHcE; ++d) {
                        const float ref_v = 5.0f + stage[0][t * kHcE + d] * r_rms * hcw[0][d] *
                                                       hcp[0][t * (uint32_t) kHcC + (uint32_t) s];
                        const size_t idx  = (t * (uint32_t) kHcC + (uint32_t) s) * kHcE + d;
                        if (!std::isfinite(hcs[0][idx]) || std::fabs(hcs[0][idx] - ref_v) > 1e-4f ||
                            std::fabs(hcs[1][idx] - ref_v) > 1e-4f) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        // A04 Colliding-slot test (stride=17, offsets 0 -> gen=1 and 16 -> gen=17, BOTH aliasing slot 1!):
        // Delay rank 1 post-vote on gen=1 -> rank 0 commits gen=1, enters gen=17 and times out cleanly WITHOUT
        // overwriting slot 1 COMMIT(1) -> rank 1 resumes gen=1, sees COMMIT(1), publishes gen=1 & acks -> both abort gen=17!
        auto run_colliding_slot_race = []() -> bool {
            constexpr int      kNr = 2;
            constexpr uint32_t kN  = 64u;
            std::vector<float> s1[kNr], d1[kNr], s17[kNr], d17[kNr];
            for (int r = 0; r < kNr; ++r) {
                s1[r].assign(kN, 42.0f);
                d1[r].assign(kN, -111.0f);
                s17[r].assign(kN, 99.0f);
                d17[r].assign(kN, -222.0f);
            }
            uint64_t votes[q4k_tp_2pc_slots * q4k_tp_max_ranks] = {};
            uint64_t decs[q4k_tp_2pc_slots]                     = {};
            uint64_t acks[q4k_tp_2pc_slots * q4k_tp_max_ranks]  = {};
            uint64_t pdec[kNr][q4k_tp_2pc_slots]                = {};
            uint32_t frec[kNr][q4k_tp_fault_words]              = {};
            uint32_t fwin[kNr]                                  = {};

            std::mutex              mu;
            std::condition_variable cv;
            bool                    r1_paused_gen1  = false;
            bool                    r0_done_gen17   = false;

            struct CollideCtx {
                std::mutex *              mu;
                std::condition_variable * cv;
                bool *                    r1_paused;
                bool *                    r0_done17;
            } cctx{ &mu, &cv, &r1_paused_gen1, &r0_done_gen17 };

            maya::tp::Tp2pcHookFn post_vote_hold_r1 = [](int32_t rank, uint64_t gen, void * ud) {
                auto * c = static_cast<CollideCtx *>(ud);
                if (rank == 1 && gen == 1ull) {
                    std::unique_lock<std::mutex> lk(*c->mu);
                    *c->r1_paused = true;
                    c->cv->notify_all();
                    c->cv->wait_for(lk, std::chrono::milliseconds(2000), [&]() { return *c->r0_done17; });
                }
            };

            auto make_commit = [&](int r, uint64_t gen, uint64_t ticks, float * dst_p, const float * src_p,
                                   maya::tp::Tp2pcHookFn pv) {
                q4a_tp_commit_stage_f32 ca{};
                ca.hdr.explicit_gen       = gen;
                ca.hdr.coord_votes        = votes;
                ca.hdr.coord_decisions    = decs;
                ca.hdr.coord_acks         = acks;
                ca.hdr.d_fault            = frec[r];
                ca.hdr.d_fault_winner     = &fwin[r];
                ca.hdr.timeout_ticks      = ticks;
                ca.hdr.algo_id            = q4k_tp_algo_barrier;
                ca.hdr.my_rank            = r;
                ca.hdr.n_ranks            = kNr;
                ca.hdr.emu_post_vote_hook = pv;
                ca.hdr.emu_hook_ud        = &cctx;
                for (int p = 0; p < kNr; ++p) ca.hdr.peer_decisions[p] = pdec[p];
                ca.dst       = dst_p;
                ca.stage_src = src_p;
                ca.n         = kN;
                return ca;
            };

            uint64_t slot1_after_r0_gen17 = 0ull;
            std::atomic<bool> r0_g1_ok{false}, r0_g17_ok{true}, r1_g1_ok{false}, r1_g17_ok{true};
            std::thread t0([&]() {
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return r1_paused_gen1; });
                }
                // Rank 0 commits gen 1 cleanly while rank 1 is paused post-vote!
                r0_g1_ok.store(q4k_tp_2pc_agree_lane0(make_commit(0, 1ull, 100000u, d1[0].data(), s1[0].data(), nullptr).hdr),
                               std::memory_order_release);
                // Rank 0 immediately enters colliding gen 17 (same slot 1!) BEFORE rank 1 acks gen 1 ->
                // MUST time out without overwriting decs[1] == COMMIT(1)!
                r0_g17_ok.store(q4k_tp_2pc_agree_lane0(make_commit(0, 17ull, 64u, d17[0].data(), s17[0].data(), nullptr).hdr),
                                std::memory_order_release);
                slot1_after_r0_gen17 = q4k_tp_ld_acquire_sys_u64(&decs[1]);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    r0_done_gen17 = true;
                }
                cv.notify_all();
            });
            std::thread t1([&]() {
                // Rank 1 votes YES for gen 1, pauses while rank 0 commits gen 1 & attempts gen 17,
                // then resumes -> MUST STILL observe COMMIT(1) and ack slot 1!
                r1_g1_ok.store(q4k_tp_2pc_agree_lane0(make_commit(1, 1ull, 100000u, d1[1].data(), s1[1].data(),
                                                                  post_vote_hold_r1).hdr),
                               std::memory_order_release);
            });
            t0.join();
            t1.join();

            // Phase 2: While decs[1] still holds COMMIT(1) (before rank 1 enters gen 17), execute ACTUAL
            // launch_commit_stage_f32 kernels for gen 1 on both ranks (temporarily clearing fwin[0] from gen 17)!
            for (int r = 0; r < kNr; ++r) {
                uint32_t saved_fw = fwin[r];
                fwin[r] = 0u;
                launch_commit_stage_f32(nullptr, make_commit(r, 1ull, 1000u, d1[r].data(), s1[r].data(), nullptr));
                fwin[r] = saved_fw;
            }
            // Phase 3: Now rank 1 enters colliding gen 17 (fault already latched on rank 0; rank 0 didn't commit 17)
            // -> BOTH ranks abort gen 17 via real launch_commit_stage_f32 leaving d17 untouched at -222.0f!
            r1_g17_ok.store(q4k_tp_2pc_agree_lane0(make_commit(1, 17ull, 64u, d17[1].data(), s17[1].data(), nullptr).hdr),
                            std::memory_order_release);
            for (int r = 0; r < kNr; ++r) {
                launch_commit_stage_f32(nullptr, make_commit(r, 17ull, 64u, d17[r].data(), s17[r].data(), nullptr));
            }

            if (!r1_paused_gen1 || !r0_g1_ok.load() || !r1_g1_ok.load() || r0_g17_ok.load() || r1_g17_ok.load() ||
                slot1_after_r0_gen17 != q4k_tp_2pc_commit_token(1ull)) {
                return false;
            }
            for (uint32_t i = 0; i < kN; ++i) {
                if (d1[0][i] != 42.0f || d1[1][i] != 42.0f) return false;       // BOTH committed gen 1!
                if (d17[0][i] != -222.0f || d17[1][i] != -222.0f) return false; // BOTH aborted gen 17!
            }
            return (frec[0][0] == 1u);
        };

        const bool abort_wins_ok  = run_2pc_race(/*follower_wins_abort=*/true);
        const bool commit_wins_ok = run_2pc_race(/*follower_wins_abort=*/false);
        const bool collide_ok     = run_colliding_slot_race();
        check(abort_wins_ok && commit_wins_ok && collide_ok,
              "A04/N10 real 2PC commit kernels (single struct, exact HC ref) + colliding slot (gen 1 vs 17) preserve committed slot");
    }

    // 1c. A04/N10: Single-block & multi-block HC rollback on fault + full FP32 reference HC output verification!
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
        q4g_peer_invalidate_all();
        constexpr int      kNr   = 4;
        constexpr uint32_t kHcE  = 128u;
        constexpr int32_t  kHcC  = 2;
        constexpr float    kEps  = 1e-5f;
        maya::tp::TpA2aCommunicator comm({ 0, 1, 2, 3 }, 16384u, maya::tp::AllReduceMode::Auto);
        comm.set_sync_timeout_ticks(32u);
        comm.test_enable_device_sync_emu();

        std::vector<float *> d_in(kNr), d_out(kNr), d_hcs(kNr), d_hcp(kNr), d_hcw(kNr);
        for (int r = 0; r < kNr; ++r) {
            d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, 2u * kHcE * sizeof(float)));
            d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 2u * kHcE * sizeof(float)));
            d_hcs[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 2u * (size_t) kHcC * kHcE * sizeof(float)));
            d_hcp[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 2u * (size_t) kHcC * sizeof(float)));
            d_hcw[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kHcE * sizeof(float)));
        }

        auto reset_hc_bufs = [&](uint32_t tokens) {
            for (int r = 0; r < kNr; ++r) {
                std::vector<float> vi((size_t) tokens * kHcE);
                for (size_t i = 0; i < vi.size(); ++i) {
                    vi[i] = 0.5f * (float) (r + 1) + (float) (i % 7u) * 0.125f;
                }
                std::vector<float> vo((size_t) tokens * kHcE, -444.0f);
                std::vector<float> vs((size_t) tokens * (size_t) kHcC * kHcE, 3.0f);
                std::vector<float> vp((size_t) tokens * (size_t) kHcC);
                for (uint32_t t = 0; t < tokens; ++t) {
                    vp[(size_t) t * (size_t) kHcC + 0u] = 0.25f + 0.1f * (float) t;
                    vp[(size_t) t * (size_t) kHcC + 1u] = -0.5f - 0.1f * (float) t;
                }
                std::vector<float> vw(kHcE);
                for (uint32_t d = 0; d < kHcE; ++d) vw[d] = 1.0f + 0.01f * (float) (d & 7u);
                maya::tp::tp_copy_h2d(r, d_in[r], vi.data(), vi.size() * sizeof(float));
                maya::tp::tp_copy_h2d(r, d_out[r], vo.data(), vo.size() * sizeof(float));
                maya::tp::tp_copy_h2d(r, d_hcs[r], vs.data(), vs.size() * sizeof(float));
                maya::tp::tp_copy_h2d(r, d_hcp[r], vp.data(), vp.size() * sizeof(float));
                maya::tp::tp_copy_h2d(r, d_hcw[r], vw.data(), vw.size() * sizeof(float));
            }
        };

        // (i) Single-block HC (T=1): Phase 1 flags OK, 2PC votes missing -> hc_streams & out 100% untouched!
        reset_hc_bufs(1u);
        comm.set_test_emu_single_rank_launch(true);
        comm.test_preseed_sync_flags_emu(100u);
        comm.test_preseed_sync_commit_emu(1u, false, false);
        comm.all_reduce_rank_hc_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], kHcE,
                                          d_hcs[0], d_hcp[0], d_hcw[0], kHcE, kHcC, kEps);
        std::vector<float> chk_s1((size_t) kHcC * kHcE), chk_o1(kHcE);
        maya::tp::tp_copy_d2h(0, chk_s1.data(), d_hcs[0], chk_s1.size() * sizeof(float));
        maya::tp::tp_copy_d2h(0, chk_o1.data(), d_out[0], chk_o1.size() * sizeof(float));
        bool hc1_rollback_ok = true;
        for (float v : chk_s1) if (v != 3.0f) hc1_rollback_ok = false;
        for (float v : chk_o1) if (v != -444.0f) hc1_rollback_ok = false;

        // (ii) Multi-block HC (T=2): block 0 OK, block 1 times out -> BOTH tokens' hc_streams 100% untouched!
        comm.clear_fault_and_reset();
        reset_hc_bufs(2u);
        comm.test_preseed_sync_flags_emu(100u, /*skip_block=*/1);
        comm.all_reduce_rank_hc_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 2u * kHcE,
                                          d_hcs[0], d_hcp[0], d_hcw[0], kHcE, kHcC, kEps);
        std::vector<float> chk_s2(2u * (size_t) kHcC * kHcE);
        maya::tp::tp_copy_d2h(0, chk_s2.data(), d_hcs[0], chk_s2.size() * sizeof(float));
        bool hc2_rollback_ok = true;
        for (float v : chk_s2) if (v != 3.0f) hc2_rollback_ok = false;

        // (iii) Multi-block HC (T=2) POSITIVE 2PC commit: run all 4 ranks -> verify Rank 3's hc_streams
        //       against full FP32 RMSNorm + post-scale scatter reference!
        comm.clear_fault_and_reset();
        comm.set_test_emu_single_rank_launch(false);
        reset_hc_bufs(2u);
        comm.test_preseed_sync_flags_emu(100u);
        comm.test_preseed_sync_commit_emu(1u, true, true);
        {
            const uint64_t gg = comm.begin_rank_group(false);
            for (int r = 0; r < kNr; ++r) {
                comm.all_reduce_rank_hc_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], 2u * kHcE,
                                                  d_hcs[r], d_hcp[r], d_hcw[r], kHcE, kHcC, kEps, gg);
            }
            comm.end_rank_group(gg);
        }
        comm.flush_rank_accounting(false, 0u, 0u);
        std::vector<float> got_s2(2u * (size_t) kHcC * kHcE);
        maya::tp::tp_copy_d2h(3, got_s2.data(), d_hcs[3], got_s2.size() * sizeof(float));
        bool hc_ref_ok = true;
        for (uint32_t t = 0; t < 2u; ++t) {
            std::vector<float> y_sum(kHcE, 0.0f);
            float ss = 0.0f;
            for (uint32_t d = 0; d < kHcE; ++d) {
                const size_t idx = (size_t) t * kHcE + d;
                float acc = 0.0f;
                for (int r = 0; r < kNr; ++r) {
                    const float raw = 0.5f * (float) (r + 1) + (float) (idx % 7u) * 0.125f;
                    acc += q4::bf16_to_fp32(q4::fp32_to_bf16(raw));
                }
                y_sum[d] = acc;
                ss += acc * acc;
            }
            const float r_rms = 1.0f / std::sqrt(ss / (float) kHcE + kEps);
            const float p_tok[2] = { 0.25f + 0.1f * (float) t, -0.5f - 0.1f * (float) t };
            for (int s = 0; s < kHcC; ++s) {
                for (uint32_t d = 0; d < kHcE; ++d) {
                    const float nw = 1.0f + 0.01f * (float) (d & 7u);
                    const float ref_v = 3.0f + (y_sum[d] * r_rms * nw) * p_tok[s];
                    const float got_v = got_s2[((size_t) t * (size_t) kHcC + (size_t) s) * kHcE + d];
                    if (!std::isfinite(got_v) || std::fabs(got_v - ref_v) > 2e-2f) hc_ref_ok = false;
                }
            }
        }
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
            maya::tp::tp_dev_free(r, d_hcs[r]);
            maya::tp::tp_dev_free(r, d_hcp[r]);
            maya::tp::tp_dev_free(r, d_hcw[r]);
        }
        check(hc1_rollback_ok && hc2_rollback_ok && hc_ref_ok,
              "A04/N10 single & multi-block HC rollback leaves hc_streams untouched and positive commit matches FP32 ref");
    }

    // 2. A04: Live TpA2aCommunicator automatic fault polling & commit refusal in flush_rank_accounting() AND
    //    sync_all() as FIRST fault observer (caller never invokes check_fault() manually).
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
        q4g_peer_invalidate_all();
        constexpr int    kNr = 4;
        constexpr size_t kN  = 8192u;
        maya::tp::TpA2aCommunicator comm({ 0, 1, 2, 3 }, 16384u, maya::tp::AllReduceMode::Auto);
        comm.set_sync_timeout_ticks(32u);
        comm.test_enable_device_sync_emu();

        std::vector<float *> d_in(kNr), d_out(kNr);
        for (int r = 0; r < kNr; ++r) {
            d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kN * sizeof(float)));
            d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kN * sizeof(float)));
            std::vector<float> tmp(kN, 2.0f + (float) r);
            std::vector<float> sent(kN, -333.0f);
            maya::tp::tp_copy_h2d(r, d_in[r], tmp.data(), kN * sizeof(float));
            maya::tp::tp_copy_h2d(r, d_out[r], sent.data(), kN * sizeof(float));
        }

        // Pre-seed block 0 flags only (skip_block = 1) so block 1 times out on rank 0.
        comm.set_test_emu_single_rank_launch(true);
        comm.test_preseed_sync_flags_emu(100u, /*skip_block=*/1);
        comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], kN);

        // Verify rank 0's d_out is STILL -333.0f across ALL 8192 elements (even block 0!).
        std::vector<float> r0_out(kN);
        maya::tp::tp_copy_d2h(0, r0_out.data(), d_out[0], kN * sizeof(float));
        bool dst_clean = true;
        for (float v : r0_out) {
            if (v != -333.0f) {
                dst_clean = false;
                break;
            }
        }

        // flush_rank_accounting() MUST detect fault automatically, quarantine, refuse to credit calls, and throw!
        const auto stats_before = comm.stats_snapshot();
        bool flush_threw = false;
        try {
            comm.flush_rank_accounting(false, 0u, 0u);
        } catch (const std::runtime_error &) {
            flush_threw = true;
        }
        const auto stats_after = comm.stats_snapshot();

        // Separate fresh communicator where sync_all() is the VERY FIRST fault observer (never flush/check_fault)!
        maya::tp::TpA2aCommunicator comm_sync_first({ 0, 1, 2, 3 }, 16384u, maya::tp::AllReduceMode::Auto);
        comm_sync_first.set_sync_timeout_ticks(32u);
        comm_sync_first.test_enable_device_sync_emu();
        comm_sync_first.set_test_emu_single_rank_launch(true);
        comm_sync_first.test_preseed_sync_flags_emu(100u, /*skip_block=*/1);
        comm_sync_first.all_reduce_rank_on_stream(0, comm_sync_first.stream_handle(0), d_in[0], d_out[0], kN);
        bool sync_first_threw = false;
        try {
            comm_sync_first.sync_all();
        } catch (const std::runtime_error &) {
            sync_first_threw = true;
        }

        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(dst_clean && flush_threw && comm.is_quarantined() &&
                  stats_after.calls == stats_before.calls && stats_after.wire_bytes == stats_before.wire_bytes &&
                  sync_first_threw && comm_sync_first.is_quarantined() && comm_sync_first.stats().calls == 0u,
              "A04/N10 flush_rank_accounting() and sync_all()-as-first-observer auto-detect timeout, quarantine, refuse credit");
    }
}

void test_a06_a07_b07_b11_c02_collectives_and_accounting() {
    ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
    ScopedEnv env_rs("MAYA_TP_P2P_RS_AG", "on");
    q4g_peer_invalidate_all();

    constexpr int    kNr   = 4;
    constexpr size_t kMaxF = 32768u;
    std::vector<int> devs  = { 0, 1, 2, 3 };
    std::vector<float *>       d_in(kNr), d_out(kNr), d_res(kNr);
    std::vector<const float *> c_in(kNr), c_res(kNr);
    for (int r = 0; r < kNr; ++r) {
        d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kMaxF * sizeof(float)));
        d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kMaxF * sizeof(float)));
        d_res[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kMaxF * sizeof(float)));
        c_in[r]  = d_in[r];
        c_res[r] = d_res[r];
    }

    auto set_distinct = [&](float base, float res_val) {
        for (int r = 0; r < kNr; ++r) {
            std::vector<float> tmp(kMaxF, base + (float) (r + 1) * 0.5f);
            std::vector<float> rv(kMaxF, res_val);
            maya::tp::tp_copy_h2d(r, d_in[r], tmp.data(), kMaxF * sizeof(float));
            maya::tp::tp_copy_h2d(r, d_res[r], rv.data(), kMaxF * sizeof(float));
        }
    };

    // 1. A06: Alternating widths 8192 -> 4096 -> 6144 + misaligned 4097 + unaligned HC auxiliary pointers.
    {
        maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        set_distinct(1.0f, 0.25f);

        const size_t widths[] = { 8192u, 4096u, 6144u, 4097u };
        bool seq_unified_ok = true;
        for (size_t wi = 0; wi < 4u; ++wi) {
            const size_t W = widths[wi];
            const uint64_t step_gen = (uint64_t) (wi + 1u);
            comm.test_preseed_sync_flags_emu(1000u);
            comm.test_preseed_sync_commit_emu(step_gen, true, true);
            const uint64_t gg = comm.begin_rank_group(false);
            for (int r = 0; r < kNr; ++r) {
                comm.all_reduce_rank_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], W, d_res[r], gg);
            }
            comm.end_rank_group(gg);
            comm.flush_rank_accounting(false, 0u, 0u);
            for (int r = 0; r < kNr; ++r) {
                if (comm.test_read_sync_seq_emu(r) != step_gen) {
                    seq_unified_ok = false;
                }
            }
        }
        // N10: Unaligned HC auxiliary buffers (d_hc_s + 1, d_hc_w + 1) across ALL 4 ranks with guard sentinels
        //      and exact FP32 RMSNorm+scatter reference check (NOT just finiteness on unchanged data!).
        comm.test_preseed_sync_flags_emu(1000u);
        comm.test_preseed_sync_commit_emu(5u, true, true);
        std::vector<float *> d_hc_s(kNr), d_hc_p(kNr), d_hc_w(kNr);
        for (int r = 0; r < kNr; ++r) {
            d_hc_s[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 260u * sizeof(float)));
            d_hc_p[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 4u * sizeof(float)));
            d_hc_w[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 132u * sizeof(float)));
            std::vector<float> sbuf(260u, 1.0f);
            sbuf[0]   = -888.0f;  // pre-guard sentinel
            sbuf[257] = -888.0f;  // post-guard sentinel
            std::vector<float> pbuf = { 0.5f, -0.25f, 0.0f, 0.0f };
            std::vector<float> wbuf(132u, 1.25f);
            wbuf[0] = -777.0f;
            maya::tp::tp_copy_h2d(r, d_hc_s[r], sbuf.data(), sbuf.size() * sizeof(float));
            maya::tp::tp_copy_h2d(r, d_hc_p[r], pbuf.data(), pbuf.size() * sizeof(float));
            maya::tp::tp_copy_h2d(r, d_hc_w[r], wbuf.data(), wbuf.size() * sizeof(float));
        }
        {
            const uint64_t gg = comm.begin_rank_group(false);
            for (int r = 0; r < kNr; ++r) {
                comm.all_reduce_rank_hc_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], 128u, d_hc_s[r] + 1,
                                                  d_hc_p[r], d_hc_w[r] + 1, 128u, 2, 1e-5f, gg);
            }
            comm.end_rank_group(gg);
        }
        comm.flush_rank_accounting(false, 0u, 0u);
        // Expected sum across 4 ranks: 4*1.0 + (0.5+1.0+1.5+2.0) = 9.0f constant across all 128 dims!
        // RMSNorm(9.0f) = 9.0 / sqrt(81.0 + 1e-5) ~= 1.0f; * w(1.25) * post(0.5 / -0.25) => +0.625f / -0.3125f!
        const float exp_s0 = 1.0f + (9.0f / std::sqrt(81.0f + 1e-5f)) * 1.25f * 0.5f;
        const float exp_s1 = 1.0f + (9.0f / std::sqrt(81.0f + 1e-5f)) * 1.25f * (-0.25f);
        bool hc_exact = true;
        std::vector<float> hc_back(260u);
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_copy_d2h(r, hc_back.data(), d_hc_s[r], 260u * sizeof(float));
            if (hc_back[0] != -888.0f || hc_back[257] != -888.0f) hc_exact = false;
            for (int d = 0; d < 128; ++d) {
                if (!std::isfinite(hc_back[1 + d]) || std::fabs(hc_back[1 + d] - exp_s0) > 2e-2f ||
                    !std::isfinite(hc_back[1 + 128 + d]) || std::fabs(hc_back[1 + 128 + d] - exp_s1) > 2e-2f) {
                    hc_exact = false;
                    break;
                }
            }
            maya::tp::tp_dev_free(r, d_hc_s[r]);
            maya::tp::tp_dev_free(r, d_hc_p[r]);
            maya::tp::tp_dev_free(r, d_hc_w[r]);
        }
        check(seq_unified_ok && hc_exact,
              "A06/N10 alternating widths keep unified gen; unaligned HC + guards match exact FP32 RMSNorm delta on all ranks");
    }

    // 2. A06 + B11 + A05 + B05: Mixed-alignment 2-island hier (checking BOTH aligned r2 AND unaligned r3 + guards!),
    //    preflight-before-launch mismatch tests (width, kind, HC norm presence, HC eps -> ZERO launches & ZERO seq bumps!),
    //    active group lease rejection, default-stream switch fence, and external stream retirement on flush!
    {
        maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        comm.set_test_force_hier_islands({ 0, 0, 1, 1 });
        comm.test_enable_device_sync_emu();
        set_distinct(2.0f, 0.0f);

        constexpr size_t kN = 1024u;
        // Put guard sentinels around Rank 3's unaligned output d_out[3] + 1!
        {
            std::vector<float> r3_init(kN + 4u, -999.0f);
            maya::tp::tp_copy_h2d(3, d_out[3], r3_init.data(), (kN + 4u) * sizeof(float));
        }
        // Pass 1 (gen=1, bank=1): leaves 1 & 3 push to leaders 0 & 2; leader 2 computes exact 4-rank sum (13.0f)
        // and broadcasts to leaf 3's bank-1 slot; Pass 2 (gen=2, bank=0) advances; Pass 3 (gen=3, bank=1) reads
        // bank-1 broadcast on unaligned leaf 3 so BOTH aligned leader 2 AND unaligned leaf 3 (+guards!) equal 13.0f!
        for (uint64_t pass = 1u; pass <= 3u; ++pass) {
            comm.test_preseed_sync_flags_emu(1000u);
            comm.test_preseed_sync_commit_emu(pass, true, true);
            const uint64_t gg = comm.begin_rank_group(false);
            const int order[4] = { 1, 3, 0, 2 };
            for (int idx = 0; idx < 4; ++idx) {
                const int r = order[idx];
                const float * rin = (r == 3) ? (d_in[r] + 1) : d_in[r];
                float *       rou = (r == 3) ? (d_out[r] + 1) : d_out[r];
                comm.all_reduce_rank_on_stream(r, comm.stream_handle(r), rin, rou, kN, nullptr, gg);
            }
            comm.end_rank_group(gg);
            comm.flush_rank_accounting(false, 0u, 0u);
        }
        const auto lc_hier  = comm.last_call();
        const auto st_hier  = comm.stats_snapshot();
        // Verify BOTH aligned leader 2 AND unaligned leaf 3 (plus guard sentinels at [0] and [1+kN]!).
        std::vector<float> r2_out(kN), r3_out(kN + 4u);
        maya::tp::tp_copy_d2h(2, r2_out.data(), d_out[2], kN * sizeof(float));
        maya::tp::tp_copy_d2h(3, r3_out.data(), d_out[3], (kN + 4u) * sizeof(float));
        bool hier_vals_ok = (r3_out[0] == -999.0f && r3_out[1u + kN] == -999.0f);
        for (size_t i = 0; i < kN && hier_vals_ok; ++i) {
            if (!std::isfinite(r2_out[i]) || std::fabs(r2_out[i] - 13.0f) > 0.1f ||
                !std::isfinite(r3_out[1u + i]) || std::fabs(r3_out[1u + i] - 13.0f) > 0.1f) {
                hier_vals_ok = false;
            }
        }
        const uint64_t expect_hier_bytes = (uint64_t) (2 * kNr - 2) * (uint64_t) kN * sizeof(uint16_t);

        // A06 (P0!): Preflight descriptor mismatch on final rank (width, kind, HC norm presence, HC eps)
        // in BOTH staged group AND concurrent 4-thread rendezvous -> ZERO launches & ZERO sequence bumps!
        std::vector<float *> d_hs(kNr), d_hp(kNr), d_hw(kNr);
        for (int r = 0; r < kNr; ++r) {
            d_hs[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 256u * sizeof(float)));
            d_hp[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 4u * sizeof(float)));
            d_hw[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 128u * sizeof(float)));
        }
        auto check_a06_zero_launch = [&](const char *, auto submit_fn) -> bool {
            const uint64_t l0 = comm.gpu_launch_count();
            uint64_t seq0[kNr];
            for (int r = 0; r < kNr; ++r) seq0[r] = comm.test_read_sync_seq_emu(r);
            std::atomic<int> threw_cnt{0};
            // Run concurrently across all 4 rank threads (exercises preflight_rendezvous!).
            std::vector<std::thread> ths;
            for (int r = 0; r < kNr; ++r) {
                ths.emplace_back([&, r]() {
                    try {
                        submit_fn(r);
                    } catch (const std::invalid_argument &) {
                        threw_cnt.fetch_add(1, std::memory_order_relaxed);
                    }
                });
            }
            for (auto & th : ths) th.join();
            const uint64_t l1 = comm.gpu_launch_count();
            bool seq_unchanged = true;
            for (int r = 0; r < kNr; ++r) {
                if (comm.test_read_sync_seq_emu(r) != seq0[r]) seq_unchanged = false;
            }
            return threw_cnt.load() == kNr && l1 == l0 && seq_unchanged && !comm.is_quarantined();
        };
        const bool a06_width_ok = check_a06_zero_launch("width", [&](int r) {
            comm.all_reduce_rank_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], (r == 3) ? (kN * 2u) : kN);
        });
        const bool a06_kind_ok = check_a06_zero_launch("kind", [&](int r) {
            if (r == 3) {
                comm.all_reduce_rank_hc_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], 128u,
                                                  d_hs[r], d_hp[r], d_hw[r], 128u, 2, 1e-5f);
            } else {
                comm.all_reduce_rank_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], 128u);
            }
        });
        const bool a06_norm_ok = check_a06_zero_launch("hc_norm", [&](int r) {
            comm.all_reduce_rank_hc_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], 128u, d_hs[r], d_hp[r],
                                              (r == 3) ? nullptr : d_hw[r], 128u, 2, 1e-5f);
        });
        const bool a06_eps_ok = check_a06_zero_launch("hc_eps", [&](int r) {
            comm.all_reduce_rank_hc_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], 128u, d_hs[r], d_hp[r],
                                              d_hw[r], 128u, 2, (r == 3) ? 1e-3f : 1e-5f);
        });
        // Also verify staged group rejects final-rank mismatch with ZERO launches!
        bool a06_staged_ok = false;
        {
            const uint64_t l0 = comm.gpu_launch_count();
            const uint64_t gg = comm.begin_rank_group(false);
            comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], kN, nullptr, gg);
            comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], kN, nullptr, gg);
            comm.all_reduce_rank_on_stream(2, comm.stream_handle(2), d_in[2], d_out[2], kN, nullptr, gg);
            bool staged_threw = false;
            try {
                comm.all_reduce_rank_on_stream(3, comm.stream_handle(3), d_in[3], d_out[3], kN * 2u, nullptr, gg);
            } catch (const std::invalid_argument &) {
                staged_threw = true;
            }
            comm.end_rank_group(gg);
            a06_staged_ok = staged_threw && (comm.gpu_launch_count() == l0) && !comm.is_quarantined();
        }
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_dev_free(r, d_hs[r]);
            maya::tp::tp_dev_free(r, d_hp[r]);
            maya::tp::tp_dev_free(r, d_hw[r]);
        }
        check(a06_width_ok && a06_kind_ok && a06_norm_ok && a06_eps_ok && a06_staged_ok,
              "A06 final-rank width/kind/HC-norm/HC-eps mismatch (concurrent & staged) emits 0 launches & 0 seq bumps");

        // B05: Active rank group lease rejects interposed discard/reset/reset_stats/sync/flush and stale group_gen!
        {
            const uint64_t gg = comm.begin_rank_group(false);
            bool r_disc = false, r_clr = false, r_rst = false, r_sync = false, r_fl = false, r_badg = false;
            try { comm.discard_rank_accounting(); } catch (const std::runtime_error &) { r_disc = true; }
            try { comm.clear_fault_and_reset(); } catch (const std::runtime_error &) { r_clr = true; }
            try { comm.reset_stats(); } catch (const std::runtime_error &) { r_rst = true; }
            try { comm.sync_all(); } catch (const std::runtime_error &) { r_sync = true; }
            try { comm.flush_rank_accounting(false, 0u, 0u); } catch (const std::runtime_error &) { r_fl = true; }
            try { comm.end_rank_group(gg + 99u); } catch (const std::invalid_argument &) { r_badg = true; }
            comm.end_rank_group(gg);
            check(r_disc && r_clr && r_rst && r_sync && r_fl && r_badg,
                  "B05 active rank group lease rejects interposed discard/reset/sync/flush and mismatched group_gen");
        }

        // A05 + B05: Track 3 distinct external streams BEFORE flush (count == 3), retire completed handles AFTER flush
        // (count == 0!), AND verify default stream (nullptr) presence tracking fires stream-switch fence!
        q4g_stream_t ext_s1 = nullptr, ext_s2 = nullptr, ext_s3 = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ext_s1, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ext_s2, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ext_s3, Q4G(StreamNonBlocking)));
        auto run_ext_step = [&](uint64_t step_g, q4g_stream_t r0_stream) {
            comm.test_preseed_sync_flags_emu(1000u);
            comm.test_preseed_sync_commit_emu(step_g, true, true);
            const uint64_t gg = comm.begin_rank_group(false);
            comm.all_reduce_rank_on_stream(0, r0_stream, d_in[0], d_out[0], kN, nullptr, gg);
            for (int r = 1; r < kNr; ++r) {
                comm.all_reduce_rank_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], kN, nullptr, gg);
            }
            comm.end_rank_group(gg);
        };
        comm.clear_fault_and_reset();
        // Default stream (nullptr) -> ext_s1 MUST count as a real stream switch (has_last_rank_stream presence bit)!
        const uint64_t sw0 = comm.rank_stream_switch_count();
        run_ext_step(1u, nullptr);
        run_ext_step(2u, ext_s1);
        const uint64_t sw1 = comm.rank_stream_switch_count();
        run_ext_step(3u, ext_s2);
        run_ext_step(4u, ext_s3);
        const size_t tracked_before_flush = comm.tracked_stream_count(0);  // default + ext_s1 + ext_s2 + ext_s3 => 4!
        comm.flush_rank_accounting(false, 0u, 0u);
        const size_t tracked_after_flush  = comm.tracked_stream_count(0);  // B05: retired on flush => 0!
        comm.sync_all();
        (void) Q4G(StreamDestroy)(ext_s1);
        (void) Q4G(StreamDestroy)(ext_s2);
        (void) Q4G(StreamDestroy)(ext_s3);

        // Incomplete contributor set: only ranks 0, 1, 2 submit (single-rank mode for test) -> throws, quarantines,
        // and clear_fault_and_reset() repairs sequences across ALL 4 ranks cleanly!
        const auto st_before_inc = comm.stats_snapshot();
        comm.set_test_emu_single_rank_launch(true);
        comm.test_preseed_sync_flags_emu(1000u);
        comm.test_preseed_sync_commit_emu(5u, true, true);
        for (int r = 0; r < kNr - 1; ++r) {
            comm.all_reduce_rank_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], kN);
        }
        comm.set_test_emu_single_rank_launch(false);
        bool incomplete_threw = false;
        try {
            comm.flush_rank_accounting(false, 0u, 0u);
        } catch (const std::runtime_error &) {
            incomplete_threw = true;
        }
        const bool quar_on_inc = comm.is_quarantined();
        const auto st_after_inc = comm.stats_snapshot();
        comm.clear_fault_and_reset();
        const bool seqs_repaired =
            (comm.test_read_sync_seq_emu(0) == 0u && comm.test_read_sync_seq_emu(3) == 0u && !comm.is_quarantined());

        // Preflight error (n_floats > max_floats) must clear stale last_call!
        bool preflight_threw = false;
        try {
            comm.all_reduce(c_in, d_out, kMaxF + 16u);
        } catch (const std::invalid_argument &) {
            preflight_threw = true;
        }
        const auto lc_after_err = comm.last_call();

        check(lc_hier.algo == maya::tp::ExecutedAlgo::P2pDeviceSyncHier && hier_vals_ok &&
                  lc_hier.peer_wire_bytes == expect_hier_bytes && st_hier.peer_wire_bytes == 3u * expect_hier_bytes &&
                  sw1 > sw0 && tracked_before_flush == 4u && tracked_after_flush == 0u && incomplete_threw &&
                  quar_on_inc && st_after_inc.calls == st_before_inc.calls && seqs_repaired && preflight_threw &&
                  lc_after_err.algo == maya::tp::ExecutedAlgo::None,
              "A05/A06/B05/B11 mixed-align hier r2&r3+guards exact, default-stream switch fenced, 4 ext streams retired on flush");
    }

    // 2b. N02 + N05: Graph barrier fast-path alignment safety (unaligned FP32 + guard sentinels across ALL 4 ranks
    //     at n=8, 2048, 4096), sparse offsets (0, 2) with DIFFERENT setter stream vs consumer stream (incl. default
    //     stream nullptr!), overlapping step rejection, and stride=0 / duplicate / OOB seq_off rejection!
    {
        maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        comm.test_enable_graph_barrier_emu();
        std::vector<void *> st(kNr), setter_st(kNr);
        for (int r = 0; r < kNr; ++r) {
            st[r] = comm.stream_handle(r);
            Q4G_CHECK(Q4G(SetDevice)(r));
            q4g_stream_t ss = nullptr;
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ss, Q4G(StreamNonBlocking)));
            setter_st[r] = ss;
        }

        bool zero_stride_rejected = false;
        try {
            comm.graph_barrier_begin_step(setter_st, 0u);
        } catch (const std::invalid_argument &) {
            zero_stride_rejected = true;
        }

        const size_t bar_sizes[3] = { 8u, 2048u, 4096u };
        bool unaligned_bar_ok = true;
        bool overlap_rejected = false;
        uint32_t expected_seq = 1u;
        const uint64_t sw_before_bar = comm.rank_stream_switch_count();
        for (int si = 0; si < 3; ++si) {
            const size_t bn = bar_sizes[si];
            const float base = 1.0f + (float) si * 2.0f;
            const float rval = 0.25f + (float) si * 0.5f;
            set_distinct(base, rval);
            for (int r = 0; r < kNr; ++r) {
                std::vector<float> guard(bn + 4u, -654.0f);
                maya::tp::tp_copy_h2d(r, d_out[r], guard.data(), (bn + 4u) * sizeof(float));
            }
            // Use DIFFERENT setter stream (setter_st, and default stream nullptr on si==2!) vs consumer stream st!
            // Stride = 8: sparse offsets 0 (slot 1), 2 (slot 3), and 4 (slot 1 again - now all 4 peers' pushed BF16
            // payloads are resident in slot 1 so ALL 4 ranks compute exact 4-rank sum exp_v in synchronous EMU!).
            std::vector<void *> cur_setter = setter_st;
            if (si == 2) cur_setter[0] = nullptr;
            comm.graph_barrier_begin_step(cur_setter, 8u);
            if (si == 0) {
                // N05: Overlapping graph_barrier_begin_step while step is open MUST throw!
                try {
                    comm.graph_barrier_begin_step(cur_setter, 8u);
                } catch (const std::runtime_error &) {
                    overlap_rejected = true;
                }
            }
            for (uint32_t off : { 0u, 2u, 4u }) {
                comm.test_preseed_bar_flags_emu(expected_seq + off);
                comm.test_preseed_bar_commit_emu(expected_seq + off, true, true);
                const uint64_t gg = comm.begin_rank_group(false);
                for (int r = 0; r < kNr; ++r) {
                    comm.graph_barrier_all_reduce_rank(r, st[r], d_in[r] + 1, d_out[r] + 1, bn, off, d_res[r] + 1, gg);
                }
                comm.end_rank_group(gg);
            }
            // N10: Check EVERY element AND guard sentinels on ALL 4 ranks (not just rank 3)!
            const float exp_v = 4.0f * base + 5.0f + rval;
            for (int r = 0; r < kNr; ++r) {
                std::vector<float> r_bar(bn + 4u);
                maya::tp::tp_copy_d2h(r, r_bar.data(), d_out[r], (bn + 4u) * sizeof(float));
                if (r_bar[0] != -654.0f || r_bar[1u + bn] != -654.0f) unaligned_bar_ok = false;
                for (size_t i = 0; i < bn && unaligned_bar_ok; ++i) {
                    if (!std::isfinite(r_bar[1u + i]) || std::fabs(r_bar[1u + i] - exp_v) > 0.15f) {
                        unaligned_bar_ok = false;
                    }
                }
            }
            if (si == 0) {
                bool dup_rejected = false, oob_rejected = false;
                const uint64_t gg_err = comm.begin_rank_group(false);
                try {
                    comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0] + 1, d_out[0] + 1, bn, 4u, d_res[0] + 1, gg_err);
                } catch (const std::invalid_argument &) {
                    dup_rejected = true;
                }
                try {
                    comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0] + 1, d_out[0] + 1, bn, 8u, d_res[0] + 1, gg_err);
                } catch (const std::invalid_argument &) {
                    oob_rejected = true;
                }
                comm.end_rank_group(gg_err);
                if (!dup_rejected || !oob_rejected) unaligned_bar_ok = false;
            }
            comm.flush_rank_accounting(false, 0u, 0u);
            expected_seq += 8u;
        }
        const uint64_t sw_after_bar = comm.rank_stream_switch_count();
        for (int r = 0; r < kNr; ++r) {
            (void) Q4G(SetDevice)(r);
            (void) Q4G(StreamDestroy)(reinterpret_cast<q4g_stream_t>(setter_st[r]));
        }
        check(zero_stride_rejected && overlap_rejected && unaligned_bar_ok && (sw_after_bar > sw_before_bar + 4u),
              "N02/N05 sparse offsets (0,2), distinct/default setter->consumer fence, overlap rejection, all-4-rank guards exact");
    }

    // 2b2. R33 + B11 (P1!): Cold first graph capture (BEFORE any graph_barrier_begin_step, eager fallback = FAIL!)
    //      + Replay 1 + duplicate replay rejection + invented totals rejection + Replay 2 + post-reset cold capture!
    {
        maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        comm.test_enable_graph_barrier_emu();
        std::vector<void *> st(kNr);
        for (int r = 0; r < kNr; ++r) st[r] = comm.stream_handle(r);
        constexpr size_t kCapN = 1024u;
        const uint64_t exact_wb = 2ull * (uint64_t) kNr * (uint64_t) (kNr - 1) * (uint64_t) kCapN * sizeof(uint16_t);

        auto run_cold_capture_and_replays = [&](int n_replays, bool test_b11_rejects) -> bool {
            // Cold capture on fresh / freshly reset communicator (NO begin_step beforehand!).
            std::vector<q4g_graph_t>      graphs(kNr, nullptr);
            std::vector<q4g_graph_exec_t> execs(kNr, nullptr);
            for (int r = 0; r < kNr; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[r]), Q4G(StreamCaptureModeRelaxed)));
            }
            // Submit 2 barrier AR ops per rank during cold capture (offsets 0, 1).
            for (int r = 0; r < kNr; ++r) {
                comm.graph_barrier_all_reduce_rank(r, st[r], d_in[r], d_out[r], kCapN, 0u, nullptr);
                comm.graph_barrier_all_reduce_rank(r, st[r], d_in[r], d_out[r], kCapN, 1u, nullptr);
            }
            for (int r = 0; r < kNr; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[r]), &graphs[r]));
                Q4G_CHECK(Q4G(GraphInstantiate)(&execs[r], graphs[r], nullptr, nullptr, 0));
            }
            const auto st_pre_freeze = comm.stats_snapshot();
            uint64_t   plan_id       = 0u;
            std::vector<uint64_t> exec_uids(kNr, 0u);
            for (int r = 0; r < kNr; ++r) {
                exec_uids[r] = reinterpret_cast<uintptr_t>(execs[r]) + (uint64_t) (r + 1);
                uint64_t pid = 0u;
                const auto bst = comm.bind_captured_plan_exec(r, r, exec_uids[r], &pid);
                if (r < kNr - 1) {
                    if (bst != maya::tp::CaptureExecBindStatus::BoundProvisional) return false;
                } else {
                    if (bst != maya::tp::CaptureExecBindStatus::BoundComplete) return false;
                    plan_id = pid;
                }
            }
            comm.flush_rank_accounting(false, 0u, 0u);
            const auto st_post_freeze = comm.stats_snapshot();
            if (plan_id == 0u || st_post_freeze.graph_captures != st_pre_freeze.graph_captures + 2u) return false;

            uint32_t base_seq      = 1u;
            bool     dup_rejected  = !test_b11_rejects;
            bool     inv_rejected  = !test_b11_rejects;
            bool     skip_rejected = !test_b11_rejects;
            for (int rep = 0; rep < n_replays; ++rep) {
                set_distinct(2.0f + (float) rep, 0.0f);
                if (test_b11_rejects && rep == 0) {
                    // B11 + N05: Skipped launch (begin_step -> flush(true) with ZERO admitted launch!)
                    // MUST throw AND close the barrier step cleanly!
                    comm.graph_barrier_begin_step(st, 2u);
                    base_seq += 2u;
                    try {
                        comm.flush_rank_accounting(true, 2u, exact_wb);
                    } catch (const std::invalid_argument &) {
                        skip_rejected = true;
                    }
                }
                if (test_b11_rejects && rep == 1) {
                    // B11 + N05: Invented/mismatched replay total MUST throw invalid_argument AND close the step!
                    comm.graph_barrier_begin_step(st, 2u);
                    comm.test_preseed_bar_flags_emu(base_seq);
                    comm.test_preseed_bar_commit_emu(base_seq, true, true);
                    comm.test_preseed_bar_flags_emu(base_seq + 1u);
                    comm.test_preseed_bar_commit_emu(base_seq + 1u, true, true);
                    uint64_t bad_tok = 0u;
                    for (int r = 0; r < kNr; ++r) {
                        const uint64_t ck = comm.admit_captured_plan_launch_for_rank(r, r, exec_uids[r]);
                        Q4G_CHECK(Q4G(SetDevice)(r));
                        Q4G_CHECK(Q4G(GraphLaunch)(execs[r], reinterpret_cast<q4g_stream_t>(st[r])));
                        const uint64_t t = comm.commit_admitted_plan_launch(ck);
                        if (t != 0u) bad_tok = t;
                    }
                    try {
                        comm.flush_rank_accounting_for_launch(bad_tok, 2u, exact_wb + 64u);
                    } catch (const std::invalid_argument &) {
                        inv_rejected = true;
                    }
                    base_seq += 2u;
                }
                comm.graph_barrier_begin_step(st, 2u);
                comm.test_preseed_bar_flags_emu(base_seq);
                comm.test_preseed_bar_commit_emu(base_seq, true, true);
                comm.test_preseed_bar_flags_emu(base_seq + 1u);
                comm.test_preseed_bar_commit_emu(base_seq + 1u, true, true);
                uint64_t ltok = 0u;
                for (int r = 0; r < kNr; ++r) {
                    const uint64_t ck = comm.admit_captured_plan_launch_for_rank(r, r, exec_uids[r]);
                    Q4G_CHECK(Q4G(SetDevice)(r));
                    Q4G_CHECK(Q4G(GraphLaunch)(execs[r], reinterpret_cast<q4g_stream_t>(st[r])));
                    const uint64_t t = comm.commit_admitted_plan_launch(ck);
                    if (t != 0u) ltok = t;
                }
                if (ltok == 0u) return false;
                comm.flush_rank_accounting_for_launch(ltok, 2u, exact_wb);
                if (test_b11_rejects && rep == 0) {
                    // B11: Duplicate replay credit for the same step MUST throw runtime_error!
                    try {
                        comm.flush_rank_accounting(true, 2u, exact_wb);
                    } catch (const std::runtime_error &) {
                        dup_rejected = true;
                    }
                }
                base_seq += 2u;
            }
            for (int r = 0; r < kNr; ++r) {
                comm.notify_captured_plan_destroyed(r, exec_uids[r]);
                (void) Q4G(SetDevice)(r);
                (void) Q4G(GraphExecDestroy)(execs[r]);
                (void) Q4G(GraphDestroy)(graphs[r]);
            }
            return dup_rejected && inv_rejected && skip_rejected;
        };

        const bool cold1_ok = run_cold_capture_and_replays(2, true);
        const auto st_mid   = comm.stats_snapshot();
        comm.clear_fault_and_reset();
        const bool cold2_ok = run_cold_capture_and_replays(1, false);
        const auto st_end   = comm.stats_snapshot();
        check(cold1_ok && st_mid.graph_replays == 2u && st_mid.calls == 4u && cold2_ok &&
                  st_end.graph_replays == 3u && st_end.calls == 6u,
              "R33/B11 cold first capture (pre-begin_step) + 2 replays + post-reset cold capture; rejects dup & invented totals");
    }

    // 2b3. R34 (P1!): > 1,200 eager steps with compute-only sync (NO communicator sync_all / flush in between!)
    //      retire automatically via checkpoints without hitting 1,024 cap; live uncompleted work STILL enforces backpressure!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        set_distinct(1.0f, 0.0f);
        constexpr uint32_t kLongSteps = 1220u;
        bool long_ok = true;
        for (uint32_t step = 1u; step <= kLongSteps; ++step) {
            comm.test_preseed_sync_flags_emu(step);
            comm.test_preseed_sync_commit_emu(step, true, true);
            const uint64_t gg = comm.begin_rank_group(false);
            comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg);
            comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, gg);
            comm.end_rank_group(gg);
            // Simulate compute-only sync (NEVER calling comm.sync_all() or comm.flush_rank_accounting()!).
            for (int r = 0; r < 2; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(StreamSynchronize)(reinterpret_cast<q4g_stream_t>(comm.stream_handle(r))));
            }
        }
        const uint64_t calls_auto_retired = comm.stats_snapshot().calls;
        comm.flush_rank_accounting(false, 0u, 0u);
        const uint64_t calls_final = comm.stats_snapshot().calls;

        // Backpressure MUST STILL trigger when live work is NOT completed (checkpoint held not-ready)!
        comm.clear_fault_and_reset();
        comm.set_test_hold_retire_not_ready(true);
        bool backpressure_threw = false;
        uint32_t bp_step = 0u;
        for (uint32_t step = 1u; step <= 1040u; ++step) {
            comm.test_preseed_sync_flags_emu(step);
            comm.test_preseed_sync_commit_emu(step, true, true);
            uint64_t gg = 0u;
            try {
                gg = comm.begin_rank_group(false);
                comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg);
                comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, gg);
                comm.end_rank_group(gg);
            } catch (const std::runtime_error &) {
                backpressure_threw = true;
                bp_step = step;
                if (gg != 0u) comm.abort_rank_group(gg);
                break;
            }
        }
        comm.set_test_hold_retire_not_ready(false);
        comm.flush_rank_accounting(false, 0u, 0u);
        check(long_ok && calls_auto_retired >= 1100u && calls_final == kLongSteps &&
                  backpressure_threw && bp_step == 1025u,
              "R34 >1200 compute-only-sync eager steps auto-retire cleanly while live uncompleted work enforces cap at 1025");
    }

    // 2b4. R31 (P0!): Fast 1k path double-buffered banks with overlapping distinct stream sets & delayed first copy
    //      + capture rejection (ZERO credit & ZERO launches when capturing!).
    {
        maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        comm.test_enable_fast_1k_emu();
        std::vector<void *> st_a(kNr), st_b(kNr);
        for (int r = 0; r < kNr; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            q4g_stream_t sa = nullptr, sb = nullptr;
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sa, Q4G(StreamNonBlocking)));
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sb, Q4G(StreamNonBlocking)));
            st_a[r] = sa;
            st_b[r] = sb;
        }

        // Capture rejection on fast_1k: capturing stream MUST return false with 0 launches & 0 credits!
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st_a[0]), Q4G(StreamCaptureModeRelaxed)));
        const uint64_t l0 = comm.gpu_launch_count();
        const bool fast_in_cap = comm.try_all_reduce_fast_1k(st_a.data(), c_in.data(), d_out.data(), 512u);
        q4g_graph_t cg = nullptr;
        Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st_a[0]), &cg));
        (void) Q4G(GraphDestroy)(cg);
        const bool cap_rejected_clean = !fast_in_cap && (comm.gpu_launch_count() == l0) &&
                                        (comm.stats_snapshot().fast_1k_calls == 0u);

        // Two overlapping fast_1k calls on distinct stream sets (st_a vs st_b) with distinct payloads & delayed copy!
        std::vector<float *>       in_a(kNr), out_a(kNr), in_b(kNr), out_b(kNr);
        std::vector<const float *> cin_a(kNr), cin_b(kNr);
        constexpr size_t kFn = 512u;
        for (int r = 0; r < kNr; ++r) {
            in_a[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kFn * sizeof(float)));
            out_a[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kFn * sizeof(float)));
            in_b[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kFn * sizeof(float)));
            out_b[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kFn * sizeof(float)));
            cin_a[r] = in_a[r];
            cin_b[r] = in_b[r];
            std::vector<float> va(kFn, 1.0f + (float) r);
            std::vector<float> vb(kFn, 10.0f + (float) r);
            maya::tp::tp_copy_h2d(r, in_a[r], va.data(), kFn * sizeof(float));
            maya::tp::tp_copy_h2d(r, in_b[r], vb.data(), kFn * sizeof(float));
        }
        std::atomic<int> copy_hook_hits{0};
        comm.set_test_2pc_hooks_emu(
            nullptr,
            [](int32_t, uint64_t, void * ud) {
                static_cast<std::atomic<int> *>(ud)->fetch_add(1, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            },
            &copy_hook_hits);
        // 3 consecutive fast_1k calls across distinct stream sets st_a -> st_b -> st_a (forces bank reuse fence!).
        const bool ok1 = comm.try_all_reduce_fast_1k(st_a.data(), cin_a.data(), out_a.data(), kFn);
        const bool ok2 = comm.try_all_reduce_fast_1k(st_b.data(), cin_b.data(), out_b.data(), kFn);
        const bool ok3 = comm.try_all_reduce_fast_1k(st_a.data(), cin_a.data(), out_a.data(), kFn);
        comm.set_test_2pc_hooks_emu(nullptr, nullptr, nullptr);
        comm.flush_rank_accounting(false, 0u, 0u);
        const bool bank_fenced = (comm.fast_1k_bank_wait_count() >= 1u);
        bool fast_vals_ok = true;
        std::vector<float> ba(kFn), bb(kFn);
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_copy_d2h(r, ba.data(), out_a[r], kFn * sizeof(float));
            maya::tp::tp_copy_d2h(r, bb.data(), out_b[r], kFn * sizeof(float));
            // sum(1+0..1+3) = 10.0f, sum(10+0..10+3) = 46.0f
            for (size_t i = 0; i < kFn; ++i) {
                if (!std::isfinite(ba[i]) || std::fabs(ba[i] - 10.0f) > 0.1f ||
                    !std::isfinite(bb[i]) || std::fabs(bb[i] - 46.0f) > 0.1f) {
                    fast_vals_ok = false;
                    break;
                }
            }
            maya::tp::tp_dev_free(r, in_a[r]);
            maya::tp::tp_dev_free(r, out_a[r]);
            maya::tp::tp_dev_free(r, in_b[r]);
            maya::tp::tp_dev_free(r, out_b[r]);
            (void) Q4G(SetDevice)(r);
            (void) Q4G(StreamDestroy)(reinterpret_cast<q4g_stream_t>(st_a[r]));
            (void) Q4G(StreamDestroy)(reinterpret_cast<q4g_stream_t>(st_b[r]));
        }
        check(cap_rejected_clean && ok1 && ok2 && ok3 && bank_fenced && copy_hook_hits.load() >= 12 &&
                  fast_vals_ok && comm.stats_snapshot().fast_1k_calls == 3u,
              "R31 fast_1k rejects capture cleanly, double-buffers banks across distinct stream sets with completion fences");
    }

    // 2b5. R32 + R38 + B03 (P0 + P1 + P2!): ALL 4 canaries (GraphBarrier, DeviceSync, DeviceSyncHier, Fast1k)
    //      track stream_outstanding BEFORE upload & download, retain ALL dependent communicator storage when a
    //      canary fails drain (blocking clear_fault_and_reset() & destructor free until device-wide completion),
    //      keep quarantine on caught record exceptions, and guard setup alloc!
    {
        bool all_canary_ok = true;
        for (int kind = 0; kind < 4; ++kind) {
            {
                maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
                if (kind == 2) comm.set_test_force_hier_islands({ 0, 0, 1, 1 });
                if (!comm.test_run_canary_emu(kind, 0, 0, 0, false)) all_canary_ok = false;
            }
            // Inject record (op=1) and query (op=2) failures on BOTH upload (side=1) and download (side=2) with delay!
            for (int side = 1; side <= 2; ++side) {
                for (int op = 1; op <= 2; ++op) {
                    maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
                    if (kind == 2) comm.set_test_force_hier_islands({ 0, 0, 1, 1 });
                    const uint64_t q0 = maya::tp::q4g_tp_quarantined_resource_count();
                    const bool ok = comm.test_run_canary_emu(kind, side, op, /*delay_ms=*/4, false);
                    const uint64_t q1 = maya::tp::q4g_tp_quarantined_resource_count();
                    // R32: clear_fault_and_reset() MUST refuse while canary_unretired holds dependent storage!
                    bool reset_refused = false;
                    try {
                        comm.clear_fault_and_reset();
                    } catch (const std::runtime_error &) {
                        reset_refused = true;
                    }
                    if (ok || q1 <= q0 || !comm.is_quarantined() || !reset_refused) all_canary_ok = false;
                }
            }
            // B03: Caught record exception inside canary MUST NOT clear fault/quarantine!
            {
                maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
                if (kind == 2) comm.set_test_force_hier_islands({ 0, 0, 1, 1 });
                comm.set_test_fail_canary_record_exc(true);
                const bool ok = comm.test_run_canary_emu(kind, 0, 0, 0, false);
                if (ok || !comm.is_quarantined()) all_canary_ok = false;
            }
            // R38: Allocation throw BEFORE intrusive-list transfer frees unique_ptr cleanly without leaking/quarantining!
            {
                maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
                if (kind == 2) comm.set_test_force_hier_islands({ 0, 0, 1, 1 });
                const uint64_t q0 = maya::tp::q4g_tp_quarantined_resource_count();
                bool alloc_threw = false;
                try {
                    (void) comm.test_run_canary_emu(kind, 0, 0, 0, /*fail_alloc_before_transfer=*/true);
                } catch (const std::bad_alloc &) {
                    alloc_threw = true;
                }
                const uint64_t q1 = maya::tp::q4g_tp_quarantined_resource_count();
                if (!alloc_threw || q1 != q0) all_canary_ok = false;
            }
        }
        const size_t reclaimed = maya::tp::q4g_tp_reclaim_quarantined_resources();
        check(all_canary_ok && reclaimed >= 16u,
              "R32/R38/B03 all 4 canaries (bar/sync/hier/fast_1k) block reset, quarantine dependent storage, keep quar on record exc, reclaim");
    }

    // 2b6. R35 (P1!): Race pending_rank_op_count polling against ALL 3 rank submission APIs + clear_fault_and_reset!
    {
        maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        comm.test_enable_graph_barrier_emu();
        std::vector<float *> d_hs(kNr), d_hp(kNr), d_hw(kNr);
        std::vector<void *>  st(kNr);
        for (int r = 0; r < kNr; ++r) {
            st[r]   = comm.stream_handle(r);
            d_hs[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 256u * sizeof(float)));
            d_hp[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 4u * sizeof(float)));
            d_hw[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, 128u * sizeof(float)));
        }
        std::atomic<bool> stop_reader{false};
        std::atomic<uint64_t> reads{0u};
        std::thread reader([&]() {
            while (!stop_reader.load(std::memory_order_acquire)) {
                for (int r = 0; r < kNr; ++r) {
                    (void) comm.pending_rank_op_count(r);
                }
                reads.fetch_add(1u, std::memory_order_relaxed);
            }
        });
        for (int round = 0; round < 3; ++round) {
            // 1) all_reduce_rank_on_stream
            comm.test_preseed_sync_flags_emu(1u);
            comm.test_preseed_sync_commit_emu(1u, true, true);
            {
                std::vector<std::thread> ths;
                for (int r = 0; r < kNr; ++r) {
                    ths.emplace_back([&, r]() {
                        comm.all_reduce_rank_on_stream(r, st[r], d_in[r], d_out[r], 128u);
                    });
                }
                for (auto & th : ths) th.join();
            }
            // 2) all_reduce_rank_hc_on_stream
            comm.test_preseed_sync_flags_emu(2u);
            comm.test_preseed_sync_commit_emu(2u, true, true);
            {
                std::vector<std::thread> ths;
                for (int r = 0; r < kNr; ++r) {
                    ths.emplace_back([&, r]() {
                        comm.all_reduce_rank_hc_on_stream(r, st[r], d_in[r], d_out[r], 128u, d_hs[r], d_hp[r], d_hw[r],
                                                          128u, 2, 1e-5f);
                    });
                }
                for (auto & th : ths) th.join();
            }
            // 3) graph_barrier_all_reduce_rank
            comm.graph_barrier_begin_step(st, 2u);
            comm.test_preseed_bar_flags_emu(1u);
            comm.test_preseed_bar_commit_emu(1u, true, true);
            {
                std::vector<std::thread> ths;
                for (int r = 0; r < kNr; ++r) {
                    ths.emplace_back([&, r]() {
                        comm.graph_barrier_all_reduce_rank(r, st[r], d_in[r], d_out[r], 128u, 0u, nullptr);
                    });
                }
                for (auto & th : ths) th.join();
            }
            comm.flush_rank_accounting(false, 0u, 0u);
            comm.clear_fault_and_reset();
        }
        stop_reader.store(true, std::memory_order_release);
        reader.join();
        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_dev_free(r, d_hs[r]);
            maya::tp::tp_dev_free(r, d_hp[r]);
            maya::tp::tp_dev_free(r, d_hw[r]);
        }
        check(reads.load() > 0u && !comm.is_quarantined(),
              "R35 pending_rank_op_count atomic polling races cleanly against all 3 rank APIs + reset under TSan");
    }

    // 2b7. A05 + R36: Ordinary sync_all() failure + failed drain latches unsafe endpoints & quarantines via
    //      preallocated teardown_qnode (zero heap alloc in noexcept destructor!), plus fixed q4g_record_first_fault!
    {
        q4g_clear_first_fault();
        q4g_record_first_fault("test_noexcept_dtor", 42, "fixed-buffer-msg");
        const std::string ff_msg = q4g_first_fault_message();
        q4g_clear_first_fault();

        const uint64_t q0 = maya::tp::q4g_tp_quarantined_resource_count();
        bool sync_threw = false, quar_latched = false, unsafe_latched = false;
        {
            maya::tp::TpA2aCommunicator comm_td(devs, 4096u, maya::tp::AllReduceMode::HostSummerBf16);
            comm_td.set_test_fail_sync_all(true);
            comm_td.set_test_fail_retire(true);
            try {
                comm_td.sync_all();
            } catch (const std::runtime_error &) {
                sync_threw = true;
            }
            quar_latched   = comm_td.is_quarantined();
            unsafe_latched = comm_td.drain_unsafe_any();
            // Destructor runs with test_fail_retire=true -> MUST NOT terminate, transfers via preallocated teardown_qnode!
        }
        const uint64_t q1 = maya::tp::q4g_tp_quarantined_resource_count();
        check(ff_msg.find("fixed-buffer-msg") != std::string::npos && sync_threw && quar_latched &&
                  unsafe_latched && q1 > q0,
              "A05/R36 ordinary sync_all() fail + failed-drain teardown quarantines zero-alloc via preallocated teardown_qnode");
    }

    // 2c. N04: Forced HostSummerBf16 via caller-stream API validates stream count and inserts bidirectional bridges!
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", "0");
        maya::tp::TpA2aCommunicator comm_host(devs, 4096u, maya::tp::AllReduceMode::HostSummerBf16);
        set_distinct(3.0f, 0.5f);
        std::vector<void *> bad_st(2, nullptr);
        bool bad_cnt_threw = false;
        try {
            comm_host.all_reduce_on_streams(bad_st, c_in, d_out, 512u, c_res);
        } catch (const std::invalid_argument &) {
            bad_cnt_threw = true;
        }
        std::vector<void *> caller_st(kNr);
        for (int r = 0; r < kNr; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            q4g_stream_t cs = nullptr;
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&cs, Q4G(StreamNonBlocking)));
            caller_st[r] = cs;
        }
        comm_host.all_reduce_on_streams(caller_st, c_in, d_out, 512u, c_res);
        comm_host.sync_all();
        std::vector<float> host_out(512u);
        maya::tp::tp_copy_d2h(0, host_out.data(), d_out[0], 512u * sizeof(float));
        bool host_vals_ok = true;
        // Expected: 4*3 + (0.5+1.0+1.5+2.0) + 0.5 = 17.5f
        for (float v : host_out) {
            if (!std::isfinite(v) || std::fabs(v - 17.5f) > 0.15f) {
                host_vals_ok = false;
                break;
            }
        }
        for (int r = 0; r < kNr; ++r) {
            (void) Q4G(SetDevice)(r);
            (void) Q4G(StreamDestroy)(reinterpret_cast<q4g_stream_t>(caller_st[r]));
        }
        check(bad_cnt_threw && comm_host.caller_stream_bridge_count() == 1u && host_vals_ok,
              "N04 forced HostSummerBf16 via all_reduce_on_streams validates streams and inserts bidirectional event bridges");
    }

    // 2d. N06: Bounded RankAcct storage consumed cleanly in sync_all across 1,100 steps (> 1024 cap).
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 1024u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        set_distinct(1.0f, 0.0f);
        bool bounded_ok = true;
        constexpr uint32_t kSteps = 1100u;
        for (uint32_t step = 1u; step <= kSteps; ++step) {
            comm.test_preseed_sync_flags_emu(step);
            comm.test_preseed_sync_commit_emu(step, true, true);
            const uint64_t gg = comm.begin_rank_group(false);
            for (int r = 0; r < 2; ++r) {
                comm.all_reduce_rank_on_stream(r, comm.stream_handle(r), d_in[r], d_out[r], 64u, nullptr, gg);
            }
            comm.end_rank_group(gg);
            comm.sync_all();
            if (comm.pending_rank_op_count(0) != 0u) {
                bounded_ok = false;
                break;
            }
        }
        check(bounded_ok && comm.stats().calls == kSteps,
              "N06 sync_all() consumes bounded RankAcct cleanly across 1100 steps without unbounded growth");
    }

    // 3. A07 + B07 + B11 (residual replay + Direct pull > 16384 + failed replay bank record quarantine):
    {
        maya::tp::TpA2aCommunicator comm(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        const uint64_t dgen0 = comm.direct_graph_generation();
        const uint64_t rgen0 = comm.rs_graph_generation();

        set_distinct(3.0f, 0.5f);
        const int g_direct = comm.capture_all_reduce(c_in, d_out, 1024u, c_res);
        // Trigger lazy d_rs_recv allocation via RS/AG (16384 without residual)
        set_distinct(2.0f, 0.0f);
        comm.all_reduce(c_in, d_out, 16384u);
        const uint64_t dgen1 = comm.direct_graph_generation();
        const uint64_t rgen1 = comm.rs_graph_generation();

        // Alternate Direct pull (20480 > 16384 with residual) -> RS/AG -> Direct -> Replay!
        set_distinct(5.0f, 1.0f);
        comm.all_reduce(c_in, d_out, 20480u, c_res);  // Direct pull (> 16384) with residual
        comm.all_reduce(c_in, d_out, 16384u);         // RS/AG (waits on Direct send bank!)
        set_distinct(7.0f, 0.25f);
        comm.replay_captured(g_direct);
        const auto lc_rep = comm.last_call();
        comm.sync_all();
        // N10: Verify EVERY element on ALL 4 ranks (not just r0_rep[0]!).
        bool rep_val_ok = true;
        std::vector<float> r_rep(1024u);
        for (int r = 0; r < kNr && rep_val_ok; ++r) {
            maya::tp::tp_copy_d2h(r, r_rep.data(), d_out[r], 1024u * sizeof(float));
            // Expected: sum_r (7 + 0.5*(r+1)) + 0.25 = 28 + 5 + 0.25 = 33.25f
            for (size_t i = 0; i < 1024u; ++i) {
                if (!std::isfinite(r_rep[i]) || std::fabs(r_rep[i] - 33.25f) >= 0.25f) {
                    rep_val_ok = false;
                    break;
                }
            }
        }

        // A07: Inject failure during post-replay bank completion EventRecord -> must throw, drain, and quarantine!
        comm.set_test_fail_replay_bank_record(true);
        bool rep_rec_threw = false;
        try {
            comm.replay_captured(g_direct);
        } catch (const std::runtime_error &) {
            rep_rec_threw = true;
        }
        comm.set_test_fail_replay_bank_record(false);
        const bool rep_quar = comm.is_quarantined();
        comm.free_captured(g_direct);

        check(g_direct >= 0 && dgen1 == dgen0 && rgen1 > rgen0 && lc_rep.has_residual && rep_val_ok &&
                  comm.send_bank_wait_count() > 0u && rep_rec_threw && rep_quar,
              "A07/B07/B11 direct graph survives lazy RS alloc, tracks pull/RS bank waits, and quarantines on failed replay record");
    }

    // 4. C02: sync_all() common-start slowest-rank measurement + external-only delay + >32 stream overflow!
    {
        maya::tp::TpA2aCommunicator comm(devs, 4096u, maya::tp::AllReduceMode::HostSummerBf16);
        comm.set_test_delay_rank_sync_ms(0, 8);
        comm.set_test_delay_rank_sync_ms(1, 24);
        comm.set_test_delay_rank_sync_ms(2, 4);
        comm.set_test_delay_rank_sync_ms(3, 4);
        comm.sync_all();
        const auto st = comm.stats();

        // External-only delay on rank 2 (zero managed delay) -> attributed strictly to external rank 2!
        maya::tp::TpA2aCommunicator comm_ext(devs, 4096u, maya::tp::AllReduceMode::Auto);
        comm_ext.test_enable_device_sync_emu();
        q4g_stream_t ext_s = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(2));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ext_s, Q4G(StreamNonBlocking)));
        comm_ext.test_preseed_sync_flags_emu(1u);
        comm_ext.test_preseed_sync_commit_emu(1u, true, true);
        {
            const uint64_t gg = comm_ext.begin_rank_group(false);
            for (int r = 0; r < kNr; ++r) {
                comm_ext.all_reduce_rank_on_stream(r, (r == 2) ? ext_s : comm_ext.stream_handle(r),
                                                   d_in[r], d_out[r], 64u, nullptr, gg);
            }
            comm_ext.end_rank_group(gg);
        }
        comm_ext.set_test_delay_ext_sync_ms(2, 20);
        comm_ext.sync_all();
        const auto st_ext = comm_ext.stats();
        (void) Q4G(SetDevice)(2);
        (void) Q4G(StreamDestroy)(ext_s);

        // C02: Two overflow ranks (rank 0 delayed 20ms, rank 1 idle 0ms!) -> individual fence durations keep
        // rank 0 as external_overflow_slowest_rank (NEVER attributing rank 0's wait to idle rank 1!) and keep
        // overflow separate from non-overflow external_slowest_rank!
        maya::tp::TpA2aCommunicator comm_ovf(devs, 4096u, maya::tp::AllReduceMode::Auto);
        comm_ovf.test_enable_device_sync_emu();
        std::vector<q4g_stream_t> ovf_streams0(35u, nullptr), ovf_streams1(35u, nullptr);
        Q4G_CHECK(Q4G(SetDevice)(0));
        for (size_t i = 0; i < ovf_streams0.size(); ++i) {
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ovf_streams0[i], Q4G(StreamNonBlocking)));
        }
        Q4G_CHECK(Q4G(SetDevice)(1));
        for (size_t i = 0; i < ovf_streams1.size(); ++i) {
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ovf_streams1[i], Q4G(StreamNonBlocking)));
        }
        for (size_t i = 0; i < ovf_streams0.size(); ++i) {
            comm_ovf.test_preseed_sync_flags_emu((uint64_t) (i + 1u));
            comm_ovf.test_preseed_sync_commit_emu((uint64_t) (i + 1u), true, true);
            const uint64_t gg = comm_ovf.begin_rank_group(false);
            comm_ovf.all_reduce_rank_on_stream(0, ovf_streams0[i], d_in[0], d_out[0], 64u, nullptr, gg);
            comm_ovf.all_reduce_rank_on_stream(1, ovf_streams1[i], d_in[1], d_out[1], 64u, nullptr, gg);
            for (int r = 2; r < kNr; ++r) {
                comm_ovf.all_reduce_rank_on_stream(r, comm_ovf.stream_handle(r), d_in[r], d_out[r], 64u, nullptr, gg);
            }
            comm_ovf.end_rank_group(gg);
        }
        comm_ovf.set_test_delay_ext_sync_ms(0, 20);
        comm_ovf.set_test_delay_ext_sync_ms(1, 0);
        comm_ovf.sync_all();
        const auto st_ovf = comm_ovf.stats();
        (void) Q4G(SetDevice)(0);
        for (auto s_h : ovf_streams0) (void) Q4G(StreamDestroy)(s_h);
        (void) Q4G(SetDevice)(1);
        for (auto s_h : ovf_streams1) (void) Q4G(StreamDestroy)(s_h);

        check(st.sync_calls == 1u && st.slowest_rank == 1 && st.slowest_rank_wait_us >= 15000.0 &&
                  st.managed_slowest_rank == 1 && st.managed_slowest_wait_us >= 15000.0 &&
                  st.external_slowest_rank == -1 &&
                  st_ext.external_slowest_rank == 2 && st_ext.external_slowest_wait_us >= 15000.0 &&
                  !st_ext.external_overflow_device_sync &&
                  st_ovf.external_overflow_device_sync && st_ovf.external_device_wide_wait_us >= 15000.0 &&
                  st_ovf.external_overflow_slowest_rank == 0 && st_ovf.external_overflow_slowest_wait_us >= 15000.0 &&
                  st_ovf.external_slowest_rank == -1,
              "C02 sync_all() measures individual overflow fences (rank 0 delayed, rank 1 idle -> ovf slowest == 0) & separates from non-ovf");
    }

    for (int r = 0; r < kNr; ++r) {
        maya::tp::tp_dev_free(r, d_in[r]);
        maya::tp::tp_dev_free(r, d_out[r]);
        maya::tp::tp_dev_free(r, d_res[r]);
    }
}

void test_w4_b10_q8s512_byte_exact_and_sweep() {
    // 1. B10: Byte-for-byte identical Q8S512 pack -> sum -> unpack (EVERY int8 code AND EVERY BF16 scale!)
    //    across normal values, zero groups, half-integer ties, 1e-37f tiny maxima (no 127/amax overflow!),
    //    exact cancellations, and 1e39f / +Inf / -Inf / NaN saturation!
    {
        constexpr int    kNr = 5;
        constexpr size_t kN  = 4096u;  // 8 superblocks = 128 groups of 32
        std::vector<std::vector<float>>   h_in(kNr, std::vector<float>(kN, 0.0f));
        std::vector<float>                h_res(kN, 0.0f);
        std::vector<std::vector<uint8_t>> ref_packed(kNr, std::vector<uint8_t>((kN >> 9) * q4k_tp_q8s512_bytes, 0u));
        std::vector<std::vector<uint8_t>> emu_packed(kNr, std::vector<uint8_t>((kN >> 9) * q4k_tp_q8s512_bytes, 0u));
        for (int r = 0; r < kNr; ++r) {
            for (size_t i = 0; i < kN; ++i) {
                const size_t grp = i >> 5;
                if (grp == 1u) {
                    // Strictly zero group
                    h_in[(size_t) r][i] = 0.0f;
                } else if (grp == 2u) {
                    // B10: 1e-37f sub-threshold tiny maxima (127 / 1e-37 would overflow FLT_MAX if unclamped!)
                    h_in[(size_t) r][i] = ((i & 1u) ? 1.0e-37f : -0.5e-37f);
                } else if (grp == 3u) {
                    // Half-integer ties (0.5, 1.5, 2.5, -1.5, ...) relative to amax=127.0f -> inv=1.0f
                    h_in[(size_t) r][i] = (i == grp * 32u) ? 127.0f : ((float) ((int) (i & 7u) - 3) + 0.5f);
                } else if (grp == 4u) {
                    // Exact cancellation across ranks (r=0..3 cancel, r=4 is 0)
                    h_in[(size_t) r][i] = (r == 0) ? 10.0f : (r == 1 ? -10.0f : (r == 2 ? 3.5f : (r == 3 ? -3.5f : 0.0f)));
                } else if (grp == 5u) {
                    // Non-finite and > max_bf16 saturation
                    if ((i & 3u) == 0u) h_in[(size_t) r][i] = std::numeric_limits<float>::quiet_NaN();
                    else if ((i & 3u) == 1u) h_in[(size_t) r][i] = std::numeric_limits<float>::infinity();
                    else if ((i & 3u) == 2u) h_in[(size_t) r][i] = -std::numeric_limits<float>::infinity();
                    else h_in[(size_t) r][i] = 3.4e38f;
                } else {
                    const float phase   = (float) ((int) ((i * 13u + (size_t) r * 17u) % 251u) - 125) / 40.0f;
                    const float scale   = ((i >> 5) & 1u) ? 4.0f : 0.25f;
                    h_in[(size_t) r][i] = phase * scale;
                }
            }
            scalar_q8s512_pack_ref(h_in[(size_t) r].data(), ref_packed[(size_t) r].data(), kN);
            launch_pack_q8s512(nullptr, emu_packed[(size_t) r].data(), h_in[(size_t) r].data(), kN);
        }
        for (size_t i = 0; i < kN; ++i) {
            h_res[i] = (float) ((int) (i % 19u) - 9) * 0.1f;
        }
        bool pack_exact = true;
        for (int r = 0; r < kNr; ++r) {
            if (emu_packed[(size_t) r] != ref_packed[(size_t) r]) pack_exact = false;
        }
        std::vector<uint8_t> ref_sum;
        scalar_q8s512_sum_ref(ref_packed, ref_sum, kN);
        std::vector<uint8_t> emu_sum(ref_sum.size(), 0u), scalar_sum(ref_sum.size(), 0u), avx_sum(ref_sum.size(), 0u);
        const uint8_t *      ptrs[kNr];
        for (int r = 0; r < kNr; ++r) ptrs[r] = emu_packed[(size_t) r].data();
        maya::tp::q4g_tp_sum_q8s512_chunk(ptrs, emu_sum.data(), nullptr, kNr, 0u, kN >> 9);
        maya::tp::q4g_tp_sum_q8s512_chunk_scalar(ptrs, scalar_sum.data(), nullptr, kNr, 0u, kN >> 9);
        const bool avx_ran = maya::tp::q4g_tp_sum_q8s512_chunk_avx512_if_supported(
            ptrs, avx_sum.data(), nullptr, kNr, 0u, kN >> 9);

        // B10 / N10: Byte-for-byte identical reduced codes AND BF16 scales across dispatched, forced scalar, and AVX-512!
        // Explicitly require AVX-512 on capable hosts and report skipped explicitly when CPU lacks AVX-512.
        const bool cpu_avx512 = maya::tp::q4g_tp_host_has_avx512();
        if (!cpu_avx512) {
            std::printf("  [INFO] AVX-512 Q8S512 kernel SKIPPED on this host CPU (CPUID lacks AVX-512F/BW/VL)\n");
        }
        const bool avx512_ok      = cpu_avx512 ? (avx_ran && avx_sum == ref_sum) : !avx_ran;
        const bool sum_byte_exact = (emu_sum == ref_sum) && (scalar_sum == ref_sum) && avx512_ok;

        std::vector<float> ref_out(kN, 0.0f), emu_out(kN, 0.0f);
        scalar_q8s512_unpack_ref(ref_sum.data(), h_res.data(), ref_out.data(), kN);
        launch_unpack_q8s512(nullptr, emu_out.data(), emu_sum.data(), h_res.data(), kN);
        bool unpack_exact = true;
        bool all_finite   = true;
        for (size_t i = 0; i < kN; ++i) {
            if (!std::isfinite(emu_out[i])) all_finite = false;
            if (std::memcmp(&emu_out[i], &ref_out[i], sizeof(float)) != 0) unpack_exact = false;
        }
        check(pack_exact && sum_byte_exact && unpack_exact && all_finite,
              "W4/B10/N10 Q8S512 5-rank pack/sum(dispatched+scalar+avx512)/unpack byte-exact incl. ties/1e-37/cancel/NaN");

        // N10: Specialized 8-rank Q8S512 path (both dst1==nullptr and dst1!=nullptr) compared against common scalar ref!
        constexpr int kNr8 = 8;
        std::vector<std::vector<uint8_t>> p8(kNr8, std::vector<uint8_t>((kN >> 9) * q4k_tp_q8s512_bytes, 0u));
        const uint8_t * ptrs8[kNr8];
        for (int r = 0; r < kNr8; ++r) {
            std::vector<float> in8(kN);
            for (size_t i = 0; i < kN; ++i) {
                in8[i] = (float) ((int) ((i * 19u + (size_t) r * 31u) % 257u) - 128) * 0.05f;
            }
            scalar_q8s512_pack_ref(in8.data(), p8[(size_t) r].data(), kN);
            ptrs8[r] = p8[(size_t) r].data();
        }
        std::vector<uint8_t> ref8, disp8_0(p8[0].size(), 0u), disp8_1(p8[0].size(), 0u),
            disp8_single(p8[0].size(), 0u), scal8(p8[0].size(), 0u), avx8(p8[0].size(), 0u);
        scalar_q8s512_sum_ref(p8, ref8, kN);
        maya::tp::q4g_tp_sum_q8s512_chunk(ptrs8, disp8_single.data(), nullptr, kNr8, 0u, kN >> 9);
        maya::tp::q4g_tp_sum_q8s512_chunk(ptrs8, disp8_0.data(), disp8_1.data(), kNr8, 0u, kN >> 9);
        maya::tp::q4g_tp_sum_q8s512_chunk_scalar(ptrs8, scal8.data(), nullptr, kNr8, 0u, kN >> 9);
        const bool avx8_ran = maya::tp::q4g_tp_sum_q8s512_chunk_avx512_if_supported(
            ptrs8, avx8.data(), nullptr, kNr8, 0u, kN >> 9);
        const bool avx8_ok = cpu_avx512 ? (avx8_ran && avx8 == ref8) : !avx8_ran;
        check(disp8_single == ref8 && disp8_0 == ref8 && disp8_1 == ref8 && scal8 == ref8 && avx8_ok,
              "B10/N10 specialized 8-rank Q8S512 (dst1=null & dual-dst, scalar + explicit AVX-512) byte-exact vs common ref");
    }

    // 2. Size, mode, env-flag, residual, and accounting sweep on real TpA2aCommunicator.
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
        ScopedEnv env_q8("MAYA_TP_LARGE_Q8", "yes");
        ScopedEnv env_dma("MAYA_TP_LARGE_DMA", "on");
        ScopedEnv env_rs("MAYA_TP_P2P_RS_AG", "on");
        q4g_peer_invalidate_all();

        constexpr int    kNr   = 4;
        constexpr size_t kMaxF = 98304u;
        std::vector<int> devs = { 0, 1, 2, 3 };
        maya::tp::TpA2aCommunicator comm_auto(devs, kMaxF, maya::tp::AllReduceMode::Auto);
        comm_auto.set_test_force_multi_numa(true);

        std::vector<float *>       d_in(kNr), d_out(kNr), d_res(kNr);
        std::vector<const float *> c_in(kNr), c_res(kNr);
        for (int r = 0; r < kNr; ++r) {
            d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kMaxF * sizeof(float)));
            d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kMaxF * sizeof(float)));
            d_res[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kMaxF * sizeof(float)));
            c_in[r]  = d_in[r];
            c_res[r] = d_res[r];
            std::vector<float> tmp(kMaxF), tres(kMaxF);
            for (size_t i = 0; i < kMaxF; ++i) {
                tmp[i]  = (float) (r + 1) * 0.5f + (float) (i & 15u) * 0.0625f;
                tres[i] = 0.25f;
            }
            maya::tp::tp_copy_h2d(r, d_in[r], tmp.data(), kMaxF * sizeof(float));
            maya::tp::tp_copy_h2d(r, d_res[r], tres.data(), kMaxF * sizeof(float));
        }

        comm_auto.all_reduce(c_in, d_out, 1024u);
        const auto lc_1024 = comm_auto.last_call();
        check(lc_1024.algo == maya::tp::ExecutedAlgo::P2pDirect && lc_1024.wire_fmt == maya::tp::WireFormat::Bf16 &&
                  !lc_1024.used_host_path && lc_1024.peer_wire_bytes == 4ull * 3ull * 1024ull * 2ull &&
                  lc_1024.host_wire_bytes == 0u && lc_1024.n_floats == 1024u && lc_1024.n_ranks == 4u,
              "W4 Auto 1024 selects P2pDirect with exact peer_wire_bytes and LastCallInfo");

        comm_auto.all_reduce(c_in, d_out, 16384u);
        const auto lc_rs = comm_auto.last_call();
        check(lc_rs.algo == maya::tp::ExecutedAlgo::P2pRsAg && lc_rs.peer_wire_bytes == 3ull * 3ull * 16384ull * 2ull &&
                  comm_auto.stats().rs_ag_calls == 1u && comm_auto.alloc_generation() == 2u,
              "W4/W5 Auto 16384 selects P2pRsAg, increments alloc_generation on lazy d_rs_recv alloc");

        comm_auto.all_reduce(c_in, d_out, 16384u, c_res);
        const auto lc_res = comm_auto.last_call();
        check(lc_res.algo == maya::tp::ExecutedAlgo::P2pDirect && lc_res.has_residual,
              "W4 Auto 16384 with residual selects P2pDirect and sets has_residual=true");

        // N10: Run small deterministic striped Q8S512 (2048) & BF16 (2049) under ALL builds (incl. TSan!) AND
        //      large native-size (98304 / 65537) in Release, comparing EVERY element on ALL 4 ranks against
        //      independent full numerical references!
        auto verify_striped_sweep = [&](size_t q8_n, size_t bf_n, bool override_thresh, const char * tag) {
            if (override_thresh) comm_auto.set_test_striped_min_floats(q8_n);
            comm_auto.all_reduce(c_in, d_out, q8_n, c_res);
            const auto lc_q8 = comm_auto.last_call();
            const uint64_t expect_q8_wb = 2ull * 4ull * (q8_n >> 9) * (uint64_t) q4k_tp_q8s512_bytes;
            std::vector<float> r0(q8_n), r_cur(q8_n);
            comm_auto.sync_all();
            maya::tp::tp_copy_d2h(0, r0.data(), d_out[0], q8_n * sizeof(float));
            bool bit_ident = true;
            bool q8_ref_ok = true;
            for (size_t i = 0; i < q8_n; ++i) {
                // sum_r ((r+1)*0.5 + (i&15)*0.0625) + 0.25 = 5.0 + 4*(i&15)*0.0625 + 0.25
                const float exp_v = 5.25f + (float) (i & 15u) * 0.25f;
                if (!std::isfinite(r0[i]) || std::fabs(r0[i] - exp_v) > 0.2f) { q8_ref_ok = false; break; }
            }
            for (int r = 1; r < kNr; ++r) {
                maya::tp::tp_copy_d2h(r, r_cur.data(), d_out[r], q8_n * sizeof(float));
                if (std::memcmp(r0.data(), r_cur.data(), q8_n * sizeof(float)) != 0) bit_ident = false;
            }
            const std::string m1 = std::string("W4/N10 ") + tag + " Auto striped HostSummerQ8S512 exact ref & bit-identical";
            check(lc_q8.algo == maya::tp::ExecutedAlgo::HostSummerQ8S512 &&
                      lc_q8.wire_fmt == maya::tp::WireFormat::Q8S512 && lc_q8.used_host_path && lc_q8.striped_dma &&
                      !lc_q8.host_bf16_rounded && lc_q8.host_wire_bytes == expect_q8_wb && lc_q8.peer_wire_bytes == 0u &&
                      bit_ident && q8_ref_ok && comm_auto.stats().sync_calls >= 1u && comm_auto.stats().slowest_rank >= 0,
                  m1.c_str());

            {
                maya::tp::TpA2aCommunicator comm_host(devs, kMaxF, maya::tp::AllReduceMode::HostSummerBf16);
                if (override_thresh) comm_host.set_test_striped_min_floats(q8_n);
                comm_host.all_reduce(c_in, d_out, bf_n);
                comm_host.sync_all();
                const auto lc_bf = comm_host.last_call();
                bool bf_ref_ok = true;
                std::vector<float> bf_out(bf_n);
                for (int r = 0; r < kNr && bf_ref_ok; ++r) {
                    maya::tp::tp_copy_d2h(r, bf_out.data(), d_out[r], bf_n * sizeof(float));
                    for (size_t i = 0; i < bf_n; ++i) {
                        const float exp_v = 5.0f + (float) (i & 15u) * 0.25f;
                        if (!std::isfinite(bf_out[i]) || std::fabs(bf_out[i] - exp_v) > 0.15f) {
                            bf_ref_ok = false;
                            break;
                        }
                    }
                }
                const std::string m2 = std::string("W4/N10 ") + tag + " non-512-multiple striped HostSummerBf16 exact ref";
                check(lc_bf.algo == maya::tp::ExecutedAlgo::HostSummerBf16 &&
                          lc_bf.wire_fmt == maya::tp::WireFormat::Bf16 && lc_bf.striped_dma && lc_bf.host_bf16_rounded &&
                          lc_bf.host_wire_bytes == 2ull * 4ull * (uint64_t) bf_n * 2ull && bf_ref_ok,
                      m2.c_str());
            }

            {
                ScopedEnv q8_off("MAYA_TP_LARGE_Q8", "off");
                comm_auto.all_reduce(c_in, d_out, q8_n);
                comm_auto.sync_all();
                const auto lc_bf2 = comm_auto.last_call();
                bool bf2_ok = true;
                std::vector<float> b2(q8_n);
                maya::tp::tp_copy_d2h(0, b2.data(), d_out[0], q8_n * sizeof(float));
                for (size_t i = 0; i < q8_n; ++i) {
                    const float exp_v = 5.0f + (float) (i & 15u) * 0.25f;
                    if (!std::isfinite(b2[i]) || std::fabs(b2[i] - exp_v) > 0.15f) { bf2_ok = false; break; }
                }
                const std::string m3 = std::string("W4/N10 ") + tag + " MAYA_TP_LARGE_Q8=off striped HostSummerBf16 exact ref";
                check(lc_bf2.algo == maya::tp::ExecutedAlgo::HostSummerBf16 && lc_bf2.striped_dma &&
                          lc_bf2.host_bf16_rounded && bf2_ok,
                      m3.c_str());
            }
            if (override_thresh) comm_auto.set_test_striped_min_floats(0u);
        };

#if defined(__SANITIZE_THREAD__)
        // Small deterministic striped Q8S512 (2048) & BF16 (2049) runs directly under TSan (0 excluded defect classes!).
        verify_striped_sweep(2048u, 2049u, /*override_thresh=*/true, "TSan-2048");
#else
        verify_striped_sweep(2048u, 2049u, /*override_thresh=*/true, "small-2048");
        verify_striped_sweep(98304u, 65537u, /*override_thresh=*/false, "large-98304");
#endif

        {
            maya::tp::TpA2aCommunicator comm_copy(devs, 8192u, maya::tp::AllReduceMode::P2pA2aCopy);
            std::vector<void *> st(kNr);
            for (int r = 0; r < kNr; ++r) st[r] = comm_copy.stream_handle(r);
            comm_copy.all_reduce_on_streams(st, c_in, d_out, 4096u, c_res);
            const auto lc_cp = comm_copy.last_call();
            const auto s_cp  = comm_copy.stats();
            check(lc_cp.algo == maya::tp::ExecutedAlgo::P2pCopy && s_cp.calls == 1u && s_cp.logical_collectives == 1u &&
                      s_cp.rank_submissions == 4u && s_cp.p2p_copy_calls == 1u &&
                      s_cp.peer_wire_bytes == 4ull * 3ull * 4096ull * 2ull,
                  "W4 all_reduce_on_streams updates complete stats and LastCallInfo");
        }

        for (int r = 0; r < kNr; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
            maya::tp::tp_dev_free(r, d_res[r]);
        }
    }
}

void test_j04_a05_striped_fault_recovery_and_quarantine() {
    ScopedEnv env_peer("MAYA_Q4_GPU_PEER", "0");  // forces HostSummerBf16
    constexpr int kNr = 4;
#if defined(__SANITIZE_THREAD__)
    // N10: Deterministic 2048-float striped scheduler runs EVERY striped recovery, R41 alias, and A05 reset test under TSan!
    constexpr size_t kN = 2048u;
    constexpr bool   kOverrideStripedMin = true;
#else
    constexpr size_t kN = 65536u;
    constexpr bool   kOverrideStripedMin = false;
#endif
    constexpr size_t kBufN = (kN > 16384u) ? kN : 16384u;
    std::vector<int> devs = { 0, 1, 2, 3 };

    std::vector<float *>       d_in(kNr), d_out(kNr);
    std::vector<const float *> c_in(kNr);
    for (int r = 0; r < kNr; ++r) {
        d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kBufN * sizeof(float)));
        d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kBufN * sizeof(float)));
        c_in[r]  = d_in[r];
    }

    auto fill_payload = [&](float base) {
        for (int r = 0; r < kNr; ++r) {
            std::vector<float> tmp(kBufN, base + (float) (r + 1) * 0.25f);
            maya::tp::tp_copy_h2d(r, d_in[r], tmp.data(), kBufN * sizeof(float));
            std::vector<float> zero(kBufN, -123.0f);
            maya::tp::tp_copy_h2d(r, d_out[r], zero.data(), kBufN * sizeof(float));
        }
    };

    for (int use_q8 = 0; use_q8 < 2; ++use_q8) {
        ScopedEnv env_q8("MAYA_TP_LARGE_Q8", use_q8 ? "1" : "0");
        maya::tp::TpA2aCommunicator comm(devs, kN, maya::tp::AllReduceMode::HostSummerBf16);
        if (kOverrideStripedMin) comm.set_test_striped_min_floats(kN);
        // N10: Force multi-threaded host summer workers (1 main + 2 workers) even at 2048 floats under TSan so recovery
        // exercises real concurrent TpHostSummerPool threads (asserting last_host_sum_workers_used() >= 2!).
        comm.set_test_force_host_sum_threads(3);
        const struct { int stripe; int stage; } cases[] = {
            { 0, 2 },
            { 2, 1 },
            { 3, 3 },
        };
        bool all_recovered = true;
        int  max_workers_seen = 0;
        for (const auto & tc : cases) {
            fill_payload(10.0f);
            const auto before = comm.stats();
            comm.set_test_fail_stripe(tc.stripe, tc.stage);
            bool threw = false;
            try {
                comm.all_reduce(c_in, d_out, kN);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            const auto after_fail = comm.stats();
            if (!threw || comm.is_quarantined() || after_fail.aborted_calls != before.aborted_calls + 1u ||
                after_fail.calls != before.calls || after_fail.wire_bytes != before.wire_bytes ||
                comm.last_call().algo != maya::tp::ExecutedAlgo::None) {
                all_recovered = false;
            }
            comm.set_test_fail_stripe(-1, 0);
            fill_payload(3.0f);
            comm.all_reduce(c_in, d_out, kN);
            comm.sync_all();
            std::vector<float> back(kN);
            // N10: Verify EVERY interior element across ALL 4 ranks!
            for (int r = 0; r < kNr && all_recovered; ++r) {
                maya::tp::tp_copy_d2h(r, back.data(), d_out[r], kN * sizeof(float));
                for (size_t i = 0; i < kN; ++i) {
                    if (!std::isfinite(back[i]) || std::fabs(back[i] - 14.5f) > 0.25f) {
                        all_recovered = false;
                        break;
                    }
                }
            }
        }
        check(all_recovered,
              use_q8 ? "J04/R10/N10 striped Q8S512 mid-flight failure rollback + full-range distinct-payload retry"
                     : "J04/R10/N10 striped BF16 mid-flight failure rollback + full-range distinct-payload retry");

        // R41 (P1!): Aliased in-place (rank_out[r] == rank_in[r]) stage 1, 2, AND 3 failure ->
        // original aliased inputs MUST remain 100% intact across ALL elements & ALL ranks, and retrying
        // WITHOUT refilling inputs MUST compute the exact fresh reference sum on EVERY rank!
        bool r41_alias_ok = true;
        for (const auto & tc : cases) {
            for (int r = 0; r < kNr; ++r) {
                std::vector<float> orig(kN, 2.0f + (float) (r + 1) * 0.5f);
                maya::tp::tp_copy_h2d(r, d_in[r], orig.data(), kN * sizeof(float));
            }
            comm.set_test_fail_stripe(tc.stripe, tc.stage);
            bool alias_threw = false;
            try {
                comm.all_reduce(c_in, d_in /* aliased in-place! */, kN);
            } catch (const std::runtime_error &) {
                alias_threw = true;
            }
            comm.set_test_fail_stripe(-1, 0);
            if (!alias_threw) r41_alias_ok = false;

            // Inspect EVERY element of every rank's aliased input buffer BEFORE retrying!
            std::vector<float> chk(kN);
            for (int r = 0; r < kNr && r41_alias_ok; ++r) {
                const float expect_orig = 2.0f + (float) (r + 1) * 0.5f;
                maya::tp::tp_copy_d2h(r, chk.data(), d_in[r], kN * sizeof(float));
                for (size_t i = 0; i < kN; ++i) {
                    if (chk[i] != expect_orig) {
                        r41_alias_ok = false;
                        break;
                    }
                }
            }
            // Retry directly on the untouched aliased inputs WITHOUT refilling -> sum = 4*2 + (0.5+1.0+1.5+2.0) = 13.0f!
            comm.all_reduce(c_in, d_in, kN);
            comm.sync_all();
            for (int r = 0; r < kNr && r41_alias_ok; ++r) {
                maya::tp::tp_copy_d2h(r, chk.data(), d_in[r], kN * sizeof(float));
                for (size_t i = 0; i < kN; ++i) {
                    if (!std::isfinite(chk[i]) || std::fabs(chk[i] - 13.0f) > 0.25f) {
                        r41_alias_ok = false;
                        break;
                    }
                }
            }
        }
        check(r41_alias_ok,
              use_q8 ? "R41 aliased in-place Q8S512 stage 1/2/3 failures preserve inputs intact & unrefilled retry matches exact sum"
                     : "R41 aliased in-place BF16 stage 1/2/3 failures preserve inputs intact & unrefilled retry matches exact sum");

        // R41: Final publication failures (stage 4=copy, 5=EventRecord, 6=StreamWaitEvent) on aliased inputs MUST
        // latch needs_input_refill(), refuse unrefilled retry, and succeed cleanly ONLY after clear_fault_and_reset() + refill!
        bool r41_final_pub_ok = true;
        for (int fstage = 4; fstage <= 6 && r41_final_pub_ok; ++fstage) {
            for (int r = 0; r < kNr; ++r) {
                std::vector<float> orig(kN, 2.0f + 0.5f * (float) (r + 1));
                maya::tp::tp_copy_h2d(r, d_in[r], orig.data(), kN * sizeof(float));
            }
            comm.set_test_fail_stripe(0, fstage);
            bool fthrew = false;
            try {
                comm.all_reduce(c_in, d_in, kN);
            } catch (const std::runtime_error &) {
                fthrew = true;
            }
            comm.set_test_fail_stripe(-1, 0);
            const bool latched = comm.needs_input_refill();
            bool retry_refused = false;
            try {
                comm.all_reduce(c_in, d_in, kN);
            } catch (const std::runtime_error &) {
                retry_refused = true;
            }
            comm.clear_fault_and_reset();
            const bool cleared = !comm.needs_input_refill();
            // Refill clean originals and verify retry produces exact 13.0f across all elements & ranks!
            for (int r = 0; r < kNr; ++r) {
                std::vector<float> orig(kN, 2.0f + 0.5f * (float) (r + 1));
                maya::tp::tp_copy_h2d(r, d_in[r], orig.data(), kN * sizeof(float));
            }
            comm.all_reduce(c_in, d_in, kN);
            comm.sync_all();
            max_workers_seen = std::max(max_workers_seen, comm.last_host_sum_workers_used());
            std::vector<float> chk(kN);
            for (int r = 0; r < kNr && r41_final_pub_ok; ++r) {
                maya::tp::tp_copy_d2h(r, chk.data(), d_in[r], kN * sizeof(float));
                for (size_t i = 0; i < kN; ++i) {
                    if (!std::isfinite(chk[i]) || std::fabs(chk[i] - 13.0f) > 0.25f) {
                        r41_final_pub_ok = false;
                        break;
                    }
                }
            }
            if (!fthrew || !latched || !retry_refused || !cleared) r41_final_pub_ok = false;
        }
        check(r41_final_pub_ok && max_workers_seen >= 2,
              use_q8 ? "R41/N10 Q8S512 final-pub stages 4/5/6 latch needs_input_refill, block retry until reset+refill, threaded workers>=2"
                     : "R41/N10 BF16 final-pub stages 4/5/6 latch needs_input_refill, block retry until reset+refill, threaded workers>=2");

        // A05: Keep set_test_fail_retire(true) active during clear_fault_and_reset()!
        //      clear_fault_and_reset() MUST REFUSE reset (throw) and KEEP quarantine until retire stops failing!
        comm.set_test_fail_stripe(1, 2);
        comm.set_test_fail_retire(true);
        bool retire_threw = false;
        try {
            comm.all_reduce(c_in, d_out, kN);
        } catch (const std::runtime_error &) {
            retire_threw = true;
        }
        const bool now_quar = comm.is_quarantined();
        comm.set_test_fail_stripe(-1, 0);

        bool reset_refused_while_failing = false;
        try {
            comm.clear_fault_and_reset();
        } catch (const std::runtime_error &) {
            reset_refused_while_failing = true;
        }
        const bool still_quar_after_refusal = comm.is_quarantined();

        bool refused = false;
        try {
            comm.all_reduce(c_in, d_out, kN);
        } catch (const std::runtime_error &) {
            refused = true;
        }

        // Now clear the retire failure fault; clear_fault_and_reset() succeeds cleanly & full output matches reference!
        comm.set_test_fail_retire(false);
        const uint64_t gen_before_reset = comm.alloc_generation();
        comm.clear_fault_and_reset();
        fill_payload(2.0f);
        comm.all_reduce(c_in, d_out, kN);
        comm.sync_all();
        // N10: Verify EVERY element of post-reset retry against exact 4*2 + (0.25+0.5+0.75+1.0) = 10.5f!
        bool post_reset_vals_ok = true;
        std::vector<float> post_back(kN);
        for (int r = 0; r < kNr && post_reset_vals_ok; ++r) {
            maya::tp::tp_copy_d2h(r, post_back.data(), d_out[r], kN * sizeof(float));
            for (size_t i = 0; i < kN; ++i) {
                if (!std::isfinite(post_back[i]) || std::fabs(post_back[i] - 10.5f) > 0.25f) {
                    post_reset_vals_ok = false;
                    break;
                }
            }
        }
        check(retire_threw && now_quar && reset_refused_while_failing && still_quar_after_refusal && refused &&
                  !comm.is_quarantined() && comm.alloc_generation() == gen_before_reset + 1u && post_reset_vals_ok,
              use_q8 ? "A05/J04/N10 Q8S512 clear_fault_and_reset refuses on drain failure, recovers with exact full output"
                     : "A05/J04/N10 BF16 clear_fault_and_reset refuses on drain failure, recovers with exact full output");
    }

    // A05: Later-rank launch failure in all_reduce_on_streams retires group cleanly and stays consistent.
    {
        ScopedEnv peer_on("MAYA_Q4_GPU_PEER", nullptr);
        q4g_peer_invalidate_all();
        maya::tp::TpA2aCommunicator comm(devs, 4096u, maya::tp::AllReduceMode::P2pA2aCopy);
        std::vector<void *> st(kNr);
        for (int r = 0; r < kNr; ++r) st[r] = comm.stream_handle(r);
        fill_payload(1.0f);
        comm.set_test_fail_launch_rank(2);
        bool launch_threw = false;
        try {
            comm.all_reduce_on_streams(st, c_in, d_out, 256u);
        } catch (const std::runtime_error &) {
            launch_threw = true;
        }
        comm.set_test_fail_launch_rank(-1);
        const bool aborted_tracked = (comm.stats_snapshot().aborted_calls == 1u && comm.stats_snapshot().calls == 0u);
        if (comm.is_quarantined()) comm.clear_fault_and_reset();
        comm.all_reduce_on_streams(st, c_in, d_out, 256u);
        check(launch_threw && aborted_tracked && comm.stats_snapshot().calls == 1u,
              "A05 later-rank launch failure in all_reduce_on_streams retires group cleanly and recovers");
    }

    // d_rs_recv lazy allocation failure at EVERY index 0 .. 2*N - 1 -> zero VRAM leak, clean success after.
    {
        ScopedEnv peer_on("MAYA_Q4_GPU_PEER", nullptr);
        q4g_peer_invalidate_all();
        maya::tp::TpA2aCommunicator comm(devs, 32768u, maya::tp::AllReduceMode::Auto);
        size_t free0[kNr] = {}, tot0 = 0;
        for (int r = 0; r < kNr; ++r) {
            (void) Q4G(SetDevice)(r);
            (void) Q4G(MemGetInfo)(&free0[r], &tot0);
        }
        bool all_idx_clean = true;
        for (int idx = 0; idx < 2 * kNr; ++idx) {
            const std::string idx_s = std::to_string(idx);
            ScopedEnv fail_rs("MAYA_TP_TEST_FAIL_RS_ALLOC_IDX", idx_s.c_str());
            bool threw = false;
            try {
                comm.all_reduce(c_in, d_out, 16384u);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            if (!threw) all_idx_clean = false;
            for (int r = 0; r < kNr; ++r) {
                size_t fr = 0, tt = 0;
                (void) Q4G(SetDevice)(r);
                (void) Q4G(MemGetInfo)(&fr, &tt);
                if (fr != free0[r]) all_idx_clean = false;
            }
        }
        ScopedEnv clear_rs("MAYA_TP_TEST_FAIL_RS_ALLOC_IDX", nullptr);
        fill_payload(1.0f);
        comm.all_reduce(c_in, d_out, 16384u);
        check(all_idx_clean && comm.last_call().algo == maya::tp::ExecutedAlgo::P2pRsAg &&
                  comm.alloc_generation() == 2u,
              "J04/W5 d_rs_recv allocation failure at every index 0..2N-1 leaks 0 bytes and recovers cleanly");
    }

    // Sticky fault latch via set_test_inject_fault -> check_fault latches & quarantines -> clear_fault_and_reset.
    {
        maya::tp::TpA2aCommunicator comm_a(devs, 4096u, maya::tp::AllReduceMode::HostSummerBf16);
        maya::tp::TpA2aCommunicator comm_b(devs, 4096u, maya::tp::AllReduceMode::HostSummerBf16);
        check(comm_a.instance_id() > 0u && comm_b.instance_id() > comm_a.instance_id(),
              "W5/J06 TpA2aCommunicator allocates unique monotonic instance_id per instance");

        comm_a.set_test_inject_fault(1u, 3u, 0u, q4k_tp_algo_barrier);
        maya::tp::BarrierFaultInfo fi{};
        const bool seen    = comm_a.check_fault(&fi);
        const bool quar    = comm_a.is_quarantined();
        bool       refused = false;
        try {
            comm_a.all_reduce(c_in, d_out, 1024u);
        } catch (const std::runtime_error &) {
            refused = true;
        }
        comm_a.clear_fault_and_reset();
        const bool cleared = !comm_a.check_fault(nullptr) && !comm_a.is_quarantined();
        check(seen && fi.faulted && fi.rank == 1u && fi.peer == 3u && fi.algo_id == q4k_tp_algo_barrier && quar &&
                  refused && cleared,
              "W5/J06 sticky fault latch quarantines communicator and refuses work until clear_fault_and_reset");
    }

    for (int r = 0; r < kNr; ++r) {
        maya::tp::tp_dev_free(r, d_in[r]);
        maya::tp::tp_dev_free(r, d_out[r]);
    }
}

void test_w5_a08_c01_ctx_replay_event_transaction() {
    ScopedEnv env_peer("MAYA_Q4_GPU_PEER", "0");
    q4g_ctx_test_set_fail_event_op(0);
    q4g_ctx_test_set_launch_hook(nullptr, nullptr);

    MinimalCtxOps ops(std::vector<int>{ 0 });
    const q4_launch lc = make_launch(0, q4_queue_compute);
    const q4_launch lq = make_launch(0, q4_queue_copy);
    void *          d0 = ops.alloc(0, 256u, q4_mem::device);
    void *          h0 = ops.alloc(0, 256u, q4_mem::host_pinned);
    std::memset(h0, 0x55, 256u);

    ops.graph_begin(lc);
    ops.fill(lc, d0, 0x42, 256u);
    const int ev = ops.event_record(lc);
    const int g  = ops.graph_end(lc);

    // A08: Before first replay, captured event MUST NOT report done!
    check(!ops.event_done(ev) && !ops.replay_event_armed(0) && ops.replay_generation(0) == 0u,
          "A08 captured event_done() returns false before first graph_launch");

    // C01: Inject join EventCreate failure (mode=4) BEFORE first launch (when join_ev is still null) ->
    //      must throw, leave replay disarmed/gen=0, and leak 0 public/private events!
    const int ev_before_create_fail = ops.live_events();
    q4g_ctx_test_set_fail_event_op(4);
    bool create_fail_threw = false;
    try {
        ops.graph_launch(lc, g);
    } catch (const q4::error &) {
        create_fail_threw = true;
    }
    q4g_ctx_test_set_fail_event_op(0);
    check(create_fail_threw && !ops.replay_event_armed(0) && !ops.event_done(ev) &&
              ops.replay_generation(0) == 0u && ops.live_events() == ev_before_create_fail,
          "C01 injected join EventCreate failure leaks 0 events and keeps replay disarmed");

    // A08/N10: Unrelated two-graph G1/G2 counterexample on dev 0:
    //   Launching G2 MUST mark G2's captured event E2 complete WITHOUT marking G1's unlaunched event E1 complete!
    {
        ops.graph_begin(lc);
        ops.fill(lc, d0, 0x24, 256u);
        const int ev_g2 = ops.event_record(lc);
        const int g2    = ops.graph_end(lc);

        ops.graph_launch(lc, g2);
        const bool g2_done_g1_still_pending = ops.event_done(ev_g2) && !ops.event_done(ev);
        ops.event_free(ev_g2);
        ops.graph_free(g2);
        check(g2_done_g1_still_pending,
              "A08/N10 launching unrelated graph G2 never marks unlaunched graph G1's captured event E1 complete");
    }

    // Clean replay of G1 with concurrent copy queue activity.
    const uint64_t gen_before_g1 = ops.replay_generation(0);
    ops.copy(lq, d0, h0, 256u);
    ops.graph_launch(lc, g);
    const uint64_t gen_after_g1 = ops.replay_generation(0);
    check(ops.replay_event_armed(0) && gen_after_g1 == gen_before_g1 + 1u && ops.event_done(ev),
          "W5/A08 clean graph_launch of G1 arms replay_ev, increments replay_generation, event_done(E1)=true");

    // A08 + C01 + N10: Repeat 20 injected failures across modes 1/2/3 -> event_done=false, 0 leaked public
    // events, AND bounded private replay events (live_private_replay_events <= 2)!
    bool all_fail_safe = true;
    const int ev_before_fail = ops.live_events();
    for (int iter = 0; iter < 20; ++iter) {
        const int mode = (iter % 3) + 1;
        q4g_ctx_test_set_fail_event_op(mode);
        bool threw = false;
        try {
            ops.graph_launch(lc, g);
        } catch (const q4::error &) {
            threw = true;
        }
        q4g_ctx_test_set_fail_event_op(0);
        if (!threw || ops.replay_event_armed(0) || ops.event_done(ev) ||
            ops.replay_generation(0) != gen_after_g1 || ops.live_events() != ev_before_fail) {
            all_fail_safe = false;
        }
    }
    const int priv_evs_after_20 = ops.live_private_replay_events();
    check(all_fail_safe && priv_evs_after_20 <= 2,
          "W5/A08/C01/N10 20 injected join/wait/final failures keep event_done=false and private replay events <= 2");

    // A08 / N10: Inspect device_failed_queues_mask(0) DIRECTLY (independently of never-launched graph event!)
    q4g_ctx_test_set_fail_event_op(3);
    bool cross_q_threw = false;
    try {
        ops.graph_launch(lq, g);
    } catch (const q4::error &) {
        cross_q_threw = true;
    }
    q4g_ctx_test_set_fail_event_op(0);
    const uint32_t mask_after_fault = ops.device_failed_queues_mask(0);
    ops.sync(lc);  // unrelated idle compute queue
    const uint32_t mask_after_unrelated_sync = ops.device_failed_queues_mask(0);
    const bool still_not_done_after_unrelated_sync = !ops.event_done(ev);

    // Begin capture on failed queue lq, run clean graph launch on compute queue lc (which skips capturing lq),
    // end capture on lq -> lq's failure bit in device_failed_queues_mask(0) MUST remain set until ops.sync(lq)!
    ops.graph_begin(lq);
    ops.copy(lq, d0, h0, 256u);
    const int ev_skip = ops.event_record(lq);
    ops.graph_launch(lc, g);  // skips capturing queue lq; must NOT wipe lq's failed bit!
    const int g_skip = ops.graph_end(lq);
    const uint32_t mask_after_cap_skip = ops.device_failed_queues_mask(0);
    const bool lq_fail_retained_while_skipped = !ops.event_done(ev_skip);
    ops.sync(lq);  // now drain the failed copy queue cleanly
    const uint32_t mask_after_lq_sync = ops.device_failed_queues_mask(0);
    ops.event_free(ev_skip);
    ops.graph_free(g_skip);
    const uint32_t lq_bit = (1u << q4_queue_copy);
    check(cross_q_threw && (mask_after_fault & lq_bit) != 0u && (mask_after_unrelated_sync & lq_bit) != 0u &&
              (mask_after_cap_skip & lq_bit) != 0u && (mask_after_lq_sync & lq_bit) == 0u &&
              still_not_done_after_unrelated_sync && lq_fail_retained_while_skipped,
          "A08/N10 device_failed_queues_mask independently retains failed copy-queue bit across unrelated sync & capture-skip until lq sync");

    // Clean recovery launch + C01: unexpected EventQuery error (mode=5) throws distinctly in BOTH event_done AND
    // graph_launch recycling (tested while the replay event is still live before its first successful query!).
    const uint64_t gen_before_rec = ops.replay_generation(0);
    ops.graph_launch(lc, g);
    const bool armed_after_rec = ops.replay_event_armed(0) && ops.replay_generation(0) == gen_before_rec + 1u;
    q4g_ctx_test_set_fail_event_op(5);
    bool query_err_done_threw   = false;
    bool query_err_launch_threw = false;
    try {
        (void) ops.event_done(ev);
    } catch (const q4::error &) {
        query_err_done_threw = true;
    }
    try {
        ops.graph_launch(lc, g);
    } catch (const q4::error &) {
        query_err_launch_threw = true;
    }
    q4g_ctx_test_set_fail_event_op(0);
    const bool not_done_after_qerr_launch = !ops.event_done(ev);
    ops.graph_launch(lc, g);
    const bool recovered = armed_after_rec && not_done_after_qerr_launch && ops.event_done(ev);
    check(recovered && query_err_done_threw && query_err_launch_threw,
          "A08/C01 graph_launch recovers after cross-queue fault and EventQuery errors throw distinctly");

    // A08/N10: Concurrent graph_launch + event_done + graph_free race test via launch hook with explicit
    //   checked event_done results (0 UAF / 0 TSan race / 0 unexpected exceptions).
    {
        ops.graph_begin(lc);
        ops.fill(lc, d0, 0x33, 256u);
        const int ev2 = ops.event_record(lc);
        const int g2  = ops.graph_end(lc);

        struct HookCtx {
            std::mutex              mu;
            std::condition_variable cv;
            bool                    entered = false;
            bool                    release = false;
        } hctx;
        auto hook_fn = [](int, int, void * ud) {
            auto * hc = static_cast<HookCtx *>(ud);
            std::unique_lock<std::mutex> lk(hc->mu);
            hc->entered = true;
            hc->cv.notify_all();
            hc->cv.wait(lk, [&]() { return hc->release; });
        };
        q4g_ctx_test_set_launch_hook(hook_fn, &hctx);

        std::atomic<bool> launch_ok{false};
        std::thread launcher([&]() {
            ops.graph_launch(lc, g2);
            launch_ok.store(true, std::memory_order_release);
        });
        {
            std::unique_lock<std::mutex> lk(hctx.mu);
            hctx.cv.wait(lk, [&]() { return hctx.entered; });
        }
        // Concurrently invoke graph_free(g2) AND checked event_done(ev2) while graph_launch is mid-flight!
        std::atomic<bool> free_started{false};
        std::atomic<bool> free_done{false};
        std::atomic<bool> poller_ok{true};
        std::atomic<int>  poller_false_seen{0};
        std::thread freer([&]() {
            free_started.store(true, std::memory_order_release);
            ops.graph_free(g2);
            free_done.store(true, std::memory_order_release);
        });
        std::thread poller([&]() {
            try {
                for (int i = 0; i < 25; ++i) {
                    if (!ops.event_done(ev2)) poller_false_seen.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::yield();
                }
            } catch (...) {
                poller_ok.store(false, std::memory_order_relaxed);
            }
        });
        while (!free_started.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const bool free_serialized = !free_done.load(std::memory_order_acquire);
        {
            std::lock_guard<std::mutex> lk(hctx.mu);
            hctx.release = true;
        }
        hctx.cv.notify_all();
        launcher.join();
        freer.join();
        poller.join();
        q4g_ctx_test_set_launch_hook(nullptr, nullptr);
        const bool ev2_done_after_launch = ops.event_done(ev2);
        ops.event_free(ev2);
        check(launch_ok.load() && free_done.load() && free_serialized && poller_ok.load() &&
                  poller_false_seen.load() > 0 && ev2_done_after_launch,
              "A08/N10 concurrent graph_launch + checked event_done + graph_free serializes cleanly with 0 UAF/races");
    }

    ops.event_free(ev);
    ops.graph_free(g);
    ops.release(0, d0, q4_mem::device);
    ops.release(0, h0, q4_mem::host_pinned);
    check(ops.live_events() == 0 && ops.live_graphs() == 0,
          "W5/A08 final cleanup leaves live_events=0 and live_graphs=0");
}

void test_j01_j02_j13_b06_b08_b09_predicates_and_emu_mla() {
    // J01 & J02: Exact Volta MLA SMEM sizes, 32-byte alignment, and eligibility predicate truth table (incl. B06 upper PTX bound).
    constexpr size_t hy4_lds   = q4k_hy4_mla_volta_tc_lds();
    constexpr size_t glm53_lds = q4a_glm53_mla_volta_tc_lds();
    check(hy4_lds == 79040u && (hy4_lds % 32u) == 0u && glm53_lds == 27776u && (glm53_lds % 32u) == 0u,
          "J01/J02 exact Volta MLA SMEM sizes (hy4=79040B, glm53=27776B) and 32B WMMA alignment");

    const bool elig_ok =
        q4k_hy4_mla_volta_tc_eligible(70, 70, 70, true, false, 98304u, 0u, hy4_lds) &&
        q4k_hy4_mla_volta_tc_eligible(75, 75, 75, false, true, 98304u, 128u, hy4_lds) &&
        q4k_hy4_mla_volta_tc_eligible(75, 75, 70, false, true, 98304u, 128u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(61, 61, 61, true, true, 98304u, 0u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(80, 80, 80, true, true, 163840u, 0u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(86, 86, 86, true, true, 98304u, 0u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(70, 70, 70, false, false, 98304u, 0u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(75, 75, 75, true, false, 98304u, 0u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(75, 0, 75, false, true, 98304u, 0u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(70, 70, 61, true, false, 98304u, 0u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(70, 61, 61, true, false, 98304u, 0u, hy4_lds) &&
        // B06: Reject ptx_version >= max_cc_excl (e.g. SM 80 PTX on SM 75)
        !q4k_hy4_mla_volta_tc_eligible(75, 75, 80, false, true, 98304u, 0u, hy4_lds) &&
        !q4g_cuda_cap_version_ok(70, 70, 80, 70, 80) &&
        !q4k_hy4_mla_volta_tc_eligible(70, 70, 70, true, false, hy4_lds, 64u, hy4_lds) &&
        !q4k_hy4_mla_volta_tc_eligible(70, 70, 70, true, false, 49152u, 0u, hy4_lds);
    check(elig_ok, "J01/B06 q4k_hy4_mla_volta_tc_eligible & q4g_cuda_cap_version_ok truth table incl. upper PTX bound");

    // J13: Narrow tile & fused SwiGLU 11-type Volta SM 70 rollout policy matrix.
    const uint32_t allowed11[] = {
        q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S, q4::T_IQ3_XXS, q4::T_IQ3_S,
        q4::T_MXFP4, q4::T_Q3_K, q4::T_Q4_K, q4::T_Q6_K, q4::T_Q8_0, q4::T_Q4_0
    };
    const uint32_t disallowed[] = {
        q4::T_F32, q4::T_F16, q4::T_BF16, q4::T_Q5_K, q4::T_IQ4_XS, q4::T_IQ1_S,
        q4::T_NVFP4
    };
    bool j13_ok = true;
    for (uint32_t wt : allowed11) {
        if (!q4g_pf_tc_volta_type_ok(wt)) j13_ok = false;
        if (!q4g_pf_tc_volta_narrow_policy(70, false, true, wt, true, true)) j13_ok = false;
        if (q4g_pf_tc_volta_narrow_policy(70, true, true, wt, true, true)) j13_ok = false;
        if (q4g_pf_tc_volta_narrow_policy(70, false, false, wt, true, true)) j13_ok = false;
        if (q4g_pf_tc_volta_narrow_policy(70, false, true, wt, false, true)) j13_ok = false;
        if (q4g_pf_tc_volta_narrow_policy(70, false, true, wt, true, false)) j13_ok = false;
        if (q4g_pf_tc_volta_narrow_policy(75, false, true, wt, true, true)) j13_ok = false;
        if (q4g_pf_tc_volta_narrow_policy(80, false, true, wt, true, true)) j13_ok = false;
        if (!q4g_pf_tc_fused_swiglu_policy(70, false, wt, wt)) j13_ok = false;
        if (q4g_pf_tc_fused_swiglu_policy(70, false, wt, q4::T_F16)) j13_ok = false;
        if (!q4g_pf_tc_fused_swiglu_policy(80, true, wt, wt)) j13_ok = false;
        if (q4g_pf_tc_fused_swiglu_policy(75, false, wt, wt)) j13_ok = false;
    }
    for (uint32_t wt : disallowed) {
        if (q4g_pf_tc_volta_type_ok(wt)) j13_ok = false;
        if (q4g_pf_tc_volta_narrow_policy(70, false, true, wt, true, true)) j13_ok = false;
        if (q4g_pf_tc_fused_swiglu_policy(70, false, wt, wt)) j13_ok = false;
    }
    check(j13_ok, "J13 Volta SM 70 narrow-tile & fused-SwiGLU 11-type rollout + image gating matrix");

    // J15/B08/B09/B12: Host-callable FP32->FP16 overflow clamping, Inf/NaN sanitization, widened int64 kv_cap key mask.
    const uint16_t f16_pos_ovf = q4k_hy4_safe_f32_to_f16(1.0e20f);
    const uint16_t f16_neg_ovf = q4k_hy4_safe_f32_to_f16(-1.0e20f);
    const uint16_t f16_pinf    = q4k_hy4_safe_f32_to_f16(std::numeric_limits<float>::infinity());
    const uint16_t f16_ninf    = q4k_hy4_safe_f32_to_f16(-std::numeric_limits<float>::infinity());
    const uint16_t f16_nan     = q4k_hy4_safe_f32_to_f16(std::numeric_limits<float>::quiet_NaN());
    const uint16_t f16_one     = q4k_hy4_safe_f32_to_f16(1.0f);
    const bool j15_pred_ok =
        f16_pos_ovf == 0x7bffu && f16_neg_ovf == 0xfbffu && f16_pinf == 0x7bffu && f16_ninf == 0xfbffu &&
        f16_nan == 0x0000u && f16_one == 0x3c00u && q4k_hy4_sanitize_f16_bits(0x7c00u) == 0x7bffu &&
        q4k_hy4_sanitize_f16_bits(0xfc00u) == 0xfbffu && q4k_hy4_sanitize_f16_bits(0x7e01u) == 0x0000u &&
        q4k_hy4_sanitize_f16_bits(0x3c00u) == 0x3c00u &&
        !q4k_hy4_mla_key_valid(0, 16, -1, 0, 5, 8) && q4k_hy4_mla_key_valid(0, 16, 0, 0, 5, 8) &&
        q4k_hy4_mla_key_valid(0, 16, 7, 0, 7, 8) && !q4k_hy4_mla_key_valid(0, 16, 8, 0, 10, 8) &&
        !q4k_hy4_mla_key_valid(0, 16, 6, 0, 5, 8) && !q4k_hy4_mla_key_valid(16, 16, 0, 0, 5, 8) &&
        // B08: kv_cap = 1, qpos = 1 -> j=0 valid, j=1 MUST be invalid!
        q4k_hy4_mla_key_valid(1, 2, 0, 0, 1, 1) && !q4k_hy4_mla_key_valid(1, 2, 1, 0, 1, 1) &&
        // B09: Widened int64_t prevents signed pos0 + t overflow!
        !q4k_hy4_mla_key_valid(1, 2, 0, std::numeric_limits<int32_t>::max(), 0, 8);
    check(j15_pred_ok, "J15/B08/B09/B12 FP16 saturation/sanitization and widened kv_cap=1 / overflow key mask");

    // B08 / B09 / J15 live CPU-EMU MLA execution:
    //   dispatch validation (+pos0 overflow), kv_cap=1 masking, exact analytical sink-only formula,
    //   1e38f scale overflow score guard, NaN/Inf sink sanitization, and negative device d_pos guard.
    {
        constexpr int H = 2, T = 2, KL = 32, ROT = 8, KM = KL + ROT, CAP = 4;
        std::vector<float> q_buf((size_t) T * H * KM, 1.0f);
        std::vector<float> kv_buf((size_t) CAP * KM, 0.5f);
        std::vector<float> out_buf((size_t) T * H * KL, -999.0f);

        auto make_mla = [&]() {
            q4a_hy4 a{};
            a.op         = q4_hy4_mla_attn;
            a.T          = T;
            a.H          = H;
            a.KL         = KL;
            a.ROT        = ROT;
            a.KM         = KM;
            a.kv_cap     = CAP;
            a.pos0       = 0;
            a.kv_fmt     = 0;
            a.attn_scale = 1.0f / std::sqrt((float) KM);
            a.x          = q_buf.data();
            a.state      = kv_buf.data();
            a.out        = out_buf.data();
            return a;
        };

        // Bad attn_scale (NaN / negative), negative pos0, negative ROT, and signed pos0 + T overflow must throw.
        bool bad_args_rejected = true;
        {
            q4a_hy4 bad = make_mla();
            bad.attn_scale = std::numeric_limits<float>::quiet_NaN();
            try { q4g_hy4_ext(nullptr, bad, false, false); bad_args_rejected = false; } catch (const q4::error &) {}
            bad = make_mla();
            bad.attn_scale = -1.0f;
            try { q4g_hy4_ext(nullptr, bad, false, false); bad_args_rejected = false; } catch (const q4::error &) {}
            bad = make_mla();
            bad.pos0 = -1;
            try { q4g_hy4_ext(nullptr, bad, false, false); bad_args_rejected = false; } catch (const q4::error &) {}
            bad = make_mla();
            bad.ROT = -1;
            try { q4g_hy4_ext(nullptr, bad, false, false); bad_args_rejected = false; } catch (const q4::error &) {}
            bad = make_mla();
            bad.pos0 = std::numeric_limits<int32_t>::max() - 1;
            try { q4g_hy4_ext(nullptr, bad, false, false); bad_args_rejected = false; } catch (const q4::error &) {}
        }
        check(bad_args_rejected, "J15/B09 q4g_hy4_ext rejects NaN/negative attn_scale, negative pos0/ROT, and pos0+T overflow");

        // B08/N10: kv_cap = 2 with competing keys + sink + poison slot 2 (distinguishes masking from clamping!).
        // Token 1 (pos=1) sees keys 0 (val=2.0) and 1 (val=-3.0); pos0=1 -> token 1 (pos=2) MUST mask out j=2
        // (poison=-9999.0f) rather than clamping j=2 -> j=1 (which would double-count key 1!).
        {
            std::vector<float> kv_cap2(3u * KM, -9999.0f);
            for (int d = 0; d < KM; ++d) {
                kv_cap2[(size_t) d]          = 2.0f;
                kv_cap2[(size_t) (KM + d)]   = -3.0f;
            }
            std::fill(q_buf.begin(), q_buf.end(), 0.25f);
            std::fill(out_buf.begin(), out_buf.end(), -777.0f);
            std::vector<float> sink2 = { 1.0f, 3.0f };
            q4a_hy4 c2 = make_mla();
            c2.kv_cap  = 2;
            c2.pos0    = 1;  // t=0: pos=1 (keys 0,1); t=1: pos=2 (j=2 MUST be masked, still keys 0,1 only!)
            c2.state   = kv_cap2.data();
            c2.w       = sink2.data();
            q4g_hy4_ext(nullptr, c2, false, false);
            const double sc0 = (double) KM * 0.25 * 2.0 / std::sqrt((double) KM);
            const double sc1 = (double) KM * 0.25 * (-3.0) / std::sqrt((double) KM);
            bool cap2_ok = true;
            for (int t = 0; t < T && cap2_ok; ++t) {
                for (int h = 0; h < H && cap2_ok; ++h) {
                    const double sh = (double) sink2[(size_t) h];
                    const double m  = std::max({ sc0, sc1, sh });
                    const double w0 = std::exp(sc0 - m);
                    const double w1 = std::exp(sc1 - m);
                    const double ws = std::exp(sh - m);
                    const float  exp_v = (float) ((w0 * 2.0 + w1 * (-3.0)) / (w0 + w1 + ws));
                    for (int d = 0; d < KL; ++d) {
                        const float got = out_buf[(size_t) (t * H + h) * KL + (size_t) d];
                        if (!std::isfinite(got) || std::fabs(got - exp_v) > 1e-4f) {
                            cap2_ok = false;
                            break;
                        }
                    }
                }
            }
            check(cap2_ok, "B08/N10 CPU-EMU MLA kv_cap=2 competing keys + sink masks out-of-cap j=2 without clamping");
        }

        // B09/N10: Extreme scale overflow (dot * 1e38f => +Inf) + NaN/Inf sink sanitization -> MUST output EXACT 0.0f
        // (NOT untouched finite sentinel -999.0f!), plus negative device d_pos AND d_pos = INT32_MAX overflow!
        {
            std::fill(q_buf.begin(), q_buf.end(), 100.0f);
            std::fill(kv_buf.begin(), kv_buf.end(), 100.0f);
            std::fill(out_buf.begin(), out_buf.end(), -999.0f);
            std::vector<float> bad_sink = { std::numeric_limits<float>::quiet_NaN(),
                                            std::numeric_limits<float>::infinity() };
            q4a_hy4 ovf    = make_mla();
            ovf.attn_scale = 1.0e38f;
            ovf.w          = bad_sink.data();
            q4g_hy4_ext(nullptr, ovf, false, false);
            bool ovf_exact_zero = true;
            for (float v : out_buf) {
                if (!std::isfinite(v) || v != 0.0f) ovf_exact_zero = false;
            }
            int32_t neg_pos = -5;
            std::fill(out_buf.begin(), out_buf.end(), -999.0f);
            q4a_hy4 np = make_mla();
            np.d_pos   = &neg_pos;
            q4g_hy4_ext(nullptr, np, false, false);
            bool neg_pos_safe = true;
            for (float v : out_buf) {
                if (!std::isfinite(v) || v != 0.0f) neg_pos_safe = false;
            }
            // Device d_pos = INT32_MAX: t=1 computes (int64_t)INT32_MAX + 1 (no signed wrap to negative!),
            // safely clamps to kv_cap - 1 and matches exact reference!
            int32_t max_pos = std::numeric_limits<int32_t>::max();
            std::fill(q_buf.begin(), q_buf.end(), 0.5f);
            std::fill(kv_buf.begin(), kv_buf.end(), 2.0f);
            std::fill(out_buf.begin(), out_buf.end(), -999.0f);
            q4a_hy4 mp = make_mla();
            mp.d_pos   = &max_pos;
            q4g_hy4_ext(nullptr, mp, false, false);
            bool max_pos_ok = true;
            for (float v : out_buf) {
                if (!std::isfinite(v) || std::fabs(v - 2.0f) > 1e-4f) max_pos_ok = false;
            }
            check(ovf_exact_zero && neg_pos_safe && max_pos_ok,
                  "B09/N10 CPU-EMU MLA 1e38f overflow + NaN/Inf sink yields exact 0.0f; negative & INT32_MAX d_pos exact");
        }

        // B09/J15: Indexed mode all-masked (exact 0) + exact analytical sink-only check (< 1e-5 tolerance!).
        {
            std::vector<int32_t> sel_idx(T * 4, -1);
            std::vector<int32_t> sel_nk(T, 0);
            std::vector<float>   sink(H, 0.0f);
            std::fill(q_buf.begin(), q_buf.end(), 1.0f);
            std::fill(kv_buf.begin(), kv_buf.end(), 2.0f);
            std::fill(out_buf.begin(), out_buf.end(), -999.0f);
            q4a_hy4 masked = make_mla();
            masked.mode    = 1;
            masked.ldk     = 4;
            masked.sel_idx = sel_idx.data();
            masked.sel_nk  = sel_nk.data();
            masked.w       = sink.data();
            q4g_hy4_ext(nullptr, masked, false, false);
            bool masked_zero = true;
            for (float v : out_buf) {
                if (!std::isfinite(v) || std::fabs(v) > 1e-6f) masked_zero = false;
            }
            // Sink + 1 valid key at idx=0:
            // q=1.0, k=2.0 across KM=40 dims -> dot = 80.0; score = 80.0 / sqrt(40); sink = 5.0;
            // exact expected weight w0 = exp(score - m) / (exp(score - m) + exp(sink - m)), out = w0 * 2.0.
            sel_idx[0] = 0;
            sel_idx[4] = 0;
            sel_nk[0]  = 1;
            sel_nk[1]  = 1;
            sink[0]    = 5.0f;
            sink[1]    = 14.0f;  // distinct sink per head so both heads check non-trivial weights!
            q4g_hy4_ext(nullptr, masked, false, false);
            const double score = (double) KM * 2.0 / std::sqrt((double) KM);
            bool sink_exact = true;
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h) {
                    const double sh  = (double) sink[(size_t) h];
                    const double m   = std::max(score, sh);
                    const double w0  = std::exp(score - m) / (std::exp(score - m) + std::exp(sh - m));
                    const float  exp_v = (float) (w0 * 2.0);
                    for (int d = 0; d < KL; ++d) {
                        const float got = out_buf[(size_t) (t * H + h) * KL + (size_t) d];
                        if (!std::isfinite(got) || std::fabs(got - exp_v) > 1e-5f) sink_exact = false;
                    }
                }
            }
            check(masked_zero && sink_exact,
                  "J15/B09 CPU-EMU MLA all-masked (exact 0) and sink+key match exact analytical softmax (<1e-5)");

            // B09: Explicit has_valid_key online softmax (zero -FLT_MAX*0.5f / -1e30f sentinel suppression):
            //   1) Direct helper test with score = -2e38f and no sink -> weight 1 (new_m = -2e38f, alpha = 0).
            //   2) Live CPU-EMU MLA with single valid key having score = -1e38f (via RoPE tail) & value = 2.0f ->
            //      produces exact finite 2.0f instead of being suppressed to 0!
            float nm = 0.0f, al = 0.0f;
            q4k_hy4_online_softmax_step(false, 0.0f, true, -2.0e38f, nm, al);
            const bool step1_ok = (nm == -2.0e38f && al == 0.0f);
            float nm2 = 0.0f, al2 = 0.0f;
            q4k_hy4_online_softmax_step(true, nm, false, 0.0f, nm2, al2);
            const bool step2_ok = (nm2 == -2.0e38f && al2 == 1.0f);

            std::fill(q_buf.begin(), q_buf.end(), 0.0f);
            std::fill(kv_buf.begin(), kv_buf.end(), 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h) {
                    q_buf[(size_t) (t * H + h) * KM + (size_t) (KM - 1)] = -1.0e19f;
                }
            }
            for (int d = 0; d < KL; ++d) kv_buf[(size_t) d] = 2.0f;
            kv_buf[(size_t) (KM - 1)] = 1.0e19f;
            std::fill(out_buf.begin(), out_buf.end(), -999.0f);
            q4a_hy4 neg_ext = make_mla();
            neg_ext.kv_cap     = 1;
            neg_ext.attn_scale = 1.0f;
            neg_ext.w          = nullptr;  // no sink
            q4g_hy4_ext(nullptr, neg_ext, false, false);
            bool extreme_neg_ok = true;
            for (float v : out_buf) {
                if (!std::isfinite(v) || std::fabs(v - 2.0f) > 1e-4f) extreme_neg_ok = false;
            }
            check(step1_ok && step2_ok && extreme_neg_ok,
                  "B09 explicit has_valid_key preserves -2e38f / -1e38f single-key softmax weight=1 without sentinel drop");
        }

        // B09 / N10: Exhaustive reference parity across ALL 3 selectable MLA paths (scalar, decode_fast, decode_splitk)
        // for KL=512 across F32 (kv_fmt=0), F16 (kv_fmt=1), and Q8 (kv_fmt=3) INCLUDING partial Q8 rotary tails
        // (ROT=2 and ROT=3!), device d_pos=INT32_MAX overflow, invalid sel_idx (-1, kv_cap), zero mass, and -1e38f key!
        {
            constexpr int kH   = 4;
            constexpr int kT   = 1;
            constexpr int kKL  = 512;
            constexpr int kCap = 6;
            std::vector<float> split_scratch((size_t) kT * kH * 32u * 516u, 0.0f);

            auto ref_mla = [&](const std::vector<float> & q, const std::vector<float> & kv_f32, int rot, int cap,
                               int mode, const int32_t * sel_idx, const int32_t * sel_nk, int ldk, const float * sink,
                               int64_t pos0, float scale, std::vector<float> & out_ref) {
                const int kr = kKL + rot;
                out_ref.assign((size_t) kT * kH * kKL, 0.0f);
                for (int t = 0; t < kT; ++t) {
                    const int64_t pos = pos0 + (int64_t) t;
                    int64_t lo = 0, nk = 0;
                    if (mode == 1) {
                        nk = std::min<int64_t>(std::max<int64_t>(sel_nk[t], 0), ldk);
                    } else if (pos0 >= 0 && pos >= 0) {
                        const int64_t hi = std::min<int64_t>(pos, (int64_t) cap - 1);
                        nk = (hi >= 0) ? (hi + 1) : 0;
                    }
                    for (int h = 0; h < kH; ++h) {
                        const float * qh = q.data() + ((size_t) t * kH + (size_t) h) * (size_t) kr;
                        bool has_m = (sink != nullptr && std::isfinite(sink[h]));
                        double m = has_m ? (double) sink[h] : -1e300;
                        double denom = has_m ? 1.0 : 0.0;
                        std::vector<double> acc((size_t) kKL, 0.0);
                        for (int64_t idx = 0; idx < nk; ++idx) {
                            const int64_t j = (mode == 1) ? (int64_t) sel_idx[(size_t) t * ldk + (size_t) idx] : (lo + idx);
                            if (j < 0 || j >= cap) continue;
                            const float * krow = kv_f32.data() + (size_t) j * (size_t) kr;
                            double dot = 0.0;
                            for (int d = 0; d < kr; ++d) dot += (double) qh[d] * (double) krow[d];
                            const float sc_f = (float) (dot * (double) scale);
                            if (!std::isfinite(sc_f)) continue;
                            const double sc = (double) sc_f;
                            double alpha = 1.0, wj = 0.0;
                            if (!has_m) {
                                has_m = true; m = sc; denom = 1.0; alpha = 0.0; wj = 1.0;
                            } else if (sc > m) {
                                alpha = std::exp(m - sc); m = sc; denom = denom * alpha + 1.0; wj = 1.0;
                            } else {
                                wj = std::exp(sc - m); denom += wj;
                            }
                            for (int d = 0; d < kKL; ++d) acc[(size_t) d] = acc[(size_t) d] * alpha + wj * (double) krow[d];
                        }
                        float * oh = out_ref.data() + ((size_t) t * kH + (size_t) h) * (size_t) kKL;
                        if (has_m && denom > 0.0 && std::isfinite(denom)) {
                            for (int d = 0; d < kKL; ++d) oh[d] = (float) (acc[(size_t) d] / denom);
                        }
                    }
                }
            };

            bool all_paths_ok = true;
            // Test ROT=3 (partial Q8 rotary group < 4!) and ROT=64 (batched Q8 path!) across F32, F16, Q8 and ALL 3 paths!
            for (int rot : { 2, 3, 64 }) {
                const int kr = kKL + rot;
                std::vector<float> q((size_t) kT * kH * (size_t) kr);
                for (size_t i = 0; i < q.size(); ++i) q[i] = 0.05f * (float) ((int) (i % 11u) - 5);
                std::vector<float> kv_f32((size_t) kCap * (size_t) kr);
                for (int j = 0; j < kCap; ++j) {
                    for (int d = 0; d < kr; ++d) {
                        kv_f32[(size_t) j * (size_t) kr + (size_t) d] =
                            0.125f * (float) (((j * 7 + d) % 9) - 4);
                    }
                }
                std::vector<uint16_t> kv_f16(kv_f32.size());
                std::vector<float>    kv_f16_deq(kv_f32.size());
                for (size_t i = 0; i < kv_f32.size(); ++i) {
                    kv_f16[i]     = q4::fp32_to_fp16(kv_f32[i]);
                    kv_f16_deq[i] = q4::fp16_to_fp32(kv_f16[i]);
                }
                const size_t q8_str = q4hy4_q8_stride(kr);
                std::vector<uint8_t> kv_q8((size_t) kCap * q8_str, 0u);
                std::vector<float>   kv_q8_deq(kv_f32.size(), 0.0f);
                const uint16_t sc16_l = q4::fp32_to_fp16(0.125f);
                const uint16_t sc16_r = ((kr & 3) == 0) ? q4::fp32_to_fp16(0.25f) : sc16_l;
                const float    rsc_l  = q4::fp16_to_fp32(sc16_l);
                const float    rsc_r  = q4::fp16_to_fp32(sc16_r);
                for (int j = 0; j < kCap; ++j) {
                    uint8_t * row = kv_q8.data() + (size_t) j * q8_str;
                    row[kr + 0] = (uint8_t) (sc16_l & 0xffu);
                    row[kr + 1] = (uint8_t) (sc16_l >> 8);
                    if ((kr & 3) == 0) {
                        row[kr + 2] = (uint8_t) (sc16_r & 0xffu);
                        row[kr + 3] = (uint8_t) (sc16_r >> 8);
                    }
                    for (int d = 0; d < kr; ++d) {
                        const int8_t qi = (int8_t) (((j * 13 + d * 3) % 15) - 7);
                        row[d] = (uint8_t) qi;
                        kv_q8_deq[(size_t) j * (size_t) kr + (size_t) d] = (float) (int) qi * ((d < kKL) ? rsc_l : rsc_r);
                    }
                }
                std::vector<float> sink = { 0.5f, -0.5f, 1.25f, std::numeric_limits<float>::quiet_NaN() };
                const float scale = 1.0f / std::sqrt((float) kr);
                // Indexed mode mixing valid keys (0, 3, 5) with invalid indices (-1, kCap)!
                int32_t sel_idx[6] = { -1, 0, kCap, 3, 5, -9 };
                int32_t sel_nk[1]  = { 6 };

                for (int kv_fmt : { 0, 1, 3 }) {
                    const std::vector<float> & kv_ref_src = (kv_fmt == 0) ? kv_f32 : (kv_fmt == 1 ? kv_f16_deq : kv_q8_deq);
                    const float * state_ptr = (kv_fmt == 0) ? kv_f32.data()
                                            : (kv_fmt == 1 ? reinterpret_cast<const float *>(kv_f16.data())
                                                           : reinterpret_cast<const float *>(kv_q8.data()));
                    std::vector<float> exp_idx_out, exp_max_out;
                    ref_mla(q, kv_ref_src, rot, kCap, 1, sel_idx, sel_nk, 6, sink.data(), 0, scale, exp_idx_out);
                    ref_mla(q, kv_ref_src, rot, kCap, 0, nullptr, nullptr, 0, sink.data(),
                            (int64_t) std::numeric_limits<int32_t>::max(), scale, exp_max_out);

                    // Run ALL 3 selectable paths: path=0 scalar, path=1 decode_fast, path=2 decode_splitk!
                    for (int path = 0; path < 3; ++path) {
                        std::vector<float> got((size_t) kT * kH * kKL, -999.0f);
                        q4a_hy4 a{};
                        a.op         = q4_hy4_mla_attn;
                        a.T          = kT;
                        a.H          = kH;
                        a.KL         = kKL;
                        a.ROT        = rot;
                        a.KM         = kr;
                        a.kv_cap     = kCap;
                        a.kv_fmt     = kv_fmt;
                        a.attn_scale = scale;
                        a.x          = q.data();
                        a.state      = const_cast<float *>(state_ptr);
                        a.w          = sink.data();
                        a.out        = got.data();
                        a.scratch    = (path == 2) ? split_scratch.data() : nullptr;
                        const size_t sk_bytes = (path == 2) ? (split_scratch.size() * sizeof(float)) : 0u;

                        // (a) Indexed mode with invalid sel_idx (-1, kCap) + NaN sink on head 3!
                        a.mode    = 1;
                        a.ldk     = 6;
                        a.sel_idx = sel_idx;
                        a.sel_nk  = sel_nk;
                        q4g_hy4_ext(nullptr, a, /*fast_mode=*/(path > 0), false, sk_bytes);
                        for (size_t i = 0; i < got.size(); ++i) {
                            if (!std::isfinite(got[i]) || std::fabs(got[i] - exp_idx_out[i]) > 2e-3f) {
                                all_paths_ok = false;
                                break;
                            }
                        }

                        // (b) Device d_pos = INT32_MAX overflow check!
                        int32_t dpos_max = std::numeric_limits<int32_t>::max();
                        std::fill(got.begin(), got.end(), -999.0f);
                        a.mode    = 0;
                        a.d_pos   = &dpos_max;
                        a.sel_idx = nullptr;
                        a.sel_nk  = nullptr;
                        q4g_hy4_ext(nullptr, a, /*fast_mode=*/(path > 0), false, sk_bytes);
                        for (size_t i = 0; i < got.size(); ++i) {
                            if (!std::isfinite(got[i]) || std::fabs(got[i] - exp_max_out[i]) > 2e-3f) {
                                all_paths_ok = false;
                                break;
                            }
                        }

                        // (c) Zero mass (all indices invalid & no sink) -> exact 0.0f!
                        int32_t all_bad_idx[2] = { -1, kCap };
                        int32_t all_bad_nk[1]  = { 2 };
                        std::fill(got.begin(), got.end(), -999.0f);
                        a.mode    = 1;
                        a.d_pos   = nullptr;
                        a.w       = nullptr;
                        a.ldk     = 2;
                        a.sel_idx = all_bad_idx;
                        a.sel_nk  = all_bad_nk;
                        q4g_hy4_ext(nullptr, a, /*fast_mode=*/(path > 0), false, sk_bytes);
                        for (float v : got) {
                            if (v != 0.0f) { all_paths_ok = false; break; }
                        }

                        // (d) Extreme negative single-key score (-1e38f) on F32 -> exact weight 1 (value = 2.0f)!
                        if (kv_fmt == 0 && rot == 64) {
                            std::vector<float> q_neg((size_t) kT * kH * (size_t) kr, 0.0f);
                            std::vector<float> kv_neg((size_t) kr, 0.0f);
                            for (int h = 0; h < kH; ++h) q_neg[(size_t) h * (size_t) kr + (size_t) (kr - 1)] = -1.0e19f;
                            for (int d = 0; d < kKL; ++d) kv_neg[(size_t) d] = 2.0f;
                            kv_neg[(size_t) (kr - 1)] = 1.0e19f;
                            std::fill(got.begin(), got.end(), -999.0f);
                            q4a_hy4 an     = a;
                            an.mode        = 0;
                            an.kv_cap      = 1;
                            an.pos0        = 0;
                            an.attn_scale  = 1.0f;
                            an.x           = q_neg.data();
                            an.state       = kv_neg.data();
                            an.w           = nullptr;
                            an.sel_idx     = nullptr;
                            an.sel_nk      = nullptr;
                            q4g_hy4_ext(nullptr, an, /*fast_mode=*/(path > 0), false, sk_bytes);
                            for (float v : got) {
                                if (!std::isfinite(v) || std::fabs(v - 2.0f) > 1e-4f) { all_paths_ok = false; break; }
                            }
                        }
                    }
                }
            }
            check(all_paths_ok,
                  "B09/N10 ALL 3 selectable MLA paths (scalar/decode_fast/splitk) x F32/F16/Q8(ROT=2,3,64) match ref + edge cases");
        }
    }
}

void test_r5_closure_discriminators() {
    ScopedEnv peer_on("MAYA_Q4_GPU_PEER", nullptr);
    q4g_peer_invalidate_all();

    // 1. A03 (P0!): Paired src+dst endpoint watches on BOTH staged copy_peer slab AND direct copy_peer dst alloc:
    //    delaying dst stream while src stream is idle MUST prevent q4g_ctx_reclaim_quarantined_resources() from
    //    freeing until dst stream retires!
    {
        q4g_ctx_test_clear_delay_stream_queries();
        (void) q4g_ctx_reclaim_quarantined_resources();
        {
            MinimalCtxOps owner_a(std::vector<int>{ 0, 1 });
            constexpr size_t kBytes = 4096u;
            void * a0 = owner_a.alloc(0, kBytes, q4_mem::device);
            void * a1 = owner_a.alloc(1, kBytes, q4_mem::device);
            void * s_dst = owner_a.stream(q4_launch{ 1, q4_queue_compute });
            // Force staged peer path with failed completion record + failed dst drain (mode 6)!
            q4g_peer_edge_caps staged_only{};
            staged_only.probed      = true;
            staged_only.copy_probed = true;
            staged_only.copy_ok     = false;
            staged_only.ctx_gen     = q4g_peer_context_generation();
            (void) q4g_peer_set_edge(0, 1, staged_only);
            q4g_ctx_test_set_fail_stage_op(6);
            bool cp_threw = false;
            try {
                owner_a.copy_peer(1, a1, 0, a0, kBytes);
            } catch (const q4::error &) {
                cp_threw = true;
            }
            q4g_ctx_test_set_fail_stage_op(0);
            // Hold dst compute stream NOT ready while src stream is idle!
            q4g_ctx_test_set_delay_stream_query(s_dst, true);
            owner_a.release(1, a1, q4_mem::device);
            owner_a.release(0, a0, q4_mem::device);
            const uint64_t q_held = q4g_ctx_quarantined_resource_count();
            const size_t   r_held = q4g_ctx_reclaim_quarantined_resources();
            q4g_ctx_test_set_delay_stream_query(s_dst, false);
            const size_t   r_rel  = q4g_ctx_reclaim_quarantined_resources();
            check(cp_threw && q_held > 0u && r_held == 0u && r_rel > 0u,
                  "A03 paired src+dst watch blocks reclaim while dst stream is delayed even when src stream is idle");
        }
        q4g_ctx_test_clear_delay_stream_queries();
        (void) q4g_ctx_reclaim_quarantined_resources();
        q4g_peer_invalidate_all();
    }

    // 2. A06 (P0!): Staged capture mismatch emits ZERO capture nodes; non-staged serial capture mismatch rolls
    //    back provisional plan & quarantines; timed-out preflight round latches quarantine so retried rank 0
    //    cannot pair with late rank 1!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 4096u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_graph_barrier_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 1024u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 1024u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 1024u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 1024u * sizeof(float))) };
        q4g_stream_t st[2] = { reinterpret_cast<q4g_stream_t>(comm.stream_handle(0)),
                               reinterpret_cast<q4g_stream_t>(comm.stream_handle(1)) };

        // 2a. Staged capture mismatch -> 0 capture nodes emitted!
        for (int r = 0; r < 2; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamBeginCapture)(st[r], Q4G(StreamCaptureModeRelaxed)));
        }
        const uint64_t l0 = comm.gpu_launch_count();
        const uint64_t gg = comm.begin_rank_group(true);
        comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0], d_out[0], 256u, 0u, nullptr, gg);
        bool staged_cap_mismatch = false;
        try {
            comm.graph_barrier_all_reduce_rank(1, st[1], d_in[1], d_out[1], 512u, 0u, nullptr, gg);
        } catch (const std::invalid_argument &) {
            staged_cap_mismatch = true;
        }
        comm.end_rank_group(gg);
        const uint64_t l1 = comm.gpu_launch_count();
        for (int r = 0; r < 2; ++r) {
            q4g_graph_t g = nullptr;
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamEndCapture)(st[r], &g));
            if (g) (void) Q4G(GraphDestroy)(g);
        }

        // 2b. Non-staged serial capture mismatch -> drops provisional plan & quarantines!
        for (int r = 0; r < 2; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamBeginCapture)(st[r], Q4G(StreamCaptureModeRelaxed)));
        }
        comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0], d_out[0], 256u, 0u, nullptr);
        bool serial_cap_mismatch = false;
        try {
            comm.graph_barrier_all_reduce_rank(1, st[1], d_in[1], d_out[1], 512u, 0u, nullptr);
        } catch (const std::invalid_argument &) {
            serial_cap_mismatch = true;
        }
        const bool serial_quar = comm.is_quarantined();
        for (int r = 0; r < 2; ++r) {
            q4g_graph_t g = nullptr;
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamEndCapture)(st[r], &g));
            if (g) (void) Q4G(GraphDestroy)(g);
        }
        comm.clear_fault_and_reset();

        // 2c. Live preflight timeout latches quarantine -> retried rank 0 CANNOT pair with late rank 1!
        comm.test_enable_device_sync_emu();
        ScopedEnv short_to("MAYA_TP_P2P_PROBE_TIMEOUT_MS", "50");
        bool r0_timed_out = false;
        try {
            comm.all_reduce_rank_on_stream(0, st[0], d_in[0], d_out[0], 256u);
        } catch (const std::runtime_error &) {
            r0_timed_out = true;
        }
        const bool quar_after_to = comm.is_quarantined();
        bool r0_retry_refused = false, late_r1_refused = false;
        try {
            comm.all_reduce_rank_on_stream(0, st[0], d_in[0], d_out[0], 256u);
        } catch (const std::runtime_error &) {
            r0_retry_refused = true;
        }
        try {
            comm.all_reduce_rank_on_stream(1, st[1], d_in[1], d_out[1], 256u);
        } catch (const std::runtime_error &) {
            late_r1_refused = true;
        }

        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(staged_cap_mismatch && l1 == l0 && serial_cap_mismatch && serial_quar &&
                  r0_timed_out && quar_after_to && r0_retry_refused && late_r1_refused,
              "A06 staged capture mismatch emits 0 nodes; serial mismatch quarantines; preflight timeout blocks late-rank pairing");
    }

    // 3. N05 (P0!): Closed barrier step rejects live submission even for offset 0/unused offset; stream-switch
    //    wait failure aborts cleanly on first failure without publishing stream history!
    {
        std::vector<int> devs2 = { 0, 1 };
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        q4g_stream_t alt_s = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&alt_s, Q4G(StreamNonBlocking)));
        bool     closed_off0_rej = false, closed_off1_rej = false, sw_fail_threw = false, sw_quar = false;
        uint64_t sw_before = 0u, sw_after = 0u;
        {
            maya::tp::TpA2aCommunicator comm(devs2, 4096u, maya::tp::AllReduceMode::Auto);
            comm.test_enable_graph_barrier_emu();
            std::vector<void *> st = { comm.stream_handle(0), comm.stream_handle(1) };

            comm.graph_barrier_begin_step(st, 4u);
            comm.flush_rank_accounting(false, 0u, 0u);  // closes step & clears bar_step_stride!
            try {
                comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0], d_out[0], 64u, 0u, nullptr);
            } catch (const std::invalid_argument &) {
                closed_off0_rej = true;
            }
            comm.clear_fault_and_reset();  // A06: uncoordinated invalid live arrival quarantined comm
            comm.graph_barrier_begin_step(st, 4u);
            comm.flush_rank_accounting(false, 0u, 0u);
            try {
                comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0], d_out[0], 64u, 1u, nullptr);
            } catch (const std::invalid_argument &) {
                closed_off1_rej = true;
            }
            comm.clear_fault_and_reset();

            // Stream-switch failure on rank 0 before launch 0 MUST abort & quarantine (not skip abort when launched==0)!
            // Establish unflushed rank stream history on st[0..1] via a live device_sync step (bar_step_open stays false),
            // then switch rank 0 to alt_s inside graph_barrier_begin_step(st_alt, 2u) with injected stream-switch failure!
            comm.test_enable_device_sync_emu();
            comm.test_preseed_sync_flags_emu(1u);
            comm.test_preseed_sync_commit_emu(1u, true, true);
            {
                const uint64_t gg = comm.begin_rank_group(false);
                comm.all_reduce_rank_on_stream(0, st[0], d_in[0], d_out[0], 64u, nullptr, gg);
                comm.all_reduce_rank_on_stream(1, st[1], d_in[1], d_out[1], 64u, nullptr, gg);
                comm.end_rank_group(gg);
            }
            sw_before = comm.rank_stream_switch_count();
            comm.set_test_fail_stream_switch(true);
            std::vector<void *> st_alt = { alt_s, st[1] };
            try {
                comm.graph_barrier_begin_step(st_alt, 2u);
            } catch (const std::runtime_error &) {
                sw_fail_threw = true;
            }
            sw_quar  = comm.is_quarantined();
            sw_after = comm.rank_stream_switch_count();
        }
        (void) Q4G(SetDevice)(0);
        (void) Q4G(StreamDestroy)(alt_s);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(closed_off0_rej && closed_off1_rej && sw_fail_threw && sw_quar && sw_after == sw_before,
              "N05 closed barrier step rejects live off 0/1; stream-switch wait failure aborts before launch 0 without publishing history");
    }

    // 4. R42 (P0!): Communicator teardown quarantine includes unretired external caller streams (NOT just idle
    //    internal managed streams!) -> delayed external stream blocks reclamation until released!
    {
        (void) maya::tp::q4g_tp_reclaim_quarantined_resources();
        std::vector<int> devs2 = { 0, 1 };
        q4g_stream_t ext_s0 = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ext_s0, Q4G(StreamNonBlocking)));
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        const uint64_t q0 = maya::tp::q4g_tp_quarantined_resource_count();
        {
            maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
            std::vector<void *> ext_st = { ext_s0, comm.stream_handle(1) };
            std::vector<const float *> cin = { d_in[0], d_in[1] };
            std::vector<float *>       cou = { d_out[0], d_out[1] };
            comm.all_reduce_on_streams(ext_st, cin, cou, 256u);
            comm.set_test_fail_retire(true);
            comm.set_test_delay_ext_stream_reclaim(ext_s0, true);
        }  // dtor sees failed retire -> quarantines communicator WITH ext_watch_ev bound to ext_s0!
        const uint64_t q1 = maya::tp::q4g_tp_quarantined_resource_count();
        const size_t   r_while_ext_busy = maya::tp::q4g_tp_reclaim_quarantined_resources();
        // Release external stream delay -> checked reclaim now frees cleanly!
        {
            maya::tp::TpA2aCommunicator tmp_ctl(devs2, 64u, maya::tp::AllReduceMode::HostSummerBf16);
            tmp_ctl.set_test_delay_ext_stream_reclaim(ext_s0, false);
        }
        const size_t   r_after_ext_done = maya::tp::q4g_tp_reclaim_quarantined_resources();
        (void) Q4G(SetDevice)(0);
        (void) Q4G(StreamDestroy)(ext_s0);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(q1 > q0 && r_while_ext_busy == 0u && r_after_ext_done >= 1u,
              "R42 communicator quarantine tracks external caller streams & blocks reclaim while external stream is busy");
    }

    // 5. R43 (P0!): Two concurrent rank threads parked at fault-poll barrier with live captured graph + 1 injected
    //    fault -> serialised first fault observation, single graph destruction (0 TSan races), AND immediate fault
    //    propagation on BOTH ordinary rank and try_all_reduce_fast_1k!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 4096u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        comm.test_enable_fast_1k_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 512u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 512u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 512u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 512u * sizeof(float))) };
        std::vector<const float *> cin = { d_in[0], d_in[1] };
        std::vector<float *>       cou = { d_out[0], d_out[1] };
        const int gid = comm.capture_all_reduce(cin, cou, 256u);
        const size_t g_before = comm.live_captured_graph_count();
        comm.set_test_inject_fault(0u, 1u, 0u, q4k_tp_algo_device_sync);
        comm.set_test_fault_poll_barrier(2);
        std::atomic<int> rank_fault_throws{0};
        std::thread t0([&]() {
            try { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 256u); }
            catch (const std::runtime_error &) { rank_fault_throws.fetch_add(1, std::memory_order_relaxed); }
        });
        std::thread t1([&]() {
            try { comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 256u); }
            catch (const std::runtime_error &) { rank_fault_throws.fetch_add(1, std::memory_order_relaxed); }
        });
        t0.join();
        t1.join();
        comm.set_test_fault_poll_barrier(0);
        const size_t g_after = comm.live_captured_graph_count();
        // Fast_1k MUST also throw immediately on observed fault (not silently return false or enqueue)!
        void * fst[2] = { comm.stream_handle(0), comm.stream_handle(1) };
        bool fast_threw = false;
        try {
            (void) comm.try_all_reduce_fast_1k(fst, cin.data(), cou.data(), 256u);
        } catch (const std::runtime_error &) {
            fast_threw = true;
        }
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(gid >= 0 && g_before == 1u && g_after == 0u && rank_fault_throws.load() == 2 && fast_threw,
              "R43 concurrent rank fault observation serialises latch+graph destruction (0 TSan races) & throws on rank + fast_1k");
    }

    // 6. B02 (P1!): graph_launch acquires/checks live peer admission lease tied to recorded peer gen; AND
    //    q4g_peer_invalidate_all() wakes a blocked preflight_rendezvous rank IMMEDIATELY without 2000ms stall!
    {
        q4g_peer_invalidate_all();
        MinimalCtxOps ctx_b02(std::vector<int>{ 0, 1 });
        ctx_b02.graph_begin(q4_launch{ 0, q4_queue_compute });
        const int g_b02 = ctx_b02.graph_end(q4_launch{ 0, q4_queue_compute });
        // Valid launch before invalidation succeeds:
        ctx_b02.graph_launch(q4_launch{ 0, q4_queue_compute }, g_b02);
        // Invalidate peer context epoch -> graph_launch MUST reject stale peer generation!
        q4g_peer_invalidate_all();
        bool launch_stale_threw = false;
        try {
            ctx_b02.graph_launch(q4_launch{ 0, q4_queue_compute }, g_b02);
        } catch (const q4::error &) {
            launch_stale_threw = true;
        }
        ctx_b02.graph_free(g_b02);

        // Peer invalidation wakes blocked preflight rank immediately (< 500ms)!
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        float * d_in0  = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        float * d_out0 = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        std::atomic<bool> waiter_entered{false};
        std::atomic<bool> waiter_threw{false};
        const auto t0_w = std::chrono::steady_clock::now();
        std::thread t_wait([&]() {
            waiter_entered.store(true, std::memory_order_release);
            try {
                comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in0, d_out0, 256u);
            } catch (const std::runtime_error &) {
                waiter_threw.store(true, std::memory_order_release);
            }
        });
        while (!waiter_entered.load(std::memory_order_acquire)) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        q4g_peer_invalidate_all();
        t_wait.join();
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0_w).count();
        maya::tp::tp_dev_free(0, d_in0);
        maya::tp::tp_dev_free(0, d_out0);
        check(launch_stale_threw && waiter_threw.load() && elapsed_ms < 800,
              "B02 graph_launch checks live peer lease & peer invalidation wakes blocked preflight rank immediately");
    }

    // 7. B04 (P1!): Live pre-completion visibility handshake, 64-round competing CAS arbitration, and platform cap
    //    probe pass under normal conditions and fail cleanly under each corresponding fault injection!
    {
        const auto rep_ok = maya::tp::q4g_tp_test_run_b04_probes_emu();
        maya::tp::q4g_tp_test_set_fail_probe_live_visibility(true);
        const auto rep_vis_fail = maya::tp::q4g_tp_test_run_b04_probes_emu();
        maya::tp::q4g_tp_test_set_fail_probe_live_visibility(false);
        maya::tp::q4g_tp_test_set_fail_probe_cas_arbitration(true);
        const auto rep_cas_fail = maya::tp::q4g_tp_test_run_b04_probes_emu();
        maya::tp::q4g_tp_test_set_fail_probe_cas_arbitration(false);
        maya::tp::q4g_tp_test_set_fail_host_map_probe(true);
        const auto rep_cap_fail = maya::tp::q4g_tp_test_run_b04_probes_emu();
        maya::tp::q4g_tp_test_set_fail_host_map_probe(false);
        check(rep_ok.passed_live_visibility && rep_ok.passed_cas_arbitration && rep_ok.passed_platform_cap &&
                  rep_ok.cas_rounds == 64u && !rep_vis_fail.passed_live_visibility &&
                  !rep_cas_fail.passed_cas_arbitration && !rep_cap_fail.passed_platform_cap,
              "B04 live pre-completion visibility + 64-round competing CAS arbitration + platform cap probes & fault injections");
    }

    // 8. B05 (P1!): Stale/missing group_gen rejected; abort_rank_group(0) rejected; abort_rank_group(gg) aborts
    //    emitted pending work; empty-accounting flush STILL waits & retires external caller streams!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 4096u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };

        // 8a. Missing/stale group_gen rejected & abort_rank_group(0) rejected; abort_rank_group(gg) aborts emitted work!
        const uint64_t gg = comm.begin_rank_group(false);
        bool missing_gg_rej = false, wrong_gg_rej = false, abort0_rej = false;
        try { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, 0u); }
        catch (const std::invalid_argument &) { missing_gg_rej = true; }
        try { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg + 5u); }
        catch (const std::invalid_argument &) { wrong_gg_rej = true; }
        try { comm.abort_rank_group(0u); }
        catch (const std::invalid_argument &) { abort0_rej = true; }
        comm.test_preseed_sync_flags_emu(1u);
        comm.test_preseed_sync_commit_emu(1u, true, true);
        comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg);
        comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, gg);
        comm.abort_rank_group(gg);  // MUST abort emitted pending work & quarantine!
        const bool aborted_emitted = comm.is_quarantined() && (comm.pending_rank_op_count(0) == 0u);
        comm.clear_fault_and_reset();

        // 8b. all_reduce_on_streams leaves rank accounting EMPTY, yet flush_rank_accounting() MUST still wait
        //     on and retire every tracked external caller stream (and fail if retire fails)!
        q4g_stream_t ext_s = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ext_s, Q4G(StreamNonBlocking)));
        std::vector<void *>        st_v = { ext_s, comm.stream_handle(1) };
        std::vector<const float *> cin  = { d_in[0], d_in[1] };
        std::vector<float *>       cou  = { d_out[0], d_out[1] };
        comm.all_reduce_on_streams(st_v, cin, cou, 128u);
        const size_t t_before = comm.tracked_stream_count(0);
        comm.set_test_fail_retire(true);
        bool flush_ext_fail_threw = false;
        try {
            comm.flush_rank_accounting(false, 0u, 0u);
        } catch (const std::runtime_error &) {
            flush_ext_fail_threw = true;
        }
        comm.set_test_fail_retire(false);
        comm.clear_fault_and_reset();
        comm.all_reduce_on_streams(st_v, cin, cou, 128u);
        comm.flush_rank_accounting(false, 0u, 0u);
        const size_t t_after = comm.tracked_stream_count(0);
        (void) Q4G(SetDevice)(0);
        (void) Q4G(StreamDestroy)(ext_s);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(missing_gg_rej && wrong_gg_rej && abort0_rej && aborted_emitted &&
                  t_before == 1u && flush_ext_fail_threw && t_after == 0u,
              "B05 group_gen required on submit, abort_rank_group(0) rejected, abort drops emitted work, empty-acct flush waits ext streams");
    }

    // 9. B11 + R33 (P1!): Equal-totals residual vs non-residual plans never confused; destroyed executable rejected;
    //    >32 live plans never evicted; 257-op lockstep capture stays ONE plan (NOT split at 256!); partial rank-0
    //    capture dropped on flush; begin_step rejects stride < frozen plan stride; UINT32_MAX seq_off rejected!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 4096u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_graph_barrier_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_res[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<void *> st = { comm.stream_handle(0), comm.stream_handle(1) };

        // 9a. R33: Partial rank-0 capture failure dropped on flush -> fresh rank-0 capture restarts cleanly at off 0!
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[0]), Q4G(StreamCaptureModeRelaxed)));
        comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0], d_out[0], 64u, 0u, nullptr);
        q4g_graph_t g_part = nullptr;
        Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[0]), &g_part));
        if (g_part) (void) Q4G(GraphDestroy)(g_part);
        comm.flush_rank_accounting(false, 0u, 0u);  // drops incomplete rank-0 plan!

        // R33: UINT32_MAX seq_off rejected without wrapping (inside staged group so comm stays healthy)!
        bool umax_off_rej = false;
        {
            const uint64_t gg_u = comm.begin_rank_group(false);
            try {
                comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0], d_out[0], 64u, UINT32_MAX, nullptr, gg_u);
            } catch (const std::invalid_argument &) {
                umax_off_rej = true;
            }
            comm.end_rank_group(gg_u);
        }

        // B11 / R33: Real graph instantiation & per-rank exec binding (NO synthetic freeze_capture_plan!).
        struct RealPlanBundle {
            uint64_t         plan_id   = 0u;
            uint64_t         uids[2]   = {};
            q4g_graph_t      graphs[2] = {};
            q4g_graph_exec_t execs[2]  = {};
        };
        uint64_t next_uid = 0x10000u;
        auto capture_plan_n = [&](int n_ops, bool with_res) -> RealPlanBundle {
            RealPlanBundle b{};
            for (int r = 0; r < 2; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[r]), Q4G(StreamCaptureModeRelaxed)));
            }
            for (int r = 0; r < 2; ++r) {
                for (int op = 0; op < n_ops; ++op) {
                    comm.graph_barrier_all_reduce_rank(r, st[r], d_in[r], d_out[r], 64u, (uint32_t) op,
                                                       with_res ? d_res[r] : nullptr);
                }
            }
            for (int r = 0; r < 2; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[r]), &b.graphs[r]));
                Q4G_CHECK(Q4G(GraphInstantiate)(&b.execs[r], b.graphs[r], nullptr, nullptr, 0));
                b.uids[r] = next_uid++;
                uint64_t pid = 0u;
                (void) comm.bind_captured_plan_exec(r, r, b.uids[r], &pid);
                if (pid != 0u) b.plan_id = pid;
            }
            return b;
        };
        auto destroy_plan = [&](RealPlanBundle & b) {
            for (int r = 0; r < 2; ++r) {
                if (b.uids[r] != 0u) comm.notify_captured_plan_destroyed(r, b.uids[r]);
                (void) Q4G(SetDevice)(r);
                if (b.execs[r] != nullptr) { (void) Q4G(GraphExecDestroy)(b.execs[r]); b.execs[r] = nullptr; }
                if (b.graphs[r] != nullptr) { (void) Q4G(GraphDestroy)(b.graphs[r]); b.graphs[r] = nullptr; }
            }
        };
        uint32_t bar_base = 1u;
        auto launch_plan_both = [&](RealPlanBundle & b, int n_ops) -> uint64_t {
            for (int op = 0; op < n_ops; ++op) {
                comm.test_preseed_bar_flags_emu(bar_base + (uint32_t) op);
                comm.test_preseed_bar_commit_emu(bar_base + (uint32_t) op, true, true);
            }
            uint64_t tok = 0u;
            for (int r = 0; r < 2; ++r) {
                const uint64_t ck = comm.admit_captured_plan_launch_for_rank(r, r, b.uids[r]);
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(GraphLaunch)(b.execs[r], reinterpret_cast<q4g_stream_t>(st[r])));
                const uint64_t t = comm.commit_admitted_plan_launch(ck);
                if (t != 0u) tok = t;
            }
            return tok;
        };

        auto plan_no_res = capture_plan_n(3, false);
        auto plan_w_res  = capture_plan_n(3, true);

        // R33: begin_step with stride 1 (< minimum live plan stride 3) MUST throw BEFORE emitting live setter!
        bool small_stride_rej = false;
        try {
            comm.graph_barrier_begin_step(st, 1u);
        } catch (const std::invalid_argument &) {
            small_stride_rej = true;
        }

        // B11: Launch plan B (with residual) -> last_call.has_residual MUST be true (never confused with plan A)!
        comm.graph_barrier_begin_step(st, 3u);
        const uint64_t tok_b = launch_plan_both(plan_w_res, 3);
        comm.flush_rank_accounting_for_launch(tok_b);
        bar_base += 3u;
        const bool res_b_exact = comm.last_call().has_residual;

        // Launch plan A (without residual) -> last_call.has_residual MUST be false!
        comm.graph_barrier_begin_step(st, 3u);
        const uint64_t tok_a = launch_plan_both(plan_no_res, 3);
        comm.flush_rank_accounting_for_launch(tok_a);
        bar_base += 3u;
        const bool res_a_exact = !comm.last_call().has_residual;

        // B11: Destroy plan A -> admitting/launching plan A MUST be rejected BEFORE native launch!
        const uint64_t dead_uid0 = plan_no_res.uids[0];
        destroy_plan(plan_no_res);
        comm.graph_barrier_begin_step(st, 3u);
        bool destroyed_rej = false;
        try {
            (void) comm.admit_captured_plan_launch_for_rank(0, 0, dead_uid0);
        } catch (const std::runtime_error &) {
            destroyed_rej = true;
        }
        comm.flush_rank_accounting(false, 0u, 0u);
        bar_base += 3u;

        // B11: 35 live plans NEVER silently evicted, AND 257-op lockstep capture stays ONE 257-op plan!
        std::vector<RealPlanBundle> live_35_plans;
        for (int pi = 0; pi < 35; ++pi) {
            live_35_plans.push_back(capture_plan_n(1, false));
        }
        const size_t live_35 = comm.live_capture_plan_count();
        auto plan_257 = capture_plan_n(257, false);
        // Verify plan_257 truly has stride 257 (NOT split at 256!): begin_step(256) rejects it pre-launch!
        comm.graph_barrier_begin_step(st, 256u);
        bool s256_rej_257 = false;
        try {
            (void) comm.admit_captured_plan_launch_for_rank(0, 0, plan_257.uids[0]);
        } catch (const std::invalid_argument &) {
            s256_rej_257 = true;
        }
        comm.flush_rank_accounting(false, 0u, 0u);
        bar_base += 256u;
        comm.graph_barrier_begin_step(st, 257u);
        const uint64_t ck257_0 = comm.admit_captured_plan_launch_for_rank(0, 0, plan_257.uids[0]);
        const uint64_t ck257_1 = comm.admit_captured_plan_launch_for_rank(1, 1, plan_257.uids[1]);
        (void) comm.commit_admitted_plan_launch(ck257_0);
        const uint64_t tok_257 = comm.commit_admitted_plan_launch(ck257_1);
        const uint64_t wb_257  = 257ull * 2ull * 1ull * 64ull * sizeof(uint16_t);
        comm.flush_rank_accounting_for_launch(tok_257, 257u, wb_257);
        bar_base += 257u;

        destroy_plan(plan_w_res);
        destroy_plan(plan_257);
        for (auto & pb : live_35_plans) destroy_plan(pb);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
            maya::tp::tp_dev_free(r, d_res[r]);
        }
        check(umax_off_rej && small_stride_rej && res_b_exact && res_a_exact && destroyed_rej &&
                  live_35 >= 36u && plan_257.plan_id != 0u && s256_rej_257 && tok_257 != 0u,
              "B11/R33 partial capture dropped, small stride rejected, equal-totals residual distinguished, >32 live plans & 257-op plan intact");
    }

    // 10. R34 (P1!): EventRecord BEFORE tail visibility (paused before record -> peer cannot credit early),
    //     fatal EventQuery error aborts & quarantines, and >32 consecutive fast_1k calls auto-retire via immutable
    //     fast_retire_cps without stalling on 2-bank handle reuse!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        comm.test_enable_fast_1k_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<const float *> cin = { d_in[0], d_in[1] };
        void * fst[2] = { comm.stream_handle(0), comm.stream_handle(1) };

        // 10a. Pause rank 1 BEFORE checkpoint EventRecord on step 16 -> rank 0 on step 17 sees 0 auto-retired calls!
        for (uint64_t step = 1u; step <= 15u; ++step) {
            comm.test_preseed_sync_flags_emu(step);
            comm.test_preseed_sync_commit_emu(step, true, true);
            const uint64_t gg = comm.begin_rank_group(false);
            comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg);
            comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, gg);
            comm.end_rank_group(gg);
        }
        comm.test_preseed_sync_flags_emu(16u);
        comm.test_preseed_sync_commit_emu(16u, true, true);
        comm.set_test_pause_before_rank_ev_record(true);
        std::thread t_r0([&]() { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u); });
        std::thread t_r1([&]() { comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u); });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const uint64_t calls_while_paused = comm.stats_snapshot().calls;
        comm.set_test_pause_before_rank_ev_record(false);
        t_r0.join();
        t_r1.join();
        // Fatal retire query error MUST throw & quarantine (not silently stall)!
        comm.set_test_fail_retire_query_fatal(true);
        comm.test_preseed_sync_flags_emu(17u);
        comm.test_preseed_sync_commit_emu(17u, true, true);
        bool fatal_q_threw = false;
        try {
            comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u);
        } catch (const std::runtime_error &) {
            fatal_q_threw = true;
        }
        const bool quar_on_fatal_q = comm.is_quarantined();
        comm.clear_fault_and_reset();

        // 10b. >40 consecutive fast_1k calls auto-retire via immutable fast_retire_cps without calling sync_all()!
        for (int i = 0; i < 40; ++i) {
            (void) comm.try_all_reduce_fast_1k(fst, cin.data(), d_out, 64u);
        }
        const uint64_t fast_auto_retired = comm.stats_snapshot().fast_1k_calls;
        comm.flush_rank_accounting(false, 0u, 0u);
        const uint64_t fast_final = comm.stats_snapshot().fast_1k_calls;
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(calls_while_paused == 0u && fatal_q_threw && quar_on_fatal_q &&
                  fast_auto_retired >= 32u && fast_final == 40u,
              "R34 event-before-tail blocks early credit, fatal retire query quarantines, 40 fast_1k calls auto-retire via immutable cp");
    }

    // 11. R44 + R45 + R48 + R50 (P1!):
    //     - R44: concurrent alloc_generation() reads vs clear_fault_and_reset() (0 TSan data races).
    //     - R45: deferred credit token single-use, cross-owner, post-reset, and duplicate abort rejections!
    //     - R48: capture_all_reduce reserve failure throws std::bad_alloc with 0 stranded live graphs!
    //     - R50: 1-rank communicator double-buffers & fences d_send_bf16 across 2 unrelated caller streams!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator c1(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        maya::tp::TpA2aCommunicator c2(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<const float *> cin = { d_in[0], d_in[1] };
        std::vector<float *>       cou = { d_out[0], d_out[1] };

        // R44: Concurrent alloc_generation() reader vs clear_fault_and_reset() writer (TSan clean!).
        std::atomic<bool> stop_r44{false};
        std::thread r44_reader([&]() {
            while (!stop_r44.load(std::memory_order_acquire)) {
                (void) c1.alloc_generation();
                (void) c1.direct_graph_generation();
                (void) c1.rs_graph_generation();
            }
        });
        for (int i = 0; i < 6; ++i) c1.clear_fault_and_reset();
        stop_r44.store(true, std::memory_order_release);
        r44_reader.join();

        // R45: Single-use deferred credit tokens!
        const auto tok1 = c1.all_reduce_deferred_credit(cin, cou, 128u);
        bool xowner_commit_rej = false, xowner_abort_rej = false;
        try { c2.commit_deferred_credit(tok1); } catch (const std::invalid_argument &) { xowner_commit_rej = true; }
        try { c2.abort_deferred_credit(tok1); } catch (const std::invalid_argument &) { xowner_abort_rej = true; }
        const bool c2_untouched = !c2.is_quarantined() && (c2.stats_snapshot().calls == 0u);
        c1.commit_deferred_credit(tok1);
        const uint64_t c1_calls_once = c1.stats_snapshot().calls;
        bool dup_commit_rej = false, dup_abort_rej = false;
        try { c1.commit_deferred_credit(tok1); } catch (const std::invalid_argument &) { dup_commit_rej = true; }
        try { c1.abort_deferred_credit(tok1); } catch (const std::invalid_argument &) { dup_abort_rej = true; }
        const uint64_t c1_calls_still = c1.stats_snapshot().calls;
        // Post-reset stale token rejected without touching c1!
        const auto tok2 = c1.all_reduce_deferred_credit(cin, cou, 128u);
        c1.clear_fault_and_reset();
        bool post_reset_commit_rej = false, post_reset_abort_rej = false;
        try { c1.commit_deferred_credit(tok2); } catch (const std::invalid_argument &) { post_reset_commit_rej = true; }
        try { c1.abort_deferred_credit(tok2); } catch (const std::invalid_argument &) { post_reset_abort_rej = true; }
        const bool c1_healthy_after = !c1.is_quarantined();

        // R48: Forced reserve throw during capture_all_reduce strands 0 live graph handles!
        const size_t g0_r48 = c1.live_captured_graph_count();
        c1.set_test_fail_graph_reserve(true);
        bool r48_threw = false;
        try {
            (void) c1.capture_all_reduce(cin, cou, 128u);
        } catch (const std::bad_alloc &) {
            r48_threw = true;
        }
        const size_t g1_r48 = c1.live_captured_graph_count();

        // R50: 1-rank communicator fences double-buffered d_send_bf16 across 2 unrelated streams!
        maya::tp::TpA2aCommunicator c_1r({ 0 }, 1024u, maya::tp::AllReduceMode::P2pA2aDirect);
        q4g_stream_t sA = nullptr, sB = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sA, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sB, Q4G(StreamNonBlocking)));
        float * inA  = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        float * outA = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        float * inB  = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        float * outB = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        std::vector<float> hA(256u, 3.5f), hB(256u, -7.25f), gA(256u, 0.0f), gB(256u, 0.0f);
        maya::tp::tp_copy_h2d(0, inA, hA.data(), 256u * sizeof(float));
        maya::tp::tp_copy_h2d(0, inB, hB.data(), 256u * sizeof(float));
        c_1r.all_reduce_on_streams({ sA }, { inA }, { outA }, 256u);
        c_1r.all_reduce_on_streams({ sB }, { inB }, { outB }, 256u);
        c_1r.all_reduce_on_streams({ sA }, { inA }, { outA }, 256u);  // 3rd call reuses bank 0 -> must fence!
        c_1r.sync_all();
        maya::tp::tp_copy_d2h(0, gA.data(), outA, 256u * sizeof(float));
        maya::tp::tp_copy_d2h(0, gB.data(), outB, 256u * sizeof(float));
        bool r50_vals_ok = (c_1r.send_bank_wait_count() >= 1u);
        for (size_t i = 0; i < 256u && r50_vals_ok; ++i) {
            if (std::fabs(gA[i] - 3.5f) > 1e-2f || std::fabs(gB[i] - (-7.25f)) > 1e-2f) r50_vals_ok = false;
        }
        (void) Q4G(SetDevice)(0);
        (void) Q4G(StreamDestroy)(sA);
        (void) Q4G(StreamDestroy)(sB);
        maya::tp::tp_dev_free(0, inA);
        maya::tp::tp_dev_free(0, outA);
        maya::tp::tp_dev_free(0, inB);
        maya::tp::tp_dev_free(0, outB);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(xowner_commit_rej && xowner_abort_rej && c2_untouched && c1_calls_once == 1u &&
                  dup_commit_rej && dup_abort_rej && c1_calls_still == 1u &&
                  post_reset_commit_rej && post_reset_abort_rej && c1_healthy_after &&
                  r48_threw && g1_r48 == g0_r48 && r50_vals_ok,
              "R44/R45/R48/R50 atomic gen TSan clean; single-use deferred credit rejects dup/xowner/post-reset; R48 0 stranded; R50 1-rank fenced");
    }

    // 12. R46 (P1!): Production default thresholds (98,304 elements!) match prefers_comm_streams() vs dispatch on
    //     both sides of 16384/65536/98304 with & without residual, AND empty final Q8 stripe (6 superblocks across
    //     4 stripes -> [2, 2, 2, 0]) unpacks & publishes exact sums on ALL ranks!
    {
        std::vector<int> devs5 = { 0, 1, 2, 3, 4 };
        ScopedEnv env_q8("MAYA_TP_LARGE_Q8", "1");
        maya::tp::TpA2aCommunicator comm(devs5, 102400u, maya::tp::AllReduceMode::P2pA2aDirect);
        comm.set_test_force_multi_numa(true);
        // Check prefers_comm_streams() parity on both sides of 16384, 65536, and 98304!
        const bool pref_8k_nores   = comm.prefers_comm_streams(8192u, false);   // false (P2pDirect)
        const bool pref_64k_nores  = comm.prefers_comm_streams(65536u, false);  // true  (P2pRsAg!)
        const bool pref_64k_res    = comm.prefers_comm_streams(65536u, true);   // false (P2pDirect, NOT host summer!)
        const bool pref_96k_nores  = comm.prefers_comm_streams(98304u, false);  // true  (HostSummerQ8S512)
        const bool pref_96k_res    = comm.prefers_comm_streams(98304u, true);   // true  (HostSummerQ8S512)

        const size_t kAllocN =
#if defined(__SANITIZE_THREAD__)
            16384u;
#else
            98304u;
#endif
        std::vector<float *>       d_in(5), d_out(5), d_res(5);
        std::vector<const float *> c_in(5), c_res(5);
        for (int r = 0; r < 5; ++r) {
            d_in[r]  = static_cast<float *>(maya::tp::tp_dev_alloc(r, kAllocN * sizeof(float)));
            d_out[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kAllocN * sizeof(float)));
            d_res[r] = static_cast<float *>(maya::tp::tp_dev_alloc(r, kAllocN * sizeof(float)));
            c_in[r]  = d_in[r];
            c_res[r] = d_res[r];
            std::vector<float> vi(kAllocN, 1.0f + 0.5f * (float) r);
            std::vector<float> vr(kAllocN, 0.25f);
            maya::tp::tp_copy_h2d(r, d_in[r], vi.data(), kAllocN * sizeof(float));
            maya::tp::tp_copy_h2d(r, d_res[r], vr.data(), kAllocN * sizeof(float));
        }
#if defined(__SANITIZE_THREAD__)
        // Under TSan (OS-threaded EMU), keep exact 8k/64k/96k predicate parity above AND run live dispatch
        // across all 3 paths without launching 245k OS threads on a 98304-float 5-rank kernel.
        comm.all_reduce(c_in, d_out, 16384u);
        const auto algo_64k_nores = comm.last_call().algo;
        comm.all_reduce(c_in, d_out, 16384u, c_res);
        const auto algo_64k_res = comm.last_call().algo;
        comm.set_test_striped_min_floats(4096u);
        comm.all_reduce(c_in, d_out, 4096u);
        const auto algo_96k_nores = comm.last_call().algo;
        comm.set_test_striped_min_floats(0u);
#else
        // At 65,536 elements without residual: MUST choose P2pRsAg (NOT lossy HostSummerQ8S512)!
        comm.all_reduce(c_in, d_out, 65536u);
        const auto algo_64k_nores = comm.last_call().algo;
        // At 65,536 elements with residual: MUST choose P2pDirect (NOT HostSummerQ8S512)!
        comm.all_reduce(c_in, d_out, 65536u, c_res);
        const auto algo_64k_res = comm.last_call().algo;
        // At 98,304 elements: MUST choose HostSummerQ8S512!
        comm.all_reduce(c_in, d_out, 98304u);
        const auto algo_96k_nores = comm.last_call().algo;
#endif

        // R46: Empty final Q8 stripe (3072 floats = 6 superblocks across 4 stripes -> lengths [2, 2, 2, 0]!)
        maya::tp::TpA2aCommunicator comm_empty({ 0, 1, 2, 3 }, 4096u, maya::tp::AllReduceMode::HostSummerBf16);
        comm_empty.set_test_striped_min_floats(3072u);
        std::vector<const float *> c_in4(c_in.begin(), c_in.begin() + 4);
        std::vector<float *>       d_out4(d_out.begin(), d_out.begin() + 4);
        for (int r = 0; r < 4; ++r) {
            std::vector<float> z(3072u, -555.0f);
            maya::tp::tp_copy_h2d(r, d_out[r], z.data(), 3072u * sizeof(float));
        }
        comm_empty.all_reduce(c_in4, d_out4, 3072u);
        comm_empty.sync_all();
        // sum(1.0 + 1.5 + 2.0 + 2.5) = 7.0f across all 3072 elements & all 4 ranks!
        bool empty_tail_ok = (comm_empty.last_call().algo == maya::tp::ExecutedAlgo::HostSummerQ8S512 &&
                              comm_empty.last_call().striped_dma);
        std::vector<float> eb(3072u);
        for (int r = 0; r < 4 && empty_tail_ok; ++r) {
            maya::tp::tp_copy_d2h(r, eb.data(), d_out[r], 3072u * sizeof(float));
            for (float v : eb) {
                if (!std::isfinite(v) || std::fabs(v - 7.0f) > 0.25f) {
                    empty_tail_ok = false;
                    break;
                }
            }
        }
        for (int r = 0; r < 5; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
            maya::tp::tp_dev_free(r, d_res[r]);
        }
        check(!pref_8k_nores && pref_64k_nores && !pref_64k_res && pref_96k_nores && pref_96k_res &&
                  algo_64k_nores == maya::tp::ExecutedAlgo::P2pRsAg &&
                  algo_64k_res == maya::tp::ExecutedAlgo::P2pDirect &&
                  algo_96k_nores == maya::tp::ExecutedAlgo::HostSummerQ8S512 && empty_tail_ok,
              "R46 production default threshold (98304 vs 65536 P2pRsAg/P2pDirect) matches prefers_comm_streams & empty final Q8 stripe exact");
    }

    // 13. B09 (P1!): Unaligned scratch (scratch + 1) and unaligned output (out + 1) on 4-head and 8-head MLA
    //     decode paths preserve guard sentinels & match FP32 reference!
    {
        bool unaligned_mla_ok = true;
        for (int kH : { 4, 8 }) {
            constexpr int kKL = 512, kROT = 64, kKR = kKL + kROT, kS = 32;
            std::vector<float> q((size_t) kH * (size_t) kKR, 0.0f);
            std::vector<float> kv((size_t) kS * (size_t) kKR, 0.0f);
            for (int h = 0; h < kH; ++h) {
                for (int d = 0; d < kKR; ++d) q[(size_t) h * (size_t) kKR + (size_t) d] = 0.05f * (float) ((h + d) % 7 - 3);
            }
            for (int s = 0; s < kS; ++s) {
                for (int d = 0; d < kKR; ++d) kv[(size_t) s * (size_t) kKR + (size_t) d] = 0.04f * (float) ((s + d) % 11 - 5);
            }
            const float scale = 1.0f / std::sqrt((float) kKR);
            // Reference FP32 attention output for T=1, causal pos0=kS-1:
            std::vector<float> ref((size_t) kH * (size_t) kKL, 0.0f);
            for (int h = 0; h < kH; ++h) {
                float mx = -1e30f;
                std::vector<float> sc(kS, 0.0f);
                for (int s = 0; s < kS; ++s) {
                    float dot = 0.0f;
                    for (int d = 0; d < kKR; ++d) {
                        dot += q[(size_t) h * (size_t) kKR + (size_t) d] * kv[(size_t) s * (size_t) kKR + (size_t) d];
                    }
                    sc[(size_t) s] = dot * scale;
                    if (sc[(size_t) s] > mx) mx = sc[(size_t) s];
                }
                float denom = 0.0f;
                for (int s = 0; s < kS; ++s) {
                    sc[(size_t) s] = std::exp(sc[(size_t) s] - mx);
                    denom += sc[(size_t) s];
                }
                for (int d = 0; d < kKL; ++d) {
                    float acc = 0.0f;
                    for (int s = 0; s < kS; ++s) acc += sc[(size_t) s] * kv[(size_t) s * (size_t) kKR + (size_t) d];
                    ref[(size_t) h * (size_t) kKL + (size_t) d] = acc / denom;
                }
            }
            // Deliberately offset BOTH scratch AND output by +1 float (4-byte aligned, NOT 16-byte aligned!) with guards!
            std::vector<float> scratch_buf((size_t) kH * 32u * 516u + 4u, -333.0f);
            std::vector<float> out_buf((size_t) kH * (size_t) kKL + 4u, -444.0f);
            q4a_hy4 a{};
            a.op         = q4_hy4_mla_attn;
            a.x          = q.data();
            a.state      = kv.data();
            a.out        = out_buf.data() + 1;
            a.scratch    = scratch_buf.data() + 1;
            a.H          = kH;
            a.T          = 1;
            a.kv_cap     = kS;
            a.pos0       = kS - 1;
            a.KL         = kKL;
            a.ROT        = kROT;
            a.KM         = kKR;
            a.attn_scale = scale;
            a.kv_fmt     = 0;
            a.mode       = 0;
            q4g_hy4_ext(nullptr, a, /*fast_mode=*/true, false);
            if (out_buf[0] != -444.0f || out_buf[1u + (size_t) kH * (size_t) kKL] != -444.0f ||
                scratch_buf[0] != -333.0f) {
                unaligned_mla_ok = false;
            }
            for (size_t i = 0; i < ref.size() && unaligned_mla_ok; ++i) {
                if (!std::isfinite(out_buf[1u + i]) || std::fabs(out_buf[1u + i] - ref[i]) > 1e-3f) {
                    unaligned_mla_ok = false;
                }
            }
        }
        check(unaligned_mla_ok,
              "B09 unaligned scratch+1 and output+1 on 4-head & 8-head MLA decode preserve guards & match FP32 ref");
    }
}

void test_r6_closure_discriminators() {
    ScopedEnv peer_on("MAYA_Q4_GPU_PEER", nullptr);
    q4g_peer_invalidate_all();

    // R6-1. R52 (P0!): Copy-queue-only teardown delay (compute queue idle, copy queue fails sync during teardown):
    //       device + pinned allocations MUST stay quarantined until the delayed copy queue retires!
    {
        (void) q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q0 = q4g_ctx_quarantined_resource_count();
        void * copy_s = nullptr;
        {
            MinimalCtxOps ctx({ 0 });
            void * d_buf = ctx.alloc(0, 4096u, q4_mem::device);
            void * h_buf = ctx.alloc(0, 4096u, q4_mem::host_pinned);
            std::memset(h_buf, 0x5a, 4096u);
            ctx.copy(q4_launch{ 0, q4_queue_copy }, d_buf, h_buf, 4096u);
            copy_s = ctx.stream(q4_launch{ 0, q4_queue_copy });
            // Delay ONLY the copy queue while compute queue stays completely idle!
            q4g_ctx_test_set_delay_stream_query(copy_s, true);
            // Leave allocations tracked through ~q4g_ops_base() teardown.
        }
        const uint64_t q_after_dtor = q4g_ctx_quarantined_resource_count();
        (void) q4g_ctx_reclaim_quarantined_resources();  // may reclaim idle non-copy queues, MUST NOT reclaim d_buf/h_buf/copy_s!
        const size_t   rec_while_delayed_2 = q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q_still_held = q4g_ctx_quarantined_resource_count();
        q4g_ctx_test_set_delay_stream_query(copy_s, false);
        const size_t   rec_after_clear = q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q_final = q4g_ctx_quarantined_resource_count();
        // d_buf + h_buf + copy_s (>= 3 nodes) MUST stay quarantined while copy_s is delayed even though compute q[0] is idle!
        check(q_after_dtor >= q0 + 3u && rec_while_delayed_2 == 0u && q_still_held >= q0 + 3u &&
                  rec_after_clear >= 3u && q_final == q0,
              "R52 copy-queue-only teardown delay blocks reclaim while compute queue is idle and reclaims once cleared");
    }

    // R6-2. A03 (N10 direct-edge paired delay): Direct P2P copy_peer (copy_ok == true, NOT staged-only!) with
    //       dst stream delayed while src stream is idle MUST hold src + dst allocs in quarantine until dst retires!
    {
        (void) q4g_ctx_reclaim_quarantined_resources();
        q4g_peer_invalidate_all();
        const uint64_t q0 = q4g_ctx_quarantined_resource_count();
        void * dst_s = nullptr;
        {
            MinimalCtxOps ctx({ 0, 1 });
            void * d0 = ctx.alloc(0, 4096u, q4_mem::device);
            void * d1 = ctx.alloc(1, 4096u, q4_mem::device);
            // Prime direct peer edge (copy_ok == true, direct copy_peer path!).
            ctx.copy_peer(1, d1, 0, d0, 4096u);
            dst_s = ctx.stream(q4_launch{ 1, q4_queue_compute });
            q4g_ctx_test_set_delay_stream_query(dst_s, true);
            q4g_ctx_test_set_fail_stage_op(7);  // direct copy_peer drain failure
            bool threw = false;
            try {
                ctx.copy_peer(1, d1, 0, d0, 4096u);
            } catch (const std::exception &) {
                threw = true;
            }
            q4g_ctx_test_set_fail_stage_op(0);
            ctx.release(0, d0, q4_mem::device);
            ctx.release(1, d1, q4_mem::device);
            const size_t rec_held = q4g_ctx_reclaim_quarantined_resources();
            const uint64_t q_held = q4g_ctx_quarantined_resource_count();
            q4g_ctx_test_set_delay_stream_query(dst_s, false);
            const size_t rec_ok = q4g_ctx_reclaim_quarantined_resources();
            const uint64_t q_done = q4g_ctx_quarantined_resource_count();
            check(threw && rec_held == 0u && q_held > q0 && rec_ok >= 1u && q_done <= q0,
                  "A03 direct-edge copy_peer paired delay holds src+dst allocs while dst delayed and reclaims after");
        }
        (void) q4g_ctx_reclaim_quarantined_resources();
    }

    // R6-3. B02 (P1!): Nested stale child graph capture refusal (capture child under epoch E, invalidate E -> E+1,
    //       attempting to launch stale child into a new capture under E+1 MUST throw!).
    {
        q4g_peer_invalidate_all();
        MinimalCtxOps ctx({ 0, 1 });
        void * d0 = ctx.alloc(0, 1024u, q4_mem::device);
        void * d1 = ctx.alloc(1, 1024u, q4_mem::device);
        const q4_launch l0{ 0, q4_queue_compute };
        ctx.graph_begin(l0);
        ctx.fill(l0, d0, 1, 1024u);
        const int g_child = ctx.graph_end(l0);  // recorded under peer epoch E
        q4g_peer_invalidate_all();              // advance epoch E -> E+1
        ctx.graph_begin(l0);                    // outer capture under epoch E+1
        bool stale_child_rejected = false;
        try {
            ctx.graph_launch(l0, g_child);      // MUST reject stale child peer_gen != outer_cap_peer_gen!
        } catch (const std::exception &) {
            stale_child_rejected = true;
        }
        int g_outer = -1;
        try { g_outer = ctx.graph_end(l0); } catch (...) {}
        if (g_outer >= 0) ctx.graph_free(g_outer);
        ctx.graph_free(g_child);
        ctx.release(0, d0, q4_mem::device);
        ctx.release(1, d1, q4_mem::device);
        check(stale_child_rejected, "B02 nested stale child graph insertion into fresh capture after epoch change rejected");
    }

    // R6-4. B03 (P1!): Completed-but-failed canary uses bounded cleanup (never blocking clear_fault_buffers),
    //       quarantines cleanly if bounded cleanup fails, AND partial stream-destroy failure during
    //       q4g_tp_reclaim_quarantined_resources removes destroyed stream from watch_streams!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        // Completed-but-failed canary (numeric mismatch, fail_side=3, fail_op=0): bounded cleanup succeeds,
        // disables device_sync without quarantining communicator!
        const bool canary_res = comm.test_run_canary_emu(1 /*DeviceSync*/, 3, 0, 0);
        const bool bounded_failed_ok = !canary_res && !comm.is_quarantined() && !comm.supports_rank_device_sync(64u);
        // Completed-but-failed canary whose bounded cleanup fails (fail_side=3, fail_op=1): quarantines 2-stream node!
        (void) maya::tp::q4g_tp_reclaim_quarantined_resources();
        const uint64_t tq0 = maya::tp::q4g_tp_quarantined_resource_count();
        maya::tp::TpA2aCommunicator comm_b03b(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm_b03b.test_enable_device_sync_emu();
        const bool canary_res_q = comm_b03b.test_run_canary_emu(1 /*DeviceSync*/, 3, 1, 0);
        const bool bounded_clean_fail_quar = !canary_res_q && comm_b03b.is_quarantined();
        const uint64_t tq1 = maya::tp::q4g_tp_quarantined_resource_count();

        // Partial stream-destroy watch removal on the 2-stream quarantined node:
        // destroys stream 0 (clearing its watch_streams entry), fails stream 1 -> keeps node, retry succeeds cleanly!
        maya::tp::q4g_tp_test_set_fail_reclaim_stream_once(true);
        const size_t rec1 = maya::tp::q4g_tp_reclaim_quarantined_resources();
        const uint64_t tq_mid = maya::tp::q4g_tp_quarantined_resource_count();
        const size_t rec2 = maya::tp::q4g_tp_reclaim_quarantined_resources();
        const uint64_t tq2 = maya::tp::q4g_tp_quarantined_resource_count();
        maya::tp::q4g_tp_test_set_fail_reclaim_stream_once(false);
        check(bounded_failed_ok && bounded_clean_fail_quar && tq1 > tq0 &&
                  rec1 == 0u && tq_mid == tq1 && rec2 >= 1u && tq2 == tq0,
              "B03 completed-failed canary uses bounded cleanup & partial stream-destroy removes destroyed watch cleanly");
    }

    // R6-5. B04 (P1!): Arrival-barrier timeout fails competing atomic probe cleanly while keeping host-visibility
    //       and competing-atomic evidence distinct!
    {
        maya::tp::q4g_tp_test_set_fail_probe_cas_start_timeout(true);
        const auto rep_to = maya::tp::q4g_tp_test_run_b04_probes_emu();
        q4g_peer_invalidate_all();
        maya::tp::TpA2aCommunicator comm_to({ 0, 1 }, 1024u, maya::tp::AllReduceMode::Auto);
        q4g_peer_edge_caps ec_to{};
        const bool have_ec = q4g_peer_get_edge(0, 1, ec_to);
        maya::tp::q4g_tp_test_set_fail_probe_cas_start_timeout(false);
        q4g_peer_invalidate_all();
        const auto rep_ok = maya::tp::q4g_tp_test_run_b04_probes_emu();
        check(rep_to.passed_live_visibility && !rep_to.passed_cas_arbitration &&
                  have_ec && ec_to.host_vis_ok && !ec_to.cas_arb_ok && !ec_to.ordered_sig_ok &&
                  comm_to.effective_mode() == maya::tp::AllReduceMode::HostSummerBf16 &&
                  rep_ok.passed_live_visibility && rep_ok.passed_cas_arbitration,
              "B04 arrival-barrier timeout fails competing CAS cleanly & keeps host_vis_ok / cas_arb_ok distinct");
    }

    // R6-6. B05 (P1!): Cross-thread end_rank_group / abort_rank_group rejected, AND retiring stream L while
    //       capturing stream C stays tracked clears last_rank_stream by exact stream identity!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        const uint64_t gg = comm.begin_rank_group(false);
        bool xthread_end_rej = false, xthread_abort_rej = false;
        std::thread intruder([&]() {
            try { comm.end_rank_group(gg); } catch (const std::runtime_error &) { xthread_end_rej = true; }
            try { comm.abort_rank_group(gg); } catch (const std::runtime_error &) { xthread_abort_rej = true; }
        });
        intruder.join();
        comm.end_rank_group(gg);  // owning thread still owns & closes cleanly!

        // Stream L (live) + Stream C (capturing) on rank 0: flush retires L while keeping C tracked!
        q4g_stream_t sL = nullptr, sC = nullptr, sL2 = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sL, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sC, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sL2, Q4G(StreamNonBlocking)));
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        // Live op on sL
        comm.test_preseed_sync_flags_emu(1u);
        comm.test_preseed_sync_commit_emu(1u, true, true);
        const uint64_t g1 = comm.begin_rank_group(false);
        comm.all_reduce_rank_on_stream(0, sL, d_in[0], d_out[0], 64u, nullptr, g1);
        comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, g1);
        comm.end_rank_group(g1);
        // Capturing op on sC (rank 0 only, keep sC capturing across flush!)
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamBeginCapture)(sC, Q4G(StreamCaptureModeRelaxed)));
        comm.all_reduce_rank_on_stream(0, sC, d_in[0], d_out[0], 64u, nullptr);
        comm.flush_rank_accounting(false, 0u, 0u);  // retires sL, keeps sC tracked!
        const size_t tracked_with_C = comm.tracked_stream_count(0);
        // Destroy retired sL IMMEDIATELY while sC stays capturing!
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamDestroy)(sL));
        sL = nullptr;
        // Next live submission on sL2 MUST NOT query destroyed sL (rank_stream_switch_count unchanged)!
        const uint64_t sw0 = comm.rank_stream_switch_count();
        comm.test_preseed_sync_flags_emu(2u);
        comm.test_preseed_sync_commit_emu(2u, true, true);
        const uint64_t g2 = comm.begin_rank_group(false);
        comm.all_reduce_rank_on_stream(0, sL2, d_in[0], d_out[0], 64u, nullptr, g2);
        comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, g2);
        comm.end_rank_group(g2);
        const uint64_t sw1 = comm.rank_stream_switch_count();
        q4g_graph_t gC = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamEndCapture)(sC, &gC));
        if (gC) (void) Q4G(GraphDestroy)(gC);
        comm.flush_rank_accounting(false, 0u, 0u);
        (void) Q4G(StreamDestroy)(sC);
        (void) Q4G(StreamDestroy)(sL2);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(xthread_end_rej && xthread_abort_rej && tracked_with_C == 1u && sw1 == sw0,
              "B05 cross-thread end/abort_rank_group rejected & retiring stream L clears last_rank_stream despite capturing C");
    }

    // R6-7. R33 + B11 + N05 (P0/P1!): Mixed-stride 1 & 3 plan selection, pre-launch duplicate/eager overlap
    //       rejection, AND cross-step partial launch mask refusal!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_graph_barrier_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<void *> st = { comm.stream_handle(0), comm.stream_handle(1) };

        struct PBundle {
            uint64_t         uids[2]   = {};
            q4g_graph_t      graphs[2] = {};
            q4g_graph_exec_t execs[2]  = {};
        };
        uint64_t uid_seq = 0x50000u;
        auto cap = [&](int n_ops) -> PBundle {
            PBundle b{};
            for (int r = 0; r < 2; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[r]), Q4G(StreamCaptureModeRelaxed)));
            }
            for (int r = 0; r < 2; ++r) {
                for (int op = 0; op < n_ops; ++op) {
                    comm.graph_barrier_all_reduce_rank(r, st[r], d_in[r], d_out[r], 64u, (uint32_t) op, nullptr);
                }
            }
            for (int r = 0; r < 2; ++r) {
                Q4G_CHECK(Q4G(SetDevice)(r));
                Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[r]), &b.graphs[r]));
                Q4G_CHECK(Q4G(GraphInstantiate)(&b.execs[r], b.graphs[r], nullptr, nullptr, 0));
                b.uids[r] = uid_seq++;
                (void) comm.bind_captured_plan_exec(r, r, b.uids[r]);
            }
            return b;
        };
        auto p_s1 = cap(1);  // stride 1 (offset 0)
        auto p_s3 = cap(3);  // stride 3 (offsets 0, 1, 2)

        // R33: begin_step(1) MUST succeed (min live stride == 1), REJECT p_s3 BEFORE native launch, ACCEPT p_s1!
        comm.graph_barrier_begin_step(st, 1u);
        bool s3_rejected = false;
        try {
            (void) comm.admit_captured_plan_launch_for_rank(0, 0, p_s3.uids[0]);
        } catch (const std::invalid_argument &) {
            s3_rejected = true;
        }
        comm.test_preseed_bar_flags_emu(1u);
        comm.test_preseed_bar_commit_emu(1u, true, true);
        const uint64_t ck0 = comm.admit_captured_plan_launch_for_rank(0, 0, p_s1.uids[0]);
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(GraphLaunch)(p_s1.execs[0], reinterpret_cast<q4g_stream_t>(st[0])));
        const uint64_t t0 = comm.commit_admitted_plan_launch(ck0);
        // N05: Duplicate replay on rank 0 AND conflicting eager seq_off=0 MUST BOTH be rejected before launch!
        bool dup_rep_rej = false, eager_overlap_rej = false;
        try { (void) comm.admit_captured_plan_launch_for_rank(0, 0, p_s1.uids[0]); }
        catch (const std::runtime_error &) { dup_rep_rej = true; }
        {
            const uint64_t g_ov = comm.begin_rank_group(false);
            try { comm.graph_barrier_all_reduce_rank(0, st[0], d_in[0], d_out[0], 64u, 0u, nullptr, g_ov); }
            catch (const std::invalid_argument &) { eager_overlap_rej = true; }
            comm.end_rank_group(g_ov);
        }
        const uint64_t ck1 = comm.admit_captured_plan_launch_for_rank(1, 1, p_s1.uids[1]);
        Q4G_CHECK(Q4G(SetDevice)(1));
        Q4G_CHECK(Q4G(GraphLaunch)(p_s1.execs[1], reinterpret_cast<q4g_stream_t>(st[1])));
        const uint64_t t1 = comm.commit_admitted_plan_launch(ck1);
        comm.flush_rank_accounting_for_launch(t1);

        // B11: Cross-step partial launch mask MUST be cleared across step boundaries!
        comm.graph_barrier_begin_step(st, 1u);
        comm.test_preseed_bar_flags_emu(2u);
        comm.test_preseed_bar_commit_emu(2u, true, true);
        const uint64_t ck_p0 = comm.admit_captured_plan_launch_for_rank(0, 0, p_s1.uids[0]);
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(GraphLaunch)(p_s1.execs[0], reinterpret_cast<q4g_stream_t>(st[0])));
        const uint64_t t_p0 = comm.commit_admitted_plan_launch(ck_p0);
        comm.flush_rank_accounting(false, 0u, 0u);  // clears partial mask!
        comm.graph_barrier_begin_step(st, 1u);
        comm.test_preseed_bar_flags_emu(3u);
        comm.test_preseed_bar_commit_emu(3u, true, true);
        const uint64_t ck_p1 = comm.admit_captured_plan_launch_for_rank(1, 1, p_s1.uids[1]);
        Q4G_CHECK(Q4G(SetDevice)(1));
        Q4G_CHECK(Q4G(GraphLaunch)(p_s1.execs[1], reinterpret_cast<q4g_stream_t>(st[1])));
        const uint64_t t_p1 = comm.commit_admitted_plan_launch(ck_p1);  // MUST be 0 (not combined with prior step's rank 0)!
        bool xstep_flush_rej = false;
        const uint64_t wb1 = 2ull * 1ull * 64ull * sizeof(uint16_t);
        try { comm.flush_rank_accounting(true, 1u, wb1); }
        catch (const std::invalid_argument &) { xstep_flush_rej = true; }

        for (int r = 0; r < 2; ++r) {
            comm.notify_captured_plan_destroyed(r, p_s1.uids[r]);
            comm.notify_captured_plan_destroyed(r, p_s3.uids[r]);
            (void) Q4G(SetDevice)(r);
            (void) Q4G(GraphExecDestroy)(p_s1.execs[r]);
            (void) Q4G(GraphDestroy)(p_s1.graphs[r]);
            (void) Q4G(GraphExecDestroy)(p_s3.execs[r]);
            (void) Q4G(GraphDestroy)(p_s3.graphs[r]);
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(s3_rejected && t0 == 0u && dup_rep_rej && eager_overlap_rej && t1 != 0u &&
                  t_p0 == 0u && t_p1 == 0u && xstep_flush_rej,
              "R33/N05/B11 mixed-stride 1 vs 3 selection, duplicate/eager overlap refused pre-launch, cross-step partial mask cleared");
    }

    // R6-8. A06 (P0!): Uncoordinated invalid first live arrival (null rank arg BEFORE peer arrives) leaves failed
    //       attempt identity & quarantines so a corrected retry can NEVER pair with a late original peer!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        bool first_null_rej = false;
        try {
            comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), nullptr, d_out[0], 64u);
        } catch (const std::invalid_argument &) {
            first_null_rej = true;
        }
        const uint64_t l0 = comm.gpu_launch_count();
        std::atomic<int> pair_threw{0};
        std::thread t_retry([&]() {
            try { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u); }
            catch (const std::runtime_error &) { pair_threw.fetch_add(1, std::memory_order_relaxed); }
        });
        std::thread t_late([&]() {
            try { comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u); }
            catch (const std::runtime_error &) { pair_threw.fetch_add(1, std::memory_order_relaxed); }
        });
        t_retry.join();
        t_late.join();
        const uint64_t l1 = comm.gpu_launch_count();
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(first_null_rej && comm.is_quarantined() && pair_threw.load() == 2 && l1 == l0,
              "A06 invalid live first arrival blocks corrected retry from pairing with late original peer (0 launches)");
    }

    // R6-9. R34 (P1! / N10): Positive arrival signal + competing retirement poll while paused, PLUS TWO complete
    //       1,025-op fast_1k bursts separated by sync_all() (proving fast checkpoint head/tail reset cleanly)!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        comm.test_enable_fast_1k_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        for (int r = 0; r < 2; ++r) {
            std::vector<float> v(256u, 1.0f + (float) r);
            maya::tp::tp_copy_h2d(r, d_in[r], v.data(), 256u * sizeof(float));
        }
        for (uint64_t step = 1u; step <= 15u; ++step) {
            comm.test_preseed_sync_flags_emu(step);
            comm.test_preseed_sync_commit_emu(step, true, true);
            const uint64_t gg = comm.begin_rank_group(false);
            comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg);
            comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, gg);
            comm.end_rank_group(gg);
        }
        comm.test_preseed_sync_flags_emu(16u);
        comm.test_preseed_sync_commit_emu(16u, true, true);
        comm.set_test_pause_before_rank_ev_record(true);
        std::thread t0([&]() { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u); });
        std::thread t1([&]() { comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u); });
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (!comm.test_rank_ev_pause_arrived() && std::chrono::steady_clock::now() < dl) {
            std::this_thread::yield();
        }
        const bool arrived_pos = comm.test_rank_ev_pause_arrived();
        // Competing retirement poll WHILE rank 1 is proven paused before EventRecord!
        comm.test_poll_retire_completed_groups();
        const uint64_t calls_during_pause = comm.stats_snapshot().calls;
        comm.set_test_pause_before_rank_ev_record(false);
        t0.join();
        t1.join();
        comm.test_poll_retire_completed_groups();
        const uint64_t calls_after_resume = comm.stats_snapshot().calls;
        comm.sync_all();
        comm.reset_stats();

        // Two complete 1,025-op fast_1k bursts separated by sync_all()!
        std::vector<const float *> cin = { d_in[0], d_in[1] };
        void * fst[2] = { comm.stream_handle(0), comm.stream_handle(1) };
        bool burst1_ok = true, burst2_ok = true;
        for (int i = 0; i < 1025; ++i) {
            if (!comm.try_all_reduce_fast_1k(fst, cin.data(), d_out, 64u)) { burst1_ok = false; break; }
        }
        comm.sync_all();
        const uint64_t after_b1 = comm.stats_snapshot().fast_1k_calls;
        for (int i = 0; i < 1025; ++i) {
            if (!comm.try_all_reduce_fast_1k(fst, cin.data(), d_out, 64u)) { burst2_ok = false; break; }
        }
        comm.sync_all();
        const uint64_t after_b2 = comm.stats_snapshot().fast_1k_calls;
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(arrived_pos && calls_during_pause == 0u && calls_after_resume == 16u &&
                  burst1_ok && after_b1 == 1025u && burst2_ok && after_b2 == 2050u,
              "R34 positive pause arrival + competing poll blocks early credit; two 1,025-op fast_1k bursts across sync_all succeed");
    }

    // R6-10. R41 (P1!): Unstriped aliased host-summer failure (stage 7) AND post-handoff return-stream failure
    //        (stage 8) BOTH latch needs_input_refill() and refuse retry until clear_fault_and_reset()!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::HostSummerBf16);
        float * d_alias[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 64u * sizeof(float))),
                               static_cast<float *>(maya::tp::tp_dev_alloc(1, 64u * sizeof(float))) };
        std::vector<const float *> cin = { d_alias[0], d_alias[1] };
        std::vector<float *>       cou = { d_alias[0], d_alias[1] };
        std::vector<float> v0(64u, 1.0f), v1(64u, 2.0f);
        maya::tp::tp_copy_h2d(0, d_alias[0], v0.data(), 64u * sizeof(float));
        maya::tp::tp_copy_h2d(1, d_alias[1], v1.data(), 64u * sizeof(float));

        // 10a. Unstriped aliased failure on rank 1 after rank 0 already wrote 3.0f!
        comm.set_test_fail_stripe(0, 7);
        bool unstriped_threw = false;
        try { comm.all_reduce(cin, cou, 64u); } catch (const std::runtime_error &) { unstriped_threw = true; }
        comm.set_test_fail_stripe(-1, 0);
        const bool refill_unstriped = comm.needs_input_refill();
        bool retry_refused1 = false;
        try { comm.all_reduce(cin, cou, 64u); } catch (const std::runtime_error &) { retry_refused1 = true; }
        comm.clear_fault_and_reset();

        // 10b. Post-handoff return-stream failure on all_reduce_on_streams (HostSummerBf16 + aliased)!
        q4g_stream_t ext_s[2] = { nullptr, nullptr };
        for (int r = 0; r < 2; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamCreateWithFlags)(&ext_s[r], Q4G(StreamNonBlocking)));
        }
        maya::tp::tp_copy_h2d(0, d_alias[0], v0.data(), 64u * sizeof(float));
        maya::tp::tp_copy_h2d(1, d_alias[1], v1.data(), 64u * sizeof(float));
        comm.set_test_fail_stripe(0, 8);
        bool handoff_threw = false;
        try {
            comm.all_reduce_on_streams({ ext_s[0], ext_s[1] }, cin, cou, 64u);
        } catch (const std::runtime_error &) {
            handoff_threw = true;
        }
        comm.set_test_fail_stripe(-1, 0);
        const bool refill_handoff = comm.needs_input_refill();
        bool retry_refused2 = false;
        try { comm.all_reduce(cin, cou, 64u); } catch (const std::runtime_error &) { retry_refused2 = true; }
        comm.clear_fault_and_reset();
        const bool cleared_after_reset = !comm.needs_input_refill();
        for (int r = 0; r < 2; ++r) {
            (void) Q4G(SetDevice)(r);
            (void) Q4G(StreamDestroy)(ext_s[r]);
            maya::tp::tp_dev_free(r, d_alias[r]);
        }
        check(unstriped_threw && refill_unstriped && retry_refused1 &&
                  handoff_threw && refill_handoff && retry_refused2 && cleared_after_reset,
              "R41 unstriped aliased failure AND return-stream handoff failure latch needs_input_refill until reset");
    }

    // R6-11. R43 (P0! / N10): Positive pause-at-retire-query overlap with fault injection & bound serial capture
    //        rotation, PLUS emitter-catch lock-hold test (failed rank holds fault_mu while publishing closure so
    //        sibling never emits)!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        comm.test_enable_graph_barrier_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        q4g_stream_t cap_s0 = nullptr, cap_s1 = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&cap_s0, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(SetDevice)(1));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&cap_s1, Q4G(StreamNonBlocking)));

        int      overlap_hits       = 0;
        int      unexpected_errors  = 0;
        uint64_t r43_uid            = 0x90000u;
        for (int iter = 0; iter < 4; ++iter) {
            // Arm rank checkpoint 0 (16 completed live ops).
            for (uint64_t step = 1u; step <= 16u; ++step) {
                comm.test_preseed_sync_flags_emu(step);
                comm.test_preseed_sync_commit_emu(step, true, true);
                const uint64_t gg = comm.begin_rank_group(false);
                comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg);
                comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, gg);
                comm.end_rank_group(gg);
            }
            // Prepare complete, fully-bound serial barrier capture plan across ranks 0 & 1.
            // bind_captured_plan_exec auto-freezes active_cap_plan once all ranks bind.
            q4g_graph_t g0 = nullptr, g1 = nullptr;
            Q4G_CHECK(Q4G(SetDevice)(0));
            Q4G_CHECK(Q4G(StreamBeginCapture)(cap_s0, Q4G(StreamCaptureModeRelaxed)));
            comm.graph_barrier_all_reduce_rank(0, cap_s0, d_in[0], d_out[0], 64u, 0u, nullptr);
            Q4G_CHECK(Q4G(StreamEndCapture)(cap_s0, &g0));
            const uint64_t u0 = r43_uid++;
            (void) comm.bind_captured_plan_exec(0, 0, u0, nullptr, cap_s0);
            Q4G_CHECK(Q4G(SetDevice)(1));
            Q4G_CHECK(Q4G(StreamBeginCapture)(cap_s1, Q4G(StreamCaptureModeRelaxed)));
            comm.graph_barrier_all_reduce_rank(1, cap_s1, d_in[1], d_out[1], 64u, 0u, nullptr);
            Q4G_CHECK(Q4G(StreamEndCapture)(cap_s1, &g1));
            const uint64_t u1 = r43_uid++;
            (void) comm.bind_captured_plan_exec(1, 1, u1, nullptr, cap_s1);

            // Start fresh capture on cap_s0 overlapping checkpoint retirement and fault injection.
            q4g_graph_t g0_next = nullptr;
            Q4G_CHECK(Q4G(SetDevice)(0));
            Q4G_CHECK(Q4G(StreamBeginCapture)(cap_s0, Q4G(StreamCaptureModeRelaxed)));

            // Pause t_retire AFTER snapshotting checkpoint 0 and BEFORE EventQuery/poll_live_fault so fault
            // injection and rotation genuinely overlap checkpoint inspection!
            comm.set_test_pause_before_retire_query(true);
            std::atomic<bool> rotate_done{false};
            std::thread t_retire([&]() {
                try {
                    comm.test_poll_retire_completed_groups();
                } catch (const std::runtime_error &) {
                } catch (...) {
                    ++unexpected_errors;
                }
            });
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (!comm.test_retire_query_pause_arrived() && std::chrono::steady_clock::now() < dl) {
                std::this_thread::yield();
            }
            if (comm.test_retire_query_pause_arrived()) ++overlap_hits;
            std::thread t_rotate([&]() {
                try {
                    comm.graph_barrier_all_reduce_rank(0, cap_s0, d_in[0], d_out[0], 64u, 0u, nullptr);
                } catch (const std::runtime_error &) {
                } catch (const std::invalid_argument &) {
                } catch (...) {
                    ++unexpected_errors;
                }
                rotate_done.store(true, std::memory_order_release);
            });
            // Inject fault WHILE t_retire is proven paused mid-inspection, then unpause t_retire!
            comm.set_test_inject_fault(0u, 1u, 0u, q4k_tp_algo_device_sync);
            comm.set_test_pause_before_retire_query(false);
            t_retire.join();
            t_rotate.join();

            (void) Q4G(SetDevice)(0); (void) Q4G(StreamEndCapture)(cap_s0, &g0_next);
            if (g0_next) (void) Q4G(GraphDestroy)(g0_next);
            if (g0) (void) Q4G(GraphDestroy)(g0);
            (void) Q4G(SetDevice)(1);
            if (g1) (void) Q4G(GraphDestroy)(g1);
            comm.notify_captured_plan_destroyed(0, u0);
            comm.notify_captured_plan_destroyed(1, u1);
            comm.clear_fault_and_reset();
        }

        // R43-b: Emitter-catch lock hold: both ranks pass preflight, rank 0 pauses right before fault_mu,
        // rank 1 fails launch under fault_mu and holds fault_mu while publishing closure + bumping abort_seq,
        // then delays exclusive abort by 40ms -> rank 0 MUST throw with 0 GPU launches emitted!
        comm.set_test_fail_launch_rank(1);
        comm.set_test_delay_exclusive_abort_ms(40);
        comm.set_test_pause_rank0_after_preflight(true);
        comm.test_preseed_sync_flags_emu(1u);
        comm.test_preseed_sync_commit_emu(1u, true, true);
        const uint64_t l_pre_em = comm.gpu_launch_count();
        std::atomic<bool> r0_em_threw{false}, r1_em_threw{false};
        std::thread t_em0([&]() {
            try { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u); }
            catch (const std::runtime_error &) { r0_em_threw.store(true, std::memory_order_release); }
        });
        std::thread t_em1([&]() {
            try { comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u); }
            catch (const std::runtime_error &) { r1_em_threw.store(true, std::memory_order_release); }
        });
        const auto dl_em = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while ((!comm.test_rank0_after_preflight_arrived() || !comm.is_quarantined()) &&
               std::chrono::steady_clock::now() < dl_em) {
            std::this_thread::yield();
        }
        comm.set_test_pause_rank0_after_preflight(false);
        t_em0.join();
        t_em1.join();
        const uint64_t l_post_em = comm.gpu_launch_count();
        comm.set_test_fail_launch_rank(-1);
        comm.set_test_delay_exclusive_abort_ms(0);
        comm.clear_fault_and_reset();

        (void) Q4G(SetDevice)(0); (void) Q4G(StreamDestroy)(cap_s0);
        (void) Q4G(SetDevice)(1); (void) Q4G(StreamDestroy)(cap_s1);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(overlap_hits == 4 && unexpected_errors == 0 && r0_em_threw.load() && r1_em_threw.load() &&
                  l_post_em == l_pre_em,
              "R43 proven retire/fault/rotation overlap (4/4) & emitter-catch lock hold blocks sibling launch (0 launches)");
    }

    // R6-12. R44 + R45 (P1! / N10): Concurrent descriptor construction vs clear_fault_and_reset asserting real
    //        attempts, completed resets, exact error types & post-stress collective, PLUS reset_stats() guard!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<const float *> cin = { d_in[0], d_in[1] };
        std::vector<float *>       cou = { d_out[0], d_out[1] };
        std::vector<float> h0(256u, 3.0f), h1(256u, 4.0f), gout(256u, 0.0f);
        maya::tp::tp_copy_h2d(0, d_in[0], h0.data(), 256u * sizeof(float));
        maya::tp::tp_copy_h2d(1, d_in[1], h1.data(), 256u * sizeof(float));

        // R44: Concurrent descriptor construction inside all_reduce_rank_on_stream vs clear_fault_and_reset()!
        std::atomic<bool>     stop_desc{false};
        std::atomic<uint64_t> desc_attempts{0u};
        std::atomic<int>      desc_unexpected{0};
        std::atomic<int>      resets_ok{0};
        std::atomic<int>      resets_unexpected{0};
        std::thread t_desc([&]() {
            while (!stop_desc.load(std::memory_order_acquire)) {
                desc_attempts.fetch_add(1u, std::memory_order_relaxed);
                uint64_t g = 0u;
                try {
                    g = comm.begin_rank_group(false);
                    comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, g);
                    comm.abort_rank_group(g);
                } catch (const std::runtime_error &) {
                    if (g != 0u) { try { comm.abort_rank_group(g); } catch (...) {} }
                } catch (const std::invalid_argument &) {
                    if (g != 0u) { try { comm.abort_rank_group(g); } catch (...) {} }
                } catch (...) {
                    desc_unexpected.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
        for (int i = 0; i < 6; ++i) {
            try {
                comm.clear_fault_and_reset();
                resets_ok.fetch_add(1, std::memory_order_relaxed);
            } catch (const std::runtime_error &) {
                // Expected if an active staged group lease is open at that instant.
            } catch (...) {
                resets_unexpected.fetch_add(1, std::memory_order_relaxed);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        stop_desc.store(true, std::memory_order_release);
        t_desc.join();
        comm.clear_fault_and_reset();
        // Verify clean post-stress collective produces exact sum (3.0 + 4.0 = 7.0)!
        comm.all_reduce(cin, cou, 128u);
        comm.sync_all();
        maya::tp::tp_copy_d2h(0, gout.data(), d_out[0], 128u * sizeof(float));
        bool post_r44_exact = true;
        for (size_t i = 0; i < 128u; ++i) {
            if (std::fabs(gout[i] - 7.0f) > 1e-2f) { post_r44_exact = false; break; }
        }
        comm.reset_stats();

        // R45: reset_stats() MUST refuse while deferred credit token is pending, succeed after commit,
        // and reject old tokens across the bumped reset_epoch!
        const auto tok = comm.all_reduce_deferred_credit(cin, cou, 128u);
        bool reset_refused_pending = false;
        try { comm.reset_stats(); } catch (const std::runtime_error &) { reset_refused_pending = true; }
        comm.commit_deferred_credit(tok);
        const uint64_t calls_before_reset = comm.stats_snapshot().calls;
        comm.reset_stats();
        const uint64_t calls_after_reset = comm.stats_snapshot().calls;
        bool old_tok_rej = false;
        try { comm.commit_deferred_credit(tok); } catch (const std::invalid_argument &) { old_tok_rej = true; }
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(desc_attempts.load() > 0u && resets_ok.load() > 0 && desc_unexpected.load() == 0 &&
                  resets_unexpected.load() == 0 && post_r44_exact &&
                  reset_refused_pending && calls_before_reset == 1u && calls_after_reset == 0u && old_tok_rej,
              "R44/R45 concurrent descriptor vs reset real overlap/results clean; reset_stats refuses pending handoff & bumps epoch");
    }

    // R6-13. R50 (N10): Delayed stream A held pending -> stream B bank-0 reuse (A, B, B sequence) asserting exact
    //        per-step send_bank_wait_count deltas (0 -> 0 -> 1 specifically on bank-0 reuse)!
    {
        maya::tp::TpA2aCommunicator c1({ 0 }, 1024u, maya::tp::AllReduceMode::P2pA2aDirect);
        q4g_stream_t sA = nullptr, sB = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sA, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&sB, Q4G(StreamNonBlocking)));
        float * inA  = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        float * outA = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        float * inB  = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        float * outB = static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float)));
        std::vector<float> hA(256u, 4.25f), hB(256u, -9.5f), gA(256u, 0.0f), gB(256u, 0.0f);
        maya::tp::tp_copy_h2d(0, inA, hA.data(), 256u * sizeof(float));
        maya::tp::tp_copy_h2d(0, inB, hB.data(), 256u * sizeof(float));
        q4g_ctx_test_set_delay_stream_query(sA, true);               // Hold stream A pending!
        c1.all_reduce_on_streams({ sA }, { inA }, { outA }, 256u);  // bank 0 on sA
        const uint64_t w_after_a = c1.send_bank_wait_count();
        c1.all_reduce_on_streams({ sB }, { inB }, { outB }, 256u);  // bank 1 on sB (different bank!)
        const uint64_t w_after_b1 = c1.send_bank_wait_count();
        c1.all_reduce_on_streams({ sB }, { inB }, { outB }, 256u);  // bank 0 REUSED ON sB -> MUST fence sA!
        const uint64_t w_after_b2 = c1.send_bank_wait_count();
        q4g_ctx_test_set_delay_stream_query(sA, false);
        c1.sync_all();
        maya::tp::tp_copy_d2h(0, gA.data(), outA, 256u * sizeof(float));
        maya::tp::tp_copy_d2h(0, gB.data(), outB, 256u * sizeof(float));
        bool ok = (w_after_a == 0u && w_after_b1 == 0u && w_after_b2 == 1u);
        for (size_t i = 0; i < 256u && ok; ++i) {
            if (std::fabs(gA[i] - 4.25f) > 1e-2f || std::fabs(gB[i] - (-9.5f)) > 1e-2f) ok = false;
        }
        (void) Q4G(SetDevice)(0);
        (void) Q4G(StreamDestroy)(sA);
        (void) Q4G(StreamDestroy)(sB);
        maya::tp::tp_dev_free(0, inA);
        maya::tp::tp_dev_free(0, outA);
        maya::tp::tp_dev_free(0, inB);
        maya::tp::tp_dev_free(0, outB);
        check(ok, "R50 held stream A -> B -> B fences bank-0 reuse on exact 3rd call (0 -> 0 -> 1) with exact outputs");
    }

    // R6-14. B09 (P1! / N10): Separate scratch-only / out-only unaligned offsets PLUS 16-byte aligned undersized
    //        scratch buffer with guard sentinels untouched!
    {
        bool b09_sep_ok = true;
        for (int kH : { 4, 8 }) {
            constexpr int kKL = 512, kROT = 64, kKR = kKL + kROT, kS = 32;
            std::vector<float> q((size_t) kH * (size_t) kKR, 0.0f);
            std::vector<float> kv((size_t) kS * (size_t) kKR, 0.0f);
            for (int h = 0; h < kH; ++h) {
                for (int d = 0; d < kKR; ++d) q[(size_t) h * (size_t) kKR + (size_t) d] = 0.03f * (float) ((h + d) % 7 - 3);
            }
            for (int s = 0; s < kS; ++s) {
                for (int d = 0; d < kKR; ++d) kv[(size_t) s * (size_t) kKR + (size_t) d] = 0.05f * (float) ((s + d) % 11 - 5);
            }
            const float scale = 1.0f / std::sqrt((float) kKR);
            std::vector<float> ref((size_t) kH * (size_t) kKL, 0.0f);
            q4a_hy4 a_ref{};
            a_ref.op = q4_hy4_mla_attn; a_ref.x = q.data(); a_ref.state = kv.data(); a_ref.out = ref.data();
            a_ref.H = kH; a_ref.T = 1; a_ref.kv_cap = kS; a_ref.pos0 = kS - 1;
            a_ref.KL = kKL; a_ref.ROT = kROT; a_ref.KM = kKR; a_ref.attn_scale = scale;
            q4g_hy4_ext(nullptr, a_ref, false, false, 0u);

            // (a) Aligned out + unaligned scratch (+1 float) with large capacity
            std::vector<float> out_al_buf((size_t) kH * (size_t) kKL + 16u, -777.0f);
            float * out_al = out_al_buf.data();
            while ((reinterpret_cast<uintptr_t>(out_al) & 15u) != 0u) ++out_al;
            std::vector<float> scr_un((size_t) kH * 32u * 516u + 8u, -333.0f);
            q4a_hy4 a1 = a_ref;
            a1.out = out_al;
            a1.scratch = scr_un.data() + 1;
            q4g_hy4_ext(nullptr, a1, true, false, (scr_un.size() - 1u) * sizeof(float));
            if (scr_un[0] != -333.0f) b09_sep_ok = false;
            for (size_t i = 0; i < ref.size() && b09_sep_ok; ++i) {
                if (std::fabs(out_al[i] - ref[i]) > 1e-3f) b09_sep_ok = false;
            }

            // (b) Unaligned out (+1 float) + 16-byte aligned full scratch
            std::vector<float> out_un((size_t) kH * (size_t) kKL + 8u, -444.0f);
            std::vector<float> scr_al((size_t) kH * 32u * 516u + 16u, -555.0f);
            float * scr_al_p = scr_al.data();
            while ((reinterpret_cast<uintptr_t>(scr_al_p) & 15u) != 0u) ++scr_al_p;
            q4a_hy4 a2 = a_ref;
            a2.out = out_un.data() + 1;
            a2.scratch = scr_al_p;
            q4g_hy4_ext(nullptr, a2, true, false, (size_t) kH * 32u * 516u * sizeof(float));
            if (out_un[0] != -444.0f || out_un[1u + ref.size()] != -444.0f) b09_sep_ok = false;
            for (size_t i = 0; i < ref.size() && b09_sep_ok; ++i) {
                if (std::fabs(out_un[1u + i] - ref[i]) > 1e-3f) b09_sep_ok = false;
            }

            // (c) 16-byte aligned UNDERSIZED scratch buffer (128 floats + guard sentinels): Split-K MUST NOT write!
            std::vector<float> short_scr(256u, -888.0f);
            float * short_p = short_scr.data() + 16u;
            while ((reinterpret_cast<uintptr_t>(short_p) & 15u) != 0u) ++short_p;
            std::fill(out_al_buf.begin(), out_al_buf.end(), -777.0f);
            q4a_hy4 a3 = a_ref;
            a3.out = out_al;
            a3.scratch = short_p;
            q4g_hy4_ext(nullptr, a3, true, false, 128u * sizeof(float));
            for (float v : short_scr) {
                if (v != -888.0f) { b09_sep_ok = false; break; }
            }
            for (size_t i = 0; i < ref.size() && b09_sep_ok; ++i) {
                if (std::fabs(out_al[i] - ref[i]) > 1e-3f) b09_sep_ok = false;
            }
        }
        check(b09_sep_ok,
              "B09 separate scratch-only / out-only unaligned offsets & 16B-aligned undersized scratch preserve all guards");
    }
}

void test_r7_closure_discriminators() {
    ScopedEnv peer_on("MAYA_Q4_GPU_PEER", nullptr);
    q4g_peer_invalidate_all();

    // R7-1. R52 (P0!): Cross-device portable pinned & mapped host allocation teardown protection:
    //       alloc on dev 0, copy on dev 1 copy queue, delay ONLY dev 1 copy queue (dev 0 completely idle!) ->
    //       host allocs MUST stay quarantined until dev 1 copy queue retires, then reclaim cleanly!
    {
        (void) q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q0 = q4g_ctx_quarantined_resource_count();
        void * dev1_copy_s = nullptr;
        {
            MinimalCtxOps ctx({ 0, 1 });
            void * h_pin = ctx.alloc(0, 4096u, q4_mem::host_pinned);
            void * h_map = ctx.alloc(0, 4096u, q4_mem::host_mapped);
            void * d1    = ctx.alloc(1, 4096u, q4_mem::device);
            std::memset(h_pin, 0x3c, 4096u);
            std::memset(h_map, 0x71, 4096u);
            // Upload from dev-0 portable host buffers on dev 1's copy queue!
            ctx.copy(q4_launch{ 1, q4_queue_copy }, d1, h_pin, 4096u);
            ctx.copy(q4_launch{ 1, q4_queue_copy }, d1, h_map, 4096u);
            dev1_copy_s = ctx.stream(q4_launch{ 1, q4_queue_copy });
            // Delay ONLY dev 1's copy queue; dev 0 queues remain 100% idle!
            q4g_ctx_test_set_delay_stream_query(dev1_copy_s, true);
            // Leave allocations tracked through ~q4g_ops_base() teardown.
        }
        const uint64_t q_after_dtor = q4g_ctx_quarantined_resource_count();
        (void) q4g_ctx_reclaim_quarantined_resources();
        const size_t   rec_while_held = q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q_still_held   = q4g_ctx_quarantined_resource_count();
        q4g_ctx_test_set_delay_stream_query(dev1_copy_s, false);
        const size_t   rec_after_clear = q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q_final         = q4g_ctx_quarantined_resource_count();
        // h_pin + h_map + d1 + dev1_copy_s (>= 4 nodes) MUST stay quarantined while dev 1 copy queue delayed!
        check(q_after_dtor >= q0 + 4u && rec_while_held == 0u && q_still_held >= q0 + 4u &&
                  rec_after_clear >= 4u && q_final == q0,
              "R52 cross-device portable host_pinned/host_mapped stay quarantined while dev-1 copy queue delayed (dev 0 idle)");
    }

    // R7-2. A03 (P0! Reopened): Unknown remote writer permanent hold:
    //       when dev 0 is marked drain-unsafe with unknown remote writers (and ZERO stream delay hooks!),
    //       releasing an alloc on dev 0 MUST set proof_missing permanent hold (reclaim returns 0, never local-only fence)!
    {
        (void) q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q0 = q4g_ctx_quarantined_resource_count();
        {
            MinimalCtxOps ctx({ 0, 1 });
            void * d0 = ctx.alloc(0, 4096u, q4_mem::device);
            const int   rt_devs[2] = { 0, 1 };
            const void * streams[2] = { ctx.stream(q4_launch{ 0, q4_queue_compute }),
                                        ctx.stream(q4_launch{ 1, q4_queue_compute }) };
            ctx.mark_device_drain_unsafe_peer_writers(0, rt_devs, streams, 2u, /*unknown_remote_writers=*/true);
            ctx.release(0, d0, q4_mem::device);
        }
        const uint64_t q_after = q4g_ctx_quarantined_resource_count();
        const size_t   rec1    = q4g_ctx_reclaim_quarantined_resources();
        const size_t   rec2    = q4g_ctx_reclaim_quarantined_resources();
        const uint64_t q_held  = q4g_ctx_quarantined_resource_count();
        check(q_after > q0 && rec1 == 0u && rec2 == 0u && q_held >= q0 + 1u,
              "A03 unknown remote writer keeps proof_missing permanent hold (reclaim returns 0 without local-fence downgrade)");
    }

    // R7-3. B04 (P1!): Unsupported native peer atomic link skips ALL remote CAS & competing atomic add/swap probes
    //       cleanly while preserving independent copy_push/copy_pull/copy_d2d/host_vis evidence!
    //       P6-HF1 (Fix 3): When Access==1 and NativeAtomic==0, plain kernel P2P read/write + ordered_store_ok
    //       authorizes P2pA2aDirect with non-atomic 2PC, bar_ready, device_sync_ready, and bounded fault latching!
    {
        q4g_peer_invalidate_all();
        maya::tp::q4g_tp_test_set_force_unsupported_atomic_link(true);
        const uint64_t atom0 = maya::tp::q4g_tp_test_atomic_probe_launch_count();
        maya::tp::TpA2aCommunicator comm_noatom({ 0, 1 }, 1024u, maya::tp::AllReduceMode::Auto);
        const uint64_t atom1 = maya::tp::q4g_tp_test_atomic_probe_launch_count();
        q4g_peer_edge_caps ec{};
        const bool have_ec = q4g_peer_get_edge(0, 1, ec);
        const bool p2p_direct_ok = comm_noatom.full_p2p_mesh() &&
                                   comm_noatom.effective_mode() == maya::tp::AllReduceMode::P2pA2aDirect &&
                                   comm_noatom.uses_non_atomic_2pc();
        comm_noatom.test_enable_graph_barrier_emu();
        comm_noatom.test_enable_device_sync_emu();
        const bool bar_and_sync_ok = comm_noatom.supports_graph_barrier() &&
                                     comm_noatom.supports_rank_device_sync(1024u);

        // Verify non-atomic 2PC agreement (non_atomic_2pc=1): healthy commit + timeout abort + fault latch!
        uint64_t na_votes[q4k_tp_2pc_slots * q4k_tp_max_ranks]{};
        uint64_t na_decs[q4k_tp_2pc_slots]{};
        uint64_t na_acks[q4k_tp_2pc_slots * q4k_tp_max_ranks]{};
        uint64_t na_pdec[2][q4k_tp_2pc_slots]{};
        uint32_t na_frec[2][q4k_tp_fault_words]{};
        uint32_t na_fwin[2]{};
        auto make_na_hdr = [&](int rank, uint64_t gen, uint64_t timeout_ticks) {
            q4a_tp_2pc_header h{};
            h.n_ranks         = 2;
            h.my_rank         = rank;
            h.explicit_gen    = gen;
            h.non_atomic_2pc  = 1u;
            h.timeout_ticks   = timeout_ticks;
            h.coord_votes     = na_votes;
            h.coord_decisions = na_decs;
            h.coord_acks      = na_acks;
            for (int r = 0; r < 2; ++r) h.peer_decisions[r] = na_pdec[r];
            h.d_fault         = na_frec[rank];
            h.d_fault_winner  = &na_fwin[rank];
            return h;
        };
        std::atomic<bool> na_ok0{false}, na_ok1{false};
        {
            std::thread t0([&]() { na_ok0.store(q4k_tp_2pc_agree_lane0(make_na_hdr(0, 1ull, 500000u)), std::memory_order_release); });
            std::thread t1([&]() { na_ok1.store(q4k_tp_2pc_agree_lane0(make_na_hdr(1, 1ull, 500000u)), std::memory_order_release); });
            t0.join();
            t1.join();
        }
        const bool na_commit_ok = na_ok0.load() && na_ok1.load() && na_frec[0][0] == 0u && na_frec[1][0] == 0u;

        // Omit rank 1 on gen=2 -> rank 0 coordinator MUST time out, abort, and latch fault; late rank 1 sees abort!
        const bool r0_abort_res = q4k_tp_2pc_agree_lane0(make_na_hdr(0, 2ull, 64u));
        const bool r1_abort_res = q4k_tp_2pc_agree_lane0(make_na_hdr(1, 2ull, 64u));
        const bool na_timeout_abort_ok = !r0_abort_res && !r1_abort_res &&
                                         na_frec[0][0] == 1u && na_frec[0][1] == 2u &&
                                         na_frec[0][2] == 0u && na_frec[0][3] == 1u;

        maya::tp::q4g_tp_test_set_force_unsupported_atomic_link(false);
        q4g_peer_invalidate_all();
        check(atom1 == atom0 && have_ec && !ec.native_atomic_supported && !ec.cas_arb_ok && !ec.ordered_sig_ok &&
                  ec.ordered_store_ok && ec.copy_ok && ec.copy_push_ok && ec.copy_pull_ok &&
                  ec.copy_d2d_pull_ok && ec.host_vis_ok,
              "B04 unsupported native atomic link launches 0 remote CAS/atomic probes while preserving copy & host-vis evidence");
        check(p2p_direct_ok && bar_and_sync_ok && na_commit_ok && na_timeout_abort_ok,
              "P6-HF1 Fix3: Access=1 NativeAtomic=0 authorizes P2pA2aDirect, graph barrier, device sync & bounded non-atomic 2PC fault latch");
    }

    // R7-4. B05 (P1!): Foreign thread & stale group_gen submissions rejected BEFORE SetDevice, StreamIsCapturing,
    //       or mutating/revoking active owner group or capture attempt!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        // Start owner group, arm capture-query failure hook -> foreign thread & stale gen MUST NOT reach it!
        const uint64_t gg = comm.begin_rank_group(false);
        comm.set_test_fail_capture_query(true);
        bool foreign_threw = false, stale_gen_threw = false;
        std::thread intruder([&]() {
            try { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg); }
            catch (const std::runtime_error &) { foreign_threw = true; }
            try { comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg + 77u); }
            catch (const std::invalid_argument &) { stale_gen_threw = true; }
        });
        intruder.join();
        const bool not_quar_after_intruder = !comm.is_quarantined();
        comm.set_test_fail_capture_query(false);
        // Owner still completes both ranks & closes group cleanly!
        comm.test_preseed_sync_flags_emu(1u);
        comm.test_preseed_sync_commit_emu(1u, true, true);
        comm.all_reduce_rank_on_stream(0, comm.stream_handle(0), d_in[0], d_out[0], 64u, nullptr, gg);
        comm.all_reduce_rank_on_stream(1, comm.stream_handle(1), d_in[1], d_out[1], 64u, nullptr, gg);
        comm.end_rank_group(gg);
        // Also test foreign invalid-arg submission during an active capture group leaves capture intact!
        q4g_stream_t cs0 = nullptr, cs1 = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0)); Q4G_CHECK(Q4G(StreamCreateWithFlags)(&cs0, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(SetDevice)(1)); Q4G_CHECK(Q4G(StreamCreateWithFlags)(&cs1, Q4G(StreamNonBlocking)));
        Q4G_CHECK(Q4G(SetDevice)(0)); Q4G_CHECK(Q4G(StreamBeginCapture)(cs0, Q4G(StreamCaptureModeRelaxed)));
        Q4G_CHECK(Q4G(SetDevice)(1)); Q4G_CHECK(Q4G(StreamBeginCapture)(cs1, Q4G(StreamCaptureModeRelaxed)));
        const uint64_t cg = comm.begin_rank_group(true);
        comm.all_reduce_rank_on_stream(0, cs0, d_in[0], d_out[0], 64u, nullptr, cg);
        bool foreign_cap_threw = false;
        std::thread cap_intruder([&]() {
            try { comm.all_reduce_rank_on_stream(1, cs1, nullptr, d_out[1], 64u, nullptr, cg); }
            catch (const std::runtime_error &) { foreign_cap_threw = true; }
        });
        cap_intruder.join();
        comm.all_reduce_rank_on_stream(1, cs1, d_in[1], d_out[1], 64u, nullptr, cg);
        comm.end_rank_group(cg);
        q4g_graph_t g0 = nullptr, g1 = nullptr;
        (void) Q4G(SetDevice)(0); (void) Q4G(StreamEndCapture)(cs0, &g0); if (g0) (void) Q4G(GraphDestroy)(g0);
        (void) Q4G(SetDevice)(1); (void) Q4G(StreamEndCapture)(cs1, &g1); if (g1) (void) Q4G(GraphDestroy)(g1);
        comm.flush_rank_accounting(false, 0u, 0u);  // Retire ended capture streams before StreamDestroy!
        (void) Q4G(SetDevice)(0); (void) Q4G(StreamDestroy)(cs0);
        (void) Q4G(SetDevice)(1); (void) Q4G(StreamDestroy)(cs1);
        for (int r = 0; r < 2; ++r) {
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(foreign_threw && stale_gen_threw && not_quar_after_intruder && foreign_cap_threw && !comm.is_quarantined(),
              "B05 foreign/stale submissions rejected before SetDevice/StreamIsCapturing or active group/capture mutation");
    }

    // R7-5. N05 (P0!): Direct admit_captured_plan_launch_for_rank with distinct launch_stream orders via
    //       order_rank_stream_switch and registers stream in tracked_stream_count BEFORE native GraphLaunch!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_graph_barrier_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<void *> st = { comm.stream_handle(0), comm.stream_handle(1) };
        q4g_graph_t gr[2] = {}; q4g_graph_exec_t ex[2] = {};
        for (int r = 0; r < 2; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[r]), Q4G(StreamCaptureModeRelaxed)));
            comm.graph_barrier_all_reduce_rank(r, st[r], d_in[r], d_out[r], 64u, 0u, nullptr);
            Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[r]), &gr[r]));
            Q4G_CHECK(Q4G(GraphInstantiate)(&ex[r], gr[r], nullptr, nullptr, 0));
            (void) comm.bind_captured_plan_exec(r, r, 0x71000u + (uint64_t) r, nullptr, st[r]);
        }
        q4g_stream_t s_alt = nullptr;
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&s_alt, Q4G(StreamNonBlocking)));
        comm.graph_barrier_begin_step(st, 1u);
        const uint64_t sw0 = comm.rank_stream_switch_count();
        const size_t   tr0 = comm.tracked_stream_count(0);
        const uint64_t ck0 = comm.admit_captured_plan_launch_for_rank(0, 0, 0x71000u, s_alt, /*has_launch_stream=*/true);
        const uint64_t sw1 = comm.rank_stream_switch_count();
        const size_t   tr1 = comm.tracked_stream_count(0);
        comm.test_preseed_bar_flags_emu(1u);
        comm.test_preseed_bar_commit_emu(1u, true, true);
        Q4G_CHECK(Q4G(SetDevice)(0));
        Q4G_CHECK(Q4G(GraphLaunch)(ex[0], s_alt));
        (void) comm.commit_admitted_plan_launch(ck0);
        const uint64_t ck1 = comm.admit_captured_plan_launch_for_rank(1, 1, 0x71001u, st[1], true);
        Q4G_CHECK(Q4G(SetDevice)(1));
        Q4G_CHECK(Q4G(GraphLaunch)(ex[1], reinterpret_cast<q4g_stream_t>(st[1])));
        const uint64_t tok = comm.commit_admitted_plan_launch(ck1);
        comm.flush_rank_accounting_for_launch(tok);
        for (int r = 0; r < 2; ++r) {
            comm.notify_captured_plan_destroyed(r, 0x71000u + (uint64_t) r);
            (void) Q4G(SetDevice)(r);
            (void) Q4G(GraphExecDestroy)(ex[r]);
            (void) Q4G(GraphDestroy)(gr[r]);
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        (void) Q4G(SetDevice)(0); (void) Q4G(StreamDestroy)(s_alt);
        check(sw1 == sw0 + 1u && tr1 == tr0 + 1u && tok != 0u,
              "N05 direct admit_captured_plan_launch_for_rank orders & registers distinct launch stream BEFORE native GraphLaunch");
    }

    // R7-6. B11 (P1!): Stride-0 DeviceSync completion scope expires on sync_all() (cannot cross into barrier step
    //       or accumulate unboundedly across repeated launches)!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        comm.test_enable_graph_barrier_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<void *> st = { comm.stream_handle(0), comm.stream_handle(1) };
        q4g_graph_t gr[2] = {}; q4g_graph_exec_t ex[2] = {};
        for (int r = 0; r < 2; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[r]), Q4G(StreamCaptureModeRelaxed)));
            comm.all_reduce_rank_on_stream(r, st[r], d_in[r], d_out[r], 64u);
            Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[r]), &gr[r]));
            Q4G_CHECK(Q4G(GraphInstantiate)(&ex[r], gr[r], nullptr, nullptr, 0));
            (void) comm.bind_captured_plan_exec(r, r, 0x72000u + (uint64_t) r, nullptr, st[r]);
        }
        // Launch stride-0 DeviceSync plan BEFORE any barrier step -> produces completed token!
        comm.test_preseed_sync_flags_emu(1u);
        comm.test_preseed_sync_commit_emu(1u, true, true);
        const uint64_t c0 = comm.admit_captured_plan_launch_for_rank(0, 0, 0x72000u, st[0], true);
        Q4G_CHECK(Q4G(SetDevice)(0)); Q4G_CHECK(Q4G(GraphLaunch)(ex[0], reinterpret_cast<q4g_stream_t>(st[0])));
        (void) comm.commit_admitted_plan_launch(c0);
        const uint64_t c1 = comm.admit_captured_plan_launch_for_rank(1, 1, 0x72001u, st[1], true);
        Q4G_CHECK(Q4G(SetDevice)(1)); Q4G_CHECK(Q4G(GraphLaunch)(ex[1], reinterpret_cast<q4g_stream_t>(st[1])));
        const uint64_t tok_ds = comm.commit_admitted_plan_launch(c1);
        const size_t   pend_before_sync = comm.pending_replay_launch_count();
        comm.sync_all();  // MUST expire unclaimed DeviceSync replay token!
        const size_t   pend_after_sync = comm.pending_replay_launch_count();
        // Open first barrier step and try to claim expired token -> MUST throw!
        comm.graph_barrier_begin_step(st, 1u);
        bool expired_bar_rej = false;
        const uint64_t wb1 = 2ull * 1ull * 64ull * sizeof(uint16_t);
        try { comm.flush_rank_accounting(true, 1u, wb1); } catch (const std::invalid_argument &) { expired_bar_rej = true; }
        // Repeated DeviceSync launches + sync_all MUST NOT accumulate unclaimed tokens!
        for (int iter = 0; iter < 6; ++iter) {
            comm.test_preseed_sync_flags_emu((uint64_t) iter + 2u);
            comm.test_preseed_sync_commit_emu((uint64_t) iter + 2u, true, true);
            const uint64_t a0 = comm.admit_captured_plan_launch_for_rank(0, 0, 0x72000u, st[0], true);
            Q4G_CHECK(Q4G(SetDevice)(0)); Q4G_CHECK(Q4G(GraphLaunch)(ex[0], reinterpret_cast<q4g_stream_t>(st[0])));
            (void) comm.commit_admitted_plan_launch(a0);
            const uint64_t a1 = comm.admit_captured_plan_launch_for_rank(1, 1, 0x72001u, st[1], true);
            Q4G_CHECK(Q4G(SetDevice)(1)); Q4G_CHECK(Q4G(GraphLaunch)(ex[1], reinterpret_cast<q4g_stream_t>(st[1])));
            (void) comm.commit_admitted_plan_launch(a1);
            comm.sync_all();
        }
        const size_t pend_after_loop = comm.pending_replay_launch_count();
        for (int r = 0; r < 2; ++r) {
            comm.notify_captured_plan_destroyed(r, 0x72000u + (uint64_t) r);
            (void) Q4G(SetDevice)(r);
            (void) Q4G(GraphExecDestroy)(ex[r]);
            (void) Q4G(GraphDestroy)(gr[r]);
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(tok_ds != 0u && pend_before_sync == 1u && pend_after_sync == 0u && expired_bar_rej && pend_after_loop == 0u,
              "B11 stride-0 DeviceSync replay token expires on sync_all (cannot cross into barrier step or accumulate)");
    }

    // R7-6b. R55 (P0!): Conflicting DeviceSync plans on same rank (rank 0 Plan A -> rank 0 Plan B) OR sibling rank
    //        (rank 0 Plan A -> rank 1 Plan B) rejected BEFORE native launch & cancel incomplete group!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::Auto);
        comm.test_enable_device_sync_emu();
        float * d_in[2]  = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        float * d_out[2] = { static_cast<float *>(maya::tp::tp_dev_alloc(0, 256u * sizeof(float))),
                             static_cast<float *>(maya::tp::tp_dev_alloc(1, 256u * sizeof(float))) };
        std::vector<void *> st = { comm.stream_handle(0), comm.stream_handle(1) };
        q4g_graph_t gA[2] = {}, gB[2] = {};
        q4g_graph_exec_t eA[2] = {}, eB[2] = {};
        for (int r = 0; r < 2; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[r]), Q4G(StreamCaptureModeRelaxed)));
            comm.all_reduce_rank_on_stream(r, st[r], d_in[r], d_out[r], 64u);
            Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[r]), &gA[r]));
            Q4G_CHECK(Q4G(GraphInstantiate)(&eA[r], gA[r], nullptr, nullptr, 0));
            (void) comm.bind_captured_plan_exec(r, r, 0x73000u + (uint64_t) r, nullptr, st[r]);
        }
        for (int r = 0; r < 2; ++r) {
            Q4G_CHECK(Q4G(SetDevice)(r));
            Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(st[r]), Q4G(StreamCaptureModeRelaxed)));
            comm.all_reduce_rank_on_stream(r, st[r], d_in[r], d_out[r], 128u);
            Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(st[r]), &gB[r]));
            Q4G_CHECK(Q4G(GraphInstantiate)(&eB[r], gB[r], nullptr, nullptr, 0));
            (void) comm.bind_captured_plan_exec(r, r, 0x73100u + (uint64_t) r, nullptr, st[r]);
        }
        // Rank 0 admits Plan A, then rank 0 attempts Plan B before rank 1 finishes -> rejected & quarantined!
        comm.test_preseed_sync_flags_emu(1u);
        comm.test_preseed_sync_commit_emu(1u, true, true);
        const uint64_t ck0 = comm.admit_captured_plan_launch_for_rank(0, 0, 0x73000u, st[0], true);
        Q4G_CHECK(Q4G(SetDevice)(0)); Q4G_CHECK(Q4G(GraphLaunch)(eA[0], reinterpret_cast<q4g_stream_t>(st[0])));
        (void) comm.commit_admitted_plan_launch(ck0);
        bool same_rank_conflict = false;
        try { (void) comm.admit_captured_plan_launch_for_rank(0, 0, 0x73100u, st[0], true); }
        catch (const std::runtime_error &) { same_rank_conflict = true; }
        const bool same_rank_quar = comm.is_quarantined();
        comm.clear_fault_and_reset();
        for (int r = 0; r < 2; ++r) {
            comm.notify_captured_plan_destroyed(r, 0x73000u + (uint64_t) r);
            comm.notify_captured_plan_destroyed(r, 0x73100u + (uint64_t) r);
            (void) Q4G(SetDevice)(r);
            (void) Q4G(GraphExecDestroy)(eA[r]); (void) Q4G(GraphDestroy)(gA[r]);
            (void) Q4G(GraphExecDestroy)(eB[r]); (void) Q4G(GraphDestroy)(gB[r]);
            maya::tp::tp_dev_free(r, d_in[r]);
            maya::tp::tp_dev_free(r, d_out[r]);
        }
        check(same_rank_conflict && same_rank_quar,
              "R55 incomplete DeviceSync Plan A on rank 0 rejects Plan B on rank 0 pre-launch & quarantines");
    }

    // R7-7. R41 (P1!): Shifted partial overlap (out == in + 1 float) latches needs_input_refill on stage-7 failure,
    //       AND shifted partial overlap between out and residual is rejected before dispatch!
    {
        std::vector<int> devs2 = { 0, 1 };
        maya::tp::TpA2aCommunicator comm(devs2, 2048u, maya::tp::AllReduceMode::HostSummerBf16);
        float * d0_buf = static_cast<float *>(maya::tp::tp_dev_alloc(0, 65u * sizeof(float)));
        float * d1_in  = static_cast<float *>(maya::tp::tp_dev_alloc(1, 64u * sizeof(float)));
        float * d1_out = static_cast<float *>(maya::tp::tp_dev_alloc(1, 64u * sizeof(float)));
        std::vector<float> v0(65u, 1.0f), v1(64u, 2.0f);
        maya::tp::tp_copy_h2d(0, d0_buf, v0.data(), 65u * sizeof(float));
        maya::tp::tp_copy_h2d(1, d1_in,  v1.data(), 64u * sizeof(float));
        // Rank 0 shifted partial overlap: in = d0_buf, out = d0_buf + 1 (63 overlapping floats; in != out)!
        std::vector<const float *> cin = { d0_buf, d1_in };
        std::vector<float *>       cou = { d0_buf + 1, d1_out };
        comm.set_test_fail_stripe(0, 7);
        bool shifted_threw = false;
        try { comm.all_reduce(cin, cou, 64u); } catch (const std::runtime_error &) { shifted_threw = true; }
        comm.set_test_fail_stripe(-1, 0);
        const bool refill_latched = comm.needs_input_refill();
        bool retry_refused = false;
        try { comm.all_reduce(cin, cou, 64u); } catch (const std::runtime_error &) { retry_refused = true; }
        comm.clear_fault_and_reset();
        // Shifted partial overlap between out and residual MUST be rejected before dispatch!
        float * d0_disj = static_cast<float *>(maya::tp::tp_dev_alloc(0, 64u * sizeof(float)));
        bool res_shift_rej = false;
        try {
            comm.all_reduce({ d0_disj, d1_in }, { d0_buf + 1, d1_out }, 64u, { d0_buf, d1_in });
        } catch (const std::invalid_argument &) {
            res_shift_rej = true;
        }
        maya::tp::tp_dev_free(0, d0_disj);
        maya::tp::tp_dev_free(0, d0_buf);
        maya::tp::tp_dev_free(1, d1_in);
        maya::tp::tp_dev_free(1, d1_out);
        check(shifted_threw && refill_latched && retry_refused && res_shift_rej,
              "R41 shifted partial overlap (out = in + 1) latches needs_input_refill & out/residual overlap rejected");
    }

    // R7-8. R57 (P1!): Concurrent emulated atomic arrival counter stress (0 TSan data races, exact sum)!
    {
        uint32_t counter = 0u;
        constexpr int kThreads = 4, kIters = 1000;
        std::vector<std::thread> ths;
        for (int t = 0; t < kThreads; ++t) {
            ths.emplace_back([&]() {
                for (int i = 0; i < kIters; ++i) {
                    (void) q4k_tp_atomic_add_sys_u32(&counter, 1u);
                }
            });
        }
        for (auto & th : ths) th.join();
        bool b04_ok = true;
        for (int i = 0; i < 4 && b04_ok; ++i) {
            const auto rep = maya::tp::q4g_tp_test_run_b04_probes_emu();
            if (!rep.passed_live_visibility || !rep.passed_cas_arbitration) b04_ok = false;
        }
        check(counter == (uint32_t) (kThreads * kIters) && b04_ok,
              "R57 concurrent emulated q4k_tp_atomic_add_sys_u32 & B04 probes produce exact sum with 0 TSan races");
    }

    // Hotfix 2D Item 2: Directed peer copy probe retirement timer MUST start AFTER caller-stream drain
    // and probe buffer allocations (so cold cudaMalloc/stream drain > probe_timeout does NOT falsely
    // time out Request 1 on multi-GPU pipeline splits), while true non-retiring probe timeout (B03)
    // still throws and quarantines probe resources.
    {
        ScopedEnv env_peer("MAYA_Q4_GPU_PEER", nullptr);
        ScopedEnv env_tmo("MAYA_TP_P2P_PROBE_TIMEOUT_MS", "50");
        q4g_peer_invalidate_all();
        q4g_ctx_test_clear_force_copy_fails();
        q4g_ctx_test_set_fail_probe_wait_mode(0);
        q4g_ctx_test_set_probe_setup_delay_ms(120u);

        bool setup_delay_ok = false;
        bool true_timeout_threw = false;
        bool true_timeout_quarantined = false;
        try {
            MinimalCtxOps dctx(std::vector<int>{ 0, 1 });
            void *p0 = dctx.alloc(0, 4096u, q4_mem::device);
            void *p1 = dctx.alloc(1, 4096u, q4_mem::device);
            std::vector<uint8_t> src(4096u, 0x5Au), dst(4096u, 0x00u);
            dctx.copy(q4_launch{0, 0, {}}, p0, src.data(), src.size());
            dctx.copy_peer(1, p1, 0, p0, src.size());
            dctx.sync(q4_launch{1, 0, {}});
            dctx.copy(q4_launch{1, 0, {}}, dst.data(), p1, dst.size());
            dctx.sync(q4_launch{1, 0, {}});
            setup_delay_ok = (dst == src);
            dctx.release(0, p0, q4_mem::device);
            dctx.release(1, p1, q4_mem::device);
        } catch (...) {
            setup_delay_ok = false;
        }
        q4g_ctx_test_set_probe_setup_delay_ms(0u);

        // B03 true timeout regression check: forced non-retiring wait still throws & quarantines.
        q4g_peer_invalidate_all();
        const uint64_t q_before = q4g_peer_quarantined_probe_count();
        q4g_ctx_test_set_fail_probe_wait_mode(2);
        try {
            MinimalCtxOps dctx(std::vector<int>{ 0, 1 });
            void *p0 = dctx.alloc(0, 4096u, q4_mem::device);
            void *p1 = dctx.alloc(1, 4096u, q4_mem::device);
            try {
                dctx.copy_peer(1, p1, 0, p0, 4096u);
            } catch (const q4::error &e) {
                true_timeout_threw = (std::string(e.what()).find("timed out") != std::string::npos);
            }
            dctx.release(0, p0, q4_mem::device);
            dctx.release(1, p1, q4_mem::device);
        } catch (...) {
        }
        q4g_ctx_test_set_fail_probe_wait_mode(0);
        true_timeout_quarantined = (q4g_peer_quarantined_probe_count() > q_before);
        (void) q4g_ctx_reclaim_quarantined_probes();
        q4g_peer_invalidate_all();

        check(setup_delay_ok && true_timeout_threw && true_timeout_quarantined,
              "HF2D-2 copy_peer probe tolerates setup/drain delay > timeout without false timeout while B03 quarantine stays strict");
    }

    // P6-HF3-1B: q4g_tp_worker_watchdog_ms honors MAYA_Q4_WATCHDOG_S and matches host tp_pool_resolve_watchdog_ms
    // across cap (604800000 ms), cap+1, 10^13, max uint64, and decimal overflow.
    {
        constexpr uint64_t kCapMs = 604800000ull;
        struct WatchdogCase {
            const char *ms_env;
            const char *s_env;
            uint64_t    expect_ms;
        };
        const WatchdogCase cases[] = {
            {nullptr, nullptr, 30000ull},
            {nullptr, "7200", 7200000ull},
            {nullptr, "0", 0ull},
            {"45000", "7200", 45000ull},
            {"0", "7200", 0ull},
            {"invalid", "5", 30000ull},
            {"604800000", "0", kCapMs},
            {"604800001", "0", kCapMs},
            {nullptr, "604800", kCapMs},
            {nullptr, "604801", kCapMs},
            {"10000000000000", nullptr, kCapMs},
            {"18446744073709551615", nullptr, kCapMs},
            {nullptr, "18446744073709551615", kCapMs},
            {"99999999999999999999999999999", nullptr, 30000ull},
            {"99999999999999999999999999999", "7200", 7200000ull},
            {nullptr, "99999999999999999999999999999", 30000ull},
        };
        bool all_match = true;
        for (const auto &tc : cases) {
            ScopedEnv e_ms("MAYA_TP_WORKER_WATCHDOG_MS", tc.ms_env);
            ScopedEnv e_s("MAYA_Q4_WATCHDOG_S", tc.s_env);
            const uint64_t host_v = maya::exec::tp_pool_resolve_watchdog_ms(tc.ms_env, tc.s_env, 30000ull);
            const uint64_t coll_v = q4g_tp_worker_watchdog_ms();
            if (host_v != tc.expect_ms || coll_v != tc.expect_ms || host_v != coll_v) {
                all_match = false;
            }
        }
        check(all_match,
              "P6-HF3-1B unified host and collective watchdog resolvers agree at cap, cap+1, 10^13, max u64, and decimal overflow");
    }
}

}  // namespace

int main() {
    set_env_var("Q4_EMU_DEVICES", "8");
    set_env_var("Q4_EMU_MEM_MB", "512");
    std::printf("=== Phase 5B Workers/Collectives & Multi-GPU R2 Closure Test (warp=%d) ===\n", Q4_EMU_WARP);
    test_w1_internal_pools_and_a02_rank_pool_retry();
    test_w2_peer_isolation_staging_and_a03_b01_b02();
    test_a04_mixed_block_timeout_and_auto_refusal();
    test_a06_a07_b07_b11_c02_collectives_and_accounting();
    test_w4_b10_q8s512_byte_exact_and_sweep();
    test_j04_a05_striped_fault_recovery_and_quarantine();
    test_w5_a08_c01_ctx_replay_event_transaction();
    test_j01_j02_j13_b06_b08_b09_predicates_and_emu_mla();
    test_r5_closure_discriminators();
    test_r6_closure_discriminators();
    test_r7_closure_discriminators();
    std::printf("=== Result (warp=%d): %s (passed=%d, failed=%d, total=%d) ===\n", Q4_EMU_WARP,
                g_fail == 0 ? "ALL PASS" : "FAILED", g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
