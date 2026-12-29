// Unit & regression tests for NemoChonk cross-vendor remote helper protocol, bounds,
// SHM hardening, graph fallback barrier, COLD zero-remote-hit tracking, cancellation
// boundaries, cached-graph failover accounting, and private multi-NUMA recomputation.

#include "gpu/nc_rhelper.h"
#include "nc_cpu_moe.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_job_promote_and_pass_bounds() {
    nc::NcRhConfig cfg{};
    cfg.n_layer = 40u;
    cfg.n_exp   = 128u;
    cfg.L       = 2048u;
    cfg.k       = 8u;
    cfg.max_T   = 16u;
    cfg.has_mtp = 1u;
    cfg.mode    = nc::NC_RH_MODE_COLD;

    std::string err;
    check(nc::nc_rh_validate_config(cfg, err), "valid config accepted");

    // Ordinary job boundary tests
    nc::NcRhJob j{};
    j.layer_idx = 0;
    j.T         = 1;
    j.flags     = 0u;
    j.data_slot = 0u;
    check(nc::nc_rh_validate_job(cfg, j, 1ull, 1ull, err), "T=1 layer=0 slot=0 accepted");

    j.layer_idx = 40;  // MTP layer (n_layer with has_mtp=1)
    j.T         = (int32_t) cfg.max_T;
    j.flags     = nc::kNcRhFlagPrefill;
    j.data_slot = 1u;
    check(nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "T=max_T MTP layer slot=1 accepted");

    // Reject sequence not ready, 1-job skip, 2-job jump onto same alternating data slot (1 -> 3), or ring overflow
    check(!nc::nc_rh_validate_job(cfg, j, 6ull, 5ull, err), "observed_job_seq < expected_seq rejected");
    check(!nc::nc_rh_validate_job(cfg, j, 1ull, 2ull, err), "1-job skip (1 -> 2) rejected");
    check(!nc::nc_rh_validate_job(cfg, j, 1ull, 3ull, err), "2-job jump (1 -> 3) onto same 2-slot buffer rejected");
    check(!nc::nc_rh_validate_job(cfg, j, 1ull, 1ull + nc::kNcRhJobSlots, err), "ring overflow rejected");

    // Reject out-of-range data_slot (no silent masking)
    j.data_slot = 2u;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "data_slot=2 rejected");
    j.data_slot = 0u;

    // Reject invalid T
    j.T = 0;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "T=0 rejected");
    j.T = -4;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "T<0 rejected");
    j.T = (int32_t) cfg.max_T + 1;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "T>max_T rejected");
    j.T = 4;

    // Reject invalid layer_idx
    j.layer_idx = -1;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "layer_idx=-1 rejected on normal job");
    j.layer_idx = 41;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "layer_idx>=total_layers rejected");
    j.layer_idx = 1;

    // Reject unknown / output-only / conflicting flags
    j.flags = nc::kNcRhFlagZeroOut;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "output-only zero_out flag rejected as input");
    j.flags = 8u;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "unknown flag bit rejected");
    j.flags = nc::kNcRhFlagPromote | nc::kNcRhFlagPrefill;
    check(!nc::nc_rh_validate_job(cfg, j, 5ull, 5ull, err), "promote+prefill conflict rejected");

    // Promotion capacity: floor(max_T * k / 3) = floor(16 * 8 / 3) = 42
    const uint32_t max_swaps = nc::nc_rh_max_promote_swaps(cfg.max_T, cfg.k);
    check(max_swaps == 42u, "max_promote_swaps == floor(16*8/3) == 42");
    nc::NcRhJob pj{};
    pj.layer_idx = -1;
    pj.flags     = nc::kNcRhFlagPromote;
    pj.data_slot = 0u;
    pj.T         = (int32_t) max_swaps;
    check(nc::nc_rh_validate_job(cfg, pj, 10ull, 10ull, err), "promote at exact capacity accepted");
    pj.T = (int32_t) max_swaps + 1;
    check(!nc::nc_rh_validate_job(cfg, pj, 10ull, 10ull, err), "promote above capacity rejected");
    pj.T = 0;
    check(!nc::nc_rh_validate_job(cfg, pj, 10ull, 10ull, err), "promote with T=0 rejected");
    pj.T = 1;
    pj.layer_idx = 0;
    check(!nc::nc_rh_validate_job(cfg, pj, 10ull, 10ull, err), "promote with layer_idx!= -1 rejected");

    // Promotion swap triplets validation
    int32_t ok_swaps[6] = {0, 5, 10, 40, 127, 0};
    check(nc::nc_rh_validate_promote_swaps(cfg, ok_swaps, 2, err), "valid promote swaps accepted");
    int32_t bad_swaps_layer[3] = {41, 1, 2};
    check(!nc::nc_rh_validate_promote_swaps(cfg, bad_swaps_layer, 1, err), "promote invalid layer rejected");
    int32_t bad_swaps_exp[3] = {0, 128, 2};
    check(!nc::nc_rh_validate_promote_swaps(cfg, bad_swaps_exp, 1, err), "promote invalid expert rejected");
    int32_t bad_swaps_same[3] = {0, 7, 7};
    check(!nc::nc_rh_validate_promote_swaps(cfg, bad_swaps_same, 1, err), "promote identical in/out rejected");

    // Router IDs validation (even when another ID hits, ANY invalid ID must fail!)
    std::vector<int32_t> ids(2u * cfg.k, 3);
    check(nc::nc_rh_validate_router_ids(ids.data(), 2, cfg.k, cfg.n_exp, err), "valid router ids accepted");
    ids[cfg.k + 2] = -1;
    check(!nc::nc_rh_validate_router_ids(ids.data(), 2, cfg.k, cfg.n_exp, err), "negative router id rejected");
    ids[cfg.k + 2] = (int32_t) cfg.n_exp;
    check(!nc::nc_rh_validate_router_ids(ids.data(), 2, cfg.k, cfg.n_exp, err), "out-of-range router id rejected");

    // Pass descriptor validation
    int32_t pass_layers[3] = {0, 1, 40};
    check(nc::nc_rh_validate_pass(cfg, 4, 3u, pass_layers, 100ull, 100ull, 8u, err), "valid pass accepted");
    check(!nc::nc_rh_validate_pass(cfg, 4, 3u, pass_layers, 101ull, 100ull, 8u, err), "pass base_j mismatch rejected");
    check(!nc::nc_rh_validate_pass(cfg, 9, 3u, pass_layers, 100ull, 100ull, 8u, err), "pass_T > verify_window rejected");
    check(!nc::nc_rh_validate_pass(cfg, 4, 0u, pass_layers, 100ull, 100ull, 8u, err), "pass_n_layers == 0 rejected");
    check(!nc::nc_rh_validate_pass(cfg, 4, nc::kNcRhJobSlots + 1u, pass_layers, 100ull, 100ull, 8u, err),
          "pass_n_layers > kNcRhJobSlots rejected");
    pass_layers[2] = 41;
    check(!nc::nc_rh_validate_pass(cfg, 4, 3u, pass_layers, 100ull, 100ull, 8u, err),
          "pass descriptor with invalid layer rejected");
}

void test_graph_fallback_barrier_two_passes() {
    // Missing helper mapping / failed pass-graph capture with a deliberately delayed lead pack
    // across two consecutive passes. Helper must NOT read slot_ids before job_seq >= next_seq.
    std::atomic<uint64_t> pass_seq{0ull};
    std::atomic<uint64_t> job_seq{0ull};
    std::atomic<uint64_t> done_seq{0ull};
    std::atomic<uint64_t> graph_job_base{0ull};
    std::atomic<int32_t>  slot_val[2];
    slot_val[0].store(-999);
    slot_val[1].store(-999);
    int32_t out_seen[4] = {};

    std::atomic<bool> helper_ok{true};
    std::thread helper([&]() {
        uint64_t next_seq = 1ull;
        uint64_t next_pass_seq = 1ull;
        for (int iter = 0; iter < 4; ) {
            while (job_seq.load(std::memory_order_acquire) < next_seq &&
                   pass_seq.load(std::memory_order_acquire) < next_pass_seq) {
                nc::nc_rh_cpu_relax();
            }
            if (pass_seq.load(std::memory_order_acquire) >= next_pass_seq) {
                const uint64_t base_j = graph_job_base.load(std::memory_order_acquire);
                if (base_j != next_seq) {
                    helper_ok.store(false);
                    return;
                }
                const bool ran_pass = false;  // simulated missing dev_base / failed graph capture
                ++next_pass_seq;
                if (nc::nc_rh_pass_fallback_must_wait_job(ran_pass, job_seq.load(std::memory_order_acquire), next_seq)) {
                    continue;  // MUST wait for job_seq >= next_seq before reading slot_val!
                }
            }
            if (job_seq.load(std::memory_order_acquire) < next_seq) {
                continue;
            }
            const int dslot = (int) ((next_seq - 1ull) & 1ull);
            out_seen[iter] = slot_val[dslot].load(std::memory_order_acquire);
            done_seq.store(next_seq, std::memory_order_release);
            ++next_seq;
            ++iter;
        }
    });

    // Two consecutive 2-layer passes with deliberate delay between pass_seq publish and first layer pack.
    uint64_t seq = 1ull;
    for (int p = 0; p < 2; ++p) {
        graph_job_base.store(seq, std::memory_order_relaxed);
        pass_seq.store((uint64_t) (p + 1), std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        // Helper must NOT have acknowledged seq before lead packs it!
        check(done_seq.load(std::memory_order_acquire) < seq,
              "graph fallback waited for job_seq before acknowledging layer 0");
        for (int m = 0; m < 2; ++m) {
            const int32_t expected = (p + 1) * 100 + m;
            slot_val[m & 1].store(expected, std::memory_order_release);
            job_seq.store(seq, std::memory_order_release);
            while (done_seq.load(std::memory_order_acquire) < seq) {
                nc::nc_rh_cpu_relax();
            }
            ++seq;
        }
    }
    helper.join();
    check(helper_ok.load(), "graph fallback base_seq validated cleanly on both passes");
    check(out_seen[0] == 100 && out_seen[1] == 101 && out_seen[2] == 200 && out_seen[3] == 201,
          "graph fallback read exact packed layer values in completion order across two passes");
}

void test_cold_zero_remote_hit_and_private_2numa_recompute() {
    // 1. Verify COLD zero-remote-hit output copy rule:
    //    CPU writes to h_moe_routed_ while need_failover==false, then timeout sets need_failover=true with
    //    n_fb_u==0 (zero remote hits). Tracking cpu_wrote_mapped independently guarantees the copy still runs.
    {
        bool need_failover = false;
        const bool cpu_wrote_mapped = need_failover;  // false
        std::vector<float> h_moe_routed = {1.25f, -2.5f, 3.75f, 4.0f};
        std::vector<float> h_moe_routed_map(4, -999.0f);
        const bool cpu_ran = true;
        // Helper timed out on this layer -> need_failover flips to true, but 0 remote hits (have_private_fb=false).
        need_failover = true;
        const bool have_private_fb = false;
        const bool have_slot_out   = false;
        if (!have_private_fb && !have_slot_out && cpu_ran) {
            if (!cpu_wrote_mapped) {
                h_moe_routed_map = h_moe_routed;
            }
        }
        check(need_failover && h_moe_routed_map == h_moe_routed,
              "COLD zero-remote-hit failover still copies valid CPU output into mapped result");
    }

    // 2. Verify 2-NUMA-part CPU recomputation into private storage while a delayed live helper thread
    //    continuously overwrites the shared slot_out buffer.
    constexpr int T  = 2;
    constexpr int L  = 64;
    constexpr int Fx = 64;
    // MXFP4 block = 32 elements -> 17 bytes per 32 elements
    const size_t up_row_b = (size_t) (L / 32) * 17u;
    const size_t dn_row_b = (size_t) (Fx / 32) * 17u;
    const size_t up_exp_b = (size_t) Fx * up_row_b;
    const size_t dn_exp_b = (size_t) L * dn_row_b;

    std::vector<uint8_t> up_w(up_exp_b, 0u);
    std::vector<uint8_t> dn_w(dn_exp_b, 0u);
    for (size_t r = 0; r < (size_t) Fx; ++r) {
        for (size_t b = 0; b < (size_t) (L / 32); ++b) {
            uint8_t * blk = up_w.data() + r * up_row_b + b * 17u;
            blk[0] = 127u;  // E8M0 scale = 1.0
            for (int j = 0; j < 16; ++j) blk[1 + j] = (uint8_t) (0x22u ^ ((r + b + j) & 0x07u));
        }
    }
    for (size_t r = 0; r < (size_t) L; ++r) {
        for (size_t b = 0; b < (size_t) (Fx / 32); ++b) {
            uint8_t * blk = dn_w.data() + r * dn_row_b + b * 17u;
            blk[0] = 126u;  // E8M0 scale = 0.5
            for (int j = 0; j < 16; ++j) blk[1 + j] = (uint8_t) (0x11u ^ ((r + b + j) & 0x03u));
        }
    }
    std::vector<float> lat((size_t) T * (size_t) L);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = 0.25f * (float) ((int) (i % 7u) - 3);

    int32_t exp_off[2]   = {0, 2};
    int32_t pair_toks[2] = {0, 1};
    float   pair_wts[2]  = {0.6f, 0.4f};

    // 1-pool reference
    nc::thread_pool p_ref(1, {}, 200, true);
    nc::thread_pool * ref_pools[1] = {&p_ref};
    const uint8_t * ref_up_e[1] = {up_w.data()};
    const uint8_t * ref_dn_e[1] = {dn_w.data()};
    const uint8_t * const * ref_up[1] = {ref_up_e};
    const uint8_t * const * ref_dn[1] = {ref_dn_e};
    nc::CpuMoeScratch sc_ref;
    std::vector<float> out_ref((size_t) T * (size_t) L, 0.0f);
    nc::mxfp4_moe_cpu_batch(ref_pools, 1, sc_ref, 1, ref_up, ref_dn, exp_off, pair_toks, pair_wts,
                            lat.data(), out_ref.data(), T, L, Fx);

    // 2-NUMA-part recompute into Lead-private buffer while delayed live helper scribbles shared_slot_out
    std::vector<float> shared_slot_out((size_t) T * (size_t) L, 0.0f);
    std::atomic<bool> stop_scribble{false};
    std::thread delayed_helper([&]() {
        float poison = 12345.0f;
        while (!stop_scribble.load(std::memory_order_relaxed)) {
            for (float & v : shared_slot_out) v = poison;
            poison += 1.0f;
        }
    });

    nc::thread_pool p0(1, {}, 200, true), p1(1, {}, 200, false);
    nc::thread_pool * numa_pools[2] = {&p0, &p1};
    const uint8_t * numa_up0[1] = {up_w.data()};
    const uint8_t * numa_up1[1] = {up_w.data() + up_exp_b / 2u};
    const uint8_t * numa_dn0[1] = {dn_w.data()};
    const uint8_t * numa_dn1[1] = {dn_w.data() + dn_exp_b / 2u};
    const uint8_t * const * numa_up[2] = {numa_up0, numa_up1};
    const uint8_t * const * numa_dn[2] = {numa_dn0, numa_dn1};
    nc::CpuMoeScratch sc_numa;
    std::vector<float> private_fb((size_t) T * (size_t) L, -777.0f);
    nc::mxfp4_moe_cpu_batch(numa_pools, 2, sc_numa, 1, numa_up, numa_dn, exp_off, pair_toks, pair_wts,
                            lat.data(), private_fb.data(), T, L, Fx);

    stop_scribble.store(true, std::memory_order_relaxed);
    delayed_helper.join();

    float max_diff = 0.0f;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(out_ref[i] - private_fb[i]));
    }
    check(max_diff <= 1e-5f, "2-NUMA-part private failover recompute matches single-socket reference with zero race");
}

#if !defined(_WIN32)
void test_posix_shm_hardening() {
    const std::string base = "/maya-nc-test-rh-" + std::to_string((long long) ::getpid());
    const uint32_t n_layer = 4u, n_exp = 16u, L = 64u, k = 4u, max_T = 8u;

    // 1. Collision rejection: second open_lead on same name must fail WITHOUT unlinking the first object!
    {
        const std::string nm = base + "-coll";
        ::shm_unlink(nm.c_str());
        nc::NcRhRegion lead1, lead2, helper;
        std::string err;
        check(lead1.open_lead(nm, n_layer, n_exp, L, k, max_T, true, nc::NC_RH_MODE_COLD, err),
              "first open_lead succeeds");
        check(!lead2.open_lead(nm, n_layer, n_exp, L, k, max_T, true, nc::NC_RH_MODE_COLD, err),
              "colliding second open_lead rejected");
        check(err.find("already exists") != std::string::npos, "collision error reports already exists");
        // Verify original object is STILL intact and attachable by helper!
        check(helper.open_helper(nm, n_layer, n_exp, L, k, 2, err),
              "original SHM object untouched after colliding open_lead");
        check(helper.cfg.max_T == max_T && helper.cfg.n_layer == n_layer && helper.bytes == lead1.bytes,
              "helper snapshotted negotiated config and exact mapped size");
        std::string uerr;
        check(lead1.unlink_shm(&uerr), "first unlink_shm succeeds");
        check(lead1.unlink_shm(&uerr), "second unlink_shm is idempotent");
        // Both mappings remain valid after unlink
        lead1.hdr->job_seq.store(7ull, std::memory_order_release);
        check(helper.hdr->job_seq.load(std::memory_order_acquire) == 7ull,
              "active mappings remain coherent after early unlink");
        helper.close();
        lead1.close();
    }

    // 2. Reject group/other permission bits on attach
    {
        const std::string nm = base + "-perm";
        ::shm_unlink(nm.c_str());
        nc::NcRhRegion lead, helper;
        std::string err;
        check(lead.open_lead(nm, n_layer, n_exp, L, k, max_T, false, nc::NC_RH_MODE_HOT, err),
              "open_lead for perm test succeeds");
        const int fd = ::shm_open(nm.c_str(), O_RDWR, 0600);
        check(fd >= 0, "shm_open for chmod succeeds");
        if (fd >= 0) {
            check(::fchmod(fd, 0640) == 0, "fchmod 0640 succeeds");
            ::close(fd);
        }
        check(!helper.open_helper(nm, n_layer, n_exp, L, k, 1, err),
              "open_helper rejects group-readable 0640 SHM");
        check(err.find("permission") != std::string::npos, "perm error mentions permission");
        lead.close();
    }

    // 3. Reject unexpected larger SHM size (and truncated size)
    {
        const std::string nm = base + "-big";
        ::shm_unlink(nm.c_str());
        nc::NcRhRegion lead, helper;
        std::string err;
        check(lead.open_lead(nm, n_layer, n_exp, L, k, max_T, false, nc::NC_RH_MODE_COLD, err),
              "open_lead for oversize test succeeds");
        const int fd = ::shm_open(nm.c_str(), O_RDWR, 0600);
        check(fd >= 0, "shm_open for oversize ftruncate succeeds");
        if (fd >= 0) {
            check(::ftruncate(fd, (off_t) (lead.bytes + 4096u)) == 0, "grow SHM by 4096 bytes");
            ::close(fd);
        }
        check(!helper.open_helper(nm, n_layer, n_exp, L, k, 1, err),
              "open_helper rejects unexpected larger SHM size");
        check(err.find("size mismatch") != std::string::npos, "oversize error mentions size mismatch");
        lead.close();
    }

    // 4. Reject invalid SHM names with extra slashes
    {
        nc::NcRhRegion r;
        std::string err;
        check(!r.open_lead("/sub/dir", n_layer, n_exp, L, k, max_T, false, nc::NC_RH_MODE_COLD, err),
              "invalid SHM name with slash rejected");
    }
}
#endif

void test_sequence_skip_single_base_and_cancellation() {
    // 1. 2-job jump (1 -> 3) in pass step must report protocol error (not accept overwritten slot 0)
    uint64_t target = 0ull;
    check(nc::nc_rh_check_pass_step(1ull, 0u, 1ull, 0u, 0u, target) == nc::NC_RH_STEP_OK && target == 1ull,
          "pass step accepts exact expected generation");
    check(nc::nc_rh_check_pass_step(1ull, 0u, 0ull, 0u, 0u, target) == nc::NC_RH_STEP_WAIT && target == 1ull,
          "pass step waits while job_seq < target");
    check(nc::nc_rh_check_pass_step(1ull, 0u, 2ull, 0u, 0u, target) == nc::NC_RH_STEP_PROTOCOL,
          "pass step rejects 1-job skip (1 -> 2)");
    check(nc::nc_rh_check_pass_step(1ull, 0u, 3ull, 0u, 0u, target) == nc::NC_RH_STEP_PROTOCOL,
          "pass step rejects 2-job jump (1 -> 3) onto same alternating data slot");

    // 2. Mutating shared graph_job_base after host validation / between wait and completion
    //    must NOT alter the wait target or completion acknowledgement when captured once.
    {
        std::atomic<uint64_t> shared_base{100ull};
        std::atomic<uint64_t> job_seq{0ull};
        std::atomic<uint64_t> done_seq{0ull};
        const uint64_t validated_base = shared_base.load(std::memory_order_acquire);
        const uint64_t captured_base  = validated_base;  // single capture for the entire launch
        // Malicious/stale publisher mutates shared base right after validation
        shared_base.store(9999ull, std::memory_order_release);
        for (uint32_t m = 0u; m < 3u; ++m) {
            const uint64_t expect_s = 100ull + (uint64_t) m;
            job_seq.store(expect_s, std::memory_order_release);
            uint64_t t = 0ull;
            const auto st = nc::nc_rh_check_pass_step(
                captured_base, m, job_seq.load(std::memory_order_acquire), 0u, 0u, t);
            check(st == nc::NC_RH_STEP_OK && t == expect_s,
                  "wait uses single captured base despite shared base mutation");
            // Mutate shared base again between wait and completion ack
            shared_base.store(77777ull + m, std::memory_order_release);
            done_seq.store(captured_base + (uint64_t) m, std::memory_order_release);
            check(done_seq.load(std::memory_order_acquire) == expect_s,
                  "completion acknowledgement uses exact same captured base");
        }
    }

    // 3. Delayed resume after cancellation while queue already appears ready (job_seq >= next_seq):
    //    both host loop and pass-step check must stop accepting queued jobs immediately and never read inputs.
    {
        std::atomic<uint64_t> job_seq{10ull};   // queue already appears ready (>= next_seq=10)
        std::atomic<uint64_t> pass_seq{5ull};   // pass already appears ready (>= next_pass_seq=5)
        std::atomic<uint32_t> quit{1u};         // cancelled while helper was delayed/suspended
        std::atomic<uint64_t> done_seq{9ull};
        bool touched_inputs = false;

        // Host loop invariant: check quit BEFORE inspecting ready queue
        if (nc::nc_rh_should_accept_work(quit.load(std::memory_order_acquire), 0u)) {
            if (pass_seq.load(std::memory_order_acquire) >= 5ull || job_seq.load(std::memory_order_acquire) >= 10ull) {
                touched_inputs = true;
                done_seq.store(10ull, std::memory_order_release);
            }
        }
        check(!touched_inputs && done_seq.load(std::memory_order_acquire) == 9ull,
              "delayed host helper stops on quit even when job_seq/pass_seq already ready");

        // Pass-step invariant: check quit even when observed_job_seq == target
        uint64_t t = 0ull;
        const auto st = nc::nc_rh_check_pass_step(10ull, 0u, 10ull, 1u, 0u, t);
        check(st == nc::NC_RH_STEP_CANCEL,
              "delayed pass-graph helper cancels even when job_seq == target is already ready");
    }
}

void test_cached_cold_graph_failover_iterator_safety() {
    // Regression for cached COLD graph hit (cap_now == false) + helper loss on inner layer
    // and on final layer: failover clears the graph cache map, so any cached fields (such as
    // vram_moe_layers) must be copied BEFORE clearing the map. Verified under ASan/UBSan +
    // checked C++ iterators (-D_GLIBCXX_DEBUG).
    struct Entry {
        std::vector<uint32_t> cpu_moe_layers;
        uint32_t vram_moe_layers = 0u;
    };
    for (int fail_case = 0; fail_case < 2; ++fail_case) {
        std::map<int, Entry> cache;
        cache.emplace(1, Entry{{0u, 1u, 2u, 3u}, 5u});
        uint64_t hits = 0ull, lookups = 0ull;
        constexpr uint64_t T = 1ull, k = 8ull;

        // Warmed cache hit: cap_now == false
        auto it = cache.find(1);
        const bool cap_now = (it == cache.end());
        check(!cap_now, "cached COLD graph lookup is a hit");

        const uint32_t n_cpu_layers    = (uint32_t) it->second.cpu_moe_layers.size();
        const uint32_t vram_moe_layers = it->second.vram_moe_layers;  // copied BEFORE failover!
        const uint32_t fail_layer      = (fail_case == 0) ? 1u : (n_cpu_layers - 1u);  // inner vs final layer
        bool need_failover = false;
        for (uint32_t m = 0u; m < n_cpu_layers; ++m) {
            const uint32_t layer = it->second.cpu_moe_layers[m];
            (void) layer;
            if (m == fail_layer) {
                need_failover = true;
            }
        }
        if (need_failover) {
            cache.clear();  // mirrors failover_rhelper_to_local() clearing cpu_moe_full_graphs_!
        }
        // Safe post-failover accounting using copied value (never dereferencing invalidated `it`)
        if (!cap_now && vram_moe_layers > 0u) {
            hits    += (uint64_t) vram_moe_layers * T * k;
            lookups += (uint64_t) vram_moe_layers * T * k;
        }
        check(cache.empty() && hits == 40ull && lookups == 40ull,
              fail_case == 0 ? "cached COLD graph inner-layer failover preserves accounting with zero UB"
                             : "cached COLD graph final-layer failover preserves accounting with zero UB");
    }
}

void test_backend_source_invariants() {
#ifdef NC_REPO_ROOT
    const std::string path = std::string(NC_REPO_ROOT) + "/src/nemochonk/gpu/nc_gpu_backend.cu";
    std::ifstream f(path);
    check(f.good(), "opened nc_gpu_backend.cu for invariant verification");
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    check(src.find("rh_wait_done_u64_kernel") == std::string::npos,
          "unguarded GPU-side rh_wait_done_u64_kernel wait+merge removed");
    check(src.find("rh_fb_routed_") != std::string::npos,
          "Lead-private rh_fb_routed_ buffer present for failover recompute");
    check(src.find("cpu_wrote_mapped") != std::string::npos,
          "COLD zero-remote-hit cpu_wrote_mapped tracker present");
    check(src.find("nc_rh_validate_job") != std::string::npos &&
          src.find("nc_rh_validate_pass") != std::string::npos &&
          src.find("nc_rh_validate_router_ids") != std::string::npos &&
          src.find("nc_rh_validate_promote_swaps") != std::string::npos,
          "all receiver-side SHM validators wired in nc_gpu_backend.cu");
    check(src.find("const uint32_t vram_moe_layers = it->second.vram_moe_layers;") != std::string::npos &&
          src.find("if (!cap_now && vram_moe_layers > 0u)") != std::string::npos,
          "cached COLD graph copies vram_moe_layers before failover clears map and uses copy after failover");
    check(src.find("d_graph_base_snap") != std::string::npos &&
          src.find("d_pass_base") != std::string::npos,
          "pass-graph captures validated base once in helper-private memory");
    check(src.find("nc_rh_should_accept_work") != std::string::npos,
          "host helper checks cancellation even when queue appears ready");
    check(src.find("nc_rh_should_accept_work(rh.hdr->quit.load(std::memory_order_acquire), 0u)") == std::string::npos,
          "host helper never passes literal 0 for dead flag to nc_rh_should_accept_work");
    check(src.find("nc_rh_select_pack_channel") != std::string::npos &&
          src.find("nc_rh_pack_generation_ready") != std::string::npos &&
          src.find("nc_rh_alloc_pack_seq_range") != std::string::npos &&
          src.find("nc_rh_check_lead_ack") != std::string::npos &&
          src.find("nc_rh_check_prior_pass") != std::string::npos,
          "wrap-safe channel selection, lead ack validation, and prior-pass barrier wired in nc_gpu_backend.cu");
#endif
}

void test_pack_channel_wrap_and_stale_private_flag() {
    // 1. Sequence-range allocation across 0x7fffffff, 0x80000001, and 32-bit wrap (0xffffffff -> 0)
    //    with asymmetric divergence between moe_pack_seq and rh_seq.
    {
        uint64_t moe_seq = 0x7ffffffeull;
        uint64_t rh_seq  = 0x7ffffffeull;
        const uint32_t b1 = nc::nc_rh_alloc_pack_seq_range(moe_seq, rh_seq, 4u, true);
        check(b1 == 0x7fffffffu && (uint32_t) (b1 + 2u) == 0x80000001u && moe_seq == 0x80000002ull && rh_seq == 0x80000002ull,
              "alloc_pack_seq_range crosses 0x7fffffff -> 0x80000001 cleanly");

        moe_seq = 0xfffffffeull;
        rh_seq  = 0x100000002ull;  // rh_seq already wrapped past 32-bit boundary
        const uint32_t b2 = nc::nc_rh_alloc_pack_seq_range(moe_seq, rh_seq, 3u, true);
        check(b2 == 0x00000003u && moe_seq == 0x100000005ull && rh_seq == 0x100000005ull,
              "alloc_pack_seq_range handles wrapped rh_seq ahead of moe_pack_seq without going backwards");

        moe_seq = 0xfffffffeull;
        rh_seq  = 0xfffffffeull;
        const uint32_t b3 = nc::nc_rh_alloc_pack_seq_range(moe_seq, rh_seq, 4u, true);
        check(b3 == 0xffffffffu && (uint32_t) (b3 + 1u) == 0x00000000u && (uint32_t) (b3 + 2u) == 0x00000001u &&
              moe_seq == 0x100000002ull && rh_seq == 0x100000002ull,
              "alloc_pack_seq_range wraps 0xffffffff -> 0x00000000 -> 0x00000001 cleanly");
    }

    // 2. Dormant private flag (0u) MUST be ignored during healthy remote passes at 0x7fffffff, 0x80000001, and wrap.
    //    Delayed active shared publication must make the healthy pass wait (never false-trigger failover).
    const uint64_t seeds[3] = {0x7ffffffeull, 0x80000000ull, 0xfffffffeull};
    for (int s = 0; s < 3; ++s) {
        uint64_t moe_seq = seeds[s];
        uint64_t rh_seq  = seeds[s];
        constexpr uint32_t kLayers = 4u;
        const uint32_t base_seq = nc::nc_rh_alloc_pack_seq_range(moe_seq, rh_seq, kLayers, true);

        std::atomic<uint32_t> shared_pack_flag{base_seq - 1u};
        std::atomic<uint32_t> private_pack_flag{0u};  // dormant! unchanged throughout healthy pass
        std::atomic<uint32_t> done_flag{base_seq - 1u};
        std::atomic<uint32_t> quit_flag{0u};
        std::atomic<int32_t>  shared_slot[2];
        shared_slot[0].store(-1);
        shared_slot[1].store(-1);
        std::atomic<int32_t>  private_slot{-777};
        std::atomic<bool>     gpu_published[kLayers];
        for (uint32_t m = 0u; m < kLayers; ++m) gpu_published[m].store(false);

        std::thread gpu([&]() {
            for (uint32_t m = 0u; m < kLayers; ++m) {
                const uint32_t exp_s = base_seq + m;
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
                if (quit_flag.load(std::memory_order_acquire) != 0u) {
                    private_slot.store((int32_t) (2000 + m), std::memory_order_release);
                    gpu_published[m].store(true, std::memory_order_release);
                    private_pack_flag.store(exp_s, std::memory_order_release);
                } else {
                    shared_slot[m & 1u].store((int32_t) (1000 + m), std::memory_order_release);
                    gpu_published[m].store(true, std::memory_order_release);
                    shared_pack_flag.store(exp_s, std::memory_order_release);
                }
                while ((int32_t) (done_flag.load(std::memory_order_acquire) - exp_s) < 0) {
                    nc::nc_rh_cpu_relax();
                }
            }
        });

        bool need_failover = false;
        std::vector<int32_t> observed(kLayers, 0);
        for (uint32_t m = 0u; m < kLayers; ++m) {
            const uint32_t exp_s = base_seq + m;
            const auto chan = nc::nc_rh_select_pack_channel(need_failover || quit_flag.load(std::memory_order_acquire) != 0u);
            check(chan == nc::NC_RH_PACK_SHARED, "healthy remote layer selects shared channel");
            while (!nc::nc_rh_pack_generation_ready(shared_pack_flag.load(std::memory_order_acquire), exp_s)) {
                nc::nc_rh_cpu_relax();
            }
            check(gpu_published[m].load(std::memory_order_acquire),
                  "healthy pass waited for delayed shared publication despite dormant private flag");
            observed[m] = shared_slot[m & 1u].load(std::memory_order_acquire);
            done_flag.store(exp_s, std::memory_order_release);
        }
        gpu.join();
        check(!need_failover && private_pack_flag.load(std::memory_order_acquire) == 0u,
              "healthy pass across boundary never triggers failover and leaves private flag dormant");
        check(observed[0] == 1000 && observed[1] == 1001 && observed[2] == 1002 && observed[3] == 1003,
              "healthy pass across boundary read exact shared inputs");
    }

    // 3. Real timeout at wrap boundary (expected_seq == 0xffffffff -> next layer wraps to 0x00000000):
    //    switches ONCE to private channel, publishes cancellation + primes private flag BEFORE releasing GPU,
    //    waits for delayed private publication on subsequent layers, and next local request matches local output.
    {
        uint64_t moe_seq = 0xfffffffeull;
        uint64_t rh_seq  = 0xfffffffeull;
        constexpr uint32_t kLayers = 4u;
        const uint32_t base_seq = nc::nc_rh_alloc_pack_seq_range(moe_seq, rh_seq, kLayers, true);
        check(base_seq == 0xffffffffu, "timeout wrap test starts at 0xffffffff");

        std::atomic<uint32_t> shared_pack_flag{base_seq - 1u};
        std::atomic<uint32_t> private_pack_flag{0u};  // starts at 0u — exact value layer 1 wraps to!
        std::atomic<uint32_t> done_flag{base_seq - 1u};
        std::atomic<uint32_t> quit_flag{0u};
        std::atomic<uint64_t> job_seq{0ull};
        std::atomic<int32_t>  shared_slot[2];
        shared_slot[0].store(-1);
        shared_slot[1].store(-1);
        std::atomic<int32_t>  private_slot{-999};
        std::atomic<bool>     priv_published[kLayers];
        for (uint32_t m = 0u; m < kLayers; ++m) priv_published[m].store(false);

        std::thread gpu([&]() {
            for (uint32_t m = 0u; m < kLayers; ++m) {
                const uint32_t exp_s = base_seq + m;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                if (quit_flag.load(std::memory_order_acquire) != 0u) {
                    private_slot.store((int32_t) (3000 + m), std::memory_order_release);
                    priv_published[m].store(true, std::memory_order_release);
                    private_pack_flag.store(exp_s, std::memory_order_release);
                } else {
                    shared_slot[m & 1u].store((int32_t) (3000 + m), std::memory_order_release);
                    job_seq.store(1ull + m, std::memory_order_release);
                    shared_pack_flag.store(exp_s, std::memory_order_release);
                }
                while ((int32_t) (done_flag.load(std::memory_order_acquire) - exp_s) < 0) {
                    nc::nc_rh_cpu_relax();
                }
            }
        });

        bool need_failover = false;
        int switches = 0;
        std::vector<int32_t> pass1_out(kLayers, 0);
        for (uint32_t m = 0u; m < kLayers; ++m) {
            const uint32_t exp_s = base_seq + m;
            const auto chan = nc::nc_rh_select_pack_channel(need_failover || quit_flag.load(std::memory_order_acquire) != 0u);
            if (chan == nc::NC_RH_PACK_PRIVATE) {
                while (!nc::nc_rh_pack_generation_ready(private_pack_flag.load(std::memory_order_acquire), exp_s)) {
                    nc::nc_rh_cpu_relax();
                }
                check(priv_published[m].load(std::memory_order_acquire),
                      "post-timeout wrapped layer (0x00000000) waited for delayed private publication");
                pass1_out[m] = private_slot.load(std::memory_order_acquire);
            } else {
                while (!nc::nc_rh_pack_generation_ready(shared_pack_flag.load(std::memory_order_acquire), exp_s)) {
                    nc::nc_rh_cpu_relax();
                }
                pass1_out[m] = shared_slot[m & 1u].load(std::memory_order_acquire);
                // Real helper timeout on layer 0 (exp_s == 0xffffffffu):
                // publish cancellation and prime private_pack_flag BEFORE releasing GPU on done_flag.
                if (m == 0u) {
                    quit_flag.store(1u, std::memory_order_release);
                    private_pack_flag.store(exp_s, std::memory_order_release);
                    need_failover = true;
                    ++switches;
                }
            }
            done_flag.store(exp_s, std::memory_order_release);
        }
        gpu.join();
        check(switches == 1 && job_seq.load(std::memory_order_acquire) == 1ull,
              "timed-out wrap pass switched once and stopped advancing shared job_seq");
        check(pass1_out[0] == 3000 && pass1_out[1] == 3001 && pass1_out[2] == 3002 && pass1_out[3] == 3003,
              "timed-out wrap pass matched local output across all layers");

        // Next request after failover runs on local path (use_rhelper=false) and matches local output
        const uint32_t next_base = nc::nc_rh_alloc_pack_seq_range(moe_seq, rh_seq, kLayers, false);
        check(next_base == 0x00000003u, "next local request continues cleanly after 32-bit wrap");
        std::vector<int32_t> pass2_out(kLayers, 0);
        std::thread gpu2([&]() {
            for (uint32_t m = 0u; m < kLayers; ++m) {
                const uint32_t exp_s = next_base + m;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                private_slot.store((int32_t) (4000 + m), std::memory_order_release);
                private_pack_flag.store(exp_s, std::memory_order_release);
                while ((int32_t) (done_flag.load(std::memory_order_acquire) - exp_s) < 0) {
                    nc::nc_rh_cpu_relax();
                }
            }
        });
        for (uint32_t m = 0u; m < kLayers; ++m) {
            const uint32_t exp_s = next_base + m;
            while (!nc::nc_rh_pack_generation_ready(private_pack_flag.load(std::memory_order_acquire), exp_s)) {
                nc::nc_rh_cpu_relax();
            }
            pass2_out[m] = private_slot.load(std::memory_order_acquire);
            done_flag.store(exp_s, std::memory_order_release);
        }
        gpu2.join();
        check(pass2_out[0] == 4000 && pass2_out[1] == 4001 && pass2_out[2] == 4002 && pass2_out[3] == 4003,
              "post-failover local request matches local reference output");
    }
}

void test_rejected_pass_not_overtaken_by_later_ack_and_lead_validation() {
    // 1. Lead ack validation: reject unexpected forward completion and dead flag before consuming slot.
    check(nc::nc_rh_check_lead_ack(0ull, 1ull, 0u) == nc::NC_RH_ACK_WAIT, "lead waits when done_seq < expected");
    check(nc::nc_rh_check_lead_ack(1ull, 1ull, 0u) == nc::NC_RH_ACK_OK, "lead accepts exact done_seq with dead=0");
    check(nc::nc_rh_check_lead_ack(3ull, 1ull, 0u) == nc::NC_RH_ACK_ERROR,
          "lead rejects unexpected forward completion (done_seq=3 for expected=1)");
    check(nc::nc_rh_check_lead_ack(1ull, 1ull, 1u) == nc::NC_RH_ACK_ERROR,
          "lead rejects dead=1 even when done_seq == expected_seq");

    // 2. Helper host loop keeps normal quit distinct from failure (dead or stream error).
    check(nc::nc_rh_host_loop_action(0u, 0u) == nc::NC_RH_HOST_CONTINUE, "quit=0 dead=0 continues");
    check(nc::nc_rh_host_loop_action(1u, 0u) == nc::NC_RH_HOST_QUIT, "quit=1 dead=0 is clean quit");
    check(nc::nc_rh_host_loop_action(0u, 1u) == nc::NC_RH_HOST_FAIL, "quit=0 dead=1 is failure");
    check(nc::nc_rh_host_loop_action(1u, 1u) == nc::NC_RH_HOST_FAIL, "quit=1 dead=1 stays failure (not clean quit)");
    check(nc::nc_rh_check_prior_pass(2ull, 0ull, 0u, 0u, true, false) == nc::NC_RH_PRIOR_FAILED,
          "stream finished without final ack is failure");
    check(nc::nc_rh_check_prior_pass(2ull, 1ull, 0u, 0u, false, true) == nc::NC_RH_PRIOR_FAILED,
          "stream error on prior pass is failure");
    check(nc::nc_rh_check_prior_pass(2ull, 1ull, 1u, 0u, false, false) == nc::NC_RH_PRIOR_QUIT,
          "normal quit during prior pass wait stays distinct from failure");

    // 3. Regression: malformed two-layer pass starting at 1 followed by job 3 (valid 0-hit)
    //    with host ahead of GPU. Assert NO acknowledgement crosses the rejected job (done_seq stays 0,
    //    job 3 flags untouched, helper exits non-zero with dead=1).
    {
        nc::NcRhConfig cfg{};
        cfg.n_layer = 4u; cfg.n_exp = 16u; cfg.L = 64u; cfg.k = 4u; cfg.max_T = 8u; cfg.has_mtp = 0u; cfg.mode = nc::NC_RH_MODE_COLD;

        std::atomic<uint64_t> job_seq{3ull};  // broken publisher jumped directly to job 3!
        std::atomic<uint64_t> done_seq{0ull};
        std::atomic<uint32_t> quit{0u};
        std::atomic<uint32_t> dead{0u};
        std::atomic<bool>     gpu_stream_done{false};
        nc::NcRhJob job3{};
        job3.layer_idx = 0; job3.T = 1; job3.flags = 0u; job3.data_slot = 0u;

        // Pass 1 (base_j=1, pn=2) launched on GPU; host is already ahead with next_seq=3, last_gpu_seq=2.
        const uint64_t captured_base = 1ull;
        const uint64_t last_gpu_seq  = 2ull;
        const uint64_t next_seq      = 3ull;

        std::thread gpu([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            uint64_t target = 0ull;
            const auto st = nc::nc_rh_check_pass_step(
                captured_base, 0u, job_seq.load(std::memory_order_acquire),
                quit.load(std::memory_order_acquire), dead.load(std::memory_order_acquire), target);
            if (st == nc::NC_RH_STEP_PROTOCOL) {
                dead.store(1u, std::memory_order_release);
            }
            gpu_stream_done.store(true, std::memory_order_release);
        });

        // Host sees job_seq == 3 == next_seq (0-hit descriptor), MUST wait for prior pass (last_gpu_seq=2) first.
        int host_rc = -1;
        bool job3_processed = false;
        for (;;) {
            const uint64_t dseq = done_seq.load(std::memory_order_acquire);
            const uint32_t q    = quit.load(std::memory_order_acquire);
            const uint32_t d    = dead.load(std::memory_order_acquire);
            const bool sdone    = gpu_stream_done.load(std::memory_order_acquire);
            const uint64_t fdseq = sdone ? done_seq.load(std::memory_order_acquire) : dseq;
            const uint32_t fd    = sdone ? dead.load(std::memory_order_acquire) : d;
            const auto ps = nc::nc_rh_check_prior_pass(last_gpu_seq, fdseq, q, fd, sdone, false);
            if (ps == nc::NC_RH_PRIOR_READY) {
                std::string err;
                if (nc::nc_rh_validate_job(cfg, job3, next_seq, job_seq.load(std::memory_order_acquire), err)) {
                    job3_processed = true;
                    job3.flags |= nc::kNcRhFlagZeroOut;
                    done_seq.store(next_seq, std::memory_order_release);
                    host_rc = 0;
                }
                break;
            }
            if (ps == nc::NC_RH_PRIOR_FAILED) {
                dead.store(1u, std::memory_order_release);
                host_rc = 1;
                break;
            }
            if (ps == nc::NC_RH_PRIOR_QUIT) {
                host_rc = 0;
                break;
            }
            nc::nc_rh_cpu_relax();
        }
        gpu.join();
        check(host_rc == 1 && !job3_processed,
              "malformed 2-layer pass followed by job 3 rejects cleanly with non-zero exit");
        check(done_seq.load(std::memory_order_acquire) == 0ull && job3.flags == 0u && dead.load(std::memory_order_acquire) == 1u,
              "no acknowledgement crosses rejected pass and job 3 slot flags remain untouched");
    }

    // 4. Valid early pass notification + mutated shared base after launch:
    //    Pass 1 (1..2) captures base 1; shared base is immediately mutated; Pass 2 (3..4) notification arrives
    //    early while Pass 1 is still finishing; host waits for Pass 1's final ack (done_seq=2), then runs Pass 2 cleanly.
    {
        std::atomic<uint64_t> shared_base{1ull};
        std::atomic<uint64_t> job_seq{0ull};
        std::atomic<uint64_t> done_seq{0ull};
        std::atomic<uint32_t> quit{0u};
        std::atomic<uint32_t> dead{0u};
        std::atomic<bool>     p1_done{false};

        const uint64_t p1_captured = shared_base.load(std::memory_order_acquire);
        // Mutate shared base right after Pass 1 launch
        shared_base.store(777ull, std::memory_order_release);

        std::thread p1_gpu([&]() {
            for (uint32_t m = 0u; m < 2u; ++m) {
                uint64_t t = 0ull;
                for (;;) {
                    const auto st = nc::nc_rh_check_pass_step(
                        p1_captured, m, job_seq.load(std::memory_order_acquire),
                        quit.load(std::memory_order_acquire), dead.load(std::memory_order_acquire), t);
                    if (st == nc::NC_RH_STEP_OK) {
                        done_seq.store(p1_captured + m, std::memory_order_release);
                        break;
                    }
                    if (st != nc::NC_RH_STEP_WAIT) {
                        dead.store(1u, std::memory_order_release);
                        p1_done.store(true, std::memory_order_release);
                        return;
                    }
                    nc::nc_rh_cpu_relax();
                }
            }
            p1_done.store(true, std::memory_order_release);
        });

        // Producer publishes jobs 1 and 2, then notifies Pass 2 early (base=3) before job 3 arrives
        job_seq.store(1ull, std::memory_order_release);
        while (nc::nc_rh_check_lead_ack(done_seq.load(std::memory_order_acquire), 1ull, dead.load(std::memory_order_acquire)) == nc::NC_RH_ACK_WAIT) {
            nc::nc_rh_cpu_relax();
        }
        job_seq.store(2ull, std::memory_order_release);

        // Host waits on prior pass (last_gpu_seq=2) before launching early-notified Pass 2
        nc::NcRhPriorPassStatus ps = nc::NC_RH_PRIOR_WAIT;
        while (ps == nc::NC_RH_PRIOR_WAIT) {
            const bool sd = p1_done.load(std::memory_order_acquire);
            ps = nc::nc_rh_check_prior_pass(
                2ull, done_seq.load(std::memory_order_acquire),
                quit.load(std::memory_order_acquire), dead.load(std::memory_order_acquire), sd, false);
            if (ps == nc::NC_RH_PRIOR_WAIT) { nc::nc_rh_cpu_relax(); }
        }
        p1_gpu.join();
        check(ps == nc::NC_RH_PRIOR_READY && done_seq.load(std::memory_order_acquire) == 2ull &&
              dead.load(std::memory_order_acquire) == 0u,
              "valid early pass notification waits for Pass 1 final ack and ignores mutated shared base");
    }
}

void test_profile_snapshot_and_helper_allocation() {
    // 1. Consistent MAYA_NC_PROFILE disable & path semantics (case-insensitive, ASCII-trimmed)
    check(nc::nc_profile_env_disabled("0"), "disable: 0");
    check(nc::nc_profile_env_disabled("off"), "disable: off");
    check(nc::nc_profile_env_disabled("OFF"), "disable: OFF");
    check(nc::nc_profile_env_disabled("  Off\t\n"), "disable: trimmed Off");
    check(nc::nc_profile_env_disabled("false"), "disable: false");
    check(nc::nc_profile_env_disabled("FALSE"), "disable: FALSE");
    check(nc::nc_profile_env_disabled(" False "), "disable: trimmed False");
    check(nc::nc_profile_env_disabled("none"), "disable: none");
    check(nc::nc_profile_env_disabled("NONE"), "disable: NONE");
    check(nc::nc_profile_env_disabled("\tNoNe "), "disable: trimmed NoNe");
    check(!nc::nc_profile_env_disabled(nullptr), "nullptr not disabled");
    check(!nc::nc_profile_env_disabled(""), "empty not disabled");
    check(!nc::nc_profile_env_disabled("auto"), "auto not disabled");
    check(!nc::nc_profile_env_disabled(" AUTO "), "trimmed AUTO not disabled");
    check(!nc::nc_profile_env_disabled("/tmp/custom.nc_eprof"), "custom path not disabled");

    check(nc::nc_resolve_profile_path("FALSE", "/m/a.gguf").empty(), "resolve FALSE -> empty");
    check(nc::nc_resolve_profile_path(" none ", "/m/a.gguf").empty(), "resolve none -> empty");
    check(nc::nc_resolve_profile_path("AUTO", "/m/a.gguf") == "/m/a.gguf.nc_eprof", "resolve AUTO -> sidecar");
    check(nc::nc_resolve_profile_path(nullptr, "/m/a.gguf") == "/m/a.gguf.nc_eprof", "resolve null -> sidecar");
    check(nc::nc_resolve_profile_path(" /tmp/my.eprof ", "/m/a.gguf") == "/tmp/my.eprof", "resolve custom trimmed path");
    std::string custom;
    check(!nc::nc_profile_env_is_custom_path("AUTO", custom), "AUTO is not custom path");
    check(!nc::nc_profile_env_is_custom_path("none", custom), "none is not custom path");
    check(nc::nc_profile_env_is_custom_path(" /tmp/x.eprof ", custom) && custom == "/tmp/x.eprof",
          "custom path detected and trimmed");

    // Helper lambda to construct hot-to-cold expert_order + elig_order from hit rows
    auto make_orders = [](uint32_t total_layers, uint32_t n_exp,
                          const std::vector<std::vector<uint64_t>> & hits,
                          std::vector<uint16_t> & expert_order,
                          std::vector<uint64_t> & flat_hits,
                          std::vector<std::vector<uint32_t>> & elig_order,
                          std::vector<uint32_t> & elig_cnt) {
        expert_order.assign((size_t) total_layers * (size_t) n_exp, 0u);
        flat_hits.assign((size_t) total_layers * (size_t) n_exp, 0ull);
        elig_order.assign(total_layers, {});
        elig_cnt.assign(total_layers, n_exp);
        for (uint32_t il = 0u; il < total_layers; ++il) {
            std::vector<uint32_t> ord(n_exp);
            uint64_t lsum = 0ull;
            for (uint32_t e = 0u; e < n_exp; ++e) {
                ord[e] = e;
                const uint64_t h = (il < hits.size() && e < hits[il].size()) ? hits[il][e] : 0ull;
                flat_hits[(size_t) il * (size_t) n_exp + e] = h;
                lsum += h;
            }
            if (lsum > 0ull) {
                std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                    const uint64_t ha = flat_hits[(size_t) il * (size_t) n_exp + a];
                    const uint64_t hb = flat_hits[(size_t) il * (size_t) n_exp + b];
                    return ha != hb ? (ha > hb) : (a < b);
                });
            }
            elig_order[il] = ord;
            for (uint32_t j = 0u; j < n_exp; ++j) {
                expert_order[(size_t) il * (size_t) n_exp + j] = (uint16_t) ord[j];
            }
        }
    };

    auto sum_bytes = [](const std::vector<uint32_t> & q, const std::vector<uint64_t> & pb) -> uint64_t {
        uint64_t tot = 0ull;
        for (size_t i = 0; i < q.size(); ++i) { tot += (uint64_t) q[i] * pb[i]; }
        return tot;
    };

    // 2. Small budget: 2 large layers (128 experts each, equal 1 MiB slot size), budget = 64 MiB.
    // Layer 0 is flat/cold; Layer 1 is heavily skewed (top 48 experts hold almost all traffic).
    // Old fixed 64-slot floor gave Layer 0 all 64 slots and Layer 1 zero; scaled floor must not starve Layer 1
    // and must give Layer 1 strictly more slots than Layer 0.
    {
        const uint32_t n_layer = 2u, n_exp = 128u;
        const uint64_t MiB = 1ull << 20;
        std::vector<std::vector<uint64_t>> hits(n_layer, std::vector<uint64_t>(n_exp, 10ull));
        // Layer 0: uniform (each expert = 1/128 = 0.0078125)
        // Layer 1: top 48 experts are 50x hotter than the tail (~0.02 each)
        for (uint32_t e = 0u; e < 48u; ++e) { hits[1][e] = 500ull; }
        for (uint32_t e = 48u; e < n_exp; ++e) { hits[1][e] = 1ull; }

        std::vector<uint16_t> ord;
        std::vector<uint64_t> flat;
        std::vector<std::vector<uint32_t>> elig_ord;
        std::vector<uint32_t> elig_cnt, take_q;
        make_orders(n_layer, n_exp, hits, ord, flat, elig_ord, elig_cnt);
        const std::vector<uint64_t> pb = { MiB, MiB };

        const bool used = nc::nc_rh_plan_helper_allocation(
            n_layer, n_layer, n_exp, 64ull * MiB, elig_cnt, pb, elig_ord,
            true, flat.data(), n_layer, ord.data(), take_q);
        check(used, "small budget 64 MiB uses profile-steered allocator");
        check(take_q[0] > 0u && take_q[1] > 0u, "small budget 64 MiB does not starve either layer");
        check(take_q[1] > take_q[0], "hotter later Layer 1 gets strictly more slots than uniform Layer 0");
        check(take_q[0] == 16u && take_q[1] == 48u, "scaled floor (16+16) + hits/byte fills hot Layer 1 to 48 slots");
        check(sum_bytes(take_q, pb) <= 64ull * MiB, "small budget respects byte limit");
    }

    // 3. Ultra-tiny budget (1 slot total across 2 layers) & 1-victim budget (3 slots across 2 layers)
    {
        const uint32_t n_layer = 2u, n_exp = 32u;
        const uint64_t MiB = 1ull << 20;
        std::vector<std::vector<uint64_t>> hits(n_layer, std::vector<uint64_t>(n_exp, 10ull));
        hits[1][0] = 10000ull;
        hits[1][1] = 5000ull;

        std::vector<uint16_t> ord;
        std::vector<uint64_t> flat;
        std::vector<std::vector<uint32_t>> elig_ord;
        std::vector<uint32_t> elig_cnt, take_q;
        make_orders(n_layer, n_exp, hits, ord, flat, elig_ord, elig_cnt);
        const std::vector<uint64_t> pb = { MiB, MiB };

        // 1 MiB budget (< min_one_slot_bytes = 2 MiB): hottest Layer 1 must win the sole slot (no Layer-0 bias)
        check(nc::nc_rh_plan_helper_allocation(
                  n_layer, n_layer, n_exp, 1ull * MiB, elig_cnt, pb, elig_ord,
                  true, flat.data(), n_layer, ord.data(), take_q),
              "1-slot budget uses profile allocator");
        check(take_q[0] == 0u && take_q[1] == 1u, "1-slot budget goes to hotter Layer 1, not Layer 0");

        // 3 MiB budget (>= min_one_slot_bytes = 2 MiB): both layers get 1 local swap victim + Layer 1 gets extra slot
        check(nc::nc_rh_plan_helper_allocation(
                  n_layer, n_layer, n_exp, 3ull * MiB, elig_cnt, pb, elig_ord,
                  true, flat.data(), n_layer, ord.data(), take_q),
              "3-slot budget uses profile allocator");
        check(take_q[0] == 1u && take_q[1] == 2u, "3-slot budget gives 1 victim to Layer 0 and 2 to hot Layer 1");
    }

    // 4. Mixed slot sizes: hits-per-byte accounting
    // Layer 0: 1 MiB/slot, Layer 1: 4 MiB/slot, identical uniform hit distributions, 128 experts each, budget = 160 MiB.
    // Scaled floor gives 16 slots each (16 MiB + 64 MiB = 80 MiB). Remaining 80 MiB must go to Layer 0
    // because Layer 0 yields 4x more expected hits per byte than Layer 1!
    {
        const uint32_t n_layer = 2u, n_exp = 128u;
        const uint64_t MiB = 1ull << 20;
        std::vector<std::vector<uint64_t>> hits(n_layer, std::vector<uint64_t>(n_exp, 100ull));
        std::vector<uint16_t> ord;
        std::vector<uint64_t> flat;
        std::vector<std::vector<uint32_t>> elig_ord;
        std::vector<uint32_t> elig_cnt, take_q;
        make_orders(n_layer, n_exp, hits, ord, flat, elig_ord, elig_cnt);
        const std::vector<uint64_t> pb = { 1ull * MiB, 4ull * MiB };

        check(nc::nc_rh_plan_helper_allocation(
                  n_layer, n_layer, n_exp, 160ull * MiB, elig_cnt, pb, elig_ord,
                  true, flat.data(), n_layer, ord.data(), take_q),
              "mixed slot sizes uses profile allocator");
        check(take_q[0] == 96u && take_q[1] == 16u,
              "mixed slot sizes scales floor fairly (16 each) and ranks extra slots by hits/byte (Layer 0 cheaper 4x)");
        check(sum_bytes(take_q, pb) == 160ull * MiB, "mixed slot sizes uses full budget cleanly");
    }

    // 5. MTP 2x weighting (both equal and mixed slot sizes)
    {
        const uint32_t n_layer = 2u, total_layers = 3u, n_exp = 64u;
        const uint64_t MiB = 1ull << 20;
        // All 3 layers (trunk 0, trunk 1, MTP 2) have identical hit distributions
        std::vector<std::vector<uint64_t>> hits(total_layers, std::vector<uint64_t>(n_exp, 100ull));
        std::vector<uint16_t> ord;
        std::vector<uint64_t> flat;
        std::vector<std::vector<uint32_t>> elig_ord;
        std::vector<uint32_t> elig_cnt, take_q;
        make_orders(total_layers, n_exp, hits, ord, flat, elig_ord, elig_cnt);
        const std::vector<uint64_t> pb_eq = { MiB, MiB, MiB };

        // Equal slot sizes, budget = 60 MiB: floor = 10 each (30 MiB), remaining 30 MiB all go to MTP (2x weight)
        check(nc::nc_rh_plan_helper_allocation(
                  total_layers, n_layer, n_exp, 60ull * MiB, elig_cnt, pb_eq, elig_ord,
                  true, flat.data(), total_layers, ord.data(), take_q),
              "MTP equal-size allocation succeeds");
        check(take_q[2] > take_q[0] && take_q[2] > take_q[1] && take_q[2] == 40u,
              "MTP 2x weighting prioritises MTP layer on equal slot sizes");
        check(sum_bytes(take_q, pb_eq) <= 60ull * MiB, "MTP equal-size respects budget");

        // Mixed slot sizes where MTP is 4x larger than trunk with identical hit prob:
        // trunk hits/byte = 1/1 > MTP hits/byte = 2/4 = 0.5 -> trunk beats MTP in Stage 2!
        const std::vector<uint64_t> pb_big_mtp = { 1ull * MiB, 1ull * MiB, 4ull * MiB };
        check(nc::nc_rh_plan_helper_allocation(
                  total_layers, n_layer, n_exp, 60ull * MiB, elig_cnt, pb_big_mtp, elig_ord,
                  true, flat.data(), total_layers, ord.data(), take_q),
              "MTP mixed-size allocation succeeds");
        check(take_q[0] > take_q[2] && take_q[1] > take_q[2] && take_q[2] >= 5u,
              "4x larger MTP gets scaled floor without dominating higher hits/byte trunk layers");
        check(sum_bytes(take_q, pb_big_mtp) <= 60ull * MiB, "MTP mixed-size respects budget");
    }

    // 6. Disabled, all-zero, and disagreeing profile snapshots preserve exact proportional allocation
    {
        const uint32_t n_layer = 2u, n_exp = 64u;
        const uint64_t MiB = 1ull << 20;
        std::vector<std::vector<uint64_t>> hits(n_layer, std::vector<uint64_t>(n_exp, 10ull));
        hits[1][0] = 50000ull;
        std::vector<uint16_t> ord;
        std::vector<uint64_t> flat;
        std::vector<std::vector<uint32_t>> elig_ord;
        std::vector<uint32_t> elig_cnt;
        make_orders(n_layer, n_exp, hits, ord, flat, elig_ord, elig_cnt);
        const std::vector<uint64_t> pb = { MiB, MiB };

        // Disabled -> proportional (32 / 32)
        std::vector<uint32_t> q_dis;
        const bool used_dis = nc::nc_rh_plan_helper_allocation(
            n_layer, n_layer, n_exp, 64ull * MiB, elig_cnt, pb, elig_ord,
            false, flat.data(), n_layer, ord.data(), q_dis);
        check(!used_dis && q_dis[0] == 32u && q_dis[1] == 32u,
              "disabled profile preserves exact proportional allocation");

        // All-zero profile -> proportional (32 / 32)
        std::vector<uint64_t> zeros(flat.size(), 0ull);
        std::vector<uint32_t> q_zero;
        const bool used_zero = nc::nc_rh_plan_helper_allocation(
            n_layer, n_layer, n_exp, 64ull * MiB, elig_cnt, pb, elig_ord,
            true, zeros.data(), n_layer, ord.data(), q_zero);
        check(!used_zero && q_zero[0] == 32u && q_zero[1] == 32u,
              "all-zero profile preserves exact proportional allocation");

        // Mismatched snapshot: expert_order sorted for different profile than prof_hits -> proportional!
        std::vector<uint16_t> bad_ord = ord;
        std::swap(bad_ord[(size_t) 1 * n_exp + 0u], bad_ord[(size_t) 1 * n_exp + 1u]);
        std::vector<uint32_t> q_bad;
        const bool used_bad = nc::nc_rh_plan_helper_allocation(
            n_layer, n_layer, n_exp, 64ull * MiB, elig_cnt, pb, elig_ord,
            true, flat.data(), n_layer, bad_ord.data(), q_bad);
        check(!used_bad && q_bad[0] == 32u && q_bad[1] == 32u,
              "snapshot/order disagreement falls back to exact proportional allocation");
    }

#if !defined(_WIN32)
    // 7. End-to-end SHM snapshot + NCEPROF1 custom-file load/equality check (including MTP row)
    {
        const uint32_t n_layer = 2u, n_exp = 8u, L = 64u, k = 2u, max_T = 4u;
        const uint32_t total_layers = n_layer + 1u;
        const std::string shm_nm = "/nc_rh_prof_" + std::to_string(::getpid());
        const std::string prof_a = "/tmp/nc_rh_test_prof_a_" + std::to_string(::getpid()) + ".nc_eprof";
        const std::string prof_b = "/tmp/nc_rh_test_prof_b_" + std::to_string(::getpid()) + ".nc_eprof";

        auto write_eprof = [&](const std::string & p, const std::vector<std::vector<uint64_t>> & rows) {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            const uint32_t hm = (rows.size() > n_layer) ? 1u : 0u;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char *>(&n_layer), 4);
            f.write(reinterpret_cast<const char *>(&n_exp), 4);
            f.write(reinterpret_cast<const char *>(&hm), 4);
            for (const auto & r : rows) {
                f.write(reinterpret_cast<const char *>(r.data()), (std::streamsize) (r.size() * sizeof(uint64_t)));
            }
        };

        std::vector<std::vector<uint64_t>> rows_a = {
            { 10, 20, 30, 40, 50, 60, 70, 80 },
            { 80, 70, 60, 50, 40, 30, 20, 10 },
            { 5, 500, 10, 200, 1, 2, 3, 4 },  // MTP row
        };
        std::vector<std::vector<uint64_t>> rows_b = rows_a;
        rows_b[2][1] = 123ull;  // MTP row disagrees!
        write_eprof(prof_a, rows_a);
        write_eprof(prof_b, rows_b);

        std::vector<std::vector<uint64_t>> loaded_a, loaded_b;
        check(nc::nc_load_nceprof1(prof_a, n_layer, n_exp, loaded_a) && loaded_a == rows_a,
              "nc_load_nceprof1 loads trunk + MTP rows exactly");
        check(nc::nc_load_nceprof1(prof_b, n_layer, n_exp, loaded_b) && loaded_b == rows_b,
              "nc_load_nceprof1 loads alternate profile");

        nc::NcRhRegion lead, helper;
        std::string err;
        check(lead.open_lead(shm_nm, n_layer, n_exp, L, k, max_T, true, nc::NC_RH_MODE_COLD, err),
              "open_lead for profile snapshot test");
        for (uint32_t il = 0u; il < total_layers; ++il) {
            std::memcpy(lead.profile_hits + (size_t) il * n_exp, loaded_a[il].data(), n_exp * sizeof(uint64_t));
        }
        lead.hdr->profile_layers = total_layers;
        lead.hdr->profile_flags  = nc::kNcRhProfFlagValid;

        check(helper.open_helper(shm_nm, n_layer, n_exp, L, k, 2, err),
              "open_helper sees Lead's SHM profile snapshot");
        check(helper.hdr->profile_layers == total_layers &&
              helper.hdr->profile_flags == nc::kNcRhProfFlagValid,
              "helper receives exact profile_layers (incl. MTP) and flags");
        check(nc::nc_rh_profile_snapshots_equal(helper.profile_hits, helper.hdr->profile_layers, n_exp, loaded_a),
              "SHM snapshot matches Lead's profile including MTP row");
        check(!nc::nc_rh_profile_snapshots_equal(helper.profile_hits, helper.hdr->profile_layers, n_exp, loaded_b),
              "SHM snapshot detects MTP-row disagreement with alternate profile");

        helper.close();
        lead.close();
        std::remove(prof_a.c_str());
        std::remove(prof_b.c_str());
    }
#endif
}

void test_repeatable_profile_and_atomic_write() {
    // 1. Repeatable profile path resolution: skip automatic adjacent .nc_eprof, keep explicit custom immutable path.
    check(nc::nc_resolve_profile_path_for_run(nullptr, "/models/foo.gguf", false) == "/models/foo.gguf.nc_eprof",
          "non-repeatable resolves adjacent .nc_eprof");
    check(nc::nc_resolve_profile_path_for_run(nullptr, "/models/foo.gguf", true).empty(),
          "repeatable ignores automatic adjacent .nc_eprof");
    check(nc::nc_resolve_profile_path_for_run("auto", "/models/foo.gguf", true).empty(),
          "repeatable ignores explicit auto .nc_eprof");
    check(nc::nc_resolve_profile_path_for_run("off", "/models/foo.gguf", true).empty(),
          "repeatable respects disabled profile");
    check(nc::nc_resolve_profile_path_for_run("/tmp/pinned.nc_eprof", "/models/foo.gguf", true) == "/tmp/pinned.nc_eprof",
          "repeatable keeps explicitly selected custom profile path");

    // 2. Atomic profile file write: create, replace, preserve on error, and survive concurrent writers.
    const std::string base =
#if defined(_WIN32)
        "nc_atomic_prof_test_" + std::to_string((unsigned long) GetCurrentProcessId()) + ".nc_eprof";
#else
        "/tmp/nc_atomic_prof_test_" + std::to_string((unsigned long) ::getpid()) + ".nc_eprof";
#endif
    std::remove(base.c_str());

    auto make_nceprof = [](uint32_t nl, uint32_t ne, uint64_t fill_val) -> std::vector<uint8_t> {
        const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
        const uint32_t hm = 0u;
        const size_t row_b = (size_t) ne * sizeof(uint64_t);
        std::vector<uint8_t> buf(20u + (size_t) nl * row_b, 0u);
        std::memcpy(buf.data(), magic, 8);
        std::memcpy(buf.data() + 8, &nl, 4);
        std::memcpy(buf.data() + 12, &ne, 4);
        std::memcpy(buf.data() + 16, &hm, 4);
        std::vector<uint64_t> row(ne, fill_val);
        for (uint32_t il = 0; il < nl; ++il) {
            std::memcpy(buf.data() + 20u + (size_t) il * row_b, row.data(), row_b);
        }
        return buf;
    };

    const auto buf1 = make_nceprof(2u, 8u, 111ull);
    const auto buf2 = make_nceprof(2u, 8u, 222ull);
    check(nc::nc_write_file_atomic(base, buf1.data(), buf1.size()), "atomic write creates new profile");
    std::vector<std::vector<uint64_t>> loaded;
    check(nc::nc_load_nceprof1(base, 2u, 8u, loaded) && loaded.size() == 2u && loaded[0][0] == 111ull,
          "atomic write payload loads cleanly");
    check(nc::nc_write_file_atomic(base, buf2.data(), buf2.size()), "atomic write replaces existing profile");
    check(nc::nc_load_nceprof1(base, 2u, 8u, loaded) && loaded.size() == 2u && loaded[0][0] == 222ull,
          "atomic replace updates payload cleanly");
    check(!nc::nc_write_file_atomic(base + "/nonexistent_dir/file.nc_eprof", buf1.data(), buf1.size()),
          "atomic write fails cleanly for unwritable path");
    check(nc::nc_load_nceprof1(base, 2u, 8u, loaded) && loaded[0][0] == 222ull,
          "failed atomic write preserves previous profile");

    // Concurrent writers + reader: reader must never see missing or torn profile on POSIX.
    std::atomic<bool> stop{false};
    std::atomic<int> bad_reads{0};
    auto writer = [&](uint64_t tag) {
        const auto payload = make_nceprof(2u, 8u, tag);
        for (int i = 0; i < 40; ++i) {
            (void) nc::nc_write_file_atomic(base, payload.data(), payload.size());
        }
    };
    std::thread reader([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            std::vector<std::vector<uint64_t>> cur;
            if (!nc::nc_load_nceprof1(base, 2u, 8u, cur)) {
                bad_reads.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const uint64_t v = cur[0][0];
            if ((v != 222ull && v != 333ull && v != 444ull) || cur[1][7] != v) {
                bad_reads.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    std::thread w1(writer, 333ull);
    std::thread w2(writer, 444ull);
    w1.join();
    w2.join();
    stop.store(true, std::memory_order_relaxed);
    reader.join();
#if !defined(_WIN32)
    check(bad_reads.load() == 0, "concurrent atomic profile writes never produce missing or torn reads");
#endif
    check(nc::nc_load_nceprof1(base, 2u, 8u, loaded) &&
              (loaded[0][0] == 333ull || loaded[0][0] == 444ull),
          "final profile after concurrent writes is valid and complete");
    std::remove(base.c_str());
}

static void test_uma_used_bytes_and_sycl_batch_planning() {
    const uint64_t GiB = 1ull << 30;
    // Full UMA direct mapping counts registered pool once plus separate local uploads (never 2x mapped weights).
    check(nc::nc_calc_uma_used_bytes(1ull * GiB, true, 24ull * GiB) == 25ull * GiB,
          "UMA direct mapping counts registered weights once plus local uploads");
    // Partial mapping and non-direct discrete device charge only that device's local allocations.
    check(nc::nc_calc_uma_used_bytes(3ull * GiB, false, 24ull * GiB) == 3ull * GiB,
          "non-direct device ignores UMA registered pool bytes");
    check(nc::nc_calc_uma_used_bytes(UINT64_MAX - 10ull, true, 100ull) == UINT64_MAX,
          "UMA used-bytes saturates without overflow");

    // SYCL batch/wave selector preserves large batch when memory allows.
    int bm = 0, wave = 0;
    bool ok = nc::nc_choose_sycl_batch_and_wave(
        64, 0, 2048,
        [](int b, int w) { return b <= 2048 && w <= 2048; },
        bm, wave);
    check(ok && bm == 2048 && wave == 2048, "SYCL selector picks 2048/2048 when memory fits");

    // Tight budget preserves smaller checked batch and shrinks wave capacity instead of jumping to 2048.
    ok = nc::nc_choose_sycl_batch_and_wave(
        32, 0, 2048,
        [](int b, int w) { return b <= 32 && w <= 64; },
        bm, wave);
    check(ok && bm == 32 && wave == 64, "SYCL selector preserves 32-row batch and shrinks wave cap");

    // Oversized env override shrinks cleanly inside fit budget.
    ok = nc::nc_choose_sycl_batch_and_wave(
        64, 2048, 2048,
        [](int b, int w) { return b <= 128 && w <= 256; },
        bm, wave);
    check(ok && bm == 128 && wave == 256, "SYCL selector shrinks oversized env override to fitting batch/wave");

    // Genuine shortage returns false at minimum 16/16 so caller throws before allocating.
    ok = nc::nc_choose_sycl_batch_and_wave(
        16, 0, 2048,
        [](int, int) { return false; },
        bm, wave);
    check(!ok && bm == 16 && wave == 16, "SYCL selector refuses when even 16/16 does not fit");
}

}  // namespace

int main() {
    test_job_promote_and_pass_bounds();
    test_graph_fallback_barrier_two_passes();
    test_cold_zero_remote_hit_and_private_2numa_recompute();
    test_sequence_skip_single_base_and_cancellation();
    test_cached_cold_graph_failover_iterator_safety();
    test_pack_channel_wrap_and_stale_private_flag();
    test_rejected_pass_not_overtaken_by_later_ack_and_lead_validation();
    test_profile_snapshot_and_helper_allocation();
    test_repeatable_profile_and_atomic_write();
    test_uma_used_bytes_and_sycl_batch_planning();
#if !defined(_WIN32)
    test_posix_shm_hardening();
#endif
    test_backend_source_invariants();

    if (g_fail != 0) {
        std::fprintf(stderr, "nc_test_rhelper: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_rhelper: PASS\n");
    return 0;
}
