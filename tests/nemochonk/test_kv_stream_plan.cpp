// Unit tests for nemochonk KV streaming planner (--kv-streaming auto|on|off, --kv-resident N).
// Tests synthetic hardware layouts covering:
//   - 2x 12 GB Maya-L / Maya-M 128K (118K prompt): must keep KV resident under auto
//   - Tight-VRAM must-stream (2x 24 GB 5x512K overflow, 1x 16 GB 512K overflow): must stream (auto-fit)
//   - Meaningful expert-gain offload (2x 24 GB 5x512K fitting KV, 1x 24 GB 512K): streams (auto-offload) + hint
//   - Already-high VRAM residency (2x 24 GB single-slot 512K): keeps KV resident under auto
//   - Explicit on / off / --kv-resident overrides, UMA APU, mixed-GPU, dense model, host RAM cap

#include "nc_kv_stream_plan.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Helper: populate NemoChonk-Nano-like model geometry (8 sparse trunk layers + optional MTP sparse layer,
// D = Vd = 256, Id = 128) and derive total_mand_est / total_full_est / gpu0_fixed consistently.
nc::kv_stream_plan_input make_nc_case(int64_t n_ctx, uint32_t n_seq_max, bool mtp, int kv_mode, bool kv_auto,
                                      uint64_t gpu0_budget, uint64_t sum_budgets, uint64_t sum_other_ws,
                                      uint64_t global_plus_ws0, uint64_t mtp_mand_w, uint64_t trunk_mand_w,
                                      uint64_t trunk_exp_w, uint64_t mtp_exp_w, uint64_t host_kv_cap) {
    nc::kv_stream_plan_input in;
    in.kv_stream_req  = -1;
    in.n_ctx          = n_ctx;
    in.n_seq_max      = n_seq_max;
    in.n_sparse_trunk = 8;
    in.mtp            = mtp;
    in.kv_mode        = kv_mode;
    in.kv_auto        = kv_auto;
    in.kv_switch      = 524288;
    in.d_k            = 256;
    in.d_v            = 256;
    in.d_idx          = 128;
    in.gpu0_budget    = gpu0_budget;
    in.sum_budgets    = sum_budgets;
    in.sum_other_ws   = sum_other_ws;
    in.host_kv_cap    = host_kv_cap;

    const uint64_t kv_k = nc::kv_stream_buf_bytes(n_ctx, in.d_k, kv_mode, kv_auto, in.kv_switch);
    const uint64_t kv_v = nc::kv_stream_buf_bytes(n_ctx, in.d_v, kv_mode, kv_auto, in.kv_switch);
    const uint64_t kv_i = nc::kv_stream_idx_buf_bytes(n_ctx, in.d_idx, kv_mode, kv_auto);
    const uint64_t kv_layer = (kv_k + kv_v + kv_i) * static_cast<uint64_t>(n_seq_max);

    in.gpu0_fixed      = global_plus_ws0 + (mtp ? (mtp_mand_w + kv_layer) : 0ull);
    in.total_mand_est  = trunk_mand_w + kv_layer * in.n_sparse_trunk;
    in.total_exp_bytes = trunk_exp_w + (mtp ? mtp_exp_w : 0ull);
    in.total_full_est  = in.total_mand_est + in.total_exp_bytes;
    return in;
}

void test_2x12gb_maya_l_128k_keeps_kv_resident() {
    // Reproduces #1908: 2x 12 GB GPUs (~11 GiB budget each), Maya-L (~46.5 GiB experts, ~12 GiB mandatory),
    // 131072 ctx (118K cold prompt), f16 KV, single sequence, MTP on and off.
    // Full KV is 1.25-1.41 GiB; streaming saves only 0.75-0.84 GiB (~260 / 14336 = 1.8% of experts).
    for (bool mtp : {true, false}) {
        auto in = make_nc_case(/*n_ctx=*/131072, /*n_seq_max=*/1, mtp, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/11 * GiB, /*sum_budgets=*/22 * GiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/512 * MiB, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/512 * MiB, /*host_kv_cap=*/32 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "2x12GB Maya-L 128K auto: must keep KV resident");
        check(r.full_kv_fits, "2x12GB Maya-L 128K auto: full KV fits");
        check(!r.suggest_off_hint, "2x12GB Maya-L 128K auto: no hint when disabled");
        check(nc::kv_stream_startup_hint(r) == nullptr, "2x12GB Maya-L 128K auto: startup hint null");
    }
}

void test_2x12gb_maya_m_128k_keeps_kv_resident() {
    // Reproduces #1908 on Maya-M (IQ3_S, ~35 GiB experts, ~11 GiB mandatory) at 131072 ctx f16.
    for (bool mtp : {true, false}) {
        auto in = make_nc_case(/*n_ctx=*/131072, /*n_seq_max=*/1, mtp, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/11 * GiB, /*sum_budgets=*/22 * GiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/450 * MiB, /*trunk_mand_w=*/8 * GiB,
                               /*trunk_exp_w=*/35 * GiB, /*mtp_exp_w=*/400 * MiB, /*host_kv_cap=*/32 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "2x12GB Maya-M 128K auto: must keep KV resident");
        check(r.full_kv_fits, "2x12GB Maya-M 128K auto: full KV fits");
        check(nc::kv_stream_startup_hint(r) == nullptr, "2x12GB Maya-M 128K auto: startup hint null");
    }
}

void test_2x12gb_maya_l_256k_keeps_kv_resident() {
    // 2x 12 GB Maya-L at 256K f16: saves ~1.97 GiB (~4.2% of experts), still below threshold.
    auto in = make_nc_case(/*n_ctx=*/262144, /*n_seq_max=*/1, /*mtp=*/true, /*kv_mode=*/1, /*kv_auto=*/false,
                           /*gpu0_budget=*/11 * GiB, /*sum_budgets=*/22 * GiB, /*sum_other_ws=*/300 * MiB,
                           /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/512 * MiB, /*trunk_mand_w=*/9 * GiB,
                           /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/512 * MiB, /*host_kv_cap=*/32 * GiB);
    const auto r = nc::plan_kv_streaming(in);
    check(!r.enable, "2x12GB Maya-L 256K auto: keeps KV resident");
    check(r.full_kv_fits, "2x12GB Maya-L 256K auto: full KV fits");
}

void test_tight_vram_must_stream_auto_fit() {
    // Case A: 2x 24 GB GPUs (tight WDDM usable budget 18.5 GiB each = 37 GiB), --parallel 5 --max-context 524288
    // --kv f16 (full KV = 25 GiB + ~12.5 GiB mandatory+globals > 37 GiB). Must stream via auto-fit, no off-hint.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/5, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/18500 * MiB, /*sum_budgets=*/37000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9500 * MiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "2x24GB 5x512K overflow: must enable streaming");
        check(!r.full_kv_fits, "2x24GB 5x512K overflow: full_kv_fits is false");
        check(std::strcmp(r.reason, "auto-fit") == 0, "2x24GB 5x512K overflow: reason is auto-fit");
        check(r.resident_rows == 32768, "2x24GB 5x512K overflow: picks largest 32K window");
        check(!r.idx_host, "2x24GB 5x512K overflow: keeps idx_k in VRAM when it fits");
        check(!r.suggest_off_hint, "2x24GB 5x512K overflow: must NOT suggest --kv-streaming off");
        check(nc::kv_stream_startup_hint(r) == nullptr, "2x24GB 5x512K overflow: startup hint null");
    }

    // Case B: 1x 16 GB GPU (14.8 GiB budget), Maya-L 512K f16 (mandatory + 5.6 GiB KV > 14.8 GiB).
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/1, /*mtp=*/true, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/14800 * MiB, /*sum_budgets=*/14800 * MiB, /*sum_other_ws=*/0,
                               /*global_plus_ws0=*/2200 * MiB, /*mtp_mand_w=*/512 * MiB, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/512 * MiB, /*host_kv_cap=*/32 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "1x16GB 512K overflow: must enable streaming");
        check(!r.full_kv_fits, "1x16GB 512K overflow: full_kv_fits is false");
        check(std::strcmp(r.reason, "auto-fit") == 0, "1x16GB 512K overflow: reason is auto-fit");
        check(nc::kv_stream_startup_hint(r) == nullptr, "1x16GB 512K overflow: no off-hint");
    }
}

void test_meaningful_expert_gain_auto_offload_and_hint() {
    // Case A: 2x 24 GB GPUs (22.5 GiB budget each = 45 GiB), Maya-S (~30 GiB experts),
    // --parallel 5 --max-context 524288 --kv f16. Full 25 GiB KV fits alongside ~12 GiB mandatory,
    // leaving ~7.7 GiB for experts, while streaming recovers >= 18.75 GiB (+62% of total experts, +240% pool growth).
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/5, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "2x24GB 5x512K Maya-S auto-offload: must enable streaming");
        check(r.full_kv_fits, "2x24GB 5x512K Maya-S auto-offload: full_kv_fits is true");
        check(std::strcmp(r.reason, "auto-offload") == 0, "2x24GB 5x512K Maya-S auto-offload: reason is auto-offload");
        check(r.resident_rows == 32768, "2x24GB 5x512K Maya-S auto-offload: 32K resident window");
        check(r.suggest_off_hint, "2x24GB 5x512K Maya-S auto-offload: sets suggest_off_hint");
        const char * hint = nc::kv_stream_startup_hint(r);
        check(hint != nullptr && std::strstr(hint, "--kv-streaming off") != nullptr,
              "2x24GB 5x512K Maya-S auto-offload: startup hint mentions --kv-streaming off");
    }

    // Case B: 1x 24 GB GPU (22.5 GiB budget), Maya-L, 512K f16 single slot.
    // Full KV (5.625 GiB) fits, leaving ~5.2 GiB for experts; streaming frees ~4.22 GiB (+9.1% total, +81% pool).
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/1, /*mtp=*/true, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/22500 * MiB, /*sum_other_ws=*/0,
                               /*global_plus_ws0=*/2200 * MiB, /*mtp_mand_w=*/512 * MiB, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/512 * MiB, /*host_kv_cap=*/32 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "1x24GB 512K Maya-L auto-offload: enables streaming");
        check(r.full_kv_fits, "1x24GB 512K Maya-L auto-offload: full KV fits");
        check(std::strcmp(r.reason, "auto-offload") == 0, "1x24GB 512K Maya-L auto-offload: reason is auto-offload");
        const char * hint = nc::kv_stream_startup_hint(r);
        check(hint != nullptr && std::strstr(hint, "--kv-streaming off") != nullptr,
              "1x24GB 512K Maya-L auto-offload: startup hint mentions --kv-streaming off");
    }

    // Case C: 1x 24 GB GPU, Maya-L, 1M context with --kv auto (f16 -> q8 past 512K).
    {
        auto in = make_nc_case(/*n_ctx=*/1048576, /*n_seq_max=*/1, /*mtp=*/true, /*kv_mode=*/1, /*kv_auto=*/true,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/22500 * MiB, /*sum_other_ws=*/0,
                               /*global_plus_ws0=*/2200 * MiB, /*mtp_mand_w=*/512 * MiB, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/512 * MiB, /*host_kv_cap=*/32 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "1x24GB 1M kv-auto Maya-L: enables streaming");
        check(std::strcmp(r.reason, "auto-offload") == 0, "1x24GB 1M kv-auto Maya-L: reason is auto-offload");
        check(r.suggest_off_hint, "1x24GB 1M kv-auto Maya-L: prints off-hint");
    }
}

void test_2x24gb_single_slot_512k_keeps_kv_resident() {
    // 2x 24 GB GPUs (45 GiB), Maya-L, single-slot 512K f16: already holds ~27 GiB (~59%) of experts in VRAM,
    // so freeing 4.22 GiB only grows the VRAM expert pool by ~15% (<25%). Keep KV resident for full prefill speed.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/1, /*mtp=*/true, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/512 * MiB, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/512 * MiB, /*host_kv_cap=*/32 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "2x24GB single-slot 512K Maya-L: keeps KV resident (pool growth < 25%)");
    }

    // 2x 24 GB GPUs (45 GiB), Maya-S (~30 GiB experts), single-slot 512K f16: missing_exp is only ~1.6 GiB,
    // so effective expert gain is capped at 1.6 GiB (<2 GiB floor). Must keep KV resident.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/1, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/32 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "2x24GB single-slot 512K Maya-S: keeps KV resident (effective gain capped by missing_exp)");
    }
}

void test_explicit_on_and_off_overrides() {
    // Explicit --kv-streaming on on 2x 12 GB Maya-L 128K (where auto keeps KV resident) must still stream.
    {
        auto in = make_nc_case(/*n_ctx=*/131072, /*n_seq_max=*/1, /*mtp=*/true, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/11 * GiB, /*sum_budgets=*/22 * GiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/512 * MiB, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/512 * MiB, /*host_kv_cap=*/32 * GiB);
        in.kv_stream_req = 1;
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "explicit on: enables streaming even when auto declines");
        check(r.resident_rows == 32768, "explicit on: default resident window 32768");
        check(std::strcmp(r.reason, "explicit") == 0, "explicit on: reason is explicit");
        check(!r.suggest_off_hint, "explicit on: no auto off-hint");
        check(nc::kv_stream_startup_hint(r) == nullptr, "explicit on: startup hint null");
    }

    // Explicit --kv-streaming on --kv-resident 65536 on 2x 24 GB 5x512K f16 (matches exact 17.50 GiB saved / 20 GiB RAM).
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/5, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
        in.kv_stream_req   = 1;
        in.kv_resident_req = 65536;
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "explicit on + resident 65536: enabled");
        check(r.resident_rows == 65536, "explicit on + resident 65536: honors window");
        check(!r.idx_host, "explicit on + resident 65536: idx stays in VRAM");
        check(r.saved_vram_bytes == (17ull * GiB + 512ull * MiB), "explicit on + resident 65536: saves 17.50 GiB");
        check(r.ram_bytes == 20ull * GiB, "explicit on + resident 65536: uses 20.00 GiB RAM");
        check(!r.suggest_off_hint, "explicit on + resident 65536: no off-hint");
    }

    // Explicit --kv-streaming off overrides even tight-VRAM overflow.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/5, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/18500 * MiB, /*sum_budgets=*/37000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9500 * MiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
        in.kv_stream_req = 0;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "explicit off: never enables streaming");
        check(nc::kv_stream_startup_hint(r) == nullptr, "explicit off: startup hint null");
    }

    // Explicit --kv-streaming on when n_ctx <= resident window is a no-op.
    {
        auto in = make_nc_case(/*n_ctx=*/32768, /*n_seq_max=*/1, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/11 * GiB, /*sum_budgets=*/22 * GiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/46 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/32 * GiB);
        in.kv_stream_req = 1;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "explicit on with n_ctx <= 32768: no-op");
    }
}

void test_edge_cases_uma_mixed_dense_ram_cap() {
    // Unified-memory APU never auto-enables streaming.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/5, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/18500 * MiB, /*sum_budgets=*/37000 * MiB, /*sum_other_ws=*/0,
                               /*global_plus_ws0=*/3 * GiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9500 * MiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
        in.all_integrated = true;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "all_integrated APU: never auto-enables streaming");
    }

    // Mixed discrete+APU helper does not trigger auto-offload when full KV fits.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/5, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
        in.has_mixed_pair = true;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "mixed discrete+APU: does not trigger auto-offload when KV fits");
    }

    // Dense model (total_exp_bytes == 0): Trigger B never activates even if force_offload is set.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/4, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/0, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
        in.force_offload = true;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "dense model (0 experts): never triggers auto-offload");
    }

    // Insufficient host RAM cap prevents auto-offload cleanly.
    {
        auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/5, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                               /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                               /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                               /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/8 * GiB);
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "host RAM cap too small (8 GiB < 20 GiB KV RAM): declines streaming");
    }
}

void test_skewed_2card_fixed_split_and_host_cap_boundary() {
    // Skewed 2-card fixed-split counterexample:
    // 2 discrete cards, 8 sparse trunk layers (4 per card), no MTP, 131072 rows, FP16 K/V=256, idx=128.
    // Per sparse layer full KV = 131072 * (256 + 256 + 128) * 2 = 160 MiB.
    // 32768-row ring saves (131072 - 32768) * (256 + 256) * 2 = 96 MiB/layer (768 MiB total < 2 GiB floor).
    // Card 0 is 32 MiB short for its 4 assigned layers; Card 1 has 2 GiB spare so aggregate budget fits.
    // Planner MUST preflight per-card, see resident fails, trigger auto-fit (before 2 GiB floor), and emit NO off-hint.
    auto make_skewed = [](uint64_t host_cap) {
        nc::kv_stream_plan_input in;
        in.kv_stream_req  = -1;
        in.n_ctx          = 131072;
        in.n_seq_max      = 1;
        in.n_sparse_trunk = 8;
        in.mtp            = false;
        in.kv_mode        = 1;
        in.kv_auto        = false;
        in.d_k            = 256;
        in.d_v            = 256;
        in.d_idx          = 128;
        in.host_kv_cap    = host_cap;

        // 8 sparse layers, each 1000 MiB mandatory base + 160 MiB full KV = 1160 MiB; 4 layers on card 0 = 4640 MiB.
        in.layer_counts    = {4, 4};
        in.layer_mand_base = std::vector<uint64_t>(8, 1000 * MiB);
        in.layer_exp_bytes = std::vector<uint64_t>(8, 4 * GiB);
        in.layer_is_sparse = std::vector<uint8_t>(8, 1);

        const uint64_t g0_fixed = 1000 * MiB;
        const uint64_t g1_fixed = 256 * MiB;
        // Card 0 avail = 4608 MiB (32 MiB short of 4640 MiB!); Card 1 avail = 6688 MiB (+2048 MiB spare).
        in.dev_budgets    = {g0_fixed + 4608 * MiB, g1_fixed + 6688 * MiB};
        in.dev_fixed      = {g0_fixed, g1_fixed};
        in.dev_bw         = {100, 100};
        in.gpu0_budget    = in.dev_budgets[0];
        in.sum_budgets    = in.dev_budgets[0] + in.dev_budgets[1];
        in.gpu0_fixed     = g0_fixed;
        in.sum_other_ws   = g1_fixed;
        in.total_mand_est = 8ull * (1000 * MiB + 160 * MiB);
        in.total_exp_bytes = 8ull * 4 * GiB;
        in.total_full_est = in.total_mand_est + in.total_exp_bytes;
        return in;
    };

    // Exact host RAM needed for K+V (idx stays in VRAM): 8 * 131072 * (256 + 256) * 2 = 1024 MiB = 1 GiB.
    const uint64_t ram_need = 8ull * 131072ull * 512ull * 2ull;
    {
        auto in = make_skewed(ram_need);  // exactly at host-cap boundary
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "skewed 2-card fixed split at host cap: enables streaming");
        check(!r.full_kv_fits, "skewed 2-card fixed split: full_kv_fits must be false");
        check(std::strcmp(r.reason, "auto-fit") == 0, "skewed 2-card fixed split: reason is auto-fit");
        check(r.resident_rows == 32768, "skewed 2-card fixed split: chooses 32K ring");
        check(!r.idx_host, "skewed 2-card fixed split: keeps idx in VRAM");
        check(!r.suggest_off_hint, "skewed 2-card fixed split: must NOT emit --kv-streaming off hint");
        check(nc::kv_stream_startup_hint(r) == nullptr, "skewed 2-card fixed split: hint is null");
    }
    {
        auto in = make_skewed(ram_need - 1ull);  // 1 byte below host-cap boundary
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "skewed 2-card fixed split 1B below host cap: declines streaming");
        check(!r.full_kv_fits, "skewed 2-card fixed split below host cap: full_kv_fits is false");
        check(!r.suggest_off_hint, "skewed 2-card fixed split below host cap: no off-hint");
    }
    // Larger savings (>2 GiB) on a skewed split where resident fails must still pick auto-fit and NEVER emit off-hint.
    {
        auto in = make_skewed(32 * GiB);
        in.n_ctx = 524288;
        // Full KV per layer = 640 MiB; 4 layers = 2560 MiB + 4000 MiB = 6560 MiB.
        // Card 0 avail = 6500 MiB (60 MiB short); Card 1 avail = 9000 MiB (+2440 MiB spare -> aggregate fits).
        in.dev_budgets[0] = in.dev_fixed[0] + 6500 * MiB;
        in.dev_budgets[1] = in.dev_fixed[1] + 9000 * MiB;
        in.gpu0_budget    = in.dev_budgets[0];
        in.sum_budgets    = in.dev_budgets[0] + in.dev_budgets[1];
        in.total_mand_est = 8ull * (1000 * MiB + 640 * MiB);
        in.total_full_est = in.total_mand_est + in.total_exp_bytes;
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "skewed 2-card 512K: enables streaming");
        check(!r.full_kv_fits, "skewed 2-card 512K: full_kv_fits is false");
        check(std::strcmp(r.reason, "auto-fit") == 0, "skewed 2-card 512K: reason is auto-fit");
        check(!r.suggest_off_hint, "skewed 2-card 512K: never suggests impossible --kv-streaming off");
    }
}

void test_whole_layer_rounding_auto_split_and_host_boundary() {
    // Auto whole-layer split (layer_counts empty) across 2 cards with 5 identical sparse layers:
    // Each layer mandatory = 1000 MiB base + 160 MiB full KV (128K f16) = 1160 MiB (total 5800 MiB).
    // Card 0 avail = 3000 MiB (holds at most 2 whole layers = 2320 MiB; 3 layers = 3480 > 3000).
    // Card 1 avail = 3000 MiB (holds at most 2 whole layers = 2320 MiB; remaining 3 layers = 3480 > 3000!).
    // Total avail = 6000 MiB >= 5800 MiB (aggregate WOULD say full_kv_fits!),
    // yet whole-layer rounding leaves 5 layers unplaceable across (3000, 3000) MiB.
    // With 32K streaming, each layer shrinks to 1000 + 64 = 1064 MiB -> 2 layers = 2128, 3 layers = 3192 (>3000).
    // Give Card 1 avail = 3250 MiB so aggregate = 6250 >= 5800, 3 resident layers = 3480 > 3250 (fails!),
    // while 3 streamed layers = 3192 <= 3250 (succeeds!).
    auto make_rounding = [](uint64_t host_cap) {
        nc::kv_stream_plan_input in;
        in.kv_stream_req   = -1;
        in.n_ctx           = 131072;
        in.n_seq_max       = 1;
        in.n_sparse_trunk  = 5;
        in.mtp             = false;
        in.kv_mode         = 1;
        in.kv_auto         = false;
        in.d_k             = 256;
        in.d_v             = 256;
        in.d_idx           = 128;
        in.host_kv_cap     = host_cap;
        in.layer_mand_base = std::vector<uint64_t>(5, 1000 * MiB);
        in.layer_exp_bytes = std::vector<uint64_t>(5, 4 * GiB);
        in.layer_is_sparse = std::vector<uint8_t>(5, 1);

        const uint64_t g0_fixed = 500 * MiB;
        const uint64_t g1_fixed = 256 * MiB;
        in.dev_budgets          = {g0_fixed + 3000 * MiB, g1_fixed + 3250 * MiB};
        in.dev_fixed            = {g0_fixed, g1_fixed};
        in.dev_bw               = {100, 100};
        in.gpu0_budget          = in.dev_budgets[0];
        in.sum_budgets          = in.dev_budgets[0] + in.dev_budgets[1];
        in.gpu0_fixed           = g0_fixed;
        in.sum_other_ws         = g1_fixed;
        in.total_mand_est       = 5ull * (1000 * MiB + 160 * MiB);
        in.total_exp_bytes      = 5ull * 4 * GiB;
        in.total_full_est       = in.total_mand_est + in.total_exp_bytes;
        return in;
    };

    const uint64_t ram_need = 5ull * 131072ull * 512ull * 2ull;  // 640 MiB
    {
        auto in = make_rounding(ram_need);
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable, "whole-layer rounding at host cap: enables auto-fit");
        check(!r.full_kv_fits, "whole-layer rounding: full_kv_fits must be false");
        check(std::strcmp(r.reason, "auto-fit") == 0, "whole-layer rounding: reason is auto-fit");
        check(!r.suggest_off_hint, "whole-layer rounding: no off-hint");
    }
    {
        auto in = make_rounding(ram_need - 1ull);
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "whole-layer rounding below host cap: declines streaming");
        check(!r.full_kv_fits, "whole-layer rounding below host cap: full_kv_fits is false");
    }
}

void test_expert_cache_caps_zero_saturated_and_partial() {
    // Base layout: 1x 24 GB (22.5 GiB budget), Maya-L 512K f16 (normally triggers auto-offload, +4.22 GiB gain).
    auto make_base = []() {
        nc::kv_stream_plan_input in;
        in.kv_stream_req   = -1;
        in.n_ctx           = 524288;
        in.n_seq_max       = 1;
        in.n_sparse_trunk  = 8;
        in.mtp             = false;
        in.kv_mode         = 1;
        in.kv_auto         = false;
        in.d_k             = 256;
        in.d_v             = 256;
        in.d_idx           = 128;
        in.host_kv_cap     = 32 * GiB;
        in.layer_mand_base = std::vector<uint64_t>(8, 1 * GiB);
        in.layer_exp_bytes = std::vector<uint64_t>(8, 5 * GiB);  // 40 GiB total experts
        in.layer_is_sparse = std::vector<uint8_t>(8, 1);
        const uint64_t g0_fixed = 3 * GiB;
        // Mandatory = 8 GiB base + 5 GiB full KV = 13 GiB; avail = 19.5 GiB -> 6.5 GiB free for experts.
        // Streaming 32K saves 3.75 GiB -> post-stream free = 10.25 GiB (+3.75 GiB = 9.4% total, +57.7% pool).
        in.dev_budgets     = {g0_fixed + 19500 * MiB};
        in.dev_fixed       = {g0_fixed};
        in.dev_bw          = {100};
        in.gpu0_budget     = in.dev_budgets[0];
        in.sum_budgets     = in.dev_budgets[0];
        in.gpu0_fixed      = g0_fixed;
        in.total_mand_est  = 8 * GiB + 5 * GiB;
        in.total_exp_bytes = 40 * GiB;
        in.total_full_est  = in.total_mand_est + in.total_exp_bytes;
        return in;
    };

    // Uncapped baseline enables auto-offload.
    {
        auto in = make_base();
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable && std::strcmp(r.reason, "auto-offload") == 0, "cap baseline: uncapped enables auto-offload");
    }
    // Zero byte cap (--expert-cache-mib 0): 0 usable slots before and after -> must NOT stream.
    {
        auto in = make_base();
        in.force_offload    = true;
        in.expert_cache_mib = 0;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "zero byte expert cap: must NOT enable auto-offload");
    }
    // Zero percentage cap (MAYA_NC_GPU_EXPERTS_VRAM=0): 0 usable slots -> must NOT stream.
    {
        auto in = make_base();
        in.force_offload = true;
        in.exp_vram_pct  = 0;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "zero pct expert cap: must NOT enable auto-offload");
    }
    // Already-saturated byte cap (4096 MiB <= 6.5 GiB pre-stream free): 0 usable gain -> must NOT stream.
    {
        auto in = make_base();
        in.force_offload    = true;
        in.expert_cache_mib = 4096;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "saturated byte expert cap: must NOT enable auto-offload");
    }
    // Already-saturated percentage cap (15% of 40 GiB = 6 GiB <= 6.5 GiB pre-stream): 0 usable gain -> must NOT stream.
    {
        auto in = make_base();
        in.force_offload = true;
        in.exp_vram_pct  = 15;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "saturated pct expert cap: must NOT enable auto-offload");
    }
    // Partially binding byte cap: 8000 MiB (~7.81 GiB) vs 6.5 GiB pre-stream -> gain only ~1.3 GiB (< 2 GiB floor).
    {
        auto in = make_base();
        in.force_offload    = true;
        in.expert_cache_mib = 8000;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "partially binding byte cap (<2 GiB usable gain): must NOT enable auto-offload");
    }
    // Partially binding percentage cap: 20% of 40 GiB = 8 GiB vs 6.5 GiB pre-stream -> gain 1.5 GiB (< 2 GiB floor).
    {
        auto in = make_base();
        in.force_offload = true;
        in.exp_vram_pct  = 20;
        const auto r = nc::plan_kv_streaming(in);
        check(!r.enable, "partially binding pct cap (<2 GiB usable gain): must NOT enable auto-offload");
    }
    // Loose percentage cap: 30% of 40 GiB = 12 GiB (> 10.25 GiB post-stream) -> full +3.75 GiB usable -> enables!
    {
        auto in = make_base();
        in.force_offload = true;
        in.exp_vram_pct  = 30;
        const auto r = nc::plan_kv_streaming(in);
        check(r.enable && std::strcmp(r.reason, "auto-offload") == 0,
              "non-binding pct cap (30%): enables auto-offload");
    }
}

void test_integer_overflow_bounds() {
    // kv_switch near INT64_MAX must not signed-overflow when adding 16.
    const int64_t imax = std::numeric_limits<int64_t>::max();
    const uint64_t b1  = nc::kv_stream_buf_bytes(/*cap_rows=*/131072, /*dim=*/256, /*kv_mode=*/1,
                                                 /*kv_auto=*/true, /*kv_switch=*/imax);
    const uint64_t b2  = nc::kv_stream_buf_bytes(/*cap_rows=*/131072, /*dim=*/256, /*kv_mode=*/1,
                                                 /*kv_auto=*/true, /*kv_switch=*/imax - 5);
    const uint64_t exp = 131072ull * 256ull * 2ull;
    check(b1 == exp, "kv_switch=INT64_MAX clamps cleanly to cap_rows without overflow");
    check(b2 == exp, "kv_switch=INT64_MAX-5 clamps cleanly to cap_rows without overflow");

    // Synthetic extreme dimensions saturate cleanly to UINT64_MAX rather than wrapping to tiny values.
    const uint64_t huge = nc::kv_stream_buf_bytes(/*cap_rows=*/imax / 2, /*dim=*/imax / 2, /*kv_mode=*/0,
                                                  /*kv_auto=*/false, /*kv_switch=*/524288);
    check(huge == std::numeric_limits<uint64_t>::max(), "extreme dimensions saturate to UINT64_MAX");

    // Fraction check with huge rhs does not overflow.
    check(!nc::kv_stream_ge_fraction(1000ull, std::numeric_limits<uint64_t>::max(), 2ull, 25ull),
          "kv_stream_ge_fraction with UINT64_MAX rhs does not wrap");
}

void test_mixed_gpu_explicit_split_helper_off_and_lead_ordering() {
    // 1. Exact mixed discrete+integrated explicit-split counterexample:
    // Discrete primary (3,000 MiB) + integrated secondary (1,505 MiB), fixed layer_counts = {1, 1},
    // gpu0_fixed = 800 MiB, ws_margin_n = 192 + 161 = 353 MiB, helper_ws_margin = 256 MiB,
    // 2 sparse layers of 1,024 MiB mandatory + 2,048 MiB experts, 1 slot, 131,072 rows, FP16 256/256/128,
    // no MTP, 4 GiB host cap.
    // Explicit split disables helper -> secondary gets 353 MiB charge (avail 1,152 MiB < 1,184 MiB resident),
    // so full KV does NOT fit and auto-fit selects 32,768 rows (1,088 MiB <= 1,152 MiB, 64 MiB spare).
    const uint64_t global_bytes     = 383 * MiB;
    const uint64_t ws_margin_0      = 417 * MiB;
    const uint64_t gpu0_fixed       = global_bytes + ws_margin_0;  // 800 MiB
    const uint64_t ws_margin_n      = (192 + 161) * MiB;
    const uint64_t helper_ws_margin = 256 * MiB;

    std::vector<nc::mixed_device_desc> devs(2);
    devs[0].runtime_id       = 0;
    devs[0].integrated       = false;
    devs[0].bw_score         = 1000;
    devs[0].effective_budget = 3000 * MiB;
    devs[1].runtime_id       = 1;
    devs[1].integrated       = true;
    devs[1].bw_score         = 200;
    devs[1].effective_budget = 1505 * MiB;

    auto make_kpi = [&](const std::vector<nc::mixed_device_desc> & dlist,
                        const nc::mixed_plan_options &             mopt,
                        const std::vector<int> &                   counts,
                        uint64_t                                   exp_per_layer = 2048 * MiB) {
        nc::kv_stream_plan_input kpi;
        kpi.kv_stream_req    = -1;
        kpi.n_ctx            = 131072;
        kpi.n_seq_max        = 1;
        kpi.n_sparse_trunk   = 2;
        kpi.mtp              = false;
        kpi.kv_mode          = 1;
        kpi.kv_auto          = false;
        kpi.d_k              = 256;
        kpi.d_v              = 256;
        kpi.d_idx            = 128;
        kpi.host_kv_cap      = 4 * GiB;
        kpi.n_exp            = 128;
        kpi.global_bytes     = global_bytes;
        kpi.ws_margin_0      = ws_margin_0;
        kpi.layer_counts     = counts;
        kpi.layer_mand_base  = {1024 * MiB, 1024 * MiB};
        kpi.layer_exp_bytes  = {exp_per_layer, exp_per_layer};
        kpi.layer_pair_bytes = {exp_per_layer / 128ull, exp_per_layer / 128ull};
        kpi.layer_is_sparse  = {1, 1};
        kpi.total_mand_est   = 2ull * (1024 * MiB + 160 * MiB);
        kpi.total_exp_bytes  = 2ull * exp_per_layer;
        kpi.total_full_est   = kpi.total_mand_est + kpi.total_exp_bytes;
        nc::populate_kv_stream_device_layout(kpi, dlist, mopt, gpu0_fixed, ws_margin_n, helper_ws_margin);
        return kpi;
    };

    {
        nc::mixed_plan_options mopt;
        mopt.policy               = nc::helper_policy::auto_mode;
        mopt.explicit_layer_split = true;
        auto kpi = make_kpi(devs, mopt, {1, 1});
        check(!kpi.has_mixed_pair, "mixed explicit split: helper is disabled (has_mixed_pair=false)");
        check(kpi.dev_fixed.size() == 2 && kpi.dev_fixed[1] == ws_margin_n,
              "mixed explicit split: secondary integrated GPU charged ws_margin_n (192+161 MiB), not 256 MiB");
        const auto r = nc::plan_kv_streaming(kpi);
        check(!r.full_kv_fits, "mixed explicit split: full_kv_fits must be false (1184 > 1152 MiB)");
        check(r.enable, "mixed explicit split: enables KV streaming");
        check(std::strcmp(r.reason, "auto-fit") == 0, "mixed explicit split: reason is auto-fit");
        check(r.resident_rows == 32768, "mixed explicit split: auto-fit chooses 32,768 rows");
        check(!r.idx_host, "mixed explicit split: keeps idx in VRAM");
        check(!r.suggest_off_hint, "mixed explicit split: must NOT emit --kv-streaming off hint");
    }

    // 2. Helper explicitly disabled (helper_policy::off, e.g. MAYA_NC_HELPER=off or MAYA_NC_TP=1) with auto split:
    // Tight primary (2,000 MiB -> avail 1,200 MiB, fits 1 resident layer = 1,184 MiB, cannot fit 2 = 2,368 MiB)
    // + tight secondary integrated (1,505 MiB -> avail 1,152 MiB with ws_margin_n, CANNOT fit 1 resident layer!).
    {
        devs[0].effective_budget = 2000 * MiB;
        nc::mixed_plan_options mopt;
        mopt.policy               = nc::helper_policy::off;
        mopt.explicit_layer_split = false;
        auto kpi = make_kpi(devs, mopt, {});
        check(!kpi.has_mixed_pair, "helper-off mixed auto split: has_mixed_pair is false");
        check(kpi.dev_fixed.size() == 2 && kpi.dev_fixed[1] == ws_margin_n,
              "helper-off mixed auto split: secondary charged ws_margin_n (353 MiB), not helper margin");
        const auto r = nc::plan_kv_streaming(kpi);
        check(!r.full_kv_fits, "helper-off mixed auto split: full_kv_fits must be false");
        check(r.enable && std::strcmp(r.reason, "auto-fit") == 0 && r.resident_rows == 32768,
              "helper-off mixed auto split: auto-fit chooses 32,768 rows");
    }

    // 3. Helper active (auto_mode, no explicit split) with APU listed BEFORE discrete lead:
    // Actual mixed planner activates (experts spill from 12 GiB discrete lead to 64 GiB APU helper) ->
    // reorders to [discrete lead0, integrated helper] with lead0 charged gpu0_fixed and helper charged 256 MiB.
    {
        std::vector<nc::mixed_device_desc> apu_first(2);
        apu_first[0].runtime_id       = 0;
        apu_first[0].integrated       = true;
        apu_first[0].bw_score         = 200;
        apu_first[0].effective_budget = 64 * GiB;
        apu_first[1].runtime_id       = 1;
        apu_first[1].integrated       = false;
        apu_first[1].bw_score         = 1000;
        apu_first[1].effective_budget = 12 * GiB;

        nc::mixed_plan_options mopt;
        mopt.policy               = nc::helper_policy::auto_mode;
        mopt.explicit_layer_split = false;
        auto kpi = make_kpi(apu_first, mopt, {}, /*exp_per_layer=*/8 * GiB);
        check(kpi.has_mixed_pair, "helper-active APU-first pair: has_mixed_pair is true");
        check(!kpi.all_integrated, "helper-active APU-first pair: all_integrated is false");
        check(kpi.dev_budgets.size() == 2 && kpi.dev_budgets[0] == 12 * GiB && kpi.dev_budgets[1] == 64 * GiB,
              "helper-active APU-first pair: reorders discrete lead first, APU helper last");
        check(kpi.dev_fixed[0] == gpu0_fixed && kpi.dev_fixed[1] == helper_ws_margin,
              "helper-active APU-first pair: lead0 gets gpu0_fixed and helper gets helper_ws_margin");
        const auto r = nc::plan_kv_streaming(kpi);
        check(r.full_kv_fits && !r.enable, "helper-active APU-first pair: full KV fits, no auto-offload streaming");

        // With helper explicitly off on the same APU-first pair, original runtime order & ws_margin_n are kept.
        mopt.policy = nc::helper_policy::off;
        auto kpi_off = make_kpi(apu_first, mopt, {}, /*exp_per_layer=*/8 * GiB);
        check(!kpi_off.has_mixed_pair, "helper-off APU-first pair: has_mixed_pair is false");
        check(kpi_off.dev_budgets[0] == 64 * GiB && kpi_off.dev_budgets[1] == 12 * GiB,
              "helper-off APU-first pair: preserves original runtime order");
        check(kpi_off.dev_fixed[0] == gpu0_fixed && kpi_off.dev_fixed[1] == ws_margin_n,
              "helper-off APU-first pair: secondary gets ws_margin_n");
    }

    // 4. Automatic helper rejection fallback counterexample:
    // Discrete 1,952 MiB (BW 1,000) + integrated 2,656 MiB (BW 200), primary fixed 800 MiB (383 global + 417 ws),
    // secondary ws 353 MiB, helper ws 256 MiB, 2 sparse layers each 1,024 MiB mandatory + 2,048 MiB experts
    // (128 x 16 MiB), ctx 131,072, 1 slot, FP16 256/256/128, no MTP, 4 GiB host cap, auto helper, no fixed counts.
    // Full KV (160 MiB/layer -> 1,184 MiB/layer): lead 0 avail = 1,152 MiB < 1,184 MiB -> plan_mixed_devices
    // returns active=false -> ordinary fallback keeps original order and charges 353 MiB on secondary
    // (avail 2,303 MiB < 2,368 MiB for both layers -> full_kv_fits=false!).
    // Streaming 32,768 rows (64 MiB/layer -> 1,088 MiB/layer): lead 0 fits layer 0 (1,088 <= 1,152), helper fits
    // hybrid tail layer 1 (1,088 <= 2,400) -> plan_mixed_devices returns active=true -> auto-fit picks 32,768 rows
    // with NO --kv-streaming off hint.
    {
        std::vector<nc::mixed_device_desc> auto_devs(2);
        auto_devs[0].runtime_id       = 0;
        auto_devs[0].integrated       = false;
        auto_devs[0].bw_score         = 1000;
        auto_devs[0].effective_budget = 1952 * MiB;
        auto_devs[1].runtime_id       = 1;
        auto_devs[1].integrated       = true;
        auto_devs[1].bw_score         = 200;
        auto_devs[1].effective_budget = 2656 * MiB;

        nc::mixed_plan_options mopt;
        mopt.policy               = nc::helper_policy::auto_mode;
        mopt.explicit_layer_split = false;

        // Directly verify actual mixed planner result at full KV (active=false) vs 32,768 rows (active=true).
        nc::mixed_model_costs mc_full;
        mc_full.n_layer          = 2;
        mc_full.n_exp            = 128;
        mc_full.global_bytes     = global_bytes;
        mc_full.ws_margin_0      = ws_margin_0;
        mc_full.ws_margin_n      = ws_margin_n;
        mc_full.helper_ws_margin = helper_ws_margin;
        mc_full.mtp              = false;
        mc_full.layer_mand_cost  = {1184 * MiB, 1184 * MiB};
        mc_full.layer_exp_bytes  = {2048 * MiB, 2048 * MiB};
        mc_full.layer_pair_bytes = {16 * MiB, 16 * MiB};
        const auto mp_full = nc::plan_mixed_devices(auto_devs, mc_full, mopt);
        check(!mp_full.active, "auto mixed fallback fixture: full-KV plan_mixed_devices has active=false");

        nc::mixed_model_costs mc_32k = mc_full;
        mc_32k.layer_mand_cost       = {1088 * MiB, 1088 * MiB};
        const auto mp_32k = nc::plan_mixed_devices(auto_devs, mc_32k, mopt);
        check(mp_32k.active && mp_32k.hybrid_tail_on_helper,
              "auto mixed fallback fixture: 32,768-row plan_mixed_devices has active=true (hybrid tail)");

        auto kpi = make_kpi(auto_devs, mopt, {});
        check(!kpi.has_mixed_pair, "auto mixed fallback fixture: full-KV layout keeps has_mixed_pair=false");
        check(kpi.dev_fixed.size() == 2 && kpi.dev_fixed[1] == ws_margin_n,
              "auto mixed fallback fixture: full-KV layout charges ordinary ws_margin_n (353 MiB), not 256 MiB");

        const auto r = nc::plan_kv_streaming(kpi);
        check(!r.full_kv_fits, "auto mixed fallback fixture: full_kv_fits must be false");
        check(r.enable, "auto mixed fallback fixture: enables KV streaming");
        check(std::strcmp(r.reason, "auto-fit") == 0, "auto mixed fallback fixture: reason is auto-fit");
        check(r.resident_rows == 32768, "auto mixed fallback fixture: auto-fit picks 32,768 rows");
        check(!r.idx_host, "auto mixed fallback fixture: keeps idx in VRAM");
        check(!r.suggest_off_hint, "auto mixed fallback fixture: must NOT suggest --kv-streaming off");
        check(nc::kv_stream_startup_hint(r) == nullptr,
              "auto mixed fallback fixture: startup hint must be null");
    }

    // 5. Per-candidate ring mixed planner check:
    // Discrete 1,872 MiB (lead avail 1,072 MiB) + integrated 2,520 MiB (ordinary avail 2,167 MiB, helper avail 2,264 MiB).
    // At full KV (1,184 MiB/layer) and 32,768 rows (1,088 MiB/layer), layer 0 still exceeds lead 0 (1,072 MiB), so
    // plan_mixed_devices returns active=false and ordinary fallback fails (2,176 > 2,167 at 32K).
    // At 16,384 rows (1,072 MiB/layer), plan_mixed_devices activates (hybrid tail) -> auto-fit selects 16,384 rows.
    {
        std::vector<nc::mixed_device_desc> ring_devs(2);
        ring_devs[0].runtime_id       = 0;
        ring_devs[0].integrated       = false;
        ring_devs[0].bw_score         = 1000;
        ring_devs[0].effective_budget = 1872 * MiB;
        ring_devs[1].runtime_id       = 1;
        ring_devs[1].integrated       = true;
        ring_devs[1].bw_score         = 200;
        ring_devs[1].effective_budget = 2520 * MiB;

        nc::mixed_plan_options mopt;
        mopt.policy               = nc::helper_policy::auto_mode;
        mopt.explicit_layer_split = false;
        auto kpi = make_kpi(ring_devs, mopt, {});
        const auto r = nc::plan_kv_streaming(kpi);
        check(!r.full_kv_fits, "per-candidate mixed check: full_kv_fits is false");
        check(r.enable && std::strcmp(r.reason, "auto-fit") == 0, "per-candidate mixed check: auto-fit enabled");
        check(r.resident_rows == 16384, "per-candidate mixed check: skips 32K (active=false) and picks 16,384 rows");
        check(!r.idx_host && !r.suggest_off_hint, "per-candidate mixed check: idx in VRAM and no off-hint");
    }

    // 6. HIP explicit MAYA_NC_BATCH_MAX override mixed-workspace margin unification:
    // On HIP, an explicit MAYA_NC_BATCH_MAX > 64 adds extra_ws = (batch_max - 64) * per_tok_b + idx_pre_res_b
    // (at least 32 MiB for idx_pre_res_b alone) to all three mixed workspace margins (ws_margin_0, ws_margin_n,
    // helper_ws_margin). Preflight and final placement must use the exact same shared helper so the override
    // cannot invalidate full KV or the chosen ring after preflight, while ordinary fallback keeps unadjusted margins.
    {
        nc::mixed_plan_options mopt;
        mopt.policy               = nc::helper_policy::auto_mode;
        mopt.explicit_layer_split = false;

        nc::mixed_batch_margin_config hip_ovr;
        hip_ovr.enabled                = true;
        hip_ovr.base_batch_max         = 64;
        hip_ovr.max_batch_max          = 2048;
        hip_ovr.has_explicit_batch_max = true;
        hip_ovr.explicit_batch_max     = 128;
        hip_ovr.target_batch_cap       = 512;
        hip_ovr.per_tok_bytes          = 0;
        hip_ovr.idx_pre_res_bytes      = 32 * MiB;  // exact 32 MiB lower bound

        auto make_hip_kpi = [&](const std::vector<nc::mixed_device_desc> & dlist,
                                const nc::mixed_batch_margin_config *      bcfg) {
            auto kpi = make_kpi(dlist, mopt, {});
            if (bcfg != nullptr) {
                nc::populate_kv_stream_device_layout(
                    kpi, dlist, mopt, gpu0_fixed, ws_margin_n, helper_ws_margin, bcfg);
            }
            return kpi;
        };

        // 6a. Budgets 1,984 / 1,472 MiB with extra_mixed_ws = 32 MiB:
        // Without override: full KV (1,184 MiB/layer) fits on lead0 (1,984 - 800 = 1,184) & helper (1,472 - 256 = 1,216).
        // With HIP explicit override (+32 MiB mixed margins): lead0 avail drops to 1,152 < 1,184 -> full-KV mixed plan
        // turns inactive -> ordinary fallback (unadjusted 800 / 353 MiB -> 1,184 + 1,119 = 2,303 < 2,368 MiB) fails ->
        // full_kv_fits=false, auto-fit picks 32,768 rows (1,088 MiB/layer fits 1,152 lead0 & 1,184 helper) with no off-hint.
        std::vector<nc::mixed_device_desc> ovr1_devs(2);
        ovr1_devs[0].runtime_id       = 0;
        ovr1_devs[0].integrated       = false;
        ovr1_devs[0].bw_score         = 1000;
        ovr1_devs[0].effective_budget = 1984 * MiB;
        ovr1_devs[1].runtime_id       = 1;
        ovr1_devs[1].integrated       = true;
        ovr1_devs[1].bw_score         = 200;
        ovr1_devs[1].effective_budget = 1472 * MiB;

        nc::mixed_model_costs mc_base;
        mc_base.n_layer          = 2;
        mc_base.n_exp            = 128;
        mc_base.global_bytes     = global_bytes;
        mc_base.ws_margin_0      = ws_margin_0;
        mc_base.ws_margin_n      = ws_margin_n;
        mc_base.helper_ws_margin = helper_ws_margin;
        mc_base.mtp              = false;
        mc_base.layer_mand_cost  = {1184 * MiB, 1184 * MiB};
        mc_base.layer_exp_bytes  = {2048 * MiB, 2048 * MiB};
        mc_base.layer_pair_bytes = {16 * MiB, 16 * MiB};

        const auto mp1_no_ovr = nc::plan_mixed_devices_with_batch(
            ovr1_devs, mc_base, mopt, nc::mixed_batch_margin_config{});
        check(mp1_no_ovr.plan.active && mp1_no_ovr.extra_ws_bytes == 0,
              "HIP batch override 1984/1472: baseline without override activates at full KV");

        const auto mp1_full = nc::plan_mixed_devices_with_batch(ovr1_devs, mc_base, mopt, hip_ovr);
        check(!mp1_full.plan.active && mp1_full.batch_max == 128 && mp1_full.extra_ws_bytes == 32 * MiB &&
                  mp1_full.applied_extra_ws_bytes == 0,
              "HIP batch override 1984/1472: +32 MiB mixed margin turns full-KV mixed plan inactive (applied_extra_ws=0)");
        check(mp1_full.effective_costs.ws_margin_0 == mc_base.ws_margin_0 &&
                  mp1_full.effective_costs.ws_margin_n == mc_base.ws_margin_n &&
                  mp1_full.effective_costs.helper_ws_margin == mc_base.helper_ws_margin,
              "HIP batch override 1984/1472: inactive plan restores unadjusted effective_costs");
        {
            const auto fixed_inactive = nc::mixed_plan_device_fixed_charges(
                2, mp1_full.plan.active, -1, gpu0_fixed, ws_margin_n, helper_ws_margin, mp1_full.applied_extra_ws_bytes);
            check(fixed_inactive.size() == 2 && fixed_inactive[0] == gpu0_fixed && fixed_inactive[1] == ws_margin_n,
                  "HIP batch override 1984/1472: inactive fixed charges stay unadjusted (800 / 353 MiB)");
        }

        nc::mixed_model_costs mc_32k = mc_base;
        mc_32k.layer_mand_cost       = {1088 * MiB, 1088 * MiB};
        const auto mp1_32k           = nc::plan_mixed_devices_with_batch(ovr1_devs, mc_32k, mopt, hip_ovr);
        check(mp1_32k.plan.active && mp1_32k.plan.hybrid_tail_on_helper && mp1_32k.batch_max == 128,
              "HIP batch override 1984/1472: 32,768-row mixed plan stays active with +32 MiB margin");

        const auto kpi1 = make_hip_kpi(ovr1_devs, &hip_ovr);
        check(!kpi1.has_mixed_pair,
              "HIP batch override 1984/1472: full-KV layout sets has_mixed_pair=false");
        check(kpi1.dev_fixed.size() == 2 && kpi1.dev_fixed[0] == gpu0_fixed && kpi1.dev_fixed[1] == ws_margin_n,
              "HIP batch override 1984/1472: inactive fallback keeps unadjusted ordinary margins (800 / 353 MiB)");

        const auto r1 = nc::plan_kv_streaming(kpi1);
        check(!r1.full_kv_fits,
              "HIP batch override 1984/1472: full_kv_fits must be false");
        check(r1.enable && std::strcmp(r1.reason, "auto-fit") == 0,
              "HIP batch override 1984/1472: enables auto-fit");
        check(r1.resident_rows == 32768,
              "HIP batch override 1984/1472: auto-fit chooses 32,768 rows");
        check(!r1.idx_host,
              "HIP batch override 1984/1472: keeps idx in VRAM");
        check(!r1.suggest_off_hint && nc::kv_stream_startup_hint(r1) == nullptr,
              "HIP batch override 1984/1472: must NOT emit --kv-streaming off hint");

        // 6b. Budgets 1,904 / 1,425 MiB with extra_mixed_ws = 32 MiB:
        // Without override: 32,768 rows (1,088 MiB/layer) fits on lead0 (1,904 - 800 = 1,104) & helper (1,425 - 256 = 1,169).
        // With HIP explicit override (+32 MiB mixed margins): lead0 avail = 1,072 < 1,088 -> both full-KV and 32,768-row
        // mixed plans turn inactive -> ordinary fallback at 32K has 1,104 / 1,072 MiB avail for two 1,088 MiB layers (layer 1
        // is 16 MiB short -> fails!) -> auto-fit chooses 16,384 rows (1,072 MiB/layer fits 1,072 lead0 & 1,137 helper).
        std::vector<nc::mixed_device_desc> ovr2_devs(2);
        ovr2_devs[0].runtime_id       = 0;
        ovr2_devs[0].integrated       = false;
        ovr2_devs[0].bw_score         = 1000;
        ovr2_devs[0].effective_budget = 1904 * MiB;
        ovr2_devs[1].runtime_id       = 1;
        ovr2_devs[1].integrated       = true;
        ovr2_devs[1].bw_score         = 200;
        ovr2_devs[1].effective_budget = 1425 * MiB;

        const auto mp2_32k_no_ovr = nc::plan_mixed_devices_with_batch(
            ovr2_devs, mc_32k, mopt, nc::mixed_batch_margin_config{});
        check(mp2_32k_no_ovr.plan.active,
              "HIP batch override 1904/1425: baseline without override activates at 32,768 rows");

        const auto mp2_full = nc::plan_mixed_devices_with_batch(ovr2_devs, mc_base, mopt, hip_ovr);
        const auto mp2_32k  = nc::plan_mixed_devices_with_batch(ovr2_devs, mc_32k, mopt, hip_ovr);
        nc::mixed_model_costs mc_16k = mc_base;
        mc_16k.layer_mand_cost       = {1072 * MiB, 1072 * MiB};
        const auto mp2_16k           = nc::plan_mixed_devices_with_batch(ovr2_devs, mc_16k, mopt, hip_ovr);
        check(!mp2_full.plan.active && !mp2_32k.plan.active,
              "HIP batch override 1904/1425: both full-KV and 32,768-row mixed plans turn inactive");
        check(mp2_16k.plan.active && mp2_16k.plan.hybrid_tail_on_helper && mp2_16k.batch_max == 128,
              "HIP batch override 1904/1425: 16,384-row mixed plan activates with +32 MiB margin");

        const auto kpi2 = make_hip_kpi(ovr2_devs, &hip_ovr);
        check(!kpi2.has_mixed_pair,
              "HIP batch override 1904/1425: full-KV layout sets has_mixed_pair=false");
        check(kpi2.dev_fixed.size() == 2 && kpi2.dev_fixed[0] == gpu0_fixed && kpi2.dev_fixed[1] == ws_margin_n,
              "HIP batch override 1904/1425: inactive fallback keeps unadjusted ordinary margins (800 / 353 MiB)");

        const auto r2 = nc::plan_kv_streaming(kpi2);
        check(!r2.full_kv_fits,
              "HIP batch override 1904/1425: full_kv_fits must be false");
        check(r2.enable && std::strcmp(r2.reason, "auto-fit") == 0,
              "HIP batch override 1904/1425: enables auto-fit");
        check(r2.resident_rows == 16384,
              "HIP batch override 1904/1425: auto-fit skips 32K and chooses 16,384 rows");
        check(!r2.idx_host,
              "HIP batch override 1904/1425: keeps idx in VRAM");
        check(!r2.suggest_off_hint && nc::kv_stream_startup_hint(r2) == nullptr,
              "HIP batch override 1904/1425: must NOT emit --kv-streaming off hint");

        // 6c. Non-zero per_tok_bytes + automatic growth controls:
        // Verify (batch_max - 64) * per_tok_bytes + idx_pre_res_bytes math and that automatic growth
        // never invalidates a tight active plan while growing when lead0 has >= 1 GiB spare headroom.
        nc::mixed_batch_margin_config hip_auto;
        hip_auto.enabled                = true;
        hip_auto.base_batch_max         = 64;
        hip_auto.max_batch_max          = 2048;
        hip_auto.has_explicit_batch_max = false;
        hip_auto.target_batch_cap       = 512;
        hip_auto.per_tok_bytes          = 512ull << 10;  // 0.5 MiB/tok -> +32 MiB for 64 extra tokens
        hip_auto.idx_pre_res_bytes      = 32 * MiB;
        check(nc::mixed_batch_extra_ws_bytes(hip_auto, 128) == 64 * MiB,
              "HIP batch helper: (128 - 64) * 512 KiB + 32 MiB == 64 MiB");

        const auto mp_auto_tight = nc::plan_mixed_devices_with_batch(ovr1_devs, mc_base, mopt, hip_auto);
        check(mp_auto_tight.plan.active && mp_auto_tight.batch_max == 64 && mp_auto_tight.extra_ws_bytes == 0,
              "HIP auto growth: tight lead keeps batch_max=64 and never invalidates active plan");

        std::vector<nc::mixed_device_desc> roomy_devs(2);
        roomy_devs[0].runtime_id       = 0;
        roomy_devs[0].integrated       = false;
        roomy_devs[0].bw_score         = 1000;
        roomy_devs[0].effective_budget = 6 * GiB;
        roomy_devs[1].runtime_id       = 1;
        roomy_devs[1].integrated       = true;
        roomy_devs[1].bw_score         = 200;
        roomy_devs[1].effective_budget = 16 * GiB;
        const auto mp_auto_roomy = nc::plan_mixed_devices_with_batch(roomy_devs, mc_base, mopt, hip_auto);
        check(mp_auto_roomy.plan.active && mp_auto_roomy.batch_max == 512 &&
                  mp_auto_roomy.extra_ws_bytes == (448ull * (512ull << 10) + 32 * MiB) &&
                  mp_auto_roomy.applied_extra_ws_bytes == mp_auto_roomy.extra_ws_bytes,
              "HIP auto growth: roomy lead grows batch_max to target_cap (512) with matching extra_ws");

        // 6d. Downstream availability / helper expert upload quota parity:
        // When plan_mixed_devices_with_batch() is active, downstream avail[d] and expert upload
        // quotas must deduct applied_extra_ws_bytes once from every active device's fixed charge
        // so helper tail layers never consume the batch workspace reserve (0 excess over planned).
        auto verify_downstream_helper_quota = [&](const std::vector<nc::mixed_device_desc> & dlist,
                                                  const nc::mixed_model_costs &              mc_ring,
                                                  const nc::mixed_batch_margin_config &      bcfg,
                                                  int64_t                                    ring_rows,
                                                  uint64_t                                   exp_extra_ws,
                                                  uint32_t                                   exp_lead0,
                                                  uint32_t                                   exp_l0_help,
                                                  uint32_t                                   exp_l1_help,
                                                  uint64_t                                   exp_help_bytes,
                                                  const std::string &                        tag) {
            const auto mp = nc::plan_mixed_devices_with_batch(dlist, mc_ring, mopt, bcfg);
            check(mp.plan.active && mp.plan.hybrid_tail_on_helper,
                  (tag + ": active hybrid mixed plan").c_str());
            check(mp.applied_extra_ws_bytes == exp_extra_ws,
                  (tag + ": applied_extra_ws_bytes matches expected reserve").c_str());
            check(mp.effective_costs.ws_margin_0 == mc_ring.ws_margin_0 + exp_extra_ws &&
                      mp.effective_costs.ws_margin_n == mc_ring.ws_margin_n + exp_extra_ws &&
                      mp.effective_costs.helper_ws_margin == mc_ring.helper_ws_margin + exp_extra_ws,
                  (tag + ": effective_costs deducts extra_ws once on all three margins").c_str());

            const size_t n_leads   = mp.plan.lead_indices.size();
            const int    helper_di = static_cast<int>(n_leads);
            const size_t n_dev     = n_leads + 1;
            std::vector<uint64_t> budgets;
            budgets.reserve(n_dev);
            for (int idx : mp.plan.lead_indices) {
                budgets.push_back(dlist[static_cast<size_t>(idx)].effective_budget);
            }
            budgets.push_back(dlist[static_cast<size_t>(mp.plan.helper_index)].effective_budget);

            const auto dev_fixed = nc::mixed_plan_device_fixed_charges(
                n_dev, mp.plan.active, helper_di, gpu0_fixed, ws_margin_n, helper_ws_margin,
                mp.applied_extra_ws_bytes);
            check(dev_fixed.size() == 2 && dev_fixed[0] == gpu0_fixed + exp_extra_ws &&
                      dev_fixed[1] == helper_ws_margin + exp_extra_ws,
                  (tag + ": downstream dev_fixed applies extra_ws once to lead0 & helper").c_str());

            std::vector<uint64_t> avail(n_dev, 0);
            for (size_t d = 0; d < n_dev; ++d) {
                avail[d] = budgets[d] > dev_fixed[d] ? (budgets[d] - dev_fixed[d]) : 0ull;
            }
            std::vector<int> layer_dev(mc_ring.n_layer, 0);
            for (uint32_t il = 0; il < mc_ring.n_layer; ++il) {
                layer_dev[il] = (mp.plan.layer_lead_slot[il] >= 0) ? mp.plan.layer_lead_slot[il] : helper_di;
            }
            std::vector<uint64_t> vram_exp_rem = avail;
            std::vector<uint64_t> dev_exp_total(n_dev, 0);
            for (uint32_t il = 0; il < mc_ring.n_layer; ++il) {
                const size_t d = static_cast<size_t>(layer_dev[il]);
                check(vram_exp_rem[d] >= mc_ring.layer_mand_cost[il],
                      (tag + ": device fits assigned layer mandatory cost").c_str());
                vram_exp_rem[d] -= mc_ring.layer_mand_cost[il];
                dev_exp_total[d] += mc_ring.layer_exp_bytes[il];
            }

            // Confirm preflight_kv_placement agrees to the exact byte with downstream vram_exp_rem & planned pool.
            const auto     kpi_chk   = make_hip_kpi(dlist, &bcfg);
            const uint64_t full_kv_l = nc::kv_stream_full_layer_bytes(kpi_chk);
            const uint64_t kv_k_r    = nc::kv_stream_buf_bytes(ring_rows, kpi_chk.d_k, kpi_chk.kv_mode, kpi_chk.kv_auto, kpi_chk.kv_switch);
            const uint64_t kv_v_r    = nc::kv_stream_buf_bytes(ring_rows, kpi_chk.d_v, kpi_chk.kv_mode, kpi_chk.kv_auto, kpi_chk.kv_switch);
            const uint64_t kv_i_f    = nc::kv_stream_idx_buf_bytes(kpi_chk.n_ctx, kpi_chk.d_idx, kpi_chk.kv_mode, kpi_chk.kv_auto);
            const uint64_t kv_ring_l = (kv_k_r + kv_v_r + kv_i_f) * static_cast<uint64_t>(kpi_chk.n_seq_max);
            const uint64_t saved_l   = full_kv_l > kv_ring_l ? (full_kv_l - kv_ring_l) : 0ull;
            const auto     pf_ring   = nc::detail::preflight_kv_placement(kpi_chk, kv_ring_l, saved_l);
            check(pf_ring.fits && pf_ring.mixed_active &&
                      pf_ring.uncapped_free_exp == vram_exp_rem[0] + vram_exp_rem[1],
                  (tag + ": preflight uncapped_free_exp matches downstream vram_exp_rem to the byte").c_str());

            const uint64_t planned_lead_b =
                static_cast<uint64_t>(mp.plan.layer_lead_exp[0]) * mc_ring.layer_pair_bytes[0] +
                static_cast<uint64_t>(mp.plan.layer_lead_exp[1]) * mc_ring.layer_pair_bytes[1];
            const uint64_t planned_help_b =
                static_cast<uint64_t>(mp.plan.layer_helper_exp[0]) * mc_ring.layer_pair_bytes[0] +
                static_cast<uint64_t>(mp.plan.layer_helper_exp[1]) * mc_ring.layer_pair_bytes[1];
            check(mp.plan.layer_lead_exp[0] == exp_lead0 &&
                      mp.plan.layer_helper_exp[0] == exp_l0_help &&
                      mp.plan.layer_helper_exp[1] == exp_l1_help &&
                      planned_help_b == exp_help_bytes,
                  (tag + ": planned lead/helper expert counts and bytes match").c_str());
            check(pf_ring.usable_exp_pool == planned_lead_b + planned_help_b,
                  (tag + ": preflight usable_exp_pool matches planned lead + helper bytes").c_str());

            // Simulate downstream upload loop under BOTH ordinary vram_exp_rem quota and planned helper quota:
            // both must produce exact 0 excess over planned_help_b and preserve helper_ws_margin + extra_ws.
            for (int mode = 0; mode < 2; ++mode) {
                std::vector<uint64_t> vram_rem = vram_exp_rem;
                std::vector<uint32_t> layer_vram_q(mc_ring.n_layer, mc_ring.n_exp);
                for (uint32_t il = 0; il < mc_ring.n_layer; ++il) {
                    const size_t d = static_cast<size_t>(layer_dev[il]);
                    if (mode == 1 && static_cast<int>(d) == helper_di) {
                        layer_vram_q[il] = mp.plan.layer_helper_exp[il];
                    } else if (vram_exp_rem[d] < dev_exp_total[d] && dev_exp_total[d] > 0) {
                        const uint64_t share_b = nc::mul_div_u64(vram_exp_rem[d], mc_ring.layer_exp_bytes[il], dev_exp_total[d]);
                        layer_vram_q[il] = static_cast<uint32_t>(std::min<uint64_t>(mc_ring.n_exp, share_b / mc_ring.layer_pair_bytes[il]));
                    }
                }
                uint64_t uploaded_help_b = 0;
                uint32_t up_l0_help = 0, up_l1_help = 0;
                for (uint32_t il = 0; il < mc_ring.n_layer; ++il) {
                    const int      di     = layer_dev[il];
                    const uint64_t pair_b = mc_ring.layer_pair_bytes[il];
                    if (di != helper_di) {
                        uint32_t n_vram = static_cast<uint32_t>(
                            std::min<uint64_t>(mp.plan.layer_lead_exp[il], vram_rem[static_cast<size_t>(di)] / pair_b));
                        uint32_t n_help = static_cast<uint32_t>(std::min<uint64_t>(
                            mp.plan.layer_helper_exp[il],
                            std::min<uint64_t>(mc_ring.n_exp - n_vram, vram_rem[static_cast<size_t>(helper_di)] / pair_b)));
                        vram_rem[static_cast<size_t>(di)]        -= static_cast<uint64_t>(n_vram) * pair_b;
                        vram_rem[static_cast<size_t>(helper_di)] -= static_cast<uint64_t>(n_help) * pair_b;
                        uploaded_help_b += static_cast<uint64_t>(n_help) * pair_b;
                        if (il == 0) { up_l0_help = n_help; }
                    } else {
                        const uint32_t max_fit = static_cast<uint32_t>(
                            std::min<uint64_t>(mc_ring.n_exp, vram_rem[static_cast<size_t>(di)] / pair_b));
                        const uint32_t n_vram = std::min(max_fit, layer_vram_q[il]);
                        vram_rem[static_cast<size_t>(di)] -= static_cast<uint64_t>(n_vram) * pair_b;
                        uploaded_help_b += static_cast<uint64_t>(n_vram) * pair_b;
                        if (il == 1) { up_l1_help = n_vram; }
                    }
                }
                const uint64_t excess_b = uploaded_help_b > planned_help_b ? (uploaded_help_b - planned_help_b) : 0ull;
                check(up_l0_help == exp_l0_help && up_l1_help == exp_l1_help &&
                          uploaded_help_b == planned_help_b && excess_b == 0,
                      (tag + (mode == 0 ? " [avail-quota]" : " [plan-quota]") +
                       ": uploaded helper bytes match planned (0 excess)").c_str());
                const uint64_t helper_used_b = mc_ring.layer_mand_cost[1] + uploaded_help_b;
                check(budgets[static_cast<size_t>(helper_di)] - helper_used_b >= helper_ws_margin + exp_extra_ws,
                      (tag + (mode == 0 ? " [avail-quota]" : " [plan-quota]") +
                       ": helper preserves full helper_ws_margin + extra_ws reserve").c_str());
            }
        };

        // Fixture 1: 1,984 / 1,472 MiB, 32,768 rows, extra_ws = 32 MiB -> 96 MiB planned == 96 MiB upload (0 excess).
        verify_downstream_helper_quota(
            ovr1_devs, mc_32k, hip_ovr, 32768, 32 * MiB, 4, 3, 3, 96 * MiB,
            "downstream helper quota 1984/1472 32K (32 MiB reserve)");

        // Fixture 2: 1,904 / 1,425 MiB, 16,384 rows, extra_ws = 32 MiB -> 64 MiB planned == 64 MiB upload (0 excess).
        verify_downstream_helper_quota(
            ovr2_devs, mc_16k, hip_ovr, 16384, 32 * MiB, 0, 2, 2, 64 * MiB,
            "downstream helper quota 1904/1425 16K (32 MiB reserve)");

        // Control: 1,984 / 1,472 MiB, 32,768 rows, 256 KiB/tok -> extra_ws = 48 MiB -> 80 MiB planned == 80 MiB upload (0 excess).
        nc::mixed_batch_margin_config hip_ovr_256k = hip_ovr;
        hip_ovr_256k.per_tok_bytes                 = 256ull << 10;  // 64 * 256 KiB + 32 MiB = 48 MiB
        check(nc::mixed_batch_extra_ws_bytes(hip_ovr_256k, 128) == 48 * MiB,
              "HIP batch helper 256 KiB/tok control: (128 - 64) * 256 KiB + 32 MiB == 48 MiB");
        verify_downstream_helper_quota(
            ovr1_devs, mc_32k, hip_ovr_256k, 32768, 48 * MiB, 3, 2, 3, 80 * MiB,
            "downstream helper quota 1984/1472 32K (256 KiB/tok, 48 MiB reserve)");
    }
}

void test_remote_helper_excludes_local_mixed_helper_above_32k() {
    // HIP APU + discrete GPU topology when a remote CUDA helper is requested.
    // Preflight and runtime planners must apply the exact same local-helper exclusion policy so
    // an APU+dGPU host with a remote partner does not preflight a local mixed pair or suppress
    // CPU-offload KV streaming above 32K.
    std::vector<nc::mixed_device_desc> devs(2);
    devs[0].runtime_id       = 0;
    devs[0].integrated       = false;
    devs[0].bw_score         = 960;
    devs[0].free_bytes       = 24 * GiB;
    devs[0].total_bytes      = 24 * GiB;
    devs[0].effective_budget = 24 * GiB;
    devs[0].name             = "Discrete HIP GPU (24 GiB)";

    devs[1].runtime_id       = 1;
    devs[1].integrated       = true;
    devs[1].bw_score         = 256;
    devs[1].free_bytes       = 16 * GiB;
    devs[1].total_bytes      = 16 * GiB;
    devs[1].effective_budget = 12 * GiB;
    devs[1].name             = "Integrated HIP APU (12 GiB)";

    auto make_kpi = [&](int kv_req, bool remote_helper_req) {
        nc::kv_stream_plan_input kpi;
        kpi.kv_stream_req           = kv_req;
        kpi.n_ctx                   = 524288;  // 512K (> 32K)
        kpi.n_seq_max               = 1;
        kpi.n_sparse_trunk          = 8;
        kpi.mtp                     = true;
        kpi.kv_mode                 = 1;  // F16 (~5.6 GiB full KV -> ~5.25 GiB saved vs 32K ring)
        kpi.kv_auto                 = false;
        kpi.d_k                     = 256;
        kpi.d_v                     = 256;
        kpi.d_idx                   = 128;
        kpi.n_exp                   = 64;
        kpi.global_bytes            = 1 * GiB;
        kpi.ws_margin_0             = 1 * GiB;
        kpi.ws_margin_n             = 1 * GiB;
        kpi.helper_ws_margin        = 1 * GiB;
        kpi.mtp_mand_bytes          = 512 * MiB;
        kpi.mtp_exp_bytes           = 2 * GiB;
        kpi.mtp_pair_bytes          = kpi.mtp_exp_bytes / kpi.n_exp;
        kpi.host_kv_cap             = 64 * GiB;
        kpi.layer_is_sparse.assign(16, 0u);
        kpi.layer_mand_base.assign(16, 800 * MiB);
        kpi.layer_exp_bytes.assign(16, 2 * GiB);
        kpi.layer_pair_bytes.assign(16, (2 * GiB) / kpi.n_exp);
        for (size_t il = 0; il < 8; ++il) {
            kpi.layer_is_sparse[il * 2] = 1u;
        }
        kpi.total_exp_bytes = 16ull * (2 * GiB) + kpi.mtp_exp_bytes;
        const uint64_t kv_l = nc::kv_stream_full_layer_bytes(kpi);
        const uint64_t gpu0_fixed = kpi.global_bytes + kpi.ws_margin_0 + kpi.mtp_mand_bytes + kv_l;
        kpi.remote_helper_requested = remote_helper_req;

        nc::mixed_plan_options mopt;
        mopt.policy = nc::helper_policy::auto_mode;
        const nc::mixed_plan_options eff_mopt =
            nc::effective_local_mixed_plan_options(mopt, remote_helper_req);
        nc::populate_kv_stream_device_layout(
            kpi, devs, eff_mopt, gpu0_fixed, kpi.ws_margin_n, kpi.helper_ws_margin, nullptr);
        return kpi;
    };

    // Without remote helper: local mixed pair activates (has_mixed_pair == true) and suppresses CPU-offload auto streaming.
    const nc::kv_stream_plan_input kpi_local = make_kpi(-1, false);
    check(kpi_local.has_mixed_pair, "APU+dGPU without remote helper activates local mixed pair in preflight");
    const nc::kv_stream_plan_result res_local = nc::plan_kv_streaming(kpi_local);
    check(!res_local.enable, "APU+dGPU with active local mixed pair keeps KV resident");

    // With remote helper requested: local mixed pair MUST be excluded in both preflight and runtime!
    const nc::kv_stream_plan_input kpi_remote_auto = make_kpi(-1, true);
    const nc::kv_stream_plan_input kpi_remote_off  = make_kpi(0, true);
    check(!kpi_remote_auto.has_mixed_pair,
          "APU+dGPU with remote helper excludes local mixed pair in KV preflight");
    check(!kpi_remote_off.has_mixed_pair,
          "APU+dGPU with remote helper and streaming off also excludes local mixed pair");
    const nc::kv_stream_plan_result res_auto = nc::plan_kv_streaming(kpi_remote_auto);
    const nc::kv_stream_plan_result res_off  = nc::plan_kv_streaming(kpi_remote_off);
    check(res_auto.enable,
          "APU+dGPU with remote helper above 32K allows auto KV streaming instead of suppressing via local mixed pair");
    check(!res_off.enable,
          "APU+dGPU with remote helper honors explicit --kv-streaming off above 32K");
}

void test_packed_trunk_and_q8_mtp() {
    constexpr uint64_t rows = 32768, slots = 2, ring = 384, resident = 384;
    constexpr uint64_t packed = 24 + 32 * (3 + 6);
    constexpr uint64_t index = 136, q8 = 544;
    auto in = make_nc_case(rows, slots, true, 2, false, GiB, GiB, 0, 0, 0, 0, 0, 0, GiB);
    in.kv_cfg = {"kvarn", 3, 6, 128, 16};
    in.ring_rows = in.kv_cfg.ring_rows(rows);
    in.kv_resident_req = 257;
    in.total_mand_est = slots * 8 * ((packed + index) * rows + ring * 1024);
    in.gpu0_fixed = slots * (q8 + index) * rows;
    check(nc::kv_stream_full_layer_bytes(in) * 8 == in.total_mand_est, "trunk includes FP16 ring");
    check(!nc::plan_kv_streaming(in).enable, "packed resident placement fits");

    // At this exact budget only the packed trunk and Q8 MTP fit, including all device indices.
    const auto savings = slots * (8 * packed + q8) * (rows - resident);
    in.sum_budgets = in.gpu0_budget = in.total_mand_est + in.gpu0_fixed - savings;
    in.host_kv_cap = slots * (8 * packed + q8) * rows;
    const auto r = nc::plan_kv_streaming(in);
    check(r.enable && !r.idx_host && r.resident_rows == resident, "auto-fit rounds packed window to groups");
    check(r.ram_bytes == in.host_kv_cap && r.saved_vram_bytes == savings, "host backing excludes FP16 ring");
    --in.host_kv_cap;
    check(!nc::plan_kv_streaming(in).enable, "respect host cap with Q8 MTP backing");
    in.kv_stream_req = 1;
    --in.sum_budgets;
    const auto h = nc::plan_kv_streaming(in);
    check(h.enable && h.idx_host && h.ram_bytes == slots * (8 * packed + q8 + 9 * index) * rows,
          "host index storage counted once per layer and slot");
}

}  // namespace

void test_force_idx_host_explicit_on() {
    // MAYA_NC_KV_IDX_HOST=1 (force_idx_host): an explicit --kv-streaming on keeps the indexer cache in host RAM
    // even where the planner would leave it in VRAM; without it the placement is unchanged.
    auto in = make_nc_case(/*n_ctx=*/524288, /*n_seq_max=*/1, /*mtp=*/false, /*kv_mode=*/1, /*kv_auto=*/false,
                           /*gpu0_budget=*/22500 * MiB, /*sum_budgets=*/45000 * MiB, /*sum_other_ws=*/300 * MiB,
                           /*global_plus_ws0=*/2800 * MiB, /*mtp_mand_w=*/0, /*trunk_mand_w=*/9 * GiB,
                           /*trunk_exp_w=*/30 * GiB, /*mtp_exp_w=*/0, /*host_kv_cap=*/48 * GiB);
    in.kv_stream_req   = 1;
    in.kv_resident_req = 8192;
    const auto base = nc::plan_kv_streaming(in);
    check(base.enable && !base.idx_host, "explicit on, KV fits beside the weights: indexer stays in VRAM");
    in.force_idx_host = true;
    const auto forced = nc::plan_kv_streaming(in);
    check(forced.enable && forced.idx_host && forced.resident_rows == 8192, "force_idx_host: indexer cache in host RAM");
    check(forced.ram_bytes > base.ram_bytes, "force_idx_host: the indexer cache is counted in host RAM");
}

int main() {
    test_packed_trunk_and_q8_mtp();
    test_2x12gb_maya_l_128k_keeps_kv_resident();
    test_2x12gb_maya_m_128k_keeps_kv_resident();
    test_2x12gb_maya_l_256k_keeps_kv_resident();
    test_tight_vram_must_stream_auto_fit();
    test_meaningful_expert_gain_auto_offload_and_hint();
    test_2x24gb_single_slot_512k_keeps_kv_resident();
    test_explicit_on_and_off_overrides();
    test_edge_cases_uma_mixed_dense_ram_cap();
    test_skewed_2card_fixed_split_and_host_cap_boundary();
    test_whole_layer_rounding_auto_split_and_host_boundary();
    test_expert_cache_caps_zero_saturated_and_partial();
    test_integer_overflow_bounds();
    test_mixed_gpu_explicit_split_helper_off_and_lead_ordering();
    test_remote_helper_excludes_local_mixed_helper_above_32k();
    test_force_idx_host_explicit_on();

    if (g_fail != 0) {
        std::fprintf(stderr, "nc_test_kv_stream_plan: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_kv_stream_plan: PASS (all KV streaming planner layouts verified)\n");
    return 0;
}
