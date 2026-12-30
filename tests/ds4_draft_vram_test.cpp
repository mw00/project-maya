// tests/ds4_draft_vram_test.cpp - regression tests for DS4 MTP / prompt-lookup VRAM budgeting, TP exact-byte
// trimming (EXL3 uneven split128 + TP=4 + MTP), and vram-late interaction (#1912). CPU-only, no GPU needed.
#include "../src/core/vram_late.hpp"
#include "../src/ds4/ds4_draft_vram.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "ds4_draft_vram_test: FAIL: %s\n", msg);
        ++g_fail;
    }
}

maya::ds4::DraftVramInput ds4_tp4_base(bool is_exl3) {
    maya::ds4::DraftVramInput in;
    in.is_head_dev = true;
    in.in_head_group = true;
    in.has_mtp_block = true;
    in.head_nm = 4;
    in.trunk_layers_on_dev = 40;
    in.kv_src_layers_on_dev = 6;
    in.max_kv_ratio = 16;
    in.vocab = 129280;
    in.dim = 4096;
    in.hd = 512;
    in.win = 1024;
    in.d_rank = 256;
    in.k_win = 16;
    in.win_row_bytes = 528;
    in.mk_embed_bytes = (size_t) in.vocab * (size_t) in.d_rank * 2u;   // BF16 (~66.2 MB)
    in.mk_head_bytes = (size_t) in.vocab * (size_t) in.d_rank * 2u;    // F16  (~66.2 MB)
    in.main_proj_bytes = 24u << 20;
    in.is_exl3 = is_exl3;
    return in;
}

void test_disabled_zero_budget() {
    using namespace maya::ds4;
    // Built-in MTP off (--dspark none) and prompt lookup off (--suffix-draft=0): 0 bytes everywhere.
    for (bool exl3 : {true, false}) {
        DraftVramInput in = ds4_tp4_base(exl3);
        in.n_mtp = 0;
        in.lookup = false;
        check(mtp_preload_head_bytes(in) == 0, "head bytes must be 0 when MTP is off");
        check(mtp_preload_proj_bytes(in) == 0, "proj bytes must be 0 when MTP is off");
        check(draft_runtime_scratch_bytes(in) == 0, "runtime scratch must be 0 when MTP and suffix-draft are off");
    }
}

void test_mtp_enabled_exl3_vs_gguf_and_non_head_members() {
    using namespace maya::ds4;
    DraftVramInput exl3 = ds4_tp4_base(true);
    exl3.n_mtp = 3;
    exl3.lookup = true;
    const size_t head_exl3 = mtp_preload_head_bytes(exl3);
    const size_t proj_exl3 = mtp_preload_proj_bytes(exl3);
    const size_t scr_exl3 = draft_runtime_scratch_bytes(exl3);

    // Pre-load head includes mk_embed (~66 MB) + mk_head (~66 MB) + TP share (~16.5 MB) + conf/norm (> 140 MiB).
    check(head_exl3 > (140u << 20) && head_exl3 < (160u << 20), "CUDA0 MTP head bytes in expected 140..160 MiB range");
    check(proj_exl3 > (24u << 20), "main_proj + main_norm accounted on block device");
    // Post-plan runtime scratch on CUDA0 for EXL3 MTP: snap1 (~21 MiB) + sampler (~2 MiB) + 96 MiB -> 128 MiB.
    check(scr_exl3 == (128u << 20), "CUDA0 EXL3 MTP runtime scratch rounds to 128 MiB");

    // Lookup=false with n_mtp=3 still keeps the same MTP runtime scratch (no double-counting when lookup is also on).
    DraftVramInput exl3_no_lookup = exl3;
    exl3_no_lookup.lookup = false;
    check(draft_runtime_scratch_bytes(exl3_no_lookup) == scr_exl3,
          "MTP + lookup does not double-count verify runtime scratch");

    // GGUF / non-EXL3 path uses the non-EXL3 headroom (64 MiB + ~23 MiB -> 96 MiB) and exact same pre-load head bytes.
    DraftVramInput gguf = ds4_tp4_base(false);
    gguf.n_mtp = 3;
    gguf.lookup = false;
    check(mtp_preload_head_bytes(gguf) == head_exl3, "GGUF MTP head bytes match tensor sizes");
    check(draft_runtime_scratch_bytes(gguf) == (96u << 20), "CUDA0 GGUF MTP runtime scratch rounds to 96 MiB");

    // Non-head member in TP=4 holding a spread MTP block: gets TP markov share + main_proj + non-head MTP scratch.
    DraftVramInput mate_with_block = exl3;
    mate_with_block.is_head_dev = false;
    mate_with_block.has_mtp_block = true;
    mate_with_block.trunk_layers_on_dev = 0;
    mate_with_block.kv_src_layers_on_dev = 0;
    const size_t mate_head = mtp_preload_head_bytes(mate_with_block);
    check(mate_head > (15u << 20) && mate_head < (18u << 20), "non-head TP4 mate gets ~16.5 MB markov share");
    check(mtp_preload_proj_bytes(mate_with_block) == proj_exl3, "spread MTP mate gets main_proj");
    check(draft_runtime_scratch_bytes(mate_with_block) == (64u << 20), "spread EXL3 MTP mate gets 64 MiB scratch");

    // Non-head member holding no MTP blocks: 0 runtime scratch and 0 proj bytes.
    DraftVramInput mate_plain = mate_with_block;
    mate_plain.has_mtp_block = false;
    check(mtp_preload_proj_bytes(mate_plain) == 0, "mate without MTP block has 0 main_proj bytes");
    check(draft_runtime_scratch_bytes(mate_plain) == 0, "mate without MTP block has 0 runtime scratch");
}

void test_lookup_only_vs_suffix_draft_zero() {
    using namespace maya::ds4;
    DraftVramInput on = ds4_tp4_base(true);
    on.n_mtp = 0;
    on.lookup = true;
    check(mtp_preload_head_bytes(on) == 0, "lookup-only has 0 MTP head bytes");
    check(mtp_preload_proj_bytes(on) == 0, "lookup-only has 0 MTP proj bytes");
    // snap1 (~21 MiB) + sampler (~2 MiB) + 32 MiB -> 64 MiB on CUDA0.
    check(draft_runtime_scratch_bytes(on) == (64u << 20), "lookup-only reserves 64 MiB verify scratch on CUDA0");

    DraftVramInput off = on;
    off.lookup = false;
    check(draft_runtime_scratch_bytes(off) == 0, "--suffix-draft=0 with no MTP reserves 0 bytes");
}

void test_exl3_tp4_uneven_split128_and_mtp_trim_to_fit() {
    using namespace maya::ds4;
    // DeepSeek-V4.1-Flash EXL3 2.5bpw on TP=4: moe_intermediate_size=2304 (18 blocks of 128, 18 % 4 = 2).
    // Two members per layer get 640 cols (~3.85 MB/slot) and two get 512 cols (~3.08 MB/slot), mean ~3.465 MB/slot.
    // With a skewed profile, CUDA0 receives more slots in layers where it holds 640 cols, overshooting own[0] by
    // ~63 MB while the mean budget looked exact. Also include 1 MTP block on CUDA0 (128 whole experts @ 13.86 MB).
    constexpr int kLayers = 40;
    constexpr double kWide = 3.85e6;
    constexpr double kNarrow = 3.08e6;
    constexpr double kMean = 0.5 * (kWide + kNarrow);
    constexpr double kMtpBlob = 13.86e6;

    std::vector<TpTrimLayer> layers;
    layers.reserve((size_t) kLayers + 1);
    double trunk_mean_bytes = 0.0;
    for (int il = 0; il < kLayers; ++il) {
        TpTrimLayer l;
        l.split = true;
        // Skew profile: layers where member 0 is wide get 180 slots; layers where member 0 is narrow get 100 slots.
        const int r0 = (0 - (il % 4) + 4) % 4;
        const bool m0_wide = r0 < 2;
        l.n_vram = m0_wide ? 180 : 100;
        l.member_bytes.resize(4);
        for (int m = 0; m < 4; ++m) {
            const int rm = (m - (il % 4) + 4) % 4;
            l.member_bytes[(size_t) m] = rm < 2 ? kWide : kNarrow;
        }
        trunk_mean_bytes += kMean * (double) l.n_vram;
        layers.push_back(std::move(l));
    }
    // Built-in MTP block placed whole on CUDA0 (member 0).
    TpTrimLayer mtp;
    mtp.split = false;
    mtp.n_vram = 128;
    mtp.member_bytes = {kMtpBlob, 0.0, 0.0, 0.0};
    layers.push_back(mtp);

    // CUDA0's room equals exact mean trunk bytes + MTP bytes (what mean-budget placement leaves for CUDA0).
    const double cuda0_own = trunk_mean_bytes + kMtpBlob * 128.0;
    const std::vector<double> own = {cuda0_own, cuda0_own + 2.0e9, cuda0_own + 2.0e9, cuda0_own + 2.0e9};

    // Confirm CUDA0 overshoots own[0] before trimming.
    double pre_m0 = 0.0;
    for (const TpTrimLayer& l : layers) pre_m0 += l.member_bytes[0] * (double) l.n_vram;
    check(pre_m0 > own[0] + 50e6, "skewed EXL3 TP=4 profile overshoots CUDA0 own room before trim");

    std::vector<int> trimmed;
    int fail_m = -1;
    check(trim_tp_member_slots(layers, own, &trimmed, &fail_m), "trim_tp_member_slots succeeds on EXL3 TP=4 + MTP");
    check(fail_m == -1, "no member fails");
    check(trimmed[0] > 0, "CUDA0 trimmed overshooting trunk slots");
    check(layers.back().n_vram == 128, "MTP experts preserved while trunk slots can be trimmed");

    for (size_t m = 0; m < 4; ++m) {
        double used = 0.0;
        for (const TpTrimLayer& l : layers) used += l.member_bytes[m] * (double) l.n_vram;
        check(used <= own[m] + 1e-6, "every TP=4 member strictly fits inside its own VRAM room after trim");
    }

    // When own[0] is tighter than MTP alone and trunk has 0 slots, trim falls back to trimming MTP slots last.
    std::vector<TpTrimLayer> mtp_only = {mtp};
    const std::vector<double> tight = {kMtpBlob * 50.5, 1e9, 1e9, 1e9};
    check(trim_tp_member_slots(mtp_only, tight, &trimmed, &fail_m), "trim can trim MTP when no trunk slots remain");
    check(mtp_only[0].n_vram == 50, "MTP trimmed to 50 slots to fit tight own[0]");
}

void test_vram_late_interaction_no_double_count_and_no_oscillation() {
    using namespace maya::ds4;
    using namespace maya::vramlate;
    constexpr size_t kMiB = (size_t) 1u << 20;
    const size_t tot = 24576u * kMiB;
    const size_t res = 380u * kMiB;
    const size_t draft_res = 128u * kMiB;
    const size_t startup_take = 300u * kMiB;
    const size_t request_take = 110u * kMiB;

    // Start 1: late=0, plan keeps res + draft_res = 508 MiB. Startup takes 300 MiB -> fr = 208 MiB.
    Gpu g1{0, 0, ~(size_t) 0};
    const size_t target_load = draft_late_target_bytes(res, draft_res, true);
    check(target_load == res + draft_res, "loaded target includes draft_reserve");
    const Step s1 = maya::vramlate::check(g1, (res + draft_res) - startup_take, tot, target_load, true);
    check(s1.moved && s1.short_, "Start 1 detects startup late shortfall and asks for restart");
    check(s1.want == (int64_t) (320u * kMiB), "Start 1 measures only startup late (320 MiB), not double-counting draft_res");

    // Start 2: late=320 MiB, plan keeps 380 + 320 + 128 = 828 MiB. Startup takes 300 MiB -> fr = 528 MiB.
    Gpu g2{320u * kMiB, 320u * kMiB, ~(size_t) 0};
    const Step s2 = maya::vramlate::check(g2, (res + 320u * kMiB + draft_res) - startup_take, tot, target_load, true);
    check(!s2.moved && !s2.short_, "Start 2 converges cleanly at loaded with no shortfall and no shrink");

    // Short request takes only 20 MiB -> fr = 508 MiB. Between requests target=res, shrink disallowed while draft_res>0.
    const size_t target_req = draft_late_target_bytes(res, draft_res, false);
    check(target_req == res, "between-request target is reserve_b");
    check(!draft_late_allow_shrink(draft_res, false), "between-request check does not shrink startup late");
    Gpu g2_short = g2;
    const Step s_short = maya::vramlate::check(g2_short, 508u * kMiB, tot, target_req, true);
    const size_t kept_after_short =
        (s_short.moved && (draft_late_allow_shrink(draft_res, false) || s_short.want >= (int64_t) g2.kept))
            ? (size_t) s_short.want
            : g2.kept;
    check(kept_after_short == 320u * kMiB, "short request does not shrink vram-late below startup's 320 MiB");

    // Long 198K request + MTP draft takes 110 MiB (< 128 MiB draft_res) -> fr = 418 MiB >= 380 MiB reserve!
    Gpu g2_long = g2;
    const size_t fr_long = (res + 320u * kMiB + draft_res) - startup_take - request_take;
    check(fr_long >= res, "reserve stays intact after 198K prefill + MTP drafting");
    const Step s_long = maya::vramlate::check(g2_long, fr_long, tot, target_req, true);
    const size_t kept_after_long =
        (s_long.moved && (draft_late_allow_shrink(draft_res, false) || s_long.want >= (int64_t) g2.kept))
            ? (size_t) s_long.want
            : g2.kept;
    check(kept_after_long == 320u * kMiB, "vram-late stays stable at 320 MiB when draft_res covers runtime spike");

    // Drafting disabled (draft_res == 0): exact original shrink behavior preserved.
    check(draft_late_target_bytes(res, 0, true) == res, "draft_res=0 loaded target equals reserve");
    check(draft_late_allow_shrink(0, false), "draft_res=0 preserves original shrink behavior");
}

void test_multi_mark_checkpoint_snapshots_per_owner_and_no_double_charge() {
    using namespace maya::ds4;
    // Pipeline/multi-lead fixture: 40 trunk layers split across head (dev 0: 20 layers, 3 kv_src)
    // and non-head lead (dev 1: 20 layers, 3 kv_src), win=1024, win_row_bytes=528, hd=512, ratio=16.
    std::vector<SnapLayerSpec> layers;
    layers.reserve(40);
    for (int il = 0; il < 40; ++il) {
        const int owner = il < 20 ? 0 : 1;
        const int ratio = (il % 6 == 0) ? 16 : 0;
        layers.push_back(SnapLayerSpec{owner, ratio, /*allocated_slots=*/0});
    }

    // Single position vs 8 positions across both head and non-head owners (works outside drafting too).
    const auto add1 = checkpoint_snap_additional_bytes(layers, 2, /*live_positions=*/1, 1024, 528, 512);
    const auto add8 = checkpoint_snap_additional_bytes(layers, 2, /*live_positions=*/8, 1024, 528, 512);
    check(add1[0] > (10u << 20) && add1[1] > (10u << 20), "both head and non-head leads account for 1 snapshot");
    check(add8[0] == 8u * add1[0] && add8[1] == 8u * add1[1],
          "8 live positions scale snapshot bytes linearly on both head and non-head leads");
    // Total across 40 layers for 8 positions exceeds 165 MiB (> 128 MiB EXL3 single-mark scratch).
    check(add8[0] + add8[1] > (165u << 20), "8-position total snapshot requirement exceeds 165 MiB");

    // Room check rejects 8 marks when non-head lead (dev 1) is tight, even if head (dev 0) has ample room.
    const size_t keep = 380u << 20;
    const std::vector<size_t> dev_keep = {keep, keep};
    const std::vector<size_t> dev_free_tight_nonhead = {keep + add8[0] + (64u << 20), keep + add8[1] - 1u};
    check(!checkpoint_snap_fits_room(layers, dev_free_tight_nonhead, dev_keep, 8, 1024, 528, 512),
          "8 marks rejected when non-head lead lacks measured free room above reserve");
    const std::vector<size_t> dev_free_exact = {keep + add8[0], keep + add8[1]};
    check(checkpoint_snap_fits_room(layers, dev_free_exact, dev_keep, 8, 1024, 528, 512),
          "8 marks allowed when both head and non-head leads fit exactly above reserve");

    // Existing snapshots are NEVER double-charged: if 5 slots are already allocated on every layer,
    // requesting 5 live positions needs 0 additional bytes (fits even with 0 headroom!), and
    // requesting 8 live positions needs only 3 additional slots.
    for (SnapLayerSpec& ls : layers) ls.allocated_slots = 5;
    const auto add5_existing = checkpoint_snap_additional_bytes(layers, 2, 5, 1024, 528, 512);
    check(add5_existing[0] == 0 && add5_existing[1] == 0, "existing 5 snapshots are not charged again");
    const std::vector<size_t> dev_free_zero_extra = {keep, keep};
    check(checkpoint_snap_fits_room(layers, dev_free_zero_extra, dev_keep, 5, 1024, 528, 512),
          "reusing 5 existing snapshots requires 0 additional free room");

    const auto add8_delta = checkpoint_snap_additional_bytes(layers, 2, 8, 1024, 528, 512);
    check(add8_delta[0] == 3u * add1[0] && add8_delta[1] == 3u * add1[1],
          "growing from 5 to 8 snapshots charges only the 3 new slots on each owner");

    // DraftVramInput scales multi-mark scratch on non-head leads that own trunk layers and avoids double-charge.
    DraftVramInput nonhead = ds4_tp4_base(true);
    nonhead.n_mtp = 3;
    nonhead.is_head_dev = false;
    nonhead.has_mtp_block = false;
    nonhead.trunk_layers_on_dev = 20;
    nonhead.kv_src_layers_on_dev = 3;
    nonhead.snap_positions = 4;
    nonhead.allocated_snap_slots = 0;
    const size_t nh4 = draft_runtime_scratch_bytes(nonhead);
    check(nh4 >= (32u << 20), "non-head trunk owner reserves snapshot scratch for 4 marks");
    nonhead.allocated_snap_slots = 4;
    check(draft_runtime_scratch_bytes(nonhead) == 0,
          "non-head trunk owner charges 0 once all 4 snapshot slots are already allocated");
}

void test_checkpoint_snap_protects_non_snapshot_draft_allowance_and_effective_free() {
    using namespace maya::ds4;
    constexpr size_t kMiB = (size_t) 1u << 20;

    // EXL3 fixture: 40 trunk layers on one owner (dev 0), 6 compressor layers at ratio 16,
    // win=1024, win_row_bytes=528, hd=512, 512 MiB ordinary reserve, 640 MiB effective free.
    DraftVramInput in = ds4_tp4_base(true);
    in.n_mtp = 3;
    in.is_head_dev = true;
    in.in_head_group = true;
    in.has_mtp_block = true;
    in.trunk_layers_on_dev = 40;
    in.kv_src_layers_on_dev = 6;
    in.max_kv_ratio = 16;
    in.win = 1024;
    in.win_row_bytes = 528;
    in.hd = 512;
    in.snap_positions = 1;
    in.allocated_snap_slots = 0;
    const size_t draft_est = draft_runtime_scratch_bytes(in);
    check(draft_est == 128u * kMiB, "EXL3 40-layer single-owner draft estimate is 128 MiB");

    std::vector<SnapLayerSpec> layers;
    layers.reserve(40);
    for (int il = 0; il < 40; ++il) {
        layers.push_back(SnapLayerSpec{/*owner_dev=*/0, /*kv_ratio=*/il < 6 ? 16 : 0, /*allocated_slots=*/0});
    }

    const auto add1 = checkpoint_snap_additional_bytes(layers, 1, 1, 1024, 528, 512);
    const auto add5 = checkpoint_snap_additional_bytes(layers, 1, 5, 1024, 528, 512);
    check(add1[0] == 21u * kMiB, "1 checkpoint position across 40 layers + 6 ratio-16 compressors costs 21 MiB");
    check(add5[0] == 105u * kMiB, "5 checkpoint positions cost 105 MiB");

    const size_t res_b = 512u * kMiB;
    const std::vector<size_t> dev_reserve = {res_b};
    const std::vector<size_t> dev_draft = {draft_est};
    const std::vector<size_t> dev_keep =
        checkpoint_snap_keep_bytes(layers, dev_reserve, dev_draft, 1024, 528, 512);
    // Protected floor = 512 MiB reserve + (128 - 21) MiB = 619 MiB (protects >= 96 MiB workspace + sampler buffers).
    check(dev_keep[0] == 619u * kMiB, "keep protects reserve + outstanding non-snapshot drafting allowance (619 MiB)");

    // With 640 MiB effective free (512 reserve + 128 draft_reserve):
    // - 1 mark (21 MiB) fits because the first budgeted snapshot is credited once.
    // - 5 marks (105 MiB) are REJECTED because they would leave only 23 MiB above reserve (< 96 MiB workspace).
    check(checkpoint_snap_fits_room(layers, {640u * kMiB}, dev_keep, 1, 1024, 528, 512),
          "640 MiB effective free accepts 1 budgeted snapshot (credited once)");
    check(!checkpoint_snap_fits_room(layers, {640u * kMiB}, dev_keep, 5, 1024, 528, 512),
          "640 MiB effective free rejects 5 marks (105 MiB) to protect 96 MiB workspace + sampler allowance");

    // Room for the 5 marks alone above reserve (512 + 105 = 617 MiB) is also REJECTED while drafting needs 107 MiB.
    check(!checkpoint_snap_fits_room(layers, {617u * kMiB}, dev_keep, 5, 1024, 528, 512),
          "room for 5 marks alone above reserve is rejected when non-snapshot drafting allowance is outstanding");

    // With room for reserve + non-snapshot allowance + all 5 marks (619 + 105 = 724 MiB), 5 marks PASS.
    check(checkpoint_snap_fits_room(layers, {724u * kMiB}, dev_keep, 5, 1024, 528, 512),
          "724 MiB effective free accepts 5 marks while keeping reserve + non-snapshot drafting allowance intact");

    // After the 1st snapshot (21 MiB) is allocated, effective free drops from 640 MiB to 619 MiB:
    // - Reusing 1 mark requires 0 additional bytes -> PASS.
    // - Requesting 2 marks requires 21 MiB -> REJECTED (first budgeted snapshot is NOT double-credited!).
    // - With 640 MiB effective free (+21 MiB extra), 2 marks PASS and 3 marks REJECT.
    for (SnapLayerSpec& ls : layers) ls.allocated_slots = 1;
    check(checkpoint_snap_fits_room(layers, {619u * kMiB}, dev_keep, 1, 1024, 528, 512),
          "reusing already-allocated 1st snapshot succeeds at 619 MiB effective free");
    check(!checkpoint_snap_fits_room(layers, {619u * kMiB}, dev_keep, 2, 1024, 528, 512),
          "2nd snapshot rejected at 619 MiB effective free (first budgeted snapshot not double-credited)");
    check(checkpoint_snap_fits_room(layers, {640u * kMiB}, dev_keep, 2, 1024, 528, 512),
          "2nd snapshot accepted when 21 MiB extra effective free is available above protected floor");
    check(!checkpoint_snap_fits_room(layers, {640u * kMiB}, dev_keep, 3, 1024, 528, 512),
          "3rd snapshot rejected at 640 MiB effective free");

    // Constrained effective memory (e.g. unified-memory headroom / dedicated-memory cap lowering raw 16 GiB
    // down to 560 MiB effective free) rejects optional marks even when drafting is off (draft_reserve == 0).
    for (SnapLayerSpec& ls : layers) ls.allocated_slots = 0;
    const std::vector<size_t> keep_no_draft =
        checkpoint_snap_keep_bytes(layers, {res_b}, {0u}, 1024, 528, 512);
    check(keep_no_draft[0] == res_b, "draft_reserve=0 keeps ordinary reserve only");
    check(!checkpoint_snap_fits_room(layers, {560u * kMiB}, keep_no_draft, 5, 1024, 528, 512),
          "constrained 560 MiB effective free rejects 5 marks (105 MiB > 48 MiB room)");
    check(checkpoint_snap_fits_room(layers, {617u * kMiB}, keep_no_draft, 5, 1024, 528, 512),
          "617 MiB effective free accepts 5 marks when drafting is off");
}

void test_checkpoint_snap_default_reserve_and_warmed_drafting() {
    using namespace maya::ds4;
    using namespace maya::vramlate;
    constexpr size_t kMiB = (size_t) 1u << 20;
    const size_t res_def = 600u * kMiB;
    const size_t draft_res = 128u * kMiB;

    // Default reserve (!asked, late==0): deducts kSpare (128 MiB) -> 472 MiB floor (monotonic in free VRAM).
    check(checkpoint_snap_effective_reserve(res_def, 0u, false, kSpare) == 472u * kMiB,
          "default reserve with late==0 allows kSpare slack for startup + snapshots");
    // Explicit --vram-reserve (asked==true) or active vram-late pad (late>0) keep full reserve untouched.
    check(checkpoint_snap_effective_reserve(res_def, 0u, true, kSpare) == res_def,
          "explicit --vram-reserve keeps full reserve");
    check(checkpoint_snap_effective_reserve(res_def, 64u * kMiB, false, kSpare) == res_def,
          "active vram-late pad keeps full reserve");
    check(checkpoint_snap_effective_reserve(128u * kMiB, 0u, false, kSpare) == 128u * kMiB,
          "reserve == kSpare is never reduced");
    check(checkpoint_snap_effective_reserve(64u * kMiB, 0u, false, kSpare) == 64u * kMiB,
          "reserve < kSpare is never reduced");
    check(checkpoint_snap_effective_reserve(200u * kMiB, 0u, false, kSpare) == kSpare,
          "default reserve never drops below kSpare");

    // Outstanding drafting reserve drops to 0 only after runtime drafting/verify have warmed once.
    check(checkpoint_snap_outstanding_draft_reserve(draft_res, false) == draft_res,
          "unwarmed drafting protects full draft_reserve");
    check(checkpoint_snap_outstanding_draft_reserve(draft_res, true) == 0u,
          "warmed drafting does not double-charge already-materialized scratch");

    // DeepSeek-V4.1-Flash geometry (40 layers, win=128, win_rb=528, 3 kv_src ratio=2): snap1 ~= 2.60 MiB.
    std::vector<SnapLayerSpec> v41;
    v41.reserve(40);
    for (int il = 0; il < 40; ++il)
        v41.push_back(SnapLayerSpec{0, (il == 2 || il == 8 || il == 14) ? 2 : 0, 0});

    // Startup on default 600 MiB reserve with 39 MiB post-plan startup take -> 689 MiB free (unwarmed):
    // 3 live positions (~7.8 MiB) fit cleanly while still keeping 472 + 125.4 = 597.4 MiB protected.
    const size_t eff_def = checkpoint_snap_effective_reserve(res_def, 0u, false, kSpare);
    const auto keep_cold = checkpoint_snap_keep_bytes(
        v41, {eff_def}, {checkpoint_snap_outstanding_draft_reserve(draft_res, false)}, 128, 528, 512);
    check(checkpoint_snap_fits_room(v41, {689u * kMiB}, keep_cold, 3, 128, 528, 512),
          "689 MiB free on default 600 MiB reserve fits 3 V4.1-Flash marks before drafting");
    // Desktop VRAM spike leaving 509 MiB free is still rejected before drafting warms.
    check(!checkpoint_snap_fits_room(v41, {509u * kMiB}, keep_cold, 3, 128, 528, 512),
          "509 MiB free still rejects unwarmed marks to protect full draft_reserve");

    // Explicit --vram-reserve 380 (with 32-MiB late step leaving 528 MiB at load) after Request 1 consumed 110 MiB -> 418 MiB free:
    // warmed drafting allows 1 extra win=1024 mark (21 MiB) while still blocking 5 marks (105 MiB).
    std::vector<SnapLayerSpec> w1024;
    w1024.reserve(40);
    for (int il = 0; il < 40; ++il) w1024.push_back(SnapLayerSpec{0, il < 6 ? 16 : 0, 0});
    const size_t res_exp = 380u * kMiB;
    const auto keep_warm = checkpoint_snap_keep_bytes(
        w1024, {checkpoint_snap_effective_reserve(res_exp, 320u * kMiB, true, kSpare)},
        {checkpoint_snap_outstanding_draft_reserve(draft_res, true)}, 1024, 528, 512);
    check(checkpoint_snap_fits_room(w1024, {418u * kMiB}, keep_warm, 1, 1024, 528, 512),
          "warmed explicit 380 MiB reserve at 418 MiB free accepts 1 mark (21 MiB)");
    check(!checkpoint_snap_fits_room(w1024, {418u * kMiB}, keep_warm, 5, 1024, 528, 512),
          "warmed explicit 380 MiB reserve at 418 MiB free still rejects 5 marks (105 MiB)");

    // Mixed multi-GPU: dev0 has late==0 (default slack -> 472 MiB), dev1 has late==64 MiB (full 600 MiB).
    check(checkpoint_snap_effective_reserve(res_def, 0u, false, kSpare) == 472u * kMiB &&
              checkpoint_snap_effective_reserve(res_def, 64u * kMiB, false, kSpare) == 600u * kMiB,
          "multi-GPU applies default-reserve slack per device independently");
}

void test_dspark_auto_yield_policy() {
    using namespace maya::ds4;
    DsparkAutoYieldInput in;
    check(!dspark_auto_yield(in), "auto-yield disabled by default");
    in.enabled = true;
    in.main_want = 100.0;
    in.main_budget = 40.0;
    in.threshold = 0.60;
    check(dspark_auto_yield(in), "enabled fit 0.40 below 0.60 yields DSpark");
    in.main_budget = 60.0;
    check(!dspark_auto_yield(in), "fit exactly at 0.60 does not yield (strict <)");
    in.main_budget = 59.999;
    check(dspark_auto_yield(in), "fit just below 0.60 yields");
    in.explicit_cap = true;
    check(!dspark_auto_yield(in), "explicit MAYA_DS4_DRAFT_VRAM cap wins over auto-yield");
    in.explicit_cap = false;
    in.enabled = false;
    in.main_budget = 0.0;
    check(!dspark_auto_yield(in), "disabled never yields even with zero budget");
    in.enabled = true;
    in.main_want = 0.0;
    check(!dspark_auto_yield(in), "no main experts -> no auto-yield");
    in.main_want = 100.0;
    in.main_budget = 50.0;
    in.threshold = 0.50;
    check(!dspark_auto_yield(in), "fit at threshold 0.50 does not yield");
    in.threshold = 0.70;
    check(dspark_auto_yield(in), "fit 0.50 is below threshold 0.70");
    in.threshold = 0.0;
    check(!dspark_auto_yield(in), "zero/invalid threshold never yields");
    check(dspark_main_fit(25.0, 100.0) == 0.25, "fit = budget / want");
    check(dspark_main_fit(25.0, 0.0) == 0.0, "fit is 0 when want is 0");
    check(dspark_auto_yield_keep(0, 128, 100000.0, 100.0) == 0, "hot 0 keeps no DSpark experts");
    check(dspark_auto_yield_keep(4, 128, 100000.0, 100.0) == 4, "hot 4 kept when room allows");
    check(dspark_auto_yield_keep(8, 128, 500.0, 100.0) == 5, "hot capped by remaining room slots");
    check(dspark_auto_yield_keep(200, 128, 100000.0, 100.0) == 128, "hot capped by block expert count");
    check(dspark_auto_yield_keep(4, 0, 100000.0, 100.0) == 0, "no block experts -> keep 0");
    check(dspark_auto_yield_keep(4, 128, -1.0, 100.0) == 0, "negative room -> keep 0");
    check(dspark_auto_yield_keep(4, 128, 1e300, 1e-300) == 4,
          "huge room/ucount quotient clamps to hot before the int cast (no UB)");
    check(dspark_auto_yield_keep(200, 128, 1e300, 1e-300) == 128,
          "huge quotient clamps to the block's experts before the int cast");
}

void test_hip_low_reserve_late_floor_and_guard_2162() {
    using namespace maya::ds4;
    using namespace maya::vramlate;
    constexpr size_t kMiB = (size_t) 1u << 20;
    constexpr size_t k24GiB = (size_t) 24560u * kMiB;

    // #2162: Discrete 24 GB HIP card (RX 7900 XTX, gfx1100) with --reserve-mib 256 holds a 256 MiB cold-start
    // late floor beside the reserve (512 MiB total headroom) so ROCr lazy code-object loading and rocBLAS
    // workspaces do not exhaust VRAM on the first request.
    check(hip_cold_late_floor_bytes(256u * kMiB, k24GiB, true, false, false) == 256u * kMiB,
          "HIP discrete --reserve-mib 256 keeps 256 MiB cold late floor (512 MiB total)");
    check(hip_cold_late_floor_bytes(300u * kMiB, k24GiB, true, false, false) == 224u * kMiB,
          "HIP discrete --reserve-mib 300 rounds cold floor up to 32 MiB step (224 MiB)");
    check(hip_cold_late_floor_bytes(512u * kMiB, k24GiB, true, false, false) == 0u,
          "HIP discrete --reserve-mib 512 needs no extra cold floor");
    check(hip_cold_late_floor_bytes(600u * kMiB, k24GiB, true, false, false) == 0u,
          "HIP discrete default --reserve-mib 600 unchanged (0 extra floor)");
    // Non-HIP (CUDA), integrated UMA APU (Gorgon Halo), and explicit MAYA_DS4_LATE_MB override keep 0.
    check(hip_cold_late_floor_bytes(256u * kMiB, k24GiB, false, false, false) == 0u,
          "CUDA --reserve-mib 256 gets 0 HIP floor");
    check(hip_cold_late_floor_bytes(256u * kMiB, k24GiB, true, true, false) == 0u,
          "HIP integrated UMA APU gets 0 discrete floor");
    check(hip_cold_late_floor_bytes(256u * kMiB, k24GiB, true, false, true) == 0u,
          "explicit MAYA_DS4_LATE_MB override bypasses HIP cold floor");
    // Tiny hypothetical card caps floor at total_vram / 4.
    check(hip_cold_late_floor_bytes(0u, 1024u * kMiB, true, false, false) == 256u * kMiB,
          "HIP cold floor capped at total_vram / 4");

    // Post-load headroom risk classifier for discrete HIP cards under low --reserve-mib.
    check(hip_post_load_headroom_risk(180u * kMiB, 256u * kMiB, true, false) == 2,
          "HIP discrete <192 MiB free with --reserve-mib 256 is critical (refuse cleanly)");
    check(hip_post_load_headroom_risk(228u * kMiB, 256u * kMiB, true, false) == 1,
          "HIP discrete 228 MiB free with --reserve-mib 256 is risky (warn)");
    check(hip_post_load_headroom_risk(400u * kMiB, 256u * kMiB, true, false) == 0,
          "HIP discrete >=384 MiB free with --reserve-mib 256 is safe");
    check(hip_post_load_headroom_risk(180u * kMiB, 512u * kMiB, true, false) == 0,
          "HIP discrete --reserve-mib 512 is not flagged by low-reserve guard");
    check(hip_post_load_headroom_risk(180u * kMiB, 256u * kMiB, false, false) == 0,
          "CUDA is not flagged by HIP low-reserve guard");
    check(hip_post_load_headroom_risk(180u * kMiB, 256u * kMiB, true, true) == 0,
          "HIP integrated UMA is not flagged by discrete HIP guard");

    // vram_late shortfall detection at --reserve-mib 256: #2162 reported 228 MiB and 210 MiB free (short by
    // 28 and 46 MiB) silently passing without warning or restart because of the flat 64 MiB tolerance.
    {
        Gpu g0;
        const Step s0 = maya::vramlate::check(g0, 228u * kMiB, k24GiB, 256u * kMiB, true);
        check(s0.moved && s0.short_ && s0.want == (int64_t) (32u * kMiB),
              "228 MiB free vs explicit 256 MiB reserve triggers short_ warning/restart");
        Gpu g1;
        const Step s1 = maya::vramlate::check(g1, 210u * kMiB, k24GiB, 256u * kMiB, true);
        check(s1.moved && s1.short_ && s1.want == (int64_t) (64u * kMiB),
              "210 MiB free vs explicit 256 MiB reserve triggers short_ warning/restart");
        Gpu g2;
        const Step s2 = maya::vramlate::check(g2, 245u * kMiB, k24GiB, 256u * kMiB, true);
        check(s2.moved && !s2.short_ && s2.want == (int64_t) (32u * kMiB),
              "tiny 11 MiB dip (<16 MiB tol) updates vram-late without spurious restart");
    }
}

void test_sycl_discrete_cold_late_floor() {
    using namespace maya::ds4;
    constexpr size_t kMiB = (size_t) 1u << 20;
    constexpr size_t k16GiB = (size_t) 16384u * kMiB;

    // A discrete Intel card keeps 1536 MiB free from the first plan: it makes room for a request by moving
    // buffers out where little is free, and the pages it moved read as free, so the measure between requests
    // cannot see it.
    check(sycl_cold_late_floor_bytes(k16GiB, true, false, false) == 1536u * kMiB,
          "Intel discrete keeps 1536 MiB from the first plan");
    check(sycl_cold_late_floor_bytes(k16GiB, false, false, false) == 0u, "another build keeps no Intel floor");
    check(sycl_cold_late_floor_bytes(k16GiB, true, true, false) == 0u, "an integrated GPU keeps no Intel floor");
    check(sycl_cold_late_floor_bytes(k16GiB, true, false, true) == 0u, "explicit MAYA_DS4_LATE_MB bypasses the Intel floor");
    check(sycl_cold_late_floor_bytes(4096u * kMiB, true, false, false) == 1024u * kMiB, "Intel floor capped at a quarter of the card");
    check(sycl_cold_late_floor_bytes(0u, true, false, false) == 1536u * kMiB, "a card of unknown size keeps the whole floor");
}

}  // namespace

int main() {
    test_disabled_zero_budget();
    test_mtp_enabled_exl3_vs_gguf_and_non_head_members();
    test_lookup_only_vs_suffix_draft_zero();
    test_exl3_tp4_uneven_split128_and_mtp_trim_to_fit();
    test_vram_late_interaction_no_double_count_and_no_oscillation();
    test_multi_mark_checkpoint_snapshots_per_owner_and_no_double_charge();
    test_checkpoint_snap_protects_non_snapshot_draft_allowance_and_effective_free();
    test_checkpoint_snap_default_reserve_and_warmed_drafting();
    test_dspark_auto_yield_policy();
    test_hip_low_reserve_late_floor_and_guard_2162();
    test_sycl_discrete_cold_late_floor();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_draft_vram_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("ds4_draft_vram_test: ok");
    return 0;
}
