// src/ds4/ds4_draft_vram.hpp - pure host VRAM budgeting for DeepSeek-V4.1's built-in MTP drafter (DSpark),
// prompt-lookup verify windows, and multi-GPU TP exact-byte trimming. Shared by ds4_model.cu and
// tests/ds4_draft_vram_test.cpp (CPU-only, no GPU needed).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

inline size_t draft_align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

inline size_t draft_round_up_step(size_t n, size_t step = (size_t) 32u << 20) {
    if (n == 0 || step == 0) return 0;
    return (n + step - 1u) / step * step;
}

struct DraftVramInput {
    int n_mtp = 0;                 // active built-in MTP blocks (0 when --dspark none or pack has no mtp.*)
    bool lookup = false;           // prompt-lookup speculative verify (--suffix-draft > 0)
    bool is_head_dev = false;      // this device is head_dev (CUDA0 in TP=4)
    bool in_head_group = false;    // this device is in head_dev's TP group
    bool has_mtp_block = false;    // this device holds at least one mtp.* block
    int head_nm = 1;               // members in head_dev's TP group
    int trunk_layers_on_dev = 0;   // trunk layers whose lead is this device (checkpoint snapshot owner)
    int kv_src_layers_on_dev = 0;  // kv_src trunk layers (ratio > 1) whose lead is this device
    int max_kv_ratio = 1;          // largest compress ratio among those kv_src layers
    int vocab = 0;                 // vocabulary size
    int dim = 0;                   // hidden size
    int hd = 0;                    // attention head dim
    int win = 0;                   // sliding window size
    int d_rank = 0;                // markov head rank
    int k_win = 16;                // decode/verify window rows
    size_t win_row_bytes = 0;      // bytes per sliding-window KV row
    size_t mk_embed_bytes = 0;     // mtp.<last>.markov_head.embed.weight (BF16)
    size_t mk_head_bytes = 0;      // mtp.<last>.markov_head.head.weight (F16 or Q8_0)
    size_t main_proj_bytes = 0;    // mtp.0.main_proj dense matrix
    bool is_exl3 = false;          // true for EXL3 packs, false for GGUF / FITQ
    int snap_positions = 1;        // live checkpoint snapshot positions to budget (default 1)
    int allocated_snap_slots = 0;  // already-allocated snapshot slots on this device (never double-charged)
};

// Shared checkpoint snapshot storage descriptor for one trunk layer.
// Snapshots are allocated lazily per live position on each layer's actual owner (lead) device,
// both during drafting and outside drafting (e.g. feed_marks).
struct SnapLayerSpec {
    int owner_dev = 0;        // lead device index (head or non-head)
    int kv_ratio = 0;         // >0 if layer owns compressor state (c_kv != nullptr)
    int allocated_slots = 0;  // contiguous snapshot slots [0..allocated_slots) already allocated on owner_dev
};

inline size_t checkpoint_snap_layer_bytes(const SnapLayerSpec& ls, int win, size_t win_row_bytes, int hd) {
    size_t b = 0;
    if (win > 0 && win_row_bytes > 0) b += draft_align256((size_t) win * win_row_bytes);
    if (ls.kv_ratio > 0 && hd > 0) b += 2u * draft_align256((size_t) ls.kv_ratio * (size_t) hd * sizeof(float));
    return b;
}

// Compute per-owner-device additional VRAM bytes needed for `live_positions` concurrent checkpoint
// snapshots across all trunk layers. Already-allocated snapshot slots (`allocated_slots`) are never
// charged again. Works on both head and non-head lead devices, with or without drafting enabled.
inline std::vector<size_t> checkpoint_snap_additional_bytes(const std::vector<SnapLayerSpec>& layers, int n_devs,
                                                            int live_positions, int win, size_t win_row_bytes, int hd) {
    std::vector<size_t> need((size_t) std::max(0, n_devs), 0u);
    if (live_positions <= 0 || n_devs <= 0) return need;
    for (const SnapLayerSpec& ls : layers) {
        if (ls.owner_dev < 0 || ls.owner_dev >= n_devs) continue;
        const int already = std::max(0, ls.allocated_slots);
        if (live_positions <= already) continue;
        const size_t per_pos = checkpoint_snap_layer_bytes(ls, win, win_row_bytes, hd);
        need[(size_t) ls.owner_dev] += (size_t) (live_positions - already) * per_pos;
    }
    return need;
}

// Default reserve with late_b == 0 absorbs small startup allocations within spare_b;
// explicit --vram-reserve or active vram-late keep the full reserve_b.
inline size_t checkpoint_snap_effective_reserve(size_t reserve_b, size_t late_b, bool reserve_asked,
                                                size_t spare_b) {
    if (reserve_asked || late_b > 0 || reserve_b <= spare_b) return reserve_b;
    return std::max(spare_b, reserve_b - spare_b);
}

// Unmaterialized drafting scratch reserve; drops to zero once draft/verify have allocated their scratch.
inline size_t checkpoint_snap_outstanding_draft_reserve(size_t draft_reserve_b, bool draft_warmed) {
    return draft_warmed ? 0u : draft_reserve_b;
}

// Compute per-device protected VRAM floor for optional multi-mark checkpoint snapshots:
// keeps each device's ordinary reserve PLUS the non-snapshot portion of its drafting reserve
// (draft_reserve minus the single snapshot position already budgeted inside draft_reserve),
// crediting the first budgeted snapshot only once while protecting sampler and workspace headroom.
inline std::vector<size_t> checkpoint_snap_keep_bytes(const std::vector<SnapLayerSpec>& layers,
                                                      const std::vector<size_t>& dev_reserve,
                                                      const std::vector<size_t>& dev_draft_reserve, int win,
                                                      size_t win_row_bytes, int hd) {
    const int n_devs = (int) dev_reserve.size();
    std::vector<size_t> keep((size_t) std::max(0, n_devs), 0u);
    if (n_devs <= 0) return keep;
    std::vector<size_t> snap1((size_t) n_devs, 0u);
    for (const SnapLayerSpec& ls : layers) {
        if (ls.owner_dev < 0 || ls.owner_dev >= n_devs) continue;
        snap1[(size_t) ls.owner_dev] += checkpoint_snap_layer_bytes(ls, win, win_row_bytes, hd);
    }
    for (int di = 0; di < n_devs; ++di) {
        const size_t res = dev_reserve[(size_t) di];
        const size_t dr = (size_t) di < dev_draft_reserve.size() ? dev_draft_reserve[(size_t) di] : 0u;
        const size_t non_snap = dr > snap1[(size_t) di] ? (dr - snap1[(size_t) di]) : 0u;
        keep[(size_t) di] = res + non_snap;
    }
    return keep;
}

// Return true iff every owner device has enough effective free VRAM above `dev_keep` to allocate
// any additional (not-yet-allocated) checkpoint snapshot slots required for `live_positions`.
inline bool checkpoint_snap_fits_room(const std::vector<SnapLayerSpec>& layers, const std::vector<size_t>& dev_free,
                                      const std::vector<size_t>& dev_keep, int live_positions, int win,
                                      size_t win_row_bytes, int hd) {
    const int n_devs = (int) std::min(dev_free.size(), dev_keep.size());
    const std::vector<size_t> add =
        checkpoint_snap_additional_bytes(layers, n_devs, live_positions, win, win_row_bytes, hd);
    for (int di = 0; di < n_devs; ++di) {
        if (add[(size_t) di] == 0) continue;
        const size_t room = dev_free[(size_t) di] > dev_keep[(size_t) di]
                                ? (dev_free[(size_t) di] - dev_keep[(size_t) di])
                                : 0u;
        if (add[(size_t) di] > room) return false;
    }
    return true;
}

// Pre-load built-in MTP head weights allocated on this device during load_dense() (markov embed/head, confidence head,
// final norm, and TP markov share). Returns 0 when built-in MTP is disabled (n_mtp <= 0).
inline size_t mtp_preload_head_bytes(const DraftVramInput& in) {
    if (in.n_mtp <= 0) return 0;
    size_t b = 0;
    if (in.is_head_dev) {
        b += draft_align256(in.mk_embed_bytes);
        b += draft_align256(in.mk_head_bytes);
        if (in.dim > 0 || in.d_rank > 0)
            b += draft_align256((size_t) std::max(0, in.dim + in.d_rank) * 4u);
    }
    if (in.in_head_group) {
        if (in.dim > 0) b += draft_align256((size_t) in.dim * 4u);
        if (in.head_nm > 1 && in.mk_head_bytes > 0) {
            const size_t share = (in.mk_head_bytes + (size_t) in.head_nm - 1u) / (size_t) in.head_nm;
            b += draft_align256(share);
            if (in.d_rank > 0) b += draft_align256((size_t) in.d_rank * 2u);
            b += draft_align256((size_t) (std::max(1, in.k_win) + 2) * 4u);
        }
    }
    return b;
}

// Pre-load mtp.0.main_proj + mtp.0.main_norm allocated on every device that holds an MTP block (block_dev).
// Returns 0 when built-in MTP is disabled or this device holds no MTP blocks.
inline size_t mtp_preload_proj_bytes(const DraftVramInput& in) {
    if (in.n_mtp <= 0 || !in.has_mtp_block) return 0;
    return draft_align256(in.main_proj_bytes) +
           (in.dim > 0 ? draft_align256((size_t) in.dim * 4u) : 0u);
}

// Post-expert-plan runtime drafting scratch and lazy kernel/workspace headroom on this device.
// Accounts ONLY for allocations that happen AFTER place_experts() (lazy sampler/penalty/bias buffers,
// prefill-to-decode checkpoint snapshot on the lead GPU, and lazy runtime kernel/workspace allocations when
// speculative drafting or MTP activates after prefill). Already-allocated dense weights and planned MTP experts
// are NOT duplicated here.
// Returns 0 bytes when both built-in MTP (n_mtp == 0) and prompt-lookup drafting (--suffix-draft=0) are off.
inline size_t draft_runtime_scratch_bytes(const DraftVramInput& in) {
    if (in.n_mtp <= 0 && !in.lookup) return 0;
    const int add_snaps = std::max(0, in.snap_positions - std::max(0, in.allocated_snap_slots));
    size_t snap_b = 0;
    if (add_snaps > 0 && in.trunk_layers_on_dev > 0) {
        if (in.win > 0 && in.win_row_bytes > 0)
            snap_b += (size_t) add_snaps * (size_t) in.trunk_layers_on_dev *
                      draft_align256((size_t) in.win * in.win_row_bytes);
        const int kv_src_on_dev = std::min(in.kv_src_layers_on_dev, in.trunk_layers_on_dev);
        if (kv_src_on_dev > 0 && in.hd > 0)
            snap_b += (size_t) add_snaps * (size_t) kv_src_on_dev * 2u *
                      draft_align256((size_t) std::max(1, in.max_kv_ratio) * (size_t) in.hd * 4u);
    }
    size_t b = snap_b;
    if (in.is_head_dev) {
        // Lazy per-request sampler/penalty/bias buffers on head_dev (pen_rows, lp_pick, set_logit_bias).
        const size_t kpen_cap = 512u;
        b += draft_align256((size_t) std::max(1, in.k_win) * kpen_cap * 4u);
        if (in.vocab > 0) b += draft_align256((size_t) in.vocab * 4u * 4u);
        // Lazy runtime kernel/workspace headroom when drafting/verify activates after prefill.
        if (in.n_mtp > 0)
            b += in.is_exl3 ? ((size_t) 96u << 20) : ((size_t) 64u << 20);
        else
            b += (size_t) 32u << 20;
        return draft_round_up_step(b);
    }
    if (in.n_mtp > 0 && in.has_mtp_block)
        b += in.is_exl3 ? ((size_t) 64u << 20) : ((size_t) 32u << 20);
    return draft_round_up_step(b);
}

// Target free VRAM for vram-late tracking:
// - At startup (loaded == true, before any request drafts), keep reserve_b + draft_reserve_b free so startup's
//   measured late figure does not consume the drafting scratch budget.
// - Between requests (loaded == false), target reserve_b so draft_reserve_b is available to runtime drafting and
//   vram-late only grows if requests exceed draft_reserve_b.
inline size_t draft_late_target_bytes(size_t reserve_b, size_t draft_reserve_b, bool loaded) {
    return loaded ? reserve_b + draft_reserve_b : reserve_b;
}

// Do not shrink startup's measured vram-late down on a short request that did not allocate all of draft_reserve_b.
inline bool draft_late_allow_shrink(size_t draft_reserve_b, bool loaded) {
    return draft_reserve_b == 0 || loaded;
}

// (#2162) Minimum post-plan late-allocation headroom floor on discrete HIP GPUs (e.g. RX 7900 XTX 24 GB)
// when --reserve-mib is below 512 MiB on a cold start (before vram-late.txt has measured late allocations).
// ROCm/HIP lazy code-object loading, rocBLAS/hipBLASLt workspaces, and post-plan runtime scratch can exhaust
// a low reserve (e.g. 256 MiB) and fail on the first request with HSA_STATUS_ERROR_INVALID_CODE_OBJECT
// ("no kernel image"). Returns extra bytes to hold beside reserve_b (32 MiB steps, capped at min(1 GiB, tot/4));
// returns 0 on CUDA, integrated UMA APUs, explicit MAYA_DS4_LATE_MB overrides, or reserve_b >= 512 MiB.
inline size_t hip_cold_late_floor_bytes(size_t reserve_b, size_t total_vram_b, bool is_hip,
                                        bool is_integrated, bool fixed_override) {
    if (!is_hip || is_integrated || fixed_override) return 0u;
    constexpr size_t kHipMinTotalHeadroom = (size_t) 512u << 20;
    if (reserve_b >= kHipMinTotalHeadroom) return 0u;
    const size_t raw = draft_round_up_step(kHipMinTotalHeadroom - reserve_b);
    const size_t cap = total_vram_b > 0 ? std::min((size_t) 1024u << 20, total_vram_b / 4u) : raw;
    return std::min(raw, cap);
}

// On a discrete Intel GPU (the SYCL build) the card makes room for a request by moving buffers out to host
// memory where little is free, and the pages it moved read as free VRAM: the measure between requests cannot
// see what the card did, and every later touch of a moved buffer is a page fault with a move back.  On the B60
// this was read on, every start that began with little free ended its first request with 1.1 to 1.2 GB more
// free, and 17 of 25 of them had their compute queue reset within a few requests; with 1536 MiB kept free from
// the first plan 12 of 12 starts ran clean.  Returns the bytes to hold beside the reserve from the first plan,
// capped as the HIP floor is (a quarter of the card); 0 on another build, an integrated GPU, or an explicit
// MAYA_DS4_LATE_MB.
inline size_t sycl_cold_late_floor_bytes(size_t total_vram_b, bool is_sycl, bool is_integrated, bool fixed_override) {
    if (!is_sycl || is_integrated || fixed_override) return 0u;
    constexpr size_t kSyclColdFloor = (size_t) 1536u << 20;
    return total_vram_b > 0 ? std::min(kSyclColdFloor, total_vram_b / 4u) : kSyclColdFloor;
}

// (#2162) Startup safety check for discrete HIP GPUs after load + BLAS warmup finish:
//   2 = critical (< 192 MiB free with low reserve): refuse start cleanly with an actionable error instead of
//       letting the first request crash with HSA_STATUS_ERROR_INVALID_CODE_OBJECT ("no kernel image");
//   1 = risky (< 384 MiB free with low reserve < 512 MiB): emit an explicit warning to raise --reserve-mib;
//   0 = safe (or non-HIP / integrated UMA).
inline int hip_post_load_headroom_risk(size_t free_b, size_t reserve_b, bool is_hip, bool is_integrated) {
    if (!is_hip || is_integrated) return 0;
    constexpr size_t kHipMinTotalHeadroom = (size_t) 512u << 20;
    constexpr size_t kHipWarnFree         = (size_t) 384u << 20;
    constexpr size_t kHipCriticalFree     = (size_t) 192u << 20;
    if (reserve_b >= kHipMinTotalHeadroom) return 0;
    if (free_b < kHipCriticalFree) return 2;
    if (free_b < kHipWarnFree) return 1;
    return 0;
}

// Exact per-member slot trimming for a multi-GPU TP group (EXL3 uneven split128, GGUF uneven blocks, or FITQ):
// Each entry represents a layer in the group with its current planned n_vram, whether it is split across all TP
// members (`split == true`, e.g. trunk layers) or single-device (`split == false`, e.g. MTP blocks), and the exact
// byte size per slot on each member (`member_bytes[mi]`, 0 if member mi does not hold this layer).
// Trims one slot at a time from the split layer with the most slots (or single-device MTP layers only after no split
// layer has slots left) until every member's exact total bytes <= own[mi]. Returns false if any member cannot fit.
struct TpTrimLayer {
    int n_vram = 0;
    bool split = true;
    std::vector<double> member_bytes;
};

inline bool trim_tp_member_slots(std::vector<TpTrimLayer>& layers, const std::vector<double>& own,
                                 std::vector<int>* trimmed_per_member = nullptr, int* fail_member = nullptr) {
    const size_t nm = own.size();
    if (trimmed_per_member != nullptr) trimmed_per_member->assign(nm, 0);
    if (fail_member != nullptr) *fail_member = -1;
    for (size_t mi = 0; mi < nm; ++mi) {
        double b = 0.0;
        for (const TpTrimLayer& l : layers) {
            if (mi < l.member_bytes.size()) b += l.member_bytes[mi] * (double) l.n_vram;
        }
        int trimmed = 0;
        while (b > own[mi]) {
            TpTrimLayer* pick = nullptr;
            for (TpTrimLayer& l : layers) {
                const double mb = mi < l.member_bytes.size() ? l.member_bytes[mi] : 0.0;
                if (mb > 0.0 && l.n_vram > 0 &&
                    (pick == nullptr || (!pick->split && l.split) ||
                     (pick->split == l.split && l.n_vram > pick->n_vram)))
                    pick = &l;
            }
            if (pick == nullptr) {
                if (fail_member != nullptr) *fail_member = (int) mi;
                return false;
            }
            --pick->n_vram;
            b -= pick->member_bytes[mi];
            ++trimmed;
        }
        if (trimmed_per_member != nullptr) (*trimmed_per_member)[mi] = trimmed;
    }
    return true;
}

// ---- DSpark auto-yield policy ------------------------------------------------------------------
// Pure host policy (no CUDA): called by place_experts() after the main layers' mixed-precision placements and
// before the DSpark blocks take room. If the main trunk's routed experts fit less than `threshold` of their
// bytes in the group's tightest member's remaining room, keep DSpark's routed experts off VRAM (or only
// `hot` per block) so the trunk gets the room. Explicit MAYA_DS4_DRAFT_VRAM always wins over the auto rule.
struct DsparkAutoYieldInput {
    bool enabled = false;       // MAYA_DS4_DSPARK_AUTO_YIELD (default false)
    bool explicit_cap = false;  // MAYA_DS4_DRAFT_VRAM set: explicit per-block caps win
    double main_budget = 0.0;   // min member room for the group's main experts, bytes (pre-DSpark)
    double main_want = 0.0;     // sum of main routed expert bytes (ucount * n_exp)
    double threshold = 0.60;    // auto-yield when fit is strictly below this
};

inline double dspark_main_fit(double main_budget, double main_want) {
    return main_want > 0.0 ? main_budget / main_want : 0.0;
}

inline bool dspark_auto_yield(const DsparkAutoYieldInput& in) {
    if (!in.enabled || in.explicit_cap) return false;
    if (!(in.main_want > 0.0) || !(in.main_budget >= 0.0)) return false;
    if (!(in.threshold > 0.0)) return false;
    return in.main_budget < in.threshold * in.main_want;
}

// How many of one DSpark block's experts the auto-yield path may keep in VRAM: `hot` requested, capped by the
// block's expert count and by the member's remaining room. hot <= 0 (default) keeps none (all on CPU/RAM).
inline int dspark_auto_yield_keep(int hot, int n_exp, double member_room, double ucount) {
    if (hot <= 0 || n_exp <= 0 || !(member_room > 0.0) || !(ucount > 0.0)) return 0;
    const int cap = std::min(hot, n_exp);
    // Clamp before the cast: with a tiny ucount the quotient can exceed INT_MAX or be infinite, and a
    // floating value out of int's range converted to int is undefined behaviour.
    const double raw = member_room / ucount;
    const int room_slots = raw >= (double) cap ? cap : std::max(0, (int) raw);
    return std::min(cap, room_slots);
}

}  // namespace maya::ds4
