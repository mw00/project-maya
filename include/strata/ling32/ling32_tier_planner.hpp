// include/strata/ling32/ling32_tier_planner.hpp - the memory-tier planner of Ling-3.2-Air (P2).  CPU only, no CUDA.
//
// One .strata file (80.9 GiB) on every machine.  Section 4 holds the routed-expert slabs physically in (rank r = 0..511, layer il = 2..41) order, rank r being the
// r-th most used expert of its layer (Section 2 `sq.rank_map`).  So the first R ranks of ALL 40 layers are one contiguous byte range [0, prefix[R]) of Section 4: a
// card holds that range as ONE sequential read, pinned RAM holds the next range, and the rest stays on the SSD.  The planner turns (what the machine has, what
// the user allows) into:
//   Mode A  every slab on the card                                   (a card of >= ~88 GiB, or unified memory)
//   Mode B  hot prefix on the card + the REST in pinned RAM          (k = 2 lookahead, H2D prefetch, cold misses read in place)
//   Mode C  hot prefix on the card + a warm prefix in RAM + the rest on the SSD through O_DIRECT reads into a pinned bounce ring (k = 4 lookahead)
// The sizes use the REAL per-rank byte table of Section 3 (the pack's planner only had an average of 161 MB per rank).
//
// Overrides (the same names on the strata-ling32 command line): --tier auto|vram|hybrid|nvme, --vram-budget-gib, --ram-budget-gib, --turbo-ssd.
#pragma once

#include "strata/artifact/strata_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::ling32 {

enum class TierMode : uint8_t { A = 0, B = 1, C = 2 };
enum class TierRequest : uint8_t { Auto = 0, Vram = 1, Hybrid = 2, Nvme = 3 };

inline const char* tier_name(TierMode m) { return m == TierMode::A ? "A (all resident)" : m == TierMode::B ? "B (card + pinned RAM)" : "C (card + RAM + SSD, O_DIRECT)"; }

// Section 4 as seen through Section 3: bytes before rank r, and the biggest slab.
struct RankTable {
    int n_exp = 0, n_moe = 0;
    std::vector<uint64_t> prefix;     // n_exp + 1 entries: prefix[r] = bytes of all slabs of ranks < r (in every layer)
    uint64_t total = 0, max_slab = 0, min_slab = 0;
    uint64_t small_slab = 0;          // the largest slab below max_slab (the size class that holds nearly every expert); n_big experts have max_slab bytes
    uint64_t n_big = 0;
    uint64_t bytes_of_ranks(int r) const { return prefix[static_cast<size_t>(std::max(0, std::min(r, n_exp)))]; }
    // the largest rank count whose prefix fits `budget` bytes
    int ranks_fitting(uint64_t budget) const {
        int lo = 0, hi = n_exp;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (prefix[static_cast<size_t>(mid)] <= budget) lo = mid; else hi = mid - 1;
        }
        return lo;
    }
};

// dir: the n_moe * n_exp Section 3 entries ([(il - first_k) * n_exp + eid]); aux_offsets[0] = the expert's rank in its layer.  `contiguous_err` is set when Section 4 is
// not laid out as (rank, layer) with no gap (then a prefix is not one byte range and the tiers cannot be used).
inline bool build_rank_table(const artifact::StrataExpertEntry* dir, size_t n, int n_exp, RankTable& out, std::string& err) {
    out = RankTable{};
    if (n_exp <= 0 || n == 0 || n % static_cast<size_t>(n_exp) != 0) { err = "rank table: the directory size is not a multiple of the expert count"; return false; }
    out.n_exp = n_exp;
    out.n_moe = static_cast<int>(n / static_cast<size_t>(n_exp));
    std::vector<uint64_t> per_rank(static_cast<size_t>(n_exp), 0), first_off(static_cast<size_t>(n_exp), ~0ull), last_end(static_cast<size_t>(n_exp), 0);
    out.min_slab = ~0ull;
    for (size_t i = 0; i < n; ++i) {
        const int r = static_cast<int>(dir[i].aux_offsets[0]);
        if (r < 0 || r >= n_exp) { err = "rank table: a rank is out of range"; return false; }
        per_rank[static_cast<size_t>(r)] += dir[i].body_bytes;
        first_off[static_cast<size_t>(r)] = std::min<uint64_t>(first_off[static_cast<size_t>(r)], dir[i].body_offset);
        last_end[static_cast<size_t>(r)] = std::max<uint64_t>(last_end[static_cast<size_t>(r)], dir[i].body_offset + dir[i].body_bytes);
        out.max_slab = std::max<uint64_t>(out.max_slab, dir[i].body_bytes);
        out.min_slab = std::min<uint64_t>(out.min_slab, dir[i].body_bytes);
    }
    for (size_t i = 0; i < n; ++i) {
        if (dir[i].body_bytes == out.max_slab) ++out.n_big;
        else out.small_slab = std::max<uint64_t>(out.small_slab, dir[i].body_bytes);
    }
    out.prefix.assign(static_cast<size_t>(n_exp) + 1, 0);
    for (int r = 0; r < n_exp; ++r) {
        out.prefix[static_cast<size_t>(r) + 1] = out.prefix[static_cast<size_t>(r)] + per_rank[static_cast<size_t>(r)];
        // rank r must occupy exactly [prefix[r], prefix[r+1])
        if (first_off[static_cast<size_t>(r)] != out.prefix[static_cast<size_t>(r)] || last_end[static_cast<size_t>(r)] != out.prefix[static_cast<size_t>(r) + 1]) {
            err = "rank table: Section 4 is not laid out in (rank, layer) order without gaps at rank " + std::to_string(r);
            return false;
        }
    }
    out.total = out.prefix[static_cast<size_t>(n_exp)];
    return true;
}

struct TierHardware {
    uint64_t vram_bytes = 0;       // what the card has free (before our process)
    uint64_t ram_bytes = 0;        // what the machine has available (MemAvailable)
    bool unified = false;
    int num_gpus = 1;
    double pcie_gbps = 0, nvme_gbps = 0;   // informational (measured by the caller when known)
};

struct TierRequestOpts {
    TierRequest tier = TierRequest::Auto;
    uint64_t vram_budget = 0;      // --vram-budget-gib: use at most this much of the card (0 = what is free, minus a margin)
    uint64_t ram_budget = 0;       // --ram-budget-gib: the whole process may hold this much of pinned + host memory (0 = available minus headroom)
    bool turbo_ssd = false;        // --turbo-ssd: Mode C may skip a cold expert once the covered routing mass is >= turbo_threshold (OPT-IN, changes answers)
    float turbo_threshold = 0.90f;
    bool prefetch = true;          // lookahead prefetch on (false: demand loads only; the A/B switch of the measurements)
    int prefetch_width = -1;       // experts per layer prefetched for a decode token; -1: the mode decides (B: 0, C: 4), measured on a 5090: more bytes than the PCIe has to spare make decode slower (see P2-RESULTS)
    int io_qd = 16;                // O_DIRECT reads in flight (8-16)
    uint64_t mtp_bytes = 0;        // the MTP sidecar (--mtp FILE) that will sit on the card next to the pool
    uint64_t pool_auto_max = (32ull << 30) + (512ull << 20);   // --tier-pool auto: pool mode for cards whose budget is at most this. 32.5 GiB covers a 32 GB card: RTX 5090 (tier B, ids identical): plain 36-42 -> 54-73 tok/s, MTP 39-48 -> 60-76; R9700: +27 % plain, +46 % MTP (L32-HIP); 12-24 GB cards: x1.3-1.6. Bigger cards (48 GB and up) are not measured: static prefix as before.
    uint64_t mtp_expert_bytes = 0; // of it: Section 4 (the 512 experts), which the store serves as pool slots (mtp_in_pool) instead of keeping them on the card
    bool mtp_in_pool = false;
    int pool = -1;                 // --tier-pool on|off|auto (-1): the card holds ONE LRU pool of expert slots, preloaded with the best-ranked experts, instead of a static hot prefix + a small pool (auto: cards up to 30 GiB)
};

// what the engine itself needs on the card besides the expert slabs
struct TierSizes {
    uint64_t trunk_bytes = 0;      // Section 1 without the drafter, MLA split included
    uint64_t lookahead_bytes = 0;  // one Section-2 lookahead router set (51.25 MiB)
    uint64_t latent_bytes = 0;     // MLA latent cache (ctx * 7 * 576 * 4)
    int chunk = 256;               // tokens per forward()
    int logits_rows = 0;           // rows of the engine's logits buffer (V floats each); 0 = chunk (the old estimate)
    int vocab = 157184;
    int hidden = 2560;
};

struct TierPlan {
    bool ok = false;
    std::string error;
    std::vector<std::string> notes;
    TierMode mode = TierMode::A;
    int lookahead_k = 0;                 // 0 (A), 2 (B), 4 (C)
    int kv_rows = 0;                     // lazy latent KV: the rows the plan counted (the engine starts with this capacity and grows it, the tier store gives pool slots back); 0 = the whole context up front
    bool prefetch = true;
    int prefetch_width = 16;
    int io_qd = 16;
    bool turbo_ssd = false;
    float turbo_threshold = 0.90f;
    int vram_ranks = 0, ram_ranks = 0;   // ranks of every layer on the card / pinned in RAM (the rest: SSD)
    uint64_t vram_prefix_bytes = 0, ram_prefix_bytes = 0, ssd_bytes = 0;
    int dyn_slots = 0;                   // VRAM slots for prefetched / promoted slabs (each max_slab bytes; with dyn_big > 0: dyn_slots - dyn_big slots of slot_small bytes + dyn_big slots of slot_bytes)
    int dyn_big = 0;                     // slots of the big size class (the few experts whose slab is max_slab); 0: every slot is max_slab bytes
    uint64_t slot_small = 0;
    bool pool_mode = false;              // no static prefix: all card expert memory is dynamic slots, preloaded with the best-ranked experts
    uint64_t slot_bytes = 0, dyn_bytes = 0;
    int ring_slots = 0;                  // pinned O_DIRECT bounce ring (Mode C)
    uint64_t ring_bytes = 0;
    uint64_t vram_fixed = 0, vram_total_planned = 0, host_fixed = 0, ram_total_planned = 0;
    uint64_t vram_budget = 0, ram_budget = 0;

    std::string describe() const {
        char b[1400];
        std::snprintf(b, sizeof b,
                      "tier %s: lookahead k=%d%s, VRAM %d ranks/layer (%.2f GiB) + %d dynamic slots (%.2f GiB), RAM %d ranks/layer (%.2f GiB)%s, SSD %.2f GiB%s; VRAM plan %.2f of %.2f GiB (fixed %.2f), RAM plan %.2f of %.2f GiB%s",
                      tier_name(mode), lookahead_k, prefetch ? "" : " (prefetch OFF)", vram_ranks, vram_prefix_bytes / 1073741824.0, dyn_slots, dyn_bytes / 1073741824.0, ram_ranks,
                      ram_prefix_bytes / 1073741824.0, ring_slots ? (std::string(", ring ") + std::to_string(ring_slots) + " slots").c_str() : "", ssd_bytes / 1073741824.0,
                      turbo_ssd ? ", TURBO-SSD" : "", vram_total_planned / 1073741824.0, vram_budget / 1073741824.0, vram_fixed / 1073741824.0, ram_total_planned / 1073741824.0,
                      ram_budget / 1073741824.0, ok ? "" : " [NOT FEASIBLE]");
        return b;
    }
};

inline TierPlan plan_tier(const TierHardware& hw, const TierRequestOpts& rq, const RankTable& rt, const TierSizes& sz) {
    constexpr uint64_t GiB = 1ull << 30, MiB = 1ull << 20;
    TierPlan p;
    p.prefetch = rq.prefetch;
    p.prefetch_width = rq.prefetch_width;
    p.io_qd = std::max(1, std::min(rq.io_qd, 64));
    p.turbo_threshold = rq.turbo_threshold;
    p.slot_bytes = rt.max_slab;
    // ---- VRAM: the card minus a margin, or the user's budget
    const uint64_t vram_total = hw.vram_bytes * static_cast<uint64_t>(std::max(1, hw.num_gpus));
    p.vram_budget = rq.vram_budget ? rq.vram_budget : (vram_total > 600 * MiB ? vram_total - 600 * MiB : 0);
    if (rq.vram_budget && rq.vram_budget > vram_total) p.notes.push_back("--vram-budget-gib is above what the card has free; using what is free");
    if (rq.vram_budget > vram_total) p.vram_budget = vram_total;
    // what the engine needs on the card: CUDA context + scratch, trunk, latent cache, KDA state + checkpoint, per-token activations, the lookahead routers
    const uint64_t kda_state = 2ull * 35 * 2 * MiB;
    const uint64_t lrows = static_cast<uint64_t>(sz.logits_rows > 0 ? std::min(sz.logits_rows, sz.chunk) : sz.chunk);   // the logits buffer: lrows x vocab floats (a chat / serve run keeps 32 rows, not a whole chunk)
    const uint64_t act = static_cast<uint64_t>(sz.chunk) * 1200ull * 1024 + lrows * static_cast<uint64_t>(sz.vocab) * 4 + 64 * MiB;
    p.vram_fixed = 450 * MiB + 100 * MiB + sz.trunk_bytes + sz.latent_bytes + kda_state + act + (rq.prefetch ? sz.lookahead_bytes : 0);
    // pool mode (see below) uses the card more tightly: measured at the end of the start-up on a 4090, an A4000, a 3060 and a 3060 Ti, 1.7 - 2.1 GiB of the card were still free with the
    // plan above (the 600 MiB reserve, the 2.5 % margin, and an activation estimate that is 0.55 - 0.8 GiB high).  So: 256 MiB reserve (auto budget only), 1 % margin, fixed - 512 MiB.
    const bool pool_wanted = rq.pool == 1 || (rq.pool == -1 && p.vram_budget <= rq.pool_auto_max);
    if (pool_wanted) {
        if (!rq.vram_budget) p.vram_budget = vram_total > 256 * MiB ? vram_total - 256 * MiB : 0;
        p.vram_fixed -= std::min<uint64_t>(p.vram_fixed, 512 * MiB);
    }
    const uint64_t margin = p.vram_budget / (pool_wanted ? 100 : 40);       // 2.5 % (pool mode 1 %): allocator slack
    const uint64_t vram_free_for_experts = p.vram_budget > p.vram_fixed + margin ? p.vram_budget - p.vram_fixed - margin : 0;

    // ---- RAM
    const uint64_t headroom = 6 * GiB;
    const bool ram_explicit = rq.ram_budget != 0;
    uint64_t ram_cap = ram_explicit ? rq.ram_budget : (hw.ram_bytes > headroom ? hw.ram_bytes - headroom : 0);
    if (rq.tier == TierRequest::Nvme && !ram_explicit) {
        ram_cap = std::min<uint64_t>(ram_cap, 16 * GiB);
        p.notes.push_back("--tier nvme without --ram-budget-gib: assuming a 16 GiB RAM budget");
    }
    if (ram_explicit && rq.ram_budget > hw.ram_bytes) { ram_cap = hw.ram_bytes; p.notes.push_back("--ram-budget-gib is above the available RAM; using the available RAM"); }
    p.ram_budget = ram_cap;
    p.host_fixed = 1536 * MiB;     // process, CUDA context, the manifest, pinned staging for the loads and the pointer tables
    if (pool_wanted && rq.mtp_in_pool) p.host_fixed += rq.mtp_expert_bytes;   // the sidecar's experts sit in the pinned block of the store
    const uint64_t ram_free_for_experts = ram_cap > p.host_fixed ? ram_cap - p.host_fixed : 0;

    // ---- Mode A?
    if (rq.tier != TierRequest::Hybrid && rq.tier != TierRequest::Nvme && vram_free_for_experts >= rt.total) {
        p.mode = TierMode::A;
        p.vram_ranks = rt.n_exp;
        p.vram_prefix_bytes = rt.total;
        p.vram_total_planned = p.vram_fixed + rt.total;
        p.ok = true;
        p.prefetch = false;
        return p;
    }
    if (rq.tier == TierRequest::Vram) {
        p.error = "--tier vram: the card cannot hold everything (needs " + std::to_string((p.vram_fixed + rt.total) / GiB) + " GiB, budget " + std::to_string(p.vram_budget / GiB) + " GiB)";
        return p;
    }

    // ---- B or C: the card holds a dynamic pool and the hot prefix
    uint64_t dyn_target = std::min<uint64_t>(4096 * MiB, p.vram_budget / 8);   // a bigger LRU pool beat a bigger static prefix on a 5090 (decode +5..20 %, prefill with prefetch +7 %)
    int slots = static_cast<int>(dyn_target / std::max<uint64_t>(1, rt.max_slab));
    slots = std::max(24, std::min(slots, 800));
    const bool pool_mode = pool_wanted;   // measured on a 4090 (24 GB): one preloaded LRU pool decodes +34 % over prefix + 500 slots, same tokens
    uint64_t dyn_bytes_planned = 0;
    uint64_t pool_free = vram_free_for_experts;
    if (pool_mode) {
        // the MTP sidecar's resident bytes (and its buffers) come out of the pool's memory
        const uint64_t mtp_resident = (rq.mtp_in_pool && rq.mtp_bytes > rq.mtp_expert_bytes) ? rq.mtp_bytes - rq.mtp_expert_bytes : rq.mtp_bytes;
        const uint64_t mtp_cost = rq.mtp_bytes ? mtp_resident + 200 * MiB : 0;
        pool_free = pool_free > mtp_cost ? pool_free - mtp_cost : 0;
        slots = static_cast<int>(pool_free / std::max<uint64_t>(1, rt.max_slab));
        slots = std::max(24, std::min(slots, 8192));
        p.pool_mode = true;
        const char* bs = std::getenv("STRATA_L32_BIGSLOTS");   // =0: one slot size (max_slab) for every expert
        const bool classes = !(bs && bs[0] == '0') && rt.small_slab > 0 && rt.small_slab < rt.max_slab && rt.n_big * 20 < static_cast<uint64_t>(rt.n_exp) * rt.n_moe;
        if (classes) {
            // two size classes: nearly every expert fits slot_small bytes; the few biggest ones (about 1 % of the experts, 2 % of the uses) get a small arena of max_slab slots
            const int nbig = std::max(24, std::min(64, slots / 80));
            const uint64_t bigbytes = static_cast<uint64_t>(nbig) * rt.max_slab;
            const uint64_t rest = pool_free > bigbytes ? pool_free - bigbytes : 0;
            const int nsmall = static_cast<int>(rest / std::max<uint64_t>(1, rt.small_slab));
            p.dyn_big = nbig;
            p.slot_small = rt.small_slab;
            slots = std::max(24, std::min(nsmall + nbig, 8192));
            dyn_bytes_planned = static_cast<uint64_t>(slots - nbig) * rt.small_slab + bigbytes;
        }
    }
    p.dyn_slots = slots;
    p.dyn_bytes = dyn_bytes_planned ? dyn_bytes_planned : static_cast<uint64_t>(slots) * rt.max_slab;
    const uint64_t prefix_budget = vram_free_for_experts > p.dyn_bytes ? vram_free_for_experts - p.dyn_bytes : 0;
    p.vram_ranks = pool_mode ? 0 : rt.ranks_fitting(prefix_budget);
    p.vram_prefix_bytes = rt.bytes_of_ranks(p.vram_ranks);
    const uint64_t rest = rt.total - p.vram_prefix_bytes;
    p.vram_total_planned = p.vram_fixed + p.dyn_bytes + p.vram_prefix_bytes + margin;
    if (p.vram_total_planned > p.vram_budget) p.notes.push_back("the VRAM budget is below the engine's fixed needs: the hot prefix is empty, every expert comes through the dynamic slots");

    const bool b_fits = ram_free_for_experts >= rest;
    if (rq.tier == TierRequest::Hybrid && !b_fits) {
        p.error = "--tier hybrid: the experts that do not fit the card (" + std::to_string(rest / GiB) + " GiB) do not fit the RAM budget (" + std::to_string(ram_free_for_experts / GiB) + " GiB)";
        return p;
    }
    if (rq.tier != TierRequest::Nvme && b_fits) {
        p.mode = TierMode::B;
        // the pool layout (every card byte is a slot) takes the k = 2 predictor (recall 64.6 % top-8, lead 0.8 ms): +2.0 % decode on a 3090 and +2.6 % on a 5090 against k = 4 (recall 54 %, lead 1.7 ms), same ids (2026-12-03).  The old layout (hot prefix + a small pool, --tier-pool off) keeps k = 4: measured on a 5090 before the pool layout, k = 4 beat k = 2 by 8 points there.
        p.lookahead_k = pool_mode ? 2 : 4;
        if (rq.prefetch_width < 0) p.prefetch_width = 4;   // decode: gated (rank cut-off 8, 8 MB in flight): +4..5 % measured on a 5090; ungated width 4 or more is slower (see P2-RESULTS)
        p.ram_ranks = rt.n_exp - p.vram_ranks;
        p.ram_prefix_bytes = rest;
        p.ssd_bytes = 0;
        p.ring_slots = 0;
        p.ram_total_planned = p.host_fixed + rest;
        p.ok = true;
        return p;
    }
    // Mode C
    p.mode = TierMode::C;
    p.lookahead_k = 4;
    if (rq.prefetch_width < 0) p.prefetch_width = 4;
    p.turbo_ssd = rq.turbo_ssd;
    p.ring_bytes = (ram_free_for_experts >= 6 * GiB) ? 1024 * MiB : 512 * MiB;
    p.ring_slots = std::max<int>(2 * p.io_qd + 8, static_cast<int>(p.ring_bytes / std::max<uint64_t>(1, rt.max_slab)));
    p.ring_bytes = static_cast<uint64_t>(p.ring_slots) * rt.max_slab;
    const uint64_t warm_budget = ram_free_for_experts > p.ring_bytes + 256 * MiB ? ram_free_for_experts - p.ring_bytes - 256 * MiB : 0;
    const int total_ranks = rt.ranks_fitting(p.vram_prefix_bytes + warm_budget);
    p.ram_ranks = std::max(0, total_ranks - p.vram_ranks);
    p.ram_prefix_bytes = rt.bytes_of_ranks(total_ranks) - p.vram_prefix_bytes;
    p.ssd_bytes = rt.total - p.vram_prefix_bytes - p.ram_prefix_bytes;
    p.ram_total_planned = p.host_fixed + p.ring_bytes + p.ram_prefix_bytes;
    p.ok = true;
    if (p.ssd_bytes == 0) p.notes.push_back("everything fits the card and the RAM: Mode C degenerates to Mode B (no SSD reads)");
    return p;
}

// --mtp-auto: does the MTP sidecar (the speculative drafter) pay on this card, so that it is worth its prefill chunks and its pool slots?  Measured rows (2026-12-02, plain vs MTP, greedy, real Ling-3.2-Air):
//   RTX 5090, PCIe 5.0 x16, 32 GB, tier B: +11 % decode (short prompts 102 -> 113 tok/s, 4K 96 -> 104); RTX 3090, PCIe 4.0 x16 (24.4 GB/s measured), tier B: the controller sits at 1.00 tokens per verify,
//   decode unchanged, prefill 947 against 1042 tok/s at 4K and 89 fewer slots; RTX 4090 (PCIe 4.0 x16): acceptance 0; RTX 5080 16 GB: -3.4 %; RTX 5060 Ti 16 GB (PCIe 4.0 x8): -3 %.
// The tiers decode at the host-to-device link's speed (about 0.3 GB of expert slabs per token): a verify of several rows touches more distinct experts, so the drafter only wins when the link has the room, i.e.
// on a PCIe 5.0 x16 class card (45-50 GB/s practical); with everything resident (tier A) and on unified memory there is no link to wait for.  Tier C reads the SSD: never.
constexpr double kMtpAutoMinLinkGbps = 32.0;   // between PCIe 4.0 x16 (24.4 GB/s measured) and PCIe 5.0 x16 (45+ GB/s)
// Tier B also needs a big enough card pool: a verify batch of 2 tokens needs the experts of both tokens and consecutive tokens share only about 19 % of their expert uses, so with an LRU pool the misses of a
// 2-row verify are 2.0x those of one row (cache simulation on 2810 real decode tokens, L32-MID2): 1.8 tokens per verify then run at 0.90x on a link-bound card.  MTP only pays when the GPU, not the link, limits
// the step, i.e. from a hit rate of about 90 %.  Measured: RTX 5090 (PCIe 5.0, 5466 slots) +4..11 %; RTX 5070 Ti (PCIe 5.0, 2413 slots) -0.7 %, 12 GB emulation (1485 slots) -2.4 %; RTX 4090 / 3090 (PCIe 4.0,
// about 4000 slots) never; AMD R9700 (PCIe 4.0 at 24-26 GB/s, 5958 slots): MTP wins +11..14 % (L32-PREFILL: 4K decode 38.6 against 33.8, 32K 36.3 against 32.8; L32-HIP short set about 58 with K=1), so with a big
// pool the link speed is not what decides: the pool size is.  No point between 4076 and 5466 slots: 4500 (22 % of the 20480 routed experts) is the conservative side of the cut.  With the pool size known the link
// only has to clear a floor (PCIe 3.0 x16 measures about 12 GB/s: no measurement of a big pool there); without it the old link-only rule (>= 32 GB/s) applies.
constexpr int kMtpAutoMinCardExperts = 4500;
constexpr double kMtpAutoMinLinkWithPoolGbps = 16.0;
inline bool mtp_auto_pays(TierMode mode, bool unified, double h2d_gbps, std::string* why = nullptr, int card_experts = -1, int min_card_experts = kMtpAutoMinCardExperts) {
    auto say = [&](const char* s) { if (why) *why = s; };
    if (unified) { say("unified memory: no link to wait for"); return true; }
    if (mode == TierMode::A) { say("all experts resident: no link to wait for"); return true; }
    if (mode == TierMode::C) { say("the SSD tier is slower than any drafter gain"); return false; }
    if (h2d_gbps <= 0.0) { say("the host-to-device link could not be measured"); return false; }
    if (card_experts >= 0) {   // the pool size is known: it decides (see above), the link only has to clear a floor
        if (card_experts < min_card_experts) { say("tier B with fewer than 4500 experts on the card: a 2-token verify misses twice as much as one token"); return false; }
        if (h2d_gbps < kMtpAutoMinLinkWithPoolGbps) { say("tier B over a link below 16 GB/s: not measured with a big pool"); return false; }
        say("tier B with a big card pool (>= 4500 experts): the GPU, not the link, limits the step");
        return true;
    }
    if (h2d_gbps >= kMtpAutoMinLinkGbps) { say("the host-to-device link has room (>= 32 GB/s)"); return true; }
    say("tier B over a link below 32 GB/s: the controller never finds a gain");
    return false;
}

}  // namespace strata::ling32
