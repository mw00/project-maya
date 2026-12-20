// include/strata/ling32/ling32_tier.hpp - counters of the memory tiers (P2).
//
// Mode A keeps every slab on the card and never sees this.  In Mode B / C the engine asks an ExpertProvider (Ling32Engine::ExpertProvider, see ling32_engine.hpp; the
// implementation is ExpertStore, ling32_tier_store.hpp) where the experts of a layer are, after the TRUE router ran (a per-layer host sync: the host needs the 8 ids of each
// token), and gets a device table of slab addresses the MoE kernels read through (moe_gemv_kernel's `slab_ptrs`).  The store is also the DemandSink: the lookahead
// predictions of the engine (k = 2 / 4 layers ahead) arrive through it and drive its prefetching.  The arithmetic does not depend on where a slab lives, so the three
// modes produce identical bits.
#pragma once

#include <cstdint>
#include <string>

namespace strata::ling32 {

struct TierStats {
    uint64_t forwards = 0, tokens = 0, layers = 0, pairs = 0, uniq = 0;
    // where each distinct (layer, expert) a layer needed was found
    uint64_t hit_vram = 0;          // hot prefix on the card
    uint64_t hit_dyn_pf = 0;        // a slot a lookahead prefetch had filled (the prefetch hit)
    uint64_t hit_dyn_late = 0;      // ... of which the copy had not finished yet (the compute stream waited on its event)
    uint64_t hit_dyn_reuse = 0;     // a slot filled by an earlier demand load (temporal reuse)
    uint64_t miss_zc_host = 0;      // not on the card: read in place from pinned RAM by the kernel
    uint64_t miss_zc_ssd = 0;       // read from the SSD into the ring, read in place from there
    uint64_t miss_stage_host = 0;   // copied from pinned RAM into a slot on the compute stream
    uint64_t miss_stage_ssd = 0;    // SSD -> ring -> slot
    uint64_t ring_hit = 0;          // a prefetched read was already in (or on its way into) the ring
    uint64_t passes_extra = 0;      // extra passes: layers that did not fit the slots / ring at once
    // bytes
    uint64_t b_h2d_prefetch = 0, b_h2d_demand = 0, b_zc = 0, b_ssd_prefetch = 0, b_ssd_demand = 0, b_vram_prefix = 0;
    // prefetch
    uint64_t pf_requests = 0, pf_stale = 0, pf_issued_h2d = 0, pf_issued_ssd = 0, pf_skipped_resident = 0, pf_no_slot = 0, pf_evicted_unused = 0, pf_promoted = 0;
    // time the compute thread spent in the store
    double wait_ssd_s = 0, wait_event_s = 0, plan_s = 0, sync_s = 0;
    double load_s = 0;              // the start-up fill of the card and the pinned RAM
    uint64_t ssd_reads = 0;
    // coverage of the true top-8 of a DECODE layer by the predicted list that had arrived before the layer's routing (index 0: k = 2, 1: k = 4, 2: k = 1), at the top 4 / 8 / 10 / 16 / 24
    static constexpr int kCovW[5] = {4, 8, 10, 16, 24};
    double cov_hit[3][5] = {}, cov_nr_hit[3][5] = {};   // experts found, of all true experts / of the true experts NOT in the card prefix
    uint64_t cov_true[3] = {}, cov_nr_true[3] = {}, cov_n[3] = {};   // true experts counted, of which not in the prefix; layers counted
    double lead_ms[3] = {};         // summed time between a prediction's arrival and the routing of its layer
    uint64_t lead_n[3] = {};
    uint64_t hint_marked = 0, pf_inflight_skips = 0;
    uint64_t ssd_layer_dem[64] = {};   // demand SSD reads per layer (statistics)
    uint64_t ad_promos = 0, ad_promo_bytes = 0, ad_dropped = 0, ad_drop_ring = 0, ad_drop_spare = 0, ad_drop_score = 0, ad_qfull = 0;   // adaptive warm tier: promotions, bytes, candidates dropped (why)
    // STRATA_L32_PF_COV=1: ceiling of an ADAPTIVE warm tier: uses of experts outside the card prefix, by where the static tiers keep them and by a usage-counted tier of the same size (decay 0.99 / 0.998 per token)
    uint64_t ad_uses = 0, ad_static_ram = 0, ad_adapt[2] = {}, ad_ssd_uses = 0, ad_ssd_rep[3] = {};   // ad_ssd_rep: SSD-resident uses that were used before within 64 / 256 / 1024 tokens (at least twice)
    // STRATA_L32_PF_COV=1: coverage of the experts of a decode / verify layer that are NOT in the card prefix, by the previous forward of the same layer ("history") and by the top 8 / 16 / 24 / 32 of the union of the
    // predicted lists of the batch rows; buckets: 0 one token, 1 two or three tokens, 2 four to sixteen
    uint64_t pc_n[3] = {}, pc_true[3] = {}, pc_hist[3] = {}, pc_both[3] = {}, pc_pred[3][4] = {};
    // read latency as the worker sees it (submit to the completion being processed), demand / prefetch reads, and the time the worker spends in the prefetch handler
    double rd_lat_dem_s = 0, rd_lat_pf_s = 0, handle_s = 0;
    uint64_t rd_n_dem = 0, rd_n_pf = 0, handle_n = 0;
    // CPU co-execution of cold misses (decode layers): experts computed by the CPU, and the time the compute thread waited for the CPU gu / dn / the activation read-back
    uint64_t cpu_experts = 0, cpu_layers = 0;
    double cpu_wait_gu_s = 0, cpu_wait_dn_s = 0, cpu_sync_s = 0;
    // --turbo-ssd (opt-in, NOT exact): SSD-resident experts skipped because the covered routing mass was already >= the threshold; layers with a skip; the summed covered mass of those layers
    uint64_t turbo_skipped = 0, turbo_layers = 0, turbo_decode_layers = 0;
    double turbo_mass_sum = 0;
};

}  // namespace strata::ling32
