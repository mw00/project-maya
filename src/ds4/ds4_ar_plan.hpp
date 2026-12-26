#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace maya::ds4 {

inline size_t ar_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline bool ds4_ar_dma_env() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_AR_DMA");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline bool ds4_ar_f16_env() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_AR_F16");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

inline int ds4_ar_zc_max_env() {
    static const int v = [] {
        const char* e = std::getenv("DS4_AR_ZC");
        return e != nullptr ? std::atoi(e) : 4;
    }();
    return v;
}

enum class ChunkArTransport {
    kNone = 0,
    kPeer,
    kHost,
    kDmaF32,
    kDmaF16Zc,
    kDmaF16Stage,
    kGeneric,
};

struct ChunkArConfig {
    int nm = 1;
    bool dma = true;
    bool peer_arb_on = false;
    bool has_hred = false;
    bool has_sums = false;
    bool has_bflags = false;
    bool ar_f16 = true;
    int zc_max = 4;
};

inline ChunkArTransport chunk_ar_transport(const ChunkArConfig& cfg) {
    if (cfg.nm <= 1) return ChunkArTransport::kNone;
    if (cfg.peer_arb_on) return ChunkArTransport::kPeer;
    if (cfg.dma && cfg.has_hred) return ChunkArTransport::kHost;
    if (cfg.dma && cfg.nm > 2 && cfg.has_sums && cfg.has_bflags) {
        if (!cfg.ar_f16) return ChunkArTransport::kDmaF32;
        const int zc_lim = std::min(8, cfg.zc_max);
        return cfg.nm <= zc_lim ? ChunkArTransport::kDmaF16Zc : ChunkArTransport::kDmaF16Stage;
    }
    return ChunkArTransport::kGeneric;
}

// Exact byte footprint written inside the device scratch buffer (c.y) by one chunk all-reduce of n_floats elements.
// For staging-copy DMA (when zero-copy is unavailable), includes own[n4] plus peers[nm][ceil(n4 / nm)] of uint2 (8B).
inline size_t chunk_ar_scratch_raw_bytes(const ChunkArConfig& cfg, size_t n_floats) {
    if (n_floats == 0) return 0;
    const size_t n4 = (n_floats + 3u) / 4u;
    switch (chunk_ar_transport(cfg)) {
        case ChunkArTransport::kHost:
        case ChunkArTransport::kDmaF16Zc:
            return 8u * n4;
        case ChunkArTransport::kDmaF16Stage: {
            const size_t nm = (size_t) std::max(1, cfg.nm);
            const size_t cq = (n4 + nm - 1u) / nm;
            return 8u * (n4 + nm * cq);
        }
        case ChunkArTransport::kNone:
        case ChunkArTransport::kPeer:
        case ChunkArTransport::kDmaF32:
        case ChunkArTransport::kGeneric:
            return 0;
    }
    return 0;
}

// 256-byte aligned scratch reservation for one all-reduce slot (with 128-byte guard padding).
inline size_t chunk_ar_slot_bytes(const ChunkArConfig& cfg, size_t n_floats) {
    const size_t raw = chunk_ar_scratch_raw_bytes(cfg, n_floats);
    return raw > 0 ? ar_align256(raw + 128u) : 0u;
}

// Total reservation inside c.y across full-duplex slots (only host-reducer transport uses multi-slot full duplex).
inline size_t chunk_ar_reserve_bytes(const ChunkArConfig& cfg, size_t n_floats, int fd_slots) {
    const size_t slot = chunk_ar_slot_bytes(cfg, n_floats);
    if (slot == 0) return 0;
    const int n_slots = (chunk_ar_transport(cfg) == ChunkArTransport::kHost && fd_slots >= 2) ? fd_slots : 1;
    return (size_t) n_slots * slot;
}

inline bool chunk_ar_can_place_after(size_t reserve_bytes, size_t need_bytes, size_t y_bytes) {
    return reserve_bytes <= y_bytes && need_bytes <= (y_bytes - reserve_bytes);
}

inline int chunk_ar_remaining_rows(size_t reserve_bytes, size_t row_bytes, size_t y_bytes) {
    if (reserve_bytes >= y_bytes || row_bytes == 0) return 0;
    return (int) ((y_bytes - reserve_bytes) / row_bytes);
}

struct MoeSlabMember {
    bool mma_ok = false;
    int fmt = 0;
    int n_cls = 1;
    bool flow = false;
    bool has_ar_s = false;
    bool has_row_w = false;
    bool has_h16 = false;
    bool xsum = false;
    bool has_ring = false;
    int ring_n = 0;
    int ring_parts = 0;
    int chunk_cap = 0;
    int bounds_cap = 4096;
};

struct MoeSlabGroupCfg {
    int moe_slab_mode = 0;
    int moe_slab_pct = -1;
    int fused_moe_acc = -1;
    bool overlap = true;
    bool hip_build = false;
    bool rhp_any = false;
    bool hpp_any = false;
    bool cpu_ok_any = false;
    bool dump_active = false;
    int T = 0;
    int D = 0;
    int n_vs = 0;
    int nh_stream = 0;
};

struct MoeSlabPlan {
    bool use_slab = false;
    std::vector<int> s0;
    std::vector<int> na;
    int ar_count = 1;
    std::vector<int> ar_elems;
};

// Group-wide MoE slab-AR agreement across all members of a TP group.
// Covers device capability (mma_ok), weight layout, temporary space, and ring batch fit.
// If any member declines, every member issues a single full-chunk all-reduce.
inline MoeSlabPlan plan_group_moe_slab_ar(const MoeSlabGroupCfg& cfg, const MoeSlabMember* members, int nm) {
    MoeSlabPlan plan;
    plan.use_slab = false;
    plan.ar_count = 1;
    plan.ar_elems = {cfg.T * cfg.D};
    if (cfg.hip_build || cfg.moe_slab_mode < 2 || cfg.fused_moe_acc == 0 || !cfg.overlap || nm <= 2 ||
        cfg.T < 3072 || cfg.rhp_any || cfg.hpp_any || cfg.cpu_ok_any || cfg.dump_active || members == nullptr)
        return plan;
    const size_t bounds_need = (size_t) cfg.moe_slab_mode * (size_t) (cfg.n_vs + 1);
    for (int m = 0; m < nm; ++m) {
        const MoeSlabMember& mem = members[m];
        if (!mem.mma_ok || mem.fmt != 0 || mem.n_cls > 1 || mem.flow || !mem.has_ar_s || !mem.has_row_w ||
            !mem.has_h16 || mem.xsum || cfg.T > mem.chunk_cap || bounds_need > (size_t) mem.bounds_cap)
            return plan;
        if (cfg.nh_stream > 0) {
            if (!mem.has_ring || mem.ring_n <= 0 || mem.ring_parts <= 0) return plan;
            const int B = std::max(1, mem.ring_n / mem.ring_parts);
            const int nb = (cfg.nh_stream + B - 1) / B;
            if (nb > mem.ring_parts) return plan;
        }
    }
    if (cfg.moe_slab_mode == 4 && cfg.T >= 4096) {
        const int n0 = (cfg.T * 7 / 16) & ~63;
        const int n1 = (cfg.T * 9 / 32) & ~63;
        const int n2 = (cfg.T * 5 / 32) & ~63;
        const int n3 = cfg.T - n0 - n1 - n2;
        plan.s0 = {0, n0, n0 + n1, n0 + n1 + n2};
        plan.na = {n0, n1, n2, n3};
    } else if (cfg.moe_slab_mode >= 3) {
        const int n0 = (cfg.T / 2) & ~63;
        const int n1 = (cfg.T * 5 / 16) & ~63;
        const int n2 = cfg.T - n0 - n1;
        plan.s0 = {0, n0, n0 + n1};
        plan.na = {n0, n1, n2};
    } else {
        const int eff_pct = cfg.moe_slab_pct > 0 ? cfg.moe_slab_pct : 62;
        const int n0 = std::max(64, std::min(cfg.T - 64, ((cfg.T * eff_pct / 100) + 31) & ~63));
        const int n1 = cfg.T - n0;
        plan.s0 = {0, n0};
        plan.na = {n0, n1};
    }
    plan.use_slab = true;
    plan.ar_count = (int) plan.na.size();
    plan.ar_elems.clear();
    plan.ar_elems.reserve(plan.na.size());
    for (int na : plan.na) plan.ar_elems.push_back(na * cfg.D);
    return plan;
}

// Allocation locality for chunk all-reduce flag arrays (tracks whether CPU memset is legal).
enum class ArMemKind {
    kHostMapped = 0,
    kDeviceOnly = 1,
};

struct ArChunkFlagPolicy {
    bool has_host_reducer = false;
    bool is_chunk_flags = false;
    bool is_chunk_bflags = false;
};

// HostReducer accesses chunk flag arrays directly from CPU threads for its full lifetime.
// Keep both chunk flag arrays host-mapped whenever a host reducer is active so every participant
// and recovery path shares the exact same live host-mapped pointer.
inline bool p2p_can_relocate_buffer(const ArChunkFlagPolicy& pol) {
    if (pol.has_host_reducer && (pol.is_chunk_flags || pol.is_chunk_bflags)) return false;
    return true;
}

enum class FlagClearOp {
    kNone = 0,
    kHostMemset,
    kDeviceMemset,
};

inline FlagClearOp choose_flag_clear_op(const void* ptr, ArMemKind kind) {
    if (ptr == nullptr) return FlagClearOp::kNone;
    return kind == ArMemKind::kDeviceOnly ? FlagClearOp::kDeviceMemset : FlagClearOp::kHostMemset;
}

// Group-wide opt-in CPU prefill participation and speculative expert cutoff agreement.
// Evaluated deterministically across all members so unequal rings or ring partition counts
// never split CPU participation, skip masks, or event sequences across ranks.
struct CpuPrefillMember {
    bool flow = false;
    bool has_stage = false;
    bool rhp = false;
    int chunk_cap = 0;
    int ring_n = 0;
    int ring_parts = 4;
    size_t cold = 0;
    size_t n_layers = 0;
};

struct CpuPrefillGroupCfg {
    bool has_cpre = false;
    bool has_hred = false;
    bool has_bflags = false;
    bool peer_arb_on = false;
    bool layer_exl3_ok = false;
    bool layer_gguf_ok = false;
    bool direct_gpu_join = false;
    int cpu_env = 0;
    int moe_slab_mode = 0;
    int min_uncached = 128;
    int sur = 1536;
    bool skip_heat = true;
    bool spec_head = true;
    int spec_cap = 0;
    int yc_n = 0;
    int n_host = 0;
    int chunk_T = 0;
    int T = 0;
};

struct CpuPrefillGroupPlan {
    bool use_cpu = false;
    int j_min = 0;
};

inline CpuPrefillGroupPlan plan_group_cpu_prefill(const CpuPrefillGroupCfg& cfg, const CpuPrefillMember* members,
                                                  int nm) {
    CpuPrefillGroupPlan plan;
    plan.use_cpu = false;
    plan.j_min = cfg.yc_n;
    const bool transport_ok = cfg.direct_gpu_join ||
                              (cfg.has_hred && cfg.has_bflags && !cfg.peer_arb_on && nm > 2);
    const bool layer_ok = cfg.layer_exl3_ok || cfg.layer_gguf_ok;
    if (!cfg.has_cpre || !transport_ok || !layer_ok ||
        cfg.cpu_env == 0 || nm < 1 || nm > 16 || cfg.T < 256 || members == nullptr)
        return plan;
    if (cfg.cpu_env == 1 && cfg.moe_slab_mode >= 2 && cfg.T >= 3072 && cfg.yc_n > 0 &&
        cfg.n_host - cfg.yc_n < cfg.min_uncached)
        return plan;
    const int skip_T = cfg.chunk_T > 0 ? cfg.chunk_T : cfg.T;
    int max_spec_cutoff = 0;
    for (int m = 0; m < nm; ++m) {
        const CpuPrefillMember& mem = members[m];
        if (mem.flow || (!cfg.layer_gguf_ok && mem.has_stage) || mem.rhp || cfg.T > mem.chunk_cap || mem.ring_parts <= 0) return plan;
        const bool shallow = cfg.sur > 0 && mem.n_layers > 0 &&
                             ((size_t) mem.ring_n * 2u * mem.n_layers < mem.cold ||
                              (cfg.skip_heat && !mem.has_stage && !mem.flow && mem.cold > 0));
        const bool few = skip_T <= cfg.sur;
        const bool skips = shallow || few;
        if (!skips) return plan;
        const bool spec = cfg.spec_head && shallow && !few && !mem.has_stage;
        if (spec && cfg.yc_n == 0) {
            const int batch = std::max(0, mem.ring_n / mem.ring_parts);
            const int lim = cfg.spec_cap > 0 ? std::min(mem.ring_n, cfg.spec_cap * batch) : mem.ring_n;
            max_spec_cutoff = std::max(max_spec_cutoff, lim);
        }
    }
    plan.use_cpu = true;
    plan.j_min = cfg.yc_n > 0 ? cfg.yc_n : max_spec_cutoff;
    return plan;
}

// GGUF flow all-reduce transport selection.
// When a host reducer (or peer chunk transport) is active, generic G.arb.data / G.arb.sums
// are not allocated; route through chunk_allreduce so generic allreduce never sees null buffers.
enum class FlowArRoute {
    kNone = 0,
    kChunkAllreduce,
    kGenericAllreduce,
};

struct FlowArConfig {
    int nm = 1;
    bool flow_ar_dma = false;
    bool dma = true;
    bool has_hred = false;
    bool peer_arb_on = false;
    bool has_arb_data = false;
    bool has_arb_sums = false;
};

inline FlowArRoute choose_flow_ar_route(const FlowArConfig& cfg) {
    if (cfg.nm <= 1) return FlowArRoute::kNone;
    if ((cfg.dma && cfg.has_hred) || cfg.peer_arb_on || !cfg.has_arb_data) return FlowArRoute::kChunkAllreduce;
    if (cfg.flow_ar_dma && cfg.nm > 2) return FlowArRoute::kChunkAllreduce;
    return FlowArRoute::kGenericAllreduce;
}

}  // namespace maya::ds4
