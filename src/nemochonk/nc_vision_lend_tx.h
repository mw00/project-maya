// Project Maya - nemochonk
//
// Shared production transaction state machine for on-demand Vision VRAM lending and MoE expert
// restoration. Included directly by both nc_gpu_backend.cu and test_vision_vram_lend.cpp so unit
// tests exercise the real eligibility, budget, slot-identity snapshot, rollback, table rebasing,
// graph invalidation, demotion, residency accounting, and fatal corruption latch paths.
#pragma once

#include "nc_vision.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace nc {

enum class VisionOpsResult {
    Ok = 0,
    Oom = 1,
    RuntimeError = 2,
};

enum class VisionDemoteMode {
    None = 0,         // Excluded from lending: no proven executable recovery path across all T
    CpuMoeAllT = 1,   // CPU MoE handles tier-1 experts on both small decode and large prefill
    HostStage = 2,    // Host-staged GPU path (SYCL) reads backing_up_h / backing_dn_h on all T
    HipSdmaAllT = 3,  // Discrete HIP SDMA reads backing_up_h / backing_dn_h on all T (no SSD ring)
    MappedHost = 4,   // CUDA/HIP direct mapped host memory via host registration (tabled layer)
};

enum class VisionLendReleaseStatus {
    NoOp = 0,
    RestoredFull = 1,
    RestoredWithDemotion = 2,
    Corrupted = 3,
};

struct VisionLendHostBuf {
    uint8_t * ptr = nullptr;
    void (*free_fn)(uint8_t *) = nullptr;

    VisionLendHostBuf() noexcept = default;
    VisionLendHostBuf(uint8_t * p, void (*fn)(uint8_t *) = nullptr) noexcept : ptr(p), free_fn(fn) {}
    ~VisionLendHostBuf() noexcept { reset(); }

    VisionLendHostBuf(const VisionLendHostBuf &) = delete;
    VisionLendHostBuf & operator=(const VisionLendHostBuf &) = delete;

    VisionLendHostBuf(VisionLendHostBuf && o) noexcept : ptr(o.ptr), free_fn(o.free_fn) {
        o.ptr = nullptr;
        o.free_fn = nullptr;
    }
    VisionLendHostBuf & operator=(VisionLendHostBuf && o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            free_fn = o.free_fn;
            o.ptr = nullptr;
            o.free_fn = nullptr;
        }
        return *this;
    }

    uint8_t * get() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }

    void reset() noexcept {
        if (ptr != nullptr) {
            uint8_t * p = ptr;
            void (*fn)(uint8_t *) = free_fn;
            ptr = nullptr;
            free_fn = nullptr;
            if (fn != nullptr) {
                try {
                    fn(p);
                } catch (...) {
                }
            } else {
                delete[] p;
            }
        }
    }
};

struct VisionLendDevicePolicy {
    int      di                     = -1;
    bool     repeatable             = false;
    bool     integrated             = false;
    bool     uma_direct             = false;
    bool     uma_shares_ram         = false;
    uint64_t uma_dedicated_free     = 0;
    bool     backend_corrupted      = false;
    uint64_t host_mem_total         = 0;
    uint64_t host_mem_avail         = 0;
    uint64_t host_commit_avail      = std::numeric_limits<uint64_t>::max();
    uint64_t retained_backup_bytes  = 0;
    uint64_t max_retained_plus_lend = std::numeric_limits<uint64_t>::max();
    uint64_t min_host_reserve_bytes = uint64_t{512} << 20;
    uint64_t max_host_reserve_bytes = uint64_t{1} << 30;
};

struct VisionLendLayerView {
    uint32_t         layer_idx       = 0;
    int              di              = -1;
    bool             is_moe          = false;
    bool             is_mtp          = false;
    bool             is_tp           = false;
    bool             is_full         = false;
    bool             has_helper      = false;
    bool             has_rhelper     = false;
    bool             has_host_stage  = false;
    bool             cpu_in_place    = false;
    int              ram_n_parts     = 0;
    VisionDemoteMode demote_mode     = VisionDemoteMode::None;
    uint32_t         n_exp           = 0;
    uint64_t         up_stride       = 0;
    uint64_t         dn_stride       = 0;

    uint8_t ** up_vram_d    = nullptr;
    uint8_t ** dn_vram_d    = nullptr;
    uint32_t * n_vram_slots = nullptr;
    uint32_t * n_vram       = nullptr;
    uint32_t * n_ram        = nullptr;
    bool *     has_ssd      = nullptr;

    void * up_table_d     = nullptr;
    void * dn_table_d     = nullptr;
    void * up_table_dec_d = nullptr;
    void * dn_table_dec_d = nullptr;
    void * exp_tier_d     = nullptr;

    std::vector<const uint8_t *> * up_ptrs_h             = nullptr;
    std::vector<const uint8_t *> * dn_ptrs_h             = nullptr;
    std::vector<const uint8_t *> * up_ptrs_dec_h         = nullptr;
    std::vector<const uint8_t *> * dn_ptrs_dec_h         = nullptr;
    std::vector<const uint8_t *> * rhelper_backup_up_h   = nullptr;
    std::vector<const uint8_t *> * rhelper_backup_dn_h   = nullptr;
    std::vector<uint8_t> *         rhelper_backup_tier_h = nullptr;
    std::vector<const uint8_t *> * backing_up_h          = nullptr;
    std::vector<const uint8_t *> * backing_dn_h          = nullptr;
    std::vector<uint8_t> *         exp_tier              = nullptr;
    std::vector<uint8_t> *         backing_tier          = nullptr;
    std::vector<int32_t> *         slot_eid              = nullptr;
    std::vector<int32_t> *         vram_slot_eid         = nullptr;
    std::vector<int32_t> *         eid_slot              = nullptr;
    std::vector<int32_t> *         vram_slot_of          = nullptr;
    std::vector<int32_t> *         ram_slot_of           = nullptr;

    // Single-window resident hit counters (only one comparable source is consulted per layer).
    const uint64_t *              exp_counts_row = nullptr;
    const std::vector<uint32_t> * exp_hits       = nullptr;
    const std::vector<uint32_t> * exp_score_h    = nullptr;
};

struct VisionLendStateTracker {
    std::vector<std::pair<int, uint8_t *>> * allocs             = nullptr;
    uint64_t *                               local_alloc_bytes  = nullptr;
    std::vector<VisionLendHostBuf> *         retained_host_bufs = nullptr;
    std::vector<void *> *                    host_reg_ptrs      = nullptr;

    bool owns_alloc(int di, const uint8_t * p) const noexcept {
        if (!allocs || !p) { return false; }
        for (const auto & kv : *allocs) {
            if (kv.first == di && kv.second == p) { return true; }
        }
        return false;
    }

    bool erase_alloc(int di, const uint8_t * p) noexcept {
        if (!allocs || !p) { return false; }
        for (auto it = allocs->begin(); it != allocs->end(); ++it) {
            if (it->first == di && it->second == p) {
                allocs->erase(it);
                return true;
            }
        }
        return false;
    }
};

struct VisionLendOps {
    std::function<VisionOpsResult(int di)>                                                    set_device;
    std::function<VisionOpsResult(int di)>                                                    sync_device_all_streams;
    std::function<uint8_t *(size_t bytes)>                                                    alloc_host;
    void (*free_host)(uint8_t * ptr)                                                          = nullptr;
    std::function<VisionOpsResult(int di, size_t bytes, uint8_t *& out_ptr)>                  malloc_dev;
    std::function<VisionOpsResult(int di, uint8_t * ptr)>                                     free_dev;
    std::function<VisionOpsResult(int di, void * dst_h, const void * src_d, size_t bytes)>    memcpy_d2h;
    std::function<VisionOpsResult(int di, void * dst_d, const void * src_h, size_t bytes)>    memcpy_h2d_payload;
    std::function<VisionOpsResult(int di, void * dst_d, const void * src_h, size_t bytes,
                                  const char * table_tag)>                                    memcpy_h2d_table;
    std::function<VisionOpsResult(int di, void * host_ptr, size_t bytes, uint8_t *& dev_ptr)> host_register_mapped;
    std::function<void(int di, void * host_ptr)>                                              host_unregister;
    std::function<void()>                                                                     drop_all_graphs;
    std::function<void(const uint8_t * old_ptr, uint8_t * new_ptr)>                           rebase_raw_cache;
    std::function<void(const VisionLendLayerView & lv, uint64_t demoted_vram_bytes,
                       uint32_t live_demoted_experts)>                                        on_permanent_demotion;
    std::function<void(uint64_t retained_bytes)>                                              on_host_backup_retained;
    std::function<void(const char * reason)>                                                  on_corrupted;
};

struct VisionLentLayerRecord {
    VisionLendLayerView  layer;
    uint8_t *            orig_up_d      = nullptr;
    uint8_t *            orig_dn_d      = nullptr;
    size_t               up_bytes       = 0;
    size_t               dn_bytes       = 0;
    uint32_t             n_vram_slots   = 0;
    bool                 up_freed       = false;
    bool                 dn_freed       = false;
    std::vector<int32_t> slot_to_eid;
    VisionLendHostBuf    host_up;
    VisionLendHostBuf    host_dn;
};

struct VisionLendTransaction {
    int                                di             = -1;
    bool                               repeatable     = false;
    size_t                             borrowed_bytes = 0;
    std::vector<VisionLentLayerRecord> lent;
};

struct VisionLendReleaseSummary {
    VisionLendReleaseStatus status           = VisionLendReleaseStatus::NoOp;
    uint64_t                restored_experts = 0;
    uint64_t                total_experts    = 0;
    uint64_t                demoted_layers   = 0;
    bool                    addr_changed     = false;
    bool                    graphs_dropped   = false;
};

namespace detail {

inline bool ptr_in_range(const uint8_t * p, const uint8_t * base, size_t bytes) noexcept {
    if (!p || !base || bytes == 0u) { return false; }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uintptr_t b    = reinterpret_cast<uintptr_t>(base);
    return addr >= b && static_cast<size_t>(addr - b) < bytes;
}

inline bool ptr_to_slot(const uint8_t * p, const uint8_t * base, size_t bytes, uint64_t stride,
                        uint32_t & slot_out) noexcept {
    if (!ptr_in_range(p, base, bytes) || stride == 0u) { return false; }
    const uintptr_t diff = reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(base);
    if ((static_cast<uint64_t>(diff) % stride) != 0u) { return false; }
    slot_out = static_cast<uint32_t>(static_cast<uint64_t>(diff) / stride);
    return true;
}

inline VisionOpsResult call_set_device(const VisionLendOps & ops, int di) noexcept {
    if (!ops.set_device) { return VisionOpsResult::Ok; }
    try {
        return ops.set_device(di);
    } catch (...) {
        return VisionOpsResult::RuntimeError;
    }
}

inline VisionOpsResult call_sync_all(const VisionLendOps & ops, int di) noexcept {
    if (!ops.sync_device_all_streams) { return VisionOpsResult::Ok; }
    try {
        return ops.sync_device_all_streams(di);
    } catch (...) {
        return VisionOpsResult::RuntimeError;
    }
}

inline uint8_t * call_alloc_host(const VisionLendOps & ops, size_t bytes) noexcept {
    try {
        if (ops.alloc_host) { return ops.alloc_host(bytes); }
        return new (std::nothrow) uint8_t[bytes];
    } catch (...) {
        return nullptr;
    }
}

inline VisionOpsResult call_malloc_dev(const VisionLendOps & ops, int di, size_t bytes, uint8_t *& out) noexcept {
    out = nullptr;
    if (!ops.malloc_dev) { return VisionOpsResult::RuntimeError; }
    try {
        return ops.malloc_dev(di, bytes, out);
    } catch (...) {
        out = nullptr;
        return VisionOpsResult::RuntimeError;
    }
}

inline VisionOpsResult call_free_dev(const VisionLendOps & ops, int di, uint8_t * ptr) noexcept {
    if (!ptr) { return VisionOpsResult::Ok; }
    if (!ops.free_dev) { return VisionOpsResult::RuntimeError; }
    try {
        return ops.free_dev(di, ptr);
    } catch (...) {
        return VisionOpsResult::RuntimeError;
    }
}

inline VisionOpsResult call_memcpy_d2h(const VisionLendOps & ops, int di, void * dst, const void * src,
                                       size_t bytes) noexcept {
    if (!ops.memcpy_d2h) { return VisionOpsResult::RuntimeError; }
    try {
        return ops.memcpy_d2h(di, dst, src, bytes);
    } catch (...) {
        return VisionOpsResult::RuntimeError;
    }
}

inline VisionOpsResult call_memcpy_h2d_payload(const VisionLendOps & ops, int di, void * dst, const void * src,
                                               size_t bytes) noexcept {
    if (!ops.memcpy_h2d_payload) { return VisionOpsResult::RuntimeError; }
    try {
        return ops.memcpy_h2d_payload(di, dst, src, bytes);
    } catch (...) {
        return VisionOpsResult::RuntimeError;
    }
}

inline VisionOpsResult call_memcpy_h2d_table(const VisionLendOps & ops, int di, void * dst, const void * src,
                                             size_t bytes, const char * tag) noexcept {
    if (!ops.memcpy_h2d_table) { return VisionOpsResult::RuntimeError; }
    try {
        return ops.memcpy_h2d_table(di, dst, src, bytes, tag);
    } catch (...) {
        return VisionOpsResult::RuntimeError;
    }
}

inline VisionOpsResult call_host_register(const VisionLendOps & ops, int di, void * host_ptr, size_t bytes,
                                          uint8_t *& dev_ptr) noexcept {
    dev_ptr = nullptr;
    if (!ops.host_register_mapped) { return VisionOpsResult::Oom; }
    try {
        return ops.host_register_mapped(di, host_ptr, bytes, dev_ptr);
    } catch (...) {
        dev_ptr = nullptr;
        return VisionOpsResult::RuntimeError;
    }
}

inline void call_host_unregister(const VisionLendOps & ops, int di, void * host_ptr) noexcept {
    if (!host_ptr || !ops.host_unregister) { return; }
    try {
        ops.host_unregister(di, host_ptr);
    } catch (...) {
    }
}

inline void call_drop_all_graphs(const VisionLendOps & ops) noexcept {
    if (!ops.drop_all_graphs) { return; }
    try {
        ops.drop_all_graphs();
    } catch (...) {
    }
}

inline void call_rebase_raw_cache(const VisionLendOps & ops, const uint8_t * old_p, uint8_t * new_p) noexcept {
    if (!old_p || !ops.rebase_raw_cache) { return; }
    try {
        ops.rebase_raw_cache(old_p, new_p);
    } catch (...) {
    }
}

inline void call_on_corrupted(const VisionLendOps & ops, const char * reason) noexcept {
    if (!ops.on_corrupted) { return; }
    try {
        ops.on_corrupted(reason ? reason : "unrecoverable vision VRAM restore error");
    } catch (...) {
    }
}

inline void retain_item_host_bufs(VisionLentLayerRecord & item, VisionLendStateTracker & tracker,
                                  const VisionLendOps & ops) noexcept {
    uint64_t retained = 0;
    if (item.host_up && tracker.retained_host_bufs &&
        tracker.retained_host_bufs->size() < tracker.retained_host_bufs->capacity()) {
        tracker.retained_host_bufs->push_back(std::move(item.host_up));
        retained += static_cast<uint64_t>(item.up_bytes);
    }
    if (item.host_dn && tracker.retained_host_bufs &&
        tracker.retained_host_bufs->size() < tracker.retained_host_bufs->capacity()) {
        tracker.retained_host_bufs->push_back(std::move(item.host_dn));
        retained += static_cast<uint64_t>(item.dn_bytes);
    }
    if (retained > 0 && ops.on_host_backup_retained) {
        try {
            ops.on_host_backup_retained(retained);
        } catch (...) {
        }
    }
}

}  // namespace detail

inline bool vision_lend_device_allowed(const VisionLendDevicePolicy & pol) noexcept {
    if (pol.di < 0 || pol.backend_corrupted || pol.repeatable) {
        return false;
    }
    if (pol.uma_direct || pol.uma_shares_ram) {
        return false;
    }
    if (pol.integrated && pol.uma_dedicated_free == 0u) {
        return false;
    }
    return true;
}

inline uint64_t vision_lend_host_reserve_bytes(const VisionLendDevicePolicy & pol) noexcept {
    uint64_t reserve = pol.min_host_reserve_bytes;
    if (pol.host_mem_total > 0u) {
        const uint64_t sixteenth = pol.host_mem_total / 16u;
        reserve = std::max<uint64_t>(reserve, std::min<uint64_t>(sixteenth, pol.max_host_reserve_bytes));
    }
    return reserve;
}

inline bool vision_lend_host_headroom_ok(const VisionLendDevicePolicy & pol, size_t planned_bytes) noexcept {
    if (planned_bytes == 0u || pol.host_mem_avail == 0u) {
        return false;
    }
    const uint64_t plan_u64 = static_cast<uint64_t>(planned_bytes);
    const uint64_t reserve  = vision_lend_host_reserve_bytes(pol);
    if (plan_u64 > std::numeric_limits<uint64_t>::max() - reserve) {
        return false;
    }
    const uint64_t need_host = plan_u64 + reserve;
    if (pol.host_mem_avail < need_host || pol.host_commit_avail < need_host) {
        return false;
    }
    if (pol.retained_backup_bytes > std::numeric_limits<uint64_t>::max() - plan_u64) {
        return false;
    }
    if (pol.retained_backup_bytes + plan_u64 > pol.max_retained_plus_lend) {
        return false;
    }
    return true;
}

// Reconstructs the authoritative resident (slot -> eid) mapping from live tables and tiers,
// rejecting any non-tabled, full, TP, helper, in-place-without-RAM, or inconsistent layer.
inline bool vision_snapshot_resident_slots(const VisionLendLayerView & lv,
                                           const VisionLendStateTracker & tracker,
                                           std::vector<int32_t> & out_slot_to_eid,
                                           size_t & out_up_bytes,
                                           size_t & out_dn_bytes) {
    out_slot_to_eid.clear();
    out_up_bytes = 0;
    out_dn_bytes = 0;

    if (!lv.is_moe || lv.is_tp || lv.is_full || lv.has_helper) {
        return false;
    }
    if (lv.demote_mode == VisionDemoteMode::None) {
        return false;
    }
    // Exclude non-host-staged in-place CPU layers lacking RAM partitions (MAYA_NC_MMAP_EXPERTS=1).
    if (lv.cpu_in_place && lv.ram_n_parts == 0 && !lv.has_host_stage) {
        return false;
    }
    if (lv.n_exp == 0u || lv.up_stride == 0u || lv.dn_stride == 0u) {
        return false;
    }
    if (!lv.up_vram_d || !*lv.up_vram_d || !lv.dn_vram_d || !*lv.dn_vram_d || !lv.n_vram_slots) {
        return false;
    }
    const uint32_t nslots = *lv.n_vram_slots;
    if (nslots == 0u || nslots > lv.n_exp) {
        return false;
    }
    if (!lv.up_table_d || !lv.dn_table_d) {
        return false;
    }
    if (!lv.up_ptrs_h || lv.up_ptrs_h->size() != lv.n_exp ||
        !lv.dn_ptrs_h || lv.dn_ptrs_h->size() != lv.n_exp ||
        !lv.exp_tier || lv.exp_tier->size() != lv.n_exp ||
        !lv.backing_up_h || lv.backing_up_h->size() != lv.n_exp ||
        !lv.backing_dn_h || lv.backing_dn_h->size() != lv.n_exp ||
        !lv.backing_tier || lv.backing_tier->size() != lv.n_exp) {
        return false;
    }
    const bool has_dec = (lv.up_table_dec_d != nullptr || lv.dn_table_dec_d != nullptr);
    if (has_dec) {
        if (!lv.up_table_dec_d || !lv.dn_table_dec_d ||
            !lv.up_ptrs_dec_h || lv.up_ptrs_dec_h->size() != lv.n_exp ||
            !lv.dn_ptrs_dec_h || lv.dn_ptrs_dec_h->size() != lv.n_exp) {
            return false;
        }
    }
    const bool has_rh_backup =
        (lv.rhelper_backup_up_h && !lv.rhelper_backup_up_h->empty()) ||
        (lv.rhelper_backup_dn_h && !lv.rhelper_backup_dn_h->empty()) ||
        (lv.rhelper_backup_tier_h && !lv.rhelper_backup_tier_h->empty());
    if (has_rh_backup) {
        if (!lv.rhelper_backup_up_h || lv.rhelper_backup_up_h->size() != lv.n_exp ||
            !lv.rhelper_backup_dn_h || lv.rhelper_backup_dn_h->size() != lv.n_exp ||
            !lv.rhelper_backup_tier_h || lv.rhelper_backup_tier_h->size() != lv.n_exp) {
            return false;
        }
    }
    const uint8_t * up_base = *lv.up_vram_d;
    const uint8_t * dn_base = *lv.dn_vram_d;
    if (!tracker.owns_alloc(lv.di, up_base) || !tracker.owns_alloc(lv.di, dn_base)) {
        return false;
    }
    if (static_cast<size_t>(nslots) > std::numeric_limits<size_t>::max() / static_cast<size_t>(lv.up_stride) ||
        static_cast<size_t>(nslots) > std::numeric_limits<size_t>::max() / static_cast<size_t>(lv.dn_stride)) {
        return false;
    }
    const size_t up_bytes = static_cast<size_t>(nslots) * static_cast<size_t>(lv.up_stride);
    const size_t dn_bytes = static_cast<size_t>(nslots) * static_cast<size_t>(lv.dn_stride);
    if (up_bytes == 0u || dn_bytes == 0u || up_bytes > std::numeric_limits<size_t>::max() - dn_bytes) {
        return false;
    }

    out_slot_to_eid.assign(nslots, -1);
    uint32_t mapped_count = 0;

    for (uint32_t e = 0; e < lv.n_exp; ++e) {
        const uint8_t   tr = (*lv.exp_tier)[e];
        const uint8_t * pu = (*lv.up_ptrs_h)[e];
        const uint8_t * pd = (*lv.dn_ptrs_h)[e];
        if (tr == 0u) {
            uint32_t su = 0, sd = 0;
            if (!detail::ptr_to_slot(pu, up_base, up_bytes, lv.up_stride, su) ||
                !detail::ptr_to_slot(pd, dn_base, dn_bytes, lv.dn_stride, sd) ||
                su != sd || su >= nslots) {
                return false;
            }
            if (out_slot_to_eid[su] != -1) {
                return false;
            }
            out_slot_to_eid[su] = static_cast<int32_t>(e);
            ++mapped_count;
            if (has_dec) {
                const uint8_t * dpu = (*lv.up_ptrs_dec_h)[e];
                const uint8_t * dpd = (*lv.dn_ptrs_dec_h)[e];
                if (dpu != pu || dpd != pd) {
                    return false;
                }
            }
            if (has_rh_backup && (*lv.rhelper_backup_tier_h)[e] == 0u) {
                if ((*lv.rhelper_backup_up_h)[e] != pu || (*lv.rhelper_backup_dn_h)[e] != pd) {
                    return false;
                }
            }
        } else {
            if (detail::ptr_in_range(pu, up_base, up_bytes) ||
                detail::ptr_in_range(pd, dn_base, dn_bytes)) {
                return false;
            }
            if (has_dec) {
                if (detail::ptr_in_range((*lv.up_ptrs_dec_h)[e], up_base, up_bytes) ||
                    detail::ptr_in_range((*lv.dn_ptrs_dec_h)[e], dn_base, dn_bytes)) {
                    return false;
                }
            }
            if (has_rh_backup) {
                const uint8_t   btr = (*lv.rhelper_backup_tier_h)[e];
                const uint8_t * bpu = (*lv.rhelper_backup_up_h)[e];
                const uint8_t * bpd = (*lv.rhelper_backup_dn_h)[e];
                if (btr == 0u) {
                    uint32_t su = 0, sd = 0;
                    if (!detail::ptr_to_slot(bpu, up_base, up_bytes, lv.up_stride, su) ||
                        !detail::ptr_to_slot(bpd, dn_base, dn_bytes, lv.dn_stride, sd) ||
                        su != sd || su >= nslots) {
                        return false;
                    }
                    if (out_slot_to_eid[su] != -1) {
                        return false;
                    }
                    out_slot_to_eid[su] = static_cast<int32_t>(e);
                    ++mapped_count;
                } else {
                    if (detail::ptr_in_range(bpu, up_base, up_bytes) ||
                        detail::ptr_in_range(bpd, dn_base, dn_bytes)) {
                        return false;
                    }
                }
            }
        }
    }

    if (mapped_count == 0u) {
        return false;
    }
    out_up_bytes = up_bytes;
    out_dn_bytes = dn_bytes;
    return true;
}

inline uint64_t vision_score_resident_layer(const VisionLendLayerView & lv,
                                            const std::vector<int32_t> & slot_to_eid) noexcept {
    auto sum_over_resident = [&](auto && get_count) -> uint64_t {
        uint64_t total = 0;
        for (int32_t e : slot_to_eid) {
            if (e < 0 || static_cast<uint32_t>(e) >= lv.n_exp) { continue; }
            if ((*lv.exp_tier)[static_cast<size_t>(e)] != 0u) { continue; }
            const uint64_t add = get_count(static_cast<size_t>(e));
            if (total > std::numeric_limits<uint64_t>::max() - add) {
                return std::numeric_limits<uint64_t>::max();
            }
            total += add;
        }
        return total;
    };
    if (lv.exp_counts_row != nullptr) {
        const uint64_t gpu_total = sum_over_resident([&](size_t e) { return lv.exp_counts_row[e]; });
        if (gpu_total > 0u) {
            return gpu_total;
        }
    }
    if (lv.exp_hits != nullptr && lv.exp_hits->size() == lv.n_exp) {
        return sum_over_resident([&](size_t e) { return static_cast<uint64_t>((*lv.exp_hits)[e]); });
    }
    if (lv.exp_score_h != nullptr && lv.exp_score_h->size() == lv.n_exp) {
        return sum_over_resident([&](size_t e) { return static_cast<uint64_t>((*lv.exp_score_h)[e]); });
    }
    return 0u;
}

inline bool vision_validate_restored_layer(const VisionLentLayerRecord & item,
                                           const uint8_t * new_up,
                                           const uint8_t * new_dn) noexcept {
    const VisionLendLayerView & lv = item.layer;
    const uint32_t nslots = item.n_vram_slots;
    if (!new_up || !new_dn || item.slot_to_eid.size() != nslots) {
        return false;
    }
    if (lv.slot_eid && lv.slot_eid->size() != nslots) { return false; }
    if (lv.vram_slot_eid && lv.vram_slot_eid->size() != nslots) { return false; }
    for (uint32_t j = 0; j < nslots; ++j) {
        const int32_t e = item.slot_to_eid[j];
        if (lv.slot_eid && (*lv.slot_eid)[j] != e) { return false; }
        if (lv.vram_slot_eid && (*lv.vram_slot_eid)[j] != e) { return false; }
        if (e >= 0) {
            if (static_cast<uint32_t>(e) >= lv.n_exp) { return false; }
            if (lv.eid_slot && lv.eid_slot->size() == lv.n_exp &&
                (*lv.eid_slot)[static_cast<size_t>(e)] != static_cast<int32_t>(j)) {
                return false;
            }
            if (lv.vram_slot_of && lv.vram_slot_of->size() == lv.n_exp &&
                (*lv.vram_slot_of)[static_cast<size_t>(e)] != static_cast<int32_t>(j)) {
                return false;
            }
        }
    }

    const bool has_dec = (lv.up_ptrs_dec_h && lv.up_ptrs_dec_h->size() == lv.n_exp &&
                          lv.dn_ptrs_dec_h && lv.dn_ptrs_dec_h->size() == lv.n_exp);
    const bool has_rh  = (lv.rhelper_backup_up_h && lv.rhelper_backup_up_h->size() == lv.n_exp &&
                          lv.rhelper_backup_dn_h && lv.rhelper_backup_dn_h->size() == lv.n_exp &&
                          lv.rhelper_backup_tier_h && lv.rhelper_backup_tier_h->size() == lv.n_exp);
    const bool up_moved = (new_up != item.orig_up_d);
    const bool dn_moved = (new_dn != item.orig_dn_d);

    for (uint32_t e = 0; e < lv.n_exp; ++e) {
        int32_t expected_slot = -1;
        for (uint32_t j = 0; j < nslots; ++j) {
            if (item.slot_to_eid[j] == static_cast<int32_t>(e)) {
                expected_slot = static_cast<int32_t>(j);
                break;
            }
        }
        if (lv.eid_slot && lv.eid_slot->size() == lv.n_exp && (*lv.eid_slot)[e] != expected_slot) {
            return false;
        }
        if (lv.vram_slot_of && lv.vram_slot_of->size() == lv.n_exp && (*lv.vram_slot_of)[e] != expected_slot) {
            return false;
        }
        const uint8_t tr = (*lv.exp_tier)[e];
        if (tr == 0u) {
            if (expected_slot < 0) { return false; }
            const uint8_t * exp_up = new_up + static_cast<size_t>(expected_slot) * static_cast<size_t>(lv.up_stride);
            const uint8_t * exp_dn = new_dn + static_cast<size_t>(expected_slot) * static_cast<size_t>(lv.dn_stride);
            if ((*lv.up_ptrs_h)[e] != exp_up || (*lv.dn_ptrs_h)[e] != exp_dn) {
                return false;
            }
            if (has_dec && ((*lv.up_ptrs_dec_h)[e] != exp_up || (*lv.dn_ptrs_dec_h)[e] != exp_dn)) {
                return false;
            }
        }
        if (has_rh && (*lv.rhelper_backup_tier_h)[e] == 0u) {
            if (expected_slot < 0) { return false; }
            const uint8_t * exp_up = new_up + static_cast<size_t>(expected_slot) * static_cast<size_t>(lv.up_stride);
            const uint8_t * exp_dn = new_dn + static_cast<size_t>(expected_slot) * static_cast<size_t>(lv.dn_stride);
            if ((*lv.rhelper_backup_up_h)[e] != exp_up || (*lv.rhelper_backup_dn_h)[e] != exp_dn) {
                return false;
            }
        }
        if (up_moved) {
            if (detail::ptr_in_range((*lv.up_ptrs_h)[e], item.orig_up_d, item.up_bytes)) { return false; }
            if (has_dec && detail::ptr_in_range((*lv.up_ptrs_dec_h)[e], item.orig_up_d, item.up_bytes)) { return false; }
            if (has_rh && detail::ptr_in_range((*lv.rhelper_backup_up_h)[e], item.orig_up_d, item.up_bytes)) { return false; }
        }
        if (dn_moved) {
            if (detail::ptr_in_range((*lv.dn_ptrs_h)[e], item.orig_dn_d, item.dn_bytes)) { return false; }
            if (has_dec && detail::ptr_in_range((*lv.dn_ptrs_dec_h)[e], item.orig_dn_d, item.dn_bytes)) { return false; }
            if (has_rh && detail::ptr_in_range((*lv.rhelper_backup_dn_h)[e], item.orig_dn_d, item.dn_bytes)) { return false; }
        }
    }
    return true;
}

// Strictly noexcept restoration / rollback / demotion completion routine.
// Precondition: containers in tracker were pre-reserved during borrow.
inline VisionLendReleaseSummary vision_lend_release(VisionLendTransaction & tx,
                                                    VisionLendStateTracker & tracker,
                                                    const VisionLendOps & ops,
                                                    bool force_corrupt_latch = false,
                                                    const char * force_corrupt_reason = nullptr) noexcept {
    VisionLendReleaseSummary sum;
    if (tx.lent.empty() || tx.di < 0) {
        if (force_corrupt_latch) {
            detail::call_drop_all_graphs(ops);
            sum.graphs_dropped = true;
            detail::call_on_corrupted(ops, force_corrupt_reason);
            sum.status = VisionLendReleaseStatus::Corrupted;
        }
        return sum;
    }

    const int di = tx.di;
    bool corrupted = force_corrupt_latch;
    const char * corrupt_reason = force_corrupt_reason;
    auto mark_corrupted = [&](const char * why) noexcept {
        corrupted = true;
        if (!corrupt_reason) { corrupt_reason = why; }
    };

    if (detail::call_set_device(ops, di) != VisionOpsResult::Ok) {
        for (VisionLentLayerRecord & item : tx.lent) {
            sum.total_experts += static_cast<uint64_t>(item.n_vram_slots);
            detail::retain_item_host_bufs(item, tracker, ops);
        }
        detail::call_drop_all_graphs(ops);
        sum.graphs_dropped = true;
        detail::call_on_corrupted(ops, "cudaSetDevice failed during vision VRAM restore");
        sum.status = VisionLendReleaseStatus::Corrupted;
        return sum;
    }

    auto track_alloc = [&](uint8_t * ptr, size_t bytes) noexcept {
        if (!ptr) { return; }
        if (tracker.allocs && tracker.allocs->size() < tracker.allocs->capacity()) {
            tracker.allocs->emplace_back(di, ptr);
        }
        if (tracker.local_alloc_bytes) {
            *tracker.local_alloc_bytes += static_cast<uint64_t>(bytes);
        }
    };

    auto untrack_and_free = [&](uint8_t *& ptr, size_t bytes) noexcept -> bool {
        if (!ptr) { return true; }
        const VisionOpsResult fe = detail::call_free_dev(ops, di, ptr);
        if (fe == VisionOpsResult::Ok) {
            (void) tracker.erase_alloc(di, ptr);
            if (tracker.local_alloc_bytes) {
                const uint64_t b = static_cast<uint64_t>(bytes);
                *tracker.local_alloc_bytes = (*tracker.local_alloc_bytes >= b) ? (*tracker.local_alloc_bytes - b) : 0u;
            }
            ptr = nullptr;
            return true;
        }
        mark_corrupted("cudaFree failed during vision VRAM restore cleanup");
        return false;
    };

    for (VisionLentLayerRecord & item : tx.lent) {
        if (!item.up_freed && !item.dn_freed) {
            item.host_up.reset();
            item.host_dn.reset();
            continue;
        }
        VisionLendLayerView & lv = item.layer;
        sum.total_experts += static_cast<uint64_t>(item.n_vram_slots);

        uint8_t * new_up = item.up_freed ? nullptr : item.orig_up_d;
        uint8_t * new_dn = item.dn_freed ? nullptr : item.orig_dn_d;
        bool      alloc_oom = false;
        bool      runtime_fault = false;

        if (item.up_freed) {
            const VisionOpsResult r = detail::call_malloc_dev(ops, di, item.up_bytes, new_up);
            if (r == VisionOpsResult::Ok && new_up != nullptr) {
                track_alloc(new_up, item.up_bytes);
            } else if (r == VisionOpsResult::Oom) {
                alloc_oom = true;
            } else {
                runtime_fault = true;
                mark_corrupted("device runtime fault allocating up expert buffer on restore");
            }
        }
        if (!alloc_oom && !runtime_fault && item.dn_freed) {
            const VisionOpsResult r = detail::call_malloc_dev(ops, di, item.dn_bytes, new_dn);
            if (r == VisionOpsResult::Ok && new_dn != nullptr) {
                track_alloc(new_dn, item.dn_bytes);
            } else if (r == VisionOpsResult::Oom) {
                alloc_oom = true;
            } else {
                runtime_fault = true;
                mark_corrupted("device runtime fault allocating down expert buffer on restore");
            }
        }

        if (!alloc_oom && !runtime_fault) {
            if (item.up_freed) {
                const VisionOpsResult r = detail::call_memcpy_h2d_payload(ops, di, new_up, item.host_up.get(), item.up_bytes);
                if (r != VisionOpsResult::Ok) {
                    runtime_fault = true;
                    mark_corrupted("H2D payload copy failed restoring up experts");
                }
            }
            if (!runtime_fault && item.dn_freed) {
                const VisionOpsResult r = detail::call_memcpy_h2d_payload(ops, di, new_dn, item.host_dn.get(), item.dn_bytes);
                if (r != VisionOpsResult::Ok) {
                    runtime_fault = true;
                    mark_corrupted("H2D payload copy failed restoring down experts");
                }
            }
        }

        if (!alloc_oom && !runtime_fault) {
            if (new_up != item.orig_up_d || new_dn != item.orig_dn_d) {
                sum.addr_changed = true;
            }

            // Rebase authoritative slot maps and all host pointer tables (live, decode, remote-helper backup).
            if (lv.slot_eid && lv.slot_eid->capacity() >= item.n_vram_slots) {
                lv.slot_eid->assign(item.slot_to_eid.begin(), item.slot_to_eid.end());
            }
            if (lv.vram_slot_eid && lv.vram_slot_eid->capacity() >= item.n_vram_slots) {
                lv.vram_slot_eid->assign(item.slot_to_eid.begin(), item.slot_to_eid.end());
            }
            if (lv.eid_slot && lv.eid_slot->size() == lv.n_exp) {
                std::fill(lv.eid_slot->begin(), lv.eid_slot->end(), -1);
            }
            if (lv.vram_slot_of && lv.vram_slot_of->size() == lv.n_exp) {
                std::fill(lv.vram_slot_of->begin(), lv.vram_slot_of->end(), -1);
            }

            const bool has_dec = (lv.up_table_dec_d != nullptr && lv.dn_table_dec_d != nullptr &&
                                  lv.up_ptrs_dec_h && lv.up_ptrs_dec_h->size() == lv.n_exp &&
                                  lv.dn_ptrs_dec_h && lv.dn_ptrs_dec_h->size() == lv.n_exp);
            const bool has_rh  = (lv.rhelper_backup_up_h && lv.rhelper_backup_up_h->size() == lv.n_exp &&
                                  lv.rhelper_backup_dn_h && lv.rhelper_backup_dn_h->size() == lv.n_exp &&
                                  lv.rhelper_backup_tier_h && lv.rhelper_backup_tier_h->size() == lv.n_exp);

            for (uint32_t j = 0; j < item.n_vram_slots; ++j) {
                const int32_t e = item.slot_to_eid[j];
                if (e < 0 || static_cast<uint32_t>(e) >= lv.n_exp) { continue; }
                const size_t eu = static_cast<size_t>(e);
                if (lv.eid_slot && lv.eid_slot->size() == lv.n_exp) {
                    (*lv.eid_slot)[eu] = static_cast<int32_t>(j);
                }
                if (lv.vram_slot_of && lv.vram_slot_of->size() == lv.n_exp) {
                    (*lv.vram_slot_of)[eu] = static_cast<int32_t>(j);
                }
                const uint8_t * up_p = new_up + static_cast<size_t>(j) * static_cast<size_t>(lv.up_stride);
                const uint8_t * dn_p = new_dn + static_cast<size_t>(j) * static_cast<size_t>(lv.dn_stride);
                const bool in_vram = ((*lv.exp_tier)[eu] == 0u);
                if (in_vram) {
                    (*lv.up_ptrs_h)[eu] = up_p;
                    (*lv.dn_ptrs_h)[eu] = dn_p;
                    if (has_dec) {
                        (*lv.up_ptrs_dec_h)[eu] = up_p;
                        (*lv.dn_ptrs_dec_h)[eu] = dn_p;
                    }
                }
                if (has_rh && (*lv.rhelper_backup_tier_h)[eu] == 0u) {
                    (*lv.rhelper_backup_up_h)[eu] = up_p;
                    (*lv.rhelper_backup_dn_h)[eu] = dn_p;
                }
            }

            bool publish_ok = vision_validate_restored_layer(item, new_up, new_dn);
            if (!publish_ok) {
                mark_corrupted("post-rebase slot and pointer validation failed on restore");
            }
            const size_t tbytes = static_cast<size_t>(lv.n_exp) * sizeof(const uint8_t *);
            if (publish_ok &&
                detail::call_memcpy_h2d_table(ops, di, lv.up_table_d, lv.up_ptrs_h->data(), tbytes, "up_table") != VisionOpsResult::Ok) {
                publish_ok = false;
                mark_corrupted("live up_table_d upload failed on restore");
            }
            if (publish_ok &&
                detail::call_memcpy_h2d_table(ops, di, lv.dn_table_d, lv.dn_ptrs_h->data(), tbytes, "dn_table") != VisionOpsResult::Ok) {
                publish_ok = false;
                mark_corrupted("live dn_table_d upload failed on restore");
            }
            if (publish_ok && has_dec &&
                detail::call_memcpy_h2d_table(ops, di, lv.up_table_dec_d, lv.up_ptrs_dec_h->data(), tbytes, "up_table_dec") != VisionOpsResult::Ok) {
                publish_ok = false;
                mark_corrupted("decode up_table_dec_d upload failed on restore");
            }
            if (publish_ok && has_dec &&
                detail::call_memcpy_h2d_table(ops, di, lv.dn_table_dec_d, lv.dn_ptrs_dec_h->data(), tbytes, "dn_table_dec") != VisionOpsResult::Ok) {
                publish_ok = false;
                mark_corrupted("decode dn_table_dec_d upload failed on restore");
            }

            if (publish_ok) {
                *lv.up_vram_d = new_up;
                *lv.dn_vram_d = new_dn;
                if (new_up != item.orig_up_d) { detail::call_rebase_raw_cache(ops, item.orig_up_d, new_up); }
                if (new_dn != item.orig_dn_d) { detail::call_rebase_raw_cache(ops, item.orig_dn_d, new_dn); }
                sum.restored_experts += static_cast<uint64_t>(item.n_vram_slots);
                item.host_up.reset();
                item.host_dn.reset();
                continue;
            }

            // Table publication or validation failed: free newly allocated buffers cleanly if possible,
            // retain host backups, and latch backend_corrupted_ (never increment restored_experts).
            if (item.up_freed) { (void) untrack_and_free(new_up, item.up_bytes); }
            if (item.dn_freed) { (void) untrack_and_free(new_dn, item.dn_bytes); }
            detail::retain_item_host_bufs(item, tracker, ops);
            sum.addr_changed = true;
            continue;
        }

        // Release any half-allocated buffer before handling runtime fault or OOM demotion.
        if (item.up_freed && !untrack_and_free(new_up, item.up_bytes)) { runtime_fault = true; }
        if (item.dn_freed && !untrack_and_free(new_dn, item.dn_bytes)) { runtime_fault = true; }

        // Only pure malloc OOM on a complete freed pair outside repeatable mode may demote.
        const bool can_demote = alloc_oom && !runtime_fault && !tx.repeatable &&
                                item.up_freed && item.dn_freed &&
                                (lv.demote_mode != VisionDemoteMode::None);
        if (!can_demote) {
            if (alloc_oom && tx.repeatable) {
                mark_corrupted("VRAM restore OOM under --repeatable mode (demotion forbidden)");
            } else if (alloc_oom && (!item.up_freed || !item.dn_freed)) {
                mark_corrupted("VRAM restore OOM on partial-freed layer");
            } else if (!corrupted) {
                mark_corrupted("VRAM restore failed without safe demotion path");
            }
            detail::retain_item_host_bufs(item, tracker, ops);
            sum.addr_changed = true;
            continue;
        }

        // Safe host-RAM demotion path (never sets l.has_ssd = true).
        uint8_t * h_up = item.host_up.get();
        uint8_t * h_dn = item.host_dn.get();
        detail::retain_item_host_bufs(item, tracker, ops);

        uint8_t * mapped_up_d = nullptr;
        uint8_t * mapped_dn_d = nullptr;
        if (lv.demote_mode == VisionDemoteMode::MappedHost) {
            bool reg_ok = false;
            if (h_up && h_dn) {
                const VisionOpsResult r1 = detail::call_host_register(ops, di, h_up, item.up_bytes, mapped_up_d);
                if (r1 == VisionOpsResult::Ok && mapped_up_d != nullptr) {
                    const VisionOpsResult r2 = detail::call_host_register(ops, di, h_dn, item.dn_bytes, mapped_dn_d);
                    if (r2 == VisionOpsResult::Ok && mapped_dn_d != nullptr) {
                        if (tracker.host_reg_ptrs &&
                            tracker.host_reg_ptrs->size() + 2u <= tracker.host_reg_ptrs->capacity()) {
                            tracker.host_reg_ptrs->push_back(h_up);
                            tracker.host_reg_ptrs->push_back(h_dn);
                        }
                        reg_ok = true;
                    } else {
                        detail::call_host_unregister(ops, di, h_up);
                        mapped_up_d = nullptr;
                        mapped_dn_d = nullptr;
                    }
                }
            }
            if (!reg_ok) {
                // Never forge has_ssd = true; latch backend_corrupted_ while keeping saved host buffers.
                mark_corrupted("host registration failed during mapped-host expert demotion");
                sum.addr_changed = true;
                continue;
            }
        }

        const bool has_dec = (lv.up_table_dec_d != nullptr && lv.dn_table_dec_d != nullptr &&
                              lv.up_ptrs_dec_h && lv.up_ptrs_dec_h->size() == lv.n_exp &&
                              lv.dn_ptrs_dec_h && lv.dn_ptrs_dec_h->size() == lv.n_exp);
        const bool has_rh  = (lv.rhelper_backup_up_h && lv.rhelper_backup_up_h->size() == lv.n_exp &&
                              lv.rhelper_backup_dn_h && lv.rhelper_backup_dn_h->size() == lv.n_exp &&
                              lv.rhelper_backup_tier_h && lv.rhelper_backup_tier_h->size() == lv.n_exp);

        uint32_t live_demoted_experts = 0;
        for (uint32_t j = 0; j < item.n_vram_slots; ++j) {
            const int32_t e = item.slot_to_eid[j];
            if (e < 0 || static_cast<uint32_t>(e) >= lv.n_exp) { continue; }
            const size_t eu = static_cast<size_t>(e);
            const uint8_t * dev_up = mapped_up_d ? (mapped_up_d + static_cast<size_t>(j) * static_cast<size_t>(lv.up_stride)) : nullptr;
            const uint8_t * dev_dn = mapped_dn_d ? (mapped_dn_d + static_cast<size_t>(j) * static_cast<size_t>(lv.dn_stride)) : nullptr;

            (*lv.backing_tier)[eu] = 1u;
            (*lv.backing_up_h)[eu] = h_up + static_cast<size_t>(j) * static_cast<size_t>(lv.up_stride);
            (*lv.backing_dn_h)[eu] = h_dn + static_cast<size_t>(j) * static_cast<size_t>(lv.dn_stride);
            if (lv.vram_slot_of && eu < lv.vram_slot_of->size()) { (*lv.vram_slot_of)[eu] = -1; }
            if (lv.eid_slot && eu < lv.eid_slot->size())         { (*lv.eid_slot)[eu]     = -1; }
            if (lv.ram_slot_of && eu < lv.ram_slot_of->size())   { (*lv.ram_slot_of)[eu]  = -1; }

            // Preserve remote ownership (tier 3) while demoting local VRAM slots (tier 0 -> 1).
            if ((*lv.exp_tier)[eu] == 0u) {
                (*lv.exp_tier)[eu]  = 1u;
                (*lv.up_ptrs_h)[eu] = dev_up;
                (*lv.dn_ptrs_h)[eu] = dev_dn;
                if (has_dec) {
                    (*lv.up_ptrs_dec_h)[eu] = dev_up;
                    (*lv.dn_ptrs_dec_h)[eu] = dev_dn;
                }
                ++live_demoted_experts;
            }
            if (has_rh && (*lv.rhelper_backup_tier_h)[eu] == 0u) {
                (*lv.rhelper_backup_tier_h)[eu] = 1u;
                (*lv.rhelper_backup_up_h)[eu]   = dev_up;
                (*lv.rhelper_backup_dn_h)[eu]   = dev_dn;
            }
        }

        *lv.up_vram_d    = nullptr;
        *lv.dn_vram_d    = nullptr;
        *lv.n_vram_slots = 0u;
        if (lv.n_vram) { *lv.n_vram = 0u; }
        if (lv.n_ram)  { *lv.n_ram += live_demoted_experts; }
        if (lv.vram_slot_eid) { lv.vram_slot_eid->clear(); }
        if (lv.slot_eid)      { lv.slot_eid->clear(); }
        detail::call_rebase_raw_cache(ops, item.orig_up_d, mapped_up_d);
        detail::call_rebase_raw_cache(ops, item.orig_dn_d, mapped_dn_d);

        const size_t tbytes = static_cast<size_t>(lv.n_exp) * sizeof(const uint8_t *);
        bool demote_pub_ok = true;
        if (detail::call_memcpy_h2d_table(ops, di, lv.up_table_d, lv.up_ptrs_h->data(), tbytes, "up_table") != VisionOpsResult::Ok) {
            demote_pub_ok = false;
            mark_corrupted("live up_table_d upload failed during demotion");
        }
        if (demote_pub_ok &&
            detail::call_memcpy_h2d_table(ops, di, lv.dn_table_d, lv.dn_ptrs_h->data(), tbytes, "dn_table") != VisionOpsResult::Ok) {
            demote_pub_ok = false;
            mark_corrupted("live dn_table_d upload failed during demotion");
        }
        if (demote_pub_ok && has_dec &&
            detail::call_memcpy_h2d_table(ops, di, lv.up_table_dec_d, lv.up_ptrs_dec_h->data(), tbytes, "up_table_dec") != VisionOpsResult::Ok) {
            demote_pub_ok = false;
            mark_corrupted("decode up_table_dec_d upload failed during demotion");
        }
        if (demote_pub_ok && has_dec &&
            detail::call_memcpy_h2d_table(ops, di, lv.dn_table_dec_d, lv.dn_ptrs_dec_h->data(), tbytes, "dn_table_dec") != VisionOpsResult::Ok) {
            demote_pub_ok = false;
            mark_corrupted("decode dn_table_dec_d upload failed during demotion");
        }
        if (demote_pub_ok && lv.exp_tier_d != nullptr &&
            detail::call_memcpy_h2d_table(ops, di, lv.exp_tier_d, lv.exp_tier->data(),
                                          static_cast<size_t>(lv.n_exp), "exp_tier") != VisionOpsResult::Ok) {
            demote_pub_ok = false;
            mark_corrupted("exp_tier_d upload failed during demotion");
        }

        sum.addr_changed = true;
        if (demote_pub_ok) {
            ++sum.demoted_layers;
            if (ops.on_permanent_demotion) {
                try {
                    ops.on_permanent_demotion(lv, static_cast<uint64_t>(item.up_bytes) + static_cast<uint64_t>(item.dn_bytes),
                                              live_demoted_experts);
                } catch (...) {
                }
            }
        }
    }

    if (sum.addr_changed || sum.demoted_layers > 0u || corrupted) {
        detail::call_drop_all_graphs(ops);
        sum.graphs_dropped = true;
        (void) detail::call_set_device(ops, di);
    }

    if (corrupted) {
        detail::call_on_corrupted(ops, corrupt_reason);
        sum.status = VisionLendReleaseStatus::Corrupted;
    } else if (sum.demoted_layers > 0u) {
        sum.status = VisionLendReleaseStatus::RestoredWithDemotion;
    } else {
        sum.status = VisionLendReleaseStatus::RestoredFull;
    }
    return sum;
}

// Plans, checks UMA/repeatable/host-headroom/deficit policies, pre-reserves all transaction &
// fallback containers, copies selected layers D2H, and frees device allocations with checked
// partial-pair rollback.
inline bool vision_lend_plan_and_borrow(const VisionLendDevicePolicy & policy,
                                        const std::vector<VisionLendLayerView> & layers,
                                        size_t need_bytes,
                                        VisionLendStateTracker & tracker,
                                        const VisionLendOps & ops,
                                        std::unique_ptr<VisionLendTransaction> & out_tx,
                                        size_t margin_bytes = kVisionLendMarginBytes) noexcept {
    out_tx.reset();
    if (need_bytes == 0u || !vision_lend_device_allowed(policy)) {
        return false;
    }

    struct EligibleMeta {
        VisionLendLayerView  layer;
        size_t               up_bytes = 0;
        size_t               dn_bytes = 0;
        std::vector<int32_t> slot_to_eid;
    };

    std::vector<vision_lend_candidate> cands;
    std::vector<EligibleMeta>          metas;
    try {
        cands.reserve(layers.size());
        metas.reserve(layers.size());
        for (const VisionLendLayerView & lv : layers) {
            if (lv.di != policy.di) { continue; }
            std::vector<int32_t> snap;
            size_t up_b = 0, dn_b = 0;
            if (!vision_snapshot_resident_slots(lv, tracker, snap, up_b, dn_b)) {
                continue;
            }
            const uint64_t score = vision_score_resident_layer(lv, snap);
            cands.push_back(vision_lend_candidate{static_cast<size_t>(lv.layer_idx), up_b + dn_b, score, false});
            metas.push_back(EligibleMeta{lv, up_b, dn_b, std::move(snap)});
        }
    } catch (...) {
        return false;
    }

    size_t planned_bytes = 0u;
    std::vector<size_t> selected;
    try {
        selected = vision_select_lend_candidates(cands, need_bytes, margin_bytes, &planned_bytes);
    } catch (...) {
        return false;
    }
    if (selected.empty() || planned_bytes < need_bytes) {
        return false;
    }
    if (!vision_lend_host_headroom_ok(policy, planned_bytes)) {
        return false;
    }

    if (detail::call_set_device(ops, policy.di) != VisionOpsResult::Ok) {
        return false;
    }
    if (detail::call_sync_all(ops, policy.di) != VisionOpsResult::Ok) {
        return false;
    }

    std::unique_ptr<VisionLendTransaction> tx(new (std::nothrow) VisionLendTransaction());
    if (!tx) {
        return false;
    }
    tx->di         = policy.di;
    tx->repeatable = policy.repeatable;

    // Pre-reserve ALL transaction, ownership, retained-host, host-registration, and slot-map
    // containers BEFORE freeing any device memory so rollback and release never throw.
    try {
        tx->lent.reserve(selected.size());
        if (tracker.allocs) {
            tracker.allocs->reserve(tracker.allocs->size() + selected.size() * 2u);
        }
        if (tracker.retained_host_bufs) {
            tracker.retained_host_bufs->reserve(tracker.retained_host_bufs->size() + selected.size() * 2u);
        }
        if (tracker.host_reg_ptrs) {
            tracker.host_reg_ptrs->reserve(tracker.host_reg_ptrs->size() + selected.size() * 2u);
        }
        for (size_t idx : selected) {
            const EligibleMeta & m = metas[idx];
            const uint32_t ns = static_cast<uint32_t>(m.slot_to_eid.size());
            if (m.layer.slot_eid)      { m.layer.slot_eid->reserve(ns); }
            if (m.layer.vram_slot_eid) { m.layer.vram_slot_eid->reserve(ns); }
        }
    } catch (...) {
        return false;
    }

    for (size_t idx : selected) {
        EligibleMeta & m = metas[idx];
        VisionLendLayerView & lv = m.layer;
        uint8_t * up_ptr = *lv.up_vram_d;
        uint8_t * dn_ptr = *lv.dn_vram_d;
        if (!up_ptr || !dn_ptr) { continue; }

        // Phase 1 (non-destructive): allocate host backups and copy D2H.
        VisionLendHostBuf h_up(detail::call_alloc_host(ops, m.up_bytes), ops.free_host);
        if (!h_up) {
            (void) vision_lend_release(*tx, tracker, ops);
            return false;
        }
        VisionLendHostBuf h_dn(detail::call_alloc_host(ops, m.dn_bytes), ops.free_host);
        if (!h_dn) {
            (void) vision_lend_release(*tx, tracker, ops);
            return false;
        }
        if (detail::call_memcpy_d2h(ops, policy.di, h_up.get(), up_ptr, m.up_bytes) != VisionOpsResult::Ok ||
            detail::call_memcpy_d2h(ops, policy.di, h_dn.get(), dn_ptr, m.dn_bytes) != VisionOpsResult::Ok) {
            (void) vision_lend_release(*tx, tracker, ops);
            return false;
        }

        // Phase 2 (armed rollback BEFORE the first destructive free).
        VisionLentLayerRecord rec;
        rec.layer        = lv;
        rec.orig_up_d    = up_ptr;
        rec.orig_dn_d    = dn_ptr;
        rec.up_bytes     = m.up_bytes;
        rec.dn_bytes     = m.dn_bytes;
        rec.n_vram_slots = static_cast<uint32_t>(m.slot_to_eid.size());
        rec.slot_to_eid  = std::move(m.slot_to_eid);
        rec.host_up      = std::move(h_up);
        rec.host_dn      = std::move(h_dn);
        tx->lent.push_back(std::move(rec));
        VisionLentLayerRecord & armed = tx->lent.back();

        // Free up_ptr and ONLY update ownership / local_alloc_bytes after free succeeds.
        if (detail::call_free_dev(ops, policy.di, up_ptr) != VisionOpsResult::Ok) {
            (void) vision_lend_release(*tx, tracker, ops, /*force_corrupt_latch=*/true,
                                       "cudaFree failed on up expert buffer during vision VRAM borrow");
            return false;
        }
        armed.up_freed = true;
        (void) tracker.erase_alloc(policy.di, up_ptr);
        if (tracker.local_alloc_bytes) {
            const uint64_t ub = static_cast<uint64_t>(armed.up_bytes);
            *tracker.local_alloc_bytes = (*tracker.local_alloc_bytes >= ub) ? (*tracker.local_alloc_bytes - ub) : 0u;
        }
        *lv.up_vram_d = nullptr;
        tx->borrowed_bytes += armed.up_bytes;

        // Free dn_ptr and ONLY update ownership / local_alloc_bytes after free succeeds.
        if (detail::call_free_dev(ops, policy.di, dn_ptr) != VisionOpsResult::Ok) {
            (void) vision_lend_release(*tx, tracker, ops, /*force_corrupt_latch=*/true,
                                       "cudaFree failed on down expert buffer during vision VRAM borrow");
            return false;
        }
        armed.dn_freed = true;
        (void) tracker.erase_alloc(policy.di, dn_ptr);
        if (tracker.local_alloc_bytes) {
            const uint64_t db = static_cast<uint64_t>(armed.dn_bytes);
            *tracker.local_alloc_bytes = (*tracker.local_alloc_bytes >= db) ? (*tracker.local_alloc_bytes - db) : 0u;
        }
        *lv.dn_vram_d = nullptr;
        tx->borrowed_bytes += armed.dn_bytes;
    }

    if (tx->lent.empty() || tx->borrowed_bytes < need_bytes) {
        (void) vision_lend_release(*tx, tracker, ops);
        return false;
    }
    out_tx = std::move(tx);
    return true;
}

}  // namespace nc
