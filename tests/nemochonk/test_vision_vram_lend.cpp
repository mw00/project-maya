// Project Maya - nemochonk
//
// Production-path unit tests for on-demand Vision VRAM lending and MoE expert restoration:
// - Token-scoped exclusive lender registry, active-lease draining on teardown, move semantics,
//   zero-byte / reacquire / cancellation / early-return / noexcept throwing-release handling
// - Deficit vs safety-margin selection, UMA / host-headroom / --repeatable refusal
// - Real nc_vision_lend_tx.h transaction state machine with injectable failures on every alloc,
//   D2H copy, cudaFree (including partial-pair rollback), restore alloc, payload upload, live/decode/tier
//   table upload, and host_register
// - SYCL hot-swap slot identity (A -> B + relocated address), layout eligibility matrix
//   (full/tiered/draft/TP/in-place-CPU/HIP-SDMA-no-SSD/remote-helper disconnect & retry),
//   residency accounting, raw_cache rebasing, and resident-only coldness scoring.
#include "nc_vision.h"
#include "nc_vision_lend_tx.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

// ---- Fake GPU / Layer harness driving the real production transaction engine -------------------

struct FakeLayer {
    uint32_t layer_idx      = 0;
    int      di             = 0;
    bool     is_moe         = true;
    bool     is_mtp         = false;
    bool     is_tp          = false;
    bool     is_full        = false;
    bool     has_helper     = false;
    bool     has_rhelper    = false;
    bool     has_host_stage = false;
    bool     cpu_in_place   = false;
    int      ram_n_parts    = 1;
    nc::VisionDemoteMode demote_mode = nc::VisionDemoteMode::CpuMoeAllT;

    uint32_t n_exp        = 8;
    uint64_t up_stride    = 64;
    uint64_t dn_stride    = 64;
    uint32_t n_vram_slots = 4;
    uint32_t n_vram       = 4;
    uint32_t n_ram        = 4;
    bool     has_ssd      = false;

    uint8_t * up_vram_d = nullptr;
    uint8_t * dn_vram_d = nullptr;

    std::vector<const uint8_t *> dev_up_table;
    std::vector<const uint8_t *> dev_dn_table;
    std::vector<const uint8_t *> dev_up_table_dec;
    std::vector<const uint8_t *> dev_dn_table_dec;
    std::vector<uint8_t>         dev_exp_tier;
    bool                         use_dec_tables = true;
    bool                         use_rh_backup  = false;

    std::vector<const uint8_t *> up_ptrs_h;
    std::vector<const uint8_t *> dn_ptrs_h;
    std::vector<const uint8_t *> up_ptrs_dec_h;
    std::vector<const uint8_t *> dn_ptrs_dec_h;
    std::vector<const uint8_t *> rhelper_backup_up_h;
    std::vector<const uint8_t *> rhelper_backup_dn_h;
    std::vector<uint8_t>         rhelper_backup_tier_h;
    std::vector<const uint8_t *> backing_up_h;
    std::vector<const uint8_t *> backing_dn_h;
    std::vector<uint8_t>         exp_tier;
    std::vector<uint8_t>         backing_tier;
    std::vector<int32_t>         slot_eid;
    std::vector<int32_t>         vram_slot_eid;
    std::vector<int32_t>         eid_slot;
    std::vector<int32_t>         vram_slot_of;
    std::vector<int32_t>         ram_slot_of;

    std::vector<uint64_t> exp_counts;
    std::vector<uint32_t> exp_hits;
    std::vector<uint32_t> exp_score_h;

    nc::VisionLendLayerView view() {
        nc::VisionLendLayerView lv;
        lv.layer_idx      = layer_idx;
        lv.di             = di;
        lv.is_moe         = is_moe;
        lv.is_mtp         = is_mtp;
        lv.is_tp          = is_tp;
        lv.is_full        = is_full;
        lv.has_helper     = has_helper;
        lv.has_rhelper    = has_rhelper;
        lv.has_host_stage = has_host_stage;
        lv.cpu_in_place   = cpu_in_place;
        lv.ram_n_parts    = ram_n_parts;
        lv.demote_mode    = demote_mode;
        lv.n_exp          = n_exp;
        lv.up_stride      = up_stride;
        lv.dn_stride      = dn_stride;
        lv.up_vram_d      = &up_vram_d;
        lv.dn_vram_d      = &dn_vram_d;
        lv.n_vram_slots   = &n_vram_slots;
        lv.n_vram         = &n_vram;
        lv.n_ram          = &n_ram;
        lv.has_ssd        = &has_ssd;

        if (!is_full) {
            lv.up_table_d = dev_up_table.empty() ? nullptr : static_cast<void *>(dev_up_table.data());
            lv.dn_table_d = dev_dn_table.empty() ? nullptr : static_cast<void *>(dev_dn_table.data());
            if (use_dec_tables && !dev_up_table_dec.empty()) {
                lv.up_table_dec_d = static_cast<void *>(dev_up_table_dec.data());
                lv.dn_table_dec_d = static_cast<void *>(dev_dn_table_dec.data());
            }
            lv.exp_tier_d = dev_exp_tier.empty() ? nullptr : static_cast<void *>(dev_exp_tier.data());
        }

        lv.up_ptrs_h             = &up_ptrs_h;
        lv.dn_ptrs_h             = &dn_ptrs_h;
        lv.up_ptrs_dec_h         = use_dec_tables ? &up_ptrs_dec_h : nullptr;
        lv.dn_ptrs_dec_h         = use_dec_tables ? &dn_ptrs_dec_h : nullptr;
        lv.rhelper_backup_up_h   = use_rh_backup ? &rhelper_backup_up_h : nullptr;
        lv.rhelper_backup_dn_h   = use_rh_backup ? &rhelper_backup_dn_h : nullptr;
        lv.rhelper_backup_tier_h = use_rh_backup ? &rhelper_backup_tier_h : nullptr;
        lv.backing_up_h          = &backing_up_h;
        lv.backing_dn_h          = &backing_dn_h;
        lv.exp_tier              = &exp_tier;
        lv.backing_tier          = &backing_tier;
        lv.slot_eid              = &slot_eid;
        lv.vram_slot_eid         = &vram_slot_eid;
        lv.eid_slot              = &eid_slot;
        lv.vram_slot_of          = &vram_slot_of;
        lv.ram_slot_of           = &ram_slot_of;
        lv.exp_counts_row        = exp_counts.empty() ? nullptr : exp_counts.data();
        lv.exp_hits              = &exp_hits;
        lv.exp_score_h           = &exp_score_h;
        return lv;
    }
};

struct FakeGpuHarness {
    // Backing store of live device allocations; freed buffers stay parked in retired_bufs so
    // every restore malloc_dev yields a genuinely distinct relocated address without address reuse.
    std::map<uint8_t *, std::unique_ptr<std::vector<uint8_t>>> live_bufs;
    std::vector<std::unique_ptr<std::vector<uint8_t>>>         retired_bufs;

    std::vector<std::pair<int, uint8_t *>> allocs;
    uint64_t                               local_alloc_bytes = 0;
    std::vector<nc::VisionLendHostBuf>     retained_host_bufs;
    std::vector<void *>                    host_reg_ptrs;
    std::unordered_map<int, uint8_t *>     raw_cache;

    // Residency counters mirrored from cuda_backend
    uint64_t weights_bytes      = 0;
    uint64_t ram_bytes          = 0;
    uint64_t vram_pool          = 0;
    uint64_t vram_drafter       = 0;
    uint64_t experts_vram_bytes = 0;
    uint64_t experts_ram_bytes  = 0;
    uint32_t experts_vram       = 0;
    uint32_t experts_ram        = 0;
    uint64_t retained_bytes     = 0;

    // Mapped host registration tracking
    std::map<void *, uint8_t *> active_host_regs;
    int                         host_reg_calls   = 0;
    int                         host_unreg_calls = 0;

    // Call counters & injection controls (1-based fail_at; 0 = disabled)
    int set_dev_calls      = 0;
    int sync_calls         = 0;
    int host_alloc_calls   = 0;
    int d2h_calls          = 0;
    int free_calls         = 0;
    int malloc_calls       = 0;
    int h2d_payload_calls  = 0;
    int table_calls        = 0;
    int drop_graphs_calls  = 0;

    int fail_set_dev_at     = 0;
    int fail_sync_at        = 0;
    bool throw_on_sync      = false;
    int fail_host_alloc_at  = 0;
    int fail_d2h_at         = 0;
    bool throw_on_d2h       = false;
    int fail_free_at        = 0;
    bool throw_on_free      = false;
    int fail_malloc_at      = 0;
    nc::VisionOpsResult fail_malloc_kind = nc::VisionOpsResult::Oom;
    bool fail_malloc_all_from = false;
    int fail_h2d_payload_at = 0;
    std::string fail_table_tag;
    int fail_table_at       = 0;
    int fail_host_reg_at    = 0;

    bool        corrupted = false;
    std::string corrupt_reason;

    uint8_t * alloc_initial_dev(int di, size_t bytes, uint8_t fill_base) {
        auto buf = std::make_unique<std::vector<uint8_t>>(bytes);
        for (size_t i = 0; i < bytes; ++i) {
            (*buf)[i] = static_cast<uint8_t>((fill_base + i) & 0xFFu);
        }
        uint8_t * ptr = buf->data();
        live_bufs[ptr] = std::move(buf);
        allocs.emplace_back(di, ptr);
        local_alloc_bytes += static_cast<uint64_t>(bytes);
        return ptr;
    }

    FakeLayer make_tiered_layer(uint32_t layer_idx, uint32_t n_exp, uint32_t n_vram_slots,
                                uint64_t up_stride, uint64_t dn_stride,
                                nc::VisionDemoteMode mode = nc::VisionDemoteMode::CpuMoeAllT,
                                bool is_mtp = false, bool use_dec = true, bool use_rh = false) {
        FakeLayer l;
        l.layer_idx      = layer_idx;
        l.di             = 0;
        l.is_moe         = true;
        l.is_mtp         = is_mtp;
        l.demote_mode    = mode;
        l.n_exp          = n_exp;
        l.up_stride      = up_stride;
        l.dn_stride      = dn_stride;
        l.n_vram_slots   = n_vram_slots;
        l.n_vram         = n_vram_slots;
        l.n_ram          = n_exp - n_vram_slots;
        l.use_dec_tables = use_dec;
        l.use_rh_backup  = use_rh;
        l.ram_n_parts    = (mode == nc::VisionDemoteMode::CpuMoeAllT) ? 1 : 0;
        l.has_host_stage = (mode == nc::VisionDemoteMode::HostStage);

        const size_t ub = static_cast<size_t>(n_vram_slots) * static_cast<size_t>(up_stride);
        const size_t db = static_cast<size_t>(n_vram_slots) * static_cast<size_t>(dn_stride);
        l.up_vram_d = alloc_initial_dev(0, ub, static_cast<uint8_t>(0x10u + layer_idx * 17u));
        l.dn_vram_d = alloc_initial_dev(0, db, static_cast<uint8_t>(0x80u + layer_idx * 17u));

        l.up_ptrs_h.assign(n_exp, nullptr);
        l.dn_ptrs_h.assign(n_exp, nullptr);
        l.backing_up_h.assign(n_exp, nullptr);
        l.backing_dn_h.assign(n_exp, nullptr);
        l.exp_tier.assign(n_exp, 1u);
        l.backing_tier.assign(n_exp, 1u);
        l.slot_eid.assign(n_vram_slots, -1);
        l.vram_slot_eid.assign(n_vram_slots, -1);
        l.eid_slot.assign(n_exp, -1);
        l.vram_slot_of.assign(n_exp, -1);
        l.ram_slot_of.assign(n_exp, -1);
        l.exp_counts.assign(n_exp, 0u);
        l.exp_hits.assign(n_exp, 0u);
        l.exp_score_h.assign(n_exp, 0u);

        for (uint32_t j = 0; j < n_vram_slots; ++j) {
            l.exp_tier[j]      = 0u;
            l.backing_tier[j]  = 0u;
            l.slot_eid[j]      = static_cast<int32_t>(j);
            l.vram_slot_eid[j] = static_cast<int32_t>(j);
            l.eid_slot[j]      = static_cast<int32_t>(j);
            l.vram_slot_of[j]  = static_cast<int32_t>(j);
            l.up_ptrs_h[j]     = l.up_vram_d + static_cast<size_t>(j) * static_cast<size_t>(up_stride);
            l.dn_ptrs_h[j]     = l.dn_vram_d + static_cast<size_t>(j) * static_cast<size_t>(dn_stride);
        }
        for (uint32_t e = n_vram_slots; e < n_exp; ++e) {
            l.ram_slot_of[e] = static_cast<int32_t>(e - n_vram_slots);
        }

        l.dev_up_table = l.up_ptrs_h;
        l.dev_dn_table = l.dn_ptrs_h;
        l.dev_exp_tier = l.exp_tier;
        if (use_dec) {
            l.up_ptrs_dec_h    = l.up_ptrs_h;
            l.dn_ptrs_dec_h    = l.dn_ptrs_h;
            l.dev_up_table_dec = l.up_ptrs_dec_h;
            l.dev_dn_table_dec = l.dn_ptrs_dec_h;
        }
        if (use_rh) {
            l.has_rhelper           = true;
            l.rhelper_backup_up_h   = l.up_ptrs_h;
            l.rhelper_backup_dn_h   = l.dn_ptrs_h;
            l.rhelper_backup_tier_h = l.exp_tier;
        }

        const uint64_t vb = static_cast<uint64_t>(ub + db);
        weights_bytes += vb;
        if (is_mtp) {
            vram_drafter += vb;
        } else {
            vram_pool          += vb;
            experts_vram_bytes += vb;
            experts_vram       += n_vram_slots;
            experts_ram        += (n_exp - n_vram_slots);
            experts_ram_bytes  += static_cast<uint64_t>(n_exp - n_vram_slots) * (up_stride + dn_stride);
        }
        raw_cache[static_cast<int>(layer_idx * 2u)]      = l.up_vram_d;
        raw_cache[static_cast<int>(layer_idx * 2u + 1u)] = l.dn_vram_d;
        return l;
    }

    nc::VisionLendDevicePolicy default_policy() const {
        nc::VisionLendDevicePolicy p;
        p.di                     = 0;
        p.repeatable             = false;
        p.integrated             = false;
        p.uma_direct             = false;
        p.uma_shares_ram         = false;
        p.uma_dedicated_free     = 0;
        p.backend_corrupted      = corrupted;
        p.host_mem_total         = uint64_t{16} << 30;
        p.host_mem_avail         = uint64_t{8} << 30;
        p.host_commit_avail      = uint64_t{8} << 30;
        p.retained_backup_bytes  = retained_bytes;
        p.max_retained_plus_lend = uint64_t{8} << 30;
        p.min_host_reserve_bytes = uint64_t{1} << 20;
        p.max_host_reserve_bytes = uint64_t{2} << 20;
        return p;
    }

    nc::VisionLendStateTracker tracker() {
        nc::VisionLendStateTracker t;
        t.allocs             = &allocs;
        t.local_alloc_bytes  = &local_alloc_bytes;
        t.retained_host_bufs = &retained_host_bufs;
        t.host_reg_ptrs      = &host_reg_ptrs;
        return t;
    }

    nc::VisionLendOps ops() {
        nc::VisionLendOps o;
        o.set_device = [this](int) -> nc::VisionOpsResult {
            ++set_dev_calls;
            if (fail_set_dev_at > 0 && set_dev_calls == fail_set_dev_at) {
                return nc::VisionOpsResult::RuntimeError;
            }
            return nc::VisionOpsResult::Ok;
        };
        o.sync_device_all_streams = [this](int) -> nc::VisionOpsResult {
            ++sync_calls;
            if (fail_sync_at > 0 && sync_calls == fail_sync_at) {
                if (throw_on_sync) { throw std::runtime_error("injected sycl sync exception"); }
                return nc::VisionOpsResult::RuntimeError;
            }
            return nc::VisionOpsResult::Ok;
        };
        o.alloc_host = [this](size_t bytes) -> uint8_t * {
            ++host_alloc_calls;
            if (fail_host_alloc_at > 0 && host_alloc_calls == fail_host_alloc_at) {
                return nullptr;
            }
            return new (std::nothrow) uint8_t[bytes];
        };
        o.free_host = nullptr;
        o.malloc_dev = [this](int, size_t bytes, uint8_t *& out_ptr) -> nc::VisionOpsResult {
            ++malloc_calls;
            out_ptr = nullptr;
            if (fail_malloc_at > 0 &&
                (malloc_calls == fail_malloc_at || (fail_malloc_all_from && malloc_calls >= fail_malloc_at))) {
                return fail_malloc_kind;
            }
            auto buf = std::make_unique<std::vector<uint8_t>>(bytes, 0xCCu);
            out_ptr = buf->data();
            live_bufs[out_ptr] = std::move(buf);
            return nc::VisionOpsResult::Ok;
        };
        o.free_dev = [this](int, uint8_t * ptr) -> nc::VisionOpsResult {
            ++free_calls;
            if (fail_free_at > 0 && free_calls == fail_free_at) {
                if (throw_on_free) { throw std::runtime_error("injected sycl free exception"); }
                return nc::VisionOpsResult::RuntimeError;
            }
            auto it = live_bufs.find(ptr);
            if (it == live_bufs.end()) {
                return nc::VisionOpsResult::RuntimeError;
            }
            // Keep retired backing vector alive so future malloc_dev never collides with freed addresses.
            retired_bufs.push_back(std::move(it->second));
            live_bufs.erase(it);
            return nc::VisionOpsResult::Ok;
        };
        o.memcpy_d2h = [this](int, void * dst_h, const void * src_d, size_t bytes) -> nc::VisionOpsResult {
            ++d2h_calls;
            if (fail_d2h_at > 0 && d2h_calls == fail_d2h_at) {
                if (throw_on_d2h) { throw std::runtime_error("injected sycl d2h exception"); }
                return nc::VisionOpsResult::RuntimeError;
            }
            std::memcpy(dst_h, src_d, bytes);
            return nc::VisionOpsResult::Ok;
        };
        o.memcpy_h2d_payload = [this](int, void * dst_d, const void * src_h, size_t bytes) -> nc::VisionOpsResult {
            ++h2d_payload_calls;
            if (fail_h2d_payload_at > 0 && h2d_payload_calls == fail_h2d_payload_at) {
                return nc::VisionOpsResult::RuntimeError;
            }
            std::memcpy(dst_d, src_h, bytes);
            return nc::VisionOpsResult::Ok;
        };
        o.memcpy_h2d_table = [this](int, void * dst_d, const void * src_h, size_t bytes,
                                    const char * tag) -> nc::VisionOpsResult {
            ++table_calls;
            if (!fail_table_tag.empty() && tag != nullptr && fail_table_tag == tag) {
                return nc::VisionOpsResult::RuntimeError;
            }
            if (fail_table_at > 0 && table_calls == fail_table_at) {
                return nc::VisionOpsResult::RuntimeError;
            }
            std::memcpy(dst_d, src_h, bytes);
            return nc::VisionOpsResult::Ok;
        };
        o.host_register_mapped = [this](int, void * host_ptr, size_t, uint8_t *& dev_ptr) -> nc::VisionOpsResult {
            ++host_reg_calls;
            dev_ptr = nullptr;
            if (fail_host_reg_at > 0 && host_reg_calls == fail_host_reg_at) {
                return nc::VisionOpsResult::Oom;
            }
            dev_ptr = static_cast<uint8_t *>(host_ptr);
            active_host_regs[host_ptr] = dev_ptr;
            return nc::VisionOpsResult::Ok;
        };
        o.host_unregister = [this](int, void * host_ptr) {
            ++host_unreg_calls;
            active_host_regs.erase(host_ptr);
        };
        o.drop_all_graphs = [this]() {
            ++drop_graphs_calls;
        };
        o.rebase_raw_cache = [this](const uint8_t * old_ptr, uint8_t * new_ptr) {
            for (auto it = raw_cache.begin(); it != raw_cache.end(); ) {
                if (it->second == old_ptr) {
                    if (new_ptr != nullptr) {
                        it->second = new_ptr;
                        ++it;
                    } else {
                        it = raw_cache.erase(it);
                    }
                } else {
                    ++it;
                }
            }
        };
        o.on_permanent_demotion = [this](const nc::VisionLendLayerView & lv, uint64_t demoted_vram_bytes,
                                         uint32_t live_demoted_experts) {
            if (lv.is_mtp) {
                vram_drafter = (vram_drafter >= demoted_vram_bytes) ? (vram_drafter - demoted_vram_bytes) : 0ull;
            } else {
                vram_pool = (vram_pool >= demoted_vram_bytes) ? (vram_pool - demoted_vram_bytes) : 0ull;
                const uint64_t lb = static_cast<uint64_t>(live_demoted_experts) * (lv.up_stride + lv.dn_stride);
                experts_vram_bytes = (experts_vram_bytes >= lb) ? (experts_vram_bytes - lb) : 0ull;
                experts_ram_bytes += lb;
                experts_vram = (experts_vram >= live_demoted_experts) ? (experts_vram - live_demoted_experts) : 0u;
                experts_ram += live_demoted_experts;
            }
            weights_bytes = (weights_bytes >= demoted_vram_bytes) ? (weights_bytes - demoted_vram_bytes) : 0ull;
        };
        o.on_host_backup_retained = [this](uint64_t bytes) {
            retained_bytes += bytes;
            ram_bytes      += bytes;
        };
        o.on_corrupted = [this](const char * reason) {
            corrupted = true;
            if (corrupt_reason.empty() && reason) { corrupt_reason = reason; }
        };
        return o;
    }

    uint64_t live_bytes_sum() const {
        uint64_t sum = 0;
        for (const auto & kv : live_bufs) { sum += kv.second->size(); }
        return sum;
    }

    bool ownership_balanced() const {
        if (allocs.size() != live_bufs.size()) { return false; }
        for (const auto & kv : allocs) {
            if (live_bufs.find(kv.second) == live_bufs.end()) { return false; }
        }
        return local_alloc_bytes == live_bytes_sum();
    }
};

// ---- 1. Registry lifetime, scoped tokens, exclusivity, RAII & concurrency ----------------------

void test_registry_lifecycle_and_exclusivity() {
    nc::vision_vram_lender out;
    CHECK(!nc::vision_get_vram_lender(7, out));

    int borrow_a = 0, release_a = 0;
    int borrow_b = 0, release_b = 0;

    nc::vision_vram_lender lender_a;
    lender_a.borrow = [&](size_t, void *& ctx) -> bool {
        ++borrow_a;
        ctx = reinterpret_cast<void *>(uintptr_t(0x1111));
        return true;
    };
    lender_a.release = [&](void * ctx) {
        CHECK(ctx == reinterpret_cast<void *>(uintptr_t(0x1111)));
        ++release_a;
    };

    nc::vision_vram_lender lender_b;
    lender_b.borrow = [&](size_t, void *& ctx) -> bool {
        ++borrow_b;
        ctx = reinterpret_cast<void *>(uintptr_t(0x2222));
        return true;
    };
    lender_b.release = [&](void * ctx) {
        CHECK(ctx == reinterpret_cast<void *>(uintptr_t(0x2222)));
        ++release_b;
    };

    const uint64_t tok_a = nc::vision_set_vram_lender(7, lender_a);
    CHECK(tok_a != 0u);
    CHECK(nc::vision_get_vram_lender(7, out));

    // Zero-byte loan MUST be rejected without invoking borrow
    {
        nc::vision_vram_lease lease;
        CHECK(!lease.acquire(7, 0u));
        CHECK(!lease.active());
        CHECK(borrow_a == 0);
    }

    // Overwrite device 7 with owner B, then clear owner A by token: owner B MUST stay active
    const uint64_t tok_b = nc::vision_set_vram_lender(7, lender_b);
    CHECK(tok_b != 0u && tok_b != tok_a);
    nc::vision_clear_vram_lender(7, tok_a);
    CHECK(nc::vision_get_vram_lender(7, out));

    // Single exclusive active lease per device + reacquire
    {
        nc::vision_vram_lease lease1;
        CHECK(lease1.acquire(7, 4096u));
        CHECK(lease1.active());
        CHECK(borrow_b == 1);

        // Concurrent second lease on same device MUST be rejected without calling borrow
        nc::vision_vram_lease lease2;
        CHECK(!lease2.acquire(7, 4096u));
        CHECK(!lease2.active());
        CHECK(borrow_b == 1);

        // Reacquire on same lease releases first then reacquires cleanly
        CHECK(lease1.acquire(7, 8192u));
        CHECK(lease1.active());
        CHECK(release_b == 1);
        CHECK(borrow_b == 2);
    }
    CHECK(release_b == 2);

    // Active-to-active move assignment across two devices
    const uint64_t tok_d8 = nc::vision_set_vram_lender(8, lender_a);
    CHECK(tok_d8 != 0u);
    {
        nc::vision_vram_lease la;
        nc::vision_vram_lease lb;
        CHECK(la.acquire(7, 1024u));  // owner B (borrow_b=3)
        CHECK(lb.acquire(8, 1024u));  // owner A (borrow_a=1)
        la = std::move(lb);           // MUST release dev 7 first, then hold dev 8
        CHECK(release_b == 3);
        CHECK(release_a == 0);
        CHECK(!lb.active());
        CHECK(la.active() && la.gpu_device() == 8);
    }
    CHECK(release_a == 1);

    // Throwing release callback must NOT terminate and must unlock device exclusivity
    nc::vision_vram_lender throw_lender;
    int throw_release_seen = 0;
    throw_lender.borrow = [](size_t, void *& ctx) { ctx = reinterpret_cast<void *>(uintptr_t(0x3333)); return true; };
    throw_lender.release = [&](void *) { ++throw_release_seen; throw std::runtime_error("release boom"); };
    const uint64_t tok_t = nc::vision_set_vram_lender(9, throw_lender);
    {
        nc::vision_vram_lease lease;
        CHECK(lease.acquire(9, 1024u));
    }
    CHECK(throw_release_seen == 1);
    {
        nc::vision_vram_lease lease;
        CHECK(lease.acquire(9, 1024u));
    }
    CHECK(throw_release_seen == 2);
    nc::vision_clear_vram_lender(9, tok_t);

    // Invalid inputs
    CHECK(nc::vision_set_vram_lender(-1, lender_a) == 0u);
    nc::vision_vram_lender incomplete;
    incomplete.borrow = lender_a.borrow;
    CHECK(nc::vision_set_vram_lender(10, incomplete) == 0u);
    CHECK(!nc::vision_get_vram_lender(10, out));

    // Active lease drain on teardown after replacement by a newer owner
    {
        std::atomic<bool> owner_a_alive{true};
        std::atomic<bool> lease_held{false};
        std::atomic<bool> clear_started{false};
        std::atomic<bool> clear_done{false};
        std::atomic<bool> release_saw_alive{false};

        nc::vision_vram_lender old_owner;
        old_owner.borrow = [&](size_t, void *& ctx) {
            ctx = reinterpret_cast<void *>(uintptr_t(0x7777));
            return true;
        };
        old_owner.release = [&](void *) {
            release_saw_alive.store(owner_a_alive.load(std::memory_order_acquire), std::memory_order_release);
        };
        const uint64_t old_tok = nc::vision_set_vram_lender(11, old_owner);

        std::thread holder([&]() {
            nc::vision_vram_lease lease;
            CHECK(lease.acquire(11, 1024u));
            lease_held.store(true, std::memory_order_release);
            while (!clear_started.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            CHECK(!clear_done.load(std::memory_order_acquire));
            lease.release();
        });

        while (!lease_held.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        // Newer owner B replaces owner A while owner A still has an active lease!
        const uint64_t new_tok = nc::vision_set_vram_lender(11, lender_b);
        CHECK(new_tok != 0u && new_tok != old_tok);

        // Clearing owner A by old_tok must wait until holder releases, while keeping owner B registered
        clear_started.store(true, std::memory_order_release);
        nc::vision_clear_vram_lender(11, old_tok);
        clear_done.store(true, std::memory_order_release);
        owner_a_alive.store(false, std::memory_order_release);
        holder.join();

        CHECK(release_saw_alive.load(std::memory_order_acquire));
        CHECK(nc::vision_get_vram_lender(11, out));
        nc::vision_clear_vram_lender(11, new_tok);
        CHECK(!nc::vision_get_vram_lender(11, out));
    }

    nc::vision_clear_vram_lender(7, tok_b);
    nc::vision_clear_vram_lender(8, tok_d8);
    CHECK(!nc::vision_get_vram_lender(7, out));
    CHECK(!nc::vision_get_vram_lender(8, out));
}

void test_early_return_cancellation_and_concurrent_same_device() {
    // Early return and simulated cancellation unwind lease automatically
    int active_now = 0;
    int total_borrows = 0;
    int total_releases = 0;
    nc::vision_vram_lender l;
    l.borrow = [&](size_t, void *& ctx) {
        ++total_borrows;
        ++active_now;
        ctx = reinterpret_cast<void *>(uintptr_t(1));
        return true;
    };
    l.release = [&](void *) {
        ++total_releases;
        --active_now;
    };
    const uint64_t tok = nc::vision_set_vram_lender(12, l);

    auto run_early_return = [&]() -> bool {
        nc::vision_vram_lease lease;
        if (!lease.acquire(12, 2048u)) { return false; }
        return false;  // early return before work completes
    };
    CHECK(!run_early_return());
    CHECK(active_now == 0 && total_borrows == 1 && total_releases == 1);

    bool cancelled_caught = false;
    try {
        nc::vision_vram_lease lease;
        CHECK(lease.acquire(12, 2048u));
        throw nc::vision_cancelled();
    } catch (const nc::vision_cancelled &) {
        cancelled_caught = true;
    }
    CHECK(cancelled_caught);
    CHECK(active_now == 0 && total_borrows == 2 && total_releases == 2);
    nc::vision_clear_vram_lender(12, tok);

    // Same-device concurrent registry replacement, exclusive lease acquisition, and teardown
    constexpr int kDev = 15;
    std::atomic<int> concurrent_active{0};
    std::atomic<int> max_concurrent{0};
    std::atomic<int> total_ok_acquires{0};
    std::atomic<bool> stop{false};

    std::vector<std::thread> workers;
    // 2 owner-churn threads replacing/clearing lenders on the SAME device
    for (int t = 0; t < 2; ++t) {
        workers.emplace_back([&]() {
            for (int i = 0; i < 60; ++i) {
                auto alive = std::make_shared<std::atomic<bool>>(true);
                nc::vision_vram_lender own;
                own.borrow = [&, alive](size_t, void *& ctx) {
                    CHECK(alive->load(std::memory_order_acquire));
                    const int cur = concurrent_active.fetch_add(1, std::memory_order_acq_rel) + 1;
                    int prev = max_concurrent.load(std::memory_order_relaxed);
                    while (cur > prev && !max_concurrent.compare_exchange_weak(prev, cur)) {}
                    ctx = reinterpret_cast<void *>(uintptr_t(0x99));
                    return true;
                };
                own.release = [&, alive](void *) {
                    CHECK(alive->load(std::memory_order_acquire));
                    concurrent_active.fetch_sub(1, std::memory_order_acq_rel);
                };
                const uint64_t tk = nc::vision_set_vram_lender(kDev, std::move(own));
                std::this_thread::sleep_for(std::chrono::microseconds(150));
                nc::vision_clear_vram_lender(kDev, tk);
                alive->store(false, std::memory_order_release);
            }
        });
    }
    // 3 borrower threads contending for exclusive leases on the SAME device
    for (int t = 0; t < 3; ++t) {
        workers.emplace_back([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                nc::vision_vram_lease lease;
                if (lease.acquire(kDev, 4096u)) {
                    total_ok_acquires.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    lease.release();
                } else {
                    std::this_thread::yield();
                }
            }
        });
    }
    workers[0].join();
    workers[1].join();
    stop.store(true, std::memory_order_release);
    for (size_t i = 2; i < workers.size(); ++i) { workers[i].join(); }

    CHECK(concurrent_active.load() == 0);
    CHECK(max_concurrent.load() <= 1);
    CHECK(total_ok_acquires.load() > 0);
    nc::vision_vram_lender check_out;
    CHECK(!nc::vision_get_vram_lender(kDev, check_out));
}

// ---- 2. Budget math, deficit-vs-margin refusal, UMA & host headroom ----------------------------

void test_budget_and_deficit_policy() {
    const size_t MiB = static_cast<size_t>(1u) << 20;

    CHECK(nc::vision_lend_target_bytes(0u) == 0u);
    CHECK(nc::vision_lend_target_bytes(100u * MiB) == 116u * MiB);
    CHECK(nc::vision_lend_target_bytes(std::numeric_limits<size_t>::max() - 4u, 16u * MiB) ==
          std::numeric_limits<size_t>::max());

    std::vector<nc::vision_lend_candidate> cands = {
        {0, 100u * MiB, 500u, false},
        {1, 150u * MiB,  10u, false},
        {2, 200u * MiB,  10u, false},
        {3,   0u,         0u, false},
    };
    // Total reclaimable = 450 MiB.
    // Request 460 MiB (actual deficit > total reclaimable) -> MUST refuse (empty)!
    size_t freed = 999u;
    auto picked = nc::vision_select_lend_candidates(cands, 460u * MiB, nc::kVisionLendMarginBytes, &freed);
    CHECK(picked.empty());
    CHECK(freed == 0u);

    // Request 445 MiB (actual deficit <= 450 MiB, even though 445 + 16 = 461 > 450) -> MUST accept!
    picked = nc::vision_select_lend_candidates(cands, 445u * MiB, nc::kVisionLendMarginBytes, &freed);
    CHECK(picked.size() == 3u);
    CHECK(freed == 450u * MiB);

    // Request 180 MiB -> target 196 MiB -> single coldest largest layer #2 (200 MiB) suffices
    picked = nc::vision_select_lend_candidates(cands, 180u * MiB, nc::kVisionLendMarginBytes, &freed);
    CHECK(picked.size() == 1u && cands[picked[0]].layer_index == 2u);
    CHECK(freed == 200u * MiB);

    // Policy checks: UMA shared pool, UMA direct, integrated without dedicated carveout, repeatable, host headroom
    nc::VisionLendDevicePolicy p;
    p.di = 0;
    p.host_mem_total = uint64_t{16} << 30;
    p.host_mem_avail = uint64_t{4} << 30;
    p.host_commit_avail = uint64_t{4} << 30;
    CHECK(nc::vision_lend_device_allowed(p));
    CHECK(nc::vision_lend_host_headroom_ok(p, 512u * MiB));

    auto p_uma = p; p_uma.integrated = true; p_uma.uma_shares_ram = true;
    CHECK(!nc::vision_lend_device_allowed(p_uma));

    auto p_dir = p; p_dir.uma_direct = true;
    CHECK(!nc::vision_lend_device_allowed(p_dir));

    auto p_igpu_unk = p; p_igpu_unk.integrated = true; p_igpu_unk.uma_shares_ram = false; p_igpu_unk.uma_dedicated_free = 0;
    CHECK(!nc::vision_lend_device_allowed(p_igpu_unk));

    auto p_rep = p; p_rep.repeatable = true;
    CHECK(!nc::vision_lend_device_allowed(p_rep));

    auto p_corr = p; p_corr.backend_corrupted = true;
    CHECK(!nc::vision_lend_device_allowed(p_corr));

    // Host headroom refusal: 4 GiB avail, 1 GiB OS reserve -> 3 GiB usable; 3.5 GiB refused!
    CHECK(!nc::vision_lend_host_headroom_ok(p, 3584u * MiB));
    auto p_noavail = p; p_noavail.host_mem_avail = 0;
    CHECK(!nc::vision_lend_host_headroom_ok(p_noavail, 64u * MiB));
    auto p_nocommit = p; p_nocommit.host_commit_avail = 600u * MiB;
    CHECK(!nc::vision_lend_host_headroom_ok(p_nocommit, 512u * MiB));
    auto p_retcap = p; p_retcap.retained_backup_bytes = 900u * MiB; p_retcap.max_retained_plus_lend = 1024u * MiB;
    CHECK(!nc::vision_lend_host_headroom_ok(p_retcap, 200u * MiB));
}

// ---- 3. Finding 01: SYCL hot-swap slot identity A -> B + relocated address ---------------------

void test_sycl_hotswap_slot_identity_and_relocation() {
    // Subcase A: Full restoration to a DIFFERENT relocated address after SYCL hot-swap A(0) -> B(5)
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, /*n_exp=*/8, /*n_vram_slots=*/4, 64, 64,
                                          nc::VisionDemoteMode::HostStage, false, true, false);
        uint8_t * const orig_up = l.up_vram_d;
        uint8_t * const orig_dn = l.dn_vram_d;

        // Simulate SYCL hot-swap replacing A=0 with B=5 in slot 0 while leaving vram_slot_eid STALE!
        std::memset(orig_up, 0x5Au, 64);  // Expert B's unique up payload
        std::memset(orig_dn, 0xA5u, 64);  // Expert B's unique dn payload
        l.exp_tier[0]      = 1u;
        l.up_ptrs_h[0]     = nullptr;
        l.dn_ptrs_h[0]     = nullptr;
        l.up_ptrs_dec_h[0] = nullptr;
        l.dn_ptrs_dec_h[0] = nullptr;
        l.eid_slot[0]      = -1;

        l.exp_tier[5]      = 0u;
        l.up_ptrs_h[5]     = orig_up;
        l.dn_ptrs_h[5]     = orig_dn;
        l.up_ptrs_dec_h[5] = orig_up;
        l.dn_ptrs_dec_h[5] = orig_dn;
        l.slot_eid[0]      = 5;
        l.eid_slot[5]      = 0;
        // Deliberately leave vram_slot_eid[0] = 0, vram_slot_of[0] = 0, vram_slot_of[5] = -1 (stale!)
        CHECK(l.vram_slot_eid[0] == 0);

        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker();
        auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));
        CHECK(tx != nullptr && tx->lent.size() == 1u);
        CHECK(tx->lent[0].slot_to_eid[0] == 5);
        CHECK(l.up_vram_d == nullptr && l.dn_vram_d == nullptr);

        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredFull);
        CHECK(sum.restored_experts == 4u && sum.total_experts == 4u);
        CHECK(sum.addr_changed && sum.graphs_dropped);
        CHECK(!h.corrupted && h.ownership_balanced());
        CHECK(l.up_vram_d != orig_up && l.dn_vram_d != orig_dn);

        // Both forward and inverse slot maps MUST now be strictly synchronized to B=5!
        CHECK(l.slot_eid[0] == 5 && l.vram_slot_eid[0] == 5);
        CHECK(l.eid_slot[5] == 0 && l.vram_slot_of[5] == 0);
        CHECK(l.eid_slot[0] == -1 && l.vram_slot_of[0] == -1);

        // Live tables, decode tables, and device mirrors MUST point to NEW relocated address for B=5, null for A=0!
        CHECK(l.up_ptrs_h[5] == l.up_vram_d && l.dn_ptrs_h[5] == l.dn_vram_d);
        CHECK(l.up_ptrs_dec_h[5] == l.up_vram_d && l.dn_ptrs_dec_h[5] == l.dn_vram_d);
        CHECK(l.dev_up_table[5] == l.up_vram_d && l.dev_dn_table[5] == l.dn_vram_d);
        CHECK(l.dev_up_table_dec[5] == l.up_vram_d && l.dev_dn_table_dec[5] == l.dn_vram_d);
        CHECK(l.up_ptrs_h[0] == nullptr && l.dev_up_table[0] == nullptr);

        // Payload bytes at new address match B's exact bytes; raw_cache rebased!
        CHECK(l.up_vram_d[0] == 0x5Au && l.up_vram_d[63] == 0x5Au);
        CHECK(l.dn_vram_d[0] == 0xA5u && l.dn_vram_d[63] == 0xA5u);
        CHECK(h.raw_cache[0] == l.up_vram_d && h.raw_cache[1] == l.dn_vram_d);
    }

    // Subcase B: Restore OOM demotion after SYCL hot-swap A(0) -> B(5) attaches saved host bytes to B, NOT A
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::HostStage, false, false, false);
        std::memset(l.up_vram_d, 0x77u, 64);
        std::memset(l.dn_vram_d, 0x88u, 64);
        l.exp_tier[0] = 1u; l.up_ptrs_h[0] = nullptr; l.dn_ptrs_h[0] = nullptr; l.eid_slot[0] = -1;
        l.exp_tier[5] = 0u; l.up_ptrs_h[5] = l.up_vram_d; l.dn_ptrs_h[5] = l.dn_vram_d;
        l.slot_eid[0] = 5;  l.eid_slot[5] = 0;

        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker();
        auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_malloc_at = 1;
        h.fail_malloc_kind = nc::VisionOpsResult::Oom;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredWithDemotion);
        CHECK(!h.corrupted && h.ownership_balanced());
        CHECK(!l.has_ssd);
        CHECK(l.exp_tier[5] == 1u && l.dev_exp_tier[5] == 1u);
        CHECK(l.backing_up_h[5] != nullptr && l.backing_up_h[5][0] == 0x77u);
        CHECK(l.backing_dn_h[5] != nullptr && l.backing_dn_h[5][0] == 0x88u);
        CHECK(l.backing_up_h[0] == nullptr);
    }
}

// ---- 4. Layout eligibility matrix (full/TP/draft/in-place-CPU/HIP-SDMA/UMA/--repeatable) -------

void test_layout_eligibility_and_policies() {
    // Full non-tabled layer excluded
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::None);
        l.is_full = true;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
        CHECK(h.free_calls == 0 && h.ownership_balanced());
    }

    // TP layer excluded
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
        l.is_tp = true;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
        CHECK(h.free_calls == 0);
    }

    // Non-tabled draft layer excluded; tiered draft layer eligible
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::None, /*is_mtp=*/true);
        l.is_full = true;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
    }
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT, /*is_mtp=*/true);
        const uint64_t drafter0 = h.vram_drafter;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
        h.fail_malloc_at = 1;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredWithDemotion);
        CHECK(h.vram_drafter == 0u && drafter0 == 512u);
        CHECK(!h.corrupted && h.ownership_balanced());
    }

    // In-place CPU experts (MAYA_NC_MMAP_EXPERTS=1) without RAM partitions & without host_stage excluded
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
        l.cpu_in_place   = true;
        l.ram_n_parts    = 0;
        l.has_host_stage = false;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
        CHECK(h.free_calls == 0);
    }

    // HIP SDMA with no SSD ring: demotes cleanly to backing_up_h/backing_dn_h with has_ssd == false!
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::HipSdmaAllT);
        l.has_ssd = false;
        std::memset(l.up_vram_d + 128, 0x3Eu, 64);  // slot 2 up
        std::memset(l.dn_vram_d + 128, 0x4Fu, 64);  // slot 2 dn
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));
        h.fail_malloc_at = 1;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredWithDemotion);
        CHECK(!h.corrupted && !l.has_ssd && h.host_reg_calls == 0);
        CHECK(l.exp_tier[2] == 1u && l.ram_slot_of[2] == -1);
        CHECK(l.backing_up_h[2] != nullptr && l.backing_up_h[2][0] == 0x3Eu);
        CHECK(l.backing_dn_h[2] != nullptr && l.backing_dn_h[2][0] == 0x4Fu);
    }

    // HIP SDMA lacking valid staging capacity (demote_mode == None) excluded cleanly
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::None);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
        CHECK(h.free_calls == 0);
    }

    // Mixed-helper layer excluded
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
        l.has_helper = true;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
        CHECK(h.free_calls == 0);
    }

    // UMA shared pool refused before mutating state
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
        auto pol = h.default_policy();
        pol.integrated = true;
        pol.uma_shares_ram = true;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(pol, views, 128u, tr, ops, tx, 0u));
        CHECK(h.free_calls == 0 && h.sync_calls == 0);
    }

    // --repeatable refusal on borrow + defense-in-depth fatal latch (no demotion) on restore OOM
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
        auto pol = h.default_policy();
        pol.repeatable = true;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(pol, views, 128u, tr, ops, tx, 0u));
        CHECK(h.free_calls == 0 && h.ownership_balanced());

        // Borrow non-repeatable, then set tx->repeatable = true to verify release forbids demotion
        pol.repeatable = false;
        CHECK(nc::vision_lend_plan_and_borrow(pol, views, 128u, tr, ops, tx, 0u));
        tx->repeatable = true;
        h.fail_malloc_at = 1;
        h.fail_malloc_kind = nc::VisionOpsResult::Oom;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
        CHECK(sum.demoted_layers == 0u);
        CHECK(h.corrupted && !l.has_ssd);
        CHECK(h.retained_host_bufs.size() == 2u);
    }
}

// ---- 5. Finding 05: Remote-helper HOT mode relocation, demotion, disconnect & local retry ------

void test_rhelper_relocation_demotion_and_disconnect() {
    auto make_rh_layer = [](FakeGpuHarness & h, nc::VisionDemoteMode mode) -> FakeLayer {
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, mode, false, true, true);
        // Experts 0,1 live on Lead VRAM (tier 0); experts 2,3 live on Remote Helper (tier 3) with
        // local backup in Lead VRAM slots 2,3 (rhelper_backup_tier_h == 0).
        for (uint32_t e = 2; e < 4; ++e) {
            l.exp_tier[e]         = 3u;
            l.up_ptrs_h[e]        = nullptr;
            l.dn_ptrs_h[e]        = nullptr;
            l.up_ptrs_dec_h[e]    = nullptr;
            l.dn_ptrs_dec_h[e]    = nullptr;
            l.dev_up_table[e]     = nullptr;
            l.dev_dn_table[e]     = nullptr;
            l.dev_up_table_dec[e] = nullptr;
            l.dev_dn_table_dec[e] = nullptr;
            l.dev_exp_tier[e]     = 3u;
        }
        std::memset(l.up_vram_d + 2 * 64, 0xD2u, 64);
        std::memset(l.dn_vram_d + 2 * 64, 0xE2u, 64);
        return l;
    };

    // Subcase A: Relocation updates live, decode, AND rhelper_backup_* while preserving tier 3 ownership
    {
        FakeGpuHarness h;
        FakeLayer l = make_rh_layer(h, nc::VisionDemoteMode::CpuMoeAllT);
        uint8_t * const orig_up = l.up_vram_d;
        uint8_t * const orig_dn = l.dn_vram_d;

        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredFull);
        CHECK(!h.corrupted && l.up_vram_d != orig_up && l.dn_vram_d != orig_dn);

        // Remote ownership preserved for experts 2,3; backup pointers rebased to NEW allocation!
        CHECK(l.exp_tier[2] == 3u && l.up_ptrs_h[2] == nullptr && l.up_ptrs_dec_h[2] == nullptr);
        CHECK(l.rhelper_backup_tier_h[2] == 0u);
        CHECK(l.rhelper_backup_up_h[2] == l.up_vram_d + 2 * 64);
        CHECK(l.rhelper_backup_dn_h[2] == l.dn_vram_d + 2 * 64);
        CHECK(l.rhelper_backup_up_h[2][0] == 0xD2u && l.rhelper_backup_dn_h[2][0] == 0xE2u);

        // Simulate disconnect failover: restoring rhelper_backup_* gives valid relocated pointers (zero stale)
        l.up_ptrs_h = l.rhelper_backup_up_h;
        l.dn_ptrs_h = l.rhelper_backup_dn_h;
        l.exp_tier  = l.rhelper_backup_tier_h;
        CHECK(l.up_ptrs_h[2] == l.up_vram_d + 2 * 64 && l.up_ptrs_h[2] != orig_up + 2 * 64);
    }

    // Subcase B: OOM demotion under CpuMoeAllT + helper disconnect + local CPU retry
    {
        FakeGpuHarness h;
        FakeLayer l = make_rh_layer(h, nc::VisionDemoteMode::CpuMoeAllT);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_malloc_at = 1;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredWithDemotion);
        CHECK(!h.corrupted && !l.has_ssd);

        // Experts 0,1 demoted to tier 1; experts 2,3 keep remote ownership (tier 3) live,
        // while rhelper_backup_* is updated uniformly to tier 1 + null ptr + saved host backing!
        CHECK(l.exp_tier[0] == 1u && l.up_ptrs_h[0] == nullptr && l.up_ptrs_dec_h[0] == nullptr);
        CHECK(l.exp_tier[2] == 3u && l.up_ptrs_h[2] == nullptr && l.up_ptrs_dec_h[2] == nullptr);
        CHECK(l.rhelper_backup_tier_h[2] == 1u && l.rhelper_backup_up_h[2] == nullptr && l.rhelper_backup_dn_h[2] == nullptr);
        CHECK(l.backing_up_h[2] != nullptr && l.backing_up_h[2][0] == 0xD2u);
        CHECK(l.backing_dn_h[2] != nullptr && l.backing_dn_h[2][0] == 0xE2u);

        // Simulate disconnect + local retry check (matches finish_rhelper_moe logic)
        l.up_ptrs_h = l.rhelper_backup_up_h;
        l.dn_ptrs_h = l.rhelper_backup_dn_h;
        l.exp_tier  = l.rhelper_backup_tier_h;
        const bool hot_gpu_recompute_ok = (l.up_ptrs_h[2] != nullptr && l.dn_ptrs_h[2] != nullptr);
        CHECK(!hot_gpu_recompute_ok);  // takes safe CPU retry using backing_up_h[2]/backing_dn_h[2]!
    }

    // Subcase C: OOM demotion under MappedHost + helper disconnect -> valid mapped pointers on retry
    {
        FakeGpuHarness h;
        FakeLayer l = make_rh_layer(h, nc::VisionDemoteMode::MappedHost);
        uint8_t * const orig_up = l.up_vram_d;
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_malloc_at = 1;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredWithDemotion);
        CHECK(!h.corrupted && !l.has_ssd && h.active_host_regs.size() == 2u);
        CHECK(l.exp_tier[2] == 3u && l.up_ptrs_h[2] == nullptr);
        CHECK(l.rhelper_backup_tier_h[2] == 1u);
        CHECK(l.rhelper_backup_up_h[2] != nullptr && l.rhelper_backup_up_h[2] != orig_up + 2 * 64);
        CHECK(l.rhelper_backup_up_h[2][0] == 0xD2u);
    }
}

// ---- 6. Findings 06 & 07: Exhaustive injectable failure matrix ---------------------------------

void test_injectable_failure_matrix() {
    // A. Borrow-time failures before freeing (set_device, sync, sync exception, 1st/2nd host alloc, 1st/2nd D2H + throw)
    for (int mode = 0; mode < 8; ++mode) {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64);
        if (mode == 0) { h.fail_set_dev_at = 1; }
        if (mode == 1) { h.fail_sync_at = 1; }
        if (mode == 2) { h.fail_sync_at = 1; h.throw_on_sync = true; }
        if (mode == 3) { h.fail_host_alloc_at = 1; }
        if (mode == 4) { h.fail_host_alloc_at = 2; }
        if (mode == 5) { h.fail_d2h_at = 1; }
        if (mode == 6) { h.fail_d2h_at = 2; }
        if (mode == 7) { h.fail_d2h_at = 2; h.throw_on_d2h = true; }

        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));
        CHECK(tx == nullptr && h.free_calls == 0 && !h.corrupted && h.ownership_balanced());
        CHECK(l.up_vram_d != nullptr && l.dn_vram_d != nullptr);
    }

    // B. Failure on a LATER layer (layer 1 fails 2nd host alloc and 2nd D2H -> rolls back layer 0 cleanly!)
    for (int later_mode = 0; later_mode < 2; ++later_mode) {
        FakeGpuHarness h;
        FakeLayer l0 = h.make_tiered_layer(0, 8, 4, 64, 64);
        FakeLayer l1 = h.make_tiered_layer(1, 8, 4, 64, 64);
        if (later_mode == 0) { h.fail_host_alloc_at = 4; }  // layer 1's 2nd host alloc
        else                 { h.fail_d2h_at = 4; }         // layer 1's 2nd D2H copy

        std::vector<nc::VisionLendLayerView> views = {l0.view(), l1.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 900u, tr, ops, tx, 0u));
        CHECK(tx == nullptr && !h.corrupted && h.ownership_balanced());
        CHECK(l0.up_vram_d != nullptr && l0.dn_vram_d != nullptr);
        CHECK(l1.up_vram_d != nullptr && l1.dn_vram_d != nullptr);
        CHECK(h.drop_graphs_calls >= 1);
    }

    // C. Borrow cudaFree failures: 1st free (up) and 2nd free (dn = partial pair!) + exception
    for (int fmode = 0; fmode < 3; ++fmode) {
        FakeGpuHarness h;
        FakeLayer l0 = h.make_tiered_layer(0, 8, 4, 64, 64);
        FakeLayer l1 = h.make_tiered_layer(1, 8, 4, 64, 64);
        uint8_t * const l1_orig_up = l1.up_vram_d;
        uint8_t * const l1_orig_dn = l1.dn_vram_d;
        if (fmode == 0) { h.fail_free_at = 3; }                          // layer 1 up free fails
        if (fmode == 1) { h.fail_free_at = 4; }                          // layer 1 dn free fails (partial pair!)
        if (fmode == 2) { h.fail_free_at = 4; h.throw_on_free = true; }  // layer 1 dn free throws!

        std::vector<nc::VisionLendLayerView> views = {l0.view(), l1.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 900u, tr, ops, tx, 0u));
        CHECK(tx == nullptr && h.corrupted && h.drop_graphs_calls >= 1);
        CHECK(h.ownership_balanced());
        if (fmode == 0) {
            CHECK(l1.up_vram_d == l1_orig_up && l1.dn_vram_d == l1_orig_dn);
        } else {
            // Partial pair rolled back: up restored at new addr, dn stayed at orig_dn!
            CHECK(l1.up_vram_d != nullptr && l1.up_vram_d != l1_orig_up);
            CHECK(l1.dn_vram_d == l1_orig_dn);
        }
        // Sticky corruption latch refuses subsequent borrow!
        CHECK(!nc::vision_lend_plan_and_borrow(h.default_policy(), views, 128u, tr, ops, tx, 0u));
    }

    // D. Restore malloc failures: 1st OOM, 2nd OOM (checks cleanup of 1st alloc!), 1st/2nd RuntimeError
    for (int mmode = 0; mmode < 4; ++mmode) {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_malloc_at = (mmode % 2 == 0) ? 1 : 2;
        h.fail_malloc_kind = (mmode < 2) ? nc::VisionOpsResult::Oom : nc::VisionOpsResult::RuntimeError;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        if (mmode < 2) {
            CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredWithDemotion);
            CHECK(!h.corrupted && sum.restored_experts == 0u && sum.demoted_layers == 1u);
        } else {
            // RuntimeError is NOT treated as OOM demotion -> latches backend_corrupted_!
            CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
            CHECK(h.corrupted && sum.restored_experts == 0u && sum.demoted_layers == 0u);
        }
        CHECK(h.ownership_balanced() && !l.has_ssd && h.retained_host_bufs.size() == 2u);
    }

    // E. Restore H2D payload upload failures (1st up and 2nd dn) -> RuntimeError latch, NOT OOM demotion
    for (int pfail = 1; pfail <= 2; ++pfail) {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_h2d_payload_at = pfail;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
        CHECK(h.corrupted && sum.restored_experts == 0u && sum.demoted_layers == 0u);
        CHECK(h.ownership_balanced() && h.retained_host_bufs.size() == 2u && h.drop_graphs_calls >= 1);
    }

    // F. Restore table upload failures (each of up_table, dn_table, up_table_dec, dn_table_dec)
    const char * restore_tags[4] = {"up_table", "dn_table", "up_table_dec", "dn_table_dec"};
    for (const char * tag : restore_tags) {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT, false, true);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_table_tag = tag;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
        CHECK(h.corrupted && sum.restored_experts == 0u);
        CHECK(h.ownership_balanced() && h.retained_host_bufs.size() == 2u && h.drop_graphs_calls >= 1);
    }

    // G. Demotion table upload failures (each of up_table, dn_table, up_table_dec, dn_table_dec, exp_tier)
    const char * demote_tags[5] = {"up_table", "dn_table", "up_table_dec", "dn_table_dec", "exp_tier"};
    for (const char * tag : demote_tags) {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT, false, true);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        const uint64_t w0 = h.weights_bytes;
        h.fail_malloc_at = 1;
        h.fail_table_tag = tag;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
        CHECK(h.corrupted && !l.has_ssd && h.drop_graphs_calls >= 1);
        CHECK(sum.demoted_layers == 0u && h.weights_bytes == w0);
    }

    // H. MappedHost host_register failures (1st up and 2nd dn -> unregisters 1st, NEVER sets has_ssd, latches corrupted)
    for (int rfail = 1; rfail <= 2; ++rfail) {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::MappedHost);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_malloc_at = 1;
        h.fail_host_reg_at = rfail;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
        CHECK(h.corrupted && !l.has_ssd);
        CHECK(h.active_host_regs.empty());
        CHECK(h.host_unreg_calls == (rfail == 2 ? 1 : 0));
        CHECK(h.retained_host_bufs.size() == 2u);
    }

    // I. Restore set_device failure & cleanup cudaFree failure after 2nd malloc OOM
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_set_dev_at = h.set_dev_calls + 1;
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
        CHECK(h.corrupted && h.retained_host_bufs.size() == 2u && h.drop_graphs_calls >= 1);
    }
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64);
        std::vector<nc::VisionLendLayerView> views = {l.view()};
        auto tr = h.tracker(); auto ops = h.ops();
        std::unique_ptr<nc::VisionLendTransaction> tx;
        CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 256u, tr, ops, tx, 0u));

        h.fail_malloc_at = 2;
        h.fail_free_at = h.free_calls + 1;  // cleanup cudaFree(new_up) fails!
        const auto sum = nc::vision_lend_release(*tx, tr, ops);
        CHECK(sum.status == nc::VisionLendReleaseStatus::Corrupted);
        CHECK(h.corrupted && sum.demoted_layers == 0u);
    }
}

// ---- 7. Findings 12 & 13: Residency accounting, raw_cache, resident-only coldness score --------

void test_residency_accounting_and_coldness_score() {
    FakeGpuHarness h;
    FakeLayer l0 = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
    FakeLayer l1 = h.make_tiered_layer(1, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);

    // Layer 0: resident GPU slots [0..3] are COLD (total = 4), offloaded slots [4..7] are HOT (1,000,000),
    // and overlapping exp_hits is huge (999,999). Resident score MUST be 4 (not polluted!).
    for (uint32_t e = 0; e < 4; ++e) { l0.exp_counts[e] = 1u; l0.exp_hits[e] = 999999u; }
    for (uint32_t e = 4; e < 8; ++e) { l0.exp_counts[e] = 250000u; }

    // Layer 1: resident GPU slots [0..3] are WARM (total = 400), offloaded slots [4..7] are 0.
    for (uint32_t e = 0; e < 4; ++e) { l1.exp_counts[e] = 100u; }

    std::vector<nc::VisionLendLayerView> views = {l0.view(), l1.view()};
    auto tr = h.tracker(); auto ops = h.ops();
    std::unique_ptr<nc::VisionLendTransaction> tx;

    // Request 512 bytes (1 layer): MUST pick layer 0 (cold resident slots=4), NOT layer 1 (400)!
    CHECK(nc::vision_lend_plan_and_borrow(h.default_policy(), views, 512u, tr, ops, tx, 0u));
    CHECK(tx != nullptr && tx->lent.size() == 1u);
    CHECK(tx->lent[0].layer.layer_idx == 0u);

    // Permanent demotion of layer 0 updates ALL residency totals and invalidates raw_cache entries!
    const uint64_t w0 = h.weights_bytes;
    const uint64_t p0 = h.vram_pool;
    const uint64_t r0 = h.ram_bytes;
    const uint32_t ev0 = h.experts_vram;
    const uint32_t er0 = h.experts_ram;
    h.fail_malloc_at = 1;
    const auto sum = nc::vision_lend_release(*tx, tr, ops);
    CHECK(sum.status == nc::VisionLendReleaseStatus::RestoredWithDemotion);
    CHECK(h.weights_bytes == w0 - 512u);
    CHECK(h.vram_pool == p0 - 512u);
    CHECK(h.ram_bytes == r0 + 512u);
    CHECK(h.retained_bytes == 512u);
    CHECK(h.experts_vram == ev0 - 4u);
    CHECK(h.experts_ram == er0 + 4u);
    CHECK(h.raw_cache.find(0) == h.raw_cache.end());
    CHECK(h.raw_cache.find(1) == h.raw_cache.end());
    CHECK(h.raw_cache.find(2) != h.raw_cache.end());
    CHECK(h.ownership_balanced());
}

void test_r2_polish_regressions() {
    // R2-03: Zero-filled exp_counts_row must fall through to exp_hits.
    {
        FakeGpuHarness h;
        FakeLayer l = h.make_tiered_layer(0, 8, 4, 64, 64, nc::VisionDemoteMode::CpuMoeAllT);
        for (uint32_t e = 0; e < 4; ++e) {
            l.exp_counts[e] = 0u;
            l.exp_hits[e] = 17u;
        }
        std::vector<int32_t> slot_to_eid = {0, 1, 2, 3};
        CHECK(nc::vision_score_resident_layer(l.view(), slot_to_eid) == 68u);
    }

    // R2-04: Clearing with owner_token == 0 drains and removes retired replaced slots too.
    {
        constexpr int kDev = 73;
        int live_calls = 0;
        nc::vision_vram_lender old_lender;
        old_lender.borrow = [](size_t, void *&) { return false; };
        old_lender.release = [](void *) noexcept {};
        nc::vision_vram_lender new_lender;
        new_lender.borrow = [&live_calls](size_t, void *& ctx) {
            ++live_calls;
            ctx = &live_calls;
            return true;
        };
        new_lender.release = [](void *) noexcept {};
        const uint64_t tok1 = nc::vision_set_vram_lender(kDev, old_lender);
        const uint64_t tok2 = nc::vision_set_vram_lender(kDev, new_lender);
        CHECK(tok1 != 0 && tok2 != 0 && tok1 != tok2);
        {
            nc::vision_vram_lease lease;
            CHECK(lease.acquire(kDev, 4096u));
            CHECK(lease.active() && live_calls == 1);
        }
        // Clear by token 0 must retire both the active slot and the earlier replaced slot on kDev.
        nc::vision_clear_vram_lender(kDev, 0);
        nc::vision_vram_lender probe{};
        CHECK(!nc::vision_get_vram_lender(kDev, probe));
        // Repeated token-0 clear must be safe and clean.
        nc::vision_clear_vram_lender(kDev, 0);
        CHECK(!nc::vision_get_vram_lender(kDev, probe));
    }
}

}  // namespace

int main() {
    test_registry_lifecycle_and_exclusivity();
    test_early_return_cancellation_and_concurrent_same_device();
    test_budget_and_deficit_policy();
    test_sycl_hotswap_slot_identity_and_relocation();
    test_layout_eligibility_and_policies();
    test_rhelper_relocation_demotion_and_disconnect();
    test_injectable_failure_matrix();
    test_residency_accounting_and_coldness_score();
    test_r2_polish_regressions();
    if (g_failures > 0) {
        std::fprintf(stderr, "nc_test_vision_vram_lend: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("nc_test_vision_vram_lend: ALL PASS\n");
    return 0;
}
