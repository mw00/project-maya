// include/strata/core/shared_kv_plan.hpp - Pure-CPU refcounted paged KV & CoW state machine (header-only, CPU).
//
// Shared by shared_kv_pool.cpp (GPU runtime) and shared_kv_pool_test.cpp (Tier-0 CPU unit tests).
// Guarantees atomic allocation (no partial leak/desync on page exhaustion), O(1) prefix sharing via
// refcount++, and lazy Copy-on-Write split detection on partial page boundaries.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct SharedKvCowCopy {
    int32_t src = -1;
    int32_t dst = -1;
};

struct SharedKvPrepareResult {
    bool ok = false;
    int64_t dirty_lo = 0;
    int64_t dirty_hi = -1;
    std::vector<SharedKvCowCopy> cow_copies;
};

struct SharedKvPageRun {
    int64_t logical_start = 0;
    int32_t phys_start = 0;
    int64_t count = 0;
};

struct SharedKvCopyRun {
    int32_t src_start = 0;
    int32_t dst_start = 0;
    int64_t count = 0;
};

/// Pure-CPU refcounted physical page allocator (caller holds external mutex if shared across threads).
struct SharedKvPageCore {
    int64_t total_pages = 0;
    int64_t page_size = 4;
    std::vector<uint32_t> refcount;
    std::vector<int32_t> free_list;
    int64_t used_pages = 0;
    int64_t peak_used_pages = 0;
    uint64_t alloc_ops = 0;
    uint64_t free_ops = 0;
    uint64_t cow_page_copies = 0;
    uint64_t prefix_share_calls = 0;
    uint64_t prefix_shared_pages = 0;
    uint64_t evict_ops = 0;
    uint64_t evicted_pages = 0;

    void init(int64_t n_pages, int64_t ps = 4) {
        total_pages = n_pages > 0 ? n_pages : 0;
        page_size = ps > 0 ? ps : 4;
        refcount.assign((size_t) total_pages, 0u);
        free_list.resize((size_t) total_pages);
        // Stack pops from back: place 0 at back so first allocations hand out 0, 1, 2, ...
        for (int64_t i = 0; i < total_pages; ++i)
            free_list[(size_t) i] = (int32_t) (total_pages - 1 - i);
        used_pages = 0;
        peak_used_pages = 0;
        alloc_ops = 0;
        free_ops = 0;
        cow_page_copies = 0;
        prefix_share_calls = 0;
        prefix_shared_pages = 0;
        evict_ops = 0;
        evicted_pages = 0;
    }

    int64_t free_pages() const { return (int64_t) free_list.size(); }

    /// Exact number of physical pages `prepare_write` would need for [pos0, pos0 + n_tokens), or -1 if invalid/OOB.
    int64_t estimate_write_pages(const int32_t* host_pt, int64_t max_pages, int64_t pos0, int64_t n_tokens) const {
        if (n_tokens <= 0) return 0;
        if (pos0 < 0 || host_pt == nullptr) return -1;
        const int64_t p0 = pos0 / page_size;
        const int64_t p1 = (pos0 + n_tokens - 1) / page_size;
        if (p1 >= max_pages) return -1;
        int64_t need = 0;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = host_pt[p];
            if (phys < 0 || refcount[(size_t) phys] != 1u) ++need;
        }
        return need;
    }

    /// Count of pages in [0, active_pages) currently owned exclusively (refcount == 1) by `host_pt`.
    int64_t exclusive_pages(const int32_t* host_pt, int64_t active_pages) const {
        if (host_pt == nullptr || active_pages <= 0) return 0;
        int64_t owned = 0;
        for (int64_t p = 0; p < active_pages; ++p) {
            const int32_t phys = host_pt[p];
            if (phys >= 0 && (size_t) phys < refcount.size() && refcount[(size_t) phys] == 1u) ++owned;
        }
        return owned;
    }

    void release_from(int32_t* host_pt, int64_t& active_pages, int64_t first_logical_page) {
        if (host_pt == nullptr) return;
        if (first_logical_page < 0) first_logical_page = 0;
        if (first_logical_page >= active_pages) return;
        for (int64_t p = first_logical_page; p < active_pages; ++p) {
            const int32_t phys = host_pt[p];
            if (phys >= 0) {
                if (refcount[(size_t) phys] > 0) {
                    --refcount[(size_t) phys];
                    if (refcount[(size_t) phys] == 0) {
                        free_list.push_back(phys);
                        --used_pages;
                        ++free_ops;
                    }
                }
                host_pt[p] = -1;
            }
        }
        active_pages = first_logical_page;
    }

    /// Atomic prepare_write: verifies sufficient free pages up front before mutating refcounts or host_pt.
    SharedKvPrepareResult prepare_write(int32_t* host_pt, int64_t max_pages, int64_t& active_pages,
                                        int64_t pos0, int64_t n_tokens, std::string& err) {
        SharedKvPrepareResult res{};
        res.dirty_lo = max_pages;
        res.dirty_hi = -1;
        if (n_tokens <= 0) {
            res.ok = true;
            return res;
        }
        if (pos0 < 0 || host_pt == nullptr) {
            err = "shared_kv_pool: negative pos0 or null page_table";
            return res;
        }
        const int64_t p0 = pos0 / page_size;
        const int64_t p1 = (pos0 + n_tokens - 1) / page_size;
        if (p1 >= max_pages) {
            err = "shared_kv_pool: logical page out of range";
            return res;
        }
        int64_t need_alloc = 0;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = host_pt[p];
            if (phys < 0 || refcount[(size_t) phys] != 1u) ++need_alloc;
        }
        if (need_alloc == 0) {
            res.ok = true;
            return res;
        }
        if ((int64_t) free_list.size() < need_alloc) {
            err = "shared_kv_pool: out of physical pages (" + std::to_string(used_pages) + "/" +
                  std::to_string(total_pages) + " used, need " + std::to_string(need_alloc) +
                  "; increase STRATA_SHARED_KV_CELLS)";
            return res;
        }
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t old_phys = host_pt[p];
            if (old_phys >= 0 && refcount[(size_t) old_phys] == 1u) continue;
            const int32_t new_phys = free_list.back();
            free_list.pop_back();
            refcount[(size_t) new_phys] = 1u;
            ++used_pages;
            if (used_pages > peak_used_pages) peak_used_pages = used_pages;
            ++alloc_ops;
            if (old_phys >= 0) {
                const bool partial_head = (p == p0) && ((pos0 % page_size) != 0);
                const bool partial_tail = (p == p1) && (((pos0 + n_tokens) % page_size) != 0);
                if (partial_head || partial_tail) {
                    res.cow_copies.push_back({old_phys, new_phys});
                    ++cow_page_copies;
                }
                if (refcount[(size_t) old_phys] > 0) --refcount[(size_t) old_phys];
            }
            host_pt[p] = new_phys;
            if (p < res.dirty_lo) res.dirty_lo = p;
            if (p > res.dirty_hi) res.dirty_hi = p;
        }
        if (p1 + 1 > active_pages) active_pages = p1 + 1;
        res.ok = true;
        return res;
    }

    bool share_prefix(const int32_t* from_pt, int64_t from_max, int32_t* to_pt, int64_t to_max,
                      int64_t& to_active, int64_t upto_cells, int64_t& n_pages_out, std::string& err) {
        n_pages_out = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages_out > from_max || n_pages_out > to_max) {
            err = "shared_kv_pool: share_prefix page count exceeds max_pages";
            return false;
        }
        for (int64_t p = 0; p < n_pages_out; ++p) {
            if (from_pt[p] < 0) {
                err = "shared_kv_pool: share_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
        }
        // Increment source refcounts first so shared pages never drop to 0 during target release.
        for (int64_t p = 0; p < n_pages_out; ++p) ++refcount[(size_t) from_pt[p]];
        release_from(to_pt, to_active, 0);
        for (int64_t p = 0; p < n_pages_out; ++p) to_pt[p] = from_pt[p];
        to_active = n_pages_out;
        ++prefix_share_calls;
        prefix_shared_pages += (uint64_t) n_pages_out;
        return true;
    }

    bool clone_prefix(const int32_t* from_pt, int64_t from_max, int32_t* to_pt, int64_t to_max,
                      int64_t& to_active, int64_t upto_cells,
                      std::vector<int32_t>& src_pages, std::vector<int32_t>& dst_pages, std::string& err) {
        const int64_t n_pages = upto_cells > 0 ? (upto_cells + page_size - 1) / page_size : 0;
        if (n_pages > from_max || n_pages > to_max) {
            err = "shared_kv_pool: clone_prefix page count exceeds max_pages";
            return false;
        }
        src_pages.resize((size_t) n_pages);
        dst_pages.resize((size_t) n_pages);
        for (int64_t p = 0; p < n_pages; ++p) {
            if (from_pt[p] < 0) {
                err = "shared_kv_pool: clone_prefix encountered unmapped source page " + std::to_string(p);
                return false;
            }
            src_pages[(size_t) p] = from_pt[p];
        }
        release_from(to_pt, to_active, 0);
        if ((int64_t) free_list.size() < n_pages) {
            err = "shared_kv_pool: clone_prefix out of physical pages (" + std::to_string(used_pages) + "/" +
                  std::to_string(total_pages) + ", need " + std::to_string(n_pages) + ")";
            return false;
        }
        for (int64_t p = 0; p < n_pages; ++p) {
            const int32_t np = free_list.back();
            free_list.pop_back();
            refcount[(size_t) np] = 1u;
            ++used_pages;
            if (used_pages > peak_used_pages) peak_used_pages = used_pages;
            ++alloc_ops;
            to_pt[p] = np;
            dst_pages[(size_t) p] = np;
        }
        to_active = n_pages;
        return true;
    }
};

/// Coalesce contiguous runs in a page table (for save/restore transfers).
inline bool shared_kv_coalesce_runs(const int32_t* host_pt, int64_t n_pages,
                                    std::vector<SharedKvPageRun>& runs, std::string& err) {
    runs.clear();
    for (int64_t p = 0; p < n_pages;) {
        const int32_t phys0 = host_pt[p];
        if (phys0 < 0) {
            err = "shared_kv_pool: encountered unmapped logical page " + std::to_string(p);
            return false;
        }
        int64_t run = 1;
        while (p + run < n_pages && host_pt[p + run] == phys0 + (int32_t) run) ++run;
        runs.push_back({p, phys0, run});
        p += run;
    }
    return true;
}

/// Coalesce contiguous src/dst runs where both physical indices advance by +1 (for D2D clone).
inline void shared_kv_coalesce_copy_runs(const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
                                         std::vector<SharedKvCopyRun>& runs) {
    runs.clear();
    const int64_t n = (int64_t) src.size();
    for (int64_t p = 0; p < n;) {
        int64_t run = 1;
        while (p + run < n && src[(size_t) (p + run)] == src[(size_t) (p + run - 1)] + 1 &&
               dst[(size_t) (p + run)] == dst[(size_t) (p + run - 1)] + 1) {
            ++run;
        }
        runs.push_back({src[(size_t) p], dst[(size_t) p], run});
        p += run;
    }
}

/// Minimum footprint at BGEN handoff. Both copies round up separately.
struct SharedKvAdmission {
    SharedKvAdmission(int64_t max_new, bool cow) : clone(max_new > 1 && !cow) {}
    const bool clone;
    static int64_t prefix_pages(int64_t tokens, int64_t page_size) {
        return tokens > 0 ? 1 + (tokens - 1) / page_size : 0;
    }
    int64_t pages(int64_t tokens, int64_t page_size) const {
        const int64_t n = prefix_pages(tokens, page_size);
        return clone ? 2 * n : n;
    }

    // Older BCOK holds belong to other requests. Never reclaim in an unfenced pass.
    static bool protect_follower(uint64_t tick, uint64_t reclaim_after, bool can_sync) {
        return !can_sync || tick <= reclaim_after;
    }

    template<class Fits, class Reclaim>
    bool before_piece(bool co_tried, Fits fits, Reclaim reclaim) const {
        if (!clone || !co_tried) return true;
        int64_t need = 0;
        if (fits(need) || need <= 0) return true;
        return reclaim(need);
    }

    // Stage-local budget. Segment zero may be only one piece of the lead.
    // Its resident prefix already counts against free pages, but the clone is disjoint.
    template<class Segment>
    bool co_read_fits(int64_t tokens, int64_t page_size, int64_t available, int64_t main_need,
                      const std::vector<Segment>& segments) const {
        if (!clone) return true;
        if (main_need < 0) return false;
        available -= main_need + prefix_pages(tokens, page_size);
        for (size_t i = 1; i < segments.size(); ++i)
            available -= prefix_pages(segments[i].n, page_size);
        return available >= 0;
    }
};

/// A GEN/BGEN owns the main session until admission or request exit, not just while
/// a prompt reader runs. The serving thread alone changes this flag.
struct SharedKvMainUse {
    explicit SharedKvMainUse(bool& in_use) : flag(in_use) { flag = true; }
    ~SharedKvMainUse() { flag = false; }
    SharedKvMainUse(const SharedKvMainUse&) = delete;
    SharedKvMainUse& operator=(const SharedKvMainUse&) = delete;
private:
    bool& flag;
};

/// Slot snapshot passed to pure-CPU LRU idle-slot eviction & active-victim planners.
struct SharedKvSlotEvictCandidate {
    int slot = -1;
    bool active = false;
    bool cached = false;
    bool protected_slot = false;  // e.g. slot_source, lent_slot, co_pending, partial yield
    uint64_t last_used = 0;       // monotonic LRU tick (smaller = older)
    int64_t held_pages = 0;       // logical pages currently mapped on this slot
    int64_t need_pages = 0;       // physical pages this slot needs for the current step (0 = fits without alloc)
    int64_t exclusive_pages = 0;  // physical pages owned exclusively (refcount == 1) by this slot
};

/// Order idle evictable slots under SharedKvArena pressure:
///   1. Uncached idle slots still holding mapped pages (0 cache loss).
///   2. `prefer_slot` (typically `admit_slot`, which this request will overwrite anyway).
///   3. Remaining idle cached slots in LRU order (oldest `last_used` first; ties broken by larger `held_pages`, then slot).
inline std::vector<int> shared_kv_pick_evict_order(const std::vector<SharedKvSlotEvictCandidate>& candidates,
                                                   int prefer_slot = -1) {
    std::vector<SharedKvSlotEvictCandidate> eligible;
    eligible.reserve(candidates.size());
    for (const SharedKvSlotEvictCandidate& c : candidates) {
        if (c.slot < 0 || c.active || c.protected_slot || c.held_pages <= 0) continue;
        eligible.push_back(c);
    }
    std::sort(eligible.begin(), eligible.end(),
              [prefer_slot](const SharedKvSlotEvictCandidate& a, const SharedKvSlotEvictCandidate& b) {
                  if (a.cached != b.cached) return !a.cached;
                  const bool pa = (prefer_slot >= 0 && a.slot == prefer_slot);
                  const bool pb = (prefer_slot >= 0 && b.slot == prefer_slot);
                  if (pa != pb) return pa;
                  if (a.last_used != b.last_used) return a.last_used < b.last_used;
                  if (a.held_pages != b.held_pages) return a.held_pages > b.held_pages;
                  return a.slot < b.slot;
              });
    std::vector<int> order;
    order.reserve(eligible.size());
    for (const SharedKvSlotEvictCandidate& c : eligible) order.push_back(c.slot);
    return order;
}

/// The cheap low-water mark (free < rows) alone is not evidence of a shortage:
/// most proposals write into already mapped pages.
inline bool shared_kv_retry_without_drafts(int rows, int active, int64_t deficit, bool raced_oom) {
    return rows > active && (deficit > 0 || raced_oom);
}

/// When all idle slots are already evicted and unpadded active slots still exhaust the pool, pick one
/// active victim slot to terminate cleanly via BDONE length so surviving slots keep decoding.
/// Priority order:
///   1. Slots with actual allocation demand for this step (`need_pages > 0`) before zero-demand healthy slots.
///   2. Within that tier, slots whose single termination resolves `deficit` (`need_pages + exclusive_pages >= deficit`).
///   3. Higher `need_pages` (largest current-step allocation demand).
///   4. Slots owning exclusive pages (`exclusive_pages > 0`) before shared-only slots that free 0 pages.
///   5. Most recently admitted slot (highest `last_used`, least decode work invested).
///   6. Larger `exclusive_pages`, larger `held_pages`, then highest slot index.
inline int shared_kv_pick_active_victim(const std::vector<SharedKvSlotEvictCandidate>& candidates,
                                        int64_t deficit = 0) {
    const SharedKvSlotEvictCandidate* best = nullptr;
    auto better = [deficit](const SharedKvSlotEvictCandidate& a, const SharedKvSlotEvictCandidate& b) {
        const bool a_need = a.need_pages > 0;
        const bool b_need = b.need_pages > 0;
        if (a_need != b_need) return a_need;
        if (deficit > 0) {
            const bool a_solves = (a.need_pages + a.exclusive_pages) >= deficit;
            const bool b_solves = (b.need_pages + b.exclusive_pages) >= deficit;
            if (a_solves != b_solves) return a_solves;
        }
        if (a.need_pages != b.need_pages) return a.need_pages > b.need_pages;
        const bool a_excl = a.exclusive_pages > 0;
        const bool b_excl = b.exclusive_pages > 0;
        if (a_excl != b_excl) return a_excl;
        if (a.last_used != b.last_used) return a.last_used > b.last_used;
        if (a.exclusive_pages != b.exclusive_pages) return a.exclusive_pages > b.exclusive_pages;
        if (a.held_pages != b.held_pages) return a.held_pages > b.held_pages;
        return a.slot > b.slot;
    };
    for (const SharedKvSlotEvictCandidate& c : candidates) {
        if (c.slot < 0 || !c.active) continue;
        if (c.need_pages <= 0 && c.exclusive_pages <= 0 && c.held_pages <= 0) continue;
        if (best == nullptr || better(c, *best)) best = &c;
    }
    return best != nullptr ? best->slot : -1;
}

/// A pipeline window can borrow another group's handoff space for read-ahead.
/// Only its actual owners with unmet demand on the blocked stage are eligible.
template<class Snapshot>
inline int shared_kv_pick_window_victim(const int* rows, int count, int64_t deficit, Snapshot snapshot) {
    std::vector<SharedKvSlotEvictCandidate> owners;
    for (int t = 0; t < count;) {
        const int first = t, b = rows[t];
        while (t < count && rows[t] == b) ++t;
        const auto c = snapshot(b, first, t - first);
        if (c.active && c.need_pages > 0) owners.push_back(c);
    }
    return shared_kv_pick_active_victim(owners, deficit);
}

/// A stage prepares rows one by one. On an undrafted retry, return pages beyond
/// each real token even if some proposals were already mapped before the OOM.
template<class Trim>
inline void shared_kv_trim_proposals(const int* rows, const int64_t* pos, int count, Trim trim) {
    for (int t = 0; t < count;) {
        const int first = t, b = rows[t];
        while (t < count && rows[t] == b) ++t;
        if (t - first > 1) trim(b, pos[first] + 1);
    }
}

/// True when `err` reports an atomic shared_kv_pool physical-page exhaustion (clean rollback, no CUDA fault).
inline bool shared_kv_is_pool_oom_error(const std::string& err) {
    return err.find("shared_kv_pool: out of physical pages") != std::string::npos ||
           err.find("shared_kv_pool: clone_prefix out of physical pages") != std::string::npos;
}

}  // namespace strata::core
