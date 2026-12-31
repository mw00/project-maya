// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// sycl/q4s_release_state.h - Pure C++ USM tracking, noexcept release-outcome separation,
// and deferred teardown table shared by sycl/q4s_ctx.cpp and host-side regression tests.

#pragma once

#include "../q4_dev.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::sycl_detail {

struct UsmRange {
    uintptr_t          start             = 0u;
    uintptr_t          end               = 0u;
    int                dev               = -1;
    int                ctx_idx           = -1;
    q4_mem             kind              = q4_mem::device;
    maya_reclaim_cb_v1 on_reclaimed      = nullptr;
    void *             on_reclaimed_user = nullptr;
    bool               deferred          = false;
};

struct UsmReleaseTable {
    std::vector<UsmRange> ranges;

    void reserve_for_track() {
        ranges.reserve(ranges.size() + 1u);
    }

    void track(void * p, size_t n, int dev, int ctx_idx, q4_mem kind) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        ranges.push_back(UsmRange{a, a + n, dev, ctx_idx, kind, nullptr, nullptr, false});
    }

    int find_ctx(const void * p, int * out_dev = nullptr) const noexcept {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (const auto & r : ranges) {
            if (a >= r.start && a < r.end) {
                if (out_dev != nullptr) {
                    *out_dev = r.dev;
                }
                return r.ctx_idx;
            }
        }
        return -1;
    }

    bool find_entry(const void * p, int dev, int & ctx_out) const noexcept {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (const auto & r : ranges) {
            if (r.start == a && (dev < 0 || r.dev == dev)) {
                ctx_out = r.ctx_idx;
                return true;
            }
        }
        return false;
    }

    bool untrack(void * p, int dev, UsmRange * removed_out = nullptr) noexcept {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (size_t i = 0; i < ranges.size(); ++i) {
            if (ranges[i].start == a && (dev < 0 || ranges[i].dev == dev)) {
                if (removed_out != nullptr) {
                    *removed_out = ranges[i];
                }
                ranges[i] = ranges.back();
                ranges.pop_back();
                return true;
            }
        }
        return false;
    }

    bool adopt_deferred(int dev, void * p, q4_mem kind,
                        maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept {
        if (p == nullptr || dev < 0) {
            return false;
        }
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        for (auto & r : ranges) {
            if (r.start == a && r.dev == dev && r.kind == kind) {
                if (on_reclaimed != nullptr && r.on_reclaimed == nullptr) {
                    r.on_reclaimed      = on_reclaimed;
                    r.on_reclaimed_user = user;
                }
                r.deferred = true;
                return true;
            }
        }
        return false;
    }

    // F5.1.2: Strictly noexcept tracked release.
    // - Returns {true, false, false} immediately if (p, dev) is not currently tracked (prevents double-free).
    // - Records the actual native free boolean BEFORE any diagnostic string formatting or allocation.
    // - Skips all diagnostic string allocation when err_out == nullptr, and swallows std::bad_alloc
    //   when err_out != nullptr so a completed free is NEVER obscured.
    template <class WaitFn, class FreeFn, class OnUntrackFn, class AsyncPopFn>
    q4_release_outcome try_release_tracked(int dev, void * p, std::string * err_out, WaitFn && wait_queues,
                                           FreeFn && free_native, OnUntrackFn && on_untrack,
                                           AsyncPopFn && pop_async_msg) noexcept {
        if (err_out != nullptr) {
            err_out->clear();
        }
        if (p == nullptr) {
            return {true, false, false};
        }
        int cidx = -1;
        if (!find_entry(p, dev, cidx)) {
            return {true, false, false};
        }
        bool had_err = false;
        if (!wait_queues(err_out)) {
            had_err = true;
        }
        bool cb_invoked = false;
        const bool freed = free_native(p, cidx, err_out);
        if (!freed) {
            had_err = true;
        } else {
            UsmRange removed{};
            if (untrack(p, dev, &removed)) {
                on_untrack(removed);
                if (removed.on_reclaimed != nullptr) {
                    removed.on_reclaimed(removed.on_reclaimed_user);
                    cb_invoked = true;
                }
            }
        }
        // Only format/copy asynchronous error diagnostics AFTER free+untrack, guarded against bad_alloc.
        if (pop_async_msg(err_out)) {
            had_err = true;
        }
        return {freed, had_err, cb_invoked};
    }

    // F5.1.2: Final context drain retires EVERY deferred allocation (including old fd.buf and replacements)
    // and invokes any attached reclamation callback once native free succeeds.
    template <class FreeOnlyFn, class OnUntrackFn>
    size_t drain_deferred(FreeOnlyFn && free_only, OnUntrackFn && on_untrack) noexcept {
        size_t freed_count = 0u;
        size_t i           = 0u;
        while (i < ranges.size()) {
            if (!ranges[i].deferred) {
                ++i;
                continue;
            }
            const UsmRange r = ranges[i];
            if (free_only(reinterpret_cast<void *>(r.start), r.ctx_idx)) {
                ranges[i] = ranges.back();
                ranges.pop_back();
                on_untrack(r);
                if (r.on_reclaimed != nullptr) {
                    r.on_reclaimed(r.on_reclaimed_user);
                }
                ++freed_count;
            } else {
                ++i;
            }
        }
        return freed_count;
    }
};

}  // namespace maya::sycl_detail
