#pragma once

#include <cstddef>
#include <cstring>
#include <vector>

namespace hy4 {

struct PinnedCopyRun {
    int dst_slot;   // offset into gp.stage (including stage_base)
    int src_slot;   // offset into l.ps_mem
    int count;      // contiguous expert blobs
};

// Coalesces requested expert indices into contiguous runs in l.ps_mem so each run
// can be transferred with a single async H2D cudaMemcpyAsync without a bounce buffer.
// Returns false if any requested expert is missing from ps_of (slot < 0).
inline bool coalesce_pinned_runs(const int* experts, int count, const int* ps_of, int ps_m,
                                 int stage_base, std::vector<PinnedCopyRun>& runs) {
    runs.clear();
    if (count < 0 || stage_base < 0) return false;
    int i = 0;
    while (i < count) {
        const int q0 = ps_of[experts[i]];
        if (q0 < 0 || q0 >= ps_m) return false;
        int len = 1;
        while (i + len < count) {
            const int qn = ps_of[experts[i + len]];
            if (qn != q0 + len || qn >= ps_m) break;
            ++len;
        }
        runs.push_back(PinnedCopyRun{stage_base + i, q0, len});
        i += len;
    }
    return true;
}

// Strict opt-in parser for HY4_TP_PSTREAM_ASYNC (off unless set to "1").
inline bool parse_tp_pstream_async(const char* env_value) {
    return env_value != nullptr && std::strcmp(env_value, "1") == 0;
}

// Eligibility gate for async TP pinned-pool DMA overlap (HY4_TP_PSTREAM_ASYNC=1):
// requires opt-in flag, active TP share streaming, initialized HY4_TP_PSTREAM pool,
// a layer with pinned copies, and prompt-chunk execution (T > W).
inline bool tp_pstream_async_eligible(bool async_opt, bool share, bool tp_ps_on,
                                      bool has_ps_mem, bool is_prompt) {
    return async_opt && share && tp_ps_on && has_ps_mem && is_prompt;
}

struct TpPstreamAsyncPass {
    bool use_async_stream = false;     // issue H2D copies on gp.ps_s instead of gp.s
    bool signal_compute_wait = false;  // record gp.ps_ev_done on gp.ps_s and wait on gp.s before experts_sets
    bool sync_compute_after = true;    // synchronize gp.s after experts_sets (required for sync mode or multi-pass)
    bool leave_pending = false;        // leave gp.ps_ev_done pending for next layer's pmap_h reuse guard
};

// Synchronization plan for one pass [p0, p0 + np) of experts_streamed().
// On the last (or only) pass under async mode, skips the blocking cudaStreamSynchronize(gp.s)
// so host launch proceeds directly into rup/shared_down/all_reduce and the next layer;
// earlier passes of a multi-pass chunk still synchronize gp.s before reusing gp.stage/gp.pmap.
inline TpPstreamAsyncPass plan_tp_pstream_async_pass(bool async_ps, size_t p0, int np, size_t total) {
    if (!async_ps) return TpPstreamAsyncPass{false, false, true, false};
    const bool last_pass = np <= 0 || p0 + static_cast<size_t>(np) >= total;
    return TpPstreamAsyncPass{
        /*use_async_stream=*/true,
        /*signal_compute_wait=*/true,
        /*sync_compute_after=*/!last_pass,
        /*leave_pending=*/last_pass,
    };
}

// Canonical per-device async DMA stream/event state for HY4_TP_PSTREAM_ASYNC=1.
// Staggered prompt chunks (window_tp / helper views) copy Gpu structs by value via view();
// binding view copies' ref pointer back to the canonical G[gi].ps_own prevents per-chunk
// stream/event leaks and preserves the cross-half pending fence guarding hs_pmap reuse,
// between-request HY4_TP_HOT synchronization, and ~Impl() teardown.
template <typename StreamT, typename EventT>
struct TpPstreamAsyncState {
    StreamT s = nullptr;
    EventT ev_route = nullptr;
    EventT ev_done = nullptr;
    bool pending = false;
};

template <typename StreamT, typename EventT>
inline TpPstreamAsyncState<StreamT, EventT>& tp_pstream_async_state(
    TpPstreamAsyncState<StreamT, EventT>& own,
    TpPstreamAsyncState<StreamT, EventT>* ref) {
    return ref != nullptr ? *ref : own;
}

template <typename StreamT, typename EventT>
inline void bind_tp_pstream_view(
    const TpPstreamAsyncState<StreamT, EventT>& parent_own,
    TpPstreamAsyncState<StreamT, EventT>* parent_ref,
    TpPstreamAsyncState<StreamT, EventT>& view_own,
    TpPstreamAsyncState<StreamT, EventT>*& view_ref) {
    view_ref = parent_ref != nullptr
                   ? parent_ref
                   : const_cast<TpPstreamAsyncState<StreamT, EventT>*>(&parent_own);
    view_own = TpPstreamAsyncState<StreamT, EventT>{};
}

}  // namespace hy4
