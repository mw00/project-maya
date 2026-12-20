// include/strata/core/shared_kv_pool.hpp - S10 Shared Paged KV Pool & Cross-Slot Prefix CoW (#9057).
//
// Clean-room refcounted physical page allocator for mode-0 VRAM QSA KV pools, inspired by
// vLLM Automatic Prefix Caching (APC), SGLang RadixAttention, and MIT PcificLtd/perence.
//
// Design:
//   - One SharedKvArena per GPU stage owns a single physical KV buffer for all QSA layers on that
//     device (`total_pages` physical pages, each `page_size` cells).
//   - Every SessionState (main session + all --batch slots) binds to the same SharedKvArena via its
//     own SharedKvBinding (distinct host_page_table + fixed-address device page_table).
//   - Because all QSA layers in a stage advance in lockstep per sequence, one refcount table and
//     one page_table per SessionState drive all QSA layers of that stage.
//   - Prefix sharing (STRATA_PREFIX_COW=1): copy_to_slot / copy_from_slot share physical page IDs
//     O(1) by incrementing refcount[phys]++ and uploading only the int32 page_table slice (0 KV
//     bytes copied, 0 duplicate VRAM pages).
//   - Write safety (0-ULP): before any prefill or decode write to [pos0, pos0 + n), prepare_write
//     ensures every target logical page is mapped with refcount == 1 (allocating unmapped pages and
//     Copy-on-Writing any shared page with refcount > 1, copying 4,224 B on partial-page boundaries).
//   - Captured CUDA graphs stay 100% valid because every QsaState's pool pointers and page_table
//     device address remain fixed for the lifetime of the process.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {

struct QsaState;
struct SessionState;

/// Opt-in gate: STRATA_SHARED_KV_POOL=1 (default: off).
bool shared_kv_pool_enabled();
/// Opt-in gate: STRATA_PREFIX_COW=1 (defaults to true when STRATA_SHARED_KV_POOL=1 unless explicitly set to 0).
bool prefix_cow_enabled();
/// Optional pool size override in cells: STRATA_SHARED_KV_CELLS=N (0 = auto).
int64_t shared_kv_pool_cells_env();

struct SharedKvStats {
    int64_t total_pages = 0;
    int64_t used_pages = 0;
    int64_t peak_used_pages = 0;
    int64_t page_size = 4;
    uint64_t pool_bytes = 0;
    uint64_t alloc_ops = 0;
    uint64_t free_ops = 0;
    uint64_t cow_page_copies = 0;
    uint64_t prefix_share_calls = 0;
    uint64_t prefix_shared_pages = 0;
    uint64_t evict_ops = 0;
    uint64_t evicted_pages = 0;
};

struct SharedKvLayer {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t*   k_q = nullptr;
    int8_t*   v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t*  k_q4 = nullptr;
    uint8_t*  v_q4 = nullptr;
};

struct SharedKvArena {
    int device = 0;
    int kv_format = strata::kernels::kKvInt8;
    bool kv_rot = false;
    int64_t n_qsa_layers = 0;
    int64_t qsa_ord0 = 0;
    int64_t total_pages = 0;
    int64_t page_size = 4;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;

    void* device_buf = nullptr;
    uint64_t device_bytes = 0;
    std::vector<SharedKvLayer> layers;

    // Per-page byte strides for each active pool array (up to 4: k, v, k_scale, v_scale)
    int n_arrays = 0;
    size_t array_page_bytes[4] = {};

    std::mutex mu;
    SharedKvPageCore core;

    SharedKvArena() = default;
    SharedKvArena(const SharedKvArena&) = delete;
    SharedKvArena& operator=(const SharedKvArena&) = delete;
    ~SharedKvArena();

    SharedKvStats stats();
    int64_t free_pages();
    void note_eviction(int64_t pages_freed);
    void* layer_array_ptr(int64_t local_layer, int array_idx) const;
};

struct SharedKvBinding {
    std::shared_ptr<SharedKvArena> arena;
    int32_t* host_page_table = nullptr;  // pinned if possible, else heap
    bool host_pinned = false;
    int32_t* dev_page_table = nullptr;   // owned by SessionState arena (fixed address)
    int64_t max_pages = 0;
    int64_t active_pages = 0;

    SharedKvBinding() = default;
    SharedKvBinding(const SharedKvBinding&) = delete;
    SharedKvBinding& operator=(const SharedKvBinding&) = delete;
    ~SharedKvBinding();
};

/// Configuration passed optionally to session_bytes / session_init for shared paged KV and/or slim batch slots.
/// When `arena` is null and `borrow_scratch` is true (STRATA_SLOT_SLIM), the session borrows `share_rope_from`
/// and omits unused single-token scratch arenas (0-ULP).
struct SharedKvSessionConfig {
    std::shared_ptr<SharedKvArena> arena;
    const QsaState* share_rope_from = nullptr;
    bool borrow_scratch = false;
    const SessionState* scratch_owner = nullptr;
};

/// Allocate a SharedKvArena on `device` for `n_qsa_layers` layers holding `total_cells` pooled cells.
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot, int device,
                                                      std::string& err);

/// Create a per-session binding backed by `dev_page_table` (length `max_pages` int32s in device memory).
std::shared_ptr<SharedKvBinding> shared_kv_create_binding(const std::shared_ptr<SharedKvArena>& arena,
                                                          int32_t* dev_page_table, int64_t max_pages,
                                                          std::string& err);

/// Release all logical pages >= `first_logical_page`, decrementing refcounts and returning 0-ref pages to free_list.
void shared_kv_release_from(SharedKvBinding& b, int64_t first_logical_page, void* stream = nullptr);

/// Truncate a session's shared KV pages past `upto_cells` (keeps logical pages [0, ceil(upto_cells / page_size))).
void shared_kv_truncate(SessionState& s, int64_t upto_cells, void* stream = nullptr);

/// Exact physical pages `shared_kv_prepare_write` would allocate for [pos0, pos0 + n_tokens), or 0 if not shared.
int64_t shared_kv_estimate_write_pages(const SessionState& s, int64_t pos0, int64_t n_tokens);

/// Count of physical pages currently held exclusively (refcount == 1) by `s`.
int64_t shared_kv_exclusive_pages(const SessionState& s);

/// Ensure every logical page covering [pos0, pos0 + n_tokens) is mapped with refcount == 1 (alloc / CoW).
bool shared_kv_prepare_write(SharedKvBinding& b, int64_t pos0, int64_t n_tokens, void* stream, std::string& err);
bool shared_kv_prepare_write(SessionState& s, int64_t pos0, int64_t n_tokens, void* stream, std::string& err);

/// Zero-copy CoW prefix sharing: `to` shares physical pages [0, ceil(upto_cells / page_size)) of `from` (refcount++).
bool shared_kv_share_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err);

/// Physical D2D page clone (used when STRATA_SHARED_KV_POOL=1 and STRATA_PREFIX_COW=0 for A/B).
bool shared_kv_clone_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err);

/// Save/restore one layer's logical pages [0, n_pages) through `st.shared_kv` (coalesced contiguous runs).
bool shared_kv_save_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                                std::string& err);
bool shared_kv_restore_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                   const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                   std::string& err);

}  // namespace strata::core
