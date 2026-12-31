// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// ik2_gpustore_box.h - Focused H26 runtime helpers wired directly into
// gpu_model.{h,cpp} and gpu_kv_store.{h,cpp}:
//   1. ColdKvDmaPrefetcher: portable double-buffered pinned-RAM + async
//      q4_queue_copy + device-event prefetcher over q4_dev_ops (0 vendor types).
//   2. BoxColdAttentionPager: live BoxIndex (exact refresh_interval=1) +
//      ColdKvStore L4 NVMe spill + async pinned-DMA top-K page staging for
//      long-context (128K..1M) dense attention layers.
//   3. MlaFp4ColdPager + clean-room MAYA_KV_MLA_FP4 (NVFP4 latent + FP16 k_pe)
//      cold-page pack/unfold + ColdKvStore spill/reload for ds4 decode.
#pragma once

#include "include/maya/core_blocks.h"
#include "q4_dev.h"
#include "src/exec/gpu_kv_store.h"
#include "src/mem/box_index.h"
#include "src/mem/kv_cold_store.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace maya::kv {

constexpr int32_t kDs4KvFmtMlaFp4 = 4;  // q4a_ds4::kv_fmt code for NVFP4 latent + FP16 k_pe

// Clean-room host codecs for DS4 MLA_FP4 cold pages:
//   Layout per row: NVFP4 latent [0..latent_dim) ((latent_dim/16)*9 bytes)
//                 + FP16 k_pe    [0..rope_dim)   (rope_dim * 2 bytes).
size_t mla_fp4_cold_row_bytes(uint32_t latent_dim, uint32_t rope_dim);
int    mla_fp4_pack_row_host(uint32_t latent_dim, uint32_t rope_dim,
                             const float *ckv, const float *kpe, uint8_t *dst);
int    mla_fp4_unfold_row_host(uint32_t latent_dim, uint32_t rope_dim,
                               const uint8_t *src, float *ckv, float *kpe);
int    mla_fp4_pack_combined_row_host(uint32_t total_dim, uint32_t rope_dim,
                                      const float *row, uint8_t *dst);
int    mla_fp4_unfold_combined_row_host(uint32_t total_dim, uint32_t rope_dim,
                                        const uint8_t *src, float *row);

// Format-aware decode of rows [row_begin, row_begin + row_count) from a GpuStore to FP32.
void decode_gpu_store_rows_f32(q4_dev_ops &ops, const q4_launch &launch,
                               const GpuStore &store, uint32_t row_begin, uint32_t row_count,
                               std::vector<float> &out_f32, uint32_t mla_rope_dim = 0u);

// -----------------------------------------------------------------------------
// Double-buffered pinned-RAM + async q4_queue_copy DMA prefetcher
// -----------------------------------------------------------------------------

struct DmaPrefetchTicket {
    int      slot          = 0;
    void    *dev_ptr       = nullptr;
    uint32_t block_count   = 0;
    size_t   payload_bytes = 0;
};

struct DmaPrefetchStats {
    uint64_t prefetches        = 0;
    uint64_t blocks_prefetched = 0;
    uint64_t bytes_dma_h2d     = 0;
    uint64_t slot_waits        = 0;
    size_t   pinned_bytes      = 0;
    size_t   device_bytes      = 0;
};

class ColdKvDmaPrefetcher {
public:
    using AllocHook = std::function<void(uint64_t bytes, q4_mem kind)>;
    using FreeHook  = std::function<void(q4_mem kind)>;

    ColdKvDmaPrefetcher() = default;
    ~ColdKvDmaPrefetcher();

    ColdKvDmaPrefetcher(const ColdKvDmaPrefetcher &)            = delete;
    ColdKvDmaPrefetcher &operator=(const ColdKvDmaPrefetcher &) = delete;
    ColdKvDmaPrefetcher(ColdKvDmaPrefetcher &&o) noexcept;
    ColdKvDmaPrefetcher &operator=(ColdKvDmaPrefetcher &&o) noexcept;

    // Ensure both ping-pong pinned host slabs and device staging slabs hold at least min_bytes.
    void ensure_capacity(q4_dev_ops &ops, int dev, size_t min_bytes,
                         const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    // Read block_ids[0..block_count) from ColdKvStore directly into the next ping-pong pinned
    // host slab, enqueue async H2D DMA on q4_queue_copy, and order compute_launch after DMA
    // via a device event (zero host stall).
    DmaPrefetchTicket prefetch_blocks_async(q4_dev_ops &ops, int dev, ColdKvStore &store,
                                            const uint32_t *block_ids, uint32_t block_count,
                                            const q4_launch &compute_launch,
                                            const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    // Stage arbitrary host bytes (e.g., ColdKv blocks + partial tail rows, or unfolded MLA_FP4 rows)
    // via the next ping-pong pinned host slab and async H2D DMA on q4_queue_copy.
    DmaPrefetchTicket stage_bytes_async(q4_dev_ops &ops, int dev, const uint8_t *src_host,
                                        size_t nbytes, uint32_t block_count,
                                        const q4_launch &compute_launch,
                                        const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    // Direct access to the next ping-pong pinned host buffer (waits only if that slot is in flight).
    uint8_t *acquire_host_slot(q4_dev_ops &ops, int dev, size_t min_bytes, int &slot_out,
                               const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    // Submit async H2D DMA for a previously acquired slot and order compute_launch on its event.
    DmaPrefetchTicket submit_acquired_slot(q4_dev_ops &ops, int slot, size_t nbytes,
                                           uint32_t block_count, const q4_launch &compute_launch);

    void flush(q4_dev_ops &ops);
    void release(q4_dev_ops *ops, int dev, const FreeHook &on_free = {}) noexcept;

    DmaPrefetchStats stats() const { return stats_; }
    bool             allocated() const { return slot_bytes_ > 0u; }

private:
    struct Slot {
        uint8_t *host_pinned = nullptr;
        void    *dev_stage   = nullptr;
        int      ev          = 0;
    };

    q4_dev_ops      *ops_        = nullptr;
    int              dev_        = 0;
    size_t           slot_bytes_ = 0;
    int              cursor_     = 0;
    Slot             slots_[2]{};
    DmaPrefetchStats stats_{};
};

// -----------------------------------------------------------------------------
// Live BoxIndex + ColdKvStore dense attention pager
// -----------------------------------------------------------------------------

struct BoxPagerStats {
    uint64_t total_tokens      = 0;
    uint64_t total_blocks      = 0;
    uint64_t spilled_blocks    = 0;
    uint64_t queries           = 0;
    uint64_t blocks_selected   = 0;
    uint64_t prefetch_ops      = 0;
    uint64_t prefetch_bytes    = 0;
};

struct BoxSparseDispatch {
    bool        active    = false;
    const void *k_dev     = nullptr;
    const void *v_dev     = nullptr;
    int32_t     sel_count = 0;
    bool        packed    = false;
};

class BoxColdAttentionPager {
public:
    BoxColdAttentionPager() = default;
    ~BoxColdAttentionPager() = default;

    BoxColdAttentionPager(const BoxColdAttentionPager &)            = delete;
    BoxColdAttentionPager &operator=(const BoxColdAttentionPager &) = delete;
    BoxColdAttentionPager(BoxColdAttentionPager &&) noexcept        = default;
    BoxColdAttentionPager &operator=(BoxColdAttentionPager &&) noexcept = default;

    void configure(uint32_t n_kv_heads, uint32_t head_dim, uint32_t block_size,
                   const BoxQueryParams &query_params, uint32_t cold_trigger_tokens);
    bool configured() const { return index_ != nullptr; }

    // Update BoxIndex with newly appended K rows [pos0, pos0 + count) and spill newly
    // completed full blocks to k_store / v_store L4 ColdKvStore when configured.
    void on_kv_appended(q4_dev_ops &ops, const q4_launch &launch,
                        GpuStore &k_store, GpuStore &v_store,
                        uint32_t pos0, uint32_t count);

    // Select top-K + neighbor + sink + local blocks via BoxIndex and prefetch cold K/V
    // blocks via double-buffered pinned DMA before attention. Writes logical token positions
    // into sel_pos_host_out (caller uploads to device d_sel_pos).
    BoxSparseDispatch prepare_attention(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                        GpuStore &k_store, GpuStore &v_store,
                                        const float *d_q, uint32_t n_q_heads, uint32_t seq_len,
                                        ColdKvDmaPrefetcher &k_prefetcher,
                                        ColdKvDmaPrefetcher &v_prefetcher,
                                        std::vector<int32_t> &sel_pos_host_out,
                                        const ColdKvDmaPrefetcher::AllocHook &on_alloc = {},
                                        const ColdKvDmaPrefetcher::FreeHook &on_free = {});

    void rewind(uint32_t new_token_count, GpuStore *k_store = nullptr, GpuStore *v_store = nullptr);
    void clear();

    const BoxIndex *index() const { return index_.get(); }
    BoxIndex       *index() { return index_.get(); }
    uint32_t        spilled_blocks() const { return spilled_blocks_; }
    BoxPagerStats   stats() const;

private:
    std::unique_ptr<BoxIndex> index_;
    BoxQueryParams            query_params_{};
    uint32_t                  block_size_          = 16u;
    uint32_t                  cold_trigger_tokens_ = 0u;
    uint32_t                  spilled_blocks_      = 0u;
    uint64_t                  prefetch_ops_        = 0u;
    uint64_t                  prefetch_bytes_      = 0u;
};

// -----------------------------------------------------------------------------
// DS4 MLA_FP4 Cold-Page Pager (NVFP4 latent + FP16 k_pe over ColdKvStore)
// -----------------------------------------------------------------------------

struct MlaFp4PagerStats {
    uint64_t pages_spilled    = 0;
    uint64_t pages_reloaded   = 0;
    uint64_t disk_write_bytes = 0;
    uint64_t warm_hits        = 0;
    uint64_t warm_misses      = 0;
    bool     direct_io_active = false;
};

class MlaFp4ColdPager {
public:
    MlaFp4ColdPager();
    ~MlaFp4ColdPager();

    MlaFp4ColdPager(const MlaFp4ColdPager &)            = delete;
    MlaFp4ColdPager &operator=(const MlaFp4ColdPager &) = delete;
    MlaFp4ColdPager(MlaFp4ColdPager &&) noexcept;
    MlaFp4ColdPager &operator=(MlaFp4ColdPager &&) noexcept;

    void configure(uint32_t total_dim, uint32_t rope_dim, const GpuStore::ColdSpillConfig &cfg,
                   q4_dev_ops *ops = nullptr, int dev = 0);
    bool configured() const { return cold_ != nullptr; }

    // Pack and spill newly completed compressed KV blocks [spilled_blocks_ .. full_blocks)
    // from ckv_store to L4 ColdKvStore as MLA_FP4 (NVFP4 latent + FP16 k_pe).
    void spill_ready_blocks(q4_dev_ops &ops, const q4_launch &launch,
                            const GpuStore &ckv_store, uint32_t total_rows);

    // Reload selected compressed KV row indices (e.g., DS4 indexer top-K) from MLA_FP4
    // cold archive into packed staging via double-buffered pinned DMA.
    // Returns staged device pointer holding `sel_count` rows in `ckv_store`'s native format.
    DmaPrefetchTicket reload_selected_rows_async(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                                 const GpuStore &ckv_store,
                                                 const int32_t *sel_rows, uint32_t sel_count,
                                                 ColdKvDmaPrefetcher &prefetcher,
                                                 const ColdKvDmaPrefetcher::AllocHook &on_alloc = {},
                                                 const ColdKvDmaPrefetcher::FreeHook &on_free = {});

    void truncate_rows(uint32_t new_row_count);
    void clear();
    void release() noexcept;

    uint32_t         total_dim() const { return total_dim_; }
    uint32_t         rope_dim() const { return rope_dim_; }
    uint32_t         latent_dim() const { return total_dim_ - rope_dim_; }
    uint32_t         block_rows() const { return cold_ ? cold_->block_rows() : 0u; }
    uint32_t         spilled_blocks() const { return spilled_blocks_; }
    size_t           cold_row_bytes() const { return cold_ ? cold_->row_bytes() : 0u; }
    const ColdKvStore *cold_store() const { return cold_.get(); }
    MlaFp4PagerStats stats() const;

private:
    struct PinnedWarmCtx;

    uint32_t                       total_dim_      = 0u;
    uint32_t                       rope_dim_       = 0u;
    uint32_t                       spilled_blocks_ = 0u;
    uint64_t                       pages_spilled_  = 0u;
    uint64_t                       pages_reloaded_ = 0u;
    std::unique_ptr<PinnedWarmCtx> warm_ctx_;
    std::unique_ptr<ColdKvStore>   cold_;
};

}  // namespace maya::kv
