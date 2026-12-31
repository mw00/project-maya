// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_box_index.h - Unified Cache Phase 2.5 (H12) host API (free of vendor types):
//   - GpuBoxIndex: CUDA/HIP/EMU GPU parallel BoxIndex upper-bound scorer & top-K union
//   - AsyncColdKvPrefetcher: double-buffered pinned-RAM + async H2D copy-stream ColdKvStore prefetcher
//   - DS4 MLA compressed latent (c_KV + k_pe) cold-page GPU pack/unfold launchers (up to 1M tokens)
#pragma once

#include "src/mem/box_index.h"
#include "src/mem/kv_cold_store.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace maya::kv {

// Verify launch attributes (rule R4) for all Phase 2.5 kernels on the current device.
void q4g_box_index_check();

// GPU mirror of BoxIndex providing sub-millisecond scoring and top-K union at 256K..1M tokens.
class GpuBoxIndex {
public:
    GpuBoxIndex(int device_id, const BoxIndexConfig &cfg, uint32_t max_blocks, uint32_t max_q_heads);
    ~GpuBoxIndex();

    GpuBoxIndex(const GpuBoxIndex &) = delete;
    GpuBoxIndex &operator=(const GpuBoxIndex &) = delete;

    // Upload current bounds & scales from a CPU BoxIndex (zero reallocation within max_blocks).
    void upload_from(const BoxIndex &cpu_index);

    // Run GPU parallel exact upper-bound scoring + two-stage per-head top-K union +
    // neighbor expansion + sink/local pinning.
    // `d_q`: [params.n_q_heads, head_dim] FP32 query on `device_id`.
    // `stream`: optional opaque native stream (nullptr => internal stream).
    // Returns sorted unique block IDs in `out_block_ids` and optionally GPU score buffer ptr.
    void select_blocks_gpu(const float *d_q, const BoxQueryParams &params,
                           std::vector<uint32_t> &out_block_ids, void *stream = nullptr);

    // Pure GPU score-only entry point (writes internal d_scores [n_q_heads, n_blocks]) for benchmarking
    // and direct GPU score inspection.
    void score_blocks_gpu(const float *d_q, uint32_t n_q_heads, void *stream = nullptr);
    void copy_scores_to_host(uint32_t n_q_heads, std::vector<float> &out_scores) const;

    uint32_t n_blocks() const;
    int      device_id() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Double-buffered pinned-RAM + async CUDA/HIP copy-stream ColdKvStore prefetch pipeline.
struct PrefetchTicket {
    int      slot          = 0;        // 0 or 1 (ping-pong double buffer)
    void *   d_ptr         = nullptr;  // device staging pointer on device_id
    uint32_t n_blocks      = 0;
    size_t   payload_bytes = 0;
};

struct PrefetchStats {
    uint64_t prefetches        = 0;
    uint64_t blocks_prefetched = 0;
    uint64_t bytes_dma_h2d     = 0;
};

class AsyncColdKvPrefetcher {
public:
    AsyncColdKvPrefetcher(int device_id, size_t max_batch_bytes);
    ~AsyncColdKvPrefetcher();

    AsyncColdKvPrefetcher(const AsyncColdKvPrefetcher &) = delete;
    AsyncColdKvPrefetcher &operator=(const AsyncColdKvPrefetcher &) = delete;

    // Reads `block_ids[0..count)` from `store` into the next ping/pong pinned host slab
    // (waiting only if that specific slot's prior H2D DMA is still in flight) and immediately
    // enqueues async H2D DMA onto the dedicated non-blocking copy stream.
    PrefetchTicket prefetch_async(ColdKvStore &store, const uint32_t *block_ids, uint32_t count);

    // Make `compute_stream` wait on `ticket`'s H2D DMA completion event (zero host stall!).
    void wait_on_stream(const PrefetchTicket &ticket, void *compute_stream);

    // Host wait for `ticket`'s H2D DMA to finish.
    void sync_ticket(const PrefetchTicket &ticket);

    // Synchronize all pending DMA transfers.
    void sync_all();

    PrefetchStats stats() const;
    size_t        pinned_slab_bytes() const;  // total pinned bytes allocated across both slots

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// DS4 MLA compressed latent (c_KV + k_pe) cold-page GPU pack / unfold launchers.
// format: 0 = FP16 c_KV + FP16 k_pe; 1 = FP8_E4M3 c_KV (per-32 UE8M0) + FP16 k_pe;
//         2 = MLA_FP4 NVFP4 c_KV (per-16 E4M3 scale + E2M1 nibbles) + FP16 k_pe.
size_t mla_cold_token_bytes(uint32_t rank, uint32_t rope_dim, uint32_t format);

void mla_cold_page_pack(int device_id, void *stream,
                        const float *d_ckv, const float *d_kpe, uint8_t *d_page,
                        uint32_t n_tokens, uint32_t rank, uint32_t rope_dim, uint32_t format);

void mla_cold_page_unfold(int device_id, void *stream,
                          const uint8_t *d_page, float *d_ckv, float *d_kpe,
                          uint32_t n_tokens, uint32_t rank, uint32_t rope_dim, uint32_t format);

// Standalone device helpers for plain-C++ tests.
void *h12_dev_alloc(int device_id, size_t bytes);
void  h12_dev_free(int device_id, void *ptr);
void  h12_h2d(int device_id, void *dst, const void *src, size_t bytes);
void  h12_d2h(int device_id, void *dst, const void *src, size_t bytes);
void  h12_dev_sync(int device_id);

}  // namespace maya::kv
