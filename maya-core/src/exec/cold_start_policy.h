// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cold_start_policy.h - Shared-core cold-start, fast CRC32C (#2129), parallel per-GPU
// cold upload (#2129), distributed sparse-attention indexing IDX0/IDX_POOL/IDX_STRIPE
// (#2121/#2127), offset-sorted SSD layer-ahead prefetch (#2141), and NCEPROF1 profile
// serialization + exponential blend.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace maya::exec {

// Default lease-safe GGUF unmap threshold (55 GiB).
constexpr uint64_t kDefaultGgufUnmapThresholdBytes = 55ULL * 1024ULL * 1024ULL * 1024ULL;

// -----------------------------------------------------------------------------
// 1. Fast CRC32C (#2129) + Parallel Per-GPU Cold Upload (#2129)
// -----------------------------------------------------------------------------

// Hardware-accelerated CRC32C (Castagnoli, poly 0x82F63B78) when available,
// with deterministic sliced-by-8 portable fallback on every CPU/OS.
uint32_t fast_crc32c(const void *data, size_t len, uint32_t seed = 0u) noexcept;

// Executes `upload_fn(gpu_idx)` concurrently across `n_gpus` worker threads so
// multi-GPU cold weight uploads overlap across PCIe root complexes. Re-throws
// the first worker exception cleanly after joining all threads.
void parallel_gpu_cold_upload(size_t n_gpus, const std::function<void(size_t)> &upload_fn);

// -----------------------------------------------------------------------------
// 2. Distributed Sparse-Attention Indexer: IDX0 / IDX_POOL / IDX_STRIPE (#2121/#2127)
// -----------------------------------------------------------------------------

enum class DistIndexMode : uint8_t {
    idx0       = 0,  // centralized on rank 0
    idx_pool   = 1,  // pooled across GPUs by VRAM headroom
    idx_stripe = 2,  // position-striped (pos % tp_degree) across all TP ranks
};

const char *dist_index_mode_name(DistIndexMode mode) noexcept;
DistIndexMode parse_dist_index_mode(const char *env_val, uint32_t tp_degree, uint32_t max_ctx) noexcept;

struct DistIndexCandidate {
    uint32_t pos   = 0;
    float    score = 0.0f;
};

struct DistIndexPlan {
    DistIndexMode         mode      = DistIndexMode::idx0;
    uint32_t              tp_degree = 1;
    std::vector<uint32_t> rank_weights;  // relative capacity weight per rank (used by idx_pool)

    static DistIndexPlan create(DistIndexMode mode, uint32_t tp_degree,
                                const std::vector<uint64_t> &rank_free_bytes = {});

    // Which TP rank owns indexer key for global sequence position `pos`.
    uint32_t owner_rank(uint32_t pos) const noexcept;

    // Local storage slot on `owner_rank(pos)` for global position `pos`.
    uint32_t local_slot(uint32_t pos) const noexcept;

    // Inverse mapping from `(rank, local_slot)` back to global position.
    uint32_t global_pos(uint32_t rank, uint32_t slot) const noexcept;

    // Required local indexer row capacity on `rank` for a sequence of `total_ctx` tokens.
    uint32_t rank_capacity(uint32_t rank, uint32_t total_ctx) const noexcept;
};

// Deterministic exact merge of per-rank top-K indexer candidates into global top-K
// ordered by (score descending, pos ascending).
std::vector<DistIndexCandidate> merge_striped_topk(
    const std::vector<std::vector<DistIndexCandidate>> &per_rank, uint32_t top_k);

// -----------------------------------------------------------------------------
// 3. Offset-Sorted SSD Layer-Ahead Prefetch (#2141)
// -----------------------------------------------------------------------------

struct SsdReadSpan {
    int      fd      = -1;
    uint32_t file_id = 0;
    uint64_t offset  = 0;
    uint64_t length  = 0;
};

struct SsdPrefetchStats {
    uint64_t calls            = 0;
    uint64_t spans_in         = 0;
    uint64_t spans_coalesced  = 0;
    uint64_t bytes_prefetched = 0;
};

class SsdLayerPrefetcher {
public:
    // Sorts spans by (file_id, offset) ascending and merges overlapping/adjacent
    // spans whose gap is <= `max_merge_gap` bytes so NVMe reads are sequential.
    static std::vector<SsdReadSpan> sort_and_coalesce(std::vector<SsdReadSpan> spans,
                                                      uint64_t max_merge_gap = 65536ull);

    // Issues non-blocking OS readahead (posix_fadvise WILLNEED on Linux) over
    // the sorted/coalesced spans for the upcoming layer.
    size_t prefetch_layer(std::vector<SsdReadSpan> spans, uint64_t max_merge_gap = 65536ull);

    SsdPrefetchStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    std::atomic<uint64_t> calls_{0};
    std::atomic<uint64_t> spans_in_{0};
    std::atomic<uint64_t> spans_coalesced_{0};
    std::atomic<uint64_t> bytes_prefetched_{0};
};

// -----------------------------------------------------------------------------
// 4. NCEPROF1 Expert Profile Format & Exponential Blend
// -----------------------------------------------------------------------------

struct NcExpertProfile {
    uint32_t              n_layer  = 0;
    uint32_t              n_expert = 0;
    std::vector<uint64_t> counts     = {};  // row-major [layer * n_expert + expert]
    bool                  has_mtp    = false;
    std::vector<uint64_t> mtp_counts = {};  // optional [n_expert] when has_mtp == true

    bool valid() const noexcept {
        return n_layer > 0u && n_expert > 0u &&
               counts.size() == static_cast<size_t>(n_layer) * static_cast<size_t>(n_expert) &&
               (!has_mtp || mtp_counts.size() == static_cast<size_t>(n_expert));
    }
};

// Serialize/deserialize NCEPROF1 binary blob with magic "NCEPROF1" + CRC32C checksum.
std::vector<uint8_t> serialize_nceprof1(const NcExpertProfile &prof);
bool deserialize_nceprof1(const uint8_t *data, size_t len, NcExpertProfile &out);

bool save_nceprof1_file(const std::string &path, const NcExpertProfile &prof);
bool load_nceprof1_file(const std::string &path, NcExpertProfile &out);

// Blends a saved baseline profile with newly observed session counts using weight
// `alpha` in [0, 1] for the observed profile:
//   blended = round((1 - alpha) * base + alpha * observed)
// (Normalized to preserve total energy scale when both profiles are non-empty.)
NcExpertProfile blend_nceprof1(const NcExpertProfile &base, const NcExpertProfile &observed, float alpha);

}  // namespace maya::exec
