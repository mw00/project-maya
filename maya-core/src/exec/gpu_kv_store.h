// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu_kv_store.h - GPU KV cache buffer manager supporting F32, F16, and FP8
// storage, optional 4 KiB-aligned Direct-I/O L4 cold NVMe spill + bounded
// Warm Pinned-RAM LRU block cache, and symmetric int8 + FP16-scale quantized
// indexer key storage (QuantIndexStore).
#pragma once

#include "include/maya/core_blocks.h"
#include "q4_dev.h"
#include "src/mem/kv_cold_store.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace maya::kv {

constexpr int32_t kDs4KvFmtIdxI8   = 3;  // q4a_ds4::kv_fmt code for symmetric int8 + FP16-scale indexer keys
constexpr int32_t kGlm53IdxFmtF32  = 0;  // q4a_glm53::idx_fmt code for FP32 indexer keys
constexpr int32_t kGlm53IdxFmtI8   = 1;  // q4a_glm53::idx_fmt code for symmetric int8 + FP16-scale indexer keys

// Symmetric per-row int8 + FP16-scale indexer key helpers (CPU reference, bit-exact with GPU kernels).
// Row layout: int8_t q[elems] followed by little-endian uint16_t scale_f16, padded to 4-byte alignment.
size_t idx_i8_row_bytes(uint32_t elems);
int    idx_i8_encode_row_host(uint32_t elems, const float *src, uint8_t *dst);
int    idx_i8_decode_row_host(uint32_t elems, const uint8_t *src, float *dst);
float  idx_i8_dot_host(uint32_t elems, const float *q, const uint8_t *k_row);
void   idx_i8_score_relu_host(uint32_t n_keys, uint32_t n_heads, uint32_t dim,
                              const float *iq, const float *iw, float scale,
                              const uint8_t *ik_rows, float *scores_out);

// Immutable read-only shared GPU buffer for prefix rows [0 .. rows),
// reference-counted via std::shared_ptr so N concurrent GpuStores share
// 1x VRAM without duplication while each slot owns only its private suffix.
class SharedGpuPrefixBuffer {
public:
    SharedGpuPrefixBuffer(q4_dev_ops &ops, int dev, const q4_launch &launch,
                          const void *src, uint32_t rows, size_t row_bytes,
                          q4_mem kind = q4_mem::device);
    ~SharedGpuPrefixBuffer();

    SharedGpuPrefixBuffer(const SharedGpuPrefixBuffer &)            = delete;
    SharedGpuPrefixBuffer &operator=(const SharedGpuPrefixBuffer &) = delete;

    const void *raw_ptr() const noexcept { return ptr_; }
    uint32_t    rows() const noexcept { return rows_; }
    size_t      row_bytes() const noexcept { return row_bytes_; }
    size_t      allocated_bytes() const noexcept { return alloc_bytes_; }
    q4_mem      mem_kind() const noexcept { return kind_; }
    int         device() const noexcept { return dev_; }

private:
    q4_dev_ops *ops_         = nullptr;
    int         dev_         = 0;
    void       *ptr_         = nullptr;
    uint32_t    rows_        = 0u;
    size_t      row_bytes_   = 0u;
    size_t      alloc_bytes_ = 0u;
    q4_mem      kind_        = q4_mem::device;
};

// Shared 1-copy TP host KV slab (#2128): when tp_degree > 1 ranks share replicated
// host-spilled KV rows, all ranks attach to a single shared host backing allocation
// instead of duplicating tp_degree copies in host RAM.
class SharedTpHostKvSlab {
public:
    SharedTpHostKvSlab(uint32_t tp_degree, uint32_t cap_rows, size_t row_bytes, maya_kv_format format);
    ~SharedTpHostKvSlab() = default;

    SharedTpHostKvSlab(const SharedTpHostKvSlab &) = delete;
    SharedTpHostKvSlab &operator=(const SharedTpHostKvSlab &) = delete;

    uint32_t       tp_degree() const noexcept { return tp_degree_; }
    uint32_t       capacity() const noexcept { return cap_rows_; }
    size_t         row_bytes() const noexcept { return row_bytes_; }
    maya_kv_format format() const noexcept { return format_; }
    size_t         allocated_bytes() const noexcept { return storage_.size(); }
    size_t         saved_bytes() const noexcept {
        return (tp_degree_ > 1u) ? static_cast<size_t>(tp_degree_ - 1u) * storage_.size() : 0u;
    }
    uint8_t       *raw_ptr() noexcept { return storage_.empty() ? nullptr : storage_.data(); }
    const uint8_t *raw_ptr() const noexcept { return storage_.empty() ? nullptr : storage_.data(); }
    uint8_t       *row_ptr(uint32_t row) noexcept {
        return (row < cap_rows_) ? (storage_.data() + static_cast<size_t>(row) * row_bytes_) : nullptr;
    }
    const uint8_t *row_ptr(uint32_t row) const noexcept {
        return (row < cap_rows_) ? (storage_.data() + static_cast<size_t>(row) * row_bytes_) : nullptr;
    }

private:
    uint32_t             tp_degree_ = 1u;
    uint32_t             cap_rows_  = 0u;
    size_t               row_bytes_ = 0u;
    maya_kv_format       format_    = MAYA_KV_F32;
    std::vector<uint8_t> storage_;
};

// Shared overflow-safe KV capacity planning & transactional staging helpers (P0-3, P1-2, P1-5).
struct KvGrowPlan {
    bool     will_realloc = false;
    uint32_t next_cap     = 0;
    size_t   alloc_bytes  = 0;
    q4_mem   dst_kind     = q4_mem::device;
};

KvGrowPlan plan_kv_store_grow(bool has_ptr, uint32_t cur_cap, uint32_t min_cap, size_t row_bytes,
                              q4_mem cur_kind, uint32_t resident_limit, uint32_t need_rows,
                              bool force_spill = false);

struct OldKvHandle {
    void  *ptr         = nullptr;
    size_t alloc_bytes = 0;
    q4_mem kind        = q4_mem::device;

    bool active() const noexcept { return ptr != nullptr; }
};

struct StagedKvAlloc {
    q4_dev_ops *ops               = nullptr;
    int         dev               = 0;
    void       *ptr               = nullptr;
    uint32_t    new_cap           = 0;
    size_t      alloc_bytes       = 0;
    q4_mem      kind              = q4_mem::device;
    bool        copy_issued       = false;
    bool        release_uncertain = false;

    StagedKvAlloc() = default;
    ~StagedKvAlloc() noexcept { abort(); }
    StagedKvAlloc(const StagedKvAlloc &)            = delete;
    StagedKvAlloc &operator=(const StagedKvAlloc &) = delete;
    StagedKvAlloc(StagedKvAlloc &&o) noexcept;
    StagedKvAlloc &operator=(StagedKvAlloc &&o) noexcept;

    bool active() const noexcept { return ptr != nullptr; }
    void abort() noexcept;
};

// Minimal GPU KV buffer replacing grow_preserve_f32 with format-aware storage
// and optional 3-tier residency (Hot VRAM -> Warm Pinned-RAM LRU -> Cold L4 NVMe Direct-I/O)
// plus zero-copy read-only shared prefix attachment with private suffix storage.
class GpuStore {
public:
    using AllocHook = std::function<void(uint64_t bytes)>;
    using FreeHook  = std::function<void()>;

    struct ColdSpillConfig {
        std::string    path;
        uint32_t       block_rows              = 4u;
        size_t         warm_cache_bytes        = 0;
        bool           direct_io               = true;
        bool           require_direct_io       = false;
        uint32_t       max_coalesce_gap_blocks = 2u;
        size_t         max_coalesce_span_bytes = 4u << 20;
        bool           remove_on_close         = false;
        bool           write_back              = false;
        bool           async_writer            = false;
        size_t         async_queue_max_bytes   = 64u << 20;
        StorageProbeFn storage_probe;
    };

    GpuStore();
    ~GpuStore();

    GpuStore(const GpuStore &)            = delete;
    GpuStore &operator=(const GpuStore &) = delete;
    GpuStore(GpuStore &&o) noexcept;
    GpuStore &operator=(GpuStore &&o) noexcept;

    // Configure KV format (MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_Q8, MAYA_KV_FP8, or MAYA_KV_MLA_FP4) and row width.
    void configure(maya_kv_format format, uint32_t row_elems, uint32_t min_cap = 256u);
    // Configure with explicit per-row byte width (e.g., split-layout MAYA_KV_MLA_FP4 latent + FP16 k_pe).
    void configure_custom_row_bytes(maya_kv_format format, uint32_t row_elems, size_t row_bytes, uint32_t min_cap = 64u);

    // Optional VRAM residency cap in rows (0 = unlimited VRAM). When need_rows exceeds
    // max_vram_rows, ensure_capacity transparently migrates storage to q4_mem::host_mapped
    // so VRAM stays bounded while GPU kernels keep bit-exact access.
    void set_resident_limit(uint32_t max_vram_rows);
    uint32_t resident_limit() const { return resident_limit_; }

    // Configure optional 4 KiB-aligned Direct-I/O L4 cold KV archive + Warm Pinned-RAM LRU cache.
    // Strictly refuses rotational/spinning HDD paths. When ops != nullptr and warm_cache_bytes > 0,
    // the Warm LRU slab is allocated as pinned host_mapped memory via ops.
    void configure_cold_spill(const ColdSpillConfig &cfg, q4_dev_ops *ops = nullptr, int dev = 0);
    bool has_cold_spill() const { return cold_ != nullptr; }
    const ColdKvStore *cold_store() const { return cold_.get(); }
    ColdKvStore       *cold_store() { return cold_.get(); }
    ColdKvStats        cold_stats() const;
    void               release_cold_spill() noexcept;

    // Grow device storage to hold at least need_rows, preserving the first preserve_rows.
    // Returns true if the underlying buffer was reallocated (callers should invalidate graphs).
    bool ensure_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                         uint32_t need_rows, uint32_t preserve_rows,
                         const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    // Transactional 2-phase growth: plan, stage (alloc + alias check + copy), publish noexcept,
    // and retire old handles only after sync + group-wide publish (P0-3, P0-7, P1-2).
    KvGrowPlan plan_capacity(uint32_t need_rows, bool force_spill = false) const;
    StagedKvAlloc stage_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                 uint32_t need_rows, uint32_t preserve_rows,
                                 bool force_spill = false, bool validate_kernel_alias = true);
    OldKvHandle publish_staged_noexcept(StagedKvAlloc &staged) noexcept;
    bool commit_staged(StagedKvAlloc &staged, q4_dev_ops &ops, int dev,
                       const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    // Spill contiguous blocks [src_row_begin, src_row_begin + block_count * block_rows) from GPU
    // to L4 cold block indices [cold_block_begin, cold_block_begin + block_count).
    void spill_blocks_to_cold(q4_dev_ops &ops, const q4_launch &launch,
                              uint32_t src_row_begin, uint32_t cold_block_begin,
                              uint32_t block_count);

    // Fetch sparse top-K L4 cold blocks (via Warm Pinned-RAM LRU + gap-coalesced direct-I/O reads)
    // and upload them into GPU rows starting at dst_row_begin.
    void fetch_blocks_from_cold(q4_dev_ops &ops, const q4_launch &launch,
                                const uint32_t *cold_block_ids, uint32_t block_count,
                                uint32_t dst_row_begin);

    void truncate_cold_blocks(uint32_t new_block_count);
    void clear_cold_warm_cache();
    void flush_cold_blocks();

    // One-shot sector-aligned Direct-I/O spill/restore for a contiguous row range
    // [row_begin, row_begin + row_count), strictly refusing rotational HDDs.
    void spill_rows_to_file(q4_dev_ops &ops, const q4_launch &launch, const std::string &path,
                            uint32_t row_begin, uint32_t row_count,
                            const StorageProbeFn &probe = {}) const;
    void restore_rows_from_file(q4_dev_ops &ops, const q4_launch &launch, const std::string &path,
                                uint32_t row_begin, uint32_t row_count,
                                const StorageProbeFn &probe = {});

    void clear(q4_dev_ops &ops, const q4_launch &launch);
    void release(q4_dev_ops &ops, int dev, const FreeHook &on_free = {}) noexcept;

    // Zero-copy read-only shared prefix attachment + private suffix helpers (Phase 3).
    void attach_shared_prefix(std::shared_ptr<const SharedGpuPrefixBuffer> prefix);
    void detach_shared_prefix() noexcept;
    bool has_shared_prefix() const noexcept { return shared_prefix_ != nullptr; }
    uint32_t shared_prefix_rows() const noexcept { return shared_prefix_ ? shared_prefix_->rows() : 0u; }
    const void *shared_prefix_ptr() const noexcept { return shared_prefix_ ? shared_prefix_->raw_ptr() : nullptr; }
    size_t shared_prefix_bytes() const noexcept { return shared_prefix_ ? shared_prefix_->allocated_bytes() : 0u; }
    const std::shared_ptr<const SharedGpuPrefixBuffer> &shared_prefix() const noexcept { return shared_prefix_; }

    // Shared 1-copy TP host KV attachment (#2128).
    void attach_shared_tp_host_kv(std::shared_ptr<SharedTpHostKvSlab> slab);
    void detach_shared_tp_host_kv() noexcept;
    bool has_shared_tp_host_kv() const noexcept { return shared_tp_host_kv_ != nullptr; }
    const std::shared_ptr<SharedTpHostKvSlab> &shared_tp_host_kv() const noexcept { return shared_tp_host_kv_; }
    size_t shared_tp_host_kv_saved_bytes() const noexcept {
        return shared_tp_host_kv_ ? shared_tp_host_kv_->saved_bytes() : 0u;
    }

    // Allocate private suffix storage sized strictly for divergent suffix rows (not prefix + suffix).
    bool ensure_suffix_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                uint32_t need_suffix_rows, uint32_t preserve_suffix_rows,
                                const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    // Download/upload an arbitrary contiguous row slice [row_begin, row_begin + row_count).
    void download_row_range(q4_dev_ops &ops, const q4_launch &launch,
                            uint32_t row_begin, uint32_t row_count, uint8_t *dst) const;
    void upload_row_range(q4_dev_ops &ops, const q4_launch &launch,
                          uint32_t row_begin, uint32_t row_count, const uint8_t *src);

    // Byte pointer & byte count for contiguous row slice [row_begin, row_begin + row_count).
    void *row_slice_ptr(uint32_t row_begin, uint32_t row_count, size_t *bytes_out = nullptr) const;

    // Live cross-device remote KV slice staging (24ff33f79 YOCO invariant):
    // copies [row_begin, row_begin + row_count) from producer src_store on src_dev into
    // this consumer GpuStore on dst_dev via non-blocking event-synchronized peer copy.
    // When sync_event_out != nullptr, records a completion event on dst_dev's compute queue.
    void stage_remote_slice_from(q4_dev_ops &ops, int dst_dev, const GpuStore &src_store, int src_dev,
                                 uint32_t row_begin, uint32_t row_count, int *sync_event_out = nullptr);

    void          *raw_ptr() const { return ptr_; }
    float         *f32_ptr() const { return static_cast<float *>(ptr_); }
    uint16_t      *f16_ptr() const { return static_cast<uint16_t *>(ptr_); }
    uint8_t       *u8_ptr() const { return static_cast<uint8_t *>(ptr_); }
    // Verified kernel-dispatch pointer: returns ptr_ for device buffers, or the verified
    // ops.device_ptr(ptr_) alias for host_mapped spill buffers while ptr_ remains the
    // host handle for release(). Throws q4::error if alias lookup fails or returns null.
    void *kernel_ptr(const q4_dev_ops &ops) const {
        if (ptr_ == nullptr) return nullptr;
        if (mem_kind_ != q4_mem::host_mapped) return ptr_;
        void *dp = ops.device_ptr(ptr_);
        if (dp == nullptr) {
            throw q4::error("GpuStore: host_mapped KV buffer has no valid device_ptr alias");
        }
        return dp;
    }
    float    *kernel_f32_ptr(const q4_dev_ops &ops) const { return static_cast<float *>(kernel_ptr(ops)); }
    uint16_t *kernel_f16_ptr(const q4_dev_ops &ops) const { return static_cast<uint16_t *>(kernel_ptr(ops)); }
    uint8_t  *kernel_u8_ptr(const q4_dev_ops &ops) const { return static_cast<uint8_t *>(kernel_ptr(ops)); }
    maya_kv_format format() const { return format_; }
    int32_t        kernel_fmt_code() const;  // 0 = F32, 1 = F16, 2 = FP8, 4 = MLA_FP4
    uint32_t       row_elems() const { return row_elems_; }
    size_t         row_bytes() const { return row_bytes_; }
    uint32_t       min_capacity() const noexcept { return min_cap_; }
    uint32_t       capacity() const { return cap_rows_; }
    size_t         allocated_bytes() const { return alloc_bytes_; }
    size_t         vram_bytes() const { return mem_kind_ == q4_mem::device ? alloc_bytes_ : 0u; }
    size_t         spill_bytes() const { return mem_kind_ == q4_mem::host_mapped ? alloc_bytes_ : 0u; }
    bool           is_spilled() const { return ptr_ != nullptr && mem_kind_ == q4_mem::host_mapped; }
    q4_mem         mem_kind() const { return mem_kind_; }
    bool           is_f16() const { return format_ == MAYA_KV_F16; }

    static size_t elem_bytes_for(maya_kv_format format, uint32_t row_elems);
    static const char *format_name(maya_kv_format format);
    static maya_kv_format parse_format(const std::string &name, bool repeatable);

    // Host reference encode/decode helpers (for unit tests & parity checks).
    static int encode_row_host(maya_kv_format format, uint32_t elems, const float *src, uint8_t *dst);
    static int decode_row_host(maya_kv_format format, uint32_t elems, const uint8_t *src, float *dst);

private:
    struct PinnedWarmCtx;

    maya_kv_format format_         = MAYA_KV_F32;
    uint32_t       row_elems_      = 0;
    size_t         row_bytes_      = 0;
    uint32_t       min_cap_        = 256u;
    uint32_t       resident_limit_ = 0;
    uint32_t       cap_rows_       = 0;
    void          *ptr_            = nullptr;
    size_t         alloc_bytes_    = 0;
    q4_mem         mem_kind_       = q4_mem::device;
    std::unique_ptr<PinnedWarmCtx>                 warm_ctx_;
    std::unique_ptr<ColdKvStore>                   cold_;
    std::shared_ptr<const SharedGpuPrefixBuffer>   shared_prefix_;
    std::shared_ptr<SharedTpHostKvSlab>            shared_tp_host_kv_;
};

// GPU indexer key buffer supporting either exact FP32 rows or symmetric
// per-row int8 + FP16-scale quantized rows (~4x smaller than FP32), with
// optional L4 cold spill and canonical FP32 Q4RS checkpoint round-trip.
class QuantIndexStore {
public:
    using AllocHook = GpuStore::AllocHook;
    using FreeHook  = GpuStore::FreeHook;

    QuantIndexStore();
    ~QuantIndexStore();

    QuantIndexStore(const QuantIndexStore &)            = delete;
    QuantIndexStore &operator=(const QuantIndexStore &) = delete;
    QuantIndexStore(QuantIndexStore &&o) noexcept;
    QuantIndexStore &operator=(QuantIndexStore &&o) noexcept;

    void configure(uint32_t dim, bool quantized, uint32_t min_cap = 64u);
    void set_resident_limit(uint32_t max_vram_rows) { resident_limit_ = max_vram_rows; }
    uint32_t resident_limit() const { return resident_limit_; }

    void configure_cold_spill(const GpuStore::ColdSpillConfig &cfg, q4_dev_ops *ops = nullptr, int dev = 0);
    bool has_cold_spill() const { return cold_ != nullptr; }
    const ColdKvStore *cold_store() const { return cold_.get(); }
    ColdKvStats        cold_stats() const;
    void               release_cold_spill() noexcept;

    bool ensure_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                         uint32_t need_rows, uint32_t preserve_rows,
                         const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    KvGrowPlan plan_capacity(uint32_t need_rows, bool force_spill = false) const;
    StagedKvAlloc stage_capacity(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                 uint32_t need_rows, uint32_t preserve_rows,
                                 bool force_spill = false, bool validate_kernel_alias = true);
    OldKvHandle publish_staged_noexcept(StagedKvAlloc &staged) noexcept;
    bool commit_staged(StagedKvAlloc &staged, q4_dev_ops &ops, int dev,
                       const AllocHook &on_alloc = {}, const FreeHook &on_free = {});

    void spill_blocks_to_cold(q4_dev_ops &ops, const q4_launch &launch,
                              uint32_t src_row_begin, uint32_t cold_block_begin,
                              uint32_t block_count);
    void fetch_blocks_from_cold(q4_dev_ops &ops, const q4_launch &launch,
                                const uint32_t *cold_block_ids, uint32_t block_count,
                                uint32_t dst_row_begin);

    // Canonical FP32 serialization/deserialization helpers for Q4RS compatibility.
    void download_rows_as_f32(q4_dev_ops &ops, const q4_launch &launch,
                              uint32_t row_count, std::vector<float> &out) const;
    void upload_rows_from_f32(q4_dev_ops &ops, const q4_launch &launch,
                              const float *src, uint32_t row_count);

    // Raw row-range download/upload helpers for Phase 3 prefix block sealing & suffix restore.
    void download_row_range(q4_dev_ops &ops, const q4_launch &launch,
                            uint32_t row_begin, uint32_t row_count, uint8_t *dst) const;
    void upload_row_range(q4_dev_ops &ops, const q4_launch &launch,
                          uint32_t row_begin, uint32_t row_count, const uint8_t *src);

    void clear(q4_dev_ops &ops, const q4_launch &launch);
    void release(q4_dev_ops &ops, int dev, const FreeHook &on_free = {}) noexcept;

    void    *raw_ptr() const { return ptr_; }
    float   *f32_ptr() const { return static_cast<float *>(ptr_); }
    uint8_t *u8_ptr() const { return static_cast<uint8_t *>(ptr_); }
    // Verified kernel-dispatch pointer for host_mapped spill buffers (never returns raw host ptr).
    void *kernel_ptr(const q4_dev_ops &ops) const {
        if (ptr_ == nullptr) return nullptr;
        if (mem_kind_ != q4_mem::host_mapped) return ptr_;
        void *dp = ops.device_ptr(ptr_);
        if (dp == nullptr) {
            throw q4::error("QuantIndexStore: host_mapped index buffer has no valid device_ptr alias");
        }
        return dp;
    }
    float   *kernel_f32_ptr(const q4_dev_ops &ops) const { return static_cast<float *>(kernel_ptr(ops)); }
    uint8_t *kernel_u8_ptr(const q4_dev_ops &ops) const { return static_cast<uint8_t *>(kernel_ptr(ops)); }
    bool     is_quantized() const { return quantized_; }
    int32_t  ds4_kv_fmt_code() const { return quantized_ ? kDs4KvFmtIdxI8 : 0; }
    int32_t  glm53_idx_fmt_code() const { return quantized_ ? kGlm53IdxFmtI8 : kGlm53IdxFmtF32; }
    uint32_t dim() const { return dim_; }
    uint32_t row_elems() const { return dim_; }
    size_t   row_bytes() const { return row_bytes_; }
    uint32_t min_capacity() const noexcept { return min_cap_; }
    uint32_t capacity() const { return cap_rows_; }
    size_t   allocated_bytes() const { return alloc_bytes_; }
    size_t   vram_bytes() const { return mem_kind_ == q4_mem::device ? alloc_bytes_ : 0u; }
    size_t   spill_bytes() const { return mem_kind_ == q4_mem::host_mapped ? alloc_bytes_ : 0u; }
    bool     is_spilled() const { return ptr_ != nullptr && mem_kind_ == q4_mem::host_mapped; }
    q4_mem   mem_kind() const { return mem_kind_; }

private:
    struct PinnedWarmCtx;

    uint32_t       dim_            = 0;
    bool           quantized_      = false;
    size_t         row_bytes_      = 0;
    uint32_t       min_cap_        = 64u;
    uint32_t       resident_limit_ = 0;
    uint32_t       cap_rows_       = 0;
    void          *ptr_            = nullptr;
    size_t         alloc_bytes_    = 0;
    q4_mem         mem_kind_       = q4_mem::device;
    std::unique_ptr<PinnedWarmCtx> warm_ctx_;
    std::unique_ptr<ColdKvStore>   cold_;
};

}  // namespace maya::kv
