// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// kv_cold_store.h - 4 KiB sector-aligned Direct-I/O L4 cold KV block archive,
// bounded Warm Pinned-RAM LRU block cache, gap-coalesced sparse top-K range
// reader, and cross-platform rotational HDD guard.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace maya::kv {

constexpr size_t kColdSectorBytes = 4096u;

enum class StorageKind : uint32_t {
    unknown        = 0,
    non_rotational = 1,
    rotational     = 2,
};

struct StorageProbeResult {
    StorageKind kind = StorageKind::unknown;
    std::string device_name;
    std::string detail;
};

using StorageProbeFn = std::function<StorageProbeResult(const std::string &path)>;

// Inspect the underlying block device for path (resolving missing leaf files via
// parent directory, partitions, DM/LVM/MD slave chains, and mountpoints on Linux,
// or StorageDeviceSeekPenaltyProperty via IOCTL_STORAGE_QUERY_PROPERTY on Windows).
StorageProbeResult probe_storage_device(const std::string &path);

// Testable Linux sysfs rotational resolver over an arbitrary sysfs root directory
// (e.g., "/sys" in production or a temporary tree in unit tests).
StorageProbeResult probe_sysfs_block_tree(const std::string &sysfs_root, const std::string &block_name);

// Throws std::runtime_error if path resolves to a rotational/spinning HDD.
void require_non_rotational_storage(const std::string &path, const StorageProbeFn &probe = {});

// A contiguous range of cold blocks [first_block, last_block] to fetch in one
// sector-aligned direct-I/O read, bridging up to max_gap_blocks unused blocks.
struct CoalescedRun {
    uint32_t first_block = 0;
    uint32_t last_block  = 0;  // inclusive
    uint32_t gap_blocks  = 0;  // number of unrequested gap blocks bridged inside this run
};

// Plan gap-coalesced sector-aligned read runs over sorted unique block IDs.
std::vector<CoalescedRun> plan_coalesced_runs(const std::vector<uint32_t> &sorted_unique_ids,
                                              size_t block_disk_bytes,
                                              uint32_t max_gap_blocks,
                                              size_t max_span_bytes);

struct ColdKvStats {
    bool     direct_io_active      = false;
    uint64_t disk_write_ops        = 0;
    uint64_t disk_write_bytes      = 0;
    uint64_t disk_read_ops         = 0;
    uint64_t disk_read_bytes       = 0;
    uint64_t blocks_written        = 0;
    uint64_t blocks_read           = 0;
    uint64_t coalesced_runs        = 0;
    uint64_t coalesced_gap_blocks  = 0;
    uint64_t warm_hits             = 0;
    uint64_t warm_misses           = 0;
    uint64_t warm_evictions        = 0;
    uint64_t warm_bytes_used       = 0;
    uint64_t warm_bytes_cap        = 0;
    uint64_t write_back_absorbs    = 0;
    uint64_t write_back_flushes    = 0;
    uint64_t async_writes_queued   = 0;
    uint64_t async_writes_completed = 0;
    uint64_t inflight_read_hits    = 0;
};

struct ColdKvConfig {
    std::string    path;
    size_t         row_bytes               = 0;
    uint32_t       block_rows              = 4u;
    bool           direct_io               = true;
    bool           require_direct_io       = false;
    size_t         warm_cache_bytes        = 0;
    uint32_t       max_coalesce_gap_blocks = 2u;
    size_t         max_coalesce_span_bytes = 4u << 20;  // 4 MiB
    bool           remove_on_close         = false;
    bool           write_back              = false;     // opt-in DRAM-first write-back via Warm LRU
    bool           async_writer            = false;     // opt-in background writer thread (read/write separation)
    size_t         async_queue_max_bytes   = 64u << 20; // backpressure cap for pending async writes (64 MiB)
    StorageProbeFn storage_probe;  // optional test override; empty = real OS probe

    // Optional pinned-RAM allocator hooks for the Warm LRU block cache slab.
    // When null, Warm LRU uses a 4 KiB-aligned host slab (and 0 bytes if warm_cache_bytes == 0).
    void *(*alloc_warm)(size_t bytes, void *ctx) = nullptr;
    void (*free_warm)(void *ptr, void *ctx)      = nullptr;
    void *alloc_ctx                              = nullptr;
};

// Sector-aligned Direct-I/O L4 cold KV block archive with optional bounded
// Warm Pinned-RAM LRU block cache.
//
// Each logical block contains `block_rows` KV rows (`block_payload_bytes =
// block_rows * row_bytes`) stored on disk at offset `block_id * block_disk_bytes`,
// where `block_disk_bytes = align_up(block_payload_bytes, 4096)`.
// Strictly refuses spinning/rotational HDD paths at open time.
class ColdKvStore {
public:
    explicit ColdKvStore(const ColdKvConfig &cfg);
    ~ColdKvStore();

    ColdKvStore(const ColdKvStore &)            = delete;
    ColdKvStore &operator=(const ColdKvStore &) = delete;
    ColdKvStore(ColdKvStore &&) noexcept;
    ColdKvStore &operator=(ColdKvStore &&) noexcept;

    // Write `block_count` contiguous blocks starting at `block_begin` from packed
    // payload `src` (`block_count * block_payload_bytes()` bytes).
    void write_blocks(uint32_t block_begin, uint32_t block_count, const uint8_t *src);

    // Read `count` arbitrary (possibly unsorted or duplicated) block IDs into `dst`
    // (`count * block_payload_bytes()` bytes), serving hits from Warm LRU cache and
    // fetching misses via gap-coalesced 4 KiB-aligned direct-I/O reads.
    void read_blocks(const uint32_t *block_ids, uint32_t count, uint8_t *dst);

    // Discard all blocks at index >= new_block_count (evicts Warm entries and truncates file).
    void truncate_blocks(uint32_t new_block_count);

    // Drop all Warm LRU cache entries (flushes dirty blocks first when write_back is enabled).
    void clear_warm_cache();

    // Flush all dirty Warm LRU blocks and wait for any pending async background writes to reach disk.
    // Safe no-op when neither write_back nor async_writer is enabled.
    void flush();

    const std::string &path() const;
    size_t             row_bytes() const;
    uint32_t           block_rows() const;
    size_t             block_payload_bytes() const;
    size_t             block_disk_bytes() const;
    uint32_t           block_count() const;
    bool               is_direct_io() const;
    ColdKvStats        stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Sector-aligned direct-I/O raw byte-range spill/restore helpers for one-shot
// file transfer (replaces buffered std::fopen stubs while strictly refusing HDDs).
void direct_write_file_bytes(const std::string &path, const uint8_t *src, size_t nbytes,
                             bool direct_io = true, bool *used_direct_out = nullptr,
                             const StorageProbeFn &probe = {});

void direct_read_file_bytes(const std::string &path, uint8_t *dst, size_t nbytes,
                            bool direct_io = true, bool *used_direct_out = nullptr,
                            const StorageProbeFn &probe = {});

}  // namespace maya::kv
