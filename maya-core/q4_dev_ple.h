// Project Maya - Maya-Core
//
// q4_dev_ple.h - the PLE row cache (docs/maya-core/GPU_DESIGN.md, section 4.10). The PLE table is a hash range over
// every n-gram head (160,003,584 rows of 128 values in the real model: 11.5 to 41 GB by type), read at random: every
// input of a step reads ple_heads rows of it. The engine maps the GGUF, so a row costs a page-cache hit or a page
// fault to the SSD; the cache keeps hot rows in RAM and turns the misses of a step into one batch of parallel reads
// issued before the rows are needed.
//
//   - Content: raw rows exactly as in the file, decoded at gather time (q4::dequantize_row, then the table's scale),
//     so a hit, a miss and a read that bypasses the cache give the same bits. Shared by all sequences.
//   - Structure: a slab of `cap` row slots; q4_row_index, an open-addressing table of 2*cap (a power of two) uint32
//     row id -> slot entries (linear probing, deletion by backward shift); CLOCK replacement (a reference bit per
//     slot, the hand skips pinned slots). One mutex. A row that finds every slot pinned is read from the mapping
//     (counted as a bypass), so any capacity, even 1, gives the same results.
//   - A table that fits the capacity is read whole (in the background by default) and never misses after that.
//   - Row offsets are 64-bit (row * row_bytes), row ids 32-bit.
//
// Host code (q4_core); portable C++17 plus posix_madvise where it exists.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace q4 {
class model;
class thread_pool;
struct fitq_table_desc;
}  // namespace q4

// The PLE table as the loader maps it.
struct q4_ple_table {
    const uint8_t *            data      = nullptr;  // row r at data + r * row_bytes (GGUF)
    const q4::fitq_table_desc * fitq     = nullptr;  // non-null when type == T_FITQ_TABLE (sharded FITQ table)
    uint64_t                   n_rows    = 0;
    uint64_t                   row_bytes = 0;        // raw row bytes (GGUF) or packed slot bytes (FITQ: 8 + max_row_bytes)
    uint32_t                   type      = 0;        // ggml type id or T_FITQ_TABLE
    int32_t                    head_dim  = 0;        // values per row
    bool                       has_scale = false;    // the file has the optional scale tensor
    float                      scale     = 1.0f;
};

// Throws q4::error when the model has no PLE table or its type cannot be decoded.
q4_ple_table q4_ple_table_of(const q4::model & m);

// One row: head_dim floats, decoded as the reference does (q4_ref.cpp:1722-1729).
void q4_ple_decode(const q4_ple_table & t, const uint8_t * src, float * dst);

// One row by index straight from the backing table (handles both flat GGUF and sharded FITQ tables).
void q4_ple_decode_row(const q4_ple_table & t, uint64_t row, float * dst);

// The open-addressing index of the cache: row id -> slot, for at most `cap` slots.
class q4_row_index {
  public:
    static constexpr uint32_t none = 0xffffffffu;

    explicit q4_row_index(uint32_t cap = 0);

    uint32_t find(uint32_t row) const;          // the row's slot, or none
    void     insert(uint32_t row, uint32_t slot);  // the row must be absent and the slot < cap
    bool     erase(uint32_t row);               // false when absent
    void     clear();

    uint32_t size() const { return size_; }
    uint32_t cap() const { return (uint32_t) row_of_.size(); }
    uint32_t buckets() const { return (uint32_t) tab_.size(); }
    uint32_t row_of(uint32_t slot) const { return row_of_[slot]; }

    // The invariants (every entry reachable from its home bucket without an empty bucket between, each slot once,
    // the count); an empty string when they hold.
    std::string check() const;

  private:
    uint32_t home(uint32_t row) const { return (uint32_t) ((row * 0x9E3779B1u) >> shift_) & mask_; }

    std::vector<uint32_t> tab_;     // bucket -> slot, none when empty
    std::vector<uint32_t> row_of_;  // slot -> row id of the entry that uses it
    uint32_t              mask_  = 0;
    uint32_t              shift_ = 0;
    uint32_t              size_  = 0;
};

// Reads the mapped PLE table into the page cache on a background thread. Without a row cache (the GPU backend's
// default) every step decodes its rows straight from the mapping, so with a cold page cache (the first start after a
// reboot, or once other files pushed the table out) most rows of every token wait on a disk read on the critical
// path, and the table only warms up as it is used: 10 GB of FITQ table at a few hundred rows a token takes far longer
// than any run. The read changes no value. MAYA_Q4_PLE_PREFAULT: 0 / off never, 1 / on always; otherwise on
// when the table is at most a quarter of the RAM. The mapping must outlive it; the destructor stops the read and waits for it.
class q4_ple_prefault {
  public:
    q4_ple_prefault() = default;
    ~q4_ple_prefault();

    q4_ple_prefault(const q4_ple_prefault &)             = delete;
    q4_ple_prefault & operator=(const q4_ple_prefault &) = delete;

    // starts the read of t's rows (and FITQ scales); does nothing when called again or when it is off
    void start(const q4_ple_table & t);

  private:
    std::atomic_bool stop_{ false };
    std::thread      th_;
};

class q4_ple_cache {
  public:
    static constexpr uint32_t direct = 0xffffffffu;  // a row read from the mapping (no slot)

    struct counters {
        // every lookup is exactly one of hits, rows_read, bypass, waits: lookups == hits + rows_read + bypass + waits
        uint64_t lookups    = 0;  // rows asked for (gather, pin, prefetch)
        uint64_t hits       = 0;  // found in a slot, loaded
        uint64_t rows_read  = 0;  // rows a lookup copied from the mapping into a slot
        uint64_t bytes_read = 0;  // bytes copied from the mapping (rows_read and rows_bg)
        uint64_t bypass     = 0;  // rows that found every slot pinned (or a cache of 0 rows)
        uint64_t waits      = 0;  // found in a slot that was being read (a duplicate in the same call, or a row
                                  // another thread was reading): no read of their own
        uint64_t rows_bg    = 0;  // rows the background read of a whole table copied (not lookups)
    };

    // cap_rows: row slots (0: no slot, every row is read from the mapping; >= the table's rows: the whole table is
    // held, read in the background when `background`, else in the constructor). The mapping must outlive the cache.
    q4_ple_cache(const q4_ple_table & t, uint64_t cap_rows, bool background = true);
    ~q4_ple_cache();

    q4_ple_cache(const q4_ple_cache &)             = delete;
    q4_ple_cache & operator=(const q4_ple_cache &) = delete;

    // Row slots for a byte budget (gpu_backend_options::ple_cache_mb), at most the table's rows.
    static uint64_t rows_for_budget(const q4_ple_table & t, uint64_t bytes);
    // The default budget of 4.10: min(512 MiB, RAM / 16) (512 MiB when the RAM size is unknown).
    static uint64_t default_budget();

    const q4_ple_table & table() const { return t_; }
    int32_t              head_dim() const { return t_.head_dim; }
    uint64_t             capacity() const { return cap_; }
    bool                 whole() const { return whole_; }

    // Decodes rows[0 .. n) into dst (n rows of head_dim floats) through the cache. prefetch: the rows are looked up
    // and the misses read in one batch (sorted by offset, parallel on pool) before any is decoded; otherwise each row
    // is looked up and read when it is met. Either way the bits are the table's.
    void gather(const uint32_t * rows, size_t n, float * dst, bool prefetch = true, q4::thread_pool * pool = nullptr);

    // Brings rows into the cache (the decode-path prefetch of the sampling candidates); never evicts pinned rows.
    void prefetch(const uint32_t * rows, size_t n, q4::thread_pool * pool = nullptr);

    // Lower level: pins the rows' slots, reading the misses (in one batch when `batch`); slots[i] = the slot of
    // rows[i], or `direct`. Every pin is matched by an unpin of the same slots.
    void            pin(const uint32_t * rows, size_t n, uint32_t * slots, bool batch, q4::thread_pool * pool);
    void            unpin(const uint32_t * slots, size_t n);
    const uint8_t * row_data(uint32_t row, uint32_t slot) const;  // the slot's bytes, or the mapping's (direct)

    counters    stats() const;
    bool        resident(uint32_t row) const;  // loaded in a slot
    uint64_t    n_pinned() const;              // slots with a pin
    std::string check() const;                 // the structure's invariants; empty when they hold
    void        wait_loaded();                 // a whole table: waits for the background read

  private:
    enum : uint8_t { st_empty = 0, st_loading = 1, st_ready = 2 };

    void     load_rows(const std::vector<uint32_t> & slots, q4::thread_pool * pool);  // outside the lock
    uint32_t victim();                                                               // under the lock
    void     pin_whole(const uint32_t * rows, size_t n, uint32_t * slots, bool batch, q4::thread_pool * pool);
    void     background_load();

    q4_ple_table t_;
    uint64_t     cap_   = 0;
    bool         whole_ = false;

    std::vector<uint8_t> slab_;  // cap_ rows of row_bytes

    // the cache of cap_ < n_rows slots (guarded by mu_)
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    q4_row_index            idx_;
    std::vector<uint8_t>    st_, ref_;
    std::vector<uint32_t>   pins_, tag_;  // pin counts; the call that is reading a loading slot
    uint32_t                serial_ = 0;
    uint32_t                hand_   = 0;
    uint32_t                n_used_ = 0;  // slots handed out at least once
    counters                c_;

    // the whole table: one state per row (slot = row id)
    std::unique_ptr<std::atomic<uint8_t>[]> wst_;
    std::atomic<bool>                       stop_{ false };
    std::thread                             loader_;
};
