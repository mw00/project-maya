// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::side {

// Row formats of a side table (PLE n-gram, Engram or a similar lookup table).
// All multi-byte fields are little endian. A row is a sequence of independent
// blocks, so a gather never reads neighbouring rows when a row is decoded.
enum row_type : uint32_t {
    row_f32 = 0x01, row_f16 = 0x02, row_bf16 = 0x03, row_int8 = 0x04,
    row_q8_0 = 0x05, row_mxfp8 = 0x06, row_nvfp4 = 0x07, row_f8_e4m3 = 0x08
};

constexpr uint32_t block_values(row_type type) {
    switch (type) {
    case row_f32:
    case row_f16:
    case row_bf16:
    case row_int8:
    case row_f8_e4m3:
        return 1;
    case row_q8_0:
    case row_mxfp8:
        return 32;
    case row_nvfp4:
        return 16;
    }
    return 0;
}

constexpr uint32_t block_bytes(row_type type) {
    switch (type) {
    case row_f32:
        return 4;
    case row_f16:
    case row_bf16:
        return 2;
    case row_int8:
    case row_f8_e4m3:
        return 1;
    case row_q8_0:
        return 34;
    case row_mxfp8:
        return 33;
    case row_nvfp4:
        return 9;
    }
    return 0;
}

// The encoded size of one row, or 0 when the type or count is invalid.
uint64_t row_bytes(row_type type, uint32_t values);

// A borrowed descriptor of one side table.
struct table_desc {
    uint32_t struct_size = 0;
    uint32_t kind       = 0;       // caller-defined table family tag (PLE, Engram, ...)
    uint32_t type       = 0;       // row_type
    uint64_t rows       = 0;       // row ids are in [0, rows)
    uint32_t values     = 0;       // decoded floats per row
    uint32_t encoded    = 0;       // must equal row_bytes(type, values)
    float    scale      = 1.0f;    // global table multiplier; 0 is treated as an error
    uint32_t flags      = 0;       // bit 0: caller requires direct I/O when available
};

// Reference row codec. The encoder is for fixtures and CPU references; the
// decoder is the canonical arithmetic for a row of the given type. scale is
// the table's global multiplier, stored block scales multiply it.
void encode_row(row_type type, uint32_t values, const float * src, float scale, uint8_t * dst);
void decode_row(row_type type, uint32_t values, const uint8_t * src, float scale, float * dst);

// A row source: reads encoded rows by id into a caller buffer. It returns 0 on
// success and a non-zero value on failure, leaving a UTF-8 message in err.
// Reads are synchronous and may be batched in any order. The source must not
// retain dst. A direct-I/O source reads pages from the device without
// populating the page cache where the platform supports it.
struct source_v1 {
    uint32_t struct_size = 0;
    void *   context     = nullptr;
    int (*read)(void * context, const table_desc & table, const uint32_t * row_ids, uint32_t count,
                uint8_t * dst, size_t dst_bytes, char * err, size_t err_bytes) = nullptr;
    int (*is_direct)(void * context) = nullptr;  // optional: non-zero when direct I/O is active
    void (*destroy)(void * context) = nullptr;
};

// A source over a borrowed contiguous encoded table (CPU reference and tests).
// The bytes must stay alive while the source or any Reader using it is alive.
source_v1 memory_source(const uint8_t * bytes, uint64_t total_bytes);

// A source over a local file. direct selects O_DIRECT on POSIX when the
// platform accepts it (falls back to buffered reads otherwise).
source_v1 file_source(const char * path, table_desc table, bool direct, std::string * error);

// A source over a slice of a local file starting at base_offset (for example a
// GGUF tensor inside a sharded checkpoint). Reads stay within [base_offset, file_size).
source_v1 file_source_at(const char * path, uint64_t base_offset, table_desc table, bool direct,
                         std::string * error);

// A source over an ordered list of local shard files whose concatenated rows
// cover table.rows (each shard's byte length must be a multiple of table.encoded).
source_v1 sharded_file_source(const std::vector<std::string> & paths, table_desc table, bool direct,
                              std::string * error);

// Bounded direct-I/O row reader for PLE / Engram side tables.
//
// The cache holds at most cache_bytes / row_bytes rows, never more than the
// budget, so the table's full size is never copied into RAM as a side effect.
// A row is either found in a cached slot, read from the source, or (when every
// slot is pinned or the cache is disabled) read and decoded directly. Cache
// hits, misses and direct reads decode to identical bits.
class Reader {
public:
    Reader(table_desc table, source_v1 source, uint64_t cache_bytes);
    ~Reader();
    Reader(const Reader &) = delete;
    Reader & operator=(const Reader &) = delete;

    const table_desc & table() const;
    bool direct_io() const;
    uint64_t budget_bytes() const;
    uint64_t capacity() const;  // row slots
    uint64_t resident_bytes() const;

    // Decodes n rows into dst (n * values floats). With prefetch all misses are
    // read in one source call before decoding; otherwise each missed row is read
    // when it is met. Throws std::runtime_error on an invalid id or source error.
    void gather(const uint32_t * row_ids, size_t n, float * dst, bool prefetch = true);

    // Reads missing rows into the cache without evicting pinned slots.
    void prefetch(const uint32_t * row_ids, size_t n);

    // Reads n raw encoded rows into dst (n * table().encoded bytes) without
    // allocating bypass pins. Checks the bounded cache when capacity() > 0 and
    // deduplicates repeated row ids within a batched source read.
    void read_raw(const uint32_t * row_ids, size_t n, uint8_t * dst, bool batch = true);

    // Pins rows and returns opaque slot ids (one per row) for row_data/unpin.
    void pin(const uint32_t * row_ids, size_t n, uint32_t * slots, bool batch = true);
    void unpin(const uint32_t * slots, size_t n);
    const uint8_t * row_data(uint32_t row, uint32_t slot) const;

    struct counters {
        uint64_t lookups    = 0;  // rows asked for (gather, prefetch, pin)
        uint64_t hits       = 0;  // found in a cache slot
        uint64_t rows_read  = 0;  // rows copied from the source
        uint64_t bypass     = 0;  // rows decoded without a cache slot
        uint64_t bytes_read = 0;  // raw bytes copied from the source
        uint64_t evictions  = 0;  // cached rows removed to make room
    };
    counters stats() const;
    uint64_t source_calls() const;

    // Structure invariants: empty when they hold, otherwise a short reason.
    std::string check() const;
    void clear_cache();

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// Convenience: opens a local file and wraps it in a Reader. Returns null and
// sets error on an invalid descriptor or an unreadable file.
std::unique_ptr<Reader> open_file(const char * path, table_desc table, uint64_t cache_bytes, bool direct,
                                  std::string * error);

std::unique_ptr<Reader> open_file_at(const char * path, uint64_t base_offset, table_desc table,
                                     uint64_t cache_bytes, bool direct, std::string * error);

std::unique_ptr<Reader> open_sharded_files(const std::vector<std::string> & paths, table_desc table,
                                           uint64_t cache_bytes, bool direct, std::string * error);

}  // namespace maya::side
