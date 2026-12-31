// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include "core_blocks.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace maya::kv {

// A KV store with a fixed resident ring and an optional spill tier that stands
// in for SSD storage. One append stores K and V for the next token position in
// the configured format (FP32, FP16, Q8, FP8 E4M3, FP4 E2M1, compressed MLA
// FP8/FP4, or FP4 after a signed Walsh-Hadamard rotation). Evicted rows go to
// the spill tier when enabled; a fetch decodes resident or spilled rows with
// identical bits.
struct config {
    uint32_t       n_kv_head   = 0;
    uint32_t       head_dim    = 0;
    maya_kv_format format      = MAYA_KV_F16;
    uint64_t       ring_cells  = 0;     // resident token slots; must be > 0
    uint32_t       seed        = 0;     // Hadamard sign seed
    bool           spill_enabled = false;
    uint64_t       spill_limit_bytes = 0;  // 0: unlimited spill store
};

class Store {
public:
    explicit Store(config cfg);
    ~Store();
    Store(const Store &) = delete;
    Store & operator=(const Store &) = delete;

    // Encoded bytes of one K vector and one V vector.
    uint64_t vector_bytes() const;
    uint64_t token_bytes() const;  // both K and V
    uint64_t capacity() const;     // ring_cells
    uint64_t values() const;       // n_kv_head * head_dim
    uint64_t tokens() const;       // number of appended positions
    uint64_t resident_count() const;

    // Appends the next token at position tokens(). Throws std::runtime_error
    // on an invalid buffer size or spill accounting failure.
    void append(const float * k, const float * v);

    bool is_resident(uint64_t pos) const;
    bool is_spilled(uint64_t pos) const;

    // Decodes K and V for pos into k and v (values() floats each). Reloads a
    // spilled row into the ring when reloading is true. Throws when the row
    // was never written or was dropped.
    void fetch(uint64_t pos, float * k, float * v, bool reload = false);

    // Moves every resident row to the spill tier (needs spill_enabled).
    void spill_all();

    // Discards all resident and spilled rows at positions >= new_tokens and
    // sets tokens() to new_tokens. Throws if new_tokens > tokens().
    void rewind(uint64_t new_tokens);

    uint64_t evictions() const;
    uint64_t spill_writes() const;
    uint64_t spill_reloads() const;
    uint64_t spill_dropped() const;
    uint64_t spill_bytes() const;
    uint64_t spill_entries() const;
    uint64_t spill_limit() const;

    // Empty when the internal invariants hold.
    std::string check() const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace maya::kv
