// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::vision {

// Core vision runtime and GPU memory lending (VLEND / VRECLAIM).
//
// The engine lends free VRAM to the vision tower only on demand and takes it
// back before a text step needs it. Every lend or reclaim changes a generation
// counter so cached derived rows are never read across a reclaim.

struct lend_config {
    uint32_t device_index        = 0;
    uint64_t device_free_bytes   = 0;  // free VRAM observed before lending
    uint64_t engine_reserve_bytes = 0; // VRAM the text engine keeps for itself
    uint64_t max_lend_bytes      = 0;  // hard cap on what the vision tower may hold
};

class VisionLender {
public:
    explicit VisionLender(const lend_config & config);

    // VLEND: grants up to requested bytes of the available budget.
    uint64_t lend(uint64_t requested_bytes);
    // VRECLAIM: takes back up to requested bytes; requested 0 reclaims all lent.
    uint64_t reclaim(uint64_t requested_bytes);

    // Refresh live device free VRAM, reserve floor, and optional max lend cap while idle.
    // Returns false without modifying state if any VRAM is currently lent or allocated.
    bool refresh_budget(uint64_t device_free_bytes, uint64_t engine_reserve_bytes,
                        uint64_t max_lend_bytes = 0);

    uint64_t lent_bytes() const;
    uint64_t available() const;
    uint64_t generation() const;
    uint32_t device() const;
    uint64_t total_lends() const;
    uint64_t total_reclaims() const;
    const lend_config & config() const { return cfg_; }

    // Live GPU device memory tracking (must be strictly 0 while idle / outside borrow scope).
    void record_device_alloc(uint64_t bytes);
    void record_device_release(uint64_t bytes);
    void record_borrow_scope();
    uint64_t live_device_bytes() const;
    uint64_t live_device_allocs() const;
    uint64_t peak_device_bytes() const;
    uint64_t borrow_scopes() const;

    // Empty when the invariants hold: lent <= cap, live_device_bytes <= lent, never exceeds budget.
    std::string check() const;

private:
    lend_config cfg_{};
    uint64_t    lent_               = 0;
    uint64_t    cap_                = 0;
    uint64_t    generation_         = 0;
    uint64_t    lends_              = 0;
    uint64_t    reclaims_           = 0;
    uint64_t    live_device_bytes_  = 0;
    uint64_t    live_device_allocs_ = 0;
    uint64_t    peak_device_bytes_  = 0;
    uint64_t    borrow_scopes_      = 0;
};

// A borrowed RGB8 image, row stride in bytes.
struct image_view {
    uint32_t width  = 0;
    uint32_t height = 0;
    uint32_t stride = 0;
    const uint8_t * rgb = nullptr;
};

// Rows produced by the vision tower: nx * ny embeddings with M-RoPE positions.
struct vision_rows {
    int32_t nx     = 0;
    int32_t ny     = 0;
    int32_t n_embd = 0;
    int32_t p0     = 0;
    int32_t n_pos  = 0;
    std::vector<float>   embd;  // nx * ny * n_embd
    std::vector<int32_t> pos;   // nx * ny * 4: (t, y, x, z)
};

struct model_shape {
    uint32_t n_embd       = 0;
    uint32_t patch        = 14;
    uint32_t merge        = 2;
    uint32_t min_pixels   = 0;    // 0 disables the lower bound
    uint32_t max_pixels   = 0;    // 0 disables the upper bound
    uint64_t bytes_per_row = 0;   // working memory one output row needs
};

// CPU reference vision runtime: deterministic tiled encoding under a lend
// budget. Tiling changes only the number of chunks, never an output bit.
class VisionRuntime {
public:
    VisionRuntime(uint32_t device, model_shape shape, const lend_config & config);

    // VLEND / VRECLAIM forwarded to the lender. Reclaim invalidates cached rows.
    uint64_t vlend(uint64_t requested_bytes);
    uint64_t vreclaim(uint64_t requested_bytes);

    // Encodes a prepared image of width/height multiples of patch * merge.
    // Returns 0 on success, 1 when the lend budget cannot hold even one row of
    // working memory, 2 for an invalid image or shape.
    int encode(const image_view & image, int32_t p0, vision_rows & out, std::string * error);

    const VisionLender & lender() const;
    const model_shape &  shape() const;
    uint64_t generation() const;
    uint64_t cached_bytes() const;     // derived rows currently held
    uint64_t encode_chunks() const;    // chunks used by the last encode
    uint64_t peak_bytes() const;       // peak working bytes of the last encode
    uint64_t bytes_needed(uint32_t width, uint32_t height) const;

private:
    VisionLender lender_;
    model_shape  shape_{};
    uint64_t     cached_bytes_ = 0;
    uint64_t     cached_generation_ = 0;
    uint64_t     chunks_ = 0;
    uint64_t     peak_ = 0;
    void invalidate_cache();
};

}  // namespace maya::vision
