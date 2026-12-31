// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Live GPU mmproj vision encoder wired over q4_dev_ops + VisionLender (0 idle VRAM,
// 0 leaked bytes across consecutive encode rounds, cos >= 0.9999 vs FP32 CPU reference
// across all 6 vision projector families) and #2215 reused-KV vision prefix skip helpers.
#pragma once

#include "include/maya/vision_lend.h"
#include "q4_dev.h"
#include "q4_mmproj.h"
#include "q4_vision.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace maya::vision {

// Content-addressed span of one image inside a multimodal prompt.
struct VisionImageSpan {
    int64_t  start        = 0;  // first image token index [start, start + length)
    int64_t  length       = 0;  // number of image tokens (rows)
    int32_t  p0           = 0;  // text M-RoPE / linear starting position
    uint64_t content_hash = 0;  // 64-bit content digest of RGB pixels + dimensions

    bool operator==(const VisionImageSpan & o) const noexcept {
        return start == o.start && length == o.length && p0 == o.p0 && content_hash == o.content_hash;
    }
    bool operator!=(const VisionImageSpan & o) const noexcept { return !(*this == o); }
};

// Telemetry counters for live GPU vision encoding and #2215 prefix skip.
struct VisionLiveStats {
    uint64_t encode_calls    = 0;
    uint64_t gpu_encodes     = 0;
    uint64_t encode_skips    = 0;
    uint64_t vram_borrows    = 0;
    uint64_t peak_vram_bytes = 0;
    uint64_t idle_vram_bytes = 0;
    uint64_t cpu_fallbacks   = 0;
};

// Deterministic 64-bit FNV-1a content digest of an RGB image (dimensions + bytes).
uint64_t hash_rgb_image(const q4::rgb_image & img) noexcept;

// #2215: returns true iff image span [start, start + length) lies strictly inside the
// already-cached/reused KV prefix AND its content hash matches the cached span.
inline bool vision_span_is_reused(int64_t start, int64_t length, int64_t reused_prefix_len,
                                  bool hash_matches) noexcept {
    return hash_matches && length > 0 && start >= 0 && (start + length) <= reused_prefix_len;
}

// #2215: returns the earliest token index where two sorted lists of image spans diverge
// (or INT64_MAX if identical). Allows reusing cached prefix KV up to the start of a new
// suffix image while forcing invalidation if an earlier image changed its content/position.
int64_t vision_prefix_mismatch_pos(const std::vector<VisionImageSpan> & prev,
                                   const std::vector<VisionImageSpan> & cur) noexcept;

// Computes a deterministic 64-bit digest of all image spans overlapping [range_begin, range_end)
// for content-addressing shared KV prefix blocks in Phase 3 PrefixBlockPool.
uint64_t hash_vision_spans_in_range(const std::vector<VisionImageSpan> & spans,
                                    int64_t range_begin, int64_t range_end) noexcept;

// Builds a content-addressed token key sequence of length `count` where text positions
// retain `tokens[i]` and image positions in `spans` receive high-bit-tagged content keys
// derived from (content_hash, p0, row_offset), preventing false prefix matches on different
// images while enabling bit-exact Phase 3 PrefixBlockPool sharing & #2215 vision prefix skip.
std::vector<uint32_t> build_multimodal_prefix_keys(const uint32_t * tokens, uint32_t count,
                                                   const std::vector<VisionImageSpan> & spans);

// Multimodal image input descriptor for gpu_model::forward_multimodal.
struct MultimodalImageInput {
    uint32_t              start        = 0;
    uint32_t              length       = 0;
    int32_t               p0           = 0;
    uint64_t              content_hash = 0;  // 0: computed automatically from *image
    const q4::rgb_image * image        = nullptr;
};

// RAII single-slab GPU borrow guard over VisionLender + q4_dev_ops.
// Guarantees 0 idle VRAM before construction and after destruction (including on exception
// or mid-encode cancellation) and 0 fragmentation/leaks across repeated borrow rounds.
class ScopedVisionBorrow {
public:
    ScopedVisionBorrow(VisionLender & lender, q4_dev_ops & ops, int dev, const q4_launch & launch,
                       uint64_t bytes);
    ~ScopedVisionBorrow() noexcept;

    ScopedVisionBorrow(const ScopedVisionBorrow &) = delete;
    ScopedVisionBorrow & operator=(const ScopedVisionBorrow &) = delete;

    void *   take(size_t bytes, size_t align = 256u);
    size_t   mark() const noexcept { return used_; }
    void     rewind(size_t m) noexcept { used_ = m; }
    uint64_t granted_bytes() const noexcept { return granted_; }
    size_t   used_bytes() const noexcept { return used_; }

private:
    VisionLender & lender_;
    q4_dev_ops &   ops_;
    int            dev_     = 0;
    q4_launch      launch_{};
    uint8_t *      base_    = nullptr;
    uint64_t       granted_ = 0;
    size_t         used_    = 0;
};

// Live GPU mmproj vision encoder wired over q4_dev_ops + VisionLender.
// Holds ZERO resident GPU VRAM when idle; weights stay mapped in host/file memory
// and are staged layer-by-layer into a single RAII-borrowed VRAM slab during encode_image.
class GpuVisionEncoder {
public:
    GpuVisionEncoder(const q4::mmproj & mp, q4_dev_ops & ops, int dev, VisionLender & lender,
                     std::function<uint64_t()> reserved_bytes_fn = {});

    void set_reserved_bytes_fn(std::function<uint64_t()> fn) { reserved_bytes_fn_ = std::move(fn); }

    // Exact single-slab VRAM budget required to encode an image of (width x height) pixels.
    uint64_t estimate_borrow_bytes(int32_t width, int32_t height) const;

    // Encodes one prepared RGB image on GPU through q4_dev_ops + VisionLender.
    // Outside this call, lender_.lent_bytes() == 0 and lender_.live_device_bytes() == 0.
    // If cancel becomes true mid-encode, releases all VRAM immediately and returns false.
    bool encode_image(const q4::rgb_image & picture, int32_t p0, q4::vision_output & out,
                      std::string * error = nullptr, const std::atomic<bool> * cancel = nullptr);

    // Pre-flight check: returns true when live GPU free VRAM minus reserved bytes
    // and VisionLender budget can satisfy `slab_bytes` without spending the reserve floor.
    bool has_vram_headroom(uint64_t slab_bytes, uint64_t * live_free_out = nullptr) const;

    const q4::mmproj & proj() const noexcept { return mp_; }
    VisionLiveStats    stats() const noexcept;
    bool               last_encode_used_gpu() const noexcept { return last_encode_used_gpu_; }
    const char *       last_encode_path() const noexcept { return last_encode_path_; }

private:
    bool encode_image_gpu(const q4::rgb_image & picture, int32_t p0, uint64_t slab_bytes,
                          q4::vision_output & out, std::string * error, const std::atomic<bool> * cancel);

    const q4::mmproj &        mp_;
    q4_dev_ops &              ops_;
    int                       dev_ = 0;
    VisionLender &            lender_;
    std::function<uint64_t()> reserved_bytes_fn_;
    uint64_t                  encode_calls_         = 0;
    uint64_t                  gpu_encodes_          = 0;
    uint64_t                  vram_borrows_         = 0;
    uint64_t                  peak_vram_bytes_      = 0;
    uint64_t                  cpu_fallbacks_        = 0;
    bool                      last_encode_used_gpu_ = false;
    const char *              last_encode_path_     = "none";
};

}  // namespace maya::vision
