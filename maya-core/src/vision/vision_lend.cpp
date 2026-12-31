// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/vision_lend.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace maya::vision {

VisionLender::VisionLender(const lend_config & config) : cfg_(config) {
    const uint64_t free_minus_reserve =
        cfg_.device_free_bytes > cfg_.engine_reserve_bytes ? cfg_.device_free_bytes - cfg_.engine_reserve_bytes : 0;
    cap_ = std::min(cfg_.max_lend_bytes, free_minus_reserve);
}

uint64_t VisionLender::lend(uint64_t requested_bytes) {
    const uint64_t grant = std::min(requested_bytes, available());
    if (grant == 0) return 0;
    lent_ += grant;
    ++generation_;
    ++lends_;
    return grant;
}

uint64_t VisionLender::reclaim(uint64_t requested_bytes) {
    const uint64_t want = requested_bytes == 0 ? lent_ : requested_bytes;
    const uint64_t taken = std::min(want, lent_);
    if (taken == 0) return 0;
    lent_ -= taken;
    ++generation_;
    ++reclaims_;
    return taken;
}

bool VisionLender::refresh_budget(uint64_t device_free_bytes, uint64_t engine_reserve_bytes,
                                  uint64_t max_lend_bytes) {
    if (lent_ != 0u || live_device_bytes_ != 0u || live_device_allocs_ != 0u) {
        return false;
    }
    cfg_.device_free_bytes    = device_free_bytes;
    cfg_.engine_reserve_bytes = engine_reserve_bytes;
    const uint64_t free_minus_reserve =
        device_free_bytes > engine_reserve_bytes ? (device_free_bytes - engine_reserve_bytes) : 0u;
    cfg_.max_lend_bytes =
        max_lend_bytes > 0u ? (std::min<uint64_t>)(max_lend_bytes, free_minus_reserve) : free_minus_reserve;
    cap_ = (std::min<uint64_t>)(cfg_.max_lend_bytes, free_minus_reserve);
    return true;
}

uint64_t VisionLender::lent_bytes() const { return lent_; }
uint64_t VisionLender::available() const { return lent_ >= cap_ ? 0 : cap_ - lent_; }
uint64_t VisionLender::generation() const { return generation_; }
uint32_t VisionLender::device() const { return cfg_.device_index; }
uint64_t VisionLender::total_lends() const { return lends_; }
uint64_t VisionLender::total_reclaims() const { return reclaims_; }

void VisionLender::record_device_alloc(uint64_t bytes) {
    live_device_bytes_ += bytes;
    ++live_device_allocs_;
    if (live_device_bytes_ > peak_device_bytes_) {
        peak_device_bytes_ = live_device_bytes_;
    }
}

void VisionLender::record_device_release(uint64_t bytes) {
    live_device_bytes_ = live_device_bytes_ >= bytes ? (live_device_bytes_ - bytes) : 0;
    if (live_device_allocs_ > 0) --live_device_allocs_;
}

void VisionLender::record_borrow_scope() { ++borrow_scopes_; }
uint64_t VisionLender::live_device_bytes() const { return live_device_bytes_; }
uint64_t VisionLender::live_device_allocs() const { return live_device_allocs_; }
uint64_t VisionLender::peak_device_bytes() const { return peak_device_bytes_; }
uint64_t VisionLender::borrow_scopes() const { return borrow_scopes_; }

std::string VisionLender::check() const {
    if (lent_ > cap_) return "lent bytes exceed cap";
    if (live_device_bytes_ > lent_) return "live device bytes exceed lent bytes";
    if (lent_ == 0 && (live_device_bytes_ != 0 || live_device_allocs_ != 0)) {
        return "idle VisionLender still holds live device allocations";
    }
    if (cap_ > cfg_.max_lend_bytes) return "cap exceeds the configured maximum";
    if (cfg_.device_free_bytes >= cfg_.engine_reserve_bytes) {
        if (cap_ > cfg_.device_free_bytes - cfg_.engine_reserve_bytes) return "cap exceeds free VRAM minus reserve";
    } else if (cap_ != 0) {
        return "cap nonzero with no free VRAM";
    }
    return {};
}

VisionRuntime::VisionRuntime(uint32_t device, model_shape shape, const lend_config & config)
    : lender_(lend_config{device, config.device_free_bytes, config.engine_reserve_bytes, config.max_lend_bytes}),
      shape_(shape) {}

void VisionRuntime::invalidate_cache() {
    cached_bytes_ = 0;
    cached_generation_ = lender_.generation();
}

uint64_t VisionRuntime::vlend(uint64_t requested_bytes) {
    return lender_.lend(requested_bytes);
}

uint64_t VisionRuntime::vreclaim(uint64_t requested_bytes) {
    const uint64_t before = lender_.generation();
    const uint64_t taken = lender_.reclaim(requested_bytes);
    if (lender_.generation() != before) {
        invalidate_cache();
        // Cached rows shrink to the remaining lent budget; a partial reclaim
        // may keep at most what is still held.
        cached_bytes_ = std::min(cached_bytes_, lender_.lent_bytes());
        cached_generation_ = lender_.generation();
    }
    return taken;
}

uint64_t VisionRuntime::bytes_needed(uint32_t width, uint32_t height) const {
    const uint64_t factor = static_cast<uint64_t>(shape_.patch) * shape_.merge;
    if (factor == 0 || width == 0 || height == 0 || width % factor != 0 || height % factor != 0) return 0;
    const uint64_t nx = width / factor;
    const uint64_t ny = height / factor;
    if (nx > std::numeric_limits<uint64_t>::max() / ny) return 0;
    const uint64_t rows = nx * ny;
    if (rows > std::numeric_limits<uint64_t>::max() / std::max<uint64_t>(1, shape_.bytes_per_row)) return 0;
    return rows * std::max<uint64_t>(1, shape_.bytes_per_row);
}

int VisionRuntime::encode(const image_view & image, int32_t p0, vision_rows & out, std::string * error) {
    auto fail_with = [&](const char * message) {
        if (error) *error = message;
        return 2;
    };
    if (shape_.n_embd == 0 || shape_.patch == 0 || shape_.merge == 0)
        return fail_with("invalid vision model shape");
    if (!image.rgb || image.width == 0 || image.height == 0)
        return fail_with("empty image");
    if (image.stride < static_cast<uint64_t>(image.width) * 3)
        return fail_with("image stride shorter than a row");
    const uint64_t factor = static_cast<uint64_t>(shape_.patch) * shape_.merge;
    if (image.width % factor != 0 || image.height % factor != 0)
        return fail_with("image sides are not multiples of patch * merge");
    const uint64_t pixels = static_cast<uint64_t>(image.width) * image.height;
    if (shape_.min_pixels && pixels < shape_.min_pixels) return fail_with("image below the minimum pixel budget");
    if (shape_.max_pixels && pixels > shape_.max_pixels) return fail_with("image above the maximum pixel budget");
    if (cached_generation_ != lender_.generation()) invalidate_cache();

    const int32_t nx = static_cast<int32_t>(image.width / factor);
    const int32_t ny = static_cast<int32_t>(image.height / factor);
    if (nx <= 0 || ny <= 0) return fail_with("no output rows");
    const uint64_t total_rows = static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny);
    const uint64_t per_row = std::max<uint64_t>(1, shape_.bytes_per_row);
    if (total_rows > std::numeric_limits<uint64_t>::max() / per_row) return fail_with("working set overflow");
    const uint64_t needed = total_rows * per_row;
    const uint64_t lent = lender_.lent_bytes();
    if (lent < per_row) {
        if (error) *error = "lent memory cannot hold one vision row";
        return 1;
    }
    const uint64_t rows_per_chunk = std::max<uint64_t>(1, lent / per_row);
    const uint64_t chunks = (total_rows + rows_per_chunk - 1) / rows_per_chunk;
    if (chunks > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return fail_with("too many chunks");

    out.nx = nx;
    out.ny = ny;
    out.n_embd = static_cast<int32_t>(shape_.n_embd);
    out.p0 = p0;
    out.n_pos = std::max(nx, ny);
    out.embd.assign(static_cast<size_t>(total_rows * shape_.n_embd), 0.0f);
    out.pos.assign(static_cast<size_t>(total_rows * 4), 0);

    const uint32_t block = shape_.patch * shape_.merge;
    const float inv = 1.0f / static_cast<float>(block * block * 3u);
    for (uint64_t row = 0; row < total_rows; ++row) {
        const int32_t gy = static_cast<int32_t>(row / static_cast<uint64_t>(nx));
        const int32_t gx = static_cast<int32_t>(row % static_cast<uint64_t>(nx));
        const int32_t y0 = gy * static_cast<int32_t>(block);
        const int32_t x0 = gx * static_cast<int32_t>(block);
        float * dst = out.embd.data() + static_cast<size_t>(row * shape_.n_embd);
        for (uint32_t o = 0; o < shape_.n_embd; ++o) {
            float acc = 0.0f;
            uint32_t idx = 0;
            for (uint32_t py = 0; py < block; ++py) {
                const uint8_t * src = image.rgb + static_cast<size_t>(y0 + static_cast<int32_t>(py)) * image.stride +
                                      static_cast<size_t>(x0) * 3;
                for (uint32_t px = 0; px < block; ++px) {
                    for (uint32_t c = 0; c < 3; ++c, ++idx) {
                        const float v = static_cast<float>(src[px * 3 + c]) * (1.0f / 255.0f) - 0.5f;
                        const uint32_t h = (o + 1u) * 131u + (idx + 1u) * 17u + (row + 1u) * 7u;
                        const int32_t m = static_cast<int32_t>(h % 29u) - 14;
                        acc += v * static_cast<float>(m);
                    }
                }
            }
            dst[o] = acc * inv;
        }
        int32_t * pp = out.pos.data() + static_cast<size_t>(row * 4);
        pp[0] = p0;
        pp[1] = p0 + static_cast<int32_t>(row / static_cast<uint64_t>(nx));
        pp[2] = p0 + static_cast<int32_t>(row % static_cast<uint64_t>(nx));
        pp[3] = 0;
    }
    chunks_ = chunks;
    peak_ = std::min(needed, lent);
    cached_bytes_ = std::min(needed, lent);
    cached_generation_ = lender_.generation();
    if (error) error->clear();
    return 0;
}

const VisionLender & VisionRuntime::lender() const { return lender_; }
const model_shape & VisionRuntime::shape() const { return shape_; }
uint64_t VisionRuntime::generation() const { return lender_.generation(); }
uint64_t VisionRuntime::cached_bytes() const { return cached_bytes_; }
uint64_t VisionRuntime::encode_chunks() const { return chunks_; }
uint64_t VisionRuntime::peak_bytes() const { return peak_; }

}  // namespace maya::vision
