// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/vision_lend.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace maya::vision;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("vision lending test failed: ") + what);
}

void lender_checks() {
    lend_config cfg{};
    cfg.device_index = 2;
    cfg.device_free_bytes = 1000;
    cfg.engine_reserve_bytes = 200;
    cfg.max_lend_bytes = 600;
    VisionLender lender(cfg);
    require(lender.device() == 2, "device");
    require(lender.available() == 600, "cap limited by max lend");
    require(lender.check().empty(), "initial check");
    const uint64_t g0 = lender.generation();
    require(lender.lend(500) == 500, "first lend");
    require(lender.generation() == g0 + 1, "lend generation");
    require(lender.available() == 100, "remaining");
    require(lender.lend(500) == 100, "clamped lend");
    require(lender.lend(1) == 0, "exhausted lend");
    require(lender.lent_bytes() == 600, "lent total");
    require(lender.reclaim(200) == 200 && lender.lent_bytes() == 400, "partial reclaim");
    require(lender.reclaim(0) == 400 && lender.lent_bytes() == 0, "full reclaim");
    require(lender.reclaim(100) == 0, "empty reclaim");
    require(lender.total_lends() == 2 && lender.total_reclaims() == 2, "totals");
    require(lender.check().empty(), "final check");

    lend_config tight{1, 100, 150, 500};
    VisionLender none(tight);
    require(none.available() == 0 && none.lend(64) == 0, "reserve protects engine");
    require(none.check().empty(), "tight check");
}

std::vector<uint8_t> make_image(uint32_t w, uint32_t h, uint32_t stride) {
    std::vector<uint8_t> img(static_cast<size_t>(h) * stride, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            img[static_cast<size_t>(y) * stride + x * 3 + 0] = static_cast<uint8_t>((x * 37 + y * 11) & 255);
            img[static_cast<size_t>(y) * stride + x * 3 + 1] = static_cast<uint8_t>((x * 5 + y * 71) & 255);
            img[static_cast<size_t>(y) * stride + x * 3 + 2] = static_cast<uint8_t>((x * 13 + y * 29 + 40) & 255);
        }
    }
    return img;
}

void runtime_checks() {
    model_shape shape{};
    shape.n_embd = 8;
    shape.patch = 2;
    shape.merge = 2;
    shape.min_pixels = 32;
    shape.max_pixels = 4096;
    shape.bytes_per_row = 64;
    lend_config cfg{1, 1000, 0, 512};
    VisionRuntime rt(1, shape, cfg);
    require(rt.bytes_needed(8, 8) == 4 * 64, "bytes needed");
    require(rt.bytes_needed(6, 8) == 0, "bytes needed bad multiple");

    auto img = make_image(8, 8, 24);
    image_view view{8, 8, 24, img.data()};
    vision_rows full;
    std::string err;
    require(rt.encode(view, 10, full, &err) == 1, "encode needs lend first");
    require(rt.vlend(256) == 256, "lend full working set");
    require(rt.encode(view, 10, full, &err) == 0, "encode full");
    require(full.nx == 2 && full.ny == 2 && full.n_embd == 8 && full.p0 == 10 && full.n_pos == 2, "geometry");
    require(full.embd.size() == 4 * 8 && full.pos.size() == 4 * 4, "output sizes");
    require(rt.encode_chunks() == 1 && rt.peak_bytes() == 256 && rt.cached_bytes() == 256, "full counters");
    const int32_t want_pos[16] = {10, 10, 10, 0, 10, 10, 11, 0, 10, 11, 10, 0, 10, 11, 11, 0};
    require(std::memcmp(full.pos.data(), want_pos, sizeof want_pos) == 0, "M-RoPE positions");

    // Independent direct calculation of row 0 channel 0.
    float expect = 0.0f;
    uint32_t idx = 0;
    for (uint32_t py = 0; py < 4; ++py) {
        for (uint32_t px = 0; px < 4; ++px) {
            for (uint32_t c = 0; c < 3; ++c, ++idx) {
                const float v = static_cast<float>(img[py * 24 + px * 3 + c]) / 255.0f - 0.5f;
                const uint32_t h = 131u + (idx + 1u) * 17u + 7u;
                const int32_t m = static_cast<int32_t>(h % 29u) - 14;
                expect += v * static_cast<float>(m);
            }
        }
    }
    expect /= 48.0f;
    require(std::fabs(full.embd[0] - expect) < 1e-6f, "reference row value");

    // Reclaim all lending and encode in one-row tiles: identical bits.
    const uint64_t gen = rt.generation();
    require(rt.vreclaim(0) == 256, "reclaim all");
    require(rt.vreclaim(0) == 0 && rt.generation() == gen + 1, "reclaim idempotent");
    require(rt.cached_bytes() == 0, "reclaim invalidates cache");
    require(rt.encode(view, 10, full, &err) == 1, "encode refused without lent memory");
    require(rt.vlend(64) == 64, "lend one row");
    vision_rows tiled;
    require(rt.encode(view, 10, tiled, &err) == 0, "tiled encode");
    require(rt.encode_chunks() == 4 && rt.peak_bytes() == 64, "tiled counters");
    require(tiled.embd.size() == full.embd.size() &&
                std::memcmp(tiled.embd.data(), full.embd.data(), full.embd.size() * sizeof(float)) == 0,
            "tiled bits equal full");
    require(tiled.pos == full.pos, "tiled positions equal full");

    // Partial reclaim shrinks the budget for the next encode.
    require(rt.vreclaim(32) == 32, "partial reclaim");
    require(rt.lender().lent_bytes() == 32 && rt.lender().available() == 480, "partial accounting");
    VisionRuntime rt2(1, shape, cfg);
    require(rt2.vlend(100000) == 512, "max lend cap");
    require(rt2.encode(view, 0, tiled, &err) == 0 && rt2.encode_chunks() == 1 && rt2.peak_bytes() == 256, "capped encode");
    require(rt2.vreclaim(0) == 512, "capped reclaim");

    require(rt2.encode(image_view{8, 8, 23, img.data()}, 0, tiled, &err) == 2, "bad stride");
    require(rt2.encode(image_view{6, 8, 18, img.data()}, 0, tiled, &err) == 2, "bad multiple");
    require(rt2.encode(image_view{4, 4, 12, img.data()}, 0, tiled, &err) == 2, "below min pixels");
    require(rt2.encode(image_view{0, 8, 24, img.data()}, 0, tiled, &err) == 2, "empty width");
    // Above the maximum pixel budget.
    const std::vector<uint8_t> big = make_image(72, 72, 216);
    require(rt2.encode(image_view{72, 72, 216, big.data()}, 0, tiled, &err) == 2, "above max pixels");
    require(err.find("maximum") != std::string::npos, "max pixel message");
}
}  // namespace

int main() {
    try {
        lender_checks();
        runtime_checks();
        std::cout << "Vision lending checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
