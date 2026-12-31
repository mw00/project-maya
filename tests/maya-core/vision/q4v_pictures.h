// Project Maya - qwen4moe
//
// q4v_pictures.h: the fixed source pictures of the vision goldens (tests/maya-core/vision/README.md), header only,
// C++17, standard library only. The libmtmd oracle (tools/qwen4/vision/mtmd_oracle.cpp) feeds them to llama.cpp and
// the qwen4moe vision tests make the same bytes here, so no source picture is stored in the repository.
// tools/qwen4/vision/check_goldens.py makes the same bytes in Python.
//
// A picture is W x H pixels of RGB bytes, row major, top row first (the layout of mtmd_bitmap_init). Byte (x, y, c)
// of the picture with key k is
//     n      = fmix32(k * 0x9E3779B9 ^ y * 0x85EBCA6B ^ x * 0xC2B2AE35 ^ c * 0x27D4EB2F)    (uint32 arithmetic)
//     smooth = c == 0 ? x * 255 / (W - 1) : c == 1 ? y * 255 / (H - 1) : (x + y) * 255 / (W + H - 2)
//     byte   = (3 * smooth + (n & 0xFF)) / 4
// with integer division (a divisor of 0, for a picture one pixel wide or high, counts as 1) and fmix32 the
// MurmurHash3 finalizer: h ^= h >> 16; h *= 0x85EBCA6B; h ^= h >> 13; h *= 0xC2B2AE35; h ^= h >> 16.
// So each channel is a ramp with noise on top: the ramps give the resizer smooth areas, the noise reaches every
// filter tap and the bicubic overshoot clamps at 0 and 255.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4v {

inline uint32_t fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

inline std::vector<uint8_t> make_picture(uint32_t key, int w, int h) {
    std::vector<uint8_t> px((size_t) w * (size_t) h * 3);
    const uint32_t dx  = w > 1 ? (uint32_t) (w - 1) : 1u;
    const uint32_t dy  = h > 1 ? (uint32_t) (h - 1) : 1u;
    const uint32_t dxy = w + h > 2 ? (uint32_t) (w + h - 2) : 1u;
    size_t i = 0;
    for (uint32_t y = 0; y < (uint32_t) h; ++y) {
        for (uint32_t x = 0; x < (uint32_t) w; ++x) {
            for (uint32_t c = 0; c < 3; ++c) {
                const uint32_t n = fmix32(key * 0x9E3779B9u ^ y * 0x85EBCA6Bu ^ x * 0xC2B2AE35u ^ c * 0x27D4EB2Fu);
                const uint32_t smooth = c == 0 ? x * 255u / dx : c == 1 ? y * 255u / dy : (x + y) * 255u / dxy;
                px[i++] = (uint8_t) ((3u * smooth + (n & 0xFFu)) / 4u);
            }
        }
    }
    return px;
}

// FNV-1a 64 of a byte string; the goldens store it for every source and resized picture
inline uint64_t fnv1a64(const uint8_t * p, size_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

inline uint64_t fnv1a64(const std::vector<uint8_t> & v) {
    return fnv1a64(v.data(), v.size());
}

// the cases of the goldens. A clip has n_frames frames, frame f with key key + f, all of the same size; the oracle
// hands them to libmtmd as video frames (mtmd_bitmap_set_is_video and _set_mergeable), so frames 0 and 1 make one
// chunk (one temporal patch) and frame 2 a chunk of its own.
struct picture_case {
    const char * name;
    uint32_t     key;
    int          width;
    int          height;
    int          n_frames;  // 1 for a still picture
    const char * why;
};

inline const std::vector<picture_case> & cases() {
    static const std::vector<picture_case> k = {
        { "square",     1,  62,  62, 1, "square; 64 x 64 after resizing, the grid of the position table (no interpolation)" },
        { "nonsquare",  2, 100,  52, 1, "wide; both edges round half to even (12.5 -> 12, 6.5 -> 6): 96 x 48" },
        { "small",      3,  10,   7, 1, "below the minimum of 8 tokens: scaled up to 32 x 24 (12 tokens)" },
        { "large",      4, 600, 520, 1, "above the maximum of 4096 tokens: scaled down to 544 x 472 (4012 tokens)" },
        { "clip",      10,  50,  30, 3, "three video frames snapped to 48 x 32: frames 0+1 merged, frame 2 alone" },
    };
    return k;
}

inline const picture_case * find_case(const std::string & name) {
    for (const picture_case & c : cases()) {
        if (name == c.name) {
            return &c;
        }
    }
    return nullptr;
}

}  // namespace q4v
