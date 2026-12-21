// src/ds4/ds4_imma4_policy.hpp - Pure-C++ policy, launch planner, and host tile repacker for IQ4_XS IMMA.
//
// Shared between src/ds4/ds4_imma4.{cuh,cu} and tests/ds4_imma4_policy_test.cpp (CPU-only, no GPU headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace maya::ds4::gguf::imma4 {

constexpr int kTileM = 16;
constexpr int kTileK = 256;
constexpr int kIq4XsType = 23;   // ggml GGML_TYPE_IQ4_XS (verified against iq::kIQ4_XS in ds4_imma4.cuh)
constexpr size_t kIq4XsBlockBytes = 136u;
constexpr size_t kIq4XsTileBytes = (size_t) kTileM * kIq4XsBlockBytes;   // 2176 B = 16 * 136 B
constexpr int kAutoMinK = 1024;
constexpr int kMaxMvJobs = 16;
constexpr int kMaxMvCols = 16;
constexpr int kSplitKMaxTiles = 128;
constexpr int kSplitKMinK = 1024;

// ggml kvalues_iq4nl[16] non-linear 4-bit code table
constexpr int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

constexpr bool supported_type(int gg_type) {
    return gg_type == kIq4XsType;
}

constexpr size_t tile_bytes(int gg_type) {
    return gg_type == kIq4XsType ? kIq4XsTileBytes : 0u;
}

constexpr bool shape_valid(int gg_type, int n, int k) {
    return supported_type(gg_type) && n > 0 && (n % kTileM) == 0 && k > 0 && (k % kTileK) == 0;
}

constexpr size_t packed_bytes(int gg_type, int n, int k) {
    return shape_valid(gg_type, n, k)
               ? (size_t) (n / kTileM) * (size_t) (k / kTileK) * tile_bytes(gg_type)
               : 0u;
}

// Parse MAYA_DS4_IQ4XS_IMMA / DS4_IQ4XS_IMMA value:
//   0 (default): off
//   1: auto shape-gated (IQ4_XS dense matrices with k >= 1024, k % 256 == 0, n % 16 == 0)
//   2: all valid tile-aligned IQ4_XS dense shapes (k >= 256, k % 256 == 0, n % 16 == 0)
inline int parse_mode(const char* env) {
    if (env == nullptr || env[0] == '\0') return 0;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env) return 0;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || v <= 0) return 0;
    return v >= 2 ? 2 : 1;
}

// Resolve effective mode from primary env (MAYA_DS4_IQ4XS_IMMA), alias (DS4_IQ4XS_IMMA),
// and optional test override (override_mode >= 0 takes precedence).
inline int resolve_mode(const char* primary, const char* alias, int override_mode = -1) {
    if (override_mode >= 0) return override_mode >= 2 ? 2 : (override_mode == 1 ? 1 : 0);
    return parse_mode(primary != nullptr ? primary : alias);
}

// Pure-C++ eligibility gate for repacking a dense IQ4_XS matrix on a target device.
constexpr bool shape_eligible(int mode, int gg_type, int n, int k, bool dev_ok) {
    return mode > 0 && dev_ok && shape_valid(gg_type, n, k) && (mode >= 2 || k >= kAutoMinK);
}

// Row-range slice alignment check for gg::view(m, c0, nc) on a 16-row tiled matrix.
constexpr bool view_aligned(int c0, int nc, int total_n) {
    return total_n > 0 && c0 >= 0 && nc > 0 && c0 + nc <= total_n && (c0 % kTileM) == 0 && (nc % kTileM) == 0;
}

struct LaunchPlan {
    bool split_k = false;   // false: 1 warp/tile (64 rows/CTA); true: 4 warps split-K/tile (16 rows/CTA)
    int ng = 1;             // 8-column output tiles per CTA: 1 (ncol 1..8) or 2 (ncol 9..16)
    unsigned grid_x = 0;
    unsigned grid_y = 0;
};

// Pure-C++ CTA grid and split-K selector shared with imma4::mv.
constexpr LaunchPlan plan_mv_launch(int nj, int max_n, int min_k, int max_c) {
    if (nj <= 0 || nj > kMaxMvJobs || max_n <= 0 || (max_n % kTileM) != 0 || min_k <= 0 || (min_k % kTileK) != 0 ||
        max_c < 1 || max_c > kMaxMvCols)
        return {};
    const bool use_split_k = ((long long) (max_n / 64) * nj < kSplitKMaxTiles) && (min_k >= kSplitKMinK);
    const int ng = max_c <= 8 ? 1 : 2;
    const unsigned grid_x = use_split_k ? (unsigned) (max_n / kTileM) : (unsigned) ((max_n + 63) / 64);
    return {use_split_k, ng, grid_x, (unsigned) nj};
}

// Host-side in-place-size repacker: standard GGUF IQ4_XS [n][k/256] blocks -> [n/16][k/256] IMMA tiles.
// Each 16-row x 256-col tile (2176 B = 16 * 136 B) stores:
//   - hdr[8][16 B]    (128 B): interleaved (row g, row g+8) raw 8-byte IQ4_XS headers packed into 16 B pairs
//   - qs[4][32][16 B] (2048 B): 4 sub-block pairs (ib = 2*pr, 2*pr+1) x 32 lanes x 16 B {qa0, qb0, qa1, qb1}
// Requires src != dst, shape_valid(kIq4XsType, n, k), and src/dst buffers of packed_bytes(kIq4XsType, n, k) bytes.
inline bool repack_iq4xs_host(const uint8_t* src, int n, int k, uint8_t* dst) {
    if (src == nullptr || dst == nullptr || src == dst || !shape_valid(kIq4XsType, n, k)) return false;
    const int ntm = n / kTileM;
    const int nkb = k / kTileK;
    const size_t row_bytes = (size_t) nkb * kIq4XsBlockBytes;
    for (int tm = 0; tm < ntm; ++tm) {
        for (int sb = 0; sb < nkb; ++sb) {
            uint8_t* tp = dst + ((size_t) tm * (size_t) nkb + (size_t) sb) * kIq4XsTileBytes;
            // Interleaved 8 B headers packed into 16 B (ra, rb) pairs for single uint4 loads
            for (int g = 0; g < 8; ++g) {
                const uint8_t* ba = src + (size_t) (tm * kTileM + g) * row_bytes + (size_t) sb * kIq4XsBlockBytes;
                const uint8_t* bb = src + (size_t) (tm * kTileM + g + 8) * row_bytes + (size_t) sb * kIq4XsBlockBytes;
                std::memcpy(tp + (size_t) g * 16u, ba, 8u);
                std::memcpy(tp + (size_t) g * 16u + 8u, bb, 8u);
            }
            // Packed qs: 4 pairs x 32 lanes x 16 B {ra_sub0, rb_sub0, ra_sub1, rb_sub1}
            uint8_t* qbase = tp + 128u;
            for (int pr = 0; pr < 4; ++pr) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    const uint8_t* qa0 = src + (size_t) (tm * kTileM + g) * row_bytes +
                                         (size_t) sb * kIq4XsBlockBytes + 8u + 16u * (size_t) (2 * pr);
                    const uint8_t* qb0 = src + (size_t) (tm * kTileM + g + 8) * row_bytes +
                                         (size_t) sb * kIq4XsBlockBytes + 8u + 16u * (size_t) (2 * pr);
                    const uint8_t* qa1 = qa0 + 16u;
                    const uint8_t* qb1 = qb0 + 16u;
                    uint8_t* out = qbase + (size_t) pr * 512u + (size_t) lane * 16u;
                    std::memcpy(out + 0u, qa0 + 4 * t, 4u);
                    std::memcpy(out + 4u, qb0 + 4 * t, 4u);
                    std::memcpy(out + 8u, qa1 + 4 * t, 4u);
                    std::memcpy(out + 12u, qb1 + 4 * t, 4u);
                }
            }
        }
    }
    return true;
}

inline bool repack_host(int gg_type, const uint8_t* src, int n, int k, uint8_t* dst) {
    return supported_type(gg_type) && repack_iq4xs_host(src, n, k, dst);
}

}  // namespace maya::ds4::gguf::imma4
