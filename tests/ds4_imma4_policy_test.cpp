// tests/ds4_imma4_policy_test.cpp - CPU-only unit tests for IQ4_XS IMMA (MAYA_DS4_IQ4XS_IMMA)
// env parsing, shape eligibility, view alignment, split-K launch planning, host tile repacking,
// and exact lane-level m16n8k32 operand/dot-product equivalence against raw GGUF IQ4_XS blocks.
#include "ds4_imma4_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr)                                                                                 \
    do {                                                                                            \
        if (!(expr)) {                                                                              \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

namespace imma4 = maya::ds4::gguf::imma4;

namespace {

uint32_t g_rng = 0x9e3779b9u;

uint32_t next_u32() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

// Mirror of CUDA __byte_perm(a, b, sel) for exact LUT verification
uint32_t sim_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t src[8];
    for (int i = 0; i < 4; ++i) {
        src[i] = (uint8_t) ((a >> (8 * i)) & 0xffu);
        src[4 + i] = (uint8_t) ((b >> (8 * i)) & 0xffu);
    }
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned idx = (sel >> (4 * i)) & 7u;
        out |= (uint32_t) src[idx] << (8 * i);
    }
    return out;
}

void sim_iq4_tab16(uint32_t q4, uint32_t& out_lo, uint32_t& out_hi) {
    constexpr uint32_t kLut0 = 0xbfad9881u;
    constexpr uint32_t kLut1 = 0xf6eaddcfu;
    constexpr uint32_t kLut2 = 0x26190d01u;
    constexpr uint32_t kLut3 = 0x71594535u;
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = (uint32_t) (16 * i);
        const uint32_t lo = sim_byte_perm(kLut0, kLut1, q4 >> sh);
        const uint32_t hi = sim_byte_perm(kLut2, kLut3, q4 >> sh);
        tmp[i] = sim_byte_perm(lo, hi, sel >> sh);
    }
    out_lo = sim_byte_perm(tmp[0], tmp[1], 0x6420u);
    out_hi = sim_byte_perm(tmp[0], tmp[1], 0x7531u);
}

// Convert IEEE-754 binary16 (normal/zero) to float for CPU-only simulation
float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t exp = (uint32_t) ((h >> 10) & 0x1fu);
    const uint32_t mant = (uint32_t) (h & 0x3ffu);
    if (exp == 0u) return sign != 0u ? -0.0f : 0.0f;
    const uint32_t bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

uint16_t make_small_fp16(uint32_t r) {
    // Sign random, exponent in [11, 14] (2^-4 .. 2^-1), random 10-bit mantissa -> well-scaled finite normal
    const uint16_t sign = (uint16_t) ((r & 1u) << 15);
    const uint16_t exp = (uint16_t) ((11u + ((r >> 1) & 3u)) << 10);
    const uint16_t mant = (uint16_t) ((r >> 3) & 0x3ffu);
    return (uint16_t) (sign | exp | mant);
}

uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

void test_env_parsing() {
    // Default / off / malformed inputs
    CHECK(imma4::parse_mode(nullptr) == 0);
    CHECK(imma4::parse_mode("") == 0);
    CHECK(imma4::parse_mode("0") == 0);
    CHECK(imma4::parse_mode(" 0 ") == 0);
    CHECK(imma4::parse_mode("-1") == 0);
    CHECK(imma4::parse_mode("-100") == 0);
    CHECK(imma4::parse_mode("off") == 0);
    CHECK(imma4::parse_mode("false") == 0);
    CHECK(imma4::parse_mode("no") == 0);
    CHECK(imma4::parse_mode("abc") == 0);
    CHECK(imma4::parse_mode("1abc") == 0);
    CHECK(imma4::parse_mode("2x") == 0);

    // Valid opt-in modes
    CHECK(imma4::parse_mode("1") == 1);
    CHECK(imma4::parse_mode(" 1 ") == 1);
    CHECK(imma4::parse_mode("\t1\n") == 1);
    CHECK(imma4::parse_mode("2") == 2);
    CHECK(imma4::parse_mode(" 2 ") == 2);
    CHECK(imma4::parse_mode("3") == 2);
    CHECK(imma4::parse_mode("99") == 2);

    // Primary / alias / override precedence
    CHECK(imma4::resolve_mode(nullptr, nullptr, -1) == 0);
    CHECK(imma4::resolve_mode("0", "1", -1) == 0);
    CHECK(imma4::resolve_mode("1", "0", -1) == 1);
    CHECK(imma4::resolve_mode("2", "1", -1) == 2);
    CHECK(imma4::resolve_mode(nullptr, "1", -1) == 1);
    CHECK(imma4::resolve_mode(nullptr, "2", -1) == 2);
    CHECK(imma4::resolve_mode("1", "2", 0) == 0);
    CHECK(imma4::resolve_mode("0", "0", 1) == 1);
    CHECK(imma4::resolve_mode("0", "0", 2) == 2);
    CHECK(imma4::resolve_mode("0", "0", 7) == 2);
}

void test_type_shape_and_eligibility() {
    constexpr int kQ8_0 = 8;
    constexpr int kQ4_K = 12;
    constexpr int kQ5_K = 13;
    constexpr int kIQ4_XS = imma4::kIq4XsType;

    // Only IQ4_XS is supported
    CHECK(imma4::supported_type(kIQ4_XS));
    CHECK(!imma4::supported_type(kQ4_K));
    CHECK(!imma4::supported_type(kQ5_K));
    CHECK(!imma4::supported_type(kQ8_0));
    CHECK(!imma4::supported_type(0));
    CHECK(!imma4::supported_type(-1));

    CHECK(imma4::tile_bytes(kIQ4_XS) == 16u * 136u);
    CHECK(imma4::tile_bytes(kQ4_K) == 0u);

    // Shape validity and zero-overhead packed size
    CHECK(imma4::shape_valid(kIQ4_XS, 16, 256));
    CHECK(imma4::shape_valid(kIQ4_XS, 32768, 1280));
    CHECK(imma4::shape_valid(kIQ4_XS, 5120, 8192));
    CHECK(!imma4::shape_valid(kQ4_K, 5120, 8192));
    CHECK(!imma4::shape_valid(kIQ4_XS, 0, 1024));
    CHECK(!imma4::shape_valid(kIQ4_XS, -16, 1024));
    CHECK(!imma4::shape_valid(kIQ4_XS, 24, 1024));
    CHECK(!imma4::shape_valid(kIQ4_XS, 16, 0));
    CHECK(!imma4::shape_valid(kIQ4_XS, 16, -256));
    CHECK(!imma4::shape_valid(kIQ4_XS, 16, 128));
    CHECK(!imma4::shape_valid(kIQ4_XS, 16, 384));

    CHECK(imma4::packed_bytes(kIQ4_XS, 5120, 4096) == (size_t) 5120u * (4096u / 256u) * 136u);
    CHECK(imma4::packed_bytes(kIQ4_XS, 24, 4096) == 0u);
    CHECK(imma4::packed_bytes(kQ4_K, 5120, 4096) == 0u);

    // Eligibility: default off & non-sm80 fallback
    CHECK(!imma4::shape_eligible(0, kIQ4_XS, 5120, 4096, true));
    CHECK(!imma4::shape_eligible(1, kIQ4_XS, 5120, 4096, false));
    CHECK(!imma4::shape_eligible(2, kIQ4_XS, 5120, 4096, false));
    CHECK(!imma4::shape_eligible(2, kQ4_K, 5120, 4096, true));

    // Mode 1: auto shape-gated (k >= 1024)
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 32768, 1280, true));
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 16384, 1280, true));
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 5120, 8192, true));
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 5120, 4096, true));
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 1024, 4096, true));
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 2304, 5120, true));
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 129280, 5120, true));
    CHECK(imma4::shape_eligible(1, kIQ4_XS, 16, 1024, true));
    CHECK(!imma4::shape_eligible(1, kIQ4_XS, 512, 768, true));
    CHECK(!imma4::shape_eligible(1, kIQ4_XS, 512, 512, true));
    CHECK(!imma4::shape_eligible(1, kIQ4_XS, 256, 256, true));

    // Mode 2: all valid tile-aligned shapes (including k < 1024)
    CHECK(imma4::shape_eligible(2, kIQ4_XS, 512, 768, true));
    CHECK(imma4::shape_eligible(2, kIQ4_XS, 512, 512, true));
    CHECK(imma4::shape_eligible(2, kIQ4_XS, 16, 256, true));
    CHECK(!imma4::shape_eligible(2, kIQ4_XS, 16, 128, true));
}

void test_view_and_launch_plan() {
    // View alignment
    CHECK(imma4::view_aligned(0, 5120, 5120));
    CHECK(imma4::view_aligned(0, 128, 5120));
    CHECK(imma4::view_aligned(128, 128, 5120));
    CHECK(imma4::view_aligned(4992, 128, 5120));
    CHECK(imma4::view_aligned(16, 32, 64));
    CHECK(!imma4::view_aligned(8, 32, 64));
    CHECK(!imma4::view_aligned(16, 24, 64));
    CHECK(!imma4::view_aligned(-16, 16, 64));
    CHECK(!imma4::view_aligned(48, 32, 64));
    CHECK(!imma4::view_aligned(0, 0, 64));
    CHECK(!imma4::view_aligned(0, 16, 0));

    // Invalid launch plans
    CHECK(imma4::plan_mv_launch(0, 5120, 1280, 1).grid_x == 0u);
    CHECK(imma4::plan_mv_launch(17, 5120, 1280, 1).grid_x == 0u);
    CHECK(imma4::plan_mv_launch(1, 24, 1280, 1).grid_x == 0u);
    CHECK(imma4::plan_mv_launch(1, 5120, 128, 1).grid_x == 0u);
    CHECK(imma4::plan_mv_launch(1, 5120, 1280, 0).grid_x == 0u);
    CHECK(imma4::plan_mv_launch(1, 5120, 1280, 17).grid_x == 0u);

    // Large-N (wq_b 32768x1280 and TP2 16384x1280): SPLIT_K=1, 64 rows/CTA
    {
        const auto p1 = imma4::plan_mv_launch(1, 32768, 1280, 1);
        CHECK(!p1.split_k && p1.ng == 1 && p1.grid_x == 512u && p1.grid_y == 1u);
        const auto p8 = imma4::plan_mv_launch(1, 32768, 1280, 8);
        CHECK(!p8.split_k && p8.ng == 1 && p8.grid_x == 512u && p8.grid_y == 1u);
        const auto p9 = imma4::plan_mv_launch(1, 32768, 1280, 9);
        CHECK(!p9.split_k && p9.ng == 2 && p9.grid_x == 512u && p9.grid_y == 1u);
        const auto p16 = imma4::plan_mv_launch(1, 16384, 1280, 16);
        CHECK(!p16.split_k && p16.ng == 2 && p16.grid_x == 256u && p16.grid_y == 1u);
    }

    // Medium-N / long-K (wo_b 5120x4096, wo_a 4x 1024x4096): SPLIT_K=4, 16 rows/CTA
    {
        const auto p = imma4::plan_mv_launch(1, 5120, 4096, 4);
        CHECK(p.split_k && p.ng == 1 && p.grid_x == 320u && p.grid_y == 1u);
        const auto p4 = imma4::plan_mv_launch(4, 1024, 4096, 12);
        CHECK(p4.split_k && p4.ng == 2 && p4.grid_x == 64u && p4.grid_y == 4u);
        // 8 jobs of 1024 rows -> (1024/64)*8 == 128 -> not split-K
        const auto p8 = imma4::plan_mv_launch(8, 1024, 4096, 4);
        CHECK(!p8.split_k && p8.ng == 1 && p8.grid_x == 16u && p8.grid_y == 8u);
    }

    // Short-K (k < 1024) never enables split-K
    {
        const auto p = imma4::plan_mv_launch(1, 256, 512, 4);
        CHECK(!p.split_k && p.ng == 1 && p.grid_x == 4u && p.grid_y == 1u);
    }
}

void test_lut_packing() {
    // Verify packed 32-bit LUT constants decode all 16 nibble values identically to kIq4NlValues[16]
    for (uint32_t hi = 0; hi < 16u; ++hi) {
        for (uint32_t lo = 0; lo < 16u; ++lo) {
            const uint32_t b0 = lo | (hi << 4);
            const uint32_t b1 = ((lo + 3u) & 15u) | (((hi + 5u) & 15u) << 4);
            const uint32_t b2 = ((lo + 7u) & 15u) | (((hi + 9u) & 15u) << 4);
            const uint32_t b3 = ((lo + 11u) & 15u) | (((hi + 13u) & 15u) << 4);
            const uint32_t q4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t vlo = 0, vhi = 0;
            sim_iq4_tab16(q4, vlo, vhi);
            const uint8_t bytes[4] = {(uint8_t) b0, (uint8_t) b1, (uint8_t) b2, (uint8_t) b3};
            for (int j = 0; j < 4; ++j) {
                const int8_t got_lo = (int8_t) ((vlo >> (8 * j)) & 0xffu);
                const int8_t got_hi = (int8_t) ((vhi >> (8 * j)) & 0xffu);
                CHECK(got_lo == imma4::kIq4NlValues[bytes[j] & 15u]);
                CHECK(got_hi == imma4::kIq4NlValues[bytes[j] >> 4]);
            }
        }
    }
}

void test_repack_roundtrip_view_and_imma_sim() {
    // Error handling
    uint8_t dummy[16] = {};
    CHECK(!imma4::repack_host(imma4::kIq4XsType, nullptr, 16, 256, dummy));
    CHECK(!imma4::repack_host(imma4::kIq4XsType, dummy, 16, 256, nullptr));
    CHECK(!imma4::repack_host(imma4::kIq4XsType, dummy, 16, 256, dummy));
    CHECK(!imma4::repack_host(12, dummy, 16, 256, dummy + 1));
    CHECK(!imma4::repack_host(imma4::kIq4XsType, dummy, 24, 256, dummy + 1));
    CHECK(!imma4::repack_host(imma4::kIq4XsType, dummy, 16, 128, dummy + 1));

    const int shapes[][2] = {{16, 256}, {32, 512}, {48, 1024}, {64, 1280}};
    for (const auto& sh : shapes) {
        const int n = sh[0];
        const int k = sh[1];
        const int nkb = k / imma4::kTileK;
        const int nsb = k / 32;
        const size_t row_bytes = (size_t) nkb * imma4::kIq4XsBlockBytes;
        const size_t total_bytes = imma4::packed_bytes(imma4::kIq4XsType, n, k);
        CHECK(total_bytes == (size_t) n * row_bytes);

        std::vector<uint8_t> raw(total_bytes), packed(total_bytes);
        for (int r = 0; r < n; ++r) {
            for (int sb = 0; sb < nkb; ++sb) {
                uint8_t* blk = raw.data() + (size_t) r * row_bytes + (size_t) sb * imma4::kIq4XsBlockBytes;
                const uint16_t d = make_small_fp16(next_u32());
                std::memcpy(blk, &d, 2u);
                for (size_t b = 2u; b < imma4::kIq4XsBlockBytes; ++b) blk[b] = (uint8_t) (next_u32() >> 24);
            }
        }
        CHECK(imma4::repack_host(imma4::kIq4XsType, raw.data(), n, k, packed.data()));

        // 1. Exact inverse unpack: verify every tile header and nibble byte reconstructs raw bit-for-bit
        std::vector<uint8_t> unpacked(total_bytes, 0u);
        for (int tm = 0; tm < n / imma4::kTileM; ++tm) {
            for (int sb = 0; sb < nkb; ++sb) {
                const uint8_t* tp = packed.data() + ((size_t) tm * (size_t) nkb + (size_t) sb) * imma4::kIq4XsTileBytes;
                for (int g = 0; g < 8; ++g) {
                    uint8_t* ba = unpacked.data() + (size_t) (tm * 16 + g) * row_bytes + (size_t) sb * 136u;
                    uint8_t* bb = unpacked.data() + (size_t) (tm * 16 + g + 8) * row_bytes + (size_t) sb * 136u;
                    std::memcpy(ba, tp + (size_t) g * 16u, 8u);
                    std::memcpy(bb, tp + (size_t) g * 16u + 8u, 8u);
                }
                const uint8_t* qbase = tp + 128u;
                for (int pr = 0; pr < 4; ++pr) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int t = lane & 3;
                        const uint8_t* in = qbase + (size_t) pr * 512u + (size_t) lane * 16u;
                        uint8_t* qa0 = unpacked.data() + (size_t) (tm * 16 + g) * row_bytes + (size_t) sb * 136u + 8u +
                                       16u * (size_t) (2 * pr);
                        uint8_t* qb0 = unpacked.data() + (size_t) (tm * 16 + g + 8) * row_bytes + (size_t) sb * 136u +
                                       8u + 16u * (size_t) (2 * pr);
                        std::memcpy(qa0 + 4 * t, in + 0u, 4u);
                        std::memcpy(qb0 + 4 * t, in + 4u, 4u);
                        std::memcpy(qa0 + 16u + 4 * t, in + 8u, 4u);
                        std::memcpy(qb0 + 16u + 4 * t, in + 12u, 4u);
                    }
                }
            }
        }
        CHECK(std::memcmp(raw.data(), unpacked.data(), total_bytes) == 0);

        // 2. Aligned view slice check: packed + c0 * row_bytes matches repacking rows [c0, c0 + nc) directly
        if (n >= 32) {
            const int c0 = 16;
            const int nc = n - 16;
            CHECK(imma4::view_aligned(c0, nc, n));
            std::vector<uint8_t> slice_packed((size_t) nc * row_bytes);
            CHECK(imma4::repack_host(imma4::kIq4XsType, raw.data() + (size_t) c0 * row_bytes, nc, k,
                                     slice_packed.data()));
            CHECK(std::memcmp(packed.data() + (size_t) c0 * row_bytes, slice_packed.data(), slice_packed.size()) == 0);
        }

        // 3. Simulate m16n8k32 kernel on packed tiles vs direct scalar IQ4_XS reference on raw blocks
        const int ncol = 13;   // exercises both G=0 (cols 0..7) and partial G=1 (cols 8..12)
        std::vector<int8_t> xq((size_t) ncol * (size_t) k);
        std::vector<float> xd((size_t) ncol * (size_t) nsb);
        for (int8_t& v : xq) v = (int8_t) ((int) (next_u32() % 255u) - 127);
        for (float& v : xd) v = ((float) (int) (next_u32() % 201u) - 100.0f) * 1e-3f;

        // Direct reference over raw GGUF blocks in exact sub-block order (sb=0..nkb-1, ib=0..7)
        std::vector<float> y_ref((size_t) ncol * (size_t) n, 0.0f);
        std::vector<int> ref_dots((size_t) ncol * (size_t) n * (size_t) nsb, 0);
        for (int r = 0; r < n; ++r) {
            for (int sb = 0; sb < nkb; ++sb) {
                const uint8_t* blk = raw.data() + (size_t) r * row_bytes + (size_t) sb * 136u;
                uint16_t dh = 0, sh = 0;
                uint32_t sl = 0;
                std::memcpy(&dh, blk + 0u, 2u);
                std::memcpy(&sh, blk + 2u, 2u);
                std::memcpy(&sl, blk + 4u, 4u);
                const float d = fp16_to_f32(dh);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = (int) (((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
                    const float f = d * (float) ls;
                    const uint8_t* qs = blk + 8u + 16u * (size_t) ib;
                    int8_t wv[32];
                    for (int j = 0; j < 16; ++j) {
                        wv[j] = imma4::kIq4NlValues[qs[j] & 15u];
                        wv[16 + j] = imma4::kIq4NlValues[qs[j] >> 4];
                    }
                    const int kb = sb * 8 + ib;
                    for (int c = 0; c < ncol; ++c) {
                        int dot = 0;
                        const int8_t* xp = xq.data() + (size_t) c * (size_t) k + (size_t) kb * 32u;
                        for (int j = 0; j < 32; ++j) dot += (int) wv[j] * (int) xp[j];
                        ref_dots[((size_t) c * (size_t) n + (size_t) r) * (size_t) nsb + (size_t) kb] = dot;
                        y_ref[(size_t) c * (size_t) n + (size_t) r] =
                            std::fmaf(f * xd[(size_t) c * (size_t) nsb + (size_t) kb], (float) dot,
                                      y_ref[(size_t) c * (size_t) n + (size_t) r]);
                    }
                }
            }
        }

        // Simulated warp-level m16n8k32 execution reading packed tiles for SPLIT_K=1 and SPLIT_K=4
        for (int split_k : {1, 4}) {
            std::vector<float> y_sim((size_t) ncol * (size_t) n, 0.0f);
            constexpr int kNG = 2;
            for (int tm = 0; tm < n / imma4::kTileM; ++tm) {
                const uint8_t* tile_base = packed.data() + (size_t) tm * (size_t) nkb * imma4::kIq4XsTileBytes;
                float red[4][16][8 * kNG] = {};
                for (int warp = 0; warp < split_k; ++warp) {
                    float acc[32][kNG][4] = {};
                    for (int sb = warp; sb < nkb; sb += split_k) {
                        const uint8_t* tp = tile_base + (size_t) sb * imma4::kIq4XsTileBytes;
                        const uint8_t* qbase = tp + 128u;
                        for (int pr = 0; pr < 4; ++pr) {
                            for (int half = 0; half < 2; ++half) {
                                const int ib = 2 * pr + half;
                                const int kb = sb * 8 + ib;
                                // Each of 32 lanes decodes its (a0, a1, a2, a3) from qw
                                int8_t A[16][32] = {};
                                float fa_row[16] = {};
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int g = lane >> 2;
                                    const int t = lane & 3;
                                    const uint8_t* hp = tp + (size_t) g * 16u;
                                    const uint32_t hx = read_u32_le(hp + 0u);
                                    const uint32_t hy = read_u32_le(hp + 4u);
                                    const uint32_t hz = read_u32_le(hp + 8u);
                                    const uint32_t hw = read_u32_le(hp + 12u);
                                    const float da = fp16_to_f32((uint16_t) (hx & 0xffffu));
                                    const uint32_t sha = hx >> 16;
                                    const float db = fp16_to_f32((uint16_t) (hz & 0xffffu));
                                    const uint32_t shb = hz >> 16;
                                    const int lsa = (int) (((hy >> (4 * ib)) & 15u) | (((sha >> (2 * ib)) & 3u) << 4)) - 32;
                                    const int lsb = (int) (((hw >> (4 * ib)) & 15u) | (((shb >> (2 * ib)) & 3u) << 4)) - 32;
                                    fa_row[g] = da * (float) lsa;
                                    fa_row[g + 8] = db * (float) lsb;

                                    const uint8_t* qp = qbase + (size_t) pr * 512u + (size_t) lane * 16u;
                                    const uint32_t qra = read_u32_le(qp + (half == 0 ? 0u : 8u));
                                    const uint32_t qrb = read_u32_le(qp + (half == 0 ? 4u : 12u));
                                    uint32_t a0 = 0, a2 = 0, a1 = 0, a3 = 0;
                                    sim_iq4_tab16(qra, a0, a2);
                                    sim_iq4_tab16(qrb, a1, a3);
                                    for (int j = 0; j < 4; ++j) {
                                        A[g][4 * t + j] = (int8_t) ((a0 >> (8 * j)) & 0xffu);
                                        A[g + 8][4 * t + j] = (int8_t) ((a1 >> (8 * j)) & 0xffu);
                                        A[g][16 + 4 * t + j] = (int8_t) ((a2 >> (8 * j)) & 0xffu);
                                        A[g + 8][16 + 4 * t + j] = (int8_t) ((a3 >> (8 * j)) & 0xffu);
                                    }
                                }
                                // Execute mma.sync.m16n8k32 for G = 0..kNG-1
                                for (int G = 0; G < kNG; ++G) {
                                    int8_t B[8][32] = {};
                                    for (int lane = 0; lane < 32; ++lane) {
                                        const int g = lane >> 2;
                                        const int t = lane & 3;
                                        const int cb = G * 8 + g;
                                        if (cb < ncol) {
                                            const int8_t* xp =
                                                xq.data() + (size_t) cb * (size_t) k + (size_t) kb * 32u;
                                            for (int j = 0; j < 4; ++j) {
                                                B[g][4 * t + j] = xp[4 * t + j];
                                                B[g][16 + 4 * t + j] = xp[16 + 4 * t + j];
                                            }
                                        }
                                    }
                                    for (int lane = 0; lane < 32; ++lane) {
                                        const int g = lane >> 2;
                                        const int t = lane & 3;
                                        const int col0 = 2 * t;
                                        const int col1 = 2 * t + 1;
                                        int d[4] = {0, 0, 0, 0};
                                        for (int kk = 0; kk < 32; ++kk) {
                                            d[0] += (int) A[g][kk] * (int) B[col0][kk];
                                            d[1] += (int) A[g][kk] * (int) B[col1][kk];
                                            d[2] += (int) A[g + 8][kk] * (int) B[col0][kk];
                                            d[3] += (int) A[g + 8][kk] * (int) B[col1][kk];
                                        }
                                        const int c0 = G * 8 + col0;
                                        const int c1 = G * 8 + col1;
                                        const int ra = tm * 16 + g;
                                        const int rb = tm * 16 + g + 8;
                                        if (c0 < ncol) {
                                            CHECK(d[0] == ref_dots[((size_t) c0 * (size_t) n + (size_t) ra) *
                                                                       (size_t) nsb +
                                                                   (size_t) kb]);
                                            CHECK(d[2] == ref_dots[((size_t) c0 * (size_t) n + (size_t) rb) *
                                                                       (size_t) nsb +
                                                                   (size_t) kb]);
                                        }
                                        if (c1 < ncol) {
                                            CHECK(d[1] == ref_dots[((size_t) c1 * (size_t) n + (size_t) ra) *
                                                                       (size_t) nsb +
                                                                   (size_t) kb]);
                                            CHECK(d[3] == ref_dots[((size_t) c1 * (size_t) n + (size_t) rb) *
                                                                       (size_t) nsb +
                                                                   (size_t) kb]);
                                        }
                                        const float xd0 =
                                            c0 < ncol ? xd[(size_t) c0 * (size_t) nsb + (size_t) kb] : 0.0f;
                                        const float xd1 =
                                            c1 < ncol ? xd[(size_t) c1 * (size_t) nsb + (size_t) kb] : 0.0f;
                                        acc[lane][G][0] = std::fmaf(fa_row[g] * xd0, (float) d[0], acc[lane][G][0]);
                                        acc[lane][G][1] = std::fmaf(fa_row[g] * xd1, (float) d[1], acc[lane][G][1]);
                                        acc[lane][G][2] = std::fmaf(fa_row[g + 8] * xd0, (float) d[2], acc[lane][G][2]);
                                        acc[lane][G][3] = std::fmaf(fa_row[g + 8] * xd1, (float) d[3], acc[lane][G][3]);
                                    }
                                }
                            }
                        }
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2;
                        const int t = lane & 3;
                        for (int G = 0; G < kNG; ++G) {
                            const int c0 = G * 8 + 2 * t;
                            red[warp][g][c0] = acc[lane][G][0];
                            red[warp][g][c0 + 1] = acc[lane][G][1];
                            red[warp][g + 8][c0] = acc[lane][G][2];
                            red[warp][g + 8][c0 + 1] = acc[lane][G][3];
                        }
                    }
                }
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < ncol; ++c) {
                        const float v = split_k == 1
                                            ? red[0][r][c]
                                            : ((red[0][r][c] + red[1][r][c]) + (red[2][r][c] + red[3][r][c]));
                        y_sim[(size_t) c * (size_t) n + (size_t) (tm * 16 + r)] = v;
                    }
                }
            }
            if (split_k == 1) {
                // Exact same accumulation order -> bit-for-bit match
                CHECK(std::memcmp(y_ref.data(), y_sim.data(), y_ref.size() * sizeof(float)) == 0);
            } else {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    const double diff = (double) y_ref[i] - (double) y_sim[i];
                    num += diff * diff;
                    den += (double) y_ref[i] * (double) y_ref[i];
                }
                CHECK(std::sqrt(num / std::fmax(den, 1e-12)) < 1e-5);
            }
        }
    }
}

}  // namespace

int main() {
    test_env_parsing();
    test_type_shape_and_eligibility();
    test_view_and_launch_plan();
    test_lut_packing();
    test_repack_roundtrip_view_and_imma_sim();
    std::printf("ds4_imma4_policy_test: PASS\n");
    return 0;
}
