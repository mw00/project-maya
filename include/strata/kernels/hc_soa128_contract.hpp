// include/strata/kernels/hc_soa128_contract.hpp - Host-side CPU deterministic verifier for
// STRATA_HC_SOA128 in-place 16-byte SoA Q8_0 repacking, dequantization bijection, locked FP32
// sum-of-squares contraction order, and AoS-vs-SoA layout safety invariants.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::kernels::hc_soa128_contract {

constexpr int kN = 2048;
constexpr int kHC = 4;
constexpr int kD = kN * kHC;         // 8192
constexpr int kLR = 256;
constexpr int kQ8B = 34;             // 2-byte FP16 scale + 32 int8 codes
constexpr int kQ8Kc = 1024;          // q8_chunk_cols(2048) in fused_gr.cu
constexpr int kQ8Nkc = kD / kQ8Kc;   // 8
constexpr int kQ8Spb = kQ8Kc / 128;  // 8 super-blocks per warp lane (32 blocks / 4)
constexpr int kNbUp = kLR / 32;      // 8

inline uint16_t read_u16_le(const uint8_t* p) {
    return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) (v >> 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) |
           ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

inline void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) ((v >> 8) & 0xffu);
    p[2] = (uint8_t) ((v >> 16) & 0xffu);
    p[3] = (uint8_t) ((v >> 24) & 0xffu);
}

// IEEE-754 binary16 -> binary32 conversion matching __half2float.
inline float half_to_float(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h >> 15)) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// IEEE-754 round-to-nearest-even FP32 -> BF16 matching bf16_from_f32 in fused_gr.cu.
inline uint16_t bf16_from_f32(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

inline uint32_t f32_bits(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

// Non-contracting FP32 multiply matching PTX __fmul_rn(a, b) cleanly across GCC, Clang, and MSVC.
#if defined(_MSC_VER)
__declspec(noinline) inline float mul_rn_f32(float a, float b) {
    volatile float prod = a * b;
    return prod;
}
__declspec(noinline) inline float add_rn_f32(float a, float b) {
    volatile float sum = a + b;
    return sum;
}
#else
__attribute__((noinline)) inline float mul_rn_f32(float a, float b) {
    volatile float prod = a * b;
    return prod;
}
__attribute__((noinline)) inline float add_rn_f32(float a, float b) {
    volatile float sum = a + b;
    return sum;
}
#endif

// Exact CPU mirror of gr_ssp4_locked in engine/src/kernels/cuda/fused_gr.cu.
inline float ssp4_locked(float rx, float ry, float rz, float rw) {
    return std::fmaf(rw, rw, std::fmaf(rz, rz, std::fmaf(rx, rx, mul_rn_f32(ry, ry))));
}

// Alternate NVVM FMA contraction orders observed across CUDA toolkits / register pressure regimes.
inline float ssp4_alt_xyzw_fma(float rx, float ry, float rz, float rw) {
    return std::fmaf(rw, rw, std::fmaf(rz, rz, std::fmaf(ry, ry, mul_rn_f32(rx, rx))));
}

inline float ssp4_alt_pairwise(float rx, float ry, float rz, float rw) {
    const float xy = std::fmaf(ry, ry, mul_rn_f32(rx, rx));
    const float zw = std::fmaf(rw, rw, mul_rn_f32(rz, rz));
    return add_rn_f32(xy, zw);
}

// Reference AoS Q8_0 dequantization matching gr_dequant_q8_0_kernel.
inline std::vector<uint16_t> dequant_aos_q8_0(const std::vector<uint8_t>& aos, int64_t n_blocks) {
    std::vector<uint16_t> out((size_t) n_blocks * 32u);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* p = aos.data() + (size_t) b * kQ8B;
        const float d = half_to_float(read_u16_le(p));
        for (int lane = 0; lane < 32; ++lane) {
            out[(size_t) b * 32u + (size_t) lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
        }
    }
    return out;
}

// Exact mirror of gr_repack_hc_down_soa128_kernel.
inline std::vector<uint8_t> repack_hc_down_soa128(const std::vector<uint8_t>& src) {
    std::vector<uint8_t> dst(src.size(), 0u);
    uint8_t* dst_d_base = dst.data() + (size_t) kLR * kD;
    for (int row = 0; row < kLR; ++row) {
        for (int kc = 0; kc < kQ8Nkc; ++kc) {
            const uint8_t* srow = src.data() + (size_t) row * (kD / 32) * kQ8B + (size_t) kc * (kQ8Kc / 32) * kQ8B;
            uint8_t* dq4 = dst.data() + (size_t) row * kD + (size_t) kc * kQ8Kc;
            uint8_t* dd = dst_d_base + ((size_t) row * (kD / 32) + (size_t) kc * (kQ8Kc / 32)) * 2u;
            for (int lane = 0; lane < 32; ++lane) {
                const int sub = lane & 7;
                const int bl = lane >> 3;
                uint32_t qv[8];
                for (int s = 0; s < kQ8Spb; ++s) {
                    const uint8_t* blk = srow + (size_t) (4 * s + bl) * kQ8B;
                    qv[s] = read_u32_le(blk + 2 + 4 * sub);
                }
                for (int w = 0; w < 4; ++w) write_u32_le(dq4 + (size_t) lane * 16u + (size_t) w * 4u, qv[w]);
                for (int w = 0; w < 4; ++w) write_u32_le(dq4 + (size_t) (32 + lane) * 16u + (size_t) w * 4u, qv[4 + w]);
                write_u16_le(dd + (size_t) lane * 2u, read_u16_le(srow + (size_t) lane * kQ8B));
            }
        }
    }
    return dst;
}

// Exact mirror of gr_dequant_hc_soa_down_kernel.
inline std::vector<uint16_t> dequant_hc_soa_down(const std::vector<uint8_t>& soa, int64_t nb) {
    std::vector<uint16_t> out((size_t) nb * 32u);
    const uint8_t* d_base = soa.data() + (size_t) kLR * kD;
    for (int64_t b = 0; b < nb; ++b) {
        const int row = (int) (b / (kD / 32));
        const int b_in_row = (int) (b - (int64_t) row * (kD / 32));
        const int kc = b_in_row / (kQ8Kc / 32);
        const int bi = b_in_row - kc * (kQ8Kc / 32);
        const int s = bi >> 2;
        const int bl = bi & 3;
        const float d = half_to_float(read_u16_le(d_base + (size_t) b * 2u));
        for (int lane = 0; lane < 32; ++lane) {
            const int sub = lane >> 2;
            const int l = (bl << 3) | sub;
            const int chunk = s >> 2;
            const int word = s & 3;
            const uint8_t* q4 = soa.data() + (size_t) row * kD + (size_t) kc * kQ8Kc +
                                ((size_t) (chunk * 32 + l) * 16u + (size_t) word * 4u);
            const uint32_t qw = read_u32_le(q4);
            const int8_t qv = (int8_t) ((qw >> (8 * (lane & 3))) & 0xffu);
            out[(size_t) b * 32u + (size_t) lane] = bf16_from_f32(d * (float) qv);
        }
    }
    return out;
}

// Exact mirror of gr_repack_hc_up4_soa128_kernel.
inline std::vector<uint8_t> repack_hc_up4_soa128(const std::vector<uint8_t>& src) {
    std::vector<uint8_t> dst(src.size(), 0u);
    uint8_t* dst_d_base = dst.data() + (size_t) kHC * kN * kLR;
    for (int blk_x = 0; blk_x < kN / 4; ++blk_x) {
        const int d0 = blk_x * 4;
        for (int warp = 0; warp < 4; ++warp) {
            const int b0 = warp * 2;
            const int b1 = b0 + 1;
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int s0 = g >> 2;
                const int s1 = 2 + s0;
                const int dd = g & 3;
                const uint8_t* r0 = src.data() + (size_t) (s0 * kN + d0 + dd) * kNbUp * kQ8B;
                const uint8_t* r1 = src.data() + (size_t) (s1 * kN + d0 + dd) * kNbUp * kQ8B;
                const size_t widx = ((size_t) blk_x * 4u + (size_t) warp) * 32u + (size_t) lane;
                uint8_t* dst_q = dst.data() + widx * 32u;
                for (int bi = 0; bi < 2; ++bi) {
                    const int b = (bi == 0) ? b0 : b1;
                    const uint8_t* blk0 = r0 + (size_t) b * kQ8B;
                    const uint8_t* blk1 = r1 + (size_t) b * kQ8B;
                    const uint32_t a0 = read_u32_le(blk0 + 2 + tig * 4);
                    const uint32_t a1 = read_u32_le(blk1 + 2 + tig * 4);
                    const uint32_t a2 = read_u32_le(blk0 + 18 + tig * 4);
                    const uint32_t a3 = read_u32_le(blk1 + 18 + tig * 4);
                    write_u32_le(dst_q + (size_t) bi * 16u + 0u, a0);
                    write_u32_le(dst_q + (size_t) bi * 16u + 4u, a1);
                    write_u32_le(dst_q + (size_t) bi * 16u + 8u, a2);
                    write_u32_le(dst_q + (size_t) bi * 16u + 12u, a3);
                }
                const int bi_d = (lane >> 4) & 1;
                const int hi_d = (lane >> 3) & 1;
                const int g_d = lane & 7;
                const int sc_d = hi_d * 2 + (g_d >> 2);
                const int dd_d = g_d & 3;
                const uint8_t* rd = src.data() + (size_t) (sc_d * kN + d0 + dd_d) * kNbUp * kQ8B +
                                    (size_t) (b0 + bi_d) * kQ8B;
                write_u16_le(dst_d_base + widx * 2u, read_u16_le(rd));
            }
        }
    }
    return dst;
}

// Exact mirror of gr_dequant_hc_soa_up4_kernel.
inline std::vector<uint16_t> dequant_hc_soa_up4(const std::vector<uint8_t>& soa, int64_t nb) {
    std::vector<uint16_t> out((size_t) nb * 32u);
    const uint8_t* d_base = soa.data() + (size_t) kHC * kN * kLR;
    for (int64_t b = 0; b < nb; ++b) {
        const int row = (int) (b / kNbUp);
        const int bidx = (int) (b - (int64_t) row * kNbUp);
        const int sc = row / kN;
        const int col = row - sc * kN;
        const int blk_x = col >> 2;
        const int dd = col & 3;
        const int kh = bidx >> 1;
        const int bi = bidx & 1;
        const int hi = sc >> 1;
        const int g = ((sc & 1) << 2) | dd;
        const int dlane = (bi << 4) | (hi << 3) | g;
        const size_t dwidx = ((size_t) blk_x * 4u + (size_t) kh) * 32u + (size_t) dlane;
        const float d = half_to_float(read_u16_le(d_base + dwidx * 2u));
        for (int lane = 0; lane < 32; ++lane) {
            const int half_k = lane >> 4;
            const int tig = (lane >> 2) & 3;
            const int qlane = (g << 2) | tig;
            const size_t qwidx = ((size_t) blk_x * 4u + (size_t) kh) * 32u + (size_t) qlane;
            const int word = half_k * 2 + hi;
            const uint32_t qw = read_u32_le(soa.data() + qwidx * 32u + (size_t) bi * 16u + (size_t) word * 4u);
            const int8_t qv = (int8_t) ((qw >> (8 * (lane & 3))) & 0xffu);
            out[(size_t) b * 32u + (size_t) lane] = bf16_from_f32(d * (float) qv);
        }
    }
    return out;
}

}  // namespace strata::kernels::hc_soa128_contract
