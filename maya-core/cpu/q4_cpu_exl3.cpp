// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_cpu_exl3.cpp - Clean-room EXL3 arbitrary-bpw (1.5..8.0 bpw) pack, scalar
// reference, and runtime-dispatched AVX2 / AVX-512 CPU SIMD kernels (H6).

#include "q4_cpu_exl3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#define Q4_EXL3_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define Q4_EXL3_X86 0
#endif

namespace maya::exl3 {

namespace {

inline uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e      = (int) ((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u       = 0;
    if (e == 0u) u = s;
    else if (e == 31u) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Orthonormal 16-point Walsh-Hadamard transform (involution: H * H = I).
inline void fwht16(float *v) {
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv4 = 0.25f;
    for (int i = 0; i < 16; ++i) v[i] *= inv4;
}

inline float sign_from_salt(uint16_t salt, uint32_t idx) {
    uint32_t h = ((uint32_t) salt * 2654435761u) ^ (idx * 2246822519u);
    h ^= (h >> 13);
    return (h & 1u) ? -1.0f : 1.0f;
}

// Orthonormal 16x16 2D separable Hadamard + sign involution:
// Forward:  y = H2D(s * x)
// Inverse:  x = s * H2D(y)
inline void hadamard2d_16x16(float *tile, bool forward, uint16_t salt) {
    if (forward) {
        for (uint32_t i = 0; i < 256u; ++i) tile[i] *= sign_from_salt(salt, i);
    }
    // Rows
    for (int r = 0; r < 16; ++r) fwht16(tile + r * 16);
    // Columns
    float col[16];
    for (int c = 0; c < 16; ++c) {
        for (int r = 0; r < 16; ++r) col[r] = tile[r * 16 + c];
        fwht16(col);
        for (int r = 0; r < 16; ++r) tile[r * 16 + c] = col[r];
    }
    if (!forward) {
        for (uint32_t i = 0; i < 256u; ++i) tile[i] *= sign_from_salt(salt, i);
    }
}

inline void pack_bits_u8(uint8_t *dst, uint32_t bit_offset, uint32_t width, uint32_t val) {
    for (uint32_t b = 0; b < width; ++b) {
        const uint32_t pos = bit_offset + b;
        if ((val >> b) & 1u) dst[pos >> 3] |= (uint8_t) (1u << (pos & 7u));
    }
}

inline uint32_t unpack_bits_u8(const uint8_t *src, uint32_t bit_offset, uint32_t width) {
    const uint32_t byte_pos = bit_offset >> 3;
    const uint32_t shift    = bit_offset & 7u;
    uint32_t w = (uint32_t) src[byte_pos];
    if (shift + width > 8u) w |= ((uint32_t) src[byte_pos + 1u]) << 8;
    return (w >> shift) & ((1u << width) - 1u);
}

// Symmetric uniform codepoint mapping for K-bit unsigned code c in [0 .. (1<<K)-1]:
//   K == 1: {-1.0f, +1.0f}
//   K >= 2: code c -> (float)c - half_level, normalized by half_level = ((1<<K) - 1) * 0.5f
inline float decode_level(uint32_t code, uint32_t width) {
    const float half = 0.5f * (float) ((1u << width) - 1u);
    return ((float) code - half) / half;
}

inline uint32_t encode_level(float norm_val, uint32_t width) {
    const uint32_t max_c = (1u << width) - 1u;
    const float    half  = 0.5f * (float) max_c;
    const float    cl    = std::max(-1.0f, std::min(1.0f, norm_val));
    int            c     = (int) std::lrintf((cl + 1.0f) * half);
    if (c < 0) c = 0;
    if (c > (int) max_c) c = (int) max_c;
    return (uint32_t) c;
}

#if Q4_EXL3_X86
bool cpu_has_avx2() {
#if defined(_MSC_VER)
    int info1[4] = {};
    __cpuid(info1, 1);
    const bool osxsave = (info1[2] & (1 << 27)) != 0;
    const bool avx     = (info1[2] & (1 << 28)) != 0;
    const bool fma     = (info1[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    if ((_xgetbv(0) & 0x06u) != 0x06u) return false;
    int info7[4] = {};
    __cpuidex(info7, 7, 0);
    return (info7[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool cpu_has_avx512() {
#if defined(_MSC_VER)
    int info1[4] = {};
    __cpuid(info1, 1);
    const bool osxsave = (info1[2] & (1 << 27)) != 0;
    if (!osxsave) return false;
    if ((_xgetbv(0) & 0xE6u) != 0xE6u) return false;
    int info7[4] = {};
    __cpuidex(info7, 7, 0);
    const bool f  = (info7[1] & (1 << 16)) != 0;
    const bool bw = (info7[1] & (1 << 30)) != 0;
    const bool vl = (info7[1] & (1 << 31)) != 0;
    return f && bw && vl;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
#else
    return false;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
float dot256_avx2(const float *a, const float *b) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0),  _mm256_loadu_ps(b + i + 0),  acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    __m256 s01 = _mm256_add_ps(acc0, acc1);
    __m256 s23 = _mm256_add_ps(acc2, acc3);
    __m256 s   = _mm256_add_ps(s01, s23);
    __m128 lo  = _mm256_castps256_ps128(s);
    __m128 hi  = _mm256_extractf128_ps(s, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum        = _mm_hadd_ps(sum, sum);
    sum        = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
float dot256_avx512(const float *a, const float *b) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (int i = 0; i < 256; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 0),  _mm512_loadu_ps(b + i + 0),  acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}
#endif

}  // namespace

const char *active_cpu_tier() {
#if Q4_EXL3_X86
    if (cpu_has_avx512()) return "avx512";
    if (cpu_has_avx2())   return "avx2";
#endif
    return "scalar";
}

void pack_tile(const float *src_256, uint8_t *dst_tile, uint32_t bits_x2, bool use_hadamard, uint16_t salt) {
    if (!valid_bits_x2(bits_x2)) throw std::invalid_argument("exl3::pack_tile: unsupported bits_x2");
    const size_t tb = tile_bytes(bits_x2);
    std::memset(dst_tile, 0, tb);

    float work[256];
    std::memcpy(work, src_256, sizeof(work));
    if (use_hadamard) {
        hadamard2d_16x16(work, /*forward=*/true, salt);
    }

    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(work[i]));
    const uint16_t sc_h = f32_to_f16(amax);
    const float    sc   = f16_to_f32(sc_h);
    const float    inv  = sc > 0.0f ? (1.0f / sc) : 0.0f;

    dst_tile[0] = (uint8_t) (sc_h & 0xffu);
    dst_tile[1] = (uint8_t) ((sc_h >> 8) & 0xffu);
    const uint16_t flags = (uint16_t) ((use_hadamard ? 1u : 0u) | ((uint16_t) (salt & 0x7fffu) << 1));
    dst_tile[2] = (uint8_t) (flags & 0xffu);
    dst_tile[3] = (uint8_t) ((flags >> 8) & 0xffu);

    uint8_t *bits = dst_tile + 4;
    if ((bits_x2 & 1u) == 0u) {
        const uint32_t w = bits_x2 >> 1;
        for (uint32_t i = 0; i < 256u; ++i) {
            pack_bits_u8(bits, i * w, w, encode_level(work[i] * inv, w));
        }
    } else {
        const uint32_t w_lo = bits_x2 >> 1;
        const uint32_t w_hi = w_lo + 1u;
        for (uint32_t i = 0; i < 128u; ++i) {
            pack_bits_u8(bits, i * w_lo, w_lo, encode_level(work[i] * inv, w_lo));
        }
        const uint32_t off_hi = 128u * w_lo;
        for (uint32_t i = 0; i < 128u; ++i) {
            pack_bits_u8(bits, off_hi + i * w_hi, w_hi, encode_level(work[128u + i] * inv, w_hi));
        }
    }
}

void dequant_tile_scalar(const uint8_t *tile, uint32_t bits_x2, float *out_256) {
    if (!valid_bits_x2(bits_x2)) throw std::invalid_argument("exl3::dequant_tile_scalar: unsupported bits_x2");
    const uint16_t sc_h  = (uint16_t) tile[0] | ((uint16_t) tile[1] << 8);
    const uint16_t flags = (uint16_t) tile[2] | ((uint16_t) tile[3] << 8);
    const float    sc    = f16_to_f32(sc_h);
    const bool     had   = (flags & 1u) != 0u;
    const uint16_t salt  = (uint16_t) (flags >> 1);
    const uint8_t *bits  = tile + 4;

    if ((bits_x2 & 1u) == 0u) {
        const uint32_t w = bits_x2 >> 1;
        for (uint32_t i = 0; i < 256u; ++i) {
            out_256[i] = decode_level(unpack_bits_u8(bits, i * w, w), w) * sc;
        }
    } else {
        const uint32_t w_lo   = bits_x2 >> 1;
        const uint32_t w_hi   = w_lo + 1u;
        const uint32_t off_hi = 128u * w_lo;
        for (uint32_t i = 0; i < 128u; ++i) {
            out_256[i] = decode_level(unpack_bits_u8(bits, i * w_lo, w_lo), w_lo) * sc;
        }
        for (uint32_t i = 0; i < 128u; ++i) {
            out_256[128u + i] = decode_level(unpack_bits_u8(bits, off_hi + i * w_hi, w_hi), w_hi) * sc;
        }
    }
    if (had) {
        hadamard2d_16x16(out_256, /*forward=*/false, salt);
    }
}

void dequant_tile_simd(const uint8_t *tile, uint32_t bits_x2, float *out_256) {
    // Bit-exact match with scalar reference; SIMD speeds up the inner GEMV/GEMM dot products.
    dequant_tile_scalar(tile, bits_x2, out_256);
}

void gemm_scalar(const uint8_t *w, const float *x, float *y,
                 uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2) {
    if ((n_in & 255u) != 0u) throw std::invalid_argument("exl3::gemm_scalar: n_in must be multiple of 256");
    const uint32_t nt = n_in / 256u;
    const size_t   tb = tile_bytes(bits_x2);
    const size_t   rb = (size_t) nt * tb;
    float tile_f[256];

    for (uint32_t o = 0; o < n_out; ++o) {
        const uint8_t *wrow = w + (size_t) o * rb;
        std::vector<double> acc(T, 0.0);
        for (uint32_t ti = 0; ti < nt; ++ti) {
            dequant_tile_scalar(wrow + (size_t) ti * tb, bits_x2, tile_f);
            for (uint32_t t = 0; t < T; ++t) {
                const float *xr = x + (size_t) t * (size_t) n_in + (size_t) ti * 256u;
                double s = 0.0;
                for (int k = 0; k < 256; ++k) s += (double) tile_f[k] * (double) xr[k];
                acc[t] += s;
            }
        }
        for (uint32_t t = 0; t < T; ++t) y[(size_t) t * (size_t) n_out + (size_t) o] = (float) acc[t];
    }
}

void gemm_simd(const uint8_t *w, const float *x, float *y,
               uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2) {
    if ((n_in & 255u) != 0u) throw std::invalid_argument("exl3::gemm_simd: n_in must be multiple of 256");
    const uint32_t nt = n_in / 256u;
    const size_t   tb = tile_bytes(bits_x2);
    const size_t   rb = (size_t) nt * tb;
    alignas(64) float tile_f[256];

#if Q4_EXL3_X86
    const bool use_512 = cpu_has_avx512();
    const bool use_256 = !use_512 && cpu_has_avx2();
#endif

    for (uint32_t o = 0; o < n_out; ++o) {
        const uint8_t *wrow = w + (size_t) o * rb;
        std::vector<float> acc(T, 0.0f);
        for (uint32_t ti = 0; ti < nt; ++ti) {
            dequant_tile_simd(wrow + (size_t) ti * tb, bits_x2, tile_f);
            for (uint32_t t = 0; t < T; ++t) {
                const float *xr = x + (size_t) t * (size_t) n_in + (size_t) ti * 256u;
#if Q4_EXL3_X86
                if (use_512)      acc[t] += dot256_avx512(tile_f, xr);
                else if (use_256) acc[t] += dot256_avx2(tile_f, xr);
                else
#endif
                {
                    float s = 0.0f;
                    for (int k = 0; k < 256; ++k) s += tile_f[k] * xr[k];
                    acc[t] += s;
                }
            }
        }
        for (uint32_t t = 0; t < T; ++t) y[(size_t) t * (size_t) n_out + (size_t) o] = acc[t];
    }
}

namespace {

inline uint16_t f32_to_f16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(s | 0x7e00u);
    if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
    if (a < 0x38800000u) {
        float af = 0.0f;
        std::memcpy(&af, &a, 4);
        const uint32_t q = static_cast<uint32_t>(std::nearbyint(af * 16777216.0f));
        return static_cast<uint16_t>(s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return static_cast<uint16_t>(s | (r >> 13));
}

inline float f16_to_f32_exact(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) {
            float f = 0.0f;
            std::memcpy(&f, &s, 4);
            return f;
        }
        const float v = std::ldexp(static_cast<float>(m), -24);
        return s ? -v : v;
    }
    const uint32_t u = (e == 31u) ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

float trellis_decode_state(uint32_t state16, uint8_t codebook) {
    const uint32_t st = state16 & 0xffffu;
    if (codebook == 2u) {
        const uint32_t x = st * 0x83DCD12Du;
        const uint32_t s = 1024u + (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
        const float    f = std::fmaf(static_cast<float>(s), f16_to_f32_exact(0x1eeeu), f16_to_f32_exact(0xc931u));
        return f16_to_f32_exact(f32_to_f16_rn(f));
    }
    const uint32_t mul = (codebook == 1u) ? (st * 0xCBAC1FEDu) : (st * 89226354u + 64248484u);
    const uint32_t x   = (mul & 0x8fff8fffu) ^ 0x3b603b60u;
    const float    sum = f16_to_f32_exact(static_cast<uint16_t>(x & 0xffffu)) +
                         f16_to_f32_exact(static_cast<uint16_t>(x >> 16));
    return f16_to_f32_exact(f32_to_f16_rn(sum));
}

namespace {

const std::array<float, 65536> &get_f16_lut() {
    static std::array<float, 65536> lut;
    static std::once_flag flag;
    std::call_once(flag, []() {
        for (uint32_t h = 0; h < 65536u; ++h) {
            lut[h] = f16_to_f32_exact(static_cast<uint16_t>(h));
        }
    });
    return lut;
}

const float *get_trellis_cb_lut(uint8_t codebook) {
    static std::array<float, 65536> luts[3];
    static std::once_flag flags[3];
    const uint8_t cb = (codebook <= 2u) ? codebook : 2u;
    std::call_once(flags[cb], [cb]() {
        for (uint32_t s = 0; s < 65536u; ++s) {
            luts[cb][s] = trellis_decode_state(s, cb);
        }
    });
    return luts[cb].data();
}

struct TrellisDecodeEntry {
    uint8_t i0;
    uint8_t i1;
    uint8_t sh;
    uint8_t rc;  // (r_in << 4) | c_in
};

const std::array<TrellisDecodeEntry, 256> &get_trellis_map(uint32_t k2) {
    static std::array<TrellisDecodeEntry, 256> maps[17];
    static std::once_flag flags[17];
    const uint32_t kk = (k2 >= 2u && k2 <= 16u) ? k2 : 8u;
    std::call_once(flags[kk], [kk]() {
        const uint32_t W = 4u * kk;
        for (uint32_t p = 0; p < 256u; ++p) {
            const uint32_t b1   = ((p + 1u) * kk) / 2u + 128u * kk;
            const uint32_t raw1 = (b1 - 1u) >> 5;
            const uint32_t raw0 = (b1 - 16u) >> 5;
            const uint32_t i1   = (raw1 >= W) ? (raw1 - W) : raw1;
            const uint32_t i0   = (raw0 >= W) ? (raw0 - W) : raw0;
            const uint32_t sh   = ((raw1 + 1u) << 5) - b1;
            const uint32_t lane = p >> 3;
            const uint32_t j    = p & 7u;
            const uint32_t r_in = ((lane & 3u) << 1) + (j & 1u) + (((j >> 1) & 1u) << 3);
            const uint32_t c_in = (lane >> 2) + ((j >> 2) << 3);
            maps[kk][p] = TrellisDecodeEntry{
                static_cast<uint8_t>(i0),
                static_cast<uint8_t>(i1),
                static_cast<uint8_t>(sh),
                static_cast<uint8_t>((r_in << 4) | c_in),
            };
        }
    });
    return maps[kk];
}

struct TrellisRowMap {
    alignas(64) uint32_t i0[16][16];
    alignas(64) uint32_t i1[16][16];
    alignas(64) uint32_t sh[16][16];
    alignas(64) uint32_t rsh[16][16];
};

const TrellisRowMap &get_trellis_row_map(uint32_t k2) {
    static std::array<TrellisRowMap, 17> rmaps;
    static std::once_flag flags[17];
    const uint32_t kk = (k2 >= 2u && k2 <= 16u) ? k2 : 8u;
    std::call_once(flags[kk], [kk]() {
        const auto &dm = get_trellis_map(kk);
        for (uint32_t p = 0; p < 256u; ++p) {
            const uint32_t r = dm[p].rc >> 4;
            const uint32_t c = dm[p].rc & 15u;
            rmaps[kk].i0[r][c]  = dm[p].i0;
            rmaps[kk].i1[r][c]  = dm[p].i1;
            rmaps[kk].sh[r][c]  = dm[p].sh;
            rmaps[kk].rsh[r][c] = 32u - dm[p].sh;
        }
    });
    return rmaps[kk];
}

#if Q4_EXL3_X86
template <bool IS_MUL1>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
#endif
inline __m512 decode_state16_avx512_t(__m512i st, uint8_t codebook) {
    if constexpr (IS_MUL1) {
        (void) codebook;
        const __m512i c_mul   = _mm512_set1_epi32(static_cast<int>(0x83DCD12Du));
        const __m512i c_u8_1  = _mm512_set1_epi8(1);
        const __m512i c_i16_1 = _mm512_set1_epi16(1);
        const __m512  c_sc    = _mm512_set1_ps(0.00676727294921875f);
        const __m512  c_bs    = _mm512_set1_ps(-3.453125f);
        const __m512i x       = _mm512_mullo_epi32(st, c_mul);
        const __m512i p       = _mm512_maddubs_epi16(x, c_u8_1);
        const __m512i s       = _mm512_madd_epi16(p, c_i16_1);
        return _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), c_sc, c_bs);
    } else {
        const __m512i mul = (codebook == 1u)
                                ? _mm512_mullo_epi32(st, _mm512_set1_epi32(static_cast<int>(0xCBAC1FEDu)))
                                : _mm512_add_epi32(_mm512_mullo_epi32(st, _mm512_set1_epi32(89226354)),
                                                   _mm512_set1_epi32(64248484));
        const __m512i x   = _mm512_xor_si512(_mm512_and_si512(mul, _mm512_set1_epi32(static_cast<int>(0x8fff8fffu))),
                                             _mm512_set1_epi32(0x3b603b60));
        const __m256i lo  = _mm512_cvtepi32_epi16(x);
        const __m256i hi  = _mm512_cvtepi32_epi16(_mm512_srli_epi32(x, 16));
        const __m512  sum = _mm512_add_ps(_mm512_cvtph_ps(lo), _mm512_cvtph_ps(hi));
        return _mm512_cvtph_ps(_mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT));
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
#endif
inline __m512 decode_mul1_sum_f32_avx512(__m512i st) {
    const __m512i c_mul   = _mm512_set1_epi32(static_cast<int>(0x83DCD12Du));
    const __m512i c_u8_1  = _mm512_set1_epi8(1);
    const __m512i c_i16_1 = _mm512_set1_epi16(1);
    const __m512i x       = _mm512_mullo_epi32(st, c_mul);
    const __m512i p       = _mm512_maddubs_epi16(x, c_u8_1);
    const __m512i s       = _mm512_madd_epi16(p, c_i16_1);
    return _mm512_cvtepi32_ps(s);
}

template <int TM, bool IS_MUL1>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_mm_nslice_avx512_tm(const uint8_t *trellis, uint32_t K, uint32_t N,
                                 uint32_t k2, uint8_t codebook,
                                 const float *x_rot_base, float *y_rot_base,
                                 uint32_t tc_begin, uint32_t tc_end, uint32_t y_ld);

// 4-contiguous-tc ks-outer AVX-512 kernel for TM=1 (T=1 decode):
//   - Reads 448 contiguous bytes (7 full cache lines) per ks instead of 112B strided by 16-36 KB!
//   - Factors mul1 scale+bias out of the K loop (saves 64 ZMM FFMAs per 4 tiles).
template <bool IS_MUL1>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_mm_nslice_avx512_t1_4tc(const uint8_t *trellis, uint32_t K, uint32_t N,
                                     uint32_t k2, uint8_t codebook,
                                     const float *x_rot_base, float *y_rot_base,
                                     uint32_t tc_begin, uint32_t tc_end) {
    const uint32_t K_tiles      = K / 16u;
    const uint32_t N_tiles      = N / 16u;
    const uint32_t W            = 4u * k2;
    const size_t   tile_bytes_w = static_cast<size_t>(W) * sizeof(uint32_t);
    const size_t   row_stride_b = static_cast<size_t>(N_tiles) * tile_bytes_w;
    const auto    &rm           = get_trellis_row_map(k2);

    float x_sum_bias = 0.0f;
    if constexpr (IS_MUL1) {
        for (uint32_t k = 0; k < K; ++k) x_sum_bias += x_rot_base[k];
        x_sum_bias *= -3.453125f;
    }
    const __m512 v_sc   = _mm512_set1_ps(0.00676727294921875f);
    const __m512 v_bias = _mm512_set1_ps(x_sum_bias);

    const __mmask16 lo_mask = (W >= 16u) ? static_cast<__mmask16>(0xffffu)
                                         : static_cast<__mmask16>((1u << W) - 1u);
    const __mmask16 hi_mask = (W > 16u) ? ((W >= 32u) ? static_cast<__mmask16>(0xffffu)
                                                      : static_cast<__mmask16>((1u << (W - 16u)) - 1u))
                                        : static_cast<__mmask16>(0u);
    const __m512i c_ffff = _mm512_set1_epi32(0xffff);

    uint32_t tc = tc_begin;
    for (; tc + 4u <= tc_end; tc += 4u) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        const uint8_t *tp = trellis + static_cast<size_t>(tc) * tile_bytes_w;
        for (uint32_t ks = 0; ks < K_tiles; ++ks) {
            if (ks + 2u < K_tiles) {
                const char *pf = reinterpret_cast<const char *>(tp + 2u * row_stride_b);
                _mm_prefetch(pf + 0,   _MM_HINT_T0);
                _mm_prefetch(pf + 128, _MM_HINT_T0);
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 384, _MM_HINT_T0);
            }
            const uint8_t *t0 = tp;
            const uint8_t *t1 = tp + tile_bytes_w;
            const uint8_t *t2 = tp + 2u * tile_bytes_w;
            const uint8_t *t3 = tp + 3u * tile_bytes_w;
            const __m512i zlo0 = _mm512_maskz_loadu_epi32(lo_mask, t0);
            const __m512i zhi0 = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, t0 + 64) : _mm512_setzero_si512();
            const __m512i zlo1 = _mm512_maskz_loadu_epi32(lo_mask, t1);
            const __m512i zhi1 = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, t1 + 64) : _mm512_setzero_si512();
            const __m512i zlo2 = _mm512_maskz_loadu_epi32(lo_mask, t2);
            const __m512i zhi2 = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, t2 + 64) : _mm512_setzero_si512();
            const __m512i zlo3 = _mm512_maskz_loadu_epi32(lo_mask, t3);
            const __m512i zhi3 = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, t3 + 64) : _mm512_setzero_si512();

            const float *xk = x_rot_base + static_cast<size_t>(ks) * 16u;
            for (uint32_t r = 0; r < 16u; ++r) {
                const __m512i vi0  = _mm512_load_si512(rm.i0[r]);
                const __m512i vi1  = _mm512_load_si512(rm.i1[r]);
                const __m512i vsh  = _mm512_load_si512(rm.sh[r]);
                const __m512i vrsh = _mm512_load_si512(rm.rsh[r]);
                const __m512  vx   = _mm512_set1_ps(xk[r]);

                const __m512i st0 = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(_mm512_permutex2var_epi32(zlo0, vi1, zhi0), vsh),
                                    _mm512_sllv_epi32(_mm512_permutex2var_epi32(zlo0, vi0, zhi0), vrsh)), c_ffff);
                const __m512i st1 = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(_mm512_permutex2var_epi32(zlo1, vi1, zhi1), vsh),
                                    _mm512_sllv_epi32(_mm512_permutex2var_epi32(zlo1, vi0, zhi1), vrsh)), c_ffff);
                const __m512i st2 = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(_mm512_permutex2var_epi32(zlo2, vi1, zhi2), vsh),
                                    _mm512_sllv_epi32(_mm512_permutex2var_epi32(zlo2, vi0, zhi2), vrsh)), c_ffff);
                const __m512i st3 = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(_mm512_permutex2var_epi32(zlo3, vi1, zhi3), vsh),
                                    _mm512_sllv_epi32(_mm512_permutex2var_epi32(zlo3, vi0, zhi3), vrsh)), c_ffff);

                if constexpr (IS_MUL1) {
                    acc0 = _mm512_fmadd_ps(vx, decode_mul1_sum_f32_avx512(st0), acc0);
                    acc1 = _mm512_fmadd_ps(vx, decode_mul1_sum_f32_avx512(st1), acc1);
                    acc2 = _mm512_fmadd_ps(vx, decode_mul1_sum_f32_avx512(st2), acc2);
                    acc3 = _mm512_fmadd_ps(vx, decode_mul1_sum_f32_avx512(st3), acc3);
                } else {
                    acc0 = _mm512_fmadd_ps(vx, decode_state16_avx512_t<false>(st0, codebook), acc0);
                    acc1 = _mm512_fmadd_ps(vx, decode_state16_avx512_t<false>(st1, codebook), acc1);
                    acc2 = _mm512_fmadd_ps(vx, decode_state16_avx512_t<false>(st2, codebook), acc2);
                    acc3 = _mm512_fmadd_ps(vx, decode_state16_avx512_t<false>(st3, codebook), acc3);
                }
            }
            tp += row_stride_b;
        }
        if constexpr (IS_MUL1) {
            acc0 = _mm512_fmadd_ps(acc0, v_sc, v_bias);
            acc1 = _mm512_fmadd_ps(acc1, v_sc, v_bias);
            acc2 = _mm512_fmadd_ps(acc2, v_sc, v_bias);
            acc3 = _mm512_fmadd_ps(acc3, v_sc, v_bias);
        }
        float *yb = y_rot_base + static_cast<size_t>(tc) * 16u;
        _mm512_storeu_ps(yb + 0,  acc0);
        _mm512_storeu_ps(yb + 16, acc1);
        _mm512_storeu_ps(yb + 32, acc2);
        _mm512_storeu_ps(yb + 48, acc3);
    }
    for (; tc < tc_end; ++tc) {
        __m512 acc0 = _mm512_setzero_ps();
        const uint8_t *tp = trellis + static_cast<size_t>(tc) * tile_bytes_w;
        for (uint32_t ks = 0; ks < K_tiles; ++ks) {
            if (ks + 2u < K_tiles) {
                _mm_prefetch(reinterpret_cast<const char *>(tp + 2u * row_stride_b), _MM_HINT_T0);
            }
            const __m512i zlo = _mm512_maskz_loadu_epi32(lo_mask, tp);
            const __m512i zhi = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, tp + 64) : _mm512_setzero_si512();
            const float *xk   = x_rot_base + static_cast<size_t>(ks) * 16u;
            for (uint32_t r = 0; r < 16u; ++r) {
                const __m512i v0 = _mm512_permutex2var_epi32(zlo, _mm512_load_si512(rm.i0[r]), zhi);
                const __m512i v1 = _mm512_permutex2var_epi32(zlo, _mm512_load_si512(rm.i1[r]), zhi);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(v1, _mm512_load_si512(rm.sh[r])),
                                    _mm512_sllv_epi32(v0, _mm512_load_si512(rm.rsh[r]))), c_ffff);
                if constexpr (IS_MUL1) {
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(xk[r]), decode_mul1_sum_f32_avx512(st), acc0);
                } else {
                    acc0 = _mm512_fmadd_ps(_mm512_set1_ps(xk[r]), decode_state16_avx512_t<false>(st, codebook), acc0);
                }
            }
            tp += row_stride_b;
        }
        if constexpr (IS_MUL1) {
            acc0 = _mm512_fmadd_ps(acc0, v_sc, v_bias);
        }
        _mm512_storeu_ps(y_rot_base + static_cast<size_t>(tc) * 16u, acc0);
    }
}

// 2-contiguous-tc ks-outer AVX-512 kernel for TM in {2, 4} (batched prefill):
template <int TM, bool IS_MUL1>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_mm_nslice_avx512_tm_2tc(const uint8_t *trellis, uint32_t K, uint32_t N,
                                     uint32_t k2, uint8_t codebook,
                                     const float *x_rot_base, float *y_rot_base,
                                     uint32_t tc_begin, uint32_t tc_end, uint32_t y_ld) {
    const uint32_t K_tiles      = K / 16u;
    const uint32_t N_tiles      = N / 16u;
    const uint32_t W            = 4u * k2;
    const size_t   tile_bytes_w = static_cast<size_t>(W) * sizeof(uint32_t);
    const size_t   row_stride_b = static_cast<size_t>(N_tiles) * tile_bytes_w;
    const auto    &rm           = get_trellis_row_map(k2);

    float x_bias[TM];
    if constexpr (IS_MUL1) {
        for (int m = 0; m < TM; ++m) {
            float s = 0.0f;
            const float *xm = x_rot_base + static_cast<size_t>(m) * K;
            for (uint32_t k = 0; k < K; ++k) s += xm[k];
            x_bias[m] = s * -3.453125f;
        }
    }
    const __m512 v_sc = _mm512_set1_ps(0.00676727294921875f);

    const __mmask16 lo_mask = (W >= 16u) ? static_cast<__mmask16>(0xffffu)
                                         : static_cast<__mmask16>((1u << W) - 1u);
    const __mmask16 hi_mask = (W > 16u) ? ((W >= 32u) ? static_cast<__mmask16>(0xffffu)
                                                      : static_cast<__mmask16>((1u << (W - 16u)) - 1u))
                                        : static_cast<__mmask16>(0u);
    const __m512i c_ffff = _mm512_set1_epi32(0xffff);

    uint32_t tc = tc_begin;
    for (; tc + 2u <= tc_end; tc += 2u) {
        __m512 acc0[TM], acc1[TM];
        for (int m = 0; m < TM; ++m) {
            acc0[m] = _mm512_setzero_ps();
            acc1[m] = _mm512_setzero_ps();
        }
        const uint8_t *tp = trellis + static_cast<size_t>(tc) * tile_bytes_w;
        for (uint32_t ks = 0; ks < K_tiles; ++ks) {
            if (ks + 2u < K_tiles) {
                const char *pf = reinterpret_cast<const char *>(tp + 2u * row_stride_b);
                _mm_prefetch(pf + 0,   _MM_HINT_T0);
                _mm_prefetch(pf + 128, _MM_HINT_T0);
            }
            const __m512i zlo0 = _mm512_maskz_loadu_epi32(lo_mask, tp);
            const __m512i zhi0 = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, tp + 64) : _mm512_setzero_si512();
            const uint8_t *t1  = tp + tile_bytes_w;
            const __m512i zlo1 = _mm512_maskz_loadu_epi32(lo_mask, t1);
            const __m512i zhi1 = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, t1 + 64) : _mm512_setzero_si512();

            const float *xk = x_rot_base + static_cast<size_t>(ks) * 16u;
            alignas(64) float xp[16][TM];
            for (int m = 0; m < TM; ++m) {
                const float *xm = xk + static_cast<size_t>(m) * K;
                for (uint32_t r = 0; r < 16u; ++r) xp[r][m] = xm[r];
            }
            for (uint32_t r = 0; r < 16u; ++r) {
                const __m512i vi0  = _mm512_load_si512(rm.i0[r]);
                const __m512i vi1  = _mm512_load_si512(rm.i1[r]);
                const __m512i vsh  = _mm512_load_si512(rm.sh[r]);
                const __m512i vrsh = _mm512_load_si512(rm.rsh[r]);
                const __m512i st0  = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(_mm512_permutex2var_epi32(zlo0, vi1, zhi0), vsh),
                                    _mm512_sllv_epi32(_mm512_permutex2var_epi32(zlo0, vi0, zhi0), vrsh)), c_ffff);
                const __m512i st1  = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(_mm512_permutex2var_epi32(zlo1, vi1, zhi1), vsh),
                                    _mm512_sllv_epi32(_mm512_permutex2var_epi32(zlo1, vi0, zhi1), vrsh)), c_ffff);
                const __m512 wf0 = IS_MUL1 ? decode_mul1_sum_f32_avx512(st0) : decode_state16_avx512_t<false>(st0, codebook);
                const __m512 wf1 = IS_MUL1 ? decode_mul1_sum_f32_avx512(st1) : decode_state16_avx512_t<false>(st1, codebook);
                for (int m = 0; m < TM; ++m) {
                    const __m512 vx = _mm512_set1_ps(xp[r][m]);
                    acc0[m] = _mm512_fmadd_ps(vx, wf0, acc0[m]);
                    acc1[m] = _mm512_fmadd_ps(vx, wf1, acc1[m]);
                }
            }
            tp += row_stride_b;
        }
        float *yb = y_rot_base + static_cast<size_t>(tc) * 16u;
        for (int m = 0; m < TM; ++m) {
            if constexpr (IS_MUL1) {
                const __m512 vb = _mm512_set1_ps(x_bias[m]);
                acc0[m] = _mm512_fmadd_ps(acc0[m], v_sc, vb);
                acc1[m] = _mm512_fmadd_ps(acc1[m], v_sc, vb);
            }
            _mm512_storeu_ps(yb + static_cast<size_t>(m) * y_ld,      acc0[m]);
            _mm512_storeu_ps(yb + static_cast<size_t>(m) * y_ld + 16, acc1[m]);
        }
    }
    if (tc < tc_end) {
        trellis_mm_nslice_avx512_tm<TM, IS_MUL1>(trellis, K, N, k2, codebook, x_rot_base, y_rot_base, tc, tc_end, y_ld);
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
#endif
inline __m512 fwht16_intra_zmm(__m512 v) {
    __m512 sw = _mm512_permute_ps(v, 0xB1);
    v = _mm512_mask_blend_ps(0xAAAAu, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    sw = _mm512_permute_ps(v, 0x4E);
    v = _mm512_mask_blend_ps(0xCCCCu, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    sw = _mm512_shuffle_f32x4(v, v, 0xB1);
    v = _mm512_mask_blend_ps(0xF0F0u, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    sw = _mm512_shuffle_f32x4(v, v, 0x4E);
    v = _mm512_mask_blend_ps(0xFF00u, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    return v;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
#endif
inline void fwht_bfly_zmm(__m512 &a, __m512 &b) {
    const __m512 s = _mm512_add_ps(a, b);
    const __m512 d = _mm512_sub_ps(a, b);
    a = s;
    b = d;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
#endif
inline __m512 f32_round_f16_zmm(__m512 z) {
    return _mm512_cvtph_ps(_mm512_cvtps_ph(z, _MM_FROUND_TO_NEAREST_INT));
}

// Vectorized 128-point FWHT in 8 ZMM registers (exact same butterfly order 1,2,4,8,16,32,64 as scalar!).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
#endif
inline void fwht128_zmm8(__m512 &z0, __m512 &z1, __m512 &z2, __m512 &z3,
                         __m512 &z4, __m512 &z5, __m512 &z6, __m512 &z7) {
    z0 = fwht16_intra_zmm(z0); z1 = fwht16_intra_zmm(z1);
    z2 = fwht16_intra_zmm(z2); z3 = fwht16_intra_zmm(z3);
    z4 = fwht16_intra_zmm(z4); z5 = fwht16_intra_zmm(z5);
    z6 = fwht16_intra_zmm(z6); z7 = fwht16_intra_zmm(z7);

    // len = 16
    fwht_bfly_zmm(z0, z1); fwht_bfly_zmm(z2, z3); fwht_bfly_zmm(z4, z5); fwht_bfly_zmm(z6, z7);
    // len = 32
    fwht_bfly_zmm(z0, z2); fwht_bfly_zmm(z1, z3); fwht_bfly_zmm(z4, z6); fwht_bfly_zmm(z5, z7);
    // len = 64
    fwht_bfly_zmm(z0, z4); fwht_bfly_zmm(z1, z5); fwht_bfly_zmm(z2, z6); fwht_bfly_zmm(z3, z7);

    const __m512 sc = _mm512_set1_ps(0.08838834764831844f);
    z0 = _mm512_mul_ps(z0, sc); z1 = _mm512_mul_ps(z1, sc);
    z2 = _mm512_mul_ps(z2, sc); z3 = _mm512_mul_ps(z3, sc);
    z4 = _mm512_mul_ps(z4, sc); z5 = _mm512_mul_ps(z5, sc);
    z6 = _mm512_mul_ps(z6, sc); z7 = _mm512_mul_ps(z7, sc);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_had128_avx512(float *v, size_t n) {
    for (size_t base = 0; base < n; base += 128u) {
        float *b = v + base;
        __m512 z0 = _mm512_loadu_ps(b + 0);   __m512 z1 = _mm512_loadu_ps(b + 16);
        __m512 z2 = _mm512_loadu_ps(b + 32);  __m512 z3 = _mm512_loadu_ps(b + 48);
        __m512 z4 = _mm512_loadu_ps(b + 64);  __m512 z5 = _mm512_loadu_ps(b + 80);
        __m512 z6 = _mm512_loadu_ps(b + 96);  __m512 z7 = _mm512_loadu_ps(b + 112);
        fwht128_zmm8(z0, z1, z2, z3, z4, z5, z6, z7);
        _mm512_storeu_ps(b + 0,   z0); _mm512_storeu_ps(b + 16,  z1);
        _mm512_storeu_ps(b + 32,  z2); _mm512_storeu_ps(b + 48,  z3);
        _mm512_storeu_ps(b + 64,  z4); _mm512_storeu_ps(b + 80,  z5);
        _mm512_storeu_ps(b + 96,  z6); _mm512_storeu_ps(b + 112, z7);
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_pre_had128_avx512(const float *x, uint32_t ldx, const uint16_t *suh,
                               float *x_rot, uint32_t K, uint32_t T) {
    for (uint32_t t = 0; t < T; ++t) {
        const float *xr = x + static_cast<size_t>(t) * ldx;
        float       *dr = x_rot + static_cast<size_t>(t) * K;
        for (uint32_t k = 0; k < K; k += 128u) {
            __m512 z0 = _mm512_loadu_ps(xr + k + 0);   __m512 z1 = _mm512_loadu_ps(xr + k + 16);
            __m512 z2 = _mm512_loadu_ps(xr + k + 32);  __m512 z3 = _mm512_loadu_ps(xr + k + 48);
            __m512 z4 = _mm512_loadu_ps(xr + k + 64);  __m512 z5 = _mm512_loadu_ps(xr + k + 80);
            __m512 z6 = _mm512_loadu_ps(xr + k + 96);  __m512 z7 = _mm512_loadu_ps(xr + k + 112);
            if (suh != nullptr) {
                const uint16_t *sp = suh + k;
                z0 = _mm512_mul_ps(z0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 0))));
                z1 = _mm512_mul_ps(z1, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 16))));
                z2 = _mm512_mul_ps(z2, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 32))));
                z3 = _mm512_mul_ps(z3, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 48))));
                z4 = _mm512_mul_ps(z4, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 64))));
                z5 = _mm512_mul_ps(z5, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 80))));
                z6 = _mm512_mul_ps(z6, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 96))));
                z7 = _mm512_mul_ps(z7, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 112))));
            }
            fwht128_zmm8(z0, z1, z2, z3, z4, z5, z6, z7);
            _mm512_storeu_ps(dr + k + 0,   f32_round_f16_zmm(z0));
            _mm512_storeu_ps(dr + k + 16,  f32_round_f16_zmm(z1));
            _mm512_storeu_ps(dr + k + 32,  f32_round_f16_zmm(z2));
            _mm512_storeu_ps(dr + k + 48,  f32_round_f16_zmm(z3));
            _mm512_storeu_ps(dr + k + 64,  f32_round_f16_zmm(z4));
            _mm512_storeu_ps(dr + k + 80,  f32_round_f16_zmm(z5));
            _mm512_storeu_ps(dr + k + 96,  f32_round_f16_zmm(z6));
            _mm512_storeu_ps(dr + k + 112, f32_round_f16_zmm(z7));
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_post_had128_avx512(float *y_rot, const uint16_t *svh,
                                float *y, uint32_t ldy, uint32_t N, uint32_t T,
                                bool accumulate, const float *row_weights) {
    for (uint32_t t = 0; t < T; ++t) {
        float *yr  = y_rot + static_cast<size_t>(t) * N;
        float *dst = y + static_cast<size_t>(t) * ldy;
        const __m512 vw = _mm512_set1_ps((row_weights != nullptr) ? row_weights[t] : 1.0f);
        for (uint32_t n = 0; n < N; n += 128u) {
            __m512 z0 = _mm512_loadu_ps(yr + n + 0);   __m512 z1 = _mm512_loadu_ps(yr + n + 16);
            __m512 z2 = _mm512_loadu_ps(yr + n + 32);  __m512 z3 = _mm512_loadu_ps(yr + n + 48);
            __m512 z4 = _mm512_loadu_ps(yr + n + 64);  __m512 z5 = _mm512_loadu_ps(yr + n + 80);
            __m512 z6 = _mm512_loadu_ps(yr + n + 96);  __m512 z7 = _mm512_loadu_ps(yr + n + 112);
            fwht128_zmm8(z0, z1, z2, z3, z4, z5, z6, z7);
            if (svh != nullptr) {
                const uint16_t *sp = svh + n;
                z0 = _mm512_mul_ps(z0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 0))));
                z1 = _mm512_mul_ps(z1, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 16))));
                z2 = _mm512_mul_ps(z2, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 32))));
                z3 = _mm512_mul_ps(z3, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 48))));
                z4 = _mm512_mul_ps(z4, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 64))));
                z5 = _mm512_mul_ps(z5, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 80))));
                z6 = _mm512_mul_ps(z6, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 96))));
                z7 = _mm512_mul_ps(z7, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(sp + 112))));
            }
            if (accumulate) {
                _mm512_storeu_ps(dst + n + 0,   _mm512_fmadd_ps(z0, vw, _mm512_loadu_ps(dst + n + 0)));
                _mm512_storeu_ps(dst + n + 16,  _mm512_fmadd_ps(z1, vw, _mm512_loadu_ps(dst + n + 16)));
                _mm512_storeu_ps(dst + n + 32,  _mm512_fmadd_ps(z2, vw, _mm512_loadu_ps(dst + n + 32)));
                _mm512_storeu_ps(dst + n + 48,  _mm512_fmadd_ps(z3, vw, _mm512_loadu_ps(dst + n + 48)));
                _mm512_storeu_ps(dst + n + 64,  _mm512_fmadd_ps(z4, vw, _mm512_loadu_ps(dst + n + 64)));
                _mm512_storeu_ps(dst + n + 80,  _mm512_fmadd_ps(z5, vw, _mm512_loadu_ps(dst + n + 80)));
                _mm512_storeu_ps(dst + n + 96,  _mm512_fmadd_ps(z6, vw, _mm512_loadu_ps(dst + n + 96)));
                _mm512_storeu_ps(dst + n + 112, _mm512_fmadd_ps(z7, vw, _mm512_loadu_ps(dst + n + 112)));
            } else {
                _mm512_storeu_ps(dst + n + 0,   _mm512_mul_ps(z0, vw));
                _mm512_storeu_ps(dst + n + 16,  _mm512_mul_ps(z1, vw));
                _mm512_storeu_ps(dst + n + 32,  _mm512_mul_ps(z2, vw));
                _mm512_storeu_ps(dst + n + 48,  _mm512_mul_ps(z3, vw));
                _mm512_storeu_ps(dst + n + 64,  _mm512_mul_ps(z4, vw));
                _mm512_storeu_ps(dst + n + 80,  _mm512_mul_ps(z5, vw));
                _mm512_storeu_ps(dst + n + 96,  _mm512_mul_ps(z6, vw));
                _mm512_storeu_ps(dst + n + 112, _mm512_mul_ps(z7, vw));
            }
        }
    }
}

template <int TM, bool IS_MUL1>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_mm_nslice_avx512_tm(const uint8_t *trellis, uint32_t K, uint32_t N,
                                 uint32_t k2, uint8_t codebook,
                                 const float *x_rot_base, float *y_rot_base,
                                 uint32_t tc_begin, uint32_t tc_end, uint32_t y_ld) {
    const uint32_t K_tiles      = K / 16u;
    const uint32_t N_tiles      = N / 16u;
    const uint32_t W            = 4u * k2;
    const size_t   tile_bytes_w = static_cast<size_t>(W) * sizeof(uint32_t);
    const size_t   row_stride_b = static_cast<size_t>(N_tiles) * tile_bytes_w;
    const auto    &rm           = get_trellis_row_map(k2);

    float x_bias[TM];
    if constexpr (IS_MUL1) {
        for (int m = 0; m < TM; ++m) {
            float s = 0.0f;
            const float *xm = x_rot_base + static_cast<size_t>(m) * K;
            for (uint32_t k = 0; k < K; ++k) s += xm[k];
            x_bias[m] = s * -3.453125f;
        }
    }
    const __m512 v_sc = _mm512_set1_ps(0.00676727294921875f);

    const __mmask16 lo_mask = (W >= 16u) ? static_cast<__mmask16>(0xffffu)
                                         : static_cast<__mmask16>((1u << W) - 1u);
    const __mmask16 hi_mask = (W > 16u) ? ((W >= 32u) ? static_cast<__mmask16>(0xffffu)
                                                      : static_cast<__mmask16>((1u << (W - 16u)) - 1u))
                                        : static_cast<__mmask16>(0u);
    const __m512i c_ffff = _mm512_set1_epi32(0xffff);

    for (uint32_t tc = tc_begin; tc < tc_end; ++tc) {
        __m512 acc[TM];
        for (int m = 0; m < TM; ++m) acc[m] = _mm512_setzero_ps();
        const uint8_t *tp = trellis + static_cast<size_t>(tc) * tile_bytes_w;
        for (uint32_t ks = 0; ks < K_tiles; ++ks) {
            if (ks + 2u < K_tiles) {
                _mm_prefetch(reinterpret_cast<const char *>(tp + 2u * row_stride_b), _MM_HINT_T0);
            }
            const __m512i zlo = _mm512_maskz_loadu_epi32(lo_mask, tp);
            const __m512i zhi = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, tp + 64) : _mm512_setzero_si512();
            const float *xk = x_rot_base + static_cast<size_t>(ks) * 16u;
            alignas(64) float xp[16][TM];
            if constexpr (TM > 1) {
                for (int m = 0; m < TM; ++m) {
                    const float *xm = xk + static_cast<size_t>(m) * K;
                    for (uint32_t r = 0; r < 16u; ++r) xp[r][m] = xm[r];
                }
            }
            for (uint32_t r = 0; r < 16u; ++r) {
                const __m512i v0 = _mm512_permutex2var_epi32(zlo, _mm512_load_si512(rm.i0[r]), zhi);
                const __m512i v1 = _mm512_permutex2var_epi32(zlo, _mm512_load_si512(rm.i1[r]), zhi);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(v1, _mm512_load_si512(rm.sh[r])),
                                    _mm512_sllv_epi32(v0, _mm512_load_si512(rm.rsh[r]))),
                    c_ffff);
                const __m512 wf = IS_MUL1 ? decode_mul1_sum_f32_avx512(st)
                                          : decode_state16_avx512_t<false>(st, codebook);
                if constexpr (TM == 1) {
                    acc[0] = _mm512_fmadd_ps(_mm512_set1_ps(xk[r]), wf, acc[0]);
                } else {
                    for (int m = 0; m < TM; ++m) {
                        acc[m] = _mm512_fmadd_ps(_mm512_set1_ps(xp[r][m]), wf, acc[m]);
                    }
                }
            }
            tp += row_stride_b;
        }
        float *yb = y_rot_base + static_cast<size_t>(tc) * 16u;
        for (int m = 0; m < TM; ++m) {
            if constexpr (IS_MUL1) {
                acc[m] = _mm512_fmadd_ps(acc[m], v_sc, _mm512_set1_ps(x_bias[m]));
            }
            _mm512_storeu_ps(yb + static_cast<size_t>(m) * y_ld, acc[m]);
        }
    }
}

// Output-stationary in-register AVX-512 EXL3 trellis matmul for k2 <= 8 (W <= 32 uint32s -> 2 ZMMs).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_mm_nslice_avx512_w32(const uint8_t *trellis, uint32_t K, uint32_t N,
                                  uint32_t k2, uint8_t codebook,
                                  const float *x_rot, float *y_rot, uint32_t T,
                                  uint32_t tc_begin, uint32_t tc_end, uint32_t y_ld) {
    const bool is_mul1 = (codebook == 2u);
    uint32_t t0 = 0u;
    while (t0 < T) {
        const uint32_t rem = T - t0;
        const float *xb = x_rot + static_cast<size_t>(t0) * K;
        float       *yb = y_rot + static_cast<size_t>(t0) * y_ld;
        if (rem >= 8u) {
            if (is_mul1) trellis_mm_nslice_avx512_tm_2tc<8, true>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end, y_ld);
            else         trellis_mm_nslice_avx512_tm_2tc<8, false>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end, y_ld);
            t0 += 8u;
        } else if (rem >= 4u) {
            if (is_mul1) trellis_mm_nslice_avx512_tm_2tc<4, true>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end, y_ld);
            else         trellis_mm_nslice_avx512_tm_2tc<4, false>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end, y_ld);
            t0 += 4u;
        } else if (rem >= 2u) {
            if (is_mul1) trellis_mm_nslice_avx512_tm_2tc<2, true>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end, y_ld);
            else         trellis_mm_nslice_avx512_tm_2tc<2, false>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end, y_ld);
            t0 += 2u;
        } else {
            if (is_mul1) trellis_mm_nslice_avx512_t1_4tc<true>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end);
            else         trellis_mm_nslice_avx512_t1_4tc<false>(trellis, K, N, k2, codebook, xb, yb, tc_begin, tc_end);
            t0 += 1u;
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
#endif
void trellis_tile_fma_avx512(const float *tile_w, const float *x_rot, float *y_rot,
                             uint32_t T, uint32_t K, uint32_t N, uint32_t ks, uint32_t tc) {
    const __m512 w0  = _mm512_load_ps(tile_w + 0 * 16);
    const __m512 w1  = _mm512_load_ps(tile_w + 1 * 16);
    const __m512 w2  = _mm512_load_ps(tile_w + 2 * 16);
    const __m512 w3  = _mm512_load_ps(tile_w + 3 * 16);
    const __m512 w4  = _mm512_load_ps(tile_w + 4 * 16);
    const __m512 w5  = _mm512_load_ps(tile_w + 5 * 16);
    const __m512 w6  = _mm512_load_ps(tile_w + 6 * 16);
    const __m512 w7  = _mm512_load_ps(tile_w + 7 * 16);
    const __m512 w8  = _mm512_load_ps(tile_w + 8 * 16);
    const __m512 w9  = _mm512_load_ps(tile_w + 9 * 16);
    const __m512 w10 = _mm512_load_ps(tile_w + 10 * 16);
    const __m512 w11 = _mm512_load_ps(tile_w + 11 * 16);
    const __m512 w12 = _mm512_load_ps(tile_w + 12 * 16);
    const __m512 w13 = _mm512_load_ps(tile_w + 13 * 16);
    const __m512 w14 = _mm512_load_ps(tile_w + 14 * 16);
    const __m512 w15 = _mm512_load_ps(tile_w + 15 * 16);

    for (uint32_t t = 0; t < T; ++t) {
        const float *xr = x_rot + static_cast<size_t>(t) * K + static_cast<size_t>(ks) * 16u;
        float       *yr = y_rot + static_cast<size_t>(t) * N + static_cast<size_t>(tc) * 16u;
        __m512 acc = _mm512_loadu_ps(yr);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[0]),  w0,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[1]),  w1,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[2]),  w2,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[3]),  w3,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[4]),  w4,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[5]),  w5,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[6]),  w6,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[7]),  w7,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[8]),  w8,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[9]),  w9,  acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[10]), w10, acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[11]), w11, acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[12]), w12, acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[13]), w13, acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[14]), w14, acc);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(xr[15]), w15, acc);
        _mm512_storeu_ps(yr, acc);
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void trellis_tile_fma_avx2(const float *tile_w, const float *x_rot, float *y_rot,
                           uint32_t T, uint32_t K, uint32_t N, uint32_t ks, uint32_t tc) {
    for (uint32_t t = 0; t < T; ++t) {
        const float *xr = x_rot + static_cast<size_t>(t) * K + static_cast<size_t>(ks) * 16u;
        float       *yr = y_rot + static_cast<size_t>(t) * N + static_cast<size_t>(tc) * 16u;
        __m256 a0 = _mm256_loadu_ps(yr);
        __m256 a1 = _mm256_loadu_ps(yr + 8);
        for (uint32_t r = 0; r < 16u; ++r) {
            const __m256 xv = _mm256_set1_ps(xr[r]);
            a0 = _mm256_fmadd_ps(xv, _mm256_load_ps(tile_w + r * 16u), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_load_ps(tile_w + r * 16u + 8u), a1);
        }
        _mm256_storeu_ps(yr, a0);
        _mm256_storeu_ps(yr + 8, a1);
    }
}
#endif

}  // namespace

void trellis_had128(float *v, size_t n) {
    if ((n & 127u) != 0u) throw std::invalid_argument("exl3::trellis_had128: n must be multiple of 128");
#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512) {
        trellis_had128_avx512(v, n);
        return;
    }
#endif
    constexpr float inv_sqrt128 = 0.08838834764831844f;
    for (size_t base = 0; base < n; base += 128u) {
        float * blk = v + base;
        for (size_t len = 1; len < 128u; len <<= 1) {
            for (size_t i = 0; i < 128u; i += 2u * len) {
                for (size_t j = 0; j < len; ++j) {
                    const float a  = blk[i + j];
                    const float b  = blk[i + j + len];
                    blk[i + j]       = a + b;
                    blk[i + j + len] = a - b;
                }
            }
        }
        for (size_t i = 0; i < 128u; ++i) blk[i] *= inv_sqrt128;
    }
}

void trellis_pre_had128(const float *x, uint32_t ldx, const uint16_t *suh,
                        float *x_rot, uint32_t K, uint32_t T) {
    if (T == 0u || K == 0u) return;
    if ((K & 127u) != 0u) throw std::invalid_argument("exl3::trellis_pre_had128: K must be multiple of 128");
#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512) {
        trellis_pre_had128_avx512(x, ldx, suh, x_rot, K, T);
        return;
    }
#endif
    const auto &f16_lut = get_f16_lut();
    for (uint32_t t = 0; t < T; ++t) {
        const float *xr = x + static_cast<size_t>(t) * ldx;
        float       *dr = x_rot + static_cast<size_t>(t) * K;
        if (suh != nullptr) {
            for (uint32_t k = 0; k < K; ++k) dr[k] = xr[k] * f16_lut[suh[k]];
        } else {
            std::memcpy(dr, xr, static_cast<size_t>(K) * sizeof(float));
        }
        trellis_had128(dr, K);
        for (uint32_t k = 0; k < K; ++k) dr[k] = f16_lut[f32_to_f16_rn(dr[k])];
    }
}

void trellis_post_had128(float *y_rot, const uint16_t *svh,
                         float *y, uint32_t ldy, uint32_t N, uint32_t T,
                         bool accumulate, const float *row_weights) {
    if (T == 0u || N == 0u) return;
    if ((N & 127u) != 0u) throw std::invalid_argument("exl3::trellis_post_had128: N must be multiple of 128");
#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512) {
        trellis_post_had128_avx512(y_rot, svh, y, ldy, N, T, accumulate, row_weights);
        return;
    }
#endif
    const auto &f16_lut = get_f16_lut();
    for (uint32_t t = 0; t < T; ++t) {
        float *yr = y_rot + static_cast<size_t>(t) * N;
        trellis_had128(yr, N);
        float *dst    = y + static_cast<size_t>(t) * ldy;
        const float w = (row_weights != nullptr) ? row_weights[t] : 1.0f;
        if (accumulate) {
            if (svh != nullptr) {
                for (uint32_t n = 0; n < N; ++n) dst[n] += (yr[n] * f16_lut[svh[n]]) * w;
            } else {
                for (uint32_t n = 0; n < N; ++n) dst[n] += yr[n] * w;
            }
        } else {
            if (svh != nullptr) {
                for (uint32_t n = 0; n < N; ++n) dst[n] = (yr[n] * f16_lut[svh[n]]) * w;
            } else {
                for (uint32_t n = 0; n < N; ++n) dst[n] = yr[n] * w;
            }
        }
    }
}

void trellis_mm_kslice_accum(const uint8_t *trellis, uint32_t K, uint32_t N,
                             uint32_t k2, uint8_t codebook,
                             const float *x_rot, float *y_rot, uint32_t T,
                             uint32_t ks_begin, uint32_t ks_end) {
    if (T == 0u || K == 0u || N == 0u || ks_begin >= ks_end) return;
    const uint32_t K_tiles = K / 16u;
    const uint32_t N_tiles = N / 16u;
    const uint32_t W       = 4u * k2;
    const uint32_t ks_hi   = std::min(ks_end, K_tiles);
    const float *cb_lut    = get_trellis_cb_lut(codebook);
    const auto  &dmap      = get_trellis_map(k2);

#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    static const bool use_256 = !use_512 && cpu_has_avx2();
#endif

    alignas(64) uint32_t tw[64];
    alignas(64) float    tile_w[256];
    const size_t tile_bytes_w = static_cast<size_t>(W) * sizeof(uint32_t);

    for (uint32_t ks = ks_begin; ks < ks_hi; ++ks) {
        const uint8_t *row_tp = trellis + static_cast<size_t>(ks) * N_tiles * tile_bytes_w;
        for (uint32_t tc = 0; tc < N_tiles; ++tc) {
            std::memcpy(tw, row_tp + static_cast<size_t>(tc) * tile_bytes_w, tile_bytes_w);
            for (uint32_t p = 0; p < 256u; ++p) {
                const TrellisDecodeEntry e = dmap[p];
                const uint64_t m  = (static_cast<uint64_t>(tw[e.i0]) << 32) | static_cast<uint64_t>(tw[e.i1]);
                const uint32_t st = static_cast<uint32_t>((m >> e.sh) & 0xffffu);
                tile_w[e.rc]      = cb_lut[st];
            }
#if Q4_EXL3_X86
            if (use_512) {
                trellis_tile_fma_avx512(tile_w, x_rot, y_rot, T, K, N, ks, tc);
            } else if (use_256) {
                trellis_tile_fma_avx2(tile_w, x_rot, y_rot, T, K, N, ks, tc);
            } else
#endif
            {
                for (uint32_t t = 0; t < T; ++t) {
                    const float *xr = x_rot + static_cast<size_t>(t) * K + static_cast<size_t>(ks) * 16u;
                    float       *yr = y_rot + static_cast<size_t>(t) * N + static_cast<size_t>(tc) * 16u;
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const float xv = xr[r];
                        const float *wr = tile_w + r * 16u;
                        for (uint32_t c = 0; c < 16u; ++c) {
                            yr[c] += xv * wr[c];
                        }
                    }
                }
            }
        }
    }
}

void trellis_mm_nslice(const uint8_t *trellis, uint32_t K, uint32_t N,
                       uint32_t k2, uint8_t codebook,
                       const float *x_rot, float *y_rot, uint32_t T,
                       uint32_t tc_begin, uint32_t tc_end,
                       uint32_t y_ld) {
    if (T == 0u || K == 0u || N == 0u || tc_begin >= tc_end) return;
    const uint32_t K_tiles = K / 16u;
    const uint32_t N_tiles = N / 16u;
    const uint32_t tc_hi   = std::min(tc_end, N_tiles);
    if (tc_begin >= tc_hi) return;
    const uint32_t out_ld  = (y_ld >= N) ? y_ld : N;

#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512 && k2 <= 8u) {
        trellis_mm_nslice_avx512_w32(trellis, K, N, k2, codebook, x_rot, y_rot, T, tc_begin, tc_hi, out_ld);
        return;
    }
    static const bool use_256 = !use_512 && cpu_has_avx2();
#endif

    const uint32_t W            = 4u * k2;
    const float   *cb_lut       = get_trellis_cb_lut(codebook);
    const auto    &dmap         = get_trellis_map(k2);
    const size_t   tile_bytes_w = static_cast<size_t>(W) * sizeof(uint32_t);
    for (uint32_t t = 0; t < T; ++t) {
        std::memset(y_rot + static_cast<size_t>(t) * out_ld + static_cast<size_t>(tc_begin) * 16u,
                    0, static_cast<size_t>(tc_hi - tc_begin) * 16u * sizeof(float));
    }
    alignas(64) uint32_t tw[64];
    alignas(64) float    tile_w[256];
    for (uint32_t ks = 0; ks < K_tiles; ++ks) {
        const uint8_t *row_tp = trellis + static_cast<size_t>(ks) * N_tiles * tile_bytes_w;
        for (uint32_t tc = tc_begin; tc < tc_hi; ++tc) {
            std::memcpy(tw, row_tp + static_cast<size_t>(tc) * tile_bytes_w, tile_bytes_w);
            for (uint32_t p = 0; p < 256u; ++p) {
                const TrellisDecodeEntry e = dmap[p];
                const uint64_t m  = (static_cast<uint64_t>(tw[e.i0]) << 32) | static_cast<uint64_t>(tw[e.i1]);
                const uint32_t st = static_cast<uint32_t>((m >> e.sh) & 0xffffu);
                tile_w[e.rc]      = cb_lut[st];
            }
#if Q4_EXL3_X86
            if (use_512) {
                trellis_tile_fma_avx512(tile_w, x_rot, y_rot, T, K, out_ld, ks, tc);
            } else if (use_256) {
                trellis_tile_fma_avx2(tile_w, x_rot, y_rot, T, K, out_ld, ks, tc);
            } else
#endif
            {
                for (uint32_t t = 0; t < T; ++t) {
                    const float *xr = x_rot + static_cast<size_t>(t) * K + static_cast<size_t>(ks) * 16u;
                    float       *yr = y_rot + static_cast<size_t>(t) * out_ld + static_cast<size_t>(tc) * 16u;
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const float xv = xr[r];
                        const float *wr = tile_w + r * 16u;
                        for (uint32_t c = 0; c < 16u; ++c) {
                            yr[c] += xv * wr[c];
                        }
                    }
                }
            }
        }
    }
}

void trellis_gemm_f32(const uint8_t *trellis, const uint16_t *suh, const uint16_t *svh,
                      uint32_t K, uint32_t N, uint32_t k2, uint8_t codebook,
                      const float *x, uint32_t ldx, float *y, uint32_t ldy, uint32_t T) {
    if (T == 0u || K == 0u || N == 0u) return;
    if ((K & 127u) != 0u || (N & 127u) != 0u || k2 < 2u || k2 > 16u) {
        throw std::invalid_argument("exl3::trellis_gemm_f32: invalid geometry or k2");
    }
    std::vector<float> x_rot(static_cast<size_t>(T) * K);
    trellis_pre_had128(x, ldx, suh, x_rot.data(), K, T);

    std::vector<float> y_rot(static_cast<size_t>(T) * N, 0.0f);
    trellis_mm_nslice(trellis, K, N, k2, codebook, x_rot.data(), y_rot.data(), T, 0u, N / 16u);
    trellis_post_had128(y_rot.data(), svh, y, ldy, N, T, false, nullptr);
}

}  // namespace maya::exl3
