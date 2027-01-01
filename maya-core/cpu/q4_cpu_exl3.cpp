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

#if defined(__GNUC__) || defined(__clang__)
#define Q4_EXL3_AVX512        __attribute__((target("avx512f,avx512bw,avx512vl")))
#define Q4_EXL3_AVX512_INLINE __attribute__((target("avx512f,avx512bw,avx512vl"), always_inline)) inline
#else
#define Q4_EXL3_AVX512
#define Q4_EXL3_AVX512_INLINE inline
#endif

constexpr uint32_t kMul1Const = 0x83DCD12Du;
constexpr float    kMul1Inv   = 0.00676727294921875f;  // f16(0x1eee)
constexpr float    kMul1Zero  = -3.453125f;            // 1024 * f16(0x1eee) + f16(0xc931)

// Low-permute zero-LUT index tables for K2=6 (3 bpw, W=24: 4 permutes/tile),
// K2=8 (4 bpw, W=32: 5 permutes/tile), K2=5 (2.5 bpw: 5 permutes/tile), K2=7 (3.5 bpw: 7 permutes/tile).
alignas(64) static constexpr int32_t kIx6_0[16]  = {0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21};
alignas(64) static constexpr int32_t kIx6_1[16]  = {1, 4, 7, 10, 13, 16, 19, 22, 1, 4, 7, 10, 13, 16, 19, 22};
alignas(64) static constexpr int32_t kIx6_2[16]  = {2, 5, 8, 11, 14, 17, 20, 23, 2, 5, 8, 11, 14, 17, 20, 23};
alignas(64) static constexpr int32_t kIx6_2r[16] = {23, 2, 5, 8, 11, 14, 17, 20, 23, 2, 5, 8, 11, 14, 17, 20};

alignas(64) static constexpr int32_t kIx5_01[16] = {19, 2, 4, 7, 9, 12, 14, 17,  0, 2, 5, 7, 10, 12, 15, 17};
alignas(64) static constexpr int32_t kIx5_12[16] = { 0, 2, 5, 7, 10, 12, 15, 17, 0, 3, 5, 8, 10, 13, 15, 18};
alignas(64) static constexpr int32_t kIx5_23[16] = { 0, 3, 5, 8, 10, 13, 15, 18, 1, 3, 6, 8, 11, 13, 16, 18};
alignas(64) static constexpr int32_t kIx5_34[16] = { 1, 3, 6, 8, 11, 13, 16, 18, 1, 4, 6, 9, 11, 14, 16, 19};
alignas(64) static constexpr int32_t kIx5_45[16] = { 1, 4, 6, 9, 11, 14, 16, 19, 2, 4, 7, 9, 12, 14, 17, 19};

alignas(64) static constexpr int32_t kIx7_01[16] = {27, 3, 6, 10, 13, 17, 20, 24, 0, 3, 7, 10, 14, 17, 21, 24};
alignas(64) static constexpr int32_t kIx7_12[16] = { 0, 3, 7, 10, 14, 17, 21, 24, 0, 4, 7, 11, 14, 18, 21, 25};
alignas(64) static constexpr int32_t kIx7_23[16] = { 0, 4, 7, 11, 14, 18, 21, 25, 1, 4, 8, 11, 15, 18, 22, 25};
alignas(64) static constexpr int32_t kIx7_34[16] = { 1, 4, 8, 11, 15, 18, 22, 25, 1, 5, 8, 12, 15, 19, 22, 26};
alignas(64) static constexpr int32_t kIx7_45[16] = { 1, 5, 8, 12, 15, 19, 22, 26, 2, 5, 9, 12, 16, 19, 23, 26};
alignas(64) static constexpr int32_t kIx7_56[16] = { 2, 5, 9, 12, 16, 19, 23, 26, 2, 6, 9, 13, 16, 20, 23, 27};
alignas(64) static constexpr int32_t kIx7_67[16] = { 2, 6, 9, 13, 16, 20, 23, 27, 3, 6, 10, 13, 17, 20, 24, 27};

alignas(64) static constexpr int32_t kIx8_0[16]  = {0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28};
alignas(64) static constexpr int32_t kIx8_1[16]  = {1, 5, 9, 13, 17, 21, 25, 29, 1, 5, 9, 13, 17, 21, 25, 29};
alignas(64) static constexpr int32_t kIx8_2[16]  = {2, 6, 10, 14, 18, 22, 26, 30, 2, 6, 10, 14, 18, 22, 26, 30};
alignas(64) static constexpr int32_t kIx8_3[16]  = {3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27, 31};
alignas(64) static constexpr int32_t kIx8_3r[16] = {31, 3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27};

// Byte-shuffle masks for K2=8 Port-5 shift offload: >>16 on lanes 0..7 (identity on 8..15), >>8 lo16, <<8 lo16.
alignas(64) static constexpr int8_t kSh8U[64] = {
    2,3,-1,-1, 6,7,-1,-1, 10,11,-1,-1, 14,15,-1,-1,
    2,3,-1,-1, 6,7,-1,-1, 10,11,-1,-1, 14,15,-1,-1,
    0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15,
    0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15
};
alignas(64) static constexpr int8_t kSh8R8[64] = {
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1,
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1,
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1,
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1
};
alignas(64) static constexpr int8_t kSh8L8[64] = {
    -1,0,-1,-1, -1,4,-1,-1, -1,8,-1,-1, -1,12,-1,-1,
    -1,0,-1,-1, -1,4,-1,-1, -1,8,-1,-1, -1,12,-1,-1,
    -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,
    -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1
};

#define Q4_EXL3_TERN_LO16(a, b) _mm512_ternarylogic_epi32((a), (b), low16, 0xA8)
#define Q4_EXL3_BSUM(v) _mm512_madd_epi16(_mm512_maddubs_epi16((v), ones8), ones16)
#define Q4_EXL3_BSUM_PAIR(sA, sB, fA, fB) do { \
        (fA) = _mm512_cvtepi32_ps(Q4_EXL3_BSUM(_mm512_mullo_epi32((sA), mult))); \
        (fB) = _mm512_cvtepi32_ps(Q4_EXL3_BSUM(_mm512_mullo_epi32((sB), mult))); \
    } while (0)

// Specialized AVX-512 F/BW mul1 tile unpackers for K2=5, 6, 7, 8 (exact r=0..15 FMA order).
template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k5_1(const uint32_t *w, const float *xkp, __m512 (&a)[TM]) {
    const auto &rm = get_trellis_row_map(5u);
    const __m512i mult   = _mm512_set1_epi32(static_cast<int>(kMul1Const));
    const __m512i ones8  = _mm512_set1_epi8(1);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i low16  = _mm512_set1_epi32(0xffff);
    const __m512i p0  = _mm512_loadu_si512(w);
    const __m512i p1  = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i *>(w + 16)));
    const __m512i q01 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx5_01)), p1);
    const __m512i q12 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx5_12)), p1);
    const __m512i q23 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx5_23)), p1);
    const __m512i q34 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx5_34)), p1);
    const __m512i q45 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx5_45)), p1);
    const __m512i q00 = _mm512_shuffle_i64x2(q01, q01, 0x44);
    const __m512i q11 = _mm512_shuffle_i64x2(q01, q01, 0xEE);
    const __m512i q22 = _mm512_shuffle_i64x2(q12, q12, 0xEE);
    const __m512i q33 = _mm512_shuffle_i64x2(q23, q23, 0xEE);
    const __m512i q44 = _mm512_shuffle_i64x2(q34, q34, 0xEE);
    const __m512i q55 = _mm512_shuffle_i64x2(q45, q45, 0xEE);
#define Q4_EXL3_K5_P(wa0, wb0, r0, wa1, wb1, r1) do { \
        const __m512i _st0 = Q4_EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb0), _mm512_load_si512(static_cast<const void *>(rm.sh[r0]))), \
            _mm512_sllv_epi32((wa0), _mm512_load_si512(static_cast<const void *>(rm.rsh[r0])))); \
        const __m512i _st1 = Q4_EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb1), _mm512_load_si512(static_cast<const void *>(rm.sh[r1]))), \
            _mm512_sllv_epi32((wa1), _mm512_load_si512(static_cast<const void *>(rm.rsh[r1])))); \
        __m512 _f0, _f1; \
        Q4_EXL3_BSUM_PAIR(_st0, _st1, _f0, _f1); \
        const float *_xr0 = xkp + (r0) * TM; \
        const float *_xr1 = xkp + (r1) * TM; \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    Q4_EXL3_K5_P(q00, q11, 0,  q00, q11, 1);
    Q4_EXL3_K5_P(q12, q22, 2,  q12, q23, 3);
    Q4_EXL3_K5_P(q23, q34, 4,  q23, q34, 5);
    Q4_EXL3_K5_P(q34, q45, 6,  q44, q55, 7);
    Q4_EXL3_K5_P(q01, q12, 8,  q01, q12, 9);
    Q4_EXL3_K5_P(q12, q23, 10, q12, q23, 11);
    Q4_EXL3_K5_P(q23, q34, 12, q33, q44, 13);
    Q4_EXL3_K5_P(q44, q55, 14, q45, q55, 15);
#undef Q4_EXL3_K5_P
}

template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k5_2(const uint32_t *wA, const uint32_t *wB, const float *xkp,
                                     __m512 (&aA)[TM], __m512 (&aB)[TM]) {
    tile_k5_1<TM>(wA, xkp, aA);
    tile_k5_1<TM>(wB, xkp, aB);
}

template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k7_1(const uint32_t *w, const float *xkp, __m512 (&a)[TM]) {
    const auto &rm = get_trellis_row_map(7u);
    const __m512i mult   = _mm512_set1_epi32(static_cast<int>(kMul1Const));
    const __m512i ones8  = _mm512_set1_epi8(1);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i low16  = _mm512_set1_epi32(0xffff);
    const __m512i p0  = _mm512_loadu_si512(w);
    const __m512i p1  = _mm512_maskz_loadu_epi32(static_cast<__mmask16>(0x0fffu), w + 16);
    const __m512i q01 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx7_01)), p1);
    const __m512i q12 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx7_12)), p1);
    const __m512i q23 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx7_23)), p1);
    const __m512i q34 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx7_34)), p1);
    const __m512i q45 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx7_45)), p1);
    const __m512i q56 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx7_56)), p1);
    const __m512i q67 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx7_67)), p1);
    const __m512i q55 = _mm512_shuffle_i64x2(q45, q45, 0xEE);
    const __m512i q77 = _mm512_shuffle_i64x2(q67, q67, 0xEE);
#define Q4_EXL3_K7_P(wa0, wb0, r0, wa1, wb1, r1) do { \
        const __m512i _st0 = Q4_EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb0), _mm512_load_si512(static_cast<const void *>(rm.sh[r0]))), \
            _mm512_sllv_epi32((wa0), _mm512_load_si512(static_cast<const void *>(rm.rsh[r0])))); \
        const __m512i _st1 = Q4_EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb1), _mm512_load_si512(static_cast<const void *>(rm.sh[r1]))), \
            _mm512_sllv_epi32((wa1), _mm512_load_si512(static_cast<const void *>(rm.rsh[r1])))); \
        __m512 _f0, _f1; \
        Q4_EXL3_BSUM_PAIR(_st0, _st1, _f0, _f1); \
        const float *_xr0 = xkp + (r0) * TM; \
        const float *_xr1 = xkp + (r1) * TM; \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    Q4_EXL3_K7_P(q01, q12, 0,  q01, q12, 1);
    Q4_EXL3_K7_P(q12, q23, 2,  q23, q34, 3);
    Q4_EXL3_K7_P(q34, q45, 4,  q34, q45, 5);
    Q4_EXL3_K7_P(q56, q67, 6,  q56, q67, 7);
    Q4_EXL3_K7_P(q01, q12, 8,  q01, q12, 9);
    Q4_EXL3_K7_P(q23, q34, 10, q23, q34, 11);
    Q4_EXL3_K7_P(q45, q55, 12, q45, q56, 13);
    Q4_EXL3_K7_P(q56, q67, 14, q67, q77, 15);
#undef Q4_EXL3_K7_P
}

template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k7_2(const uint32_t *wA, const uint32_t *wB, const float *xkp,
                                     __m512 (&aA)[TM], __m512 (&aB)[TM]) {
    tile_k7_1<TM>(wA, xkp, aA);
    tile_k7_1<TM>(wB, xkp, aB);
}

// K2=6 (3 bpw, W=24): 4 permutes/tile, 0 LUT/RowTab loads, immediate shifts, exact r=0..15 order.
template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k6_1(const uint32_t *w, const float *xkp, __m512 (&a)[TM]) {
    const __m512i mult   = _mm512_set1_epi32(static_cast<int>(kMul1Const));
    const __m512i ones8  = _mm512_set1_epi8(1);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i low16  = _mm512_set1_epi32(0xffff);
    const __m512i p0  = _mm512_loadu_si512(w);
    const __m512i p1  = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + 16)));
    const __m512i w0  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx6_0)),  p1);
    const __m512i w1  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx6_1)),  p1);
    const __m512i w2  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx6_2)),  p1);
    const __m512i w2r = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx6_2r)), p1);
    const __m512i u0  = _mm512_mask_srli_epi32(w0, 0x00FFu, w0, 12);
#define Q4_EXL3_S1P(st0, r0, st1, r1) do { \
        __m512 _f0, _f1; \
        Q4_EXL3_BSUM_PAIR((st0), (st1), _f0, _f1); \
        const float *_xr0 = xkp + (r0) * TM; \
        const float *_xr1 = xkp + (r1) * TM; \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u0, 17), _mm512_mask_slli_epi32(_mm512_slli_epi32(w2r, 3), 0xFF00u, w2r, 15)), 0,
                Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u0, 14), _mm512_maskz_slli_epi32(0x00FFu, w2r, 6)), 1);
    {
        const __m512i m01 = _mm512_mask_srli_epi32(w0, 0xFF00u, w1, 20);
        Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(m01, 5), _mm512_maskz_slli_epi32(0xFF00u, w0, 7)), 2,
                    Q4_EXL3_TERN_LO16(_mm512_srli_epi32(m01, 2), _mm512_maskz_slli_epi32(0xFF00u, w0, 10)), 3);
    }
    const __m512i u1  = _mm512_mask_srli_epi32(w1, 0x00FFu, w1, 12);
    const __m512i m12 = _mm512_mask_srli_epi32(w1, 0xFF00u, w2, 20);
    Q4_EXL3_S1P(_mm512_and_si512(_mm512_srli_epi32(u1, 1), low16), 4,
                Q4_EXL3_TERN_LO16(_mm512_srli_epi32(m12, 10), _mm512_maskz_slli_epi32(0xFF00u, w1, 2)), 5);
    const __m512i u2  = _mm512_mask_srli_epi32(w2, 0x00FFu, w2, 12);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u2, 9),  _mm512_maskz_slli_epi32(0x00FFu, w1, 11)), 6,
                Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u2, 6),  _mm512_maskz_slli_epi32(0x00FFu, w1, 14)), 7);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u0, 11), _mm512_maskz_slli_epi32(0x00FFu, w2r, 9)), 8,
                Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u0, 8),  _mm512_maskz_slli_epi32(0x00FFu, w2r, 12)), 9);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u1, 19), _mm512_mask_slli_epi32(_mm512_slli_epi32(w0, 1), 0xFF00u, w0, 13)), 10,
                Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u1, 16), _mm512_maskz_slli_epi32(0x00FFu, w0, 4)), 11);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(m12, 7), _mm512_maskz_slli_epi32(0xFF00u, w1, 5)), 12,
                Q4_EXL3_TERN_LO16(_mm512_srli_epi32(m12, 4), _mm512_maskz_slli_epi32(0xFF00u, w1, 8)), 13);
    Q4_EXL3_S1P(_mm512_and_si512(_mm512_srli_epi32(u2, 3), low16), 14,
                _mm512_and_si512(u2, low16), 15);
#undef Q4_EXL3_S1P
}

template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k6_2(const uint32_t *wA, const uint32_t *wB, const float *xkp,
                                     __m512 (&aA)[TM], __m512 (&aB)[TM]) {
    const __m512i mult   = _mm512_set1_epi32(static_cast<int>(kMul1Const));
    const __m512i ones8  = _mm512_set1_epi8(1);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i low16  = _mm512_set1_epi32(0xffff);
    const __m512i pA0 = _mm512_loadu_si512(wA);
    const __m512i pA1 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wA + 16)));
    const __m512i pB0 = _mm512_loadu_si512(wB);
    const __m512i pB1 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wB + 16)));
    const __m512i ix0  = _mm512_load_si512(static_cast<const void *>(kIx6_0));
    const __m512i ix1  = _mm512_load_si512(static_cast<const void *>(kIx6_1));
    const __m512i ix2  = _mm512_load_si512(static_cast<const void *>(kIx6_2));
    const __m512i ix2r = _mm512_load_si512(static_cast<const void *>(kIx6_2r));
    const __m512i A0  = _mm512_permutex2var_epi32(pA0, ix0,  pA1);
    const __m512i B0  = _mm512_permutex2var_epi32(pB0, ix0,  pB1);
    const __m512i A1  = _mm512_permutex2var_epi32(pA0, ix1,  pA1);
    const __m512i B1  = _mm512_permutex2var_epi32(pB0, ix1,  pB1);
    const __m512i A2  = _mm512_permutex2var_epi32(pA0, ix2,  pA1);
    const __m512i B2  = _mm512_permutex2var_epi32(pB0, ix2,  pB1);
    const __m512i A2r = _mm512_permutex2var_epi32(pA0, ix2r, pA1);
    const __m512i B2r = _mm512_permutex2var_epi32(pB0, ix2r, pB1);
    const __m512i uA0 = _mm512_mask_srli_epi32(A0, 0x00FFu, A0, 12);
    const __m512i uB0 = _mm512_mask_srli_epi32(B0, 0x00FFu, B0, 12);
#define Q4_EXL3_S2(sA, sB, r) do { \
        __m512 _fA, _fB; \
        Q4_EXL3_BSUM_PAIR((sA), (sB), _fA, _fB); \
        const float *_xr = xkp + (r) * TM; \
        for (int _i = 0; _i < TM; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 17), _mm512_mask_slli_epi32(_mm512_slli_epi32(A2r, 3), 0xFF00u, A2r, 15)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 17), _mm512_mask_slli_epi32(_mm512_slli_epi32(B2r, 3), 0xFF00u, B2r, 15)), 0);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 14), _mm512_maskz_slli_epi32(0x00FFu, A2r, 6)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 14), _mm512_maskz_slli_epi32(0x00FFu, B2r, 6)), 1);
    {
        const __m512i mA01 = _mm512_mask_srli_epi32(A0, 0xFF00u, A1, 20);
        const __m512i mB01 = _mm512_mask_srli_epi32(B0, 0xFF00u, B1, 20);
        Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mA01, 5), _mm512_maskz_slli_epi32(0xFF00u, A0, 7)),
                   Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mB01, 5), _mm512_maskz_slli_epi32(0xFF00u, B0, 7)), 2);
        Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mA01, 2), _mm512_maskz_slli_epi32(0xFF00u, A0, 10)),
                   Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mB01, 2), _mm512_maskz_slli_epi32(0xFF00u, B0, 10)), 3);
    }
    const __m512i uA1 = _mm512_mask_srli_epi32(A1, 0x00FFu, A1, 12);
    const __m512i uB1 = _mm512_mask_srli_epi32(B1, 0x00FFu, B1, 12);
    Q4_EXL3_S2(_mm512_and_si512(_mm512_srli_epi32(uA1, 1), low16),
               _mm512_and_si512(_mm512_srli_epi32(uB1, 1), low16), 4);
    const __m512i mA12 = _mm512_mask_srli_epi32(A1, 0xFF00u, A2, 20);
    const __m512i mB12 = _mm512_mask_srli_epi32(B1, 0xFF00u, B2, 20);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mA12, 10), _mm512_maskz_slli_epi32(0xFF00u, A1, 2)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mB12, 10), _mm512_maskz_slli_epi32(0xFF00u, B1, 2)), 5);
    const __m512i uA2 = _mm512_mask_srli_epi32(A2, 0x00FFu, A2, 12);
    const __m512i uB2 = _mm512_mask_srli_epi32(B2, 0x00FFu, B2, 12);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 9), _mm512_maskz_slli_epi32(0x00FFu, A1, 11)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 9), _mm512_maskz_slli_epi32(0x00FFu, B1, 11)), 6);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 6), _mm512_maskz_slli_epi32(0x00FFu, A1, 14)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 6), _mm512_maskz_slli_epi32(0x00FFu, B1, 14)), 7);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 11), _mm512_maskz_slli_epi32(0x00FFu, A2r, 9)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 11), _mm512_maskz_slli_epi32(0x00FFu, B2r, 9)), 8);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 8), _mm512_maskz_slli_epi32(0x00FFu, A2r, 12)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 8), _mm512_maskz_slli_epi32(0x00FFu, B2r, 12)), 9);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 19), _mm512_mask_slli_epi32(_mm512_slli_epi32(A0, 1), 0xFF00u, A0, 13)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 19), _mm512_mask_slli_epi32(_mm512_slli_epi32(B0, 1), 0xFF00u, B0, 13)), 10);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 16), _mm512_maskz_slli_epi32(0x00FFu, A0, 4)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 16), _mm512_maskz_slli_epi32(0x00FFu, B0, 4)), 11);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mA12, 7), _mm512_maskz_slli_epi32(0xFF00u, A1, 5)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mB12, 7), _mm512_maskz_slli_epi32(0xFF00u, B1, 5)), 12);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mA12, 4), _mm512_maskz_slli_epi32(0xFF00u, A1, 8)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(mB12, 4), _mm512_maskz_slli_epi32(0xFF00u, B1, 8)), 13);
    Q4_EXL3_S2(_mm512_and_si512(_mm512_srli_epi32(uA2, 3), low16),
               _mm512_and_si512(_mm512_srli_epi32(uB2, 3), low16), 14);
    Q4_EXL3_S2(_mm512_and_si512(uA2, low16),
               _mm512_and_si512(uB2, low16), 15);
#undef Q4_EXL3_S2
}

// K2=8 (4 bpw, W=32): 5 permutes/tile, 0 LUT/RowTab loads, vpshufb shift offload, exact r=0..15 order.
template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k8_1(const uint32_t *w, const float *xkp, __m512 (&a)[TM]) {
    const __m512i mult   = _mm512_set1_epi32(static_cast<int>(kMul1Const));
    const __m512i ones8  = _mm512_set1_epi8(1);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i low16  = _mm512_set1_epi32(0xffff);
    const __m512i p0   = _mm512_loadu_si512(w), p1 = _mm512_loadu_si512(w + 16);
    const __m512i w0   = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx8_0)),  p1);
    const __m512i w1   = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx8_1)),  p1);
    const __m512i w2   = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx8_2)),  p1);
    const __m512i w3   = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx8_3)),  p1);
    const __m512i w3r  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(static_cast<const void *>(kIx8_3r)), p1);
    const __m512i shU  = _mm512_load_si512(static_cast<const void *>(kSh8U));
    const __m512i shR8 = _mm512_load_si512(static_cast<const void *>(kSh8R8));
    const __m512i shL8 = _mm512_load_si512(static_cast<const void *>(kSh8L8));
    const __m512i u0   = _mm512_shuffle_epi8(w0, shU);
    const __m512i u1   = _mm512_shuffle_epi8(w1, shU);
    const __m512i u2   = _mm512_shuffle_epi8(w2, shU);
    const __m512i u3   = _mm512_shuffle_epi8(w3, shU);
#define Q4_EXL3_S1P(st0, r0, st1, r1) do { \
        __m512 _f0, _f1; \
        Q4_EXL3_BSUM_PAIR((st0), (st1), _f0, _f1); \
        const float *_xr0 = xkp + (r0) * TM; \
        const float *_xr1 = xkp + (r1) * TM; \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < TM; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u0, 12), _mm512_maskz_slli_epi32(0x00FFu, w3r, 4)), 0,
                _mm512_or_si512(_mm512_shuffle_epi8(u0, shR8), _mm512_shuffle_epi8(w3r, shL8)), 1);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u1, 12), _mm512_maskz_slli_epi32(0x00FFu, w0,  4)), 2,
                _mm512_or_si512(_mm512_shuffle_epi8(u1, shR8), _mm512_shuffle_epi8(w0,  shL8)), 3);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u2, 12), _mm512_maskz_slli_epi32(0x00FFu, w1,  4)), 4,
                _mm512_or_si512(_mm512_shuffle_epi8(u2, shR8), _mm512_shuffle_epi8(w1,  shL8)), 5);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u3, 12), _mm512_maskz_slli_epi32(0x00FFu, w2,  4)), 6,
                _mm512_or_si512(_mm512_shuffle_epi8(u3, shR8), _mm512_shuffle_epi8(w2,  shL8)), 7);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u0, 4),  _mm512_maskz_slli_epi32(0x00FFu, w3r, 12)), 8,
                _mm512_and_si512(u0, low16), 9);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u1, 4),  _mm512_maskz_slli_epi32(0x00FFu, w0,  12)), 10,
                _mm512_and_si512(u1, low16), 11);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u2, 4),  _mm512_maskz_slli_epi32(0x00FFu, w1,  12)), 12,
                _mm512_and_si512(u2, low16), 13);
    Q4_EXL3_S1P(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(u3, 4),  _mm512_maskz_slli_epi32(0x00FFu, w2,  12)), 14,
                _mm512_and_si512(u3, low16), 15);
#undef Q4_EXL3_S1P
}

template <int TM>
Q4_EXL3_AVX512_INLINE void tile_k8_2(const uint32_t *wA, const uint32_t *wB, const float *xkp,
                                     __m512 (&aA)[TM], __m512 (&aB)[TM]) {
    const __m512i mult   = _mm512_set1_epi32(static_cast<int>(kMul1Const));
    const __m512i ones8  = _mm512_set1_epi8(1);
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i low16  = _mm512_set1_epi32(0xffff);
    const __m512i pA0 = _mm512_loadu_si512(wA), pA1 = _mm512_loadu_si512(wA + 16);
    const __m512i pB0 = _mm512_loadu_si512(wB), pB1 = _mm512_loadu_si512(wB + 16);
    const __m512i ix0  = _mm512_load_si512(static_cast<const void *>(kIx8_0));
    const __m512i ix1  = _mm512_load_si512(static_cast<const void *>(kIx8_1));
    const __m512i ix2  = _mm512_load_si512(static_cast<const void *>(kIx8_2));
    const __m512i ix3  = _mm512_load_si512(static_cast<const void *>(kIx8_3));
    const __m512i ix3r = _mm512_load_si512(static_cast<const void *>(kIx8_3r));
    const __m512i A0  = _mm512_permutex2var_epi32(pA0, ix0,  pA1);
    const __m512i B0  = _mm512_permutex2var_epi32(pB0, ix0,  pB1);
    const __m512i A1  = _mm512_permutex2var_epi32(pA0, ix1,  pA1);
    const __m512i B1  = _mm512_permutex2var_epi32(pB0, ix1,  pB1);
    const __m512i A2  = _mm512_permutex2var_epi32(pA0, ix2,  pA1);
    const __m512i B2  = _mm512_permutex2var_epi32(pB0, ix2,  pB1);
    const __m512i A3  = _mm512_permutex2var_epi32(pA0, ix3,  pA1);
    const __m512i B3  = _mm512_permutex2var_epi32(pB0, ix3,  pB1);
    const __m512i A3r = _mm512_permutex2var_epi32(pA0, ix3r, pA1);
    const __m512i B3r = _mm512_permutex2var_epi32(pB0, ix3r, pB1);
    const __m512i shU  = _mm512_load_si512(static_cast<const void *>(kSh8U));
    const __m512i shR8 = _mm512_load_si512(static_cast<const void *>(kSh8R8));
    const __m512i shL8 = _mm512_load_si512(static_cast<const void *>(kSh8L8));
    const __m512i uA0 = _mm512_shuffle_epi8(A0, shU);
    const __m512i uB0 = _mm512_shuffle_epi8(B0, shU);
    const __m512i uA1 = _mm512_shuffle_epi8(A1, shU);
    const __m512i uB1 = _mm512_shuffle_epi8(B1, shU);
    const __m512i uA2 = _mm512_shuffle_epi8(A2, shU);
    const __m512i uB2 = _mm512_shuffle_epi8(B2, shU);
    const __m512i uA3 = _mm512_shuffle_epi8(A3, shU);
    const __m512i uB3 = _mm512_shuffle_epi8(B3, shU);
#define Q4_EXL3_S2(sA, sB, r) do { \
        __m512 _fA, _fB; \
        Q4_EXL3_BSUM_PAIR((sA), (sB), _fA, _fB); \
        const float *_xr = xkp + (r) * TM; \
        for (int _i = 0; _i < TM; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 12), _mm512_maskz_slli_epi32(0x00FFu, A3r, 4)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 12), _mm512_maskz_slli_epi32(0x00FFu, B3r, 4)), 0);
    Q4_EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA0, shR8), _mm512_shuffle_epi8(A3r, shL8)),
               _mm512_or_si512(_mm512_shuffle_epi8(uB0, shR8), _mm512_shuffle_epi8(B3r, shL8)), 1);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 12), _mm512_maskz_slli_epi32(0x00FFu, A0,  4)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 12), _mm512_maskz_slli_epi32(0x00FFu, B0,  4)), 2);
    Q4_EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA1, shR8), _mm512_shuffle_epi8(A0,  shL8)),
               _mm512_or_si512(_mm512_shuffle_epi8(uB1, shR8), _mm512_shuffle_epi8(B0,  shL8)), 3);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 12), _mm512_maskz_slli_epi32(0x00FFu, A1,  4)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 12), _mm512_maskz_slli_epi32(0x00FFu, B1,  4)), 4);
    Q4_EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA2, shR8), _mm512_shuffle_epi8(A1,  shL8)),
               _mm512_or_si512(_mm512_shuffle_epi8(uB2, shR8), _mm512_shuffle_epi8(B1,  shL8)), 5);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA3, 12), _mm512_maskz_slli_epi32(0x00FFu, A2,  4)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB3, 12), _mm512_maskz_slli_epi32(0x00FFu, B2,  4)), 6);
    Q4_EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA3, shR8), _mm512_shuffle_epi8(A2,  shL8)),
               _mm512_or_si512(_mm512_shuffle_epi8(uB3, shR8), _mm512_shuffle_epi8(B2,  shL8)), 7);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 4),  _mm512_maskz_slli_epi32(0x00FFu, A3r, 12)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 4),  _mm512_maskz_slli_epi32(0x00FFu, B3r, 12)), 8);
    Q4_EXL3_S2(_mm512_and_si512(uA0, low16), _mm512_and_si512(uB0, low16), 9);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 4),  _mm512_maskz_slli_epi32(0x00FFu, A0,  12)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 4),  _mm512_maskz_slli_epi32(0x00FFu, B0,  12)), 10);
    Q4_EXL3_S2(_mm512_and_si512(uA1, low16), _mm512_and_si512(uB1, low16), 11);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 4),  _mm512_maskz_slli_epi32(0x00FFu, A1,  12)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 4),  _mm512_maskz_slli_epi32(0x00FFu, B1,  12)), 12);
    Q4_EXL3_S2(_mm512_and_si512(uA2, low16), _mm512_and_si512(uB2, low16), 13);
    Q4_EXL3_S2(Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uA3, 4),  _mm512_maskz_slli_epi32(0x00FFu, A2,  12)),
               Q4_EXL3_TERN_LO16(_mm512_srli_epi32(uB3, 4),  _mm512_maskz_slli_epi32(0x00FFu, B2,  12)), 14);
    Q4_EXL3_S2(_mm512_and_si512(uA3, low16), _mm512_and_si512(uB3, low16), 15);
#undef Q4_EXL3_S2
}

#undef Q4_EXL3_TERN_LO16
#undef Q4_EXL3_BSUM
#undef Q4_EXL3_BSUM_PAIR

// Split-K sequential row-major streaming AVX-512 kernel for specialized K2 in {5, 6, 7, 8} mul1.
// Streams trellis rows sequentially in memory order (ks outer, contiguous tc inner), keeping
// accumulators hot in L1d and saturating dual-socket DRAM bandwidth (~90 GB/s on Xeon 6152).
template <int K2, int TM>
Q4_EXL3_AVX512 void rows_avx512_spec_kslice(const uint32_t *trellis, uint32_t N_tiles,
                                            const float *x_rot, uint32_t x_ld,
                                            float *y_acc, uint32_t y_ld,
                                            uint32_t ks_begin, uint32_t ks_end,
                                            uint32_t tc_begin, uint32_t tc_end,
                                            bool raw_mul1_accum, bool x_kslice_local) {
    constexpr uint32_t W = 4u * static_cast<uint32_t>(K2);
    const size_t row_words = static_cast<size_t>(N_tiles) * W;
    const uint32_t span = tc_end - tc_begin;

    if constexpr (TM == 1) {
        (void) x_ld;
        (void) y_ld;
        // Outer L1d tile of 384 N-tiles (= 24 KB); single iteration for all DS4 shapes (N <= 5120 -> <= 320 tiles).
        constexpr uint32_t TB1 = 384u;
        for (uint32_t tb = tc_begin; tb < tc_end; tb += TB1) {
            const uint32_t tb1   = std::min(tb + TB1, tc_end);
            const uint32_t tspan = tb1 - tb;
            float *y_base = y_acc + static_cast<size_t>(tb - tc_begin) * 16u;
            for (uint32_t lt = 0u; lt < tspan; ++lt) {
                _mm512_storeu_ps(y_base + static_cast<size_t>(lt) * 16u, _mm512_setzero_ps());
            }
            const uint32_t *row = trellis + static_cast<size_t>(ks_begin) * row_words;
            for (uint32_t ks = ks_begin; ks < ks_end; ++ks, row += row_words) {
                const uint32_t xks = x_kslice_local ? (ks - ks_begin) : ks;
                const float   *xkp = x_rot + static_cast<size_t>(xks) * 16u;
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(xkp) : : "memory");
#endif
                uint32_t lt = 0u;
                for (; lt + 1u < tspan; lt += 2u) {
                    const uint32_t t = tb + lt;
                    const uint32_t *wA = row + static_cast<size_t>(t) * W;
                    const uint32_t *wB = wA + W;
                    const uint32_t *pf = nullptr;
                    if (lt + 16u < tspan) {
                        pf = wA + 16u * W;
                    } else if (tspan >= 16u && ks + 1u < ks_end) {
                        pf = row + row_words + static_cast<size_t>(tb + lt + 16u - tspan) * W;
                    } else if (tspan < 16u && ks + 2u < ks_end) {
                        pf = row + 2u * row_words + static_cast<size_t>(t) * W;
                    }
                    if (pf != nullptr) {
                        for (uint32_t l = 0u; l < 2u * W * 4u; l += 64u) {
                            _mm_prefetch(reinterpret_cast<const char *>(pf) + l, _MM_HINT_T0);
                        }
                    }
                    __m512 aA[1] = {_mm512_loadu_ps(y_base + static_cast<size_t>(lt) * 16u)};
                    __m512 aB[1] = {_mm512_loadu_ps(y_base + static_cast<size_t>(lt + 1u) * 16u)};
                    if constexpr (K2 == 5)      tile_k5_2<1>(wA, wB, xkp, aA, aB);
                    else if constexpr (K2 == 6) tile_k6_2<1>(wA, wB, xkp, aA, aB);
                    else if constexpr (K2 == 7) tile_k7_2<1>(wA, wB, xkp, aA, aB);
                    else                        tile_k8_2<1>(wA, wB, xkp, aA, aB);
                    _mm512_storeu_ps(y_base + static_cast<size_t>(lt) * 16u, aA[0]);
                    _mm512_storeu_ps(y_base + static_cast<size_t>(lt + 1u) * 16u, aB[0]);
                }
                for (; lt < tspan; ++lt) {
                    const uint32_t t = tb + lt;
                    const uint32_t *w = row + static_cast<size_t>(t) * W;
                    __m512 a[1] = {_mm512_loadu_ps(y_base + static_cast<size_t>(lt) * 16u)};
                    if constexpr (K2 == 5)      tile_k5_1<1>(w, xkp, a);
                    else if constexpr (K2 == 6) tile_k6_1<1>(w, xkp, a);
                    else if constexpr (K2 == 7) tile_k7_1<1>(w, xkp, a);
                    else                        tile_k8_1<1>(w, xkp, a);
                    _mm512_storeu_ps(y_base + static_cast<size_t>(lt) * 16u, a[0]);
                }
            }
        }
        if (!raw_mul1_accum) {
            float x_sum = 0.0f;
            const uint32_t xk0 = x_kslice_local ? 0u : (ks_begin * 16u);
            const uint32_t nk  = (ks_end - ks_begin) * 16u;
            for (uint32_t k = 0u; k < nk; ++k) x_sum += x_rot[xk0 + k];
            const __m512 v_sc   = _mm512_set1_ps(kMul1Inv);
            const __m512 v_bias = _mm512_set1_ps(x_sum * kMul1Zero);
            for (uint32_t lt = 0u; lt < span; ++lt) {
                float *yp = y_acc + static_cast<size_t>(lt) * 16u;
                _mm512_storeu_ps(yp, _mm512_fmadd_ps(_mm512_loadu_ps(yp), v_sc, v_bias));
            }
        }
        return;
    } else {
        // L1-resident column tiling for TM >= 2: keeps lacc[TB][TM][16] (<= 8 KB) hot in L1d
        // across all ks slices and stores to y_acc once at the end (exact ks=ks_begin..ks_end-1 order).
        constexpr uint32_t TB = (TM <= 2) ? 32u : 16u;
        alignas(64) float xk_all[16][16][TM];
        alignas(64) float lacc[TB][TM][16];
        float x_bias[TM];
        if (!raw_mul1_accum) {
            const uint32_t xk0 = x_kslice_local ? 0u : (ks_begin * 16u);
            const uint32_t nk  = (ks_end - ks_begin) * 16u;
            for (int m = 0; m < TM; ++m) {
                float s = 0.0f;
                const float *xm = x_rot + static_cast<size_t>(m) * x_ld + xk0;
                for (uint32_t k = 0u; k < nk; ++k) s += xm[k];
                x_bias[m] = s * kMul1Zero;
            }
        }
        const __m512 v_sc = _mm512_set1_ps(kMul1Inv);
        for (uint32_t tb = tc_begin; tb < tc_end; tb += TB) {
            const uint32_t tb1 = std::min(tb + TB, tc_end);
            const uint32_t tn  = tb1 - tb;
            for (uint32_t lt = 0u; lt < tn; ++lt) {
                for (int m = 0; m < TM; ++m) _mm512_store_ps(lacc[lt][m], _mm512_setzero_ps());
            }
            for (uint32_t ks_b = ks_begin; ks_b < ks_end; ks_b += 16u) {
                const uint32_t ks_e = std::min(ks_b + 16u, ks_end);
                const uint32_t nks  = ks_e - ks_b;
                for (uint32_t k = 0u; k < nks; ++k) {
                    const uint32_t xks = x_kslice_local ? (ks_b + k - ks_begin) : (ks_b + k);
                    for (int m = 0; m < TM; ++m) {
                        const float *xm = x_rot + static_cast<size_t>(m) * x_ld + static_cast<size_t>(xks) * 16u;
                        for (uint32_t r = 0u; r < 16u; ++r) xk_all[k][r][m] = xm[r];
                    }
                }
                const uint32_t *rptr = trellis + static_cast<size_t>(ks_b) * row_words;
                for (uint32_t k = 0u; k < nks; ++k, rptr += row_words) {
                    const float *xkp = &xk_all[k][0][0];
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(xkp) : : "memory");
#endif
                    for (uint32_t lt = 0u; lt < tn; ++lt) {
                        const uint32_t t = tb + lt;
                        const uint32_t *w = rptr + static_cast<size_t>(t) * W;
                        const uint32_t *pf = nullptr;
                        if (lt + 8u < tn) {
                            pf = w + 8u * W;
                        } else if (tn >= 8u && k + 1u < nks) {
                            pf = rptr + row_words + static_cast<size_t>(tb + lt + 8u - tn) * W;
                        }
                        if (pf != nullptr) {
                            for (uint32_t l = 0u; l < W * 4u; l += 64u) {
                                _mm_prefetch(reinterpret_cast<const char *>(pf) + l, _MM_HINT_T0);
                            }
                        }
                        __m512 a[TM];
                        for (int m = 0; m < TM; ++m) a[m] = _mm512_load_ps(lacc[lt][m]);
                        if constexpr (K2 == 5)      tile_k5_1<TM>(w, xkp, a);
                        else if constexpr (K2 == 6) tile_k6_1<TM>(w, xkp, a);
                        else if constexpr (K2 == 7) tile_k7_1<TM>(w, xkp, a);
                        else                        tile_k8_1<TM>(w, xkp, a);
                        for (int m = 0; m < TM; ++m) _mm512_store_ps(lacc[lt][m], a[m]);
                    }
                }
            }
            for (uint32_t lt = 0u; lt < tn; ++lt) {
                const size_t col_off = static_cast<size_t>(tb - tc_begin + lt) * 16u;
                for (int m = 0; m < TM; ++m) {
                    __m512 v = _mm512_load_ps(lacc[lt][m]);
                    if (!raw_mul1_accum) {
                        v = _mm512_fmadd_ps(v, v_sc, _mm512_set1_ps(x_bias[m]));
                    }
                    _mm512_storeu_ps(y_acc + static_cast<size_t>(m) * y_ld + col_off, v);
                }
            }
        }
    }
}

// Generic sequential row-major AVX-512 kernel for other k2 <= 8 or non-mul1 codebooks.
template <int TM, bool IS_MUL1>
Q4_EXL3_AVX512 void rows_avx512_generic_kslice(const uint8_t *trellis, uint32_t N_tiles,
                                               uint32_t k2, uint8_t codebook,
                                               const float *x_rot, uint32_t x_ld,
                                               float *y_acc, uint32_t y_ld,
                                               uint32_t ks_begin, uint32_t ks_end,
                                               uint32_t tc_begin, uint32_t tc_end,
                                               bool raw_mul1_accum, bool x_kslice_local) {
    const uint32_t W            = 4u * k2;
    const size_t   tile_bytes_w = static_cast<size_t>(W) * sizeof(uint32_t);
    const size_t   row_stride_b = static_cast<size_t>(N_tiles) * tile_bytes_w;
    const auto    &rm           = get_trellis_row_map(k2);
    const uint32_t span         = tc_end - tc_begin;

    const __mmask16 lo_mask = (W >= 16u) ? static_cast<__mmask16>(0xffffu)
                                         : static_cast<__mmask16>((1u << W) - 1u);
    const __mmask16 hi_mask = (W > 16u) ? ((W >= 32u) ? static_cast<__mmask16>(0xffffu)
                                                      : static_cast<__mmask16>((1u << (W - 16u)) - 1u))
                                        : static_cast<__mmask16>(0u);
    const __m512i c_ffff = _mm512_set1_epi32(0xffff);

    for (int m = 0; m < TM; ++m) {
        float *ym = y_acc + static_cast<size_t>(m) * y_ld;
        for (uint32_t lt = 0u; lt < span; ++lt) {
            _mm512_storeu_ps(ym + static_cast<size_t>(lt) * 16u, _mm512_setzero_ps());
        }
    }

    const uint8_t *row = trellis + static_cast<size_t>(ks_begin) * row_stride_b;
    alignas(64) float xp[16][TM];
    for (uint32_t ks = ks_begin; ks < ks_end; ++ks, row += row_stride_b) {
        const uint32_t xks = x_kslice_local ? (ks - ks_begin) : ks;
        for (int m = 0; m < TM; ++m) {
            const float *xm = x_rot + static_cast<size_t>(m) * x_ld + static_cast<size_t>(xks) * 16u;
            for (uint32_t r = 0u; r < 16u; ++r) xp[r][m] = xm[r];
        }
        for (uint32_t lt = 0u; lt < span; ++lt) {
            const uint32_t tc = tc_begin + lt;
            const uint8_t *tp = row + static_cast<size_t>(tc) * tile_bytes_w;
            if (lt + 8u < span) {
                _mm_prefetch(reinterpret_cast<const char *>(tp + 8u * tile_bytes_w), _MM_HINT_T0);
            }
            const __m512i zlo = _mm512_maskz_loadu_epi32(lo_mask, tp);
            const __m512i zhi = hi_mask ? _mm512_maskz_loadu_epi32(hi_mask, tp + 64) : _mm512_setzero_si512();
            __m512 acc[TM];
            for (int m = 0; m < TM; ++m) acc[m] = _mm512_loadu_ps(y_acc + static_cast<size_t>(m) * y_ld + static_cast<size_t>(lt) * 16u);
            for (uint32_t r = 0u; r < 16u; ++r) {
                const __m512i v0 = _mm512_permutex2var_epi32(zlo, _mm512_load_si512(rm.i0[r]), zhi);
                const __m512i v1 = _mm512_permutex2var_epi32(zlo, _mm512_load_si512(rm.i1[r]), zhi);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(v1, _mm512_load_si512(rm.sh[r])),
                                    _mm512_sllv_epi32(v0, _mm512_load_si512(rm.rsh[r]))),
                    c_ffff);
                const __m512 wf = IS_MUL1 ? decode_mul1_sum_f32_avx512(st)
                                          : decode_state16_avx512_t<false>(st, codebook);
                for (int m = 0; m < TM; ++m) {
                    acc[m] = _mm512_fmadd_ps(_mm512_set1_ps(xp[r][m]), wf, acc[m]);
                }
            }
            for (int m = 0; m < TM; ++m) _mm512_storeu_ps(y_acc + static_cast<size_t>(m) * y_ld + static_cast<size_t>(lt) * 16u, acc[m]);
        }
    }
    if constexpr (IS_MUL1) {
        if (!raw_mul1_accum) {
            const uint32_t xk0 = x_kslice_local ? 0u : (ks_begin * 16u);
            const uint32_t nk  = (ks_end - ks_begin) * 16u;
            const __m512 v_sc  = _mm512_set1_ps(kMul1Inv);
            for (int m = 0; m < TM; ++m) {
                float s = 0.0f;
                const float *xm = x_rot + static_cast<size_t>(m) * x_ld + xk0;
                for (uint32_t k = 0u; k < nk; ++k) s += xm[k];
                const __m512 v_bias = _mm512_set1_ps(s * kMul1Zero);
                float *ym = y_acc + static_cast<size_t>(m) * y_ld;
                for (uint32_t lt = 0u; lt < span; ++lt) {
                    float *yp = ym + static_cast<size_t>(lt) * 16u;
                    _mm512_storeu_ps(yp, _mm512_fmadd_ps(_mm512_loadu_ps(yp), v_sc, v_bias));
                }
            }
        }
    }
}

template <int K2>
Q4_EXL3_AVX512 void dispatch_rows_avx512_spec(const uint32_t *trellis, uint32_t N_tiles,
                                              const float *x_rot, uint32_t x_ld,
                                              float *y_acc, uint32_t y_ld, uint32_t T,
                                              uint32_t ks_begin, uint32_t ks_end,
                                              uint32_t tc_begin, uint32_t tc_end,
                                              bool raw_mul1_accum, bool x_kslice_local) {
    uint32_t t0 = 0u;
    while (t0 < T) {
        const uint32_t c = std::min<uint32_t>(8u, T - t0);
        const float *xb = x_rot + static_cast<size_t>(t0) * x_ld;
        float       *yb = y_acc + static_cast<size_t>(t0) * y_ld;
        switch (c) {
        case 1u: rows_avx512_spec_kslice<K2, 1>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        case 2u: rows_avx512_spec_kslice<K2, 2>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        case 3u: rows_avx512_spec_kslice<K2, 3>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        case 4u: rows_avx512_spec_kslice<K2, 4>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        case 5u: rows_avx512_spec_kslice<K2, 5>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        case 6u: rows_avx512_spec_kslice<K2, 6>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        case 7u: rows_avx512_spec_kslice<K2, 7>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        default: rows_avx512_spec_kslice<K2, 8>(trellis, N_tiles, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local); break;
        }
        t0 += c;
    }
}

Q4_EXL3_AVX512 void trellis_mm_rows_kslice_avx512_w32(const uint8_t *trellis, uint32_t N_tiles,
                                                      uint32_t k2, uint8_t codebook,
                                                      const float *x_rot, uint32_t x_ld,
                                                      float *y_acc, uint32_t y_ld, uint32_t T,
                                                      uint32_t ks_begin, uint32_t ks_end,
                                                      uint32_t tc_begin, uint32_t tc_end,
                                                      bool raw_mul1_accum, bool x_kslice_local) {
    const bool is_mul1 = (codebook == 2u);
    if (is_mul1) {
        const uint32_t *w = reinterpret_cast<const uint32_t *>(trellis);
        if (k2 == 6u) {
            dispatch_rows_avx512_spec<6>(w, N_tiles, x_rot, x_ld, y_acc, y_ld, T, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            return;
        }
        if (k2 == 8u) {
            dispatch_rows_avx512_spec<8>(w, N_tiles, x_rot, x_ld, y_acc, y_ld, T, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            return;
        }
        if (k2 == 7u) {
            dispatch_rows_avx512_spec<7>(w, N_tiles, x_rot, x_ld, y_acc, y_ld, T, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            return;
        }
        if (k2 == 5u) {
            dispatch_rows_avx512_spec<5>(w, N_tiles, x_rot, x_ld, y_acc, y_ld, T, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            return;
        }
    }
    uint32_t t0 = 0u;
    while (t0 < T) {
        const uint32_t rem = T - t0;
        const float *xb = x_rot + static_cast<size_t>(t0) * x_ld;
        float       *yb = y_acc + static_cast<size_t>(t0) * y_ld;
        if (rem >= 8u) {
            if (is_mul1) rows_avx512_generic_kslice<8, true>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            else         rows_avx512_generic_kslice<8, false>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            t0 += 8u;
        } else if (rem >= 4u) {
            if (is_mul1) rows_avx512_generic_kslice<4, true>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            else         rows_avx512_generic_kslice<4, false>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            t0 += 4u;
        } else if (rem >= 2u) {
            if (is_mul1) rows_avx512_generic_kslice<2, true>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            else         rows_avx512_generic_kslice<2, false>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            t0 += 2u;
        } else {
            if (is_mul1) rows_avx512_generic_kslice<1, true>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            else         rows_avx512_generic_kslice<1, false>(trellis, N_tiles, k2, codebook, xb, x_ld, yb, y_ld, ks_begin, ks_end, tc_begin, tc_end, raw_mul1_accum, x_kslice_local);
            t0 += 1u;
        }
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

Q4_EXL3_AVX512 float trellis_pre_had128_block_avx512(const float *x_128, const uint16_t *suh_128, float *x_rot_128) {
    __m512 z0 = _mm512_loadu_ps(x_128 + 0);   __m512 z1 = _mm512_loadu_ps(x_128 + 16);
    __m512 z2 = _mm512_loadu_ps(x_128 + 32);  __m512 z3 = _mm512_loadu_ps(x_128 + 48);
    __m512 z4 = _mm512_loadu_ps(x_128 + 64);  __m512 z5 = _mm512_loadu_ps(x_128 + 80);
    __m512 z6 = _mm512_loadu_ps(x_128 + 96);  __m512 z7 = _mm512_loadu_ps(x_128 + 112);
    if (suh_128 != nullptr) {
        z0 = _mm512_mul_ps(z0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 0))));
        z1 = _mm512_mul_ps(z1, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 16))));
        z2 = _mm512_mul_ps(z2, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 32))));
        z3 = _mm512_mul_ps(z3, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 48))));
        z4 = _mm512_mul_ps(z4, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 64))));
        z5 = _mm512_mul_ps(z5, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 80))));
        z6 = _mm512_mul_ps(z6, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 96))));
        z7 = _mm512_mul_ps(z7, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(suh_128 + 112))));
    }
    fwht128_zmm8(z0, z1, z2, z3, z4, z5, z6, z7);
    z0 = f32_round_f16_zmm(z0); z1 = f32_round_f16_zmm(z1);
    z2 = f32_round_f16_zmm(z2); z3 = f32_round_f16_zmm(z3);
    z4 = f32_round_f16_zmm(z4); z5 = f32_round_f16_zmm(z5);
    z6 = f32_round_f16_zmm(z6); z7 = f32_round_f16_zmm(z7);
    _mm512_storeu_ps(x_rot_128 + 0,   z0); _mm512_storeu_ps(x_rot_128 + 16,  z1);
    _mm512_storeu_ps(x_rot_128 + 32,  z2); _mm512_storeu_ps(x_rot_128 + 48,  z3);
    _mm512_storeu_ps(x_rot_128 + 64,  z4); _mm512_storeu_ps(x_rot_128 + 80,  z5);
    _mm512_storeu_ps(x_rot_128 + 96,  z6); _mm512_storeu_ps(x_rot_128 + 112, z7);
    const __m512 s01 = _mm512_add_ps(z0, z1);
    const __m512 s23 = _mm512_add_ps(z2, z3);
    const __m512 s45 = _mm512_add_ps(z4, z5);
    const __m512 s67 = _mm512_add_ps(z6, z7);
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s01, s23), _mm512_add_ps(s45, s67)));
}

Q4_EXL3_AVX512 void trellis_reduce_sum128_avx512(const float *base, size_t stride, uint32_t count, float *out_128) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
    for (uint32_t q = 0u; q < count; ++q) {
        const float *p = base + static_cast<size_t>(q) * stride;
        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(p + 0));
        a1 = _mm512_add_ps(a1, _mm512_loadu_ps(p + 16));
        a2 = _mm512_add_ps(a2, _mm512_loadu_ps(p + 32));
        a3 = _mm512_add_ps(a3, _mm512_loadu_ps(p + 48));
        a4 = _mm512_add_ps(a4, _mm512_loadu_ps(p + 64));
        a5 = _mm512_add_ps(a5, _mm512_loadu_ps(p + 80));
        a6 = _mm512_add_ps(a6, _mm512_loadu_ps(p + 96));
        a7 = _mm512_add_ps(a7, _mm512_loadu_ps(p + 112));
    }
    _mm512_storeu_ps(out_128 + 0,   a0); _mm512_storeu_ps(out_128 + 16,  a1);
    _mm512_storeu_ps(out_128 + 32,  a2); _mm512_storeu_ps(out_128 + 48,  a3);
    _mm512_storeu_ps(out_128 + 64,  a4); _mm512_storeu_ps(out_128 + 80,  a5);
    _mm512_storeu_ps(out_128 + 96,  a6); _mm512_storeu_ps(out_128 + 112, a7);
}

Q4_EXL3_AVX512 void trellis_post_had128_band_avx512(const float *acc_128, bool mul1_scale, float x_sum,
                                                    const uint16_t *svh_128, float *y_128) {
    __m512 z0 = _mm512_loadu_ps(acc_128 + 0);   __m512 z1 = _mm512_loadu_ps(acc_128 + 16);
    __m512 z2 = _mm512_loadu_ps(acc_128 + 32);  __m512 z3 = _mm512_loadu_ps(acc_128 + 48);
    __m512 z4 = _mm512_loadu_ps(acc_128 + 64);  __m512 z5 = _mm512_loadu_ps(acc_128 + 80);
    __m512 z6 = _mm512_loadu_ps(acc_128 + 96);  __m512 z7 = _mm512_loadu_ps(acc_128 + 112);
    if (mul1_scale) {
        const __m512 v_sc   = _mm512_set1_ps(kMul1Inv);
        const __m512 v_bias = _mm512_set1_ps(x_sum * kMul1Zero);
        z0 = _mm512_fmadd_ps(z0, v_sc, v_bias); z1 = _mm512_fmadd_ps(z1, v_sc, v_bias);
        z2 = _mm512_fmadd_ps(z2, v_sc, v_bias); z3 = _mm512_fmadd_ps(z3, v_sc, v_bias);
        z4 = _mm512_fmadd_ps(z4, v_sc, v_bias); z5 = _mm512_fmadd_ps(z5, v_sc, v_bias);
        z6 = _mm512_fmadd_ps(z6, v_sc, v_bias); z7 = _mm512_fmadd_ps(z7, v_sc, v_bias);
    }
    fwht128_zmm8(z0, z1, z2, z3, z4, z5, z6, z7);
    if (svh_128 != nullptr) {
        z0 = _mm512_mul_ps(z0, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 0))));
        z1 = _mm512_mul_ps(z1, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 16))));
        z2 = _mm512_mul_ps(z2, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 32))));
        z3 = _mm512_mul_ps(z3, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 48))));
        z4 = _mm512_mul_ps(z4, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 64))));
        z5 = _mm512_mul_ps(z5, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 80))));
        z6 = _mm512_mul_ps(z6, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 96))));
        z7 = _mm512_mul_ps(z7, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(svh_128 + 112))));
    }
    _mm512_storeu_ps(y_128 + 0,   z0); _mm512_storeu_ps(y_128 + 16,  z1);
    _mm512_storeu_ps(y_128 + 32,  z2); _mm512_storeu_ps(y_128 + 48,  z3);
    _mm512_storeu_ps(y_128 + 64,  z4); _mm512_storeu_ps(y_128 + 80,  z5);
    _mm512_storeu_ps(y_128 + 96,  z6); _mm512_storeu_ps(y_128 + 112, z7);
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

float trellis_pre_had128_block(const float *x_128, const uint16_t *suh_128, float *x_rot_128) {
#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512) {
        return trellis_pre_had128_block_avx512(x_128, suh_128, x_rot_128);
    }
#endif
    const auto &f16_lut = get_f16_lut();
    if (suh_128 != nullptr) {
        for (uint32_t k = 0; k < 128u; ++k) x_rot_128[k] = x_128[k] * f16_lut[suh_128[k]];
    } else {
        std::memcpy(x_rot_128, x_128, 128u * sizeof(float));
    }
    trellis_had128(x_rot_128, 128u);
    double sum = 0.0;
    for (uint32_t k = 0; k < 128u; ++k) {
        x_rot_128[k] = f16_lut[f32_to_f16_rn(x_rot_128[k])];
        sum += x_rot_128[k];
    }
    return static_cast<float>(sum);
}

void trellis_reduce_sum128(const float *base, size_t stride, uint32_t count, float *out_128) {
#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512) {
        trellis_reduce_sum128_avx512(base, stride, count, out_128);
        return;
    }
#endif
    for (uint32_t c = 0u; c < 128u; ++c) out_128[c] = 0.0f;
    for (uint32_t q = 0u; q < count; ++q) {
        const float *p = base + static_cast<size_t>(q) * stride;
        for (uint32_t c = 0u; c < 128u; ++c) out_128[c] += p[c];
    }
}

void trellis_post_had128_band_mul1(const float *acc_128, float x_sum, const uint16_t *svh_128, float *y_128) {
#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512) {
        trellis_post_had128_band_avx512(acc_128, /*mul1_scale=*/true, x_sum, svh_128, y_128);
        return;
    }
#endif
    const auto &f16_lut = get_f16_lut();
    const float bias    = x_sum * -3.453125f;
    for (uint32_t c = 0u; c < 128u; ++c) y_128[c] = std::fmaf(acc_128[c], 0.00676727294921875f, bias);
    trellis_had128(y_128, 128u);
    if (svh_128 != nullptr) {
        for (uint32_t c = 0u; c < 128u; ++c) y_128[c] *= f16_lut[svh_128[c]];
    }
}

void trellis_post_had128_band(const float *acc_128, const uint16_t *svh_128, float *y_128) {
#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512) {
        trellis_post_had128_band_avx512(acc_128, /*mul1_scale=*/false, 0.0f, svh_128, y_128);
        return;
    }
#endif
    const auto &f16_lut = get_f16_lut();
    std::memcpy(y_128, acc_128, 128u * sizeof(float));
    trellis_had128(y_128, 128u);
    if (svh_128 != nullptr) {
        for (uint32_t c = 0u; c < 128u; ++c) y_128[c] *= f16_lut[svh_128[c]];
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

void trellis_mm_rows_kslice(const uint8_t *trellis, uint32_t K, uint32_t N,
                            uint32_t k2, uint8_t codebook,
                            const float *x_rot, uint32_t x_ld,
                            float *y_acc, uint32_t y_ld, uint32_t T,
                            uint32_t ks_begin, uint32_t ks_end,
                            uint32_t tc_begin, uint32_t tc_end,
                            bool raw_mul1_accum, bool x_kslice_local) {
    if (T == 0u || K == 0u || N == 0u || ks_begin >= ks_end || tc_begin >= tc_end) return;
    const uint32_t K_tiles = K / 16u;
    const uint32_t N_tiles = N / 16u;
    const uint32_t ks_hi   = std::min(ks_end, K_tiles);
    const uint32_t tc_hi   = std::min(tc_end, N_tiles);
    if (ks_begin >= ks_hi || tc_begin >= tc_hi) return;
    const uint32_t eff_x_ld = (x_ld > 0u) ? x_ld : K;
    const uint32_t span     = tc_hi - tc_begin;
    const uint32_t eff_y_ld = (y_ld > 0u) ? y_ld : (span * 16u);
    const bool     raw_mul1 = raw_mul1_accum && (codebook == 2u);

#if Q4_EXL3_X86
    static const bool use_512 = cpu_has_avx512();
    if (use_512 && k2 <= 8u) {
        trellis_mm_rows_kslice_avx512_w32(trellis, N_tiles, k2, codebook,
                                          x_rot, eff_x_ld, y_acc, eff_y_ld, T,
                                          ks_begin, ks_hi, tc_begin, tc_hi, raw_mul1, x_kslice_local);
        return;
    }
    static const bool use_256 = !use_512 && cpu_has_avx2();
#endif

    const uint32_t W            = 4u * k2;
    const float   *cb_lut       = get_trellis_cb_lut(codebook);
    const auto    &dmap         = get_trellis_map(k2);
    const size_t   tile_bytes_w = static_cast<size_t>(W) * sizeof(uint32_t);
    for (uint32_t t = 0u; t < T; ++t) {
        std::memset(y_acc + static_cast<size_t>(t) * eff_y_ld, 0,
                    static_cast<size_t>(span) * 16u * sizeof(float));
    }
    alignas(64) uint32_t tw[64];
    alignas(64) float    tile_w[256];
    for (uint32_t ks = ks_begin; ks < ks_hi; ++ks) {
        const uint32_t xks    = x_kslice_local ? (ks - ks_begin) : ks;
        const uint8_t *row_tp = trellis + static_cast<size_t>(ks) * N_tiles * tile_bytes_w;
        for (uint32_t lt = 0u; lt < span; ++lt) {
            const uint32_t tc = tc_begin + lt;
            std::memcpy(tw, row_tp + static_cast<size_t>(tc) * tile_bytes_w, tile_bytes_w);
            if (raw_mul1) {
                for (uint32_t p = 0u; p < 256u; ++p) {
                    const TrellisDecodeEntry e = dmap[p];
                    const uint64_t m  = (static_cast<uint64_t>(tw[e.i0]) << 32) | static_cast<uint64_t>(tw[e.i1]);
                    const uint32_t st = static_cast<uint32_t>((m >> e.sh) & 0xffffu);
                    const uint32_t x  = st * 0x83DCD12Du;
                    const uint32_t bs = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
                    tile_w[e.rc]      = static_cast<float>(bs);
                }
            } else {
                for (uint32_t p = 0u; p < 256u; ++p) {
                    const TrellisDecodeEntry e = dmap[p];
                    const uint64_t m  = (static_cast<uint64_t>(tw[e.i0]) << 32) | static_cast<uint64_t>(tw[e.i1]);
                    const uint32_t st = static_cast<uint32_t>((m >> e.sh) & 0xffffu);
                    tile_w[e.rc]      = cb_lut[st];
                }
            }
#if Q4_EXL3_X86
            if (use_512) {
                trellis_tile_fma_avx512(tile_w, x_rot, y_acc, T, eff_x_ld, eff_y_ld, xks, lt);
            } else if (use_256) {
                trellis_tile_fma_avx2(tile_w, x_rot, y_acc, T, eff_x_ld, eff_y_ld, xks, lt);
            } else
#endif
            {
                for (uint32_t t = 0u; t < T; ++t) {
                    const float *xr = x_rot + static_cast<size_t>(t) * eff_x_ld + static_cast<size_t>(xks) * 16u;
                    float       *yr = y_acc + static_cast<size_t>(t) * eff_y_ld + static_cast<size_t>(lt) * 16u;
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        const float  xv = xr[r];
                        const float *wr = tile_w + r * 16u;
                        for (uint32_t c = 0u; c < 16u; ++c) {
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
    trellis_mm_rows_kslice(trellis, K, N, k2, codebook,
                           x_rot, K,
                           y_rot + static_cast<size_t>(tc_begin) * 16u, out_ld, T,
                           0u, K_tiles, tc_begin, tc_hi,
                           /*raw_mul1_accum=*/false, /*x_kslice_local=*/false);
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
