// Spec: docs/maya-core/spec/mongrelkv.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// MongrelKV integration consuming the canonical single-header <mongrelkv.h> wire codec,
// RoPE, and POSIX confined-I/O library, with runtime-dispatched hardware CRC32/SHA-256
// and fused parallel MHSP->Q4RS staging.

#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"

#include "q4_mongrelkv.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || defined(_WIN32)
#define Q4_HOST_LITTLE_ENDIAN 1
#else
#define Q4_HOST_LITTLE_ENDIAN 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#ifndef HWCAP_CRC32
#define HWCAP_CRC32 (1UL << 7)
#endif
#endif
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4 {
namespace {

constexpr uint32_t k_q4rs_magic   = 0x53523451u;  // "Q4RS"
constexpr uint32_t k_q4rs_version = 1u;
constexpr size_t   k_max_manifest_bytes = 4u * 1024u * 1024u;  // 4 MiB per spec/SECURITY.md

// ==============================================================================================================
// Fast IEEE 802.3 CRC32 (reflected polynomial 0xEDB88320; NEVER Castagnoli) & FIPS 180-4 SHA-256
// ==============================================================================================================

inline uint16_t read_u16_le(const uint8_t * p) {
#if Q4_HOST_LITTLE_ENDIAN
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#else
    return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8u));
#endif
}

inline uint32_t read_u32_le(const uint8_t * p) {
#if Q4_HOST_LITTLE_ENDIAN
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#else
    return ((uint32_t) p[0]) | ((uint32_t) p[1] << 8u) |
           ((uint32_t) p[2] << 16u) | ((uint32_t) p[3] << 24u);
#endif
}

inline void write_u16_le(uint8_t * p, uint16_t v) {
#if Q4_HOST_LITTLE_ENDIAN
    std::memcpy(p, &v, sizeof(v));
#else
    p[0] = (uint8_t) (v & 0xFFu);
    p[1] = (uint8_t) ((v >> 8u) & 0xFFu);
#endif
}

inline void write_f32_le(uint8_t * p, float f) {
#if Q4_HOST_LITTLE_ENDIAN
    std::memcpy(p, &f, sizeof(f));
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    p[0] = (uint8_t) (u & 0xFFu);
    p[1] = (uint8_t) ((u >> 8u) & 0xFFu);
    p[2] = (uint8_t) ((u >> 16u) & 0xFFu);
    p[3] = (uint8_t) ((u >> 24u) & 0xFFu);
#endif
}

void secure_zero_mem(void * ptr, size_t len) {
    volatile uint8_t * p = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < len; ++i) {
        p[i] = 0u;
    }
}

struct crc32_slicing8_tables {
    uint32_t t[8][256];

    crc32_slicing8_tables() {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? ((c >> 1u) ^ 0xEDB88320u) : (c >> 1u);
            }
            t[0][i] = c;
        }
        for (int k = 1; k < 8; ++k) {
            for (uint32_t i = 0; i < 256u; ++i) {
                const uint32_t prev = t[k - 1][i];
                t[k][i] = (prev >> 8u) ^ t[0][prev & 0xFFu];
            }
        }
    }
};

const crc32_slicing8_tables & get_crc32_tables() {
    static const crc32_slicing8_tables tables;
    return tables;
}

uint32_t crc32_slicing8_update(uint32_t crc, const uint8_t * data, size_t len) {
    if (data == nullptr || len == 0u) {
        return crc;
    }
    const auto & tbl = get_crc32_tables().t;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    const uint8_t * p = data;

    while (len >= 8u) {
        const uint32_t lo = read_u32_le(p) ^ c;
        const uint32_t hi = read_u32_le(p + 4u);
        c = tbl[7][lo & 0xFFu] ^
            tbl[6][(lo >> 8u) & 0xFFu] ^
            tbl[5][(lo >> 16u) & 0xFFu] ^
            tbl[4][(lo >> 24u) & 0xFFu] ^
            tbl[3][hi & 0xFFu] ^
            tbl[2][(hi >> 8u) & 0xFFu] ^
            tbl[1][(hi >> 16u) & 0xFFu] ^
            tbl[0][(hi >> 24u) & 0xFFu];
        p += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        c = (c >> 8u) ^ tbl[0][(c ^ *p++) & 0xFFu];
        --len;
    }
    return c ^ 0xFFFFFFFFu;
}

#if defined(__x86_64__) || defined(_M_X64)
struct x86_crypto_caps {
    bool sha_ni   = false;
    bool pclmul   = false;
    bool avx_f16c = false;
};

x86_crypto_caps detect_x86_crypto_caps() {
    x86_crypto_caps caps;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    const unsigned int max_leaf = (unsigned int) info[0];
    if (max_leaf >= 1u) {
        __cpuid(info, 1);
        ecx = (unsigned int) info[2];
        const bool has_pclmul  = (ecx & (1u << 1)) != 0u;
        const bool has_ssse3   = (ecx & (1u << 9)) != 0u;
        const bool has_sse41   = (ecx & (1u << 19)) != 0u;
        const bool has_osxsave = (ecx & (1u << 27)) != 0u;
        const bool has_avx     = (ecx & (1u << 28)) != 0u;
        const bool has_f16c    = (ecx & (1u << 29)) != 0u;
        caps.pclmul = has_pclmul && has_sse41;
        if (has_sse41 && has_osxsave && has_avx && has_f16c) {
            const uint64_t xcr0 = _xgetbv(0);
            caps.avx_f16c = ((xcr0 & 0x6u) == 0x6u);
        }
        if (max_leaf >= 7u && has_ssse3 && has_sse41) {
            __cpuidex(info, 7, 0);
            ebx = (unsigned int) info[1];
            caps.sha_ni = (ebx & (1u << 29)) != 0u;
        }
    }
#else
    const unsigned int max_leaf = __get_cpuid_max(0u, nullptr);
    if (max_leaf >= 1u && __get_cpuid(1u, &eax, &ebx, &ecx, &edx)) {
        const bool has_pclmul  = (ecx & (1u << 1)) != 0u;
        const bool has_ssse3   = (ecx & (1u << 9)) != 0u;
        const bool has_sse41   = (ecx & (1u << 19)) != 0u;
        const bool has_osxsave = (ecx & (1u << 27)) != 0u;
        const bool has_avx     = (ecx & (1u << 28)) != 0u;
        const bool has_f16c    = (ecx & (1u << 29)) != 0u;
        caps.pclmul = has_pclmul && has_sse41;
        if (has_sse41 && has_osxsave && has_avx && has_f16c) {
            unsigned int xcr0_lo = 0u, xcr0_hi = 0u;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
            (void) xcr0_hi;
            caps.avx_f16c = ((xcr0_lo & 0x6u) == 0x6u);
        }
        if (max_leaf >= 7u && has_ssse3 && has_sse41) {
            __cpuid_count(7u, 0u, eax, ebx, ecx, edx);
            caps.sha_ni = (ebx & (1u << 29)) != 0u;
        }
    }
#endif
    return caps;
}

const x86_crypto_caps & get_x86_crypto_caps() {
    static const x86_crypto_caps caps = detect_x86_crypto_caps();
    return caps;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("pclmul,sse4.1")))
#endif
uint32_t crc32_x86_pclmul_update(uint32_t crc, const uint8_t * data, size_t len) {
    if (len < 64u) {
        return crc32_slicing8_update(crc, data, len);
    }
#define Q4_LOAD128(out_v, ptr_p) \
    do { std::memcpy(&(out_v), (ptr_p), sizeof(out_v)); } while (0)
#define Q4_FOLD128(src_v, dst_v, k_v) \
    _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128((src_v), (k_v), 0x00), \
                                _mm_clmulepi64_si128((src_v), (k_v), 0x11)), (dst_v))

    // IEEE 802.3 reflected polynomial 0xEDB88320 (P = 0x104C11DB7) GF(2) folding constants:
    //   k1 = reflect32(x^544 mod P) << 1 = 0x154442bd4
    //   k2 = reflect32(x^480 mod P) << 1 = 0x1c6e41596
    //   k3 = reflect32(x^160 mod P) << 1 = 0x1751997d0
    //   k4 = reflect32(x^96  mod P) << 1 = 0x0ccaa009e
    //   k5 = reflect32(x^64  mod P) << 1 = 0x163cd6124
    //   p_ref = 0x1db710641, mu_ref = 0x1f7011641
    const __m128i k1k2 = _mm_set_epi64x((long long) 0x1c6e41596ULL, (long long) 0x154442bd4ULL);
    const __m128i k3k4 = _mm_set_epi64x((long long) 0x0ccaa009eULL, (long long) 0x1751997d0ULL);
    const __m128i k5v  = _mm_set_epi64x(0LL, (long long) 0x163cd6124ULL);
    const __m128i pmu  = _mm_set_epi64x((long long) 0x1db710641ULL, (long long) 0x1f7011641ULL);
    const __m128i mask32 = _mm_set_epi32(0, 0, 0, (int) 0xFFFFFFFFu);

    __m128i x0, x1, x2, x3, v;
    Q4_LOAD128(x0, data + 0u);
    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128((int) (crc ^ 0xFFFFFFFFu)));
    Q4_LOAD128(x1, data + 16u);
    Q4_LOAD128(x2, data + 32u);
    Q4_LOAD128(x3, data + 48u);
    data += 64u;
    len  -= 64u;

    while (len >= 64u) {
        Q4_LOAD128(v, data + 0u);  x0 = Q4_FOLD128(x0, v, k1k2);
        Q4_LOAD128(v, data + 16u); x1 = Q4_FOLD128(x1, v, k1k2);
        Q4_LOAD128(v, data + 32u); x2 = Q4_FOLD128(x2, v, k1k2);
        Q4_LOAD128(v, data + 48u); x3 = Q4_FOLD128(x3, v, k1k2);
        data += 64u;
        len  -= 64u;
    }

    x1 = Q4_FOLD128(x0, x1, k3k4);
    x2 = Q4_FOLD128(x1, x2, k3k4);
    x3 = Q4_FOLD128(x2, x3, k3k4);

    while (len >= 16u) {
        Q4_LOAD128(v, data);
        x3 = Q4_FOLD128(x3, v, k3k4);
        data += 16u;
        len  -= 16u;
    }

    // Fold 128 bits -> 64 bits -> 32 bits via Barrett reduction.
    __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x3, k3k4, 0x10), _mm_srli_si128(x3, 8));
    t = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), k5v, 0x00), _mm_srli_si128(t, 4));
    const __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), pmu, 0x00), mask32);
    const __m128i r = _mm_xor_si128(_mm_clmulepi64_si128(q, pmu, 0x10), t);
    const uint32_t c = ((uint32_t) _mm_extract_epi32(r, 1)) ^ 0xFFFFFFFFu;
#undef Q4_FOLD128
#undef Q4_LOAD128
    return (len > 0u) ? crc32_slicing8_update(c, data, len) : c;
}
#elif defined(__aarch64__) || defined(_M_ARM64)
bool detect_arm64_sha2() {
#if defined(__ARM_FEATURE_SHA2)
    return true;
#elif defined(__linux__)
    return (::getauxval(AT_HWCAP) & HWCAP_SHA2) != 0UL;
#else
    return false;
#endif
}

bool detect_arm64_crc32() {
#if defined(__ARM_FEATURE_CRC32)
    return true;
#elif defined(__linux__)
    return (::getauxval(AT_HWCAP) & HWCAP_CRC32) != 0UL;
#else
    return false;
#endif
}

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#if !defined(__ARM_FEATURE_CRC32)
__attribute__((noinline, target("+crc")))
#endif
uint32_t crc32_arm64_hw_update(uint32_t crc, const uint8_t * data, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    const uint8_t * p = data;
    while (len >= 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p, sizeof(w));
        __asm__("crc32x %w0, %w0, %x1" : "+r"(c) : "r"(w));
        p += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t w = 0;
        std::memcpy(&w, p, sizeof(w));
        __asm__("crc32w %w0, %w0, %w1" : "+r"(c) : "r"(w));
        p += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t w = 0;
        std::memcpy(&w, p, sizeof(w));
        __asm__("crc32h %w0, %w0, %w1" : "+r"(c) : "r"(w));
        p += 2u;
        len -= 2u;
    }
    if (len > 0u) {
        const uint32_t b = *p;
        __asm__("crc32b %w0, %w0, %w1" : "+r"(c) : "r"(b));
    }
    return c ^ 0xFFFFFFFFu;
}
#endif
#endif

alignas(16) constexpr uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t sha_rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_process_blocks_scalar(uint32_t state[8], const uint8_t * data, size_t n_blocks) {
    for (size_t blk = 0; blk < n_blocks; ++blk, data += 64u) {
        uint32_t w[64];
        for (unsigned int i = 0u; i < 16u; ++i) {
            w[i] = ((uint32_t) data[i * 4u + 0u] << 24u) |
                   ((uint32_t) data[i * 4u + 1u] << 16u) |
                   ((uint32_t) data[i * 4u + 2u] << 8u) |
                   ((uint32_t) data[i * 4u + 3u]);
        }
        for (unsigned int i = 16u; i < 64u; ++i) {
            const uint32_t s0 = sha_rotr32(w[i - 15u], 7u) ^ sha_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = sha_rotr32(w[i - 2u], 17u) ^ sha_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (unsigned int i = 0u; i < 64u; ++i) {
            const uint32_t s1 = sha_rotr32(e, 6u) ^ sha_rotr32(e, 11u) ^ sha_rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + k_sha256_k[i] + w[i];
            const uint32_t s0 = sha_rotr32(a, 2u) ^ sha_rotr32(a, 13u) ^ sha_rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("sha,sse4.1,ssse3")))
#endif
void sha256_process_blocks_x86_shani(uint32_t state[8], const uint8_t * data, size_t n_blocks) {
    const __m128i shuf_mask = _mm_set_epi64x(
        (long long) 0x0c0d0e0f08090a0bULL, (long long) 0x0405060700010203ULL);

    __m128i tmp, state0, state1;
    std::memcpy(&tmp, &state[0], sizeof(tmp));
    std::memcpy(&state1, &state[4], sizeof(state1));

    tmp    = _mm_shuffle_epi32(tmp, 0xB1);        // [B, A, D, C]
    state1 = _mm_shuffle_epi32(state1, 0x1B);     // [H, G, F, E]
    state0 = _mm_alignr_epi8(tmp, state1, 8);     // [F, E, B, A] (ABEF)
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);  // [H, G, D, C] (CDGH)

#define Q4_SHA_LOAD_BE4(dst_v, ptr_p) \
    do { std::memcpy(&(dst_v), (ptr_p), sizeof(dst_v)); (dst_v) = _mm_shuffle_epi8((dst_v), shuf_mask); } while (0)
#define Q4_SHA_LOAD_K4(dst_v, idx_k) \
    do { std::memcpy(&(dst_v), &k_sha256_k[(idx_k)], sizeof(dst_v)); } while (0)
#define Q4_SHA_ROUND4_MID(a_v, b_v, d_v, idx_k)           \
    do {                                                   \
        __m128i kv;                                        \
        Q4_SHA_LOAD_K4(kv, (idx_k));                       \
        msg = _mm_add_epi32((a_v), kv);                    \
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg); \
        tmp = _mm_alignr_epi8((a_v), (d_v), 4);            \
        (b_v) = _mm_add_epi32((b_v), tmp);                 \
        (b_v) = _mm_sha256msg2_epu32((b_v), (a_v));        \
        msg = _mm_shuffle_epi32(msg, 0x0E);                \
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg); \
        (d_v) = _mm_sha256msg1_epu32((d_v), (a_v));        \
    } while (0)

    for (size_t blk = 0; blk < n_blocks; ++blk, data += 64u) {
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0, msg1, msg2, msg3, msg, kv;
        Q4_SHA_LOAD_BE4(msg0, data + 0u);
        Q4_SHA_LOAD_BE4(msg1, data + 16u);
        Q4_SHA_LOAD_BE4(msg2, data + 32u);
        Q4_SHA_LOAD_BE4(msg3, data + 48u);

        // Rounds 0..3
        Q4_SHA_LOAD_K4(kv, 0);
        msg = _mm_add_epi32(msg0, kv);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 4..7
        Q4_SHA_LOAD_K4(kv, 4);
        msg = _mm_add_epi32(msg1, kv);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 8..11
        Q4_SHA_LOAD_K4(kv, 8);
        msg = _mm_add_epi32(msg2, kv);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 12..15
        Q4_SHA_LOAD_K4(kv, 12);
        msg = _mm_add_epi32(msg3, kv);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

        // Rounds 16..51 (9 x 4 rounds)
        Q4_SHA_ROUND4_MID(msg0, msg1, msg3, 16);
        Q4_SHA_ROUND4_MID(msg1, msg2, msg0, 20);
        Q4_SHA_ROUND4_MID(msg2, msg3, msg1, 24);
        Q4_SHA_ROUND4_MID(msg3, msg0, msg2, 28);
        Q4_SHA_ROUND4_MID(msg0, msg1, msg3, 32);
        Q4_SHA_ROUND4_MID(msg1, msg2, msg0, 36);
        Q4_SHA_ROUND4_MID(msg2, msg3, msg1, 40);
        Q4_SHA_ROUND4_MID(msg3, msg0, msg2, 44);
        Q4_SHA_ROUND4_MID(msg0, msg1, msg3, 48);

        // Rounds 52..55
        Q4_SHA_LOAD_K4(kv, 52);
        msg = _mm_add_epi32(msg1, kv);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 56..59
        Q4_SHA_LOAD_K4(kv, 56);
        msg = _mm_add_epi32(msg2, kv);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 60..63
        Q4_SHA_LOAD_K4(kv, 60);
        msg = _mm_add_epi32(msg3, kv);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

#undef Q4_SHA_ROUND4_MID
#undef Q4_SHA_LOAD_K4
#undef Q4_SHA_LOAD_BE4

    tmp    = _mm_shuffle_epi32(state0, 0x1B);     // [A, B, E, F]
    state1 = _mm_shuffle_epi32(state1, 0xB1);     // [G, H, C, D]
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);  // [A, B, C, D]
    state1 = _mm_alignr_epi8(state1, tmp, 8);     // [E, F, G, H]
    std::memcpy(&state[0], &state0, sizeof(state0));
    std::memcpy(&state[4], &state1, sizeof(state1));
}
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_SHA2) || defined(__GNUC__) || defined(__clang__)
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__ARM_FEATURE_SHA2)
__attribute__((noinline, target("+crypto")))
#endif
void sha256_process_blocks_arm64_sha2(uint32_t state[8], const uint8_t * data, size_t n_blocks) {
    uint32x4_t abcd = vld1q_u32(&state[0]);
    uint32x4_t efgh = vld1q_u32(&state[4]);

#define Q4_ARM_SHA_STEP4(m_v, idx_k)                                   \
    do {                                                               \
        const uint32x4_t wk = vaddq_u32((m_v), vld1q_u32(&k_sha256_k[(idx_k)])); \
        const uint32x4_t t  = abcd;                                    \
        abcd = vsha256hq_u32(abcd, efgh, wk);                          \
        efgh = vsha256h2q_u32(efgh, t, wk);                            \
    } while (0)
#define Q4_ARM_SHA_SCHED4(a_v, b_v, c_v, d_v)                          \
    do {                                                               \
        (a_v) = vsha256su0q_u32((a_v), (b_v));                         \
        (a_v) = vsha256su1q_u32((a_v), (c_v), (d_v));                  \
    } while (0)

    for (size_t blk = 0; blk < n_blocks; ++blk, data += 64u) {
        const uint32x4_t abcd_save = abcd;
        const uint32x4_t efgh_save = efgh;

        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0u)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16u)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32u)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48u)));

        for (size_t r = 0; r < 48u; r += 16u) {
            Q4_ARM_SHA_STEP4(m0, r + 0u);  Q4_ARM_SHA_SCHED4(m0, m1, m2, m3);
            Q4_ARM_SHA_STEP4(m1, r + 4u);  Q4_ARM_SHA_SCHED4(m1, m2, m3, m0);
            Q4_ARM_SHA_STEP4(m2, r + 8u);  Q4_ARM_SHA_SCHED4(m2, m3, m0, m1);
            Q4_ARM_SHA_STEP4(m3, r + 12u); Q4_ARM_SHA_SCHED4(m3, m0, m1, m2);
        }
        Q4_ARM_SHA_STEP4(m0, 48u);
        Q4_ARM_SHA_STEP4(m1, 52u);
        Q4_ARM_SHA_STEP4(m2, 56u);
        Q4_ARM_SHA_STEP4(m3, 60u);

        abcd = vaddq_u32(abcd, abcd_save);
        efgh = vaddq_u32(efgh, efgh_save);
    }

#undef Q4_ARM_SHA_SCHED4
#undef Q4_ARM_SHA_STEP4

    vst1q_u32(&state[0], abcd);
    vst1q_u32(&state[4], efgh);
}
#endif
#endif

void sha256_process_blocks(uint32_t state[8], const uint8_t * data, size_t n_blocks) {
    if (n_blocks == 0u) {
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (get_x86_crypto_caps().sha_ni) {
        sha256_process_blocks_x86_shani(state, data, n_blocks);
        return;
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_SHA2) || defined(__GNUC__) || defined(__clang__)
    static const bool has_arm_sha2 = detect_arm64_sha2();
    if (has_arm_sha2) {
        sha256_process_blocks_arm64_sha2(state, data, n_blocks);
        return;
    }
#endif
#endif
    sha256_process_blocks_scalar(state, data, n_blocks);
}

mk_status_t fast_combined_page_checksum(
    const uint8_t * raw, size_t raw_len,
    const uint8_t * page, size_t page_len,
    uint8_t out_digest[MK_SHA256_BYTES]) {
    if (out_digest == nullptr ||
        (raw == nullptr && raw_len > 0u) ||
        (page == nullptr && page_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    const uint8_t sep = (page != nullptr) ? 0x01u : 0x00u;
    mongrelkv_sha256_ctx ctx{};
    mongrelkv_sha256_init(ctx);
    if (raw != nullptr && raw_len > 0u) {
        mongrelkv_sha256_update(ctx, raw, raw_len);
    }
    mongrelkv_sha256_update(ctx, &sep, 1u);
    if (page != nullptr && page_len > 0u) {
        mongrelkv_sha256_update(ctx, page, page_len);
    }
    mongrelkv_sha256_final(ctx, out_digest);
    return MK_OK;
}

void hash_tok_hist_le32(const int32_t * toks, size_t n_toks, uint8_t out_digest[MK_SHA256_BYTES]) {
    mongrelkv_sha256_ctx ctx{};
    mongrelkv_sha256_init(ctx);
    if (toks != nullptr && n_toks > 0u) {
#if Q4_HOST_LITTLE_ENDIAN
        mongrelkv_sha256_update(ctx, reinterpret_cast<const uint8_t *>(toks), n_toks * sizeof(int32_t));
#else
        for (size_t i = 0; i < n_toks; ++i) {
            const uint32_t u = (uint32_t) toks[i];
            const uint8_t le[4] = {
                (uint8_t) (u & 0xFFu), (uint8_t) ((u >> 8u) & 0xFFu),
                (uint8_t) ((u >> 16u) & 0xFFu), (uint8_t) ((u >> 24u) & 0xFFu),
            };
            mongrelkv_sha256_update(ctx, le, 4u);
        }
#endif
    }
    mongrelkv_sha256_final(ctx, out_digest);
}

// Fast inline IEEE-754 FP16 <-> FP32 helpers (bit-exact with mk_f16_to_f32 / mk_f32_to_f16_finite).
inline float fast_f16_to_f32(uint16_t h) {
    const uint32_t exp = (uint32_t) ((h >> 10u) & 0x1Fu);
    if (exp != 0u && exp != 0x1Fu) {
        const uint32_t bits = (((uint32_t) (h & 0x8000u)) << 16u) |
                              ((exp + 112u) << 23u) |
                              (((uint32_t) (h & 0x03FFu)) << 13u);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }
    return mk_f16_to_f32(h);
}

inline bool fast_f16_to_f32_finite(uint16_t h, float & out) {
    if ((h & 0x7C00u) == 0x7C00u) {
        return false;
    }
    out = fast_f16_to_f32(h);
    return true;
}

inline bool fast_f32_to_f16_finite(float val, uint16_t & out) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    if (exp == 0xFFu) {
        return false;  // NaN or Inf
    }
    const uint16_t sign = (uint16_t) (((bits >> 31u) & 1u) << 15u);
    const uint32_t frac = bits & 0x007FFFFFu;
    const int32_t unb = (int32_t) exp - 112;  // exp - 127 + 15
    if (unb >= 0x1F) {
        return false;  // Overflow to Inf
    }
    if (unb > 0) {
        uint16_t h_exp = (uint16_t) unb;
        uint16_t h_frac = (uint16_t) (frac >> 13u);
        const uint32_t rem = frac & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) != 0u)) {
            h_frac = (uint16_t) (h_frac + 1u);
            if (h_frac == 0x0400u) {
                h_frac = 0u;
                h_exp = (uint16_t) (h_exp + 1u);
                if (h_exp >= 0x1Fu) {
                    return false;
                }
            }
        }
        out = (uint16_t) (sign | (uint16_t) (h_exp << 10u) | h_frac);
        return true;
    }
    if (unb < -10) {
        out = sign;
        return true;
    }
    const uint32_t mant = frac | 0x00800000u;
    const unsigned int shift = (unsigned int) (14 - unb);
    const uint32_t half_lsb = 1u << (shift - 1u);
    const uint32_t rem_mask = (1u << shift) - 1u;
    uint32_t out_mant = mant >> shift;
    const uint32_t rem = mant & rem_mask;
    if (rem > half_lsb || (rem == half_lsb && (out_mant & 1u) != 0u)) {
        out_mant += 1u;
    }
    out = (uint16_t) (sign | (uint16_t) out_mant);
    return true;
}

inline int8_t u8_to_i8(uint8_t b) {
    return (b < 128u) ? (int8_t) b : (int8_t) ((int) b - 256);
}

struct mk_manifest_guard {
    mk_manifest_t mf{};
    ~mk_manifest_guard() { mk_manifest_free(&mf); }
    mk_manifest_guard() = default;
    mk_manifest_guard(const mk_manifest_guard &) = delete;
    mk_manifest_guard & operator=(const mk_manifest_guard &) = delete;
};

struct join_all {
    std::vector<std::thread> threads;

    void join() {
        for (std::thread & t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
        threads.clear();
    }

    ~join_all() { join(); }
    join_all() = default;
    join_all(const join_all &) = delete;
    join_all & operator=(const join_all &) = delete;
};

bool checked_add_size(size_t a, size_t b, size_t & out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

bool checked_mul_size(size_t a, size_t b, size_t & out) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

struct mk_buf_guard {
    uint8_t * ptr = nullptr;
    ~mk_buf_guard() { mk_free(ptr); }
    mk_buf_guard() = default;
    mk_buf_guard(const mk_buf_guard &) = delete;
    mk_buf_guard & operator=(const mk_buf_guard &) = delete;
};

struct mk_mkkv_guard {
    mk_mkkv_page_t page{};
    ~mk_mkkv_guard() { mk_mkkv_page_free(&page); }
    mk_mkkv_guard() = default;
    mk_mkkv_guard(const mk_mkkv_guard &) = delete;
    mk_mkkv_guard & operator=(const mk_mkkv_guard &) = delete;
};

struct mk_mhsp_guard {
    mk_mhsp_page_t page{};
    ~mk_mhsp_guard() { mk_mhsp_page_free(&page); }
    mk_mhsp_guard() = default;
    mk_mhsp_guard(const mk_mhsp_guard &) = delete;
    mk_mhsp_guard & operator=(const mk_mhsp_guard &) = delete;
};

struct mk_chsp_guard {
    mk_chsp_page_t page{};
    ~mk_chsp_guard() { mk_chsp_page_free(&page); }
    mk_chsp_guard() = default;
    mk_chsp_guard(const mk_chsp_guard &) = delete;
    mk_chsp_guard & operator=(const mk_chsp_guard &) = delete;
};

mongrelkv_status map_mk_status(mk_status_t st) {
    switch (st) {
        case MK_OK:
            return mongrelkv_status::ok;
        case MK_ERR_SECURITY:
        case MK_ERR_CRC_MISMATCH:
        case MK_ERR_DIGEST_MISMATCH:
        case MK_ERR_HMAC_MISMATCH:
            return mongrelkv_status::security_violation;
        case MK_ERR_SIZE_LIMIT:
        case MK_ERR_ALLOC:
            return mongrelkv_status::capacity_exceeded;
        case MK_ERR_IO:
            return mongrelkv_status::io_error;
        case MK_ERR_UNSUPPORTED:
            return mongrelkv_status::unsupported_architecture;
        default:
            return mongrelkv_status::invalid_request;
    }
}

bool is_valid_hex64(const std::string & s) {
    if (s.size() != MK_SHA256_HEX_LEN) {
        return false;
    }
    for (unsigned char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
            return false;
        }
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return s;
}

bool has_nul(const std::string & s) {
    return s.find('\0') != std::string::npos;
}

bool has_forbidden_path_char(const std::string & s) {
    for (unsigned char c : s) {
        if (c <= 0x20u || c == 0x7Fu) {
            return true;
        }
    }
    return false;
}

std::string trim_lower_ascii(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) {
        --b;
    }
    return to_lower_ascii(s.substr(a, b - a));
}

// Strict minimal RFC 8259 JSON parser (manifest & base-fingerprint provenance only).
// Preserves exact JSON value types so non-boolean strings like "false" are never coerced.
struct jval {
    enum class kind_t { null_v, bool_v, int_v, num_v, str_v, arr_v, obj_v };
    kind_t                          kind = kind_t::null_v;
    bool                            b = false;
    int64_t                         i = 0;
    double                          d = 0.0;
    std::string                     s;
    std::vector<jval>               arr;
    std::map<std::string, jval>     obj;
};

class json_parser {
  public:
    json_parser(const uint8_t * data, size_t len) : p_(data), e_(data + len) {}

    bool parse(jval & out, std::string & err) {
        skip_ws();
        if (!parse_val(out, 0, err)) {
            return false;
        }
        skip_ws();
        if (p_ != e_) {
            err = "trailing bytes after JSON document";
            return false;
        }
        return true;
    }

  private:
    const uint8_t * p_;
    const uint8_t * e_;

    void skip_ws() {
        while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    bool match(const char * lit) {
        const size_t n = std::strlen(lit);
        if ((size_t) (e_ - p_) < n || std::memcmp(p_, lit, n) != 0) {
            return false;
        }
        p_ += n;
        return true;
    }

    static bool hex_nibble(uint8_t c, uint32_t & out) {
        if (c >= '0' && c <= '9') {
            out = (uint32_t) (c - '0');
            return true;
        }
        if (c >= 'a' && c <= 'f') {
            out = (uint32_t) (c - 'a' + 10);
            return true;
        }
        if (c >= 'A' && c <= 'F') {
            out = (uint32_t) (c - 'A' + 10);
            return true;
        }
        return false;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back((char) cp);
        } else if (cp <= 0x7FFu) {
            out.push_back((char) (0xC0u | (cp >> 6)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char) (0xE0u | (cp >> 12)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char) (0xF0u | (cp >> 18)));
            out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_u4(uint32_t & out) {
        if ((size_t) (e_ - p_) < 4) {
            return false;
        }
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            uint32_t nib = 0;
            if (!hex_nibble(p_[k], nib)) {
                return false;
            }
            v = (v << 4) | nib;
        }
        p_ += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string & out, std::string & err) {
        if (p_ >= e_ || *p_ != '"') {
            err = "expected JSON string";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < e_) {
            const uint8_t c = *p_++;
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (c != '\\') {
                out.push_back((char) c);
                continue;
            }
            if (p_ >= e_) {
                err = "unterminated escape in JSON string";
                return false;
            }
            const uint8_t esc = *p_++;
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_u4(cp)) {
                        err = "invalid \\uXXXX escape in JSON string";
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if ((size_t) (e_ - p_) < 6 || p_[0] != '\\' || p_[1] != 'u') {
                            err = "unpaired UTF-16 high surrogate in JSON string";
                            return false;
                        }
                        p_ += 2;
                        uint32_t lo = 0;
                        if (!parse_u4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                            err = "invalid UTF-16 low surrogate in JSON string";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        err = "unexpected UTF-16 low surrogate in JSON string";
                        return false;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = "unknown escape sequence in JSON string";
                    return false;
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(jval & out, std::string & err) {
        const uint8_t * start = p_;
        bool neg = false;
        if (p_ < e_ && *p_ == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= e_ || !std::isdigit(*p_)) {
            err = "malformed JSON number";
            return false;
        }
        if (*p_ == '0') {
            ++p_;
            if (p_ < e_ && std::isdigit(*p_)) {
                err = "leading zero in JSON number";
                return false;
            }
        } else {
            while (p_ < e_ && std::isdigit(*p_)) {
                ++p_;
            }
        }
        bool is_float = false;
        if (p_ < e_ && *p_ == '.') {
            is_float = true;
            ++p_;
            if (p_ >= e_ || !std::isdigit(*p_)) {
                err = "malformed fraction in JSON number";
                return false;
            }
            while (p_ < e_ && std::isdigit(*p_)) {
                ++p_;
            }
        }
        if (p_ < e_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < e_ && (*p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            if (p_ >= e_ || !std::isdigit(*p_)) {
                err = "malformed exponent in JSON number";
                return false;
            }
            while (p_ < e_ && std::isdigit(*p_)) {
                ++p_;
            }
        }
        const std::string tok((const char *) start, (size_t) (p_ - start));
        if (!is_float) {
            uint64_t acc = 0;
            bool overflow = false;
            size_t idx = neg ? 1u : 0u;
            for (; idx < tok.size(); ++idx) {
                const uint64_t d = (uint64_t) (tok[idx] - '0');
                if (acc > (UINT64_MAX - d) / 10u) {
                    overflow = true;
                    break;
                }
                acc = acc * 10u + d;
            }
            if (!overflow) {
                if (!neg && acc <= (uint64_t) INT64_MAX) {
                    out.kind = jval::kind_t::int_v;
                    out.i = (int64_t) acc;
                    return true;
                }
                if (neg && acc <= (uint64_t) INT64_MAX + 1u) {
                    out.kind = jval::kind_t::int_v;
                    out.i = acc == (uint64_t) INT64_MAX + 1u ? INT64_MIN : -(int64_t) acc;
                    return true;
                }
            }
        }
        char * endp = nullptr;
        const double dv = std::strtod(tok.c_str(), &endp);
        if (endp != tok.c_str() + tok.size() || !std::isfinite(dv)) {
            err = "non-finite or out-of-range JSON number";
            return false;
        }
        out.kind = jval::kind_t::num_v;
        out.d = dv;
        return true;
    }

    bool parse_val(jval & out, int depth, std::string & err) {
        if (depth > 32) {
            err = "JSON nesting depth limit exceeded";
            return false;
        }
        skip_ws();
        if (p_ >= e_) {
            err = "unexpected end of JSON";
            return false;
        }
        const uint8_t c = *p_;
        if (c == '"') {
            out.kind = jval::kind_t::str_v;
            return parse_string(out.s, err);
        }
        if (c == '{') {
            ++p_;
            out.kind = jval::kind_t::obj_v;
            out.obj.clear();
            skip_ws();
            if (p_ < e_ && *p_ == '}') {
                ++p_;
                return true;
            }
            for (;;) {
                skip_ws();
                std::string k;
                if (!parse_string(k, err)) {
                    return false;
                }
                skip_ws();
                if (p_ >= e_ || *p_ != ':') {
                    err = "expected ':' in JSON object";
                    return false;
                }
                ++p_;
                jval v;
                if (!parse_val(v, depth + 1, err)) {
                    return false;
                }
                if (out.obj.find(k) != out.obj.end()) {
                    err = "duplicate JSON key: " + k;
                    return false;
                }
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p_ < e_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < e_ && *p_ == '}') {
                    ++p_;
                    return true;
                }
                err = "expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            out.kind = jval::kind_t::arr_v;
            out.arr.clear();
            skip_ws();
            if (p_ < e_ && *p_ == ']') {
                ++p_;
                return true;
            }
            for (;;) {
                jval v;
                if (!parse_val(v, depth + 1, err)) {
                    return false;
                }
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p_ < e_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < e_ && *p_ == ']') {
                    ++p_;
                    return true;
                }
                err = "expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (c == 't' && match("true")) {
            out.kind = jval::kind_t::bool_v;
            out.b = true;
            return true;
        }
        if (c == 'f' && match("false")) {
            out.kind = jval::kind_t::bool_v;
            out.b = false;
            return true;
        }
        if (c == 'n' && match("null")) {
            out.kind = jval::kind_t::null_v;
            return true;
        }
        if (c == '-' || std::isdigit(c)) {
            return parse_number(out, err);
        }
        err = "unexpected token in JSON";
        return false;
    }
};

// Try reading `rel_or_abs` confined inside one of `allowed_dirs` using <mongrelkv.h>'s mk_read_file_confined().
// Returns MK_OK and sets matched_dir when found. Distinguishes security violations from plain ENOENT.
mk_status_t read_confined_across_dirs(
    const std::vector<std::string> & allowed_dirs,
    const std::string & req_path,
    size_t max_bytes,
    std::vector<uint8_t> & out_bytes,
    std::string & matched_dir,
    std::string & err) {
    if (allowed_dirs.empty()) {
        err = "MongrelKV disk page loading is disabled (configure --enable-mongrel-kv-dir)";
        return MK_ERR_SECURITY;
    }
    if (req_path.empty() || has_nul(req_path) || has_forbidden_path_char(req_path)) {
        err = "MongrelKV page path is empty or contains NUL, whitespace, or control byte";
        return MK_ERR_SECURITY;
    }
    mk_status_t last_err = MK_ERR_SECURITY;
    bool saw_security = false;
    bool saw_size = false;
    for (const std::string & dir : allowed_dirs) {
        if (dir.empty() || has_nul(dir)) {
            continue;
        }
        mk_buf_guard guard;
        size_t len = 0;
        const mk_status_t st = mk_read_file_confined(dir.c_str(), req_path.c_str(), max_bytes, &guard.ptr, &len);
        if (st == MK_OK) {
            out_bytes.assign(guard.ptr, guard.ptr + len);
            matched_dir = dir;
            return MK_OK;
        }
        if (st == MK_ERR_SIZE_LIMIT) {
            saw_size = true;
        } else if (st == MK_ERR_SECURITY) {
            saw_security = true;
        }
        last_err = st;
    }
    if (saw_size) {
        err = "MongrelKV file exceeds maximum allowed byte ceiling";
        return MK_ERR_SIZE_LIMIT;
    }
    if (saw_security || last_err == MK_ERR_SECURITY) {
        err = "MongrelKV path rejected by filesystem confinement policy (traversal, symlink, non-regular file, or outside allowlist)";
        return MK_ERR_SECURITY;
    }
    err = std::string("MongrelKV file read failed: ") + mk_status_str(last_err);
    return last_err;
}

std::string strip_extension(const std::string & p) {
    const size_t slash = p.find_last_of('/');
    const size_t dot = p.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return p;
    }
    return p.substr(0, dot);
}

bool validate_base_fp_obj(
    const jval & obj,
    std::string & out_schema,
    std::string & out_vo_basis,
    bool & out_has_folded,
    bool & out_folded,
    std::string & err) {
    if (obj.kind != jval::kind_t::obj_v) {
        err = "base_fingerprint must be a JSON object";
        return false;
    }
    static const std::set<std::string> k_allowed_bfp_keys = {
        "schema",
        "base_model_name_or_path",
        "vo_basis_sha256",
        "is_oscar_rv_folded",
        "rotation_kind",
        "rotation_layers",
        "rotation_sha256",
    };
    for (const auto & kv : obj.obj) {
        if (k_allowed_bfp_keys.find(kv.first) == k_allowed_bfp_keys.end()) {
            err = "unknown base_fingerprint key rejected fail closed: " + kv.first;
            return false;
        }
    }
    auto it_schema = obj.obj.find("schema");
    if (it_schema != obj.obj.end()) {
        if (it_schema->second.kind != jval::kind_t::str_v ||
            (it_schema->second.s != "mindfall.base_vo_fingerprint.v1" &&
             it_schema->second.s != "mindfall.base_vo_fingerprint.v2")) {
            err = "unsupported base_fingerprint schema (must be mindfall.base_vo_fingerprint.v1 or v2)";
            return false;
        }
        out_schema = it_schema->second.s;
    }
    auto it_vo = obj.obj.find("vo_basis_sha256");
    if (it_vo == obj.obj.end() || it_vo->second.kind != jval::kind_t::str_v || !is_valid_hex64(it_vo->second.s)) {
        err = "base_fingerprint.vo_basis_sha256 must be a 64-hex SHA-256 digest";
        return false;
    }
    out_vo_basis = to_lower_ascii(it_vo->second.s);

    auto it_fold = obj.obj.find("is_oscar_rv_folded");
    if (it_fold != obj.obj.end()) {
        // Strict JSON boolean check per spec/SECURITY.md section 2.2 (no truthiness coercion of strings/ints).
        if (it_fold->second.kind != jval::kind_t::bool_v) {
            err = "base_fingerprint.is_oscar_rv_folded must be a strict JSON boolean";
            return false;
        }
        out_has_folded = true;
        out_folded = it_fold->second.b;
    }
    return true;
}

bool validate_closed_manifest_schema(const jval & root, std::string & err) {
    if (root.kind != jval::kind_t::obj_v) {
        err = "manifest root must be a JSON object";
        return false;
    }
    static const std::set<std::string> k_allowed_manifest_keys = {
        "memory_id", "revision_id", "parent_id", "lineage_id", "principal_scope",
        "policy_generation", "transaction_generation", "valid_from_ts", "valid_to_ts",
        "content_hash", "source_byte_ranges", "tokenizer_fingerprint", "token_ids",
        "byte_token_map", "embedder_fingerprint", "representation_kind", "model_fingerprint",
        "adapter_fingerprint", "layer_set", "shape", "dtype", "quantization",
        "position_contract", "payload_reference", "checksum", "manifest_hmac_hex",
        "manifest_schema", "ordered_revisions", "prefix_token_sha256", "n_pos", "tmax",
        "enable_thinking", "separator", "family", "question_sha256", "system_prompt_sha256",
        "chunk_spans", "rank0_chunk_id", "chunk_layout_unknown", "constituent_memory_ids",
        "captured_token_origin", "base_fingerprint",
    };
    static const std::set<std::string> k_allowed_ordered_rev_keys = {
        "memory_id", "revision_id", "lineage_id", "content_hash",
        "valid_from_ts", "valid_to_ts", "repo_id",
    };
    static const std::set<std::string> k_allowed_chunk_span_keys = {"id", "start", "end"};

    for (const auto & kv : root.obj) {
        if (k_allowed_manifest_keys.find(kv.first) == k_allowed_manifest_keys.end()) {
            err = "unknown manifest key rejected fail closed: " + kv.first;
            return false;
        }
    }
    auto it_or = root.obj.find("ordered_revisions");
    if (it_or != root.obj.end() && it_or->second.kind != jval::kind_t::null_v) {
        if (it_or->second.kind != jval::kind_t::arr_v) {
            err = "manifest ordered_revisions must be an array";
            return false;
        }
        for (const auto & item : it_or->second.arr) {
            if (item.kind != jval::kind_t::obj_v) {
                err = "manifest ordered_revisions entry must be an object";
                return false;
            }
            for (const auto & kv : item.obj) {
                if (k_allowed_ordered_rev_keys.find(kv.first) == k_allowed_ordered_rev_keys.end()) {
                    err = "unknown ordered_revisions key rejected fail closed: " + kv.first;
                    return false;
                }
            }
        }
    }
    auto it_cs = root.obj.find("chunk_spans");
    if (it_cs != root.obj.end() && it_cs->second.kind != jval::kind_t::null_v) {
        if (it_cs->second.kind != jval::kind_t::arr_v) {
            err = "manifest chunk_spans must be an array";
            return false;
        }
        for (const auto & item : it_cs->second.arr) {
            if (item.kind != jval::kind_t::obj_v) {
                err = "manifest chunk_spans entry must be an object";
                return false;
            }
            for (const auto & kv : item.obj) {
                if (k_allowed_chunk_span_keys.find(kv.first) == k_allowed_chunk_span_keys.end()) {
                    err = "unknown chunk_spans key rejected fail closed: " + kv.first;
                    return false;
                }
            }
        }
    }
    return true;
}

bool parse_and_verify_manifest(
    const std::string & matched_dir,
    const std::string & page_path,
    const std::vector<uint8_t> & page_bytes,
    const std::vector<uint8_t> & manifest_bytes,
    const mongrelkv_policy & policy,
    mongrelkv_manifest_provenance & out,
    jval & out_root,
    std::vector<uint8_t> & out_raw_bytes,
    bool & out_has_raw,
    std::string & err) {
    out_raw_bytes.clear();
    out_has_raw = false;
    json_parser jp(manifest_bytes.data(), manifest_bytes.size());
    if (!jp.parse(out_root, err) || out_root.kind != jval::kind_t::obj_v) {
        if (err.empty()) {
            err = "manifest root must be a JSON object";
        }
        return false;
    }
    if (!validate_closed_manifest_schema(out_root, err)) {
        return false;
    }

    // 1. enable_thinking MUST be absent, null, or strict boolean false (spec/SECURITY.md section 2.3).
    auto it_et = out_root.obj.find("enable_thinking");
    if (it_et != out_root.obj.end() && it_et->second.kind != jval::kind_t::null_v) {
        if (it_et->second.kind != jval::kind_t::bool_v || it_et->second.b) {
            err = "manifest enable_thinking must be absent, null, or false";
            return false;
        }
    }

    // 2. HMAC-SHA256 verification via <mongrelkv.h> (constant-time, key-pad zeroized).
    const bool hmac_active = policy.require_hmac || !policy.hmac_key.empty();
    if (hmac_active) {
        if (policy.hmac_key.empty()) {
            err = "manifest HMAC verification requested with an empty key";
            return false;
        }
        const mk_status_t hst = mk_verify_manifest_json_hmac(
            manifest_bytes.data(), manifest_bytes.size(),
            (const uint8_t *) policy.hmac_key.data(), policy.hmac_key.size());
        if (hst != MK_OK) {
            err = std::string("manifest HMAC-SHA256 verification failed: ") + mk_status_str(hst);
            return false;
        }
        out.hmac_verified = true;
    }

    // 3. captured_token_origin (optional uint32 integer, default 0).
    auto it_orig = out_root.obj.find("captured_token_origin");
    if (it_orig != out_root.obj.end() && it_orig->second.kind != jval::kind_t::null_v) {
        if (it_orig->second.kind != jval::kind_t::int_v ||
            it_orig->second.i < 0 || it_orig->second.i > (int64_t) UINT32_MAX) {
            err = "manifest captured_token_origin must be an integer in [0, 2^32 - 1]";
            return false;
        }
        out.captured_token_origin = it_orig->second.i;
    }

    // 4. system_prompt_sha256.
    auto it_sp = out_root.obj.find("system_prompt_sha256");
    if (it_sp != out_root.obj.end() && it_sp->second.kind != jval::kind_t::null_v) {
        if (it_sp->second.kind != jval::kind_t::str_v || !is_valid_hex64(it_sp->second.s)) {
            err = "manifest system_prompt_sha256 must be a 64-hex SHA-256 digest";
            return false;
        }
        out.system_prompt_sha256 = to_lower_ascii(it_sp->second.s);
    }

    // 5. base_fingerprint MUST come exclusively from the authenticated nested manifest object
    // (spec/SECURITY.md section 2.2: NEVER read untrusted page-dir mindfall_base_fingerprint.json).
    auto it_bf = out_root.obj.find("base_fingerprint");
    if (it_bf != out_root.obj.end() && it_bf->second.kind != jval::kind_t::null_v) {
        if (!validate_base_fp_obj(it_bf->second, out.base_fingerprint_schema, out.vo_basis_sha256,
                                  out.has_is_oscar_rv_folded, out.is_oscar_rv_folded, err)) {
            return false;
        }
    }

    auto it_mfp = out_root.obj.find("model_fingerprint");
    if (it_mfp != out_root.obj.end() && it_mfp->second.kind != jval::kind_t::null_v) {
        if (it_mfp->second.kind != jval::kind_t::str_v) {
            err = "manifest model_fingerprint must be a string";
            return false;
        }
        out.model_fingerprint = trim_lower_ascii(it_mfp->second.s);
    }

    // 6. .raw sidecar verification + Mandatory Page-Digest Binding under HMAC (spec/SECURITY.md section 1.2).
    auto it_ch = out_root.obj.find("content_hash");
    if (it_ch != out_root.obj.end() && it_ch->second.kind != jval::kind_t::null_v) {
        if (it_ch->second.kind != jval::kind_t::str_v) {
            err = "manifest content_hash must be a string";
            return false;
        }
        const std::string ch_norm = trim_lower_ascii(it_ch->second.s);
        if (!ch_norm.empty()) {
            if (!is_valid_hex64(ch_norm)) {
                err = "manifest content_hash must be a 64-hex SHA-256 digest";
                return false;
            }
            out.content_hash = ch_norm;
        }
    }
    auto it_cs = out_root.obj.find("checksum");
    if (it_cs != out_root.obj.end() && it_cs->second.kind != jval::kind_t::null_v) {
        if (it_cs->second.kind != jval::kind_t::str_v) {
            err = "manifest checksum must be a string";
            return false;
        }
        const std::string cs_norm = trim_lower_ascii(it_cs->second.s);
        if (!cs_norm.empty()) {
            if (!is_valid_hex64(cs_norm)) {
                err = "manifest checksum must be a 64-hex SHA-256 digest";
                return false;
            }
            out.checksum = cs_norm;
        }
    }
    if (hmac_active && (out.content_hash.empty() || out.checksum.empty())) {
        err = "authenticated HMAC manifest must carry non-empty content_hash and checksum bound to .raw and page";
        return false;
    }
    if (!out.content_hash.empty() || !out.checksum.empty()) {
        if (matched_dir.empty()) {
            err = "manifest declares content_hash/checksum but .raw sidecar cannot be verified";
            return false;
        }
        const std::string raw_path = strip_extension(page_path) + ".raw";
        mk_buf_guard raw_guard;
        size_t raw_len = 0;
        const mk_status_t raw_st = mk_read_file_confined(
            matched_dir.c_str(), raw_path.c_str(), MK_MAX_PAGE_BYTES, &raw_guard.ptr, &raw_len);
        if (raw_st != MK_OK) {
            err = "required .raw sidecar missing or rejected by confinement policy (fail closed)";
            return false;
        }
        out_raw_bytes.assign(raw_guard.ptr, raw_guard.ptr + raw_len);
        out_has_raw = true;
        if (!out.content_hash.empty()) {
            uint8_t raw_digest[MK_SHA256_BYTES];
            char raw_hex[MK_SHA256_HEX_LEN + 1];
            mongrelkv_sha256(out_raw_bytes.data(), out_raw_bytes.size(), raw_digest);
            mk_hex_encode(raw_digest, MK_SHA256_BYTES, raw_hex);
            if (!mk_ct_eq_hex32(raw_hex, out.content_hash.c_str())) {
                err = "sidecar .raw SHA-256 does not match manifest content_hash";
                return false;
            }
        }
        if (!out.checksum.empty()) {
            uint8_t comb_digest[MK_SHA256_BYTES];
            char comb_hex[MK_SHA256_HEX_LEN + 1];
            if (fast_combined_page_checksum(out_raw_bytes.data(), out_raw_bytes.size(),
                                            page_bytes.data(), page_bytes.size(), comb_digest) != MK_OK) {
                err = "failed computing combined .raw + page checksum";
                return false;
            }
            mk_hex_encode(comb_digest, MK_SHA256_BYTES, comb_hex);
            if (!mk_ct_eq_hex32(comb_hex, out.checksum.c_str())) {
                err = "combined SHA256(raw || 0x01 || page) does not match manifest checksum";
                return false;
            }
        }
        out.raw_verified = true;
    }

    out.present = true;
    return true;
}

// --- Q4RS little-endian writer & reader helpers ---------------------------------------------------------------

struct q4rs_writer {
    std::vector<uint8_t> & out;

    void u32(uint32_t v) {
#if Q4_HOST_LITTLE_ENDIAN
        const uint8_t * b = reinterpret_cast<const uint8_t *>(&v);
        out.insert(out.end(), b, b + sizeof(v));
#else
        for (int i = 0; i < 4; ++i) {
            out.push_back((uint8_t) (v >> (8 * i)));
        }
#endif
    }
    void u64(uint64_t v) {
#if Q4_HOST_LITTLE_ENDIAN
        const uint8_t * b = reinterpret_cast<const uint8_t *>(&v);
        out.insert(out.end(), b, b + sizeof(v));
#else
        for (int i = 0; i < 8; ++i) {
            out.push_back((uint8_t) (v >> (8 * i)));
        }
#endif
    }
    void bytes(const void * p, size_t n) {
        if (n == 0u) return;
        const uint8_t * b = (const uint8_t *) p;
        out.insert(out.end(), b, b + n);
    }
    void zero_bytes(size_t n) {
        if (n == 0u) return;
        out.insert(out.end(), n, (uint8_t) 0u);
    }
    void f32_vec(const float * p, uint64_t count) {
        u64(count);
        if (count == 0u) return;
#if Q4_HOST_LITTLE_ENDIAN
        bytes(p, (size_t) count * sizeof(float));
#else
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &p[i], sizeof(bits));
            u32(bits);
        }
#endif
    }
};

struct q4rs_reader {
    const uint8_t * p;
    size_t          left;

    bool need(size_t n) const { return n <= left; }
    bool u32(uint32_t & out) {
        if (!need(4)) return false;
        out = read_u32_le(p);
        p += 4;
        left -= 4;
        return true;
    }
    bool u64(uint64_t & out) {
        if (!need(8)) return false;
        out = 0;
        for (int i = 0; i < 8; ++i) {
            out |= ((uint64_t) p[i]) << (8 * i);
        }
        p += 8;
        left -= 8;
        return true;
    }
    bool take(size_t n, const uint8_t *& out) {
        if (!need(n)) return false;
        out = p;
        p += n;
        left -= n;
        return true;
    }
    bool f32_vec(std::vector<float> & out, uint64_t expect_count) {
        uint64_t cnt = 0;
        if (!u64(cnt) || cnt != expect_count) return false;
        if (cnt > left / 4u) return false;
        out.resize((size_t) cnt);
#if Q4_HOST_LITTLE_ENDIAN
        if (cnt > 0u) {
            const size_t nbytes = (size_t) cnt * sizeof(float);
            std::memcpy(out.data(), p, nbytes);
            p += nbytes;
            left -= nbytes;
        }
#else
        for (uint64_t i = 0; i < cnt; ++i) {
            uint32_t bits = 0;
            if (!u32(bits)) return false;
            std::memcpy(&out[(size_t) i], &bits, sizeof(float));
        }
#endif
        return true;
    }
};

bool kv_packed_byte_len(size_t n_elems, uint32_t row_width, const std::string & kv_type,
                        size_t & out_bytes, std::string & err) {
    if (kv_type == "f32") {
        if (!checked_mul_size(n_elems, 4u, out_bytes)) {
            err = "f32 KV byte size overflow";
            return false;
        }
        return true;
    }
    if (kv_type == "f16") {
        if (!checked_mul_size(n_elems, 2u, out_bytes)) {
            err = "f16 KV byte size overflow";
            return false;
        }
        return true;
    }
    if (kv_type == "q8") {
        if (row_width == 0u || (row_width % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = "q8 KV backend requires head/indexer width divisible by 32";
            return false;
        }
        if (!checked_mul_size(n_elems / 32u, 34u, out_bytes)) {
            err = "q8 KV byte size overflow";
            return false;
        }
        return true;
    }
    err = "unsupported backend KV type for MHSP hydration: " + kv_type;
    return false;
}

// Pack FP32 values into Q4RS backend KV row format ("f32", "f16", or "q8").
bool pack_kv_for_backend(
    const float * vals,
    size_t n_elems,
    uint32_t row_width,
    const std::string & kv_type,
    std::vector<uint8_t> & out_bytes,
    std::string & err) {
    out_bytes.clear();
    if (kv_type == "f32") {
        for (size_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(vals[i])) {
                err = "non-finite float in KV tensor";
                return false;
            }
        }
        out_bytes.resize(n_elems * sizeof(float));
#if Q4_HOST_LITTLE_ENDIAN
        if (n_elems > 0u) {
            std::memcpy(out_bytes.data(), vals, n_elems * sizeof(float));
        }
#else
        for (size_t i = 0; i < n_elems; ++i) {
            write_f32_le(out_bytes.data() + i * 4u, vals[i]);
        }
#endif
        return true;
    }
    if (kv_type == "f16") {
        out_bytes.resize(n_elems * 2u);
        for (size_t i = 0; i < n_elems; ++i) {
            uint16_t h = 0;
            if (!fast_f32_to_f16_finite(vals[i], h)) {
                err = "non-finite or overflowing FP16 KV element";
                return false;
            }
            write_u16_le(out_bytes.data() + i * 2u, h);
        }
        return true;
    }
    if (kv_type == "q8") {
        if (row_width == 0 || (row_width % 32u) != 0 || (n_elems % 32u) != 0) {
            err = "q8 KV backend requires head/indexer width divisible by 32";
            return false;
        }
        const size_t n_blocks = n_elems / 32u;
        out_bytes.resize(n_blocks * 34u);
        for (size_t b = 0; b < n_blocks; ++b) {
            const float * blk = vals + b * 32u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                if (!std::isfinite(blk[j])) {
                    err = "non-finite value while packing Q8_0 KV block";
                    return false;
                }
                const float a = std::fabs(blk[j]);
                if (a > amax) amax = a;
            }
            const float raw_d = amax / 127.0f;
            uint16_t d_bits = 0;
            if (!fast_f32_to_f16_finite(raw_d, d_bits)) {
                err = "non-finite scale while packing Q8_0 KV block";
                return false;
            }
            const float d_eff = fast_f16_to_f32(d_bits);
            const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
            uint8_t * dst = out_bytes.data() + b * 34u;
            write_u16_le(dst, d_bits);
            if (id == 0.0f) {
                std::memset(dst + 2u, 0, 32u);
            } else {
                for (size_t j = 0; j < 32u; ++j) {
                    int q = (int) std::lrintf(blk[j] * id);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    dst[2u + j] = (uint8_t) (int8_t) q;
                }
            }
        }
        return true;
    }
    err = "unsupported backend KV type for MHSP hydration: " + kv_type;
    return false;
}

// Fused F16 <-> Q8_0 / F32 KV converter writing directly into destination buffer using tiny
// stack tiles (zero full-layer FP32 heap buffers) while preserving exact finiteness & rounding.
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("avx,f16c,sse4.1")))
#endif
bool convert_q8_to_f16_x86_f16c(const uint8_t * src, size_t n_blocks, uint8_t * dst, std::string & err) {
    const __m128i mask_exp = _mm_set1_epi16(0x7C00);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * sp = src + b * 34u;
        const uint16_t s_bits = read_u16_le(sp);
        if ((s_bits & 0x7C00u) == 0x7C00u) {
            err = "MHSP KV dequantize failed: non-finite floating-point value (NaN/Inf)";
            return false;
        }
        const float scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) s_bits)));
        const __m256 vscale = _mm256_set1_ps(scale);
        uint8_t * dp = dst + b * 64u;
        for (size_t c = 0; c < 4u; ++c) {
            uint64_t raw8 = 0u;
            std::memcpy(&raw8, sp + 2u + c * 8u, sizeof(raw8));
            const __m128i q8 = _mm_cvtsi64_si128((long long) raw8);
            const __m128 qf0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8));
            const __m128 qf1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q8, 4)));
            const __m256 qf  = _mm256_insertf128_ps(_mm256_castps128_ps256(qf0), qf1, 1);
            const __m256 vf  = _mm256_mul_ps(qf, vscale);
            const __m128i h8 = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
            const __m128i bad = _mm_cmpeq_epi16(_mm_and_si128(h8, mask_exp), mask_exp);
            if (_mm_movemask_epi8(bad) != 0) {
                err = "non-finite or overflowing FP16 KV element";
                return false;
            }
            std::memcpy(dp + c * 16u, &h8, sizeof(h8));
        }
    }
    return true;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("avx,f16c,sse4.1")))
#endif
bool convert_f16_to_f32_x86_f16c(const uint8_t * src, size_t kv_elems, uint8_t * dst, std::string & err) {
    const __m128i mask_exp = _mm_set1_epi16(0x7C00);
    size_t i = 0u;
    for (; i + 8u <= kv_elems; i += 8u) {
        __m128i h8;
        std::memcpy(&h8, src + i * 2u, sizeof(h8));
        const __m128i bad = _mm_cmpeq_epi16(_mm_and_si128(h8, mask_exp), mask_exp);
        if (_mm_movemask_epi8(bad) != 0) {
            err = "MHSP KV dequantize failed: non-finite floating-point value (NaN/Inf)";
            return false;
        }
        const __m256 vf = _mm256_cvtph_ps(h8);
        std::memcpy(dst + i * 4u, &vf, sizeof(vf));
    }
    for (; i < kv_elems; ++i) {
        float v = 0.0f;
        if (!fast_f16_to_f32_finite(read_u16_le(src + i * 2u), v)) {
            err = "MHSP KV dequantize failed: non-finite floating-point value (NaN/Inf)";
            return false;
        }
        write_f32_le(dst + i * 4u, v);
    }
    return true;
}
#endif

bool convert_hybrid_kv_fused(
    const uint8_t * src,
    size_t src_len,
    uint8_t src_kv_type,
    const std::string & dst_kv_type,
    size_t kv_elems,
    uint32_t head_dim,
    uint8_t * dst,
    size_t dst_len,
    std::string & err) {
    if (src_kv_type == MK_HYBRID_KV_F16 && dst_kv_type == "q8") {
        if (head_dim == 0u || (head_dim % 32u) != 0u || (kv_elems % 32u) != 0u) {
            err = "q8 KV backend requires head/indexer width divisible by 32";
            return false;
        }
        const size_t n_blocks = kv_elems / 32u;
        if (src_len != kv_elems * 2u || dst_len != n_blocks * 34u) {
            err = "MHSP KV buffer length mismatch during fused F16->Q8_0 conversion";
            return false;
        }
        float blk[32];
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t * sp = src + b * 64u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                float v = 0.0f;
                if (!fast_f16_to_f32_finite(read_u16_le(sp + j * 2u), v)) {
                    err = "MHSP KV dequantize failed: non-finite floating-point value (NaN/Inf)";
                    return false;
                }
                blk[j] = v;
                const float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            const float raw_d = amax / 127.0f;
            uint16_t d_bits = 0u;
            if (!fast_f32_to_f16_finite(raw_d, d_bits)) {
                err = "non-finite scale while packing Q8_0 KV block";
                return false;
            }
            const float d_eff = fast_f16_to_f32(d_bits);
            const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
            uint8_t * dp = dst + b * 34u;
            write_u16_le(dp, d_bits);
            if (id == 0.0f) {
                std::memset(dp + 2u, 0, 32u);
            } else {
                for (size_t j = 0; j < 32u; ++j) {
                    int q = (int) std::lrintf(blk[j] * id);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    dp[2u + j] = (uint8_t) (int8_t) q;
                }
            }
        }
        return true;
    }
    if (src_kv_type == MK_HYBRID_KV_Q8_0 && dst_kv_type == "f16") {
        if (head_dim == 0u || (head_dim % 32u) != 0u || (kv_elems % 32u) != 0u) {
            err = "Q8_0 KV requires head_dim divisible by 32";
            return false;
        }
        const size_t n_blocks = kv_elems / 32u;
        if (src_len != n_blocks * 34u || dst_len != kv_elems * 2u) {
            err = "MHSP KV buffer length mismatch during fused Q8_0->F16 conversion";
            return false;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (get_x86_crypto_caps().avx_f16c) {
            return convert_q8_to_f16_x86_f16c(src, n_blocks, dst, err);
        }
#endif
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t * sp = src + b * 34u;
            float scale = 0.0f;
            if (!fast_f16_to_f32_finite(read_u16_le(sp), scale)) {
                err = "MHSP KV dequantize failed: non-finite floating-point value (NaN/Inf)";
                return false;
            }
            uint8_t * dp = dst + b * 64u;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = (float) u8_to_i8(sp[2u + j]) * scale;
                uint16_t h = 0u;
                if (!fast_f32_to_f16_finite(v, h)) {
                    err = "non-finite or overflowing FP16 KV element";
                    return false;
                }
                write_u16_le(dp + j * 2u, h);
            }
        }
        return true;
    }
    if (src_kv_type == MK_HYBRID_KV_F16 && dst_kv_type == "f32") {
        if (src_len != kv_elems * 2u || dst_len != kv_elems * 4u) {
            err = "MHSP KV buffer length mismatch during fused F16->F32 conversion";
            return false;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (get_x86_crypto_caps().avx_f16c) {
            return convert_f16_to_f32_x86_f16c(src, kv_elems, dst, err);
        }
#endif
        for (size_t i = 0; i < kv_elems; ++i) {
            float v = 0.0f;
            if (!fast_f16_to_f32_finite(read_u16_le(src + i * 2u), v)) {
                err = "MHSP KV dequantize failed: non-finite floating-point value (NaN/Inf)";
                return false;
            }
            write_f32_le(dst + i * 4u, v);
        }
        return true;
    }
    if (src_kv_type == MK_HYBRID_KV_Q8_0 && dst_kv_type == "f32") {
        if (head_dim == 0u || (head_dim % 32u) != 0u || (kv_elems % 32u) != 0u) {
            err = "Q8_0 KV requires head_dim divisible by 32";
            return false;
        }
        const size_t n_blocks = kv_elems / 32u;
        if (src_len != n_blocks * 34u || dst_len != kv_elems * 4u) {
            err = "MHSP KV buffer length mismatch during fused Q8_0->F32 conversion";
            return false;
        }
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t * sp = src + b * 34u;
            float scale = 0.0f;
            if (!fast_f16_to_f32_finite(read_u16_le(sp), scale)) {
                err = "MHSP KV dequantize failed: non-finite floating-point value (NaN/Inf)";
                return false;
            }
            uint8_t * dp = dst + b * 128u;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = (float) u8_to_i8(sp[2u + j]) * scale;
                if (!std::isfinite(v)) {
                    err = "non-finite float in KV tensor";
                    return false;
                }
                write_f32_le(dp + j * 4u, v);
            }
        }
        return true;
    }
    err = "unsupported hybrid KV conversion combination";
    return false;
}

bool verify_hybrid_manifest_bundle_no_rehash(
    const mk_hybrid_envelope_t & hyb_env,
    const std::vector<uint8_t> & mbytes,
    bool has_raw_sidecar,
    const mongrelkv_manifest_provenance & prov,
    const mongrelkv_policy & policy,
    std::string & err) {
    mk_manifest_guard mg;
    const mk_status_t pst = mk_manifest_parse(mbytes.data(), mbytes.size(), &mg.mf);
    if (pst != MK_OK) {
        err = std::string("hybrid manifest/envelope bundle cross-check failed: ") + mk_status_str(pst);
        return false;
    }
    const mk_manifest_t & mf = mg.mf;
    if (mf.has_enable_thinking && mf.enable_thinking != 0u) {
        err = "hybrid manifest/envelope bundle cross-check failed: enable_thinking set";
        return false;
    }
    if (mf.has_captured_token_origin && mf.captured_token_origin != 0u) {
        err = "hybrid manifest/envelope bundle cross-check failed: captured_token_origin non-zero";
        return false;
    }
    // content_hash & combined page checksum were already verified using fast SHA-256 in
    // parse_and_verify_manifest(); fail closed if the parsed manifest carries raw/whitespace-only
    // strings that weren't verified against a real .raw sidecar.
    if (mf.content_hash.len > 0u && (!has_raw_sidecar || !prov.raw_verified || prov.content_hash.empty())) {
        err = "hybrid manifest/envelope bundle cross-check failed: content_hash not verified against .raw";
        return false;
    }
    if (mf.checksum.len > 0u && (!has_raw_sidecar || !prov.raw_verified || prov.checksum.empty())) {
        err = "hybrid manifest/envelope bundle cross-check failed: checksum not verified against .raw + page";
        return false;
    }
    if (mf.has_n_pos && mf.n_pos != hyb_env.n_pos) {
        err = "hybrid manifest/envelope bundle cross-check failed: n_pos mismatch";
        return false;
    }
    if (mf.has_tmax && mf.tmax != hyb_env.tmax) {
        err = "hybrid manifest/envelope bundle cross-check failed: tmax mismatch";
        return false;
    }
    if (mf.has_family) {
        const char * exp_fam = (std::memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
        const size_t elen = std::strlen(exp_fam);
        if (mf.family.ptr == nullptr || mf.family.len != elen ||
            !mk_ct_eq(mf.family.ptr, exp_fam, elen)) {
            err = "hybrid manifest/envelope bundle cross-check failed: family mismatch";
            return false;
        }
    }
    auto check_str_hex_vs_env = [&](const mk_str_t & s, const uint8_t env_fp[MK_FINGERPRINT_BYTES],
                                    const char * label) -> bool {
        const std::string norm = trim_lower_ascii(std::string(s.ptr ? s.ptr : "", s.len));
        uint8_t dec[MK_FINGERPRINT_BYTES];
        if (!is_valid_hex64(norm) || mk_hex_decode_32(norm.c_str(), dec) != MK_OK ||
            !mk_ct_eq(env_fp, dec, MK_FINGERPRINT_BYTES)) {
            err = std::string("hybrid manifest/envelope bundle cross-check failed: ") + label + " mismatch";
            return false;
        }
        return true;
    };
    if (mf.model_fingerprint.len > 0u &&
        !check_str_hex_vs_env(mf.model_fingerprint, hyb_env.model_fingerprint, "model_fingerprint")) {
        return false;
    }
    if (mf.tokenizer_fingerprint.len > 0u &&
        !check_str_hex_vs_env(mf.tokenizer_fingerprint, hyb_env.tokenizer_fingerprint, "tokenizer_fingerprint")) {
        return false;
    }
    if (mf.has_adapter_fingerprint && mf.adapter_fingerprint.len > 0u &&
        !check_str_hex_vs_env(mf.adapter_fingerprint, hyb_env.adapter_fingerprint, "adapter_fingerprint")) {
        return false;
    }
    if (mf.has_prefix_token_sha256 &&
        !check_str_hex_vs_env(mf.prefix_token_sha256, hyb_env.prefix_token_sha256, "prefix_token_sha256")) {
        return false;
    }
    auto check_str_vs_policy = [&](const mk_str_t & s, const std::string & want, const char * label) -> bool {
        if (want.empty()) return true;
        if (s.ptr == nullptr || s.len != want.size() || !mk_ct_eq(s.ptr, want.data(), want.size())) {
            err = std::string("hybrid manifest/envelope bundle cross-check failed: policy ") + label + " mismatch";
            return false;
        }
        return true;
    };
    if (!check_str_vs_policy(mf.model_fingerprint, policy.expected_model_fingerprint, "model_fingerprint") ||
        !check_str_vs_policy(mf.tokenizer_fingerprint, policy.expected_tokenizer_fingerprint, "tokenizer_fingerprint")) {
        return false;
    }
    if (!policy.expected_adapter_fingerprint.empty()) {
        if (!mf.has_adapter_fingerprint ||
            !check_str_vs_policy(mf.adapter_fingerprint, policy.expected_adapter_fingerprint, "adapter_fingerprint")) {
            return false;
        }
    }
    return true;
}

bool decode_optional_fp_hex(const std::string & hex, uint8_t out[MK_SHA256_BYTES], bool & has_out, std::string & err) {
    if (hex.empty()) {
        has_out = false;
        return true;
    }
    if (mk_hex_decode_32(hex.c_str(), out) != MK_OK) {
        err = "expected fingerprint policy value is not a valid 64-hex SHA-256 digest";
        return false;
    }
    has_out = true;
    return true;
}

mk_rope_style_t to_mk_rope_style(mongrelkv_rope_style s) {
    switch (s) {
        case mongrelkv_rope_style::proportional: return MK_ROPE_PROPORTIONAL;
        case mongrelkv_rope_style::neox:         return MK_ROPE_NEOX;
        case mongrelkv_rope_style::norm:         return MK_ROPE_NORM;
        case mongrelkv_rope_style::none:         return MK_ROPE_NONE;
    }
    return MK_ROPE_PROPORTIONAL;
}

}  // namespace

uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t * data, size_t len) {
    if (data == nullptr || len == 0u) {
        return crc;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (len >= 64u && get_x86_crypto_caps().pclmul) {
        return crc32_x86_pclmul_update(crc, data, len);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_CRC32) || defined(__GNUC__) || defined(__clang__)
    static const bool has_arm_crc32 = detect_arm64_crc32();
    if (has_arm_crc32) {
        return crc32_arm64_hw_update(crc, data, len);
    }
#endif
#endif
    return crc32_slicing8_update(crc, data, len);
}

uint32_t mongrelkv_crc32(const uint8_t * data, size_t len) {
    return mongrelkv_crc32_update(0u, data, len);
}

void mongrelkv_sha256_init(mongrelkv_sha256_ctx & ctx) {
    ctx.state[0] = 0x6a09e667u;
    ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u;
    ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu;
    ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu;
    ctx.state[7] = 0x5be0cd19u;
    ctx.total_bits = 0u;
    ctx.buf_len = 0u;
}

void mongrelkv_sha256_update(mongrelkv_sha256_ctx & ctx, const uint8_t * data, size_t len) {
    if (data == nullptr || len == 0u) {
        return;
    }
    ctx.total_bits += ((uint64_t) len) * 8u;
    size_t offset = 0u;
    if (ctx.buf_len > 0u) {
        const size_t need = 64u - ctx.buf_len;
        const size_t take = (len < need) ? len : need;
        std::memcpy(ctx.buf + ctx.buf_len, data, take);
        ctx.buf_len += take;
        offset += take;
        if (ctx.buf_len == 64u) {
            sha256_process_blocks(ctx.state, ctx.buf, 1u);
            ctx.buf_len = 0u;
        }
    }
    const size_t full_blocks = (len - offset) / 64u;
    if (full_blocks > 0u) {
        sha256_process_blocks(ctx.state, data + offset, full_blocks);
        offset += full_blocks * 64u;
    }
    if (offset < len) {
        ctx.buf_len = len - offset;
        std::memcpy(ctx.buf, data + offset, ctx.buf_len);
    }
}

void mongrelkv_sha256_final(mongrelkv_sha256_ctx & ctx, uint8_t out_digest[32]) {
    if (out_digest == nullptr) {
        return;
    }
    ctx.buf[ctx.buf_len++] = 0x80u;
    if (ctx.buf_len > 56u) {
        std::memset(ctx.buf + ctx.buf_len, 0, 64u - ctx.buf_len);
        sha256_process_blocks(ctx.state, ctx.buf, 1u);
        ctx.buf_len = 0u;
    }
    std::memset(ctx.buf + ctx.buf_len, 0, 56u - ctx.buf_len);
    for (unsigned int i = 0u; i < 8u; ++i) {
        ctx.buf[56u + i] = (uint8_t) ((ctx.total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    sha256_process_blocks(ctx.state, ctx.buf, 1u);
    for (unsigned int i = 0u; i < 8u; ++i) {
        out_digest[i * 4u + 0u] = (uint8_t) ((ctx.state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = (uint8_t) ((ctx.state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = (uint8_t) ((ctx.state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = (uint8_t) (ctx.state[i] & 0xFFu);
    }
    secure_zero_mem(&ctx, sizeof(ctx));
}

void mongrelkv_sha256(const uint8_t * data, size_t len, uint8_t out_digest[32]) {
    mongrelkv_sha256_ctx ctx{};
    mongrelkv_sha256_init(ctx);
    mongrelkv_sha256_update(ctx, data, len);
    mongrelkv_sha256_final(ctx, out_digest);
}

const char * mongrelkv_status_code(mongrelkv_status st) {
    switch (st) {
        case mongrelkv_status::ok:                       return "ok";
        case mongrelkv_status::invalid_request:          return "invalid_request";
        case mongrelkv_status::security_violation:       return "security_violation";
        case mongrelkv_status::unsupported_architecture: return "unsupported_architecture";
        case mongrelkv_status::geometry_mismatch:        return "geometry_mismatch";
        case mongrelkv_status::capacity_exceeded:        return "capacity_exceeded";
        case mongrelkv_status::io_error:                 return "io_error";
    }
    return "invalid_request";
}

std::string mongrelkv_compute_cache_salt(
    const std::string & tenant_id,
    uint32_t pos_offset,
    const std::string & system_prompt_sha256,
    const std::string & base_fingerprint,
    const std::vector<std::string> & page_sha256s) {
    if (has_nul(tenant_id) || has_nul(system_prompt_sha256) || has_nul(base_fingerprint)) {
        return {};
    }
    for (const std::string & h : page_sha256s) {
        if (has_nul(h)) {
            return {};
        }
    }
    const std::string sp_norm = trim_lower_ascii(system_prompt_sha256);
    const std::string bf_norm = trim_lower_ascii(base_fingerprint);
    mongrelkv_sha256_ctx ctx{};
    mongrelkv_sha256_init(ctx);
    const char * prefix = "mongrelkv:salt_v1:";
    const uint8_t nul = 0u;
    const uint8_t le_pos[4] = {
        (uint8_t) (pos_offset & 0xFFu),
        (uint8_t) ((pos_offset >> 8) & 0xFFu),
        (uint8_t) ((pos_offset >> 16) & 0xFFu),
        (uint8_t) ((pos_offset >> 24) & 0xFFu),
    };
    mongrelkv_sha256_update(ctx, (const uint8_t *) prefix, std::strlen(prefix));
    mongrelkv_sha256_update(ctx, (const uint8_t *) tenant_id.data(), tenant_id.size());
    mongrelkv_sha256_update(ctx, &nul, 1u);
    mongrelkv_sha256_update(ctx, le_pos, 4u);
    mongrelkv_sha256_update(ctx, &nul, 1u);
    mongrelkv_sha256_update(ctx, (const uint8_t *) sp_norm.data(), sp_norm.size());
    mongrelkv_sha256_update(ctx, &nul, 1u);
    mongrelkv_sha256_update(ctx, (const uint8_t *) bf_norm.data(), bf_norm.size());
    for (const std::string & h : page_sha256s) {
        const std::string h_norm = trim_lower_ascii(h);
        mongrelkv_sha256_update(ctx, &nul, 1u);
        mongrelkv_sha256_update(ctx, (const uint8_t *) h_norm.data(), h_norm.size());
    }
    uint8_t digest[MK_SHA256_BYTES];
    char hex[MK_SHA256_HEX_LEN + 1];
    mongrelkv_sha256_final(ctx, digest);
    mk_hex_encode(digest, MK_SHA256_BYTES, hex);
    return std::string("mongrelkv:") + hex;
}

mongrelkv_status mongrelkv_read_hmac_key_file(const std::string & path, std::string & out_key, std::string & err) {
    out_key.clear();
    if (path.empty() || has_nul(path)) {
        err = "--mongrel-kv-hmac-key-file path is empty or contains NUL";
        return mongrelkv_status::security_violation;
    }
    static constexpr size_t k_max_hmac_key_bytes = 4096u;
#if !defined(_WIN32)
    int flags = O_RDONLY;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_NONBLOCK
    flags |= O_NONBLOCK;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        const int e = errno;
        err = std::string("failed to open --mongrel-kv-hmac-key-file safely: ") + std::strerror(e);
        return mongrelkv_status::security_violation;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        err = std::string("failed to stat --mongrel-kv-hmac-key-file: ") + std::strerror(e);
        return mongrelkv_status::security_violation;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file must be a regular file";
        return mongrelkv_status::security_violation;
    }
    if ((st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file must have owner-only permissions (0600)";
        return mongrelkv_status::security_violation;
    }
    if (st.st_size < 0 || (uint64_t) st.st_size > k_max_hmac_key_bytes) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file exceeds 4096 bytes";
        return mongrelkv_status::security_violation;
    }
    std::string raw;
    char buf[512];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            ::close(fd);
            err = std::string("failed to read --mongrel-kv-hmac-key-file: ") + std::strerror(e);
            return mongrelkv_status::security_violation;
        }
        if (n == 0) break;
        if (raw.size() + (size_t) n > k_max_hmac_key_bytes) {
            ::close(fd);
            err = "--mongrel-kv-hmac-key-file exceeds 4096 bytes";
            return mongrelkv_status::security_violation;
        }
        raw.append(buf, (size_t) n);
    }
    ::close(fd);
#else
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "failed to open --mongrel-kv-hmac-key-file";
        return mongrelkv_status::security_violation;
    }
    std::string raw;
    char buf[512];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) {
        if (raw.size() + n > k_max_hmac_key_bytes) {
            std::fclose(f);
            err = "--mongrel-kv-hmac-key-file exceeds 4096 bytes";
            return mongrelkv_status::security_violation;
        }
        raw.append(buf, n);
    }
    std::fclose(f);
#endif
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) {
        raw.pop_back();
    }
    if (raw.empty()) {
        err = "--mongrel-kv-hmac-key-file is empty (fail closed)";
        return mongrelkv_status::security_violation;
    }
    out_key = std::move(raw);
    return mongrelkv_status::ok;
}

std::string mongrelkv_escape_standard_salt(const std::string & caller_salt) {
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
        return std::string("standard:") + caller_salt;
    }
    return caller_salt;
}

bool mongrelkv_base64_decode(const std::string & b64, size_t max_out_bytes, std::vector<uint8_t> & out,
                             std::string & err) {
    out.clear();
    if (b64.empty()) {
        err = "empty base64 payload";
        return false;
    }
    if ((b64.size() % 4u) != 0u) {
        err = "invalid base64 length";
        return false;
    }
    const size_t approx_max = (b64.size() / 4u) * 3u;
    if (approx_max > max_out_bytes + 2u) {
        err = "base64 payload exceeds maximum inline byte limit";
        return false;
    }
    static const int8_t k_dec[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
    };
    out.reserve(approx_max);
    for (size_t i = 0; i < b64.size(); i += 4u) {
        int v[4];
        for (size_t j = 0; j < 4u; ++j) {
            const unsigned char c = (unsigned char) b64[i + j];
            if (c >= 128u || k_dec[c] == -1) {
                out.clear();
                err = "invalid character in base64 payload";
                return false;
            }
            v[j] = k_dec[c];
        }
        if (v[0] < 0 || v[1] < 0) {
            out.clear();
            err = "invalid padding in base64 payload";
            return false;
        }
        if (v[2] == -2 && v[3] != -2) {
            out.clear();
            err = "malformed base64 padding";
            return false;
        }
        if ((v[2] == -2 || v[3] == -2) && i + 4u != b64.size()) {
            out.clear();
            err = "unexpected mid-stream base64 padding";
            return false;
        }
        out.push_back((uint8_t) ((v[0] << 2) | (v[1] >> 4)));
        if (v[2] != -2) {
            out.push_back((uint8_t) (((v[1] & 0x0F) << 4) | (v[2] >> 2)));
            if (v[3] != -2) {
                out.push_back((uint8_t) (((v[2] & 0x03) << 6) | v[3]));
            }
        }
        if (out.size() > max_out_bytes) {
            out.clear();
            err = "decoded base64 payload exceeds maximum inline byte limit";
            return false;
        }
    }
    return true;
}

mongrelkv_status mongrelkv_load_and_verify(
    const mongrelkv_policy & policy,
    const mongrelkv_load_request & req,
    mongrelkv_loaded_page & out,
    std::string & err) {
    out = mongrelkv_loaded_page{};
    if (req.pos_offset < 0 || req.pos_offset > (int64_t) UINT32_MAX) {
        err = "mongrel_kv_pos_offset must be a non-negative 32-bit integer";
        return mongrelkv_status::invalid_request;
    }
    if (req.tenant_id.empty() || req.tenant_id.size() > 128u || has_nul(req.tenant_id)) {
        err = "invalid mongrel_kv_tenant";
        return mongrelkv_status::invalid_request;
    }
    if (!req.expected_sha256.empty() && !is_valid_hex64(req.expected_sha256)) {
        err = "expected_sha256 must be a 64-hex SHA-256 digest";
        return mongrelkv_status::invalid_request;
    }

    std::string matched_dir;
    if (req.is_inline) {
        if (!policy.allow_inline_pages) {
            err = "inline MongrelKV payloads are disabled by policy";
            return mongrelkv_status::security_violation;
        }
        const size_t cap = std::min<size_t>(policy.max_inline_bytes, MK_MAX_PAGE_BYTES);
        if (req.inline_bytes.empty() || req.inline_bytes.size() > cap) {
            err = "inline MongrelKV payload is empty or exceeds size ceiling";
            return mongrelkv_status::capacity_exceeded;
        }
        out.wire_bytes = req.inline_bytes;
    } else {
        const mk_status_t rst = read_confined_across_dirs(
            policy.allowed_dirs, req.page_path, MK_MAX_PAGE_BYTES, out.wire_bytes, matched_dir, err);
        if (rst != MK_OK) {
            return map_mk_status(rst);
        }
    }

    // Detect wire magic via <mongrelkv.h>.
    const mk_format_t fmt = mk_detect_format(out.wire_bytes.data(), out.wire_bytes.size());
    switch (fmt) {
        case MK_FORMAT_MKKV: out.format = mongrelkv_page_format::mkkv; break;
        case MK_FORMAT_MHSP: out.format = mongrelkv_page_format::mhsp; break;
        case MK_FORMAT_CHSP: out.format = mongrelkv_page_format::chsp; break;
        default:
            err = "unknown or truncated MongrelKV page magic";
            return mongrelkv_status::invalid_request;
    }

    // Compute wire CRC32 and SHA-256 ONCE using fast hardware/table-driven primitives.
    out.crc32 = mongrelkv_crc32(out.wire_bytes.data(), out.wire_bytes.size());
    uint8_t digest[MK_SHA256_BYTES];
    char hex[MK_SHA256_HEX_LEN + 1];
    mongrelkv_sha256(out.wire_bytes.data(), out.wire_bytes.size(), digest);
    mk_hex_encode(digest, MK_SHA256_BYTES, hex);
    out.sha256_hex = hex;

    // Locate & verify optional/mandatory sidecar manifest (disk paths only).
    const bool manifest_required =
        policy.require_hmac || !policy.hmac_key.empty() ||
        policy.require_system_prompt_sha256 || !policy.expected_system_prompt_sha256.empty() ||
        policy.require_base_fingerprint || !policy.expected_base_fingerprint.empty() ||
        policy.expected_is_oscar_rv_folded >= 0;

    std::vector<uint8_t> mbytes;
    jval mroot;
    std::vector<uint8_t> raw_sidecar_bytes;
    bool has_raw_sidecar = false;
    bool found_manifest = false;
    if (!req.is_inline) {
        const std::string cand1 = strip_extension(req.page_path) + ".manifest.json";
        const std::string cand2 = req.page_path + ".manifest.json";
        for (const std::string & cand : {cand1, cand2}) {
            mk_buf_guard mguard;
            size_t mlen = 0;
            const mk_status_t mst = mk_read_file_confined(
                matched_dir.c_str(), cand.c_str(), k_max_manifest_bytes, &mguard.ptr, &mlen);
            if (mst == MK_OK) {
                mbytes.assign(mguard.ptr, mguard.ptr + mlen);
                found_manifest = true;
                break;
            }
            if (mst == MK_ERR_SECURITY || mst == MK_ERR_SIZE_LIMIT) {
                err = "sidecar manifest rejected by confinement or size policy";
                return map_mk_status(mst);
            }
        }
        if (found_manifest) {
            if (!parse_and_verify_manifest(matched_dir, req.page_path, out.wire_bytes, mbytes,
                                           policy, out.provenance, mroot, raw_sidecar_bytes,
                                           has_raw_sidecar, err)) {
                return mongrelkv_status::security_violation;
            }
        }
    }

    // Enforce mandatory manifest provenance (blocks manifest-less bypass attempts).
    if (manifest_required && !out.provenance.present) {
        err = "manifest provenance is required by security policy (manifest-less page rejected fail closed)";
        return mongrelkv_status::security_violation;
    }
    if (policy.require_system_prompt_sha256 && out.provenance.system_prompt_sha256.empty()) {
        err = "manifest missing required system_prompt_sha256";
        return mongrelkv_status::security_violation;
    }
    if (policy.require_base_fingerprint && out.provenance.vo_basis_sha256.empty()) {
        err = "manifest missing required base_fingerprint.vo_basis_sha256";
        return mongrelkv_status::security_violation;
    }
    if (policy.expected_is_oscar_rv_folded >= 0) {
        const bool want = (policy.expected_is_oscar_rv_folded != 0);
        if (!out.provenance.has_is_oscar_rv_folded || out.provenance.is_oscar_rv_folded != want) {
            err = "manifest base_fingerprint.is_oscar_rv_folded does not match serving policy";
            return mongrelkv_status::security_violation;
        }
    }

    // Verify expected CRC32 and SHA-256 directly against the already-computed fast digests
    // (constant time, exact same error codes/semantics as mk_verify_page_security), then run
    // mk_verify_page_security with check_crc32=0 and expected_sha256_hex=nullptr so it enforces
    // system_prompt_sha256 / vo_basis_sha256 without re-hashing the full page buffer.
    if (req.check_crc32 && out.crc32 != req.expected_crc32) {
        err = std::string("MongrelKV page security verification failed: ") + mk_status_str(MK_ERR_CRC_MISMATCH);
        return map_mk_status(MK_ERR_CRC_MISMATCH);
    }
    const std::string exp_sha_lo = to_lower_ascii(req.expected_sha256);
    if (!exp_sha_lo.empty()) {
        uint8_t exp_digest[MK_SHA256_BYTES];
        if (mk_hex_decode_32(exp_sha_lo.c_str(), exp_digest) != MK_OK ||
            !mk_ct_eq(digest, exp_digest, MK_SHA256_BYTES)) {
            err = std::string("MongrelKV page security verification failed: ") + mk_status_str(MK_ERR_DIGEST_MISMATCH);
            return map_mk_status(MK_ERR_DIGEST_MISMATCH);
        }
    }

    mk_security_expectations_t exp{};
    exp.check_crc32 = 0;
    exp.expected_crc32 = 0u;
    exp.expected_sha256_hex = nullptr;
    const std::string exp_sp_lo  = to_lower_ascii(policy.expected_system_prompt_sha256);
    const std::string exp_bf_lo  = to_lower_ascii(policy.expected_base_fingerprint);
    if (!exp_sp_lo.empty()) {
        exp.expected_system_prompt_sha256 = exp_sp_lo.c_str();
        exp.observed_system_prompt_sha256 =
            out.provenance.system_prompt_sha256.empty() ? nullptr : out.provenance.system_prompt_sha256.c_str();
    }
    if (!exp_bf_lo.empty()) {
        exp.expected_base_fingerprint_hex = exp_bf_lo.c_str();
        exp.observed_base_fingerprint_hex =
            out.provenance.vo_basis_sha256.empty() ? nullptr : out.provenance.vo_basis_sha256.c_str();
    }
    const mk_status_t sec_st = mk_verify_page_security(out.wire_bytes.data(), out.wire_bytes.size(), &exp);
    if (sec_st != MK_OK) {
        err = std::string("MongrelKV page security verification failed: ") + mk_status_str(sec_st);
        return map_mk_status(sec_st);
    }

    // Spec/SECURITY.md section 2.3: Hybrid pages (MHSP/CHSP) require captured_token_origin == 0,
    // pos_offset == 0, binary envelope fingerprint checks, and manifest<->envelope cross-checks.
    const bool hmac_active = policy.require_hmac || !policy.hmac_key.empty();
    if (out.format == mongrelkv_page_format::mhsp || out.format == mongrelkv_page_format::chsp) {
        if (out.provenance.captured_token_origin != 0) {
            err = "hybrid manifest captured_token_origin must be absent, null, or 0";
            return mongrelkv_status::security_violation;
        }
        if (req.pos_offset != 0) {
            err = "hybrid pages require pos_offset == 0";
            return mongrelkv_status::invalid_request;
        }
        mk_hybrid_envelope_t hyb_env{};
        const mk_status_t est = mk_hybrid_envelope_decode(out.wire_bytes.data(), out.wire_bytes.size(), &hyb_env);
        if (est != MK_OK) {
            err = std::string("hybrid envelope decode failed: ") + mk_status_str(est);
            return map_mk_status(est);
        }
        auto check_env_fp = [&](const std::string & want_hex, const uint8_t got[MK_FINGERPRINT_BYTES],
                                const char * label) -> bool {
            if (want_hex.empty()) return true;
            const std::string norm = trim_lower_ascii(want_hex);
            uint8_t want_b[MK_FINGERPRINT_BYTES];
            if (!is_valid_hex64(norm) || mk_hex_decode_32(norm.c_str(), want_b) != MK_OK ||
                !mk_ct_eq(got, want_b, MK_FINGERPRINT_BYTES)) {
                err = std::string("hybrid envelope ") + label + " mismatch";
                return false;
            }
            return true;
        };
        if (!check_env_fp(policy.expected_model_fingerprint, hyb_env.model_fingerprint, "model_fingerprint") ||
            !check_env_fp(policy.expected_tokenizer_fingerprint, hyb_env.tokenizer_fingerprint, "tokenizer_fingerprint") ||
            !check_env_fp(policy.expected_adapter_fingerprint, hyb_env.adapter_fingerprint, "adapter_fingerprint")) {
            return mongrelkv_status::security_violation;
        }
        if (found_manifest) {
            auto it_n = mroot.obj.find("n_pos");
            if (it_n != mroot.obj.end() && it_n->second.kind != jval::kind_t::null_v) {
                if (it_n->second.kind != jval::kind_t::int_v || it_n->second.i < 0 ||
                    (uint64_t) it_n->second.i != hyb_env.n_pos) {
                    err = "hybrid manifest n_pos does not match binary envelope";
                    return mongrelkv_status::security_violation;
                }
            }
            auto it_t = mroot.obj.find("tmax");
            if (it_t != mroot.obj.end() && it_t->second.kind != jval::kind_t::null_v) {
                if (it_t->second.kind != jval::kind_t::int_v || it_t->second.i < 0 ||
                    (uint64_t) it_t->second.i != hyb_env.tmax) {
                    err = "hybrid manifest tmax does not match binary envelope";
                    return mongrelkv_status::security_violation;
                }
            }
            auto it_f = mroot.obj.find("family");
            if (it_f != mroot.obj.end() && it_f->second.kind != jval::kind_t::null_v) {
                const char * exp_fam = (out.format == mongrelkv_page_format::mhsp) ? "qwen4" : "cascade";
                if (it_f->second.kind != jval::kind_t::str_v || it_f->second.s != exp_fam) {
                    err = "hybrid manifest family does not match binary envelope";
                    return mongrelkv_status::security_violation;
                }
            }
            auto it_r = mroot.obj.find("representation_kind");
            if (it_r != mroot.obj.end() && it_r->second.kind == jval::kind_t::str_v && !it_r->second.s.empty()) {
                const char * exp_rep = (out.format == mongrelkv_page_format::mhsp)
                                           ? "qwen4_hybrid_state"
                                           : "cascade_hybrid_state";
                if (it_r->second.s != exp_rep) {
                    err = "hybrid manifest representation_kind does not match binary envelope";
                    return mongrelkv_status::security_violation;
                }
            }
            auto check_mf_fp = [&](const char * key, const uint8_t env_fp[MK_FINGERPRINT_BYTES],
                                   bool allow_empty) -> bool {
                auto it = mroot.obj.find(key);
                if (it == mroot.obj.end() || it->second.kind == jval::kind_t::null_v) return true;
                if (it->second.kind != jval::kind_t::str_v) {
                    err = std::string("hybrid manifest ") + key + " must be a string";
                    return false;
                }
                if (allow_empty && it->second.s.empty()) return true;
                return check_env_fp(it->second.s, env_fp, key);
            };
            if (!check_mf_fp("model_fingerprint", hyb_env.model_fingerprint, true) ||
                !check_mf_fp("tokenizer_fingerprint", hyb_env.tokenizer_fingerprint, true) ||
                !check_mf_fp("adapter_fingerprint", hyb_env.adapter_fingerprint, true) ||
                !check_mf_fp("prefix_token_sha256", hyb_env.prefix_token_sha256, false)) {
                return mongrelkv_status::security_violation;
            }
            if (hmac_active || mroot.obj.find("memory_id") != mroot.obj.end()) {
                if (!verify_hybrid_manifest_bundle_no_rehash(
                        hyb_env, mbytes, has_raw_sidecar, out.provenance, policy, err)) {
                    return mongrelkv_status::security_violation;
                }
            }
        }
    } else if (out.format == mongrelkv_page_format::mkkv) {
        const int64_t delta_pos = req.pos_offset - out.provenance.captured_token_origin;
        if (req.pos_offset > 0 || delta_pos != 0) {
            mk_mkkv_guard mg;
            const mk_status_t pst = mk_mkkv_parse(out.wire_bytes.data(), out.wire_bytes.size(), 0, &mg.page);
            if (pst != MK_OK) {
                err = std::string("MKKV parse failed: ") + mk_status_str(pst);
                return map_mk_status(pst);
            }
            for (size_t li = 0; li < mg.page.n_layers; ++li) {
                if (!mg.page.layers[li].is_global) {
                    err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
                    return mongrelkv_status::invalid_request;
                }
            }
        }
        if (!policy.expected_model_fingerprint.empty()) {
            const std::string want_m = trim_lower_ascii(policy.expected_model_fingerprint);
            if (!is_valid_hex64(want_m) || !is_valid_hex64(out.provenance.model_fingerprint) ||
                !mk_ct_eq_hex32(out.provenance.model_fingerprint.c_str(), want_m.c_str())) {
                err = "MKKV manifest model_fingerprint missing or mismatch";
                return mongrelkv_status::security_violation;
            }
        }
    }

    // Compute cryptographic multi-tenant prefix-cache isolation salt.
    out.isolation_salt = mongrelkv_compute_cache_salt(
        req.tenant_id,
        (uint32_t) req.pos_offset,
        out.provenance.system_prompt_sha256,
        out.provenance.vo_basis_sha256,
        {out.sha256_hex});
    if (out.isolation_salt.empty()) {
        err = "failed to compute canonical MongrelKV prefix-cache isolation salt";
        return mongrelkv_status::security_violation;
    }
    return mongrelkv_status::ok;
}

// ==============================================================================================================
// MHSP v1/v2 <-> Q4RS v1 translation (Qwen4 GDN + QSA + PLE + MTP) + Bounded Hydrated Q4RS Cache (I7)
// ==============================================================================================================

namespace {

constexpr size_t k_default_hydrated_cache_bytes   = 256u * 1024u * 1024u;
constexpr size_t k_default_hydrated_cache_entries = 16u;

struct cached_q4rs_entry {
    std::shared_ptr<const std::vector<uint8_t>> q4rs;
    std::vector<int32_t> tok_hist;
    uint32_t n_layers = 0;
    uint8_t  model_fp[MK_FINGERPRINT_BYTES]   = {};
    uint8_t  tok_fp[MK_FINGERPRINT_BYTES]     = {};
    uint8_t  adapter_fp[MK_FINGERPRINT_BYTES] = {};
    size_t   accounted_bytes = 0;
};

class hydrated_q4rs_cache {
  public:
    hydrated_q4rs_cache() {
        max_bytes_   = env_size_mb("MAYA_MONGRELKV_HYDRATED_CACHE_MB", k_default_hydrated_cache_bytes);
        max_entries_ = env_size_count("MAYA_MONGRELKV_HYDRATED_CACHE_ENTRIES", k_default_hydrated_cache_entries);
    }

    std::shared_ptr<const cached_q4rs_entry> get(const std::string & key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) {
            ++misses_;
            return {};
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        return it->second->second;
    }

    bool put(const std::string & key, std::shared_ptr<const cached_q4rs_entry> entry) {
        if (!entry) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (max_entries_ == 0u || max_bytes_ == 0u || entry->accounted_bytes > max_bytes_) {
            return false;
        }
        auto it = map_.find(key);
        if (it != map_.end()) {
            total_bytes_ -= it->second->second->accounted_bytes;
            lru_.erase(it->second);
            map_.erase(it);
        }
        evict_locked(entry->accounted_bytes, 1u);
        if (lru_.size() >= max_entries_ || total_bytes_ + entry->accounted_bytes > max_bytes_) {
            return false;
        }
        total_bytes_ += entry->accounted_bytes;
        lru_.emplace_front(key, std::move(entry));
        map_[key] = lru_.begin();
        return true;
    }

    void set_limits(size_t max_bytes, size_t max_entries) {
        std::lock_guard<std::mutex> lk(mu_);
        max_bytes_   = max_bytes;
        max_entries_ = max_entries;
        evict_locked(0u, 0u);
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        lru_.clear();
        total_bytes_ = 0u;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        hits_ = 0u;
        misses_ = 0u;
        evictions_ = 0u;
    }

    mongrelkv_hydrated_cache_stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        mongrelkv_hydrated_cache_stats s;
        s.hits        = hits_;
        s.misses      = misses_;
        s.evictions   = evictions_;
        s.entries     = lru_.size();
        s.total_bytes = total_bytes_;
        s.max_bytes   = max_bytes_;
        s.max_entries = max_entries_;
        return s;
    }

  private:
    static size_t env_size_mb(const char * name, size_t fallback) {
        const char * v = std::getenv(name);
        if (!v || !*v || !std::isdigit(static_cast<unsigned char>(v[0]))) return fallback;
        errno = 0;
        char * end = nullptr;
        const unsigned long long mb = std::strtoull(v, &end, 10);
        if (errno == ERANGE || !end || *end != '\0') return fallback;
        if (mb > (std::numeric_limits<size_t>::max() >> 20u)) return fallback;
        return static_cast<size_t>(mb) << 20u;
    }

    static size_t env_size_count(const char * name, size_t fallback) {
        const char * v = std::getenv(name);
        if (!v || !*v || !std::isdigit(static_cast<unsigned char>(v[0]))) return fallback;
        errno = 0;
        char * end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        if (errno == ERANGE || !end || *end != '\0') return fallback;
        if (n > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) return fallback;
        return static_cast<size_t>(n);
    }

    void evict_locked(size_t incoming_bytes, size_t incoming_entries) {
        while (!lru_.empty() &&
               (lru_.size() + incoming_entries > max_entries_ ||
                total_bytes_ + incoming_bytes > max_bytes_ ||
                max_entries_ == 0u || max_bytes_ == 0u)) {
            auto last = std::prev(lru_.end());
            total_bytes_ -= last->second->accounted_bytes;
            map_.erase(last->first);
            lru_.erase(last);
            ++evictions_;
        }
    }

    mutable std::mutex mu_;
    size_t max_bytes_   = k_default_hydrated_cache_bytes;
    size_t max_entries_ = k_default_hydrated_cache_entries;
    size_t total_bytes_ = 0u;
    uint64_t hits_      = 0u;
    uint64_t misses_    = 0u;
    uint64_t evictions_ = 0u;
    using list_t = std::list<std::pair<std::string, std::shared_ptr<const cached_q4rs_entry>>>;
    list_t lru_;
    std::unordered_map<std::string, list_t::iterator> map_;
};

hydrated_q4rs_cache & global_hydrated_q4rs_cache() {
    static hydrated_q4rs_cache cache;
    return cache;
}

std::string build_q4rs_cache_key(
    const std::string & tenant_id,
    const std::string & page_sha256,
    uint32_t page_crc32,
    int64_t pos_offset,
    const std::string & backend_kv_type,
    bool mtp_enabled,
    const hparams & hp) {
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    auto feed_str = [&](const std::string & s) {
        const uint32_t n = (uint32_t) s.size();
        const uint8_t le[4] = {
            (uint8_t) (n & 0xFFu), (uint8_t) ((n >> 8u) & 0xFFu),
            (uint8_t) ((n >> 16u) & 0xFFu), (uint8_t) ((n >> 24u) & 0xFFu),
        };
        mk_sha256_update(&ctx, le, 4u);
        if (!s.empty()) mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(s.data()), s.size());
    };
    auto feed_u64 = [&](uint64_t v) {
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = (uint8_t) ((v >> (i * 8)) & 0xFFu);
        mk_sha256_update(&ctx, le, 8u);
    };
    static const uint8_t tag[] = "maya:q4rs_cache_v1:";
    mk_sha256_update(&ctx, tag, sizeof(tag) - 1u);
    feed_str(tenant_id);
    feed_str(page_sha256);
    feed_u64((uint64_t) page_crc32);
    feed_u64((uint64_t) pos_offset);
    feed_str(backend_kv_type);
    feed_u64(mtp_enabled ? 1u : 0u);
    feed_u64(hp.n_embd);
    feed_u64(hp.n_layer);
    feed_u64(hp.head_dim);
    feed_u64(hp.indexer_head_size);
    feed_u64(hp.kpool);
    feed_u64(hp.hc_mult);
    feed_u64(hp.ssm_n_group);
    feed_u64(hp.ssm_dt_rank);
    feed_u64(hp.ssm_d_state);
    feed_u64(hp.ssm_d_conv);
    feed_u64(hp.n_vocab);
    feed_u64(hp.has_ple() ? 1u : 0u);
    feed_u64(hp.ple_conv_kernel);
    feed_u64(hp.ple_ngram_size);
    feed_u64(hp.is_recr.size());
    for (bool b : hp.is_recr) {
        const uint8_t x = b ? 1u : 0u;
        mk_sha256_update(&ctx, &x, 1u);
    }
    feed_u64(hp.is_ple.size());
    for (bool b : hp.is_ple) {
        const uint8_t x = b ? 1u : 0u;
        mk_sha256_update(&ctx, &x, 1u);
    }
    feed_u64(hp.n_head_kv.size());
    for (uint32_t nh : hp.n_head_kv) feed_u64(nh);
    uint8_t dig[MK_SHA256_BYTES];
    char hex[MK_SHA256_HEX_LEN + 1u];
    mk_sha256_final(&ctx, dig);
    mk_hex_encode(dig, MK_SHA256_BYTES, hex);
    return std::string(hex, MK_SHA256_HEX_LEN);
}

mongrelkv_status mongrelkv_mhsp_to_q4rs_impl(
    const uint8_t * wire,
    size_t wire_len,
    const hparams & hp,
    const std::string & backend_kv_type,
    bool mtp_enabled,
    int64_t n_ctx,
    int64_t pos_offset,
    const mongrelkv_policy & policy,
    std::vector<uint8_t> & out_q4rs,
    std::vector<int32_t> & out_tok_hist,
    uint32_t & out_n_layers,
    uint8_t * out_model_fp,
    uint8_t * out_tok_fp,
    uint8_t * out_adapter_fp,
    std::string & err) {
    out_q4rs.clear();
    out_tok_hist.clear();
    out_n_layers = 0;

    if (pos_offset != 0) {
        err = "MHSP pages are full-prefix state snapshots and require pos_offset == 0";
        return mongrelkv_status::invalid_request;
    }
    if (wire == nullptr || wire_len == 0) {
        err = "empty MHSP payload";
        return mongrelkv_status::invalid_request;
    }
    if (backend_kv_type != "f32" && backend_kv_type != "f16" && backend_kv_type != "q8") {
        err = "unsupported backend KV type for MHSP hydration: " + backend_kv_type;
        return mongrelkv_status::unsupported_architecture;
    }

    // Phase 1: Decode MHSP v1/v2 wire bytes via <mongrelkv.h> (checks framing, 256 MiB wire & expanded
    // FP32 ceilings, enable_thinking == 0, finite KV/indexer/conv/PLE/last_h, canonical Int8Group32).
    mk_mhsp_guard mg;
    const mk_status_t dst = mk_mhsp_decode(wire, wire_len, &mg.page);
    if (dst != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(dst);
        return map_mk_status(dst);
    }
    const mk_mhsp_page_t & pg = mg.page;
    const mk_mhsp_header_t & h = pg.header;

    // Verify optional hybrid envelope fingerprints via <mongrelkv.h>.
    uint8_t exp_m[MK_SHA256_BYTES], exp_t[MK_SHA256_BYTES], exp_a[MK_SHA256_BYTES];
    bool has_m = false, has_t = false, has_a = false;
    if (!decode_optional_fp_hex(policy.expected_model_fingerprint, exp_m, has_m, err) ||
        !decode_optional_fp_hex(policy.expected_tokenizer_fingerprint, exp_t, has_t, err) ||
        !decode_optional_fp_hex(policy.expected_adapter_fingerprint, exp_a, has_a, err)) {
        return mongrelkv_status::invalid_request;
    }
    if ((has_m && !mk_ct_eq(pg.envelope.model_fingerprint, exp_m, MK_FINGERPRINT_BYTES)) ||
        (has_t && !mk_ct_eq(pg.envelope.tokenizer_fingerprint, exp_t, MK_FINGERPRINT_BYTES)) ||
        (has_a && !mk_ct_eq(pg.envelope.adapter_fingerprint, exp_a, MK_FINGERPRINT_BYTES))) {
        err = "MHSP envelope fingerprint mismatch";
        return mongrelkv_status::security_violation;
    }

    // Verify prefix_token_sha256 matches SHA-256(LE u32 tok_hist[0..n_pos]).
    if (pg.tok_hist_len != (size_t) pg.envelope.n_pos) {
        err = "MHSP tok_hist length mismatch";
        return mongrelkv_status::invalid_request;
    }
    {
        uint8_t tok_digest[MK_SHA256_BYTES];
        hash_tok_hist_le32(pg.tok_hist, pg.tok_hist_len, tok_digest);
        if (!mk_ct_eq(tok_digest, pg.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
            err = "MHSP envelope prefix_token_sha256 does not match tok_hist";
            return mongrelkv_status::security_violation;
        }
    }

    // Verify exact Qwen4 model geometry compatibility.
    const int64_t n_pos = (int64_t) pg.envelope.n_pos;
    if (n_pos <= 0 || n_pos > n_ctx) {
        err = "MHSP n_pos exceeds active context length";
        return mongrelkv_status::capacity_exceeded;
    }

    uint32_t model_n_attn = 0;
    uint32_t model_n_gdn  = 0;
    std::vector<uint32_t> attn_layers;
    std::vector<uint32_t> gdn_layers;
    uint32_t model_ple_index = 0;
    bool model_has_ple = hp.has_ple();
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (il < hp.is_recr.size() && hp.is_recr[il]) {
            ++model_n_gdn;
            gdn_layers.push_back(il);
        } else {
            ++model_n_attn;
            attn_layers.push_back(il);
        }
        if (il < hp.is_ple.size() && hp.is_ple[il]) {
            model_ple_index = il;
        }
    }
    if (h.hidden != hp.n_embd ||
        h.n_layers != hp.n_layer ||
        h.n_qsa != model_n_attn ||
        h.n_gdn != model_n_gdn ||
        h.head_dim != hp.head_dim ||
        h.idx_hd != hp.indexer_head_size ||
        h.idx_kpool != hp.kpool ||
        h.hc != hp.hc_mult ||
        h.gdn_nk != hp.ssm_n_group ||
        h.gdn_nv != hp.ssm_dt_rank ||
        h.gdn_dk != hp.ssm_d_state ||
        h.gdn_dv != hp.ssm_d_state ||
        h.gdn_dconv != hp.ssm_d_conv ||
        h.vocab != hp.n_vocab) {
        err = "MHSP header geometry does not match loaded Qwen4 model";
        return mongrelkv_status::geometry_mismatch;
    }
    if (model_has_ple) {
        if (h.ple_index != model_ple_index ||
            h.ple_conv_k != hp.ple_conv_kernel ||
            h.ple_ngram != hp.ple_ngram_size) {
            err = "MHSP PLE header geometry does not match loaded Qwen4 model";
            return mongrelkv_status::geometry_mismatch;
        }
    } else if (pg.ple_conv_len != 0u) {
        err = "MHSP carries PLE conv state for a model without PLE";
        return mongrelkv_status::geometry_mismatch;
    }
    if ((h.has_mtp != 0u) != mtp_enabled) {
        err = "MHSP has_mtp flag does not match engine MTP configuration";
        return mongrelkv_status::geometry_mismatch;
    }
    for (uint32_t il : attn_layers) {
        if (il >= hp.n_head_kv.size() || hp.n_head_kv[il] != h.n_kv_heads) {
            err = "MHSP n_kv_heads does not match model attention layer";
            return mongrelkv_status::geometry_mismatch;
        }
    }

    // Index MHSP layer rows by layer_id and verify 1:1 coverage with model layers.
    std::vector<const mk_mhsp_layer_t *> attn_rows(hp.n_layer, nullptr);
    std::vector<const mk_mhsp_layer_t *> gdn_rows(hp.n_layer, nullptr);
    const mk_mhsp_layer_t * mtp_row = nullptr;

    for (size_t r = 0; r < pg.n_layer_rows; ++r) {
        const mk_mhsp_layer_t & lr = pg.layers[r];
        if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (lr.row.layer_id >= hp.n_layer || !hp.is_recr[lr.row.layer_id] || gdn_rows[lr.row.layer_id] != nullptr) {
                err = "MHSP GDN layer row invalid, mismatched, or duplicated";
                return mongrelkv_status::geometry_mismatch;
            }
            if ((lr.row.presence & (MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV)) !=
                (MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV)) {
                err = "MHSP GDN layer missing required conv_state or recurrent state";
                return mongrelkv_status::geometry_mismatch;
            }
            gdn_rows[lr.row.layer_id] = &lr;
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (lr.row.layer_id >= hp.n_layer || hp.is_recr[lr.row.layer_id] || attn_rows[lr.row.layer_id] != nullptr) {
                err = "MHSP QSA layer row invalid, mismatched, or duplicated";
                return mongrelkv_status::geometry_mismatch;
            }
            if ((lr.row.presence & MK_MHSP_PRESENCE_KV) == 0u) {
                err = "MHSP QSA layer missing required KV cache";
                return mongrelkv_status::geometry_mismatch;
            }
            if (hp.is_qsa(lr.row.layer_id)) {
                if ((lr.row.presence & MK_MHSP_PRESENCE_INDEXER) == 0u) {
                    err = "MHSP QSA layer missing required indexer ring/pooled keys";
                    return mongrelkv_status::geometry_mismatch;
                }
                if (lr.row.pool_stride != hp.kpool ||
                    lr.row.pool_stride > MK_MHSP_INDEXER_RING_ENTRIES ||
                    lr.row.n_pool != (uint32_t) (n_pos / (int64_t) hp.kpool)) {
                    err = "MHSP QSA indexer pool_stride/n_pool mismatches model kpool";
                    return mongrelkv_status::geometry_mismatch;
                }
            }
            attn_rows[lr.row.layer_id] = &lr;
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            if (!mtp_enabled || lr.row.layer_id != hp.n_layer || mtp_row != nullptr ||
                (lr.row.presence & MK_MHSP_PRESENCE_KV) == 0u) {
                err = "MHSP MTP layer row invalid, duplicated, or unexpected";
                return mongrelkv_status::geometry_mismatch;
            }
            mtp_row = &lr;
        } else {
            err = "MHSP contains unsupported layer_type";
            return mongrelkv_status::invalid_request;
        }
    }
    for (uint32_t il : attn_layers) {
        if (attn_rows[il] == nullptr) {
            err = "MHSP missing attention layer row required by model";
            return mongrelkv_status::geometry_mismatch;
        }
    }
    for (uint32_t il : gdn_layers) {
        if (gdn_rows[il] == nullptr) {
            err = "MHSP missing GDN layer row required by model";
            return mongrelkv_status::geometry_mismatch;
        }
    }
    if (mtp_enabled && mtp_row == nullptr) {
        err = "MHSP missing required MTP layer row";
        return mongrelkv_status::geometry_mismatch;
    }

    // Pre-validate geometry & GDN/PLE buffer lengths and compute exact Q4RS byte capacity before allocating.
    if (hp.ssm_n_group == 0 || hp.ssm_dt_rank == 0 || (hp.ssm_dt_rank % hp.ssm_n_group) != 0) {
        err = "invalid GDN head geometry for HF-grouped <-> GGUF-tiled V-head permutation";
        return mongrelkv_status::geometry_mismatch;
    }
    const size_t hk = (size_t) hp.ssm_n_group;
    const size_t hv = (size_t) hp.ssm_dt_rank;
    const size_t vpk = hv / hk;
    const size_t s_dim = (size_t) hp.ssm_d_state;
    const size_t qk_ch = 2u * hk * s_dim;
    const size_t k1 = (size_t) (hp.ssm_d_conv - 1u);
    const size_t cd = (size_t) hp.gdn_conv_dim();
    const size_t ssm_elems = (size_t) hp.gdn_ssm_state_floats();
    const size_t head_elems = s_dim * s_dim;
    const size_t ple_hist = (size_t) hp.ple_hist();
    const size_t hc_dim = (size_t) hp.hc_dim();

    for (uint32_t il : gdn_layers) {
        const mk_mhsp_layer_t & lr = *gdn_rows[il];
        if (lr.gdn_conv_len != cd * k1 || lr.gdn_state_len != ssm_elems) {
            err = "MHSP GDN buffer length mismatch";
            return mongrelkv_status::geometry_mismatch;
        }
    }
    if (pg.ple_conv_len != ple_hist * hc_dim) {
        err = "MHSP ple_conv element count mismatch";
        return mongrelkv_status::geometry_mismatch;
    }
    if (pg.last_h_nextn_len != hc_dim) {
        err = "MHSP last_h_nextn element count mismatch";
        return mongrelkv_status::geometry_mismatch;
    }

    const size_t kv_elems = (size_t) n_pos * (size_t) h.n_kv_heads * (size_t) h.head_dim;
    const bool kv_same_type =
        (backend_kv_type == "f16" && h.kv_type == MK_HYBRID_KV_F16) ||
        (backend_kv_type == "q8"  && h.kv_type == MK_HYBRID_KV_Q8_0);
    size_t dst_kv_bytes = 0u;
    if (!kv_packed_byte_len(kv_elems, h.head_dim, backend_kv_type, dst_kv_bytes, err)) {
        return mongrelkv_status::invalid_request;
    }

    // Compute exact Q4RS output size so we do a single upfront reserve with zero reallocations.
    size_t total_q4rs_bytes = 4u + 4u + 12u * 8u + 4u;  // fixed header (108 B)
    auto add_q4rs_bytes = [&](size_t n) -> bool {
        return checked_add_size(total_q4rs_bytes, n, total_q4rs_bytes);
    };
    auto add_attn_layer_size = [&](uint32_t il, const mk_mhsp_layer_t & lr) -> bool {
        const size_t kv_sz = kv_same_type ? lr.kv_bytes_len : dst_kv_bytes;
        if (!add_q4rs_bytes(8u + 8u + kv_sz + 8u + kv_sz)) {
            return false;
        }
        if (hp.is_qsa(il)) {
            const size_t idx_dim = (size_t) hp.indexer_head_size;
            const size_t n_pool = (size_t) (n_pos / (int64_t) hp.kpool);
            size_t kraw_bytes = 0u;
            size_t kpool_bytes = 0u;
            if (!kv_packed_byte_len((size_t) n_pos * idx_dim, hp.indexer_head_size, backend_kv_type, kraw_bytes, err)) {
                return false;
            }
            if (n_pool > 0u &&
                !kv_packed_byte_len(n_pool * idx_dim, hp.indexer_head_size, backend_kv_type, kpool_bytes, err)) {
                return false;
            }
            if (!add_q4rs_bytes(8u + kraw_bytes + 8u + kpool_bytes)) {
                return false;
            }
        } else {
            if (!add_q4rs_bytes(16u)) {
                return false;
            }
        }
        return true;
    };

    if (!add_q4rs_bytes(8u + (size_t) n_pos * 16u + 4u)) {
        err = "Q4RS size overflow";
        return mongrelkv_status::capacity_exceeded;
    }
    for (uint32_t il : attn_layers) {
        if (!add_attn_layer_size(il, *attn_rows[il])) {
            if (err.empty()) err = "Q4RS size overflow";
            return mongrelkv_status::invalid_request;
        }
    }
    {
        size_t gdn_per_layer = 0u, gdn_total = 0u;
        if (!checked_add_size(8u + cd * k1 * sizeof(float), 8u + ssm_elems * sizeof(float), gdn_per_layer) ||
            !checked_mul_size(gdn_per_layer, gdn_layers.size(), gdn_total) ||
            !add_q4rs_bytes(4u + gdn_total) ||
            !add_q4rs_bytes(8u + hc_dim * ple_hist * sizeof(float)) ||
            !add_q4rs_bytes(8u + hc_dim * sizeof(float))) {
            err = "Q4RS size overflow";
            return mongrelkv_status::capacity_exceeded;
        }
    }
    if (mtp_enabled) {
        if (!add_q4rs_bytes(8u + (size_t) n_pos * 16u + 4u) ||
            !add_attn_layer_size(hp.n_layer, *mtp_row)) {
            if (err.empty()) err = "Q4RS size overflow";
            return mongrelkv_status::invalid_request;
        }
    } else {
        if (!add_q4rs_bytes(12u)) {
            err = "Q4RS size overflow";
            return mongrelkv_status::capacity_exceeded;
        }
    }

    // Build complete Q4RS v1 record in memory before touching backend state (two-phase atomic).
    std::vector<uint8_t> q4rs;
    q4rs.reserve(total_q4rs_bytes);
    q4rs_writer w{q4rs};
    w.u32(k_q4rs_magic);
    w.u32(k_q4rs_version);
    w.u64((uint64_t) hp.n_embd);
    w.u64((uint64_t) hp.hc_mult);
    w.u64((uint64_t) hp.n_layer);
    w.u64((uint64_t) attn_layers.size());
    w.u64((uint64_t) gdn_layers.size());
    w.u64((uint64_t) hp.indexer_head_size);
    w.u64((uint64_t) hp.kpool);
    w.u64((uint64_t) hp.gdn_conv_dim());
    w.u64((uint64_t) hp.ssm_d_conv);
    w.u64((uint64_t) hp.ssm_dt_rank);
    w.u64((uint64_t) hp.ssm_d_state);
    w.u64((uint64_t) hp.ple_hist());
    w.u32(mtp_enabled ? 1u : 0u);

    struct kv_convert_job {
        const uint8_t * src = nullptr;
        size_t          src_len = 0u;
        size_t          dst_off = 0u;
        size_t          dst_len = 0u;
    };
    std::vector<kv_convert_job> kv_jobs;
    if (!kv_same_type) {
        kv_jobs.reserve((attn_layers.size() + (mtp_enabled ? 1u : 0u)) * 2u);
    }

    std::vector<float> kraw_tail_f32;
    std::vector<uint8_t> packed;

    auto write_attn_layer = [&](uint32_t il, const mk_mhsp_layer_t & lr) -> bool {
        const uint64_t nkv = (uint64_t) h.n_kv_heads * (uint64_t) h.head_dim;
        w.u64(nkv);

        for (int which = 0; which < 2; ++which) {
            const uint8_t * src = (which == 0) ? lr.k_bytes : lr.v_bytes;
            w.u64((uint64_t) kv_elems);
            if (kv_same_type) {
                // Wire bytes already validated finite by mk_mhsp_decode().
                w.bytes(src, lr.kv_bytes_len);
            } else {
                // Defer fused F16 <-> Q8_0 / F32 conversion into this exact disjoint slice of q4rs
                // so all mismatched KV tensors convert directly in parallel with zero FP32 heap buffers.
                const size_t dst_off = q4rs.size();
                q4rs.resize(dst_off + dst_kv_bytes);
                kv_jobs.push_back(kv_convert_job{src, lr.kv_bytes_len, dst_off, dst_kv_bytes});
            }
        }

        if (hp.is_qsa(il)) {
            // Reconstruct kraw [n_pos, idx_dim] from 64-entry indexer ring (ring[p & 63]) for the
            // active tail [max(0, n_pos - 64), n_pos); earlier already-pooled cells are zero in all
            // backend KV formats ("f32", "f16", "q8") so emit prefix zeros directly without allocating
            // or scalar-packing [0, n_pos - 64).
            // MTP rows omit MK_MHSP_PRESENCE_INDEXER per spec/MHSP-v2.md §4.1; zero-fill when absent.
            const size_t idx_dim = (size_t) hp.indexer_head_size;
            const size_t kraw_total_elems = (size_t) n_pos * idx_dim;
            const bool has_idx = (lr.row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u;
            w.u64((uint64_t) kraw_total_elems);
            if (!has_idx || lr.indexer_ring == nullptr) {
                size_t total_kraw_bytes = 0u;
                if (!kv_packed_byte_len(kraw_total_elems, hp.indexer_head_size, backend_kv_type,
                                        total_kraw_bytes, err)) {
                    return false;
                }
                w.zero_bytes(total_kraw_bytes);
            } else {
                const int64_t ring_start = std::max<int64_t>(0, n_pos - (int64_t) MK_MHSP_INDEXER_RING_ENTRIES);
                const size_t prefix_rows = (size_t) ring_start;
                const size_t tail_rows = (size_t) (n_pos - ring_start);
                if (prefix_rows > 0u) {
                    size_t prefix_bytes = 0u;
                    if (!kv_packed_byte_len(prefix_rows * idx_dim, hp.indexer_head_size, backend_kv_type,
                                            prefix_bytes, err)) {
                        return false;
                    }
                    w.zero_bytes(prefix_bytes);
                }
                kraw_tail_f32.resize(tail_rows * idx_dim);
                for (int64_t p = ring_start; p < n_pos; ++p) {
                    const size_t slot = (size_t) (p & (int64_t) (MK_MHSP_INDEXER_RING_ENTRIES - 1u));
                    std::memcpy(kraw_tail_f32.data() + (size_t) (p - ring_start) * idx_dim,
                                lr.indexer_ring + slot * idx_dim,
                                idx_dim * sizeof(float));
                }
                if (!pack_kv_for_backend(kraw_tail_f32.data(), kraw_tail_f32.size(), hp.indexer_head_size,
                                         backend_kv_type, packed, err)) {
                    return false;
                }
                w.bytes(packed.data(), packed.size());
            }

            const size_t n_pool = (size_t) (n_pos / (int64_t) hp.kpool);
            const size_t pool_elems = n_pool * idx_dim;
            w.u64((uint64_t) pool_elems);
            if (n_pool > 0u) {
                if (has_idx && lr.indexer_pooled_keys != nullptr) {
                    if (!pack_kv_for_backend(lr.indexer_pooled_keys, pool_elems, hp.indexer_head_size,
                                             backend_kv_type, packed, err)) {
                        return false;
                    }
                    w.bytes(packed.data(), packed.size());
                } else {
                    size_t pool_bytes = 0u;
                    if (!kv_packed_byte_len(pool_elems, hp.indexer_head_size, backend_kv_type,
                                            pool_bytes, err)) {
                        return false;
                    }
                    w.zero_bytes(pool_bytes);
                }
            }
        } else {
            w.u64(0);
            w.u64(0);
        }
        return true;
    };

    // Trunk block_mem
    w.u64((uint64_t) n_pos);
    for (int64_t p = 0; p < n_pos; ++p) {
        const int32_t tok = pg.tok_hist[(size_t) p];
        w.u32((uint32_t) tok);
        w.u32((uint32_t) p);
        w.u32((uint32_t) p);
        w.u32((uint32_t) p);
    }
    w.u32((uint32_t) attn_layers.size());
    for (uint32_t il : attn_layers) {
        if (!write_attn_layer(il, *attn_rows[il])) {
            return mongrelkv_status::invalid_request;
        }
    }

    // Linear (GDN) layers:
    //   Project Maya CPU (q4_ref.cpp) and GPU (gpu/q4k_gdn.h) use GGUF-tiled V-head pairing
    //   (kh = h % Hk -> gguf_h = v * Hk + qh), whereas canonical MHSP stores HF-grouped V-heads
    //   (hf_h = qh * vpk + v, vpk = Hv / Hk). Permute V-heads symmetrically on BOTH gdn_state
    //   and the V-slice of gdn_conv_state!
    //   conv: MHSP [(d_conv - 1), cd] (HF-grouped V) -> Q4RS [cd, (d_conv - 1)] (GGUF-tiled V)
    //   ssm:  MHSP [NV, DV, DK] (HF-grouped V)       -> Q4RS [Hv, S, S]        (GGUF-tiled V)
    std::vector<float> conv_t(cd * k1);
    std::vector<float> ssm_t(ssm_elems);

    w.u32((uint32_t) gdn_layers.size());
    for (uint32_t il : gdn_layers) {
        const mk_mhsp_layer_t & lr = *gdn_rows[il];
        // Q & K conv channels keep channel indices unchanged; transpose [k1, c] -> [c, k1].
        for (size_t t = 0; t < k1; ++t) {
            for (size_t c = 0; c < qk_ch; ++c) {
                conv_t[c * k1 + t] = lr.gdn_conv_state[t * cd + c];
            }
        }
        // V conv channels + GDN recurrent state permute hf_h (qh * vpk + v) -> gguf_h (v * hk + qh).
        for (size_t qh = 0; qh < hk; ++qh) {
            for (size_t v = 0; v < vpk; ++v) {
                const size_t hf_h   = qh * vpk + v;
                const size_t gguf_h = v * hk + qh;
                std::memcpy(ssm_t.data() + gguf_h * head_elems,
                            lr.gdn_state + hf_h * head_elems,
                            head_elems * sizeof(float));
                for (size_t dv = 0; dv < s_dim; ++dv) {
                    const size_t src_c = qk_ch + hf_h * s_dim + dv;
                    const size_t dst_c = qk_ch + gguf_h * s_dim + dv;
                    for (size_t t = 0; t < k1; ++t) {
                        conv_t[dst_c * k1 + t] = lr.gdn_conv_state[t * cd + src_c];
                    }
                }
            }
        }
        w.f32_vec(conv_t.data(), (uint64_t) conv_t.size());
        w.f32_vec(ssm_t.data(), (uint64_t) ssm_elems);
    }

    // PLE convolution history: MHSP [ple_hist, hc_dim] -> Q4RS [hc_dim, ple_hist] transpose.
    std::vector<float> ple_t(hc_dim * ple_hist);
    for (size_t t = 0; t < ple_hist; ++t) {
        for (size_t c = 0; c < hc_dim; ++c) {
            ple_t[c * ple_hist + t] = pg.ple_conv[t * hc_dim + c];
        }
    }
    w.f32_vec(ple_t.data(), (uint64_t) ple_t.size());

    // last_h_nextn [hc_dim]
    w.f32_vec(pg.last_h_nextn, (uint64_t) hc_dim);

    // MTP block_mem
    if (mtp_enabled) {
        w.u64((uint64_t) n_pos);
        for (int64_t p = 0; p < n_pos; ++p) {
            const int32_t tok = pg.tok_hist[(size_t) p];
            w.u32((uint32_t) tok);
            w.u32((uint32_t) p);
            w.u32((uint32_t) p);
            w.u32((uint32_t) p);
        }
        w.u32(1u);
        if (!write_attn_layer(hp.n_layer, *mtp_row)) {
            return mongrelkv_status::invalid_request;
        }
    } else {
        w.u64(0);
        w.u32(0);
    }

    // Execute deferred fused KV conversions directly into disjoint pre-sized slices of q4rs.
    if (!kv_jobs.empty()) {
        const size_t total_kv_elems = kv_jobs.size() * kv_elems;
        const size_t hw = std::max<size_t>(1u, (size_t) std::thread::hardware_concurrency());
        const size_t n_workers = (total_kv_elems >= 65536u && kv_jobs.size() > 1u)
                                     ? std::min<size_t>(kv_jobs.size(), std::min<size_t>(hw, 8u))
                                     : 1u;
        if (n_workers <= 1u) {
            for (const kv_convert_job & job : kv_jobs) {
                if (!convert_hybrid_kv_fused(
                        job.src, job.src_len, h.kv_type, backend_kv_type,
                        kv_elems, h.head_dim, q4rs.data() + job.dst_off, job.dst_len, err)) {
                    return mongrelkv_status::invalid_request;
                }
            }
        } else {
            std::atomic<size_t> next_idx{0u};
            std::atomic<bool> failed{false};
            std::vector<std::string> worker_errs(n_workers);
            std::vector<std::exception_ptr> worker_ex(n_workers);

            auto worker_fn = [&](size_t tid) {
                try {
                    for (;;) {
                        if (failed.load(std::memory_order_relaxed)) {
                            return;
                        }
                        const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                        if (idx >= kv_jobs.size()) {
                            return;
                        }
                        const kv_convert_job & job = kv_jobs[idx];
                        std::string local_err;
                        if (!convert_hybrid_kv_fused(
                                job.src, job.src_len, h.kv_type, backend_kv_type,
                                kv_elems, h.head_dim, q4rs.data() + job.dst_off, job.dst_len, local_err)) {
                            worker_errs[tid] = std::move(local_err);
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                } catch (...) {
                    worker_ex[tid] = std::current_exception();
                    failed.store(true, std::memory_order_relaxed);
                }
            };

            {
                join_all pool;
                pool.threads.reserve(n_workers - 1u);
                for (size_t tid = 1u; tid < n_workers; ++tid) {
                    pool.threads.emplace_back(worker_fn, tid);
                }
                worker_fn(0u);
                pool.join();
            }

            for (size_t tid = 0u; tid < n_workers; ++tid) {
                if (worker_ex[tid]) {
                    std::rethrow_exception(worker_ex[tid]);
                }
            }
            for (size_t tid = 0u; tid < n_workers; ++tid) {
                if (!worker_errs[tid].empty()) {
                    err = std::move(worker_errs[tid]);
                    return mongrelkv_status::invalid_request;
                }
            }
        }
    }

    if (out_model_fp)   std::memcpy(out_model_fp, pg.envelope.model_fingerprint, MK_FINGERPRINT_BYTES);
    if (out_tok_fp)     std::memcpy(out_tok_fp, pg.envelope.tokenizer_fingerprint, MK_FINGERPRINT_BYTES);
    if (out_adapter_fp) std::memcpy(out_adapter_fp, pg.envelope.adapter_fingerprint, MK_FINGERPRINT_BYTES);
    out_q4rs = std::move(q4rs);
    out_tok_hist.assign(pg.tok_hist, pg.tok_hist + pg.tok_hist_len);
    out_n_layers = (uint32_t) pg.n_layer_rows;
    return mongrelkv_status::ok;
}

}  // namespace

mongrelkv_status mongrelkv_mhsp_to_q4rs(
    const uint8_t * wire,
    size_t wire_len,
    const hparams & hp,
    const std::string & backend_kv_type,
    bool mtp_enabled,
    int64_t n_ctx,
    int64_t pos_offset,
    const mongrelkv_policy & policy,
    std::vector<uint8_t> & out_q4rs,
    std::vector<int32_t> & out_tok_hist,
    uint32_t & out_n_layers,
    std::string & err) {
    return mongrelkv_mhsp_to_q4rs_impl(
        wire, wire_len, hp, backend_kv_type, mtp_enabled, n_ctx, pos_offset, policy,
        out_q4rs, out_tok_hist, out_n_layers, nullptr, nullptr, nullptr, err);
}

mongrelkv_hydrated_cache_stats mongrelkv_get_hydrated_cache_stats() {
    return global_hydrated_q4rs_cache().stats();
}

void mongrelkv_set_hydrated_cache_limits(size_t max_bytes, size_t max_entries) {
    global_hydrated_q4rs_cache().set_limits(max_bytes, max_entries);
}

void mongrelkv_clear_hydrated_cache() {
    global_hydrated_q4rs_cache().clear();
}

void mongrelkv_reset_hydrated_cache_stats() {
    global_hydrated_q4rs_cache().reset_stats();
}

mongrelkv_status mongrelkv_q4rs_to_mhsp(
    const uint8_t * q4rs,
    size_t q4rs_len,
    const hparams & hp,
    const std::string & backend_kv_type,
    bool mtp_enabled,
    uint32_t tmax,
    uint8_t mhsp_kv_type,
    int recurrent_quant,
    const uint8_t model_fp[32],
    const uint8_t tok_fp[32],
    const uint8_t adapter_fp[32],
    std::vector<uint8_t> & out_mhsp,
    std::string & err) {
    out_mhsp.clear();
    if (q4rs == nullptr || q4rs_len == 0) {
        err = "empty Q4RS buffer";
        return mongrelkv_status::invalid_request;
    }
    if (backend_kv_type != "f32") {
        err = "mongrelkv_q4rs_to_mhsp currently extracts from f32 Q4RS records";
        return mongrelkv_status::unsupported_architecture;
    }
    if (mhsp_kv_type != MK_HYBRID_KV_F16 && mhsp_kv_type != MK_HYBRID_KV_Q8_0) {
        err = "MHSP kv_type must be F16 (0) or Q8_0 (1)";
        return mongrelkv_status::invalid_request;
    }
    mk_hybrid_recurrent_quant_t rquant = MK_RECURRENT_FP32;
    if (recurrent_quant == 0) rquant = MK_RECURRENT_FP32;
    else if (recurrent_quant == 1) rquant = MK_RECURRENT_INT8_G32;
    else if (recurrent_quant == 2) rquant = MK_RECURRENT_BF16;
    else {
        err = "invalid recurrent_quant selector";
        return mongrelkv_status::invalid_request;
    }

    q4rs_reader r{q4rs, q4rs_len};
    uint32_t magic = 0, ver = 0;
    if (!r.u32(magic) || magic != k_q4rs_magic || !r.u32(ver) || ver != k_q4rs_version) {
        err = "invalid Q4RS header";
        return mongrelkv_status::invalid_request;
    }

    std::vector<uint32_t> attn_layers, gdn_layers;
    uint32_t ple_index = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (il < hp.is_recr.size() && hp.is_recr[il]) gdn_layers.push_back(il);
        else attn_layers.push_back(il);
        if (il < hp.is_ple.size() && hp.is_ple[il]) ple_index = il;
    }
    const uint64_t expect_geo[12] = {
        hp.n_embd, hp.hc_mult, hp.n_layer, attn_layers.size(), gdn_layers.size(),
        hp.indexer_head_size, hp.kpool, hp.gdn_conv_dim(), hp.ssm_d_conv,
        hp.ssm_dt_rank, hp.ssm_d_state, hp.ple_hist()
    };
    for (uint64_t eg : expect_geo) {
        uint64_t g = 0;
        if (!r.u64(g) || g != eg) {
            err = "Q4RS geometry mismatch";
            return mongrelkv_status::geometry_mismatch;
        }
    }
    uint32_t r_mtp = 0;
    if (!r.u32(r_mtp) || r_mtp != (mtp_enabled ? 1u : 0u)) {
        err = "Q4RS MTP flag mismatch";
        return mongrelkv_status::geometry_mismatch;
    }

    // Parse trunk block_mem.
    uint64_t n_pos64 = 0;
    if (!r.u64(n_pos64) || n_pos64 == 0 || n_pos64 > tmax) {
        err = "Q4RS n_pos out of range for MHSP";
        return mongrelkv_status::invalid_request;
    }
    const uint32_t n_pos = (uint32_t) n_pos64;
    std::vector<int32_t> tok_hist(n_pos);
    for (uint32_t p = 0; p < n_pos; ++p) {
        uint32_t tok = 0, pos = 0, y = 0, x = 0;
        if (!r.u32(tok) || !r.u32(pos) || !r.u32(y) || !r.u32(x)) {
            err = "truncated Q4RS cells";
            return mongrelkv_status::invalid_request;
        }
        tok_hist[p] = (int32_t) tok;
    }
    uint32_t n_attn_in = 0;
    if (!r.u32(n_attn_in) || n_attn_in != attn_layers.size()) {
        err = "Q4RS attention layer count mismatch";
        return mongrelkv_status::geometry_mismatch;
    }

    struct extracted_attn {
        std::vector<uint8_t> k_bytes;
        std::vector<uint8_t> v_bytes;
        std::vector<float>   ring;
        std::vector<float>   kpool;
        bool                 is_qsa = false;
    };
    std::vector<extracted_attn> trunk_attn(attn_layers.size());
    const std::string target_kv_str = (mhsp_kv_type == MK_HYBRID_KV_F16) ? "f16" : "q8";

    auto read_attn_mem = [&](uint32_t il, extracted_attn & dst) -> bool {
        const uint64_t nkv = (uint64_t) hp.n_head_kv[il] * (uint64_t) hp.head_dim;
        uint64_t r_nkv = 0;
        if (!r.u64(r_nkv) || r_nkv != nkv) return false;
        std::vector<float> kf, vf;
        if (!r.f32_vec(kf, (uint64_t) n_pos * nkv) || !r.f32_vec(vf, (uint64_t) n_pos * nkv)) return false;
        if (!pack_kv_for_backend(kf.data(), kf.size(), hp.head_dim, target_kv_str, dst.k_bytes, err) ||
            !pack_kv_for_backend(vf.data(), vf.size(), hp.head_dim, target_kv_str, dst.v_bytes, err)) {
            return false;
        }
        dst.is_qsa = hp.is_qsa(il);
        if (dst.is_qsa) {
            std::vector<float> kraw;
            if (!r.f32_vec(kraw, (uint64_t) n_pos * hp.indexer_head_size)) return false;
            if (!r.f32_vec(dst.kpool, (uint64_t) (n_pos / hp.kpool) * hp.indexer_head_size)) return false;
            const size_t idx_dim = (size_t) hp.indexer_head_size;
            dst.ring.assign(MK_MHSP_INDEXER_RING_ENTRIES * idx_dim, 0.0f);
            const uint32_t start = n_pos > MK_MHSP_INDEXER_RING_ENTRIES
                                       ? (n_pos - (uint32_t) MK_MHSP_INDEXER_RING_ENTRIES)
                                       : 0u;
            for (uint32_t p = start; p < n_pos; ++p) {
                const size_t slot = (size_t) (p & (MK_MHSP_INDEXER_RING_ENTRIES - 1u));
                std::memcpy(dst.ring.data() + slot * idx_dim, kraw.data() + (size_t) p * idx_dim,
                            idx_dim * sizeof(float));
            }
        } else {
            uint64_t z0 = 0, z1 = 0;
            if (!r.u64(z0) || z0 != 0 || !r.u64(z1) || z1 != 0) return false;
        }
        return true;
    };

    for (size_t j = 0; j < attn_layers.size(); ++j) {
        if (!read_attn_mem(attn_layers[j], trunk_attn[j])) {
            if (err.empty()) err = "failed reading Q4RS trunk attention cache";
            return mongrelkv_status::invalid_request;
        }
    }

    uint32_t n_gdn_in = 0;
    if (!r.u32(n_gdn_in) || n_gdn_in != gdn_layers.size()) {
        err = "Q4RS GDN layer count mismatch";
        return mongrelkv_status::geometry_mismatch;
    }
    if (hp.ssm_n_group == 0 || hp.ssm_dt_rank == 0 || (hp.ssm_dt_rank % hp.ssm_n_group) != 0) {
        err = "invalid GDN head geometry for GGUF-tiled -> HF-grouped V-head permutation";
        return mongrelkv_status::geometry_mismatch;
    }
    const size_t hk = (size_t) hp.ssm_n_group;
    const size_t hv = (size_t) hp.ssm_dt_rank;
    const size_t vpk = hv / hk;
    const size_t s_dim = (size_t) hp.ssm_d_state;
    const size_t qk_ch = 2u * hk * s_dim;
    const size_t k1 = (size_t) (hp.ssm_d_conv - 1u);
    const size_t cd = (size_t) hp.gdn_conv_dim();
    const size_t ssm_elems = (size_t) hp.gdn_ssm_state_floats();
    const size_t head_elems = s_dim * s_dim;
    std::vector<std::vector<float>> gdn_convs(gdn_layers.size());
    std::vector<std::vector<float>> gdn_states(gdn_layers.size());
    for (size_t j = 0; j < gdn_layers.size(); ++j) {
        std::vector<float> q4_conv, q4_ssm;
        if (!r.f32_vec(q4_conv, (uint64_t) (cd * k1)) || !r.f32_vec(q4_ssm, (uint64_t) ssm_elems)) {
            err = "truncated Q4RS GDN state";
            return mongrelkv_status::invalid_request;
        }
        // Permute GGUF-tiled (v * hk + qh) -> canonical MHSP HF-grouped (qh * vpk + v) on both conv V-slice and state!
        gdn_convs[j].resize(k1 * cd);
        gdn_states[j].resize(ssm_elems);
        for (size_t t = 0; t < k1; ++t) {
            for (size_t c = 0; c < qk_ch; ++c) {
                gdn_convs[j][t * cd + c] = q4_conv[c * k1 + t];
            }
        }
        for (size_t qh = 0; qh < hk; ++qh) {
            for (size_t v = 0; v < vpk; ++v) {
                const size_t hf_h   = qh * vpk + v;
                const size_t gguf_h = v * hk + qh;
                std::memcpy(gdn_states[j].data() + hf_h * head_elems,
                            q4_ssm.data() + gguf_h * head_elems,
                            head_elems * sizeof(float));
                for (size_t dv = 0; dv < s_dim; ++dv) {
                    const size_t src_c = qk_ch + gguf_h * s_dim + dv;
                    const size_t dst_c = qk_ch + hf_h * s_dim + dv;
                    for (size_t t = 0; t < k1; ++t) {
                        gdn_convs[j][t * cd + dst_c] = q4_conv[src_c * k1 + t];
                    }
                }
            }
        }
    }

    const size_t ple_hist = (size_t) hp.ple_hist();
    const size_t hc_dim = (size_t) hp.hc_dim();
    std::vector<float> q4_ple, ple_mhsp(ple_hist * hc_dim), last_h;
    if (!r.f32_vec(q4_ple, (uint64_t) (hc_dim * ple_hist)) || !r.f32_vec(last_h, (uint64_t) hc_dim)) {
        err = "truncated Q4RS PLE or last_h buffer";
        return mongrelkv_status::invalid_request;
    }
    // Transpose [hc_dim, ple_hist] -> MHSP [ple_hist, hc_dim].
    for (size_t t = 0; t < ple_hist; ++t) {
        for (size_t c = 0; c < hc_dim; ++c) {
            ple_mhsp[t * hc_dim + c] = q4_ple[c * ple_hist + t];
        }
    }

    extracted_attn mtp_attn;
    if (mtp_enabled) {
        uint64_t mn = 0;
        if (!r.u64(mn) || mn != n_pos) {
            err = "Q4RS MTP length mismatch";
            return mongrelkv_status::invalid_request;
        }
        const uint8_t * skip_cells = nullptr;
        if (!r.take((size_t) mn * 16u, skip_cells)) {
            err = "truncated Q4RS MTP cells";
            return mongrelkv_status::invalid_request;
        }
        uint32_t ml = 0;
        if (!r.u32(ml) || ml != 1u || !read_attn_mem(hp.n_layer, mtp_attn)) {
            if (err.empty()) err = "failed reading Q4RS MTP memory";
            return mongrelkv_status::invalid_request;
        }
    } else {
        uint64_t z0 = 0;
        uint32_t z1 = 0;
        if (!r.u64(z0) || z0 != 0 || !r.u32(z1) || z1 != 0) {
            err = "unexpected MTP memory in Q4RS";
            return mongrelkv_status::invalid_request;
        }
    }
    if (r.left != 0) {
        err = "trailing bytes in Q4RS buffer";
        return mongrelkv_status::invalid_request;
    }

    // Assemble mk_mhsp_page_t (non-owning pointers into local vectors) and call mk_mhsp_encode().
    mk_mhsp_page_t mp{};
    std::memcpy(mp.envelope.magic, "MHSP", 4);
    mp.envelope.version = (rquant == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
    mp.envelope.n_pos = n_pos;
    mp.envelope.tmax = tmax;
    if (model_fp)   std::memcpy(mp.envelope.model_fingerprint, model_fp, MK_FINGERPRINT_BYTES);
    if (tok_fp)     std::memcpy(mp.envelope.tokenizer_fingerprint, tok_fp, MK_FINGERPRINT_BYTES);
    if (adapter_fp) std::memcpy(mp.envelope.adapter_fingerprint, adapter_fp, MK_FINGERPRINT_BYTES);
    hash_tok_hist_le32(tok_hist.data(), tok_hist.size(), mp.envelope.prefix_token_sha256);

    mp.header.hidden = hp.n_embd;
    mp.header.n_layers = hp.n_layer;
    mp.header.n_qsa = (uint32_t) attn_layers.size();
    mp.header.n_gdn = (uint32_t) gdn_layers.size();
    mp.header.n_kv_heads = attn_layers.empty() ? 1u : hp.n_head_kv[attn_layers[0]];
    mp.header.head_dim = hp.head_dim;
    mp.header.idx_hd = hp.indexer_head_size;
    mp.header.idx_kpool = hp.kpool;
    mp.header.ple_index = ple_index;
    mp.header.hc = hp.hc_mult;
    mp.header.gdn_nk = hp.ssm_n_group;
    mp.header.gdn_nv = hp.ssm_dt_rank;
    mp.header.gdn_dk = hp.ssm_d_state;
    mp.header.gdn_dv = hp.ssm_d_state;
    mp.header.gdn_dconv = hp.ssm_d_conv;
    mp.header.ple_conv_k = hp.has_ple() ? hp.ple_conv_kernel : 1u;
    mp.header.ple_ngram = hp.has_ple() ? hp.ple_ngram_size : 0u;
    mp.header.vocab = hp.n_vocab;
    mp.header.kv_type = mhsp_kv_type;
    mp.header.has_mtp = mtp_enabled ? 1u : 0u;
    mp.header.enable_thinking = 0u;
    mp.header.reserved = 0u;

    std::vector<mk_mhsp_layer_t> rows(hp.n_layer + (mtp_enabled ? 1u : 0u));
    size_t ai = 0, gi = 0;
    const uint32_t stride = hp.kpool > 0 ? hp.kpool : 1u;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        mk_mhsp_layer_t & lr = rows[il];
        lr.row.layer_id = (uint16_t) il;
        lr.row.pool_stride = stride;
        lr.row.n_pool = n_pos / stride;
        lr.row.reserved = 0u;
        if (hp.is_recr[il]) {
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
            lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
            lr.gdn_conv_state = gdn_convs[gi].data();
            lr.gdn_conv_len = gdn_convs[gi].size();
            lr.gdn_state = gdn_states[gi].data();
            lr.gdn_state_len = gdn_states[gi].size();
            ++gi;
        } else {
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
            lr.row.presence = MK_MHSP_PRESENCE_KV | (trunk_attn[ai].is_qsa ? MK_MHSP_PRESENCE_INDEXER : 0u);
            lr.k_bytes = trunk_attn[ai].k_bytes.data();
            lr.v_bytes = trunk_attn[ai].v_bytes.data();
            lr.kv_bytes_len = trunk_attn[ai].k_bytes.size();
            if (trunk_attn[ai].is_qsa) {
                lr.indexer_ring = trunk_attn[ai].ring.data();
                lr.indexer_ring_len = trunk_attn[ai].ring.size();
                lr.indexer_pooled_keys = trunk_attn[ai].kpool.empty() ? nullptr : trunk_attn[ai].kpool.data();
                lr.indexer_pooled_len = trunk_attn[ai].kpool.size();
            }
            ++ai;
        }
    }
    if (mtp_enabled) {
        mk_mhsp_layer_t & lr = rows[hp.n_layer];
        lr.row.layer_id = (uint16_t) hp.n_layer;
        lr.row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
        // Per spec/MHSP-v2.md §4.1, MTP row permits only MK_MHSP_PRESENCE_KV (no indexer).
        lr.row.presence = MK_MHSP_PRESENCE_KV;
        lr.row.pool_stride = stride;
        lr.row.n_pool = n_pos / stride;
        lr.k_bytes = mtp_attn.k_bytes.data();
        lr.v_bytes = mtp_attn.v_bytes.data();
        lr.kv_bytes_len = mtp_attn.k_bytes.size();
    }

    mp.layers = rows.data();
    mp.n_layer_rows = rows.size();
    mp.ple_conv = ple_mhsp.empty() ? nullptr : ple_mhsp.data();
    mp.ple_conv_len = ple_mhsp.size();
    mp.tok_hist = tok_hist.data();
    mp.tok_hist_len = tok_hist.size();
    mp.last_h_nextn = last_h.data();
    mp.last_h_nextn_len = last_h.size();

    mk_buf_guard out_guard;
    size_t out_len = 0;
    const mk_status_t est = mk_mhsp_encode(&mp, rquant, &out_guard.ptr, &out_len);
    if (est != MK_OK) {
        err = std::string("mk_mhsp_encode failed: ") + mk_status_str(est);
        return map_mk_status(est);
    }
    out_mhsp.assign(out_guard.ptr, out_guard.ptr + out_len);
    return mongrelkv_status::ok;
}

mongrelkv_status mongrelkv_validate_chsp_fail_closed(
    const uint8_t * wire,
    size_t wire_len,
    const mongrelkv_policy & policy,
    std::string & err) {
    mk_chsp_guard cg;
    const mk_status_t st = mk_chsp_decode(wire, wire_len, &cg.page);
    if (st != MK_OK) {
        err = std::string("CHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    uint8_t exp_m[MK_SHA256_BYTES], exp_t[MK_SHA256_BYTES], exp_a[MK_SHA256_BYTES];
    bool has_m = false, has_t = false, has_a = false;
    if (!decode_optional_fp_hex(policy.expected_model_fingerprint, exp_m, has_m, err) ||
        !decode_optional_fp_hex(policy.expected_tokenizer_fingerprint, exp_t, has_t, err) ||
        !decode_optional_fp_hex(policy.expected_adapter_fingerprint, exp_a, has_a, err)) {
        return mongrelkv_status::invalid_request;
    }
    if ((has_m && !mk_ct_eq(cg.page.envelope.model_fingerprint, exp_m, MK_FINGERPRINT_BYTES)) ||
        (has_t && !mk_ct_eq(cg.page.envelope.tokenizer_fingerprint, exp_t, MK_FINGERPRINT_BYTES)) ||
        (has_a && !mk_ct_eq(cg.page.envelope.adapter_fingerprint, exp_a, MK_FINGERPRINT_BYTES))) {
        err = "CHSP envelope fingerprint mismatch";
        return mongrelkv_status::security_violation;
    }
    err = "UnsupportedArchitecture: Project Maya does not run Cascade 3 / Mamba-2 (CHSP) models";
    return mongrelkv_status::unsupported_architecture;
}

mongrelkv_status mongrelkv_validate_mkkv_fail_closed(
    const uint8_t * wire,
    size_t wire_len,
    std::string & err) {
    mk_mkkv_guard mg;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, 0, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    err = "UnsupportedArchitecture: MKKV attention-only pages cannot hydrate Qwen4 GDN/PLE models (use MHSP v1/v2)";
    return mongrelkv_status::unsupported_architecture;
}

mongrelkv_inject_result mongrelkv_inject_q4_backend(
    backend & be,
    int32_t seq,
    const hparams & hp,
    const mongrelkv_policy & policy,
    const mongrelkv_load_request & req) {
    mongrelkv_inject_result res;
    mongrelkv_loaded_page loaded;
    res.status = mongrelkv_load_and_verify(policy, req, loaded, res.error);
    if (res.status != mongrelkv_status::ok) {
        return res;
    }
    res.format = loaded.format;
    res.page_sha256 = loaded.sha256_hex;
    res.isolation_salt = loaded.isolation_salt;

    if (loaded.format == mongrelkv_page_format::chsp) {
        res.status = mongrelkv_validate_chsp_fail_closed(
            loaded.wire_bytes.data(), loaded.wire_bytes.size(), policy, res.error);
        return res;
    }
    if (loaded.format == mongrelkv_page_format::mkkv) {
        res.status = mongrelkv_validate_mkkv_fail_closed(
            loaded.wire_bytes.data(), loaded.wire_bytes.size(), res.error);
        return res;
    }
    if (loaded.format != mongrelkv_page_format::mhsp) {
        res.status = mongrelkv_status::invalid_request;
        res.error = "unsupported MongrelKV page format";
        return res;
    }
    if (!be.state_io()) {
        res.status = mongrelkv_status::unsupported_architecture;
        res.error = "backend does not support state_io() required for atomic MHSP hydration";
        return res;
    }

    const backend_info & bi = be.info();
    const std::string cache_key = build_q4rs_cache_key(
        req.tenant_id, loaded.sha256_hex, loaded.crc32, req.pos_offset, bi.kv_type, bi.mtp, hp);

    std::shared_ptr<const cached_q4rs_entry> cached = global_hydrated_q4rs_cache().get(cache_key);
    if (cached) {
        if (req.pos_offset != 0) {
            res.status = mongrelkv_status::invalid_request;
            res.error = "MHSP pages are full-prefix state snapshots and require pos_offset == 0";
            return res;
        }
        // Re-check per-request envelope fingerprints and active context capacity on every cache hit!
        uint8_t exp_m[MK_SHA256_BYTES], exp_t[MK_SHA256_BYTES], exp_a[MK_SHA256_BYTES];
        bool has_m = false, has_t = false, has_a = false;
        if (!decode_optional_fp_hex(policy.expected_model_fingerprint, exp_m, has_m, res.error) ||
            !decode_optional_fp_hex(policy.expected_tokenizer_fingerprint, exp_t, has_t, res.error) ||
            !decode_optional_fp_hex(policy.expected_adapter_fingerprint, exp_a, has_a, res.error)) {
            res.status = mongrelkv_status::invalid_request;
            return res;
        }
        if ((has_m && !mk_ct_eq(cached->model_fp, exp_m, MK_FINGERPRINT_BYTES)) ||
            (has_t && !mk_ct_eq(cached->tok_fp, exp_t, MK_FINGERPRINT_BYTES)) ||
            (has_a && !mk_ct_eq(cached->adapter_fp, exp_a, MK_FINGERPRINT_BYTES))) {
            res.status = mongrelkv_status::security_violation;
            res.error = "MHSP envelope fingerprint mismatch";
            return res;
        }
        if (cached->tok_hist.empty() || (int64_t) cached->tok_hist.size() > bi.n_ctx) {
            res.status = mongrelkv_status::capacity_exceeded;
            res.error = "MHSP n_pos exceeds active context length";
            return res;
        }
        try {
            be.seq_read(seq, cached->q4rs->data(), cached->q4rs->size());
        } catch (const std::exception & e) {
            res.status = mongrelkv_status::invalid_request;
            res.error = std::string("atomic MHSP seq_read failed: ") + e.what();
            return res;
        }
        res.n_tokens = (uint32_t) cached->tok_hist.size();
        res.n_layers = cached->n_layers;
        res.prefix_tokens = cached->tok_hist;
        res.status = mongrelkv_status::ok;
        return res;
    }

    auto q4rs_buf = std::make_shared<std::vector<uint8_t>>();
    std::vector<int32_t> tok_hist;
    uint32_t n_layers = 0;
    uint8_t model_fp[MK_FINGERPRINT_BYTES]   = {};
    uint8_t tok_fp[MK_FINGERPRINT_BYTES]     = {};
    uint8_t adapter_fp[MK_FINGERPRINT_BYTES] = {};
    res.status = mongrelkv_mhsp_to_q4rs_impl(
        loaded.wire_bytes.data(), loaded.wire_bytes.size(),
        hp, bi.kv_type, bi.mtp, bi.n_ctx, req.pos_offset, policy,
        *q4rs_buf, tok_hist, n_layers, model_fp, tok_fp, adapter_fp, res.error);
    if (res.status != mongrelkv_status::ok) {
        return res;
    }

    // Phase 2: Atomic commit into live backend sequence via seq_read() (leaves seq untouched on error).
    try {
        be.seq_read(seq, q4rs_buf->data(), q4rs_buf->size());
    } catch (const std::exception & e) {
        res.status = mongrelkv_status::invalid_request;
        res.error = std::string("atomic MHSP seq_read failed: ") + e.what();
        return res;
    }

    // Populate bounded hydrated Q4RS cache after verified decode + successful seq_read.
    {
        auto ent = std::make_shared<cached_q4rs_entry>();
        ent->q4rs = q4rs_buf;
        ent->tok_hist = tok_hist;
        ent->n_layers = n_layers;
        std::memcpy(ent->model_fp, model_fp, MK_FINGERPRINT_BYTES);
        std::memcpy(ent->tok_fp, tok_fp, MK_FINGERPRINT_BYTES);
        std::memcpy(ent->adapter_fp, adapter_fp, MK_FINGERPRINT_BYTES);
        ent->accounted_bytes = sizeof(cached_q4rs_entry) + cache_key.size() +
                               q4rs_buf->size() + tok_hist.size() * sizeof(int32_t);
        global_hydrated_q4rs_cache().put(cache_key, std::move(ent));
    }

    res.n_tokens = (uint32_t) tok_hist.size();
    res.n_layers = n_layers;
    res.prefix_tokens = std::move(tok_hist);
    res.status = mongrelkv_status::ok;
    return res;
}

// ==============================================================================================================
// MKKV v1/v2 sparse global-only KV cache + FP64 RoPE rebasing + empty-SWA semantics
// ==============================================================================================================

sparse_kv_cache::sparse_kv_cache(std::vector<sparse_layer_config> layers, uint32_t max_tokens)
    : max_tokens_(max_tokens) {
    layers_.reserve(layers.size());
    for (const auto & cfg : layers) {
        sparse_kv_layer_buffer buf;
        buf.config = cfg;
        const size_t cap = (size_t) max_tokens_ * (size_t) cfg.n_kv_heads * (size_t) cfg.head_dim;
        buf.k.assign(cap, 0.0f);
        buf.v.assign(cap, 0.0f);
        buf.populated.assign(max_tokens_, 0u);
        layers_.push_back(std::move(buf));
    }
}

void sparse_kv_cache::clear() {
    for (auto & lb : layers_) {
        std::fill(lb.k.begin(), lb.k.end(), 0.0f);
        std::fill(lb.v.begin(), lb.v.end(), 0.0f);
        std::fill(lb.populated.begin(), lb.populated.end(), 0u);
    }
    seq_len_ = 0;
    isolation_salt_.clear();
    swa_skips_.clear();
}

const sparse_kv_layer_buffer * sparse_kv_cache::find_layer(uint16_t layer_id) const {
    for (const auto & lb : layers_) {
        if (lb.config.layer_id == layer_id) return &lb;
    }
    return nullptr;
}

sparse_kv_layer_buffer * sparse_kv_cache::find_layer_mut(uint16_t layer_id) {
    for (auto & lb : layers_) {
        if (lb.config.layer_id == layer_id) return &lb;
    }
    return nullptr;
}

bool sparse_kv_cache::append_token_kv(uint16_t layer_id, const float * k_row, const float * v_row, size_t elems) {
    sparse_kv_layer_buffer * lb = find_layer_mut(layer_id);
    if (lb == nullptr || seq_len_ >= max_tokens_ || k_row == nullptr || v_row == nullptr) {
        return false;
    }
    const size_t stride = (size_t) lb->config.n_kv_heads * (size_t) lb->config.head_dim;
    if (elems != stride) {
        return false;
    }
    for (size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(k_row[i]) || !std::isfinite(v_row[i])) {
            return false;
        }
    }
    const size_t off = (size_t) seq_len_ * stride;
    std::memcpy(lb->k.data() + off, k_row, stride * sizeof(float));
    std::memcpy(lb->v.data() + off, v_row, stride * sizeof(float));
    lb->populated[seq_len_] = 1u;
    return true;
}

void sparse_kv_cache::advance_seq_len(uint32_t new_len) {
    if (new_len <= max_tokens_) {
        seq_len_ = new_len;
    }
}

mongrelkv_status sparse_kv_cache::hydrate_mkkv(
    const uint8_t * wire,
    size_t wire_len,
    int64_t pos_offset,
    int64_t captured_token_origin,
    const sparse_rope_config & rope,
    const std::string & isolation_salt,
    bool strict_bolt_geometry,
    std::string & err) {
    if (wire == nullptr || wire_len == 0) {
        err = "empty MKKV payload";
        return mongrelkv_status::invalid_request;
    }
    if (pos_offset < 0 || captured_token_origin < 0) {
        err = "pos_offset and captured_token_origin must be non-negative";
        return mongrelkv_status::invalid_request;
    }
    if (isolation_salt.rfind("mongrelkv:", 0) != 0) {
        err = "isolation_salt must carry the cryptographic mongrelkv: prefix";
        return mongrelkv_status::security_violation;
    }

    // Phase 1: Parse MKKV v1/v2 via <mongrelkv.h>.
    mk_mkkv_guard mg;
    const mk_status_t pst = mk_mkkv_parse(wire, wire_len, strict_bolt_geometry ? 1 : 0, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    const mk_mkkv_page_t & pg = mg.page;
    if (pg.scope == MK_SCOPE_GENERIC_MLA) {
        err = "MKKV scope_id=9 (generic_mla K-only 1-plane) is not supported by two-plane K/V sparse_kv_cache";
        return mongrelkv_status::unsupported_architecture;
    }
    if (pos_offset > (int64_t) UINT32_MAX) {
        err = "pos_offset exceeds 32-bit range";
        return mongrelkv_status::invalid_request;
    }
    if (pos_offset > (int64_t) max_tokens_ || (int64_t) pg.n_tokens > (int64_t) max_tokens_ - pos_offset) {
        err = "MKKV page at pos_offset exceeds KV cache capacity";
        return mongrelkv_status::capacity_exceeded;
    }
    const int64_t end_pos = pos_offset + (int64_t) pg.n_tokens;

    const int64_t delta_pos = pos_offset - captured_token_origin;
    if (pos_offset > 0 || delta_pos != 0) {
        for (uint16_t i = 0; i < pg.n_layers; ++i) {
            if (!pg.layers[i].is_global) {
                err = "non-zero pos_offset or RoPE delta_pos is unsupported for MKKV scopes containing local SWA layers";
                return mongrelkv_status::invalid_request;
            }
        }
    }
    if (delta_pos != 0) {
        // spec/MKKV-v2.md section 6 fail-closed restrictions.
        if (rope.has_k_norm_after_rope) {
            err = "non-zero RoPE delta_pos is forbidden when K-norm is applied after RoPE";
            return mongrelkv_status::unsupported_architecture;
        }
        if (!std::isfinite(rope.yarn_ext_factor) || rope.yarn_ext_factor != 0.0) {
            err = "non-zero RoPE delta_pos is forbidden when YaRN ext_factor != 0.0";
            return mongrelkv_status::unsupported_architecture;
        }
    }

    struct staged_layer {
        size_t             cache_idx = 0;
        std::vector<float> k;
        std::vector<float> v;
    };
    std::vector<staged_layer> staged;
    staged.reserve(pg.n_layers);
    std::vector<bool> populated_by_page(layers_.size(), false);

    for (uint16_t i = 0; i < pg.n_layers; ++i) {
        const mk_mkkv_layer_view_t & lv = pg.layers[i];
        size_t cidx = layers_.size();
        for (size_t j = 0; j < layers_.size(); ++j) {
            if (layers_[j].config.layer_id == lv.layer_id) {
                cidx = j;
                break;
            }
        }
        if (cidx == layers_.size()) {
            err = "MKKV layer_id not present in model cache geometry";
            return mongrelkv_status::geometry_mismatch;
        }
        if (populated_by_page[cidx]) {
            err = "MKKV contains duplicate layer_id";
            return mongrelkv_status::geometry_mismatch;
        }
        const sparse_layer_config & cfg = layers_[cidx].config;
        if (cfg.head_dim != lv.head_dim || cfg.n_kv_heads != pg.n_kv_heads ||
            cfg.is_global != (lv.is_global != 0u)) {
            err = "MKKV layer geometry/global flag mismatches model layer";
            return mongrelkv_status::geometry_mismatch;
        }
        const size_t n_vecs = (size_t) pg.n_tokens * (size_t) pg.n_kv_heads;
        const size_t n_elems = n_vecs * (size_t) lv.head_dim;

        staged_layer sl;
        sl.cache_idx = cidx;
        sl.k.resize(n_elems);
        sl.v.resize(n_elems);

        // Dequantize via <mongrelkv.h> (checks NaN/Inf on BF16/FP16 scales & outputs).
        const mk_status_t qst = mk_mkkv_dequantize_layer(&pg, i, sl.k.data(), sl.v.data(), n_elems);
        if (qst != MK_OK) {
            err = std::string("MKKV dequantize failed: ") + mk_status_str(qst);
            return map_mk_status(qst);
        }

        // Rebase Keys in FP64 via <mongrelkv.h> (preserves unrotated dimensions bit-for-bit).
        mk_rope_params_t rp{};
        rp.style = to_mk_rope_style(rope.style);
        rp.head_dim = lv.head_dim;
        rp.rope_dim = rope.rope_dim;
        rp.rope_base = rope.rope_base;
        rp.freq_scale = rope.freq_scale;
        rp.has_k_norm_after_rope = rope.has_k_norm_after_rope ? 1 : 0;

        const mk_status_t rst = mk_rope_rebase_keys_f32(sl.k.data(), n_vecs, delta_pos, &rp);
        if (rst != MK_OK) {
            err = std::string("MKKV RoPE rebase failed: ") + mk_status_str(rst);
            return map_mk_status(rst);
        }

        populated_by_page[cidx] = true;
        staged.push_back(std::move(sl));
    }

    // I4/MKKV: Enforce complete global-layer coverage (including scope_id=8 generic_global for
    // Gemma 4 30L/60L/E2B) and reject unpermitted partial SWA subsets fail-closed before Phase 2!
    size_t model_global_count = 0u;
    size_t page_global_count  = 0u;
    size_t model_swa_count    = 0u;
    size_t page_swa_count     = 0u;
    for (size_t j = 0; j < layers_.size(); ++j) {
        if (layers_[j].config.is_global) {
            ++model_global_count;
            if (populated_by_page[j]) ++page_global_count;
        } else {
            ++model_swa_count;
            if (populated_by_page[j]) ++page_swa_count;
        }
    }
    if (model_global_count == 0u || page_global_count != model_global_count) {
        err = "MKKV page does not cover all global attention layers of target model";
        return mongrelkv_status::geometry_mismatch;
    }
    if (page_swa_count > 0u && page_swa_count < model_swa_count && pg.scope != MK_SCOPE_FA_PLUS_22) {
        err = "MKKV page partially covers local SWA layers for an unsupported scope";
        return mongrelkv_status::geometry_mismatch;
    }

    // Phase 2: All layers validated, dequantized, and RoPE-rebased -> commit atomically.
    const bool new_context = isolation_salt.empty() || (isolation_salt_ != isolation_salt);
    if (new_context) {
        // Cross-tenant / new isolation context: clear stale SWA skip spans and scrub prior-tenant
        // data across the entire capacity of EVERY layer (both global and SWA) so [0, pos_offset)
        // and trailing slots cannot leak across tenants.
        swa_skips_.clear();
        seq_len_ = 0;
        for (sparse_kv_layer_buffer & dst : layers_) {
            std::fill(dst.k.begin(), dst.k.end(), 0.0f);
            std::fill(dst.v.begin(), dst.v.end(), 0.0f);
            std::fill(dst.populated.begin(), dst.populated.end(), 0u);
        }
    }
    for (const staged_layer & sl : staged) {
        sparse_kv_layer_buffer & dst = layers_[sl.cache_idx];
        const size_t stride = (size_t) dst.config.n_kv_heads * (size_t) dst.config.head_dim;
        const size_t off = (size_t) pos_offset * stride;
        std::memcpy(dst.k.data() + off, sl.k.data(), sl.k.size() * sizeof(float));
        std::memcpy(dst.v.data() + off, sl.v.data(), sl.v.size() * sizeof(float));
        for (uint32_t t = 0; t < pg.n_tokens; ++t) {
            dst.populated[(size_t) pos_offset + t] = 1u;
        }
    }

    // Empty-SWA semantics (spec/MKKV-v2.md section 7):
    // On same-context append, scrub [pos_offset, pos_offset + n_tokens) in omitted layers (full
    // capacity was already scrubbed above on context switch) and record the skip span so SWA
    // attention never attends to unpopulated slots or dilutes softmax.
    bool omitted_swa = false;
    for (size_t j = 0; j < layers_.size(); ++j) {
        if (populated_by_page[j]) {
            continue;
        }
        sparse_kv_layer_buffer & dst = layers_[j];
        if (!new_context) {
            const size_t stride = (size_t) dst.config.n_kv_heads * (size_t) dst.config.head_dim;
            const size_t off = (size_t) pos_offset * stride;
            const size_t span_elems = (size_t) pg.n_tokens * stride;
            std::fill(dst.k.begin() + (std::ptrdiff_t) off,
                      dst.k.begin() + (std::ptrdiff_t) (off + span_elems), 0.0f);
            std::fill(dst.v.begin() + (std::ptrdiff_t) off,
                      dst.v.begin() + (std::ptrdiff_t) (off + span_elems), 0.0f);
            for (uint32_t t = 0; t < pg.n_tokens; ++t) {
                dst.populated[(size_t) pos_offset + t] = 0u;
            }
        }
        if (!dst.config.is_global) {
            omitted_swa = true;
        }
    }
    if (omitted_swa) {
        swa_skips_.push_back(sparse_swa_skip_span{pos_offset, (int64_t) pg.n_tokens});
    }
    if ((uint32_t) end_pos > seq_len_) {
        seq_len_ = (uint32_t) end_pos;
    }
    isolation_salt_ = isolation_salt;
    return mongrelkv_status::ok;
}

std::vector<int64_t> sparse_kv_cache::visible_positions(uint16_t layer_id, int64_t query_pos) const {
    std::vector<int64_t> out;
    const sparse_kv_layer_buffer * lb = find_layer(layer_id);
    if (lb == nullptr || query_pos < 0 || seq_len_ == 0) {
        return out;
    }
    const int64_t hi = std::min<int64_t>(query_pos, (int64_t) seq_len_ - 1);
    int64_t lo = 0;
    if (!lb->config.is_global && lb->config.swa_window > 0) {
        lo = std::max<int64_t>(0, query_pos - (int64_t) lb->config.swa_window + 1);
    }
    out.reserve((size_t) std::max<int64_t>(0, hi - lo + 1));
    for (int64_t p = lo; p <= hi; ++p) {
        if (!lb->populated[(size_t) p]) {
            continue;
        }
        if (!lb->config.is_global) {
            bool skipped = false;
            for (const auto & sp : swa_skips_) {
                if (p >= sp.start && p < sp.start + sp.len) {
                    skipped = true;
                    break;
                }
            }
            if (skipped) {
                continue;
            }
        }
        out.push_back(p);
    }
    return out;
}

bool sparse_kv_cache::attend_head(
    uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
    const float * q_vec, std::vector<float> & out_vec, std::string & err) const {
    const sparse_kv_layer_buffer * lb = find_layer(layer_id);
    if (lb == nullptr || kv_head >= lb->config.n_kv_heads || q_vec == nullptr) {
        err = "invalid layer_id, kv_head, or null q_vec";
        return false;
    }
    const size_t hd = (size_t) lb->config.head_dim;
    const size_t stride = (size_t) lb->config.n_kv_heads * hd;
    const std::vector<int64_t> pos = visible_positions(layer_id, query_pos);
    out_vec.assign(hd, 0.0f);
    if (pos.empty()) {
        return true;
    }

    const double scale = 1.0 / std::sqrt((double) hd);
    std::vector<double> scores(pos.size());
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < pos.size(); ++i) {
        const float * k = lb->k.data() + (size_t) pos[i] * stride + (size_t) kv_head * hd;
        double dot = 0.0;
        for (size_t d = 0; d < hd; ++d) {
            dot += (double) q_vec[d] * (double) k[d];
        }
        scores[i] = dot * scale;
        if (scores[i] > max_s) max_s = scores[i];
    }
    double denom = 0.0;
    for (size_t i = 0; i < pos.size(); ++i) {
        scores[i] = std::exp(scores[i] - max_s);
        denom += scores[i];
    }
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        err = "non-finite attention softmax denominator";
        return false;
    }
    std::vector<double> acc(hd, 0.0);
    for (size_t i = 0; i < pos.size(); ++i) {
        const double w = scores[i] / denom;
        const float * v = lb->v.data() + (size_t) pos[i] * stride + (size_t) kv_head * hd;
        for (size_t d = 0; d < hd; ++d) {
            acc[d] += w * (double) v[d];
        }
    }
    for (size_t d = 0; d < hd; ++d) {
        out_vec[d] = (float) acc[d];
    }
    return true;
}

}  // namespace q4
