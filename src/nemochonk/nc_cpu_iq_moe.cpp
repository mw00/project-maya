// Project Maya - nemochonk
//
// Runtime-dispatched CPU IQ / K-quant MoE expert batch engine:
// - Covers every quant type used by Maya-M / Maya-S and GGUF experts:
//     * IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ4_XS  -> block_q8_K (1 float scale per 256 elems, ggml-exact)
//     * Q2_K, Q3_K, Q4_K, Q6_K, MXFP4                    -> block-32 INT8 activations
// - Multi-tier runtime ISA dispatch (auto-selected by <2 ms startup microbenchmark, overridable via
//   MAYA_NC_IQ_CPU_TIER=scalar|avx2|avx2-gather|avxvnni|avxvnni-gather|avx512-vbmi|avx512bw|auto):
//     * AVX-512 BW + VBMI + BITALG + VNNI (Zen 5, Ice Lake+):
//         - IQ3_S: two 512B nibble tables in 16 ZMM registers (8 vpermi2b look up all 64 indices, 0 gathers) + vpdpwssd
//         - IQ3_XXS: 256 12-bit code words in 8 ZMM registers (vpermi2w + vpmultishiftqb, 0 gathers) + vpdpwssd
//         - IQ2_S / IQ2_XS / IQ2_XXS / IQ4_XS: 64-element 512-bit VNNI (vpdpwssd + masked sign negation)
//     * AVX-512 BW + VNNI without VBMI (Skylake-SP / Cascade Lake), IQ3_S only, opt-in (MAYA_NC_IQ_CPU_TIER=avx512bw):
//       the grid as 16-bit words in 16 ZMM registers (8 vpermi2w per 32 indices), bit-identical to AVX2
//     * AVX2 + FMA + AVX-VNNI (Intel Alder Lake / Raptor Lake) & AVX2 + FMA (Zen 2/3/4, Haswell+):
//         - Single q8_K accumulator per 256-elem superblock (zero intra-block horizontal shuffles)
//         - AVX-VNNI _mm256_dpwssd_avx_epi32 (or vpmaddwd + vpaddd)
//         - In-register 7-bit parity LUT for IQ3_XXS / IQ2_XS / IQ2_XXS signs (0 sign gathers)
//         - Both vpgatherdd (Golden Cove best) and broadcast+blend tab8s (Zen / Haswell best)
//         - 2-row unrolled NT=1 loop sharing L1d activation loads across 2 weight rows
// - Fused clamped_relu2 + q8_K / q8_0 quantization in L1d, 256-elem zero-block skip on down, 1-barrier
//   single-socket flow pipeline (NH=1, n_uniq<=64), and multi-socket NUMA row-split (NH=2..4).

#include "nc_cpu_iq_moe.h"

#include "nc_cpu_moe.h"
#include "nc_gguf.h"
#include "nc_quant.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../third_party/ggml/ggml-common.h"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#define NC_IQ_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(NC_IQ_X86) && !defined(MAYA_NO_AVXVNNI) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || \
     (defined(__clang__) && __clang_major__ >= 12) || \
     (defined(_MSC_VER) && _MSC_VER >= 1930))
#define NC_IQ_AVXVNNI 1
#endif

#if defined(NC_IQ_X86) && (defined(__GNUC__) || defined(__clang__))
#define NC_IQ_TARGET(s) __attribute__((target(s)))
#define NC_IQ_FI inline __attribute__((always_inline))
#define NC_IQ_HAS_AVX512 1
#elif defined(NC_IQ_X86) && defined(_MSC_VER)
#define NC_IQ_TARGET(s)
#define NC_IQ_FI __forceinline
#if _MSC_VER >= 1930
#define NC_IQ_HAS_AVX512 1
#endif
#else
#define NC_IQ_TARGET(s)
#define NC_IQ_FI inline
#endif

namespace nc {
namespace {

inline void cpu_relax_iq() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(_M_ARM64) && defined(_MSC_VER)
    __yield();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline int ctz64_iq(uint64_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int) idx;
#else
    return __builtin_ctzll(x);
#endif
}

inline uint16_t le16(const uint8_t * p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t le32(const uint8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t le64(const uint8_t * p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        const float f = (float) m * 5.9604644775390625e-8f;
        std::memcpy(&b, &f, 4);
        b |= s;
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline float clamped_relu2_s(float x) {
    if (x <= 0.0f) { return 0.0f; }
    if (x >= 160.0f) { return 256.0f; }
    const float t = 16.0f * std::tanh(x * 0.0625f);
    return t * t;
}

inline int8_t round_q8_s(float v) {
    const int iv = (int) std::lrintf(v);
    return (int8_t) (iv < -127 ? -127 : (iv > 127 ? 127 : iv));
}

inline bool iq_uses_q8k(uint32_t type) {
    switch (type) {
        case T_IQ3_S:
        case T_IQ3_XXS:
        case T_IQ2_S:
        case T_IQ2_XS:
        case T_IQ2_XXS:
        case T_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Activation layouts:
//   1. IqQ8K (320 B, 64B-aligned) per 256 elements for IQ3_S/IQ3_XXS/IQ2_*/IQ4_XS
//   2. Block-32 Q8_0 (k bytes int8 + (k/32)*4 bytes float d) for Q2_K/Q3_K/Q4_K/Q6_K/MXFP4
// ============================================================================
struct alignas(64) IqQ8K {
    int8_t  qs[256];
    float   d;
    int32_t nz;
    int32_t nonneg;
    uint8_t pad[52];
};
static_assert(sizeof(IqQ8K) == 320, "IqQ8K must be 320 bytes (64B-aligned)");

inline size_t iq_q8k_bytes(int k) {
    return (size_t) (k >> 8) * sizeof(IqQ8K);
}

inline size_t iq_q80_bytes(int k) {
    const size_t raw = (size_t) k + (size_t) (k >> 5) * sizeof(float);
    return (raw + 63u) & ~size_t(63u);
}

inline float e8m0_half_f32_s(uint32_t c) {
    const uint32_t bits = (c >= 2u) ? ((c - 1u) << 23) : (0x00200000u << c);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

constexpr int kMxfp4Codes[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ============================================================================
// Static lookup tables (built once on first call)
// ============================================================================
struct IqTabs {
    alignas(64) int16_t  sc16_256[16][16];  // 2*s + 1 replicated across 16 int16 lanes
    alignas(64) uint32_t hb256[256][8];     // IQ3_S high-bit mask << 8 for 8 grid indices (8 KiB L1 LUT)
    alignas(64) uint8_t  ctrl3[8][32];      // IQ3_XXS chunk c sign shuffle control
    alignas(64) uint8_t  ctrl2[8][32];      // IQ2_XXS chunk c sign shuffle control (kPos order)
    alignas(64) uint8_t  wctl2s[8][32];     // IQ2_S / IQ2_XS chunk c scale shuffle control
    alignas(64) uint16_t code3x[256];       // IQ3_XXS 4x3-bit level codes (for AVX-512 vpermi2w)
    alignas(64) uint8_t  nib3s_a[512];      // IQ3_S bytes 0,1 packed as nibbles
    alignas(64) uint8_t  nib3s_b[512];      // IQ3_S bytes 2,3 packed as nibbles
    alignas(64) uint16_t w3s[512];          // IQ3_S grid as words b0 | b2<<4 | b1<<8 | b3<<12 (AVX-512 BW vpermi2w)
    alignas(64) int16_t  s512[16][32];      // 2*s + 1 replicated across 32 int16 lanes
    alignas(64) uint8_t  pat3s[4][64];      // IQ3_S AVX-512 expand permute pattern
    alignas(64) uint8_t  bit512[64];        // AVX-512 bitshuffle control
    alignas(64) uint8_t  sc512[4][64];      // AVX-512 scale byte permute control
    alignas(64) uint8_t  fld3x[64];         // AVX-512 IQ3_XXS vpmultishiftqb offsets
    alignas(64) uint8_t  fld2x[64];         // AVX-512 IQ2_XXS vpmultishiftqb offsets
    alignas(64) uint16_t pidx3x[2][32];     // AVX-512 IQ3_XXS 64-val group permute indices
    alignas(64) uint16_t swi2s[4][32];      // AVX-512 IQ2_S / IQ2_XS scale word indices
    alignas(64) uint8_t  qhb2s[64];         // AVX-512 IQ2_S qh byte permute
    alignas(64) uint16_t qhs2s[32];         // AVX-512 IQ2_S qh shift counts
    alignas(64) uint16_t isi4x[4][32];      // AVX-512 IQ4_XS scale word indices
    bool ok_3s = true;
    bool ok_3x = true;

    IqTabs() {
        constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};
        for (int s = 0; s < 16; ++s) {
            const int16_t v = (int16_t) (2 * s + 1);
            for (int k = 0; k < 16; ++k) { sc16_256[s][k] = v; }
            for (int k = 0; k < 32; ++k) { s512[s][k] = v; }
        }
        for (int hb = 0; hb < 256; ++hb) {
            for (int k = 0; k < 8; ++k) { hb256[hb][k] = ((uint32_t) ((hb >> k) & 1)) << 8; }
        }
        for (int c = 0; c < 8; ++c) {
            for (int b = 0; b < 32; ++b) {
                ctrl3[c][b]  = (uint8_t) (2 * c + ((b & 15) < 8 ? 0 : 1));
                ctrl2[c][b]  = (uint8_t) (2 * kPos[c] + ((b & 15) < 8 ? 0 : 1));
                wctl2s[c][b] = (uint8_t) (2 * c + (b & 1));
            }
        }
        static const int lx[8] = {4, 12, 20, 28, 36, 44, 52, 62};
        for (int i = 0; i < 256; ++i) {
            int v = 0;
            for (int k = 0; k < 4; ++k) {
                const int b = (int) ((iq3xxs_grid[i] >> (8 * k)) & 255u);
                int l = -1;
                for (int j = 0; j < 8; ++j) {
                    if (lx[j] == b) { l = j; break; }
                }
                if (l < 0) { ok_3x = false; l = 0; }
                v |= l << (3 * k);
            }
            code3x[i] = (uint16_t) v;
        }
        for (int i = 0; i < 512; ++i) {
            const uint32_t g = iq3s_grid[i];
            const unsigned b0 = g & 255u, b1 = (g >> 8) & 255u, b2 = (g >> 16) & 255u, b3 = (g >> 24) & 255u;
            if ((b0 | b1 | b2 | b3) > 15u) { ok_3s = false; }
            nib3s_a[i] = (uint8_t) ((b0 & 15u) | ((b1 & 15u) << 4));
            nib3s_b[i] = (uint8_t) ((b2 & 15u) | ((b3 & 15u) << 4));
            w3s[i]     = (uint16_t) ((b0 & 15u) | ((b2 & 15u) << 4) | ((b1 & 15u) << 8) | ((b3 & 15u) << 12));
        }
        for (int p = 0; p < 4; ++p) {
            for (int k = 0; k < 16; ++k) {
                const uint8_t idx = (uint8_t) (16 * p + k);
                pat3s[p][4 * k + 0] = idx;
                pat3s[p][4 * k + 1] = idx;
                pat3s[p][4 * k + 2] = (uint8_t) (64 + idx);
                pat3s[p][4 * k + 3] = (uint8_t) (64 + idx);
            }
            for (int b = 0; b < 64; ++b) {
                sc512[p][b] = (uint8_t) (8 * (2 * p + b / 32) + (b & 1));
            }
            for (int w = 0; w < 32; ++w) {
                swi2s[p][w] = (uint16_t) (2 * (2 * p + w / 16) + ((w % 16) >= 8 ? 1 : 0));
                isi4x[p][w] = (uint16_t) (2 * p + w / 16);
            }
        }
        for (int b = 0; b < 64; ++b) {
            bit512[b] = (uint8_t) (8 * ((b / 8) % 4) + b % 8);
            fld3x[b]  = (uint8_t) ((b % 8) < 4 ? 7 * (b % 8) : 0);
            fld2x[b]  = (uint8_t) ((b % 8) < 4 ? 32 + 7 * (b % 8) : 0);
            qhb2s[b]  = (uint8_t) (b / 8);
        }
        for (int w = 0; w < 32; ++w) { qhs2s[w] = (uint16_t) (2 * (w % 4)); }
        for (int h = 0; h < 2; ++h) {
            for (int m = 0; m < 8; ++m) {
                pidx3x[h][4 * m]     = pidx3x[h][4 * m + 1] = (uint16_t) (16 * h + 2 * m);
                pidx3x[h][4 * m + 2] = pidx3x[h][4 * m + 3] = (uint16_t) (16 * h + 2 * m + 1);
            }
        }
    }
};

const IqTabs & iq_tabs() {
    static const IqTabs t;
    return t;
}

// ============================================================================
// Portable scalar implementations (quantizers + q8_K IQ dots + q8_0 K/MXFP4 dots)
// ============================================================================
void quant_q8k_scalar(const float * x, int sb0, int sb1, uint8_t * dst_raw) {
    IqQ8K * dst = reinterpret_cast<IqQ8K *>(dst_raw);
    for (int sb = sb0; sb < sb1; ++sb) {
        const float * s = x + (size_t) (sb - sb0) * 256u;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = std::fabs(s[i]);
            if (a > amax) { amax = a; }
        }
        IqQ8K & q = dst[sb];
        if (amax == 0.0f) {
            q.d      = 0.0f;
            q.nz     = 0;
            q.nonneg = 1;
            std::memset(q.qs, 0, 256);
            continue;
        }
        q.d  = amax / 127.0f;
        q.nz = 1;
        const float inv = 127.0f / amax;
        int nn = 1;
        for (int i = 0; i < 256; ++i) {
            const int8_t qi = round_q8_s(s[i] * inv);
            q.qs[i] = qi;
            if (qi < 0) { nn = 0; }
        }
        q.nonneg = nn;
    }
}

void quant_q80_scalar(const float * x, int b0, int b1, uint8_t * act, int k) {
    int8_t * xq = reinterpret_cast<int8_t *>(act);
    float *  xd = reinterpret_cast<float *>(act + (size_t) k);
    for (int b = b0; b < b1; ++b) {
        const float * s = x + (size_t) (b - b0) * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(s[i]);
            if (a > amax) { amax = a; }
        }
        int8_t * dq = xq + (size_t) b * 32u;
        if (amax == 0.0f) {
            xd[b] = 0.0f;
            std::memset(dq, 0, 32);
            continue;
        }
        const float d   = amax / 127.0f;
        const float inv = 127.0f / amax;
        xd[b] = d;
        for (int i = 0; i < 32; ++i) { dq[i] = round_q8_s(s[i] * inv); }
    }
}

void clamped_relu2_vec_scalar(float * x, int n) {
    for (int i = 0; i < n; ++i) { x[i] = clamped_relu2_s(x[i]); }
}

void f32_axpy_scalar(float * dst, const float * src, float w, int n) {
    for (int i = 0; i < n; ++i) { dst[i] += w * src[i]; }
}

template <uint32_t TYPE>
float dot_q8k_scalar(const uint8_t * row, const IqQ8K * y, int nb, bool check_nz) {
    float acc = 0.0f;
    if constexpr (TYPE == T_IQ3_S) {
        for (int sb = 0; sb < nb; ++sb) {
            if (check_nz && y[sb].nz == 0) { continue; }
            const uint8_t * blk = row + (size_t) sb * 110u;
            const float     d   = f16_to_f32(le16(blk));
            const uint8_t * qs  = blk + 2;
            const uint8_t * qh  = blk + 66;
            const uint8_t * sg  = blk + 74;
            const uint8_t * sc  = blk + 106;
            const int8_t *  q8  = y[sb].qs;
            int32_t sumi = 0;
            for (int c = 0; c < 8; ++c) {
                const int s4 = (c & 1) ? (sc[c >> 1] >> 4) : (sc[c >> 1] & 15);
                const int m  = 2 * s4 + 1;
                const unsigned hb = qh[c];
                int32_t cs = 0;
                for (int g = 0; g < 8; ++g) {
                    const uint32_t grid = iq3s_grid[qs[8 * c + g] | (((hb >> g) & 1u) << 8)];
                    const uint8_t  sb4  = sg[4 * c + (g >> 1)] >> ((g & 1) ? 4 : 0);
                    for (int l = 0; l < 4; ++l) {
                        const int w = (int) ((grid >> (8 * l)) & 255u);
                        const int x = (int) q8[32 * c + 4 * g + l];
                        cs += ((sb4 >> l) & 1u) ? -w * x : w * x;
                    }
                }
                sumi += cs * m;
            }
            acc += (d * y[sb].d) * (float) sumi;
        }
        return acc;
    } else if constexpr (TYPE == T_IQ3_XXS) {
        for (int sb = 0; sb < nb; ++sb) {
            if (check_nz && y[sb].nz == 0) { continue; }
            const uint8_t * blk = row + (size_t) sb * 98u;
            const float     d   = f16_to_f32(le16(blk));
            const uint8_t * qs  = blk + 2;
            const uint8_t * gas = blk + 66;
            const int8_t *  q8  = y[sb].qs;
            int32_t sumi = 0;
            for (int c = 0; c < 8; ++c) {
                const uint32_t aux = le32(gas + 4 * c);
                const int m = 2 * (int) (aux >> 28) + 1;
                int32_t cs = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint32_t g0 = iq3xxs_grid[qs[8 * c + 2 * g]];
                    const uint32_t g1 = iq3xxs_grid[qs[8 * c + 2 * g + 1]];
                    const uint8_t  sb8 = ksigns_iq2xs[(aux >> (7 * g)) & 127u];
                    for (int l = 0; l < 4; ++l) {
                        const int w0 = (int) ((g0 >> (8 * l)) & 255u);
                        const int w1 = (int) ((g1 >> (8 * l)) & 255u);
                        const int x0 = (int) q8[32 * c + 8 * g + l];
                        const int x1 = (int) q8[32 * c + 8 * g + 4 + l];
                        cs += ((sb8 >> l) & 1u) ? -w0 * x0 : w0 * x0;
                        cs += ((sb8 >> (l + 4)) & 1u) ? -w1 * x1 : w1 * x1;
                    }
                }
                sumi += cs * m;
            }
            acc += (d * y[sb].d) * (float) sumi;
        }
        return 0.25f * acc;
    } else if constexpr (TYPE == T_IQ2_S) {
        for (int sb = 0; sb < nb; ++sb) {
            if (check_nz && y[sb].nz == 0) { continue; }
            const uint8_t * blk = row + (size_t) sb * 82u;
            const float     d   = f16_to_f32(le16(blk));
            const uint8_t * qs  = blk + 2;
            const uint8_t * sg  = blk + 34;
            const uint8_t * qh  = blk + 66;
            const uint8_t * sc  = blk + 74;
            const int8_t *  q8  = y[sb].qs;
            int32_t sumi = 0;
            for (int c = 0; c < 8; ++c) {
                const int m0 = 2 * (sc[c] & 15) + 1;
                const int m1 = 2 * (sc[c] >> 4) + 1;
                const unsigned h = qh[c];
                int32_t c0 = 0, c1 = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint64_t grid = iq2s_grid[qs[4 * c + g] | (((h >> (2 * g)) & 3u) << 8)];
                    const uint8_t  sb8  = sg[4 * c + g];
                    int32_t gs = 0;
                    for (int l = 0; l < 8; ++l) {
                        const int w = (int) ((grid >> (8 * l)) & 255u);
                        const int x = (int) q8[32 * c + 8 * g + l];
                        gs += ((sb8 >> l) & 1u) ? -w * x : w * x;
                    }
                    if (g < 2) { c0 += gs; } else { c1 += gs; }
                }
                sumi += c0 * m0 + c1 * m1;
            }
            acc += (d * y[sb].d) * (float) sumi;
        }
        return 0.125f * acc;
    } else if constexpr (TYPE == T_IQ2_XS) {
        for (int sb = 0; sb < nb; ++sb) {
            if (check_nz && y[sb].nz == 0) { continue; }
            const uint8_t * blk = row + (size_t) sb * 74u;
            const float     d   = f16_to_f32(le16(blk));
            const uint8_t * qs  = blk + 2;
            const uint8_t * sc  = blk + 66;
            const int8_t *  q8  = y[sb].qs;
            int32_t sumi = 0;
            for (int c = 0; c < 8; ++c) {
                const int m0 = 2 * (sc[c] & 15) + 1;
                const int m1 = 2 * (sc[c] >> 4) + 1;
                int32_t c0 = 0, c1 = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint16_t v    = le16(qs + 8 * c + 2 * g);
                    const uint64_t grid = iq2xs_grid[v & 511u];
                    const uint8_t  sb8  = ksigns_iq2xs[v >> 9];
                    int32_t gs = 0;
                    for (int l = 0; l < 8; ++l) {
                        const int w = (int) ((grid >> (8 * l)) & 255u);
                        const int x = (int) q8[32 * c + 8 * g + l];
                        gs += ((sb8 >> l) & 1u) ? -w * x : w * x;
                    }
                    if (g < 2) { c0 += gs; } else { c1 += gs; }
                }
                sumi += c0 * m0 + c1 * m1;
            }
            acc += (d * y[sb].d) * (float) sumi;
        }
        return 0.125f * acc;
    } else if constexpr (TYPE == T_IQ2_XXS) {
        for (int sb = 0; sb < nb; ++sb) {
            if (check_nz && y[sb].nz == 0) { continue; }
            const uint8_t * blk = row + (size_t) sb * 66u;
            const float     d   = f16_to_f32(le16(blk));
            const uint8_t * qs  = blk + 2;
            const int8_t *  q8  = y[sb].qs;
            int32_t sumi = 0;
            for (int c = 0; c < 8; ++c) {
                const uint32_t g4  = le32(qs + 8 * c);
                const uint32_t aux = le32(qs + 8 * c + 4);
                const int m = 2 * (int) (aux >> 28) + 1;
                int32_t cs = 0;
                for (int g = 0; g < 4; ++g) {
                    const uint64_t grid = iq2xxs_grid[(g4 >> (8 * g)) & 255u];
                    const uint8_t  sb8  = ksigns_iq2xs[(aux >> (7 * g)) & 127u];
                    for (int l = 0; l < 8; ++l) {
                        const int w = (int) ((grid >> (8 * l)) & 255u);
                        const int x = (int) q8[32 * c + 8 * g + l];
                        cs += ((sb8 >> l) & 1u) ? -w * x : w * x;
                    }
                }
                sumi += cs * m;
            }
            acc += (d * y[sb].d) * (float) sumi;
        }
        return 0.125f * acc;
    } else {  // T_IQ4_XS
        for (int sb = 0; sb < nb; ++sb) {
            if (check_nz && y[sb].nz == 0) { continue; }
            const uint8_t * blk = row + (size_t) sb * 136u;
            const float     d   = f16_to_f32(le16(blk));
            const uint16_t  sh  = le16(blk + 2);
            const uint32_t  sl  = le32(blk + 4);
            const uint8_t * qs  = blk + 8;
            const int8_t *  q8  = y[sb].qs;
            int32_t sumi = 0;
            for (int c = 0; c < 8; ++c) {
                const int ls = (int) (((sl >> (4 * c)) & 15u) | (((unsigned) sh >> (2 * c)) & 3u) << 4) - 32;
                int32_t cs = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = qs[16 * c + j];
                    cs += (int) kvalues_iq4nl[q & 15u] * (int) q8[32 * c + j];
                    cs += (int) kvalues_iq4nl[q >> 4]  * (int) q8[32 * c + 16 + j];
                }
                sumi += cs * ls;
            }
            acc += (d * y[sb].d) * (float) sumi;
        }
        return acc;
    }
}

void rows_q8k_scalar(uint32_t type, const uint8_t * w, size_t rb, int k, int r0, int r1,
                     const uint8_t * const * acts, int c, float * const * ys, bool check_nz) {
    const int nb = k >> 8;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = w + (size_t) r * rb;
        for (int i = 0; i < c; ++i) {
            const IqQ8K * y = reinterpret_cast<const IqQ8K *>(acts[i]);
            float v = 0.0f;
            switch (type) {
                case T_IQ3_S:   v = dot_q8k_scalar<T_IQ3_S>(row, y, nb, check_nz); break;
                case T_IQ3_XXS: v = dot_q8k_scalar<T_IQ3_XXS>(row, y, nb, check_nz); break;
                case T_IQ2_S:   v = dot_q8k_scalar<T_IQ2_S>(row, y, nb, check_nz); break;
                case T_IQ2_XS:  v = dot_q8k_scalar<T_IQ2_XS>(row, y, nb, check_nz); break;
                case T_IQ2_XXS: v = dot_q8k_scalar<T_IQ2_XXS>(row, y, nb, check_nz); break;
                case T_IQ4_XS:  v = dot_q8k_scalar<T_IQ4_XS>(row, y, nb, check_nz); break;
                default: break;
            }
            ys[i][r - r0] = v;
        }
    }
}

// Block-32 Q8_0 scalar fallback for Q2_K, Q3_K, Q4_K, Q6_K, MXFP4
void rows_q80_scalar(uint32_t type, const uint8_t * w, size_t rb, int k, int r0, int r1,
                     const uint8_t * const * acts, int c, float * const * ys, bool check_nz) {
    if (type == T_MXFP4) {
        const int nb32 = k >> 5;
        for (int r = r0; r < r1; ++r) {
            const uint8_t * row = w + (size_t) r * rb;
            for (int t = 0; t < c; ++t) {
                const int8_t * xq = reinterpret_cast<const int8_t *>(acts[t]);
                const float *  xd = reinterpret_cast<const float *>(acts[t] + (size_t) k);
                float acc = 0.0f;
                for (int b = 0; b < nb32; ++b) {
                    if (check_nz && xd[b] == 0.0f) { continue; }
                    const uint8_t * blk = row + (size_t) b * 17u;
                    const float d = e8m0_half_f32_s(blk[0]) * xd[b];
                    const int8_t * q = xq + (size_t) b * 32u;
                    int32_t s = 0;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t v = blk[1 + j];
                        s += kMxfp4Codes[v & 15u] * (int) q[j] + kMxfp4Codes[v >> 4] * (int) q[j + 16];
                    }
                    acc += d * (float) s;
                }
                ys[t][r - r0] = acc;
            }
        }
        return;
    }
    const int nb = k >> 8;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row = w + (size_t) r * rb;
        for (int t = 0; t < c; ++t) {
            const int8_t * xq = reinterpret_cast<const int8_t *>(acts[t]);
            const float *  xd = reinterpret_cast<const float *>(acts[t] + (size_t) k);
            float acc = 0.0f;
            if (type == T_Q6_K) {
                for (int sb = 0; sb < nb; ++sb) {
                    const uint8_t * blk = row + (size_t) sb * 210u;
                    const float d = f16_to_f32(le16(blk + 208));
                    for (int ib = 0; ib < 8; ++ib) {
                        const float dx = xd[8 * sb + ib];
                        if (check_nz && dx == 0.0f) { continue; }
                        const int hf = ib >> 2, qt = ib & 3;
                        const uint8_t * ql = blk + 64 * hf + 32 * (qt & 1);
                        const uint8_t * qh = blk + 128 + 32 * hf;
                        const int8_t *  sc = reinterpret_cast<const int8_t *>(blk + 192 + 8 * hf + 2 * qt);
                        const int8_t *  q8 = xq + (size_t) (8 * sb + ib) * 32u;
                        const int ql_sh = (qt & 2) ? 4 : 0, qh_sh = 2 * qt;
                        int32_t s0 = 0, s1 = 0;
                        for (int l = 0; l < 16; ++l) {
                            const int w0 = (int) (((ql[l] >> ql_sh) & 15) | (((qh[l] >> qh_sh) & 3) << 4)) - 32;
                            const int w1 = (int) (((ql[l + 16] >> ql_sh) & 15) | (((qh[l + 16] >> qh_sh) & 3) << 4)) - 32;
                            s0 += w0 * (int) q8[l];
                            s1 += w1 * (int) q8[l + 16];
                        }
                        acc += (d * dx) * (float) (s0 * sc[0] + s1 * sc[1]);
                    }
                }
            } else if (type == T_Q4_K) {
                for (int sb = 0; sb < nb; ++sb) {
                    const uint8_t * blk = row + (size_t) sb * 144u;
                    const float d = f16_to_f32(le16(blk)), dm = f16_to_f32(le16(blk + 2));
                    const uint8_t * sc = blk + 4;
                    for (int ib = 0; ib < 8; ++ib) {
                        const float dx = xd[8 * sb + ib];
                        if (check_nz && dx == 0.0f) { continue; }
                        int s, m;
                        if (ib < 4) { s = sc[ib] & 63; m = sc[ib + 4] & 63; }
                        else {
                            s = (sc[ib + 4] & 15) | ((sc[ib - 4] >> 6) << 4);
                            m = (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
                        }
                        const uint8_t * qs = blk + 16 + 32 * (ib >> 1);
                        const int sh = (ib & 1) ? 4 : 0;
                        const int8_t * q8 = xq + (size_t) (8 * sb + ib) * 32u;
                        int32_t dp = 0, xs = 0;
                        for (int l = 0; l < 32; ++l) {
                            const int x = (int) q8[l];
                            dp += (int) ((qs[l] >> sh) & 15u) * x;
                            xs += x;
                        }
                        acc += (d * (float) s * dx) * (float) dp - (dm * (float) m * dx) * (float) xs;
                    }
                }
            } else if (type == T_Q3_K) {
                for (int sb = 0; sb < nb; ++sb) {
                    const uint8_t * blk = row + (size_t) sb * 110u;
                    const float d = f16_to_f32(le16(blk + 108));
                    for (int ib = 0; ib < 8; ++ib) {
                        const float dx = xd[8 * sb + ib];
                        if (check_nz && dx == 0.0f) { continue; }
                        const int hf = ib >> 2, qt = ib & 3;
                        const uint8_t * qs = blk + 32 + 32 * hf;
                        const uint8_t * hm = blk;
                        const int8_t *  q8 = xq + (size_t) (8 * sb + ib) * 32u;
                        const int qsh = 2 * qt;
                        const uint8_t hbit = (uint8_t) (1u << (4 * hf + qt));
                        int32_t s0 = 0, s1 = 0;
                        for (int l = 0; l < 16; ++l) {
                            const int w0 = ((qs[l] >> qsh) & 3) - ((hm[l] & hbit) ? 0 : 4);
                            const int w1 = ((qs[l + 16] >> qsh) & 3) - ((hm[l + 16] & hbit) ? 0 : 4);
                            s0 += w0 * (int) q8[l];
                            s1 += w1 * (int) q8[l + 16];
                        }
                        auto get_sc = [&](int is) -> int {
                            const int lo = (is < 8) ? (blk[96 + is] & 15) : (blk[96 + is - 8] >> 4);
                            const int hi = (blk[96 + 8 + (is & 3)] >> (2 * (is >> 2))) & 3;
                            return (lo | (hi << 4)) - 32;
                        };
                        acc += (d * dx) * (float) (s0 * get_sc(8 * hf + 2 * qt) + s1 * get_sc(8 * hf + 2 * qt + 1));
                    }
                }
            } else if (type == T_Q2_K) {
                for (int sb = 0; sb < nb; ++sb) {
                    const uint8_t * blk = row + (size_t) sb * 84u;
                    const float d = f16_to_f32(le16(blk + 80)), dm = f16_to_f32(le16(blk + 82));
                    for (int ib = 0; ib < 8; ++ib) {
                        const float dx = xd[8 * sb + ib];
                        if (check_nz && dx == 0.0f) { continue; }
                        const int hf = ib >> 2, qt = ib & 3;
                        const uint8_t * qs = blk + 16 + 32 * hf;
                        const int8_t *  q8 = xq + (size_t) (8 * sb + ib) * 32u;
                        const int sh = 2 * qt;
                        for (int h = 0; h < 2; ++h) {
                            const uint8_t sc = blk[8 * hf + 2 * qt + h];
                            int32_t dp = 0, xs = 0;
                            for (int l = 0; l < 16; ++l) {
                                const int x = (int) q8[16 * h + l];
                                dp += (int) ((qs[16 * h + l] >> sh) & 3u) * x;
                                xs += x;
                            }
                            acc += (d * (float) (sc & 15) * dx) * (float) dp - (dm * (float) (sc >> 4) * dx) * (float) xs;
                        }
                    }
                }
            }
            ys[t][r - r0] = acc;
        }
    }
}

#if defined(NC_IQ_X86)
// ============================================================================
// AVX2 + FMA (+ F16C) helpers & quantizers
// ============================================================================
namespace avx2 {

NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m256i ld256(const void * p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
}
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m128i ld128(const void * p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
}
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m256i bd32(const void * p) {
    return _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float *>(p)));
}
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI float f16_hw(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI float hsum256(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m256i tab4_64(const uint64_t * t, unsigned i0, unsigned i1, unsigned i2, unsigned i3) {
    const __m128i lo = _mm_set_epi64x((long long) t[i1], (long long) t[i0]);
    const __m128i hi = _mm_set_epi64x((long long) t[i3], (long long) t[i2]);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
template <bool UseGather>
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m256i iq2xxs_grid4(uint32_t a4) {
    if constexpr (UseGather) {
        const __m128i idx = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) a4));
        return _mm256_i32gather_epi64(reinterpret_cast<const long long *>(iq2xxs_grid), idx, 8);
    } else {
        return tab4_64(iq2xxs_grid, a4 & 255u, (a4 >> 8) & 255u, (a4 >> 16) & 255u, a4 >> 24);
    }
}
template <bool UseGather>
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m256i iq2s_grid4(const uint16_t * xi) {
    if constexpr (UseGather) {
        const __m128i idx = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(xi)));
        return _mm256_i32gather_epi64(reinterpret_cast<const long long *>(iq2s_grid), idx, 8);
    } else {
        return tab4_64(iq2s_grid, xi[0], xi[1], xi[2], xi[3]);
    }
}
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m256i tab8s_32(const uint32_t * t, unsigned i0, unsigned i1, unsigned i2, unsigned i3,
                                                       unsigned i4, unsigned i5, unsigned i6, unsigned i7) {
    const __m256i a = _mm256_blend_epi32(bd32(t + i0), bd32(t + i1), 0x02);
    const __m256i b = _mm256_blend_epi32(bd32(t + i2), bd32(t + i3), 0x08);
    const __m256i c = _mm256_blend_epi32(bd32(t + i4), bd32(t + i5), 0x20);
    const __m256i e = _mm256_blend_epi32(bd32(t + i6), bd32(t + i7), 0x80);
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, e, 0xC0), 0xF0);
}
NC_IQ_TARGET("avx2,fma,f16c") NC_IQ_FI __m256i sgn32_k7f(const uint8_t * s4, __m256i smask, __m256i bitsel, __m256i k7f) {
    const __m256i b = _mm256_shuffle_epi8(bd32(s4), smask);
    return _mm256_add_epi8(_mm256_and_si256(b, bitsel), k7f);
}

NC_IQ_TARGET("avx2,fma,f16c")
void quant_q8k(const float * x, int sb0, int sb1, uint8_t * dst_raw) {
    IqQ8K * dst = reinterpret_cast<IqQ8K *>(dst_raw);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i lo_clamp = _mm256_set1_epi32(-127);
    const __m256i hi_clamp = _mm256_set1_epi32(127);
    for (int sb = sb0; sb < sb1; ++sb) {
        const float * s = x + (size_t) (sb - sb0) * 256u;
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
        __m256 m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 32) {
            m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + i)));
            m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + i + 8)));
            m2 = _mm256_max_ps(m2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + i + 16)));
            m3 = _mm256_max_ps(m3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(s + i + 24)));
        }
        const __m256 mv = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        IqQ8K & q = dst[sb];
        if (amax == 0.0f) {
            q.d      = 0.0f;
            q.nz     = 0;
            q.nonneg = 1;
            const __m256i z = _mm256_setzero_si256();
            for (int i = 0; i < 256; i += 32) {
                _mm256_store_si256(reinterpret_cast<__m256i *>(q.qs + i), z);
            }
            continue;
        }
        q.d  = amax / 127.0f;
        q.nz = 1;
        const __m256 vinv = _mm256_set1_ps(127.0f / amax);
        __m256i sign_or = _mm256_setzero_si256();
        for (int i = 0; i < 256; i += 32) {
            const __m256i q0 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + i),      vinv))));
            const __m256i q1 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + i + 8),  vinv))));
            const __m256i q2 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + i + 16), vinv))));
            const __m256i q3 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + i + 24), vinv))));
            const __m256i p01 = _mm256_packs_epi32(q0, q1);
            const __m256i p23 = _mm256_packs_epi32(q2, q3);
            const __m256i b0  = _mm256_packs_epi16(p01, p23);
            const __m256i b1  = _mm256_permutevar8x32_epi32(b0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            sign_or = _mm256_or_si256(sign_or, b1);
            _mm256_store_si256(reinterpret_cast<__m256i *>(q.qs + i), b1);
        }
        q.nonneg = (_mm256_movemask_epi8(sign_or) == 0) ? 1 : 0;
    }
}

NC_IQ_TARGET("avx2,fma,f16c")
void quant_q80(const float * x, int b0, int b1, uint8_t * act, int k) {
    int8_t * xq = reinterpret_cast<int8_t *>(act);
    float *  xd = reinterpret_cast<float *>(act + (size_t) k);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i lo_clamp = _mm256_set1_epi32(-127);
    const __m256i hi_clamp = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int b = b0; b < b1; ++b) {
        const float * s = x + (size_t) (b - b0) * 32u;
        const __m256 x0 = _mm256_loadu_ps(s), x1 = _mm256_loadu_ps(s + 8);
        const __m256 x2 = _mm256_loadu_ps(s + 16), x3 = _mm256_loadu_ps(s + 24);
        const __m256 mv = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3)));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        int8_t * dq = xq + (size_t) b * 32u;
        if (amax == 0.0f) {
            xd[b] = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dq), _mm256_setzero_si256());
            continue;
        }
        xd[b] = amax / 127.0f;
        const __m256 vinv = _mm256_set1_ps(127.0f / amax);
        const __m256i q0 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(x0, vinv))));
        const __m256i q1 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(x1, vinv))));
        const __m256i q2 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(x2, vinv))));
        const __m256i q3 = _mm256_max_epi32(lo_clamp, _mm256_min_epi32(hi_clamp, _mm256_cvtps_epi32(_mm256_mul_ps(x3, vinv))));
        const __m256i packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3)), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dq), packed);
    }
}

NC_IQ_TARGET("avx2,fma,f16c")
void clamped_relu2_vec(float * y, int n) {
    const __m256 v_zero   = _mm256_setzero_ps();
    const __m256 v_one    = _mm256_set1_ps(1.0f);
    const __m256 v_inv16  = _mm256_set1_ps(0.0625f);
    const __m256 v_16     = _mm256_set1_ps(16.0f);
    const __m256 v_u_max  = _mm256_set1_ps(9.0f);
    const __m256 v_u_sm   = _mm256_set1_ps(0.0625f);
    const __m256 v_m2     = _mm256_set1_ps(-2.0f);
    const __m256 v_log2e  = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_c5     = _mm256_set1_ps(8.33333333e-3f);
    const __m256 v_c4     = _mm256_set1_ps(4.16666667e-2f);
    const __m256 v_c3     = _mm256_set1_ps(1.66666667e-1f);
    const __m256 v_c2     = _mm256_set1_ps(0.5f);
    const __m256 v_t3     = _mm256_set1_ps(-0.3333333333f);
    const __m256 v_t5     = _mm256_set1_ps(0.1333333333f);
    const __m256i v_127   = _mm256_set1_epi32(127);

    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v   = _mm256_loadu_ps(y + i);
        const __m256 pos = _mm256_cmp_ps(v, v_zero, _CMP_GT_OQ);
        if (_mm256_testz_ps(pos, pos)) {
            _mm256_storeu_ps(y + i, v_zero);
            continue;
        }
        const __m256 u    = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, v_inv16), v_zero), v_u_max);
        const __m256 z    = _mm256_mul_ps(u, v_m2);
        const __m256 nf   = _mm256_round_ps(_mm256_mul_ps(z, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r          = _mm256_fnmadd_ps(nf, v_ln2_hi, z);
        r                 = _mm256_fnmadd_ps(nf, v_ln2_lo, r);
        __m256 p          = _mm256_fmadd_ps(v_c5, r, v_c4);
        p                 = _mm256_fmadd_ps(p, r, v_c3);
        p                 = _mm256_fmadd_ps(p, r, v_c2);
        p                 = _mm256_fmadd_ps(p, r, v_one);
        p                 = _mm256_fmadd_ps(p, r, v_one);
        const __m256i ni  = _mm256_cvtps_epi32(nf);
        const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, v_127), 23));
        const __m256 e    = _mm256_mul_ps(p, pow2);
        const __m256 th_e = _mm256_div_ps(_mm256_sub_ps(v_one, e), _mm256_add_ps(v_one, e));

        const __m256 u2   = _mm256_mul_ps(u, u);
        const __m256 th_s = _mm256_mul_ps(u, _mm256_fmadd_ps(u2, _mm256_fmadd_ps(u2, v_t5, v_t3), v_one));
        const __m256 sm   = _mm256_cmp_ps(u, v_u_sm, _CMP_LT_OQ);
        const __m256 th   = _mm256_blendv_ps(th_e, th_s, sm);
        const __m256 t    = _mm256_mul_ps(v_16, th);
        const __m256 out  = _mm256_and_ps(_mm256_mul_ps(t, t), pos);
        _mm256_storeu_ps(y + i, out);
    }
    for (; i < n; ++i) { y[i] = clamped_relu2_s(y[i]); }
}

NC_IQ_TARGET("avx2,fma,f16c")
void f32_axpy(float * dst, const float * src, float w, int n) {
    const __m256 wv = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(wv, _mm256_loadu_ps(src + i),     _mm256_loadu_ps(dst + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(wv, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(wv, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) { dst[i] += w * src[i]; }
}

// ============================================================================
// Parameterized AVX2 / AVX-VNNI q8_K kernels (instantiated twice via macros)
// ============================================================================
#define DEFINE_AVX2_Q8K_TIER(NS_NAME, ATTR_STR, USE_VNNI)                                                \
namespace NS_NAME {                                                                                      \
                                                                                                         \
NC_IQ_TARGET(ATTR_STR) NC_IQ_FI __m256i dacc(__m256i s, __m256i d, __m256i c) {                          \
    if constexpr (USE_VNNI) {                                                                            \
        return _mm256_dpwssd_avx_epi32(s, d, c);                                                         \
    } else {                                                                                             \
        return _mm256_add_epi32(s, _mm256_madd_epi16(d, c));                                             \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* ---- IQ3_S (B=110, K=1.0f): 9-bit grid indices, explicit signs, 4B scales ---- */                     \
template <bool UseGather>                                                                                \
NC_IQ_TARGET(ATTR_STR) NC_IQ_FI void iq3s_chunk(                                                         \
    const uint8_t * blk, int c, __m256i smask, __m256i bitsel, __m256i k7f, __m256i sub,                 \
    const IqTabs & T, __m256i & g, __m256i & s, __m256i & m) {                                           \
    const uint8_t * q  = blk + 2 + 8 * c;                                                                \
    const unsigned  hb = blk[66 + c];                                                                    \
    if constexpr (UseGather) {                                                                           \
        (void) sub;                                                                                      \
        const __m256i hbits = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.hb256[hb]));         \
        const __m256i idx = _mm256_or_si256(                                                             \
            _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q))), hbits);         \
        g = _mm256_i32gather_epi32(reinterpret_cast<const int *>(iq3s_grid), idx, 4);                    \
    } else {                                                                                             \
        (void) sub;                                                                                      \
        const uint32_t qlo = le32(q), qhi = le32(q + 4);                                                 \
        g = tab8s_32(iq3s_grid,                                                                          \
                     (qlo & 255u)         | ((hb << 8) & 256u),                                          \
                     ((qlo >> 8) & 255u)  | ((hb << 7) & 256u),                                          \
                     ((qlo >> 16) & 255u) | ((hb << 6) & 256u),                                          \
                     (qlo >> 24)          | ((hb << 5) & 256u),                                          \
                     (qhi & 255u)         | ((hb << 4) & 256u),                                          \
                     ((qhi >> 8) & 255u)  | ((hb << 3) & 256u),                                          \
                     ((qhi >> 16) & 255u) | ((hb << 2) & 256u),                                          \
                     (qhi >> 24)          | ((hb << 1) & 256u));                                         \
    }                                                                                                    \
    s = sgn32_k7f(blk + 74 + 4 * c, smask, bitsel, k7f);                                                 \
    const int sc = blk[106 + (c >> 1)];                                                                  \
    m = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.sc16_256[(c & 1) ? (sc >> 4) : (sc & 15)])); \
}                                                                                                        \
                                                                                                         \
template <int NT, bool CheckNz, bool UseGather>                                                          \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq3s(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys,        \
               int r0, int r1) {                                                                         \
    const IqTabs & T = iq_tabs();                                                                        \
    const __m256i smask  = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3); \
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);                        \
    const __m256i k7f    = _mm256_set1_epi8(0x7F);                                                       \
    const __m256i sub    = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);                                    \
    int r = r0;                                                                                          \
    if constexpr (NT == 1) {                                                                             \
        const IqQ8K * y0 = y[0];                                                                         \
        float * out0 = ys[0];                                                                            \
        for (; r + 1 < r1; r += 2) {                                                                     \
            const uint8_t * rp0 = w + (size_t) r * rb;                                                   \
            const uint8_t * rp1 = rp0 + rb;                                                              \
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();                               \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                if constexpr (CheckNz) { if (y0[sb].nz == 0) { continue; } }                             \
                const uint8_t * b0 = rp0 + (size_t) sb * 110u;                                           \
                const uint8_t * b1 = rp1 + (size_t) sb * 110u;                                           \
                _mm_prefetch(reinterpret_cast<const char *>(b0 + 440), _MM_HINT_T0);                     \
                _mm_prefetch(reinterpret_cast<const char *>(b1 + 440), _MM_HINT_T0);                     \
                __m256i s0a = _mm256_setzero_si256(), s0b = _mm256_setzero_si256();                      \
                __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();                      \
                const int8_t * q8 = y0[sb].qs;                                                           \
                for (int c = 0; c < 8; c += 2) {                                                         \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c)); \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c + 32)); \
                    __m256i g, sg, m;                                                                    \
                    iq3s_chunk<UseGather>(b0, c,     smask, bitsel, k7f, sub, T, g, sg, m);              \
                    s0a = dacc(s0a, _mm256_maddubs_epi16(g, _mm256_sign_epi8(x0, sg)), m);               \
                    iq3s_chunk<UseGather>(b0, c + 1, smask, bitsel, k7f, sub, T, g, sg, m);              \
                    s0b = dacc(s0b, _mm256_maddubs_epi16(g, _mm256_sign_epi8(x1, sg)), m);               \
                    iq3s_chunk<UseGather>(b1, c,     smask, bitsel, k7f, sub, T, g, sg, m);              \
                    s1a = dacc(s1a, _mm256_maddubs_epi16(g, _mm256_sign_epi8(x0, sg)), m);               \
                    iq3s_chunk<UseGather>(b1, c + 1, smask, bitsel, k7f, sub, T, g, sg, m);              \
                    s1b = dacc(s1b, _mm256_maddubs_epi16(g, _mm256_sign_epi8(x1, sg)), m);               \
                }                                                                                        \
                const float dy = y0[sb].d;                                                               \
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b0)) * dy),                            \
                                       _mm256_cvtepi32_ps(_mm256_add_epi32(s0a, s0b)), acc0);            \
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b1)) * dy),                            \
                                       _mm256_cvtepi32_ps(_mm256_add_epi32(s1a, s1b)), acc1);            \
            }                                                                                            \
            out0[r - r0]     = hsum256(acc0);                                                            \
            out0[r - r0 + 1] = hsum256(acc1);                                                            \
        }                                                                                                \
    } else if constexpr (NT == 2) {                                                                      \
        const IqQ8K * y0 = y[0], * y1 = y[1];                                                            \
        float * o0 = ys[0], * o1 = ys[1];                                                                \
        for (; r + 1 < r1; r += 2) {                                                                     \
            const uint8_t * rp0 = w + (size_t) r * rb;                                                   \
            const uint8_t * rp1 = rp0 + rb;                                                              \
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();                                 \
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();                                 \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                if constexpr (CheckNz) { if ((y0[sb].nz | y1[sb].nz) == 0) { continue; } }               \
                const uint8_t * b0 = rp0 + (size_t) sb * 110u;                                           \
                const uint8_t * b1 = rp1 + (size_t) sb * 110u;                                           \
                _mm_prefetch(reinterpret_cast<const char *>(b0 + 440), _MM_HINT_T0);                     \
                _mm_prefetch(reinterpret_cast<const char *>(b1 + 440), _MM_HINT_T0);                     \
                __m256i s00 = _mm256_setzero_si256(), s01 = _mm256_setzero_si256();                      \
                __m256i s10 = _mm256_setzero_si256(), s11 = _mm256_setzero_si256();                      \
                const int8_t * q0 = y0[sb].qs, * q1 = y1[sb].qs;                                         \
                for (int c = 0; c < 8; ++c) {                                                            \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q0 + 32 * c));\
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q1 + 32 * c));\
                    __m256i g0, sg0, m0, g1, sg1, m1;                                                    \
                    iq3s_chunk<UseGather>(b0, c, smask, bitsel, k7f, sub, T, g0, sg0, m0);               \
                    iq3s_chunk<UseGather>(b1, c, smask, bitsel, k7f, sub, T, g1, sg1, m1);               \
                    s00 = dacc(s00, _mm256_maddubs_epi16(g0, _mm256_sign_epi8(x0, sg0)), m0);            \
                    s01 = dacc(s01, _mm256_maddubs_epi16(g0, _mm256_sign_epi8(x1, sg0)), m0);            \
                    s10 = dacc(s10, _mm256_maddubs_epi16(g1, _mm256_sign_epi8(x0, sg1)), m1);            \
                    s11 = dacc(s11, _mm256_maddubs_epi16(g1, _mm256_sign_epi8(x1, sg1)), m1);            \
                }                                                                                        \
                const float d0 = f16_hw(le16(b0)), d1 = f16_hw(le16(b1));                                \
                const float dy0 = y0[sb].d, dy1 = y1[sb].d;                                              \
                a00 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy0), _mm256_cvtepi32_ps(s00), a00);           \
                a01 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy1), _mm256_cvtepi32_ps(s01), a01);           \
                a10 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy0), _mm256_cvtepi32_ps(s10), a10);           \
                a11 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy1), _mm256_cvtepi32_ps(s11), a11);           \
            }                                                                                            \
            o0[r - r0]     = hsum256(a00); o1[r - r0]     = hsum256(a01);                                \
            o0[r - r0 + 1] = hsum256(a10); o1[r - r0 + 1] = hsum256(a11);                                \
        }                                                                                                \
    }                                                                                                    \
    for (; r < r1; ++r) {                                                                                \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        __m256 accf[NT];                                                                                 \
        for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }                                  \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if constexpr (CheckNz) {                                                                     \
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }                        \
                if (!any) { continue; }                                                                  \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 110u;                                               \
            _mm_prefetch(reinterpret_cast<const char *>(blk + 440), _MM_HINT_T0);                        \
            __m256i sumi[2 * NT];                                                                        \
            for (int t = 0; t < 2 * NT; ++t) { sumi[t] = _mm256_setzero_si256(); }                       \
            for (int c = 0; c < 8; c += 2) {                                                             \
                __m256i g0, s0, m0, g1, s1, m1;                                                          \
                iq3s_chunk<UseGather>(blk, c,     smask, bitsel, k7f, sub, T, g0, s0, m0);               \
                iq3s_chunk<UseGather>(blk, c + 1, smask, bitsel, k7f, sub, T, g1, s1, m1);               \
                for (int t = 0; t < NT; ++t) {                                                           \
                    const int8_t * q8 = y[t][sb].qs + 32 * c;                                            \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8));         \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32));    \
                    sumi[2 * t]     = dacc(sumi[2 * t],     _mm256_maddubs_epi16(g0, _mm256_sign_epi8(x0, s0)), m0); \
                    sumi[2 * t + 1] = dacc(sumi[2 * t + 1], _mm256_maddubs_epi16(g1, _mm256_sign_epi8(x1, s1)), m1); \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int t = 0; t < NT; ++t) {                                                               \
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d),                               \
                                          _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2 * t], sumi[2 * t + 1])), accf[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = hsum256(accf[t]); }                               \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* ---- IQ3_XXS (B=98, K=0.25f): in-register parity prep3, 0 sign gathers ---- */                        \
struct K3 {                                                                                              \
    __m256i keep0, m1, keep1, m2, k0f, pt, tsh, bitsel, k7f, one;                                        \
    NC_IQ_TARGET(ATTR_STR) K3() {                                                                        \
        keep0  = _mm256_set1_epi32(0x00003FFF);                                                          \
        m1     = _mm256_set1_epi32(0x0FFFC000);                                                          \
        keep1  = _mm256_set1_epi32(0x007F007F);                                                          \
        m2     = _mm256_set1_epi32(0x3F803F80);                                                          \
        k0f    = _mm256_set1_epi8(0x0F);                                                                 \
        pt     = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0)); \
        tsh    = _mm256_setr_epi8(0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15, 0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15); \
        bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);                                  \
        k7f    = _mm256_set1_epi8(0x7F);                                                                 \
        one    = _mm256_set1_epi32(1);                                                                   \
    }                                                                                                    \
};                                                                                                       \
NC_IQ_TARGET(ATTR_STR) NC_IQ_FI __m256i prep3(const K3 & K, const uint8_t * gas, uint32_t * sc) {        \
    const __m256i W = ld256(gas);                                                                        \
    const __m256i v = _mm256_or_si256(_mm256_and_si256(W, K.keep0), _mm256_slli_epi32(_mm256_and_si256(W, K.m1), 2)); \
    const __m256i f = _mm256_or_si256(_mm256_and_si256(v, K.keep1), _mm256_slli_epi32(_mm256_and_si256(v, K.m2), 1)); \
    const __m256i s = _mm256_or_si256(f, _mm256_shuffle_epi8(K.pt, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), K.k0f))); \
    __m256i c = _mm256_or_si256(_mm256_srli_epi32(W, 27), K.one);                                        \
    c = _mm256_or_si256(c, _mm256_slli_epi32(c, 16));                                                    \
    _mm256_store_si256(reinterpret_cast<__m256i *>(sc), c);                                              \
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s, K.tsh), 0xD8);                                \
}                                                                                                        \
template <bool UseGather>                                                                                \
NC_IQ_TARGET(ATTR_STR) NC_IQ_FI __m256i iq3xxs_grid8(const uint8_t * q) {                                \
    if constexpr (UseGather) {                                                                           \
        return _mm256_i32gather_epi32(reinterpret_cast<const int *>(iq3xxs_grid),                        \
                                      _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q))), 4); \
    } else {                                                                                             \
        const uint32_t lo = le32(q), hi = le32(q + 4);                                                   \
        return tab8s_32(iq3xxs_grid, lo & 255u, (lo >> 8) & 255u, (lo >> 16) & 255u, lo >> 24,           \
                        hi & 255u, (hi >> 8) & 255u, (hi >> 16) & 255u, hi >> 24);                       \
    }                                                                                                    \
}                                                                                                        \
template <int NT, bool CheckNz, bool UseGather>                                                          \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq3xxs(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys,      \
                 int r0, int r1) {                                                                       \
    const IqTabs & T = iq_tabs();                                                                        \
    const K3 K;                                                                                          \
    alignas(32) uint32_t sc0[8], sc1[8];                                                                 \
    int r = r0;                                                                                          \
    if constexpr (NT == 1) {                                                                             \
        const IqQ8K * y0 = y[0]; float * out0 = ys[0];                                                   \
        for (; r + 1 < r1; r += 2) {                                                                     \
            const uint8_t * rp0 = w + (size_t) r * rb, * rp1 = rp0 + rb;                                 \
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();                               \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                if constexpr (CheckNz) { if (y0[sb].nz == 0) { continue; } }                             \
                const uint8_t * b0 = rp0 + (size_t) sb * 98u, * b1 = rp1 + (size_t) sb * 98u;            \
                _mm_prefetch(reinterpret_cast<const char *>(b0 + 392), _MM_HINT_T0);                     \
                _mm_prefetch(reinterpret_cast<const char *>(b1 + 392), _MM_HINT_T0);                     \
                const __m256i T0 = prep3(K, b0 + 66, sc0);                                               \
                const __m256i T1 = prep3(K, b1 + 66, sc1);                                               \
                __m256i s0a = _mm256_setzero_si256(), s0b = _mm256_setzero_si256();                      \
                __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();                      \
                const int8_t * q8 = y0[sb].qs;                                                           \
                for (int c = 0; c < 8; c += 2) {                                                         \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c)); \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c + 32)); \
                    const __m256i ct0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl3[c])); \
                    const __m256i ct1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl3[c + 1])); \
                    const __m256i sg0a = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(T0, ct0), K.bitsel), K.k7f); \
                    const __m256i sg0b = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(T0, ct1), K.bitsel), K.k7f); \
                    s0a = dacc(s0a, _mm256_maddubs_epi16(iq3xxs_grid8<UseGather>(b0 + 2 + 8 * c),     _mm256_sign_epi8(x0, sg0a)), bd32(&sc0[c])); \
                    s0b = dacc(s0b, _mm256_maddubs_epi16(iq3xxs_grid8<UseGather>(b0 + 10 + 8 * c),    _mm256_sign_epi8(x1, sg0b)), bd32(&sc0[c + 1])); \
                    const __m256i sg1a = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(T1, ct0), K.bitsel), K.k7f); \
                    const __m256i sg1b = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(T1, ct1), K.bitsel), K.k7f); \
                    s1a = dacc(s1a, _mm256_maddubs_epi16(iq3xxs_grid8<UseGather>(b1 + 2 + 8 * c),     _mm256_sign_epi8(x0, sg1a)), bd32(&sc1[c])); \
                    s1b = dacc(s1b, _mm256_maddubs_epi16(iq3xxs_grid8<UseGather>(b1 + 10 + 8 * c),    _mm256_sign_epi8(x1, sg1b)), bd32(&sc1[c + 1])); \
                }                                                                                        \
                const float dy = y0[sb].d;                                                               \
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b0)) * dy), _mm256_cvtepi32_ps(_mm256_add_epi32(s0a, s0b)), acc0); \
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b1)) * dy), _mm256_cvtepi32_ps(_mm256_add_epi32(s1a, s1b)), acc1); \
            }                                                                                            \
            out0[r - r0]     = 0.25f * hsum256(acc0);                                                    \
            out0[r - r0 + 1] = 0.25f * hsum256(acc1);                                                    \
        }                                                                                                \
    }                                                                                                    \
    for (; r < r1; ++r) {                                                                                \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }                 \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if constexpr (CheckNz) {                                                                     \
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }                        \
                if (!any) { continue; }                                                                  \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 98u;                                                \
            _mm_prefetch(reinterpret_cast<const char *>(blk + 392), _MM_HINT_T0);                        \
            const __m256i Tv = prep3(K, blk + 66, sc0);                                                  \
            __m256i sumi[2 * NT]; for (int t = 0; t < 2 * NT; ++t) { sumi[t] = _mm256_setzero_si256(); } \
            for (int c = 0; c < 8; c += 2) {                                                             \
                const __m256i g0 = iq3xxs_grid8<UseGather>(blk + 2 + 8 * c);                             \
                const __m256i g1 = iq3xxs_grid8<UseGather>(blk + 10 + 8 * c);                            \
                const __m256i s0 = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv, _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl3[c]))), K.bitsel), K.k7f); \
                const __m256i s1 = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv, _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl3[c + 1]))), K.bitsel), K.k7f); \
                const __m256i c0 = bd32(&sc0[c]), c1 = bd32(&sc0[c + 1]);                                \
                for (int t = 0; t < NT; ++t) {                                                           \
                    const int8_t * q8 = y[t][sb].qs + 32 * c;                                            \
                    sumi[2 * t]     = dacc(sumi[2 * t],     _mm256_maddubs_epi16(g0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(q8)), s0)), c0); \
                    sumi[2 * t + 1] = dacc(sumi[2 * t + 1], _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32)), s1)), c1); \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int t = 0; t < NT; ++t) {                                                               \
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2 * t], sumi[2 * t + 1])), accf[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.25f * hsum256(accf[t]); }                       \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* ---- IQ2_S (B=82, K=0.125f): prep2s + tab4 + explicit signs ---- */                                   \
struct K2s {                                                                                             \
    __m256i qhx, qhm, mulk, smask, bitsel, k7f;                                                          \
    __m128i k0f, one8;                                                                                   \
    NC_IQ_TARGET(ATTR_STR) K2s() {                                                                       \
        qhx    = _mm256_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3, 4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7);     \
        qhm    = _mm256_set1_epi32((int) 0xC0300C03u);                                                   \
        mulk   = _mm256_setr_epi16(256,64,16,4,256,64,16,4, 256,64,16,4,256,64,16,4);                    \
        smask  = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);     \
        bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);                                  \
        k7f    = _mm256_set1_epi8(0x7F);                                                                 \
        k0f    = _mm_set1_epi8(0x0F);                                                                    \
        one8   = _mm_set1_epi8(1);                                                                       \
    }                                                                                                    \
};                                                                                                       \
NC_IQ_TARGET(ATTR_STR) NC_IQ_FI __m256i prep2s(const K2s & K, const uint8_t * blk, uint16_t * ix) {      \
    const __m256i z  = _mm256_setzero_si256();                                                           \
    const __m256i QS = ld256(blk + 2);                                                                   \
    const __m256i QH = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(blk + 66))), K.qhx); \
    const __m256i H  = _mm256_and_si256(QH, K.qhm);                                                      \
    _mm256_store_si256(reinterpret_cast<__m256i *>(ix),      _mm256_or_si256(_mm256_unpacklo_epi8(QS, z), _mm256_mullo_epi16(_mm256_unpacklo_epi8(H, z), K.mulk))); \
    _mm256_store_si256(reinterpret_cast<__m256i *>(ix + 16), _mm256_or_si256(_mm256_unpackhi_epi8(QS, z), _mm256_mullo_epi16(_mm256_unpackhi_epi8(H, z), K.mulk))); \
    const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(blk + 74));                     \
    const __m128i lo = _mm_and_si128(s8, K.k0f), hi = _mm_and_si128(_mm_srli_epi16(s8, 4), K.k0f);       \
    __m128i lh = _mm_unpacklo_epi64(lo, hi);                                                             \
    lh = _mm_or_si128(_mm_add_epi8(lh, lh), K.one8);                                                     \
    return _mm256_cvtepu8_epi16(lh);                                                                     \
}                                                                                                        \
template <int NT, bool CheckNz, bool UseGather>                                                          \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq2s(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys,        \
               int r0, int r1) {                                                                         \
    static constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};                                             \
    const IqTabs & T = iq_tabs();                                                                        \
    const K2s K;                                                                                         \
    alignas(32) uint16_t ix0[32], ix1[32];                                                               \
    int r = r0;                                                                                          \
    if constexpr (NT == 1) {                                                                             \
        const IqQ8K * y0 = y[0]; float * out0 = ys[0];                                                   \
        for (; r + 1 < r1; r += 2) {                                                                     \
            const uint8_t * rp0 = w + (size_t) r * rb, * rp1 = rp0 + rb;                                 \
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();                               \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                if constexpr (CheckNz) { if (y0[sb].nz == 0) { continue; } }                             \
                const uint8_t * b0 = rp0 + (size_t) sb * 82u, * b1 = rp1 + (size_t) sb * 82u;            \
                _mm_prefetch(reinterpret_cast<const char *>(b0 + 328), _MM_HINT_T0);                     \
                _mm_prefetch(reinterpret_cast<const char *>(b1 + 328), _MM_HINT_T0);                     \
                const __m256i Z0 = prep2s(K, b0, ix0);                                                   \
                const __m256i Z1 = prep2s(K, b1, ix1);                                                   \
                __m256i s0a = _mm256_setzero_si256(), s0b = _mm256_setzero_si256();                      \
                __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();                      \
                const int8_t * q8 = y0[sb].qs;                                                           \
                for (int c = 0; c < 8; c += 2) {                                                         \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c)); \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c + 32)); \
                    const __m256i wc0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.wctl2s[c])); \
                    const __m256i wc1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.wctl2s[c + 1])); \
                    const uint16_t * xi0a = ix0 + 4 * kPos[c], * xi0b = ix0 + 4 * kPos[c + 1];           \
                    s0a = dacc(s0a, _mm256_maddubs_epi16(iq2s_grid4<UseGather>(xi0a),                    \
                                                         _mm256_sign_epi8(x0, sgn32_k7f(b0 + 34 + 4 * c, K.smask, K.bitsel, K.k7f))), \
                               _mm256_shuffle_epi8(Z0, wc0));                                            \
                    s0b = dacc(s0b, _mm256_maddubs_epi16(iq2s_grid4<UseGather>(xi0b),                    \
                                                         _mm256_sign_epi8(x1, sgn32_k7f(b0 + 38 + 4 * c, K.smask, K.bitsel, K.k7f))), \
                               _mm256_shuffle_epi8(Z0, wc1));                                            \
                    const uint16_t * xi1a = ix1 + 4 * kPos[c], * xi1b = ix1 + 4 * kPos[c + 1];           \
                    s1a = dacc(s1a, _mm256_maddubs_epi16(iq2s_grid4<UseGather>(xi1a),                    \
                                                         _mm256_sign_epi8(x0, sgn32_k7f(b1 + 34 + 4 * c, K.smask, K.bitsel, K.k7f))), \
                               _mm256_shuffle_epi8(Z1, wc0));                                            \
                    s1b = dacc(s1b, _mm256_maddubs_epi16(iq2s_grid4<UseGather>(xi1b),                    \
                                                         _mm256_sign_epi8(x1, sgn32_k7f(b1 + 38 + 4 * c, K.smask, K.bitsel, K.k7f))), \
                               _mm256_shuffle_epi8(Z1, wc1));                                            \
                }                                                                                        \
                const float dy = y0[sb].d;                                                               \
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b0)) * dy), _mm256_cvtepi32_ps(_mm256_add_epi32(s0a, s0b)), acc0); \
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b1)) * dy), _mm256_cvtepi32_ps(_mm256_add_epi32(s1a, s1b)), acc1); \
            }                                                                                            \
            out0[r - r0]     = 0.125f * hsum256(acc0);                                                   \
            out0[r - r0 + 1] = 0.125f * hsum256(acc1);                                                   \
        }                                                                                                \
    } else if constexpr (NT == 2) {                                                                      \
        const IqQ8K * y0 = y[0], * y1 = y[1];                                                            \
        float * o0 = ys[0], * o1 = ys[1];                                                                \
        for (; r + 1 < r1; r += 2) {                                                                     \
            const uint8_t * rp0 = w + (size_t) r * rb, * rp1 = rp0 + rb;                                 \
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();                                 \
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();                                 \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                if constexpr (CheckNz) { if ((y0[sb].nz | y1[sb].nz) == 0) { continue; } }               \
                const uint8_t * b0 = rp0 + (size_t) sb * 82u, * b1 = rp1 + (size_t) sb * 82u;            \
                _mm_prefetch(reinterpret_cast<const char *>(b0 + 328), _MM_HINT_T0);                     \
                _mm_prefetch(reinterpret_cast<const char *>(b1 + 328), _MM_HINT_T0);                     \
                const __m256i Z0 = prep2s(K, b0, ix0);                                                   \
                const __m256i Z1 = prep2s(K, b1, ix1);                                                   \
                __m256i s00 = _mm256_setzero_si256(), s01 = _mm256_setzero_si256();                      \
                __m256i s10 = _mm256_setzero_si256(), s11 = _mm256_setzero_si256();                      \
                const int8_t * q0 = y0[sb].qs, * q1 = y1[sb].qs;                                         \
                for (int c = 0; c < 8; ++c) {                                                            \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q0 + 32 * c)); \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q1 + 32 * c)); \
                    const __m256i wc = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.wctl2s[c])); \
                    const uint16_t * xi0 = ix0 + 4 * kPos[c];                                            \
                    const __m256i g0  = iq2s_grid4<UseGather>(xi0);                                      \
                    const __m256i sg0 = sgn32_k7f(b0 + 34 + 4 * c, K.smask, K.bitsel, K.k7f);            \
                    const __m256i cv0 = _mm256_shuffle_epi8(Z0, wc);                                     \
                    s00 = dacc(s00, _mm256_maddubs_epi16(g0, _mm256_sign_epi8(x0, sg0)), cv0);           \
                    s01 = dacc(s01, _mm256_maddubs_epi16(g0, _mm256_sign_epi8(x1, sg0)), cv0);           \
                    const uint16_t * xi1 = ix1 + 4 * kPos[c];                                            \
                    const __m256i g1  = iq2s_grid4<UseGather>(xi1);                                      \
                    const __m256i sg1 = sgn32_k7f(b1 + 34 + 4 * c, K.smask, K.bitsel, K.k7f);            \
                    const __m256i cv1 = _mm256_shuffle_epi8(Z1, wc);                                     \
                    s10 = dacc(s10, _mm256_maddubs_epi16(g1, _mm256_sign_epi8(x0, sg1)), cv1);           \
                    s11 = dacc(s11, _mm256_maddubs_epi16(g1, _mm256_sign_epi8(x1, sg1)), cv1);           \
                }                                                                                        \
                const float d0 = f16_hw(le16(b0)), d1 = f16_hw(le16(b1));                                \
                const float dy0 = y0[sb].d, dy1 = y1[sb].d;                                              \
                a00 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy0), _mm256_cvtepi32_ps(s00), a00);           \
                a01 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy1), _mm256_cvtepi32_ps(s01), a01);           \
                a10 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy0), _mm256_cvtepi32_ps(s10), a10);           \
                a11 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy1), _mm256_cvtepi32_ps(s11), a11);           \
            }                                                                                            \
            o0[r - r0]     = 0.125f * hsum256(a00); o1[r - r0]     = 0.125f * hsum256(a01);              \
            o0[r - r0 + 1] = 0.125f * hsum256(a10); o1[r - r0 + 1] = 0.125f * hsum256(a11);              \
        }                                                                                                \
    }                                                                                                    \
    for (; r < r1; ++r) {                                                                                \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }                 \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if constexpr (CheckNz) {                                                                     \
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }                        \
                if (!any) { continue; }                                                                  \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 82u;                                                \
            _mm_prefetch(reinterpret_cast<const char *>(blk + 328), _MM_HINT_T0);                        \
            const __m256i Z = prep2s(K, blk, ix0);                                                       \
            __m256i sumi[2 * NT]; for (int t = 0; t < 2 * NT; ++t) { sumi[t] = _mm256_setzero_si256(); } \
            for (int c = 0; c < 8; ++c) {                                                                \
                const uint16_t * xi = ix0 + 4 * kPos[c];                                                 \
                const __m256i g  = tab4_64(iq2s_grid, xi[0], xi[1], xi[2], xi[3]);                       \
                const __m256i sg = sgn32_k7f(blk + 34 + 4 * c, K.smask, K.bitsel, K.k7f);                \
                const __m256i cv = _mm256_shuffle_epi8(Z, _mm256_load_si256(reinterpret_cast<const __m256i *>(T.wctl2s[c]))); \
                for (int t = 0; t < NT; ++t) {                                                           \
                    const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i *>(y[t][sb].qs + 32 * c)); \
                    sumi[2 * t + (c & 1)] = dacc(sumi[2 * t + (c & 1)], _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sg)), cv); \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int t = 0; t < NT; ++t) {                                                               \
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2 * t], sumi[2 * t + 1])), accf[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.125f * hsum256(accf[t]); }                      \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* Multi-token 2-row unrolled vpsignb-free IQ2_S (n_tok in 2..32):                                      */ \
/* iq2s_grid bytes are in {8, 25, 43} -> max adjacent pair sum = 86 -> 255*86 = 21930 < 32767,          */ \
/* so maddubs_epi16(u_x, signed_w) NEVER saturates int16 (100% bit-exact, zero inner-loop vpsignb!).    */ \
template <bool CheckNz, bool UseGather>                                                                  \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq2s_many(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys,   \
                    int n_tok, int r0, int r1) {                                                         \
    static constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};                                             \
    const IqTabs & T = iq_tabs();                                                                        \
    const K2s K;                                                                                         \
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);                                                   \
    alignas(32) uint16_t ix0[32], ix1[32];                                                               \
    alignas(32) __m256i sw0[8], sw1[8], cv0[8], cv1[8];                                                  \
    alignas(32) __m256  acc0[32], acc1[32];                                                              \
    alignas(32) uint8_t ux_cache[32][4 * 256];                                                           \
    alignas(32) uint8_t ux_sb[32][256];                                                                  \
    int nz_idx[32];                                                                                      \
    int all_nn = 1;                                                                                      \
    for (int t = 0; t < n_tok && all_nn; ++t) {                                                          \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if (y[t][sb].nz != 0 && y[t][sb].nonneg == 0) { all_nn = 0; break; }                         \
        }                                                                                                \
    }                                                                                                    \
    const bool cached_ux = (!all_nn) && (nb <= 4);                                                       \
    if (cached_ux) {                                                                                     \
        for (int t = 0; t < n_tok; ++t) {                                                                \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                const int8_t * src = y[t][sb].qs;                                                        \
                uint8_t * dst = ux_cache[t] + (size_t) sb * 256u;                                        \
                for (int i = 0; i < 256; i += 32) {                                                      \
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i),                             \
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i)), k80)); \
                }                                                                                        \
            }                                                                                            \
        }                                                                                                \
    }                                                                                                    \
    int r = r0;                                                                                          \
    for (; r + 1 < r1; r += 2) {                                                                         \
        const uint8_t * rp0 = w + (size_t) r * rb, * rp1 = rp0 + rb;                                     \
        for (int t = 0; t < n_tok; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); } \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            int n_act = 0;                                                                               \
            if constexpr (CheckNz) {                                                                     \
                for (int t = 0; t < n_tok; ++t) {                                                        \
                    if (y[t][sb].nz != 0) { nz_idx[n_act++] = t; }                                       \
                }                                                                                        \
                if (n_act == 0) { continue; }                                                            \
            } else {                                                                                     \
                n_act = n_tok;                                                                           \
                for (int t = 0; t < n_tok; ++t) { nz_idx[t] = t; }                                       \
            }                                                                                            \
            const uint8_t * b0 = rp0 + (size_t) sb * 82u, * b1 = rp1 + (size_t) sb * 82u;                \
            _mm_prefetch(reinterpret_cast<const char *>(b0 + 328), _MM_HINT_T0);                         \
            _mm_prefetch(reinterpret_cast<const char *>(b1 + 328), _MM_HINT_T0);                         \
            const __m256i Z0 = prep2s(K, b0, ix0);                                                       \
            const __m256i Z1 = prep2s(K, b1, ix1);                                                       \
            __m256i bias0 = _mm256_setzero_si256(), bias1 = _mm256_setzero_si256();                      \
            for (int ch = 0; ch < 8; ++ch) {                                                             \
                const __m256i wc = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.wctl2s[ch]));   \
                const uint16_t * xi0 = ix0 + 4 * kPos[ch];                                               \
                const __m256i w0 = _mm256_sign_epi8(iq2s_grid4<UseGather>(xi0),                          \
                                                    sgn32_k7f(b0 + 34 + 4 * ch, K.smask, K.bitsel, K.k7f)); \
                const __m256i c0 = _mm256_shuffle_epi8(Z0, wc);                                          \
                sw0[ch] = w0; cv0[ch] = c0;                                                              \
                const uint16_t * xi1 = ix1 + 4 * kPos[ch];                                               \
                const __m256i w1 = _mm256_sign_epi8(iq2s_grid4<UseGather>(xi1),                          \
                                                    sgn32_k7f(b1 + 34 + 4 * ch, K.smask, K.bitsel, K.k7f)); \
                const __m256i c1 = _mm256_shuffle_epi8(Z1, wc);                                          \
                sw1[ch] = w1; cv1[ch] = c1;                                                              \
                if (!all_nn) {                                                                           \
                    bias0 = dacc(bias0, _mm256_maddubs_epi16(k80, w0), c0);                              \
                    bias1 = dacc(bias1, _mm256_maddubs_epi16(k80, w1), c1);                              \
                }                                                                                        \
            }                                                                                            \
            if (!all_nn && !cached_ux) {                                                                 \
                for (int ai = 0; ai < n_act; ++ai) {                                                     \
                    const int t = nz_idx[ai];                                                            \
                    const int8_t * src = y[t][sb].qs;                                                    \
                    for (int i = 0; i < 256; i += 32) {                                                  \
                        _mm256_store_si256(reinterpret_cast<__m256i *>(ux_sb[ai] + i),                   \
                                           _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i)), k80)); \
                    }                                                                                    \
                }                                                                                        \
            }                                                                                            \
            const float d0 = f16_hw(le16(b0)), d1 = f16_hw(le16(b1));                                    \
            int ai = 0;                                                                                  \
            for (; ai + 4 <= n_act; ai += 4) {                                                           \
                const int t0 = nz_idx[ai], t1 = nz_idx[ai + 1], t2 = nz_idx[ai + 2], t3 = nz_idx[ai + 3]; \
                const uint8_t * q0 = all_nn ? reinterpret_cast<const uint8_t *>(y[t0][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t0] + (size_t) sb * 256u) : ux_sb[ai]); \
                const uint8_t * q1 = all_nn ? reinterpret_cast<const uint8_t *>(y[t1][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t1] + (size_t) sb * 256u) : ux_sb[ai + 1]); \
                const uint8_t * q2 = all_nn ? reinterpret_cast<const uint8_t *>(y[t2][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t2] + (size_t) sb * 256u) : ux_sb[ai + 2]); \
                const uint8_t * q3 = all_nn ? reinterpret_cast<const uint8_t *>(y[t3][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t3] + (size_t) sb * 256u) : ux_sb[ai + 3]); \
                __m256i s00 = _mm256_setzero_si256(), s01 = _mm256_setzero_si256();                      \
                __m256i s02 = _mm256_setzero_si256(), s03 = _mm256_setzero_si256();                      \
                __m256i s10 = _mm256_setzero_si256(), s11 = _mm256_setzero_si256();                      \
                __m256i s12 = _mm256_setzero_si256(), s13 = _mm256_setzero_si256();                      \
                for (int ch = 0; ch < 8; ++ch) {                                                         \
                    const __m256i w0 = sw0[ch], c0 = cv0[ch], w1 = sw1[ch], c1 = cv1[ch];                \
                    const int off = 32 * ch;                                                             \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q0 + off));   \
                    s00 = dacc(s00, _mm256_maddubs_epi16(x0, w0), c0);                                   \
                    s10 = dacc(s10, _mm256_maddubs_epi16(x0, w1), c1);                                   \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q1 + off));   \
                    s01 = dacc(s01, _mm256_maddubs_epi16(x1, w0), c0);                                   \
                    s11 = dacc(s11, _mm256_maddubs_epi16(x1, w1), c1);                                   \
                    const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q2 + off));   \
                    s02 = dacc(s02, _mm256_maddubs_epi16(x2, w0), c0);                                   \
                    s12 = dacc(s12, _mm256_maddubs_epi16(x2, w1), c1);                                   \
                    const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q3 + off));   \
                    s03 = dacc(s03, _mm256_maddubs_epi16(x3, w0), c0);                                   \
                    s13 = dacc(s13, _mm256_maddubs_epi16(x3, w1), c1);                                   \
                }                                                                                        \
                if (!all_nn) {                                                                           \
                    s00 = _mm256_sub_epi32(s00, bias0); s01 = _mm256_sub_epi32(s01, bias0);              \
                    s02 = _mm256_sub_epi32(s02, bias0); s03 = _mm256_sub_epi32(s03, bias0);              \
                    s10 = _mm256_sub_epi32(s10, bias1); s11 = _mm256_sub_epi32(s11, bias1);              \
                    s12 = _mm256_sub_epi32(s12, bias1); s13 = _mm256_sub_epi32(s13, bias1);              \
                }                                                                                        \
                const float dy0 = y[t0][sb].d, dy1 = y[t1][sb].d, dy2 = y[t2][sb].d, dy3 = y[t3][sb].d;  \
                acc0[t0] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy0), _mm256_cvtepi32_ps(s00), acc0[t0]); \
                acc0[t1] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy1), _mm256_cvtepi32_ps(s01), acc0[t1]); \
                acc0[t2] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy2), _mm256_cvtepi32_ps(s02), acc0[t2]); \
                acc0[t3] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy3), _mm256_cvtepi32_ps(s03), acc0[t3]); \
                acc1[t0] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy0), _mm256_cvtepi32_ps(s10), acc1[t0]); \
                acc1[t1] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy1), _mm256_cvtepi32_ps(s11), acc1[t1]); \
                acc1[t2] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy2), _mm256_cvtepi32_ps(s12), acc1[t2]); \
                acc1[t3] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy3), _mm256_cvtepi32_ps(s13), acc1[t3]); \
            }                                                                                            \
            for (; ai < n_act; ++ai) {                                                                   \
                const int t = nz_idx[ai];                                                                \
                const uint8_t * qt = all_nn ? reinterpret_cast<const uint8_t *>(y[t][sb].qs)             \
                                            : (cached_ux ? (ux_cache[t] + (size_t) sb * 256u) : ux_sb[ai]); \
                __m256i s0a = _mm256_setzero_si256(), s0b = _mm256_setzero_si256();                      \
                __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();                      \
                for (int ch = 0; ch < 8; ch += 2) {                                                      \
                    const __m256i xa = _mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch)); \
                    const __m256i xb = _mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch + 32)); \
                    s0a = dacc(s0a, _mm256_maddubs_epi16(xa, sw0[ch]),     cv0[ch]);                     \
                    s0b = dacc(s0b, _mm256_maddubs_epi16(xb, sw0[ch + 1]), cv0[ch + 1]);                 \
                    s1a = dacc(s1a, _mm256_maddubs_epi16(xa, sw1[ch]),     cv1[ch]);                     \
                    s1b = dacc(s1b, _mm256_maddubs_epi16(xb, sw1[ch + 1]), cv1[ch + 1]);                 \
                }                                                                                        \
                __m256i s0 = _mm256_add_epi32(s0a, s0b), s1 = _mm256_add_epi32(s1a, s1b);                \
                if (!all_nn) { s0 = _mm256_sub_epi32(s0, bias0); s1 = _mm256_sub_epi32(s1, bias1); }     \
                const float dy = y[t][sb].d;                                                             \
                acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy), _mm256_cvtepi32_ps(s0), acc0[t]);     \
                acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy), _mm256_cvtepi32_ps(s1), acc1[t]);     \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < n_tok; ++t) {                                                                \
            ys[t][r - r0]     = 0.125f * hsum256(acc0[t]);                                               \
            ys[t][r - r0 + 1] = 0.125f * hsum256(acc1[t]);                                               \
        }                                                                                                \
    }                                                                                                    \
    for (; r < r1; ++r) {                                                                                \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        for (int t = 0; t < n_tok; ++t) { acc0[t] = _mm256_setzero_ps(); }                               \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            int n_act = 0;                                                                               \
            if constexpr (CheckNz) {                                                                     \
                for (int t = 0; t < n_tok; ++t) { if (y[t][sb].nz != 0) { nz_idx[n_act++] = t; } }       \
                if (n_act == 0) { continue; }                                                            \
            } else {                                                                                     \
                n_act = n_tok; for (int t = 0; t < n_tok; ++t) { nz_idx[t] = t; }                        \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 82u;                                                \
            const __m256i Z = prep2s(K, blk, ix0);                                                       \
            __m256i bias0 = _mm256_setzero_si256();                                                      \
            for (int ch = 0; ch < 8; ++ch) {                                                             \
                const uint16_t * xi = ix0 + 4 * kPos[ch];                                                \
                const __m256i w0 = _mm256_sign_epi8(iq2s_grid4<UseGather>(xi),                           \
                                                    sgn32_k7f(blk + 34 + 4 * ch, K.smask, K.bitsel, K.k7f)); \
                const __m256i c0 = _mm256_shuffle_epi8(Z, _mm256_load_si256(reinterpret_cast<const __m256i *>(T.wctl2s[ch]))); \
                sw0[ch] = w0; cv0[ch] = c0;                                                              \
                if (!all_nn) { bias0 = dacc(bias0, _mm256_maddubs_epi16(k80, w0), c0); }                 \
            }                                                                                            \
            if (!all_nn && !cached_ux) {                                                                 \
                for (int ai = 0; ai < n_act; ++ai) {                                                     \
                    const int t = nz_idx[ai];                                                            \
                    const int8_t * src = y[t][sb].qs;                                                    \
                    for (int i = 0; i < 256; i += 32) {                                                  \
                        _mm256_store_si256(reinterpret_cast<__m256i *>(ux_sb[ai] + i),                   \
                                           _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i)), k80)); \
                    }                                                                                    \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int ai = 0; ai < n_act; ++ai) {                                                         \
                const int t = nz_idx[ai];                                                                \
                const uint8_t * qt = all_nn ? reinterpret_cast<const uint8_t *>(y[t][sb].qs)             \
                                            : (cached_ux ? (ux_cache[t] + (size_t) sb * 256u) : ux_sb[ai]); \
                __m256i sa = _mm256_setzero_si256(), sb_v = _mm256_setzero_si256();                      \
                for (int ch = 0; ch < 8; ch += 2) {                                                      \
                    sa   = dacc(sa,   _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch)),      sw0[ch]),     cv0[ch]); \
                    sb_v = dacc(sb_v, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch + 32)), sw0[ch + 1]), cv0[ch + 1]); \
                }                                                                                        \
                __m256i s0 = _mm256_add_epi32(sa, sb_v);                                                 \
                if (!all_nn) { s0 = _mm256_sub_epi32(s0, bias0); }                                       \
                acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(s0), acc0[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < n_tok; ++t) { ys[t][r - r0] = 0.125f * hsum256(acc0[t]); }                   \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* ---- IQ2_XS (B=74, K=0.125f): in-register 7-bit parity LUT + tab4, 0 sign gathers ---- */             \
template <int NT, bool CheckNz>                                                                          \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq2xs(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys,       \
                int r0, int r1) {                                                                        \
    const IqTabs & T = iq_tabs();                                                                        \
    const __m128i k0f128 = _mm_set1_epi8(0x0F), one8 = _mm_set1_epi8(1);                                 \
    const __m256i k0f    = _mm256_set1_epi8(0x0F);                                                       \
    const __m256i pt     = _mm256_broadcastsi128_si256(_mm_setr_epi8(0,-128,-128,0,-128,0,0,-128,-128,0,0,-128,0,-128,-128,0)); \
    const __m256i bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);                        \
    const __m256i k7f    = _mm256_set1_epi8(0x7F);                                                       \
    const __m256i smask  = _mm256_setr_epi8(0,0,0,0,0,0,0,0,2,2,2,2,2,2,2,2, 4,4,4,4,4,4,4,4,6,6,6,6,6,6,6,6); \
    for (int r = r0; r < r1; ++r) {                                                                      \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }                 \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if constexpr (CheckNz) {                                                                     \
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }                        \
                if (!any) { continue; }                                                                  \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 74u;                                                \
            _mm_prefetch(reinterpret_cast<const char *>(blk + 296), _MM_HINT_T0);                        \
            const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(blk + 66));             \
            __m128i lh = _mm_unpacklo_epi64(_mm_and_si128(s8, k0f128), _mm_and_si128(_mm_srli_epi16(s8, 4), k0f128)); \
            const __m256i Z = _mm256_cvtepu8_epi16(_mm_or_si128(_mm_add_epi8(lh, lh), one8));            \
            __m256i sumi[2 * NT]; for (int t = 0; t < 2 * NT; ++t) { sumi[t] = _mm256_setzero_si256(); } \
            for (int c = 0; c < 8; ++c) {                                                                \
                const uint8_t * vp = blk + 2 + 8 * c;                                                    \
                const uint32_t w0 = le32(vp), w1 = le32(vp + 4);                                         \
                const __m256i g = tab4_64(iq2xs_grid, w0 & 511u, (w0 >> 16) & 511u, w1 & 511u, (w1 >> 16) & 511u); \
                /* 4 x 7-bit sign indices at u16 >> 9 -> compute parity bit 7 in registers */            \
                const __m256i sw = _mm256_srli_epi16(_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(vp))), 9); \
                const __m256i sb8 = _mm256_or_si256(sw, _mm256_shuffle_epi8(pt, _mm256_and_si256(_mm256_xor_si256(sw, _mm256_srli_epi16(sw, 4)), k0f))); \
                const __m256i sg  = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(sb8, smask), bitsel), k7f); \
                const __m256i cv  = _mm256_shuffle_epi8(Z, _mm256_load_si256(reinterpret_cast<const __m256i *>(T.wctl2s[c]))); \
                for (int t = 0; t < NT; ++t) {                                                           \
                    const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i *>(y[t][sb].qs + 32 * c)); \
                    sumi[2 * t + (c & 1)] = dacc(sumi[2 * t + (c & 1)], _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sg)), cv); \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int t = 0; t < NT; ++t) {                                                               \
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2 * t], sumi[2 * t + 1])), accf[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.125f * hsum256(accf[t]); }                      \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* ---- IQ2_XXS (B=66, K=0.125f): prep2 + tab4, 0 sign gathers ---- */                                   \
NC_IQ_TARGET(ATTR_STR) NC_IQ_FI __m256i prep2(const K3 & K, const uint8_t * qs, uint32_t * sc) {         \
    const __m256i A = ld256(qs), B = ld256(qs + 32);                                                     \
    const __m256i W = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(A), _mm256_castsi256_ps(B), 0xDD)); \
    const __m256i v = _mm256_or_si256(_mm256_and_si256(W, K.keep0), _mm256_slli_epi32(_mm256_and_si256(W, K.m1), 2)); \
    const __m256i f = _mm256_or_si256(_mm256_and_si256(v, K.keep1), _mm256_slli_epi32(_mm256_and_si256(v, K.m2), 1)); \
    const __m256i s = _mm256_or_si256(f, _mm256_shuffle_epi8(K.pt, _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), K.k0f))); \
    __m256i c = _mm256_or_si256(_mm256_srli_epi32(W, 27), K.one);                                        \
    c = _mm256_or_si256(c, _mm256_slli_epi32(c, 16));                                                    \
    _mm256_store_si256(reinterpret_cast<__m256i *>(sc), c);                                              \
    return _mm256_permute4x64_epi64(_mm256_shuffle_epi8(s, K.tsh), 0xD8);                                \
}                                                                                                        \
template <int NT, bool CheckNz, bool UseGather>                                                          \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq2xxs(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys,      \
                 int r0, int r1) {                                                                       \
    static constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};                                             \
    const IqTabs & T = iq_tabs();                                                                        \
    const K3 K;                                                                                          \
    alignas(32) uint32_t sc0[8], sc1[8];                                                                 \
    int r = r0;                                                                                          \
    if constexpr (NT == 1) {                                                                             \
        const IqQ8K * y0 = y[0]; float * out0 = ys[0];                                                   \
        for (; r + 1 < r1; r += 2) {                                                                     \
            const uint8_t * rp0 = w + (size_t) r * rb, * rp1 = rp0 + rb;                                 \
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();                               \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                if constexpr (CheckNz) { if (y0[sb].nz == 0) { continue; } }                             \
                const uint8_t * b0 = rp0 + (size_t) sb * 66u, * b1 = rp1 + (size_t) sb * 66u;            \
                _mm_prefetch(reinterpret_cast<const char *>(b0 + 264), _MM_HINT_T0);                     \
                _mm_prefetch(reinterpret_cast<const char *>(b1 + 264), _MM_HINT_T0);                     \
                const __m256i Tv0 = prep2(K, b0 + 2, sc0);                                               \
                const __m256i Tv1 = prep2(K, b1 + 2, sc1);                                               \
                __m256i s0a = _mm256_setzero_si256(), s0b = _mm256_setzero_si256();                      \
                __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();                      \
                const int8_t * q8 = y0[sb].qs;                                                           \
                for (int c = 0; c < 8; c += 2) {                                                         \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c)); \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q8 + 32 * c + 32)); \
                    const __m256i ct0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl2[c])); \
                    const __m256i ct1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl2[c + 1])); \
                    const uint32_t a0a = le32(b0 + 2 + 8 * c), a0b = le32(b0 + 10 + 8 * c);              \
                    const __m256i sg0a = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv0, ct0), K.bitsel), K.k7f); \
                    const __m256i sg0b = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv0, ct1), K.bitsel), K.k7f); \
                    s0a = dacc(s0a, _mm256_maddubs_epi16(iq2xxs_grid4<UseGather>(a0a), _mm256_sign_epi8(x0, sg0a)), bd32(&sc0[kPos[c]])); \
                    s0b = dacc(s0b, _mm256_maddubs_epi16(iq2xxs_grid4<UseGather>(a0b), _mm256_sign_epi8(x1, sg0b)), bd32(&sc0[kPos[c + 1]])); \
                    const uint32_t a1a = le32(b1 + 2 + 8 * c), a1b = le32(b1 + 10 + 8 * c);              \
                    const __m256i sg1a = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv1, ct0), K.bitsel), K.k7f); \
                    const __m256i sg1b = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv1, ct1), K.bitsel), K.k7f); \
                    s1a = dacc(s1a, _mm256_maddubs_epi16(iq2xxs_grid4<UseGather>(a1a), _mm256_sign_epi8(x0, sg1a)), bd32(&sc1[kPos[c]])); \
                    s1b = dacc(s1b, _mm256_maddubs_epi16(iq2xxs_grid4<UseGather>(a1b), _mm256_sign_epi8(x1, sg1b)), bd32(&sc1[kPos[c + 1]])); \
                }                                                                                        \
                const float dy = y0[sb].d;                                                               \
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b0)) * dy), _mm256_cvtepi32_ps(_mm256_add_epi32(s0a, s0b)), acc0); \
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(f16_hw(le16(b1)) * dy), _mm256_cvtepi32_ps(_mm256_add_epi32(s1a, s1b)), acc1); \
            }                                                                                            \
            out0[r - r0]     = 0.125f * hsum256(acc0);                                                   \
            out0[r - r0 + 1] = 0.125f * hsum256(acc1);                                                   \
        }                                                                                                \
    } else if constexpr (NT == 2) {                                                                      \
        const IqQ8K * y0 = y[0], * y1 = y[1];                                                            \
        float * o0 = ys[0], * o1 = ys[1];                                                                \
        for (; r + 1 < r1; r += 2) {                                                                     \
            const uint8_t * rp0 = w + (size_t) r * rb, * rp1 = rp0 + rb;                                 \
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();                                 \
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();                                 \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                if constexpr (CheckNz) { if ((y0[sb].nz | y1[sb].nz) == 0) { continue; } }               \
                const uint8_t * b0 = rp0 + (size_t) sb * 66u, * b1 = rp1 + (size_t) sb * 66u;            \
                _mm_prefetch(reinterpret_cast<const char *>(b0 + 264), _MM_HINT_T0);                     \
                _mm_prefetch(reinterpret_cast<const char *>(b1 + 264), _MM_HINT_T0);                     \
                const __m256i Tv0 = prep2(K, b0 + 2, sc0);                                               \
                const __m256i Tv1 = prep2(K, b1 + 2, sc1);                                               \
                __m256i s00 = _mm256_setzero_si256(), s01 = _mm256_setzero_si256();                      \
                __m256i s10 = _mm256_setzero_si256(), s11 = _mm256_setzero_si256();                      \
                const int8_t * q0 = y0[sb].qs, * q1 = y1[sb].qs;                                         \
                for (int c = 0; c < 8; ++c) {                                                            \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q0 + 32 * c)); \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q1 + 32 * c)); \
                    const __m256i ct = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl2[c])); \
                    const uint32_t a0 = le32(b0 + 2 + 8 * c);                                            \
                    const __m256i g0  = iq2xxs_grid4<UseGather>(a0);                                     \
                    const __m256i sg0 = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv0, ct), K.bitsel), K.k7f); \
                    const __m256i cv0 = bd32(&sc0[kPos[c]]);                                             \
                    s00 = dacc(s00, _mm256_maddubs_epi16(g0, _mm256_sign_epi8(x0, sg0)), cv0);           \
                    s01 = dacc(s01, _mm256_maddubs_epi16(g0, _mm256_sign_epi8(x1, sg0)), cv0);           \
                    const uint32_t a1 = le32(b1 + 2 + 8 * c);                                            \
                    const __m256i g1  = iq2xxs_grid4<UseGather>(a1);                                     \
                    const __m256i sg1 = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv1, ct), K.bitsel), K.k7f); \
                    const __m256i cv1 = bd32(&sc1[kPos[c]]);                                             \
                    s10 = dacc(s10, _mm256_maddubs_epi16(g1, _mm256_sign_epi8(x0, sg1)), cv1);           \
                    s11 = dacc(s11, _mm256_maddubs_epi16(g1, _mm256_sign_epi8(x1, sg1)), cv1);           \
                }                                                                                        \
                const float d0 = f16_hw(le16(b0)), d1 = f16_hw(le16(b1));                                \
                const float dy0 = y0[sb].d, dy1 = y1[sb].d;                                              \
                a00 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy0), _mm256_cvtepi32_ps(s00), a00);           \
                a01 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy1), _mm256_cvtepi32_ps(s01), a01);           \
                a10 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy0), _mm256_cvtepi32_ps(s10), a10);           \
                a11 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy1), _mm256_cvtepi32_ps(s11), a11);           \
            }                                                                                            \
            o0[r - r0]     = 0.125f * hsum256(a00); o1[r - r0]     = 0.125f * hsum256(a01);              \
            o0[r - r0 + 1] = 0.125f * hsum256(a10); o1[r - r0 + 1] = 0.125f * hsum256(a11);              \
        }                                                                                                \
    }                                                                                                    \
    for (; r < r1; ++r) {                                                                                \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }                 \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if constexpr (CheckNz) {                                                                     \
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }                        \
                if (!any) { continue; }                                                                  \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 66u;                                                \
            _mm_prefetch(reinterpret_cast<const char *>(blk + 264), _MM_HINT_T0);                        \
            const __m256i Tv = prep2(K, blk + 2, sc0);                                                   \
            __m256i sumi[2 * NT]; for (int t = 0; t < 2 * NT; ++t) { sumi[t] = _mm256_setzero_si256(); } \
            for (int c = 0; c < 8; ++c) {                                                                \
                const uint32_t a0 = le32(blk + 2 + 8 * c);                                               \
                const __m256i g  = iq2xxs_grid4<UseGather>(a0);                                          \
                const __m256i sg = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv, _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl2[c]))), K.bitsel), K.k7f); \
                const __m256i cv = bd32(&sc0[kPos[c]]);                                                  \
                for (int t = 0; t < NT; ++t) {                                                           \
                    const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i *>(y[t][sb].qs + 32 * c)); \
                    sumi[2 * t + (c & 1)] = dacc(sumi[2 * t + (c & 1)], _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sg)), cv); \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int t = 0; t < NT; ++t) {                                                               \
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2 * t], sumi[2 * t + 1])), accf[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.125f * hsum256(accf[t]); }                      \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* Multi-token 2-row unrolled vpsignb-free IQ2_XXS (n_tok in 2..32):                                    */ \
/* iq2xxs_grid bytes are in {8, 25, 43} -> max adjacent pair sum = 86 -> 255*86 = 21930 < 32767,        */ \
/* so maddubs_epi16(u_x, signed_w) NEVER saturates int16 (100% bit-exact, zero inner-loop vpsignb!).    */ \
template <bool CheckNz, bool UseGather>                                                                  \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq2xxs_many(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, \
                      int n_tok, int r0, int r1) {                                                       \
    static constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};                                             \
    const IqTabs & T = iq_tabs();                                                                        \
    const K3 K;                                                                                          \
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);                                                   \
    alignas(32) uint32_t sc0[8], sc1[8];                                                                 \
    alignas(32) __m256i sw0[8], sw1[8];                                                                  \
    alignas(32) __m256  acc0[32], acc1[32];                                                              \
    alignas(32) uint8_t ux_cache[32][4 * 256];                                                           \
    alignas(32) uint8_t ux_sb[32][256];                                                                  \
    int nz_idx[32];                                                                                      \
    int all_nn = 1;                                                                                      \
    for (int t = 0; t < n_tok && all_nn; ++t) {                                                          \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if (y[t][sb].nz != 0 && y[t][sb].nonneg == 0) { all_nn = 0; break; }                         \
        }                                                                                                \
    }                                                                                                    \
    const bool cached_ux = (!all_nn) && (nb <= 4);                                                       \
    if (cached_ux) {                                                                                     \
        for (int t = 0; t < n_tok; ++t) {                                                                \
            for (int sb = 0; sb < nb; ++sb) {                                                            \
                const int8_t * src = y[t][sb].qs;                                                        \
                uint8_t * dst = ux_cache[t] + (size_t) sb * 256u;                                        \
                for (int i = 0; i < 256; i += 32) {                                                      \
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst + i),                             \
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i)), k80)); \
                }                                                                                        \
            }                                                                                            \
        }                                                                                                \
    }                                                                                                    \
    int r = r0;                                                                                          \
    for (; r + 1 < r1; r += 2) {                                                                         \
        const uint8_t * rp0 = w + (size_t) r * rb, * rp1 = rp0 + rb;                                     \
        for (int t = 0; t < n_tok; ++t) { acc0[t] = _mm256_setzero_ps(); acc1[t] = _mm256_setzero_ps(); } \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            int n_act = 0;                                                                               \
            if constexpr (CheckNz) {                                                                     \
                for (int t = 0; t < n_tok; ++t) {                                                        \
                    if (y[t][sb].nz != 0) { nz_idx[n_act++] = t; }                                       \
                }                                                                                        \
                if (n_act == 0) { continue; }                                                            \
            } else {                                                                                     \
                n_act = n_tok;                                                                           \
                for (int t = 0; t < n_tok; ++t) { nz_idx[t] = t; }                                       \
            }                                                                                            \
            const uint8_t * b0 = rp0 + (size_t) sb * 66u, * b1 = rp1 + (size_t) sb * 66u;                \
            _mm_prefetch(reinterpret_cast<const char *>(b0 + 264), _MM_HINT_T0);                         \
            _mm_prefetch(reinterpret_cast<const char *>(b1 + 264), _MM_HINT_T0);                         \
            const __m256i Tv0 = prep2(K, b0 + 2, sc0);                                                   \
            const __m256i Tv1 = prep2(K, b1 + 2, sc1);                                                   \
            __m256i bias0 = _mm256_setzero_si256(), bias1 = _mm256_setzero_si256();                      \
            for (int ch = 0; ch < 8; ++ch) {                                                             \
                const __m256i ct = _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl2[ch]));    \
                const uint32_t a0 = le32(b0 + 2 + 8 * ch);                                               \
                const __m256i sg0 = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv0, ct), K.bitsel), K.k7f); \
                const __m256i w0  = _mm256_sign_epi8(tab4_64(iq2xxs_grid, a0 & 255u, (a0 >> 8) & 255u, (a0 >> 16) & 255u, a0 >> 24), sg0); \
                sw0[ch] = w0;                                                                            \
                const uint32_t a1 = le32(b1 + 2 + 8 * ch);                                               \
                const __m256i sg1 = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv1, ct), K.bitsel), K.k7f); \
                const __m256i w1  = _mm256_sign_epi8(tab4_64(iq2xxs_grid, a1 & 255u, (a1 >> 8) & 255u, (a1 >> 16) & 255u, a1 >> 24), sg1); \
                sw1[ch] = w1;                                                                            \
                if (!all_nn) {                                                                           \
                    bias0 = dacc(bias0, _mm256_maddubs_epi16(k80, w0), bd32(&sc0[kPos[ch]]));            \
                    bias1 = dacc(bias1, _mm256_maddubs_epi16(k80, w1), bd32(&sc1[kPos[ch]]));            \
                }                                                                                        \
            }                                                                                            \
            if (!all_nn && !cached_ux) {                                                                 \
                for (int ai = 0; ai < n_act; ++ai) {                                                     \
                    const int t = nz_idx[ai];                                                            \
                    const int8_t * src = y[t][sb].qs;                                                    \
                    for (int i = 0; i < 256; i += 32) {                                                  \
                        _mm256_store_si256(reinterpret_cast<__m256i *>(ux_sb[ai] + i),                   \
                                           _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i)), k80)); \
                    }                                                                                    \
                }                                                                                        \
            }                                                                                            \
            const float d0 = f16_hw(le16(b0)), d1 = f16_hw(le16(b1));                                    \
            int ai = 0;                                                                                  \
            for (; ai + 4 <= n_act; ai += 4) {                                                           \
                const int t0 = nz_idx[ai], t1 = nz_idx[ai + 1], t2 = nz_idx[ai + 2], t3 = nz_idx[ai + 3]; \
                const uint8_t * q0 = all_nn ? reinterpret_cast<const uint8_t *>(y[t0][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t0] + (size_t) sb * 256u) : ux_sb[ai]); \
                const uint8_t * q1 = all_nn ? reinterpret_cast<const uint8_t *>(y[t1][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t1] + (size_t) sb * 256u) : ux_sb[ai + 1]); \
                const uint8_t * q2 = all_nn ? reinterpret_cast<const uint8_t *>(y[t2][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t2] + (size_t) sb * 256u) : ux_sb[ai + 2]); \
                const uint8_t * q3 = all_nn ? reinterpret_cast<const uint8_t *>(y[t3][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t3] + (size_t) sb * 256u) : ux_sb[ai + 3]); \
                __m256i s00 = _mm256_setzero_si256(), s01 = _mm256_setzero_si256();                      \
                __m256i s02 = _mm256_setzero_si256(), s03 = _mm256_setzero_si256();                      \
                __m256i s10 = _mm256_setzero_si256(), s11 = _mm256_setzero_si256();                      \
                __m256i s12 = _mm256_setzero_si256(), s13 = _mm256_setzero_si256();                      \
                for (int ch = 0; ch < 8; ++ch) {                                                         \
                    const __m256i w0 = sw0[ch], c0 = bd32(&sc0[kPos[ch]]);                               \
                    const __m256i w1 = sw1[ch], c1 = bd32(&sc1[kPos[ch]]);                               \
                    const int off = 32 * ch;                                                             \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q0 + off));   \
                    s00 = dacc(s00, _mm256_maddubs_epi16(x0, w0), c0);                                   \
                    s10 = dacc(s10, _mm256_maddubs_epi16(x0, w1), c1);                                   \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q1 + off));   \
                    s01 = dacc(s01, _mm256_maddubs_epi16(x1, w0), c0);                                   \
                    s11 = dacc(s11, _mm256_maddubs_epi16(x1, w1), c1);                                   \
                    const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q2 + off));   \
                    s02 = dacc(s02, _mm256_maddubs_epi16(x2, w0), c0);                                   \
                    s12 = dacc(s12, _mm256_maddubs_epi16(x2, w1), c1);                                   \
                    const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q3 + off));   \
                    s03 = dacc(s03, _mm256_maddubs_epi16(x3, w0), c0);                                   \
                    s13 = dacc(s13, _mm256_maddubs_epi16(x3, w1), c1);                                   \
                }                                                                                        \
                if (!all_nn) {                                                                           \
                    s00 = _mm256_sub_epi32(s00, bias0); s01 = _mm256_sub_epi32(s01, bias0);              \
                    s02 = _mm256_sub_epi32(s02, bias0); s03 = _mm256_sub_epi32(s03, bias0);              \
                    s10 = _mm256_sub_epi32(s10, bias1); s11 = _mm256_sub_epi32(s11, bias1);              \
                    s12 = _mm256_sub_epi32(s12, bias1); s13 = _mm256_sub_epi32(s13, bias1);              \
                }                                                                                        \
                const float dy0 = y[t0][sb].d, dy1 = y[t1][sb].d, dy2 = y[t2][sb].d, dy3 = y[t3][sb].d;  \
                acc0[t0] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy0), _mm256_cvtepi32_ps(s00), acc0[t0]); \
                acc0[t1] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy1), _mm256_cvtepi32_ps(s01), acc0[t1]); \
                acc0[t2] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy2), _mm256_cvtepi32_ps(s02), acc0[t2]); \
                acc0[t3] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy3), _mm256_cvtepi32_ps(s03), acc0[t3]); \
                acc1[t0] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy0), _mm256_cvtepi32_ps(s10), acc1[t0]); \
                acc1[t1] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy1), _mm256_cvtepi32_ps(s11), acc1[t1]); \
                acc1[t2] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy2), _mm256_cvtepi32_ps(s12), acc1[t2]); \
                acc1[t3] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy3), _mm256_cvtepi32_ps(s13), acc1[t3]); \
            }                                                                                            \
            for (; ai + 2 <= n_act; ai += 2) {                                                           \
                const int t0 = nz_idx[ai], t1 = nz_idx[ai + 1];                                          \
                const uint8_t * q0 = all_nn ? reinterpret_cast<const uint8_t *>(y[t0][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t0] + (size_t) sb * 256u) : ux_sb[ai]); \
                const uint8_t * q1 = all_nn ? reinterpret_cast<const uint8_t *>(y[t1][sb].qs)            \
                                            : (cached_ux ? (ux_cache[t1] + (size_t) sb * 256u) : ux_sb[ai + 1]); \
                __m256i s00 = _mm256_setzero_si256(), s01 = _mm256_setzero_si256();                      \
                __m256i s10 = _mm256_setzero_si256(), s11 = _mm256_setzero_si256();                      \
                for (int ch = 0; ch < 8; ++ch) {                                                         \
                    const __m256i w0 = sw0[ch], c0 = bd32(&sc0[kPos[ch]]);                               \
                    const __m256i w1 = sw1[ch], c1 = bd32(&sc1[kPos[ch]]);                               \
                    const int off = 32 * ch;                                                             \
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q0 + off));   \
                    s00 = dacc(s00, _mm256_maddubs_epi16(x0, w0), c0);                                   \
                    s10 = dacc(s10, _mm256_maddubs_epi16(x0, w1), c1);                                   \
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q1 + off));   \
                    s01 = dacc(s01, _mm256_maddubs_epi16(x1, w0), c0);                                   \
                    s11 = dacc(s11, _mm256_maddubs_epi16(x1, w1), c1);                                   \
                }                                                                                        \
                if (!all_nn) {                                                                           \
                    s00 = _mm256_sub_epi32(s00, bias0); s01 = _mm256_sub_epi32(s01, bias0);              \
                    s10 = _mm256_sub_epi32(s10, bias1); s11 = _mm256_sub_epi32(s11, bias1);              \
                }                                                                                        \
                const float dy0 = y[t0][sb].d, dy1 = y[t1][sb].d;                                        \
                acc0[t0] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy0), _mm256_cvtepi32_ps(s00), acc0[t0]); \
                acc0[t1] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy1), _mm256_cvtepi32_ps(s01), acc0[t1]); \
                acc1[t0] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy0), _mm256_cvtepi32_ps(s10), acc1[t0]); \
                acc1[t1] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy1), _mm256_cvtepi32_ps(s11), acc1[t1]); \
            }                                                                                            \
            for (; ai < n_act; ++ai) {                                                                   \
                const int t = nz_idx[ai];                                                                \
                const uint8_t * qt = all_nn ? reinterpret_cast<const uint8_t *>(y[t][sb].qs)             \
                                            : (cached_ux ? (ux_cache[t] + (size_t) sb * 256u) : ux_sb[ai]); \
                __m256i s0a = _mm256_setzero_si256(), s0b = _mm256_setzero_si256();                      \
                __m256i s1a = _mm256_setzero_si256(), s1b = _mm256_setzero_si256();                      \
                for (int ch = 0; ch < 8; ch += 2) {                                                      \
                    const __m256i xa = _mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch)); \
                    const __m256i xb = _mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch + 32)); \
                    s0a = dacc(s0a, _mm256_maddubs_epi16(xa, sw0[ch]),     bd32(&sc0[kPos[ch]]));        \
                    s0b = dacc(s0b, _mm256_maddubs_epi16(xb, sw0[ch + 1]), bd32(&sc0[kPos[ch + 1]]));    \
                    s1a = dacc(s1a, _mm256_maddubs_epi16(xa, sw1[ch]),     bd32(&sc1[kPos[ch]]));        \
                    s1b = dacc(s1b, _mm256_maddubs_epi16(xb, sw1[ch + 1]), bd32(&sc1[kPos[ch + 1]]));    \
                }                                                                                        \
                __m256i s0 = _mm256_add_epi32(s0a, s0b), s1 = _mm256_add_epi32(s1a, s1b);                \
                if (!all_nn) { s0 = _mm256_sub_epi32(s0, bias0); s1 = _mm256_sub_epi32(s1, bias1); }     \
                const float dy = y[t][sb].d;                                                             \
                acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy), _mm256_cvtepi32_ps(s0), acc0[t]);     \
                acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * dy), _mm256_cvtepi32_ps(s1), acc1[t]);     \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < n_tok; ++t) {                                                                \
            ys[t][r - r0]     = 0.125f * hsum256(acc0[t]);                                               \
            ys[t][r - r0 + 1] = 0.125f * hsum256(acc1[t]);                                               \
        }                                                                                                \
    }                                                                                                    \
    for (; r < r1; ++r) {                                                                                \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        for (int t = 0; t < n_tok; ++t) { acc0[t] = _mm256_setzero_ps(); }                               \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            int n_act = 0;                                                                               \
            if constexpr (CheckNz) {                                                                     \
                for (int t = 0; t < n_tok; ++t) { if (y[t][sb].nz != 0) { nz_idx[n_act++] = t; } }       \
                if (n_act == 0) { continue; }                                                            \
            } else {                                                                                     \
                n_act = n_tok; for (int t = 0; t < n_tok; ++t) { nz_idx[t] = t; }                        \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 66u;                                                \
            const __m256i Tv = prep2(K, blk + 2, sc0);                                                   \
            __m256i bias0 = _mm256_setzero_si256();                                                      \
            for (int ch = 0; ch < 8; ++ch) {                                                             \
                const uint32_t a0 = le32(blk + 2 + 8 * ch);                                              \
                const __m256i sg = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(Tv, _mm256_load_si256(reinterpret_cast<const __m256i *>(T.ctrl2[ch]))), K.bitsel), K.k7f); \
                const __m256i w0 = _mm256_sign_epi8(tab4_64(iq2xxs_grid, a0 & 255u, (a0 >> 8) & 255u, (a0 >> 16) & 255u, a0 >> 24), sg); \
                sw0[ch] = w0;                                                                            \
                if (!all_nn) { bias0 = dacc(bias0, _mm256_maddubs_epi16(k80, w0), bd32(&sc0[kPos[ch]])); } \
            }                                                                                            \
            if (!all_nn && !cached_ux) {                                                                 \
                for (int ai = 0; ai < n_act; ++ai) {                                                     \
                    const int t = nz_idx[ai];                                                            \
                    const int8_t * src = y[t][sb].qs;                                                    \
                    for (int i = 0; i < 256; i += 32) {                                                  \
                        _mm256_store_si256(reinterpret_cast<__m256i *>(ux_sb[ai] + i),                   \
                                           _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(src + i)), k80)); \
                    }                                                                                    \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int ai = 0; ai < n_act; ++ai) {                                                         \
                const int t = nz_idx[ai];                                                                \
                const uint8_t * qt = all_nn ? reinterpret_cast<const uint8_t *>(y[t][sb].qs)             \
                                            : (cached_ux ? (ux_cache[t] + (size_t) sb * 256u) : ux_sb[ai]); \
                __m256i sa = _mm256_setzero_si256(), sb_v = _mm256_setzero_si256();                      \
                for (int ch = 0; ch < 8; ch += 2) {                                                      \
                    sa   = dacc(sa,   _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch)),      sw0[ch]),     bd32(&sc0[kPos[ch]])); \
                    sb_v = dacc(sb_v, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qt + 32 * ch + 32)), sw0[ch + 1]), bd32(&sc0[kPos[ch + 1]])); \
                }                                                                                        \
                __m256i s0 = _mm256_add_epi32(sa, sb_v);                                                 \
                if (!all_nn) { s0 = _mm256_sub_epi32(s0, bias0); }                                       \
                acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(s0), acc0[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < n_tok; ++t) { ys[t][r - r0] = 0.125f * hsum256(acc0[t]); }                   \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
/* ---- IQ4_XS (B=136, K=1.0f): vpshufb LUT + vpabsb + dacc ---- */                                      \
template <int NT, bool CheckNz>                                                                          \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void rows_iq4xs(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys,       \
                int r0, int r1) {                                                                        \
    const __m256i lut = _mm256_broadcastsi128_si256(ld128(kvalues_iq4nl));                               \
    const __m256i k0f = _mm256_set1_epi8(0x0F);                                                          \
    const __m256i sh4 = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);                                       \
    alignas(32) int32_t scs[8];                                                                          \
    for (int r = r0; r < r1; ++r) {                                                                      \
        const uint8_t * rp = w + (size_t) r * rb;                                                        \
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }                 \
        for (int sb = 0; sb < nb; ++sb) {                                                                \
            if constexpr (CheckNz) {                                                                     \
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }                        \
                if (!any) { continue; }                                                                  \
            }                                                                                            \
            const uint8_t * blk = rp + (size_t) sb * 136u;                                               \
            const uint16_t sh = le16(blk + 2);                                                           \
            const uint32_t sl = le32(blk + 4);                                                           \
            for (int c = 0; c < 8; ++c) {                                                                \
                const uint32_t u = (uint16_t) (int16_t) ((int) (((sl >> (4 * c)) & 15u) | (((unsigned) sh >> (2 * c)) & 3u) << 4) - 32); \
                scs[c] = (int32_t) (u | (u << 16));                                                      \
            }                                                                                            \
            __m256i sumi[2 * NT]; for (int t = 0; t < 2 * NT; ++t) { sumi[t] = _mm256_setzero_si256(); } \
            for (int c = 0; c < 8; ++c) {                                                                \
                const __m256i x = _mm256_broadcastsi128_si256(ld128(blk + 8 + 16 * c));                  \
                const __m256i v = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srlv_epi32(x, sh4), k0f)); \
                const __m256i a = _mm256_abs_epi8(v);                                                    \
                const __m256i cv = bd32(&scs[c]);                                                        \
                for (int t = 0; t < NT; ++t) {                                                           \
                    const __m256i qx = _mm256_load_si256(reinterpret_cast<const __m256i *>(y[t][sb].qs + 32 * c)); \
                    sumi[2 * t + (c & 1)] = dacc(sumi[2 * t + (c & 1)], _mm256_maddubs_epi16(a, _mm256_sign_epi8(qx, v)), cv); \
                }                                                                                        \
            }                                                                                            \
            const float dx = f16_hw(le16(blk));                                                          \
            for (int t = 0; t < NT; ++t) {                                                               \
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi[2 * t], sumi[2 * t + 1])), accf[t]); \
            }                                                                                            \
        }                                                                                                \
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = hsum256(accf[t]); }                               \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
template <bool UseGather>                                                                                \
NC_IQ_TARGET(ATTR_STR)                                                                                   \
void dispatch_q8k(uint32_t type, const uint8_t * w, size_t rb, int k, int r0, int r1,                    \
                  const uint8_t * const * acts, int c, float * const * ys, bool check_nz) {              \
    const int nb = k >> 8;                                                                               \
    if (c >= 2 && (type == T_IQ2_XXS || type == T_IQ2_S)) {                                              \
        for (int off = 0; off < c; off += 32) {                                                          \
            const int cn = std::min(32, c - off);                                                        \
            const IqQ8K * ypm[32];                                                                       \
            for (int i = 0; i < cn; ++i) { ypm[i] = reinterpret_cast<const IqQ8K *>(acts[off + i]); }    \
            if (cn >= 2) {                                                                               \
                if (type == T_IQ2_XXS) {                                                                 \
                    if (check_nz) { rows_iq2xxs_many<true,  UseGather>(w, rb, nb, ypm, ys + off, cn, r0, r1); } \
                    else          { rows_iq2xxs_many<false, UseGather>(w, rb, nb, ypm, ys + off, cn, r0, r1); } \
                } else {                                                                                 \
                    if (check_nz) { rows_iq2s_many<true,  UseGather>(w, rb, nb, ypm, ys + off, cn, r0, r1); } \
                    else          { rows_iq2s_many<false, UseGather>(w, rb, nb, ypm, ys + off, cn, r0, r1); } \
                }                                                                                        \
            } else {                                                                                     \
                dispatch_q8k<UseGather>(type, w, rb, k, r0, r1, acts + off, cn, ys + off, check_nz);     \
            }                                                                                            \
        }                                                                                                \
        return;                                                                                          \
    }                                                                                                    \
    if (c > 4) {                                                                                         \
        for (int off = 0; off < c; off += 4) {                                                           \
            dispatch_q8k<UseGather>(type, w, rb, k, r0, r1, acts + off, std::min(4, c - off), ys + off, check_nz); \
        }                                                                                                \
        return;                                                                                          \
    }                                                                                                    \
    const IqQ8K * yp[4];                                                                                 \
    for (int i = 0; i < c; ++i) { yp[i] = reinterpret_cast<const IqQ8K *>(acts[i]); }                    \
    auto go = [&](auto fn_nz, auto fn_all) {                                                             \
        if (check_nz) { fn_nz(); } else { fn_all(); }                                                    \
    };                                                                                                   \
    switch (type) {                                                                                      \
        case T_IQ3_S:                                                                                    \
            go([&]{ switch (c) {                                                                         \
                case 1: rows_iq3s<1, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 2: rows_iq3s<2, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 3: rows_iq3s<3, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                default:rows_iq3s<4, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break; } },           \
               [&]{ switch (c) {                                                                         \
                case 1: rows_iq3s<1, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 2: rows_iq3s<2, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 3: rows_iq3s<3, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                default:rows_iq3s<4, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break; } });          \
            break;                                                                                       \
        case T_IQ3_XXS:                                                                                  \
            go([&]{ switch (c) {                                                                         \
                case 1: rows_iq3xxs<1, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 2: rows_iq3xxs<2, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 3: rows_iq3xxs<3, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                default:rows_iq3xxs<4, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break; } },         \
               [&]{ switch (c) {                                                                         \
                case 1: rows_iq3xxs<1, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 2: rows_iq3xxs<2, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 3: rows_iq3xxs<3, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                default:rows_iq3xxs<4, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break; } });        \
            break;                                                                                       \
        case T_IQ2_S:                                                                                    \
            go([&]{ switch (c) {                                                                         \
                case 1: rows_iq2s<1, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 2: rows_iq2s<2, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 3: rows_iq2s<3, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                default:rows_iq2s<4, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break; } },           \
               [&]{ switch (c) {                                                                         \
                case 1: rows_iq2s<1, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 2: rows_iq2s<2, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                case 3: rows_iq2s<3, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;                \
                default:rows_iq2s<4, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break; } });          \
            break;                                                                                       \
        case T_IQ2_XS:                                                                                   \
            go([&]{ switch (c) {                                                                         \
                case 1: rows_iq2xs<1, true >(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 2: rows_iq2xs<2, true >(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 3: rows_iq2xs<3, true >(w, rb, nb, yp, ys, r0, r1); break;                          \
                default:rows_iq2xs<4, true >(w, rb, nb, yp, ys, r0, r1); break; } },                     \
               [&]{ switch (c) {                                                                         \
                case 1: rows_iq2xs<1, false>(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 2: rows_iq2xs<2, false>(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 3: rows_iq2xs<3, false>(w, rb, nb, yp, ys, r0, r1); break;                          \
                default:rows_iq2xs<4, false>(w, rb, nb, yp, ys, r0, r1); break; } });                    \
            break;                                                                                       \
        case T_IQ2_XXS:                                                                                  \
            go([&]{ switch (c) {                                                                         \
                case 1: rows_iq2xxs<1, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 2: rows_iq2xxs<2, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 3: rows_iq2xxs<3, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                default:rows_iq2xxs<4, true,  UseGather>(w, rb, nb, yp, ys, r0, r1); break; } },         \
               [&]{ switch (c) {                                                                         \
                case 1: rows_iq2xxs<1, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 2: rows_iq2xxs<2, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                case 3: rows_iq2xxs<3, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break;              \
                default:rows_iq2xxs<4, false, UseGather>(w, rb, nb, yp, ys, r0, r1); break; } });        \
            break;                                                                                       \
        case T_IQ4_XS:                                                                                   \
            go([&]{ switch (c) {                                                                         \
                case 1: rows_iq4xs<1, true >(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 2: rows_iq4xs<2, true >(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 3: rows_iq4xs<3, true >(w, rb, nb, yp, ys, r0, r1); break;                          \
                default:rows_iq4xs<4, true >(w, rb, nb, yp, ys, r0, r1); break; } },                     \
               [&]{ switch (c) {                                                                         \
                case 1: rows_iq4xs<1, false>(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 2: rows_iq4xs<2, false>(w, rb, nb, yp, ys, r0, r1); break;                          \
                case 3: rows_iq4xs<3, false>(w, rb, nb, yp, ys, r0, r1); break;                          \
                default:rows_iq4xs<4, false>(w, rb, nb, yp, ys, r0, r1); break; } });                    \
            break;                                                                                       \
        default:                                                                                         \
            rows_q8k_scalar(type, w, rb, k, r0, r1, acts, c, ys, check_nz);                              \
            break;                                                                                       \
    }                                                                                                    \
}                                                                                                        \
                                                                                                         \
}  /* namespace NS_NAME */

DEFINE_AVX2_Q8K_TIER(base, "avx2,fma,f16c", false)

#if defined(NC_IQ_AVXVNNI)
DEFINE_AVX2_Q8K_TIER(vnni, "avx2,fma,f16c,avxvnni", true)
#endif

#undef DEFINE_AVX2_Q8K_TIER

}  // namespace avx2

#if defined(NC_IQ_HAS_AVX512)
// ============================================================================
// AVX-512 BW + VL + DQ + VBMI + BITALG + VNNI (AMD Zen 5 & Intel Ice Lake+)
// ============================================================================
namespace avx512z {

#define NC_Z512_ATTR NC_IQ_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bitalg,avx512vnni,avx2,fma,f16c")

NC_Z512_ATTR NC_IQ_FI __m256i fold512(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}
NC_Z512_ATTR NC_IQ_FI float f16_hw(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
NC_Z512_ATTR NC_IQ_FI float hsum256(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
NC_Z512_ATTR NC_IQ_FI __m256i tab4_64(const uint64_t * t, unsigned i0, unsigned i1, unsigned i2, unsigned i3) {
    const __m128i lo = _mm_set_epi64x((long long) t[i1], (long long) t[i0]);
    const __m128i hi = _mm_set_epi64x((long long) t[i3], (long long) t[i2]);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// ---- IQ3_S: 8 vpermi2b look up all 64 indices in registers (0 gathers!) + vpdpwssd ----
NC_Z512_ATTR NC_IQ_FI __m512i lookup_b512(const __m512i T[8], __m512i qs, __mmask64 m7, __mmask64 m8) {
    const __m512i p0 = _mm512_permutex2var_epi8(T[0], qs, T[1]);
    const __m512i p1 = _mm512_permutex2var_epi8(T[2], qs, T[3]);
    const __m512i p2 = _mm512_permutex2var_epi8(T[4], qs, T[5]);
    const __m512i p3 = _mm512_permutex2var_epi8(T[6], qs, T[7]);
    return _mm512_mask_blend_epi8(m8, _mm512_mask_blend_epi8(m7, p0, p1), _mm512_mask_blend_epi8(m7, p2, p3));
}

template <int NT, bool CheckNz>
NC_Z512_ATTR
void rows_iq3s_z(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, int r0, int r1) {
    const IqTabs & T = iq_tabs();
    __m512i TA[8], TB[8];
    for (int j = 0; j < 8; ++j) {
        TA[j] = _mm512_load_si512(T.nib3s_a + 64 * j);
        TB[j] = _mm512_load_si512(T.nib3s_b + 64 * j);
    }
    const __m512i pat[4] = {
        _mm512_load_si512(T.pat3s[0]), _mm512_load_si512(T.pat3s[1]),
        _mm512_load_si512(T.pat3s[2]), _mm512_load_si512(T.pat3s[3]),
    };
    const __m512i m00ff = _mm512_set1_epi16(0x00FF);
    const __m512i k0f   = _mm512_set1_epi8(0x0F);
    const __m512i zero  = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }
        for (int sb = 0; sb < nb; ++sb) {
            if constexpr (CheckNz) {
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }
                if (!any) { continue; }
            }
            const uint8_t * blk = rp + (size_t) sb * 110u;
            _mm_prefetch(reinterpret_cast<const char *>(blk + 440), _MM_HINT_T0);
            const __m512i qs   = _mm512_loadu_si512(blk + 2);
            const __mmask64 m7 = _mm512_movepi8_mask(qs);
            const __mmask64 m8 = _cvtu64_mask64(le64(blk + 66));
            const __m512i va   = lookup_b512(TA, qs, m7, m8);
            const __m512i vb   = lookup_b512(TB, qs, m7, m8);
            const uint8_t * signs  = blk + 74;
            const uint8_t * scales = blk + 106;
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_si512(); }
            for (int p = 0; p < 4; ++p) {
                const __m512i packed = _mm512_permutex2var_epi8(va, pat[p], vb);
                const __m512i sh     = _mm512_srli_epi16(packed, 4);
                const __m512i g      = _mm512_and_si512(_mm512_ternarylogic_epi32(packed, sh, m00ff, 0xE4), k0f);
                const __mmask64 m    = _cvtu64_mask64(le64(signs + 8 * p));
                const int sc         = scales[p];
                const __m512i S      = _mm512_mask_loadu_epi16(
                    _mm512_load_si512(T.s512[sc & 15]), (__mmask32) 0xFFFF0000u, T.s512[sc >> 4]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_load_si512(y[t][sb].qs + 64 * p);
                    const __m512i d  = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(q8, m, zero, q8));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], d, S);
                }
            }
            const float dx = f16_hw(le16(blk));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = hsum256(accf[t]); }
    }
}

// ---- IQ3_XXS: 4 vpermi2w look up 32 indices in 8 ZMM registers (0 gathers!) + vpdpwssd ----
NC_Z512_ATTR NC_IQ_FI __m512i lookup4_w(const __m512i T[8], __m512i idx) {
    const __m512i r0 = _mm512_permutex2var_epi16(T[0], idx, T[1]);
    const __m512i r1 = _mm512_permutex2var_epi16(T[2], idx, T[3]);
    const __m512i r2 = _mm512_permutex2var_epi16(T[4], idx, T[5]);
    const __m512i r3 = _mm512_permutex2var_epi16(T[6], idx, T[7]);
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
    const __mmask32 m7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
    return _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r0, r1), _mm512_mask_blend_epi16(m6, r2, r3));
}

template <int NT, bool CheckNz>
NC_Z512_ATTR
void rows_iq3xxs_z(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, int r0, int r1) {
    const IqTabs & T = iq_tabs();
    __m512i TC[8];
    for (int j = 0; j < 8; ++j) { TC[j] = _mm512_load_si512(T.code3x + 32 * j); }
    const __m512i lut   = _mm512_set4_epi32(0, 0, 0x3E342C24, 0x1C140C04);
    const __m512i ctl   = _mm512_set1_epi64(0x2926232009060300LL);
    const __m512i seven = _mm512_set1_epi8(7);
    const __m512i fld   = _mm512_load_si512(T.fld3x);
    const __m512i ctlb  = _mm512_load_si512(T.bit512);
    const __m512i ks0   = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i ks1   = _mm512_loadu_si512(ksigns_iq2xs + 64);
    const __m512i one   = _mm512_set1_epi64(1);
    const __m512i zero  = _mm512_setzero_si512();
    const __m512i pidx0 = _mm512_load_si512(T.pidx3x[0]);
    const __m512i pidx1 = _mm512_load_si512(T.pidx3x[1]);
    const __mmask64 mw  = 0x5555555555555555ULL;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }
        for (int sb = 0; sb < nb; ++sb) {
            if constexpr (CheckNz) {
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }
                if (!any) { continue; }
            }
            const uint8_t * blk = rp + (size_t) sb * 98u;
            _mm_prefetch(reinterpret_cast<const char *>(blk + 392), _MM_HINT_T0);
            const __m512i q  = _mm512_loadu_si512(blk + 2);
            const __m512i c0 = lookup4_w(TC, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(q)));
            const __m512i c1 = lookup4_w(TC, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(q, 1)));
            const __m512i R  = _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 66)));
            const __m512i S  = _mm512_permutex2var_epi8(ks0, _mm512_multishift_epi64_epi8(fld, R), ks1);
            const __m512i SC = _mm512_or_si512(_mm512_srli_epi64(R, 27), one);
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_si512(); }
            for (int p = 0; p < 4; ++p) {
                const __m512i rep = _mm512_permutexvar_epi16((p & 1) ? pidx1 : pidx0, (p >> 1) ? c1 : c0);
                const __m512i g   = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, rep), seven));
                const __m512i Sp  = _mm512_permutexvar_epi64(
                    _mm512_set_epi64(2 * p + 1, 2 * p + 1, 2 * p + 1, 2 * p + 1, 2 * p, 2 * p, 2 * p, 2 * p), S);
                const __mmask64 neg = _mm512_bitshuffle_epi64_mask(Sp, ctlb);
                const __m512i cv    = _mm512_maskz_permutexvar_epi8(mw, _mm512_load_si512(T.sc512[p]), SC);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_load_si512(y[t][sb].qs + 64 * p);
                    const __m512i d  = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(q8, neg, zero, q8));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], d, cv);
                }
            }
            const float dx = f16_hw(le16(blk));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.25f * hsum256(accf[t]); }
    }
}

// ---- IQ2_S (B=82, K=0.125f): 64-elem VNNI ----
template <int NT, bool CheckNz>
NC_Z512_ATTR
void rows_iq2s_z(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, int r0, int r1) {
    const IqTabs & T = iq_tabs();
    const __m512i qhb  = _mm512_load_si512(T.qhb2s);
    const __m512i qhs  = _mm512_load_si512(T.qhs2s);
    const __m512i zero = _mm512_setzero_si512();
    const __m128i k0f  = _mm_set1_epi8(0x0F), one8 = _mm_set1_epi8(1);
    alignas(64) uint16_t ix[32];
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t) r * rb;
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }
        for (int sb = 0; sb < nb; ++sb) {
            if constexpr (CheckNz) {
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }
                if (!any) { continue; }
            }
            const uint8_t * blk = rp + (size_t) sb * 82u;
            _mm_prefetch(reinterpret_cast<const char *>(blk + 328), _MM_HINT_T0);
            const __m512i qs16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 2)));
            const __m512i qh   = _mm512_castsi128_si512(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(blk + 66)));
            const __m512i hw   = _mm512_maskz_permutexvar_epi8(0xAAAAAAAAAAAAAAAAULL, qhb, qh);
            const __m512i hi   = _mm512_and_si512(_mm512_srlv_epi16(hw, qhs), _mm512_set1_epi16(0x300));
            _mm512_store_si512(ix, _mm512_or_si512(qs16, hi));
            const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(blk + 74));
            __m128i lh = _mm_unpacklo_epi8(_mm_and_si128(s8, k0f), _mm_and_si128(_mm_srli_epi16(s8, 4), k0f));
            lh = _mm_or_si128(_mm_add_epi8(lh, lh), one8);
            const __m512i Z = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(lh));
            __m512i acc[NT]; for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_si512(); }
            for (int p = 0; p < 4; ++p) {
                const uint16_t * xi = ix + 8 * p;
                const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(tab4_64(iq2s_grid, xi[0], xi[1], xi[2], xi[3])),
                                                     tab4_64(iq2s_grid, xi[4], xi[5], xi[6], xi[7]), 1);
                const __mmask64 neg = _cvtu64_mask64(le64(blk + 34 + 8 * p));
                const __m512i cv    = _mm512_permutexvar_epi16(_mm512_load_si512(T.swi2s[p]), Z);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_load_si512(y[t][sb].qs + 64 * p);
                    const __m512i d  = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(q8, neg, zero, q8));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], d, cv);
                }
            }
            const float dx = f16_hw(le16(blk));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.125f * hsum256(accf[t]); }
    }
}

// ---- IQ2_XS (B=74, K=0.125f): 64-elem VNNI ----
template <int NT, bool CheckNz>
NC_Z512_ATTR
void rows_iq2xs_z(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, int r0, int r1) {
    const IqTabs & T = iq_tabs();
    const __m512i zero = _mm512_setzero_si512();
    const __m128i k0f  = _mm_set1_epi8(0x0F), one8 = _mm_set1_epi8(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t) r * rb;
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }
        for (int sb = 0; sb < nb; ++sb) {
            if constexpr (CheckNz) {
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }
                if (!any) { continue; }
            }
            const uint8_t * blk = rp + (size_t) sb * 74u;
            _mm_prefetch(reinterpret_cast<const char *>(blk + 296), _MM_HINT_T0);
            const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(blk + 66));
            __m128i lh = _mm_unpacklo_epi8(_mm_and_si128(s8, k0f), _mm_and_si128(_mm_srli_epi16(s8, 4), k0f));
            lh = _mm_or_si128(_mm_add_epi8(lh, lh), one8);
            const __m512i Z = _mm512_castsi256_si512(_mm256_cvtepu8_epi16(lh));
            __m512i acc[NT]; for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_si512(); }
            for (int p = 0; p < 4; ++p) {
                const uint8_t * vp = blk + 2 + 16 * p;
                uint16_t v[8];
                std::memcpy(v, vp, 16);
                const __m512i g = _mm512_inserti64x4(
                    _mm512_castsi256_si512(tab4_64(iq2xs_grid, v[0] & 511u, v[1] & 511u, v[2] & 511u, v[3] & 511u)),
                    tab4_64(iq2xs_grid, v[4] & 511u, v[5] & 511u, v[6] & 511u, v[7] & 511u), 1);
                uint64_t sm = 0;
                for (int k = 0; k < 8; ++k) { sm |= (uint64_t) ksigns_iq2xs[v[k] >> 9] << (8 * k); }
                const __mmask64 neg = _cvtu64_mask64(sm);
                const __m512i cv    = _mm512_permutexvar_epi16(_mm512_load_si512(T.swi2s[p]), Z);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_load_si512(y[t][sb].qs + 64 * p);
                    const __m512i d  = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(q8, neg, zero, q8));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], d, cv);
                }
            }
            const float dx = f16_hw(le16(blk));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.125f * hsum256(accf[t]); }
    }
}

// ---- IQ2_XXS (B=66, K=0.125f): 64-elem VNNI ----
template <int NT, bool CheckNz>
NC_Z512_ATTR
void rows_iq2xxs_z(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, int r0, int r1) {
    const IqTabs & T = iq_tabs();
    const __m512i fld  = _mm512_load_si512(T.fld2x);
    const __m512i ctlb = _mm512_load_si512(T.bit512);
    const __m512i ks0  = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i ks1  = _mm512_loadu_si512(ksigns_iq2xs + 64);
    const __m512i one  = _mm512_set1_epi64(1);
    const __m512i zero = _mm512_setzero_si512();
    const __mmask64 mw = 0x5555555555555555ULL;
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t) r * rb;
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }
        for (int sb = 0; sb < nb; ++sb) {
            if constexpr (CheckNz) {
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }
                if (!any) { continue; }
            }
            const uint8_t * blk = rp + (size_t) sb * 66u;
            _mm_prefetch(reinterpret_cast<const char *>(blk + 264), _MM_HINT_T0);
            const uint8_t * qs = blk + 2;
            const __m512i R  = _mm512_loadu_si512(qs);
            const __m512i S  = _mm512_permutex2var_epi8(ks0, _mm512_multishift_epi64_epi8(fld, R), ks1);
            const __m512i SC = _mm512_or_si512(_mm512_srli_epi64(R, 59), one);
            __m512i acc[NT]; for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_si512(); }
            for (int p = 0; p < 4; ++p) {
                const uint8_t * q = qs + 16 * p;
                const __m512i g = _mm512_inserti64x4(
                    _mm512_castsi256_si512(tab4_64(iq2xxs_grid, q[0], q[1], q[2], q[3])),
                    tab4_64(iq2xxs_grid, q[8], q[9], q[10], q[11]), 1);
                const __m512i Sp = _mm512_permutexvar_epi64(
                    _mm512_set_epi64(2 * p + 1, 2 * p + 1, 2 * p + 1, 2 * p + 1, 2 * p, 2 * p, 2 * p, 2 * p), S);
                const __mmask64 neg = _mm512_bitshuffle_epi64_mask(Sp, ctlb);
                const __m512i cv    = _mm512_maskz_permutexvar_epi8(mw, _mm512_load_si512(T.sc512[p]), SC);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_load_si512(y[t][sb].qs + 64 * p);
                    const __m512i d  = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(q8, neg, zero, q8));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], d, cv);
                }
            }
            const float dx = f16_hw(le16(blk));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = 0.125f * hsum256(accf[t]); }
    }
}

// ---- IQ4_XS (B=136, K=1.0f): 64-elem VNNI ----
template <int NT, bool CheckNz>
NC_Z512_ATTR
void rows_iq4xs_z(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, int r0, int r1) {
    const IqTabs & T = iq_tabs();
    const __m512i lut   = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kvalues_iq4nl)));
    const __m512i k0f   = _mm512_set1_epi8(0x0F);
    const __m512i zero  = _mm512_setzero_si512();
    const __m512i sh    = _mm512_set_epi32(4, 4, 4, 4, 0, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0);
    const __m512i lanes = _mm512_set_epi64(3, 2, 3, 2, 1, 0, 1, 0);
    alignas(32) int16_t scs[16];
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t) r * rb;
        __m256 accf[NT]; for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }
        for (int sb = 0; sb < nb; ++sb) {
            if constexpr (CheckNz) {
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }
                if (!any) { continue; }
            }
            const uint8_t * blk = rp + (size_t) sb * 136u;
            const uint16_t sh16 = le16(blk + 2);
            const uint32_t sl32 = le32(blk + 4);
            for (int c = 0; c < 8; ++c) {
                scs[c] = (int16_t) ((int) (((sl32 >> (4 * c)) & 15u) | (((unsigned) sh16 >> (2 * c)) & 3u) << 4) - 32);
            }
            const __m512i S = _mm512_castsi128_si512(_mm_load_si128(reinterpret_cast<const __m128i *>(scs)));
            __m512i acc[NT]; for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_si512(); }
            for (int p = 0; p < 4; ++p) {
                const __m512i raw = _mm512_permutexvar_epi64(lanes, _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 8 + 32 * p))));
                const __m512i v   = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srlv_epi32(raw, sh), k0f));
                const __m512i a   = _mm512_abs_epi8(v);
                const __mmask64 neg = _mm512_movepi8_mask(v);
                const __m512i cv  = _mm512_permutexvar_epi16(_mm512_load_si512(T.isi4x[p]), S);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_load_si512(y[t][sb].qs + 64 * p);
                    const __m512i d  = _mm512_maddubs_epi16(a, _mm512_mask_sub_epi8(q8, neg, zero, q8));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], d, cv);
                }
            }
            const float dx = f16_hw(le16(blk));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = hsum256(accf[t]); }
    }
}

NC_Z512_ATTR
void dispatch_q8k(uint32_t type, const uint8_t * w, size_t rb, int k, int r0, int r1,
                  const uint8_t * const * acts, int c, float * const * ys, bool check_nz) {
    const int nb = k >> 8;
    const IqQ8K * yp[8];
    for (int i = 0; i < c; ++i) { yp[i] = reinterpret_cast<const IqQ8K *>(acts[i]); }
    auto go = [&](auto fn_nz, auto fn_all) {
        if (check_nz) { fn_nz(); } else { fn_all(); }
    };
    switch (type) {
        case T_IQ3_S:
            go([&]{ switch (c) {
                case 1: rows_iq3s_z<1, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq3s_z<2, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq3s_z<3, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq3s_z<4, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq3s_z<5, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq3s_z<6, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq3s_z<7, true >(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq3s_z<8, true >(w, rb, nb, yp, ys, r0, r1); break; } },
               [&]{ switch (c) {
                case 1: rows_iq3s_z<1, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq3s_z<2, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq3s_z<3, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq3s_z<4, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq3s_z<5, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq3s_z<6, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq3s_z<7, false>(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq3s_z<8, false>(w, rb, nb, yp, ys, r0, r1); break; } });
            break;
        case T_IQ3_XXS:
            go([&]{ switch (c) {
                case 1: rows_iq3xxs_z<1, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq3xxs_z<2, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq3xxs_z<3, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq3xxs_z<4, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq3xxs_z<5, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq3xxs_z<6, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq3xxs_z<7, true >(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq3xxs_z<8, true >(w, rb, nb, yp, ys, r0, r1); break; } },
               [&]{ switch (c) {
                case 1: rows_iq3xxs_z<1, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq3xxs_z<2, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq3xxs_z<3, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq3xxs_z<4, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq3xxs_z<5, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq3xxs_z<6, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq3xxs_z<7, false>(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq3xxs_z<8, false>(w, rb, nb, yp, ys, r0, r1); break; } });
            break;
        case T_IQ2_S:
            go([&]{ switch (c) {
                case 1: rows_iq2s_z<1, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq2s_z<2, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq2s_z<3, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq2s_z<4, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq2s_z<5, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq2s_z<6, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq2s_z<7, true >(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq2s_z<8, true >(w, rb, nb, yp, ys, r0, r1); break; } },
               [&]{ switch (c) {
                case 1: rows_iq2s_z<1, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq2s_z<2, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq2s_z<3, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq2s_z<4, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq2s_z<5, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq2s_z<6, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq2s_z<7, false>(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq2s_z<8, false>(w, rb, nb, yp, ys, r0, r1); break; } });
            break;
        case T_IQ2_XS:
            go([&]{ switch (c) {
                case 1: rows_iq2xs_z<1, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq2xs_z<2, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq2xs_z<3, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq2xs_z<4, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq2xs_z<5, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq2xs_z<6, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq2xs_z<7, true >(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq2xs_z<8, true >(w, rb, nb, yp, ys, r0, r1); break; } },
               [&]{ switch (c) {
                case 1: rows_iq2xs_z<1, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq2xs_z<2, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq2xs_z<3, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq2xs_z<4, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq2xs_z<5, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq2xs_z<6, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq2xs_z<7, false>(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq2xs_z<8, false>(w, rb, nb, yp, ys, r0, r1); break; } });
            break;
        case T_IQ2_XXS:
            go([&]{ switch (c) {
                case 1: rows_iq2xxs_z<1, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq2xxs_z<2, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq2xxs_z<3, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq2xxs_z<4, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq2xxs_z<5, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq2xxs_z<6, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq2xxs_z<7, true >(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq2xxs_z<8, true >(w, rb, nb, yp, ys, r0, r1); break; } },
               [&]{ switch (c) {
                case 1: rows_iq2xxs_z<1, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq2xxs_z<2, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq2xxs_z<3, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq2xxs_z<4, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq2xxs_z<5, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq2xxs_z<6, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq2xxs_z<7, false>(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq2xxs_z<8, false>(w, rb, nb, yp, ys, r0, r1); break; } });
            break;
        case T_IQ4_XS:
            go([&]{ switch (c) {
                case 1: rows_iq4xs_z<1, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq4xs_z<2, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq4xs_z<3, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq4xs_z<4, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq4xs_z<5, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq4xs_z<6, true >(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq4xs_z<7, true >(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq4xs_z<8, true >(w, rb, nb, yp, ys, r0, r1); break; } },
               [&]{ switch (c) {
                case 1: rows_iq4xs_z<1, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 2: rows_iq4xs_z<2, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 3: rows_iq4xs_z<3, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 4: rows_iq4xs_z<4, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 5: rows_iq4xs_z<5, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 6: rows_iq4xs_z<6, false>(w, rb, nb, yp, ys, r0, r1); break;
                case 7: rows_iq4xs_z<7, false>(w, rb, nb, yp, ys, r0, r1); break;
                default:rows_iq4xs_z<8, false>(w, rb, nb, yp, ys, r0, r1); break; } });
            break;
        default:
            rows_q8k_scalar(type, w, rb, k, r0, r1, acts, c, ys, check_nz);
            break;
    }
}

#undef NC_Z512_ATTR
}  // namespace avx512z
#endif  // NC_IQ_HAS_AVX512

#if defined(NC_IQ_HAS_AVX512)
// ============================================================================
// AVX-512 BW + VL + DQ + VNNI without VBMI (Intel Skylake-SP / Cascade Lake): IQ3_S only, everything else -> AVX2.
// Grid lookup: the 512 IQ3_S grid entries (4 bytes, each <= 15) are kept as 16-bit words in 16 ZMM registers;
// 8 vpermi2w + 7 mask blends look up 32 9-bit indices. Integer sums are identical to the AVX2 kernel's and fold512
// reproduces its 8 int32 lanes, so the float accumulation (cvt, fmadd, hsum256) and the result are bit-identical.
// ============================================================================
namespace avx512bw {

#define NC_BW_ATTR NC_IQ_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")

NC_BW_ATTR NC_IQ_FI __m256i fold512(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}
NC_BW_ATTR NC_IQ_FI float f16_hw(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}
NC_BW_ATTR NC_IQ_FI float hsum256(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
// 32 9-bit indices (words, bits 0..7 used here) + bit 8 as a mask -> 32 packed grid words
NC_BW_ATTR NC_IQ_FI __m512i lookup_w32(const __m512i TW[16], __m512i idx, __mmask32 m8) {
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
    const __mmask32 m7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
    const __m512i a0 = _mm512_mask_blend_epi16(m6, _mm512_permutex2var_epi16(TW[0],  idx, TW[1]),
                                                   _mm512_permutex2var_epi16(TW[2],  idx, TW[3]));
    const __m512i a1 = _mm512_mask_blend_epi16(m6, _mm512_permutex2var_epi16(TW[4],  idx, TW[5]),
                                                   _mm512_permutex2var_epi16(TW[6],  idx, TW[7]));
    const __m512i a2 = _mm512_mask_blend_epi16(m6, _mm512_permutex2var_epi16(TW[8],  idx, TW[9]),
                                                   _mm512_permutex2var_epi16(TW[10], idx, TW[11]));
    const __m512i a3 = _mm512_mask_blend_epi16(m6, _mm512_permutex2var_epi16(TW[12], idx, TW[13]),
                                                   _mm512_permutex2var_epi16(TW[14], idx, TW[15]));
    return _mm512_mask_blend_epi16(m8, _mm512_mask_blend_epi16(m7, a0, a1), _mm512_mask_blend_epi16(m7, a2, a3));
}
// 16 packed words (b0 | b2<<4 | b1<<8 | b3<<12) -> 16 dwords with bytes b0, b1, b2, b3
NC_BW_ATTR NC_IQ_FI __m512i expand16(__m256i w16) {
    const __m512i d = _mm512_cvtepu16_epi32(w16);
    const __m512i k = _mm512_set1_epi32(0x0F0F);
    return _mm512_or_si512(_mm512_and_si512(d, k), _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(d, 4), k), 16));
}

template <int NT, bool CheckNz>
NC_BW_ATTR
void rows_iq3s_bw(const uint8_t * w, size_t rb, int nb, const IqQ8K * const * y, float * const * ys, int r0, int r1) {
    const IqTabs & T = iq_tabs();
    __m512i TW[16];
    for (int j = 0; j < 16; ++j) { TW[j] = _mm512_load_si512(T.w3s + 32 * j); }
    const __m512i zero = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t * rp = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) { accf[t] = _mm256_setzero_ps(); }
        for (int sb = 0; sb < nb; ++sb) {
            if constexpr (CheckNz) {
                int any = 0; for (int t = 0; t < NT; ++t) { any |= y[t][sb].nz; }
                if (!any) { continue; }
            }
            const uint8_t * blk = rp + (size_t) sb * 110u;
            _mm_prefetch(reinterpret_cast<const char *>(blk + 440), _MM_HINT_T0);
            __m512i gp[4];
            for (int G = 0; G < 2; ++G) {
                const __m512i idx = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 2 + 32 * G)));
                const __m512i wv  = lookup_w32(TW, idx, (__mmask32) le32(blk + 66 + 4 * G));
                gp[2 * G]     = expand16(_mm512_castsi512_si256(wv));
                gp[2 * G + 1] = expand16(_mm512_extracti64x4_epi64(wv, 1));
            }
            const uint8_t * signs  = blk + 74;
            const uint8_t * scales = blk + 106;
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) { acc[t] = _mm512_setzero_si512(); }
            for (int p = 0; p < 4; ++p) {
                const __mmask64 m = _cvtu64_mask64(le64(signs + 8 * p));
                const int sc      = scales[p];
                const __m512i S   = _mm512_mask_loadu_epi16(
                    _mm512_load_si512(T.s512[sc & 15]), (__mmask32) 0xFFFF0000u, T.s512[sc >> 4]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_load_si512(y[t][sb].qs + 64 * p);
                    const __m512i d  = _mm512_maddubs_epi16(gp[p], _mm512_mask_sub_epi8(q8, m, zero, q8));
                    acc[t] = _mm512_dpwssd_epi32(acc[t], d, S);
                }
            }
            const float dx = f16_hw(le16(blk));
            for (int t = 0; t < NT; ++t) {
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][sb].d), _mm256_cvtepi32_ps(fold512(acc[t])), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) { ys[t][r - r0] = hsum256(accf[t]); }
    }
}

NC_BW_ATTR
void dispatch_q8k(uint32_t type, const uint8_t * w, size_t rb, int k, int r0, int r1,
                  const uint8_t * const * acts, int c, float * const * ys, bool check_nz) {
    if (type != T_IQ3_S) {
        avx2::base::dispatch_q8k<false>(type, w, rb, k, r0, r1, acts, c, ys, check_nz);
        return;
    }
    const int nb = k >> 8;
    const IqQ8K * yp[4];
    for (int i = 0; i < c; ++i) { yp[i] = reinterpret_cast<const IqQ8K *>(acts[i]); }
    if (check_nz) {
        switch (c) {
            case 1: rows_iq3s_bw<1, true>(w, rb, nb, yp, ys, r0, r1); break;
            case 2: rows_iq3s_bw<2, true>(w, rb, nb, yp, ys, r0, r1); break;
            case 3: rows_iq3s_bw<3, true>(w, rb, nb, yp, ys, r0, r1); break;
            default: rows_iq3s_bw<4, true>(w, rb, nb, yp, ys, r0, r1); break;
        }
    } else {
        switch (c) {
            case 1: rows_iq3s_bw<1, false>(w, rb, nb, yp, ys, r0, r1); break;
            case 2: rows_iq3s_bw<2, false>(w, rb, nb, yp, ys, r0, r1); break;
            case 3: rows_iq3s_bw<3, false>(w, rb, nb, yp, ys, r0, r1); break;
            default: rows_iq3s_bw<4, false>(w, rb, nb, yp, ys, r0, r1); break;
        }
    }
}

#undef NC_BW_ATTR
}  // namespace avx512bw
#endif  // NC_IQ_HAS_AVX512

// ============================================================================
// Runtime CPUID feature detection
// ============================================================================
struct IqCpuFeatures {
    bool avx2         = false;
    bool avxvnni      = false;
    bool avx512_z     = false;  // F + BW + VL + DQ + VBMI + BITALG + VNNI
    bool avx512_bw    = false;  // F + BW + VL + DQ + VNNI (no VBMI needed)
};

inline void cpuid_ex(int leaf, int sub, uint32_t out[4]) {
#if defined(_MSC_VER)
    int r[4] = {0, 0, 0, 0};
    __cpuidex(r, leaf, sub);
    for (int i = 0; i < 4; ++i) { out[i] = (uint32_t) r[i]; }
#else
    __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#endif
}

inline uint64_t xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t) edx << 32) | eax;
#endif
}

IqCpuFeatures detect_iq_cpu() {
    IqCpuFeatures c;
    uint32_t r[4] = {0, 0, 0, 0};
    cpuid_ex(0, 0, r);
    const uint32_t max_leaf = r[0];
    if (max_leaf < 7) { return c; }
    cpuid_ex(1, 0, r);
    const bool osxsave = ((r[2] >> 27) & 1u) != 0u;
    const bool avx     = ((r[2] >> 28) & 1u) != 0u;
    const bool fma     = ((r[2] >> 12) & 1u) != 0u;
    const bool f16c    = ((r[2] >> 29) & 1u) != 0u;
    if (!osxsave || !avx) { return c; }
    const uint64_t xcr0 = xgetbv0();
    const bool ymm_ok = (xcr0 & 0x06u) == 0x06u;
    const bool zmm_ok = (xcr0 & 0xE6u) == 0xE6u;
    if (!ymm_ok) { return c; }

    cpuid_ex(7, 0, r);
    const uint32_t max_sub = r[0];
    const uint32_t ebx7 = r[1], ecx7 = r[2];
    c.avx2 = fma && f16c && (((ebx7 >> 5) & 1u) != 0u);
    if (c.avx2 && max_sub >= 1) {
        uint32_t r71[4] = {0, 0, 0, 0};
        cpuid_ex(7, 1, r71);
        c.avxvnni = (((r71[0] >> 4) & 1u) != 0u);
    }
    if (c.avx2 && zmm_ok) {
        const bool f512   = ((ebx7 >> 16) & 1u) != 0u;
        const bool dq512  = ((ebx7 >> 17) & 1u) != 0u;
        const bool bw512  = ((ebx7 >> 30) & 1u) != 0u;
        const bool vl512  = ((ebx7 >> 31) & 1u) != 0u;
        const bool vbmi   = ((ecx7 >> 1)  & 1u) != 0u;
        const bool vnni   = ((ecx7 >> 11) & 1u) != 0u;
        const bool bitalg = ((ecx7 >> 12) & 1u) != 0u;
        c.avx512_z = f512 && dq512 && bw512 && vl512 && vbmi && vnni && bitalg;
        c.avx512_bw = f512 && dq512 && bw512 && vl512 && vnni;
    }
    return c;
}
#endif  // NC_IQ_X86

// ============================================================================
// Runtime dispatch table + startup auto-benchmark (<2 ms)
// ============================================================================
using QuantQ8KFn = void (*)(const float *, int, int, uint8_t *);
using QuantQ80Fn = void (*)(const float *, int, int, uint8_t *, int);
using RowsFn     = void (*)(uint32_t, const uint8_t *, size_t, int, int, int,
                            const uint8_t * const *, int, float * const *, bool);
using ActFn      = void (*)(float *, int);
using AxpyFn     = void (*)(float *, const float *, float, int);

struct IqCpuOps {
    const char * name;
    QuantQ8KFn   quant_q8k;
    QuantQ80Fn   quant_q80;
    RowsFn       rows_q8k;
    RowsFn       rows_q80;
    ActFn        act_relu2;
    AxpyFn       axpy;
    int          max_tok_batch;
    int          max_tok_batch_iq2;
};

IqCpuOps make_scalar_ops() {
    return {"scalar", quant_q8k_scalar, quant_q80_scalar, rows_q8k_scalar, rows_q80_scalar,
            clamped_relu2_vec_scalar, f32_axpy_scalar, 4, 4};
}

double bench_q8k_ops(const IqCpuOps & ops) {
    constexpr int K = 768, N = 256, NB = K / 256;
    alignas(64) uint8_t W[N * NB * 110];
    for (size_t i = 0; i < sizeof(W); ++i) { W[i] = (uint8_t) ((i * 73u + 19u) & 255u); }
    for (int r = 0; r < N; ++r) {
        for (int sb = 0; sb < NB; ++sb) {
            W[(r * NB + sb) * 110 + 0] = 0x00;
            W[(r * NB + sb) * 110 + 1] = 0x3C;  // 1.0 in fp16
        }
    }
    alignas(64) float x[K];
    for (int i = 0; i < K; ++i) { x[i] = (float) ((i % 17) - 8) * 0.1f; }
    alignas(64) IqQ8K xq[NB];
    ops.quant_q8k(x, 0, NB, reinterpret_cast<uint8_t *>(xq));
    alignas(64) float y[N];
    const uint8_t * ap[1] = {reinterpret_cast<const uint8_t *>(xq)};
    float * yp[1] = {y};
    // Warmup + best-of-3 to reject single-core OS scheduling jitter
    ops.rows_q8k(T_IQ3_S, W, (size_t) NB * 110u, K, 0, N, ap, 1, yp, false);
    double best_us = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 16; ++it) {
            ops.rows_q8k(T_IQ3_S, W, (size_t) NB * 110u, K, 0, N, ap, 1, yp, false);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (us < best_us) { best_us = us; }
    }
    volatile float sink = y[0];
    (void) sink;
    return best_us;
}

IqCpuOps resolve_iq_ops() {
    (void) iq_tabs();
    const char * env = std::getenv("MAYA_NC_IQ_CPU_TIER");
    const bool force_scalar = env && std::strcmp(env, "scalar") == 0;
    if (force_scalar) { return make_scalar_ops(); }

#if defined(NC_IQ_X86)
    const IqCpuFeatures f = detect_iq_cpu();
    if (!f.avx2) { return make_scalar_ops(); }

    const IqCpuOps ops_avx2_blend = {
        "AVX2+FMA", avx2::quant_q8k, avx2::quant_q80,
        avx2::base::dispatch_q8k<false>, rows_q80_scalar,
        avx2::clamped_relu2_vec, avx2::f32_axpy, 4, 32,
    };
    const IqCpuOps ops_avx2_gather = {
        "AVX2+FMA+gather", avx2::quant_q8k, avx2::quant_q80,
        avx2::base::dispatch_q8k<true>, rows_q80_scalar,
        avx2::clamped_relu2_vec, avx2::f32_axpy, 4, 32,
    };
#if defined(NC_IQ_AVXVNNI)
    const IqCpuOps ops_vnni_blend = {
        "AVX-VNNI", avx2::quant_q8k, avx2::quant_q80,
        avx2::vnni::dispatch_q8k<false>, rows_q80_scalar,
        avx2::clamped_relu2_vec, avx2::f32_axpy, 4, 32,
    };
    const IqCpuOps ops_vnni_gather = {
        "AVX-VNNI+gather", avx2::quant_q8k, avx2::quant_q80,
        avx2::vnni::dispatch_q8k<true>, rows_q80_scalar,
        avx2::clamped_relu2_vec, avx2::f32_axpy, 4, 32,
    };
#endif
#if defined(NC_IQ_HAS_AVX512)
    const IqCpuOps ops_z512 = {
        "AVX-512-VBMI+VNNI", avx2::quant_q8k, avx2::quant_q80,
        avx512z::dispatch_q8k, rows_q80_scalar,
        avx2::clamped_relu2_vec, avx2::f32_axpy, 8, 8,
    };
    const IqCpuOps ops_bw512 = {
        "AVX-512-BW+VNNI", avx2::quant_q8k, avx2::quant_q80,
        avx512bw::dispatch_q8k, rows_q80_scalar,
        avx2::clamped_relu2_vec, avx2::f32_axpy, 4, 4,
    };
    const bool bw_ok = f.avx512_bw && iq_tabs().ok_3s;
#endif

    if (env && env[0] && std::strcmp(env, "auto") != 0) {
        if (std::strcmp(env, "avx2") == 0 || std::strcmp(env, "avx2-blend") == 0) { return ops_avx2_blend; }
        if (std::strcmp(env, "avx2-gather") == 0)                                { return ops_avx2_gather; }
#if defined(NC_IQ_AVXVNNI)
        if ((std::strcmp(env, "avxvnni") == 0 || std::strcmp(env, "avxvnni-blend") == 0) && f.avxvnni) {
            return ops_vnni_blend;
        }
        if (std::strcmp(env, "avxvnni-gather") == 0 && f.avxvnni) { return ops_vnni_gather; }
#endif
#if defined(NC_IQ_HAS_AVX512)
        if ((std::strcmp(env, "avx512") == 0 || std::strcmp(env, "avx512-vbmi") == 0 ||
             std::strcmp(env, "avx512-popcnt") == 0) && f.avx512_z && iq_tabs().ok_3s && iq_tabs().ok_3x) {
            return ops_z512;
        }
        if (std::strcmp(env, "avx512bw") == 0 && bw_ok) { return ops_bw512; }
#endif
    }

    // Deterministic ISA selection: always use the highest supported dot-product ISA (AVX-512 VBMI+VNNI > AVX-VNNI > AVX2),
    // benchmarking only blend vs gather within that ISA so startup scheduling jitter never downgrades VNNI to AVX2.
#if defined(NC_IQ_HAS_AVX512)
    if (f.avx512_z && iq_tabs().ok_3s && iq_tabs().ok_3x) {
        return ops_z512;
    }
#endif
#if defined(NC_IQ_AVXVNNI)
    if (f.avxvnni) {
        return (bench_q8k_ops(ops_vnni_gather) <= bench_q8k_ops(ops_vnni_blend)) ? ops_vnni_gather : ops_vnni_blend;
    }
#endif
    {
        const double t_g = bench_q8k_ops(ops_avx2_gather), t_b = bench_q8k_ops(ops_avx2_blend);
        const IqCpuOps & best2 = (t_g <= t_b) ? ops_avx2_gather : ops_avx2_blend;
        // The AVX-512 BW tier is opt-in (MAYA_NC_IQ_CPU_TIER=avx512bw): its kernel is faster per call, but 512-bit
        // code lowers this CPU class's clock (3.62 -> 3.25 GHz measured on a Cascade Lake-X), which a short
        // single-thread microbenchmark cannot see, so whether it wins end to end depends on the configuration.
        return best2;
    }
#else
    return make_scalar_ops();
#endif
}

const IqCpuOps & get_iq_ops() {
    static const IqCpuOps ops = resolve_iq_ops();
    return ops;
}

inline int iq_lane_wave_rows(int rows, int n_uniq, int nt, int min_r, int max_r) {
    const int target = std::max(1, nt * 2);
    const int per_u  = std::max(1, (target + std::max(1, n_uniq) - 1) / std::max(1, n_uniq));
    int rb = (rows + per_u - 1) / per_u;
    rb = ((rb + min_r - 1) / min_r) * min_r;
    return std::max(min_r, std::min(max_r, rb));
}

void run_pools_iq(thread_pool * const * pools, int nh, int64_t n_jobs,
                  const std::function<void(int64_t, int64_t)> * fns, int64_t min_chunk) {
    if (nh == 1) {
        pools[0]->parallel_for(n_jobs, fns[0], min_chunk);
        return;
    }
    for (int X = 0; X < nh; ++X) { pools[X]->start(n_jobs, fns[X], min_chunk); }
    pools[0]->help();
    for (int X = 0; X < nh; ++X) { pools[X]->wait(); }
}

}  // namespace

int iq_cpu_tier_selftest(bool verbose) {
#if defined(NC_IQ_X86) && defined(NC_IQ_HAS_AVX512)
    const IqCpuFeatures f = detect_iq_cpu();
    if (!f.avx2 || !iq_tabs().ok_3s) { return -1; }
    RowsFn tiers[2] = {nullptr, nullptr};
    const char * names[2] = {"AVX-512-BW+VNNI", "AVX-512-VBMI+VNNI"};
    if (f.avx512_bw) { tiers[0] = avx512bw::dispatch_q8k; }
    if (f.avx512_z && iq_tabs().ok_3x) { tiers[1] = avx512z::dispatch_q8k; }
    if (!tiers[0] && !tiers[1]) { return -1; }
    uint32_t s = 12345u;
    auto rnd = [&s] { s = s * 1664525u + 1013904223u; return s >> 8; };
    int bad = 0;
    for (const int K : {256, 2048, 2560}) {
        const int nb = K / 256, N = 67;
        const size_t rb = (size_t) nb * 110u;
        std::vector<uint8_t> W(rb * N);
        for (auto & b : W) { b = (uint8_t) rnd(); }
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < nb; ++sb) {   // a positive normal fp16 scale per block
                const uint16_t h = (uint16_t) (((5 + rnd() % 10) << 10) | (rnd() & 0x3FF));
                W[r * rb + sb * 110] = (uint8_t) h;
                W[r * rb + sb * 110 + 1] = (uint8_t) (h >> 8);
            }
        }
        std::vector<IqQ8K> act((size_t) 4 * nb);
        for (int t = 0; t < 4; ++t) {
            std::vector<float> x((size_t) K);
            for (int i = 0; i < K; ++i) { x[i] = ((float) (rnd() % 20001) - 10000.0f) * 1e-4f * (float) (t + 1); }
            if (nb > 1 && t == 1) { std::fill(x.begin() + 256, x.begin() + 512, 0.0f); }   // a zero block
            avx2::quant_q8k(x.data(), 0, nb, reinterpret_cast<uint8_t *>(act.data() + (size_t) t * nb));
        }
        const uint8_t * ap[4];
        for (int t = 0; t < 4; ++t) { ap[t] = reinterpret_cast<const uint8_t *>(act.data() + (size_t) t * nb); }
        const int ranges[4][2] = {{0, N}, {3, N - 2}, {5, 6}, {7, 10}};
        for (int ti = 0; ti < 2; ++ti) {
            if (!tiers[ti]) { continue; }
            for (int c = 1; c <= 4; ++c) {
                for (int nz = 0; nz <= 1; ++nz) {
                    for (const auto & rr : ranges) {
                        std::vector<float> ya((size_t) 4 * N, -1.0f), yb((size_t) 4 * N, -2.0f);
                        float * pa[4];
                        float * pb[4];
                        for (int t = 0; t < 4; ++t) { pa[t] = ya.data() + (size_t) t * N; pb[t] = yb.data() + (size_t) t * N; }
                        avx2::base::dispatch_q8k<false>(T_IQ3_S, W.data(), rb, K, rr[0], rr[1], ap, c, pa, nz != 0);
                        tiers[ti](T_IQ3_S, W.data(), rb, K, rr[0], rr[1], ap, c, pb, nz != 0);
                        for (int t = 0; t < c; ++t) {
                            for (int i = 0; i < rr[1] - rr[0]; ++i) {
                                if (std::memcmp(&pa[t][i], &pb[t][i], sizeof(float)) != 0) {
                                    if (verbose && bad < 8) {
                                        std::fprintf(stderr, "iq tier selftest: %s K=%d c=%d nz=%d rows [%d,%d) t=%d i=%d: %.9g vs AVX2 %.9g\n",
                                                     names[ti], K, c, nz, rr[0], rr[1], t, i, pb[t][i], pa[t][i]);
                                    }
                                    ++bad;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (verbose) {
        std::fprintf(stderr, "iq tier selftest: %s%s vs AVX2: %d mismatching outputs\n", tiers[0] ? names[0] : "",
                     tiers[1] ? (tiers[0] ? " and AVX-512-VBMI+VNNI" : names[1]) : "", bad);
    }
    return bad;
#else
    (void) verbose;
    return -1;
#endif
}

const char * iq_cpu_tier_name() {
    return get_iq_ops().name;
}

bool iq_cpu_expert_supported(uint32_t type) {
    switch (type) {
        case T_MXFP4:
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ2_S:
        case T_IQ3_XXS:
        case T_IQ3_S:
        case T_IQ4_XS:
        case T_Q2_K:
        case T_Q3_K:
        case T_Q4_K:
        case T_Q6_K:
            return true;
        default:
            return false;
    }
}

void iq_moe_cpu_batch(thread_pool * const * pools, int n_pools, CpuIqMoeScratch & scratch,
                      uint32_t up_type, uint32_t dn_type, int n_uniq,
                      const uint8_t * const * const * up_ptrs,
                      const uint8_t * const * const * dn_ptrs,
                      const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                      const float * latent, float * out_routed,
                      int T, int L, int Fx) {
    if (T <= 0 || L <= 0 || Fx <= 0) { return; }
    std::memset(out_routed, 0, (size_t) T * (size_t) L * sizeof(float));
    if (n_uniq <= 0 || n_pools <= 0 || !pools || !pools[0]) { return; }
    if ((L & 255) != 0 || (Fx & 255) != 0) {
        throw nc::error("iq_moe_cpu_batch: L and Fx must be multiples of 256");
    }
    const int n_pairs = exp_off[n_uniq];
    if (n_pairs <= 0) { return; }

    const IqCpuOps & ops = get_iq_ops();
    const bool up_q8k = iq_uses_q8k(up_type);
    const bool dn_q8k = iq_uses_q8k(dn_type);
    const size_t x_ab = up_q8k ? iq_q8k_bytes(L)  : iq_q80_bytes(L);
    const size_t h_ab = dn_q8k ? iq_q8k_bytes(Fx) : iq_q80_bytes(Fx);
    const size_t up_rb = (size_t) row_bytes(up_type, L);
    const size_t dn_rb = (size_t) row_bytes(dn_type, Fx);

    // Ensure 64-byte alignment of xq buffer (hq is allocated lazily only when the non-fused path runs)
    const size_t x_need = (size_t) T * x_ab + 64u;
    const size_t h_need = (size_t) n_pairs * h_ab + 64u;
    if (scratch.xq.size() < x_need) { scratch.xq.resize(x_need); }
    if (scratch.slot_out.size() < (size_t) n_pairs * (size_t) L) {
        scratch.slot_out.resize((size_t) n_pairs * (size_t) L);
    }
    if ((int) scratch.exp_ord.size() < n_uniq) { scratch.exp_ord.resize((size_t) n_uniq); }

    auto align64 = [](uint8_t * p) -> uint8_t * {
        const uintptr_t u = (reinterpret_cast<uintptr_t>(p) + 63u) & ~uintptr_t(63u);
        return reinterpret_cast<uint8_t *>(u);
    };
    uint8_t * xq       = align64(scratch.xq.data());
    uint8_t * hq       = nullptr;
    float *   slot_out = scratch.slot_out.data();
    int32_t * ord      = scratch.exp_ord.data();

    for (int u = 0; u < n_uniq; ++u) { ord[u] = u; }
    if (T >= 4 && n_uniq > 1) {
        std::sort(ord, ord + n_uniq, [&](int32_t a, int32_t b) {
            const int ma = exp_off[a + 1] - exp_off[a];
            const int mb = exp_off[b + 1] - exp_off[b];
            return ma != mb ? (ma > mb) : (a < b);
        });
    }

    // 1. Quantize latent activations [T, L] once
    auto quant_lat_t = [&](int t) {
        const float * src = latent + (size_t) t * (size_t) L;
        uint8_t *     dst = xq + (size_t) t * x_ab;
        if (up_q8k) { ops.quant_q8k(src, 0, L >> 8, dst); }
        else        { ops.quant_q80(src, 0, L >> 5, dst, L); }
    };
    if (T >= 16) {
        pools[0]->parallel_for((int64_t) T, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) { quant_lat_t((int) t); }
        }, 4);
    } else {
        for (int t = 0; t < T; ++t) { quant_lat_t(t); }
    }

    const int nh        = std::min(n_pools, kMaxNumaPools);
    const int fx_h      = Fx / nh;
    const int l_h       = L / nh;
    const int nt_p      = std::max(1, pools[0]->size());
    const int c_step_up = (up_type == T_IQ2_XXS || up_type == T_IQ2_S)
                              ? std::min(16, ops.max_tok_batch_iq2)
                              : ops.max_tok_batch;
    const int c_step_dn = (dn_type == T_IQ2_XXS || dn_type == T_IQ2_S)
                              ? std::min(32, ops.max_tok_batch_iq2)
                              : ops.max_tok_batch;
    const RowsFn up_rows = up_q8k ? ops.rows_q8k : ops.rows_q80;
    const RowsFn dn_rows = dn_q8k ? ops.rows_q8k : ops.rows_q80;

    // When down uses q8_K (256-elem blocks), up bands MUST be 256 rows so each band produces 1 complete IqQ8K block.
    const int RB_q8k = 256;

    // MAYA_NC_CPU_FLOW=0: take the two-pass up/down path below instead of the single-barrier flow pipeline.
    // Same bands and kernels either way; only how the lane's threads are scheduled changes.
    static const bool flow_on = [] {
        const char * e = std::getenv("MAYA_NC_CPU_FLOW");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const int max_exp_c = (n_uniq > 0) ? (exp_off[ord[0] + 1] - exp_off[ord[0]]) : 0;
    constexpr size_t kFusedHStride = 4096u;
    const size_t h_stride = (h_ab + 63u) & ~size_t(63u);
    if (nh == 1 && flow_on && n_uniq >= nt_p * 4 && h_stride <= kFusedHStride &&
        (int64_t) max_exp_c * (int64_t) nt_p <= (int64_t) n_pairs * 2) {
        // Fused per-expert L2-resident prefill loop: each worker owns one complete expert
        // (W_up -> ReLU^2 -> quant -> W_down), keeping quantized hidden activations inside the
        // core's private L1d/L2 cache with zero mid-layer barrier and zero global hq DRAM traffic.
        const int c_step = std::min<int>(16, std::min(c_step_up, c_step_dn));
        const int RB     = dn_q8k ? RB_q8k : 64;
        pools[0]->parallel_for((int64_t) n_uniq, [&](int64_t j0, int64_t j1) {
            alignas(64) uint8_t hq_loc[16 * kFusedHStride];
            alignas(64) float   ybuf[16][256];
            for (int64_t j = j0; j < j1; ++j) {
                const int u  = ord[(int) j];
                const int p0 = exp_off[u];
                const int p1 = exp_off[u + 1];
                if (p0 >= p1) { continue; }
                const uint8_t * W_up = up_ptrs[0][u];
                const uint8_t * W_dn = dn_ptrs[0][u];
                if (!W_up || !W_dn) {
                    for (int p = p0; p < p1; ++p) {
                        std::memset(slot_out + (size_t) p * (size_t) L, 0, (size_t) L * sizeof(float));
                    }
                    continue;
                }
                for (int c0 = p0; c0 < p1; c0 += c_step) {
                    const int c = std::min(c_step, p1 - c0);
                    const uint8_t * ap[16];
                    const uint8_t * hp[16];
                    float *         yp[16];
                    float *         outp[16];
                    for (int i = 0; i < c; ++i) {
                        ap[i]   = xq + (size_t) pair_toks[c0 + i] * x_ab;
                        hp[i]   = hq_loc + (size_t) i * h_stride;
                        yp[i]   = ybuf[i];
                        outp[i] = slot_out + (size_t) (c0 + i) * (size_t) L;
                    }
                    for (int r0 = 0; r0 < Fx; r0 += RB) {
                        const int r1 = std::min(Fx, r0 + RB);
                        const int nr = r1 - r0;
                        up_rows(up_type, W_up, up_rb, L, r0, r1, ap, c, yp, false);
                        for (int i = 0; i < c; ++i) {
                            ops.act_relu2(ybuf[i], nr);
                            uint8_t * hdst = hq_loc + (size_t) i * h_stride;
                            if (dn_q8k) { ops.quant_q8k(ybuf[i], r0 >> 8, (r0 + nr) >> 8, hdst); }
                            else        { ops.quant_q80(ybuf[i], r0 >> 5, (r0 + nr) >> 5, hdst, Fx); }
                        }
                    }
                    dn_rows(dn_type, W_dn, dn_rb, Fx, 0, L, hp, c, outp, true);
                }
            }
        }, /*min_chunk=*/0);
    } else if (nh == 1 && n_uniq <= 64 && flow_on) {
        if (scratch.hq.size() < h_need) { scratch.hq.resize(h_need); }
        hq = align64(scratch.hq.data());
        const int n_sb_fx = Fx >> 8;
        const bool split_q8k = dn_q8k && (n_uniq <= 4) && (n_sb_fx > 0) && (n_sb_fx <= 16) &&
                               (n_uniq * n_sb_fx < nt_p * 2);
        const int RB = split_q8k ? 64
                     : (dn_q8k ? RB_q8k : ((n_uniq <= 4) ? iq_lane_wave_rows(Fx, n_uniq, nt_p, 32, 64) : 64));
        const int GB = (Fx + RB - 1) / RB;
        const int RD = (n_uniq <= 4) ? iq_lane_wave_rows(L, n_uniq, nt_p, 16, 64)
                                     : ((n_uniq <= 32) ? 32 : 64);
        const int DB = (L + RD - 1) / RD;
        const int J0 = n_uniq * GB;
        const int J2 = n_uniq * DB;

        if (split_q8k) {
            const size_t need_uf = (size_t) n_pairs * (size_t) Fx;
            if (scratch.up_f.size() < need_uf) { scratch.up_f.resize(need_uf); }
        }
        float * up_f_buf = split_q8k ? scratch.up_f.data() : nullptr;

        alignas(64) std::atomic<int32_t>  up_rem[64];
        alignas(64) std::atomic<int32_t>  sb_rem[64];
        alignas(64) std::atomic<int32_t>  dn_next[64];
        alignas(64) std::atomic<uint64_t> ready_bits{0};
        alignas(64) std::atomic<int32_t>  up_cursor{0};
        alignas(64) std::atomic<int32_t>  dn_done{0};
        for (int idx = 0; idx < n_uniq; ++idx) {
            up_rem[idx].store(GB, std::memory_order_relaxed);
            dn_next[idx].store(0, std::memory_order_relaxed);
            if (split_q8k) {
                for (int sb = 0; sb < n_sb_fx; ++sb) {
                    sb_rem[idx * n_sb_fx + sb].store(4, std::memory_order_relaxed);
                }
            }
        }

        auto run_up_band = [&](int idx, int u, int b) {
            const uint8_t * W = up_ptrs[0][u];
            const int p0 = exp_off[u];
            const int p1 = exp_off[u + 1];
            if (p0 >= p1 || !W) { return; }
            const int r0 = b * RB;
            const int r1 = std::min(Fx, r0 + RB);
            const int nr = r1 - r0;
            if (split_q8k) {
                for (int c0 = p0; c0 < p1; c0 += c_step_up) {
                    const int c = std::min(c_step_up, p1 - c0);
                    const uint8_t * ap[16];
                    float * yp[16];
                    for (int i = 0; i < c; ++i) {
                        ap[i] = xq + (size_t) pair_toks[c0 + i] * x_ab;
                        yp[i] = up_f_buf + (size_t) (c0 + i) * (size_t) Fx + (size_t) r0;
                    }
                    up_rows(up_type, W, up_rb, L, r0, r1, ap, c, yp, false);
                    for (int i = 0; i < c; ++i) {
                        ops.act_relu2(yp[i], nr);
                    }
                }
                const int sb = r0 >> 8;
                if (sb_rem[idx * n_sb_fx + sb].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    for (int p = p0; p < p1; ++p) {
                        const float * src_sb = up_f_buf + (size_t) p * (size_t) Fx + (size_t) (sb << 8);
                        uint8_t * hdst = hq + (size_t) p * h_ab;
                        ops.quant_q8k(src_sb, sb, sb + 1, hdst);
                    }
                }
                return;
            }
            for (int c0 = p0; c0 < p1; c0 += c_step_up) {
                const int c = std::min(c_step_up, p1 - c0);
                const uint8_t * ap[16];
                alignas(64) float ybuf[16][256];
                float * yp[16];
                for (int i = 0; i < c; ++i) {
                    ap[i] = xq + (size_t) pair_toks[c0 + i] * x_ab;
                    yp[i] = ybuf[i];
                }
                up_rows(up_type, W, up_rb, L, r0, r1, ap, c, yp, false);
                for (int i = 0; i < c; ++i) {
                    ops.act_relu2(ybuf[i], nr);
                    uint8_t * hdst = hq + (size_t) (c0 + i) * h_ab;
                    if (dn_q8k) { ops.quant_q8k(ybuf[i], r0 >> 8, (r0 + nr) >> 8, hdst); }
                    else        { ops.quant_q80(ybuf[i], r0 >> 5, (r0 + nr) >> 5, hdst, Fx); }
                }
            }
        };

        auto run_dn_band = [&](int u, int b) {
            const uint8_t * W = dn_ptrs[0][u];
            const int p0 = exp_off[u];
            const int p1 = exp_off[u + 1];
            const int r0 = b * RD;
            const int r1 = std::min(L, r0 + RD);
            if (p0 >= p1) { return; }
            if (!W) {
                for (int p = p0; p < p1; ++p) {
                    std::memset(slot_out + (size_t) p * (size_t) L + (size_t) r0, 0, (size_t) (r1 - r0) * sizeof(float));
                }
                return;
            }
            for (int c0 = p0; c0 < p1; c0 += c_step_dn) {
                const int c = std::min(c_step_dn, p1 - c0);
                const uint8_t * ap[32];
                float * yp[32];
                for (int i = 0; i < c; ++i) {
                    ap[i] = hq + (size_t) (c0 + i) * h_ab;
                    yp[i] = slot_out + (size_t) (c0 + i) * (size_t) L + (size_t) r0;
                }
                dn_rows(dn_type, W, dn_rb, Fx, r0, r1, ap, c, yp, true);
            }
        };

        const int64_t n_workers = std::max<int64_t>(1, pools[0]->size());
        pools[0]->parallel_for(n_workers, [&](int64_t, int64_t) {
            while (dn_done.load(std::memory_order_acquire) < J2) {
                bool did_dn = false;
                uint64_t bits = ready_bits.load(std::memory_order_acquire);
                while (bits != 0u) {
                    const int idx = ctz64_iq(bits);
                    bits &= bits - 1u;
                    const int b = dn_next[idx].fetch_add(1, std::memory_order_relaxed);
                    if (b < DB) {
                        if (b + 1 == DB) {
                            ready_bits.fetch_and(~(uint64_t(1) << idx), std::memory_order_relaxed);
                        }
                        run_dn_band(ord[idx], b);
                        dn_done.fetch_add(1, std::memory_order_release);
                        did_dn = true;
                        break;
                    }
                    ready_bits.fetch_and(~(uint64_t(1) << idx), std::memory_order_relaxed);
                }
                if (did_dn) { continue; }
                const int j = up_cursor.fetch_add(1, std::memory_order_relaxed);
                if (j < J0) {
                    const int idx = j / GB;
                    const int b   = j % GB;
                    run_up_band(idx, ord[idx], b);
                    if (up_rem[idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        ready_bits.fetch_or(uint64_t(1) << idx, std::memory_order_release);
                    }
                    continue;
                }
                cpu_relax_iq();
            }
        }, /*min_chunk=*/0);
    } else {
        if (scratch.hq.size() < h_need) { scratch.hq.resize(h_need); }
        hq = align64(scratch.hq.data());
        const int RB = dn_q8k ? RB_q8k
                              : ((n_uniq <= 4) ? iq_lane_wave_rows(fx_h, n_uniq, nt_p, 32, 64)
                                               : ((n_uniq <= 32) ? 32 : 64));
        const int GB = (fx_h + RB - 1) / RB;
        const int64_t J0 = (int64_t) n_uniq * (int64_t) GB;

        std::function<void(int64_t, int64_t)> up_fns[kMaxNumaPools];
        for (int X = 0; X < nh; ++X) {
            up_fns[X] = [&, X](int64_t j0, int64_t j1) {
                for (int64_t j = j0; j < j1; ++j) {
                    const int u  = ord[(int) (j / GB)];
                    const int b  = (int) (j % GB);
                    const int r0 = b * RB;
                    const int r1 = std::min(fx_h, r0 + RB);
                    const int nr = r1 - r0;
                    const int global_r0 = X * fx_h + r0;
                    const int p0 = exp_off[u];
                    const int p1 = exp_off[u + 1];
                    const uint8_t * W = up_ptrs[X][u];
                    if (p0 >= p1 || !W) { continue; }
                    for (int c0 = p0; c0 < p1; c0 += c_step_up) {
                        const int c = std::min(c_step_up, p1 - c0);
                        const uint8_t * ap[16];
                        alignas(64) float ybuf[16][256];
                        float * yp[16];
                        for (int i = 0; i < c; ++i) {
                            ap[i] = xq + (size_t) pair_toks[c0 + i] * x_ab;
                            yp[i] = ybuf[i];
                        }
                        up_rows(up_type, W, up_rb, L, r0, r1, ap, c, yp, false);
                        for (int i = 0; i < c; ++i) {
                            ops.act_relu2(ybuf[i], nr);
                            uint8_t * hdst = hq + (size_t) (c0 + i) * h_ab;
                            if (dn_q8k) { ops.quant_q8k(ybuf[i], global_r0 >> 8, (global_r0 + nr) >> 8, hdst); }
                            else        { ops.quant_q80(ybuf[i], global_r0 >> 5, (global_r0 + nr) >> 5, hdst, Fx); }
                        }
                    }
                }
            };
        }
        run_pools_iq(pools, nh, J0, up_fns, /*min_chunk=*/0);

        const int RD = (n_uniq <= 4) ? iq_lane_wave_rows(l_h, n_uniq, nt_p, 16, 64)
                                     : ((n_uniq <= 32) ? 32 : 64);
        const int DB = (l_h + RD - 1) / RD;
        const int64_t J2 = (int64_t) n_uniq * (int64_t) DB;
        const bool do_act_copy = (nh > 1) && (h_ab <= 6144u) && (n_uniq <= 32);
        const int c_step_dn_eff = do_act_copy ? std::min(8, c_step_dn) : c_step_dn;

        std::function<void(int64_t, int64_t)> dn_fns[kMaxNumaPools];
        for (int X = 0; X < nh; ++X) {
            dn_fns[X] = [&, X](int64_t j0, int64_t j1) {
                alignas(64) uint8_t abuf[8 * 6144];
                for (int64_t j = j0; j < j1; ++j) {
                    const int u  = ord[(int) (j / DB)];
                    const int b  = (int) (j % DB);
                    const int r0 = b * RD;
                    const int r1 = std::min(l_h, r0 + RD);
                    const int global_r0 = X * l_h + r0;
                    const int p0 = exp_off[u];
                    const int p1 = exp_off[u + 1];
                    const uint8_t * W = dn_ptrs[X][u];
                    if (p0 >= p1) { continue; }
                    if (!W) {
                        for (int p = p0; p < p1; ++p) {
                            std::memset(slot_out + (size_t) p * (size_t) L + (size_t) global_r0, 0,
                                        (size_t) (r1 - r0) * sizeof(float));
                        }
                        continue;
                    }
                    for (int c0 = p0; c0 < p1; c0 += c_step_dn_eff) {
                        const int c = std::min(c_step_dn_eff, p1 - c0);
                        const uint8_t * ap[32];
                        float * yp[32];
                        for (int i = 0; i < c; ++i) {
                            const uint8_t * src = hq + (size_t) (c0 + i) * h_ab;
                            if (do_act_copy) {
                                std::memcpy(abuf + (size_t) i * 6144u, src, h_ab);
                                ap[i] = abuf + (size_t) i * 6144u;
                            } else {
                                ap[i] = src;
                            }
                            yp[i] = slot_out + (size_t) (c0 + i) * (size_t) L + (size_t) global_r0;
                        }
                        dn_rows(dn_type, W, dn_rb, Fx, r0, r1, ap, c, yp, true);
                    }
                }
            };
        }
        run_pools_iq(pools, nh, J2, dn_fns, /*min_chunk=*/0);
    }

    // 4. Deterministic weighted reduction of slot_out into out_routed[T, L]
    if (T < 16) {
        for (int p = 0; p < n_pairs; ++p) {
            const int tok = pair_toks[p];
            if (tok >= 0 && tok < T) {
                ops.axpy(out_routed + (size_t) tok * (size_t) L,
                         slot_out + (size_t) p * (size_t) L, pair_wts[p], L);
            }
        }
    } else {
        if ((int) scratch.tok_cnt.size() < T)         { scratch.tok_cnt.resize((size_t) T); }
        if ((int) scratch.tok_off.size() < T + 1)     { scratch.tok_off.resize((size_t) T + 1u); }
        if ((int) scratch.tok_slots.size() < n_pairs) { scratch.tok_slots.resize((size_t) n_pairs); }
        int32_t * cnt   = scratch.tok_cnt.data();
        int32_t * off   = scratch.tok_off.data();
        int32_t * slots = scratch.tok_slots.data();
        std::memset(cnt, 0, (size_t) T * sizeof(int32_t));
        for (int p = 0; p < n_pairs; ++p) {
            const int tok = pair_toks[p];
            if (tok >= 0 && tok < T) { ++cnt[tok]; }
        }
        off[0] = 0;
        for (int t = 0; t < T; ++t) {
            off[t + 1] = off[t] + cnt[t];
            cnt[t] = off[t];
        }
        for (int p = 0; p < n_pairs; ++p) {
            const int tok = pair_toks[p];
            if (tok >= 0 && tok < T) { slots[cnt[tok]++] = p; }
        }
        pools[0]->parallel_for((int64_t) T, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float * dst = out_routed + (size_t) t * (size_t) L;
                const int s0 = off[t], s1 = off[t + 1];
                for (int s = s0; s < s1; ++s) {
                    const int p = slots[s];
                    ops.axpy(dst, slot_out + (size_t) p * (size_t) L, pair_wts[p], L);
                }
            }
        }, 4);
    }
}

}  // namespace nc
