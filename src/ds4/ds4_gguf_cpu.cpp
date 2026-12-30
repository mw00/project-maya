// src/ds4/ds4_gguf_cpu.cpp - a GGUF's MXFP4 experts on the CPU lane (see ds4_gguf_cpu.hpp).
#include "ds4_gguf_cpu.hpp"
#include "ds4_fma_ro.hpp"
#include "ds4_mx_fma.hpp"

#include "maya/kernels/cpu/exl3_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define MX_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

// a function's instruction set (GCC / Clang, clang-cl too; MSVC compiles any intrinsic as it is): the file is built for
// the baseline x86-64, and each tier's code runs only where detect() says the CPU and the OS take it
#if defined(MX_X86) && (defined(__GNUC__) || defined(__clang__))
#define MX_TARGET(s) __attribute__((target(s)))
#else
#define MX_TARGET(s)
#endif
#define MX_AVX2 MX_TARGET("avx2,fma")

// arm64 (GCC / Clang): NEON with the dot product (FEAT_DotProd, SDOT), for the int8 path's one arm tier.  The file is
// built for the baseline armv8-a; the tier's function alone is compiled for armv8.2-a+dotprod, and it runs only where
// the kernel says the CPU has the dot product (Linux: HWCAP_ASIMDDP; Apple silicon has it on every chip).
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define MX_ARM 1
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#define MX_NEONDOT __attribute__((target("arch=armv8.2-a+dotprod")))
#endif
// AVX-VNNI's intrinsics: GCC 11, Clang 12, MSVC 2022
// (MAYA_NO_AVXVNNI: the toolchain's assembler has no AVX-VNNI - Rocky / RHEL 9's binutils 2.35 with any GCC, #535's
//  "unsupported instruction `vpdpbusd'" - so the tier is left out and the AVX2 one runs; CMake checks it)
#if defined(MX_X86) && !defined(MAYA_NO_AVXVNNI) && \
    (defined(_MSC_VER) || (defined(__clang__) && __clang_major__ >= 12) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11))
#define MX_AVXVNNI 1
#endif

namespace maya::ds4::gguf {
namespace {

using detail::FmaMode;

constexpr int kBlock = 32, kBytes = 17;
constexpr float kValues[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                               0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
constexpr int kCodes[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float e8m0_half(uint32_t e) {   // 2^(e - 128), as the device's
    const uint32_t bits = e < 2 ? 0x00200000u << e : (e - 1) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
struct E8m0Table {
    float v[256];
    E8m0Table() {
        for (int e = 0; e < 256; ++e) v[e] = e8m0_half((uint32_t) e);
    }
};
const E8m0Table& e8() {
    static const E8m0Table t;
    return t;
}

void rows_scalar(const uint8_t* w, size_t rb, int k, int r0, int r1, const float* const* x, int n, float* const* y) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = w + (size_t) r * rb;
        float acc[kMxCpuMaxN] = {};
        for (int b = 0; b < k / kBlock; ++b, p += kBytes) {
            const float d = e8m0_half(p[0]);
            float wv[kBlock];
            for (int j = 0; j < 16; ++j) {
                wv[j] = kValues[p[1 + j] & 15] * d;
                wv[j + 16] = kValues[p[1 + j] >> 4] * d;
            }
            for (int i = 0; i < n; ++i) {
                const float* xb = x[i] + b * kBlock;
                float s = 0.0f;
                for (int j = 0; j < kBlock; ++j) s += wv[j] * xb[j];
                acc[i] += s;
            }
        }
        for (int i = 0; i < n; ++i) y[i][r - r0] = acc[i];
    }
}

#if defined(MX_X86)
MX_AVX2 float hsum(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

// a block: the 16 code bytes -> 32 int8 values through a shuffle table (low nibbles: values 0..15, high: 16..31),
// widened to F32 in 4 x 8, times the block's scale (exact), FMAs against each activation
MX_AVX2 void rows_avx2(const uint8_t* w, size_t rb, int k, int r0, int r1, const float* const* x, int n,
                       float* const* y) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = w + (size_t) r * rb;
        __m256 acc[kMxCpuMaxN];
        for (int i = 0; i < n; ++i) acc[i] = _mm256_setzero_ps();
        for (int b = 0; b < k / kBlock; ++b, p += kBytes) {
            const __m256 d = _mm256_set1_ps(e8m0_half(p[0]));
            const __m128i q = _mm_loadu_si128((const __m128i*) (p + 1));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            const __m256 w0 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)));
            const __m256 w1 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))));
            const __m256 w2 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)));
            const __m256 w3 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))));
            for (int i = 0; i < n; ++i) {
                const float* xb = x[i] + b * kBlock;
                __m256 a = acc[i];
                a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), a);
                a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), a);
                a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
                a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
                acc[i] = a;
            }
        }
        for (int i = 0; i < n; ++i) y[i][r - r0] = hsum(acc[i]);
    }
}

// ---- the int8 path's vector tiers (ds4_mx_kern.inc)
#define MXK_NS mx_avx1
#define MXK_ATTR MX_TARGET("avx,sse4.1,ssse3")
#define MXK_AVX1 1
#include "ds4_mx_kern.inc"
#define MXK_NS mx_avx2
#define MXK_ATTR MX_TARGET("avx2,fma")
#define MXK_256 1
#include "ds4_mx_kern.inc"
#if defined(MX_AVXVNNI)
#define MXK_NS mx_avxvnni
#define MXK_ATTR MX_TARGET("avx2,fma,avxvnni")
#define MXK_256 1
#define MXK_VNNI 1
#include "ds4_mx_kern.inc"
#endif
#define MXK_NS mx_avx512
#define MXK_ATTR MX_TARGET("avx512f,avx512bw,fma")
#define MXK_512 1
#include "ds4_mx_kern.inc"
#define MXK_NS mx_avx512vnni
#define MXK_ATTR MX_TARGET("avx512f,avx512bw,avx512vnni,fma")
#define MXK_512 1
#define MXK_VNNI 1
#include "ds4_mx_kern.inc"
#endif

// ---- the int8 path's scalar tier: ds4_mx_kern.inc's order (8 accumulators, block j of a group of 8 into L(j)), so it
// gives the vector tiers' bits - also the tests' check on them.  The activation's layout (ds4_mx_kern.inc), for any k
// % 32 == 0: the int8 values in quads (a partial last quad padded), then per group of 8 blocks the scales and the
// offset corrections in lane order (a partial last group padded)
inline int act_lane(int b) { return 8 * (b >> 3) + ((b & 7) & 1) * 4 + ((b & 7) >> 1); }
inline size_t act_qbytes(int k) { return (size_t) 128 * (size_t) ((k / kBlock + 3) / 4); }
inline size_t act_groups(int k) { return (size_t) ((k / kBlock + 7) / 8); }
inline int act_q(const uint8_t* act, int b, int j) {   // block b's value j (0..31)
    return ((const int8_t*) act)[(b >> 2) * 128 + (j >= 16 ? 64 : 0) + 16 * (b & 3) + (j & 15)];
}
inline float act_d(const uint8_t* act, int k, int b) { return ((const float*) (act + act_qbytes(k)))[act_lane(b)]; }

void quant_scalar(const float* x, int b0, int b1, uint8_t* act, int k) {
    int8_t* q = (int8_t*) act;
    float* dx = (float*) (act + act_qbytes(k));
    int32_t* corr = (int32_t*) (act + act_qbytes(k) + 32 * act_groups(k));
    for (int b = b0; b < b1; ++b, x += kBlock) {
        float am = 0.0f;
        for (int j = 0; j < kBlock; ++j) am = std::max(am, std::fabs(x[j]));
        const float sc = am / 127.0f;
        int8_t v[kBlock];
        int s = 0;
        for (int j = 0; j < kBlock; ++j) {
            v[j] = am > 0.0f ? (int8_t) (int) std::nearbyint(x[j] / sc) : (int8_t) 0;
            s += v[j];
        }
        int8_t* lo = q + (b >> 2) * 128 + 16 * (b & 3);
        for (int j = 0; j < 16; ++j) {
            lo[j] = v[j];
            lo[64 + j] = v[16 + j];
        }
        dx[act_lane(b)] = sc;
        corr[act_lane(b)] = -12 * s;
    }
}

template <FmaMode Mode>
void rows_q_scalar(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n, float* const* y) {
    const float* t = e8().v;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = w + (size_t) r * rb;
        float acc[kMxCpuMaxN][8] = {};
        for (int b = 0; b < k / kBlock; ++b, p += kBytes) {
            int wv[kBlock];
            for (int j = 0; j < 16; ++j) {
                wv[j] = kCodes[p[1 + j] & 15];
                wv[j + 16] = kCodes[p[1 + j] >> 4];
            }
            const int l = act_lane(b) & 7;
            for (int i = 0; i < n; ++i) {
                const uint8_t* a = (const uint8_t*) act[i];
                int s = 0;
                for (int j = 0; j < kBlock; ++j) s += wv[j] * act_q(a, b, j);
                acc[i][l] = detail::mx_fma<Mode>((float) s, t[p[0]] * act_d(a, k, b), acc[i][l]);
            }
        }
        for (int i = 0; i < n; ++i) {
            const float* A = acc[i];
            y[i][r - r0] = ((A[0] + A[4]) + (A[2] + A[6])) + ((A[1] + A[5]) + (A[3] + A[7]));
        }
    }
}

#if defined(MX_X86)
#include "ds4_mx_ssse3.inc"
#endif

#if defined(MX_ARM)
// ---- the int8 path's arm64 tier: NEON + SDOT, rows_q_scalar's arithmetic in its order (the same bits).  A block: the
// 16 code bytes -> 32 int8 values through one table lookup each half (low nibbles: values 0..15, high: 16..31, as the
// activation's two 16-value halves), two SDOTs against the activation's halves -> the block's exact integer sum in 4
// partials.  A group of 8 blocks: the even blocks' 4 sums (pairwise adds) are lanes 0..3 of rows_q_scalar's 8
// accumulators, the odd blocks' lanes 4..7 (act_lane: block j of a group -> lane (j & 1) * 4 + (j >> 1)); each lane
// takes fma(float(sum), weight scale x activation scale, acc) - the scale product rounded first, as the scalar tier's.
// The row's sum is the scalar tier's ((A0 + A4) + (A2 + A6)) + ((A1 + A5) + (A3 + A7)).  k % 256 == 0 (whole groups).
MX_NEONDOT void rows_neondot(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                             float* const* y, const float* tb, int pf) {
    static const int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int8x16_t lut = vld1q_s8(kLut);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int ng = k / kBlock / 8;
    const size_t qb = act_qbytes(k);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = w + (size_t) r * rb;
        float32x4_t ae[kMxCpuMaxN], ao[kMxCpuMaxN];   // lanes 0..3 (the even blocks), 4..7 (the odd ones)
        for (int i = 0; i < n; ++i) ae[i] = ao[i] = vdupq_n_f32(0.0f);
        for (int g = 0; g < ng; ++g, p += 8 * kBytes) {
            if (pf > 0) __builtin_prefetch(p + pf);
            int8x16_t wl[8], wh[8];
            float sw[8];
            for (int j = 0; j < 8; ++j) {
                const uint8_t* pb = p + j * kBytes;
                sw[j] = tb[pb[0]];
                const uint8x16_t q = vld1q_u8(pb + 1);
                wl[j] = vqtbl1q_s8(lut, vandq_u8(q, m4));
                wh[j] = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
            }
            const float swe_[4] = {sw[0], sw[2], sw[4], sw[6]}, swo_[4] = {sw[1], sw[3], sw[5], sw[7]};
            const float32x4_t swe = vld1q_f32(swe_), swo = vld1q_f32(swo_);
            for (int i = 0; i < n; ++i) {
                const int8_t* a = (const int8_t*) act[i];
                int32x4_t d[8];
                for (int j = 0; j < 8; ++j) {
                    const int b = 8 * g + j;
                    const int8_t* lo = a + (b >> 2) * 128 + 16 * (b & 3);
                    int32x4_t s = vdotq_s32(vdupq_n_s32(0), wl[j], vld1q_s8(lo));
                    d[j] = vdotq_s32(s, wh[j], vld1q_s8(lo + 64));
                }
                const int32x4_t se = vpaddq_s32(vpaddq_s32(d[0], d[2]), vpaddq_s32(d[4], d[6]));
                const int32x4_t so = vpaddq_s32(vpaddq_s32(d[1], d[3]), vpaddq_s32(d[5], d[7]));
                const float* da = (const float*) (a + qb) + 8 * g;   // the group's activation scales, in lane order
                ae[i] = vfmaq_f32(ae[i], vcvtq_f32_s32(se), vmulq_f32(swe, vld1q_f32(da)));
                ao[i] = vfmaq_f32(ao[i], vcvtq_f32_s32(so), vmulq_f32(swo, vld1q_f32(da + 4)));
            }
        }
        for (int i = 0; i < n; ++i) {
            const float32x4_t v = vaddq_f32(ae[i], ao[i]);   // A0 + A4, A1 + A5, A2 + A6, A3 + A7
            y[i][r - r0] = (vgetq_lane_f32(v, 0) + vgetq_lane_f32(v, 2)) + (vgetq_lane_f32(v, 1) + vgetq_lane_f32(v, 3));
        }
    }
}
bool arm_dotprod() {
#if defined(__APPLE__)
    return true;   // (every Apple silicon chip has FEAT_DotProd)
#elif defined(__linux__) && defined(HWCAP_ASIMDDP)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    return false;
#endif
}
#endif

// ---- which tiers this CPU runs
struct Cpu {
    bool ssse3 = false, avx1 = false, avx2 = false, vnni256 = false, avx512 = false, vnni512 = false, vbmi = false,
         bmi2 = false, neondot = false;
};
Cpu detect() {
    Cpu c;
#if defined(MX_ARM)
    c.neondot = arm_dotprod();
#endif
#if defined(MX_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, (int) sub);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    const unsigned max_leaf = r[0];
    if (max_leaf < 1) return c;
    cpuid(1, 0);
    c.ssse3 = (r[2] >> 9) & 1u;   // XMM only: no AVX, OSXSAVE or hardware FMA required
    const bool sse41 = (r[2] >> 19) & 1u;
    const bool fma = (r[2] >> 12) & 1u, osxsave = (r[2] >> 27) & 1u, avx = (r[2] >> 28) & 1u;
    if (!osxsave || !avx) return c;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0x6) != 0x6) return c;   // the OS saves the YMM state
    c.avx1 = c.ssse3 && sse41;           // the AVX1 tier (Sandy / Ivy Bridge and up): no hardware FMA required
    if (max_leaf < 7 || !fma) return c;  // the AVX2 and up tiers are built with FMA
    cpuid(7, 0);
    const unsigned b7 = r[1], c7 = r[2];
    c.avx2 = (b7 >> 5) & 1u;
    const bool zmm_os = (xcr0 & 0xE6) == 0xE6;
    c.avx512 = c.avx2 && zmm_os && ((b7 >> 16) & 1u) && ((b7 >> 30) & 1u);   // F, BW
    c.vnni512 = c.avx512 && ((c7 >> 11) & 1u);
    c.vbmi = c.avx512 && ((c7 >> 1) & 1u);   // AVX-512 VBMI
    c.bmi2 = (b7 >> 8) & 1u;
    cpuid(7, 1);
    c.vnni256 = c.avx2 && ((r[0] >> 4) & 1u);   // AVX-VNNI
#endif
    return c;
}
const Cpu& cpu() {
    static const Cpu c = detect();
    return c;
}

// The tier for this CPU, measured: every vector tier it runs times the same small warm job (64 rows of a 5120-wide
// matrix, in L2, against 1, 2 and 4 activations - the compute a row takes, which is where the tiers differ; streaming
// from RAM they all reach the memory's speed) in interleaved rounds, the best round of each counting.  The choice never
// changes an answer (the tiers give the same bits), only the speed.  DS4_MX_TIER=<name> picks one by hand.
std::string g_tier_report;
int measure_tier(const std::vector<int>& cand);
int pick_tier() {
    if (const char* s = std::getenv("DS4_MX_SSSE3"); s && std::strcmp(s, "1") == 0 && mx_tier_ok(kMxSsse3)) {
        g_tier_report = "DS4_MX_SSSE3=1";
        return kMxSsse3;
    }
    if (const char* f = std::getenv("DS4_MX_TIER"))
        for (int t = 0; t < kMxTiers; ++t)
            if (std::string(f) == mx_tier_name(t) && mx_tier_ok(t)) {
                g_tier_report = std::string("DS4_MX_TIER=") + f;
                return t;
            }
    std::vector<int> cand;
    for (int t = 1; t < kMxTiers; ++t) {
        // Preserve the AVX2+ auto-selection; SSSE3 and AVX1 are available there by explicit request.
        if ((t == kMxSsse3 || t == kMxAvx1) && cpu().avx2) continue;
        if (mx_tier_ok(t)) cand.push_back(t);
    }
    if (cand.empty()) return kMxScalar;
    // On pre-AVX2 CPUs measure scalar too instead of assuming SSSE3 / AVX1 always win.
    if (!cpu().avx2) cand.insert(cand.begin(), kMxScalar);
    if (cand.size() == 1) return cand[0];
    return measure_tier(cand);
}
int measure_tier(const std::vector<int>& cand) {
    constexpr int K = 5120, R = 64, NT = 4;
    const size_t rb = (size_t) K / kBlock * kBytes;
    std::vector<uint8_t> w(rb * R), act(mx_act_bytes(K) * NT);
    uint32_t s = 0x9E3779B9u;
    for (size_t i = 0; i < w.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        w[i] = (uint8_t) (s >> 24);
    }
    for (size_t b = 0; b < w.size() / kBytes; ++b) w[b * kBytes] = (uint8_t) (118 + b % 6);
    std::vector<float> x(K);
    for (int i = 0; i < NT; ++i) {
        for (int j = 0; j < K; ++j) {
            s = s * 1664525u + 1013904223u;
            x[(size_t) j] = (float) ((int) (s >> 16) - 32768) / 32768.0f;
        }
        quant_scalar(x.data(), 0, K / kBlock, act.data() + (size_t) i * mx_act_bytes(K), K);
    }
    const void* ap[NT];
    for (int i = 0; i < NT; ++i) ap[i] = act.data() + (size_t) i * mx_act_bytes(K);
    float y[NT][R];
    float* yp[NT] = {y[0], y[1], y[2], y[3]};
    std::vector<double> best(cand.size(), 1e30);
    for (int round = 0; round < 6; ++round)
        for (size_t c = 0; c < cand.size(); ++c) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 8; ++rep)
                for (int n : {1, 2, 4}) mx_rows_tier(cand[c], w.data(), rb, K, 0, R, ap, n, yp, 0);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (round > 0) best[c] = std::min(best[c], us);   // (round 0: the clock and the caches warm)
        }
    size_t bi = 0;
    for (size_t c = 1; c < cand.size(); ++c)
        if (best[c] < best[bi]) bi = c;
    char buf[64];
    for (size_t c = 0; c < cand.size(); ++c) {
        std::snprintf(buf, sizeof buf, "%s%s %.0f us", c ? ", " : "", mx_tier_name(cand[c]), best[c]);
        g_tier_report += buf;
    }
    return cand[bi];
}
int prefetch_bytes() {
    const char* f = std::getenv("DS4_MX_PF");
    return f != nullptr ? std::max(0, std::atoi(f)) : 0;
}

}  // namespace

void q8_round(const float* x, int k, float* out) {
    for (int b = 0; b < k / kBlock; ++b) {
        const float* xb = x + b * kBlock;
        float am = 0.0f;
        for (int j = 0; j < kBlock; ++j) am = std::max(am, std::fabs(xb[j]));
        const float sc = am / 127.0f;
        for (int j = 0; j < kBlock; ++j)
            out[b * kBlock + j] = am > 0.0f ? std::nearbyint(xb[j] / sc) * sc : 0.0f;
    }
}

void mx_cpu_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const float* const* x, int n, float* const* y) {
#if defined(MX_X86)
    static const bool avx2 = maya::kernels::cpu::exl3_cpu_tier() >= 1;
    if (avx2) return rows_avx2(w, rb, k, r0, r1, x, n, y);
#endif
    rows_scalar(w, rb, k, r0, r1, x, n, y);
}

// ---- the int8 path
bool mx_tier_ok(int t) {
    switch (t) {
        case kMxScalar: return true;
        case kMxSsse3: return cpu().ssse3 && mx_ssse3_enabled();
        case kMxAvx1: return cpu().avx1;
        case kMxAvx2: return cpu().avx2;
#if defined(MX_AVXVNNI)
        case kMxAvxVnni: return cpu().vnni256;
#endif
        case kMxAvx512: return cpu().avx512;
        case kMxAvx512Vnni: return cpu().vnni512;
#if defined(MX_ARM)
        case kMxNeonDot: return cpu().neondot;
#endif
        default: return false;
    }
}
const char* mx_tier_name(int t) {
    switch (t) {
        case kMxScalar: return "scalar";
        case kMxSsse3: return "ssse3";
        case kMxAvx1: return "avx1";
        case kMxAvx2: return "avx2";
        case kMxAvxVnni: return "avxvnni";
        case kMxAvx512: return "avx512";
        case kMxAvx512Vnni: return "avx512vnni";
        case kMxNeonDot: return "neondot";
        default: return "?";
    }
}
int mx_tier() {
    static const int t = pick_tier();
    return t;
}
const char* mx_tier_report() {
    (void) mx_tier();
    return g_tier_report.c_str();
}

bool mx_ssse3_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_MX_SSSE3");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}
namespace {
bool fast_fma_for_tier(int tier) {
    static const int setting = [] {
        const char* v = std::getenv("DS4_MX_FAST_FMA");
        if (v == nullptr) return -1;
        return std::strcmp(v, "1") == 0 ? 1 : 0;
    }();
    return setting < 0 ? tier == kMxSsse3 : setting == 1;
}
}  // namespace

bool mx_fast_fma_requested() { return fast_fma_for_tier(mx_tier()); }
bool mx_fast_fma_active() { return mx_fast_fma_requested() && detail::fast_fma_environment_ok(); }

namespace {
FmaMode mx_fma_mode(int tier) {
    // Tier measurement calls mx_rows_tier before mx_tier has finished initializing.
    // Use the candidate tier directly so automatic FMA selection cannot re-enter that initialization.
    if (!fast_fma_for_tier(tier) || !detail::fast_fma_environment_ok()) return FmaMode::reference;
    static const bool unguarded = [] {
        const char* value = std::getenv("DS4_MX_FMA_UNGUARDED");
        return value && std::strcmp(value, "1") == 0;
    }();
    return unguarded ? FmaMode::unguarded : FmaMode::guarded;
}

std::atomic<uint64_t> fma_verified_values{0}, fma_verified_batches{0};
bool verify_fma() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_MX_FMA_VERIFY");
        const bool yes = v != nullptr && std::strcmp(v, "1") == 0;
        if (yes) std::atexit([] {
            std::fprintf(stderr, "ds4 MX FMA verify: %llu values in %llu batches, 0 mismatches (fail-fast on mismatch)\n",
                         (unsigned long long) fma_verified_values.load(), (unsigned long long) fma_verified_batches.load());
        });
        return yes;
    }();
    return on;
}
void check_fma(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n, float* const* y) {
    const int rows = std::max(0, r1 - r0);
    if (n <= 0 || rows == 0) return;
    std::vector<float> ref((size_t) rows * n);
    std::vector<float*> rp((size_t) n);
    for (int i = 0; i < n; ++i) rp[(size_t) i] = ref.data() + (size_t) i * rows;
    mx_rows_reference(w, rb, k, r0, r1, act, n, rp.data());
    for (int i = 0; i < n; ++i)
        if (std::memcmp(rp[(size_t) i], y[i], (size_t) rows * sizeof(float))) {
            std::fprintf(stderr, "ds4 MX FMA verify FAILED: k=%d rows=%d tokens=%d\n", k, rows, n);
            std::abort();
        }
    fma_verified_values.fetch_add((uint64_t) rows * n, std::memory_order_relaxed);
    fma_verified_batches.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

void mx_rows_reference(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                       float* const* y) {
    for (int i = 0; i < n; i += kMxCpuMaxN)
        rows_q_scalar<FmaMode::reference>(w, rb, k, r0, r1, act + i, std::min(kMxCpuMaxN, n - i), y + i);
}

void mx_quant_blocks(const float* x, int b0, int b1, void* act, int k) {
#if defined(MX_X86)
    if (cpu().avx2 && k % 256 == 0) return mx_avx2::quant(x, b0, b1, (uint8_t*) act, k);
#endif
    quant_scalar(x, b0, b1, (uint8_t*) act, k);
}
void mx_quant_blocks_scalar(const float* x, int b0, int b1, void* act, int k) {
    quant_scalar(x, b0, b1, (uint8_t*) act, k);
}
int mx_act_value(const void* act, int b, int j) { return act_q((const uint8_t*) act, b, j); }
float mx_act_scale(const void* act, int k, int b) { return act_d((const uint8_t*) act, k, b); }

void mx_rows_tier(int t, const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                  float* const* y, int pf) {
    // SSSE3 handles partial groups; AVX2+ takes eight blocks a step.
    if (!mx_tier_ok(t) || (t != kMxSsse3 && k % 256 != 0)) t = kMxScalar;
    const float* tb = e8().v;
    const FmaMode mode = (t == kMxScalar || t == kMxSsse3) ? mx_fma_mode(t) : FmaMode::reference;
#if defined(MX_X86)
    switch (t) {
        case kMxSsse3:
            if (mode == FmaMode::unguarded)
                rows_ssse3<FmaMode::unguarded>(w, rb, k, r0, r1, act, n, y, tb, pf);
            else if (mode == FmaMode::guarded)
                rows_ssse3<FmaMode::guarded>(w, rb, k, r0, r1, act, n, y, tb, pf);
            else
                rows_ssse3<FmaMode::reference>(w, rb, k, r0, r1, act, n, y, tb, pf);
            if (mode != FmaMode::reference && verify_fma()) check_fma(w, rb, k, r0, r1, act, n, y);
            return;
        case kMxAvx1:
            // Its fma is std::fma's result in software (ds4_fma_ro.hpp), which needs the same environment as the
            // fast FMA: elsewhere the scalar tier's std::fma. DS4_MX_FAST_FMA / DS4_MX_FMA_UNGUARDED do not apply.
            if (!detail::fast_fma_environment_ok()) break;
            mx_avx1::rows(w, rb, k, r0, r1, act, n, y, tb, pf);
            if (verify_fma()) check_fma(w, rb, k, r0, r1, act, n, y);
            return;
        case kMxAvx2: return mx_avx2::rows(w, rb, k, r0, r1, act, n, y, tb, pf);
#if defined(MX_AVXVNNI)
        case kMxAvxVnni: return mx_avxvnni::rows(w, rb, k, r0, r1, act, n, y, tb, pf);
#endif
        case kMxAvx512: return mx_avx512::rows(w, rb, k, r0, r1, act, n, y, tb, pf);
        case kMxAvx512Vnni: return mx_avx512vnni::rows(w, rb, k, r0, r1, act, n, y, tb, pf);
        default: break;
    }
#endif
#if defined(MX_ARM)
    if (t == kMxNeonDot) {
        for (int i0 = 0; i0 < n; i0 += kMxCpuMaxN)
            rows_neondot(w, rb, k, r0, r1, act + i0, std::min(kMxCpuMaxN, n - i0), y + i0, tb, pf);
        return;
    }
#endif
    (void) tb, (void) pf;
    for (int i0 = 0; i0 < n; i0 += kMxCpuMaxN) {
        const int count = std::min(kMxCpuMaxN, n - i0);
        if (mode == FmaMode::unguarded)
            rows_q_scalar<FmaMode::unguarded>(w, rb, k, r0, r1, act + i0, count, y + i0);
        else if (mode == FmaMode::guarded)
            rows_q_scalar<FmaMode::guarded>(w, rb, k, r0, r1, act + i0, count, y + i0);
        else
            rows_q_scalar<FmaMode::reference>(w, rb, k, r0, r1, act + i0, count, y + i0);
    }
    if (mode != FmaMode::reference && verify_fma()) check_fma(w, rb, k, r0, r1, act, n, y);
}

void mx_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n, float* const* y) {
    static const int pf = prefetch_bytes();
    mx_rows_tier(mx_tier(), w, rb, k, r0, r1, act, n, y, pf);
}

}  // namespace maya::ds4::gguf
