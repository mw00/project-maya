// act_avx512_verify: the AVX-512 activation quantisers (act_avx512.cpp) against the Avx2-contract quantisers (avx2:: in act_avx2.cpp, and
// quantize_q8_K_ref) byte for byte, over random floats, exact ties, zeros, negative zero, subnormals, equal / doubled maxima and raw random finite
// bit patterns.  Output buffers are pre-filled with a marker so an unwritten byte shows.  Needs an AVX-512 (F/BW/VL) CPU.
// usage: act_avx512_verify [blocks per case]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "maya/qwen/quant/act.hpp"
#include "maya/qwen/quant/isa.hpp"

#if defined(_MSC_VER)
#define MAYA_QWEN_RESTRICT __restrict   // MSVC mangles it into the symbol name
#else
#define MAYA_QWEN_RESTRICT __restrict__
#endif
namespace maya::qwen::quant::avx2 {
void quantize_q8_0(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT y, int64_t k);
void quantize_q8_1(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT y, int64_t k);
void quantize_q8_K_avx2(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT y, int64_t k);
}  // namespace strata::quant::avx2
namespace maya::qwen::quant::avx512 {
void quantize_q8_0_avx512(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT y, int64_t k);
void quantize_q8_1_avx512(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT y, int64_t k);
void quantize_q8_K_avx512(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT y, int64_t k);
}  // namespace strata::quant::avx512

using namespace maya::qwen::quant;

static float bits_to_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

int main(int argc, char** argv) {
    if (!maya::qwen::quant::caps().avx512) {
        std::printf("skip: this CPU has no AVX-512 (F, DQ, BW, VL)\n");
        return 77;
    }
    const int blocks = argc > 1 ? atoi(argv[1]) : 20000;
    struct K { const char* name; int blk, bytes; void (*oracle)(const float* MAYA_QWEN_RESTRICT, void* MAYA_QWEN_RESTRICT, int64_t); void (*ref)(const float*, void*, int64_t); void (*test)(const float* MAYA_QWEN_RESTRICT, void* MAYA_QWEN_RESTRICT, int64_t); } ks[] = {
        {"q8_0", 32, 34, avx2::quantize_q8_0, quantize_q8_0_ref, avx512::quantize_q8_0_avx512},
        {"q8_1", 32, 36, avx2::quantize_q8_1, quantize_q8_1_ref, avx512::quantize_q8_1_avx512},
        {"q8_K", 256, 292, avx2::quantize_q8_K_avx2, quantize_q8_K_ref, avx512::quantize_q8_K_avx512},
    };
    std::mt19937_64 rng(2112);
    int fail = 0;
    for (const K& k : ks) {
        long bad = 0, bad_ref = 0, total = 0, differ_from_ref = 0, zero_blocks = 0;
        for (int mode = 0; mode < 12; ++mode) {
            const int nblk = blocks;
            const int n = nblk * k.blk;
            std::vector<float> x(n);
            for (int b = 0; b < nblk; ++b) {
                float* xb = &x[(size_t)b * k.blk];
                std::normal_distribution<float> nd(0.f, 1.f);
                const float scale = std::ldexp(1.0f, (int)(rng() % 40) - 20);
                switch (mode) {
                    case 0: for (int i = 0; i < k.blk; ++i) xb[i] = nd(rng) * scale; break;
                    case 1: for (int i = 0; i < k.blk; ++i) xb[i] = nd(rng) * 1e-3f * scale; break;
                    case 2: {   // exact ties: the largest is 127 * s, the others odd multiples of s / 2 (x * id is then k + 0.5 exactly when id * s == 1)
                        const float s = std::ldexp(1.0f, (int)(rng() % 20) - 10);
                        for (int i = 0; i < k.blk; ++i) xb[i] = ((int)(rng() % 255) - 127) * s + ((rng() & 1) ? 0.5f * s : 0.f);
                        xb[rng() % k.blk] = (rng() & 1) ? 127 * s : -127 * s;
                        break;
                    }
                    case 3: for (int i = 0; i < k.blk; ++i) xb[i] = (rng() % 4 == 0) ? nd(rng) : 0.0f; break;
                    case 4: for (int i = 0; i < k.blk; ++i) xb[i] = 0.0f; break;
                    case 5: for (int i = 0; i < k.blk; ++i) xb[i] = (rng() & 1) ? -0.0f : 0.0f; break;
                    case 6: for (int i = 0; i < k.blk; ++i) xb[i] = bits_to_f((uint32_t)(rng() % 0x007fffffu) | ((rng() & 1) ? 0x80000000u : 0u)); break;   // subnormals
                    case 7: { const float v = nd(rng) * scale; for (int i = 0; i < k.blk; ++i) xb[i] = v; break; }                                      // all equal
                    case 8: {   // the largest magnitude occurs twice with different signs
                        for (int i = 0; i < k.blk; ++i) xb[i] = nd(rng) * scale * 0.5f;
                        const float m = 3.0f * scale;
                        const int a = (int)(rng() % k.blk), b2 = (int)(rng() % k.blk);
                        xb[a] = m;
                        xb[b2 == a ? (a + 1) % k.blk : b2] = -m;
                        break;
                    }
                    case 9: for (int i = 0; i < k.blk; ++i) { uint32_t u; do { u = (uint32_t)rng(); } while (((u >> 23) & 255) == 255); xb[i] = bits_to_f(u); if (!std::isfinite(xb[i]) || std::fabs(xb[i]) > 1e37f) xb[i] = nd(rng); } break;   // raw bit patterns
                    case 10: for (int i = 0; i < k.blk; ++i) xb[i] = std::ldexp(nd(rng), (int)(rng() % 60) - 30); break;                                  // wide dynamic range
                    default: for (int i = 0; i < k.blk; ++i) xb[i] = (float)((int)(rng() % 255) - 127) * scale; break;                                     // integers: ties after scaling
                }
            }
            std::vector<uint8_t> a((size_t)nblk * k.bytes, 0xA5), b((size_t)nblk * k.bytes, 0xA5), c((size_t)nblk * k.bytes, 0xA5);
            k.oracle(x.data(), a.data(), n);
            k.test(x.data(), b.data(), n);
            k.ref(x.data(), c.data(), n);
            for (int blk = 0; blk < nblk; ++blk) {
                ++total;
                const uint8_t* pa = &a[(size_t)blk * k.bytes];
                const uint8_t* pb = &b[(size_t)blk * k.bytes];
                // the one intended difference: an all-zero Q8_K block (d == 0, qs == 0) leaves bsums untouched in the Avx2 quantiser, the new one writes zeros
                bool zero_block = false;
                if (k.blk == 256 && std::memcmp(pa, pb, 260) == 0) {
                    zero_block = true;
                    for (int o = 0; o < 260; ++o) zero_block = zero_block && pa[o] == 0;
                    for (int o = 260; o < 292; ++o) zero_block = zero_block && pb[o] == 0;
                    if (zero_block) ++zero_blocks;
                }
                if (!zero_block && std::memcmp(pa, pb, k.bytes)) {
                    if (++bad <= 3) {
                        printf("  %s MISMATCH mode %d block %d, differing byte offsets (oracle/new):", k.name, mode, blk);
                        int shown = 0;
                        for (int o = 0; o < k.bytes && shown < 6; ++o)
                            if (a[(size_t)blk * k.bytes + o] != b[(size_t)blk * k.bytes + o]) {
                                printf(" %d:%02x/%02x", o, a[(size_t)blk * k.bytes + o], b[(size_t)blk * k.bytes + o]);
                                ++shown;
                            }
                        printf("\n");
                    }
                }
                if (std::memcmp(&a[(size_t)blk * k.bytes], &c[(size_t)blk * k.bytes], k.bytes)) ++differ_from_ref;   // (information: the ties rule differs between contracts)
            }
        }
        (void)bad_ref;
        const bool ok = bad == 0;
        printf("%s %-5s %ld blocks: avx512 vs avx2 mismatches %ld (info: avx2 vs generic reference differ in %ld blocks)\n", ok ? "ok  " : "FAIL", k.name, total, bad, differ_from_ref);
        if (!ok) ++fail;
    }
    printf("%s\n", fail ? "FAILED" : "PASSED");
    return fail ? 1 : 0;
}
