// neon_dot_cmp: the optimised NEON kernels dot_<N>_opt against the in-TU reference kernels dot_<N> (the bit oracles), bit for bit, on random and edge rows.
//   neon_dot_cmp [rows_per_kernel]      exit 0 only when every row of every kernel is identical
// Also checks that the dispatcher's table (dot_kernel) hands out kernels that equal the oracle.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "maya/qwen/quant/dot.hpp"

namespace maya::qwen::quant::neon {
#define DECL(N) void dot_##N(int, float*, const void*, const void*); void dot_##N##_opt(int, float*, const void*, const void*);
DECL(q8_0_q8_0) DECL(q4_K_q8_K) DECL(q5_K_q8_K) DECL(iq4_xs_q8_K)
}  // namespace strata::quant::neon

using namespace maya::qwen::quant;

static std::mt19937_64 rng(20261201);
static bool g_nonfinite = false;   // --nonfinite: half scales / float scales may be inf or NaN

static uint16_t rand_half(int kind) {
    if (g_nonfinite && rng() % 5 == 0) { static const uint16_t nf[] = {0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7d55}; return nf[rng() % 5]; }
    switch (kind) {
        case 0: return (uint16_t)(((rng() % 30 + 1) << 10) | (rng() & 1023)) | (uint16_t)((rng() & 1) << 15);          // any finite normal
        case 1: return (uint16_t)((rng() & 1023) | ((rng() & 1) << 15));                                                 // subnormal or zero
        case 2: return (uint16_t)(0x2800 + (rng() % 0x1400));                                                            // moderate positive
        case 3: return (uint16_t)(0xA800 + (rng() % 0x1400));                                                            // moderate negative
        case 4: return (rng() & 1) ? 0x7bff : 0xfbff;                                                                    // largest finite
        default: return 0;
    }
}
static float rand_float(int kind) {
    if (g_nonfinite && rng() % 5 == 0) { static const float nf[] = {INFINITY, -INFINITY, NAN, -NAN}; return nf[rng() % 4]; }
    switch (kind) {
        case 0: return std::ldexp((float)((int)(rng() % 2001) - 1000) / 997.f, (int)(rng() % 20) - 14);
        case 1: return std::ldexp(1.0f, -140) * (float)(rng() % 100);                                                    // subnormal
        case 2: return 0.0f;
        case 3: return -std::ldexp((float)(rng() % 1000 + 1) / 700.f, (int)(rng() % 10) - 5);
        default: return std::ldexp((float)(rng() % 1000 + 1) / 700.f, (int)(rng() % 40) - 20);
    }
}

struct Kernel {
    const char* name;
    int wbytes, abytes, wblock;
    void (*oracle)(int, float*, const void*, const void*);
    void (*opt)(int, float*, const void*, const void*);
    int nhalf;   // half fields at offset 0 and 2
    bool q8k;
};

static void fill(const Kernel& k, uint8_t* W, uint8_t* A, int nb, int wmode, int amode, bool bs_consistent) {
    for (int b = 0; b < nb; ++b) {
        uint8_t* w = W + (size_t)k.wbytes * b;
        uint8_t* a = A + (size_t)k.abytes * b;
        for (int i = 0; i < k.wbytes; ++i) w[i] = (uint8_t)rng();
        if (wmode == 1) std::memset(w, 0xFF, k.wbytes);
        if (wmode == 2) std::memset(w, 0x00, k.wbytes);
        if (wmode == 3) for (int i = 0; i < k.wbytes; ++i) w[i] = (rng() & 1) ? 0xFF : 0x00;
        for (int h = 0; h < k.nhalf; ++h) {
            const uint16_t v = rand_half((int)(rng() % 6));
            std::memcpy(w + 2 * h, &v, 2);
        }
        if (k.q8k) {
            const float yd = rand_float((int)(rng() % 6));
            std::memcpy(a, &yd, 4);
            int8_t* qa = (int8_t*)(a + 4);
            for (int i = 0; i < 256; ++i) {
                switch (amode) {
                    case 0: qa[i] = (int8_t)((int)(rng() % 255) - 127); break;
                    case 1: qa[i] = (rng() & 1) ? 127 : -127; break;
                    case 2: qa[i] = (int8_t)(rng() & 1 ? -128 : 127); break;
                    case 3: qa[i] = 0; break;
                    default: qa[i] = (int8_t)(rng() % 3 - 1); break;
                }
            }
            int16_t* bs = (int16_t*)(a + 260);
            for (int t = 0; t < 16; ++t) {
                int s = 0;
                for (int i = 0; i < 16; ++i) s += qa[16 * t + i];
                bs[t] = bs_consistent ? (int16_t)s : (int16_t)(rng() % 4001 - 2000);
            }
        } else {
            const uint16_t d = rand_half((int)(rng() % 6));
            std::memcpy(a, &d, 2);
            int8_t* qa = (int8_t*)(a + 2);
            for (int i = 0; i < 32; ++i) {
                switch (amode) {
                    case 0: qa[i] = (int8_t)((int)(rng() % 255) - 127); break;
                    case 1: qa[i] = (rng() & 1) ? 127 : -127; break;
                    case 2: qa[i] = (int8_t)(rng() & 1 ? -128 : 127); break;
                    case 3: qa[i] = 0; break;
                    default: qa[i] = (int8_t)(rng() % 3 - 1); break;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    const long rows = argc > 1 ? std::atol(argv[1]) : 1200000;
    for (int i = 2; i < argc; ++i) if (!std::strcmp(argv[i], "--nonfinite")) g_nonfinite = true;
    const Kernel ks[] = {
        {"q8_0_q8_0", 34, 34, 32, neon::dot_q8_0_q8_0, neon::dot_q8_0_q8_0_opt, 1, false},
        {"q4_K_q8_K", 144, 292, 256, neon::dot_q4_K_q8_K, neon::dot_q4_K_q8_K_opt, 2, true},
        {"q5_K_q8_K", 176, 292, 256, neon::dot_q5_K_q8_K, neon::dot_q5_K_q8_K_opt, 2, true},
        {"iq4_xs_q8_K", 136, 292, 256, neon::dot_iq4_xs_q8_K, neon::dot_iq4_xs_q8_K_opt, 1, true},
    };
    int failures = 0;
    for (const Kernel& k : ks) {
        long bad = 0, nan_both = 0, n_total = 0;
        for (long it = 0; it < rows; ++it) {
            const int nb = (it % 50 == 0) ? 1 + (int)(rng() % 64) : 1 + (int)(rng() % 8);
            std::vector<uint8_t> W((size_t)k.wbytes * nb), A((size_t)k.abytes * nb);
            const int wmode = (it % 20 == 7) ? 1 + (int)(rng() % 3) : 0;
            fill(k, W.data(), A.data(), nb, wmode, (int)(rng() % 5), (it % 9) != 4);
            float a = 1234.5f, b = 5432.1f;
            k.oracle(nb * k.wblock, &a, W.data(), A.data());
            k.opt(nb * k.wblock, &b, W.data(), A.data());
            uint32_t ua, ub;
            std::memcpy(&ua, &a, 4);
            std::memcpy(&ub, &b, 4);
            ++n_total;
            if (ua != ub) {
                if (a != a && b != b) { ++nan_both; continue; }   // both NaN (payload may differ)
                if (++bad <= 3) std::printf("  MISMATCH %s nb=%d wmode=%d: oracle %a (%08x) opt %a (%08x)\n", k.name, nb, wmode, a, ua, b, ub);
            }
        }
        std::printf("%s %-12s %ld rows: %ld mismatches (%ld NaN-vs-NaN)\n", bad ? "FAIL" : "ok  ", k.name, n_total, bad, nan_both);
        if (bad) ++failures;
        // the dispatcher hands out kernels that equal the oracle
        const DotKernel* dk = nullptr;
        const Type wt = k.name[0] == 'q' && k.name[1] == '8' ? Type::Q8_0 : (k.name[1] == '4' ? Type::Q4_K : (k.name[1] == '5' ? Type::Q5_K : Type::IQ4_XS));
        dk = dot_kernel(wt, Arith::Neon, Isa::Neon);
        if (!dk || !dk->fn) { std::printf("FAIL dispatcher gives no NEON kernel for %s\n", k.name); ++failures; continue; }
        std::vector<uint8_t> W((size_t)k.wbytes * 3), A((size_t)k.abytes * 3);
        long dbad = 0;
        for (int t = 0; t < 2000; ++t) {
            fill(k, W.data(), A.data(), 3, 0, (int)(rng() % 5), true);
            float a = 0, b = 0;
            k.oracle(3 * k.wblock, &a, W.data(), A.data());
            dk->fn(3 * k.wblock, &b, W.data(), A.data());
            dbad += std::memcmp(&a, &b, 4) != 0 && !(a != a && b != b);
        }
        std::printf("%s dispatcher kernel \"%s\" equals the oracle (%ld / 2000 differ)\n", dbad ? "FAIL" : "ok  ", dk->name, dbad);
        if (dbad) ++failures;
    }
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
