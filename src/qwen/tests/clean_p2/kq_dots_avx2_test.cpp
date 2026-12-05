// kq_dots_avx2_test: every token of the multi-token kernels (src/kernels/cpu/kq_dots_avx2.cpp) against the single-token Avx2 dot of the quant layer, bit for bit,
// for n = 1, 2, 5, 8 tokens (and 3, 4, 6, 7, 9, 13 for the two groupable kernels) and nb = 1, 2, 7, 12 blocks, random rows and activations
// (real quantiser output and raw random bytes, -128 included).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../../src/kernels/cpu/kq_dots_avx2.hpp"
#include "probe_blocks.hpp"
#include "maya/qwen/quant/act.hpp"
#include "maya/qwen/quant/dot.hpp"

using namespace maya::qwen::quant;
namespace kq = maya::qwen::kernels::cpu::kqd;

int main(int argc, char** argv) {
    const long iters = argc > 1 ? atol(argv[1]) : 2000;
    std::mt19937_64 rng(777);
    int fail = 0;
    struct K { const char* name; Type w; int wb, ab, elems; int maxnt; } ks[] = {
        {"q4_K x q8_K", Type::Q4_K, 144, 292, 256, 8},
        {"q5_1 x q8_1", Type::Q5_1, 24, 36, 32, 13},
        {"q8_0 x q8_0", Type::Q8_0, 34, 34, 32, 13},
    };
    const int nts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 13};
    const int nbs[] = {1, 2, 7, 12};
    for (const K& k : ks) {
        const DotKernel* single = dot_kernel(k.w, Arith::Avx2, Isa::Avx2);
        long bad = 0, total = 0;
        for (long it = 0; it < iters; ++it) {
            const int nt = nts[rng() % 10];
            if (nt > k.maxnt) continue;
            const int nb = nbs[rng() % 4];
            const int n = nb * k.elems;
            std::vector<uint8_t> w((size_t)nb * k.wb);
            for (auto& b : w) b = (uint8_t)rng();
            for (int b = 0; b < nb; ++b) {
                put_half(&w[(size_t)b * k.wb], rand_half(rng, -10, 4));
                if (k.w == Type::Q4_K) put_half(&w[(size_t)b * k.wb + 2], rand_half(rng, -10, 4));
                if (k.w == Type::Q5_1) put_half(&w[(size_t)b * k.wb + 2], rand_half(rng, -10, 4));
            }
            std::vector<std::vector<uint8_t>> acts(nt, std::vector<uint8_t>((size_t)nb * k.ab));
            std::vector<const void*> ap(nt);
            for (int t = 0; t < nt; ++t) {
                if (it & 1) {
                    std::vector<float> x(n);
                    std::normal_distribution<float> nd(0.f, 1.f);
                    for (auto& v : x) v = nd(rng);
                    act_kernel(k.w == Type::Q4_K ? Type::Q8_K : (k.w == Type::Q5_1 ? Type::Q8_1 : Type::Q8_0), Arith::Avx2)->fn(x.data(), acts[t].data(), n);
                } else {
                    for (auto& b : acts[t]) b = (uint8_t)rng();
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* p = &acts[t][(size_t)b * k.ab];
                        if (k.w == Type::Q4_K) {
                            const float d = std::ldexp(0.5f + (float)(rng() % 1000) / 1000.f, (int)(rng() % 12) - 12);
                            std::memcpy(p, &d, 4);
                            for (int g = 0; g < 16; ++g) { int16_t s = 0; for (int i = 0; i < 16; ++i) s = (int16_t)(s + (int8_t)p[4 + 16 * g + i]); std::memcpy(p + 260 + 2 * g, &s, 2); }
                        } else {
                            put_half(p, rand_half(rng, -10, 4));
                            if (k.w == Type::Q5_1) put_half(p + 2, rand_half(rng, -10, 4));
                        }
                    }
                }
                ap[t] = acts[t].data();
            }
            std::vector<float> res(nt, 0.f);
            if (k.w == Type::Q4_K) kq::q4k_dot((const block_q4_K*)w.data(), nb, ap.data(), nt, res.data());
            else if (k.w == Type::Q5_1) kq::q5_1_dot_nt((const block_q5_1*)w.data(), nb, ap.data(), nt, res.data());
            else kq::q8_0_dot_nt((const block_q8_0*)w.data(), nb, ap.data(), nt, res.data());
            for (int t = 0; t < nt; ++t) {
                float one = 0;
                single->fn(n, &one, w.data(), ap[t]);
                ++total;
                if (std::memcmp(&one, &res[t], 4) && !(one != one && res[t] != res[t])) {
                    if (++bad <= 3) printf("  %s MISMATCH nt=%d nb=%d token %d: single %.9g (%08x) multi %.9g (%08x)\n", k.name, nt, nb, t, one, *(uint32_t*)&one, res[t], *(uint32_t*)&res[t]);
                }
            }
        }
        printf("%s %-12s %ld token results: %ld mismatches\n", bad ? "FAIL" : "ok  ", k.name, total, bad);
        if (bad) ++fail;
    }
    printf("%s\n", fail ? "FAILED" : "PASSED");
    return fail ? 1 : 0;
}
