// debugging aid for the Q8_0 probe: which element positions of a block share an integer lane (nb = 2, block 0 live)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace maya::qwen::quant::neon {
void dot_q8_0_q8_0(int, float*, const void*, const void*);
}
static float h2f(uint16_t h) { __fp16 t; std::memcpy(&t, &h, 2); return (float)t; }
static uint16_t f2h(float f) { __fp16 t = f; uint16_t u; std::memcpy(&u, &t, 2); return u; }
static float run(int nb, const uint8_t* W, const uint8_t* A) { float s = 0; maya::qwen::quant::neon::dot_q8_0_q8_0(32 * nb, &s, W, A); return s; }
int main() {
    std::mt19937_64 rng(5);
    int nb = 2;
    // same[i][j]: 1 = single rounding (same lane), 0 = two roundings, -1 undecided
    int vote_s[32][32] = {{0}}, vote_d[32][32] = {{0}};
    for (int i = 0; i < 32; ++i)
        for (int j = i + 1; j < 32; ++j)
            for (int trial = 0; trial < 60; ++trial) {
                uint8_t W[68] = {0}, A[68] = {0};
                uint16_t h = f2h(0.5f + (float)(rng() % 1000) / 1000.f);
                std::memcpy(W, &h, 2);
                h = f2h(0.5f + (float)(rng() % 1000) / 1000.f);
                std::memcpy(A, &h, 2);
                int pi = 1 + (int)(rng() % 127), pj = 1 + (int)(rng() % 127);
                W[2 + i] = (uint8_t)pi; A[2 + i] = (uint8_t)(int8_t)(1 + (int)(rng() % 120)); const int ai = (int8_t)A[2 + i];
                W[2 + j] = (uint8_t)pj; A[2 + j] = (uint8_t)(int8_t)(1 + (int)(rng() % 120)); const int aj = (int8_t)A[2 + j];
                const float D = h2f(*(uint16_t*)W) * h2f(*(uint16_t*)A);
                const float r = run(nb, W, A);
                const float Hs = D * (float)(pi * ai + pj * aj);
                const float Hd = D * (float)(pi * ai) + D * (float)(pj * aj);
                if (Hs != Hd) { vote_s[i][j] += r == Hs; vote_d[i][j] += r == Hd; }
            }
    // print the classes: for each i the set of j in the same lane
    for (int i = 0; i < 32; ++i) {
        std::printf("pos %2d same-lane with:", i);
        for (int j = 0; j < 32; ++j) {
            if (j == i) continue;
            int a = i < j ? i : j, b = i < j ? j : i;
            if (vote_s[a][b] > 0 && vote_d[a][b] == 0) std::printf(" %d", j);
            else if (vote_s[a][b] == 0 && vote_d[a][b] == 0) std::printf(" ?%d", j);
            else if (vote_s[a][b] > 0 && vote_d[a][b] > 0) std::printf(" !%d", j);
        }
        std::printf("\n");
    }
    return 0;
}
