// neon_model_q80: candidate float orders for the Q8_0 x Q8_0 dot against the oracle strata::quant::neon::dot_q8_0_q8_0 on random rows (P-8 probing).
// The summation tree (found with neon_probe_q80): blocks in pairs into two accumulators (even / odd block), acc0 + acc1, then a last odd block.
// Unknown: how one term (dw, da, I) is formed and whether it is fused into the accumulator.  form 0: (dw*da)*I, 1: (I*dw)*da, 2: (I*da)*dw.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace maya::qwen::quant::neon {
void dot_q8_0_q8_0(int, float*, const void*, const void*);
}

static float h2f(uint16_t h) {
    __fp16 t;
    std::memcpy(&t, &h, 2);
    return (float)t;
}

static float step(float acc, float dw, float da, float fI, int form, int fused) {
    switch (form) {
        case 0: { const float d = dw * da; return fused ? fmaf(d, fI, acc) : acc + d * fI; }
        case 1: { const float u = fI * dw; return fused ? fmaf(u, da, acc) : acc + u * da; }
        default: { const float u = fI * da; return fused ? fmaf(u, dw, acc) : acc + u * dw; }
    }
}

static float model(const uint8_t* W, const uint8_t* A, int nb, int pf, int pu, int tf, int tu) {
    float acc[2] = {0, 0};
    auto get = [&](int b, float& dw, float& da, float& fI) {
        uint16_t a, c;
        std::memcpy(&a, W + 34 * b, 2);
        std::memcpy(&c, A + 34 * b, 2);
        dw = h2f(a);
        da = h2f(c);
        int I = 0;
        for (int i = 0; i < 32; ++i) I += (int)(int8_t)W[34 * b + 2 + i] * (int)(int8_t)A[34 * b + 2 + i];
        fI = (float)I;
    };
    int b = 0;
    for (; b + 1 < nb; b += 2)
        for (int k = 0; k < 2; ++k) {
            float dw, da, fI;
            get(b + k, dw, da, fI);
            acc[k] = step(acc[k], dw, da, fI, pf, pu);
        }
    float s = acc[0] + acc[1];
    for (; b < nb; ++b) {
        float dw, da, fI;
        get(b, dw, da, fI);
        s = step(s, dw, da, fI, tf, tu);
    }
    return s;
}

int main() {
    std::mt19937_64 rng(11);
    static long bad[3][2][3][2];
    long N = 100000;
    for (long it = 0; it < N; ++it) {
        int nb = 1 + (int)(rng() % 40);
        std::vector<uint8_t> W(34 * nb), A(34 * nb);
        for (auto* p : {&W, &A})
            for (int b = 0; b < nb; ++b) {
                for (int i = 0; i < 32; ++i) (*p)[34 * b + 2 + i] = (uint8_t)rng();
                float f = std::ldexp((float)((int)(rng() % 2001) - 1000) / 997.f, (int)(rng() % 12) - 8);
                __fp16 h = f;
                std::memcpy(&(*p)[34 * b], &h, 2);
            }
        float s = 0;
        maya::qwen::quant::neon::dot_q8_0_q8_0(32 * nb, &s, W.data(), A.data());
        uint32_t us;
        std::memcpy(&us, &s, 4);
        for (int pf = 0; pf < 3; ++pf)
            for (int pu = 0; pu < 2; ++pu)
                for (int tf = 0; tf < 3; ++tf)
                    for (int tu = 0; tu < 2; ++tu) {
                        float m = model(W.data(), A.data(), nb, pf, pu, tf, tu);
                        uint32_t um;
                        std::memcpy(&um, &m, 4);
                        bad[pf][pu][tf][tu] += um != us;
                    }
    }
    for (int pf = 0; pf < 3; ++pf)
        for (int pu = 0; pu < 2; ++pu)
            for (int tf = 0; tf < 3; ++tf)
                for (int tu = 0; tu < 2; ++tu)
                    if (bad[pf][pu][tf][tu] < N / 20)
                        std::printf("pair form %d fused %d, tail form %d fused %d : %ld / %ld rows differ\n", pf, pu, tf, tu, bad[pf][pu][tf][tu], N);
    std::printf("(only variants with < 5%% differing rows are listed)\n");
    return 0;
}
