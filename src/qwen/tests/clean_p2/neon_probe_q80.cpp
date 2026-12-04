// neon_probe_q80: lane-level float order of the oracle strata::quant::neon::dot_q8_0_q8_0 (P-8 probing).
// Facts found so far (neon_dbg_q80 / FPRev): a pair of blocks is processed together, 4 int32 lanes per block (lane l = element positions 4l..4l+3 and
// 16+4l..16+4l+3); one trailing odd block is a scalar term with the whole block summed as an integer first.  This program scans candidate float orders.
//   term form T: lane value = (dw*da) * float(I_l)                  (T0)   or   (float(I_l) * dw) * da   (T1)
//   accumulate across pairs: acc[k] = acc[k] + term   (unfused)  or  fma(...)  (fused)
//   reduction R: 0 = vaddv(acc0) + vaddv(acc1) with vaddv = (x0+x1)+(x2+x3);  1 = vaddv(acc0 + acc1);  2 = sequential x0+x1+x2+x3 on each then add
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

static float lane_step(float acc, float dw, float da, int I, int T, int fused) {
    const float fI = (float)I;
    if (T == 0) {
        const float d = dw * da;
        return fused ? fmaf(d, fI, acc) : acc + d * fI;
    }
    const float u = fI * dw;
    return fused ? fmaf(u, da, acc) : acc + u * da;
}

static float vaddv(const float* x, int R) {
    if (R == 2) return ((x[0] + x[1]) + x[2]) + x[3];
    return (x[0] + x[1]) + (x[2] + x[3]);
}

static float model(const uint8_t* W, const uint8_t* A, int nb, int T, int fused, int R, int tailT, int tailFused) {
    float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    auto blk = [&](int b, float& dw, float& da, int* I4, int& Itot) {
        uint16_t a, c;
        std::memcpy(&a, W + 34 * b, 2);
        std::memcpy(&c, A + 34 * b, 2);
        dw = h2f(a);
        da = h2f(c);
        Itot = 0;
        for (int l = 0; l < 4; ++l) {
            I4[l] = 0;
            for (int k = 0; k < 4; ++k)
                for (int half = 0; half < 2; ++half) {
                    const int i = 16 * half + 4 * l + k;
                    I4[l] += (int)(int8_t)W[34 * b + 2 + i] * (int)(int8_t)A[34 * b + 2 + i];
                }
            Itot += I4[l];
        }
    };
    int b = 0;
    for (; b + 1 < nb; b += 2)
        for (int k = 0; k < 2; ++k) {
            float dw, da;
            int I4[4], It;
            blk(b + k, dw, da, I4, It);
            for (int l = 0; l < 4; ++l) acc[k][l] = lane_step(acc[k][l], dw, da, I4[l], T, fused);
        }
    float s;
    if (R == 1) {
        float sum[4];
        for (int l = 0; l < 4; ++l) sum[l] = acc[0][l] + acc[1][l];
        s = vaddv(sum, 0);
    } else {
        s = vaddv(acc[0], R) + vaddv(acc[1], R);
    }
    for (; b < nb; ++b) {
        float dw, da;
        int I4[4], It;
        blk(b, dw, da, I4, It);
        s = lane_step(s, dw, da, It, tailT, tailFused);
    }
    return s;
}

int main() {
    std::mt19937_64 rng(11);
    static long bad[2][2][3][2][2];
    long N = 60000;
    for (long it = 0; it < N; ++it) {
        int nb = 1 + (int)(rng() % 12);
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
        for (int T = 0; T < 2; ++T)
            for (int f = 0; f < 2; ++f)
                for (int R = 0; R < 3; ++R)
                    for (int tt = 0; tt < 2; ++tt)
                        for (int tf = 0; tf < 2; ++tf) {
                            float m = model(W.data(), A.data(), nb, T, f, R, tt, tf);
                            uint32_t um;
                            std::memcpy(&um, &m, 4);
                            bad[T][f][R][tt][tf] += um != us;
                        }
    }
    int shown = 0;
    for (int T = 0; T < 2; ++T)
        for (int f = 0; f < 2; ++f)
            for (int R = 0; R < 3; ++R)
                for (int tt = 0; tt < 2; ++tt)
                    for (int tf = 0; tf < 2; ++tf)
                        if (bad[T][f][R][tt][tf] < N / 20) {
                            ++shown;
                            std::printf("T%d fused%d R%d tailT%d tailF%d : %ld / %ld differ\n", T, f, R, tt, tf, bad[T][f][R][tt][tf], N);
                        }
    std::printf("%d variants with < 5%% differing rows\n", shown);
    return 0;
}
