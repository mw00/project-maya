// neon_model_k: candidate float orders for the K-quant style dots (q4_K, q5_K, iq4_xs against q8_K) against the oracles (P-8 probing).
// Tree facts (neon_probe_k): q4_K: one sequential float chain; per block the minimum term first, then the main term.  q5_K: per block the two terms
// are combined first, then added to one sequential chain.  iq4_xs: one sequential chain.  Unknown: fused or separately rounded products.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace maya::qwen::quant::neon {
void dot_q4_K_q8_K(int, float*, const void*, const void*);
void dot_q5_K_q8_K(int, float*, const void*, const void*);
void dot_iq4_xs_q8_K(int, float*, const void*, const void*);
}  // namespace strata::quant::neon

static float h2f(uint16_t h) { __fp16 t; std::memcpy(&t, &h, 2); return (float)t; }
static const int8_t KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

struct Blk {   // the integer facts of one block
    float yd, dx, dmin;
    int32_t sumi, summin;
};

static void sc_min(const uint8_t* s, int* sc, int* mn) {
    for (int j = 0; j < 8; ++j) {
        if (j < 4) { sc[j] = s[j] & 63; mn[j] = s[j + 4] & 63; }
        else { sc[j] = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
    }
}

static Blk facts_q45(bool q5, const uint8_t* W, const uint8_t* A) {
    Blk r;
    std::memcpy(&r.yd, A, 4);
    uint16_t d, dm;
    std::memcpy(&d, W, 2);
    std::memcpy(&dm, W + 2, 2);
    r.dx = h2f(d);
    r.dmin = h2f(dm);
    const int8_t* qa = (const int8_t*)(A + 4);
    const int16_t* bs = (const int16_t*)(A + 260);
    int sc[8], mn[8];
    sc_min(W + 4, sc, mn);
    const uint8_t* qh = W + 16;
    const uint8_t* qs = W + (q5 ? 48 : 16);
    r.sumi = 0;
    r.summin = 0;
    for (int j = 0; j < 8; ++j) {
        int I = 0;
        for (int l = 0; l < 32; ++l) {
            const int g = j / 2, h = j % 2;
            const uint8_t byte = qs[32 * g + l];
            int q = h ? (byte >> 4) : (byte & 15);
            if (q5) q += 16 * ((qh[l] >> j) & 1);
            I += q * qa[32 * j + l];
        }
        r.sumi += sc[j] * I;
        r.summin += mn[j] * (bs[2 * j] + bs[2 * j + 1]);
    }
    return r;
}

static Blk facts_iq4xs(const uint8_t* W, const uint8_t* A) {
    Blk r;
    std::memcpy(&r.yd, A, 4);
    uint16_t d, sh;
    std::memcpy(&d, W, 2);
    std::memcpy(&sh, W + 2, 2);
    r.dx = h2f(d);
    r.dmin = 0;
    const int8_t* qa = (const int8_t*)(A + 4);
    r.sumi = 0;
    r.summin = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((W[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        int I = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = W[8 + 16 * ib + j];
            I += KV[q & 15] * qa[32 * ib + j] + KV[q >> 4] * qa[32 * ib + 16 + j];
        }
        r.sumi += (ls - 32) * I;
    }
    return r;
}

int main() {
    std::mt19937_64 rng(77);
    // q4_K: min form (0 sep, 1 fused) x main form (0 sep, 1 fused) x order (0 min first, 1 main first)
    static long bad4[2][2][2], bad5[4][2], badx[2];
    long N = 40000;
    for (long it = 0; it < N; ++it) {
        int nb = 1 + (int)(rng() % 10);
        for (int kind = 0; kind < 3; ++kind) {
            const int wb = kind == 0 ? 144 : (kind == 1 ? 176 : 136);
            std::vector<uint8_t> W((size_t)wb * nb), A((size_t)292 * nb);
            for (int b = 0; b < nb; ++b) {
                uint8_t* w = &W[(size_t)wb * b];
                uint8_t* a = &A[(size_t)292 * b];
                for (int i = 0; i < wb; ++i) w[i] = (uint8_t)rng();
                for (int h = 0; h < 2; ++h) {   // d / dmin (or d only) : moderate finite halves
                    if (kind == 2 && h) break;
                    float f = std::ldexp((float)((int)(rng() % 2001) - 1000) / 997.f, (int)(rng() % 10) - 12);
                    __fp16 hh = f;
                    std::memcpy(w + 2 * h, &hh, 2);
                }
                float yd = std::ldexp((float)((int)(rng() % 2001) - 1000) / 997.f, (int)(rng() % 6) - 4);
                std::memcpy(a, &yd, 4);
                int8_t* qa = (int8_t*)(a + 4);
                for (int i = 0; i < 256; ++i) qa[i] = (int8_t)((int)(rng() % 255) - 127);
                int16_t* bs = (int16_t*)(a + 260);
                for (int t = 0; t < 16; ++t) { int s = 0; for (int i = 0; i < 16; ++i) s += qa[16 * t + i]; bs[t] = (int16_t)s; }
            }
            float s = 0;
            if (kind == 0) maya::qwen::quant::neon::dot_q4_K_q8_K(256 * nb, &s, W.data(), A.data());
            else if (kind == 1) maya::qwen::quant::neon::dot_q5_K_q8_K(256 * nb, &s, W.data(), A.data());
            else maya::qwen::quant::neon::dot_iq4_xs_q8_K(256 * nb, &s, W.data(), A.data());
            uint32_t us;
            std::memcpy(&us, &s, 4);
            auto eq = [&](float m) { uint32_t um; std::memcpy(&um, &m, 4); return um == us; };
            std::vector<Blk> bl;
            for (int b = 0; b < nb; ++b)
                bl.push_back(kind == 2 ? facts_iq4xs(&W[(size_t)wb * b], &A[(size_t)292 * b]) : facts_q45(kind == 1, &W[(size_t)wb * b], &A[(size_t)292 * b]));
            if (kind == 0) {
                for (int mf = 0; mf < 2; ++mf)
                    for (int nf = 0; nf < 2; ++nf)
                        for (int ord = 0; ord < 2; ++ord) {
                            float m = 0;
                            for (const Blk& b : bl) {
                                const float d = b.yd * b.dx, dm = b.yd * b.dmin;
                                auto minstep = [&]() { m = mf ? fmaf(-dm, (float)b.summin, m) : m - dm * (float)b.summin; };
                                auto mainstep = [&]() { m = nf ? fmaf(d, (float)b.sumi, m) : m + d * (float)b.sumi; };
                                if (ord == 0) { minstep(); mainstep(); } else { mainstep(); minstep(); }
                            }
                            bad4[mf][nf][ord] += !eq(m);
                        }
            } else if (kind == 1) {
                for (int form = 0; form < 4; ++form)
                    for (int fs = 0; fs < 2; ++fs) {
                        float m = 0;
                        for (const Blk& b : bl) {
                            const float d = b.yd * b.dx, dm = b.yd * b.dmin;
                            float q;
                            const float pm = dm * (float)b.summin;
                            switch (form) {
                                case 0: q = d * (float)b.sumi - pm; break;
                                case 1: q = fmaf(d, (float)b.sumi, -pm); break;
                                case 2: q = fmaf(-dm, (float)b.summin, d * (float)b.sumi); break;
                                default: q = d * (float)b.sumi + (-dm) * (float)b.summin; break;
                            }
                            m = m + q;
                            (void)fs;
                        }
                        bad5[form][fs] += !eq(m);
                    }
            } else {
                for (int f = 0; f < 2; ++f) {
                    float m = 0;
                    for (const Blk& b : bl) {
                        const float d = b.yd * b.dx;
                        m = f ? fmaf(d, (float)b.sumi, m) : m + d * (float)b.sumi;
                    }
                    badx[f] += !eq(m);
                }
            }
        }
    }
    std::printf("rows per kind: %ld\n", N);
    for (int mf = 0; mf < 2; ++mf) for (int nf = 0; nf < 2; ++nf) for (int ord = 0; ord < 2; ++ord)
        std::printf("q4_K min_fused=%d main_fused=%d order=%s : %ld differ\n", mf, nf, ord ? "main,min" : "min,main", bad4[mf][nf][ord]);
    for (int form = 0; form < 4; ++form) std::printf("q5_K block form %d : %ld differ\n", form, bad5[form][0]);
    for (int f = 0; f < 2; ++f) std::printf("iq4_xs fused=%d : %ld differ\n", f, badx[f]);
    return 0;
}
