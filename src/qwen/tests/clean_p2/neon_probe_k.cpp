// neon_probe_k: block-level float summation tree of the oracle K-quant style dots (q4_K, q5_K, iq4_xs against q8_K) by probing, P-8.
// Leaves: the main term of each block (d * sum scale_j * I_j), and for q4_K / q5_K the minimum term of each block (dmin * sum m_j * bsums_j).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "neon_fprev.hpp"

namespace maya::qwen::quant::neon {
void dot_q4_K_q8_K(int, float*, const void*, const void*);
void dot_q5_K_q8_K(int, float*, const void*, const void*);
void dot_iq4_xs_q8_K(int, float*, const void*, const void*);
}  // namespace strata::quant::neon

static uint16_t half_pow2(int k) { return (uint16_t)((k + 15) << 10); }   // 2^k, k in -14..15
static uint16_t half_of(double v) {                                       // v = +-2^k, k in -24..15 (subnormal halves for k < -14)
    uint16_t sign = v < 0 ? 0x8000 : 0;
    double a = std::fabs(v);
    int k = (int)std::lround(std::log2(a));
    if (k >= -14) return sign | half_pow2(k);
    return sign | (uint16_t)(1u << (k + 24));
}

enum Kind { Q4K, Q5K, IQ4XS };
struct Geo { int wbytes; };
static const int ABYTES = 292;

// write block b's leaves: main value vm, min value vn (0 = none)
static void set_leaf(Kind k, uint8_t* W, uint8_t* A, double vm, double vn) {
    const int wbytes = k == Q4K ? 144 : (k == Q5K ? 176 : 136);
    std::memset(W, 0, wbytes);
    std::memset(A, 0, ABYTES);
    const double am = std::fabs(vm), an = std::fabs(vn);
    const bool big = am > 2.0 || an > 2.0;
    const float yd = big ? 32768.0f : 1.0f;
    std::memcpy(A, &yd, 4);
    int8_t* qa = (int8_t*)(A + 4);
    int16_t* bs = (int16_t*)(A + 260);
    if (am > 0) {   // main: act q[0] = sign, weight element 0 = 1, scale 1
        qa[0] = vm < 0 ? -1 : 1;
        const uint16_t d = half_of(am / yd);
        if (k == IQ4XS) {
            std::memcpy(W, &d, 2);
            W[4] = 1;                    // scales_l[0] low nibble = 1
            const uint16_t sh = 2;       // scales_h bits 0..1 = 2  ->  ls = 33, dl = d * 1
            std::memcpy(W + 2, &sh, 2);
            W[8] = 8;                    // qs[0] low nibble 8 -> kvalue 1 (element 0)
        } else {
            std::memcpy(W, &d, 2);
            W[4] = 1;                    // sc_0 = 1
            if (k == Q4K) W[16] = 1;     // element 0 = 1
            else W[48] = 1;
        }
    }
    if (an > 0 && k != IQ4XS) {   // min: -dmin * m_0 * (bsums[0]) with m_0 = 1 ; wanted +-an
        const uint16_t dm = half_of(an / yd);
        std::memcpy(W + 2, &dm, 2);
        W[8] = (uint8_t)(W[8] | 1);   // m_0 = low 6 bits of scales[4] (byte 8 of the block)
        bs[0] = vn < 0 ? 1 : -1;      // the term is -dmin*m*bsum
    }
}

int main() {
    using namespace maya::qwen::quant::neon;
    struct K { const char* name; Kind kind; void (*fn)(int, float*, const void*, const void*); int wbytes; bool has_min; };
    const K ks[] = {{"q4_K", Q4K, dot_q4_K_q8_K, 144, true}, {"q5_K", Q5K, dot_q5_K_q8_K, 176, true}, {"iq4_xs", IQ4XS, dot_iq4_xs_q8_K, 136, false}};
    for (const K& k : ks) {
        for (int nb : {1, 2, 3, 4, 5, 6}) {
            for (int with_min = 0; with_min < (k.has_min ? 2 : 1); ++with_min) {
                // leaves: main of every block, then (with_min) min of every block
                const int n = nb * (with_min ? 2 : 1);
                fprev::Runner run = [&](const std::vector<float>& v) {
                    std::vector<uint8_t> W((size_t)k.wbytes * nb), A((size_t)ABYTES * nb);
                    for (int b = 0; b < nb; ++b) set_leaf(k.kind, &W[(size_t)k.wbytes * b], &A[(size_t)ABYTES * b], v[b], with_min ? v[nb + b] : 0.0);
                    float s = 0;
                    k.fn(256 * nb, &s, W.data(), A.data());
                    return s;
                };
                std::string t = n >= 2 ? fprev::tree_of(n, run) : std::string("0");
                std::printf("%-7s nb=%d %s: %s%s\n", k.name, nb, with_min ? "main+min" : "main    ", t.c_str(), with_min ? "   (leaves nb..2nb-1 are the min terms)" : "");
            }
        }
    }
    return 0;
}
