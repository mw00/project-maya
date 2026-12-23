// tests/ds4_iq2v_rows_test.cpp - the CPU lane's IQ2_XXS / IQ2_S rows: the Zen 3 AVX2 form (form 4 / 14: one index
// load a chunk for its four indices, the grid's four entries by scalar table loads built with
// _mm256_set_epi64x; src/kernels/cpu/iq2v_rows.cpp, src/kernels/cpu/iq2v_avx2.inc IQ2A_GR) against form 1 / 11 and
// against ggml-cpu's dot, bit for bit.  One thread, no GPU.  Exits 77 where the CPU has no AVX2 + FMA (the forms'
// instruction set), or outside x86-64.
//
//   ds4_iq2v_rows_test   IQ2_XXS rows(4) against rows(1), IQ2_S rows(14) against rows(11), and both against ggml's
//                        vec_dot, over random blocks at the experts' widths (256..5120 values), 1..8 tokens a call
//                        (rows() runs 4 tokens a pass), whole matrices and ranges that start mid-way, edge scales.
#include "maya/kernels/cpu/iq2v_rows.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace iq2v = maya::kernels::cpu::iq2v;

namespace {

const float kUntouched = -7.0f;

// AVX2 + FMA with the OS saving the YMM state (ds4_lane_parity.cpp's cpu_avx2, ds4_iq_cpu.cpp's iq_isa)
bool cpu_avx2_fma() {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, 0);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0);
    if (r[0] < 7) return false;
    cpuid(1);
    if (!((r[2] >> 12) & 1u) || !((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return false;   // FMA, OSXSAVE, AVX
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0x6) != 0x6) return false;
    cpuid(7);
    return (r[1] >> 5) & 1u;
#else
    return false;
#endif
}

void put_scale(uint8_t* blk, uint16_t d) { std::memcpy(blk, &d, 2); }   // (the F16 scale first)

// rows of random blocks: every other block's scale one of the edge values, the rest small normal values
std::vector<uint8_t> rand_rows(int type, int n, int rows, std::mt19937& rng) {
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x2400, 0xa400, 0x7bff};
    const size_t rb = ggml_row_size((ggml_type) type, n), bb = ggml_type_size((ggml_type) type);
    std::vector<uint8_t> w(rb * (size_t) rows);
    for (auto& b : w) b = (uint8_t) rng();
    std::uniform_real_distribution<float> sc(0.0005f, 0.02f);
    for (size_t o = 0, k = 0; o < w.size(); o += bb, ++k)
        put_scale(&w[o], k % 2 == 0 ? edge[(k / 2) % 8] : ggml_fp32_to_fp16(sc(rng)));
    return w;
}

// nt tokens of n values as Q8_K (ggml's quantizer), some with outliers
std::vector<uint8_t> rand_acts(int n, int nt, std::mt19937& rng) {
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> a(ab * (size_t) nt);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) n);
    for (int t = 0; t < nt; ++t) {
        for (auto& v : x) v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f) * (t % 3 == 2 ? 30.0f : 1.0f);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) t, n);
    }
    return a;
}

float dot(int type, int n, const uint8_t* row, const void* act) {
    float s = 0.0f;
    ggml_get_type_traits_cpu((ggml_type) type)->vec_dot(n, &s, 0, row, 0, act, 0, 1);
    return s;
}

// rows [r0, r1) of `rows` rows, nt tokens: base form and new form bit for bit, the new form (and the base inside the
// range) against ggml-cpu's dot; results outside [r0, r1) stay untouched
int check_forms(int type, int base, int form, int n, int rows, int nt, int r0, int r1, std::mt19937& rng) {
    const auto w = rand_rows(type, n, rows, rng);
    const auto a = rand_acts(n, nt, rng);
    const size_t rb = ggml_row_size((ggml_type) type, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<const void*> ap((size_t) nt);
    std::vector<float> gb((size_t) nt * rows, kUntouched), gf((size_t) nt * rows, kUntouched);
    std::vector<float*> opb((size_t) nt), opf((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        ap[(size_t) t] = a.data() + ab * (size_t) t;
        // (rows() writes out[t][r - r0]; the offset passes the destination's row r0 as index 0)
        opb[(size_t) t] = gb.data() + (size_t) t * rows + r0;
        opf[(size_t) t] = gf.data() + (size_t) t * rows + r0;
    }
    iq2v::rows(base, w.data(), rb, n, ap.data(), nt, opb.data(), r0, r1);
    iq2v::rows(form, w.data(), rb, n, ap.data(), nt, opf.data(), r0, r1);
    int bad = 0;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < rows; ++r) {
            const float b = gb[(size_t) t * rows + r], f = gf[(size_t) t * rows + r];
            const bool in = r >= r0 && r < r1;
            const float want = in ? dot(type, n, w.data() + (size_t) r * rb, ap[(size_t) t]) : kUntouched;
            if (std::memcmp(&b, &f, 4) != 0 && bad++ < 4)
                std::printf("  %s rows(%d) vs rows(%d) nt=%d token %d row %d: %.9g, %.9g\n",
                            ggml_type_name((ggml_type) type), form, base, nt, t, r, f, b);
            if (std::memcmp(&f, &want, 4) != 0 && bad++ < 4)
                std::printf("  %s rows(%d) nt=%d token %d row %d: %.9g, ggml %.9g\n",
                            ggml_type_name((ggml_type) type), form, nt, t, r, f, want);
            if (in && std::memcmp(&b, &want, 4) != 0 && bad++ < 4)
                std::printf("  %s rows(%d) nt=%d token %d row %d: %.9g, ggml %.9g\n",
                            ggml_type_name((ggml_type) type), base, nt, t, r, b, want);
        }
    return bad;
}

}  // namespace

int main() {
    ggml_cpu_init();
    if (!cpu_avx2_fma()) {
        std::printf("ds4_iq2v_rows_test: skip, CPU has no AVX2 + FMA (forms 4 / 14 need it)\n");
        return 77;
    }
    std::printf("ds4_iq2v_rows_test: AVX2 + FMA yes, vnni_form() %d\n", (int) iq2v::vnni_form());
    struct Case {
        int type, base, form;
        const char* name;
    };
    const Case cases[] = {
        {GGML_TYPE_IQ2_XXS, 1, 4, "IQ2_XXS rows(4) vs rows(1)"},
        {GGML_TYPE_IQ2_S, 11, 14, "IQ2_S rows(14) vs rows(11)"},
    };
    std::mt19937 rng(20261223u);
    int bad = 0, total = 0;
    for (const Case& c : cases) {
        int tb = 0, tc = 0;
        for (int n : {256, 2048, 2304, 4096, 5120})
            for (int nt : {1, 2, 3, 4, 5, 6, 8}) {
                tb += check_forms(c.type, c.base, c.form, n, 17, nt, 0, 17, rng);   // whole matrix
                tb += check_forms(c.type, c.base, c.form, n, 23, nt, 5, 19, rng);   // a range mid-way
                tc += 2;
            }
        std::printf("  %s: %d cases, %d results differ\n", c.name, tc, tb);
        bad += tb;
        total += tc;
    }
    std::printf("ds4_iq2v_rows_test: %d cases, %d results differ - %s\n", total, bad, bad == 0 ? "OK" : "FAILED");
    return bad == 0 ? 0 : 1;
}
