// tests/exl3_cpu_amx_test.cpp - MAYA_EXL3_CPU_AMX=1: Intel AMX-BF16 K2=8 (4 bpw) CPU expert kernel
// (rows_k8_amx_fast) against the scalar tier reference (no GPU, no model). Exits 77 (skipped) without Linux AMX-BF16.
#include "maya/kernels/cpu/exl3_cpu.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#define AMX_TEST_X86_LINUX 1
#endif

namespace kc = maya::kernels::cpu;

namespace {

constexpr int kK = 512, kN = 384, kMaxN = 22;
constexpr uint32_t kPoison = 0x7fc0dead;

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 32);
}

void poison(std::vector<float>& v) {
    for (float& f : v) std::memcpy(&f, &kPoison, 4);
}

bool host_has_amx_bf16() {
#if defined(AMX_TEST_X86_LINUX) && defined(SYS_arch_prctl)
    if (kc::exl3_cpu_tier() != 3) return false;
    unsigned r[4] = {0, 0, 0, 0};
    __cpuid_count(0, 0, r[0], r[1], r[2], r[3]);
    if (r[0] < 7) return false;
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
    const bool vbmi2 = ((r[2] >> 6) & 1u) != 0;
    const bool amx = (r[3] & ((1u << 22) | (1u << 24))) == ((1u << 22) | (1u << 24));
    if (!vbmi2 || !amx) return false;
    __cpuid_count(7, 1, r[0], r[1], r[2], r[3]);
    if (((r[0] >> 5) & 1u) == 0) return false;
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;
#else
    return false;
#endif
}

bool check_rel_l2(const char* tag, int n, int c0, int c1, int ks0, int ks1, const float* const* ref,
                  const float* const* got, double& worst_rel) {
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int c = c0; c < c1; ++c) {
            const float r = ref[i][c];
            const float g = got[i][c];
            if (!std::isfinite(g)) {
                std::fprintf(stderr, "FAIL %s n=%d ks=[%d,%d) c=[%d,%d) i=%d c=%d non-finite %f\n",
                             tag, n, ks0, ks1, c0, c1, i, c, (double) g);
                return false;
            }
            const double d = (double) g - (double) r;
            err2 += d * d;
            ref2 += (double) r * (double) r;
        }
    }
    const double rel = std::sqrt(err2 / std::max(1e-30, ref2));
    if (rel > worst_rel) worst_rel = rel;
    if (rel > 5e-3) {
        std::fprintf(stderr, "FAIL %s n=%d ks=[%d,%d) c=[%d,%d) rel_l2=%.6g > 5e-3\n",
                     tag, n, ks0, ks1, c0, c1, rel);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!host_has_amx_bf16()) {
        std::printf("exl3_cpu_amx_test: skipped (Linux x86-64 AMX-BF16 / VBMI2 / tier 3 unavailable)\n");
        return 77;
    }
    const char* env = std::getenv("MAYA_EXL3_CPU_AMX");
    if (env == nullptr || env[0] != '1') {
        std::fprintf(stderr, "FAIL exl3_cpu_amx_test: run with MAYA_EXL3_CPU_AMX=1\n");
        return 1;
    }

    std::vector<uint32_t> tr((size_t) (kK / 16) * (kN / 16) * 4 * 8);
    for (uint32_t& w : tr) w = rnd();
    std::vector<uint16_t> suh(kK, 0x3c00), svh(kN, 0x3c00);
    kc::Exl3Part m;
    m.trellis = tr.data();
    m.suh = suh.data();
    m.svh = svh.data();
    m.k = kK;
    m.n = kN;
    m.k2 = 8;

    std::vector<std::vector<float>> xs(kMaxN, std::vector<float>(kK));
    const float* xp[kMaxN];
    for (int i = 0; i < kMaxN; ++i) {
        for (int k = 0; k < kK; ++k) xs[(size_t) i][(size_t) k] = ((float) ((int) (rnd() & 255u) - 128)) / 64.0f;
        xp[i] = xs[(size_t) i].data();
    }

    std::vector<float> ref_buf((size_t) kMaxN * kN), got_buf((size_t) kMaxN * kN);
    float* rp[kMaxN];
    float* gp[kMaxN];
    for (int i = 0; i < kMaxN; ++i) {
        rp[i] = ref_buf.data() + (size_t) i * kN;
        gp[i] = got_buf.data() + (size_t) i * kN;
    }

    double worst_rel = 0.0;
    const int ks_ranges[][2] = {{0, kK / 16}, {3, kK / 16 - 2}, {5, 6}};
    const int band_ns[] = {1, 5, 6, 8, 13, 16, 22};

    for (const auto& rg : ks_ranges) {
        for (int c0 = 0; c0 < kN; c0 += 128) {
            for (int n : band_ns) {
                std::vector<float> b_ref((size_t) n * 128), b_got((size_t) n * 128);
                poison(b_ref);
                poison(b_got);
                std::vector<float*> brp((size_t) n), bgp((size_t) n);
                for (int i = 0; i < n; ++i) {
                    brp[(size_t) i] = b_ref.data() + (size_t) i * 128;
                    bgp[(size_t) i] = b_got.data() + (size_t) i * 128;
                }
                if (!kc::exl3_cpu_band_acc_on(0, m, xp, n, c0, rg[0], rg[1], brp.data())) return 1;
                kc::exl3_cpu_band_acc_n(m, xp, n, c0, rg[0], rg[1], bgp.data());
                if (!check_rel_l2("band", n, 0, 128, rg[0], rg[1], brp.data(), bgp.data(), worst_rel)) return 1;
            }
        }
    }

    const int row_ns[] = {6, 7, 16, 20};
    const int col_ranges[][2] = {{0, kN}, {16, 112}, {32, kN - 16}};
    for (const auto& rg : ks_ranges) {
        for (int n : row_ns) {
            poison(ref_buf);
            for (int c0 = 0; c0 < kN; c0 += 128) {
                std::vector<float*> crp((size_t) n);
                std::vector<float> tmp((size_t) n * 128);
                for (int i = 0; i < n; ++i) crp[(size_t) i] = tmp.data() + (size_t) i * 128;
                if (!kc::exl3_cpu_band_acc_on(0, m, xp, n, c0, rg[0], rg[1], crp.data())) return 1;
                for (int i = 0; i < n; ++i) std::memcpy(rp[i] + c0, crp[(size_t) i], 128 * sizeof(float));
            }
            for (const auto& cr : col_ranges) {
                poison(got_buf);
                kc::exl3_cpu_rows_acc_cols_n(m, xp, n, rg[0], rg[1], cr[0], cr[1], gp);
                if (!check_rel_l2("rows", n, cr[0], cr[1], rg[0], rg[1], rp, gp, worst_rel)) return 1;
            }
        }
    }

    std::printf("exl3_cpu_amx_test: PASS (worst_rel_l2=%.6g)\n", worst_rel);
    return 0;
}
