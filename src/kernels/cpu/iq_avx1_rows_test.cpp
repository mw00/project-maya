// src/kernels/cpu/iq_avx1_rows_test.cpp - the CPU lane's 128-bit rows for a CPU with AVX but not AVX2 (Sandy / Ivy
// Bridge; iq_avx1.cpp: IQ3_S, IQ4_XS, Q5_K, Q4_K, IQ2_XXS, IQ2_S, IQ3_XXS; the block scales through F16C and without
// it) against ggml-cpu's own
// dot, BIT FOR BIT: random blocks at several widths,
// 1 to 16 tokens a call, row ranges that start mid-way over padded rows (the rows outside untouched), block scales at
// their edges (zero, -0, subnormal, the largest F16; Q5_K's min scale too), activations scaled down until the sums are
// subnormal, raw activation bytes with -128 in them, and the GLM lane's split calls (native_gu_rows_split's clamped
// swiglu, native_down_rows_split) as the engine makes them.  One thread, no GPU.  On any other CPU it says so and
// passes (native_rows_exact_test covers the AVX2 / AVX-512 rows there).
//
//   iq_avx1_rows_test                         the checks above
//   iq_avx1_rows_test --pack <dir> [layers]   also every gate / up / down row of experts 0 and n/2 of each layer of a
//                                             native pack (all layers when none are given), 1-4 and 7 tokens
//   iq_avx1_rows_test --rows <file> <offset> <type> <n> <rows>
//                                             also `rows` rows of n values of `type` at a byte offset of a file (e.g. a
//                                             GGUF tensor the pack does not index, as an MTP block's experts)
//   iq_avx1_rows_test --bench                 one thread: each type's rows against ggml-cpu's dot loop (the lane's
//                                             rows before), 1-4 tokens, rows from 1 MB of weights (in the caches: the
//                                             kernels' own speed) and from 128 MB (past the L3: from RAM)
#include "maya/kernels/cpu/expert_layout.hpp"
#include "maya/kernels/cpu/iq_avx1.hpp"
#include "maya/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace cpu = maya::kernels::cpu;

const int kTypes[] = {GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K,
                      GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS};
int failures = 0;

// rows of random blocks: with `edges` every other block's scale (and Q5_K's min scale) an edge value, else small
// normal values
std::vector<uint8_t> rand_rows(int type, int n, int rows, size_t stride, std::mt19937& rng, bool edges) {
    static const uint16_t edge[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x2400, 0xa400, 0x7bff};
    const size_t rb = ggml_row_size((ggml_type) type, n), bb = ggml_type_size((ggml_type) type);
    std::vector<uint8_t> w(stride * (size_t) rows);
    for (auto& b : w) b = (uint8_t) rng();
    std::uniform_real_distribution<float> sc(0.0005f, 0.02f);
    for (int r = 0; r < rows; ++r)
        for (size_t o = 0, k = 0; o < rb; o += bb, ++k) {
            uint8_t* blk = &w[stride * (size_t) r + o];
            const bool e = edges && k % 2 == 0;
            const uint16_t d = e ? edge[(k / 2 + (size_t) r) % 8] : ggml_fp32_to_fp16(sc(rng));
            std::memcpy(blk, &d, 2);
            if (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_K) {
                const uint16_t m = e ? edge[(k / 2 + (size_t) r + 3) % 8] : ggml_fp32_to_fp16(sc(rng));
                std::memcpy(blk + 2, &m, 2);
            }
        }
    return w;
}

// nt Q8_K activations of n values from ggml's quantizer (some outliers); shift: their scales times 2^shift after; raw:
// random bytes instead (-128 included), the 16-value sums made to match them
std::vector<uint8_t> rand_acts(int n, int nt, std::mt19937& rng, int shift = 0, bool raw = false) {
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n), bb = ggml_type_size(GGML_TYPE_Q8_K);
    std::vector<uint8_t> a(ab * (size_t) nt);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) n);
    for (int t = 0; t < nt; ++t) {
        for (auto& v : x) v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) t, n);
    }
    for (size_t o = 0; o < a.size(); o += bb) {
        if (raw) {
            for (int j = 0; j < 256; ++j) a[o + 4 + (size_t) j] = (uint8_t) rng();
            for (int g = 0; g < 16; ++g) {
                int s = 0;
                for (int j = 0; j < 16; ++j) s += (int8_t) a[o + 4 + (size_t) (16 * g + j)];
                const int16_t s16 = (int16_t) s;
                std::memcpy(&a[o + 260 + 2 * (size_t) g], &s16, 2);
            }
        }
        if (shift != 0) {
            float d;
            std::memcpy(&d, &a[o], 4);
            d = std::ldexp(d, shift);
            std::memcpy(&a[o], &d, 4);
        }
    }
    return a;
}

float ggml_dot(int type, int n, const uint8_t* row, const void* act) {
    float s = 0.0f;
    ggml_get_type_traits_cpu((ggml_type) type)->vec_dot(n, &s, 0, row, 0, act, 0, 1);
    return s;
}

// iq128_rows over rows [r0, r1) of `rows` rows at `stride` vs ggml's dot per (row, token); the rows outside the range
// must keep their guard value.  Returns the count of results that differ in any bit.
int compare(int type, const std::vector<uint8_t>& w, int n, int rows, size_t stride, const std::vector<uint8_t>& a,
            int nt, int r0, int r1) {
    constexpr float guard = -12345.25f;
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<const void*> ap((size_t) nt);
    std::vector<float> got((size_t) nt * rows, guard);
    std::vector<float*> op((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        ap[(size_t) t] = a.data() + ab * (size_t) t;
        op[(size_t) t] = got.data() + (size_t) t * rows;
    }
    cpu::iq128_rows(type, w.data(), stride, n, ap.data(), nt, op.data(), r0, r1);
    int bad = 0;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < rows; ++r) {
            const float want = r >= r0 && r < r1 ? ggml_dot(type, n, w.data() + stride * (size_t) r, ap[(size_t) t]) : guard;
            const float g = got[(size_t) t * rows + r];
            if (std::memcmp(&want, &g, sizeof g) != 0) {
                if (bad == 0)
                    std::printf("    first mismatch: %s n %d row %d token %d: ggml %.9g vs %.9g\n",
                                ggml_type_name((ggml_type) type), n, r, t, want, g);
                ++bad;
            }
        }
    return bad;
}

void check_type(int type, std::mt19937& rng) {
    int bad = 0, total = 0;
    for (int n : {256, 2048, 4096, 6144}) {
        const size_t rb = ggml_row_size((ggml_type) type, n);
        for (int nt = 1; nt <= 16; ++nt) {   // whole matrices, normal and edge scales
            for (bool edges : {false, true}) {
                const auto w = rand_rows(type, n, 9, rb, rng, edges);
                bad += compare(type, w, n, 9, rb, rand_acts(n, nt, rng), nt, 0, 9);
                total += 9 * nt;
            }
        }
        for (int nt : {1, 3, 4, 5, 9}) {   // row ranges mid-way over padded rows, empty ranges
            const size_t stride = rb + 48;
            const auto w = rand_rows(type, n, 11, stride, rng, true);
            const auto a = rand_acts(n, nt, rng);
            bad += compare(type, w, n, 11, stride, a, nt, 3, 8);
            bad += compare(type, w, n, 11, stride, a, nt, 5, 5);
            total += 2 * 11 * nt;
        }
        for (int shift : {-96, -112, -120, -128, -136})   // sums down to subnormal
            for (int nt : {1, 2, 5}) {
                const auto w = rand_rows(type, n, 7, rb, rng, false);
                bad += compare(type, w, n, 7, rb, rand_acts(n, nt, rng, shift), nt, 0, 7);
                total += 7 * nt;
            }
        for (int nt : {1, 4, 6}) {   // raw activation bytes, -128 included
            const auto w = rand_rows(type, n, 7, rb, rng, true);
            bad += compare(type, w, n, 7, rb, rand_acts(n, nt, rng, 0, true), nt, 0, 7);
            total += 7 * nt;
        }
    }
    std::printf("  %-7s %6d results, %d differ from ggml-cpu's dot\n", ggml_type_name((ggml_type) type), total, bad);
    if (bad != 0) ++failures;
}

// the lane's split calls with this CPU's default rows (the 128-bit ones here) against ggml's dot and the same
// epilogue (native_gu_rows_split: GLM's clamped swiglu), the rows cut in pieces as the lane cuts them
void check_lane(int gu, int dt, std::mt19937& rng) {
    const int H = 4096, F = 2048;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, dt, H, F, f, err)) {
        std::printf("  lane %s / %s: %s\n", ggml_type_name((ggml_type) gu), ggml_type_name((ggml_type) dt), err.c_str());
        ++failures;
        return;
    }
    const auto gate = rand_rows(gu, H, F, f.gu_row, rng, false), up = rand_rows(gu, H, F, f.gu_row, rng, false),
               down = rand_rows(dt, F, H, f.d_row, rng, false);
    int bad = 0, total = 0;
    const float limit = 10.0f;
    for (int nt : {1, 2, 3, 5}) {
        const auto a = rand_acts(H, nt, rng), h = rand_acts(F, nt, rng);
        std::vector<const void*> ap((size_t) nt), hp((size_t) nt);
        std::vector<float> ff((size_t) nt * F), dn((size_t) nt * H);
        std::vector<float*> fp((size_t) nt), dp((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            ap[(size_t) t] = a.data() + f.act_bytes * (size_t) t;
            hp[(size_t) t] = h.data() + f.h_bytes * (size_t) t;
            fp[(size_t) t] = ff.data() + (size_t) t * F;
            dp[(size_t) t] = dn.data() + (size_t) t * H;
        }
        for (int r0 = 0; r0 < F; r0 += 683)
            cpu::native_gu_rows_split(f, gate.data(), up.data(), ap.data(), nt, fp.data(), r0, std::min(F, r0 + 683), limit);
        for (int r0 = 0; r0 < H; r0 += 1500)
            cpu::native_down_rows_split(f, down.data(), hp.data(), nt, dp.data(), r0, std::min(H, r0 + 1500));
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < F; ++r) {
                float g = ggml_dot(gu, H, gate.data() + f.gu_row * (size_t) r, ap[(size_t) t]);
                float u = ggml_dot(gu, H, up.data() + f.gu_row * (size_t) r, ap[(size_t) t]);
                g = std::fmin(g, limit);
                u = std::fmin(std::fmax(u, -limit), limit);
                const float want = (g / (1.f + std::exp(-g))) * u;
                bad += std::memcmp(&want, &ff[(size_t) t * F + (size_t) r], sizeof want) != 0;
            }
            for (int r = 0; r < H; ++r) {
                const float want = ggml_dot(dt, F, down.data() + f.d_row * (size_t) r, hp[(size_t) t]);
                bad += std::memcmp(&want, &dn[(size_t) t * H + (size_t) r], sizeof want) != 0;
            }
            total += F + H;
        }
    }
    std::printf("  lane    %s gate/up, %s down: %d results, %d differ from ggml-cpu's dot (rows: 1 token %s, more %s)\n",
                ggml_type_name((ggml_type) gu), ggml_type_name((ggml_type) dt), total, bad,
                cpu::native_rows1_exact(gu) && cpu::native_rows1_exact(dt) ? "ours" : "ggml's",
                cpu::native_multi_rows_exact(gu) && cpu::native_multi_rows_exact(dt) ? "ours" : "ggml's");
    if (bad != 0) ++failures;
}

// every gate / up / down row of experts 0 and n_expert / 2 of the pack's layers (all, or the listed ones)
int check_pack(const std::string& pack, const std::vector<int>& want, std::mt19937& rng) {
    std::ifstream ne(pack + "/native_experts.txt");
    if (!ne) {
        std::printf("  pack: no %s/native_experts.txt\n", pack.c_str());
        return 1;
    }
    std::string line, shard0;
    int n_expert = 64, layers = 0;
    long long bad = 0, total = 0;
    while (std::getline(ne, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            const std::string key = "absolute offsets in ";
            const size_t p = line.find(key);
            if (p != std::string::npos) {
                const size_t e = line.find(',', p);
                shard0 = line.substr(p + key.size(), e == std::string::npos ? std::string::npos : e - p - key.size());
            }
            const size_t at = line.find("(n_expert ");
            if (at != std::string::npos) n_expert = std::atoi(line.c_str() + at + 10);
            continue;
        }
        std::istringstream ss(line);
        int l = -1, gu = -1, dt = -1;
        unsigned long long off = 0, blob = 0, go = 0, uo = 0, dof = 0;
        ss >> l >> gu >> dt >> off >> blob >> go >> uo >> dof;
        std::string sh[3];
        ss >> sh[0] >> sh[1] >> sh[2];
        if (!want.empty() && std::find(want.begin(), want.end(), l) == want.end()) continue;
        if (!cpu::iq128_supported(gu) || !cpu::iq128_supported(dt)) {
            std::printf("  pack layer %d: types %d / %d, not ours - skipped\n", l, gu, dt);
            continue;
        }
        // the geometry from the blob: 2 x F x row(gu, H) + H x row(dt, F) == blob for GLM-5.3-Flash's 4096 x 2048,
        // GLM-5.3's 6144 x 2048
        int H = 0, F = 0;
        for (int h : {4096, 6144, 5120, 7168})
            for (int ff : {2048, 1536, 1024, 3072}) {
                const size_t b = 2 * (size_t) ff * ggml_row_size((ggml_type) gu, h) + (size_t) h * ggml_row_size((ggml_type) dt, ff);
                if (b == blob) H = h, F = ff;
            }
        if (H == 0) {
            std::printf("  pack layer %d: blob %llu B fits no known geometry\n", l, blob);
            ++failures;
            continue;
        }
        const size_t gub = ggml_row_size((ggml_type) gu, H) * (size_t) F, dnb = ggml_row_size((ggml_type) dt, F) * (size_t) H;
        const unsigned long long base[3] = {go, uo, dof};
        const size_t bytes[3] = {gub, gub, dnb};
        for (int e : {0, n_expert / 2}) {
            for (int m = 0; m < 3; ++m) {
                const std::string path = pack + "/../" + (!sh[2].empty() ? sh[m] : !sh[0].empty() ? sh[0] : shard0);
                const int fd = open(path.c_str(), O_RDONLY);
                if (fd < 0) {
                    std::printf("  pack: open %s failed\n", path.c_str());
                    return 1;
                }
                std::vector<uint8_t> w(bytes[m]);
                const ssize_t got = pread(fd, w.data(), w.size(), (off_t) (base[m] + (unsigned long long) e * bytes[m]));
                close(fd);
                if (got != (ssize_t) w.size()) {
                    std::printf("  pack: short read in %s\n", path.c_str());
                    return 1;
                }
                const int type = m < 2 ? gu : dt, n = m < 2 ? H : F, rows = m < 2 ? F : H;
                const size_t rb = ggml_row_size((ggml_type) type, n);
                for (int nt : {1, 2, 3, 4, 7}) {
                    bad += compare(type, w, n, rows, rb, rand_acts(n, nt, rng), nt, 0, rows);
                    total += (long long) rows * nt;
                }
            }
        }
        ++layers;
    }
    std::printf("  pack    %d layers, experts 0 and %d: %lld results, %lld differ from ggml-cpu's dot\n", layers,
                n_expert / 2, total, bad);
    if (bad != 0 || layers == 0) ++failures;
    return 0;
}

// one thread: ns a row (one row of n values for nt tokens) of ggml's dot loop (row by row, token by token, as the
// lane's fallback) and of iq128_rows, over rows from ~128 MB of weights; the best of 3 passes each, in turns
void bench(std::mt19937& rng) {
    for (int type : kTypes) {
        const int n = type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q5_K ? 2048 : 4096;   // (Maya-L's down rows: 2048)
        const size_t rb = ggml_row_size((ggml_type) type, n);
        for (size_t mb : {(size_t) 1, (size_t) 128}) {
        const int rows = (int) ((mb << 20) / rb), reps = mb == 1 ? 64 : 1;
        const auto w = rand_rows(type, n, rows, rb, rng, false);
        std::printf("  %-7s n %d, %3zu MB:", ggml_type_name((ggml_type) type), n, mb);
        for (int nt = 1; nt <= 4; ++nt) {
            const auto a = rand_acts(n, nt, rng);
            const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
            std::vector<const void*> ap((size_t) nt);
            std::vector<float> out((size_t) nt * rows);
            std::vector<float*> op((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                ap[(size_t) t] = a.data() + ab * (size_t) t;
                op[(size_t) t] = out.data() + (size_t) t * rows;
            }
            const auto dot = ggml_get_type_traits_cpu((ggml_type) type)->vec_dot;
            double tg = 1e30, to = 1e30;
            for (int it = 0; it < 3; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                for (int q = 0; q < reps; ++q)
                    for (int r = 0; r < rows; ++r)
                        for (int t = 0; t < nt; ++t)
                            dot(n, &op[(size_t) t][r], 0, w.data() + rb * (size_t) r, 0, ap[(size_t) t], 0, 1);
                tg = std::min(tg, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                t0 = std::chrono::steady_clock::now();
                for (int q = 0; q < reps; ++q) cpu::iq128_rows(type, w.data(), rb, n, ap.data(), nt, op.data(), 0, rows);
                to = std::min(to, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            const double per = 1e9 / rows / reps;
            std::printf("  %d: %.0f / %.0f ns (x%.2f)", nt, tg * per, to * per, tg / to);
        }
        std::printf("   (ggml / ours a row)\n");
        }
    }
}

}  // namespace

// `rows` rows of n values of `type` at byte `off` of `path` against ggml's dot, 1-4 and 7 tokens
int check_file_rows(const std::string& path, unsigned long long off, int type, int n, int rows, std::mt19937& rng) {
    if (!cpu::iq128_supported(type) || n <= 0 || n % 256 != 0 || rows <= 0) {
        std::printf("  rows: type %d / n %d / %d rows not ours\n", type, n, rows);
        return 1;
    }
    const size_t rb = ggml_row_size((ggml_type) type, n);
    std::vector<uint8_t> w(rb * (size_t) rows);
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::printf("  rows: open %s failed\n", path.c_str());
        return 1;
    }
    const ssize_t got = pread(fd, w.data(), w.size(), (off_t) off);
    close(fd);
    if (got != (ssize_t) w.size()) {
        std::printf("  rows: short read in %s\n", path.c_str());
        return 1;
    }
    long long bad = 0, total = 0;
    for (int nt : {1, 2, 3, 4, 7}) {
        bad += compare(type, w, n, rows, rb, rand_acts(n, nt, rng), nt, 0, rows);
        total += (long long) rows * nt;
    }
    std::printf("  rows    %s, %d x %d at %llu: %lld results, %lld differ from ggml-cpu's dot\n",
                ggml_type_name((ggml_type) type), rows, n, off, total, bad);
    if (bad != 0) ++failures;
    return 0;
}

int main(int argc, char** argv) {
    ggml_cpu_init();
    std::string pack;
    std::vector<int> layers;
    struct FileRows {
        std::string path;
        unsigned long long off;
        int type, n, rows;
    };
    std::vector<FileRows> file_rows;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--rows" && i + 5 < argc) {
            file_rows.push_back({argv[i + 1], std::strtoull(argv[i + 2], nullptr, 10), std::atoi(argv[i + 3]),
                                 std::atoi(argv[i + 4]), std::atoi(argv[i + 5])});
            i += 5;
        }
        else if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (!pack.empty() && a.find_first_not_of("0123456789") == std::string::npos) layers.push_back(std::atoi(a.c_str()));
        else {
            std::fprintf(stderr, "usage: %s [--pack <dir> [layers...]] [--rows <file> <offset> <type> <n> <rows>]... "
                                 "[--bench]\n", argv[0]);
            return 2;
        }
    }
    if (!cpu::cpu_avx1_ok()) {
        std::printf("iq_avx1_rows_test: this CPU is not one with AVX but without AVX2 - nothing to check\n");
        return 0;
    }
    std::mt19937 rng(20261202);
    std::printf("iq_avx1_rows_test: AVX without AVX2 - the 128-bit rows against ggml-cpu's dot\n");
    if (do_bench) {
        bench(rng);
        return 0;
    }
    for (int f16c : {1, 0}) {   // (the block scales through F16C, and without it as on Sandy Bridge)
        cpu::iq128_set_f16c(f16c != 0);
        std::printf(" block scales %s F16C:\n", f16c ? "with" : "without");
        for (int t : kTypes) check_type(t, rng);
    }
    cpu::iq128_set_f16c(true);
    check_lane(GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, rng);
    check_lane(GGML_TYPE_IQ3_S, GGML_TYPE_Q5_K, rng);
    check_lane(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, rng);   // (an MTP block's experts, GLM-5.3-Flash Maya-L)
    if (!pack.empty() && check_pack(pack, layers, rng) != 0) ++failures;
    for (const FileRows& f : file_rows)
        if (check_file_rows(f.path, f.off, f.type, f.n, f.rows, rng) != 0) ++failures;
    if (failures != 0) {
        std::printf("iq_avx1_rows_test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("iq_avx1_rows_test: all identical\n");
    return 0;
}
