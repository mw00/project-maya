// tests/ds4_lane_bench.cpp - the CPU lane's time for one routed expert of DeepSeek-V4.1-Flash, by format, as maya-ds4's
// PCIe lane times it at load (ds4_model.cu's lane_time): calls of 1 and 3 experts of one token - each call's gate / up
// rows in 64-row jobs on a pool of the physical cores (the caller helping), then its down rows, as cpu_experts_mx /
// cpu_experts_iq run them - the experts in turn from more than the caches hold; an expert's time c and a call's oc
// (the faster of 5 rounds, each the median of 4 calls).  Then the stream lane's read into pinned memory (a memcpy of an
// expert, 1 and 2 threads), and for a GPU on a link of --link GB/s the split the lane would plan (ds4_pcie.hpp: of n
// picks in RAM, how many it streams) - for a PC whose GPU cannot run the engine, what its CPU side would give.
// --check instead: each low-bit format's expert on the CPU lane against a double reference (no GPU needed).
//
//   ds4_lane_bench [--threads N] [--formats mxfp4,iq2_xxs,iq2_s] (also iq3_xxs, iq3_s, iq1_s, iq1_m, iq2_xs) [--experts 24] [--link 12] [--gpu-ms 0.03]
#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_pcie.hpp"
#include "../src/ds4/ds4_pool.hpp"
#include "maya/kernels/cpu/native_expert.hpp"   // (--check: whether the exact rows passed their ggml check)

#include "ggml.h"   // (--check: ggml's dequantize_row_* for the reference)

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <sched.h>
#endif

namespace gg = maya::ds4::gguf;
namespace pcie = maya::ds4::pcie;
using maya::ds4::Pool;

namespace {

constexpr int E = 5120, FF = 2304, RB = 64;
constexpr float kLim = 10.0f;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint16_t f2h(float f) {   // (normal values only: the blocks' scales)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    const uint32_t m = (u >> 13) & 0x3ffu;
    return (uint16_t) (s | (uint32_t) std::max(1, std::min(30, e)) << 10 | m);
}

struct Fmt {
    std::string name;
    int tg = 0, td = 0;   // ggml types: gate / up, down (0: MXFP4)
    size_t gr = 0, dr = 0, blob = 0;   // a gate row's bytes, a down row's, an expert's
    gg::IqCpu iq;
};

// experts of a format in anonymous memory, random blocks with weights' scales
struct Experts {
    Fmt f;
    int n = 0;
    std::vector<uint8_t> mem;
    const uint8_t* mat(int e, int r) const {
        const size_t g = (size_t) FF * f.gr;
        return mem.data() + (size_t) e * f.blob + (r == 0 ? 0 : r == 1 ? g : 2 * g);
    }
};

void fill(Experts& X, uint64_t seed) {
    std::mt19937_64 rng(seed);
    X.mem.resize((size_t) X.n * X.f.blob);
    for (auto& v : X.mem) v = (uint8_t) (rng() & 0xff);
    for (int e = 0; e < X.n; ++e)
        for (int r = 0; r < 3; ++r) {
            uint8_t* m = const_cast<uint8_t*>(X.mat(e, r));
            const int rows = r < 2 ? FF : E, k = r < 2 ? E : FF;
            const size_t rb = r < 2 ? X.f.gr : X.f.dr;
            const int t = r < 2 ? X.f.tg : X.f.td;
            if (t == 0) {   // MXFP4: an E8M0 scale a 17-byte block
                for (size_t b = 0; b + 17 <= (size_t) rows * rb; b += 17) m[b] = (uint8_t) (114 + rng() % 9);
            } else {        // the i-quants: an F16 d first in each 256-value block (IQ1_M: in its 4 scale words' top nibbles)
                const size_t bb = rb / (size_t) (k / 256);
                for (size_t b = 0; b + bb <= (size_t) rows * rb; b += bb) {
                    const uint16_t h = f2h(0.001f + 0.002f * (float) (rng() % 1000) / 1000.0f);
                    if (t == 29)
                        for (int i = 0; i < 4; ++i) {
                            uint16_t sw;
                            std::memcpy(&sw, m + b + 48 + 2 * i, 2);
                            sw = (uint16_t) ((sw & 0x0FFFu) | (((h >> (4 * i)) & 0xFu) << 12));
                            std::memcpy(m + b + 48 + 2 * i, &sw, 2);
                        }
                    else std::memcpy(m + b, &h, 2);
                }
            }
        }
}

// one call of the CPU lane: n experts (e0, e0 + 1, ..) of one token x - cpu_experts_mx / cpu_experts_iq's jobs
double g_tgu = 0, g_tdn = 0, g_tq = 0;   // (--loop-ms: the phases' time)
// (LANE_PHASES) g_k: the layer kind now (0 outer, 1 main); steps 0 x quant, 1 gate/up, 2 h quant, 3 down
bool g_ph = std::getenv("LANE_PHASES") != nullptr;
int g_k = 0;
double g_wall[2][4] = {}, g_busy[2][4][128] = {};
std::atomic<int> g_tid_next{0};
double g_st[2][4] = {}, g_en[2][4] = {}, g_fs[128], g_le[128];
int g_cid[128], g_call = 0;
inline void job_mark(int t, double j0, double j1) {
    if (g_cid[t] != g_call) { g_cid[t] = g_call; g_fs[t] = j0; }
    g_le[t] = j1;
}
inline void step_end(int p, double t0, double t1) {   // (after a pool step: its threads' first starts and last end)
    double fs = t0, le = t0;
    for (int t = 0; t < 128; ++t)
        if (g_cid[t] == g_call) { fs = std::max(fs, g_fs[t]); le = std::max(le, g_le[t]); }
    g_st[g_k][p] += fs - t0;
    g_en[g_k][p] += t1 - le;
    ++g_call;
}
inline int tid() {
    thread_local int t = g_tid_next.fetch_add(1);
    return t < 128 ? t : 127;
}
int env_int(const char* n, int d) {
    const char* v = std::getenv(n);
    return v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : d;
}
struct Lane {
    Pool* pool = nullptr;
    std::vector<uint8_t> xq, hq;
    std::vector<float> h, y;
    void call(const Experts& X, int e0, int n, const float* x) {
        const int GB = (FF + RB - 1) / RB, DB = (E + RB - 1) / RB;
        const Fmt& f = X.f;
        const bool mx = f.tg == 0;
        h.resize((size_t) 8 * FF);
        y.resize((size_t) 8 * E);
        if (mx) {
            const size_t xa = gg::mx_act_bytes(E), ha = gg::mx_act_bytes(FF);
            xq.resize(xa);
            hq.resize((size_t) 8 * ha);
            gg::mx_quant(x, E, xq.data());
            std::function<void(int)> gu = [&](int j) {
                const int e = (e0 + j / GB) % X.n, s = j / GB, r0 = (j % GB) * RB, r1 = std::min(FF, r0 + RB);
                const void* ap[1] = {xq.data()};
                float yg[RB], yu[RB];
                float* gp[1] = {yg};
                float* up[1] = {yu};
                gg::mx_rows(X.mat(e, 0), f.gr, E, r0, r1, ap, 1, gp);
                gg::mx_rows(X.mat(e, 1), f.gr, E, r0, r1, ap, 1, up);
                for (int r = r0; r < r1; ++r) {
                    const float gv = std::min(yg[r - r0], kLim), uv = std::min(std::max(yu[r - r0], -kLim), kLim);
                    yg[r - r0] = gv / (1.0f + std::exp(-gv)) * uv;
                }
                gg::mx_quant_blocks(yg, r0 / 32, r1 / 32, hq.data() + (size_t) s * ha, FF);
            };
            pool->run(n * GB, gu);
            std::function<void(int)> dn = [&](int j) {
                const int e = (e0 + j / DB) % X.n, s = j / DB, r0 = (j % DB) * RB, r1 = std::min(E, r0 + RB);
                const void* ap[1] = {hq.data() + (size_t) s * ha};
                float* yp[1] = {y.data() + (size_t) s * E + r0};
                gg::mx_rows(X.mat(e, 2), f.dr, FF, r0, r1, ap, 1, yp);
            };
            pool->run(n * DB, dn);
            return;
        }
        static const int RBG = env_int("LANE_RB_GU", RB), RBD = env_int("LANE_RB_DN", RB);
        const int GBi = (FF + RBG - 1) / RBG, DBi = (E + RBD - 1) / RBD;
        xq.resize((size_t) E * 4);
        hq.resize((size_t) 8 * E * 4);
        const double tq0 = now_ms();
        gg::iq_cpu_quant(f.iq.gu_act, x, E, xq.data());
        g_tq += now_ms() - tq0;
        if (g_ph) g_wall[g_k][0] += now_ms() - tq0;
        std::function<void(int)> gu = [&](int j) {
            const double j0 = g_ph ? now_ms() : 0;
            const int e = (e0 + j / GBi) % X.n, s = j / GBi, r0 = (j % GBi) * RBG, r1 = std::min(FF, r0 + RBG);
            const void* ap[1] = {xq.data()};
            float* hp[1] = {h.data() + (size_t) s * FF};
            gg::iq_cpu_gate_up(f.iq, X.mat(e, 0), X.mat(e, 1), ap, 1, hp, r0, r1, kLim);
            if (g_ph) { const double j1 = now_ms(); const int t = tid(); g_busy[g_k][1][t] += j1 - j0; job_mark(t, j0, j1); }
        };
        const double tg0 = now_ms();
        pool->run(n * GBi, gu);
        g_tgu += now_ms() - tg0;
        if (g_ph) { const double t1 = now_ms(); g_wall[g_k][1] += t1 - tg0; step_end(1, tg0, t1); }
        const double tq1 = now_ms();
        for (int s = 0; s < n; ++s) gg::iq_cpu_quant(f.iq.d_act, h.data() + (size_t) s * FF, FF, hq.data() + (size_t) s * E * 4);
        g_tq += now_ms() - tq1;
        if (g_ph) g_wall[g_k][2] += now_ms() - tq1;
        std::function<void(int)> dn = [&](int j) {
            const double j0 = g_ph ? now_ms() : 0;
            const int e = (e0 + j / DBi) % X.n, s = j / DBi, r0 = (j % DBi) * RBD, r1 = std::min(E, r0 + RBD);
            const void* hp[1] = {hq.data() + (size_t) s * E * 4};
            float* yp[1] = {y.data() + (size_t) s * E};
            gg::iq_cpu_down(f.iq, X.mat(e, 2), hp, 1, yp, r0, r1);
            if (g_ph) { const double j1 = now_ms(); const int t = tid(); g_busy[g_k][3][t] += j1 - j0; job_mark(t, j0, j1); }
        };
        const double td0 = now_ms();
        pool->run(n * DBi, dn);
        g_tdn += now_ms() - td0;
        if (g_ph) { const double t1 = now_ms(); g_wall[g_k][3] += t1 - td0; step_end(3, td0, t1); }
    }
};

// --check: a low-bit format's expert on the CPU lane (one token, gate / up then down, the pool's jobs) against a double
// reference on the Q8_K values the lane took (block_q8_K: F32 d, int8 qs[256], int16 bsums[16]) and ggml's own
// dequantize_row_* weights - the largest difference relative to the largest output; a CPU-only test (no GPU)
bool check_fmt(Lane& ln, const Experts& X, const float* x) {
    ln.call(X, 0, 1, x);
    auto q8k = [](const uint8_t* q, int k) {
        std::vector<double> v((size_t) k);
        for (int b = 0; b < k / 256; ++b) {
            float d;
            std::memcpy(&d, q + (size_t) b * 292, 4);
            for (int j = 0; j < 256; ++j) v[(size_t) b * 256 + j] = (double) d * (int8_t) q[(size_t) b * 292 + 4 + j];
        }
        return v;
    };
    auto dot = [](int type, const uint8_t* row, int k, const std::vector<double>& a) {
        static thread_local std::vector<float> w;
        w.resize((size_t) k);
        ggml_get_type_traits((ggml_type) type)->to_float(row, w.data(), k);
        double s = 0;
        for (int i = 0; i < k; ++i) s += (double) w[(size_t) i] * a[(size_t) i];
        return s;
    };
    const std::vector<double> xa = q8k(ln.xq.data(), E), ha = q8k(ln.hq.data(), FF);
    double hm = 1e-30, he = 0, ym = 1e-30, ye = 0;
    std::vector<double> hr((size_t) FF), yr((size_t) E);
    for (int f = 0; f < FF; ++f) {
        double g = dot(X.f.tg, X.mat(0, 0) + (size_t) f * X.f.gr, E, xa), u = dot(X.f.tg, X.mat(0, 1) + (size_t) f * X.f.gr, E, xa);
        g = std::min(g, (double) kLim);
        u = std::min(std::max(u, -(double) kLim), (double) kLim);
        hr[(size_t) f] = g / (1.0 + std::exp(-g)) * u;
        hm = std::max(hm, std::fabs(hr[(size_t) f]));
    }
    for (int d = 0; d < E; ++d) {
        yr[(size_t) d] = dot(X.f.td, X.mat(0, 2) + (size_t) d * X.f.dr, FF, ha);
        ym = std::max(ym, std::fabs(yr[(size_t) d]));
    }
    for (int f = 0; f < FF; ++f) he = std::max(he, std::fabs(ln.h[(size_t) f] - hr[(size_t) f]) / hm);
    for (int d = 0; d < E; ++d) ye = std::max(ye, std::fabs(ln.y[(size_t) d] - yr[(size_t) d]) / ym);
    const bool ok = he <= 1e-4 && ye <= 1e-4;
    std::printf("check %s (%s / %s): CPU lane vs the double reference: gate/up %.2e, down %.2e of the largest  %s\n",
                X.f.name.c_str(), ggml_type_name((ggml_type) X.f.tg), ggml_type_name((ggml_type) X.f.td), he, ye,
                ok ? "ok" : "FAIL");
    namespace kc = maya::kernels::cpu;   // (bit for bit vs ggml-cpu's dot: rows_match_ggml, else ggml's dot is used)
    std::printf("check %s: own rows bit-identical to ggml's dot: one token %s, several tokens %s\n", X.f.name.c_str(),
                kc::native_rows1_exact(X.f.tg) ? "yes" : "no (ggml's dot)",
                kc::native_multi_rows_exact(X.f.tg) ? "yes" : "no (ggml's dot)");
    return ok;
}

// the logical CPUs, the first of each core first (Linux; elsewhere 0..n-1)
std::vector<int> core_cpus() {
    std::vector<int> first;
#if !defined(_WIN32)
    if (const char* lc = std::getenv("LANE_CPUS"); lc != nullptr && std::atoi(lc) > 0) {   // (the allowed CPUs only)
        cpu_set_t set;
        CPU_ZERO(&set);
        sched_getaffinity(0, sizeof set, &set);
        std::vector<int> second;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &set)) continue;
            std::FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list").c_str(), "r");
            int s0 = c;
            if (f != nullptr) {
                if (std::fscanf(f, "%d", &s0) != 1) s0 = c;
                std::fclose(f);
            }
            (s0 == c ? first : second).push_back(c);
        }
        if (std::atoi(lc) >= 2) first.insert(first.end(), second.begin(), second.end());
        return first;
    }
#endif
#if !defined(_WIN32)
    for (int c = 0; c < 1024; ++c) {
        std::FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list").c_str(), "r");
        if (f == nullptr) break;
        int s0 = -1;
        if (std::fscanf(f, "%d", &s0) != 1) s0 = c;
        std::fclose(f);
        if (s0 == c) first.push_back(c);
    }
#endif
    if (first.empty())
        for (unsigned c = 0; c < std::max(1u, std::thread::hardware_concurrency() / 2); ++c) first.push_back((int) c);
    return first;
}

}  // namespace

int main(int argc, char** argv) {
    int threads = 0, n_exp = 24, n_call = 3;
    double loop_ms = 0;
    bool seq = false;
    std::vector<Experts> keep;
    double link = 12.0, gpu_ms = 0.03;
    std::string formats = "mxfp4,iq2_xxs,iq2_s";
    bool check = false;
    int failed = 0;
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--check") {   // (a flag: no value)
            check = true;
            --i;
            continue;
        }
        if (i + 1 >= argc) break;
        const std::string v = argv[i + 1];
        if (a == "--threads") threads = std::atoi(v.c_str());
        else if (a == "--formats") formats = v;
        else if (a == "--experts") n_exp = std::max(1, std::atoi(v.c_str()));
        else if (a == "--seq") seq = std::atoi(v.c_str()) != 0;
        else if (a == "--loop-ms") loop_ms = std::atof(v.c_str());
        else if (a == "--call") n_call = std::max(1, std::atoi(v.c_str()));
        else if (a == "--link") link = std::atof(v.c_str());
        else if (a == "--gpu-ms") gpu_ms = std::atof(v.c_str());
    }
    const std::vector<int> cores = core_cpus();
    if (threads <= 0) threads = (int) cores.size();
    // (the engine's pool: a worker on each physical core but the caller's, the caller helping)
    std::vector<int> pin(cores.begin() + 1, cores.end());
    Pool pool(threads - 1, pin, 20000);
    std::printf("CPU lane: %d threads (%zu physical cores), MXFP4 rows %s\n", threads, cores.size(),
                gg::mx_tier_name(gg::mx_tier()));
    std::vector<float> x((size_t) E);
    for (int i = 0; i < E; ++i) x[(size_t) i] = 0.02f * std::sin(0.37f * (float) i) + ((i % 97) == 0 ? 0.3f : 0.0f);
    size_t a = 0;
    while (a < formats.size()) {
        size_t b = formats.find(',', a);
        if (b == std::string::npos) b = formats.size();
        const std::string fn = formats.substr(a, b - a);
        a = b + 1;
        Experts X;
        X.n = n_exp;
        X.f.name = fn;
        if (fn == "mxfp4") {   // (17-byte blocks of 32 values)
            X.f.gr = (size_t) E / 32 * 17;
            X.f.dr = (size_t) FF / 32 * 17;
        } else {
            const int tg = fn == "iq2_xxs" ? 16 : fn == "iq2_s" ? 22 : fn == "iq3_xxs" ? 18 : fn == "iq3_s" ? 21
                           : fn == "iq1_s" ? 19 : fn == "iq1_m" ? 29 : fn == "iq2_xs" ? 17 : -1;
            const int td = fn == "iq2_xxs" ? 18 : fn == "iq2_s" ? 21 : fn == "iq3_xxs" ? 21 : fn == "iq3_s" ? 21
                           : fn == "iq1_s" ? 29 : fn == "iq1_m" ? 29 : fn == "iq2_xs" ? 17 : -1;   // (IQ1: an IQ1_M down)
            std::string err;
            if (tg < 0 || !gg::iq_cpu_fmt(tg, td, E, FF, X.f.iq, err)) {
                std::printf("%s: not run (%s)\n", fn.c_str(), tg < 0 ? "unknown format" : err.c_str());
                continue;
            }
            X.f.tg = tg;
            X.f.td = td;
            X.f.gr = X.f.iq.gu_row;
            X.f.dr = X.f.iq.d_row;
        }
        X.f.blob = 2 * (size_t) FF * X.f.gr + (size_t) E * X.f.dr;
        fill(X, 1234);
        Lane ln;
        ln.pool = &pool;
        if (check) {
            if (X.f.tg != 0 && !check_fmt(ln, X, x.data())) ++failed;
            continue;
        }
        int e0 = 0;
        auto timed = [&](int n, int reps) {
            std::vector<double> t;
            for (int k = 0; k < reps; ++k) {
                const double t0 = now_ms();
                ln.call(X, e0, n, x.data());
                t.push_back(now_ms() - t0);
                e0 = (e0 + n) % X.n;
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };
        for (const double t0 = now_ms(); now_ms() - t0 < 50.0;) timed(3, 1);
        if (seq) {
            keep.push_back(std::move(X));
            continue;
        }
        if (loop_ms > 0) {
            g_tgu = g_tdn = g_tq = 0;
            long calls = 0;
            const double t0 = now_ms();
            double el = 0;
            while ((el = now_ms() - t0) < loop_ms) {
                ln.call(X, e0, n_call, x.data());
                e0 = (e0 + n_call) % X.n;
                ++calls;
            }
            const double gu_b = 2.0 * FF * X.f.gr * n_call * calls, dn_b = (double) E * X.f.dr * n_call * calls;
            std::printf("loop %s: %ld calls of %d, %.1f GB/s | gate/up %.1f GB/s (%.0f%% of the time) | down %.1f GB/s (%.0f%%)\n",
                        fn.c_str(), calls, n_call, (gu_b + dn_b) / el / 1e6, gu_b / g_tgu / 1e6, 100 * g_tgu / el,
                        dn_b / g_tdn / 1e6, 100 * g_tdn / el);
            std::printf("     quantization %.0f%% of the time (%.1f us a call)" "\n", 100 * g_tq / el, 1e3 * g_tq / calls);
            continue;
        }
        double t1 = 1e30, t3 = 1e30;
        for (int round = 0; round < 5; ++round) {
            t1 = std::min(t1, timed(1, 4));
            t3 = std::min(t3, timed(3, 4));
        }
        pcie::Costs k;
        k.c = std::max(0.5 * (t3 - t1), t3 / 6.0);
        k.oc = std::max(0.0, t1 - k.c);
        // the stream lane's read into pinned memory: an expert copied, by 1 and by 2 threads at once
        std::vector<uint8_t> stg(2 * X.f.blob);
        auto copy_ms = [&](int nt) {
            double best = 1e30;
            for (int r = 0; r < 6; ++r) {
                const double t0 = now_ms();
                std::vector<std::thread> th;
                for (int q = 0; q < nt; ++q)
                    th.emplace_back([&, q] { std::memcpy(stg.data() + q * X.f.blob, X.mat((r * 2 + q) % X.n, 0), X.f.blob); });
                for (auto& t : th) t.join();
                best = std::min(best, (now_ms() - t0) / nt);
            }
            return best;
        };
        const double r1 = copy_ms(1), r2 = copy_ms(2);
        // a link of `link` GB/s: an expert's copy overlaps its read but the last of its three matrices
        const double dma = (double) X.f.blob / (link * 1e9) * 1e3;
        k.p = std::max(r2, dma) + std::min(r2, dma) / 3.0;
        k.op = 0.05;
        k.g = gpu_ms;
        k.disk = (double) X.f.blob / 2e9 * 1e3;
        std::printf("%-8s expert %.1f MB: CPU lane %.3f ms an expert (%.1f GB/s) + %.3f a call | read into pinned "
                    "memory %.3f ms (1 thread), %.3f (2 at once) | a %.0f GB/s link: %.3f ms an expert streamed -> of "
                    "0..8 picks in RAM it streams %s\n",
                    fn.c_str(), X.f.blob / 1e6, k.c, X.f.blob / k.c / 1e6, k.oc, r1, r2, link, k.p,
                    pcie::table(k, 8).c_str());
    }
    if (seq && keep.size() == 2) {   // keep[0] the outer layers' format, keep[1] the main layers'
        Lane ln;
        ln.pool = &pool;
        double tf[2] = {0, 0}, bf[2] = {0, 0};
        int e[2] = {0, 0};
        for (int k = 0; k < 2; ++k)
            for (const double t0 = now_ms(); now_ms() - t0 < 30.0;) ln.call(keep[(size_t) k], 0, n_call, x.data());
        long toks = 0;
        std::memset(g_wall, 0, sizeof g_wall);
        std::memset(g_busy, 0, sizeof g_busy);
        std::memset(g_st, 0, sizeof g_st);
        std::memset(g_en, 0, sizeof g_en);
        const double t0 = now_ms();
        double el = 0;
        while ((el = now_ms() - t0) < loop_ms) {
            for (int l = 0; l < 40; ++l) {
                const int k = l < 4 || l >= 36 ? 0 : 1;
                const Experts& X = keep[(size_t) k];
                const double c0 = now_ms();
                g_k = k;
                ln.call(X, e[k], n_call, x.data());
                tf[k] += now_ms() - c0;
                bf[k] += (double) X.f.blob * n_call;
                e[k] = (e[k] + n_call) % X.n;
            }
            ++toks;
        }
        std::printf("seq: %ld tokens, %.2f ms a token, %.1f GB/s | outer %s %.1f GB/s (%.0f%% of the time) | main %s %.1f GB/s\n",
                    toks, el / toks, (bf[0] + bf[1]) / el / 1e6, keep[0].f.name.c_str(), bf[0] / tf[0] / 1e6,
                    100 * tf[0] / el, keep[1].f.name.c_str(), bf[1] / tf[1] / 1e6);
        if (g_ph) {
            const int T = pool.size();
            for (int k = 0; k < 2; ++k) {
                const double nl = (double) toks * (k == 0 ? 8 : 32), us = 1e3 / nl;   // (a layer, in us)
                std::printf("phases %s (%d threads, us a layer): layer %.1f | x quant %.1f | h quant %.1f", k == 0 ? "outer" : "main ", T,
                            tf[k] * us, g_wall[k][0] * us, g_wall[k][2] * us);
                for (int p = 1; p <= 3; p += 2) {
                    double sum = 0, mx = 0;
                    for (int t = 0; t < 128; ++t) { sum += g_busy[k][p][t]; mx = std::max(mx, g_busy[k][p][t]); }
                    const double w = g_wall[k][p] * us, mean = sum / T * us, top = mx * us;
                    std::printf(" | %s wall %.1f = work %.1f + uneven %.1f + start/barrier %.1f (last start %.1f, end gap %.1f)",
                                p == 1 ? "gate/up" : "down", w, mean, top - mean, w - top, g_st[k][p] * us, g_en[k][p] * us);
                }
                std::printf("\n");
            }
        }
    }
    if (check) std::printf("check: %s (%d failed)\n", failed ? "FAILED" : "ALL OK", failed);
    return failed ? 1 : 0;
}
