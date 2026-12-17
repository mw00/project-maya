// maya-hy4's EXL3 experts on the CPU lane (src/hy4/hy4_lane_exl3.cpp; no GPU, no model): made-up experts at K 2, 2.5 and 3 at
// odd addresses and in a shuffled order.
//  1 one expert, one token, against the format's scalar reference (exl3_ref.hpp) through all three matrices: 0.001 at most
//  2 whole calls (several experts, shared by several tokens, more entries than one part holds, tokens without any) against
//    the single experts' outputs added up by hand in the entries' order: the same bits
//  3 the same calls on pools of 0, 1, 7, 11 and 15 workers and with workers parked: the same bits
// Faults that have to be seen by 1 or 2: gate and up exchanged, two experts exchanged, a trellis 4 bytes off.
#include "../src/hy4/hy4_lane_exl3.hpp"
#include "maya/kernels/cpu/exl3_cpu.hpp"
#include "maya/kernels/cpu/exl3_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace kc = maya::kernels::cpu;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {
constexpr int N = 24;   // experts

struct Made {
    std::vector<uint8_t> file;
    std::vector<const uint8_t*> at;
    hy4::CpuExl3 ex;
};

// one expert in the file: down, gate, up, each suh, svh, 4 bytes of the format's mark, trellis (as in a real pack)
Made make(int E, int F, int k2, unsigned seed) {
    Made m;
    std::mt19937 rng(seed);
    hy4::CpuExl3& x = m.ex;
    x.n_embd = E, x.n_ff = F, x.k2 = k2, x.limit = 2.0f;
    size_t end = 0;
    for (int r : {2, 0, 1}) {
        const size_t in = (size_t) (r == 2 ? F : E), out = (size_t) (r == 2 ? E : F);
        x.suh[r] = end, end += 2 * in;
        x.svh[r] = end, end += 2 * out;
        end += 4;
        x.trellis[r] = end, end += in / 16 * (out / 16) * 16 * (size_t) k2;
    }
    const size_t step = end + 32;
    m.file.resize((size_t) N * step + 64);
    for (uint8_t& b : m.file) b = (uint8_t) rng();
    std::vector<int> place((size_t) N);
    for (int e = 0; e < N; ++e) place[(size_t) e] = e;
    std::shuffle(place.begin(), place.end(), rng);
    for (int e = 0; e < N; ++e) {
        uint8_t* b = m.file.data() + (size_t) place[(size_t) e] * step + rng() % 32;   // (any address, odd ones too)
        m.at.push_back(b);
        for (int r = 0; r < 3; ++r)
            for (const bool in : {true, false})
                for (int i = 0; i < (in == (r == 2) ? F : E); ++i) {   // FP16 +-0.5 .. 2: the scales and their signs
                    const uint16_t h = (uint16_t) ((rng() & 1) << 15 | (14 + rng() % 2) << 10 | (rng() & 1023));
                    std::memcpy(b + (in ? x.suh[r] : x.svh[r]) + 2 * (size_t) i, &h, 2);
                }
    }
    x.at = m.at.data();
    return m;
}

std::vector<float> ref(const hy4::CpuExl3& x, int e, const float* in) {
    const int E = x.n_embd, F = x.n_ff;
    const auto mv = [&](int r, const float* v, int k, int n) {
        const uint8_t* b = x.at[e];
        std::vector<uint32_t> tr((size_t) (k / 16) * (size_t) (n / 16) * 4 * (size_t) x.k2);   // (aligned copies)
        std::vector<uint16_t> su((size_t) k), sv((size_t) n);
        std::memcpy(tr.data(), b + x.trellis[r], 4 * tr.size());
        std::memcpy(su.data(), b + x.suh[r], 2 * su.size());
        std::memcpy(sv.data(), b + x.svh[r], 2 * sv.size());
        std::vector<float> w((size_t) k * (size_t) n), y((size_t) n);
        kc::exl3_inner_k2(tr.data(), n / 16, k, n, x.k2, 2, w.data());
        kc::exl3_mv(w.data(), su.data(), sv.data(), k, n, v, y.data());
        return y;
    };
    const std::vector<float> g = mv(0, in, E, F), u = mv(1, in, E, F);
    std::vector<float> h((size_t) F);
    for (int i = 0; i < F; ++i) {
        float a = g[(size_t) i], b = u[(size_t) i];
        if (x.limit > 0.0f) a = std::min(a, x.limit), b = std::min(std::max(b, -x.limit), x.limit);
        h[(size_t) i] = a / (1.0f + std::exp(-a)) * b;
    }
    return mv(2, h.data(), F, E);
}

double far(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::pow((double) a[i] - b[i], 2), s += (double) b[i] * b[i];
    const double r = std::sqrt(d / s);
    return std::isfinite(r) ? r : 1e30;   // (a maximum passes over a NaN)
}
}  // namespace

int main() {
    std::string err;
    if (!kc::exl3_cpu_available() || !kc::exl3_cpu_vector()) {
        std::printf("hy4_lane_exl3_test: no AVX2 here, nothing run\n");
        return 0;
    }
    hy4::Lane one(0), full(15);
    double worst = 0;
    for (const int k2 : {4, 5, 6}) {
        const int E = 512, F = 384;
        Made m = make(E, F, k2, 100 + (unsigned) k2);
        CHECK(m.ex.ok(err));
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        constexpr int T = 40;
        std::vector<float> x((size_t) T * E);
        for (float& v : x) v = 0.1f * nd(rng);   // (gate and up come to about 1, as a real expert's do for an activation of about 1)
        const auto run = [&](hy4::Lane& l, const hy4::CpuExl3& ex, const std::vector<hy4::CpuEntry>& en, const float* in, int t) {
            std::vector<float> o((size_t) t * E, 7.0f);
            hy4::cpu_experts(l, ex, en, in, t, o.data());
            return o;
        };
        // 1
        for (int e = 0; e < N; ++e) worst = std::max(worst, far(run(one, m.ex, {{0, e, 1.0f}}, x.data() + (size_t) e * E, 1), ref(m.ex, e, x.data() + (size_t) e * E)));
        {
            hy4::CpuExl3 free = m.ex;
            free.limit = 0.0f;
            for (int e = 0; e < N; ++e) worst = std::max(worst, far(run(one, free, {{0, e, 1.0f}}, x.data() + (size_t) e * E, 1), ref(free, e, x.data() + (size_t) e * E)));
        }
        CHECK(worst < 0.001);
        {   // known: ten times that puts most of gate and up at the clamp, and what the kernel leaves out, 0.0003 a matrix, shows
            // larger behind it (0.0014 seen).  The other end is the reference's: it rounds the rotated input to FP16, and
            // with a tiny activation (0.03 on real experts) the down's is so small that the rounding alone is 0.002
            double big = 0;
            for (int e = 0; e < N; ++e) {
                std::vector<float> in(x.begin() + (long) e * E, x.begin() + (long) (e + 1) * E);
                for (float& v : in) v *= 10.0f;
                big = std::max(big, far(run(one, m.ex, {{0, e, 1.0f}}, in.data(), 1), ref(m.ex, e, in.data())));
            }
            CHECK(big < 0.002);
        }
        {
            const std::vector<float> r3 = ref(m.ex, 3, x.data());
            hy4::CpuExl3 bad = m.ex;
            std::swap(bad.trellis[0], bad.trellis[1]), std::swap(bad.suh[0], bad.suh[1]), std::swap(bad.svh[0], bad.svh[1]);
            CHECK(far(run(one, bad, {{0, 3, 1.0f}}, x.data(), 1), r3) > 0.01);
            CHECK(far(run(one, m.ex, {{0, 10, 1.0f}}, x.data(), 1), r3) > 0.01);
            bad = m.ex;
            bad.trellis[2] += 4;
            CHECK(far(run(one, bad, {{0, 3, 1.0f}}, x.data(), 1), r3) > 0.01);
        }
        {   // one NaN and one infinity in an output are seen, by a maximum too
            std::vector<float> y = ref(m.ex, 3, x.data());
            const std::vector<float> r3 = y;
            y[5] = std::nanf("");
            CHECK(std::max(0.0, far(y, r3)) > 1 && std::max(0.0, far(r3, y)) > 1);
            y[5] = INFINITY;
            CHECK(std::max(0.0, far(y, r3)) > 1);
        }
        // 2 and 3
        for (int call = 0; call < 24; ++call) {
            const int t = call < 12 ? 1 + call % 3 : T, per = 1 + (int) (rng() % 8);
            std::vector<hy4::CpuEntry> en;
            for (int i = 0; i < t; ++i) {
                if (t == T && i % 5 == 4) continue;   // (a token without any)
                std::vector<int> all((size_t) N);
                for (int e = 0; e < N; ++e) all[(size_t) e] = e;
                std::shuffle(all.begin(), all.end(), rng);
                for (int j = 0; j < per; ++j) en.push_back({i, call % 2 ? all[(size_t) j] : all[(size_t) j] % 4 + 4 * j % N, nd(rng)});
            }
            std::vector<float> want((size_t) t * E, 0.0f);
            for (const hy4::CpuEntry& c : en) {
                const std::vector<float> y = run(one, m.ex, {{0, c.e, 1.0f}}, x.data() + (size_t) c.t * E, 1);
                for (int d = 0; d < E; ++d) want[(size_t) c.t * E + (size_t) d] += c.w * y[(size_t) d];
            }
            CHECK(run(one, m.ex, en, x.data(), t) == want);
            full.set_active(15);
            CHECK(run(full, m.ex, en, x.data(), t) == want);
            full.set_active(1 + call % 12);
            CHECK(run(full, m.ex, en, x.data(), t) == want);
        }
        for (int w : {1, 7, 11}) {
            hy4::Lane l(w);
            std::vector<hy4::CpuEntry> en;
            for (int i = 0; i < T; ++i)
                for (int j = 0; j < 6; ++j) en.push_back({i, (i * 7 + j * 5) % N, nd(rng)});   // (240 entries: two parts)
            CHECK(run(l, m.ex, en, x.data(), T) == run(one, m.ex, en, x.data(), T));
        }
        CHECK(run(one, m.ex, {}, x.data(), 2) == std::vector<float>(2 * (size_t) E, 0.0f));
    }
    hy4::CpuExl3 no;
    CHECK(!no.ok(err) && !err.empty());
    std::printf("hy4_lane_exl3_test: ok, tier %d, farthest from the reference %.6f\n", kc::exl3_cpu_tier(), worst);
    return 0;
}
