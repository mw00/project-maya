// maya-hy4's EXL3 experts on the CPU lane (src/hy4/hy4_lane_exl3.cpp; no GPU, no model): made-up experts at K 1.5, 2, 2.5 and 3
// at odd addresses and in a shuffled order.
//  1 one expert, one token, against the format's scalar reference (exl3_ref.hpp) through all three matrices: 0.001 at most
//  2 whole calls (several experts, shared by several tokens, more entries than one part holds, tokens without any) against
//    the single experts' outputs added up by hand in the entries' order: the same bits
//  3 the same calls on pools of 0, 1, 7, 11 and 15 workers and with workers parked: the same bits
//  4 experts with many tokens as GEMMs in pieces (CpuExl3::gemm 1) against the row kernels: the same bits, compared as bytes,
//    for 1 to 16, 40, 127 to 129 and 300 tokens an expert, beside experts with few, on pools of any size
//  5 as GEMMs over whole inputs (gemm 2): every token against the scalar reference, 0.001 at most and finite; the same bits on
//    any pool, for a token alone or among others, and whatever else is in the call; below gemm_from the row kernels' bits
//  6 layers of K 1.5, 2 and 2.5 in turn on one pool, as in a pack with another K by layer: the bits of each alone
//  7 token windows of 2 to 16 rows, as --parallel and drafts make them, with every gemm: each row the bits of that row alone
//    (T = 1), where all rows use one expert and where each has 16 of its own; one token more is a prompt and takes gemm 2
// Faults that have to be seen by 1 or 2: gate and up exchanged, two experts exchanged, a trellis 4 bytes off.  And by 6: a
// layer read with the K of its neighbour, or with its experts.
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
    x.gemm = 0;   // (parts 1 to 3: the row kernels)
    x.window = 16;   // (k::kMaxWin)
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
    m.file.resize(m.file.size() + (size_t) E * (size_t) F);   // (the planted faults read past an expert's end)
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
    double worst = 0, worst_whole = 0;
    for (const int k2 : {3, 4, 5, 6}) {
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
        // 4
        {
            constexpr int M = 300;
            std::vector<float> xm((size_t) M * E);
            for (float& v : xm) v = 0.1f * nd(rng);
            hy4::Lane mid(7), two(2);
            const auto same = [&](hy4::Lane& l, const std::vector<hy4::CpuEntry>& en, int from, bool some) {
                hy4::CpuExl3 ge = m.ex;
                ge.gemm = 1, ge.gemm_from = from;
                const std::vector<float> a = run(one, m.ex, en, xm.data(), M);
                const uint64_t n0 = hy4::lane_exl3_gemms().load();
                const std::vector<float> b = run(l, ge, en, xm.data(), M);
                return (hy4::lane_exl3_gemms().load() > n0) == some && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            };
            for (const int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 40, 127, 128, 129, 300}) {
                std::vector<hy4::CpuEntry> en;
                for (int i = 0; i < n; ++i) en.push_back({(i * 7) % M, 5, nd(rng)});   // (7 and 300 share no factor: no token twice)
                for (hy4::Lane* l : {&one, &two, &mid, &full}) CHECK(same(*l, en, 1, true));
                CHECK(same(full, en, n + 1, false));
            }
            for (int call = 0; call < 12; ++call) {   // experts with 1 to 60 tokens in one call, in the tokens' order
                std::vector<hy4::CpuEntry> en;
                for (int i = 0; i < M; ++i)
                    for (int e = 0; e < N; ++e)
                        if (rng() % 300 < (unsigned) (1 + e * e / 9)) en.push_back({i, (e * 5) % N, nd(rng)});
                full.set_active(1 + call % 15);
                for (hy4::Lane* l : {&one, &two, &mid, &full}) CHECK(same(*l, en, 1 + call, true));
            }
            full.set_active(15);
            // 5
            hy4::CpuExl3 wh = m.ex;
            wh.gemm = 2;
            const auto bytes = [](const std::vector<float>& a, const std::vector<float>& b) {
                return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
            };
            const auto row = [&](const std::vector<float>& a, int t) { return std::vector<float>(a.begin() + (long) t * E, a.begin() + (long) (t + 1) * E); };
            std::vector<std::vector<float>> r5((size_t) M);   // (expert 5 by the reference)
            bool differs = false;
            for (const int n : {7, 8, 9, 16, 40, 127, 128, 129, 300}) {
                std::vector<hy4::CpuEntry> en;
                for (int i = 0; i < n; ++i) en.push_back({(i * 7) % M, 5, 1.0f});
                const uint64_t n0 = hy4::lane_exl3_gemms().load();
                const std::vector<float> a = run(one, wh, en, xm.data(), M);
                CHECK((hy4::lane_exl3_gemms().load() > n0) == (n >= 8));
                for (hy4::Lane* l : {&two, &mid, &full}) CHECK(bytes(run(*l, wh, en, xm.data(), M), a));
                const std::vector<float> rows = run(one, m.ex, en, xm.data(), M);
                if (n < 8) CHECK(bytes(a, rows));
                else differs = differs || !bytes(a, rows);
                for (int i = 0; i < n; ++i) {
                    const int t = (i * 7) % M;
                    if (n > 40 && i % 16 && i < n - 2) continue;   // (the reference is slow)
                    if (r5[(size_t) t].empty()) r5[(size_t) t] = ref(m.ex, 5, xm.data() + (size_t) t * E);
                    worst_whole = std::max(worst_whole, far(row(a, t), r5[(size_t) t]));
                }
                // beside two experts with few tokens and one with many, which move the parts' ends: each expert's own sum is the same
                if (n >= 8) {
                    std::vector<hy4::CpuEntry> more = en;
                    for (int i = 0; i < 100; ++i) more.push_back({(i * 7 + 1) % M, 2, 0.0f});
                    for (int i = 0; i < 3; ++i) more.push_back({(i * 7) % M, 3, 0.0f}), more.push_back({(i * 7) % M, 9, 0.0f});
                    std::vector<float> b = run(full, wh, more, xm.data(), M);
                    for (int i = 0; i < n; ++i) CHECK(row(b, (i * 7) % M) == row(a, (i * 7) % M));
                }
            }
            CHECK(differs);   // (else the GEMMs over whole inputs never ran)
            CHECK(worst_whole < 0.001);
            for (int call = 0; call < 12; ++call) {   // experts with 1 to 60 tokens in one call: whole, against experts one at a time
                std::vector<hy4::CpuEntry> en;
                for (int i = 0; i < M; ++i)
                    for (int e = 0; e < N; ++e)
                        if (rng() % 300 < (unsigned) (1 + e * e / 9)) en.push_back({i, (e * 5) % N, nd(rng)});
                std::vector<std::vector<float>> each((size_t) N);
                for (int e = 0; e < N; ++e) {
                    std::vector<hy4::CpuEntry> own;
                    for (const hy4::CpuEntry& c : en)
                        if (c.e == e) own.push_back({c.t, e, 1.0f});
                    each[(size_t) e] = run(one, wh, own, xm.data(), M);
                }
                std::vector<float> want((size_t) M * E, 0.0f);
                for (const hy4::CpuEntry& c : en)
                    for (int d = 0; d < E; ++d) want[(size_t) c.t * E + (size_t) d] += c.w * each[(size_t) c.e][(size_t) c.t * E + (size_t) d];
                full.set_active(1 + call % 15);
                for (hy4::Lane* l : {&one, &two, &mid, &full}) CHECK(run(*l, wh, en, xm.data(), M) == want);
            }
            full.set_active(15);
        }
        // 7
        {
            const int R = m.ex.window;
            for (const int gemm : {0, 1, 2}) {
                hy4::CpuExl3 ge = m.ex;
                ge.gemm = gemm;
                for (int rows = 2; rows <= R + 1; ++rows) {
                    std::vector<std::vector<hy4::CpuEntry>> own((size_t) rows);
                    for (int t = 0; t < rows; ++t) {
                        own[(size_t) t].push_back({t, 5, nd(rng)});   // (expert 5: every row, so from 8 rows on a GEMM)
                        for (int j = 1; j < 16; ++j) own[(size_t) t].push_back({t, (5 + j + (t % 3) * (j > 11)) % N, nd(rng)});
                    }
                    for (const bool alike : {true, false}) {
                        std::vector<hy4::CpuEntry> en;
                        for (const auto& o : own) en.insert(en.end(), o.begin(), alike ? o.begin() + 1 : o.end());
                        for (hy4::Lane* l : {&one, &full}) {
                            const uint64_t n0 = hy4::lane_exl3_gemms().load();
                            const std::vector<float> all = run(*l, ge, en, x.data(), rows);
                            CHECK(gemm == 0 || rows < 8 || kc::exl3_cpu_tier() != 1 || hy4::lane_exl3_gemms().load() > n0);
                            bool same = true;
                            for (int t = 0; t < rows; ++t) {
                                std::vector<hy4::CpuEntry> single(own[(size_t) t].begin(), alike ? own[(size_t) t].begin() + 1 : own[(size_t) t].end());
                                for (hy4::CpuEntry& c : single) c.t = 0;
                                const std::vector<float> a = run(one, ge, single, x.data() + (size_t) t * E, 1);
                                same = same && std::memcmp(a.data(), all.data() + (size_t) t * E, (size_t) E * sizeof(float)) == 0;
                            }
                            if (same != (rows <= R || gemm != 2)) std::fprintf(stderr, "K %.1f, gemm %d, %d rows, %s\n", k2 / 2.0, gemm, rows, alike ? "one expert" : "16 a row");
                            CHECK(same == (rows <= R || gemm != 2));
                        }
                    }
                }
            }
        }
        CHECK(run(one, m.ex, {}, x.data(), 2) == std::vector<float>(2 * (size_t) E, 0.0f));
    }
    {   // 6
        constexpr int E = 512, F = 384, T = 40;
        std::vector<Made> lay;
        lay.reserve(3);
        for (const int k2 : {3, 4, 5}) lay.push_back(make(E, F, k2, 200 + (unsigned) k2));
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<float> x((size_t) T * E);
        for (float& v : x) v = 0.1f * nd(rng);
        std::vector<hy4::CpuEntry> en;   // (expert 5 for every token, a GEMM, and five others)
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < 6; ++j) en.push_back({t, j ? 6 + (t * 7 + j * 5) % 18 : 5, nd(rng)});
        const auto run = [&](hy4::Lane& l, const hy4::CpuExl3& ex, const std::vector<hy4::CpuEntry>& c, int t) {
            std::vector<float> o((size_t) t * E);
            hy4::cpu_experts(l, ex, c, x.data(), t, o.data());
            return o;
        };
        const std::vector<hy4::CpuEntry> single{{0, 3, 1.0f}};
        for (const int gemm : {0, 2}) {
            std::vector<std::vector<float>> want;
            for (Made& m : lay) {
                m.ex.gemm = gemm;
                hy4::Lane fresh(0);
                want.push_back(run(fresh, m.ex, en, T));
            }
            for (int i = 0; i < 12; ++i) {   // (up, down and back)
                const size_t il = (size_t) (i * (1 + i / 6)) % 3;
                for (hy4::Lane* l : {&one, &full}) CHECK(run(*l, lay[il].ex, en, T) == want[il]);
                CHECK(far(run(full, lay[il].ex, single, 1), ref(lay[il].ex, 3, x.data())) < 0.001);
            }
            for (size_t il = 0; il < 3; ++il) {
                const hy4::CpuExl3& nb = lay[(il + 1) % 3].ex;
                hy4::CpuExl3 bad = lay[il].ex;
                bad.k2 = nb.k2;
                CHECK(far(run(full, bad, en, T), want[il]) > 0.01);
                bad = lay[il].ex, bad.at = nb.at;
                CHECK(far(run(full, bad, en, T), want[il]) > 0.01);
            }
        }
    }
    for (const char* v : {"0", "1", "2", "", "on", "3", "-1", "22"}) {   // HY4_EXL3_GEMM
        int unset = -1, m = -1;
        CHECK(hy4::lane_exl3_gemm(nullptr, unset) && unset == (kc::exl3_cpu_tier() == 1 ? 2 : 0));
        const bool one_of = v[0] >= '0' && v[0] <= '2' && !v[1];
        CHECK(hy4::lane_exl3_gemm(v, m) == (one_of || !*v) && m == (one_of ? v[0] - '0' : unset));
    }
    hy4::CpuExl3 no;
    CHECK(!no.ok(err) && !err.empty());
    std::printf("hy4_lane_exl3_test: ok, tier %d, farthest from the reference %.6f, as GEMMs %.6f\n", kc::exl3_cpu_tier(), worst, worst_whole);
    return 0;
}
