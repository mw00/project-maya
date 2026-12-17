// tests/hy4_exl3_gpu_test.cu - routed experts in EXL3 form on the GPU (src/hy4/hy4_exl3_gpu.hpp) with made-up experts in
// Hy4-flash's shape (1536 x 1536, 16 picks a token) at K 1.5, 2, 2.5 and 3, against the CPU lane (hy4_lane_exl3, tested alone
// against the format's scalar reference):
//  1 windows of 1 to 16 tokens, all experts in slots: 0.002 at most from the lane
//  2 a token of a window against the same token alone: the same bits
//  3 a chunk of 300 tokens by the prompt's kernels: 0.004 at most from the lane
//  4 a third of the experts without a slot: the GPU's sum and the lane's for the rest together give the whole
// Faults that have to be seen: gate and up exchanged, picks 8 to 15 left out, a slot 4 bytes off, two experts exchanged, the K
// of a neighbour layer, the slots' step of a layer of larger experts.
#include "../src/hy4/hy4_exl3_gpu.hpp"
#include "../src/hy4/hy4_lane_exl3.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {
constexpr int D = 1536, F = 1536, N = 40, U = 16;
constexpr float kLimit = 2.0f;

template <class T> struct Dev {   // device memory
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t k) : n(k) {
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) p = nullptr;
        else cudaMemset(p, 0, n * sizeof(T));
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { put(v); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    void put(const std::vector<T>& v) { cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); }
    std::vector<T> get(size_t k) const {
        std::vector<T> v(k);
        cudaMemcpy(v.data(), p, k * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

struct Made {
    std::vector<uint8_t> file;
    hy4::Exl3Layer l;
    hy4::CpuExl3 cpu;
};
// (the packs' order: down, gate, up, each suh, svh, 4 bytes of mark, trellis; experts shuffled, at any address)
void make(Made& m, int k2, unsigned seed) {
    std::mt19937 rng(seed);
    hy4::Exl3Layer& l = m.l;
    l.k2 = k2, l.cb = 2, l.n_in = D, l.n_out = F;
    size_t end = 0;
    for (const int r : {2, 0, 1}) {
        l.suh[r] = end, end += 2 * (size_t) (r == 2 ? F : D);
        l.svh[r] = end, end += 2 * (size_t) (r == 2 ? D : F);
        end += 4;
        l.trellis[r] = end, end += l.trellis_bytes();
    }
    l.bytes = end;
    const size_t step = end + 32;
    m.file.resize((size_t) N * step + 64);
    for (size_t i = 0; i + 4 <= m.file.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(m.file.data() + i, &v, 4);
    }
    std::vector<int> place((size_t) N);
    std::iota(place.begin(), place.end(), 0);
    std::shuffle(place.begin(), place.end(), rng);
    for (int e = 0; e < N; ++e) {
        uint8_t* b = m.file.data() + (size_t) place[(size_t) e] * step + rng() % 32;
        l.at.push_back(b);
        for (int r = 0; r < 3; ++r)
            for (const size_t at : {l.suh[r], l.svh[r]})
                for (int i = 0; i < D; ++i) {   // FP16 +-0.5 .. 2 (D = F)
                    const uint16_t h = (uint16_t) ((rng() & 1) << 15 | (14 + rng() % 2) << 10 | (rng() & 1023));
                    std::memcpy(b + at + 2 * (size_t) i, &h, 2);
                }
    }
    m.cpu.at = l.at.data();
    for (int r = 0; r < 3; ++r) m.cpu.suh[r] = l.suh[r], m.cpu.svh[r] = l.svh[r], m.cpu.trellis[r] = l.trellis[r];
    m.cpu.n_embd = D, m.cpu.n_ff = F, m.cpu.k2 = k2, m.cpu.limit = kLimit, m.cpu.bytes = l.bytes, m.cpu.window = hy4::k::kMaxWin;
}

double far(const float* a, const float* b, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; ++i) d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]), s += (double) b[i] * b[i];
    const double f = std::sqrt(d / s);
    return std::isfinite(f) ? f : 1e30;   // (a NaN compares false with everything: std::max would pass over it)
}
double worst_row(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0;
    for (size_t t = 0; t * D < a.size(); ++t) w = std::max(w, far(a.data() + t * D, b.data() + t * D, D));
    return w;
}
}  // namespace

int main() {
    {   // the measure itself: one NaN or infinity in one row has to show
        std::vector<float> a((size_t) 3 * D, 1.0f), b = a;
        CHECK(worst_row(a, b) == 0);
        a[(size_t) D + 7] = NAN;
        CHECK(worst_row(a, b) > 1);
        a[(size_t) D + 7] = INFINITY;
        CHECK(worst_row(a, b) > 1);
    }
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess || !maya::kernels::exl3::prepare(s)) {
        std::printf("hy4_exl3_gpu_test: no GPU here, nothing run\n");
        return 0;
    }
    hy4::Lane lane(7);
    double far_win = 0, far_set = 0, far_mix = 0;
    for (const int k2 : {3, 4, 5, 6}) {
        Made m;
        make(m, k2, 50 + (unsigned) k2);
        std::string why;
        CHECK(m.cpu.ok(why));
        const size_t blob = m.l.slot();
        const size_t larger = blob + 3 * (size_t) (D / 16) * (F / 16) * 16;   // (a slot of half a bit more)
        size_t step = blob;
        std::vector<uint8_t> all((size_t) N * larger);   // (room for the faults' reads)
        for (int e = 0; e < N; ++e) std::memcpy(all.data() + (size_t) e * blob, m.l.at[(size_t) e], m.l.bytes);
        Dev<uint8_t> vram(all);
        constexpr int TP = 300;
        std::mt19937 rng(9);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) TP * D), w((size_t) TP * U);
        std::vector<int> ids((size_t) TP * U);
        for (float& v : x) v = 0.02f * nd(rng);
        for (float& v : w) v = 0.02f + 0.1f * std::fabs(nd(rng));
        for (int t = 0; t < TP; ++t) {
            std::vector<int> p((size_t) N);
            std::iota(p.begin(), p.end(), 0);
            std::shuffle(p.begin(), p.end(), rng);
            std::copy(p.begin(), p.begin() + U, ids.begin() + (long) t * U);
        }
        // (by the lane: the tokens t0 .. t0 + T, the experts `take` says)
        const auto cpu = [&](int t0, int T, const std::function<bool(int)>& take) {
            std::vector<hy4::CpuEntry> en;
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < U; ++j) {
                    const size_t i = (size_t) (t0 + t) * U + (size_t) j;
                    if (take(ids[i])) en.push_back({t, ids[i], w[i]});
                }
            std::vector<float> o((size_t) T * D);
            hy4::cpu_experts(lane, m.cpu, en, x.data() + (size_t) t0 * D, T, o.data());
            return o;
        };
        const auto every = [](int) { return true; };
        constexpr int TW = hy4::k::kMaxWin;
        Dev<unsigned long long> gp((size_t) 16 * TW + 1);
        Dev<int> gs((size_t) 16 * TW + 2), ge((size_t) 16 * TW), gn(1), dids((size_t) TP * U);
        Dev<float> dx((size_t) TP * D), dw((size_t) TP * U), x2((size_t) 2 * TW * D), h((size_t) 16 * TW * F), part((size_t) 16 * TW * D),
            out((size_t) TP * D);
        CHECK(vram.p && part.p && h.p && x2.p && out.p);
        bool ran = true;
        const auto win = [&](const hy4::Exl3Layer& l, const uint8_t* base, int t0, int T, const int* slot, int picks = U) {
            std::vector<float> ww(w.begin() + (long) t0 * U, w.begin() + (long) (t0 + T) * U);
            for (size_t i = 0; i < ww.size(); ++i)
                if ((int) (i % U) >= picks) ww[i] = 0.0f;
            dw.put(ww);
            dx.put({x.begin() + (long) t0 * D, x.begin() + (long) (t0 + T) * D});
            dids.put({ids.begin() + (long) t0 * U, ids.begin() + (long) (t0 + T) * U});
            hy4::Exl3Window q;
            q.experts = base, q.blob = step, q.ids = dids.p, q.slot = slot, q.w = dw.p, q.x = dx.p, q.T = T, q.n_used = U, q.n_exp = N;
            q.limit = kLimit, q.grp_ptr = gp.p, q.grp_start = gs.p, q.grp_ent = ge.p, q.n_groups = gn.p, q.x2 = x2.p, q.h = h.p, q.part = part.p;
            ran = hy4::exl3_window(l, q, s) && ran;
            hy4::k::moe_sum(part.p, T, U, D, dw.p, out.p, s);
            ran = cudaStreamSynchronize(s) == cudaSuccess && ran;
            return out.get((size_t) T * D);
        };
        // 1 and 2
        std::vector<std::vector<float>> alone;
        for (int t = 0; t < TW; ++t) alone.push_back(win(m.l, vram.p, t, 1, nullptr));
        for (int T = 1; T <= TW; ++T) {
            const std::vector<float> o = win(m.l, vram.p, 0, T, nullptr);
            CHECK(ran);
            for (const float v : o) CHECK(std::isfinite(v));
            far_win = std::max(far_win, worst_row(o, cpu(0, T, every)));
            for (int t = 0; t < T; ++t)
                CHECK(std::memcmp(o.data() + (size_t) t * D, alone[(size_t) t].data(), D * sizeof(float)) == 0);
        }
        std::printf("K %.1f: windows of 1 to %d tokens: %.6f from the lane at most, each token as alone\n", k2 / 2.0, TW, far_win);
        std::fflush(stdout);
        CHECK(far_win < 0.002);
        // the faults
        {
            const std::vector<float> want = cpu(0, 3, every);
            hy4::Exl3Layer bad = m.l;
            std::swap(bad.suh[0], bad.suh[1]), std::swap(bad.svh[0], bad.svh[1]), std::swap(bad.trellis[0], bad.trellis[1]);
            CHECK(worst_row(win(bad, vram.p, 0, 3, nullptr), want) > 0.01);
            CHECK(worst_row(win(m.l, vram.p, 0, 3, nullptr, 8), want) > 0.01);
            CHECK(worst_row(win(m.l, vram.p + 4, 0, 3, nullptr), want) > 0.01);
            bad = m.l, bad.k2 = k2 == 3 ? 4 : k2 - 1;
            CHECK(worst_row(win(bad, vram.p, 0, 3, nullptr), want) > 0.01);
            step = larger;
            CHECK(worst_row(win(m.l, vram.p, 0, 3, nullptr), want) > 0.01);
            step = blob;
            std::vector<int> sl((size_t) N);
            std::iota(sl.begin(), sl.end(), 0);
            std::swap(sl[(size_t) ids[0]], sl[(size_t) ids[1]]);
            Dev<int> ds(sl);
            CHECK(worst_row(win(m.l, vram.p, 0, 3, ds.p), want) > 0.01);
        }
        // 3 and 4: the prompt's kernels, all experts in slots, then two thirds of them
        for (const bool some : {false, true}) {
            std::vector<int> sl((size_t) N, -1);
            int ns = 0;
            for (int e = 0; e < N; ++e)
                if (!some || e % 3 != 1) sl[(size_t) e] = ns++;
            std::vector<uint8_t> v((size_t) ns * blob);
            for (int e = 0; e < N; ++e)
                if (sl[(size_t) e] >= 0) std::memcpy(v.data() + (size_t) sl[(size_t) e] * blob, m.l.at[(size_t) e], m.l.bytes);
            Dev<uint8_t> vs(v);
            Dev<int> ds(sl), bounds((size_t) N + 1), tok((size_t) TP * U), row((size_t) TP * U);
            Dev<uint16_t> h16((size_t) TP * U * F);
            Dev<float> y((size_t) TP * U * D);
            CHECK(vs.p && h16.p && y.p);
            dx.put(x), dw.put(w), dids.put(ids);
            hy4::k::moe_sort(dids.p, TP, U, N, bounds.p, tok.p, row.p, s, ds.p, nullptr, ns);
            CHECK(cudaStreamSynchronize(s) == cudaSuccess);
            const std::vector<int> b = bounds.get((size_t) ns + 1);
            int most = 0;
            for (int e = 0; e < ns; ++e) most = std::max(most, b[(size_t) e + 1] - b[(size_t) e]);
            CHECK(hy4::exl3_sets(m.l, vs.p, blob, ns, bounds.p, tok.p, most, kLimit, dx.p, h16.p, y.p, s));
            hy4::k::moe_combine(y.p, row.p, dw.p, TP, U, D, out.p, s);
            CHECK(cudaStreamSynchronize(s) == cudaSuccess);
            std::vector<float> o = out.get((size_t) TP * D);
            for (const float v : o) CHECK(std::isfinite(v));
            const std::vector<float> whole = cpu(0, TP, every), rest = cpu(0, TP, [&](int e) { return sl[(size_t) e] < 0; });
            for (size_t i = 0; i < o.size(); ++i) o[i] += rest[i];
            (some ? far_mix : far_set) = std::max(some ? far_mix : far_set, worst_row(o, whole));
            // (and a window of 5 tokens over the same slots)
            std::vector<float> o5 = win(m.l, vs.p, 0, 5, ds.p);
            for (size_t i = 0; i < o5.size(); ++i) o5[i] += rest[i];
            far_mix = std::max(far_mix, worst_row(o5, {whole.begin(), whole.begin() + 5 * D}));
        }
        std::printf("K %.1f: from the lane at most: windows %.6f, chunk %.6f, with a part on the lane %.6f\n", k2 / 2.0, far_win,
                    far_set, far_mix);
        CHECK(ran && far_set < 0.004 && far_mix < 0.004);
    }
    CHECK(hy4::k::errors() == 0);
    std::printf("hy4_exl3_gpu_test: ok\n");
    return 0;
}
