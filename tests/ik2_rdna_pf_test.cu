// tests/ik2_rdna_pf_test.cu - AMD (HIP) only: the prompt's expert kernels of ik2_rdna_pf.inc (tiles of up to 64 rows,
// empty groups skipped) against ik2_rdna.inc's experts_rdna_kernel they stand in for, bit for bit, at Inkling 2
// Small's and Mini's sizes: h16 (gate / up / SwiGLU, zero signs too) and y32 (down) for experts with 1 .. 200 rows,
// every block type the prompt path takes.  IK2_RP_TIME=1: also a layer's time for a 2,048-token and a 400-token
// chunk (384 experts, 8 picks a token), the three kernels alternated.  IK2_RP_DENSE=1: a plain token's dense products
// (mv_blocks over Q6_K / Q8_0 / NVFP4 matrices), the weights read against the memory bus.
#include "../src/ik2/ik2_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace k = ik2::k;

#define CU(x) \
    do { \
        cudaError_t e_ = (x); \
        if (e_ != cudaSuccess) { \
            std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            std::exit(2); \
        } \
    } while (0)

static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() {
    g_seed ^= g_seed << 13, g_seed ^= g_seed >> 7, g_seed ^= g_seed << 17;
    return g_seed;
}
static float frnd() { return (float) ((double) (rnd() >> 11) / (double) (1ull << 53)) * 2.0f - 1.0f; }

template <class T> static T* dev_n(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, n * sizeof(T)));
    CU(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T> static T* dev(const std::vector<T>& v) {
    T* p = dev_n<T>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> static std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
// random blocks of a type: every byte random, the block's FP16 scale a sane one
static void fill_blocks(int type, uint8_t* p, size_t n_values) {
    const size_t bb = k::block_bytes(type), nb = n_values / k::block_values(type);
    for (size_t i = 0; i + 8 <= nb * bb; i += 8) {
        const uint64_t v = rnd();
        std::memcpy(p + i, &v, 8);
    }
    for (size_t i = nb * bb & ~(size_t) 7; i < nb * bb; ++i) p[i] = (uint8_t) rnd();
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* q = p + b * bb;
        if (type == k::kIQ1_M) {   // (its FP16 scale: the top nibbles of the four scale words - the exponent's top bits)
            q[55] = (uint8_t) ((q[55] & ~0x40) | 0x20);
        } else if (type == k::kNVFP4) {   // (four E4M3 scales: no top exponent bit)
            for (int i = 0; i < 4; ++i) q[i] &= 0x3F;
        } else {
            uint16_t h = (uint16_t) (q[0] | (q[1] << 8));
            h = (uint16_t) ((h & 0x83FF) | ((uint16_t) (8 + (h >> 10) % 8) << 10));
            q[0] = (uint8_t) h, q[1] = (uint8_t) (h >> 8);
        }
    }
}
static uint16_t rnd_h16() {   // (a sane FP16: 2^-7 .. 1, either sign)
    const uint64_t r = rnd();
    return (uint16_t) ((r & 0x83FF) | ((8 + (r >> 20) % 7) << 10));
}

struct Layer {
    int tg, td, C, F, E;
    size_t bg, bd, be;
    uint8_t* dpool = nullptr;
    const uint8_t** dtab = nullptr;
};
static Layer make_layer(int tg, int td, int C, int F, int E) {
    Layer L{tg, td, C, F, E};
    L.bg = (size_t) F * C / k::block_values(tg) * k::block_bytes(tg);
    L.bd = (size_t) C * F / k::block_values(td) * k::block_bytes(td);
    L.be = 2 * L.bg + L.bd + 6;   // (+ 6: experts at odd addresses)
    std::vector<uint8_t> pool(L.be * E);
    for (int e = 0; e < E; ++e) {
        uint8_t* p = pool.data() + (size_t) e * L.be + (e % 3) * 2;
        fill_blocks(tg, p, (size_t) F * C), fill_blocks(tg, p + L.bg, (size_t) F * C);
        fill_blocks(td, p + 2 * L.bg, (size_t) C * F);
    }
    L.dpool = dev(pool);
    std::vector<const uint8_t*> tab(E);
    for (int e = 0; e < E; ++e) tab[e] = L.dpool + (size_t) e * L.be + (e % 3) * 2;
    L.dtab = dev(tab);
    return L;
}
static void free_layer(Layer& L) {
    CU(cudaFree(L.dpool));
    CU(cudaFree((void*) L.dtab));
}
static int g_tr = 32;
// the tiles of a chunk's rows (cnt[e] rows of expert e, in expert order) for the kernel in use
static int g_n32 = 0, g_n64 = 0;
static std::vector<int> make_tiles(const std::vector<int>& cnt) {
    int n32 = 0, n64 = 0;
    for (int n : cnt) n32 += (n + 31) / 32, n64 += (n + 63) / 64;
    const int tr = k::experts_rdna_tile_rows(n32, n64);
    g_tr = tr, g_n32 = n32, g_n64 = n64;
    std::vector<int> t;
    int row = 0;
    for (size_t e = 0; e < cnt.size(); ++e) {
        for (int m0 = 0; m0 < cnt[e]; m0 += tr) {
            t.push_back((int) e), t.push_back(row + m0), t.push_back(std::min(tr, cnt[e] - m0)), t.push_back(0);
        }
        row += cnt[e];
    }
    return t;
}

int main() {
    const bool timing = std::getenv("IK2_RP_TIME") != nullptr;
    const float gcap = 30.0f, ucap = 30.0f;
    int bad = 0, cases = 0;
    struct Case {
        int tg, td, C, F;
        const char* nm;
    };
    const Case list[] = {
        {k::kIQ1_S, k::kIQ1_S, 4608, 2304, "IQ1_S / IQ1_S, Small's widths"},
        {k::kIQ1_S, k::kIQ2_XXS, 4608, 2304, "IQ1_S / IQ2_XXS"},
        {k::kIQ2_XXS, k::kIQ1_S, 4608, 2304, "IQ2_XXS / IQ1_S"},
        {k::kIQ2_XXS, k::kIQ2_XXS, 4608, 2304, "IQ2_XXS / IQ2_XXS"},
        {k::kIQ1_M, k::kIQ1_M, 4608, 2304, "IQ1_M / IQ1_M"},
        {k::kNVFP4, k::kNVFP4, 2048, 1024, "NVFP4 / NVFP4, narrow"},
        {k::kQ8_0, k::kQ8_0, 2048, 1024, "Q8_0 / Q8_0, narrow"},
    };
    for (const Case& cs : list) {
        if (timing) break;
        if (!k::experts_rdna_available(cs.tg, cs.tg, cs.td, cs.C, cs.F)) {
            std::printf("skip %s: not this GPU\n", cs.nm);
            continue;
        }
        const int C = cs.C, F = cs.F;
        const std::vector<int> cnt = {1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 96, 97, 127, 128, 129,
                                      200, 5, 0, 40};
        const int E = (int) cnt.size();
        int S = 0;
        for (int n : cnt) S += n;
        Layer L = make_layer(cs.tg, cs.td, C, F, E);
        std::vector<uint16_t> x((size_t) S * C);
        for (auto& v : x) v = rnd_h16();
        std::vector<float> sg(S), su(S);
        for (int i = 0; i < S; ++i) sg[i] = 0.02f + 0.2f * std::fabs(frnd()), su[i] = 0.02f + 0.2f * std::fabs(frnd());
        uint16_t* dx = dev(x);
        float *dsg = dev(sg), *dsu = dev(su);
        std::vector<uint16_t> h_ref;
        std::vector<float> y_ref;
        uint16_t* dh0 = dev_n<uint16_t>((size_t) S * F);
        for (int mode = 0; mode < 3; ++mode) {
            k::experts_rdna_pf_set(mode);
            const std::vector<int> tiles = make_tiles(cnt);
            int* dt = dev(tiles);
            const int nt = (int) tiles.size() / 4;
            uint16_t* dh = dev_n<uint16_t>((size_t) S * F);
            float* dy = dev_n<float>((size_t) S * C);
            k::experts_rdna_gu(L.dtab, dt, nt, cs.tg, L.bg, dx, C, F, dsg, dsu, gcap, ucap, dh, 0);
            if (mode == 0) CU(cudaMemcpy(dh0, dh, (size_t) S * F * 2, cudaMemcpyDeviceToDevice));
            k::experts_rdna_down(L.dtab, dt, nt, cs.td, 2 * L.bg, dh0, C, F, dy, 0);   // (every kernel: the old h)
            CU(cudaDeviceSynchronize());
            const auto h = host(dh, (size_t) S * F);
            const auto y = host(dy, (size_t) S * C);
            if (mode == 0) {
                h_ref = h, y_ref = y;
                size_t nz = 0, fin = 0;
                for (uint16_t v : h) nz += (v & 0x7FFF) != 0;
                for (float v : y) fin += std::isfinite(v) && v != 0.0f;
                std::printf("%s: %d rows of %d experts; the old kernel: %.1f%% of h nonzero, %.1f%% of y finite and "
                            "nonzero\n", cs.nm, S, E, 100.0 * nz / h.size(), 100.0 * fin / y.size());
            } else {
                size_t dh_n = 0, dy_n = 0;
                for (size_t i = 0; i < h.size(); ++i) dh_n += h[i] != h_ref[i];
                dy_n = std::memcmp(y.data(), y_ref.data(), y.size() * 4) ? 1 : 0;
                if (dy_n) {
                    dy_n = 0;
                    for (size_t i = 0; i < y.size(); ++i) dy_n += std::memcmp(&y[i], &y_ref[i], 4) != 0;
                }
                const bool ok = !dh_n && !dy_n;
                std::printf("  %s tiles of %d rows (%d tiles): h %zu of %zu differ, y %zu of %zu differ - %s\n",
                            ok ? "ok  " : "FAIL", g_tr, nt, dh_n, h.size(), dy_n, y.size(),
                            ok ? "the same bits" : "NOT the same");
                bad += !ok, ++cases;
            }
            for (void* p : {(void*) dt, (void*) dh, (void*) dy}) CU(cudaFree(p));
        }
        for (void* p : {(void*) dx, (void*) dsg, (void*) dsu, (void*) dh0}) CU(cudaFree(p));
        free_layer(L);
    }
    if (timing) {
        // IK2_RP_SHAPE=1: Inkling 2 Mini's layer (NVFP4, 128 experts); IK2_RP_T: the chunk's tokens (a list, a,b,c)
        const bool mini = std::getenv("IK2_RP_SHAPE") && std::atoi(std::getenv("IK2_RP_SHAPE")) == 1;
        const int C = mini ? 2304 : 4608, F = mini ? 1152 : 2304, E = mini ? 128 : 384, K = 8;
        std::vector<int> Ts = {2048, 400};
        if (const char* v = std::getenv("IK2_RP_T")) {
            Ts.clear();
            for (const char* p = v; *p;) {
                Ts.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p) ++p;
            }
        }
        const std::vector<int> tys = mini ? std::vector<int>{k::kNVFP4} : std::vector<int>{k::kIQ1_S, k::kIQ2_XXS};
        cudaEvent_t e0, e1;
        CU(cudaEventCreate(&e0));
        CU(cudaEventCreate(&e1));
        for (int tg : tys)
        for (int T : Ts) {
            Layer L = make_layer(tg, tg, C, F, E);
            // the picks: 8 different experts a token, an expert's weight log-normal (some experts loved, some rare)
            std::vector<double> wt(E);
            for (auto& v : wt) v = std::exp(0.6 * (frnd() + frnd() + frnd()));
            std::vector<int> cnt(E, 0);
            for (int t = 0; t < T; ++t) {
                std::vector<double> key(E);
                for (int e = 0; e < E; ++e) key[e] = -std::log((double) (rnd() >> 11) / (double) (1ull << 53) + 1e-18) / wt[e];
                std::vector<int> idx(E);
                for (int e = 0; e < E; ++e) idx[e] = e;
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return key[a] < key[b]; });
                for (int j = 0; j < K; ++j) ++cnt[idx[j]];
            }
            const int S = T * K;
            int used = 0, mx = 0;
            for (int n : cnt) used += n > 0, mx = std::max(mx, n);
            std::vector<uint16_t> x((size_t) S * C);
            for (auto& v : x) v = rnd_h16();
            std::vector<float> sg(S, 0.05f), su(S, 0.05f);
            uint16_t* dx = dev(x);
            float *dsg = dev(sg), *dsu = dev(su);
            uint16_t* dh = dev_n<uint16_t>((size_t) S * F);
            float* dy = dev_n<float>((size_t) S * C);
            std::printf("a layer, %d tokens (%d rows, %d of %d experts used, the most rows %d), type %d:\n", T, S, used, E,
                        mx, tg);
            for (int rep = 0; rep < 3; ++rep)
                for (int mode = 0; mode < 4; ++mode) {
                    k::experts_rdna_pf_set(mode);
                    const std::vector<int> tiles = make_tiles(cnt);
                    int* dt = dev(tiles);
                    const int nt = (int) tiles.size() / 4;
                    float ms[2];
                    for (int part = 0; part < 2; ++part) {
                        CU(cudaDeviceSynchronize());
                        CU(cudaEventRecord(e0));
                        if (part == 0) k::experts_rdna_gu(L.dtab, dt, nt, tg, L.bg, dx, C, F, dsg, dsu, 30.0f, 30.0f, dh, 0);
                        else k::experts_rdna_down(L.dtab, dt, nt, tg, 2 * L.bg, dh, C, F, dy, 0);
                        CU(cudaEventRecord(e1));
                        CU(cudaEventSynchronize(e1));
                        CU(cudaEventElapsedTime(&ms[part], e0, e1));
                    }
                    std::printf("  kernel %d (%d tiles of up to %d rows; n32 %d n64 %d): gate/up %.1f ms, down %.1f ms, both %.1f ms\n",
                                mode, nt, g_tr, g_n32, g_n64, ms[0], ms[1], ms[0] + ms[1]);
                    CU(cudaFree(dt));
                }
            for (void* p : {(void*) dx, (void*) dsg, (void*) dsu, (void*) dh, (void*) dy}) CU(cudaFree(p));
            free_layer(L);
        }
    }
    if (std::getenv("IK2_RP_DENSE")) {   // (a plain token's dense products: the weights read against the memory bus)
        cudaEvent_t e0, e1;
        CU(cudaEventCreate(&e0));
        CU(cudaEventCreate(&e1));
        struct Shape {
            int ty, N, K;
            const char* nm;
        };
        const Shape shapes[] = {{k::kQ6_K, 4608, 4608, "Q6_K 4608 x 4608"}, {k::kQ6_K, 9216, 4608, "Q6_K 9216 x 4608"},
                                {k::kQ6_K, 200064, 4608, "Q6_K 200064 x 4608 (the head)"},
                                {k::kQ8_0, 4608, 4608, "Q8_0 4608 x 4608"}, {k::kNVFP4, 2048, 2048, "NVFP4 2048 x 2048"},
                                {k::kNVFP4, 8192, 2048, "NVFP4 8192 x 2048"}};
        for (const Shape& sh : shapes) {
            const size_t bytes = (size_t) sh.N * sh.K / k::block_values(sh.ty) * k::block_bytes(sh.ty);
            std::vector<uint8_t> w(bytes);
            fill_blocks(sh.ty == k::kQ6_K ? k::kQ8_0 : sh.ty, w.data(), 0);
            for (size_t i = 0; i + 8 <= bytes; i += 8) {
                const uint64_t v = rnd() & 0x3F3F3F3F3F3F3F3Full;
                std::memcpy(w.data() + i, &v, 8);
            }
            uint8_t* dw = dev(w);
            std::vector<float> x(sh.K);
            for (auto& v : x) v = frnd();
            float* dx = dev(x);
            float* dy = dev_n<float>(sh.N);
            float best = 1e9f;
            for (int rep = 0; rep < 5; ++rep) {
                CU(cudaDeviceSynchronize());
                CU(cudaEventRecord(e0));
                for (int i = 0; i < 4; ++i) k::mv_blocks(sh.ty, dw, sh.N, sh.K, dx, dy, 0);
                CU(cudaEventRecord(e1));
                CU(cudaEventSynchronize(e1));
                float ms = 0;
                CU(cudaEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms / 4);
            }
            std::printf("dense %s: %.1f MB, %.3f ms a product, %.0f GB/s of weights\n", sh.nm, bytes / 1e6, best,
                        bytes / 1e6 / best);
            for (void* p : {(void*) dw, (void*) dx, (void*) dy}) CU(cudaFree(p));
        }
        // Inkling 2 Mini's dense matrices: Q8_0 held planar (mv_q8p: the values, then a block's scales)
        struct P8 {
            int N, K;
            const char* nm;
        };
        for (const P8& sh : {P8{3072, 2304, "3072 x 2304 (q, gate)"}, P8{1024, 2304, "1024 x 2304 (k, v)"},
                             P8{2304, 3072, "2304 x 3072 (o)"}, P8{201024, 2304, "201024 x 2304 (the head)"}}) {
            const size_t nv = (size_t) sh.N * sh.K;
            std::vector<int8_t> q(nv);
            for (size_t i = 0; i + 8 <= nv; i += 8) {
                const uint64_t v = rnd();
                std::memcpy(q.data() + i, &v, 8);
            }
            std::vector<uint16_t> d(nv / 32);
            for (auto& v : d) v = rnd_h16();
            int8_t* dq = dev(q);
            uint16_t* dd = dev(d);
            std::vector<float> x(sh.K);
            for (auto& v : x) v = frnd();
            float* dx = dev(x);
            float* dy = dev_n<float>(sh.N);
            float best = 1e9f;
            for (int rep = 0; rep < 5; ++rep) {
                CU(cudaDeviceSynchronize());
                CU(cudaEventRecord(e0));
                for (int i = 0; i < 4; ++i) k::mv_q8p(dq, dd, sh.N, sh.K, dx, dy, 0);
                CU(cudaEventRecord(e1));
                CU(cudaEventSynchronize(e1));
                float ms = 0;
                CU(cudaEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms / 4);
            }
            const double mb = (double) (nv + nv / 16) / 1e6;
            std::printf("dense Q8_0 planar %s: %.1f MB, %.3f ms a product, %.0f GB/s of weights\n", sh.nm, mb, best,
                        mb / best);
            for (void* p : {(void*) dq, (void*) dd, (void*) dx, (void*) dy}) CU(cudaFree(p));
        }
    }
    k::experts_rdna_pf_set(-1);
    if (!timing) std::printf("%d of %d cases the same bits\n", cases - bad, cases);
    return bad ? 1 : 0;
}
