// tests/ik2_rdna_iq_test.cu - AMD (HIP) only: the IQ1_S / IQ2_XXS expert kernels of ik2_rdna_iq.inc against the
// generic kernels they stand in for, bit for bit, at Inkling 2 Small's sizes: a token's picks (experts_gate_up_swiglu
// / experts_down) and a verify window's groups (experts_gate_up_swiglu_mem / experts_down_mem), every pairing of the
// two types for gate / up / down.  IK2_RQ_TIME=1: also the time of each (ms a launch pair, old and new alternated).
// IK2_RQ_PROBE=1 (a build with -DRQ_PROBE=1): a pick's dots as floats against the generic row_dot_pair's.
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
        if (type == k::kNVFP4) {   // (four E4M3 scales: no top exponent bit)
            for (int i = 0; i < 4; ++i) q[i] &= 0x3F;
            continue;
        }
        uint16_t h = (uint16_t) (q[0] | (q[1] << 8));
        h = (uint16_t) ((h & 0x83FF) | ((uint16_t) (8 + (h >> 10) % 8) << 10));
        q[0] = (uint8_t) h, q[1] = (uint8_t) (h >> 8);
    }
}

#ifdef RQ_PROBE
namespace ik2 { namespace k {
void experts_rdna_iq_probe(const uint8_t* wg, const uint8_t* wu, int ty, const float* x, int C, int F, float sgs,
                           float sus, float* out_old, uint16_t* h_old, float* out_new, cudaStream_t s);
} }
// a pick's gate and up dots as floats: the generic row_dot_pair's against these kernels', and where the generic
// kernel's zeros of h lie (by g and by u's sign)
static size_t probe_rows(int ty, const uint8_t* dblob, size_t bg, const float* dx, const uint16_t* h_real, float sg,
                         float su, int C, int F) {
    float *oo = dev_n<float>(2 * (size_t) F), *on = dev_n<float>(2 * (size_t) F);
    uint16_t* ho = dev_n<uint16_t>(F);
    ik2::k::experts_rdna_iq_probe(dblob, dblob + bg, ty, dx, C, F, sg, su, oo, ho, on, 0);
    const auto a = host(oo, 2 * (size_t) F), b = host(on, 2 * (size_t) F);
    const auto ha = host(ho, (size_t) F), hr = host(h_real, (size_t) F);
    size_t d = 0, dho = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
    int z[2][2][2] = {};
    for (int i = 0; i < F; ++i) {
        dho += ha[i] != hr[i];
        if (!(hr[i] & 0x7FFF)) ++z[a[2 * i] * sg < -88.8f][a[2 * i + 1] * su > 0][hr[i] >> 15];
    }
    std::printf("    probe: dots %zu of %zu differ; a copy of the generic SwiGLU: %zu of %d h differ; the generic zeros "
                "(+ / -): sigmoid 0, u <= 0: %d / %d, u > 0: %d / %d; else u <= 0: %d / %d, u > 0: %d / %d\n",
                d, a.size(), dho, F, z[1][0][0], z[1][0][1], z[1][1][0], z[1][1][1], z[0][0][0], z[0][0][1], z[0][1][0],
                z[0][1][1]);
    for (void* p : {(void*) oo, (void*) on, (void*) ho}) CU(cudaFree(p));
    return d;
}
#endif

// a set: a model's sizes and its two expert types - every pairing of them for gate / up / down
static int run_set(const int C, const int F, const int ty0, const int ty1, const char* tn0, const char* tn1,
                   const bool by_groups) {
    const int K = 8;
    const int E = std::getenv("IK2_RQ_E") ? std::atoi(std::getenv("IK2_RQ_E")) : 48;
    const bool timing = std::getenv("IK2_RQ_TIME") != nullptr;
    const bool probe = std::getenv("IK2_RQ_PROBE") != nullptr;
    const int reps = 6;
    int bad = 0;
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    auto timed = [&](auto&& f) {
        CU(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) f();
        CU(cudaEventRecord(e1));
        CU(cudaEventSynchronize(e1));
        float ms = 0;
        CU(cudaEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };
    const int types[2] = {ty0, ty1};
    const char* tn[2] = {tn0, tn1};
    for (int combo = 0; combo < 8; ++combo) {
        const int tg = types[combo & 1], tu = types[(combo >> 1) & 1], td = types[(combo >> 2) & 1];
        if (std::getenv("IK2_RQ_COMBO") && std::atoi(std::getenv("IK2_RQ_COMBO")) != combo) continue;
        if (!std::getenv("IK2_RQ_COMBO") && (timing || probe) && tg != tu) continue;
        const size_t bg = (size_t) F * C / k::block_values(tg) * k::block_bytes(tg);
        const size_t bu = (size_t) F * C / k::block_values(tu) * k::block_bytes(tu);
        const size_t bd = (size_t) C * F / k::block_values(td) * k::block_bytes(td);
        const size_t be = bg + bu + bd + 6;   // (+ 6: experts at odd addresses)
        std::vector<uint8_t> pool(be * E);
        for (int e = 0; e < E; ++e) {
            uint8_t* p = pool.data() + (size_t) e * be + (e % 3) * 2;
            fill_blocks(tg, p, (size_t) F * C), fill_blocks(tu, p + bg, (size_t) F * C);
            fill_blocks(td, p + bg + bu, (size_t) C * F);
        }
        uint8_t* dpool = dev(pool);
        std::vector<const uint8_t*> tab(E);
        for (int e = 0; e < E; ++e) tab[e] = dpool + (size_t) e * be + (e % 3) * 2;
        const uint8_t** dtab = dev(tab);
        std::vector<float> sgt(E), sut(E);
        for (int e = 0; e < E; ++e) sgt[e] = 0.5f + std::fabs(frnd()), sut[e] = 0.5f + std::fabs(frnd());
        float *dsg_t = dev(sgt), *dsu_t = dev(sut);
        std::printf("gate %s, up %s, down %s (%d experts of %.1f MiB)\n", tn[combo & 1], tn[(combo >> 1) & 1],
                    tn[(combo >> 2) & 1], E, (double) be / 1048576.0);
        for (int T : {1, 2, 4, 8}) {
            const int S = T * K;
            std::vector<int> top(S);
            for (int t = 0; t < T; ++t) {   // (K distinct experts a token; a window's tokens share some: the first
                                            //  E / 4 experts are three times as likely)
                for (int j = 0; j < K;) {
                    int e = (int) (rnd() % (uint64_t) (E + E / 2));
                    if (e >= E) e = (e - E) % (E / 4 > 0 ? E / 4 : 1);
                    bool dup = false;
                    for (int i = 0; i < j; ++i) dup = dup || top[t * K + i] == e;
                    if (!dup) top[t * K + j++] = e;
                }
            }
            std::vector<float> xv((size_t) T * C);
            for (auto& v : xv) v = 2.0f * frnd();
            for (int i = 0; i < 64; ++i) xv[(size_t) (rnd() % xv.size())] = 0.0f;   // (zeros: the sign of a zero sum)
            float* dx = dev(xv);
            std::vector<float> wv(S, 0.125f);
            float* dw = dev(wv);
            int* dtop = dev(top);
            // the window's groups
            const uint8_t** gblob = dev_n<const uint8_t*>(S);
            int *gn = dev_n<int>(S), *gtok = dev_n<int>((size_t) S * k::kGroupMax), *grow = dev_n<int>((size_t) S * k::kGroupMax);
            int* ginv = dev_n<int>(S);
            float *gsg = dev_n<float>(S), *gsu = dev_n<float>(S), *gwt = dev_n<float>(S);
            k::group_route(dtop, dw, S, K, dtab, dsg_t, dsu_t, nullptr, gblob, gn, gtok, grow, gsg, gsu, gwt, ginv, 0);
            const auto hn = host(gn, (size_t) S);
            int groups = 0, shared = 0;
            for (int g = 0; g < S; ++g) groups += hn[g] > 0, shared += hn[g] > 1 ? hn[g] : 0;
            // a token's picks (token 0's, as the one-token path has them)
            std::vector<const uint8_t*> bl(K);
            std::vector<float> sg1(K), su1(K);
            for (int j = 0; j < K; ++j) bl[j] = tab[top[j]], sg1[j] = sgt[top[j]], su1[j] = sut[top[j]];
            const uint8_t** dbl = dev(bl);
            float *dsg1 = dev(sg1), *dsu1 = dev(su1);
            int* tok0 = dev(std::vector<int>(K, 0));
            uint16_t* h[2] = {dev_n<uint16_t>((size_t) S * F), dev_n<uint16_t>((size_t) S * F)};
            float* y[2] = {dev_n<float>((size_t) S * C), dev_n<float>((size_t) S * C)};
            auto run = [&](int which, bool gu, bool down) {
                if (T == 1) {
                    if (gu) k::experts_gate_up_swiglu(dbl, tok0, K, tg, tu, bg, dx, C, F, dsg1, dsu1, 20, 20, h[which], 0);
                    if (down) k::experts_down(dbl, K, td, bg + bu, h[which], C, F, y[which], 0);
                } else {
                    if (gu) k::experts_gate_up_swiglu_mem(gblob, gn, gtok, grow, S, tg, tu, bg, dx, C, F, gsg, gsu, 20, 20, h[which], 0);
                    if (down) k::experts_down_mem(gblob, gn, grow, S, td, bg + bu, h[which], C, F, y[which], 0);
                }
            };
            k::experts_rdna_iq_set(0);
            run(0, true, true);
            const auto h_old = host(h[0], (size_t) S * F);
            const auto y_old = host(y[0], (size_t) S * C);
            if (T > 1 && !probe && by_groups) {   // a short prompt's groups (experts_*_g): the groups that hold a row, packed
                const auto hb = host(gblob, (size_t) S);
                const auto ht = host(gtok, (size_t) S * k::kGroupMax), hr = host(grow, (size_t) S * k::kGroupMax);
                std::vector<const uint8_t*> cb;
                std::vector<int> cn, ct, cr;
                for (int g = 0; g < S; ++g) {
                    if (hn[g] <= 0) continue;
                    cb.push_back(hb[g]), cn.push_back(hn[g]);
                    for (int m = 0; m < k::kGroupMax; ++m) {
                        ct.push_back(m < hn[g] ? ht[(size_t) g * k::kGroupMax + m] : 0);
                        cr.push_back(m < hn[g] ? hr[(size_t) g * k::kGroupMax + m] : 0);
                    }
                }
                const int NG = (int) cb.size();
                const uint8_t** dcb = dev(cb);
                int *dcn = dev(cn), *dct = dev(ct), *dcr = dev(cr);
                std::vector<uint16_t> hg[2];
                std::vector<float> yg[2];
                float tg_[2][2] = {{1e9f, 1e9f}, {1e9f, 1e9f}};
                for (int w = 0; w < 2; ++w) {
                    k::experts_rdna_iq_set(w);
                    CU(cudaMemset(h[1], 0xEE, (size_t) S * F * 2));
                    CU(cudaMemset(y[1], 0xEE, (size_t) S * C * 4));
                    k::experts_gate_up_swiglu_g(dcb, dcn, dct, dcr, NG, tg, tu, bg, dx, C, F, gsg, gsu, 20, 20, h[1], 0);
                    hg[w] = host(h[1], (size_t) S * F);
                    CU(cudaMemcpy(h[1], h[0], (size_t) S * F * 2, cudaMemcpyDeviceToDevice));
                    k::experts_down_g(dcb, dcn, dcr, NG, td, bg + bu, h[1], C, F, y[1], 0);
                    yg[w] = host(y[1], (size_t) S * C);
                    if (timing)
                        for (int rep = 0; rep < 3; ++rep) {
                            tg_[w][0] = std::min(tg_[w][0], timed([&] { k::experts_gate_up_swiglu_g(dcb, dcn, dct, dcr, NG, tg, tu, bg, dx, C, F, gsg, gsu, 20, 20, h[1], 0); }));
                            tg_[w][1] = std::min(tg_[w][1], timed([&] { k::experts_down_g(dcb, dcn, dcr, NG, td, bg + bu, h[1], C, F, y[1], 0); }));
                        }
                }
                size_t d0h = 0, d0y = 0, d1h = 0, d1y = 0;
                for (size_t i = 0; i < h_old.size(); ++i) d0h += hg[0][i] != h_old[i], d1h += hg[1][i] != hg[0][i];
                for (size_t i = 0; i < y_old.size(); ++i)
                    d0y += std::memcmp(&yg[0][i], &y_old[i], 4) != 0, d1y += std::memcmp(&yg[1][i], &yg[0][i], 4) != 0;
                std::printf("  %d tokens by groups (%d): generic groups against the one-token rows h %zu, y %zu differ; "
                            "these kernels against the generic groups h %zu, y %zu differ%s\n",
                            T, NG, d0h, d0y, d1h, d1y, d1h + d1y ? "" : "  - the same bits");
                if (timing)
                    std::printf("  time by groups, %d tokens: gate/up %.3f -> %.3f ms, down %.3f -> %.3f ms\n", T,
                                tg_[0][0], tg_[1][0], tg_[0][1], tg_[1][1]);
                bad += d1h + d1y != 0;
                for (void* p : {(void*) dcb, (void*) dcn, (void*) dct, (void*) dcr}) CU(cudaFree(p));
                k::experts_rdna_iq_set(0);
            }
            auto compare = [&](int var) {
                k::experts_rdna_iq_set(1);
                CU(cudaMemset(h[1], 0xEE, (size_t) S * F * 2));
                CU(cudaMemset(y[1], 0xEE, (size_t) S * C * 4));
                run(1, true, false);
                const auto h_new = host(h[1], (size_t) S * F);
                // (down from the generic kernels' h, so that its rows are compared on their own)
                CU(cudaMemcpy(h[1], h[0], (size_t) S * F * 2, cudaMemcpyDeviceToDevice));
                run(1, false, true);
                const auto y_new = host(y[1], (size_t) S * C);
                size_t dh = 0, dy = 0;
                for (size_t i = 0; i < h_old.size(); ++i) dh += h_old[i] != h_new[i];
                if (dh && std::getenv("IK2_RQ_WHERE")) {
                    int by8[8] = {0}, shown = 0, zo[4][2] = {{0}}, zn[4][2] = {{0}};
                    for (size_t i = 0; i < h_old.size(); ++i) {
                        if ((h_old[i] & 0x7FFF) == 0) ++zo[(i % F) % 4][h_old[i] >> 15];
                        if ((h_new[i] & 0x7FFF) == 0) ++zn[(i % F) % 4][h_new[i] >> 15];
                    }
                    for (int q = 0; q < 4; ++q)
                        std::printf("    row %% 4 = %d: zeros old +%d -%d, new +%d -%d\n", q, zo[q][0], zo[q][1], zn[q][0], zn[q][1]);
                    std::vector<int> byg((size_t) S, 0);
                    for (size_t i = 0; i < h_old.size(); ++i)
                        if (h_old[i] != h_new[i]) {
                            ++by8[(i % F) % 8], ++byg[i / F];
                            if (shown++ < 1) std::printf("    h[%zu][%zu] %04x against %04x\n", i / F, i % F, h_old[i], h_new[i]);
                        }
                    std::printf("    by row %% 8:");
                    for (int q = 0; q < 8; ++q) std::printf(" %d", by8[q]);
                    std::printf(" | by slot:");
                    for (int q = 0; q < S && q < 16; ++q) std::printf(" %d", byg[q]);
                    std::printf("\n");
                }
                for (size_t i = 0; i < y_old.size(); ++i) dy += std::memcmp(&y_old[i], &y_new[i], 4) != 0;
                std::printf("  %d token%s, %d groups (%d rows in shared groups)%s: h %zu of %zu differ, y %zu of %zu differ%s\n",
                            T, T > 1 ? "s" : "", T == 1 ? K : groups, T == 1 ? 0 : shared,
                            var < 0 ? "" : (" var " + std::to_string(var)).c_str(), dh, h_old.size(), dy, y_old.size(),
                            dh + dy ? "" : "  - the same bits");
                return dh + dy;
            };
            if (probe) {
#ifdef RQ_PROBE
                if (T == 1 && tg == tu) bad += probe_rows(tg, bl[0], bg, dx, h[0], sg1[0], su1[0], C, F) != 0;
#endif
            } else {
                bad += compare(-1) != 0;
            }
            if (timing) {
                float t[2][2] = {{1e9f, 1e9f}, {1e9f, 1e9f}};
                for (int rep = 0; rep < 3; ++rep)
                    for (int w = 0; w < 2; ++w) {
                        k::experts_rdna_iq_set(w);
                        t[w][0] = std::min(t[w][0], timed([&] { run(w, true, false); }));
                        t[w][1] = std::min(t[w][1], timed([&] { run(w, false, true); }));
                    }
                std::printf("  time, %d token%s: gate/up %.3f -> %.3f ms, down %.3f -> %.3f ms; a layer %.3f -> %.3f ms "
                            "(%.2fx), a row of 48 layers %.1f -> %.1f ms\n",
                            T, T > 1 ? "s" : "", t[0][0], t[1][0], t[0][1], t[1][1], t[0][0] + t[0][1], t[1][0] + t[1][1],
                            (t[0][0] + t[0][1]) / (t[1][0] + t[1][1]), 48 * (t[0][0] + t[0][1]) / T, 48 * (t[1][0] + t[1][1]) / T);
            }
            for (void* p : {(void*) dx, (void*) dw, (void*) dtop, (void*) gblob, (void*) gn, (void*) gtok, (void*) grow,
                            (void*) ginv, (void*) gsg, (void*) gsu, (void*) gwt, (void*) dbl, (void*) dsg1, (void*) dsu1,
                            (void*) tok0, (void*) h[0], (void*) h[1], (void*) y[0], (void*) y[1]})
                CU(cudaFree(p));
        }
        for (void* p : {(void*) dpool, (void*) dtab, (void*) dsg_t, (void*) dsu_t}) CU(cudaFree(p));
    }
    k::experts_rdna_iq_set(-1);
    return bad;
}

int main() {
    // IK2_RQ_SET=0: Inkling 2 Small's sizes and types only, 1: Inkling 2 Mini's (NVFP4, its last layers Q8_0)
    const int set = std::getenv("IK2_RQ_SET") ? std::atoi(std::getenv("IK2_RQ_SET")) : -1;
    int bad = 0;
    if (set != 1) bad += run_set(4608, 2304, k::kIQ1_S, k::kIQ2_XXS, "IQ1_S", "IQ2_XXS", true);
    if (set != 0) bad += run_set(2304, 1152, k::kNVFP4, k::kQ8_0, "NVFP4", "Q8_0", false);
    std::printf(bad ? "ik2_rdna_iq_test: FAILED (%d)\n" : "ik2_rdna_iq_test: every row the generic kernels' bits\n", bad);
    return bad ? 1 : 0;
}
