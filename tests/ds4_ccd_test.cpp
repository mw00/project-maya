// tests/ds4_ccd_test.cpp - bit-exact equivalence of multi-L3-domain whole-expert EXL3 dispatch
// (exl3_experts_domains vs single-pool exl3_experts) across flow=0/1, split_cols=0/1, K2=4/5/6/8,
// mixed multi-token entries, and asymmetric domain thread weights, plus os::l3_core_groups() invariants.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <atomic>
#include <thread>
#include <vector>

#include "ds4_cpu_exl3.hpp"
#include "ds4_os.hpp"
#include "ds4_pool.hpp"

using namespace maya::ds4;
namespace kc = maya::kernels::cpu;

static int failures = 0;
#define EXPECT(cond)                                                                                      \
    do {                                                                                                  \
        if (!(cond)) {                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                          \
            ++failures;                                                                                   \
        }                                                                                                 \
    } while (0)

struct SynthExpert {
    int k2 = 6;
    std::vector<uint32_t> tr[3];
    std::vector<uint16_t> suh[3], svh[3];
    int k[3] = {}, n[3] = {};
};

static uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static SynthExpert make_expert(int E, int FF, int k2, uint64_t& rng) {
    SynthExpert ex;
    ex.k2 = k2;
    const int ks[3] = {E, E, FF};
    const int ns[3] = {FF, FF, E};
    for (int r = 0; r < 3; ++r) {
        ex.k[r] = ks[r];
        ex.n[r] = ns[r];
        const size_t words = (size_t) (ks[r] / 16) * (size_t) (ns[r] / 16) * (size_t) (4 * k2);
        ex.tr[r].resize(words);
        for (size_t i = 0; i < words; ++i) ex.tr[r][i] = (uint32_t) xorshift(rng);
        ex.suh[r].resize((size_t) ks[r]);
        ex.svh[r].resize((size_t) ns[r]);
        for (int i = 0; i < ks[r]; ++i) ex.suh[r][(size_t) i] = (xorshift(rng) & 1) ? 0x3C00 : 0xBC00;
        for (int i = 0; i < ns[r]; ++i) ex.svh[r][(size_t) i] = (xorshift(rng) & 1) ? 0x3C00 : 0xBC00;
    }
    return ex;
}

struct LaneBufs {
    std::vector<float> xh, xsb, acc, xhd, xsd, accd;
    Exl3Lane lane;
    void init(int E, int FF, int S, float* yd, int split_w) {
        const size_t GQ = (size_t) E / 256, DQ = (size_t) FF / 128;
        xh.assign((size_t) S * 2 * (size_t) E, 0.0f);
        xsb.assign((size_t) S * 2 * ((size_t) E / 128), 0.0f);
        acc.assign((size_t) S * 2 * GQ * (size_t) FF, 0.0f);
        xhd.assign((size_t) S * (size_t) FF, 0.0f);
        xsd.assign((size_t) S * ((size_t) FF / 128), 0.0f);
        accd.assign((size_t) S * DQ * (size_t) E, 0.0f);
        lane.E = E;
        lane.FF = FF;
        lane.NH = 1;
        lane.ff_stride = FF;
        lane.ff_off[0] = 0;
        lane.ff_n[0] = FF;
        lane.slots = S;
        lane.lim = 7.0f;
        lane.xh = xh.data();
        lane.xsb = xsb.data();
        lane.acc = acc.data();
        lane.xhd = xhd.data();
        lane.xsd = xsd.data();
        lane.accd = accd.data();
        lane.yd = yd;
        lane.split_w = split_w;
        lane.alloc_counters(1);
    }
};

static void run_shape_cases(int E, int FF, const int* ws, int max_nd, const int* nes, int n_nes) {
    const int S = 112, T = 8;
    uint64_t rng = 0xC0FFEE123456789ULL;
    std::vector<float> x((size_t) T * (size_t) E);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = 0.05f * std::sin(0.13f * (float) i + 0.7f);

    const int k2s[4] = {4, 5, 6, 8};
    std::vector<SynthExpert> exps;
    for (int i = 0; i < 12; ++i) exps.push_back(make_expert(E, FF, k2s[i % 4], rng));

    auto part = [&](int e, int /*X*/, int r) -> kc::Exl3Part {
        const SynthExpert& se = exps[(size_t) e];
        kc::Exl3Part p;
        p.trellis = se.tr[r].data();
        p.suh = se.suh[r].data();
        p.svh = se.svh[r].data();
        p.k = se.k[r];
        p.n = se.n[r];
        p.k2 = se.k2;
        return p;
    };

    Pool p0(3, {}, 200);
    Pool p1(2, {}, 200);
    Pool p2(2, {}, 200);
    Pool* plist[3] = {&p0, &p1, &p2};

    for (int ni = 0; ni < n_nes; ++ni) {
        const int ne = nes[ni];
        std::vector<LaneEnt> ents((size_t) ne);
        int sl = 0;
        for (int i = 0; i < ne; ++i) {
            ents[(size_t) i].e = i % (int) exps.size();
            ents[(size_t) i].slot0 = sl;
            const int ntok = 1 + (i % 6);
            ents[(size_t) i].n = ntok;
            for (int t = 0; t < ntok; ++t) ents[(size_t) i].tok[t] = (i + t) % T;
            sl += ntok;
        }
        EXPECT(sl <= S);
        std::vector<float> ref_yd((size_t) S * (size_t) E, 0.0f);
        LaneBufs ref_buf;
        ref_buf.init(E, FF, S, ref_yd.data(), 0);
        auto run_ref = [&](int n, const std::function<void(int)>* f, int /*st*/) {
            p0.start(n, f[0]);
            p0.help();
            p0.wait();
        };
        auto nop = [](int) {};
        exl3_experts(ref_buf.lane, x.data(), (size_t) E, ents.data(), ne, part, run_ref, nop, false);

        for (int nd = 1; nd <= max_nd; ++nd) {
            for (int flow_i = 0; flow_i < 2; ++flow_i) {
                for (int split_i = 0; split_i < 2; ++split_i) {
                    std::vector<float> got_yd((size_t) S * (size_t) E, -999.0f);
                    LaneBufs dbufs[3];
                    const Exl3Lane* lanes[3];
                    for (int d = 0; d < nd; ++d) {
                        dbufs[d].init(E, FF, S, got_yd.data(), split_i ? ws[d] : 0);
                        lanes[d] = &dbufs[d].lane;
                    }
                    auto run_doms = [&](int n_dom, const int* counts, const std::function<void(int)>* fns, int /*st*/) {
                        for (int d = 0; d < n_dom; ++d)
                            if (counts[d] > 0) plist[d]->start(counts[d], fns[d]);
                        if (counts[0] > 0) plist[0]->help();
                        for (int d = n_dom - 1; d >= 0; --d)
                            if (counts[d] > 0) plist[d]->wait();
                    };
                    exl3_experts_domains(lanes, ws, nd, x.data(), (size_t) E, ents.data(), ne, part, run_doms, nop,
                                         flow_i != 0);
                    const bool same = std::memcmp(ref_yd.data(), got_yd.data(), (size_t) sl * (size_t) E * sizeof(float)) == 0;
                    if (!same) {
                        std::fprintf(stderr, "MISMATCH E=%d FF=%d ne=%d nd=%d flow=%d split=%d\n",
                                     E, FF, ne, nd, flow_i, split_i);
                    }
                    EXPECT(same);
                }
            }
        }
    }
}

static void test_bit_exact_domains() {
    // 1. Power-of-2 bands (GB=2, DB=4) with ne up to 16 and en.n up to 6
    const int nes1[7] = {1, 2, 3, 5, 8, 12, 16};
    const int ws1[3] = {8, 4, 2};
    run_shape_cases(512, 256, ws1, 3, nes1, 7);
    // 2. Non-power-of-2 odd GB=3, DB=6 (E=768, FF=384) with non-divisor weights {8, 3, 5}
    //    (specifically catches swapped threads/bands in exl3_split_runs!)
    const int nes2[4] = {1, 2, 4, 7};
    const int ws2[3] = {8, 3, 5};
    run_shape_cases(768, 384, ws2, 3, nes2, 4);
    // 3. Non-power-of-2 GB=3, DB=10 (E=1280, FF=384) with 6-core-CCD weights {6, 3}
    //    (mirrors DeepSeek-V4.1-Flash DB=40/GB=18 band divisibility on Ryzen 9900X/7900X)
    const int nes3[3] = {1, 2, 5};
    const int ws3[2] = {6, 3};
    run_shape_cases(1280, 384, ws3, 2, nes3, 3);
}

static void test_l3_topology_probe() {
    const auto doms = os::l3_core_groups();
    std::set<int> seen;
    for (size_t i = 0; i < doms.size(); ++i) {
        EXPECT(!doms[i].cores.empty());
        if (i > 0) EXPECT(doms[i - 1].cache_bytes >= doms[i].cache_bytes);
        for (const os::Core& c : doms[i].cores) {
            EXPECT(!c.cpus.empty());
            for (int cpu : c.cpus) {
                EXPECT(cpu >= 0);
                EXPECT(seen.insert(cpu).second);
            }
        }
    }
    std::fprintf(stderr, "ds4_ccd_test: detected %zu L3 domain(s), %zu unique logical CPUs\n",
                 doms.size(), seen.size());
}

static void test_ccd_run_flat_and_weighted_partition() {
    // 1. Skewed ascending item weights (mimicking pick_cpu_experts() sorted ascending by row count).
    const int n_exp = 16;
    int exp_w[n_exp];
    int64_t tot_w = 0;
    for (int i = 0; i < n_exp; ++i) {
        exp_w[i] = 1 + i * 2;
        tot_w += exp_w[i];
    }
    const int dom_w[2] = {8, 4};   // 8T CCD0 + 4T CCD1 (2:1)
    int off[8] = {}, cnt[8] = {};
    const int ad = ccd_partition_weighted(n_exp, exp_w, dom_w, 2, off, cnt);
    EXPECT(ad == 2);
    EXPECT(off[0] == 0 && cnt[0] + cnt[1] == n_exp && off[1] == cnt[0]);
    // Weighted split puts ~2/3 of total row weight on dom0 (~13..14 light items) and ~1/3 on dom1 (~2..3 heavy items),
    // NOT an unweighted 11/5 split that dumps >55% of work onto the smaller 4T CCD1.
    int64_t w0 = 0, w1 = 0;
    for (int i = 0; i < cnt[0]; ++i) w0 += exp_w[i];
    for (int i = off[1]; i < off[1] + cnt[1]; ++i) w1 += exp_w[i];
    EXPECT(w0 + w1 == tot_w);
    EXPECT(w0 > w1);
    EXPECT(std::llabs(w0 * 3 - tot_w * 2) <= 3 * exp_w[n_exp - 1]);

    // 2. Large int64 weights (overflow check: would overflow 32-bit int if not int64_t).
    const int big_w[4] = {1000000000, 1000000000, 1000000000, 1000000000};
    const int dom3[3] = {8, 4, 4};
    const int ad_big = ccd_partition_weighted(4, big_w, dom3, 3, off, cnt);
    EXPECT(ad_big == 3 && cnt[0] == 2 && cnt[1] == 1 && cnt[2] == 1);

    // 3. n_items < nd leaves trailing domains at 0; zero/negative guards.
    const int ad_small = ccd_partition_weighted(1, big_w, dom3, 3, off, cnt);
    EXPECT(ad_small == 1 && off[0] == 0 && cnt[0] == 1 && cnt[1] == 0 && cnt[2] == 0);
    EXPECT(ccd_partition_weighted(0, nullptr, dom3, 3, off, cnt) == 0);

    // 4. ccd_run_flat correctness across unit=1,2, M==1 sub-split, and n_items < nd.
    Pool p0(3, {}, 200);
    Pool p1(2, {}, 200);
    Pool p2(2, {}, 200);
    Pool* plist[3] = {&p0, &p1, &p2};
    for (int unit : {1, 2}) {
        for (int n_items : {1, 2, 5, 16}) {
            std::vector<int> w((size_t) n_items);
            for (int i = 0; i < n_items; ++i) w[(size_t) i] = 1 + i * 3;
            std::vector<std::atomic<int>> hits((size_t) (n_items * unit));
            for (auto& a : hits) a.store(0, std::memory_order_relaxed);
            ccd_run_flat(plist, dom3, 3, n_items, unit, w.data(), [&](int j) {
                hits[(size_t) j].fetch_add(1, std::memory_order_relaxed);
            });
            for (int j = 0; j < n_items * unit; ++j) EXPECT(hits[(size_t) j].load() == 1);
        }
    }

    // 5. Concurrent #2113 lock-order stress test: two threads calling ccd_run_flat simultaneously across 3 pools.
    std::atomic<int> bad_sum{0};
    auto stress = [&](int seed) {
        for (int it = 0; it < 200; ++it) {
            const int n = 1 + ((it + seed) % 12);
            const int u = 1 + ((it + seed) & 1);
            std::vector<int> out((size_t) (n * u), 0);
            ccd_run_flat(plist, dom3, 3, n, u, nullptr, [&](int j) { out[(size_t) j] = j + seed + 1; });
            for (int j = 0; j < n * u; ++j)
                if (out[(size_t) j] != j + seed + 1) bad_sum.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::thread t1(stress, 10), t2(stress, 200);
    t1.join();
    t2.join();
    EXPECT(bad_sum.load() == 0);

    // 5b. ccd_io_reserve: reserve cfg_readers when ExpertStore is active, or 2 cores when inactive.
    EXPECT(ccd_io_reserve(8, true, 8) == 4);
    EXPECT(ccd_io_reserve(8, true, 4) == 4);
    EXPECT(ccd_io_reserve(8, true, 1) == 2);
    EXPECT(ccd_io_reserve(8, false, 8) == 2);
    EXPECT(ccd_io_reserve(8, false, 4) == 2);
    EXPECT(ccd_io_reserve(6, false, 8) == 2);
    EXPECT(ccd_io_reserve(4, false, 8) == 2);
    EXPECT(ccd_io_reserve(2, false, 8) == 1);
    EXPECT(ccd_io_reserve(1, true, 8) == 0);

    // 6. Exl3Lane::alloc_counters safety when slots == 0 (must not return non-null 0-byte allocation).
    Exl3Lane zlane;
    zlane.alloc_counters(1);
    EXPECT(zlane.cnt == nullptr);
    zlane.slots = 16;
    zlane.alloc_counters(0);
    EXPECT(zlane.cnt == nullptr);
    zlane.alloc_counters(1);
    EXPECT(zlane.cnt != nullptr);
}

int main() {
    test_bit_exact_domains();
    test_ccd_run_flat_and_weighted_partition();
    test_l3_topology_probe();
    if (failures == 0) std::fprintf(stderr, "ds4_ccd_test: ALL OK\n");
    else std::fprintf(stderr, "ds4_ccd_test: %d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
