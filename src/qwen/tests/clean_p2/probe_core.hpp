// probe_core.hpp - shared pieces of the dot-kernel probes: the lane partition of a block's elements.
#pragma once
#include "probe_blocks.hpp"

using namespace maya::qwen::quant;

struct LanePartition {
    int nclasses = 0;
    int anomalies = 0;
    std::vector<int> cls;   // class id per element (classes numbered by first element)
};

// Two elements (i, j) with all other products zero: the result is fl(D*float(p_i + p_j)) when they share an integer lane, fl(fl(D*p_i) + fl(D*p_j)) otherwise.
inline LanePartition lane_partition(const ProbeType& t, const DotKernel* k, std::mt19937_64& rng, int trials, int only_first = -1) {
    const int n = t.elems;
    std::vector<std::vector<int>> same(n, std::vector<int>(n, 0)), diff(n, std::vector<int>(n, 0)), neither(n, std::vector<int>(n, 0));
    for (int i = 0; i < n; ++i) {
        if (only_first >= 0 && i != only_first) continue;
        for (int j = i + 1; j < n; ++j)
            for (int tr = 0; tr < trials; ++tr) {
                ProbeRow r(t, 1);
                r.zero_bsums = true;
                r.randomize_scales(rng);
                const int p1 = r.set_product(0, i, rng), p2 = r.set_product(0, j, rng);
                float oracle = 0;
                k->fn(n, &oracle, r.w.data(), r.a.data());
                const float D = r.D(0);
                const float hs = D * (float)(p1 + p2);
                const float hd = D * (float)p1 + D * (float)p2;
                const bool es = std::memcmp(&oracle, &hs, 4) == 0, ed = std::memcmp(&oracle, &hd, 4) == 0;
                if (es && !ed) ++same[i][j];
                else if (ed && !es) ++diff[i][j];
                else if (!es && !ed) ++neither[i][j];
            }
    }
    LanePartition lp;
    lp.cls.assign(n, -1);
    for (int i = 0; i < n; ++i) {
        if (lp.cls[i] < 0) lp.cls[i] = lp.nclasses++;
        if (only_first >= 0 && i != only_first) continue;
        for (int j = i + 1; j < n; ++j) {
            if (neither[i][j] > 0 || (same[i][j] > 0 && diff[i][j] > 0)) ++lp.anomalies;
            if (same[i][j] > 0 && diff[i][j] == 0 && neither[i][j] == 0) lp.cls[j] = lp.cls[i];
        }
    }
    return lp;
}

inline void print_partition(const LanePartition& lp, int n) {
    printf("classes: %d, anomalous pairs: %d\n", lp.nclasses, lp.anomalies);
    for (int c = 0; c < lp.nclasses; ++c) {
        printf("lane %d:", c);
        int run0 = -1, prev = -2;
        auto flush = [&]() { if (run0 >= 0) { if (prev == run0) printf(" %d", run0); else printf(" %d-%d", run0, prev); } };
        for (int i = 0; i < n; ++i)
            if (lp.cls[i] == c) {
                if (i == prev + 1 && run0 >= 0) prev = i;
                else { flush(); run0 = prev = i; }
            }
        flush();
        printf("\n");
    }
}
