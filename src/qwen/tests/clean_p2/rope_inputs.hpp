// rope_inputs.hpp - the same deterministic input set for the old / new rope kernels on a device (rope_old_new_dev.cu, rope_old_new_sycl.cpp).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <vector>

struct RopeItem { float theta, fs, lo, hi, ext, attn; int pair; };

inline std::vector<RopeItem> make_rope_inputs(int n) {
    std::mt19937_64 rng(4242);
    const float fss[] = {1.0f, 0.5f, 0.25f, 0.125f, 0.4f, 1.0f / 3.0f};
    const float exts[] = {0.0f, 1.0f, 0.5f, 2.0f};
    const float attns[] = {1.0f, 1.2f, 0.9f, 1.4f};
    const double bases[] = {1e4, 1e6, 1e7, 5e5};
    const int nrots[] = {64, 128, 8, 256};
    std::vector<RopeItem> v;
    v.reserve(n);
    for (int i = 0; i < n; ++i) {
        const int nr = nrots[rng() % 4];
        const int pair = (int)(rng() % (nr / 2));
        const double base = bases[rng() % 4];
        const double pos = (i % 5 == 0) ? (double)(rng() % 100) : (double)(rng() % (1u << 21));
        RopeItem it;
        it.theta = (float)(pos * std::pow(base, -2.0 * pair / nr));
        it.fs = fss[rng() % 6];
        it.lo = (float)(rng() % 20);
        it.hi = it.lo + (float)(rng() % 24) - (rng() % 7 == 0 ? 3.0f : 0.0f);   // includes high <= low (the 0.001 floor)
        it.ext = exts[rng() % 4];
        it.attn = attns[rng() % 4];
        it.pair = pair;
        v.push_back(it);
    }
    return v;
}
