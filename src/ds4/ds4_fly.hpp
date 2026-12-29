// src/ds4/ds4_fly.hpp - opt-in approximate speculative verification after "FLy" (arXiv:2511.22972), as a pure function on
// the verify window's picks so it can be unit-tested without a GPU.
//
// A verify window has n drafts d_0 .. d_{n-1} and the target's pick at each of its n + 1 rows: pick[k] is what the
// target takes at row k given the window's own tokens before it (y, d_0 .. d_{k-1}) - the draft itself when the
// speculative rule kept it (greedy: pick[k] == d_k means d_k is the argmax), else the correction.  The exact rule keeps
// the drafts up to the first k with pick[k] != d_k.
//
// With a lookahead window w > 0 a mismatch at k is DEFERRED - d_k kept all the same - when
//   (1) the w drafts after it exist in the window (k + w <= n - 1) and every one of them matches its pick
//       (pick[k + j] == d_{k + j}, j = 1 .. w: rows already computed in this forward pass, with d_k as their context),
//   (2) the guard accepts d_k on the target's row k: its rank among the row's logits is below topk (topk <= 0: no rank
//       check) and p(d_k) / p(max) >= min_p (min_p <= 0: no check) - so a token the target finds wild is never kept,
//       whatever follows it.
// A deferral moves on to k + 1, where the rule applies again (chained).  The first mismatch that is not deferred ends
// the kept drafts as before: `next` stays pick[m] of the returned m, which is also what the caller's rollback, drafter
// seeding and accounting use (m drafts kept, the window's first m + 1 rows).  Window 0: m is returned untouched.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace maya::ds4 {

struct FlyCfg {
    int window = 0;        // DS4_FLY_WINDOW: 0 off, 1..2 the lookahead drafts that must match
    int topk = 8;          // DS4_FLY_TOPK: the deferred draft's rank on the target's row must be below it (<= 0: no check)
    float min_p = 0.02f;   // DS4_FLY_MIN_P: p(d) >= min_p * p(max) (<= 0: no check)
};

struct FlyStats {
    uint64_t windows = 0, drafts = 0, deferred = 0, rejected = 0;   // rejected: windows that still ended on a mismatch
};

// the settings from the environment's strings (null: the default)
inline FlyCfg fly_parse(const char* window, const char* topk, const char* min_p) {
    FlyCfg c;
    if (window != nullptr) c.window = std::max(0, std::min(2, std::atoi(window)));
    if (topk != nullptr) c.topk = std::atoi(topk);
    if (min_p != nullptr) c.min_p = (float) std::atof(min_p);
    return c;
}

// the target-side guard on one logits row (V values): token tok's rank (the logits strictly above it) is below
// c.topk, and exp((l_tok - l_max) / temperature) >= c.min_p (temperature <= 0: 1)
inline bool fly_guard_host(const float* logits, int V, int tok, float temperature, const FlyCfg& c) {
    if (tok < 0 || tok >= V) return false;
    if (c.topk <= 0 && c.min_p <= 0.0f) return true;
    const float lt = logits[tok];
    float mx = lt;
    int rank = 0;
    for (int i = 0; i < V; ++i) {
        mx = std::max(mx, logits[i]);
        rank += logits[i] > lt;
    }
    if (c.topk > 0 && rank >= c.topk) return false;
    if (c.min_p > 0.0f) {
        const float t = temperature > 0.0f ? temperature : 1.0f;
        if (std::exp((double) (lt - mx) / (double) t) < (double) c.min_p) return false;
    }
    return true;
}

// m: the exact rule's kept drafts (the first mismatch, or n); guard(row, token) -> bool.  Returns the kept drafts.
template <class Guard>
inline int fly_extend(int m, int n, const int* pick, const int* drafts, const FlyCfg& c, Guard guard,
                      uint64_t* deferred = nullptr) {
    if (c.window <= 0) return m;
    while (m < n) {
        if (pick[m] == drafts[m]) {   // (the exact rule keeps it)
            ++m;
            continue;
        }
        if (m + c.window > n - 1) break;   // (the window's tail: fewer than w drafts after it)
        bool follow = true;
        for (int j = 1; j <= c.window && follow; ++j) follow = pick[m + j] == drafts[m + j];
        if (!follow || !guard(m, drafts[m])) break;
        if (deferred != nullptr) ++*deferred;
        ++m;
    }
    return m;
}

}  // namespace maya::ds4
