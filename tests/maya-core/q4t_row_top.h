// Project Maya - qwen4moe
//
// q4t_row_top.h - the verify step's top-k lists (q4_dev_ops::top_rows: gpu/q4k_head.h q4k_row_top_p1 / _p2,
// gpu/q4g_head.cu q4g_row_top), written once against q4_dev_ops so that the CPU emulation
// (tests/maya-core/gpu/test_row_top.cpp at widths 16, 32, 64) and a real card (tests/maya-core/gpu_real/
// q4_real_row_top.cpp, linked against q4_gpu; CTest q4_gpu_test_row_top_device on a CUDA or HIP build) run the same
// cases. Every list is held bit for bit to a CPU twin: a sort of the row by (logit descending, id ascending), a NaN
// after every number and two NaNs by id (q4k_top_before), the value's bits and the id of each entry.
//   shapes    vocabularies from 1 to 524289, across stage 1's boundary between its register path (n_vocab <=
//             8 * Q4A_ROW_NB * 512 = 262144) and its generic loop (262143, 262144, 262145, 300000, 524289), the
//             verify step's own 248320, k = 1, 20 and 32, 1 to 16 rows; a k above n_vocab leaves the slots past
//             n_vocab empty (id -1)
//   rows      random logits; the best value planted at several ids in different stage-1 shares (first, middle,
//             last id); a row of zeros and negative zeros (ties decided by id); FLT_MAX, -FLT_MAX and subnormals
//   flag      a NaN, +Inf or -Inf anywhere in a row (first id, last id, inside the generic loop's tail) sets that
//             row's flag (entry Q4A_ROW_K, v = 1, id = k) and only that row's; the list of such a row is the twin's
//             too; finite rows next to it keep flag 0
//   bounds    the output past each row's k entries, the bytes past the output and past the stage-1 scratch stay
//             as they were (canaries)
//   replay    (info().graphs) one launch captured into a graph and replayed over new logits in the same buffer:
//             finite rows, then a row with a NaN, then finite rows again; each replay gives the twin's lists and
//             flags for the logits it found (no stale list or flag), at a register-path and a generic-loop vocabulary
// A device runs every case (row_top_opts::full); the emulation runs a lean set with each kind of case at fewer rows
// and smaller k, since its cost grows with rows times k (test_row_top --full runs the device's set there too).
// A device without top_rows (q4_dev_ops returns false) tests nothing: the run says so and ends with exit code 77.
#pragma once

#include "gpu/q4a_head.h"
#include "q4_dev.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace q4t {

struct row_top_report {
    int checks = 0, fails = 0, skipped = 0;

    void check(bool ok, const std::string & what) {
        ++checks;
        if (!ok) {
            ++fails;
            std::fprintf(stderr, "FAIL row_top: %s\n", what.c_str());
        }
    }
};

inline uint32_t rt_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

// q4k_top_before on the host: a before b
inline bool rt_before(float av, int32_t ai, float bv, int32_t bi) {
    const bool an = av != av, bn = bv != bv;
    if (an || bn) {
        return an != bn ? bn : ai < bi;
    }
    return av > bv || (av == bv && ai < bi);
}

inline float rt_rand(uint64_t & s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (float) ((double) (s >> 40) / (double) (1ull << 24) * 16.0 - 8.0);
}

// The CPU twin: entries j < k of the row's list (id -1 past n_vocab), and whether the row holds a NaN or an infinity
inline void rt_twin(const float * row, int32_t n, int32_t k, std::vector<q4a_top> & list, bool & bad) {
    std::vector<int32_t> ids((size_t) n);
    bad = false;
    for (int32_t i = 0; i < n; ++i) {
        ids[(size_t) i] = i;
        bad             = bad || !std::isfinite(row[i]);
    }
    const int32_t m = std::min(k, n);
    std::partial_sort(ids.begin(), ids.begin() + m, ids.end(),
                      [row](int32_t a, int32_t b) { return rt_before(row[a], a, row[b], b); });
    list.assign((size_t) k, q4a_top{0.0f, -1});
    for (int32_t j = 0; j < m; ++j) {
        list[(size_t) j] = q4a_top{row[ids[(size_t) j]], ids[(size_t) j]};
    }
}

// kind 0 random, 1 planted best at several shares, 2 zeros and negative zeros, 3 extremes and subnormals,
// 4 NaN, 5 +Inf, 6 -Inf (4 to 6 also hold random logits around the bad value)
inline void rt_fill(float * row, int32_t n, int kind, uint64_t seed) {
    uint64_t s = seed;
    for (int32_t i = 0; i < n; ++i) {
        row[i] = rt_rand(s);
    }
    const int32_t at[] = {0, n / 3, n / 2, n - 1, n > 262144 ? 262144 : n / 5, n > 1 ? n - 2 : 0};
    switch (kind) {
        case 1:
            for (int32_t p : at) {
                row[p] = 9.5f;
            }
            if (n > 8) {
                row[7] = 9.25f;
                row[n - 3] = 9.25f;
            }
            break;
        case 2:
            for (int32_t i = 0; i < n; ++i) {
                row[i] = (i % 3 == 1) ? -0.0f : 0.0f;
            }
            if (n > 40) {
                row[n - 1] = -1.0f;
                row[31]    = -0.0f;
            }
            break;
        case 3:
            row[n - 1] = FLT_MAX;
            row[0]     = -FLT_MAX;
            if (n > 4) {
                row[n / 2] = FLT_MAX;
                row[1]     = std::numeric_limits<float>::denorm_min();
                row[2]     = -std::numeric_limits<float>::denorm_min();
                row[3]     = 1e-38f;
            }
            break;
        case 4:
        case 5:
        case 6: {
            const float bad = kind == 4 ? std::numeric_limits<float>::quiet_NaN()
                              : kind == 5 ? std::numeric_limits<float>::infinity()
                                          : -std::numeric_limits<float>::infinity();
            const int32_t where = (int32_t) (seed % 3) == 0 ? 0 : ((int32_t) (seed % 3) == 1 ? n - 1 : at[4]);
            row[where]          = bad;
            if (kind == 4 && n > 10) {
                row[n / 2] = bad;  // two NaNs: ordered by id after every number
            }
            break;
        }
        default:
            break;
    }
}

// the device bytes q4_dev.h names for top_rows (gpu/q4k_head.h q4k_row_top_scratch_bytes / _out_bytes, which is
// device code and not included here)
constexpr size_t rt_scratch_bytes(int rows) { return (size_t) rows * Q4A_ROW_NB * (Q4A_ROW_K + 1) * sizeof(q4a_top); }
constexpr size_t rt_out_bytes(int rows) { return (size_t) rows * (Q4A_ROW_K + 1) * sizeof(q4a_top); }

struct rt_buffers {
    q4_dev_ops & ops;
    int          rows;
    int32_t      n;
    size_t       lb, sb, ob;
    static constexpr size_t pad = 4096;
    float *      logits  = nullptr;
    void *       scratch = nullptr;
    void *       out     = nullptr;

    rt_buffers(q4_dev_ops & o, int r, int32_t nv) :
        ops(o), rows(r), n(nv), lb((size_t) r * (size_t) nv * sizeof(float)), sb(rt_scratch_bytes(r)),
        ob(rt_out_bytes(r)) {
        logits  = static_cast<float *>(ops.alloc(0, lb, q4_mem::device));
        scratch = ops.alloc(0, sb + pad, q4_mem::device);
        out     = ops.alloc(0, ob + pad, q4_mem::device);
    }
    ~rt_buffers() {
        ops.release(0, logits, q4_mem::device);
        ops.release(0, scratch, q4_mem::device);
        ops.release(0, out, q4_mem::device);
    }
    rt_buffers(const rt_buffers &)             = delete;
    rt_buffers & operator=(const rt_buffers &) = delete;
};

// the canary byte of the bytes a launch must not write
constexpr int rt_canary = 0xA5;

// Holds the lists and flags the device wrote for `rows` rows of `host` against the twin; `tag` names the case.
inline void rt_compare(row_top_report & rep, const std::string & tag, const float * host, int rows, int32_t n,
                       int32_t k, const std::vector<q4a_top> & got) {
    const size_t stride = Q4A_ROW_K + 1;
    for (int r = 0; r < rows; ++r) {
        std::vector<q4a_top> want;
        bool                 bad = false;
        rt_twin(host + (size_t) r * (size_t) n, n, k, want, bad);
        const q4a_top * g    = got.data() + (size_t) r * stride;
        bool            same = true;
        int32_t         at   = -1;
        for (int32_t j = 0; j < k && same; ++j) {
            const bool ok = g[j].id == want[(size_t) j].id &&
                            (want[(size_t) j].id < 0 || rt_bits(g[j].v) == rt_bits(want[(size_t) j].v));
            if (!ok) {
                same = false;
                at   = j;
            }
        }
        char buf[160];
        if (!same) {
            std::snprintf(buf, sizeof buf, " (entry %d: id %d v %a, twin id %d v %a)", (int) at, (int) g[at].id,
                          (double) g[at].v, (int) want[(size_t) at].id, (double) want[(size_t) at].v);
        }
        rep.check(same, tag + " row " + std::to_string(r) + ": list = twin" + (same ? "" : buf));
        rep.check(rt_bits(g[Q4A_ROW_K].v) == rt_bits(bad ? 1.0f : 0.0f) && g[Q4A_ROW_K].id == k,
                  tag + " row " + std::to_string(r) + ": flag " + std::to_string(g[Q4A_ROW_K].v) + " id " +
                      std::to_string(g[Q4A_ROW_K].id) + ", want " + (bad ? "1" : "0") + " id " + std::to_string(k));
    }
}

inline bool rt_all_canary(const unsigned char * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != rt_canary) {
            return false;
        }
    }
    return true;
}

// One eager launch over `kinds` (one row each) at vocabulary n and k: lists, flags and canaries.
// false: the device does not offer top_rows.
inline bool rt_case(q4_dev_ops & ops, row_top_report & rep, int32_t n, int32_t k, const std::vector<int> & kinds,
                    uint64_t seed) {
    const q4_launch    L{0, q4_queue_compute};
    const int          rows = (int) kinds.size();
    std::vector<float> host((size_t) rows * (size_t) n);
    for (int r = 0; r < rows; ++r) {
        rt_fill(host.data() + (size_t) r * (size_t) n, n, kinds[(size_t) r], seed + 977u * (uint64_t) r);
    }
    rt_buffers b(ops, rows, n);
    ops.copy(L, b.logits, host.data(), b.lb);
    ops.fill(L, b.scratch, rt_canary, b.sb + rt_buffers::pad);
    ops.fill(L, b.out, rt_canary, b.ob + rt_buffers::pad);
    if (!ops.top_rows(L, b.logits, rows, n, k, b.scratch, b.out)) {
        return false;
    }
    std::vector<q4a_top>       got(b.ob / sizeof(q4a_top));
    std::vector<unsigned char> out_tail(rt_buffers::pad), sc_tail(rt_buffers::pad);
    ops.copy(L, got.data(), b.out, b.ob);
    ops.copy(L, out_tail.data(), static_cast<unsigned char *>(b.out) + b.ob, rt_buffers::pad);
    ops.copy(L, sc_tail.data(), static_cast<unsigned char *>(b.scratch) + b.sb, rt_buffers::pad);
    ops.sync(L);
    std::string tag = "vocab " + std::to_string(n) + " k " + std::to_string(k) + " kinds";
    for (int kd : kinds) {
        tag += " " + std::to_string(kd);
    }
    rt_compare(rep, tag, host.data(), rows, n, k, got);
    bool untouched = true;
    for (int r = 0; r < rows; ++r) {
        const q4a_top * g = got.data() + (size_t) r * (Q4A_ROW_K + 1);
        untouched         = untouched && rt_all_canary(reinterpret_cast<const unsigned char *>(g + k),
                                                       (size_t) (Q4A_ROW_K - k) * sizeof(q4a_top));
    }
    rep.check(untouched, tag + ": entries k .. Q4A_ROW_K - 1 of each row untouched");
    rep.check(rt_all_canary(out_tail.data(), out_tail.size()), tag + ": nothing written past the output");
    rep.check(rt_all_canary(sc_tail.data(), sc_tail.size()), tag + ": nothing written past the scratch");
    // Greedy verification uses a separate reduction. Check it against the CPU-verified
    // top row, including ties, non-finite rows and vocabularies smaller than a block.
    if (ops.argmax_rows(L, b.logits, rows, n, b.scratch, static_cast<int32_t *>(b.out))) {
        std::vector<int32_t> ids((size_t) rows);
        ops.copy(L, ids.data(), b.out, ids.size() * sizeof(int32_t));
        ops.sync(L);
        for (int r = 0; r < rows; ++r) {
            const q4a_top * g = got.data() + (size_t) r * (Q4A_ROW_K + 1);
            rep.check(ids[(size_t) r] == (g[Q4A_ROW_K].v != 0.0f ? -1 : g[0].id),
                      tag + " row " + std::to_string(r) + ": greedy argmax");
        }
    }
    return true;
}

// A launch captured once and replayed over new logits in the same buffer: finite rows, a NaN row, finite again.
inline void rt_replay(q4_dev_ops & ops, row_top_report & rep, int32_t n, int32_t k) {
    const q4_launch L{0, q4_queue_compute};
    const int       rows = 3;
    rt_buffers      b(ops, rows, n);
    ops.fill(L, b.scratch, 0, b.sb + rt_buffers::pad);
    ops.fill(L, b.out, 0, b.ob + rt_buffers::pad);
    ops.sync(L);
    ops.graph_begin(L);
    const bool offered = ops.top_rows(L, b.logits, rows, n, k, b.scratch, b.out);
    const int  g       = ops.graph_end(L);
    if (!offered) {
        ops.graph_free(g);
        return;
    }
    const int sets[3][3] = {{0, 1, 3}, {2, 4, 0}, {3, 0, 1}};
    for (int round = 0; round < 3; ++round) {
        std::vector<float> host((size_t) rows * (size_t) n);
        for (int r = 0; r < rows; ++r) {
            rt_fill(host.data() + (size_t) r * (size_t) n, n, sets[round][r], 0x7e9a + 31u * (uint64_t) round + r);
        }
        ops.copy(L, b.logits, host.data(), b.lb);
        ops.graph_launch(L, g);
        std::vector<q4a_top> got(b.ob / sizeof(q4a_top));
        ops.copy(L, got.data(), b.out, b.ob);
        ops.sync(L);
        rt_compare(rep, "replay " + std::to_string(round) + " vocab " + std::to_string(n) + " k " + std::to_string(k),
                   host.data(), rows, n, k, got);
    }
    ops.graph_free(g);
}

struct row_top_opts {
    // true: every case (a device); false: the lean set, one or two cases of each kind, which the CPU emulation runs
    // at each width (its cost grows with rows times k: the whole set takes about half an hour at one width)
    bool full = true;
};

struct rt_shape {
    int32_t          n, k;
    std::vector<int> kinds;
};

// Every case; false when the device offers no top_rows (nothing was tested).
inline bool row_top_cases(q4_dev_ops & ops, row_top_report & rep, const row_top_opts & o = row_top_opts()) {
    std::vector<rt_shape> shapes;
    if (o.full) {
        for (int32_t n : {1, 7, 300, 4096, 70001, 248320, 262143, 262144, 262145, 300000, 524289}) {
            shapes.push_back({n, 32, {0, 1, 2, 3}});
            shapes.push_back({n, 1, {1, 0}});
            shapes.push_back({n, 20, {3, 2}});
        }
        // the verify step's most rows
        shapes.push_back({248320, 32, {0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2}});
        shapes.push_back({4096, 7, {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}});
    } else {
        shapes = {{7, 32, {1, 2}},          {300, 20, {1, 3}},     {248320, 32, {1, 2}}, {262143, 8, {1, 3}},
                  {262144, 8, {1, 3}},      {262145, 8, {1, 3}},   {262145, 32, {2}},    {524289, 1, {1}},
                  {4096, 2, {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0}}};
    }
    // the flag: each bad value alone in its row, a finite row between them, at both sides of the boundary
    const std::vector<int32_t> flag_vocabs = o.full ? std::vector<int32_t>{300, 248320, 262144, 262145, 524289}
                                                    : std::vector<int32_t>{300, 248320, 262145};
    const int32_t              flag_k      = o.full ? 20 : 4;
    int                        launches    = 0;
    int32_t                    n_max       = 0;
    for (const rt_shape & sh : shapes) {
        if (!rt_case(ops, rep, sh.n, sh.k, sh.kinds, 0x51ab + 7u * (uint64_t) sh.n + (uint64_t) sh.k)) {
            std::printf("row_top: not offered by this device (q4_dev_ops::top_rows returned false)\n");
            ++rep.skipped;
            return false;
        }
        ++launches;
        n_max = std::max(n_max, sh.n);
    }
    for (int32_t n : flag_vocabs) {
        for (uint64_t where = 0; where < 3; ++where) {
            rt_case(ops, rep, n, flag_k, {4, 0, 5, 6}, 3 * (uint64_t) n + where);
            ++launches;
        }
    }
    std::printf("row_top: %d launches (%s set), vocabularies 1 .. %d, k 1 .. 32, 1 .. 16 rows, flags at %zu\n",
                launches, o.full ? "full" : "lean", (int) n_max, flag_vocabs.size());
    if (ops.info(0).graphs) {
        const int32_t rk = o.full ? 20 : 4;
        rt_replay(ops, rep, 248320, rk);
        rt_replay(ops, rep, 262145, o.full ? 32 : rk);
        std::printf("row_top: graph replay over changed logits at 248320 and 262145\n");
    } else {
        std::printf("row_top: replay not run (this device has no graphs)\n");
        ++rep.skipped;
    }
    return true;
}

}  // namespace q4t
