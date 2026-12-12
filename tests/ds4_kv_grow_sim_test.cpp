// Deterministic CPU-only property & simulation test for MAYA_DS4_KV_GROW + KV_GROW_IDLE (0 W GPU).
// Verifies geometry alignment, zero KV/slot overlap, hysteresis stability, bounds-cap safety,
// and 20,000-step randomized multi-conversation borrow/reclaim/rc_loop/idle-fill interleavings.
#include "../src/ds4/ds4_kv_grow_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using namespace ds4::kv_grow;

static void test_geometry_properties() {
    std::mt19937_64 rng(0xC0FFEE1234ULL);
    for (int trial = 0; trial < 5000; ++trial) {
        const size_t ckv_rb = 576 + (rng() % 4) * 64;
        const int ratio = 1 << (rng() % 3);  // 1, 2, 4
        const size_t rows = 1024 + (rng() % 262144);
        const size_t top = align256_down(rows * ckv_rb);
        const size_t U = align256_up(65536 + (rng() % (4 * 1024 * 1024)));
        if (top < U) continue;

        const int cells = (int) (top / U);
        const int n_layers = 1 + (int) (rng() % 12);
        const int n_exp = 384;
        const int pve = 100 + (int) (rng() % 300);
        const int max_add = max_add_slots(n_exp, pve);
        CHECK(n_exp + pve + max_add < kBoundsCap);

        // Verify strip slot offsets are 256-byte aligned, strictly inside [0, top), and pairwise disjoint!
        std::vector<std::pair<size_t, size_t>> intervals;
        for (int k = 0; k < n_layers; ++k) {
            const int cap = std::min(max_add, cells > k ? (cells - k - 1) / n_layers + 1 : 0);
            for (int si = 0; si < cap; ++si) {
                const size_t off = strip_slot_offset(top, U, cap, n_layers, k, si);
                CHECK((off & 255u) == 0);
                CHECK(off + U <= top);
                intervals.push_back({off, off + U});
            }
        }
        std::sort(intervals.begin(), intervals.end());
        for (size_t i = 1; i < intervals.size(); ++i) {
            CHECK(intervals[i - 1].second <= intervals[i].first);
        }

        // Verify clear_cells guarantees strict non-overlap with KV [0, used)
        const int64_t tok = (int64_t) (rng() % (rows * ratio + 16384));
        const int c = clear_cells(top, U, cells, ratio, ckv_rb, tok);
        const size_t used = (size_t) (tok / ratio + 2) * ckv_rb;
        CHECK(no_overlap(top, U, c, used));

        // Verify every live strip slot at `c` lies strictly >= used!
        for (int k = 0; k < n_layers; ++k) {
            const int cap = std::min(max_add, cells > k ? (cells - k - 1) / n_layers + 1 : 0);
            const int live = strip_live(cap, k, n_layers, c);
            // Live slots are the highest `live` indices in strip: [cap - live, cap)
            for (int si = cap - live; si < cap; ++si) {
                const size_t off = strip_slot_offset(top, U, cap, n_layers, k, si);
                CHECK(off >= used);
            }
        }
    }
}

static void test_hysteresis_no_thrash() {
    // +/-1 token jitter around a cell boundary must not flap live count!
    const int n_layers = 8;
    const int max_cells = 64;
    int live = 32;
    for (int h = 32; h < 32 + n_layers; ++h) {
        CHECK(hysteresis_hard(h, live, n_layers, max_cells) == live);
    }
    // Shrinking by even 1 cell takes effect immediately (safety!)
    CHECK(hysteresis_hard(31, live, n_layers, max_cells) == 31);
    // Growing by full row or all cells takes effect
    CHECK(hysteresis_hard(32 + n_layers, live, n_layers, max_cells) == 32 + n_layers);
    CHECK(hysteresis_hard(max_cells, 60, n_layers, max_cells) == max_cells);
}

static void test_randomized_sim_20k() {
    // Simulate 2 conversations sharing a 4-layer KV-grow pool with interleaved decode,
    // prefill kg_fit, unwind/reset, async rc_loop fills, and synchronous kg_idle_step.
    std::mt19937_64 rng(0x51A7BEEFULL);
    const int nq = 2;
    const int n_layers = 4;
    const size_t ckv_rb = 576;
    const int ratio = 2;
    const size_t top = align256_down(262144 * ckv_rb);  // 512K tokens
    const size_t U = align256_up(4 * 1024 * 1024);      // 4 MiB per cell -> ~36 cells
    const int max_cells = (int) (top / U);

    struct Conv {
        int64_t pos = 0;
        int64_t floor = 0;
        int live = 0;
        int soft = 0;
        // Per-cell state: 0=KV_OWNED, 1=EMPTY_LENT, 2=FILLING_RC, 3=MAPPED
        std::vector<int> cell_state;
    };
    std::vector<Conv> cs(nq);
    for (Conv& c : cs) {
        c.live = 0;
        c.soft = 0;
        c.cell_state.assign(max_cells, 0);
    }

    auto apply_reclaim_and_grow = [&](Conv& c) {
        const int64_t need = std::max(c.pos, c.floor);
        const int h = clear_cells(top, U, max_cells, ratio, ckv_rb, need + kMargin);
        const int new_live = hysteresis_hard(h, c.live, n_layers, max_cells);
        const int new_soft = std::min(new_live, clear_cells(top, U, max_cells, ratio, ckv_rb, need + kClose));

        // Reclaim cells [max_cells - c.live, max_cells - new_live)
        if (new_live < c.live) {
            for (int idx = max_cells - c.live; idx < max_cells - new_live; ++idx) {
                // kg_pre drains any FILLING_RC before kg_apply reclaims
                if (c.cell_state[idx] == 2) c.cell_state[idx] = 3;
                c.cell_state[idx] = 0;  // evict & clear vram_tab
            }
        } else if (new_live > c.live) {
            for (int idx = max_cells - new_live; idx < max_cells - c.live; ++idx) {
                CHECK(c.cell_state[idx] == 0);
                c.cell_state[idx] = 1;  // newly lent, empty
            }
        }
        c.live = new_live;
        c.soft = new_soft;
    };

    for (Conv& c : cs) apply_reclaim_and_grow(c);

    for (int step = 0; step < 20000; ++step) {
        Conv& c = cs[rng() % nq];
        const int op = (int) (rng() % 6);
        if (op == 0) {
            // Decode 1..6 tokens with kg_fit beforehand
            const int64_t add = 1 + (int64_t) (rng() % 6);
            c.floor = std::max(c.floor, c.pos + add);
            apply_reclaim_and_grow(c);
            c.pos += add;
        } else if (op == 1) {
            // Chunked prefill jump (256..8192 tokens) with kg_fit
            const int64_t add = 256 + (int64_t) (rng() % 8192);
            if (c.pos + add <= 520000) {
                c.floor = std::max(c.floor, c.pos + add);
                apply_reclaim_and_grow(c);
                c.pos += add;
            }
        } else if (op == 2) {
            // Draft unwind or reset
            if (rng() % 10 == 0) {
                c.pos = 0;
                c.floor = 0;
            } else if (c.pos > 16) {
                c.pos -= (int64_t) (1 + (rng() % 16));
                c.floor = c.pos;
            }
            apply_reclaim_and_grow(c);
        } else if (op == 3) {
            // rc_loop starts async fill in soft zone [max_cells - c.soft, max_cells)
            if (c.soft > 0) {
                const int idx = max_cells - c.soft + (int) (rng() % c.soft);
                if (c.cell_state[idx] == 1) c.cell_state[idx] = 2;
            }
        } else if (op == 4) {
            // rc_loop completes pending fills
            for (int idx = 0; idx < max_cells; ++idx)
                if (c.cell_state[idx] == 2) c.cell_state[idx] = 3;
        } else {
            // kg_idle_step synchronously fills empty slots in soft zone (disjoint from FILLING_RC)
            for (int idx = max_cells - c.soft; idx < max_cells; ++idx) {
                if (c.cell_state[idx] == 1) {
                    c.cell_state[idx] = 3;
                    break;
                }
            }
        }

        // Assert global invariants on EVERY step
        const size_t used = (size_t) (c.pos / ratio + 2) * ckv_rb;
        CHECK(no_overlap(top, U, c.live, used));
        for (int idx = 0; idx < max_cells; ++idx) {
            if (idx < max_cells - c.live) {
                CHECK(c.cell_state[idx] == 0);  // ZERO LATE / ZERO DANGLING
            } else {
                CHECK(c.cell_state[idx] != 0);
            }
        }
    }
}

int main() {
    test_geometry_properties();
    test_hysteresis_no_thrash();
    test_randomized_sim_20k();
    std::printf("ds4_kv_grow_sim_test: PASS (5000 geometry trials + 20000 sim steps)\n");
    return 0;
}
