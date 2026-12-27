// tests/ds4_yoco_plan_test.cpp - host-only tests for multi-GPU YOCO split-chunk remote KV/index staging
// and DS4_YOCO_CONE opt-in guard (issues #2217, #2212; src/ds4/ds4_yoco_plan.hpp).
#include "../src/ds4/ds4_yoco_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// Simulates a multi-GPU layer split where Group 1 owns the YOCO source layer (ratio 1) and Group 2 reads
// sr.ckv / sr.ik remotely via double-buffered sr.stage(k % 2) + sr.flag(k % 2).
void test_split_chunk_remote_stage() {
    constexpr int kChunkCap = 8192;
    constexpr int kKeep = 2668;
    // 168K-like multi-chunk prompt (3 chunks: 8192, 8192, 8192; cut inside chunk 2 at r0 = 5524)
    // and 5K-like 2-chunk prompt (1664, 3336; cut inside chunk 1 at r0 = 668).
    struct Case {
        const char* name;
        std::vector<int> chunk_T;
        int cut_k;
        int cut_r;
    };
    const Case cases[] = {
        {"5K ramped (#2217)", {1664, 3336}, 1, 668},
        {"5K unramped (#2217)", {5000}, 0, 2332},
        {"24K 3-chunk stale slot 0 (#2212)", {8192, 8192, 8192}, 2, 8192 - kKeep},
        {"9K 2-chunk cut in chunk 1 (#2217)", {4500, 4500}, 1, 9000 - kKeep - 4500},
    };

    for (const Case& tc : cases) {
        int total = 0;
        for (int t : tc.chunk_T) total += t;

        std::vector<int64_t> src_ckv((size_t) total, -1);
        std::vector<int64_t> src_ik((size_t) total, -1);
        std::vector<int64_t> dst_ckv((size_t) total, -1);
        std::vector<int64_t> dst_ik((size_t) total, -1);
        // Double-buffered staging slots pre-filled with a sentinel to catch stale reads.
        std::vector<int64_t> stage_ckv[2];
        std::vector<int64_t> stage_ik[2];
        stage_ckv[0].assign(kChunkCap, -999999);
        stage_ckv[1].assign(kChunkCap, -999999);
        stage_ik[0].assign(kChunkCap, -999999);
        stage_ik[1].assign(kChunkCap, -999999);

        int64_t p0 = 0;
        for (int k = 0; k < (int) tc.chunk_T.size(); ++k) {
            const int T = tc.chunk_T[(size_t) k];
            const int slot = k % 2;
            int puts_for_chunk = 0;

            auto run_half = [&](int64_t hp0, int hT, bool skip_put, int lead) {
                for (int i = 0; i < hT; ++i) {
                    src_ckv[(size_t) (hp0 + i)] = (hp0 + i) * 10 + 1;
                    src_ik[(size_t) (hp0 + i)] = (hp0 + i) * 10 + 2;
                }
                const maya::ds4::YocoSrcPutRange put = maya::ds4::yoco_src_put_range(hp0, hT, 1, skip_put, lead);
                if (put.emit) {
                    ++puts_for_chunk;
                    for (int i = 0; i < put.ng; ++i) {
                        stage_ckv[slot][(size_t) i] = src_ckv[(size_t) (put.g_first + i)];
                        stage_ik[slot][(size_t) i] = src_ik[(size_t) (put.g_first + i)];
                    }
                }
            };

            if (k == tc.cut_k && tc.cut_r > 0) {
                run_half(p0, tc.cut_r, /*skip_put=*/true, /*lead=*/0);
                check(puts_for_chunk == 0, "split YOCO chunk call 1 must not emit remote xfer_put");
                run_half(p0 + tc.cut_r, T - tc.cut_r, /*skip_put=*/false, /*lead=*/tc.cut_r);
            } else {
                run_half(p0, T, /*skip_put=*/false, /*lead=*/0);
            }
            check(puts_for_chunk == 1, "every chunk must emit exactly one remote xfer_put");

            // Downstream take_src_on copies T rows from stage[slot] into dst[p0 .. p0 + T).
            for (int i = 0; i < T; ++i) {
                dst_ckv[(size_t) (p0 + i)] = stage_ckv[slot][(size_t) i];
                dst_ik[(size_t) (p0 + i)] = stage_ik[slot][(size_t) i];
            }
            p0 += T;
        }

        bool all_match = true;
        for (int i = 0; i < total; ++i) {
            if (dst_ckv[(size_t) i] != (int64_t) i * 10 + 1 || dst_ik[(size_t) i] != (int64_t) i * 10 + 2) {
                all_match = false;
                break;
            }
        }
        check(all_match, tc.name);
    }
}

void test_ratio_and_edges() {
    // Non-unit ratio (e.g. R=16) on unsplit chunk: matches take_src_on's (q0 / R, (q0 + T) / R - q0 / R).
    const auto r1 = maya::ds4::yoco_src_put_range(100, 50, 16, false, 0);
    check(r1.emit && r1.g_first == 6 && r1.ng == (150 / 16 - 100 / 16), "ratio=16 unsplit range");

    // Ratio=16 split chunk: [100, 118) then [118, 150) with lead=18 -> full chunk [100, 150).
    const auto r2a = maya::ds4::yoco_src_put_range(100, 18, 16, true, 0);
    check(!r2a.emit && r2a.ng == 0, "ratio=16 split call 1 suppressed");
    const auto r2b = maya::ds4::yoco_src_put_range(118, 32, 16, false, 18);
    check(r2b.emit && r2b.g_first == 6 && r2b.ng == (150 / 16 - 100 / 16), "ratio=16 split call 2 full chunk");

    // Edge: zero rows or invalid ratio/lead.
    check(!maya::ds4::yoco_src_put_range(0, 0, 1, false, 0).emit, "zero T does not emit");
    check(!maya::ds4::yoco_src_put_range(0, 10, 0, false, 0).emit, "zero ratio does not emit");
    check(!maya::ds4::yoco_src_put_range(5, 10, 1, false, 10).emit, "lead > p0 does not emit");
}

void test_multi_cone_opt_in() {
    // Unset (-1) or explicitly off (0) must NOT enable multi-GPU cone (#2212).
    check(!maya::ds4::yoco_multi_cone_enabled(-1, true, false, false, false, 3, 2000, 1024, 2668, 8192),
          "DS4_YOCO_CONE unset disables multi-GPU cone by default");
    check(!maya::ds4::yoco_multi_cone_enabled(0, true, false, false, false, 3, 2000, 1024, 2668, 8192),
          "DS4_YOCO_CONE=0 disables multi-GPU cone");
    // Explicit opt-in (1) enables multi-GPU cone when all guards pass.
    check(maya::ds4::yoco_multi_cone_enabled(1, true, false, false, false, 3, 2000, 1024, 2668, 8192),
          "DS4_YOCO_CONE=1 enables multi-GPU cone when eligible");
    // Any guard failing disables multi-GPU cone even when opted in.
    check(!maya::ds4::yoco_multi_cone_enabled(1, false, false, false, false, 3, 2000, 1024, 2668, 8192),
          "DS4_YOCO_MULTI_CUT=0 disables multi-GPU cone");
    check(!maya::ds4::yoco_multi_cone_enabled(1, true, true, false, false, 3, 2000, 1024, 2668, 8192),
          "flow disables multi-GPU cone");
    check(!maya::ds4::yoco_multi_cone_enabled(1, true, false, true, false, 3, 2000, 1024, 2668, 8192),
          "part_srv disables multi-GPU cone");
    check(!maya::ds4::yoco_multi_cone_enabled(1, true, false, false, true, 3, 2000, 1024, 2668, 8192),
          "part_link disables multi-GPU cone");
    check(!maya::ds4::yoco_multi_cone_enabled(1, true, false, false, false, 1, 2000, 1024, 2668, 8192),
          "single group disables multi-GPU cone");
    check(!maya::ds4::yoco_multi_cone_enabled(1, true, false, false, false, 3, 512, 1024, 2668, 8192),
          "skip < kYocoMin disables multi-GPU cone");
    check(!maya::ds4::yoco_multi_cone_enabled(1, true, false, false, false, 3, 2000, 1024, 2668, 2048),
          "keep > chunk disables multi-GPU cone");
}

}  // namespace

int main() {
    test_split_chunk_remote_stage();
    test_ratio_and_edges();
    test_multi_cone_opt_in();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_yoco_plan_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("ds4_yoco_plan_test: PASS\n");
    return 0;
}
