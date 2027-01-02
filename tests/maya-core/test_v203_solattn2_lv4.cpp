// Unit tests for Lv.4 lossless optimizations ported to MayaEngine v2 (maya-core):
//   1. Sol-Attn2 Linear Offset & Channel-Scale Folding algebraic equivalence for Packed KVarN
//   2. Sol-Exp IEEE-754 Magic-Bias FMA (12582912.0f) 0-ULP exact RNE Q8 packing
//   3. Zero-Tax CPU History N-gram Continuation (Mode 1 & Mode 2 Smart 3-gram)

#include "q4_draft.h"
#include "q4_kvarn.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n";            \
            return 1;                                                                                   \
        }                                                                                               \
    } while (0)

static int test_solattn2_kvarn_folding_equivalence() {
    // 256-dim head split into two 128-dim KVarN slices across 3 tiles + 5 tail rows (389 rows total).
    constexpr int D = 256;
    constexpr int N_TILES = 3;
    constexpr int N_PACKED = N_TILES * q4::kvarn::width;
    constexpr int N_TAIL = 5;
    constexpr int N_TOTAL = N_PACKED + N_TAIL;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    auto rand_f = [&](float lo, float hi) -> float {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xffffffu) / 16777216.0f);
    };

    std::vector<float> rq(D), q_raw(D);
    for (int i = 0; i < D; ++i) {
        rq[i]    = rand_f(-1.0f, 1.0f);
        q_raw[i] = rand_f(-1.0f, 1.0f);
    }

    // Per-tile channel scales [N_TILES][D]
    std::vector<float> ch_k(N_TILES * D), ch_v(N_TILES * D);
    for (int i = 0; i < N_TILES * D; ++i) {
        ch_k[i] = rand_f(0.25f, 2.0f);
        ch_v[i] = rand_f(0.25f, 2.0f);
    }

    // Per-row lo/step for each of the two 128-channel slices + 4-bit codes [0..15]
    std::vector<float> lo_k(N_PACKED * 2), step_k(N_PACKED * 2);
    std::vector<float> lo_v(N_PACKED * 2), step_v(N_PACKED * 2);
    std::vector<int>   ck(N_PACKED * D), cv(N_PACKED * D);
    for (int r = 0; r < N_PACKED; ++r) {
        for (int s = 0; s < 2; ++s) {
            lo_k[r * 2 + s]   = rand_f(-1.5f, 0.5f);
            step_k[r * 2 + s] = rand_f(0.05f, 0.25f);
            lo_v[r * 2 + s]   = rand_f(-1.5f, 0.5f);
            step_v[r * 2 + s] = rand_f(0.05f, 0.25f);
        }
        for (int c = 0; c < D; ++c) {
            ck[r * D + c] = static_cast<int>(next_u32() & 15u);
            cv[r * D + c] = static_cast<int>(next_u32() & 15u);
        }
    }
    std::vector<float> tail_k(N_TAIL * D), tail_v(N_TAIL * D);
    for (int i = 0; i < N_TAIL * D; ++i) {
        tail_k[i] = rand_f(-1.0f, 1.0f);
        tail_v[i] = rand_f(-1.0f, 1.0f);
    }

    // Reference: row-by-row q4::kvarn::reconstruct()
    float ref_m = -1e30f, ref_sum = 0.0f;
    std::vector<float> ref_rot(D, 0.0f), ref_raw(D, 0.0f);
    for (int r = 0; r < N_TOTAL; ++r) {
        const bool is_tail = r >= N_PACKED;
        float dot = 0.0f;
        if (is_tail) {
            const int tr = r - N_PACKED;
            for (int c = 0; c < D; ++c) dot += q_raw[c] * tail_k[tr * D + c];
        } else {
            const int tile = r / q4::kvarn::width;
            for (int c = 0; c < D; ++c) {
                const int s = c / 128;
                const float kv = q4::kvarn::reconstruct(ck[r * D + c], ch_k[tile * D + c],
                                                        lo_k[r * 2 + s], step_k[r * 2 + s]);
                dot += rq[c] * kv;
            }
        }
        const float score = dot * scale;
        const float next  = std::fmax(ref_m, score);
        const float old   = std::exp(ref_m - next);
        const float w     = std::exp(score - next);
        ref_sum = ref_sum * old + w;
        ref_m   = next;
        for (int c = 0; c < D; ++c) {
            ref_raw[c] *= old;
            ref_rot[c] *= old;
            if (is_tail) {
                ref_raw[c] += tail_v[(r - N_PACKED) * D + c] * w;
            } else {
                const int tile = r / q4::kvarn::width;
                const int s    = c / 128;
                const float vv = q4::kvarn::reconstruct(cv[r * D + c], ch_v[tile * D + c],
                                                        lo_v[r * 2 + s], step_v[r * 2 + s]);
                ref_rot[c] += vv * w;
            }
        }
    }

    // Sol-Attn2 Folded: channel scales loaded once per tile + linear offset folded out of inner loops
    float fld_m = -1e30f, fld_sum = 0.0f;
    std::vector<float> fld_rot(D, 0.0f), fld_raw(D, 0.0f);
    int cur_tile = -1;
    std::vector<float> q_ch(D, 0.0f), v_code_acc(D, 0.0f);
    float q_sum[2] = {}, v_min_acc[2] = {};
    auto flush_tile = [&]() {
        if (cur_tile < 0) return;
        for (int c = 0; c < D; ++c) {
            const int s = c / 128;
            fld_rot[c] = std::fma(ch_v[cur_tile * D + c], v_min_acc[s] + v_code_acc[c], fld_rot[c]);
            v_code_acc[c] = 0.0f;
        }
        v_min_acc[0] = v_min_acc[1] = 0.0f;
        cur_tile = -1;
    };

    for (int r = 0; r < N_TOTAL; ++r) {
        const bool is_tail = r >= N_PACKED;
        if (is_tail) {
            flush_tile();
            const int tr = r - N_PACKED;
            float dot = 0.0f;
            for (int c = 0; c < D; ++c) dot += q_raw[c] * tail_k[tr * D + c];
            const float score = dot * scale;
            const float next  = std::fmax(fld_m, score);
            const float old   = std::exp(fld_m - next);
            const float w     = std::exp(score - next);
            fld_sum = fld_sum * old + w;
            fld_m   = next;
            for (int c = 0; c < D; ++c) {
                fld_raw[c] = fld_raw[c] * old + tail_v[tr * D + c] * w;
                fld_rot[c] *= old;
            }
            continue;
        }
        const int tile = r / q4::kvarn::width;
        if (tile != cur_tile) {
            flush_tile();
            q_sum[0] = q_sum[1] = 0.0f;
            for (int c = 0; c < D; ++c) {
                q_ch[c] = rq[c] * ch_k[tile * D + c];
                q_sum[c / 128] += q_ch[c];
            }
            cur_tile = tile;
        }
        float d0 = 0.0f, d1 = 0.0f;
        for (int c = 0; c < 128; ++c) d0 += static_cast<float>(ck[r * D + c]) * q_ch[c];
        for (int c = 128; c < 256; ++c) d1 += static_cast<float>(ck[r * D + c]) * q_ch[c];
        const float dot = std::fma(lo_k[r * 2 + 0], q_sum[0], step_k[r * 2 + 0] * d0) +
                          std::fma(lo_k[r * 2 + 1], q_sum[1], step_k[r * 2 + 1] * d1);
        const float score = dot * scale;
        const float next  = std::fmax(fld_m, score);
        const float old   = std::exp(fld_m - next);
        const float w     = std::exp(score - next);
        fld_sum = fld_sum * old + w;
        fld_m   = next;
        if (old != 1.0f) {
            for (int c = 0; c < D; ++c) {
                fld_raw[c] *= old;
                fld_rot[c] *= old;
                v_code_acc[c] *= old;
            }
            v_min_acc[0] *= old;
            v_min_acc[1] *= old;
        }
        v_min_acc[0] += w * lo_v[r * 2 + 0];
        v_min_acc[1] += w * lo_v[r * 2 + 1];
        const float ws0 = w * step_v[r * 2 + 0];
        const float ws1 = w * step_v[r * 2 + 1];
        for (int c = 0; c < 128; ++c) v_code_acc[c] += ws0 * static_cast<float>(cv[r * D + c]);
        for (int c = 128; c < 256; ++c) v_code_acc[c] += ws1 * static_cast<float>(cv[r * D + c]);
    }
    flush_tile();

    CHECK(std::fabs(ref_m - fld_m) < 1e-5f);
    CHECK(std::fabs(ref_sum - fld_sum) / std::fmax(1.0f, ref_sum) < 1e-5f);
    for (int c = 0; c < D; ++c) {
        const float ref_out = (ref_raw[c] + ref_rot[c]) / ref_sum;
        const float fld_out = (fld_raw[c] + fld_rot[c]) / fld_sum;
        CHECK(std::fabs(ref_out - fld_out) < 1e-5f);
    }
    return 0;
}

static int test_magic_bias_q8_zero_ulp() {
    // Verify IEEE-754 Magic-Bias (1.5 * 2^23 = 12582912.0f) matches std::nearbyintf across [-127, 127]
    // including exact half-way tie-to-even values (-2.5 -> -2, -1.5 -> -2, 0.5 -> 0, 1.5 -> 2, 2.5 -> 2).
    for (int q = -254; q <= 254; ++q) {
        const float x = static_cast<float>(q) * 0.5f;
        const float biased = x + 12582912.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &biased, sizeof(bits));
        const int8_t fast_i8 = static_cast<int8_t>(bits & 0xffu);
        const int8_t ref_i8  = static_cast<int8_t>(static_cast<int>(std::nearbyintf(x)));
        CHECK(fast_i8 == ref_i8);
    }
    return 0;
}

static int test_history_ngram_continuation() {
    // Build a 300-token history:
    //   - At index 10 (beyond recent_cut=192): [500, 10, 20, 30, 40] (2-gram 10,20 with prev=500)
    //   - At index 50 (beyond recent_cut=192): [999, 10, 20, 77, 88] (3-gram 999,10,20)
    //   - At index 250 (within recent_cut=192): [111, 10, 21, 61, 62]
    std::vector<int32_t> hist(300, 1);
    hist[9] = 500; hist[10] = 10; hist[11] = 20; hist[12] = 30; hist[13] = 40;
    hist[49] = 999; hist[50] = 10; hist[51] = 20; hist[52] = 77; hist[53] = 88;
    hist[249] = 111; hist[250] = 10; hist[251] = 21; hist[252] = 61; hist[253] = 62;

    // 1. Mode 2 (Smart 3-gram) rejects distant 2-gram false positive when prev_tok does not match.
    const auto miss = q4::find_history_ngram_continuation(hist.data(), hist.size(),
                                                          /*prev=*/777, /*cur=*/10, /*alt0=*/20, /*mode=*/2);
    CHECK(!miss.found());

    // 2. Mode 2 accepts distant 3-gram match (999, 10, 20) -> (77, 88).
    const auto hit3 = q4::find_history_ngram_continuation(hist.data(), hist.size(),
                                                          /*prev=*/999, /*cur=*/10, /*alt0=*/20, /*mode=*/2);
    CHECK(hit3.found());
    CHECK(hit3.trigram);
    CHECK(hit3.tok1 == 77 && hit3.tok2 == 88);

    // 3. Mode 2 accepts recent 2-gram (within recent_cut=192) -> single token tok1=61 (tok2=-1).
    const auto hit_rec = q4::find_history_ngram_continuation(hist.data(), hist.size(),
                                                             /*prev=*/888, /*cur=*/10, /*alt0=*/21, /*mode=*/2);
    CHECK(hit_rec.found());
    CHECK(!hit_rec.trigram);
    CHECK(hit_rec.tok1 == 61 && hit_rec.tok2 == -1);

    // 4. Mode 1 (naive 2-gram) matches most recent distant (10, 20) regardless of prev_tok.
    const auto hit1 = q4::find_history_ngram_continuation(hist.data(), hist.size(),
                                                          /*prev=*/777, /*cur=*/10, /*alt0=*/20, /*mode=*/1);
    CHECK(hit1.found());
    CHECK(hit1.tok1 == 77 && hit1.tok2 == 88);
    return 0;
}

int main() {
    if (test_solattn2_kvarn_folding_equivalence() != 0) return 1;
    if (test_magic_bias_q8_zero_ulp() != 0) return 1;
    if (test_history_ngram_continuation() != 0) return 1;
    std::cout << "test_v203_solattn2_lv4: ALL PASSED\n";
    return 0;
}
