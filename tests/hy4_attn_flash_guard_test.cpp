#include "../src/hy4/hy4_attn_flash_guard.hpp"

#include <cstdint>
#include <cstdio>
#include <initializer_list>

#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);        \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main() {
    using hy4::AttnFlashFlags;
    using hy4::attn_chunk_straddles_ix_top;
    using hy4::attn_prompt_flash_flags;

    // 1. Exhaustive type-safety invariant across 2,560 state combinations:
    //    k::attn_flash() (float* qcat / float* o) must NEVER be enabled when
    //    attn_f16_ok or attn_fp8_ok is true; when both are false, behavior
    //    matches the original predicates bit-for-bit.
    int tested = 0;
    for (int pp = 0; pp <= 1; ++pp)
    for (int wrap = 0; wrap <= 1; ++wrap)
    for (int fl = 0; fl <= 1; ++fl)
    for (int fp8 = 0; fp8 <= 1; ++fp8)
    for (int f16 = 0; f16 <= 1; ++f16)
    for (int H : {4, 8, 16, 32, 64})
    for (int kv_fmt = 0; kv_fmt <= 3; ++kv_fmt)
    for (int fl4 = 0; fl4 <= 1; ++fl4)
    for (int swa_force = 0; swa_force <= 1; ++swa_force) {
        const AttnFlashFlags r = attn_prompt_flash_flags(
            pp != 0, wrap != 0, fl != 0, fp8 != 0, f16 != 0, H, kv_fmt, fl4 != 0, swa_force != 0);
        if (f16 || fp8) {
            CHECK(!r.fl_on);
            CHECK(!r.fl_dense);
            CHECK(!r.fl_swa);
        } else {
            const bool want_on = (pp != 0) && !wrap && (fl != 0) && (H % 32 == 0) &&
                                 (kv_fmt < 2 || fl4 != 0);
            const bool want_dense = (pp != 0) && !wrap && (fl != 0) &&
                                    (kv_fmt < 2 || (H % 32 == 0 && fl4 != 0));
            const bool want_swa = want_dense && (H >= 16 || swa_force != 0);
            CHECK(r.fl_on == want_on);
            CHECK(r.fl_dense == want_dense);
            CHECK(r.fl_swa == want_swa);
        }
        ++tested;
    }
    CHECK(tested == 2560);

    // 2. Hy4.1-Flash prefix reuse, with FP8 off and the other FP16 prerequisites met.
    // The chunk can cross 2048 while its first 64-token sub-batch is still dense.
    // Check both F16 and Q8 caches, independently of the qcat/o element type.
    constexpr int kp = 4, ix_top_k = 2048, top = ix_top_k / kp - 1;
    struct Case {
        int H;
        std::int64_t p0;
        int T;
        bool expect_straddle;
        bool expect_f16;
        bool expect_fl_dense;
    };
    const Case cases[] = {
        { 8,    0, 2048, false, false, true  },  // TP4 fresh chunk 0: [0, 2048) all <= top -> FP32 flash
        { 8,   17, 2048, true,  true,  false },  // TP4 cached=17 C2K: straddles 2048 -> FP16 attn_prompt only!
        { 8,   22, 2048, true,  true,  false },  // TP4 cached=22 C2K: straddles 2048 -> FP16 attn_prompt only!
        { 8,   17,  969, false, false, true  },  // TP4 cached=17 1K:  [17, 986) all <= top -> FP32 flash
        { 8, 1041, 1024, true,  true,  false },  // TP4 cached=17 C1K chunk 2: straddles 2048 -> FP16 attn_prompt only!
        { 8, 2048, 2048, false, true,  false },  // TP4 chunk 2 post-2048: split path -> FP16 attn_prompt only!
        {16,   17, 2048, true,  true,  false },  // TP2 (H=16, H%32!=0) straddles 2048 -> FP16 attn_prompt only!
        {32,   17, 2048, true,  false, true  },  // TP1 (H=32, H%32==0) -> fl_ix_check=true -> FP32 flash
    };
    for (const Case& c : cases) {
        CHECK(attn_chunk_straddles_ix_top(c.p0, c.T, kp, top) == c.expect_straddle);
        const bool fl_ix_check = (c.H % 32 == 0) || ((c.p0 + c.T - 1) / kp <= top);
        const bool attn_f16_ok = !fl_ix_check;
        CHECK(attn_f16_ok == c.expect_f16);
        for (int kv_fmt : {0, 1}) {
            const auto f = attn_prompt_flash_flags(true, false, true, false, attn_f16_ok, c.H, kv_fmt, false, false);
            CHECK(f.fl_dense == c.expect_fl_dense);
            bool saw_dense = false, saw_picks = false;
            for (int t0 = 0; t0 < c.T; t0 += 64) {
                const int ts = (c.T - t0 < 64) ? (c.T - t0) : 64;
                const bool all = (c.p0 + t0 + ts - 1) / kp <= top;
                saw_dense |= all;
                saw_picks |= !all;
                if (attn_f16_ok) CHECK(!(all ? f.fl_dense : f.fl_on));
            }
            if (c.expect_straddle) CHECK(saw_dense && saw_picks);
        }
    }

    // 3. Edge cases for straddle helper
    CHECK(!attn_chunk_straddles_ix_top(-1, 2050, 4, 511));
    CHECK(!attn_chunk_straddles_ix_top(0, 0, 4, 511));
    CHECK(!attn_chunk_straddles_ix_top(0, 2048, 0, 511));
    CHECK(!attn_chunk_straddles_ix_top(0, 2048, 4, -1));
    CHECK(!attn_chunk_straddles_ix_top(2048, 64, 4, 511));
    CHECK(attn_chunk_straddles_ix_top(2047, 2, 4, 511));

    // 4. forward_batch uses the token path up to kMaxWin. Force cannot turn it into a prompt.
    constexpr int W = 16;  // k::kMaxWin in hy4_kernels.cuh (GPU header)
    for (int T : {1, 8, W, W + 1}) {
        for (int H : {8, 32}) {
            const auto f = attn_prompt_flash_flags(T > W, false, true, false, false, H, 0, false, true);
            CHECK(f.fl_on == (T > W && H == 32));
            CHECK(f.fl_dense == (T > W));
            CHECK(f.fl_swa == (T > W));
        }
    }

    std::printf("hy4_attn_flash_guard_test: %d exhaustive + 8 prefix cases (F16/Q8) + window boundary PASS\n", tested);
    return 0;
}
