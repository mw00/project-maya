#include "../src/hy4/hy4_attn_flash_guard.hpp"
#include "../src/hy4/hy4_attn_fp8_guard.hpp"

#include <cstdio>
#include <set>

#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);        \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main() {
    using hy4::AttnDeqState;
    using hy4::AttnFlashFlags;
    using hy4::AttnFp8LtKey;
    using hy4::attn_fp8_enabled;
    using hy4::attn_prompt_flash_flags;
    using hy4::kAttnFp8LtTagPV;
    using hy4::kAttnFp8LtTagQK;
    using hy4::make_attn_fp8_lt_key;

    // 1. Default policy: FP8 attention is strictly opt-in (HY4_ATTN_FP8=1).
    //    Unset, empty, "0", and negative values all keep it off.
    CHECK(!attn_fp8_enabled(nullptr));
    CHECK(!attn_fp8_enabled(""));
    CHECK(!attn_fp8_enabled("0"));
    CHECK(!attn_fp8_enabled("-1"));
    CHECK(attn_fp8_enabled("1"));
    CHECK(attn_fp8_enabled("2"));

    // 2. On 2x RTX 5060 Ti layer split (H=32, Q8 KV, sm_120, flash_on=true):
    //    with HY4_ATTN_FP8 unset or 0, fl_swa_check stays true -> attn_f16_ok=false,
    //    attn_fp8_ok=false -> SWA uses exact attn_flash.
    for (const char* env_v : {static_cast<const char*>(nullptr), "0"}) {
        const bool attn_fp8_env = attn_fp8_enabled(env_v);
        const bool fl_swa_check = !attn_fp8_env;
        const bool attn_f16_ok = !fl_swa_check;
        const bool attn_fp8_ok = attn_f16_ok && attn_fp8_env;
        const AttnFlashFlags fl = attn_prompt_flash_flags(
            /*prompt_path=*/true, /*wrapped=*/false, /*flash_enabled=*/true,
            attn_fp8_ok, attn_f16_ok, /*heads=*/32, /*kv_fmt=Q8*/ 1,
            /*flash_4bit_ok=*/false, /*swa_flash_force=*/false);
        CHECK(!attn_fp8_ok);
        CHECK(!attn_f16_ok);
        CHECK(fl.fl_swa);
        CHECK(fl.fl_on);
        CHECK(fl.fl_dense);
    }

    // 3. Deq format-tag regression: switching from FP8 to FP16 on a fallback
    //    sub-batch (or vice versa) MUST trigger a reset so FP8 bytes in kbuf
    //    are never interpreted as FP16 keys.
    {
        AttnDeqState dq;
        CHECK(dq.needs_reset(3584, 4160, /*want_fp8=*/true, 8192));
        dq.reset_fp8(3584, 1216);
        dq.hi = 4160;
        // Same FP8 format within stride: no reset.
        CHECK(!dq.needs_reset(3648, 4224, /*want_fp8=*/true, 8192));
        // Fallback to FP16 on a trailing sub-batch in the exact same range: MUST reset!
        CHECK(dq.needs_reset(3648, 4224, /*want_fp8=*/false, 8192));
        dq.reset_f16(3648);
        dq.hi = 4224;
        CHECK(!dq.fp8);
        CHECK(dq.vt_stride == 0);
        // Same FP16 format within deq_rows: no reset.
        CHECK(!dq.needs_reset(3712, 4288, /*want_fp8=*/false, 8192));
        // Switching back to FP8: MUST reset!
        CHECK(dq.needs_reset(3712, 4288, /*want_fp8=*/true, 8192));
        // Exceeding vt_stride on FP8: MUST reset!
        dq.reset_fp8(3584, 1216);
        dq.hi = 4784;
        CHECK(dq.needs_reset(4224, 4801, /*want_fp8=*/true, 8192));
    }

    // 4. cuBLASLt FP8 key separation: Q@K^T and P@V^T on SWA shapes (nk16=512/576,
    //    KL=512, KR=576, ts*H=2048, vt_stride=1216/4640) must NEVER collide.
    {
        const AttnFp8LtKey qk_512 = make_attn_fp8_lt_key(512, 2048, 576, 576, 576, 512, kAttnFp8LtTagQK);
        const AttnFp8LtKey pv_512 = make_attn_fp8_lt_key(512, 2048, 512, 4640, 512, 512, kAttnFp8LtTagPV);
        const AttnFp8LtKey qk_576 = make_attn_fp8_lt_key(576, 2048, 576, 576, 576, 576, kAttnFp8LtTagQK);
        const AttnFp8LtKey pv_576_a = make_attn_fp8_lt_key(512, 2048, 576, 4640, 576, 512, kAttnFp8LtTagPV);
        const AttnFp8LtKey pv_576_b = make_attn_fp8_lt_key(512, 2048, 576, 1216, 576, 512, kAttnFp8LtTagPV);
        const AttnFp8LtKey pv_576_c = make_attn_fp8_lt_key(512, 2048, 576, 4640, 560, 512, kAttnFp8LtTagPV);
        std::set<AttnFp8LtKey> keys = {qk_512, pv_512, qk_576, pv_576_a, pv_576_b, pv_576_c};
        CHECK(keys.size() == 6);
    }

    std::printf("hy4_attn_fp8_guard_test: PASS\n");
    return 0;
}
