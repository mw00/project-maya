#pragma once

#include <cstdint>
#include <cstdlib>

namespace hy4 {

// Prompt FP8 attention is opt-in (HY4_ATTN_FP8=1). Leaving it off by default
// keeps exact attn_flash (H >= 16) and FP16 attn_prompt (H <= 8) active so
// long prompts do not lose recall from 3-bit-mantissa FP8 Q/K/P/V rounding
// across 31 SWA layers in series. Explicit HY4_ATTN_FP8=0 stays off.
inline bool attn_fp8_enabled(const char* env_val) {
    return env_val != nullptr && env_val[0] != '\0' && std::atoi(env_val) > 0;
}

// Tracks the contiguous key span [base, hi) currently dequantized in gp.kbuf
// together with its element format (FP8 E4M3 K8+VT8 vs FP16 K).
struct AttnDeqState {
    int64_t base = -1;
    int64_t hi = 0;
    int vt_stride = 0;
    bool fp8 = false;

    bool needs_reset(int64_t k0, int64_t k1, bool want_fp8, int64_t span_cap) const {
        if (base < 0 || fp8 != want_fp8 || k0 < base) return true;
        if (want_fp8) return vt_stride <= 0 || (k1 - base) > (int64_t) vt_stride;
        return (k1 - base) > span_cap;
    }

    void reset_fp8(int64_t k0, int stride) {
        base = k0;
        hi = k0;
        vt_stride = stride;
        fp8 = true;
    }

    void reset_f16(int64_t k0) {
        base = k0;
        hi = k0;
        vt_stride = 0;
        fp8 = false;
    }
};

// Distinct cuBLASLt op tags for FP8 attention so Q@K^T and P@V^T never share a
// cached algorithm key across incompatible leading dimensions or matrix shapes.
inline constexpr int kAttnFp8LtTagQK = 3;
inline constexpr int kAttnFp8LtTagPV = 4;

struct AttnFp8LtKey {
    int m = 0, n = 0, k = 0, ldc = 0, lda = 0, ctype = 0, batch = 0, ldb = 0;

    bool operator==(const AttnFp8LtKey& o) const {
        return m == o.m && n == o.n && k == o.k && ldc == o.ldc && lda == o.lda && ctype == o.ctype &&
               batch == o.batch && ldb == o.ldb;
    }
    bool operator<(const AttnFp8LtKey& o) const {
        if (m != o.m) return m < o.m;
        if (n != o.n) return n < o.n;
        if (k != o.k) return k < o.k;
        if (ldc != o.ldc) return ldc < o.ldc;
        if (lda != o.lda) return lda < o.lda;
        if (ctype != o.ctype) return ctype < o.ctype;
        if (batch != o.batch) return batch < o.batch;
        return ldb < o.ldb;
    }
};

inline AttnFp8LtKey make_attn_fp8_lt_key(int M, int N, int K, int lda, int ldb, int ldc, int op_tag) {
    return AttnFp8LtKey{M, N, K, ldc, lda, op_tag, 1, ldb};
}

}  // namespace hy4
