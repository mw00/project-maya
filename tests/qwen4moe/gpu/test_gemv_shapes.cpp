// Project Maya - qwen4moe
//
// test_gemv_shapes.cpp - the canonical GEMV at the shapes and weight types of the real Qwen4-35B-A3B UD-IQ1_S
// download (docs/qwen4moe/GPU_DESIGN.md 4.2, 7.3; row G3 of section 8). The canonical case of test_gemv.cpp uses
// n_out 17, 33 and 5 and n_in 4128, 4352 and 768; the real file's rows are 2048, 8192, 256, 4096, 512 and 4 wide and
// its matrices have 260, 512, 2048, 8192 and 12288 rows, the hc_*_down_inject ones split after their last 4 rows by
// q4_epi_scale_silu_lo. Those are what the backend runs on every step: n_in is the real one in every case below and
// n_out the real one too, except the one shape the emulation cannot afford - ple_key's 8192 rows of n_in 2048, which
// runs a shorter count of its own rows (the emulation pays n_out * n_in per launch, and a GEMV's rows are
// independent). Rows are compared bit for bit against q4c_gemv_row (q4_canon.h) - the CPU canonical code, decoders
// included - for every type the file uses: F32, F16, BF16, Q8_0, Q4_K, Q5_K, IQ4_NL, IQ1_S, IQ1_M, IQ2_XXS and IQ2_XS.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W)
// and for a GPU (nvcc -x cu / hipcc), like test_gemv.cpp.

#include "gpu/q4k_gemv.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    include "../../../src/qwen4moe/sycl/q4s_gemv.cpp"
#else
#    include "../../../src/qwen4moe/gpu/q4g_gemv.cu"
#endif

#include "q4_canon.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void sync_dev() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void gemv(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemv(q4t::queue(), a);
#else
    q4g_gemv((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

// Under AddressSanitizer every emulated GPU thread is an OS thread (about 50 times slower): fewer columns then.
bool light() {
#if defined(__SANITIZE_ADDRESS__)
    return true;
#else
    const char * e = std::getenv("Q4_TEST_LIGHT");
    return e && std::strcmp(e, "1") == 0;
#endif
}

int block_of(uint32_t t) {
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    return qk;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

// a random FP16 scale of moderate size (2^-8 .. 2^-4, either sign), as test_gemv.cpp's sane_f16
uint16_t sane_f16(q4t::rng & r) {
    return (uint16_t) (((r.u32() & 1u) << 15) | ((uint32_t) (7 + r.range(0, 3)) << 10) | (r.u32() & 0x3ffu));
}

// the FP16 fields of a block (q4k_decode.h's layouts), as test_gemv.cpp's f16_fields
std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_1: case q4::T_Q5_1: case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q2_K: return {80, 82};
        case q4::T_Q3_K: return {108};
        case q4::T_Q6_K: return {208};
        case q4::T_Q4_0: case q4::T_Q5_0: case q4::T_Q8_0: case q4::T_IQ4_NL: case q4::T_IQ2_XXS: case q4::T_IQ2_XS:
        case q4::T_IQ2_S: case q4::T_IQ3_XXS: case q4::T_IQ3_S: case q4::T_IQ1_S: case q4::T_IQ4_XS: return {0};
        default: return {};
    }
}

// n_rows rows of n_in values of type t: random codes with finite, moderate scales (no NaN or infinity), as
// test_gemv.cpp's sane_weight
std::vector<uint8_t> sane_weight(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_rows) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_rows));
    const int            qk = block_of(t);
    if (qk == 1) {
        const int64_t n = n_in * n_rows;
        for (int64_t i = 0; i < n; ++i) {
            const float v = r.normal() * 0.1f;
            if (t == q4::T_F32) {
                std::memcpy(b.data() + 4 * i, &v, 4);
            } else if (t == q4::T_F16) {
                put16(b.data() + 2 * i, q4::fp32_to_fp16(v));
            } else {
                put16(b.data() + 2 * i, q4::fp32_to_bf16(v));
            }
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    int bytes = 0;
    q4d_block_of(t, bytes, bytes);
    const size_t nb = b.size() / (size_t) bytes;
    for (size_t k = 0; k < nb; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16(r));
        }
        if (t == q4::T_IQ1_M) {  // the FP16 scale is the top nibbles of the four 16-bit words at 48 .. 55
            const uint16_t h = sane_f16(r);
            for (int q = 0; q < 4; ++q) {
                blk[48 + 2 * q + 1] = (uint8_t) ((blk[48 + 2 * q + 1] & 0x0f) | (((h >> (4 * q)) & 15) << 4));
            }
        }
    }
    return b;
}

struct dev_weight {
    std::vector<uint8_t>  host;
    q4t::dev_buf<uint8_t> dev;
    q4_wdesc              w;

    dev_weight(uint32_t t, int64_t n_in, int64_t n_out, std::vector<uint8_t> bytes)
        : host(std::move(bytes)), dev(host.size() ? host.size() : 1) {
        dev.upload(host);
        w.type      = t;
        w.n_in      = (int32_t) n_in;
        w.n_out     = (int32_t) n_out;
        w.row_bytes = q4::row_bytes(t, n_in);
        w.data      = dev.p;
    }

    const uint8_t * row(int64_t r) const { return host.data() + (uint64_t) r * w.row_bytes; }
};

const float k_sentinel = -12345.5f;

// the rows this test reads back: every row when the matrix is small, else the first 24, the last 8 and 8 spread out
// (the first and last rows of a 16-lane block and the partial one matter, so nothing is left to a sample alone)
std::vector<int64_t> rows_of(int64_t n_out) {
    std::vector<int64_t> rows;
    if (n_out <= 64) {
        for (int64_t r = 0; r < n_out; ++r) {
            rows.push_back(r);
        }
        return rows;
    }
    for (int64_t r = 0; r < 24; ++r) {
        rows.push_back(r);
    }
    for (int64_t k = 0; k < 16; ++k) {
        rows.push_back((int64_t) (n_out / 16) * k + (k & 1));  // inside every sixteenth of the rows
    }
    for (int64_t r = n_out - 8; r < n_out; ++r) {
        rows.push_back(r);
    }
    return rows;
}

// one shape: the canonical GEMV, and the same with the epilogue the mixer's merged down+inject product uses
Q4T_CASE(shapes) {
    // (type, n_in, n_out, epilogue): the tensors of the real file, by the shape the schedule hands to mm
    struct shape {
        uint32_t t;
        int64_t  n_in, n_out;
        int32_t  epi;  // q4_epi_none, or q4_epi_scale_silu_lo with the last 4 rows into y2 (an hc down_inject)
    };
    // The type, n_in and n_out of every tensor the schedule sends through mm, named by its tensor class. n_in and
    // n_out are the real ones, except ple_key's row count: a shorter run of the same rows, where the real count only
    // multiplies the work-groups by 32.
    const std::vector<shape> cases = {
        {q4::T_Q4_K, 2048, 12288, q4_epi_none},        // attn_qkv_gate        [12288, 2048] (real; the widest row count)
        {q4::T_Q4_K, 4096, 512, q4_epi_none},          // ssm_out              [2048, 4096]
        {q4::T_Q4_K, 256, 8192, q4_epi_none},          // hc_attn_up, hc_ffn_up [8192, 256] (real)
        {q4::T_Q8_0, 8192, 260, q4_epi_scale_silu_lo}, // hc_*_down_inject     [260, 8192] (real: the split epilogue)
        {q4::T_Q8_0, 2048, 64, q4_epi_none},           // ssm_beta_alpha       [64, 2048] (real)
        {q4::T_Q5_K, 2048, 512, q4_epi_none},          // ffn_gate_shexp, ffn_up_shexp [512, 2048] (real)
        {q4::T_Q5_K, 512, 2048, q4_epi_none},          // ffn_down_shexp       [2048, 512] (real)
        {q4::T_IQ1_S, 2048, 512, q4_epi_none},         // ffn_gate_exps, ffn_up_exps [512, 2048] (real)
        {q4::T_IQ1_M, 2048, 512, q4_epi_none},         // the same, the layers that use IQ1_M
        {q4::T_IQ2_XXS, 512, 2048, q4_epi_none},       // ffn_down_exps        [2048, 512] (real)
        {q4::T_IQ2_XS, 512, 2048, q4_epi_none},        // ffn_down_exps, the layers that use IQ2_XS
        {q4::T_F32, 2048, 256, q4_epi_none},           // ffn_gate_inp         [256, 2048] (real)
        {q4::T_BF16, 2048, 256, q4_epi_none},          // ple_key              [8192, 2048] (256 of its 8192 rows)
        {q4::T_F16, 4, 8192, q4_epi_none},             // ple_conv1d           [8192, 4] (real)
        {q4::T_IQ4_NL, 2048, 512, q4_epi_none},        // token_embd, per_layer_token_embd (rows sampled)
    };

    q4t::rng r(0x6e3d0005);
    size_t   n_cases = 0;
    for (const shape & s : cases) {
        // The emulation starts one thread per work-item and its launcher runs 16 rows per work-group, so a matrix of
        // thousands of rows costs seconds per launch there (nothing on a GPU): the two widest cases take T 1 and 8
        // only, and the light runs (AddressSanitizer, Q4_TEST_LIGHT=1) skip every case past 512 rows.
        if (light() && s.n_out > 512) {
            continue;
        }
        const auto t_shape0 = std::chrono::steady_clock::now();
        const std::vector<int64_t> rows = rows_of(s.n_out);
        dev_weight                 W(s.t, s.n_in, s.n_out, sane_weight(r, s.t, s.n_in, s.n_out));
        const int64_t              ldx = s.n_in + 3, ldy = s.n_out + 2, ldy2 = 6;  // strides that are not the width
        const int                  n_lo = s.n_out - 4;
        const float                alpha = 0.25f;
        const std::vector<float>   xh    = q4t::normal_vec(r, (size_t) (8 * ldx));
        q4t::dev_buf<float>        x(xh), y((size_t) (8 * ldy)), y2((size_t) (8 * ldy2));
        std::vector<float>         wv((size_t) (8 * ldy)), wv2((size_t) (8 * ldy2));
        for (int c = 0; c < 8; ++c) {
            for (int64_t rw : rows) {
                float v = q4c_gemv_row(s.t, W.row(rw), xh.data() + (int64_t) c * ldx, s.n_in);
                if (s.epi == q4_epi_scale_silu_lo) {
                    v = v * alpha;
                    if (rw >= n_lo) {
                        wv2[(size_t) (c * ldy2 + (rw - n_lo))] = v;
                        continue;
                    }
                    v = q4x_silu(v);
                }
                wv[(size_t) (c * ldy + rw)] = v;
            }
        }
        // T = 1 (a decode step) and T = 8 (the widest column count the GEMV takes, TC 8): test_gemv.cpp sweeps
        // every T and every column template, this test pins the shapes and types.
        const std::vector<int> ts = {1, 8};
        for (int T : ts) {
            y.upload(std::vector<float>(y.n, k_sentinel));
            y2.upload(std::vector<float>(y2.n, k_sentinel));
            q4a_mm a{};
            a.w     = W.w;
            a.x     = x.p;
            a.ldx   = (int32_t) ldx;
            a.y     = y.p;
            a.ldy   = (int32_t) ldy;
            a.T     = T;
            a.alpha = alpha;
            if (s.epi != q4_epi_none) {
                a.epi  = s.epi;
                a.n_lo = n_lo;
                a.y2   = y2.p;
                a.ldy2 = (int32_t) ldy2;
            }
            gemv(a);
            const std::vector<float> got = y.download(), got2 = y2.download();
            size_t                   bad = 0;
            std::string              ex;
            for (int c = 0; c < 8; ++c) {
                for (int64_t o : rows) {  // the rows this test read back; the others hold no reference
                    const size_t i = (size_t) (c * ldy + o);
                    // the split rows of q4_epi_scale_silu_lo go to y2, so y keeps its sentinel for them
                    const float want = c < T && (s.epi == q4_epi_none || o < n_lo) ? wv[i] : k_sentinel;
                    if (!q4t::same_bits(got[i], want) && bad++ == 0) {
                        char b[200];
                        std::snprintf(b, sizeof b, "%s n_in %" PRId64 " n_out %" PRId64 " T %d col %d row %" PRId64
                                      ": %.9g want %.9g", q4::type_name(s.t), s.n_in, s.n_out, T, c, o, (double) got[i],
                                      (double) want);
                        ex = b;
                    }
                }
                for (int64_t o = 0; o < ldy2; ++o) {
                    const size_t i = (size_t) (c * ldy2 + o);
                    // only the split rows' own columns are written; ldy2 is wider than that on purpose
                    const float want = c < T && s.epi != q4_epi_none && o < s.n_out - n_lo ? wv2[i] : k_sentinel;
                    if (!q4t::same_bits(got2[i], want) && bad++ == 0) {
                        char b[200];
                        std::snprintf(b, sizeof b, "%s n_in %" PRId64 " inject T %d col %d row %" PRId64 ": %.9g want %.9g",
                                      q4::type_name(s.t), s.n_in, T, c, o, (double) got2[i], (double) want);
                        ex = b;
                    }
                }
            }
            ++n_cases;
            Q4T_CHECK(bad == 0, "%s (T %d)", ex.c_str(), T);
        }
        q4t::note("  %-8s n_in %5lld n_out %6lld: %.2f s", q4::type_name(s.t), (long long) s.n_in, (long long) s.n_out,
                  q4t::seconds_since(t_shape0));
    }
    q4t::note("  %zu shape cases at the real file's shapes; up to 48 rows read back per case (every row when n_out is "
              "64 or fewer): the first and last ones, the partial block and one in every sixteenth",
              n_cases);
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_gemv_shapes");
}
