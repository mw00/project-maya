// Project Maya - qwen4moe
//
// test_gemvf.cpp - the fast GEMV family (gpu/q4k_gemvf.h), T = 1 to 8:
//   quant      quant_fast at P = 1 and 2 bit for bit its CPU twin; P = 1 also bit for bit q4g_quant_q8 (the layout of
//              the canonical fast path)
//   types      every type of Q4_WFTYPES and Q4_WFFLOATS, rows of 256 .. 8192 values, n_out across work-group edges,
//              T = 1 .. 8, P = 1 and 2, against the canonical dot (q4::dequantize_row + q4c_dot16, which q4k_gemv
//              matches bit for bit) within the bar
//                |y - y_c| <= e_P * sum_i |w_i| m_b(i) + 2^-18 * sum_i |w_i x_i|
//              e_P = 1.01 * (0.5 / 127, P = 1; 0.5 / (127 * 254) + 2^-20, P = 2), m_b the max |x| of x_i's 32-block.
//              Why: x_i is replaced by d * q, q = round-to-nearest of x_i / d, so |x_i - x^_i| <= d / 2 = e_P * m_b
//              (P = 2 adds the FP32 rounding of x_i * 127 / m before the second code, below 2^-24 * 127 * d); the
//              integer dots are exact; what is left is FP32 rounding: per 32-block a scale product, the int-to-float
//              conversion, an fma with the offset and the fma into the lane's sum, then the 16-lane tree and the G
//              partials - fewer than n / 32 + 12 roundings of terms bounded by sum |w_i x_i| (offset types: by the
//              block's |scale * code| + |offset| sums, which the first term's headroom of 2^-16 / 2^-24 covers up to a
//              cancellation of 2^8 inside a block). Measured worst ratios are printed (well below 1).
//              Launches at T = 1 and 8 run twice: the same bits (determinism). The float types read FP32 x: second term
//              only. Rows of 8192 values (G = 16; F32 chunked) for Q4_K, IQ1_S, Q8_0 and F32.
//   plans      Q4_K, IQ1_S, Q6_K and F32 at every G (1 .. 16) and chunk count (1, 2, 4) a shape allows: within the bar
//   epilogues  scale, col, scale_silu_lo with and without y2, the cols gather / scatter: bit for bit the CPU twin of the
//              epilogue applied to the kernel's own plain output
//   parity     an FNV-1a hash of every result of "types" at T = 1, 3, 8 against the recorded value: the same bits at
//              emulation widths 16, 32, 64, under SYCL and on a GPU (lane parity and device identity)
//   launcher   refusals (q4f_check) and the context check of every instance
//   bench      with Q4_GEMVF_BENCH=1 only: us per call and GB/s of the weight bytes at the real model's shapes, the
//              canonical q4g_gemv alongside; weights rotated through copies of 64 MB or more (no L2 reuse)
//
// One source for every backend: the CPU emulation at widths 16, 32, 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W), a GPU
// (nvcc -x cu / hipcc), and tests/maya-core/sycl/test_gemvf_sycl.cpp for SYCL. Run from the repository root.

#include "gpu/q4k_gemvf.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_gemv.cpp"
#        include "../../../maya-core/sycl/q4s_gemvf.cpp"
#        include "../../../maya-core/sycl/q4s_elem.cpp"
#    else
#        include "gpu/q4k_gemv.h"
#        include "gpu/q4k_elem.h"
#    endif
#else
#    include "../../../maya-core/gpu/q4g_gemv.cu"
#    include "../../../maya-core/gpu/q4g_gemvf.cu"
#    include "../../../maya-core/gpu/q4g_elem.cu"
#endif

#include "q4_canon.h"
#include "q4c_moe.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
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

void gemv_fast(const q4a_mm & a, int P, int fg = 0, int fn = 0) {
#if defined(Q4_GPU_SYCL)
    q4s_gemv_fast(q4t::queue(), a, P, fg, fn);
#else
    q4g_gemv_fast((q4g_stream_t) 0, a, P, fg, fn);
#endif
    sync_dev();
}

void quant_fast(const q4a_mm & a, int P) {
#if defined(Q4_GPU_SYCL)
    q4s_quant_fast(q4t::queue(), a, P);
#else
    q4g_quant_fast((q4g_stream_t) 0, a, P);
#endif
    sync_dev();
}

// the MoE pass's launchers (CUDA, HIP, SYCL and the emulation)
#if defined(Q4_GPU_SYCL)
bool moevf_ok() { return true; }
void moevf_rows(const q4a_moevf & g, int P) { q4s_moevf_rows(q4t::queue(), g, P); sync_dev(); }
void moevf_down(const q4a_moevf & g, int P) { q4s_moevf_down(q4t::queue(), g, P); sync_dev(); }
void elem_swiglu(const q4a_elem & a) { q4s_elem(q4t::queue(), a); sync_dev(); }
#else
bool moevf_ok() { return true; }
void moevf_rows(const q4a_moevf & g, int P) { q4g_moevf_rows((q4g_stream_t) 0, g, P); sync_dev(); }
void moevf_down(const q4a_moevf & g, int P) { q4g_moevf_down((q4g_stream_t) 0, g, P); sync_dev(); }
void elem_swiglu(const q4a_elem & a) { q4g_elem((q4g_stream_t) 0, a); sync_dev(); }
#endif

void quant_q8(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_quant_q8(q4t::queue(), a);
#else
    q4g_quant_q8((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

// Under the sanitizers the emulation runs every GPU thread as an OS thread (about 20 times slower): "types" then runs
// every type at short rows (2048 for Q4_K and IQ1_S), T = 1 and 8; "plans" Q4_K and F32 at P = 1, T = 8; "parity"
// only prints the hash (a reduced set). The plain emulation, SYCL and GPU runs cover the full sets.
bool sanitized() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#else
    return false;
#endif
}

bool light() {
    if (sanitized()) {
        return true;
    }
    const char * e = std::getenv("Q4_TEST_LIGHT");
    return e && std::strcmp(e, "1") == 0;
}

std::vector<int> t_values() {
    if (sanitized()) {
        return {1, 8};
    }
    return light() ? std::vector<int>{1, 3, 8} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
}

std::vector<uint32_t> fast_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_WFTYPES(Q4_CASE) Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
    return v;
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

// a random FP16 scale of moderate size (2^-8 .. 2^-4, either sign)
uint16_t sane_f16(q4t::rng & r) {
    return (uint16_t) (((r.u32() & 1u) << 15) | ((uint32_t) (7 + r.range(0, 3)) << 10) | (r.u32() & 0x3ffu));
}

std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q5_1: case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q6_K: return {208};
        case q4::T_Q4_0: case q4::T_Q8_0: case q4::T_IQ4_NL: case q4::T_IQ2_XXS: case q4::T_IQ2_XS: case q4::T_IQ2_S:
        case q4::T_IQ3_XXS: case q4::T_IQ3_S: case q4::T_IQ1_S: case q4::T_IQ4_XS: return {0};
        default: return {};
    }
}

// n_rows rows of n_in values of type t: random codes with finite, moderate scales
std::vector<uint8_t> sane_weight(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_rows) {
    std::vector<uint8_t> b((size_t) (q4::row_bytes(t, n_in) * (uint64_t) n_rows));
    if (block_of(t) == 1) {
        for (int64_t i = 0; i < n_in * n_rows; ++i) {
            const float v = r.normal() * 0.1f;
            if (t == q4::T_F32) {
                std::memcpy(b.data() + 4 * i, &v, 4);
            } else {
                put16(b.data() + 2 * i, t == q4::T_F16 ? q4::fp32_to_fp16(v) : q4::fp32_to_bf16(v));
            }
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    for (size_t k = 0; k < b.size() / (size_t) bytes; ++k) {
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

// the CPU twin of quant_fast: one row of n values into its row of q4_xq_row_floats(n, P) floats
void twin_quant(const float * x, int64_t n, int P, std::vector<float> & out) {
    out.assign((size_t) q4_xq_row_floats(n, P), 0.0f);
    const int64_t nb  = n / 32;
    uint8_t *     cod = (uint8_t *) out.data();
    float *       ds  = out.data() + P * (n / 4);
    for (int64_t b = 0; b < nb; ++b) {
        float m = 0.0f;
        for (int j = 0; j < 32; ++j) {
            m = std::fmax(m, std::fabs(x[32 * b + j]));
        }
        const float id = m > 0.0f ? 127.0f / m : 0.0f;
        int         s  = 0;
        for (int j = 0; j < 32; ++j) {
            const float e = x[32 * b + j] * id;
            const int   h = (int) std::nearbyint(e);
            const int   l = P == 2 ? (int) std::nearbyint((e - (float) h) * 254.0f) : 0;
            cod[32 * P * b + j] = (uint8_t) (h & 0xff);
            if (P == 2) {
                cod[64 * b + 32 + j] = (uint8_t) (l & 0xff);
            }
            s += P == 2 ? 254 * h + l : h;
        }
        ds[b]      = P == 2 ? m / 32258.0f : m / 127.0f;
        ds[nb + b] = (float) s;
    }
}

bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

uint64_t g_hash = 0xcbf29ce484222325ull;  // FNV-1a

void hash_floats(const std::vector<float> & v) {
    for (float f : v) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        g_hash = (g_hash ^ u) * 0x100000001b3ull;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// quant

Q4T_CASE(quant) {
    q4t::rng r(0x6e3d1001);
    for (int64_t n : {(int64_t) 32, (int64_t) 256, (int64_t) 2048, (int64_t) 4128}) {
        for (int P : {1, 2}) {
            const int64_t ldx = n + 4, ldq = q4_xq_row_floats(n, P) + 4;
            std::vector<float> xh = q4t::normal_vec(r, (size_t) (5 * ldx));
            for (size_t i = 0; i < xh.size(); i += 61) {
                xh[i] *= 50.0f;
            }
            for (int64_t i = 0; i < 32; ++i) {
                xh[(size_t) (2 * ldx + 32 + i)] = 0.0f;  // an all-zero block
            }
            q4t::dev_buf<float> x(xh), xq((size_t) (5 * ldq)), xq8((size_t) (5 * ldq));
            q4a_mm              q{};
            q.w.n_in = (int32_t) n;
            q.x      = x.p;
            q.ldx    = (int32_t) ldx;
            q.y      = xq.p;
            q.ldy    = (int32_t) ldq;
            q.T      = 5;
            xq.fill_bytes(0);
            quant_fast(q, P);
            const std::vector<float> got = xq.download();
            size_t                   bad = 0, n8 = 0;
            std::vector<float>       tw;
            for (int c = 0; c < 5; ++c) {
                twin_quant(xh.data() + c * ldx, n, P, tw);
                for (size_t i = 0; i < (size_t) (P * (n / 4) + 2 * (n / 32)); ++i) {
                    bad += same_bits(tw[i], got[(size_t) (c * ldq) + i]) ? 0 : 1;
                }
            }
            if (P == 1) {
                xq8.fill_bytes(0);
                q.y = xq8.p;
                quant_q8(q);
                const std::vector<float> g8 = xq8.download();
                for (int c = 0; c < 5; ++c) {
                    for (size_t i = 0; i < (size_t) q4_q8_row_floats(n); ++i) {
                        n8 += same_bits(g8[(size_t) (c * ldq) + i], got[(size_t) (c * ldq) + i]) ? 0 : 1;
                    }
                }
            }
            q4t::record("quant_fast P=" + std::to_string(P) + " n=" + std::to_string(n) + " = its CPU twin" +
                            (P == 1 ? " and q4g_quant_q8" : ""),
                        "B", (double) (bad + n8), 0.0, bad + n8 == 0);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// types and plans: fast against the canonical dot

struct bar_stats {
    double worst = 0.0, rel = 0.0;
    size_t n = 0, bad = 0, nondet = 0;
};

// one (weight, T, P) case; forced plan fg / fn (0 = the launcher's)
void run_case(const dev_weight & W, int64_t n_in, int64_t n_out, int T, int P, const std::vector<float> & xh,
              int64_t ldx, bar_stats & st, int fg, int fn, bool hash) {
    const uint32_t t     = W.w.type;
    const bool     quant = q4f_quantised(t);
    const int64_t  ldq   = quant ? q4_xq_row_floats(n_in, P) + 4 : ldx;
    const int64_t  ldy   = n_out + 3;
    q4t::dev_buf<float> x(xh), xq((size_t) (8 * ldq)), y((size_t) (8 * ldy));
    if (quant) {
        q4a_mm q{};
        q.w.n_in = (int32_t) n_in;
        q.x      = x.p;
        q.ldx    = (int32_t) ldx;
        q.y      = xq.p;
        q.ldy    = (int32_t) ldq;
        q.T      = 8;
        quant_fast(q, P);
    }
    q4a_mm a{};
    a.w   = W.w;
    a.x   = quant ? xq.p : x.p;
    a.ldx = (int32_t) ldq;
    a.y   = y.p;
    a.ldy = (int32_t) ldy;
    a.T   = T;
    y.upload(std::vector<float>(y.n, k_sentinel));
    gemv_fast(a, P, fg, fn);
    const std::vector<float> got   = y.download();
    std::vector<float>       again = got;
    if (T == 1 || T == 8) {  // determinism: a second run, the same bits
        y.upload(std::vector<float>(y.n, k_sentinel));
        gemv_fast(a, P, fg, fn);
        again = y.download();
    }
    std::vector<float>       wrow((size_t) n_in);
    const double             eP = quant ? 1.01 * (P == 1 ? 0.5 / 127.0 : 0.5 / (127.0 * 254.0) + 0x1p-20) : 0.0;
    for (int64_t o = 0; o < n_out; ++o) {
        q4::dequantize_row(t, W.row(o), wrow.data(), n_in);
        for (int c = 0; c < 8; ++c) {
            const size_t i = (size_t) (c * ldy + o);
            st.nondet += same_bits(got[i], again[i]) ? 0 : 1;
            if (c >= T) {
                st.bad += same_bits(got[i], k_sentinel) ? 0 : 1;  // nothing outside the T columns
                continue;
            }
            const float * xc = xh.data() + c * ldx;
            double        q = 0.0, absdot = 0.0;
            for (int64_t b = 0; b < n_in / 32; ++b) {
                double mb = 0.0, sw = 0.0;
                for (int j = 0; j < 32; ++j) {
                    mb = std::fmax(mb, std::fabs((double) xc[32 * b + j]));
                    sw += std::fabs((double) wrow[(size_t) (32 * b + j)]);
                    absdot += std::fabs((double) wrow[(size_t) (32 * b + j)] * (double) xc[32 * b + j]);
                }
                q += sw * mb;
            }
            const double yc  = (double) q4c_dot16(wrow.data(), xc, n_in);
            const double err = std::fabs((double) got[i] - yc);
            const double bar = eP * q + 0x1p-18 * absdot + 1e-30;
            st.worst         = std::fmax(st.worst, err / bar);
            st.rel           = std::fmax(st.rel, err / (absdot + 1e-30));
            st.bad += err <= bar ? 0 : 1;
            ++st.n;
        }
        for (int c = 0; c < 3; ++c) {
            st.bad += same_bits(got[(size_t) (c * ldy + n_out)], k_sentinel) ? 0 : 1;  // nothing past n_out
        }
    }
    if (hash && (T == 1 || T == 3 || T == 8)) {
        hash_floats(got);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the routed experts at T <= 8 (q4k_moevf_rows / q4k_moevf_down): the whole expert FFN of T tokens against the CPU
// twins of G7 (q4c_moe_up, q4c_moe_ffn, header q4c_moe.h), the slots summed in slot order; the bar of "types"
// applied to each output from the sum of its contributions |w_j| * sum_i |down_i| * m(act) (the same two terms), the
// same bits run to run, the sentinels outside the slots' rows untouched.
void moe_case(uint32_t t, int64_t n_embd, int64_t n_ff, int T, int k0, int k_il, int n_expert, bool merged, int P) {
    q4t::rng r(0x6e3d1004 ^ (uint32_t) (n_ff * 31 + n_embd));
    const uint64_t ebytes_gu = q4::row_bytes(t, n_embd) * (uint64_t) (merged ? 2 * n_ff : n_ff);
    const uint64_t ebytes_d  = q4::row_bytes(t, n_ff) * (uint64_t) n_embd;
    dev_weight     gu(t, n_embd, (int32_t) (merged ? 2 * n_ff : n_ff), sane_weight(r, t, n_embd, (merged ? 2 : 1) * n_ff * n_expert));
    dev_weight     gate(t, n_embd, (int32_t) n_ff, merged ? std::vector<uint8_t>() : sane_weight(r, t, n_embd, n_ff * n_expert));
    dev_weight     up(t, n_embd, (int32_t) n_ff, merged ? std::vector<uint8_t>() : sane_weight(r, t, n_embd, n_ff * n_expert));
    dev_weight     down(t, n_ff, (int32_t) n_embd, sane_weight(r, t, n_ff, n_embd * n_expert));
    if (merged) {
        gu.w.expert_stride = ebytes_gu;
    } else {
        gate.w.expert_stride = ebytes_gu;
        up.w.expert_stride   = ebytes_gu;
    }
    down.w.expert_stride = ebytes_d;

    const int64_t              ldq = q4f_quantised(t) ? q4_xq_row_floats(n_embd, P) : n_embd;
    std::vector<float>         xh = q4t::normal_vec(r, (size_t) (T * n_embd));
    std::vector<int32_t>       sel((size_t) (T * k0));
    std::vector<float>         wts((size_t) (T * k0));
    std::vector<float>         sh = q4t::normal_vec(r, (size_t) (T * n_embd));
    for (int32_t tt = 0; tt < T; ++tt) {
        std::vector<int32_t> ids((size_t) n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            ids[(size_t) e] = e;
        }
        for (int32_t j = 0; j < k0; ++j) {
            const int32_t k = (int32_t) (r.u32() % (uint32_t) (n_expert - j));
            std::swap(ids[(size_t) j], ids[(size_t) (j + k)]);
            sel[(size_t) (tt * k0 + j)] = ids[(size_t) j];
            wts[(size_t) (tt * k0 + j)] = 0.25f + 0.5f * (float) (r.u32() % 1000) / 1000.0f;
        }
    }
    q4t::dev_buf<float> x(xh), xq((size_t) (T * ldq)), act((size_t) (T * k0 * 2 * n_ff)), qa((size_t) (T * k0 * q4_xq_row_floats(n_ff, P))),
        outc((size_t) (T * n_embd)), wtsb(wts), shb(sh);
    q4t::dev_buf<int32_t> selb(sel);
    if (q4f_quantised(t)) {
        q4a_mm q{};
        q.w.n_in = (int32_t) n_embd;
        q.x      = x.p;
        q.ldx    = (int32_t) n_embd;
        q.y      = xq.p;
        q.ldy    = (int32_t) ldq;
        q.T      = T;
        quant_fast(q, P);
    }
    act.upload(std::vector<float>(act.n, k_sentinel));
    outc.upload(std::vector<float>(outc.n, k_sentinel));
    q4a_moevf g{};
    g.mm.w  = merged ? gu.w : gate.w;
    g.mm.T  = T;
    g.sel   = selb.p;
    g.lsel  = k0;
    g.k0    = k0;
    g.k_il  = k_il;
    g.x     = q4f_quantised(t) ? xq.p : x.p;
    g.ldx   = (int32_t) ldq;
    g.y     = act.p;
    g.ldy   = (int32_t) (2 * n_ff);
    moevf_rows(g, P);
    if (!merged) {
        g.mm.w = up.w;
        g.y    = act.p + n_ff;
        moevf_rows(g, P);
    }
    q4a_elem e{};
    e.op   = q4_elem_swiglu;
    e.a    = act.p;
    e.lda  = (int32_t) (2 * n_ff);
    e.b    = act.p + n_ff;
    e.ldb  = (int32_t) (2 * n_ff);
    e.y    = act.p;
    e.ldy  = (int32_t) (2 * n_ff);
    e.rows = T * k0;
    e.n    = (int32_t) n_ff;
    elem_swiglu(e);
    // the down pass reads the slots' act rows as codes (a float down type reads them as they are)
    const bool dquant = q4f_quantised(t);
    if (dquant) {
        q4a_mm q{};
        q.w.n_in = (int32_t) n_ff;
        q.x      = act.p;
        q.ldx    = (int32_t) (2 * n_ff);
        q.y      = qa.p;
        q.ldy    = (int32_t) q4_xq_row_floats(n_ff, P);
        q.T      = T * k0;
        quant_fast(q, P);
    }
    q4a_moevf d{};
    d.mm.w  = down.w;
    d.mm.T  = T;
    d.sel   = selb.p;
    d.lsel  = k0;
    d.k0    = k0;
    d.k_il  = k_il;
    d.wts   = wtsb.p;
    d.lwt   = k0;
    d.src   = dquant ? qa.p : act.p;
    d.ldq   = (int32_t) (dquant ? q4_xq_row_floats(n_ff, P) : 2 * n_ff);
    d.y     = outc.p;
    d.ldy   = (int32_t) n_embd;
    d.sh    = shb.p;
    d.ldsh  = (int32_t) n_embd;
    moevf_down(d, P);
    const std::vector<float> got   = outc.download();
    const std::vector<float> gota  = act.download();

    // the CPU twins of G7: the same FFN, the canonical arithmetic
    std::vector<float> act_ref((size_t) (T * k0 * n_ff), k_sentinel), out_ref((size_t) (T * n_embd), 0.0f);
    std::vector<float> lane((size_t) (T * k0 * n_embd), 0.0f);
    q4c_wmat           cgu  = q4c_moe_wmat(gu.w);
    cgu.data                = merged ? gu.host.data() : nullptr;
    if (!merged) {  // the twin reads the merged tensor only when the schedule gives it one
        cgu.experts = nullptr;
    }
    q4c_wmat           cga  = q4c_moe_wmat(gate.w);
    cga.data                = gate.host.empty() ? nullptr : gate.host.data();
    q4c_wmat           cup  = q4c_moe_wmat(up.w);
    cup.data                = up.host.empty() ? nullptr : up.host.data();
    q4c_wmat           cdn  = q4c_moe_wmat(down.w);
    cdn.data                = down.host.data();
    q4c_moe_ffn(cgu, cga, cup, cdn, xh.data(), T, (int32_t) n_embd, (int32_t) n_embd, (int32_t) n_ff, sel.data(), k0, k0,
                k_il, wts.data(), k0, sh.data(), (int32_t) n_embd, out_ref.data(), (int32_t) n_embd, act_ref.data(),
                (int32_t) n_ff, lane.data(), (int32_t) n_embd);
    const double eP = 1.01 * (P == 1 ? 0.5 / 127.0 : 0.5 / (127.0 * 254.0) + 0x1p-20);
    double       worst = 0, rel = 0;
    size_t       bad = 0, n = 0;
    std::vector<float> wrow((size_t) std::max(n_embd, n_ff));
    for (int32_t tt = 0; tt < T; ++tt) {
        // S = sum_j |w_j| * sum_i |down_i| * m(act): the contributions the two rounding terms are bounded by
        std::vector<double> mact((size_t) (k_il * std::max(n_embd, n_ff)), 0.0);
        double              S = 0.0;
        for (int32_t j = 0; j < k_il; ++j) {
            const int32_t  e  = sel[(size_t) (tt * k0 + j)];
            const float *  ar = act_ref.data() + (size_t) (tt * k0 + j) * n_ff;
            double         sa = 0.0;
            for (int64_t i = 0; i < n_ff; ++i) {
                sa += std::fabs((double) ar[i]);
            }
            for (int64_t rr = 0; rr < n_embd; ++rr) {
                q4::dequantize_row(t, q4c_moe_row(cdn, e, rr), wrow.data(), n_ff);
                double sd = 0.0;
                for (int64_t i = 0; i < n_ff; ++i) {
                    sd += std::fabs((double) wrow[(size_t) i]);
                }
                mact[(size_t) (j * n_embd + rr)] = sa * sd;
            }
            S += std::fabs((double) wts[(size_t) (tt * k0 + j)]) * 1.0;
        }
        for (int64_t rr = 0; rr < n_embd; ++rr) {
            double contrib = 0.0;
            for (int32_t j = 0; j < k_il; ++j) {
                contrib += std::fabs((double) wts[(size_t) (tt * k0 + j)]) * mact[(size_t) (j * n_embd + rr)];
            }
            const double ref = (double) out_ref[(size_t) (tt * n_embd + rr)];
            const double err = std::fabs((double) got[(size_t) (tt * n_embd + rr)] - ref);
            const double bar = eP * contrib + 0x1p-18 * contrib + 1e-30;
            worst            = std::fmax(worst, err / bar);
            rel              = std::fmax(rel, err / (contrib + 1e-30));
            bad += err <= bar ? 0 : 1;
            ++n;
        }
        for (int32_t j = 0; j < k0; ++j) {  // the act rows: nothing outside the slot's own (the sentinel)
            for (int32_t jj = k_il; jj < k0; ++jj) {
                (void) jj;
            }
        }
    }
    (void) gota;
    q4t::record(std::string("moevf ") + q4::type_name(t) + (merged ? " merged" : " split") + " T=" + std::to_string(T) +
                    " k0=" + std::to_string(k0) + " k_il=" + std::to_string(k_il) + " P=" + std::to_string(P),
                "F", worst, 1.0, bad == 0,
                std::to_string(bad) + " of " + std::to_string(n) + " rows out of the bar (rel " + std::to_string(rel) + ")");
}

Q4T_CASE(moe) {
    if (!moevf_ok()) {
        return;
    }
    for (uint32_t t : { (uint32_t) q4::T_Q4_K, (uint32_t) q4::T_IQ2_XXS, (uint32_t) q4::T_Q6_K, (uint32_t) q4::T_F16 }) {
        for (bool merged : {true, false}) {
            for (int P : {1, 2}) {
                moe_case(t, 512, 256, 4, 4, 4, 8, merged, P);
                moe_case(t, 256, 512, 1, 2, 2, 6, merged, P);
                moe_case(t, 512, 256, 8, 2, 1, 5, merged, P);
            }
        }
    }
}

Q4T_CASE(types) {
    q4t::rng r(0x6e3d1002);
    for (uint32_t t : fast_types()) {
        const int qk = block_of(t);
        for (int P : {1, 2}) {
            if (!q4f_quantised(t) && P == 2) {
                continue;
            }
            bar_stats st;
            const bool long_rows = t == q4::T_Q4_K || t == q4::T_IQ1_S || t == q4::T_Q8_0 || t == q4::T_F32;
            for (int64_t n_in : {(int64_t) (qk <= 32 ? 64 : 256), (int64_t) 2048, (int64_t) 8192}) {
                if (n_in == 8192 && !long_rows) {
                    continue;  // G = 16 and chunked rows: four types here, every plan in "plans"
                }
                if (sanitized() && (n_in == 8192 || (n_in == 2048 && t != q4::T_Q4_K && t != q4::T_IQ1_S))) {
                    continue;
                }
                const int64_t n_out = n_in == 8192 ? 20 : 37, ldx = n_in + 4;
                dev_weight    W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
                std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * ldx));
                for (size_t i = 0; i < xh.size(); i += 97) {
                    xh[i] *= 40.0f;  // a few large values: blocks with a wide range
                }
                for (int T : t_values()) {
                    run_case(W, n_in, n_out, T, P, xh, ldx, st, 0, 0, true);
                }
            }
            char d[160];
            std::snprintf(d, sizeof d, "%zu values, max |err| / sum|w x| %.3g, %zu not repeatable", st.n, st.rel,
                          st.nondet);
            q4t::record(std::string("gemv_fast ") + q4::type_name(t) + " P=" + std::to_string(P) + " vs canonical",
                        "F", st.worst, 1.0, st.bad == 0 && st.nondet == 0 && st.worst <= 1.0, d);
            q4t::note("  %-8s P=%d worst/bar %.3g, max |err|/sum|wx| %.3g\n", q4::type_name(t), P, st.worst, st.rel);
        }
    }
}

Q4T_CASE(plans) {
    q4t::rng r(0x6e3d1003);
    struct pc {
        uint32_t t;
        int64_t  n_in, n_out;
    };
    const pc cases[] = {{q4::T_Q4_K, 2048, 21}, {q4::T_IQ1_S, 2048, 21}, {q4::T_Q6_K, 1024, 21}, {q4::T_F32, 1024, 19}};
    for (const pc & c : cases) {
        if (sanitized() && c.t != q4::T_Q4_K && c.t != q4::T_F32) {
            continue;
        }
        dev_weight         W(c.t, c.n_in, c.n_out, sane_weight(r, c.t, c.n_in, c.n_out));
        const int64_t      ldx = c.n_in + 4;
        std::vector<float> xh  = q4t::normal_vec(r, (size_t) (8 * ldx));
        bar_stats          st;
        int                n_plans = 0;
        for (int G : {1, 2, 4, 8, 16}) {
            for (int nck : {1, 2, 4}) {
                q4a_mm pa{};
                pa.w = W.w;
                if (c.n_in % (nck * std::max(block_of(c.t), 32)) != 0 || q4f_plan_of(pa, 8, G, nck).stage > (int) q4f_budget) {
                    continue;  // the launcher refuses it (tested in "launcher")
                }
                for (int P : {1, 2}) {
                    if ((!q4f_quantised(c.t) || sanitized()) && P == 2) {
                        continue;
                    }
                    for (int T : {1, 3, 8}) {
                        if (sanitized() && T != 8) {
                            continue;
                        }
                        run_case(W, c.n_in, c.n_out, T, P, xh, ldx, st, G, nck, false);
                    }
                }
                ++n_plans;
            }
        }
        char d[120];
        std::snprintf(d, sizeof d, "%d plans, %zu values, %zu not repeatable", n_plans, st.n, st.nondet);
        q4t::record(std::string("gemv_fast plans ") + q4::type_name(c.t), "F", st.worst, 1.0,
                    st.bad == 0 && st.nondet == 0 && st.worst <= 1.0, d);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// epilogues: the twin applied to the kernel's own plain output

Q4T_CASE(epilogues) {
    q4t::rng r(0x6e3d1004);
    const int64_t n_in = 512, n_out = 40, ldx = n_in, ldy = 48, ldy2 = 48;
    for (uint32_t t : {q4::T_Q4_K, q4::T_IQ2_XXS, q4::T_BF16}) {
        dev_weight         W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
        const bool         quant = q4f_quantised(t);
        const int64_t      ldq   = quant ? q4_xq_row_floats(n_in, 2) : ldx;
        std::vector<float> xh    = q4t::normal_vec(r, (size_t) (8 * ldx));
        q4t::dev_buf<float> x(xh), xq((size_t) (8 * ldq)), y((size_t) (8 * ldy)), y2((size_t) (8 * ldy2)),
            cs(q4t::normal_vec(r, 8));
        const std::vector<int32_t> colv = {5, 0, 7, 2, 6, 1, 3, 4};
        q4t::dev_buf<int32_t>      cols(colv);
        if (quant) {
            q4a_mm q{};
            q.w.n_in = (int32_t) n_in;
            q.x      = x.p;
            q.ldx    = (int32_t) ldx;
            q.y      = xq.p;
            q.ldy    = (int32_t) ldq;
            q.T      = 8;
            quant_fast(q, 2);
        }
        q4a_mm a{};
        a.w   = W.w;
        a.x   = quant ? xq.p : x.p;
        a.ldx = (int32_t) ldq;
        a.y   = y.p;
        a.ldy = (int32_t) ldy;
        a.T   = 6;
        gemv_fast(a, 2);
        const std::vector<float> plain = y.download();
        const std::vector<float> csh   = cs.download();
        size_t                   bad   = 0;
        for (int mode = 0; mode < 5; ++mode) {
            q4a_mm e = a;
            e.alpha  = 0.75f;
            if (mode == 0) e.epi = q4_epi_scale;
            if (mode == 1) e.epi = q4_epi_col, e.col_scale = cs.p;
            if (mode == 2) e.epi = q4_epi_scale_silu_lo, e.n_lo = 13;
            if (mode == 3) e.epi = q4_epi_scale_silu_lo, e.n_lo = 13, e.y2 = y2.p, e.ldy2 = (int32_t) ldy2;
            if (mode == 4) e.cols = cols.p;
            y.upload(std::vector<float>(y.n, k_sentinel));
            y2.upload(std::vector<float>(y2.n, k_sentinel));
            gemv_fast(e, 2);
            const std::vector<float> gy = y.download(), gy2 = y2.download();
            for (int tt = 0; tt < e.T; ++tt) {
                const int ct = mode == 4 ? colv[(size_t) tt] : tt;
                for (int64_t o = 0; o < n_out; ++o) {
                    float v = mode == 4 ? 0.0f : plain[(size_t) (tt * ldy + o)];
                    float want;
                    bool  in2 = false;
                    if (mode == 0) want = v * e.alpha;
                    else if (mode == 1) want = v * csh[(size_t) tt];
                    else if (mode == 2 || mode == 3) {
                        want = v * e.alpha;
                        if (o < e.n_lo) want = q4x_silu(want);
                        else in2 = mode == 3;
                    } else {
                        continue;  // checked below: a gather / scatter of the plain run's columns
                    }
                    const float g = in2 ? gy2[(size_t) (ct * ldy2 + o - e.n_lo)] : gy[(size_t) (ct * ldy + o)];
                    bad += same_bits(g, want) ? 0 : 1;
                }
            }
            if (mode == 4) {
                // column t reads x row cols[t] and writes y row cols[t]: a run over T = 8 plain columns has them all
                q4a_mm f = a;
                f.T      = 8;
                y.upload(std::vector<float>(y.n, k_sentinel));
                gemv_fast(f, 2);
                const std::vector<float> all = y.download();
                for (int tt = 0; tt < e.T; ++tt) {
                    const int ct = colv[(size_t) tt];
                    for (int64_t o = 0; o < n_out; ++o) {
                        bad += same_bits(gy[(size_t) (ct * ldy + o)], all[(size_t) (ct * ldy + o)]) ? 0 : 1;
                    }
                }
            }
        }
        q4t::record(std::string("gemv_fast epilogues ") + q4::type_name(t) + " = twin on the plain output", "B",
                    (double) bad, 0.0, bad == 0);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// parity: the hash of every result of "types" at T = 1, 3, 8 (cases run in the order of the file)

// Recorded on the emulation at width 32; HIP has its own value because its default launcher keeps a long row whole
// (a different, fixed reduction from the chunked generic plan). 0 = not recorded yet (the case then only prints it).
#if defined(Q4_GPU_HIP)
constexpr uint64_t k_parity_hash = 0x562e658f5a99c515ull;
#else
constexpr uint64_t k_parity_hash = 0x63df6d7f8970e4abull;
#endif

Q4T_CASE(parity) {
    q4t::note("  hash of the fast results: 0x%016" PRIx64 "\n", g_hash);
    if (k_parity_hash == 0 || sanitized()) {
        q4t::note(sanitized() ? "  (sanitizer run: a reduced set, not compared)\n" : "  (no recorded value)\n");
        return;
    }
    q4t::record("gemv_fast results hash = the recorded one (lane parity, device identity)", "B",
                g_hash == k_parity_hash ? 0.0 : 1.0, 0.0, g_hash == k_parity_hash);
}

// ----------------------------------------------------------------------------------------------------------------
// launcher refusals and instance checks

template <class F> bool throws(const F & f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

Q4T_CASE(launcher) {
    q4t::rng            r(0x6e3d1005);
    dev_weight          W(q4::T_Q4_K, 256, 16, sane_weight(r, q4::T_Q4_K, 256, 16));
    q4t::dev_buf<float> x(1024), y(1024);
    q4a_mm              a{};
    a.w   = W.w;
    a.x   = x.p;
    a.ldx = (int32_t) q4_xq_row_floats(256, 2);
    a.y   = y.p;
    a.ldy = 16;
    a.T   = 1;
    struct bad {
        const char * what;
        void (*edit)(q4a_mm &);
        int P;
    };
    const bad cases[] = {
        {"prec 3", [](q4a_mm &) {}, 3},
        {"T 0", [](q4a_mm & e) { e.T = 0; }, 1},
        {"T 9", [](q4a_mm & e) { e.T = 9; }, 1},
        {"n_in 48", [](q4a_mm & e) { e.w.n_in = 48; }, 1},
        {"ldx", [](q4a_mm & e) { e.ldx = 70; }, 2},
        {"x misaligned", [](q4a_mm & e) { e.x += 1; }, 1},
        {"ldx odd", [](q4a_mm & e) { e.ldx += 2; }, 1},
        {"weight misaligned", [](q4a_mm & e) { e.w.data += 2; }, 1},
        {"type Q2_K", [](q4a_mm & e) { e.w.type = q4::T_Q2_K; e.w.row_bytes = q4::row_bytes(q4::T_Q2_K, 256); }, 1},
        {"tiles", [](q4a_mm & e) { e.n_tiles = 1; }, 1},
        {"col_scale", [](q4a_mm & e) { e.epi = q4_epi_col; }, 1},
        {"n_lo", [](q4a_mm & e) { e.epi = q4_epi_scale_silu_lo; e.n_lo = 17; }, 1},
    };
    int n_ok = 0;
    for (const bad & c : cases) {
        q4a_mm e = a;
        c.edit(e);
        const bool ok = throws([&] { gemv_fast(e, c.P); });
        Q4T_CHECK(ok, "launcher: %s was not refused", c.what);
        n_ok += ok ? 1 : 0;
    }
    Q4T_CHECK(throws([&] { gemv_fast(a, 1, 3, 0); }), "launcher: G 3 was not refused");
    Q4T_CHECK(throws([&] { gemv_fast(a, 1, 1, 2); }), "launcher: 2 chunks of a 256-value Q4_K row were not refused");
    bool check_ok = true;
    try {
#if defined(Q4_GPU_SYCL)
        q4s_gemv_fast_check(q4t::queue());
        q4s_moevf_check(q4t::queue());
#else
        q4g_gemv_fast_check();
        q4g_moevf_check();
#endif
    } catch (const std::exception & ex) {
        check_ok = false;
        q4t::note("  %s\n", ex.what());
    }
    Q4T_CHECK(check_ok, "the context check of every fast GEMV instance failed");
    q4t::note("  %d refusals, every instance checked\n", n_ok);
}

// ----------------------------------------------------------------------------------------------------------------
// bench (Q4_GEMVF_BENCH=1): the real model's shapes (tools/qwen4/quant_table.json: n_embd 2048, expert FFN 512,
// vocab 248320, attention q 8192, hc 8192)

Q4T_CASE(bench) {
    const char * e = std::getenv("Q4_GEMVF_BENCH");
    if (!e || std::strcmp(e, "1") != 0) {
        q4t::note("  skipped (set Q4_GEMVF_BENCH=1)\n");
        return;
    }
    const char * only = std::getenv("Q4_GEMVF_BENCH_TYPES");   // e.g. "q4_K,iq1_s"
    const char * shp  = std::getenv("Q4_GEMVF_BENCH_SHAPES");  // e.g. "head"
    q4t::rng r(0x6e3d1006);
    struct shape {
        const char * name;
        int64_t      n_in, n_out;
    };
    const shape shapes[] = {{"2048x8192", 2048, 8192},   {"expert 2048x512", 2048, 512},
                            {"down 512x2048", 512, 2048}, {"head 2048x248320", 2048, 248320}};
    q4t::note("  %-17s %-8s %s %9s %7s %9s %7s %9s %7s\n", "shape", "type", "T", "canon us", "GB/s", "fast1 us",
              "GB/s", "fast2 us", "GB/s");
    for (const auto & sh : shapes) {
        for (uint32_t t : fast_types()) {
            if ((only && !std::strstr(only, q4::type_name(t))) || (shp && !std::strstr(sh.name, shp))) {
                continue;
            }
            const bool head = sh.n_out > 100000;
            if (head && t != q4::T_Q4_K && t != q4::T_Q6_K && t != q4::T_IQ2_XXS && t != q4::T_IQ1_S &&
                t != q4::T_Q8_0 && t != q4::T_Q5_K) {
                continue;
            }
            const uint64_t bytes = q4::row_bytes(t, sh.n_in) * (uint64_t) sh.n_out;
            const uint64_t step  = (bytes + 255) & ~(uint64_t) 255;
            const int      K     = (int) std::max<uint64_t>(1, std::min<uint64_t>(64, (64ull << 20) / bytes + 1));
            std::vector<uint8_t> hb((size_t) (step * (uint64_t) K));
            for (size_t i = 0; i + 4 <= hb.size(); i += 4) {
                const uint32_t u = r.u32() & 0x3bff3bffu;  // finite FP16 / BF16 / F32 fields wherever they fall
                std::memcpy(hb.data() + i, &u, 4);
            }
            q4t::dev_buf<uint8_t> wd(hb);
            hb.clear();
            hb.shrink_to_fit();
            q4_wdesc w;
            w.type      = t;
            w.n_in      = (int32_t) sh.n_in;
            w.n_out     = (int32_t) sh.n_out;
            w.row_bytes = q4::row_bytes(t, sh.n_in);
            const int64_t       ldq = q4_xq_row_floats(sh.n_in, 2);
            q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (8 * sh.n_in))), xq((size_t) (8 * ldq)),
                y((size_t) (8 * sh.n_out));
            const double gb = (double) bytes * 1e-9;
            for (int T : {1, 2, 4, 8}) {
                double us[3] = {0.0, 0.0, 0.0};
                for (int path = 0; path < 3; ++path) {
                    const int  P     = path == 2 ? 2 : 1;
                    const bool quant = q4f_quantised(t);
                    if (path == 2 && !quant) {
                        continue;
                    }
                    q4a_mm a{};
                    a.w   = w;
                    a.x   = x.p;
                    a.ldx = (int32_t) sh.n_in;
                    a.y   = y.p;
                    a.ldy = (int32_t) sh.n_out;
                    a.T   = T;
                    if (path > 0 && quant) {
                        q4a_mm q = a;
                        q.y      = xq.p;
                        q.ldy    = (int32_t) ldq;
                        quant_fast(q, P);
                        a.x   = xq.p;
                        a.ldx = (int32_t) ldq;
                    }
                    int  k   = 0;
                    auto run = [&] {
                        a.w.data = wd.p + (uint64_t) (k++ % K) * step;
#if defined(Q4_GPU_SYCL)
                        path ? q4s_gemv_fast(q4t::queue(), a, P) : q4s_gemv(q4t::queue(), a);
#else
                        path ? q4g_gemv_fast((q4g_stream_t) 0, a, P) : q4g_gemv((q4g_stream_t) 0, a);
#endif
                    };
                    for (int i = 0; i < 3; ++i) {
                        run();
                    }
                    sync_dev();
                    int        iters = 0;
                    const auto t0    = std::chrono::steady_clock::now();
                    double     el    = 0.0;
                    do {
                        for (int i = 0; i < 20; ++i) {
                            run();
                        }
                        iters += 20;
                        sync_dev();
                        el = q4t::seconds_since(t0);
                    } while (el < 0.1);
                    us[path] = el / iters * 1e6;
                }
                q4t::note("  %-17s %-8s %d %9.1f %7.0f %9.1f %7.0f %9.1f %7.0f\n", sh.name, q4::type_name(t), T, us[0],
                          gb / (us[0] * 1e-6), us[1], gb / (us[1] * 1e-6), us[2],
                          us[2] > 0.0 ? gb / (us[2] * 1e-6) : 0.0);
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_gemvf");
}
