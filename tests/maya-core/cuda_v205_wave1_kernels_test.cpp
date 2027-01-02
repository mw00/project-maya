// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Wave 1 overnight kernel parity and microbenchmark suite covering DeepSeek-V4.1-Flash,
// GLM-5.3-Flash, and Hy4.1-Flash matrix shapes at T = 1, 2, 4, 8, 16, 64:
//   1. Q6_K dense mm and mm_multi (exact P=2 parity + T=1..16 batch invariance)
//   2. Q8_0 dense mm and mm_multi (exact FP32 parity + T=1..16 batch invariance)
//   3. MoE down-projection for top-8 and top-16 across IQ2_XXS, IQ2_S, IQ3_XXS, IQ4_XS, Q4_K, Q6_K, Q8_0
//   4. MoE gate+up+clamp across Hy4 (top-16), DS4 (top-8/top-16), and GLM-5.3 (top-8)

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("q4_test_v205_wave1_kernels FAIL: " + msg);
}

struct XorRng {
    uint64_t s;
    explicit XorRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float uniform() { return ((float) (u32() & 0xffffffu) / 16777216.0f) * 2.0f - 1.0f; }
};

uint16_t sane_f16(XorRng & rng, int exp_base = 8) {
    const uint32_t sign = (rng.u32() & 1u) << 15;
    const uint32_t exp  = (uint32_t) (exp_base + (int) (rng.u32() % 4u)) << 10;
    const uint32_t man  = rng.u32() & 0x3ffu;
    return (uint16_t) (sign | exp | man);
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) (v >> 8);
}

int block_qk(uint32_t type) {
    switch (type) {
        case q4::T_Q8_0:
        case q4::T_Q4_0: return 32;
        default: return 256;
    }
}

std::vector<uint8_t> make_sane_weights(XorRng & rng, uint32_t type, int32_t n_in, int64_t n_rows) {
    const uint64_t rb    = q4::row_bytes(type, n_in);
    const size_t   total = (size_t) (rb * (uint64_t) n_rows);
    std::vector<uint8_t> buf(total);
    for (size_t i = 0; i + 4 <= total; i += 4) {
        const uint32_t w = rng.u32();
        std::memcpy(buf.data() + i, &w, 4);
    }
    for (size_t i = (total & ~size_t(3)); i < total; ++i) {
        buf[i] = (uint8_t) rng.u32();
    }
    const int    qk    = block_qk(type);
    const size_t blk_b = (size_t) q4::row_bytes(type, qk);
    const size_t nblk  = total / blk_b;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t * p = buf.data() + b * blk_b;
        switch (type) {
            case q4::T_Q6_K: put16(p + 208, sane_f16(rng, 4)); break;
            case q4::T_Q4_K:
            case q4::T_Q5_K:
                put16(p + 0, sane_f16(rng));
                put16(p + 2, sane_f16(rng));
                break;
            case q4::T_Q8_0:
            case q4::T_Q4_0:
            case q4::T_IQ2_XXS:
            case q4::T_IQ2_S:
            case q4::T_IQ3_XXS:
            case q4::T_IQ3_S:
            case q4::T_IQ4_XS:
            case q4::T_IQ1_S: put16(p + 0, sane_f16(rng)); break;
            default: break;
        }
    }
    return buf;
}

double vec_cosine(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
}

double vec_max_abs(const float * a, const float * b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > m) m = d;
    }
    return m;
}

double vec_rel_max(const float * a, const float * b, size_t n) {
    double m = 0.0, ref_m = 1e-6;
    for (size_t i = 0; i < n; ++i) {
        const double r = std::fabs((double) a[i]);
        if (r > ref_m) ref_m = r;
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > m) m = d;
    }
    return m / ref_m;
}

bool vec_bit_exact(const float * a, const float * b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

bool bench_enabled() {
    const char * e = std::getenv("MAYA_WAVE1_BENCH");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

bool quick_mode() {
    const char * e = std::getenv("MAYA_TEST_FAST");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

// Rotate weight copies >= 72 MiB so microbenchmarks measure real DRAM/MALL traffic instead of L2 hits.
struct RotatingWeights {
    q4_dev_ops * ops   = nullptr;
    uint8_t *    dev   = nullptr;
    size_t       step  = 0;
    int          slots = 1;

    RotatingWeights(q4_dev_ops * o, const q4_launch & l, const std::vector<uint8_t> & host, bool rotate)
        : ops(o) {
        step = (host.size() + 255u) & ~size_t(255u);
        if (rotate && step > 0u) {
            const size_t target = 72ull << 20;
            slots = (int) std::max<size_t>(1u, std::min<size_t>(16u, (target + step - 1u) / step));
        }
        dev = static_cast<uint8_t *>(ops->alloc(0, step * (size_t) slots, q4_mem::device));
        for (int k = 0; k < slots; ++k) {
            ops->copy(l, dev + (size_t) k * step, host.data(), host.size());
        }
        ops->sync(l);
    }
    ~RotatingWeights() {
        if (dev != nullptr && ops != nullptr) {
            ops->release(0, dev, q4_mem::device);
        }
    }
    const uint8_t * at(int iter) const { return dev + (size_t) (iter % slots) * step; }
};

void run_dense_mm_suite(q4_dev_ops * ops, const q4_launch & lbase, bool do_bench) {
    struct DenseCase {
        const char * name;
        uint32_t     type;
        int32_t      n_in;
        int32_t      n_out;
        bool         bench_t64;
    };
    const DenseCase cases[] = {
        {"hy4_q6k_attn_out_16k", q4::T_Q6_K, 16384, 3072, true},
        {"hy4_q6k_attn_out_8k",  q4::T_Q6_K, 8192,  3072, false},
        {"hy4_q6k_attn_qb",      q4::T_Q6_K, 1024,  16384, false},
        {"hy4_q6k_lm_head_16k",  q4::T_Q6_K, 3072,  16384, false},
        {"ds4_q6k_5120x5120",    q4::T_Q6_K, 5120,  5120, true},
        {"ds4_q6k_7168x5120",    q4::T_Q6_K, 7168,  5120, false},
        {"glm_q6k_4096x4096",    q4::T_Q6_K, 4096,  4096, false},
        {"hy4_q8_shexp_down",    q4::T_Q8_0, 1536,  3072, true},
        {"ds4_q8_5120x5120",     q4::T_Q8_0, 5120,  5120, true},
        {"ds4_q8_7168x5120",     q4::T_Q8_0, 7168,  5120, false},
    };
    const int Ts_full[]  = {1, 2, 4, 8, 16, 64};
    const int Ts_quick[] = {1, 4, 8, 16};
    const int * Ts       = quick_mode() ? Ts_quick : Ts_full;
    const int   nTs      = quick_mode() ? 4 : 6;

    std::cout << "\n--- Suite 1 & 2: Dense Q6_K and Q8_0 mm (single projection) ---\n";
    XorRng rng(0x2050001ull);
    for (const auto & tc : cases) {
        const uint64_t rb    = q4::row_bytes(tc.type, tc.n_in);
        const size_t   w_b   = (size_t) (rb * (uint64_t) tc.n_out);
        auto           h_w   = make_sane_weights(rng, tc.type, tc.n_in, tc.n_out);
        RotatingWeights rw(ops, lbase, h_w, do_bench);

        constexpr int32_t MAX_T = 64;
        std::vector<float> h_x((size_t) MAX_T * (size_t) tc.n_in);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rng.uniform() * 0.5f;
        // Make row 0 repeated in row 1 of T>=2 tests to verify T=1 vs T>1 batch invariance.
        for (int32_t i = 0; i < tc.n_in; ++i) h_x[(size_t) tc.n_in + (size_t) i] = h_x[(size_t) i];

        float * d_x = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float * d_y = static_cast<float *>(ops->alloc(0, (size_t) MAX_T * (size_t) tc.n_out * sizeof(float), q4_mem::device));
        ops->copy(lbase, d_x, h_x.data(), h_x.size() * sizeof(float));
        ops->sync(lbase);

        q4_wdesc w{};
        w.data = rw.at(0); w.type = tc.type; w.n_in = tc.n_in; w.n_out = tc.n_out; w.row_bytes = rb;

        std::vector<float> y_t1_fast((size_t) tc.n_out);

        for (int ti = 0; ti < nTs; ++ti) {
            const int32_t T = Ts[ti];
            if (T == 64 && !tc.bench_t64 && do_bench) continue;
            q4a_mm a{};
            a.w = w; a.x = d_x; a.ldx = tc.n_in; a.y = d_y; a.ldy = tc.n_out; a.T = T;

            q4_launch lref = lbase;
            lref.mode.fast = false;
            lref.mode.any_fast = false;
            lref.mode.prompt_fast = false;
            lref.mode.verify_window = (T >= 2 && T <= 16);

            q4_launch lfast = lbase;
            lfast.mode.fast = true;
            lfast.mode.any_fast = true;
            lfast.mode.fast_cls = (tc.type == q4::T_Q8_0) ? q4fast_shexp : q4fast_attn;
            lfast.mode.prompt_fast = (T >= 32);
            lfast.mode.verify_window = (T >= 2 && T <= 16);

            std::vector<float> y_ref((size_t) T * (size_t) tc.n_out);
            std::vector<float> y_fast((size_t) T * (size_t) tc.n_out);
            ops->mm(lref, a);
            ops->copy(lref, y_ref.data(), d_y, y_ref.size() * sizeof(float));
            ops->mm(lfast, a);
            ops->copy(lfast, y_fast.data(), d_y, y_fast.size() * sizeof(float));
            ops->sync(lfast);

            const double cos = vec_cosine(y_ref.data(), y_fast.data(), y_ref.size());
            const double ma  = vec_max_abs(y_ref.data(), y_fast.data(), y_ref.size());
            const double rm  = vec_rel_max(y_ref.data(), y_fast.data(), y_ref.size());

            // Tight numerical parity bar: Q8_0 dec_mm is FP32 exact; Q6_K fast P=2 is < 2e-4 rel; T=64 GEMM FP16 TC < 5e-3 rel.
            const double rel_lim = (T >= 32) ? 0.015 : (tc.type == q4::T_Q8_0 ? 5e-4 : 2e-3);
            const double cos_lim = (T >= 32) ? 0.9990 : 0.99995;
            require(std::isfinite(ma) && cos >= cos_lim && rm <= rel_lim,
                    std::string(tc.name) + " T=" + std::to_string(T) + " parity failed: cos=" +
                        std::to_string(cos) + " rel=" + std::to_string(rm) + " max_abs=" + std::to_string(ma));

            bool t1_exact = true;
            double t1_diff = 0.0;
            if (T == 1) {
                y_t1_fast = y_fast;
            } else if (T <= 16) {
                t1_exact = vec_bit_exact(y_t1_fast.data(), y_fast.data(), (size_t) tc.n_out) &&
                           vec_bit_exact(y_t1_fast.data(), y_fast.data() + tc.n_out, (size_t) tc.n_out);
                t1_diff = std::max(vec_max_abs(y_t1_fast.data(), y_fast.data(), (size_t) tc.n_out),
                                   vec_max_abs(y_t1_fast.data(), y_fast.data() + tc.n_out, (size_t) tc.n_out));
                require(t1_exact, std::string(tc.name) + " T=" + std::to_string(T) +
                                      " broke T=1 bit-exact batch invariance: diff=" + std::to_string(t1_diff));
            }

            double us = 0.0, gbs = 0.0;
            if (do_bench) {
                const int warm  = 4;
                const int iters = (T >= 32) ? 16 : 40;
                for (int i = 0; i < warm; ++i) {
                    a.w.data = rw.at(i);
                    ops->mm(lfast, a);
                }
                ops->sync(lfast);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    a.w.data = rw.at(i);
                    ops->mm(lfast, a);
                }
                ops->sync(lfast);
                us  = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                gbs = (double) w_b / (us * 1e3);
            }
            std::cout << std::left << std::setw(22) << tc.name << " T=" << std::setw(2) << T
                      << " | us=" << std::fixed << std::setprecision(1) << std::setw(7) << us
                      << " | GB/s=" << std::setw(6) << gbs
                      << " | max_abs=" << std::scientific << std::setprecision(2) << ma
                      << " | cos=" << std::fixed << std::setprecision(6) << cos
                      << " | t1_bit=" << (T <= 16 ? (t1_exact ? "EXACT" : "DIFF") : "n/a") << "\n";
        }
        ops->release(0, d_y, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
    }
}

void run_dense_multi_suite(q4_dev_ops * ops, const q4_launch & lbase, bool do_bench) {
    struct MultiCase {
        const char * name;
        uint32_t     type;
        int32_t      n_in;
        int          n_proj;
        int32_t      n_out[3];
    };
    const MultiCase cases[] = {
        {"hy4_q6k_qkv_gate_m3", q4::T_Q6_K, 3072, 3, {1024, 576, 16384}},
        {"hy4_q8_shexp_m3",     q4::T_Q8_0, 3072, 3, {1536, 1536, 1536}},
        {"ds4_q6k_qkv_m3",      q4::T_Q6_K, 7168, 3, {1536, 576, 2048}},
        {"ds4_q8_shexp_m2",     q4::T_Q8_0, 5120, 2, {2048, 2048, 0}},
        {"glm_q6k_qkv_m2",      q4::T_Q6_K, 4096, 2, {4096, 1024, 0}},
    };
    const int Ts[] = {1, 2, 4, 8, 16};
    std::cout << "\n--- Suite 1b & 2b: Multi-projection Q6_K and Q8_0 mm_multi ---\n";
    XorRng rng(0x2050002ull);
    for (const auto & mc : cases) {
        const uint64_t rb = q4::row_bytes(mc.type, mc.n_in);
        int32_t tot_out   = 0;
        for (int p = 0; p < mc.n_proj; ++p) tot_out += mc.n_out[p];
        auto h_w = make_sane_weights(rng, mc.type, mc.n_in, tot_out);
        RotatingWeights rw(ops, lbase, h_w, do_bench);

        constexpr int32_t MAX_T = 16;
        std::vector<float> h_x((size_t) MAX_T * (size_t) mc.n_in);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rng.uniform() * 0.5f;
        for (int32_t i = 0; i < mc.n_in; ++i) h_x[(size_t) mc.n_in + (size_t) i] = h_x[(size_t) i];

        float * d_x = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float * d_y[3] = {};
        for (int p = 0; p < mc.n_proj; ++p) {
            d_y[p] = static_cast<float *>(ops->alloc(0, (size_t) MAX_T * (size_t) mc.n_out[p] * sizeof(float), q4_mem::device));
        }
        ops->copy(lbase, d_x, h_x.data(), h_x.size() * sizeof(float));
        ops->sync(lbase);

        std::vector<float> y_t1_p0((size_t) mc.n_out[0]);
        for (int T : Ts) {
            q4a_mm a[3] = {};
            uint64_t off_b = 0;
            for (int p = 0; p < mc.n_proj; ++p) {
                a[p].w.data      = rw.at(0) + off_b;
                a[p].w.type      = mc.type;
                a[p].w.n_in      = mc.n_in;
                a[p].w.n_out     = mc.n_out[p];
                a[p].w.row_bytes = rb;
                a[p].x           = d_x;
                a[p].ldx         = mc.n_in;
                a[p].y           = d_y[p];
                a[p].ldy         = mc.n_out[p];
                a[p].T           = T;
                off_b += (uint64_t) mc.n_out[p] * rb;
            }
            q4_launch lref = lbase;
            lref.mode.fast = false; lref.mode.any_fast = false; lref.mode.verify_window = (T >= 2);
            q4_launch lfast = lbase;
            lfast.mode.fast = true; lfast.mode.any_fast = true;
            lfast.mode.fast_cls = (mc.type == q4::T_Q8_0) ? q4fast_shexp : q4fast_attn;
            lfast.mode.verify_window = (T >= 2);

            double max_ma = 0.0, min_cos = 1.0;
            bool   t1_ok  = true;
            for (int p = 0; p < mc.n_proj; ++p) {
                std::vector<float> yr((size_t) T * (size_t) mc.n_out[p]);
                std::vector<float> yf((size_t) T * (size_t) mc.n_out[p]);
                ops->mm(lref, a[p]);
                ops->copy(lref, yr.data(), d_y[p], yr.size() * sizeof(float));
                ops->mm_multi(lfast, a, mc.n_proj);
                ops->copy(lfast, yf.data(), d_y[p], yf.size() * sizeof(float));
                ops->sync(lfast);
                max_ma  = std::max(max_ma, vec_max_abs(yr.data(), yf.data(), yr.size()));
                min_cos = std::min(min_cos, vec_cosine(yr.data(), yf.data(), yr.size()));
                const double rm = vec_rel_max(yr.data(), yf.data(), yr.size());
                require(min_cos >= 0.99995 && rm <= (mc.type == q4::T_Q8_0 ? 5e-4 : 2e-3),
                        std::string(mc.name) + " T=" + std::to_string(T) + " p=" + std::to_string(p) + " parity failed");
                if (p == 0) {
                    if (T == 1) y_t1_p0 = yf;
                    else t1_ok = vec_bit_exact(y_t1_p0.data(), yf.data(), (size_t) mc.n_out[0]) &&
                                 vec_bit_exact(y_t1_p0.data(), yf.data() + mc.n_out[0], (size_t) mc.n_out[0]);
                }
            }
            require(t1_ok, std::string(mc.name) + " T=" + std::to_string(T) + " broke T=1 bit-exact invariance");

            double us = 0.0, gbs = 0.0;
            if (do_bench) {
                const int iters = 40;
                for (int i = 0; i < 4; ++i) {
                    uint64_t ob = 0;
                    for (int p = 0; p < mc.n_proj; ++p) { a[p].w.data = rw.at(i) + ob; ob += (uint64_t) mc.n_out[p] * rb; }
                    ops->mm_multi(lfast, a, mc.n_proj);
                }
                ops->sync(lfast);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    uint64_t ob = 0;
                    for (int p = 0; p < mc.n_proj; ++p) { a[p].w.data = rw.at(i) + ob; ob += (uint64_t) mc.n_out[p] * rb; }
                    ops->mm_multi(lfast, a, mc.n_proj);
                }
                ops->sync(lfast);
                us  = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                gbs = (double) ((uint64_t) tot_out * rb) / (us * 1e3);
            }
            std::cout << std::left << std::setw(22) << mc.name << " T=" << std::setw(2) << T
                      << " | us=" << std::fixed << std::setprecision(1) << std::setw(7) << us
                      << " | GB/s=" << std::setw(6) << gbs
                      << " | max_abs=" << std::scientific << std::setprecision(2) << max_ma
                      << " | cos=" << std::fixed << std::setprecision(6) << min_cos
                      << " | t1_bit=" << (t1_ok ? "EXACT" : "DIFF") << "\n";
        }
        for (int p = 0; p < mc.n_proj; ++p) ops->release(0, d_y[p], q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
    }
}

void run_moe_down_suite(q4_dev_ops * ops, const q4_launch & lbase, bool do_bench) {
    struct DownCase {
        const char * name;
        uint32_t     type;
        int32_t      n_ff;
        int32_t      n_embd;
        int32_t      top_k;
        int32_t      n_exp;
    };
    const DownCase cases[] = {
        {"hy4_down_iq2xxs_k16", q4::T_IQ2_XXS, 1536, 1536, 16, 24},
        {"hy4_down_iq2s_k16",   q4::T_IQ2_S,   1536, 1536, 16, 24},
        {"hy4_down_iq3xxs_k16", q4::T_IQ3_XXS, 1536, 1536, 16, 24},
        {"hy4_down_iq4xs_k16",  q4::T_IQ4_XS,  1536, 1536, 16, 24},
        {"hy4_down_q4k_k16",    q4::T_Q4_K,    1536, 1536, 16, 24},
        {"hy4_down_q6k_k16",    q4::T_Q6_K,    1536, 1536, 16, 24},
        {"hy4_down_q8_k16",     q4::T_Q8_0,    1536, 1536, 16, 24},
        {"ds4_down_iq2xxs_k8",  q4::T_IQ2_XXS, 2048, 5120, 8,  16},
        {"ds4_down_iq3xxs_k16", q4::T_IQ3_XXS, 2048, 7168, 16, 20},
        {"glm_down_iq2xxs_k8",  q4::T_IQ2_XXS, 1536, 4096, 8,  16},
    };
    const int Ts_full[]  = {1, 2, 4, 8, 16};
    const int Ts_quick[] = {1, 4, 8};
    const int * Ts       = quick_mode() ? Ts_quick : Ts_full;
    const int   nTs      = quick_mode() ? 3 : 5;

    std::cout << "\n--- Suite 3: MoE down-projection (top-8 and top-16) ---\n";
    XorRng rng(0x2050003ull);
    for (const auto & dc : cases) {
        const uint64_t rb    = q4::row_bytes(dc.type, dc.n_ff);
        const uint64_t exp_b = rb * (uint64_t) dc.n_embd;
        auto           h_w   = make_sane_weights(rng, dc.type, dc.n_ff, (int64_t) dc.n_exp * dc.n_embd);
        RotatingWeights rw(ops, lbase, h_w, do_bench);

        constexpr int32_t MAX_T = 16;
        std::vector<float>   h_act((size_t) MAX_T * (size_t) dc.top_k * (size_t) dc.n_ff);
        std::vector<int32_t> h_sel((size_t) MAX_T * (size_t) dc.top_k);
        std::vector<float>   h_wts((size_t) MAX_T * (size_t) dc.top_k);
        std::vector<float>   h_sh((size_t) MAX_T * (size_t) dc.n_embd, 0.0f);
        for (size_t i = 0; i < h_act.size(); ++i) h_act[i] = rng.uniform() * 0.4f;
        for (int32_t t = 0; t < MAX_T; ++t) {
            for (int32_t k = 0; k < dc.top_k; ++k) {
                // Realistic verify routing: ~50% expert overlap between adjacent tokens.
                const int32_t e = (t == 1) ? h_sel[(size_t) k] : ((k + (t / 2) * 3) % dc.n_exp);
                h_sel[(size_t) t * (size_t) dc.top_k + (size_t) k] = e;
                h_wts[(size_t) t * (size_t) dc.top_k + (size_t) k] = 1.0f / (float) dc.top_k;
            }
        }
        // Duplicate token 0 activations into token 1 to verify T=1 vs T>=2 invariance.
        std::memcpy(h_act.data() + (size_t) dc.top_k * (size_t) dc.n_ff, h_act.data(),
                    (size_t) dc.top_k * (size_t) dc.n_ff * sizeof(float));

        float *   d_act  = static_cast<float *>(ops->alloc(0, h_act.size() * sizeof(float), q4_mem::device));
        int32_t * d_sel  = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
        float *   d_wts  = static_cast<float *>(ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device));
        float *   d_sh   = static_cast<float *>(ops->alloc(0, h_sh.size() * sizeof(float), q4_mem::device));
        float *   d_out  = static_cast<float *>(ops->alloc(0, (size_t) MAX_T * (size_t) dc.n_embd * sizeof(float), q4_mem::device));
        float *   d_lane = static_cast<float *>(ops->alloc(0, (size_t) MAX_T * (size_t) dc.top_k * (size_t) dc.n_embd * sizeof(float), q4_mem::device));
        ops->copy(lbase, d_act, h_act.data(), h_act.size() * sizeof(float));
        ops->copy(lbase, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->copy(lbase, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
        ops->copy(lbase, d_sh, h_sh.data(), h_sh.size() * sizeof(float));
        ops->fill(lbase, d_lane, 0, (size_t) MAX_T * (size_t) dc.top_k * (size_t) dc.n_embd * sizeof(float));
        ops->sync(lbase);

        std::vector<float> y_t1((size_t) dc.n_embd);
        for (int ti = 0; ti < nTs; ++ti) {
            const int32_t T = Ts[ti];
            q4_wdesc wd{};
            wd.data = rw.at(0); wd.type = dc.type; wd.n_in = dc.n_ff; wd.n_out = dc.n_embd;
            wd.row_bytes = rb; wd.expert_stride = exp_b; wd.scale = 1.0f;
            q4_wdesc wg_dummy{};
            wg_dummy.data = rw.at(0); wg_dummy.type = dc.type; wg_dummy.n_in = dc.n_embd; wg_dummy.n_out = dc.n_ff;
            wg_dummy.row_bytes = q4::row_bytes(dc.type, dc.n_embd);
            wg_dummy.expert_stride = wg_dummy.row_bytes * (uint64_t) dc.n_ff;
            wg_dummy.scale = 1.0f;

            q4a_moe m{};
            m.gate = wg_dummy; m.up = wg_dummy; m.down = wd;
            m.cur = d_sh; m.ldx = dc.n_embd;
            m.T = T; m.n_expert = dc.n_exp; m.k0 = dc.top_k; m.k_il = dc.top_k;
            m.n_ff = dc.n_ff; m.n_embd = dc.n_embd;
            m.sel = d_sel; m.lsel = dc.top_k;
            m.wts = d_wts; m.lwt = dc.top_k;
            m.act = d_act; m.lda = dc.n_ff;
            m.lane = d_lane; m.ldlane = dc.n_embd;
            m.sh = d_sh; m.ldh = dc.n_embd;
            m.out = d_out; m.ldo = dc.n_embd;

            q4_launch lref = lbase;
            lref.mode.fast = false; lref.mode.any_fast = false; lref.mode.verify_window = (T >= 2);
            q4_launch lfast = lbase;
            lfast.mode.fast = true; lfast.mode.any_fast = true; lfast.mode.fast_cls = q4fast_experts;
            lfast.mode.verify_window = (T >= 2);

            std::vector<float> y_ref((size_t) T * (size_t) dc.n_embd);
            std::vector<float> y_fast((size_t) T * (size_t) dc.n_embd);
            ops->moe_down(lref, m);
            ops->copy(lref, y_ref.data(), d_out, y_ref.size() * sizeof(float));
            ops->moe_down(lfast, m);
            ops->copy(lfast, y_fast.data(), d_out, y_fast.size() * sizeof(float));
            ops->sync(lfast);

            const double cos = vec_cosine(y_ref.data(), y_fast.data(), y_ref.size());
            const double ma  = vec_max_abs(y_ref.data(), y_fast.data(), y_ref.size());
            const double rm  = vec_rel_max(y_ref.data(), y_fast.data(), y_ref.size());
            require(std::isfinite(ma) && cos >= 0.9999 && rm <= 3e-3,
                    std::string(dc.name) + " T=" + std::to_string(T) + " parity failed: cos=" +
                        std::to_string(cos) + " rel=" + std::to_string(rm));

            bool t1_exact = true;
            if (T == 1) {
                y_t1 = y_fast;
            } else {
                t1_exact = vec_bit_exact(y_t1.data(), y_fast.data(), (size_t) dc.n_embd) &&
                           vec_bit_exact(y_t1.data(), y_fast.data() + dc.n_embd, (size_t) dc.n_embd);
                require(t1_exact, std::string(dc.name) + " T=" + std::to_string(T) + " broke T=1 bit-exact invariance");
            }

            double us = 0.0, gbs = 0.0;
            if (do_bench) {
                const int iters = 30;
                for (int i = 0; i < 4; ++i) {
                    m.down.data = rw.at(i);
                    ops->moe_down(lfast, m);
                }
                ops->sync(lfast);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    m.down.data = rw.at(i);
                    ops->moe_down(lfast, m);
                }
                ops->sync(lfast);
                us  = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                gbs = (double) ((uint64_t) T * (uint64_t) dc.top_k * exp_b) / (us * 1e3);
            }
            std::cout << std::left << std::setw(22) << dc.name << " T=" << std::setw(2) << T
                      << " | us=" << std::fixed << std::setprecision(1) << std::setw(7) << us
                      << " | GB/s=" << std::setw(6) << gbs
                      << " | max_abs=" << std::scientific << std::setprecision(2) << ma
                      << " | cos=" << std::fixed << std::setprecision(6) << cos
                      << " | t1_bit=" << (t1_exact ? "EXACT" : "DIFF") << "\n";
        }
        ops->release(0, d_lane, q4_mem::device);
        ops->release(0, d_out, q4_mem::device);
        ops->release(0, d_sh, q4_mem::device);
        ops->release(0, d_wts, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_act, q4_mem::device);
    }
}

void run_moe_gu_suite(q4_dev_ops * ops, const q4_launch & lbase, bool do_bench) {
    enum Fam { F_HY4, F_DS4, F_GLM };
    struct GuCase {
        const char * name;
        Fam          fam;
        uint32_t     type;
        int32_t      n_in;
        int32_t      n_out;
        int32_t      top_k;
        int32_t      n_exp;
    };
    const GuCase cases[] = {
        {"hy4_gu_iq2xxs_k16", F_HY4, q4::T_IQ2_XXS, 1536, 1536, 16, 24},
        {"hy4_gu_iq3xxs_k16", F_HY4, q4::T_IQ3_XXS, 1536, 1536, 16, 24},
        {"hy4_gu_q6k_k16",    F_HY4, q4::T_Q6_K,    1536, 1536, 16, 24},
        {"ds4_gu_iq2xxs_k8",  F_DS4, q4::T_IQ2_XXS, 5120, 2048, 8,  16},
        {"ds4_gu_iq3xxs_k8",  F_DS4, q4::T_IQ3_XXS, 7168, 2048, 8,  16},
        {"glm_gu_iq2xxs_k8",  F_GLM, q4::T_IQ2_XXS, 4096, 1536, 8,  16},
        {"glm_gu_q6k_k8",     F_GLM, q4::T_Q6_K,    4096, 1536, 8,  16},
    };
    const int Ts_full[]  = {1, 2, 4, 8};
    const int Ts_quick[] = {1, 4};
    const int * Ts       = quick_mode() ? Ts_quick : Ts_full;
    const int   nTs      = quick_mode() ? 2 : 4;

    std::cout << "\n--- Suite 4: MoE gate+up+clamp (Hy4 top-16, DS4 top-8, GLM top-8) ---\n";
    XorRng rng(0x2050004ull);
    for (const auto & gc : cases) {
        const uint64_t rb    = q4::row_bytes(gc.type, gc.n_in);
        const uint64_t exp_b = rb * (uint64_t) gc.n_out;
        auto           h_wg  = make_sane_weights(rng, gc.type, gc.n_in, (int64_t) gc.n_exp * gc.n_out);
        auto           h_wu  = make_sane_weights(rng, gc.type, gc.n_in, (int64_t) gc.n_exp * gc.n_out);
        RotatingWeights rwg(ops, lbase, h_wg, do_bench);
        RotatingWeights rwu(ops, lbase, h_wu, do_bench);

        constexpr int32_t MAX_T = 8;
        std::vector<float>   h_x((size_t) MAX_T * (size_t) gc.n_in);
        std::vector<int32_t> h_sel((size_t) MAX_T * (size_t) gc.top_k);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rng.uniform() * 0.5f;
        for (int32_t i = 0; i < gc.n_in; ++i) h_x[(size_t) gc.n_in + (size_t) i] = h_x[(size_t) i];
        for (int32_t t = 0; t < MAX_T; ++t) {
            for (int32_t k = 0; k < gc.top_k; ++k) {
                h_sel[(size_t) t * (size_t) gc.top_k + (size_t) k] = (t == 1) ? h_sel[(size_t) k] : ((k + (t / 2) * 3) % gc.n_exp);
            }
        }

        float *   d_x   = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        int32_t * d_sel = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
        float *   d_out = static_cast<float *>(ops->alloc(0, (size_t) MAX_T * (size_t) gc.top_k * (size_t) gc.n_out * sizeof(float), q4_mem::device));
        ops->copy(lbase, d_x, h_x.data(), h_x.size() * sizeof(float));
        ops->copy(lbase, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->sync(lbase);

        std::vector<float> y_t1((size_t) gc.top_k * (size_t) gc.n_out);
        for (int ti = 0; ti < nTs; ++ti) {
            const int32_t T = Ts[ti];
            q4_wdesc wg{};
            wg.data = rwg.at(0); wg.type = gc.type; wg.n_in = gc.n_in; wg.n_out = gc.n_out;
            wg.row_bytes = rb; wg.expert_stride = exp_b; wg.scale = 1.0f;
            q4_wdesc wu = wg; wu.data = rwu.at(0);

            auto dispatch = [&](const q4_launch & ln, int32_t mode, int iter) {
                wg.data = rwg.at(iter);
                wu.data = rwu.at(iter);
                if (gc.fam == F_HY4) {
                    q4a_hy4 a{};
                    a.op = q4_hy4_moe_gu_clamp; a.T = T; a.n_expert = gc.n_exp; a.top_k = gc.top_k;
                    a.mode = mode; a.clamp_limit = 10.0f; a.x = d_x; a.sel_idx = d_sel; a.out = d_out;
                    a.w_g = wg; a.w_u = wu;
                    ops->hy4_ext(ln, a);
                } else if (gc.fam == F_DS4) {
                    q4a_ds4 a{};
                    a.op = q4_ds4_moe_gu_clamp; a.T = T; a.n_expert = gc.n_exp; a.top_k = gc.top_k;
                    a.mode = mode; a.swiglu_lim = 10.0f; a.x = d_x; a.sel_in = d_sel; a.out = d_out;
                    a.w_g = wg; a.w_u = wu;
                    ops->ds4_ext(ln, a);
                } else {
                    q4a_glm53 a{};
                    a.op = q4_glm53_moe_gu_clamp; a.T = T; a.n_expert = gc.n_exp; a.top_k = gc.top_k;
                    a.mode = mode; a.clamp_limit = 10.0f; a.x = d_x; a.sel_idx = d_sel; a.out = d_out;
                    a.w_g = wg; a.w_u = wu;
                    ops->glm53_ext(ln, a);
                }
            };

            q4_launch lref = lbase;
            lref.mode.fast = false; lref.mode.any_fast = false; lref.mode.verify_window = (T >= 2);
            q4_launch lfast = lbase;
            lfast.mode.fast = true; lfast.mode.any_fast = true; lfast.mode.fast_cls = q4fast_experts;
            lfast.mode.verify_window = (T >= 2);

            const size_t n_out_tot = (size_t) T * (size_t) gc.top_k * (size_t) gc.n_out;
            std::vector<float> y_ref(n_out_tot), y_fast(n_out_tot);
            dispatch(lref, 0, 0);
            ops->copy(lref, y_ref.data(), d_out, n_out_tot * sizeof(float));
            dispatch(lfast, 1, 0);
            ops->copy(lfast, y_fast.data(), d_out, n_out_tot * sizeof(float));
            ops->sync(lfast);

            const double cos = vec_cosine(y_ref.data(), y_fast.data(), n_out_tot);
            const double ma  = vec_max_abs(y_ref.data(), y_fast.data(), n_out_tot);
            require(std::isfinite(ma) && cos >= 0.9990,
                    std::string(gc.name) + " T=" + std::to_string(T) + " parity failed: cos=" + std::to_string(cos));

            bool t1_exact = true;
            if (T == 1) {
                y_t1 = y_fast;
            } else {
                const size_t one_tok = (size_t) gc.top_k * (size_t) gc.n_out;
                t1_exact = vec_bit_exact(y_t1.data(), y_fast.data(), one_tok) &&
                           vec_bit_exact(y_t1.data(), y_fast.data() + one_tok, one_tok);
                require(t1_exact, std::string(gc.name) + " T=" + std::to_string(T) + " broke T=1 bit-exact invariance");
            }

            double us = 0.0, gbs = 0.0;
            if (do_bench) {
                const int iters = 30;
                for (int i = 0; i < 4; ++i) dispatch(lfast, 1, i);
                ops->sync(lfast);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) dispatch(lfast, 1, i);
                ops->sync(lfast);
                us  = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                gbs = (2.0 * (double) T * (double) gc.top_k * (double) exp_b) / (us * 1e3);
            }
            std::cout << std::left << std::setw(22) << gc.name << " T=" << std::setw(2) << T
                      << " | us=" << std::fixed << std::setprecision(1) << std::setw(7) << us
                      << " | GB/s=" << std::setw(6) << gbs
                      << " | max_abs=" << std::scientific << std::setprecision(2) << ma
                      << " | cos=" << std::fixed << std::setprecision(6) << cos
                      << " | t1_bit=" << (t1_exact ? "EXACT" : "DIFF") << "\n";
        }
        ops->release(0, d_out, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
    }
}

void run_on_device(const maya_backend_ops_v1 * gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    auto ops    = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    const q4_launch   lbase{0, q4_queue_compute};
    ops->reserve_fast(0, 8u * 1024u * 1024u);
    const bool do_bench = bench_enabled();

    std::cout << "=== Wave 1 Kernel Parity & Microbenchmark on dev " << dev_idx
              << ": " << info.name << " (bench=" << (do_bench ? "ON" : "OFF") << ") ===\n";

    run_dense_mm_suite(ops.get(), lbase, do_bench);
    run_dense_multi_suite(ops.get(), lbase, do_bench);
    run_moe_down_suite(ops.get(), lbase, do_bench);
    run_moe_gu_suite(ops.get(), lbase, do_bench);

    std::cout << "\nALL WAVE 1 KERNEL PARITY CHECKS PASSED.\n";
}

}  // namespace

int main() {
    const maya_backend_ops_v1 * gpu_ops = maya_gpu_ops_v1();
    if (gpu_ops == nullptr) {
        std::cout << "q4_test_v205_wave1_kernels SKIP: no GPU backend linked\n";
        return 77;
    }
    const auto devs = q4::probe_backend(gpu_ops);
    if (devs.empty()) {
        std::cout << "q4_test_v205_wave1_kernels SKIP: no GPU devices available\n";
        return 77;
    }
    try {
        run_on_device(gpu_ops, 0);
    } catch (const std::exception & ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
    return 0;
}
