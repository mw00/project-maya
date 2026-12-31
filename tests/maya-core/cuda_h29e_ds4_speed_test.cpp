// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// H29e: DeepSeek-V4.1-Flash (ds4) real-shape GPU speed & parity verification:
//   1. q4_ds4_moe_gu_clamp (Q4_0 / Q4_K / Q8_0, n_in=5120, n_out=2304, top_k=6)
//   2. q4_ds4_moe_proj grouped o_groups=8 (Q4_0 / Q4_K / Q8_0, per=4096 -> OL=1024)
//   3. q4_ds4_moe_down fast mode=1 vs exact mode=0 (Q4_0 / Q4_K / Q8_0, 2304 -> 5120, top_k=6)
//   4. q4_ds4_index_score fast SMEM exact-FP32 (kv_fmt=3 int8 & kv_fmt=0 FP32, IH=32, ID=128, n_keys=16384)
//   5. q4_ds4_index_topk O(N) 3-pass radix + deterministic ascending-i tie-break (normal, ties, all-equal, NaN, mode=1)
//   6. q4_ds4_sparse_attn 8-warp split-KV FP16 & FP32 (H=64, D=512, win=128, top_k=512)
#include "gpu/q4a_ds4.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h29e_ds4_speed FAIL: " + msg);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.4f; }
};

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t       mant = x & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t       u    = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

uint64_t row_bytes_of(uint32_t type, int32_t n_in) {
    switch (type) {
        case q4::T_Q4_0: return static_cast<uint64_t>(n_in / 32) * 18ull;
        case q4::T_Q4_K: return static_cast<uint64_t>(n_in / 256) * 144ull;
        case q4::T_Q8_0: return static_cast<uint64_t>(n_in / 32) * 34ull;
        default: throw std::runtime_error("unsupported quant type");
    }
}

void fill_quant_weights(uint32_t type, int32_t n_rows, int32_t n_in, Rng &rng, std::vector<uint8_t> &out) {
    const uint64_t rb = row_bytes_of(type, n_in);
    out.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(rb), 0u);
    std::vector<float> tmp(static_cast<size_t>(n_in));
    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t c = 0; c < n_in; ++c) tmp[c] = rng.normal() * 0.25f;
        uint8_t *dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        if (type == q4::T_Q4_0) {
            for (int32_t b = 0; b < n_in / 32; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(tmp[b * 32 + i]));
                const float    d   = amax / 7.0f;
                const float    inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const uint16_t dh  = f32_to_f16(d);
                uint8_t *      blk = dst + static_cast<size_t>(b) * 18u;
                std::memcpy(blk, &dh, 2);
                for (int i = 0; i < 16; ++i) {
                    int q0 = std::clamp(static_cast<int>(std::lrintf(tmp[b * 32 + i] * inv)) + 8, 0, 15);
                    int q1 = std::clamp(static_cast<int>(std::lrintf(tmp[b * 32 + 16 + i] * inv)) + 8, 0, 15);
                    blk[2 + i] = static_cast<uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
                }
            }
        } else if (type == q4::T_Q8_0) {
            for (int32_t b = 0; b < n_in / 32; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(tmp[b * 32 + i]));
                const float    d   = amax / 127.0f;
                const float    inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const uint16_t dh  = f32_to_f16(d);
                uint8_t *      blk = dst + static_cast<size_t>(b) * 34u;
                std::memcpy(blk, &dh, 2);
                for (int i = 0; i < 32; ++i) {
                    int q = std::clamp(static_cast<int>(std::lrintf(tmp[b * 32 + i] * inv)), -127, 127);
                    blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        } else {
            // Q4_K: zero-mean realistic super-blocks (d * sc * q - dmin * mn centered around 0).
            for (int32_t b = 0; b < n_in / 256; ++b) {
                uint8_t *      blk  = dst + static_cast<size_t>(b) * 144u;
                const uint16_t dh   = f32_to_f16(0.0020f + 0.0005f * rng.uniform());
                const uint16_t dmin = f32_to_f16(0.0150f + 0.0035f * rng.uniform());
                std::memcpy(blk + 0, &dh, 2);
                std::memcpy(blk + 2, &dmin, 2);
                for (int i = 0; i < 4; ++i) {
                    const uint8_t s = static_cast<uint8_t>(16u + (rng.next() & 15u));
                    blk[4 + i]      = s;
                    blk[8 + i]      = s;
                    blk[12 + i]     = static_cast<uint8_t>((s & 0xfu) | ((s & 0xfu) << 4));
                }
                for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng.next() & 0xffu);
            }
        }
    }
}

struct DevBuf {
    q4_dev_ops *ops = nullptr;
    void *      ptr = nullptr;
    size_t      sz  = 0;
    DevBuf(q4_dev_ops *o, size_t n) : ops(o), sz(n) { ptr = ops->alloc(0, n, q4_mem::device); }
    ~DevBuf() {
        if (ptr) ops->release(0, ptr, q4_mem::device);
    }
    DevBuf(const DevBuf &)            = delete;
    DevBuf &operator=(const DevBuf &) = delete;
};

template <typename Fn>
double bench_us(q4_dev_ops *ops, const q4_launch &l, Fn &&fn, int warmup = 6, int iters = 30) {
    for (int i = 0; i < warmup; ++i) fn();
    ops->sync(l);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    ops->sync(l);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
}

const char *type_name(uint32_t t) {
    if (t == q4::T_Q4_0) return "Q4_0";
    if (t == q4::T_Q4_K) return "Q4_K";
    if (t == q4::T_Q8_0) return "Q8_0";
    return "?";
}

void run_moe_benchmarks(q4_dev_ops *ops, const q4_launch &l, bool fast_only) {
    Rng           rng(0xD5400001ull);
    const int32_t n_expert = 8;
    const int32_t top_k    = 6;
    const int32_t E        = 5120;
    const int32_t FF       = 2304;
    const int32_t OG       = 8;
    const int32_t per      = 4096;
    const int32_t OL       = 1024;
    const int     iters    = fast_only ? 4 : 30;
    const int     warmup   = fast_only ? 2 : 6;

    std::vector<float> h_x(E), h_he(static_cast<size_t>(top_k) * FF), h_o(static_cast<size_t>(OG) * per),
        h_sh(E), h_wts(top_k);
    for (auto &v : h_x) v = rng.normal();
    for (auto &v : h_he) v = rng.normal();
    for (auto &v : h_o) v = rng.normal();
    for (auto &v : h_sh) v = rng.normal() * 0.1f;
    for (int j = 0; j < top_k; ++j) h_wts[j] = 0.25f + 0.05f * j;
    std::vector<int32_t> h_sel = {0, 1, 2, 3, 4, 5};

    DevBuf d_x(ops, h_x.size() * sizeof(float));
    DevBuf d_he(ops, h_he.size() * sizeof(float));
    DevBuf d_o(ops, h_o.size() * sizeof(float));
    DevBuf d_sh(ops, h_sh.size() * sizeof(float));
    DevBuf d_wts(ops, h_wts.size() * sizeof(float));
    DevBuf d_sel(ops, h_sel.size() * sizeof(int32_t));
    DevBuf d_out_gu0(ops, static_cast<size_t>(top_k) * FF * sizeof(float));
    DevBuf d_out_gu1(ops, static_cast<size_t>(top_k) * FF * sizeof(float));
    DevBuf d_out_pr0(ops, static_cast<size_t>(OG) * OL * sizeof(float));
    DevBuf d_out_pr1(ops, static_cast<size_t>(OG) * OL * sizeof(float));
    DevBuf d_out_dn0(ops, static_cast<size_t>(E) * sizeof(float));
    DevBuf d_out_dn1(ops, static_cast<size_t>(E) * sizeof(float));

    ops->copy(l, d_x.ptr, h_x.data(), h_x.size() * sizeof(float));
    ops->copy(l, d_he.ptr, h_he.data(), h_he.size() * sizeof(float));
    ops->copy(l, d_o.ptr, h_o.data(), h_o.size() * sizeof(float));
    ops->copy(l, d_sh.ptr, h_sh.data(), h_sh.size() * sizeof(float));
    ops->copy(l, d_wts.ptr, h_wts.data(), h_wts.size() * sizeof(float));
    ops->copy(l, d_sel.ptr, h_sel.data(), h_sel.size() * sizeof(int32_t));
    ops->sync(l);

    const uint32_t types[3] = {q4::T_Q4_0, q4::T_Q4_K, q4::T_Q8_0};
    for (uint32_t tp : types) {
        // 1) moe_gu_clamp (fused gate+up, n_in=5120, n_out=2304, top_k=6)
        {
            const uint64_t rb = row_bytes_of(tp, E);
            const uint64_t es = static_cast<uint64_t>(2 * FF) * rb;
            std::vector<uint8_t> h_w;
            fill_quant_weights(tp, n_expert * 2 * FF, E, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            q4a_ds4 a{};
            a.op                = q4_ds4_moe_gu_clamp;
            a.T                 = 1;
            a.n_expert          = n_expert;
            a.top_k             = top_k;
            a.swiglu_lim        = 10.0f;
            a.x                 = static_cast<const float *>(d_x.ptr);
            a.sel_in            = static_cast<const int32_t *>(d_sel.ptr);
            a.w_g.data          = static_cast<const uint8_t *>(d_w.ptr);
            a.w_g.type          = tp;
            a.w_g.n_in          = E;
            a.w_g.n_out         = 2 * FF;
            a.w_g.row_bytes     = rb;
            a.w_g.expert_stride = es;
            a.w_g.scale         = 1.0f;

            a.mode = 0;
            a.out  = static_cast<float *>(d_out_gu0.ptr);
            ops->ds4_ext(l, a);
            a.mode = 1;
            a.out  = static_cast<float *>(d_out_gu1.ptr);
            ops->ds4_ext(l, a);
            ops->sync(l);

            std::vector<float> y0(static_cast<size_t>(top_k) * FF), y1(y0.size());
            ops->copy(l, y0.data(), d_out_gu0.ptr, y0.size() * sizeof(float));
            ops->copy(l, y1.data(), d_out_gu1.ptr, y1.size() * sizeof(float));
            ops->sync(l);
            const double cos = cosine_sim(y0, y1);
            require(cos >= 0.999, std::string("moe_gu_clamp ") + type_name(tp) + " cos=" + std::to_string(cos));

            const double us    = bench_us(ops, l, [&] { ops->ds4_ext(l, a); }, warmup, iters);
            const double bytes = static_cast<double>(top_k) * static_cast<double>(es);
            const double gbps  = bytes / (us * 1e3);
            std::printf("[H29e] moe_gu_clamp %-4s (5120->2304, k=6): cos=%.6f  time=%7.2f us  BW=%6.2f GB/s\n",
                        type_name(tp), cos, us, gbps);
        }

        // 2) moe_proj (grouped o_groups=8, per=4096 -> OL=1024, mode=2 vs exact per-group)
        {
            const uint64_t rb = row_bytes_of(tp, per);
            const uint64_t es = static_cast<uint64_t>(OL) * rb;
            std::vector<uint8_t> h_w;
            fill_quant_weights(tp, OG * OL, per, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            // Reference: run mode=0 per group with exact FP32 dot
            std::vector<float> y_ref(static_cast<size_t>(OG) * OL, 0.0f);
            for (int g = 0; g < OG; ++g) {
                std::vector<int32_t> sel1 = {g};
                DevBuf               ds1(ops, sizeof(int32_t));
                ops->copy(l, ds1.ptr, sel1.data(), sizeof(int32_t));
                q4a_ds4 ar{};
                ar.op                = q4_ds4_moe_proj;
                ar.T                 = 1;
                ar.n_expert          = OG;
                ar.top_k             = 1;
                ar.mode              = 0;
                ar.x                 = static_cast<const float *>(d_o.ptr) + static_cast<size_t>(g) * per;
                ar.sel_in            = static_cast<const int32_t *>(ds1.ptr);
                ar.out               = static_cast<float *>(d_out_pr0.ptr) + static_cast<size_t>(g) * OL;
                ar.w_g.data          = static_cast<const uint8_t *>(d_w.ptr);
                ar.w_g.type          = tp;
                ar.w_g.n_in          = per;
                ar.w_g.n_out         = OL;
                ar.w_g.row_bytes     = rb;
                ar.w_g.expert_stride = es;
                ar.w_g.scale         = 1.0f;
                ops->ds4_ext(l, ar);
                ops->sync(l);
            }
            ops->copy(l, y_ref.data(), d_out_pr0.ptr, y_ref.size() * sizeof(float));

            q4a_ds4 af{};
            af.op                = q4_ds4_moe_proj;
            af.T                 = 1;
            af.n_expert          = OG;
            af.top_k             = OG;
            af.mode              = 2;
            af.x                 = static_cast<const float *>(d_o.ptr);
            af.sel_in            = static_cast<const int32_t *>(d_sel.ptr);
            af.out               = static_cast<float *>(d_out_pr1.ptr);
            af.w_g.data          = static_cast<const uint8_t *>(d_w.ptr);
            af.w_g.type          = tp;
            af.w_g.n_in          = per;
            af.w_g.n_out         = OL;
            af.w_g.row_bytes     = rb;
            af.w_g.expert_stride = es;
            af.w_g.scale         = 1.0f;
            ops->ds4_ext(l, af);
            ops->sync(l);

            std::vector<float> y_fast(y_ref.size());
            ops->copy(l, y_fast.data(), d_out_pr1.ptr, y_fast.size() * sizeof(float));
            ops->sync(l);
            const double cos = cosine_sim(y_ref, y_fast);
            require(cos >= 0.999, std::string("moe_proj ") + type_name(tp) + " cos=" + std::to_string(cos));

            const double us    = bench_us(ops, l, [&] { ops->ds4_ext(l, af); }, warmup, iters);
            const double bytes = static_cast<double>(OG) * static_cast<double>(es);
            const double gbps  = bytes / (us * 1e3);
            std::printf("[H29e] moe_proj_og  %-4s (8x 4096->1024): cos=%.6f  time=%7.2f us  BW=%6.2f GB/s\n",
                        type_name(tp), cos, us, gbps);
        }

        // 3) moe_down (n_in=2304, n_out=5120, top_k=6, mode=1 fast vs mode=0 exact)
        {
            const uint64_t rb = row_bytes_of(tp, FF);
            const uint64_t es = static_cast<uint64_t>(E) * rb;
            std::vector<uint8_t> h_w;
            fill_quant_weights(tp, n_expert * E, FF, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            q4a_ds4 a{};
            a.op                = q4_ds4_moe_down;
            a.T                 = 1;
            a.n_expert          = n_expert;
            a.top_k             = top_k;
            a.x                 = static_cast<const float *>(d_he.ptr);
            a.x2                = static_cast<const float *>(d_sh.ptr);
            a.sel_in            = static_cast<const int32_t *>(d_sel.ptr);
            a.scores            = static_cast<float *>(d_wts.ptr);
            a.w_g.data          = static_cast<const uint8_t *>(d_w.ptr);
            a.w_g.type          = tp;
            a.w_g.n_in          = FF;
            a.w_g.n_out         = E;
            a.w_g.row_bytes     = rb;
            a.w_g.expert_stride = es;
            a.w_g.scale         = 1.0f;

            a.mode = 0;
            a.out  = static_cast<float *>(d_out_dn0.ptr);
            const double us_ref = bench_us(ops, l, [&] { ops->ds4_ext(l, a); }, 2, fast_only ? 2 : 8);

            a.mode = 1;
            a.out  = static_cast<float *>(d_out_dn1.ptr);
            const double us_fast = bench_us(ops, l, [&] { ops->ds4_ext(l, a); }, warmup, iters);

            std::vector<float> y0(E), y1(E);
            ops->copy(l, y0.data(), d_out_dn0.ptr, y0.size() * sizeof(float));
            ops->copy(l, y1.data(), d_out_dn1.ptr, y1.size() * sizeof(float));
            ops->sync(l);
            const double cos = cosine_sim(y0, y1);
            require(cos >= 0.999, std::string("moe_down ") + type_name(tp) + " cos=" + std::to_string(cos));

            const double bytes = static_cast<double>(top_k) * static_cast<double>(es);
            const double gbps  = bytes / (us_fast * 1e3);
            std::printf("[H29e] moe_down     %-4s (2304->5120, k=6): cos=%.6f  ref=%7.1f us  fast=%6.2f us (%.2fx)  BW=%6.2f GB/s\n",
                        type_name(tp), cos, us_ref, us_fast, us_ref / us_fast, gbps);
        }
    }
}

void run_indexer_and_attn_tests(q4_dev_ops *ops, const q4_launch &l, bool fast_only) {
    Rng           rng(0xD5400002ull);
    const int32_t IH     = 32;
    const int32_t ID     = 128;
    const int32_t n_keys = 16384;
    const int32_t top_k  = 512;
    const int     iters  = fast_only ? 4 : 30;
    const int     warmup = fast_only ? 2 : 6;

    // 4) index_score (kv_fmt=3 int8+FP16 & kv_fmt=0 FP32)
    {
        const size_t stride = (static_cast<size_t>(ID) + 2u + 3u) & ~static_cast<size_t>(3u);
        std::vector<float>   h_iq(static_cast<size_t>(IH) * ID), h_iw(IH), h_ik_f32(static_cast<size_t>(n_keys) * ID);
        std::vector<uint8_t> h_ik_i8(static_cast<size_t>(n_keys) * stride, 0u);
        for (auto &v : h_iq) v = rng.normal() * 0.5f;
        for (auto &v : h_iw) v = 0.2f + 0.5f * rng.uniform();
        for (int32_t p = 0; p < n_keys; ++p) {
            float amax = 0.0f;
            for (int32_t d = 0; d < ID; ++d) {
                const float v = rng.normal() * 0.5f;
                h_ik_f32[static_cast<size_t>(p) * ID + d] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float    ks  = amax / 127.0f;
            const float    inv = (ks > 0.0f) ? (127.0f / amax) : 0.0f;
            uint8_t *      row = h_ik_i8.data() + static_cast<size_t>(p) * stride;
            for (int32_t d = 0; d < ID; ++d) {
                int q = std::clamp(static_cast<int>(std::lrintf(h_ik_f32[static_cast<size_t>(p) * ID + d] * inv)), -127, 127);
                row[d] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
            const uint16_t sf16 = f32_to_f16(ks);
            row[ID]             = static_cast<uint8_t>(sf16 & 0xffu);
            row[ID + 1]         = static_cast<uint8_t>(sf16 >> 8);
        }

        DevBuf d_iq(ops, h_iq.size() * sizeof(float));
        DevBuf d_iw(ops, h_iw.size() * sizeof(float));
        DevBuf d_i8(ops, h_ik_i8.size());
        DevBuf d_f32(ops, h_ik_f32.size() * sizeof(float));
        DevBuf d_sc(ops, static_cast<size_t>(n_keys) * sizeof(float));
        ops->copy(l, d_iq.ptr, h_iq.data(), h_iq.size() * sizeof(float));
        ops->copy(l, d_iw.ptr, h_iw.data(), h_iw.size() * sizeof(float));
        ops->copy(l, d_i8.ptr, h_ik_i8.data(), h_ik_i8.size());
        ops->copy(l, d_f32.ptr, h_ik_f32.data(), h_ik_f32.size() * sizeof(float));
        ops->sync(l);

        q4a_ds4 isc{};
        isc.op           = q4_ds4_index_score;
        isc.T            = 1;
        isc.IH           = IH;
        isc.ID           = ID;
        isc.n_keys       = n_keys;
        isc.pos0         = n_keys;
        isc.ratio        = 1;
        isc.score_stride = n_keys;
        isc.kv_cap       = n_keys;
        isc.kv_fmt       = 3;
        isc.x            = static_cast<const float *>(d_iq.ptr);
        isc.x2           = static_cast<const float *>(d_iw.ptr);
        isc.x3           = static_cast<const float *>(d_i8.ptr);
        isc.scores       = static_cast<float *>(d_sc.ptr);

        const double us_i8 = bench_us(ops, l, [&] { ops->ds4_ext(l, isc); }, warmup, iters);
        std::vector<float> gpu_sc(n_keys);
        ops->copy(l, gpu_sc.data(), d_sc.ptr, gpu_sc.size() * sizeof(float));
        ops->sync(l);

        float max_diff = 0.0f;
        for (int32_t p = 0; p < 512; ++p) {
            const uint8_t *row  = h_ik_i8.data() + static_cast<size_t>(p) * stride;
            const uint16_t sf16 = static_cast<uint16_t>(row[ID]) | (static_cast<uint16_t>(row[ID + 1]) << 8);
            const float    ks   = f16_to_f32(sf16);
            float          tot  = 0.0f;
            for (int32_t h = 0; h < IH; ++h) {
                float acc = 0.0f;
                for (int32_t d = 0; d < ID; ++d) {
                    acc += h_iq[static_cast<size_t>(h) * ID + d] * static_cast<float>(static_cast<int8_t>(row[d]));
                }
                const float dot = acc * ks;
                if (dot > 0.0f) tot += dot * h_iw[h];
            }
            max_diff = std::max(max_diff, std::fabs(gpu_sc[p] - tot));
        }
        require(max_diff < 1e-4f, "index_score int8 max_diff=" + std::to_string(max_diff));
        std::printf("[H29e] index_score  i8   (IH=32, ID=128, N=16384): max_diff=%.2e  time=%7.2f us\n", max_diff, us_i8);

        isc.kv_fmt = 0;
        isc.x3     = static_cast<const float *>(d_f32.ptr);
        const double us_f32 = bench_us(ops, l, [&] { ops->ds4_ext(l, isc); }, warmup, iters);
        ops->copy(l, gpu_sc.data(), d_sc.ptr, gpu_sc.size() * sizeof(float));
        ops->sync(l);
        float max_diff_f32 = 0.0f;
        for (int32_t p = 0; p < 256; ++p) {
            float tot = 0.0f;
            for (int32_t h = 0; h < IH; ++h) {
                float dot = 0.0f;
                for (int32_t d = 0; d < ID; ++d) {
                    dot += h_iq[static_cast<size_t>(h) * ID + d] * h_ik_f32[static_cast<size_t>(p) * ID + d];
                }
                if (dot > 0.0f) tot += dot * h_iw[h];
            }
            max_diff_f32 = std::max(max_diff_f32, std::fabs(gpu_sc[p] - tot));
        }
        require(max_diff_f32 < 1e-4f, "index_score f32 max_diff=" + std::to_string(max_diff_f32));
        std::printf("[H29e] index_score  f32  (IH=32, ID=128, N=16384): max_diff=%.2e  time=%7.2f us\n", max_diff_f32, us_f32);
    }

    // 5) index_topk bit-exactness across 5 tricky distributions (random, heavy ties, all-equal, NaN/-0/+0, mode=1 cand)
    {
        DevBuf d_sc(ops, static_cast<size_t>(n_keys) * sizeof(float));
        DevBuf d_out(ops, static_cast<size_t>(top_k) * sizeof(int32_t));
        DevBuf d_cand(ops, static_cast<size_t>(n_keys / 8) * sizeof(int32_t));

        auto verify_topk = [&](const char *tag, const std::vector<float> &scores, int32_t mode,
                               const std::vector<int32_t> &cand, int32_t lim_n) -> double {
            ops->copy(l, d_sc.ptr, scores.data(), scores.size() * sizeof(float));
            if (mode != 0) ops->copy(l, d_cand.ptr, cand.data(), cand.size() * sizeof(int32_t));
            ops->sync(l);

            q4a_ds4 tk{};
            tk.op           = q4_ds4_index_topk;
            tk.T            = 1;
            tk.pos0         = lim_n - 1;
            tk.ratio        = 1;
            tk.top_k        = top_k;
            tk.cand_blk     = 8;
            tk.cand_topk    = static_cast<int32_t>(cand.size());
            tk.score_stride = static_cast<int32_t>(scores.size());
            tk.topk_stride  = top_k;
            tk.cand_stride  = static_cast<int32_t>(cand.size());
            tk.mode         = mode;
            tk.scores       = static_cast<float *>(d_sc.ptr);
            tk.sel_in       = (mode != 0) ? static_cast<const int32_t *>(d_cand.ptr) : nullptr;
            tk.sel_out      = static_cast<int32_t *>(d_out.ptr);

            const double us = bench_us(ops, l, [&] { ops->ds4_ext(l, tk); }, warmup, iters);
            std::vector<int32_t> gpu_sel(top_k);
            ops->copy(l, gpu_sel.data(), d_out.ptr, gpu_sel.size() * sizeof(int32_t));
            ops->sync(l);

            // CPU exact reference matching q4k_ds4_index_topk_body
            const int32_t n_items = (mode != 0) ? (std::min<int32_t>(static_cast<int32_t>(cand.size()), (lim_n + 7) / 8) * 8) : lim_n;
            std::vector<std::pair<float, int32_t>> items;
            items.reserve(static_cast<size_t>(n_items));
            for (int32_t i = 0; i < n_items; ++i) {
                int32_t key = i;
                if (mode != 0) {
                    const int32_t b = cand[static_cast<size_t>(i / 8)];
                    key = (b >= 0) ? (b * 8 + (i % 8)) : -1;
                }
                if (key < 0 || key >= lim_n) continue;
                float v = scores[static_cast<size_t>(i)];
                if (!std::isfinite(v) || v < -1e38f) v = -1e38f;
                if (v == 0.0f) v = 0.0f;
                items.emplace_back(v, i);
            }
            std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int32_t> ref_sel(top_k, -1);
            const int32_t take = std::min<int32_t>(top_k, static_cast<int32_t>(items.size()));
            for (int32_t r = 0; r < take; ++r) {
                const int32_t pick = items[static_cast<size_t>(r)].second;
                int32_t key = pick;
                if (mode != 0) {
                    const int32_t b = cand[static_cast<size_t>(pick / 8)];
                    key = (b >= 0) ? (b * 8 + (pick % 8)) : -1;
                }
                ref_sel[static_cast<size_t>(r)] = (key >= 0 && key < lim_n) ? key : -1;
            }
            for (int32_t r = 0; r < top_k; ++r) {
                require(gpu_sel[static_cast<size_t>(r)] == ref_sel[static_cast<size_t>(r)],
                        std::string("index_topk ") + tag + " mismatch at r=" + std::to_string(r) + " gpu=" +
                            std::to_string(gpu_sel[r]) + " ref=" + std::to_string(ref_sel[r]));
            }
            std::printf("[H29e] index_topk   %-10s (N=%d, K=%d): BIT-EXACT 512/512  time=%6.2f us\n", tag, n_items, top_k, us);
            return us;
        };

        std::vector<float> sc_rand(n_keys), sc_ties(n_keys), sc_eq(n_keys, 1.25f), sc_edge(n_keys);
        for (int i = 0; i < n_keys; ++i) {
            sc_rand[i] = rng.normal() * 5.0f;
            sc_ties[i] = static_cast<float>(static_cast<int>(rng.next() % 17u) - 8);
            if (i % 13 == 0) sc_edge[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 11 == 0) sc_edge[i] = -std::numeric_limits<float>::infinity();
            else if (i % 7 == 0) sc_edge[i] = -0.0f;
            else if (i % 5 == 0) sc_edge[i] = +0.0f;
            else sc_edge[i] = -0.5f + 0.001f * (i % 100);
        }
        std::vector<int32_t> cand(n_keys / 8);
        for (size_t b = 0; b < cand.size(); ++b) cand[b] = static_cast<int32_t>((b * 37u + 5u) % (cand.size() + 2u));
        cand[3] = -1;

        verify_topk("random", sc_rand, 0, {}, n_keys);
        verify_topk("heavy_ties", sc_ties, 0, {}, n_keys);
        verify_topk("all_equal", sc_eq, 0, {}, n_keys);
        verify_topk("nan_zero", sc_edge, 0, {}, n_keys);
        verify_topk("cand_mode1", sc_rand, 1, cand, n_keys - 3);
    }

    // 6) sparse_attn (H=64, D=512, win=128, top_k=512) in BOTH kv_fmt=1 FP16 and kv_fmt=0 FP32
    {
        const int32_t H     = 64;
        const int32_t D     = 512;
        const int32_t win   = 128;
        const int32_t clen  = 2048;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float>    h_q(static_cast<size_t>(H) * D), h_win(static_cast<size_t>(win + 2) * D), h_sink(H);
        std::vector<float>    h_ckv32(static_cast<size_t>(clen) * D);
        std::vector<uint16_t> h_ckv16(static_cast<size_t>(clen) * D);
        std::vector<int32_t>  h_sel(top_k);
        for (auto &v : h_q) v = rng.normal() * 0.25f;
        for (auto &v : h_win) v = rng.normal() * 0.25f;
        for (auto &v : h_sink) v = rng.normal() * 0.2f;
        for (size_t i = 0; i < h_ckv32.size(); ++i) {
            const float v = rng.normal() * 0.25f;
            h_ckv16[i]    = f32_to_f16(v);
            h_ckv32[i]    = f16_to_f32(h_ckv16[i]);
        }
        for (int i = 0; i < top_k; ++i) h_sel[i] = (i * 3) % clen;

        DevBuf d_q(ops, h_q.size() * sizeof(float));
        DevBuf d_win(ops, h_win.size() * sizeof(float));
        DevBuf d_ckv32(ops, h_ckv32.size() * sizeof(float));
        DevBuf d_ckv16(ops, h_ckv16.size() * sizeof(uint16_t));
        DevBuf d_sel(ops, h_sel.size() * sizeof(int32_t));
        DevBuf d_sink(ops, h_sink.size() * sizeof(float));
        DevBuf d_o32(ops, h_q.size() * sizeof(float));
        DevBuf d_o16(ops, h_q.size() * sizeof(float));

        ops->copy(l, d_q.ptr, h_q.data(), h_q.size() * sizeof(float));
        ops->copy(l, d_win.ptr, h_win.data(), h_win.size() * sizeof(float));
        ops->copy(l, d_ckv32.ptr, h_ckv32.data(), h_ckv32.size() * sizeof(float));
        ops->copy(l, d_ckv16.ptr, h_ckv16.data(), h_ckv16.size() * sizeof(uint16_t));
        ops->copy(l, d_sel.ptr, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->copy(l, d_sink.ptr, h_sink.data(), h_sink.size() * sizeof(float));
        ops->sync(l);

        q4a_ds4 sa{};
        sa.op          = q4_ds4_sparse_attn;
        sa.T           = 1;
        sa.H           = H;
        sa.D           = D;
        sa.win         = win;
        sa.pos0        = clen - 1;
        sa.ratio       = 1;
        sa.top_k       = top_k;
        sa.topk_stride = top_k;
        sa.kv_cap      = clen;
        sa.attn_scale  = scale;
        sa.x           = static_cast<const float *>(d_q.ptr);
        sa.x2          = static_cast<const float *>(d_win.ptr);
        sa.sel_in      = static_cast<const int32_t *>(d_sel.ptr);
        sa.w           = static_cast<const float *>(d_sink.ptr);

        sa.kv_fmt = 0;
        sa.x3     = static_cast<const float *>(d_ckv32.ptr);
        sa.out    = static_cast<float *>(d_o32.ptr);
        const double us32 = bench_us(ops, l, [&] { ops->ds4_ext(l, sa); }, warmup, iters);

        sa.kv_fmt = 1;
        sa.x3     = static_cast<const float *>(d_ckv16.ptr);
        sa.out    = static_cast<float *>(d_o16.ptr);
        const double us16 = bench_us(ops, l, [&] { ops->ds4_ext(l, sa); }, warmup, iters);

        std::vector<float> o32(h_q.size()), o16(h_q.size());
        ops->copy(l, o32.data(), d_o32.ptr, o32.size() * sizeof(float));
        ops->copy(l, o16.data(), d_o16.ptr, o16.size() * sizeof(float));
        ops->sync(l);
        float max_diff = 0.0f;
        for (size_t i = 0; i < o32.size(); ++i) max_diff = std::max(max_diff, std::fabs(o32[i] - o16[i]));
        require(max_diff < 1e-5f, "sparse_attn FP16 vs FP32 max_diff=" + std::to_string(max_diff));
        std::printf("[H29e] sparse_attn  FP16 (H=64, D=512, W=128+512): max_diff=%.2e  f32=%6.2f us  f16=%6.2f us\n",
                    max_diff, us32, us16);
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::printf("SKIP: no GPU backend available\n");
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::printf("SKIP: no GPU devices available\n");
            return 77;
        }
        int dev_idx = 0;
        const char *dev_env = std::getenv("MAYA_TEST_GPU_DEV");
        if (dev_env && dev_env[0] != '\0') dev_idx = std::atoi(dev_env);
        const bool fast_only = (std::getenv("MAYA_H29E_FAST_ONLY") != nullptr);

        q4::gpu_backend_options opts{};
        opts.devices = {dev_idx};
        auto ops     = q4::open_backend(gpu_ops, opts);
        const q4_dev_info info = ops->info(0);
        q4_launch         l{};
        l.dev       = 0;
        l.queue     = q4_queue_compute;
        l.mode.fast = true;
        ops->reserve_fast(0, 65536u);

        std::printf("=== H29e DS4 Real-Shape Speed & Parity Suite (dev=%d: %s [%s]) ===\n",
                    dev_idx, info.name.c_str(), info.arch.c_str());
        run_moe_benchmarks(ops.get(), l, fast_only);
        run_indexer_and_attn_tests(ops.get(), l, fast_only);
        std::printf("=== H29e DS4 ALL PASS ===\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
