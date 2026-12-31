// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// H29d: GLM-5.3-Flash real-shape GPU speed & parity verification:
//   1. q4_glm53_moe_gu_clamp (Q4_0, Q4_K, Q6_K, Q8_0; E=4096 -> FF=2048, top_k=8)
//   2. q4_glm53_moe_proj     (Q4_0, Q4_K, Q6_K, Q8_0; E=4096 -> FF=2048, top_k=8)
//   3. q4_glm53_head_mm      (Q4_K, Q6_K, Q8_0; absorbed MLA k_b 64x[256->512] & v_b 64x[512->256])
//   4. q4_glm53_dsa_select   O(vis) 3-pass radix top-K vs O(vis^2) CPU reference (8192 pools, top_pools=512, KPOOL=4, tail)
//   5. q4_glm53_mla_attn     FP16 vectorized 64-bit loads bit-exact parity vs FP32 (H=64, KVR=512, n_sel=2051)
#include "gpu/q4a_glm53.h"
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
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h29d_glm53_speed FAIL: " + msg);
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
    const uint32_t mant = x & 0x7fffffu;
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
            return sign ? -v : v;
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
        case q4::T_Q6_K: return static_cast<uint64_t>(n_in / 256) * 210ull;
        case q4::T_Q8_0: return static_cast<uint64_t>(n_in / 32) * 34ull;
        default: throw std::runtime_error("unsupported quant type");
    }
}

const char *type_name(uint32_t type) {
    if (type == q4::T_Q4_0) return "Q4_0";
    if (type == q4::T_Q4_K) return "Q4_K";
    if (type == q4::T_Q6_K) return "Q6_K";
    if (type == q4::T_Q8_0) return "Q8_0";
    return "?";
}

void fill_weights(uint32_t type, int32_t n_rows, int32_t n_in, Rng &rng, std::vector<uint8_t> &out) {
    const uint64_t rb = row_bytes_of(type, n_in);
    out.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(rb), 0u);
    std::vector<float> tmp(static_cast<size_t>(n_in));
    for (int32_t r = 0; r < n_rows; ++r) {
        uint8_t *dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        if (type == q4::T_Q4_0) {
            for (int32_t c = 0; c < n_in; ++c) tmp[c] = rng.normal() * 0.25f;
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
            for (int32_t c = 0; c < n_in; ++c) tmp[c] = rng.normal() * 0.25f;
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
        } else if (type == q4::T_Q4_K) {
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
        } else {
            // Q6_K: 210 bytes = ql[128] + qh[64] + scales[16] + d(f16)
            for (int32_t b = 0; b < n_in / 256; ++b) {
                uint8_t *blk = dst + static_cast<size_t>(b) * 210u;
                for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>(rng.next() & 0xffu);
                for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>(rng.next() & 0xffu);
                for (int i = 0; i < 16; ++i) {
                    const int sc = static_cast<int>(rng.next() % 15u) - 7;
                    blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(sc == 0 ? 3 : sc));
                }
                const uint16_t dh = f32_to_f16(0.003f + 0.001f * rng.uniform());
                std::memcpy(blk + 208, &dh, 2);
            }
        }
    }
}

struct DevBuf {
    q4_dev_ops *ops = nullptr;
    void *      ptr = nullptr;
    DevBuf(q4_dev_ops *o, size_t n) : ops(o) { ptr = ops->alloc(0, n, q4_mem::device); }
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

void run_moe_and_head_mm_tests(q4_dev_ops *ops, const q4_launch &l, bool fast_only) {
    Rng           rng(0x61530001ull);
    const int32_t E        = 4096;
    const int32_t FF       = 2048;
    const int32_t n_expert = 8;
    const int32_t top_k    = 8;
    const int32_t H        = 64;
    const int     iters    = fast_only ? 4 : 30;
    const int     warmup   = fast_only ? 2 : 6;

    std::vector<float>   h_x(E), h_q(static_cast<size_t>(H) * 512);
    std::vector<int32_t> h_sel = {0, 1, 2, 3, 4, 5, 6, 7};
    for (auto &v : h_x) v = rng.normal();
    for (auto &v : h_q) v = rng.normal();

    DevBuf d_x(ops, h_x.size() * sizeof(float));
    DevBuf d_q(ops, h_q.size() * sizeof(float));
    DevBuf d_sel(ops, h_sel.size() * sizeof(int32_t));
    DevBuf d_gu0(ops, static_cast<size_t>(top_k) * FF * sizeof(float));
    DevBuf d_gu1(ops, static_cast<size_t>(top_k) * FF * sizeof(float));
    DevBuf d_pr0(ops, static_cast<size_t>(top_k) * FF * sizeof(float));
    DevBuf d_pr1(ops, static_cast<size_t>(top_k) * FF * sizeof(float));
    DevBuf d_hm0(ops, static_cast<size_t>(H) * 512 * sizeof(float));
    DevBuf d_hm1(ops, static_cast<size_t>(H) * 512 * sizeof(float));
    ops->copy(l, d_x.ptr, h_x.data(), h_x.size() * sizeof(float));
    ops->copy(l, d_q.ptr, h_q.data(), h_q.size() * sizeof(float));
    ops->copy(l, d_sel.ptr, h_sel.data(), h_sel.size() * sizeof(int32_t));
    ops->sync(l);

    const uint32_t types[4] = {q4::T_Q4_0, q4::T_Q4_K, q4::T_Q6_K, q4::T_Q8_0};
    for (uint32_t tp : types) {
        // 1) moe_gu_clamp (fused gate+up, 4096 -> 2048, top_k=8)
        {
            const uint64_t rb = row_bytes_of(tp, E);
            const uint64_t es = static_cast<uint64_t>(2 * FF) * rb;
            std::vector<uint8_t> h_w;
            fill_weights(tp, n_expert * 2 * FF, E, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            q4a_glm53 a{};
            a.op                = q4_glm53_moe_gu_clamp;
            a.T                 = 1;
            a.n_expert          = n_expert;
            a.top_k             = top_k;
            a.clamp_limit       = 7.0f;
            a.x                 = static_cast<const float *>(d_x.ptr);
            a.sel_idx           = static_cast<int32_t *>(d_sel.ptr);
            a.w_g.data          = static_cast<const uint8_t *>(d_w.ptr);
            a.w_g.type          = tp;
            a.w_g.n_in          = E;
            a.w_g.n_out         = 2 * FF;
            a.w_g.row_bytes     = rb;
            a.w_g.expert_stride = es;
            a.w_g.scale         = 1.0f;

            a.mode = 0;
            a.out  = static_cast<float *>(d_gu0.ptr);
            ops->glm53_ext(l, a);
            a.mode = 1;
            a.out  = static_cast<float *>(d_gu1.ptr);
            ops->glm53_ext(l, a);
            ops->sync(l);

            std::vector<float> y0(static_cast<size_t>(top_k) * FF), y1(y0.size());
            ops->copy(l, y0.data(), d_gu0.ptr, y0.size() * sizeof(float));
            ops->copy(l, y1.data(), d_gu1.ptr, y1.size() * sizeof(float));
            ops->sync(l);
            const double cos = cosine_sim(y0, y1);
            require(cos >= 0.999, std::string("moe_gu_clamp ") + type_name(tp) + " cos=" + std::to_string(cos));

            const double us    = bench_us(ops, l, [&] { ops->glm53_ext(l, a); }, warmup, iters);
            const double bytes = static_cast<double>(top_k) * static_cast<double>(es);
            const double gbps  = bytes / (us * 1e3);
            std::printf("[H29d] moe_gu_clamp %-4s (4096->2048, k=8): cos=%.6f  time=%6.2f us  BW=%6.2f GB/s\n",
                        type_name(tp), cos, us, gbps);
        }

        // 2) moe_proj (4096 -> 2048, top_k=8)
        {
            const uint64_t rb = row_bytes_of(tp, E);
            const uint64_t es = static_cast<uint64_t>(FF) * rb;
            std::vector<uint8_t> h_w;
            fill_weights(tp, n_expert * FF, E, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            q4a_glm53 a{};
            a.op                = q4_glm53_moe_proj;
            a.T                 = 1;
            a.n_expert          = n_expert;
            a.top_k             = top_k;
            a.x                 = static_cast<const float *>(d_x.ptr);
            a.sel_idx           = static_cast<int32_t *>(d_sel.ptr);
            a.w_g.data          = static_cast<const uint8_t *>(d_w.ptr);
            a.w_g.type          = tp;
            a.w_g.n_in          = E;
            a.w_g.n_out         = FF;
            a.w_g.row_bytes     = rb;
            a.w_g.expert_stride = es;
            a.w_g.scale         = 1.0f;

            a.mode = 0;
            a.out  = static_cast<float *>(d_pr0.ptr);
            ops->glm53_ext(l, a);
            a.mode = 1;
            a.out  = static_cast<float *>(d_pr1.ptr);
            ops->glm53_ext(l, a);
            ops->sync(l);

            std::vector<float> y0(static_cast<size_t>(top_k) * FF), y1(y0.size());
            ops->copy(l, y0.data(), d_pr0.ptr, y0.size() * sizeof(float));
            ops->copy(l, y1.data(), d_pr1.ptr, y1.size() * sizeof(float));
            ops->sync(l);
            const double cos = cosine_sim(y0, y1);
            require(cos >= 0.999, std::string("moe_proj ") + type_name(tp) + " cos=" + std::to_string(cos));

            const double us    = bench_us(ops, l, [&] { ops->glm53_ext(l, a); }, warmup, iters);
            const double bytes = static_cast<double>(top_k) * static_cast<double>(es);
            const double gbps  = bytes / (us * 1e3);
            std::printf("[H29d] moe_proj     %-4s (4096->2048, k=8): cos=%.6f  time=%6.2f us  BW=%6.2f GB/s\n",
                        type_name(tp), cos, us, gbps);
        }

        // 3) head_mm k_b (64x [256->512]) and v_b (64x [512->256])
        struct HmShape { const char *name; int32_t ni; int32_t no; };
        const HmShape shapes[2] = {{"head_mm_kb", 256, 512}, {"head_mm_vb", 512, 256}};
        for (const auto &sh : shapes) {
            const uint64_t rb = row_bytes_of(tp, sh.ni);
            const uint64_t es = static_cast<uint64_t>(sh.no) * rb;
            std::vector<uint8_t> h_w;
            fill_weights(tp, H * sh.no, sh.ni, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            q4a_glm53 a{};
            a.op                = q4_glm53_head_mm;
            a.T                 = 1;
            a.H                 = H;
            a.ldx_h             = sh.ni;
            a.ldy_h             = sh.no;
            a.x                 = static_cast<const float *>(d_q.ptr);
            a.w_g.data          = static_cast<const uint8_t *>(d_w.ptr);
            a.w_g.type          = tp;
            a.w_g.n_in          = sh.ni;
            a.w_g.n_out         = sh.no;
            a.w_g.row_bytes     = rb;
            a.w_g.expert_stride = es;
            a.w_g.scale         = 1.0f;

            a.mode = 0;
            a.out  = static_cast<float *>(d_hm0.ptr);
            ops->glm53_ext(l, a);
            a.mode = 1;
            a.out  = static_cast<float *>(d_hm1.ptr);
            ops->glm53_ext(l, a);
            ops->sync(l);

            std::vector<float> y0(static_cast<size_t>(H) * sh.no), y1(y0.size());
            ops->copy(l, y0.data(), d_hm0.ptr, y0.size() * sizeof(float));
            ops->copy(l, y1.data(), d_hm1.ptr, y1.size() * sizeof(float));
            ops->sync(l);
            const double cos = cosine_sim(y0, y1);
            require(cos >= 0.999, std::string(sh.name) + " " + type_name(tp) + " cos=" + std::to_string(cos));

            const double us    = bench_us(ops, l, [&] { ops->glm53_ext(l, a); }, warmup, iters);
            const double bytes = static_cast<double>(H) * static_cast<double>(es);
            const double gbps  = bytes / (us * 1e3);
            std::printf("[H29d] %-12s %-4s (64x %3d->%3d): cos=%.6f  time=%6.2f us  BW=%6.2f GB/s\n",
                        sh.name, type_name(tp), sh.ni, sh.no, cos, us, gbps);
        }
    }
}

void run_dsa_select_and_mla_tests(q4_dev_ops *ops, const q4_launch &l, bool fast_only) {
    Rng           rng(0x61530002ull);
    const int32_t n_pools   = 8192;
    const int32_t top_pools = 512;
    const int32_t KPOOL     = 4;
    const int32_t n_sel     = top_pools * KPOOL + (KPOOL - 1);  // 2051
    const int     iters     = fast_only ? 4 : 30;
    const int     warmup    = fast_only ? 2 : 6;

    // 4) dsa_select bit-exactness across 4 distributions (N=8192 pools = 32K ctx, top_pools=512, KPOOL=4, tail=1)
    {
        DevBuf d_sc(ops, static_cast<size_t>(n_pools) * sizeof(float));
        DevBuf d_sel(ops, static_cast<size_t>(n_sel) * sizeof(int32_t));

        auto verify_select = [&](const char *tag, const std::vector<float> &scores, int32_t pos) {
            ops->copy(l, d_sc.ptr, scores.data(), scores.size() * sizeof(float));
            ops->sync(l);

            q4a_glm53 sl{};
            sl.op          = q4_glm53_dsa_select;
            sl.T           = 1;
            sl.pos0        = pos;
            sl.KPOOL       = KPOOL;
            sl.n_pools     = n_pools;
            sl.top_pools   = top_pools;
            sl.n_sel       = n_sel;
            sl.select_tail = 1;
            sl.scores      = static_cast<float *>(d_sc.ptr);
            sl.sel_idx     = static_cast<int32_t *>(d_sel.ptr);

            const double us = bench_us(ops, l, [&] { ops->glm53_ext(l, sl); }, warmup, iters);
            std::vector<int32_t> gpu_sel(n_sel);
            ops->copy(l, gpu_sel.data(), d_sel.ptr, gpu_sel.size() * sizeof(int32_t));
            ops->sync(l);

            const int32_t n_vis = (pos + 1) / KPOOL;
            const int32_t vis   = std::min(n_vis, n_pools);
            std::vector<std::pair<float, int32_t>> items;
            items.reserve(vis);
            for (int32_t p = 0; p < vis; ++p) {
                float v = scores[p];
                if (!std::isfinite(v)) v = -3.402823466e+38f;
                if (v == 0.0f) v = 0.0f;
                items.emplace_back(v, p);
            }
            std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int32_t> ref_sel(n_sel, -1);
            const int32_t take = std::min(top_pools, vis);
            for (int32_t r = 0; r < take; ++r) {
                const int32_t p = items[r].second;
                for (int32_t m = 0; m < KPOOL; ++m) {
                    const int32_t slot = r * KPOOL + m;
                    if (slot < n_sel) ref_sel[slot] = p * KPOOL + m;
                }
            }
            for (int32_t m = 0; m < KPOOL - 1; ++m) {
                const int32_t cell = n_vis * KPOOL + m;
                const int32_t slot = top_pools * KPOOL + m;
                if (cell <= pos && slot < n_sel) ref_sel[slot] = cell;
            }
            for (int32_t s = 0; s < n_sel; ++s) {
                require(gpu_sel[s] == ref_sel[s],
                        std::string("dsa_select ") + tag + " mismatch at s=" + std::to_string(s) + " gpu=" +
                            std::to_string(gpu_sel[s]) + " ref=" + std::to_string(ref_sel[s]));
            }
            std::printf("[H29d] dsa_select   %-10s (vis=%d, top=%d): BIT-EXACT %d/%d  time=%6.2f us\n",
                        tag, vis, top_pools, n_sel, n_sel, us);
        };

        std::vector<float> sc_rand(n_pools), sc_ties(n_pools), sc_eq(n_pools, 1.0f), sc_edge(n_pools);
        for (int i = 0; i < n_pools; ++i) {
            sc_rand[i] = rng.normal() * 5.0f;
            sc_ties[i] = static_cast<float>(static_cast<int>(rng.next() % 13u) - 6);
            if (i % 17 == 0) sc_edge[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 11 == 0) sc_edge[i] = -0.0f;
            else if (i % 7 == 0) sc_edge[i] = +0.0f;
            else sc_edge[i] = -1.0f + 0.002f * (i % 200);
        }
        const int32_t pos = n_pools * KPOOL - 2;  // leaves 2 tail cells!
        verify_select("random", sc_rand, pos);
        verify_select("heavy_ties", sc_ties, pos);
        verify_select("all_equal", sc_eq, pos);
        verify_select("nan_zero", sc_edge, pos);
    }

    // 5) mla_attn FP16 vectorized 64-bit loads bit-exact vs FP32 (H=64, KVR=512, n_sel=2051)
    {
        const int32_t H   = 64;
        const int32_t KVR = 512;
        const int32_t cap = 4096;
        std::vector<float>    h_qa(static_cast<size_t>(H) * KVR), h_kv32(static_cast<size_t>(cap) * KVR);
        std::vector<uint16_t> h_kv16(h_kv32.size());
        std::vector<int32_t>  h_sel(n_sel);
        for (auto &v : h_qa) v = rng.normal() * 0.2f;
        for (size_t i = 0; i < h_kv32.size(); ++i) {
            h_kv16[i] = f32_to_f16(rng.normal() * 0.2f);
            h_kv32[i] = f16_to_f32(h_kv16[i]);
        }
        for (int i = 0; i < n_sel; ++i) h_sel[i] = (i < 2048) ? ((i * 2) % cap) : -1;

        DevBuf d_qa(ops, h_qa.size() * sizeof(float));
        DevBuf d_kv32(ops, h_kv32.size() * sizeof(float));
        DevBuf d_kv16(ops, h_kv16.size() * sizeof(uint16_t));
        DevBuf d_sel(ops, h_sel.size() * sizeof(int32_t));
        DevBuf d_o32(ops, h_qa.size() * sizeof(float));
        DevBuf d_o16(ops, h_qa.size() * sizeof(float));
        ops->copy(l, d_qa.ptr, h_qa.data(), h_qa.size() * sizeof(float));
        ops->copy(l, d_kv32.ptr, h_kv32.data(), h_kv32.size() * sizeof(float));
        ops->copy(l, d_kv16.ptr, h_kv16.data(), h_kv16.size() * sizeof(uint16_t));
        ops->copy(l, d_sel.ptr, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->sync(l);

        q4a_glm53 ma{};
        ma.op         = q4_glm53_mla_attn;
        ma.mode       = 1;  // Fast 4-warp coalesced MLA path (PR #110 gates fast path on mode == 1).
        ma.T          = 1;
        ma.H          = H;
        ma.DK         = 256;
        ma.KVR        = KVR;
        ma.n_sel      = n_sel;
        ma.kv_cap     = cap;
        ma.attn_scale = 1.0f / std::sqrt(256.0f);
        ma.x          = static_cast<const float *>(d_qa.ptr);
        ma.sel_idx    = static_cast<int32_t *>(d_sel.ptr);

        ma.kv_fmt = 0;
        ma.state  = static_cast<float *>(d_kv32.ptr);
        ma.out    = static_cast<float *>(d_o32.ptr);
        const double us32 = bench_us(ops, l, [&] { ops->glm53_ext(l, ma); }, warmup, iters);

        ma.kv_fmt = 1;
        ma.state  = static_cast<float *>(d_kv16.ptr);
        ma.out    = static_cast<float *>(d_o16.ptr);
        const double us16 = bench_us(ops, l, [&] { ops->glm53_ext(l, ma); }, warmup, iters);

        std::vector<float> o32(h_qa.size()), o16(h_qa.size());
        ops->copy(l, o32.data(), d_o32.ptr, o32.size() * sizeof(float));
        ops->copy(l, o16.data(), d_o16.ptr, o16.size() * sizeof(float));
        ops->sync(l);
        float max_diff = 0.0f;
        for (size_t i = 0; i < o32.size(); ++i) max_diff = std::max(max_diff, std::fabs(o32[i] - o16[i]));
        // Also verify head 0 against exact CPU 2-pass softmax
        std::vector<float> sc(n_sel, -1e38f);
        float max_s = -1e38f;
        for (int s = 0; s < n_sel; ++s) {
            const int c = h_sel[s];
            if (c < 0 || c >= cap) continue;
            double dot = 0.0;
            for (int r = 0; r < KVR; ++r) dot += static_cast<double>(h_qa[r]) * h_kv32[static_cast<size_t>(c) * KVR + r];
            sc[s] = static_cast<float>(dot) * ma.attn_scale;
            max_s = std::max(max_s, sc[s]);
        }
        std::vector<double> acc(KVR, 0.0);
        double den = 0.0;
        for (int s = 0; s < n_sel; ++s) {
            const int c = h_sel[s];
            if (c < 0 || c >= cap) continue;
            const double w = std::exp(static_cast<double>(sc[s] - max_s));
            den += w;
            for (int r = 0; r < KVR; ++r) acc[r] += w * h_kv32[static_cast<size_t>(c) * KVR + r];
        }
        float max_diff_cpu = 0.0f;
        for (int r = 0; r < KVR; ++r) max_diff_cpu = std::max(max_diff_cpu, std::fabs(o32[r] - static_cast<float>(acc[r] / den)));
        require(max_diff == 0.0f, "mla_attn FP16 vs FP32 not bit-exact: " + std::to_string(max_diff));
        require(max_diff_cpu < 1e-5f, "mla_attn vs cpu max_diff=" + std::to_string(max_diff_cpu));
        std::printf("[H29d] mla_attn     FP16 (H=64, KVR=512, sel=2048): max_diff=%.2e (f16=%.2e)  f32=%6.2f us  f16=%6.2f us\n",
                    max_diff_cpu, max_diff, us32, us16);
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
        const bool fast_only = (std::getenv("MAYA_H29D_FAST_ONLY") != nullptr);

        q4::gpu_backend_options opts{};
        opts.devices = {dev_idx};
        auto ops     = q4::open_backend(gpu_ops, opts);
        const q4_dev_info info = ops->info(0);
        q4_launch         l{};
        l.dev       = 0;
        l.queue     = q4_queue_compute;
        l.mode.fast = true;
        ops->reserve_fast(0, 65536u);

        std::printf("=== H29d GLM-5.3-Flash Real-Shape Speed & Parity Suite (dev=%d: %s [%s]) ===\n",
                    dev_idx, info.name.c_str(), info.arch.c_str());
        run_moe_and_head_mm_tests(ops.get(), l, fast_only);
        run_dsa_select_and_mla_tests(ops.get(), l, fast_only);
        std::printf("=== H29d GLM-5.3-Flash ALL PASS ===\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
