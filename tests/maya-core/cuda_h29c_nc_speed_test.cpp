// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// H29c: NemoChonk (Mistral 5 Nano) real-shape GPU speed & parity verification:
//   1. q4_nc_moe_w1_sqrelu (MXFP4, Q4_K, Q8_0; EL=768 -> EFF=4096, top_k=16, T=1 & T=4 verify)
//   2. q4_nc_moe_w2_accum  (MXFP4, Q4_K, Q8_0; EFF=4096 -> EL=768, top_k=16, T=1 & T=4 verify)
//   3. q4_nc_dsa_score fast SMEM exact-FP32 (IH=4, ID=128, n_kv=16384, FP16 & FP32)
//   4. q4_nc_dsa_topk O(N) 3-pass radix + parallel 2048-wide bitonic sort (random, ties, all-equal, NaN/-0/+0)
//   5. q4_nc_dsa_attn 4-warp zero-barrier online softmax (H=32, KVH=1, D=256, K=2048, FP16 & FP32)
#include "gpu/q4a_nc.h"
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
    if (!cond) throw std::runtime_error("q4_test_h29c_nc_speed FAIL: " + msg);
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
        case q4::T_MXFP4: return static_cast<uint64_t>(n_in / 32) * 17ull;
        case q4::T_Q4_K:  return static_cast<uint64_t>(n_in / 256) * 144ull;
        case q4::T_Q8_0:  return static_cast<uint64_t>(n_in / 32) * 34ull;
        default: throw std::runtime_error("unsupported quant type");
    }
}

const char *type_name(uint32_t type) {
    if (type == q4::T_MXFP4) return "MXFP4";
    if (type == q4::T_Q4_K)  return "Q4_K";
    if (type == q4::T_Q8_0)  return "Q8_0";
    return "?";
}

void fill_weights(uint32_t type, int32_t n_rows, int32_t n_in, Rng &rng, std::vector<uint8_t> &out) {
    const uint64_t rb = row_bytes_of(type, n_in);
    out.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(rb), 0u);
    std::vector<float> tmp(static_cast<size_t>(n_in));
    for (int32_t r = 0; r < n_rows; ++r) {
        uint8_t *dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        if (type == q4::T_MXFP4) {
            for (int32_t b = 0; b < n_in / 32; ++b) {
                uint8_t *blk = dst + static_cast<size_t>(b) * 17u;
                blk[0]       = static_cast<uint8_t>(122u + (rng.next() & 3u));  // E8M0 scale ~ 2^-5 .. 2^-2
                for (int i = 0; i < 16; ++i) blk[1 + i] = static_cast<uint8_t>(rng.next() & 0xffu);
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
        } else {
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

void dequant_row_f32(uint32_t type, const uint8_t *row, int32_t n_in, std::vector<float> &out) {
    static constexpr int8_t kTwiceE2M1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    out.assign(static_cast<size_t>(n_in), 0.0f);
    if (type == q4::T_MXFP4) {
        for (int32_t b = 0; b < n_in / 32; ++b) {
            const uint8_t *blk = row + static_cast<size_t>(b) * 17u;
            const uint32_t u   = (blk[0] >= 2u) ? (static_cast<uint32_t>(blk[0] - 1u) << 23) : 0u;
            float          d   = 0.0f;
            std::memcpy(&d, &u, 4);
            for (int i = 0; i < 16; ++i) {
                out[b * 32 + i]      = static_cast<float>(kTwiceE2M1[blk[1 + i] & 15u]) * d;
                out[b * 32 + 16 + i] = static_cast<float>(kTwiceE2M1[blk[1 + i] >> 4]) * d;
            }
        }
    } else if (type == q4::T_Q8_0) {
        for (int32_t b = 0; b < n_in / 32; ++b) {
            const uint8_t *blk = row + static_cast<size_t>(b) * 34u;
            uint16_t       dh  = 0;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = static_cast<float>(static_cast<int8_t>(blk[2 + i])) * d;
        }
    } else {
        for (int32_t b = 0; b < n_in / 256; ++b) {
            const uint8_t *blk = row + static_cast<size_t>(b) * 144u;
            uint16_t       dh = 0, dmh = 0;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&dmh, blk + 2, 2);
            const float    d    = f16_to_f32(dh);
            const float    dmin = f16_to_f32(dmh);
            const uint8_t *sc   = blk + 4;
            const uint8_t *qs   = blk + 16;
            for (int jb = 0; jb < 8; ++jb) {
                int s = 0, mn = 0;
                if (jb < 4) {
                    s  = sc[jb] & 63;
                    mn = sc[jb + 4] & 63;
                } else {
                    s  = (sc[jb + 4] & 0x0f) | ((sc[jb - 4] >> 6) << 4);
                    mn = (sc[jb + 4] >> 4) | ((sc[jb] >> 6) << 4);
                }
                const float    ds = d * static_cast<float>(s);
                const float    dm = dmin * static_cast<float>(mn);
                const uint8_t *q  = qs + 32 * (jb >> 1);
                const int      sh = (jb & 1) << 2;
                for (int i = 0; i < 32; ++i) {
                    out[b * 256 + jb * 32 + i] = ds * static_cast<float>((q[i] >> sh) & 15u) - dm;
                }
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

void run_moe_tests(q4_dev_ops *ops, const q4_launch &l, bool fast_only) {
    Rng           rng(0x5C000001ull);
    const int32_t EL       = 768;
    const int32_t EFF      = 4096;
    const int32_t n_expert = 16;
    const int32_t top_k    = 16;
    const float   clamp_s  = 7.0f;
    const int     iters    = fast_only ? 4 : 30;
    const int     warmup   = fast_only ? 2 : 6;

    std::vector<float>   h_x(static_cast<size_t>(4) * EL);
    std::vector<float>   h_h1(static_cast<size_t>(4) * top_k * EFF);
    std::vector<float>   h_wts(static_cast<size_t>(4) * top_k);
    std::vector<int32_t> h_sel(static_cast<size_t>(4) * top_k);
    for (auto &v : h_x) v = rng.normal();
    for (size_t i = 0; i < h_h1.size(); ++i) {
        const float v = rng.normal();
        h_h1[i]       = (v > 0.0f) ? (v * v) : 0.0f;  // realistic ~50% sparse squared-ReLU activations
    }
    for (int t = 0; t < 4; ++t) {
        for (int k = 0; k < top_k; ++k) {
            h_sel[static_cast<size_t>(t) * top_k + k] = (k + t) % n_expert;
            h_wts[static_cast<size_t>(t) * top_k + k] = 0.05f + 0.01f * k;
        }
    }

    DevBuf d_x(ops, h_x.size() * sizeof(float));
    DevBuf d_h1(ops, h_h1.size() * sizeof(float));
    DevBuf d_wts(ops, h_wts.size() * sizeof(float));
    DevBuf d_sel(ops, h_sel.size() * sizeof(int32_t));
    DevBuf d_out1(ops, static_cast<size_t>(4) * top_k * EFF * sizeof(float));
    DevBuf d_out2(ops, static_cast<size_t>(4) * EL * sizeof(float));

    ops->copy(l, d_x.ptr, h_x.data(), h_x.size() * sizeof(float));
    ops->copy(l, d_h1.ptr, h_h1.data(), h_h1.size() * sizeof(float));
    ops->copy(l, d_wts.ptr, h_wts.data(), h_wts.size() * sizeof(float));
    ops->copy(l, d_sel.ptr, h_sel.data(), h_sel.size() * sizeof(int32_t));
    ops->sync(l);

    const uint32_t types[3] = {q4::T_MXFP4, q4::T_Q4_K, q4::T_Q8_0};
    for (uint32_t tp : types) {
        // 1) w1_sqrelu: EL=768 -> EFF=4096, top_k=16 (T=1 decode and T=4 verify)
        {
            const uint64_t rb = row_bytes_of(tp, EL);
            const uint64_t es = static_cast<uint64_t>(EFF) * rb;
            std::vector<uint8_t> h_w;
            fill_weights(tp, n_expert * EFF, EL, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            for (int32_t T : {1, 4}) {
                q4a_nc a{};
                a.op                = q4_nc_moe_w1_sqrelu;
                a.T                 = T;
                a.n_expert          = n_expert;
                a.top_k             = top_k;
                a.clamp_scale       = clamp_s;
                a.x                 = static_cast<const float *>(d_x.ptr);
                a.sel_idx           = static_cast<int32_t *>(d_sel.ptr);
                a.out               = static_cast<float *>(d_out1.ptr);
                a.w_d.data          = static_cast<const uint8_t *>(d_w.ptr);
                a.w_d.type          = tp;
                a.w_d.n_in          = EL;
                a.w_d.n_out         = EFF;
                a.w_d.row_bytes     = rb;
                a.w_d.expert_stride = es;
                a.w_d.scale         = 1.0f;

                const double us = bench_us(ops, l, [&] { ops->nc_ext(l, a); }, warmup, iters);
                std::vector<float> y_gpu(static_cast<size_t>(T) * top_k * EFF);
                ops->copy(l, y_gpu.data(), d_out1.ptr, y_gpu.size() * sizeof(float));
                ops->sync(l);

                // CPU exact parity check on first 2 experts of token 0 (and last token if T=4)
                std::vector<float> ref_sub, gpu_sub, wf;
                for (int32_t t = 0; t < T; t += (T == 4 ? 3 : 1)) {
                    for (int k = 0; k < 2; ++k) {
                        const int e = h_sel[static_cast<size_t>(t) * top_k + k];
                        for (int r = 0; r < 256; ++r) {
                            dequant_row_f32(tp, h_w.data() + static_cast<size_t>(e) * es + static_cast<size_t>(r) * rb, EL, wf);
                            double dot = 0.0;
                            for (int c = 0; c < EL; ++c) dot += static_cast<double>(wf[c]) * h_x[static_cast<size_t>(t) * EL + c];
                            float y = 0.0f;
                            if (dot > 0.0) {
                                const double u = clamp_s * std::tanh(dot / clamp_s);
                                y              = static_cast<float>(u * u);
                            }
                            ref_sub.push_back(y);
                            gpu_sub.push_back(y_gpu[(static_cast<size_t>(t) * top_k + k) * EFF + r]);
                        }
                    }
                }
                const double cos   = cosine_sim(ref_sub, gpu_sub);
                require(cos >= 0.999, std::string("w1_sqrelu ") + type_name(tp) + " T=" + std::to_string(T) + " cos=" + std::to_string(cos));
                const double bytes = static_cast<double>(T) * static_cast<double>(top_k) * static_cast<double>(es);
                const double gbps  = bytes / (us * 1e3);
                std::printf("[H29c] moe_w1_sqrelu %-5s T=%d (768->4096, k=16): cos=%.6f  time=%6.2f us  BW=%6.2f GB/s\n",
                            type_name(tp), T, cos, us, gbps);
            }
        }

        // 2) w2_accum: EFF=4096 -> EL=768, top_k=16 (T=1 decode and T=4 verify)
        {
            const uint64_t rb = row_bytes_of(tp, EFF);
            const uint64_t es = static_cast<uint64_t>(EL) * rb;
            std::vector<uint8_t> h_w;
            fill_weights(tp, n_expert * EL, EFF, rng, h_w);
            DevBuf d_w(ops, h_w.size());
            ops->copy(l, d_w.ptr, h_w.data(), h_w.size());
            ops->sync(l);

            for (int32_t T : {1, 4}) {
                q4a_nc a{};
                a.op                = q4_nc_moe_w2_accum;
                a.T                 = T;
                a.n_expert          = n_expert;
                a.top_k             = top_k;
                a.x                 = static_cast<const float *>(d_h1.ptr);
                a.sel_idx           = static_cast<int32_t *>(d_sel.ptr);
                a.scores            = static_cast<float *>(d_wts.ptr);
                a.out               = static_cast<float *>(d_out2.ptr);
                a.w_d.data          = static_cast<const uint8_t *>(d_w.ptr);
                a.w_d.type          = tp;
                a.w_d.n_in          = EFF;
                a.w_d.n_out         = EL;
                a.w_d.row_bytes     = rb;
                a.w_d.expert_stride = es;
                a.w_d.scale         = 1.0f;

                const double us = bench_us(ops, l, [&] { ops->nc_ext(l, a); }, warmup, iters);
                std::vector<float> y_gpu(static_cast<size_t>(T) * EL);
                ops->copy(l, y_gpu.data(), d_out2.ptr, y_gpu.size() * sizeof(float));
                ops->sync(l);

                std::vector<float> ref_sub, gpu_sub, wf;
                for (int32_t t = 0; t < T; t += (T == 4 ? 3 : 1)) {
                    for (int r = 0; r < 64; ++r) {
                        double tot = 0.0;
                        for (int k = 0; k < top_k; ++k) {
                            const size_t slot = static_cast<size_t>(t) * top_k + k;
                            const int    e    = h_sel[slot];
                            dequant_row_f32(tp, h_w.data() + static_cast<size_t>(e) * es + static_cast<size_t>(r) * rb, EFF, wf);
                            double dot = 0.0;
                            for (int c = 0; c < EFF; ++c) dot += static_cast<double>(wf[c]) * h_h1[slot * EFF + c];
                            tot += static_cast<double>(h_wts[slot]) * dot;
                        }
                        ref_sub.push_back(static_cast<float>(tot));
                        gpu_sub.push_back(y_gpu[static_cast<size_t>(t) * EL + r]);
                    }
                }
                const double cos   = cosine_sim(ref_sub, gpu_sub);
                require(cos >= 0.999, std::string("w2_accum ") + type_name(tp) + " T=" + std::to_string(T) + " cos=" + std::to_string(cos));
                const double bytes = static_cast<double>(T) * static_cast<double>(top_k) * static_cast<double>(es);
                const double gbps  = bytes / (us * 1e3);
                std::printf("[H29c] moe_w2_accum  %-5s T=%d (4096->768, k=16): cos=%.6f  time=%6.2f us  BW=%6.2f GB/s\n",
                            type_name(tp), T, cos, us, gbps);
            }
        }
    }
}

void run_dsa_tests(q4_dev_ops *ops, const q4_launch &l, bool fast_only) {
    Rng           rng(0x5C000002ull);
    const int32_t IH     = 4;
    const int32_t ID     = 128;
    const int32_t n_kv   = 16384;
    const int32_t top_k  = 2048;
    const int     iters  = fast_only ? 4 : 30;
    const int     warmup = fast_only ? 2 : 6;

    // 3) dsa_score (FP16 & FP32)
    {
        std::vector<float>    h_qt(static_cast<size_t>(IH) * ID), h_qw(IH), h_k32(static_cast<size_t>(n_kv) * ID);
        std::vector<uint16_t> h_k16(static_cast<size_t>(n_kv) * ID);
        for (auto &v : h_qt) v = rng.normal() * 0.4f;
        for (auto &v : h_qw) v = 0.3f + 0.5f * rng.uniform();
        for (size_t i = 0; i < h_k32.size(); ++i) {
            const float v = rng.normal() * 0.4f;
            h_k16[i]      = f32_to_f16(v);
            h_k32[i]      = f16_to_f32(h_k16[i]);
        }
        DevBuf d_qt(ops, h_qt.size() * sizeof(float));
        DevBuf d_qw(ops, h_qw.size() * sizeof(float));
        DevBuf d_k32(ops, h_k32.size() * sizeof(float));
        DevBuf d_k16(ops, h_k16.size() * sizeof(uint16_t));
        DevBuf d_sc32(ops, static_cast<size_t>(n_kv) * sizeof(float));
        DevBuf d_sc16(ops, static_cast<size_t>(n_kv) * sizeof(float));
        ops->copy(l, d_qt.ptr, h_qt.data(), h_qt.size() * sizeof(float));
        ops->copy(l, d_qw.ptr, h_qw.data(), h_qw.size() * sizeof(float));
        ops->copy(l, d_k32.ptr, h_k32.data(), h_k32.size() * sizeof(float));
        ops->copy(l, d_k16.ptr, h_k16.data(), h_k16.size() * sizeof(uint16_t));
        ops->sync(l);

        q4a_nc s{};
        s.op     = q4_nc_dsa_score;
        s.T      = 1;
        s.IH     = IH;
        s.ID     = ID;
        s.pos0   = n_kv - 1;
        s.kv_cap = n_kv;
        s.x4     = static_cast<const float *>(d_qw.ptr);
        s.x5     = static_cast<const float *>(d_qt.ptr);

        s.kv_fmt = 0;
        s.state3 = static_cast<float *>(d_k32.ptr);
        s.scores = static_cast<float *>(d_sc32.ptr);
        const double us32 = bench_us(ops, l, [&] { ops->nc_ext(l, s); }, warmup, iters);

        s.kv_fmt = 1;
        s.state3 = static_cast<float *>(d_k16.ptr);
        s.scores = static_cast<float *>(d_sc16.ptr);
        const double us16 = bench_us(ops, l, [&] { ops->nc_ext(l, s); }, warmup, iters);

        std::vector<float> g32(n_kv), g16(n_kv);
        ops->copy(l, g32.data(), d_sc32.ptr, g32.size() * sizeof(float));
        ops->copy(l, g16.data(), d_sc16.ptr, g16.size() * sizeof(float));
        ops->sync(l);
        const float idx_scale = 1.0f / (std::sqrt(static_cast<float>(ID)) * std::sqrt(static_cast<float>(IH)));
        float max_diff = 0.0f;
        for (int j = 0; j < 512; ++j) {
            float tot = 0.0f;
            for (int ih = 0; ih < IH; ++ih) {
                float dot = 0.0f;
                for (int d = 0; d < ID; ++d) dot += h_qt[static_cast<size_t>(ih) * ID + d] * h_k32[static_cast<size_t>(j) * ID + d];
                if (dot > 0.0f) tot += h_qw[ih] * idx_scale * dot;
            }
            max_diff = std::max(max_diff, std::fabs(g32[j] - tot));
            max_diff = std::max(max_diff, std::fabs(g16[j] - tot));
        }
        require(max_diff < 1e-4f, "dsa_score max_diff=" + std::to_string(max_diff));
        std::printf("[H29c] dsa_score     (IH=4, ID=128, N=16384): max_diff=%.2e  f32=%5.2f us  f16=%5.2f us\n",
                    max_diff, us32, us16);
    }

    // 4) dsa_topk bit-exactness across 4 tricky distributions (N=16384, K=2048)
    {
        DevBuf d_sc(ops, static_cast<size_t>(n_kv) * sizeof(float));
        DevBuf d_out(ops, static_cast<size_t>(top_k) * sizeof(int32_t));

        auto verify_topk = [&](const char *tag, const std::vector<float> &scores) {
            ops->copy(l, d_sc.ptr, scores.data(), scores.size() * sizeof(float));
            ops->sync(l);
            q4a_nc tk{};
            tk.op      = q4_nc_dsa_topk;
            tk.T       = 1;
            tk.pos0    = n_kv - 1;
            tk.kv_cap  = n_kv;
            tk.top_k   = top_k;
            tk.scores  = static_cast<float *>(d_sc.ptr);
            tk.sel_idx = static_cast<int32_t *>(d_out.ptr);
            const double us = bench_us(ops, l, [&] { ops->nc_ext(l, tk); }, warmup, iters);
            std::vector<int32_t> gpu_sel(top_k);
            ops->copy(l, gpu_sel.data(), d_out.ptr, gpu_sel.size() * sizeof(int32_t));
            ops->sync(l);

            std::vector<std::pair<float, int32_t>> items;
            items.reserve(n_kv);
            for (int32_t j = 0; j < n_kv; ++j) {
                float v = scores[j];
                if (!std::isfinite(v) || v < -1.0e38f) v = -1.0e38f;
                if (v == 0.0f) v = 0.0f;
                items.emplace_back(v, j);
            }
            std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            std::vector<int32_t> ref_sel(top_k);
            for (int32_t r = 0; r < top_k; ++r) ref_sel[r] = items[r].second;
            std::sort(ref_sel.begin(), ref_sel.end());
            for (int32_t r = 0; r < top_k; ++r) {
                require(gpu_sel[r] == ref_sel[r],
                        std::string("dsa_topk ") + tag + " mismatch at r=" + std::to_string(r) + " gpu=" +
                            std::to_string(gpu_sel[r]) + " ref=" + std::to_string(ref_sel[r]));
            }
            std::printf("[H29c] dsa_topk      %-10s (N=16384, K=2048): BIT-EXACT 2048/2048  time=%6.2f us\n", tag, us);
        };

        std::vector<float> sc_rand(n_kv), sc_ties(n_kv), sc_eq(n_kv, 0.5f), sc_edge(n_kv);
        for (int i = 0; i < n_kv; ++i) {
            sc_rand[i] = rng.normal() * 5.0f;
            sc_ties[i] = static_cast<float>(static_cast<int>(rng.next() % 11u) - 5);
            if (i % 13 == 0) sc_edge[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i % 11 == 0) sc_edge[i] = -std::numeric_limits<float>::infinity();
            else if (i % 7 == 0) sc_edge[i] = -0.0f;
            else if (i % 5 == 0) sc_edge[i] = +0.0f;
            else sc_edge[i] = -0.25f + 0.001f * (i % 100);
        }
        verify_topk("random", sc_rand);
        verify_topk("heavy_ties", sc_ties);
        verify_topk("all_equal", sc_eq);
        verify_topk("nan_zero", sc_edge);
    }

    // 5) dsa_attn 4-warp zero-barrier online softmax (H=32, KVH=1, D=256, K=2048, FP16 & FP32)
    {
        const int32_t H     = 32;
        const int32_t KVH   = 1;
        const int32_t D     = 256;
        const int32_t cap   = 4096;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(D));

        std::vector<float>    h_q(static_cast<size_t>(H) * D), h_k32(static_cast<size_t>(cap) * D), h_v32(static_cast<size_t>(cap) * D);
        std::vector<uint16_t> h_k16(h_k32.size()), h_v16(h_v32.size());
        std::vector<int32_t>  h_sel(top_k);
        for (auto &v : h_q) v = rng.normal() * 0.25f;
        for (size_t i = 0; i < h_k32.size(); ++i) {
            h_k16[i] = f32_to_f16(rng.normal() * 0.25f);
            h_v16[i] = f32_to_f16(rng.normal() * 0.25f);
            h_k32[i] = f16_to_f32(h_k16[i]);
            h_v32[i] = f16_to_f32(h_v16[i]);
        }
        for (int i = 0; i < top_k; ++i) h_sel[i] = (i * 2) % cap;

        DevBuf d_q(ops, h_q.size() * sizeof(float));
        DevBuf d_k32(ops, h_k32.size() * sizeof(float));
        DevBuf d_v32(ops, h_v32.size() * sizeof(float));
        DevBuf d_k16(ops, h_k16.size() * sizeof(uint16_t));
        DevBuf d_v16(ops, h_v16.size() * sizeof(uint16_t));
        DevBuf d_sel(ops, h_sel.size() * sizeof(int32_t));
        DevBuf d_o32(ops, h_q.size() * sizeof(float));
        DevBuf d_o16(ops, h_q.size() * sizeof(float));
        ops->copy(l, d_q.ptr, h_q.data(), h_q.size() * sizeof(float));
        ops->copy(l, d_k32.ptr, h_k32.data(), h_k32.size() * sizeof(float));
        ops->copy(l, d_v32.ptr, h_v32.data(), h_v32.size() * sizeof(float));
        ops->copy(l, d_k16.ptr, h_k16.data(), h_k16.size() * sizeof(uint16_t));
        ops->copy(l, d_v16.ptr, h_v16.data(), h_v16.size() * sizeof(uint16_t));
        ops->copy(l, d_sel.ptr, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->sync(l);

        q4a_nc a{};
        a.op         = q4_nc_dsa_attn;
        a.T          = 1;
        a.H          = H;
        a.KVH        = KVH;
        a.D          = D;
        a.pos0       = cap - 1;
        a.top_k      = top_k;
        a.attn_scale = scale;
        a.x          = static_cast<const float *>(d_q.ptr);
        a.sel_idx    = static_cast<int32_t *>(d_sel.ptr);

        a.kv_fmt = 0;
        a.state  = static_cast<float *>(d_k32.ptr);
        a.state2 = static_cast<float *>(d_v32.ptr);
        a.out    = static_cast<float *>(d_o32.ptr);
        const double us32 = bench_us(ops, l, [&] { ops->nc_ext(l, a); }, warmup, iters);

        a.kv_fmt = 1;
        a.state  = static_cast<float *>(d_k16.ptr);
        a.state2 = static_cast<float *>(d_v16.ptr);
        a.out    = static_cast<float *>(d_o16.ptr);
        const double us16 = bench_us(ops, l, [&] { ops->nc_ext(l, a); }, warmup, iters);

        std::vector<float> o32(h_q.size()), o16(h_q.size());
        ops->copy(l, o32.data(), d_o32.ptr, o32.size() * sizeof(float));
        ops->copy(l, o16.data(), d_o16.ptr, o16.size() * sizeof(float));
        ops->sync(l);

        float max_diff_f16 = 0.0f;
        for (size_t i = 0; i < o32.size(); ++i) max_diff_f16 = std::max(max_diff_f16, std::fabs(o32[i] - o16[i]));
        // Also verify head 0 against exact CPU 2-pass softmax
        std::vector<float> sc(top_k);
        float max_s = -1e38f;
        for (int ki = 0; ki < top_k; ++ki) {
            const int j = h_sel[ki];
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += static_cast<double>(h_q[d]) * h_k32[static_cast<size_t>(j) * D + d];
            sc[ki] = static_cast<float>(dot) * scale;
            max_s  = std::max(max_s, sc[ki]);
        }
        std::vector<double> acc(D, 0.0);
        double den = 0.0;
        for (int ki = 0; ki < top_k; ++ki) {
            const double w = std::exp(static_cast<double>(sc[ki] - max_s));
            den += w;
            const int j = h_sel[ki];
            for (int d = 0; d < D; ++d) acc[d] += w * h_v32[static_cast<size_t>(j) * D + d];
        }
        float max_diff_cpu = 0.0f;
        for (int d = 0; d < D; ++d) max_diff_cpu = std::max(max_diff_cpu, std::fabs(o32[d] - static_cast<float>(acc[d] / den)));
        require(max_diff_f16 < 1e-5f, "dsa_attn f16 vs f32 max_diff=" + std::to_string(max_diff_f16));
        require(max_diff_cpu < 1e-5f, "dsa_attn vs cpu max_diff=" + std::to_string(max_diff_cpu));
        std::printf("[H29c] dsa_attn      (H=32, D=256, K=2048): max_diff=%.2e (f16=%.2e)  f32=%6.2f us  f16=%6.2f us\n",
                    max_diff_cpu, max_diff_f16, us32, us16);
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
        const bool fast_only = (std::getenv("MAYA_H29C_FAST_ONLY") != nullptr);

        q4::gpu_backend_options opts{};
        opts.devices = {dev_idx};
        auto ops     = q4::open_backend(gpu_ops, opts);
        const q4_dev_info info = ops->info(0);
        q4_launch         l{};
        l.dev       = 0;
        l.queue     = q4_queue_compute;
        l.mode.fast = true;
        ops->reserve_fast(0, 65536u);

        std::printf("=== H29c NemoChonk Real-Shape Speed & Parity Suite (dev=%d: %s [%s]) ===\n",
                    dev_idx, info.name.c_str(), info.arch.c_str());
        run_moe_tests(ops.get(), l, fast_only);
        run_dsa_tests(ops.get(), l, fast_only);
        std::printf("=== H29c NemoChonk ALL PASS ===\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
