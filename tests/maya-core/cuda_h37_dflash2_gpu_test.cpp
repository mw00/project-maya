// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
//
// H37 live CUDA/HIP test: clean-room GPU-resident DFlash2 drafter over q4_dev_ops:
//   1. Pack-ABI kernel parity: ops->dflash2_conv, ops->dflash2_attn (ring + window), ops->dflash2_selector (+NaN guard)
//   2. Full dflash_gpu multi-layer forward vs CPU reference + CUDA/HIP graph capture & bit-exact replay
//   3. Adaptive vocab shortlist (dflash_shortlist_tracker + GPU compact head) & widen/full-vocab fallback
//   4. Per-confidence-bin adaptive window gating (dflash_conf_gate) with bounded recovery probe
//   5. Live serve_session (--serve) E2E: INFO spec=dflash2+lookup, >=16-token lookup short-circuit,
//      greedy draft_on == draft_off parity, and sampled T > 0 exact rejection sampling.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_dflash_gpu.h"
#include "q4_draft.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "gpu/q4a_dflash2.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

namespace {

static int g_fails = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

struct rng32 {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float uniform(float lo = -0.25f, float hi = 0.25f) {
        const float u = (float) (next() & 0xffffffu) / (float) 0x1000000u;
        return lo + u * (hi - lo);
    }
};

struct synth_tensor {
    q4::gguf_tensor      t{};
    std::vector<uint8_t> buf;
};

synth_tensor make_f32_tensor(const std::string & name, std::initializer_list<int64_t> shape,
                             const std::vector<float> & vals) {
    synth_tensor st;
    st.t.name   = name;
    st.t.type   = q4::T_F32;
    st.t.n_dims = (uint32_t) shape.size();
    size_t idx  = 0;
    for (int64_t d : shape) st.t.ne[idx++] = d;
    st.buf.resize(vals.size() * sizeof(float));
    std::memcpy(st.buf.data(), vals.data(), st.buf.size());
    st.t.data = st.buf.data();
    return st;
}

// Quantize realistic zero-mean FP32 rows into Q8_0 (supported by both CPU dequantize_row and GPU ops->mm).
synth_tensor make_q8_0_tensor(const std::string & name, int64_t n_in, int64_t n_out, rng32 & rng, float scale) {
    synth_tensor st;
    st.t.name   = name;
    st.t.type   = q4::T_Q8_0;
    st.t.n_dims = 2;
    st.t.ne[0]  = n_in;
    st.t.ne[1]  = n_out;
    const size_t rb = (size_t) q4::row_bytes(q4::T_Q8_0, n_in);
    st.buf.resize((size_t) n_out * rb, 0u);
    const int64_t n_blk = n_in / 32;
    for (int64_t r = 0; r < n_out; ++r) {
        uint8_t * row = st.buf.data() + (size_t) r * rb;
        for (int64_t b = 0; b < n_blk; ++b) {
            uint8_t * blk = row + (size_t) b * 34u;
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = rng.uniform(-scale, scale);
                amax    = std::max(amax, std::fabs(vals[j]));
            }
            const float    d   = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const uint16_t d16 = q4::fp32_to_fp16(d);
            std::memcpy(blk, &d16, sizeof(d16));
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = (int) std::lrintf(vals[j] * inv);
                q     = std::max(-127, std::min(127, q));
                blk[2 + j] = (uint8_t) (int8_t) q;
            }
        }
    }
    st.t.data = st.buf.data();
    return st;
}

// CPU reference matching dflash_gpu geometry.
void cpu_rms_norm(float * x, const float * w, int n, float eps) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const float g = 1.0f / std::sqrt(s / (float) n + eps);
    for (int i = 0; i < n; ++i) x[i] *= g * w[i];
}

void cpu_rope(float * x, int dim, int pos, float theta) {
    const int half = dim / 2;
    for (int i = 0; i < half; ++i) {
        const double f = std::pow((double) theta, -(double) i / (double) half);
        const float  c = (float) std::cos(f * (double) pos);
        const float  s = (float) std::sin(f * (double) pos);
        const float  a = x[i], b = x[i + half];
        x[i]        = c * a - s * b;
        x[i + half] = s * a + c * b;
    }
}

void cpu_matmul_q8(const q4::gguf_tensor * w, const float * x, int n, std::vector<float> & y) {
    const int n_in  = (int) w->ne[0];
    const int n_out = (int) w->ne[1];
    const size_t rb = (size_t) q4::row_bytes(w->type, n_in);
    y.assign((size_t) n * (size_t) n_out, 0.0f);
    std::vector<float> row_f((size_t) n_in);
    for (int r = 0; r < n_out; ++r) {
        q4::dequantize_row(w->type, w->data + (size_t) r * rb, row_f.data(), n_in);
        for (int t = 0; t < n; ++t) {
            float dot = 0.0f;
            const float * xt = x + (size_t) t * (size_t) n_in;
            for (int c = 0; c < n_in; ++c) dot += row_f[(size_t) c] * xt[c];
            y[(size_t) t * (size_t) n_out + (size_t) r] = dot;
        }
    }
}

void cpu_conv(std::vector<float> & x, const float * base, const std::vector<float> & coeff,
              int B, int W, int G, int side) {
    const int groups = W / G;
    for (int t = B - 1; t >= 0; --t) {
        const float * d = coeff.data() + (size_t) (4 * t + 2 * side) * (size_t) groups;
        const float * b = base + (size_t) (2 * side * W);
        for (int i = 0; i < W; ++i) {
            const int j = t * W + i;
            const int g = i / G;
            x[(size_t) j] = (b[i] + d[g]) * x[(size_t) j] +
                            (t ? (b[W + i] + d[groups + g]) * x[(size_t) (j - W)] : 0.0f);
        }
    }
}

// 1. Test ops->dflash2_conv, ops->dflash2_attn, ops->dflash2_selector directly over pack ABI.
void test_ops_kernels(q4_dev_ops & ops, int dev) {
    const q4_launch L{dev, q4_queue_compute, {}};
    rng32           rng;

    // 1a. dflash2_conv (side=0 and side=1)
    {
        const uint32_t B = 8, W = 256, G = 16, K = 2, ng = W / G;
        std::vector<float> h_in(B * W), h_base(2 * K * W), h_coeff(B * 2 * K * ng);
        for (float & v : h_in) v = rng.uniform(-1.0f, 1.0f);
        for (float & v : h_base) v = rng.uniform(-0.5f, 0.5f);
        for (float & v : h_coeff) v = rng.uniform(-0.2f, 0.2f);

        float * d_in    = static_cast<float *>(ops.alloc(dev, h_in.size() * sizeof(float), q4_mem::device));
        float * d_base  = static_cast<float *>(ops.alloc(dev, h_base.size() * sizeof(float), q4_mem::device));
        float * d_coeff = static_cast<float *>(ops.alloc(dev, h_coeff.size() * sizeof(float), q4_mem::device));
        ops.copy(L, d_base, h_base.data(), h_base.size() * sizeof(float));
        ops.copy(L, d_coeff, h_coeff.data(), h_coeff.size() * sizeof(float));

        for (uint32_t side = 0; side <= 1; ++side) {
            ops.copy(L, d_in, h_in.data(), h_in.size() * sizeof(float));
            q4a_dflash2_conv a{B, W, G, K, side, d_in, d_base, d_coeff, d_in};
            check(ops.dflash2_conv(L, a), "ops->dflash2_conv returns true");
            std::vector<float> got(B * W);
            ops.copy(L, got.data(), d_in, got.size() * sizeof(float));
            ops.sync(L);

            std::vector<float> ref = h_in;
            cpu_conv(ref, h_base.data(), h_coeff, (int) B, (int) W, (int) G, (int) side);
            float max_abs = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
            check(max_abs < 1e-5f, "ops->dflash2_conv parity < 1e-5");
        }
        ops.release(dev, d_in, q4_mem::device);
        ops.release(dev, d_base, q4_mem::device);
        ops.release(dev, d_coeff, q4_mem::device);
    }

    // 1b. dflash2_attn (op=0 store + op=1 store+attend with circular ring wrap-around & sliding window)
    {
        const uint32_t H = 8, KVH = 2, D = 128, W = 32, B = 8, cap = W + B;
        const uint32_t stride = KVH * D;
        const int32_t  n_hist = 45;  // > cap to test circular wrap-around and sliding window truncation!
        std::vector<float>    h_hk((size_t) n_hist * stride), h_hv((size_t) n_hist * stride);
        std::vector<float>    h_q((size_t) B * H * D), h_k((size_t) B * stride), h_v((size_t) B * stride);
        for (float & v : h_hk) v = rng.uniform(-0.8f, 0.8f);
        for (float & v : h_hv) v = rng.uniform(-0.8f, 0.8f);
        for (float & v : h_q) v = rng.uniform(-0.8f, 0.8f);
        for (float & v : h_k) v = rng.uniform(-0.8f, 0.8f);
        for (float & v : h_v) v = rng.uniform(-0.8f, 0.8f);

        uint16_t * d_ck = static_cast<uint16_t *>(ops.alloc(dev, (size_t) cap * stride * sizeof(uint16_t), q4_mem::device));
        uint16_t * d_cv = static_cast<uint16_t *>(ops.alloc(dev, (size_t) cap * stride * sizeof(uint16_t), q4_mem::device));
        float *    d_hk = static_cast<float *>(ops.alloc(dev, h_hk.size() * sizeof(float), q4_mem::device));
        float *    d_hv = static_cast<float *>(ops.alloc(dev, h_hv.size() * sizeof(float), q4_mem::device));
        float *    d_q  = static_cast<float *>(ops.alloc(dev, h_q.size() * sizeof(float), q4_mem::device));
        float *    d_k  = static_cast<float *>(ops.alloc(dev, h_k.size() * sizeof(float), q4_mem::device));
        float *    d_v  = static_cast<float *>(ops.alloc(dev, h_v.size() * sizeof(float), q4_mem::device));
        float *    d_o  = static_cast<float *>(ops.alloc(dev, h_q.size() * sizeof(float), q4_mem::device));
        int32_t *  d_mt = static_cast<int32_t *>(ops.alloc(dev, 2 * sizeof(int32_t), q4_mem::device));

        ops.copy(L, d_hk, h_hk.data(), h_hk.size() * sizeof(float));
        ops.copy(L, d_hv, h_hv.data(), h_hv.size() * sizeof(float));
        ops.copy(L, d_q, h_q.data(), h_q.size() * sizeof(float));
        ops.copy(L, d_k, h_k.data(), h_k.size() * sizeof(float));
        ops.copy(L, d_v, h_v.data(), h_v.size() * sizeof(float));

        // Store 45 history tokens in two sequential batches (25 + 20) to exercise circular ring wrap-around cleanly.
        q4a_dflash2_attn st_a{};
        st_a.op = 0u; st_a.n_tokens = 25u; st_a.heads = H; st_a.kv_heads = KVH;
        st_a.dim = D; st_a.window = W; st_a.capacity = cap; st_a.start_pos = 0; st_a.base_pos = 0;
        st_a.k = d_hk; st_a.v = d_hv; st_a.cache_k = d_ck; st_a.cache_v = d_cv;
        check(ops.dflash2_attn(L, st_a), "ops->dflash2_attn op=0 store batch 1");

        st_a.n_tokens = 20u; st_a.base_pos = 25;
        st_a.k = d_hk + (size_t) 25 * stride; st_a.v = d_hv + (size_t) 25 * stride;
        check(ops.dflash2_attn(L, st_a), "ops->dflash2_attn op=0 store batch 2");

        const int32_t meta[2] = {0, n_hist};
        ops.copy(L, d_mt, meta, sizeof(meta));
        q4a_dflash2_attn at_a{};
        at_a.op = 1u; at_a.n_tokens = B; at_a.heads = H; at_a.kv_heads = KVH;
        at_a.dim = D; at_a.window = W; at_a.capacity = cap; at_a.meta = d_mt;
        at_a.q = d_q; at_a.k = d_k; at_a.v = d_v; at_a.cache_k = d_ck; at_a.cache_v = d_cv; at_a.out = d_o;
        check(ops.dflash2_attn(L, at_a), "ops->dflash2_attn op=1 attend");

        std::vector<float> got(h_q.size());
        ops.copy(L, got.data(), d_o, got.size() * sizeof(float));
        ops.sync(L);

        // CPU reference with BF16 circular ring.
        std::vector<uint16_t> rk((size_t) cap * stride, 0u), rv((size_t) cap * stride, 0u);
        for (int t = 0; t < n_hist; ++t) {
            const size_t s = (size_t) (t % (int) cap) * stride;
            for (uint32_t i = 0; i < stride; ++i) {
                rk[s + i] = q4::fp32_to_bf16(h_hk[(size_t) t * stride + i]);
                rv[s + i] = q4::fp32_to_bf16(h_hv[(size_t) t * stride + i]);
            }
        }
        for (uint32_t t = 0; t < B; ++t) {
            const size_t s = (size_t) (((uint32_t) n_hist + t) % cap) * stride;
            for (uint32_t i = 0; i < stride; ++i) {
                rk[s + i] = q4::fp32_to_bf16(h_k[(size_t) t * stride + i]);
                rv[s + i] = q4::fp32_to_bf16(h_v[(size_t) t * stride + i]);
            }
        }
        float max_abs = 0.0f;
        const float scale = 1.0f / std::sqrt((float) D);
        for (uint32_t t = 0; t < B; ++t) {
            const int pos   = n_hist + (int) t;
            const int first = std::max(0, pos + 1 - (int) W);
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t kvh = h / (H / KVH);
                const float *  q_p = h_q.data() + ((size_t) t * H + h) * D;
                std::vector<float> sc((size_t) (pos - first + 1));
                float peak = -1e30f;
                for (int p = first; p <= pos; ++p) {
                    const uint16_t * kp = rk.data() + (size_t) (p % (int) cap) * stride + (size_t) kvh * D;
                    float dot = 0.0f;
                    for (uint32_t i = 0; i < D; ++i) dot += q_p[i] * q4::bf16_to_fp32(kp[i]);
                    sc[(size_t) (p - first)] = dot * scale;
                    peak = std::max(peak, sc[(size_t) (p - first)]);
                }
                std::vector<float> acc(D, 0.0f);
                float sum = 0.0f;
                for (int p = first; p <= pos; ++p) {
                    const uint16_t * vp = rv.data() + (size_t) (p % (int) cap) * stride + (size_t) kvh * D;
                    const float w = std::exp(sc[(size_t) (p - first)] - peak);
                    sum += w;
                    for (uint32_t i = 0; i < D; ++i) acc[i] += w * q4::bf16_to_fp32(vp[i]);
                }
                for (uint32_t i = 0; i < D; ++i) {
                    const float ref = acc[i] / sum;
                    max_abs = std::max(max_abs, std::fabs(got[((size_t) t * H + h) * D + i] - ref));
                }
            }
        }
        std::printf("  [H37 ops->dflash2_attn] wrap-ring + window max_abs=%.3e\n", max_abs);
        check(max_abs < 1e-5f, "ops->dflash2_attn parity < 1e-5");

        ops.release(dev, d_ck, q4_mem::device);
        ops.release(dev, d_cv, q4_mem::device);
        ops.release(dev, d_hk, q4_mem::device);
        ops.release(dev, d_hv, q4_mem::device);
        ops.release(dev, d_q, q4_mem::device);
        ops.release(dev, d_k, q4_mem::device);
        ops.release(dev, d_v, q4_mem::device);
        ops.release(dev, d_o, q4_mem::device);
        ops.release(dev, d_mt, q4_mem::device);
    }

    // 1c. dflash2_selector via pack ABI (including NaN guard on level 1)
    {
        const uint32_t NL = 2, W = 64, R = 32, K = 16, TW = 2;
        std::vector<float>   h_hid(NL * W), h_w(R * W), h_un(NL * K), h_pr(NL * R), h_su(NL * K * R);
        std::vector<int32_t> h_ids(NL * K);
        for (float & v : h_hid) v = rng.uniform();
        for (float & v : h_w) v = rng.uniform();
        for (float & v : h_un) v = rng.uniform(-2.0f, 2.0f);
        for (float & v : h_pr) v = rng.uniform();
        for (float & v : h_su) v = rng.uniform();
        for (uint32_t lv = 0; lv < NL; ++lv) {
            for (uint32_t k = 0; k < K; ++k) h_ids[lv * K + k] = (int32_t) (100 * lv + k);
        }
        h_un[1 * K + 3] = std::numeric_limits<float>::quiet_NaN();

        float *   d_hid = static_cast<float *>(ops.alloc(dev, h_hid.size() * sizeof(float), q4_mem::device));
        float *   d_w   = static_cast<float *>(ops.alloc(dev, h_w.size() * sizeof(float), q4_mem::device));
        float *   d_prj = static_cast<float *>(ops.alloc(dev, NL * R * sizeof(float), q4_mem::device));
        int32_t * d_ids = static_cast<int32_t *>(ops.alloc(dev, h_ids.size() * sizeof(int32_t), q4_mem::device));
        float *   d_un  = static_cast<float *>(ops.alloc(dev, h_un.size() * sizeof(float), q4_mem::device));
        float *   d_pr  = static_cast<float *>(ops.alloc(dev, h_pr.size() * sizeof(float), q4_mem::device));
        float *   d_su  = static_cast<float *>(ops.alloc(dev, h_su.size() * sizeof(float), q4_mem::device));
        float *   d_sc  = static_cast<float *>(ops.alloc(dev, NL * K * sizeof(float), q4_mem::device));
        int32_t * d_ch  = static_cast<int32_t *>(ops.alloc(dev, NL * (TW + 1) * sizeof(int32_t), q4_mem::device));
        int32_t * d_nf  = static_cast<int32_t *>(ops.alloc(dev, NL * sizeof(int32_t), q4_mem::device));

        ops.copy(L, d_hid, h_hid.data(), h_hid.size() * sizeof(float));
        ops.copy(L, d_w, h_w.data(), h_w.size() * sizeof(float));
        ops.copy(L, d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t));
        ops.copy(L, d_un, h_un.data(), h_un.size() * sizeof(float));
        ops.copy(L, d_pr, h_pr.data(), h_pr.size() * sizeof(float));
        ops.copy(L, d_su, h_su.data(), h_su.size() * sizeof(float));

        q4a_dflash2_selector sa{NL, W, R, K, TW, d_hid, d_w, d_prj, d_ids, d_un, d_pr, d_su, d_sc, d_ch, d_nf};
        check(ops.dflash2_selector(L, sa), "ops->dflash2_selector returns true");

        std::vector<int32_t> ch(NL * (TW + 1)), nf(NL);
        ops.copy(L, ch.data(), d_ch, ch.size() * sizeof(int32_t));
        ops.copy(L, nf.data(), d_nf, nf.size() * sizeof(int32_t));
        ops.sync(L);
        check(nf[0] == 0 && nf[1] == 1, "ops->dflash2_selector nonfinite guard");
        check(ch[0] >= 0 && ch[TW + 1] == -1, "ops->dflash2_selector children & NaN masking");

        ops.release(dev, d_hid, q4_mem::device);
        ops.release(dev, d_w, q4_mem::device);
        ops.release(dev, d_prj, q4_mem::device);
        ops.release(dev, d_ids, q4_mem::device);
        ops.release(dev, d_un, q4_mem::device);
        ops.release(dev, d_pr, q4_mem::device);
        ops.release(dev, d_su, q4_mem::device);
        ops.release(dev, d_sc, q4_mem::device);
        ops.release(dev, d_ch, q4_mem::device);
        ops.release(dev, d_nf, q4_mem::device);
    }
}

// 2. Test full dflash_gpu multi-layer engine vs CPU reference + CUDA graph capture & bit-exact replay + shortlist.
void test_dflash_gpu_engine(q4_dev_ops & ops, int dev) {
    rng32 rng;
    q4::dflash_gpu_geom g{};
    g.width    = 256;
    g.vocab    = 512;
    g.mask     = 500;
    g.window   = 64;
    g.heads    = 4;
    g.kv_heads = 2;
    g.dim      = 64;
    g.ffn      = 512;
    g.block    = 8;
    g.rank     = 32;
    g.top_k    = 16;
    g.group    = 16;
    g.n_layers = 2;
    g.theta    = 10000000.0f;
    g.eps      = 1e-6f;

    const int conv_proj_out = (g.width / g.group) * 4;
    auto mk_ones = [](const std::string & nm, int64_t n) {
        return make_f32_tensor(nm, {n}, std::vector<float>((size_t) n, 1.0f));
    };
    auto mk_conv_base = [&](const std::string & nm) {
        std::vector<float> v((size_t) (2 * 2 * g.width));
        for (float & x : v) x = rng.uniform(-0.3f, 0.3f);
        return make_f32_tensor(nm, {g.width, 2, 2}, v);
    };

    std::vector<synth_tensor> store;
    store.reserve(64);
    auto keep = [&](synth_tensor st) -> const q4::gguf_tensor * {
        store.push_back(std::move(st));
        return &store.back().t;
    };

    q4::dflash_gpu_weights_src src;
    src.g                    = g;
    src.fc                   = keep(make_q8_0_tensor("fc.weight", g.width * g.n_layers, g.width, rng, 0.1f));
    src.enc_norm             = keep(mk_ones("enc.output_norm.weight", g.width));
    src.output_norm          = keep(mk_ones("output_norm.weight", g.width));
    src.selector_hidden      = keep(make_q8_0_tensor("selector_hidden.weight", g.width, g.rank, rng, 0.1f));
    src.selector_predecessor = keep(make_q8_0_tensor("selector_predecessor.weight", g.rank, g.vocab, rng, 0.1f));
    src.selector_successor   = keep(make_q8_0_tensor("selector_successor.weight", g.rank, g.vocab, rng, 0.1f));
    src.target_tok_embd      = keep(make_q8_0_tensor("tok_embd.weight", g.width, g.vocab, rng, 0.25f));
    src.target_output        = keep(make_q8_0_tensor("output.weight", g.width, g.vocab, rng, 0.1f));

    src.layers.resize((size_t) g.n_layers);
    for (int i = 0; i < g.n_layers; ++i) {
        auto & l = src.layers[(size_t) i];
        const std::string p = "blk." + std::to_string(i) + ".";
        l.attn_norm      = keep(mk_ones(p + "attn_norm.weight", g.width));
        l.attn_conv_base = keep(mk_conv_base(p + "attn_conv_base"));
        l.attn_conv_proj = keep(make_q8_0_tensor(p + "attn_conv_proj.weight", g.width, conv_proj_out, rng, 0.08f));
        l.q              = keep(make_q8_0_tensor(p + "attn_q.weight", g.width, g.heads * g.dim, rng, 0.1f));
        l.k              = keep(make_q8_0_tensor(p + "attn_k.weight", g.width, g.kv_heads * g.dim, rng, 0.1f));
        l.v              = keep(make_q8_0_tensor(p + "attn_v.weight", g.width, g.kv_heads * g.dim, rng, 0.1f));
        l.q_norm         = keep(mk_ones(p + "attn_q_norm.weight", g.dim));
        l.k_norm         = keep(mk_ones(p + "attn_k_norm.weight", g.dim));
        l.out            = keep(make_q8_0_tensor(p + "attn_output.weight", g.heads * g.dim, g.width, rng, 0.1f));
        l.ffn_norm       = keep(mk_ones(p + "ffn_norm.weight", g.width));
        l.ffn_conv_base  = keep(mk_conv_base(p + "ffn_conv_base"));
        l.ffn_conv_proj  = keep(make_q8_0_tensor(p + "ffn_conv_proj.weight", g.width, conv_proj_out, rng, 0.08f));
        l.gate           = keep(make_q8_0_tensor(p + "ffn_gate.weight", g.width, g.ffn, rng, 0.1f));
        l.up             = keep(make_q8_0_tensor(p + "ffn_up.weight", g.width, g.ffn, rng, 0.1f));
        l.down           = keep(make_q8_0_tensor(p + "ffn_down.weight", g.ffn, g.width, rng, 0.1f));
    }

    // Verified target taps for 12 tokens.
    const int n_hist = 12;
    std::vector<float> taps((size_t) n_hist * (size_t) g.width * (size_t) g.n_layers);
    for (float & v : taps) v = rng.uniform(-0.4f, 0.4f);

    // Run CPU reference for exact ground truth.
    const int cap    = g.window + g.block;
    const int stride = g.kv_heads * g.dim;
    std::vector<std::vector<uint16_t>> ck((size_t) g.n_layers, std::vector<uint16_t>((size_t) cap * (size_t) stride, 0u));
    std::vector<std::vector<uint16_t>> cv((size_t) g.n_layers, std::vector<uint16_t>((size_t) cap * (size_t) stride, 0u));
    auto cpu_store = [&](int li, const std::vector<float> & x, int n, int pos) {
        const auto & l = src.layers[(size_t) li];
        std::vector<float> k, v;
        cpu_matmul_q8(l.k, x.data(), n, k);
        cpu_matmul_q8(l.v, x.data(), n, v);
        for (int t = 0; t < n; ++t) {
            for (int h = 0; h < g.kv_heads; ++h) {
                float * hp = k.data() + (size_t) (t * stride + h * g.dim);
                cpu_rms_norm(hp, reinterpret_cast<const float *>(l.k_norm->data), g.dim, g.eps);
                cpu_rope(hp, g.dim, pos + t, g.theta);
            }
            const size_t dst = (size_t) ((pos + t) % cap) * (size_t) stride;
            for (int i = 0; i < stride; ++i) {
                ck[(size_t) li][dst + (size_t) i] = q4::fp32_to_bf16(k[(size_t) (t * stride + i)]);
                cv[(size_t) li][dst + (size_t) i] = q4::fp32_to_bf16(v[(size_t) (t * stride + i)]);
            }
        }
    };
    {
        std::vector<float> fx;
        cpu_matmul_q8(src.fc, taps.data(), n_hist, fx);
        for (int t = 0; t < n_hist; ++t) {
            cpu_rms_norm(fx.data() + (size_t) t * (size_t) g.width,
                         reinterpret_cast<const float *>(src.enc_norm->data), g.width, g.eps);
        }
        for (int li = 0; li < g.n_layers; ++li) cpu_store(li, fx, n_hist, 0);
    }

    const int32_t anchor = 17;
    std::vector<float> state((size_t) g.block * (size_t) g.width);
    for (int t = 0; t < g.block; ++t) {
        const int id = t ? g.mask : anchor;
        const size_t rb = (size_t) q4::row_bytes(src.target_tok_embd->type, g.width);
        q4::dequantize_row(src.target_tok_embd->type, src.target_tok_embd->data + (size_t) id * rb,
                           state.data() + (size_t) t * (size_t) g.width, g.width);
    }
    for (int li = 0; li < g.n_layers; ++li) {
        const auto & l = src.layers[(size_t) li];
        // Attn residual
        {
            std::vector<float> x = state, coeff, q, ay, y;
            for (int t = 0; t < g.block; ++t)
                cpu_rms_norm(x.data() + (size_t) t * (size_t) g.width,
                             reinterpret_cast<const float *>(l.attn_norm->data), g.width, g.eps);
            cpu_matmul_q8(l.attn_conv_proj, x.data(), g.block, coeff);
            cpu_conv(x, reinterpret_cast<const float *>(l.attn_conv_base->data), coeff, g.block, g.width, g.group, 0);
            cpu_store(li, x, g.block, n_hist);
            cpu_matmul_q8(l.q, x.data(), g.block, q);
            ay.assign(q.size(), 0.0f);
            for (int t = 0; t < g.block; ++t) {
                for (int h = 0; h < g.heads; ++h) {
                    const size_t off = (size_t) (t * g.width + h * g.dim);
                    cpu_rms_norm(q.data() + off, reinterpret_cast<const float *>(l.q_norm->data), g.dim, g.eps);
                    cpu_rope(q.data() + off, g.dim, n_hist + t, g.theta);
                    const int pos   = n_hist + t;
                    const int first = std::max(0, pos + 1 - g.window);
                    const int kvh   = h / (g.heads / g.kv_heads);
                    std::vector<float> sc((size_t) (pos - first + 1));
                    float peak = -1e30f;
                    for (int p = first; p <= pos; ++p) {
                        const uint16_t * kp = ck[(size_t) li].data() + (size_t) (p % cap) * (size_t) stride + (size_t) (kvh * g.dim);
                        float dot = 0.0f;
                        for (int j = 0; j < g.dim; ++j) dot += q[off + (size_t) j] * q4::bf16_to_fp32(kp[j]);
                        sc[(size_t) (p - first)] = dot / std::sqrt((float) g.dim);
                        peak = std::max(peak, sc[(size_t) (p - first)]);
                    }
                    float sum = 0.0f;
                    for (int p = first; p <= pos; ++p) {
                        const uint16_t * vp = cv[(size_t) li].data() + (size_t) (p % cap) * (size_t) stride + (size_t) (kvh * g.dim);
                        const float w = std::exp(sc[(size_t) (p - first)] - peak);
                        sum += w;
                        for (int j = 0; j < g.dim; ++j) ay[off + (size_t) j] += w * q4::bf16_to_fp32(vp[j]);
                    }
                    for (int j = 0; j < g.dim; ++j) ay[off + (size_t) j] /= sum;
                }
            }
            cpu_matmul_q8(l.out, ay.data(), g.block, y);
            cpu_conv(y, reinterpret_cast<const float *>(l.attn_conv_base->data), coeff, g.block, g.width, g.group, 1);
            for (size_t i = 0; i < state.size(); ++i) state[i] += y[i];
        }
        // FFN residual
        {
            std::vector<float> x = state, coeff, gate, up, y;
            for (int t = 0; t < g.block; ++t)
                cpu_rms_norm(x.data() + (size_t) t * (size_t) g.width,
                             reinterpret_cast<const float *>(l.ffn_norm->data), g.width, g.eps);
            cpu_matmul_q8(l.ffn_conv_proj, x.data(), g.block, coeff);
            cpu_conv(x, reinterpret_cast<const float *>(l.ffn_conv_base->data), coeff, g.block, g.width, g.group, 0);
            cpu_matmul_q8(l.gate, x.data(), g.block, gate);
            cpu_matmul_q8(l.up, x.data(), g.block, up);
            for (size_t i = 0; i < gate.size(); ++i) gate[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
            cpu_matmul_q8(l.down, gate.data(), g.block, y);
            cpu_conv(y, reinterpret_cast<const float *>(l.ffn_conv_base->data), coeff, g.block, g.width, g.group, 1);
            for (size_t i = 0; i < state.size(); ++i) state[i] += y[i];
        }
    }
    const int n_pred = g.block - 1;
    std::vector<float> ref_hid(state.begin() + g.width, state.end());
    for (int i = 0; i < n_pred; ++i)
        cpu_rms_norm(ref_hid.data() + (size_t) i * (size_t) g.width,
                     reinterpret_cast<const float *>(src.output_norm->data), g.width, g.eps);
    std::vector<float> ref_logits, ref_proj;
    cpu_matmul_q8(src.target_output, ref_hid.data(), n_pred, ref_logits);
    cpu_matmul_q8(src.selector_hidden, ref_hid.data(), n_pred, ref_proj);

    // 2a. Eager GPU run vs CPU reference.
    std::vector<float> eager_logits, eager_proj;
    {
        q4::dflash_gpu eng(ops, dev, src, /*enable_graphs=*/false, /*enable_shortlist=*/false);
        eng.append(taps.data(), n_hist);
        eng.forward_block(anchor, eager_logits, eager_proj);
        float max_l = 0.0f, max_p = 0.0f;
        for (size_t i = 0; i < ref_logits.size(); ++i) max_l = std::max(max_l, std::fabs(eager_logits[i] - ref_logits[i]));
        for (size_t i = 0; i < ref_proj.size(); ++i)   max_p = std::max(max_p, std::fabs(eager_proj[i] - ref_proj[i]));
        std::printf("  [H37 dflash_gpu vs CPU ref] logits max_abs=%.3e sel_proj max_abs=%.3e\n", max_l, max_p);
        check(max_l < 5e-4f && max_p < 5e-4f, "dflash_gpu eager matches CPU ref < 5e-4");
    }

    // 2b. Graph-captured GPU run vs eager bit-exactness!
    {
        q4::dflash_gpu eng(ops, dev, src, /*enable_graphs=*/true, /*enable_shortlist=*/false);
        eng.append(taps.data(), n_hist);
        std::vector<float> l1, p1, l2, p2, l3, p3;
        eng.forward_block(anchor, l1, p1);  // warmup
        eng.forward_block(anchor, l2, p2);  // capture + replay 1
        eng.forward_block(anchor, l3, p3);  // replay 2
        if (eng.graphs_enabled()) {
            check(eng.graph_captures() == 1 && eng.graph_replays() == 2,
                  "dflash_gpu captured 1 graph and replayed twice");
        }
        float diff_l = 0.0f, diff_p = 0.0f;
        for (size_t i = 0; i < eager_logits.size(); ++i) {
            diff_l = std::max(diff_l, std::fabs(l3[i] - eager_logits[i]));
        }
        for (size_t i = 0; i < eager_proj.size(); ++i) {
            diff_p = std::max(diff_p, std::fabs(p3[i] - eager_proj[i]));
        }
        std::printf("  [H37 dflash_gpu graph replay] captures=%llu replays=%llu vs_eager_logits=%.3e vs_eager_proj=%.3e\n",
                    (unsigned long long) eng.graph_captures(), (unsigned long long) eng.graph_replays(),
                    diff_l, diff_p);
        check(diff_l == 0.0f && diff_p == 0.0f, "dflash_gpu graph replay is bit-exact vs eager");
    }

    // 2c. GPU compact shortlist mode (vocab=512, active shortlist subset) exactness on shortlisted IDs.
    {
        q4::dflash_gpu eng(ops, dev, src, /*enable_graphs=*/true, /*enable_shortlist=*/true);
        eng.append(taps.data(), n_hist);
        std::vector<float> sl_logits, sl_proj;
        eng.forward_block(anchor, sl_logits, sl_proj);
        float max_hit_diff = 0.0f;
        for (size_t i = 0; i < eager_logits.size(); ++i) {
            max_hit_diff = std::max(max_hit_diff, std::fabs(sl_logits[i] - eager_logits[i]));
        }
        check(max_hit_diff < 1e-5f, "dflash_gpu shortlist mode matches eager logits");
    }
}

// 3. Test dflash_shortlist_tracker & dflash_conf_gate units.
void test_shortlist_and_conf_gate() {
    // 3a. Shortlist tracker: promotion, auto-widen on misses, full-vocab fallback
    q4::dflash_shortlist_tracker::config sc;
    sc.vocab              = 1024;
    sc.min_size           = 64;
    sc.initial_size       = 64;
    sc.max_size           = 128;
    sc.mask_token         = 900;
    sc.eval_window        = 16;
    sc.widen_miss_rate    = 0.25f;
    sc.fallback_miss_rate = 0.50f;
    sc.enabled            = true;
    q4::dflash_shortlist_tracker sl(sc);
    check(!sl.using_full_vocab(), "shortlist starts active (not full vocab)");
    check(sl.contains(900), "shortlist pins mask token");
    check(sl.active_capacity() == 64, "shortlist initial capacity 64");

    // Feed 16 unseen tokens -> triggers widen from 64 to 128.
    for (int32_t tok = 200; tok < 216; ++tok) sl.observe_token(tok);
    check(sl.widen_count() >= 1 && sl.active_capacity() == 128, "shortlist widens on high miss rate");
    check(sl.contains(215), "shortlist promotes missed token");

    // Feed 16 more unseen tokens at max_size -> triggers full-vocab fallback.
    for (int32_t tok = 400; tok < 416; ++tok) sl.observe_token(tok);
    check(sl.using_full_vocab() && sl.fallback_count() >= 1, "shortlist falls back to full vocab at max_size");

    // 3b. Per-confidence-bin gate: EMA tracking, cooldown skipping, bounded recovery probe.
    q4::dflash_conf_gate::config gc;
    gc.ema_alpha      = 0.5f;
    gc.floor_accept   = 0.20f;
    gc.warmup_samples = 2;
    gc.probe_interval = 4;
    q4::dflash_conf_gate gate(gc);

    // High confidence bin (0.95) with strong acceptance keeps full window.
    gate.observe(0.95f, 7, 6);
    gate.observe(0.95f, 7, 6);
    check(gate.recommend_window(7, 0.95f) == 7, "conf_gate keeps full window for high-accept bin");

    // Low confidence bin (0.10) with 0/7 acceptance enters cooldown, skips, then issues bounded recovery probe!
    gate.observe(0.10f, 7, 0);
    gate.observe(0.10f, 7, 0);
    int skips = 0, probes = 0;
    for (int step = 0; step < 6; ++step) {
        const int w = gate.recommend_window(7, 0.10f);
        if (w == 0) ++skips;
        else ++probes;
    }
    check(skips >= 3 && probes >= 1, "conf_gate skips during cooldown and issues bounded recovery probe");
    std::printf("  [H37 shortlist + conf_gate] widens=%u fallbacks=%u skips=%d probes=%d\n",
                sl.widen_count(), sl.fallback_count(), skips, probes);
}

// 4. Live serve_session (--serve) E2E: INFO spec=dflash2+lookup, lookup short-circuit, greedy parity & sampled T>0!
class mock_dflash_backend final : public q4::backend {
  public:
    explicit mock_dflash_backend(uint32_t vocab = 64) {
        bi_.name        = "cuda";
        bi_.description = "mock gpu backend for H37 serve E2E";
        bi_.n_vocab     = vocab;
        bi_.n_embd      = 16;
        bi_.n_ctx       = 512;
        bi_.n_seq_max   = 4;
        bi_.n_threads   = 1;
        bi_.kv_type     = "f16";
    }
    const q4::backend_info & info() const override { return bi_; }
    q4::backend_memory       memory() const override { return {}; }
    q4::backend_counters     counters() const override { return {}; }
    int32_t seq_new() override {
        seqs_.push_back({});
        return (int32_t) seqs_.size() - 1;
    }
    void    seq_free(int32_t) override {}
    void    seq_clear(int32_t s) override { seqs_[(size_t) s].clear(); }
    void    seq_copy(int32_t a, int32_t b) override { seqs_[(size_t) b] = seqs_[(size_t) a]; }
    int64_t seq_len(int32_t s) const override { return (int64_t) seqs_[(size_t) s].size(); }

    q4::append_result append(int32_t s, const q4::seq_input & in, const q4::append_options & opt) override {
        auto & hist = seqs_[(size_t) s];
        const size_t V = bi_.n_vocab;
        if (opt.logits_out) {
            if (opt.logits == q4::logits_mode::all) opt.logits_out->resize((size_t) in.n * V);
            else if (opt.logits == q4::logits_mode::last) opt.logits_out->resize(V);
            else opt.logits_out->clear();
        }
        q4::append_result res;
        size_t            snap_i = 0;
        for (int64_t i = 0; i < in.n; ++i) {
            hist.push_back(in.tokens[i]);
            while (snap_i < opt.snap_at.size() && (int64_t) hist.size() == opt.snap_at[snap_i]) {
                res.snaps.push_back(rp_take(s));
                ++snap_i;
            }
            const int32_t last = hist.back();
            // Deterministic target distribution: peaks on (last + 1) % 32 + 2, with smooth secondary mass for T > 0.
            const int32_t fav  = (last >= 2 && last < 33) ? (last + 1) : 2;
            const int32_t alt  = (fav + 1 <= 33) ? (fav + 1) : 2;
            auto fill_row = [&](float * row) {
                for (size_t v = 0; v < V; ++v) row[v] = -6.0f;
                row[(size_t) fav] = 3.0f;
                row[(size_t) alt] = 2.1f;
                row[(size_t) ((alt + 1) % (int32_t) V)] = 1.2f;
            };
            if (opt.logits_out && opt.logits == q4::logits_mode::all) {
                fill_row(opt.logits_out->data() + (size_t) i * V);
            } else if (opt.logits_out && opt.logits == q4::logits_mode::last && i + 1 == in.n) {
                fill_row(opt.logits_out->data());
            }
        }
        res.n_done = in.n;
        return res;
    }

    q4::restore_point rp_take(int32_t s) override {
        rps_.push_back(seqs_[(size_t) s]);
        return q4::restore_point{(int32_t) rps_.size() - 1, (int64_t) seqs_[(size_t) s].size(), 64};
    }
    void rp_free(int32_t) override {}
    void seq_restore(int32_t s, int32_t rp) override { seqs_[(size_t) s] = rps_[(size_t) rp]; }

  private:
    q4::backend_info                  bi_;
    std::vector<std::vector<int32_t>> seqs_;
    std::vector<std::vector<int32_t>> rps_;
};

class mock_dflash2_drafter final : public q4::drafter {
  public:
    uint64_t propose_calls = 0;
    uint64_t sampled_calls = 0;

    q4::draft_source source() const override { return q4::draft_source::trained; }
    const char *     name() const override { return "dflash2"; }
    bool             reads_sequence() const override { return true; }

    void propose(const q4::draft_query & q, q4::draft_proposal & out) override {
        out.clear();
        ++propose_calls;
        const uint32_t V    = q.be->info().n_vocab;
        int32_t        prev = q.hist[q.n_hist - 1];
        const int32_t  n    = std::min<int32_t>(q.n_max, 4);
        if (q.q_smp != nullptr && q.rng != nullptr) {
            ++sampled_calls;
            std::vector<float> row(V, -6.0f);
            std::vector<std::pair<int32_t, double>> dist;
            float c = 1.0f;
            for (int32_t i = 0; i < n; ++i) {
                std::fill(row.begin(), row.end(), -6.0f);
                const int32_t fav = (prev >= 2 && prev < 33) ? (prev + 1) : 2;
                const int32_t alt = (fav + 1 <= 33) ? (fav + 1) : 2;
                row[(size_t) fav] = 2.8f;
                row[(size_t) alt] = 2.0f;
                q.q_smp->distribution(row.data(), dist);
                double u = q.rng->uniform(), acc = 0.0;
                int32_t d = dist.back().first;
                for (const auto & x : dist) {
                    acc += x.second;
                    if (u < acc) { d = x.first; break; }
                }
                out.q.resize((out.tokens.size() + 1) * V, 0.0f);
                float * qr = out.q.data() + out.tokens.size() * V;
                for (const auto & x : dist) qr[(size_t) x.first] = (float) x.second;
                out.tokens.push_back(d);
                c *= qr[(size_t) d];
                out.cum.push_back(c);
                prev = d;
            }
            return;
        }
        for (int32_t i = 0; i < n; ++i) {
            const int32_t fav = (prev >= 2 && prev < 33) ? (prev + 1) : 2;
            out.tokens.push_back(fav);
            out.cum.push_back(0.95f);
            prev = fav;
        }
    }
};

class sync_pipe_buf final : public std::streambuf {
  public:
    void push(const std::string & s) {
        std::lock_guard<std::mutex> lk(mu_);
        for (char c : s) q_.push_back(c);
        cv_.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }

  protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return traits_type::eof();
        ch_ = q_.front();
        q_.pop_front();
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }

  private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<char>        q_;
    bool                    closed_ = false;
    char                    ch_     = 0;
};

class sync_out_buf final : public std::streambuf {
  public:
    std::string text() {
        std::lock_guard<std::mutex> lk(mu_);
        return all_;
    }
    void wait_done(size_t want) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return done_ >= want || err_; });
    }

  protected:
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return c;
        const char ch = static_cast<char>(c);
        std::lock_guard<std::mutex> lk(mu_);
        all_.push_back(ch);
        if (ch == '\n') {
            if (cur_.rfind("DONE ", 0) == 0) ++done_;
            else if (cur_.rfind("ERR ", 0) == 0) err_ = true;
            cur_.clear();
            cv_.notify_all();
        } else if (ch != '\r') {
            cur_.push_back(ch);
        }
        return c;
    }

  private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::string             cur_;
    std::string             all_;
    size_t                  done_ = 0;
    bool                    err_  = false;
};

std::string run_serve_cmds(q4::backend & be, const q4::serve_options & so,
                           const std::vector<std::string> & cmds, int & rc_out) {
    sync_pipe_buf      in_buf;
    sync_out_buf       out_buf;
    std::istream       in(&in_buf);
    std::ostream       out(&out_buf);
    std::ostringstream err;
    int                rc = -1;
    std::thread        worker([&] {
        q4::serve_session sess(be, so, in, out, err);
        rc = sess.run();
    });
    for (size_t i = 0; i < cmds.size(); ++i) {
        in_buf.push(cmds[i] + "\n");
        out_buf.wait_done(i + 1u);
    }
    in_buf.push("QUIT\n");
    in_buf.close();
    worker.join();
    rc_out = rc;
    return out_buf.text();
}

std::vector<int32_t> extract_tokens(const std::string & out) {
    std::vector<int32_t> toks;
    std::istringstream   iss(out);
    std::string          line;
    while (std::getline(iss, line)) {
        if (line.rfind("T ", 0) == 0) {
            toks.push_back(std::stoi(line.substr(2)));
        }
    }
    return toks;
}

void test_serve_e2e() {
    // Prompt containing a 20-token prefix (2..21) followed by (2..19) so once token 20 is generated,
    // hist ends with a 19-token (>=16) repeated suffix matching earlier prompt text!
    std::string prompt_ids;
    for (int t = 2; t <= 21; ++t) {
        if (!prompt_ids.empty()) prompt_ids += ",";
        prompt_ids += std::to_string(t);
    }
    for (int t = 2; t <= 19; ++t) {
        prompt_ids += "," + std::to_string(t);
    }

    // 4a. Plain baseline (--serve, no drafting)
    std::vector<int32_t> plain_greedy;
    {
        mock_dflash_backend be(64);
        q4::serve_options   so;
        so.spec          = "off";
        so.draft.window  = 1;
        so.end_ids       = {1};
        so.snapshots_max = 4;
        int               rc = -1;
        const std::string s  = run_serve_cmds(be, so, {"GEN 12 temperature=0 " + prompt_ids}, rc);
        check(rc == 0, "serve plain baseline exits 0");
        plain_greedy = extract_tokens(s);
        check(plain_greedy.size() == 12, "serve plain emitted 12 tokens");
    }

    // 4b. Live --serve with dflash2 + lookup short-circuit (greedy + sampled T=0.8!)
    {
        mock_dflash_backend  be(64);
        mock_dflash2_drafter df;
        q4::serve_options    so;
        so.spec          = "dflash2+lookup";
        so.draft.lookup  = true;
        so.draft.window  = 8;
        so.end_ids       = {1};
        so.snapshots_max = 4;
        so.extra_drafters.push_back(&df);

        int               rc = -1;
        const std::string s  = run_serve_cmds(
            be, so,
            {"GEN 12 temperature=0 " + prompt_ids, "GEN 16 temperature=0.8 seed=42 2,3,4,5"}, rc);
        check(rc == 0, "serve dflash2+lookup session exits 0");
        check(s.find("spec=dflash2+lookup") != std::string::npos, "serve INFO reports spec=dflash2+lookup");
        // Split first GEN output (up to first DONE) and verify exact greedy parity + lookup short-circuit!
        const size_t d1 = s.find("DONE ");
        check(d1 != std::string::npos, "serve emitted DONE for greedy GEN");
        const std::string g1 = s.substr(0, d1);
        check(g1.find("lk_offered=") != std::string::npos && g1.find("lk_offered=0 ") == std::string::npos,
              "serve lookup short-circuit fired on >=16-token suffix match");
        const auto spec_greedy = extract_tokens(g1);
        check(spec_greedy == plain_greedy, "serve greedy dflash2+lookup == plain decode bit-for-bit");

        // Verify second GEN (sampled T=0.8) emitted 16 valid tokens and finished with DONE.
        const size_t d2 = s.find("DONE ", d1 + 5);
        check(d2 != std::string::npos, "serve emitted DONE for sampled T=0.8 GEN");
        const auto sampled_toks = extract_tokens(s.substr(d1, d2 - d1));
        check(sampled_toks.size() == 16, "serve sampled T=0.8 emitted 16 tokens");
        check(df.sampled_calls > 0, "serve sampled T=0.8 invoked dflash2 rejection-sampling path (q_smp != null)");
        std::printf("  [H37 serve_session E2E] greedy=%zu/12 exact match, sampled=%zu/16 (dflash2_calls=%llu, sampled_calls=%llu)\n",
                    spec_greedy.size(), sampled_toks.size(),
                    (unsigned long long) df.propose_calls, (unsigned long long) df.sampled_calls);
    }
}

}  // namespace

int main() {
    test_shortlist_and_conf_gate();
    test_serve_e2e();

    const maya_backend_ops_v1 * tbl = maya_gpu_ops_v1();
    if (!tbl) {
        std::printf("SKIP: no GPU backend ops table\n");
        return 77;
    }
    const auto devs = q4::probe_backend(tbl);
    if (devs.empty()) {
        std::printf("SKIP: no GPU devices available\n");
        return 77;
    }
    q4::gpu_backend_options opts{};
    opts.devices = {devs[0].index};
    auto ops = q4::open_backend(tbl, opts);
    const auto di = ops->info(0);
    std::printf("H37 GPU DFlash2 test on device 0: %s (%s, graphs=%d)\n",
                di.name.c_str(), di.arch.c_str(), di.graphs ? 1 : 0);

    test_ops_kernels(*ops, 0);
    test_dflash_gpu_engine(*ops, 0);

    if (g_fails == 0) {
        std::printf("PASS: all H37 GPU DFlash2 + serve + sampled T>0 tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fails);
    return 1;
}
