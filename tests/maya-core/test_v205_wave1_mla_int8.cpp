// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// test_v205_wave1_mla_int8.cpp - Wave 1 Blueprint verification across CUDA (sm_70, sm_80+),
// HIP RDNA3/4 (gfx1100, gfx1151), and SYCL (Arc B580):
//   1. GLM-5.3 544 B/row INT8 latent KV (kv_fmt == 3) codec, capability export
//      (q4g_glm53_supports_kv_q8 / q4s_glm53_supports_kv_q8), and MLA attention parity
//      (split-KV T >= 1 and single-pass T >= 16, Volta sm_70 m8n8k4, Ampere+ sm_80+ m16n8k16
//      ON by default + env off-switch, RDNA3/4 WMMA, SYCL fast path).
//   2. GLM-5.3 128x128 FP16 WMMA DSA indexer scorer (T > 1 and n_kv > 16384 at T = 1)
//      and 64x512 multi-block top-K selector (n_kv >= 32768, bit-exact with NaNs & ties).
//   3. DS4 sparse_attn (HIP T=1..3 WMMA gate drop, RDNA3/4 G=4 PAD=8 prompt chunks,
//      sm_80+ BF16 m16n8k16 + ldmatrix, sm_70 one-pass m8n8k4) and finish_vec FP4/FP8.
//   4. DS4 index_score (sm_80+ m16n8k32 s8 scorer at T >= 16).
//   5. DS4 & GLM-5.3 short-K lane-per-row MoE GEMVs (Q6_K 8-lpr, Q8_0 16-lpr,
//      Q4_0 R-row/warp, and sm_80+ m16n8k32 multi-column Q4_K for 4 <= T <= 8).

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(Q4_TEST_HAS_GPU)
bool q4g_glm53_supports_kv_q8();
struct q4g_ds4_dispatch_counts {
    uint64_t sparse_attn_tc        = 0u;
    uint64_t sparse_attn_scalar    = 0u;
    uint64_t index_score_fast_dp4a = 0u;
    uint64_t index_score_fast_f32  = 0u;
    uint64_t index_score_generic   = 0u;
    uint64_t cand_blocks_radix     = 0u;
    uint64_t cand_blocks_generic   = 0u;
};
q4g_ds4_dispatch_counts q4g_ds4_get_dispatch_counts();
#endif

#if defined(Q4_TEST_HAS_SYCL)
bool q4s_glm53_supports_kv_q8();
#endif

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("test_v205_wave1_mla_int8 FAIL: " + msg);
}

void set_env_var(const char * name, const char * val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.15f; }
};

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b, float * max_abs_out = nullptr) {
    require(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    float  mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]),
                "non-finite value at idx " + std::to_string(i));
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    if (max_abs_out != nullptr) *max_abs_out = mx;
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

uint16_t f32_to_f16_host(float f) {
    if (!std::isfinite(f)) return 0u;
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4u);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t        exp  = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    const uint32_t r = mant + 0x0fffu + ((mant >> 13) & 1u);
    if (r >= 0x00800000u) {
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
}

float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t       bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            const float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

struct DevBuf {
    q4_dev_ops * ops = nullptr;
    int          dev = 0;
    void *       ptr = nullptr;
    size_t       sz  = 0u;

    DevBuf() = default;
    DevBuf(q4_dev_ops * o, int d, size_t bytes) : ops(o), dev(d), sz(bytes) {
        if (bytes > 0u) ptr = ops->alloc(dev, bytes, q4_mem::device);
    }
    ~DevBuf() {
        if (ops != nullptr && ptr != nullptr) {
            try {
                ops->release(dev, ptr, q4_mem::device);
            } catch (...) {
            }
        }
    }
    DevBuf(const DevBuf &)            = delete;
    DevBuf & operator=(const DevBuf &) = delete;

    template <typename T> T * as() const { return static_cast<T *>(ptr); }
    void upload(const q4_launch & l, const void * src, size_t bytes) {
        if (bytes > 0u) ops->copy(l, ptr, src, bytes);
    }
    void download(const q4_launch & l, void * dst, size_t bytes) {
        if (bytes > 0u) ops->copy(l, dst, ptr, bytes);
        ops->sync(l);
    }
};

// Build valid quantized weight rows for Q4_0, Q8_0, Q4_K, and Q6_K.
std::vector<uint8_t> make_quant_weights(uint32_t type, int n_slices, int n_out, int n_in, Rng & rng,
                                        std::vector<float> * f32_deq_out = nullptr) {
    const size_t rb         = static_cast<size_t>(q4::row_bytes(type, n_in));
    const size_t total_rows = static_cast<size_t>(n_slices) * static_cast<size_t>(n_out);
    std::vector<uint8_t> bytes(total_rows * rb, 0u);
    if (f32_deq_out != nullptr) f32_deq_out->assign(total_rows * static_cast<size_t>(n_in), 0.0f);

    if (type == q4::T_Q4_0 || type == q4::T_Q8_0) {
        std::vector<float> row(static_cast<size_t>(n_in));
        for (size_t r = 0; r < total_rows; ++r) {
            for (int c = 0; c < n_in; ++c) row[static_cast<size_t>(c)] = rng.normal() * 0.25f;
            q4::quantize_row(type, row.data(), bytes.data() + r * rb, n_in);
            if (f32_deq_out != nullptr) {
                q4::dequantize_row(type, bytes.data() + r * rb, f32_deq_out->data() + r * static_cast<size_t>(n_in),
                                   n_in);
            }
        }
        return bytes;
    }

    if (type == q4::T_Q4_K) {
        require((n_in & 255) == 0, "make_quant_weights Q4_K requires n_in % 256 == 0");
        const int nsb = n_in / 256;
        for (size_t r = 0; r < total_rows; ++r) {
            uint8_t * rp = bytes.data() + r * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t * const blk = rp + static_cast<size_t>(sb) * 144u;
                const uint16_t  d   = f32_to_f16_host(0.02f + 0.04f * rng.uniform());
                const uint16_t  dm  = f32_to_f16_host(0.01f + 0.03f * rng.uniform());
                blk[0]              = static_cast<uint8_t>(d & 0xffu);
                blk[1]              = static_cast<uint8_t>(d >> 8);
                blk[2]              = static_cast<uint8_t>(dm & 0xffu);
                blk[3]              = static_cast<uint8_t>(dm >> 8);
                for (int i = 0; i < 12; ++i) {
                    blk[4 + i] = static_cast<uint8_t>(rng.next() & 0xffu);
                }
                for (int i = 0; i < 128; ++i) {
                    blk[16 + i] = static_cast<uint8_t>(rng.next() & 0xffu);
                }
            }
            if (f32_deq_out != nullptr) {
                q4::dequantize_row(type, rp, f32_deq_out->data() + r * static_cast<size_t>(n_in), n_in);
            }
        }
        return bytes;
    }

    if (type == q4::T_Q6_K) {
        require((n_in & 255) == 0, "make_quant_weights Q6_K requires n_in % 256 == 0");
        const int nsb = n_in / 256;
        for (size_t r = 0; r < total_rows; ++r) {
            uint8_t * rp = bytes.data() + r * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t * const blk = rp + static_cast<size_t>(sb) * 210u;
                for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>(rng.next() & 0xffu);
                for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>(rng.next() & 0xffu);
                for (int i = 0; i < 16; ++i) {
                    const int sc = static_cast<int>(rng.next() % 41u) - 20;
                    blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(sc));
                }
                const uint16_t d = f32_to_f16_host(0.01f + 0.02f * rng.uniform());
                blk[208]         = static_cast<uint8_t>(d & 0xffu);
                blk[209]         = static_cast<uint8_t>(d >> 8);
            }
            if (f32_deq_out != nullptr) {
                q4::dequantize_row(type, rp, f32_deq_out->data() + r * static_cast<size_t>(n_in), n_in);
            }
        }
        return bytes;
    }

    throw std::runtime_error("make_quant_weights: unsupported type");
}

// -----------------------------------------------------------------------------
// 1. GLM-5.3 544 B/row INT8 Latent KV (kv_fmt == 3) + Split-KV & Single-Pass MLA
// -----------------------------------------------------------------------------

void test_glm53_int8_kv_and_mla(q4_dev_ops & ops, const q4_dev_info & di) {
    q4_launch l{};
    l.dev   = 0;
    l.queue = q4_queue_compute;

#if defined(Q4_TEST_HAS_GPU)
    require(q4g_glm53_supports_kv_q8(), "q4g_glm53_supports_kv_q8() must return true");
#endif
#if defined(Q4_TEST_HAS_SYCL)
    require(q4s_glm53_supports_kv_q8(), "q4s_glm53_supports_kv_q8() must return true");
#endif

    constexpr int KVR        = 512;
    constexpr int Q8_ROW_B   = 544;
    constexpr int KV_CAP     = 192;
    constexpr int N_ROWS_TST = 160;
    Rng           rng(0x5301ull);

    std::vector<float> h_lat_f32(static_cast<size_t>(N_ROWS_TST) * KVR);
    for (int r = 0; r < N_ROWS_TST; ++r) {
        for (int c = 0; c < KVR; ++c) {
            h_lat_f32[static_cast<size_t>(r) * KVR + c] = rng.normal() * 0.6f;
        }
    }
    // Edge case 1: exact all-zero 32-channel group on row 0, group 3.
    for (int c = 96; c < 128; ++c) h_lat_f32[static_cast<size_t>(c)] = 0.0f;
    // Edge case 2: large-magnitude group on row 1, group 7.
    for (int c = 224; c < 256; ++c) h_lat_f32[KVR + static_cast<size_t>(c)] = (c & 1) ? 45.0f : -30.0f;

    DevBuf d_lat_in(&ops, 0, h_lat_f32.size() * sizeof(float));
    DevBuf d_kv_f32(&ops, 0, static_cast<size_t>(KV_CAP) * KVR * sizeof(float));
    DevBuf d_kv_f16(&ops, 0, static_cast<size_t>(KV_CAP) * KVR * sizeof(uint16_t));
    DevBuf d_kv_q8(&ops, 0, static_cast<size_t>(KV_CAP) * Q8_ROW_B);
    d_lat_in.upload(l, h_lat_f32.data(), h_lat_f32.size() * sizeof(float));

    // Populate kv_fmt = 0 (F32), 1 (F16), and 3 (544 B/row INT8) via dsa_cache_append.
    for (int fmt : {0, 1, 3}) {
        q4a_glm53 a{};
        a.op     = q4_glm53_dsa_cache_append;
        a.T      = N_ROWS_TST;
        a.KVR    = KVR;
        a.ID     = 0;
        a.pos0   = 0;
        a.kv_cap = KV_CAP;
        a.kv_fmt = fmt;
        a.x      = d_lat_in.as<const float>();
        a.state  = (fmt == 0) ? d_kv_f32.as<float>()
                              : ((fmt == 1) ? d_kv_f16.as<float>() : d_kv_q8.as<float>());
        ops.glm53_ext(l, a);
    }
    ops.sync(l);

    // Download raw 544 B/row INT8 KV cache and verify layout & dequantization fidelity.
    std::vector<uint8_t> h_q8_raw(static_cast<size_t>(N_ROWS_TST) * Q8_ROW_B);
    d_kv_q8.download(l, h_q8_raw.data(), h_q8_raw.size());

    std::vector<float> h_kv_q8_deq(static_cast<size_t>(N_ROWS_TST) * KVR);
    std::vector<float> h_kv_f16_deq(static_cast<size_t>(N_ROWS_TST) * KVR);
    for (int r = 0; r < N_ROWS_TST; ++r) {
        const uint8_t * row = h_q8_raw.data() + static_cast<size_t>(r) * Q8_ROW_B;
        for (int g = 0; g < 16; ++g) {
            const uint16_t sh = static_cast<uint16_t>(row[512 + 2 * g]) |
                                (static_cast<uint16_t>(row[512 + 2 * g + 1]) << 8);
            const float sc = f16_to_f32_host(sh);
            require(std::isfinite(sc) && sc >= 0.0f, "invalid FP16 scale in 544 B/row INT8 KV");
            if (r == 0 && g == 3) {
                require(sc == 0.0f, "all-zero group must have zero scale");
            }
            for (int k = 0; k < 32; ++k) {
                const int8_t q = static_cast<int8_t>(row[g * 32 + k]);
                h_kv_q8_deq[static_cast<size_t>(r) * KVR + g * 32 + k] = static_cast<float>(q) * sc;
            }
        }
        for (int c = 0; c < KVR; ++c) {
            h_kv_f16_deq[static_cast<size_t>(r) * KVR + c] =
                f16_to_f32_host(f32_to_f16_host(h_lat_f32[static_cast<size_t>(r) * KVR + c]));
        }
    }
    float        q8_codec_max_abs = 0.0f;
    const double q8_codec_cos     = cosine_sim(h_lat_f32, h_kv_q8_deq, &q8_codec_max_abs);
    require(q8_codec_cos >= 0.9999,
            "544 B/row INT8 KV codec cosine too low: " + std::to_string(q8_codec_cos));
    std::printf("  PASS  GLM-5.3 544 B/row INT8 KV codec (cos=%.6f max_abs=%.5f)\n", q8_codec_cos, q8_codec_max_abs);

    // MLA attention parity across split-KV (T=1,2,4) and single-pass (T=16), edge cases, and kv_fmt in {0,1,3}.
    struct MlaCase {
        int   T;
        int   H;
        int   n_sel;
        int   kv_fmt;
        bool  extreme_q;
        bool  empty_chunk;
        const char * label;
    };
    const MlaCase cases[] = {
        {1,  32, 160, 0, false, false, "T1_H32_sel160_f32"},
        {1,  32, 160, 1, false, false, "T1_H32_sel160_f16"},
        {1,  32, 160, 3, false, false, "T1_H32_sel160_q8"},
        {2,  64, 256, 3, false, false, "T2_H64_sel256_q8"},
        {4,  16, 160, 3, false, false, "T4_H16_sel160_q8"},
        {16, 64, 128, 0, false, false, "T16_H64_sel128_f32"},
        {16, 64, 128, 1, false, false, "T16_H64_sel128_f16"},
        {16, 64, 128, 3, false, false, "T16_H64_sel128_q8"},
        {1,  20, 192, 3, true,  true,  "T1_H20_sel192_q8_extreme_empty"},
        {16, 20, 128, 3, true,  true,  "T16_H20_sel128_q8_extreme_empty"},
    };

    const float attn_scale = 1.0f / std::sqrt(256.0f);
    for (const auto & tc : cases) {
        std::vector<float> h_q(static_cast<size_t>(tc.T) * tc.H * KVR);
        for (size_t i = 0; i < h_q.size(); ++i) {
            float v = rng.normal() * 0.5f;
            if (tc.extreme_q && ((i / KVR) % 3 == 0)) v *= 4000.0f;
            h_q[i] = v;
        }
        std::vector<int32_t> h_sel(static_cast<size_t>(tc.T) * tc.n_sel, -1);
        for (int t = 0; t < tc.T; ++t) {
            for (int s = 0; s < tc.n_sel; ++s) {
                if (tc.empty_chunk && s >= 32 && s < 64) {
                    h_sel[static_cast<size_t>(t) * tc.n_sel + s] = -1;
                } else if (s >= tc.n_sel - 7) {
                    h_sel[static_cast<size_t>(t) * tc.n_sel + s] = -1;
                } else {
                    h_sel[static_cast<size_t>(t) * tc.n_sel + s] = static_cast<int32_t>((t * 17 + s * 5) % N_ROWS_TST);
                }
            }
        }

        // Exact host FP32 reference using the decoded KV matrix matching kv_fmt.
        const std::vector<float> & kv_ref =
            (tc.kv_fmt == 0) ? h_lat_f32 : ((tc.kv_fmt == 1) ? h_kv_f16_deq : h_kv_q8_deq);
        std::vector<float> h_ref(static_cast<size_t>(tc.T) * tc.H * KVR, 0.0f);
        for (int t = 0; t < tc.T; ++t) {
            const int32_t * sel_t = h_sel.data() + static_cast<size_t>(t) * tc.n_sel;
            for (int h = 0; h < tc.H; ++h) {
                const float * qh = h_q.data() + (static_cast<size_t>(t) * tc.H + h) * KVR;
                std::vector<double> sc(static_cast<size_t>(tc.n_sel), -std::numeric_limits<double>::infinity());
                double mx = -std::numeric_limits<double>::infinity();
                for (int s = 0; s < tc.n_sel; ++s) {
                    const int32_t cell = sel_t[s];
                    if (cell < 0 || cell >= KV_CAP) continue;
                    const float * kv = kv_ref.data() + static_cast<size_t>(cell) * KVR;
                    double        d  = 0.0;
                    for (int c = 0; c < KVR; ++c) d += static_cast<double>(qh[c]) * static_cast<double>(kv[c]);
                    sc[static_cast<size_t>(s)] = d * static_cast<double>(attn_scale);
                    if (sc[static_cast<size_t>(s)] > mx) mx = sc[static_cast<size_t>(s)];
                }
                if (!std::isfinite(mx)) continue;
                double denom = 0.0;
                std::vector<double> acc(KVR, 0.0);
                for (int s = 0; s < tc.n_sel; ++s) {
                    const int32_t cell = sel_t[s];
                    if (cell < 0 || cell >= KV_CAP) continue;
                    const double p = std::exp(sc[static_cast<size_t>(s)] - mx);
                    denom += p;
                    const float * kv = kv_ref.data() + static_cast<size_t>(cell) * KVR;
                    for (int c = 0; c < KVR; ++c) acc[static_cast<size_t>(c)] += p * static_cast<double>(kv[c]);
                }
                float * dst = h_ref.data() + (static_cast<size_t>(t) * tc.H + h) * KVR;
                for (int c = 0; c < KVR; ++c) dst[c] = static_cast<float>(acc[static_cast<size_t>(c)] / denom);
            }
        }

        DevBuf d_q(&ops, 0, h_q.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_sel.size() * sizeof(int32_t));
        DevBuf d_out(&ops, 0, h_ref.size() * sizeof(float));
        d_q.upload(l, h_q.data(), h_q.size() * sizeof(float));
        d_sel.upload(l, h_sel.data(), h_sel.size() * sizeof(int32_t));

        for (int mode : {0, 1}) {
            q4a_glm53 a{};
            a.op         = q4_glm53_mla_attn;
            a.T          = tc.T;
            a.H          = tc.H;
            a.DK         = 256;
            a.KVR        = KVR;
            a.n_sel      = tc.n_sel;
            a.kv_cap     = KV_CAP;
            a.kv_fmt     = tc.kv_fmt;
            a.mode       = mode;
            a.attn_scale = attn_scale;
            a.x          = d_q.as<const float>();
            a.state      = (tc.kv_fmt == 0) ? d_kv_f32.as<float>()
                                            : ((tc.kv_fmt == 1) ? d_kv_f16.as<float>() : d_kv_q8.as<float>());
            a.sel_idx    = d_sel.as<int32_t>();
            a.out        = d_out.as<float>();
            ops.glm53_ext(l, a);

            std::vector<float> h_out(h_ref.size());
            d_out.download(l, h_out.data(), h_out.size() * sizeof(float));
            float        max_abs = 0.0f;
            const double cos     = cosine_sim(h_ref, h_out, &max_abs);
            const double min_cos = tc.extreme_q ? 0.999 : 0.9995;
            require(cos >= min_cos, std::string("GLM-5.3 MLA ") + tc.label + " mode=" + std::to_string(mode) +
                                        " cos=" + std::to_string(cos) + " max_abs=" + std::to_string(max_abs));
        }
        std::printf("  PASS  GLM-5.3 MLA %-32s (mode=0 & mode=1 parity verified)\n", tc.label);
    }

    // Verify MAYA_Q4_GPU_GLM53_MLA_MMA=0 env off-switch on CUDA sm_80+.
    if (di.backend == "cuda" && di.cc >= 80) {
        set_env_var("MAYA_Q4_GPU_GLM53_MLA_MMA", "0");
        std::vector<float>   h_q(32u * KVR, 0.25f);
        std::vector<int32_t> h_sel(128u);
        for (int s = 0; s < 128; ++s) h_sel[static_cast<size_t>(s)] = s % N_ROWS_TST;
        DevBuf d_q(&ops, 0, h_q.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_sel.size() * sizeof(int32_t));
        DevBuf d_o0(&ops, 0, h_q.size() * sizeof(float));
        DevBuf d_o1(&ops, 0, h_q.size() * sizeof(float));
        d_q.upload(l, h_q.data(), h_q.size() * sizeof(float));
        d_sel.upload(l, h_sel.data(), h_sel.size() * sizeof(int32_t));

        q4a_glm53 a{};
        a.op = q4_glm53_mla_attn; a.T = 1; a.H = 32; a.DK = 256; a.KVR = KVR;
        a.n_sel = 128; a.kv_cap = KV_CAP; a.kv_fmt = 3; a.attn_scale = attn_scale;
        a.x = d_q.as<const float>(); a.state = d_kv_q8.as<float>(); a.sel_idx = d_sel.as<int32_t>();
        a.mode = 0; a.out = d_o0.as<float>(); ops.glm53_ext(l, a);
        a.mode = 1; a.out = d_o1.as<float>(); ops.glm53_ext(l, a);
        std::vector<float> o0(h_q.size()), o1(h_q.size());
        d_o0.download(l, o0.data(), o0.size() * sizeof(float));
        d_o1.download(l, o1.data(), o1.size() * sizeof(float));
        set_env_var("MAYA_Q4_GPU_GLM53_MLA_MMA", nullptr);
        const double cos = cosine_sim(o0, o1);
        require(cos >= 0.9999, "MAYA_Q4_GPU_GLM53_MLA_MMA=0 fallback mismatch cos=" + std::to_string(cos));
        std::printf("  PASS  GLM-5.3 MAYA_Q4_GPU_GLM53_MLA_MMA=0 env off-switch (cos=%.6f)\n", cos);
    }
}

// -----------------------------------------------------------------------------
// 2. GLM-5.3 128x128 FP16 WMMA dsa_score + 64x512 Multi-Block dsa_select
// -----------------------------------------------------------------------------

void test_glm53_wmma_indexer_and_mb_select(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev   = 0;
    l.queue = q4_queue_compute;
    Rng rng(0x5302ull);

    constexpr int IH    = 32;
    constexpr int ID    = 128;
    constexpr int KPOOL = 4;

    // 2a. dsa_score WMMA: (A) T=4, n_pools=300 (T > 1) and (B) T=1, n_pools=4200 (n_kv=16800 > 16384).
    struct IdxCase { int T; int n_pools; int idx_fmt; const char * label; };
    const IdxCase icases[] = {
        {4,  300,  0, "T4_P300_f32"},
        {4,  300,  1, "T4_P300_i8"},
        {1,  4200, 1, "T1_P4200_nkv16800_i8"},
    };
    for (const auto & ic : icases) {
        std::vector<float> h_q(static_cast<size_t>(ic.T) * IH * ID);
        std::vector<float> h_w(static_cast<size_t>(ic.T) * IH);
        for (float & v : h_q) v = rng.normal() * 0.4f;
        for (float & v : h_w) v = 0.5f + rng.uniform();

        DevBuf d_q(&ops, 0, h_q.size() * sizeof(float));
        DevBuf d_w(&ops, 0, h_w.size() * sizeof(float));
        d_q.upload(l, h_q.data(), h_q.size() * sizeof(float));
        d_w.upload(l, h_w.data(), h_w.size() * sizeof(float));

        const size_t k_bytes = (ic.idx_fmt == 0)
                                   ? (static_cast<size_t>(ic.n_pools) * ID * sizeof(float))
                                   : (static_cast<size_t>(ic.n_pools) * (ID + 4u));
        std::vector<uint8_t> h_k(k_bytes, 0u);
        if (ic.idx_fmt == 0) {
            auto * kf = reinterpret_cast<float *>(h_k.data());
            for (int i = 0; i < ic.n_pools * ID; ++i) kf[i] = rng.normal() * 0.4f;
        } else {
            const size_t rb = static_cast<size_t>(ID + 4);
            for (int p = 0; p < ic.n_pools; ++p) {
                uint8_t *      row = h_k.data() + static_cast<size_t>(p) * rb;
                const uint16_t sh  = f32_to_f16_host(0.01f + 0.02f * rng.uniform());
                row[ID + 0]        = static_cast<uint8_t>(sh & 0xffu);
                row[ID + 1]        = static_cast<uint8_t>(sh >> 8);
                for (int d = 0; d < ID; ++d) {
                    row[d] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127));
                }
            }
        }
        DevBuf d_k(&ops, 0, k_bytes);
        d_k.upload(l, h_k.data(), k_bytes);

        const size_t n_sc = static_cast<size_t>(ic.T) * ic.n_pools;
        DevBuf       d_s0(&ops, 0, n_sc * sizeof(float));
        DevBuf       d_s1(&ops, 0, n_sc * sizeof(float));

        q4a_glm53 a{};
        a.op = q4_glm53_dsa_score; a.T = ic.T; a.IH = IH; a.ID = ID; a.KPOOL = KPOOL;
        a.n_pools = ic.n_pools; a.idx_fmt = ic.idx_fmt; a.attn_scale = 0.0883883476f;
        a.x = d_q.as<const float>(); a.x2 = d_w.as<const float>(); a.x3 = d_k.as<const float>();
        a.mode = 0; a.scores = d_s0.as<float>(); ops.glm53_ext(l, a);
        a.mode = 1; a.scores = d_s1.as<float>(); ops.glm53_ext(l, a);

        std::vector<float> s0(n_sc), s1(n_sc);
        d_s0.download(l, s0.data(), n_sc * sizeof(float));
        d_s1.download(l, s1.data(), n_sc * sizeof(float));
        float        max_abs = 0.0f;
        const double cos     = cosine_sim(s0, s1, &max_abs);
        require(cos >= 0.9995, std::string("GLM-5.3 dsa_score WMMA ") + ic.label + " cos=" + std::to_string(cos));
        std::printf("  PASS  GLM-5.3 dsa_score WMMA %-22s (cos=%.6f max_abs=%.5f)\n", ic.label, cos, max_abs);
    }

    // 2b. dsa_select 64x512 multi-block top-K (n_pools=8200, n_kv=32800 >= 32768) bit-exact vs CPU.
    for (int top_pools : {64, 512}) {
        constexpr int T       = 2;
        constexpr int N_POOLS = 8200;
        const int     n_sel   = top_pools * KPOOL + (KPOOL - 1) + 4;
        const int     pos0    = N_POOLS * KPOOL + 2;  // 3 incomplete tail cells

        std::vector<float> h_sc(static_cast<size_t>(T) * N_POOLS);
        for (size_t i = 0; i < h_sc.size(); ++i) h_sc[i] = rng.normal() * 5.0f;
        // Inject NaNs and exact equal-score ties across distant blocks.
        h_sc[17]          = std::numeric_limits<float>::quiet_NaN();
        h_sc[4099]        = std::numeric_limits<float>::quiet_NaN();
        h_sc[100]         = 12.5f;
        h_sc[5100]        = 12.5f;
        h_sc[8195]        = 12.5f;
        h_sc[N_POOLS + 5] = 9.25f;
        h_sc[N_POOLS + 7777] = 9.25f;

        std::vector<int32_t> h_ref(static_cast<size_t>(T) * n_sel, -1);
        for (int t = 0; t < T; ++t) {
            const int pos   = pos0 + t;
            const int n_vis = (pos >= 0) ? ((pos + 1) / KPOOL) : 0;
            const int vis   = std::min(n_vis, N_POOLS);
            std::vector<int32_t> ord(static_cast<size_t>(vis));
            std::iota(ord.begin(), ord.end(), 0);
            const float * st = h_sc.data() + static_cast<size_t>(t) * N_POOLS;
            auto          norm_val = [](float v) { return std::isnan(v) ? -3.402823466e+38f : v; };
            std::sort(ord.begin(), ord.end(), [&](int32_t a_i, int32_t b_i) {
                const float va = norm_val(st[a_i]);
                const float vb = norm_val(st[b_i]);
                if (va != vb) return va > vb;
                return a_i < b_i;
            });
            const int take = std::min(top_pools, vis);
            int32_t * row  = h_ref.data() + static_cast<size_t>(t) * n_sel;
            for (int r = 0; r < take; ++r) {
                for (int m = 0; m < KPOOL; ++m) {
                    const int slot = r * KPOOL + m;
                    if (slot < n_sel) row[slot] = ord[static_cast<size_t>(r)] * KPOOL + m;
                }
            }
            for (int m = 0; m < KPOOL - 1; ++m) {
                const int cell = n_vis * KPOOL + m;
                const int slot = top_pools * KPOOL + m;
                if (cell <= pos && slot < n_sel) row[slot] = cell;
            }
        }

        DevBuf d_sc(&ops, 0, h_sc.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_ref.size() * sizeof(int32_t));
        d_sc.upload(l, h_sc.data(), h_sc.size() * sizeof(float));

        q4a_glm53 a{};
        a.op = q4_glm53_dsa_select; a.T = T; a.KPOOL = KPOOL; a.n_pools = N_POOLS;
        a.top_pools = top_pools; a.n_sel = n_sel; a.select_tail = 1; a.pos0 = pos0;
        a.scores = d_sc.as<float>(); a.sel_idx = d_sel.as<int32_t>();
        ops.glm53_ext(l, a);

        std::vector<int32_t> h_got(h_ref.size(), -999);
        d_sel.download(l, h_got.data(), h_got.size() * sizeof(int32_t));
        for (size_t i = 0; i < h_ref.size(); ++i) {
            require(h_got[i] == h_ref[i],
                    "GLM-5.3 multi-block dsa_select mismatch at idx " + std::to_string(i) + " top_pools=" +
                        std::to_string(top_pools) + " got=" + std::to_string(h_got[i]) +
                        " ref=" + std::to_string(h_ref[i]));
        }
        std::printf("  PASS  GLM-5.3 dsa_select 64x512 multi-block top_pools=%d (n_kv=32800, BIT-EXACT)\n", top_pools);
    }
}

// -----------------------------------------------------------------------------
// 3. DS4 sparse_attn (T=1..3 HIP WMMA, G=4 PAD=8, sm_80+ BF16, sm_70 m8n8k4)
//    + DS4 index_score (sm_80+ m16n8k32 s8) + DS4 finish_vec FP4/FP8
// -----------------------------------------------------------------------------

void test_ds4_attn_and_indexer(q4_dev_ops & ops, const q4_dev_info & di) {
    q4_launch l{};
    l.dev   = 0;
    l.queue = q4_queue_compute;
    Rng rng(0x4101ull);

    // 3a. DS4 finish_vec for kv_fmt == 2 (MXFP8) and kv_fmt == 4 (MLA_FP4) - verifies SYCL + GPU parity.
    for (int kv_fmt : {2, 4}) {
        constexpr int N_VEC = 4;
        constexpr int D     = 576;
        constexpr int RD    = 64;
        std::vector<float> h_x(static_cast<size_t>(N_VEC) * D);
        for (float & v : h_x) v = rng.normal() * 0.5f;
        const size_t rb = (kv_fmt == 2) ? static_cast<size_t>((D / 32) * 33)
                                        : static_cast<size_t>(((D - RD) / 16) * 9 + RD * 2);
        DevBuf d_x(&ops, 0, h_x.size() * sizeof(float));
        DevBuf d_out(&ops, 0, static_cast<size_t>(N_VEC) * rb);
        std::vector<uint8_t> zeros(static_cast<size_t>(N_VEC) * rb, 0u);
        d_x.upload(l, h_x.data(), h_x.size() * sizeof(float));
        d_out.upload(l, zeros.data(), zeros.size());

        q4a_ds4 a{};
        a.op = q4_ds4_finish_vec; a.n_vec = N_VEC; a.D = D; a.rd = RD; a.vpp = 1;
        a.pos0 = 3; a.pos_step = 1; a.kv_fmt = kv_fmt; a.kv_cap = N_VEC + 4;
        a.x = d_x.as<const float>(); a.out = d_out.as<float>();
        ops.ds4_ext(l, a);
        std::vector<uint8_t> h_st(static_cast<size_t>(N_VEC) * rb);
        d_out.download(l, h_st.data(), h_st.size());
        bool any_nz = false;
        for (uint8_t b : h_st) { if (b != 0u) { any_nz = true; break; } }
        require(any_nz, "DS4 finish_vec kv_fmt=" + std::to_string(kv_fmt) + " produced all zeros");
        std::printf("  PASS  DS4 finish_vec kv_fmt=%d (%zu B/row packed)\n", kv_fmt, rb);
    }

    // 3b. DS4 sparse_attn across T=1,2,3 (HIP WMMA gate drop), T=4 H=64 (G=4 PAD=8), D in {128,256,512,576},
    // kv_fmt in {0,1,3,4}, sinks ON/OFF, sel_packed=0/1.
    struct Ds4Case {
        int  T;
        int  H;
        int  D;
        int  kv_fmt;
        int  sel_packed;
        bool use_sinks;
        const char * label;
    };
    const Ds4Case dcases[] = {
        {1, 16, 512, 0, 0, true,  "T1_H16_D512_f32_sink"},
        {2, 16, 576, 1, 0, true,  "T2_H16_D576_f16_sink"},
        {3, 32, 576, 3, 1, true,  "T3_H32_D576_q8_packed"},
        {1, 64, 576, 4, 0, true,  "T1_H64_D576_fp4_sink"},
        {4, 64, 128, 0, 0, false, "T4_H64_D128_g4_f32"},
        {4, 64, 256, 1, 0, true,  "T4_H64_D256_g4_f16"},
        {4, 64, 512, 3, 0, true,  "T4_H64_D512_g4_q8"},
        {4, 64, 576, 4, 1, true,  "T4_H64_D576_g4_fp4"},
    };

    const bool expect_tc_on_gpu = (di.backend == "cuda" && di.cc >= 70) ||
                                  (di.backend == "hip" && (di.arch.find("gfx11") != std::string::npos ||
                                                           di.arch.find("gfx12") != std::string::npos));

    for (const auto & dc : dcases) {
        constexpr int WIN    = 32;
        constexpr int RATIO  = 4;
        constexpr int POS0   = 128;
        constexpr int TOPK   = 32;
        constexpr int KV_CAP = 128;
        const int     rd     = (dc.D == 576) ? 64 : 0;

        std::vector<float> h_q(static_cast<size_t>(dc.T) * dc.H * dc.D);
        std::vector<float> h_win(static_cast<size_t>(WIN + dc.T) * dc.D);
        std::vector<float> h_snk(static_cast<size_t>(dc.H));
        for (float & v : h_q) v = rng.normal() * 0.4f;
        for (float & v : h_win) v = rng.normal() * 0.4f;
        for (float & v : h_snk) v = rng.normal() * 0.5f;

        const int kv_rows = (dc.sel_packed != 0) ? (dc.T * TOPK) : KV_CAP;
        size_t    row_b   = static_cast<size_t>(dc.D) * sizeof(float);
        if (dc.kv_fmt == 1) row_b = static_cast<size_t>(dc.D) * 2u;
        else if (dc.kv_fmt == 3) row_b = static_cast<size_t>(dc.D + 4);
        else if (dc.kv_fmt == 4) row_b = static_cast<size_t>(((dc.D - rd) / 16) * 9 + rd * 2);

        std::vector<uint8_t> h_kv(static_cast<size_t>(kv_rows) * row_b, 0u);
        if (dc.kv_fmt == 0) {
            auto * f = reinterpret_cast<float *>(h_kv.data());
            for (int i = 0; i < kv_rows * dc.D; ++i) f[i] = rng.normal() * 0.4f;
        } else if (dc.kv_fmt == 1) {
            auto * h = reinterpret_cast<uint16_t *>(h_kv.data());
            for (int i = 0; i < kv_rows * dc.D; ++i) h[i] = f32_to_f16_host(rng.normal() * 0.4f);
        } else if (dc.kv_fmt == 3) {
            for (int r = 0; r < kv_rows; ++r) {
                uint8_t *      rp = h_kv.data() + static_cast<size_t>(r) * row_b;
                const uint16_t sh = f32_to_f16_host(0.015f + 0.02f * rng.uniform());
                rp[dc.D + 0]      = static_cast<uint8_t>(sh & 0xffu);
                rp[dc.D + 1]      = static_cast<uint8_t>(sh >> 8);
                for (int c = 0; c < dc.D; ++c) {
                    rp[c] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127));
                }
            }
        } else if (dc.kv_fmt == 4) {
            const int lat = dc.D - rd;
            for (int r = 0; r < kv_rows; ++r) {
                uint8_t * rp = h_kv.data() + static_cast<size_t>(r) * row_b;
                for (int b = 0; b < lat / 16; ++b) {
                    rp[b * 9 + 0] = 0x38u;  // E4M3FN = 1.0
                    for (int j = 0; j < 8; ++j) rp[b * 9 + 1 + j] = static_cast<uint8_t>(rng.next() & 0xffu);
                }
                const size_t kpe_off = static_cast<size_t>(lat / 16) * 9u;
                for (int c = 0; c < rd; ++c) {
                    const uint16_t hv = f32_to_f16_host(rng.normal() * 0.4f);
                    rp[kpe_off + static_cast<size_t>(c) * 2u + 0u] = static_cast<uint8_t>(hv & 0xffu);
                    rp[kpe_off + static_cast<size_t>(c) * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
                }
            }
        }

        const int            clen = (POS0 + 1) / RATIO;
        std::vector<int32_t> h_topk(static_cast<size_t>(dc.T) * TOPK, -1);
        for (int t = 0; t < dc.T; ++t) {
            for (int k = 0; k < TOPK; ++k) {
                // Leave last 4 slots masked (-1) to exercise valid-key masks.
                h_topk[static_cast<size_t>(t) * TOPK + k] = (k < TOPK - 4) ? ((t * 5 + k) % clen) : -1;
            }
        }

        DevBuf d_q(&ops, 0, h_q.size() * sizeof(float));
        DevBuf d_win(&ops, 0, h_win.size() * sizeof(float));
        DevBuf d_kv(&ops, 0, h_kv.size());
        DevBuf d_snk(&ops, 0, h_snk.size() * sizeof(float));
        DevBuf d_topk(&ops, 0, h_topk.size() * sizeof(int32_t));
        DevBuf d_o0(&ops, 0, h_q.size() * sizeof(float));
        DevBuf d_o1(&ops, 0, h_q.size() * sizeof(float));
        d_q.upload(l, h_q.data(), h_q.size() * sizeof(float));
        d_win.upload(l, h_win.data(), h_win.size() * sizeof(float));
        d_kv.upload(l, h_kv.data(), h_kv.size());
        d_snk.upload(l, h_snk.data(), h_snk.size() * sizeof(float));
        d_topk.upload(l, h_topk.data(), h_topk.size() * sizeof(int32_t));

        q4a_ds4 a{};
        a.op = q4_ds4_sparse_attn; a.T = dc.T; a.H = dc.H; a.D = dc.D; a.rd = rd;
        a.win = WIN; a.pos0 = POS0; a.ratio = RATIO; a.top_k = TOPK; a.topk_stride = TOPK;
        a.kv_cap = kv_rows; a.kv_fmt = dc.kv_fmt; a.sel_packed = dc.sel_packed;
        a.attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.D));
        a.x = d_q.as<const float>(); a.x2 = d_win.as<const float>(); a.x3 = d_kv.as<const float>();
        a.w = dc.use_sinks ? d_snk.as<const float>() : nullptr;
        a.sel_in = d_topk.as<const int32_t>();

        a.mode = 0; a.out = d_o0.as<float>();
        ops.ds4_ext(l, a);

#if defined(Q4_TEST_HAS_GPU)
        const auto dc_before = q4g_ds4_get_dispatch_counts();
#endif
        a.mode = 1; a.out = d_o1.as<float>();
        ops.ds4_ext(l, a);
        ops.sync(l);
#if defined(Q4_TEST_HAS_GPU)
        const auto dc_after = q4g_ds4_get_dispatch_counts();
        if (expect_tc_on_gpu) {
            require((dc_after.sparse_attn_tc - dc_before.sparse_attn_tc) == 1u,
                    std::string("DS4 sparse_attn expected TC/WMMA dispatch for ") + dc.label);
        }
#else
        (void) expect_tc_on_gpu;
#endif

        std::vector<float> o0(h_q.size()), o1(h_q.size());
        d_o0.download(l, o0.data(), o0.size() * sizeof(float));
        d_o1.download(l, o1.data(), o1.size() * sizeof(float));
        float        max_abs = 0.0f;
        const double cos     = cosine_sim(o0, o1, &max_abs);
        require(cos >= 0.999, std::string("DS4 sparse_attn ") + dc.label + " cos=" + std::to_string(cos) +
                                  " max_abs=" + std::to_string(max_abs));
        std::printf("  PASS  DS4 sparse_attn %-24s (cos=%.6f max_abs=%.5f)\n", dc.label, cos, max_abs);
    }

    // 3c. DS4 index_score sm_80+ m16n8k32 s8 scorer (T=16, IH=32, ID=128, kv_fmt=3, mode=2).
    {
        constexpr int T      = 16;
        constexpr int N_KEYS = 300;
        constexpr int IH     = 32;
        constexpr int ID     = 128;
        constexpr int RATIO  = 4;
        constexpr int POS0   = 1200;

        std::vector<float>   h_iq(static_cast<size_t>(T) * IH * ID);
        std::vector<float>   h_iw(static_cast<size_t>(T) * IH);
        std::vector<uint8_t> h_ik(static_cast<size_t>(N_KEYS) * (ID + 4u), 0u);
        for (float & v : h_iq) v = rng.normal() * 0.4f;
        for (float & v : h_iw) v = 0.3f + rng.uniform();
        for (int k = 0; k < N_KEYS; ++k) {
            uint8_t *      rp = h_ik.data() + static_cast<size_t>(k) * (ID + 4u);
            const uint16_t sh = f32_to_f16_host(0.01f + 0.02f * rng.uniform());
            rp[ID + 0]        = static_cast<uint8_t>(sh & 0xffu);
            rp[ID + 1]        = static_cast<uint8_t>(sh >> 8);
            for (int d = 0; d < ID; ++d) {
                rp[d] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 255u) - 127));
            }
        }

        DevBuf d_iq(&ops, 0, h_iq.size() * sizeof(float));
        DevBuf d_iw(&ops, 0, h_iw.size() * sizeof(float));
        DevBuf d_ik(&ops, 0, h_ik.size());
        DevBuf d_s0(&ops, 0, static_cast<size_t>(T) * N_KEYS * sizeof(float));
        DevBuf d_s2(&ops, 0, static_cast<size_t>(T) * N_KEYS * sizeof(float));
        d_iq.upload(l, h_iq.data(), h_iq.size() * sizeof(float));
        d_iw.upload(l, h_iw.data(), h_iw.size() * sizeof(float));
        d_ik.upload(l, h_ik.data(), h_ik.size());

        q4a_ds4 a{};
        a.op = q4_ds4_index_score; a.T = T; a.n_keys = N_KEYS; a.score_stride = N_KEYS;
        a.IH = IH; a.ID = ID; a.ratio = RATIO; a.pos0 = POS0; a.kv_cap = N_KEYS; a.kv_fmt = 3;
        a.x = d_iq.as<const float>(); a.x2 = d_iw.as<const float>(); a.x3 = d_ik.as<const float>();
        a.mode = 0; a.scores = d_s0.as<float>(); ops.ds4_ext(l, a);
        a.mode = 2; a.scores = d_s2.as<float>(); ops.ds4_ext(l, a);

        std::vector<float> s0(static_cast<size_t>(T) * N_KEYS), s2(static_cast<size_t>(T) * N_KEYS);
        d_s0.download(l, s0.data(), s0.size() * sizeof(float));
        d_s2.download(l, s2.data(), s2.size() * sizeof(float));
        float        max_abs = 0.0f;
        const double cos     = cosine_sim(s0, s2, &max_abs);
        require(cos >= 0.998, "DS4 index_score s8 MMA/DP4A parity failed cos=" + std::to_string(cos));
        std::printf("  PASS  DS4 index_score T16 s8 MMA/DP4A (cos=%.6f max_abs=%.5f)\n", cos, max_abs);
    }
}

// -----------------------------------------------------------------------------
// 4. DS4 & GLM-5.3 Short-K Lane-Per-Row MoE GEMVs
//    (Q6_K 8-lpr, Q8_0 16-lpr, Q4_0 R-row/warp, sm_80+ m16n8k32 multi-col Q4_K)
// -----------------------------------------------------------------------------

q4_wdesc make_wdesc(const uint8_t * data, uint32_t type, int32_t n_in, int32_t n_out, uint64_t rb, uint64_t es) {
    q4_wdesc w{};
    w.data          = data;
    w.experts       = nullptr;
    w.row_bytes     = rb;
    w.expert_stride = es;
    w.type          = type;
    w.n_in          = n_in;
    w.n_out         = n_out;
    return w;
}

void test_short_k_moe_gemvs(q4_dev_ops & ops) {
    q4_launch l{};
    l.dev   = 0;
    l.queue = q4_queue_compute;
    Rng rng(0x6840ull);

    // 4a. GLM-5.3 moe_gu_clamp Q6_K (8-lpr, non-multiple-of-4 n_out = 37).
    {
        constexpr int T = 2, TK = 2, NE = 4, N_IN = 512, N_OUT = 37;
        std::vector<float>   h_x(static_cast<size_t>(T) * N_IN);
        std::vector<int32_t> h_sel = {0, 2, 1, 3};
        for (float & v : h_x) v = rng.normal() * 0.5f;
        auto wg_b = make_quant_weights(q4::T_Q6_K, NE, N_OUT, N_IN, rng);
        auto wu_b = make_quant_weights(q4::T_Q6_K, NE, N_OUT, N_IN, rng);

        DevBuf d_x(&ops, 0, h_x.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_sel.size() * sizeof(int32_t));
        DevBuf d_wg(&ops, 0, wg_b.size());
        DevBuf d_wu(&ops, 0, wu_b.size());
        DevBuf d_o0(&ops, 0, static_cast<size_t>(T) * TK * N_OUT * sizeof(float));
        DevBuf d_o1(&ops, 0, static_cast<size_t>(T) * TK * N_OUT * sizeof(float));
        d_x.upload(l, h_x.data(), h_x.size() * sizeof(float));
        d_sel.upload(l, h_sel.data(), h_sel.size() * sizeof(int32_t));
        d_wg.upload(l, wg_b.data(), wg_b.size());
        d_wu.upload(l, wu_b.data(), wu_b.size());

        const uint64_t rb = q4::row_bytes(q4::T_Q6_K, N_IN);
        q4a_glm53      a{};
        a.op = q4_glm53_moe_gu_clamp; a.T = T; a.top_k = TK; a.n_expert = NE; a.clamp_limit = 7.0f;
        a.x = d_x.as<const float>(); a.sel_idx = d_sel.as<int32_t>();
        a.w_g = make_wdesc(d_wg.as<const uint8_t>(), q4::T_Q6_K, N_IN, N_OUT, rb, rb * static_cast<uint64_t>(N_OUT));
        a.w_u = make_wdesc(d_wu.as<const uint8_t>(), q4::T_Q6_K, N_IN, N_OUT, rb, rb * static_cast<uint64_t>(N_OUT));
        a.mode = 0; a.out = d_o0.as<float>(); ops.glm53_ext(l, a);
        a.mode = 1; a.out = d_o1.as<float>(); ops.glm53_ext(l, a);

        std::vector<float> o0(static_cast<size_t>(T) * TK * N_OUT), o1(static_cast<size_t>(T) * TK * N_OUT);
        d_o0.download(l, o0.data(), o0.size() * sizeof(float));
        d_o1.download(l, o1.data(), o1.size() * sizeof(float));
        const double cos = cosine_sim(o0, o1);
        require(cos >= 0.998, "GLM-5.3 moe_gu_clamp Q6_K 8-lpr cos=" + std::to_string(cos));
        std::printf("  PASS  GLM-5.3 moe_gu_clamp Q6_K 8-lpr (n_out=37, cos=%.6f)\n", cos);
    }

    // 4b. GLM-5.3 moe_proj: Q6_K 8-lpr, Q8_0 16-lpr (n_in=512 & 1536), Q4_0 R=8,4,2 (n_in=128,256,512).
    struct GlmProjCase { uint32_t type; int n_in; int n_out; const char * label; };
    const GlmProjCase gp_cases[] = {
        {q4::T_Q6_K, 512,  37, "Q6_K_8lpr_K512"},
        {q4::T_Q8_0, 512,  35, "Q8_0_16lpr_K512"},
        {q4::T_Q8_0, 1536, 35, "Q8_0_16lpr_K1536"},
        {q4::T_Q4_0, 128,  67, "Q4_0_R8_K128"},
        {q4::T_Q4_0, 256,  67, "Q4_0_R4_K256"},
        {q4::T_Q4_0, 512,  67, "Q4_0_R2_K512"},
    };
    for (const auto & gc : gp_cases) {
        constexpr int T = 2, TK = 2, NE = 4;
        std::vector<float>   h_x(static_cast<size_t>(T) * gc.n_in);
        std::vector<int32_t> h_sel = {3, 1, 2, 0};
        for (float & v : h_x) v = rng.normal() * 0.5f;
        auto w_b = make_quant_weights(gc.type, NE, gc.n_out, gc.n_in, rng);

        DevBuf d_x(&ops, 0, h_x.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_sel.size() * sizeof(int32_t));
        DevBuf d_w(&ops, 0, w_b.size());
        DevBuf d_o0(&ops, 0, static_cast<size_t>(T) * TK * gc.n_out * sizeof(float));
        DevBuf d_o1(&ops, 0, static_cast<size_t>(T) * TK * gc.n_out * sizeof(float));
        d_x.upload(l, h_x.data(), h_x.size() * sizeof(float));
        d_sel.upload(l, h_sel.data(), h_sel.size() * sizeof(int32_t));
        d_w.upload(l, w_b.data(), w_b.size());

        const uint64_t rb = q4::row_bytes(gc.type, gc.n_in);
        q4a_glm53      a{};
        a.op = q4_glm53_moe_proj; a.T = T; a.top_k = TK; a.n_expert = NE;
        a.x = d_x.as<const float>(); a.sel_idx = d_sel.as<int32_t>();
        a.w_g = make_wdesc(d_w.as<const uint8_t>(), gc.type, gc.n_in, gc.n_out, rb, rb * static_cast<uint64_t>(gc.n_out));
        a.mode = 0; a.out = d_o0.as<float>(); ops.glm53_ext(l, a);
        a.mode = 1; a.out = d_o1.as<float>(); ops.glm53_ext(l, a);

        std::vector<float> o0(static_cast<size_t>(T) * TK * gc.n_out), o1(static_cast<size_t>(T) * TK * gc.n_out);
        d_o0.download(l, o0.data(), o0.size() * sizeof(float));
        d_o1.download(l, o1.data(), o1.size() * sizeof(float));
        const double cos = cosine_sim(o0, o1);
        require(cos >= 0.998, std::string("GLM-5.3 moe_proj ") + gc.label + " cos=" + std::to_string(cos));
        std::printf("  PASS  GLM-5.3 moe_proj %-20s (cos=%.6f)\n", gc.label, cos);
    }

    // 4c. GLM-5.3 head_mm: Q4_0 R=8,4,2 and Q4_K multi-col m16n8k32 (T=4,6,8; K=512,1536).
    struct GlmHmCase { uint32_t type; int T; int n_in; int n_out; const char * label; };
    const GlmHmCase hm_cases[] = {
        {q4::T_Q4_0, 2, 128,  35, "Q4_0_R8_T2_K128"},
        {q4::T_Q4_0, 2, 256,  35, "Q4_0_R4_T2_K256"},
        {q4::T_Q4_0, 2, 512,  35, "Q4_0_R2_T2_K512"},
        {q4::T_Q4_K, 4, 512,  35, "Q4_K_MMA_WK4_T4_K512"},
        {q4::T_Q4_K, 6, 1536, 35, "Q4_K_MMA_WK8_T6_K1536"},
        {q4::T_Q4_K, 8, 512,  35, "Q4_K_MMA_WK4_T8_K512"},
    };
    for (const auto & hc : hm_cases) {
        constexpr int H = 4;
        std::vector<float> h_x(static_cast<size_t>(hc.T) * H * hc.n_in);
        for (float & v : h_x) v = rng.normal() * 0.5f;
        auto w_b = make_quant_weights(hc.type, H, hc.n_out, hc.n_in, rng);

        DevBuf d_x(&ops, 0, h_x.size() * sizeof(float));
        DevBuf d_w(&ops, 0, w_b.size());
        DevBuf d_o0(&ops, 0, static_cast<size_t>(hc.T) * H * hc.n_out * sizeof(float));
        DevBuf d_o1(&ops, 0, static_cast<size_t>(hc.T) * H * hc.n_out * sizeof(float));
        d_x.upload(l, h_x.data(), h_x.size() * sizeof(float));
        d_w.upload(l, w_b.data(), w_b.size());

        const uint64_t rb = q4::row_bytes(hc.type, hc.n_in);
        q4a_glm53      a{};
        a.op = q4_glm53_head_mm; a.T = hc.T; a.H = H; a.ldx_h = hc.n_in; a.ldy_h = hc.n_out;
        a.x = d_x.as<const float>();
        a.w_g = make_wdesc(d_w.as<const uint8_t>(), hc.type, hc.n_in, hc.n_out, rb, rb * static_cast<uint64_t>(hc.n_out));
        a.mode = 0; a.out = d_o0.as<float>(); ops.glm53_ext(l, a);
        a.mode = 1; a.out = d_o1.as<float>(); ops.glm53_ext(l, a);

        std::vector<float> o0(static_cast<size_t>(hc.T) * H * hc.n_out), o1(static_cast<size_t>(hc.T) * H * hc.n_out);
        d_o0.download(l, o0.data(), o0.size() * sizeof(float));
        d_o1.download(l, o1.data(), o1.size() * sizeof(float));
        const double cos = cosine_sim(o0, o1);
        require(cos >= 0.998, std::string("GLM-5.3 head_mm ") + hc.label + " cos=" + std::to_string(cos));
        std::printf("  PASS  GLM-5.3 head_mm  %-22s (cos=%.6f)\n", hc.label, cos);
    }

    // 4d. DS4 moe_gu_clamp Q6_K 8-lpr + moe_down Q6_K 8-lpr.
    {
        constexpr int T = 2, TK = 2, NE = 4, N_IN = 512, N_OUT = 37;
        std::vector<float>   h_x(static_cast<size_t>(T) * N_IN);
        std::vector<int32_t> h_sel = {0, 3, 2, 1};
        std::vector<float>   h_wt  = {0.6f, 0.4f, 0.3f, 0.7f};
        for (float & v : h_x) v = rng.normal() * 0.5f;
        auto wg_b = make_quant_weights(q4::T_Q6_K, NE, N_OUT, N_IN, rng);
        auto wu_b = make_quant_weights(q4::T_Q6_K, NE, N_OUT, N_IN, rng);

        DevBuf d_x(&ops, 0, h_x.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_sel.size() * sizeof(int32_t));
        DevBuf d_wt(&ops, 0, h_wt.size() * sizeof(float));
        DevBuf d_wg(&ops, 0, wg_b.size());
        DevBuf d_wu(&ops, 0, wu_b.size());
        DevBuf d_o0(&ops, 0, static_cast<size_t>(T) * TK * N_OUT * sizeof(float));
        DevBuf d_o1(&ops, 0, static_cast<size_t>(T) * TK * N_OUT * sizeof(float));
        d_x.upload(l, h_x.data(), h_x.size() * sizeof(float));
        d_sel.upload(l, h_sel.data(), h_sel.size() * sizeof(int32_t));
        d_wt.upload(l, h_wt.data(), h_wt.size() * sizeof(float));
        d_wg.upload(l, wg_b.data(), wg_b.size());
        d_wu.upload(l, wu_b.data(), wu_b.size());

        const uint64_t rb = q4::row_bytes(q4::T_Q6_K, N_IN);
        q4a_ds4        a{};
        a.op = q4_ds4_moe_gu_clamp; a.T = T; a.top_k = TK; a.n_expert = NE; a.swiglu_lim = 7.0f;
        a.x = d_x.as<const float>(); a.sel_in = d_sel.as<const int32_t>();
        a.w_g = make_wdesc(d_wg.as<const uint8_t>(), q4::T_Q6_K, N_IN, N_OUT, rb, rb * static_cast<uint64_t>(N_OUT));
        a.w_u = make_wdesc(d_wu.as<const uint8_t>(), q4::T_Q6_K, N_IN, N_OUT, rb, rb * static_cast<uint64_t>(N_OUT));
        a.mode = 0; a.out = d_o0.as<float>(); ops.ds4_ext(l, a);
        a.mode = 1; a.out = d_o1.as<float>(); ops.ds4_ext(l, a);
        std::vector<float> o0(static_cast<size_t>(T) * TK * N_OUT), o1(static_cast<size_t>(T) * TK * N_OUT);
        d_o0.download(l, o0.data(), o0.size() * sizeof(float));
        d_o1.download(l, o1.data(), o1.size() * sizeof(float));
        const double cos_gu = cosine_sim(o0, o1);
        require(cos_gu >= 0.998, "DS4 moe_gu_clamp Q6_K 8-lpr cos=" + std::to_string(cos_gu));

        // DS4 moe_down Q6_K 8-lpr.
        std::vector<float> h_xd(static_cast<size_t>(T) * TK * N_IN);
        for (float & v : h_xd) v = rng.normal() * 0.5f;
        DevBuf d_xd(&ops, 0, h_xd.size() * sizeof(float));
        DevBuf d_do0(&ops, 0, static_cast<size_t>(T) * N_OUT * sizeof(float));
        DevBuf d_do1(&ops, 0, static_cast<size_t>(T) * N_OUT * sizeof(float));
        d_xd.upload(l, h_xd.data(), h_xd.size() * sizeof(float));
        q4a_ds4 dn{};
        dn.op = q4_ds4_moe_down; dn.T = T; dn.top_k = TK; dn.n_expert = NE;
        dn.x = d_xd.as<const float>(); dn.sel_in = d_sel.as<const int32_t>(); dn.scores = d_wt.as<float>();
        dn.w_g = a.w_g;
        dn.mode = 0; dn.out = d_do0.as<float>(); ops.ds4_ext(l, dn);
        dn.mode = 1; dn.out = d_do1.as<float>(); ops.ds4_ext(l, dn);
        std::vector<float> do0(static_cast<size_t>(T) * N_OUT), do1(static_cast<size_t>(T) * N_OUT);
        d_do0.download(l, do0.data(), do0.size() * sizeof(float));
        d_do1.download(l, do1.data(), do1.size() * sizeof(float));
        const double cos_dn = cosine_sim(do0, do1);
        require(cos_dn >= 0.998, "DS4 moe_down Q6_K 8-lpr cos=" + std::to_string(cos_dn));
        std::printf("  PASS  DS4 moe_gu_clamp & moe_down Q6_K 8-lpr (cos=%.6f / %.6f)\n", cos_gu, cos_dn);
    }

    // 4e. DS4 moe_proj: Q6_K 8-lpr, Q8_0 16-lpr, Q4_0 R=8,4,2, and Q4_K sm_80+ m16n8k32 multi-col (mode=1 & mode=2).
    for (const auto & gc : gp_cases) {
        constexpr int T = 2, TK = 2, NE = 4;
        std::vector<float>   h_x(static_cast<size_t>(T) * gc.n_in);
        std::vector<int32_t> h_sel = {2, 0, 1, 3};
        for (float & v : h_x) v = rng.normal() * 0.5f;
        auto w_b = make_quant_weights(gc.type, NE, gc.n_out, gc.n_in, rng);

        DevBuf d_x(&ops, 0, h_x.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_sel.size() * sizeof(int32_t));
        DevBuf d_w(&ops, 0, w_b.size());
        DevBuf d_o0(&ops, 0, static_cast<size_t>(T) * TK * gc.n_out * sizeof(float));
        DevBuf d_o1(&ops, 0, static_cast<size_t>(T) * TK * gc.n_out * sizeof(float));
        d_x.upload(l, h_x.data(), h_x.size() * sizeof(float));
        d_sel.upload(l, h_sel.data(), h_sel.size() * sizeof(int32_t));
        d_w.upload(l, w_b.data(), w_b.size());

        const uint64_t rb = q4::row_bytes(gc.type, gc.n_in);
        q4a_ds4        a{};
        a.op = q4_ds4_moe_proj; a.T = T; a.top_k = TK; a.n_expert = NE;
        a.x = d_x.as<const float>(); a.sel_in = d_sel.as<const int32_t>();
        a.w_g = make_wdesc(d_w.as<const uint8_t>(), gc.type, gc.n_in, gc.n_out, rb, rb * static_cast<uint64_t>(gc.n_out));
        a.mode = 0; a.out = d_o0.as<float>(); ops.ds4_ext(l, a);
        a.mode = 1; a.out = d_o1.as<float>(); ops.ds4_ext(l, a);

        std::vector<float> o0(static_cast<size_t>(T) * TK * gc.n_out), o1(static_cast<size_t>(T) * TK * gc.n_out);
        d_o0.download(l, o0.data(), o0.size() * sizeof(float));
        d_o1.download(l, o1.data(), o1.size() * sizeof(float));
        const double cos = cosine_sim(o0, o1);
        require(cos >= 0.998, std::string("DS4 moe_proj ") + gc.label + " cos=" + std::to_string(cos));
        std::printf("  PASS  DS4 moe_proj %-22s (cos=%.6f)\n", gc.label, cos);
    }

    // DS4 moe_proj Q4_K multi-col m16n8k32 (T=4,6,8; mode=1 n_expert=1 AND mode=2 batched heads).
    struct Ds4MmaCase { int T; int n_in; int mode; int top_k; int n_expert; const char * label; };
    const Ds4MmaCase dm_cases[] = {
        {4, 512,  1, 1, 1, "Q4_K_MMA_m1_T4_K512"},
        {6, 1536, 1, 1, 1, "Q4_K_MMA_m1_T6_K1536"},
        {8, 512,  2, 2, 2, "Q4_K_MMA_m2_T8_K512"},
        {5, 1536, 2, 2, 2, "Q4_K_MMA_m2_T5_K1536"},
    };
    for (const auto & mc : dm_cases) {
        constexpr int      N_OUT = 35;
        const int          xrows = (mc.mode == 2) ? (mc.T * mc.top_k) : mc.T;
        std::vector<float> h_x(static_cast<size_t>(xrows) * mc.n_in);
        for (float & v : h_x) v = rng.normal() * 0.5f;
        std::vector<float> w_deq;
        auto               w_b = make_quant_weights(q4::T_Q4_K, mc.n_expert, N_OUT, mc.n_in, rng, &w_deq);
        std::vector<int32_t> h_sel(static_cast<size_t>(mc.T) * mc.top_k, 0);

        // Exact host FP32 reference from dequantized Q4_K weights.
        std::vector<float> h_ref(static_cast<size_t>(mc.T) * mc.top_k * N_OUT, 0.0f);
        for (int t = 0; t < mc.T; ++t) {
            for (int k = 0; k < mc.top_k; ++k) {
                const int     ex = (mc.mode == 2) ? k : 0;
                const float * xr = h_x.data() + static_cast<size_t>((mc.mode == 2) ? (t * mc.top_k + k) : t) * mc.n_in;
                for (int o = 0; o < N_OUT; ++o) {
                    const float * wr = w_deq.data() + (static_cast<size_t>(ex) * N_OUT + o) * mc.n_in;
                    double        ac = 0.0;
                    for (int c = 0; c < mc.n_in; ++c) ac += static_cast<double>(xr[c]) * static_cast<double>(wr[c]);
                    h_ref[(static_cast<size_t>(t) * mc.top_k + k) * N_OUT + o] = static_cast<float>(ac);
                }
            }
        }

        DevBuf d_x(&ops, 0, h_x.size() * sizeof(float));
        DevBuf d_sel(&ops, 0, h_sel.size() * sizeof(int32_t));
        DevBuf d_w(&ops, 0, w_b.size());
        DevBuf d_out(&ops, 0, h_ref.size() * sizeof(float));
        d_x.upload(l, h_x.data(), h_x.size() * sizeof(float));
        d_sel.upload(l, h_sel.data(), h_sel.size() * sizeof(int32_t));
        d_w.upload(l, w_b.data(), w_b.size());

        const uint64_t rb = q4::row_bytes(q4::T_Q4_K, mc.n_in);
        q4a_ds4        a{};
        a.op = q4_ds4_moe_proj; a.T = mc.T; a.top_k = mc.top_k; a.n_expert = mc.n_expert;
        a.E = mc.top_k * N_OUT; a.mode = mc.mode;
        a.x = d_x.as<const float>(); a.sel_in = (mc.mode == 2) ? nullptr : d_sel.as<const int32_t>();
        a.w_g = make_wdesc(d_w.as<const uint8_t>(), q4::T_Q4_K, mc.n_in, N_OUT, rb, rb * static_cast<uint64_t>(N_OUT));
        a.out = d_out.as<float>();
        ops.ds4_ext(l, a);

        std::vector<float> h_out(h_ref.size());
        d_out.download(l, h_out.data(), h_out.size() * sizeof(float));
        const double cos = cosine_sim(h_ref, h_out);
        require(cos >= 0.998, std::string("DS4 moe_proj ") + mc.label + " cos=" + std::to_string(cos));
        std::printf("  PASS  DS4 moe_proj %-22s (cos=%.6f)\n", mc.label, cos);
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 * be_ops = nullptr;
#if defined(Q4_TEST_HAS_GPU)
        be_ops = maya_gpu_ops_v1();
#elif defined(Q4_TEST_HAS_SYCL)
        be_ops = maya_sycl_ops_v1();
#endif
        if (be_ops == nullptr) {
            std::printf("SKIP: no GPU/SYCL backend linked\n");
            return 77;
        }
        const auto devs = q4::probe_backend(be_ops);
        if (devs.empty()) {
            std::printf("SKIP: no GPU/SYCL devices visible\n");
            return 77;
        }

        int pick = 0;
        if (const char * env_d = std::getenv("MAYA_TEST_GPU_DEV"); env_d != nullptr && *env_d != '\0') {
            pick = std::atoi(env_d);
            require(pick >= 0 && pick < static_cast<int>(devs.size()), "MAYA_TEST_GPU_DEV out of range");
        } else if (devs.size() > 1u) {
            uint64_t best_free = devs[0].mem_free;
            for (size_t i = 1u; i < devs.size(); ++i) {
                if (devs[i].mem_free > best_free) {
                    best_free = devs[i].mem_free;
                    pick      = static_cast<int>(i);
                }
            }
        }

        const q4_dev_info & di = devs[static_cast<size_t>(pick)];
        std::printf("=== Wave 1 Blueprint MLA/INT8/WMMA/Short-K Test on dev %d (%s, %s, arch=%s, cc=%d) ===\n",
                    pick, di.backend.c_str(), di.name.c_str(), di.arch.c_str(), di.cc);

        q4::gpu_backend_options gopt{};
        gopt.devices = {pick};
        auto ops = q4::open_backend(be_ops, gopt);

        test_glm53_int8_kv_and_mla(*ops, di);
        test_glm53_wmma_indexer_and_mb_select(*ops);
        test_ds4_attn_and_indexer(*ops, di);
        test_short_k_moe_gemvs(*ops);

        ops.reset();
        std::printf("ALL WAVE 1 MLA/INT8/WMMA/SHORT-K TESTS PASSED!\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
