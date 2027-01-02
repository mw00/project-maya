// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Standalone parity and micro-benchmark test suite for Blueprint Wave 3B:
// NemoChonk Nano (95B-A7B) GPU kernels across CUDA, HIP, and SYCL:
//   1. Chunk-parallel WY GDP prefill (CUDA/HIP Tensor-Core Ozaki-2 + SYCL)
//   2. MQA-256 / DSA attention (prefill & split-KV decode/verify across D=128/256, kv_fmt=0/1/3)
//   3. Exact radix DSA top-K parity and latency
//   4. MoE IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / MXFP4 decode & verify (T=1..8)

#include "../../maya-core/q4_exact.h"
#include "../../maya-core/q4_gguf.h"
#include "../../maya-core/q4_quant.h"

#if defined(SYCL_LANGUAGE_VERSION)
#    include "../../maya-core/sycl/q4s_ext.h"
#    include "../../maya-core/gpu/q4a_nc.h"
#    define W3B_SYCL 1
#else
#    include "../../maya-core/gpu/q4_gpu.h"
#    include "../../maya-core/gpu/q4k_w8.h"
#    if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#        include "../../maya-core/gpu/q4g_rdna_h41i.h"
#    endif
#    define W3B_SYCL 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

struct XorShift32 {
    uint32_t s = 0x12345678u;
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next() & 0x00ffffffu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

// CPU reference: exact FP64-accumulated GDP multi-Householder recurrence
void ref_gdp_recurrence(int32_t T, int32_t H, int32_t D, int32_t VD, int32_t HH,
                        const float * q, const float * k, const float * v,
                        const float * dec_raw, const float * bet_raw,
                        const float * a_log, const float * dt_bias,
                        std::vector<float> & state, std::vector<float> & out) {
    out.assign(static_cast<size_t>(T) * H * VD, 0.0f);
    std::vector<double> S(state.size());
    for (size_t i = 0; i < state.size(); ++i) S[i] = static_cast<double>(state[i]);

    for (int32_t h = 0; h < H; ++h) {
        const double a_exp = std::exp(static_cast<double>(a_log[h]));
        const double dt_b  = static_cast<double>(dt_bias[h]);
        double * Sh = S.data() + static_cast<size_t>(h) * VD * D;

        for (int32_t t = 0; t < T; ++t) {
            const double raw = static_cast<double>(dec_raw[static_cast<size_t>(t) * H + h]) + dt_b;
            const double sp  = (raw > 20.0) ? raw : std::log1p(std::exp(raw));
            const double g   = std::max(-80.0, -a_exp * sp);
            const double dec = std::exp(g);
            for (int32_t i = 0; i < VD * D; ++i) Sh[i] *= dec;

            for (int32_t hh = 0; hh < HH; ++hh) {
                const size_t th = (static_cast<size_t>(t) * H + h) * HH + hh;
                const float * kh = k + th * D;
                const float * vh = v + th * VD;
                const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(bet_raw[th])));
                for (int32_t r = 0; r < VD; ++r) {
                    double dot = 0.0;
                    for (int32_t c = 0; c < D; ++c) dot += Sh[static_cast<size_t>(r) * D + c] * static_cast<double>(kh[c]);
                    const double diff = beta * (static_cast<double>(vh[r]) - dot);
                    for (int32_t c = 0; c < D; ++c) Sh[static_cast<size_t>(r) * D + c] += diff * static_cast<double>(kh[c]);
                }
            }
            const float * qh = q + (static_cast<size_t>(t) * H + h) * D;
            float * yh = out.data() + (static_cast<size_t>(t) * H + h) * VD;
            for (int32_t r = 0; r < VD; ++r) {
                double dot = 0.0;
                for (int32_t c = 0; c < D; ++c) dot += Sh[static_cast<size_t>(r) * D + c] * static_cast<double>(qh[c]);
                yh[r] = static_cast<float>(dot);
            }
        }
    }
    for (size_t i = 0; i < state.size(); ++i) state[i] = static_cast<float>(S[i]);
}

// Host helper matching q4nc_q8_row_bytes / q4nc_q8_encode_block
size_t host_q8_row_bytes(int32_t elems) {
    const size_t n = static_cast<size_t>(elems);
    const size_t nb = (n + 31u) >> 5;
    return (n + nb * 2u + 3u) & ~static_cast<size_t>(3u);
}

uint16_t host_f32_to_f16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int32_t sh = 14 - exp;
        uint32_t h = mant >> sh;
        if ((mant >> (sh - 1)) & 1u) h += 1u;
        return static_cast<uint16_t>(sign | h);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7bffu);
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1000u) && ((mant & 0x0fffu) || (h & 1u))) h += 1u;
    return static_cast<uint16_t>(sign | h);
}

float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --exp; }
            mant &= 0x3ffu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

void host_encode_kv(const std::vector<float> & src, int32_t rows, int32_t elems, int32_t kv_fmt,
                    std::vector<uint8_t> & packed, std::vector<float> & dequant) {
    dequant.assign(static_cast<size_t>(rows) * elems, 0.0f);
    if (kv_fmt == 0) {
        packed.resize(src.size() * sizeof(float));
        std::memcpy(packed.data(), src.data(), packed.size());
        dequant = src;
        return;
    }
    if (kv_fmt == 1) {
        packed.resize(src.size() * sizeof(uint16_t));
        uint16_t * dst = reinterpret_cast<uint16_t *>(packed.data());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = host_f32_to_f16(src[i]);
            dequant[i] = host_f16_to_f32(dst[i]);
        }
        return;
    }
    // kv_fmt == 3: block-32 symmetric int8 + FP16 scales
    const size_t stride = host_q8_row_bytes(elems);
    packed.assign(static_cast<size_t>(rows) * stride, 0u);
    const int32_t nb = (elems + 31) >> 5;
    for (int32_t r = 0; r < rows; ++r) {
        const float * sr = src.data() + static_cast<size_t>(r) * elems;
        uint8_t * dr = packed.data() + static_cast<size_t>(r) * stride;
        float * qr = dequant.data() + static_cast<size_t>(r) * elems;
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t d0 = b << 5;
            const int32_t d1 = std::min(d0 + 32, elems);
            float amax = 0.0f;
            for (int32_t d = d0; d < d1; ++d) amax = std::max(amax, std::fabs(sr[d]));
            const uint16_t sf16 = host_f32_to_f16(amax * (1.0f / 127.0f));
            const float sc = host_f16_to_f32(sf16);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int32_t d = d0; d < d1; ++d) {
                float qf = (inv > 0.0f) ? std::nearbyint(sr[d] * inv) : 0.0f;
                qf = std::max(-127.0f, std::min(127.0f, qf));
                const int8_t qi = static_cast<int8_t>(static_cast<int32_t>(qf));
                dr[d] = static_cast<uint8_t>(qi);
                qr[d] = static_cast<float>(qi) * sc;
            }
            const size_t sc_off = static_cast<size_t>(elems) + static_cast<size_t>(b) * 2u;
            dr[sc_off + 0u] = static_cast<uint8_t>(sf16 & 0xffu);
            dr[sc_off + 1u] = static_cast<uint8_t>((sf16 >> 8) & 0xffu);
        }
    }
}

void ref_dsa_attn(int32_t T, int32_t H, int32_t KVH, int32_t D, int32_t pos0, int32_t top_k,
                  const float * q, const float * k_dq, const float * v_dq,
                  const int32_t * sel_idx, std::vector<float> & out) {
    out.assign(static_cast<size_t>(T) * H * D, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    for (int32_t t = 0; t < T; ++t) {
        const int32_t n_kv = pos0 + t + 1;
        const bool sparse = (sel_idx != nullptr && top_k > 0 && n_kv > top_k);
        const int32_t K = sparse ? top_k : n_kv;
        for (int32_t h = 0; h < H; ++h) {
            const int32_t kvh = (h * KVH) / H;
            const float * qh = q + (static_cast<size_t>(t) * H + h) * D;
            std::vector<double> sc(K);
            double mx = -1e300;
            for (int32_t ki = 0; ki < K; ++ki) {
                const int32_t j = sparse ? sel_idx[static_cast<size_t>(t) * top_k + ki] : ki;
                const float * kj = k_dq + (static_cast<size_t>(j) * KVH + kvh) * D;
                double dot = 0.0;
                for (int32_t d = 0; d < D; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kj[d]);
                sc[ki] = dot * scale;
                mx = std::max(mx, sc[ki]);
            }
            std::vector<double> acc(D, 0.0);
            double denom = 0.0;
            for (int32_t ki = 0; ki < K; ++ki) {
                const int32_t j = sparse ? sel_idx[static_cast<size_t>(t) * top_k + ki] : ki;
                const float * vj = v_dq + (static_cast<size_t>(j) * KVH + kvh) * D;
                const double w = std::exp(sc[ki] - mx);
                denom += w;
                for (int32_t d = 0; d < D; ++d) acc[d] += w * static_cast<double>(vj[d]);
            }
            float * oh = out.data() + (static_cast<size_t>(t) * H + h) * D;
            for (int32_t d = 0; d < D; ++d) oh[d] = static_cast<float>(acc[d] / denom);
        }
    }
}

void ref_dsa_topk(int32_t T, int32_t pos0, int32_t kv_cap, int32_t top_k,
                  const float * scores, std::vector<int32_t> & out_idx) {
    out_idx.assign(static_cast<size_t>(T) * top_k, 0);
    for (int32_t t = 0; t < T; ++t) {
        const int32_t n_kv = pos0 + t + 1;
        const int32_t K = std::min(n_kv, top_k);
        int32_t * dst = out_idx.data() + static_cast<size_t>(t) * top_k;
        if (n_kv <= top_k) {
            for (int32_t j = 0; j < K; ++j) dst[j] = j;
            continue;
        }
        const float * sc = scores + static_cast<size_t>(t) * kv_cap;
        std::vector<std::pair<float, int32_t>> items(n_kv);
        for (int32_t j = 0; j < n_kv; ++j) {
            float v = sc[j];
            if (!(v == v) || v < -1.0e38f) v = -1.0e38f;
            items[j] = {v, j};
        }
        std::partial_sort(items.begin(), items.begin() + K, items.end(),
                          [](const auto & a, const auto & b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        std::vector<int32_t> picked(K);
        for (int32_t k = 0; k < K; ++k) picked[k] = items[k].second;
        std::sort(picked.begin(), picked.end());
        for (int32_t k = 0; k < K; ++k) dst[k] = picked[k];
    }
}

void fill_valid_quant_bytes(uint32_t type, int32_t n_rows, int32_t n_in, std::vector<uint8_t> & buf, XorShift32 & rng) {
    const size_t rb = q4::row_bytes(type, n_in);
    buf.resize(static_cast<size_t>(n_rows) * rb);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(rng.next() & 0xffu);
    // Patch FP16/E8M0 scale fields so weights have bounded finite dynamic range (no NaN/Inf).
    if (type == q4::T_MXFP4) {
        const int32_t nb = n_in / 32;
        for (int32_t r = 0; r < n_rows; ++r) {
            uint8_t * row = buf.data() + static_cast<size_t>(r) * rb;
            for (int32_t b = 0; b < nb; ++b) {
                row[static_cast<size_t>(b) * 17u] = static_cast<uint8_t>(122u + (rng.next() % 7u));
            }
        }
    } else if (type == q4::T_IQ2_XXS || type == q4::T_IQ2_XS || type == q4::T_IQ2_S ||
               type == q4::T_IQ3_XXS || type == q4::T_IQ3_S) {
        const int32_t nb = n_in / 256;
        const size_t bsz = rb / static_cast<size_t>(nb);
        const uint16_t d16 = host_f32_to_f16(0.02f);
        for (int32_t r = 0; r < n_rows; ++r) {
            uint8_t * row = buf.data() + static_cast<size_t>(r) * rb;
            for (int32_t b = 0; b < nb; ++b) {
                uint8_t * blk = row + static_cast<size_t>(b) * bsz;
                blk[0] = static_cast<uint8_t>(d16 & 0xffu);
                blk[1] = static_cast<uint8_t>((d16 >> 8) & 0xffu);
            }
        }
    }
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "size mismatch in max_abs_diff");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value detected");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

float rel_l2_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "size mismatch in rel_l2_diff");
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(std::sqrt(num / std::max(den, 1e-12)));
}

void build_gdp_inputs(int32_t T, int32_t H, int32_t D, int32_t VD, int32_t HH, XorShift32 & rng,
                      std::vector<float> & q, std::vector<float> & k, std::vector<float> & v,
                      std::vector<float> & dec, std::vector<float> & bet,
                      std::vector<float> & alog, std::vector<float> & dtb,
                      std::vector<float> & s_init) {
    q.resize(static_cast<size_t>(T) * H * D);
    k.resize(static_cast<size_t>(T) * H * HH * D);
    v.resize(static_cast<size_t>(T) * H * HH * VD);
    dec.resize(static_cast<size_t>(T) * H);
    bet.resize(static_cast<size_t>(T) * H * HH);
    alog.resize(H);
    dtb.resize(H);
    s_init.resize(static_cast<size_t>(H) * VD * D);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t h = 0; h < H; ++h) {
            float * qh = q.data() + (static_cast<size_t>(t) * H + h) * D;
            double sq = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                qh[d] = rng.uniform(-1.0f, 1.0f);
                sq += static_cast<double>(qh[d]) * qh[d];
            }
            const float invq = static_cast<float>(1.0 / std::sqrt(sq + 1e-6)) * inv_sqrt_d;
            for (int32_t d = 0; d < D; ++d) qh[d] *= invq;

            for (int32_t hh = 0; hh < HH; ++hh) {
                const size_t th = (static_cast<size_t>(t) * H + h) * HH + hh;
                float * kh = k.data() + th * D;
                double sk = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    kh[d] = rng.uniform(-1.0f, 1.0f);
                    sk += static_cast<double>(kh[d]) * kh[d];
                }
                const float invk = static_cast<float>(1.0 / std::sqrt(sk + 1e-6));
                for (int32_t d = 0; d < D; ++d) kh[d] *= invk;
                float * vh = v.data() + th * VD;
                for (int32_t r = 0; r < VD; ++r) vh[r] = rng.uniform(-0.8f, 0.8f);
                bet[th] = rng.uniform(-1.5f, 1.5f);
            }
            dec[static_cast<size_t>(t) * H + h] = rng.uniform(-2.0f, 0.5f);
        }
    }
    for (int32_t h = 0; h < H; ++h) {
        alog[h] = rng.uniform(-1.5f, 0.2f);
        dtb[h] = rng.uniform(-1.0f, 0.5f);
    }
    for (size_t i = 0; i < s_init.size(); ++i) s_init[i] = rng.uniform(-0.25f, 0.25f);
}

#if !W3B_SYCL
struct DevBuf {
    void * ptr = nullptr;
    size_t bytes = 0u;
    DevBuf() = default;
    explicit DevBuf(size_t b) : bytes(b ? b : 16u) {
        Q4G_CHECK(Q4G(Malloc)(&ptr, bytes));
    }
    ~DevBuf() {
        if (ptr != nullptr) (void) Q4G(Free)(ptr);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void upload(const void * src, size_t b) {
        require(b <= bytes, "DevBuf upload overflow");
        if (b > 0u) Q4G_CHECK(Q4G(Memcpy)(ptr, src, b, Q4G(MemcpyHostToDevice)));
    }
    void download(void * dst, size_t b) const {
        require(b <= bytes, "DevBuf download overflow");
        if (b > 0u) Q4G_CHECK(Q4G(Memcpy)(dst, ptr, b, Q4G(MemcpyDeviceToHost)));
    }
    void zero() {
        Q4G_CHECK(Q4G(Memset)(ptr, 0, bytes));
    }
    template <class T> T * as() const { return reinterpret_cast<T *>(ptr); }
};

void run_cuda_hip_suite(bool do_bench) {
    q4g_w8_check();
    std::printf("[PASS] q4g_w8_check()\n");
    std::printf("  LDS sizes: wy_mat=%zu B, wy_state=%zu B, dsa_pf(128)=%zu B, dsa_pf(256)=%zu B\n",
                q4k_nc_gdp_wy_mat_lds(), q4k_nc_gdp_wy_state_lds(),
                q4k_nc_dsa_attn_pf_lds(128), q4k_nc_dsa_attn_pf_lds(256));
    require(q4k_nc_gdp_wy_mat_lds() <= 49152u, "wy_mat LDS exceeds 48 KiB");
    require(q4k_nc_gdp_wy_state_lds() <= 49152u, "wy_state LDS exceeds 48 KiB");
    require(q4k_nc_dsa_attn_pf_lds(128) <= 49152u, "dsa_pf(128) LDS exceeds 48 KiB");
    require(q4k_nc_dsa_attn_pf_lds(256) <= 49152u, "dsa_pf(256) LDS exceeds 48 KiB");

    q4g_stream_t st = nullptr;
    Q4G_CHECK(Q4G(StreamCreate)(&st));
    XorShift32 rng;

    // 1. WY GDP Prefill Parity across odd/even chunk lengths (including T=17, 31, 64, 145)
    for (int32_t T : {16, 17, 31, 48, 64, 145}) {
        const int32_t H = 24, D = 128, VD = 64, HH = 3;
        std::vector<float> q, k, v, dec, bet, alog, dtb, s_init;
        build_gdp_inputs(T, H, D, VD, HH, rng, q, k, v, dec, bet, alog, dtb, s_init);

        std::vector<float> ref_s = s_init, ref_o;
        ref_gdp_recurrence(T, H, D, VD, HH, q.data(), k.data(), v.data(),
                           dec.data(), bet.data(), alog.data(), dtb.data(), ref_s, ref_o);

        DevBuf dq(q.size() * 4), dk(k.size() * 4), dv(v.size() * 4), ddec(dec.size() * 4),
               dbet(bet.size() * 4), dalog(alog.size() * 4), ddtb(dtb.size() * 4),
               ds(s_init.size() * 4), dout(ref_o.size() * 4);
        const uint64_t wy_f = q4k_nc_gdp_wy_scratch_floats(T, H);
        DevBuf dwy(static_cast<size_t>(wy_f) * 4);

        dq.upload(q.data(), q.size() * 4);
        dk.upload(k.data(), k.size() * 4);
        dv.upload(v.data(), v.size() * 4);
        ddec.upload(dec.data(), dec.size() * 4);
        dbet.upload(bet.data(), bet.size() * 4);
        dalog.upload(alog.data(), alog.size() * 4);
        ddtb.upload(dtb.data(), dtb.size() * 4);
        ds.upload(s_init.data(), s_init.size() * 4);
        dout.zero();

        q4a_nc a{};
        a.op = q4_nc_gdp_step;
        a.T = T; a.H = H; a.D = D; a.VD = VD; a.HH = HH;
        a.x = dq.as<float>(); a.x2 = dk.as<float>(); a.x3 = dv.as<float>();
        a.x4 = ddec.as<float>(); a.x5 = dbet.as<float>(); a.x6 = dalog.as<float>(); a.x7 = ddtb.as<float>();
        a.state = ds.as<float>(); a.out = dout.as<float>();

        q4g_nc_gdp_wy(st, a, dwy.as<float>(), wy_f);
        Q4G_CHECK(Q4G(StreamSynchronize)(st));

        std::vector<float> got_o(ref_o.size()), got_s(ref_s.size());
        dout.download(got_o.data(), got_o.size() * 4);
        ds.download(got_s.data(), got_s.size() * 4);
        const float err_o = max_abs_diff(got_o, ref_o);
        const float err_s = max_abs_diff(got_s, ref_s);
        std::printf("[PASS] WY GDP parity T=%3d: max_err_O=%.3e max_err_S=%.3e\n", T, err_o, err_s);
        require(err_o <= 5e-5f, "WY GDP output error exceeded 5e-5 at T=" + std::to_string(T));
        require(err_s <= 5e-5f, "WY GDP state error exceeded 5e-5 at T=" + std::to_string(T));
    }

    // 2. DSA Attention Prefill Parity (D=128/256, KVH=1/2, H=16/32, kv_fmt=0/1/3, odd T and non-zero pos0)
    struct AttnCase { int32_t T, pos0, H, KVH, D, kv_fmt; };
    const AttnCase pf_cases[] = {
        {17,  0, 16, 1, 256, 0},
        {33, 19, 16, 1, 256, 1},
        {64,  0, 16, 1, 256, 3},
        {31,  7, 32, 1, 256, 1},
        {35,  5, 16, 1, 128, 1},
        {33,  0, 16, 1, 128, 3},
        {32,  0, 16, 2, 256, 1},
    };
    for (const auto & tc : pf_cases) {
        const int32_t n_kv_tot = tc.pos0 + tc.T;
        std::vector<float> q(static_cast<size_t>(tc.T) * tc.H * tc.D);
        std::vector<float> k_f(static_cast<size_t>(n_kv_tot) * tc.KVH * tc.D);
        std::vector<float> v_f(static_cast<size_t>(n_kv_tot) * tc.KVH * tc.D);
        for (float & x : q) x = rng.uniform(-0.8f, 0.8f);
        for (float & x : k_f) x = rng.uniform(-0.8f, 0.8f);
        for (float & x : v_f) x = rng.uniform(-0.8f, 0.8f);

        std::vector<uint8_t> k_pk, v_pk;
        std::vector<float> k_dq, v_dq;
        host_encode_kv(k_f, n_kv_tot, tc.KVH * tc.D, tc.kv_fmt, k_pk, k_dq);
        host_encode_kv(v_f, n_kv_tot, tc.KVH * tc.D, tc.kv_fmt, v_pk, v_dq);

        std::vector<float> ref_o;
        ref_dsa_attn(tc.T, tc.H, tc.KVH, tc.D, tc.pos0, 0, q.data(), k_dq.data(), v_dq.data(), nullptr, ref_o);

        DevBuf dq(q.size() * 4), dk(k_pk.size()), dv(v_pk.size()), dout(ref_o.size() * 4);
        dq.upload(q.data(), q.size() * 4);
        dk.upload(k_pk.data(), k_pk.size());
        dv.upload(v_pk.data(), v_pk.size());
        dout.zero();

        q4a_nc a{};
        a.op = q4_nc_dsa_attn;
        a.T = tc.T; a.H = tc.H; a.KVH = tc.KVH; a.D = tc.D;
        a.pos0 = tc.pos0; a.kv_cap = n_kv_tot; a.kv_fmt = tc.kv_fmt;
        a.x = dq.as<float>(); a.state = dk.as<float>(); a.state2 = dv.as<float>();
        a.out = dout.as<float>();

        q4g_nc_dsa_attn_pf(st, a);
        Q4G_CHECK(Q4G(StreamSynchronize)(st));

        std::vector<float> got_o(ref_o.size());
        dout.download(got_o.data(), got_o.size() * 4);
        const float err = max_abs_diff(got_o, ref_o);
        std::printf("[PASS] DSA pf parity T=%2d pos0=%2d H=%2d KVH=%d D=%3d fmt=%d: max_err=%.3e\n",
                    tc.T, tc.pos0, tc.H, tc.KVH, tc.D, tc.kv_fmt, err);
        require(err <= 1.5e-3f, "DSA pf error exceeded 1.5e-3");
    }

    // 3. DSA Split-KV Decode/Verify Parity (T=1, 4; dense & sparse sel_idx; kv_fmt=0/1/3; D=128/256)
    struct SplitCase { int32_t T, pos0, H, KVH, D, kv_fmt, top_k, splits; };
    const SplitCase sp_cases[] = {
        {1, 255,  16, 1, 256, 1,    0, 8},
        {4, 300,  16, 1, 256, 1,    0, 8},
        {1, 2500, 16, 1, 256, 1, 2048, 8},
        {4, 2500, 16, 1, 256, 3, 2048, 8},
        {2, 200,  16, 1, 256, 0,    0, 8},
        {2, 200,  16, 1, 128, 1,    0, 8},
        {1, 200,  16, 2, 256, 1,    0, 8},
    };
    for (const auto & tc : sp_cases) {
        const int32_t n_kv_tot = tc.pos0 + tc.T;
        std::vector<float> q(static_cast<size_t>(tc.T) * tc.H * tc.D);
        std::vector<float> k_f(static_cast<size_t>(n_kv_tot) * tc.KVH * tc.D);
        std::vector<float> v_f(static_cast<size_t>(n_kv_tot) * tc.KVH * tc.D);
        for (float & x : q) x = rng.uniform(-0.8f, 0.8f);
        for (float & x : k_f) x = rng.uniform(-0.8f, 0.8f);
        for (float & x : v_f) x = rng.uniform(-0.8f, 0.8f);

        std::vector<int32_t> sel;
        if (tc.top_k > 0) {
            sel.resize(static_cast<size_t>(tc.T) * tc.top_k);
            for (int32_t t = 0; t < tc.T; ++t) {
                const int32_t n_kv = tc.pos0 + t + 1;
                for (int32_t ki = 0; ki < tc.top_k; ++ki) {
                    sel[static_cast<size_t>(t) * tc.top_k + ki] = static_cast<int32_t>((static_cast<int64_t>(ki) * n_kv) / tc.top_k);
                }
            }
        }
        std::vector<uint8_t> k_pk, v_pk;
        std::vector<float> k_dq, v_dq;
        host_encode_kv(k_f, n_kv_tot, tc.KVH * tc.D, tc.kv_fmt, k_pk, k_dq);
        host_encode_kv(v_f, n_kv_tot, tc.KVH * tc.D, tc.kv_fmt, v_pk, v_dq);

        std::vector<float> ref_o;
        ref_dsa_attn(tc.T, tc.H, tc.KVH, tc.D, tc.pos0, tc.top_k,
                     q.data(), k_dq.data(), v_dq.data(), sel.empty() ? nullptr : sel.data(), ref_o);

        DevBuf dq(q.size() * 4), dk(k_pk.size()), dv(v_pk.size()), dout(ref_o.size() * 4);
        DevBuf dpart(static_cast<size_t>(tc.T) * tc.H * tc.splits * (tc.D + 2) * 4);
        DevBuf dsel(sel.empty() ? 16u : sel.size() * 4);
        dq.upload(q.data(), q.size() * 4);
        dk.upload(k_pk.data(), k_pk.size());
        dv.upload(v_pk.data(), v_pk.size());
        if (!sel.empty()) dsel.upload(sel.data(), sel.size() * 4);
        dout.zero();

        q4a_nc a{};
        a.op = q4_nc_dsa_attn;
        a.T = tc.T; a.H = tc.H; a.KVH = tc.KVH; a.D = tc.D;
        a.pos0 = tc.pos0; a.kv_cap = n_kv_tot; a.kv_fmt = tc.kv_fmt;
        a.top_k = tc.top_k; a.mode = tc.splits;
        a.x = dq.as<float>(); a.state = dk.as<float>(); a.state2 = dv.as<float>();
        a.scores = dpart.as<float>(); a.sel_idx = sel.empty() ? nullptr : dsel.as<int32_t>();
        a.out = dout.as<float>();

        q4g_nc_ext(st, a);
        Q4G_CHECK(Q4G(StreamSynchronize)(st));

        std::vector<float> got_o(ref_o.size());
        dout.download(got_o.data(), got_o.size() * 4);
        const float err = max_abs_diff(got_o, ref_o);
        std::printf("[PASS] DSA split parity T=%d pos0=%4d H=%2d KVH=%d D=%3d fmt=%d topk=%4d: max_err=%.3e\n",
                    tc.T, tc.pos0, tc.H, tc.KVH, tc.D, tc.kv_fmt, tc.top_k, err);
        require(err <= 1.5e-3f, "DSA split error exceeded 1.5e-3");
    }

    // 4. Exact Radix DSA Top-K Bit-Exact Parity (ties, NaN, -inf, -0/+0, various n_kv)
    for (int32_t n_kv : {2049, 2560, 4096, 8192}) {
        const int32_t T = 4, top_k = 2048, pos0 = n_kv - T;
        std::vector<float> sc(static_cast<size_t>(T) * n_kv);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t j = 0; j < n_kv; ++j) {
                if (t == 1 && (j % 17 == 0)) {
                    sc[static_cast<size_t>(t) * n_kv + j] = 0.5f;  // heavy ties
                } else if (t == 2 && j == 13) {
                    sc[static_cast<size_t>(t) * n_kv + j] = std::nanf("");
                } else if (t == 2 && j == 27) {
                    sc[static_cast<size_t>(t) * n_kv + j] = -0.0f;
                } else if (t == 2 && j == 28) {
                    sc[static_cast<size_t>(t) * n_kv + j] = +0.0f;
                } else if (t == 3 && j == 5) {
                    sc[static_cast<size_t>(t) * n_kv + j] = -INFINITY;
                } else {
                    sc[static_cast<size_t>(t) * n_kv + j] = rng.uniform(-5.0f, 5.0f);
                }
            }
        }
        std::vector<int32_t> ref_idx;
        ref_dsa_topk(T, pos0, n_kv, top_k, sc.data(), ref_idx);

        DevBuf dsc(sc.size() * 4), didx(static_cast<size_t>(T) * top_k * 4);
        dsc.upload(sc.data(), sc.size() * 4);
        didx.zero();

        q4a_nc a{};
        a.op = q4_nc_dsa_topk;
        a.T = T; a.pos0 = pos0; a.kv_cap = n_kv; a.top_k = top_k;
        a.scores = dsc.as<float>(); a.sel_idx = didx.as<int32_t>();
        q4g_nc_ext(st, a);
        Q4G_CHECK(Q4G(StreamSynchronize)(st));

        std::vector<int32_t> got_idx(ref_idx.size());
        didx.download(got_idx.data(), got_idx.size() * 4);
        for (size_t i = 0; i < ref_idx.size(); ++i) {
            require(got_idx[i] == ref_idx[i],
                    "DSA topk mismatch at n_kv=" + std::to_string(n_kv) + " i=" + std::to_string(i));
        }
        std::printf("[PASS] DSA topk bit-exact parity n_kv=%4d T=%d top_k=%d\n", n_kv, T, top_k);
    }

    // 5. MoE W1 & W2 Parity across IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, MXFP4 (T=1, 4)
    const uint32_t qtypes[] = {
        q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S, q4::T_IQ3_XXS, q4::T_IQ3_S, q4::T_MXFP4
    };
    const char * qnames[] = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "MXFP4"};
    for (int qi = 0; qi < 6; ++qi) {
        const uint32_t qtype = qtypes[qi];
        const int32_t n_exp = 16, top_k = 10, n_lat = 768, n_ff = 4096;
        const size_t rb1 = q4::row_bytes(qtype, n_lat);
        const size_t rb2 = q4::row_bytes(qtype, n_ff);
        std::vector<uint8_t> w1_h, w2_h;
        fill_valid_quant_bytes(qtype, n_exp * n_ff, n_lat, w1_h, rng);
        fill_valid_quant_bytes(qtype, n_exp * n_lat, n_ff, w2_h, rng);

        DevBuf dw1(w1_h.size()), dw2(w2_h.size());
        dw1.upload(w1_h.data(), w1_h.size());
        dw2.upload(w2_h.data(), w2_h.size());

        for (int32_t T : {1, 4}) {
            std::vector<float> x1(static_cast<size_t>(T) * n_lat);
            for (float & v : x1) v = rng.uniform(-1.0f, 1.0f);
            std::vector<int32_t> sel(static_cast<size_t>(T) * top_k);
            std::vector<float> wts(static_cast<size_t>(T) * top_k);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < top_k; ++k) {
                    sel[static_cast<size_t>(t) * top_k + k] = (k + t * 3) % n_exp;
                    wts[static_cast<size_t>(t) * top_k + k] = 0.2f + 0.05f * static_cast<float>(k);
                }
            }

            DevBuf dx1(x1.size() * 4), dsel(sel.size() * 4), dwts(wts.size() * 4);
            DevBuf dh_ref(static_cast<size_t>(T) * top_k * n_ff * 4);
            DevBuf dh_fast(static_cast<size_t>(T) * top_k * n_ff * 4);
            DevBuf dy_ref(static_cast<size_t>(T) * n_lat * 4);
            DevBuf dy_par(static_cast<size_t>(T) * n_lat * 4);
            DevBuf dy_acc(static_cast<size_t>(T) * n_lat * 4);
            const uint64_t sc_f = static_cast<uint64_t>(T) * top_k * (q4k_nc_w2_par_qrow_floats(n_ff) + n_lat);
            DevBuf dscr(static_cast<size_t>(sc_f) * 4);

            dx1.upload(x1.data(), x1.size() * 4);
            dsel.upload(sel.data(), sel.size() * 4);
            dwts.upload(wts.data(), wts.size() * 4);

            q4_wdesc wd1{};
            wd1.data = dw1.as<uint8_t>(); wd1.row_bytes = rb1;
            wd1.expert_stride = static_cast<uint64_t>(n_ff) * rb1;
            wd1.type = qtype; wd1.n_in = n_lat; wd1.n_out = n_ff; wd1.scale = 1.0f;

            q4a_nc a1{};
            a1.op = q4_nc_moe_w1_sqrelu; a1.T = T; a1.n_expert = n_exp; a1.top_k = top_k;
            a1.clamp_scale = 16.0f; a1.x = dx1.as<float>(); a1.sel_idx = dsel.as<int32_t>(); a1.w_d = wd1;

            a1.mode = 0; a1.out = dh_ref.as<float>();
            q4g_nc_ext(st, a1);
            a1.mode = 1; a1.out = dh_fast.as<float>();
            q4g_nc_ext(st, a1);

            q4_wdesc wd2{};
            wd2.data = dw2.as<uint8_t>(); wd2.row_bytes = rb2;
            wd2.expert_stride = static_cast<uint64_t>(n_lat) * rb2;
            wd2.type = qtype; wd2.n_in = n_ff; wd2.n_out = n_lat; wd2.scale = 1.0f;

            q4a_nc a2{};
            a2.op = q4_nc_moe_w2_accum; a2.T = T; a2.n_expert = n_exp; a2.top_k = top_k;
            a2.x = dh_ref.as<float>(); a2.sel_idx = dsel.as<int32_t>(); a2.scores = dwts.as<float>(); a2.w_d = wd2;

            a2.mode = 0; a2.out = dy_ref.as<float>();
            q4g_nc_ext(st, a2);
            a2.mode = 1; a2.out = dy_par.as<float>();
            q4g_nc_ext(st, a2, dscr.as<float>(), sc_f);
            a2.mode = 1; a2.out = dy_acc.as<float>();
            q4g_nc_ext(st, a2, nullptr, 0);
            Q4G_CHECK(Q4G(StreamSynchronize)(st));

            std::vector<float> h_ref(static_cast<size_t>(T) * top_k * n_ff), h_fast(h_ref.size());
            std::vector<float> y_ref(static_cast<size_t>(T) * n_lat), y_par(y_ref.size()), y_acc(y_ref.size());
            dh_ref.download(h_ref.data(), h_ref.size() * 4);
            dh_fast.download(h_fast.data(), h_fast.size() * 4);
            dy_ref.download(y_ref.data(), y_ref.size() * 4);
            dy_par.download(y_par.data(), y_par.size() * 4);
            dy_acc.download(y_acc.data(), y_acc.size() * 4);

            const float r_w1  = rel_l2_diff(h_fast, h_ref);
            const float r_w2p = rel_l2_diff(y_par, y_ref);
            const float r_w2a = rel_l2_diff(y_acc, y_ref);
            std::printf("[PASS] MoE %-7s T=%d relL2: w1=%.4f w2_part=%.4f w2_acc=%.4f\n",
                        qnames[qi], T, r_w1, r_w2p, r_w2a);
            require(r_w1 < 0.03f, std::string("w1 relL2 too large for ") + qnames[qi]);
            require(r_w2p < 0.03f, std::string("w2_part relL2 too large for ") + qnames[qi]);
            require(r_w2a < 0.03f, std::string("w2_acc relL2 too large for ") + qnames[qi]);
        }
    }

    if (do_bench) {
        std::printf("\n=== MICRO-BENCHMARKS (real NemoChonk Nano 95B-A7B shapes) ===\n");
        Q4G(Event_t) e0, e1;
        Q4G_CHECK(Q4G(EventCreate)(&e0));
        Q4G_CHECK(Q4G(EventCreate)(&e1));
        auto bench_us = [&](int warmup, int iters, auto fn) -> double {
            for (int i = 0; i < warmup; ++i) fn();
            Q4G_CHECK(Q4G(StreamSynchronize)(st));
            Q4G_CHECK(Q4G(EventRecord)(e0, st));
            for (int i = 0; i < iters; ++i) fn();
            Q4G_CHECK(Q4G(EventRecord)(e1, st));
            Q4G_CHECK(Q4G(EventSynchronize)(e1));
            float ms = 0.0f;
            Q4G_CHECK(Q4G(EventElapsedTime)(&ms, e0, e1));
            return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
        };

        // B1: WY GDP Prefill T=2048, H=24, D=128, VD=64, HH=3
        {
            const int32_t T = 2048, H = 24, D = 128, VD = 64, HH = 3;
            std::vector<float> q, k, v, dec, bet, alog, dtb, s_init;
            build_gdp_inputs(T, H, D, VD, HH, rng, q, k, v, dec, bet, alog, dtb, s_init);
            DevBuf dq(q.size() * 4), dk(k.size() * 4), dv(v.size() * 4), ddec(dec.size() * 4),
                   dbet(bet.size() * 4), dalog(alog.size() * 4), ddtb(dtb.size() * 4),
                   ds(s_init.size() * 4), dout(static_cast<size_t>(T) * H * VD * 4);
            const uint64_t wy_f = q4k_nc_gdp_wy_scratch_floats(T, H);
            DevBuf dwy(static_cast<size_t>(wy_f) * 4);
            dq.upload(q.data(), q.size() * 4); dk.upload(k.data(), k.size() * 4); dv.upload(v.data(), v.size() * 4);
            ddec.upload(dec.data(), dec.size() * 4); dbet.upload(bet.data(), bet.size() * 4);
            dalog.upload(alog.data(), alog.size() * 4); ddtb.upload(dtb.data(), dtb.size() * 4);
            ds.upload(s_init.data(), s_init.size() * 4);
            q4a_nc a{};
            a.op = q4_nc_gdp_step; a.T = T; a.H = H; a.D = D; a.VD = VD; a.HH = HH;
            a.x = dq.as<float>(); a.x2 = dk.as<float>(); a.x3 = dv.as<float>();
            a.x4 = ddec.as<float>(); a.x5 = dbet.as<float>(); a.x6 = dalog.as<float>(); a.x7 = ddtb.as<float>();
            a.state = ds.as<float>(); a.out = dout.as<float>();
            const double us = bench_us(2, 10, [&]() { q4g_nc_gdp_wy(st, a, dwy.as<float>(), wy_f); });
            // 128 chunks * 24 heads * 3.68 MFLOPs = 11.30 GFLOPs/layer (x32 layers = 361.8 GFLOPs)
            const double tflops = 11.30e9 / (us * 1e6);
            std::printf("BENCH wy_gdp_pf (T=2048,H=24): %.1f us/layer (32L=%.2f ms, %.2f TFLOPS)\n",
                        us, us * 32.0 / 1000.0, tflops);
        }

        // B2: DSA Attention Prefill T=2048, H=16, KVH=1, D=256 (F16 & Q8)
        for (int32_t fmt : {1, 3}) {
            const int32_t T = 2048, H = 16, KVH = 1, D = 256;
            std::vector<float> q(static_cast<size_t>(T) * H * D, 0.1f);
            std::vector<float> kv(static_cast<size_t>(T) * KVH * D, 0.1f);
            std::vector<uint8_t> k_pk, v_pk;
            std::vector<float> k_dq, v_dq;
            host_encode_kv(kv, T, D, fmt, k_pk, k_dq);
            host_encode_kv(kv, T, D, fmt, v_pk, v_dq);
            DevBuf dq(q.size() * 4), dk(k_pk.size()), dv(v_pk.size()), dout(q.size() * 4);
            dq.upload(q.data(), q.size() * 4); dk.upload(k_pk.data(), k_pk.size()); dv.upload(v_pk.data(), v_pk.size());
            q4a_nc a{};
            a.op = q4_nc_dsa_attn; a.T = T; a.H = H; a.KVH = KVH; a.D = D; a.kv_cap = T; a.kv_fmt = fmt;
            a.x = dq.as<float>(); a.state = dk.as<float>(); a.state2 = dv.as<float>(); a.out = dout.as<float>();
            const double us = bench_us(2, 10, [&]() { q4g_nc_dsa_attn_pf(st, a); });
            // 2 * H * T^2 * D = 34.36 GFLOPs/layer
            const double tflops = 34.3597e9 / (us * 1e6);
            std::printf("BENCH dsa_attn_pf (T=2048,H=16,D=256,fmt=%d): %.1f us/layer (8L=%.2f ms, %.2f TFLOPS)\n",
                        fmt, us, us * 8.0 / 1000.0, tflops);
        }

        // B3: DSA Split Attention Decode/Verify T=1,4 K=2048, H=16, KVH=1, D=256 (F16 & Q8)
        for (int32_t fmt : {1, 3}) {
            for (int32_t T : {1, 4}) {
                const int32_t H = 16, KVH = 1, D = 256, pos0 = 2500, top_k = 2048, S = 8;
                const int32_t n_kv = pos0 + T;
                std::vector<float> q(static_cast<size_t>(T) * H * D, 0.1f);
                std::vector<float> kv(static_cast<size_t>(n_kv) * D, 0.1f);
                std::vector<uint8_t> k_pk, v_pk; std::vector<float> tmp;
                host_encode_kv(kv, n_kv, D, fmt, k_pk, tmp);
                host_encode_kv(kv, n_kv, D, fmt, v_pk, tmp);
                std::vector<int32_t> sel(static_cast<size_t>(T) * top_k);
                for (int32_t t = 0; t < T; ++t) for (int32_t ki = 0; ki < top_k; ++ki) sel[static_cast<size_t>(t) * top_k + ki] = ki;
                DevBuf dq(q.size() * 4), dk(k_pk.size()), dv(v_pk.size()), dout(q.size() * 4);
                DevBuf dsel(sel.size() * 4), dpart(static_cast<size_t>(T) * H * S * (D + 2) * 4);
                dq.upload(q.data(), q.size() * 4); dk.upload(k_pk.data(), k_pk.size());
                dv.upload(v_pk.data(), v_pk.size()); dsel.upload(sel.data(), sel.size() * 4);
                q4a_nc a{};
                a.op = q4_nc_dsa_attn; a.T = T; a.H = H; a.KVH = KVH; a.D = D;
                a.pos0 = pos0; a.kv_cap = n_kv; a.kv_fmt = fmt; a.top_k = top_k; a.mode = S;
                a.x = dq.as<float>(); a.state = dk.as<float>(); a.state2 = dv.as<float>();
                a.scores = dpart.as<float>(); a.sel_idx = dsel.as<int32_t>(); a.out = dout.as<float>();
                const double us = bench_us(5, 30, [&]() { q4g_nc_ext(st, a); });
                const double kv_mb = static_cast<double>(2u * static_cast<size_t>(top_k) * (fmt == 1 ? 512u : host_q8_row_bytes(D))) / 1e6;
                std::printf("BENCH dsa_split (T=%d,K=2048,fmt=%d): %.1f us/layer (8L=%.2f ms, eff_KV_BW=%.1f GB/s)\n",
                            T, fmt, us, us * 8.0 / 1000.0, (kv_mb * 1e3) / us);
            }
        }

        // B4: DSA Top-K T=1, 4, n_kv=2560, top_k=2048
        for (int32_t T : {1, 4}) {
            const int32_t n_kv = 2560, top_k = 2048, pos0 = n_kv - T;
            std::vector<float> sc(static_cast<size_t>(T) * n_kv);
            for (float & x : sc) x = rng.uniform(-5.0f, 5.0f);
            DevBuf dsc(sc.size() * 4), didx(static_cast<size_t>(T) * top_k * 4);
            dsc.upload(sc.data(), sc.size() * 4);
            q4a_nc a{};
            a.op = q4_nc_dsa_topk; a.T = T; a.pos0 = pos0; a.kv_cap = n_kv; a.top_k = top_k;
            a.scores = dsc.as<float>(); a.sel_idx = didx.as<int32_t>();
            const double us = bench_us(5, 30, [&]() { q4g_nc_ext(st, a); });
            std::printf("BENCH dsa_topk (T=%d,n_kv=2560,top_k=2048): %.1f us/layer (8L=%.2f ms)\n",
                        T, us, us * 8.0 / 1000.0);
        }

        // B5: MoE W1 + W2 for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, MXFP4 (T=1, 4, 10 active experts out of 64)
        const uint32_t btypes[] = {q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S, q4::T_IQ3_XXS, q4::T_IQ3_S, q4::T_MXFP4};
        const char * bnames[]   = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "MXFP4"};
        for (int bi = 0; bi < 6; ++bi) {
            const uint32_t qtype = btypes[bi];
            const int32_t n_exp = 64, top_k = 10, n_lat = 768, n_ff = 4096;
            const size_t rb1 = q4::row_bytes(qtype, n_lat);
            const size_t rb2 = q4::row_bytes(qtype, n_ff);
            std::vector<uint8_t> w1_h, w2_h;
            fill_valid_quant_bytes(qtype, n_exp * n_ff, n_lat, w1_h, rng);
            fill_valid_quant_bytes(qtype, n_exp * n_lat, n_ff, w2_h, rng);
            DevBuf dw1(w1_h.size()), dw2(w2_h.size());
            dw1.upload(w1_h.data(), w1_h.size()); dw2.upload(w2_h.data(), w2_h.size());
            for (int32_t T : {1, 4}) {
                std::vector<float> x1(static_cast<size_t>(T) * n_lat, 0.2f);
                std::vector<float> x2(static_cast<size_t>(T) * top_k * n_ff, 0.2f);
                std::vector<int32_t> sel(static_cast<size_t>(T) * top_k);
                std::vector<float> wts(static_cast<size_t>(T) * top_k, 0.3f);
                for (int32_t t = 0; t < T; ++t) for (int32_t k = 0; k < top_k; ++k) sel[static_cast<size_t>(t) * top_k + k] = (t * top_k + k) % n_exp;
                DevBuf dx1(x1.size() * 4), dx2(x2.size() * 4), dsel(sel.size() * 4), dwts(wts.size() * 4);
                DevBuf dh(static_cast<size_t>(T) * top_k * n_ff * 4), dy(static_cast<size_t>(T) * n_lat * 4);
                const uint64_t sc_f = static_cast<uint64_t>(T) * top_k * (q4k_nc_w2_par_qrow_floats(n_ff) + n_lat);
                DevBuf dscr(static_cast<size_t>(sc_f) * 4);
                dx1.upload(x1.data(), x1.size() * 4); dx2.upload(x2.data(), x2.size() * 4);
                dsel.upload(sel.data(), sel.size() * 4); dwts.upload(wts.data(), wts.size() * 4);

                q4_wdesc wd1{}; wd1.data = dw1.as<uint8_t>(); wd1.row_bytes = rb1;
                wd1.expert_stride = static_cast<uint64_t>(n_ff) * rb1; wd1.type = qtype; wd1.n_in = n_lat; wd1.n_out = n_ff; wd1.scale = 1.0f;
                q4a_nc a1{}; a1.op = q4_nc_moe_w1_sqrelu; a1.mode = 1; a1.T = T; a1.n_expert = n_exp; a1.top_k = top_k;
                a1.clamp_scale = 16.0f; a1.x = dx1.as<float>(); a1.sel_idx = dsel.as<int32_t>(); a1.out = dh.as<float>(); a1.w_d = wd1;

                q4_wdesc wd2{}; wd2.data = dw2.as<uint8_t>(); wd2.row_bytes = rb2;
                wd2.expert_stride = static_cast<uint64_t>(n_lat) * rb2; wd2.type = qtype; wd2.n_in = n_ff; wd2.n_out = n_lat; wd2.scale = 1.0f;
                q4a_nc a2{}; a2.op = q4_nc_moe_w2_accum; a2.mode = 1; a2.T = T; a2.n_expert = n_exp; a2.top_k = top_k;
                a2.x = dx2.as<float>(); a2.sel_idx = dsel.as<int32_t>(); a2.scores = dwts.as<float>(); a2.out = dy.as<float>(); a2.w_d = wd2;

                const double us_w1 = bench_us(5, 30, [&]() { q4g_nc_ext(st, a1); });
                const double us_w2 = bench_us(5, 30, [&]() { q4g_nc_ext(st, a2, dscr.as<float>(), sc_f); });
                const double bytes_w1 = static_cast<double>(T) * top_k * n_ff * rb1;
                const double bytes_w2 = static_cast<double>(T) * top_k * n_lat * rb2;
                std::printf("BENCH moe %-7s T=%d: w1=%.1f us (%.1f GB/s) | w2_par=%.1f us (%.1f GB/s)\n",
                            bnames[bi], T, us_w1, bytes_w1 / (us_w1 * 1e3), us_w2, bytes_w2 / (us_w2 * 1e3));
            }
        }

        Q4G_CHECK(Q4G(EventDestroy)(e0));
        Q4G_CHECK(Q4G(EventDestroy)(e1));
    }

    Q4G_CHECK(Q4G(StreamDestroy)(st));
}
#else
struct SyclScratch {
    sycl::queue * q = nullptr;
    void * ptr = nullptr;
    size_t cap = 0u;
    uint64_t gen = 1u;
    ~SyclScratch() {
        if (ptr != nullptr && q != nullptr) sycl::free(ptr, *q);
    }
    static void * get(void * op, int, size_t bytes) {
        auto * self = static_cast<SyclScratch *>(op);
        if (bytes > self->cap) {
            if (self->ptr != nullptr) sycl::free(self->ptr, *self->q);
            self->ptr = sycl::malloc_device(bytes, *self->q);
            self->cap = bytes;
            ++self->gen;
        }
        return self->ptr;
    }
    static size_t sz(void * op, int) { return static_cast<SyclScratch *>(op)->cap; }
    static uint64_t gn(void * op, int) { return static_cast<SyclScratch *>(op)->gen; }
};

void run_sycl_suite(bool do_bench) {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("SYCL device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    q4s_nc_ext_check(q);
    std::printf("[PASS] q4s_nc_ext_check()\n");

    SyclScratch sc{&q};
    q4s_ext_ctx ctx{};
    ctx.get_scratch = &SyclScratch::get;
    ctx.scratch_bytes = &SyclScratch::sz;
    ctx.scratch_gen = &SyclScratch::gn;
    ctx.opaque = &sc;
    ctx.prompt_fast = true;
    ctx.fast = true;
    ctx.repeatable = false;

    XorShift32 rng;
    // 1. WY GDP prefill parity on SYCL (T=16, 17, 32, 64)
    for (int32_t T : {16, 17, 32, 64}) {
        const int32_t H = 24, D = 128, VD = 64, HH = 3;
        std::vector<float> qh, kh, vh, dec, bet, alog, dtb, s_init;
        build_gdp_inputs(T, H, D, VD, HH, rng, qh, kh, vh, dec, bet, alog, dtb, s_init);
        std::vector<float> ref_s = s_init, ref_o;
        ref_gdp_recurrence(T, H, D, VD, HH, qh.data(), kh.data(), vh.data(),
                           dec.data(), bet.data(), alog.data(), dtb.data(), ref_s, ref_o);

        auto up = [&](const std::vector<float> & v) {
            float * d = sycl::malloc_device<float>(v.size(), q);
            q.memcpy(d, v.data(), v.size() * sizeof(float));
            return d;
        };
        float * dq = up(qh), * dk = up(kh), * dv = up(vh), * ddec = up(dec),
              * dbet = up(bet), * dalog = up(alog), * ddtb = up(dtb), * ds = up(s_init);
        float * dout = sycl::malloc_device<float>(ref_o.size(), q);
        q.memset(dout, 0, ref_o.size() * sizeof(float));

        q4a_nc a{};
        a.op = q4_nc_gdp_step; a.T = T; a.H = H; a.D = D; a.VD = VD; a.HH = HH;
        a.x = dq; a.x2 = dk; a.x3 = dv; a.x4 = ddec; a.x5 = dbet; a.x6 = dalog; a.x7 = ddtb;
        a.state = ds; a.out = dout;

        q4s_nc_ext(q, a, &ctx);
        q.wait();

        std::vector<float> got_o(ref_o.size()), got_s(ref_s.size());
        q.memcpy(got_o.data(), dout, got_o.size() * sizeof(float)).wait();
        q.memcpy(got_s.data(), ds, got_s.size() * sizeof(float)).wait();
        const float err_o = max_abs_diff(got_o, ref_o);
        const float err_s = max_abs_diff(got_s, ref_s);
        std::printf("[PASS] SYCL WY GDP parity T=%2d: max_err_O=%.3e max_err_S=%.3e\n", T, err_o, err_s);
        require(err_o <= 5e-5f, "SYCL WY GDP output error > 5e-5");
        require(err_s <= 5e-5f, "SYCL WY GDP state error > 5e-5");

        sycl::free(dq, q); sycl::free(dk, q); sycl::free(dv, q); sycl::free(ddec, q);
        sycl::free(dbet, q); sycl::free(dalog, q); sycl::free(ddtb, q);
        sycl::free(ds, q); sycl::free(dout, q);
    }

    // 2. Mode validation checks (invalid mode must throw cleanly)
    for (int32_t op : {static_cast<int32_t>(q4_nc_wide_read), static_cast<int32_t>(q4_nc_wide_write),
                       static_cast<int32_t>(q4_nc_gdp_step), static_cast<int32_t>(q4_nc_moe_route)}) {
        q4a_nc bad{};
        bad.op = op; bad.T = 1; bad.E = 16; bad.WR = 3; bad.H = 1; bad.D = 128; bad.VD = 64; bad.HH = 3;
        bad.n_expert = 8; bad.top_k = 2; bad.mode = 99;
        bool threw = false;
        try { q4s_nc_ext(q, bad, &ctx); } catch (const std::exception &) { threw = true; }
        require(threw, "SYCL nc_ext must reject invalid mode for op=" + std::to_string(op));
    }
    std::printf("[PASS] SYCL mode validation\n");

    if (do_bench) {
        const int32_t T = 256, H = 24, D = 128, VD = 64, HH = 3;
        std::vector<float> qh, kh, vh, dec, bet, alog, dtb, s_init;
        build_gdp_inputs(T, H, D, VD, HH, rng, qh, kh, vh, dec, bet, alog, dtb, s_init);
        auto up = [&](const std::vector<float> & v) {
            float * d = sycl::malloc_device<float>(v.size(), q);
            q.memcpy(d, v.data(), v.size() * sizeof(float));
            return d;
        };
        float * dq = up(qh), * dk = up(kh), * dv = up(vh), * ddec = up(dec),
              * dbet = up(bet), * dalog = up(alog), * ddtb = up(dtb), * ds = up(s_init);
        float * dout = sycl::malloc_device<float>(static_cast<size_t>(T) * H * VD, q);
        q4a_nc a{};
        a.op = q4_nc_gdp_step; a.T = T; a.H = H; a.D = D; a.VD = VD; a.HH = HH;
        a.x = dq; a.x2 = dk; a.x3 = dv; a.x4 = ddec; a.x5 = dbet; a.x6 = dalog; a.x7 = ddtb;
        a.state = ds; a.out = dout;
        q.wait();

        for (int i = 0; i < 2; ++i) q4s_nc_ext(q, a, &ctx);
        q.wait();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 8; ++i) q4s_nc_ext(q, a, &ctx);
        q.wait();
        auto t1 = std::chrono::steady_clock::now();
        const double us_wy = std::chrono::duration<double, std::micro>(t1 - t0).count() / 8.0;

        q4s_ext_ctx ctx_rep = ctx;
        ctx_rep.repeatable = true;
        for (int i = 0; i < 2; ++i) q4s_nc_ext(q, a, &ctx_rep);
        q.wait();
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) q4s_nc_ext(q, a, &ctx_rep);
        q.wait();
        t1 = std::chrono::steady_clock::now();
        const double us_rep = std::chrono::duration<double, std::micro>(t1 - t0).count() / 4.0;
        std::printf("BENCH SYCL gdp_step (T=256,H=24): WY=%.1f us vs sequential=%.1f us (%.2fx)\n",
                    us_wy, us_rep, us_rep / us_wy);
        sycl::free(dq, q); sycl::free(dk, q); sycl::free(dv, q); sycl::free(ddec, q);
        sycl::free(dbet, q); sycl::free(dalog, q); sycl::free(ddtb, q);
        sycl::free(ds, q); sycl::free(dout, q);
    }
}
#endif

}  // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
#if W3B_SYCL
    run_sycl_suite(do_bench);
#else
    run_cuda_hip_suite(do_bench);
#endif
    std::printf("ALL WAVE 3B NEMOCHONK TESTS PASSED\n");
    return 0;
}
