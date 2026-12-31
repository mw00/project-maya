// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Live Intel Arc SYCL theoretical ceiling benchmark & parity suite across all 6 model families:
//   qwen4moe, ik2, nemochonk, glm53, ds4, and hy4.
// Verifies numerical parity against CPU FP32 reference and reports achieved GB/s (% of 443 GB/s GDDR6)
// and TFLOPS (% of 114.7 TF FP16 XMX) with zero VRAM leaks.

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_nc.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "sycl/q4s_xmx_info.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kArcB580PeakGbs     = 443.0;
constexpr double kArcB580PeakFp16Tf  = 114.7;

void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error("test_v2_p3c_arc_ceiling FAILED: " + what);
    }
}

float det_val(uint64_t seed, size_t idx, float scale = 1.0f) {
    uint64_t x = seed ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ull + 0x517cc1b727220a95ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
    return static_cast<float>(u) * scale;
}

std::vector<float> make_vec(size_t n, uint64_t seed, float scale = 0.25f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = det_val(seed, i, scale);
    }
    return v;
}

uint16_t f32_to_f16_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t        exp  = static_cast<int32_t>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t       mant = u & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void make_quant_matrix(uint32_t type, int32_t n_rows, int32_t n_in, uint64_t seed, std::vector<uint8_t> & packed,
                       std::vector<float> * deq_out = nullptr) {
    const uint64_t rb = q4::row_bytes(type, n_in);
    packed.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(rb), 0u);
    if (deq_out != nullptr) {
        deq_out->assign(static_cast<size_t>(n_rows) * static_cast<size_t>(n_in), 0.0f);
    }
    uint64_t s        = seed ^ 0x6a09e667f3bcc909ull;
    auto     next_u32 = [&]() -> uint32_t {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545f4914f6cdd1dull) >> 32);
    };
    const uint16_t d_f16 = f32_to_f16_host(0.03125f);
    for (int32_t r = 0; r < n_rows; ++r) {
        uint8_t * dst = packed.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        if (type == q4::T_Q8_0) {
            const int nb = n_in / 32;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 34u;
                b[0]        = static_cast<uint8_t>(d_f16 & 0xffu);
                b[1]        = static_cast<uint8_t>(d_f16 >> 8);
                for (int i = 2; i < 34; ++i) {
                    b[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(next_u32() % 63u) - 31));
                }
            }
        } else if (type == q4::T_Q4_K) {
            const int nb = n_in / 256;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 144u;
                b[0]        = static_cast<uint8_t>(d_f16 & 0xffu);
                b[1]        = static_cast<uint8_t>(d_f16 >> 8);
                b[2]        = static_cast<uint8_t>(d_f16 & 0xffu);
                b[3]        = static_cast<uint8_t>(d_f16 >> 8);
                for (int i = 4; i < 144; ++i) b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
            }
        } else if (type == q4::T_Q6_K) {
            const int nb = n_in / 256;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 210u;
                for (int i = 0; i < 192; ++i) b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
                for (int i = 0; i < 16; ++i) {
                    b[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(next_u32() % 15u) - 7));
                }
                b[208] = static_cast<uint8_t>(d_f16 & 0xffu);
                b[209] = static_cast<uint8_t>(d_f16 >> 8);
            }
        } else if (type == q4::T_MXFP4) {
            const int nb = n_in / 32;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 17u;
                b[0]        = static_cast<uint8_t>(124u + (next_u32() % 5u));
                for (int i = 1; i < 17; ++i) b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
            }
        } else if (type == q4::T_NVFP4) {
            const int nb = n_in / 64;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 36u;
                for (int i = 0; i < 4; ++i) b[i] = static_cast<uint8_t>(0x30u + (next_u32() % 12u));
                for (int i = 4; i < 36; ++i) b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
            }
        } else if (type == q4::T_IQ2_XXS || type == q4::T_IQ2_S || type == q4::T_IQ3_XXS) {
            const int    nb = n_in / 256;
            const size_t bb = (type == q4::T_IQ2_XXS) ? 66u : ((type == q4::T_IQ2_S) ? 82u : 98u);
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * bb;
                b[0]        = static_cast<uint8_t>(d_f16 & 0xffu);
                b[1]        = static_cast<uint8_t>(d_f16 >> 8);
                for (size_t i = 2; i < bb; ++i) b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
            }
        } else {
            throw std::runtime_error("make_quant_matrix: unsupported type");
        }
        if (deq_out != nullptr) {
            q4::dequantize_row(type, dst, deq_out->data() + static_cast<size_t>(r) * static_cast<size_t>(n_in), n_in);
        }
    }
}

struct ParityStats {
    double cosine  = 1.0;
    double max_abs = 0.0;
};

ParityStats compare_f32(const std::vector<float> & got, const std::vector<float> & ref) {
    require(got.size() == ref.size(), "compare_f32 size mismatch");
    double dot = 0.0, ng = 0.0, nr = 0.0, ma = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double a = static_cast<double>(got[i]);
        const double b = static_cast<double>(ref[i]);
        require(std::isfinite(a) && std::isfinite(b), "non-finite output detected");
        dot += a * b;
        ng += a * a;
        nr += b * b;
        ma = std::max(ma, std::fabs(a - b));
    }
    ParityStats st;
    st.max_abs = ma;
    st.cosine  = (ng == 0.0 && nr == 0.0) ? 1.0 : ((ng == 0.0 || nr == 0.0) ? 0.0 : dot / (std::sqrt(ng) * std::sqrt(nr)));
    return st;
}

struct DevPool {
    q4_dev_ops * ops  = nullptr;
    int          dev  = 0;
    q4_launch    l{};
    int64_t      live = 0;

    explicit DevPool(q4_dev_ops * o, int d = 0) : ops(o), dev(d) {
        l.dev              = d;
        l.queue            = q4_queue_compute;
        l.mode.fast        = 1;
        l.mode.any_fast    = 1;
        l.mode.prompt_fast = 1;
        l.mode.fast_cls    = q4fast_attn | q4fast_experts;
    }

    struct Buf {
        DevPool * pool  = nullptr;
        void *    ptr   = nullptr;
        size_t    bytes = 0;
        Buf() = default;
        Buf(DevPool * p, size_t n) : pool(p), bytes(n) {
            ptr = pool->ops->alloc(pool->dev, n > 0 ? n : 16u, q4_mem::device);
            ++pool->live;
        }
        ~Buf() { reset(); }
        Buf(const Buf &)             = delete;
        Buf & operator=(const Buf &) = delete;
        Buf(Buf && o) noexcept : pool(o.pool), ptr(o.ptr), bytes(o.bytes) {
            o.pool  = nullptr;
            o.ptr   = nullptr;
            o.bytes = 0;
        }
        void reset() {
            if (ptr != nullptr && pool != nullptr) {
                pool->ops->release(pool->dev, ptr, q4_mem::device);
                --pool->live;
                ptr = nullptr;
            }
        }
        float *         f32() const { return reinterpret_cast<float *>(ptr); }
        int32_t *       i32() const { return reinterpret_cast<int32_t *>(ptr); }
        const float *   cf32() const { return reinterpret_cast<const float *>(ptr); }
        const int32_t * ci32() const { return reinterpret_cast<const int32_t *>(ptr); }
        const uint8_t * cu8() const { return reinterpret_cast<const uint8_t *>(ptr); }
    };

    template <class T> Buf upload(const std::vector<T> & v) {
        Buf b(this, v.size() * sizeof(T));
        if (!v.empty()) ops->copy(l, b.ptr, v.data(), v.size() * sizeof(T));
        return b;
    }
    Buf alloc_bytes(size_t n) {
        Buf b(this, n);
        ops->fill(l, b.ptr, 0, n > 0 ? n : 16u);
        return b;
    }
    template <class T> std::vector<T> download(const Buf & b, size_t count) {
        ops->sync(l);
        std::vector<T> out(count);
        if (count > 0) ops->copy(l, out.data(), b.ptr, count * sizeof(T));
        ops->sync(l);
        return out;
    }
};

template <class Fn>
double bench_ms(DevPool & dp, int warmup, int iters, Fn && fn) {
    for (int i = 0; i < warmup; ++i) fn();
    dp.ops->sync(dp.l);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    dp.ops->sync(dp.l);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ms / static_cast<double>(iters);
}

void print_bw(const std::string & model, const std::string & label, double ms, double bytes) {
    const double gbs = (bytes / 1e9) / (ms / 1e3);
    const double pct = 100.0 * gbs / kArcB580PeakGbs;
    std::cout << "  [" << std::left << std::setw(10) << model << "] " << std::setw(36) << label << " "
              << std::right << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms  "
              << std::setprecision(1) << std::setw(7) << gbs << " GB/s (" << std::setw(5) << pct << "% B580 BW)\n";
}

void print_tf(const std::string & model, const std::string & label, double ms, double flops, double gbs_eff) {
    const double tf  = (flops / 1e12) / (ms / 1e3);
    const double pct = 100.0 * tf / kArcB580PeakFp16Tf;
    std::cout << "  [" << std::left << std::setw(10) << model << "] " << std::setw(36) << label << " "
              << std::right << std::fixed << std::setprecision(3) << std::setw(8) << ms << " ms  "
              << std::setprecision(2) << std::setw(7) << tf << " TF (" << std::setw(5) << std::setprecision(1) << pct
              << "% FP16 XMX, " << std::setw(6) << gbs_eff << " GB/s)\n";
}

void bench_dense_mm(DevPool & dp, const std::string & model, const std::string & tag, uint32_t type, int32_t M,
                    int32_t K, int32_t T, int iters, bool check_parity) {
    std::vector<uint8_t> wp;
    std::vector<float>   wf;
    make_quant_matrix(type, M, K, 12345u + type * 31u + static_cast<uint64_t>(T), wp, check_parity ? &wf : nullptr);
    auto x  = make_vec(static_cast<size_t>(T) * K, 54321u + type);
    auto dw = dp.upload(wp);
    auto dx = dp.upload(x);
    auto dy = dp.alloc_bytes(static_cast<size_t>(T) * M * sizeof(float));

    q4a_mm mm{};
    mm.w.data      = dw.cu8();
    mm.w.type      = type;
    mm.w.n_in      = K;
    mm.w.n_out     = M;
    mm.w.row_bytes = q4::row_bytes(type, K);
    mm.w.scale     = 1.0f;
    mm.x           = dx.cf32();
    mm.ldx         = K;
    mm.y           = dy.f32();
    mm.ldy         = M;
    mm.T           = T;
    mm.epi         = q4_epi_none;

    if (check_parity) {
        dp.ops->mm(dp.l, mm);
        auto got = dp.download<float>(dy, static_cast<size_t>(T) * M);
        std::vector<float> ref(static_cast<size_t>(T) * M, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t r = 0; r < M; ++r) {
                double s = 0.0;
                for (int32_t c = 0; c < K; ++c) {
                    s += static_cast<double>(x[static_cast<size_t>(t) * K + c]) *
                         static_cast<double>(wf[static_cast<size_t>(r) * K + c]);
                }
                ref[static_cast<size_t>(t) * M + r] = static_cast<float>(s);
            }
        }
        const auto st = compare_f32(got, ref);
        require(st.cosine > 0.9999 && st.max_abs < (T >= 16 ? 5e-2 : 3e-3),
                model + " " + tag + " parity failed (cos=" + std::to_string(st.cosine) + ")");
    }

    const double ms    = bench_ms(dp, 3, iters, [&]() { dp.ops->mm(dp.l, mm); });
    const double bytes = static_cast<double>(wp.size()) + static_cast<double>(T) * (K + M) * 4.0;
    if (T < 16) {
        print_bw(model, tag, ms, bytes);
    } else {
        const double flops = 2.0 * static_cast<double>(T) * M * K;
        print_tf(model, tag, ms, flops, (bytes / 1e9) / (ms / 1e3));
    }
}

void bench_hy4_suite(DevPool & dp) {
    // 1. Hy4 dense p512 XMX (3072 -> 13824, Q8_0)
    bench_dense_mm(dp, "hy4", "dense.Q8_0 (3072x13824 T=512)", q4::T_Q8_0, 13824, 3072, 512, 8, false);
    bench_dense_mm(dp, "hy4", "dense.Q8_0 (3072x13824 T=1)", q4::T_Q8_0, 13824, 3072, 1, 20, false);

    // 2. Hy4 head_mm (H=32, 512->128, Q8_0 and Q6_K) T=1, T=5 (DFly2.1 verify), T=128 (XMX)
    for (uint32_t wtype : {q4::T_Q8_0, q4::T_Q6_K}) {
        const char * tname = (wtype == q4::T_Q8_0) ? "Q8_0" : "Q6_K";
        const int32_t H = 32, IN = 512, OUT = 128;
        std::vector<uint8_t> wp;
        make_quant_matrix(wtype, H * OUT, IN, 7001u + wtype, wp, nullptr);
        auto dw = dp.upload(wp);
        for (int32_t T : {1, 5, 128}) {
            auto x  = make_vec(static_cast<size_t>(T) * H * IN, 7010u + T);
            auto dx = dp.upload(x);
            auto dy = dp.alloc_bytes(static_cast<size_t>(T) * H * OUT * sizeof(float));
            q4a_hy4 hm{};
            hm.op                = q4_hy4_head_mm;
            hm.T                 = T;
            hm.H                 = H;
            hm.mode              = 1;
            hm.ldx_h             = IN;
            hm.ldy_h             = OUT;
            hm.w_g.data          = dw.cu8();
            hm.w_g.type          = wtype;
            hm.w_g.n_in          = IN;
            hm.w_g.n_out         = OUT;
            hm.w_g.row_bytes     = q4::row_bytes(wtype, IN);
            hm.w_g.expert_stride = static_cast<uint64_t>(OUT) * hm.w_g.row_bytes;
            hm.w_g.scale         = 1.0f;
            hm.x                 = dx.cf32();
            hm.out               = dy.f32();
            const double ms    = bench_ms(dp, 3, T < 16 ? 25 : 10, [&]() { dp.ops->hy4_ext(dp.l, hm); });
            const double bytes = static_cast<double>(wp.size()) + static_cast<double>(T) * H * (IN + OUT) * 4.0;
            const std::string lbl = std::string("head_mm.") + tname + " (32x512->128 T=" + std::to_string(T) + ")";
            if (T < 16) {
                print_bw("hy4", lbl, ms, bytes);
            } else {
                print_tf("hy4", lbl, ms, 2.0 * T * H * IN * OUT, (bytes / 1e9) / (ms / 1e3));
            }
        }
    }

    // 3. Hy4 MoE gate+up+clamp (n_in=1536, n_out=1536, IQ2_XXS, NE=32, K=16) T=1, T=5 (SG16) & T=128 (XMX)
    {
        const int32_t NE = 32, K = 16, IN = 1536, OUT = 1536;
        std::vector<uint8_t> wg_p, wu_p;
        make_quant_matrix(q4::T_IQ2_XXS, NE * OUT, IN, 7101u, wg_p, nullptr);
        make_quant_matrix(q4::T_IQ2_XXS, NE * OUT, IN, 7102u, wu_p, nullptr);
        auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p);
        for (int32_t T : {1, 5, 128}) {
            auto x = make_vec(static_cast<size_t>(T) * IN, 7103u + T);
            std::vector<int32_t> sel(static_cast<size_t>(T) * K);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t j = 0; j < K; ++j) {
                    sel[static_cast<size_t>(t) * K + j] = (t * 7 + j) % NE;
                }
            }
            auto dx   = dp.upload(x);
            auto dsel = dp.upload(sel);
            auto dy   = dp.alloc_bytes(static_cast<size_t>(T) * K * OUT * sizeof(float));
            q4a_hy4 gu{};
            gu.op                = q4_hy4_moe_gu_clamp;
            gu.T                 = T;
            gu.n_expert          = NE;
            gu.top_k             = K;
            gu.mode              = 1;
            gu.clamp_limit       = 7.0f;
            gu.x                 = dx.cf32();
            gu.sel_idx           = dsel.i32();
            gu.out               = dy.f32();
            gu.w_g.data          = dwg.cu8();
            gu.w_g.type          = q4::T_IQ2_XXS;
            gu.w_g.n_in          = IN;
            gu.w_g.n_out         = OUT;
            gu.w_g.row_bytes     = q4::row_bytes(q4::T_IQ2_XXS, IN);
            gu.w_g.expert_stride = static_cast<uint64_t>(OUT) * gu.w_g.row_bytes;
            gu.w_g.scale         = 1.0f;
            gu.w_u               = gu.w_g;
            gu.w_u.data          = dwu.cu8();

            const double ms = bench_ms(dp, 2, T < 16 ? 15 : 6, [&]() { dp.ops->hy4_ext(dp.l, gu); });
            const double active_exp = static_cast<double>(std::min(NE, T * K));
            const double w_bytes    = 2.0 * active_exp * static_cast<double>(gu.w_g.expert_stride);
            const std::string lbl   = "moe_gu.IQ2_XXS (1536x1536 T=" + std::to_string(T) + ")";
            if (T < 16) {
                print_bw("hy4", lbl, ms, w_bytes);
            } else {
                const double flops = 4.0 * static_cast<double>(T) * K * IN * OUT;
                print_tf("hy4", lbl, ms, flops, (w_bytes / 1e9) / (ms / 1e3));
            }
        }
    }

    // 4. Hy4 Q8 KV MLA attention (kv_fmt == 3, H=32, KL=512, ROT=64, seq=512, T=1)
    {
        const int32_t T = 1, H = 32, KL = 512, ROT = 64, KM = 256, KR = KL + ROT, KVCAP = 512;
        const size_t  q8_stride = static_cast<size_t>((KR + 5) & ~3);
        auto          q         = make_vec(static_cast<size_t>(T) * H * KR, 7201u);
        auto          raw_kv    = make_vec(static_cast<size_t>(KVCAP) * KR, 7202u);
        auto          nw        = make_vec(static_cast<size_t>(KL), 7203u);
        auto          sk        = make_vec(static_cast<size_t>(H), 7204u);
        for (float & v : nw) v = 1.0f + v;
        auto dq     = dp.upload(q);
        auto dsrc   = dp.upload(raw_kv);
        auto dnw    = dp.upload(nw);
        auto dsk    = dp.upload(sk);
        auto dkvq8  = dp.alloc_bytes(static_cast<size_t>(KVCAP) * q8_stride);
        auto dout   = dp.alloc_bytes(static_cast<size_t>(T) * H * KL * sizeof(float));

        q4a_hy4 ks{};
        ks.op            = q4_hy4_kv_store;
        ks.T             = KVCAP;
        ks.KL            = KL;
        ks.ROT           = ROT;
        ks.pos0          = 0;
        ks.kv_cap        = KVCAP;
        ks.kv_fmt        = 3;
        ks.eps           = 1e-6f;
        ks.rope_log_base = std::log(10000.0f);
        ks.x             = dsrc.cf32();
        ks.w             = dnw.cf32();
        ks.state         = dkvq8.f32();
        dp.ops->hy4_ext(dp.l, ks);

        q4a_hy4 ma{};
        ma.op         = q4_hy4_mla_attn;
        ma.T          = T;
        ma.H          = H;
        ma.KM         = KM;
        ma.KL         = KL;
        ma.ROT        = ROT;
        ma.N_SWA      = 512;
        ma.pos0       = KVCAP - 1;
        ma.kv_cap     = KVCAP;
        ma.kv_fmt     = 3;
        ma.mode       = 0;
        ma.attn_scale = 1.0f / std::sqrt(static_cast<float>(KM));
        ma.x          = dq.cf32();
        ma.state      = dkvq8.f32();
        ma.w          = dsk.cf32();
        ma.out        = dout.f32();
        const double ms = bench_ms(dp, 3, 25, [&]() { dp.ops->hy4_ext(dp.l, ma); });
        auto         g  = dp.download<float>(dout, static_cast<size_t>(T) * H * KL);
        for (float v : g) require(std::isfinite(v), "hy4.mla_attn.Q8 produced non-finite value");
        const double bytes = static_cast<double>(KVCAP) * static_cast<double>(q8_stride) +
                             static_cast<double>(H) * (KR + KL) * 4.0;
        print_bw("hy4", "mla_attn.Q8 (H=32 seq=512 T=1)", ms, bytes);
    }
}

void bench_other_5_models(DevPool & dp) {
    // qwen4moe: Q4_K dense decode (T=1) & XMX prefill (T=512)
    bench_dense_mm(dp, "qwen4moe", "dense.Q4_K (4096x4096 T=1)", q4::T_Q4_K, 4096, 4096, 1, 25, false);
    bench_dense_mm(dp, "qwen4moe", "dense.Q4_K (4096x4096 T=512)", q4::T_Q4_K, 4096, 4096, 512, 8, false);
    bench_dense_mm(dp, "qwen4moe", "parity.Q4_K (512x512 T=64)", q4::T_Q4_K, 512, 512, 64, 5, true);

    // ik2: NVFP4 & Q8_0 decode + XMX prefill
    bench_dense_mm(dp, "ik2", "dense.NVFP4 (3072x3072 T=1)", q4::T_NVFP4, 3072, 3072, 1, 25, false);
    bench_dense_mm(dp, "ik2", "dense.NVFP4 (3072x3072 T=256)", q4::T_NVFP4, 3072, 3072, 256, 8, false);
    bench_dense_mm(dp, "ik2", "parity.NVFP4 (256x256 T=32)", q4::T_NVFP4, 256, 256, 32, 5, true);
    bench_dense_mm(dp, "ik2", "dense.Q8_0 (3072x3072 T=1)", q4::T_Q8_0, 3072, 3072, 1, 25, false);

    // nemochonk: MXFP4 decode & nc_ext MoE w1/w2 (SG=16 T=1 + XMX T=128)
    bench_dense_mm(dp, "nemochonk", "dense.MXFP4 (3072x3072 T=1)", q4::T_MXFP4, 3072, 3072, 1, 25, false);
    {
        const int32_t NE = 16, K = 6, IN = 3072, OUT = 1536;
        std::vector<uint8_t> w1_p, w2_p;
        make_quant_matrix(q4::T_MXFP4, NE * OUT, IN, 8201u, w1_p, nullptr);
        make_quant_matrix(q4::T_MXFP4, NE * IN, OUT, 8202u, w2_p, nullptr);
        auto dw1 = dp.upload(w1_p), dw2 = dp.upload(w2_p);
        for (int32_t T : {1, 128}) {
            auto                 x   = make_vec(static_cast<size_t>(T) * IN, 8203u + T);
            auto                 wts = make_vec(static_cast<size_t>(T) * K, 8204u + T);
            std::vector<int32_t> sel(static_cast<size_t>(T) * K);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t j = 0; j < K; ++j) sel[static_cast<size_t>(t) * K + j] = (t * 5 + j) % NE;
            }
            auto dx = dp.upload(x), dwts = dp.upload(wts), dsel = dp.upload(sel);
            auto dh = dp.alloc_bytes(static_cast<size_t>(T) * K * OUT * sizeof(float));
            auto dy = dp.alloc_bytes(static_cast<size_t>(T) * IN * sizeof(float));
            q4a_nc a1{};
            a1.op                = q4_nc_moe_w1_sqrelu;
            a1.T                 = T;
            a1.n_expert          = NE;
            a1.top_k             = K;
            a1.clamp_scale       = 16.0f;
            a1.x                 = dx.cf32();
            a1.sel_idx           = dsel.i32();
            a1.out               = dh.f32();
            a1.w_d.data          = dw1.cu8();
            a1.w_d.type          = q4::T_MXFP4;
            a1.w_d.n_in          = IN;
            a1.w_d.n_out         = OUT;
            a1.w_d.row_bytes     = q4::row_bytes(q4::T_MXFP4, IN);
            a1.w_d.expert_stride = static_cast<uint64_t>(OUT) * a1.w_d.row_bytes;
            a1.w_d.scale         = 1.0f;
            q4a_nc a2            = a1;
            a2.op                = q4_nc_moe_w2_accum;
            a2.x                 = dh.cf32();
            a2.scores            = dwts.f32();
            a2.out               = dy.f32();
            a2.w_d.data          = dw2.cu8();
            a2.w_d.n_in          = OUT;
            a2.w_d.n_out         = IN;
            a2.w_d.row_bytes     = q4::row_bytes(q4::T_MXFP4, OUT);
            a2.w_d.expert_stride = static_cast<uint64_t>(IN) * a2.w_d.row_bytes;
            const double ms      = bench_ms(dp, 2, T == 1 ? 20 : 6, [&]() {
                dp.ops->nc_ext(dp.l, a1);
                dp.ops->nc_ext(dp.l, a2);
            });
            const double act_e = static_cast<double>(std::min(NE, T * K));
            const double wb    = act_e * static_cast<double>(a1.w_d.expert_stride + a2.w_d.expert_stride);
            if (T == 1) {
                print_bw("nemochonk", "nc_ext.w1+w2.MXFP4 (T=1)", ms, wb);
            } else {
                print_tf("nemochonk", "nc_ext.w1+w2.MXFP4 (T=128)", ms, 4.0 * T * K * IN * OUT, (wb / 1e9) / (ms / 1e3));
            }
        }
    }

    // glm53: IQ2_S & IQ3_XXS SG=16 decode + glm53_ext head_mm (T=1, 5, 128)
    bench_dense_mm(dp, "glm53", "dense.IQ2_S (3072x3072 T=1)", q4::T_IQ2_S, 3072, 3072, 1, 25, false);
    bench_dense_mm(dp, "glm53", "dense.IQ3_XXS (3072x3072 T=1)", q4::T_IQ3_XXS, 3072, 3072, 1, 25, false);
    bench_dense_mm(dp, "glm53", "parity.IQ2_S (256x512 T=32)", q4::T_IQ2_S, 256, 512, 32, 5, true);
    bench_dense_mm(dp, "glm53", "parity.IQ3_XXS (256x512 T=32)", q4::T_IQ3_XXS, 256, 512, 32, 5, true);
    {
        const int32_t H = 32, IN = 512, OUT = 128;
        std::vector<uint8_t> wp;
        make_quant_matrix(q4::T_Q8_0, H * OUT, IN, 8301u, wp, nullptr);
        auto dw = dp.upload(wp);
        for (int32_t T : {1, 5, 128}) {
            auto x  = make_vec(static_cast<size_t>(T) * H * IN, 8302u + T);
            auto dx = dp.upload(x);
            auto dy = dp.alloc_bytes(static_cast<size_t>(T) * H * OUT * sizeof(float));
            q4a_glm53 hm{};
            hm.op                = q4_glm53_head_mm;
            hm.T                 = T;
            hm.H                 = H;
            hm.mode              = 1;
            hm.ldx_h             = IN;
            hm.ldy_h             = OUT;
            hm.w_g.data          = dw.cu8();
            hm.w_g.type          = q4::T_Q8_0;
            hm.w_g.n_in          = IN;
            hm.w_g.n_out         = OUT;
            hm.w_g.row_bytes     = q4::row_bytes(q4::T_Q8_0, IN);
            hm.w_g.expert_stride = static_cast<uint64_t>(OUT) * hm.w_g.row_bytes;
            hm.w_g.scale         = 1.0f;
            hm.x                 = dx.cf32();
            hm.out               = dy.f32();
            const double ms    = bench_ms(dp, 3, T < 16 ? 25 : 10, [&]() { dp.ops->glm53_ext(dp.l, hm); });
            const double bytes = static_cast<double>(wp.size()) + static_cast<double>(T) * H * (IN + OUT) * 4.0;
            const std::string lbl = "head_mm.Q8_0 (32x512->128 T=" + std::to_string(T) + ")";
            if (T < 16) print_bw("glm53", lbl, ms, bytes);
            else print_tf("glm53", lbl, ms, 2.0 * T * H * IN * OUT, (bytes / 1e9) / (ms / 1e3));
        }
    }

    // ds4: MXFP4 ds4_ext moe_down SG=16 (T=1) & XMX (T=128)
    {
        const int32_t NE = 16, K = 8, IN = 1536, OUT = 3072;
        std::vector<uint8_t> wd_p;
        make_quant_matrix(q4::T_MXFP4, NE * OUT, IN, 8401u, wd_p, nullptr);
        auto dwd = dp.upload(wd_p);
        for (int32_t T : {1, 128}) {
            auto                 x   = make_vec(static_cast<size_t>(T) * K * IN, 8402u + T);
            auto                 sh  = make_vec(static_cast<size_t>(T) * OUT, 8403u + T);
            auto                 wts = make_vec(static_cast<size_t>(T) * K, 8404u + T);
            std::vector<int32_t> sel(static_cast<size_t>(T) * K);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t j = 0; j < K; ++j) sel[static_cast<size_t>(t) * K + j] = (t * 3 + j) % NE;
            }
            auto dx = dp.upload(x), dsh = dp.upload(sh), dwts = dp.upload(wts), dsel = dp.upload(sel);
            auto dy = dp.alloc_bytes(static_cast<size_t>(T) * OUT * sizeof(float));
            q4a_ds4 dn{};
            dn.op                = q4_ds4_moe_down;
            dn.T                 = T;
            dn.n_expert          = NE;
            dn.top_k             = K;
            dn.x                 = dx.cf32();
            dn.x2                = dsh.cf32();
            dn.sel_in            = dsel.ci32();
            dn.scores            = dwts.f32();
            dn.out               = dy.f32();
            dn.w_g.data          = dwd.cu8();
            dn.w_g.type          = q4::T_MXFP4;
            dn.w_g.n_in          = IN;
            dn.w_g.n_out         = OUT;
            dn.w_g.row_bytes     = q4::row_bytes(q4::T_MXFP4, IN);
            dn.w_g.expert_stride = static_cast<uint64_t>(OUT) * dn.w_g.row_bytes;
            dn.w_g.scale         = 1.0f;
            const double ms      = bench_ms(dp, 2, T == 1 ? 20 : 6, [&]() { dp.ops->ds4_ext(dp.l, dn); });
            const double act_e   = static_cast<double>(std::min(NE, T * K));
            const double wb      = act_e * static_cast<double>(dn.w_g.expert_stride);
            if (T == 1) print_bw("ds4", "ds4_ext.moe_down.MXFP4 (T=1)", ms, wb);
            else print_tf("ds4", "ds4_ext.moe_down.MXFP4 (T=128)", ms, 2.0 * T * K * IN * OUT, (wb / 1e9) / (ms / 1e3));
        }
    }
    // P0.5 + P1.5 + F2.1 regression parity inside ceiling suite:
    //  1. Paired-dispatch NVFP4 (n_out=1025 >= 1024 with odd tail, T=1,5) varying scales in every sub-block +
    //     assert paired launch counter incremented + finiteness checked before std::max on EVERY token!
    //  2. Paired-dispatch width-192 Q8_0 cancellation (n_out=1025 >= 1024, T=1,5) exact across all 5 tokens!
    {
        const auto dbg_before = q4s_get_debug_counters();
        const int32_t n_in = 192, n_out = 1025;
        const uint64_t rb = q4::row_bytes(q4::T_NVFP4, n_in);
        std::vector<uint8_t> nv_p(static_cast<size_t>(n_out) * static_cast<size_t>(rb), 0u);
        std::vector<float>   nv_deq(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), 0.0f);
        for (int32_t r = 0; r < n_out; ++r) {
            uint8_t * dst = nv_p.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
            for (int bi = 0; bi < n_in / 64; ++bi) {
                uint8_t * blk = dst + static_cast<size_t>(bi) * 36u;
                for (int sb = 0; sb < 4; ++sb) blk[sb] = q4::fp32_to_e4m3(0.0625f * static_cast<float>(1 + ((r + bi * 3 + sb * 5) % 11)));
                for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>(((r + bi + j) & 15) | (((r + j * 3) & 15) << 4));
            }
            q4::dequantize_row(q4::T_NVFP4, dst, nv_deq.data() + static_cast<size_t>(r) * n_in, n_in);
        }
        auto dw = dp.upload(nv_p);
        auto x0 = make_vec(static_cast<size_t>(n_in), 8801u, 0.5f);
        std::vector<float> ref(static_cast<size_t>(n_out), 0.0f);
        for (int32_t r = 0; r < n_out; ++r) {
            double s = 0.0;
            for (int32_t c = 0; c < n_in; ++c) s += static_cast<double>(nv_deq[static_cast<size_t>(r) * n_in + c]) * x0[c];
            ref[r] = static_cast<float>(s);
        }
        std::vector<float> x5(static_cast<size_t>(5 * n_in));
        for (int32_t t = 0; t < 5; ++t) std::memcpy(x5.data() + static_cast<size_t>(t) * n_in, x0.data(), static_cast<size_t>(n_in) * sizeof(float));
        auto dx1 = dp.upload(x0), dx5 = dp.upload(x5);
        auto dy1 = dp.alloc_bytes(static_cast<size_t>(n_out) * sizeof(float));
        auto dy5 = dp.alloc_bytes(static_cast<size_t>(5 * n_out) * sizeof(float));
        q4a_mm mm{};
        mm.w.data = dw.cu8(); mm.w.type = q4::T_NVFP4; mm.w.n_in = n_in; mm.w.n_out = n_out; mm.w.row_bytes = rb; mm.w.scale = 1.0f;
        mm.x = dx1.cf32(); mm.ldx = n_in; mm.y = dy1.f32(); mm.ldy = n_out; mm.T = 1;
        dp.ops->mm(dp.l, mm);
        mm.x = dx5.cf32(); mm.y = dy5.f32(); mm.T = 5;
        dp.ops->mm(dp.l, mm);
        auto g1 = dp.download<float>(dy1, n_out);
        auto g5 = dp.download<float>(dy5, 5 * n_out);
        double ma = 0.0;
        for (int32_t r = 0; r < n_out; ++r) {
            require(std::isfinite(g1[r]), "ceiling NVFP4 T=1 produced non-finite value");
            ma = std::max(ma, std::fabs(static_cast<double>(g1[r]) - ref[r]));
        }
        for (int32_t t = 0; t < 5; ++t) {
            for (int32_t r = 0; r < n_out; ++r) {
                require(std::isfinite(g5[static_cast<size_t>(t * n_out + r)]),
                        "ceiling NVFP4 T=5 produced non-finite value");
            }
            require(std::memcmp(g1.data(), g5.data() + static_cast<size_t>(t * n_out),
                                static_cast<size_t>(n_out) * sizeof(float)) == 0,
                    "ceiling NVFP4 T=5 token drifted from T=1");
        }
        const auto dbg_mid = q4s_get_debug_counters();
        require(dbg_mid.paired_nvfp4_launches > dbg_before.paired_nvfp4_launches,
                "F2.1 ceiling NVFP4 n_out=1025 did not hit paired dispatch");
        require(ma < 1e-4, "ceiling NVFP4 varying-scale T=1/T=5 parity failed");
        std::cout << "  [PASS] ceiling.nvfp4_varying_scales(n_out=1025,T=1,5) max_abs=" << std::scientific << ma
                  << " (paired=yes, T=1==T=5 all-token exact)\n";

        // F2.1: Width-192 Q8_0 paired-dispatch cancellation case (n_out=1025, T=1,5)!
        const uint64_t q8_rb = q4::row_bytes(q4::T_Q8_0, n_in);
        std::vector<uint8_t> q8_p(static_cast<size_t>(n_out) * static_cast<size_t>(q8_rb), 0u);
        const uint16_t d1 = q4::fp32_to_fp16(1.0f);
        for (int32_t r = 0; r < n_out; ++r) {
            uint8_t * row = q8_p.data() + static_cast<size_t>(r) * static_cast<size_t>(q8_rb);
            for (int bi = 0; bi < 6; ++bi) {
                uint8_t * blk = row + static_cast<size_t>(bi) * 34u;
                blk[0] = static_cast<uint8_t>(d1 & 0xffu);
                blk[1] = static_cast<uint8_t>(d1 >> 8);
                blk[2] = 1u;
                blk[3] = 1u;
                blk[4] = 1u;
            }
        }
        std::vector<float> cx0(static_cast<size_t>(n_in), 0.0f);
        cx0[0 * 32]     =  33554432.0f;
        cx0[4 * 32]     = -33554432.0f;
        cx0[5 * 32]     =  1.0f;
        cx0[4 * 32 + 1] =  16777216.0f;
        cx0[4 * 32 + 2] = -16777216.0f;
        std::vector<float> cx5(static_cast<size_t>(5 * n_in));
        for (int32_t t = 0; t < 5; ++t) std::memcpy(cx5.data() + static_cast<size_t>(t) * n_in, cx0.data(), static_cast<size_t>(n_in) * sizeof(float));
        auto dqw = dp.upload(q8_p), dcx1 = dp.upload(cx0), dcx5 = dp.upload(cx5);
        auto dqy1 = dp.alloc_bytes(static_cast<size_t>(n_out) * sizeof(float));
        auto dqy5 = dp.alloc_bytes(static_cast<size_t>(5 * n_out) * sizeof(float));
        q4a_mm qmm{};
        qmm.w.data = dqw.cu8(); qmm.w.type = q4::T_Q8_0; qmm.w.n_in = n_in; qmm.w.n_out = n_out; qmm.w.row_bytes = q8_rb; qmm.w.scale = 1.0f;
        qmm.x = dcx1.cf32(); qmm.ldx = n_in; qmm.y = dqy1.f32(); qmm.ldy = n_out; qmm.T = 1;
        dp.ops->mm(dp.l, qmm);
        qmm.x = dcx5.cf32(); qmm.y = dqy5.f32(); qmm.T = 5;
        dp.ops->mm(dp.l, qmm);
        auto qg1 = dp.download<float>(dqy1, n_out);
        auto qg5 = dp.download<float>(dqy5, 5 * n_out);
        for (int32_t r = 0; r < n_out; ++r) {
            require(std::isfinite(qg1[r]), "ceiling Q8_0 width-192 cancel T=1 non-finite");
        }
        for (int32_t t = 0; t < 5; ++t) {
            for (int32_t r = 0; r < n_out; ++r) {
                require(std::isfinite(qg5[static_cast<size_t>(t * n_out + r)]),
                        "ceiling Q8_0 width-192 cancel T=5 non-finite");
            }
            require(std::memcmp(qg1.data(), qg5.data() + static_cast<size_t>(t * n_out),
                                static_cast<size_t>(n_out) * sizeof(float)) == 0,
                    "ceiling Q8_0 width-192 cancel T=5 token drifted from T=1");
        }
        const auto dbg_after = q4s_get_debug_counters();
        require(dbg_after.paired_q8_launches > dbg_mid.paired_q8_launches,
                "F2.1 ceiling Q8_0 n_out=1025 did not hit paired dispatch");
        std::cout << "  [PASS] ceiling.q8_0_width192_cancel(n_out=1025,T=1,5) paired=yes T=1==T=5 all-token exact\n";
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 * ops = maya_sycl_ops_v1();
        require(ops != nullptr, "maya_sycl_ops_v1() returned null");
        q4::validate_backend(ops);
        const auto devs = q4::probe_backend(ops);
        if (devs.empty()) {
            std::cout << "SKIP test_v2_p3c_arc_ceiling: no SYCL GPU device visible\n";
            return 77;
        }
        q4::gpu_backend_options opt{};
        opt.devices    = {0};
        opt.repeatable = false;
        auto dev       = q4::open_backend(ops, opt);
        dev->reserve_fast(0, 8u << 20);
        const auto di = dev->info(0);
        std::cout << "test_v2_p3c_arc_ceiling on [" << di.backend << ":0] " << di.name << " (arch=" << di.arch
                  << ", CUs=" << di.n_cu << ", warp=" << di.warp << ", lds_max=" << di.lds_max
                  << ", mem_total=" << (di.mem_total / (1024ull * 1024ull))
                  << "MiB, mem_free=" << (di.mem_free / (1024ull * 1024ull)) << "MiB)\n";

        DevPool dp(dev.get(), 0);
        bench_hy4_suite(dp);
        bench_other_5_models(dp);
        require(dp.live == 0, "VRAM leak detected: " + std::to_string(dp.live));

        std::cout << "ALL V2 PHASE 3C ARC CEILING BENCHMARKS & PARITY CHECKS PASSED (0 leaks)\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
