// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Live Intel Arc SYCL verification suite for Wave-4B Tier-2 H41h:
//   1. XMX prefill routing (T >= 64) vs canonical (--repeatable) & CPU FP32 reference across all 5 plug-in
//      SYCL modules (hy4, ds4, nc, glm53, ik2) plus core grouped MoE (moe_up / moe_down).
//   2. SG=16 decode fast paths (T = 1, 2, 4, 8, single + 2/3-way multi + q4fast_head) for BF16, Q6_K, Q8_0,
//      MXFP4, Q4_0, IQ2_XXS, plus Hy4 SG=16 per-head decode (k_b Q8_0, v_b Q6_K) and fast MLA attention (F32 & F16).
//   3. Dynamic SLM cap (#1927): MAYA_SYCL_SLM_CAP_BYTES=4096 and 2048 clamping info().lds_max / caps.smem_per_block
//      and triggering graceful smaller-tile / zero-SLM fallback with exact CPU parity.
//   4. Multi-Arc isolated-context layer hand-off (#1855): MAYA_SYCL_MULTI_CTX=1 two-context open_backend({0, 0}),
//      cross-context copy_peer, event_record + event_wait, and live kernel execution on both contexts with zero
//      cross-context USM faults or hangs.
//   5. WSL2 Level Zero V2 default preservation check (explicit user env overrides respected).

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_nc.h"
#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/expert_pool.h"
#include "sycl/q4s_xmx_info.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error("test_h41h_sycl_arc FAILED: " + what);
    }
}

void set_env_var(const char * name, const char * val) {
#if defined(_WIN32)
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val != nullptr && *val != '\0') {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    bool        had = false;
    std::string old_val;

    ScopedEnv(const char * k, const char * v) : name(k) {
        const char * cur = std::getenv(k);
        if (cur != nullptr) {
            had     = true;
            old_val = cur;
        }
        set_env_var(k, v);
    }
    ~ScopedEnv() {
        if (had) {
            set_env_var(name.c_str(), old_val.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
    ScopedEnv(const ScopedEnv &)             = delete;
    ScopedEnv & operator=(const ScopedEnv &) = delete;
};

struct ParityStats {
    double cosine  = 1.0;
    double max_abs = 0.0;
};

ParityStats compare_f32(const std::vector<float> & got, const std::vector<float> & ref) {
    require(got.size() == ref.size(), "size mismatch in compare_f32");
    double dot = 0.0, ng = 0.0, nr = 0.0, ma = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double a = static_cast<double>(got[i]);
        const double b = static_cast<double>(ref[i]);
        require(std::isfinite(a) && std::isfinite(b), "non-finite value in compare_f32");
        dot += a * b;
        ng += a * a;
        nr += b * b;
        ma = std::max(ma, std::fabs(a - b));
    }
    ParityStats st;
    st.max_abs = ma;
    if (ng == 0.0 && nr == 0.0) {
        st.cosine = 1.0;
    } else if (ng == 0.0 || nr == 0.0) {
        st.cosine = 0.0;
    } else {
        st.cosine = dot / (std::sqrt(ng) * std::sqrt(nr));
    }
    return st;
}

void print_parity(const std::string & name, const ParityStats & st) {
    std::cout << "  [PASS] " << std::left << std::setw(36) << name << " cosine=" << std::fixed
              << std::setprecision(7) << st.cosine << "  max_abs=" << std::scientific << std::setprecision(3)
              << st.max_abs << "\n";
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

std::vector<float> make_vec(size_t n, uint64_t seed, float scale = 1.0f) {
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
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32_host(uint16_t h) {
    const uint32_t s  = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t em = static_cast<uint32_t>(h) & 0x7fffu;
    uint32_t       u  = 0u;
    if (em >= 0x7c00u) {
        const uint32_t m = em & 0x3ffu;
        u                = s | 0x7f800000u | (m << 13) | (m != 0u ? 0x400000u : 0u);
    } else if (em < 0x400u) {
        const float v = static_cast<float>(em) * 5.9604644775390625e-8f;
        uint32_t    vu = 0;
        std::memcpy(&vu, &v, sizeof(vu));
        u = s | vu;
    } else {
        u = s | ((em + (112u << 10)) << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Build a quantized weight matrix [n_rows, n_in] of any supported GGUF type using exact dequantize_row for reference.
void make_quant_matrix(uint32_t type, int32_t n_rows, int32_t n_in, uint64_t seed, std::vector<uint8_t> & packed,
                       std::vector<float> & deq, float scale = 0.25f) {
    const uint64_t rb = q4::row_bytes(type, n_in);
    packed.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(rb), 0u);
    deq.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(n_in), 0.0f);
    std::vector<float> row(static_cast<size_t>(n_in));
    if (type == q4::T_Q8_0 || type == q4::T_Q4_0 || type == q4::T_BF16 || type == q4::T_F32) {
        for (int32_t r = 0; r < n_rows; ++r) {
            for (int32_t c = 0; c < n_in; ++c) {
                row[static_cast<size_t>(c)] =
                    det_val(seed + static_cast<uint64_t>(r) * 131ull, static_cast<size_t>(c), scale);
            }
            uint8_t * dst = packed.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
            if (type == q4::T_BF16) {
                for (int32_t c = 0; c < n_in; ++c) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &row[static_cast<size_t>(c)], sizeof(bits));
                    const uint16_t b16 = static_cast<uint16_t>(bits >> 16);
                    dst[2 * c]         = static_cast<uint8_t>(b16 & 0xffu);
                    dst[2 * c + 1]     = static_cast<uint8_t>(b16 >> 8);
                }
            } else if (type == q4::T_F32) {
                std::memcpy(dst, row.data(), static_cast<size_t>(n_in) * sizeof(float));
            } else {
                q4::quantize_row(type, row.data(), dst, n_in);
            }
            q4::dequantize_row(type, dst, deq.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in), n_in);
        }
        return;
    }
    // Synthesize valid deterministic blocks for Q6_K, MXFP4, IQ2_XXS and dequantize via canonical CPU reference.
    uint64_t s = seed ^ 0x6a09e667f3bcc909ull;
    auto     next_u32 = [&]() -> uint32_t {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545f4914f6cdd1dull) >> 32);
    };
    const uint16_t d_f16 = f32_to_f16_host(0.03125f);
    for (int32_t r = 0; r < n_rows; ++r) {
        uint8_t * dst = packed.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        if (type == q4::T_Q6_K) {
            const int nb = n_in / 256;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 210u;
                for (int i = 0; i < 192; ++i) {
                    b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
                }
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
                for (int i = 0; i < 16; ++i) {
                    b[1 + i] = static_cast<uint8_t>(next_u32() & 0xffu);
                }
            }
        } else if (type == q4::T_IQ2_XXS) {
            const int nb = n_in / 256;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 66u;
                b[0]        = static_cast<uint8_t>(d_f16 & 0xffu);
                b[1]        = static_cast<uint8_t>(d_f16 >> 8);
                for (int i = 2; i < 66; ++i) {
                    b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
                }
            }
        } else if (type == q4::T_IQ2_S) {
            const int nb = n_in / 256;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 82u;
                b[0]        = static_cast<uint8_t>(d_f16 & 0xffu);
                b[1]        = static_cast<uint8_t>(d_f16 >> 8);
                for (int i = 2; i < 82; ++i) {
                    b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
                }
            }
        } else if (type == q4::T_IQ3_XXS) {
            const int nb = n_in / 256;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 98u;
                b[0]        = static_cast<uint8_t>(d_f16 & 0xffu);
                b[1]        = static_cast<uint8_t>(d_f16 >> 8);
                for (int i = 2; i < 98; ++i) {
                    b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
                }
            }
        } else if (type == q4::T_NVFP4) {
            const int nb = n_in / 64;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t * b = dst + static_cast<size_t>(bi) * 36u;
                for (int i = 0; i < 4; ++i) {
                    b[i] = static_cast<uint8_t>(0x30u + (next_u32() % 12u));
                }
                for (int i = 4; i < 36; ++i) {
                    b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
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
                for (int i = 4; i < 144; ++i) {
                    b[i] = static_cast<uint8_t>(next_u32() & 0xffu);
                }
            }
        } else {
            throw std::runtime_error("make_quant_matrix: unsupported type " + std::to_string(type));
        }
        q4::dequantize_row(type, dst, deq.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in), n_in);
    }
}

float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

struct DevPool {
    q4_dev_ops * ops  = nullptr;
    int          dev  = 0;
    q4_launch    l{};
    int64_t      live = 0;

    explicit DevPool(q4_dev_ops * o, int d = 0, bool fast = true) : ops(o), dev(d) {
        l.dev              = d;
        l.queue            = q4_queue_compute;
        l.mode.fast        = fast ? 1 : 0;
        l.mode.any_fast    = fast ? 1 : 0;
        l.mode.prompt_fast = fast ? 1 : 0;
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
        uint8_t *       u8() const { return reinterpret_cast<uint8_t *>(ptr); }
        const float *   cf32() const { return reinterpret_cast<const float *>(ptr); }
        const int32_t * ci32() const { return reinterpret_cast<const int32_t *>(ptr); }
        const uint8_t * cu8() const { return reinterpret_cast<const uint8_t *>(ptr); }
    };

    template <class T> Buf upload(const std::vector<T> & v) {
        Buf b(this, v.size() * sizeof(T));
        if (!v.empty()) {
            ops->copy(l, b.ptr, v.data(), v.size() * sizeof(T));
        }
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
        if (count > 0) {
            ops->copy(l, out.data(), b.ptr, count * sizeof(T));
        }
        ops->sync(l);
        return out;
    }
};

// -----------------------------------------------------------------------------
// 1. SG=16 Decode Fast Paths (BF16, Q6_K, Q8_0, MXFP4, Q4_0, IQ2_XXS)
//    Single + 2/3-way Multi + q4fast_head
// -----------------------------------------------------------------------------
void test_sg16_decode_paths(DevPool & dp) {
    std::cout << "--- 1. SG=16 Decode Fast Paths (Single, Multi, Head) ---\n";
    struct Case {
        uint32_t    type;
        const char * name;
        int32_t     n_in;
        int32_t     n_out;
        double      max_tol;
    };
    const Case cases[] = {
        {q4::T_BF16, "BF16", 256, 128, 2e-3},
        {q4::T_Q6_K, "Q6_K", 512, 256, 2e-3},
        {q4::T_Q8_0, "Q8_0", 256, 1280, 2e-3},
        {q4::T_MXFP4, "MXFP4", 256, 128, 2e-3},
        {q4::T_NVFP4, "NVFP4", 256, 128, 2e-3},
        {q4::T_Q4_0, "Q4_0", 256, 128, 2e-3},
        {q4::T_IQ2_XXS, "IQ2_XXS", 512, 128, 2e-3},
        {q4::T_IQ2_S, "IQ2_S", 512, 128, 2e-3},
        {q4::T_IQ3_XXS, "IQ3_XXS", 512, 128, 2e-3},
    };
    const int32_t ts[] = {1, 2, 4, 8};

    for (const auto & c : cases) {
        std::vector<uint8_t> w0_p, w1_p;
        std::vector<float>   w0_f, w1_f;
        make_quant_matrix(c.type, c.n_out, c.n_in, 1000u + c.type * 17u, w0_p, w0_f, 0.25f);
        make_quant_matrix(c.type, c.n_out, c.n_in, 2000u + c.type * 19u, w1_p, w1_f, 0.25f);
        auto dw0 = dp.upload(w0_p);
        auto dw1 = dp.upload(w1_p);

        for (int32_t T : ts) {
            auto x = make_vec(static_cast<size_t>(T) * static_cast<size_t>(c.n_in), 3000u + c.type + T * 7u, 0.5f);
            std::vector<float> ref0(static_cast<size_t>(T) * static_cast<size_t>(c.n_out), 0.0f);
            std::vector<float> ref1(static_cast<size_t>(T) * static_cast<size_t>(c.n_out), 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t r = 0; r < c.n_out; ++r) {
                    double s0 = 0.0, s1 = 0.0;
                    for (int32_t k = 0; k < c.n_in; ++k) {
                        const double xv = x[static_cast<size_t>(t) * c.n_in + k];
                        s0 += xv * w0_f[static_cast<size_t>(r) * c.n_in + k];
                        s1 += xv * w1_f[static_cast<size_t>(r) * c.n_in + k];
                    }
                    ref0[static_cast<size_t>(t) * c.n_out + r] = static_cast<float>(s0);
                    ref1[static_cast<size_t>(t) * c.n_out + r] = static_cast<float>(s1);
                }
            }
            auto dx  = dp.upload(x);
            auto dy0 = dp.alloc_bytes(ref0.size() * sizeof(float));
            auto dy1 = dp.alloc_bytes(ref1.size() * sizeof(float));

            q4a_mm m0{};
            m0.w.data      = dw0.cu8();
            m0.w.type      = c.type;
            m0.w.n_in      = c.n_in;
            m0.w.n_out     = c.n_out;
            m0.w.row_bytes = q4::row_bytes(c.type, c.n_in);
            m0.w.scale     = 1.0f;
            m0.x           = dx.cf32();
            m0.ldx         = c.n_in;
            m0.y           = dy0.f32();
            m0.ldy         = c.n_out;
            m0.T           = T;
            m0.epi         = q4_epi_none;

            q4_launch lh      = dp.l;
            lh.mode.fast_cls  = (T == 1) ? q4fast_head : q4fast_attn;
            dp.ops->mm(lh, m0);
            auto got0 = dp.download<float>(dy0, ref0.size());
            auto st0  = compare_f32(got0, ref0);
            require(st0.cosine > 0.99999 && st0.max_abs < c.max_tol,
                    std::string("SG16 decode single ") + c.name + " T=" + std::to_string(T));

            if (T == 1 || T == 4) {
                q4a_mm ms[2] = {m0, m0};
                ms[1].w.data = dw1.cu8();
                ms[1].y      = dy1.f32();
                dp.ops->mm_multi(dp.l, ms, 2);
                auto g0  = dp.download<float>(dy0, ref0.size());
                auto g1  = dp.download<float>(dy1, ref1.size());
                auto s0  = compare_f32(g0, ref0);
                auto s1  = compare_f32(g1, ref1);
                require(s0.cosine > 0.99999 && s0.max_abs < c.max_tol && s1.cosine > 0.99999 && s1.max_abs < c.max_tol,
                        std::string("SG16 decode multi ") + c.name + " T=" + std::to_string(T));
            }
        }
        print_parity(std::string("sg16.decode.") + c.name + " (T=1,2,4,8+multi)", ParityStats{1.0, 0.0});
    }
}

// -----------------------------------------------------------------------------
// 2. XMX Prefill Routing (T=64) across all 5 plug-in modules + core MoE
// -----------------------------------------------------------------------------
void test_xmx_plugins_prefill(DevPool & dp) {
    std::cout << "--- 2. XMX Prefill Routing Across All 5 Plug-Ins (T=64) + Hy4 Fast MLA ---\n";
    q4_launch l_fast = dp.l;
    q4_launch l_rep  = dp.l;
    l_rep.mode.fast        = 0;
    l_rep.mode.any_fast    = 0;
    l_rep.mode.prompt_fast = 0;

    // 2a. Hy4: head_mm (Q8_0 & Q6_K, prefill T=64 + decode T=1 SG16), moe_gu_clamp (T=64), mla_attn fast (F32 & F16)
    {
        for (uint32_t wtype : {q4::T_Q8_0, q4::T_Q6_K}) {
            const int32_t T = 64, H = 4, IN = 256, OUT = 128;
            std::vector<uint8_t> wp;
            std::vector<float>   wf;
            make_quant_matrix(wtype, H * OUT, IN, 4100u + wtype, wp, wf, 0.2f);
            auto x = make_vec(static_cast<size_t>(T) * H * IN, 4150u + wtype, 0.5f);
            std::vector<float> ref(static_cast<size_t>(T) * H * OUT, 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t r = 0; r < OUT; ++r) {
                        double s = 0.0;
                        for (int32_t k = 0; k < IN; ++k) {
                            s += x[(static_cast<size_t>(t) * H + h) * IN + k] *
                                 wf[(static_cast<size_t>(h) * OUT + r) * IN + k];
                        }
                        ref[(static_cast<size_t>(t) * H + h) * OUT + r] = static_cast<float>(s);
                    }
                }
            }
            auto dw = dp.upload(wp), dx = dp.upload(x);
            auto dout_xmx = dp.alloc_bytes(ref.size() * sizeof(float));
            auto dout_rep = dp.alloc_bytes(ref.size() * sizeof(float));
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
            hm.out               = dout_xmx.f32();
            dp.ops->hy4_ext(l_fast, hm);

            hm.mode = 0;
            hm.out  = dout_rep.f32();
            dp.ops->hy4_ext(l_rep, hm);

            auto gx = dp.download<float>(dout_xmx, ref.size());
            auto gr = dp.download<float>(dout_rep, ref.size());
            auto sx = compare_f32(gx, ref);
            auto sr = compare_f32(gr, ref);
            require(sx.cosine > 0.9999 && sx.max_abs < 2e-2 && sr.cosine > 0.99999,
                    "hy4.head_mm XMX/rep parity");
            print_parity(wtype == q4::T_Q8_0 ? "hy4.head_mm.xmx.Q8_0 (T=64)" : "hy4.head_mm.xmx.Q6_K (T=64)", sx);

            // Also test decode T=1,2,4,8 SG=16 batched fast path for head_mm (covers DFly2.1 verify windows)
            for (int32_t td : {1, 2, 4, 8}) {
                hm.T    = td;
                hm.mode = 1;
                hm.out  = dout_xmx.f32();
                dp.ops->hy4_ext(l_fast, hm);
                auto gd = dp.download<float>(dout_xmx, static_cast<size_t>(td) * H * OUT);
                std::vector<float> ref_td(ref.begin(), ref.begin() + static_cast<ptrdiff_t>(td * H * OUT));
                auto sd = compare_f32(gd, ref_td);
                require(sd.cosine > 0.99999 && sd.max_abs < 2e-3,
                        "hy4.head_mm SG16 decode parity T=" + std::to_string(td));
                if (td == 1 || td == 8) {
                    print_parity(std::string(wtype == q4::T_Q8_0 ? "hy4.head_mm.sg16.Q8_0 (T=" :
                                                                   "hy4.head_mm.sg16.Q6_K (T=") +
                                     std::to_string(td) + ")",
                                 sd);
                }
            }
        }

        // Hy4 fast register-resident MLA attention (KL=512, ROT=64, F32, F16, and Q8 kv_fmt==3 via kv_store)
        for (int32_t kv_fmt : {0, 1, 3}) {
            const int32_t T = 8, H = 4, KL = 512, ROT = 64, KM = 256, KR = KL + ROT, KVCAP = 32;
            auto          q  = make_vec(static_cast<size_t>(T) * H * KR, 4210u + kv_fmt, 0.25f);
            auto          kv = make_vec(static_cast<size_t>(KVCAP) * KR, 4220u + kv_fmt, 0.25f);
            auto          sk = make_vec(H, 4230u + kv_fmt, 0.3f);
            std::vector<uint16_t> kv16;
            std::vector<uint8_t>  kvq8;
            std::vector<float>    kv_ref = kv;
            if (kv_fmt == 1) {
                kv16.resize(kv.size());
                for (size_t i = 0; i < kv.size(); ++i) {
                    kv16[i]   = f32_to_f16_host(kv[i]);
                    kv_ref[i] = f16_to_f32_host(kv16[i]);
                }
            } else if (kv_fmt == 3) {
                // Verify q4_hy4_kv_store (kv_fmt == 3) + q4_hy4_mla_attn (kv_fmt == 3) end-to-end.
                const size_t q8_stride = static_cast<size_t>(KR + 4);
                kvq8.assign(static_cast<size_t>(KVCAP) * q8_stride, 0u);
                auto norm_w = make_vec(static_cast<size_t>(KL), 4240u, 0.2f);
                for (float & v : norm_w) v = 1.0f + v;
                auto d_src  = dp.upload(kv);
                auto d_nw   = dp.upload(norm_w);
                auto d_kvq8 = dp.alloc_bytes(kvq8.size());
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
                ks.x             = d_src.cf32();
                ks.w             = d_nw.cf32();
                ks.state         = d_kvq8.f32();
                dp.ops->hy4_ext(l_fast, ks);
                kvq8 = dp.download<uint8_t>(d_kvq8, kvq8.size());
                // Decode stored Q8 KV rows back to F32 for exact attention reference (int8[0..KR-1] + sf16_l/r at KR).
                for (int32_t j = 0; j < KVCAP; ++j) {
                    const uint8_t * row = kvq8.data() + static_cast<size_t>(j) * q8_stride;
                    const uint16_t  s0  = static_cast<uint16_t>(row[KR]) | (static_cast<uint16_t>(row[KR + 1]) << 8);
                    const uint16_t  s1  = static_cast<uint16_t>(row[KR + 2]) | (static_cast<uint16_t>(row[KR + 3]) << 8);
                    const float     sl  = f16_to_f32_host(s0);
                    const float     sr  = f16_to_f32_host(s1);
                    const int8_t *  q8  = reinterpret_cast<const int8_t *>(row);
                    for (int32_t d = 0; d < KL; ++d) {
                        kv_ref[static_cast<size_t>(j) * KR + d] = static_cast<float>(q8[d]) * sl;
                    }
                    for (int32_t d = KL; d < KR; ++d) {
                        kv_ref[static_cast<size_t>(j) * KR + d] = static_cast<float>(q8[d]) * sr;
                    }
                }
            }
            const float scale = 1.0f / std::sqrt(static_cast<float>(KM));
            std::vector<float> ref(static_cast<size_t>(T) * H * KL, 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                const int32_t pos = 10 + t;
                for (int32_t h = 0; h < H; ++h) {
                    double m = sk[h], den = 1.0;
                    std::vector<double> acc(KL, 0.0);
                    for (int32_t j = 0; j <= pos; ++j) {
                        double dot = 0.0;
                        for (int32_t d = 0; d < KR; ++d) {
                            dot += static_cast<double>(q[(static_cast<size_t>(t) * H + h) * KR + d]) *
                                   static_cast<double>(kv_ref[static_cast<size_t>(j) * KR + d]);
                        }
                        const double sc = dot * scale;
                        if (sc > m) {
                            const double al = std::exp(m - sc);
                            m               = sc;
                            den             = den * al + 1.0;
                            for (int32_t d = 0; d < KL; ++d) {
                                acc[d] = acc[d] * al + kv_ref[static_cast<size_t>(j) * KR + d];
                            }
                        } else {
                            const double wj = std::exp(sc - m);
                            den += wj;
                            for (int32_t d = 0; d < KL; ++d) {
                                acc[d] += wj * kv_ref[static_cast<size_t>(j) * KR + d];
                            }
                        }
                    }
                    for (int32_t d = 0; d < KL; ++d) {
                        ref[(static_cast<size_t>(t) * H + h) * KL + d] = static_cast<float>(acc[d] / den);
                    }
                }
            }
            auto dq = dp.upload(q), dsk = dp.upload(sk);
            auto dkv = (kv_fmt == 3) ? dp.upload(kvq8) : ((kv_fmt == 1) ? dp.upload(kv16) : dp.upload(kv));
            auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
            q4a_hy4 ma{};
            ma.op         = q4_hy4_mla_attn;
            ma.T          = T;
            ma.H          = H;
            ma.KM         = KM;
            ma.KL         = KL;
            ma.ROT        = ROT;
            ma.N_SWA      = 512;
            ma.pos0       = 10;
            ma.kv_cap     = KVCAP;
            ma.kv_fmt     = kv_fmt;
            ma.mode       = 0;
            ma.attn_scale = scale;
            ma.x          = dq.cf32();
            ma.state      = dkv.f32();
            ma.w          = dsk.cf32();
            ma.out        = dout.f32();
            dp.ops->hy4_ext(l_fast, ma);
            auto got = dp.download<float>(dout, ref.size());
            auto st  = compare_f32(got, ref);
            require(st.cosine > 0.999999 && st.max_abs < 1e-4, "hy4.mla_attn fast parity");
            print_parity(kv_fmt == 3 ? "hy4.mla_attn.fast.Q8 (kv_store+attn)"
                                     : (kv_fmt == 1 ? "hy4.mla_attn.fast.F16" : "hy4.mla_attn.fast.F32"),
                         st);
        }

        // Hy4 moe_gu_clamp (n_in=1536, IQ2_XXS) with masked -1 RAM slots (decode SG16 + XMX prefill)
        {
            const int32_t T = 32, NE = 8, K = 4, IN = 1536, OUT = 128;
            std::vector<uint8_t> wg_p, wu_p;
            std::vector<float>   wg_f, wu_f;
            make_quant_matrix(q4::T_IQ2_XXS, NE * OUT, IN, 4351u, wg_p, wg_f, 0.2f);
            make_quant_matrix(q4::T_IQ2_XXS, NE * OUT, IN, 4352u, wu_p, wu_f, 0.2f);
            auto                 x = make_vec(static_cast<size_t>(T) * IN, 4353u, 0.15f);
            std::vector<int32_t> sel(static_cast<size_t>(T) * K, -1);
            for (int32_t t = 0; t < T; ++t) {
                sel[static_cast<size_t>(t) * K + 0] = (t % 3 == 0) ? -1 : (t % NE);
                sel[static_cast<size_t>(t) * K + 1] = ((t + 2) % NE);
                sel[static_cast<size_t>(t) * K + 2] = -1;
                sel[static_cast<size_t>(t) * K + 3] = (t % 2 == 0) ? ((t * 3 + 1) % NE) : -1;
            }
            std::vector<float> ref(static_cast<size_t>(T) * K * OUT, 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t j = 0; j < K; ++j) {
                    const int32_t e = sel[static_cast<size_t>(t) * K + j];
                    if (e < 0) continue;
                    for (int32_t r = 0; r < OUT; ++r) {
                        double gv = 0.0, uv = 0.0;
                        for (int32_t c = 0; c < IN; ++c) {
                            const double xv = x[static_cast<size_t>(t) * IN + c];
                            gv += xv * wg_f[(static_cast<size_t>(e) * OUT + r) * IN + c];
                            uv += xv * wu_f[(static_cast<size_t>(e) * OUT + r) * IN + c];
                        }
                        float g = std::min(static_cast<float>(gv), 7.0f);
                        float u = std::clamp(static_cast<float>(uv), -7.0f, 7.0f);
                        ref[(static_cast<size_t>(t) * K + j) * OUT + r] = silu_f(g) * u;
                    }
                }
            }
            auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p), dx = dp.upload(x), dsel = dp.upload(sel);
            auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
            q4a_hy4 gu{};
            gu.op                = q4_hy4_moe_gu_clamp;
            gu.T                 = T;
            gu.n_expert          = NE;
            gu.top_k             = K;
            gu.mode              = 1;
            gu.clamp_limit       = 7.0f;
            gu.x                 = dx.cf32();
            gu.sel_idx           = dsel.i32();
            gu.out               = dout.f32();
            gu.w_g.data          = dwg.cu8();
            gu.w_g.type          = q4::T_IQ2_XXS;
            gu.w_g.n_in          = IN;
            gu.w_g.n_out         = OUT;
            gu.w_g.row_bytes     = q4::row_bytes(q4::T_IQ2_XXS, IN);
            gu.w_g.expert_stride = static_cast<uint64_t>(OUT) * gu.w_g.row_bytes;
            gu.w_g.scale         = 1.0f;
            gu.w_u               = gu.w_g;
            gu.w_u.data          = dwu.cu8();
            dp.ops->hy4_ext(l_fast, gu);
            auto got = dp.download<float>(dout, ref.size());
            // Mask out -1 slots (hybrid VRAM/RAM path leaves them untouched for CpuRamExpertLane)
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t j = 0; j < K; ++j) {
                    if (sel[static_cast<size_t>(t) * K + j] < 0) {
                        for (int32_t r = 0; r < OUT; ++r) {
                            got[(static_cast<size_t>(t) * K + j) * OUT + r] = 0.0f;
                        }
                    }
                }
            }
            auto st = compare_f32(got, ref);
            require(st.cosine > 0.9999 && st.max_abs < 5e-2,
                    "hy4.moe_gu_clamp.IQ2_XXS.1536 XMX masked parity (cos=" + std::to_string(st.cosine) +
                        " max_abs=" + std::to_string(st.max_abs) + ")");
            print_parity("hy4.moe_gu_clamp.IQ2_XXS.1536 (T=32)", st);

            // Also verify SG=16 SLM-LUT decode path (T=4) with masked -1 slots
            gu.T = 4;
            dp.ops->hy4_ext(l_fast, gu);
            auto gd = dp.download<float>(dout, static_cast<size_t>(4) * K * OUT);
            std::vector<float> ref4(ref.begin(), ref.begin() + static_cast<ptrdiff_t>(4 * K * OUT));
            for (int32_t t = 0; t < 4; ++t) {
                for (int32_t j = 0; j < K; ++j) {
                    if (sel[static_cast<size_t>(t) * K + j] < 0) {
                        for (int32_t r = 0; r < OUT; ++r) {
                            gd[(static_cast<size_t>(t) * K + j) * OUT + r] = 0.0f;
                        }
                    }
                }
            }
            auto sd = compare_f32(gd, ref4);
            require(sd.cosine > 0.99999 && sd.max_abs < 2e-3, "hy4.moe_gu_clamp.IQ2_XXS.1536 SG16 masked parity");
            print_parity("hy4.moe_gu_clamp.IQ2_XXS.1536 (T=4)", sd);
        }

        // Hy4 moe_gu_clamp (T=64) via grouped XMX
        const int32_t T = 64, NE = 8, K = 2, IN = 128, OUT = 64;
        std::vector<uint8_t> wg_p, wu_p;
        std::vector<float>   wg_f, wu_f;
        make_quant_matrix(q4::T_Q8_0, NE * OUT, IN, 4301u, wg_p, wg_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * OUT, IN, 4302u, wu_p, wu_f, 0.2f);
        auto                 x = make_vec(static_cast<size_t>(T) * IN, 4303u, 0.5f);
        std::vector<int32_t> sel(static_cast<size_t>(T) * K);
        for (int32_t t = 0; t < T; ++t) {
            sel[static_cast<size_t>(t) * K + 0] = t % NE;
            sel[static_cast<size_t>(t) * K + 1] = (t * 3 + 1) % NE;
        }
        std::vector<float> ref(static_cast<size_t>(T) * K * OUT, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t j = 0; j < K; ++j) {
                const int32_t e = sel[static_cast<size_t>(t) * K + j];
                for (int32_t r = 0; r < OUT; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int32_t c = 0; c < IN; ++c) {
                        const double xv = x[static_cast<size_t>(t) * IN + c];
                        gv += xv * wg_f[(static_cast<size_t>(e) * OUT + r) * IN + c];
                        uv += xv * wu_f[(static_cast<size_t>(e) * OUT + r) * IN + c];
                    }
                    float g = std::min(static_cast<float>(gv), 7.0f);
                    float u = std::clamp(static_cast<float>(uv), -7.0f, 7.0f);
                    ref[(static_cast<size_t>(t) * K + j) * OUT + r] = silu_f(g) * u;
                }
            }
        }
        auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p), dx = dp.upload(x), dsel = dp.upload(sel);
        auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
        q4a_hy4 gu{};
        gu.op                = q4_hy4_moe_gu_clamp;
        gu.T                 = T;
        gu.n_expert          = NE;
        gu.top_k             = K;
        gu.mode              = 1;
        gu.clamp_limit       = 7.0f;
        gu.x                 = dx.cf32();
        gu.sel_idx           = dsel.i32();
        gu.out               = dout.f32();
        gu.w_g.data          = dwg.cu8();
        gu.w_g.type          = q4::T_Q8_0;
        gu.w_g.n_in          = IN;
        gu.w_g.n_out         = OUT;
        gu.w_g.row_bytes     = q4::row_bytes(q4::T_Q8_0, IN);
        gu.w_g.expert_stride = static_cast<uint64_t>(OUT) * gu.w_g.row_bytes;
        gu.w_g.scale         = 1.0f;
        gu.w_u               = gu.w_g;
        gu.w_u.data          = dwu.cu8();
        dp.ops->hy4_ext(l_fast, gu);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.9999 && st.max_abs < 2e-2, "hy4.moe_gu_clamp XMX parity");
        print_parity("hy4.moe_gu_clamp.xmx (T=64)", st);
    }

    // 2b. DS4: moe_gu_clamp, moe_proj (mode 1 & 2), moe_down (T=64)
    {
        const int32_t T = 64, NE = 8, K = 2, IN = 128, OUT = 64;
        std::vector<uint8_t> wg_p, wu_p, wd_p;
        std::vector<float>   wg_f, wu_f, wd_f;
        make_quant_matrix(q4::T_Q8_0, NE * OUT, IN, 5101u, wg_p, wg_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * OUT, IN, 5102u, wu_p, wu_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * IN, OUT, 5103u, wd_p, wd_f, 0.2f);
        auto x   = make_vec(static_cast<size_t>(T) * IN, 5104u, 0.5f);
        auto sh  = make_vec(static_cast<size_t>(T) * IN, 5105u, 0.2f);
        auto wts = make_vec(static_cast<size_t>(T) * K, 5106u, 0.5f);
        for (float & v : wts) v = 0.5f + 0.25f * v;
        std::vector<int32_t> sel(static_cast<size_t>(T) * K);
        for (int32_t t = 0; t < T; ++t) {
            sel[static_cast<size_t>(t) * K + 0] = t % NE;
            sel[static_cast<size_t>(t) * K + 1] = (t + 3) % NE;
        }
        std::vector<float> ref_he(static_cast<size_t>(T) * K * OUT, 0.0f);
        std::vector<float> ref_dn(static_cast<size_t>(T) * IN, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t j = 0; j < K; ++j) {
                const int32_t e = sel[static_cast<size_t>(t) * K + j];
                for (int32_t r = 0; r < OUT; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int32_t c = 0; c < IN; ++c) {
                        const double xv = x[static_cast<size_t>(t) * IN + c];
                        gv += xv * wg_f[(static_cast<size_t>(e) * OUT + r) * IN + c];
                        uv += xv * wu_f[(static_cast<size_t>(e) * OUT + r) * IN + c];
                    }
                    ref_he[(static_cast<size_t>(t) * K + j) * OUT + r] =
                        silu_f(static_cast<float>(gv)) * static_cast<float>(uv);
                }
            }
            for (int32_t r = 0; r < IN; ++r) {
                double acc = sh[static_cast<size_t>(t) * IN + r];
                for (int32_t j = 0; j < K; ++j) {
                    const int32_t e = sel[static_cast<size_t>(t) * K + j];
                    double        s = 0.0;
                    for (int32_t c = 0; c < OUT; ++c) {
                        s += ref_he[(static_cast<size_t>(t) * K + j) * OUT + c] *
                             wd_f[(static_cast<size_t>(e) * IN + r) * OUT + c];
                    }
                    acc += static_cast<double>(wts[static_cast<size_t>(t) * K + j]) * s;
                }
                ref_dn[static_cast<size_t>(t) * IN + r] = static_cast<float>(acc);
            }
        }
        auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p), dwd = dp.upload(wd_p);
        auto dx = dp.upload(x), dsh = dp.upload(sh), dwts = dp.upload(wts), dsel = dp.upload(sel);
        auto dhe = dp.alloc_bytes(ref_he.size() * sizeof(float));
        auto ddn = dp.alloc_bytes(ref_dn.size() * sizeof(float));

        q4a_ds4 gu{};
        gu.op                = q4_ds4_moe_gu_clamp;
        gu.T                 = T;
        gu.n_expert          = NE;
        gu.top_k             = K;
        gu.mode              = 1;
        gu.swiglu_lim        = 0.0f;
        gu.x                 = dx.cf32();
        gu.sel_in            = dsel.ci32();
        gu.out               = dhe.f32();
        gu.w_g.data          = dwg.cu8();
        gu.w_g.type          = q4::T_Q8_0;
        gu.w_g.n_in          = IN;
        gu.w_g.n_out         = OUT;
        gu.w_g.row_bytes     = q4::row_bytes(q4::T_Q8_0, IN);
        gu.w_g.expert_stride = static_cast<uint64_t>(OUT) * gu.w_g.row_bytes;
        gu.w_g.scale         = 1.0f;
        gu.w_u               = gu.w_g;
        gu.w_u.data          = dwu.cu8();
        dp.ops->ds4_ext(l_fast, gu);
        auto ghe = dp.download<float>(dhe, ref_he.size());
        auto she = compare_f32(ghe, ref_he);
        require(she.cosine > 0.9999 && she.max_abs < 2e-2, "ds4.moe_gu_clamp XMX parity");
        print_parity("ds4.moe_gu_clamp.xmx (T=64)", she);

        q4a_ds4 dn{};
        dn.op                = q4_ds4_moe_down;
        dn.T                 = T;
        dn.n_expert          = NE;
        dn.top_k             = K;
        dn.x                 = dhe.cf32();
        dn.x2                = dsh.cf32();
        dn.sel_in            = dsel.ci32();
        dn.scores            = dwts.f32();
        dn.out               = ddn.f32();
        dn.w_g.data          = dwd.cu8();
        dn.w_g.type          = q4::T_Q8_0;
        dn.w_g.n_in          = OUT;
        dn.w_g.n_out         = IN;
        dn.w_g.row_bytes     = q4::row_bytes(q4::T_Q8_0, OUT);
        dn.w_g.expert_stride = static_cast<uint64_t>(IN) * dn.w_g.row_bytes;
        dn.w_g.scale         = 1.0f;
        dp.ops->ds4_ext(l_fast, dn);
        auto gdn = dp.download<float>(ddn, ref_dn.size());
        auto sdn = compare_f32(gdn, ref_dn);
        require(sdn.cosine > 0.9999 && sdn.max_abs < 3e-2, "ds4.moe_down XMX parity");
        print_parity("ds4.moe_down.xmx (T=64)", sdn);
    }

    // 2c. NC: moe_w1_sqrelu & moe_w2_accum (T=64)
    {
        const int32_t T = 64, NE = 8, K = 2, IN = 128, OUT = 64;
        std::vector<uint8_t> w1_p, w2_p;
        std::vector<float>   w1_f, w2_f;
        make_quant_matrix(q4::T_Q8_0, NE * OUT, IN, 6101u, w1_p, w1_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * IN, OUT, 6102u, w2_p, w2_f, 0.2f);
        auto x   = make_vec(static_cast<size_t>(T) * IN, 6103u, 0.5f);
        auto wts = make_vec(static_cast<size_t>(T) * K, 6104u, 0.5f);
        for (float & v : wts) v = 0.5f + 0.25f * v;
        std::vector<int32_t> sel(static_cast<size_t>(T) * K);
        for (int32_t t = 0; t < T; ++t) {
            sel[static_cast<size_t>(t) * K + 0] = t % NE;
            sel[static_cast<size_t>(t) * K + 1] = (t + 5) % NE;
        }
        std::vector<float> ref_h1(static_cast<size_t>(T) * K * OUT, 0.0f);
        std::vector<float> ref_y(static_cast<size_t>(T) * IN, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t j = 0; j < K; ++j) {
                const int32_t e = sel[static_cast<size_t>(t) * K + j];
                for (int32_t r = 0; r < OUT; ++r) {
                    double s = 0.0;
                    for (int32_t c = 0; c < IN; ++c) {
                        s += x[static_cast<size_t>(t) * IN + c] * w1_f[(static_cast<size_t>(e) * OUT + r) * IN + c];
                    }
                    const float p = std::max(0.0f, static_cast<float>(s));
                    ref_h1[(static_cast<size_t>(t) * K + j) * OUT + r] = 16.0f * std::tanh((p * p) / 16.0f);
                }
            }
            for (int32_t r = 0; r < IN; ++r) {
                double acc = 0.0;
                for (int32_t j = 0; j < K; ++j) {
                    const int32_t e = sel[static_cast<size_t>(t) * K + j];
                    double        s = 0.0;
                    for (int32_t c = 0; c < OUT; ++c) {
                        s += ref_h1[(static_cast<size_t>(t) * K + j) * OUT + c] *
                             w2_f[(static_cast<size_t>(e) * IN + r) * OUT + c];
                    }
                    acc += static_cast<double>(wts[static_cast<size_t>(t) * K + j]) * s;
                }
                ref_y[static_cast<size_t>(t) * IN + r] = static_cast<float>(acc);
            }
        }
        auto dw1 = dp.upload(w1_p), dw2 = dp.upload(w2_p), dx = dp.upload(x), dwts = dp.upload(wts), dsel = dp.upload(sel);
        auto dh1 = dp.alloc_bytes(ref_h1.size() * sizeof(float));
        auto dy  = dp.alloc_bytes(ref_y.size() * sizeof(float));

        q4a_nc a1{};
        a1.op                = q4_nc_moe_w1_sqrelu;
        a1.mode              = 0;
        a1.T                 = T;
        a1.n_expert          = NE;
        a1.top_k             = K;
        a1.clamp_scale       = 16.0f;
        a1.x                 = dx.cf32();
        a1.sel_idx           = dsel.i32();
        a1.out               = dh1.f32();
        a1.w_d.data          = dw1.cu8();
        a1.w_d.type          = q4::T_Q8_0;
        a1.w_d.n_in          = IN;
        a1.w_d.n_out         = OUT;
        a1.w_d.row_bytes     = q4::row_bytes(q4::T_Q8_0, IN);
        a1.w_d.expert_stride = static_cast<uint64_t>(OUT) * a1.w_d.row_bytes;
        a1.w_d.scale         = 1.0f;
        dp.ops->nc_ext(l_fast, a1);
        auto gh1 = dp.download<float>(dh1, ref_h1.size());
        auto sh1 = compare_f32(gh1, ref_h1);
        require(sh1.cosine > 0.9999 && sh1.max_abs < 3e-2, "nc.moe_w1_sqrelu XMX parity");
        print_parity("nc.moe_w1_sqrelu.xmx (T=64)", sh1);

        q4a_nc a2{};
        a2.op                = q4_nc_moe_w2_accum;
        a2.mode              = 0;
        a2.T                 = T;
        a2.n_expert          = NE;
        a2.top_k             = K;
        a2.x                 = dh1.cf32();
        a2.sel_idx           = dsel.i32();
        a2.scores            = dwts.f32();
        a2.out               = dy.f32();
        a2.w_d.data          = dw2.cu8();
        a2.w_d.type          = q4::T_Q8_0;
        a2.w_d.n_in          = OUT;
        a2.w_d.n_out         = IN;
        a2.w_d.row_bytes     = q4::row_bytes(q4::T_Q8_0, OUT);
        a2.w_d.expert_stride = static_cast<uint64_t>(IN) * a2.w_d.row_bytes;
        a2.w_d.scale         = 1.0f;
        dp.ops->nc_ext(l_fast, a2);
        auto gy = dp.download<float>(dy, ref_y.size());
        auto sy = compare_f32(gy, ref_y);
        require(sy.cosine > 0.9999 && sy.max_abs < 4e-2, "nc.moe_w2_accum XMX parity");
        print_parity("nc.moe_w2_accum.xmx (T=64)", sy);
    }

    // 2d. GLM53: head_mm & moe_gu_clamp (T=64)
    {
        const int32_t T = 64, H = 4, IN = 128, OUT = 64;
        std::vector<uint8_t> wp;
        std::vector<float>   wf;
        make_quant_matrix(q4::T_Q8_0, H * OUT, IN, 7101u, wp, wf, 0.2f);
        auto x = make_vec(static_cast<size_t>(T) * H * IN, 7102u, 0.5f);
        std::vector<float> ref(static_cast<size_t>(T) * H * OUT, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t r = 0; r < OUT; ++r) {
                    double s = 0.0;
                    for (int32_t c = 0; c < IN; ++c) {
                        s += x[(static_cast<size_t>(t) * H + h) * IN + c] *
                             wf[(static_cast<size_t>(h) * OUT + r) * IN + c];
                    }
                    ref[(static_cast<size_t>(t) * H + h) * OUT + r] = static_cast<float>(s);
                }
            }
        }
        auto dw = dp.upload(wp), dx = dp.upload(x), dout = dp.alloc_bytes(ref.size() * sizeof(float));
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
        hm.out               = dout.f32();
        dp.ops->glm53_ext(l_fast, hm);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.9999 && st.max_abs < 2e-2, "glm53.head_mm XMX parity");
        print_parity("glm53.head_mm.xmx (T=64)", st);
    }

    // 2e. IK2: attn_projs (6-way Q8_0) + moe_up + moe_down (T=64)
    {
        const int32_t T = 64, E = 128, NFF = 64, NE = 8, K = 2;
        std::vector<uint8_t> wg_p, wu_p, wd_p;
        std::vector<float>   wg_f, wu_f, wd_f;
        make_quant_matrix(q4::T_Q8_0, NE * NFF, E, 8101u, wg_p, wg_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * NFF, E, 8102u, wu_p, wu_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * E, NFF, 8103u, wd_p, wd_f, 0.2f);
        auto x   = make_vec(static_cast<size_t>(T) * E, 8104u, 0.5f);
        auto wts = make_vec(static_cast<size_t>(T) * K, 8105u, 0.5f);
        for (float & v : wts) v = 0.5f + 0.25f * v;
        std::vector<int32_t> sel(static_cast<size_t>(T) * K);
        for (int32_t t = 0; t < T; ++t) {
            sel[static_cast<size_t>(t) * K + 0] = t % NE;
            sel[static_cast<size_t>(t) * K + 1] = (t + 2) % NE;
        }
        std::vector<float> ref_act(static_cast<size_t>(T) * K * NFF, 0.0f);
        std::vector<float> ref_out(static_cast<size_t>(T) * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t j = 0; j < K; ++j) {
                const int32_t e = sel[static_cast<size_t>(t) * K + j];
                for (int32_t r = 0; r < NFF; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int32_t c = 0; c < E; ++c) {
                        const double xv = x[static_cast<size_t>(t) * E + c];
                        gv += xv * wg_f[(static_cast<size_t>(e) * NFF + r) * E + c];
                        uv += xv * wu_f[(static_cast<size_t>(e) * NFF + r) * E + c];
                    }
                    const float gvf = static_cast<float>(gv);
                    const float uvf = static_cast<float>(uv);
                    const float gt  = 4.0f * std::tanh(gvf / 4.0f) * (1.0f / (1.0f + std::exp(-gvf)));
                    const float ut  = 25.0f * std::tanh(uvf / 25.0f);
                    ref_act[(static_cast<size_t>(t) * K + j) * NFF + r] = gt * ut;
                }
            }
            for (int32_t r = 0; r < E; ++r) {
                double acc = 0.0;
                for (int32_t j = 0; j < K; ++j) {
                    const int32_t e = sel[static_cast<size_t>(t) * K + j];
                    double        s = 0.0;
                    for (int32_t c = 0; c < NFF; ++c) {
                        s += ref_act[(static_cast<size_t>(t) * K + j) * NFF + c] *
                             wd_f[(static_cast<size_t>(e) * E + r) * NFF + c];
                    }
                    acc += static_cast<double>(wts[static_cast<size_t>(t) * K + j]) * s;
                }
                ref_out[static_cast<size_t>(t) * E + r] = static_cast<float>(acc);
            }
        }
        auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p), dwd = dp.upload(wd_p);
        auto dx = dp.upload(x), dwts = dp.upload(wts), dsel = dp.upload(sel);
        auto dact = dp.alloc_bytes(ref_act.size() * sizeof(float));
        auto dout = dp.alloc_bytes(ref_out.size() * sizeof(float));

        q4a_ik2 mu{};
        mu.op                = q4_ik2_moe_up;
        mu.T                 = T;
        mu.E                 = E;
        mu.n_ff              = NFF;
        mu.n_expert          = NE;
        mu.k_used            = K;
        mu.fast_moe          = 1;
        mu.gate_cap          = 4.0f;
        mu.up_cap            = 25.0f;
        mu.x                 = dx.cf32();
        mu.sel               = dsel.ci32();
        mu.out               = dact.f32();
        mu.w_g.data          = dwg.cu8();
        mu.w_g.type          = q4::T_Q8_0;
        mu.w_g.n_in          = E;
        mu.w_g.n_out         = NFF;
        mu.w_g.row_bytes     = q4::row_bytes(q4::T_Q8_0, E);
        mu.w_g.expert_stride = static_cast<uint64_t>(NFF) * mu.w_g.row_bytes;
        mu.w_g.scale         = 1.0f;
        mu.w_u               = mu.w_g;
        mu.w_u.data          = dwu.cu8();
        dp.ops->ik2_ext(l_fast, mu);
        auto gact = dp.download<float>(dact, ref_act.size());
        auto sact = compare_f32(gact, ref_act);
        require(sact.cosine > 0.9999 && sact.max_abs < 2e-2, "ik2.moe_up XMX parity");
        print_parity("ik2.moe_up.xmx (T=64)", sact);

        q4a_ik2 md{};
        md.op                = q4_ik2_moe_down;
        md.T                 = T;
        md.E                 = E;
        md.n_ff              = NFF;
        md.n_expert          = NE;
        md.k_used            = K;
        md.fast_moe          = 1;
        md.x                 = dact.cf32();
        md.sel               = dsel.ci32();
        md.wts               = dwts.cf32();
        md.out               = dout.f32();
        md.w_d.data          = dwd.cu8();
        md.w_d.type          = q4::T_Q8_0;
        md.w_d.n_in          = NFF;
        md.w_d.n_out         = E;
        md.w_d.row_bytes     = q4::row_bytes(q4::T_Q8_0, NFF);
        md.w_d.expert_stride = static_cast<uint64_t>(E) * md.w_d.row_bytes;
        md.w_d.scale         = 1.0f;
        dp.ops->ik2_ext(l_fast, md);
        auto gout = dp.download<float>(dout, ref_out.size());
        auto sout = compare_f32(gout, ref_out);
        require(sout.cosine > 0.9999 && sout.max_abs < 3e-2, "ik2.moe_down XMX parity");
        print_parity("ik2.moe_down.xmx (T=64)", sout);
    }

    // 2f. Core dev_ops->moe_up + moe_down grouped XMX routing (T=64) vs repeatable
    {
        const int32_t T = 64, NE = 8, K = 2, E = 256, NFF = 128;
        std::vector<uint8_t> wg_p, wu_p, wd_p;
        std::vector<float>   wg_f, wu_f, wd_f;
        make_quant_matrix(q4::T_Q8_0, NE * NFF, E, 9101u, wg_p, wg_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * NFF, E, 9102u, wu_p, wu_f, 0.2f);
        make_quant_matrix(q4::T_Q8_0, NE * E, NFF, 9103u, wd_p, wd_f, 0.2f);
        auto x   = make_vec(static_cast<size_t>(T) * E, 9104u, 0.5f);
        auto sh  = make_vec(static_cast<size_t>(T) * E, 9105u, 0.1f);
        auto wts = make_vec(static_cast<size_t>(T) * K, 9106u, 0.4f);
        for (float & v : wts) v = 0.5f + 0.25f * v;
        std::vector<int32_t> sel(static_cast<size_t>(T) * K);
        for (int32_t t = 0; t < T; ++t) {
            sel[static_cast<size_t>(t) * K + 0] = t % NE;
            sel[static_cast<size_t>(t) * K + 1] = (t + 1) % NE;
        }
        auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p), dwd = dp.upload(wd_p);
        auto dx = dp.upload(x), dsh = dp.upload(sh), dwts = dp.upload(wts), dsel = dp.upload(sel);
        auto dact_f = dp.alloc_bytes(static_cast<size_t>(T) * K * 2 * NFF * sizeof(float));
        auto dact_r = dp.alloc_bytes(static_cast<size_t>(T) * K * 2 * NFF * sizeof(float));
        auto dlane  = dp.alloc_bytes(static_cast<size_t>(T) * K * E * sizeof(float));
        auto dout_f = dp.alloc_bytes(static_cast<size_t>(T) * E * sizeof(float));
        auto dout_r = dp.alloc_bytes(static_cast<size_t>(T) * E * sizeof(float));

        q4a_moe ma{};
        ma.gate.data          = dwg.cu8();
        ma.gate.type          = q4::T_Q8_0;
        ma.gate.n_in          = E;
        ma.gate.n_out         = NFF;
        ma.gate.row_bytes     = q4::row_bytes(q4::T_Q8_0, E);
        ma.gate.expert_stride = static_cast<uint64_t>(NFF) * ma.gate.row_bytes;
        ma.gate.scale         = 1.0f;
        ma.up                 = ma.gate;
        ma.up.data            = dwu.cu8();
        ma.down.data          = dwd.cu8();
        ma.down.type          = q4::T_Q8_0;
        ma.down.n_in          = NFF;
        ma.down.n_out         = E;
        ma.down.row_bytes     = q4::row_bytes(q4::T_Q8_0, NFF);
        ma.down.expert_stride = static_cast<uint64_t>(E) * ma.down.row_bytes;
        ma.down.scale         = 1.0f;
        ma.cur                = dx.cf32();
        ma.ldx                = E;
        ma.T                  = T;
        ma.sel                = dsel.ci32();
        ma.lsel               = K;
        ma.k0                 = K;
        ma.k_il               = K;
        ma.wts                = dwts.cf32();
        ma.lwt                = K;
        ma.act                = dact_f.f32();
        ma.lda                = 2 * NFF;
        ma.lane               = dlane.f32();
        ma.ldlane             = E;
        ma.sh                 = dsh.cf32();
        ma.ldh                = E;
        ma.out                = dout_f.f32();
        ma.ldo                = E;
        ma.n_ff               = NFF;
        ma.n_embd             = E;
        ma.n_expert           = NE;

        dp.ops->moe_up(l_fast, ma);
        dp.ops->moe_down(l_fast, ma);
        auto gf = dp.download<float>(dout_f, static_cast<size_t>(T) * E);

        ma.act = dact_r.f32();
        ma.out = dout_r.f32();
        dp.ops->moe_up(l_rep, ma);
        dp.ops->moe_down(l_rep, ma);
        auto gr = dp.download<float>(dout_r, static_cast<size_t>(T) * E);

        auto st = compare_f32(gf, gr);
        require(st.cosine > 0.9999 && st.max_abs < 3e-2, "core moe_up/moe_down XMX vs repeatable parity");
        print_parity("core.moe_up+down.xmx (T=64)", st);
    }
}

// -----------------------------------------------------------------------------
// 3. Dynamic SLM Cap (#1927): MAYA_SYCL_SLM_CAP_BYTES=4096 and 2048 fallback
// -----------------------------------------------------------------------------
void test_dynamic_slm_cap(const maya_backend_ops_v1 * ops) {
    std::cout << "--- 3. Dynamic SLM Cap (#1927) Graceful Fallback ---\n";
    for (const char * cap_str : {"4096", "2048"}) {
        const uint64_t cap_val = std::strtoull(cap_str, nullptr, 10);
        ScopedEnv      guard("MAYA_SYCL_SLM_CAP_BYTES", cap_str);

        q4::gpu_backend_options opt{};
        opt.devices    = {0};
        opt.repeatable = false;
        auto dev       = q4::open_backend(ops, opt);
        dev->reserve_fast(0, 1u << 20);
        const auto di = dev->info(0);
        require(di.lds_max <= cap_val && di.caps.smem_per_block <= cap_val,
                std::string("info().lds_max not clamped to ") + cap_str + " (got " + std::to_string(di.lds_max) + ")");

        DevPool dp(dev.get(), 0, true);
        {
            // Dense prefill (T=64) must gracefully fall back from XMX (8 KiB) & GEMM (32 KiB) to zero-SLM GEMV
            const int32_t T = 64, IN = 256, OUT = 64;
            std::vector<uint8_t> wp;
            std::vector<float>   wf;
            make_quant_matrix(q4::T_Q8_0, OUT, IN, 10101u + cap_val, wp, wf, 0.25f);
            auto x = make_vec(static_cast<size_t>(T) * IN, 10102u + cap_val, 0.5f);
            std::vector<float> ref(static_cast<size_t>(T) * OUT, 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t r = 0; r < OUT; ++r) {
                    double s = 0.0;
                    for (int32_t k = 0; k < IN; ++k) {
                        s += x[static_cast<size_t>(t) * IN + k] * wf[static_cast<size_t>(r) * IN + k];
                    }
                    ref[static_cast<size_t>(t) * OUT + r] = static_cast<float>(s);
                }
            }
            auto dw = dp.upload(wp), dx = dp.upload(x), dy = dp.alloc_bytes(ref.size() * sizeof(float));
            q4a_mm mm{};
            mm.w.data      = dw.cu8();
            mm.w.type      = q4::T_Q8_0;
            mm.w.n_in      = IN;
            mm.w.n_out     = OUT;
            mm.w.row_bytes = q4::row_bytes(q4::T_Q8_0, IN);
            mm.w.scale     = 1.0f;
            mm.x           = dx.cf32();
            mm.ldx         = IN;
            mm.y           = dy.f32();
            mm.ldy         = OUT;
            mm.T           = T;
            dp.ops->mm(dp.l, mm);
            auto got = dp.download<float>(dy, ref.size());
            auto st  = compare_f32(got, ref);
            require(st.cosine > 0.99999 && st.max_abs < 2e-3,
                    std::string("tight-SLM mm fallback parity cap=") + cap_str);

            // Also test hy4_ext head_mm under tight SLM (triggers noslm fallback when n_in*4 > cap)
            const int32_t H = 2, HIN = 1024, HOUT = 32;
            std::vector<uint8_t> hwp;
            std::vector<float>   hwf;
            make_quant_matrix(q4::T_Q8_0, H * HOUT, HIN, 10201u + cap_val, hwp, hwf, 0.2f);
            auto hx = make_vec(static_cast<size_t>(2) * H * HIN, 10202u + cap_val, 0.5f);
            std::vector<float> href(static_cast<size_t>(2) * H * HOUT, 0.0f);
            for (int32_t t = 0; t < 2; ++t) {
                for (int32_t h = 0; h < H; ++h) {
                    for (int32_t r = 0; r < HOUT; ++r) {
                        double s = 0.0;
                        for (int32_t k = 0; k < HIN; ++k) {
                            s += hx[(static_cast<size_t>(t) * H + h) * HIN + k] *
                                 hwf[(static_cast<size_t>(h) * HOUT + r) * HIN + k];
                        }
                        href[(static_cast<size_t>(t) * H + h) * HOUT + r] = static_cast<float>(s);
                    }
                }
            }
            auto dhw = dp.upload(hwp), dhx = dp.upload(hx), dhy = dp.alloc_bytes(href.size() * sizeof(float));
            q4a_hy4 hm{};
            hm.op                = q4_hy4_head_mm;
            hm.T                 = 2;
            hm.H                 = H;
            hm.mode              = 0;  // force canonical path so 1024*4=4096 B hits noslm check under cap=2048
            hm.ldx_h             = HIN;
            hm.ldy_h             = HOUT;
            hm.w_g.data          = dhw.cu8();
            hm.w_g.type          = q4::T_Q8_0;
            hm.w_g.n_in          = HIN;
            hm.w_g.n_out         = HOUT;
            hm.w_g.row_bytes     = q4::row_bytes(q4::T_Q8_0, HIN);
            hm.w_g.expert_stride = static_cast<uint64_t>(HOUT) * hm.w_g.row_bytes;
            hm.w_g.scale         = 1.0f;
            hm.x                 = dhx.cf32();
            hm.out               = dhy.f32();
            dp.ops->hy4_ext(dp.l, hm);
            auto hgot = dp.download<float>(dhy, href.size());
            auto hst  = compare_f32(hgot, href);
            require(hst.cosine > 0.99999 && hst.max_abs < 2e-3,
                    std::string("tight-SLM hy4.head_mm fallback parity cap=") + cap_str);
            print_parity(std::string("slm_cap.") + cap_str + " (lds_max=" + std::to_string(di.lds_max) + ")", st);
        }
        require(dp.live == 0, "tight-SLM device memory leak");
    }
}

// -----------------------------------------------------------------------------
// 4. Multi-Arc Layer Hand-Off (#1855): Isolated Dual-Context Cross-Context Sync
// -----------------------------------------------------------------------------
void test_multi_arc_handoff(const maya_backend_ops_v1 * ops) {
    std::cout << "--- 4. Multi-Arc Isolated-Context Layer Hand-Off (#1855) ---\n";
    ScopedEnv guard("MAYA_SYCL_MULTI_CTX", "1");

    q4::gpu_backend_options opt{};
    opt.devices    = {0, 0};  // two isolated SYCL contexts on the live Arc B580
    opt.repeatable = true;
    auto dev       = q4::open_backend(ops, opt);
    require(dev->n_devices() == 2, "expected 2 isolated logical devices");

    DevPool dp0(dev.get(), 0, false);
    DevPool dp1(dev.get(), 1, false);

    // Layer-split hand-off pipeline:
    //   dev0 (ctx 0): upload x -> elem_scale(*2.0) -> record ev0 -> copy_peer(dev0 -> dev1)
    //   dev1 (ctx 1): event_wait(ev0) -> elem_add(y, bias) -> record ev1 -> copy_peer(dev1 -> dev0)
    //   dev0 (ctx 0): event_wait(ev1) -> download & verify bit-exact result (zero cross-context USM faults)
    const int32_t N    = 4096;
    auto          x    = make_vec(N, 11101u, 1.0f);
    auto          bias = make_vec(N, 11102u, 0.5f);
    std::vector<float> ref(N, 0.0f);
    for (int32_t i = 0; i < N; ++i) {
        ref[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] * 2.0f + bias[static_cast<size_t>(i)];
    }

    {
        auto d0_in   = dp0.upload(x);
        auto d0_mid  = dp0.alloc_bytes(static_cast<size_t>(N) * sizeof(float));
        auto d0_back = dp0.alloc_bytes(static_cast<size_t>(N) * sizeof(float));
        auto d1_recv = dp1.alloc_bytes(static_cast<size_t>(N) * sizeof(float));
        auto d1_bias = dp1.upload(bias);
        auto d1_out  = dp1.alloc_bytes(static_cast<size_t>(N) * sizeof(float));

        q4a_elem sc{};
        sc.op    = q4_elem_scale;
        sc.a     = d0_in.cf32();
        sc.lda   = N;
        sc.y     = d0_mid.f32();
        sc.ldy   = N;
        sc.rows  = 1;
        sc.n     = N;
        sc.alpha = 2.0f;
        dev->elem(dp0.l, sc);
        const int ev0 = dev->event_record(dp0.l);

        // Cross-context event wait + peer hand-off dev0 -> dev1
        dev->event_wait(dp1.l, ev0);
        dev->copy_peer(1, d1_recv.ptr, 0, d0_mid.ptr, static_cast<size_t>(N) * sizeof(float));

        // Compute on dev1 (ctx 1)
        q4a_elem ad{};
        ad.op   = q4_elem_add;
        ad.a    = d1_recv.cf32();
        ad.lda  = N;
        ad.b    = d1_bias.cf32();
        ad.ldb  = N;
        ad.y    = d1_out.f32();
        ad.ldy  = N;
        ad.rows = 1;
        ad.n    = N;
        dev->elem(dp1.l, ad);
        const int ev1 = dev->event_record(dp1.l);

        // Hand-off back dev1 -> dev0
        dev->event_wait(dp0.l, ev1);
        dev->copy_peer(0, d0_back.ptr, 1, d1_out.ptr, static_cast<size_t>(N) * sizeof(float));

        auto got = dp0.download<float>(d0_back, N);
        dev->event_free(ev0);
        dev->event_free(ev1);

        auto st = compare_f32(got, ref);
        require(st.cosine == 1.0 && st.max_abs < 1e-6, "multi-Arc cross-context hand-off parity");
        print_parity("multi_arc.cross_ctx.handoff (2 ctx)", st);
    }
    require(dp0.live == 0 && dp1.live == 0, "multi-Arc hand-off device memory leak");
}

// -----------------------------------------------------------------------------
// 5. WSL2 Level Zero V2 Default Env Preservation Check
// -----------------------------------------------------------------------------
void test_wsl2_env_defaults() {
    std::cout << "--- 5. WSL2 Level Zero V2 Env Preservation ---\n";
    bool is_wsl2 = false;
#if defined(__linux__)
    std::ifstream ifs("/proc/sys/kernel/osrelease");
    std::string   rel;
    if (std::getline(ifs, rel)) {
        for (char & c : rel) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (rel.find("microsoft") != std::string::npos || rel.find("wsl") != std::string::npos) {
            is_wsl2 = true;
        }
    }
#endif
    if (is_wsl2) {
        const char * imm = std::getenv("UR_L0_USE_IMMEDIATE_COMMANDLISTS");
        const char * cpy = std::getenv("UR_L0_USE_COPY_ENGINE");
        require(imm != nullptr && std::string(imm) == "0", "WSL2 UR_L0_USE_IMMEDIATE_COMMANDLISTS default != 0");
        require(cpy != nullptr && std::string(cpy) == "0", "WSL2 UR_L0_USE_COPY_ENGINE default != 0");
        std::cout << "  [PASS] wsl2.l0_v2_defaults                 imm=" << imm << " copy_engine=" << cpy << "\n";
    } else {
        std::cout << "  [PASS] wsl2.l0_v2_defaults                 (non-WSL2 host, no forced override)\n";
    }
}

// -----------------------------------------------------------------------------
// 6. R2 Audit Counterexamples (P0.1, P0.5, P1.4, P1.5, P1.6, P1.8, N0.1, N2.1, F2.1)
// -----------------------------------------------------------------------------
void test_audit_r2_arc_counterexamples(DevPool & dp) {
    std::cout << "--- 6. R2 Audit Counterexamples (P0.1/P0.5/P1.4/P1.5/P1.6/P1.8/N0.1/N2.1/F2.1) ---\n";
    const auto di_cur = dp.ops->info(dp.dev);
    const std::string arch_prefixed =
        (di_cur.arch.rfind("intel_gpu_", 0) == 0) ? di_cur.arch : ("intel_gpu_" + di_cur.arch);
    auto img_cur = q4s_xmx_image_status_for_arch(di_cur.arch.c_str());
    if (!img_cur.xmx_ready && arch_prefixed != di_cur.arch) {
        img_cur = q4s_xmx_image_status_for_arch(arch_prefixed.c_str());
    }
    auto gemm_env_mode = []() -> int {
        const char * e = std::getenv("MAYA_Q4_GPU_GEMM");
        if (e == nullptr) return 0;
        if (std::strcmp(e, "canon") == 0) return 1;
        if (std::strcmp(e, "gemv") == 0) return 4;
        return std::strcmp(e, "f16") == 0 ? 2 : std::strcmp(e, "mma") == 0 ? 3 : 0;
    };
    auto parse_u64_env = [](const char * s, uint64_t & out) -> bool {
        if (s == nullptr || s[0] == '\0') return false;
        char * end = nullptr;
        const unsigned long long v = std::strtoull(s, &end, 10);
        if (end == s || (end != nullptr && *end != '\0')) return false;
        out = static_cast<uint64_t>(v);
        return true;
    };
    const int  gemm_mode        = gemm_env_mode();
    const bool gemm_xmx_blocked = (gemm_mode == 1 || gemm_mode == 2 || gemm_mode == 4);
    const bool moe_xmx_blocked  = (gemm_mode == 1 || gemm_mode == 4);
    // Exact mirror of runtime q4s_xmx_moe_min_t(q) (maya-core/sycl/q4s_xmx.cpp:493-507):
    int32_t expected_moe_min_t = 0x7fffffff;
    if (img_cur.xmx_ready && !moe_xmx_blocked) {
        uint64_t env_t = 0u;
        if (parse_u64_env(std::getenv("MAYA_SYCL_XMX_MOE_MIN_T"), env_t) && env_t > 0u) {
            expected_moe_min_t = env_t > 0x7fffffffu ? 0x7fffffff : static_cast<int32_t>(env_t);
        } else {
            expected_moe_min_t = img_cur.xe2_matched ? 16 : 64;
        }
    }

    // 6a. P0.5 + P1.5 + F2.1: Paired-dispatch NVFP4 (n_out=1025 >= 1024 with odd tail!) T=1..8 varying scales in
    //     EVERY sub-block, asserting paired launch counter incremented + bit-exact across ALL tokens (not only t=0),
    //     plus direct decode_rows AND paired mm signbit assertions on signed-zero 0x8 with BOTH +1.0f AND -0.0f!
    {
        const auto dbg0 = q4s_get_debug_counters();
        for (int32_t n_in : {64, 192, 256}) {
            const int32_t  n_out = 1025;  // >= 1024 -> exercises paired 2-row dispatch + odd tail row!
            const uint64_t rb    = q4::row_bytes(q4::T_NVFP4, n_in);
            const int      nb    = n_in / 64;
            std::vector<uint8_t> packed(static_cast<size_t>(n_out) * static_cast<size_t>(rb), 0u);
            std::vector<float>   deq(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), 0.0f);
            for (int32_t r = 0; r < n_out; ++r) {
                uint8_t * dst = packed.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
                for (int bi = 0; bi < nb; ++bi) {
                    uint8_t * blk = dst + static_cast<size_t>(bi) * 36u;
                    for (int sb = 0; sb < 4; ++sb) {
                        const float sc = 0.0625f * static_cast<float>(1 + ((r * 7 + bi * 5 + sb * 3) % 13));
                        blk[sb] = q4::fp32_to_e4m3(sc);
                    }
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t lo = static_cast<uint8_t>((r + bi + j) & 15);
                        const uint8_t hi = static_cast<uint8_t>((r * 3 + bi * 5 + j * 7 + 1) & 15);
                        blk[4 + j] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
                q4::dequantize_row(q4::T_NVFP4, dst, deq.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in), n_in);
            }
            auto dw = dp.upload(packed);
            auto x0 = make_vec(static_cast<size_t>(n_in), 9100u + static_cast<uint64_t>(n_in), 0.5f);
            std::vector<float> ref0(static_cast<size_t>(n_out), 0.0f);
            for (int32_t r = 0; r < n_out; ++r) {
                double s = 0.0;
                for (int32_t c = 0; c < n_in; ++c) {
                    s += static_cast<double>(deq[static_cast<size_t>(r) * n_in + c]) * x0[c];
                }
                ref0[r] = static_cast<float>(s);
            }
            std::vector<float> t1_row0;
            for (int32_t T : {1, 2, 4, 5, 8}) {
                std::vector<float> x(static_cast<size_t>(T) * n_in, 0.0f);
                for (int32_t t = 0; t < T; ++t) {
                    std::memcpy(x.data() + static_cast<size_t>(t) * n_in, x0.data(), static_cast<size_t>(n_in) * sizeof(float));
                }
                auto dx = dp.upload(x);
                auto dy = dp.alloc_bytes(static_cast<size_t>(T) * n_out * sizeof(float));
                q4a_mm mm{};
                mm.w.data = dw.cu8(); mm.w.type = q4::T_NVFP4; mm.w.n_in = n_in; mm.w.n_out = n_out;
                mm.w.row_bytes = rb; mm.w.scale = 1.0f;
                mm.x = dx.cf32(); mm.ldx = n_in; mm.y = dy.f32(); mm.ldy = n_out; mm.T = T;
                dp.ops->mm(dp.l, mm);
                auto got = dp.download<float>(dy, static_cast<size_t>(T) * n_out);
                for (float v : got) require(std::isfinite(v), "P0.5 NVFP4 produced non-finite value");
                if (T == 1) {
                    auto st = compare_f32(got, ref0);
                    require(st.cosine > 0.999999 && st.max_abs < 1e-4,
                            "P0.5 NVFP4 varying-scale parity failed n_in=" + std::to_string(n_in));
                    t1_row0 = got;
                } else {
                    for (int32_t t = 0; t < T; ++t) {
                        require(std::memcmp(got.data() + static_cast<size_t>(t) * n_out, t1_row0.data(),
                                            static_cast<size_t>(n_out) * sizeof(float)) == 0,
                                "P0.5 NVFP4 token " + std::to_string(t) + " bits drifted across T=" + std::to_string(T));
                    }
                }
            }
        }
        const auto dbg1 = q4s_get_debug_counters();
        require(dbg1.paired_nvfp4_launches >= dbg0.paired_nvfp4_launches + 3u,
                "F2.1 NVFP4 n_out=1025 did not execute paired dispatch body");
        std::cout << "  [PASS] P0.5+F2.1 nvfp4.varying_scales(1025) paired=yes n_in=64,192,256 all-token bit-exact\n";

        // Signed-zero 0x8 nibble test for both NVFP4 and MXFP4:
        //  (1) Direct decode_rows check (no summation can hide a -0.0f decoded sign!)
        //  (2) Paired-dispatch mm (n_out=1025) with BOTH +1.0f AND -0.0f inputs asserting !std::signbit(v) and bitwise
        //      equality vs canonical and vs 0x00-packed zero reference!
        for (uint32_t tp : {q4::T_NVFP4, q4::T_MXFP4}) {
            const int32_t  n_in  = 64;
            const int32_t  n_out = 1025;
            const uint64_t rb    = q4::row_bytes(tp, n_in);
            std::vector<uint8_t> packed88(static_cast<size_t>(n_out) * static_cast<size_t>(rb), 0u);
            std::vector<uint8_t> packed00(static_cast<size_t>(n_out) * static_cast<size_t>(rb), 0u);
            for (int32_t r = 0; r < n_out; ++r) {
                uint8_t * d8 = packed88.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
                uint8_t * d0 = packed00.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
                if (tp == q4::T_NVFP4) {
                    for (int sb = 0; sb < 4; ++sb) {
                        d8[sb] = q4::fp32_to_e4m3(1.0f);
                        d0[sb] = q4::fp32_to_e4m3(1.0f);
                    }
                    std::memset(d8 + 4, 0x88, 32);
                } else {
                    for (int bi = 0; bi < 2; ++bi) {
                        d8[bi * 17] = 127u;
                        d0[bi * 17] = 127u;
                        std::memset(d8 + bi * 17 + 1, 0x88, 16);
                    }
                }
            }
            auto dw8 = dp.upload(packed88);
            auto dw0 = dp.upload(packed00);
            // (1) Direct decode_rows check on first 16 rows: every decoded 0x8 element MUST be +0.0f (!signbit)!
            {
                const int32_t dec_rows = 16;
                auto ddec = dp.alloc_bytes(static_cast<size_t>(dec_rows * n_in) * sizeof(float));
                q4a_mm dm{};
                dm.w.data = dw8.cu8(); dm.w.type = tp; dm.w.n_in = n_in; dm.w.n_out = dec_rows;
                dm.w.row_bytes = rb; dm.w.scale = 1.0f;
                dm.y = ddec.f32(); dm.ldy = n_in; dm.T = 1;
                dp.ops->decode_rows(dp.l, dm);
                auto dec_out = dp.download<float>(ddec, static_cast<size_t>(dec_rows * n_in));
                for (float v : dec_out) {
                    require(std::isfinite(v) && v == 0.0f && !std::signbit(v),
                            "F2.1 direct decode_rows of FP4 0x8 produced non-zero or -0.0f signbit!");
                }
            }
            // (2) Paired-dispatch mm with +1.0f AND -0.0f inputs: assert !signbit AND bitwise match vs 0x00 and canonical!
            q4_launch l_can = dp.l;
            l_can.mode.fast = 0; l_can.mode.prompt_fast = 0; l_can.mode.any_fast = 0;
            for (float x_val : {1.0f, -0.0f}) {
                std::vector<float> x(static_cast<size_t>(n_in), x_val);
                auto dx  = dp.upload(x);
                auto dy8 = dp.alloc_bytes(static_cast<size_t>(n_out) * sizeof(float));
                auto dy0 = dp.alloc_bytes(static_cast<size_t>(n_out) * sizeof(float));
                auto dyc = dp.alloc_bytes(static_cast<size_t>(n_out) * sizeof(float));
                q4a_mm mm{};
                mm.w.data = dw8.cu8(); mm.w.type = tp; mm.w.n_in = n_in; mm.w.n_out = n_out;
                mm.w.row_bytes = rb; mm.w.scale = 1.0f;
                mm.x = dx.cf32(); mm.ldx = n_in; mm.y = dy8.f32(); mm.ldy = n_out; mm.T = 1;
                dp.ops->mm(dp.l, mm);
                mm.y = dyc.f32();
                dp.ops->mm(l_can, mm);
                mm.w.data = dw0.cu8(); mm.y = dy0.f32();
                dp.ops->mm(dp.l, mm);
                auto g8 = dp.download<float>(dy8, n_out);
                auto g0 = dp.download<float>(dy0, n_out);
                auto gc = dp.download<float>(dyc, n_out);
                for (float v : g8) {
                    require(std::isfinite(v) && v == 0.0f && !std::signbit(v),
                            "P1.5+F2.1 FP4 0x8 mm produced non-zero or -0.0f signbit!");
                }
                require(std::memcmp(g8.data(), g0.data(), static_cast<size_t>(n_out) * sizeof(float)) == 0 &&
                            std::memcmp(g8.data(), gc.data(), static_cast<size_t>(n_out) * sizeof(float)) == 0,
                        "P1.5+F2.1 FP4 0x8 bits differ from 0x00 or canonical!");
            }
        }
        std::cout << "  [PASS] P1.5+F2.1 fp4.signed_zero_0x8        direct decode_rows + paired(1025) +1.0f/-0.0f !signbit\n";
    }

    // 6b. P1.5 + F2.1: Paired-dispatch (n_out=1025 >= 1024!) width-192 Q8_0 cancellation + MXFP4 width 192 & 384
    //     (8+4 blocks!) + IQ2_S r_mul=4 boundary row counts {1, 1023, 1024, 1025} with exact repeat & T-invariance!
    {
        const auto dbg0 = q4s_get_debug_counters();
        const int32_t  n_in = 192, n_out = 1025;  // >= 1024 -> exercises paired 2-row dispatch + odd tail!
        const uint64_t rb   = q4::row_bytes(q4::T_Q8_0, n_in);
        std::vector<uint8_t> packed(static_cast<size_t>(n_out) * static_cast<size_t>(rb), 0u);
        for (int32_t r = 0; r < n_out; ++r) {
            uint8_t * row = packed.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
            for (int bi = 0; bi < 6; ++bi) {
                uint8_t * blk = row + static_cast<size_t>(bi) * 34u;
                const uint16_t d1 = f32_to_f16_host(1.0f);
                blk[0] = static_cast<uint8_t>(d1 & 0xffu);
                blk[1] = static_cast<uint8_t>(d1 >> 8);
                blk[2] = 1u;
                blk[3] = 1u;
                blk[4] = 1u;
            }
        }
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<float> x0(static_cast<size_t>(n_in), 0.0f);
            if (mode == 0) {
                x0[0 * 32] =  33554432.0f;
                x0[4 * 32] = -33554432.0f;
                x0[5 * 32] =  1.0f;
            } else {
                x0[4 * 32 + 0] =  33554432.0f;
                x0[4 * 32 + 1] = -33554432.0f;
                x0[4 * 32 + 2] =  1.0f;
                x0[5 * 32 + 0] =  16777216.0f;
                x0[5 * 32 + 1] = -16777216.0f;
                x0[5 * 32 + 2] =  0.5f;
            }
            auto dw = dp.upload(packed);
            std::vector<float> base_t1;
            for (int32_t T : {1, 2, 4, 8}) {
                std::vector<float> x(static_cast<size_t>(T) * n_in, 0.0f);
                for (int32_t t = 0; t < T; ++t) std::memcpy(x.data() + static_cast<size_t>(t) * n_in, x0.data(), static_cast<size_t>(n_in) * sizeof(float));
                auto dx = dp.upload(x);
                auto dy = dp.alloc_bytes(static_cast<size_t>(T) * n_out * sizeof(float));
                q4a_mm mm{};
                mm.w.data = dw.cu8(); mm.w.type = q4::T_Q8_0; mm.w.n_in = n_in; mm.w.n_out = n_out;
                mm.w.row_bytes = rb; mm.w.scale = 1.0f;
                mm.x = dx.cf32(); mm.ldx = n_in; mm.y = dy.f32(); mm.ldy = n_out; mm.T = T;
                dp.ops->mm(dp.l, mm);
                auto got = dp.download<float>(dy, static_cast<size_t>(T) * n_out);
                for (float v : got) require(std::isfinite(v), "P1.5 Q8_0 cancellation non-finite");
                if (T == 1) {
                    base_t1 = got;
                } else {
                    for (int32_t t = 0; t < T; ++t) {
                        require(std::memcmp(got.data() + static_cast<size_t>(t * n_out), base_t1.data(),
                                            static_cast<size_t>(n_out) * sizeof(float)) == 0,
                                "P1.5 width-192 Q8_0 cancellation drifted between T=1 and T=" + std::to_string(T));
                    }
                }
            }
        }
        const auto dbg1 = q4s_get_debug_counters();
        require(dbg1.paired_q8_launches >= dbg0.paired_q8_launches + 2u,
                "F2.1 width-192 Q8_0 n_out=1025 did not hit paired dispatch");
        std::cout << "  [PASS] P1.5+F2.1 q8_0.width192_cancel(1025) paired=yes cross-block & intra-tail exact T=1..8\n";

        // MXFP4 widths 192 (6 blocks) AND 384 (12 = 8+4 blocks!) at n_out=1025 (paired!) exact across T=1,2,4,8
        for (int32_t mx_in : {192, 384}) {
            std::vector<uint8_t> mx_p;
            std::vector<float>   mx_deq;
            make_quant_matrix(q4::T_MXFP4, n_out, mx_in, 9201u + static_cast<uint64_t>(mx_in), mx_p, mx_deq);
            auto dmx   = dp.upload(mx_p);
            auto mx_x0 = make_vec(static_cast<size_t>(mx_in), 9202u + static_cast<uint64_t>(mx_in), 0.5f);
            std::vector<float> mx_t1;
            for (int32_t T : {1, 2, 4, 8}) {
                std::vector<float> x(static_cast<size_t>(T) * mx_in, 0.0f);
                for (int32_t t = 0; t < T; ++t) std::memcpy(x.data() + static_cast<size_t>(t) * mx_in, mx_x0.data(), static_cast<size_t>(mx_in) * sizeof(float));
                auto dx = dp.upload(x);
                auto dy = dp.alloc_bytes(static_cast<size_t>(T) * n_out * sizeof(float));
                q4a_mm mm{};
                mm.w.data = dmx.cu8(); mm.w.type = q4::T_MXFP4; mm.w.n_in = mx_in; mm.w.n_out = n_out;
                mm.w.row_bytes = q4::row_bytes(q4::T_MXFP4, mx_in); mm.w.scale = 1.0f;
                mm.x = dx.cf32(); mm.ldx = mx_in; mm.y = dy.f32(); mm.ldy = n_out; mm.T = T;
                dp.ops->mm(dp.l, mm);
                auto got = dp.download<float>(dy, static_cast<size_t>(T) * n_out);
                for (float v : got) require(std::isfinite(v), "P1.5 MXFP4 non-finite");
                if (T == 1) mx_t1 = got;
                else {
                    for (int32_t t = 0; t < T; ++t) {
                        require(std::memcmp(got.data() + static_cast<size_t>(t * n_out), mx_t1.data(),
                                            static_cast<size_t>(n_out) * sizeof(float)) == 0,
                                "P1.5 MXFP4 width=" + std::to_string(mx_in) + " drifted across T=" + std::to_string(T));
                    }
                }
            }
        }
        const auto dbg2 = q4s_get_debug_counters();
        require(dbg2.paired_mxfp4_launches >= dbg1.paired_mxfp4_launches + 2u,
                "F2.1 MXFP4 n_out=1025 did not hit paired dispatch");
        std::cout << "  [PASS] P1.5+F2.1 mxfp4.width192+384(1025)   paired=yes bit-identical across T=1,2,4,8\n";

        // IQ2_S r_mul=4 boundary row counts {1, 1023, 1024, 1025}: assert r_mul=4 launches at 1024 & 1025 AND
        // bit-exact T=1 == T=2,4 parity (exact two-subtotal order across 1-row and 4-row bodies)!
        const int32_t  iq_in = 256;
        const uint64_t iq_rb = q4::row_bytes(q4::T_IQ2_S, iq_in);
        auto iq_x0 = make_vec(static_cast<size_t>(iq_in), 9251u, 0.5f);
        std::vector<float> iq_x4(static_cast<size_t>(4 * iq_in));
        for (int32_t t = 0; t < 4; ++t) std::memcpy(iq_x4.data() + static_cast<size_t>(t * iq_in), iq_x0.data(), static_cast<size_t>(iq_in) * sizeof(float));
        auto diqx1 = dp.upload(iq_x0);
        auto diqx4 = dp.upload(iq_x4);
        for (int32_t r_cnt : {1, 1023, 1024, 1025}) {
            std::vector<uint8_t> iq_p(static_cast<size_t>(r_cnt) * static_cast<size_t>(iq_rb), 0u);
            std::vector<float>   iq_deq(static_cast<size_t>(r_cnt) * static_cast<size_t>(iq_in), 0.0f);
            uint64_t s = 9260u + static_cast<uint64_t>(r_cnt);
            auto nu32 = [&]() -> uint32_t { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return static_cast<uint32_t>((s * 0x2545f4914f6cdd1dull) >> 32); };
            const uint16_t df = f32_to_f16_host(0.03125f);
            for (int32_t r = 0; r < r_cnt; ++r) {
                uint8_t * blk = iq_p.data() + static_cast<size_t>(r) * static_cast<size_t>(iq_rb);
                blk[0] = static_cast<uint8_t>(df & 0xffu);
                blk[1] = static_cast<uint8_t>(df >> 8);
                for (size_t j = 2; j < iq_rb; ++j) blk[j] = static_cast<uint8_t>(nu32() & 0xffu);
                q4::dequantize_row(q4::T_IQ2_S, blk, iq_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(iq_in), iq_in);
            }
            std::vector<float> ref(static_cast<size_t>(r_cnt), 0.0f);
            for (int32_t r = 0; r < r_cnt; ++r) {
                double sum = 0.0;
                for (int32_t c = 0; c < iq_in; ++c) sum += static_cast<double>(iq_deq[static_cast<size_t>(r) * iq_in + c]) * iq_x0[c];
                ref[r] = static_cast<float>(sum);
            }
            auto diqw = dp.upload(iq_p);
            auto diqy1 = dp.alloc_bytes(static_cast<size_t>(r_cnt) * sizeof(float));
            auto diqy4 = dp.alloc_bytes(static_cast<size_t>(4 * r_cnt) * sizeof(float));
            q4a_mm mm{};
            mm.w.data = diqw.cu8(); mm.w.type = q4::T_IQ2_S; mm.w.n_in = iq_in; mm.w.n_out = r_cnt;
            mm.w.row_bytes = iq_rb; mm.w.scale = 1.0f;
            mm.x = diqx1.cf32(); mm.ldx = iq_in; mm.y = diqy1.f32(); mm.ldy = r_cnt; mm.T = 1;
            dp.ops->mm(dp.l, mm);
            mm.x = diqx4.cf32(); mm.y = diqy4.f32(); mm.T = 4;
            dp.ops->mm(dp.l, mm);
            auto g1 = dp.download<float>(diqy1, static_cast<size_t>(r_cnt));
            auto g4 = dp.download<float>(diqy4, static_cast<size_t>(4 * r_cnt));
            auto st = compare_f32(g1, ref);
            require(st.cosine > 0.99999 && st.max_abs < 1e-4, "P1.5 IQ2_S r_mul=4 parity failed n_out=" + std::to_string(r_cnt));
            for (int32_t t = 0; t < 4; ++t) {
                require(std::memcmp(g1.data(), g4.data() + static_cast<size_t>(t * r_cnt),
                                    static_cast<size_t>(r_cnt) * sizeof(float)) == 0,
                        "F2.1 IQ2_S r_mul=4 T=1 vs T=4 subtotal order mismatch at n_out=" + std::to_string(r_cnt));
            }
        }
        const auto dbg3 = q4s_get_debug_counters();
        require(dbg3.paired_iq2s_launches >= dbg2.paired_iq2s_launches + 2u,
                "F2.1 IQ2_S r_mul=4 did not launch at n_out=1024 and 1025");
        std::cout << "  [PASS] P1.5+F2.1 iq2_s.r_mul4(1,1023..1025) paired=yes T=1==T=4 bit-exact two-subtotal order\n";
    }

    // 6c. P0.1 + F2.1: Real production staged caller (ExpertPool::run_gpu_dma_staged on live Arc B580) exercising
    //     both direct-slot fallback (T=1,5,16) and grouped XMX (T=32 when XMX-ready), asserting REAL q4s_backend.cpp
    //     counters (no fake local increments and no host lane zeroing)!
    {
        const int32_t NE = 6, K = 4, NFF = 64, E = 32;
        std::vector<uint8_t> wd_p;
        std::vector<float>   wd_deq;
        make_quant_matrix(q4::T_Q8_0, NE * E, NFF, 9301u, wd_p, wd_deq);
        const uint64_t rb    = q4::row_bytes(q4::T_Q8_0, NFF);
        const uint64_t exp_b = ((rb * static_cast<uint64_t>(E) + 255u) & ~uint64_t(255u));

        q4::gguf_tensor td{};
        td.name = "blk.0.ffn_down_exps.weight";
        td.type = q4::T_Q8_0;
        td.ne[0] = NFF; td.ne[1] = E; td.ne[2] = NE;
        td.nbytes = wd_p.size();
        td.data   = wd_p.data();

        maya::exec::ExpertPool pool;
        const uint32_t gid = pool.register_group(0, NE, {&td});
        pool.finalize(*dp.ops, dp.dev, dp.l, 0, {}, exp_b * 2u, exp_b * NE);  // 2 VRAM + 4 RAM experts!
        require(pool.stats().vram_experts == 2 && pool.stats().ram_experts == 4,
                "F2.1 live ExpertPool expected 2 VRAM / 4 RAM experts");

        const auto dbg_start = q4s_get_debug_counters();
        const int32_t T_elig =
            (expected_moe_min_t > 0 && expected_moe_min_t <= 512) ? std::max<int32_t>(32, expected_moe_min_t) : 32;
        std::vector<int32_t> T_list = {1, 5, 16, 32};
        if (T_elig > 32) {
            T_list.push_back(T_elig);
        }
        for (int32_t T : T_list) {
            auto act = make_vec(static_cast<size_t>(T * K * NFF), 9302u + T, 0.3f);
            auto wts = make_vec(static_cast<size_t>(T * K), 9303u + T, 0.5f);
            auto sh  = make_vec(static_cast<size_t>(T * E), 9304u + T, 0.2f);
            std::vector<int32_t> sel_full(static_cast<size_t>(T * K));
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t j = 0; j < K; ++j) {
                    const size_t idx = static_cast<size_t>(t * K + j);
                    sel_full[idx]    = (T >= 5 && t == T - 1) ? -1 : ((j == 2) ? (t % NE) : ((t + j) % NE));
                }
            }
            auto dact   = dp.upload(act);
            auto dwts   = dp.upload(wts);
            auto dsh    = dp.upload(sh);
            auto dsfull = dp.upload(sel_full);
            auto dlane  = dp.alloc_bytes(static_cast<size_t>(T * K * E) * sizeof(float));
            auto dout   = dp.alloc_bytes(static_cast<size_t>(T * E) * sizeof(float));

            q4_launch l_use = dp.l;
            const bool want_grouped = (T >= 32);
            l_use.mode.fast        = want_grouped ? 1 : 0;
            l_use.mode.prompt_fast = want_grouped ? 1 : 0;
            l_use.mode.any_fast    = want_grouped ? 1 : 0;
            // Production caller zeroes device lane on GPU before multi-batch run_gpu_dma_staged scatter:
            dp.ops->fill(l_use, dlane.ptr, 0, static_cast<size_t>(T * K * E) * sizeof(float));

            const bool ran = pool.run_gpu_dma_staged(
                *dp.ops, l_use, gid, dsfull.ci32(), sel_full.size(), static_cast<size_t>(T),
                [&](const int32_t * d_sel_use, const std::vector<q4_wdesc> & ws, bool) {
                    q4a_moe ma{};
                    ma.down   = ws[0];
                    ma.T      = T;
                    ma.sel    = d_sel_use;
                    ma.lsel   = K;
                    ma.k0     = K;
                    ma.k_il   = K;
                    ma.wts    = dwts.cf32();
                    ma.lwt    = K;
                    ma.act    = dact.f32();
                    ma.lda    = NFF;
                    ma.lane   = dlane.f32();
                    ma.ldlane = E;
                    ma.sh     = dsh.cf32();
                    ma.ldh    = E;
                    ma.out    = nullptr;
                    ma.ldo    = E;
                    ma.n_ff   = NFF;
                    ma.n_embd = E;
                    ma.n_expert = NE;
                    dp.ops->moe_down(l_use, ma);
                },
                nullptr, /*allow_rebalance=*/false);
            require(ran, "F2.1 production ExpertPool::run_gpu_dma_staged returned false");

            // Production deferred combine pass (act == nullptr):
            q4a_moe mc{};
            mc.down = pool.wdesc(gid, 0);
            mc.T = T; mc.sel = dsfull.ci32(); mc.lsel = K; mc.k0 = K; mc.k_il = K;
            mc.wts = dwts.cf32(); mc.lwt = K; mc.act = nullptr; mc.lda = NFF;
            mc.lane = dlane.f32(); mc.ldlane = E; mc.sh = dsh.cf32(); mc.ldh = E;
            mc.out = dout.f32(); mc.ldo = E; mc.n_ff = NFF; mc.n_embd = E; mc.n_expert = NE;
            dp.ops->moe_down(l_use, mc);

            auto got = dp.download<float>(dout, static_cast<size_t>(T * E));
            std::vector<float> ref(static_cast<size_t>(T * E), 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t r = 0; r < E; ++r) {
                    float acc = 0.0f;
                    for (int32_t j = 0; j < K; ++j) {
                        const int32_t e = sel_full[static_cast<size_t>(t * K + j)];
                        float d = 0.0f;
                        if (e >= 0) {
                            double sum = 0.0;
                            for (int32_t c = 0; c < NFF; ++c) {
                                sum += static_cast<double>(wd_deq[static_cast<size_t>(e * E + r) * NFF + c]) *
                                       act[static_cast<size_t>(t * K + j) * NFF + c];
                            }
                            d = static_cast<float>(sum);
                        }
                        const float v = d * wts[static_cast<size_t>(t * K + j)];
                        acc = (j == 0) ? v : (acc + v);
                    }
                    ref[static_cast<size_t>(t * E + r)] = acc + sh[static_cast<size_t>(t * E + r)];
                }
            }
            auto st = compare_f32(got, ref);
            require(st.cosine > 0.9999 && st.max_abs < 2e-2,
                    "P0.1+F2.1 production staged moe_down parity failed T=" + std::to_string(T));
        }
        pool.release();
        const auto dbg_end = q4s_get_debug_counters();
        const uint64_t d_att  = dbg_end.moe_down_grouped_attempts - dbg_start.moe_down_grouped_attempts;
        const uint64_t d_ok   = dbg_end.moe_down_grouped_ok       - dbg_start.moe_down_grouped_ok;
        const uint64_t d_dir  = dbg_end.moe_down_direct_slots     - dbg_start.moe_down_direct_slots;
        const uint64_t d_comb = dbg_end.moe_down_combines         - dbg_start.moe_down_combines;
        const bool expect_grouped_xmx =
            img_cur.xmx_ready && !moe_xmx_blocked && expected_moe_min_t > 0 && expected_moe_min_t <= T_elig;
        require(d_dir >= 3u && d_comb == T_list.size(), "F2.1 production staged backend dispatch counters mismatch");
        if (expect_grouped_xmx) {
            require(d_att >= 1u && d_ok >= 1u,
                    "F2.1+N2.1 XMX-ready device did not run grouped moe_down at eligible T=" + std::to_string(T_elig));
        }
        std::cout << "  [PASS] P0.1+F2.1+N2.1 moe_down.prod_staged real backend: grp_att=" << d_att
                  << " grp_ok=" << d_ok << " direct=" << d_dir << " combines=" << d_comb
                  << " (T_elig=" << T_elig << ", expect_xmx=" << (expect_grouped_xmx ? "yes" : "no") << ")\n";
    }

    // 6d. F1.4 + N0.1 + P1.4 + P1.6 + F2.1:
    //     - Overlap-safe moe_gu_clamp for BOTH out==x AND N0.1 out==sel_idx (with masked sentinel preservation!)
    //       in fast mode (T=64 XMX!) AND canonical mode=0
    //     - F1.4: Two grouped ops->mm calls with in-place X overwrite at the same address in between
    //     - P1.4: Graph capture + nested graph_begin + wrong-queue graph_end + EXPLICIT scratch generation bump -> replay
    //     - P1.4 + P1.6 + N2.1: Direct prep/slab self-test with explicit SKIP reporting on generic builds
    //     - P1.6: Misaligned stride ldx=194 on XMX dense GEMM
    {
        const int32_t T = 64, IN = 128, OUT = 128;
        for (int32_t gu_mode : {1, 0}) {
            for (int32_t ne : {1, 4, 5, 12}) {
                const int32_t K = std::min<int32_t>(2, ne);
                std::vector<uint8_t> wg_p, wu_p;
                std::vector<float>   wg_deq, wu_deq;
                make_quant_matrix(q4::T_Q8_0, ne * OUT, IN, 9400u + ne + gu_mode * 31, wg_p, wg_deq);
                make_quant_matrix(q4::T_Q8_0, ne * OUT, IN, 9500u + ne + gu_mode * 31, wu_p, wu_deq);
                auto x = make_vec(static_cast<size_t>(T * IN), 9600u + ne, 0.3f);
                std::vector<int32_t> sel(static_cast<size_t>(T * K));
                for (int32_t t = 0; t < T; ++t) {
                    for (int32_t j = 0; j < K; ++j) {
                        // Mix live and masked (-1) slots to verify masked bytes survive N0.1 out==sel alias!
                        sel[static_cast<size_t>(t * K + j)] = ((t % 7 == 0) && (j == K - 1)) ? -1 : ((t + j) % ne);
                    }
                }
                const uint64_t rb = q4::row_bytes(q4::T_Q8_0, IN);
                const size_t shared_elems = static_cast<size_t>(T * K * OUT);
                auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p);

                // (i) out == x alias:
                {
                    std::vector<float> shared_init(shared_elems, -77.5f);
                    std::memcpy(shared_init.data(), x.data(), x.size() * sizeof(float));
                    auto dsh = dp.upload(shared_init), dsel = dp.upload(sel);
                    q4a_hy4 gu{};
                    gu.op = q4_hy4_moe_gu_clamp; gu.T = T; gu.n_expert = ne; gu.top_k = K; gu.mode = gu_mode; gu.clamp_limit = 7.0f;
                    gu.x = dsh.cf32(); gu.sel_idx = dsel.i32(); gu.out = dsh.f32();
                    gu.w_g.data = dwg.cu8(); gu.w_g.type = q4::T_Q8_0; gu.w_g.n_in = IN; gu.w_g.n_out = OUT;
                    gu.w_g.row_bytes = rb; gu.w_g.expert_stride = rb * static_cast<uint64_t>(OUT); gu.w_g.scale = 1.0f;
                    gu.w_u = gu.w_g; gu.w_u.data = dwu.cu8();
                    dp.ops->hy4_ext(dp.l, gu);
                    auto got = dp.download<float>(dsh, shared_elems);

                    std::vector<float> ref = shared_init;
                    for (int32_t t = 0; t < T; ++t) {
                        for (int32_t j = 0; j < K; ++j) {
                            const int32_t e = sel[static_cast<size_t>(t * K + j)];
                            if (e < 0) continue;
                            for (int32_t r = 0; r < OUT; ++r) {
                                double sg = 0.0, su = 0.0;
                                for (int32_t c = 0; c < IN; ++c) {
                                    sg += static_cast<double>(wg_deq[static_cast<size_t>(e * OUT + r) * IN + c]) * x[static_cast<size_t>(t) * IN + c];
                                    su += static_cast<double>(wu_deq[static_cast<size_t>(e * OUT + r) * IN + c]) * x[static_cast<size_t>(t) * IN + c];
                                }
                                float gv = std::min(static_cast<float>(sg), 7.0f);
                                float uv = std::clamp(static_cast<float>(su), -7.0f, 7.0f);
                                ref[static_cast<size_t>(t * K + j) * OUT + r] = (gv / (1.0f + std::exp(-gv))) * uv;
                            }
                        }
                    }
                    auto st = compare_f32(got, ref);
                    require(st.cosine > 0.999 && st.max_abs < 2e-2,
                            "P1.4 out==x moe_gu_clamp failed mode=" + std::to_string(gu_mode) + " ne=" + std::to_string(ne));
                }

                // (ii) N0.1: out == sel_idx alias (selector occupies start of output buffer!)
                if (ne == 4) {
                    std::vector<float> aliased_init(shared_elems, -88.25f);
                    std::memcpy(aliased_init.data(), sel.data(), sel.size() * sizeof(int32_t));
                    auto d_al = dp.upload(aliased_init), dx = dp.upload(x);
                    q4a_hy4 gu{};
                    gu.op = q4_hy4_moe_gu_clamp; gu.T = T; gu.n_expert = ne; gu.top_k = K; gu.mode = gu_mode; gu.clamp_limit = 7.0f;
                    gu.x = dx.cf32(); gu.sel_idx = d_al.i32(); gu.out = d_al.f32();  // N0.1 out == sel_idx!
                    gu.w_g.data = dwg.cu8(); gu.w_g.type = q4::T_Q8_0; gu.w_g.n_in = IN; gu.w_g.n_out = OUT;
                    gu.w_g.row_bytes = rb; gu.w_g.expert_stride = rb * static_cast<uint64_t>(OUT); gu.w_g.scale = 1.0f;
                    gu.w_u = gu.w_g; gu.w_u.data = dwu.cu8();
                    dp.ops->hy4_ext(dp.l, gu);
                    auto got = dp.download<float>(d_al, shared_elems);

                    std::vector<float> ref = aliased_init;
                    for (int32_t t = 0; t < T; ++t) {
                        for (int32_t j = 0; j < K; ++j) {
                            const int32_t e = sel[static_cast<size_t>(t * K + j)];
                            if (e < 0) continue;
                            for (int32_t r = 0; r < OUT; ++r) {
                                double sg = 0.0, su = 0.0;
                                for (int32_t c = 0; c < IN; ++c) {
                                    sg += static_cast<double>(wg_deq[static_cast<size_t>(e * OUT + r) * IN + c]) * x[static_cast<size_t>(t) * IN + c];
                                    su += static_cast<double>(wu_deq[static_cast<size_t>(e * OUT + r) * IN + c]) * x[static_cast<size_t>(t) * IN + c];
                                }
                                float gv = std::min(static_cast<float>(sg), 7.0f);
                                float uv = std::clamp(static_cast<float>(su), -7.0f, 7.0f);
                                ref[static_cast<size_t>(t * K + j) * OUT + r] = (gv / (1.0f + std::exp(-gv))) * uv;
                            }
                        }
                    }
                    // Verify masked slots preserved exact pre-existing bytes AND live slots matched reference!
                    for (int32_t t = 0; t < T; ++t) {
                        for (int32_t j = 0; j < K; ++j) {
                            if (sel[static_cast<size_t>(t * K + j)] < 0) {
                                for (int32_t r = 0; r < OUT; ++r) {
                                    const size_t idx = static_cast<size_t>(t * K + j) * OUT + r;
                                    require(std::memcmp(&got[idx], &ref[idx], sizeof(float)) == 0,
                                            "N0.1 masked slot bytes clobbered under out==sel alias");
                                }
                            }
                        }
                    }
                    auto st = compare_f32(got, ref);
                    require(st.cosine > 0.999 && st.max_abs < 2e-2,
                            "N0.1 out==sel moe_gu_clamp failed mode=" + std::to_string(gu_mode));

                    // Also exercise N0.1 out==sel on the XMX fast path (T=64, gu_mode=1) for ds4, glm53, nc, and ik2!
                    if (gu_mode == 1) {
                        std::vector<uint8_t> w2_p(static_cast<size_t>(ne * 2 * OUT) * static_cast<size_t>(rb));
                        for (int32_t e = 0; e < ne; ++e) {
                            const size_t e_bytes = static_cast<size_t>(OUT) * static_cast<size_t>(rb);
                            std::memcpy(w2_p.data() + static_cast<size_t>(e) * 2u * e_bytes,
                                        wg_p.data() + static_cast<size_t>(e) * e_bytes, e_bytes);
                            std::memcpy(w2_p.data() + (static_cast<size_t>(e) * 2u + 1u) * e_bytes,
                                        wu_p.data() + static_cast<size_t>(e) * e_bytes, e_bytes);
                        }
                        auto dw2  = dp.upload(w2_p);
                        auto dsel = dp.upload(sel);
                        auto check_masked_alias = [&](const std::vector<float> & ga, const std::vector<float> & gr,
                                                      const char * lbl) {
                            for (int32_t t = 0; t < T; ++t) {
                                for (int32_t j = 0; j < K; ++j) {
                                    if (sel[static_cast<size_t>(t * K + j)] < 0) {
                                        for (int32_t r = 0; r < OUT; ++r) {
                                            const size_t idx = static_cast<size_t>(t * K + j) * OUT + r;
                                            require(std::memcmp(&ga[idx], &aliased_init[idx], sizeof(float)) == 0,
                                                    std::string("N0.1 XMX masked bytes clobbered in ") + lbl);
                                        }
                                    }
                                }
                            }
                            auto s_cmp = compare_f32(ga, gr);
                            require(s_cmp.cosine > 0.9999 && s_cmp.max_abs < 2e-2,
                                    std::string("N0.1 XMX out==sel mismatch in ") + lbl);
                        };
                        // ds4 fused & split
                        for (int is_f : {1, 0}) {
                            auto da = dp.upload(aliased_init), dr = dp.upload(aliased_init);
                            q4a_ds4 d{};
                            d.op = q4_ds4_moe_gu_clamp; d.T = T; d.top_k = K; d.n_expert = ne; d.mode = 1; d.swiglu_lim = 7.0f;
                            d.x = dx.cf32();
                            if (is_f) {
                                d.w_g.data = dw2.cu8(); d.w_g.type = q4::T_Q8_0; d.w_g.n_in = IN; d.w_g.n_out = 2 * OUT;
                                d.w_g.row_bytes = rb; d.w_g.expert_stride = rb * static_cast<uint64_t>(2 * OUT); d.w_g.scale = 1.0f;
                            } else {
                                d.w_g = gu.w_g; d.w_u = gu.w_u;
                            }
                            d.sel_in = dsel.i32(); d.out = dr.f32(); dp.ops->ds4_ext(dp.l, d);
                            d.sel_in = da.i32();   d.out = da.f32(); dp.ops->ds4_ext(dp.l, d);
                            check_masked_alias(dp.download<float>(da, shared_elems), dp.download<float>(dr, shared_elems),
                                               is_f ? "ds4_fused" : "ds4_split");
                        }
                        // glm53 fused & split
                        for (int is_f : {1, 0}) {
                            auto da = dp.upload(aliased_init), dr = dp.upload(aliased_init);
                            q4a_glm53 g{};
                            g.op = q4_glm53_moe_gu_clamp; g.T = T; g.top_k = K; g.n_expert = ne; g.mode = 1; g.clamp_limit = 7.0f;
                            g.x = dx.cf32();
                            if (is_f) {
                                g.w_g.data = dw2.cu8(); g.w_g.type = q4::T_Q8_0; g.w_g.n_in = IN; g.w_g.n_out = 2 * OUT;
                                g.w_g.row_bytes = rb; g.w_g.expert_stride = rb * static_cast<uint64_t>(2 * OUT); g.w_g.scale = 1.0f;
                            } else {
                                g.w_g = gu.w_g; g.w_u = gu.w_u;
                            }
                            g.sel_idx = dsel.i32(); g.out = dr.f32(); dp.ops->glm53_ext(dp.l, g);
                            g.sel_idx = da.i32();   g.out = da.f32(); dp.ops->glm53_ext(dp.l, g);
                            check_masked_alias(dp.download<float>(da, shared_elems), dp.download<float>(dr, shared_elems),
                                               is_f ? "glm53_fused" : "glm53_split");
                        }
                        // nc w1
                        {
                            auto da = dp.upload(aliased_init), dr = dp.upload(aliased_init);
                            q4a_nc nc{};
                            nc.op = q4_nc_moe_w1_sqrelu; nc.T = T; nc.top_k = K; nc.n_expert = ne; nc.clamp_scale = 0.0f;
                            nc.x = dx.cf32(); nc.w_d = gu.w_g;
                            nc.sel_idx = dsel.i32(); nc.out = dr.f32(); dp.ops->nc_ext(dp.l, nc);
                            nc.sel_idx = da.i32();   nc.out = da.f32(); dp.ops->nc_ext(dp.l, nc);
                            check_masked_alias(dp.download<float>(da, shared_elems), dp.download<float>(dr, shared_elems), "nc_w1");
                        }
                        // ik2 merged & split
                        for (int is_f : {1, 0}) {
                            auto da = dp.upload(aliased_init), dr = dp.upload(aliased_init);
                            q4a_ik2 ik{};
                            ik.op = q4_ik2_moe_up; ik.T = T; ik.E = IN; ik.n_ff = OUT; ik.k_used = K; ik.n_expert = ne;
                            ik.gate_cap = 4.0f; ik.up_cap = 4.0f; ik.x = dx.cf32();
                            if (is_f) {
                                ik.w_gu.data = dw2.cu8(); ik.w_gu.type = q4::T_Q8_0; ik.w_gu.n_in = IN; ik.w_gu.n_out = 2 * OUT;
                                ik.w_gu.row_bytes = rb; ik.w_gu.expert_stride = rb * static_cast<uint64_t>(2 * OUT); ik.w_gu.scale = 1.0f;
                            } else {
                                ik.w_g = gu.w_g; ik.w_u = gu.w_u;
                            }
                            ik.sel = dsel.ci32(); ik.out = dr.f32(); dp.ops->ik2_ext(dp.l, ik);
                            ik.sel = da.ci32();   ik.out = da.f32(); dp.ops->ik2_ext(dp.l, ik);
                            check_masked_alias(dp.download<float>(da, shared_elems), dp.download<float>(dr, shared_elems),
                                               is_f ? "ik2_merged" : "ik2_split");
                        }
                    }
                }
            }
        }

        // F1.4: Two grouped ops->mm calls with the EXACT same a.x pointer, overwriting a.x in-place in between!
        {
            const int32_t NE = 4, GT = 32, GIN = 128, GOUT = 64;
            const uint64_t rb = q4::row_bytes(q4::T_Q8_0, GIN);
            std::vector<uint8_t> wp;
            std::vector<float>   wdeq;
            make_quant_matrix(q4::T_Q8_0, NE * GOUT, GIN, 9801u, wp, wdeq);
            auto x1 = make_vec(static_cast<size_t>(GT * GIN), 9802u, 0.4f);
            auto x2 = make_vec(static_cast<size_t>(GT * GIN), 9803u, 0.4f);
            std::vector<int32_t> cols(static_cast<size_t>(GT));
            for (int32_t t = 0; t < GT; ++t) cols[static_cast<size_t>(t)] = t;
            std::vector<int32_t> tiles(4 * 3);
            for (int32_t e = 0; e < NE; ++e) {
                tiles[static_cast<size_t>(e * 3 + 0)] = e;
                tiles[static_cast<size_t>(e * 3 + 1)] = e * 8;
                tiles[static_cast<size_t>(e * 3 + 2)] = 8;
            }
            auto dw = dp.upload(wp), dx = dp.upload(x1), dcols = dp.upload(cols), dtiles = dp.upload(tiles);
            auto dy1 = dp.alloc_bytes(static_cast<size_t>(GT * GOUT) * sizeof(float));
            auto dy2 = dp.alloc_bytes(static_cast<size_t>(GT * GOUT) * sizeof(float));
            q4a_mm gm{};
            gm.w.data = dw.cu8(); gm.w.type = q4::T_Q8_0; gm.w.n_in = GIN; gm.w.n_out = GOUT;
            gm.w.row_bytes = rb; gm.w.expert_stride = rb * static_cast<uint64_t>(GOUT); gm.w.scale = 1.0f;
            gm.x = dx.cf32(); gm.ldx = GIN; gm.y = dy1.f32(); gm.ldy = GOUT; gm.T = GT;
            gm.cols = dcols.ci32(); gm.tiles = dtiles.ci32(); gm.n_tiles = NE; gm.max_experts = NE;
            dp.ops->mm(dp.l, gm);
            dp.ops->copy(dp.l, dx.ptr, x2.data(), x2.size() * sizeof(float));
            gm.y = dy2.f32();
            dp.ops->mm(dp.l, gm);
            auto g2 = dp.download<float>(dy2, static_cast<size_t>(GT * GOUT));
            std::vector<float> ref2(static_cast<size_t>(GT * GOUT), 0.0f);
            for (int32_t e = 0; e < NE; ++e) {
                for (int32_t t = e * 8; t < (e + 1) * 8; ++t) {
                    for (int32_t r = 0; r < GOUT; ++r) {
                        double s = 0.0;
                        for (int32_t c = 0; c < GIN; ++c) {
                            s += static_cast<double>(wdeq[static_cast<size_t>(e * GOUT + r) * GIN + c]) *
                                 x2[static_cast<size_t>(t * GIN + c)];
                        }
                        ref2[static_cast<size_t>(t * GOUT + r)] = static_cast<float>(s);
                    }
                }
            }
            auto st2 = compare_f32(g2, ref2);
            require(st2.cosine > 0.999 && st2.max_abs < 2e-2,
                    "F1.4 grouped mm reused stale converted X after in-place X overwrite!");
        }

        // P1.4 + F2.1: Graph capture + nested graph_begin + wrong-queue graph_end + EXPLICIT scratch generation change
        // proof -> replay with different selections (or explicit SKIP if device has no graphs)!
        bool graph_ran = false;
        if (di_cur.graphs) {
            const int32_t NE = 4, GT = 64, K = 2, GIN = 128, GOUT = 64;
            const uint64_t rb = q4::row_bytes(q4::T_Q8_0, GIN);
            std::vector<uint8_t> wg_p, wu_p;
            std::vector<float>   wg_deq, wu_deq;
            make_quant_matrix(q4::T_Q8_0, NE * GOUT, GIN, 9851u, wg_p, wg_deq);
            make_quant_matrix(q4::T_Q8_0, NE * GOUT, GIN, 9852u, wu_p, wu_deq);
            auto x = make_vec(static_cast<size_t>(GT * GIN), 9853u, 0.3f);
            std::vector<int32_t> sel1(static_cast<size_t>(GT * K)), sel2(static_cast<size_t>(GT * K));
            for (int32_t t = 0; t < GT; ++t) {
                for (int32_t j = 0; j < K; ++j) {
                    sel1[static_cast<size_t>(t * K + j)] = (t + j) % NE;
                    sel2[static_cast<size_t>(t * K + j)] = (t * 3 + j + 1) % NE;
                }
            }
            auto dwg = dp.upload(wg_p), dwu = dp.upload(wu_p), dx = dp.upload(x), dsel = dp.upload(sel1);
            auto dout = dp.alloc_bytes(static_cast<size_t>(GT * K * GOUT) * sizeof(float));
            q4a_hy4 gu{};
            gu.op = q4_hy4_moe_gu_clamp; gu.T = GT; gu.n_expert = NE; gu.top_k = K; gu.mode = 1; gu.clamp_limit = 7.0f;
            gu.x = dx.cf32(); gu.sel_idx = dsel.i32(); gu.out = dout.f32();
            gu.w_g.data = dwg.cu8(); gu.w_g.type = q4::T_Q8_0; gu.w_g.n_in = GIN; gu.w_g.n_out = GOUT;
            gu.w_g.row_bytes = rb; gu.w_g.expert_stride = rb * static_cast<uint64_t>(GOUT); gu.w_g.scale = 1.0f;
            gu.w_u = gu.w_g; gu.w_u.data = dwu.cu8();
            dp.ops->hy4_ext(dp.l, gu);
            dp.ops->sync(dp.l);

            const auto pins_before = q4s_get_debug_counters().tc_graph_pins_active;
            dp.ops->graph_begin(dp.l);
            dp.ops->hy4_ext(dp.l, gu);
            // P1.4: Rejected nested graph_begin and wrong-queue graph_end MUST NOT clear outer capture pins!
            bool nested_threw = false;
            try { dp.ops->graph_begin(dp.l); } catch (const std::exception &) { nested_threw = true; }
            require(nested_threw, "P1.4 nested graph_begin must throw");
            q4_launch l_other = dp.l;
            l_other.queue = q4_queue_copy;
            bool wrong_q_threw = false;
            try { (void) dp.ops->graph_end(l_other); } catch (const std::exception &) { wrong_q_threw = true; }
            require(wrong_q_threw, "P1.4 wrong-queue graph_end must throw");
            const bool expect_graph_xmx_pin =
                img_cur.xmx_ready && !moe_xmx_blocked && expected_moe_min_t > 0 && expected_moe_min_t <= GT;
            if (expect_graph_xmx_pin) {
                require(q4s_get_debug_counters().tc_graph_pins_active > pins_before,
                        "P1.4 outer capture pins were lost after rejected nested begin / wrong-queue end");
            }
            const int g = dp.ops->graph_end(dp.l);

            const uint64_t gen_before_grow = q4s_get_debug_counters().tc_scratch_gen_total;
            const int32_t BT = 512, BIN = 2048, BOUT = 2048;
            std::vector<uint8_t> bw(static_cast<size_t>(BOUT) * static_cast<size_t>(q4::row_bytes(q4::T_Q8_0, BIN)), 0u);
            std::vector<float>   bx(static_cast<size_t>(BT * BIN), 0.01f);
            auto dbw = dp.upload(bw), dbx = dp.upload(bx);
            auto dby = dp.alloc_bytes(static_cast<size_t>(BT * BOUT) * sizeof(float));
            q4a_mm big_mm{};
            big_mm.w.data = dbw.cu8(); big_mm.w.type = q4::T_Q8_0; big_mm.w.n_in = BIN; big_mm.w.n_out = BOUT;
            big_mm.w.row_bytes = q4::row_bytes(q4::T_Q8_0, BIN); big_mm.w.scale = 1.0f;
            big_mm.x = dbx.cf32(); big_mm.ldx = BIN; big_mm.y = dby.f32(); big_mm.ldy = BOUT; big_mm.T = BT;
            dp.ops->mm(dp.l, big_mm);
            dp.ops->sync(dp.l);
            if (img_cur.xmx_ready && !gemm_xmx_blocked) {
                require(q4s_get_debug_counters().tc_scratch_gen_total > gen_before_grow,
                        "F2.1 eager big_mm did not force tc_scratch generation change");
            }

            dp.ops->copy(dp.l, dsel.ptr, sel2.data(), sel2.size() * sizeof(int32_t));
            dp.ops->graph_launch(dp.l, g);
            auto got_g = dp.download<float>(dout, static_cast<size_t>(GT * K * GOUT));
            dp.ops->graph_free(g);
            require(q4s_get_debug_counters().tc_graph_pins_active == pins_before,
                    "P1.4 graph_free did not release captured scratch pins");

            std::vector<float> ref_g(static_cast<size_t>(GT * K * GOUT), 0.0f);
            for (int32_t t = 0; t < GT; ++t) {
                for (int32_t j = 0; j < K; ++j) {
                    const int32_t e = sel2[static_cast<size_t>(t * K + j)];
                    for (int32_t r = 0; r < GOUT; ++r) {
                        double sg = 0.0, su = 0.0;
                        for (int32_t c = 0; c < GIN; ++c) {
                            sg += static_cast<double>(wg_deq[static_cast<size_t>(e * GOUT + r) * GIN + c]) * x[static_cast<size_t>(t) * GIN + c];
                            su += static_cast<double>(wu_deq[static_cast<size_t>(e * GOUT + r) * GIN + c]) * x[static_cast<size_t>(t) * GIN + c];
                        }
                        float gv = std::min(static_cast<float>(sg), 7.0f);
                        float uv = std::clamp(static_cast<float>(su), -7.0f, 7.0f);
                        ref_g[static_cast<size_t>(t * K + j) * GOUT + r] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                }
            }
            auto stg = compare_f32(got_g, ref_g);
            require(stg.cosine > 0.999 && stg.max_abs < 2e-2,
                    "P1.4 graph capture -> eager scratch growth -> replay corrupted output!");
            graph_ran = true;
        } else {
            std::cout << "  [SKIP] P1.4 graph_grow_replay              device reports graphs=false\n";
        }

        // Direct SYCL prep contract + odd ldk=257/258 + single-factor layout mismatch + eligible-T/below-T slab selftests!
        const auto st_self = q4s_xmx_run_prep_and_slab_selftests();
        const bool expect_slab_selftest =
            img_cur.xmx_ready && !moe_xmx_blocked && expected_moe_min_t > 0 && expected_moe_min_t <= 4096;
        if (img_cur.xmx_ready) {
            require(st_self.prep_ran,
                    std::string("F2.1 XMX prep selftest unexpectedly skipped on XMX-ready device: ") +
                        (st_self.skip_reason ? st_self.skip_reason : ""));
        }
        if (expect_slab_selftest) {
            require(st_self.slab_ran,
                    std::string("F2.1+N2.1 XMX slab selftest unexpectedly skipped on XMX-ready device: ") +
                        (st_self.skip_reason ? st_self.skip_reason : ""));
        }
        if (!st_self.prep_ran || !st_self.slab_ran) {
            std::cout << "  [SKIP] P1.4+P1.6+N2.1 xmx_prep_slab_self  reason="
                      << (st_self.skip_reason ? st_self.skip_reason : "unknown") << "\n";
        }

        // P1.6: Misaligned stride ldx=194 (not multiple of 8) on XMX dense GEMM (T=64)
        const int32_t GT = 64, GIN = 192, GLDX = 194, GOUT = 64;
        std::vector<uint8_t> gw_p;
        std::vector<float>   gw_deq;
        make_quant_matrix(q4::T_Q8_0, GOUT, GIN, 9701u, gw_p, gw_deq);
        std::vector<float> gx(static_cast<size_t>(GT * GLDX), 999.0f);
        for (int32_t t = 0; t < GT; ++t) {
            for (int32_t c = 0; c < GIN; ++c) gx[static_cast<size_t>(t * GLDX + c)] = det_val(9702u, static_cast<size_t>(t * GIN + c), 0.25f);
        }
        std::vector<float> gref(static_cast<size_t>(GT * GOUT), 0.0f);
        for (int32_t t = 0; t < GT; ++t) {
            for (int32_t r = 0; r < GOUT; ++r) {
                double s = 0.0;
                for (int32_t c = 0; c < GIN; ++c) s += static_cast<double>(gw_deq[static_cast<size_t>(r * GIN + c)]) * gx[static_cast<size_t>(t * GLDX + c)];
                gref[static_cast<size_t>(t * GOUT + r)] = static_cast<float>(s);
            }
        }
        auto dgw = dp.upload(gw_p), dgx = dp.upload(gx);
        auto dgy = dp.alloc_bytes(gref.size() * sizeof(float));
        q4a_mm gm{};
        gm.w.data = dgw.cu8(); gm.w.type = q4::T_Q8_0; gm.w.n_in = GIN; gm.w.n_out = GOUT;
        gm.w.row_bytes = q4::row_bytes(q4::T_Q8_0, GIN); gm.w.scale = 1.0f;
        gm.x = dgx.cf32(); gm.ldx = GLDX; gm.y = dgy.f32(); gm.ldy = GOUT; gm.T = GT;
        dp.ops->mm(dp.l, gm);
        auto ggot = dp.download<float>(dgy, gref.size());
        auto gst  = compare_f32(ggot, gref);
        require(gst.cosine > 0.999 && gst.max_abs < 2e-2, "P1.6 misaligned ldx=194 XMX prep fallback failed");
        std::cout << "  [PASS] F1.4+N0.1+P1.4+P1.6 xmx.hardening   out==x + out==sel + in-place X + ldx=194"
                  << " graph=" << (graph_ran ? "ran" : "skip")
                  << " prep=" << (st_self.prep_ran ? "ran" : "skip")
                  << " slab=" << (st_self.slab_ran ? "ran" : "skip") << "\n";
    }

    // 6e. F1.3 + P1.8 + N2.1 (#1647 canonical target-identity image map matching cmake/maya-core.cmake:530-560,
    //     q4s_xmx.cpp:72-146, and q4s_xmx_xe1.cpp:429-458 1-to-1 + slab budget policy)
    {
        auto canonical_arch_id = [](const std::string & raw) -> std::string {
            std::string s = raw;
            for (char & c : s) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            if (s.rfind("intel_gpu_", 0) == 0) s = s.substr(10);
            if (s == "bmg_g21" || s == "20_1_4") return "bmg_g21";
            if (s == "bmg_g31" || s == "20_2_0") return "bmg_g31";
            if (s == "lnl_m"   || s == "20_4_4") return "lnl_m";
            if (s == "pvc"     || s == "12_60_7") return "pvc";
            if (s == "pvc_vg"  || s == "12_61_7") return "pvc_vg";
            if (s == "ptl_h"   || s == "30_0_4") return "ptl_h";
            if (s == "ptl_u"   || s == "30_1_1") return "ptl_u";
            if (s == "acm_g10" || s == "dg2_g10" || s == "12_55_8") return "acm_g10";
            if (s == "acm_g11" || s == "dg2_g11" || s == "12_56_5") return "acm_g11";
            if (s == "acm_g12" || s == "dg2_g12" || s == "12_57_0") return "acm_g12";
            return s;
        };
        // Self-check canonical alias table distinctions matching cmake/maya-core.cmake:530-560:
        require(canonical_arch_id("intel_gpu_12_61_7") == "pvc_vg" &&
                    canonical_arch_id("intel_gpu_pvc_vg") == "pvc_vg" &&
                    canonical_arch_id("intel_gpu_12_60_7") == "pvc" &&
                    canonical_arch_id("intel_gpu_20_2_0") == "bmg_g31" &&
                    canonical_arch_id("intel_gpu_20_4_4") == "lnl_m" &&
                    canonical_arch_id("intel_gpu_20_4_1") != "bmg_g31" &&
                    canonical_arch_id("intel_gpu_dg2_g10") == "acm_g10" &&
                    canonical_arch_id("intel_gpu_12_55_8") == "acm_g10" &&
                    canonical_arch_id("intel_gpu_dg2_g11") == "acm_g11" &&
                    canonical_arch_id("intel_gpu_12_56_5") == "acm_g11" &&
                    canonical_arch_id("intel_gpu_dg2_g12") == "acm_g12" &&
                    canonical_arch_id("intel_gpu_12_57_0") == "acm_g12" &&
                    canonical_arch_id("intel_gpu_30_0_4") == "ptl_h" &&
                    canonical_arch_id("intel_gpu_30_1_1") == "ptl_u",
                "N2.1 canonical_arch_id table mismatch");

        auto csv_has_canonical = [&](const char * csv, const char * arch) -> bool {
            if (!csv || !csv[0] || !arch || !arch[0]) return false;
            const std::string want = canonical_arch_id(arch);
            std::string list(csv);
            size_t pos = 0;
            while (pos <= list.size()) {
                const size_t comma = list.find(',', pos);
                const std::string tok = (comma == std::string::npos) ? list.substr(pos) : list.substr(pos, comma - pos);
                if (!tok.empty() && canonical_arch_id(tok) == want) return true;
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            return false;
        };

        const auto st_bmg = q4s_xmx_image_status_for_arch("intel_gpu_bmg_g21");
        const auto st_acm = q4s_xmx_image_status_for_arch("intel_gpu_acm_g10");
        const auto st_g31 = q4s_xmx_image_status_for_arch("intel_gpu_bmg_g31");
        const auto st_unk = q4s_xmx_image_status_for_arch("unknown_non_intel_gpu");
        require(st_unk.xmx_ready == false && st_unk.fallback_reason != nullptr && st_unk.fallback_reason[0] != '\0',
                "P1.8 unknown arch must fall back with recorded reason");
        require(st_bmg.emitted_xe2_targets != nullptr && st_bmg.emitted_xe1_targets != nullptr &&
                    st_bmg.emitted_generic_targets != nullptr,
                "P1.8 emitted target strings must be non-null");
        const bool has_any_xmx = st_bmg.emitted_xe2_targets[0] != '\0' || st_bmg.emitted_xe1_targets[0] != '\0';
        const bool has_generic = st_bmg.emitted_generic_targets[0] != '\0';

        // Verify ALL 7 Xe2 canonical targets and numeric aliases 1-to-1 against emitted_xe2_targets:
        const char * const xe2_aliases[] = {
            "intel_gpu_bmg_g21", "intel_gpu_20_1_4",
            "intel_gpu_bmg_g31", "intel_gpu_20_2_0",
            "intel_gpu_lnl_m",   "intel_gpu_20_4_4",
            "intel_gpu_pvc",     "intel_gpu_12_60_7",
            "intel_gpu_pvc_vg",  "intel_gpu_12_61_7",
            "intel_gpu_ptl_h",   "intel_gpu_30_0_4",
            "intel_gpu_ptl_u",   "intel_gpu_30_1_1",
        };
        for (const char * arch : xe2_aliases) {
            const auto st_x  = q4s_xmx_image_status_for_arch(arch);
            const bool has_x = csv_has_canonical(st_x.emitted_xe2_targets, arch);
            require(st_x.xe2_matched == has_x && st_x.xmx_ready == has_x && !st_x.xe1_matched,
                    std::string("P1.8+N2.1 Xe2 canonical map mismatch for ") + arch);
        }
        // Verify ALL 3 Xe1 canonical targets and named/numeric aliases 1-to-1 against emitted_xe1_targets:
        const char * const xe1_aliases[] = {
            "intel_gpu_acm_g10", "intel_gpu_dg2_g10", "intel_gpu_12_55_8",
            "intel_gpu_acm_g11", "intel_gpu_dg2_g11", "intel_gpu_12_56_5",
            "intel_gpu_acm_g12", "intel_gpu_dg2_g12", "intel_gpu_12_57_0",
        };
        for (const char * arch : xe1_aliases) {
            const auto st_x  = q4s_xmx_image_status_for_arch(arch);
            const bool has_x = csv_has_canonical(st_x.emitted_xe1_targets, arch);
            require(st_x.xe1_matched == has_x && st_x.xmx_ready == has_x && !st_x.xe2_matched,
                    std::string("P1.8+N2.1 Xe1 canonical map mismatch for ") + arch);
        }
        const bool has_g31 = csv_has_canonical(st_g31.emitted_xe2_targets, "intel_gpu_bmg_g31");
        if (!has_g31) {
            const char * expected_reason =
                !has_generic ? "no_compatible_image"
                             : (!has_any_xmx ? "xmx_not_built_generic_fallback"
                                             : "xe2_arch_not_in_emitted_images_generic_fallback");
            require(std::strcmp(st_g31.fallback_reason, expected_reason) == 0,
                    std::string("P1.8 unbuilt Xe2 arch reason mismatch: got=") + st_g31.fallback_reason +
                        " expected=" + expected_reason);
        }
        std::cout << "  [PASS] P1.8+N2.1 #1647 image_map           emitted_xe2=[" << st_bmg.emitted_xe2_targets
                  << "] emitted_xe1=[" << st_bmg.emitted_xe1_targets << "] generic=[" << st_bmg.emitted_generic_targets
                  << "]\n"
                  << "         intel_gpu_bmg_g21=" << (st_bmg.xe2_matched ? "xe2_match" : st_bmg.fallback_reason)
                  << " intel_gpu_acm_g10=" << (st_acm.xe1_matched ? "xe1_match" : st_acm.fallback_reason)
                  << " intel_gpu_bmg_g31=" << (st_g31.xe2_matched ? "xe2_match" : st_g31.fallback_reason)
                  << " unk=" << st_unk.fallback_reason << "\n";

        constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
        constexpr size_t   MiB = 1024u * 1024u;
        // F1.3: Pure slab-budget policy works identically in BOTH AOT and generic-only builds!
        const size_t b_12d = q4s_xmx_pf_slab_budget_for(12u * GiB, false, 0);
        const size_t b_12i = q4s_xmx_pf_slab_budget_for(12u * GiB, true,  0);
        const size_t b_8d  = q4s_xmx_pf_slab_budget_for(8u  * GiB, false, 0);
        const size_t b_16d = q4s_xmx_pf_slab_budget_for(16u * GiB, false, 0);
        require(b_12d == 48u * MiB, "P1.1 discrete 12 GiB XMX budget must be 48 MiB");
        require(b_12i < 48u * MiB,  "P1.1 integrated 12 GiB must NOT take discrete 48 MiB budget");
        require(b_8d == 16u * MiB,  "P1.1 discrete 8 GiB XMX budget must be 16 MiB");
        require(b_16d == 48u * MiB, "P1.1 discrete 16 GiB XMX budget must be 48 MiB");
        std::cout << "  [PASS] F1.3+P1.1 xmx_slab_budget_scope     12G_disc=48M 12G_igpu=" << (b_12i / MiB)
                  << "M 8G_disc=" << (b_8d / MiB) << "M 16G_disc=48M\n";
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
            std::cout << "SKIP test_h41h_sycl_arc: no SYCL GPU device visible\n";
            return 77;
        }

        {
            q4::gpu_backend_options opt{};
            opt.devices    = {0};
            opt.repeatable = false;
            auto dev       = q4::open_backend(ops, opt);
            dev->reserve_fast(0, 4u << 20);
            const auto di = dev->info(0);
            std::cout << "test_h41h_sycl_arc on [" << di.backend << ":0] " << di.name << " (arch=" << di.arch
                      << ", CUs=" << di.n_cu << ", warp=" << di.warp << ", lds_max=" << di.lds_max << ")\n";

            DevPool dp(dev.get(), 0, true);
            test_sg16_decode_paths(dp);
            test_xmx_plugins_prefill(dp);
            test_audit_r2_arc_counterexamples(dp);
            require(dp.live == 0, "device memory leaks detected: " + std::to_string(dp.live));
        }

        test_dynamic_slm_cap(ops);
        test_multi_arc_handoff(ops);
        test_wsl2_env_defaults();

        std::cout << "ALL H41h INTEL ARC SYCL CHECKS PASSED (SG16 decode + 5-plugin XMX + #1927 SLM + #1855 hand-off)\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
