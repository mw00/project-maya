// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Live Intel Arc SYCL parity test for all 5 model-specific *_ext hooks
// (ik2_ext, nc_ext, glm53_ext, ds4_ext, hy4_ext) and the 8 structural *_ext hooks
// against CPU FP32 references, with strict device allocation leak checks.

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_nc.h"
#include "include/maya/core_blocks.h"
#include "q4_dev.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/program.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("test_sycl_ext FAILED: " + what);
}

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
    for (size_t i = 0; i < n; ++i) v[i] = det_val(seed, i, scale);
    return v;
}

// Quantize a matrix [n_rows, n_in] to Q8_0 and return both packed bytes and dequantized FP32 reference.
void make_q8_matrix(int32_t n_rows, int32_t n_in, uint64_t seed, std::vector<uint8_t> & packed,
                    std::vector<float> & deq, float scale = 0.25f) {
    const uint64_t rb = q4::row_bytes(q4::T_Q8_0, n_in);
    packed.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(rb), 0u);
    deq.assign(static_cast<size_t>(n_rows) * static_cast<size_t>(n_in), 0.0f);
    std::vector<float> row(static_cast<size_t>(n_in));
    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t c = 0; c < n_in; ++c) {
            row[static_cast<size_t>(c)] = det_val(seed + static_cast<uint64_t>(r) * 131ull, static_cast<size_t>(c), scale);
        }
        uint8_t * dst = packed.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        q4::quantize_row(q4::T_Q8_0, row.data(), dst, n_in);
        q4::dequantize_row(q4::T_Q8_0, dst, deq.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in), n_in);
    }
}

struct DevPool {
    q4_dev_ops * ops  = nullptr;
    int          dev  = 0;
    q4_launch    l{};
    int64_t      live = 0;

    explicit DevPool(q4_dev_ops * o, int d = 0) : ops(o), dev(d) {
        l.dev   = d;
        l.queue = q4_queue_compute;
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
        Buf(const Buf &) = delete;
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

void print_parity(const std::string & name, const ParityStats & st) {
    std::cout << "  [PASS] " << std::left << std::setw(28) << name << " cosine=" << std::fixed
              << std::setprecision(7) << st.cosine << "  max_abs=" << std::scientific << std::setprecision(3)
              << st.max_abs << "\n";
}

// -----------------------------------------------------------------------------
// Structural *_ext verification against maya_core_ref_*
// -----------------------------------------------------------------------------
void test_structural_ext(DevPool & dp) {
    std::cout << "--- Structural *_ext (8 hooks) ---\n";
    // 1. norm_rope_ext (RMSNorm + partial RoPE)
    {
        const uint32_t rows = 3, cols = 64;
        auto           x = make_vec(rows * cols, 101);
        auto           w = make_vec(cols, 102, 0.5f);
        for (float & v : w) v += 1.0f;
        std::vector<int32_t> pos(rows * 4u, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            pos[r * 4u + 0u] = static_cast<int32_t>(5u + r);
            pos[r * 4u + 1u] = static_cast<int32_t>(5u + r);
            pos[r * 4u + 2u] = static_cast<int32_t>(5u + r);
            pos[r * 4u + 3u] = static_cast<int32_t>(5u + r);
        }
        std::vector<float> ref(rows * cols, 0.0f);
        maya_norm_rope_desc rd{};
        rd.struct_size        = sizeof rd;
        rd.rows               = rows;
        rd.cols               = cols;
        rd.norm_kind          = MAYA_NORM_RMS;
        rd.rope_kind          = MAYA_ROPE_PARTIAL;
        rd.partial_rotary_dim = 32;
        rd.eps                = 1e-6f;
        rd.rope_theta         = 10000.0f;
        rd.rope_freq_scale    = 1.0f;
        rd.x                  = x.data();
        rd.weight             = w.data();
        rd.positions          = pos.data();
        rd.out                = ref.data();
        require(maya_core_ref_norm_rope(&rd) == 0, "ref norm_rope");

        auto dx = dp.upload(x), dw = dp.upload(w), dpos = dp.upload(pos);
        auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
        maya_norm_rope_desc gd = rd;
        gd.x                   = dx.cf32();
        gd.weight              = dw.cf32();
        gd.positions           = dpos.ci32();
        gd.out                 = dout.f32();
        dp.ops->norm_rope_ext(dp.l, gd);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.999999 && st.max_abs < 1e-4, "norm_rope_ext parity");
        print_parity("struct.norm_rope_ext", st);
    }

    // 2. epilogue_ext (SwiGLU + clamp)
    {
        const uint32_t rows = 4, cols = 128;
        auto           a = make_vec(rows * cols, 111, 4.0f);
        auto           b = make_vec(rows * cols, 112, 4.0f);
        std::vector<float> ref(rows * cols, 0.0f);
        maya_epilogue_desc rd{};
        rd.struct_size = sizeof rd;
        rd.rows        = rows;
        rd.cols        = cols;
        rd.variant     = MAYA_EPI_SWIGLU_CLAMP;
        rd.clamp_lo    = -3.0f;
        rd.clamp_hi    = 3.0f;
        rd.a           = a.data();
        rd.b           = b.data();
        rd.out         = ref.data();
        require(maya_core_ref_epilogue(&rd) == 0, "ref epilogue");

        auto da = dp.upload(a), db = dp.upload(b), dout = dp.alloc_bytes(ref.size() * sizeof(float));
        maya_epilogue_desc gd = rd;
        gd.a                  = da.cf32();
        gd.b                  = db.cf32();
        gd.out                = dout.f32();
        dp.ops->epilogue_ext(dp.l, gd);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.999999 && st.max_abs < 1e-5, "epilogue_ext parity");
        print_parity("struct.epilogue_ext", st);
    }

    // 3. swa_ext
    {
        const uint32_t T = 4, H = 4, KVH = 2, D = 32;
        auto           q = make_vec(T * H * D, 121, 0.5f);
        auto           k = make_vec(T * KVH * D, 122, 0.5f);
        auto           v = make_vec(T * KVH * D, 123, 0.5f);
        std::vector<float> ref(T * H * D, 0.0f);
        maya_swa_desc rd{};
        rd.struct_size = sizeof rd;
        rd.tokens      = T;
        rd.n_head      = H;
        rd.n_kv_head   = KVH;
        rd.head_dim    = D;
        rd.window      = 3;
        rd.causal      = 1;
        rd.scale       = 1.0f / std::sqrt(static_cast<float>(D));
        rd.q           = q.data();
        rd.k           = k.data();
        rd.v           = v.data();
        rd.out         = ref.data();
        require(maya_core_ref_swa(&rd) == 0, "ref swa");

        auto dq = dp.upload(q), dk = dp.upload(k), dv = dp.upload(v), dout = dp.alloc_bytes(ref.size() * sizeof(float));
        maya_swa_desc gd = rd;
        gd.q             = dq.cf32();
        gd.k             = dk.cf32();
        gd.v             = dv.cf32();
        gd.out           = dout.f32();
        dp.ops->swa_ext(dp.l, gd);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.999999 && st.max_abs < 1e-5, "swa_ext parity");
        print_parity("struct.swa_ext", st);
    }

    // 4. hc_stream_ext
    {
        const uint32_t rows = 3, E = 64, S = 4;
        auto           streams = make_vec(rows * S * E, 131, 0.5f);
        auto           alpha   = make_vec(rows * S * S, 132, 0.25f);
        std::vector<float> ref(rows * S * E, 0.0f);
        maya_hc_stream_desc rd{};
        rd.struct_size = sizeof rd;
        rd.kind        = MAYA_HC_STREAM_MIX;
        rd.streams     = S;
        rd.rows        = rows;
        rd.n_embd      = E;
        rd.res         = streams.data();
        rd.mix_weights = alpha.data();
        rd.out         = ref.data();
        require(maya_core_ref_hc_stream(&rd) == 0, "ref hc_stream");

        auto di = dp.upload(streams), dw = dp.upload(alpha), dout = dp.alloc_bytes(ref.size() * sizeof(float));
        maya_hc_stream_desc gd = rd;
        gd.res                 = di.cf32();
        gd.mix_weights         = dw.cf32();
        gd.out                 = dout.f32();
        dp.ops->hc_stream_ext(dp.l, gd);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.999999 && st.max_abs < 1e-5, "hc_stream_ext parity");
        print_parity("struct.hc_stream_ext", st);
    }

    // 5. kv_step_ext (Q8 pack + unpack roundtrip)
    {
        const uint32_t       n = 128;
        auto                 src = make_vec(n, 141, 2.0f);
        std::vector<uint8_t> enc_ref((n / 32u) * 34u, 0u);
        std::vector<float>   dec_ref(n, 0.0f);
        maya_kv_step_desc    rp{};
        rp.struct_size = sizeof rp;
        rp.op          = 0;
        rp.format      = MAYA_KV_Q8;
        rp.values      = n;
        rp.src         = src.data();
        rp.bytes       = enc_ref.data();
        rp.bytes_cap   = enc_ref.size();
        require(maya_core_ref_kv_step(&rp) == 0, "ref kv pack");
        maya_kv_step_desc ru{};
        ru.struct_size = sizeof ru;
        ru.op          = 1;
        ru.format      = MAYA_KV_Q8;
        ru.values      = n;
        ru.encoded     = enc_ref.data();
        ru.encoded_len = enc_ref.size();
        ru.dst         = dec_ref.data();
        require(maya_core_ref_kv_step(&ru) == 0, "ref kv unpack");

        auto dsrc = dp.upload(src), denc = dp.alloc_bytes(enc_ref.size()), ddec = dp.alloc_bytes(n * sizeof(float));
        maya_kv_step_desc gp = rp;
        gp.src               = dsrc.cf32();
        gp.bytes             = denc.u8();
        gp.bytes_cap         = enc_ref.size();
        dp.ops->kv_step_ext(dp.l, gp);
        maya_kv_step_desc gu = ru;
        gu.encoded           = denc.cu8();
        gu.encoded_len       = enc_ref.size();
        gu.dst               = ddec.f32();
        dp.ops->kv_step_ext(dp.l, gu);
        auto got = dp.download<float>(ddec, n);
        auto st  = compare_f32(got, dec_ref);
        require(st.cosine > 0.99999 && st.max_abs < 1e-3, "kv_step_ext parity");
        print_parity("struct.kv_step_ext", st);
    }

    // 6. kda_ext
    {
        const uint32_t T = 3, H = 2, D = 32, E = H * D;
        auto           q = make_vec(T * E, 151, 0.3f);
        auto           k = make_vec(T * E, 152, 0.3f);
        auto           v = make_vec(T * E, 153, 0.3f);
        auto           dec = make_vec(T * H, 154, 0.2f);
        for (float & x : dec) x = -0.3f - std::fabs(x);
        auto beta = make_vec(T * H, 155, 0.3f);
        for (float & x : beta) x = 0.5f + 0.3f * x;
        std::vector<float> ref_out(T * E, 0.0f);
        std::vector<float> ref_st(H * D * D, 0.0f);
        maya_kda_desc      rd{};
        rd.struct_size = sizeof rd;
        rd.tokens      = T;
        rd.n_embd      = E;
        rd.n_head      = H;
        rd.head_dim    = D;
        rd.conv_kernel = 1;
        rd.causal      = 1;
        rd.eps         = 1e-6f;
        rd.q           = q.data();
        rd.k           = k.data();
        rd.v           = v.data();
        rd.decay       = dec.data();
        rd.beta        = beta.data();
        rd.out         = ref_out.data();
        rd.state       = ref_st.data();
        rd.state_reset = 1;
        require(maya_core_ref_kda(&rd) == 0, "ref kda");

        auto dq = dp.upload(q), dk = dp.upload(k), dv = dp.upload(v), ddec = dp.upload(dec), dbeta = dp.upload(beta);
        auto dout = dp.alloc_bytes(ref_out.size() * sizeof(float));
        auto dst  = dp.alloc_bytes(ref_st.size() * sizeof(float));
        maya_kda_desc gd = rd;
        gd.q             = dq.cf32();
        gd.k             = dk.cf32();
        gd.v             = dv.cf32();
        gd.decay         = ddec.cf32();
        gd.beta          = dbeta.cf32();
        gd.out           = dout.f32();
        gd.state         = dst.f32();
        dp.ops->kda_ext(dp.l, gd);
        auto got = dp.download<float>(dout, ref_out.size());
        auto st  = compare_f32(got, ref_out);
        require(st.cosine > 0.99999 && st.max_abs < 1e-4, "kda_ext parity");
        print_parity("struct.kda_ext", st);
    }

    // 7. mla_ext
    {
        const uint32_t T = 3, H = 2, DN = 16, DR = 8, DV = 16, R = 16;
        auto           qn  = make_vec(T * H * DN, 161, 0.3f);
        auto           qr  = make_vec(T * H * DR, 162, 0.3f);
        auto           kvl = make_vec(T * R, 163, 0.3f);
        auto           kr  = make_vec(T * DR, 164, 0.3f);
        auto           wuk = make_vec(H * DN * R, 165, 0.25f);
        auto           wuv = make_vec(H * DV * R, 166, 0.25f);
        std::vector<float> ref(T * H * DV, 0.0f);
        maya_mla_desc      rd{};
        rd.struct_size  = sizeof rd;
        rd.tokens       = T;
        rd.n_head       = H;
        rd.qk_nope_dim  = DN;
        rd.qk_rope_dim  = DR;
        rd.v_head_dim   = DV;
        rd.kv_lora_rank = R;
        rd.causal       = 1;
        rd.scale        = 1.0f / std::sqrt(static_cast<float>(DN + DR));
        rd.q_nope       = qn.data();
        rd.q_rope       = qr.data();
        rd.kv_latent    = kvl.data();
        rd.k_rope       = kr.data();
        rd.w_uk         = wuk.data();
        rd.w_uv         = wuv.data();
        rd.out          = ref.data();
        require(maya_core_ref_mla(&rd) == 0, "ref mla");

        auto dqn = dp.upload(qn), dqr = dp.upload(qr), dkvl = dp.upload(kvl), dkr = dp.upload(kr);
        auto dwuk = dp.upload(wuk), dwuv = dp.upload(wuv), dout = dp.alloc_bytes(ref.size() * sizeof(float));
        maya_mla_desc gd = rd;
        gd.q_nope        = dqn.cf32();
        gd.q_rope        = dqr.cf32();
        gd.kv_latent     = dkvl.cf32();
        gd.k_rope        = dkr.cf32();
        gd.w_uk          = dwuk.cf32();
        gd.w_uv          = dwuv.cf32();
        gd.out           = dout.f32();
        dp.ops->mla_ext(dp.l, gd);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.99999 && st.max_abs < 1e-4, "mla_ext parity");
        print_parity("struct.mla_ext", st);
    }

    // 8. msa_ext
    {
        const uint32_t T = 8, H = 2, D = 16, ID = 16;
        auto           q  = make_vec(T * H * D, 171, 0.4f);
        auto           k  = make_vec(T * H * D, 172, 0.4f);
        auto           v  = make_vec(T * H * D, 173, 0.4f);
        auto           qi = make_vec(T * ID, 174, 0.4f);
        auto           ki = make_vec(T * ID, 175, 0.4f);
        std::vector<float> ref(T * H * D, 0.0f);
        maya_msa_desc      rd{};
        rd.struct_size = sizeof rd;
        rd.tokens      = T;
        rd.n_head      = H;
        rd.head_dim    = D;
        rd.block_size  = 2;
        rd.top_k       = 2;
        rd.causal      = 1;
        rd.indexer_dim = ID;
        rd.scale       = 1.0f / std::sqrt(static_cast<float>(D));
        rd.q           = q.data();
        rd.k           = k.data();
        rd.v           = v.data();
        rd.q_idx       = qi.data();
        rd.k_idx       = ki.data();
        rd.out         = ref.data();
        require(maya_core_ref_msa(&rd) == 0, "ref msa");

        auto dq = dp.upload(q), dk = dp.upload(k), dv = dp.upload(v), dqi = dp.upload(qi), dki = dp.upload(ki);
        auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
        maya_msa_desc gd = rd;
        gd.q             = dq.cf32();
        gd.k             = dk.cf32();
        gd.v             = dv.cf32();
        gd.q_idx         = dqi.cf32();
        gd.k_idx         = dki.cf32();
        gd.out           = dout.f32();
        dp.ops->msa_ext(dp.l, gd);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.99999 && st.max_abs < 1e-4, "msa_ext parity");
        print_parity("struct.msa_ext", st);
    }
}

// -----------------------------------------------------------------------------
// Hook 1: ik2_ext
// -----------------------------------------------------------------------------
void test_ik2_ext(DevPool & dp) {
    std::cout << "--- Hook 1: ik2_ext ---\n";

    // 1a. sigmoid_router (FP32 Kahan vs FP64 CPU reference)
    {
        const int32_t T = 3, NE = 64, K = 8;
        auto          logits = make_vec(T * NE, 201, 2.5f);
        auto          bias   = make_vec(NE, 202, 0.25f);
        const float   rscale = 8.0f;

        std::vector<int32_t> ref_sel(T * K, 0);
        std::vector<float>   ref_wts(T * K, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            std::vector<float> sc(NE), bs(NE);
            for (int32_t e = 0; e < NE; ++e) {
                sc[e] = q4x_sigmoid(logits[t * NE + e]);
                bs[e] = sc[e] + bias[e];
            }
            double sum = 0.0;
            for (int32_t j = 0; j < K; ++j) {
                int32_t best = 0;
                float   bv   = -1e38f;
                for (int32_t e = 0; e < NE; ++e) {
                    if (bs[e] > bv) {
                        bv   = bs[e];
                        best = e;
                    }
                }
                bs[best]             = -1e38f;
                ref_sel[t * K + j]   = best;
                ref_wts[t * K + j]   = sc[best];
                sum += static_cast<double>(sc[best]);
            }
            const double inv = static_cast<double>(rscale) / (sum + 1e-20);
            for (int32_t j = 0; j < K; ++j) {
                ref_wts[t * K + j] = static_cast<float>(static_cast<double>(ref_wts[t * K + j]) * inv);
            }
        }

        auto dl = dp.upload(logits), db = dp.upload(bias);
        auto dsel = dp.alloc_bytes(ref_sel.size() * sizeof(int32_t));
        auto dwts = dp.alloc_bytes(ref_wts.size() * sizeof(float));
        q4a_ik2 a{};
        a.op          = q4_ik2_sigmoid_router;
        a.T           = T;
        a.n_expert    = NE;
        a.k_used      = K;
        a.route_scale = rscale;
        a.x           = dl.cf32();
        a.y_in        = db.cf32();
        a.sel_out     = dsel.i32();
        a.wts_out     = dwts.f32();
        dp.ops->ik2_ext(dp.l, a);

        auto got_sel = dp.download<int32_t>(dsel, ref_sel.size());
        auto got_wts = dp.download<float>(dwts, ref_wts.size());
        require(got_sel == ref_sel, "ik2_ext sigmoid_router indices mismatch");
        auto st = compare_f32(got_wts, ref_wts);
        require(st.cosine > 0.999999 && st.max_abs < 1e-5, "ik2_ext sigmoid_router weights parity");
        print_parity("ik2.sigmoid_router", st);
    }

    // 1b. attn_projs (SG16/SG32-safe fused Q8_0 + BF16 2-projection GEMV)
    {
        const int32_t T = 2, E = 64, H = 24, KVH = 16;
        auto          x0 = make_vec(T * E, 211, 0.5f);
        auto          x1 = make_vec(T * E, 212, 0.5f);
        std::vector<uint8_t> w0_q8;
        std::vector<float>   w0_deq;
        make_q8_matrix(H, E, 213, w0_q8, w0_deq);

        auto                  w1_raw = make_vec(KVH * E, 214, 0.25f);
        std::vector<uint16_t> w1_bf16(KVH * E);
        std::vector<float>    w1_deq(KVH * E);
        for (size_t i = 0; i < w1_raw.size(); ++i) {
            w1_bf16[i] = q4::fp32_to_bf16(w1_raw[i]);
            w1_deq[i]  = q4::bf16_to_fp32(w1_bf16[i]);
        }

        std::vector<float> ref0(T * H, 0.0f), ref1(T * KVH, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t r = 0; r < H; ++r) {
                double s = 0.0;
                for (int32_t c = 0; c < E; ++c) s += static_cast<double>(w0_deq[r * E + c]) * x0[t * E + c];
                ref0[t * H + r] = static_cast<float>(s);
            }
            for (int32_t r = 0; r < KVH; ++r) {
                double s = 0.0;
                for (int32_t c = 0; c < E; ++c) s += static_cast<double>(w1_deq[r * E + c]) * x1[t * E + c];
                ref1[t * KVH + r] = static_cast<float>(s);
            }
        }

        auto dx0 = dp.upload(x0), dx1 = dp.upload(x1), dw0 = dp.upload(w0_q8), dw1 = dp.upload(w1_bf16);
        auto dy0 = dp.alloc_bytes(ref0.size() * sizeof(float)), dy1 = dp.alloc_bytes(ref1.size() * sizeof(float));
        q4a_ik2 a{};
        a.op        = q4_ik2_attn_projs;
        a.T         = T;
        a.E         = E;
        a.nq        = 2;
        a.H         = H;
        a.KVH       = KVH;
        a.add_mode  = (1 << 1);  // slot 0 = Q8_0, slot 1 = BF16
        a.states[0] = reinterpret_cast<const float *>(dw0.ptr);
        a.states[1] = reinterpret_cast<const float *>(dw1.ptr);
        a.states[6] = dx0.cf32();
        a.states[7] = dx1.cf32();
        a.outs[0]   = dy0.f32();
        a.outs[1]   = dy1.f32();
        dp.ops->ik2_ext(dp.l, a);

        auto got0 = dp.download<float>(dy0, ref0.size());
        auto got1 = dp.download<float>(dy1, ref1.size());
        auto st0  = compare_f32(got0, ref0);
        auto st1  = compare_f32(got1, ref1);
        require(st0.cosine > 0.999999 && st0.max_abs < 1e-4, "ik2.attn_projs Q8_0 parity");
        require(st1.cosine > 0.999999 && st1.max_abs < 1e-4, "ik2.attn_projs BF16 parity");
        print_parity("ik2.attn_projs(Q8_0)", st0);
        print_parity("ik2.attn_projs(BF16)", st1);
    }

    // 1c. moe_group + moe_up_grouped + moe_down_grouped + moe_reduce_conv (Q8_0 SG16-safe!)
    {
        const int32_t T = 3, E = 64, NFF = 32, NE = 8, K = 2;
        auto          x = make_vec(T * E, 221, 0.5f);
        std::vector<int32_t> sel = {1, 3, 3, 5, 1, 5};
        std::vector<float>   wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f};
        std::vector<uint8_t> wg, wu, wd;
        std::vector<float>   wg_deq, wu_deq, wd_deq;
        make_q8_matrix(NE * NFF, E, 222, wg, wg_deq);
        make_q8_matrix(NE * NFF, E, 223, wu, wu_deq);
        make_q8_matrix(NE * E, NFF, 224, wd, wd_deq);

        const float gate_cap = 4.0f, up_cap = 25.0f;
        std::vector<float> ref_out(T * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t k = 0; k < K; ++k) {
                const int32_t ex = sel[t * K + k];
                const float   wt = wts[t * K + k];
                std::vector<float> hid(NFF, 0.0f);
                for (int32_t r = 0; r < NFF; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int32_t c = 0; c < E; ++c) {
                        gv += static_cast<double>(wg_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                        uv += static_cast<double>(wu_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                    }
                    const float gt = gate_cap * std::tanh(static_cast<float>(gv) / gate_cap) *
                                     q4x_sigmoid(static_cast<float>(gv));
                    const float ut = up_cap * std::tanh(static_cast<float>(uv) / up_cap);
                    hid[r]         = gt * ut;
                }
                for (int32_t r = 0; r < E; ++r) {
                    double dv = 0.0;
                    for (int32_t c = 0; c < NFF; ++c) {
                        dv += static_cast<double>(wd_deq[(ex * E + r) * NFF + c]) * hid[c];
                    }
                    ref_out[t * E + r] += static_cast<float>(dv) * wt;
                }
            }
        }

        auto dx = dp.upload(x), dsel = dp.upload(sel), dwts = dp.upload(wts);
        auto dwg = dp.upload(wg), dwu = dp.upload(wu), dwd = dp.upload(wd);
        auto dmeta = dp.alloc_bytes(512u * sizeof(int32_t));
        auto dhid  = dp.alloc_bytes(static_cast<size_t>(T * K * NFF) * sizeof(float));
        auto dslot = dp.alloc_bytes(static_cast<size_t>(T * K * E) * sizeof(float));
        auto dout  = dp.alloc_bytes(static_cast<size_t>(T * E) * sizeof(float));

        q4a_ik2 mg{};
        mg.op       = q4_ik2_moe_group;
        mg.T        = T;
        mg.k_used   = K;
        mg.n_expert = NE;
        mg.sel      = dsel.ci32();
        mg.aux_out  = dmeta.ptr;
        dp.ops->ik2_ext(dp.l, mg);

        const uint64_t rb_e   = q4::row_bytes(q4::T_Q8_0, E);
        const uint64_t rb_nff = q4::row_bytes(q4::T_Q8_0, NFF);
        q4a_ik2        mu{};
        mu.op                = q4_ik2_moe_up_grouped;
        mu.T                 = T;
        mu.E                 = E;
        mu.n_ff              = NFF;
        mu.n_expert          = NE;
        mu.k_used            = K;
        mu.gate_cap          = gate_cap;
        mu.up_cap            = up_cap;
        mu.x                 = dx.cf32();
        mu.aux_ptr           = dmeta.ptr;
        mu.out               = dhid.f32();
        mu.w_g.data          = dwg.cu8();
        mu.w_g.type          = q4::T_Q8_0;
        mu.w_g.n_in          = E;
        mu.w_g.n_out         = NFF;
        mu.w_g.row_bytes     = rb_e;
        mu.w_g.expert_stride = rb_e * static_cast<uint64_t>(NFF);
        mu.w_u               = mu.w_g;
        mu.w_u.data          = dwu.cu8();
        dp.ops->ik2_ext(dp.l, mu);

        q4a_ik2 md{};
        md.op                = q4_ik2_moe_down_grouped;
        md.T                 = T;
        md.E                 = E;
        md.n_ff              = NFF;
        md.n_expert          = NE;
        md.k_used            = K;
        md.x                 = dhid.cf32();
        md.aux_ptr           = dmeta.ptr;
        md.wts               = dwts.cf32();
        md.out               = dslot.f32();
        md.w_d.data          = dwd.cu8();
        md.w_d.type          = q4::T_Q8_0;
        md.w_d.n_in          = NFF;
        md.w_d.n_out         = E;
        md.w_d.row_bytes     = rb_nff;
        md.w_d.expert_stride = rb_nff * static_cast<uint64_t>(E);
        dp.ops->ik2_ext(dp.l, md);

        q4a_ik2 mr{};
        mr.op     = q4_ik2_moe_reduce_conv;
        mr.T      = T;
        mr.E      = E;
        mr.k_used = K;
        mr.taps   = 0;
        mr.x      = dslot.cf32();
        mr.out    = dout.f32();
        dp.ops->ik2_ext(dp.l, mr);

        auto got = dp.download<float>(dout, ref_out.size());
        auto st  = compare_f32(got, ref_out);
        require(st.cosine > 0.999999 && st.max_abs < 1e-4, "ik2.moe_grouped Q8_0 parity");
        print_parity("ik2.moe_grouped(Q8_0)", st);
    }
}

// -----------------------------------------------------------------------------
// Hook 2: nc_ext
// -----------------------------------------------------------------------------
void test_nc_ext(DevPool & dp) {
    std::cout << "--- Hook 2: nc_ext ---\n";

    // 2a. wide_init + wide_write + wide_read + sq_relu_clamp
    {
        const int32_t T = 2, WR = 3, E = 64;
        auto          x     = make_vec(T * E, 301, 0.8f);
        auto          delta = make_vec(T * E, 302, 0.4f);
        auto          wret  = make_vec(WR, 303, 0.5f);
        auto          wwrt  = make_vec(WR, 304, 0.5f);
        auto          wrd   = make_vec(WR, 305, 0.5f);
        const float   mf    = 0.1f;

        std::vector<float> ref_st(T * WR * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t s = 0; s < WR; ++s) {
                const float r = 1.0f - mf * q4x_sigmoid(-wret[s]);
                const float w = 2.0f * q4x_sigmoid(wwrt[s]);
                for (int32_t e = 0; e < E; ++e) {
                    ref_st[(t * WR + s) * E + e] = r * x[t * E + e] + w * delta[t * E + e];
                }
            }
        }
        std::vector<float> ref_out(T * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t e = 0; e < E; ++e) {
                float acc = 0.0f;
                for (int32_t s = 0; s < WR; ++s) {
                    acc += q4x_sigmoid(wrd[s]) * ref_st[(t * WR + s) * E + e];
                }
                const float c = 16.0f;
                if (acc > 0.0f) {
                    const float u = c * std::tanh(acc / c);
                    ref_out[t * E + e] = u * u;
                }
            }
        }

        auto dx = dp.upload(x), dd = dp.upload(delta), dwr = dp.upload(wret), dww = dp.upload(wwrt),
             drd = dp.upload(wrd);
        auto dst = dp.alloc_bytes(ref_st.size() * sizeof(float));
        auto dr  = dp.alloc_bytes(ref_out.size() * sizeof(float));
        auto do2 = dp.alloc_bytes(ref_out.size() * sizeof(float));

        q4a_nc a{};
        a.op    = q4_nc_wide_init;
        a.T     = T;
        a.WR    = WR;
        a.E     = E;
        a.x     = dx.cf32();
        a.state = dst.f32();
        dp.ops->nc_ext(dp.l, a);

        a.op         = q4_nc_wide_write;
        a.x2         = dd.cf32();
        a.w          = dwr.cf32();
        a.w2         = dww.cf32();
        a.max_forget = mf;
        dp.ops->nc_ext(dp.l, a);

        a.op  = q4_nc_wide_read;
        a.w   = drd.cf32();
        a.out = dr.f32();
        dp.ops->nc_ext(dp.l, a);

        a.op          = q4_nc_sq_relu_clamp;
        a.x           = dr.cf32();
        a.out         = do2.f32();
        a.clamp_scale = 16.0f;
        dp.ops->nc_ext(dp.l, a);

        auto got = dp.download<float>(do2, ref_out.size());
        auto st  = compare_f32(got, ref_out);
        require(st.cosine > 0.999999 && st.max_abs < 1e-5, "nc.wide+sq_relu parity");
        print_parity("nc.wide+sq_relu", st);
    }

    // 2b. moe_route + moe_w1_sqrelu + moe_w2_accum (Q8_0)
    {
        const int32_t T = 2, E = 64, NFF = 32, NE = 16, K = 4;
        auto          x      = make_vec(T * E, 311, 0.5f);
        auto          logits = make_vec(T * NE, 312, 2.0f);
        auto          bias   = make_vec(NE, 313, 0.2f);
        const float   rscale = 3.16f;
        std::vector<uint8_t> w1_q8, w2_q8;
        std::vector<float>   w1_deq, w2_deq;
        make_q8_matrix(NE * NFF, E, 314, w1_q8, w1_deq);
        make_q8_matrix(NE * E, NFF, 315, w2_q8, w2_deq);

        std::vector<int32_t> ref_idx(T * K, 0);
        std::vector<float>   ref_wt(T * K, 0.0f);
        std::vector<float>   ref_out(T * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            std::vector<float> prob(NE), sc(NE);
            for (int32_t e = 0; e < NE; ++e) {
                prob[e] = q4x_sigmoid(logits[t * NE + e]);
                sc[e]   = prob[e] + bias[e];
            }
            float sum = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                int32_t best = 0;
                float   bv   = -1e38f;
                for (int32_t e = 0; e < NE; ++e) {
                    if (sc[e] > bv) {
                        bv   = sc[e];
                        best = e;
                    }
                }
                sc[best]          = -1e38f;
                ref_idx[t * K + k] = best;
                ref_wt[t * K + k]  = prob[best];
                sum += prob[best];
            }
            const float inv = (sum > 1e-20f) ? (rscale / sum) : 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                ref_wt[t * K + k] *= inv;
                const int32_t ex = ref_idx[t * K + k];
                std::vector<float> h(NFF, 0.0f);
                for (int32_t r = 0; r < NFF; ++r) {
                    double s = 0.0;
                    for (int32_t c = 0; c < E; ++c) s += static_cast<double>(w1_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                    const float fv = static_cast<float>(s);
                    h[r]           = (fv > 0.0f) ? (fv * fv) : 0.0f;
                }
                for (int32_t r = 0; r < E; ++r) {
                    double s = 0.0;
                    for (int32_t c = 0; c < NFF; ++c) s += static_cast<double>(w2_deq[(ex * E + r) * NFF + c]) * h[c];
                    ref_out[t * E + r] += ref_wt[t * K + k] * static_cast<float>(s);
                }
            }
        }

        auto dx = dp.upload(x), dl = dp.upload(logits), db = dp.upload(bias);
        auto dw1 = dp.upload(w1_q8), dw2 = dp.upload(w2_q8);
        auto didx = dp.alloc_bytes(ref_idx.size() * sizeof(int32_t));
        auto dwt  = dp.alloc_bytes(ref_wt.size() * sizeof(float));
        auto dhid = dp.alloc_bytes(static_cast<size_t>(T * K * NFF) * sizeof(float));
        auto dout = dp.alloc_bytes(ref_out.size() * sizeof(float));

        q4a_nc rt{};
        rt.op           = q4_nc_moe_route;
        rt.T            = T;
        rt.n_expert     = NE;
        rt.top_k        = K;
        rt.mode         = 0;
        rt.routed_scale = rscale;
        rt.x            = dl.cf32();
        rt.x2           = db.cf32();
        rt.sel_idx      = didx.i32();
        rt.scores       = dwt.f32();
        dp.ops->nc_ext(dp.l, rt);

        const uint64_t rb_e   = q4::row_bytes(q4::T_Q8_0, E);
        const uint64_t rb_nff = q4::row_bytes(q4::T_Q8_0, NFF);
        q4a_nc         m1{};
        m1.op                = q4_nc_moe_w1_sqrelu;
        m1.T                 = T;
        m1.top_k             = K;
        m1.n_expert          = NE;
        m1.clamp_scale       = 0.0f;
        m1.x                 = dx.cf32();
        m1.sel_idx           = didx.i32();
        m1.out               = dhid.f32();
        m1.w_d.data          = dw1.cu8();
        m1.w_d.type          = q4::T_Q8_0;
        m1.w_d.n_in          = E;
        m1.w_d.n_out         = NFF;
        m1.w_d.row_bytes     = rb_e;
        m1.w_d.expert_stride = rb_e * static_cast<uint64_t>(NFF);
        m1.w_d.scale         = 1.0f;
        dp.ops->nc_ext(dp.l, m1);

        q4a_nc m2{};
        m2.op                = q4_nc_moe_w2_accum;
        m2.T                 = T;
        m2.top_k             = K;
        m2.n_expert          = NE;
        m2.x                 = dhid.cf32();
        m2.sel_idx           = didx.i32();
        m2.scores            = dwt.f32();
        m2.out               = dout.f32();
        m2.w_d.data          = dw2.cu8();
        m2.w_d.type          = q4::T_Q8_0;
        m2.w_d.n_in          = NFF;
        m2.w_d.n_out         = E;
        m2.w_d.row_bytes     = rb_nff;
        m2.w_d.expert_stride = rb_nff * static_cast<uint64_t>(E);
        m2.w_d.scale         = 1.0f;
        dp.ops->nc_ext(dp.l, m2);

        auto got_idx = dp.download<int32_t>(didx, ref_idx.size());
        auto got_out = dp.download<float>(dout, ref_out.size());
        require(got_idx == ref_idx, "nc.moe_route indices mismatch");
        auto st = compare_f32(got_out, ref_out);
        require(st.cosine > 0.999999 && st.max_abs < 1e-4, "nc.moe_w1_w2 Q8_0 parity");
        print_parity("nc.moe_route+w1+w2(Q8_0)", st);
    }

    // 2c. v1.2.43 native SYCL ops (seal4 pack/unpack/dot, q8_float_gemv, dhead_put_q8)
    {
        const int32_t NR = 16, D = 128;
        auto src_f32 = make_vec(static_cast<size_t>(NR) * static_cast<size_t>(D), 2201, 0.75f);
        auto q_f32   = make_vec(static_cast<size_t>(D), 2202, 0.5f);
        const size_t q4_bytes = static_cast<size_t>(NR) * static_cast<size_t>(D / 32) * 18u;
        auto d_src = dp.upload(src_f32);
        auto d_q   = dp.upload(q_f32);
        auto d_q4  = dp.alloc_bytes(q4_bytes);
        auto d_unp = dp.alloc_bytes(src_f32.size() * sizeof(float));
        auto d_sc  = dp.alloc_bytes(static_cast<size_t>(NR) * sizeof(float));

        q4a_nc pk{};
        pk.op  = q4_nc_seal4_pack;
        pk.T   = NR;
        pk.D   = D;
        pk.x   = d_src.cf32();
        pk.out = reinterpret_cast<float *>(d_q4.ptr);
        dp.ops->nc_ext(dp.l, pk);

        q4a_nc up{};
        up.op  = q4_nc_seal4_unpack;
        up.T   = NR;
        up.D   = D;
        up.x   = reinterpret_cast<const float *>(d_q4.ptr);
        up.out = d_unp.f32();
        dp.ops->nc_ext(dp.l, up);

        q4a_nc dt{};
        dt.op         = q4_nc_seal4_dot;
        dt.kv_cap     = NR;
        dt.D          = D;
        dt.attn_scale = 0.25f;
        dt.x          = d_q.cf32();
        dt.x2         = reinterpret_cast<const float *>(d_q4.ptr);
        dt.scores     = d_sc.f32();
        dp.ops->nc_ext(dp.l, dt);

        auto got_unp = dp.download<float>(d_unp, src_f32.size());
        auto got_sc  = dp.download<float>(d_sc, static_cast<size_t>(NR));
        auto st_up   = compare_f32(got_unp, src_f32);
        require(st_up.cosine > 0.995, "nc.seal4 pack/unpack cosine too low");
        std::vector<float> ref_sc(static_cast<size_t>(NR), 0.0f);
        for (int32_t r = 0; r < NR; ++r) {
            double acc = 0.0;
            for (int32_t c = 0; c < D; ++c) {
                acc += static_cast<double>(q_f32[static_cast<size_t>(c)]) *
                       static_cast<double>(got_unp[static_cast<size_t>(r * D + c)]);
            }
            ref_sc[static_cast<size_t>(r)] = static_cast<float>(acc * 0.25);
        }
        auto st_dot = compare_f32(got_sc, ref_sc);
        require(st_dot.cosine > 0.999999 && st_dot.max_abs < 1e-5, "nc.seal4_dot parity");
        print_parity("nc.seal4(pack+unpack+dot)", st_dot);

        // q8_float_gemv (T=4, n_out=64, n_in=128)
        const int32_t TG = 4, NOUT = 64, NIN = 128;
        auto xg = make_vec(static_cast<size_t>(TG * NIN), 2203, 0.5f);
        std::vector<uint8_t> wg_q8;
        std::vector<float>   wg_deq;
        make_q8_matrix(NOUT, NIN, 2204, wg_q8, wg_deq);
        std::vector<float> ref_yg(static_cast<size_t>(TG * NOUT), 0.0f);
        for (int32_t t = 0; t < TG; ++t) {
            for (int32_t r = 0; r < NOUT; ++r) {
                double s = 0.0;
                for (int32_t c = 0; c < NIN; ++c) {
                    s += static_cast<double>(wg_deq[static_cast<size_t>(r * NIN + c)]) *
                         static_cast<double>(xg[static_cast<size_t>(t * NIN + c)]);
                }
                ref_yg[static_cast<size_t>(t * NOUT + r)] = static_cast<float>(s);
            }
        }
        auto dxg = dp.upload(xg), dwg = dp.upload(wg_q8);
        auto dyg = dp.alloc_bytes(ref_yg.size() * sizeof(float));
        q4a_nc qg{};
        qg.op  = q4_nc_q8_float_gemv;
        qg.T   = TG;
        qg.E   = NOUT;
        qg.D   = NIN;
        qg.w   = reinterpret_cast<const float *>(dwg.ptr);
        qg.x   = dxg.cf32();
        qg.out = dyg.f32();
        dp.ops->nc_ext(dp.l, qg);
        auto got_yg = dp.download<float>(dyg, ref_yg.size());
        auto st_qg  = compare_f32(got_yg, ref_yg);
        require(st_qg.cosine > 0.999999 && st_qg.max_abs < 1e-4, "nc.q8_float_gemv parity");
        print_parity("nc.q8_float_gemv(T=4)", st_qg);

        // dhead_put_q8 (k_vocab=8, dim=128)
        const std::vector<int32_t> picks = {3, 17, 0, 63, 12, 41, 7, 55};
        auto dpicks = dp.upload(picks);
        auto ddhead = dp.alloc_bytes(picks.size() * static_cast<size_t>(NIN) * sizeof(uint16_t));
        q4a_nc dh{};
        dh.op      = q4_nc_dhead_put_q8;
        dh.E       = static_cast<int32_t>(picks.size());
        dh.D       = NIN;
        dh.w       = reinterpret_cast<const float *>(dwg.ptr);
        dh.sel_idx = dpicks.i32();
        dh.out     = reinterpret_cast<float *>(ddhead.ptr);
        dp.ops->nc_ext(dp.l, dh);
        auto got_bf16 = dp.download<uint16_t>(ddhead, picks.size() * static_cast<size_t>(NIN));
        std::vector<float> got_dh(got_bf16.size()), ref_dh(got_bf16.size());
        for (size_t i = 0; i < got_bf16.size(); ++i) {
            uint32_t u = static_cast<uint32_t>(got_bf16[i]) << 16;
            std::memcpy(&got_dh[i], &u, 4);
        }
        for (size_t k = 0; k < picks.size(); ++k) {
            const int32_t row = picks[k];
            for (int32_t c = 0; c < NIN; ++c) {
                const float f = wg_deq[static_cast<size_t>(row * NIN + c)];
                uint32_t u = 0;
                std::memcpy(&u, &f, 4);
                const uint32_t rne = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                std::memcpy(&ref_dh[k * static_cast<size_t>(NIN) + static_cast<size_t>(c)], &rne, 4);
            }
        }
        auto st_dh = compare_f32(got_dh, ref_dh);
        require(st_dh.cosine > 0.999999 && st_dh.max_abs == 0.0, "nc.dhead_put_q8 bit-exact parity");
        print_parity("nc.dhead_put_q8(bit-exact)", st_dh);
    }

    // 2d. SG16 MoE w1+w2 across official Maya GGUF IQ/K-quant & MXFP4 formats (mode.fast=1)
    {
        q4_launch fl = dp.l;
        fl.mode.fast = 1;
        struct MoECase {
            const char * name;
            uint32_t     type;
        };
        const MoECase cases[] = {
            {"MXFP4", q4::T_MXFP4}, {"IQ3_S", q4::T_IQ3_S},   {"IQ2_S", q4::T_IQ2_S},
            {"IQ3_XXS", q4::T_IQ3_XXS}, {"IQ4_XS", q4::T_IQ4_XS}, {"Q4_K", q4::T_Q4_K},
            {"Q5_K", q4::T_Q5_K},   {"Q6_K", q4::T_Q6_K},
        };
        const int32_t T = 2, E = 256, NFF = 256, NE = 4, K = 2;
        auto x = make_vec(static_cast<size_t>(T * E), 2301, 0.25f);
        const std::vector<int32_t> sel = {0, 3, 1, 2};
        const std::vector<float>   wts = {0.6f, 0.4f, 0.35f, 0.65f};
        auto dx = dp.upload(x), dsel = dp.upload(sel), dwts = dp.upload(wts);
        auto dhid = dp.alloc_bytes(static_cast<size_t>(T * K * NFF) * sizeof(float));
        auto dout = dp.alloc_bytes(static_cast<size_t>(T * E) * sizeof(float));

        for (const MoECase & c : cases) {
            const q4::type_info * ti = q4::get_type_info(c.type);
            const uint64_t rb_e   = q4::row_bytes(c.type, E);
            const uint64_t rb_nff = q4::row_bytes(c.type, NFF);
            auto make_raw = [&](uint64_t rows, uint64_t rb, uint64_t seed) {
                std::vector<uint8_t> buf(static_cast<size_t>(rows * rb));
                for (size_t i = 0; i < buf.size(); ++i) {
                    buf[i] = static_cast<uint8_t>((seed * 1315423911ull + i * 2654435761ull) >> 24);
                }
                const uint16_t d16 = q4::fp32_to_fp16(0.002f);
                const size_t   nb  = buf.size() / static_cast<size_t>(ti->bytes);
                for (size_t b = 0; b < nb; ++b) {
                    uint8_t * p = buf.data() + b * static_cast<size_t>(ti->bytes);
                    if (c.type == q4::T_MXFP4) {
                        p[0] = static_cast<uint8_t>(118 + (b % 7));
                    } else if (c.type == q4::T_Q6_K) {
                        p[208] = static_cast<uint8_t>(d16 & 0xffu);
                        p[209] = static_cast<uint8_t>(d16 >> 8);
                    } else if (c.type == q4::T_Q4_K || c.type == q4::T_Q5_K) {
                        p[0] = p[2] = static_cast<uint8_t>(d16 & 0xffu);
                        p[1] = p[3] = static_cast<uint8_t>(d16 >> 8);
                    } else {
                        p[0] = static_cast<uint8_t>(d16 & 0xffu);
                        p[1] = static_cast<uint8_t>(d16 >> 8);
                    }
                }
                return buf;
            };
            auto w1 = make_raw(static_cast<uint64_t>(NE) * static_cast<uint64_t>(NFF), rb_e, 3100 + c.type);
            auto w2 = make_raw(static_cast<uint64_t>(NE) * static_cast<uint64_t>(E), rb_nff, 4100 + c.type);
            auto dw1 = dp.upload(w1), dw2 = dp.upload(w2);

            q4a_nc m1{};
            m1.op                = q4_nc_moe_w1_sqrelu;
            m1.T                 = T;
            m1.top_k             = K;
            m1.n_expert          = NE;
            m1.clamp_scale       = 16.0f;
            m1.x                 = dx.cf32();
            m1.sel_idx           = dsel.i32();
            m1.out               = dhid.f32();
            m1.w_d.data          = dw1.cu8();
            m1.w_d.type          = c.type;
            m1.w_d.n_in          = E;
            m1.w_d.n_out         = NFF;
            m1.w_d.row_bytes     = rb_e;
            m1.w_d.expert_stride = rb_e * static_cast<uint64_t>(NFF);
            m1.w_d.scale         = 1.0f;
            dp.ops->nc_ext(fl, m1);

            q4a_nc m2{};
            m2.op                = q4_nc_moe_w2_accum;
            m2.T                 = T;
            m2.top_k             = K;
            m2.n_expert          = NE;
            m2.x                 = dhid.cf32();
            m2.sel_idx           = dsel.i32();
            m2.scores            = dwts.f32();
            m2.out               = dout.f32();
            m2.w_d.data          = dw2.cu8();
            m2.w_d.type          = c.type;
            m2.w_d.n_in          = NFF;
            m2.w_d.n_out         = E;
            m2.w_d.row_bytes     = rb_nff;
            m2.w_d.expert_stride = rb_nff * static_cast<uint64_t>(E);
            m2.w_d.scale         = 1.0f;
            dp.ops->nc_ext(fl, m2);

            auto got_out = dp.download<float>(dout, static_cast<size_t>(T * E));
            std::vector<float> ref_out(static_cast<size_t>(T * E), 0.0f);
            std::vector<float> row_e(static_cast<size_t>(E)), row_nff(static_cast<size_t>(NFF)), hid(static_cast<size_t>(NFF));
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < K; ++k) {
                    const int32_t e = sel[static_cast<size_t>(t * K + k)];
                    const float   w = wts[static_cast<size_t>(t * K + k)];
                    const uint8_t * b1 = w1.data() + static_cast<size_t>(e) * static_cast<size_t>(NFF) * rb_e;
                    const uint8_t * b2 = w2.data() + static_cast<size_t>(e) * static_cast<size_t>(E) * rb_nff;
                    for (int32_t r = 0; r < NFF; ++r) {
                        q4::dequantize_row(c.type, b1 + static_cast<size_t>(r) * rb_e, row_e.data(), E);
                        double s = 0.0;
                        for (int32_t j = 0; j < E; ++j) s += static_cast<double>(row_e[j]) * static_cast<double>(x[static_cast<size_t>(t * E + j)]);
                        double y = 0.0;
                        if (s > 0.0) {
                            const double u = 16.0 * std::tanh(s / 16.0);
                            y = u * u;
                        }
                        hid[static_cast<size_t>(r)] = static_cast<float>(y);
                    }
                    for (int32_t r = 0; r < E; ++r) {
                        q4::dequantize_row(c.type, b2 + static_cast<size_t>(r) * rb_nff, row_nff.data(), NFF);
                        double s = 0.0;
                        for (int32_t j = 0; j < NFF; ++j) s += static_cast<double>(row_nff[j]) * static_cast<double>(hid[j]);
                        ref_out[static_cast<size_t>(t * E + r)] += w * static_cast<float>(s);
                    }
                }
            }
            auto st = compare_f32(got_out, ref_out);
            print_parity(std::string("nc.moe_sg16(") + c.name + ")", st);
            require(st.cosine > 0.999999 && st.max_abs < 2e-3, std::string("nc.moe_sg16 ") + c.name + " parity");
        }

        // Quick NemoChonk-shape (768->4096->768, k=10, T=1) generic vs SG16 timing on live Arc GPU
        const int32_t BE = 768, BNFF = 4096, BNE = 16, BK = 10;
        auto bx = make_vec(static_cast<size_t>(BE), 2501, 0.2f);
        std::vector<int32_t> bsel(static_cast<size_t>(BK));
        std::vector<float>   bwts(static_cast<size_t>(BK), 0.1f);
        for (int32_t k = 0; k < BK; ++k) bsel[static_cast<size_t>(k)] = k;
        auto dbx = dp.upload(bx), dbsel = dp.upload(bsel), dbwts = dp.upload(bwts);
        auto dbhid = dp.alloc_bytes(static_cast<size_t>(BK * BNFF) * sizeof(float));
        auto dbout = dp.alloc_bytes(static_cast<size_t>(BE) * sizeof(float));
        const MoECase bcases[] = {{"MXFP4", q4::T_MXFP4}, {"IQ3_S", q4::T_IQ3_S}, {"IQ2_S", q4::T_IQ2_S}, {"Q4_K", q4::T_Q4_K}};
        for (const MoECase & bc : bcases) {
            const uint64_t rbe = q4::row_bytes(bc.type, BE);
            const uint64_t rbf = q4::row_bytes(bc.type, BNFF);
            auto dw1 = dp.alloc_bytes(static_cast<size_t>(BNE) * static_cast<size_t>(BNFF) * static_cast<size_t>(rbe));
            auto dw2 = dp.alloc_bytes(static_cast<size_t>(BNE) * static_cast<size_t>(BE) * static_cast<size_t>(rbf));
            q4a_nc m1{};
            m1.op = q4_nc_moe_w1_sqrelu; m1.T = 1; m1.top_k = BK; m1.n_expert = BNE; m1.clamp_scale = 16.0f;
            m1.x = dbx.cf32(); m1.sel_idx = dbsel.i32(); m1.out = dbhid.f32();
            m1.w_d.data = dw1.cu8(); m1.w_d.type = bc.type; m1.w_d.n_in = BE; m1.w_d.n_out = BNFF;
            m1.w_d.row_bytes = rbe; m1.w_d.expert_stride = rbe * static_cast<uint64_t>(BNFF); m1.w_d.scale = 1.0f;
            q4a_nc m2{};
            m2.op = q4_nc_moe_w2_accum; m2.T = 1; m2.top_k = BK; m2.n_expert = BNE;
            m2.x = dbhid.cf32(); m2.sel_idx = dbsel.i32(); m2.scores = dbwts.f32(); m2.out = dbout.f32();
            m2.w_d.data = dw2.cu8(); m2.w_d.type = bc.type; m2.w_d.n_in = BNFF; m2.w_d.n_out = BE;
            m2.w_d.row_bytes = rbf; m2.w_d.expert_stride = rbf * static_cast<uint64_t>(BE); m2.w_d.scale = 1.0f;
            auto bench = [&](const q4_launch & ln) {
                for (int i = 0; i < 4; ++i) { dp.ops->nc_ext(ln, m1); dp.ops->nc_ext(ln, m2); }
                dp.ops->sync(ln);
                const auto t0 = std::chrono::steady_clock::now();
                constexpr int N = 12;
                for (int i = 0; i < N; ++i) { dp.ops->nc_ext(ln, m1); dp.ops->nc_ext(ln, m2); }
                dp.ops->sync(ln);
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
            };
            const double us_gen  = bench(dp.l);
            const double us_sg16 = bench(fl);
            std::printf("  [BENCH] nc.moe(%-5s 768->4096 k=10 T=1): generic=%7.1f us  sg16=%7.1f us  speedup=%.2fx\n",
                        bc.name, us_gen, us_sg16, us_gen / us_sg16);
        }
    }

    // 2e. Fast SYCL dsa_score + dsa_topk (N=4096, K=2048, IH=4, ID=128, mode.fast=1)
    {
        q4_launch fl = dp.l;
        fl.mode.fast = 1;
        const int32_t T = 1, IH = 4, ID = 128, N = 4096, K = 2048;
        auto q_idx = make_vec(static_cast<size_t>(T * IH * ID), 2401, 0.3f);
        auto k_idx = make_vec(static_cast<size_t>(N * ID), 2402, 0.3f);
        auto iw    = make_vec(static_cast<size_t>(T * IH), 2403, 0.5f);
        auto dq = dp.upload(q_idx), dk = dp.upload(k_idx), diw = dp.upload(iw);
        auto dsc = dp.alloc_bytes(static_cast<size_t>(N) * sizeof(float));
        auto dtk = dp.alloc_bytes(static_cast<size_t>(K) * sizeof(int32_t));
        const float sc = 1.0f / (std::sqrt(static_cast<float>(ID)) * std::sqrt(static_cast<float>(IH)));

        q4a_nc ds{};
        ds.op = q4_nc_dsa_score; ds.T = T; ds.pos0 = N - 1; ds.kv_cap = N; ds.mode = 0;
        ds.IH = IH; ds.ID = ID; ds.attn_scale = sc;
        ds.x4 = diw.cf32(); ds.x5 = dq.cf32(); ds.x6 = dk.cf32(); ds.scores = dsc.f32();
        dp.ops->nc_ext(fl, ds);

        q4a_nc tk{};
        tk.op = q4_nc_dsa_topk; tk.T = T; tk.pos0 = N - 1; tk.kv_cap = N; tk.top_k = K;
        tk.scores = dsc.f32(); tk.sel_idx = dtk.i32();
        dp.ops->nc_ext(fl, tk);

        auto got_sc = dp.download<float>(dsc, static_cast<size_t>(N));
        auto got_tk = dp.download<int32_t>(dtk, static_cast<size_t>(K));
        std::vector<float> ref_sc(static_cast<size_t>(N), 0.0f);
        for (int32_t j = 0; j < N; ++j) {
            double tot = 0.0;
            for (int32_t h = 0; h < IH; ++h) {
                double d = 0.0;
                for (int32_t c = 0; c < ID; ++c) {
                    d += static_cast<double>(q_idx[static_cast<size_t>(h * ID + c)]) *
                         static_cast<double>(k_idx[static_cast<size_t>(j * ID + c)]);
                }
                const double r = (d * sc > 0.0) ? (d * sc) : 0.0;
                tot += static_cast<double>(iw[static_cast<size_t>(h)]) * r;
            }
            ref_sc[static_cast<size_t>(j)] = static_cast<float>(tot);
        }
        auto st_ds = compare_f32(got_sc, ref_sc);
        require(st_ds.cosine > 0.999999 && st_ds.max_abs < 1e-4, "nc.dsa_score_fast parity");
        std::vector<int32_t> ref_ord(static_cast<size_t>(N));
        for (int32_t j = 0; j < N; ++j) ref_ord[static_cast<size_t>(j)] = j;
        std::partial_sort(ref_ord.begin(), ref_ord.begin() + K, ref_ord.end(), [&](int32_t a, int32_t b) {
            if (got_sc[static_cast<size_t>(a)] != got_sc[static_cast<size_t>(b)]) {
                return got_sc[static_cast<size_t>(a)] > got_sc[static_cast<size_t>(b)];
            }
            return a < b;
        });
        ref_ord.resize(static_cast<size_t>(K));
        std::sort(ref_ord.begin(), ref_ord.end());
        auto got_sorted = got_tk;
        std::sort(got_sorted.begin(), got_sorted.end());
        require(got_sorted == ref_ord, "nc.dsa_topk_fast exact set mismatch");
        print_parity("nc.dsa_score+topk_fast(4K->2K)", st_ds);
    }
}

// -----------------------------------------------------------------------------
// Hook 3: glm53_ext
// -----------------------------------------------------------------------------
void test_glm53_ext(DevPool & dp) {
    std::cout << "--- Hook 3: glm53_ext ---\n";

    // 3a. moe_route (FP32 Kahan vs FP64 CPU reference) + moe_gu_clamp + moe_proj (Q8_0)
    {
        const int32_t T = 2, E = 64, NFF = 32, NE = 32, K = 4;
        auto          x      = make_vec(T * E, 401, 0.5f);
        auto          logits = make_vec(T * NE, 402, 2.0f);
        auto          bias   = make_vec(NE, 403, 0.25f);
        const float   rscale = 2.5f, clim = 10.0f;
        std::vector<uint8_t> wg, wu, wd;
        std::vector<float>   wg_deq, wu_deq, wd_deq;
        make_q8_matrix(NE * NFF, E, 404, wg, wg_deq);
        make_q8_matrix(NE * NFF, E, 405, wu, wu_deq);
        make_q8_matrix(NE * E, NFF, 406, wd, wd_deq);

        std::vector<int32_t> ref_idx(T * K, 0);
        std::vector<float>   ref_wt(T * K, 0.0f);
        std::vector<float>   ref_hid(T * K * NFF, 0.0f);
        auto                 xp = make_vec(T * NFF, 407, 0.5f);
        std::vector<float>   ref_proj(T * K * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            std::vector<float> prob(NE), sc(NE);
            for (int32_t e = 0; e < NE; ++e) {
                prob[e] = q4x_sigmoid(logits[t * NE + e]);
                sc[e]   = prob[e] + bias[e];
            }
            double wsum = 0.0;
            for (int32_t k = 0; k < K; ++k) {
                int32_t best = 0;
                float   bv   = -1e38f;
                for (int32_t e = 0; e < NE; ++e) {
                    if (sc[e] > bv) {
                        bv   = sc[e];
                        best = e;
                    }
                }
                sc[best]           = -1e38f;
                ref_idx[t * K + k] = best;
                ref_wt[t * K + k]  = prob[best];
                wsum += static_cast<double>(prob[best]);
            }
            const double denom = (wsum > 6.103515625e-5) ? wsum : 6.103515625e-5;
            for (int32_t k = 0; k < K; ++k) {
                ref_wt[t * K + k] =
                    static_cast<float>((static_cast<double>(ref_wt[t * K + k]) / denom) * static_cast<double>(rscale));
                const int32_t ex = ref_idx[t * K + k];
                for (int32_t r = 0; r < NFF; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int32_t c = 0; c < E; ++c) {
                        gv += static_cast<double>(wg_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                        uv += static_cast<double>(wu_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                    }
                    float gf                     = std::min(static_cast<float>(gv), clim);
                    float uf                     = std::max(-clim, std::min(static_cast<float>(uv), clim));
                    ref_hid[(t * K + k) * NFF + r] = q4x_silu(gf) * uf;
                }
                for (int32_t r = 0; r < E; ++r) {
                    double s = 0.0;
                    for (int32_t c = 0; c < NFF; ++c) s += static_cast<double>(wd_deq[(ex * E + r) * NFF + c]) * xp[t * NFF + c];
                    ref_proj[(t * K + k) * E + r] = static_cast<float>(s);
                }
            }
        }

        auto dx = dp.upload(x), dxp = dp.upload(xp), dl = dp.upload(logits), db = dp.upload(bias);
        auto dwg = dp.upload(wg), dwu = dp.upload(wu), dwd = dp.upload(wd);
        auto didx  = dp.alloc_bytes(ref_idx.size() * sizeof(int32_t));
        auto dwt   = dp.alloc_bytes(ref_wt.size() * sizeof(float));
        auto dhid  = dp.alloc_bytes(ref_hid.size() * sizeof(float));
        auto dproj = dp.alloc_bytes(ref_proj.size() * sizeof(float));

        q4a_glm53 rt{};
        rt.op           = q4_glm53_moe_route;
        rt.T            = T;
        rt.n_expert     = NE;
        rt.top_k        = K;
        rt.norm_w       = 1;
        rt.routed_scale = rscale;
        rt.x            = dl.cf32();
        rt.x2           = db.cf32();
        rt.sel_idx      = didx.i32();
        rt.scores       = dwt.f32();
        dp.ops->glm53_ext(dp.l, rt);

        const uint64_t rb_e   = q4::row_bytes(q4::T_Q8_0, E);
        const uint64_t rb_nff = q4::row_bytes(q4::T_Q8_0, NFF);
        q4a_glm53      gu{};
        gu.op                = q4_glm53_moe_gu_clamp;
        gu.T                 = T;
        gu.top_k             = K;
        gu.n_expert          = NE;
        gu.clamp_limit       = clim;
        gu.x                 = dx.cf32();
        gu.sel_idx           = didx.i32();
        gu.out               = dhid.f32();
        gu.w_g.data          = dwg.cu8();
        gu.w_g.type          = q4::T_Q8_0;
        gu.w_g.n_in          = E;
        gu.w_g.n_out         = NFF;
        gu.w_g.row_bytes     = rb_e;
        gu.w_g.expert_stride = rb_e * static_cast<uint64_t>(NFF);
        gu.w_g.scale         = 1.0f;
        gu.w_u               = gu.w_g;
        gu.w_u.data          = dwu.cu8();
        dp.ops->glm53_ext(dp.l, gu);

        q4a_glm53 pr{};
        pr.op                = q4_glm53_moe_proj;
        pr.T                 = T;
        pr.top_k             = K;
        pr.n_expert          = NE;
        pr.x                 = dxp.cf32();
        pr.sel_idx           = didx.i32();
        pr.out               = dproj.f32();
        pr.w_g.data          = dwd.cu8();
        pr.w_g.type          = q4::T_Q8_0;
        pr.w_g.n_in          = NFF;
        pr.w_g.n_out         = E;
        pr.w_g.row_bytes     = rb_nff;
        pr.w_g.expert_stride = rb_nff * static_cast<uint64_t>(E);
        pr.w_g.scale         = 1.0f;
        dp.ops->glm53_ext(dp.l, pr);

        auto got_idx  = dp.download<int32_t>(didx, ref_idx.size());
        auto got_wt   = dp.download<float>(dwt, ref_wt.size());
        auto got_hid  = dp.download<float>(dhid, ref_hid.size());
        auto got_proj = dp.download<float>(dproj, ref_proj.size());
        require(got_idx == ref_idx, "glm53.moe_route indices mismatch");
        auto sw = compare_f32(got_wt, ref_wt);
        auto sh = compare_f32(got_hid, ref_hid);
        auto sp = compare_f32(got_proj, ref_proj);
        require(sw.cosine > 0.999999 && sw.max_abs < 1e-5, "glm53.moe_route weights parity");
        require(sh.cosine > 0.999999 && sh.max_abs < 1e-4, "glm53.moe_gu_clamp parity");
        require(sp.cosine > 0.999999 && sp.max_abs < 1e-4, "glm53.moe_proj parity");
        print_parity("glm53.moe_route", sw);
        print_parity("glm53.moe_gu_clamp(Q8_0)", sh);
        print_parity("glm53.moe_proj(Q8_0)", sp);
    }

    // 3b. rms_norm + layer_norm
    {
        const int32_t T = 2, E = 64;
        auto          x = make_vec(T * E, 411, 1.5f);
        auto          w = make_vec(E, 412, 0.2f);
        auto          b = make_vec(E, 413, 0.1f);
        for (float & v : w) v += 1.0f;

        std::vector<float> ref_ln(T * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            double mean = 0.0;
            for (int32_t e = 0; e < E; ++e) mean += x[t * E + e];
            mean /= E;
            double var = 0.0;
            for (int32_t e = 0; e < E; ++e) {
                const double d = x[t * E + e] - mean;
                var += d * d;
            }
            const double inv = 1.0 / std::sqrt(var / E + 1e-5);
            for (int32_t e = 0; e < E; ++e) {
                ref_ln[t * E + e] = static_cast<float>((x[t * E + e] - mean) * inv * w[e] + b[e]);
            }
        }
        auto dx = dp.upload(x), dw = dp.upload(w), db = dp.upload(b);
        auto dout = dp.alloc_bytes(ref_ln.size() * sizeof(float));
        q4a_glm53 a{};
        a.op  = q4_glm53_layer_norm;
        a.T   = T;
        a.E   = E;
        a.eps = 1e-5f;
        a.x   = dx.cf32();
        a.w   = dw.cf32();
        a.w2  = db.cf32();
        a.out = dout.f32();
        dp.ops->glm53_ext(dp.l, a);
        auto got = dp.download<float>(dout, ref_ln.size());
        auto st  = compare_f32(got, ref_ln);
        require(st.cosine > 0.999999 && st.max_abs < 1e-5, "glm53.layer_norm parity");
        print_parity("glm53.layer_norm", st);
    }
}

// -----------------------------------------------------------------------------
// Hook 4: ds4_ext
// -----------------------------------------------------------------------------
void test_ds4_ext(DevPool & dp) {
    std::cout << "--- Hook 4: ds4_ext ---\n";

    // 4a. moe_route + moe_gu_clamp + moe_down (Q8_0)
    {
        const int32_t T = 2, E = 64, NFF = 32, NE = 16, K = 4;
        auto          x      = make_vec(T * E, 501, 0.5f);
        auto          logits = make_vec(T * NE, 502, 2.0f);
        auto          bias   = make_vec(NE, 503, 0.25f);
        const float   rscale = 1.5f, slim = 8.0f;
        std::vector<uint8_t> wg, wu, wd;
        std::vector<float>   wg_deq, wu_deq, wd_deq;
        make_q8_matrix(NE * NFF, E, 504, wg, wg_deq);
        make_q8_matrix(NE * NFF, E, 505, wu, wu_deq);
        make_q8_matrix(NE * E, NFF, 506, wd, wd_deq);

        std::vector<int32_t> ref_idx(T * K, 0);
        std::vector<float>   ref_wt(T * K, 0.0f);
        std::vector<float>   ref_out(T * E, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            std::vector<float> sc(NE), bs(NE);
            for (int32_t e = 0; e < NE; ++e) {
                const float l  = logits[t * NE + e];
                const float sp = (l > 20.0f) ? l : q4x_log1pf(q4x_expf(l));
                sc[e]          = std::sqrt(sp > 0.0f ? sp : 0.0f);
                bs[e]          = sc[e] + bias[e];
            }
            float sum = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                int32_t best = 0;
                float   bv   = -1e38f;
                for (int32_t e = 0; e < NE; ++e) {
                    if (bs[e] > bv) {
                        bv   = bs[e];
                        best = e;
                    }
                }
                bs[best]           = -1e38f;
                ref_idx[t * K + k] = best;
                ref_wt[t * K + k]  = sc[best];
                sum += sc[best];
            }
            const float inv = 1.0f / (sum + 1e-20f);
            for (int32_t k = 0; k < K; ++k) {
                ref_wt[t * K + k] = ref_wt[t * K + k] * inv * rscale;
                const int32_t ex  = ref_idx[t * K + k];
                std::vector<float> h(NFF, 0.0f);
                for (int32_t r = 0; r < NFF; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int32_t c = 0; c < E; ++c) {
                        gv += static_cast<double>(wg_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                        uv += static_cast<double>(wu_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                    }
                    float gf = std::min(static_cast<float>(gv), slim);
                    float uf = std::max(-slim, std::min(static_cast<float>(uv), slim));
                    h[r]     = q4x_silu(gf) * uf;
                }
                for (int32_t r = 0; r < E; ++r) {
                    double s = 0.0;
                    for (int32_t c = 0; c < NFF; ++c) s += static_cast<double>(wd_deq[(ex * E + r) * NFF + c]) * h[c];
                    ref_out[t * E + r] += ref_wt[t * K + k] * static_cast<float>(s);
                }
            }
        }

        auto dx = dp.upload(x), dl = dp.upload(logits), db = dp.upload(bias);
        auto dwg = dp.upload(wg), dwu = dp.upload(wu), dwd = dp.upload(wd);
        auto didx = dp.alloc_bytes(ref_idx.size() * sizeof(int32_t));
        auto dwt  = dp.alloc_bytes(ref_wt.size() * sizeof(float));
        auto dhid = dp.alloc_bytes(static_cast<size_t>(T * K * NFF) * sizeof(float));
        auto dout = dp.alloc_bytes(ref_out.size() * sizeof(float));

        q4a_ds4 rt{};
        rt.op          = q4_ds4_moe_route;
        rt.T           = T;
        rt.n_expert    = NE;
        rt.top_k       = K;
        rt.route_scale = rscale;
        rt.x           = dl.cf32();
        rt.x2          = db.cf32();
        rt.sel_out     = didx.i32();
        rt.scores      = dwt.f32();
        dp.ops->ds4_ext(dp.l, rt);

        const uint64_t rb_e   = q4::row_bytes(q4::T_Q8_0, E);
        const uint64_t rb_nff = q4::row_bytes(q4::T_Q8_0, NFF);
        q4a_ds4        gu{};
        gu.op                = q4_ds4_moe_gu_clamp;
        gu.T                 = T;
        gu.top_k             = K;
        gu.n_expert          = NE;
        gu.swiglu_lim        = slim;
        gu.x                 = dx.cf32();
        gu.sel_in            = didx.ci32();
        gu.out               = dhid.f32();
        gu.w_g.data          = dwg.cu8();
        gu.w_g.type          = q4::T_Q8_0;
        gu.w_g.n_in          = E;
        gu.w_g.n_out         = NFF;
        gu.w_g.row_bytes     = rb_e;
        gu.w_g.expert_stride = rb_e * static_cast<uint64_t>(NFF);
        gu.w_g.scale         = 1.0f;
        gu.w_u               = gu.w_g;
        gu.w_u.data          = dwu.cu8();
        dp.ops->ds4_ext(dp.l, gu);

        q4a_ds4 dn{};
        dn.op                = q4_ds4_moe_down;
        dn.T                 = T;
        dn.top_k             = K;
        dn.n_expert          = NE;
        dn.x                 = dhid.cf32();
        dn.sel_in            = didx.ci32();
        dn.scores            = dwt.f32();
        dn.out               = dout.f32();
        dn.w_g.data          = dwd.cu8();
        dn.w_g.type          = q4::T_Q8_0;
        dn.w_g.n_in          = NFF;
        dn.w_g.n_out         = E;
        dn.w_g.row_bytes     = rb_nff;
        dn.w_g.expert_stride = rb_nff * static_cast<uint64_t>(E);
        dn.w_g.scale         = 1.0f;
        dp.ops->ds4_ext(dp.l, dn);

        auto got_idx = dp.download<int32_t>(didx, ref_idx.size());
        auto got_out = dp.download<float>(dout, ref_out.size());
        require(got_idx == ref_idx, "ds4.moe_route indices mismatch");
        auto st = compare_f32(got_out, ref_out);
        require(st.cosine > 0.999999 && st.max_abs < 1e-4, "ds4.moe_route+gu+down parity");
        print_parity("ds4.moe_route+gu+down", st);
    }

    // 4b. swiglu_clamp + accum_add
    {
        const int32_t T = 2, E = 64;
        auto          g   = make_vec(T * E, 511, 12.0f);
        auto          u   = make_vec(T * E, 512, 12.0f);
        auto          dst = make_vec(T * E, 513, 1.0f);
        const float   lim = 6.0f, sc = 0.75f;
        std::vector<float> ref = dst;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float gf = std::min(g[i], lim);
            const float uf = std::max(-lim, std::min(u[i], lim));
            ref[i] += sc * (gf * q4x_sigmoid(gf) * uf);
        }
        auto dg = dp.upload(g), du = dp.upload(u), ddst = dp.upload(dst);
        auto dtmp = dp.alloc_bytes(ref.size() * sizeof(float));
        q4a_ds4 a{};
        a.op         = q4_ds4_swiglu_clamp;
        a.T          = T;
        a.E          = E;
        a.swiglu_lim = lim;
        a.x          = dg.cf32();
        a.x2         = du.cf32();
        a.out        = dtmp.f32();
        dp.ops->ds4_ext(dp.l, a);

        q4a_ds4 b{};
        b.op          = q4_ds4_accum_add;
        b.T           = T;
        b.E           = E;
        b.mode        = 0;
        b.route_scale = sc;
        b.x           = dtmp.cf32();
        b.out         = ddst.f32();
        dp.ops->ds4_ext(dp.l, b);

        auto got = dp.download<float>(ddst, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.999999 && st.max_abs < 1e-5, "ds4.swiglu+accum parity");
        print_parity("ds4.swiglu_clamp+accum", st);
    }

    // 4c. finish_vec RoPE 0-ULP bit-exact parity vs libm cosf/sinf across DS4 RoPE angles
    {
        const int32_t D = 64, RD = 64, PAIRS = RD / 2;
        const std::vector<int32_t> pos_list = {0, 1, 2, 3, 4, 5, 6, 7, 15, 63, 255, 4095, 65535, 262143};
        const int32_t              NV       = static_cast<int32_t>(pos_list.size());
        // Exact DS4 RoPE inverse frequencies (freq_base = 10000.0, rd = 64).
        std::vector<float> inv_freq(PAIRS);
        for (int32_t i = 0; i < PAIRS; ++i) {
            inv_freq[i] = static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(RD)));
        }
        // Feed (1, 0) per pair so finish_vec outputs (cos(ang), sin(ang)) directly.
        std::vector<float> x(static_cast<size_t>(NV) * static_cast<size_t>(D), 0.0f);
        for (int32_t v = 0; v < NV; ++v) {
            for (int32_t i = 0; i < PAIRS; ++i) {
                x[static_cast<size_t>(v) * D + 2 * i]     = 1.0f;
                x[static_cast<size_t>(v) * D + 2 * i + 1] = 0.0f;
            }
        }

        auto dx   = dp.upload(x);
        auto dw2  = dp.upload(inv_freq);
        auto dout = dp.alloc_bytes(x.size() * sizeof(float));

        uint32_t max_ulp  = 0u;
        size_t   mismatches = 0u;
        std::vector<float> ref(x.size(), 0.0f);
        std::vector<float> all_got(x.size(), 0.0f);

        for (int32_t v = 0; v < NV; ++v) {
            const int32_t pos = pos_list[static_cast<size_t>(v)];
            q4a_ds4       fv{};
            fv.op       = q4_ds4_finish_vec;
            fv.n_vec    = 1;
            fv.D        = D;
            fv.rd       = RD;
            fv.vpp      = 1;
            fv.pos0     = pos;
            fv.pos_step = 1;
            fv.x        = dx.cf32() + static_cast<size_t>(v) * D;
            fv.w2       = dw2.cf32();
            fv.out      = dout.f32() + static_cast<size_t>(v) * D;
            dp.ops->ds4_ext(dp.l, fv);

            for (int32_t i = 0; i < PAIRS; ++i) {
                const float ang = static_cast<float>(pos) * inv_freq[static_cast<size_t>(i)];
                ref[static_cast<size_t>(v) * D + 2 * i]     = static_cast<float>(std::cos(static_cast<double>(ang)));
                ref[static_cast<size_t>(v) * D + 2 * i + 1] = static_cast<float>(std::sin(static_cast<double>(ang)));
            }
        }
        all_got = dp.download<float>(dout, ref.size());
        for (size_t idx = 0; idx < ref.size(); ++idx) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &all_got[idx], sizeof ua);
            std::memcpy(&ub, &ref[idx], sizeof ub);
            const uint32_t ulp = (ua >= ub) ? (ua - ub) : (ub - ua);
            if (ulp > max_ulp) max_ulp = ulp;
            if (ulp != 0u) ++mismatches;
        }
        auto st = compare_f32(all_got, ref);
        require(max_ulp == 0u && mismatches == 0u,
                "ds4.finish_vec RoPE trig ULP mismatch: max_ulp=" + std::to_string(max_ulp) +
                    " count=" + std::to_string(mismatches));
        print_parity("ds4.finish_vec(rope 0-ULP)", st);
    }

    // 4d. finish_vec full pipeline (RMSNorm + RoPE + FP8 E4M3 + BF16 round) vs CPU reference
    {
        const int32_t NV = 8, D = 128, RD = 64, PAIRS = RD / 2;
        auto          x = make_vec(static_cast<size_t>(NV) * D, 521, 1.5f);
        auto          w = make_vec(D, 522, 0.3f);
        for (float & v : w) v += 1.0f;
        std::vector<float> inv_freq(PAIRS);
        for (int32_t i = 0; i < PAIRS; ++i) {
            inv_freq[i] = static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(RD)));
        }

        std::vector<float> ref(x.size(), 0.0f);
        for (int32_t v = 0; v < NV; ++v) {
            std::vector<float> buf(D);
            float              ss = 0.0f;
            for (int32_t e = 0; e < D; ++e) {
                buf[e] = x[static_cast<size_t>(v) * D + e];
                ss     = std::fma(buf[e], buf[e], ss);
            }
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-6f);
            for (int32_t e = 0; e < D; ++e) buf[e] = buf[e] * inv * w[e];
            const int32_t r0 = D - RD;
            for (int32_t i = 0; i < PAIRS; ++i) {
                const float ang = static_cast<float>(v) * inv_freq[i];
                const float c   = std::cos(ang);
                const float sn  = std::sin(ang);
                const float va  = buf[r0 + 2 * i];
                const float vb  = buf[r0 + 2 * i + 1];
                buf[r0 + 2 * i]     = std::fma(-vb, sn, va * c);
                buf[r0 + 2 * i + 1] = std::fma(va, sn, vb * c);
            }
            for (int32_t e = 0; e < D; ++e) ref[static_cast<size_t>(v) * D + e] = buf[e];
        }

        auto dx   = dp.upload(x);
        auto dw   = dp.upload(w);
        auto dw2  = dp.upload(inv_freq);
        auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
        q4a_ds4 fv{};
        fv.op       = q4_ds4_finish_vec;
        fv.n_vec    = NV;
        fv.D        = D;
        fv.rd       = RD;
        fv.vpp      = 1;
        fv.pos0     = 0;
        fv.pos_step = 1;
        fv.eps      = 1e-6f;
        fv.x        = dx.cf32();
        fv.w        = dw.cf32();
        fv.w2       = dw2.cf32();
        fv.out      = dout.f32();
        dp.ops->ds4_ext(dp.l, fv);

        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.9999999 && st.max_abs < 1e-5, "ds4.finish_vec norm+rope parity");
        print_parity("ds4.finish_vec(norm+rope)", st);
    }
}

// -----------------------------------------------------------------------------
// Hook 5: hy4_ext
// -----------------------------------------------------------------------------
void test_hy4_ext(DevPool & dp) {
    std::cout << "--- Hook 5: hy4_ext ---\n";

    // 5a. moe_route (FP32 Kahan vs FP64 CPU reference) + moe_gu_clamp (Q8_0) + head_mm (Q8_0)
    {
        const int32_t T = 2, E = 64, NFF = 32, NE = 32, K = 4;
        auto          x      = make_vec(T * E, 601, 0.5f);
        auto          logits = make_vec(T * NE, 602, 2.0f);
        auto          bias   = make_vec(NE, 603, 0.25f);
        const float   rscale = 3.998f, clim = 10.0f;
        std::vector<uint8_t> wg, wu;
        std::vector<float>   wg_deq, wu_deq;
        make_q8_matrix(NE * NFF, E, 604, wg, wg_deq);
        make_q8_matrix(NE * NFF, E, 605, wu, wu_deq);

        std::vector<int32_t> ref_idx(T * K, 0);
        std::vector<float>   ref_wt(T * K, 0.0f);
        std::vector<float>   ref_hid(T * K * NFF, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            std::vector<float> prob(NE), sc(NE);
            for (int32_t e = 0; e < NE; ++e) {
                prob[e] = q4x_sigmoid(logits[t * NE + e]);
                sc[e]   = prob[e] + bias[e];
            }
            double sum = 0.0;
            for (int32_t k = 0; k < K; ++k) {
                int32_t best = 0;
                float   bv   = -1e38f;
                for (int32_t e = 0; e < NE; ++e) {
                    if (sc[e] > bv) {
                        bv   = sc[e];
                        best = e;
                    }
                }
                sc[best]           = -1e38f;
                ref_idx[t * K + k] = best;
                ref_wt[t * K + k]  = prob[best];
                sum += static_cast<double>(prob[best]);
            }
            const double den = (sum > 6.103515625e-5) ? sum : 6.103515625e-5;
            for (int32_t k = 0; k < K; ++k) {
                ref_wt[t * K + k] =
                    static_cast<float>((static_cast<double>(ref_wt[t * K + k]) / den) * static_cast<double>(rscale));
                const int32_t ex = ref_idx[t * K + k];
                for (int32_t r = 0; r < NFF; ++r) {
                    double gv = 0.0, uv = 0.0;
                    for (int32_t c = 0; c < E; ++c) {
                        gv += static_cast<double>(wg_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                        uv += static_cast<double>(wu_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                    }
                    const float gf = std::min(static_cast<float>(gv), clim);
                    const float uf = std::max(-clim, std::min(static_cast<float>(uv), clim));
                    ref_hid[(t * K + k) * NFF + r] = q4x_silu(gf) * uf;
                }
            }
        }

        auto dx = dp.upload(x), dl = dp.upload(logits), db = dp.upload(bias);
        auto dwg = dp.upload(wg), dwu = dp.upload(wu);
        auto didx = dp.alloc_bytes(ref_idx.size() * sizeof(int32_t));
        auto dwt  = dp.alloc_bytes(ref_wt.size() * sizeof(float));
        auto dhid = dp.alloc_bytes(ref_hid.size() * sizeof(float));

        q4a_hy4 rt{};
        rt.op           = q4_hy4_moe_route;
        rt.T            = T;
        rt.n_expert     = NE;
        rt.top_k        = K;
        rt.norm_w       = 1;
        rt.routed_scale = rscale;
        rt.x            = dl.cf32();
        rt.w            = db.cf32();
        rt.sel_idx      = didx.i32();
        rt.out          = dwt.f32();
        dp.ops->hy4_ext(dp.l, rt);

        const uint64_t rb_e = q4::row_bytes(q4::T_Q8_0, E);
        q4a_hy4        gu{};
        gu.op                = q4_hy4_moe_gu_clamp;
        gu.T                 = T;
        gu.top_k             = K;
        gu.n_expert          = NE;
        gu.clamp_limit       = clim;
        gu.x                 = dx.cf32();
        gu.sel_idx           = didx.i32();
        gu.out               = dhid.f32();
        gu.w_g.data          = dwg.cu8();
        gu.w_g.type          = q4::T_Q8_0;
        gu.w_g.n_in          = E;
        gu.w_g.n_out         = NFF;
        gu.w_g.row_bytes     = rb_e;
        gu.w_g.expert_stride = rb_e * static_cast<uint64_t>(NFF);
        gu.w_g.scale         = 1.0f;
        gu.w_u               = gu.w_g;
        gu.w_u.data          = dwu.cu8();
        dp.ops->hy4_ext(dp.l, gu);

        auto got_idx = dp.download<int32_t>(didx, ref_idx.size());
        auto got_wt  = dp.download<float>(dwt, ref_wt.size());
        auto got_hid = dp.download<float>(dhid, ref_hid.size());
        require(got_idx == ref_idx, "hy4.moe_route indices mismatch");
        auto sw = compare_f32(got_wt, ref_wt);
        auto sh = compare_f32(got_hid, ref_hid);
        require(sw.cosine > 0.999999 && sw.max_abs < 1e-5, "hy4.moe_route weights parity");
        require(sh.cosine > 0.999999 && sh.max_abs < 1e-4, "hy4.moe_gu_clamp parity");
        print_parity("hy4.moe_route", sw);
        print_parity("hy4.moe_gu_clamp(Q8_0)", sh);
    }

    // 5b. rms_norm + sigmoid_mul + head_mm (Q8_0)
    {
        const int32_t T = 2, H = 4, IN = 32, OUT = 48;
        auto          x = make_vec(T * H * IN, 611, 0.5f);
        auto          g = make_vec(T * H * OUT, 612, 1.0f);
        std::vector<uint8_t> wh;
        std::vector<float>   wh_deq;
        make_q8_matrix(H * OUT, IN, 613, wh, wh_deq);

        std::vector<float> ref(T * H * OUT, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t h = 0; h < H; ++h) {
                for (int32_t r = 0; r < OUT; ++r) {
                    double s = 0.0;
                    for (int32_t c = 0; c < IN; ++c) {
                        s += static_cast<double>(wh_deq[(h * OUT + r) * IN + c]) * x[(t * H + h) * IN + c];
                    }
                    const size_t idx = static_cast<size_t>((t * H + h) * OUT + r);
                    ref[idx]         = static_cast<float>(s) * q4x_sigmoid(g[idx]);
                }
            }
        }

        auto dx = dp.upload(x), dg = dp.upload(g), dwh = dp.upload(wh);
        auto dout = dp.alloc_bytes(ref.size() * sizeof(float));

        const uint64_t rb_in = q4::row_bytes(q4::T_Q8_0, IN);
        q4a_hy4        hm{};
        hm.op                = q4_hy4_head_mm;
        hm.T                 = T;
        hm.H                 = H;
        hm.ldx_h             = IN;
        hm.ldy_h             = OUT;
        hm.x                 = dx.cf32();
        hm.out               = dout.f32();
        hm.w_g.data          = dwh.cu8();
        hm.w_g.type          = q4::T_Q8_0;
        hm.w_g.n_in          = IN;
        hm.w_g.n_out         = OUT;
        hm.w_g.row_bytes     = rb_in;
        hm.w_g.expert_stride = rb_in * static_cast<uint64_t>(OUT);
        hm.w_g.scale         = 1.0f;
        dp.ops->hy4_ext(dp.l, hm);

        q4a_hy4 sm{};
        sm.op  = q4_hy4_sigmoid_mul;
        sm.T   = T;
        sm.E   = H * OUT;
        sm.x   = dg.cf32();
        sm.out = dout.f32();
        dp.ops->hy4_ext(dp.l, sm);

        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.999999 && st.max_abs < 1e-4, "hy4.head_mm+sigmoid_mul parity");
        print_parity("hy4.head_mm+sigmoid_mul", st);
    }
    // 5c. P1.6: IK2 separate up pitch & out-of-range expert rejection
    {
        const int32_t T = 2, E = 64, NFF = 32, NE = 4, K = 2;
        auto x = make_vec(T * E, 701, 0.5f);
        std::vector<uint8_t> wg, wu;
        std::vector<float> wg_deq, wu_deq;
        make_q8_matrix(NE * NFF, E, 702, wg, wg_deq);
        // Pad up tensor row_bytes by +34 bytes (1 extra Q8_0 block) so w_u.row_bytes != w_g.row_bytes!
        const uint64_t rb_g = q4::row_bytes(q4::T_Q8_0, E);
        const uint64_t rb_u = rb_g + 34u;
        std::vector<uint8_t> wu_raw;
        make_q8_matrix(NE * NFF, E, 703, wu_raw, wu_deq);
        wu.assign(static_cast<size_t>(NE * NFF) * static_cast<size_t>(rb_u), 0u);
        for (int32_t r = 0; r < NE * NFF; ++r) {
            std::memcpy(wu.data() + static_cast<size_t>(r) * static_cast<size_t>(rb_u),
                        wu_raw.data() + static_cast<size_t>(r) * static_cast<size_t>(rb_g),
                        static_cast<size_t>(rb_g));
        }
        std::vector<int32_t> sel = {0, 2, 1, 3};
        std::vector<float> ref(static_cast<size_t>(T * K * NFF), 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t k = 0; k < K; ++k) {
                const int32_t ex = sel[static_cast<size_t>(t * K + k)];
                for (int32_t r = 0; r < NFF; ++r) {
                    double sg = 0.0, su = 0.0;
                    for (int32_t c = 0; c < E; ++c) {
                        sg += static_cast<double>(wg_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                        su += static_cast<double>(wu_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                    }
                    const float gv = static_cast<float>(sg);
                    const float uv = static_cast<float>(su);
                    const float gs = 4.0f * std::tanh(gv / 4.0f) * q4x_sigmoid(gv);
                    const float us = 4.0f * std::tanh(uv / 4.0f);
                    ref[static_cast<size_t>((t * K + k) * NFF + r)] = gs * us;
                }
            }
        }
        auto dx = dp.upload(x), dwg = dp.upload(wg), dwu = dp.upload(wu), dsel = dp.upload(sel);
        auto dmeta = dp.alloc_bytes(512 * sizeof(int32_t));
        auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
        q4a_ik2 mg{};
        mg.op       = q4_ik2_moe_group;
        mg.T        = T;
        mg.k_used   = K;
        mg.n_expert = NE;
        mg.sel      = dsel.ci32();
        mg.aux_out  = dmeta.ptr;
        dp.ops->ik2_ext(dp.l, mg);

        q4a_ik2 mu{};
        mu.op                = q4_ik2_moe_up_grouped;
        mu.T                 = T;
        mu.E                 = E;
        mu.n_ff              = NFF;
        mu.k_used            = K;
        mu.n_expert          = NE;
        mu.fast_moe          = 0;
        mu.gate_cap          = 4.0f;
        mu.up_cap            = 4.0f;
        mu.x                 = dx.cf32();
        mu.sel               = dsel.ci32();
        mu.aux_ptr           = dmeta.i32();
        mu.out               = dout.f32();
        mu.w_g.data          = dwg.cu8();
        mu.w_g.type          = q4::T_Q8_0;
        mu.w_g.n_in          = E;
        mu.w_g.n_out         = NFF;
        mu.w_g.row_bytes     = rb_g;
        mu.w_g.expert_stride = rb_g * static_cast<uint64_t>(NFF);
        mu.w_g.scale         = 1.0f;
        mu.w_u.data          = dwu.cu8();
        mu.w_u.type          = q4::T_Q8_0;
        mu.w_u.n_in          = E;
        mu.w_u.n_out         = NFF;
        mu.w_u.row_bytes     = rb_u;
        mu.w_u.expert_stride = rb_u * static_cast<uint64_t>(NFF);
        mu.w_u.scale         = 1.0f;
        dp.ops->ik2_ext(dp.l, mu);
        auto got = dp.download<float>(dout, ref.size());
        auto st  = compare_f32(got, ref);
        require(st.cosine > 0.999999 && st.max_abs < 1e-4, "P1.6 ik2 separate up pitch parity");
        print_parity("P1.6 ik2.separate_up_pitch", st);

        // Negative validation (P1.6 + N1.3): null up data, n_expert==0, non-positive stored dims, short expert_stride,
        // overflowing final expert extent (n_expert=3, stride=2^63), merged width != 2*NFF, T=9 k=1 (>8 slots/expert),
        // corrupted grouped metadata (OOB expert / OOB slot / missing table backing)!
        auto expect_ik2_throw = [&](const q4a_ik2 & bad_a, const char * msg) {
            bool th = false;
            try { dp.ops->ik2_ext(dp.l, bad_a); } catch (const std::exception &) { th = true; }
            require(th, msg);
        };
        {
            q4a_ik2 bad = mu; bad.w_u.data = nullptr;
            expect_ik2_throw(bad, "P1.6 ik2 null weight must throw");
            bad = mu; bad.n_expert = 0;
            expect_ik2_throw(bad, "P1.6 ik2 n_expert==0 must throw");
            bad = mu; bad.w_g.n_in = 0;
            expect_ik2_throw(bad, "P1.6 ik2 non-positive w.n_in must throw");
            bad = mu; bad.w_u.n_out = -1;
            expect_ik2_throw(bad, "P1.6 ik2 non-positive w.n_out must throw");
            bad = mu; bad.w_u.expert_stride = rb_u;
            expect_ik2_throw(bad, "P1.6 ik2 short expert_stride must throw");
            bad = mu; bad.n_expert = 3; bad.w_g.expert_stride = (uint64_t(1) << 63);
            expect_ik2_throw(bad, "P1.6 ik2 overflowing 64-bit final expert extent must throw");
            bad = mu; bad.T = 65536; bad.k_used = 65536;
            expect_ik2_throw(bad, "P1.6 ik2 T*k_used overflow must throw");
            // Merged ordinary up with declared width != 2*NFF must throw!
            q4a_ik2 bad_m = mu;
            bad_m.op = q4_ik2_moe_up;
            bad_m.w_gu = mu.w_g;  // n_out == NFF != 2*NFF!
            bad_m.w_g = q4_wdesc{};
            bad_m.w_u = q4_wdesc{};
            expect_ik2_throw(bad_m, "P1.6 ik2 merged width != 2*NFF must throw");
            // T=9, k=1 with all 9 tokens selecting expert 0 (> 8 slots per expert) must be rejected by moe_group!
            std::vector<int32_t> sel9(9, 0);
            auto dsel9 = dp.upload(sel9);
            q4a_ik2 bad_g = mg;
            bad_g.T = 9; bad_g.k_used = 1; bad_g.sel = dsel9.ci32();
            expect_ik2_throw(bad_g, "P1.6 ik2 moe_group T=9,k=1 must throw");
        }
        // Corrupted grouped metadata (OOB expert ex=NE+5, OOB slot=99, AND missing table backing) MUST THROW
        // before zeroing or touching output!
        {
            std::vector<int32_t> bad_meta(512, 0);
            bad_meta[0] = 2;       // 2 groups
            bad_meta[1] = NE + 5;  // OOB expert
            bad_meta[2] = 0;       // valid expert, bad slot
            bad_meta[65] = 1;
            bad_meta[66] = 1;
            bad_meta[129] = 0;
            bad_meta[133] = 99;    // OOB slot
            auto dbm = dp.upload(bad_meta);
            std::vector<float> sentinel(ref.size(), -99.5f);
            auto dout_bad = dp.upload(sentinel);
            q4a_ik2 mu_bad = mu;
            mu_bad.aux_ptr = dbm.i32();
            mu_bad.out     = dout_bad.f32();
            expect_ik2_throw(mu_bad, "P1.6 corrupted IK2 metadata must throw");
            auto got_bad = dp.download<float>(dout_bad, sentinel.size());
            for (size_t i = 0; i < sentinel.size(); ++i) {
                require(got_bad[i] == -99.5f, "P1.6 rejected corrupted IK2 metadata must leave output untouched");
            }
            // Table-backed weight with missing expert pointer (experts[sel_ex] == nullptr) must throw!
            std::vector<const uint8_t *> tbl(NE, nullptr);
            tbl[0] = dwg.cu8();
            // Leave tbl[1..NE-1] nullptr so a selected expert in dmeta has missing backing!
            auto dtbl = dp.upload(tbl);
            q4a_ik2 mu_null = mu;
            mu_null.w_g.data = nullptr;
            mu_null.w_g.experts = reinterpret_cast<const uint8_t * const *>(dtbl.ptr);
            expect_ik2_throw(mu_null, "P1.6 missing table-backed expert pointer must throw");
        }
        // F2.1 + P1.6: Masked slot (-1) through moe_group -> moe_up_grouped -> moe_down_grouped -> moe_reduce_conv
        // with pre-poisoned output buffers MUST zero masked slots before reduction and match exact reference!
        {
            const uint64_t rb_d = q4::row_bytes(q4::T_Q8_0, NFF);
            std::vector<uint8_t> wd(static_cast<size_t>(NE * E) * static_cast<size_t>(rb_d), 0u);
            std::vector<float>   wd_d(static_cast<size_t>(NE * E) * NFF, 0.0f);
            for (int32_t r = 0; r < NE * E; ++r) {
                uint8_t * p = wd.data() + static_cast<size_t>(r) * static_cast<size_t>(rb_d);
                const uint16_t sc = q4::fp32_to_fp16(0.02f * static_cast<float>(1 + (r % 5)));
                for (int32_t bi = 0; bi < NFF / 32; ++bi) {
                    uint8_t * b = p + static_cast<size_t>(bi) * 34u;
                    b[0] = static_cast<uint8_t>(sc & 0xffu);
                    b[1] = static_cast<uint8_t>(sc >> 8);
                    for (int k = 0; k < 32; ++k) b[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(((r + bi + k) % 15) - 7));
                }
                q4::dequantize_row(q4::T_Q8_0, p, wd_d.data() + static_cast<size_t>(r) * NFF, NFF);
            }
            std::vector<int32_t> sel_m = {0, -1, -1, 1};  // T=2, K=2: slot 1 and slot 2 masked (-1)!
            std::vector<float>   wts_m = {0.7f, 0.3f, 0.4f, 0.6f};
            auto dwd = dp.upload(wd), dselm = dp.upload(sel_m), dwtsm = dp.upload(wts_m);
            auto dmetam = dp.alloc_bytes(512 * sizeof(int32_t));
            // Pre-poison both intermediate buffers with huge values to catch any unzeroed masked slot!
            std::vector<float> poison_up(static_cast<size_t>(T * K * NFF), 9999.0f);
            std::vector<float> poison_dn(static_cast<size_t>(T * K * E), -8888.0f);
            auto dupm = dp.upload(poison_up), ddnm = dp.upload(poison_dn);
            auto dredm = dp.alloc_bytes(static_cast<size_t>(T * E) * sizeof(float));

            q4a_ik2 mgm = mg; mgm.sel = dselm.ci32(); mgm.aux_out = dmetam.ptr;
            dp.ops->ik2_ext(dp.l, mgm);
            q4a_ik2 mum = mu; mum.sel = dselm.ci32(); mum.aux_ptr = dmetam.ptr; mum.out = dupm.f32();
            dp.ops->ik2_ext(dp.l, mum);
            q4a_ik2 mdm{};
            mdm.op = q4_ik2_moe_down_grouped; mdm.T = T; mdm.E = E; mdm.n_ff = NFF; mdm.k_used = K; mdm.n_expert = NE;
            mdm.x = dupm.cf32(); mdm.aux_ptr = dmetam.ptr; mdm.wts = dwtsm.cf32(); mdm.out = ddnm.f32();
            mdm.w_d.data = dwd.cu8(); mdm.w_d.type = q4::T_Q8_0; mdm.w_d.n_in = NFF; mdm.w_d.n_out = E;
            mdm.w_d.row_bytes = rb_d; mdm.w_d.expert_stride = rb_d * static_cast<uint64_t>(E); mdm.w_d.scale = 1.0f;
            dp.ops->ik2_ext(dp.l, mdm);
            q4a_ik2 rcm{};
            rcm.op = q4_ik2_moe_reduce_conv; rcm.T = T; rcm.E = E; rcm.k_used = K; rcm.taps = 0;
            rcm.x = ddnm.cf32(); rcm.out = dredm.f32();
            dp.ops->ik2_ext(dp.l, rcm);
            auto got_red = dp.download<float>(dredm, static_cast<size_t>(T * E));
            std::vector<float> ref_red(static_cast<size_t>(T * E), 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < K; ++k) {
                    const int32_t ex = sel_m[static_cast<size_t>(t * K + k)];
                    if (ex < 0) continue;
                    std::vector<float> hid(NFF, 0.0f);
                    for (int32_t r = 0; r < NFF; ++r) {
                        double sg = 0.0, su = 0.0;
                        for (int32_t c = 0; c < E; ++c) {
                            sg += static_cast<double>(wg_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                            su += static_cast<double>(wu_deq[(ex * NFF + r) * E + c]) * x[t * E + c];
                        }
                        const float gv = static_cast<float>(sg), uv = static_cast<float>(su);
                        hid[r] = (4.0f * std::tanh(gv / 4.0f) * q4x_sigmoid(gv)) * (4.0f * std::tanh(uv / 4.0f));
                    }
                    for (int32_t r = 0; r < E; ++r) {
                        double sd = 0.0;
                        for (int32_t c = 0; c < NFF; ++c) sd += static_cast<double>(wd_d[(ex * E + r) * NFF + c]) * hid[c];
                        ref_red[static_cast<size_t>(t * E + r)] += static_cast<float>(sd) * wts_m[static_cast<size_t>(t * K + k)];
                    }
                }
            }
            auto st_m = compare_f32(got_red, ref_red);
            require(st_m.cosine > 0.9999 && st_m.max_abs < 1e-3, "F2.1 IK2 masked-slot grouped reduce failed");
            print_parity("F2.1 ik2.masked_grouped_reduce", st_m);
        }
        // Split NVFP4 separate up pitch parity (exercises q4k_ik2_moe_up_grp_nvfp4 rb_u fix!)
        {
            const uint64_t nrb_g = q4::row_bytes(q4::T_NVFP4, E);
            const uint64_t nrb_u = nrb_g + 36u;  // +1 NVFP4 block padding on w_u!
            std::vector<uint8_t> nwg(static_cast<size_t>(NE * NFF) * static_cast<size_t>(nrb_g), 0u);
            std::vector<uint8_t> nwu(static_cast<size_t>(NE * NFF) * static_cast<size_t>(nrb_u), 0u);
            std::vector<float>   nwg_d(static_cast<size_t>(NE * NFF) * E, 0.0f);
            std::vector<float>   nwu_d(static_cast<size_t>(NE * NFF) * E, 0.0f);
            for (int32_t r = 0; r < NE * NFF; ++r) {
                uint8_t * pg = nwg.data() + static_cast<size_t>(r) * static_cast<size_t>(nrb_g);
                uint8_t * pu = nwu.data() + static_cast<size_t>(r) * static_cast<size_t>(nrb_u);
                for (int sb = 0; sb < 4; ++sb) {
                    pg[sb] = q4::fp32_to_e4m3(0.0625f * static_cast<float>(1 + ((r + sb) % 5)));
                    pu[sb] = q4::fp32_to_e4m3(0.0625f * static_cast<float>(1 + ((r * 3 + sb) % 5)));
                }
                for (int j = 0; j < 32; ++j) {
                    pg[4 + j] = static_cast<uint8_t>(((r + j) & 15) | (((r + j * 3) & 15) << 4));
                    pu[4 + j] = static_cast<uint8_t>(((r * 2 + j) & 15) | (((r + j * 5) & 15) << 4));
                }
                q4::dequantize_row(q4::T_NVFP4, pg, nwg_d.data() + static_cast<size_t>(r) * E, E);
                q4::dequantize_row(q4::T_NVFP4, pu, nwu_d.data() + static_cast<size_t>(r) * E, E);
            }
            std::vector<float> nref(static_cast<size_t>(T * K * NFF), 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t k = 0; k < K; ++k) {
                    const int32_t ex = sel[static_cast<size_t>(t * K + k)];
                    for (int32_t r = 0; r < NFF; ++r) {
                        double sg = 0.0, su = 0.0;
                        for (int32_t c = 0; c < E; ++c) {
                            sg += static_cast<double>(nwg_d[(ex * NFF + r) * E + c]) * x[t * E + c];
                            su += static_cast<double>(nwu_d[(ex * NFF + r) * E + c]) * x[t * E + c];
                        }
                        const float gv = static_cast<float>(sg), uv = static_cast<float>(su);
                        nref[static_cast<size_t>((t * K + k) * NFF + r)] =
                            (4.0f * std::tanh(gv / 4.0f) * q4x_sigmoid(gv)) * (4.0f * std::tanh(uv / 4.0f));
                    }
                }
            }
            auto dnwg = dp.upload(nwg), dnwu = dp.upload(nwu);
            auto dnout = dp.alloc_bytes(nref.size() * sizeof(float));
            q4a_ik2 nmu = mu;
            nmu.out = dnout.f32();
            nmu.w_g.data = dnwg.cu8(); nmu.w_g.type = q4::T_NVFP4; nmu.w_g.row_bytes = nrb_g; nmu.w_g.expert_stride = nrb_g * NFF;
            nmu.w_u.data = dnwu.cu8(); nmu.w_u.type = q4::T_NVFP4; nmu.w_u.row_bytes = nrb_u; nmu.w_u.expert_stride = nrb_u * NFF;
            dp.ops->ik2_ext(dp.l, nmu);
            auto ngot = dp.download<float>(dnout, nref.size());
            auto nst  = compare_f32(ngot, nref);
            require(nst.cosine > 0.99999 && nst.max_abs < 5e-4, "P1.6 ik2 NVFP4 separate up pitch parity");
            print_parity("P1.6 ik2.nvfp4_sep_up_pitch", nst);
        }
    }

    // 5d. P1.7: GLM53 & Hy4 ix_pool multi-pool device-pos T > 1 residues + Hy4 argmax_val finite tie-break
    {
        const int32_t ID = 32, KPOOL = 4, KV_CAP = 32, MAX_POOLS = KV_CAP / KPOOL;
        const int32_t POS0 = 3, T_STEPS = 10;  // covers pools g = 0, 1, 2 (pos 3..12 -> [0, 3))
        auto ivg = make_vec(static_cast<size_t>(KV_CAP) * 2u * ID, 711, 0.5f);
        auto ape = make_vec(static_cast<size_t>(KPOOL) * ID, 712, 0.25f);
        auto w_n = make_vec(static_cast<size_t>(ID), 713, 1.0f);
        std::vector<int32_t> h_pos = {POS0};
        auto divg = dp.upload(ivg), dape = dp.upload(ape), dwn = dp.upload(w_n), dpos = dp.upload(h_pos);
        auto dpool_dev = dp.alloc_bytes(static_cast<size_t>(MAX_POOLS) * ID * sizeof(float));
        auto dpool_hst = dp.alloc_bytes(static_cast<size_t>(MAX_POOLS) * ID * sizeof(float));
        dp.ops->fill(dp.l, dpool_dev.ptr, 0, static_cast<size_t>(MAX_POOLS) * ID * sizeof(float));
        dp.ops->fill(dp.l, dpool_hst.ptr, 0, static_cast<size_t>(MAX_POOLS) * ID * sizeof(float));

        q4a_hy4 hp{};
        hp.op      = q4_hy4_ix_pool;
        hp.T       = T_STEPS;
        hp.ID      = ID;
        hp.ROT     = 16;
        hp.KPOOL   = KPOOL;
        hp.kv_cap  = KV_CAP;
        hp.g0      = 0;
        hp.n_pools = 3;  // exact host reference for g = 0, 1, 2
        hp.eps     = 1e-6f;
        hp.state   = divg.f32();
        hp.x       = dape.cf32();
        hp.w       = dwn.cf32();
        hp.state2  = dpool_hst.f32();
        dp.ops->hy4_ext(dp.l, hp);

        hp.state2 = dpool_dev.f32();
        hp.d_pos  = dpos.ci32();
        dp.ops->hy4_ext(dp.l, hp);

        auto got_dev = dp.download<float>(dpool_dev, static_cast<size_t>(MAX_POOLS) * ID);
        auto got_hst = dp.download<float>(dpool_hst, static_cast<size_t>(MAX_POOLS) * ID);
        auto st_hy4  = compare_f32(got_dev, got_hst);
        require(st_hy4.max_abs == 0.0, "P1.7 hy4 ix_pool device-pos T>1 mismatch");
        print_parity("P1.7 hy4.ix_pool(d_pos T=10)", st_hy4);

        // GLM53 dsa_pool device-pos T > 1 check
        const int32_t G_CAP = 32, G_POOLS = 8, K_DIM = 32;
        auto gk_v = make_vec(static_cast<size_t>(G_CAP) * K_DIM, 721, 0.5f);
        auto gk_g = make_vec(static_cast<size_t>(G_CAP) * K_DIM, 722, 0.5f);
        auto dgk_v = dp.upload(gk_v), dgk_g = dp.upload(gk_g);
        auto dg_dev = dp.alloc_bytes(static_cast<size_t>(G_POOLS) * K_DIM * sizeof(float));
        auto dg_hst = dp.alloc_bytes(static_cast<size_t>(G_POOLS) * K_DIM * sizeof(float));
        dp.ops->fill(dp.l, dg_dev.ptr, 0, static_cast<size_t>(G_POOLS) * K_DIM * sizeof(float));
        dp.ops->fill(dp.l, dg_hst.ptr, 0, static_cast<size_t>(G_POOLS) * K_DIM * sizeof(float));
        q4a_glm53 gp{};
        gp.op         = q4_glm53_dsa_pool;
        gp.T          = T_STEPS;
        gp.pos0       = POS0;
        gp.kv_cap     = G_CAP;
        gp.ID         = K_DIM;
        gp.KPOOL      = KPOOL;
        gp.g0         = 0;
        gp.n_pools    = 3;
        gp.state2     = dgk_v.f32();
        gp.state3     = dgk_g.f32();
        gp.out        = dg_hst.f32();
        dp.ops->glm53_ext(dp.l, gp);
        gp.out        = dg_dev.f32();
        gp.d_pos      = dpos.ci32();
        dp.ops->glm53_ext(dp.l, gp);
        auto gd_dev = dp.download<float>(dg_dev, static_cast<size_t>(G_POOLS) * K_DIM);
        auto gd_hst = dp.download<float>(dg_hst, static_cast<size_t>(G_POOLS) * K_DIM);
        auto st_glm = compare_f32(gd_dev, gd_hst);
        require(st_glm.max_abs == 0.0, "P1.7 glm53 dsa_pool device-pos T>1 mismatch");
        // Verify independent completed pool list: pools 0,1,2 written (non-zero), pools 3..7 untouched (zero)!
        for (int32_t g = 0; g < G_POOLS; ++g) {
            bool any_nz = false;
            for (int32_t d = 0; d < K_DIM; ++d) {
                if (gd_dev[static_cast<size_t>(g * K_DIM + d)] != 0.0f) any_nz = true;
            }
            require(any_nz == (g < 3), "P1.7 glm53 completed pool list mismatch at g=" + std::to_string(g));
        }
        print_parity("P1.7 glm53.dsa_pool(d_pos T=10)", st_glm);

        // F2.1: Quantised GLM53 dsa_pool_i8 (idx_fmt=1) with d_pos T > 1 vs explicit g0/n_pools!
        {
            const size_t i8_str = ((static_cast<size_t>(K_DIM) + 2u + 3u) & ~size_t(3u));
            std::vector<uint8_t> gk_i8(static_cast<size_t>(G_CAP) * i8_str, 0u);
            for (int32_t r = 0; r < G_CAP; ++r) {
                uint8_t * dst = gk_i8.data() + static_cast<size_t>(r) * i8_str;
                float am = 0.0f;
                for (int32_t d = 0; d < K_DIM; ++d) am = std::max(am, std::fabs(gk_v[static_cast<size_t>(r * K_DIM + d)]));
                const uint16_t sf = q4::fp32_to_fp16(am > 0.0f ? (am / 127.0f) : 0.0f);
                const float    sc = q4::fp16_to_fp32(sf);
                for (int32_t d = 0; d < K_DIM; ++d) {
                    const int8_t qv = sc > 0.0f ? static_cast<int8_t>(std::clamp(std::lround(gk_v[static_cast<size_t>(r * K_DIM + d)] / sc), -127l, 127l)) : 0;
                    dst[d] = static_cast<uint8_t>(qv);
                }
                dst[K_DIM]     = static_cast<uint8_t>(sf & 0xffu);
                dst[K_DIM + 1] = static_cast<uint8_t>((sf >> 8) & 0xffu);
            }
            auto dgk_i8 = dp.upload(gk_i8);
            auto di8_dev = dp.alloc_bytes(static_cast<size_t>(G_POOLS) * i8_str);
            auto di8_hst = dp.alloc_bytes(static_cast<size_t>(G_POOLS) * i8_str);
            dp.ops->fill(dp.l, di8_dev.ptr, 0, static_cast<size_t>(G_POOLS) * i8_str);
            dp.ops->fill(dp.l, di8_hst.ptr, 0, static_cast<size_t>(G_POOLS) * i8_str);
            q4a_glm53 gpi{};
            gpi.op = q4_glm53_dsa_pool; gpi.idx_fmt = 1; gpi.T = T_STEPS; gpi.pos0 = POS0;
            gpi.kv_cap = G_CAP; gpi.ID = K_DIM; gpi.KPOOL = KPOOL; gpi.g0 = 0; gpi.n_pools = 3;
            gpi.state2 = reinterpret_cast<float *>(dgk_i8.ptr);
            gpi.state3 = dgk_g.f32();
            gpi.out    = reinterpret_cast<float *>(di8_hst.ptr);
            dp.ops->glm53_ext(dp.l, gpi);
            gpi.out   = reinterpret_cast<float *>(di8_dev.ptr);
            gpi.d_pos = dpos.ci32();
            dp.ops->glm53_ext(dp.l, gpi);
            auto bi8_dev = dp.download<uint8_t>(di8_dev, static_cast<size_t>(G_POOLS) * i8_str);
            auto bi8_hst = dp.download<uint8_t>(di8_hst, static_cast<size_t>(G_POOLS) * i8_str);
            require(bi8_dev == bi8_hst, "F2.1 glm53 dsa_pool_i8 device-pos T>1 mismatch");
            // Verify pools 3..7 remained untouched zero bytes!
            for (size_t i = 3u * i8_str; i < bi8_dev.size(); ++i) {
                require(bi8_dev[i] == 0u, "F2.1 glm53 dsa_pool_i8 overwrote uncompleted pool");
            }
            std::cout << "  [PASS] F2.1 glm53.dsa_pool_i8(d_pos T=10) bit-exact vs host + untouched pools 3..7\n";
        }

        // Hy4 q4_hy4_argmax_val: finite tie-break (lower ID wins) + NaN/Inf fail-closed handling
        const int32_t V = 512;
        std::vector<float> logits(static_cast<size_t>(4 * V), -10.0f);
        logits[37]  = 5.5f;
        logits[200] = 5.5f;  // exact tie -> lower ID 37 must win!
        logits[V + 401] = 9.25f;
        logits[2 * V + 10] = std::numeric_limits<float>::quiet_NaN();
        logits[3 * V + 12] = -std::numeric_limits<float>::infinity();
        auto dlog = dp.upload(logits);
        auto didx = dp.alloc_bytes(4 * sizeof(int32_t));
        auto dval = dp.alloc_bytes(4 * sizeof(float));
        q4a_hy4 am{};
        am.op      = q4_hy4_argmax_val;
        am.T       = 4;
        am.E       = V;
        am.x       = dlog.cf32();
        am.sel_idx = didx.i32();
        am.out     = dval.f32();
        dp.ops->hy4_ext(dp.l, am);
        auto aidx = dp.download<int32_t>(didx, 4);
        auto aval = dp.download<float>(dval, 4);
        require(aidx[0] == 37 && aval[0] == 5.5f, "P1.7 hy4 argmax_val finite tie-break failed");
        require(aidx[1] == 401 && aval[1] == 9.25f, "P1.7 hy4 argmax_val row 1 failed");
        require(aidx[2] == -1 && std::isnan(aval[2]), "P1.7 hy4 argmax_val NaN fail-closed failed");
        require(aidx[3] == -1 && std::isnan(aval[3]), "P1.7 hy4 argmax_val -Inf fail-closed failed");
        std::cout << "  [PASS] P1.7 hy4.argmax_val          tie-break idx=37 (val=5.5), row1 idx=401, NaN/-Inf fail-closed\n";
    }

    // 5e. P1.10: Hy4 Q8 MLA attention (split & shared scales, partial page, empty mask, invalid sentinel skipped,
    //     and odd/zero ROT split rejection)
    {
        const int32_t T = 2, H = 2, KL = 64, ROT = 16, KR = KL + ROT, KV_CAP = 12;
        auto q_in = make_vec(static_cast<size_t>(T * H * KR), 741, 0.3f);
        auto kv_f32 = make_vec(static_cast<size_t>(KV_CAP * KR), 742, 0.4f);
        // Poison boundary rows 0 and KV_CAP-1 with huge magnitude so any invalid-sentinel clamping is immediately caught!
        for (int32_t d = 0; d < KR; ++d) {
            kv_f32[d] = 500.0f;
            kv_f32[static_cast<size_t>(KV_CAP - 1) * KR + d] = -500.0f;
        }
        // Indexed selection: token 0 selects valid rows {2, 5} plus invalid sentinels {-1, 99}; token 1 has empty mask (nk=0).
        std::vector<int32_t> sel_idx = {2, -1, 5, 99, 0, 0, 0, 0};
        std::vector<int32_t> sel_nk  = {4, 0};

        auto run_mla_case = [&](int32_t kv_fmt, int32_t kl_u, int32_t rot_use, const char * label) {
            const int32_t kr_u = kl_u + rot_use;
            const bool    split_sc = ((kr_u & 3) == 0);
            const size_t  q8_str = ((static_cast<size_t>(kr_u) + (split_sc ? 4u : 2u) + 3u) & ~size_t(3u));
            std::vector<uint8_t> kv_q8(static_cast<size_t>(KV_CAP) * q8_str, 0u);
            std::vector<float>   kv_deq(static_cast<size_t>(KV_CAP) * kr_u, 0.0f);
            for (int32_t p = 0; p < KV_CAP; ++p) {
                float amax_l = 0.0f, amax_r = 0.0f;
                for (int32_t d = 0; d < kl_u; ++d) amax_l = std::max(amax_l, std::fabs(kv_f32[static_cast<size_t>(p) * KR + d]));
                for (int32_t d = 0; d < rot_use; ++d) {
                    const float v = kv_f32[static_cast<size_t>(p) * KR + KL + d];
                    if (split_sc) amax_r = std::max(amax_r, std::fabs(v));
                    else          amax_l = std::max(amax_l, std::fabs(v));
                }
                const float sl = amax_l > 0.0f ? (amax_l / 127.0f) : 0.0f;
                const float sr = (split_sc && amax_r > 0.0f) ? (amax_r / 127.0f) : sl;
                uint16_t fl = q4::fp32_to_fp16(sl), fr = q4::fp32_to_fp16(sr);
                const float dsl = q4::fp16_to_fp32(fl), dsr = q4::fp16_to_fp32(fr);
                uint8_t * dst = kv_q8.data() + static_cast<size_t>(p) * q8_str;
                for (int32_t d = 0; d < kl_u; ++d) {
                    const float v = kv_f32[static_cast<size_t>(p) * KR + d];
                    const int8_t qv = (dsl > 0.0f) ? static_cast<int8_t>(std::clamp(std::lround(v / dsl), -127l, 127l)) : 0;
                    dst[d] = static_cast<uint8_t>(qv);
                    kv_deq[static_cast<size_t>(p) * kr_u + d] = static_cast<float>(qv) * dsl;
                }
                for (int32_t d = 0; d < rot_use; ++d) {
                    const float v = kv_f32[static_cast<size_t>(p) * KR + KL + d];
                    const int8_t qv = (dsr > 0.0f) ? static_cast<int8_t>(std::clamp(std::lround(v / dsr), -127l, 127l)) : 0;
                    dst[kl_u + d] = static_cast<uint8_t>(qv);
                    kv_deq[static_cast<size_t>(p) * kr_u + kl_u + d] = static_cast<float>(qv) * dsr;
                }
                dst[kr_u]     = static_cast<uint8_t>(fl & 0xffu);
                dst[kr_u + 1] = static_cast<uint8_t>((fl >> 8) & 0xffu);
                if (split_sc) {
                    dst[kr_u + 2] = static_cast<uint8_t>(fr & 0xffu);
                    dst[kr_u + 3] = static_cast<uint8_t>((fr >> 8) & 0xffu);
                }
            }
            std::vector<float> q_sub(static_cast<size_t>(T * H * kr_u));
            for (int32_t th = 0; th < T * H; ++th) {
                for (int32_t d = 0; d < kl_u; ++d) q_sub[static_cast<size_t>(th) * kr_u + d] = q_in[static_cast<size_t>(th) * KR + d];
                for (int32_t d = 0; d < rot_use; ++d) q_sub[static_cast<size_t>(th) * kr_u + kl_u + d] = q_in[static_cast<size_t>(th) * KR + KL + d];
            }
            const float scale = 1.0f / std::sqrt(static_cast<float>(kr_u));
            std::vector<float> ref(static_cast<size_t>(T * H * kl_u), 0.0f);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t h = 0; h < H; ++h) {
                    const int32_t nk = sel_nk[t];
                    std::vector<float> scores;
                    std::vector<int32_t> valid_j;
                    for (int32_t s = 0; s < nk; ++s) {
                        const int32_t j = sel_idx[static_cast<size_t>(t * 4 + s)];
                        if (j < 0 || j >= KV_CAP) continue;  // invalid sentinels MUST be skipped, not clamped!
                        double dot = 0.0;
                        for (int32_t d = 0; d < kr_u; ++d) {
                            const float kvv = (kv_fmt == 3) ? kv_deq[static_cast<size_t>(j) * kr_u + d]
                                                            : ((d < kl_u) ? kv_f32[static_cast<size_t>(j) * KR + d]
                                                                          : kv_f32[static_cast<size_t>(j) * KR + KL + (d - kl_u)]);
                            dot += static_cast<double>(q_sub[static_cast<size_t>(t * H + h) * kr_u + d]) * kvv;
                        }
                        scores.push_back(static_cast<float>(dot) * scale);
                        valid_j.push_back(j);
                    }
                    if (!scores.empty()) {
                        float mx = scores[0];
                        for (float sc : scores) mx = std::max(mx, sc);
                        double sum = 0.0;
                        std::vector<double> probs(scores.size());
                        for (size_t i = 0; i < scores.size(); ++i) {
                            probs[i] = std::exp(static_cast<double>(scores[i] - mx));
                            sum += probs[i];
                        }
                        for (size_t i = 0; i < scores.size(); ++i) {
                            const double w = probs[i] / sum;
                            const int32_t j = valid_j[i];
                            for (int32_t d = 0; d < kl_u; ++d) {
                                const float kvv = (kv_fmt == 3) ? kv_deq[static_cast<size_t>(j) * kr_u + d]
                                                                : kv_f32[static_cast<size_t>(j) * KR + d];
                                ref[static_cast<size_t>(t * H + h) * kl_u + d] += static_cast<float>(w * kvv);
                            }
                        }
                    }
                }
            }
            auto dq = dp.upload(q_sub);
            auto dkv = (kv_fmt == 3) ? dp.upload(kv_q8) : dp.upload(kv_f32);
            auto dsel = dp.upload(sel_idx), dnk = dp.upload(sel_nk);
            auto dout = dp.alloc_bytes(ref.size() * sizeof(float));
            q4a_hy4 ma{};
            ma.op         = q4_hy4_mla_attn;
            ma.mode       = 1;
            ma.kv_fmt     = kv_fmt;
            ma.T          = T;
            ma.H          = H;
            ma.KL         = kl_u;
            ma.KM         = kr_u;
            ma.ROT        = rot_use;
            ma.kv_cap     = KV_CAP;
            ma.ldk        = 4;
            ma.attn_scale = scale;
            ma.x          = dq.cf32();
            ma.state      = reinterpret_cast<float *>(dkv.ptr);
            ma.sel_idx    = dsel.i32();
            ma.sel_nk     = dnk.i32();
            ma.out        = dout.f32();
            dp.ops->hy4_ext(dp.l, ma);
            auto got = dp.download<float>(dout, ref.size());
            auto st  = compare_f32(got, ref);
            require(st.cosine > 0.99999 && st.max_abs < 1e-4, std::string("P1.10 ") + label + " parity failed");
            print_parity(label, st);
        };
        run_mla_case(0, KL, ROT, "P1.10 hy4.mla(F32,mask+skip)");
        run_mla_case(3, KL, ROT, "P1.10 hy4.mla(Q8 split,mask+skip)");
        run_mla_case(3, 62, 0,   "P1.10 hy4.mla(Q8 shared,mask+skip)");

        // F2.1 + P1.10: Fixed-512 fast path (KL=512, ROT=64) AND shared nonempty rotary tail (KL=60, ROT=2) AND
        // partial final page + ALL-INVALID row {-1, 99, -5, 100} (must output exact 0.0f without clamping!)
        {
            const int32_t T3 = 3, H3 = 2, KV3 = 12;
            std::vector<int32_t> sel3 = {
                2, -1, 5, 99,       // token 0: valid + invalid sentinels
                -1, 99, -5, 100,    // token 1: ALL-INVALID non-empty mask (nk=4, 0 valid -> exact 0.0f!)
                3, 7, 10, -1        // token 2: partial final page (valid rows including near-end row 10)
            };
            std::vector<int32_t> nk3 = {4, 4, 4};

            auto run_fast_and_tail = [&](int32_t kv_fmt, int32_t kl_u, int32_t rot_u, const char * label) {
                const int32_t kr_u     = kl_u + rot_u;
                const bool    split_sc = ((kr_u & 3) == 0);
                const size_t  q8_str   = ((static_cast<size_t>(kr_u) + (split_sc ? 4u : 2u) + 3u) & ~size_t(3u));
                auto q_v  = make_vec(static_cast<size_t>(T3 * H3 * kr_u), 760 + kl_u + rot_u, 0.25f);
                auto kv_v = make_vec(static_cast<size_t>(KV3 * kr_u), 770 + kl_u + rot_u, 0.35f);
                // Poison boundary rows 0 and KV3-1 so clamping is immediately fatal!
                for (int32_t d = 0; d < kr_u; ++d) {
                    kv_v[d] = 500.0f;
                    kv_v[static_cast<size_t>(KV3 - 1) * kr_u + d] = -500.0f;
                }
                std::vector<uint8_t> kv_q8(static_cast<size_t>(KV3) * q8_str, 0u);
                std::vector<float>   kv_deq(static_cast<size_t>(KV3 * kr_u), 0.0f);
                for (int32_t p = 0; p < KV3; ++p) {
                    float am_l = 0.0f, am_r = 0.0f;
                    for (int32_t d = 0; d < kl_u; ++d) am_l = std::max(am_l, std::fabs(kv_v[static_cast<size_t>(p * kr_u + d)]));
                    for (int32_t d = 0; d < rot_u; ++d) {
                        const float v = kv_v[static_cast<size_t>(p * kr_u + kl_u + d)];
                        if (split_sc) am_r = std::max(am_r, std::fabs(v));
                        else          am_l = std::max(am_l, std::fabs(v));
                    }
                    const uint16_t fl = q4::fp32_to_fp16(am_l > 0.0f ? (am_l / 127.0f) : 0.0f);
                    const uint16_t fr = q4::fp32_to_fp16((split_sc && am_r > 0.0f) ? (am_r / 127.0f) : (am_l > 0.0f ? (am_l / 127.0f) : 0.0f));
                    const float    dsl = q4::fp16_to_fp32(fl), dsr = q4::fp16_to_fp32(fr);
                    uint8_t *      dst = kv_q8.data() + static_cast<size_t>(p) * q8_str;
                    for (int32_t d = 0; d < kl_u; ++d) {
                        const int8_t qv = dsl > 0.0f ? static_cast<int8_t>(std::clamp(std::lround(kv_v[static_cast<size_t>(p * kr_u + d)] / dsl), -127l, 127l)) : 0;
                        dst[d] = static_cast<uint8_t>(qv);
                        kv_deq[static_cast<size_t>(p * kr_u + d)] = static_cast<float>(qv) * dsl;
                    }
                    for (int32_t d = 0; d < rot_u; ++d) {
                        const int8_t qv = dsr > 0.0f ? static_cast<int8_t>(std::clamp(std::lround(kv_v[static_cast<size_t>(p * kr_u + kl_u + d)] / dsr), -127l, 127l)) : 0;
                        dst[kl_u + d] = static_cast<uint8_t>(qv);
                        kv_deq[static_cast<size_t>(p * kr_u + kl_u + d)] = static_cast<float>(qv) * dsr;
                    }
                    dst[kr_u]     = static_cast<uint8_t>(fl & 0xffu);
                    dst[kr_u + 1] = static_cast<uint8_t>((fl >> 8) & 0xffu);
                    if (split_sc) {
                        dst[kr_u + 2] = static_cast<uint8_t>(fr & 0xffu);
                        dst[kr_u + 3] = static_cast<uint8_t>((fr >> 8) & 0xffu);
                    }
                }
                const float scale = 1.0f / std::sqrt(static_cast<float>(kr_u));
                std::vector<float> ref3(static_cast<size_t>(T3 * H3 * kl_u), 0.0f);
                for (int32_t t = 0; t < T3; ++t) {
                    for (int32_t h = 0; h < H3; ++h) {
                        std::vector<float>   sc;
                        std::vector<int32_t> vj;
                        for (int32_t s = 0; s < nk3[t]; ++s) {
                            const int32_t j = sel3[static_cast<size_t>(t * 4 + s)];
                            if (j < 0 || j >= KV3) continue;
                            double dot = 0.0;
                            for (int32_t d = 0; d < kr_u; ++d) {
                                const float kvv = (kv_fmt == 3) ? kv_deq[static_cast<size_t>(j * kr_u + d)]
                                                                : kv_v[static_cast<size_t>(j * kr_u + d)];
                                dot += static_cast<double>(q_v[static_cast<size_t>((t * H3 + h) * kr_u + d)]) * kvv;
                            }
                            sc.push_back(static_cast<float>(dot) * scale);
                            vj.push_back(j);
                        }
                        if (!sc.empty()) {
                            float mx = sc[0];
                            for (float v : sc) mx = std::max(mx, v);
                            double sum = 0.0;
                            std::vector<double> pr(sc.size());
                            for (size_t i = 0; i < sc.size(); ++i) { pr[i] = std::exp(static_cast<double>(sc[i] - mx)); sum += pr[i]; }
                            for (size_t i = 0; i < sc.size(); ++i) {
                                const double w = pr[i] / sum;
                                for (int32_t d = 0; d < kl_u; ++d) {
                                    const float kvv = (kv_fmt == 3) ? kv_deq[static_cast<size_t>(vj[i] * kr_u + d)]
                                                                    : kv_v[static_cast<size_t>(vj[i] * kr_u + d)];
                                    ref3[static_cast<size_t>((t * H3 + h) * kl_u + d)] += static_cast<float>(w * kvv);
                                }
                            }
                        }
                    }
                }
                auto dq3 = dp.upload(q_v);
                auto dkv3 = (kv_fmt == 3) ? dp.upload(kv_q8) : dp.upload(kv_v);
                auto dsel3 = dp.upload(sel3), dnk3 = dp.upload(nk3);
                auto dout3 = dp.alloc_bytes(ref3.size() * sizeof(float));
                q4a_hy4 ma{};
                ma.op = q4_hy4_mla_attn; ma.mode = 1; ma.kv_fmt = kv_fmt;
                ma.T = T3; ma.H = H3; ma.KL = kl_u; ma.KM = kr_u; ma.ROT = rot_u;
                ma.kv_cap = KV3; ma.ldk = 4; ma.attn_scale = scale;
                ma.x = dq3.cf32(); ma.state = reinterpret_cast<float *>(dkv3.ptr);
                ma.sel_idx = dsel3.i32(); ma.sel_nk = dnk3.i32(); ma.out = dout3.f32();
                dp.ops->hy4_ext(dp.l, ma);
                auto got3 = dp.download<float>(dout3, ref3.size());
                // Token 1 (all-invalid row) MUST be exact 0.0f across all heads/dims!
                for (int32_t h = 0; h < H3; ++h) {
                    for (int32_t d = 0; d < kl_u; ++d) {
                        const float v = got3[static_cast<size_t>((1 * H3 + h) * kl_u + d)];
                        require(std::isfinite(v) && v == 0.0f, std::string(label) + ": all-invalid row non-zero");
                    }
                }
                auto st3 = compare_f32(got3, ref3);
                require(st3.cosine > 0.99999 && st3.max_abs < 2e-4, std::string(label) + " parity failed");
                print_parity(label, st3);
            };
            run_fast_and_tail(0, 512, 64, "F2.1 hy4.mla_fast512(F32,all-inv+oob)");
            run_fast_and_tail(3, 512, 64, "F2.1 hy4.mla_fast512(Q8,all-inv+oob)");
            run_fast_and_tail(3, 60,  2,  "F2.1 hy4.mla_shared_rot(Q8,KL60+R2)");
        }

        // Negative validation: odd ROT=3 for Q8 split layout must throw before dispatch!
        auto dq = dp.upload(q_in);
        auto dkv = dp.alloc_bytes(static_cast<size_t>(KV_CAP) * 128u);
        auto dout = dp.alloc_bytes(static_cast<size_t>(T * H * KL) * sizeof(float));
        q4a_hy4 bad{};
        bad.op         = q4_hy4_mla_attn;
        bad.mode       = 0;
        bad.kv_fmt     = 3;
        bad.T          = 1;
        bad.H          = H;
        bad.KL         = KL;
        bad.KM         = KL + 3;
        bad.ROT        = 3;  // invalid odd ROT!
        bad.kv_cap     = KV_CAP;
        bad.pos0       = 0;
        bad.attn_scale = 0.1f;
        bad.x          = dq.cf32();
        bad.state      = dkv.f32();
        bad.out        = dout.f32();
        bool threw = false;
        try { dp.ops->hy4_ext(dp.l, bad); } catch (const std::exception &) { threw = true; }
        require(threw, "P1.10 odd ROT for Q8 split layout must throw");
        std::cout << "  [PASS] P1.10 hy4.mla(odd ROT reject) threw cleanly before dispatch\n";

        // P1.10 + F2.1: Multi-page KV boundary (kv_cap=129 spanning > 4 KiB pages, row 128 valid vs row 129 OOB)
        // AND dynamic device-pos INT32_MAX overflow (must output clean 0.0f without UB or fault)!
        {
            const int32_t P_CAP = 129, P_KL = 512, P_ROT = 64, P_KR = P_KL + P_ROT;
            auto q_pg  = make_vec(static_cast<size_t>(2 * 2 * P_KR), 811, 0.2f);
            auto kv_pg = make_vec(static_cast<size_t>(P_CAP * P_KR), 812, 0.3f);
            auto dqp = dp.upload(q_pg), dkvp = dp.upload(kv_pg);
            auto doutp = dp.alloc_bytes(static_cast<size_t>(2 * 2 * P_KL) * sizeof(float));

            // (a) Page-boundary indexed selection hitting exact last row 128 plus OOB 129 and -1:
            std::vector<int32_t> psel = {0, 127, 128, 129, 128, -1, 129, 0};
            std::vector<int32_t> pnk  = {4, 4};
            auto dpsel = dp.upload(psel), dpnk = dp.upload(pnk);
            q4a_hy4 mp{};
            mp.op = q4_hy4_mla_attn; mp.mode = 1; mp.kv_fmt = 0;
            mp.T = 2; mp.H = 2; mp.KL = P_KL; mp.KM = P_KR; mp.ROT = P_ROT;
            mp.kv_cap = P_CAP; mp.ldk = 4; mp.attn_scale = 1.0f / std::sqrt(static_cast<float>(P_KR));
            mp.x = dqp.cf32(); mp.state = dkvp.f32(); mp.sel_idx = dpsel.i32(); mp.sel_nk = dpnk.i32();
            mp.out = doutp.f32();
            dp.ops->hy4_ext(dp.l, mp);
            auto got_pg = dp.download<float>(doutp, static_cast<size_t>(2 * 2 * P_KL));
            for (float v : got_pg) require(std::isfinite(v), "F2.1 page-boundary MLA produced non-finite value");

            // (b) Dynamic d_pos = INT32_MAX with T = 2 (mode 0 and mode 2): wide arithmetic must produce clean 0.0f!
            std::vector<int32_t> h_dpos_ovf = {INT32_MAX};
            auto d_pos_ovf = dp.upload(h_dpos_ovf);
            for (int32_t md_ovf : {0, 2}) {
                q4a_hy4 mo{};
                mo.op = q4_hy4_mla_attn; mo.mode = md_ovf; mo.kv_fmt = 0;
                mo.T = 2; mo.H = 2; mo.KL = P_KL; mo.KM = P_KR; mo.ROT = P_ROT;
                mo.kv_cap = P_CAP; mo.d_pos = d_pos_ovf.ci32(); mo.g0 = 0;
                mo.attn_scale = 1.0f / std::sqrt(static_cast<float>(P_KR));
                mo.x = dqp.cf32(); mo.state = dkvp.f32(); mo.out = doutp.f32();
                dp.ops->hy4_ext(dp.l, mo);
                auto got_ovf = dp.download<float>(doutp, static_cast<size_t>(2 * 2 * P_KL));
                for (float v : got_ovf) {
                    require(std::isfinite(v) && v == 0.0f,
                            "P1.10 d_pos=INT32_MAX overflow did not cleanly return 0.0f in mode=" + std::to_string(md_ovf));
                }
            }
            std::cout << "  [PASS] P1.10+F2.1 hy4.mla(page_boundary+d_pos_INT32_MAX) clean finite & zero on overflow\n";
        }

        // N1.3: Extent overflow rejection before overlap checks on ds4, glm53, nc, hy4, ik2!
        {
            const auto d_stub = dp.alloc_bytes(4096);
            auto check_ovf_throws = [&](auto && fn, const char * lbl) {
                bool th = false;
                try { fn(); } catch (const std::exception &) { th = true; }
                require(th, std::string("N1.3 extent overflow must throw on ") + lbl);
            };
            {
                q4a_ds4 a{}; a.op = q4_ds4_moe_gu_clamp; a.T = (1 << 20); a.top_k = (1 << 20); a.n_expert = 4;
                a.w_g.data = d_stub.cu8(); a.w_g.type = q4::T_Q8_0; a.w_g.n_in = 64; a.w_g.n_out = (1 << 22);
                a.x = d_stub.cf32(); a.sel_in = d_stub.i32(); a.out = d_stub.f32();
                check_ovf_throws([&] { dp.ops->ds4_ext(dp.l, a); }, "ds4_ext moe_gu_clamp");
            }
            {
                q4a_glm53 a{}; a.op = q4_glm53_moe_gu_clamp; a.T = (1 << 20); a.top_k = (1 << 20); a.n_expert = 4;
                a.w_g.data = d_stub.cu8(); a.w_g.type = q4::T_Q8_0; a.w_g.n_in = 64; a.w_g.n_out = (1 << 22);
                a.x = d_stub.cf32(); a.sel_idx = d_stub.i32(); a.out = d_stub.f32();
                check_ovf_throws([&] { dp.ops->glm53_ext(dp.l, a); }, "glm53_ext moe_gu_clamp");
            }
            {
                q4a_nc a{}; a.op = q4_nc_moe_w1_sqrelu; a.T = (1 << 20); a.top_k = (1 << 20); a.n_expert = 4;
                a.w_d.data = d_stub.cu8(); a.w_d.type = q4::T_Q8_0; a.w_d.n_in = 64; a.w_d.n_out = (1 << 22);
                a.x = d_stub.cf32(); a.sel_idx = d_stub.i32(); a.out = d_stub.f32();
                check_ovf_throws([&] { dp.ops->nc_ext(dp.l, a); }, "nc_ext moe_w1_sqrelu");
            }
            {
                q4a_hy4 a{}; a.op = q4_hy4_moe_gu_clamp; a.T = (1 << 20); a.top_k = (1 << 20); a.n_expert = 4;
                a.w_g.data = d_stub.cu8(); a.w_g.type = q4::T_Q8_0; a.w_g.n_in = 64; a.w_g.n_out = (1 << 22);
                a.w_u = a.w_g; a.x = d_stub.cf32(); a.sel_idx = d_stub.i32(); a.out = d_stub.f32();
                check_ovf_throws([&] { dp.ops->hy4_ext(dp.l, a); }, "hy4_ext moe_gu_clamp");
            }
            std::cout << "  [PASS] N1.3 extent_overflow_reject  ds4/glm53/nc/hy4 reject 2^64-wrapping extents\n";
        }

        // N0.1: out == sel alias across ds4 (fused & split), glm53 (fused & split), nc, and ik2 (ordinary up)!
        {
            const int32_t T_a = 4, NE_a = 4, K_a = 2, IN_a = 64, OUT_a = 32;
            const uint64_t rb_a = q4::row_bytes(q4::T_Q8_0, IN_a);
            std::vector<uint8_t> w1(static_cast<size_t>(NE_a * 2 * OUT_a) * static_cast<size_t>(rb_a), 0u);
            std::vector<float>   w1_d(static_cast<size_t>(NE_a * 2 * OUT_a) * IN_a, 0.0f);
            for (int32_t r = 0; r < NE_a * 2 * OUT_a; ++r) {
                uint8_t * p = w1.data() + static_cast<size_t>(r) * static_cast<size_t>(rb_a);
                const uint16_t sc = q4::fp32_to_fp16(0.02f * static_cast<float>(1 + (r % 5)));
                for (int32_t bi = 0; bi < IN_a / 32; ++bi) {
                    uint8_t * b = p + static_cast<size_t>(bi) * 34u;
                    b[0] = static_cast<uint8_t>(sc & 0xffu);
                    b[1] = static_cast<uint8_t>(sc >> 8);
                    for (int k = 0; k < 32; ++k) b[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(((r + bi + k) % 13) - 6));
                }
                q4::dequantize_row(q4::T_Q8_0, p, w1_d.data() + static_cast<size_t>(r) * IN_a, IN_a);
            }
            auto xa = make_vec(static_cast<size_t>(T_a * IN_a), 821, 0.4f);
            std::vector<int32_t> sela = {0, -1, 1, 2, -1, 3, 2, 0};  // masked slots 1 and 4!
            auto dwa = dp.upload(w1), dxa = dp.upload(xa), dsela = dp.upload(sela);
            const size_t out_n = static_cast<size_t>(T_a * K_a * OUT_a);
            std::vector<float> init_al(out_n, -55.5f);
            std::memcpy(init_al.data(), sela.data(), sela.size() * sizeof(int32_t));

            // Compare aliased (out == sel) vs disjoint reference for ds4 fused, glm53 fused, nc w1, and ik2 up!
            // 1. ds4 fused:
            {
                auto d_al = dp.upload(init_al), d_ref = dp.upload(init_al);
                q4a_ds4 a{};
                a.op = q4_ds4_moe_gu_clamp; a.T = T_a; a.top_k = K_a; a.n_expert = NE_a; a.mode = 1; a.swiglu_lim = 7.0f;
                a.x = dxa.cf32(); a.w_g.data = dwa.cu8(); a.w_g.type = q4::T_Q8_0; a.w_g.n_in = IN_a; a.w_g.n_out = 2 * OUT_a;
                a.w_g.row_bytes = rb_a; a.w_g.expert_stride = rb_a * static_cast<uint64_t>(2 * OUT_a); a.w_g.scale = 1.0f;
                a.sel_in = dsela.i32(); a.out = d_ref.f32();
                dp.ops->ds4_ext(dp.l, a);
                a.sel_in = d_al.i32(); a.out = d_al.f32();
                dp.ops->ds4_ext(dp.l, a);
                auto g_al = dp.download<float>(d_al, out_n), g_rf = dp.download<float>(d_ref, out_n);
                require(compare_f32(g_al, g_rf).max_abs < 1e-4, "N0.1 ds4 fused out==sel mismatch");
            }
            // 2. glm53 fused:
            {
                auto d_al = dp.upload(init_al), d_ref = dp.upload(init_al);
                q4a_glm53 a{};
                a.op = q4_glm53_moe_gu_clamp; a.T = T_a; a.top_k = K_a; a.n_expert = NE_a; a.mode = 1; a.clamp_limit = 7.0f;
                a.x = dxa.cf32(); a.w_g.data = dwa.cu8(); a.w_g.type = q4::T_Q8_0; a.w_g.n_in = IN_a; a.w_g.n_out = 2 * OUT_a;
                a.w_g.row_bytes = rb_a; a.w_g.expert_stride = rb_a * static_cast<uint64_t>(2 * OUT_a); a.w_g.scale = 1.0f;
                a.sel_idx = dsela.i32(); a.out = d_ref.f32();
                dp.ops->glm53_ext(dp.l, a);
                a.sel_idx = d_al.i32(); a.out = d_al.f32();
                dp.ops->glm53_ext(dp.l, a);
                auto g_al = dp.download<float>(d_al, out_n), g_rf = dp.download<float>(d_ref, out_n);
                require(compare_f32(g_al, g_rf).max_abs < 1e-4, "N0.1 glm53 fused out==sel mismatch");
            }
            // 3. nc w1:
            {
                auto d_al = dp.upload(init_al), d_ref = dp.upload(init_al);
                q4a_nc a{};
                a.op = q4_nc_moe_w1_sqrelu; a.T = T_a; a.top_k = K_a; a.n_expert = NE_a; a.clamp_scale = 0.0f;
                a.x = dxa.cf32(); a.w_d.data = dwa.cu8(); a.w_d.type = q4::T_Q8_0; a.w_d.n_in = IN_a; a.w_d.n_out = OUT_a;
                a.w_d.row_bytes = rb_a; a.w_d.expert_stride = rb_a * static_cast<uint64_t>(OUT_a); a.w_d.scale = 1.0f;
                a.sel_idx = dsela.i32(); a.out = d_ref.f32();
                dp.ops->nc_ext(dp.l, a);
                a.sel_idx = d_al.i32(); a.out = d_al.f32();
                dp.ops->nc_ext(dp.l, a);
                auto g_al = dp.download<float>(d_al, out_n), g_rf = dp.download<float>(d_ref, out_n);
                require(compare_f32(g_al, g_rf).max_abs < 1e-4, "N0.1 nc w1 out==sel mismatch");
            }
            // 4. ik2 merged up:
            {
                auto d_al = dp.upload(init_al), d_ref = dp.upload(init_al);
                q4a_ik2 a{};
                a.op = q4_ik2_moe_up; a.T = T_a; a.E = IN_a; a.n_ff = OUT_a; a.k_used = K_a; a.n_expert = NE_a;
                a.gate_cap = 4.0f; a.up_cap = 4.0f;
                a.x = dxa.cf32(); a.w_gu.data = dwa.cu8(); a.w_gu.type = q4::T_Q8_0; a.w_gu.n_in = IN_a; a.w_gu.n_out = 2 * OUT_a;
                a.w_gu.row_bytes = rb_a; a.w_gu.expert_stride = rb_a * static_cast<uint64_t>(2 * OUT_a); a.w_gu.scale = 1.0f;
                a.sel = dsela.ci32(); a.out = d_ref.f32();
                dp.ops->ik2_ext(dp.l, a);
                a.sel = d_al.ci32(); a.out = d_al.f32();
                dp.ops->ik2_ext(dp.l, a);
                auto g_al = dp.download<float>(d_al, out_n), g_rf = dp.download<float>(d_ref, out_n);
                require(compare_f32(g_al, g_rf).max_abs < 1e-4, "N0.1 ik2 merged up out==sel mismatch");
            }
            std::cout << "  [PASS] N0.1 out==sel_alias          ds4 + glm53 + nc + ik2 match disjoint ref & preserve masks\n";
        }
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 * ops = maya_sycl_ops_v1();
        require(ops != nullptr, "maya_sycl_ops_v1() returned null");
        q4::validate_backend(ops);
        require(q4::backend_supports_gpu_modules(ops), "maya_sycl_ops_v1 missing structural *_ext hooks");
        require(ops->ik2_ext != nullptr, "maya_sycl_ops_v1 missing ik2_ext");
        require(ops->nc_ext != nullptr, "maya_sycl_ops_v1 missing nc_ext");
        require(ops->glm53_ext != nullptr, "maya_sycl_ops_v1 missing glm53_ext");
        require(ops->ds4_ext != nullptr, "maya_sycl_ops_v1 missing ds4_ext");
        require(ops->hy4_ext != nullptr, "maya_sycl_ops_v1 missing hy4_ext");

        const auto devs = q4::probe_backend(ops);
        if (devs.empty()) {
            std::cout << "SKIP test_sycl_ext: no SYCL GPU device visible\n";
            return 77;
        }

        q4::gpu_backend_options opt{};
        opt.devices    = {0};
        opt.repeatable = true;
        auto dev       = q4::open_backend(ops, opt);
        const auto di  = dev->info(0);
        std::cout << "test_sycl_ext on [" << di.backend << ":0] " << di.name << " (arch=" << di.arch
                  << ", CUs=" << di.n_cu << ", warp=" << di.warp << ")\n";

        DevPool dp(dev.get(), 0);
        test_structural_ext(dp);
        test_ik2_ext(dp);
        test_nc_ext(dp);
        test_glm53_ext(dp);
        test_ds4_ext(dp);
        test_hy4_ext(dp);

        require(dp.live == 0, "device memory leaks detected: " + std::to_string(dp.live));
        std::cout << "ALL SYCL *_ext PARITY CHECKS PASSED (8 structural + 5 model hooks, leaks=0)\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
