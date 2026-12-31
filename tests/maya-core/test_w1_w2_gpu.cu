// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// test_w1_w2_gpu.cu - native CUDA / HIP parity & contract tests for Wave W1 & Wave W2 GPU kernels:
//   1. Backend ABI registration (maya_gpu_ops_v1 fast_entries + refusal contracts)
//   2. W1 512-expert top-k routing (q4k_router_512 via ops->router vs FP64 ref & canonical q4g_router)
//   3. W1 async H2D PLE side-table staging (q4g_ple_stager + O_DIRECT + q4g_side_decode across all 7 row types)
//   4. W2 core epilogue & post-SiLU clamp (ops->epilogue_ext vs maya_core_ref_epilogue across all 8 variants)
//   5. W2 mixed gate/up quant MoE dispatch (ops->moe_up, q4g_moe_up_mixed, q4g_moe_up_slots_mixed, clamp modes)
//   6. W2 KDA recurrent/chunked linear attention (ops->kda_ext reg64 + gen128 vs maya_core_ref_kda + chunk invariance)
//   7. W2 MLA compressed-latent decode & prefill (ops->mla_ext, q4g_mla_decode, q4g_mla_prefill vs maya_core_ref_mla)
//   8. Multi-layer W1 (4-layer PLE + 512-expert MoE) & W2 (4-layer KDA/MLA + mixed-quant clamped MoE) forward steps

#include "gpu/q4_gpu.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4g_ple_stage.h"
#include "gpu/q4k_w12.h"
#include "include/maya/core_blocks.h"
#include "include/maya/side_table.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

struct parity_err {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double l2_rel  = 0.0;
    bool   bit_eq  = true;
    int    non_fin = 0;
};

parity_err compare_vec(const float * got, const float * ref, size_t n) {
    parity_err e;
    double     d2 = 0.0, r2 = 0.0, rmax = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            if (!(std::isnan(g) && std::isnan(r))) {
                ++e.non_fin;
            }
            if (std::memcmp(&g, &r, sizeof(float)) != 0) {
                e.bit_eq = false;
            }
            continue;
        }
        if (std::memcmp(&g, &r, sizeof(float)) != 0) {
            e.bit_eq = false;
        }
        const double diff = std::fabs((double) g - (double) r);
        e.max_abs         = std::max(e.max_abs, diff);
        rmax              = std::max(rmax, std::fabs((double) r));
        d2 += diff * diff;
        r2 += (double) r * (double) r;
    }
    e.max_rel = rmax > 1e-12 ? (e.max_abs / rmax) : e.max_abs;
    e.l2_rel  = std::sqrt(r2) > 1e-12 ? (std::sqrt(d2) / std::sqrt(r2)) : std::sqrt(d2);
    return e;
}

void check_cond(bool ok, const char * msg, int line) {
    if (ok) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(c, msg) check_cond((c), (msg), __LINE__)

struct rng_t {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit rng_t(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint32_t u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float uniform(float lo, float hi) {
        const float u = (float) (u32() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    void fill(std::vector<float> & v, float lo, float hi) {
        for (float & x : v) {
            x = uniform(lo, hi);
        }
    }
};

template <class T> struct dev_arr {
    q4_dev_ops & ops;
    int          dev = 0;
    T *          p   = nullptr;
    size_t       n   = 0;

    dev_arr(q4_dev_ops & o, int d, size_t count) : ops(o), dev(d), n(count) {
        if (count > 0) {
            p = static_cast<T *>(ops.alloc(dev, count * sizeof(T), q4_mem::device));
        }
    }
    dev_arr(q4_dev_ops & o, int d, const std::vector<T> & src) : dev_arr(o, d, src.size()) {
        if (n > 0) {
            upload(src);
        }
    }
    ~dev_arr() {
        if (p != nullptr) {
            ops.release(dev, p, q4_mem::device);
        }
    }
    dev_arr(const dev_arr &)             = delete;
    dev_arr & operator=(const dev_arr &) = delete;

    void upload(const std::vector<T> & src) {
        if (src.size() > n) {
            throw std::runtime_error("dev_arr upload overflow");
        }
        q4_launch l{};
        l.dev = dev;
        ops.copy(l, p, src.data(), src.size() * sizeof(T));
    }
    std::vector<T> download() const {
        std::vector<T> out(n);
        if (n > 0) {
            q4_launch l{};
            l.dev = dev;
            ops.copy(l, out.data(), p, n * sizeof(T));
        }
        return out;
    }
    void zero() {
        if (n > 0) {
            q4_launch l{};
            l.dev = dev;
            ops.fill(l, p, 0, n * sizeof(T));
        }
    }
};

// Independent FP64 CPU reference for softmax + optional group-limited top-k routing.
void cpu_router_ref(const float * logits, int ld, const float * sg_logit, int T, int ne, int k0, int n_groups,
                    int n_group_used, int k_il, std::vector<int32_t> & sel, std::vector<float> & wts,
                    std::vector<float> & sg, std::vector<int32_t> * counts) {
    sel.assign((size_t) T * (size_t) k0, 0);
    wts.assign((size_t) T * (size_t) k0, 0.0f);
    sg.assign((size_t) T, 0.0f);
    if (counts != nullptr) {
        counts->assign((size_t) ne, 0);
    }
    const int eff_k = k_il > 0 ? k_il : k0;
    for (int t = 0; t < T; ++t) {
        const float * row = logits + (size_t) t * (size_t) ld;
        double        mx  = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < ne; ++i) {
            mx = std::max(mx, (double) row[i]);
        }
        std::vector<double> p((size_t) ne);
        double              sum = 0.0;
        for (int i = 0; i < ne; ++i) {
            p[(size_t) i] = std::exp((double) row[i] - mx);
            sum += p[(size_t) i];
        }
        for (int i = 0; i < ne; ++i) {
            p[(size_t) i] /= sum;
        }
        std::vector<double> pm = p;
        if (n_groups > 1) {
            const int           per = ne / n_groups;
            std::vector<double> gsc((size_t) n_groups, 0.0);
            for (int g = 0; g < n_groups; ++g) {
                double b1 = -std::numeric_limits<double>::infinity();
                double b2 = -std::numeric_limits<double>::infinity();
                for (int k = 0; k < per; ++k) {
                    const double v = p[(size_t) (g * per + k)];
                    if (v > b1) {
                        b2 = b1;
                        b1 = v;
                    } else if (v > b2) {
                        b2 = v;
                    }
                }
                gsc[(size_t) g] = b1 + b2;
            }
            for (int g = 0; g < n_groups; ++g) {
                int rank = 0;
                for (int j = 0; j < n_groups; ++j) {
                    if (gsc[(size_t) j] > gsc[(size_t) g] || (gsc[(size_t) j] == gsc[(size_t) g] && j < g)) {
                        ++rank;
                    }
                }
                if (rank >= n_group_used) {
                    for (int k = 0; k < per; ++k) {
                        pm[(size_t) (g * per + k)] = -std::numeric_limits<double>::infinity();
                    }
                }
            }
        }
        std::vector<int> idx((size_t) ne);
        for (int i = 0; i < ne; ++i) {
            idx[(size_t) i] = i;
        }
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            if (pm[(size_t) a] != pm[(size_t) b]) {
                return pm[(size_t) a] > pm[(size_t) b];
            }
            return a < b;
        });
        double wsum = 0.0;
        for (int j = 0; j < k0; ++j) {
            sel[(size_t) t * (size_t) k0 + (size_t) j] = idx[(size_t) j];
            wsum += p[(size_t) idx[(size_t) j]];
        }
        const double wclamp = std::max(wsum, (double) q4m_weight_sum_floor);
        for (int j = 0; j < k0; ++j) {
            wts[(size_t) t * (size_t) k0 + (size_t) j] = (float) (p[(size_t) idx[(size_t) j]] / wclamp);
        }
        if (counts != nullptr) {
            for (int j = 0; j < eff_k && j < k0; ++j) {
                (*counts)[(size_t) idx[(size_t) j]] += 1;
            }
        }
        sg[(size_t) t] = (float) (1.0 / (1.0 + std::exp(-(double) sg_logit[t])));
    }
}

template <class Fn> bool throws_error(Fn && fn) {
    try {
        fn();
        return false;
    } catch (const std::exception &) {
        return true;
    }
}

// Quantize a matrix [n_out][n_in] of floats into GGUF row blocks of `type` (or synthesize valid K/IQ blocks for
// decode-only formats), returning both encoded bytes and exact dequantized floats for the CPU reference.
void quantize_matrix(uint32_t type, int n_in, int n_out, const std::vector<float> & src, std::vector<uint8_t> & enc,
                     std::vector<float> & deq, rng_t * synth_rng = nullptr) {
    const uint64_t rb = q4::row_bytes(type, n_in);
    enc.assign((size_t) n_out * (size_t) rb, 0);
    deq.assign((size_t) n_out * (size_t) n_in, 0.0f);
    if (q4::quant_can_quantize(type)) {
        for (int r = 0; r < n_out; ++r) {
            q4::quantize_row(type, src.data() + (size_t) r * (size_t) n_in, enc.data() + (size_t) r * (size_t) rb, n_in);
            q4::dequantize_row(type, enc.data() + (size_t) r * (size_t) rb, deq.data() + (size_t) r * (size_t) n_in,
                               n_in);
        }
        return;
    }
    rng_t fallback_rng(0x4b51u ^ type);
    rng_t & rg   = synth_rng ? *synth_rng : fallback_rng;
    int     qk   = 0;
    int     bb   = 0;
    if (!q4d_block_of(type, qk, bb) || qk <= 0 || bb <= 0) {
        throw std::runtime_error("unsupported quant type in quantize_matrix");
    }
    const int nb = n_in / qk;
    for (int r = 0; r < n_out; ++r) {
        uint8_t * row = enc.data() + (size_t) r * (size_t) rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = row + (size_t) b * (size_t) bb;
            for (int k = 0; k < bb; ++k) {
                blk[k] = (uint8_t) (rg.u32() & 0xffu);
            }
            if (type == q4::T_Q4_K) {
                const uint16_t d16  = q4::fp32_to_fp16(rg.uniform(0.0002f, 0.001f));
                const uint16_t dm16 = q4::fp32_to_fp16(rg.uniform(0.0001f, 0.0005f));
                blk[0] = (uint8_t) (d16 & 0xffu);
                blk[1] = (uint8_t) (d16 >> 8);
                blk[2] = (uint8_t) (dm16 & 0xffu);
                blk[3] = (uint8_t) (dm16 >> 8);
            } else if (type == q4::T_Q6_K) {
                const uint16_t d16 = q4::fp32_to_fp16(rg.uniform(0.0001f, 0.0005f));
                blk[208] = (uint8_t) (d16 & 0xffu);
                blk[209] = (uint8_t) (d16 >> 8);
            } else if (type == q4::T_IQ4_XS) {
                const uint16_t d16 = q4::fp32_to_fp16(rg.uniform(0.00005f, 0.0002f));
                blk[0] = (uint8_t) (d16 & 0xffu);
                blk[1] = (uint8_t) (d16 >> 8);
            }
        }
        q4::dequantize_row(type, row, deq.data() + (size_t) r * (size_t) n_in, n_in);
    }
}

q4_wdesc make_expert_wdesc(const uint8_t * dev_ptr, uint32_t type, int n_in, int n_out) {
    q4_wdesc w{};
    w.data          = dev_ptr;
    w.type          = type;
    w.n_in          = n_in;
    w.n_out         = n_out;
    w.row_bytes     = q4::row_bytes(type, n_in);
    w.expert_stride = w.row_bytes * (uint64_t) n_out;
    return w;
}

// ----------------------------------------------------------------------------------------------------------------
// Test 1: Backend ABI registration & refusal contracts

void test_backend_abi_and_refusals(q4_dev_ops & ops) {
    const maya_backend_ops_v1 * tbl = maya_gpu_ops_v1();
    CHECK(tbl != nullptr, "maya_gpu_ops_v1 non-null");
    q4::validate_backend(tbl);
    CHECK(tbl->epilogue_ext != nullptr, "maya_gpu_ops_v1 exports epilogue_ext");
    CHECK(tbl->kda_ext != nullptr, "maya_gpu_ops_v1 exports kda_ext");
    CHECK(tbl->mla_ext != nullptr, "maya_gpu_ops_v1 exports mla_ext");

    const std::string fe = ops.fast_entries(0);
    CHECK(fe.find("epilogue_ext") != std::string::npos, "fast_entries lists epilogue_ext");
    CHECK(fe.find("kda_ext") != std::string::npos, "fast_entries lists kda_ext");
    CHECK(fe.find("mla_ext") != std::string::npos, "fast_entries lists mla_ext");

    q4_launch l{};
    // Refusal contracts: invalid descriptors must throw before queueing GPU work.
    {
        maya_epilogue_desc bad{};
        bad.struct_size = sizeof(bad);
        bad.rows        = 1;
        bad.cols        = 4;
        bad.variant     = MAYA_EPI_SWIGLU_CLAMP;
        bad.clamp_lo    = 2.0f;
        bad.clamp_hi    = -2.0f;
        CHECK(throws_error([&] { ops.epilogue_ext(l, bad); }), "epilogue_ext refuses inverted clamp");
        bad.variant = 99u;
        CHECK(throws_error([&] { ops.epilogue_ext(l, bad); }), "epilogue_ext refuses unknown variant");
    }
    {
        maya_kda_desc bad{};
        bad.struct_size = sizeof(bad);
        bad.tokens      = 1;
        bad.n_embd      = 16;
        bad.n_head      = 2;
        bad.head_dim    = 4;  // mismatch
        bad.conv_kernel = 1;
        bad.eps         = 1e-6f;
        CHECK(throws_error([&] { ops.kda_ext(l, bad); }), "kda_ext refuses n_embd != n_head*head_dim");
    }
    {
        maya_mla_desc bad{};
        bad.struct_size  = sizeof(bad);
        bad.tokens       = 1;
        bad.n_head       = 2;
        bad.qk_nope_dim  = 16;
        bad.qk_rope_dim  = 8;
        bad.v_head_dim   = 16;
        bad.kv_lora_rank = 24;  // w_uk == null requires qk_nope_dim == kv_lora_rank
        float dummy      = 0.0f;
        bad.q_nope       = &dummy;
        bad.q_rope       = &dummy;
        bad.kv_latent    = &dummy;
        bad.k_rope       = &dummy;
        bad.out          = &dummy;
        CHECK(throws_error([&] { ops.mla_ext(l, bad); }), "mla_ext refuses missing w_uk when qk_nope != rank");
    }
    std::printf("[PASS] test_backend_abi_and_refusals (fast_entries contains epilogue_ext,kda_ext,mla_ext)\n");
}

// ----------------------------------------------------------------------------------------------------------------
// Test 2: W1 512-Expert Top-k Routing

void test_w1_router_512(q4_dev_ops & ops) {
    rng_t     rng(0x512001ull);
    q4_launch l{};

    struct cfg_t {
        int         T, ne, ld, k0, k_il, ng, ngu;
        bool        plant_ties;
        const char * label;
    };
    const cfg_t cfgs[] = {
        {1, 512, 512, 10, 10, 0, 0, false, "W1_T1_ne512_k10"},
        {7, 512, 512, 10, 10, 0, 0, true,  "W1_T7_ne512_k10_ties"},
        {16, 512, 528, 10, 8, 0, 0, false, "W1_T16_ne512_ld528_kil8"},
        {64, 512, 512, 10, 10, 0, 0, false, "W1_T64_ne512_k10"},
        {8, 512, 512, 8, 8, 0, 0, true,    "W2_T8_ne512_k8_ties"},
        {5, 384, 384, 12, 12, 0, 0, false, "odd_T5_ne384_k12"},
        {4, 512, 512, 10, 10, 8, 4, false, "grouped_T4_ne512_g8x4_k10"},
    };

    double worst_w_abs = 0.0;
    double worst_sg_abs = 0.0;
    bool   all_canon_bit_eq = true;

    for (const cfg_t & c : cfgs) {
        std::vector<float> h_logits((size_t) c.T * (size_t) c.ld, -100.0f);
        std::vector<float> h_sg_in((size_t) c.T);
        for (int t = 0; t < c.T; ++t) {
            for (int i = 0; i < c.ne; ++i) {
                h_logits[(size_t) t * (size_t) c.ld + (size_t) i] = rng.uniform(-3.0f, 3.0f);
            }
            if (c.plant_ties && (t & 1) == 0) {
                // Plant exact top-logit ties at distant indices to verify strict total order (index asc).
                h_logits[(size_t) t * (size_t) c.ld + 17]  = 4.5f;
                h_logits[(size_t) t * (size_t) c.ld + 273] = 4.5f;
                h_logits[(size_t) t * (size_t) c.ld + 511] = 4.5f;
                h_logits[(size_t) t * (size_t) c.ld + 3]   = 4.25f;
                h_logits[(size_t) t * (size_t) c.ld + 300] = 4.25f;
            }
            h_sg_in[(size_t) t] = rng.uniform(-4.0f, 4.0f);
        }

        std::vector<int32_t> ref_sel, ref_cnt;
        std::vector<float>   ref_wts, ref_sg;
        cpu_router_ref(h_logits.data(), c.ld, h_sg_in.data(), c.T, c.ne, c.k0, c.ng, c.ngu, c.k_il, ref_sel, ref_wts,
                       ref_sg, &ref_cnt);

        dev_arr<float>   d_logits(ops, 0, h_logits);
        dev_arr<float>   d_sg_in(ops, 0, h_sg_in);
        dev_arr<int32_t> d_sel(ops, 0, (size_t) c.T * (size_t) c.k0);
        dev_arr<float>   d_wts(ops, 0, (size_t) c.T * (size_t) c.k0);
        dev_arr<float>   d_sg(ops, 0, (size_t) c.T);
        dev_arr<int32_t> d_cnt(ops, 0, (size_t) c.ne);
        d_cnt.zero();

        q4a_router r{};
        r.logits       = d_logits.p;
        r.ld           = c.ld;
        r.sg_logit     = d_sg_in.p;
        r.T            = c.T;
        r.ne           = c.ne;
        r.k0           = c.k0;
        r.k_il         = c.k_il;
        r.n_groups     = c.ng;
        r.n_group_used = c.ngu;
        r.sel          = d_sel.p;
        r.wts          = d_wts.p;
        r.sg           = d_sg.p;
        r.counts       = d_cnt.p;

        ops.router(l, r);
        ops.sync(l);

        const auto got_sel = d_sel.download();
        const auto got_wts = d_wts.download();
        const auto got_sg  = d_sg.download();
        const auto got_cnt = d_cnt.download();

        CHECK(got_sel == ref_sel, c.label);
        CHECK(got_cnt == ref_cnt, c.label);
        const parity_err ew  = compare_vec(got_wts.data(), ref_wts.data(), ref_wts.size());
        const parity_err esg = compare_vec(got_sg.data(), ref_sg.data(), ref_sg.size());
        worst_w_abs          = std::max(worst_w_abs, ew.max_abs);
        worst_sg_abs         = std::max(worst_sg_abs, esg.max_abs);
        CHECK(ew.non_fin == 0 && ew.max_abs < 2e-6, c.label);
        CHECK(esg.non_fin == 0 && esg.max_abs < 2e-6, c.label);

        // Verify 0-ULP bit-exact equivalence against canonical q4g_router for ne in 257..512, ng <= 1.
        if (q4g_router_512_supported(r)) {
            dev_arr<int32_t> d_sel_c(ops, 0, (size_t) c.T * (size_t) c.k0);
            dev_arr<float>   d_wts_c(ops, 0, (size_t) c.T * (size_t) c.k0);
            dev_arr<float>   d_sg_c(ops, 0, (size_t) c.T);
            q4a_router       rc = r;
            rc.sel              = d_sel_c.p;
            rc.wts              = d_wts_c.p;
            rc.sg               = d_sg_c.p;
            rc.counts           = nullptr;
            q4g_router(nullptr, rc);
            Q4G_CHECK(Q4G(DeviceSynchronize)());
            const auto c_sel = d_sel_c.download();
            const auto c_wts = d_wts_c.download();
            const auto c_sg  = d_sg_c.download();
            const bool eq    = (c_sel == got_sel) &&
                               (std::memcmp(c_wts.data(), got_wts.data(), c_wts.size() * sizeof(float)) == 0) &&
                               (std::memcmp(c_sg.data(), got_sg.data(), c_sg.size() * sizeof(float)) == 0);
            all_canon_bit_eq = all_canon_bit_eq && eq;
            CHECK(eq, "q4k_router_512 bit-identical to canonical q4k_router");
        }

        // Repeatability check (5 consecutive runs bit-identical).
        if (c.T == 7) {
            r.counts = nullptr;
            for (int rep = 0; rep < 5; ++rep) {
                ops.router(l, r);
                ops.sync(l);
                const auto rs = d_sel.download();
                const auto rw = d_wts.download();
                CHECK(rs == got_sel && std::memcmp(rw.data(), got_wts.data(), rw.size() * sizeof(float)) == 0,
                      "router_512 repeatability");
            }
        }
    }
    std::printf("[PASS] test_w1_router_512 (7 configs, max_wts_err=%.3e, max_sg_err=%.3e, canon_0ulp=%s)\n",
                worst_w_abs, worst_sg_abs, all_canon_bit_eq ? "YES" : "NO");
}

// ----------------------------------------------------------------------------------------------------------------
// Test 3: W1 Async H2D PLE Side-Table Staging & GPU Raw Row Decode

void test_w1_ple_staging_and_decode(q4_dev_ops & ops) {
    rng_t     rng(0x91e001ull);
    q4_launch compute_l{};
    compute_l.dev   = 0;
    compute_l.queue = q4_queue_compute;

    // Part A: Direct-I/O file-backed side table + double-buffered async H2D decoded staging.
    const uint64_t n_table_rows = 64u;
    const uint32_t values       = 128u;
    const float    gscale       = 0.375f;
    const uint64_t enc_bytes    = maya::side::row_bytes(maya::side::row_q8_0, values);

    std::vector<uint8_t> file_bytes((size_t) (n_table_rows * enc_bytes), 0);
    std::vector<float>   src_row(values);
    for (uint64_t r = 0; r < n_table_rows; ++r) {
        rng.fill(src_row, -1.5f, 1.5f);
        maya::side::encode_row(maya::side::row_q8_0, values, src_row.data(), gscale,
                               file_bytes.data() + (size_t) (r * enc_bytes));
    }

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / ("maya_w1_ple_stage_test_" + std::to_string((uint64_t) rng.u32()) + ".bin");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(file_bytes.data()), (std::streamsize) file_bytes.size());
    }

    maya::side::table_desc td{};
    td.struct_size = sizeof(td);
    td.kind        = 1u;
    td.type        = maya::side::row_q8_0;
    td.rows        = n_table_rows;
    td.values      = values;
    td.encoded     = (uint32_t) enc_bytes;
    td.scale       = gscale;
    td.flags       = 1u;

    std::string err;
    auto        reader = maya::side::open_file(tmp_path.string().c_str(), td, 4u * enc_bytes, true, &err);
    CHECK(reader != nullptr, "open_file PLE side-table");
    if (reader != nullptr) {
        const size_t   batch_rows = 8u;
        q4g_ple_stager stager(ops, 0, batch_rows, (size_t) values * sizeof(float), 2u);
        dev_arr<float> d_dst0(ops, 0, batch_rows * values);
        dev_arr<float> d_dst1(ops, 0, batch_rows * values);

        bool all_bit_eq = true;
        for (int b = 0; b < 8; ++b) {
            std::vector<uint32_t> ids(batch_rows);
            for (size_t i = 0; i < batch_rows; ++i) {
                ids[i] = (uint32_t) ((b * 7 + (int) i * 11) % (int) n_table_rows);
            }
            std::vector<float> ref(batch_rows * values);
            reader->gather(ids.data(), batch_rows, ref.data(), true);

            dev_arr<float> & dst = (b & 1) ? d_dst1 : d_dst0;
            stager.stage_decoded_async(*reader, ids.data(), batch_rows, dst.p, compute_l, true);
            ops.sync(compute_l);
            const auto got = dst.download();
            const bool eq  = std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0;
            all_bit_eq     = all_bit_eq && eq;
            CHECK(eq, "async decoded PLE H2D matches CPU reader.gather bit-for-bit");
        }
        stager.flush();
        const auto st = stager.stats();
        const auto rc = reader->stats();
        CHECK(st.batches_staged == 8u && st.rows_staged == 64u, "stager batch/row counters");
        CHECK(reader->resident_bytes() <= reader->budget_bytes(), "R2 bounded cache budget");
        CHECK(reader->check().empty(), "side-table reader invariants");
        CHECK(rc.rows_read > 0u, "side-table read from file");
        CHECK(all_bit_eq, "all 8 double-buffered batches bit-identical");
    }
    reader.reset();
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    // Part B: Async raw-encoded H2D staging + GPU q4g_side_decode across ALL 7 side-table row formats.
    const maya::side::row_type all_types[] = {
        maya::side::row_f32,  maya::side::row_f16,   maya::side::row_bf16, maya::side::row_int8,
        maya::side::row_q8_0, maya::side::row_mxfp8, maya::side::row_nvfp4,
    };
    double worst_dec_abs = 0.0;
    for (maya::side::row_type rt : all_types) {
        const uint32_t n_rows = 12u;
        const uint64_t rb     = maya::side::row_bytes(rt, values);
        std::vector<uint8_t> raw((size_t) (n_rows * rb), 0);
        std::vector<float>   ref((size_t) n_rows * values, 0.0f);
        for (uint32_t r = 0; r < n_rows; ++r) {
            rng.fill(src_row, -3.0f, 3.0f);
            maya::side::encode_row(rt, values, src_row.data(), gscale, raw.data() + (size_t) (r * rb));
            maya::side::decode_row(rt, values, raw.data() + (size_t) (r * rb), gscale, ref.data() + (size_t) r * values);
        }

        maya::side::table_desc tdesc{};
        tdesc.struct_size = sizeof(tdesc);
        tdesc.kind        = 1u;
        tdesc.type        = rt;
        tdesc.rows        = n_rows;
        tdesc.values      = values;
        tdesc.encoded     = (uint32_t) rb;
        tdesc.scale       = gscale;

        maya::side::Reader mem_reader(tdesc, maya::side::memory_source(raw.data(), raw.size()), 4u * rb);
        q4g_ple_stager     raw_stager(ops, 0, n_rows, (size_t) rb, 2u);
        dev_arr<uint8_t>   d_raw(ops, 0, (size_t) (n_rows * rb));
        dev_arr<float>     d_out(ops, 0, (size_t) n_rows * values);
        std::vector<uint32_t> ids(n_rows);
        for (uint32_t r = 0; r < n_rows; ++r) {
            ids[r] = r;
        }
        raw_stager.stage_raw_async(mem_reader, ids.data(), n_rows, d_raw.p, compute_l, true);
        ops.sync(compute_l);

        q4a_side_decode sd{};
        sd.raw       = d_raw.p;
        sd.out       = d_out.p;
        sd.row_bytes = rb;
        sd.n_rows    = n_rows;
        sd.values    = values;
        sd.type      = rt;
        sd.scale     = gscale;
        q4g_side_decode(nullptr, sd);
        Q4G_CHECK(Q4G(DeviceSynchronize)());
        raw_stager.flush();

        const auto       got = d_out.download();
        const parity_err pe  = compare_vec(got.data(), ref.data(), ref.size());
        worst_dec_abs        = std::max(worst_dec_abs, pe.max_abs);
        CHECK(pe.non_fin == 0 && pe.max_abs <= 1e-6, "q4g_side_decode matches maya::side::decode_row");
    }
    std::printf("[PASS] test_w1_ple_staging_and_decode (O_DIRECT 8 batches 0-ULP, all 7 formats max_abs=%.3e)\n",
                worst_dec_abs);
}

// ----------------------------------------------------------------------------------------------------------------
// Test 4: W2 Post-SiLU Clamp & All 8 Core Epilogue Variants

void test_w2_epilogue_ext(q4_dev_ops & ops) {
    rng_t     rng(0xe91001ull);
    q4_launch l{};

    struct shape_t {
        uint32_t rows, cols;
    };
    const shape_t shapes[] = {{1u, 13u}, {7u, 513u}, {16u, 1024u}};
    double        worst_abs = 0.0;
    double        worst_clamp_abs = 0.0;

    for (const shape_t & sh : shapes) {
        const size_t       n = (size_t) sh.rows * sh.cols;
        std::vector<float> ha(n), hb(n), ref(n);
        rng.fill(ha, -14.0f, 14.0f);
        rng.fill(hb, -3.0f, 3.0f);
        // Inject boundary values right around clamp limits and 0.
        ha[0] = -12.0f;
        ha[1] = 0.0f;
        ha[2] = 7.0f;
        ha[3] = 15.0f;

        dev_arr<float> da(ops, 0, ha);
        dev_arr<float> db(ops, 0, hb);
        dev_arr<float> dout(ops, 0, n);

        for (uint32_t v = MAYA_EPI_NONE; v <= MAYA_EPI_SCALE; ++v) {
            maya_epilogue_desc d_cpu{};
            d_cpu.struct_size = sizeof(d_cpu);
            d_cpu.layer       = 0;
            d_cpu.rows        = sh.rows;
            d_cpu.cols        = sh.cols;
            d_cpu.variant     = v;
            d_cpu.alpha       = 1.702f;
            d_cpu.beta        = 1.0f;
            d_cpu.clamp_lo    = -7.0f;
            d_cpu.clamp_hi    = 7.0f;
            d_cpu.scale       = 0.35f;
            d_cpu.a           = ha.data();
            d_cpu.b           = hb.data();
            d_cpu.out         = ref.data();
            CHECK(maya_core_ref_epilogue(&d_cpu) == 0, "cpu ref epilogue");

            maya_epilogue_desc d_gpu = d_cpu;
            d_gpu.a                  = da.p;
            d_gpu.b                  = db.p;
            d_gpu.out                = dout.p;
            ops.epilogue_ext(l, d_gpu);
            ops.sync(l);

            const auto       got = dout.download();
            const parity_err pe  = compare_vec(got.data(), ref.data(), n);
            worst_abs            = std::max(worst_abs, pe.max_abs);
            if (v == MAYA_EPI_SILU_CLAMP || v == MAYA_EPI_SWIGLU_CLAMP) {
                worst_clamp_abs = std::max(worst_clamp_abs, pe.max_abs);
            }
            CHECK(pe.non_fin == 0 && pe.max_abs < 2e-5 && pe.max_rel < 2e-6, "epilogue_ext GPU vs CPU");
        }
    }

    // Contract Gate G3: NaN propagation in SILU_CLAMP and SWIGLU_CLAMP.
    {
        std::vector<float> ha = {std::numeric_limits<float>::quiet_NaN(), 10.0f, -10.0f, 1.0f};
        std::vector<float> hb = {2.0f, 1.5f, -1.5f, 3.0f};
        dev_arr<float>     da(ops, 0, ha), db(ops, 0, hb), dout(ops, 0, 4u);
        maya_epilogue_desc d{};
        d.struct_size = sizeof(d);
        d.rows        = 1;
        d.cols        = 4;
        d.variant     = MAYA_EPI_SWIGLU_CLAMP;
        d.clamp_lo    = -7.0f;
        d.clamp_hi    = 7.0f;
        d.a           = da.p;
        d.b           = db.p;
        d.out         = dout.p;
        ops.epilogue_ext(l, d);
        ops.sync(l);
        const auto got = dout.download();
        CHECK(std::isnan(got[0]), "G3: NaN propagates through SWIGLU_CLAMP");
        CHECK(std::fabs(got[1] - 7.0f * 1.5f) < 1e-5f, "SWIGLU_CLAMP saturates high");
        CHECK(std::fabs(got[2] - q4x_silu(-10.0f) * (-1.5f)) < 1e-5f, "SWIGLU_CLAMP preserves negative silu");
    }

    // Contract Gate G2: row invariance (row 0 alone vs inside rows=16) and 5-run repeatability.
    {
        const uint32_t     cols = 256u;
        std::vector<float> ha(16u * cols), hb(16u * cols);
        rng.fill(ha, -10.0f, 10.0f);
        rng.fill(hb, -2.0f, 2.0f);
        dev_arr<float>     da(ops, 0, ha), db(ops, 0, hb), dout16(ops, 0, 16u * cols), dout1(ops, 0, cols);
        maya_epilogue_desc d{};
        d.struct_size = sizeof(d);
        d.rows        = 16u;
        d.cols        = cols;
        d.variant     = MAYA_EPI_SWIGLU_CLAMP;
        d.clamp_lo    = -7.0f;
        d.clamp_hi    = 7.0f;
        d.a           = da.p;
        d.b           = db.p;
        d.out         = dout16.p;
        ops.epilogue_ext(l, d);
        ops.sync(l);
        const auto r16 = dout16.download();

        d.rows = 1u;
        d.out  = dout1.p;
        ops.epilogue_ext(l, d);
        ops.sync(l);
        const auto r1 = dout1.download();
        CHECK(std::memcmp(r1.data(), r16.data(), cols * sizeof(float)) == 0, "G2: epilogue row invariance bit-exact");

        for (int rep = 0; rep < 5; ++rep) {
            ops.epilogue_ext(l, d);
            ops.sync(l);
            const auto rr = dout1.download();
            CHECK(std::memcmp(r1.data(), rr.data(), cols * sizeof(float)) == 0, "G2: epilogue repeatability");
        }
    }

    std::printf("[PASS] test_w2_epilogue_ext (8 variants x 3 shapes + G2/G3, max_abs=%.3e, clamp_max_abs=%.3e)\n",
                worst_abs, worst_clamp_abs);
}

// ----------------------------------------------------------------------------------------------------------------
// Test 5: W2 Mixed Gate/Up Quant MoE Dispatch

void test_w2_mixed_gate_up_moe(q4_dev_ops & ops) {
    rng_t     rng(0x521701ull);
    q4_launch l{};

    struct pair_t {
        uint32_t     gt, ut, dt;
        const char * name;
    };
    const pair_t pairs[] = {
        {q4::T_Q8_0,    q4::T_F16,  q4::T_F16,  "Q8_0+F16/F16"},
        {q4::T_Q4_0,    q4::T_BF16, q4::T_Q8_0, "Q4_0+BF16/Q8_0"},
        {q4::T_F16,     q4::T_Q8_0, q4::T_Q8_0, "F16+Q8_0/Q8_0"},
        {q4::T_F8_E4M3, q4::T_F32,  q4::T_F16,  "F8_E4M3+F32/F16"},
        {q4::T_Q5_0,    q4::T_Q8_0, q4::T_Q8_0, "Q5_0+Q8_0/Q8_0"},
        {q4::T_Q4_K,    q4::T_Q6_K, q4::T_Q6_K, "Q4_K+Q6_K/Q6_K"},
        {q4::T_IQ4_XS,  q4::T_Q4_K, q4::T_Q4_K, "IQ4_XS+Q4_K/Q4_K"},
    };

    const int T      = 6;
    const int n_embd = 256;
    const int n_ff   = 256;
    const int ne     = 16;
    const int k0     = 4;
    const int k_il   = 4;

    double worst_act_abs = 0.0;
    double worst_out_abs = 0.0;
    bool   slots_bit_eq  = true;

    for (const pair_t & pr : pairs) {
        std::vector<float> h_cur((size_t) T * (size_t) n_embd);
        std::vector<float> h_sh((size_t) T * (size_t) n_embd);
        rng.fill(h_cur, -1.2f, 1.2f);
        rng.fill(h_sh, -0.5f, 0.5f);

        std::vector<int32_t> h_sel((size_t) T * (size_t) k0);
        std::vector<float>   h_wts((size_t) T * (size_t) k0);
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
            for (int j = 0; j < k0; ++j) {
                h_sel[(size_t) t * (size_t) k0 + (size_t) j] = (t * 3 + j * 4) % ne;
                h_wts[(size_t) t * (size_t) k0 + (size_t) j] = 0.1f + 0.15f * (float) (j + 1);
                s += h_wts[(size_t) t * (size_t) k0 + (size_t) j];
            }
            for (int j = 0; j < k0; ++j) {
                h_wts[(size_t) t * (size_t) k0 + (size_t) j] /= s;
            }
        }

        const uint64_t       g_es = q4::row_bytes(pr.gt, n_embd) * (uint64_t) n_ff;
        const uint64_t       u_es = q4::row_bytes(pr.ut, n_embd) * (uint64_t) n_ff;
        const uint64_t       d_es = q4::row_bytes(pr.dt, n_ff) * (uint64_t) n_embd;
        std::vector<uint8_t> g_enc((size_t) ne * (size_t) g_es);
        std::vector<uint8_t> u_enc((size_t) ne * (size_t) u_es);
        std::vector<uint8_t> d_enc((size_t) ne * (size_t) d_es);
        std::vector<float>   g_deq((size_t) ne * (size_t) n_ff * (size_t) n_embd);
        std::vector<float>   u_deq((size_t) ne * (size_t) n_ff * (size_t) n_embd);
        std::vector<float>   d_deq((size_t) ne * (size_t) n_embd * (size_t) n_ff);
        std::vector<float>   tmp_w((size_t) n_ff * (size_t) n_embd);
        std::vector<uint8_t> e_buf;
        std::vector<float>   q_buf;
        for (int e = 0; e < ne; ++e) {
            rng.fill(tmp_w, -0.5f, 0.5f);
            quantize_matrix(pr.gt, n_embd, n_ff, tmp_w, e_buf, q_buf);
            std::memcpy(g_enc.data() + (size_t) e * (size_t) g_es, e_buf.data(), e_buf.size());
            std::memcpy(g_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd, q_buf.data(),
                        q_buf.size() * sizeof(float));

            rng.fill(tmp_w, -0.5f, 0.5f);
            quantize_matrix(pr.ut, n_embd, n_ff, tmp_w, e_buf, q_buf);
            std::memcpy(u_enc.data() + (size_t) e * (size_t) u_es, e_buf.data(), e_buf.size());
            std::memcpy(u_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd, q_buf.data(),
                        q_buf.size() * sizeof(float));

            rng.fill(tmp_w, -0.4f, 0.4f);
            quantize_matrix(pr.dt, n_ff, n_embd, tmp_w, e_buf, q_buf);
            std::memcpy(d_enc.data() + (size_t) e * (size_t) d_es, e_buf.data(), e_buf.size());
            std::memcpy(d_deq.data() + (size_t) e * (size_t) n_embd * (size_t) n_ff, q_buf.data(),
                        q_buf.size() * sizeof(float));
        }

        // Upload to device.
        dev_arr<uint8_t> d_g(ops, 0, g_enc), d_u(ops, 0, u_enc), d_d(ops, 0, d_enc);
        dev_arr<float>   d_cur(ops, 0, h_cur), d_sh(ops, 0, h_sh), d_wts(ops, 0, h_wts);
        dev_arr<int32_t> d_sel(ops, 0, h_sel);
        dev_arr<float>   d_act(ops, 0, (size_t) T * (size_t) k0 * (size_t) n_ff);
        dev_arr<float>   d_act_slots(ops, 0, (size_t) T * (size_t) k0 * (size_t) n_ff);
        dev_arr<float>   d_lane(ops, 0, (size_t) T * (size_t) k0 * (size_t) n_embd);
        dev_arr<float>   d_out(ops, 0, (size_t) T * (size_t) n_embd);

        const int32_t    n_tiles = q4a_moe_tile_cap(T, k_il, ne);
        dev_arr<int32_t> d_cnt(ops, 0, (size_t) ne);
        dev_arr<int32_t> d_tiles(ops, 0, (size_t) n_tiles * 3u);
        dev_arr<int32_t> d_bucket(ops, 0, (size_t) T * (size_t) k0);

        q4a_moe a{};
        a.gate     = make_expert_wdesc(d_g.p, pr.gt, n_embd, n_ff);
        a.up       = make_expert_wdesc(d_u.p, pr.ut, n_embd, n_ff);
        a.down     = make_expert_wdesc(d_d.p, pr.dt, n_ff, n_embd);
        a.cur      = d_cur.p;
        a.ldx      = n_embd;
        a.T        = T;
        a.sel      = d_sel.p;
        a.lsel     = k0;
        a.k0       = k0;
        a.k_il     = k_il;
        a.wts      = d_wts.p;
        a.lwt      = k0;
        a.act      = d_act.p;
        a.lda      = n_ff;
        a.lane     = d_lane.p;
        a.ldlane   = n_embd;
        a.sh       = d_sh.p;
        a.ldh      = n_embd;
        a.out      = d_out.p;
        a.ldo      = n_embd;
        a.n_ff     = n_ff;
        a.n_embd   = n_embd;
        a.n_expert = ne;
        a.counts   = d_cnt.p;
        a.tiles    = d_tiles.p;
        a.n_tiles  = n_tiles;
        a.bucket   = d_bucket.p;
        a.zero_counts = 1;

        // 1. Dispatch via ops.moe_up (maya_backend_ops_v1) + ops.moe_down.
        ops.moe_up(l, a);
        ops.moe_down(l, a);
        ops.sync(l);

        // Compute FP64 CPU reference for unclamped mixed gate/up + down.
        std::vector<float> ref_act((size_t) T * (size_t) k0 * (size_t) n_ff, 0.0f);
        std::vector<float> ref_out((size_t) T * (size_t) n_embd, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float * x = h_cur.data() + (size_t) t * (size_t) n_embd;
            for (int j = 0; j < k_il; ++j) {
                const int     e    = h_sel[(size_t) t * (size_t) k0 + (size_t) j];
                const int     slot = t * k0 + j;
                const float * wg   = g_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd;
                const float * wu   = u_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd;
                for (int i = 0; i < n_ff; ++i) {
                    double dg = 0.0, du = 0.0;
                    for (int k = 0; k < n_embd; ++k) {
                        dg += (double) wg[(size_t) i * (size_t) n_embd + (size_t) k] * (double) x[k];
                        du += (double) wu[(size_t) i * (size_t) n_embd + (size_t) k] * (double) x[k];
                    }
                    const double sg                          = dg / (1.0 + std::exp(-dg));
                    ref_act[(size_t) slot * (size_t) n_ff + (size_t) i] = (float) (sg * du);
                }
            }
            for (int r = 0; r < n_embd; ++r) {
                double moe = 0.0;
                for (int j = 0; j < k_il; ++j) {
                    const int     e    = h_sel[(size_t) t * (size_t) k0 + (size_t) j];
                    const int     slot = t * k0 + j;
                    const float * wd   = d_deq.data() + ((size_t) e * (size_t) n_embd + (size_t) r) * (size_t) n_ff;
                    double        dd   = 0.0;
                    for (int i = 0; i < n_ff; ++i) {
                        dd += (double) wd[i] * (double) ref_act[(size_t) slot * (size_t) n_ff + (size_t) i];
                    }
                    moe += dd * (double) h_wts[(size_t) t * (size_t) k0 + (size_t) j];
                }
                ref_out[(size_t) t * (size_t) n_embd + (size_t) r] =
                    (float) (moe + (double) h_sh[(size_t) t * (size_t) n_embd + (size_t) r]);
            }
        }

        const auto       got_act = d_act.download();
        const auto       got_out = d_out.download();
        const parity_err ea      = compare_vec(got_act.data(), ref_act.data(), ref_act.size());
        const parity_err eo      = compare_vec(got_out.data(), ref_out.data(), ref_out.size());
        worst_act_abs            = std::max(worst_act_abs, ea.max_abs);
        worst_out_abs            = std::max(worst_out_abs, eo.max_abs);
        CHECK(ea.non_fin == 0 && ea.max_abs < 2e-4 && ea.l2_rel < 2e-5, pr.name);
        CHECK(eo.non_fin == 0 && eo.max_abs < 2e-4 && eo.l2_rel < 2e-5, pr.name);

        // 2. Verify prefill bucketed slot path matches decode path bit-for-bit!
        ops.moe_count(l, a);
        ops.moe_scan(l, a);
        ops.moe_fill(l, a);
        ops.sync(l);
        q4a_moe a_slots = a;
        a_slots.act     = d_act_slots.p;
        q4g_moe_up_slots_mixed(nullptr, a_slots);
        Q4G_CHECK(Q4G(DeviceSynchronize)());
        const auto got_slots = d_act_slots.download();
        const bool eq_slots  = std::memcmp(got_act.data(), got_slots.data(), got_act.size() * sizeof(float)) == 0;
        slots_bit_eq         = slots_bit_eq && eq_slots;
        CHECK(eq_slots, "mixed moe_up_slots bit-identical to decode moe_up_mixed");

        // 3. Verify clamp_mode 1 (MAYA_EPI_SWIGLU_CLAMP) & clamp_mode 2 (post-product clamp) on first pair.
        if (pr.gt == q4::T_Q8_0 && pr.ut == q4::T_F16) {
            const float lim = 0.5f;
            for (int cm : {1, 2}) {
                q4g_moe_up_mixed(nullptr, a, cm, -lim, lim);
                Q4G_CHECK(Q4G(DeviceSynchronize)());
                const auto         got_c = d_act.download();
                std::vector<float> ref_c(ref_act.size(), 0.0f);
                for (int t = 0; t < T; ++t) {
                    const float * x = h_cur.data() + (size_t) t * (size_t) n_embd;
                    for (int j = 0; j < k_il; ++j) {
                        const int     e    = h_sel[(size_t) t * (size_t) k0 + (size_t) j];
                        const int     slot = t * k0 + j;
                        const float * wg   = g_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd;
                        const float * wu   = u_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd;
                        for (int i = 0; i < n_ff; ++i) {
                            double dg = 0.0, du = 0.0;
                            for (int k = 0; k < n_embd; ++k) {
                                dg += (double) wg[(size_t) i * (size_t) n_embd + (size_t) k] * (double) x[k];
                                du += (double) wu[(size_t) i * (size_t) n_embd + (size_t) k] * (double) x[k];
                            }
                            const double sg = dg / (1.0 + std::exp(-dg));
                            if (cm == 1) {
                                const double cg = std::min(std::max(sg, -(double) lim), (double) lim);
                                ref_c[(size_t) slot * (size_t) n_ff + (size_t) i] = (float) (cg * du);
                            } else {
                                const double prd = sg * du;
                                ref_c[(size_t) slot * (size_t) n_ff + (size_t) i] =
                                    (float) std::min(std::max(prd, -(double) lim), (double) lim);
                            }
                        }
                    }
                }
                const parity_err ec = compare_vec(got_c.data(), ref_c.data(), ref_c.size());
                CHECK(ec.non_fin == 0 && ec.max_abs < 2e-4, "mixed moe_up clamped mode");
            }
        }
    }
    std::printf("[PASS] test_w2_mixed_gate_up_moe (7 mixed quant pairs + clamp modes, max_act=%.3e, max_out=%.3e, slots_0ulp=%s)\n",
                worst_act_abs, worst_out_abs, slots_bit_eq ? "YES" : "NO");
}

// ----------------------------------------------------------------------------------------------------------------
// Test 6: W2 KDA Recurrent / Chunked Linear Attention

void test_w2_kda_ext(q4_dev_ops & ops) {
    rng_t     rng(0x4da001ull);
    q4_launch l{};

    struct cfg_t {
        uint32_t     T, H, D, K;
        float        l2_clip;
        const char * label;
    };
    const cfg_t cfgs[] = {
        {1u, 4u, 16u, 1u, 0.0f,  "kda_reg_T1_H4_D16_K1"},
        {7u, 4u, 32u, 4u, 0.75f, "kda_reg_T7_H4_D32_K4_clip"},
        {16u, 8u, 64u, 4u, 0.0f, "kda_reg_T16_H8_D64_K4"},
        {12u, 4u, 128u, 4u, 1.0f, "kda_gen_T12_H4_D128_K4_clip"},
        {1u, 4u, 128u, 4u, 0.0f, "kda_gen_T1_H4_D128_K4"},
    };

    double worst_out_abs   = 0.0;
    double worst_state_abs = 0.0;
    double worst_chunk_abs = 0.0;

    for (const cfg_t & c : cfgs) {
        const uint32_t     E       = c.H * c.D;
        const size_t       st_size = (size_t) c.H * c.D * c.D + (size_t) (c.K - 1u) * 3u * E;
        std::vector<float> hq((size_t) c.T * E), hk((size_t) c.T * E), hv((size_t) c.T * E);
        std::vector<float> hdec((size_t) c.T * c.H), hbet((size_t) c.T * c.H);
        std::vector<float> hcw(c.K > 1u ? (size_t) c.K * 3u * E : 1u);
        std::vector<float> hstate_init(st_size);
        rng.fill(hq, -0.5f, 0.5f);
        rng.fill(hk, -0.4f, 0.4f);
        rng.fill(hv, -0.6f, 0.6f);
        rng.fill(hdec, -2.5f, -0.05f);
        rng.fill(hbet, -0.1f, 1.1f);  // tests [0, 1] clamping too
        rng.fill(hcw, -0.35f, 0.35f);
        rng.fill(hstate_init, -0.2f, 0.2f);

        std::vector<float> ref_out((size_t) c.T * E, 0.0f);
        std::vector<float> ref_state = hstate_init;

        maya_kda_desc d_cpu{};
        d_cpu.struct_size = sizeof(d_cpu);
        d_cpu.layer       = 0;
        d_cpu.tokens      = c.T;
        d_cpu.n_embd      = E;
        d_cpu.n_head      = c.H;
        d_cpu.head_dim    = c.D;
        d_cpu.conv_kernel = c.K;
        d_cpu.causal      = 1u;
        d_cpu.l2_clip     = c.l2_clip;
        d_cpu.eps         = 1e-6f;
        d_cpu.q           = hq.data();
        d_cpu.k           = hk.data();
        d_cpu.v           = hv.data();
        d_cpu.decay       = hdec.data();
        d_cpu.beta        = hbet.data();
        d_cpu.conv_weight = c.K > 1u ? hcw.data() : nullptr;
        d_cpu.out         = ref_out.data();
        d_cpu.state       = ref_state.data();
        d_cpu.state_reset = 0u;  // carry non-zero initial state!
        CHECK(maya_core_ref_kda(&d_cpu) == 0, c.label);

        dev_arr<float> dq(ops, 0, hq), dk(ops, 0, hk), dv(ops, 0, hv);
        dev_arr<float> ddec(ops, 0, hdec), dbet(ops, 0, hbet), dcw(ops, 0, hcw);
        dev_arr<float> dout(ops, 0, (size_t) c.T * E), dstate(ops, 0, hstate_init);

        maya_kda_desc d_gpu = d_cpu;
        d_gpu.q             = dq.p;
        d_gpu.k             = dk.p;
        d_gpu.v             = dv.p;
        d_gpu.decay         = ddec.p;
        d_gpu.beta          = dbet.p;
        d_gpu.conv_weight   = c.K > 1u ? dcw.p : nullptr;
        d_gpu.out           = dout.p;
        d_gpu.state         = dstate.p;
        ops.kda_ext(l, d_gpu);
        ops.sync(l);

        const auto       got_out = dout.download();
        const auto       got_st  = dstate.download();
        const parity_err eo      = compare_vec(got_out.data(), ref_out.data(), ref_out.size());
        const parity_err es      = compare_vec(got_st.data(), ref_state.data(), ref_state.size());
        worst_out_abs            = std::max(worst_out_abs, eo.max_abs);
        worst_state_abs          = std::max(worst_state_abs, es.max_abs);
        CHECK(eo.non_fin == 0 && eo.max_abs < 5e-5 && eo.l2_rel < 2e-5, c.label);
        CHECK(es.non_fin == 0 && es.max_abs < 5e-5 && es.l2_rel < 2e-5, c.label);

        // Chunk invariance on GPU: prefill(T-3) + decode(1) + decode(1) + decode(1) with state_reset=1 on first!
        if (c.T >= 7u) {
            std::vector<float> ref_reset_out((size_t) c.T * E, 0.0f);
            std::vector<float> ref_reset_st(st_size, 99.0f);
            maya_kda_desc      dr = d_cpu;
            dr.out                = ref_reset_out.data();
            dr.state              = ref_reset_st.data();
            dr.state_reset        = 1u;
            CHECK(maya_core_ref_kda(&dr) == 0, "kda reset ref");

            dstate.upload(std::vector<float>(st_size, 99.0f));
            dout.zero();
            const uint32_t splits[] = {c.T - 3u, 1u, 1u, 1u};
            uint32_t       pos      = 0u;
            for (int si = 0; si < 4; ++si) {
                const uint32_t tc = splits[si];
                maya_kda_desc  ds = d_gpu;
                ds.tokens         = tc;
                ds.q              = dq.p + (size_t) pos * E;
                ds.k              = dk.p + (size_t) pos * E;
                ds.v              = dv.p + (size_t) pos * E;
                ds.decay          = ddec.p + (size_t) pos * c.H;
                ds.beta           = dbet.p + (size_t) pos * c.H;
                ds.out            = dout.p + (size_t) pos * E;
                ds.state          = dstate.p;
                ds.state_reset    = (si == 0) ? 1u : 0u;
                ops.kda_ext(l, ds);
                pos += tc;
            }
            ops.sync(l);
            const auto       chunk_out = dout.download();
            const auto       chunk_st  = dstate.download();
            const parity_err eco       = compare_vec(chunk_out.data(), ref_reset_out.data(), ref_reset_out.size());
            const parity_err ecs       = compare_vec(chunk_st.data(), ref_reset_st.data(), ref_reset_st.size());
            worst_chunk_abs            = std::max(worst_chunk_abs, std::max(eco.max_abs, ecs.max_abs));
            CHECK(eco.non_fin == 0 && eco.max_abs < 5e-5, "kda GPU chunk invariance out");
            CHECK(ecs.non_fin == 0 && ecs.max_abs < 5e-5, "kda GPU chunk invariance state");
        }
    }
    std::printf("[PASS] test_w2_kda_ext (5 configs reg64+gen128 + chunk invariance, max_out=%.3e, max_st=%.3e, max_chunk=%.3e)\n",
                worst_out_abs, worst_state_abs, worst_chunk_abs);
}

// ----------------------------------------------------------------------------------------------------------------
// Test 7: W2 MLA Compressed-Latent Decode & Tiled Prefill

void test_w2_mla_ext(q4_dev_ops & ops) {
    rng_t     rng(0x31a001ull);
    q4_launch l{};

    struct cfg_t {
        uint32_t     T, H, DN, DR, DV, R;
        uint32_t     causal, l2_clip;
        float        l2_val;
        bool         use_proj;
        const char * label;
    };
    const cfg_t cfgs[] = {
        {1u,  4u,  32u,  16u, 32u,  24u,  1u, 0u, 0.0f, true,  "mla_dec_T1_R24_D32"},
        {7u,  4u,  32u,  16u, 32u,  24u,  1u, 1u, 1.5f, true,  "mla_dec_T7_R24_clip"},
        {6u,  4u,  24u,  16u, 24u,  24u,  0u, 0u, 0.0f, false, "mla_dec_T6_direct_noncausal"},
        {1u,  16u, 128u, 64u, 128u, 512u, 1u, 0u, 0.0f, true,  "mla_dec_W2_T1_H16_R512"},
        {16u, 8u,  128u, 64u, 128u, 512u, 1u, 0u, 0.0f, true,  "mla_pf_W2_T16_H8_R512"},
        {37u, 4u,  64u,  32u, 64u,  128u, 1u, 1u, 2.0f, true,  "mla_pf_odd_T37_R128_clip"},
        {19u, 4u,  64u,  32u, 64u,  64u,  0u, 0u, 0.0f, false, "mla_pf_T19_direct_noncausal"},
    };

    double worst_abs    = 0.0;
    double worst_pf_dec = 0.0;

    for (const cfg_t & c : cfgs) {
        std::vector<float> hqn((size_t) c.T * c.H * c.DN);
        std::vector<float> hqr((size_t) c.T * c.H * c.DR);
        std::vector<float> hlat((size_t) c.T * c.R);
        std::vector<float> hkr((size_t) c.T * c.DR);
        std::vector<float> hwuk(c.use_proj ? (size_t) c.H * c.DN * c.R : 1u);
        std::vector<float> hwuv(c.use_proj ? (size_t) c.H * c.DV * c.R : 1u);
        rng.fill(hqn, -0.4f, 0.4f);
        rng.fill(hqr, -0.4f, 0.4f);
        rng.fill(hlat, -0.4f, 0.4f);
        rng.fill(hkr, -0.4f, 0.4f);
        const float wscale = 1.0f / std::sqrt((float) c.R);
        rng.fill(hwuk, -wscale, wscale);
        rng.fill(hwuv, -wscale, wscale);

        std::vector<float> ref_out((size_t) c.T * c.H * c.DV, 0.0f);
        maya_mla_desc      d_cpu{};
        d_cpu.struct_size   = sizeof(d_cpu);
        d_cpu.layer         = 0;
        d_cpu.tokens        = c.T;
        d_cpu.n_head        = c.H;
        d_cpu.qk_nope_dim   = c.DN;
        d_cpu.qk_rope_dim   = c.DR;
        d_cpu.v_head_dim    = c.DV;
        d_cpu.kv_lora_rank  = c.R;
        d_cpu.causal        = c.causal;
        d_cpu.l2_clip       = c.l2_clip;
        d_cpu.l2_clip_value = c.l2_val;
        d_cpu.scale         = 0.0f;  // default 1 / sqrt(DN + DR)
        d_cpu.q_nope        = hqn.data();
        d_cpu.q_rope        = hqr.data();
        d_cpu.kv_latent     = hlat.data();
        d_cpu.k_rope        = hkr.data();
        d_cpu.w_uk          = c.use_proj ? hwuk.data() : nullptr;
        d_cpu.w_uv          = c.use_proj ? hwuv.data() : nullptr;
        d_cpu.out           = ref_out.data();
        CHECK(maya_core_ref_mla(&d_cpu) == 0, c.label);

        dev_arr<float> dqn(ops, 0, hqn), dqr(ops, 0, hqr), dlat(ops, 0, hlat), dkr(ops, 0, hkr);
        dev_arr<float> dwuk(ops, 0, hwuk), dwuv(ops, 0, hwuv);
        dev_arr<float> dout(ops, 0, (size_t) c.T * c.H * c.DV);

        maya_mla_desc d_gpu = d_cpu;
        d_gpu.q_nope        = dqn.p;
        d_gpu.q_rope        = dqr.p;
        d_gpu.kv_latent     = dlat.p;
        d_gpu.k_rope        = dkr.p;
        d_gpu.w_uk          = c.use_proj ? dwuk.p : nullptr;
        d_gpu.w_uv          = c.use_proj ? dwuv.p : nullptr;
        d_gpu.out           = dout.p;

        ops.mla_ext(l, d_gpu);
        ops.sync(l);
        const auto       got = dout.download();
        const parity_err pe  = compare_vec(got.data(), ref_out.data(), ref_out.size());
        worst_abs            = std::max(worst_abs, pe.max_abs);
        CHECK(pe.non_fin == 0 && pe.max_abs < 5e-5 && pe.l2_rel < 5e-5, c.label);

        // Cross-check prefill kernel vs decode kernel explicitly when T > 8!
        if (q4g_mla_prefill_supported(d_gpu)) {
            dev_arr<float> dout_dec(ops, 0, (size_t) c.T * c.H * c.DV);
            maya_mla_desc  dd = d_gpu;
            dd.out            = dout_dec.p;
            q4g_mla_decode(nullptr, dd);
            Q4G_CHECK(Q4G(DeviceSynchronize)());
            const auto       got_dec = dout_dec.download();
            const parity_err pd      = compare_vec(got.data(), got_dec.data(), got.size());
            worst_pf_dec             = std::max(worst_pf_dec, pd.max_abs);
            CHECK(pd.non_fin == 0 && pd.max_abs < 2e-5, "mla_prefill matches mla_decode");
        }

        // Repeatability check (5 runs bit-identical).
        if (c.T == 16u) {
            for (int rep = 0; rep < 5; ++rep) {
                ops.mla_ext(l, d_gpu);
                ops.sync(l);
                const auto rr = dout.download();
                CHECK(std::memcmp(rr.data(), got.data(), rr.size() * sizeof(float)) == 0, "mla_prefill repeatability");
            }
        }
    }
    std::printf("[PASS] test_w2_mla_ext (7 configs incl. H16/R512 decode+prefill, max_cpu_err=%.3e, pf_vs_dec=%.3e)\n",
                worst_abs, worst_pf_dec);
}

// ----------------------------------------------------------------------------------------------------------------
// Test 8: Multi-Layer W1 & W2 Forward Steps on GPU vs CPU Reference

void test_multilayer_w1_w2_forward(q4_dev_ops & ops) {
    rng_t     rng(0x881201ull);
    q4_launch l{};
    l.dev   = 0;
    l.queue = q4_queue_compute;

    // --- Part A: 4-Layer W1 Step (PLE async H2D + 512-expert top-10 router + MoE) ---
    {
        const int      n_layers = 4;
        const int      T        = 4;
        const int      n_embd   = 128;
        const int      n_ff     = 32;
        const int      ne       = 512;
        const int      k0       = 10;
        const uint32_t ple_rows = 32u;

        // Build side-table (Q8_0) for PLE residual injection.
        const uint64_t       rb = maya::side::row_bytes(maya::side::row_q8_0, (uint32_t) n_embd);
        std::vector<uint8_t> ple_raw((size_t) ple_rows * (size_t) rb, 0);
        std::vector<float>   tmp_row((size_t) n_embd);
        for (uint32_t r = 0; r < ple_rows; ++r) {
            rng.fill(tmp_row, -0.25f, 0.25f);
            maya::side::encode_row(maya::side::row_q8_0, (uint32_t) n_embd, tmp_row.data(), 1.0f,
                                   ple_raw.data() + (size_t) r * (size_t) rb);
        }
        maya::side::table_desc td{};
        td.struct_size = sizeof(td);
        td.kind        = 1u;
        td.type        = maya::side::row_q8_0;
        td.rows        = ple_rows;
        td.values      = (uint32_t) n_embd;
        td.encoded     = (uint32_t) rb;
        td.scale       = 1.0f;
        maya::side::Reader ple_reader(td, maya::side::memory_source(ple_raw.data(), ple_raw.size()), 4u * rb);
        q4g_ple_stager     stager(ops, 0, (size_t) T, (size_t) n_embd * sizeof(float), 2u);

        std::vector<float> h_res((size_t) T * (size_t) n_embd);
        rng.fill(h_res, -0.5f, 0.5f);
        std::vector<float> ref_res = h_res;
        dev_arr<float>     d_res(ops, 0, h_res);
        dev_arr<float>     d_ple(ops, 0, (size_t) T * (size_t) n_embd);
        dev_arr<float>     d_act(ops, 0, (size_t) T * (size_t) k0 * (size_t) n_ff);
        dev_arr<float>     d_lane(ops, 0, (size_t) T * (size_t) k0 * (size_t) n_embd);
        dev_arr<float>     d_out(ops, 0, (size_t) T * (size_t) n_embd);
        dev_arr<int32_t>   d_sel(ops, 0, (size_t) T * (size_t) k0);
        dev_arr<float>     d_wts(ops, 0, (size_t) T * (size_t) k0);
        dev_arr<float>     d_sg(ops, 0, (size_t) T);

        // Shared quantized 512-expert weights (Q8_0 gate, Q8_0 up, F16 down).
        const uint64_t       g_es = q4::row_bytes(q4::T_Q8_0, n_embd) * (uint64_t) n_ff;
        const uint64_t       d_es = q4::row_bytes(q4::T_F16, n_ff) * (uint64_t) n_embd;
        std::vector<uint8_t> g_enc((size_t) ne * (size_t) g_es), u_enc((size_t) ne * (size_t) g_es);
        std::vector<uint8_t> dn_enc((size_t) ne * (size_t) d_es);
        std::vector<float>   g_deq((size_t) ne * (size_t) n_ff * (size_t) n_embd);
        std::vector<float>   u_deq((size_t) ne * (size_t) n_ff * (size_t) n_embd);
        std::vector<float>   dn_deq((size_t) ne * (size_t) n_embd * (size_t) n_ff);
        std::vector<float>   tw((size_t) n_ff * (size_t) n_embd);
        std::vector<uint8_t> eb;
        std::vector<float>   qb;
        for (int e = 0; e < ne; ++e) {
            rng.fill(tw, -0.15f, 0.15f);
            quantize_matrix(q4::T_Q8_0, n_embd, n_ff, tw, eb, qb);
            std::memcpy(g_enc.data() + (size_t) e * (size_t) g_es, eb.data(), eb.size());
            std::memcpy(g_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd, qb.data(), qb.size() * sizeof(float));
            rng.fill(tw, -0.15f, 0.15f);
            quantize_matrix(q4::T_Q8_0, n_embd, n_ff, tw, eb, qb);
            std::memcpy(u_enc.data() + (size_t) e * (size_t) g_es, eb.data(), eb.size());
            std::memcpy(u_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd, qb.data(), qb.size() * sizeof(float));
            rng.fill(tw, -0.15f, 0.15f);
            quantize_matrix(q4::T_F16, n_ff, n_embd, tw, eb, qb);
            std::memcpy(dn_enc.data() + (size_t) e * (size_t) d_es, eb.data(), eb.size());
            std::memcpy(dn_deq.data() + (size_t) e * (size_t) n_embd * (size_t) n_ff, qb.data(), qb.size() * sizeof(float));
        }
        dev_arr<uint8_t> d_g(ops, 0, g_enc), d_u(ops, 0, u_enc), d_d(ops, 0, dn_enc);

        for (int il = 0; il < n_layers; ++il) {
            std::vector<uint32_t> ple_ids((size_t) T);
            for (int t = 0; t < T; ++t) {
                ple_ids[(size_t) t] = (uint32_t) ((il * 5 + t * 3) % (int) ple_rows);
            }
            std::vector<float> h_ple((size_t) T * (size_t) n_embd);
            ple_reader.gather(ple_ids.data(), (size_t) T, h_ple.data(), true);

            // Stage PLE rows asynchronously H2D, then add into d_res on compute stream.
            stager.stage_decoded_async(ple_reader, ple_ids.data(), (size_t) T, d_ple.p, l, true);
            q4a_elem add_op{};
            add_op.op   = q4_elem_add;
            add_op.a    = d_res.p;
            add_op.lda  = n_embd;
            add_op.b    = d_ple.p;
            add_op.ldb  = n_embd;
            add_op.y    = d_res.p;
            add_op.ldy  = n_embd;
            add_op.rows = T;
            add_op.n    = n_embd;
            ops.elem(l, add_op);

            for (size_t i = 0; i < ref_res.size(); ++i) {
                ref_res[i] += h_ple[i];
            }

            // Router logits (deterministic per layer) + 512-expert top-10 routing.
            std::vector<float> h_lg((size_t) T * (size_t) ne), h_sgl((size_t) T);
            rng.fill(h_lg, -2.0f, 2.0f);
            rng.fill(h_sgl, -1.0f, 1.0f);
            dev_arr<float> d_lg(ops, 0, h_lg), d_sgl(ops, 0, h_sgl);

            q4a_router rr{};
            rr.logits   = d_lg.p;
            rr.ld       = ne;
            rr.sg_logit = d_sgl.p;
            rr.T        = T;
            rr.ne       = ne;
            rr.k0       = k0;
            rr.k_il     = k0;
            rr.sel      = d_sel.p;
            rr.wts      = d_wts.p;
            rr.sg       = d_sg.p;
            ops.router(l, rr);

            q4a_moe ma{};
            ma.gate     = make_expert_wdesc(d_g.p, q4::T_Q8_0, n_embd, n_ff);
            ma.up       = make_expert_wdesc(d_u.p, q4::T_Q8_0, n_embd, n_ff);
            ma.down     = make_expert_wdesc(d_d.p, q4::T_F16, n_ff, n_embd);
            ma.cur      = d_res.p;
            ma.ldx      = n_embd;
            ma.T        = T;
            ma.sel      = d_sel.p;
            ma.lsel     = k0;
            ma.k0       = k0;
            ma.k_il     = k0;
            ma.wts      = d_wts.p;
            ma.lwt      = k0;
            ma.act      = d_act.p;
            ma.lda      = n_ff;
            ma.lane     = d_lane.p;
            ma.ldlane   = n_embd;
            ma.sh       = d_res.p;  // residual add via sh!
            ma.ldh      = n_embd;
            ma.out      = d_out.p;
            ma.ldo      = n_embd;
            ma.n_ff     = n_ff;
            ma.n_embd   = n_embd;
            ma.n_expert = ne;
            ops.moe_up(l, ma);
            ops.moe_down(l, ma);
            ops.copy(l, d_res.p, d_out.p, (size_t) T * (size_t) n_embd * sizeof(float));

            // CPU reference for the same layer.
            std::vector<int32_t> rsel;
            std::vector<float>   rwts, rsg;
            cpu_router_ref(h_lg.data(), ne, h_sgl.data(), T, ne, k0, 0, 0, k0, rsel, rwts, rsg, nullptr);
            std::vector<float> next_res(ref_res.size(), 0.0f);
            for (int t = 0; t < T; ++t) {
                const float * x = ref_res.data() + (size_t) t * (size_t) n_embd;
                std::vector<float> acts((size_t) k0 * (size_t) n_ff, 0.0f);
                for (int j = 0; j < k0; ++j) {
                    const int     e  = rsel[(size_t) t * (size_t) k0 + (size_t) j];
                    const float * wg = g_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd;
                    const float * wu = u_deq.data() + (size_t) e * (size_t) n_ff * (size_t) n_embd;
                    for (int i = 0; i < n_ff; ++i) {
                        double dg = 0.0, du = 0.0;
                        for (int k = 0; k < n_embd; ++k) {
                            dg += (double) wg[(size_t) i * (size_t) n_embd + (size_t) k] * (double) x[k];
                            du += (double) wu[(size_t) i * (size_t) n_embd + (size_t) k] * (double) x[k];
                        }
                        acts[(size_t) j * (size_t) n_ff + (size_t) i] = (float) ((dg / (1.0 + std::exp(-dg))) * du);
                    }
                }
                for (int r = 0; r < n_embd; ++r) {
                    double moe = 0.0;
                    for (int j = 0; j < k0; ++j) {
                        const int     e  = rsel[(size_t) t * (size_t) k0 + (size_t) j];
                        const float * wd = dn_deq.data() + ((size_t) e * (size_t) n_embd + (size_t) r) * (size_t) n_ff;
                        double        dd = 0.0;
                        for (int i = 0; i < n_ff; ++i) {
                            dd += (double) wd[i] * (double) acts[(size_t) j * (size_t) n_ff + (size_t) i];
                        }
                        moe += dd * (double) rwts[(size_t) t * (size_t) k0 + (size_t) j];
                    }
                    next_res[(size_t) t * (size_t) n_embd + (size_t) r] = (float) (moe + (double) x[r]);
                }
            }
            ref_res.swap(next_res);
        }
        ops.sync(l);
        stager.flush();
        const auto       got_res = d_res.download();
        const parity_err pe      = compare_vec(got_res.data(), ref_res.data(), ref_res.size());
        CHECK(pe.non_fin == 0 && pe.max_abs < 5e-4 && pe.l2_rel < 2e-4, "4-layer W1 GPU vs CPU forward");
        std::printf("[PASS] test_multilayer_w1_forward (4 layers PLE+512-expert MoE, max_abs=%.3e, l2_rel=%.3e)\n",
                    pe.max_abs, pe.l2_rel);
    }

    // --- Part B: 4-Layer W2 Hybrid Step (KDA -> MLA -> KDA -> MLA + mixed gate/up + SWIGLU_CLAMP) ---
    {
        const uint32_t T    = 6u;
        const uint32_t H    = 4u;
        const uint32_t D    = 32u;
        const uint32_t E    = H * D;
        const uint32_t R    = 24u;
        const uint32_t DR   = 16u;
        const int      n_ff = 64;
        const int      ne   = 16;
        const int      k0   = 4;
        const float    lim  = 3.5f;

        std::vector<float> h_x((size_t) T * E);
        rng.fill(h_x, -0.4f, 0.4f);
        std::vector<float> ref_x = h_x;
        dev_arr<float>     d_x(ops, 0, h_x);

        // KDA state & params (shared shape across KDA layers 0, 2).
        const size_t       kda_st_n = (size_t) H * D * D + 3u * 3u * E;
        std::vector<float> h_cw(4u * 3u * E), h_dec((size_t) T * H), h_bet((size_t) T * H);
        rng.fill(h_cw, -0.2f, 0.2f);
        rng.fill(h_dec, -1.5f, -0.1f);
        rng.fill(h_bet, 0.1f, 0.9f);
        dev_arr<float> d_cw(ops, 0, h_cw), d_dec(ops, 0, h_dec), d_bet(ops, 0, h_bet);

        // MLA params (shared shape across MLA layers 1, 3).
        std::vector<float> h_qr((size_t) T * H * DR), h_lat((size_t) T * R), h_kr((size_t) T * DR);
        std::vector<float> h_wuk((size_t) H * D * R), h_wuv((size_t) H * D * R);
        rng.fill(h_qr, -0.3f, 0.3f);
        rng.fill(h_lat, -0.3f, 0.3f);
        rng.fill(h_kr, -0.3f, 0.3f);
        rng.fill(h_wuk, -0.15f, 0.15f);
        rng.fill(h_wuv, -0.15f, 0.15f);
        dev_arr<float> d_qr(ops, 0, h_qr), d_lat(ops, 0, h_lat), d_kr(ops, 0, h_kr);
        dev_arr<float> d_wuk(ops, 0, h_wuk), d_wuv(ops, 0, h_wuv);

        // Mixed gate/up experts (Q8_0 gate + F16 up, BF16 down).
        const uint64_t       g_es = q4::row_bytes(q4::T_Q8_0, (int) E) * (uint64_t) n_ff;
        const uint64_t       u_es = q4::row_bytes(q4::T_F16, (int) E) * (uint64_t) n_ff;
        const uint64_t       d_es = q4::row_bytes(q4::T_BF16, n_ff) * (uint64_t) E;
        std::vector<uint8_t> g_enc((size_t) ne * (size_t) g_es), u_enc((size_t) ne * (size_t) u_es);
        std::vector<uint8_t> dn_enc((size_t) ne * (size_t) d_es);
        std::vector<float>   g_deq((size_t) ne * (size_t) n_ff * E), u_deq((size_t) ne * (size_t) n_ff * E);
        std::vector<float>   dn_deq((size_t) ne * E * (size_t) n_ff);
        std::vector<float>   tw((size_t) n_ff * E);
        std::vector<uint8_t> eb;
        std::vector<float>   qb;
        for (int e = 0; e < ne; ++e) {
            rng.fill(tw, -0.25f, 0.25f);
            quantize_matrix(q4::T_Q8_0, (int) E, n_ff, tw, eb, qb);
            std::memcpy(g_enc.data() + (size_t) e * (size_t) g_es, eb.data(), eb.size());
            std::memcpy(g_deq.data() + (size_t) e * (size_t) n_ff * E, qb.data(), qb.size() * sizeof(float));
            rng.fill(tw, -0.25f, 0.25f);
            quantize_matrix(q4::T_F16, (int) E, n_ff, tw, eb, qb);
            std::memcpy(u_enc.data() + (size_t) e * (size_t) u_es, eb.data(), eb.size());
            std::memcpy(u_deq.data() + (size_t) e * (size_t) n_ff * E, qb.data(), qb.size() * sizeof(float));
            rng.fill(tw, -0.2f, 0.2f);
            quantize_matrix(q4::T_BF16, n_ff, (int) E, tw, eb, qb);
            std::memcpy(dn_enc.data() + (size_t) e * (size_t) d_es, eb.data(), eb.size());
            std::memcpy(dn_deq.data() + (size_t) e * E * (size_t) n_ff, qb.data(), qb.size() * sizeof(float));
        }
        dev_arr<uint8_t> d_g(ops, 0, g_enc), d_u(ops, 0, u_enc), d_d(ops, 0, dn_enc);
        dev_arr<float>   d_mix_out(ops, 0, (size_t) T * E);
        dev_arr<float>   d_act(ops, 0, (size_t) T * (size_t) k0 * (size_t) n_ff);
        dev_arr<float>   d_lane(ops, 0, (size_t) T * (size_t) k0 * E);
        dev_arr<float>   d_out(ops, 0, (size_t) T * E);
        dev_arr<float>   d_kda_st(ops, 0, kda_st_n);

        for (int il = 0; il < 4; ++il) {
            std::vector<float> ref_mix((size_t) T * E, 0.0f);
            if ((il & 1) == 0) {
                // KDA layer (residual -> KDA -> residual += out).
                std::vector<float> cpu_st(kda_st_n, 0.0f);
                maya_kda_desc      kc{};
                kc.struct_size = sizeof(kc);
                kc.layer       = (uint32_t) il;
                kc.tokens      = T;
                kc.n_embd      = E;
                kc.n_head      = H;
                kc.head_dim    = D;
                kc.conv_kernel = 4u;
                kc.causal      = 1u;
                kc.eps         = 1e-6f;
                kc.q           = ref_x.data();
                kc.k           = ref_x.data();
                kc.v           = ref_x.data();
                kc.decay       = h_dec.data();
                kc.beta        = h_bet.data();
                kc.conv_weight = h_cw.data();
                kc.out         = ref_mix.data();
                kc.state       = cpu_st.data();
                kc.state_reset = 1u;
                CHECK(maya_core_ref_kda(&kc) == 0, "W2 multi-layer CPU KDA");

                maya_kda_desc kg = kc;
                kg.q             = d_x.p;
                kg.k             = d_x.p;
                kg.v             = d_x.p;
                kg.decay         = d_dec.p;
                kg.beta          = d_bet.p;
                kg.conv_weight   = d_cw.p;
                kg.out           = d_mix_out.p;
                kg.state         = d_kda_st.p;
                ops.kda_ext(l, kg);
            } else {
                // MLA layer (residual as q_nope -> MLA -> residual += out).
                maya_mla_desc mc{};
                mc.struct_size  = sizeof(mc);
                mc.layer        = (uint32_t) il;
                mc.tokens       = T;
                mc.n_head       = H;
                mc.qk_nope_dim  = D;
                mc.qk_rope_dim  = DR;
                mc.v_head_dim   = D;
                mc.kv_lora_rank = R;
                mc.causal       = 1u;
                mc.q_nope       = ref_x.data();
                mc.q_rope       = h_qr.data();
                mc.kv_latent    = h_lat.data();
                mc.k_rope       = h_kr.data();
                mc.w_uk         = h_wuk.data();
                mc.w_uv         = h_wuv.data();
                mc.out          = ref_mix.data();
                CHECK(maya_core_ref_mla(&mc) == 0, "W2 multi-layer CPU MLA");

                maya_mla_desc mg = mc;
                mg.q_nope        = d_x.p;
                mg.q_rope        = d_qr.p;
                mg.kv_latent     = d_lat.p;
                mg.k_rope        = d_kr.p;
                mg.w_uk          = d_wuk.p;
                mg.w_uv          = d_wuv.p;
                mg.out           = d_mix_out.p;
                ops.mla_ext(l, mg);
            }

            // Residual add: x += mix_out.
            q4a_elem add_op{};
            add_op.op   = q4_elem_add;
            add_op.a    = d_x.p;
            add_op.lda  = (int32_t) E;
            add_op.b    = d_mix_out.p;
            add_op.ldb  = (int32_t) E;
            add_op.y    = d_x.p;
            add_op.ldy  = (int32_t) E;
            add_op.rows = (int32_t) T;
            add_op.n    = (int32_t) E;
            ops.elem(l, add_op);
            for (size_t i = 0; i < ref_x.size(); ++i) {
                ref_x[i] += ref_mix[i];
            }

            // Mixed gate/up MoE with clamped SwiGLU + epilogue_ext post-scale + down.
            std::vector<int32_t> h_sel((size_t) T * (size_t) k0);
            std::vector<float>   h_wts((size_t) T * (size_t) k0, 1.0f / (float) k0);
            for (uint32_t t = 0; t < T; ++t) {
                for (int j = 0; j < k0; ++j) {
                    h_sel[(size_t) t * (size_t) k0 + (size_t) j] = (int32_t) ((il * 3u + t * 2u + (uint32_t) j) % (uint32_t) ne);
                }
            }
            dev_arr<int32_t> d_sel(ops, 0, h_sel);
            dev_arr<float>   d_wts(ops, 0, h_wts);

            q4a_moe ma{};
            ma.gate     = make_expert_wdesc(d_g.p, q4::T_Q8_0, (int) E, n_ff);
            ma.up       = make_expert_wdesc(d_u.p, q4::T_F16, (int) E, n_ff);
            ma.down     = make_expert_wdesc(d_d.p, q4::T_BF16, n_ff, (int) E);
            ma.cur      = d_x.p;
            ma.ldx      = (int32_t) E;
            ma.T        = (int32_t) T;
            ma.sel      = d_sel.p;
            ma.lsel     = k0;
            ma.k0       = k0;
            ma.k_il     = k0;
            ma.wts      = d_wts.p;
            ma.lwt      = k0;
            ma.act      = d_act.p;
            ma.lda      = n_ff;
            ma.lane     = d_lane.p;
            ma.ldlane   = (int32_t) E;
            ma.sh       = d_x.p;
            ma.ldh      = (int32_t) E;
            ma.out      = d_out.p;
            ma.ldo      = (int32_t) E;
            ma.n_ff     = n_ff;
            ma.n_embd   = (int32_t) E;
            ma.n_expert = ne;

            ops.sync(l);
            q4g_moe_up_mixed(nullptr, ma, 1, -lim, lim);
            Q4G_CHECK(Q4G(DeviceSynchronize)());
            ops.moe_down(l, ma);
            ops.copy(l, d_x.p, d_out.p, (size_t) T * E * sizeof(float));

            // CPU ref for mixed clamped MoE.
            std::vector<float> next_x(ref_x.size(), 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                const float *      x = ref_x.data() + (size_t) t * E;
                std::vector<float> acts((size_t) k0 * (size_t) n_ff, 0.0f);
                for (int j = 0; j < k0; ++j) {
                    const int     e  = h_sel[(size_t) t * (size_t) k0 + (size_t) j];
                    const float * wg = g_deq.data() + (size_t) e * (size_t) n_ff * E;
                    const float * wu = u_deq.data() + (size_t) e * (size_t) n_ff * E;
                    std::vector<float> gv((size_t) n_ff), uv((size_t) n_ff);
                    for (int i = 0; i < n_ff; ++i) {
                        double dg = 0.0, du = 0.0;
                        for (uint32_t k = 0; k < E; ++k) {
                            dg += (double) wg[(size_t) i * E + k] * (double) x[k];
                            du += (double) wu[(size_t) i * E + k] * (double) x[k];
                        }
                        gv[(size_t) i] = (float) dg;
                        uv[(size_t) i] = (float) du;
                    }
                    maya_epilogue_desc ed{};
                    ed.struct_size = sizeof(ed);
                    ed.rows        = 1u;
                    ed.cols        = (uint32_t) n_ff;
                    ed.variant     = MAYA_EPI_SWIGLU_CLAMP;
                    ed.clamp_lo    = -lim;
                    ed.clamp_hi    = lim;
                    ed.a           = gv.data();
                    ed.b           = uv.data();
                    ed.out         = acts.data() + (size_t) j * (size_t) n_ff;
                    CHECK(maya_core_ref_epilogue(&ed) == 0, "W2 multi-layer CPU swiglu_clamp");
                }
                for (uint32_t r = 0; r < E; ++r) {
                    double moe = 0.0;
                    for (int j = 0; j < k0; ++j) {
                        const int     e  = h_sel[(size_t) t * (size_t) k0 + (size_t) j];
                        const float * wd = dn_deq.data() + ((size_t) e * E + r) * (size_t) n_ff;
                        double        dd = 0.0;
                        for (int i = 0; i < n_ff; ++i) {
                            dd += (double) wd[i] * (double) acts[(size_t) j * (size_t) n_ff + (size_t) i];
                        }
                        moe += dd * (double) h_wts[(size_t) t * (size_t) k0 + (size_t) j];
                    }
                    next_x[(size_t) t * E + r] = (float) (moe + (double) x[r]);
                }
            }
            ref_x.swap(next_x);
        }
        ops.sync(l);
        const auto       got_x = d_x.download();
        const parity_err pe    = compare_vec(got_x.data(), ref_x.data(), ref_x.size());
        CHECK(pe.non_fin == 0 && pe.max_abs < 5e-4 && pe.l2_rel < 2e-4, "4-layer W2 hybrid GPU vs CPU forward");
        std::printf("[PASS] test_multilayer_w2_forward (4 layers KDA/MLA+mixed clamped MoE, max_abs=%.3e, l2_rel=%.3e)\n",
                    pe.max_abs, pe.l2_rel);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    int req_dev = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0) {
            req_dev = std::atoi(argv[i + 1]);
        }
    }
    int count = 0;
    const auto status = Q4G(GetDeviceCount)(&count);
    if (status == Q4G(ErrorNoDevice) || status == Q4G(ErrorInsufficientDriver) || (status == Q4G(Success) && count <= 0)) {
        std::fprintf(stderr, "No GPU device available, skipping test_w1_w2_gpu\n");
        return 77;
    }
    if (status != Q4G(Success)) {
        std::fprintf(stderr, "GetDeviceCount failed\n");
        return 1;
    }
    if (req_dev < 0 || req_dev >= count) {
        std::fprintf(stderr, "Requested device %d out of range [0, %d)\n", req_dev, count);
        return 1;
    }

    try {
        q4::gpu_backend_options opt{};
        opt.devices    = {req_dev};
        opt.repeatable = true;
        auto ops       = q4::open_backend(maya_gpu_ops_v1(), opt);
        Q4G_CHECK(Q4G(SetDevice)(req_dev));
        const auto di  = ops->info(0);
        std::printf("=== test_w1_w2_gpu on dev %d: %s (%s, backend=%s, warp=%d, CUs=%d) ===\n",
                    req_dev, di.name.c_str(), di.arch.c_str(), di.backend.c_str(), di.warp, di.n_cu);

        test_backend_abi_and_refusals(*ops);
        test_w1_router_512(*ops);
        test_w1_ple_staging_and_decode(*ops);
        test_w2_epilogue_ext(*ops);
        test_w2_mixed_gate_up_moe(*ops);
        test_w2_kda_ext(*ops);
        test_w2_mla_ext(*ops);
        test_multilayer_w1_w2_forward(*ops);

        std::printf("=== Summary (%s): %d checks passed, %d failed ===\n", di.arch.c_str(), g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
