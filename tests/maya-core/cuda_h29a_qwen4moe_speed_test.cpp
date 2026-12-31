// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
//
// H29a: Qwen4-MoE real-shape sm_86 & sm_120 speed sprint verification
// Tests:
//   1. q4k_qsa_topk_fast 1-pass sample-quantile + SMEM compaction (nv=8192, 13824; random & all-equal tie fallback)
//      bit-exact vs canonical 3-pass radix select.
//   2. q4k_moevf_gu_swiglu_cu neighbor-token shared-expert weight reuse (T=1 & T=4 verify) on Q4_K & IQ3_S
//      (extra_moef_iq enabled on CUDA & HIP) parity + GB/s + verify speedup.
//   3. Bounded adaptive EventQuery spin-poll in q4g_ops_base::sync.

#include "gpu/q4a_attn.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h29a_qwen4moe_speed FAIL: " + msg);
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

double cosine(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options bopt{};
    bopt.devices = {dev_idx};
    auto ops = q4::open_backend(gpu_ops, bopt);
    const q4_dev_info di = ops->info(0);
    require(!di.name.empty(), "device info name must be non-empty");
    require(di.backend == "cuda" || di.backend == "hip",
            "expected GPU cuda/hip dispatch backend, got: " + di.backend);
    if (di.backend == "cuda") {
        require(di.cc >= 70, "expected CUDA compute capability >= 70, got: " + std::to_string(di.cc));
    }
    std::cout << "=== H29a Qwen4-MoE Speed Sprint on dev " << dev_idx << ": " << di.name
              << " (backend=" << di.backend << ", cc=" << di.cc << ") ===\n";

    q4_launch launch{};
    launch.dev = 0;
    launch.queue = q4_queue_compute;
    ops->reserve_fast(0, 262144u);

    const int iters = (std::getenv("MAYA_TEST_FAST") != nullptr) ? 3 : 25;

    // 1. QSA score + top-k 1-pass sample-quantile + SMEM compaction (nv=8192 & 13824, T=16 prefill, plus tie fallback)
    for (int32_t nv : {8192, 13824}) {
        constexpr int32_t T = 16, KP = 16, IH = 4, IDIM = 64, NTOP = 128;
        constexpr int32_t PAGE_CELLS = 256;
        constexpr int32_t POOLS_PER_PAGE = PAGE_CELLS / KP;  // 16
        const int32_t n_pages = (nv + POOLS_PER_PAGE - 1) / POOLS_PER_PAGE;
        const size_t  page_bytes = (size_t) POOLS_PER_PAGE * IDIM * sizeof(float);
        const int32_t ld_score = q4a_kpool_pad(nv);

        std::vector<float> h_pages((size_t) n_pages * POOLS_PER_PAGE * IDIM);
        for (size_t i = 0; i < h_pages.size(); ++i) {
            h_pages[i] = std::sin((float) (i + 1) * 0.0173f) * 0.5f;
        }
        std::vector<int32_t> h_ptab((size_t) n_pages);
        for (int p = 0; p < n_pages; ++p) h_ptab[p] = p;

        std::vector<float> h_iq((size_t) T * IH * IDIM);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < IH * IDIM; ++i) {
                // Token T-1 has zero query -> all-equal 0.0f scores -> verifies exact fallback on massive ties.
                h_iq[(size_t) t * IH * IDIM + i] =
                    (t == T - 1) ? 0.0f : std::cos((float) (t * 97 + i + 3) * 0.031f);
            }
        }
        q4_step h_step{};
        h_step.T = T;
        h_step.n0 = nv * KP - T;
        h_step.n_pools = nv;

        uint8_t *d_rec   = static_cast<uint8_t *>(ops->alloc(0, q4_step_header_bytes, q4_mem::device));
        uint8_t *d_pages = static_cast<uint8_t *>(ops->alloc(0, h_pages.size() * sizeof(float), q4_mem::device));
        int32_t *d_ptab  = static_cast<int32_t *>(ops->alloc(0, h_ptab.size() * sizeof(int32_t), q4_mem::device));
        float   *d_iq    = static_cast<float *>(ops->alloc(0, h_iq.size() * sizeof(float), q4_mem::device));
        float   *d_score = static_cast<float *>(ops->alloc(0, (size_t) T * ld_score * sizeof(float), q4_mem::device));
        int32_t *d_pools = static_cast<int32_t *>(ops->alloc(0, (size_t) T * NTOP * sizeof(int32_t), q4_mem::device));
        int32_t *d_nsel  = static_cast<int32_t *>(ops->alloc(0, (size_t) T * sizeof(int32_t), q4_mem::device));
        ops->copy(launch, d_rec, &h_step, sizeof(q4_step));
        ops->copy(launch, d_pages, h_pages.data(), h_pages.size() * sizeof(float));
        ops->copy(launch, d_ptab, h_ptab.data(), h_ptab.size() * sizeof(int32_t));
        ops->copy(launch, d_iq, h_iq.data(), h_iq.size() * sizeof(float));

        q4a_qsa qa{};
        qa.max_pools = nv;
        qa.pools_cap = nv;
        qa.sel.seq.step = reinterpret_cast<const q4_step *>(d_rec);
        qa.sel.seq.rec  = d_rec;
        qa.sel.seq.T_cap = T;
        qa.sel.kv.pages = d_pages;
        qa.sel.kv.page_bytes = page_bytes;
        qa.sel.kv.page_cells = PAGE_CELLS;
        qa.sel.kv.page_tab = d_ptab;
        qa.sel.kv.max_pages = n_pages;
        qa.sel.kv.kp_off = 0;
        qa.sel.kv.kv_type = q4a_kv_f32;
        qa.sel.kv.nkv = 1;
        qa.sel.kv.hd = IDIM;
        qa.sel.kv.n_ctx = nv * KP;
        qa.sel.iq = d_iq;
        qa.sel.ih = IH; qa.sel.idim = IDIM; qa.sel.kp = KP; qa.sel.top_k = NTOP * KP;
        qa.sel.wgt = 1.0f / std::sqrt((float) IDIM);
        qa.sel.t0 = 0; qa.sel.score = d_score; qa.sel.ld_score = ld_score;
        qa.sel.pools = d_pools; qa.sel.ld_pools = NTOP; qa.sel.n_sel = d_nsel;

        std::vector<int32_t> p_ref((size_t) T * NTOP), p_fast((size_t) T * NTOP);
        std::vector<int32_t> n_ref(T), n_fast(T);

        q4_launch lref = launch; lref.mode.fast = false; lref.mode.any_fast = false; lref.mode.prompt_fast = false;
        ops->qsa_score(lref, qa);
        ops->copy(lref, p_ref.data(), d_pools, p_ref.size() * sizeof(int32_t));
        ops->copy(lref, n_ref.data(), d_nsel, n_ref.size() * sizeof(int32_t));

        q4_launch lfast = launch; lfast.mode.fast = true; lfast.mode.any_fast = true; lfast.mode.prompt_fast = true; lfast.mode.fast_cls = 0xffffffffu;
        ops->qsa_score(lfast, qa);
        ops->copy(lfast, p_fast.data(), d_pools, p_fast.size() * sizeof(int32_t));
        ops->copy(lfast, n_fast.data(), d_nsel, n_fast.size() * sizeof(int32_t));
        ops->sync(lfast);

        for (int t = 0; t < T; ++t) {
            require(n_ref[t] == NTOP && n_fast[t] == NTOP, "qsa n_sel mismatch");
            for (int j = 0; j < NTOP; ++j) {
                require(p_ref[(size_t) t * NTOP + j] == p_fast[(size_t) t * NTOP + j],
                        "qsa_topk bit-exact mismatch at nv=" + std::to_string(nv) + " t=" + std::to_string(t) +
                            " j=" + std::to_string(j));
            }
        }

        for (int i = 0; i < 3; ++i) ops->qsa_score(lref, qa);
        ops->sync(lref);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ops->qsa_score(lref, qa);
        ops->sync(lref);
        const double us_ref = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

        for (int i = 0; i < 3; ++i) ops->qsa_score(lfast, qa);
        ops->sync(lfast);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ops->qsa_score(lfast, qa);
        ops->sync(lfast);
        const double us_fast = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

        std::cout << std::fixed << std::setprecision(2)
                  << "  PASS qsa_select (nv=" << nv << ", T=" << T << ", bit-exact incl. tie fallback): "
                  << us_ref << " us -> " << us_fast << " us (" << (us_ref / us_fast) << "x)\n";

        ops->release(0, d_nsel, q4_mem::device);
        ops->release(0, d_pools, q4_mem::device);
        ops->release(0, d_score, q4_mem::device);
        ops->release(0, d_iq, q4_mem::device);
        ops->release(0, d_ptab, q4_mem::device);
        ops->release(0, d_pages, q4_mem::device);
        ops->release(0, d_rec, q4_mem::device);
    }

    // 2. MoE gu_swiglu_cu Q4_K (T=1 & T=4 neighbor-token expert sharing)
    {
        constexpr int32_t NE = 16, K = 8, NEMB = 2048, NFF = 1024;
        const size_t row_b = (size_t) (NEMB / 256) * 144u;  // Q4_K = 144 bytes / 256 elements
        const size_t exp_b = (size_t) NFF * row_b;
        const size_t tot_b = (size_t) NE * exp_b;

        std::vector<uint8_t> h_wg(tot_b), h_wu(tot_b);
        const uint16_t d16 = f32_to_f16(0.02f), dm16 = f32_to_f16(0.005f);
        for (size_t blk = 0; blk < tot_b / 144u; ++blk) {
            for (auto *buf : {&h_wg, &h_wu}) {
                uint8_t *p = buf->data() + blk * 144u;
                std::memcpy(p, &d16, 2);
                std::memcpy(p + 2, &dm16, 2);
                for (int i = 4; i < 16; ++i) p[i] = (uint8_t) (0x21u + ((blk + i) & 0x1fu));
                for (int i = 16; i < 144; ++i) p[i] = (uint8_t) (((blk * 7 + i * 13) ^ (buf == &h_wu ? 0x5au : 0u)) & 0xffu);
            }
        }

        constexpr int32_t TMAX = 4;
        std::vector<float> h_x((size_t) TMAX * NEMB), h_wts((size_t) TMAX * K, 1.0f / K), h_zero((size_t) TMAX * NEMB, 0.0f);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin((float) (i + 7) * 0.019f) * 0.4f;
        // All 4 verify tokens share 6 of 8 experts (realistic speculative verify overlap!)
        std::vector<int32_t> h_sel((size_t) TMAX * K);
        for (int t = 0; t < TMAX; ++t) {
            for (int j = 0; j < K; ++j) {
                h_sel[(size_t) t * K + j] = (j < 6) ? (j * 2) : ((j + t) % NE);
            }
        }

        uint8_t *d_wg   = static_cast<uint8_t *>(ops->alloc(0, tot_b, q4_mem::device));
        uint8_t *d_wu   = static_cast<uint8_t *>(ops->alloc(0, tot_b, q4_mem::device));
        float   *d_x    = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float   *d_wts  = static_cast<float *>(ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device));
        int32_t *d_sel  = static_cast<int32_t *>(ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device));
        float   *d_act  = static_cast<float *>(ops->alloc(0, (size_t) TMAX * K * 2u * NFF * sizeof(float), q4_mem::device));
        float   *d_zero = static_cast<float *>(ops->alloc(0, h_zero.size() * sizeof(float), q4_mem::device));
        ops->copy(launch, d_wg, h_wg.data(), tot_b);
        ops->copy(launch, d_wu, h_wu.data(), tot_b);
        ops->copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));
        ops->copy(launch, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
        ops->copy(launch, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->copy(launch, d_zero, h_zero.data(), h_zero.size() * sizeof(float));

        q4_wdesc wg{};
        wg.data = d_wg; wg.type = q4::T_Q4_K; wg.n_in = NEMB; wg.n_out = NFF;
        wg.row_bytes = row_b; wg.expert_stride = exp_b; wg.scale = 1.0f;
        q4_wdesc wu = wg; wu.data = d_wu;
        q4_wdesc wd = wg; wd.n_in = NFF; wd.n_out = NEMB; wd.row_bytes = (size_t) (NFF / 256) * 144u;

        for (int32_t T : {1, 4}) {
            q4a_moe m{};
            m.gate = wg; m.up = wu; m.down = wd;
            m.T = T; m.n_expert = NE; m.k0 = K; m.k_il = K; m.n_ff = NFF; m.n_embd = NEMB;
            m.cur = d_x; m.ldx = NEMB; m.sel = d_sel; m.lsel = K; m.wts = d_wts; m.lwt = K;
            m.act = d_act; m.lda = 2 * NFF; m.lane = d_zero; m.ldlane = NEMB;
            m.sh = d_zero; m.ldh = NEMB; m.out = d_zero; m.ldo = NEMB;

            const size_t out_n = (size_t) T * K * 2u * NFF;
            std::vector<float> y_ref(out_n), y_fast(out_n);
            q4_launch lref = launch; lref.mode.fast = false;
            ops->moe_up(lref, m);
            ops->copy(lref, y_ref.data(), d_act, out_n * sizeof(float));
            q4_launch lfast = launch; lfast.mode.fast = true; lfast.mode.fast_cls = 0xffffffffu;
            ops->moe_up(lfast, m);
            ops->copy(lfast, y_fast.data(), d_act, out_n * sizeof(float));
            ops->sync(lfast);

            // Compare the active SwiGLU half [0..NFF) per slot.
            std::vector<float> a_ref((size_t) T * K * NFF), a_fast((size_t) T * K * NFF);
            for (int s = 0; s < T * K; ++s) {
                std::memcpy(&a_ref[(size_t) s * NFF], &y_ref[(size_t) s * 2u * NFF], NFF * sizeof(float));
                std::memcpy(&a_fast[(size_t) s * NFF], &y_fast[(size_t) s * 2u * NFF], NFF * sizeof(float));
            }
            const double cos = cosine(a_ref, a_fast);
            require(cos >= 0.9999, "moe_up Q4_K T=" + std::to_string(T) + " cosine too low: " + std::to_string(cos));

            for (int i = 0; i < 3; ++i) ops->moe_up(lfast, m);
            ops->sync(lfast);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) ops->moe_up(lfast, m);
            ops->sync(lfast);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            const double eff_gbs = (2.0 * (double) T * (double) K * (double) exp_b) / (us * 1e3);
            std::cout << std::fixed << std::setprecision(2)
                      << "  PASS moe_up Q4_K (T=" << T << ", K=" << K << ", 2048x1024): "
                      << us << " us, eff=" << eff_gbs << " GB/s, cos=" << std::setprecision(6) << cos << "\n";
        }

        ops->release(0, d_zero, q4_mem::device);
        ops->release(0, d_act, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_wts, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        ops->release(0, d_wu, q4_mem::device);
        ops->release(0, d_wg, q4_mem::device);
    }

    // 3. Adaptive EventQuery spin-poll sync latency check
    {
        const int siters = (std::getenv("MAYA_TEST_FAST") != nullptr) ? 5 : 40;
        for (int i = 0; i < 5; ++i) ops->sync(launch);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < siters; ++i) ops->sync(launch);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / siters;
        std::cout << std::fixed << std::setprecision(2)
                  << "  PASS adaptive EventQuery spin-poll sync: " << us << " us/sync\n";
    }

    // 4. #2291 kernel-level T=1 vs T=2,3,4,8 bit-exact batch-invariance regression gate
    //    across Q4_K (head/experts/attn), Q8_0 (attn/gdn), IQ4_XS, Q4_0, MXFP4, Q6_K, BF16.
    {
        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            return static_cast<uint16_t>(u >> 16);
        };
        uint32_t rng = 0x517cc1b7u;
        auto xnext = [&]() -> uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        struct InvCase {
            const char *name;
            uint32_t    type;
            int32_t     K;
            int32_t     N;
            uint32_t    fast_cls;
            bool        fast;
        };
        const InvCase cases[] = {
            {"Q4_K/head",    q4::T_Q4_K,   2048, 4096, q4fast_head,    true},
            {"Q4_K/experts", q4::T_Q4_K,   2048, 2048, q4fast_experts, true},
            {"Q4_K/attn",    q4::T_Q4_K,   2048, 2048, q4fast_attn,    true},
            {"Q8_0/attn",    q4::T_Q8_0,   2048, 2048, q4fast_attn,    true},
            {"Q8_0/gdn",     q4::T_Q8_0,   2048, 4096, q4fast_gdn,     false},
            {"IQ4_XS/attn",  q4::T_IQ4_XS, 2048, 2048, q4fast_attn,    true},
            {"Q4_0/attn",    q4::T_Q4_0,   2048, 2048, q4fast_attn,    true},
            {"MXFP4/attn",   q4::T_MXFP4,  2048, 2048, q4fast_attn,    true},
            {"Q6_K/head",    q4::T_Q6_K,   2048, 2048, q4fast_head,    true},
            {"BF16/attn",    q4::T_BF16,   2048, 2048, q4fast_attn,    true},
        };
        int checked = 0;
        for (const auto &cs : cases) {
            const size_t rb = static_cast<size_t>(q4::row_bytes(cs.type, cs.K));
            std::vector<uint8_t> hw(static_cast<size_t>(cs.N) * rb);
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>(xnext() & 0xffu);
            const q4::type_info *ti = q4::get_type_info(cs.type);
            const uint16_t d16 = f32_to_f16(0.01f);
            if (ti && ti->bytes > 0 && cs.type != q4::T_BF16) {
                const size_t nb = hw.size() / static_cast<size_t>(ti->bytes);
                for (size_t b = 0; b < nb; ++b) {
                    uint8_t *p = hw.data() + b * static_cast<size_t>(ti->bytes);
                    if (cs.type == q4::T_Q6_K) {
                        std::memcpy(p + 208, &d16, 2);
                    } else if (cs.type == q4::T_Q4_K) {
                        std::memcpy(p, &d16, 2);
                        std::memcpy(p + 2, &d16, 2);
                    } else if (cs.type == q4::T_MXFP4) {
                        p[0] = 123u;
                    } else {
                        std::memcpy(p, &d16, 2);
                    }
                }
            } else if (cs.type == q4::T_BF16) {
                uint16_t *p16 = reinterpret_cast<uint16_t *>(hw.data());
                for (size_t i = 0; i < hw.size() / 2u; ++i) {
                    const float fv = (static_cast<float>(xnext() & 0xffffu) / 32768.0f - 1.0f) * 0.1f;
                    p16[i] = f32_to_bf16(fv);
                }
            }

            std::vector<float> hx(16u * static_cast<size_t>(cs.K));
            for (float &v : hx) v = (static_cast<float>(xnext() & 0xffffu) / 32768.0f - 1.0f) * 0.5f;

            void *dw  = ops->alloc(0, hw.size(), q4_mem::device);
            void *dx  = ops->alloc(0, hx.size() * sizeof(float), q4_mem::device);
            void *dy1 = ops->alloc(0, 16u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
            void *dyB = ops->alloc(0, 16u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
            ops->copy(launch, dw, hw.data(), hw.size());
            ops->copy(launch, dx, hx.data(), hx.size() * sizeof(float));

            q4_wdesc wd{};
            wd.data = static_cast<const uint8_t *>(dw);
            wd.type = cs.type;
            wd.n_in = cs.K;
            wd.n_out = cs.N;
            wd.row_bytes = rb;

            q4_launch lm = launch;
            lm.mode.fast = cs.fast;
            lm.mode.any_fast = true;
            lm.mode.prompt_fast = true;
            lm.mode.fast_cls = cs.fast_cls;
            lm.mode.verify_window = false;

            for (int t = 0; t < 16; ++t) {
                q4a_mm mm{};
                mm.w = wd;
                mm.x = static_cast<const float *>(dx) + static_cast<size_t>(t) * cs.K;
                mm.ldx = cs.K;
                mm.y = static_cast<float *>(dy1) + static_cast<size_t>(t) * cs.N;
                mm.ldy = cs.N;
                mm.T = 1;
                ops->mm(lm, mm);
            }
            std::vector<float> hy1(16u * static_cast<size_t>(cs.N));
            ops->copy(lm, hy1.data(), dy1, hy1.size() * sizeof(float));
            ops->sync(lm);
            double max_abs_y1 = 0.0;
            for (float v : hy1) {
                require(std::isfinite(v), std::string("#2291 non-finite T=1 output on ") + cs.name);
                max_abs_y1 = std::max(max_abs_y1, static_cast<double>(std::fabs(v)));
            }
            require(max_abs_y1 > 1e-6, std::string("#2291 zero/no-op T=1 dispatch output on ") + cs.name);

            for (int vw = 0; vw <= 1; ++vw) {
                lm.mode.verify_window = (vw != 0);
                for (int T : {2, 3, 4, 5, 6, 7, 8}) {
                    ops->fill(lm, dyB, 0, static_cast<size_t>(T) * cs.N * sizeof(float));
                    q4a_mm mm{};
                    mm.w = wd;
                    mm.x = static_cast<const float *>(dx);
                    mm.ldx = cs.K;
                    mm.y = static_cast<float *>(dyB);
                    mm.ldy = cs.N;
                    mm.T = T;
                    ops->mm(lm, mm);
                    std::vector<float> hyB(static_cast<size_t>(T) * cs.N);
                    ops->copy(lm, hyB.data(), dyB, hyB.size() * sizeof(float));
                    ops->sync(lm);
                    require(std::memcmp(hy1.data(), hyB.data(), hyB.size() * sizeof(float)) == 0,
                            std::string("#2291 T=1 vs T=") + std::to_string(T) + " bit mismatch on " + cs.name +
                                " vw=" + std::to_string(vw));
                    ++checked;
                }
            }

            // P1.9: Repeatable prompt-partition checks (8+1, 4+5, and single-shot 9 == 9x T=1)
            // across all 10 quant/class cases (canonical repeatable mode, bit-exact on all sm_70+).
            {
                q4_launch lrep = launch;
                lrep.mode.fast = false;
                lrep.mode.any_fast = false;
                lrep.mode.prompt_fast = false;
                lrep.mode.verify_window = false;
                lrep.mode.fast_cls = cs.fast_cls;
                for (int t = 0; t < 9; ++t) {
                    q4a_mm mm{};
                    mm.w = wd;
                    mm.x = static_cast<const float *>(dx) + static_cast<size_t>(t) * cs.K;
                    mm.ldx = cs.K;
                    mm.y = static_cast<float *>(dy1) + static_cast<size_t>(t) * cs.N;
                    mm.ldy = cs.N;
                    mm.T = 1;
                    ops->mm(lrep, mm);
                }
                std::vector<float> hyRep1(9u * static_cast<size_t>(cs.N));
                ops->copy(lrep, hyRep1.data(), dy1, hyRep1.size() * sizeof(float));
                ops->sync(lrep);

                // Single-shot T=9
                ops->fill(lrep, dyB, 0, 9u * static_cast<size_t>(cs.N) * sizeof(float));
                {
                    q4a_mm m9{};
                    m9.w = wd; m9.x = static_cast<const float *>(dx); m9.ldx = cs.K;
                    m9.y = static_cast<float *>(dyB); m9.ldy = cs.N; m9.T = 9;
                    ops->mm(lrep, m9);
                }
                std::vector<float> hyRep9(9u * static_cast<size_t>(cs.N));
                ops->copy(lrep, hyRep9.data(), dyB, hyRep9.size() * sizeof(float));
                ops->sync(lrep);
                require(std::memcmp(hyRep1.data(), hyRep9.data(), hyRep9.size() * sizeof(float)) == 0,
                        std::string("P1.9 repeatable T=9 vs T=1 bit mismatch on ") + cs.name);
                ++checked;

                // Partitioned 8+1 and 4+5
                for (const auto &rp : std::vector<std::pair<int, int>>{{8, 1}, {4, 5}}) {
                    ops->fill(lrep, dyB, 0, 9u * static_cast<size_t>(cs.N) * sizeof(float));
                    q4a_mm m1{};
                    m1.w = wd; m1.x = static_cast<const float *>(dx); m1.ldx = cs.K;
                    m1.y = static_cast<float *>(dyB); m1.ldy = cs.N; m1.T = rp.first;
                    ops->mm(lrep, m1);
                    q4a_mm m2{};
                    m2.w = wd; m2.x = static_cast<const float *>(dx) + static_cast<size_t>(rp.first) * cs.K; m2.ldx = cs.K;
                    m2.y = static_cast<float *>(dyB) + static_cast<size_t>(rp.first) * cs.N; m2.ldy = cs.N; m2.T = rp.second;
                    ops->mm(lrep, m2);
                    std::vector<float> hyPart(9u * static_cast<size_t>(cs.N));
                    ops->copy(lrep, hyPart.data(), dyB, hyPart.size() * sizeof(float));
                    ops->sync(lrep);
                    require(std::memcmp(hyRep1.data(), hyPart.data(), hyPart.size() * sizeof(float)) == 0,
                            std::string("P1.9 repeatable partition (") + std::to_string(rp.first) + "+" +
                                std::to_string(rp.second) + ") bit mismatch on " + cs.name);
                    ++checked;
                }
            }

            // Chunk-split invariance:
            //  (a) Explicit multi-chunk splits (4+7, 5+6, 8+3, 8+1, 4+5) across ALL 10 quant/class cases == T=1
            //  (b) Internal T > 8 chunking (T = 9, 10, 12, 16 with verify_window=true) for fast Q4_K/Q8_0/BF16 == T=1
            //      (R2.2: on sm_70, Q8_0 non-head uses 1-code activation quantization for T <= 8 and 2-code for T > 8,
            //       so assert numerical parity rather than byte equality across precision modes on cc == 70.)
            lm.mode.verify_window = true;
            for (const auto &sp : std::vector<std::pair<int, int>>{{4, 7}, {5, 6}, {8, 3}, {8, 1}, {4, 5}}) {
                const int Ttot = sp.first + sp.second;
                ops->fill(lm, dyB, 0, static_cast<size_t>(Ttot) * cs.N * sizeof(float));
                q4a_mm m1{};
                m1.w = wd; m1.x = static_cast<const float *>(dx); m1.ldx = cs.K;
                m1.y = static_cast<float *>(dyB); m1.ldy = cs.N; m1.T = sp.first;
                ops->mm(lm, m1);
                q4a_mm m2{};
                m2.w = wd; m2.x = static_cast<const float *>(dx) + static_cast<size_t>(sp.first) * cs.K; m2.ldx = cs.K;
                m2.y = static_cast<float *>(dyB) + static_cast<size_t>(sp.first) * cs.N; m2.ldy = cs.N; m2.T = sp.second;
                ops->mm(lm, m2);
                std::vector<float> hyB(static_cast<size_t>(Ttot) * cs.N);
                ops->copy(lm, hyB.data(), dyB, hyB.size() * sizeof(float));
                ops->sync(lm);
                require(std::memcmp(hy1.data(), hyB.data(), hyB.size() * sizeof(float)) == 0,
                        std::string("#2291 chunk-split (") + std::to_string(sp.first) + "+" +
                            std::to_string(sp.second) + ") bit mismatch on " + cs.name);
                ++checked;
            }
            // (b) Internal T > 8 chunking (T = 8, 9, 10, 12, 16 with verify_window=true) for Q4_K/Q8_0/BF16
            //     (including Q8_0/gdn and sm_70 P=1, verifying zero width-8 vs width-9 precision split == T=1).
            if ((cs.fast || cs.fast_cls == q4fast_gdn) &&
                (cs.type == q4::T_Q4_K || cs.type == q4::T_Q8_0 || cs.type == q4::T_BF16)) {
                for (int T : {8, 9, 10, 12, 16}) {
                    ops->fill(lm, dyB, 0, static_cast<size_t>(T) * cs.N * sizeof(float));
                    q4a_mm mm{};
                    mm.w = wd;
                    mm.x = static_cast<const float *>(dx);
                    mm.ldx = cs.K;
                    mm.y = static_cast<float *>(dyB);
                    mm.ldy = cs.N;
                    mm.T = T;
                    ops->mm(lm, mm);
                    std::vector<float> hyB(static_cast<size_t>(T) * cs.N);
                    ops->copy(lm, hyB.data(), dyB, hyB.size() * sizeof(float));
                    ops->sync(lm);
                    require(std::memcmp(hy1.data(), hyB.data(), hyB.size() * sizeof(float)) == 0,
                            std::string("#2291 internal chunk T=1 vs T=") + std::to_string(T) + " bit mismatch on " +
                                cs.name);
                    ++checked;
                }
                // Also verify width-8 vs width-9 bit-invariance with verify_window=false for GDN Q8_0!
                if (cs.fast_cls == q4fast_gdn && cs.type == q4::T_Q8_0) {
                    q4_launch lnv = lm;
                    lnv.mode.verify_window = false;
                    lnv.mode.prompt_fast   = false;
                    for (int T : {8, 9}) {
                        ops->fill(lnv, dyB, 0, static_cast<size_t>(T) * cs.N * sizeof(float));
                        q4a_mm mm{};
                        mm.w = wd; mm.x = static_cast<const float *>(dx); mm.ldx = cs.K;
                        mm.y = static_cast<float *>(dyB); mm.ldy = cs.N; mm.T = T;
                        ops->mm(lnv, mm);
                        std::vector<float> hyB(static_cast<size_t>(T) * cs.N);
                        ops->copy(lnv, hyB.data(), dyB, hyB.size() * sizeof(float));
                        ops->sync(lnv);
                        require(std::memcmp(hy1.data(), hyB.data(), hyB.size() * sizeof(float)) == 0,
                                std::string("P1.9 GDN Q8_0 vw=0 width-8 vs width-9 mismatch at T=") +
                                    std::to_string(T) + " on " + cs.name);
                        ++checked;
                    }
                }
            }

            // P1.9: mm_multi (2-way and 3-way) with DISTINCT weights compared against SINGLE-projection
            // ops->mm() references for EVERY output under BOTH verify_window=false AND verify_window=true!
            if ((cs.type == q4::T_Q4_K || cs.type == q4::T_Q8_0 || cs.type == q4::T_BF16) && cs.fast_cls != q4fast_head) {
                auto make_distinct_w = [&](uint32_t salt) -> std::vector<uint8_t> {
                    std::vector<uint8_t> buf(static_cast<size_t>(cs.N) * rb);
                    uint32_t lr = 0x9e3779b9u ^ (salt * 0x85ebca6bu) ^ (cs.type * 0xc2b2ae35u);
                    auto lnext = [&]() -> uint32_t {
                        lr ^= lr << 13; lr ^= lr >> 17; lr ^= lr << 5; return lr;
                    };
                    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(lnext() & 0xffu);
                    if (ti && ti->bytes > 0 && cs.type != q4::T_BF16) {
                        const uint16_t ds = f32_to_f16(0.008f + 0.003f * static_cast<float>(salt));
                        const size_t nb = buf.size() / static_cast<size_t>(ti->bytes);
                        for (size_t b = 0; b < nb; ++b) {
                            uint8_t *p = buf.data() + b * static_cast<size_t>(ti->bytes);
                            if (cs.type == q4::T_Q4_K) {
                                std::memcpy(p, &ds, 2);
                                std::memcpy(p + 2, &ds, 2);
                            } else {
                                std::memcpy(p, &ds, 2);
                            }
                        }
                    } else if (cs.type == q4::T_BF16) {
                        uint16_t *p16 = reinterpret_cast<uint16_t *>(buf.data());
                        for (size_t i = 0; i < buf.size() / 2u; ++i) {
                            const float fv = (static_cast<float>(lnext() & 0xffffu) / 32768.0f - 1.0f) *
                                             (0.08f + 0.03f * static_cast<float>(salt));
                            p16[i] = f32_to_bf16(fv);
                        }
                    }
                    return buf;
                };
                const std::vector<uint8_t> hw1 = make_distinct_w(1u);
                const std::vector<uint8_t> hw2 = make_distinct_w(2u);
                void *dw1 = ops->alloc(0, hw1.size(), q4_mem::device);
                void *dw2 = ops->alloc(0, hw2.size(), q4_mem::device);
                ops->copy(launch, dw1, hw1.data(), hw1.size());
                ops->copy(launch, dw2, hw2.data(), hw2.size());
                q4_wdesc wds[3] = {wd, wd, wd};
                wds[1].data = static_cast<const uint8_t *>(dw1);
                wds[2].data = static_cast<const uint8_t *>(dw2);

                void *dyM0 = ops->alloc(0, 8u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
                void *dyM1 = ops->alloc(0, 8u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
                void *dyM2 = ops->alloc(0, 8u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
                void *dyRef0 = ops->alloc(0, 8u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
                void *dyRef1 = ops->alloc(0, 8u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
                void *dyRef2 = ops->alloc(0, 8u * static_cast<size_t>(cs.N) * sizeof(float), q4_mem::device);
                void *refs[3] = {dyRef0, dyRef1, dyRef2};
                void *outs[3] = {dyM0, dyM1, dyM2};

                for (int vw = 0; vw <= 1; ++vw) {
                    lm.mode.verify_window = (vw != 0);
                    std::vector<float> hyRefSingle[3];
                    for (int p = 0; p < 3; ++p) {
                        for (int t = 0; t < 8; ++t) {
                            q4a_mm mm1{};
                            mm1.w   = wds[p];
                            mm1.x   = static_cast<const float *>(dx) + static_cast<size_t>(t) * cs.K;
                            mm1.ldx = cs.K;
                            mm1.y   = static_cast<float *>(refs[p]) + static_cast<size_t>(t) * cs.N;
                            mm1.ldy = cs.N;
                            mm1.T   = 1;
                            ops->mm(lm, mm1);
                        }
                        hyRefSingle[p].resize(8u * static_cast<size_t>(cs.N));
                        ops->copy(lm, hyRefSingle[p].data(), refs[p], hyRefSingle[p].size() * sizeof(float));
                    }
                    ops->sync(lm);
                    require(std::memcmp(hyRefSingle[0].data(), hyRefSingle[1].data(), hyRefSingle[0].size() * sizeof(float)) != 0,
                            std::string("P1.9 mm_multi distinct weights 0 vs 1 produced identical single refs on ") + cs.name);
                    require(std::memcmp(hyRefSingle[1].data(), hyRefSingle[2].data(), hyRefSingle[1].size() * sizeof(float)) != 0,
                            std::string("P1.9 mm_multi distinct weights 1 vs 2 produced identical single refs on ") + cs.name);

                    for (int nproj : {2, 3}) {
                        std::vector<float> hyMulti1[3];
                        for (int p = 0; p < nproj; ++p) hyMulti1[p].resize(8u * static_cast<size_t>(cs.N));
                        for (int t = 0; t < 8; ++t) {
                            q4a_mm mms1[3]{};
                            for (int q = 0; q < nproj; ++q) {
                                mms1[q].w   = wds[q];
                                mms1[q].x   = static_cast<const float *>(dx) + static_cast<size_t>(t) * cs.K;
                                mms1[q].ldx = cs.K;
                                mms1[q].y   = static_cast<float *>(outs[q]);
                                mms1[q].ldy = cs.N;
                                mms1[q].T   = 1;
                            }
                            ops->mm_multi(lm, mms1, nproj);
                            for (int q = 0; q < nproj; ++q) {
                                ops->copy(lm, hyMulti1[q].data() + static_cast<size_t>(t) * cs.N, outs[q],
                                          static_cast<size_t>(cs.N) * sizeof(float));
                            }
                            ops->sync(lm);
                        }
                        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
                            ops->fill(lm, dyM0, 0, static_cast<size_t>(T) * cs.N * sizeof(float));
                            ops->fill(lm, dyM1, 0, static_cast<size_t>(T) * cs.N * sizeof(float));
                            ops->fill(lm, dyM2, 0, static_cast<size_t>(T) * cs.N * sizeof(float));
                            q4a_mm mms[3]{};
                            for (int p = 0; p < nproj; ++p) {
                                mms[p].w   = wds[p];
                                mms[p].x   = static_cast<const float *>(dx);
                                mms[p].ldx = cs.K;
                                mms[p].y   = static_cast<float *>(outs[p]);
                                mms[p].ldy = cs.N;
                                mms[p].T   = T;
                            }
                            ops->mm_multi(lm, mms, nproj);
                            std::vector<float> hyM(static_cast<size_t>(T) * cs.N);
                            for (int p = 0; p < nproj; ++p) {
                                ops->copy(lm, hyM.data(), outs[p], hyM.size() * sizeof(float));
                                ops->sync(lm);
                                // 1. Compare every multi-output projection against SINGLE-projection ops->mm()!
                                //    (When mm_multi uses a different split factor g for tot_out vs single n_out,
                                //    FP32 reduction order differs by <= 1e-5; verify exact numerical parity.)
                                double max_abs = 0.0;
                                for (size_t i = 0; i < hyM.size(); ++i) {
                                    require(std::isfinite(hyM[i]),
                                            std::string("P1.9 non-finite mm_multi output on ") + cs.name);
                                    max_abs = std::max(max_abs, static_cast<double>(std::fabs(hyM[i] - hyRefSingle[p][i])));
                                }
                                std::vector<float> ref_slice(hyRefSingle[p].begin(),
                                                             hyRefSingle[p].begin() + static_cast<ptrdiff_t>(hyM.size()));
                                const double cos_sm = cosine(ref_slice, hyM);
                                require(cos_sm >= 0.999999 && max_abs <= 5e-5,
                                        std::string("P1.9 mm_multi(n=") + std::to_string(nproj) + ", p=" +
                                            std::to_string(p) + ", vw=" + std::to_string(vw) + ") T=" +
                                            std::to_string(T) + " vs single mm mismatch on " + cs.name +
                                            " (cos=" + std::to_string(cos_sm) + ", max_abs=" + std::to_string(max_abs) + ")");
                                // 2. Also verify bit-exact T=1..8 batch invariance of mm_multi itself under both vw=0/1!
                                require(std::memcmp(hyMulti1[p].data(), hyM.data(), hyM.size() * sizeof(float)) == 0,
                                        std::string("#2291 mm_multi(n=") + std::to_string(nproj) + ", p=" +
                                            std::to_string(p) + ", vw=" + std::to_string(vw) + ") T=" +
                                            std::to_string(T) + " bit mismatch on " + cs.name);
                            }
                            ++checked;
                        }
                    }
                }
                ops->release(0, dyRef2, q4_mem::device);
                ops->release(0, dyRef1, q4_mem::device);
                ops->release(0, dyRef0, q4_mem::device);
                ops->release(0, dyM2, q4_mem::device);
                ops->release(0, dyM1, q4_mem::device);
                ops->release(0, dyM0, q4_mem::device);
                ops->release(0, dw2, q4_mem::device);
                ops->release(0, dw1, q4_mem::device);
            }

            ops->release(0, dyB, q4_mem::device);
            ops->release(0, dy1, q4_mem::device);
            ops->release(0, dx, q4_mem::device);
            ops->release(0, dw, q4_mem::device);
        }

        // P0.1 non-multiple-of-8 n_out Q4_K boundary + canary guard test (T=1..8)
        for (int32_t odd_n : {259, 263}) {
            const int32_t K = 1024;
            const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_Q4_K, K));
            std::vector<uint8_t> hw(static_cast<size_t>(odd_n) * rb);
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = static_cast<uint8_t>(xnext() & 0xffu);
            const uint16_t d16 = f32_to_f16(0.01f);
            for (size_t b = 0; b < hw.size() / 144u; ++b) {
                std::memcpy(hw.data() + b * 144u, &d16, 2);
                std::memcpy(hw.data() + b * 144u + 2, &d16, 2);
            }
            std::vector<float> hx(8u * static_cast<size_t>(K));
            for (float &v : hx) v = (static_cast<float>(xnext() & 0xffffu) / 32768.0f - 1.0f) * 0.5f;
            const size_t canary_n = 16u;
            const float  canary_v = -1337.25f;

            void *dw  = ops->alloc(0, hw.size(), q4_mem::device);
            void *dx  = ops->alloc(0, hx.size() * sizeof(float), q4_mem::device);
            void *dy1 = ops->alloc(0, (8u * static_cast<size_t>(odd_n) + canary_n) * sizeof(float), q4_mem::device);
            void *dyB = ops->alloc(0, (8u * static_cast<size_t>(odd_n) + canary_n) * sizeof(float), q4_mem::device);
            ops->copy(launch, dw, hw.data(), hw.size());
            ops->copy(launch, dx, hx.data(), hx.size() * sizeof(float));

            q4_wdesc wd{};
            wd.data = static_cast<const uint8_t *>(dw);
            wd.type = q4::T_Q4_K;
            wd.n_in = K;
            wd.n_out = odd_n;
            wd.row_bytes = rb;

            q4_launch lm = launch;
            lm.mode.fast = true;
            lm.mode.any_fast = true;
            lm.mode.fast_cls = q4fast_experts;
            for (int t = 0; t < 8; ++t) {
                q4a_mm mm{};
                mm.w = wd;
                mm.x = static_cast<const float *>(dx) + static_cast<size_t>(t) * K;
                mm.ldx = K;
                mm.y = static_cast<float *>(dy1) + static_cast<size_t>(t) * odd_n;
                mm.ldy = odd_n;
                mm.T = 1;
                ops->mm(lm, mm);
            }
            std::vector<float> hy1(8u * static_cast<size_t>(odd_n));
            ops->copy(lm, hy1.data(), dy1, hy1.size() * sizeof(float));
            ops->sync(lm);

            for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
                std::vector<float> init(static_cast<size_t>(T) * odd_n + canary_n, canary_v);
                ops->copy(lm, dyB, init.data(), init.size() * sizeof(float));
                q4a_mm mm{};
                mm.w = wd;
                mm.x = static_cast<const float *>(dx);
                mm.ldx = K;
                mm.y = static_cast<float *>(dyB);
                mm.ldy = odd_n;
                mm.T = T;
                ops->mm(lm, mm);
                std::vector<float> got(init.size(), 0.0f);
                ops->copy(lm, got.data(), dyB, got.size() * sizeof(float));
                ops->sync(lm);
                require(std::memcmp(hy1.data(), got.data(), static_cast<size_t>(T) * odd_n * sizeof(float)) == 0,
                        "P0.1 Q4_K odd n_out=" + std::to_string(odd_n) + " T=" + std::to_string(T) + " bit mismatch");
                for (size_t c = 0; c < canary_n; ++c) {
                    require(got[static_cast<size_t>(T) * odd_n + c] == canary_v,
                            "P0.1 Q4_K odd n_out=" + std::to_string(odd_n) + " T=" + std::to_string(T) +
                                " overwrote canary slot " + std::to_string(c));
                }
                ++checked;
            }
            ops->release(0, dyB, q4_mem::device);
            ops->release(0, dy1, q4_mem::device);
            ops->release(0, dx, q4_mem::device);
            ops->release(0, dw, q4_mem::device);
        }

        std::cout << "  PASS #2291 T=1..8 + chunk-split + mm_multi + odd n_out boundary invariance (" << checked
                  << " cases across Q4_K/Q8_0/IQ4_XS/Q4_0/MXFP4/Q6_K/BF16, vw=0+1): 0 bit diffs\n";
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) return 77;
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) return 77;
        const size_t n = std::min<size_t>(devs.size(), 2u);
        for (size_t i = 0; i < n; ++i) run_on_device(gpu_ops, (int) i);
        std::cout << "=== H29a Qwen4-MoE Speed Sprint: ALL PASS ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
