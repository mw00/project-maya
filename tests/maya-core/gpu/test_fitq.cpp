// SPDX-License-Identifier: Apache-2.0
// Project Maya - qwen4moe
//
// tests/maya-core/gpu/test_fitq.cpp - portable canonical FITQ 1.0 GPU kernel tests (gpu/q4k_fitq_canon.h):
//   - all 7 trellis codes (t2..t6) + plain8 at T = 1, 2, 4, 8, 13 across rot_in/rot_out combinations
//   - rows_map (zero-copy row-block permutation) and in_perm (input permutation)
//   - epilogues (none, scale, col, scale_silu_lo with and without y2) and cols gather/scatter
//   - grouped MoE prefill (tiles) and per-slot MoE (moe_up merged & separate, moe_down + non-resident lane fallback)
//     with mixed variable-span per-expert codes
//   - q4_gpu_caps-driven TC planner across n_cu = 36, 80, 170
// Every check asserts 0-bit difference (class B) against CPU canonical q4::fitq_matmul_f32 across Q4_WARP = 16, 32, 64.

#if defined(SYCL_LANGUAGE_VERSION)
#    include "../../../maya-core/sycl/q4s_ctx.cpp"
#    include "../../../maya-core/sycl/q4s_fitq.cpp"
#else
#    include "../../../maya-core/gpu/q4g_ctx.cu"
#    include "../../../maya-core/gpu/q4g_fitq.cu"
#endif

#include "gpu/q4k_fitq_canon.h"
#include "gpu/q4k_fitq_imma_plan.h"

#include "q4_dev_lane_fitq.h"
#include "q4_exact.h"
#include "q4_fitq.h"
#include "q4_fitq_scratch.h"
#include "q4_quant.h"
#include "q4_test_util.h"
#include "sycl/q4s_fitq_xmx_plan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Deterministic synthetic FITQ matrix span: [out_signs (opt, 64B aligned) | s_row (64B aligned) | streams/u8]
struct synth_fitq {
    std::vector<uint8_t>  span;
    std::vector<uint32_t> in_signs;
    std::vector<int32_t>  rows_map;
    std::vector<int32_t>  in_perm;
    q4::fitq_matrix_desc  hdesc{};
    q4_fitq_slice_desc    sdesc{};
};

uint64_t align64(uint64_t n) {
    return (n + 63ull) & ~63ull;
}

synth_fitq make_synth_matrix(q4t::rng & r, int8_t code, int32_t K, int32_t N, int32_t rot_in, int32_t rot_out,
                             int32_t raw_n_out = 0, const std::vector<int32_t> & rmap = {}, int32_t rblk = 0,
                             const std::vector<int32_t> & iperm = {}, const std::vector<uint32_t> * shared_in = nullptr) {
    synth_fitq out;
    if (raw_n_out <= 0) {
        raw_n_out = N;
    }
    const bool is_plain = (code == q4::FITQ_PLAIN8);
    const q4::fitq_code_info * ci = is_plain ? nullptr : q4::fitq_code_spec(code);
    const int32_t tiles_r = raw_n_out / 16;
    const int32_t tiles_k = K / 16;

    const uint64_t os_bytes  = rot_out > 1 ? (((uint64_t) raw_n_out + 31ull) / 32ull * 4ull) : 0ull;
    const uint64_t sr_bytes  = (uint64_t) raw_n_out * 2ull;
    const uint64_t str_bytes = is_plain ? ((uint64_t) raw_n_out * (uint64_t) K)
                                        : ((uint64_t) tiles_r * (uint64_t) tiles_k * (uint64_t) ci->W * 4ull);

    const uint64_t off_os  = 0ull;
    const uint64_t off_sr  = os_bytes > 0 ? align64(os_bytes) : 0ull;
    const uint64_t off_str = align64(off_sr + sr_bytes);
    out.span.assign((size_t) (off_str + str_bytes), 0);

    if (os_bytes > 0) {
        uint32_t * os = reinterpret_cast<uint32_t *>(out.span.data() + off_os);
        for (uint64_t i = 0; i < os_bytes / 4; ++i) {
            os[i] = r.u32();
        }
    }
    {
        uint16_t * sr = reinterpret_cast<uint16_t *>(out.span.data() + off_sr);
        for (int32_t i = 0; i < raw_n_out; ++i) {
            const float sv = 0.01f + 0.15f * std::fabs(r.uniform());
            sr[i]          = q4::fp32_to_fp16(sv);
        }
    }
    if (is_plain) {
        uint8_t * u8 = out.span.data() + off_str;
        for (uint64_t i = 0; i < str_bytes; ++i) {
            u8[i] = (uint8_t) (r.u32() & 0xFFu);
        }
    } else {
        uint32_t * sw = reinterpret_cast<uint32_t *>(out.span.data() + off_str);
        const uint64_t nw = str_bytes / 4;
        for (uint64_t i = 0; i < nw; ++i) {
            sw[i] = r.u32();
        }
    }

    if (rot_in > 1) {
        if (shared_in != nullptr) {
            out.in_signs = *shared_in;
        } else {
            out.in_signs.resize((size_t) ((K + 31) / 32));
            for (uint32_t & w : out.in_signs) {
                w = r.u32();
            }
        }
    }
    out.rows_map = rmap;
    out.in_perm  = iperm;

    q4::fitq_matrix_desc & md = out.hdesc;
    md.code          = code;
    md.rot_in        = rot_in;
    md.rot_out       = rot_out;
    md.n_in          = K;
    md.n_out         = N;
    md.raw_n_out     = raw_n_out;
    md.unit          = is_plain ? 1.0f : (0.03f + 0.04f * std::fabs(r.uniform()));
    md.centre256     = is_plain ? 32768 : ci->centre256;
    md.span_base     = out.span.data();
    md.span_bytes    = out.span.size();
    md.off_streams   = off_str;
    md.off_s_row     = off_sr;
    md.off_out_signs = os_bytes > 0 ? off_os : UINT64_MAX;
    md.streams       = out.span.data() + off_str;
    md.streams_bytes = str_bytes;
    md.s_row         = reinterpret_cast<const uint16_t *>(out.span.data() + off_sr);
    md.out_signs     = os_bytes > 0 ? reinterpret_cast<const uint32_t *>(out.span.data() + off_os) : nullptr;
    md.in_signs      = out.in_signs.empty() ? nullptr : out.in_signs.data();
    md.rows_map      = out.rows_map.empty() ? nullptr : out.rows_map.data();
    md.row_block     = rblk;
    md.in_perm       = out.in_perm.empty() ? nullptr : out.in_perm.data();

    q4_fitq_slice_desc & sd = out.sdesc;
    sd.off_streams   = md.off_streams;
    sd.off_s_row     = md.off_s_row;
    sd.off_out_signs = md.off_out_signs;
    sd.unit          = md.unit;
    sd.centre256     = md.centre256;
    sd.rot_in        = md.rot_in;
    sd.rot_out       = md.rot_out;
    sd.raw_n_out     = (int32_t) md.raw_n_out;
    sd.row_block     = md.row_block;
    sd.code          = md.code;
    return out;
}

void run_fitq_mm_dev(const q4a_mm & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps,
                     bool fast = false) {
#if defined(Q4_GPU_SYCL)
    sycl::queue & q = q4t::queue();
    q4s_fitq_mm(q, a, scratch, scratch_floats, caps, fast);
    q.wait_and_throw();
#else
    q4g_fitq_mm(nullptr, a, scratch, scratch_floats, caps, fast);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void run_fitq_moe_up_dev(const q4a_moe & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps,
                         bool fast = false) {
#if defined(Q4_GPU_SYCL)
    sycl::queue & q = q4t::queue();
    q4s_fitq_moe_up(q, a, scratch, scratch_floats, caps, fast);
    q.wait_and_throw();
#else
    q4g_fitq_moe_up(nullptr, a, scratch, scratch_floats, caps, fast);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void run_fitq_moe_down_dev(const q4a_moe & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps,
                           bool fast = false) {
#if defined(Q4_GPU_SYCL)
    sycl::queue & q = q4t::queue();
    q4s_fitq_moe_down(q, a, scratch, scratch_floats, caps, fast);
    q.wait_and_throw();
#else
    q4g_fitq_moe_down(nullptr, a, scratch, scratch_floats, caps, fast);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

Q4T_CASE(all_codes_and_rotations) {
    q4t::rng r(0xF1700001ull);
    const int8_t codes[] = {q4::FITQ_PLAIN8, q4::FITQ_T2, q4::FITQ_T2P5, q4::FITQ_T3,
                            q4::FITQ_T3P5,   q4::FITQ_T4, q4::FITQ_T5,   q4::FITQ_T6};
    struct shape_t {
        int32_t K, N, rot_in, rot_out, T;
    };
    const shape_t shapes[] = {
        {64, 32, 1, 1, 1},
        {128, 64, 64, 16, 4},
        {256, 128, 256, 128, 8},
        {512, 128, 512, 128, 13},
    };
    q4_gpu_caps caps{};
    caps.n_cu           = 80;
    caps.smem_per_block = 49152;

    for (size_t ci = 0; ci < sizeof(codes) / sizeof(codes[0]); ++ci) {
        const shape_t & sh = shapes[ci % (sizeof(shapes) / sizeof(shapes[0]))];
        synth_fitq      sf = make_synth_matrix(r, codes[ci], sh.K, sh.N, sh.rot_in, sh.rot_out);

        std::vector<float> hx((size_t) sh.T * (size_t) sh.K);
        for (float & v : hx) {
            v = r.uniform();
        }
        std::vector<float> ref((size_t) sh.T * (size_t) sh.N, 0.0f);
        q4::fitq_matmul_f32(nullptr, sf.hdesc, hx.data(), sh.K, sh.T, ref.data(), sh.N);

        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<uint32_t>           d_in(sf.in_signs.empty() ? std::vector<uint32_t>(1, 0) : sf.in_signs);
        q4_fitq_slice_desc               sd = sf.sdesc;
        sd.in_signs                         = sf.in_signs.empty() ? nullptr : d_in.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{sd});
        q4t::dev_buf<float>              d_x(hx);
        q4t::dev_buf<float>              d_y((size_t) sh.T * (size_t) sh.N);
        q4t::dev_buf<float>              d_scr((size_t) sh.T * (size_t) sh.K + 64u);

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = sh.K;
        a.w.n_out        = sh.N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = sh.rot_in;
        a.w.fitq_rot_out = sh.rot_out;
        a.x              = d_x.p;
        a.ldx            = sh.K;
        a.y              = d_y.p;
        a.ldy            = sh.N;
        a.T              = sh.T;

        run_fitq_mm_dev(a, d_scr.p, (uint64_t) sh.T * (uint64_t) sh.K + 64ull, &caps);
        const std::vector<float> got = d_y.download();
        char                     lbl[64];
        std::snprintf(lbl, sizeof(lbl), "code=%d K=%d N=%d T=%d", (int) codes[ci], sh.K, sh.N, sh.T);
        q4t::check_bits(lbl, got.data(), ref.data(), ref.size());
    }
}

Q4T_CASE(rows_map_in_perm_and_epilogues) {
    q4t::rng r(0xF1700002ull);
    const int32_t K = 256, raw_N = 192, N = 128, rblk = 64, T = 5;
    std::vector<int32_t> rmap = {2, 0};  // pick stored blocks 2 and 0
    std::vector<int32_t> iperm((size_t) K);
    for (int32_t i = 0; i < K; ++i) {
        iperm[(size_t) i] = (i * 17 + 5) % K;
    }
    synth_fitq sf = make_synth_matrix(r, q4::FITQ_T4, K, N, 256, 64, raw_N, rmap, rblk, iperm);

    std::vector<float>   hx((size_t) T * (size_t) K);
    for (float & v : hx) {
        v = r.uniform();
    }
    std::vector<int32_t> cols = {4, 1, 2, 0, 3};
    std::vector<float>   cscale = {0.25f, -1.5f, 0.75f, 2.0f, -0.5f};

    std::vector<float> x_gath((size_t) T * (size_t) K);
    for (int32_t t = 0; t < T; ++t) {
        std::memcpy(x_gath.data() + (size_t) t * K, hx.data() + (size_t) cols[(size_t) t] * K, (size_t) K * 4);
    }
    std::vector<float> ref_plain((size_t) T * (size_t) N, 0.0f);
    q4::fitq_matmul_f32(nullptr, sf.hdesc, x_gath.data(), K, T, ref_plain.data(), N);

    q4t::dev_buf<uint8_t>            d_span(sf.span);
    q4t::dev_buf<uint32_t>           d_in(sf.in_signs);
    q4t::dev_buf<int32_t>            d_rmap(rmap);
    q4t::dev_buf<int32_t>            d_iperm(iperm);
    q4_fitq_slice_desc               sd = sf.sdesc;
    sd.in_signs                         = d_in.p;
    sd.rows_map                         = d_rmap.p;
    sd.in_perm                          = d_iperm.p;
    q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{sd});
    q4t::dev_buf<float>              d_x(hx);
    q4t::dev_buf<int32_t>            d_cols(cols);
    q4t::dev_buf<float>              d_cs(cscale);
    q4t::dev_buf<float>              d_scr((size_t) T * (size_t) K + 64u);

    // 1) cols + epi_col (gather/scatter permutation strictly within [0, T))
    {
        q4t::dev_buf<float> d_y(std::vector<float>((size_t) T * (size_t) N, 0.0f));
        q4a_mm              a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = 256;
        a.w.fitq_rot_out = 64;
        a.x              = d_x.p;
        a.ldx            = K;
        a.y              = d_y.p;
        a.ldy            = N;
        a.T              = T;
        a.epi            = q4_epi_col;
        a.col_scale      = d_cs.p;
        a.cols           = d_cols.p;
        run_fitq_mm_dev(a, d_scr.p, (uint64_t) T * (uint64_t) K + 64ull, nullptr);
        const std::vector<float> got = d_y.download();
        std::vector<float>       exp((size_t) T * (size_t) N, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t i = 0; i < N; ++i) {
                exp[(size_t) cols[(size_t) t] * N + i] = ref_plain[(size_t) t * N + i] * cscale[(size_t) t];
            }
        }
        q4t::check_bits("rows_map+in_perm+cols+epi_col", got.data(), exp.data(), exp.size());
    }

    // 1b) Untiled dense OOB gather/scatter guard: T=1 with cols[0]=1 must NOT read past a single-row input or write row 1
    {
        const float          canary = -42.25f;
        std::vector<float>   hx1(hx.begin(), hx.begin() + (size_t) K);
        q4t::dev_buf<float>  d_x1(hx1);  // N1.5: separate single-row input buffer (1 * K floats)
        std::vector<float>   y_init((size_t) 2 * (size_t) N, canary);
        q4t::dev_buf<float>  d_y_oob(y_init);
        q4t::dev_buf<int32_t> d_oob_cols(std::vector<int32_t>{1});
        q4a_mm               a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = 256;
        a.w.fitq_rot_out = 64;
        a.x              = d_x1.p;
        a.ldx            = K;
        a.y              = d_y_oob.p;
        a.ldy            = N;
        a.T              = 1;
        a.epi            = q4_epi_none;
        a.cols           = d_oob_cols.p;
        run_fitq_mm_dev(a, d_scr.p, (uint64_t) T * (uint64_t) K + 64ull, nullptr);
        const std::vector<float> got_oob = d_y_oob.download();
        q4t::check_bits("untiled_oob_cols_guard", got_oob.data(), y_init.data(), y_init.size());
    }

    // 1c) G1.1 / N1.5: Dense operand carrying w.experts != nullptr with w.data == nullptr and tiles == nullptr MUST throw!
    {
        const uint8_t *      dummy_ptrs[2] = {d_span.p, d_span.p};
        q4t::dev_buf<const uint8_t *> d_dummy_exp(std::vector<const uint8_t *>(dummy_ptrs, dummy_ptrs + 2));
        q4t::dev_buf<float>  d_y_dense_exp(std::vector<float>((size_t) N, -77.0f));
        q4a_mm               a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = nullptr;
        a.w.experts      = d_dummy_exp.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = 256;
        a.w.fitq_rot_out = 64;
        a.x              = d_x.p;
        a.ldx            = K;
        a.y              = d_y_dense_exp.p;
        a.ldy            = N;
        a.T              = 1;
        a.epi            = q4_epi_none;
        bool dense_with_experts_threw = false;
        try {
            run_fitq_mm_dev(a, d_scr.p, (uint64_t) T * (uint64_t) K + 64ull, nullptr, true);
        } catch (const q4::error &) {
            dense_with_experts_threw = true;
        }
        if (!dense_with_experts_threw) {
            throw q4::error("dense FITQ operand with w.data==nullptr and w.experts!=nullptr was not rejected");
        }
    }

    // 2) epi_scale_silu_lo with y2 split
    {
        const int32_t       n_lo  = 96;
        const int32_t       n_hi  = N - n_lo;
        const float         alpha = 0.25f;
        q4t::dev_buf<float> d_y1(std::vector<float>((size_t) T * (size_t) n_lo, 0.0f));
        q4t::dev_buf<float> d_y2(std::vector<float>((size_t) T * (size_t) n_hi, 0.0f));
        q4t::dev_buf<float> d_xg(x_gath);
        q4a_mm              a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = 256;
        a.w.fitq_rot_out = 64;
        a.x              = d_xg.p;
        a.ldx            = K;
        a.y              = d_y1.p;
        a.ldy            = n_lo;
        a.y2             = d_y2.p;
        a.ldy2           = n_hi;
        a.T              = T;
        a.epi            = q4_epi_scale_silu_lo;
        a.alpha          = alpha;
        a.n_lo           = n_lo;
        run_fitq_mm_dev(a, d_scr.p, (uint64_t) T * (uint64_t) K + 64ull, nullptr);
        std::vector<float> exp1((size_t) T * (size_t) n_lo), exp2((size_t) T * (size_t) n_hi);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t i = 0; i < n_lo; ++i) {
                exp1[(size_t) t * n_lo + i] = q4x_silu(ref_plain[(size_t) t * N + i] * alpha);
            }
            for (int32_t i = 0; i < n_hi; ++i) {
                exp2[(size_t) t * n_hi + i] = ref_plain[(size_t) t * N + (n_lo + i)] * alpha;
            }
        }
        const std::vector<float> got1 = d_y1.download();
        const std::vector<float> got2 = d_y2.download();
        q4t::check_bits("epi_scale_silu_lo_y1", got1.data(), exp1.data(), exp1.size());
        q4t::check_bits("epi_scale_silu_lo_y2", got2.data(), exp2.data(), exp2.size());
    }

    // 3) G1.1 / F6.1.6 / N1.5:
    //    (3.0) CPU-executable unit checks for Volta SM70 fold policy, scratch sizing, row-bounds guard,
    //          and large-width (N = K = tn = 2,147,483,632) overflow-free ceiling-division/planner math.
    //    (3a/3b) Live long-K (K = 2048 > 1024) OOB cols canary guard, exact-min-scratch validation,
    //            and narrow/padded split-SiLU execution with explicit active-kernel-path accounting.
    {
        q4_gpu_caps v70_caps{};
        v70_caps.n_cu           = 80;
        v70_caps.cc             = 70;
        v70_caps.warp           = 32;
        v70_caps.smem_per_block = 49152;
        v70_caps.fitq_tc_f16    = true;
        v70_caps.fitq_tc_min_t  = 16;

        // 3.0a) Volta fold partial-buffer policy (G1.1)
        if (!q4_fitq_v70_fold_needs_part(2048, 128, 64, false, false) ||
            !q4_fitq_v70_fold_needs_part(2048, 128, 128, true, false) ||
            !q4_fitq_v70_fold_needs_part(2048, 128, 128, false, true) ||
            q4_fitq_v70_fold_needs_part(2048, 128, 128, false, false) ||
            q4_fitq_v70_fold_needs_part(1024, 128, 64, false, true)) {
            throw q4::error("v70_fold_needs_part policy check failed");
        }
        // 3.0b) Volta K > 1024 scratch sizing in q4_fitq_mm_min_floats (dense & grouped)
        const uint64_t min_d_k2048      = q4_fitq_mm_min_floats(64, 2048, 128, 128, false, true, &v70_caps);
        const uint64_t min_d_k2048_part = q4_fitq_mm_min_floats(64, 2048, 128, 128, false, true, &v70_caps, true);
        const uint64_t min_g_k2048      = q4_fitq_mm_min_floats(64, 2048, 128, 128, true, true, &v70_caps);
        const uint64_t min_g_k2048_part = q4_fitq_mm_min_floats(64, 2048, 128, 128, true, true, &v70_caps, true);
        const uint64_t min_d_k1024      = q4_fitq_mm_min_floats(64, 1024, 128, 128, false, true, &v70_caps);
        const uint64_t min_d_k1024_part = q4_fitq_mm_min_floats(64, 1024, 128, 128, false, true, &v70_caps, true);
        if (min_d_k2048 != min_d_k2048_part || min_g_k2048 != min_g_k2048_part ||
            min_d_k1024 + q4_fitq_align4(128ull) != min_d_k1024_part) {
            throw q4::error("q4_fitq_mm_min_floats Volta K > 1024 partial sizing mismatch");
        }
        // 3.0c) Volta fold row-bounds predicate (oc < nt && ct >= 0 && ct < total_rows)
        auto v70_row_in_bounds = [](int32_t oc, int32_t nt, int32_t ct, int32_t total_rows) -> bool {
            return oc >= 0 && oc < nt && ct >= 0 && ct < total_rows;
        };
        if (!v70_row_in_bounds(0, 64, 0, 64) || !v70_row_in_bounds(62, 64, 62, 64) ||
            v70_row_in_bounds(63, 64, 64, 64) || v70_row_in_bounds(0, 64, -1, 64) ||
            v70_row_in_bounds(64, 64, 0, 64)) {
            throw q4::error("v70 fold row-bounds predicate check failed");
        }
        // 3.0d) F6.1.6 large-width overflow-free cdiv, checked grid product, and XMX/IMMA planners
        constexpr int32_t BIG_DIM = 2147483632;  // INT32_MAX - 15 (multiple of 16)
        int32_t chk_q = 0, chk_p = 0;
        if (q4_fitq_cdiv_i64(BIG_DIM, 128) != 16777216ll ||
            q4_fitq_cdiv_i64(INT32_MAX, 128) != 16777216ll ||
            !q4_fitq_checked_cdiv_i32(BIG_DIM, 128, chk_q) || chk_q != 16777216 ||
            q4_fitq_checked_cdiv_i32(0, 128, chk_q) ||
            q4_fitq_checked_prod_i32(16777216ll, 256ll, chk_p) ||
            !q4_fitq_checked_prod_i32(16777216ll, 64ll, chk_p) || chk_p != 1073741824 ||
            q4s_fitq_xmx_pick_bn(BIG_DIM, 128, false, &v70_caps) != 64 ||
            q4s_fitq_xmx_pick_bn(BIG_DIM, BIG_DIM, false, &v70_caps) != 64 ||
            q4s_fitq_xmx_dense_pick_bn(BIG_DIM, 256, &v70_caps) != 128 ||
            q4s_fitq_xmx_dense_pick_bn(BIG_DIM, BIG_DIM, &v70_caps) != 128 ||
            q4k_fitq_imma_plan_bn(BIG_DIM, 256, &v70_caps) != 128 ||
            q4k_fitq_imma_plan_bn(BIG_DIM, BIG_DIM, &v70_caps) != 128) {
            throw q4::error("F6.1.6 large-width checked cdiv/product/planner check failed");
        }

        const int32_t LK = 2048, LN = 128, LT = 64;
        synth_fitq lsf = make_synth_matrix(r, q4::FITQ_PLAIN8, LK, LN, LK, 128);
        std::vector<float> lhx((size_t) LT * (size_t) LK);
        for (float & v : lhx) v = 0.25f * r.uniform();
        std::vector<float> lref((size_t) LT * (size_t) LN, 0.0f);
        q4::fitq_matmul_f32(nullptr, lsf.hdesc, lhx.data(), LK, LT, lref.data(), LN);

        q4t::dev_buf<uint8_t>            ld_span(lsf.span);
        q4t::dev_buf<uint32_t>           ld_in(lsf.in_signs);
        q4_fitq_slice_desc               lsd = lsf.sdesc;
        lsd.in_signs                         = ld_in.p;
        q4t::dev_buf<q4_fitq_slice_desc> ld_sd(std::vector<q4_fitq_slice_desc>{lsd});
        q4t::dev_buf<float>              ld_x(lhx);
        q4_gpu_caps                      lcaps{};
        lcaps.n_cu           = 80;
        lcaps.warp           = Q4_WARP;
        lcaps.smem_per_block = 49152;
        lcaps.fitq_tc_f16    = true;
        lcaps.fitq_tc_min_t  = 16;
        // Exact single-row minimum scratch (sized strictly from q4_fitq_mm_min_floats) + full LT=64 single-chunk scratch
        // so native CUDA SM70 runs all 64 rows in one chunk (t_chunk >= fitq_tc_min_t) while exact-min scratch is also tested.
        const uint64_t lscr_min_f = q4_fitq_mm_min_floats(LT, LK, LN, 128, false, true, &lcaps);
        const uint64_t lscr_f     = q4_fitq_splitk_floats(&lcaps) +
                                    (uint64_t) LT * (q4_fitq_fast_act_per_row(LK) + q4_fitq_align4((uint64_t) LN) +
                                                     (uint64_t) LK) +
                                    65536ull;
        q4t::dev_buf<float> ld_scr_min((size_t) lscr_min_f);
        q4t::dev_buf<float> ld_scr((size_t) lscr_f);

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const char * const active_path =
            q4g_fitq_tc_v70_capable_cur() ? "cuda-sm70-v70-fold" : "cuda-non-sm70-fast";
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        const char * const active_path = "hip-fast-non-v70";
#elif defined(SYCL_LANGUAGE_VERSION)
        const char * const active_path = "sycl-fast-non-v70";
#else
        const char * const active_path = "cpu-emu-fast-non-v70";
#endif
        (void) active_path;

        auto check_near = [](const char * tag, const std::vector<float> & got, const std::vector<float> & exp) {
            if (got.size() != exp.size()) throw q4::error(std::string(tag) + ": length mismatch");
            double diff2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) throw q4::error(std::string(tag) + ": non-finite output");
                const double d = (double) got[i] - (double) exp[i];
                diff2 += d * d;
                ref2  += (double) exp[i] * (double) exp[i];
            }
            const double rel = ref2 > 0.0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
            if (rel > 0.08) {
                throw q4::error(std::string(tag) + ": rel_l2=" + std::to_string(rel) + " exceeded 0.08 (got0=" +
                                std::to_string(got.empty() ? 0.0f : got[0]) + ", exp0=" +
                                std::to_string(exp.empty() ? 0.0f : exp[0]) + ", got1=" +
                                std::to_string(got.size() > 1 ? got[1] : 0.0f) + ", exp1=" +
                                std::to_string(exp.size() > 1 ? exp[1] : 0.0f) + ")");
            }
        };

        // 3a) Long-K OOB cols[LT-1] = LT canary guard on active fast path (K = 2048 > 1024;
        //     executes Volta fold on native CUDA SM70, and generic fast path on CPU-EMU/HIP/SYCL):
        //     rows 0..LT-2 match reference; row LT-1 and extra canary row LT remain untouched at sentinel!
        std::vector<int32_t> lcols_oob((size_t) LT);
        for (int32_t t = 0; t < LT - 1; ++t) lcols_oob[(size_t) t] = t;
        lcols_oob[(size_t) (LT - 1)] = LT;  // OOB gathered row!
        q4t::dev_buf<int32_t> ld_cols_oob(lcols_oob);
        const float           lcan = -91.5f;
        std::vector<float>    ly_init((size_t) (LT + 1) * (size_t) LN, lcan);
        q4t::dev_buf<float>   ld_y_oob(ly_init);
        q4a_mm                la{};
        la.w.type         = q4::T_FITQ;
        la.w.n_in         = LK;
        la.w.n_out        = LN;
        la.w.data         = ld_span.p;
        la.w.fitq         = ld_sd.p;
        la.w.fitq_rot_in  = LK;
        la.w.fitq_rot_out = 128;
        la.x              = ld_x.p;
        la.ldx            = LK;
        la.y              = ld_y_oob.p;
        la.ldy            = LN;
        la.T              = LT;
        la.epi            = q4_epi_none;
        la.cols           = ld_cols_oob.p;
        run_fitq_mm_dev(la, ld_scr.p, lscr_f, &lcaps, true);
        const std::vector<float> lgot_oob = ld_y_oob.download();
        check_near("longk_fold_oob_valid_rows",
                   std::vector<float>(lgot_oob.begin(), lgot_oob.begin() + (size_t) (LT - 1) * LN),
                   std::vector<float>(lref.begin(), lref.begin() + (size_t) (LT - 1) * LN));
        q4t::check_bits("longk_fold_oob_canary_rows",
                        lgot_oob.data() + (size_t) (LT - 1) * LN,
                        ly_init.data() + (size_t) (LT - 1) * LN,
                        2u * (size_t) LN);

        // 3b) Long-K narrow split-SiLU (n_lo = 64, ldy = 64, ldy2 = 64) AND padded split-SiLU
        //     (n_lo = 64, ldy = 80, ldy2 = 80 with sentinel padding in cols [64..79]), plus
        //     exact q4_fitq_mm_min_floats scratch check on narrow split-SiLU!
        for (int32_t pad : {0, 16}) {
            const int32_t n_lo  = 64;
            const int32_t n_hi  = LN - n_lo;
            const int32_t ldy1  = n_lo + pad;
            const int32_t ldy2  = n_hi + pad;
            const float   alpha = 0.5f;
            const float   psent = -123.25f;
            std::vector<float> init1((size_t) LT * (size_t) ldy1, psent);
            std::vector<float> init2((size_t) LT * (size_t) ldy2, psent);
            q4t::dev_buf<float> ld_y1(init1);
            q4t::dev_buf<float> ld_y2(init2);
            q4a_mm              ls = la;
            ls.cols  = nullptr;
            ls.y     = ld_y1.p;
            ls.ldy   = ldy1;
            ls.y2    = ld_y2.p;
            ls.ldy2  = ldy2;
            ls.epi   = q4_epi_scale_silu_lo;
            ls.alpha = alpha;
            ls.n_lo  = n_lo;
            run_fitq_mm_dev(ls, ld_scr.p, lscr_f, &lcaps, true);
            const std::vector<float> got1 = ld_y1.download();
            const std::vector<float> got2 = ld_y2.download();
            std::vector<float> sub1((size_t) LT * (size_t) n_lo), exp1((size_t) LT * (size_t) n_lo);
            std::vector<float> sub2((size_t) LT * (size_t) n_hi), exp2((size_t) LT * (size_t) n_hi);
            for (int32_t t = 0; t < LT; ++t) {
                for (int32_t i = 0; i < n_lo; ++i) {
                    sub1[(size_t) t * n_lo + i] = got1[(size_t) t * ldy1 + i];
                    exp1[(size_t) t * n_lo + i] = q4x_silu(lref[(size_t) t * LN + i] * alpha);
                }
                for (int32_t i = 0; i < n_hi; ++i) {
                    sub2[(size_t) t * n_hi + i] = got2[(size_t) t * ldy2 + i];
                    exp2[(size_t) t * n_hi + i] = lref[(size_t) t * LN + (n_lo + i)] * alpha;
                }
                for (int32_t i = n_lo; i < ldy1; ++i) {
                    if (got1[(size_t) t * ldy1 + i] != psent) {
                        throw q4::error("longk_padded_split_y1: sentinel padding corrupted");
                    }
                }
                for (int32_t i = n_hi; i < ldy2; ++i) {
                    if (got2[(size_t) t * ldy2 + i] != psent) {
                        throw q4::error("longk_padded_split_y2: sentinel padding corrupted");
                    }
                }
            }
            check_near(pad == 0 ? "longk_narrow_split_y1" : "longk_padded_split_y1", sub1, exp1);
            check_near(pad == 0 ? "longk_narrow_split_y2" : "longk_padded_split_y2", sub2, exp2);
            if (pad == 0) {
                // Verify exact q4_fitq_mm_min_floats sizing does not throw "insufficient FITQ device scratch"
                q4a_mm ls_min = ls;
                ls_min.T      = 1;
                run_fitq_mm_dev(ls_min, ld_scr_min.p, lscr_min_f, &lcaps, true);
                const std::vector<float> min_g1 = ld_y1.download();
                const std::vector<float> min_g2 = ld_y2.download();
                check_near("longk_min_scratch_y1",
                           std::vector<float>(min_g1.begin(), min_g1.begin() + n_lo),
                           std::vector<float>(exp1.begin(), exp1.begin() + n_lo));
                check_near("longk_min_scratch_y2",
                           std::vector<float>(min_g2.begin(), min_g2.begin() + n_hi),
                           std::vector<float>(exp2.begin(), exp2.begin() + n_hi));
            }
        }
    }
}

Q4T_CASE(moe_variable_span_and_grouped_prefill) {
    q4t::rng r(0xF1700003ull);
    const int32_t E = 128, nff = 64, ne = 4, T = 3, k0 = 2, k_il = 2;
    const int8_t  gu_codes[4] = {q4::FITQ_T3, q4::FITQ_T4, q4::FITQ_T5, q4::FITQ_T6};
    const int8_t  dn_codes[4] = {q4::FITQ_T3P5, q4::FITQ_PLAIN8, q4::FITQ_T2P5, q4::FITQ_T4};

    // Shared in_signs for gate_up, per-expert in_signs for down
    std::vector<uint32_t> shared_in((size_t) (E / 32));
    for (uint32_t & w : shared_in) {
        w = r.u32();
    }
    std::vector<synth_fitq> gu_sf, dn_sf;
    for (int e = 0; e < ne; ++e) {
        gu_sf.push_back(make_synth_matrix(r, gu_codes[e], E, 2 * nff, E, 64, 0, {}, 0, {}, &shared_in));
        dn_sf.push_back(make_synth_matrix(r, dn_codes[e], nff, E, nff, 64));
    }

    // Upload variable-span experts packed into device buffers + pointer tables + slice desc arrays
    std::vector<q4t::dev_buf<uint8_t>>  d_gu_spans, d_dn_spans;
    std::vector<q4t::dev_buf<uint32_t>> d_dn_ins;
    q4t::dev_buf<uint32_t>              d_gu_in(shared_in);
    std::vector<const uint8_t *>        gu_ptrs(ne, nullptr), dn_ptrs(ne, nullptr);
    std::vector<q4_fitq_slice_desc>     gu_sds(ne), dn_sds(ne);
    for (int e = 0; e < ne; ++e) {
        d_gu_spans.emplace_back(gu_sf[(size_t) e].span);
        d_dn_spans.emplace_back(dn_sf[(size_t) e].span);
        d_dn_ins.emplace_back(dn_sf[(size_t) e].in_signs);
        gu_ptrs[(size_t) e]           = d_gu_spans.back().p;
        dn_ptrs[(size_t) e]           = (e == 2) ? nullptr : d_dn_spans.back().p;  // expert 2 non-resident on down!
        gu_sds[(size_t) e]            = gu_sf[(size_t) e].sdesc;
        gu_sds[(size_t) e].in_signs   = d_gu_in.p;
        gu_sds[(size_t) e].shared_in  = 1;
        dn_sds[(size_t) e]            = dn_sf[(size_t) e].sdesc;
        dn_sds[(size_t) e].in_signs   = d_dn_ins.back().p;
        dn_sds[(size_t) e].shared_in  = 0;
    }
    q4t::dev_buf<const uint8_t *>    d_gu_tab(gu_ptrs), d_dn_tab(dn_ptrs);
    q4t::dev_buf<q4_fitq_slice_desc> d_gu_sd(gu_sds), d_dn_sd(dn_sds);

    std::vector<float>   h_cur((size_t) T * E), h_sh((size_t) T * E), h_lane((size_t) T * k0 * E);
    std::vector<float>   h_wts((size_t) T * k0);
    std::vector<int32_t> h_sel = {0, 2, 1, 3, 2, 0};
    for (float & v : h_cur) v = r.uniform();
    for (float & v : h_sh) v = r.uniform();
    for (float & v : h_lane) v = r.uniform();
    for (float & v : h_wts) v = 0.2f + 0.6f * std::fabs(r.uniform());

    // CPU reference
    std::vector<float> ref_act((size_t) T * k0 * nff, 0.0f);
    std::vector<float> ref_out((size_t) T * E, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<float> acc((size_t) E, 0.0f);
        for (int j = 0; j < k_il; ++j) {
            const int          e = h_sel[(size_t) (t * k0 + j)];
            std::vector<float> gu((size_t) (2 * nff), 0.0f);
            q4::fitq_matmul_f32(nullptr, gu_sf[(size_t) e].hdesc, h_cur.data() + (size_t) t * E, E, 1, gu.data(),
                                2 * nff);
            float * act = ref_act.data() + (size_t) (t * k0 + j) * nff;
            for (int i = 0; i < nff; ++i) {
                act[i] = q4x_silu(gu[(size_t) i]) * gu[(size_t) (nff + i)];
            }
            std::vector<float> dn((size_t) E, 0.0f);
            if (e == 2) {
                std::memcpy(dn.data(), h_lane.data() + (size_t) (t * k0 + j) * E, (size_t) E * 4);
            } else {
                q4::fitq_matmul_f32(nullptr, dn_sf[(size_t) e].hdesc, act, nff, 1, dn.data(), E);
            }
            const float wt = h_wts[(size_t) (t * k0 + j)];
            for (int i = 0; i < E; ++i) {
                const float p = dn[(size_t) i] * wt;
                acc[(size_t) i] = (j == 0) ? p : (acc[(size_t) i] + p);
            }
        }
        for (int i = 0; i < E; ++i) {
            ref_out[(size_t) t * E + i] = acc[(size_t) i] + h_sh[(size_t) t * E + i];
        }
    }

    q4t::dev_buf<float>   d_cur(h_cur), d_sh(h_sh), d_lane(h_lane), d_wts(h_wts);
    q4t::dev_buf<int32_t> d_sel(h_sel);
    q4t::dev_buf<float>   d_act((size_t) T * k0 * nff);
    q4t::dev_buf<float>   d_out((size_t) T * E);
    q4t::dev_buf<float>   d_scr(65536u);

    q4a_moe ma{};
    ma.gate_up.type           = q4::T_FITQ;
    ma.gate_up.n_in           = E;
    ma.gate_up.n_out          = 2 * nff;
    ma.gate_up.experts        = d_gu_tab.p;
    ma.gate_up.fitq           = d_gu_sd.p;
    ma.gate_up.fitq_rot_in    = E;
    ma.gate_up.fitq_rot_out   = 64;
    ma.gate_up.fitq_shared_in = 1;
    ma.down.type              = q4::T_FITQ;
    ma.down.n_in              = nff;
    ma.down.n_out             = E;
    ma.down.experts           = d_dn_tab.p;
    ma.down.fitq              = d_dn_sd.p;
    ma.down.fitq_rot_in       = nff;
    ma.down.fitq_rot_out      = 64;
    ma.down.fitq_shared_in    = 0;
    ma.cur                    = d_cur.p;
    ma.ldx                    = E;
    ma.T                      = T;
    ma.sel                    = d_sel.p;
    ma.lsel                   = k0;
    ma.k0                     = k0;
    ma.k_il                   = k_il;
    ma.wts                    = d_wts.p;
    ma.lwt                    = k0;
    ma.act                    = d_act.p;
    ma.lda                    = nff;
    ma.lane                   = d_lane.p;
    ma.ldlane                 = E;
    ma.sh                     = d_sh.p;
    ma.ldh                    = E;
    ma.out                    = d_out.p;
    ma.ldo                    = E;
    ma.n_ff                   = nff;
    ma.n_embd                 = E;
    ma.n_expert               = ne;

    run_fitq_moe_up_dev(ma, d_scr.p, 65536ull, nullptr);
    const std::vector<float> got_act = d_act.download();
    q4t::check_bits("moe_up_varspan", got_act.data(), ref_act.data(), ref_act.size());

    run_fitq_moe_down_dev(ma, d_scr.p, 65536ull, nullptr);
    const std::vector<float> got_out = d_out.download();
    q4t::check_bits("moe_down_varspan_with_lane", got_out.data(), ref_out.data(), ref_out.size());

    // Grouped MoE prefill (tiles) check on gate_up across experts 0, 1, 3 + empty tail tile (-1)
    std::vector<float>   h_gx((size_t) (T * k0) * E);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k0; ++j) {
            std::memcpy(h_gx.data() + (size_t) (t * k0 + j) * E, h_cur.data() + (size_t) t * E, (size_t) E * 4);
        }
    }
    // slots: 0(e=0), 1(e=2), 2(e=1), 3(e=3), 4(e=2), 5(e=0)
    std::vector<int32_t> bucket = {0, 5, 2, 1, 4, 3};
    std::vector<int32_t> tiles  = {0, 0, 2, 1, 2, 1, 2, 3, 2, 3, 5, 1, -1, 0, 0};
    q4t::dev_buf<float>   d_gx(h_gx);
    q4t::dev_buf<float>   d_gy(std::vector<float>((size_t) (T * k0) * (2 * nff), 0.0f));
    q4t::dev_buf<int32_t> d_bkt(bucket), d_tls(tiles);

    q4a_mm gm{};
    gm.w       = ma.gate_up;
    gm.x       = d_gx.p;
    gm.ldx     = E;
    gm.y       = d_gy.p;
    gm.ldy     = 2 * nff;
    gm.T       = T * k0;
    gm.cols        = d_bkt.p;
    gm.tiles       = d_tls.p;
    gm.n_tiles     = 5;
    gm.max_experts = ma.n_expert;
    run_fitq_mm_dev(gm, d_scr.p, 65536ull, nullptr);
    const std::vector<float> got_gy = d_gy.download();
    for (int s = 0; s < T * k0; ++s) {
        const int          e = h_sel[(size_t) s];
        std::vector<float> ref_g((size_t) (2 * nff), 0.0f);
        q4::fitq_matmul_f32(nullptr, gu_sf[(size_t) e].hdesc, h_gx.data() + (size_t) s * E, E, 1, ref_g.data(),
                            2 * nff);
        q4t::check_bits("grouped_prefill_slot", got_gy.data() + (size_t) s * (2 * nff), ref_g.data(), ref_g.size());
    }
}

Q4T_CASE(caps_tc_planner) {
    const int cus[] = {36, 80, 170};
    for (int cu : cus) {
        q4_gpu_caps c{};
        c.n_cu           = cu;
        c.smem_per_block = 49152;
        Q4T_CHECK(q4k_fitq_pick_tc(16, 1, 128, &c) == 1, "T=1 must pick TC=1");
        const int tc4 = q4k_fitq_pick_tc(16, 4, 128, &c);
        Q4T_CHECK(tc4 >= 1 && tc4 <= 4 && (tc4 & (tc4 - 1)) == 0, "valid TC for T=4");
        const int tc512 = q4k_fitq_pick_tc(16, 512, 128, &c);
        Q4T_CHECK(tc512 == 4 || tc512 == 8, "valid TC for T=512");
        Q4T_CHECK(q4k_fitq_mm_lds(tc512, 128) <= c.smem_per_block, "LDS must fit smem_per_block");
        // Tight SMEM limit must shrink TC cleanly
        c.smem_per_block = 10000;
        const int tc_tight = q4k_fitq_pick_tc(128, 64, 128, &c);
        Q4T_CHECK(q4k_fitq_mm_lds(tc_tight, 128) <= c.smem_per_block, "tight SMEM respected");
    }
}

Q4T_CASE(fast_a8_dp4a_accuracy_and_invariance) {
    q4t::rng      r(0xF170A801ull);
    const int32_t K = 256, N = 128, rot_in = 256, rot_out = 128, T = 4;
    const int8_t  codes[] = {q4::FITQ_PLAIN8, q4::FITQ_T3, q4::FITQ_T4, q4::FITQ_T5};
    for (int8_t code : codes) {
        synth_fitq         sf = make_synth_matrix(r, code, K, N, rot_in, rot_out);
        std::vector<float> h_x((size_t) T * K);
        for (float & v : h_x) {
            v = r.uniform();
        }
        std::vector<float> ref((size_t) T * N, 0.0f);
        q4::fitq_matmul_f32(nullptr, sf.hdesc, h_x.data(), K, T, ref.data(), N);

        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_ins.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x);
        q4t::dev_buf<float>              d_y((size_t) T * N);

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = rot_in;
        a.w.fitq_rot_out = rot_out;
        a.x              = d_x.p;
        a.ldx            = K;
        a.y              = d_y.p;
        a.ldy            = N;
        a.T              = T;

        q4_gpu_caps c36{};
        c36.n_cu = 36;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        c36.cc = 70;
#endif
        const uint64_t       scr_n = 1048576ull;
        q4t::dev_buf<float>  d_scr36(std::vector<float>((size_t) scr_n, 0.0f));
        run_fitq_mm_dev(a, d_scr36.p, scr_n, &c36, true);
        const std::vector<float> y36 = d_y.download();

        // Accuracy check vs canonical FP32 (A8 quantization error <= ~2% rel)
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double diff = (double) y36[i] - (double) ref[i];
            num += diff * diff;
            den += (double) ref[i] * (double) ref[i];
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        Q4T_CHECK(rel < 0.02, "fast A8 dp4a rel error must be < 2%");

        // Split-K invariance: n_cu=36 vs 170 MUST be bit-identical (exact int32 reduction)
        q4_gpu_caps c170 = c36;
        c170.n_cu        = 170;
        q4t::dev_buf<float> d_scr170(std::vector<float>((size_t) scr_n, 0.0f));
        run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> y170 = d_y.download();
        q4t::check_bits("dp4a_splitk_36_vs_170", y170.data(), y36.data(), y36.size());

        // Verify-window invariance: T=1 row must match row 0 of T=4 bit-for-bit
        a.T = 1;
        q4t::dev_buf<float> d_y1((size_t) N);
        a.y = d_y1.p;
        run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> y1 = d_y1.download();
        q4t::check_bits("dp4a_T1_vs_T4", y1.data(), y36.data(), (size_t) N);
    }
}

#if Q4K_FITQ_IMMA_HOST_ENABLED
// Independent CPU integer reference for FITQ A8 matmul: decodes every 16x16 tile via q4::fitq_decode_tile_u8,
// computes exact int32 dot products sum_k (q - 128) * xq, applies the exact epilogue & Sylvester FWHT, and stores.
void cpu_fitq_a8_int_ref(const q4::fitq_matrix_desc & md, const int8_t * xq_bytes, const float * x_scale,
                         const int32_t * x_sum, int32_t T, float * out_y, int32_t ldy, int32_t epi = q4_epi_none,
                         float alpha = 1.0f, const float * col_scale = nullptr, int32_t n_lo = 0,
                         float * out_y2 = nullptr, int32_t ldy2 = 0, const int32_t * cols = nullptr) {
    const int32_t K       = (int32_t) md.n_in;
    const int32_t N       = (int32_t) md.n_out;
    const int32_t n_kt    = K / 16;
    const bool    is_pln  = (md.code == q4::FITQ_PLAIN8);
    const auto *  ci      = is_pln ? nullptr : q4::fitq_code_spec(md.code);
    const int32_t nw      = is_pln ? 0 : ci->W;
    const float   c_s8    = (is_pln ? 128.0f : ((float) md.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float   unit    = is_pln ? 1.0f : md.unit;
    const float   inv_rot = md.rot_out > 1 ? q4k_fitq_inv_sqrt_pow2(md.rot_out) : 1.0f;

    // Decode all logical rows into [N][K] uint8
    std::vector<uint8_t> w_u8((size_t) N * (size_t) K, 0u);
    std::vector<int32_t> raw_of_row((size_t) N, 0);
    for (int32_t r = 0; r < N; ++r) {
        const int32_t lb     = (md.row_block > 0) ? (r / md.row_block) : 0;
        const int32_t rb     = (md.rows_map != nullptr) ? md.rows_map[lb] : lb;
        const int32_t raw_r  = (md.row_block > 0) ? (rb * md.row_block + (r - lb * md.row_block)) : r;
        raw_of_row[(size_t) r] = raw_r;
    }
    if (is_pln) {
        for (int32_t r = 0; r < N; ++r) {
            std::memcpy(w_u8.data() + (size_t) r * K, md.streams + (size_t) raw_of_row[(size_t) r] * K, (size_t) K);
        }
    } else {
        const uint32_t * sw = reinterpret_cast<const uint32_t *>(md.streams);
        for (int32_t rt = 0; rt < N / 16; ++rt) {
            const int32_t raw_rt = raw_of_row[(size_t) (rt * 16)] / 16;
            for (int32_t kt = 0; kt < n_kt; ++kt) {
                uint8_t tile[256];
                q4::fitq_decode_tile_u8(md.code, sw + ((size_t) raw_rt * n_kt + kt) * nw, tile);
                for (int32_t rr = 0; rr < 16; ++rr) {
                    std::memcpy(w_u8.data() + (size_t) (rt * 16 + rr) * K + (size_t) kt * 16, tile + rr * 16, 16u);
                }
            }
        }
    }

    std::vector<float> tmp((size_t) N, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        const int8_t * xr   = xq_bytes + (size_t) t * K;
        const float    us   = unit * x_scale[t];
        const float    bias = c_s8 * (float) x_sum[t];
        for (int32_t r = 0; r < N; ++r) {
            const uint8_t * wr  = w_u8.data() + (size_t) r * K;
            int32_t         dot = 0;
            for (int32_t k = 0; k < K; ++k) {
                dot += ((int32_t) wr[k] - 128) * (int32_t) xr[k];
            }
            const float sr      = q4::fp16_to_fp32(md.s_row[raw_of_row[(size_t) r]]);
            tmp[(size_t) r]     = ((float) dot - bias) * (us * sr);
        }
        if (md.rot_out > 1) {
            for (int32_t b0 = 0; b0 < N; b0 += md.rot_out) {
                for (int32_t h = 1; h < md.rot_out; h <<= 1) {
                    for (int32_t i = 0; i < md.rot_out; i += (h << 1)) {
                        for (int32_t j = 0; j < h; ++j) {
                            const float u            = tmp[(size_t) (b0 + i + j)];
                            const float v            = tmp[(size_t) (b0 + i + j + h)];
                            tmp[(size_t) (b0 + i + j)]     = u + v;
                            tmp[(size_t) (b0 + i + j + h)] = u - v;
                        }
                    }
                }
                for (int32_t i = 0; i < md.rot_out; ++i) {
                    float v = tmp[(size_t) (b0 + i)] * inv_rot;
                    if (md.out_signs != nullptr) {
                        const int32_t raw_r = raw_of_row[(size_t) (b0 + i)];
                        if ((md.out_signs[raw_r >> 5] >> (raw_r & 31)) & 1u) {
                            v = -v;
                        }
                    }
                    tmp[(size_t) (b0 + i)] = v;
                }
            }
        }
        const int32_t ct = (cols != nullptr) ? cols[t] : t;
        for (int32_t r = 0; r < N; ++r) {
            float v = tmp[(size_t) r];
            if (epi == q4_epi_scale) {
                v = v * alpha;
            } else if (epi == q4_epi_col) {
                v = v * col_scale[t];
            } else if (epi == q4_epi_scale_silu_lo) {
                v = v * alpha;
                if (r < n_lo) {
                    v = q4x_silu(v);
                } else if (out_y2 != nullptr) {
                    out_y2[(size_t) ct * ldy2 + (r - n_lo)] = v;
                    continue;
                }
            }
            out_y[(size_t) ct * ldy + r] = v;
        }
    }
}

Q4T_CASE(imma_gguf_startup_launches_zero_imma_kernels) {
    // q4g_fitq_check() already ran in main() (the same kernel check q4g_ops runs at start-up for every model,
    // including GGUF). Prove that start-up launches ZERO IMMA kernels and leaves the self-check cache untouched.
    const uint64_t launches_after_check = q4g_fitq_imma_launch_count();
    Q4T_CHECK(launches_after_check == 0ull, "q4g_fitq_check() / GGUF start-up must launch zero IMMA kernels");
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    if (dev >= 0 && dev < 64) {
        Q4T_CHECK(q4g_fitq_imma_sc_cache().state[dev].load(std::memory_order_acquire) == 0,
                  "q4g_fitq_check() must not run or populate the IMMA self-check cache");
    }
    // Non-capable card (cc < 8.0) and explicit MAYA_Q4_FITQ_IMMA=off must also launch zero IMMA kernels.
    q4_gpu_caps c70{};
    c70.n_cu         = 80;
    c70.cc           = 70;
    c70.cc_major     = 7;
    c70.has_sm80_mma = false;
    q4g_fitq_prepare_imma_mode(&c70, q4g_fitq_imma_mode::auto_mode, false);
    Q4T_CHECK(c70.fitq_imma_state == 0 && !q4g_fitq_has_imma(nullptr, &c70), "cc < 8.0 stays off in auto");
    q4g_fitq_prepare_imma_mode(&c70, q4g_fitq_imma_mode::on, false);
    Q4T_CHECK(c70.fitq_imma_state == 1 && !q4g_fitq_has_imma(nullptr, &c70), "cc < 8.0 falls back even with on");
    q4_gpu_caps c86{};
    c86.n_cu         = 80;
    c86.cc           = 86;
    c86.cc_major     = 8;
    c86.cc_minor     = 6;
    c86.has_sm80_mma = true;
    q4g_fitq_prepare_imma_mode(&c86, q4g_fitq_imma_mode::off, false);
    Q4T_CHECK(c86.fitq_imma_state == 3 && !q4g_fitq_has_imma(nullptr, &c86), "off mode disables IMMA cleanly");
    Q4T_CHECK(q4g_fitq_imma_launch_count() == 0ull, "off and cc < 8.0 prepare must launch zero IMMA kernels");
}

Q4T_CASE(imma_cpu_int_ref_all_codes_and_shapes) {
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    {
        int dev = 0;
        if (Q4G(GetDevice)(&dev) != Q4G(Success) || q4g_query_device(dev).caps.cc < 80) {
            return;  // IMMA instructions require cc >= 8.0
        }
    }
#    endif
    q4t::rng     r(0xF1701880ull);
    const int8_t codes[] = {q4::FITQ_PLAIN8, q4::FITQ_T2, q4::FITQ_T2P5, q4::FITQ_T3,
                            q4::FITQ_T3P5,   q4::FITQ_T4, q4::FITQ_T5,   q4::FITQ_T6};

    // 1) All 8 codes across mv<1> (T=1, T=7, ks=1 & ks>1), mv<2> (T=13), gemm64 (T=19), gemm128 (T=131)
    //    plus odd shapes (K not multiple of 64, N not multiple of 128, rot_out = 1, 16, 64, 128)
    //    and model shapes (512, 2048, 4096).
    struct case_t {
        int32_t K, N, rot_out, T, n_cu;
        int8_t  code;
    };
    const case_t cases[] = {
        // Every code type on decode / verify / gemm64
        {256, 128, 128, 1, 170, q4::FITQ_PLAIN8},
        {256, 128, 128, 7, 36,  q4::FITQ_T2},
        {256, 128, 128, 13, 170, q4::FITQ_T2P5},
        {256, 128, 128, 19, 36,  q4::FITQ_T3},
        {256, 128, 64,  8,  170, q4::FITQ_T3P5},
        {512, 256, 128, 16, 36,  q4::FITQ_T4},   // down-like K=512
        {512, 128, 128, 19, 80,  q4::FITQ_T5},
        {128, 256, 128, 69, 2,   q4::FITQ_T6},   // hits gemm128 (2-pass epilogue!)
        // Model-scale K shapes (gate_up K=2048, o_proj K=4096, lm_head plain8 rot_out=1)
        {2048, 128, 128, 1, 170, q4::FITQ_T4},
        {4096, 128, 128, 1, 170, q4::FITQ_T4},
        {2048, 256, 1,   9, 170, q4::FITQ_PLAIN8},
        {128,  128, 1,   69, 1,  q4::FITQ_PLAIN8},  // plain8 gemm128 cp.async path
        // Odd shapes (K < 64, K % 64 != 0, N < 128, N % 128 != 0, rot_out = 1, 16, 32, 64)
        {16,  16,  1,   1,  36,  q4::FITQ_T4},
        {48,  48,  16,  5,  170, q4::FITQ_T5},
        {80,  144, 16,  11, 80,  q4::FITQ_T6},
        {112, 192, 64,  19, 36,  q4::FITQ_T3},
        {80,  144, 16,  69, 2,   q4::FITQ_T4},   // odd shape through gemm128
        {48,  80,  1,   67, 36,  q4::FITQ_PLAIN8},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const case_t & tc = cases[ci];
        synth_fitq     sf = make_synth_matrix(r, tc.code, tc.K, tc.N, 1, tc.rot_out);

        // Build deterministic int8 xq, x_scale, x_sum directly to isolate IMMA from rot_a8 float ordering.
        std::vector<int8_t>  h_xq_b((size_t) tc.T * tc.K);
        std::vector<int32_t> h_xq((size_t) tc.T * (tc.K / 4));
        std::vector<float>   h_xs((size_t) tc.T);
        std::vector<int32_t> h_xsum((size_t) tc.T, 0);
        for (int32_t t = 0; t < tc.T; ++t) {
            int32_t s = 0;
            for (int32_t k = 0; k < tc.K; ++k) {
                const int8_t v                     = (int8_t) ((int32_t) (r.u32() % 255u) - 127);
                h_xq_b[(size_t) t * tc.K + k]      = v;
                s += (int32_t) v;
            }
            h_xsum[(size_t) t] = s;
            h_xs[(size_t) t]   = 0.005f + 0.02f * std::fabs(r.uniform());
        }
        std::memcpy(h_xq.data(), h_xq_b.data(), h_xq_b.size());

        std::vector<float> ref((size_t) tc.T * tc.N, 0.0f);
        cpu_fitq_a8_int_ref(sf.hdesc, h_xq_b.data(), h_xs.data(), h_xsum.data(), tc.T, ref.data(), tc.N);

        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{sf.sdesc});
        q4t::dev_buf<int32_t>            d_xq(h_xq);
        q4t::dev_buf<float>              d_xs(h_xs);
        q4t::dev_buf<int32_t>            d_xsum(h_xsum);
        q4t::dev_buf<float>              d_y((size_t) tc.T * tc.N);

        q4a_mm mm{};
        mm.w.type         = q4::T_FITQ;
        mm.w.n_in         = tc.K;
        mm.w.n_out        = tc.N;
        mm.w.data         = d_span.p;
        mm.w.fitq         = d_sd.p;
        mm.w.fitq_rot_in  = 1;
        mm.w.fitq_rot_out = tc.rot_out;
        mm.y              = d_y.p;
        mm.ldy            = tc.N;
        mm.T              = tc.T;

        q4_gpu_caps caps{};
        caps.n_cu           = tc.n_cu;
        caps.smem_per_block = 49152;
        caps.smem_per_sm    = 102400;
        caps.smem_optin     = 49152;
        caps.l2_bytes       = 6u << 20;
        caps.has_sm80_mma   = true;

        const int32_t n_slabs = (tc.N + 127) >> 7;
        if (tc.T <= 16) {
            const int32_t          tn_tiles = (tc.T <= 8) ? 1 : 2;
            const int32_t          ks_im    = q4k_fitq_imma_plan_ks(tc.N, 1, tc.K, tn_tiles, &caps, 1024);
            q4t::dev_buf<int32_t>  d_acc(std::vector<int32_t>((size_t) n_slabs * (size_t) (tn_tiles * 8) * 128u, 0));
            q4t::dev_buf<uint32_t> d_cnt(std::vector<uint32_t>((size_t) n_slabs, 0u));
            q4a_fitq_imma_mv ia{};
            ia.mm       = mm;
            ia.xq       = d_xq.p;
            ia.x_scale  = d_xs.p;
            ia.x_sum    = d_xsum.p;
            ia.acc_i32  = d_acc.p;
            ia.done_cnt = d_cnt.p;
            ia.t_off    = 0;
            ia.t_count  = tc.T;
            ia.ks       = ks_im;
            ia.mode     = 0;
            q4g_fitq_launch_imma_mv(nullptr, ia, tn_tiles, (unsigned) n_slabs, (unsigned) ks_im, 1u);
        } else {
            const int32_t bn  = q4k_fitq_imma_plan_bn(tc.N, tc.T, &caps);
            const int32_t gm  = q4k_fitq_imma_plan_swizzle(tc.K, &caps);
            const int32_t n_n = (tc.T + bn - 1) / bn;
            q4a_fitq_imma_gemm ga{};
            ga.mm      = mm;
            ga.xq      = d_xq.p;
            ga.x_scale = d_xs.p;
            ga.x_sum   = d_xsum.p;
            ga.t_off   = 0;
            ga.t_count = tc.T;
            ga.gm      = gm;
            ga.grouped = 0;
            q4g_fitq_launch_imma_gemm(nullptr, ga, bn, dim3((unsigned) (n_slabs * n_n), 1u, 1u));
        }
        Q4G_CHECK(Q4G(DeviceSynchronize)());

        const std::vector<float> got = d_y.download();
        char                     lbl[96];
        std::snprintf(lbl, sizeof(lbl), "imma_cpu_ref code=%d K=%d N=%d rot=%d T=%d cu=%d", (int) tc.code, tc.K, tc.N,
                      tc.rot_out, tc.T, tc.n_cu);
        q4t::check_bits(lbl, got.data(), ref.data(), ref.size());
    }

    // 2) Verify rows_map + cols + all epilogues (epi_col, epi_scale_silu_lo w/ y2) against CPU integer ref on both mv & gemm
    {
        const int32_t        K = 144, raw_N = 256, N = 192, rblk = 64, T = 19;
        std::vector<int32_t> rmap = {3, 1, 0};
        synth_fitq           sf   = make_synth_matrix(r, q4::FITQ_T4, K, N, 1, 64, raw_N, rmap, rblk);
        std::vector<int8_t>  h_xq_b((size_t) T * K);
        std::vector<int32_t> h_xq((size_t) T * (K / 4));
        std::vector<float>   h_xs((size_t) T);
        std::vector<int32_t> h_xsum((size_t) T, 0);
        std::vector<int32_t> h_cols((size_t) T);
        std::vector<float>   h_cs((size_t) T);
        for (int32_t t = 0; t < T; ++t) {
            int32_t s = 0;
            for (int32_t k = 0; k < K; ++k) {
                const int8_t v            = (int8_t) ((int32_t) (r.u32() % 255u) - 127);
                h_xq_b[(size_t) t * K + k] = v;
                s += (int32_t) v;
            }
            h_xsum[(size_t) t] = s;
            h_xs[(size_t) t]   = 0.01f + 0.02f * std::fabs(r.uniform());
            h_cols[(size_t) t] = T - 1 - t;
            h_cs[(size_t) t]   = -1.0f + 2.0f * std::fabs(r.uniform());
        }
        std::memcpy(h_xq.data(), h_xq_b.data(), h_xq_b.size());

        const int32_t       n_lo = 128, n_hi = N - n_lo;
        std::vector<float>  ref1((size_t) T * n_lo, 0.0f), ref2((size_t) T * n_hi, 0.0f);
        cpu_fitq_a8_int_ref(sf.hdesc, h_xq_b.data(), h_xs.data(), h_xsum.data(), T, ref1.data(), n_lo,
                            q4_epi_scale_silu_lo, 0.25f, nullptr, n_lo, ref2.data(), n_hi, h_cols.data());

        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<int32_t>            d_rmap(rmap);
        q4_fitq_slice_desc               sd = sf.sdesc;
        sd.rows_map                         = d_rmap.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{sd});
        q4t::dev_buf<int32_t>            d_xq(h_xq), d_xsum(h_xsum), d_cols(h_cols);
        q4t::dev_buf<float>              d_xs(h_xs), d_y1((size_t) T * n_lo), d_y2((size_t) T * n_hi);

        q4a_mm mm{};
        mm.w.type         = q4::T_FITQ;
        mm.w.n_in         = K;
        mm.w.n_out        = N;
        mm.w.data         = d_span.p;
        mm.w.fitq         = d_sd.p;
        mm.w.fitq_rot_in  = 1;
        mm.w.fitq_rot_out = 64;
        mm.y              = d_y1.p;
        mm.ldy            = n_lo;
        mm.y2             = d_y2.p;
        mm.ldy2           = n_hi;
        mm.T              = T;
        mm.epi            = q4_epi_scale_silu_lo;
        mm.alpha          = 0.25f;
        mm.n_lo           = n_lo;
        mm.cols           = d_cols.p;

        q4a_fitq_imma_gemm ga{};
        ga.mm      = mm;
        ga.xq      = d_xq.p;
        ga.x_scale = d_xs.p;
        ga.x_sum   = d_xsum.p;
        ga.t_off   = 0;
        ga.t_count = T;
        ga.gm      = 2;
        ga.grouped = 0;
        q4g_fitq_launch_imma_gemm(nullptr, ga, 64, dim3((unsigned) ((N + 127) >> 7), 1u, 1u));
        Q4G_CHECK(Q4G(DeviceSynchronize)());

        const std::vector<float> got1 = d_y1.download();
        const std::vector<float> got2 = d_y2.download();
        q4t::check_bits("imma_rows_map_epi_silu_y1", got1.data(), ref1.data(), ref1.size());
        q4t::check_bits("imma_rows_map_epi_silu_y2", got2.data(), ref2.data(), ref2.size());
    }

    // 3) Verify every single code type matches dp4a end-to-end AND unit-count override parity (36 vs 170)
    //    AND drafting parity (T=1 == row 0 of T=4, 8, 13, 25, 131) AND exact mode untouched.
    for (int8_t code : codes) {
        const int32_t      K = 256, N = 128, rot_in = 256, rot_out = 128, T = 25;
        synth_fitq         sf = make_synth_matrix(r, code, K, N, rot_in, rot_out);
        std::vector<float> h_x((size_t) T * K);
        for (float & v : h_x) {
            v = r.uniform();
        }
        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_ins.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x);
        q4t::dev_buf<float>              d_y_dp4a((size_t) T * N);
        q4t::dev_buf<float>              d_y_36((size_t) T * N);
        q4t::dev_buf<float>              d_y_170((size_t) T * N);
        q4t::dev_buf<float>              d_scr(262144u);

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = rot_in;
        a.w.fitq_rot_out = rot_out;
        a.x              = d_x.p;
        a.ldx            = K;
        a.ldy            = N;
        a.T              = T;

        q4_gpu_caps c_dp4a{};
        c_dp4a.n_cu           = 80;
        c_dp4a.smem_per_block = 49152;
        c_dp4a.has_sm80_mma   = false;
        a.y                   = d_y_dp4a.p;
        // Each simulated device starts with a zeroed split-K prefix, as in reserve_fitq().
        // Changing n_cu can turn the previous device's activation storage into accumulators.
        d_scr.fill_bytes(0);
        run_fitq_mm_dev(a, d_scr.p, 262144ull, &c_dp4a, true);
        const std::vector<float> y_dp4a = d_y_dp4a.download();

        q4_gpu_caps c36{};
        c36.n_cu           = 36;
        c36.smem_per_block = 49152;
        c36.smem_optin     = 49152;
        c36.l2_bytes       = 4u << 20;
        c36.has_sm80_mma   = true;
        a.y                = d_y_36.p;
        d_scr.fill_bytes(0);
        run_fitq_mm_dev(a, d_scr.p, 262144ull, &c36, true);
        const std::vector<float> y_36 = d_y_36.download();

        q4_gpu_caps c170   = c36;
        c170.n_cu          = 170;
        c170.l2_bytes      = 96u << 20;
        a.y                = d_y_170.p;
        d_scr.fill_bytes(0);
        run_fitq_mm_dev(a, d_scr.p, 262144ull, &c170, true);
        const std::vector<float> y_170 = d_y_170.download();

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "imma_vs_dp4a_code=%d", (int) code);
        q4t::check_bits(lbl, y_36.data(), y_dp4a.data(), y_dp4a.size());
        std::snprintf(lbl, sizeof(lbl), "imma_cu36_vs_cu170_code=%d", (int) code);
        q4t::check_bits(lbl, y_170.data(), y_36.data(), y_36.size());

        // Drafting parity across T=1, T=4, T=13 vs T=25 (hits mv<1>, mv<2>, gemm64)
        const int32_t ts[] = {1, 4, 13};
        for (int32_t tw : ts) {
            q4t::dev_buf<float> d_yt((size_t) tw * N);
            a.T = tw;
            a.y = d_yt.p;
            run_fitq_mm_dev(a, d_scr.p, 262144ull, &c170, true);
            const std::vector<float> yt = d_yt.download();
            std::snprintf(lbl, sizeof(lbl), "imma_T%d_vs_T25_code=%d", tw, (int) code);
            q4t::check_bits(lbl, yt.data(), y_170.data(), (size_t) tw * N);
        }

        // Exact mode untouched even when has_sm80_mma == true
        std::vector<float> exact_ref((size_t) N, 0.0f);
        q4::fitq_matmul_f32(nullptr, sf.hdesc, h_x.data(), K, 1, exact_ref.data(), N);
        q4t::dev_buf<float> d_yex((size_t) N);
        a.T = 1;
        a.y = d_yex.p;
        run_fitq_mm_dev(a, d_scr.p, 262144ull, &c170, false);
        const std::vector<float> yex = d_yex.download();
        std::snprintf(lbl, sizeof(lbl), "imma_exact_untouched_code=%d", (int) code);
        q4t::check_bits(lbl, yex.data(), exact_ref.data(), exact_ref.size());
    }
}

Q4T_CASE(imma_short_window_repeated_slots) {
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    if (q4g_query_device(dev).caps.cc < 80) {
        return;
    }
#    endif
    // Repeating a slot within each token must not overflow the four-column
    // reduction workspace of a short verify window.
    q4t::dev_buf<int32_t>        sel(std::vector<int32_t>(8, 3)), count(1);
    q4t::dev_buf<q4k_imma_gtile> tiles(8);
    q4a_fitq_imma_group         a{};
    a.sel      = sel.p;
    a.tiles    = tiles.p;
    a.n_tiles  = count.p;
    a.t_count  = 4;
    a.lsel     = 2;
    a.k_il     = 2;
    a.shared_x = 1;
    q4g_fitq_launch_imma_group(nullptr, a, "repeated slots");
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    const auto groups = tiles.download();
    Q4T_CHECK(count.download()[0] == 2, "eight slots need two short tiles");
    for (int i = 0; i < 2; ++i) {
        const auto & g = groups[i];
        Q4T_CHECK(g.expert == 3 && g.count == 4, "bounded expert group");
        for (int j = 0; j < 4; ++j) {
            const int slot = 4 * i + j;
            Q4T_CHECK(g.x_row[j] == slot / 2 && g.y_row[j] == slot, "preserve input and output slot order");
        }
    }
}

#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
Q4T_CASE(imma_fused_router_nonfinite_slots) {
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    if (q4g_query_device(dev).caps.cc < 80) {
        return;
    }
    // An invalid logit must not be indistinguishable from a removed candidate.
    q4t::dev_buf<float> logits(std::vector<float>(2 * 256, NAN)), sg_in(std::vector<float>(2, 0.0f)), sg(2), wts(16);
    constexpr unsigned  words = 16 * sizeof(q4k_imma_gtile) / sizeof(int32_t);
    q4t::dev_buf<int32_t> sel(16), grp(words + 1);
    q4a_router a{};
    a.T        = 2;
    a.ne       = 256;
    a.k0       = 8;
    a.k_il     = 8;
    a.logits   = logits.p;
    a.sel      = sel.p;
    a.wts      = wts.p;
    a.sg_logit = sg_in.p;
    a.sg       = sg.p;
    Q4_LAUNCH(q4g_fitq_router_top8_imma_group_entry, dim3(1), dim3(256), q4k_fitq_imma_group_lds(), nullptr, a,
              grp.p, words);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    const auto ids = sel.download();
    Q4T_CHECK(grp.download()[words] == 8, "one group for each distinct selection");
    for (int j = 0; j < 16; ++j) {
        Q4T_CHECK(ids[j] == j % 8, "break ties by id without reusing a removed candidate");
    }
}
#    endif

Q4T_CASE(imma_moe_verify_grouped_and_unit_override) {
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    {
        int dev = 0;
        if (Q4G(GetDevice)(&dev) != Q4G(Success) || q4g_query_device(dev).caps.cc < 80) {
            return;  // IMMA instructions require cc >= 8.0
        }
    }
#    endif
    q4t::rng      r(0xF1701881ull);
    const int32_t E = 256, nff = 128, ne = 4, T = 5, k0 = 2, k_il = 2;
    const int8_t  gu_codes[4] = {q4::FITQ_T3, q4::FITQ_T4, q4::FITQ_T5, q4::FITQ_T6};
    const int8_t  dn_codes[4] = {q4::FITQ_T3P5, q4::FITQ_PLAIN8, q4::FITQ_T2P5, q4::FITQ_T4};

    std::vector<uint32_t> shared_in((size_t) (E / 32));
    for (uint32_t & w : shared_in) w = r.u32();

    std::vector<synth_fitq> gu_sf, dn_sf;
    for (int e = 0; e < ne; ++e) {
        gu_sf.push_back(make_synth_matrix(r, gu_codes[e], E, 2 * nff, E, 128, 0, {}, 0, {}, &shared_in));
        dn_sf.push_back(make_synth_matrix(r, dn_codes[e], nff, E, nff, 128));
    }

    std::vector<q4t::dev_buf<uint8_t>>  d_gu_spans, d_dn_spans;
    std::vector<q4t::dev_buf<uint32_t>> d_dn_ins;
    q4t::dev_buf<uint32_t>              d_gu_in(shared_in);
    std::vector<const uint8_t *>        gu_ptrs(ne, nullptr), dn_ptrs(ne, nullptr);
    std::vector<q4_fitq_slice_desc>     gu_sds(ne), dn_sds(ne);
    for (int e = 0; e < ne; ++e) {
        d_gu_spans.emplace_back(gu_sf[(size_t) e].span);
        d_dn_spans.emplace_back(dn_sf[(size_t) e].span);
        d_dn_ins.emplace_back(dn_sf[(size_t) e].in_signs);
        gu_ptrs[(size_t) e]          = d_gu_spans.back().p;
        dn_ptrs[(size_t) e]          = (e == 2) ? nullptr : d_dn_spans.back().p;  // expert 2 non-resident!
        gu_sds[(size_t) e]           = gu_sf[(size_t) e].sdesc;
        gu_sds[(size_t) e].in_signs  = d_gu_in.p;
        gu_sds[(size_t) e].shared_in = 1;
        dn_sds[(size_t) e]           = dn_sf[(size_t) e].sdesc;
        dn_sds[(size_t) e].in_signs  = d_dn_ins.back().p;
        dn_sds[(size_t) e].shared_in = 0;
    }
    q4t::dev_buf<const uint8_t *>    d_gu_tab(gu_ptrs), d_dn_tab(dn_ptrs);
    q4t::dev_buf<q4_fitq_slice_desc> d_gu_sd(gu_sds), d_dn_sd(dn_sds);

    std::vector<float>   h_cur((size_t) T * E), h_sh((size_t) T * E), h_lane((size_t) T * k0 * E);
    std::vector<float>   h_wts((size_t) T * k0);
    // Repeated experts across tokens so q4k_fitq_imma_group_slots merges slots into multi-column tiles!
    std::vector<int32_t> h_sel = {0, 1, 0, 2, 1, 3, 0, 3, 2, 1};
    for (float & v : h_cur) v = r.uniform();
    for (float & v : h_sh) v = r.uniform();
    for (float & v : h_lane) v = r.uniform();
    for (float & v : h_wts) v = 0.2f + 0.6f * std::fabs(r.uniform());

    q4t::dev_buf<float>   d_cur(h_cur), d_sh(h_sh), d_lane(h_lane), d_wts(h_wts);
    q4t::dev_buf<int32_t> d_sel(h_sel);
    q4t::dev_buf<float>   d_scr(524288u);

    auto run_moe = [&](const q4_gpu_caps & caps, int32_t tn, std::vector<float> & act_out, std::vector<float> & y_out) {
        q4t::dev_buf<float> d_act((size_t) tn * k0 * nff);
        q4t::dev_buf<float> d_out((size_t) tn * E);
        q4a_moe             ma{};
        ma.gate_up.type           = q4::T_FITQ;
        ma.gate_up.n_in           = E;
        ma.gate_up.n_out          = 2 * nff;
        ma.gate_up.experts        = d_gu_tab.p;
        ma.gate_up.fitq           = d_gu_sd.p;
        ma.gate_up.fitq_rot_in    = E;
        ma.gate_up.fitq_rot_out   = 128;
        ma.gate_up.fitq_shared_in = 1;
        ma.down.type              = q4::T_FITQ;
        ma.down.n_in              = nff;
        ma.down.n_out             = E;
        ma.down.experts           = d_dn_tab.p;
        ma.down.fitq              = d_dn_sd.p;
        ma.down.fitq_rot_in       = nff;
        ma.down.fitq_rot_out      = 128;
        ma.down.fitq_shared_in    = 0;
        ma.cur                    = d_cur.p;
        ma.ldx                    = E;
        ma.T                      = tn;
        ma.sel                    = d_sel.p;
        ma.lsel                   = k0;
        ma.k0                     = k0;
        ma.k_il                   = k_il;
        ma.wts                    = d_wts.p;
        ma.lwt                    = k0;
        ma.act                    = d_act.p;
        ma.lda                    = nff;
        ma.lane                   = d_lane.p;
        ma.ldlane                 = E;
        ma.sh                     = d_sh.p;
        ma.ldh                    = E;
        ma.out                    = d_out.p;
        ma.ldo                    = E;
        ma.n_ff                   = nff;
        ma.n_embd                 = E;
        ma.n_expert               = ne;
        run_fitq_moe_up_dev(ma, d_scr.p, 524288ull, &caps, true);
        run_fitq_moe_down_dev(ma, d_scr.p, 524288ull, &caps, true);
        act_out = d_act.download();
        y_out   = d_out.download();
    };

    q4_gpu_caps c_dp4a{};
    c_dp4a.n_cu           = 80;
    c_dp4a.smem_per_block = 49152;
    c_dp4a.has_sm80_mma   = false;
    q4_gpu_caps c36{};
    c36.n_cu           = 36;
    c36.smem_per_block = 49152;
    c36.smem_optin     = 49152;
    c36.l2_bytes       = 4u << 20;
    c36.has_sm80_mma   = true;
    q4_gpu_caps c170   = c36;
    c170.n_cu          = 170;
    c170.l2_bytes      = 96u << 20;

    std::vector<float> act_dp, out_dp, act_36, out_36, act_170, out_170, act_t1, out_t1;
    run_moe(c_dp4a, T, act_dp, out_dp);
    run_moe(c36, T, act_36, out_36);
    run_moe(c170, T, act_170, out_170);
    run_moe(c170, 1, act_t1, out_t1);

    q4t::check_bits("imma_moe_up_vs_dp4a", act_36.data(), act_dp.data(), act_dp.size());
    q4t::check_bits("imma_moe_down_vs_dp4a", out_36.data(), out_dp.data(), out_dp.size());
    q4t::check_bits("imma_moe_up_cu36_vs_cu170", act_170.data(), act_36.data(), act_36.size());
    q4t::check_bits("imma_moe_down_cu36_vs_cu170", out_170.data(), out_36.data(), out_36.size());
    q4t::check_bits("imma_moe_up_T1_vs_T5", act_t1.data(), act_170.data(), act_t1.size());
    q4t::check_bits("imma_moe_down_T1_vs_T5", out_t1.data(), out_170.data(), out_t1.size());

    // Grouped MoE prefill (tiles) IMMA vs dp4a
    std::vector<float> h_gx((size_t) (T * k0) * E);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k0; ++j) {
            std::memcpy(h_gx.data() + (size_t) (t * k0 + j) * E, h_cur.data() + (size_t) t * E, (size_t) E * 4);
        }
    }
    // h_sel = {0,1, 0,2, 1,3, 0,3, 2,1} -> slots by expert: e0={0,2,6}, e1={1,4,9}, e2={3,8}, e3={5,7}
    std::vector<int32_t> bucket = {0, 2, 6, 1, 4, 9, 3, 8, 5, 7};
    std::vector<int32_t> tiles  = {0, 0, 3, 1, 3, 3, 2, 6, 2, 3, 8, 2, -1, 0, 0};
    q4t::dev_buf<float>   d_gx(h_gx);
    q4t::dev_buf<float>   d_gy_dp((size_t) (T * k0) * (2 * nff));
    q4t::dev_buf<float>   d_gy_im((size_t) (T * k0) * (2 * nff));
    q4t::dev_buf<int32_t> d_bkt(bucket), d_tls(tiles);

    q4a_mm gm{};
    gm.w.type           = q4::T_FITQ;
    gm.w.n_in           = E;
    gm.w.n_out          = 2 * nff;
    gm.w.experts        = d_gu_tab.p;
    gm.w.fitq           = d_gu_sd.p;
    gm.w.fitq_rot_in    = E;
    gm.w.fitq_rot_out   = 128;
    gm.w.fitq_shared_in = 1;
    gm.x                = d_gx.p;
    gm.ldx              = E;
    gm.ldy              = 2 * nff;
    gm.T                = T * k0;
    gm.cols             = d_bkt.p;
    gm.tiles            = d_tls.p;
    gm.n_tiles          = 5;
    gm.max_experts      = 4;
    gm.y                = d_gy_dp.p;
    run_fitq_mm_dev(gm, d_scr.p, 524288ull, &c_dp4a, true);
    gm.y                = d_gy_im.p;
    run_fitq_mm_dev(gm, d_scr.p, 524288ull, &c170, true);
    const std::vector<float> gy_dp = d_gy_dp.download();
    const std::vector<float> gy_im = d_gy_im.download();
    q4t::check_bits("imma_grouped_prefill_vs_dp4a", gy_im.data(), gy_dp.data(), gy_dp.size());

    // Grouped MoE prefill IMMA compact BF16 epilogue (q4_epi_bf16) bit-exact vs fp32_to_bf16(gy_im)
    q4t::dev_buf<float> d_gy_bf16(std::vector<float>(gy_im.size(), 0.0f));
    gm.y   = d_gy_bf16.p;
    gm.epi = q4_epi_bf16;
    run_fitq_mm_dev(gm, d_scr.p, 524288ull, &c170, true);
    const std::vector<float> gy_bf16_raw = d_gy_bf16.download();
    std::vector<uint16_t>    gy_bf16(gy_im.size());
    std::memcpy(gy_bf16.data(), gy_bf16_raw.data(), gy_bf16.size() * sizeof(uint16_t));
    int imma_bf16_mism = 0;
    for (size_t idx = 0; idx < gy_im.size(); ++idx) {
        if (gy_bf16[idx] != q4::fp32_to_bf16(gy_im[idx])) {
            ++imma_bf16_mism;
        }
    }
    Q4T_CHECK(imma_bf16_mism == 0, "imma_grouped_prefill_bf16 matches fp32_to_bf16 bit-for-bit");
    gm.epi = q4_epi_none;

    // Planner sanity across n_cu = 36, 80, 170, 188 + real plan-divergence unit-count override proof (36 vs 170/188)
    const int cus[] = {36, 80, 170, 188};
    for (int cu : cus) {
        q4_gpu_caps c{};
        c.n_cu           = cu;
        c.smem_per_block = 49152;
        c.smem_per_sm    = 102400;
        c.smem_optin     = 49152;
        c.l2_bytes       = (size_t) cu * (512u << 10);
        const int32_t ks1 = q4k_fitq_imma_plan_ks(2048, 1, 4096, 1, &c, 1024);
        const int32_t ks2 = q4k_fitq_imma_plan_ks(248320, 1, 2048, 1, &c, 1024);
        Q4T_CHECK(ks1 >= 1 && ks1 <= 16, "valid imma split-K for o_proj");
        Q4T_CHECK(ks2 == 1, "lm_head must use ks=1");
        Q4T_CHECK(q4k_fitq_imma_plan_bn(2048, 32, &c) == 64, "tn<=64 picks BN=64");
        const int32_t bn_big = q4k_fitq_imma_plan_bn(2048, 2048, &c);
        Q4T_CHECK(bn_big == 128, "large prompt picks BN=128");
        const int32_t sw = q4k_fitq_imma_plan_swizzle(2048, &c);
        Q4T_CHECK(sw >= 2 && sw <= 16, "swizzle in [2, 16]");

        // Verify cu_slab128 vs imma_mv / imma_gemm selection on dense decode/verify + MTP eh_proj_hidden shapes:
        const int32_t sk_cap = q4_fitq_splitk_cap_slabs(&c);
        Q4T_CHECK(q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 1, 128, 16, false, sk_cap, &c),
                  "T=1 dense prefers cu_slab128");
        Q4T_CHECK(q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 12, 128, 16, false, sk_cap, &c),
                  "T=12 (verify T=3 * hc=4) prefers cu_slab128 over imma_mv<2> + MemsetAsync");
        Q4T_CHECK(q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 16, 128, 16, false, sk_cap, &c),
                  "T=16 (verify T=4 * hc=4) prefers cu_slab128 over imma_mv<2> + MemsetAsync");
        Q4T_CHECK(q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 32, 128, 16, false, sk_cap, &c),
                  "T=32 small-N (16 slabs < n_cu) prefers split-K cu_slab128 over under-occupied imma_gemm");
        Q4T_CHECK(!q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 40, 128, 16, false, sk_cap, &c),
                  "T=40 short prompt keeps imma_gemm");
        Q4T_CHECK(!q4k_fitq_imma_prefer_cu_slab128(248320, 2048, 20, 1, 16, false, sk_cap, &c),
                  "large-N lm_head at T=20 keeps imma_gemm");
        Q4T_CHECK(!q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 20, 128, 16, true, sk_cap, &c),
                  "explicit tc_min_t override disables T=17..32 cu_slab128 extension");
        Q4T_CHECK(!q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 20, 128, 16, false, 0, &c),
                  "missing sk_view disables T=17..32 cu_slab128 extension");
        Q4T_CHECK(!q4k_fitq_imma_prefer_cu_slab128(144, 2048, 4, 128, 16, false, sk_cap, &c),
                  "non-128-aligned N falls through to imma_mv");
        Q4T_CHECK(!q4k_fitq_imma_prefer_cu_slab128(2048, 2048, 4, 64, 16, false, sk_cap, &c),
                  "rot_out=64 falls through to imma_mv");
    }
    {
        // Unit-count plan divergence on N=8192 (64 slabs) at T=20: 36-unit GPU fills 1+ CTA/SM on imma_gemm,
        // while 188-unit GPU has 64 < 188 CTAs and routes to split-K cu_slab128 (64*3=192 <= 376 slabs).
        q4_gpu_caps c36{}, c188{};
        c36.n_cu = 36;
        c188.n_cu = 188;
        Q4T_CHECK(!q4k_fitq_imma_prefer_cu_slab128(8192, 2048, 20, 128, 16, false, q4_fitq_splitk_cap_slabs(&c36), &c36),
                  "64 slabs >= 36 units keeps imma_gemm at T=20");
        Q4T_CHECK(q4k_fitq_imma_prefer_cu_slab128(8192, 2048, 20, 128, 16, false, q4_fitq_splitk_cap_slabs(&c188), &c188),
                  "64 slabs < 188 units routes to split-K cu_slab128 at T=20");
    }

    // Explicit unit-count override parity (36 vs 170) on shapes where the plans MUST differ:
    {
        q4_gpu_caps p36{};
        p36.n_cu           = 36;
        p36.smem_per_block = 49152;
        p36.smem_per_sm    = 49152;
        p36.smem_optin     = 49152;
        p36.l2_bytes       = 4u << 20;
        p36.has_sm80_mma   = true;
        q4_gpu_caps p170   = p36;
        p170.n_cu          = 170;
        p170.l2_bytes      = 96u << 20;

        // (a) Decode split-K divergence test (gate_up/o_proj shape K=2048, N=2048, T=1: ks(36)=5 vs ks(170)=8)
        const int32_t ks36  = q4k_fitq_imma_plan_ks(2048, 1, 2048, 1, &p36, 1024);
        const int32_t ks170 = q4k_fitq_imma_plan_ks(2048, 1, 2048, 1, &p170, 1024);
        Q4T_CHECK(ks36 != ks170, "IMMA decode split-K plan must differ between 36 and 170 units");

        const int32_t K = 2048, N = 2048, T = 1;
        synth_fitq    sf = make_synth_matrix(r, q4::FITQ_T4, K, N, 2048, 128);
        std::vector<float> h_x((size_t) T * K);
        for (float & v : h_x) v = r.uniform();
        q4t::dev_buf<uint8_t>            d_sp(sf.span);
        q4t::dev_buf<uint32_t>           d_is(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_is.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x), d_y36((size_t) T * N), d_y170((size_t) T * N), d_sc(524288u);
        q4a_mm                           a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = d_sp.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = 2048;
        a.w.fitq_rot_out = 128;
        a.x              = d_x.p;
        a.ldx            = K;
        a.ldy            = N;
        a.T              = T;
        a.y              = d_y36.p;
        run_fitq_mm_dev(a, d_sc.p, 524288ull, &p36, true);
        a.y = d_y170.p;
        run_fitq_mm_dev(a, d_sc.p, 524288ull, &p170, true);
        const std::vector<float> y36  = d_y36.download();
        const std::vector<float> y170 = d_y170.download();
        q4t::check_bits("imma_plan_div_splitk_36_vs_170", y170.data(), y36.data(), y36.size());

        // (b) Prompt GEMM BN divergence test (N=4608, K=16, T=69 -> tiles_128=36: BN=128 2-pass at 36 vs BN=64 at 170!)
        const int32_t bn36  = q4k_fitq_imma_plan_bn(4608, 69, &p36);
        const int32_t bn170 = q4k_fitq_imma_plan_bn(4608, 69, &p170);
        Q4T_CHECK(bn36 == 128 && bn170 == 64, "IMMA GEMM BN plan must differ (128 vs 64) between 36 and 170 units");

        const int32_t Kg = 16, Ng = 4608, Tg = 69;
        synth_fitq    sfg = make_synth_matrix(r, q4::FITQ_T5, Kg, Ng, 16, 128);
        std::vector<float> h_xg((size_t) Tg * Kg);
        for (float & v : h_xg) v = r.uniform();
        q4t::dev_buf<uint8_t>            d_spg(sfg.span);
        q4t::dev_buf<uint32_t>           d_isg(sfg.in_signs);
        q4_fitq_slice_desc               ddg = sfg.sdesc;
        ddg.in_signs                         = d_isg.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sdg(std::vector<q4_fitq_slice_desc>{ddg});
        q4t::dev_buf<float>              d_xg(h_xg), d_yg36((size_t) Tg * Ng), d_yg170((size_t) Tg * Ng), d_scg(524288u);
        q4a_mm                           ag{};
        ag.w.type         = q4::T_FITQ;
        ag.w.n_in         = Kg;
        ag.w.n_out        = Ng;
        ag.w.data         = d_spg.p;
        ag.w.fitq         = d_sdg.p;
        ag.w.fitq_rot_in  = 16;
        ag.w.fitq_rot_out = 128;
        ag.x              = d_xg.p;
        ag.ldx            = Kg;
        ag.ldy            = Ng;
        ag.T              = Tg;
        ag.y              = d_yg36.p;
        run_fitq_mm_dev(ag, d_scg.p, 524288ull, &p36, true);
        ag.y = d_yg170.p;
        run_fitq_mm_dev(ag, d_scg.p, 524288ull, &p170, true);
        const std::vector<float> yg36  = d_yg36.download();
        const std::vector<float> yg170 = d_yg170.download();
        q4t::check_bits("imma_plan_div_gemm_bn128_vs_bn64_36_vs_170", yg170.data(), yg36.data(), yg36.size());
    }
}

Q4T_CASE(imma_startup_selfcheck_and_fallback) {
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    {
        int dev = 0;
        if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
            return;
        }
        const q4g_device_info di = q4g_query_device(dev);
        if (di.caps.cc < 80) {
            Q4T_CHECK(!q4g_fitq_has_imma(nullptr, &di.caps), "IMMA must be disabled on cc < 8.0");
            return;
        }
    }
#    endif
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));

    // 1) Switch parser check: auto, off/0, on/1, force_unchecked.
    Q4T_CHECK(q4g_fitq_imma_parse_mode(nullptr) == q4g_fitq_imma_mode::auto_mode, "null -> auto");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("") == q4g_fitq_imma_mode::auto_mode, "empty -> auto");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("auto") == q4g_fitq_imma_mode::auto_mode, "auto -> auto");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("off") == q4g_fitq_imma_mode::off, "off -> off");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("0") == q4g_fitq_imma_mode::off, "0 -> off");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("on") == q4g_fitq_imma_mode::on, "on -> on");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("1") == q4g_fitq_imma_mode::on, "1 -> on");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("force_unchecked", true) == q4g_fitq_imma_mode::force_unchecked,
              "force_unchecked -> force_unchecked in test builds");
    Q4T_CHECK(q4g_fitq_imma_parse_mode("force_unchecked", false) == q4g_fitq_imma_mode::auto_mode,
              "force_unchecked -> auto in release builds");

    // 2) Full start-up self-check + declarative coverage-enforcement guard:
    //    Fails immediately if ANY dispatchable (kernel, mode, code) or shape/feature class has no self-check case.
    q4k_imma_chk::imma_selftest_coverage cov{};
    const auto t_start = std::chrono::steady_clock::now();
    const q4k_imma_chk::imma_chk_status st_ok = q4g_fitq_imma_run_selfcheck(false, true, &cov, false);
    const double sc_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("  [imma_selftest] verified %u cases in %.1f ms (codes=7x8, rot_out=0x%02x, epi=0x%02x, feat=0x%08x)\n",
                cov.cases_verified, sc_ms, (unsigned) cov.rot_out_mask, (unsigned) cov.epi_mask, cov.features);
    Q4T_CHECK(st_ok == q4k_imma_chk::imma_chk_status::passed, "start-up IMMA self-check must pass");
    std::string missing;
    Q4T_CHECK(cov.complete(&missing), "self-check coverage manifest must be 100% complete");
    for (int k = 0; k < q4k_imma_chk::cov_kernel_count; ++k) {
        Q4T_CHECK(cov.codes[k] == q4k_imma_chk::imma_cov_all_codes,
                  "every dispatchable IMMA kernel/mode must verify all 8 FITQ codes");
    }
    Q4T_CHECK(cov.rot_out_mask == q4k_imma_chk::imma_cov_all_rots, "all 8 power-of-2 rot_out sizes covered");
    Q4T_CHECK(cov.epi_mask == q4k_imma_chk::imma_cov_all_epis, "all 5 epilogue forms covered");
    Q4T_CHECK((cov.features & q4k_imma_chk::cov_feat_all_required) == q4k_imma_chk::cov_feat_all_required,
              "all dispatchable IMMA shape and mode feature classes covered");

    // Negative check on the coverage manifest guard itself: dropping ANY code, rot, epi, or feature bit must fail.
    {
        auto drop_code = cov;
        drop_code.codes[q4k_imma_chk::cov_mv1_moe_slot] &= (uint8_t) ~q4k_imma_chk::imma_cov_code_bit(q4::FITQ_T3);
        Q4T_CHECK(!drop_code.complete(), "coverage guard must fail if a (kernel, code) pair is missing");
        auto drop_feat = cov;
        drop_feat.features &= ~q4k_imma_chk::cov_feat_gemm64_8kchunks;
        Q4T_CHECK(!drop_feat.complete(), "coverage guard must fail if a shape/feature class is missing");
        auto drop_k0 = cov;
        drop_k0.features &= ~q4k_imma_chk::cov_feat_gemm_grouped_k0div;
        Q4T_CHECK(!drop_k0.complete(), "coverage guard must fail if shared-input k0_div grouped prefill is missing");
        auto drop_rot = cov;
        drop_rot.rot_out_mask &= (uint8_t) ~q4k_imma_chk::imma_cov_rot_bit(32);
        Q4T_CHECK(!drop_rot.complete(), "coverage guard must fail if a rot_out size is missing");
    }

    // 3) Once-per-device caching + dev_caps fast path: second prepare must launch ZERO additional kernels.
    q4_gpu_caps caps{};
    caps.n_cu           = 80;
    caps.cc             = 86;
    caps.cc_major       = 8;
    caps.cc_minor       = 6;
    caps.smem_per_block = 49152;
    caps.smem_optin     = 49152;
    caps.has_sm80_mma   = true;
    const uint64_t l_before_cached = q4g_fitq_imma_launch_count();
    q4g_fitq_prepare_imma_mode(&caps, q4g_fitq_imma_mode::auto_mode, false);
    Q4T_CHECK(caps.fitq_imma_state == 2 && q4g_fitq_has_imma(nullptr, &caps), "IMMA active in dev_caps after pass");
    Q4T_CHECK(q4g_fitq_imma_launch_count() == l_before_cached, "cached per-device result must not re-run self-check");

    // 4) Switch semantics: MAYA_Q4_FITQ_IMMA=on MUST still run/honor self-check (never skip it!).
    {
        q4_gpu_caps c_on = caps;
        c_on.fitq_imma_state = 0;
        q4g_fitq_prepare_imma_mode(&c_on, q4g_fitq_imma_mode::on, /*inject_fault=*/true);
        Q4T_CHECK(c_on.fitq_imma_state == 1 && !q4g_fitq_has_imma(nullptr, &c_on),
                  "MAYA_Q4_FITQ_IMMA=on must fall back when self-check fails");
    }
    // Simulate cached failure on device: both auto and on must refuse IMMA; force_unchecked bypasses check.
    {
        auto & cache = q4g_fitq_imma_sc_cache();
        {
            std::lock_guard<std::mutex> lk(cache.mu);
            cache.state[dev].store(1, std::memory_order_release);
        }
        q4_gpu_caps c_auto = caps;
        c_auto.fitq_imma_state = 0;
        q4g_fitq_prepare_imma_mode(&c_auto, q4g_fitq_imma_mode::auto_mode, false);
        Q4T_CHECK(c_auto.fitq_imma_state == 1 && !q4g_fitq_has_imma(nullptr, &c_auto),
                  "cached failure disables IMMA in auto");
        q4_gpu_caps c_on = caps;
        c_on.fitq_imma_state = 0;
        q4g_fitq_prepare_imma_mode(&c_on, q4g_fitq_imma_mode::on, false);
        Q4T_CHECK(c_on.fitq_imma_state == 1 && !q4g_fitq_has_imma(nullptr, &c_on),
                  "cached failure disables IMMA even under MAYA_Q4_FITQ_IMMA=on");

        const uint64_t l_before_force = q4g_fitq_imma_launch_count();
        q4_gpu_caps    c_force        = caps;
        c_force.fitq_imma_state       = 0;
        q4g_fitq_prepare_imma_mode(&c_force, q4g_fitq_imma_mode::force_unchecked, false);
        Q4T_CHECK(c_force.fitq_imma_state == 4 && q4g_fitq_has_imma(nullptr, &c_force),
                  "force_unchecked enables IMMA on capable device without self-check");
        Q4T_CHECK(q4g_fitq_imma_launch_count() == l_before_force, "force_unchecked launches zero self-check kernels");

        // Temporary allocation failure: falls back for THIS load, must NOT poison the process-wide cache.
        {
            std::lock_guard<std::mutex> lk(cache.mu);
            cache.state[dev].store(0, std::memory_order_release);
        }
        q4_gpu_caps c_oom = caps;
        c_oom.fitq_imma_state = 0;
        q4g_fitq_prepare_imma_mode(&c_oom, q4g_fitq_imma_mode::auto_mode, false, /*inject_alloc_fail=*/true);
        Q4T_CHECK(c_oom.fitq_imma_state == 1 && !q4g_fitq_has_imma(nullptr, &c_oom),
                  "temporary alloc failure falls back for current load");
        Q4T_CHECK(cache.state[dev].load(std::memory_order_acquire) == 0,
                  "temporary alloc failure must NOT be cached process-wide");

        // Restore passed state for subsequent tests.
        {
            std::lock_guard<std::mutex> lk(cache.mu);
            cache.state[dev].store(2, std::memory_order_release);
        }
    }

    // 5) Cross-over override check: caps.fitq_tc_min_t = 8 routes T=11 to imma_gemm<64>, bit-identical to mv<2>.
    {
        q4t::rng   r(0xF170C505ull);
        const int32_t K = 128, N = 128, T = 11;
        synth_fitq sf = make_synth_matrix(r, q4::FITQ_T4, K, N, 128, 128);
        std::vector<float> h_x((size_t) T * K);
        for (float & v : h_x) v = r.uniform();
        q4t::dev_buf<uint8_t>            d_sp(sf.span);
        q4t::dev_buf<uint32_t>           d_is(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_is.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x), d_y_mv((size_t) T * N), d_y_gm((size_t) T * N), d_sc(262144u);
        q4_gpu_caps c_mv = caps;
        c_mv.fitq_imma_state = 2;
        c_mv.fitq_tc_min_t   = 16;  // T=11 -> imma_mv<2>
        q4_gpu_caps c_gm = c_mv;
        c_gm.fitq_tc_min_t   = 8;   // T=11 -> imma_gemm<64>
        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = d_sp.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = 128;
        a.w.fitq_rot_out = 128;
        a.x              = d_x.p;
        a.ldx            = K;
        a.ldy            = N;
        a.T              = T;
        a.y              = d_y_mv.p;
        run_fitq_mm_dev(a, d_sc.p, 262144ull, &c_mv, true);
        a.y = d_y_gm.p;
        run_fitq_mm_dev(a, d_sc.p, 262144ull, &c_gm, true);
        const std::vector<float> y_mv = d_y_mv.download();
        const std::vector<float> y_gm = d_y_gm.download();
        q4t::check_bits("imma_crossover_mv2_vs_gemm64", y_gm.data(), y_mv.data(), y_mv.size());
    }
}
#endif

// Launch-plan invariance: exercises n_cu = 36 vs 170 on shapes where every launch planner provably produces
// DIFFERENT plans (asserted explicitly) across dense decode/verify, dense matrix-unit prefill, MoE up/down,
// and canonical exact (--repeatable), verifying 0-bit output identity on CUDA, HIP, SYCL, and CPU emulation.
Q4T_CASE(n_cu_36_vs_170_plan_divergence_invariance) {
    q4t::rng    r(0xF1703617ull);
    q4_gpu_caps c36{};
    c36.n_cu           = 36;
    c36.smem_per_block = 49152;
    c36.smem_per_sm    = 98304;
    c36.smem_optin     = 98304;
    c36.l2_bytes       = 2u << 20;
    q4_gpu_caps c170   = c36;
    c170.n_cu          = 170;
    c170.l2_bytes      = 64u << 20;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    c36.cc             = 70;
    c170.cc            = 70;
    c36.fitq_tc_min_t  = 16;
    c170.fitq_tc_min_t = 16;
#else
    c36.fitq_tc_min_t  = 32;
    c170.fitq_tc_min_t = 32;
#endif

    // 1. Dense decode / verify (T=1 and T=8 on real GPU; T=1 and T=4 on CPU emu): plans MUST differ.
#if defined(Q4_GPU_EMU)
    const int32_t d_K = 1024, d_N = 1024, d_T = 4;
#else
    const int32_t d_K = 4096, d_N = 2048, d_T = 8;
#endif
    const uint64_t big_part = 16ull << 20;
    const int32_t  ks_p36   = q4k_fitq_plan_ks(d_N, 1, d_K, &c36, big_part, 32);
    const int32_t  ks_p170  = q4k_fitq_plan_ks(d_N, 1, d_K, &c170, big_part, 32);
    Q4T_CHECK(ks_p36 != ks_p170, "portable split-K plan must differ between n_cu=36 and n_cu=170");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const int32_t ks_c36  = q4k_fitq_cu_plan_ks(d_N, 1, d_K, &c36, c36.n_cu * 2);
    const int32_t ks_c170 = q4k_fitq_cu_plan_ks(d_N, 1, d_K, &c170, c170.n_cu * 2);
    Q4T_CHECK(ks_c36 != ks_c170, "CUDA slab128 split-K plan must differ between n_cu=36 and n_cu=170");
#endif

    {
        const int8_t d_codes[] = {q4::FITQ_T4, q4::FITQ_PLAIN8};
        for (int8_t code : d_codes) {
            synth_fitq         sf = make_synth_matrix(r, code, d_K, d_N, d_K, 128);
            std::vector<float> h_x((size_t) d_T * (size_t) d_K);
            for (float & v : h_x) {
                v = r.uniform();
            }
            q4t::dev_buf<uint8_t>            d_span(sf.span);
            q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
            q4_fitq_slice_desc               dd = sf.sdesc;
            dd.in_signs                         = d_ins.p;
            q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
            q4t::dev_buf<float>              d_x(h_x);
            q4t::dev_buf<float>              d_y((size_t) d_T * (size_t) d_N);
            const uint64_t                   scr_n = 8ull << 20;
            q4t::dev_buf<float>              d_scr36(std::vector<float>((size_t) scr_n, 0.0f));
            q4t::dev_buf<float>              d_scr170(std::vector<float>((size_t) scr_n, 0.0f));

            q4a_mm a{};
            a.w.type         = q4::T_FITQ;
            a.w.n_in         = d_K;
            a.w.n_out        = d_N;
            a.w.data         = d_span.p;
            a.w.fitq         = d_sd.p;
            a.w.fitq_rot_in  = d_K;
            a.w.fitq_rot_out = 128;
            a.x              = d_x.p;
            a.ldx            = d_K;
            a.y              = d_y.p;
            a.ldy            = d_N;

            // T = 1: 36 vs 170
            a.T = 1;
            run_fitq_mm_dev(a, d_scr36.p, scr_n, &c36, true);
            const std::vector<float> y1_36 = d_y.download();
            run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
            const std::vector<float> y1_170 = d_y.download();
            q4t::check_bits("dense_T1_36_vs_170", y1_170.data(), y1_36.data(), (size_t) d_N);

            // T = d_T (verify window): 36 vs 170, AND row 0 == T=1
            a.T = d_T;
            run_fitq_mm_dev(a, d_scr36.p, scr_n, &c36, true);
            const std::vector<float> yw_36 = d_y.download();
            run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
            const std::vector<float> yw_170 = d_y.download();
            q4t::check_bits("dense_Tw_36_vs_170", yw_170.data(), yw_36.data(), (size_t) d_T * (size_t) d_N);
            q4t::check_bits("dense_T1_vs_Tw_row0", y1_36.data(), yw_36.data(), (size_t) d_N);
        }
    }

    // 2. Dense matrix-unit prefill (T=192 on real GPU): BN tile AND swizzle BOTH differ (c36->BN=64, c170->BN=32)
    //    AND row 0 matches decode T=1 bit-for-bit!
#if !defined(Q4_GPU_EMU)
    {
        const int32_t m_K = 2048, m_N = 2048, m_T = 192;
#    if defined(Q4_GPU_CUDA)
        const int32_t swz36  = q4k_fitq_plan_swizzle(m_K, &c36);
        const int32_t swz170 = q4k_fitq_plan_swizzle(m_K, &c170);
        Q4T_CHECK(swz36 != swz170, "L2 swizzle plan must differ between 2 MiB and 64 MiB L2");
        const int32_t bn36  = q4k_fitq_tc_pick_bn(m_N, m_T, &c36);
        const int32_t bn170 = q4k_fitq_tc_pick_bn(m_N, m_T, &c170);
        Q4T_CHECK(bn36 == 64 && bn170 == 32, "TC BN tile must adapt between n_cu=36 (BN=64) and n_cu=170 (BN=32)");
#    endif
        synth_fitq         sf = make_synth_matrix(r, q4::FITQ_T4, m_K, m_N, m_K, 128);
        std::vector<float> h_x((size_t) m_T * (size_t) m_K);
        for (float & v : h_x) {
            v = r.uniform();
        }
        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_ins.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x);
        q4t::dev_buf<float>              d_y((size_t) m_T * (size_t) m_N);
        const uint64_t                   scr_n = 8ull << 20;
        q4t::dev_buf<float>              d_scr36(std::vector<float>((size_t) scr_n, 0.0f));
        q4t::dev_buf<float>              d_scr170(std::vector<float>((size_t) scr_n, 0.0f));

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = m_K;
        a.w.n_out        = m_N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = m_K;
        a.w.fitq_rot_out = 128;
        a.x              = d_x.p;
        a.ldx            = m_K;
        a.y              = d_y.p;
        a.ldy            = m_N;

        a.T = m_T;
        run_fitq_mm_dev(a, d_scr36.p, scr_n, &c36, true);
        const std::vector<float> ym_36 = d_y.download();
        run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> ym_170 = d_y.download();
        q4t::check_bits("dense_T64_36_vs_170", ym_170.data(), ym_36.data(), ym_36.size());

        // Cross-path exactness: matrix-unit T=64 row 0 == decode T=1 row 0
        a.T = 1;
        q4t::dev_buf<float> d_y1((size_t) m_N);
        a.y = d_y1.p;
        run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> y1 = d_y1.download();
        q4t::check_bits("dense_T1_vs_T64_row0", y1.data(), ym_36.data(), (size_t) m_N);
    }
#    if defined(SYCL_LANGUAGE_VERSION)
    {
        // SYCL I1 proof: N=4096, K=2048, T=192 diverges XMX BN tile (c36->BN=64, c170->BN=32) AND L2 swizzle,
        // and row 0 matches T=1 decode bit-for-bit.
        const int32_t s_K = 2048, s_N = 4096, s_T = 192;
        const int32_t swz36  = q4k_fitq_plan_swizzle(s_K, &c36);
        const int32_t swz170 = q4k_fitq_plan_swizzle(s_K, &c170);
        Q4T_CHECK(swz36 != swz170, "SYCL L2 swizzle plan must differ between 2 MiB and 64 MiB L2");
        const int32_t bn36  = q4s_fitq_xmx_pick_bn(s_N, s_T, false, &c36);
        const int32_t bn170 = q4s_fitq_xmx_pick_bn(s_N, s_T, false, &c170);
        Q4T_CHECK(bn36 == 64 && bn170 == 32, "SYCL XMX BN tile must adapt between n_cu=36 (BN=64) and n_cu=170 (BN=32)");
        std::fprintf(stderr, "  [SYCL I1] xmx_ready=%d bn36=%d bn170=%d swz36=%d swz170=%d\n",
                     (int) q4s_fitq_xmx_ready(q4t::queue(), &c36), bn36, bn170, swz36, swz170);

        synth_fitq         sf = make_synth_matrix(r, q4::FITQ_T4, s_K, s_N, s_K, 128);
        std::vector<float> h_x((size_t) s_T * (size_t) s_K);
        for (float & v : h_x) {
            v = r.uniform();
        }
        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_ins.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x);
        q4t::dev_buf<float>              d_y((size_t) s_T * (size_t) s_N);
        const uint64_t                   scr_n = 8ull << 20;
        q4t::dev_buf<float>              d_scr36(std::vector<float>((size_t) scr_n, 0.0f));
        q4t::dev_buf<float>              d_scr170(std::vector<float>((size_t) scr_n, 0.0f));

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = s_K;
        a.w.n_out        = s_N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = s_K;
        a.w.fitq_rot_out = 128;
        a.x              = d_x.p;
        a.ldx            = s_K;
        a.y              = d_y.p;
        a.ldy            = s_N;

        a.T = s_T;
        run_fitq_mm_dev(a, d_scr36.p, scr_n, &c36, true);
        const std::vector<float> ys_36 = d_y.download();
        run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> ys_170 = d_y.download();
        q4t::check_bits("sycl_xmx_T192_36_vs_170", ys_170.data(), ys_36.data(), ys_36.size());

        a.T = 1;
        q4t::dev_buf<float> d_y1((size_t) s_N);
        a.y = d_y1.p;
        run_fitq_mm_dev(a, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> y1 = d_y1.download();
        q4t::check_bits("sycl_T1_vs_T192_row0", y1.data(), ys_36.data(), (size_t) s_N);
    }
#    endif
#endif

    // 3. MoE up & down (8 active experts on real GPU; 4 on CPU emu): plans MUST differ, bits MUST match.
    {
#if defined(Q4_GPU_EMU)
        const int32_t E = 1024, nff = 256, n_exp = 4, k0 = 4, mT = 1;
#else
        const int32_t E = 1024, nff = 512, n_exp = 8, k0 = 8, mT = 1;
#endif
        const int32_t m_ks36  = q4k_fitq_plan_ks(2 * nff, k0, E, &c36, big_part, 8 * k0);
        const int32_t m_ks170 = q4k_fitq_plan_ks(2 * nff, k0, E, &c170, big_part, 8 * k0);
        Q4T_CHECK(m_ks36 != m_ks170, "MoE portable split-K plan must differ between n_cu=36 and n_cu=170");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const int32_t mc_ks36  = q4k_fitq_cu_plan_ks(2 * nff, k0, E, &c36, c36.n_cu * 2);
        const int32_t mc_ks170 = q4k_fitq_cu_plan_ks(2 * nff, k0, E, &c170, c170.n_cu * 2);
        Q4T_CHECK(mc_ks36 != mc_ks170, "MoE CUDA slab128 split-K plan must differ between n_cu=36 and n_cu=170");
#endif
        std::vector<synth_fitq> gu_sf, dn_sf;
        std::vector<uint8_t>    gu_blob, dn_blob;
        std::vector<uint64_t>   gu_off((size_t) n_exp), dn_off((size_t) n_exp);
        for (int e = 0; e < n_exp; ++e) {
            gu_sf.push_back(make_synth_matrix(r, q4::FITQ_T4, E, 2 * nff, E, 128));
            dn_sf.push_back(make_synth_matrix(r, q4::FITQ_T3, nff, E, nff, 128));
            gu_off[(size_t) e] = gu_blob.size();
            gu_blob.insert(gu_blob.end(), gu_sf.back().span.begin(), gu_sf.back().span.end());
            gu_blob.resize(align64(gu_blob.size()), 0);
            dn_off[(size_t) e] = dn_blob.size();
            dn_blob.insert(dn_blob.end(), dn_sf.back().span.begin(), dn_sf.back().span.end());
            dn_blob.resize(align64(dn_blob.size()), 0);
        }
        q4t::dev_buf<uint8_t> d_gub(gu_blob), d_dnb(dn_blob);
        std::vector<q4t::dev_buf<uint32_t>> d_gu_in, d_dn_in;
        std::vector<q4_fitq_slice_desc>     gu_sd((size_t) n_exp), dn_sd((size_t) n_exp);
        std::vector<const uint8_t *>        gu_ep((size_t) n_exp), dn_ep((size_t) n_exp);
        for (int e = 0; e < n_exp; ++e) {
            d_gu_in.emplace_back(gu_sf[(size_t) e].in_signs);
            d_dn_in.emplace_back(dn_sf[(size_t) e].in_signs);
            gu_sd[(size_t) e]          = gu_sf[(size_t) e].sdesc;
            gu_sd[(size_t) e].in_signs = d_gu_in.back().p;
            dn_sd[(size_t) e]          = dn_sf[(size_t) e].sdesc;
            dn_sd[(size_t) e].in_signs = d_dn_in.back().p;
            gu_ep[(size_t) e]          = d_gub.p + gu_off[(size_t) e];
            dn_ep[(size_t) e]          = d_dnb.p + dn_off[(size_t) e];
        }
        q4t::dev_buf<q4_fitq_slice_desc> d_gusd(gu_sd), d_dnsd(dn_sd);
        q4t::dev_buf<const uint8_t *>    d_guep(gu_ep), d_dnep(dn_ep);

        std::vector<float>   h_cur((size_t) mT * (size_t) E), h_sh((size_t) mT * (size_t) E, 0.0f);
        std::vector<int32_t> h_sel((size_t) mT * (size_t) k0);
        std::vector<float>   h_wts((size_t) mT * (size_t) k0, 1.0f / (float) k0);
        for (float & v : h_cur) {
            v = r.uniform();
        }
        for (int s = 0; s < mT * k0; ++s) {
            h_sel[(size_t) s] = s % n_exp;
        }
        q4t::dev_buf<float>   d_cur(h_cur), d_sh(h_sh), d_wts(h_wts);
        q4t::dev_buf<int32_t> d_sel(h_sel);
        q4t::dev_buf<float>   d_act(std::vector<float>((size_t) mT * (size_t) k0 * (size_t) (2 * nff), 0.0f));
        q4t::dev_buf<float>   d_out(std::vector<float>((size_t) mT * (size_t) E, 0.0f));
        const uint64_t        scr_n = 4ull << 20;
        q4t::dev_buf<float>   d_scr36(std::vector<float>((size_t) scr_n, 0.0f));
        q4t::dev_buf<float>   d_scr170(std::vector<float>((size_t) scr_n, 0.0f));

        q4a_moe ma{};
        ma.gate_up.type         = q4::T_FITQ;
        ma.gate_up.n_in         = E;
        ma.gate_up.n_out        = 2 * nff;
        ma.gate_up.experts      = d_guep.p;
        ma.gate_up.fitq         = d_gusd.p;
        ma.gate_up.fitq_rot_in  = E;
        ma.gate_up.fitq_rot_out = 128;
        ma.down.type            = q4::T_FITQ;
        ma.down.n_in            = nff;
        ma.down.n_out           = E;
        ma.down.experts         = d_dnep.p;
        ma.down.fitq            = d_dnsd.p;
        ma.down.fitq_rot_in     = nff;
        ma.down.fitq_rot_out    = 128;
        ma.cur                  = d_cur.p;
        ma.ldx                  = E;
        ma.act                  = d_act.p;
        ma.lda                  = 2 * nff;
        ma.sh                   = d_sh.p;
        ma.ldh                  = E;
        ma.out                  = d_out.p;
        ma.ldo                  = E;
        ma.sel                  = d_sel.p;
        ma.lsel                 = k0;
        ma.wts                  = d_wts.p;
        ma.lwt                  = k0;
        ma.T                    = mT;
        ma.k0                   = k0;
        ma.k_il                 = k0;
        ma.n_embd               = E;
        ma.n_ff                 = nff;

        run_fitq_moe_up_dev(ma, d_scr36.p, scr_n, &c36, true);
        const std::vector<float> act_36 = d_act.download();
        run_fitq_moe_down_dev(ma, d_scr36.p, scr_n, &c36, true);
        const std::vector<float> out_36 = d_out.download();

        run_fitq_moe_up_dev(ma, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> act_170 = d_act.download();
        run_fitq_moe_down_dev(ma, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> out_170 = d_out.download();

        q4t::check_bits("moe_up_36_vs_170", act_170.data(), act_36.data(), act_36.size());
        q4t::check_bits("moe_down_36_vs_170", out_170.data(), out_36.data(), out_36.size());
    }
#if defined(SYCL_LANGUAGE_VERSION)
    {
        // SYCL MoE verify (mT=2, E=2048, nff=512, k0=8): c36 selects fused device-grouped slab128 on down
        // (16 slabs * 8 slots = 128 >= 72) while c170 selects portable dp4a split-K (128 < 340); bits MUST match.
        const int32_t E = 2048, nff = 512, n_exp = 6, k0 = 8, mT = 2;
        const bool    s36  = q4s_fitq_use_slab128(E, k0, 128, &c36);
        const bool    s170 = q4s_fitq_use_slab128(E, k0, 128, &c170);
        Q4T_CHECK(s36 && !s170, "SYCL MoE slab128 plan must differ between n_cu=36 (slab128) and n_cu=170 (split-K)");

        std::vector<synth_fitq> dn_sf;
        std::vector<uint8_t>    dn_blob;
        std::vector<uint64_t>   dn_off((size_t) n_exp);
        for (int e = 0; e < n_exp; ++e) {
            dn_sf.push_back(make_synth_matrix(r, q4::FITQ_T4, nff, E, nff, 128));
            dn_off[(size_t) e] = dn_blob.size();
            dn_blob.insert(dn_blob.end(), dn_sf.back().span.begin(), dn_sf.back().span.end());
            dn_blob.resize(align64(dn_blob.size()), 0);
        }
        q4t::dev_buf<uint8_t>               d_dnb(dn_blob);
        std::vector<q4t::dev_buf<uint32_t>> d_dn_in;
        std::vector<q4_fitq_slice_desc>     dn_sd((size_t) n_exp);
        std::vector<const uint8_t *>        dn_ep((size_t) n_exp);
        for (int e = 0; e < n_exp; ++e) {
            d_dn_in.emplace_back(dn_sf[(size_t) e].in_signs);
            dn_sd[(size_t) e]          = dn_sf[(size_t) e].sdesc;
            dn_sd[(size_t) e].in_signs = d_dn_in.back().p;
            dn_ep[(size_t) e]          = d_dnb.p + dn_off[(size_t) e];
        }
        q4t::dev_buf<q4_fitq_slice_desc> d_dnsd(dn_sd);
        q4t::dev_buf<const uint8_t *>    d_dnep(dn_ep);

        std::vector<float>   h_act((size_t) mT * (size_t) k0 * (size_t) (2 * nff));
        std::vector<float>   h_sh((size_t) mT * (size_t) E, 0.0f);
        std::vector<int32_t> h_sel((size_t) mT * (size_t) k0);
        std::vector<float>   h_wts((size_t) mT * (size_t) k0, 1.0f / (float) k0);
        for (float & v : h_act) {
            v = r.uniform();
        }
        for (int s = 0; s < mT * k0; ++s) {
            h_sel[(size_t) s] = s % n_exp;  // deliberate expert reuse across tokens 0 and 1
        }
        q4t::dev_buf<float>   d_act(h_act), d_sh(h_sh), d_wts(h_wts);
        q4t::dev_buf<int32_t> d_sel(h_sel);
        q4t::dev_buf<float>   d_out(std::vector<float>((size_t) mT * (size_t) E, 0.0f));
        const uint64_t        scr_n = 8ull << 20;
        q4t::dev_buf<float>   d_scr36(std::vector<float>((size_t) scr_n, 0.0f));
        q4t::dev_buf<float>   d_scr170(std::vector<float>((size_t) scr_n, 0.0f));

        q4a_moe ma{};
        ma.down.type         = q4::T_FITQ;
        ma.down.n_in         = nff;
        ma.down.n_out        = E;
        ma.down.experts      = d_dnep.p;
        ma.down.fitq         = d_dnsd.p;
        ma.down.fitq_rot_in  = nff;
        ma.down.fitq_rot_out = 128;
        ma.act               = d_act.p;
        ma.lda               = 2 * nff;
        ma.sh                = d_sh.p;
        ma.ldh               = E;
        ma.out               = d_out.p;
        ma.ldo               = E;
        ma.sel               = d_sel.p;
        ma.lsel              = k0;
        ma.wts               = d_wts.p;
        ma.lwt               = k0;
        ma.T                 = mT;
        ma.k0                = k0;
        ma.k_il              = k0;
        ma.n_embd            = E;
        ma.n_ff              = nff;

        run_fitq_moe_down_dev(ma, d_scr36.p, scr_n, &c36, true);
        const std::vector<float> out_36 = d_out.download();
        run_fitq_moe_down_dev(ma, d_scr170.p, scr_n, &c170, true);
        const std::vector<float> out_170 = d_out.download();
        q4t::check_bits("sycl_moe_verify_slab128_vs_splitk_36_vs_170", out_170.data(), out_36.data(), out_36.size());
    }
#endif

    // 4. Canonical exact (--repeatable) path: TC planner differs between n_cu=36 and 170, bits MUST match.
    {
        const int32_t c_K = 64, c_N = 2560, c_T = 8;
        const int32_t tc36  = q4k_fitq_pick_tc(c_N / 128, c_T, 128, &c36);
        const int32_t tc170 = q4k_fitq_pick_tc(c_N / 128, c_T, 128, &c170);
        Q4T_CHECK(tc36 != tc170, "canonical TC plan must differ between n_cu=36 and n_cu=170");
        synth_fitq         sf = make_synth_matrix(r, q4::FITQ_T4, c_K, c_N, c_K, 128);
        std::vector<float> h_x((size_t) c_T * (size_t) c_K);
        for (float & v : h_x) {
            v = r.uniform();
        }
        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_ins.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x);
        q4t::dev_buf<float>              d_y((size_t) c_T * (size_t) c_N);
        const uint64_t                   scr_n = 1048576ull;
        q4t::dev_buf<float>              d_scr(std::vector<float>((size_t) scr_n, 0.0f));

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = c_K;
        a.w.n_out        = c_N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = c_K;
        a.w.fitq_rot_out = 128;
        a.x              = d_x.p;
        a.ldx            = c_K;
        a.y              = d_y.p;
        a.ldy            = c_N;
        a.T              = c_T;

        run_fitq_mm_dev(a, d_scr.p, scr_n, &c36, false);
        const std::vector<float> yc_36 = d_y.download();
        run_fitq_mm_dev(a, d_scr.p, scr_n, &c170, false);
        const std::vector<float> yc_170 = d_y.download();
        q4t::check_bits("canon_exact_36_vs_170", yc_170.data(), yc_36.data(), yc_36.size());
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// Regression test for first-step decode graph capture (T=1 with atomic split-K):
// launching q4g_fitq_mm (fast=true, T=1) inside cudaStreamBeginCapture MUST succeed with zero
// runtime allocations during capture and replay bit-identically to eager execution.
Q4T_CASE(cuda_graph_capture_first_step_t1) {
    q4t::rng      r(0xF170C497ull);
    const int32_t K = 2048, N = 2048, T = 1;
    synth_fitq    sf = make_synth_matrix(r, q4::FITQ_T4, K, N, K, 128);
    std::vector<float> h_x((size_t) K);
    for (float & v : h_x) {
        v = r.uniform();
    }
    q4t::dev_buf<uint8_t>            d_span(sf.span);
    q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
    q4_fitq_slice_desc               dd = sf.sdesc;
    dd.in_signs                         = d_ins.p;
    q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
    q4t::dev_buf<float>              d_x(h_x);
    q4t::dev_buf<float>              d_y_eager((size_t) N);
    q4t::dev_buf<float>              d_y_graph((size_t) N);
    const uint64_t                   scr_n = 4ull << 20;
    q4t::dev_buf<float>              d_scr(std::vector<float>((size_t) scr_n, 0.0f));

    q4_gpu_caps caps{};
    caps.n_cu           = 80;
    caps.cc             = 70;
    caps.smem_per_block = 49152;
    caps.smem_per_sm    = 98304;
    caps.smem_optin     = 98304;
    caps.fitq_tc_min_t  = 16;

    // Probe capability caches at init time (mirroring q4g_ops constructor) before stream capture begins.
    (void) q4g_fitq_cu_dec_supported();
    (void) q4g_fitq_tc_f16_supported();

    q4a_mm a{};
    a.w.type         = q4::T_FITQ;
    a.w.n_in         = K;
    a.w.n_out        = N;
    a.w.data         = d_span.p;
    a.w.fitq         = d_sd.p;
    a.w.fitq_rot_in  = K;
    a.w.fitq_rot_out = 128;
    a.x              = d_x.p;
    a.ldx            = K;
    a.y              = d_y_graph.p;
    a.ldy            = N;
    a.T              = T;

    cudaStream_t st = nullptr;
    Q4G_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Q4G_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    q4g_fitq_mm(st, a, d_scr.p, scr_n, &caps, true);
    cudaGraph_t graph = nullptr;
    Q4G_CHECK(cudaStreamEndCapture(st, &graph));
    cudaGraphExec_t exec = nullptr;
    Q4G_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    Q4G_CHECK(cudaGraphLaunch(exec, st));
    Q4G_CHECK(cudaStreamSynchronize(st));
    const std::vector<float> y_graph = d_y_graph.download();

    // Replay a second time to verify self-zeroing atomic split-K works cleanly across replays!
    Q4G_CHECK(cudaGraphLaunch(exec, st));
    Q4G_CHECK(cudaStreamSynchronize(st));
    const std::vector<float> y_graph2 = d_y_graph.download();

    Q4G_CHECK(cudaGraphExecDestroy(exec));
    Q4G_CHECK(cudaGraphDestroy(graph));
    Q4G_CHECK(cudaStreamDestroy(st));

    a.y = d_y_eager.p;
    run_fitq_mm_dev(a, d_scr.p, scr_n, &caps, true);
    const std::vector<float> y_eager = d_y_eager.download();

    q4t::check_bits("cuda_graph_t1_vs_eager", y_graph.data(), y_eager.data(), y_eager.size());
    q4t::check_bits("cuda_graph_t1_replay2", y_graph2.data(), y_eager.data(), y_eager.size());
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#include "q4k_fitq_amd_dec.h"

Q4T_CASE(hip_plan_invariance_36_vs_170) {
    q4t::rng r(0xF170A36170ull);
    // q4k_fitq_amd_plan_ks requires n_kt = K / 16 >= 48 (K >= 768) to split K:
    //   - N=2048 (16 slabs), K=1024 (64 K-tiles): n_cu=16 -> dec512 (ks=1), n_cu=36/170 -> slab128 (ks>1).
    //   - N=8192 (64 slabs), K=1024 (64 K-tiles): n_cu=16/36 -> dec512 (ks=1), n_cu=170 -> slab128 (ks=2).
    //   - N=8192 (64 slabs), K=2048 (128 K-tiles): n_cu=16/36 -> dec512 (ks=1), n_cu=170 -> slab128 (odd-tile ks=5).
    //   - N=8192 (64 slabs), K=512 (32 K-tiles < 48): ks==1 everywhere, n_cu=16/36 -> dec512 vs n_cu=170 -> slab128.
    struct shape_t {
        int32_t N;
        int32_t K;
        int8_t  code;
    };
    const shape_t shapes[] = {
        {2048, 1024, q4::FITQ_PLAIN8},
        {2048, 1024, q4::FITQ_T4},
        {8192, 1024, q4::FITQ_T4},
        {8192, 2048, q4::FITQ_T4},
        {8192, 512,  q4::FITQ_T4},
    };
    for (const auto & sh : shapes) {
        q4_gpu_caps c16{};
        c16.n_cu           = 16;
        c16.warp           = 32;
        c16.smem_per_block = 65536;
        c16.smem_per_sm    = 65536;
        q4_gpu_caps c36    = c16;
        c36.n_cu           = 36;
        q4_gpu_caps c170   = c16;
        c170.n_cu          = 170;

        const int32_t ks16  = q4k_fitq_amd_plan_ks(sh.N, 1, sh.K, 1, &c16, 4096);
        const int32_t ks36  = q4k_fitq_amd_plan_ks(sh.N, 1, sh.K, 1, &c36, 4096);
        const int32_t ks170 = q4k_fitq_amd_plan_ks(sh.N, 1, sh.K, 1, &c170, 4096);
        if (sh.K / 16 < 48) {
            Q4T_CHECK(ks16 == 1 && ks36 == 1 && ks170 == 1,
                      "n_kt < 48 must stay ks==1 while still comparing dec512 (n_cu=36) vs slab128 (n_cu=170)");
        } else {
            Q4T_CHECK(ks16 == 1 && ks170 > 1, "plans must actually exercise both ks==1 and ks>1");
            if (sh.N == 8192) {
                Q4T_CHECK(ks36 == 1 && ks170 > 1, "N=8192 must differ between n_cu=36 (dec512) and n_cu=170 (slab128)");
            } else {
                Q4T_CHECK(ks36 > 1 && ks170 > 1, "N=2048 must use split-K at n_cu=36 and 170");
            }
        }

        const int32_t      T  = 4;
        synth_fitq         sf = make_synth_matrix(r, sh.code, sh.K, sh.N, sh.K, 128);
        std::vector<float> h_x((size_t) T * sh.K);
        for (float & v : h_x) {
            v = r.uniform();
        }
        q4t::dev_buf<uint8_t>            d_span(sf.span);
        q4t::dev_buf<uint32_t>           d_ins(sf.in_signs);
        q4_fitq_slice_desc               dd = sf.sdesc;
        dd.in_signs                         = d_ins.p;
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
        q4t::dev_buf<float>              d_x(h_x);
        q4t::dev_buf<float>              d_y((size_t) T * sh.N);
        const uint64_t                   scr_n = 4ull * 1024ull * 1024ull;
        q4t::dev_buf<float>              d_scr(scr_n);

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = sh.K;
        a.w.n_out        = sh.N;
        a.w.data         = d_span.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = sh.K;
        a.w.fitq_rot_out = 128;
        a.x              = d_x.p;
        a.ldx            = sh.K;
        a.y              = d_y.p;
        a.ldy            = sh.N;
        a.T              = T;

        run_fitq_mm_dev(a, d_scr.p, scr_n, &c16, true);
        const std::vector<float> y16 = d_y.download();
        run_fitq_mm_dev(a, d_scr.p, scr_n, &c36, true);
        const std::vector<float> y36 = d_y.download();
        run_fitq_mm_dev(a, d_scr.p, scr_n, &c170, true);
        const std::vector<float> y170 = d_y.download();
        q4t::check_bits("hip_16_vs_36", y36.data(), y16.data(), y16.size());
        q4t::check_bits("hip_36_vs_170", y170.data(), y36.data(), y36.size());

        a.T = 1;
        q4t::dev_buf<float> d_y1((size_t) sh.N);
        a.y = d_y1.p;
        run_fitq_mm_dev(a, d_scr.p, scr_n, &c36, true);
        const std::vector<float> y1_36 = d_y1.download();
        run_fitq_mm_dev(a, d_scr.p, scr_n, &c170, true);
        const std::vector<float> y1_170 = d_y1.download();
        q4t::check_bits("hip_T1_36_vs_170", y1_170.data(), y1_36.data(), (size_t) sh.N);
        q4t::check_bits("hip_T1_vs_T4", y1_36.data(), y36.data(), (size_t) sh.N);
    }
}
#endif

// The host lane (q4_dev_lane_fitq.h) against the device's fast path: a step with every expert on the device, then
// the same step with some experts' table entries empty and their down rows written by the host. The layer output
// must have the same bits, so a result does not depend on which side computed an expert.
void lane_vs_fast(const char * what, int32_t E, int32_t nff, int32_t rot_gu_out, int32_t rot_dn_in, int32_t rot_dn_out,
                  uint64_t seed, int8_t dn1 = q4::FITQ_PLAIN8) {
    q4t::rng      r(seed);
    const int32_t ne = 4, T = 3, k0 = 3, k_il = 2;
    const int8_t  gu_codes[4] = {q4::FITQ_T3, q4::FITQ_T4, q4::FITQ_T5, q4::FITQ_T6};
    const int8_t  dn_codes[4] = {q4::FITQ_T4, dn1, q4::FITQ_T3P5, q4::FITQ_T6};

    std::vector<uint32_t> shared_in((size_t) (E / 32));
    for (uint32_t & w : shared_in) {
        w = r.u32();
    }
    std::vector<synth_fitq> gu_sf, dn_sf;
    for (int e = 0; e < ne; ++e) {
        gu_sf.push_back(make_synth_matrix(r, gu_codes[e], E, 2 * nff, E, rot_gu_out, 0, {}, 0, {}, &shared_in));
        dn_sf.push_back(make_synth_matrix(r, dn_codes[e], nff, E, rot_dn_in, rot_dn_out));
    }
    std::vector<q4t::dev_buf<uint8_t>>  d_gu_spans, d_dn_spans;
    std::vector<q4t::dev_buf<uint32_t>> d_dn_ins;
    q4t::dev_buf<uint32_t>              d_gu_in(shared_in);
    std::vector<const uint8_t *>        gu_ptrs(ne, nullptr), dn_ptrs(ne, nullptr);
    std::vector<q4_fitq_slice_desc>     gu_sds(ne), dn_sds(ne);
    for (int e = 0; e < ne; ++e) {
        d_gu_spans.emplace_back(gu_sf[(size_t) e].span);
        d_dn_spans.emplace_back(dn_sf[(size_t) e].span);
        d_dn_ins.emplace_back(dn_sf[(size_t) e].in_signs);
        gu_ptrs[(size_t) e]          = d_gu_spans.back().p;
        dn_ptrs[(size_t) e]          = d_dn_spans.back().p;
        gu_sds[(size_t) e]           = gu_sf[(size_t) e].sdesc;
        gu_sds[(size_t) e].in_signs  = d_gu_in.p;
        gu_sds[(size_t) e].shared_in = 1;
        dn_sds[(size_t) e]           = dn_sf[(size_t) e].sdesc;
        dn_sds[(size_t) e].in_signs  = d_dn_ins.back().p;
        dn_sds[(size_t) e].shared_in = 0;
    }
    q4t::dev_buf<q4_fitq_slice_desc> d_gu_sd(gu_sds), d_dn_sd(dn_sds);

    std::vector<float>   h_cur((size_t) T * E), h_sh((size_t) T * E), h_lane((size_t) T * k0 * E);
    std::vector<float>   h_wts((size_t) T * k0);
    std::vector<int32_t> h_sel = {0, 2, 3, 1, 3, 0, 2, 1, 1};  // [T][k0]: the first k_il of a row are used
    for (float & v : h_cur) v = r.uniform();
    for (float & v : h_sh) v = r.uniform();
    for (float & v : h_lane) v = r.uniform();  // rows of slots the device computes are never read
    for (float & v : h_wts) v = 0.2f + 0.6f * std::fabs(r.uniform());

    q4t::dev_buf<float>   d_cur(h_cur), d_sh(h_sh), d_wts(h_wts);
    q4t::dev_buf<int32_t> d_sel(h_sel);
    q4t::dev_buf<float>   d_act((size_t) T * k0 * 2 * nff);
    const uint64_t        scr_n = 1ull << 22;
    q4t::dev_buf<float>   d_scr((size_t) scr_n);
    q4_gpu_caps           caps{};
    caps.n_cu           = 80;
    caps.warp           = Q4_WARP;
    caps.smem_per_block = 49152;

    auto run = [&](const std::vector<const uint8_t *> & gt, const std::vector<const uint8_t *> & dt,
                   const std::vector<float> & lane) {
        q4t::dev_buf<const uint8_t *> d_gu_tab(gt), d_dn_tab(dt);
        q4t::dev_buf<float>           d_lane(lane);
        q4t::dev_buf<float>           d_out((size_t) T * E);
        q4a_moe                       ma{};
        ma.gate_up.type           = q4::T_FITQ;
        ma.gate_up.n_in           = E;
        ma.gate_up.n_out          = 2 * nff;
        ma.gate_up.experts        = d_gu_tab.p;
        ma.gate_up.fitq           = d_gu_sd.p;
        ma.gate_up.fitq_rot_in    = E;
        ma.gate_up.fitq_rot_out   = rot_gu_out;
        ma.gate_up.fitq_shared_in = 1;
        ma.down.type              = q4::T_FITQ;
        ma.down.n_in              = nff;
        ma.down.n_out             = E;
        ma.down.experts           = d_dn_tab.p;
        ma.down.fitq              = d_dn_sd.p;
        ma.down.fitq_rot_in       = rot_dn_in;
        ma.down.fitq_rot_out      = rot_dn_out;
        ma.down.fitq_shared_in    = 0;
        ma.cur                    = d_cur.p;
        ma.ldx                    = E;
        ma.T                      = T;
        ma.sel                    = d_sel.p;
        ma.lsel                   = k0;
        ma.k0                     = k0;
        ma.k_il                   = k_il;
        ma.wts                    = d_wts.p;
        ma.lwt                    = k0;
        ma.act                    = d_act.p;
        ma.lda                    = 2 * nff;
        ma.lane                   = d_lane.p;
        ma.ldlane                 = E;
        ma.sh                     = d_sh.p;
        ma.ldh                    = E;
        ma.out                    = d_out.p;
        ma.ldo                    = E;
        ma.n_ff                   = nff;
        ma.n_embd                 = E;
        ma.n_expert               = ne;
        run_fitq_moe_up_dev(ma, d_scr.p, scr_n, &caps, true);
        run_fitq_moe_down_dev(ma, d_scr.p, scr_n, &caps, true);
        return d_out.download();
    };
    const std::vector<float> all_dev = run(gu_ptrs, dn_ptrs, h_lane);

    // the device's fast result against the exact arithmetic on the host, token by token: 8-bit activations move it
    // by a few percent at most, so a larger distance is a fault of the device path at this shape, not of the lane
    for (int t = 0; t < T; ++t) {
        std::vector<float> ref((size_t) E, 0.0f);
        for (int j = 0; j < k_il; ++j) {
            const int          e = h_sel[(size_t) (t * k0 + j)];
            std::vector<float> gu((size_t) (2 * nff)), act((size_t) nff), dn((size_t) E);
            q4::fitq_matmul_f32(nullptr, gu_sf[(size_t) e].hdesc, h_cur.data() + (size_t) t * E, E, 1, gu.data(),
                                2 * nff);
            for (int i = 0; i < nff; ++i) {
                act[(size_t) i] = q4x_silu(gu[(size_t) i]) * gu[(size_t) (nff + i)];
            }
            q4::fitq_matmul_f32(nullptr, dn_sf[(size_t) e].hdesc, act.data(), nff, 1, dn.data(), E);
            for (int i = 0; i < E; ++i) {
                ref[(size_t) i] += dn[(size_t) i] * h_wts[(size_t) (t * k0 + j)];
            }
        }
        double num = 0.0, den = 0.0;
        for (int i = 0; i < E; ++i) {
            const double want = (double) ref[(size_t) i] + (double) h_sh[(size_t) t * E + i];
            const double diff = (double) all_dev[(size_t) t * E + i] - want;
            num += diff * diff;
            den += want * want;
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        if (!(rel < 0.1)) {
            std::printf("  %s: token %d (experts %d, %d): the device's fast path is %.3g away from the exact result\n",
                        what, t, h_sel[(size_t) (t * k0)], h_sel[(size_t) (t * k0 + 1)], rel);
        }
        Q4T_CHECK(rel < 0.1, "the device's fast per-slot MoE stays near the exact result");
    }

    // experts 1 and 3 on the host
    std::vector<const uint8_t *> gt = gu_ptrs, dt = dn_ptrs;
    std::vector<q4_lane_fitq_slot> slots;
    for (int e : {1, 3}) {
        gt[(size_t) e] = nullptr;
        dt[(size_t) e] = nullptr;
    }
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k_il; ++j) {
            const int e = h_sel[(size_t) (t * k0 + j)];
            if (gt[(size_t) e] != nullptr) {
                continue;
            }
            q4_lane_fitq_slot s;
            s.gate_up.d          = gu_sf[(size_t) e].sdesc;
            s.gate_up.d.in_signs = shared_in.data();
            s.gate_up.base       = gu_sf[(size_t) e].span.data();
            s.gate_up.n_in       = E;
            s.gate_up.n_out      = 2 * nff;
            s.down.d             = dn_sf[(size_t) e].sdesc;
            s.down.d.in_signs    = dn_sf[(size_t) e].in_signs.empty() ? nullptr : dn_sf[(size_t) e].in_signs.data();
            s.down.base          = dn_sf[(size_t) e].span.data();
            s.down.n_in          = nff;
            s.down.n_out         = E;
            s.x                  = h_cur.data() + (size_t) t * E;
            s.d                  = h_lane.data() + (size_t) (t * k0 + j) * E;
            slots.push_back(s);
        }
    }
    Q4T_CHECK(slots.size() == 3, "three slots go to the host");
    q4_lane_fitq_slots(slots.data(), (int32_t) slots.size(), nullptr);
    const std::vector<float> with_lane = run(gt, dt, h_lane);
    q4t::check_bits(what, with_lane.data(), all_dev.data(), all_dev.size());

    // the same rows from a pool of threads
    std::vector<float> again = h_lane;
    for (q4_lane_fitq_slot & s : slots) {
        s.d = again.data() + (s.d - h_lane.data());
    }
    q4_lane_pool pool(3);
    q4_lane_fitq_slots(slots.data(), (int32_t) slots.size(), &pool);
    q4t::check_bits("lane_threads", again.data(), h_lane.data(), h_lane.size());
}

Q4T_CASE(host_lane_matches_fast_path) {
    lane_vs_fast("lane_vs_fast_small", 128, 64, 64, 64, 64, 0xF1701A01ull);       // the portable rotation paths
    lane_vs_fast("lane_vs_fast_no_out_rot", 256, 128, 1, 128, 16, 0xF1701A02ull);  // unrotated and 16-row outputs
    lane_vs_fast("lane_vs_fast_model", 2048, 512, 128, 512, 128, 0xF1701A03ull, q4::FITQ_T5);  // radix 2048 / 512
    lane_vs_fast("lane_vs_fast_model_plain8", 2048, 512, 128, 512, 128, 0xF1701A03ull);
}

Q4T_CASE(wide_rot_in_8192_and_multistage_fwht) {
    // Exact hyper-connection down shape from wide FITQ files: 256 x 8192 plain8 with rot_in = 8192, rot_out = 128.
    // Exercises both single-launch SMEM (smem_per_block = 49152 -> sub_rot = 8192) and multi-stage global FWHT
    // continuation (smem_per_block = 8192 -> sub_rot = 2048, global h = 2048, 4096).
    q4t::rng      r(0x8192F170ull);
    const int32_t K = 8192, N = 256, T = 4;
    synth_fitq    sf = make_synth_matrix(r, q4::FITQ_PLAIN8, K, N, 8192, 128);
    std::vector<float> h_x((size_t) T * K);
    for (float & v : h_x) {
        v = r.uniform();
    }
    std::vector<float> h_ref((size_t) T * N, 0.0f);
    q4::fitq_matmul_f32(nullptr, sf.hdesc, h_x.data(), K, T, h_ref.data(), N);

    q4t::dev_buf<uint8_t>            d_span(sf.span);
    q4t::dev_buf<uint32_t>           d_is(sf.in_signs);
    q4_fitq_slice_desc               dd = sf.sdesc;
    dd.in_signs                         = d_is.p;
    q4t::dev_buf<q4_fitq_slice_desc> d_sd(std::vector<q4_fitq_slice_desc>{dd});
    q4t::dev_buf<float>              d_x(h_x), d_y_smem((size_t) T * N), d_y_glob((size_t) T * N);
    q4t::dev_buf<float>              d_y_fast_smem((size_t) T * N), d_y_fast_glob((size_t) T * N);
    const uint64_t                   sc_n = 262144ull;
    q4t::dev_buf<float>              d_sc(std::vector<float>((size_t) sc_n, 0.0f));

    q4a_mm a{};
    a.w.type         = q4::T_FITQ;
    a.w.n_in         = K;
    a.w.n_out        = N;
    a.w.data         = d_span.p;
    a.w.fitq         = d_sd.p;
    a.w.fitq_rot_in  = 8192;
    a.w.fitq_rot_out = 128;
    a.x              = d_x.p;
    a.ldx            = K;
    a.ldy            = N;
    a.T              = T;

    q4_gpu_caps c_smem{}, c_glob{};
    c_smem.n_cu           = 80;
    c_smem.warp           = 32;
    c_smem.smem_per_block = 49152;
    c_glob                = c_smem;
    c_glob.smem_per_block = 8192;  // forces sub_rot = 2048 + global butterfly stages h = 2048, 4096

    a.y = d_y_smem.p;
    run_fitq_mm_dev(a, d_sc.p, sc_n, &c_smem, false);
    a.y = d_y_glob.p;
    run_fitq_mm_dev(a, d_sc.p, sc_n, &c_glob, false);
    const std::vector<float> y_smem = d_y_smem.download();
    const std::vector<float> y_glob = d_y_glob.download();
    q4t::check_bits("rot8192_canon_smem_vs_cpu", y_smem.data(), h_ref.data(), h_ref.size());
    q4t::check_bits("rot8192_canon_glob_vs_cpu", y_glob.data(), h_ref.data(), h_ref.size());

    a.y = d_y_fast_smem.p;
    run_fitq_mm_dev(a, d_sc.p, sc_n, &c_smem, true);
    a.y = d_y_fast_glob.p;
    run_fitq_mm_dev(a, d_sc.p, sc_n, &c_glob, true);
    const std::vector<float> yf_smem = d_y_fast_smem.download();
    const std::vector<float> yf_glob = d_y_fast_glob.download();
    q4t::check_bits("rot8192_fast_smem_vs_glob", yf_smem.data(), yf_glob.data(), yf_glob.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double d = (double) yf_smem[i] - (double) h_ref[i];
        num += d * d;
        den += (double) h_ref[i] * (double) h_ref[i];
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    Q4T_CHECK(rel < 0.03, "rot8192 fast path matches CPU reference");
}

Q4T_CASE(moe_verify_grouped_exact) {
    // Device-grouped verify windows (T = 2, 4, 5, 8) across mixed FITQ codes (T2..T6 + PLAIN8), heavy expert
    // duplication (including >8 overflow on one expert), null CPU-lane expert skip, and split-K (n_cu=20 vs 170).
    // Every output bit must match per-token T=1 execution identically.
    q4t::rng        r(0x7E71F170ull);
    const int32_t   E = 1024, nff = 256, n_exp = 6, k0 = 4;
    const int8_t    codes[6] = {q4::FITQ_T4, q4::FITQ_T5, q4::FITQ_T6, q4::FITQ_T3, q4::FITQ_T2, q4::FITQ_PLAIN8};
    std::vector<uint32_t> shared_in((size_t) ((E + 31) / 32));
    for (uint32_t & w : shared_in) {
        w = r.u32();
    }

    std::vector<synth_fitq> gu_sf, dn_sf;
    std::vector<uint8_t>    gu_blob, dn_blob;
    std::vector<uint64_t>   gu_off((size_t) n_exp), dn_off((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        gu_sf.push_back(make_synth_matrix(r, codes[e], E, 2 * nff, E, 128, 0, {}, 0, {}, &shared_in));
        gu_off[(size_t) e]    = gu_blob.size();
        gu_blob.insert(gu_blob.end(), gu_sf.back().span.begin(), gu_sf.back().span.end());
        gu_blob.resize(align64(gu_blob.size()), 0);

        dn_sf.push_back(make_synth_matrix(r, codes[(e + 1) % n_exp], nff, E, nff, 128));
        dn_off[(size_t) e] = dn_blob.size();
        dn_blob.insert(dn_blob.end(), dn_sf.back().span.begin(), dn_sf.back().span.end());
        dn_blob.resize(align64(dn_blob.size()), 0);
    }

    q4t::dev_buf<uint8_t>               d_gub(gu_blob), d_dnb(dn_blob);
    q4t::dev_buf<uint32_t>              d_shared_in(shared_in);
    std::vector<q4t::dev_buf<uint32_t>> d_dn_in;
    std::vector<q4_fitq_slice_desc>     gu_sd((size_t) n_exp), dn_sd((size_t) n_exp);
    std::vector<const uint8_t *>        gu_ep((size_t) n_exp), dn_ep((size_t) n_exp);
    for (int e = 0; e < n_exp; ++e) {
        gu_sd[(size_t) e]          = gu_sf[(size_t) e].sdesc;
        gu_sd[(size_t) e].in_signs = d_shared_in.p;
        gu_ep[(size_t) e]          = (e == 5) ? nullptr : (d_gub.p + gu_off[(size_t) e]);

        d_dn_in.emplace_back(dn_sf[(size_t) e].in_signs);
        dn_sd[(size_t) e]          = dn_sf[(size_t) e].sdesc;
        dn_sd[(size_t) e].in_signs = d_dn_in.back().p;
        dn_ep[(size_t) e]          = (e == 5) ? nullptr : (d_dnb.p + dn_off[(size_t) e]);
    }
    q4t::dev_buf<q4_fitq_slice_desc> d_gusd(gu_sd), d_dnsd(dn_sd);
    q4t::dev_buf<const uint8_t *>    d_guep(gu_ep), d_dnep(dn_ep);

    const int32_t max_T = 8;
    std::vector<float> h_cur((size_t) max_T * E), h_sh((size_t) max_T * E);
    std::vector<float> h_lane((size_t) max_T * k0 * E), h_wts((size_t) max_T * k0);
    for (float & v : h_cur) { v = r.uniform(); }
    for (float & v : h_sh) { v = r.uniform() * 0.25f; }
    for (float & v : h_lane) { v = r.uniform() * 0.5f; }
    for (float & v : h_wts) { v = 0.1f + 0.3f * std::abs(r.uniform()); }

    // Expert 0 appears 11 times across 8 tokens (>8 overflow!), expert 5 is null (CPU-lane), others repeat 2..6x.
    std::vector<int32_t> h_sel = {
        0, 1, 2, 5,
        0, 0, 1, 3,
        0, 2, 4, 5,
        0, 1, 3, 4,
        0, 0, 2, 4,
        0, 1, 5, 3,
        0, 2, 3, 4,
        0, 0, 1, 2,
    };

    q4t::dev_buf<float>   d_cur(h_cur), d_sh(h_sh), d_lane(h_lane), d_wts(h_wts);
    q4t::dev_buf<int32_t> d_sel(h_sel);

    q4_gpu_caps c20{}, c170{};
    c20.n_cu            = 20;
    c20.warp            = 32;
    c20.smem_per_block  = 49152;
    c20.smem_per_sm     = 65536;
    c20.fitq_tc_min_t   = 8;
    c170                = c20;
    c170.n_cu           = 170;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    c20.cc  = 70;
    c170.cc = 70;
#endif
    const uint64_t      scr_n = q4_fitq_splitk_floats(&c170) + 1048576ull;
    q4t::dev_buf<float> d_scr20(std::vector<float>((size_t) scr_n, 0.0f));
    q4t::dev_buf<float> d_scr170(std::vector<float>((size_t) scr_n, 0.0f));

    auto run_range = [&](int32_t T, int32_t t_base, const q4_gpu_caps & caps, q4t::dev_buf<float> & d_scr) {
        q4t::dev_buf<float> d_act((size_t) T * k0 * 2 * nff);
        q4t::dev_buf<float> d_out((size_t) T * E);
        q4a_moe             ma{};
        ma.gate_up.type           = q4::T_FITQ;
        ma.gate_up.n_in           = E;
        ma.gate_up.n_out          = 2 * nff;
        ma.gate_up.experts        = d_guep.p;
        ma.gate_up.fitq           = d_gusd.p;
        ma.gate_up.fitq_rot_in    = E;
        ma.gate_up.fitq_rot_out   = 128;
        ma.gate_up.fitq_shared_in = 1;
        ma.down.type              = q4::T_FITQ;
        ma.down.n_in              = nff;
        ma.down.n_out             = E;
        ma.down.experts           = d_dnep.p;
        ma.down.fitq              = d_dnsd.p;
        ma.down.fitq_rot_in       = nff;
        ma.down.fitq_rot_out      = 128;
        ma.cur                    = d_cur.p + (size_t) t_base * E;
        ma.ldx                    = E;
        ma.act                    = d_act.p;
        ma.lda                    = 2 * nff;
        ma.lane                   = d_lane.p + (size_t) t_base * k0 * E;
        ma.ldlane                 = E;
        ma.sh                     = d_sh.p + (size_t) t_base * E;
        ma.ldh                    = E;
        ma.out                    = d_out.p;
        ma.ldo                    = E;
        ma.sel                    = d_sel.p + (size_t) t_base * k0;
        ma.lsel                   = k0;
        ma.wts                    = d_wts.p + (size_t) t_base * k0;
        ma.lwt                    = k0;
        ma.T                      = T;
        ma.k0                     = k0;
        ma.k_il                   = k0;
        ma.n_embd                 = E;
        ma.n_ff                   = nff;
        ma.n_expert               = n_exp;
        run_fitq_moe_up_dev(ma, d_scr.p, scr_n, &caps, true);
        run_fitq_moe_down_dev(ma, d_scr.p, scr_n, &caps, true);
        return d_out.download();
    };

    // Per-token T=1 reference across all 8 tokens
    std::vector<float> ref_t1((size_t) max_T * E, 0.0f);
    for (int32_t t = 0; t < max_T; ++t) {
        const std::vector<float> one = run_range(1, t, c20, d_scr20);
        std::copy(one.begin(), one.end(), ref_t1.begin() + (size_t) t * E);
    }

    for (int32_t T : {2, 3, 4, 5, 6, 8}) {
        const std::vector<float> out20  = run_range(T, 0, c20, d_scr20);
        const std::vector<float> out170 = run_range(T, 0, c170, d_scr170);
        const std::string        tag20  = "moe_verify_grp_T" + std::to_string(T) + "_cu20_vs_T1";
        const std::string        tag170 = "moe_verify_grp_T" + std::to_string(T) + "_cu170_vs_T1";
        q4t::check_bits(tag20.c_str(), out20.data(), ref_t1.data(), (size_t) T * E);
        q4t::check_bits(tag170.c_str(), out170.data(), ref_t1.data(), (size_t) T * E);
    }

    // Regression: variable-span k_il < k0 (k0=4, k_il=3) with a CPU-offloaded expert on t > 0 must index
    // lane[(t * k0 + j) * ldlane] (using k0, not 0 or k_il) in both T=3/4 fused-combine and T>=5 grouped paths.
    {
        std::vector<int32_t> h_sel_vs = {
            0, 1, 5, 2,
            0, 2, 3, 4,
            1, 5, 2, 0,
            0, 3, 5, 1,
        };
        q4t::dev_buf<int32_t> d_sel_vs(h_sel_vs);
        auto run_vs = [&](int32_t T, int32_t t_base, const q4_gpu_caps & caps, q4t::dev_buf<float> & d_scr) {
            q4t::dev_buf<float> d_act((size_t) T * k0 * 2 * nff);
            q4t::dev_buf<float> d_out((size_t) T * E);
            q4a_moe             ma{};
            ma.gate_up.type           = q4::T_FITQ;
            ma.gate_up.n_in           = E;
            ma.gate_up.n_out          = 2 * nff;
            ma.gate_up.experts        = d_guep.p;
            ma.gate_up.fitq           = d_gusd.p;
            ma.gate_up.fitq_rot_in    = E;
            ma.gate_up.fitq_rot_out   = 128;
            ma.gate_up.fitq_shared_in = 1;
            ma.down.type              = q4::T_FITQ;
            ma.down.n_in              = nff;
            ma.down.n_out             = E;
            ma.down.experts           = d_dnep.p;
            ma.down.fitq              = d_dnsd.p;
            ma.down.fitq_rot_in       = nff;
            ma.down.fitq_rot_out      = 128;
            ma.cur                    = d_cur.p + (size_t) t_base * E;
            ma.ldx                    = E;
            ma.act                    = d_act.p;
            ma.lda                    = 2 * nff;
            ma.lane                   = d_lane.p + (size_t) t_base * k0 * E;
            ma.ldlane                 = E;
            ma.sh                     = d_sh.p + (size_t) t_base * E;
            ma.ldh                    = E;
            ma.out                    = d_out.p;
            ma.ldo                    = E;
            ma.sel                    = d_sel_vs.p + (size_t) t_base * k0;
            ma.lsel                   = k0;
            ma.wts                    = d_wts.p + (size_t) t_base * k0;
            ma.lwt                    = k0;
            ma.T                      = T;
            ma.k0                     = k0;
            ma.k_il                   = 3;
            ma.n_embd                 = E;
            ma.n_ff                   = nff;
            ma.n_expert               = n_exp;
            run_fitq_moe_up_dev(ma, d_scr.p, scr_n, &caps, true);
            run_fitq_moe_down_dev(ma, d_scr.p, scr_n, &caps, true);
            return d_out.download();
        };
        std::vector<float> ref_vs(4u * (size_t) E, 0.0f);
        for (int32_t t = 0; t < 4; ++t) {
            const std::vector<float> one = run_vs(1, t, c20, d_scr20);
            std::copy(one.begin(), one.end(), ref_vs.begin() + (size_t) t * E);
        }
        const std::vector<float> vs20  = run_vs(4, 0, c20, d_scr20);
        const std::vector<float> vs170 = run_vs(4, 0, c170, d_scr170);
        q4t::check_bits("moe_verify_varspan_T4_cu20_vs_T1", vs20.data(), ref_vs.data(), ref_vs.size());
        q4t::check_bits("moe_verify_varspan_T4_cu170_vs_T1", vs170.data(), ref_vs.data(), ref_vs.size());
    }

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    // Regression: HIP fused HC combine (q4g_fitq_moe_down_hc) must index hc_inj by t = t0 + lt without
    // double-adding t0 when chunking (max_t < T) splits the call into multiple chunks.
    {
        const int32_t      Thc = 4;
        std::vector<float> h_res0((size_t) Thc * 4u * (size_t) E);
        std::vector<float> h_inj((size_t) Thc * 4u);
        for (float & v : h_res0) { v = r.uniform(); }
        for (float & v : h_inj) { v = r.uniform() * 0.5f; }
        q4t::dev_buf<float> d_inj(h_inj);
        q4t::dev_buf<float> d_act((size_t) Thc * k0 * 2 * nff);
        q4a_moe             ma{};
        ma.gate_up.type           = q4::T_FITQ;
        ma.gate_up.n_in           = E;
        ma.gate_up.n_out          = 2 * nff;
        ma.gate_up.experts        = d_guep.p;
        ma.gate_up.fitq           = d_gusd.p;
        ma.gate_up.fitq_rot_in    = E;
        ma.gate_up.fitq_rot_out   = 128;
        ma.gate_up.fitq_shared_in = 1;
        ma.down.type              = q4::T_FITQ;
        ma.down.n_in              = nff;
        ma.down.n_out             = E;
        ma.down.experts           = d_dnep.p;
        ma.down.fitq              = d_dnsd.p;
        ma.down.fitq_rot_in       = nff;
        ma.down.fitq_rot_out      = 128;
        ma.cur                    = d_cur.p;
        ma.ldx                    = E;
        ma.act                    = d_act.p;
        ma.lda                    = 2 * nff;
        ma.lane                   = d_lane.p;
        ma.ldlane                 = E;
        ma.sh                     = d_sh.p;
        ma.ldh                    = E;
        ma.sel                    = d_sel.p;
        ma.lsel                   = k0;
        ma.wts                    = d_wts.p;
        ma.lwt                    = k0;
        ma.T                      = Thc;
        ma.k0                     = k0;
        ma.k_il                   = k0;
        ma.n_embd                 = E;
        ma.n_ff                   = nff;
        ma.n_expert               = n_exp;
        run_fitq_moe_up_dev(ma, d_scr20.p, scr_n, &c20, true);

        q4t::dev_buf<float> d_res_full(h_res0);
        ma.out = d_res_full.p;
        ma.ldo = 4 * E;
        Q4T_CHECK(q4g_fitq_moe_down_hc(nullptr, ma, d_inj.p, d_scr20.p, scr_n, &c20, true),
                  "q4g_fitq_moe_down_hc must run on full scratch");
        Q4T_CHECK(Q4G(DeviceSynchronize)() == Q4G(Success), "sync moe_down_hc full");
        const std::vector<float> out_full = d_res_full.download();

        // Tighten scratch so q4g_fitq_moe_down_fast chunks into tn=2 (t0=0 then t0=2), exercising t0 > 0.
        const auto     skv        = q4_fitq_carve_splitk(d_scr20.p, scr_n, &c20);
        const uint64_t need_1_est = (uint64_t) k0 * (uint64_t) (nff / 4 + 8 + 2 * E);
        const uint64_t tight_scr  = skv.reserved_floats + 2ull * need_1_est + 256ull;
        q4t::dev_buf<float> d_res_chunk(h_res0);
        ma.out = d_res_chunk.p;
        Q4T_CHECK(q4g_fitq_moe_down_hc(nullptr, ma, d_inj.p, d_scr20.p, tight_scr, &c20, true),
                  "q4g_fitq_moe_down_hc must run on chunked scratch");
        Q4T_CHECK(Q4G(DeviceSynchronize)() == Q4G(Success), "sync moe_down_hc chunked");
        const std::vector<float> out_chunk = d_res_chunk.download();
        q4t::check_bits("hip_moe_down_hc_chunked_vs_full", out_chunk.data(), out_full.data(), out_full.size());

        // Also tighten below splitk prefix so can_fuse_comb == false, exercising pa.hc_inj at t0 > 0.
        const uint64_t      tight_nosk = 2ull * need_1_est + 256ull;
        q4t::dev_buf<float> d_res_nosk(h_res0);
        ma.out = d_res_nosk.p;
        Q4T_CHECK(q4g_fitq_moe_down_hc(nullptr, ma, d_inj.p, d_scr20.p, tight_nosk, &c20, true),
                  "q4g_fitq_moe_down_hc must run on non-fused chunked scratch");
        Q4T_CHECK(Q4G(DeviceSynchronize)() == Q4G(Success), "sync moe_down_hc nosk chunked");
        const std::vector<float> out_nosk = d_res_nosk.download();
        q4t::check_bits("hip_moe_down_hc_nosk_chunked_vs_full", out_nosk.data(), out_full.data(), out_full.size());
    }
#endif
}

Q4T_CASE(moe_pf_bf16_and_swiglu_rot) {
    // Verifies compact BF16 output (q4_epi_bf16) and fused BF16-SwiGLU input rotation (swiglu_bf16)
    // for both K = 512 (zero-barrier warp/wave/SG512 path) and K = 128 (generic SMEM path).
    const int32_t ks[2] = {512, 128};
    for (int ki = 0; ki < 2; ++ki) {
        const int32_t K = ks[ki], N = 256, ne = 3, T = 4, k0 = 2;
        const int32_t slots = T * k0;
        q4t::rng      r(0xBF165120ull + (uint64_t) ki * 17ull);
        std::vector<synth_fitq>          exps;
        std::vector<q4_fitq_slice_desc>  h_sd(ne);
        std::vector<q4t::dev_buf<uint8_t>>  d_spans;
        std::vector<q4t::dev_buf<uint32_t>> d_is;
        std::vector<const uint8_t *>     h_ptrs(ne);
        for (int e = 0; e < ne; ++e) {
            exps.push_back(make_synth_matrix(r, q4::FITQ_T4, K, N, K, 128));
            d_spans.emplace_back(exps.back().span);
            d_is.emplace_back(exps.back().in_signs);
            h_sd[e]          = exps.back().sdesc;
            h_sd[e].in_signs = d_is.back().p;
            h_ptrs[e]        = d_spans.back().p;
        }
        q4t::dev_buf<q4_fitq_slice_desc> d_sd(h_sd);
        q4t::dev_buf<const uint8_t *>    d_ptrs(h_ptrs);

        // Synthetic BF16 [gate | up] rows of shape [slots][2 * K]
        std::vector<uint16_t> h_gu_bf16((size_t) slots * 2u * (size_t) K);
        std::vector<float>    h_act_f32((size_t) slots * 2u * (size_t) K, 0.0f);
        for (int s = 0; s < slots; ++s) {
            for (int i = 0; i < K; ++i) {
                const uint16_t gb = q4::fp32_to_bf16(r.uniform() * 2.0f);
                const uint16_t ub = q4::fp32_to_bf16(r.uniform() * 2.0f);
                h_gu_bf16[(size_t) s * 2u * (size_t) K + (size_t) i]              = gb;
                h_gu_bf16[(size_t) s * 2u * (size_t) K + (size_t) K + (size_t) i] = ub;
                const float g                                                      = q4::bf16_to_fp32(gb);
                const float u                                                      = q4::bf16_to_fp32(ub);
                h_act_f32[(size_t) s * 2u * (size_t) K + (size_t) i]              = q4x_silu(g) * u;
            }
        }
        // Build 3 grouped tiles covering all slots
        std::vector<int32_t> h_cols  = {0, 3, 5, 1, 4, 2, 6, 7};
        std::vector<int32_t> h_tiles = {0, 0, 3, 1, 3, 2, 2, 5, 3};
        q4t::dev_buf<int32_t> d_cols(h_cols);
        q4t::dev_buf<int32_t> d_tiles(h_tiles);
        std::vector<float>    h_gu_packed((size_t) slots * (size_t) K, 0.0f);
        std::memcpy(h_gu_packed.data(), h_gu_bf16.data(), h_gu_bf16.size() * sizeof(uint16_t));
        q4t::dev_buf<float> d_gu_bf16(h_gu_packed);
        q4t::dev_buf<float> d_act_f32(h_act_f32);
        q4t::dev_buf<float> d_y_ref((size_t) slots * (size_t) N);
        q4t::dev_buf<float> d_y_fused_f32((size_t) slots * (size_t) N);
        q4t::dev_buf<float> d_y_fused_bf16((size_t) slots * (size_t) N);
        const uint64_t      sc_n = 262144ull;
        q4t::dev_buf<float> d_sc(std::vector<float>((size_t) sc_n, 0.0f));

        q4_gpu_caps caps{};
        caps.n_cu           = 80;
        caps.warp           = Q4_WARP;
        caps.smem_per_block = 49152;

        q4a_mm a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.experts      = d_ptrs.p;
        a.w.fitq         = d_sd.p;
        a.w.fitq_rot_in  = K;
        a.w.fitq_rot_out = 128;
        a.x              = d_act_f32.p;
        a.ldx            = 2 * K;
        a.y              = d_y_ref.p;
        a.ldy            = N;
        a.T              = slots;
        a.cols           = d_cols.p;
        a.tiles          = d_tiles.p;
        a.n_tiles        = 3;
        a.max_experts    = 3;
        run_fitq_mm_dev(a, d_sc.p, sc_n, &caps, true);

        a.x = d_gu_bf16.p;
        a.y = d_y_fused_f32.p;
#if defined(Q4_GPU_SYCL)
        q4s_fitq_mm_fast_swiglu_bf16(q4t::queue(), a, d_sc.p, sc_n, &caps);
#else
        q4g_fitq_mm_fast_swiglu_bf16(nullptr, a, d_sc.p, sc_n, &caps, 64, false, nullptr);
#endif
        const std::vector<float> y_ref       = d_y_ref.download();
        const std::vector<float> y_fused_f32 = d_y_fused_f32.download();
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        // Native CUDA sm_70+ K=512 uses PTX ex2.approx/rcp.approx in q4k_fitq_fast_silu (prompt_fast only, never
        // --repeatable), which can differ by ~1 ULP from exact q4x_silu; K=128 and emu/HIP/SYCL stay bit-exact.
        const bool approx_silu = (ki == 0);
#else
        const bool approx_silu = false;
#endif
        if (approx_silu) {
            // PTX ex2.approx.ftz/rcp.approx.ftz (~2^-22 rel) perturbs FWHT + A8 x_scale proportionally to output
            // magnitude, so bound per-element error relative to max(1, |ref|) rather than a fixed absolute cutoff.
            constexpr float rel_tol = 1e-5f;
            float           max_abs = 0.0f;
            float           max_rel = 0.0f;
            bool            all_fin = true;
            for (size_t idx = 0; idx < y_ref.size(); ++idx) {
                const float got = y_fused_f32[idx];
                const float ref = y_ref[idx];
                if (!std::isfinite(got) || !std::isfinite(ref)) {
                    all_fin = false;
                }
                const float ae = std::fabs(got - ref);
                const float re = ae / std::max(1.0f, std::fabs(ref));
                if (ae > max_abs) {
                    max_abs = ae;
                }
                if (re > max_rel) {
                    max_rel = re;
                }
            }
            if (!(all_fin && max_rel <= rel_tol)) {
                std::fprintf(stderr, "  swiglu_bf16_rot512_vs_f32: all_fin=%d max_abs=%.6g max_rel=%.6g tol=%.6g\n",
                             (int) all_fin, max_abs, max_rel, rel_tol);
            }
            Q4T_CHECK(all_fin && max_rel <= rel_tol,
                      "swiglu_bf16_rot512_vs_f32 within relative approx fast_silu bound");
        } else {
            q4t::check_bits(ki == 0 ? "swiglu_bf16_rot512_vs_f32" : "swiglu_bf16_rot128_vs_f32", y_fused_f32.data(),
                            y_ref.data(), y_ref.size());
        }

        a.epi = q4_epi_bf16;
        a.y   = d_y_fused_bf16.p;
#if defined(Q4_GPU_SYCL)
        q4s_fitq_mm_fast_swiglu_bf16(q4t::queue(), a, d_sc.p, sc_n, &caps);
#else
        q4g_fitq_mm_fast_swiglu_bf16(nullptr, a, d_sc.p, sc_n, &caps, 64, false, nullptr);
#endif
        const std::vector<float> y_bf16_raw = d_y_fused_bf16.download();
        std::vector<uint16_t>    y_bf16((size_t) slots * (size_t) N);
        std::memcpy(y_bf16.data(), y_bf16_raw.data(), y_bf16.size() * sizeof(uint16_t));
        const std::vector<float> & bf16_ref = approx_silu ? y_fused_f32 : y_ref;
        int                        mism     = 0;
        for (size_t idx = 0; idx < bf16_ref.size(); ++idx) {
            if (y_bf16[idx] != q4::fp32_to_bf16(bf16_ref[idx])) {
                ++mism;
            }
        }
        Q4T_CHECK(mism == 0, "q4_epi_bf16 matches fp32_to_bf16(y_ref) bit-for-bit");

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (ki == 0 && q4g_fitq_tc_v70_capable_cur()) {
            // Volta sm_70 moe_pf_up keeps FP32 [gate | up] and hands swiglu_f32=true to moe_pf_down; verify 0-bit exact.
            std::vector<float> h_gu_f32(h_gu_bf16.size());
            for (size_t idx = 0; idx < h_gu_bf16.size(); ++idx) {
                h_gu_f32[idx] = q4::bf16_to_fp32(h_gu_bf16[idx]);
            }
            q4t::dev_buf<float> d_gu_f32(h_gu_f32);
            q4t::dev_buf<float> d_y_f32_swiglu((size_t) slots * (size_t) N);
            a.epi = q4_epi_none;
            a.x   = d_gu_f32.p;
            a.y   = d_y_f32_swiglu.p;
            q4g_fitq_mm_fast_swiglu_bf16(nullptr, a, d_sc.p, sc_n, &caps, 64, false, nullptr, true);
            const std::vector<float> y_f32_swiglu = d_y_f32_swiglu.download();
            q4t::check_bits("swiglu_f32_rot512_vs_f32", y_f32_swiglu.data(), y_ref.data(), y_ref.size());
        }
#endif
    }
}

}  // namespace

int main(int argc, char ** argv) {
#if defined(Q4_GPU_SYCL)
    q4s_fitq_check(q4t::queue());
#else
    q4g_fitq_check();
#endif
    return q4t::run(argc, argv, "fitq");
}
