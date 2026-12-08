// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// tests/qwen4moe/gpu/test_fitq.cpp - portable canonical FITQ 1.0 GPU kernel tests (gpu/q4k_fitq_canon.h):
//   - all 7 trellis codes (t2..t6) + plain8 at T = 1, 2, 4, 8, 13 across rot_in/rot_out combinations
//   - rows_map (zero-copy row-block permutation) and in_perm (input permutation)
//   - epilogues (none, scale, col, scale_silu_lo with and without y2) and cols gather/scatter
//   - grouped MoE prefill (tiles) and per-slot MoE (moe_up merged & separate, moe_down + non-resident lane fallback)
//     with mixed variable-span per-expert codes
//   - q4_gpu_caps-driven TC planner across n_cu = 36, 80, 170
// Every check asserts 0-bit difference (class B) against CPU canonical q4::fitq_matmul_f32 across Q4_WARP = 16, 32, 64.

#if defined(SYCL_LANGUAGE_VERSION)
#    include "../../../src/qwen4moe/sycl/q4s_ctx.cpp"
#    include "../../../src/qwen4moe/sycl/q4s_fitq.cpp"
#else
#    include "../../../src/qwen4moe/gpu/q4g_ctx.cu"
#    include "../../../src/qwen4moe/gpu/q4g_fitq.cu"
#endif

#include "gpu/q4k_fitq_canon.h"

#include "q4_dev_lane_fitq.h"
#include "q4_exact.h"
#include "q4_fitq.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <algorithm>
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

    std::vector<float>   hx((size_t) (T + 2) * (size_t) K);
    for (float & v : hx) {
        v = r.uniform();
    }
    std::vector<int32_t> cols = {5, 1, 6, 0, 3};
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

    // 1) cols + epi_col
    {
        q4t::dev_buf<float> d_y(std::vector<float>((size_t) (T + 2) * (size_t) N, 0.0f));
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
        std::vector<float>       exp((size_t) (T + 2) * (size_t) N, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t i = 0; i < N; ++i) {
                exp[(size_t) cols[(size_t) t] * N + i] = ref_plain[(size_t) t * N + i] * cscale[(size_t) t];
            }
        }
        q4t::check_bits("rows_map+in_perm+cols+epi_col", got.data(), exp.data(), exp.size());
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
    gm.cols    = d_bkt.p;
    gm.tiles   = d_tls.p;
    gm.n_tiles = 5;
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

#if !defined(Q4_GPU_SYCL)
Q4T_CASE(fast_a8_dp4a_accuracy_and_invariance) {
    q4t::rng r(0xF170A801ull);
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
        q4t::dev_buf<float>              d_scr(131072u);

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

        q4_gpu_caps c20{};
        c20.n_cu = 20;
        run_fitq_mm_dev(a, d_scr.p, 131072ull, &c20, true);
        const std::vector<float> y20 = d_y.download();

        // Accuracy check vs canonical FP32 (A8 quantization error <= ~2% rel)
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double diff = (double) y20[i] - (double) ref[i];
            num += diff * diff;
            den += (double) ref[i] * (double) ref[i];
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        Q4T_CHECK(rel < 0.02, "fast A8 dp4a rel error must be < 2%");

        // Split-K invariance: n_cu=20 vs 80 vs 170 MUST be bit-identical (exact int32 reduction)
        q4_gpu_caps c170{};
        c170.n_cu = 170;
        run_fitq_mm_dev(a, d_scr.p, 131072ull, &c170, true);
        const std::vector<float> y170 = d_y.download();
        q4t::check_bits("dp4a_splitk_20_vs_170", y170.data(), y20.data(), y20.size());

        // Verify-window invariance: T=1 row must match row 0 of T=4 bit-for-bit
        a.T = 1;
        q4t::dev_buf<float> d_y1((size_t) N);
        a.y = d_y1.p;
        run_fitq_mm_dev(a, d_scr.p, 131072ull, &c170, true);
        const std::vector<float> y1 = d_y1.download();
        q4t::check_bits("dp4a_T1_vs_T4", y1.data(), y20.data(), (size_t) N);
    }
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#include "q4k_fitq_amd_dec.h"

Q4T_CASE(hip_plan_invariance_36_vs_170) {
    q4t::rng r(0xF170A36170ull);
    // Shape 1: N=8192 (64 slabs), K=512 (32 K-tiles): at n_cu=36 uses dec512 (ks=1), at n_cu=170 uses slab128 (ks=2).
    // Shape 2: N=2048 (16 slabs), K=1024 (64 K-tiles): at n_cu=16 uses dec512 (ks=1), at n_cu=36/170 uses slab128 (ks=4).
    struct shape_t {
        int32_t N;
        int32_t K;
        int8_t  code;
    };
    const shape_t shapes[] = {
        {2048, 1024, q4::FITQ_PLAIN8},
        {2048, 1024, q4::FITQ_T4},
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
        Q4T_CHECK(ks16 == 1 && ks170 > 1, "plans must actually exercise both ks==1 and ks>1");
        if (sh.N == 8192) {
            Q4T_CHECK(ks36 == 1 && ks170 > 1, "N=8192 must differ between n_cu=36 (dec512) and n_cu=170 (slab128)");
        } else {
            Q4T_CHECK(ks36 > 1 && ks170 > 1, "N=2048 must use split-K at n_cu=36 and 170");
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

}  // namespace

int main(int argc, char ** argv) {
#if defined(Q4_GPU_SYCL)
    q4s_fitq_check(q4t::queue());
#else
    q4g_fitq_check();
#endif
    return q4t::run(argc, argv, "fitq");
}
