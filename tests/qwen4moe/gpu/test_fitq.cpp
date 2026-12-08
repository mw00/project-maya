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

#    if Q4K_FITQ_IMMA_HOST_ENABLED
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

Q4T_CASE(imma_cpu_int_ref_all_codes_and_shapes) {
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
        run_fitq_mm_dev(a, d_scr.p, 262144ull, &c_dp4a, true);
        const std::vector<float> y_dp4a = d_y_dp4a.download();

        q4_gpu_caps c36{};
        c36.n_cu           = 36;
        c36.smem_per_block = 49152;
        c36.smem_optin     = 49152;
        c36.l2_bytes       = 4u << 20;
        c36.has_sm80_mma   = true;
        a.y                = d_y_36.p;
        run_fitq_mm_dev(a, d_scr.p, 262144ull, &c36, true);
        const std::vector<float> y_36 = d_y_36.download();

        q4_gpu_caps c170   = c36;
        c170.n_cu          = 170;
        c170.l2_bytes      = 96u << 20;
        a.y                = d_y_170.p;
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

Q4T_CASE(imma_moe_verify_grouped_and_unit_override) {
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
    gm.y                = d_gy_dp.p;
    run_fitq_mm_dev(gm, d_scr.p, 524288ull, &c_dp4a, true);
    gm.y                = d_gy_im.p;
    run_fitq_mm_dev(gm, d_scr.p, 524288ull, &c170, true);
    const std::vector<float> gy_dp = d_gy_dp.download();
    const std::vector<float> gy_im = d_gy_im.download();
    q4t::check_bits("imma_grouped_prefill_vs_dp4a", gy_im.data(), gy_dp.data(), gy_dp.size());

    // Planner sanity across n_cu = 36, 80, 170 + real plan-divergence unit-count override proof (36 vs 170)
    const int cus[] = {36, 80, 170};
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
    // 1) Normal start-up self-check must pass on all variants (decode, verify, grouped MoE, gemm64, gemm128, all 8 codes).
    Q4T_CHECK(q4g_fitq_imma_run_selfcheck(false, true), "start-up IMMA self-check must pass");
    q4_gpu_caps caps{};
    caps.n_cu           = 80;
    caps.smem_per_block = 49152;
    caps.smem_optin     = 49152;
    caps.has_sm80_mma   = true;
    Q4T_CHECK(q4g_fitq_has_imma(nullptr, &caps), "IMMA enabled after self-check pass");

    // 2) Fault-injected self-check must detect a 1-bit mismatch and disable IMMA (falling back cleanly to shared path).
    Q4T_CHECK(!q4g_fitq_imma_run_selfcheck(true, false), "fault-injected self-check must detect 1-bit mismatch");
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    {
        auto &                      cache = q4g_fitq_imma_sc_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        cache.state[dev] = 1;  // simulate failed self-check
    }
    Q4T_CHECK(!q4g_fitq_has_imma(nullptr, &caps), "failed self-check must disable IMMA and fall back");

    // Restore passed state for any subsequent tests
    {
        auto &                      cache = q4g_fitq_imma_sc_cache();
        std::lock_guard<std::mutex> lk(cache.mu);
        cache.state[dev] = 2;
    }
}
#    endif
#endif

}  // namespace

int main(int argc, char ** argv) {
#if defined(Q4_GPU_SYCL)
    q4s_fitq_check(q4t::queue());
#else
    q4g_fitq_check();
#endif
    return q4t::run(argc, argv, "fitq");
}
