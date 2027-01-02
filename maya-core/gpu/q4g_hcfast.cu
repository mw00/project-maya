// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// gpu/q4g_hcfast.cu - CUDA / HIP / emulation entry points and launchers for fast RMSNorm, fused HC combine +
// RMSNorm, and coalesced Q4_K HC up-mix (gpu/q4k_hcfast.h).
//
#include "q4k_hcfast.h"

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_norm_fast_entry(const q4a_norm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_norm_fast<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine_norm_entry(const q4a_hc_combine c, const q4a_norm n,
                                                               uint16_t * x16, int32_t ldk, bool one_wg_per_tok) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine_norm<NT>(q4_item(), lds, c, n, x16, ldk, one_wg_per_tok);
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(256) q4k_hc_norm_down_inj_i8g128_entry(const q4a_hc_ndi a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_norm_down_inj_i8g128<TC>(q4_item(), lds, a);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_hc_up_mix_i8g128_recomp_entry(const q4a_hc_mix a, const float * res, const float * nw, int32_t w_groups,
                                      const float * rstd) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_i8g128_body<NT, TC, true>(q4_item(), lds, a, res, nw, w_groups, rstd);
}
#endif

template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_q4k_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_q4k<NT, TC>(q4_item(), lds, a);
}

template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_bf16_v2_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_bf16_v2<NT, TC>(q4_item(), lds, a);
}

template <int NT, int TC> __global__ void Q4_CUDA_LB(NT, 2) q4k_hc_up_mix_i8g128_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_i8g128<NT, TC>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_i8g128_mr2_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_i8g128_mr2<NT, TC>(q4_item(), lds, a);
}
#endif

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_norm_fast_v2_entry(const q4a_norm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_norm_fast_v2<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine_norm_v2_entry(const q4a_hc_combine c, const q4a_norm n,
                                                                  uint16_t * x16, int32_t ldk, bool skip_xn,
                                                                  int32_t res_in_fmt, int32_t res_out_fmt,
                                                                  bool blk_bf16) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine_norm_v2<NT>(q4_item(), lds, c, n, x16, ldk, skip_xn, res_in_fmt, res_out_fmt, blk_bf16);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_comb_hc_norm_v2_entry(const q4a_fb comb, const q4a_hc_combine c,
                                                                   const q4a_norm n, uint16_t * x16, int32_t ldk,
                                                                   bool skip_xn, int32_t res_in_fmt,
                                                                   int32_t res_out_fmt) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_comb_hc_norm_v2<NT>(q4_item(), lds, comb, c, n, x16, ldk, skip_xn, res_in_fmt, res_out_fmt);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_res16_to_f32_entry(float * res, int32_t ldr, int32_t T, int32_t E, int32_t hc, int32_t in_fmt) {
    q4k_res16_to_f32<NT>(q4_item(), res, ldr, T, E, hc, in_fmt);
}
#endif

#if defined(Q4_GPU_CUDA)
template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_q4k_hw16_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_q4k_hw16<NT, TC>(q4_item(), lds, a);
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine_norm_bf16_only_entry(const q4a_hc_combine c, const q4a_norm n,
                                                                         uint16_t * x16, int32_t ldk) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine_norm_bf16_only<NT>(q4_item(), lds, c, n, x16, ldk);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_bf16_to_f32_rows_entry(const uint16_t * src, int32_t lds16, float * dst,
                                                                int32_t T, int32_t cols) {
    q4k_bf16_to_f32_rows<NT>(q4_item(), src, lds16, dst, T, cols);
}
#endif

void q4g_norm_fast(q4g_stream_t s, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    auto * k = &q4k_norm_fast_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.rows, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 16u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_combine_norm(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n,
                         uint16_t * x16, int32_t ldk, bool kernels2) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    auto *         k              = &q4k_hc_combine_norm_entry<q4k_hcfast_nt>;
    const bool     one_wg_per_tok = kernels2 && c.hc == 4 && c.T > 8;
    const unsigned gx             = one_wg_per_tok ? (unsigned) c.T : (unsigned) n.rows;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 16u * sizeof(float), s, c, n, x16, ldk,
              one_wg_per_tok);
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_hc_norm_down_inj_i8g128(q4g_stream_t s, const q4a_norm & n, const q4a_mm & down, const q4a_mm & inj,
                                 float * rstd_out) {
    const int    tc    = down.T <= 1 ? 1 : (down.T <= 2 ? 2 : (down.T <= 4 ? 4 : 8));
    const int    s0    = (down.w.n_out + 1) / 2;
    const int    s1    = (inj.w.data != nullptr && inj.w.n_out > 0) ? ((inj.w.n_out + 1) / 2) : 0;
    const size_t chunk = (tc == 8) ? 1024u : 2048u;
    const size_t lds   = (16u + (size_t) tc * chunk) * sizeof(float);
    q4a_hc_ndi   arg{};
    arg.res      = n.x;
    arg.nw       = n.w;
    arg.rstd_out = rstd_out;
    arg.w_down   = down.w.data;
    arg.w_inj    = s1 > 0 ? inj.w.data : nullptr;
    arg.y_down   = down.y;
    arg.y_inj    = s1 > 0 ? inj.y : nullptr;
    arg.rb_down  = down.w.row_bytes;
    arg.rb_inj   = s1 > 0 ? inj.w.row_bytes : 0u;
    arg.n_down   = down.w.n_out;
    arg.n_inj    = s1 > 0 ? inj.w.n_out : 0;
    arg.ld_down  = down.ldy;
    arg.ld_inj   = s1 > 0 ? inj.ldy : 0;
    arg.w_groups = n.w_groups > 0 ? n.w_groups : 1;
    arg.T        = down.T;
    arg.s0       = s0;
    arg.eps      = n.eps;
    arg.alpha    = down.alpha;
    void (*k)(const q4a_hc_ndi) = nullptr;
    switch (tc) {
        case 1: k = &q4k_hc_norm_down_inj_i8g128_entry<1>; break;
        case 2: k = &q4k_hc_norm_down_inj_i8g128_entry<2>; break;
        case 4: k = &q4k_hc_norm_down_inj_i8g128_entry<4>; break;
        default: k = &q4k_hc_norm_down_inj_i8g128_entry<8>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1), 1u, 1u), dim3(256u), lds, s, arg);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_up_mix_i8g128_recomp(q4g_stream_t s, const q4a_hc_mix & a, const float * res, const float * nw,
                                 int32_t w_groups, const float * rstd, int n_cu) {
    const int    tc   = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const int    g256 = (a.n_embd + 7) / 8;
    const int    nt   = (n_cu > 0 && g256 < 2 * n_cu) ? 128 : 256;
    const int    epb  = nt / 32;
    const int    gx   = (a.n_embd + epb - 1) / epb;
    const size_t lds  = (size_t) tc * (size_t) q4_i8g128_row_bytes(a.w_up.n_in);
    void (*k)(const q4a_hc_mix, const float *, const float *, int32_t, const float *) = nullptr;
#define Q4_HC_I8R_PICK(TC)                                                                                     \
    k = (nt == 128) ? &q4k_hc_up_mix_i8g128_recomp_entry<128, TC> : &q4k_hc_up_mix_i8g128_recomp_entry<256, TC>;
    switch (tc) {
        case 1: Q4_HC_I8R_PICK(1); break;
        case 2: Q4_HC_I8R_PICK(2); break;
        case 4: Q4_HC_I8R_PICK(4); break;
        default: Q4_HC_I8R_PICK(8); break;
    }
#undef Q4_HC_I8R_PICK
    Q4_LAUNCH(k, dim3((unsigned) gx, 1u, 1u), dim3((unsigned) nt), lds, s, a, res, nw, w_groups > 0 ? w_groups : 1,
              rstd);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_hc_up_mix_q4k(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int tc = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
#if defined(Q4_GPU_HIP)
    const unsigned gx  = (unsigned) ((a.n_embd + 31) / 32);
    const size_t   lds = 0u;
#else
#if defined(Q4_GPU_CUDA)
    if (tc == 1) {
        constexpr int  nt = 128;
        const unsigned gx = (unsigned) ((a.n_embd + 7) / 8);
        auto *         k  = &q4k_hc_up_mix_q4k_hw16_entry<nt, 1>;
        Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) nt), 0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    const unsigned gx  = (unsigned) ((a.n_embd + 7) / 8);
    const size_t   lds = (size_t) (tc * 256 + 16 * tc * a.hc) * sizeof(float);
#endif
    void (*k)(const q4a_hc_mix) = tc == 1 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 1>
                                : tc == 2 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 2>
                                : tc == 4 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 4>
                                          : &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 8>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_up_mix_bf16_v2(q4g_stream_t s, const q4a_hc_mix & a, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n_cu;
    throw q4::error("hc_up_mix_bf16_v2: requires sub-group width >= 32");
#else
    q4a_check_hc_mix(a);
    const int    tc   = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const int    g256 = (a.n_embd + 7) / 8;
    const int    nt   = (n_cu > 0 && g256 < 2 * n_cu) ? 128 : 256;
    const int    epb  = nt / 32;
    const int    gx   = (a.n_embd + epb - 1) / epb;
    const size_t lds  = (size_t) tc * (a.w_up.n_in == 256 ? 288u : 72u) * sizeof(float);
    void (*k)(const q4a_hc_mix) = nullptr;
#define Q4_HC_BF16V2_PICK(TC)                                                                       \
    k = (nt == 128) ? &q4k_hc_up_mix_bf16_v2_entry<128, TC> : &q4k_hc_up_mix_bf16_v2_entry<256, TC>;
    switch (tc) {
        case 1: Q4_HC_BF16V2_PICK(1); break;
        case 2: Q4_HC_BF16V2_PICK(2); break;
        case 4: Q4_HC_BF16V2_PICK(4); break;
        default: Q4_HC_BF16V2_PICK(8); break;
    }
#undef Q4_HC_BF16V2_PICK
    Q4_LAUNCH(k, dim3((unsigned) gx, 1u, 1u), dim3((unsigned) nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_hc_up_mix_i8g128(q4g_stream_t s, const q4a_hc_mix & a, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n_cu;
    throw q4::error("hc_up_mix_i8g128: requires sub-group width >= 32");
#else
    if (a.w_up.type != q4::T_I8G128 || a.w_up.n_in <= 0 || (a.w_up.n_in % 128) != 0 ||
        a.w_up.row_bytes != q4_i8g128_row_bytes(a.w_up.n_in) || a.w_up.data == nullptr || a.T < 1 || a.T > 8 ||
        a.hc != 4 || a.n_embd <= 0 || a.w_up.n_out != 4 * a.n_embd || a.lo == nullptr || a.xn == nullptr ||
        a.mixed == nullptr) {
        throw q4::error("hc_up_mix_i8g128: invalid T_I8G128 launch arguments");
    }
    const int    tc   = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const int    g256 = (a.n_embd + 7) / 8;
    const int    nt   = (n_cu > 0 && g256 < 2 * n_cu) ? 128 : 256;
    const int    epb  = nt / 32;
    const int    gx   = (a.n_embd + epb - 1) / epb;
    const size_t lds  = (size_t) tc * (size_t) q4_i8g128_row_bytes(a.w_up.n_in);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a.w_up.n_in == 256 && nt == 256 && n_cu > 0 && (gx / 2) >= n_cu) {
        const int gx256  = (a.n_embd + 15) / 16;
        const int nt2    = (gx256 < 2 * n_cu) ? 128 : 256;
        const int gx2    = (nt2 == 128) ? ((a.n_embd + 7) / 8) : gx256;
        void (*k2)(const q4a_hc_mix) = nullptr;
        if (nt2 == 128) {
            switch (tc) {
                case 1: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<128, 1>; break;
                case 2: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<128, 2>; break;
                case 4: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<128, 4>; break;
                default: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<128, 8>; break;
            }
        } else {
            switch (tc) {
                case 1: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<256, 1>; break;
                case 2: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<256, 2>; break;
                case 4: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<256, 4>; break;
                default: k2 = &q4k_hc_up_mix_i8g128_mr2_entry<256, 8>; break;
            }
        }
        Q4_LAUNCH(k2, dim3((unsigned) gx2, 1u, 1u), dim3((unsigned) nt2), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    void (*k)(const q4a_hc_mix) = nullptr;
#define Q4_HC_I8_PICK(TC)                                                                          \
    k = (nt == 128) ? &q4k_hc_up_mix_i8g128_entry<128, TC> : &q4k_hc_up_mix_i8g128_entry<256, TC>;
    switch (tc) {
        case 1: Q4_HC_I8_PICK(1); break;
        case 2: Q4_HC_I8_PICK(2); break;
        case 4: Q4_HC_I8_PICK(4); break;
        default: Q4_HC_I8_PICK(8); break;
    }
#undef Q4_HC_I8_PICK
    Q4_LAUNCH(k, dim3((unsigned) gx, 1u, 1u), dim3((unsigned) nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

#if defined(Q4_GPU_CUDA)
// 16 output elements per 256-thread block (one half-warp per output element, looping over all 4 streams).
// Keeps the 256-element low-rank vector in registers across all 4 streams, eliminates weight shared-memory staging
// and the second barrier, and coalesces output writes across the 16 half-warps.
template <uint32_t Type>
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_hc_mix_rank256_entry(const q4a_hc_mix a) {
    using D = q4d<Type>;
    constexpr int bytes = 256 / D::QK * D::BYTES;
    Q4_DYNAMIC_SMEM(float, xs);
    const q4_item it;
    const int tid  = it.tid();
    const int hw   = tid >> 4;
    const int lane = tid & 15;
    const int row  = it.bx() * 8 + hw;
    const int t    = it.by();

    xs[tid + (tid >> 4)]                 = a.lo[(int64_t) t * a.ldl + tid];
    xs[(tid + 128) + ((tid + 128) >> 4)] = a.lo[(int64_t) t * a.ldl + tid + 128];
    q4_sync(it);

    if (row >= a.n_embd) {
        return;
    }

    float x[16];
    const int xbase = 16 * lane;
    Q4_UNROLL
    for (int i = 0; i < 16; ++i) {
        const int idx = xbase + i;
        x[i]          = xs[idx + (idx >> 4)];
    }

    float sum = 0.0f;
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        const uint8_t * w = a.w_up.data + ((uint64_t) s * a.n_embd + row) * bytes;
        float acc = 0.0f;
        if constexpr (Type == q4::T_Q6_K) {
            const uint16_t * w16 = reinterpret_cast<const uint16_t *>(w);
            const float      d   = q4d_f16(w16[104]);
            const float      ds  = d * (float) (int) (int8_t) w[192 + lane];
            const int        h   = lane >> 3;
            const int        qq  = (lane >> 1) & 3;
            const int        hi  = lane & 1;
            const uint16_t * qlp = w16 + 32 * h + ((qq & 1) << 4) + hi * 8;
            const uint16_t * qhp = w16 + 64 + 16 * h + hi * 8;
            const int        ns  = (qq >> 1) << 2;
            const int        hs  = 2 * qq;
            float            iacc = 0.0f;
            Q4_UNROLL
            for (int p = 0; p < 8; ++p) {
                const uint32_t qlw = qlp[p];
                const uint32_t qhw = qhp[p];
                const uint32_t lo0 = (qlw >> ns) & 15u;
                const uint32_t hi0 = (qhw >> hs) & 3u;
                const float    v0  = (float) ((int) (lo0 | (hi0 << 4)) - 32);
                const uint32_t lo1 = (qlw >> (8 + ns)) & 15u;
                const uint32_t hi1 = (qhw >> (8 + hs)) & 3u;
                const float    v1  = (float) ((int) (lo1 | (hi1 << 4)) - 32);
                iacc               = q4_fma(v0, x[2 * p], iacc);
                iacc               = q4_fma(v1, x[2 * p + 1], iacc);
            }
            acc = ds * iacc;
        } else {
            const int        blk = lane >> 1;
            const int        hi  = lane & 1;
            const uint8_t *  bp  = w + blk * 34;
            const float      d   = q4d_f16(q4d_le16(bp));
            const uint16_t * qsp = reinterpret_cast<const uint16_t *>(bp + 2 + hi * 16);
            float            iacc = 0.0f;
            Q4_UNROLL
            for (int p = 0; p < 8; ++p) {
                const uint16_t qw = qsp[p];
                const float    v0 = (float) (int) (int8_t) (qw & 0xffu);
                const float    v1 = (float) (int) (int8_t) (qw >> 8);
                iacc              = q4_fma(v0, x[2 * p], iacc);
                iacc              = q4_fma(v1, x[2 * p + 1], iacc);
            }
            acc = d * iacc;
        }
        const float gate = q4_sum16(it, acc) * a.w_up.scale;
        if (lane == 0) {
            sum += a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + row] * (1.0f / (1.0f + __expf(-gate)));
        }
    }
    if (lane == 0) {
        a.mixed[(int64_t) t * a.ldm + row] = sum * 0.25f;
    }
}

void q4g_hc_mix_rank256(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    auto * k = a.w_up.type == q4::T_Q6_K ? &q4k_hc_mix_rank256_entry<q4::T_Q6_K>
                                         : &q4k_hc_mix_rank256_entry<q4::T_Q8_0>;
    Q4_LAUNCH(k, dim3((a.n_embd + 7) / 8, a.T), dim3(128), (256u + 16u) * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_norm_fast_v2(q4g_stream_t s, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    auto * k = &q4k_norm_fast_v2_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.rows, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 16u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_combine_norm_v2(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n,
                            uint16_t * x16, int32_t ldk, bool skip_xn, int32_t res_in_fmt, int32_t res_out_fmt,
                            bool blk_bf16) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    auto * k = &q4k_hc_combine_norm_v2_entry<q4k_hcfast_nt>;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool     one_tok = (c.hc == 4 && c.T > 8 && x16 != nullptr && ldk > 0);
    const unsigned gx      = one_tok ? (unsigned) c.T : (unsigned) n.rows;
    const size_t   lds     = (one_tok ? 64u : 16u) * sizeof(float);
#else
    const unsigned gx      = (c.hc == 4 && c.T > 8) ? (unsigned) c.T : (unsigned) n.rows;
    const size_t   lds     = 16u * sizeof(float);
#endif
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), lds, s, c, n, x16, ldk, skip_xn, res_in_fmt,
              res_out_fmt, blk_bf16);
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
void q4g_moe_comb_hc_norm_v2(q4g_stream_t s, const q4a_fb & comb, const q4a_hc_combine & c, const q4a_norm & n,
                             uint16_t * x16, int32_t ldk, bool skip_xn, int32_t res_in_fmt, int32_t res_out_fmt) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    auto * k = &q4k_moe_comb_hc_norm_v2_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) c.T, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 64u * sizeof(float), s, comb, c, n, x16,
              ldk, skip_xn, res_in_fmt, res_out_fmt);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_res16_to_f32(q4g_stream_t s, float * res, int32_t ldr, int32_t T, int32_t E, int32_t hc, int32_t in_fmt) {
    if (res == nullptr || T <= 0 || E <= 0 || hc <= 0 || in_fmt <= 0) {
        return;
    }
    auto * k = &q4k_res16_to_f32_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) T, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 0, s, res, ldr, T, E, hc, in_fmt);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_hc_combine_norm_bf16_only(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n, uint16_t * x16,
                                   int32_t ldk) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    auto * k = &q4k_hc_combine_norm_bf16_only_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) c.T, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 64u * sizeof(float), s, c, n, x16, ldk);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_bf16_to_f32_rows(q4g_stream_t s, const uint16_t * src, int32_t lds16, float * dst, int32_t T, int32_t cols) {
    if (T <= 0 || cols <= 0) {
        return;
    }
    auto * k = &q4k_bf16_to_f32_rows_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) T, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 0u, s, src, lds16, dst, T, cols);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

template <int NT, bool IS_F32 = false> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_bf16_row1_pf_entry(const q4a_mm a) {
    q4k_bf16_row1_pf<NT, IS_F32>(q4_item(), a);
}

void q4g_bf16_row1_pf(q4g_stream_t s, const q4a_mm & a) {
    if (a.T <= 0 || a.w.n_out != 1 || a.w.n_in <= 0 || (a.w.n_in & 3) != 0 || a.w.type != q4::T_BF16 ||
        a.w.data == nullptr || a.x == nullptr || a.y == nullptr) {
        throw q4::error("q4g_bf16_row1_pf: invalid arguments");
    }
    const unsigned gx = (unsigned) ((a.T + 15) / 16);
    auto *         k  = &q4k_bf16_row1_pf_entry<q4k_hcfast_nt, false>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_f32_row1_pf(q4g_stream_t s, const q4a_mm & a) {
    if (a.T <= 0 || a.w.n_out != 1 || a.w.n_in <= 0 || (a.w.n_in & 3) != 0 || a.w.type != q4::T_F32 ||
        a.w.data == nullptr || a.x == nullptr || a.y == nullptr) {
        throw q4::error("q4g_f32_row1_pf: invalid arguments");
    }
    const unsigned gx = (unsigned) ((a.T + 15) / 16);
    auto *         k  = &q4k_bf16_row1_pf_entry<q4k_hcfast_nt, true>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hcfast_check() {
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_hc_mix_rank256_entry<q4::T_Q6_K>, 128, "q4k_hc_mix_rank256<Q6_K>");
    q4g_check_kernel(&q4k_hc_mix_rank256_entry<q4::T_Q8_0>, 128, "q4k_hc_mix_rank256<Q8_0>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_hw16_entry<128, 1>, 128, "q4k_hc_up_mix_q4k_hw16<128, 1>");
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_hc_combine_norm_bf16_only_entry<q4k_hcfast_nt>, q4k_hcfast_nt,
                     "q4k_hc_combine_norm_bf16_only<256>");
    q4g_check_kernel(&q4k_bf16_to_f32_rows_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_bf16_to_f32_rows<256>");
#endif
    q4g_check_kernel(&q4k_norm_fast_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_norm_fast<256>");
    q4g_check_kernel(&q4k_hc_combine_norm_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_hc_combine_norm<256>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 1>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 2>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 4>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 8>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 8>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<128, 1>, 128, "q4k_hc_up_mix_bf16_v2<128, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<128, 2>, 128, "q4k_hc_up_mix_bf16_v2<128, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<128, 4>, 128, "q4k_hc_up_mix_bf16_v2<128, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<128, 8>, 128, "q4k_hc_up_mix_bf16_v2<128, 8>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<256, 1>, 256, "q4k_hc_up_mix_bf16_v2<256, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<256, 2>, 256, "q4k_hc_up_mix_bf16_v2<256, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<256, 4>, 256, "q4k_hc_up_mix_bf16_v2<256, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_bf16_v2_entry<256, 8>, 256, "q4k_hc_up_mix_bf16_v2<256, 8>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<128, 1>, 128, "q4k_hc_up_mix_i8g128<128, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<128, 2>, 128, "q4k_hc_up_mix_i8g128<128, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<128, 4>, 128, "q4k_hc_up_mix_i8g128<128, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<128, 8>, 128, "q4k_hc_up_mix_i8g128<128, 8>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<256, 1>, 256, "q4k_hc_up_mix_i8g128<256, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<256, 2>, 256, "q4k_hc_up_mix_i8g128<256, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<256, 4>, 256, "q4k_hc_up_mix_i8g128<256, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_entry<256, 8>, 256, "q4k_hc_up_mix_i8g128<256, 8>");
    q4g_check_kernel(&q4k_norm_fast_v2_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_norm_fast_v2<256>");
    q4g_check_kernel(&q4k_hc_combine_norm_v2_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_hc_combine_norm_v2<256>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_moe_comb_hc_norm_v2_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_moe_comb_hc_norm_v2<256>");
    q4g_check_kernel(&q4k_res16_to_f32_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_res16_to_f32<256>");
#endif
    q4g_check_kernel(&q4k_bf16_row1_pf_entry<q4k_hcfast_nt, false>, q4k_hcfast_nt, "q4k_bf16_row1_pf<256>");
    q4g_check_kernel(&q4k_bf16_row1_pf_entry<q4k_hcfast_nt, true>, q4k_hcfast_nt, "q4k_f32_row1_pf<256>");
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_hc_norm_down_inj_i8g128_entry<1>, 256, "q4k_hc_norm_down_inj_i8g128<1>");
    q4g_check_kernel(&q4k_hc_norm_down_inj_i8g128_entry<2>, 256, "q4k_hc_norm_down_inj_i8g128<2>");
    q4g_check_kernel(&q4k_hc_norm_down_inj_i8g128_entry<4>, 256, "q4k_hc_norm_down_inj_i8g128<4>");
    q4g_check_kernel(&q4k_hc_norm_down_inj_i8g128_entry<8>, 256, "q4k_hc_norm_down_inj_i8g128<8>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<128, 1>, 128, "q4k_hc_up_mix_i8g128_recomp<128, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<128, 2>, 128, "q4k_hc_up_mix_i8g128_recomp<128, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<128, 4>, 128, "q4k_hc_up_mix_i8g128_recomp<128, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<128, 8>, 128, "q4k_hc_up_mix_i8g128_recomp<128, 8>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<256, 1>, 256, "q4k_hc_up_mix_i8g128_recomp<256, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<256, 2>, 256, "q4k_hc_up_mix_i8g128_recomp<256, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<256, 4>, 256, "q4k_hc_up_mix_i8g128_recomp<256, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_i8g128_recomp_entry<256, 8>, 256, "q4k_hc_up_mix_i8g128_recomp<256, 8>");
#endif
}
