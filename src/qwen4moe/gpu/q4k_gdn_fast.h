// Project Maya - qwen4moe
//
// gpu/q4k_gdn_fast.h - fast T = 1..8 Gated DeltaNet decode/verify kernels (S = 128, dc <= 8, x_raw == nullptr):
//   q4k_gdn_conv_prep_t1<256>   fuses gdn_conv + gdn_prep into one launch: conv1d + silu + in-register L2 norm for
//                               q and k heads (eliminating the q/k DRAM round-trip), conv1d + silu for v, beta/g,
//                               and optional verify-window snapshots (q4_step_window).
//   q4k_gdn_scan_t1<256>        coalesced 128-bit (float4) state loads/stores (2 float4s per lane across 16-lane
//                               groups), keeps state M in registers across all T tokens (1 DRAM load/store), and
//                               writes optional verify-window snapshots (q4_step_window).
//   q4k_gdn_out_t1<256>         gated RMSNorm for Hv heads of S = 128 across T tokens (2 heads per 256-thread block).
//
// Portable across sub-group widths 16, 32 and 64 using q4_sum16 and 16-float scratch.
//
#pragma once

#include "q4_gpu.h"
#include "q4a_gdn.h"
#include "q4k_gdn.h"
#include "q4k_hcfast.h"

#include <cstdint>

#if defined(Q4_GPU_CUDA)
Q4_DEV float q4g_fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
Q4_DEV float q4g_fast_silu(float x) { return x / (1.0f + __expf(-x)); }
Q4_DEV float q4g_fast_softplus(float x) { return x > 20.0f ? x : __logf(1.0f + __expf(x)); }
Q4_DEV float q4g_fast_expf(float x) { return __expf(x); }
#else
Q4_DEV float q4g_fast_sigmoid(float x) { return q4x_sigmoid(x); }
Q4_DEV float q4g_fast_silu(float x) { return q4x_silu(x); }
Q4_DEV float q4g_fast_softplus(float x) { return q4x_softplus(x); }
Q4_DEV float q4g_fast_expf(float x) { return q4x_expf(x); }
#endif

constexpr int q4k_gdn_fast_nt = 256;

// Grid: (cd / 256), where cd = 2 * Hk * 128 + Hv * 128 (multiple of 256).
// Loops over t = 0 .. st.T - 1 keeping the conv state window in registers.
template <int NT>
Q4_DEV void q4k_gdn_conv_prep_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_conv_prep_t1: NT is 256");
    const q4_step & st_rec = *a.seq.step;
    const int       T      = st_rec.T;
    if (T <= 0) {
        return;
    }
    const int  tid   = it.tid();
    const int  bx    = it.bx();
    const int  c     = bx * NT + tid;
    const int  cd    = q4a_gdn_cd(a);
    const int  qk_ch = 2 * a.Hk * 128;
    const int  dc    = a.dc;
    const int  k1    = dc - 1;
    const bool win   = (st_rec.flags & q4_step_window) != 0 && a.st.win != nullptr;

    float *       st = (c < cd && k1 > 0) ? q4a_gdn_conv_state(a, st_rec.slot) + (size_t) c * (size_t) k1 : nullptr;
    const float * w  = c < cd ? a.conv_w + (size_t) c * (size_t) dc : nullptr;
    float         w0[Q4K_GDN_DC_MAX];
    Q4_UNROLL
    for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
        w0[i] = (st != nullptr && i < k1) ? st[i] : 0.0f;
    }

    for (int t = 0; t < T; ++t) {
        if (bx == 0 && tid < a.Hv) {
            const float bl            = a.b[(size_t) t * (size_t) a.ld_b + (size_t) tid];
            const float al            = a.al[(size_t) t * (size_t) a.ld_al + (size_t) tid];
            a.beta[(size_t) t * (size_t) a.Hv + (size_t) tid] = q4g_fast_sigmoid(bl);
            a.g[(size_t) t * (size_t) a.Hv + (size_t) tid]    = q4g_fast_softplus(al + a.dt[tid]) * a.a[tid];
        }

        float val = 0.0f;
        if (c < cd) {
            const float xv  = a.qkv[(size_t) t * (size_t) a.ld_qkv + (size_t) c];
            float       sum = 0.0f;
            Q4_UNROLL
            for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
                if (i < k1) {
                    sum = sum + w0[i] * w[i];
                } else if (i == k1) {
                    sum = sum + xv * w[i];
                }
            }
            val = q4g_fast_silu(sum);
            Q4_UNROLL
            for (int j = 0; j < Q4K_GDN_DC_MAX; ++j) {
                if (j < k1) {
                    w0[j] = (j + 1 < k1) ? w0[j + 1] : xv;
                }
            }
            if (win && t + 1 < T && k1 > 0) {
                float * dst = q4a_gdn_conv_win(a, t) + (size_t) c * (size_t) k1;
                Q4_UNROLL
                for (int j = 0; j < Q4K_GDN_DC_MAX; ++j) {
                    if (j < k1) {
                        dst[j] = w0[j];
                    }
                }
            }
        }

        if (bx * NT < qk_ch) {
            float *     red = (float *) lds;
            const float s16 = q4_sum16(it, val * val);
            if (q4_lane16(it) == 0) {
                red[q4_group16(it)] = s16;
            }
            q4_sync(it);
            const int hbase = (tid >> 7) * 8;
            float     ss    = red[hbase];
            Q4_UNROLL
            for (int k = 1; k < 8; ++k) {
                ss = ss + red[hbase + k];
            }
            const float scale = 1.0f / q4_sqrtf(ss / 128.0f + a.eps / 128.0f);
            const float post  = 1.0f / q4_sqrtf(128.0f);
            if (c < qk_ch) {
                a.x[(size_t) t * (size_t) cd + (size_t) c] = (val * scale) * post;
            }
            if (t + 1 < T) {
                q4_sync(it);
            }
        } else if (c < cd) {
            a.x[(size_t) t * (size_t) cd + (size_t) c] = val;
        }
    }

    if (st != nullptr) {
        Q4_UNROLL
        for (int j = 0; j < Q4K_GDN_DC_MAX; ++j) {
            if (j < k1) {
                st[j] = w0[j];
            }
        }
    }
}

// Grid: (Hv * 128 / 16) = Hv * 8 blocks, NT = 256 (16 rows of one value head h per block).
// Keeps M in registers across t = 0 .. st.T - 1 (single load/store of M, plus optional verify-window snapshots).
template <int NT>
Q4_DEV void q4k_gdn_scan_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_scan_t1: NT is 256");
    const q4_step & st_rec = *a.seq.step;
    const int       T      = st_rec.T;
    if (T <= 0) {
        return;
    }
    const int  tid = it.tid();
    const int  g   = q4_group16(it);
    const int  l   = q4_lane16(it);
    const int  r0  = it.bx() * 16;
    const int  row = r0 + g;
    const int  h   = r0 >> 7;
    const int  j   = row - (h << 7);
    const int  kh  = h % a.Hk;
    const int  kd  = q4a_gdn_kd(a);
    const int  cd  = q4a_gdn_cd(a);
    const int  vd  = q4a_gdn_vd(a);
    const bool win = (st_rec.flags & q4_step_window) != 0 && a.st.win != nullptr;

    float *    ks   = (float *) lds;  // [128]
    float *    qs   = ks + 128;       // [128]
    float *    M    = q4a_gdn_ssm(a, st_rec.slot) + (size_t) row * 128u;
    const bool ma16 = ((uintptr_t) M & 15u) == 0u;
    const int  e0   = 4 * l;
    const int  e1   = 64 + 4 * l;
    float      m0, m1, m2, m3, m4, m5, m6, m7;
    q4h_ld4(M + e0, ma16, m0, m1, m2, m3);
    q4h_ld4(M + e1, ma16, m4, m5, m6, m7);

    const float inv_sqrt_s = 1.0f / q4_sqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const float * xt = a.x + (size_t) t * (size_t) cd;
        if (tid < 128) {
            ks[tid] = xt[kd + kh * 128 + tid];
        } else {
            qs[tid - 128] = xt[kh * 128 + (tid - 128)];
        }
        q4_sync(it);

        const float eg = q4g_fast_expf(a.g[(size_t) t * (size_t) a.Hv + (size_t) h]);
        const float bt = a.beta[(size_t) t * (size_t) a.Hv + (size_t) h];
        const float vj = xt[2 * kd + h * 128 + j];

        float k0, k1, k2, k3, k4, k5, k6, k7;
        q4h_ld4(ks + e0, true, k0, k1, k2, k3);
        q4h_ld4(ks + e1, true, k4, k5, k6, k7);

        m0 = m0 * eg; m1 = m1 * eg; m2 = m2 * eg; m3 = m3 * eg;
        m4 = m4 * eg; m5 = m5 * eg; m6 = m6 * eg; m7 = m7 * eg;

        float dacc = q4x_fma(m0, k0, 0.0f);
        dacc       = q4x_fma(m1, k1, dacc);
        dacc       = q4x_fma(m2, k2, dacc);
        dacc       = q4x_fma(m3, k3, dacc);
        dacc       = q4x_fma(m4, k4, dacc);
        dacc       = q4x_fma(m5, k5, dacc);
        dacc       = q4x_fma(m6, k6, dacc);
        dacc       = q4x_fma(m7, k7, dacc);
        const float d     = q4_sum16(it, dacc);
        const float delta = (vj - d) * bt;

        m0 = m0 + k0 * delta; m1 = m1 + k1 * delta; m2 = m2 + k2 * delta; m3 = m3 + k3 * delta;
        m4 = m4 + k4 * delta; m5 = m5 + k5 * delta; m6 = m6 + k6 * delta; m7 = m7 + k7 * delta;

        if (win && t + 1 < T) {
            float *    Mw  = q4a_gdn_ssm_win(a, t) + (size_t) row * 128u;
            const bool wa16 = ((uintptr_t) Mw & 15u) == 0u;
            q4h_st4(Mw + e0, wa16, m0, m1, m2, m3);
            q4h_st4(Mw + e1, wa16, m4, m5, m6, m7);
        }

        float q0, q1, q2, q3, q4, q5, q6, q7;
        q4h_ld4(qs + e0, true, q0, q1, q2, q3);
        q4h_ld4(qs + e1, true, q4, q5, q6, q7);

        float oacc = q4x_fma(m0, q0, 0.0f);
        oacc       = q4x_fma(m1, q1, oacc);
        oacc       = q4x_fma(m2, q2, oacc);
        oacc       = q4x_fma(m3, q3, oacc);
        oacc       = q4x_fma(m4, q4, oacc);
        oacc       = q4x_fma(m5, q5, oacc);
        oacc       = q4x_fma(m6, q6, oacc);
        oacc       = q4x_fma(m7, q7, oacc);
        const float ov = q4_sum16(it, oacc);
        if (l == 0) {
            a.o[(size_t) t * (size_t) vd + (size_t) h * 128u + (size_t) j] = ov * inv_sqrt_s;
        }
        if (t + 1 < T) {
            q4_sync(it);
        }
    }

    q4h_st4(M + e0, ma16, m0, m1, m2, m3);
    q4h_st4(M + e1, ma16, m4, m5, m6, m7);
}

// Grid: (Hv / 2, T_cap) blocks of 256 threads (2 value heads of 128 per block -> 128 threads/head)
template <int NT>
Q4_DEV void q4k_gdn_out_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_out_t1: NT is 256");
    const int t = it.by();
    if (t >= a.seq.step->T) {
        return;
    }
    const int  tid = it.tid();
    const int  h   = it.bx() * 2 + (tid >> 7);
    const int  e   = tid & 127;
    const bool on  = h < a.Hv;
    const int  vd  = q4a_gdn_vd(a);
    const float xv = on ? a.o[(size_t) t * (size_t) vd + (size_t) h * 128u + (size_t) e] : 0.0f;
    float *     red = (float *) lds;
    const float s16 = q4_sum16(it, xv * xv);
    if (q4_lane16(it) == 0) {
        red[q4_group16(it)] = s16;
    }
    q4_sync(it);
    const int hbase = (tid >> 7) * 8;
    float     ss    = red[hbase];
    Q4_UNROLL
    for (int k = 1; k < 8; ++k) {
        ss = ss + red[hbase + k];
    }
    if (on) {
        const float scale = 1.0f / q4_sqrtf(ss / 128.0f + a.eps);
        const float zv    = a.z[(size_t) t * (size_t) a.ld_z + (size_t) h * 128u + (size_t) e];
        a.y[(size_t) t * (size_t) a.ld_y + (size_t) h * 128u + (size_t) e] =
            ((xv * scale) * a.norm_w[e]) * q4g_fast_sigmoid(zv);
    }
}

// Fused GDN scan + gated RMSNorm output (MAYA_Q4_GPU_KERNELS2): 1 work-group of 512 threads per value head
// (32 x 16-lane groups, 4 state rows per group), eliminating the separate gdn_out_t1 launch and all a.o DRAM
// traffic. Reduction order is 0-ULP bit-identical to q4k_gdn_scan_t1 + q4k_gdn_out_t1.
template <int NT>
Q4_DEV void q4k_gdn_scan_out_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 512, "q4k_gdn_scan_out_t1: NT is 512");
    const q4_step & st_rec = *a.seq.step;
    const int       T      = st_rec.T;
    if (T <= 0) {
        return;
    }
    const int  tid = it.tid();
    const int  g   = q4_group16(it);
    const int  l   = q4_lane16(it);
    const int  h   = it.bx();
    const int  kh  = h % a.Hk;
    const int  kd  = q4a_gdn_kd(a);
    const int  cd  = q4a_gdn_cd(a);
    const bool win = (st_rec.flags & q4_step_window) != 0 && a.st.win != nullptr;

    float * ks  = (float *) lds;  // [128]
    float * qs  = ks + 128;       // [128]
    float * os  = qs + 128;       // [128]
    float * red = os + 128;       // [8]

    const int e0 = 4 * l;
    const int e1 = 64 + 4 * l;
    float     m[4][8];
    float *   Mbase = q4a_gdn_ssm(a, st_rec.slot) + (size_t) (h << 7) * 128u;
    Q4_UNROLL
    for (int r = 0; r < 4; ++r) {
        const int  j    = g + 32 * r;
        float *    Mr   = Mbase + (size_t) j * 128u;
        const bool ma16 = ((uintptr_t) Mr & 15u) == 0u;
        q4h_ld4(Mr + e0, ma16, m[r][0], m[r][1], m[r][2], m[r][3]);
        q4h_ld4(Mr + e1, ma16, m[r][4], m[r][5], m[r][6], m[r][7]);
    }

    const float inv_sqrt_s = 1.0f / q4_sqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const float * xt = a.x + (size_t) t * (size_t) cd;
        if (tid < 128) {
            ks[tid] = xt[kd + kh * 128 + tid];
        } else if (tid < 256) {
            qs[tid - 128] = xt[kh * 128 + (tid - 128)];
        }
        q4_sync(it);

        const float eg = q4g_fast_expf(a.g[(size_t) t * (size_t) a.Hv + (size_t) h]);
        const float bt = a.beta[(size_t) t * (size_t) a.Hv + (size_t) h];

        float k0, k1, k2, k3, k4, k5, k6, k7;
        q4h_ld4(ks + e0, true, k0, k1, k2, k3);
        q4h_ld4(ks + e1, true, k4, k5, k6, k7);
        float q0, q1, q2, q3, q4, q5, q6, q7;
        q4h_ld4(qs + e0, true, q0, q1, q2, q3);
        q4h_ld4(qs + e1, true, q4, q5, q6, q7);

        Q4_UNROLL
        for (int r = 0; r < 4; ++r) {
            const int   j  = g + 32 * r;
            const float vj = xt[2 * kd + h * 128 + j];

            m[r][0] = m[r][0] * eg; m[r][1] = m[r][1] * eg; m[r][2] = m[r][2] * eg; m[r][3] = m[r][3] * eg;
            m[r][4] = m[r][4] * eg; m[r][5] = m[r][5] * eg; m[r][6] = m[r][6] * eg; m[r][7] = m[r][7] * eg;

            float dacc = q4x_fma(m[r][0], k0, 0.0f);
            dacc       = q4x_fma(m[r][1], k1, dacc);
            dacc       = q4x_fma(m[r][2], k2, dacc);
            dacc       = q4x_fma(m[r][3], k3, dacc);
            dacc       = q4x_fma(m[r][4], k4, dacc);
            dacc       = q4x_fma(m[r][5], k5, dacc);
            dacc       = q4x_fma(m[r][6], k6, dacc);
            dacc       = q4x_fma(m[r][7], k7, dacc);
            const float d     = q4_sum16(it, dacc);
            const float delta = (vj - d) * bt;

            m[r][0] = m[r][0] + k0 * delta; m[r][1] = m[r][1] + k1 * delta;
            m[r][2] = m[r][2] + k2 * delta; m[r][3] = m[r][3] + k3 * delta;
            m[r][4] = m[r][4] + k4 * delta; m[r][5] = m[r][5] + k5 * delta;
            m[r][6] = m[r][6] + k6 * delta; m[r][7] = m[r][7] + k7 * delta;

            if (win && t + 1 < T) {
                float *    Mw   = q4a_gdn_ssm_win(a, t) + (size_t) ((h << 7) + j) * 128u;
                const bool wa16 = ((uintptr_t) Mw & 15u) == 0u;
                q4h_st4(Mw + e0, wa16, m[r][0], m[r][1], m[r][2], m[r][3]);
                q4h_st4(Mw + e1, wa16, m[r][4], m[r][5], m[r][6], m[r][7]);
            }

            float oacc = q4x_fma(m[r][0], q0, 0.0f);
            oacc       = q4x_fma(m[r][1], q1, oacc);
            oacc       = q4x_fma(m[r][2], q2, oacc);
            oacc       = q4x_fma(m[r][3], q3, oacc);
            oacc       = q4x_fma(m[r][4], q4, oacc);
            oacc       = q4x_fma(m[r][5], q5, oacc);
            oacc       = q4x_fma(m[r][6], q6, oacc);
            oacc       = q4x_fma(m[r][7], q7, oacc);
            const float ov = q4_sum16(it, oacc);
            if (l == 0) {
                os[j] = ov * inv_sqrt_s;
            }
        }
        q4_sync(it);

        // Exact gated RMSNorm over os[0..127] (bit-identical to q4k_gdn_out_t1).
        const float xv  = tid < 128 ? os[tid] : 0.0f;
        const float s16 = q4_sum16(it, xv * xv);
        if (tid < 128 && l == 0) {
            red[g] = s16;
        }
        q4_sync(it);
        if (tid < 128) {
            float ss = red[0];
            Q4_UNROLL
            for (int k = 1; k < 8; ++k) {
                ss = ss + red[k];
            }
            const float scale = 1.0f / q4_sqrtf(ss / 128.0f + a.eps);
            const float zv    = a.z[(size_t) t * (size_t) a.ld_z + (size_t) h * 128u + (size_t) tid];
            a.y[(size_t) t * (size_t) a.ld_y + (size_t) h * 128u + (size_t) tid] =
                ((xv * scale) * a.norm_w[tid]) * q4g_fast_sigmoid(zv);
        }
        if (t + 1 < T) {
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int r = 0; r < 4; ++r) {
        const int  j    = g + 32 * r;
        float *    Mr   = Mbase + (size_t) j * 128u;
        const bool ma16 = ((uintptr_t) Mr & 15u) == 0u;
        q4h_st4(Mr + e0, ma16, m[r][0], m[r][1], m[r][2], m[r][3]);
        q4h_st4(Mr + e1, ma16, m[r][4], m[r][5], m[r][6], m[r][7]);
    }
}

inline bool q4g_gdn_fast_supported(const q4a_gdn & a) {
    return a.seq.T_cap >= 1 && a.seq.T_cap <= 8 && a.S == 128 && a.dc >= 1 && a.dc <= Q4K_GDN_DC_MAX &&
           a.x_raw == nullptr && a.Hk > 0 && a.Hv > 0 && (a.Hv % 2) == 0 && (q4a_gdn_cd(a) % 256) == 0;
}

void q4g_gdn_step_t1(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_step_t1_v2(q4g_stream_t s, const q4a_gdn & a, int n_cu);
void q4g_gdn_fast_check();
