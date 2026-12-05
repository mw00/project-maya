// Project Maya - qwen4moe
//
// gpu/q4k_gdn_fast.h - fast T = 1 Gated DeltaNet decode kernels (S = 128, dc <= 8, x_raw == nullptr):
//   q4k_gdn_conv_prep_t1<256>   fuses gdn_conv + gdn_prep into one launch: conv1d + silu + in-register L2 norm for
//                               q and k heads (eliminating the q/k DRAM round-trip), conv1d + silu for v, and beta/g.
//   q4k_gdn_scan_t1<256>        coalesced 128-bit (float4) state loads/stores (2 float4s per lane across 16-lane
//                               groups), single k/q staging barrier, and q4_sum16 register shuffles.
//   q4k_gdn_out_t1<256>         16-block gated RMSNorm for Hv heads of S = 128 (2 heads per 256-thread block,
//                               128 threads per head instead of 16).
//
// Portable across sub-group widths 16, 32 and 64 using q4_sum16 and 16-float scratch.
//
#pragma once

#include "q4_gpu.h"
#include "q4a_gdn.h"
#include "q4k_gdn.h"
#include "q4k_hcfast.h"

#include <cstdint>

constexpr int q4k_gdn_fast_nt = 256;

// Grid: (cd / 256), where cd = 2 * Hk * 128 + Hv * 128 (multiple of 256).
// Blocks [0 .. 2*Hk/2 - 1] own q and k (2 heads of 128 per block -> conv + silu + L2 norm in registers);
// remaining blocks own v (conv + silu). Block 0 threads [0 .. Hv-1] also compute beta and g.
template <int NT>
Q4_DEV void q4k_gdn_conv_prep_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_conv_prep_t1: NT is 256");
    if (a.seq.step->T <= 0) {
        return;
    }
    const int tid = it.tid();
    const int bx  = it.bx();
    const int c   = bx * NT + tid;
    const int cd  = q4a_gdn_cd(a);
    const int qk_ch = 2 * a.Hk * 128;

    if (bx == 0 && tid < a.Hv) {
        const float bl = a.b[tid];
        const float al = a.al[tid];
        a.beta[tid]    = q4x_sigmoid(bl);
        a.g[tid]       = q4x_softplus(al + a.dt[tid]) * a.a[tid];
    }

    float val = 0.0f;
    if (c < cd) {
        const int     dc = a.dc;
        const int     k1 = dc - 1;
        float *       st = k1 > 0 ? q4a_gdn_conv_state(a, a.seq.step->slot) + (size_t) c * (size_t) k1 : nullptr;
        const float * w  = a.conv_w + (size_t) c * (size_t) dc;
        const float   xv = a.qkv[c];
        float         sum = 0.0f;
        float         w0[Q4K_GDN_DC_MAX];
        Q4_UNROLL
        for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
            w0[i] = i < k1 ? st[i] : 0.0f;
        }
        Q4_UNROLL
        for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
            if (i < k1) {
                sum = sum + w0[i] * w[i];
            } else if (i == k1) {
                sum = sum + xv * w[i];
            }
        }
        val = q4x_silu(sum);
        Q4_UNROLL
        for (int j = 0; j < Q4K_GDN_DC_MAX; ++j) {
            if (j < k1) {
                st[j] = (j + 1 < k1) ? w0[j + 1] : xv;
            }
        }
    }

    if (bx * NT < qk_ch) {
        // Two 128-element heads in this block: half 0 = tid 0..127 (groups 0..7), half 1 = tid 128..255 (groups 8..15)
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
            a.x[c] = (val * scale) * post;
        }
    } else if (c < cd) {
        a.x[c] = val;
    }
}

// Grid: (Hv * 128 / 16) = Hv * 8 blocks, NT = 256 (16 rows of one value head h per block).
// Each 16-lane group owns one row (h, j) of M (128 floats = 32 float4s -> 2 coalesced float4s per lane).
template <int NT>
Q4_DEV void q4k_gdn_scan_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_scan_t1: NT is 256");
    if (a.seq.step->T <= 0) {
        return;
    }
    const int tid = it.tid();
    const int g   = q4_group16(it);
    const int l   = q4_lane16(it);
    const int r0  = it.bx() * 16;
    const int row = r0 + g;
    const int h   = r0 >> 7;
    const int j   = row - (h << 7);
    const int kh  = h % a.Hk;
    const int kd  = q4a_gdn_kd(a);

    float * ks = (float *) lds;       // [128]
    float * qs = ks + 128;            // [128]
    if (tid < 128) {
        ks[tid] = a.x[kd + kh * 128 + tid];
    } else {
        qs[tid - 128] = a.x[kh * 128 + (tid - 128)];
    }
    q4_sync(it);

    float *       M    = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) row * 128u;
    const bool    ma16 = ((uintptr_t) M & 15u) == 0u;
    const int     e0   = 4 * l;       // 0, 4, ..., 60 (16-lane coalesced float4)
    const int     e1   = 64 + 4 * l;  // 64, 68, ..., 124 (16-lane coalesced float4)
    float         m0, m1, m2, m3, m4, m5, m6, m7;
    q4h_ld4(M + e0, ma16, m0, m1, m2, m3);
    q4h_ld4(M + e1, ma16, m4, m5, m6, m7);

    const float eg = q4x_expf(a.g[h]);
    const float bt = a.beta[h];
    const float vj = a.x[2 * kd + h * 128 + j];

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

    q4h_st4(M + e0, ma16, m0, m1, m2, m3);
    q4h_st4(M + e1, ma16, m4, m5, m6, m7);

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
        a.o[h * 128 + j] = ov * (1.0f / q4_sqrtf(128.0f));
    }
}

// Grid: (Hv / 2) blocks of 256 threads (2 value heads of 128 per block -> 128 threads/head)
template <int NT>
Q4_DEV void q4k_gdn_out_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_out_t1: NT is 256");
    if (a.seq.step->T <= 0) {
        return;
    }
    const int tid = it.tid();
    const int h   = it.bx() * 2 + (tid >> 7);
    const int e   = tid & 127;
    const bool on = h < a.Hv;
    const float xv = on ? a.o[(size_t) h * 128u + (size_t) e] : 0.0f;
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
        const float zv    = a.z[(size_t) h * 128u + (size_t) e];
        a.y[(size_t) h * 128u + (size_t) e] = ((xv * scale) * a.norm_w[e]) * q4x_sigmoid(zv);
    }
}

inline bool q4g_gdn_fast_supported(const q4a_gdn & a) {
    return a.seq.T_cap == 1 && a.S == 128 && a.dc >= 1 && a.dc <= Q4K_GDN_DC_MAX && a.x_raw == nullptr &&
           a.Hk > 0 && a.Hv > 0 && (a.Hv % 2) == 0 && (q4a_gdn_cd(a) % 256) == 0;
}

void q4g_gdn_step_t1(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_fast_check();
