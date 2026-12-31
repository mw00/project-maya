// Project Maya - Maya-Core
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

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
Q4_DEV float q4g_fast_sigmoid(float x) {
    float ex, r;
    const float t = x * (-1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(t));
    const float d = 1.0f + ex;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
Q4_DEV float q4g_fast_silu(float x) { return x * q4g_fast_sigmoid(x); }
Q4_DEV float q4g_fast_softplus(float x) { return x > 20.0f ? x : __logf(1.0f + __expf(x)); }
Q4_DEV float q4g_fast_expf(float x) { return __expf(x); }
#elif defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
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

constexpr int q4k_gdn_fast_nt       = 256;
constexpr int q4k_gdn_pf_conv_tt    = 16;
constexpr int q4k_gdn_pf_out_tt     = 4;

Q4_DEV void q4g_ld4_stream(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (a16) {
        asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3)
                     : "l"(p));
        return;
    }
#endif
    q4h_ld4(p, a16, v0, v1, v2, v3);
}

Q4_DEV void q4g_st4_stream(float * p, bool a16, float v0, float v1, float v2, float v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (a16) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(p), "f"(v0), "f"(v1), "f"(v2), "f"(v3));
        return;
    }
#endif
    q4h_st4(p, a16, v0, v1, v2, v3);
}

Q4_DEV void q4g_ld4_bf16(const uint16_t * p, bool a8, float & v0, float & v1, float & v2, float & v3) {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    if (a8) {
        const uint2 u = *reinterpret_cast<const uint2 *>(p);
        v0            = q4_bf16_to_f32((uint16_t) (u.x & 0xFFFFu));
        v1            = q4_bf16_to_f32((uint16_t) (u.x >> 16));
        v2            = q4_bf16_to_f32((uint16_t) (u.y & 0xFFFFu));
        v3            = q4_bf16_to_f32((uint16_t) (u.y >> 16));
        return;
    }
#else
    (void) a8;
#endif
    v0 = q4_bf16_to_f32(p[0]);
    v1 = q4_bf16_to_f32(p[1]);
    v2 = q4_bf16_to_f32(p[2]);
    v3 = q4_bf16_to_f32(p[3]);
}

Q4_DEV void q4g_st4_f16(uint16_t * p, bool a8, float v0, float v1, float v2, float v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const __half2  h0 = __floats2half2_rn(v0, v1);
    const __half2  h1 = __floats2half2_rn(v2, v3);
    const uint32_t u0 = *reinterpret_cast<const uint32_t *>(&h0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t *>(&h1);
    if (a8) {
        *reinterpret_cast<uint2 *>(p) = make_uint2(u0, u1);
    } else {
        p[0] = (uint16_t) (u0 & 0xFFFFu);
        p[1] = (uint16_t) (u0 >> 16);
        p[2] = (uint16_t) (u1 & 0xFFFFu);
        p[3] = (uint16_t) (u1 >> 16);
    }
#else
    (void) a8;
    p[0] = q4_f32_to_f16(v0);
    p[1] = q4_f32_to_f16(v1);
    p[2] = q4_f32_to_f16(v2);
    p[3] = q4_f32_to_f16(v3);
#endif
}

// Fused prefill conv1d + silu + in-register L2 norm + beta/g (fast mode only, S = 128, dc <= 8, x_raw == nullptr).
// 1 warp (32 lanes x 4 contiguous channels via float4) per 128-channel head, 8 heads per 256-thread work-group,
// q4k_gdn_pf_conv_tt = 16 tokens per work-group. Zero shared memory and zero barriers when Q4_WARP >= 32.
template <int NT, bool DC4 = false, bool QKV_BF16 = false, bool X_F16 = false>
Q4_DEV void q4k_gdn_conv_prep_pf(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_conv_prep_pf: NT is 256");
    static_assert(q4k_gdn_pf_conv_tt >= Q4K_GDN_DC_MAX, "q4k_gdn_conv_prep_pf: only tile 0 reads conv state");
    constexpr int   DC_MAX = DC4 ? 4 : Q4K_GDN_DC_MAX;
    constexpr int   K1_MAX = DC4 ? 3 : (Q4K_GDN_DC_MAX - 1);
    const q4_step & st_rec = *a.seq.step;
    const int       T      = st_rec.T;
    const int       t0     = it.by() * q4k_gdn_pf_conv_tt;
    if (t0 >= T) {
        return;
    }
    const int  t1       = q4_min(T, t0 + q4k_gdn_pf_conv_tt);
    const int  tid      = it.tid();
    const int  bx       = it.bx();
    const int  head_loc = tid >> 5;
    const int  lane32   = tid & 31;
    const int  head     = bx * 8 + head_loc;
    const int  n_qk     = 2 * a.Hk;
    const int  n_heads  = n_qk + a.Hv;
    const bool active   = head < n_heads;
    const bool is_qk    = head < n_qk;
    const int  cd       = q4a_gdn_cd(a);
    const int  dc       = DC4 ? 4 : a.dc;
    const int  k1       = dc - 1;
    const int  c0       = active ? (head * 128 + lane32 * 4) : 0;

    if (bx == 0) {
        for (int t = t0; t < t1; ++t) {
            for (int hb = tid; hb < a.Hv; hb += NT) {
                const float bl = a.b[(size_t) t * (size_t) a.ld_b + (size_t) hb];
                const float al = a.al[(size_t) t * (size_t) a.ld_al + (size_t) hb];
                a.beta[(size_t) t * (size_t) a.Hv + (size_t) hb] = q4g_fast_sigmoid(bl);
                a.g[(size_t) t * (size_t) a.Hv + (size_t) hb]    = q4g_fast_softplus(al + a.dt[hb]) * a.a[hb];
            }
        }
    }

    const size_t  ld      = (size_t) a.ld_qkv;
    const bool    qkv_a16 = QKV_BF16 ? ((((uintptr_t) a.qkv & 7u) == 0u) && ((a.ld_qkv & 3) == 0))
                                     : ((((uintptr_t) a.qkv & 15u) == 0u) && ((a.ld_qkv & 3) == 0));
    const bool    x_a16   = X_F16 ? ((((uintptr_t) a.x & 7u) == 0u) && ((cd & 3) == 0))
                                  : ((((uintptr_t) a.x & 15u) == 0u) && ((cd & 3) == 0));
    auto ld_qkv4 = [&](int idx, float & v0, float & v1, float & v2, float & v3) {
        if constexpr (QKV_BF16) {
            const uint16_t * const qp = reinterpret_cast<const uint16_t *>(a.qkv) + (size_t) idx * ld + (size_t) c0;
            q4g_ld4_bf16(qp, qkv_a16, v0, v1, v2, v3);
        } else {
            q4h_ld4_v2(a.qkv + (size_t) idx * ld + (size_t) c0, qkv_a16, v0, v1, v2, v3);
        }
    };
    float *       st_base = (active && k1 > 0) ? (q4a_gdn_conv_state(a, st_rec.slot) + (size_t) c0 * (size_t) k1) : nullptr;
    const float * w_base  = active ? (a.conv_w + (size_t) c0 * (size_t) dc) : nullptr;

    float wr[4][DC_MAX];
    float win[4][K1_MAX];
    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        if constexpr (DC4) {
            if (active && (((uintptr_t) w_base & 15u) == 0u)) {
                q4h_ld4_v2(w_base + (size_t) k * 4u, true, wr[k][0], wr[k][1], wr[k][2], wr[k][3]);
            } else {
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    wr[k][i] = active ? w_base[(size_t) k * 4u + (size_t) i] : 0.0f;
                }
            }
        } else {
            Q4_UNROLL
            for (int i = 0; i < DC_MAX; ++i) {
                wr[k][i] = (active && i < dc) ? w_base[(size_t) k * (size_t) dc + (size_t) i] : 0.0f;
            }
        }
        Q4_UNROLL
        for (int i = 0; i < K1_MAX; ++i) {
            win[k][i] = 0.0f;
        }
    }
    if (active && k1 > 0) {
        Q4_UNROLL
        for (int i = 0; i < K1_MAX; ++i) {
            if (DC4 || i < k1) {
                const int idx = t0 - k1 + i;
                if (idx < 0) {
                    const int slot_i = idx + k1;
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        win[k][i] = st_base[(size_t) k * (size_t) k1 + (size_t) slot_i];
                    }
                } else {
                    float v0, v1, v2, v3;
                    ld_qkv4(idx, v0, v1, v2, v3);
                    win[0][i] = v0;
                    win[1][i] = v1;
                    win[2][i] = v2;
                    win[3][i] = v3;
                }
            }
        }
    }

    const float inv_sqrt_s = 1.0f / q4_sqrtf(128.0f);
    const float eps_s      = a.eps / 128.0f;

    for (int t = t0; t < t1; ++t) {
        float val0 = 0.0f, val1 = 0.0f, val2 = 0.0f, val3 = 0.0f;
        if (active) {
            float xv[4];
            ld_qkv4(t, xv[0], xv[1], xv[2], xv[3]);
            float outv[4];
            if constexpr (DC4) {
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    float sum = win[k][0] * wr[k][0];
                    sum       = sum + win[k][1] * wr[k][1];
                    sum       = sum + win[k][2] * wr[k][2];
                    sum       = sum + xv[k] * wr[k][3];
                    outv[k]   = q4g_fast_silu(sum);
                    win[k][0] = win[k][1];
                    win[k][1] = win[k][2];
                    win[k][2] = xv[k];
                }
            } else {
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    float sum = 0.0f;
                    Q4_UNROLL
                    for (int i = 0; i < DC_MAX; ++i) {
                        if (i < k1) {
                            sum = sum + win[k][i] * wr[k][i];
                        } else if (i == k1) {
                            sum = sum + xv[k] * wr[k][i];
                        }
                    }
                    outv[k] = q4g_fast_silu(sum);
                    Q4_UNROLL
                    for (int i = 0; i < K1_MAX; ++i) {
                        if (i < k1) {
                            win[k][i] = (i + 1 < k1) ? win[k][i + 1] : xv[k];
                        }
                    }
                }
            }
            val0 = outv[0];
            val1 = outv[1];
            val2 = outv[2];
            val3 = outv[3];
        }

        if constexpr (Q4_WARP >= 32) {
            (void) lds;
            if (is_qk) {
                float ss = val0 * val0 + val1 * val1 + val2 * val2 + val3 * val3;
                ss       = ss + q4_shfl_xor(it, ss, 16);
                ss       = ss + q4_shfl_xor(it, ss, 8);
                ss       = ss + q4_shfl_xor(it, ss, 4);
                ss       = ss + q4_shfl_xor(it, ss, 2);
                ss       = ss + q4_shfl_xor(it, ss, 1);
                const float sc = (1.0f / q4_sqrtf(ss * (1.0f / 128.0f) + eps_s)) * inv_sqrt_s;
                val0           = val0 * sc;
                val1           = val1 * sc;
                val2           = val2 * sc;
                val3           = val3 * sc;
            }
        } else {
            float *     red = (float *) lds;
            const float s16 = q4_sum16(it, val0 * val0 + val1 * val1 + val2 * val2 + val3 * val3);
            if (q4_lane16(it) == 0) {
                red[q4_group16(it)] = s16;
            }
            q4_sync(it);
            if (is_qk) {
                const float ss = red[head_loc * 2] + red[head_loc * 2 + 1];
                const float sc = (1.0f / q4_sqrtf(ss * (1.0f / 128.0f) + eps_s)) * inv_sqrt_s;
                val0           = val0 * sc;
                val1           = val1 * sc;
                val2           = val2 * sc;
                val3           = val3 * sc;
            }
            if (t + 1 < t1) {
                q4_sync(it);
            }
        }

        if (active) {
            if constexpr (X_F16) {
                uint16_t * const xp = reinterpret_cast<uint16_t *>(a.x) + (size_t) t * (size_t) cd + (size_t) c0;
                q4g_st4_f16(xp, x_a16, val0, val1, val2, val3);
            } else {
                q4h_st4_v2(a.x + (size_t) t * (size_t) cd + (size_t) c0, x_a16, val0, val1, val2, val3);
            }
        }
    }

    if (t0 == 0 && active && k1 > 0) {
        if (a.st.snap_prev != nullptr && T >= 2) {
            float * const sp_base = reinterpret_cast<float *>(q4a_state_snap_prev(a.st)) + (size_t) c0 * (size_t) k1;
            const int     Tp      = T - 1;
            Q4_UNROLL
            for (int j = 0; j < K1_MAX; ++j) {
                if (DC4 || j < k1) {
                    const int idx = Tp - k1 + j;
                    if (idx >= 0) {
                        float v0, v1, v2, v3;
                        ld_qkv4(idx, v0, v1, v2, v3);
                        sp_base[0u * (size_t) k1 + (size_t) j] = v0;
                        sp_base[1u * (size_t) k1 + (size_t) j] = v1;
                        sp_base[2u * (size_t) k1 + (size_t) j] = v2;
                        sp_base[3u * (size_t) k1 + (size_t) j] = v3;
                    } else {
                        const int src_j = k1 + idx;
                        sp_base[0u * (size_t) k1 + (size_t) j] = st_base[0u * (size_t) k1 + (size_t) src_j];
                        sp_base[1u * (size_t) k1 + (size_t) j] = st_base[1u * (size_t) k1 + (size_t) src_j];
                        sp_base[2u * (size_t) k1 + (size_t) j] = st_base[2u * (size_t) k1 + (size_t) src_j];
                        sp_base[3u * (size_t) k1 + (size_t) j] = st_base[3u * (size_t) k1 + (size_t) src_j];
                    }
                }
            }
        }
        if (T >= k1) {
            Q4_UNROLL
            for (int j = 0; j < K1_MAX; ++j) {
                if (DC4 || j < k1) {
                    const int idx = T - k1 + j;
                    float     v0, v1, v2, v3;
                    ld_qkv4(idx, v0, v1, v2, v3);
                    st_base[0u * (size_t) k1 + (size_t) j] = v0;
                    st_base[1u * (size_t) k1 + (size_t) j] = v1;
                    st_base[2u * (size_t) k1 + (size_t) j] = v2;
                    st_base[3u * (size_t) k1 + (size_t) j] = v3;
                }
            }
        } else {
            // T < k1: win[k][0..k1-1] already holds the exact shifted state after processing T tokens from t0=0.
            Q4_UNROLL
            for (int j = 0; j < K1_MAX; ++j) {
                if (DC4 || j < k1) {
                    st_base[0u * (size_t) k1 + (size_t) j] = win[0][j];
                    st_base[1u * (size_t) k1 + (size_t) j] = win[1][j];
                    st_base[2u * (size_t) k1 + (size_t) j] = win[2][j];
                    st_base[3u * (size_t) k1 + (size_t) j] = win[3][j];
                }
            }
        }
    }
}

// Fast coalesced float4 gated RMSNorm for GDN prefill (S = 128): 1 warp per value head, 8 heads per 256-thread block,
// q4k_gdn_pf_out_tt = 4 tokens per work-group (loads norm_w once into registers). Zero LDS / barriers for Q4_WARP >= 32.
template <int NT, bool Z_BF16 = false>
Q4_DEV void q4k_gdn_out_pf(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 256, "q4k_gdn_out_pf: NT is 256");
    const int T  = a.seq.step->T;
    const int t0 = it.by() * q4k_gdn_pf_out_tt;
    if (t0 >= T) {
        return;
    }
    const int  t1       = q4_min(T, t0 + q4k_gdn_pf_out_tt);
    const int  tid      = it.tid();
    const int  head_loc = tid >> 5;
    const int  lane32   = tid & 31;
    const int  h        = it.bx() * 8 + head_loc;
    const bool on       = h < a.Hv;
    const int  e0       = lane32 * 4;
    const int  vd       = q4a_gdn_vd(a);

    const bool nw_a16 = ((uintptr_t) a.norm_w & 15u) == 0u;
    const bool o_a16  = (((uintptr_t) a.o & 15u) == 0u) && ((vd & 3) == 0);
    const bool z_a16  = Z_BF16 ? ((((uintptr_t) a.z & 7u) == 0u) && ((a.ld_z & 3) == 0))
                               : ((((uintptr_t) a.z & 15u) == 0u) && ((a.ld_z & 3) == 0));
    const bool y_a16  = (((uintptr_t) a.y & 15u) == 0u) && ((a.ld_y & 3) == 0);

    float nw0 = 0.0f, nw1 = 0.0f, nw2 = 0.0f, nw3 = 0.0f;
    if (on) {
        q4h_ld4_v2(a.norm_w + e0, nw_a16, nw0, nw1, nw2, nw3);
    }

    for (int t = t0; t < t1; ++t) {
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (on) {
            q4h_ld4_v2(a.o + (size_t) t * (size_t) vd + (size_t) h * 128u + (size_t) e0, o_a16, x0, x1, x2, x3);
        }
        float ss;
        if constexpr (Q4_WARP >= 32) {
            (void) lds;
            ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            ss = ss + q4_shfl_xor(it, ss, 16);
            ss = ss + q4_shfl_xor(it, ss, 8);
            ss = ss + q4_shfl_xor(it, ss, 4);
            ss = ss + q4_shfl_xor(it, ss, 2);
            ss = ss + q4_shfl_xor(it, ss, 1);
        } else {
            float *     red = (float *) lds;
            const float s16 = q4_sum16(it, x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            if (q4_lane16(it) == 0) {
                red[q4_group16(it)] = s16;
            }
            q4_sync(it);
            ss = red[head_loc * 2] + red[head_loc * 2 + 1];
            if (t + 1 < t1) {
                q4_sync(it);
            }
        }
        if (on) {
            const float sc = 1.0f / q4_sqrtf(ss * (1.0f / 128.0f) + a.eps);
            float z0, z1, z2, z3;
            if constexpr (Z_BF16) {
                const uint16_t * const zp =
                    reinterpret_cast<const uint16_t *>(a.z) + (size_t) t * (size_t) a.ld_z + (size_t) h * 128u + (size_t) e0;
                q4g_ld4_bf16(zp, z_a16, z0, z1, z2, z3);
            } else {
                q4h_ld4_v2(a.z + (size_t) t * (size_t) a.ld_z + (size_t) h * 128u + (size_t) e0, z_a16, z0, z1, z2, z3);
            }
            const float y0 = ((x0 * sc) * nw0) * q4g_fast_sigmoid(z0);
            const float y1 = ((x1 * sc) * nw1) * q4g_fast_sigmoid(z1);
            const float y2 = ((x2 * sc) * nw2) * q4g_fast_sigmoid(z2);
            const float y3 = ((x3 * sc) * nw3) * q4g_fast_sigmoid(z3);
            q4h_st4_v2(a.y + (size_t) t * (size_t) a.ld_y + (size_t) h * 128u + (size_t) e0, y_a16, y0, y1, y2, y3);
        }
    }
}

// Grid: (cd / 256), where cd = 2 * Hk * 128 + Hv * 128 (multiple of 256).
// Loops over t = 0 .. st.T - 1 keeping the conv state window in registers.
template <int NT>
Q4_DEV void q4k_gdn_conv_prep_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_conv_prep_t1: NT is 128 or 256");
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
    float         cw[Q4K_GDN_DC_MAX];
    Q4_UNROLL
    for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
        w0[i] = (st != nullptr && i < k1) ? st[i] : 0.0f;
        cw[i] = 0.0f;
    }
    if (w != nullptr) {
        if (dc == 4 && (((uintptr_t) w & 15u) == 0u)) {
            q4h_ld4_v2(w, true, cw[0], cw[1], cw[2], cw[3]);
        } else {
            Q4_UNROLL
            for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
                if (i < dc) {
                    cw[i] = w[i];
                }
            }
        }
    }
    const float post = 1.0f / q4_sqrtf(128.0f);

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
                    sum = sum + w0[i] * cw[i];
                } else if (i == k1) {
                    sum = sum + xv * cw[i];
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
            constexpr int NRED = NT / 16;
            float *       red  = reinterpret_cast<float *>(lds) + ((t & 1) * NRED);
            const float   s16  = q4_sum16(it, val * val);
            if (q4_lane16(it) == 0) {
                red[q4_group16(it)] = s16;
            }
            q4_sync(it);
            const int hbase = (NT == 128) ? 0 : ((tid >> 7) * 8);
            float     ss    = red[hbase];
            Q4_UNROLL
            for (int k = 1; k < 8; ++k) {
                ss = ss + red[hbase + k];
            }
            const float scale = 1.0f / q4_sqrtf(ss / 128.0f + a.eps / 128.0f);
            if (c < qk_ch) {
                a.x[(size_t) t * (size_t) cd + (size_t) c] = (val * scale) * post;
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

    float *    ks   = (float *) lds;  // [128] or [4*256] when T <= 4
    float *    qs   = ks + 128;       // [128]
    float *    M    = q4a_gdn_ssm(a, st_rec.slot) + (size_t) row * 128u;
    const bool ma16 = ((uintptr_t) M & 15u) == 0u;
    const int  e0   = 4 * l;
    const int  e1   = 64 + 4 * l;
    float      m0, m1, m2, m3, m4, m5, m6, m7;
    q4g_ld4_stream(M + e0, ma16, m0, m1, m2, m3);
    q4g_ld4_stream(M + e1, ma16, m4, m5, m6, m7);

    const float inv_sqrt_s = 1.0f / q4_sqrtf(128.0f);
    const bool  prestage   = (T <= 4);
    if (prestage) {
        for (int t = 0; t < T; ++t) {
            const float * xt = a.x + (size_t) t * (size_t) cd;
            float *       kt = ks + t * 256;
            if (tid < 128) {
                kt[tid] = xt[kd + kh * 128 + tid];
            } else {
                kt[tid] = xt[kh * 128 + (tid - 128)];
            }
        }
        q4_sync(it);
    }

    for (int t = 0; t < T; ++t) {
        const float * xt = a.x + (size_t) t * (size_t) cd;
        const float * kt = prestage ? (ks + t * 256) : ks;
        const float * qt = prestage ? (kt + 128) : qs;
        if (!prestage) {
            if (tid < 128) {
                ks[tid] = xt[kd + kh * 128 + tid];
            } else {
                qs[tid - 128] = xt[kh * 128 + (tid - 128)];
            }
            q4_sync(it);
        }

        const float eg = q4g_fast_expf(a.g[(size_t) t * (size_t) a.Hv + (size_t) h]);
        const float bt = a.beta[(size_t) t * (size_t) a.Hv + (size_t) h];
        const float vj = xt[2 * kd + h * 128 + j];

        float k0, k1, k2, k3, k4, k5, k6, k7;
        q4h_ld4(kt + e0, true, k0, k1, k2, k3);
        q4h_ld4(kt + e1, true, k4, k5, k6, k7);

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
            float *    Mw   = q4a_gdn_ssm_win(a, t) + (size_t) row * 128u;
            const bool wa16 = ((uintptr_t) Mw & 15u) == 0u;
            q4g_st4_stream(Mw + e0, wa16, m0, m1, m2, m3);
            q4g_st4_stream(Mw + e1, wa16, m4, m5, m6, m7);
        }

        float q0, q1, q2, q3, q4, q5, q6, q7;
        q4h_ld4(qt + e0, true, q0, q1, q2, q3);
        q4h_ld4(qt + e1, true, q4, q5, q6, q7);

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
        if (!prestage && t + 1 < T) {
            q4_sync(it);
        }
    }

    q4g_st4_stream(M + e0, ma16, m0, m1, m2, m3);
    q4g_st4_stream(M + e1, ma16, m4, m5, m6, m7);
}

// Grid: (Hv / (NT/128), T_cap) blocks of NT in {128, 256} threads (1 or 2 value heads of 128 per block)
template <int NT>
Q4_DEV void q4k_gdn_out_t1(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_out_t1: NT is 128 or 256");
    const int t = it.by();
    if (t >= a.seq.step->T) {
        return;
    }
    const int  tid = it.tid();
    const int  h   = (NT == 128) ? it.bx() : (it.bx() * 2 + (tid >> 7));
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
    const int hbase = (NT == 128) ? 0 : ((tid >> 7) * 8);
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

inline bool q4g_gdn_conv_prep_pf_supported(const q4a_gdn & a) {
    return a.seq.T_cap > 8 && a.S == 128 && a.dc >= 1 && a.dc <= Q4K_GDN_DC_MAX && a.x_raw == nullptr &&
           a.st.win == nullptr && a.Hk > 0 && a.Hv > 0;
}

inline bool q4g_gdn_out_pf_supported(const q4a_gdn & a) {
    return a.seq.T_cap > 8 && a.S == 128 && a.Hv > 0;
}

void q4g_gdn_step_t1(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_step_t1_v2(q4g_stream_t s, const q4a_gdn & a, int n_cu);
void q4g_gdn_conv_prep_pf(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_out_pf(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_fast_check();
