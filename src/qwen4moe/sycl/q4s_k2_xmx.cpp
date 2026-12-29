// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_k2_xmx.cpp - Intel Xe2+ FP16 XMX shared (non-FITQ) prompt kernels behind MAYA_Q4_GPU_KERNELS2.
// Compiled in the Xe2+ AOT object library (q4_sycl_xmx) when Xe2+ targets are present; compiles to safe false-stub
// fallbacks on pure Xe1 / non-XMX targets. Zero FP64, zero hardcoded card constants, pure capability probing.

#include "q4s_k2_xmx.h"

#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16

#include "../gpu/q4k_attn.h"
#include "../gpu/q4k_gdn.h"
#include "q4s_xmx.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

class q4s_k2_k_gdn_wy_mat;
template <int PAIR> class q4s_k2_k_gdn_wy_mat_p;
template <int TILE_S> class q4s_k2_k_gdn_wy_state;
class q4s_k2_k_attn_pf;

namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
using half_t = sycl::half;

constexpr int q4s_k2_gdn_c    = Q4A_GDN_WY_C;  // 64
constexpr int q4s_k2_gdn_kstr = 72;            // 64 + 8 padding (16B aligned)
constexpr int q4s_k2_gdn_mstr = 136;           // 128 + 8 padding (16B aligned)
constexpr int q4s_k2_gdn_cp   = q4s_k2_gdn_c + 1;
constexpr int q4s_k2_gdn_nt   = 256;

// Compact L2-hot FP16+FP32 chunk layout inside tc_scratch (256B aligned per head block):
// Per key-head (kh = 0..Hk-1) in chunk c_loc:
//   K16[64][S] halfs | scK[64] floats | Q16[64][S] halfs | scQ[64] floats
// Per value-head (h = 0..Hv-1) in chunk c_loc:
//   Wk16[64][S] halfs | scWk[64] floats | Uv[64][S] floats | Wq16[64][64] halfs | scWq[64] floats | eG[64] | dC[64]
inline size_t q4s_k2_align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

inline size_t q4s_k2_kh_bytes(int S) {
    return q4s_k2_align256(2u * ((size_t) q4s_k2_gdn_c * (size_t) S * sizeof(half_t) +
                                 (size_t) q4s_k2_gdn_c * sizeof(float)));
}

inline size_t q4s_k2_vh_bytes(int S) {
    const size_t wk_b = (size_t) q4s_k2_gdn_c * (size_t) S * sizeof(half_t) + (size_t) q4s_k2_gdn_c * sizeof(float);
    const size_t uv_b = (size_t) q4s_k2_gdn_c * (size_t) S * sizeof(float);
    const size_t wq_b = (size_t) q4s_k2_gdn_c * (size_t) q4s_k2_gdn_c * sizeof(half_t) +
                        3u * (size_t) q4s_k2_gdn_c * sizeof(float);  // scWq, eG, dC
    return q4s_k2_align256(wk_b + uv_b + wq_b);
}

inline size_t q4s_k2_chunk_bytes(int Hk, int Hv, int S) {
    return (size_t) Hk * q4s_k2_kh_bytes(S) + (size_t) Hv * q4s_k2_vh_bytes(S);
}

struct q4s_k2_kh_ptrs {
    half_t * K16;
    float *  scK;
    half_t * Q16;
    float *  scQ;
};

struct q4s_k2_vh_ptrs {
    half_t * Wk16;
    float *  scWk;
    float *  Uv;
    half_t * Wq16;
    float *  scWq;
    float *  eG;
    float *  dC;
};

inline q4s_k2_kh_ptrs q4s_k2_get_kh(uint8_t * base, int c_loc, int kh, int Hk, int Hv, int S) {
    uint8_t * p = base + (size_t) c_loc * q4s_k2_chunk_bytes(Hk, Hv, S) + (size_t) kh * q4s_k2_kh_bytes(S);
    q4s_k2_kh_ptrs r{};
    r.K16 = reinterpret_cast<half_t *>(p); p += (size_t) q4s_k2_gdn_c * (size_t) S * sizeof(half_t);
    r.scK = reinterpret_cast<float *>(p);  p += (size_t) q4s_k2_gdn_c * sizeof(float);
    r.Q16 = reinterpret_cast<half_t *>(p); p += (size_t) q4s_k2_gdn_c * (size_t) S * sizeof(half_t);
    r.scQ = reinterpret_cast<float *>(p);
    return r;
}

inline q4s_k2_vh_ptrs q4s_k2_get_vh(uint8_t * base, int c_loc, int h, int Hk, int Hv, int S) {
    uint8_t * p = base + (size_t) c_loc * q4s_k2_chunk_bytes(Hk, Hv, S) +
                  (size_t) Hk * q4s_k2_kh_bytes(S) + (size_t) h * q4s_k2_vh_bytes(S);
    q4s_k2_vh_ptrs r{};
    r.Wk16 = reinterpret_cast<half_t *>(p); p += (size_t) q4s_k2_gdn_c * (size_t) S * sizeof(half_t);
    r.scWk = reinterpret_cast<float *>(p);  p += (size_t) q4s_k2_gdn_c * sizeof(float);
    r.Uv   = reinterpret_cast<float *>(p);  p += (size_t) q4s_k2_gdn_c * (size_t) S * sizeof(float);
    r.Wq16 = reinterpret_cast<half_t *>(p); p += (size_t) q4s_k2_gdn_c * (size_t) q4s_k2_gdn_c * sizeof(half_t);
    r.scWq = reinterpret_cast<float *>(p);  p += (size_t) q4s_k2_gdn_c * sizeof(float);
    r.eG   = reinterpret_cast<float *>(p);  p += (size_t) q4s_k2_gdn_c * sizeof(float);
    r.dC   = reinterpret_cast<float *>(p);
    return r;
}

constexpr size_t q4s_k2_gdn_mat_lds() {
    constexpr size_t s1 = 2u * (size_t) q4s_k2_gdn_c * q4s_k2_gdn_mstr * sizeof(half_t) +
                          (2u * (size_t) q4s_k2_gdn_c + 16u * 128u) * sizeof(float) + 256u;
    constexpr size_t s2 = (2u * (size_t) q4s_k2_gdn_c * q4s_k2_gdn_cp + 3u * (size_t) q4s_k2_gdn_c) * sizeof(float) + 256u;
    return s1 > s2 ? s1 : s2;
}

template <int TILE_S>
constexpr size_t q4s_k2_gdn_state_lds() {
    // Permanent: smM_f32[TILE_S][128] + smU[64][TILE_S+1] + eG+dC+scA+scB (4*64) + wb[16][128]
    // Scratch: ONLY smM16[TILE_S][136] (max of Step1 smM16, Step2 smU16[64][TILE_S+8], Step3 smUt[TILE_S][72])!
    // Wk16, Q16, Wq16, K16 are loaded DIRECTLY from L2/global via Xe2 hardware 2D block loads (ZERO SLM)!
    constexpr int    nt    = (TILE_S == 16) ? 128 : 256;
    constexpr size_t u_str = (size_t) (TILE_S + 1);
    constexpr size_t perm  = (((size_t) TILE_S * 128u + (size_t) q4s_k2_gdn_c * u_str + 4u * (size_t) q4s_k2_gdn_c +
                               (size_t) (nt / 16) * 128u) * sizeof(float) + 63u) & ~(size_t) 63u;
    constexpr size_t s1    = (size_t) TILE_S * q4s_k2_gdn_mstr * sizeof(half_t) + 64u;
    constexpr size_t s2    = (size_t) q4s_k2_gdn_c * (size_t) (TILE_S + 8) * sizeof(half_t) + 64u;
    constexpr size_t s3    = (size_t) TILE_S * q4s_k2_gdn_kstr * sizeof(half_t) + 64u;
    constexpr size_t smax  = (s1 > s2 ? (s1 > s3 ? s1 : s3) : (s2 > s3 ? s2 : s3));
    return perm + smax + 128u;
}

inline bool q4s_k2_f16_xmx_probe(sycl::queue & q) {
    try {
        const sycl::device dev = q.get_device();
        if (!dev.is_gpu()) {
            return false;
        }
        static std::mutex                                 mu;
        static std::vector<std::pair<sycl::device, bool>> cache;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
        }
        bool ok = sycl::is_compatible<q4s_k2_k_gdn_wy_mat_p<1>>(dev) &&
                  sycl::is_compatible<q4s_k2_k_gdn_wy_mat_p<2>>(dev) &&
                  sycl::is_compatible<q4s_k2_k_gdn_wy_state<32>>(dev) &&
                  sycl::is_compatible<q4s_k2_k_gdn_wy_state<16>>(dev);
        if (ok) {
            namespace ex      = sycl::ext::oneapi::experimental;
            bool       has_fp = false;
            const auto combos = dev.get_info<ex::info::device::matrix_combinations>();
            for (const auto & c : combos) {
                if (c.atype == ex::matrix::matrix_type::fp16 && c.btype == ex::matrix::matrix_type::fp16 &&
                    c.ctype == ex::matrix::matrix_type::fp32 && c.dtype == ex::matrix::matrix_type::fp32) {
                    const bool m_ok = (c.msize == 8u || (c.msize == 0u && c.max_msize >= 8u));
                    const bool n_ok = (c.nsize == 16u || (c.nsize == 0u && c.max_nsize >= 16u));
                    const bool k_ok = (c.ksize == 16u || (c.ksize == 0u && c.max_ksize >= 16u));
                    if (m_ok && n_ok && k_ok) {
                        has_fp = true;
                        break;
                    }
                }
            }
            ok = has_fp;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
            cache.emplace_back(dev, ok);
        }
        return ok;
    } catch (const sycl::exception &) {
        return false;
    }
}

inline size_t q4s_k2_dev_lds(sycl::queue & q, const q4_gpu_caps * caps) {
    if (caps != nullptr && caps->smem_per_block > 0u) {
        return caps->smem_per_block;
    }
    try {
        return (size_t) q.get_device().get_info<sycl::info::device::local_mem_size>();
    } catch (const sycl::exception &) {
        return 0u;
    }
}

inline int q4s_k2_gdn_expo(float amax) {
    const uint32_t u  = q4_as_u32(amax);
    const int      be = (int) ((u >> 23) & 0xffu);
    if (be == 0 || be == 255) {
        return 0;
    }
    int e = (be - 127) - 3;
    if (e < -100) {
        e = -100;
    }
    if (e > 100) {
        e = 100;
    }
    return e;
}

inline float q4s_k2_gdn_pow2(int e) {
    return q4_as_f32((uint32_t) (e + 127) << 23);
}

inline uint32_t q4s_k2_pack_h2(float a, float b) {
    const half_t   ha = static_cast<half_t>(a);
    const half_t   hb = static_cast<half_t>(b);
    const uint16_t ua = sycl::bit_cast<uint16_t>(ha);
    const uint16_t ub = sycl::bit_cast<uint16_t>(hb);
    return (uint32_t) ua | ((uint32_t) ub << 16);
}

template <class T>
inline sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>
q4s_k2_lptr(T * p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

template <class T>
inline sycl::multi_ptr<T, sycl::access::address_space::global_space, sycl::access::decorated::no>
q4s_k2_gptr(T * p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

template <int NT>
inline void q4s_k2_quant_rows_128(const q4_item & it, const sycl::sub_group & sg, const float * src, int64_t ld_row,
                                  int n_rows, int valid_rows, int S, half_t * dst, int dst_str, float * dst_sc,
                                  half_t * g_copy = nullptr, float * g_sc = nullptr) {
    constexpr int NSG = NT / 16;
    const int     sgi = it.tid() >> 4;
    const int     ln  = it.tid() & 15;
    const bool    a16 = (((uintptr_t) src & 15u) == 0u) && ((ld_row & 3) == 0);
    const int     c0  = ln * 4;
    const int     c1  = 64 + ln * 4;

    for (int r = sgi; r < n_rows; r += NSG) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        if (r < valid_rows) {
            const float * rp = src + (int64_t) r * ld_row;
            if (c0 + 3 < S) {
                if (a16) {
                    const sycl::float4 f = *reinterpret_cast<const sycl::float4 *>(rp + c0);
                    v0 = f.x(); v1 = f.y(); v2 = f.z(); v3 = f.w();
                } else {
                    v0 = rp[c0 + 0]; v1 = rp[c0 + 1]; v2 = rp[c0 + 2]; v3 = rp[c0 + 3];
                }
            }
            if (c1 + 3 < S) {
                if (a16) {
                    const sycl::float4 f = *reinterpret_cast<const sycl::float4 *>(rp + c1);
                    v4 = f.x(); v5 = f.y(); v6 = f.z(); v7 = f.w();
                } else {
                    v4 = rp[c1 + 0]; v5 = rp[c1 + 1]; v6 = rp[c1 + 2]; v7 = rp[c1 + 3];
                }
            }
        }
        float amax = q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3)));
        amax       = q4_max(amax, q4_max(q4_max(q4_fabsf(v4), q4_fabsf(v5)), q4_max(q4_fabsf(v6), q4_fabsf(v7))));
        amax       = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        const int   e      = q4s_k2_gdn_expo(amax);
        const float sc     = q4s_k2_gdn_pow2(e);
        const float sc_inv = q4s_k2_gdn_pow2(-e);
        if (ln == 0) {
            dst_sc[r] = sc;
            if (g_sc != nullptr) {
                g_sc[r] = sc;
            }
        }
        const uint32_t p0 = q4s_k2_pack_h2(v0 * sc_inv, v1 * sc_inv);
        const uint32_t p1 = q4s_k2_pack_h2(v2 * sc_inv, v3 * sc_inv);
        const uint32_t p2 = q4s_k2_pack_h2(v4 * sc_inv, v5 * sc_inv);
        const uint32_t p3 = q4s_k2_pack_h2(v6 * sc_inv, v7 * sc_inv);
        uint32_t * out0   = reinterpret_cast<uint32_t *>(dst + (size_t) r * (size_t) dst_str + c0);
        uint32_t * out1   = reinterpret_cast<uint32_t *>(dst + (size_t) r * (size_t) dst_str + c1);
        out0[0]           = p0;
        out0[1]           = p1;
        out1[0]           = p2;
        out1[1]           = p3;
        if (g_copy != nullptr) {
            if (c0 + 3 < S) {
                uint32_t * g0 = reinterpret_cast<uint32_t *>(g_copy + (size_t) r * (size_t) S + c0);
                g0[0] = p0; g0[1] = p1;
            }
            if (c1 + 3 < S) {
                uint32_t * g1 = reinterpret_cast<uint32_t *>(g_copy + (size_t) r * (size_t) S + c1);
                g1[0] = p2; g1[1] = p3;
            }
        }
    }
}

// ============================================================================================================
// 1A. Chunk-form WY GDN Part 1: writes compact L2-hot FP16 (K16, Q16, Wk16, Wq16) + FP32 Uv, eG, dC.
//     PAIR == 2 (when Hv == 2 * Hk): computes K/Q staging + KK + QK ONCE per key head for both value heads
//     (h = kh and h = kh + Hk) and reuses L2-hot K16 directly via 2D block loads in Stage 4!
// ============================================================================================================
template <int PAIR>
inline void q4s_k2_gdn_wy_mat_body(const q4_item & it, unsigned char * lds, const q4a_gdn & a, uint8_t * wy_raw,
                                   int chunk0) {
    static_assert(PAIR == 1 || PAIR == 2, "q4s_k2_gdn_wy_mat_body: PAIR is 1 or 2");
    constexpr int C    = q4s_k2_gdn_c;
    constexpr int KSTR = q4s_k2_gdn_kstr;
    constexpr int MSTR = q4s_k2_gdn_mstr;
    constexpr int CP   = q4s_k2_gdn_cp;
    constexpr int NT   = q4s_k2_gdn_nt;

    const int T     = a.seq.step->T;
    const int c_loc = it.bx();
    const int c     = chunk0 + c_loc;
    const int h0    = it.by();
    const int t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int             Cc  = q4_min(C, T - t0);
    const int             S   = a.S;
    const int             Hk  = a.Hk;
    const int             Hv  = a.Hv;
    const int             kh  = (PAIR == 2) ? h0 : (h0 % Hk);
    const int             kd  = q4a_gdn_kd(a);
    const int             cd  = q4a_gdn_cd(a);
    const int             tid = it.tid();
    const int             sgi = tid >> 4;
    const int             ln  = tid & 15;
    const sycl::sub_group sg  = it.ndi.get_sub_group();

    const float * xk = a.x + (size_t) t0 * (size_t) cd + kd + kh * S;
    const float * xq = a.x + (size_t) t0 * (size_t) cd + kh * S;

    const q4s_k2_kh_ptrs kp       = q4s_k2_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);
    const bool           write_kq = (PAIR == 2) || (h0 < Hk);

    const int sg_m = sgi >> 2;
    const int sg_n = sgi & 3;
    const int y0   = sg_m * 16;
    const int x0   = sg_n * 16;
    const int cc   = x0 + ln;

    // Stage 1 (ONCE per key head!): quantize K, Q + mirror K16/Q16 to L2 scratch + compute KK and QK
    half_t * smK = reinterpret_cast<half_t *>(lds);
    half_t * smQ = smK + (size_t) C * MSTR;
    float *  scK = reinterpret_cast<float *>(lds + 2u * (size_t) C * MSTR * sizeof(half_t));
    float *  scQ = scK + C;
    float *  wb  = scQ + C + (size_t) sgi * 128u;

    q4s_k2_quant_rows_128<NT>(it, sg, xk, cd, C, Cc, S, smK, MSTR, scK, write_kq ? kp.K16 : nullptr,
                              write_kq ? kp.scK : nullptr);
    q4s_k2_quant_rows_128<NT>(it, sg, xq, cd, C, Cc, S, smQ, MSTR, scQ, write_kq ? kp.Q16 : nullptr,
                              write_kq ? kp.scQ : nullptr);
    q4_sync(it);

    float acc_kk[2][8];
    float acc_qk[2][8];
    {
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d0, d1;
        mx::joint_matrix_fill(sg, d0, 0.0f);
        mx::joint_matrix_fill(sg, d1, 0.0f);
        for (int ks = 0; ks < S; ks += 16) {
            mx::joint_matrix_load(sg, fb, q4s_k2_lptr(smK + (size_t) x0 * MSTR + ks), MSTR);
            mx::joint_matrix_load(sg, fa, q4s_k2_lptr(smK + (size_t) (y0 + 0) * MSTR + ks), MSTR);
            mx::joint_matrix_mad(sg, d0, fa, fb, d0);
            mx::joint_matrix_load(sg, fa, q4s_k2_lptr(smK + (size_t) (y0 + 8) * MSTR + ks), MSTR);
            mx::joint_matrix_mad(sg, d1, fa, fb, d1);
        }
        const float sc_c = scK[cc];
        mx::joint_matrix_store(sg, d0, q4s_k2_lptr(wb), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
            acc_kk[0][rr] = wb[rr * 16 + ln] * scK[y0 + rr] * sc_c;
        }
        sycl::group_barrier(sg);
        mx::joint_matrix_store(sg, d1, q4s_k2_lptr(wb), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
            acc_kk[1][rr] = wb[rr * 16 + ln] * scK[y0 + 8 + rr] * sc_c;
        }
        sycl::group_barrier(sg);

        mx::joint_matrix_fill(sg, d0, 0.0f);
        mx::joint_matrix_fill(sg, d1, 0.0f);
        for (int ks = 0; ks < S; ks += 16) {
            mx::joint_matrix_load(sg, fb, q4s_k2_lptr(smK + (size_t) x0 * MSTR + ks), MSTR);
            mx::joint_matrix_load(sg, fa, q4s_k2_lptr(smQ + (size_t) (y0 + 0) * MSTR + ks), MSTR);
            mx::joint_matrix_mad(sg, d0, fa, fb, d0);
            mx::joint_matrix_load(sg, fa, q4s_k2_lptr(smQ + (size_t) (y0 + 8) * MSTR + ks), MSTR);
            mx::joint_matrix_mad(sg, d1, fa, fb, d1);
        }
        mx::joint_matrix_store(sg, d0, q4s_k2_lptr(wb), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
            acc_qk[0][rr] = wb[rr * 16 + ln] * scQ[y0 + rr] * sc_c;
        }
        sycl::group_barrier(sg);
        mx::joint_matrix_store(sg, d1, q4s_k2_lptr(wb), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
            acc_qk[1][rr] = wb[rr * 16 + ln] * scQ[y0 + 8 + rr] * sc_c;
        }
    }
    const int   col_c0 = ln * 4;
    float       sck_l[4];
    Q4_UNROLL for (int j = 0; j < 4; ++j) {
        sck_l[j] = scK[col_c0 + j];
    }
    q4_sync(it);

    // Loop over the 1 or 2 value heads sharing this key head (keeps SLM <= 43.5 KiB -> 2 WGs/Xe-core)
    for (int pi = 0; pi < PAIR; ++pi) {
        const int            h  = h0 + pi * Hk;
        const float *        xv = a.x + (size_t) t0 * (size_t) cd + 2 * kd + h * S;
        const q4s_k2_vh_ptrs vp = q4s_k2_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        // Stage 2: D, Wq16+scWq, A, eG, dC
        float * smP2 = reinterpret_cast<float *>(lds);
        float * smP1 = smP2 + (size_t) C * CP;
        float * smGv = smP1 + (size_t) C * CP;
        float * smBv = smGv + C;
        float * smBw = smBv + C;

        Q4_UNROLL for (int m = 0; m < 2; ++m) {
            Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
                const int r       = y0 + m * 8 + rr;
                smP1[r * CP + cc] = acc_kk[m][rr];
                smP2[r * CP + cc] = acc_qk[m][rr];
            }
        }
        if (tid < C) {
            smGv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * (size_t) Hv + (size_t) h] : 0.0f;
            smBv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * (size_t) Hv + (size_t) h] : 0.0f;
        }
        q4_sync(it);

        if (tid < C) {
            const int r = tid;
            if (r < Cc) {
                for (int s = r; s < C; ++s) {
                    smP1[r * CP + s] = 0.0f;
                }
                for (int s = r + 1; s < C; ++s) {
                    smP2[r * CP + s] = 0.0f;
                }
                float sr = 0.0f;
                for (int s = r - 1; s >= 0; --s) {
                    sr               = sr + smGv[s + 1];
                    const float D    = sycl::native::exp(sr);
                    smP2[r * CP + s] = D * smP2[r * CP + s];
                    smP1[r * CP + s] = (smBv[r] * D) * smP1[r * CP + s];
                    if (r == Cc - 1) {
                        vp.dC[s] = D;
                    }
                }
                const float eg = sycl::native::exp(sr + smGv[0]);
                vp.eG[r]       = eg;
                smBw[r]        = smBv[r] * eg;
                if (r == Cc - 1) {
                    vp.dC[r] = 1.0f;
                }
            } else {
                vp.eG[r] = 0.0f;
                vp.dC[r] = 0.0f;
                smBw[r]  = 0.0f;
                for (int s = 0; s < C; ++s) {
                    smP2[r * CP + s] = 0.0f;
                    smP1[r * CP + s] = 0.0f;
                }
            }
        }
        q4_sync(it);

        // Quantize Wq directly from smP2 into L2-hot Wq16[64][64] + scWq[64]
        for (int r = sgi; r < C; r += 16) {
            const float v0 = smP2[r * CP + col_c0 + 0];
            const float v1 = smP2[r * CP + col_c0 + 1];
            const float v2 = smP2[r * CP + col_c0 + 2];
            const float v3 = smP2[r * CP + col_c0 + 3];
            float       am = q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3)));
            am             = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
            const int   e  = q4s_k2_gdn_expo(am);
            const float si = q4s_k2_gdn_pow2(-e);
            if (ln == 0) {
                vp.scWq[r] = q4s_k2_gdn_pow2(e);
            }
            uint32_t * out = reinterpret_cast<uint32_t *>(vp.Wq16 + (size_t) r * C + col_c0);
            out[0]         = q4s_k2_pack_h2(v0 * si, v1 * si);
            out[1]         = q4s_k2_pack_h2(v2 * si, v3 * si);
        }
        q4_sync(it);

        // Stage 3: TI = (I + A)^-1
        for (int p = tid; p < C * CP; p += NT) {
            smP2[p] = 0.0f;
        }
        q4_sync(it);

        if (tid < C) {
            const int b          = tid >> 4;
            const int lc         = tid & 15;
            const int col        = b * 16 + lc;
            smP2[col * CP + col] = 1.0f;
            for (int lr = lc + 1; lr < 16; ++lr) {
                const int r  = b * 16 + lr;
                float     s_ = 0.0f;
                for (int s = col; s < r; ++s) {
                    s_ = q4_fma(smP1[r * CP + s], smP2[s * CP + col], s_);
                }
                smP2[r * CP + col] = -s_;
            }
        }
        q4_sync(it);

        {
            const int lr  = tid >> 4;
            const int lc  = tid & 15;
            float     z10 = 0.0f, z32 = 0.0f;
            for (int k = lc; k < 16; ++k) {
                z10 = q4_fma(smP1[(16 + lr) * CP + k], smP2[k * CP + lc], z10);
                z32 = q4_fma(smP1[(48 + lr) * CP + (32 + k)], smP2[(32 + k) * CP + (32 + lc)], z32);
            }
            q4_sync(it);
            smP1[(16 + lr) * CP + lc]        = z10;
            smP1[(48 + lr) * CP + (32 + lc)] = z32;
            q4_sync(it);
            float t10 = 0.0f, t32 = 0.0f;
            for (int k = 0; k <= lr; ++k) {
                t10 = q4_fma(smP2[(16 + lr) * CP + (16 + k)], smP1[(16 + k) * CP + lc], t10);
                t32 = q4_fma(smP2[(48 + lr) * CP + (48 + k)], smP1[(48 + k) * CP + (32 + lc)], t32);
            }
            smP2[(16 + lr) * CP + lc]        = -t10;
            smP2[(48 + lr) * CP + (32 + lc)] = -t32;
            q4_sync(it);
        }

        {
            float zv[4];
            Q4_UNROLL for (int e = 0; e < 4; ++e) {
                const int p  = tid + e * NT;
                const int lr = p >> 5;
                const int lc = p & 31;
                float     z  = 0.0f;
                for (int k = lc; k < 32; ++k) {
                    z = q4_fma(smP1[(32 + lr) * CP + k], smP2[k * CP + lc], z);
                }
                zv[e] = z;
            }
            q4_sync(it);
            Q4_UNROLL for (int e = 0; e < 4; ++e) {
                const int p               = tid + e * NT;
                const int lr              = p >> 5;
                const int lc              = p & 31;
                smP1[(32 + lr) * CP + lc] = zv[e];
            }
            q4_sync(it);
            Q4_UNROLL for (int e = 0; e < 4; ++e) {
                const int p  = tid + e * NT;
                const int lr = p >> 5;
                const int lc = p & 31;
                float     t  = 0.0f;
                for (int k = 0; k <= lr; ++k) {
                    t = q4_fma(smP2[(32 + lr) * CP + (32 + k)], smP1[(32 + k) * CP + lc], t);
                }
                smP2[(32 + lr) * CP + lc] = -t;
            }
            q4_sync(it);
        }

        // Stage 4: Wk16+scWk = (TI * diag(bw * scK)) @ K16 (direct global 2D block load if PAIR==2!), Uv = ... @ V
        float ti_r[4][4];
        float bw_l[4], bv_l[4];
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            bw_l[j] = smBw[col_c0 + j];
            bv_l[j] = smBv[col_c0 + j];
        }
        Q4_UNROLL for (int ri = 0; ri < 4; ++ri) {
            const int r = sgi + ri * 16;
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                ti_r[ri][j] = smP2[r * CP + col_c0 + j];
            }
        }
        q4_sync(it);

        half_t * smB = reinterpret_cast<half_t *>(lds);                    // [64][136]
        half_t * smA = smB + (size_t) C * MSTR;                            // [64][72]
        float *  scA = reinterpret_cast<float *>(smA + (size_t) C * KSTR); // [64]
        float *  scB = scA + C;                                            // [64]
        float *  wb4 = scB + C + (size_t) sgi * 128u;                      // [16][128]

        mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major>       fb;
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d_acc;
        const int y4 = (sgi >> 1) * 8;
        const int x4 = (sgi & 1) * 64;

        // 4a. Wk16 + scWk: when PAIR==2, kp.K16 was just written by this same WG -> ZERO xk re-load / re-quant!
        if constexpr (PAIR == 1) {
            q4s_k2_quant_rows_128<NT>(it, sg, xk, cd, C, Cc, S, smB, MSTR, scB);
            q4_sync(it);
        }
        {
            float sc_mul[4];
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                sc_mul[j] = bw_l[j] * ((PAIR == 2) ? sck_l[j] : scB[col_c0 + j]);
            }
            Q4_UNROLL for (int ri = 0; ri < 4; ++ri) {
                const int   r  = sgi + ri * 16;
                const float v0 = ti_r[ri][0] * sc_mul[0];
                const float v1 = ti_r[ri][1] * sc_mul[1];
                const float v2 = ti_r[ri][2] * sc_mul[2];
                const float v3 = ti_r[ri][3] * sc_mul[3];
                float       am = q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3)));
                am             = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
                const int   e  = q4s_k2_gdn_expo(am);
                const float si = q4s_k2_gdn_pow2(-e);
                if (ln == 0) {
                    scA[r] = q4s_k2_gdn_pow2(e);
                }
                uint32_t * out = reinterpret_cast<uint32_t *>(smA + (size_t) r * KSTR + col_c0);
                out[0]         = q4s_k2_pack_h2(v0 * si, v1 * si);
                out[1]         = q4s_k2_pack_h2(v2 * si, v3 * si);
            }
            q4_sync(it);

            if ((sgi & 1) == 0 && ln < 8) {
                vp.scWk[y4 + ln] = scA[y4 + ln];
            }
            for (int n = 0; n < 4; ++n) {
                const int c_base = x4 + n * 16;
                if (c_base >= S) {
                    continue;
                }
                mx::joint_matrix_fill(sg, d_acc, 0.0f);
                for (int ks = 0; ks < Cc; ks += 16) {
                    mx::joint_matrix_load(sg, fa, q4s_k2_lptr(smA + (size_t) y4 * KSTR + ks), KSTR);
                    if constexpr (PAIR == 2) {
                        mx::joint_matrix_load(sg, fb, q4s_k2_gptr(kp.K16 + (size_t) ks * (size_t) S + c_base), S);
                    } else {
                        mx::joint_matrix_load(sg, fb, q4s_k2_lptr(smB + (size_t) ks * MSTR + c_base), MSTR);
                    }
                    mx::joint_matrix_mad(sg, d_acc, fa, fb, d_acc);
                }
                mx::joint_matrix_store(sg, d_acc, q4s_k2_lptr(wb4), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                const int col = c_base + ln;
                if (col < S) {
                    Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
                        const int r = y4 + rr;
                        vp.Wk16[(size_t) r * (size_t) S + col] =
                            (r < Cc) ? static_cast<half_t>(wb4[rr * 16 + ln]) : half_t(0.0f);
                    }
                }
                sycl::group_barrier(sg);
            }
            q4_sync(it);
        }

        // 4b. Uv = (TI * diag(bv * scV)) @ V_hat
        {
            q4s_k2_quant_rows_128<NT>(it, sg, xv, cd, C, Cc, S, smB, MSTR, scB);
            q4_sync(it);

            float sc_mul[4];
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                sc_mul[j] = bv_l[j] * scB[col_c0 + j];
            }
            Q4_UNROLL for (int ri = 0; ri < 4; ++ri) {
                const int   r  = sgi + ri * 16;
                const float v0 = ti_r[ri][0] * sc_mul[0];
                const float v1 = ti_r[ri][1] * sc_mul[1];
                const float v2 = ti_r[ri][2] * sc_mul[2];
                const float v3 = ti_r[ri][3] * sc_mul[3];
                float       am = q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3)));
                am             = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
                const int   e  = q4s_k2_gdn_expo(am);
                const float si = q4s_k2_gdn_pow2(-e);
                if (ln == 0) {
                    scA[r] = q4s_k2_gdn_pow2(e);
                }
                uint32_t * out = reinterpret_cast<uint32_t *>(smA + (size_t) r * KSTR + col_c0);
                out[0]         = q4s_k2_pack_h2(v0 * si, v1 * si);
                out[1]         = q4s_k2_pack_h2(v2 * si, v3 * si);
            }
            q4_sync(it);

            for (int n = 0; n < 4; ++n) {
                const int c_base = x4 + n * 16;
                if (c_base >= S) {
                    continue;
                }
                mx::joint_matrix_fill(sg, d_acc, 0.0f);
                for (int ks = 0; ks < Cc; ks += 16) {
                    mx::joint_matrix_load(sg, fa, q4s_k2_lptr(smA + (size_t) y4 * KSTR + ks), KSTR);
                    mx::joint_matrix_load(sg, fb, q4s_k2_lptr(smB + (size_t) ks * MSTR + c_base), MSTR);
                    mx::joint_matrix_mad(sg, d_acc, fa, fb, d_acc);
                }
                mx::joint_matrix_store(sg, d_acc, q4s_k2_lptr(wb4), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                const int col = c_base + ln;
                if (col < S) {
                    Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
                        const int r = y4 + rr;
                        if (r < Cc) {
                            vp.Uv[(size_t) r * (size_t) S + col] = wb4[rr * 16 + ln] * scA[r];
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
            if (pi + 1 < PAIR) {
                q4_sync(it);
            }
        }
    }
}

// ============================================================================================================
// 1B. Chunk-form WY GDN Part 2: DIRECT Xe2 2D-block global_space loads of Wk16, Q16, Wq16, K16 (4 barriers/chunk!)
//     Supports TILE_S = 16 (NT=128), 32 (NT=256), and 64 (NT=256).
// ============================================================================================================
template <int TILE_S>
inline void q4s_k2_gdn_wy_state_body(const q4_item & it, unsigned char * lds, const q4a_gdn & a, uint8_t * wy_raw,
                                     int chunk0, int nch) {
    static_assert(TILE_S == 16 || TILE_S == 32 || TILE_S == 64, "q4s_k2_gdn_wy_state_body: TILE_S 16, 32 or 64");
    constexpr int C     = q4s_k2_gdn_c;
    constexpr int KSTR  = q4s_k2_gdn_kstr;
    constexpr int MSTR  = q4s_k2_gdn_mstr;
    constexpr int NT    = (TILE_S == 16) ? 128 : 256;
    constexpr int NSG   = NT / 16;
    constexpr int U_STR = TILE_S + 1;
    constexpr int U16S  = TILE_S + 8;

    const int T = a.seq.step->T;
    if (T <= chunk0 * C) {
        return;
    }
    const int S      = a.S;
    const int j0     = it.bx() * TILE_S;
    const int JB_act = q4_min(TILE_S, S - j0);
    if (JB_act <= 0) {
        return;
    }
    const int             h   = it.by();
    const int             Hk  = a.Hk;
    const int             Hv  = a.Hv;
    const int             kh  = h % Hk;
    const int             vd  = q4a_gdn_vd(a);
    const int             tid = it.tid();
    const int             sgi = tid >> 4;
    const int             ln  = tid & 15;
    const sycl::sub_group sg  = it.ndi.get_sub_group();

    constexpr size_t SM_M_F = (size_t) TILE_S * 128u;
    constexpr size_t SM_U_F = (size_t) C * (size_t) U_STR;
    constexpr size_t WB_F   = (size_t) NSG * 128u;
    constexpr size_t PERM_B = ((SM_M_F + SM_U_F + 4u * (size_t) C + WB_F) * sizeof(float) + 63u) & ~(size_t) 63u;

    float *         smM_f32 = reinterpret_cast<float *>(lds);
    float *         smU     = smM_f32 + SM_M_F;
    float *         sm_eG   = smU + SM_U_F;
    float *         sm_dC   = sm_eG + C;
    float *         sm_scA  = sm_dC + C;
    float *         sm_scB  = sm_scA + C;
    float *         wb      = sm_scB + C + (size_t) sgi * 128u;
    unsigned char * scr     = lds + PERM_B;

    // Coalesced float4 load of M_sub[TILE_S][S] into smM_f32[TILE_S][128] ONCE
    float *    M_h  = q4a_gdn_ssm(a, a.seq.step->slot) + ((size_t) h * (size_t) S + (size_t) j0) * (size_t) S;
    const bool ma16 = (((uintptr_t) M_h & 15u) == 0u) && ((S & 3) == 0);
    for (int r = sgi; r < TILE_S; r += NSG) {
        const int c0 = ln * 4;
        const int c1 = 64 + ln * 4;
        if (r < JB_act && c0 + 3 < S) {
            if (ma16) {
                *reinterpret_cast<sycl::float4 *>(smM_f32 + r * 128 + c0) =
                    *reinterpret_cast<const sycl::float4 *>(M_h + (size_t) r * (size_t) S + c0);
            } else {
                Q4_UNROLL for (int k = 0; k < 4; ++k) smM_f32[r * 128 + c0 + k] = M_h[(size_t) r * (size_t) S + c0 + k];
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 4; ++k) smM_f32[r * 128 + c0 + k] = 0.0f;
        }
        if (r < JB_act && c1 + 3 < S) {
            if (ma16) {
                *reinterpret_cast<sycl::float4 *>(smM_f32 + r * 128 + c1) =
                    *reinterpret_cast<const sycl::float4 *>(M_h + (size_t) r * (size_t) S + c1);
            } else {
                Q4_UNROLL for (int k = 0; k < 4; ++k) smM_f32[r * 128 + c1 + k] = M_h[(size_t) r * (size_t) S + c1 + k];
            }
        } else {
            Q4_UNROLL for (int k = 0; k < 4; ++k) smM_f32[r * 128 + c1 + k] = 0.0f;
        }
    }

    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_live = q4_min(nch, (T - chunk0 * C + C - 1) / C);

    // Tile mapping for 64 x TILE_S:
    //   TILE_S = 16 (8 SGs):  8 M x 1 N (1 8x16 tile/SG)
    //   TILE_S = 32 (16 SGs): 8 M x 2 N (1 8x16 tile/SG)
    //   TILE_S = 64 (16 SGs): 4 M (2 vertical 8x16) x 4 N (16 cols) = 2 vertical tiles/SG!
    constexpr int M_PER_SG = (TILE_S == 64) ? 2 : 1;
    const int     sg_m     = (TILE_S == 64) ? (sgi >> 2) : ((TILE_S == 32) ? (sgi >> 1) : sgi);
    const int     sg_n     = (TILE_S == 64) ? (sgi & 3) : ((TILE_S == 32) ? (sgi & 1) : 0);
    const int     y0       = sg_m * (8 * M_PER_SG);
    const int     x0       = sg_n * 16;

    // Tile mapping for Step 3 (TILE_S x 128):
    //   TILE_S = 16 (8 SGs):  2 M x 4 N (loop n=0..1 over 32 cols)
    //   TILE_S = 32 (16 SGs): 4 M x 4 N (loop n=0..1 over 32 cols)
    //   TILE_S = 64 (16 SGs): 4 M (2 vertical 8x16) x 4 N (loop n=0..1 over 32 cols)
    const int y0m = (sgi >> 2) * (8 * M_PER_SG);
    const int x0m = (sgi & 3) * 32;

    for (int c_loc = 0; c_loc < nch_live; ++c_loc) {
        const int            c  = chunk0 + c_loc;
        const int            t0 = c * C;
        const int            Cc = q4_min(C, T - t0);
        const q4s_k2_kh_ptrs kp = q4s_k2_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);
        const q4s_k2_vh_ptrs vp = q4s_k2_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        if (tid < C) {
            sm_eG[tid] = tid < Cc ? vp.eG[tid] : 0.0f;
            sm_dC[tid] = tid < Cc ? (vp.dC[tid] * kp.scK[tid]) : 0.0f;  // pre-fold scK for Step 3!
        }

        // Step 1: quantize M_sub -> smM16 ONCE; compute u = Uv - Wk16@M^T AND acc_o = eG*(Q16@M^T) via 2D block loads!
        float acc_o[M_PER_SG][8];
        {
            half_t * smM16 = reinterpret_cast<half_t *>(scr);
            q4s_k2_quant_rows_128<NT>(it, sg, smM_f32, 128, TILE_S, JB_act, S, smM16, MSTR, sm_scB);
            q4_sync(it);  // Barrier 1

            mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
            mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> du[M_PER_SG];
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> dq[M_PER_SG];
            Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                mx::joint_matrix_fill(sg, du[m], 0.0f);
                mx::joint_matrix_fill(sg, dq[m], 0.0f);
            }
            for (int ks = 0; ks < S; ks += 16) {
                mx::joint_matrix_load(sg, fb, q4s_k2_lptr(smM16 + (size_t) x0 * MSTR + ks), MSTR);
                Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                    mx::joint_matrix_load(sg, fa, q4s_k2_gptr(vp.Wk16 + (size_t) (y0 + m * 8) * (size_t) S + ks), S);
                    mx::joint_matrix_mad(sg, du[m], fa, fb, du[m]);
                    mx::joint_matrix_load(sg, fa, q4s_k2_gptr(kp.Q16 + (size_t) (y0 + m * 8) * (size_t) S + ks), S);
                    mx::joint_matrix_mad(sg, dq[m], fa, fb, dq[m]);
                }
            }
            const int   cc = x0 + ln;
            const float sb = sm_scB[cc];
            Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                mx::joint_matrix_store(sg, du[m], q4s_k2_lptr(wb), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
                    const int r = y0 + m * 8 + rr;
                    smU[r * U_STR + cc] =
                        (r < Cc && cc < JB_act)
                            ? (vp.Uv[(size_t) r * (size_t) S + j0 + cc] - wb[rr * 16 + ln] * vp.scWk[r] * sb)
                            : 0.0f;
                }
                sycl::group_barrier(sg);
                mx::joint_matrix_store(sg, dq[m], q4s_k2_lptr(wb), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
                    const int r   = y0 + m * 8 + rr;
                    acc_o[m][rr]  = (wb[rr * 16 + ln] * kp.scQ[r] * sb) * sm_eG[r];
                }
                sycl::group_barrier(sg);
            }
            q4_sync(it);  // Barrier 2
        }

        // Step 2: o = scale * (acc_o + Wq16 @ smU16) — Wq16 direct global_space 2D block load!
        {
            half_t * smU16 = reinterpret_cast<half_t *>(scr);
            // Quantize smU[64][TILE_S] column-wise (1 SG per col for TILE_S<=16, 2/4 cols per SG for 32/64)
            const int r0 = ln * 4;
            for (int j = sgi; j < TILE_S; j += NSG) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                if (j < JB_act) {
                    v0 = smU[(r0 + 0) * U_STR + j];
                    v1 = smU[(r0 + 1) * U_STR + j];
                    v2 = smU[(r0 + 2) * U_STR + j];
                    v3 = smU[(r0 + 3) * U_STR + j];
                }
                float am = q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3)));
                am       = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
                const int   e  = q4s_k2_gdn_expo(am);
                const float si = q4s_k2_gdn_pow2(-e);
                if (ln == 0) {
                    sm_scB[j] = q4s_k2_gdn_pow2(e);
                }
                smU16[(size_t) (r0 + 0) * U16S + j] = static_cast<half_t>(v0 * si);
                smU16[(size_t) (r0 + 1) * U16S + j] = static_cast<half_t>(v1 * si);
                smU16[(size_t) (r0 + 2) * U16S + j] = static_cast<half_t>(v2 * si);
                smU16[(size_t) (r0 + 3) * U16S + j] = static_cast<half_t>(v3 * si);
            }
            q4_sync(it);  // Barrier 3

            mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
            mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major>       fb;
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d_acc[M_PER_SG];
            Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                mx::joint_matrix_fill(sg, d_acc[m], 0.0f);
            }
            for (int ks = 0; ks < Cc; ks += 16) {
                mx::joint_matrix_load(sg, fb, q4s_k2_lptr(smU16 + (size_t) ks * U16S + x0), U16S);
                Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                    mx::joint_matrix_load(sg, fa, q4s_k2_gptr(vp.Wq16 + (size_t) (y0 + m * 8) * C + ks), C);
                    mx::joint_matrix_mad(sg, d_acc[m], fa, fb, d_acc[m]);
                }
            }
            const int   cc = x0 + ln;
            const float sb = sm_scB[cc];
            Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                mx::joint_matrix_store(sg, d_acc[m], q4s_k2_lptr(wb), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                if (cc < JB_act) {
                    Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
                        const int r = y0 + m * 8 + rr;
                        if (r < Cc) {
                            const float v = acc_o[m][rr] + wb[rr * 16 + ln] * vp.scWq[r] * sb;
                            a.o[(size_t) (t0 + r) * (size_t) vd + (size_t) (h * S + j0 + cc)] = scale * v;
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
            q4_sync(it);  // Barrier 4
        }

        // Step 3: M_sub = eG[Cc - 1] * M_sub + smUt @ K16 — K16 direct global_space 2D block load!
        {
            const float egl  = sm_eG[Cc - 1];
            half_t *    smUt = reinterpret_cast<half_t *>(scr);
            const int   c0   = ln * 4;
            const float w0   = sm_dC[c0 + 0];
            const float w1   = sm_dC[c0 + 1];
            const float w2   = sm_dC[c0 + 2];
            const float w3   = sm_dC[c0 + 3];

            for (int j = sgi; j < TILE_S; j += NSG) {
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                if (j < JB_act) {
                    v0 = w0 * smU[(c0 + 0) * U_STR + j];
                    v1 = w1 * smU[(c0 + 1) * U_STR + j];
                    v2 = w2 * smU[(c0 + 2) * U_STR + j];
                    v3 = w3 * smU[(c0 + 3) * U_STR + j];
                }
                float am = q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3)));
                am       = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
                const int   e  = q4s_k2_gdn_expo(am);
                const float si = q4s_k2_gdn_pow2(-e);
                if (ln == 0) {
                    sm_scA[j] = q4s_k2_gdn_pow2(e);
                }
                uint32_t * out = reinterpret_cast<uint32_t *>(smUt + (size_t) j * KSTR + c0);
                out[0]         = q4s_k2_pack_h2(v0 * si, v1 * si);
                out[1]         = q4s_k2_pack_h2(v2 * si, v3 * si);
            }
            q4_sync(it);  // Barrier 5

            mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
            mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major>       fb;
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d_acc[M_PER_SG];

            for (int n = 0; n < 2; ++n) {
                const int col_base = x0m + n * 16;
                if (col_base >= S) {
                    continue;
                }
                Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                    mx::joint_matrix_fill(sg, d_acc[m], 0.0f);
                }
                for (int ks = 0; ks < Cc; ks += 16) {
                    mx::joint_matrix_load(sg, fb, q4s_k2_gptr(kp.K16 + (size_t) ks * (size_t) S + col_base), S);
                    Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                        mx::joint_matrix_load(sg, fa, q4s_k2_lptr(smUt + (size_t) (y0m + m * 8) * KSTR + ks), KSTR);
                        mx::joint_matrix_mad(sg, d_acc[m], fa, fb, d_acc[m]);
                    }
                }
                const int col = col_base + ln;
                Q4_UNROLL for (int m = 0; m < M_PER_SG; ++m) {
                    mx::joint_matrix_store(sg, d_acc[m], q4s_k2_lptr(wb), 16, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    Q4_UNROLL for (int rr = 0; rr < 8; ++rr) {
                        const int r            = y0m + m * 8 + rr;
                        smM_f32[r * 128 + col] = smM_f32[r * 128 + col] * egl + wb[rr * 16 + ln] * sm_scA[r];
                    }
                    sycl::group_barrier(sg);
                }
            }
            q4_sync(it);  // Barrier 6
        }
    }

    // Coalesced float4 store of M_sub[TILE_S][S] back to global state
    for (int r = sgi; r < JB_act; r += NSG) {
        const int c0 = ln * 4;
        const int c1 = 64 + ln * 4;
        if (c0 + 3 < S) {
            if (ma16) {
                *reinterpret_cast<sycl::float4 *>(M_h + (size_t) r * (size_t) S + c0) =
                    *reinterpret_cast<const sycl::float4 *>(smM_f32 + r * 128 + c0);
            } else {
                Q4_UNROLL for (int k = 0; k < 4; ++k) M_h[(size_t) r * (size_t) S + c0 + k] = smM_f32[r * 128 + c0 + k];
            }
        }
        if (c1 + 3 < S) {
            if (ma16) {
                *reinterpret_cast<sycl::float4 *>(M_h + (size_t) r * (size_t) S + c1) =
                    *reinterpret_cast<const sycl::float4 *>(smM_f32 + r * 128 + c1);
            } else {
                Q4_UNROLL for (int k = 0; k < 4; ++k) M_h[(size_t) r * (size_t) S + c1 + k] = smM_f32[r * 128 + c1 + k];
            }
        }
    }
}

inline int q4s_k2_gdn_batch_chunks(const q4a_gdn & a, const q4_gpu_caps * caps) {
    const size_t cache = caps != nullptr ? caps->cache_bytes() : 0u;
    if (cache == 0u) {
        return 1;
    }
    const int    nch_tot = (a.seq.T_cap + q4s_k2_gdn_c - 1) / q4s_k2_gdn_c;
    const size_t per_ch  = q4s_k2_chunk_bytes(a.Hk, a.Hv, a.S);
    const size_t budget  = (cache * 3u) / 4u;
    int          bch     = per_ch > 0u ? (int) (budget / per_ch) : 1;
    if (bch < 1) {
        bch = 1;
    }
    if (bch > nch_tot) {
        bch = nch_tot;
    }
    return bch;
}

// ============================================================================================================
// 2. 8-Query (BM=64, BK=32) Xe2+ FP16 XMX Flash Attention & Union-of-Pools Sparse QSA Prefill (hd=256, grp=8)
//    - Zero split-K in QK^T (16 SGs = 8x2 cover all 64x32 scores across full D=256).
//    - Vectorized 128-bit Q8_0 KV dequantization (2x q4f_ld16 instead of 32 byte loads).
//    - Hardware sycl::native::exp2 online softmax with pre-scaled LOG2E.
//    - Persistent XMX accumulator registers o_acc[8] in 256-GRF mode: skips PV SLM round-trips & SG barriers
//      whenever an 8-row query block has no new running max (row_a == 1.0f, ~85-90% of tiles at 2K/8K).
//    - Total SLM = 65,008 B <= 64 KiB -> 2 WGs/Xe-core on 128 KiB SLM.
// ============================================================================================================
constexpr int q4s_k2_apf_nt   = 256;
constexpr int q4s_k2_apf_hd   = 256;
constexpr int q4s_k2_apf_grp  = 8;
constexpr int q4s_k2_apf_bq   = 8;
constexpr int q4s_k2_apf_bm   = q4s_k2_apf_bq * q4s_k2_apf_grp;  // 64
constexpr int q4s_k2_apf_bk   = 32;
constexpr int q4s_k2_apf_qstr = 264;  // 256 + 8 halfs (16B aligned, bank-conflict free)
constexpr int q4s_k2_apf_pstr = 32;   // 32 halfs (64B, 16B aligned; keeps total SLM <= 64 KiB)

constexpr size_t q4s_k2_apf_lds() {
    constexpr size_t q_b  = (size_t) q4s_k2_apf_bm * q4s_k2_apf_qstr * sizeof(half_t);  // 33,792
    constexpr size_t kv_b = (size_t) q4s_k2_apf_bk * q4s_k2_apf_qstr * sizeof(half_t);  // 16,896
    constexpr size_t p_b  = (size_t) q4s_k2_apf_bm * q4s_k2_apf_pstr * sizeof(half_t);  //  4,096
    constexpr size_t wb_b = 16u * 128u * sizeof(float);                                 //  8,192
    constexpr size_t meta = 3u * (size_t) q4s_k2_apf_bm * sizeof(float) +               //    768
                            2u * (size_t) q4s_k2_apf_bk * sizeof(void *) +              //    512
                            (size_t) q4s_k2_apf_bk * 3u * sizeof(int32_t) +             //    384
                            (size_t) q4s_k2_apf_bq * 6u * sizeof(int32_t) +             //    192
                            (size_t) q4s_k2_apf_bq * sizeof(void *) +                   //     64
                            (size_t) q4s_k2_apf_bk + 16u + 64u;                         //    112
    return q_b + kv_b + p_b + wb_b + meta;  // 65,008 B <= 65,536 B (64 KiB)
}

Q4S_ALWAYS_INLINE void q4s_k2_apf_load_kv_row(half_t * dst_row, const uint8_t * src_row, uint32_t kt, int b) {
    uint32_t * o2 = reinterpret_cast<uint32_t *>(dst_row + b * 32);
    if (src_row == nullptr) {
        Q4_UNROLL for (int j = 0; j < 16; ++j) {
            o2[j] = 0u;
        }
        return;
    }
    if (kt == q4a_kv_q8_0) {
        const uint8_t * bp = src_row + b * 34;
        const float     d  = q4_f16_to_f32((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
        const uint8_t * qp = bp + 2;
        uint32_t        qw[8];
        if (((uintptr_t) qp & 3u) == 0u) {
            const uint32_t * w = reinterpret_cast<const uint32_t *>(qp);
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                qw[j] = w[j];
            }
        } else if (((uintptr_t) bp & 3u) == 0u) {
            const uint32_t * w  = reinterpret_cast<const uint32_t *>(bp);
            uint32_t         w0 = w[0];
            Q4_UNROLL for (int j = 0; j < 7; ++j) {
                const uint32_t w1 = w[j + 1];
                qw[j]             = (w0 >> 16) | (w1 << 16);
                w0                = w1;
            }
            const uint32_t tail = (uint32_t) bp[32] | ((uint32_t) bp[33] << 8);
            qw[7]               = (w0 >> 16) | (tail << 16);
        } else {
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                qw[j] = (uint32_t) qp[4 * j + 0] | ((uint32_t) qp[4 * j + 1] << 8) |
                        ((uint32_t) qp[4 * j + 2] << 16) | ((uint32_t) qp[4 * j + 3] << 24);
            }
        }
        Q4_UNROLL for (int j = 0; j < 8; ++j) {
            const uint32_t wv = qw[j];
            o2[2 * j + 0] = q4s_k2_pack_h2((float) (int8_t) (wv & 0xFFu) * d,
                                           (float) (int8_t) ((wv >> 8) & 0xFFu) * d);
            o2[2 * j + 1] = q4s_k2_pack_h2((float) (int8_t) ((wv >> 16) & 0xFFu) * d,
                                           (float) (int8_t) (wv >> 24) * d);
        }
    } else {
        const uint8_t * sp = src_row + b * 64;
        if (((uintptr_t) sp & 15u) == 0u) {
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                const q4f_w4 u = q4f_ld16(sp + j * 16);
                o2[4 * j + 0]  = u.v[0];
                o2[4 * j + 1]  = u.v[1];
                o2[4 * j + 2]  = u.v[2];
                o2[4 * j + 3]  = u.v[3];
            }
        } else {
            const uint16_t * h16 = reinterpret_cast<const uint16_t *>(sp);
            Q4_UNROLL for (int j = 0; j < 16; ++j) {
                o2[j] = (uint32_t) h16[2 * j] | ((uint32_t) h16[2 * j + 1] << 16);
            }
        }
    }
}

template <int MASK_MODE>
Q4S_ALWAYS_INLINE void q4s_k2_apf_tile(
    const q4_item & it, const sycl::sub_group & sg, const q4a_attn & a, uint32_t kt, int nc, int c0,
    float scale_log2e, const half_t * Q_hi, half_t * KV_buf, half_t * P_hi, float * wbuf, float * row_m, float * row_l,
    float * row_a, const uint8_t ** kr, const uint8_t ** vr, const int32_t * cpos, const int32_t * qpos,
    const int32_t * qrank, const int32_t * qtail0, const uint8_t * umask,
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> (&o_acc)[8]) {
    (void) cpos;
    (void) qpos;
    (void) qtail0;
    (void) umask;

    const int   tid  = it.tid();
    const int   sgi  = tid >> 4;
    const int   ln   = tid & 15;
    const float ninf = q4k_ninf();
    const int   qk_m = sgi & 7;   // 0..7 -> query row block qk_m * 8
    const int   qk_n = sgi >> 3;  // 0..1 -> KV col block qk_n * 16
    float *     wb   = wbuf + (size_t) sgi * 128u;

    // 1. Load K[32][256] row-major into KV_buf
    q4s_k2_apf_load_kv_row(KV_buf + (size_t) (tid >> 3) * q4s_k2_apf_qstr, kr[tid >> 3], kt, tid & 7);
    q4_sync(it);

    // 2. QK^T (zero split-K: each SG owns one 8x16 output block across full D=256)
    {
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc;
        mx::joint_matrix_fill(sg, acc, 0.0f);
        const half_t * qah = Q_hi + (size_t) (qk_m * 8) * q4s_k2_apf_qstr;
        const half_t * kb  = KV_buf + (size_t) (qk_n * 16) * q4s_k2_apf_qstr;
        Q4_UNROLL for (int dk = 0; dk < q4s_k2_apf_hd; dk += 16) {
            mx::joint_matrix_load(sg, fb, q4s_k2_lptr(kb + dk), q4s_k2_apf_qstr);
            mx::joint_matrix_load(sg, fa, q4s_k2_lptr(qah + dk), q4s_k2_apf_qstr);
            mx::joint_matrix_mad(sg, acc, fa, fb, acc);
        }
        mx::joint_matrix_store(sg, acc, q4s_k2_lptr(wb), 16, mx::layout::row_major);
    }
    q4_sync(it);

    // 3. Load V[32][256] into KV_buf + 4. Online softmax (4 rows per SG, hardware native::exp2)
    q4s_k2_apf_load_kv_row(KV_buf + (size_t) (tid >> 3) * q4s_k2_apf_qstr, vr[tid >> 3], kt, tid & 7);

    {
        const int     c_a  = ln;
        const int     c_b  = ln + 16;
        const int     cl_a = c0 + c_a;
        const int     cl_b = c0 + c_b;
        const int     a0   = (MASK_MODE == 0 && a.kp == 0 && c_a < nc) ? cpos[c_a * 3 + 0] : 0;
        const int     a1   = (MASK_MODE == 0 && a.kp == 0 && c_a < nc) ? cpos[c_a * 3 + 1] : 0;
        const int     a2   = (MASK_MODE == 0 && a.kp == 0 && c_a < nc) ? cpos[c_a * 3 + 2] : 0;
        const int     b0   = (MASK_MODE == 0 && a.kp == 0 && c_b < nc) ? cpos[c_b * 3 + 0] : 0;
        const int     b1   = (MASK_MODE == 0 && a.kp == 0 && c_b < nc) ? cpos[c_b * 3 + 1] : 0;
        const int     b2   = (MASK_MODE == 0 && a.kp == 0 && c_b < nc) ? cpos[c_b * 3 + 2] : 0;
        const uint8_t um_a = (MASK_MODE == 1 && c_a < nc) ? umask[c_a / a.kp] : 0u;
        const uint8_t um_b = (MASK_MODE == 1 && c_b < nc) ? umask[c_b / a.kp] : 0u;

        Q4_UNROLL for (int ri = 0; ri < 4; ++ri) {
            const int r   = sgi * 4 + ri;
            const int q   = r >> 3;
            const int rk  = qrank[q];
            const int r_l = r & 7;

            bool ok_a;
            bool ok_b;
            if constexpr (MASK_MODE == 0) {
                ok_a = (c_a < nc) && (cl_a <= rk);
                ok_b = (c_b < nc) && (cl_b <= rk);
                if (a.kp == 0) {
                    const int p0 = qpos[q * 3 + 0];
                    const int p1 = qpos[q * 3 + 1];
                    const int p2 = qpos[q * 3 + 2];
                    if (ok_a && (a0 > p0 || (a0 == p0 && (a1 > p1 || (a1 == p1 && a2 > p2))))) {
                        ok_a = false;
                    }
                    if (ok_b && (b0 > p0 || (b0 == p0 && (b1 > p1 || (b1 == p1 && b2 > p2))))) {
                        ok_b = false;
                    }
                }
            } else if constexpr (MASK_MODE == 1) {
                ok_a = (c_a < nc) && (((um_a >> q) & 1u) != 0u);
                ok_b = (c_b < nc) && (((um_b >> q) & 1u) != 0u);
            } else {
                const int tl = qtail0[q];
                ok_a         = (c_a < nc) && (cl_a >= tl) && (cl_a <= rk);
                ok_b         = (c_b < nc) && (cl_b >= tl) && (cl_b <= rk);
            }

            const int off0 = r_l * 16 + ln;
            const float s_a = ok_a ? (wbuf[(size_t) q * 128u + off0] * scale_log2e) : ninf;
            const float s_b = ok_b ? (wbuf[(size_t) (q + 8) * 128u + off0] * scale_log2e) : ninf;

            const float m_tile = q4_max16(it, q4_max(s_a, s_b));
            const float m_old  = row_m[r];
            const float m_new  = q4_max(m_old, m_tile);
            float       alpha  = 1.0f;
            float       pv_a   = 0.0f;
            float       pv_b   = 0.0f;
            if (m_new > ninf) {
                if (m_old > ninf && m_new > m_old) {
                    alpha = sycl::native::exp2(m_old - m_new);
                }
                if (s_a > ninf) {
                    pv_a = sycl::native::exp2(s_a - m_new);
                }
                if (s_b > ninf) {
                    pv_b = sycl::native::exp2(s_b - m_new);
                }
            }
            const float l_tile = q4_sum16(it, pv_a + pv_b);
            P_hi[(size_t) r * q4s_k2_apf_pstr + c_a] = static_cast<half_t>(pv_a * 32768.0f);
            P_hi[(size_t) r * q4s_k2_apf_pstr + c_b] = static_cast<half_t>(pv_b * 32768.0f);
            if (ln == 0) {
                row_m[r] = m_new;
                row_l[r] = row_l[r] * alpha + l_tile;
                row_a[r] = alpha;
            }
        }
    }
    q4_sync(it);

    // 5. PV with persistent XMX accumulators o_acc[8]: rescale via wb ONLY when a query block got a new max!
    {
        const int d_base = sgi * 16;
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::row_major> fb0, fb1;
        mx::joint_matrix_load(sg, fb0, q4s_k2_lptr(KV_buf + d_base), q4s_k2_apf_qstr);
        mx::joint_matrix_load(sg, fb1, q4s_k2_lptr(KV_buf + (size_t) 16 * q4s_k2_apf_qstr + d_base), q4s_k2_apf_qstr);

        mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major> fa0, fa1;
        Q4_UNROLL for (int m = 0; m < 8; ++m) {
            const float ra0 = row_a[m * 8 + 0];
            const float ra1 = row_a[m * 8 + 1];
            const float ra2 = row_a[m * 8 + 2];
            const float ra3 = row_a[m * 8 + 3];
            const float ra4 = row_a[m * 8 + 4];
            const float ra5 = row_a[m * 8 + 5];
            const float ra6 = row_a[m * 8 + 6];
            const float ra7 = row_a[m * 8 + 7];
            if (ra0 != 1.0f || ra1 != 1.0f || ra2 != 1.0f || ra3 != 1.0f ||
                ra4 != 1.0f || ra5 != 1.0f || ra6 != 1.0f || ra7 != 1.0f) {
                mx::joint_matrix_store(sg, o_acc[m], q4s_k2_lptr(wb), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
                wb[0 * 16 + ln] *= ra0;
                wb[1 * 16 + ln] *= ra1;
                wb[2 * 16 + ln] *= ra2;
                wb[3 * 16 + ln] *= ra3;
                wb[4 * 16 + ln] *= ra4;
                wb[5 * 16 + ln] *= ra5;
                wb[6 * 16 + ln] *= ra6;
                wb[7 * 16 + ln] *= ra7;
                sycl::group_barrier(sg);
                mx::joint_matrix_load(sg, o_acc[m], q4s_k2_lptr(wb), 16, mx::layout::row_major);
                sycl::group_barrier(sg);
            }
            mx::joint_matrix_load(sg, fa0, q4s_k2_lptr(P_hi + (size_t) (m * 8) * q4s_k2_apf_pstr), q4s_k2_apf_pstr);
            mx::joint_matrix_load(sg, fa1, q4s_k2_lptr(P_hi + (size_t) (m * 8) * q4s_k2_apf_pstr + 16),
                                  q4s_k2_apf_pstr);
            mx::joint_matrix_mad(sg, o_acc[m], fa0, fb0, o_acc[m]);
            mx::joint_matrix_mad(sg, o_acc[m], fa1, fb1, o_acc[m]);
        }
    }
}

inline void q4s_k2_attn_pf_body(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() * q4s_k2_apf_bq;
    if (t0 >= st.T) {
        return;
    }
    const int             g           = it.by();
    const int             tid         = it.tid();
    const int             sgi         = tid >> 4;
    const int             ln          = tid & 15;
    const sycl::sub_group sg          = it.ndi.get_sub_group();
    const uint32_t        kt          = a.kv.kv_type;
    const float           ninf        = q4k_ninf();
    const float           scale_log2e = a.scale * 1.4426950408889634f;

    unsigned char *  p      = lds;
    half_t *         Q_hi   = q4_lds_take<half_t>(p, (size_t) q4s_k2_apf_bm * q4s_k2_apf_qstr);
    half_t *         KV_buf = q4_lds_take<half_t>(p, (size_t) q4s_k2_apf_bk * q4s_k2_apf_qstr);
    half_t *         P_hi   = q4_lds_take<half_t>(p, (size_t) q4s_k2_apf_bm * q4s_k2_apf_pstr);
    float *          wbuf   = q4_lds_take<float>(p, 16u * 128u);
    float *          row_m  = q4_lds_take<float>(p, q4s_k2_apf_bm);
    float *          row_l  = q4_lds_take<float>(p, q4s_k2_apf_bm);
    float *          row_a  = q4_lds_take<float>(p, q4s_k2_apf_bm);
    const uint8_t ** kr     = q4_lds_take<const uint8_t *>(p, q4s_k2_apf_bk);
    const uint8_t ** vr     = q4_lds_take<const uint8_t *>(p, q4s_k2_apf_bk);
    int32_t *        cpos   = q4_lds_take<int32_t>(p, q4s_k2_apf_bk * 3);
    int32_t *        qpos   = q4_lds_take<int32_t>(p, q4s_k2_apf_bq * 3);
    int32_t *        qrank  = q4_lds_take<int32_t>(p, q4s_k2_apf_bq);
    int32_t *        qnsel  = q4_lds_take<int32_t>(p, q4s_k2_apf_bq);
    int32_t *        qtail0 = q4_lds_take<int32_t>(p, q4s_k2_apf_bq);
    const int32_t ** qpl    = q4_lds_take<const int32_t *>(p, q4s_k2_apf_bq);
    uint8_t *        umask  = q4_lds_take<uint8_t>(p, q4s_k2_apf_bk);
    int32_t *        flags  = q4_lds_take<int32_t>(p, 4);

    // Load Q[64][256] into Q_hi: 8 threads per row, 2 rows per thread
    {
        const int r_base = tid >> 3;  // 0..31
        const int b      = tid & 7;
        Q4_UNROLL for (int rp = 0; rp < 2; ++rp) {
            const int  r   = r_base + rp * 32;
            const int  q   = r >> 3;
            const int  h   = g * q4s_k2_apf_grp + (r & 7);
            const int  t   = t0 + q;
            uint32_t * oh2 = reinterpret_cast<uint32_t *>(Q_hi + (size_t) r * q4s_k2_apf_qstr + b * 32);
            if (t < st.T) {
                const float * src = a.q + ((int64_t) t * a.nh + h) * q4s_k2_apf_hd + b * 32;
                Q4_UNROLL for (int j = 0; j < 8; ++j) {
                    const q4f_w4 u = q4f_ld16(src + j * 4);
                    oh2[2 * j + 0] = q4s_k2_pack_h2(q4_as_f32(u.v[0]), q4_as_f32(u.v[1]));
                    oh2[2 * j + 1] = q4s_k2_pack_h2(q4_as_f32(u.v[2]), q4_as_f32(u.v[3]));
                }
            } else {
                Q4_UNROLL for (int j = 0; j < 16; ++j) {
                    oh2[j] = 0u;
                }
            }
        }
    }

    if (tid < q4s_k2_apf_bm) {
        row_m[tid] = ninf;
        row_l[tid] = 0.0f;
        row_a[tid] = 1.0f;
    }
    if (tid == 0) {
        int any_sp = 0;
        int r_max  = -1;
        Q4_UNROLL for (int q = 0; q < q4s_k2_apf_bq; ++q) {
            const int t = t0 + q;
            if (t < st.T) {
                const int rk = st.n0 + t;
                qrank[q]     = rk;
                if (rk > r_max) {
                    r_max = rk;
                }
                if (a.kp == 0) {
                    const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
                    qpos[q * 3 + 0]     = pin[0];
                    qpos[q * 3 + 1]     = pin[1];
                    qpos[q * 3 + 2]     = pin[2];
                    qnsel[q]            = 0;
                    qtail0[q]           = 1;
                    qpl[q]              = nullptr;
                } else {
                    const int n_s = a.n_sel[t];
                    const int nt  = (rk + 1) % a.kp;
                    qnsel[q]      = n_s;
                    qtail0[q]     = rk + 1 - nt;
                    qpl[q]        = a.pools + (int64_t) t * a.ld_pools;
                    if (n_s != (rk + 1) / a.kp) {
                        any_sp = 1;
                    }
                }
            } else {
                qrank[q]  = -1;
                qnsel[q]  = 0;
                qtail0[q] = 1;
                qpl[q]    = nullptr;
            }
        }
        flags[0] = any_sp;
        flags[1] = r_max;
    }
    q4_sync(it);

    const int any_sparse = flags[0];
    const int rank_max   = flags[1];
    if (rank_max < 0) {
        return;
    }

    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> o_acc[8];
    Q4_UNROLL for (int m = 0; m < 8; ++m) {
        mx::joint_matrix_fill(sg, o_acc[m], 0.0f);
    }

    if (!any_sparse) {
        auto fill_dense = [&](int c0, int nc) {
            if (tid < q4s_k2_apf_bk) {
                if (tid < nc) {
                    const int cell = c0 + tid;
                    kr[tid]        = q4a_k_row(a.kv, st.slot, cell, g);
                    vr[tid]        = q4a_v_row(a.kv, st.slot, cell, g);
                    if (a.kp == 0) {
                        const int32_t * cp = q4a_cell_pos(a.kv, st.slot, cell);
                        cpos[tid * 3 + 0]  = cp[0];
                        cpos[tid * 3 + 1]  = cp[1];
                        cpos[tid * 3 + 2]  = cp[2];
                    }
                } else {
                    kr[tid] = nullptr;
                    vr[tid] = nullptr;
                }
            }
        };
        const int nc0 = (rank_max + 1) < q4s_k2_apf_bk ? (rank_max + 1) : q4s_k2_apf_bk;
        fill_dense(0, nc0);
        q4_sync(it);

        for (int c0 = 0; c0 <= rank_max; c0 += q4s_k2_apf_bk) {
            const int nc = (rank_max + 1 - c0) < q4s_k2_apf_bk ? (rank_max + 1 - c0) : q4s_k2_apf_bk;
            q4s_k2_apf_tile<0>(it, sg, a, kt, nc, c0, scale_log2e, Q_hi, KV_buf, P_hi, wbuf, row_m, row_l, row_a, kr,
                               vr, cpos, qpos, qrank, qtail0, umask, o_acc);
            const int next_c0 = c0 + q4s_k2_apf_bk;
            if (next_c0 <= rank_max) {
                const int next_nc =
                    (rank_max + 1 - next_c0) < q4s_k2_apf_bk ? (rank_max + 1 - next_c0) : q4s_k2_apf_bk;
                fill_dense(next_c0, next_nc);
                q4_sync(it);
            }
        }
    } else {
        // 8-token Union-of-Pools Sparse QSA Attention
        const int       kp      = a.kp;
        const int       mp      = q4s_k2_apf_bk / kp;
        int             sp_idx  = 0;
        const int       sp_nsel = (sgi == 0 && ln < q4s_k2_apf_bq) ? qnsel[ln] : 0;
        const int32_t * sp_pl   = (sgi == 0 && ln < q4s_k2_apf_bq) ? qpl[ln] : nullptr;

        for (;;) {
            if (sgi == 0) {
                int       p_cnt = 0;
                int       mp0   = -1;
                int       mp1   = -1;
                const int lb0   = ln / kp;
                const int lb1   = (ln + 16) / kp;
                for (int b = 0; b < mp; ++b) {
                    const int cand  = (ln < q4s_k2_apf_bq && sp_idx < sp_nsel) ? sp_pl[sp_idx] : 0x7fffffff;
                    int       min_p = cand;
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 1));
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 2));
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 4));
                    min_p           = q4_min(min_p, q4_shfl_xor(it, min_p, 8));
                    if (min_p == 0x7fffffff) {
                        break;
                    }
                    int m8 = (ln < q4s_k2_apf_bq && cand == min_p) ? (1 << ln) : 0;
                    m8     = m8 | q4_shfl_xor(it, m8, 1);
                    m8     = m8 | q4_shfl_xor(it, m8, 2);
                    m8     = m8 | q4_shfl_xor(it, m8, 4);
                    if (ln < q4s_k2_apf_bq && cand == min_p) {
                        ++sp_idx;
                    }
                    if (lb0 == b) {
                        mp0 = min_p;
                    }
                    if (lb1 == b) {
                        mp1 = min_p;
                    }
                    if (ln == 0) {
                        umask[b] = (uint8_t) m8;
                    }
                    ++p_cnt;
                }
                if (ln == 0) {
                    flags[2] = p_cnt;
                }
                if (lb0 < p_cnt) {
                    const int cell0 = mp0 * kp + (ln - lb0 * kp);
                    kr[ln]          = q4a_k_row(a.kv, st.slot, cell0, g);
                    vr[ln]          = q4a_v_row(a.kv, st.slot, cell0, g);
                } else {
                    kr[ln] = nullptr;
                    vr[ln] = nullptr;
                }
                if (lb1 < p_cnt) {
                    const int cell1 = mp1 * kp + (ln + 16 - lb1 * kp);
                    kr[ln + 16]     = q4a_k_row(a.kv, st.slot, cell1, g);
                    vr[ln + 16]     = q4a_v_row(a.kv, st.slot, cell1, g);
                } else {
                    kr[ln + 16] = nullptr;
                    vr[ln + 16] = nullptr;
                }
            }
            q4_sync(it);
            const int p_cnt = flags[2];
            if (p_cnt == 0) {
                break;
            }
            q4s_k2_apf_tile<1>(it, sg, a, kt, p_cnt * kp, 0, scale_log2e, Q_hi, KV_buf, P_hi, wbuf, row_m, row_l, row_a,
                               kr, vr, cpos, qpos, qrank, qtail0, umask, o_acc);
            q4_sync(it);
        }

        // Final causal tail across tokens with non-empty tail [qtail0[q] .. qrank[q]]
        int tail_lo = 0x7fffffff;
        int tail_hi = -1;
        Q4_UNROLL for (int q = 0; q < q4s_k2_apf_bq; ++q) {
            if (qtail0[q] <= qrank[q]) {
                if (qtail0[q] < tail_lo) {
                    tail_lo = qtail0[q];
                }
                if (qrank[q] > tail_hi) {
                    tail_hi = qrank[q];
                }
            }
        }
        if (tail_lo <= tail_hi) {
            auto fill_tail = [&](int tc0, int nc) {
                if (tid < q4s_k2_apf_bk) {
                    if (tid < nc) {
                        const int cell = tc0 + tid;
                        kr[tid]        = q4a_k_row(a.kv, st.slot, cell, g);
                        vr[tid]        = q4a_v_row(a.kv, st.slot, cell, g);
                    } else {
                        kr[tid] = nullptr;
                        vr[tid] = nullptr;
                    }
                }
            };
            const int nc0 = (tail_hi + 1 - tail_lo) < q4s_k2_apf_bk ? (tail_hi + 1 - tail_lo) : q4s_k2_apf_bk;
            fill_tail(tail_lo, nc0);
            q4_sync(it);
            for (int tc0 = tail_lo; tc0 <= tail_hi; tc0 += q4s_k2_apf_bk) {
                const int nc = (tail_hi + 1 - tc0) < q4s_k2_apf_bk ? (tail_hi + 1 - tc0) : q4s_k2_apf_bk;
                q4s_k2_apf_tile<2>(it, sg, a, kt, nc, tc0, scale_log2e, Q_hi, KV_buf, P_hi, wbuf, row_m, row_l, row_a,
                                   kr, vr, cpos, qpos, qrank, qtail0, umask, o_acc);
                const int next_tc0 = tc0 + q4s_k2_apf_bk;
                if (next_tc0 <= tail_hi) {
                    const int next_nc =
                        (tail_hi + 1 - next_tc0) < q4s_k2_apf_bk ? (tail_hi + 1 - next_tc0) : q4s_k2_apf_bk;
                    fill_tail(next_tc0, next_nc);
                    q4_sync(it);
                }
            }
        }
    }

    // 6. Finalize once from persistent XMX accumulators o_acc[8]
    const int d_out = sgi * 16 + ln;
    float *   wb    = wbuf + (size_t) sgi * 128u;
    Q4_UNROLL for (int m = 0; m < 8; ++m) {
        mx::joint_matrix_store(sg, o_acc[m], q4s_k2_lptr(wb), 16, mx::layout::row_major);
        sycl::group_barrier(sg);
        Q4_UNROLL for (int r_l = 0; r_l < 8; ++r_l) {
            const int r = m * 8 + r_l;
            const int q = r >> 3;
            const int t = t0 + q;
            if (t < st.T) {
                const int     h   = g * q4s_k2_apf_grp + (r & 7);
                const int64_t off = ((int64_t) t * a.nh + h) * q4s_k2_apf_hd + d_out;
                const float   att = row_l[r] > 0.0f ? (wb[r_l * 16 + ln] / (row_l[r] * 32768.0f)) : 0.0f;
                if (a.pregate != nullptr) {
                    a.pregate[off] = att;
                }
                a.out[off] = att * q4x_sigmoid(a.gate[off]);
            }
        }
        sycl::group_barrier(sg);
    }
}

}  // namespace

bool q4s_k2_gdn_wy_supported(sycl::queue & q, const q4a_gdn & a, const q4_gpu_caps * caps) {
    if (!q4k_gdn_wy_s_ok(a.S) || a.seq.T_cap < 16 || a.st.win != nullptr || a.Hv <= 0 || a.Hv > 65535) {
        return false;
    }
    const size_t need_lds = std::max(q4s_k2_gdn_mat_lds(), q4s_k2_gdn_state_lds<32>());
    return q4s_k2_dev_lds(q, caps) >= need_lds && q4s_k2_f16_xmx_probe(q);
}

size_t q4s_k2_gdn_wy_bytes(const q4a_gdn & a, const q4_gpu_caps * caps) {
    const int    bch    = q4s_k2_gdn_batch_chunks(a, caps);
    const size_t per_ch = q4s_k2_chunk_bytes(a.Hk, a.Hv, a.S);
    return q4s_k2_align256((size_t) bch * per_ch);
}

void q4s_k2_gdn_wy(sycl::queue & q, const q4a_gdn & a, void * scratch, size_t scratch_bytes,
                   const q4_gpu_caps * caps) {
    q4a_check_gdn(a, "scan");
    const size_t per_ch = q4s_k2_chunk_bytes(a.Hk, a.Hv, a.S);
    if (scratch == nullptr || scratch_bytes < per_ch || !q4k_gdn_wy_s_ok(a.S) || a.Hv > 65535) {
        throw q4::error("q4s_k2_gdn_wy: invalid scratch or shape");
    }
    const int nch_tot = (a.seq.T_cap + q4s_k2_gdn_c - 1) / q4s_k2_gdn_c;
    const int bch_l2  = q4s_k2_gdn_batch_chunks(a, caps);
    const int max_ch  = (int) std::min<size_t>((size_t) bch_l2, scratch_bytes / per_ch);
    uint8_t * wy_raw  = static_cast<uint8_t *>(scratch);

    const int    scale_n_cu = caps != nullptr ? caps->scale_n_cu() : 0;
    const size_t sgx32      = (size_t) ((a.S + 31) / 32);
    const size_t sgx16      = (size_t) ((a.S + 15) / 16);
    const bool   use_s16    = (a.S < 32) || (scale_n_cu > 0 && ((int) sgx32 * a.Hv < (scale_n_cu / 2)));
    const bool   use_pair   = (a.Hv == 2 * a.Hk);

    for (int c0 = 0; c0 < nch_tot; c0 += max_ch) {
        const int nch_run = std::min(max_ch, nch_tot - c0);
        if (use_pair) {
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(q4s_k2_gdn_mat_lds()), h);
                h.parallel_for<q4s_k2_k_gdn_wy_mat_p<2>>(
                    q4s_range((size_t) nch_run, (size_t) a.Hk, 1, q4s_k2_gdn_nt),
                    Q4S_KERNEL_GRF256(q4s_k2_gdn_nt, [=](sycl::nd_item<3> ndi) {
                        q4s_k2_gdn_wy_mat_body<2>(q4_item(ndi), q4s_lds_ptr(lds), a, wy_raw, c0);
                    }));
            });
        } else {
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(q4s_k2_gdn_mat_lds()), h);
                h.parallel_for<q4s_k2_k_gdn_wy_mat_p<1>>(
                    q4s_range((size_t) nch_run, (size_t) a.Hv, 1, q4s_k2_gdn_nt),
                    Q4S_KERNEL_GRF256(q4s_k2_gdn_nt, [=](sycl::nd_item<3> ndi) {
                        q4s_k2_gdn_wy_mat_body<1>(q4_item(ndi), q4s_lds_ptr(lds), a, wy_raw, c0);
                    }));
            });
        }
        if (use_s16) {
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(q4s_k2_gdn_state_lds<16>()), h);
                h.parallel_for<q4s_k2_k_gdn_wy_state<16>>(
                    q4s_range(sgx16, (size_t) a.Hv, 1, 128),
                    Q4S_KERNEL_GRF256(128, [=](sycl::nd_item<3> ndi) {
                        q4s_k2_gdn_wy_state_body<16>(q4_item(ndi), q4s_lds_ptr(lds), a, wy_raw, c0, nch_run);
                    }));
            });
        } else {
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(q4s_k2_gdn_state_lds<32>()), h);
                h.parallel_for<q4s_k2_k_gdn_wy_state<32>>(
                    q4s_range(sgx32, (size_t) a.Hv, 1, q4s_k2_gdn_nt),
                    Q4S_KERNEL_GRF256(q4s_k2_gdn_nt, [=](sycl::nd_item<3> ndi) {
                        q4s_k2_gdn_wy_state_body<32>(q4_item(ndi), q4s_lds_ptr(lds), a, wy_raw, c0, nch_run);
                    }));
            });
        }
    }
}

bool q4s_k2_attn_pf_supported(sycl::queue & q, const q4a_attn & a, const q4_gpu_caps * caps) {
    if (a.seq.T_cap <= 8 || a.kv.hd != q4s_k2_apf_hd || a.kv.nkv <= 0 || a.nh != a.kv.nkv * q4s_k2_apf_grp) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16) {
        return false;
    }
    if (a.kp != 0 && (a.kp < 1 || a.kp > q4s_k2_apf_bk || (q4s_k2_apf_bk % a.kp) != 0)) {
        return false;
    }
    return q4s_k2_dev_lds(q, caps) >= q4s_k2_apf_lds() && q4s_k2_f16_xmx_probe(q);
}

void q4s_k2_attn_pf(sycl::queue & q, const q4a_attn & a) {
    (void) q4k_attn_args_check(a, q4a_attn_ta);
    const size_t gx = (size_t) ((a.seq.T_cap + q4s_k2_apf_bq - 1) / q4s_k2_apf_bq);
    const size_t gy = (size_t) a.kv.nkv;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_k2_apf_lds()), h);
        h.parallel_for<q4s_k2_k_attn_pf>(
            q4s_range(gx, gy, 1, q4s_k2_apf_nt),
            Q4S_KERNEL_GRF256(q4s_k2_apf_nt, [=](sycl::nd_item<3> ndi) {
                q4s_k2_attn_pf_body(q4_item(ndi), q4s_lds_ptr(lds), a);
            }));
    });
}

void q4s_k2_xmx_check(sycl::queue & q, const q4_gpu_caps * caps) {
    if (!q4s_k2_f16_xmx_probe(q)) {
        return;
    }
    const size_t avail = q4s_k2_dev_lds(q, caps);
    if (avail >= std::max(q4s_k2_gdn_mat_lds(), q4s_k2_gdn_state_lds<32>())) {
        q4s_check_kernel<q4s_k2_k_gdn_wy_mat_p<1>>(q, q4s_k2_gdn_nt, "q4s_k2_gdn_wy_mat<1>");
        q4s_check_kernel<q4s_k2_k_gdn_wy_mat_p<2>>(q, q4s_k2_gdn_nt, "q4s_k2_gdn_wy_mat<2>");
        q4s_check_kernel<q4s_k2_k_gdn_wy_state<32>>(q, q4s_k2_gdn_nt, "q4s_k2_gdn_wy_state<32>");
        q4s_check_kernel<q4s_k2_k_gdn_wy_state<16>>(q, 128, "q4s_k2_gdn_wy_state<16>");
    }
    if (avail >= q4s_k2_apf_lds()) {
        q4s_check_kernel<q4s_k2_k_attn_pf>(q, q4s_k2_apf_nt, "q4s_k2_attn_pf");
    }
}

#elif defined(Q4_SYCL_HAS_XMX)

bool   q4s_k2_gdn_wy_supported(sycl::queue &, const q4a_gdn &, const q4_gpu_caps *) { return false; }
size_t q4s_k2_gdn_wy_bytes(const q4a_gdn &, const q4_gpu_caps *) { return 0; }
void   q4s_k2_gdn_wy(sycl::queue &, const q4a_gdn &, void *, size_t, const q4_gpu_caps *) {
    throw q4::error("q4s_k2_gdn_wy: not built for Xe2+ XMX");
}
bool q4s_k2_attn_pf_supported(sycl::queue &, const q4a_attn &, const q4_gpu_caps *) { return false; }
void q4s_k2_attn_pf(sycl::queue &, const q4a_attn &) {
    throw q4::error("q4s_k2_attn_pf: not built for Xe2+ XMX");
}
void q4s_k2_xmx_check(sycl::queue &, const q4_gpu_caps *) {}

#endif
