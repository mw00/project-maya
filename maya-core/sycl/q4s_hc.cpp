// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_hc.cpp - the SYCL launchers of the hyper-connection kernels (gpu/q4k_hc.h, docs/maya-core/GPU_DESIGN.md 4.6):
// the same bodies as gpu/q4g_hc.cu, under icpx -fsycl.
//
//   void q4s_hc_up_mix(sycl::queue & q, const q4a_hc_mix & a);      the stream mixer; grid (ceil(n_embd/16), T)
//   void q4s_hc_combine(sycl::queue & q, const q4a_hc_combine & a); the residual scatter; grid T*hc*n_embd/256
//
// The kernels are submitted to q (asynchronous); a bad shape or a type without a decoder throws q4::error before
// anything is submitted. Every kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional
// aspect), and q4s_hc_check(q) checks every instance on the device at context creation (rule R4).

#include "../gpu/q4k_hc.h"

#include <string>

namespace {

// the work-group size of every hyper-connection launch (rule R4: the launchers launch exactly NT items)
constexpr int q4s_hc_mix_nt       = 256;
constexpr int q4s_hc_mix_sg16_nt  = 128;
constexpr int q4s_hc_combine_nt   = 256;
constexpr int q4s_hc_combine_v4nt = 128;

}  // namespace

// the kernels' names: q4s_hc_check looks them up
template <int NT, uint32_t TYPE> class q4s_k_hc_up_mix;
#if Q4_SYCL_SG == 16
template <uint32_t TYPE> class q4s_k_hc_up_mix_sg16;
#endif
template <int NT> class q4s_k_hc_mix_gate;
template <int NT> class q4s_k_hc_mix_gate_vec4;
template <int NT> class q4s_k_hc_combine;
template <int NT> class q4s_k_hc_combine_vec4;

namespace {

#if Q4_SYCL_SG == 16
template <uint32_t TYPE>
constexpr bool q4s_hc_sg16_fast_type() {
    return TYPE == q4::T_F32 || TYPE == q4::T_F16 || TYPE == q4::T_BF16 || TYPE == q4::T_Q8_0 ||
           TYPE == q4::T_Q6_K || TYPE == q4::T_Q5_K || TYPE == q4::T_Q4_K || TYPE == q4::T_Q4_0 ||
           TYPE == q4::T_IQ4_NL || TYPE == q4::T_IQ4_XS;
}

// Bit-exact canonical 16-lane hyper-connection stream mixer for SG=16 (8 output elements per 128-thread WG):
// caches each lane's a.lo slice in registers across all hc streams (eliminating hc-1 redundant lo loads),
// uses subgroup-broadcast block scales and 32-bit packed loads, and preserves the exact canonical segment
// FMA + q4_sum16 reduction order of q4k_hc_up_mix (0-ULP bit-identical to q4c_hc_up_mix).
template <uint32_t TYPE>
inline void q4s_hc_up_mix_sg16_body(const q4_item & it, const q4a_hc_mix & a) {
    const int             i    = it.bx() * 8 + q4_group16(it);
    const int             t    = it.by();
    const int             lane = q4_lane16(it);
    const bool            live = (i < a.n_embd);
    const int             k    = live ? a.w_up.n_in : 0;
    const int             lr   = q4_seg_len(a.w_up.n_in);
    const float * const   xn   = a.xn + (int64_t) t * a.ldx;
    const float * const   lo   = a.lo + (int64_t) t * a.ldl;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    (void) sg;

    // Preload this lane's lo elements once into registers across all streams (k <= 512 -> <= 32 floats/lane).
    float xreg[32];
    int   n_my = 0;
    if (live) {
        for (int s = lane; s * lr < k; s += 16) {
            const int e0 = s * lr;
            const int n  = (k - e0 < lr) ? (k - e0) : lr;
            for (int j = 0; j < n; ++j) {
                xreg[n_my++] = lo[e0 + j];
            }
        }
    }

    float sum = 0.0f;
    for (int st = 0; st < a.hc; ++st) {
        const uint8_t * const row = live ? (a.w_up.data + (uint64_t) (st * a.n_embd + i) * a.w_up.row_bytes) : a.w_up.data;
        float lanes = 0.0f;
        if (live) {
            int xi = 0;
            if constexpr (TYPE == q4::T_F32) {
                const float * const rf = reinterpret_cast<const float *>(row);
                for (int s = lane; s * lr < k; s += 16) {
                    const int e0 = s * lr;
                    const int n  = (k - e0 < lr) ? (k - e0) : lr;
                    for (int j = 0; j < n; ++j) {
                        lanes = q4_fma(rf[e0 + j], xreg[xi++], lanes);
                    }
                }
            } else if constexpr (TYPE == q4::T_F16) {
                for (int s = lane; s * lr < k; s += 16) {
                    const int e0 = s * lr;
                    const int n  = (k - e0 < lr) ? (k - e0) : lr;
                    int       j  = 0;
                    for (; j + 1 < n; j += 2) {
                        const uint32_t u = q4d_le32(row + 2u * (uint64_t) (e0 + j));
                        lanes            = q4_fma(q4d_f16(u & 0xffffu), xreg[xi++], lanes);
                        lanes            = q4_fma(q4d_f16(u >> 16), xreg[xi++], lanes);
                    }
                    for (; j < n; ++j) {
                        lanes = q4_fma(q4d_f16(q4d_le16(row + 2u * (uint64_t) (e0 + j))), xreg[xi++], lanes);
                    }
                }
            } else if constexpr (TYPE == q4::T_BF16) {
                for (int s = lane; s * lr < k; s += 16) {
                    const int e0 = s * lr;
                    const int n  = (k - e0 < lr) ? (k - e0) : lr;
                    int       j  = 0;
                    for (; j + 1 < n; j += 2) {
                        const uint32_t u = q4d_le32(row + 2u * (uint64_t) (e0 + j));
                        lanes            = q4_fma(q4_as_f32((u & 0xffffu) << 16), xreg[xi++], lanes);
                        lanes            = q4_fma(q4_as_f32(u & 0xffff0000u), xreg[xi++], lanes);
                    }
                    for (; j < n; ++j) {
                        lanes = q4_fma(q4_as_f32(q4d_le16(row + 2u * (uint64_t) (e0 + j)) << 16), xreg[xi++], lanes);
                    }
                }
            } else if constexpr (TYPE == q4::T_Q8_0) {
                for (int s = lane; s * lr < k; s += 16) {
                    const int       e0 = s * lr;
                    const int       n  = (k - e0 < lr) ? (k - e0) : lr;
                    const uint8_t * b  = row + (uint64_t) (e0 >> 5) * 34u;
                    const float     d  = q4d_f16(q4d_le16(b));
                    const uint8_t * qp = b + 2 + (e0 & 31);
                    int             j  = 0;
                    for (; j + 3 < n; j += 4) {
                        const uint32_t w = q4d_le32(qp + j);
                        lanes            = q4_fma(d * (float) (int8_t) (w & 0xffu), xreg[xi++], lanes);
                        lanes            = q4_fma(d * (float) (int8_t) ((w >> 8) & 0xffu), xreg[xi++], lanes);
                        lanes            = q4_fma(d * (float) (int8_t) ((w >> 16) & 0xffu), xreg[xi++], lanes);
                        lanes            = q4_fma(d * (float) (int8_t) (w >> 24), xreg[xi++], lanes);
                    }
                    for (; j < n; ++j) {
                        lanes = q4_fma(d * (float) (int8_t) qp[j], xreg[xi++], lanes);
                    }
                }
            } else {
                constexpr int QK = q4d<TYPE>::QK, BYTES = q4d<TYPE>::BYTES;
                for (int s = lane; s * lr < k; s += 16) {
                    const int e0 = s * lr;
                    const int n  = (k - e0 < lr) ? (k - e0) : lr;
                    if (lr == 16 && n == 16) {
                        float v[16];
                        q4d<TYPE>::template run<16>(row + (uint64_t) (e0 / QK) * BYTES, e0 % QK, v);
                        Q4_UNROLL
                        for (int j = 0; j < 16; ++j) {
                            lanes = q4_fma(v[j], xreg[xi++], lanes);
                        }
                    } else if (lr == 32 && n == 32) {
                        float v[32];
                        q4d<TYPE>::template run<32>(row + (uint64_t) (e0 / QK) * BYTES, e0 % QK, v);
                        Q4_UNROLL
                        for (int j = 0; j < 32; ++j) {
                            lanes = q4_fma(v[j], xreg[xi++], lanes);
                        }
                    } else if (lr == 8 && n == 8) {
                        float v[8];
                        q4d<TYPE>::template run<8>(row + (uint64_t) (e0 / QK) * BYTES, e0 % QK, v);
                        Q4_UNROLL
                        for (int j = 0; j < 8; ++j) {
                            lanes = q4_fma(v[j], xreg[xi++], lanes);
                        }
                    } else if (lr == 4 && n == 4) {
                        float v[4];
                        q4d<TYPE>::template run<4>(row + (uint64_t) (e0 / QK) * BYTES, e0 % QK, v);
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            lanes = q4_fma(v[j], xreg[xi++], lanes);
                        }
                    } else {
                        for (int j = 0; j < n; ++j) {
                            float     one[1];
                            const int e = e0 + j;
                            q4d<TYPE>::template run<1>(row + (uint64_t) (e / QK) * BYTES, e % QK, one);
                            lanes = q4_fma(one[0], xreg[xi++], lanes);
                        }
                    }
                }
            }
        }
        const float gate = q4_sum16(it, lanes) * a.w_up.scale;
        if (live && lane == 0) {
            const float p = xn[st * a.n_embd + i] * q4x_sigmoid(gate);
            sum           = sum + p;
        }
    }
    if (live && lane == 0) {
        a.mixed[(int64_t) t * a.ldm + i] = sum * (1.0f / (float) a.hc);
    }
}
#endif

// Vectorized 128-bit bit-exact residual scatter: reads blk[t] ONCE per 4 floats, precomputes
// w[s] = 2 * sigmoid(inject[t, s]) once per work-group in SLM, and updates all hc streams with float4.
template <int NT>
inline void q4s_hc_combine_vec4_body(const q4_item & it, unsigned char * lds, const q4a_hc_combine & a) {
    const int i4 = it.bx() * NT + it.tid();
    const int n4 = a.n_embd >> 2;
    const int t  = it.by();
    float *   sw = q4_lds_take<float>(lds, 8u);
    if (it.tid() < a.hc) {
        sw[it.tid()] = 2.0f * q4x_sigmoid(a.inject[(int64_t) t * a.hc + it.tid()]);
    }
    q4_sync(it);
    if (i4 >= n4) {
        return;
    }
    const sycl::float4 b = reinterpret_cast<const sycl::float4 *>(a.blk + (int64_t) t * a.ldb)[i4];
    for (int s = 0; s < a.hc; ++s) {
        const float     w = sw[s];
        sycl::float4 *  p = reinterpret_cast<sycl::float4 *>(a.res + (int64_t) t * a.ldr + (int64_t) s * a.n_embd) + i4;
        const sycl::float4 r = *p;
        const float     x = b.x() * w;
        const float     y = b.y() * w;
        const float     z = b.z() * w;
        const float     u = b.w() * w;
        *p                = sycl::float4(x + r.x(), y + r.y(), z + r.z(), u + r.w());
    }
}

template <int NT>
inline void q4s_hc_mix_gate_vec4_body(const q4_item & it, const q4a_hc_mix_gate & a) {
    const int64_t n4  = (int64_t) (a.n_embd >> 2);
    const int64_t idx = (int64_t) it.bx() * NT + it.tid();
    const int64_t tot = (int64_t) a.T * n4;
    if (idx >= tot) {
        return;
    }
    const int64_t t      = idx / n4;
    const int64_t i4     = idx - t * n4;
    const float * gr     = a.gate + t * a.ldg;
    const float * xr     = a.xn + t * a.ldx;
    float         s0     = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int s = 0; s < a.hc; ++s) {
        const sycl::float4 gv = reinterpret_cast<const sycl::float4 *>(gr + (int64_t) s * a.n_embd)[i4];
        const sycl::float4 xv = reinterpret_cast<const sycl::float4 *>(xr + (int64_t) s * a.n_embd)[i4];
        s0                    = s0 + xv.x() * q4x_sigmoid(gv.x());
        s1                    = s1 + xv.y() * q4x_sigmoid(gv.y());
        s2                    = s2 + xv.z() * q4x_sigmoid(gv.z());
        s3                    = s3 + xv.w() * q4x_sigmoid(gv.w());
    }
    const float inv_hc = 1.0f / (float) a.hc;
    reinterpret_cast<sycl::float4 *>(a.mixed + t * a.ldm)[i4] =
        sycl::float4(s0 * inv_hc, s1 * inv_hc, s2 * inv_hc, s3 * inv_hc);
}

template <int NT, uint32_t TYPE> void q4s_hc_up_mix_t(sycl::queue & q, const q4a_hc_mix & a) {
#if Q4_SYCL_SG == 16
    if constexpr (q4s_hc_sg16_fast_type<TYPE>()) {
        if (a.w_up.n_in <= 512) {
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_hc_up_mix_sg16<TYPE>>(
                    q4s_range((size_t) ((a.n_embd + 7) / 8), (size_t) a.T, 1, q4s_hc_mix_sg16_nt),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_hc_mix_sg16_nt) {
                        q4s_hc_up_mix_sg16_body<TYPE>(q4_item(ndi), a);
                    });
            });
            return;
        }
    }
#endif
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_hc_up_mix<NT, TYPE>>(
            q4s_range((size_t) ((a.n_embd + 15) / 16), (size_t) a.T, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_hc_up_mix<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a); });
    });
}

template <int NT> void q4s_hc_combine_t(sycl::queue & q, const q4a_hc_combine & a) {
    if (a.hc <= 8 && (a.n_embd & 3) == 0 && (a.ldr & 3) == 0 && (a.ldb & 3) == 0 &&
        ((((uintptr_t) a.res) | ((uintptr_t) a.blk)) & 15u) == 0u && a.T <= 65535) {
        const size_t n4 = (size_t) (a.n_embd >> 2);
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc lds(q4s_lds_size(8u * sizeof(float)), h);
            h.parallel_for<q4s_k_hc_combine_vec4<q4s_hc_combine_v4nt>>(
                q4s_range((n4 + q4s_hc_combine_v4nt - 1u) / q4s_hc_combine_v4nt, (size_t) a.T, 1u,
                          (size_t) q4s_hc_combine_v4nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_hc_combine_v4nt) {
                    q4s_hc_combine_vec4_body<q4s_hc_combine_v4nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
                });
        });
        return;
    }
    const size_t n = (size_t) a.T * (size_t) a.hc * (size_t) a.n_embd;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_hc_combine<NT>>(q4s_range((n + NT - 1) / NT, 1, 1, NT),
                                             [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                 q4k_hc_combine<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                             });
    });
}

}  // namespace

void q4s_hc_up_mix(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    switch (a.w_up.type) {
#define Q4_CASE(T)                                                  \
    case q4::T_##T:                                                 \
        q4s_hc_up_mix_t<q4s_hc_mix_nt, q4::T_##T>(q, a);             \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_hc_up_mix: no decoder for type " + std::to_string(a.w_up.type));
    }
}

void q4s_hc_mix_gate(sycl::queue & q, const q4a_hc_mix_gate & a) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    if ((a.n_embd & 3) == 0 && (a.ldg & 3) == 0 && (a.ldx & 3) == 0 && (a.ldm & 3) == 0 &&
        ((((uintptr_t) a.gate) | ((uintptr_t) a.xn) | ((uintptr_t) a.mixed)) & 15u) == 0u) {
        const size_t tot4 = (size_t) a.T * (size_t) (a.n_embd >> 2);
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_hc_mix_gate_vec4<q4s_hc_mix_nt>>(
                q4s_range((tot4 + q4s_hc_mix_nt - 1u) / q4s_hc_mix_nt, 1, 1, q4s_hc_mix_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_hc_mix_nt) {
                    q4s_hc_mix_gate_vec4_body<q4s_hc_mix_nt>(q4_item(ndi), a);
                });
        });
        return;
    }
    const size_t tot = (size_t) a.T * (size_t) a.n_embd;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_hc_mix_gate<q4s_hc_mix_nt>>(
            q4s_range((tot + q4s_hc_mix_nt - 1) / q4s_hc_mix_nt, 1, 1, q4s_hc_mix_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_hc_mix_nt) {
                q4k_hc_mix_gate<q4s_hc_mix_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

void q4s_hc_combine(sycl::queue & q, const q4a_hc_combine & a) {
    q4a_check_hc_combine(a);
    q4s_hc_combine_t<q4s_hc_combine_nt>(q, a);
}

void q4s_hc_check(sycl::queue & q) {
#define Q4_CASE(T)                                                                                       \
    q4s_check_kernel<q4s_k_hc_up_mix<q4s_hc_mix_nt, q4::T_##T>>(q, q4s_hc_mix_nt, "q4k_hc_up_mix<256, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
#if Q4_SYCL_SG == 16
#    define Q4_CHK_SG16(T) \
        q4s_check_kernel<q4s_k_hc_up_mix_sg16<q4::T_##T>>(q, q4s_hc_mix_sg16_nt, "q4s_hc_up_mix_sg16<128, " #T ">");
    Q4_CHK_SG16(F32)
    Q4_CHK_SG16(F16)
    Q4_CHK_SG16(BF16)
    Q4_CHK_SG16(Q8_0)
    Q4_CHK_SG16(Q6_K)
    Q4_CHK_SG16(Q5_K)
    Q4_CHK_SG16(Q4_K)
    Q4_CHK_SG16(Q4_0)
    Q4_CHK_SG16(IQ4_NL)
    Q4_CHK_SG16(IQ4_XS)
#    undef Q4_CHK_SG16
#endif
    q4s_check_kernel<q4s_k_hc_combine<q4s_hc_combine_nt>>(q, q4s_hc_combine_nt, "q4k_hc_combine<256>");
    q4s_check_kernel<q4s_k_hc_combine_vec4<q4s_hc_combine_v4nt>>(q, q4s_hc_combine_v4nt, "q4s_hc_combine_vec4<128>");
    q4s_check_kernel<q4s_k_hc_mix_gate<q4s_hc_mix_nt>>(q, q4s_hc_mix_nt, "q4k_hc_mix_gate<256>");
    q4s_check_kernel<q4s_k_hc_mix_gate_vec4<q4s_hc_mix_nt>>(q, q4s_hc_mix_nt, "q4s_hc_mix_gate_vec4<256>");
}
