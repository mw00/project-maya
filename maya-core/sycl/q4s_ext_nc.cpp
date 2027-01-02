// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_ext_nc.cpp - SYCL launchers for NemoChonk / Mistral 5 Nano (nc_ext, all 15 ops),
// bridging the portable Q4_DEV kernel bodies of gpu/q4k_w8.h.

using q4g_stream_t = void *;
#include "../gpu/q4k_v1243_nc_ik2.h"
#include "../gpu/q4k_w8.h"
#include "q4s_ext.h"
#include "q4s_xmx.h"

#include <string>

#include "q4s_dec_helpers.h"
template <int NT> class q4s_k_nc_wide_init;
template <int NT> class q4s_k_nc_wide_read;
template <int NT> class q4s_k_nc_wide_write;
template <int NT> class q4s_k_nc_sq_relu_clamp;
template <int NT> class q4s_k_nc_sq_relu_clamp_masked;
template <int NT> class q4s_k_nc_gdp_conv_silu;
template <int NT> class q4s_k_nc_gdp_conv_silu_pf;
template <int NT> class q4s_k_nc_gdp_conv_ring_tail;
template <int NT> class q4s_k_nc_l2_head_norm;
template <int NT> class q4s_k_nc_gdp_step;
template <int NT> class q4s_k_nc_gdp_wy_mat;
template <int NT> class q4s_k_nc_gdp_wy_state;
template <int NT> class q4s_k_nc_rms_mul_silu;
template <int NT> class q4s_k_nc_dsa_kv_append;
template <int NT> class q4s_k_nc_dsa_score;
template <int NT> class q4s_k_nc_dsa_score_fast;
template <int NT> class q4s_k_nc_dsa_topk;
template <int NT> class q4s_k_nc_dsa_topk_fast;
template <int NT> class q4s_k_nc_dsa_attn;
template <int NT> class q4s_k_nc_moe_route;
template <int NT> class q4s_k_nc_moe_accum_add;
template <int NT, uint32_t TYPE> class q4s_k_nc_moe_w1_sqrelu;
template <int NT, uint32_t TYPE> class q4s_k_nc_moe_w1_sqrelu_noslm;
template <int NT, uint32_t TYPE> class q4s_k_nc_moe_w2_accum;
template <int NT> class q4s_k_nc_moe_w2_combine;
template <int NT> class q4s_k_nc_seal4_pack;
template <int NT> class q4s_k_nc_seal4_unpack;
template <int NT> class q4s_k_nc_seal4_dot;
template <int NT> class q4s_k_nc_q8_float_gemv;
template <int NT> class q4s_k_nc_dhead_put_q8;
#if Q4_SYCL_SG == 16
template <uint32_t TYPE> class q4s_k_nc_moe_w1_sg16;
template <uint32_t TYPE> class q4s_k_nc_moe_w2_sg16;
#endif

namespace {

inline size_t nc_ceil(size_t n, size_t d) {
    return (n + d - 1u) / d;
}

template <int NT> void launch_nc_sq_relu_clamp(sycl::queue & q, const q4a_nc & a) {
    const size_t total = (size_t) a.T * (size_t) a.E;
    if (total == 0u) return;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_nc_sq_relu_clamp<NT>>(q4s_range(nc_ceil(total, NT), 1u, 1u, (size_t) NT),
                                                   [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                       q4k_nc_sq_relu_clamp_body<NT>(q4_item(ndi), a);
                                                   });
    });
}

template <int NT>
void launch_nc_sq_relu_clamp_masked(sycl::queue & q, const float * src, const int32_t * sel_idx, int32_t n_expert,
                                    const q4_wdesc & w_d, float * out, int32_t slots, int32_t n_out, float clamp_scale) {
    const size_t total = (size_t) slots * (size_t) n_out;
    if (total == 0u) return;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_nc_sq_relu_clamp_masked<NT>>(
            q4s_range(nc_ceil(total, NT), 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                const q4_item it(ndi);
                const int64_t idx = (int64_t) it.bx() * NT + it.tid();
                if (idx >= (int64_t) total) return;
                const int64_t s = idx / n_out;
                const int32_t e = sel_idx[s];
                if (e < 0 || e >= n_expert || q4d_expert(w_d, e) == nullptr) {
                    return;
                }
                const float v = src[idx];
                float       y = 0.0f;
                if (v > 0.0f) {
                    if (clamp_scale > 0.0f) {
                        const float z  = v / clamp_scale;
                        const float e2 = q4x_expf(-2.0f * z);
                        const float u  = clamp_scale * ((1.0f - e2) / (1.0f + e2));
                        y              = u * u;
                    } else {
                        y = v * v;
                    }
                }
                out[idx] = y;
            });
    });
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_nc_moe_w1_noslm_body(const q4_item & it, const q4a_nc a) {
    const int k = it.by();
    const int t = it.bz();
    if (k >= a.top_k || t >= a.T) return;
    const int             e    = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) k];
    const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
    if (base == nullptr) return;
    const int             n_in  = a.w_d.n_in;
    const int             n_out = a.w_d.n_out;
    const float *         x_src = a.x + (size_t) t * (size_t) n_in;
    const int             r     = it.bx() * 16 + q4_group16(it);
    const int             lane  = q4_lane16(it);
    const bool            on    = (r < n_out);
    const uint8_t * const row   = on ? (base + (uint64_t) r * a.w_d.row_bytes) : base;
    const float           acc   = q4k_nc_row_dot_s<TYPE, 16>(lane, row, on ? n_in : 0, x_src);
    const float           v     = q4_sum16(it, acc) * a.w_d.scale;
    if (on && lane == 0) {
        float y = 0.0f;
        if (v > 0.0f) {
            if (a.clamp_scale > 0.0f) {
                const float z  = v / a.clamp_scale;
                const float e2 = q4x_expf(-2.0f * z);
                const float u  = a.clamp_scale * ((1.0f - e2) / (1.0f + e2));
                y              = u * u;
            } else {
                y = v * v;
            }
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) k) * (size_t) n_out + (size_t) r] = y;
    }
}

template <int NT>
Q4_DEV void q4s_nc_moe_w2_combine_body(const q4_item & it, const float * lane_buf, const float * scores,
                                       const int32_t * sel_idx, const q4_wdesc w_d, int32_t n_expert, int32_t T,
                                       int32_t top_k, int32_t n_out, float * out) {
    const int r = it.bx() * NT + it.tid();
    const int t = it.by();
    if (r >= n_out || t >= T) return;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const size_t slot = (size_t) t * (size_t) top_k + (size_t) k;
        const int    e    = sel_idx[slot];
        if (e >= 0 && e < n_expert && q4d_expert(w_d, e) != nullptr) {
            sum = q4_fma(scores[slot], lane_buf[slot * (size_t) n_out + (size_t) r], sum);
        }
    }
    out[(size_t) t * (size_t) n_out + (size_t) r] = sum;
}

template <int NT, uint32_t TYPE> void launch_nc_moe_w1(sycl::queue & q, const q4a_nc & a) {
    const size_t lds =
        (a.w_d.n_in <= 2048) ? (((size_t) a.w_d.n_in * sizeof(float) + 15u) & ~(size_t) 15u) : 0u;
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_nc_moe_w1_sqrelu_noslm<NT, TYPE>>(
                q4s_range(nc_ceil((size_t) a.w_d.n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_nc_moe_w1_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_nc_moe_w1_sqrelu<NT, TYPE>>(
            q4s_range(nc_ceil((size_t) a.w_d.n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_nc_moe_w1_sqrelu_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <int NT, uint32_t TYPE> void launch_nc_moe_w2(sycl::queue & q, const q4a_nc & a) {
    const size_t lds = 16u * sizeof(float);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_nc_moe_w2_accum<NT, TYPE>>(
            q4s_range(nc_ceil((size_t) a.w_d.n_out, 4u), (size_t) a.T, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_nc_moe_w2_accum_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

#if Q4_SYCL_SG == 16
template <uint32_t TYPE> constexpr size_t q4s_nc_sg16_lds_bytes() {
    if constexpr (TYPE == q4::T_IQ2_S) {
        return 1024u * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        return 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        return 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        return 512u * sizeof(uint32_t);
    } else {
        return 0u;
    }
}

template <uint32_t TYPE>
inline void q4s_nc_sg16_load_lut(const q4_item & it, unsigned char * lds, uint64_t *& sm_iq2, uint32_t *& sm_iq3,
                                 uint32_t *& sm_sgn) {
    sm_iq2 = nullptr;
    sm_iq3 = nullptr;
    sm_sgn = nullptr;
    const int tid = it.tid();
    if constexpr (TYPE == q4::T_IQ2_S) {
        sm_iq2 = q4_lds_take<uint64_t>(lds, 1024u);
        for (int i = tid; i < 1024; i += 128) sm_iq2[i] = mq::grids.twoRows1024[i];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        sm_iq2 = q4_lds_take<uint64_t>(lds, 256u);
        sm_sgn = q4_lds_take<uint32_t>(lds, 128u);
        for (int i = tid; i < 256; i += 128) sm_iq2[i] = mq::grids.twoRows256[i];
        sm_sgn[tid] = mq::signs.evenMask[tid];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        sm_iq3 = q4_lds_take<uint32_t>(lds, 256u);
        sm_sgn = q4_lds_take<uint32_t>(lds, 128u);
        for (int i = tid; i < 256; i += 128) sm_iq3[i] = mq::grids.threeRows256[i];
        sm_sgn[tid] = mq::signs.evenMask[tid];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        sm_iq3 = q4_lds_take<uint32_t>(lds, 512u);
        for (int i = tid; i < 512; i += 128) sm_iq3[i] = mq::grids.threeRows512[i];
        q4_sync(it);
    } else {
        (void) lds;
        (void) tid;
    }
}

template <uint32_t TYPE>
inline void q4s_nc_sg16_2row_dot(const sycl::sub_group & sg, int l16, const uint8_t * row0, const uint8_t * row1,
                                 int n_in, bool xa16, const uint64_t * sm_iq2, const uint32_t * sm_iq3,
                                 const uint32_t * sm_sgn, const float * x, float & acc0, float & acc1) {
    (void) sm_iq2;
    (void) sm_iq3;
    (void) sm_sgn;
    if constexpr (TYPE == q4::T_MXFP4) {
        q4s_dec::mxfp4_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_Q8_0) {
        q4s_dec::q8_0_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        q4s_dec::iq2_xxs_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, sm_iq2, sm_sgn, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        q4s_dec::iq2_s_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, sm_iq2, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        q4s_dec::iq3_xxs_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, sm_iq3, sm_sgn, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        q4s_dec::iq3_s_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, sm_iq3, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        q4s_dec::iq4_xs_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_Q4_K) {
        q4s_dec::q4_k_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_Q5_K) {
        q4s_dec::q5_k_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, x, acc0, acc1);
    } else if constexpr (TYPE == q4::T_Q6_K) {
        q4s_dec::q6_k_2row_dot_sg16(sg, l16, row0, row1, n_in, xa16, x, acc0, acc1);
    }
}

template <uint32_t TYPE>
inline void q4s_nc_moe_w1_sg16_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    uint64_t * sm_iq2 = nullptr;
    uint32_t * sm_iq3 = nullptr;
    uint32_t * sm_sgn = nullptr;
    q4s_nc_sg16_load_lut<TYPE>(it, lds, sm_iq2, sm_iq3, sm_sgn);

    const int k = it.by();
    const int t = it.bz();
    if (k >= a.top_k || t >= a.T) return;
    const int             e    = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) k];
    const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
    if (base == nullptr) return;
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r0  = (it.bx() * 8 + sgi) * 2;
    if (r0 >= a.w_d.n_out) return;
    const bool has1 = (r0 + 1 < a.w_d.n_out);

    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       row0 = base + (uint64_t) r0 * a.w_d.row_bytes;
    const uint8_t *       row1 = has1 ? (row0 + a.w_d.row_bytes) : row0;
    const float *         x    = a.x + (size_t) t * (size_t) a.w_d.n_in;
    const bool            xa16 = ((uintptr_t) x & 15u) == 0u;
    float                 acc0 = 0.0f, acc1 = 0.0f;
    q4s_nc_sg16_2row_dot<TYPE>(sg, l16, row0, row1, a.w_d.n_in, xa16, sm_iq2, sm_iq3, sm_sgn, x, acc0, acc1);
    const float v0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>()) * a.w_d.scale;
    const float v1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) * a.w_d.scale;
    if (l16 == 0) {
        auto act = [&](float v) {
            float y = 0.0f;
            if (v > 0.0f) {
                if (a.clamp_scale > 0.0f) {
                    const float z  = v / a.clamp_scale;
                    const float e2 = q4x_expf(-2.0f * z);
                    const float u  = a.clamp_scale * ((1.0f - e2) / (1.0f + e2));
                    y              = u * u;
                } else {
                    y = v * v;
                }
            }
            return y;
        };
        const size_t ob = ((size_t) t * (size_t) a.top_k + (size_t) k) * (size_t) a.w_d.n_out;
        a.out[ob + (size_t) r0] = act(v0);
        if (has1) a.out[ob + (size_t) (r0 + 1)] = act(v1);
    }
}

template <uint32_t TYPE>
inline void q4s_nc_moe_w2_sg16_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    uint64_t * sm_iq2 = nullptr;
    uint32_t * sm_iq3 = nullptr;
    uint32_t * sm_sgn = nullptr;
    q4s_nc_sg16_load_lut<TYPE>(it, lds, sm_iq2, sm_iq3, sm_sgn);

    const int t = it.by();
    if (t >= a.T) return;
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r0  = (it.bx() * 8 + sgi) * 2;
    if (r0 >= a.w_d.n_out) return;
    const bool has1 = (r0 + 1 < a.w_d.n_out);

    const sycl::sub_group sg   = it.ndi.get_sub_group();
    float                 tot0 = 0.0f, tot1 = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
        const size_t          slot = (size_t) t * (size_t) a.top_k + (size_t) k;
        const int             e    = a.sel_idx[slot];
        const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
        if (base == nullptr) continue;
        const uint8_t * row0 = base + (uint64_t) r0 * a.w_d.row_bytes;
        const uint8_t * row1 = has1 ? (row0 + a.w_d.row_bytes) : row0;
        const float *   x    = a.x + slot * (size_t) a.w_d.n_in;
        const bool      xa16 = ((uintptr_t) x & 15u) == 0u;
        float           acc0 = 0.0f, acc1 = 0.0f;
        q4s_nc_sg16_2row_dot<TYPE>(sg, l16, row0, row1, a.w_d.n_in, xa16, sm_iq2, sm_iq3, sm_sgn, x, acc0, acc1);
        const float v0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>()) * a.w_d.scale;
        const float v1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) * a.w_d.scale;
        if (l16 == 0) {
            tot0 = q4_fma(a.scores[slot], v0, tot0);
            tot1 = q4_fma(a.scores[slot], v1, tot1);
        }
    }
    if (l16 == 0) {
        a.out[(size_t) t * (size_t) a.w_d.n_out + (size_t) r0] = tot0;
        if (has1) a.out[(size_t) t * (size_t) a.w_d.n_out + (size_t) (r0 + 1)] = tot1;
    }
}

template <uint32_t TYPE> void launch_nc_moe_w1_sg16(sycl::queue & q, const q4a_nc & a) {
    constexpr size_t lds = q4s_nc_sg16_lds_bytes<TYPE>();
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_nc_moe_w1_sg16<TYPE>>(
            q4s_range(nc_ceil((size_t) a.w_d.n_out, 16u), (size_t) a.top_k, (size_t) a.T, 128u),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(128) {
                q4s_nc_moe_w1_sg16_body<TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <uint32_t TYPE> void launch_nc_moe_w2_sg16(sycl::queue & q, const q4a_nc & a) {
    constexpr size_t lds = q4s_nc_sg16_lds_bytes<TYPE>();
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_nc_moe_w2_sg16<TYPE>>(
            q4s_range(nc_ceil((size_t) a.w_d.n_out, 16u), (size_t) a.T, 1u, 128u),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(128) {
                q4s_nc_moe_w2_sg16_body<TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}
#endif

}  // namespace

void q4s_nc_ext(sycl::queue & q, const q4a_nc & a, const q4s_ext_ctx * ctx) {
    switch (a.op) {
        case q4_nc_wide_init: {
            if (a.WR < 1 || a.WR > 8) throw q4::error("nc_ext: wide_init WR out of range 1..8");
            const size_t total = (size_t) a.T * (size_t) a.WR * (size_t) a.E;
            if (total == 0u) return;
            constexpr int NT = q4k_nc_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_wide_init<NT>>(q4s_range(nc_ceil(total, NT), 1u, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_nc_wide_init_body<NT>(q4_item(ndi), a);
                                                       });
            });
            break;
        }
        case q4_nc_wide_read: {
            if (a.WR < 1 || a.WR > 8) throw q4::error("nc_ext: wide_read WR out of range 1..8");
            if (a.mode != 0) throw q4::error("nc_ext: wide_read invalid mode " + std::to_string(a.mode));
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT = q4k_nc_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_wide_read<NT>>(
                    q4s_range(nc_ceil((size_t) a.E, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_nc_wide_read_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_nc_wide_write: {
            if (a.WR < 1 || a.WR > 8) throw q4::error("nc_ext: wide_write WR out of range 1..8");
            if (a.mode != 0) throw q4::error("nc_ext: wide_write invalid mode " + std::to_string(a.mode));
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT = q4k_nc_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_wide_write<NT>>(
                    q4s_range(nc_ceil((size_t) a.E, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_nc_wide_write_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_nc_sq_relu_clamp: {
            launch_nc_sq_relu_clamp<q4k_nc_nt>(q, a);
            break;
        }
        case q4_nc_gdp_conv_silu_l2: {
            if (a.CK < 1 || a.CK > 8) throw q4::error("nc_ext: gdp_conv_silu CK out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT = q4k_nc_nt;
            if (a.T > 16 && a.out != a.x) {
                q.submit([&](sycl::handler & h) {
                    h.parallel_for<q4s_k_nc_gdp_conv_silu_pf<NT>>(
                        q4s_range(nc_ceil((size_t) a.E, NT), nc_ceil((size_t) a.T, 32u), 1u, (size_t) NT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4k_nc_gdp_conv_silu_pf_body<NT>(q4_item(ndi), a);
                        });
                });
                if (a.CK > 1 && a.state != nullptr) {
                    q.submit([&](sycl::handler & h) {
                        h.parallel_for<q4s_k_nc_gdp_conv_ring_tail<NT>>(
                            q4s_range(nc_ceil((size_t) a.E, NT), 1u, 1u, (size_t) NT),
                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4k_nc_gdp_conv_ring_tail_body<NT>(q4_item(ndi), a);
                            });
                    });
                }
            } else {
                q.submit([&](sycl::handler & h) {
                    h.parallel_for<q4s_k_nc_gdp_conv_silu<NT>>(
                        q4s_range(nc_ceil((size_t) a.E, NT), 1u, 1u, (size_t) NT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4k_nc_gdp_conv_silu_body<NT>(q4_item(ndi), a);
                        });
                });
            }
            if (a.D > 0) {
                if ((a.E % a.D) != 0) throw q4::error("nc_ext: l2_head_norm E not divisible by D");
                constexpr int GNT = q4k_nc_gdp_nt;
                const size_t  lds = ((size_t) Q4_RED_FLOATS(GNT) * sizeof(float) + 15u) & ~(size_t) 15u;
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(lds), h);
                    h.parallel_for<q4s_k_nc_l2_head_norm<GNT>>(
                        q4s_range((size_t) (a.E / a.D), (size_t) a.T, 1u, (size_t) GNT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(GNT) {
                            q4k_nc_l2_head_norm_body<GNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
            }
            break;
        }
        case q4_nc_gdp_step: {
            if (a.mode != 0) throw q4::error("nc_ext: gdp_step invalid mode " + std::to_string(a.mode));
            if (a.T <= 0 || a.H <= 0) return;
            if (ctx != nullptr && !ctx->repeatable && (ctx->prompt_fast || ctx->fast) && ctx->get_scratch != nullptr &&
                a.T >= 16 && a.D == 128 && a.VD == 64 && a.HH == 3 &&
                a.x != nullptr && a.x2 != nullptr && a.x3 != nullptr && a.x4 != nullptr &&
                a.x5 != nullptr && a.x6 != nullptr && a.x7 != nullptr && a.state != nullptr && a.out != nullptr) {
                const size_t lds_mat = q4k_nc_gdp_wy_mat_lds();
                const size_t lds_st  = q4k_nc_gdp_wy_state_lds();
                const uint64_t need_wy_f = q4k_nc_gdp_wy_scratch_floats(a.T, a.H);
                const uint64_t blk_ch_f  = (uint64_t) a.H * q4k_nc_gdp_wy_blk_floats;
                size_t need_bytes = 0u, q_bytes = 0u, k_bytes = 0u, v_bytes = 0u, s_bytes = 0u, o_bytes = 0u;
                if (q4s_slm_fits(q, lds_mat) && q4s_slm_fits(q, lds_st) &&
                    q4s_checked_mul_size((size_t) need_wy_f, sizeof(float), need_bytes) &&
                    q4s_checked_mul_size((size_t) a.T * (size_t) a.H * 128u, sizeof(float), q_bytes) &&
                    q4s_checked_mul_size((size_t) a.T * (size_t) a.H * 3u * 128u, sizeof(float), k_bytes) &&
                    q4s_checked_mul_size((size_t) a.T * (size_t) a.H * 3u * 64u, sizeof(float), v_bytes) &&
                    q4s_checked_mul_size((size_t) a.H * 64u * 128u, sizeof(float), s_bytes) &&
                    q4s_checked_mul_size((size_t) a.T * (size_t) a.H * 64u, sizeof(float), o_bytes)) {
                    void * const buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_bytes);
                    const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                            ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                            : 0u;
                    const uint64_t have_f = have / sizeof(float);
                    int32_t wave_ch = (blk_ch_f > 0u) ? (int32_t) (have_f / blk_ch_f) : 0;
                    if (wave_ch > q4k_nc_gdp_wy_wave_ch) wave_ch = q4k_nc_gdp_wy_wave_ch;
                    if (buf != nullptr && wave_ch >= 1 &&
                        !q4s_ranges_overlap(buf, have, a.x, q_bytes) &&
                        !q4s_ranges_overlap(buf, have, a.x2, k_bytes) &&
                        !q4s_ranges_overlap(buf, have, a.x3, v_bytes) &&
                        !q4s_ranges_overlap(buf, have, a.state, s_bytes) &&
                        !q4s_ranges_overlap(buf, have, a.out, o_bytes)) {
                        float * const wy_buf = static_cast<float *>(buf);
                        const int32_t wave_t = wave_ch * q4k_nc_gdp_wy_ct;
                        const size_t  grid_v = (size_t) ((a.VD + 31) / 32);
                        for (int32_t t_base = 0; t_base < a.T; t_base += wave_t) {
                            const int32_t T_wave = (a.T - t_base < wave_t) ? (a.T - t_base) : wave_t;
                            const size_t  nch    = (size_t) ((T_wave + q4k_nc_gdp_wy_ct - 1) / q4k_nc_gdp_wy_ct);
                            q.submit([&](sycl::handler & h) {
                                q4s_lds_acc sm(q4s_lds_size(lds_mat), h);
                                h.parallel_for<q4s_k_nc_gdp_wy_mat<q4k_nc_nt>>(
                                    q4s_range(nch, (size_t) a.H, 1u, (size_t) q4k_nc_nt),
                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_nc_nt) {
                                        q4k_nc_gdp_wy_mat_body<q4k_nc_nt>(q4_item(ndi), q4s_lds_ptr(sm), a, wy_buf,
                                                                          t_base, T_wave);
                                    });
                            });
                            q.submit([&](sycl::handler & h) {
                                q4s_lds_acc sm(q4s_lds_size(lds_st), h);
                                h.parallel_for<q4s_k_nc_gdp_wy_state<q4k_nc_nt>>(
                                    q4s_range((size_t) a.H, grid_v, 1u, (size_t) q4k_nc_nt),
                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_nc_nt) {
                                        q4k_nc_gdp_wy_state_body<q4k_nc_nt>(q4_item(ndi), q4s_lds_ptr(sm), a, wy_buf,
                                                                            t_base, T_wave);
                                    });
                            });
                        }
                        break;
                    }
                }
            }
            constexpr int GNT     = q4k_nc_gdp_nt;
            const bool    fast_t1 = (a.T == 1 && a.D > 0 && a.D <= 256 && a.HH > 0 && a.HH <= 8);
            const size_t  split_v = (fast_t1 && a.VD >= 64) ? 4u : 1u;
            const size_t  lds     = fast_t1
                                        ? ((((size_t) a.HH * (size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u) +
                                           (((size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u))
                                        : (((size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_nc_gdp_step<GNT>>(q4s_range((size_t) a.H, split_v, 1u, (size_t) GNT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(GNT) {
                                                           q4k_nc_gdp_step_body<GNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_nc_rms_mul_silu: {
            if (a.T <= 0 || a.E <= 0) return;
            const int32_t G = (a.VD > 0) ? a.VD : a.E;
            if (G <= 0 || (a.E % G) != 0) throw q4::error("nc_ext: rms_mul_silu invalid group size");
            const int32_t n_groups = a.E / G;
            constexpr int GNT      = q4k_nc_gdp_nt;
            const size_t  lds      = ((size_t) Q4_RED_FLOATS(GNT) * sizeof(float) + 15u) & ~(size_t) 15u;
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_nc_rms_mul_silu<GNT>>(
                    q4s_range((size_t) n_groups, (size_t) a.T, 1u, (size_t) GNT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(GNT) {
                        q4k_nc_rms_mul_silu_body<GNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_nc_dsa_kv_append: {
            const size_t kv_w   = (size_t) a.KVH * (size_t) a.D;
            const size_t kv_tot = (a.kv_fmt == 3) ? ((size_t) a.T * ((kv_w + 31u) >> 5)) : ((size_t) a.T * kv_w);
            const size_t id_tot = (a.state3 != nullptr && a.ID > 0)
                                      ? ((a.kv_fmt == 3) ? ((size_t) a.T * (((size_t) a.ID + 31u) >> 5))
                                                         : ((size_t) a.T * (size_t) a.ID))
                                      : 0u;
            const size_t total  = (kv_tot > id_tot) ? kv_tot : id_tot;
            if (total == 0u) return;
            constexpr int NT = q4k_nc_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_dsa_kv_append<NT>>(q4s_range(nc_ceil(total, NT), 1u, 1u, (size_t) NT),
                                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                               q4k_nc_dsa_kv_append_body<NT>(q4_item(ndi), a);
                                                           });
            });
            break;
        }
        case q4_nc_dsa_score: {
            const int32_t max_kv = (a.d_pos != nullptr) ? a.kv_cap : (a.pos0 + a.T);
            if (a.T <= 0 || max_kv <= 0) return;
            if (a.ID <= 0 || a.IH <= 0) throw q4::error("nc_ext: dsa_score invalid ID/IH");
            constexpr int NT = q4k_nc_nt;
            if (a.IH <= 64 && (a.ID & 3) == 0 && a.IH * a.ID <= 4096) {
                const size_t lds = (((size_t) a.IH * (size_t) a.ID * sizeof(float) + 15u) & ~(size_t) 15u) +
                                   (((size_t) a.IH * sizeof(float) + 15u) & ~(size_t) 15u);
                if (q4s_slm_fits(q, lds)) {
                    q.submit([&](sycl::handler & h) {
                        q4s_lds_acc sm(q4s_lds_size(lds), h);
                        h.parallel_for<q4s_k_nc_dsa_score_fast<NT>>(
                            q4s_range(nc_ceil((size_t) max_kv, NT), (size_t) a.T, 1u, (size_t) NT),
                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4k_nc_dsa_score_fast_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    });
                    break;
                }
            }
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_dsa_score<NT>>(
                    q4s_range(nc_ceil((size_t) max_kv, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_nc_dsa_score_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_nc_dsa_topk: {
            if (a.T <= 0) return;
            if (a.top_k <= 0) throw q4::error("nc_ext: dsa_topk top_k must be positive");
            constexpr int NT = q4k_nc_nt;
            if (a.top_k <= 2048) {
                const size_t fast_lds = (((size_t) 2048u * sizeof(uint32_t) + 15u) & ~(size_t) 15u) +
                                        (((size_t) 2048u * sizeof(int32_t) + 15u) & ~(size_t) 15u) +
                                        (((size_t) 16u * sizeof(uint32_t) + 15u) & ~(size_t) 15u) +
                                        (((size_t) 8u * sizeof(uint32_t) + 15u) & ~(size_t) 15u);
                if (q4s_slm_fits(q, fast_lds)) {
                    q.submit([&](sycl::handler & h) {
                        q4s_lds_acc sm(q4s_lds_size(fast_lds), h);
                        h.parallel_for<q4s_k_nc_dsa_topk_fast<NT>>(
                            q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4k_nc_dsa_topk_fast_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    });
                    break;
                }
            }
            const size_t lds = (((size_t) NT * sizeof(float) + 15u) & ~(size_t) 15u) +
                               (((size_t) NT * sizeof(int32_t) + 15u) & ~(size_t) 15u);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_nc_dsa_topk<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                          q4k_nc_dsa_topk_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                      });
            });
            break;
        }
        case q4_nc_dsa_attn: {
            if (a.T <= 0 || a.H <= 0) return;
            constexpr int GNT = q4k_nc_gdp_nt;
            const size_t  lds = (((size_t) Q4_RED_FLOATS(GNT) * sizeof(float) + 15u) & ~(size_t) 15u) +
                                2u * (((size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_nc_dsa_attn<GNT>>(q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) GNT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(GNT) {
                                                           q4k_nc_dsa_attn_body<GNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_nc_moe_route: {
            if (a.mode != 0 && a.mode != 1) {
                throw q4::error("nc_ext: moe_route invalid mode " + std::to_string(a.mode));
            }
            if (a.T <= 0 || a.n_expert <= 0) return;
            const int32_t K = (a.top_k < a.n_expert) ? a.top_k : a.n_expert;
            if (K <= 0 || K > 256) throw q4::error("nc_ext: moe_route top_k out of range 1..256");
            constexpr int NT  = q4k_nc_nt;
            const size_t  lds = 2u * (((size_t) NT * sizeof(float) + 15u) & ~(size_t) 15u) +
                                (((size_t) NT * sizeof(int32_t) + 15u) & ~(size_t) 15u) +
                                (((size_t) K * sizeof(int32_t) + 15u) & ~(size_t) 15u) +
                                (((size_t) K * sizeof(float) + 15u) & ~(size_t) 15u);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_nc_moe_route<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_nc_moe_route_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_nc_moe_accum_add: {
            const size_t total = (size_t) a.T * (size_t) a.E;
            if (total == 0u) return;
            constexpr int NT = q4k_nc_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_moe_accum_add<NT>>(q4s_range(nc_ceil(total, NT), 1u, 1u, (size_t) NT),
                                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                               q4k_nc_moe_accum_add_body<NT>(q4_item(ndi), a);
                                                           });
            });
            break;
        }
        case q4_nc_moe_w1_sqrelu: {
            if (a.T <= 0 || a.top_k <= 0 || a.w_d.n_in <= 0 || a.w_d.n_out <= 0 || !a.x || !a.sel_idx || !a.out) {
                throw q4::error("nc_ext: moe_w1_sqrelu invalid args");
            }
            size_t slots_sz = 0u, out_bytes = 0u, x_bytes = 0u, sel_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.top_k, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_d.n_out, (size_t) a.w_d.n_out, sizeof(float),
                                          out_bytes) ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.w_d.n_in, (size_t) a.w_d.n_in, sizeof(float),
                                          x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes)) {
                throw q4::error("nc_ext: moe_w1_sqrelu extent overflow");
            }
            const bool x_ovl = q4s_matrix_2d_overlap(a.out, slots_sz, (size_t) a.w_d.n_out, (size_t) a.w_d.n_out,
                                                     sizeof(float), a.x, (size_t) a.T, (size_t) a.w_d.n_in,
                                                     (size_t) a.w_d.n_in, sizeof(float));
            const bool sel_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel_idx, sel_bytes);
            const bool out_ovl = x_ovl || sel_ovl;
            if (ctx != nullptr && ctx->prompt_fast && ctx->get_scratch != nullptr && a.n_expert > 0 &&
                a.T >= q4s_xmx_moe_min_t(q)) {
                size_t out_b = 0u, sel_b = 0u, hdr_b = 0u, need_b = 0u;
                const size_t xmx_b = q4s_xmx_moe_grouped_bytes(a.w_d, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                if (xmx_b > 0u && (!out_ovl || q4s_checked_align256(out_bytes, out_b)) &&
                    (!sel_ovl || q4s_checked_align256(sel_bytes, sel_b)) &&
                    q4s_checked_add_size(out_b, sel_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                    void *         buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                    const size_t   have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                              ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                              : 0u;
                    const uint64_t gen  = (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                    if (buf != nullptr && have > hdr_b &&
                        (hdr_b == 0u || (!q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                                         !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                                         !q4s_ranges_overlap(buf, hdr_b, a.sel_idx, sel_bytes)))) {
                        uint8_t *        bp    = static_cast<uint8_t *>(buf);
                        float *          dst   = out_ovl ? reinterpret_cast<float *>(bp) : a.out;
                        void *           x_buf = bp + hdr_b;
                        const size_t     x_cap = have - hdr_b;
                        q4s_xmx_moe_prep prep{};
                        if (q4s_xmx_moe_grouped_proj(q, a.w_d, a.n_expert, a.T, a.top_k, a.sel_idx, a.x, a.w_d.n_in,
                                                     false, dst, a.w_d.n_out, x_buf, x_cap, ctx->l2_bytes, false, false,
                                                     &prep, gen, ctx->recording)) {
                            const int32_t * sel_use = a.sel_idx;
                            if (sel_ovl) {
                                int32_t * sel_stage = reinterpret_cast<int32_t *>(bp + out_b);
                                q.memcpy(sel_stage, a.sel_idx, sel_bytes);
                                sel_use = sel_stage;
                            }
                            launch_nc_sq_relu_clamp_masked<q4k_nc_nt>(q, dst, sel_use, a.n_expert, a.w_d, a.out,
                                                                      (int32_t) slots_sz, a.w_d.n_out, a.clamp_scale);
                            break;
                        }
                    }
                }
            }
            q4a_nc  fb        = a;
            float * stage_out = nullptr;
            if (out_ovl) {
                void *       buf  = (ctx != nullptr && ctx->get_scratch != nullptr)
                                        ? ctx->get_scratch(ctx->opaque, ctx->dev, out_bytes)
                                        : nullptr;
                const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                        ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                        : 0u;
                if (buf == nullptr || have < out_bytes || q4s_ranges_overlap(buf, out_bytes, a.out, out_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.x, x_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.sel_idx, sel_bytes)) {
                    throw q4::error("nc_ext: moe_w1_sqrelu overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                q.memcpy(stage_out, a.out, out_bytes);
                fb.out = stage_out;
            }
            bool did_sg16 = false;
#if Q4_SYCL_SG == 16
            if (ctx != nullptr && ctx->fast) {
                if ((fb.w_d.n_in % 32) == 0 && fb.w_d.type == q4::T_MXFP4) {
                    launch_nc_moe_w1_sg16<q4::T_MXFP4>(q, fb);
                    did_sg16 = true;
                } else if ((fb.w_d.n_in % 32) == 0 && fb.w_d.type == q4::T_Q8_0) {
                    launch_nc_moe_w1_sg16<q4::T_Q8_0>(q, fb);
                    did_sg16 = true;
                } else if ((fb.w_d.n_in % 256) == 0) {
                    auto try_sg16 = [&](auto tag_type) {
                        constexpr uint32_t TT = decltype(tag_type)::value;
                        if (q4s_slm_fits(q, q4s_nc_sg16_lds_bytes<TT>())) {
                            launch_nc_moe_w1_sg16<TT>(q, fb);
                            did_sg16 = true;
                        }
                    };
                    switch (fb.w_d.type) {
                        case q4::T_IQ3_S:   try_sg16(std::integral_constant<uint32_t, q4::T_IQ3_S>{}); break;
                        case q4::T_IQ2_S:   try_sg16(std::integral_constant<uint32_t, q4::T_IQ2_S>{}); break;
                        case q4::T_IQ3_XXS: try_sg16(std::integral_constant<uint32_t, q4::T_IQ3_XXS>{}); break;
                        case q4::T_IQ2_XXS: try_sg16(std::integral_constant<uint32_t, q4::T_IQ2_XXS>{}); break;
                        case q4::T_IQ4_XS:  try_sg16(std::integral_constant<uint32_t, q4::T_IQ4_XS>{}); break;
                        case q4::T_Q4_K:    try_sg16(std::integral_constant<uint32_t, q4::T_Q4_K>{}); break;
                        case q4::T_Q5_K:    try_sg16(std::integral_constant<uint32_t, q4::T_Q5_K>{}); break;
                        case q4::T_Q6_K:    try_sg16(std::integral_constant<uint32_t, q4::T_Q6_K>{}); break;
                        default: break;
                    }
                }
            }
#endif
            if (!did_sg16) {
                switch (fb.w_d.type) {
#define Q4S_NC_W1_CASE(T) case q4::T_##T: launch_nc_moe_w1<q4k_nc_nt, q4::T_##T>(q, fb); break;
                    Q4_WTYPES(Q4S_NC_W1_CASE)
#undef Q4S_NC_W1_CASE
                    default:
                        throw q4::error("nc_ext: moe_w1_sqrelu unsupported weight type " + std::to_string(fb.w_d.type));
                }
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_nc_moe_w2_accum: {
            if (a.T <= 0 || a.top_k <= 0 || a.w_d.n_in <= 0 || a.w_d.n_out <= 0 || !a.x || !a.sel_idx || !a.scores ||
                !a.out) {
                throw q4::error("nc_ext: moe_w2_accum invalid args");
            }
            size_t slots_sz = 0u, out_bytes = 0u, lane_bytes = 0u, x_bytes = 0u, sel_bytes = 0u, scores_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.top_k, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.w_d.n_out, (size_t) a.w_d.n_out, sizeof(float),
                                          out_bytes) ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_d.n_out, (size_t) a.w_d.n_out, sizeof(float),
                                          lane_bytes) ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_d.n_in, (size_t) a.w_d.n_in, sizeof(float), x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(float), scores_bytes)) {
                throw q4::error("nc_ext: moe_w2_accum extent overflow");
            }
            const bool meta_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel_idx, sel_bytes) ||
                                  q4s_ranges_overlap(a.out, out_bytes, a.scores, scores_bytes);
            const bool out_ovl = meta_ovl || q4s_ranges_overlap(a.out, out_bytes, a.x, x_bytes);
            if (ctx != nullptr && ctx->prompt_fast && ctx->get_scratch != nullptr && a.n_expert > 0 &&
                a.T >= q4s_xmx_moe_min_t(q)) {
                size_t lane_b = 0u, out_b = 0u, hdr_b = 0u, need_b = 0u;
                const size_t xmx_b = q4s_xmx_moe_grouped_bytes(a.w_d, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                if (xmx_b > 0u && q4s_checked_align256(lane_bytes, lane_b) &&
                    (!meta_ovl || q4s_checked_align256(out_bytes, out_b)) &&
                    q4s_checked_add_size(lane_b, out_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                    void *         buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                    const size_t   have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                              ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                              : 0u;
                    const uint64_t gen  = (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                    if (buf != nullptr && have > hdr_b && !q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.sel_idx, sel_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.scores, scores_bytes)) {
                        uint8_t *        bp    = static_cast<uint8_t *>(buf);
                        float *          lbuf  = reinterpret_cast<float *>(bp);
                        void *           x_buf = bp + hdr_b;
                        const size_t     x_cap = have - hdr_b;
                        q4s_xmx_moe_prep prep{};
                        if (q4s_xmx_moe_grouped_proj(q, a.w_d, a.n_expert, a.T, a.top_k, a.sel_idx, a.x, a.w_d.n_in,
                                                     true, lbuf, a.w_d.n_out, x_buf, x_cap, ctx->l2_bytes, false,
                                                     false, &prep, gen, ctx->recording)) {
                            constexpr int NT = q4k_nc_nt;
                            const q4_wdesc wd = a.w_d;
                            const float *  sc = a.scores;
                            const int32_t * si = a.sel_idx;
                            float *        yo = meta_ovl ? reinterpret_cast<float *>(bp + lane_b) : a.out;
                            const int32_t  ne = a.n_expert, T = a.T, tk = a.top_k, no = a.w_d.n_out;
                            q.submit([&](sycl::handler & h) {
                                h.parallel_for<q4s_k_nc_moe_w2_combine<NT>>(
                                    q4s_range(nc_ceil((size_t) no, (size_t) NT), (size_t) T, 1u, (size_t) NT),
                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                        q4s_nc_moe_w2_combine_body<NT>(q4_item(ndi), lbuf, sc, si, wd, ne, T, tk, no,
                                                                       yo);
                                    });
                            });
                            if (meta_ovl) {
                                q.memcpy(a.out, yo, out_bytes);
                            }
                            break;
                        }
                    }
                }
            }
            q4a_nc  fb        = a;
            float * stage_out = nullptr;
            if (out_ovl) {
                void *       buf  = (ctx != nullptr && ctx->get_scratch != nullptr)
                                        ? ctx->get_scratch(ctx->opaque, ctx->dev, out_bytes)
                                        : nullptr;
                const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                        ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                        : 0u;
                if (buf == nullptr || have < out_bytes || q4s_ranges_overlap(buf, out_bytes, a.out, out_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.x, x_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.sel_idx, sel_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.scores, scores_bytes)) {
                    throw q4::error("nc_ext: moe_w2_accum overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                fb.out    = stage_out;
            }
            bool did_sg16 = false;
#if Q4_SYCL_SG == 16
            if (ctx != nullptr && ctx->fast) {
                if ((fb.w_d.n_in % 32) == 0 && fb.w_d.type == q4::T_MXFP4) {
                    launch_nc_moe_w2_sg16<q4::T_MXFP4>(q, fb);
                    did_sg16 = true;
                } else if ((fb.w_d.n_in % 32) == 0 && fb.w_d.type == q4::T_Q8_0) {
                    launch_nc_moe_w2_sg16<q4::T_Q8_0>(q, fb);
                    did_sg16 = true;
                } else if ((fb.w_d.n_in % 256) == 0) {
                    auto try_sg16 = [&](auto tag_type) {
                        constexpr uint32_t TT = decltype(tag_type)::value;
                        if (q4s_slm_fits(q, q4s_nc_sg16_lds_bytes<TT>())) {
                            launch_nc_moe_w2_sg16<TT>(q, fb);
                            did_sg16 = true;
                        }
                    };
                    switch (fb.w_d.type) {
                        case q4::T_IQ3_S:   try_sg16(std::integral_constant<uint32_t, q4::T_IQ3_S>{}); break;
                        case q4::T_IQ2_S:   try_sg16(std::integral_constant<uint32_t, q4::T_IQ2_S>{}); break;
                        case q4::T_IQ3_XXS: try_sg16(std::integral_constant<uint32_t, q4::T_IQ3_XXS>{}); break;
                        case q4::T_IQ2_XXS: try_sg16(std::integral_constant<uint32_t, q4::T_IQ2_XXS>{}); break;
                        case q4::T_IQ4_XS:  try_sg16(std::integral_constant<uint32_t, q4::T_IQ4_XS>{}); break;
                        case q4::T_Q4_K:    try_sg16(std::integral_constant<uint32_t, q4::T_Q4_K>{}); break;
                        case q4::T_Q5_K:    try_sg16(std::integral_constant<uint32_t, q4::T_Q5_K>{}); break;
                        case q4::T_Q6_K:    try_sg16(std::integral_constant<uint32_t, q4::T_Q6_K>{}); break;
                        default: break;
                    }
                }
            }
#endif
            if (!did_sg16) {
                switch (fb.w_d.type) {
#define Q4S_NC_W2_CASE(T) case q4::T_##T: launch_nc_moe_w2<q4k_nc_nt, q4::T_##T>(q, fb); break;
                    Q4_WTYPES(Q4S_NC_W2_CASE)
#undef Q4S_NC_W2_CASE
                    default:
                        throw q4::error("nc_ext: moe_w2_accum unsupported weight type " + std::to_string(fb.w_d.type));
                }
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_nc_seal4_pack: {
            if (a.T <= 0 || a.D <= 0) return;
            if ((a.D & 31) != 0 || a.x == nullptr || a.out == nullptr) {
                throw q4::error("nc_ext: seal4_pack invalid args");
            }
            q4a_seal4_codec sc{};
            sc.src_f32 = a.x;
            sc.dst_q4  = reinterpret_cast<uint8_t *>(a.out);
            sc.n_rows  = a.T;
            sc.dim     = a.D;
            const size_t total = (size_t) a.T * (size_t) (a.D / q4k_seal4_blk_elems);
            constexpr int NT   = q4k_seal4_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_seal4_pack<NT>>(
                    q4s_range(nc_ceil(total, (size_t) NT), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_nc_seal4_pack<NT>(q4_item(ndi), nullptr, sc);
                    });
            });
            break;
        }
        case q4_nc_seal4_unpack: {
            if (a.T <= 0 || a.D <= 0) return;
            if ((a.D & 31) != 0 || a.x == nullptr || a.out == nullptr) {
                throw q4::error("nc_ext: seal4_unpack invalid args");
            }
            q4a_seal4_codec sc{};
            sc.src_q4  = reinterpret_cast<const uint8_t *>(a.x);
            sc.dst_f32 = a.out;
            sc.n_rows  = a.T;
            sc.dim     = a.D;
            const size_t total = (size_t) a.T * (size_t) (a.D / q4k_seal4_blk_elems);
            constexpr int NT   = q4k_seal4_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_seal4_unpack<NT>>(
                    q4s_range(nc_ceil(total, (size_t) NT), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_nc_seal4_unpack<NT>(q4_item(ndi), nullptr, sc);
                    });
            });
            break;
        }
        case q4_nc_seal4_dot: {
            if (a.kv_cap <= 0 || a.D <= 0) return;
            if ((a.D & 31) != 0 || a.x == nullptr || a.x2 == nullptr || a.scores == nullptr) {
                throw q4::error("nc_ext: seal4_dot invalid args");
            }
            q4a_seal4_dot sd{};
            sd.q      = a.x;
            sd.k_q4   = reinterpret_cast<const uint8_t *>(a.x2);
            sd.scores = a.scores;
            sd.scale  = a.attn_scale;
            sd.n_keys = a.kv_cap;
            sd.dim    = a.D;
            constexpr int NT = q4k_seal4_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_seal4_dot<NT>>(
                    q4s_range(nc_ceil((size_t) a.kv_cap, (size_t) NT), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_nc_seal4_dot<NT>(q4_item(ndi), nullptr, sd);
                    });
            });
            break;
        }
        case q4_nc_q8_float_gemv: {
            if (a.T <= 0 || a.E <= 0 || a.D <= 0) return;
            if (a.T > 8 || (a.D & 31) != 0 || a.w == nullptr || a.x == nullptr || a.out == nullptr) {
                throw q4::error("nc_ext: q8_float_gemv invalid args");
            }
            q4a_q8_float_gemv qg{};
            qg.w      = reinterpret_cast<const uint8_t *>(a.w);
            qg.x      = a.x;
            qg.y      = a.out;
            qg.n_rows = a.T;
            qg.n_out  = a.E;
            qg.n_in   = a.D;
            constexpr int NT = q4k_q8f_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_q8_float_gemv<NT>>(
                    q4s_range(nc_ceil((size_t) a.E, 16u), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_nc_q8_float_gemv<NT>(q4_item(ndi), nullptr, qg);
                    });
            });
            break;
        }
        case q4_nc_dhead_put_q8: {
            if (a.E <= 0 || a.D <= 0) return;
            if ((a.D & 31) != 0 || a.w == nullptr || a.sel_idx == nullptr || a.out == nullptr) {
                throw q4::error("nc_ext: dhead_put_q8 invalid args");
            }
            q4a_dhead_put_q8 dh{};
            dh.src_q8   = reinterpret_cast<const uint8_t *>(a.w);
            dh.pick_ids = a.sel_idx;
            dh.dst_bf16 = reinterpret_cast<uint16_t *>(a.out);
            dh.k_vocab  = a.E;
            dh.dim      = a.D;
            const size_t nb = (size_t) (a.D / 32);
            constexpr int NT = q4k_dhead_q8_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_nc_dhead_put_q8<NT>>(
                    q4s_range(nc_ceil(nb, (size_t) NT), (size_t) a.E, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_nc_dhead_put_q8<NT>(q4_item(ndi), nullptr, dh);
                    });
            });
            break;
        }
        default:
            throw q4::error("nc_ext: unknown op " + std::to_string(a.op));
    }
}

void q4s_nc_ext_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_nc_wide_init<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_wide_init<256>");
    q4s_check_kernel<q4s_k_nc_wide_read<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_wide_read<256>");
    q4s_check_kernel<q4s_k_nc_wide_write<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_wide_write<256>");
    q4s_check_kernel<q4s_k_nc_sq_relu_clamp<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_sq_relu_clamp<256>");
    q4s_check_kernel<q4s_k_nc_gdp_conv_silu<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_gdp_conv_silu<256>");
    q4s_check_kernel<q4s_k_nc_gdp_conv_silu_pf<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_gdp_conv_silu_pf<256>");
    q4s_check_kernel<q4s_k_nc_gdp_conv_ring_tail<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_gdp_conv_ring_tail<256>");
    q4s_check_kernel<q4s_k_nc_l2_head_norm<q4k_nc_gdp_nt>>(q, q4k_nc_gdp_nt, "q4k_nc_l2_head_norm<128>");
    q4s_check_kernel<q4s_k_nc_gdp_step<q4k_nc_gdp_nt>>(q, q4k_nc_gdp_nt, "q4k_nc_gdp_step<128>");
    q4s_check_kernel<q4s_k_nc_gdp_wy_mat<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_gdp_wy_mat<256>");
    q4s_check_kernel<q4s_k_nc_gdp_wy_state<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_gdp_wy_state<256>");
    q4s_check_kernel<q4s_k_nc_rms_mul_silu<q4k_nc_gdp_nt>>(q, q4k_nc_gdp_nt, "q4k_nc_rms_mul_silu<128>");
    q4s_check_kernel<q4s_k_nc_dsa_kv_append<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_dsa_kv_append<256>");
    q4s_check_kernel<q4s_k_nc_dsa_score<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_dsa_score<256>");
    q4s_check_kernel<q4s_k_nc_dsa_score_fast<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_dsa_score_fast<256>");
    q4s_check_kernel<q4s_k_nc_dsa_topk<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_dsa_topk<256>");
    q4s_check_kernel<q4s_k_nc_dsa_topk_fast<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_dsa_topk_fast<256>");
    q4s_check_kernel<q4s_k_nc_dsa_attn<q4k_nc_gdp_nt>>(q, q4k_nc_gdp_nt, "q4k_nc_dsa_attn<128>");
    q4s_check_kernel<q4s_k_nc_moe_route<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_moe_route<256>");
    q4s_check_kernel<q4s_k_nc_moe_accum_add<q4k_nc_nt>>(q, q4k_nc_nt, "q4k_nc_moe_accum_add<256>");
    q4s_check_kernel<q4s_k_nc_moe_w2_combine<q4k_nc_nt>>(q, q4k_nc_nt, "q4s_nc_moe_w2_combine<256>");
    q4s_check_kernel<q4s_k_nc_seal4_pack<q4k_seal4_nt>>(q, q4k_seal4_nt, "q4k_nc_seal4_pack<256>");
    q4s_check_kernel<q4s_k_nc_seal4_unpack<q4k_seal4_nt>>(q, q4k_seal4_nt, "q4k_nc_seal4_unpack<256>");
    q4s_check_kernel<q4s_k_nc_seal4_dot<q4k_seal4_nt>>(q, q4k_seal4_nt, "q4k_nc_seal4_dot<256>");
    q4s_check_kernel<q4s_k_nc_q8_float_gemv<q4k_q8f_nt>>(q, q4k_q8f_nt, "q4k_nc_q8_float_gemv<256>");
    q4s_check_kernel<q4s_k_nc_dhead_put_q8<q4k_dhead_q8_nt>>(q, q4k_dhead_q8_nt, "q4k_nc_dhead_put_q8<256>");
#if Q4_SYCL_SG == 16
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_MXFP4>>(q, 128u, "q4s_nc_moe_w1_sg16<MXFP4>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_Q8_0>>(q, 128u, "q4s_nc_moe_w1_sg16<Q8_0>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_IQ3_S>>(q, 128u, "q4s_nc_moe_w1_sg16<IQ3_S>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_IQ2_S>>(q, 128u, "q4s_nc_moe_w1_sg16<IQ2_S>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_IQ3_XXS>>(q, 128u, "q4s_nc_moe_w1_sg16<IQ3_XXS>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_IQ2_XXS>>(q, 128u, "q4s_nc_moe_w1_sg16<IQ2_XXS>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_IQ4_XS>>(q, 128u, "q4s_nc_moe_w1_sg16<IQ4_XS>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_Q4_K>>(q, 128u, "q4s_nc_moe_w1_sg16<Q4_K>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_Q5_K>>(q, 128u, "q4s_nc_moe_w1_sg16<Q5_K>");
    q4s_check_kernel<q4s_k_nc_moe_w1_sg16<q4::T_Q6_K>>(q, 128u, "q4s_nc_moe_w1_sg16<Q6_K>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_MXFP4>>(q, 128u, "q4s_nc_moe_w2_sg16<MXFP4>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_Q8_0>>(q, 128u, "q4s_nc_moe_w2_sg16<Q8_0>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_IQ3_S>>(q, 128u, "q4s_nc_moe_w2_sg16<IQ3_S>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_IQ2_S>>(q, 128u, "q4s_nc_moe_w2_sg16<IQ2_S>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_IQ3_XXS>>(q, 128u, "q4s_nc_moe_w2_sg16<IQ3_XXS>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_IQ2_XXS>>(q, 128u, "q4s_nc_moe_w2_sg16<IQ2_XXS>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_IQ4_XS>>(q, 128u, "q4s_nc_moe_w2_sg16<IQ4_XS>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_Q4_K>>(q, 128u, "q4s_nc_moe_w2_sg16<Q4_K>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_Q5_K>>(q, 128u, "q4s_nc_moe_w2_sg16<Q5_K>");
    q4s_check_kernel<q4s_k_nc_moe_w2_sg16<q4::T_Q6_K>>(q, 128u, "q4s_nc_moe_w2_sg16<Q6_K>");
#endif
}
