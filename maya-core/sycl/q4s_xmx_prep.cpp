// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_xmx_prep.cpp - Multi-target SG=16 F16 prep, weight dequantization, and MoE slab prep kernels shared by both
// Xe2+ (Battlemage/Lunar Lake) and Xe1 (Alchemist A770/A750/A380) XMX paths. Compiled with all Q4_SYCL_TARGETS so
// every Intel Arc family gets native AOT images without runtime JIT.

#include "q4s_xmx_prep.h"

#include "../gpu/q4k_pf_tc.h"

#include <string>

#if Q4_SYCL_SG == 16

template <bool SPLIT> class q4s_k_tc_x16;
template <uint32_t TYPE, bool SPLIT> class q4s_k_tc_w16;
template <uint32_t TYPE> class q4s_k_tc_w16_n256;
template <uint32_t TYPE> class q4s_k_tc_w16_sg16;
class q4s_k_pf_x16;
class q4s_k_pf_prep;
template <uint32_t TYPE> class q4s_k_pf_wslab_iq;
template <uint32_t TYPE> class q4s_k_pf_wslab_sg16;
template <uint32_t TYPE> class q4s_k_pf_wslab_gen;
class q4s_k_head_x16;
template <uint32_t TYPE> class q4s_k_head_w16;
template <int NT> class q4s_k_tc_hcmix;

namespace {

inline uint16_t prep_f32_to_f16(float f) {
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f));
}

inline void prep_split_f16(float vs, uint16_t & hi, uint16_t & lo) {
    const sycl::half h = static_cast<sycl::half>(vs);
    hi                 = sycl::bit_cast<uint16_t>(h);
    lo                 = sycl::bit_cast<uint16_t>(static_cast<sycl::half>((vs - static_cast<float>(h)) * 2048.0f));
}

template <bool SPLIT>
inline void prep_x_to_f16_body(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    const int  t      = it.bx();
    const int  tid    = it.tid();
    const int  n      = a.n_in;
    const int  ldk    = a.ldk;
    uint16_t * dst    = a.x16 + (int64_t) t * ldk;
    uint16_t * dst_lo = SPLIT ? (a.x16_lo + (int64_t) t * ldk) : nullptr;
    if (t >= a.T) {
        if ((((uintptr_t) dst & 3u) == 0u) && (ldk & 1) == 0 && (!SPLIT || (((uintptr_t) dst_lo & 3u) == 0u))) {
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(dst_lo) : nullptr;
            const int  ldk2 = ldk >> 1;
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
                if constexpr (SPLIT) {
                    dl32[k] = 0u;
                }
            }
        } else {
            for (int k = tid; k < ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
                if constexpr (SPLIT) {
                    dst_lo[k] = 0u;
                }
            }
        }
        return;
    }
    const float * src = a.x + (int64_t) t * a.ldx;
    float *       sm  = q4_lds_take<float>(lds, 16);

    if (n <= 8192 && (n & 3) == 0 && (((uintptr_t) dst & 3u) == 0u) && (ldk & 1) == 0 &&
        (!SPLIT || (((uintptr_t) dst_lo & 3u) == 0u))) {
        const bool a16 = (((uintptr_t) src & 15u) == 0u);
        float      rv[32];
        float      m  = 0.0f;
        int        ni = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            float v0, v1, v2, v3;
            if (a16) {
                const q4f_w4 u = q4f_ld16(src + k);
                v0             = q4_as_f32(u.v[0]);
                v1             = q4_as_f32(u.v[1]);
                v2             = q4_as_f32(u.v[2]);
                v3             = q4_as_f32(u.v[3]);
            } else {
                v0 = src[k + 0];
                v1 = src[k + 1];
                v2 = src[k + 2];
                v3 = src[k + 3];
            }
            rv[ni + 0] = v0;
            rv[ni + 1] = v1;
            rv[ni + 2] = v2;
            rv[ni + 3] = v3;
            m          = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            ni += 4;
        }
        const float amax = q4k_tc_block_max(it, sm, m);
        const int   expo = SPLIT ? q4k_tc_f16_expo(amax) : q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
        uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(dst_lo) : nullptr;
        int        idx  = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            const float v0 = expo != 0 ? rv[idx + 0] * sc : rv[idx + 0];
            const float v1 = expo != 0 ? rv[idx + 1] * sc : rv[idx + 1];
            const float v2 = expo != 0 ? rv[idx + 2] * sc : rv[idx + 2];
            const float v3 = expo != 0 ? rv[idx + 3] * sc : rv[idx + 3];
            if constexpr (SPLIT) {
                uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
                prep_split_f16(v0, h0, l0);
                prep_split_f16(v1, h1, l1);
                prep_split_f16(v2, h2, l2);
                prep_split_f16(v3, h3, l3);
                d32[(k >> 1) + 0]  = (uint32_t) h0 | ((uint32_t) h1 << 16);
                d32[(k >> 1) + 1]  = (uint32_t) h2 | ((uint32_t) h3 << 16);
                dl32[(k >> 1) + 0] = (uint32_t) l0 | ((uint32_t) l1 << 16);
                dl32[(k >> 1) + 1] = (uint32_t) l2 | ((uint32_t) l3 << 16);
            } else {
                const uint32_t h0  = prep_f32_to_f16(v0);
                const uint32_t h1  = prep_f32_to_f16(v1);
                const uint32_t h2  = prep_f32_to_f16(v2);
                const uint32_t h3  = prep_f32_to_f16(v3);
                d32[(k >> 1) + 0]  = h0 | (h1 << 16);
                d32[(k >> 1) + 1]  = h2 | (h3 << 16);
            }
            idx += 4;
        }
        for (int k = n + tid; k < ldk; k += Q4_TC_NT) {
            dst[k] = 0;
            if constexpr (SPLIT) {
                dst_lo[k] = 0;
            }
        }
        return;
    }
    q4k_tc_x_to_f16<Q4_TC_NT, SPLIT>(it, lds, a);
}

template <uint32_t TYPE, bool SPLIT>
inline void prep_w_to_f16_body(const q4_item & it, unsigned char * lds, const q4a_tc_w & a) {
    const int rl = it.bx();
    if (rl >= a.n_rows) {
        const int  tid    = it.tid();
        uint16_t * dst    = a.w16 + (int64_t) rl * a.ldk;
        uint16_t * dst_lo = SPLIT ? (a.w16_lo + (int64_t) rl * a.ldk) : nullptr;
        if ((((uintptr_t) dst & 3u) == 0u) && (a.ldk & 1) == 0 && (!SPLIT || (((uintptr_t) dst_lo & 3u) == 0u))) {
            const int  ldk2 = a.ldk >> 1;
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(dst_lo) : nullptr;
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
                if constexpr (SPLIT) {
                    dl32[k] = 0u;
                }
            }
        } else {
            for (int k = tid; k < a.ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
                if constexpr (SPLIT) {
                    dst_lo[k] = 0u;
                }
            }
        }
        return;
    }
    q4k_tc_w_to_f16<Q4_TC_NT, TYPE, SPLIT>(it, lds, a);
}

inline void prep_pf_x_to_f16_body(const q4_item & it, unsigned char * lds, const q4s_xmx::pf_x_args & a) {
    const int  t   = it.bx();
    const int  tid = it.tid();
    const int  n   = a.n_in;
    const int  ldk = a.ldk;
    uint16_t * dst = a.x16 + (int64_t) t * ldk;
    if (t >= a.T) {
        if ((((uintptr_t) dst & 3u) == 0u) && (ldk & 1) == 0) {
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            const int  ldk2 = ldk >> 1;
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
            }
        } else {
            for (int k = tid; k < ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
            }
        }
        if (tid == 0) {
            a.inv_cs[t] = 0.0f;
        }
        return;
    }
    const int raw_col  = a.cols != nullptr ? a.cols[t] : t;
    const int slot_lim = (a.max_slots > 0) ? a.max_slots : a.T;
    if (raw_col < 0 || raw_col >= slot_lim) {
        if ((((uintptr_t) dst & 3u) == 0u) && (ldk & 1) == 0) {
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            const int  ldk2 = ldk >> 1;
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
            }
        } else {
            for (int k = tid; k < ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
            }
        }
        if (tid == 0) {
            a.inv_cs[t] = 0.0f;
        }
        return;
    }
    const int eff_x_rows = (a.x_rows > 0) ? a.x_rows : a.T;
    const int col        = (a.cols != nullptr && a.x_div > 1) ? (raw_col / a.x_div) : raw_col;
    if (col < 0 || col >= eff_x_rows) {
        if ((((uintptr_t) dst & 3u) == 0u) && (ldk & 1) == 0) {
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            const int  ldk2 = ldk >> 1;
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
            }
        } else {
            for (int k = tid; k < ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
            }
        }
        if (tid == 0) {
            a.inv_cs[t] = 0.0f;
        }
        return;
    }
    const float * src = a.x + (int64_t) col * a.ldx;
    float *       sm  = q4_lds_take<float>(lds, 16);

    if (n <= 8192 && (n & 3) == 0 && (((uintptr_t) dst & 3u) == 0u) && (ldk & 1) == 0) {
        const bool a16 = (((uintptr_t) src & 15u) == 0u);
        float      rv[32];
        float      m  = 0.0f;
        int        ni = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            float v0, v1, v2, v3;
            if (a16) {
                const q4f_w4 u = q4f_ld16(src + k);
                v0             = q4_as_f32(u.v[0]);
                v1             = q4_as_f32(u.v[1]);
                v2             = q4_as_f32(u.v[2]);
                v3             = q4_as_f32(u.v[3]);
            } else {
                v0 = src[k + 0];
                v1 = src[k + 1];
                v2 = src[k + 2];
                v3 = src[k + 3];
            }
            rv[ni + 0] = v0;
            rv[ni + 1] = v1;
            rv[ni + 2] = v2;
            rv[ni + 3] = v3;
            m          = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            ni += 4;
        }
        const float amax = q4k_tc_block_max(it, sm, m);
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint32_t * d32 = reinterpret_cast<uint32_t *>(dst);
        int        idx = 0;
        for (int k = tid * 4; k < n; k += Q4_TC_NT * 4) {
            const float    v0 = expo != 0 ? rv[idx + 0] * sc : rv[idx + 0];
            const float    v1 = expo != 0 ? rv[idx + 1] * sc : rv[idx + 1];
            const float    v2 = expo != 0 ? rv[idx + 2] * sc : rv[idx + 2];
            const float    v3 = expo != 0 ? rv[idx + 3] * sc : rv[idx + 3];
            const uint32_t h0 = prep_f32_to_f16(v0);
            const uint32_t h1 = prep_f32_to_f16(v1);
            const uint32_t h2 = prep_f32_to_f16(v2);
            const uint32_t h3 = prep_f32_to_f16(v3);
            d32[(k >> 1) + 0] = h0 | (h1 << 16);
            d32[(k >> 1) + 1] = h2 | (h3 << 16);
            idx += 4;
        }
        for (int k = n + tid; k < ldk; k += Q4_TC_NT) {
            dst[k] = 0;
        }
        return;
    }

    float m = 0.0f;
    for (int k = tid; k < n; k += Q4_TC_NT) {
        m = q4_max(m, q4_fabsf(src[k]));
    }
    const float amax = q4k_tc_block_max(it, sm, m);
    const int   expo = q4k_f16_expo(amax);
    const float sc   = q4k_pow2(-expo);
    if (tid == 0) {
        a.inv_cs[t] = q4k_pow2(expo);
    }
    for (int k = tid; k < n; k += Q4_TC_NT) {
        dst[k] = prep_f32_to_f16(expo != 0 ? src[k] * sc : src[k]);
    }
    for (int k = n + tid; k < ldk; k += Q4_TC_NT) {
        dst[k] = 0;
    }
}

inline void prep_pf_slab_prep_body(const q4_item & it, unsigned char * lds, const q4s_xmx::pf_prep_args & a) {
    (void) lds;
    const int tid = it.tid();
    for (int s = tid; s < a.n_slabs; s += Q4_TC_NT) {
        a.slab_u0[s] = 0;
        a.slab_un[s] = 0;
        a.slab_t0[s] = a.n_tiles;
        a.slab_t1[s] = 0;
    }
    q4_sync(it);
    if (tid == 0) {
        int n_u    = 0;
        int prev_e = -1;
        for (int ti = 0; ti < a.n_tiles; ++ti) {
            const int e    = (int) a.tiles[3 * ti + 0];
            const int c0   = (int) a.tiles[3 * ti + 1];
            const int ncol = (int) a.tiles[3 * ti + 2];
            if (e < 0 || a.max_experts <= 0 || e >= a.max_experts || c0 < 0 || ncol <= 0 || ncol > 64 ||
                (a.total_cols > 0 && (int64_t) c0 + (int64_t) ncol > (int64_t) a.total_cols)) {
                a.tile_eloc[ti] = -1;
                continue;
            }
            if (e != prev_e) {
                if (n_u >= a.n_tiles) {
                    a.tile_eloc[ti] = -1;
                    continue;
                }
                prev_e          = e;
                a.uniq_exp[n_u] = e;
                const int s     = n_u / a.slab_e;
                if (s < a.n_slabs) {
                    if (a.slab_un[s] == 0) {
                        a.slab_u0[s] = n_u;
                    }
                    a.slab_un[s] += 1;
                }
                ++n_u;
            }
            const int u     = n_u - 1;
            const int s     = u / a.slab_e;
            a.tile_eloc[ti] = u - s * a.slab_e;
            if (s < a.n_slabs) {
                if (ti < a.slab_t0[s]) {
                    a.slab_t0[s] = ti;
                }
                if (ti + 1 > a.slab_t1[s]) {
                    a.slab_t1[s] = ti + 1;
                }
            }
        }
        a.slab_t1[a.n_slabs] = n_u;
    }
}

template <uint32_t TYPE>
inline void prep_pf_w_slab_iq_body(const q4_item & it, unsigned char * lds, const q4s_xmx::pf_wslab_args & a) {
    const int n_exp_s = a.slab_un[a.slab_idx];
    if (n_exp_s <= 0) {
        return;
    }
    const int u0         = a.slab_u0[a.slab_idx];
    const int tid        = it.tid();
    const int n_in       = a.w.n_in;
    const int ldk        = a.ldk;
    const int nr_pad     = a.nr_pad;
    const int n_out      = a.w.n_out;
    const int total_rows = n_exp_s * nr_pad;
    const int r_par      = 2048 / n_in;
    const int t_per_row  = n_in >> 3;
    const int r_sub      = tid / t_per_row;
    const int t_loc      = tid - r_sub * t_per_row;
    const int sb         = t_loc >> 5;
    const int ib         = (t_loc >> 2) & 7;
    const int l          = t_loc & 3;
    const int row0       = it.bx() * (8 * r_par);
    if (row0 >= total_rows) {
        return;
    }

    uint32_t * sm_iq1 = nullptr;
    uint64_t * sm_iq2 = nullptr;
    uint32_t * sm_sgn = nullptr;
    if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M) {
        sm_iq1 = q4_lds_take<uint32_t>(lds, 2048u);
        for (int i = tid; i < 2048; i += Q4_TC_NT) {
            sm_iq1[i] = mq::packed.ternaryPairs[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        sm_iq2      = q4_lds_take<uint64_t>(lds, 256u);
        sm_sgn      = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid] = mq::grids.twoRows256[tid];
        if (tid < 128) {
            sm_sgn[tid] = mq::signs.evenMask[tid];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        sm_iq2            = q4_lds_take<uint64_t>(lds, 512u);
        sm_sgn            = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid]       = mq::grids.twoRows512[tid];
        sm_iq2[tid + 256] = mq::grids.twoRows512[tid + 256];
        if (tid < 128) {
            sm_sgn[tid] = mq::signs.evenMask[tid];
        }
    }
    q4_sync(it);
    (void) sm_iq1;
    (void) sm_iq2;
    (void) sm_sgn;

    const sycl::sub_group sg = it.ndi.get_sub_group();
    for (int dr = 0; dr < 8; ++dr) {
        const int row_loc = row0 + dr * r_par + r_sub;
        if (row_loc >= total_rows) {
            break;
        }
        const int  e_loc = row_loc / nr_pad;
        const int  r     = row_loc - e_loc * nr_pad;
        const int  e     = a.uniq_exp[u0 + e_loc];
        uint32_t * d32   = reinterpret_cast<uint32_t *>(a.w16 + (int64_t) row_loc * ldk + t_loc * 8);
        if (r >= n_out) {
            d32[0] = 0u;
            d32[1] = 0u;
            d32[2] = 0u;
            d32[3] = 0u;
            if (t_loc == 0) {
                a.inv_wr[row_loc] = 0.0f;
            }
            continue;
        }
        const uint8_t * base = (e >= 0 && a.max_experts > 0 && e < a.max_experts) ? q4d_expert(a.w, e) : nullptr;
        if (base == nullptr) {
            d32[0] = 0u;
            d32[1] = 0u;
            d32[2] = 0u;
            d32[3] = 0u;
            if (t_loc == 0) {
                a.inv_wr[row_loc] = 0.0f;
            }
            continue;
        }
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const int       l16 = tid & 15;
        const int       nsb = n_in >> 8;
        float           dm  = 0.0f;
        if constexpr (TYPE == q4::T_IQ1_S) {
            for (int sbi = l16; sbi < nsb; sbi += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) sbi * 50u))));
            }
        } else if constexpr (TYPE == q4::T_IQ1_M) {
            for (int sbi = l16; sbi < nsb; sbi += 16) {
                const uint8_t * bp = row + (uint64_t) sbi * 56u;
                const uint32_t  s0 = q4d_le16(bp + 48);
                const uint32_t  s1 = q4d_le16(bp + 50);
                const uint32_t  s2 = q4d_le16(bp + 52);
                const uint32_t  s3 = q4d_le16(bp + 54);
                const float     dv = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
                dm                 = q4_max(dm, q4_fabsf(dv));
            }
        } else {
            constexpr uint64_t BYTES = q4d<TYPE>::BYTES;
            for (int sbi = l16; sbi < nsb; sbi += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) sbi * BYTES))));
            }
        }
        constexpr float MULT = (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M) ? 17.0f : 167.0f;
        const float     amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * MULT;
        const int       ex   = q4k_f16_expo(amax);
        const float     ws   = q4k_pow2(-ex);
        if (t_loc == 0) {
            a.inv_wr[row_loc] = q4k_pow2(ex);
        }

        if constexpr (TYPE == q4::T_IQ1_S) {
            const uint8_t * b     = row + (uint64_t) sb * 50;
            const float     d     = q4d_f16(q4d_le16(b));
            const uint32_t  h     = q4d_le16(b + 34 + 2 * ib);
            const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * ws;
            const float     delta = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
            const uint32_t  lut[3] = {
                (uint32_t) prep_f32_to_f16(dl * (-1.0f + delta)),
                (uint32_t) prep_f32_to_f16(dl * delta),
                (uint32_t) prep_f32_to_f16(dl * (1.0f + delta)),
            };
            const uint32_t idx  = (uint32_t) b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);
            const uint32_t grid = sm_iq1[idx];
            d32[0]              = lut[grid & 3u] | (lut[(grid >> 8) & 3u] << 16);
            d32[1]              = lut[(grid >> 16) & 3u] | (lut[(grid >> 24) & 3u] << 16);
            d32[2]              = lut[(grid >> 4) & 3u] | (lut[(grid >> 12) & 3u] << 16);
            d32[3]              = lut[(grid >> 20) & 3u] | (lut[(grid >> 28) & 3u] << 16);
        } else if constexpr (TYPE == q4::T_IQ1_M) {
            const uint8_t * b    = row + (uint64_t) sb * 56;
            const uint32_t  s0   = q4d_le16(b + 48);
            const uint32_t  s1   = q4d_le16(b + 50);
            const uint32_t  s2   = q4d_le16(b + 52);
            const uint32_t  s3   = q4d_le16(b + 54);
            const float     d    = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
            const uint32_t  sw   = q4d_le16(b + 48 + 2 * (ib >> 1));
            const int       rr   = l >> 1;
            const int       sh   = 6 * (ib & 1) + 3 * rr;
            const float     dl   = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u) * ws;
            const uint32_t  hq   = b[32 + 2 * ib + rr];
            const uint32_t  idx  = (uint32_t) b[4 * ib + l] | (((l & 1) != 0 ? hq << 4 : hq << 8) & 0x700u);
            const float     delta = (hq & ((l & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -mq::ternaryShift : mq::ternaryShift;
            const uint32_t  lut[3] = {
                (uint32_t) prep_f32_to_f16(dl * (-1.0f + delta)),
                (uint32_t) prep_f32_to_f16(dl * delta),
                (uint32_t) prep_f32_to_f16(dl * (1.0f + delta)),
            };
            const uint32_t grid = sm_iq1[idx];
            d32[0]              = lut[grid & 3u] | (lut[(grid >> 8) & 3u] << 16);
            d32[1]              = lut[(grid >> 16) & 3u] | (lut[(grid >> 24) & 3u] << 16);
            d32[2]              = lut[(grid >> 4) & 3u] | (lut[(grid >> 12) & 3u] << 16);
            d32[3]              = lut[(grid >> 20) & 3u] | (lut[(grid >> 28) & 3u] << 16);
        } else if constexpr (TYPE == q4::T_IQ2_XXS) {
            const uint8_t * b     = row + (uint64_t) sb * 66;
            const float     d     = q4d_f16(q4d_le16(b));
            const uint8_t * g     = b + 2 + 8 * ib;
            const uint32_t  aux   = q4d_le32(g + 4);
            const float     db    = d * (0.5f + (float) (aux >> 28)) * 0.25f * ws;
            const uint64_t  grid  = sm_iq2[g[l]];
            const uint32_t  signs = sm_sgn[(aux >> (7 * l)) & 127u];
            uint32_t        pv[4];
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t h0 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 0)) ^ (((signs >> (2 * j + 0)) & 1u) << 15);
                const uint32_t h1 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 1)) ^ (((signs >> (2 * j + 1)) & 1u) << 15);
                pv[j]             = h0 | (h1 << 16);
            }
            *reinterpret_cast<sycl::uint4 *>(d32) = sycl::uint4(pv[0], pv[1], pv[2], pv[3]);
        } else if constexpr (TYPE == q4::T_IQ2_XS) {
            const uint8_t * b     = row + (uint64_t) sb * 74;
            const float     d     = q4d_f16(q4d_le16(b));
            const int       rr    = l >> 1;
            const uint32_t  sc    = ((uint32_t) b[66 + ib] >> (4 * rr)) & 15u;
            const float     db    = d * (0.5f + (float) sc) * 0.25f * ws;
            const uint32_t  q     = q4d_le16(b + 2 + 2 * (4 * ib + l));
            const uint64_t  grid  = sm_iq2[q & 511u];
            const uint32_t  signs = sm_sgn[q >> 9];
            uint32_t        pv[4];
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t h0 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 0)) ^ (((signs >> (2 * j + 0)) & 1u) << 15);
                const uint32_t h1 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 1)) ^ (((signs >> (2 * j + 1)) & 1u) << 15);
                pv[j]             = h0 | (h1 << 16);
            }
            *reinterpret_cast<sycl::uint4 *>(d32) = sycl::uint4(pv[0], pv[1], pv[2], pv[3]);
        }
    }
}

// 1-SG-per-row (16 rows per 256-thread WG) single-pass header-bound F16 dequantizer for arbitrary n_in multiples.
// Covers IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS (with SLM-cached LUTs), plus Q4_K, Q6_K, Q8_0, MXFP4,
// NVFP4 (zero SLM). Handles Hy4.1 (n_in=1536), DS4/GLM53/NC (n_in=1536/2560/3072/4096), and IK2 (NVFP4/Q8_0).
template <uint32_t TYPE>
constexpr bool prep_sg16_fast_type() {
    return TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ2_XS ||
           TYPE == q4::T_IQ2_S || TYPE == q4::T_IQ3_XXS || TYPE == q4::T_IQ3_S || TYPE == q4::T_IQ4_NL ||
           TYPE == q4::T_IQ4_XS || TYPE == q4::T_Q4_0 || TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K ||
           TYPE == q4::T_Q6_K || TYPE == q4::T_Q8_0 || TYPE == q4::T_MXFP4 || TYPE == q4::T_NVFP4;
}

inline void prep_check_weight_contract(const q4_wdesc & w, int32_t n_rows, int32_t row_off, int32_t nr_pad, int32_t ldk,
                                       const uint16_t * w16, const uint16_t * w16_lo, const float * inv_wr, bool split,
                                       bool is_moe, const char * tag) {
    if (w16 == nullptr || inv_wr == nullptr || (split && w16_lo == nullptr)) {
        throw q4::error(std::string(tag) + ": null output buffer");
    }
    if (w.data == nullptr && w.experts == nullptr) {
        throw q4::error(std::string(tag) + ": null weight buffer");
    }
    if (w.n_in <= 0 || w.n_out <= 0 || n_rows <= 0 || row_off < 0 ||
        (int64_t) row_off + (int64_t) n_rows > (int64_t) w.n_out) {
        throw q4::error(std::string(tag) + ": invalid weight dimensions or row range");
    }
    if (ldk < w.n_in) {
        throw q4::error(std::string(tag) + ": destination pitch ldk < n_in");
    }
    if (nr_pad < n_rows) {
        throw q4::error(std::string(tag) + ": padded extent nr_pad < n_rows");
    }
    if (w.type == q4::T_I8G128) {
        if (is_moe || (w.n_in % 128) != 0 || w.row_bytes < (uint64_t) (w.n_in / 128) * 130u) {
            throw q4::error(std::string(tag) + ": invalid I8G128 weight descriptor");
        }
        return;
    }
    int qk = 0, qb = 0;
    if (!q4d_block_of(w.type, qk, qb) || (w.n_in % qk) != 0 ||
        w.row_bytes < (uint64_t) (w.n_in / qk) * (uint64_t) qb) {
        throw q4::error(std::string(tag) + ": invalid weight block geometry or row_bytes");
    }
}

template <uint32_t TYPE>
inline bool prep_sg16_shape_ok(int32_t n_in, int32_t ldk, const uint16_t * w16) {
    // Pure fast-path alignment/geometry eligibility (contract validity is enforced upfront before dispatch):
    // 16-byte vector stores in IQ2_* and packed half2 stores require 16B base alignment and ldk % 8 == 0.
    if ((((uintptr_t) w16 & 15u) != 0u) || (ldk & 7) != 0) {
        return false;
    }
    if constexpr (TYPE == q4::T_Q8_0 || TYPE == q4::T_Q4_0 || TYPE == q4::T_MXFP4 || TYPE == q4::T_IQ4_NL) {
        return (n_in % 32) == 0;
    } else if constexpr (TYPE == q4::T_NVFP4) {
        return (n_in % 64) == 0;
    } else {
        return (n_in % 256) == 0;
    }
}

template <uint32_t TYPE>
constexpr size_t prep_sg16_lds_bytes() {
    if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M) {
        return 2048u * sizeof(uint32_t) + 128u;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        return 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t) + 128u;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        return 512u * sizeof(uint64_t) + 128u * sizeof(uint32_t) + 128u;
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        return 1024u * sizeof(uint64_t) + 128u;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        return 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t) + 128u;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        return 512u * sizeof(uint32_t) + 128u;
    } else {
        return 128u;
    }
}

inline void prep_k4_sc_pair(uint32_t sw0, uint32_t sw1, uint32_t sw2, int j64, int & sc0, int & mn0, int & sc1,
                            int & mn1) {
    if (j64 == 0) {
        sc0 = (int) (sw0 & 63u);
        mn0 = (int) (sw1 & 63u);
        sc1 = (int) ((sw0 >> 8) & 63u);
        mn1 = (int) ((sw1 >> 8) & 63u);
    } else if (j64 == 1) {
        sc0 = (int) ((sw0 >> 16) & 63u);
        mn0 = (int) ((sw1 >> 16) & 63u);
        sc1 = (int) ((sw0 >> 24) & 63u);
        mn1 = (int) ((sw1 >> 24) & 63u);
    } else if (j64 == 2) {
        sc0 = (int) ((sw2 & 15u) | ((sw0 >> 2) & 0x30u));
        mn0 = (int) (((sw2 >> 4) & 15u) | ((sw1 >> 2) & 0x30u));
        sc1 = (int) (((sw2 >> 8) & 15u) | ((sw0 >> 10) & 0x30u));
        mn1 = (int) (((sw2 >> 12) & 15u) | ((sw1 >> 10) & 0x30u));
    } else {
        sc0 = (int) (((sw2 >> 16) & 15u) | ((sw0 >> 18) & 0x30u));
        mn0 = (int) (((sw2 >> 20) & 15u) | ((sw1 >> 18) & 0x30u));
        sc1 = (int) (((sw2 >> 24) & 15u) | ((sw0 >> 26) & 0x30u));
        mn1 = (int) (((sw2 >> 28) & 15u) | ((sw1 >> 26) & 0x30u));
    }
}

template <uint32_t TYPE>
inline void prep_sg16_load_luts(const q4_item & it, unsigned char * lds, uint32_t *& sm_iq1, uint64_t *& sm_iq2,
                                uint32_t *& sm_iq3, uint32_t *& sm_sgn) {
    const int tid = it.tid();
    sm_iq1        = nullptr;
    sm_iq2        = nullptr;
    sm_iq3        = nullptr;
    sm_sgn        = nullptr;
    if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M) {
        sm_iq1 = q4_lds_take<uint32_t>(lds, 2048u);
        for (int i = tid; i < 2048; i += Q4_TC_NT) {
            sm_iq1[i] = mq::packed.ternaryPairs[i];
        }
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        sm_iq2      = q4_lds_take<uint64_t>(lds, 256u);
        sm_sgn      = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid] = mq::grids.twoRows256[tid];
        if (tid < 128) {
            sm_sgn[tid] = mq::signs.evenMask[tid];
        }
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        sm_iq2            = q4_lds_take<uint64_t>(lds, 512u);
        sm_sgn            = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid]       = mq::grids.twoRows512[tid];
        sm_iq2[tid + 256] = mq::grids.twoRows512[tid + 256];
        if (tid < 128) {
            sm_sgn[tid] = mq::signs.evenMask[tid];
        }
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        sm_iq2 = q4_lds_take<uint64_t>(lds, 1024u);
        for (int i = tid; i < 1024; i += Q4_TC_NT) {
            sm_iq2[i] = mq::grids.twoRows1024[i];
        }
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        sm_iq3      = q4_lds_take<uint32_t>(lds, 256u);
        sm_sgn      = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq3[tid] = mq::grids.threeRows256[tid];
        if (tid < 128) {
            sm_sgn[tid] = mq::signs.evenMask[tid];
        }
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        sm_iq3            = q4_lds_take<uint32_t>(lds, 512u);
        sm_iq3[tid]       = mq::grids.threeRows512[tid];
        sm_iq3[tid + 256] = mq::grids.threeRows512[tid + 256];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ4_NL || TYPE == q4::T_IQ4_XS) {
        sm_sgn = q4_lds_take<uint32_t>(lds, 16u);
        if (tid < 16) {
            reinterpret_cast<float *>(sm_sgn)[tid] = (float) mq::grids.curveLevels[tid];
        }
        q4_sync(it);
    }
}

template <uint32_t TYPE>
inline void prep_sg16_row_decode(const sycl::sub_group & sg, int l16, const uint8_t * row, int n_in, int ldk,
                                 uint16_t * dst, float * inv_wr_slot, const uint32_t * sm_iq1,
                                 const uint64_t * sm_iq2, const uint32_t * sm_iq3, const uint32_t * sm_sgn) {
    (void) sm_iq1;
    (void) sm_iq2;
    (void) sm_iq3;
    (void) sm_sgn;
    float ws = 1.0f;
    if constexpr (TYPE == q4::T_NVFP4) {
        if (l16 == 0) {
            *inv_wr_slot = 1.0f;
        }
    } else {
        float amax = 0.0f;
        if constexpr (TYPE == q4::T_IQ1_S) {
            const int nb = n_in >> 8;
            float     dm = 0.0f;
            for (int sb = l16; sb < nb; sb += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) sb * 50u))));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 17.0f;
        } else if constexpr (TYPE == q4::T_IQ1_M) {
            const int nb = n_in >> 8;
            float     dm = 0.0f;
            for (int sb = l16; sb < nb; sb += 16) {
                const uint8_t * bp = row + (uint64_t) sb * 56u;
                const uint32_t  s0 = q4d_le16(bp + 48);
                const uint32_t  s1 = q4d_le16(bp + 50);
                const uint32_t  s2 = q4d_le16(bp + 52);
                const uint32_t  s3 = q4d_le16(bp + 54);
                const float     d  = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
                dm                 = q4_max(dm, q4_fabsf(d));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 17.0f;
        } else if constexpr (TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ2_XS || TYPE == q4::T_IQ2_S ||
                             TYPE == q4::T_IQ3_XXS || TYPE == q4::T_IQ3_S) {
            constexpr uint64_t BYTES = q4d<TYPE>::BYTES;
            constexpr float    MULT  = (TYPE == q4::T_IQ3_XXS) ? 481.0f : (TYPE == q4::T_IQ3_S) ? 465.0f : 167.0f;
            const int          nb    = n_in >> 8;
            float              dm    = 0.0f;
            for (int sb = l16; sb < nb; sb += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) sb * BYTES))));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * MULT;
        } else if constexpr (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K) {
            constexpr uint64_t BYTES = q4d<TYPE>::BYTES;
            constexpr float    MULT  = (TYPE == q4::T_Q4_K) ? 945.0f : 1953.0f;
            const int          nb    = n_in >> 8;
            float              dm    = 0.0f;
            float              mm    = 0.0f;
            for (int sb = l16; sb < nb; sb += 16) {
                const uint8_t * bp = row + (uint64_t) sb * BYTES;
                dm                 = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(bp))));
                mm                 = q4_max(mm, q4_fabsf(q4d_f16(q4d_le16(bp + 2))));
            }
            const float dm_g = sycl::reduce_over_group(sg, dm, sycl::maximum<float>());
            const float mm_g = sycl::reduce_over_group(sg, mm, sycl::maximum<float>());
            amax             = dm_g * MULT + mm_g * 63.0f;
        } else if constexpr (TYPE == q4::T_Q6_K) {
            const int nb = n_in >> 8;
            float     dm = 0.0f;
            for (int sb = l16; sb < nb; sb += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) sb * 210u + 208u))));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 4096.0f;
        } else if constexpr (TYPE == q4::T_Q8_0) {
            const int nb = n_in >> 5;
            float     dm = 0.0f;
            for (int bi = l16; bi < nb; bi += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) bi * 34u))));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 128.0f;
        } else if constexpr (TYPE == q4::T_Q4_0) {
            const int nb = n_in >> 5;
            float     dm = 0.0f;
            for (int bi = l16; bi < nb; bi += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) bi * 18u))));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 8.0f;
        } else if constexpr (TYPE == q4::T_MXFP4) {
            const int nb = n_in >> 5;
            float     dm = 0.0f;
            for (int bi = l16; bi < nb; bi += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_e8m0_half(row[(uint64_t) bi * 17u])));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 12.0f;
        } else if constexpr (TYPE == q4::T_IQ4_NL) {
            const int nb = n_in >> 5;
            float     dm = 0.0f;
            for (int bi = l16; bi < nb; bi += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) bi * 18u))));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 127.0f;
        } else if constexpr (TYPE == q4::T_IQ4_XS) {
            const int nb = n_in >> 8;
            float     dm = 0.0f;
            for (int sb = l16; sb < nb; sb += 16) {
                dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) sb * 136u))));
            }
            amax = sycl::reduce_over_group(sg, dm, sycl::maximum<float>()) * 4064.0f;
        }
        const int ex = q4k_f16_expo(amax);
        ws           = q4k_pow2(-ex);
        if (l16 == 0) {
            *inv_wr_slot = q4k_pow2(ex);
        }
    }

    uint32_t * d32_base = reinterpret_cast<uint32_t *>(dst);
    if constexpr (TYPE == q4::T_IQ1_S) {
        const int nb = n_in >> 8;
        const int ib = l16 >> 1;
        const int l0 = (l16 & 1) * 2;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b     = row + (uint64_t) sb * 50u;
            const uint32_t  dh    = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d     = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const uint32_t  h     = q4d_le16(b + 34 + 2 * ib);
            const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * ws;
            const float     delta = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
            const uint32_t  lut[3] = {
                (uint32_t) prep_f32_to_f16(dl * (-1.0f + delta)),
                (uint32_t) prep_f32_to_f16(dl * delta),
                (uint32_t) prep_f32_to_f16(dl * (1.0f + delta)),
            };
            uint32_t * d32 = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int ll = 0; ll < 2; ++ll) {
                const int      l    = l0 + ll;
                const uint32_t idx  = (uint32_t) b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);
                const uint32_t grid = sm_iq1[idx];
                d32[4 * ll + 0]     = lut[grid & 3u] | (lut[(grid >> 8) & 3u] << 16);
                d32[4 * ll + 1]     = lut[(grid >> 16) & 3u] | (lut[(grid >> 24) & 3u] << 16);
                d32[4 * ll + 2]     = lut[(grid >> 4) & 3u] | (lut[(grid >> 12) & 3u] << 16);
                d32[4 * ll + 3]     = lut[(grid >> 20) & 3u] | (lut[(grid >> 28) & 3u] << 16);
            }
        }
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const int nb = n_in >> 8;
        const int ib = l16 >> 1;
        const int l0 = (l16 & 1) * 2;
        const int rr = l0 >> 1;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b = row + (uint64_t) sb * 56u;
            uint32_t        dh = 0u;
            if (l16 == 0) {
                const uint32_t s0 = q4d_le16(b + 48);
                const uint32_t s1 = q4d_le16(b + 50);
                const uint32_t s2 = q4d_le16(b + 52);
                const uint32_t s3 = q4d_le16(b + 54);
                dh                = (s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u);
            }
            const float    d      = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const uint32_t sw     = q4d_le16(b + 48 + 2 * (ib >> 1));
            const int      sh     = 6 * (ib & 1) + 3 * rr;
            const float    dl     = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u) * ws;
            const uint32_t hq     = b[32 + 2 * ib + rr];
            uint32_t *     d32    = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int ll = 0; ll < 2; ++ll) {
                const int      l     = l0 + ll;
                const uint32_t idx   = (uint32_t) b[4 * ib + l] | (((ll != 0) ? hq << 4 : hq << 8) & 0x700u);
                const float    delta = (hq & ((ll != 0) ? 0x80u : 0x08u)) != 0u ? -mq::ternaryShift : mq::ternaryShift;
                const uint32_t lut[3] = {
                    (uint32_t) prep_f32_to_f16(dl * (-1.0f + delta)),
                    (uint32_t) prep_f32_to_f16(dl * delta),
                    (uint32_t) prep_f32_to_f16(dl * (1.0f + delta)),
                };
                const uint32_t grid = sm_iq1[idx];
                d32[4 * ll + 0]     = lut[grid & 3u] | (lut[(grid >> 8) & 3u] << 16);
                d32[4 * ll + 1]     = lut[(grid >> 16) & 3u] | (lut[(grid >> 24) & 3u] << 16);
                d32[4 * ll + 2]     = lut[(grid >> 4) & 3u] | (lut[(grid >> 12) & 3u] << 16);
                d32[4 * ll + 3]     = lut[(grid >> 20) & 3u] | (lut[(grid >> 28) & 3u] << 16);
            }
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const int nb = n_in >> 8;
        const int ib = l16 >> 1;
        const int l0 = (l16 & 1) * 2;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b   = row + (uint64_t) sb * 66u;
            const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d   = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const uint8_t * g   = b + 2 + 8 * ib;
            const uint32_t  aux = q4d_le32(g + 4);
            const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f * ws;
            uint32_t *      d32 = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int ll = 0; ll < 2; ++ll) {
                const int      l     = l0 + ll;
                const uint64_t grid  = sm_iq2[g[l]];
                const uint32_t signs = sm_sgn[(aux >> (7 * l)) & 127u];
                uint32_t       pv[4];
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const uint32_t h0 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 0)) ^ (((signs >> (2 * j + 0)) & 1u) << 15);
                    const uint32_t h1 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 1)) ^ (((signs >> (2 * j + 1)) & 1u) << 15);
                    pv[j]             = h0 | (h1 << 16);
                }
                *reinterpret_cast<sycl::uint4 *>(d32 + 4 * ll) = sycl::uint4(pv[0], pv[1], pv[2], pv[3]);
            }
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const int nb = n_in >> 8;
        const int ib = l16 >> 1;
        const int l0 = (l16 & 1) * 2;
        const int rr = l0 >> 1;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b   = row + (uint64_t) sb * 74u;
            const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d   = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const uint32_t  sc  = ((uint32_t) b[66 + ib] >> (4 * rr)) & 15u;
            const float     db  = d * (0.5f + (float) sc) * 0.25f * ws;
            uint32_t *      d32 = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int ll = 0; ll < 2; ++ll) {
                const int      l     = l0 + ll;
                const uint32_t q     = q4d_le16(b + 2 + 2 * (4 * ib + l));
                const uint64_t grid  = sm_iq2[q & 511u];
                const uint32_t signs = sm_sgn[q >> 9];
                uint32_t       pv[4];
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const uint32_t h0 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 0)) ^ (((signs >> (2 * j + 0)) & 1u) << 15);
                    const uint32_t h1 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 1)) ^ (((signs >> (2 * j + 1)) & 1u) << 15);
                    pv[j]             = h0 | (h1 << 16);
                }
                *reinterpret_cast<sycl::uint4 *>(d32 + 4 * ll) = sycl::uint4(pv[0], pv[1], pv[2], pv[3]);
            }
        }
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const int nb = n_in >> 8;
        const int ib = l16 >> 1;
        const int l0 = (l16 & 1) * 2;
        const int rr = l0 >> 1;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b   = row + (uint64_t) sb * 82u;
            const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d   = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const uint32_t  qh  = b[66 + ib];
            const uint32_t  sc  = ((uint32_t) b[74 + ib] >> (4 * rr)) & 15u;
            const float     db  = d * (0.5f + (float) sc) * 0.25f * ws;
            uint32_t *      d32 = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int ll = 0; ll < 2; ++ll) {
                const int      l    = l0 + ll;
                const uint32_t idx  = (uint32_t) b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t grid = sm_iq2[idx];
                const uint32_t sgn  = b[34 + 4 * ib + l];
                uint32_t       pv[4];
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const uint32_t h0 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 0)) ^ (((sgn >> (2 * j + 0)) & 1u) << 15);
                    const uint32_t h1 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 1)) ^ (((sgn >> (2 * j + 1)) & 1u) << 15);
                    pv[j]             = h0 | (h1 << 16);
                }
                *reinterpret_cast<sycl::uint4 *>(d32 + 4 * ll) = sycl::uint4(pv[0], pv[1], pv[2], pv[3]);
            }
        }
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const int nb = n_in >> 8;
        const int ib = l16 >> 1;
        const int l0 = (l16 & 1) * 2;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b   = row + (uint64_t) sb * 98u;
            const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d   = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const uint32_t  aux = q4d_le32(b + 66 + 4 * ib);
            const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.5f * ws;
            uint32_t *      d32 = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int ll = 0; ll < 2; ++ll) {
                const int      l     = l0 + ll;
                const uint32_t signs = sm_sgn[(aux >> (7 * l)) & 127u];
                const uint32_t g0    = sm_iq3[b[2 + 8 * ib + 2 * l + 0]];
                const uint32_t g1    = sm_iq3[b[2 + 8 * ib + 2 * l + 1]];
                const uint32_t h0    = prep_f32_to_f16(db * q4d_byte(g0, 0) * q4d_sign(signs, 0));
                const uint32_t h1    = prep_f32_to_f16(db * q4d_byte(g0, 1) * q4d_sign(signs, 1));
                const uint32_t h2    = prep_f32_to_f16(db * q4d_byte(g0, 2) * q4d_sign(signs, 2));
                const uint32_t h3    = prep_f32_to_f16(db * q4d_byte(g0, 3) * q4d_sign(signs, 3));
                const uint32_t h4    = prep_f32_to_f16(db * q4d_byte(g1, 0) * q4d_sign(signs, 4));
                const uint32_t h5    = prep_f32_to_f16(db * q4d_byte(g1, 1) * q4d_sign(signs, 5));
                const uint32_t h6    = prep_f32_to_f16(db * q4d_byte(g1, 2) * q4d_sign(signs, 6));
                const uint32_t h7    = prep_f32_to_f16(db * q4d_byte(g1, 3) * q4d_sign(signs, 7));
                d32[4 * ll + 0]      = h0 | (h1 << 16);
                d32[4 * ll + 1]      = h2 | (h3 << 16);
                d32[4 * ll + 2]      = h4 | (h5 << 16);
                d32[4 * ll + 3]      = h6 | (h7 << 16);
            }
        }
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const int nb = n_in >> 8;
        const int ib = l16 >> 1;
        const int pp = ib >> 1;
        const int tt = ib & 1;
        const int l0 = (l16 & 1) * 2;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b   = row + (uint64_t) sb * 110u;
            const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d   = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const uint32_t  sc  = ((uint32_t) b[106 + pp] >> (4 * tt)) & 15u;
            const float     db  = d * (float) (int) (1u + 2u * sc) * ws;
            const uint32_t  hb  = b[66 + ib];
            uint32_t *      d32 = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int ll = 0; ll < 2; ++ll) {
                const int      l   = l0 + ll;
                const uint32_t sgn = b[74 + 4 * ib + l];
                const uint32_t i0  = (uint32_t) b[2 + 8 * ib + 2 * l + 0] | (((hb >> (2 * l + 0)) & 1u) << 8);
                const uint32_t i1  = (uint32_t) b[2 + 8 * ib + 2 * l + 1] | (((hb >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0  = sm_iq3[i0];
                const uint32_t g1  = sm_iq3[i1];
                const uint32_t p0  = ((uint32_t) prep_f32_to_f16(db * q4d_byte(g0, 0)) ^ (((sgn >> 0) & 1u) << 15)) |
                                     (((uint32_t) prep_f32_to_f16(db * q4d_byte(g0, 1)) ^ (((sgn >> 1) & 1u) << 15)) << 16);
                const uint32_t p1  = ((uint32_t) prep_f32_to_f16(db * q4d_byte(g0, 2)) ^ (((sgn >> 2) & 1u) << 15)) |
                                     (((uint32_t) prep_f32_to_f16(db * q4d_byte(g0, 3)) ^ (((sgn >> 3) & 1u) << 15)) << 16);
                const uint32_t p2  = ((uint32_t) prep_f32_to_f16(db * q4d_byte(g1, 0)) ^ (((sgn >> 4) & 1u) << 15)) |
                                     (((uint32_t) prep_f32_to_f16(db * q4d_byte(g1, 1)) ^ (((sgn >> 5) & 1u) << 15)) << 16);
                const uint32_t p3  = ((uint32_t) prep_f32_to_f16(db * q4d_byte(g1, 2)) ^ (((sgn >> 6) & 1u) << 15)) |
                                     (((uint32_t) prep_f32_to_f16(db * q4d_byte(g1, 3)) ^ (((sgn >> 7) & 1u) << 15)) << 16);
                *reinterpret_cast<sycl::uint4 *>(d32 + 4 * ll) = sycl::uint4(p0, p1, p2, p3);
            }
        }
    } else if constexpr (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K) {
        const int  nb  = n_in >> 8;
        const int  j64 = l16 >> 2;
        const int  o   = (l16 & 3) * 8;
        const bool a4  = ((uintptr_t) row & 3u) == 0u;
        constexpr uint64_t BYTES = q4d<TYPE>::BYTES;
        constexpr int      QSOFF = (TYPE == q4::T_Q5_K) ? 48 : 16;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b   = row + (uint64_t) sb * BYTES;
            const uint32_t  hdr = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
            const uint32_t  dm  = sycl::select_from_group(sg, hdr, 0);
            const uint32_t  sw0 = sycl::select_from_group(sg, hdr, 1);
            const uint32_t  sw1 = sycl::select_from_group(sg, hdr, 2);
            const uint32_t  sw2 = sycl::select_from_group(sg, hdr, 3);
            const float     d   = q4d_f16((uint16_t) (dm & 0xffffu)) * ws;
            const float     dmn = q4d_f16((uint16_t) (dm >> 16)) * ws;
            int             sc0, mn0, sc1, mn1;
            prep_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
            const float    dl0 = d * (float) sc0;
            const float    ml0 = -(dmn * (float) mn0);
            const float    dl1 = d * (float) sc1;
            const float    ml1 = -(dmn * (float) mn1);
            const uint32_t q4a = q4d_le32(b + QSOFF + 8 * l16);
            const uint32_t q4b = q4d_le32(b + QSOFF + 4 + 8 * l16);
            uint32_t *     dlo = d32_base + sb * 128 + 32 * j64 + (o >> 1);
            uint32_t *     dhi = dlo + 16;
            if constexpr (TYPE == q4::T_Q5_K) {
                const uint32_t h4a = q4d_le32(b + 16 + o);
                const uint32_t h4b = q4d_le32(b + 20 + o);
                const int      b0  = 2 * j64;
                const int      b1  = b0 + 1;
                auto           v5  = [](uint32_t q4, uint32_t h4, int qsh, int hsh, int bi) -> float {
                    return (float) (((q4 >> qsh) & 15u) | ((((h4 >> hsh) >> bi) & 1u) << 4));
                };
                dlo[0] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4a, h4a, 0, 0, b0), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4a, h4a, 8, 8, b0), ml0)) << 16);
                dlo[1] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4a, h4a, 16, 16, b0), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4a, h4a, 24, 24, b0), ml0)) << 16);
                dlo[2] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4b, h4b, 0, 0, b0), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4b, h4b, 8, 8, b0), ml0)) << 16);
                dlo[3] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4b, h4b, 16, 16, b0), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, v5(q4b, h4b, 24, 24, b0), ml0)) << 16);
                dhi[0] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4a, h4a, 4, 0, b1), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4a, h4a, 12, 8, b1), ml1)) << 16);
                dhi[1] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4a, h4a, 20, 16, b1), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4a, h4a, 28, 24, b1), ml1)) << 16);
                dhi[2] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4b, h4b, 4, 0, b1), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4b, h4b, 12, 8, b1), ml1)) << 16);
                dhi[3] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4b, h4b, 20, 16, b1), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, v5(q4b, h4b, 28, 24, b1), ml1)) << 16);
            } else {
                dlo[0] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) (q4a & 15u), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) ((q4a >> 8) & 15u), ml0)) << 16);
                dlo[1] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) ((q4a >> 16) & 15u), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) ((q4a >> 24) & 15u), ml0)) << 16);
                dlo[2] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) (q4b & 15u), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) ((q4b >> 8) & 15u), ml0)) << 16);
                dlo[3] = (uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) ((q4b >> 16) & 15u), ml0)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl0, (float) ((q4b >> 24) & 15u), ml0)) << 16);
                dhi[0] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4a >> 4) & 15u), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4a >> 12) & 15u), ml1)) << 16);
                dhi[1] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4a >> 20) & 15u), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4a >> 28) & 15u), ml1)) << 16);
                dhi[2] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4b >> 4) & 15u), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4b >> 12) & 15u), ml1)) << 16);
                dhi[3] = (uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4b >> 20) & 15u), ml1)) |
                         ((uint32_t) prep_f32_to_f16(q4_fma(dl1, (float) ((q4b >> 28) & 15u), ml1)) << 16);
            }
        }
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const int nb     = n_in >> 8;
        const int h      = l16 >> 3;
        const int qq     = (l16 >> 1) & 3;
        const int l_base = (l16 & 1) * 16;
        const int ql_off = 64 * h + ((qq & 1) << 5) + l_base;
        const int qh_off = 128 + 32 * h + l_base;
        const int lo_sh  = (qq >> 1) << 2;
        const int hi_sh  = 2 * qq;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b   = row + (uint64_t) sb * 210u;
            const uint32_t  dh  = (l16 == 0) ? q4d_le16(b + 208) : 0u;
            const float     d   = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0));
            const float     ds  = d * (float) (int) (int8_t) b[192 + l16] * ws;
            const uint8_t * qlp = b + ql_off;
            const uint8_t * qhp = b + qh_off;
            uint32_t *      d32 = d32_base + sb * 128 + l16 * 8;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t ql4 = q4d_le32(qlp + 4 * k);
                const uint32_t qh4 = q4d_le32(qhp + 4 * k);
                const float    w0  = (float) ((int) (((ql4 >> lo_sh) & 15u) | (((qh4 >> hi_sh) & 3u) << 4)) - 32);
                const float    w1  = (float) ((int) (((ql4 >> (8 + lo_sh)) & 15u) | (((qh4 >> (8 + hi_sh)) & 3u) << 4)) - 32);
                const float    w2  = (float) ((int) (((ql4 >> (16 + lo_sh)) & 15u) | (((qh4 >> (16 + hi_sh)) & 3u) << 4)) - 32);
                const float    w3  = (float) ((int) (((ql4 >> (24 + lo_sh)) & 15u) | (((qh4 >> (24 + hi_sh)) & 3u) << 4)) - 32);
                d32[2 * k + 0]     = (uint32_t) prep_f32_to_f16(ds * w0) | ((uint32_t) prep_f32_to_f16(ds * w1) << 16);
                d32[2 * k + 1]     = (uint32_t) prep_f32_to_f16(ds * w2) | ((uint32_t) prep_f32_to_f16(ds * w3) << 16);
            }
        }
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const int nb = n_in >> 5;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t * b  = row + (uint64_t) bi * 34u;
            const uint32_t  dh = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d  = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0)) * ws;
            const uint32_t  q2 = q4d_le16(b + 2 + 2 * l16);
            const float     w0 = (float) (int) (int8_t) (q2 & 0xffu);
            const float     w1 = (float) (int) (int8_t) (q2 >> 8);
            d32_base[bi * 16 + l16] =
                (uint32_t) prep_f32_to_f16(d * w0) | ((uint32_t) prep_f32_to_f16(d * w1) << 16);
        }
    } else if constexpr (TYPE == q4::T_Q4_0) {
        const int nb = n_in >> 5;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t * b  = row + (uint64_t) bi * 18u;
            const uint32_t  dh = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d  = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0)) * ws;
            const uint32_t  qb = b[2 + l16];
            dst[bi * 32 + l16]      = prep_f32_to_f16(d * (float) ((int) (qb & 15u) - 8));
            dst[bi * 32 + 16 + l16] = prep_f32_to_f16(d * (float) ((int) (qb >> 4) - 8));
        }
    } else if constexpr (TYPE == q4::T_MXFP4) {
        const int nb = n_in >> 5;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t * b  = row + (uint64_t) bi * 17u;
            const uint32_t  e0 = (l16 == 0) ? (uint32_t) b[0] : 0u;
            const float     d  = q4d_e8m0_half(sycl::select_from_group(sg, e0, 0)) * ws;
            const uint32_t  qb = b[1 + l16];
            dst[bi * 32 + l16]      = prep_f32_to_f16(d * (float) mq::fp4.twiceE2M1[qb & 15u]);
            dst[bi * 32 + 16 + l16] = prep_f32_to_f16(d * (float) mq::fp4.twiceE2M1[qb >> 4]);
        }
    } else if constexpr (TYPE == q4::T_IQ4_NL) {
        const float * cl = reinterpret_cast<const float *>(sm_sgn);
        const int     nb = n_in >> 5;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t * b  = row + (uint64_t) bi * 18u;
            const uint32_t  dh = (l16 == 0) ? q4d_le16(b) : 0u;
            const float     d  = q4d_f16((uint16_t) sycl::select_from_group(sg, dh, 0)) * ws;
            const uint32_t  qb = b[2 + l16];
            dst[bi * 32 + l16]      = prep_f32_to_f16(d * cl[qb & 15u]);
            dst[bi * 32 + 16 + l16] = prep_f32_to_f16(d * cl[qb >> 4]);
        }
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        const float * cl = reinterpret_cast<const float *>(sm_sgn);
        const int     nb = n_in >> 8;
        const int     ib = l16 >> 1;
        const int     hf = l16 & 1;
        const int     sh = hf * 4;
        for (int sb = 0; sb < nb; ++sb) {
            const uint8_t * b     = row + (uint64_t) sb * 136u;
            const uint32_t  hdr   = (l16 == 0) ? q4d_le32(b) : ((l16 == 1) ? q4d_le32(b + 4) : 0u);
            const uint32_t  d_shi = sycl::select_from_group(sg, hdr, 0);
            const uint32_t  scl   = sycl::select_from_group(sg, hdr, 1);
            const float     d     = q4d_f16((uint16_t) (d_shi & 0xffffu)) * ws;
            const uint32_t  shi   = d_shi >> 16;
            const uint32_t  ls    = ((scl >> (4 * ib)) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
            const float     dl    = d * (float) ((int) ls - 32);
            const uint8_t * qs    = b + 8 + 16 * ib;
            uint32_t *      d32   = d32_base + sb * 128 + ib * 16 + hf * 8;
            Q4_UNROLL
            for (int k = 0; k < 2; ++k) {
                const uint32_t q4a = q4d_le32(qs + 8 * k);
                const uint32_t q4b = q4d_le32(qs + 8 * k + 4);
                const uint32_t p0  = (uint32_t) prep_f32_to_f16(dl * cl[(q4a >> sh) & 15u]) |
                                     ((uint32_t) prep_f32_to_f16(dl * cl[(q4a >> (8 + sh)) & 15u]) << 16);
                const uint32_t p1  = (uint32_t) prep_f32_to_f16(dl * cl[(q4a >> (16 + sh)) & 15u]) |
                                     ((uint32_t) prep_f32_to_f16(dl * cl[(q4a >> (24 + sh)) & 15u]) << 16);
                const uint32_t p2  = (uint32_t) prep_f32_to_f16(dl * cl[(q4b >> sh) & 15u]) |
                                     ((uint32_t) prep_f32_to_f16(dl * cl[(q4b >> (8 + sh)) & 15u]) << 16);
                const uint32_t p3  = (uint32_t) prep_f32_to_f16(dl * cl[(q4b >> (16 + sh)) & 15u]) |
                                     ((uint32_t) prep_f32_to_f16(dl * cl[(q4b >> (24 + sh)) & 15u]) << 16);
                *reinterpret_cast<sycl::uint4 *>(d32 + 4 * k) = sycl::uint4(p0, p1, p2, p3);
            }
        }
    } else if constexpr (TYPE == q4::T_NVFP4) {
        const int nb = n_in >> 6;
        const int s  = l16 >> 2;
        const int qi = (l16 & 3) * 2;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t * b   = row + (uint64_t) bi * 36u;
            const float     d   = q4d_ue4m3_half(b[s]);
            const uint32_t  q01 = q4d_le16(b + 4 + 8 * s + qi);
            const uint32_t  q0  = q01 & 0xffu;
            const uint32_t  q1  = q01 >> 8;
            const int       o32 = bi * 32 + s * 8 + (qi >> 1);
            d32_base[o32]     = (uint32_t) prep_f32_to_f16(d * (float) mq::fp4.twiceE2M1[q0 & 15u]) |
                                ((uint32_t) prep_f32_to_f16(d * (float) mq::fp4.twiceE2M1[q1 & 15u]) << 16);
            d32_base[o32 + 4] = (uint32_t) prep_f32_to_f16(d * (float) mq::fp4.twiceE2M1[q0 >> 4]) |
                                ((uint32_t) prep_f32_to_f16(d * (float) mq::fp4.twiceE2M1[q1 >> 4]) << 16);
        }
    }

    if (ldk > n_in) {
        const int ldk2 = ldk >> 1;
        for (int k = (n_in >> 1) + l16; k < ldk2; k += 16) {
            d32_base[k] = 0u;
        }
    }
}

template <uint32_t TYPE>
inline void prep_w_to_f16_sg16_body(const q4_item & it, unsigned char * lds, const q4a_tc_w & a, int32_t nr_pad) {
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    uint32_t * sm_iq1;
    uint64_t * sm_iq2;
    uint32_t * sm_iq3;
    uint32_t * sm_sgn;
    prep_sg16_load_luts<TYPE>(it, lds, sm_iq1, sm_iq2, sm_iq3, sm_sgn);

    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       base = q4d_expert(a.w, 0);
    const int             ldk2 = a.ldk >> 1;
    for (int dr = 0; dr < 4; ++dr) {
        const int rl = it.bx() * 64 + dr * 16 + sgi;
        if (rl >= nr_pad) {
            break;
        }
        uint16_t * dst = a.w16 + (int64_t) rl * a.ldk;
        if (rl >= a.n_rows || base == nullptr) {
            uint32_t * d32 = reinterpret_cast<uint32_t *>(dst);
            for (int k = l16; k < ldk2; k += 16) {
                d32[k] = 0u;
            }
            if (l16 == 0) {
                a.inv_wr[rl] = 0.0f;
            }
            continue;
        }
        const uint8_t * row = base + (uint64_t) (a.row_off + rl) * a.w.row_bytes;
        prep_sg16_row_decode<TYPE>(sg, l16, row, a.w.n_in, a.ldk, dst, a.inv_wr + rl, sm_iq1, sm_iq2, sm_iq3, sm_sgn);
    }
}

template <uint32_t TYPE>
inline void prep_pf_w_slab_sg16_body(const q4_item & it, unsigned char * lds, const q4s_xmx::pf_wslab_args & a) {
    const int n_exp_s = a.slab_un[a.slab_idx];
    if (n_exp_s <= 0) {
        return;
    }
    const int u0         = a.slab_u0[a.slab_idx];
    const int total_rows = n_exp_s * a.nr_pad;
    const int row0       = it.bx() * 64;
    if (row0 >= total_rows) {
        return;
    }
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    uint32_t * sm_iq1;
    uint64_t * sm_iq2;
    uint32_t * sm_iq3;
    uint32_t * sm_sgn;
    prep_sg16_load_luts<TYPE>(it, lds, sm_iq1, sm_iq2, sm_iq3, sm_sgn);

    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             ldk2 = a.ldk >> 1;
    for (int dr = 0; dr < 4; ++dr) {
        const int row_loc = row0 + dr * 16 + sgi;
        if (row_loc >= total_rows) {
            break;
        }
        const int  e_loc = row_loc / a.nr_pad;
        const int  r     = row_loc - e_loc * a.nr_pad;
        const int  e     = a.uniq_exp[u0 + e_loc];
        uint16_t * dst   = a.w16 + (int64_t) row_loc * a.ldk;
        const uint8_t * base = (r < a.w.n_out) ? q4d_expert(a.w, e) : nullptr;
        if (base == nullptr) {
            uint32_t * d32 = reinterpret_cast<uint32_t *>(dst);
            for (int k = l16; k < ldk2; k += 16) {
                d32[k] = 0u;
            }
            if (l16 == 0) {
                a.inv_wr[row_loc] = 0.0f;
            }
            continue;
        }
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        prep_sg16_row_decode<TYPE>(sg, l16, row, a.w.n_in, a.ldk, dst, a.inv_wr + row_loc, sm_iq1, sm_iq2, sm_iq3,
                                   sm_sgn);
    }
}

template <uint32_t TYPE>
inline void prep_pf_w_slab_gen_body(const q4_item & it, unsigned char * lds, const q4s_xmx::pf_wslab_args & a) {
    const int n_exp_s = a.slab_un[a.slab_idx];
    const int rl      = it.bx();
    const int e_loc   = it.by();
    if (e_loc >= n_exp_s || rl >= a.nr_pad) {
        return;
    }
    const int     e         = a.uniq_exp[a.slab_u0[a.slab_idx] + e_loc];
    const int64_t row_off_e = (int64_t) e_loc * a.nr_pad;
    if (rl >= a.w.n_out) {
        const int  tid = it.tid();
        uint16_t * dst = a.w16 + (row_off_e + rl) * a.ldk;
        if ((((uintptr_t) dst & 3u) == 0u) && (a.ldk & 1) == 0) {
            const int  ldk2 = a.ldk >> 1;
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
            }
        } else {
            for (int k = tid; k < a.ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
            }
        }
        if (tid == 0) {
            a.inv_wr[row_off_e + rl] = 0.0f;
        }
        return;
    }
    const uint8_t * base = (e >= 0 && a.max_experts > 0 && e < a.max_experts) ? q4d_expert(a.w, e) : nullptr;
    if (base == nullptr) {
        const int  tid = it.tid();
        uint16_t * dst = a.w16 + (row_off_e + rl) * a.ldk;
        if ((((uintptr_t) dst & 3u) == 0u) && (a.ldk & 1) == 0) {
            const int  ldk2 = a.ldk >> 1;
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
            }
        } else {
            for (int k = tid; k < a.ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
            }
        }
        if (tid == 0) {
            a.inv_wr[row_off_e + rl] = 0.0f;
        }
        return;
    }
    q4a_tc_w wa{};
    wa.w               = a.w;
    wa.w.data          = base;
    wa.w.experts       = nullptr;
    wa.w.expert_stride = 0;
    wa.row_off         = 0;
    wa.n_rows          = a.w.n_out;
    wa.ldk             = a.ldk;
    wa.w16             = a.w16 + row_off_e * a.ldk;
    wa.w16_lo          = nullptr;
    wa.inv_wr          = a.inv_wr + row_off_e;
    q4k_tc_w_to_f16<Q4_TC_NT, TYPE, false>(it, lds, wa);
}

inline void prep_head_x_to_f16_body(const q4_item & it, unsigned char * lds, const q4s_xmx::head_x_args & a) {
    const int  t   = it.bx();
    const int  h   = it.by();
    const int  tid = it.tid();
    if (h >= a.H || t >= a.t_pad) {
        return;
    }
    const int     n   = a.n_in;
    const int     ldk = a.ldk;
    const int64_t row = (int64_t) h * a.t_pad + t;
    uint16_t *    dst = a.x16 + row * ldk;
    if (t >= a.T) {
        if ((((uintptr_t) dst & 3u) == 0u) && (ldk & 1) == 0) {
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            const int  ldk2 = ldk >> 1;
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
            }
        } else {
            for (int k = tid; k < ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
            }
        }
        if (tid == 0) {
            a.inv_cs[row] = 0.0f;
        }
        return;
    }
    const float * src = a.x + ((int64_t) t * a.H + h) * a.ldx_h;
    float *       sm  = q4_lds_take<float>(lds, 16);
    float         m   = 0.0f;
    for (int k = tid; k < n; k += Q4_TC_NT) {
        m = q4_max(m, q4_fabsf(src[k]));
    }
    const float amax = q4k_tc_block_max(it, sm, m);
    const int   expo = q4k_f16_expo(amax);
    const float sc   = q4k_pow2(-expo);
    if (tid == 0) {
        a.inv_cs[row] = q4k_pow2(expo);
    }
    for (int k = tid; k < n; k += Q4_TC_NT) {
        dst[k] = prep_f32_to_f16(expo != 0 ? src[k] * sc : src[k]);
    }
    for (int k = n + tid; k < ldk; k += Q4_TC_NT) {
        dst[k] = 0;
    }
}

template <uint32_t TYPE>
inline void prep_head_w_to_f16_body(const q4_item & it, unsigned char * lds, const q4s_xmx::head_w_args & a) {
    const int rl = it.bx();
    const int h  = it.by();
    if (h >= a.H || rl >= a.nr_pad) {
        return;
    }
    const int64_t row_off_h = (int64_t) h * a.nr_pad;
    if (rl >= a.w.n_out) {
        const int  tid = it.tid();
        uint16_t * dst = a.w16 + (row_off_h + rl) * a.ldk;
        if ((((uintptr_t) dst & 3u) == 0u) && (a.ldk & 1) == 0) {
            const int  ldk2 = a.ldk >> 1;
            uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
            for (int k = tid; k < ldk2; k += Q4_TC_NT) {
                d32[k] = 0u;
            }
        } else {
            for (int k = tid; k < a.ldk; k += Q4_TC_NT) {
                dst[k] = 0u;
            }
        }
        if (tid == 0) {
            a.inv_wr[row_off_h + rl] = 0.0f;
        }
        return;
    }
    q4a_tc_w wa{};
    wa.w               = a.w;
    wa.w.data          = a.w.data + (uint64_t) h * a.w.expert_stride;
    wa.w.experts       = nullptr;
    wa.w.expert_stride = 0;
    wa.row_off         = 0;
    wa.n_rows          = a.w.n_out;
    wa.ldk             = a.ldk;
    wa.w16             = a.w16 + row_off_h * a.ldk;
    wa.w16_lo          = nullptr;
    wa.inv_wr          = a.inv_wr + row_off_h;
    q4k_tc_w_to_f16<Q4_TC_NT, TYPE, false>(it, lds, wa);
}

template <bool SPLIT> void launch_x_to_f16_t(sycl::queue & q, const q4a_tc_x & a, int32_t t_pad) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256), h);
        h.parallel_for<q4s_k_tc_x16<SPLIT>>(q4s_range((size_t) t_pad, 1, 1, Q4_TC_NT),
                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                prep_x_to_f16_body<SPLIT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                            });
    });
}

template <uint32_t TYPE, bool SPLIT> void launch_w_to_f16_t(sycl::queue & q, const q4a_tc_w & a, int32_t nr_pad) {
    if constexpr (!SPLIT && (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K || TYPE == q4::T_Q6_K)) {
        if (a.w.n_in == 256 && a.ldk == 256 && nr_pad == a.n_rows && (((uintptr_t) a.w16 & 15u) == 0u)) {
            const size_t gx = (size_t) ((a.n_rows + 7) / 8);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(256), h);
                h.parallel_for<q4s_k_tc_w16_n256<TYPE>>(
                    q4s_range(gx, 1, 1, Q4_TC_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                        q4k_tc_w_k256_n256<Q4_TC_NT, TYPE, false>(q4_item(ndi), q4s_lds_ptr(lds), a);
                    });
            });
            return;
        }
    }
    if constexpr (!SPLIT && prep_sg16_fast_type<TYPE>()) {
        if (prep_sg16_shape_ok<TYPE>(a.w.n_in, a.ldk, a.w16)) {
            const size_t lds_b = prep_sg16_lds_bytes<TYPE>();
            if (q4s_slm_fits(q, lds_b)) {
                const size_t gx = (size_t) ((nr_pad + 63) / 64);
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc lds(q4s_lds_size(lds_b), h);
                    h.parallel_for<q4s_k_tc_w16_sg16<TYPE>>(
                        q4s_range(gx, 1, 1, Q4_TC_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                            prep_w_to_f16_sg16_body<TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a, nr_pad);
                        });
                });
                return;
            }
        }
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256), h);
        h.parallel_for<q4s_k_tc_w16<TYPE, SPLIT>>(q4s_range((size_t) nr_pad, 1, 1, Q4_TC_NT),
                                                  [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                      prep_w_to_f16_body<TYPE, SPLIT>(q4_item(ndi), q4s_lds_ptr(lds),
                                                                                      a);
                                                  });
    });
}

template <bool SPLIT> void launch_w_to_f16_dispatch(sycl::queue & q, const q4a_tc_w & a, int32_t nr_pad) {
    switch (a.w.type) {
#    define Q4_CASE(T)                                 \
        case q4::T_##T:                                \
            launch_w_to_f16_t<q4::T_##T, SPLIT>(q, a, nr_pad); \
            break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        case q4::T_I8G128:
            launch_w_to_f16_t<q4::T_I8G128, SPLIT>(q, a, nr_pad);
            break;
        default: throw q4::error("q4s_prep_w_to_f16: no decoder for type " + std::to_string(a.w.type));
    }
}

template <uint32_t TYPE> void launch_pf_w_slab_t(sycl::queue & q, const q4s_xmx::pf_wslab_args & a) {
    if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ2_XS) {
        if ((((uintptr_t) a.w16 & 15u) == 0u) &&
            (a.w.n_in == 2048 || a.w.n_in == 1024 || a.w.n_in == 512) && a.ldk == a.w.n_in) {
            const uint64_t r_par      = (uint64_t) (2048 / a.w.n_in);
            const uint64_t total_rows = (uint64_t) a.slab_e * (uint64_t) a.nr_pad;
            const uint64_t step       = 8u * r_par;
            const size_t   gx         = (size_t) ((total_rows + step - 1u) / step);
            const size_t   lds_b      = (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M)
                                            ? 8192u + 128u
                                            : (TYPE == q4::T_IQ2_XXS ? 2560u + 128u : 4608u + 128u);
            if (q4s_slm_fits(q, lds_b)) {
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc lds(q4s_lds_size(lds_b), h);
                    h.parallel_for<q4s_k_pf_wslab_iq<TYPE>>(q4s_range(gx, 1, 1, Q4_TC_NT),
                                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                                prep_pf_w_slab_iq_body<TYPE>(q4_item(ndi),
                                                                                             q4s_lds_ptr(lds), a);
                                                            });
                });
                return;
            }
        }
    }
    if constexpr (prep_sg16_fast_type<TYPE>()) {
        if (prep_sg16_shape_ok<TYPE>(a.w.n_in, a.ldk, a.w16)) {
            const size_t lds_b = prep_sg16_lds_bytes<TYPE>();
            if (q4s_slm_fits(q, lds_b)) {
                const uint64_t total_rows = (uint64_t) a.slab_e * (uint64_t) a.nr_pad;
                const size_t   gx         = (size_t) ((total_rows + 63u) / 64u);
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc lds(q4s_lds_size(lds_b), h);
                    h.parallel_for<q4s_k_pf_wslab_sg16<TYPE>>(q4s_range(gx, 1, 1, Q4_TC_NT),
                                                              [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                                  prep_pf_w_slab_sg16_body<TYPE>(q4_item(ndi),
                                                                                                 q4s_lds_ptr(lds), a);
                                                              });
                });
                return;
            }
        }
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u), h);
        h.parallel_for<q4s_k_pf_wslab_gen<TYPE>>(
            q4s_range((size_t) a.nr_pad, (size_t) a.slab_e, 1, Q4_TC_NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                prep_pf_w_slab_gen_body<TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <uint32_t TYPE> void launch_head_w_t(sycl::queue & q, const q4s_xmx::head_w_args & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u), h);
        h.parallel_for<q4s_k_head_w16<TYPE>>(q4s_range((size_t) a.nr_pad, (size_t) a.H, 1, Q4_TC_NT),
                                             [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                 prep_head_w_to_f16_body<TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                             });
    });
}

}  // namespace

void q4s_prep_x_to_f16(sycl::queue & q, const q4a_tc_x & a, int32_t t_pad, bool split) {
    if (a.x == nullptr || a.x16 == nullptr || a.inv_cs == nullptr || (split && a.x16_lo == nullptr) || a.T <= 0 ||
        t_pad < a.T || a.n_in <= 0 || a.ldx < a.n_in || a.ldk < a.n_in) {
        throw q4::error("q4s_prep_x_to_f16: invalid pointers, pitch, or padded extent");
    }
    if (split) {
        launch_x_to_f16_t<true>(q, a, t_pad);
    } else {
        launch_x_to_f16_t<false>(q, a, t_pad);
    }
}

void q4s_prep_w_to_f16(sycl::queue & q, const q4a_tc_w & a, int32_t nr_pad, bool split) {
    prep_check_weight_contract(a.w, a.n_rows, a.row_off, nr_pad, a.ldk, a.w16, a.w16_lo, a.inv_wr, split, false,
                               "q4s_prep_w_to_f16");
    if (split) {
        launch_w_to_f16_dispatch<true>(q, a, nr_pad);
    } else {
        launch_w_to_f16_dispatch<false>(q, a, nr_pad);
    }
}

void q4s_prep_pf_x_to_f16(sycl::queue & q, const q4s_xmx::pf_x_args & a, int32_t t_pad) {
    if (a.x == nullptr || a.cols == nullptr || a.x16 == nullptr || a.inv_cs == nullptr || a.T <= 0 || t_pad < a.T ||
        a.n_in <= 0 || a.ldx < a.n_in || a.ldk < a.n_in) {
        throw q4::error("q4s_prep_pf_x_to_f16: invalid pointers, pitch, or padded extent");
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u), h);
        h.parallel_for<q4s_k_pf_x16>(q4s_range((size_t) t_pad, 1, 1, Q4_TC_NT),
                                     [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                         prep_pf_x_to_f16_body(q4_item(ndi), q4s_lds_ptr(lds), a);
                                     });
    });
}

void q4s_prep_pf_slab_prep(sycl::queue & q, const q4s_xmx::pf_prep_args & a) {
    if (a.tiles == nullptr || a.uniq_exp == nullptr || a.tile_eloc == nullptr || a.slab_u0 == nullptr ||
        a.slab_un == nullptr || a.slab_t0 == nullptr || a.slab_t1 == nullptr || a.n_tiles <= 0 || a.slab_e <= 0 ||
        a.n_slabs <= 0) {
        throw q4::error("q4s_prep_pf_slab_prep: invalid pointers or slab counts");
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_pf_prep>(q4s_range(1, 1, 1, Q4_TC_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
            prep_pf_slab_prep_body(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

void q4s_prep_pf_w_slab(sycl::queue & q, const q4s_xmx::pf_wslab_args & a) {
    if (a.uniq_exp == nullptr || a.slab_u0 == nullptr || a.slab_un == nullptr || a.slab_idx < 0 || a.slab_e <= 0) {
        throw q4::error("q4s_prep_pf_w_slab: invalid slab metadata");
    }
    prep_check_weight_contract(a.w, a.w.n_out, 0, a.nr_pad, a.ldk, a.w16, nullptr, a.inv_wr, false, true,
                               "q4s_prep_pf_w_slab");
    const uint64_t total_rows = (uint64_t) a.slab_e * (uint64_t) a.nr_pad;
    if (total_rows > (uint64_t) INT32_MAX - 64u ||
        total_rows > (UINT64_MAX / sizeof(uint16_t)) / (uint64_t) a.ldk) {
        throw q4::error("q4s_prep_pf_w_slab: slab row extent overflow");
    }
    switch (a.w.type) {
#    define Q4_CASE(T)                            \
        case q4::T_##T:                           \
            launch_pf_w_slab_t<q4::T_##T>(q, a);  \
            break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        default: throw q4::error("q4s_prep_pf_w_slab: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_prep_head_x_to_f16(sycl::queue & q, const q4s_xmx::head_x_args & a) {
    if (a.x == nullptr || a.x16 == nullptr || a.inv_cs == nullptr || a.H <= 0 || a.T <= 0 || a.t_pad < a.T ||
        a.n_in <= 0 || a.ldx_h < a.n_in || a.ldk < a.n_in) {
        throw q4::error("q4s_prep_head_x_to_f16: invalid pointers, pitch, or padded extent");
    }
    const uint64_t total_rows = (uint64_t) a.H * (uint64_t) a.t_pad;
    if (total_rows > (UINT64_MAX / sizeof(uint16_t)) / (uint64_t) a.ldk) {
        throw q4::error("q4s_prep_head_x_to_f16: head activation extent overflow");
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u), h);
        h.parallel_for<q4s_k_head_x16>(q4s_range((size_t) a.t_pad, (size_t) a.H, 1, Q4_TC_NT),
                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                           prep_head_x_to_f16_body(q4_item(ndi), q4s_lds_ptr(lds), a);
                                       });
    });
}

void q4s_prep_head_w_to_f16(sycl::queue & q, const q4s_xmx::head_w_args & a) {
    if (a.H <= 0) {
        throw q4::error("q4s_prep_head_w_to_f16: invalid head count");
    }
    // P1.6: Head prep indexes contiguous per-head slabs from a.w.data; reject table-only weights.
    if (a.w.data == nullptr) {
        throw q4::error("q4s_prep_head_w_to_f16: head weights require contiguous data");
    }
    prep_check_weight_contract(a.w, a.w.n_out, 0, a.nr_pad, a.ldk, a.w16, nullptr, a.inv_wr, false, false,
                               "q4s_prep_head_w_to_f16");
    const uint64_t total_rows = (uint64_t) a.H * (uint64_t) a.nr_pad;
    if (total_rows > (UINT64_MAX / sizeof(uint16_t)) / (uint64_t) a.ldk) {
        throw q4::error("q4s_prep_head_w_to_f16: head weight extent overflow");
    }
    if (a.w.row_bytes > UINT64_MAX / (uint64_t) a.w.n_out) {
        throw q4::error("q4s_prep_head_w_to_f16: head row_bytes extent overflow");
    }
    const uint64_t head_bytes = (uint64_t) a.w.n_out * a.w.row_bytes;
    if (a.H > 1 && (a.w.expert_stride < head_bytes ||
                    a.w.expert_stride > (UINT64_MAX - head_bytes) / (uint64_t) (a.H - 1))) {
        throw q4::error("q4s_prep_head_w_to_f16: invalid or overflowing head stride");
    }
    switch (a.w.type) {
#    define Q4_CASE(T)                          \
        case q4::T_##T:                         \
            launch_head_w_t<q4::T_##T>(q, a);   \
            break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        default: throw q4::error("q4s_prep_head_w_to_f16: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_prep_hcmix_gate(sycl::queue & q, const q4a_tc_hcmix & a) {
    const size_t gx = (size_t) (((int64_t) a.ts * a.n_embd + Q4_TC_NT - 1) / Q4_TC_NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_tc_hcmix<Q4_TC_NT>>(q4s_range(gx, 1, 1, (size_t) Q4_TC_NT),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                     q4k_tc_hc_mix_gate<Q4_TC_NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                 });
    });
}

void q4s_prep_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_pf_x16>(q, Q4_TC_NT, "q4s_pf_x16");
    q4s_check_kernel<q4s_k_pf_prep>(q, Q4_TC_NT, "q4s_pf_prep");
    q4s_check_kernel<q4s_k_head_x16>(q, Q4_TC_NT, "q4s_head_x16");
    q4s_check_kernel<q4s_k_tc_x16<false>>(q, Q4_TC_NT, "q4s_tc_x16<F16>");
    q4s_check_kernel<q4s_k_tc_x16<true>>(q, Q4_TC_NT, "q4s_tc_x16<FP22>");
    q4s_check_kernel<q4s_k_tc_w16<q4::T_I8G128, false>>(q, Q4_TC_NT, "q4s_tc_w16<I8G128,F16>");
    q4s_check_kernel<q4s_k_tc_w16<q4::T_I8G128, true>>(q, Q4_TC_NT, "q4s_tc_w16<I8G128,FP22>");
    q4s_check_kernel<q4s_k_tc_hcmix<Q4_TC_NT>>(q, Q4_TC_NT, "q4k_tc_hc_mix_gate<256>");
    q4s_check_kernel<q4s_k_tc_w16_n256<q4::T_Q4_K>>(q, Q4_TC_NT, "q4s_tc_w16_n256<Q4_K>");
    q4s_check_kernel<q4s_k_tc_w16_n256<q4::T_Q5_K>>(q, Q4_TC_NT, "q4s_tc_w16_n256<Q5_K>");
    q4s_check_kernel<q4s_k_tc_w16_n256<q4::T_Q6_K>>(q, Q4_TC_NT, "q4s_tc_w16_n256<Q6_K>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ1_S>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ1_S>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ1_M>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ1_M>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ2_XXS>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ2_XXS>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ2_XS>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ2_XS>");
#    define Q4_CHECK_SG16(T)                                                                    \
        q4s_check_kernel<q4s_k_tc_w16_sg16<q4::T_##T>>(q, Q4_TC_NT, "q4s_tc_w16_sg16<" #T ">"); \
        q4s_check_kernel<q4s_k_pf_wslab_sg16<q4::T_##T>>(q, Q4_TC_NT, "q4s_pf_wslab_sg16<" #T ">");
    Q4_CHECK_SG16(IQ1_S)
    Q4_CHECK_SG16(IQ1_M)
    Q4_CHECK_SG16(IQ2_XXS)
    Q4_CHECK_SG16(IQ2_XS)
    Q4_CHECK_SG16(IQ2_S)
    Q4_CHECK_SG16(IQ3_XXS)
    Q4_CHECK_SG16(IQ3_S)
    Q4_CHECK_SG16(IQ4_NL)
    Q4_CHECK_SG16(IQ4_XS)
    Q4_CHECK_SG16(Q4_0)
    Q4_CHECK_SG16(Q4_K)
    Q4_CHECK_SG16(Q5_K)
    Q4_CHECK_SG16(Q6_K)
    Q4_CHECK_SG16(Q8_0)
    Q4_CHECK_SG16(MXFP4)
    Q4_CHECK_SG16(NVFP4)
#    undef Q4_CHECK_SG16
#    define Q4_CHECK(T)                                                                       \
        q4s_check_kernel<q4s_k_pf_wslab_gen<q4::T_##T>>(q, Q4_TC_NT, "q4s_pf_wslab_gen<" #T ">");
    Q4_WTYPES(Q4_CHECK)
#    undef Q4_CHECK
}

#else

void q4s_prep_x_to_f16(sycl::queue &, const q4a_tc_x &, int32_t, bool) {
    throw q4::error("q4s_prep_x_to_f16: requires Q4_SYCL_SG == 16");
}
void q4s_prep_w_to_f16(sycl::queue &, const q4a_tc_w &, int32_t, bool) {
    throw q4::error("q4s_prep_w_to_f16: requires Q4_SYCL_SG == 16");
}
void q4s_prep_pf_x_to_f16(sycl::queue &, const q4s_xmx::pf_x_args &, int32_t) {
    throw q4::error("q4s_prep_pf_x_to_f16: requires Q4_SYCL_SG == 16");
}
void q4s_prep_pf_slab_prep(sycl::queue &, const q4s_xmx::pf_prep_args &) {
    throw q4::error("q4s_prep_pf_slab_prep: requires Q4_SYCL_SG == 16");
}
void q4s_prep_pf_w_slab(sycl::queue &, const q4s_xmx::pf_wslab_args &) {
    throw q4::error("q4s_prep_pf_w_slab: requires Q4_SYCL_SG == 16");
}
void q4s_prep_head_x_to_f16(sycl::queue &, const q4s_xmx::head_x_args &) {
    throw q4::error("q4s_prep_head_x_to_f16: requires Q4_SYCL_SG == 16");
}
void q4s_prep_head_w_to_f16(sycl::queue &, const q4s_xmx::head_w_args &) {
    throw q4::error("q4s_prep_head_w_to_f16: requires Q4_SYCL_SG == 16");
}
void q4s_prep_hcmix_gate(sycl::queue &, const q4a_tc_hcmix &) {
    throw q4::error("q4s_prep_hcmix_gate: requires Q4_SYCL_SG == 16");
}
void q4s_prep_check(sycl::queue &) {}

#endif
