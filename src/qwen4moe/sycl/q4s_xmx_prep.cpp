// Project Maya - qwen4moe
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
class q4s_k_pf_x16;
class q4s_k_pf_prep;
template <uint32_t TYPE> class q4s_k_pf_wslab_iq;
template <uint32_t TYPE> class q4s_k_pf_wslab_gen;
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
        uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
        uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(dst_lo) : nullptr;
        const int  ldk2 = ldk >> 1;
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
            if constexpr (SPLIT) {
                dl32[k] = 0u;
            }
        }
        return;
    }
    const float * src = a.x + (int64_t) t * a.ldx;
    float *       sm  = q4_lds_take<float>(lds, 16);

    if (n <= 8192 && (n & 3) == 0) {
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
        const int  tid  = it.tid();
        const int  ldk2 = a.ldk >> 1;
        uint32_t * d32  = reinterpret_cast<uint32_t *>(a.w16 + (int64_t) rl * a.ldk);
        uint32_t * dl32 = SPLIT ? reinterpret_cast<uint32_t *>(a.w16_lo + (int64_t) rl * a.ldk) : nullptr;
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
            if constexpr (SPLIT) {
                dl32[k] = 0u;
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
        uint32_t * d32  = reinterpret_cast<uint32_t *>(dst);
        const int  ldk2 = ldk >> 1;
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
        }
        if (tid == 0) {
            a.inv_cs[t] = 0.0f;
        }
        return;
    }
    const int     col = a.cols != nullptr ? a.cols[t] : t;
    const float * src = a.x + (int64_t) col * a.ldx;
    float *       sm  = q4_lds_take<float>(lds, 16);

    if (n <= 8192 && (n & 3) == 0) {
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
            const int ncol = (int) a.tiles[3 * ti + 2];
            if (e < 0 || ncol <= 0) {
                a.tile_eloc[ti] = -1;
                continue;
            }
            if (e != prev_e) {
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
            sm_iq1[i] = iq1s_grid_gpu[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        sm_iq2      = q4_lds_take<uint64_t>(lds, 256u);
        sm_sgn      = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid] = iq2xxs_grid[tid];
        if (tid < 128) {
            sm_sgn[tid] = ksigns_iq2xs[tid];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        sm_iq2            = q4_lds_take<uint64_t>(lds, 512u);
        sm_sgn            = q4_lds_take<uint32_t>(lds, 128u);
        sm_iq2[tid]       = iq2xs_grid[tid];
        sm_iq2[tid + 256] = iq2xs_grid[tid + 256];
        if (tid < 128) {
            sm_sgn[tid] = ksigns_iq2xs[tid];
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
        const uint8_t * base = q4d_expert(a.w, e);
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
        float           ws  = 0.0f;
        if ((tid & 15) == 0) {
            const float amax = q4k_pftc_fast_bound<TYPE>(row, n_in);
            const int   ex   = q4k_f16_expo(amax);
            ws               = q4k_pow2(-ex);
            if (t_loc == 0) {
                a.inv_wr[row_loc] = q4k_pow2(ex);
            }
        }
        ws = sycl::select_from_group(sg, ws, 0);

        if constexpr (TYPE == q4::T_IQ1_S) {
            const uint8_t * b     = row + (uint64_t) sb * 50;
            const float     d     = q4d_f16(q4d_le16(b));
            const uint32_t  h     = q4d_le16(b + 34 + 2 * ib);
            const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * ws;
            const float     delta = (h & 0x8000u) != 0u ? -IQ1S_DELTA : IQ1S_DELTA;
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
            const float     delta = (hq & ((l & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -IQ1M_DELTA : IQ1M_DELTA;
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
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t h0 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 0) * q4d_sign(signs, 2 * j + 0));
                const uint32_t h1 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 1) * q4d_sign(signs, 2 * j + 1));
                d32[j]            = h0 | (h1 << 16);
            }
        } else if constexpr (TYPE == q4::T_IQ2_XS) {
            const uint8_t * b     = row + (uint64_t) sb * 74;
            const float     d     = q4d_f16(q4d_le16(b));
            const int       rr    = l >> 1;
            const uint32_t  sc    = ((uint32_t) b[66 + ib] >> (4 * rr)) & 15u;
            const float     db    = d * (0.5f + (float) sc) * 0.25f * ws;
            const uint32_t  q     = q4d_le16(b + 2 + 2 * (4 * ib + l));
            const uint64_t  grid  = sm_iq2[q & 511u];
            const uint32_t  signs = sm_sgn[q >> 9];
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t h0 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 0) * q4d_sign(signs, 2 * j + 0));
                const uint32_t h1 = prep_f32_to_f16(db * q4d_byte(grid, 2 * j + 1) * q4d_sign(signs, 2 * j + 1));
                d32[j]            = h0 | (h1 << 16);
            }
        }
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
        const int  tid  = it.tid();
        const int  ldk2 = a.ldk >> 1;
        uint32_t * d32  = reinterpret_cast<uint32_t *>(a.w16 + (row_off_e + rl) * a.ldk);
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
        }
        if (tid == 0) {
            a.inv_wr[row_off_e + rl] = 0.0f;
        }
        return;
    }
    const uint8_t * base = q4d_expert(a.w, e);
    if (base == nullptr) {
        const int  tid  = it.tid();
        const int  ldk2 = a.ldk >> 1;
        uint32_t * d32  = reinterpret_cast<uint32_t *>(a.w16 + (row_off_e + rl) * a.ldk);
        for (int k = tid; k < ldk2; k += Q4_TC_NT) {
            d32[k] = 0u;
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
        if (a.w.n_in == 256 && a.ldk == 256 && nr_pad == a.n_rows) {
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
        if ((a.w.n_in == 2048 || a.w.n_in == 1024 || a.w.n_in == 512) && a.ldk == a.w.n_in) {
            const int32_t r_par      = 2048 / a.w.n_in;
            const int32_t total_rows = a.slab_e * a.nr_pad;
            const size_t  gx         = (size_t) ((total_rows + 8 * r_par - 1) / (8 * r_par));
            const size_t  lds_b      = (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M)
                                           ? 8192u + 128u
                                           : (TYPE == q4::T_IQ2_XXS ? 2560u + 128u : 4608u + 128u);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(lds_b), h);
                h.parallel_for<q4s_k_pf_wslab_iq<TYPE>>(q4s_range(gx, 1, 1, Q4_TC_NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                            prep_pf_w_slab_iq_body<TYPE>(q4_item(ndi), q4s_lds_ptr(lds),
                                                                                         a);
                                                        });
            });
            return;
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

}  // namespace

void q4s_prep_x_to_f16(sycl::queue & q, const q4a_tc_x & a, int32_t t_pad, bool split) {
    if (split) {
        launch_x_to_f16_t<true>(q, a, t_pad);
    } else {
        launch_x_to_f16_t<false>(q, a, t_pad);
    }
}

void q4s_prep_w_to_f16(sycl::queue & q, const q4a_tc_w & a, int32_t nr_pad, bool split) {
    if (split) {
        launch_w_to_f16_dispatch<true>(q, a, nr_pad);
    } else {
        launch_w_to_f16_dispatch<false>(q, a, nr_pad);
    }
}

void q4s_prep_pf_x_to_f16(sycl::queue & q, const q4s_xmx::pf_x_args & a, int32_t t_pad) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u), h);
        h.parallel_for<q4s_k_pf_x16>(q4s_range((size_t) t_pad, 1, 1, Q4_TC_NT),
                                     [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                         prep_pf_x_to_f16_body(q4_item(ndi), q4s_lds_ptr(lds), a);
                                     });
    });
}

void q4s_prep_pf_slab_prep(sycl::queue & q, const q4s_xmx::pf_prep_args & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_pf_prep>(q4s_range(1, 1, 1, Q4_TC_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
            prep_pf_slab_prep_body(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

void q4s_prep_pf_w_slab(sycl::queue & q, const q4s_xmx::pf_wslab_args & a) {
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
void q4s_prep_hcmix_gate(sycl::queue &, const q4a_tc_hcmix &) {
    throw q4::error("q4s_prep_hcmix_gate: requires Q4_SYCL_SG == 16");
}
void q4s_prep_check(sycl::queue &) {}

#endif
