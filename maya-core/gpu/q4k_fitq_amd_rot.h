// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_amd_rot.h - Fast AMD HIP input rotation + symmetric A8 quantization for FITQ 1.0:
//   - K = rot_in = 512: 1 wave per row, 0 LDS, 0 barriers (wave32 and wave64)
//   - K = rot_in in {1024, 2048, 4096, 8192} (when LDS fits caps->smem_per_block): 256 threads, 3 barriers,
//     bank-conflict-free padded LDS
//   - Parallel grouped-tile rotation (mode == 2): all up to 64 columns of a tile run in parallel instead of serially
// Produces exact bit-identical Sylvester FWHT order to q4k_fitq_rot_a8. Zero host-side arch-name checks, zero FP64.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_rot_a8.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_fitq_amd_rot_nt = 256;

Q4_HD size_t q4k_fitq_amd_rot_lds(int32_t K) {
    if (K == 512) {
        return 0u;
    }
    // Padded stride: k + (k >> 5) eliminates 32-bank LDS conflicts for 8/16-wide thread access + 256-float reduction buf
    const size_t s_elems = (size_t) K + ((size_t) K >> 5);
    return q4k_fitq_align16(s_elems * sizeof(float)) + q4k_fitq_align16(16u * sizeof(float));
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

Q4_DEV int32_t q4k_fitq_amd_sidx(int32_t k) {
    return k + (k >> 5);
}

Q4_DEV void q4k_fitq_amd_fwht4_reg(float * v) {
    const float a0 = v[0] + v[1], b0 = v[0] - v[1];
    const float a1 = v[2] + v[3], b1 = v[2] - v[3];
    v[0] = a0 + a1; v[2] = a0 - a1;
    v[1] = b0 + b1; v[3] = b0 - b1;
}

Q4_DEV void q4k_fitq_amd_fwht8_reg(float * v) {
    q4k_fitq_amd_fwht4_reg(v);
    q4k_fitq_amd_fwht4_reg(v + 4);
    // Stage h = 4
    Q4_UNROLL for (int i = 0; i < 4; ++i) {
        const float a = v[i] + v[i + 4];
        const float b = v[i] - v[i + 4];
        v[i]          = a;
        v[i + 4]      = b;
    }
}

Q4_DEV void q4k_fitq_amd_fwht16_reg(float * v) {
    q4k_fitq_amd_fwht8_reg(v);
    q4k_fitq_amd_fwht8_reg(v + 8);
    // Stage h = 8
    Q4_UNROLL for (int i = 0; i < 8; ++i) {
        const float a = v[i] + v[i + 8];
        const float b = v[i] - v[i + 8];
        v[i]          = a;
        v[i + 8]      = b;
    }
}

Q4_DEV void q4k_fitq_amd_fwht32_reg(float * v) {
    q4k_fitq_amd_fwht16_reg(v);
    q4k_fitq_amd_fwht16_reg(v + 16);
    // Stage h = 16
    Q4_UNROLL for (int i = 0; i < 16; ++i) {
        const float a = v[i] + v[i + 16];
        const float b = v[i] - v[i + 16];
        v[i]          = a;
        v[i + 16]     = b;
    }
}

Q4_DEV int32_t q4k_fitq_amd_pack4(float v0, float v1, float v2, float v3, int32_t & sum) {
    const int32_t  q0 = q4k_fitq_clamp_i8(v0);
    const int32_t  q1 = q4k_fitq_clamp_i8(v1);
    const int32_t  q2 = q4k_fitq_clamp_i8(v2);
    const int32_t  q3 = q4k_fitq_clamp_i8(v3);
    sum += (q0 + q1 + q2 + q3);
    const uint32_t pk = (uint32_t) (uint8_t) (int8_t) q0 |
                        ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                        ((uint32_t) (uint8_t) (int8_t) q2 << 16) |
                        ((uint32_t) (uint8_t) (int8_t) q3 << 24);
    return (int32_t) pk;
}

// Resolve (x_row, xq_row, scale_out, sum_out, desc) for one row across modes 0, 1, 2.
// Returns false if the row is out of bounds or inactive.
template <bool SWIGLU_BF16 = false>
Q4_DEV bool q4k_fitq_amd_rot_resolve(const q4a_fitq_rot_a8 & a, int32_t row_idx, int32_t tile_col,
                                     const float *& x_row, int32_t *& xq_row, float *& scale_out, int32_t *& sum_out,
                                     q4_fitq_slice_desc & d) {
    const int32_t k4 = a.K >> 2;
    auto row_ptr = [&](int64_t row_i) -> const float * {
        if constexpr (SWIGLU_BF16) {
            return reinterpret_cast<const float *>(reinterpret_cast<const uint16_t *>(a.x) + row_i * a.ldx);
        } else {
            return a.x + row_i * a.ldx;
        }
    };
    if (a.mode == 0) {
        if (row_idx < 0 || row_idx >= a.T) {
            return false;
        }
        const int32_t row_pos = a.t0 + row_idx;
        const bool    pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
        const int32_t src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
        xq_row                = a.xq + (int64_t) row_idx * k4;
        scale_out             = a.x_scale + row_idx;
        sum_out               = a.x_sum + row_idx;
        if (src_idx < 0 || src_idx >= a.total_cols) {
            return false;
        }
        x_row                 = row_ptr(src_idx);
        d                     = a.fitq[0];
        return true;
    }
    if (a.mode == 1) {
        if (row_idx >= a.T * a.k_il) {
            return false;
        }
        const int32_t lt = row_idx / a.k_il;
        const int32_t j  = row_idx - lt * a.k_il;
        const int32_t t  = a.t0 + lt;
        const int32_t e  = a.sel[(int64_t) t * a.lsel + j];
        const int32_t xr = a.k0 > 0 ? (t * a.k0 + j) : t;
        x_row            = row_ptr(xr);
        xq_row           = a.xq + (int64_t) row_idx * k4;
        scale_out        = a.x_scale + row_idx;
        sum_out          = a.x_sum + row_idx;
        d                = a.fitq[e];
        return true;
    }
    // Mode 2: grouped MoE tiles (row_idx = lti in [0, a.T), tile_col = j in [0, 64))
    if (row_idx >= a.T) {
        return false;
    }
    const int32_t ti     = a.t0 + row_idx;
    const int32_t e      = a.tiles[3 * ti + 0];
    const int32_t c0     = a.tiles[3 * ti + 1];
    const int32_t nc     = a.tiles[3 * ti + 2];
    const int32_t max_nc = (a.max_nc > 0) ? a.max_nc : 64;
    if (!q4k_fitq_tile_valid(e, c0, nc, a.max_experts, a.total_cols, max_nc) || tile_col < 0 || tile_col >= nc) {
        return false;
    }
    const int32_t src_col = a.cols != nullptr ? a.cols[c0 + tile_col] : (c0 + tile_col);
    if (src_col < 0 || src_col >= a.total_cols) {
        return false;
    }
    const int32_t dst_row = row_idx * max_nc + tile_col;
    x_row                 = row_ptr(src_col);
    xq_row                = a.xq + (int64_t) dst_row * k4;
    scale_out             = a.x_scale + dst_row;
    sum_out               = a.x_sum + dst_row;
    d                     = a.fitq[e];
    return true;
}

// Reusable single-wave K = rot_in = 512 rotation + A8 quantize helper (0 LDS, 0 barriers, wave32 & wave64).
// Bit-identical to q4k_fitq_amd_rot512; used both standalone and fused inside dec512/slab128.
// When SWIGLU_BF16 is true, x_row points to compact BF16 gate[0..511] followed by up[512..1023].
// When SWIGLU_F32 is true, x_row points to FP32 gate[0..511] followed by up[512..1023].
template <bool SWIGLU_BF16 = false, bool SWIGLU_F32 = false>
Q4_DEV void q4k_fitq_amd_rot512_row(const q4_item & it, int lane, const float * x_row, const q4_fitq_slice_desc & d,
                                    int32_t * xq_out, int32_t k4_lo, int32_t k4_hi, float * sc_out, int32_t * sm_out) {
    constexpr int rpl  = 512 / Q4_WARP;  // 16 on wave32, 8 on wave64
    float         v[rpl];
    const int32_t base = lane * rpl;
    if constexpr (SWIGLU_BF16) {
        const uint16_t * const gx = reinterpret_cast<const uint16_t *>(x_row);
        const uint16_t * const ux = gx + 512;
        if (d.in_perm == nullptr) {
            const bool a8 = (((uintptr_t) gx) & 7u) == 0u;
            Q4_UNROLL for (int g = 0; g < rpl / 4; ++g) {
                q4k_fitq_ld4_swiglu_bf16(gx + base + g * 4, ux + base + g * 4, a8, v[g * 4 + 0], v[g * 4 + 1],
                                         v[g * 4 + 2], v[g * 4 + 3]);
            }
        } else {
            Q4_UNROLL for (int i = 0; i < rpl; ++i) {
                const int col = d.in_perm[base + i];
                v[i]          = q4x_silu(q4_bf16_to_f32(gx[col])) * q4_bf16_to_f32(ux[col]);
            }
        }
    } else if constexpr (SWIGLU_F32) {
        const float * const gx = x_row;
        const float * const ux = x_row + 512;
        if (d.in_perm == nullptr) {
            Q4_UNROLL_N(1)
            for (int i = 0; i < rpl; ++i) {
                v[i] = q4x_silu(gx[base + i]) * ux[base + i];
            }
        } else {
            Q4_UNROLL_N(1)
            for (int i = 0; i < rpl; ++i) {
                const int col = d.in_perm[base + i];
                v[i]          = q4x_silu(gx[col]) * ux[col];
            }
        }
    } else if (d.in_perm == nullptr) {
        Q4_UNROLL for (int i = 0; i < rpl; ++i) {
            v[i] = x_row[base + i];
        }
    } else {
        Q4_UNROLL for (int i = 0; i < rpl; ++i) {
            v[i] = x_row[d.in_perm[base + i]];
        }
    }
    if (d.in_signs != nullptr) {
        const uint32_t sw = d.in_signs[base >> 5];
        const int      bo = base & 31;
        Q4_UNROLL for (int i = 0; i < rpl; ++i) {
            if ((sw >> (bo + i)) & 1u) {
                v[i] = -v[i];
            }
        }
    }

#    if Q4_WARP == 32
    q4k_fitq_amd_fwht16_reg(v);
#    else
    q4k_fitq_amd_fwht8_reg(v);
#    endif

    Q4_UNROLL for (int m = 1; m < Q4_WARP; m <<= 1) {
        const bool hi = (lane & m) != 0;
        Q4_UNROLL for (int i = 0; i < rpl; ++i) {
            const float o = q4_shfl_xor(it, v[i], m);
            v[i]          = hi ? (o - v[i]) : (v[i] + o);
        }
    }

    const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(512);
    float       local_mx = 0.0f;
    Q4_UNROLL for (int i = 0; i < rpl; ++i) {
        const float val = v[i] * inv_sqrt;
        v[i]            = val;
        const float av  = q4_fabsf(val);
        if (av > local_mx) {
            local_mx = av;
        }
    }
    const float amax  = q4_warp_max(it, local_mx);
    const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

    int32_t   local_sum = 0;
    const int k4_base   = base >> 2;
    Q4_UNROLL for (int q = 0; q < rpl / 4; ++q) {
        const int32_t pk   = q4k_fitq_amd_pack4(v[4 * q + 0] * inv_s, v[4 * q + 1] * inv_s,
                                                v[4 * q + 2] * inv_s, v[4 * q + 3] * inv_s, local_sum);
        const int32_t qidx = k4_base + q;
        if (qidx >= k4_lo && qidx < k4_hi) {
            xq_out[qidx - k4_lo] = pk;
        }
    }
    int32_t wsum = local_sum;
    Q4_UNROLL for (int off = Q4_WARP >> 1; off > 0; off >>= 1) {
        wsum += q4_shfl_xor(it, wsum, off);
    }
    if (lane == 0) {
        *sc_out = scale;
        *sm_out = wsum;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 1: K = rot_in = 512 (wave32: 1 wave per row, 0 LDS, 0 barriers; wave64: 1 wave per row, 8 floats/lane, 0 LDS, 0 barriers)
// Grid:
//   mode 0: (ceil(T / nw), 1, 1)
//   mode 1: (ceil((T * k_il) / nw), 1, 1)
//   mode 2: (bt, 64 / nw, 1)   [nw = 256 / Q4_WARP = 8 on wave32, 4 on wave64]
template <int NT, bool SWIGLU_BF16 = false, bool SWIGLU_F32 = false>
Q4_DEV void q4k_fitq_amd_rot512(const q4_item & it, const q4a_fitq_rot_a8 & a) {
    static_assert(NT == 256, "q4k_fitq_amd_rot512: NT must be 256");
    constexpr int nw   = NT / Q4_WARP;
    const int     wid  = q4_warp_id(it);
    const int     lane = (int) q4_lane(it);

    const int32_t      row_idx  = (a.mode == 2) ? (int32_t) it.bx() : (int32_t) (it.bx() * nw + wid);
    const int32_t      tile_col = (a.mode == 2) ? (int32_t) (it.by() * nw + wid) : 0;
    const float *      x_row    = nullptr;
    int32_t *          xq_row   = nullptr;
    float *            sc_out   = nullptr;
    int32_t *          sm_out   = nullptr;
    q4_fitq_slice_desc d{};
    if (!q4k_fitq_amd_rot_resolve<SWIGLU_BF16>(a, row_idx, tile_col, x_row, xq_row, sc_out, sm_out, d)) {
        if (xq_row != nullptr) {
            for (int i = lane; i < 128; i += Q4_WARP) {
                xq_row[i] = 0;
            }
            if (lane == 0) {
                *sc_out = 0.0f;
                *sm_out = 0;
            }
        }
        return;
    }
    q4k_fitq_amd_rot512_row<SWIGLU_BF16, SWIGLU_F32>(it, lane, x_row, d, xq_row, 0, 128, sc_out, sm_out);
}

// Reusable 256-thread K = rot_in in {1024, 2048, 4096, 8192} rotation + A8 quantize helper (3 barriers).
// Safe to call from any work-group with NT >= 256 (threads tid < 256 compute, all threads hit the 3 barriers);
// writes packed quads in [k4_lo, k4_hi) to xq_out[q - k4_lo] and bit-identical scale/sum to *sc_out/*sm_out.
template <int K_FIXED>
Q4_DEV void q4k_fitq_amd_rot_wide_row(const q4_item & it, int tid, int wid, int lane, float * s, float * red_f,
                                      const float * x_row, const q4_fitq_slice_desc & d, int32_t * xq_out,
                                      int32_t k4_lo, int32_t k4_hi, float * sc_out, int32_t * sm_out) {
    static_assert(K_FIXED == 1024 || K_FIXED == 2048 || K_FIXED == 4096 || K_FIXED == 8192,
                  "q4k_fitq_amd_rot_wide_row: K_FIXED must be 1024, 2048, 4096, or 8192");
    constexpr int NT_R = 256;
    constexpr int ept  = K_FIXED / NT_R;  // 4, 8, 16, or 32
    constexpr int nw   = NT_R / Q4_WARP;  // 8 on wave32, 4 on wave64

    // Phase 1: Load + signs + register FWHT + in-wave shuffle FWHT
    if (tid < NT_R) {
        float         v[ept];
        const int32_t base = tid * ept;
        if (d.in_perm == nullptr) {
            Q4_UNROLL for (int i = 0; i < ept; ++i) {
                v[i] = x_row[base + i];
            }
        } else {
            Q4_UNROLL for (int i = 0; i < ept; ++i) {
                v[i] = x_row[d.in_perm[base + i]];
            }
        }
        if (d.in_signs != nullptr) {
            const uint32_t sw = d.in_signs[base >> 5];
            const int      bo = base & 31;
            Q4_UNROLL for (int i = 0; i < ept; ++i) {
                if ((sw >> (bo + i)) & 1u) {
                    v[i] = -v[i];
                }
            }
        }

        if constexpr (ept == 4) {
            q4k_fitq_amd_fwht4_reg(v);
        } else if constexpr (ept == 8) {
            q4k_fitq_amd_fwht8_reg(v);
        } else if constexpr (ept == 16) {
            q4k_fitq_amd_fwht16_reg(v);
        } else {
            q4k_fitq_amd_fwht32_reg(v);
        }
        Q4_UNROLL for (int m = 1; m < Q4_WARP; m <<= 1) {
            const bool hi = (lane & m) != 0;
            Q4_UNROLL for (int i = 0; i < ept; ++i) {
                const float o = q4_shfl_xor(it, v[i], m);
                v[i]          = hi ? (o - v[i]) : (v[i] + o);
            }
        }
        Q4_UNROLL for (int i = 0; i < ept; ++i) {
            s[q4k_fitq_amd_sidx(base + i)] = v[i];
        }
    }
    q4_sync(it);  // Barrier #1

    // Phase 2: Cross-wave FWHT
    if (tid < NT_R) {
        constexpr int stride_w = K_FIXED / nw;
        constexpr int passes   = (stride_w + NT_R - 1) / NT_R;
        const float   inv_sqrt = q4k_fitq_inv_sqrt_pow2(K_FIXED);
        float         local_mx = 0.0f;

        Q4_UNROLL for (int p = 0; p < passes; ++p) {
            const int off = p * NT_R + tid;
            if (off < stride_w) {
                float u[nw];
                Q4_UNROLL for (int w = 0; w < nw; ++w) {
                    u[w] = s[q4k_fitq_amd_sidx(w * stride_w + off)];
                }
                if constexpr (nw == 8) {
                    q4k_fitq_amd_fwht8_reg(u);
                } else {
                    q4k_fitq_amd_fwht4_reg(u);
                }
                Q4_UNROLL for (int w = 0; w < nw; ++w) {
                    const float val                          = u[w] * inv_sqrt;
                    s[q4k_fitq_amd_sidx(w * stride_w + off)] = val;
                    const float av                           = q4_fabsf(val);
                    if (av > local_mx) {
                        local_mx = av;
                    }
                }
            }
        }

        const float wmx = q4_warp_max(it, local_mx);
        if (lane == 0) {
            red_f[wid] = wmx;
        }
    }
    q4_sync(it);  // Barrier #2

    // Phase 3: Quantize ept/4 quads per thread + exact warp/block sum
    float scale_t0 = 0.0f;
    if (tid < NT_R) {
        float amax = 0.0f;
        Q4_UNROLL for (int w = 0; w < nw; ++w) {
            if (red_f[w] > amax) {
                amax = red_f[w];
            }
        }
        scale_t0          = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

        int32_t       local_sum = 0;
        const int32_t base      = tid * ept;
        const int32_t k4_base   = base >> 2;
        Q4_UNROLL for (int q = 0; q < ept / 4; ++q) {
            const int     idx  = base + 4 * q;
            const int32_t pk   = q4k_fitq_amd_pack4(s[q4k_fitq_amd_sidx(idx + 0)] * inv_s,
                                                    s[q4k_fitq_amd_sidx(idx + 1)] * inv_s,
                                                    s[q4k_fitq_amd_sidx(idx + 2)] * inv_s,
                                                    s[q4k_fitq_amd_sidx(idx + 3)] * inv_s, local_sum);
            const int32_t qidx = k4_base + q;
            if (qidx >= k4_lo && qidx < k4_hi) {
                xq_out[qidx - k4_lo] = pk;
            }
        }

        int32_t wsum = local_sum;
        Q4_UNROLL for (int off = Q4_WARP >> 1; off > 0; off >>= 1) {
            wsum += q4_shfl_xor(it, wsum, off);
        }
        int32_t * const red_i = reinterpret_cast<int32_t *>(red_f + 8);
        if (lane == 0) {
            red_i[wid] = wsum;
        }
    }
    q4_sync(it);  // Barrier #3
    if (tid == 0) {
        int32_t * const red_i = reinterpret_cast<int32_t *>(red_f + 8);
        int32_t         total = 0;
        Q4_UNROLL for (int w = 0; w < nw; ++w) {
            total += red_i[w];
        }
        *sc_out = scale_t0;
        *sm_out = total;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 2: K = rot_in in {1024, 2048, 4096, 8192} (256 threads, 4/8/16/32 floats/thread, 3 barriers total)
// Grid:
//   mode 0: (T, 1, 1)
//   mode 1: (T * k_il, 1, 1)
//   mode 2: (bt, 64, 1)   [1 WG per (tile, col) in parallel]
template <int NT, int K_FIXED>
Q4_DEV void q4k_fitq_amd_rot_wide(const q4_item & it, unsigned char * lds, const q4a_fitq_rot_a8 & a) {
    static_assert(NT == 256, "q4k_fitq_amd_rot_wide: NT must be 256");
    static_assert(K_FIXED == 1024 || K_FIXED == 2048 || K_FIXED == 4096 || K_FIXED == 8192,
                  "q4k_fitq_amd_rot_wide: K_FIXED must be 1024, 2048, 4096, or 8192");

    constexpr int s_elems = K_FIXED + (K_FIXED >> 5);
    float * const s       = q4_lds_take<float>(lds, (size_t) s_elems);
    float * const red_f   = q4_lds_take<float>(lds, 16u);

    const int32_t      row_idx  = (int32_t) it.bx();
    const int32_t      tile_col = (a.mode == 2) ? (int32_t) it.by() : 0;
    const float *      x_row    = nullptr;
    int32_t *          xq_row   = nullptr;
    float *            sc_out   = nullptr;
    int32_t *          sm_out   = nullptr;
    q4_fitq_slice_desc d{};
    if (!q4k_fitq_amd_rot_resolve(a, row_idx, tile_col, x_row, xq_row, sc_out, sm_out, d)) {
        if (xq_row != nullptr) {
            constexpr int k4 = K_FIXED >> 2;
            for (int i = it.tid(); i < k4; i += NT) {
                xq_row[i] = 0;
            }
            if (it.tid() == 0) {
                *sc_out = 0.0f;
                *sm_out = 0;
            }
        }
        return;
    }
    q4k_fitq_amd_rot_wide_row<K_FIXED>(it, it.tid(), q4_warp_id(it), (int) q4_lane(it), s, red_f, x_row, d, xq_row, 0,
                                       K_FIXED >> 2, sc_out, sm_out);
}

#endif  // Q4_GPU_HIP && !Q4_GPU_EMU
