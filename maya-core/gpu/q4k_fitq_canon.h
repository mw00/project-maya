// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_canon.h - portable exact canonical GPU kernels for FITQ 1.0 matrices (packed t2..t6 and plain8):
//   - input permutation, sign flips, and orthonormal Sylvester Walsh-Hadamard transform (rot_in = 1..4096)
//   - 16x16 trellis tile decode and 16-lane canonical FP32 dot product (q4x_fma + q4_sum16)
//   - fused inverse output Walsh-Hadamard transform (rot_out = 1..128), output signs, rows_map, and epilogue
//   - 2-D dense (T = 1..N), gathered columns (cols), grouped MoE prefill (tiles), and per-slot MoE (moe_up / moe_down)
//
// Portability & repeatability:
//   - Written solely against q4_gpu.h (q4_item, q4_sync, q4_sum16, q4_f16_to_f32, q4x_fma, q4x_silu).
//   - Independent of Q4_WARP (identical bits at w16, w32, w64 across CUDA, HIP, SYCL, and CPU emulation) and
//     independent of batch size T (identical bits across T = 1 decode, T <= 8 verify, and T > 8 prompt chunks).
//   - Bit-identical to CPU canonical fitq_matmul_f32 in maya-core/q4_fitq.cpp.
//   - Launch planners size token chunks and grids from q4_gpu_caps (no architecture-name checks, no fixed grids).

#pragma once

#include "q4_gpu.h"
#include "q4a_mm.h"
#include "q4a_moe.h"

#include "../q4_gguf.h"

#include <cstdint>

// ----------------------------------------------------------------------------------------------------------------
// FITQ 1.0 trellis code parameters & device tile decoder (zero lookup tables, pure integer arithmetic)

// Number of u32 words per 16x16 tile for packed code 0..6 (t2..t6); 0 for plain8 (-1).
Q4_HD int q4k_fitq_tile_words(int8_t code) {
    switch (code) {
        case 0: return 16;  // t2
        case 1: return 20;  // t2p5
        case 2: return 24;  // t3
        case 3: return 28;  // t3p5
        case 4: return 32;  // t4
        case 5: return 40;  // t5
        case 6: return 48;  // t6
        default: return 0;
    }
}

// Exact bit-identical IEEE-754 float for 1 / sqrt(block), where block is a power of two >= 1.
// Uses exponent scaling of 1.0f (even log2) or 1/sqrt(2) = 0x3f3504f3u (odd log2) to avoid cross-platform sqrtf ULP drift.
Q4_HD float q4k_fitq_inv_sqrt_pow2(int32_t block) {
    int32_t p = 0;
    int32_t b = block;
    while (b > 1) {
        b >>= 1;
        ++p;
    }
    const uint32_t base = (p & 1) ? 0x3f3504f3u : 0x3f800000u;
    const uint32_t bits = base - ((uint32_t) (p >> 1) << 23);
#if defined(Q4_DEVICE_PASS)
    return q4_as_f32(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

Q4_DEV uint32_t q4k_fitq_extract_msb(const uint32_t * w, int32_t start, int32_t count) {
    const int32_t  wi   = start >> 5;
    const int32_t  bo   = start & 31;
    const uint64_t hi   = (uint64_t) w[wi];
    const uint64_t lo   = (bo + count > 32) ? (uint64_t) w[wi + 1] : 0ull;
    const uint64_t pair = (hi << 32) | lo;
    const uint32_t mask = count == 32 ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return (uint32_t) ((pair >> (64 - bo - count)) & (uint64_t) mask);
}

Q4_DEV uint32_t q4k_fitq_circular_window(const uint32_t * w, int32_t total_bits, int32_t end_bit, int32_t L) {
    if (end_bit >= L) {
        return q4k_fitq_extract_msb(w, end_bit - L, L);
    }
    const int32_t  wrap = L - end_bit;
    const uint32_t hi   = q4k_fitq_extract_msb(w, total_bits - wrap, wrap);
    const uint32_t lo   = q4k_fitq_extract_msb(w, 0, end_bit);
    return (hi << end_bit) | lo;
}

Q4_DEV uint32_t q4k_fitq_syav_k(int32_t ph) {
    switch (ph & 3) {
        case 0: return 0x229C08B7u;
        case 1: return 0x1721C301u;
        case 2: return 0x1CBE79B1u;
        default: return 0xEF93FDEDu;
    }
}

Q4_DEV uint32_t q4k_fitq_split_k0(int32_t ph) {
    switch (ph & 3) {
        case 0: return 0xA4B0A0D3u;
        case 1: return 0x56A38BFBu;
        case 2: return 0x67BC822Du;
        default: return 0xED744423u;
    }
}

Q4_DEV uint32_t q4k_fitq_split_k1(int32_t ph) {
    switch (ph & 3) {
        case 0: return 0xCA260199u;
        case 1: return 0xE0A3BAE7u;
        case 2: return 0x30541CA5u;
        default: return 0x6764AA37u;
    }
}

Q4_DEV uint32_t q4k_fitq_split_fine(const uint32_t * wf, int32_t t, int32_t fine_bits) {
    if (fine_bits == 2) {
        return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (fine_bits == 4) {
        return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    }
    // fine_bits == 3: 8 steps packed into 3 u32 words
    const int32_t  g  = t >> 3;
    const int32_t  s  = t & 7;
    const uint32_t u0 = wf[3 * g + 0];
    const uint32_t u1 = wf[3 * g + 1];
    const uint32_t u2 = wf[3 * g + 2];
    switch (s) {
        case 0: return u0 & 0x07070707u;
        case 1: return (u0 >> 3) & 0x07070707u;
        case 2: return u1 & 0x07070707u;
        case 3: return (u1 >> 3) & 0x07070707u;
        case 4: return u2 & 0x07070707u;
        case 5: return (u2 >> 3) & 0x07070707u;
        case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
}

// Decodes step t (0..63) of a 16x16 FITQ tile into four packed uint8_t values (little-endian: byte b = col 4*(t&3)+b).
Q4_DEV uint32_t q4k_fitq_decode_step(int8_t code, const uint32_t * w, int32_t t) {
    if (code <= 2) {
        // Monolithic SyAv: t2 (kS=8), t2p5 (kS=10), t3 (kS=12)
        const int32_t  kS         = 8 + 2 * (int32_t) code;
        const int32_t  total_bits = 64 * kS;
        const uint32_t x          = q4k_fitq_circular_window(w, total_bits, (t + 1) * kS, 32);
        const uint32_t p          = x * q4k_fitq_syav_k(t);
        return (p & 0x87878787u) * 0x11u + p;
    }
    if (code == 3) {
        // t3p5: Q2 coarse (L=24, kS_c=6, 12 coarse words) + 2-bit fine
        const uint32_t x  = q4k_fitq_circular_window(w, 384, (t + 1) * 6, 24);
        const uint32_t a  = x * q4k_fitq_split_k0(t);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t fv = q4k_fitq_split_fine(w + 12, t, 2);
        return cv + 4u * fv;
    }
    // t4 (code=4), t5 (code=5), t6 (code=6): Q3 coarse (L=32, kS_c=8, 16 coarse words) + fine
    const uint32_t x  = q4k_fitq_circular_window(w, 512, (t + 1) * 8, 32);
    const uint32_t a  = x * q4k_fitq_split_k0(t);
    const uint32_t b  = x * q4k_fitq_split_k1(t);
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    if (code == 4) {
        const uint32_t fv = q4k_fitq_split_fine(w + 16, t, 2);
        return cv + 4u * fv;
    }
    if (code == 5) {
        const uint32_t fv = q4k_fitq_split_fine(w + 16, t, 3);
        return 4u * cv + 7u * fv;
    }
    const uint32_t fv = q4k_fitq_split_fine(w + 16, t, 4);
    return 4u * cv + 3u * fv;
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel argument structs (plain POD, passed by value to CUDA / HIP / SYCL / EMU kernels)

constexpr int q4k_fitq_nt = 256;  // work-group size: 16 groups of 16 lanes (multiple of 64, <= Q4_NT_MAX)

struct q4a_fitq_rot {
    const float *              x         = nullptr;
    float *                    y         = nullptr;
    const q4_fitq_slice_desc * fitq      = nullptr;
    const int32_t *            cols      = nullptr;  // optional gather indices for 2-D or grouped tiles
    const int32_t *            tiles     = nullptr;  // optional grouped tiles [n_tiles][3] = {expert, c0, nc}
    const int32_t *            sel       = nullptr;  // optional per-slot expert ids [T][lsel]
    int32_t                    K         = 0;
    int32_t                    ldx       = 0;
    int32_t                    T         = 0;        // rows to rotate (2-D or per-slot)
    int32_t                    t0        = 0;        // starting row / token / tile offset
    int32_t                    k0        = 0;        // per-slot stride in x (0 = row t reads x[t/k_il], >0 = x[(t0+t)*k0+j])
    int32_t                    k_il      = 0;        // active experts per token (per-slot MoE)
    int32_t                    lsel      = 0;        // stride of sel
    int32_t                    rot_in    = 1;        // power of 2 dividing K
    int32_t                    sub_rot   = 0;        // 0 = full rot_in in SMEM; >0 && <rot_in = partial SMEM FWHT (no scale)
    int32_t                    mode      = 0;        // 0 = 2-D/shared, 1 = per-slot MoE, 2 = grouped MoE tiles
    int32_t                    max_experts = 0;      // mode 2: expert table length bound
    int32_t                    total_cols  = 0;      // mode 0/2: logical/gathered row bound (a.mm.T)
    int32_t                    max_nc      = 64;     // mode 2: per-tile column workspace bound
};

Q4_HD bool q4k_fitq_tile_valid(int32_t e, int32_t c0, int32_t nc, int32_t max_experts, int32_t total_cols,
                               int32_t max_nc) {
    return e >= 0 && max_experts > 0 && e < max_experts && c0 >= 0 && nc > 0 && nc <= max_nc && total_cols > 0 &&
           static_cast<int64_t>(c0) + static_cast<int64_t>(nc) <= static_cast<int64_t>(total_cols);
}

struct q4a_fitq_fwht_stage {
    float * y        = nullptr;  // [n_rows][K] in-place rotated buffer
    int32_t n_rows   = 0;
    int32_t K        = 0;
    int32_t rot_in   = 1;        // full rotation block width (power of 2)
    int32_t h        = 1;        // butterfly stride (power of 2, sub_rot <= h < rot_in)
    float   scale    = 1.0f;     // 1.0f on intermediate stages, inv_sqrt(rot_in) on final stage
};

struct q4a_fitq_mm {
    q4a_mm        mm{};
    const float * xrot     = nullptr;  // rotated activations [T_chunk][K] or [bt*64][K]
    int32_t       t_off    = 0;        // starting token offset in mm (mode 0) or starting tile offset (mode 1)
    int32_t       t_count  = 0;        // tokens in this chunk (mode 0) or tiles in this batch (mode 1)
    int32_t       blk_rows = 16;       // max(rot_out, 16)
    int32_t       grouped  = 0;        // 0 = 2-D, 1 = grouped MoE tiles
};

struct q4a_fitq_moe_mat {
    q4_wdesc        w{};
    const float *   xrot      = nullptr;  // [T_chunk][K] if shared_x else [T_chunk * k_il][K]
    float *         y         = nullptr;  // [T_chunk * k_il][ldy]
    const int32_t * sel       = nullptr;  // [T][lsel]
    int32_t         t0        = 0;        // starting token
    int32_t         t_chunk   = 0;        // tokens in this chunk
    int32_t         k_il      = 0;
    int32_t         lsel      = 0;
    int32_t         ldy       = 0;
    int32_t         blk_rows  = 16;       // max(rot_out, 16)
    int32_t         shared_x  = 0;        // 1: slot (t, j) reads xrot[t]; 0: reads xrot[t * k_il + j]
};

struct q4a_fitq_moe_post {
    const float *           src      = nullptr;  // gu_tmp [T_chunk*k_il][2*n_ff] or down_tmp [T_chunk*k_il][E]
    const float *           lane     = nullptr;  // non-resident fallback rows [T*k0][ldlane] (down combine only)
    const float *           sh       = nullptr;  // shared expert output [T][ldh] (down combine only)
    const float *           wts      = nullptr;  // routing weights [T][lwt] (down combine only)
    float *                 dst      = nullptr;  // act [T*k0][lda] (swiglu) or out [T][ldo] (down combine)
    const uint8_t * const * experts  = nullptr;  // expert pointer table (nullptr entry = non-resident)
    const int32_t *         sel      = nullptr;  // [T][lsel]
    int32_t                 t0       = 0;
    int32_t                 t_chunk  = 0;
    int32_t                 k0       = 0;
    int32_t                 k_il     = 0;
    int32_t                 lsel     = 0;
    int32_t                 lwt      = 0;
    int32_t                 ldsrc    = 0;
    int32_t                 ldlane   = 0;
    int32_t                 ldh      = 0;
    int32_t                 lddst    = 0;
    int32_t                 n        = 0;        // n_ff (swiglu) or n_embd (down combine)
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    const float *           hc_inj   = nullptr;  // HIP-only fused HC combine: dst=res[T][4*n], lddst=4*n
#endif
};

// ----------------------------------------------------------------------------------------------------------------
// Host-side LDS and caps-driven launch planners (zero arch-name checks, zero fixed grids)

Q4_HD size_t q4k_fitq_align16(size_t n) {
    return (n + 15u) & ~(size_t) 15u;
}

Q4_HD size_t q4k_fitq_rot_lds(int32_t rot_in) {
    return rot_in > 1 ? q4k_fitq_align16((size_t) rot_in * sizeof(float)) : 0u;
}

// Largest power-of-two sub-block <= rot_in whose float workspace fits inside blk_smem bytes.
Q4_HD int32_t q4k_fitq_max_smem_rot(int32_t rot_in, size_t blk_smem) {
    if (rot_in <= 1) {
        return 1;
    }
    int32_t sub = rot_in;
    while (sub > 256 && q4k_fitq_rot_lds(sub) > blk_smem) {
        sub >>= 1;
    }
    return sub;
}

Q4_HD size_t q4k_fitq_mm_lds(int32_t tc, int32_t blk_rows) {
    return q4k_fitq_align16((size_t) (16 * 48) * sizeof(uint32_t)) +
           q4k_fitq_align16((size_t) tc * 256u * sizeof(float)) +
           q4k_fitq_align16((size_t) tc * (size_t) blk_rows * sizeof(float));
}

// Picks canonical token-chunk TC in {1, 2, 4, 8} from matrix geometry and q4_gpu_caps.
// Because every (row, token) uses the exact same 16-lane reduction regardless of TC, this never alters output bits.
inline int32_t q4k_fitq_pick_tc(int32_t n_blocks, int32_t T, int32_t blk_rows, const q4_gpu_caps * caps) {
    const size_t smem_lim = (caps != nullptr && caps->smem_per_block > 0 && caps->smem_per_block < Q4_LDS_MAX)
                                ? caps->smem_per_block
                                : (size_t) Q4_LDS_MAX;
    const int    eff_cu   = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    int32_t      tc       = 8;
    if (T <= 1) {
        tc = 1;
    } else if (T <= 2) {
        tc = (n_blocks >= eff_cu) ? 2 : 1;
    } else if (T <= 4) {
        tc = (n_blocks >= eff_cu) ? 4 : (n_blocks * 2 >= eff_cu ? 2 : 1);
    } else if (T <= 8) {
        tc = (n_blocks >= eff_cu) ? 8 : (n_blocks * 2 >= eff_cu ? 4 : (n_blocks * 4 >= eff_cu ? 2 : 1));
    } else {
        // Prefill (T > 8): prefer TC = 8 for weight reuse if enough CTAs fill >= 2 * eff_cu, else TC = 4.
        const int64_t ctas8 = (int64_t) n_blocks * (int64_t) ((T + 7) / 8);
        tc                  = ctas8 >= (int64_t) (2 * eff_cu) ? 8 : 4;
    }
    while (tc > 1 && q4k_fitq_mm_lds(tc, blk_rows) > smem_lim) {
        tc >>= 1;
    }
    return tc;
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 1: Exact input rotation (optional in_perm -> in_signs -> orthonormal Sylvester FWHT)

template <int NT>
Q4_DEV void q4k_fitq_rot_one(const q4_item & it, float * s, const float * x_row, float * y_row,
                             const q4_fitq_slice_desc & d, int32_t K, int32_t blk_idx, int32_t sub_rot) {
    const int tid    = it.tid();
    const int rot_in = d.rot_in > 1 ? d.rot_in : 1;
    if (rot_in <= 1) {
        const int base = blk_idx * NT;
        const int i    = base + tid;
        if (i < K) {
            const int col = d.in_perm != nullptr ? d.in_perm[i] : i;
            y_row[i]      = x_row[col];
        }
        return;
    }
    const int blk_w = (sub_rot > 0 && sub_rot < rot_in) ? sub_rot : rot_in;
    const int base  = blk_idx * blk_w;
    for (int i = tid; i < blk_w; i += NT) {
        const int col = d.in_perm != nullptr ? d.in_perm[base + i] : (base + i);
        float     v   = x_row[col];
        if (d.in_signs != nullptr) {
            const uint32_t sw = d.in_signs[(base + i) >> 5];
            if ((sw >> ((base + i) & 31)) & 1u) {
                v = -v;
            }
        }
        s[i] = v;
    }
    const int half = blk_w >> 1;
    for (int h = 1; h < blk_w; h <<= 1) {
        q4_sync(it);
        for (int p = tid; p < half; p += NT) {
            const int   lo = p & (h - 1);
            const int   i0 = ((p - lo) << 1) + lo;
            const int   i1 = i0 + h;
            const float u  = s[i0];
            const float v  = s[i1];
            s[i0]          = u + v;
            s[i1]          = u - v;
        }
    }
    q4_sync(it);
    if (blk_w == rot_in) {
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(rot_in);
        for (int i = tid; i < blk_w; i += NT) {
            y_row[base + i] = s[i] * inv_sqrt;
        }
    } else {
        for (int i = tid; i < blk_w; i += NT) {
            y_row[base + i] = s[i];
        }
    }
}

// Global-memory continuation butterfly stage for arbitrary power-of-2 rot_in exceeding per-block SMEM.
// Grid: (ceil((K/2)/NT), n_rows). Bit-identical Sylvester butterfly order to q4k_fitq_rot_one and CPU fitq_fwht_f32.
template <int NT>
Q4_DEV void q4k_fitq_fwht_stage_global(const q4_item & it, const q4a_fitq_fwht_stage & a) {
    const int r = it.by();
    if (r >= a.n_rows) {
        return;
    }
    const int half_k = a.K >> 1;
    const int p      = it.bx() * NT + it.tid();
    if (p >= half_k) {
        return;
    }
    const int     h      = a.h;
    const int     half_b = a.rot_in >> 1;
    const int     bi     = p / half_b;
    const int     q      = p - bi * half_b;
    const int     lo     = q & (h - 1);
    const int     i0     = bi * a.rot_in + ((q - lo) << 1) + lo;
    const int     i1     = i0 + h;
    float * const row    = a.y + (int64_t) r * a.K;
    const float   u      = row[i0];
    const float   v      = row[i1];
    if (a.scale != 1.0f) {
        row[i0] = (u + v) * a.scale;
        row[i1] = (u - v) * a.scale;
    } else {
        row[i0] = u + v;
        row[i1] = u - v;
    }
}

template <int NT>
Q4_DEV void q4k_fitq_rot_in(const q4_item & it, unsigned char * lds, const q4a_fitq_rot & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_fitq_rot_in: NT must be a multiple of 64, <= Q4_NT_MAX");
    const int     blk_w   = (a.sub_rot > 0 && a.sub_rot < a.rot_in) ? a.sub_rot : a.rot_in;
    float * const s       = blk_w > 1 ? q4_lds_take<float>(lds, (size_t) blk_w) : nullptr;
    const int     blk_idx = it.by();
    if (a.mode == 0) {
        // 2-D dense or shared-input MoE: bx = row index in [0, a.T)
        const int r = it.bx();
        if (r < 0 || r >= a.T) {
            return;
        }
        const int  row_pos = a.t0 + r;
        const bool pos_ok  = (a.total_cols > 0 && row_pos >= 0 && row_pos < a.total_cols);
        const int  src_idx = pos_ok ? (a.cols != nullptr ? a.cols[row_pos] : row_pos) : -1;
        float *    y_row   = a.y + (int64_t) r * a.K;
        if (src_idx < 0 || src_idx >= a.total_cols) {
            for (int i = it.tid(); i < a.K; i += NT) {
                y_row[i] = 0.0f;
            }
            return;
        }
        const float * x_row = a.x + (int64_t) src_idx * a.ldx;
        q4k_fitq_rot_one<NT>(it, s, x_row, y_row, a.fitq[0], a.K, blk_idx, a.sub_rot);
        return;
    }
    if (a.mode == 1) {
        // Per-slot MoE: bx = slot index in [0, a.T * a.k_il)
        const int slot = it.bx();
        if (slot >= a.T * a.k_il) {
            return;
        }
        const int     lt = slot / a.k_il;
        const int     j  = slot - lt * a.k_il;
        const int     t  = a.t0 + lt;
        const int     e  = a.sel[(int64_t) t * a.lsel + j];
        const int     xr = a.k0 > 0 ? (t * a.k0 + j) : t;
        const float * x_row = a.x + (int64_t) xr * a.ldx;
        float *       y_row = a.y + (int64_t) slot * a.K;
        q4k_fitq_rot_one<NT>(it, s, x_row, y_row, a.fitq[e], a.K, blk_idx, a.sub_rot);
        return;
    }
    // Mode 2: Grouped MoE tiles: bx = local tile index in [0, a.T), loop over nc <= max_nc columns in tile
    const int lti = it.bx();
    if (lti >= a.T) {
        return;
    }
    const int ti     = a.t0 + lti;
    const int e      = a.tiles[3 * ti + 0];
    const int c0     = a.tiles[3 * ti + 1];
    const int nc     = a.tiles[3 * ti + 2];
    const int max_nc = (a.max_nc > 0) ? a.max_nc : 64;
    if (!q4k_fitq_tile_valid(e, c0, nc, a.max_experts, a.total_cols, max_nc)) {
        return;
    }
    const q4_fitq_slice_desc d = a.fitq[e];
    for (int j = 0; j < nc; ++j) {
        const int src_col = a.cols != nullptr ? a.cols[c0 + j] : (c0 + j);
        float *   y_row   = a.y + (int64_t) (lti * max_nc + j) * a.K;
        if (src_col < 0 || src_col >= a.total_cols) {
            for (int i = it.tid(); i < a.K; i += NT) {
                y_row[i] = 0.0f;
            }
            q4_sync(it);
            continue;
        }
        const float * x_row = a.x + (int64_t) src_col * a.ldx;
        q4k_fitq_rot_one<NT>(it, s, x_row, y_row, d, a.K, blk_idx, a.sub_rot);
        q4_sync(it);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 2 + 3: Exact canonical 16-lane dot product + fused inverse output FWHT + output signs

Q4_DEV void q4k_fitq_store_epi(const q4a_mm & a, int r, int t, float v, bool contig_y = false) {
    if (t < 0 || t >= a.T) {
        return;
    }
    const int ct = (!contig_y && a.cols != nullptr) ? a.cols[t] : t;
    if (ct < 0 || ct >= a.T) {
        return;
    }
    if (a.epi == q4_epi_bf16) {
        reinterpret_cast<uint16_t *>(a.y)[(int64_t) ct * a.ldy + r] = q4_f32_to_bf16(v);
        return;
    }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (a.epi == q4_epi_hc_combine) {
        const int32_t E     = a.n_lo;
        const float * inj   = a.col_scale + (int64_t) ct * 4;
        float *       res_t = a.y + (int64_t) ct * a.ldy + r;
        Q4_UNROLL for (int s = 0; s < 4; ++s) {
            const float winj       = 2.0f * q4x_sigmoid(inj[s]);
            res_t[(int64_t) s * E] = v * winj + res_t[(int64_t) s * E];
        }
        return;
    }
#endif
    if (a.epi == q4_epi_scale) {
        v = v * a.alpha;
    } else if (a.epi == q4_epi_col) {
        v = v * a.col_scale[t];
    } else if (a.epi == q4_epi_scale_silu_lo) {
        v = v * a.alpha;
        if (r < a.n_lo) {
            v = q4x_silu(v);
        } else if (a.y2 != nullptr) {
            a.y2[(int64_t) ct * a.ldy2 + (r - a.n_lo)] = v;
            return;
        }
    }
    a.y[(int64_t) ct * a.ldy + r] = v;
}

// Vectorized 4-row FP32 store (128-bit aligned float4 store when aligned; bit-identical scalar fallback).
Q4_DEV void q4k_fitq_store_epi4_f32(const q4a_mm & a, int r0, int t, float v0, float v1, float v2, float v3,
                                    bool contig_y = false) {
    if (t < 0 || t >= a.T) {
        return;
    }
    const int ct = (!contig_y && a.cols != nullptr) ? a.cols[t] : t;
    if (ct < 0 || ct >= a.T) {
        return;
    }
    if (a.epi == q4_epi_scale) {
        v0 = v0 * a.alpha;
        v1 = v1 * a.alpha;
        v2 = v2 * a.alpha;
        v3 = v3 * a.alpha;
    } else if (a.epi == q4_epi_col) {
        const float cs = a.col_scale[t];
        v0             = v0 * cs;
        v1             = v1 * cs;
        v2             = v2 * cs;
        v3             = v3 * cs;
    }
    float * dst = a.y + (int64_t) ct * a.ldy + r0;
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    if ((((uintptr_t) dst) & 15u) == 0u) {
        *reinterpret_cast<float4 *>(dst) = make_float4(v0, v1, v2, v3);
        return;
    }
#elif defined(Q4_GPU_SYCL)
    if ((((uintptr_t) dst) & 15u) == 0u) {
        *reinterpret_cast<sycl::float4 *>(dst) = sycl::float4{v0, v1, v2, v3};
        return;
    }
#endif
    dst[0] = v0;
    dst[1] = v1;
    dst[2] = v2;
    dst[3] = v3;
}

// Vectorized 4-row compact BF16 store (64-bit aligned uint2 store when aligned; bit-identical scalar fallback).
Q4_DEV void q4k_fitq_store_epi4_bf16(const q4a_mm & a, int r0, int t, float v0, float v1, float v2, float v3,
                                     bool contig_y = false) {
    if (t < 0 || t >= a.T) {
        return;
    }
    const int      ct  = (!contig_y && a.cols != nullptr) ? a.cols[t] : t;
    if (ct < 0 || ct >= a.T) {
        return;
    }
    uint16_t *     dst = reinterpret_cast<uint16_t *>(a.y) + (int64_t) ct * a.ldy + r0;
    const uint32_t p0  = (uint32_t) q4_f32_to_bf16(v0) | ((uint32_t) q4_f32_to_bf16(v1) << 16);
    const uint32_t p1  = (uint32_t) q4_f32_to_bf16(v2) | ((uint32_t) q4_f32_to_bf16(v3) << 16);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if ((((uintptr_t) dst) & 7u) == 0u) {
        if (contig_y) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(p0), "r"(p1) : "memory");
        } else {
            *reinterpret_cast<uint2 *>(dst) = make_uint2(p0, p1);
        }
        return;
    }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if ((((uintptr_t) dst) & 7u) == 0u) {
        *reinterpret_cast<uint2 *>(dst) = make_uint2(p0, p1);
        return;
    }
#elif defined(Q4_GPU_SYCL)
    if ((((uintptr_t) dst) & 7u) == 0u) {
        *reinterpret_cast<sycl::uint2 *>(dst) = sycl::uint2{p0, p1};
        return;
    }
#endif
    dst[0] = (uint16_t) (p0 & 0xFFFFu);
    dst[1] = (uint16_t) (p0 >> 16);
    dst[2] = (uint16_t) (p1 & 0xFFFFu);
    dst[3] = (uint16_t) (p1 >> 16);
}

// Computes one output block [log_r0 .. log_r0 + blk_rows) for tc_n <= TC rotated input rows starting at xrot_base
// (stride K) into y_lds[0..tc_n-1][0..blk_rows-1], with exact inverse output FWHT and out_signs already applied.
template <int NT, int TC>
Q4_DEV void q4k_fitq_block_canon(const q4_item & it, unsigned char * lds, const uint8_t * base_ptr,
                                 const q4_fitq_slice_desc & d, int32_t K, int32_t log_r0, int32_t blk_rows,
                                 const float * xrot_base, int32_t tc_n, float *& out_y_lds) {
    static_assert(NT == 256, "q4k_fitq_block_canon: requires NT == 256 (16 rows x 16 canonical lanes)");
    uint32_t * const tile_lds = q4_lds_take<uint32_t>(lds, 16u * 48u);
    float * const    x_lds    = q4_lds_take<float>(lds, (size_t) TC * 256u);
    float * const    y_lds    = q4_lds_take<float>(lds, (size_t) TC * (size_t) blk_rows);
    out_y_lds                 = y_lds;

    const int tid = it.tid();
    const int rr  = q4_group16(it);  // 0..15: row inside 16-row strip
    const int s   = q4_lane16(it);   // 0..15: canonical K-tile lane

    int raw_r0 = log_r0;
    if (d.rows_map != nullptr && d.row_block > 0) {
        const int lb  = log_r0 / d.row_block;
        const int sub = log_r0 - lb * d.row_block;
        raw_r0        = d.rows_map[lb] * d.row_block + sub;
    }

    const uint8_t * const  streams   = base_ptr + d.off_streams;
    const uint16_t * const s_row     = reinterpret_cast<const uint16_t *>(base_ptr + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base_ptr + d.off_out_signs) : nullptr;

    const int   tiles_k  = K >> 4;
    const bool  is_plain = (d.code < 0);
    const int   W        = is_plain ? 0 : q4k_fitq_tile_words(d.code);
    const float centre   = is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f));
    const float unit     = is_plain ? 1.0f : d.unit;

    for (int r_off = 0; r_off < blk_rows; r_off += 16) {
        const int   raw_row = raw_r0 + r_off;
        const float sr      = q4_f16_to_f32(s_row[raw_row + rr]);

        float acc[TC];
        Q4_UNROLL
        for (int ti = 0; ti < TC; ++ti) {
            acc[ti] = 0.0f;
        }

        for (int k_base = 0; k_base < tiles_k; k_base += 16) {
            const int nt_slab = (tiles_k - k_base) < 16 ? (tiles_k - k_base) : 16;
            const int c_slab  = nt_slab << 4;

            if (tid < c_slab) {
                const int c = (k_base << 4) + tid;
                for (int ti = 0; ti < tc_n; ++ti) {
                    x_lds[ti * 256 + tid] = xrot_base[(int64_t) ti * K + c];
                }
            }
            if (!is_plain) {
                const uint64_t         tile0    = (uint64_t) (raw_row >> 4) * (uint64_t) tiles_k + (uint64_t) k_base;
                const uint32_t * const slab_ptr = reinterpret_cast<const uint32_t *>(streams + tile0 * (uint64_t) W * 4ull);
                const int              n_words  = nt_slab * W;
                for (int wi = tid; wi < n_words; wi += NT) {
                    tile_lds[wi] = slab_ptr[wi];
                }
            }
            q4_sync(it);

            if (s < nt_slab) {
                if (is_plain) {
                    const uint8_t * const urow =
                        streams + (uint64_t) (raw_row + rr) * (uint64_t) K + (uint64_t) ((k_base + s) << 4);
                    Q4_UNROLL
                    for (int cc = 0; cc < 16; ++cc) {
                        const float wv = sr * (float) ((int32_t) urow[cc] - 128);
                        const int   xc = (s << 4) + cc;
                        Q4_UNROLL
                        for (int ti = 0; ti < TC; ++ti) {
                            if (ti < tc_n) {
                                acc[ti] = q4x_fma(wv, x_lds[ti * 256 + xc], acc[ti]);
                            }
                        }
                    }
                } else {
                    const uint32_t * const tw = tile_lds + s * W;
                    Q4_UNROLL
                    for (int st = 0; st < 4; ++st) {
                        const uint32_t q4 = q4k_fitq_decode_step(d.code, tw, (rr << 2) | st);
                        Q4_UNROLL
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t q  = (q4 >> (b << 3)) & 0xFFu;
                            const float    wv = (((float) q - centre) * unit) * sr;
                            const int      xc = (s << 4) + (st << 2) + b;
                            Q4_UNROLL
                            for (int ti = 0; ti < TC; ++ti) {
                                if (ti < tc_n) {
                                    acc[ti] = q4x_fma(wv, x_lds[ti * 256 + xc], acc[ti]);
                                }
                            }
                        }
                    }
                }
            }
            q4_sync(it);
        }

        // Canonical 16-lane butterfly reduction (rule R5: every lane participates)
        Q4_UNROLL
        for (int ti = 0; ti < TC; ++ti) {
            const float sum = q4_sum16(it, acc[ti]);
            if (s == 0 && ti < tc_n) {
                y_lds[ti * blk_rows + r_off + rr] = sum;
            }
        }
    }

    q4_sync(it);

    // Inverse output rotation: Sylvester FWHT of size rot_out, scale, then out_signs
    if (d.rot_out > 1) {
        const int half_b      = blk_rows >> 1;
        const int total_pairs = tc_n * half_b;
        for (int h = 1; h < d.rot_out; h <<= 1) {
            for (int p = tid; p < total_pairs; p += NT) {
                const int   ti = p / half_b;
                const int   q  = p - ti * half_b;
                const int   lo = q & (h - 1);
                const int   i0 = ((q - lo) << 1) + lo;
                const int   i1 = i0 + h;
                float *     yb = y_lds + ti * blk_rows;
                const float u  = yb[i0];
                const float v  = yb[i1];
                yb[i0]         = u + v;
                yb[i1]         = u - v;
            }
            q4_sync(it);
        }
        const float inv_sqrt   = q4k_fitq_inv_sqrt_pow2(d.rot_out);
        const int   total_vals = tc_n * blk_rows;
        for (int idx = tid; idx < total_vals; idx += NT) {
            const int ti = idx / blk_rows;
            const int r  = idx - ti * blk_rows;
            float     v  = y_lds[idx] * inv_sqrt;
            if (out_signs != nullptr) {
                const int      b  = raw_r0 + r;
                const uint32_t sw = out_signs[b >> 5];
                if ((sw >> (b & 31)) & 1u) {
                    v = -v;
                }
            }
            y_lds[idx] = v;
        }
        q4_sync(it);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel bodies: 2-D / grouped mm, per-slot MoE matmul, MoE swiglu & down-combine

template <int NT, int TC>
Q4_DEV void q4k_fitq_mm_canon(const q4_item & it, unsigned char * lds, const q4a_fitq_mm & a) {
    const int log_r0 = it.bx() * a.blk_rows;
    if (log_r0 >= a.mm.w.n_out) {
        return;
    }
    const int K = a.mm.w.n_in;

    const uint8_t *            base       = nullptr;
    const q4_fitq_slice_desc * dp         = nullptr;
    int                        nc         = 0;
    int                        col_base   = 0;
    int64_t                    xrot_start = 0;

    if (a.grouped == 0) {
        const int local_t0 = it.by() * TC;
        if (local_t0 >= a.t_count) {
            return;
        }
        base = a.mm.w.data;
        if (base == nullptr) {
            return;
        }
        dp         = &a.mm.w.fitq[0];
        nc         = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
        col_base   = a.t_off + local_t0;
        xrot_start = (int64_t) local_t0 * K;
    } else {
        const int lti = it.by();
        if (lti >= a.t_count) {
            return;
        }
        const int ti = a.t_off + lti;
        const int e  = a.mm.tiles[3 * ti + 0];
        col_base     = a.mm.tiles[3 * ti + 1];
        nc           = a.mm.tiles[3 * ti + 2];
        if (!q4k_fitq_tile_valid(e, col_base, nc, a.mm.max_experts, a.mm.T, 64)) {
            return;
        }
        base = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        if (base == nullptr) {
            return;
        }
        dp         = &a.mm.w.fitq[e];
        xrot_start = (int64_t) (lti * 64) * K;
    }

    for (int j0 = 0; j0 < nc; j0 += TC) {
        const int tc_n  = (nc - j0) < TC ? (nc - j0) : TC;
        float *   y_lds = nullptr;
        q4k_fitq_block_canon<NT, TC>(it, lds, base, *dp, K, log_r0, a.blk_rows,
                                     a.xrot + xrot_start + (int64_t) j0 * K, tc_n, y_lds);
        const int total = tc_n * a.blk_rows;
        for (int idx = it.tid(); idx < total; idx += NT) {
            const int ti_col = idx / a.blk_rows;
            const int r      = idx - ti_col * a.blk_rows;
            q4k_fitq_store_epi(a.mm, log_r0 + r, col_base + j0 + ti_col, y_lds[idx]);
        }
        if (j0 + TC < nc) {
            q4_sync(it);
        }
    }
}

template <int NT>
Q4_DEV void q4k_fitq_moe_mat_canon(const q4_item & it, unsigned char * lds, const q4a_fitq_moe_mat & a) {
    const int log_r0 = it.bx() * a.blk_rows;
    const int slot   = it.by();
    if (log_r0 >= a.w.n_out || slot >= a.t_chunk * a.k_il) {
        return;
    }
    const int lt = slot / a.k_il;
    const int j  = slot - lt * a.k_il;
    const int t  = a.t0 + lt;
    const int e  = a.sel[(int64_t) t * a.lsel + j];
    const uint8_t * const base = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
    if (base == nullptr) {
        return;
    }
    const q4_fitq_slice_desc d       = a.w.fitq[e];
    const int                K       = a.w.n_in;
    const int                x_index = a.shared_x ? lt : slot;
    float *                  y_lds   = nullptr;
    q4k_fitq_block_canon<NT, 1>(it, lds, base, d, K, log_r0, a.blk_rows, a.xrot + (int64_t) x_index * K, 1, y_lds);
    float * const dst = a.y + (int64_t) slot * a.ldy + log_r0;
    for (int r = it.tid(); r < a.blk_rows; r += NT) {
        dst[r] = y_lds[r];
    }
}

template <int NT>
Q4_DEV void q4k_fitq_moe_swiglu(const q4_item & it, unsigned char * lds, const q4a_fitq_moe_post & a) {
    (void) lds;
    const int r    = it.bx() * NT + it.tid();
    const int slot = it.by();
    if (r >= a.n || slot >= a.t_chunk * a.k_il) {
        return;
    }
    const int lt = slot / a.k_il;
    const int j  = slot - lt * a.k_il;
    const int t  = a.t0 + lt;
    const int e  = a.sel[(int64_t) t * a.lsel + j];
    if (a.experts != nullptr && a.experts[e] == nullptr) {
        return;
    }
    const float * const row = a.src + (int64_t) slot * a.ldsrc;
    const float         g   = row[r];
    const float         u   = row[a.n + r];
    a.dst[(int64_t) (t * a.k0 + j) * a.lddst + r] = q4x_silu(g) * u;
}

template <int NT>
Q4_DEV void q4k_fitq_moe_down_comb(const q4_item & it, unsigned char * lds, const q4a_fitq_moe_post & a) {
    (void) lds;
    const int i  = it.bx() * NT + it.tid();
    const int lt = it.by();
    if (i >= a.n || lt >= a.t_chunk) {
        return;
    }
    const int t   = a.t0 + lt;
    float     acc = 0.0f;
    for (int j = 0; j < a.k_il; ++j) {
        const int   e   = a.sel[(int64_t) t * a.lsel + j];
        const float wt  = a.wts[(int64_t) t * a.lwt + j];
        const bool  res = (a.experts == nullptr || a.experts[e] != nullptr);
        const float val = res ? a.src[(int64_t) (lt * a.k_il + j) * a.ldsrc + i]
                              : a.lane[(int64_t) (t * a.k0 + j) * a.ldlane + i];
        const float p   = val * wt;
        acc             = (j == 0) ? p : (acc + p);
    }
    const float out_v = acc + a.sh[(int64_t) t * a.ldh + i];
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (a.hc_inj != nullptr) {
        const float * inj   = a.hc_inj + (int64_t) t * 4;
        float *       res_t = a.dst + (int64_t) t * a.lddst + i;
        Q4_UNROLL for (int s = 0; s < 4; ++s) {
            const float winj         = 2.0f * q4x_sigmoid(inj[s]);
            res_t[(int64_t) s * a.n] = out_v * winj + res_t[(int64_t) s * a.n];
        }
        return;
    }
#endif
    a.dst[(int64_t) t * a.lddst + i] = out_v;
}
