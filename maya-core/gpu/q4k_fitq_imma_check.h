// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_imma_check.h - FITQ-only per-device start-up self-check for the cc >= 8.0 INT8 IMMA fast path.
// Runs once per capable device when a FITQ model is loaded (never for GGUF) and bit-verifies EVERY dispatchable
// IMMA kernel variant, code-specialised loop, and shape/feature class against an independent host integer reference:
//   - mv<1> dense (mode 0, T <= 8): all 8 codes, ks=1/2/3, >= 5 K-chunks (kc+=4 loop), gz>1, t_off>0, rows_map, cols, odd shape
//   - mv<2> dense (mode 0, T = 9..16): all 8 codes, ks=1/2, >= 5 K-chunks
//   - mv<1> per-slot MoE (mode 1): all 8 codes, shared_x=1 & 0, ks=1 & >1, null expert skip, rows_map, t_off>0, >= 5 K-chunks
//   - group_slots + mv<1> grouped-verify MoE (mode 3): all 8 codes, shared_x=1 & 0, ks=1 & >1, full tile of 8 + >8 overflow, null expert skip, t_off>0
//   - gemm<128, 64> dense (grouped=0): all 8 codes, >= 8 K-chunks (double-buffer reuse), 2 N-tiles (T>64), swizzle wrap (n_slabs>gm), t_off>0, rows_map, odd shape
//   - gemm<128, 64> grouped MoE prefill (grouped=1): all 8 codes, >= 5 K-chunks, t_off>0, empty tile (-1), null expert skip, cols
//   - gemm<256, 128> dense (grouped=0): all 8 codes, >= 8 K-chunks, 2 N-tiles (T>128, full 128 2-pass + col_base>0), swizzle wrap, t_off>0
//   - all 8 selectable power-of-2 rot_out (1, 2, 4, 8, 16, 32, 64, 128) and all 5 epilogue forms (none, scale, col, scale_silu_lo single & y2)
// Tracks every executed variant in imma_selftest_coverage and fails if any dispatchable variant is unexercised.
// Distinguishes temporary allocation failures (not cached process-wide) from verification/runtime failures.

#pragma once

#include "q4k_fitq_imma.h"

#if Q4K_FITQ_IMMA_HOST_ENABLED

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace q4k_imma_chk {

enum class imma_chk_status : int {
    passed          = 0,
    mismatch_or_err = 1,
    alloc_failed    = 2,
};

// Every dispatchable IMMA kernel/mode family (all 7 must execute all 8 codes: 56 kernel x code pairs).
enum imma_cov_kernel : int {
    cov_mv1_dense     = 0,  // imma_mv<1>, mode 0 (dense T <= 8)
    cov_mv2_dense     = 1,  // imma_mv<2>, mode 0 (dense T = 9..16)
    cov_mv1_moe_slot  = 2,  // imma_mv<1>, mode 1 (per-slot MoE decode)
    cov_mv1_moe_group = 3,  // group_slots + imma_mv<1>, mode 3 (grouped-verify MoE)
    cov_gemm64_dense  = 4,  // imma_gemm<128, 64>, grouped == 0 (dense prompt)
    cov_gemm64_group  = 5,  // imma_gemm<128, 64>, grouped == 1 (grouped MoE prefill)
    cov_gemm128_dense = 6,  // imma_gemm<256, 128>, grouped == 0 (wide dense prompt)
    cov_kernel_count  = 7,
};

inline uint8_t imma_cov_code_bit(int8_t code) {
    return (code >= -1 && code <= 6) ? (uint8_t) (1u << (code + 1)) : 0u;
}

inline uint8_t imma_cov_rot_bit(int32_t rot_out) {
    switch (rot_out) {
        case 1:   return 1u << 0;
        case 2:   return 1u << 1;
        case 4:   return 1u << 2;
        case 8:   return 1u << 3;
        case 16:  return 1u << 4;
        case 32:  return 1u << 5;
        case 64:  return 1u << 6;
        case 128: return 1u << 7;
        default:  return 0u;
    }
}

inline uint8_t imma_cov_epi_bit(int32_t epi, bool has_y2) {
    if (epi == q4_epi_none) return 1u << 0;
    if (epi == q4_epi_scale) return 1u << 1;
    if (epi == q4_epi_col) return 1u << 2;
    if (epi == q4_epi_scale_silu_lo) return has_y2 ? (uint8_t) (1u << 4) : (uint8_t) (1u << 3);
    return 0u;
}

constexpr uint8_t imma_cov_all_codes = 0xFFu;  // plain8 (-1) and t2..t6 (0..6)
constexpr uint8_t imma_cov_all_rots  = 0xFFu;  // 1, 2, 4, 8, 16, 32, 64, 128
constexpr uint8_t imma_cov_all_epis  = 0x1Fu;  // none, scale, col, silu_lo(single), silu_lo(y2)

enum imma_cov_feat : uint32_t {
    cov_feat_mv_multi_kchunk   = 1u << 0,   // mv with >= 5 K-chunks in one split (kc += 4 loops >= 2x)
    cov_feat_mv_splitk_dense   = 1u << 1,   // mv mode 0 with ks > 1
    cov_feat_mv_splitk_gt2     = 1u << 2,   // mv with ks >= 3
    cov_feat_mv_splitk_moe1    = 1u << 3,   // mv mode 1 with ks > 1
    cov_feat_mv_splitk_moe3    = 1u << 4,   // mv mode 3 with ks > 1
    cov_feat_mv_multi_ztile    = 1u << 5,   // mv mode 0 with gz > 1 (second token tile)
    cov_feat_mv_t_off          = 1u << 6,   // mv with t_off > 0
    cov_feat_mv_rows_map_dense = 1u << 7,   // mv mode 0 with rows_map
    cov_feat_mv_rows_map_moe   = 1u << 8,   // mv mode 1 with rows_map
    cov_feat_mv_cols           = 1u << 9,   // mv mode 0 with cols scatter
    cov_feat_mv_odd_shape      = 1u << 10,  // mv with K % 64 != 0 and N % 128 != 0
    cov_feat_moe1_shared_x     = 1u << 11,  // mode 1 with shared_x == 1
    cov_feat_moe1_perslot_x    = 1u << 12,  // mode 1 with shared_x == 0
    cov_feat_moe1_null_expert  = 1u << 13,  // mode 1 skipping nullptr expert
    cov_feat_moe3_shared_x     = 1u << 14,  // mode 3 with shared_x == 1
    cov_feat_moe3_perslot_x    = 1u << 15,  // mode 3 with shared_x == 0
    cov_feat_moe3_full8_over8  = 1u << 16,  // mode 3 with expert picked > 8 times (tile of 8 + overflow)
    cov_feat_moe3_null_expert  = 1u << 17,  // mode 3 skipping nullptr expert
    cov_feat_gemm64_8kchunks   = 1u << 18,  // gemm64 with >= 8 K-chunks (double-buffer reuse)
    cov_feat_gemm128_8kchunks  = 1u << 19,  // gemm128 with >= 8 K-chunks (double-buffer reuse)
    cov_feat_gemm64_2ntiles    = 1u << 20,  // gemm64 with >= 2 N-tiles (full 64 tile + col_base > 0)
    cov_feat_gemm128_2ntiles   = 1u << 21,  // gemm128 with >= 2 N-tiles (full 128 2-pass + col_base > 0)
    cov_feat_gemm_t_off        = 1u << 22,  // gemm with t_off > 0
    cov_feat_gemm_swizzle_wrap = 1u << 23,  // gemm with n_slabs > gm
    cov_feat_gemm_rows_map     = 1u << 24,  // gemm with rows_map
    cov_feat_gemm_odd_shape    = 1u << 25,  // gemm with K % 64 != 0 and N % 128 != 0
    cov_feat_gemm_grouped_null  = 1u << 26,  // gemm grouped==1 with empty tile (-1), nullptr expert, t_off > 0
    cov_feat_gemm_grouped_k0div = 1u << 27,  // gemm grouped==1 with k0_div > 1 shared-input MoE prefill
    cov_feat_all_required       = (1u << 28) - 1u,
};

struct imma_selftest_coverage {
    uint8_t  codes[cov_kernel_count] = {};
    uint8_t  rot_out_mask            = 0;
    uint8_t  epi_mask                = 0;
    uint32_t features                = 0;
    uint32_t cases_verified          = 0;

    bool complete(std::string * missing_desc = nullptr) const {
        static const char * k_names[cov_kernel_count] = {
            "mv1_dense", "mv2_dense", "mv1_moe_slot", "mv1_moe_group",
            "gemm64_dense", "gemm64_group", "gemm128_dense",
        };
        for (int k = 0; k < cov_kernel_count; ++k) {
            if (codes[k] != imma_cov_all_codes) {
                if (missing_desc != nullptr) {
                    *missing_desc = std::string("missing codes in ") + k_names[k] +
                                    " (mask=" + std::to_string((unsigned) codes[k]) + ")";
                }
                return false;
            }
        }
        if (rot_out_mask != imma_cov_all_rots) {
            if (missing_desc != nullptr) {
                *missing_desc = "missing rot_out coverage (mask=" + std::to_string((unsigned) rot_out_mask) + ")";
            }
            return false;
        }
        if (epi_mask != imma_cov_all_epis) {
            if (missing_desc != nullptr) {
                *missing_desc = "missing epilogue coverage (mask=" + std::to_string((unsigned) epi_mask) + ")";
            }
            return false;
        }
        if ((features & cov_feat_all_required) != cov_feat_all_required) {
            if (missing_desc != nullptr) {
                *missing_desc = "missing feature coverage (missing bits=" +
                                std::to_string((unsigned) (cov_feat_all_required & ~features)) + ")";
            }
            return false;
        }
        return true;
    }
};

// Deterministic SplitMix64 PRNG (self-contained, zero external dependencies).
inline uint32_t next_u32(uint64_t & st) {
    st += 0x9e3779b97f4a7c15ull;
    uint64_t z = st;
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t) ((z ^ (z >> 31)) & 0xFFFFFFFFull);
}

inline uint16_t f32_to_f16_simple(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    const uint32_t exp = ((u >> 23) & 0xFFu);
    if (exp <= 112u) {
        return 0u;
    }
    const uint32_t he = exp - 112u;
    const uint32_t hm = (u >> 13) & 0x3FFu;
    return (uint16_t) ((he << 10) | hm);
}

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t s = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t e = ((uint32_t) h >> 10) & 0x1Fu;
    const uint32_t m = (uint32_t) h & 0x3FFu;
    uint32_t       u = 0u;
    if (e == 0u) {
        u = s;
    } else if (e == 31u) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4u);
    return out;
}

inline uint32_t host_extract_msb(const uint32_t * w, int32_t start, int32_t count) {
    const int32_t  wi   = start >> 5;
    const int32_t  bo   = start & 31;
    const uint64_t hi   = (uint64_t) w[wi];
    const uint64_t lo   = (bo + count > 32) ? (uint64_t) w[wi + 1] : 0ull;
    const uint64_t pair = (hi << 32) | lo;
    const uint32_t mask = (count == 32) ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return (uint32_t) ((pair >> (64 - bo - count)) & (uint64_t) mask);
}

inline uint32_t host_circular_window(const uint32_t * w, int32_t total_bits, int32_t end_bit, int32_t L) {
    if (end_bit >= L) {
        return host_extract_msb(w, end_bit - L, L);
    }
    const int32_t  wrap = L - end_bit;
    const uint32_t hi   = host_extract_msb(w, total_bits - wrap, wrap);
    const uint32_t lo   = host_extract_msb(w, 0, end_bit);
    return (hi << end_bit) | lo;
}

inline uint32_t host_decode_step(int8_t code, const uint32_t * w, int32_t t) {
    static constexpr uint32_t syav_k[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    static constexpr uint32_t sp_k0[4]  = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t sp_k1[4]  = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    if (code <= 2) {
        const int32_t  kS = 8 + 2 * (int32_t) code;
        const uint32_t x  = host_circular_window(w, 64 * kS, (t + 1) * kS, 32);
        const uint32_t p  = x * syav_k[t & 3];
        return (p & 0x87878787u) * 0x11u + p;
    }
    if (code == 3) {
        const uint32_t x  = host_circular_window(w, 384, (t + 1) * 6, 24);
        const uint32_t a  = x * sp_k0[t & 3];
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t fv = (w[12 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return cv + 4u * fv;
    }
    const uint32_t x  = host_circular_window(w, 512, (t + 1) * 8, 32);
    const uint32_t a  = x * sp_k0[t & 3];
    const uint32_t b  = x * sp_k1[t & 3];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    if (code == 4) {
        const uint32_t fv = (w[16 + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        return cv + 4u * fv;
    }
    if (code == 5) {
        const int32_t  g  = t >> 3;
        const int32_t  s  = t & 7;
        const uint32_t u0 = w[16 + 3 * g + 0];
        const uint32_t u1 = w[16 + 3 * g + 1];
        const uint32_t u2 = w[16 + 3 * g + 2];
        uint32_t       fv = 0u;
        switch (s) {
            case 0: fv = u0 & 0x07070707u; break;
            case 1: fv = (u0 >> 3) & 0x07070707u; break;
            case 2: fv = u1 & 0x07070707u; break;
            case 3: fv = (u1 >> 3) & 0x07070707u; break;
            case 4: fv = u2 & 0x07070707u; break;
            case 5: fv = (u2 >> 3) & 0x07070707u; break;
            case 6: fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u); break;
            default: fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u); break;
        }
        return 4u * cv + 7u * fv;
    }
    const uint32_t fv = (w[16 + (t >> 1)] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    return 4u * cv + 3u * fv;
}

inline int32_t host_centre256(int8_t code) {
    switch (code) {
        case 0:
        case 1:
        case 2: return 32347;
        case 3: return 5376;
        case 4: return 7296;
        case 5: return 29312;
        case 6: return 28800;
        default: return 32768;
    }
}

struct host_mat {
    std::vector<uint8_t> span;
    std::vector<int32_t> rmap;
    q4_fitq_slice_desc   sd{};
    int32_t              K = 0;
    int32_t              N = 0;
};

inline host_mat make_mat(uint64_t & rng, int8_t code, int32_t K, int32_t N, int32_t rot_out, int32_t raw_N = 0,
                         const std::vector<int32_t> & rmap = {}, int32_t rblk = 0) {
    host_mat out;
    out.K    = K;
    out.N    = N;
    out.rmap = rmap;
    if (raw_N <= 0) {
        raw_N = N;
    }
    const bool     is_pln   = (code < 0);
    const int32_t  nw       = is_pln ? 0 : q4k_fitq_tile_words(code);
    const uint64_t os_bytes = rot_out > 1 ? (((uint64_t) raw_N + 31ull) / 32ull * 4ull) : 0ull;
    const uint64_t sr_bytes = (uint64_t) raw_N * 2ull;
    const uint64_t st_bytes = is_pln ? ((uint64_t) raw_N * (uint64_t) K)
                                     : ((uint64_t) (raw_N / 16) * (uint64_t) (K / 16) * (uint64_t) nw * 4ull);
    const uint64_t off_os   = 0ull;
    const uint64_t off_sr   = (os_bytes + 63ull) & ~63ull;
    const uint64_t off_st   = (off_sr + sr_bytes + 63ull) & ~63ull;
    out.span.assign((size_t) (off_st + st_bytes), 0u);

    if (os_bytes > 0u) {
        uint32_t * p = reinterpret_cast<uint32_t *>(out.span.data() + off_os);
        for (uint64_t i = 0; i < os_bytes / 4u; ++i) {
            p[i] = next_u32(rng);
        }
    }
    {
        uint16_t * p = reinterpret_cast<uint16_t *>(out.span.data() + off_sr);
        for (int32_t i = 0; i < raw_N; ++i) {
            const float sv = 0.02f + 0.12f * ((float) (next_u32(rng) & 1023u) * (1.0f / 1024.0f));
            p[i]           = f32_to_f16_simple(sv);
        }
    }
    {
        uint32_t * p = reinterpret_cast<uint32_t *>(out.span.data() + off_st);
        for (uint64_t i = 0; i < st_bytes / 4u; ++i) {
            p[i] = next_u32(rng);
        }
    }

    out.sd.off_streams   = off_st;
    out.sd.off_s_row     = off_sr;
    out.sd.off_out_signs = (os_bytes > 0u) ? off_os : UINT64_MAX;
    out.sd.unit          = is_pln ? 1.0f : (0.03f + 0.04f * ((float) (next_u32(rng) & 255u) * (1.0f / 256.0f)));
    out.sd.centre256     = host_centre256(code);
    out.sd.rot_in        = 1;
    out.sd.rot_out       = rot_out;
    out.sd.raw_n_out     = raw_N;
    out.sd.row_block     = rblk;
    out.sd.code          = code;
    return out;
}

inline void host_ref_a8(const host_mat & hm, const int8_t * xq_b, const float * xs, const int32_t * xsum, int32_t T,
                        std::vector<float> & out, int32_t epi = q4_epi_none, float alpha = 1.0f, int32_t n_lo = 0,
                        const float * col_scale = nullptr, int32_t col_scale_off = 0,
                        std::vector<float> * out_y2 = nullptr) {
    const int32_t K       = hm.K;
    const int32_t N       = hm.N;
    const int32_t n_kt    = K / 16;
    const bool    is_pln  = (hm.sd.code < 0);
    const int32_t nw      = is_pln ? 0 : q4k_fitq_tile_words(hm.sd.code);
    const float   c_s8    = (is_pln ? 128.0f : ((float) hm.sd.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float   unit    = is_pln ? 1.0f : hm.sd.unit;
    const float   inv_rot = hm.sd.rot_out > 1 ? q4k_fitq_inv_sqrt_pow2(hm.sd.rot_out) : 1.0f;

    std::vector<int32_t> raw_r((size_t) N);
    for (int32_t r = 0; r < N; ++r) {
        const int32_t lb  = (hm.sd.row_block > 0) ? (r / hm.sd.row_block) : 0;
        const int32_t rb  = (!hm.rmap.empty()) ? hm.rmap[(size_t) lb] : lb;
        raw_r[(size_t) r] = (hm.sd.row_block > 0) ? (rb * hm.sd.row_block + (r - lb * hm.sd.row_block)) : r;
    }

    std::vector<uint8_t> w_u8((size_t) N * (size_t) K, 0u);
    const uint8_t *      st_base = hm.span.data() + hm.sd.off_streams;
    if (is_pln) {
        for (int32_t r = 0; r < N; ++r) {
            std::memcpy(w_u8.data() + (size_t) r * K, st_base + (size_t) raw_r[(size_t) r] * K, (size_t) K);
        }
    } else {
        const uint32_t * sw = reinterpret_cast<const uint32_t *>(st_base);
        for (int32_t rt = 0; rt < N / 16; ++rt) {
            const int32_t rrt = raw_r[(size_t) (rt * 16)] / 16;
            for (int32_t kt = 0; kt < n_kt; ++kt) {
                const uint32_t * tw = sw + ((size_t) rrt * n_kt + kt) * nw;
                for (int32_t step = 0; step < 64; ++step) {
                    const uint32_t q  = host_decode_step(hm.sd.code, tw, step);
                    const int32_t  rr = step >> 2;
                    const int32_t  cc = (step & 3) << 2;
                    uint8_t *      dp = w_u8.data() + (size_t) (rt * 16 + rr) * K + (size_t) kt * 16 + cc;
                    dp[0]             = (uint8_t) (q & 0xFFu);
                    dp[1]             = (uint8_t) ((q >> 8) & 0xFFu);
                    dp[2]             = (uint8_t) ((q >> 16) & 0xFFu);
                    dp[3]             = (uint8_t) ((q >> 24) & 0xFFu);
                }
            }
        }
    }

    const uint16_t * sr_p = reinterpret_cast<const uint16_t *>(hm.span.data() + hm.sd.off_s_row);
    const uint32_t * os_p =
        (hm.sd.off_out_signs != UINT64_MAX) ? reinterpret_cast<const uint32_t *>(hm.span.data() + hm.sd.off_out_signs) : nullptr;

    const int32_t n_hi = N - n_lo;
    out.assign((size_t) T * (size_t) N, 0.0f);
    if (out_y2 != nullptr) {
        out_y2->assign((size_t) T * (size_t) (n_hi > 0 ? n_hi : 1), 0.0f);
    }
    std::vector<float> tmp((size_t) N, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        const int8_t * xr   = xq_b + (size_t) t * K;
        const float    us   = unit * xs[t];
        const float    bias = c_s8 * (float) xsum[t];
        for (int32_t r = 0; r < N; ++r) {
            const uint8_t * wr  = w_u8.data() + (size_t) r * K;
            int32_t         dot = 0;
            for (int32_t k = 0; k < K; ++k) {
                dot += ((int32_t) wr[k] - 128) * (int32_t) xr[k];
            }
            const float sr  = f16_to_f32_host(sr_p[raw_r[(size_t) r]]);
            tmp[(size_t) r] = ((float) dot - bias) * (us * sr);
        }
        if (hm.sd.rot_out > 1) {
            for (int32_t b0 = 0; b0 < N; b0 += hm.sd.rot_out) {
                for (int32_t h = 1; h < hm.sd.rot_out; h <<= 1) {
                    for (int32_t i = 0; i < hm.sd.rot_out; i += (h << 1)) {
                        for (int32_t j = 0; j < h; ++j) {
                            const float u                  = tmp[(size_t) (b0 + i + j)];
                            const float v                  = tmp[(size_t) (b0 + i + j + h)];
                            tmp[(size_t) (b0 + i + j)]     = u + v;
                            tmp[(size_t) (b0 + i + j + h)] = u - v;
                        }
                    }
                }
                for (int32_t i = 0; i < hm.sd.rot_out; ++i) {
                    float v = tmp[(size_t) (b0 + i)] * inv_rot;
                    if (os_p != nullptr) {
                        const int32_t rr = raw_r[(size_t) (b0 + i)];
                        if ((os_p[rr >> 5] >> (rr & 31)) & 1u) {
                            v = -v;
                        }
                    }
                    tmp[(size_t) (b0 + i)] = v;
                }
            }
        }
        for (int32_t r = 0; r < N; ++r) {
            float v = tmp[(size_t) r];
            if (epi == q4_epi_scale) {
                v = v * alpha;
            } else if (epi == q4_epi_col) {
                v = v * col_scale[col_scale_off + t];
            } else if (epi == q4_epi_scale_silu_lo) {
                v = v * alpha;
                if (r < n_lo) {
                    v = q4x_silu(v);
                } else if (out_y2 != nullptr) {
                    (*out_y2)[(size_t) t * n_hi + (r - n_lo)] = v;
                    continue;
                }
            }
            out[(size_t) t * N + r] = v;
        }
    }
}

inline bool bits_equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct dev_alloc {
    void * p = nullptr;
    ~dev_alloc() {
        if (p != nullptr) {
            (void) Q4G(Free)(p);
        }
    }
    bool alloc(size_t bytes) {
        if (p != nullptr) {
            (void) Q4G(Free)(p);
            p = nullptr;
        }
        return Q4G(Malloc)(&p, bytes > 0u ? bytes : 16u) == Q4G(Success);
    }
};

// Runs the complete bit-exact self-check on the current device using the provided kernel launchers.
// Populates out_cov (if non-null) with the exact executed variant bitmasks and verifies completeness.
template <class LaunchGroup, class LaunchMv, class LaunchGemm>
imma_chk_status run_imma_selftest(LaunchGroup launch_group, LaunchMv launch_mv, LaunchGemm launch_gemm,
                                  std::string & why, bool inject_fault = false,
                                  imma_selftest_coverage * out_cov = nullptr, bool inject_alloc_fail = false) {
    uint64_t               rng = 0x5E1F7E5780C0DE01ull;
    imma_selftest_coverage cov{};
    if (out_cov != nullptr) {
        *out_cov = cov;
    }

    // Temporary split-K workspace owned by this check (128 KiB, freed on return).
    dev_alloc    d_acc, d_cnt;
    const size_t acc_bytes = 16u * 16u * 128u * sizeof(int32_t);
    const size_t cnt_bytes = 16u * sizeof(uint32_t);
    if (inject_alloc_fail || !d_acc.alloc(acc_bytes) || !d_cnt.alloc(cnt_bytes)) {
        why = "alloc split-K workspace failed";
        return imma_chk_status::alloc_failed;
    }
    if (Q4G(Memset)(d_acc.p, 0, acc_bytes) != Q4G(Success) || Q4G(Memset)(d_cnt.p, 0, cnt_bytes) != Q4G(Success)) {
        why = "zero split-K workspace failed";
        return imma_chk_status::mismatch_or_err;
    }

    auto make_x = [&](int32_t T, int32_t K, std::vector<int8_t> & xb, std::vector<int32_t> & xq,
                      std::vector<float> & xs, std::vector<int32_t> & xsum) {
        xb.resize((size_t) T * K);
        xq.resize((size_t) T * (K / 4));
        xs.resize((size_t) T);
        xsum.assign((size_t) T, 0);
        for (int32_t t = 0; t < T; ++t) {
            int32_t s = 0;
            for (int32_t k = 0; k < K; ++k) {
                const int8_t v         = (int8_t) ((int32_t) (next_u32(rng) % 255u) - 127);
                xb[(size_t) t * K + k] = v;
                s += (int32_t) v;
            }
            xsum[(size_t) t] = s;
            xs[(size_t) t]   = 0.004f + 0.015f * ((float) (next_u32(rng) & 255u) * (1.0f / 256.0f));
        }
        std::memcpy(xq.data(), xb.data(), xb.size());
    };

    struct dense_spec {
        const char *         tag;
        int8_t               code;
        int32_t              K;
        int32_t              N;
        int32_t              rot_out;
        int32_t              T;
        int32_t              ks;
        int32_t              bn;           // 0 = mv, 64 = gemm64, 128 = gemm128
        int32_t              force_tn;     // 0 = auto (T<=8 ? 1 : 2), else explicit 1 or 2
        int32_t              t_off;        // non-zero tests column offset into output buffer
        int32_t              gm;           // L2 swizzle height for gemm
        int32_t              epi;
        float                alpha;
        int32_t              n_lo;
        bool                 use_y2;
        bool                 use_cols;
        int32_t              raw_N;
        std::vector<int32_t> rmap;
        int32_t              rblk;
    };

    auto check_dense = [&](const dense_spec & sp, bool fault_this = false) -> imma_chk_status {
        const host_mat hm = make_mat(rng, sp.code, sp.K, sp.N, sp.rot_out, sp.raw_N, sp.rmap, sp.rblk);
        std::vector<int8_t>  xb;
        std::vector<int32_t> xq, xsum;
        std::vector<float>   xs;
        make_x(sp.T, sp.K, xb, xq, xs, xsum);

        const int32_t      out_rows = sp.t_off + sp.T + (sp.use_cols ? 3 : 0);
        std::vector<int32_t> h_cols;
        if (sp.use_cols) {
            h_cols.resize((size_t) (sp.t_off + sp.T), 0);
            for (int32_t i = 0; i < sp.T; ++i) {
                h_cols[(size_t) (sp.t_off + i)] = out_rows - 1 - i;
            }
        }
        std::vector<float> h_cscale;
        if (sp.epi == q4_epi_col) {
            h_cscale.resize((size_t) (sp.t_off + sp.T), 1.0f);
            for (int32_t i = 0; i < sp.T; ++i) {
                h_cscale[(size_t) (sp.t_off + i)] = 0.25f + 0.5f * ((float) (next_u32(rng) & 255u) * (1.0f / 256.0f));
            }
        }

        std::vector<float> ref_tight, ref_y2_tight;
        host_ref_a8(hm, xb.data(), xs.data(), xsum.data(), sp.T, ref_tight, sp.epi, sp.alpha, sp.n_lo,
                    h_cscale.empty() ? nullptr : h_cscale.data(), sp.t_off, sp.use_y2 ? &ref_y2_tight : nullptr);

        // Pre-fill full output buffers with sentinel so untouched rows (t_off padding / cols gaps) are checked too.
        const float        sentinel = -13.5f;
        const int32_t      ldy      = sp.N;
        const int32_t      n_hi     = sp.N - sp.n_lo;
        std::vector<float> ref_y((size_t) out_rows * ldy, sentinel);
        std::vector<float> ref_y2;
        if (sp.use_y2) {
            ref_y2.assign((size_t) out_rows * n_hi, sentinel);
        }
        for (int32_t i = 0; i < sp.T; ++i) {
            const int32_t oc = sp.t_off + i;
            const int32_t ct = sp.use_cols ? h_cols[(size_t) oc] : oc;
            if (sp.use_y2) {
                std::memcpy(ref_y.data() + (size_t) ct * ldy, ref_tight.data() + (size_t) i * sp.N,
                            (size_t) sp.n_lo * 4u);
                std::memcpy(ref_y2.data() + (size_t) ct * n_hi, ref_y2_tight.data() + (size_t) i * n_hi,
                            (size_t) n_hi * 4u);
            } else {
                std::memcpy(ref_y.data() + (size_t) ct * ldy, ref_tight.data() + (size_t) i * sp.N, (size_t) sp.N * 4u);
            }
        }

        dev_alloc          d_span, d_rmap, d_sd, d_xq, d_xs, d_xsum, d_cols, d_cscale, d_y, d_y2;
        q4_fitq_slice_desc sd = hm.sd;
        if (!d_span.alloc(hm.span.size()) || !d_sd.alloc(sizeof(sd)) || !d_xq.alloc(xq.size() * 4u) ||
            !d_xs.alloc(xs.size() * 4u) || !d_xsum.alloc(xsum.size() * 4u) || !d_y.alloc(ref_y.size() * 4u) ||
            (!hm.rmap.empty() && !d_rmap.alloc(hm.rmap.size() * 4u)) ||
            (sp.use_cols && !d_cols.alloc(h_cols.size() * 4u)) ||
            (!h_cscale.empty() && !d_cscale.alloc(h_cscale.size() * 4u)) ||
            (sp.use_y2 && !d_y2.alloc(ref_y2.size() * 4u))) {
            why = std::string(sp.tag) + ": device alloc failed";
            return imma_chk_status::alloc_failed;
        }
        std::vector<float> init_y(ref_y.size(), sentinel);
        std::vector<float> init_y2(ref_y2.size(), sentinel);
        if (Q4G(Memcpy)(d_span.p, hm.span.data(), hm.span.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            (!hm.rmap.empty() &&
             Q4G(Memcpy)(d_rmap.p, hm.rmap.data(), hm.rmap.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) ||
            (sp.use_cols &&
             Q4G(Memcpy)(d_cols.p, h_cols.data(), h_cols.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) ||
            (!h_cscale.empty() &&
             Q4G(Memcpy)(d_cscale.p, h_cscale.data(), h_cscale.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) ||
            Q4G(Memcpy)(d_xq.p, xq.data(), xq.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xs.p, xs.data(), xs.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xsum.p, xsum.data(), xsum.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_y.p, init_y.data(), init_y.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            (sp.use_y2 &&
             Q4G(Memcpy)(d_y2.p, init_y2.data(), init_y2.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success))) {
            why = std::string(sp.tag) + ": upload inputs failed";
            return imma_chk_status::mismatch_or_err;
        }
        if (!hm.rmap.empty()) {
            sd.rows_map = reinterpret_cast<const int32_t *>(d_rmap.p);
        }
        if (Q4G(Memcpy)(d_sd.p, &sd, sizeof(sd), Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = std::string(sp.tag) + ": upload slice desc failed";
            return imma_chk_status::mismatch_or_err;
        }

        q4a_mm mm{};
        mm.w.type         = q4::T_FITQ;
        mm.w.n_in         = sp.K;
        mm.w.n_out        = sp.N;
        mm.w.data         = reinterpret_cast<const uint8_t *>(d_span.p);
        mm.w.fitq         = reinterpret_cast<const q4_fitq_slice_desc *>(d_sd.p);
        mm.w.fitq_rot_in  = 1;
        mm.w.fitq_rot_out = sp.rot_out;
        mm.y              = reinterpret_cast<float *>(d_y.p);
        mm.ldy            = ldy;
        mm.y2             = sp.use_y2 ? reinterpret_cast<float *>(d_y2.p) : nullptr;
        mm.ldy2           = sp.use_y2 ? n_hi : 0;
        mm.cols           = sp.use_cols ? reinterpret_cast<const int32_t *>(d_cols.p) : nullptr;
        mm.col_scale      = h_cscale.empty() ? nullptr : reinterpret_cast<const float *>(d_cscale.p);
        mm.T              = out_rows;
        mm.epi            = sp.epi;
        mm.alpha          = sp.alpha;
        mm.n_lo           = sp.n_lo;

        const int32_t n_slabs = (sp.N + 127) >> 7;
        const int32_t n_kc    = (sp.K + 63) >> 6;
        int32_t       tn_used = 0;
        int32_t       gz_used = 1;
        int32_t       nn_used = 1;

        if (sp.bn == 0) {
            tn_used = sp.force_tn > 0 ? sp.force_tn : ((sp.T <= 8) ? 1 : 2);
            gz_used = (sp.T + tn_used * 8 - 1) / (tn_used * 8);
            q4a_fitq_imma_mv ia{};
            ia.mm       = mm;
            ia.xq       = reinterpret_cast<const int32_t *>(d_xq.p);
            ia.x_scale  = reinterpret_cast<const float *>(d_xs.p);
            ia.x_sum    = reinterpret_cast<const int32_t *>(d_xsum.p);
            ia.acc_i32  = reinterpret_cast<int32_t *>(d_acc.p);
            ia.done_cnt = reinterpret_cast<uint32_t *>(d_cnt.p);
            ia.t_off    = sp.t_off;
            ia.t_count  = sp.T;
            ia.ks       = sp.ks;
            ia.mode     = 0;
            if (!launch_mv(ia, tn_used, (unsigned) n_slabs, (unsigned) sp.ks, (unsigned) gz_used)) {
                why = std::string(sp.tag) + ": mv launch error";
                return imma_chk_status::mismatch_or_err;
            }
        } else {
            nn_used = (sp.T + sp.bn - 1) / sp.bn;
            q4a_fitq_imma_gemm ga{};
            ga.mm      = mm;
            ga.xq      = reinterpret_cast<const int32_t *>(d_xq.p);
            ga.x_scale = reinterpret_cast<const float *>(d_xs.p);
            ga.x_sum   = reinterpret_cast<const int32_t *>(d_xsum.p);
            ga.t_off   = sp.t_off;
            ga.t_count = sp.T;
            ga.gm      = sp.gm;
            ga.grouped = 0;
            if (!launch_gemm(ga, sp.bn, dim3((unsigned) (n_slabs * nn_used), 1u, 1u))) {
                why = std::string(sp.tag) + ": gemm launch error";
                return imma_chk_status::mismatch_or_err;
            }
        }

        if (Q4G(DeviceSynchronize)() != Q4G(Success)) {
            why = std::string(sp.tag) + ": device sync error";
            return imma_chk_status::mismatch_or_err;
        }
        std::vector<float> got_y(ref_y.size(), 0.0f);
        if (Q4G(Memcpy)(got_y.data(), d_y.p, got_y.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
            why = std::string(sp.tag) + ": download output failed";
            return imma_chk_status::mismatch_or_err;
        }
        if (fault_this && !got_y.empty()) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &got_y[0], 4u);
            bits ^= 1u;
            std::memcpy(&got_y[0], &bits, 4u);
        }
        if (!bits_equal(got_y, ref_y)) {
            why = std::string(sp.tag) + ": bit mismatch vs host integer reference";
            return imma_chk_status::mismatch_or_err;
        }
        if (sp.use_y2) {
            std::vector<float> got_y2(ref_y2.size(), 0.0f);
            if (Q4G(Memcpy)(got_y2.data(), d_y2.p, got_y2.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
                why = std::string(sp.tag) + ": download y2 failed";
                return imma_chk_status::mismatch_or_err;
            }
            if (!bits_equal(got_y2, ref_y2)) {
                why = std::string(sp.tag) + ": y2 bit mismatch vs host integer reference";
                return imma_chk_status::mismatch_or_err;
            }
        }

        // Record actual verified coverage directly from the executed arguments.
        const uint8_t cbit = imma_cov_code_bit(sp.code);
        cov.rot_out_mask |= imma_cov_rot_bit(sp.rot_out);
        cov.epi_mask |= imma_cov_epi_bit(sp.epi, sp.use_y2);
        ++cov.cases_verified;
        if (sp.bn == 0) {
            cov.codes[tn_used == 1 ? cov_mv1_dense : cov_mv2_dense] |= cbit;
            if ((n_kc / sp.ks) >= 5) cov.features |= cov_feat_mv_multi_kchunk;
            if (sp.ks > 1) cov.features |= cov_feat_mv_splitk_dense;
            if (sp.ks >= 3) cov.features |= cov_feat_mv_splitk_gt2;
            if (gz_used > 1) cov.features |= cov_feat_mv_multi_ztile;
            if (sp.t_off > 0) cov.features |= cov_feat_mv_t_off;
            if (!sp.rmap.empty()) cov.features |= cov_feat_mv_rows_map_dense;
            if (sp.use_cols) cov.features |= cov_feat_mv_cols;
            if ((sp.K & 63) != 0 && (sp.N & 127) != 0) cov.features |= cov_feat_mv_odd_shape;
        } else {
            cov.codes[sp.bn == 128 ? cov_gemm128_dense : cov_gemm64_dense] |= cbit;
            if (sp.bn == 64 && n_kc >= 8) cov.features |= cov_feat_gemm64_8kchunks;
            if (sp.bn == 128 && n_kc >= 8) cov.features |= cov_feat_gemm128_8kchunks;
            if (sp.bn == 64 && nn_used >= 2) cov.features |= cov_feat_gemm64_2ntiles;
            if (sp.bn == 128 && nn_used >= 2) cov.features |= cov_feat_gemm128_2ntiles;
            if (sp.t_off > 0) cov.features |= cov_feat_gemm_t_off;
            if (n_slabs > sp.gm) cov.features |= cov_feat_gemm_swizzle_wrap;
            if (!sp.rmap.empty()) cov.features |= cov_feat_gemm_rows_map;
            if ((sp.K & 63) != 0 && (sp.N & 127) != 0) cov.features |= cov_feat_gemm_odd_shape;
        }
        return imma_chk_status::passed;
    };

    // ------------------------------------------------------------------------------------------------------------
    // 1. Dense decode mv<1> (mode 0): ALL 8 codes, all 8 rot_out (1..128), ks=1/2/3, >= 5 K-chunks (kc+=4 loop),
    //    gz=2 (second token tile), t_off>0, rows_map, cols, odd shape, all 5 epilogues.
    const dense_spec mv1_cases[] = {
        {"mv1_plain8", -1, 320, 128,   1,  1, 1, 0, 1, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"mv1_t2",      0, 256, 128,   2,  2, 2, 0, 1, 2, 2, q4_epi_scale,         0.5f,  0, false, false,   0, {},     0},
        {"mv1_t2p5",    1, 128, 128,   4,  3, 1, 0, 1, 0, 2, q4_epi_col,           1.0f,  0, false, true,    0, {},     0},
        {"mv1_t3",      2, 384, 128,   8, 10, 3, 0, 1, 1, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"mv1_t3p5",    3,  80, 144,  16,  5, 1, 0, 1, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"mv1_t4",      4, 128, 128,  32,  4, 1, 0, 1, 0, 2, q4_epi_scale_silu_lo, 0.25f, 64, false, false, 256, {2, 0}, 64},
        {"mv1_t5",      5, 128, 128,  64,  6, 1, 0, 1, 0, 2, q4_epi_scale_silu_lo, 0.75f, 64, true,  false,   0, {},     0},
        {"mv1_t6",      6, 128, 128, 128,  8, 1, 0, 1, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
    };
    for (size_t i = 0; i < sizeof(mv1_cases) / sizeof(mv1_cases[0]); ++i) {
        const imma_chk_status st = check_dense(mv1_cases[i], inject_fault && i == 0);
        if (st != imma_chk_status::passed) return st;
    }

    // ------------------------------------------------------------------------------------------------------------
    // 2. Dense verify mv<2> (mode 0, T = 9..16): ALL 8 codes, ks=1 & ks=2, >= 5 K-chunks.
    const dense_spec mv2_cases[] = {
        {"mv2_plain8", -1, 128, 128,   1,  9, 1, 0, 2, 0, 2, q4_epi_none,  1.0f, 0, false, false, 0, {}, 0},
        {"mv2_t2",      0, 128, 128, 128, 10, 1, 0, 2, 0, 2, q4_epi_none,  1.0f, 0, false, false, 0, {}, 0},
        {"mv2_t2p5",    1, 128, 128,  16, 11, 1, 0, 2, 0, 2, q4_epi_scale, 0.5f, 0, false, false, 0, {}, 0},
        {"mv2_t3",      2, 256, 128, 128, 11, 2, 0, 2, 1, 2, q4_epi_none,  1.0f, 0, false, false, 0, {}, 0},
        {"mv2_t3p5",    3, 128, 128,  64, 12, 1, 0, 2, 0, 2, q4_epi_none,  1.0f, 0, false, false, 0, {}, 0},
        {"mv2_t4",      4, 320, 128, 128, 13, 1, 0, 2, 0, 2, q4_epi_none,  1.0f, 0, false, false, 0, {}, 0},
        {"mv2_t5",      5, 128, 128,  32, 14, 1, 0, 2, 0, 2, q4_epi_none,  1.0f, 0, false, false, 0, {}, 0},
        {"mv2_t6",      6, 128, 128, 128, 16, 1, 0, 2, 0, 2, q4_epi_none,  1.0f, 0, false, false, 0, {}, 0},
    };
    for (const dense_spec & sp : mv2_cases) {
        const imma_chk_status st = check_dense(sp);
        if (st != imma_chk_status::passed) return st;
    }

    // ------------------------------------------------------------------------------------------------------------
    // 3. Prompt GEMM BN=64 (dense, grouped=0): ALL 8 codes, flagship 8 K-chunks + 2 N-tiles (T=69) + swizzle wrap
    //    (3 slabs > gm=2) + t_off>0, plus compact cases for remaining 7 codes, rows_map, odd shape.
    const dense_spec g64_cases[] = {
        {"g64_t4_flag",   4, 512, 384, 128, 69, 1, 64, 0, 3, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"g64_plain8",   -1, 128, 128,   1, 17, 1, 64, 0, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"g64_t2",        0, 128, 128, 128, 17, 1, 64, 0, 0, 2, q4_epi_scale_silu_lo, 0.25f, 64, false, false, 256, {2, 0}, 64},
        {"g64_t2p5",      1, 128, 128,  32, 17, 1, 64, 0, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"g64_t3",        2, 128, 128, 128, 17, 1, 64, 0, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"g64_t3p5",      3, 128, 128,  64, 17, 1, 64, 0, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"g64_t5",        5, 128, 128, 128, 17, 1, 64, 0, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
        {"g64_t6_odd",    6,  80, 144,  16, 19, 1, 64, 0, 0, 2, q4_epi_none,          1.0f,  0, false, false,   0, {},     0},
    };
    for (const dense_spec & sp : g64_cases) {
        const imma_chk_status st = check_dense(sp);
        if (st != imma_chk_status::passed) return st;
    }

    // ------------------------------------------------------------------------------------------------------------
    // 4. Prompt GEMM BN=128 (dense, grouped=0): ALL 8 codes, flagship 8 K-chunks + 2 N-tiles (T=131: full 128
    //    2-pass tile + col_base=128) + swizzle wrap (3 slabs > gm=2) + t_off>0, plus 2-pass cases for other 7 codes.
    const dense_spec g128_cases[] = {
        {"g128_t5_flag",  5, 512, 384, 128, 131, 1, 128, 0, 5, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
        {"g128_plain8",  -1, 128, 128,   1,  69, 1, 128, 0, 0, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
        {"g128_t2",       0, 128, 128, 128,  69, 1, 128, 0, 0, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
        {"g128_t2p5",     1, 128, 128,  16,  69, 1, 128, 0, 0, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
        {"g128_t3",       2, 128, 128, 128,  69, 1, 128, 0, 0, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
        {"g128_t3p5",     3, 128, 128,  64,  69, 1, 128, 0, 0, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
        {"g128_t4",       4, 128, 128, 128,  69, 1, 128, 0, 0, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
        {"g128_t6",       6, 128, 128, 128,  69, 1, 128, 0, 0, 2, q4_epi_none, 1.0f, 0, false, false, 0, {}, 0},
    };
    for (const dense_spec & sp : g128_cases) {
        const imma_chk_status st = check_dense(sp);
        if (st != imma_chk_status::passed) return st;
    }

    // ------------------------------------------------------------------------------------------------------------
    // 5. Shared 9-expert bank (e0..e7 = all 8 codes, e0 uses rows_map, e8 = nullptr host-lane expert) reused across:
    //    (a) mv<1> mode 1 (per-slot MoE decode): shared_x=1 (ks=1, t_off>0, all 8 codes + null + rows_map) &
    //                                            shared_x=0 (ks=2 split-K, all 8 codes)
    //    (b) group_slots + mv<1> mode 3 (grouped-verify MoE): shared_x=1 (all 8 codes + e0 picked 10x -> tile of 8 +
    //                                            overflow tile of 2 + null + t_off>0) & shared_x=0 (ks=3 split-K)
    //    (c) gemm<128, 64> grouped MoE prefill (grouped=1): all 8 codes + t_off>0 + empty tile (-1) + null expert + cols
    {
        const int32_t K = 320, N = 128;  // 5 K-chunks (>= 5 -> exercises kc += 4 second iteration)
        const int8_t  codes[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
        const int32_t rots[8]  = {1, 128, 16, 128, 64, 128, 32, 128};
        std::vector<host_mat> exps;
        exps.reserve(8);
        for (int e = 0; e < 8; ++e) {
            if (e == 0) {
                exps.push_back(make_mat(rng, codes[e], K, N, rots[e], 256, {2, 0}, 64));
            } else {
                exps.push_back(make_mat(rng, codes[e], K, N, rots[e]));
            }
        }
        dev_alloc          d_sp[8], d_rmap0, d_tab, d_sds;
        const uint8_t *    h_ptrs[9] = {};
        q4_fitq_slice_desc h_sds[9]  = {};
        if (!d_rmap0.alloc(exps[0].rmap.size() * 4u)) {
            why = "moe_bank: alloc rmap failed";
            return imma_chk_status::alloc_failed;
        }
        if (Q4G(Memcpy)(d_rmap0.p, exps[0].rmap.data(), exps[0].rmap.size() * 4u, Q4G(MemcpyHostToDevice)) !=
            Q4G(Success)) {
            why = "moe_bank: upload rmap failed";
            return imma_chk_status::mismatch_or_err;
        }
        for (int e = 0; e < 8; ++e) {
            if (!d_sp[e].alloc(exps[e].span.size())) {
                why = "moe_bank: alloc expert span failed";
                return imma_chk_status::alloc_failed;
            }
            if (Q4G(Memcpy)(d_sp[e].p, exps[e].span.data(), exps[e].span.size(), Q4G(MemcpyHostToDevice)) !=
                Q4G(Success)) {
                why = "moe_bank: upload expert span failed";
                return imma_chk_status::mismatch_or_err;
            }
            h_ptrs[e] = reinterpret_cast<const uint8_t *>(d_sp[e].p);
            h_sds[e]  = exps[e].sd;
        }
        h_sds[0].rows_map = reinterpret_cast<const int32_t *>(d_rmap0.p);
        h_ptrs[8]         = nullptr;  // host-lane (non-resident) expert: must be skipped cleanly!
        h_sds[8]          = h_sds[1];
        if (!d_tab.alloc(sizeof(h_ptrs)) || !d_sds.alloc(sizeof(h_sds))) {
            why = "moe_bank: alloc tables failed";
            return imma_chk_status::alloc_failed;
        }
        if (Q4G(Memcpy)(d_tab.p, h_ptrs, sizeof(h_ptrs), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_sds.p, h_sds, sizeof(h_sds), Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = "moe_bank: upload tables failed";
            return imma_chk_status::mismatch_or_err;
        }

        // Helper for mode 1 & mode 3 MoE runs against host_ref_a8.
        auto run_moe_case = [&](const char * tag, int32_t mode, int32_t shared_x, int32_t T, int32_t t_off,
                                int32_t k_il, int32_t lsel, int32_t ks, const std::vector<int32_t> & h_sel) -> imma_chk_status {
            const int32_t slots  = T * k_il;
            const int32_t x_rows = (shared_x != 0) ? T : slots;
            std::vector<int8_t>  xb;
            std::vector<int32_t> xq, xsum;
            std::vector<float>   xs;
            make_x(x_rows, K, xb, xq, xs, xsum);

            const float        sentinel = -7.25f;
            std::vector<float> ref_slots((size_t) slots * N, sentinel);
            std::vector<float> tmp_row;
            int32_t            exp_counts[9] = {};
            uint8_t            seen_codes    = 0;
            bool               saw_null      = false;
            bool               saw_rmap      = false;
            for (int32_t s = 0; s < slots; ++s) {
                const int32_t lt = s / k_il;
                const int32_t j  = s - lt * k_il;
                const int32_t e  = h_sel[(size_t) (t_off + lt) * lsel + j];
                ++exp_counts[e];
                if (h_ptrs[e] == nullptr) {
                    saw_null = true;
                    continue;
                }
                seen_codes |= imma_cov_code_bit(exps[e].sd.code);
                if (!exps[e].rmap.empty()) {
                    saw_rmap = true;
                }
                const int32_t xr = (shared_x != 0) ? lt : s;
                host_ref_a8(exps[e], xb.data() + (size_t) xr * K, &xs[(size_t) xr], &xsum[(size_t) xr], 1, tmp_row);
                std::memcpy(ref_slots.data() + (size_t) s * N, tmp_row.data(), (size_t) N * 4u);
            }

            dev_alloc d_sel, d_xq, d_xs, d_xsum, d_y, d_gt, d_gnt;
            if (!d_sel.alloc(h_sel.size() * 4u) || !d_xq.alloc(xq.size() * 4u) || !d_xs.alloc(xs.size() * 4u) ||
                !d_xsum.alloc(xsum.size() * 4u) || !d_y.alloc(ref_slots.size() * 4u) ||
                (mode == 3 && (!d_gt.alloc((size_t) slots * sizeof(q4k_imma_gtile)) || !d_gnt.alloc(sizeof(int32_t))))) {
                why = std::string(tag) + ": alloc failed";
                return imma_chk_status::alloc_failed;
            }
            std::vector<float> init_y(ref_slots.size(), sentinel);
            if (Q4G(Memcpy)(d_sel.p, h_sel.data(), h_sel.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_xq.p, xq.data(), xq.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_xs.p, xs.data(), xs.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_xsum.p, xsum.data(), xsum.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_y.p, init_y.data(), init_y.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
                why = std::string(tag) + ": upload failed";
                return imma_chk_status::mismatch_or_err;
            }
            if (mode == 3) {
                q4a_fitq_imma_group ga{};
                ga.sel      = reinterpret_cast<const int32_t *>(d_sel.p);
                ga.tiles    = reinterpret_cast<q4k_imma_gtile *>(d_gt.p);
                ga.n_tiles  = reinterpret_cast<int32_t *>(d_gnt.p);
                ga.t_off    = t_off;
                ga.t_count  = T;
                ga.k_il     = k_il;
                ga.lsel     = lsel;
                ga.shared_x = shared_x;
                if (!launch_group(ga)) {
                    why = std::string(tag) + ": group launch error";
                    return imma_chk_status::mismatch_or_err;
                }
            }
            q4a_fitq_imma_mv ia{};
            ia.w.type         = q4::T_FITQ;
            ia.w.n_in         = K;
            ia.w.n_out        = N;
            ia.w.experts      = reinterpret_cast<const uint8_t * const *>(d_tab.p);
            ia.w.fitq         = reinterpret_cast<const q4_fitq_slice_desc *>(d_sds.p);
            ia.w.fitq_rot_out = 128;
            ia.xq             = reinterpret_cast<const int32_t *>(d_xq.p);
            ia.x_scale        = reinterpret_cast<const float *>(d_xs.p);
            ia.x_sum          = reinterpret_cast<const int32_t *>(d_xsum.p);
            ia.sel            = reinterpret_cast<const int32_t *>(d_sel.p);
            ia.gtiles         = (mode == 3) ? reinterpret_cast<const q4k_imma_gtile *>(d_gt.p) : nullptr;
            ia.gn_tiles       = (mode == 3) ? reinterpret_cast<const int32_t *>(d_gnt.p) : nullptr;
            ia.y_moe          = reinterpret_cast<float *>(d_y.p);
            ia.acc_i32        = reinterpret_cast<int32_t *>(d_acc.p);
            ia.done_cnt       = reinterpret_cast<uint32_t *>(d_cnt.p);
            ia.ldy_moe        = N;
            ia.t_off          = t_off;
            ia.t_count        = T;
            ia.k_il           = k_il;
            ia.lsel           = lsel;
            ia.ks             = ks;
            ia.mode           = mode;
            ia.shared_x       = shared_x;
            if (!launch_mv(ia, 1, 1u, (unsigned) ks, (unsigned) slots) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
                why = std::string(tag) + ": mv launch/sync error";
                return imma_chk_status::mismatch_or_err;
            }
            std::vector<float> got(ref_slots.size(), 0.0f);
            if (Q4G(Memcpy)(got.data(), d_y.p, got.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
                why = std::string(tag) + ": download failed";
                return imma_chk_status::mismatch_or_err;
            }
            if (!bits_equal(got, ref_slots)) {
                why = std::string(tag) + ": bit mismatch vs host integer reference";
                return imma_chk_status::mismatch_or_err;
            }

            ++cov.cases_verified;
            if (mode == 1) {
                cov.codes[cov_mv1_moe_slot] |= seen_codes;
                if (shared_x != 0) cov.features |= cov_feat_moe1_shared_x;
                else cov.features |= cov_feat_moe1_perslot_x;
                if (ks > 1) cov.features |= cov_feat_mv_splitk_moe1;
                if (saw_null) cov.features |= cov_feat_moe1_null_expert;
                if (saw_rmap) cov.features |= cov_feat_mv_rows_map_moe;
            } else {
                cov.codes[cov_mv1_moe_group] |= seen_codes;
                if (shared_x != 0) cov.features |= cov_feat_moe3_shared_x;
                else cov.features |= cov_feat_moe3_perslot_x;
                if (ks > 1) cov.features |= cov_feat_mv_splitk_moe3;
                if (saw_null) cov.features |= cov_feat_moe3_null_expert;
                for (int e = 0; e < 8; ++e) {
                    if (exp_counts[e] > 8) {
                        cov.features |= cov_feat_moe3_full8_over8;
                    }
                }
            }
            return imma_chk_status::passed;
        };

        // 5a-1: mode 1 (per-slot MoE), shared_x=1, t_off=1, lsel=4 > k_il=3, all 8 codes + null e8 + rows_map on e0.
        {
            const std::vector<int32_t> h_sel = {
                8, 8, 8, 8,  // t=0 (skipped by t_off=1)
                0, 1, 2, 8,  // t=1 -> slots 0..2: e0(plain8+rmap), e1(t2), e2(t2p5)
                3, 4, 5, 8,  // t=2 -> slots 3..5: e3(t3), e4(t3p5), e5(t4)
                6, 7, 8, 0,  // t=3 -> slots 6..8: e6(t5), e7(t6), e8(nullptr)
            };
            const imma_chk_status st = run_moe_case("moe1_shared_all8", 1, 1, 3, 1, 3, 4, 1, h_sel);
            if (st != imma_chk_status::passed) return st;
        }
        // 5a-2: mode 1 (per-slot MoE), shared_x=0 (down-proj style), ks=2 atomic split-K, all 8 codes.
        {
            const std::vector<int32_t> h_sel = {0, 1, 2, 3, 4, 5, 6, 7};
            const imma_chk_status st = run_moe_case("moe1_perslot_ks2", 1, 0, 2, 0, 4, 4, 2, h_sel);
            if (st != imma_chk_status::passed) return st;
        }
        // 5b-1: mode 3 (grouped-verify MoE), shared_x=1, t_off=1, lsel=5 > k_il=4, e0 picked 10x (>8 -> full 8 + 2),
        //       e1..e7 picked once each (all 8 codes), e8 (nullptr) picked 3x.
        {
            const std::vector<int32_t> h_sel = {
                8, 8, 8, 8, 8,  // t=0 (skipped by t_off=1)
                0, 0, 1, 2, 8,  // t=1: e0 x2, e1, e2
                0, 0, 3, 4, 8,  // t=2: e0 x2, e3, e4
                0, 0, 5, 6, 8,  // t=3: e0 x2, e5, e6
                0, 0, 7, 8, 8,  // t=4: e0 x2, e7, e8(null)
                0, 0, 8, 8, 8,  // t=5: e0 x2 (total 10!), e8 x2
            };
            const imma_chk_status st = run_moe_case("moe3_shared_all8_over8", 3, 1, 5, 1, 4, 5, 1, h_sel);
            if (st != imma_chk_status::passed) return st;
        }
        // 5b-2: mode 3 (grouped-verify MoE), shared_x=0 (down-proj style), ks=3 atomic split-K, repeated experts + null.
        {
            const std::vector<int32_t> h_sel = {0, 1, 2, 0, 1, 2, 3, 3, 8};
            const imma_chk_status st = run_moe_case("moe3_perslot_ks3", 3, 0, 3, 0, 3, 3, 3, h_sel);
            if (st != imma_chk_status::passed) return st;
        }

        // 5c: gemm<128, 64> grouped MoE prefill (grouped=1): ALL 8 codes + t_off=1 + empty tail (-1) + null e8 + cols.
        {
            const int32_t total_slots = 18;  // 2 slots per expert e0..e7 = 16, plus 2 slots for null e8
            std::vector<int8_t>  xb;
            std::vector<int32_t> xq, xsum;
            std::vector<float>   xs;
            make_x(total_slots, K, xb, xq, xs, xsum);

            // Tile table: tile 0 skipped by t_off=1; tiles 1..8 = e0..e7 (2 cols each); tile 9 = e8 (null); tile 10 = -1.
            std::vector<int32_t> h_bkt((size_t) total_slots);
            for (int32_t i = 0; i < total_slots; ++i) {
                h_bkt[(size_t) i] = total_slots - 1 - i;  // reversed scatter order
            }
            const int32_t h_tls[11 * 3] = {
                0, 0, 2,   // tile 0 (skipped by t_off=1)
                0, 0, 2,   // tile 1: e0 (plain8 + rows_map)
                1, 2, 2,   // tile 2: e1 (t2)
                2, 4, 2,   // tile 3: e2 (t2p5)
                3, 6, 2,   // tile 4: e3 (t3)
                4, 8, 2,   // tile 5: e4 (t3p5)
                5, 10, 2,  // tile 6: e5 (t4)
                6, 12, 2,  // tile 7: e6 (t5)
                7, 14, 2,  // tile 8: e7 (t6)
                8, 16, 2,  // tile 9: e8 (nullptr -> skipped)
                -1, 0, 0,  // tile 10: empty tail tile
            };
            const int32_t bt = 10;  // tiles 1..10

            std::vector<int32_t> gx_q((size_t) (bt * 64) * (K / 4), 0);
            std::vector<float>   gx_s((size_t) (bt * 64), 0.0f);
            std::vector<int32_t> gx_m((size_t) (bt * 64), 0);
            const float          sentinel = -9.5f;
            std::vector<float>   ref_pf((size_t) total_slots * N, sentinel);
            std::vector<float>   tmp_row;
            uint8_t              seen_codes = 0;

            for (int32_t lti = 0; lti < bt; ++lti) {
                const int32_t ti = 1 + lti;
                const int32_t e  = h_tls[3 * ti + 0];
                const int32_t c0 = h_tls[3 * ti + 1];
                const int32_t nc = h_tls[3 * ti + 2];
                if (e < 0 || nc <= 0) {
                    continue;
                }
                for (int32_t j = 0; j < nc; ++j) {
                    const int32_t slot = h_bkt[(size_t) (c0 + j)];
                    const int32_t rid  = lti * 64 + j;
                    std::memcpy(gx_q.data() + (size_t) rid * (K / 4), xq.data() + (size_t) slot * (K / 4), (size_t) K);
                    gx_s[(size_t) rid] = xs[(size_t) slot];
                    gx_m[(size_t) rid] = xsum[(size_t) slot];
                    if (h_ptrs[e] != nullptr) {
                        seen_codes |= imma_cov_code_bit(exps[e].sd.code);
                        host_ref_a8(exps[e], xb.data() + (size_t) slot * K, &xs[(size_t) slot], &xsum[(size_t) slot], 1,
                                    tmp_row);
                        std::memcpy(ref_pf.data() + (size_t) slot * N, tmp_row.data(), (size_t) N * 4u);
                    }
                }
            }

            dev_alloc d_bkt, d_tls, d_gxq, d_gxs, d_gxm, d_gy;
            if (!d_bkt.alloc(h_bkt.size() * 4u) || !d_tls.alloc(sizeof(h_tls)) || !d_gxq.alloc(gx_q.size() * 4u) ||
                !d_gxs.alloc(gx_s.size() * 4u) || !d_gxm.alloc(gx_m.size() * 4u) || !d_gy.alloc(ref_pf.size() * 4u)) {
                why = "moe_grouped_pf: alloc failed";
                return imma_chk_status::alloc_failed;
            }
            std::vector<float> init_gy(ref_pf.size(), sentinel);
            if (Q4G(Memcpy)(d_bkt.p, h_bkt.data(), h_bkt.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_tls.p, h_tls, sizeof(h_tls), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_gxq.p, gx_q.data(), gx_q.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_gxs.p, gx_s.data(), gx_s.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_gxm.p, gx_m.data(), gx_m.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_gy.p, init_gy.data(), init_gy.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
                why = "moe_grouped_pf: upload failed";
                return imma_chk_status::mismatch_or_err;
            }
            q4a_fitq_imma_gemm pf{};
            pf.mm.w.type         = q4::T_FITQ;
            pf.mm.w.n_in         = K;
            pf.mm.w.n_out        = N;
            pf.mm.w.experts      = reinterpret_cast<const uint8_t * const *>(d_tab.p);
            pf.mm.w.fitq         = reinterpret_cast<const q4_fitq_slice_desc *>(d_sds.p);
            pf.mm.w.fitq_rot_out = 128;
            pf.mm.y              = reinterpret_cast<float *>(d_gy.p);
            pf.mm.ldy            = N;
            pf.mm.T              = total_slots;
            pf.mm.cols           = reinterpret_cast<const int32_t *>(d_bkt.p);
            pf.mm.tiles          = reinterpret_cast<const int32_t *>(d_tls.p);
            pf.mm.n_tiles        = 11;
            pf.mm.max_experts    = 9;
            pf.xq                = reinterpret_cast<const int32_t *>(d_gxq.p);
            pf.x_scale           = reinterpret_cast<const float *>(d_gxs.p);
            pf.x_sum             = reinterpret_cast<const int32_t *>(d_gxm.p);
            pf.t_off             = 1;
            pf.t_count           = bt;
            pf.grouped           = 1;
            if (!launch_gemm(pf, 64, dim3(1u, (unsigned) bt, 1u)) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
                why = "moe_grouped_pf: gemm launch/sync error";
                return imma_chk_status::mismatch_or_err;
            }
            std::vector<float> got_pf(ref_pf.size(), 0.0f);
            if (Q4G(Memcpy)(got_pf.data(), d_gy.p, got_pf.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
                why = "moe_grouped_pf: download failed";
                return imma_chk_status::mismatch_or_err;
            }
            if (!bits_equal(got_pf, ref_pf)) {
                why = "moe_grouped_pf: bit mismatch vs host integer reference";
                return imma_chk_status::mismatch_or_err;
            }
            ++cov.cases_verified;
            cov.codes[cov_gemm64_group] |= seen_codes;
            cov.features |= cov_feat_gemm_grouped_null;
        }

        // 5d: gemm<128, 64> grouped MoE prefill with shared-input k0_div > 1 (6 unique tokens x k0=3 = 18 slots).
        {
            const int32_t        n_tok       = 6;
            const int32_t        k0_div      = 3;
            const int32_t        total_slots = n_tok * k0_div;
            std::vector<int8_t>  xb;
            std::vector<int32_t> xq, xsum;
            std::vector<float>   xs;
            make_x(n_tok, K, xb, xq, xs, xsum);

            std::vector<int32_t> h_bkt((size_t) total_slots);
            for (int32_t i = 0; i < total_slots; ++i) {
                h_bkt[(size_t) i] = total_slots - 1 - i;
            }
            const int32_t h_tls[11 * 3] = {
                0, 0, 2,   // tile 0 (skipped by t_off=1)
                0, 0, 2,   // tile 1: e0 (plain8 + rows_map)
                1, 2, 2,   // tile 2: e1 (t2)
                2, 4, 2,   // tile 3: e2 (t2p5)
                3, 6, 2,   // tile 4: e3 (t3)
                4, 8, 2,   // tile 5: e4 (t3p5)
                5, 10, 2,  // tile 6: e5 (t4)
                6, 12, 2,  // tile 7: e6 (t5)
                7, 14, 2,  // tile 8: e7 (t6)
                8, 16, 2,  // tile 9: e8 (nullptr -> skipped)
                -1, 0, 0,  // tile 10: empty tail tile
            };
            const int32_t      bt       = 10;
            const float        sentinel = -11.25f;
            std::vector<float> ref_pf((size_t) total_slots * N, sentinel);
            std::vector<float> tmp_row;

            for (int32_t lti = 0; lti < bt; ++lti) {
                const int32_t ti = 1 + lti;
                const int32_t e  = h_tls[3 * ti + 0];
                const int32_t c0 = h_tls[3 * ti + 1];
                const int32_t nc = h_tls[3 * ti + 2];
                if (e < 0 || nc <= 0 || h_ptrs[e] == nullptr) {
                    continue;
                }
                for (int32_t j = 0; j < nc; ++j) {
                    const int32_t slot = h_bkt[(size_t) (c0 + j)];
                    const int32_t tok  = slot / k0_div;
                    host_ref_a8(exps[e], xb.data() + (size_t) tok * K, &xs[(size_t) tok], &xsum[(size_t) tok], 1,
                                tmp_row);
                    std::memcpy(ref_pf.data() + (size_t) slot * N, tmp_row.data(), (size_t) N * 4u);
                }
            }

            dev_alloc d_bkt, d_tls, d_xq, d_xs, d_xm, d_gy;
            if (!d_bkt.alloc(h_bkt.size() * 4u) || !d_tls.alloc(sizeof(h_tls)) || !d_xq.alloc(xq.size() * 4u) ||
                !d_xs.alloc(xs.size() * 4u) || !d_xm.alloc(xsum.size() * 4u) || !d_gy.alloc(ref_pf.size() * 4u)) {
                why = "moe_grouped_pf_k0div: alloc failed";
                return imma_chk_status::alloc_failed;
            }
            std::vector<float> init_gy(ref_pf.size(), sentinel);
            if (Q4G(Memcpy)(d_bkt.p, h_bkt.data(), h_bkt.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_tls.p, h_tls, sizeof(h_tls), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_xq.p, xq.data(), xq.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_xs.p, xs.data(), xs.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_xm.p, xsum.data(), xsum.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memcpy)(d_gy.p, init_gy.data(), init_gy.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
                why = "moe_grouped_pf_k0div: upload failed";
                return imma_chk_status::mismatch_or_err;
            }
            q4a_fitq_imma_gemm pf{};
            pf.mm.w.type         = q4::T_FITQ;
            pf.mm.w.n_in         = K;
            pf.mm.w.n_out        = N;
            pf.mm.w.experts      = reinterpret_cast<const uint8_t * const *>(d_tab.p);
            pf.mm.w.fitq         = reinterpret_cast<const q4_fitq_slice_desc *>(d_sds.p);
            pf.mm.w.fitq_rot_out = 128;
            pf.mm.y              = reinterpret_cast<float *>(d_gy.p);
            pf.mm.ldy            = N;
            pf.mm.T              = total_slots;
            pf.mm.cols           = reinterpret_cast<const int32_t *>(d_bkt.p);
            pf.mm.tiles          = reinterpret_cast<const int32_t *>(d_tls.p);
            pf.mm.n_tiles        = 11;
            pf.mm.max_experts    = 9;
            pf.xq                = reinterpret_cast<const int32_t *>(d_xq.p);
            pf.x_scale           = reinterpret_cast<const float *>(d_xs.p);
            pf.x_sum             = reinterpret_cast<const int32_t *>(d_xm.p);
            pf.t_off             = 1;
            pf.t_count           = bt;
            pf.grouped           = 1;
            pf.k0_div            = k0_div;
            if (!launch_gemm(pf, 64, dim3(1u, (unsigned) bt, 1u)) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
                why = "moe_grouped_pf_k0div: gemm launch/sync error";
                return imma_chk_status::mismatch_or_err;
            }
            std::vector<float> got_pf(ref_pf.size(), 0.0f);
            if (Q4G(Memcpy)(got_pf.data(), d_gy.p, got_pf.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
                why = "moe_grouped_pf_k0div: download failed";
                return imma_chk_status::mismatch_or_err;
            }
            if (!bits_equal(got_pf, ref_pf)) {
                why = "moe_grouped_pf_k0div: bit mismatch vs host integer reference";
                return imma_chk_status::mismatch_or_err;
            }
            ++cov.cases_verified;
            cov.features |= cov_feat_gemm_grouped_k0div;
        }
    }

    if (out_cov != nullptr) {
        *out_cov = cov;
    }
    std::string missing;
    if (!cov.complete(&missing)) {
        why = "self-check coverage incomplete: " + missing;
        return imma_chk_status::mismatch_or_err;
    }
    return imma_chk_status::passed;
}

}  // namespace q4k_imma_chk

#endif  // Q4K_FITQ_IMMA_HOST_ENABLED
