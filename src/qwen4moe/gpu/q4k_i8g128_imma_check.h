// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_i8g128_imma_check.h - FITQ-only per-device start-up self-check for the cc >= 8.0 INT8 IMMA T_I8G128
// dense prompt path (gpu/q4k_i8g128_imma.h).
// Runs once per capable device when a FITQ model is loaded (never for GGUF) and bit-verifies EVERY dispatchable
// T_I8G128 IMMA kernel variant, epilogue form, and shape/feature class against an independent host integer reference:
//   - gemm<128, 64, 256>: multi-group (ng >= 4, double-buffer reuse), >= 2 N-tiles (T > 64), swizzle wrap (n_m > gm),
//     odd N (N % 128 != 0), q4_epi_none & q4_epi_scale
//   - gemm<64, 128, 256>: multi-group (ng >= 4), >= 2 N-tiles (T > 128), swizzle wrap, odd N, q4_epi_col
//   - gemm<32, 64, 128>:  multi-group (ng >= 4) & single-group (ng == 1), >= 2 N-tiles (T > 64), swizzle wrap, odd N,
//     q4_epi_scale_silu_lo (single & split y2)
//   - hc_mix4<256>:       multi-group (ng >= 4) & single-group (ng == 1), >= 2 N-tiles (T > 64), odd E (E > 32,
//     E % 32 != 0), w_up.scale != 1.0f
// Tracks every executed variant in i8g128_selftest_coverage and fails if any dispatchable variant is unexercised.
// Distinguishes temporary allocation failures (not cached process-wide) from verification/runtime failures.

#pragma once

#include "q4k_i8g128_imma.h"

#if Q4K_I8G128_IMMA_HOST_ENABLED

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace q4k_i8_imma_chk {

enum class chk_status : int {
    passed          = 0,
    mismatch_or_err = 1,
    alloc_failed    = 2,
};

enum cov_kernel : uint32_t {
    cov_gemm_128_64  = 1u << 0,
    cov_gemm_64_128  = 1u << 1,
    cov_gemm_32_64   = 1u << 2,
    cov_hc_mix4      = 1u << 3,
    cov_all_kernels  = (1u << 4) - 1u,
};

enum cov_feat : uint32_t {
    cov_feat_128_64_multi_grp = 1u << 0,
    cov_feat_128_64_2ntiles   = 1u << 1,
    cov_feat_128_64_swz_wrap  = 1u << 2,
    cov_feat_128_64_odd_n     = 1u << 3,
    cov_feat_64_128_multi_grp = 1u << 4,
    cov_feat_64_128_2ntiles   = 1u << 5,
    cov_feat_64_128_swz_wrap  = 1u << 6,
    cov_feat_32_64_multi_grp  = 1u << 7,
    cov_feat_32_64_2ntiles    = 1u << 8,
    cov_feat_32_64_swz_wrap   = 1u << 9,
    cov_feat_32_64_ng1        = 1u << 10,
    cov_feat_mix4_multi_grp   = 1u << 11,
    cov_feat_mix4_2ntiles     = 1u << 12,
    cov_feat_mix4_odd_e       = 1u << 13,
    cov_feat_mix4_scale       = 1u << 14,
    cov_feat_mix4_ng1         = 1u << 15,
    cov_feat_all_required     = (1u << 16) - 1u,
};

constexpr uint8_t cov_all_epis = 0x1Fu;  // none, scale, col, silu_lo(single), silu_lo(y2)

inline uint8_t cov_epi_bit(int32_t epi, bool has_y2) {
    if (epi == q4_epi_none) return 1u << 0;
    if (epi == q4_epi_scale) return 1u << 1;
    if (epi == q4_epi_col) return 1u << 2;
    if (epi == q4_epi_scale_silu_lo) return has_y2 ? (uint8_t) (1u << 4) : (uint8_t) (1u << 3);
    return 0u;
}

struct i8g128_selftest_coverage {
    uint32_t kernels        = 0u;
    uint8_t  epi_mask       = 0u;
    uint32_t features       = 0u;
    uint32_t cases_verified = 0u;

    bool complete(std::string * missing_desc = nullptr) const {
        if ((kernels & cov_all_kernels) != cov_all_kernels) {
            if (missing_desc != nullptr) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "missing kernel mask 0x%x",
                              (unsigned) (cov_all_kernels & ~kernels));
                *missing_desc = buf;
            }
            return false;
        }
        if ((epi_mask & cov_all_epis) != cov_all_epis) {
            if (missing_desc != nullptr) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "missing epilogue mask 0x%02x",
                              (unsigned) (cov_all_epis & ~epi_mask));
                *missing_desc = buf;
            }
            return false;
        }
        if ((features & cov_feat_all_required) != cov_feat_all_required) {
            if (missing_desc != nullptr) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "missing feature mask 0x%x",
                              (unsigned) (cov_feat_all_required & ~features));
                *missing_desc = buf;
            }
            return false;
        }
        return true;
    }
};

inline uint32_t next_u32(uint64_t & st) {
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    return (uint32_t) ((st * 2685821657736338717ull) >> 32);
}

inline void fill_i8g128_rows(uint64_t & rng, int32_t n_rows, int32_t K, std::vector<uint8_t> & buf, uint64_t & rb) {
    rb             = q4_i8g128_row_bytes(K);
    const int32_t ng = K >> 7;
    buf.assign((size_t) ((uint64_t) n_rows * rb), 0u);
    for (int32_t r = 0; r < n_rows; ++r) {
        uint8_t * row = buf.data() + (uint64_t) r * rb;
        int8_t *  q   = reinterpret_cast<int8_t *>(row);
        float *   sc  = reinterpret_cast<float *>(row + K);
        for (int32_t k = 0; k < K; ++k) {
            const uint32_t u = next_u32(rng);
            // Cover full signed range [-127, 127], including extremes and zeros.
            int32_t v = (int32_t) (u % 255u) - 127;
            if ((u & 0x3F00u) == 0u) {
                v = 0;
            }
            q[k] = (int8_t) v;
        }
        for (int32_t g = 0; g < ng; ++g) {
            const uint32_t u = next_u32(rng);
            sc[g]            = 0.0015f + 0.015f * ((float) (u & 1023u) * (1.0f / 1024.0f));
        }
    }
}

inline void host_ref_i8g128_gemm(const uint8_t * w, uint64_t w_rb, int32_t N, int32_t K, const uint8_t * xq,
                                 uint64_t xq_rb, int32_t T, int32_t ldy, std::vector<float> & y,
                                 int32_t epi = q4_epi_none, float alpha = 1.0f, int32_t n_lo = 0,
                                 const float * col_scale = nullptr, int32_t col_scale_off = 0,
                                 std::vector<float> * y2 = nullptr, int32_t ldy2 = 0) {
    const int32_t ng = K >> 7;
    y.assign((size_t) T * (size_t) ldy, 0.0f);
    if (y2 != nullptr) {
        y2->assign((size_t) T * (size_t) ldy2, 0.0f);
    }
    for (int32_t t = 0; t < T; ++t) {
        const uint8_t * xr  = xq + (uint64_t) t * xq_rb;
        const int8_t *  xq8 = reinterpret_cast<const int8_t *>(xr);
        const float *   xsc = reinterpret_cast<const float *>(xr + K);
        for (int32_t r = 0; r < N; ++r) {
            const uint8_t * wr  = w + (uint64_t) r * w_rb;
            const int8_t *  wq8 = reinterpret_cast<const int8_t *>(wr);
            const float *   wsc = reinterpret_cast<const float *>(wr + K);
            float           acc = 0.0f;
            for (int32_t g = 0; g < ng; ++g) {
                int32_t ig = 0;
                const int32_t k0 = g * 128;
                for (int32_t k = 0; k < 128; ++k) {
                    ig += (int32_t) wq8[k0 + k] * (int32_t) xq8[k0 + k];
                }
                acc = std::fmaf((float) ig, wsc[g] * xsc[g], acc);
            }
            if (epi == q4_epi_scale) {
                acc = acc * alpha;
            } else if (epi == q4_epi_col) {
                acc = acc * col_scale[col_scale_off + t];
            } else if (epi == q4_epi_scale_silu_lo) {
                acc = acc * alpha;
                if (r < n_lo) {
                    acc = q4x_silu(acc);
                } else if (y2 != nullptr) {
                    (*y2)[(size_t) t * (size_t) ldy2 + (size_t) (r - n_lo)] = acc;
                    continue;
                }
            }
            y[(size_t) t * (size_t) ldy + (size_t) r] = acc;
        }
    }
}

inline void host_ref_i8g128_hc_mix4(const uint8_t * w, uint64_t w_rb, float w_scale, int32_t E, int32_t K,
                                    const uint8_t * xq, uint64_t xq_rb, const float * xn, int32_t ldx, int32_t T,
                                    int32_t ldm, std::vector<float> & mixed) {
    const int32_t ng = K >> 7;
    mixed.assign((size_t) T * (size_t) ldm, 0.0f);
    for (int32_t t = 0; t < T; ++t) {
        const uint8_t * xr  = xq + (uint64_t) t * xq_rb;
        const int8_t *  xq8 = reinterpret_cast<const int8_t *>(xr);
        const float *   xsc = reinterpret_cast<const float *>(xr + K);
        for (int32_t e = 0; e < E; ++e) {
            float v[4] = {};
            for (int32_t s = 0; s < 4; ++s) {
                const uint8_t * wr   = w + (uint64_t) (s * E + e) * w_rb;
                const int8_t *  wq8  = reinterpret_cast<const int8_t *>(wr);
                const float *   wsc  = reinterpret_cast<const float *>(wr + K);
                float           gate = 0.0f;
                for (int32_t g = 0; g < ng; ++g) {
                    int32_t       ig = 0;
                    const int32_t k0 = g * 128;
                    for (int32_t k = 0; k < 128; ++k) {
                        ig += (int32_t) wq8[k0 + k] * (int32_t) xq8[k0 + k];
                    }
                    gate = std::fmaf((float) ig, wsc[g] * xsc[g], gate);
                }
                const float x = xn[(size_t) t * (size_t) ldx + (size_t) s * (size_t) E + (size_t) e];
                v[s]          = x * q4x_sigmoid(gate * w_scale);
            }
            mixed[(size_t) t * (size_t) ldm + (size_t) e] = ((v[0] + v[1]) + (v[2] + v[3])) * 0.25f;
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

// Runs the complete bit-exact self-check on the current device using the provided launchers.
// Populates out_cov (if non-null) with the exact executed variant bitmasks and verifies completeness.
template <class LaunchGemm, class LaunchMix4>
chk_status run_i8g128_imma_selftest(LaunchGemm launch_gemm, LaunchMix4 launch_mix4, std::string & why,
                                    bool inject_fault = false, i8g128_selftest_coverage * out_cov = nullptr,
                                    bool inject_alloc_fail = false) {
    uint64_t                 rng = 0x5E1F7E57D8180001ull;
    i8g128_selftest_coverage cov{};
    if (out_cov != nullptr) {
        *out_cov = cov;
    }

    auto check_gemm = [&](const char * tag, int32_t bm, int32_t bn, int32_t N, int32_t K, int32_t T, int32_t gm,
                          int32_t epi, float alpha, int32_t n_lo, bool use_y2, bool fault_here) -> chk_status {
        std::vector<uint8_t> h_w, h_xq;
        uint64_t             w_rb = 0, xq_rb = 0;
        fill_i8g128_rows(rng, N, K, h_w, w_rb);
        fill_i8g128_rows(rng, T, K, h_xq, xq_rb);

        const int32_t      ldy   = (use_y2 ? n_lo : N) + 5;
        const int32_t      n_hi  = use_y2 ? (N - n_lo) : 0;
        const int32_t      ldy2  = use_y2 ? (n_hi + 3) : 0;
        const int32_t      c_off = 3;
        std::vector<float> h_col;
        if (epi == q4_epi_col) {
            h_col.resize((size_t) (c_off + T));
            for (size_t i = 0; i < h_col.size(); ++i) {
                h_col[i] = 0.25f + 1.5f * ((float) (next_u32(rng) & 1023u) * (1.0f / 1024.0f));
            }
        }

        std::vector<float> ref_y, ref_y2;
        host_ref_i8g128_gemm(h_w.data(), w_rb, N, K, h_xq.data(), xq_rb, T, ldy, ref_y, epi, alpha, n_lo,
                             h_col.empty() ? nullptr : h_col.data(), c_off, use_y2 ? &ref_y2 : nullptr, ldy2);

        dev_alloc d_w, d_xq, d_y, d_y2, d_col;
        if (inject_alloc_fail || !d_w.alloc(h_w.size()) || !d_xq.alloc(h_xq.size()) ||
            !d_y.alloc(ref_y.size() * sizeof(float)) ||
            (use_y2 && !d_y2.alloc(ref_y2.size() * sizeof(float))) ||
            (!h_col.empty() && !d_col.alloc(h_col.size() * sizeof(float)))) {
            why = std::string(tag) + ": device alloc failed";
            return chk_status::alloc_failed;
        }
        if (Q4G(Memcpy)(d_w.p, h_w.data(), h_w.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xq.p, h_xq.data(), h_xq.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memset)(d_y.p, 0, ref_y.size() * sizeof(float)) != Q4G(Success) ||
            (use_y2 && Q4G(Memset)(d_y2.p, 0, ref_y2.size() * sizeof(float)) != Q4G(Success)) ||
            (!h_col.empty() &&
             Q4G(Memcpy)(d_col.p, h_col.data(), h_col.size() * sizeof(float), Q4G(MemcpyHostToDevice)) !=
                 Q4G(Success))) {
            why = std::string(tag) + ": H2D/memset failed";
            return chk_status::mismatch_or_err;
        }

        q4a_i8g128_imma_gemm ga{};
        ga.mm.w.data      = static_cast<const uint8_t *>(d_w.p);
        ga.mm.w.type      = q4::T_I8G128;
        ga.mm.w.n_in      = K;
        ga.mm.w.n_out     = N;
        ga.mm.w.row_bytes = w_rb;
        ga.mm.y           = static_cast<float *>(d_y.p);
        ga.mm.ldy         = ldy;
        ga.mm.T           = T;
        ga.mm.epi         = epi;
        ga.mm.alpha       = alpha;
        ga.mm.n_lo        = n_lo;
        if (epi == q4_epi_col) {
            ga.mm.col_scale = static_cast<const float *>(d_col.p) + c_off;
        }
        if (use_y2) {
            ga.mm.y2   = static_cast<float *>(d_y2.p);
            ga.mm.ldy2 = ldy2;
        }
        ga.xq    = static_cast<const uint8_t *>(d_xq.p);
        ga.xq_rb = xq_rb;
        ga.gm    = gm;

        if (!launch_gemm(bm, bn, ga)) {
            why = std::string(tag) + ": launch failed";
            return chk_status::mismatch_or_err;
        }
        if (Q4G(DeviceSynchronize)() != Q4G(Success)) {
            why = std::string(tag) + ": DeviceSynchronize failed";
            return chk_status::mismatch_or_err;
        }

        std::vector<float> got_y(ref_y.size(), 0.0f);
        if (Q4G(Memcpy)(got_y.data(), d_y.p, got_y.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
            why = std::string(tag) + ": D2H failed";
            return chk_status::mismatch_or_err;
        }
        if (fault_here && !got_y.empty()) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &got_y[0], sizeof(bits));
            bits ^= 1u;
            std::memcpy(&got_y[0], &bits, sizeof(bits));
        }
        if (!bits_equal(got_y, ref_y)) {
            why = std::string(tag) + ": y mismatch vs integer reference";
            return chk_status::mismatch_or_err;
        }
        if (use_y2) {
            std::vector<float> got_y2(ref_y2.size(), 0.0f);
            if (Q4G(Memcpy)(got_y2.data(), d_y2.p, got_y2.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) !=
                Q4G(Success)) {
                why = std::string(tag) + ": y2 D2H failed";
                return chk_status::mismatch_or_err;
            }
            if (!bits_equal(got_y2, ref_y2)) {
                why = std::string(tag) + ": y2 mismatch vs integer reference";
                return chk_status::mismatch_or_err;
            }
        }

        const int32_t ng  = K >> 7;
        const int32_t n_m = (N + bm - 1) / bm;
        cov.epi_mask |= cov_epi_bit(epi, use_y2);
        if (bm == 128 && bn == 64) {
            cov.kernels |= cov_gemm_128_64;
            if (ng >= 4) cov.features |= cov_feat_128_64_multi_grp;
            if (T > 64) cov.features |= cov_feat_128_64_2ntiles;
            if (gm > 1 && n_m > gm) cov.features |= cov_feat_128_64_swz_wrap;
            if ((N % 128) != 0) cov.features |= cov_feat_128_64_odd_n;
        } else if (bm == 64 && bn == 128) {
            cov.kernels |= cov_gemm_64_128;
            if (ng >= 4) cov.features |= cov_feat_64_128_multi_grp;
            if (T > 128) cov.features |= cov_feat_64_128_2ntiles;
            if (gm > 1 && n_m > gm) cov.features |= cov_feat_64_128_swz_wrap;
        } else if (bm == 32 && bn == 64) {
            cov.kernels |= cov_gemm_32_64;
            if (ng >= 4) cov.features |= cov_feat_32_64_multi_grp;
            if (ng == 1) cov.features |= cov_feat_32_64_ng1;
            if (T > 64) cov.features |= cov_feat_32_64_2ntiles;
            if (gm > 1 && n_m > gm) cov.features |= cov_feat_32_64_swz_wrap;
        }
        ++cov.cases_verified;
        return chk_status::passed;
    };

    auto check_mix4 = [&](const char * tag, int32_t E, int32_t K, int32_t T, float w_scale) -> chk_status {
        std::vector<uint8_t> h_w, h_xq;
        uint64_t             w_rb = 0, xq_rb = 0;
        fill_i8g128_rows(rng, 4 * E, K, h_w, w_rb);
        fill_i8g128_rows(rng, T, K, h_xq, xq_rb);

        const int32_t      ldx = 4 * E + 7;
        const int32_t      ldm = E + 5;
        std::vector<float> h_xn((size_t) T * (size_t) ldx, 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t i = 0; i < 4 * E; ++i) {
                const uint32_t u = next_u32(rng);
                h_xn[(size_t) t * (size_t) ldx + (size_t) i] =
                    ((float) ((int32_t) (u & 2047u) - 1024)) * (1.0f / 512.0f);
            }
        }

        std::vector<float> ref_m;
        host_ref_i8g128_hc_mix4(h_w.data(), w_rb, w_scale, E, K, h_xq.data(), xq_rb, h_xn.data(), ldx, T, ldm, ref_m);

        dev_alloc d_w, d_xq, d_xn, d_m;
        if (inject_alloc_fail || !d_w.alloc(h_w.size()) || !d_xq.alloc(h_xq.size()) ||
            !d_xn.alloc(h_xn.size() * sizeof(float)) || !d_m.alloc(ref_m.size() * sizeof(float))) {
            why = std::string(tag) + ": device alloc failed";
            return chk_status::alloc_failed;
        }
        if (Q4G(Memcpy)(d_w.p, h_w.data(), h_w.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xq.p, h_xq.data(), h_xq.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xn.p, h_xn.data(), h_xn.size() * sizeof(float), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memset)(d_m.p, 0, ref_m.size() * sizeof(float)) != Q4G(Success)) {
            why = std::string(tag) + ": H2D/memset failed";
            return chk_status::mismatch_or_err;
        }

        q4a_i8g128_imma_hc_mix4 ma{};
        ma.mix.w_up.data      = static_cast<const uint8_t *>(d_w.p);
        ma.mix.w_up.type      = q4::T_I8G128;
        ma.mix.w_up.n_in      = K;
        ma.mix.w_up.n_out     = 4 * E;
        ma.mix.w_up.row_bytes = w_rb;
        ma.mix.w_up.scale     = w_scale;
        ma.mix.xn             = static_cast<const float *>(d_xn.p);
        ma.mix.mixed          = static_cast<float *>(d_m.p);
        ma.mix.ldx            = ldx;
        ma.mix.ldm            = ldm;
        ma.mix.T              = T;
        ma.mix.hc             = 4;
        ma.mix.n_embd         = E;
        ma.xq                 = static_cast<const uint8_t *>(d_xq.p);
        ma.xq_rb              = xq_rb;

        if (!launch_mix4(ma)) {
            why = std::string(tag) + ": launch failed";
            return chk_status::mismatch_or_err;
        }
        if (Q4G(DeviceSynchronize)() != Q4G(Success)) {
            why = std::string(tag) + ": DeviceSynchronize failed";
            return chk_status::mismatch_or_err;
        }

        std::vector<float> got_m(ref_m.size(), 0.0f);
        if (Q4G(Memcpy)(got_m.data(), d_m.p, got_m.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
            why = std::string(tag) + ": D2H failed";
            return chk_status::mismatch_or_err;
        }
        if (!bits_equal(got_m, ref_m)) {
            why = std::string(tag) + ": mixed mismatch vs integer reference";
            return chk_status::mismatch_or_err;
        }

        const int32_t ng = K >> 7;
        cov.kernels |= cov_hc_mix4;
        if (ng >= 4) cov.features |= cov_feat_mix4_multi_grp;
        if (ng == 1) cov.features |= cov_feat_mix4_ng1;
        if (T > 64) cov.features |= cov_feat_mix4_2ntiles;
        if (E > 32 && (E % 32) != 0) cov.features |= cov_feat_mix4_odd_e;
        if (w_scale != 1.0f) cov.features |= cov_feat_mix4_scale;
        ++cov.cases_verified;
        return chk_status::passed;
    };

    chk_status st = chk_status::passed;
    // Case 1: <128, 64> multi-group (ng=4), 2 N-tiles (T=69), swizzle wrap (N=384, 3 tiles > gm=2), epi_none.
    st = check_gemm("i8_gemm_128_64_swz", 128, 64, 384, 512, 69, 2, q4_epi_none, 1.0f, 0, false, inject_fault);
    if (st != chk_status::passed) return st;

    // Case 2: <128, 64> odd N (147), epi_scale.
    st = check_gemm("i8_gemm_128_64_odd", 128, 64, 147, 256, 17, 1, q4_epi_scale, 0.73f, 0, false, false);
    if (st != chk_status::passed) return st;

    // Case 3: <64, 128> multi-group (ng=4), 2 N-tiles (T=131), swizzle wrap (N=195, 4 tiles > gm=2), epi_col.
    st = check_gemm("i8_gemm_64_128_col", 64, 128, 195, 512, 131, 2, q4_epi_col, 1.0f, 0, false, false);
    if (st != chk_status::passed) return st;

    // Case 4: <32, 64> multi-group (ng=4), 2 N-tiles (T=69), swizzle wrap (N=99, 4 tiles > gm=2), silu_lo single.
    st = check_gemm("i8_gemm_32_64_silu", 32, 64, 99, 512, 69, 2, q4_epi_scale_silu_lo, 0.61f, 52, false, false);
    if (st != chk_status::passed) return st;

    // Case 5: <32, 64> single-group (ng=1), odd N (48), silu_lo split y2.
    st = check_gemm("i8_gemm_32_64_y2", 32, 64, 48, 128, 13, 1, q4_epi_scale_silu_lo, 1.15f, 32, true, false);
    if (st != chk_status::passed) return st;

    // Case 6: hc_mix4 multi-group (ng=4), 2 N-tiles (T=69), odd E (75), non-unit w_up.scale.
    st = check_mix4("i8_hc_mix4_multi", 75, 512, 69, 0.83f);
    if (st != chk_status::passed) return st;

    // Case 7: hc_mix4 single-group (ng=1), exact E=32, unit scale.
    st = check_mix4("i8_hc_mix4_ng1", 32, 128, 11, 1.0f);
    if (st != chk_status::passed) return st;

    if (out_cov != nullptr) {
        *out_cov = cov;
    }
    std::string missing;
    if (!cov.complete(&missing)) {
        why = "self-check coverage incomplete: " + missing;
        return chk_status::mismatch_or_err;
    }
    return chk_status::passed;
}

}  // namespace q4k_i8_imma_chk

#endif  // Q4K_I8G128_IMMA_HOST_ENABLED
