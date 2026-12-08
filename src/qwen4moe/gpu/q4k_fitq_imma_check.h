// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_imma_check.h - Start-up device self-check for the cc >= 8.0 INT8 IMMA FITQ fast path.
// Runs once per capable device at context creation (cheap, well under 1 s) across every IMMA variant:
//   - decode T=1 (ks=1 and atomic split-K ks=2)
//   - verify windows T=4 (mv<1>) and T=11 (mv<2>)
//   - device-grouped verify MoE (group_slots + mv<1> mode 3 with repeated experts)
//   - prompt GEMM BN=64 (dense and grouped MoE prefill) and BN=128 (2-pass epilogue)
//   - all 8 code types (plain8, t2..t6), rows_map, out_signs, rot_out = 1 / 16 / 128, epilogues, odd shapes
// Compares every output float bit-for-bit against an independent host integer reference. Any mismatch or runtime
// error disables IMMA for that device so it falls back to the proven shared path (printing one line to stderr).
// Switch: MAYA_Q4_FITQ_IMMA=auto|off|on (default: auto).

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

// Deterministic SplitMix64 PRNG (self-contained, zero external dependencies).
inline uint32_t next_u32(uint64_t & st) {
    st += 0x9e3779b97f4a7c15ull;
    uint64_t z = st;
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t) ((z ^ (z >> 31)) & 0xFFFFFFFFull);
}

inline uint16_t f32_to_f16_simple(float f) {
    // Positive normal helper for synthetic s_row in [0.02f, 0.2f].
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
    out.K         = K;
    out.N         = N;
    out.rmap      = rmap;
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
                        std::vector<float> & out, int32_t epi = q4_epi_none, float alpha = 1.0f, int32_t n_lo = 0) {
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

    out.assign((size_t) T * (size_t) N, 0.0f);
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
            } else if (epi == q4_epi_scale_silu_lo) {
                v = v * alpha;
                if (r < n_lo) {
                    v = q4x_silu(v);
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
// Returns true iff every variant matches the host integer reference bit-for-bit.
template <class LaunchGroup, class LaunchMv, class LaunchGemm>
bool run_imma_selftest(LaunchGroup launch_group, LaunchMv launch_mv, LaunchGemm launch_gemm, std::string & why,
                       bool inject_fault = false) {
    uint64_t rng = 0x5E1F7E5780C0DE01ull;

    // Small temporary split-K workspace owned by this check (freed on return).
    dev_alloc d_acc, d_cnt;
    const size_t acc_bytes = 16u * 16u * 128u * sizeof(int32_t);
    const size_t cnt_bytes = 16u * sizeof(uint32_t);
    if (!d_acc.alloc(acc_bytes) || !d_cnt.alloc(cnt_bytes) || Q4G(Memset)(d_acc.p, 0, acc_bytes) != Q4G(Success) ||
        Q4G(Memset)(d_cnt.p, 0, cnt_bytes) != Q4G(Success)) {
        why = "alloc split-K workspace failed";
        return false;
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
                const int8_t v          = (int8_t) ((int32_t) (next_u32(rng) % 255u) - 127);
                xb[(size_t) t * K + k]  = v;
                s += (int32_t) v;
            }
            xsum[(size_t) t] = s;
            xs[(size_t) t]   = 0.004f + 0.015f * ((float) (next_u32(rng) & 255u) * (1.0f / 256.0f));
        }
        std::memcpy(xq.data(), xb.data(), xb.size());
    };

    auto check_dense = [&](const char * tag, int8_t code, int32_t K, int32_t N, int32_t rot_out, int32_t T, int32_t ks,
                           int32_t bn, int32_t epi, float alpha, int32_t n_lo, int32_t raw_N,
                           const std::vector<int32_t> & rmap, int32_t rblk) -> bool {
        const host_mat hm = make_mat(rng, code, K, N, rot_out, raw_N, rmap, rblk);
        std::vector<int8_t>  xb;
        std::vector<int32_t> xq, xsum;
        std::vector<float>   xs, ref;
        make_x(T, K, xb, xq, xs, xsum);
        host_ref_a8(hm, xb.data(), xs.data(), xsum.data(), T, ref, epi, alpha, n_lo);

        dev_alloc d_span, d_rmap, d_sd, d_xq, d_xs, d_xsum, d_y;
        q4_fitq_slice_desc sd = hm.sd;
        if (!d_span.alloc(hm.span.size()) ||
            Q4G(Memcpy)(d_span.p, hm.span.data(), hm.span.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = std::string(tag) + ": upload span failed";
            return false;
        }
        if (!hm.rmap.empty()) {
            if (!d_rmap.alloc(hm.rmap.size() * 4u) ||
                Q4G(Memcpy)(d_rmap.p, hm.rmap.data(), hm.rmap.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
                why = std::string(tag) + ": upload rows_map failed";
                return false;
            }
            sd.rows_map = reinterpret_cast<const int32_t *>(d_rmap.p);
        }
        if (!d_sd.alloc(sizeof(sd)) || Q4G(Memcpy)(d_sd.p, &sd, sizeof(sd), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            !d_xq.alloc(xq.size() * 4u) ||
            Q4G(Memcpy)(d_xq.p, xq.data(), xq.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            !d_xs.alloc(xs.size() * 4u) ||
            Q4G(Memcpy)(d_xs.p, xs.data(), xs.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            !d_xsum.alloc(xsum.size() * 4u) ||
            Q4G(Memcpy)(d_xsum.p, xsum.data(), xsum.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            !d_y.alloc(ref.size() * 4u)) {
            why = std::string(tag) + ": upload inputs failed";
            return false;
        }

        q4a_mm mm{};
        mm.w.type         = q4::T_FITQ;
        mm.w.n_in         = K;
        mm.w.n_out        = N;
        mm.w.data         = reinterpret_cast<const uint8_t *>(d_span.p);
        mm.w.fitq         = reinterpret_cast<const q4_fitq_slice_desc *>(d_sd.p);
        mm.w.fitq_rot_in  = 1;
        mm.w.fitq_rot_out = rot_out;
        mm.y              = reinterpret_cast<float *>(d_y.p);
        mm.ldy            = N;
        mm.T              = T;
        mm.epi            = epi;
        mm.alpha          = alpha;
        mm.n_lo           = n_lo;

        const int32_t n_slabs = (N + 127) >> 7;
        if (bn == 0) {
            const int32_t tn_tiles = (T <= 8) ? 1 : 2;
            q4a_fitq_imma_mv ia{};
            ia.mm       = mm;
            ia.xq       = reinterpret_cast<const int32_t *>(d_xq.p);
            ia.x_scale  = reinterpret_cast<const float *>(d_xs.p);
            ia.x_sum    = reinterpret_cast<const int32_t *>(d_xsum.p);
            ia.acc_i32  = reinterpret_cast<int32_t *>(d_acc.p);
            ia.done_cnt = reinterpret_cast<uint32_t *>(d_cnt.p);
            ia.t_off    = 0;
            ia.t_count  = T;
            ia.ks       = ks;
            ia.mode     = 0;
            if (!launch_mv(ia, tn_tiles, (unsigned) n_slabs, (unsigned) ks, 1u)) {
                why = std::string(tag) + ": mv launch error";
                return false;
            }
        } else {
            const int32_t n_n = (T + bn - 1) / bn;
            q4a_fitq_imma_gemm ga{};
            ga.mm      = mm;
            ga.xq      = reinterpret_cast<const int32_t *>(d_xq.p);
            ga.x_scale = reinterpret_cast<const float *>(d_xs.p);
            ga.x_sum   = reinterpret_cast<const int32_t *>(d_xsum.p);
            ga.t_off   = 0;
            ga.t_count = T;
            ga.gm      = 2;
            ga.grouped = 0;
            if (!launch_gemm(ga, bn, dim3((unsigned) (n_slabs * n_n), 1u, 1u))) {
                why = std::string(tag) + ": gemm launch error";
                return false;
            }
        }
        if (Q4G(DeviceSynchronize)() != Q4G(Success)) {
            why = std::string(tag) + ": device sync error";
            return false;
        }
        std::vector<float> got(ref.size(), 0.0f);
        if (Q4G(Memcpy)(got.data(), d_y.p, got.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
            why = std::string(tag) + ": download output failed";
            return false;
        }
        if (inject_fault && !got.empty()) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &got[0], 4u);
            bits ^= 1u;
            std::memcpy(&got[0], &bits, 4u);
        }
        if (!bits_equal(got, ref)) {
            why = std::string(tag) + ": bit mismatch vs host integer reference";
            return false;
        }
        return true;
    };

    // 1. All 8 code types covering decode T=1 (ks=1 & atomic split-K ks=2), verify T=4 (mv<1>) & T=11 (mv<2>),
    //    prompt GEMM BN=64 & BN=128 (2-pass epilogue), rot_out = 1 / 16 / 128, rows_map, epilogues, odd shape.
    if (!check_dense("plain8_t1_ks1",  -1, 128, 128, 1,   1,  1, 0,   q4_epi_none,          1.0f, 0,  0, {}, 0)) return false;
    if (!check_dense("t2_t1_ks2",       0, 256, 128, 128, 1,  2, 0,   q4_epi_none,          1.0f, 0,  0, {}, 0)) return false;
    if (!check_dense("t2p5_t4_ks1",     1, 128, 128, 128, 4,  1, 0,   q4_epi_scale,         0.5f, 0,  0, {}, 0)) return false;
    if (!check_dense("t3_t11_ks2",      2, 256, 128, 128, 11, 2, 0,   q4_epi_none,          1.0f, 0,  0, {}, 0)) return false;
    if (!check_dense("t3p5_odd_mv",     3, 80,  144, 16,  5,  1, 0,   q4_epi_none,          1.0f, 0,  0, {}, 0)) return false;
    if (!check_dense("t4_gemm64_rmap",  4, 128, 128, 128, 19, 1, 64,  q4_epi_scale_silu_lo, 0.25f, 64, 256, {2, 0}, 64)) return false;
    if (!check_dense("t5_gemm128_2p",   5, 128, 128, 128, 69, 1, 128, q4_epi_none,          1.0f, 0,  0, {}, 0)) return false;
    if (!check_dense("t6_gemm64_odd",   6, 80,  144, 16,  19, 1, 64,  q4_epi_none,          1.0f, 0,  0, {}, 0)) return false;
    if (!check_dense("plain8_gemm128", -1, 128, 128, 1,   69, 1, 128, q4_epi_none,          1.0f, 0,  0, {}, 0)) return false;

    // 2. Device-grouped verify MoE (group_slots + mv<1> mode 3 with repeated experts, mixed codes) + grouped prefill.
    {
        const int32_t K = 128, N = 128, T = 3, k_il = 2, slots = T * k_il;
        const host_mat e0 = make_mat(rng, 4, K, N, 128);
        const host_mat e1 = make_mat(rng, 6, K, N, 128);
        const int32_t  h_sel[6] = {0, 1, 0, 1, 1, 0};  // 3 slots for e0, 3 slots for e1
        std::vector<int8_t>  xb;
        std::vector<int32_t> xq, xsum;
        std::vector<float>   xs;
        make_x(T, K, xb, xq, xs, xsum);

        std::vector<float> ref_e0, ref_e1;
        host_ref_a8(e0, xb.data(), xs.data(), xsum.data(), T, ref_e0);
        host_ref_a8(e1, xb.data(), xs.data(), xsum.data(), T, ref_e1);
        std::vector<float> ref_slots((size_t) slots * N, 0.0f);
        for (int32_t s = 0; s < slots; ++s) {
            const int32_t lt = s / k_il;
            const auto &  src = (h_sel[s] == 0) ? ref_e0 : ref_e1;
            std::memcpy(ref_slots.data() + (size_t) s * N, src.data() + (size_t) lt * N, (size_t) N * 4u);
        }

        dev_alloc d_sp0, d_sp1, d_tab, d_sds, d_sel, d_xq, d_xs, d_xsum, d_gt, d_gnt, d_y;
        if (!d_sp0.alloc(e0.span.size()) || !d_sp1.alloc(e1.span.size()) ||
            Q4G(Memcpy)(d_sp0.p, e0.span.data(), e0.span.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_sp1.p, e1.span.data(), e1.span.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = "moe_verify: upload expert spans failed";
            return false;
        }
        const uint8_t *    ptrs[2] = {reinterpret_cast<const uint8_t *>(d_sp0.p), reinterpret_cast<const uint8_t *>(d_sp1.p)};
        q4_fitq_slice_desc sds[2]  = {e0.sd, e1.sd};
        if (!d_tab.alloc(sizeof(ptrs)) || !d_sds.alloc(sizeof(sds)) || !d_sel.alloc(sizeof(h_sel)) ||
            !d_xq.alloc(xq.size() * 4u) || !d_xs.alloc(xs.size() * 4u) || !d_xsum.alloc(xsum.size() * 4u) ||
            !d_gt.alloc((size_t) slots * sizeof(q4k_imma_gtile)) || !d_gnt.alloc(sizeof(int32_t)) ||
            !d_y.alloc(ref_slots.size() * 4u) ||
            Q4G(Memcpy)(d_tab.p, ptrs, sizeof(ptrs), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_sds.p, sds, sizeof(sds), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_sel.p, h_sel, sizeof(h_sel), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xq.p, xq.data(), xq.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xs.p, xs.data(), xs.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_xsum.p, xsum.data(), xsum.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = "moe_verify: upload tables failed";
            return false;
        }

        q4a_fitq_imma_group ga{};
        ga.sel      = reinterpret_cast<const int32_t *>(d_sel.p);
        ga.tiles    = reinterpret_cast<q4k_imma_gtile *>(d_gt.p);
        ga.n_tiles  = reinterpret_cast<int32_t *>(d_gnt.p);
        ga.t_off    = 0;
        ga.t_count  = T;
        ga.k_il     = k_il;
        ga.lsel     = k_il;
        ga.shared_x = 1;
        if (!launch_group(ga)) {
            why = "moe_verify: group launch error";
            return false;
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
        ia.gtiles         = reinterpret_cast<const q4k_imma_gtile *>(d_gt.p);
        ia.gn_tiles       = reinterpret_cast<const int32_t *>(d_gnt.p);
        ia.y_moe          = reinterpret_cast<float *>(d_y.p);
        ia.acc_i32        = reinterpret_cast<int32_t *>(d_acc.p);
        ia.done_cnt       = reinterpret_cast<uint32_t *>(d_cnt.p);
        ia.ldy_moe        = N;
        ia.t_off          = 0;
        ia.t_count        = T;
        ia.k_il           = k_il;
        ia.lsel           = k_il;
        ia.ks             = 1;
        ia.mode           = 3;
        ia.shared_x       = 1;
        if (!launch_mv(ia, 1, 1u, 1u, (unsigned) slots) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
            why = "moe_verify: mv launch/sync error";
            return false;
        }
        std::vector<float> got(ref_slots.size(), 0.0f);
        if (Q4G(Memcpy)(got.data(), d_y.p, got.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
            why = "moe_verify: download output failed";
            return false;
        }
        if (!bits_equal(got, ref_slots)) {
            why = "moe_verify: bit mismatch vs host integer reference";
            return false;
        }

        // Also check grouped MoE prefill (gemm64, grouped == 1, cols gather/scatter, empty tail tile -1).
        const int32_t h_bkt[6]  = {0, 2, 5, 1, 3, 4};
        const int32_t h_tls[9]  = {0, 0, 3, 1, 3, 3, -1, 0, 0};
        std::vector<int32_t> gx_q((size_t) (2 * 64) * (K / 4), 0);
        std::vector<float>   gx_s((size_t) (2 * 64), 0.0f);
        std::vector<int32_t> gx_m((size_t) (2 * 64), 0);
        for (int32_t ti = 0; ti < 2; ++ti) {
            const int32_t c0 = h_tls[3 * ti + 1];
            for (int32_t j = 0; j < 3; ++j) {
                const int32_t slot = h_bkt[c0 + j];
                const int32_t lt   = slot / k_il;
                const int32_t rid  = ti * 64 + j;
                std::memcpy(gx_q.data() + (size_t) rid * (K / 4), xq.data() + (size_t) lt * (K / 4), (size_t) K);
                gx_s[(size_t) rid] = xs[(size_t) lt];
                gx_m[(size_t) rid] = xsum[(size_t) lt];
            }
        }
        dev_alloc d_bkt, d_tls, d_gxq, d_gxs, d_gxm, d_gy;
        if (!d_bkt.alloc(sizeof(h_bkt)) || !d_tls.alloc(sizeof(h_tls)) || !d_gxq.alloc(gx_q.size() * 4u) ||
            !d_gxs.alloc(gx_s.size() * 4u) || !d_gxm.alloc(gx_m.size() * 4u) || !d_gy.alloc(ref_slots.size() * 4u) ||
            Q4G(Memcpy)(d_bkt.p, h_bkt, sizeof(h_bkt), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_tls.p, h_tls, sizeof(h_tls), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_gxq.p, gx_q.data(), gx_q.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_gxs.p, gx_s.data(), gx_s.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(d_gxm.p, gx_m.data(), gx_m.size() * 4u, Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = "moe_grouped_pf: upload failed";
            return false;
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
        pf.mm.T              = slots;
        pf.mm.cols           = reinterpret_cast<const int32_t *>(d_bkt.p);
        pf.mm.tiles          = reinterpret_cast<const int32_t *>(d_tls.p);
        pf.mm.n_tiles        = 3;
        pf.xq                = reinterpret_cast<const int32_t *>(d_gxq.p);
        pf.x_scale           = reinterpret_cast<const float *>(d_gxs.p);
        pf.x_sum             = reinterpret_cast<const int32_t *>(d_gxm.p);
        pf.t_off             = 0;
        pf.t_count           = 3;
        pf.grouped           = 1;
        if (!launch_gemm(pf, 64, dim3(1u, 3u, 1u)) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
            why = "moe_grouped_pf: gemm launch/sync error";
            return false;
        }
        std::vector<float> got_pf(ref_slots.size(), 0.0f);
        if (Q4G(Memcpy)(got_pf.data(), d_gy.p, got_pf.size() * 4u, Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
            why = "moe_grouped_pf: download failed";
            return false;
        }
        if (!bits_equal(got_pf, ref_slots)) {
            why = "moe_grouped_pf: bit mismatch vs host integer reference";
            return false;
        }
    }

    return true;
}

}  // namespace q4k_imma_chk

#endif  // Q4K_FITQ_IMMA_HOST_ENABLED
