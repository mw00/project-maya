// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_sm75_tc_check.h - per-device start-up self-check and state machine for the chunked DeltaNet WY
// (q4k_gdn_wy_mat_tc / q4k_gdn_wy_state_tc) and QSA score (q4k_qsa_score_tc) paths of devices whose matrix
// instruction is m16n8k8 (has_hmma1688): ldmatrix + paired mma.sync.aligned.m16n8k8.
//
// Runs once per capable device when FITQ fast/rebuilt kernels are prepared (never in exact mode, never for GGUF
// in auto, never on other capabilities). Verifies every dispatchable variant against the canonical device path
// and falls back cleanly on any mismatch or runtime error; temporary allocation failures fall back for the
// current load without poisoning the process-wide cache.

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4a_gdn.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace q4k_sm75_chk {

enum class chk_status : int {
    passed          = 0,
    mismatch_or_err = 1,
    alloc_failed    = 2,
};

enum class mode_t : int {
    auto_mode       = 0,
    off             = 1,
    on              = 2,
    force_unchecked = 3,
};

constexpr bool default_allow_force_unchecked() {
#if defined(Q4_GPU_EMU) || defined(Q4_TEST_BUILD)
    return true;
#else
    return false;
#endif
}

inline mode_t parse_mode(const char * e, bool allow_force_unchecked = default_allow_force_unchecked()) {
    if (e == nullptr || *e == '\0' || std::strcmp(e, "auto") == 0) {
        return mode_t::auto_mode;
    }
    if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) {
        return mode_t::off;
    }
    if (std::strcmp(e, "on") == 0 || std::strcmp(e, "1") == 0) {
        return mode_t::on;
    }
    if (std::strcmp(e, "force_unchecked") == 0) {
        return allow_force_unchecked ? mode_t::force_unchecked : mode_t::auto_mode;
    }
    return mode_t::auto_mode;
}

inline mode_t env_mode() {
    return parse_mode(std::getenv("MAYA_Q4_SM75_TC"));
}

enum cov_bits : uint32_t {
    cov_gdn_wy_mat = 1u << 0,
    cov_gdn_wy_s32 = 1u << 1,
    cov_gdn_wy_s16 = 1u << 2,
    cov_qsa_f16    = 1u << 3,
    cov_qsa_q8     = 1u << 4,
    cov_all        = (1u << 5) - 1u,
};

struct sm75_selftest_coverage {
    uint32_t bits           = 0u;
    uint32_t cases_verified = 0u;

    bool complete(std::string * missing_desc = nullptr) const {
        if ((bits & cov_all) != cov_all) {
            if (missing_desc != nullptr) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "missing variant mask 0x%x", (unsigned) (cov_all & ~bits));
                *missing_desc = buf;
            }
            return false;
        }
        return true;
    }
};

struct state_cache_t {
    std::mutex          mu;
    std::atomic<int8_t> state[64] = {};  // 0=unchecked, 1=fallback, 2=passed, 3=off, 4=force_unchecked
};

inline state_cache_t & state_cache() {
    static state_cache_t c;
    return c;
}

inline uint32_t next_u32(uint64_t & st) {
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    return (uint32_t) ((st * 2685821657736338717ull) >> 32);
}

inline float rand_sym(uint64_t & st, float scale) {
    const uint32_t r = next_u32(st) & 0x7fffu;
    return ((float) r * (2.0f / 32767.0f) - 1.0f) * scale;
}

// A difference in millionths for diagnostic text (integer, so no float promotes to double in printf).
inline int millionths(float d) {
    return (int) ((d < 2000.0f ? d : 2000.0f) * 1.0e6f);
}

inline uint16_t host_f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t absu = u & 0x7fffffffu;
    if (absu >= 0x7f800000u) {
        return (uint16_t) (sign | ((absu > 0x7f800000u) ? 0x7e00u : 0x7c00u));
    }
    if (absu > 0x477fefffu) {
        return (uint16_t) (sign | 0x7c00u);
    }
    if (absu < 0x38800000u) {
        const uint32_t shift = 125u - (absu >> 23);
        if (shift > 24u) {
            return (uint16_t) sign;
        }
        const uint32_t sig = (absu & 0x7fffffu) | 0x800000u;
        const uint32_t half = (sig >> shift) + (((sig >> (shift - 1u)) & 1u) &&
                                                (((sig & ((1u << (shift - 1u)) - 1u)) != 0u) || ((sig >> shift) & 1u)));
        return (uint16_t) (sign | half);
    }
    const uint32_t e = ((absu >> 23) - 112u) << 10;
    const uint32_t m = absu & 0x7fffffu;
    const uint32_t round_up = ((m & 0x1fffu) > 0x1000u) || (((m & 0x1fffu) == 0x1000u) && ((m >> 13) & 1u));
    return (uint16_t) (sign | ((e | (m >> 13)) + round_up));
}

inline float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t       u    = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            u = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Host-side simulation of the PTX ldmatrix.m8n8.x4 + paired mma.sync.aligned.m16n8k8 fragment layout used on
// has_hmma1688 devices. Verifies that the split {a0,a1}+{b0} then {a2,a3}+{b1} register mapping computes the
// exact same 16x8 matrix product as the single m16n8k16 instruction over K=16 FP16 panels A[16][16] and B[8][16].
inline void emulate_m16n8k8_pair_f32(const uint16_t A[16][16], const uint16_t B[8][16], float D_pair[16][8],
                                     float D_ref[16][8]) {
    uint32_t reg_a[32][4];
    uint32_t reg_b[32][2];
    for (int lane = 0; lane < 32; ++lane) {
        const int g  = lane >> 2;
        const int t  = lane & 3;
        const int k0 = t * 2;
        const int k8 = 8 + t * 2;
        reg_a[lane][0] = (uint32_t) A[g][k0] | ((uint32_t) A[g][k0 + 1] << 16);
        reg_a[lane][1] = (uint32_t) A[g + 8][k0] | ((uint32_t) A[g + 8][k0 + 1] << 16);
        reg_a[lane][2] = (uint32_t) A[g][k8] | ((uint32_t) A[g][k8 + 1] << 16);
        reg_a[lane][3] = (uint32_t) A[g + 8][k8] | ((uint32_t) A[g + 8][k8 + 1] << 16);
        reg_b[lane][0] = (uint32_t) B[g][k0] | ((uint32_t) B[g][k0 + 1] << 16);
        reg_b[lane][1] = (uint32_t) B[g][k8] | ((uint32_t) B[g][k8 + 1] << 16);
    }
    auto unpack_lo = [](uint32_t u) -> float { return host_f16_to_f32((uint16_t) (u & 0xffffu)); };
    auto unpack_hi = [](uint32_t u) -> float { return host_f16_to_f32((uint16_t) (u >> 16)); };

    // Execute two m16n8k8 MMA stages directly from the per-lane register arrays.
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            const int g_m = m & 7;
            const int hi_m = m >> 3;
            float     acc = 0.0f;
            // Stage 0: k = 0..7 using {a0, a1} and {b0}
            for (int t = 0; t < 4; ++t) {
                const uint32_t a_w = reg_a[g_m * 4 + t][hi_m ? 1 : 0];
                const uint32_t b_w = reg_b[n * 4 + t][0];
                acc = acc + unpack_lo(a_w) * unpack_lo(b_w) + unpack_hi(a_w) * unpack_hi(b_w);
            }
            // Stage 1: k = 8..15 using {a2, a3} and {b1}
            for (int t = 0; t < 4; ++t) {
                const uint32_t a_w = reg_a[g_m * 4 + t][hi_m ? 3 : 2];
                const uint32_t b_w = reg_b[n * 4 + t][1];
                acc = acc + unpack_lo(a_w) * unpack_lo(b_w) + unpack_hi(a_w) * unpack_hi(b_w);
            }
            D_pair[m][n] = acc;

            // Direct reference over K=0..15 in the same pair order
            float ref = 0.0f;
            for (int k = 0; k < 16; k += 2) {
                ref = ref + host_f16_to_f32(A[m][k]) * host_f16_to_f32(B[n][k]) +
                      host_f16_to_f32(A[m][k + 1]) * host_f16_to_f32(B[n][k + 1]);
            }
            D_ref[m][n] = ref;
        }
    }
}

inline void emulate_m16n8k8_pair_f16(const uint16_t A[16][16], const uint16_t B[8][16], uint16_t D_pair[16][8],
                                     uint16_t D_ref[16][8]) {
    float p_f32[16][8];
    float r_f32[16][8];
    emulate_m16n8k8_pair_f32(A, B, p_f32, r_f32);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            // Stage 0 rounded to FP16 then Stage 1 accumulated and rounded to FP16
            float s0 = 0.0f;
            for (int k = 0; k < 8; k += 2) {
                s0 = s0 + host_f16_to_f32(A[m][k]) * host_f16_to_f32(B[n][k]) +
                     host_f16_to_f32(A[m][k + 1]) * host_f16_to_f32(B[n][k + 1]);
            }
            float s1 = host_f16_to_f32(host_f32_to_f16(s0));
            for (int k = 8; k < 16; k += 2) {
                s1 = s1 + host_f16_to_f32(A[m][k]) * host_f16_to_f32(B[n][k]) +
                     host_f16_to_f32(A[m][k + 1]) * host_f16_to_f32(B[n][k + 1]);
            }
            D_pair[m][n] = host_f32_to_f16(s1);
            D_ref[m][n]  = host_f32_to_f16(r_f32[m][n]);
        }
    }
}

#if !defined(Q4_GPU_SYCL)

inline bool ready_cur() {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return false;
    }
    const int8_t s = state_cache().state[dev].load(std::memory_order_acquire);
    return s == 2 || s == 4;
}

template <class LaunchGdnTc, class LaunchGdnScan, class LaunchQsaTc, class LaunchQsaRef>
inline chk_status run_sm75_tc_selftest(LaunchGdnTc && launch_gdn_tc, LaunchGdnScan && launch_gdn_scan,
                                       LaunchQsaTc && launch_qsa_tc, LaunchQsaRef && launch_qsa_ref,
                                       std::string & why, bool inject_fault = false,
                                       sm75_selftest_coverage * out_cov = nullptr, bool inject_alloc_fail = false) {
    sm75_selftest_coverage cov{};
    std::vector<void *>    allocs;
    auto                   cleanup = [&]() {
        for (void * p : allocs) {
            if (p != nullptr) {
                (void) Q4G(Free)(p);
            }
        }
        allocs.clear();
    };
    auto dalloc = [&](size_t bytes) -> void * {
        if (inject_alloc_fail) {
            why = "injected device allocation failure";
            return nullptr;
        }
        void * p = nullptr;
        if (Q4G(Malloc)(&p, bytes) != Q4G(Success) || p == nullptr) {
            (void) Q4G(GetLastError)();
            why = "temporary device allocation failed";
            return nullptr;
        }
        allocs.push_back(p);
        return p;
    };

    uint64_t rng = 0x5757C0DEC0FFEE11ull;

    // ---- Part 1: Chunked DeltaNet WY TC (TILE_S = 32 and TILE_S = 16, 2 chunks so state carry is checked) vs scan
    {
        const int32_t Hk = 1, Hv = 2, S = 64, T = 128, dc = 4;
        const int32_t cd = 2 * Hk * S + Hv * S;
        const int32_t vd = Hv * S;
        const uint64_t wy_floats = q4a_gdn_wy_floats(Hv, S, T);
        const size_t   ssm_n     = (size_t) Hv * (size_t) S * (size_t) S;

        std::vector<float> hx((size_t) T * (size_t) cd);
        std::vector<float> hbeta((size_t) T * (size_t) Hv);
        std::vector<float> hg((size_t) T * (size_t) Hv);
        std::vector<float> hssm0(ssm_n);
        for (float & v : hx) {
            v = rand_sym(rng, 0.25f);
        }
        for (float & v : hbeta) {
            v = 0.05f + 0.2f * (0.5f + 0.5f * rand_sym(rng, 1.0f));
        }
        for (float & v : hg) {
            v = -0.05f - 0.15f * (0.5f + 0.5f * rand_sym(rng, 1.0f));
        }
        for (float & v : hssm0) {
            v = rand_sym(rng, 0.2f);
        }

        q4_step hstep{};
        hstep.T    = T;
        hstep.slot = 0;

        q4_step * dstep = static_cast<q4_step *>(dalloc(sizeof(q4_step)));
        float *   dx    = static_cast<float *>(dalloc(hx.size() * sizeof(float)));
        float *   dbeta = static_cast<float *>(dalloc(hbeta.size() * sizeof(float)));
        float *   dg    = static_cast<float *>(dalloc(hg.size() * sizeof(float)));
        float *   do_ref = static_cast<float *>(dalloc((size_t) T * (size_t) vd * sizeof(float)));
        float *   do_tc  = static_cast<float *>(dalloc((size_t) T * (size_t) vd * sizeof(float)));
        float *   dssm_r = static_cast<float *>(dalloc(ssm_n * sizeof(float)));
        float *   dssm_t = static_cast<float *>(dalloc(ssm_n * sizeof(float)));
        float *   dwy    = static_cast<float *>(dalloc((size_t) wy_floats * sizeof(float)));
        if (!dstep || !dx || !dbeta || !dg || !do_ref || !do_tc || !dssm_r || !dssm_t || !dwy) {
            cleanup();
            return chk_status::alloc_failed;
        }
        if (Q4G(Memcpy)(dstep, &hstep, sizeof(q4_step), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(dx, hx.data(), hx.size() * sizeof(float), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(dbeta, hbeta.data(), hbeta.size() * sizeof(float), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(dg, hg.data(), hg.size() * sizeof(float), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(dssm_r, hssm0.data(), ssm_n * sizeof(float), Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = "GDN self-check H2D copy failed";
            cleanup();
            return chk_status::mismatch_or_err;
        }

        q4a_gdn a_ref{};
        a_ref.seq.step      = dstep;
        a_ref.seq.T_cap     = T;
        a_ref.st.base       = reinterpret_cast<uint8_t *>(dssm_r);
        a_ref.st.slot_bytes = ssm_n * sizeof(float);
        a_ref.ssm_off       = 0;
        a_ref.Hk            = Hk;
        a_ref.Hv            = Hv;
        a_ref.S             = S;
        a_ref.dc            = dc;
        a_ref.eps           = 1e-6f;
        a_ref.x             = dx;
        a_ref.beta          = dbeta;
        a_ref.g             = dg;
        a_ref.o             = do_ref;

        if (!launch_gdn_scan(a_ref) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
            why = "GDN reference scan failed";
            cleanup();
            return chk_status::mismatch_or_err;
        }

        std::vector<float> ho_ref((size_t) T * (size_t) vd);
        std::vector<float> hs_ref(ssm_n);
        if (Q4G(Memcpy)(ho_ref.data(), do_ref, ho_ref.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) != Q4G(Success) ||
            Q4G(Memcpy)(hs_ref.data(), dssm_r, ssm_n * sizeof(float), Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
            why = "GDN reference D2H copy failed";
            cleanup();
            return chk_status::mismatch_or_err;
        }

        for (int vi = 0; vi < 2; ++vi) {
            const bool use_s16 = (vi == 1);
            if (Q4G(Memcpy)(dssm_t, hssm0.data(), ssm_n * sizeof(float), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memset)(do_tc, 0, ho_ref.size() * sizeof(float)) != Q4G(Success) ||
                Q4G(Memset)(dwy, 0, (size_t) wy_floats * sizeof(float)) != Q4G(Success)) {
                why = "GDN TC reset failed";
                cleanup();
                return chk_status::mismatch_or_err;
            }
            q4a_gdn a_tc  = a_ref;
            a_tc.st.base  = reinterpret_cast<uint8_t *>(dssm_t);
            a_tc.o        = do_tc;
            if (!launch_gdn_tc(a_tc, dwy, wy_floats, use_s16) || Q4G(DeviceSynchronize)() != Q4G(Success)) {
                why = use_s16 ? "GDN WY TC (TILE_S=16) launch failed" : "GDN WY TC (TILE_S=32) launch failed";
                cleanup();
                return chk_status::mismatch_or_err;
            }
            std::vector<float> ho_tc(ho_ref.size());
            std::vector<float> hs_tc(ssm_n);
            if (Q4G(Memcpy)(ho_tc.data(), do_tc, ho_tc.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) != Q4G(Success) ||
                Q4G(Memcpy)(hs_tc.data(), dssm_t, ssm_n * sizeof(float), Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
                why = "GDN TC D2H copy failed";
                cleanup();
                return chk_status::mismatch_or_err;
            }
            if (inject_fault && vi == 0 && !ho_tc.empty()) {
                ho_tc[0] = ho_tc[0] + 1.0f;
            }
            float max_o = 0.0f;
            for (size_t i = 0; i < ho_ref.size(); ++i) {
                if (!std::isfinite(ho_tc[i])) {
                    why = "GDN WY TC produced non-finite output";
                    cleanup();
                    return chk_status::mismatch_or_err;
                }
                const float d = std::fabs(ho_tc[i] - ho_ref[i]);
                if (d > max_o) {
                    max_o = d;
                }
            }
            float max_s = 0.0f;
            for (size_t i = 0; i < ssm_n; ++i) {
                if (!std::isfinite(hs_tc[i])) {
                    why = "GDN WY TC produced non-finite state";
                    cleanup();
                    return chk_status::mismatch_or_err;
                }
                const float d = std::fabs(hs_tc[i] - hs_ref[i]);
                if (d > max_s) {
                    max_s = d;
                }
            }
            if (max_o > 1e-3f || max_s > 1e-3f) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "GDN WY TC (%s) mismatch: max_o=%d max_s=%d (millionths)",
                              use_s16 ? "TILE_S=16" : "TILE_S=32", millionths(max_o), millionths(max_s));
                why = buf;
                cleanup();
                return chk_status::mismatch_or_err;
            }
            if (vi == 0) {
                std::vector<float> hwy((size_t) wy_floats);
                if (Q4G(Memcpy)(hwy.data(), dwy, hwy.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) != Q4G(Success)) {
                    why = "GDN WY mat D2H copy failed";
                    cleanup();
                    return chk_status::mismatch_or_err;
                }
                float wy_max = 0.0f;
                for (float v : hwy) {
                    if (!std::isfinite(v)) {
                        why = "GDN WY mat TC produced non-finite WY matrix";
                        cleanup();
                        return chk_status::mismatch_or_err;
                    }
                    const float av = std::fabs(v);
                    if (av > wy_max) {
                        wy_max = av;
                    }
                }
#if !defined(Q4_GPU_EMU)
                if (!(wy_max > 0.0f)) {
                    why = "GDN WY mat TC wrote empty WY matrix";
                    cleanup();
                    return chk_status::mismatch_or_err;
                }
#endif
                cov.bits |= cov_gdn_wy_mat;
                cov.cases_verified++;
            }
            cov.bits |= use_s16 ? cov_gdn_wy_s16 : cov_gdn_wy_s32;
            cov.cases_verified++;
        }
    }

    // ---- Part 2: QSA score TC (F16 and Q8_0 KV, idim = 128 = 4 Q8_0 blocks) vs canonical score
    {
        const int32_t T       = 32;
        const int32_t ih      = 2;
        const int32_t idim    = 128;
        const int32_t kp      = 4;
        const int32_t n_pools = 64;
        const int32_t top_k   = 16;  // n_top = 4 < n_pools so scoring runs
        const int32_t pad     = q4a_kpool_pad(n_pools);
        const int32_t pcells  = n_pools * kp;  // single page holds all pools

        std::vector<float> hiq((size_t) T * (size_t) ih * (size_t) idim);
        std::vector<float> hk_f32((size_t) n_pools * (size_t) idim);
        for (float & v : hiq) {
            v = rand_sym(rng, 0.5f);
        }
        for (float & v : hk_f32) {
            v = rand_sym(rng, 0.5f);
        }

        q4_step hstep{};
        hstep.T       = T;
        hstep.n0      = n_pools * kp;
        hstep.n_pools = n_pools;
        hstep.slot    = 0;

        int32_t hptab[1] = {0};

        q4_step * dstep   = static_cast<q4_step *>(dalloc(sizeof(q4_step)));
        int32_t * dptab   = static_cast<int32_t *>(dalloc(sizeof(int32_t)));
        float *   diq     = static_cast<float *>(dalloc(hiq.size() * sizeof(float)));
        float *   dsc_ref = static_cast<float *>(dalloc((size_t) T * (size_t) pad * sizeof(float)));
        float *   dsc_tc  = static_cast<float *>(dalloc((size_t) T * (size_t) pad * sizeof(float)));
        const size_t kf16_bytes = (size_t) n_pools * (size_t) q4a_kv_row_bytes(q4a_kv_f16, idim);
        const size_t kq8_bytes  = (size_t) n_pools * (size_t) q4a_kv_row_bytes(q4a_kv_q8_0, idim);
        uint8_t * dpages  = static_cast<uint8_t *>(dalloc(kf16_bytes > kq8_bytes ? kf16_bytes : kq8_bytes));
        if (!dstep || !dptab || !diq || !dsc_ref || !dsc_tc || !dpages) {
            cleanup();
            return chk_status::alloc_failed;
        }
        if (Q4G(Memcpy)(dstep, &hstep, sizeof(q4_step), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(dptab, hptab, sizeof(int32_t), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
            Q4G(Memcpy)(diq, hiq.data(), hiq.size() * sizeof(float), Q4G(MemcpyHostToDevice)) != Q4G(Success)) {
            why = "QSA self-check H2D copy failed";
            cleanup();
            return chk_status::mismatch_or_err;
        }

        for (int ki = 0; ki < 2; ++ki) {
            const uint32_t kt = (ki == 0) ? q4a_kv_f16 : q4a_kv_q8_0;
            std::vector<uint8_t> hpages(kt == q4a_kv_f16 ? kf16_bytes : kq8_bytes, 0u);
            if (kt == q4a_kv_f16) {
                uint16_t * dst = reinterpret_cast<uint16_t *>(hpages.data());
                for (size_t i = 0; i < hk_f32.size(); ++i) {
                    dst[i] = host_f32_to_f16(hk_f32[i]);
                }
            } else {
                const int32_t nb = idim / 32;
                for (int32_t p = 0; p < n_pools; ++p) {
                    for (int32_t b = 0; b < nb; ++b) {
                        const float * src = hk_f32.data() + ((size_t) p * (size_t) idim + (size_t) b * 32u);
                        float         am  = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            const float a = std::fabs(src[j]);
                            if (a > am) {
                                am = a;
                            }
                        }
                        const float    d  = am / 127.0f;
                        const float    id = d > 0.0f ? (1.0f / d) : 0.0f;
                        const uint16_t dh = host_f32_to_f16(d);
                        uint8_t *      bp = hpages.data() + ((size_t) p * (size_t) nb + (size_t) b) * 34u;
                        bp[0]             = (uint8_t) (dh & 0xffu);
                        bp[1]             = (uint8_t) (dh >> 8);
                        int8_t * q        = reinterpret_cast<int8_t *>(bp + 2);
                        for (int j = 0; j < 32; ++j) {
                            int v = (int) std::lrintf(src[j] * id);
                            if (v < -127) {
                                v = -127;
                            }
                            if (v > 127) {
                                v = 127;
                            }
                            q[j] = (int8_t) v;
                        }
                    }
                }
            }
            if (Q4G(Memcpy)(dpages, hpages.data(), hpages.size(), Q4G(MemcpyHostToDevice)) != Q4G(Success) ||
                Q4G(Memset)(dsc_ref, 0, (size_t) T * (size_t) pad * sizeof(float)) != Q4G(Success) ||
                Q4G(Memset)(dsc_tc, 0, (size_t) T * (size_t) pad * sizeof(float)) != Q4G(Success)) {
                why = "QSA self-check page copy failed";
                cleanup();
                return chk_status::mismatch_or_err;
            }

            q4a_qsa_sel a_ref{};
            a_ref.seq.step      = dstep;
            a_ref.seq.T_cap     = T;
            a_ref.kv.pages      = dpages;
            a_ref.kv.page_tab   = dptab;
            a_ref.kv.max_pages  = 1;
            a_ref.kv.page_cells = pcells;
            a_ref.kv.page_bytes = hpages.size();
            a_ref.kv.kp_off     = 0;
            a_ref.kv.kv_type    = kt;
            a_ref.iq            = diq;
            a_ref.ih            = ih;
            a_ref.idim          = idim;
            a_ref.kp            = kp;
            a_ref.top_k         = top_k;
            a_ref.wgt           = 1.0f / std::sqrt((float) idim);
            a_ref.t0            = 0;
            a_ref.score         = dsc_ref;
            a_ref.ld_score      = pad;
            a_ref.ld_pools      = q4a_qsa_n_top(n_pools, top_k, kp);

            q4a_qsa_sel a_tc = a_ref;
            a_tc.score       = dsc_tc;

            if (!launch_qsa_ref(a_ref, n_pools) || !launch_qsa_tc(a_tc, n_pools) ||
                Q4G(DeviceSynchronize)() != Q4G(Success)) {
                why = (kt == q4a_kv_f16) ? "QSA score TC (F16) launch failed" : "QSA score TC (Q8_0) launch failed";
                cleanup();
                return chk_status::mismatch_or_err;
            }
            std::vector<float> hsc_ref((size_t) T * (size_t) pad);
            std::vector<float> hsc_tc((size_t) T * (size_t) pad);
            if (Q4G(Memcpy)(hsc_ref.data(), dsc_ref, hsc_ref.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) !=
                    Q4G(Success) ||
                Q4G(Memcpy)(hsc_tc.data(), dsc_tc, hsc_tc.size() * sizeof(float), Q4G(MemcpyDeviceToHost)) !=
                    Q4G(Success)) {
                why = "QSA self-check D2H copy failed";
                cleanup();
                return chk_status::mismatch_or_err;
            }
            float max_d = 0.0f;
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t p = 0; p < n_pools; ++p) {
                    const size_t idx = (size_t) t * (size_t) pad + (size_t) p;
                    if (!std::isfinite(hsc_tc[idx])) {
                        why = "QSA score TC produced non-finite value";
                        cleanup();
                        return chk_status::mismatch_or_err;
                    }
                    const float d = std::fabs(hsc_tc[idx] - hsc_ref[idx]);
                    if (d > max_d) {
                        max_d = d;
                    }
                }
            }
            if (max_d > 1e-3f) {
                char buf[144];
                std::snprintf(buf, sizeof(buf), "QSA score TC (%s) mismatch: max_diff=%d (millionths)",
                              kt == q4a_kv_f16 ? "F16" : "Q8_0", millionths(max_d));
                why = buf;
                cleanup();
                return chk_status::mismatch_or_err;
            }
            cov.bits |= (kt == q4a_kv_f16) ? cov_qsa_f16 : cov_qsa_q8;
            cov.cases_verified++;
        }
    }

    cleanup();
    if (out_cov != nullptr) {
        *out_cov = cov;
    }
    std::string miss;
    if (!cov.complete(&miss)) {
        why = "self-check coverage incomplete: " + miss;
        return chk_status::mismatch_or_err;
    }
    return chk_status::passed;
}

#endif  // !Q4_GPU_SYCL

}  // namespace q4k_sm75_chk
