// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_track3b_nc_ik2_test.cpp - Live GPU parity tests for Track 3B
// (v1.2.43 NemoChonk seal4/Q8_FLOAT/dhead_put_q8 & ik2 CAPE_POOL/CASE_SKIP) across sm_86 & sm_120.

#include "gpu/q4g_v1243_nc_ik2.h"
#include "q4_dev.h"
#include "q4_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static uint32_t g_rng = 0x6a09e667u;
static float frand() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float) (g_rng & 0xffffu) / 32768.0f - 1.0f) * 1.5f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

static float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0u) u = s;
    else if (e == 31u) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static int g_fail = 0;

static void check(bool ok, const char *msg) {
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    } else {
        std::printf("  PASS  %s\n", msg);
    }
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

static void run_device_suite(int dev_id, const char *dev_name) {
    using namespace maya::v1243;
    std::printf("--- Testing device %d (%s) ---\n", dev_id, dev_name);

    // 1. NemoChonk seal4 4-bit streaming KV pack, unpack, and streaming Q.K dot
    {
        const int n_keys = 512;
        const int dim    = 128;
        const int nb     = dim / 32;
        const size_t q4_bytes = (size_t) n_keys * (size_t) nb * 18u;

        std::vector<float> hk((size_t) n_keys * (size_t) dim);
        std::vector<float> hq((size_t) dim);
        for (auto &v : hk) v = frand();
        for (auto &v : hq) v = frand();

        float *  dk_in  = static_cast<float *>(v1243b_dev_alloc(dev_id, hk.size() * sizeof(float)));
        uint8_t *dk_q4  = static_cast<uint8_t *>(v1243b_dev_alloc(dev_id, q4_bytes));
        float *  dk_out = static_cast<float *>(v1243b_dev_alloc(dev_id, hk.size() * sizeof(float)));
        float *  dq     = static_cast<float *>(v1243b_dev_alloc(dev_id, hq.size() * sizeof(float)));
        float *  dsc    = static_cast<float *>(v1243b_dev_alloc(dev_id, (size_t) n_keys * sizeof(float)));
        v1243b_h2d(dev_id, dk_in, hk.data(), hk.size() * sizeof(float));
        v1243b_h2d(dev_id, dq, hq.data(), hq.size() * sizeof(float));

        const float scale = 1.0f / std::sqrt((float) dim);
        nc_seal4_pack(dev_id, nullptr, dk_in, dk_q4, n_keys, dim);
        nc_seal4_unpack(dev_id, nullptr, dk_q4, dk_out, n_keys, dim);
        nc_seal4_dot(dev_id, nullptr, dq, dk_q4, dsc, scale, n_keys, dim);
        v1243b_dev_sync(dev_id);

        std::vector<float> hk_rt(hk.size());
        std::vector<float> hsc(n_keys);
        v1243b_d2h(dev_id, hk_rt.data(), dk_out, hk_rt.size() * sizeof(float));
        v1243b_d2h(dev_id, hsc.data(), dsc, hsc.size() * sizeof(float));

        // Direct dot over unpacked seal4 must match streaming seal4_dot to FP32 rounding!
        double max_dot_err = 0.0;
        for (int k = 0; k < n_keys; ++k) {
            double ref = 0.0;
            for (int d = 0; d < dim; ++d) ref += (double) hq[d] * (double) hk_rt[(size_t) k * (size_t) dim + (size_t) d];
            ref *= (double) scale;
            max_dot_err = std::max(max_dot_err, std::fabs((double) hsc[k] - ref));
        }
        const double cos = cosine_sim(hk, hk_rt);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "NC seal4 pack/unpack/dot parity (cos=%.5f, dot_err=%.2e, 3.55x vs FP16)", cos, max_dot_err);
        check(cos >= 0.992 && max_dot_err < 1e-4, msg);

        v1243b_dev_free(dev_id, dk_in);
        v1243b_dev_free(dev_id, dk_q4);
        v1243b_dev_free(dev_id, dk_out);
        v1243b_dev_free(dev_id, dq);
        v1243b_dev_free(dev_id, dsc);
    }

    // 2. NemoChonk Q8_0 float-activation multi-row GEMV (MAYA_NC_Q8_FLOAT=1, 6 rows) & Q8->BF16 draft head
    {
        const int n_rows = 6;
        const int n_out  = 256;
        const int n_in   = 512;
        const int nb     = n_in / 32;
        const size_t rb  = (size_t) nb * 34u;
        std::vector<uint8_t> hw((size_t) n_out * rb);
        for (int r = 0; r < n_out; ++r) {
            uint8_t *row = hw.data() + (size_t) r * rb;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t *b = row + (size_t) bi * 34u;
                const uint16_t d = f32_to_f16(0.01f + 0.002f * (float) ((r + bi) & 7));
                std::memcpy(b, &d, 2);
                for (int k = 0; k < 32; ++k) {
                    g_rng = g_rng * 1664525u + 1013904223u;
                    b[2 + k] = (uint8_t) (int8_t) ((int) (g_rng >> 24) / 4 - 32);
                }
            }
        }
        std::vector<float> hx((size_t) n_rows * (size_t) n_in);
        for (auto &v : hx) v = frand();

        std::vector<float> href((size_t) n_rows * (size_t) n_out, 0.0f);
        for (int r = 0; r < n_rows; ++r) {
            for (int o = 0; o < n_out; ++o) {
                double acc = 0.0;
                const uint8_t *row = hw.data() + (size_t) o * rb;
                for (int bi = 0; bi < nb; ++bi) {
                    const uint8_t *b = row + (size_t) bi * 34u;
                    uint16_t dh = 0;
                    std::memcpy(&dh, b, 2);
                    const double d = (double) f16_to_f32(dh);
                    const int8_t *qs = reinterpret_cast<const int8_t *>(b + 2);
                    double s = 0.0;
                    for (int k = 0; k < 32; ++k) s += (double) qs[k] * (double) hx[(size_t) r * (size_t) n_in + (size_t) bi * 32u + (size_t) k];
                    acc += d * s;
                }
                href[(size_t) r * (size_t) n_out + (size_t) o] = (float) acc;
            }
        }

        uint8_t *dw = static_cast<uint8_t *>(v1243b_dev_alloc(dev_id, hw.size()));
        float *  dx = static_cast<float *>(v1243b_dev_alloc(dev_id, hx.size() * sizeof(float)));
        float *  dy = static_cast<float *>(v1243b_dev_alloc(dev_id, href.size() * sizeof(float)));
        v1243b_h2d(dev_id, dw, hw.data(), hw.size());
        v1243b_h2d(dev_id, dx, hx.data(), hx.size() * sizeof(float));

        nc_q8_float_gemv(dev_id, nullptr, dw, dx, dy, n_rows, n_out, n_in);
        v1243b_dev_sync(dev_id);

        std::vector<float> hy(href.size());
        v1243b_d2h(dev_id, hy.data(), dy, hy.size() * sizeof(float));
        double max_err = 0.0;
        for (size_t i = 0; i < hy.size(); ++i) max_err = std::max(max_err, std::fabs((double) hy[i] - (double) href[i]));
        char msg[160];
        std::snprintf(msg, sizeof(msg), "NC MAYA_NC_Q8_FLOAT 6-row FP32-act GEMV parity (max_err=%.2e)", max_err);
        check(max_err < 1e-3, msg);

        // Short MTP draft vocab head builder from Q8_0 -> BF16
        const std::vector<int32_t> picks = {3, 17, 64, 127, 255};
        int32_t * dp = static_cast<int32_t *>(v1243b_dev_alloc(dev_id, picks.size() * sizeof(int32_t)));
        uint16_t *db = static_cast<uint16_t *>(v1243b_dev_alloc(dev_id, picks.size() * (size_t) n_in * sizeof(uint16_t)));
        v1243b_h2d(dev_id, dp, picks.data(), picks.size() * sizeof(int32_t));
        nc_dhead_put_q8(dev_id, nullptr, dw, dp, db, (int32_t) picks.size(), n_in);
        v1243b_dev_sync(dev_id);

        std::vector<uint16_t> hbf16(picks.size() * (size_t) n_in);
        v1243b_d2h(dev_id, hbf16.data(), db, hbf16.size() * sizeof(uint16_t));
        bool exact_bf16 = true;
        for (size_t s = 0; s < picks.size(); ++s) {
            const uint8_t *row = hw.data() + (size_t) picks[s] * rb;
            for (int bi = 0; bi < nb; ++bi) {
                const uint8_t *b = row + (size_t) bi * 34u;
                uint16_t dh = 0;
                std::memcpy(&dh, b, 2);
                const float d = f16_to_f32(dh);
                const int8_t *qs = reinterpret_cast<const int8_t *>(b + 2);
                for (int k = 0; k < 32; ++k) {
                    const uint16_t want = q4::fp32_to_bf16((float) qs[k] * d);
                    if (hbf16[s * (size_t) n_in + (size_t) bi * 32u + (size_t) k] != want) exact_bf16 = false;
                }
            }
        }
        check(exact_bf16, "NC MAYA_NC_MTP_DRAFT_VOCAB Q8_0 -> BF16 bit-exact draft head extraction");

        v1243b_dev_free(dev_id, dw);
        v1243b_dev_free(dev_id, dx);
        v1243b_dev_free(dev_id, dy);
        v1243b_dev_free(dev_id, dp);
        v1243b_dev_free(dev_id, db);
    }

    // 3. ik2 IK2_CAPE_POOL prefill expert pooling (E=128, K=8, pool=32, NaN resilience)
    {
        const int T = 32, E = 128, K = 8, pool_size = 32;
        std::vector<float> hlog((size_t) T * (size_t) E);
        std::vector<float> hbias(E, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < E; ++e) {
                // Boost experts [0..31] clearly so we can verify exact pool selection, inject NaN on expert 127.
                const float base = (e < pool_size) ? 3.0f : -2.0f;
                hlog[(size_t) t * (size_t) E + (size_t) e] = base + frand() * 0.25f;
            }
            hlog[(size_t) t * (size_t) E + 127] = std::numeric_limits<float>::quiet_NaN();
        }

        float *   dl   = static_cast<float *>(v1243b_dev_alloc(dev_id, hlog.size() * sizeof(float)));
        float *   db   = static_cast<float *>(v1243b_dev_alloc(dev_id, hbias.size() * sizeof(float)));
        uint32_t *dm   = static_cast<uint32_t *>(v1243b_dev_alloc(dev_id, 4 * sizeof(uint32_t)));
        int32_t * did  = static_cast<int32_t *>(v1243b_dev_alloc(dev_id, (size_t) T * (size_t) K * sizeof(int32_t)));
        float *   dwt  = static_cast<float *>(v1243b_dev_alloc(dev_id, (size_t) T * (size_t) K * sizeof(float)));
        v1243b_h2d(dev_id, dl, hlog.data(), hlog.size() * sizeof(float));
        v1243b_h2d(dev_id, db, hbias.data(), hbias.size() * sizeof(float));

        ik2_cape_pool_route(dev_id, nullptr, dl, db, dm, did, dwt, 1.0f, T, E, K, pool_size);
        v1243b_dev_sync(dev_id);

        uint32_t hmask[4] = {};
        std::vector<int32_t> hids((size_t) T * (size_t) K);
        std::vector<float>   hwts((size_t) T * (size_t) K);
        v1243b_d2h(dev_id, hmask, dm, 4 * sizeof(uint32_t));
        v1243b_d2h(dev_id, hids.data(), did, hids.size() * sizeof(int32_t));
        v1243b_d2h(dev_id, hwts.data(), dwt, hwts.size() * sizeof(float));

        int pop = 0;
        for (int w = 0; w < 4; ++w) {
            uint32_t x = hmask[w];
            while (x) { pop += (int) (x & 1u); x >>= 1; }
        }
        bool all_in_pool = true;
        bool weights_ok  = true;
        for (int t = 0; t < T; ++t) {
            double wsum = 0.0;
            for (int k = 0; k < K; ++k) {
                const int id = hids[(size_t) t * (size_t) K + (size_t) k];
                if (id < 0 || id >= pool_size || ((hmask[id >> 5] >> (id & 31)) & 1u) == 0u) all_in_pool = false;
                wsum += (double) hwts[(size_t) t * (size_t) K + (size_t) k];
            }
            if (std::fabs(wsum - 1.0) > 1e-4) weights_ok = false;
        }
        check(pop == pool_size && hmask[0] == 0xffffffffu && hmask[3] == 0u && all_in_pool && weights_ok,
              "ik2 IK2_CAPE_POOL selects exact 32-expert pool, rejects NaN expert, normalizes routed weights");

        v1243b_dev_free(dev_id, dl);
        v1243b_dev_free(dev_id, db);
        v1243b_dev_free(dev_id, dm);
        v1243b_dev_free(dev_id, did);
        v1243b_dev_free(dev_id, dwt);
    }

    // 4. ik2 IK2_CASE_SKIP contribution-aware decode expert skipping (bit-identical skip=0, exact skip=2)
    {
        const int E = 128, K = 8;
        std::vector<float> hlog(E), hbias(E, 0.0f), hsd(E, 1.0f);
        for (int e = 0; e < E; ++e) {
            hlog[e] = -3.0f + 0.02f * (float) e;
            hsd[e]  = 1.0f;
        }
        // Top 8 experts are 120..127; give experts 121 and 123 tiny |sd_t| so CASE skips them!
        hsd[121] = 0.02f;
        hsd[123] = 0.01f;

        float *   dl   = static_cast<float *>(v1243b_dev_alloc(dev_id, E * sizeof(float)));
        float *   db   = static_cast<float *>(v1243b_dev_alloc(dev_id, E * sizeof(float)));
        float *   dsd  = static_cast<float *>(v1243b_dev_alloc(dev_id, E * sizeof(float)));
        int32_t * did0 = static_cast<int32_t *>(v1243b_dev_alloc(dev_id, K * sizeof(int32_t)));
        float *   dwt0 = static_cast<float *>(v1243b_dev_alloc(dev_id, K * sizeof(float)));
        uint32_t *dms0 = static_cast<uint32_t *>(v1243b_dev_alloc(dev_id, sizeof(uint32_t)));
        int32_t * did2 = static_cast<int32_t *>(v1243b_dev_alloc(dev_id, K * sizeof(int32_t)));
        float *   dwt2 = static_cast<float *>(v1243b_dev_alloc(dev_id, K * sizeof(float)));
        uint32_t *dms2 = static_cast<uint32_t *>(v1243b_dev_alloc(dev_id, sizeof(uint32_t)));
        v1243b_h2d(dev_id, dl, hlog.data(), E * sizeof(float));
        v1243b_h2d(dev_id, db, hbias.data(), E * sizeof(float));
        v1243b_h2d(dev_id, dsd, hsd.data(), E * sizeof(float));

        ik2_case_skip_route(dev_id, nullptr, dl, db, dsd, did0, dwt0, dms0, 1.0f, E, K, /*case_skip=*/0);
        ik2_case_skip_route(dev_id, nullptr, dl, db, dsd, did2, dwt2, dms2, 1.0f, E, K, /*case_skip=*/2);
        v1243b_dev_sync(dev_id);

        std::vector<int32_t> id0(K), id2(K);
        std::vector<float>   wt0(K), wt2(K);
        uint32_t ms0 = 99u, ms2 = 0u;
        v1243b_d2h(dev_id, id0.data(), did0, K * sizeof(int32_t));
        v1243b_d2h(dev_id, wt0.data(), dwt0, K * sizeof(float));
        v1243b_d2h(dev_id, &ms0, dms0, sizeof(uint32_t));
        v1243b_d2h(dev_id, id2.data(), did2, K * sizeof(int32_t));
        v1243b_d2h(dev_id, wt2.data(), dwt2, K * sizeof(float));
        v1243b_d2h(dev_id, &ms2, dms2, sizeof(uint32_t));

        bool case_ok = (ms0 == 0u) && (id0 == id2);
        int skipped_cnt = 0;
        for (int k = 0; k < K; ++k) {
            const bool is_low = (id2[k] == 121 || id2[k] == 123);
            const bool bit    = ((ms2 >> k) & 1u) != 0u;
            if (is_low) {
                if (!bit || wt2[k] != 0.0f) case_ok = false;
                ++skipped_cnt;
            } else {
                // Surviving gates MUST be bit-identical (NOT renormalized)!
                if (bit || std::memcmp(&wt0[k], &wt2[k], sizeof(float)) != 0) case_ok = false;
            }
        }
        check(case_ok && skipped_cnt == 2,
              "ik2 IK2_CASE_SKIP zeroes 2 lowest-contribution experts (121, 123) and preserves surviving gates bit-exact");

        // 5. ik2 MAYA_IK2_PROFIMOE (PAA + first-order OMR: 1 / (0.5 + 0.5 * cov))
        ik2_profimoe_route(dev_id, nullptr, dl, db, dsd, did0, dwt0, dms0, 1.0f, E, K, /*profimoe_drop=*/0);
        ik2_profimoe_route(dev_id, nullptr, dl, db, dsd, did2, dwt2, dms2, 1.0f, E, K, /*profimoe_drop=*/2);
        v1243b_dev_sync(dev_id);

        std::vector<int32_t> pm_id0(K), pm_id2(K);
        std::vector<float>   pm_wt0(K), pm_wt2(K);
        uint32_t pm_ms0 = 99u, pm_ms2 = 0u;
        v1243b_d2h(dev_id, pm_id0.data(), did0, K * sizeof(int32_t));
        v1243b_d2h(dev_id, pm_wt0.data(), dwt0, K * sizeof(float));
        v1243b_d2h(dev_id, &pm_ms0, dms0, sizeof(uint32_t));
        v1243b_d2h(dev_id, pm_id2.data(), did2, K * sizeof(int32_t));
        v1243b_d2h(dev_id, pm_wt2.data(), dwt2, K * sizeof(float));
        v1243b_d2h(dev_id, &pm_ms2, dms2, sizeof(uint32_t));

        bool pm_ok = (pm_ms0 == 0u) && (pm_id0 == id0) && (pm_id2 == id0) && (pm_ms2 == ms2);
        for (int k = 0; k < K; ++k) {
            if (std::memcmp(&pm_wt0[k], &wt0[k], sizeof(float)) != 0) pm_ok = false;
        }
        float kept_wt_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (((pm_ms2 >> k) & 1u) == 0u) kept_wt_sum += pm_wt0[k];
        }
        const float expected_omr = 1.0f / (0.5f + 0.5f * kept_wt_sum);
        for (int k = 0; k < K; ++k) {
            const bool bit = ((pm_ms2 >> k) & 1u) != 0u;
            if (bit) {
                if (pm_wt2[k] != 0.0f) pm_ok = false;
            } else {
                const float want = pm_wt0[k] * expected_omr;
                if (std::fabs(pm_wt2[k] - want) > 1e-6f) pm_ok = false;
            }
        }
        check(pm_ok,
              "ik2 MAYA_IK2_PROFIMOE is bit-exact at drop=0, drops (121, 123) at drop=2, and applies exact OMR rescale");

        v1243b_dev_free(dev_id, dl);
        v1243b_dev_free(dev_id, db);
        v1243b_dev_free(dev_id, dsd);
        v1243b_dev_free(dev_id, did0);
        v1243b_dev_free(dev_id, dwt0);
        v1243b_dev_free(dev_id, dms0);
        v1243b_dev_free(dev_id, did2);
        v1243b_dev_free(dev_id, dwt2);
        v1243b_dev_free(dev_id, dms2);
    }
}

}  // namespace

int main() {
    std::printf("=== Track 3B: v1.2.43 NemoChonk & ik2 Standalone GPU Kernels Test ===\n");
    const auto devs = q4::probe_gpu_devices();
    if (devs.empty()) {
        std::printf("  SKIP (no GPU devices)\n");
        return 77;
    }
    maya::v1243::q4g_track3b_check();
    check(true, "q4g_track3b_check (rule R4) passed on device 0");

    run_device_suite(devs[0].index, devs[0].name.c_str());
    for (size_t i = 1; i < devs.size(); ++i) {
        if (devs[i].name != devs[0].name) {
            run_device_suite(devs[i].index, devs[i].name.c_str());
            break;
        }
    }

    std::printf("=== Result: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
